#include "kernel_operator.h"
#include "qsa_dva_kernels.h"

#define QSA_KERNEL_INLINE __attribute__((always_inline)) __aicore__ __inline__

constexpr uint32_t kMaxGroupsCap = 1024;
constexpr uint32_t kMaxBtCachedCols = 16384;   // 64 KB UB -> covers up to 2M context (16384 * 128)!
constexpr uint32_t kMaxGroupTotalBytes = 8192; // Supports H_kv=1 (4KB) and H_kv=2 (8KB) BF16 D=256
constexpr uint32_t kStoreBatchTokens = 32;
constexpr uint32_t kStoreBufBytes = kStoreBatchTokens * 1024U; // 32 KB per queue slot

template <typename T>
QSA_KERNEL_INLINE void GmToUbPad(
    AscendC::LocalTensor<T> &dst,
    AscendC::GlobalTensor<T> &src,
    uint32_t n_bytes)
{
    AscendC::DataCopyExtParams extParams(1, n_bytes, 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams(false, 0, 0, 0);
    AscendC::DataCopyPad(dst, src, extParams, padParams);
}

template <typename T>
QSA_KERNEL_INLINE void UbToGmPad(
    AscendC::GlobalTensor<T> &dst,
    AscendC::LocalTensor<T> &src,
    uint32_t n_bytes)
{
    AscendC::DataCopyExtParams extParams(1, n_bytes, 0, 0, 0);
    AscendC::DataCopyPad(dst, src, extParams);
}

class QsaDvaKvStoreKernel {
public:
    QSA_KERNEL_INLINE void Init(
        AscendC::TPipe *pipe,
        GM_ADDR key_gm, GM_ADDR val_gm, GM_ADDR slot_mapping_gm,
        GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
        uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
        uint32_t token_bytes, uint32_t group_half_bytes,
        uint64_t key_row_stride_bytes, uint64_t val_row_stride_bytes,
        uint32_t slot_is_int32)
    {
        pipe_ = pipe;
        aivNum_ = AscendC::GetBlockNum();
        aivIdx_ = AscendC::GetBlockIdx();
        keyAddr_ = reinterpret_cast<uint64_t>(key_gm);
        valAddr_ = reinterpret_cast<uint64_t>(val_gm);
        slotAddr_ = reinterpret_cast<uint64_t>(slot_mapping_gm);
        hbmKAddr_ = reinterpret_cast<uint64_t>(hbm_k_gm);
        hbmVAddr_ = reinterpret_cast<uint64_t>(hbm_v_gm);
        hbmSlots_ = static_cast<uint64_t>(hbm_phys_pages) * 128ULL;
        dvaBase_ = dva_base;
        numTokens_ = num_tokens;
        maxSlots_ = static_cast<uint64_t>(max_phys_pages) * 128ULL;
        tokenBytes_ = token_bytes;
        groupHalfBytes_ = group_half_bytes;
        groupTotalBytes_ = 2U * group_half_bytes;
        keyRowStrideBytes_ = key_row_stride_bytes;
        valRowStrideBytes_ = val_row_stride_bytes;
        slotIsInt32_ = (slot_is_int32 != 0U);
        kvContiguous_ = (keyRowStrideBytes_ == tokenBytes_ && valRowStrideBytes_ == tokenBytes_);
        pipe_->InitBuffer(slotBuf_, kStoreBatchTokens * sizeof(int64_t) + 64);
        pipe_->InitBuffer(kvQue_, 2, kStoreBufBytes);
    }

    QSA_KERNEL_INLINE int64_t GetSlot(
        AscendC::LocalTensor<int64_t> &slot64,
        AscendC::LocalTensor<int32_t> &slot32,
        uint32_t idx) const
    {
        return slotIsInt32_ ? static_cast<int64_t>(slot32.GetValue(idx)) : slot64.GetValue(idx);
    }

    QSA_KERNEL_INLINE void Process()
    {
        if (numTokens_ == 0 || maxSlots_ == 0) return;
        uint32_t base = numTokens_ / aivNum_;
        uint32_t rem = numTokens_ % aivNum_;
        uint32_t count = base + (aivIdx_ < rem ? 1U : 0U);
        if (count == 0) return;
        uint32_t start = aivIdx_ * base + (aivIdx_ < rem ? aivIdx_ : rem);
        uint32_t end = start + count;

        AscendC::LocalTensor<int64_t> slot64 = slotBuf_.Get<int64_t>();
        AscendC::LocalTensor<int32_t> slot32 = slotBuf_.Get<int32_t>();
        AscendC::GlobalTensor<uint8_t> srcGm;
        AscendC::GlobalTensor<uint8_t> dstGm;

        uint32_t cur = start;
        while (cur < end) {
            uint32_t batch = (end - cur > kStoreBatchTokens) ? kStoreBatchTokens : (end - cur);
            if (slotIsInt32_) {
                AscendC::GlobalTensor<int32_t> sGm;
                sGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slotAddr_) + cur, batch);
                GmToUbPad(slot32, sGm, batch * sizeof(int32_t));
            } else {
                AscendC::GlobalTensor<int64_t> sGm;
                sGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(slotAddr_) + cur, batch);
                GmToUbPad(slot64, sGm, batch * sizeof(int64_t));
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            uint32_t i = 0;
            while (i < batch) {
                int64_t s0 = GetSlot(slot64, slot32, i);
                if (s0 < 0 || static_cast<uint64_t>(s0) >= maxSlots_) {
                    i++;
                    continue;
                }
                uint64_t u0 = static_cast<uint64_t>(s0);
                uint32_t run = 1;
                uint64_t kDst = 0ULL;
                uint64_t vDst = 0ULL;

                if (u0 < hbmSlots_) {
                    // L1 HBM contiguous tier: coalesce up to full batch within HBM tier!
                    if (kvContiguous_) {
                        while (i + run < batch && (run + 1U) * tokenBytes_ <= kStoreBufBytes) {
                            int64_t sn = GetSlot(slot64, slot32, i + run);
                            if (sn == s0 + static_cast<int64_t>(run) && static_cast<uint64_t>(sn) < hbmSlots_) {
                                run++;
                            } else {
                                break;
                            }
                        }
                    }
                    kDst = hbmKAddr_ + u0 * static_cast<uint64_t>(tokenBytes_);
                    vDst = hbmVAddr_ + u0 * static_cast<uint64_t>(tokenBytes_);
                } else {
                    // L2 Host-DRAM DVA 4-token-group interleaved tier
                    uint64_t dvaSlot0 = u0 - hbmSlots_;
                    uint64_t grp0 = dvaSlot0 >> 2;
                    uint64_t lane0 = dvaSlot0 & 3ULL;
                    if (kvContiguous_) {
                        while (i + run < batch && (lane0 + run) < 4ULL) {
                            int64_t sn = GetSlot(slot64, slot32, i + run);
                            if (sn == s0 + static_cast<int64_t>(run) && static_cast<uint64_t>(sn) < maxSlots_) {
                                run++;
                            } else {
                                break;
                            }
                        }
                    }
                    kDst = dvaBase_ + grp0 * static_cast<uint64_t>(groupTotalBytes_) + lane0 * tokenBytes_;
                    vDst = kDst + groupHalfBytes_;
                }

                uint32_t copyBytes = run * tokenBytes_;
                uint64_t kSrcOff = static_cast<uint64_t>(cur + i) * keyRowStrideBytes_;
                uint64_t vSrcOff = static_cast<uint64_t>(cur + i) * valRowStrideBytes_;

                {
                    AscendC::LocalTensor<uint8_t> buf = kvQue_.AllocTensor<uint8_t>();
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(keyAddr_ + kSrcOff), copyBytes);
                    GmToUbPad(buf, srcGm, copyBytes);
                    kvQue_.EnQue(buf);
                    buf = kvQue_.DeQue<uint8_t>();
                    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(kDst), copyBytes);
                    UbToGmPad(dstGm, buf, copyBytes);
                    kvQue_.FreeTensor(buf);
                }
                {
                    AscendC::LocalTensor<uint8_t> buf = kvQue_.AllocTensor<uint8_t>();
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(valAddr_ + vSrcOff), copyBytes);
                    GmToUbPad(buf, srcGm, copyBytes);
                    kvQue_.EnQue(buf);
                    buf = kvQue_.DeQue<uint8_t>();
                    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(vDst), copyBytes);
                    UbToGmPad(dstGm, buf, copyBytes);
                    kvQue_.FreeTensor(buf);
                }
                i += run;
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            cur += batch;
        }
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> slotBuf_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> kvQue_;
    uint32_t aivNum_, aivIdx_;
    uint64_t keyAddr_, valAddr_, slotAddr_, hbmKAddr_, hbmVAddr_, hbmSlots_, dvaBase_, maxSlots_;
    uint64_t keyRowStrideBytes_, valRowStrideBytes_;
    uint32_t numTokens_, tokenBytes_, groupHalfBytes_, groupTotalBytes_;
    bool slotIsInt32_, kvContiguous_;
};

class QsaDvaKvGatherDecodeKernel {
public:
    QSA_KERNEL_INLINE void Init(
        AscendC::TPipe *pipe,
        GM_ADDR compact_indices_gm, GM_ADDR block_table_gm,
        GM_ADDR token_to_req_gm, GM_ADDR logical_positions_gm, GM_ADDR seq_lens_gm,
        GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
        uint64_t dva_base,
        GM_ADDR out_k_gm, GM_ADDR out_v_gm,
        GM_ADDR out_sparse_idx_gm, GM_ADDR out_sparse_count_gm, GM_ADDR out_visible_lens_gm,
        uint32_t num_rows, uint32_t num_reqs, uint32_t groups_cap,
        uint32_t idx_row_stride, uint32_t table_cols, uint32_t bt_row_stride,
        uint32_t max_phys_pages, uint32_t scratch_pages_per_row,
        uint32_t token_bytes, uint32_t group_half_bytes)
    {
        pipe_ = pipe;
        aivNum_ = AscendC::GetBlockNum();
        aivIdx_ = AscendC::GetBlockIdx();
        compactIdxAddr_ = reinterpret_cast<uint64_t>(compact_indices_gm);
        blockTableAddr_ = reinterpret_cast<uint64_t>(block_table_gm);
        tokToReqAddr_ = reinterpret_cast<uint64_t>(token_to_req_gm);
        posAddr_ = reinterpret_cast<uint64_t>(logical_positions_gm);
        seqLensAddr_ = reinterpret_cast<uint64_t>(seq_lens_gm);
        hbmKAddr_ = reinterpret_cast<uint64_t>(hbm_k_gm);
        hbmVAddr_ = reinterpret_cast<uint64_t>(hbm_v_gm);
        hbmPhysPages_ = hbm_phys_pages;
        dvaBase_ = dva_base;
        outKAddr_ = reinterpret_cast<uint64_t>(out_k_gm);
        outVAddr_ = reinterpret_cast<uint64_t>(out_v_gm);
        outSparseIdxAddr_ = reinterpret_cast<uint64_t>(out_sparse_idx_gm);
        outSparseCntAddr_ = reinterpret_cast<uint64_t>(out_sparse_count_gm);
        outVisLensAddr_ = reinterpret_cast<uint64_t>(out_visible_lens_gm);

        numRows_ = num_rows;
        numReqs_ = num_reqs;
        groupsCap_ = groups_cap;
        idxWidth_ = groups_cap + 3U;
        idxRowStride_ = idx_row_stride;
        tableCols_ = table_cols;
        btRowStride_ = bt_row_stride;
        maxPhysPages_ = max_phys_pages;
        scratchRowBytes_ = static_cast<uint64_t>(scratch_pages_per_row) * 32ULL * static_cast<uint64_t>(group_half_bytes);
        tokenBytes_ = token_bytes;
        groupHalfBytes_ = group_half_bytes;
        groupTotalBytes_ = 2U * group_half_bytes;

        pipe_->InitBuffer(kvQue_, 2, kMaxGroupTotalBytes);
        pipe_->InitBuffer(idxInBuf_, (kMaxGroupsCap + 8) * sizeof(int32_t));
        pipe_->InitBuffer(validBuf_, (kMaxGroupsCap + 8) * sizeof(int32_t));
        pipe_->InitBuffer(idxOutBuf_, (kMaxGroupsCap + 8) * sizeof(int32_t));
        pipe_->InitBuffer(scalarBuf_, 256);
        pipe_->InitBuffer(btBuf_, kMaxBtCachedCols * sizeof(int32_t));
    }

    QSA_KERNEL_INLINE int32_t LookupPhysPageSafe(
        AscendC::LocalTensor<int32_t> &btLocal,
        AscendC::LocalTensor<int32_t> &scalarLocal,
        int32_t req,
        int32_t logPage,
        uint32_t cachedBtCols)
    {
        if (logPage < 0 || static_cast<uint32_t>(logPage) >= tableCols_) {
            return 0;
        }
        int32_t p;
        if (static_cast<uint32_t>(logPage) < cachedBtCols) {
            p = btLocal.GetValue(logPage);
        } else {
            AscendC::GlobalTensor<int32_t> btEntryGm;
            btEntryGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t *>(blockTableAddr_) +
                static_cast<uint64_t>(req) * btRowStride_ + logPage, 1);
            GmToUbPad(scalarLocal, btEntryGm, sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();
            p = scalarLocal.GetValue(0);
        }
        if (p < 0 || static_cast<uint32_t>(p) >= maxPhysPages_) {
            return 0;
        }
        return p;
    }

    QSA_KERNEL_INLINE void CopyOneGroupHybrid(int32_t physPage, int32_t inPageG, uint64_t dstK, uint64_t dstV)
    {
        AscendC::GlobalTensor<uint8_t> dstKGm, dstVGm;
        AscendC::LocalTensor<uint8_t> local = kvQue_.AllocTensor<uint8_t>();

        if (static_cast<uint32_t>(physPage) < hbmPhysPages_) {
            // L1 HBM fast read (~400 GB/s, zero PCIe!)
            uint64_t gOff = (static_cast<uint64_t>(physPage) * 32ULL + static_cast<uint64_t>(inPageG)) * static_cast<uint64_t>(groupHalfBytes_);
            AscendC::GlobalTensor<uint8_t> srcKGm, srcVGm;
            srcKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmKAddr_ + gOff), groupHalfBytes_);
            srcVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmVAddr_ + gOff), groupHalfBytes_);
            GmToUbPad(local, srcKGm, groupHalfBytes_);
            AscendC::LocalTensor<uint8_t> localV = local[groupHalfBytes_];
            GmToUbPad(localV, srcVGm, groupHalfBytes_);
        } else {
            // L2 Host-DRAM DVA single 4KB PCIe burst
            uint64_t dvaPage = static_cast<uint64_t>(physPage) - static_cast<uint64_t>(hbmPhysPages_);
            uint64_t srcDva = dvaBase_ + (dvaPage * 32ULL + static_cast<uint64_t>(inPageG)) * static_cast<uint64_t>(groupTotalBytes_);
            AscendC::GlobalTensor<uint8_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(srcDva), groupTotalBytes_);
            GmToUbPad(local, srcGm, groupTotalBytes_);
        }
        kvQue_.EnQue(local);

        local = kvQue_.DeQue<uint8_t>();
        dstKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstK), groupHalfBytes_);
        dstVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstV), groupHalfBytes_);
        UbToGmPad(dstKGm, local, groupHalfBytes_);
        AscendC::LocalTensor<uint8_t> localV = local[groupHalfBytes_];
        UbToGmPad(dstVGm, localV, groupHalfBytes_);
        kvQue_.FreeTensor(local);
    }

    QSA_KERNEL_INLINE void Process()
    {
        if (numRows_ == 0 || numReqs_ == 0 || maxPhysPages_ == 0) return;
        AscendC::LocalTensor<int32_t> idxIn = idxInBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> validG = validBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> idxOut = idxOutBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> sc = scalarBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> btLocal = btBuf_.Get<int32_t>();

        int32_t cachedBtReq = -1;
        uint32_t cachedBtCols = 0U;

        for (uint32_t row = 0; row < numRows_; ++row) {
            AscendC::GlobalTensor<int32_t> gReq, gPos, gLen, gIdxRow;
            gReq.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tokToReqAddr_) + row, 1);
            gPos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(posAddr_) + row, 1);
            gIdxRow.SetGlobalBuffer(
                reinterpret_cast<__gm__ int32_t *>(compactIdxAddr_) + static_cast<uint64_t>(row) * idxRowStride_,
                idxWidth_);
            GmToUbPad(sc, gReq, sizeof(int32_t));
            AscendC::LocalTensor<int32_t> scPos = sc[8];
            GmToUbPad(scPos, gPos, sizeof(int32_t));
            GmToUbPad(idxIn, gIdxRow, idxWidth_ * sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();

            int32_t req = sc.GetValue(0);
            if (req < 0) req += static_cast<int32_t>(numReqs_);
            if (req < 0) req = 0;
            if (req >= static_cast<int32_t>(numReqs_)) req = static_cast<int32_t>(numReqs_) - 1;
            int32_t pos = sc.GetValue(8);

            gLen.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(seqLensAddr_) + req, 1);
            AscendC::LocalTensor<int32_t> scLen = sc[16];
            GmToUbPad(scLen, gLen, sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();

            int32_t seqLen = sc.GetValue(16);
            if (seqLen < 0) seqLen = 0;
            int32_t maxTableToks = static_cast<int32_t>(tableCols_ * 128U);
            if (seqLen > maxTableToks) seqLen = maxTableToks;

            int32_t curVis = pos + 1;
            if (curVis < 0) curVis = 0;
            if (curVis > seqLen) curVis = seqLen;

            int32_t tailEnd = 0;
            int32_t validTailCnt = 0;
            for (uint32_t j = 0; j < 3U; ++j) {
                int32_t tt = idxIn.GetValue(groupsCap_ + j);
                if (tt >= 0 && tt < seqLen) {
                    validTailCnt++;
                    if (tt + 1 > tailEnd) tailEnd = tt + 1;
                }
            }
            int32_t visible = (validTailCnt > 0) ? tailEnd : ((curVis / 4) * 4);
            int32_t maxFullGroup = visible / 4;
            int32_t tailRem = visible % 4;

            uint32_t validCnt = 0;
            for (uint32_t c = 0; c < groupsCap_; ++c) {
                int32_t g = idxIn.GetValue(c);
                if (g >= 0 && g < maxFullGroup) {
                    validG.SetValue(validCnt++, g);
                }
            }

            if ((row % aivNum_) == aivIdx_) {
                for (uint32_t c = 0; c < validCnt; ++c) {
                    idxOut.SetValue(c, static_cast<int32_t>(c));
                }
                for (uint32_t c = validCnt; c < groupsCap_; ++c) {
                    idxOut.SetValue(c, -1);
                }
                int32_t outVisLen = static_cast<int32_t>(validCnt * 4U) + tailRem;
                sc.SetValue(24, static_cast<int32_t>(validCnt));
                sc.SetValue(32, outVisLen);
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::GlobalTensor<int32_t> gOutIdx, gOutCnt, gOutVis;
                gOutIdx.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t *>(outSparseIdxAddr_) + static_cast<uint64_t>(row) * groupsCap_,
                    groupsCap_);
                gOutCnt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(outSparseCntAddr_) + row, 1);
                gOutVis.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(outVisLensAddr_) + row, 1);
                UbToGmPad(gOutIdx, idxOut, groupsCap_ * sizeof(int32_t));
                AscendC::LocalTensor<int32_t> scOutCnt = sc[24];
                AscendC::LocalTensor<int32_t> scOutVis = sc[32];
                UbToGmPad(gOutCnt, scOutCnt, sizeof(int32_t));
                UbToGmPad(gOutVis, scOutVis, sizeof(int32_t));
            }

            uint32_t totalJobs = validCnt + ((tailRem > 0) ? 1U : 0U);
            if (totalJobs > 0U) {
                uint32_t needBtCols = (visible > 0) ? ((static_cast<uint32_t>(visible) + 127U) >> 7) : 1U;
                if (needBtCols > tableCols_) needBtCols = tableCols_;
                if (needBtCols > kMaxBtCachedCols) needBtCols = kMaxBtCachedCols;
                if (req != cachedBtReq || needBtCols > cachedBtCols) {
                    AscendC::GlobalTensor<int32_t> gBt;
                    gBt.SetGlobalBuffer(
                        reinterpret_cast<__gm__ int32_t *>(blockTableAddr_) + static_cast<uint64_t>(req) * btRowStride_,
                        needBtCols);
                    GmToUbPad(btLocal, gBt, needBtCols * sizeof(int32_t));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    cachedBtReq = req;
                    cachedBtCols = needBtCols;
                }

                uint64_t rowDstKBase = outKAddr_ + static_cast<uint64_t>(row) * scratchRowBytes_;
                uint64_t rowDstVBase = outVAddr_ + static_cast<uint64_t>(row) * scratchRowBytes_;

                for (uint32_t k = aivIdx_; k < totalJobs; k += aivNum_) {
                    int32_t origG = (k < validCnt) ? validG.GetValue(k) : maxFullGroup;
                    int32_t logPage = origG >> 5;
                    int32_t inPageG = origG & 31;
                    int32_t physPage = LookupPhysPageSafe(btLocal, sc, req, logPage, cachedBtCols);
                    uint64_t dstK = rowDstKBase + static_cast<uint64_t>(k) * groupHalfBytes_;
                    uint64_t dstV = rowDstVBase + static_cast<uint64_t>(k) * groupHalfBytes_;
                    CopyOneGroupHybrid(physPage, inPageG, dstK, dstV);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> kvQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxInBuf_, validBuf_, idxOutBuf_, scalarBuf_, btBuf_;
    uint32_t aivNum_, aivIdx_;
    uint64_t compactIdxAddr_, blockTableAddr_, tokToReqAddr_, posAddr_, seqLensAddr_;
    uint64_t hbmKAddr_, hbmVAddr_, dvaBase_;
    uint32_t hbmPhysPages_;
    uint64_t outKAddr_, outVAddr_, outSparseIdxAddr_, outSparseCntAddr_, outVisLensAddr_;
    uint32_t numRows_, numReqs_, groupsCap_, idxWidth_, idxRowStride_, tableCols_, btRowStride_, maxPhysPages_;
    uint64_t scratchRowBytes_;
    uint32_t tokenBytes_, groupHalfBytes_, groupTotalBytes_;
};

class QsaDvaKvGatherFlatKernel {
public:
    QSA_KERNEL_INLINE void Init(
        AscendC::TPipe *pipe,
        GM_ADDR unique_4tok_ids_gm, GM_ADDR req_block_table_gm,
        GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
        uint64_t dva_base,
        GM_ADDR scratch_k_gm, GM_ADDR scratch_v_gm,
        uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
        uint32_t token_bytes, uint32_t group_half_bytes)
    {
        pipe_ = pipe;
        aivNum_ = AscendC::GetBlockNum();
        aivIdx_ = AscendC::GetBlockIdx();
        uniqAddr_ = reinterpret_cast<uint64_t>(unique_4tok_ids_gm);
        btAddr_ = reinterpret_cast<uint64_t>(req_block_table_gm);
        hbmKAddr_ = reinterpret_cast<uint64_t>(hbm_k_gm);
        hbmVAddr_ = reinterpret_cast<uint64_t>(hbm_v_gm);
        hbmPhysPages_ = hbm_phys_pages;
        dvaBase_ = dva_base;
        dstKAddr_ = reinterpret_cast<uint64_t>(scratch_k_gm);
        dstVAddr_ = reinterpret_cast<uint64_t>(scratch_v_gm);
        numUnique_ = num_unique;
        tableCols_ = table_cols;
        maxPhysPages_ = max_phys_pages;
        groupHalfBytes_ = group_half_bytes;
        groupTotalBytes_ = 2U * group_half_bytes;

        pipe_->InitBuffer(kvQue_, 2, kMaxGroupTotalBytes);
        pipe_->InitBuffer(chunkIdxBuf_, 256 * sizeof(int32_t));
        pipe_->InitBuffer(scalarBuf_, 256);
        pipe_->InitBuffer(btBuf_, kMaxBtCachedCols * sizeof(int32_t));
    }

    QSA_KERNEL_INLINE int32_t LookupPhysPageSafe(
        AscendC::LocalTensor<int32_t> &btLocal,
        AscendC::LocalTensor<int32_t> &sc,
        int32_t logPage,
        uint32_t cachedBtCols)
    {
        if (logPage < 0 || static_cast<uint32_t>(logPage) >= tableCols_) {
            return 0;
        }
        int32_t p;
        if (static_cast<uint32_t>(logPage) < cachedBtCols) {
            p = btLocal.GetValue(logPage);
        } else {
            AscendC::GlobalTensor<int32_t> btEntryGm;
            btEntryGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(btAddr_) + logPage, 1);
            GmToUbPad(sc, btEntryGm, sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();
            p = sc.GetValue(0);
        }
        if (p < 0 || static_cast<uint32_t>(p) >= maxPhysPages_) {
            return 0;
        }
        return p;
    }

    QSA_KERNEL_INLINE void Process()
    {
        if (numUnique_ == 0 || maxPhysPages_ == 0) return;
        uint32_t base = numUnique_ / aivNum_;
        uint32_t rem = numUnique_ % aivNum_;
        uint32_t count = base + (aivIdx_ < rem ? 1U : 0U);
        if (count == 0) return;
        uint32_t start = aivIdx_ * base + (aivIdx_ < rem ? aivIdx_ : rem);
        uint32_t end = start + count;

        AscendC::LocalTensor<int32_t> chunkIn = chunkIdxBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> sc = scalarBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> btLocal = btBuf_.Get<int32_t>();

        AscendC::GlobalTensor<int32_t> gLast;
        gLast.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(uniqAddr_) + (end - 1U), 1);
        GmToUbPad(sc, gLast, sizeof(int32_t));
        AscendC::PipeBarrier<PIPE_ALL>();
        int32_t lastId = sc.GetValue(0);
        uint32_t cachedBtCols = (lastId >= 0) ? (static_cast<uint32_t>(lastId >> 5) + 1U) : 1U;
        if (cachedBtCols > tableCols_) cachedBtCols = tableCols_;
        if (cachedBtCols > kMaxBtCachedCols) cachedBtCols = kMaxBtCachedCols;

        if (cachedBtCols > 0U) {
            AscendC::GlobalTensor<int32_t> gBt;
            gBt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(btAddr_), cachedBtCols);
            GmToUbPad(btLocal, gBt, cachedBtCols * sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::GlobalTensor<uint8_t> dstKGm, dstVGm;
        uint32_t cur = start;
        while (cur < end) {
            uint32_t batch = (end - cur > 256U) ? 256U : (end - cur);
            AscendC::GlobalTensor<int32_t> gIn;
            gIn.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(uniqAddr_) + cur, batch);
            GmToUbPad(chunkIn, gIn, batch * sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t i = 0; i < batch; ++i) {
                int32_t origG = chunkIn.GetValue(i);
                int32_t logPage = (origG >= 0) ? (origG >> 5) : 0;
                int32_t inPageG = (origG >= 0) ? (origG & 31) : 0;
                int32_t physPage = LookupPhysPageSafe(btLocal, sc, logPage, cachedBtCols);
                uint64_t dstSlot = static_cast<uint64_t>(cur + i);
                uint64_t dstK = dstKAddr_ + dstSlot * groupHalfBytes_;
                uint64_t dstV = dstVAddr_ + dstSlot * groupHalfBytes_;

                AscendC::LocalTensor<uint8_t> local = kvQue_.AllocTensor<uint8_t>();
                if (static_cast<uint32_t>(physPage) < hbmPhysPages_) {
                    uint64_t gOff = (static_cast<uint64_t>(physPage) * 32ULL + static_cast<uint64_t>(inPageG)) * static_cast<uint64_t>(groupHalfBytes_);
                    AscendC::GlobalTensor<uint8_t> srcKGm, srcVGm;
                    srcKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmKAddr_ + gOff), groupHalfBytes_);
                    srcVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmVAddr_ + gOff), groupHalfBytes_);
                    GmToUbPad(local, srcKGm, groupHalfBytes_);
                    AscendC::LocalTensor<uint8_t> localV = local[groupHalfBytes_];
                    GmToUbPad(localV, srcVGm, groupHalfBytes_);
                } else {
                    uint64_t dvaPage = static_cast<uint64_t>(physPage) - static_cast<uint64_t>(hbmPhysPages_);
                    uint64_t srcDva = dvaBase_ + (dvaPage * 32ULL + static_cast<uint64_t>(inPageG)) * static_cast<uint64_t>(groupTotalBytes_);
                    AscendC::GlobalTensor<uint8_t> srcGm;
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(srcDva), groupTotalBytes_);
                    GmToUbPad(local, srcGm, groupTotalBytes_);
                }
                kvQue_.EnQue(local);

                local = kvQue_.DeQue<uint8_t>();
                dstKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstK), groupHalfBytes_);
                dstVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstV), groupHalfBytes_);
                UbToGmPad(dstKGm, local, groupHalfBytes_);
                AscendC::LocalTensor<uint8_t> localV = local[groupHalfBytes_];
                UbToGmPad(dstVGm, localV, groupHalfBytes_);
                kvQue_.FreeTensor(local);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            cur += batch;
        }
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> kvQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> chunkIdxBuf_, scalarBuf_, btBuf_;
    uint32_t aivNum_, aivIdx_;
    uint64_t uniqAddr_, btAddr_, hbmKAddr_, hbmVAddr_, dvaBase_, dstKAddr_, dstVAddr_;
    uint32_t hbmPhysPages_, numUnique_, tableCols_, maxPhysPages_, groupHalfBytes_, groupTotalBytes_;
};

class QsaDvaKvGatherUnionKernel {
public:
    QSA_KERNEL_INLINE void Init(
        AscendC::TPipe *pipe,
        GM_ADDR union_idx_gm, GM_ADDR union_count_gm, GM_ADDR req_block_table_gm,
        uint64_t dva_base,
        GM_ADDR scratch_k_gm, GM_ADDR scratch_v_gm, GM_ADDR out_union_idx_gm,
        uint32_t num_groups, uint32_t width, uint32_t table_cols,
        uint32_t max_phys_pages, uint32_t max_u_per_group,
        uint32_t token_bytes, uint32_t group_half_bytes)
    {
        pipe_ = pipe;
        aivNum_ = AscendC::GetBlockNum();
        aivIdx_ = AscendC::GetBlockIdx();
        uIdxAddr_ = reinterpret_cast<uint64_t>(union_idx_gm);
        uCntAddr_ = reinterpret_cast<uint64_t>(union_count_gm);
        btAddr_ = reinterpret_cast<uint64_t>(req_block_table_gm);
        dvaBase_ = dva_base;
        dstKAddr_ = reinterpret_cast<uint64_t>(scratch_k_gm);
        dstVAddr_ = reinterpret_cast<uint64_t>(scratch_v_gm);
        outUIdxAddr_ = reinterpret_cast<uint64_t>(out_union_idx_gm);
        numGroups_ = num_groups;
        width_ = width;
        tableCols_ = table_cols;
        maxPhysPages_ = max_phys_pages;
        maxUPerGroup_ = max_u_per_group;
        groupHalfBytes_ = group_half_bytes;
        groupTotalBytes_ = 2U * group_half_bytes;

        pipe_->InitBuffer(kvQue_, 2, kMaxGroupTotalBytes);
        pipe_->InitBuffer(chunkIdxBuf_, 256 * sizeof(int32_t));
        pipe_->InitBuffer(chunkOutBuf_, 256 * sizeof(int32_t));
        pipe_->InitBuffer(scalarBuf_, 256);
        pipe_->InitBuffer(btBuf_, kMaxBtCachedCols * sizeof(int32_t));
    }

    QSA_KERNEL_INLINE void Process()
    {
        if (numGroups_ == 0 || width_ == 0 || maxPhysPages_ == 0) return;
        AscendC::LocalTensor<int32_t> chunkIn = chunkIdxBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> chunkOut = chunkOutBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> sc = scalarBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> btLocal = btBuf_.Get<int32_t>();

        bool canCacheBt = (tableCols_ <= kMaxBtCachedCols);
        if (canCacheBt) {
            AscendC::GlobalTensor<int32_t> gBt;
            gBt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(btAddr_), tableCols_);
            GmToUbPad(btLocal, gBt, tableCols_ * sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t g = 0; g < numGroups_; ++g) {
            AscendC::GlobalTensor<int32_t> gCnt;
            gCnt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(uCntAddr_) + g, 1);
            GmToUbPad(sc, gCnt, sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();
            int32_t rawCnt = sc.GetValue(0);
            uint32_t cnt = (rawCnt > 0) ? static_cast<uint32_t>(rawCnt) : 0U;
            if (cnt > width_) cnt = width_;
            if (cnt > maxUPerGroup_) cnt = maxUPerGroup_;

            uint32_t baseDstG = g * maxUPerGroup_;

            if ((g % aivNum_) == aivIdx_) {
                uint32_t pos = 0;
                while (pos < width_) {
                    uint32_t batch = (width_ - pos > 256U) ? 256U : (width_ - pos);
                    for (uint32_t j = 0; j < batch; ++j) {
                        uint32_t c = pos + j;
                        chunkOut.SetValue(j, (c < cnt) ? static_cast<int32_t>(baseDstG + c) : -1);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::GlobalTensor<int32_t> gOut;
                    gOut.SetGlobalBuffer(
                        reinterpret_cast<__gm__ int32_t *>(outUIdxAddr_) + static_cast<uint64_t>(g) * width_ + pos,
                        batch);
                    UbToGmPad(gOut, chunkOut, batch * sizeof(int32_t));
                    pos += batch;
                }
            }

            uint32_t base = cnt / aivNum_;
            uint32_t rem = cnt % aivNum_;
            uint32_t myCnt = base + (aivIdx_ < rem ? 1U : 0U);
            uint32_t myStart = aivIdx_ * base + (aivIdx_ < rem ? aivIdx_ : rem);
            uint32_t myEnd = myStart + myCnt;

            AscendC::GlobalTensor<uint8_t> srcGm, dstKGm, dstVGm;
            uint32_t cur = myStart;
            while (cur < myEnd) {
                uint32_t batch = (myEnd - cur > 256U) ? 256U : (myEnd - cur);
                AscendC::GlobalTensor<int32_t> gIn;
                gIn.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t *>(uIdxAddr_) + static_cast<uint64_t>(g) * width_ + cur,
                    batch);
                GmToUbPad(chunkIn, gIn, batch * sizeof(int32_t));
                AscendC::PipeBarrier<PIPE_ALL>();

                for (uint32_t i = 0; i < batch; ++i) {
                    int32_t origG = chunkIn.GetValue(i);
                    int32_t logPage = (origG >= 0) ? (origG >> 5) : 0;
                    int32_t inPageG = (origG >= 0) ? (origG & 31) : 0;
                    int32_t physPage = 0;
                    if (logPage >= 0 && static_cast<uint32_t>(logPage) < tableCols_) {
                        if (canCacheBt) {
                            physPage = btLocal.GetValue(logPage);
                        } else {
                            AscendC::GlobalTensor<int32_t> btEntryGm;
                            btEntryGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(btAddr_) + logPage, 1);
                            GmToUbPad(sc, btEntryGm, sizeof(int32_t));
                            AscendC::PipeBarrier<PIPE_ALL>();
                            physPage = sc.GetValue(0);
                        }
                        if (physPage < 0 || static_cast<uint32_t>(physPage) >= maxPhysPages_) physPage = 0;
                    }
                    uint64_t srcDva = dvaBase_ + (static_cast<uint64_t>(physPage) * 32ULL + static_cast<uint64_t>(inPageG)) * static_cast<uint64_t>(groupTotalBytes_);
                    uint64_t dstSlot = static_cast<uint64_t>(baseDstG + cur + i);
                    uint64_t dstK = dstKAddr_ + dstSlot * groupHalfBytes_;
                    uint64_t dstV = dstVAddr_ + dstSlot * groupHalfBytes_;

                    AscendC::LocalTensor<uint8_t> local = kvQue_.AllocTensor<uint8_t>();
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(srcDva), groupTotalBytes_);
                    GmToUbPad(local, srcGm, groupTotalBytes_);
                    kvQue_.EnQue(local);

                    local = kvQue_.DeQue<uint8_t>();
                    dstKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstK), groupHalfBytes_);
                    dstVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstV), groupHalfBytes_);
                    UbToGmPad(dstKGm, local, groupHalfBytes_);
                    AscendC::LocalTensor<uint8_t> localV = local[groupHalfBytes_];
                    UbToGmPad(dstVGm, localV, groupHalfBytes_);
                    kvQue_.FreeTensor(local);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                cur += batch;
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> kvQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> chunkIdxBuf_, chunkOutBuf_, scalarBuf_, btBuf_;
    uint32_t aivNum_, aivIdx_;
    uint64_t uIdxAddr_, uCntAddr_, btAddr_, dvaBase_, dstKAddr_, dstVAddr_, outUIdxAddr_;
    uint32_t numGroups_, width_, tableCols_, maxPhysPages_, maxUPerGroup_;
    uint32_t groupHalfBytes_, groupTotalBytes_;
};

extern "C" __global__ __aicore__ void qsa_dva_kv_store_kernel(
    GM_ADDR key_gm, GM_ADDR val_gm, GM_ADDR slot_mapping_gm,
    GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint64_t key_row_stride_bytes, uint64_t val_row_stride_bytes,
    uint32_t slot_is_int32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    QsaDvaKvStoreKernel op;
    op.Init(&pipe, key_gm, val_gm, slot_mapping_gm, hbm_k_gm, hbm_v_gm, hbm_phys_pages,
            dva_base, num_tokens, max_phys_pages, token_bytes, group_half_bytes,
            key_row_stride_bytes, val_row_stride_bytes, slot_is_int32);
    op.Process();
}

extern "C" __global__ __aicore__ void qsa_dva_kv_gather_decode_kernel(
    GM_ADDR compact_indices_gm, GM_ADDR block_table_gm,
    GM_ADDR token_to_req_gm, GM_ADDR logical_positions_gm, GM_ADDR seq_lens_gm,
    GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    GM_ADDR out_k_gm, GM_ADDR out_v_gm,
    GM_ADDR out_sparse_idx_gm, GM_ADDR out_sparse_count_gm, GM_ADDR out_visible_lens_gm,
    uint32_t num_rows, uint32_t num_reqs, uint32_t groups_cap,
    uint32_t idx_row_stride, uint32_t table_cols, uint32_t bt_row_stride,
    uint32_t max_phys_pages, uint32_t scratch_pages_per_row,
    uint32_t token_bytes, uint32_t group_half_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    QsaDvaKvGatherDecodeKernel op;
    op.Init(&pipe, compact_indices_gm, block_table_gm, token_to_req_gm, logical_positions_gm, seq_lens_gm,
            hbm_k_gm, hbm_v_gm, hbm_phys_pages, dva_base,
            out_k_gm, out_v_gm, out_sparse_idx_gm, out_sparse_count_gm, out_visible_lens_gm,
            num_rows, num_reqs, groups_cap, idx_row_stride, table_cols, bt_row_stride,
            max_phys_pages, scratch_pages_per_row, token_bytes, group_half_bytes);
    op.Process();
}

extern "C" __global__ __aicore__ void qsa_dva_kv_gather_flat_kernel(
    GM_ADDR unique_4tok_ids_gm, GM_ADDR req_block_table_gm,
    GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    GM_ADDR scratch_k_gm, GM_ADDR scratch_v_gm,
    uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
    uint32_t token_bytes, uint32_t group_half_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    QsaDvaKvGatherFlatKernel op;
    op.Init(&pipe, unique_4tok_ids_gm, req_block_table_gm, hbm_k_gm, hbm_v_gm, hbm_phys_pages,
            dva_base, scratch_k_gm, scratch_v_gm, num_unique, table_cols, max_phys_pages,
            token_bytes, group_half_bytes);
    op.Process();
}

extern "C" __global__ __aicore__ void qsa_dva_kv_gather_union_kernel(
    GM_ADDR union_idx_gm, GM_ADDR union_count_gm, GM_ADDR req_block_table_gm,
    uint64_t dva_base,
    GM_ADDR scratch_k_gm, GM_ADDR scratch_v_gm, GM_ADDR out_union_idx_gm,
    uint32_t num_groups, uint32_t width, uint32_t table_cols,
    uint32_t max_phys_pages, uint32_t max_u_per_group,
    uint32_t token_bytes, uint32_t group_half_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    QsaDvaKvGatherUnionKernel op;
    op.Init(&pipe, union_idx_gm, union_count_gm, req_block_table_gm, dva_base,
            scratch_k_gm, scratch_v_gm, out_union_idx_gm,
            num_groups, width, table_cols, max_phys_pages, max_u_per_group, token_bytes, group_half_bytes);
    op.Process();
}

void LaunchQsaDvaKvStore(
    void *key_gm, void *val_gm, void *slot_mapping_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint64_t key_row_stride_bytes, uint64_t val_row_stride_bytes,
    uint32_t slot_is_int32,
    uint32_t block_dim, void *stream)
{
    qsa_dva_kv_store_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(key_gm),
        reinterpret_cast<GM_ADDR>(val_gm),
        reinterpret_cast<GM_ADDR>(slot_mapping_gm),
        reinterpret_cast<GM_ADDR>(hbm_k_gm),
        reinterpret_cast<GM_ADDR>(hbm_v_gm),
        hbm_phys_pages,
        dva_base, num_tokens, max_phys_pages, token_bytes, group_half_bytes,
        key_row_stride_bytes, val_row_stride_bytes, slot_is_int32);
}

void LaunchQsaDvaKvGatherDecode(
    void *compact_indices_gm, void *block_table_gm,
    void *token_to_req_gm, void *logical_positions_gm, void *seq_lens_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    void *out_k_gm, void *out_v_gm,
    void *out_sparse_idx_gm, void *out_sparse_count_gm, void *out_visible_lens_gm,
    uint32_t num_rows, uint32_t num_reqs, uint32_t groups_cap,
    uint32_t idx_row_stride, uint32_t table_cols, uint32_t bt_row_stride,
    uint32_t max_phys_pages, uint32_t scratch_pages_per_row,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint32_t block_dim, void *stream)
{
    qsa_dva_kv_gather_decode_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(compact_indices_gm),
        reinterpret_cast<GM_ADDR>(block_table_gm),
        reinterpret_cast<GM_ADDR>(token_to_req_gm),
        reinterpret_cast<GM_ADDR>(logical_positions_gm),
        reinterpret_cast<GM_ADDR>(seq_lens_gm),
        reinterpret_cast<GM_ADDR>(hbm_k_gm),
        reinterpret_cast<GM_ADDR>(hbm_v_gm),
        hbm_phys_pages,
        dva_base,
        reinterpret_cast<GM_ADDR>(out_k_gm),
        reinterpret_cast<GM_ADDR>(out_v_gm),
        reinterpret_cast<GM_ADDR>(out_sparse_idx_gm),
        reinterpret_cast<GM_ADDR>(out_sparse_count_gm),
        reinterpret_cast<GM_ADDR>(out_visible_lens_gm),
        num_rows, num_reqs, groups_cap, idx_row_stride, table_cols, bt_row_stride,
        max_phys_pages, scratch_pages_per_row, token_bytes, group_half_bytes);
}

void LaunchQsaDvaKvGatherFlat(
    void *unique_4tok_ids_gm, void *req_block_table_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    void *scratch_k_gm, void *scratch_v_gm,
    uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint32_t block_dim, void *stream)
{
    qsa_dva_kv_gather_flat_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(unique_4tok_ids_gm),
        reinterpret_cast<GM_ADDR>(req_block_table_gm),
        reinterpret_cast<GM_ADDR>(hbm_k_gm),
        reinterpret_cast<GM_ADDR>(hbm_v_gm),
        hbm_phys_pages,
        dva_base,
        reinterpret_cast<GM_ADDR>(scratch_k_gm),
        reinterpret_cast<GM_ADDR>(scratch_v_gm),
        num_unique, table_cols, max_phys_pages, token_bytes, group_half_bytes);
}

void LaunchQsaDvaKvGatherUnion(
    void *union_idx_gm, void *union_count_gm, void *req_block_table_gm,
    uint64_t dva_base,
    void *scratch_k_gm, void *scratch_v_gm, void *out_union_idx_gm,
    uint32_t num_groups, uint32_t width, uint32_t table_cols,
    uint32_t max_phys_pages, uint32_t max_u_per_group,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint32_t block_dim, void *stream)
{
    qsa_dva_kv_gather_union_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(union_idx_gm),
        reinterpret_cast<GM_ADDR>(union_count_gm),
        reinterpret_cast<GM_ADDR>(req_block_table_gm),
        dva_base,
        reinterpret_cast<GM_ADDR>(scratch_k_gm),
        reinterpret_cast<GM_ADDR>(scratch_v_gm),
        reinterpret_cast<GM_ADDR>(out_union_idx_gm),
        num_groups, width, table_cols, max_phys_pages, max_u_per_group,
        token_bytes, group_half_bytes);
}
