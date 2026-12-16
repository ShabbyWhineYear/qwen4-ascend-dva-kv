#include "kernel_operator.h"
#include "qsa_dva_kernels.h"

#define QSA_KERNEL_INLINE __attribute__((always_inline)) __aicore__ __inline__

constexpr uint32_t kMaxGroupsCap = 1024;
constexpr uint32_t kMaxBtCachedCols = 16384;   // 64 KB UB -> covers up to 2M context (16384 * 128)
constexpr uint32_t kMaxGroupTotalBytes = 8192; // Supports up to H_kv=2 BF16 D=256 (8 KB)
constexpr uint32_t kStoreBatchTokens = 32;
constexpr uint32_t kStoreBf16BufBytes = kStoreBatchTokens * 1024U; // 32 KB per queue slot for pure BF16 fast path
constexpr uint32_t kStoreHybridBf16BufBytes = 16384U;              // 16 KB per queue slot for Hybrid L1 BF16 coalescing

// Per-tensor compression formats (all exact 32-byte multiples per 256-elem chunk):
//   0 = FMT_BF16     : 512 B per 256 elems (raw bfloat16)
//   1 = FMT_INT8_G32 : 288 B per 256 elems (256 B int8 + 32 B = 8x fp32 scales)
//   2 = FMT_TQ4_G32  : 160 B per 256 elems (128 B packed u4 (lo|hi<<4) + 16 B 8x fp16 scale + 16 B 8x fp16 min, with WHT-32)
constexpr uint32_t kFmtBf16 = 0U;
constexpr uint32_t kFmtInt8G32 = 1U;
constexpr uint32_t kFmtTq4G32 = 2U;

constexpr float kInvSqrt32 = 0.17677669529663689f;

// kv_mode mapping:
//   0 = BF16     (L1=BF16,     L2=BF16)
//   1 = INT8_G32 (L1=INT8_G32, L2=INT8_G32)
//   2 = K8V4_TQ  (L1=K8V4_TQ,  L2=K8V4_TQ)
//   3 = K4V4_TQ  (L1=K4V4_TQ,  L2=K4V4_TQ)
//   4 = HYB_INT8 (L1=BF16,     L2=INT8_G32)
//   5 = HYB_K8V4 (L1=BF16,     L2=K8V4_TQ)
//   6 = HYB_K4V4 (L1=BF16,     L2=K4V4_TQ)
QSA_KERNEL_INLINE bool ModeL1IsBf16(uint32_t kvMode) {
    return (kvMode == 0U || kvMode >= 4U);
}

QSA_KERNEL_INLINE uint32_t ModeToKFmt(uint32_t kvMode) {
    uint32_t base = (kvMode >= 4U) ? (kvMode - 3U) : kvMode;
    if (base == 1U || base == 2U) return kFmtInt8G32;
    if (base == 3U) return kFmtTq4G32;
    return kFmtBf16;
}

QSA_KERNEL_INLINE uint32_t ModeToVFmt(uint32_t kvMode) {
    uint32_t base = (kvMode >= 4U) ? (kvMode - 3U) : kvMode;
    if (base == 1U) return kFmtInt8G32;
    if (base == 2U || base == 3U) return kFmtTq4G32;
    return kFmtBf16;
}

QSA_KERNEL_INLINE uint32_t FmtChunkBytes(uint32_t fmt) {
    if (fmt == kFmtInt8G32) return 288U;
    if (fmt == kFmtTq4G32) return 160U;
    return 512U;
}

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

// Workspace layout inside a single 16 KB VECCALC TBuf (aligned to 32B):
//   Single-token quantize path uses [0..5120):
//     [    0 ..  1024) : f0      (256 floats)
//     [ 1024 ..  2048) : f1      (256 floats)
//     [ 2048 ..  3072) : f2      (256 floats)
//     [ 3072 ..  3584) : h0      (256 half)
//     [ 3584 ..  4608) : i0      (256 int32)
//     [ 4608 ..  5120) : metaF32 (128 floats)
//   4-token pure-vector batched dequantize path uses [0..16384):
//     [    0 ..  4096) : fTok    (1024 floats)
//     [ 4096 ..  8192) : fTmp    (1024 floats)
//     [ 8192 .. 10240) : brcbBuf (512 floats = 64 broadcast 32B blocks)
//     [10240 .. 11264) : dataU8  (1024 bytes contiguous payload)
//     [11264 .. 11776) : metaU8  (128B raw meta + 256B f32 meta)
//     [11776 .. 13824) : hBuf    (1024 half)
//     [13824 .. 15872) : iBuf    (512 int32)
constexpr uint32_t kVecWorkBytes = 16384U;

// Exact orthogonal self-inverse 32-point Walsh-Hadamard Transform across the 32 8-float (32B) blocks of x[0..255].
// Input: x[0..255], scratch: tmp[0..255]. Output written back to x[0..255] scaled by 1/sqrt(32).
QSA_KERNEL_INLINE void Wht32StridedInPlace(
    AscendC::LocalTensor<float> &x,
    AscendC::LocalTensor<float> &tmp)
{
    // Stage 0: stride 128 floats (16 blocks), 1 pair -> tmp
    AscendC::Add(tmp[0], x[0], x[128], 128);
    AscendC::Sub(tmp[128], x[0], x[128], 128);
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 1: stride 64 floats (8 blocks), 2 pairs -> x
    AscendC::Add(x[0], tmp[0], tmp[64], 64, 2, AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    AscendC::Sub(x[64], tmp[0], tmp[64], 64, 2, AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 2: stride 32 floats (4 blocks), 4 pairs -> tmp
    AscendC::Add(tmp[0], x[0], x[32], 32, 4, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    AscendC::Sub(tmp[32], x[0], x[32], 32, 4, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 3: stride 16 floats (2 blocks), 8 pairs -> x
    AscendC::Add(x[0], tmp[0], tmp[16], 16, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::Sub(x[16], tmp[0], tmp[16], 16, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 4: stride 8 floats (1 block = 32B), 16 pairs -> tmp
    AscendC::Add(tmp[0], x[0], x[8], 8, 16, AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
    AscendC::Sub(tmp[8], x[0], x[8], 8, 16, AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
    AscendC::PipeBarrier<PIPE_V>();

    // Normalize by 1/sqrt(32) -> x
    AscendC::Muls(x, tmp, kInvSqrt32, 256);
    AscendC::PipeBarrier<PIPE_V>();
}

// Quantize one 256-bf16 chunk (512 B at srcBf16) -> 288 B at dstU8 (256 B int8 + 8x fp32 scales)
QSA_KERNEL_INLINE void QuantizeChunkInt8G32(
    AscendC::LocalTensor<uint8_t> &dstU8,
    AscendC::LocalTensor<bfloat16_t> &srcBf16,
    AscendC::LocalTensor<uint8_t> &workU8)
{
    AscendC::LocalTensor<float> f0 = workU8.ReinterpretCast<float>();
    AscendC::LocalTensor<float> f1 = workU8[1024].ReinterpretCast<float>();
    AscendC::LocalTensor<float> f2 = workU8[2048].ReinterpretCast<float>();
    AscendC::LocalTensor<half> h0 = workU8[3072].ReinterpretCast<half>();

    AscendC::Cast(f0, srcBf16, AscendC::RoundMode::CAST_NONE, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Abs(f1, f0, 256);
    AscendC::PipeBarrier<PIPE_V>();

    // Fold 32 -> 16 -> 8 per group of 32 floats
    AscendC::Max(f2[0], f1[0], f1[16], 16, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(f1[0], f2[0], f2[8], 8, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::PipeBarrier<PIPE_V>();

    // Final 8-element reduction per group + scale store (V -> S sync ensures MTE2->V->S visibility!)
    AscendC::LocalTensor<float> dstScale = dstU8[256].ReinterpretCast<float>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (uint32_t g = 0; g < 8U; ++g) {
        uint32_t base = g * 32U;
        float mx = f1.GetValue(base);
        for (uint32_t j = 1U; j < 8U; ++j) {
            float v = f1.GetValue(base + j);
            if (v > mx) mx = v;
        }
        float scale = mx * (1.0f / 127.0f);
        if (scale < 1e-7f) scale = 1e-7f;
        dstScale.SetValue(g, scale);
        float invScale = 1.0f / scale;
        AscendC::Muls(f0[base], f0[base], invScale, 32);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_V>();

    // Clamp [-127, 127], cast float -> half -> int8 (100% exact for ints in [-127, 127])
    AscendC::Maxs(f0, f0, -127.0f, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(f0, f0, 127.0f, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(h0, f0, AscendC::RoundMode::CAST_RINT, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::LocalTensor<int8_t> dstI8 = dstU8.ReinterpretCast<int8_t>();
    AscendC::Cast(dstI8, h0, AscendC::RoundMode::CAST_RINT, 256);
    AscendC::PipeBarrier<PIPE_V>();
}

// Dequantize one 288 B INT8_G32 chunk at srcU8 -> 256 bf16 (512 B) at dstBf16
QSA_KERNEL_INLINE void DequantizeChunkInt8G32(
    AscendC::LocalTensor<bfloat16_t> &dstBf16,
    AscendC::LocalTensor<uint8_t> &srcU8,
    AscendC::LocalTensor<uint8_t> &workU8)
{
    AscendC::LocalTensor<float> f0 = workU8.ReinterpretCast<float>();
    AscendC::LocalTensor<half> h0 = workU8[3072].ReinterpretCast<half>();
    AscendC::LocalTensor<int8_t> srcI8 = srcU8.ReinterpretCast<int8_t>();
    AscendC::LocalTensor<float> srcScale = srcU8[256].ReinterpretCast<float>();

    AscendC::Cast(h0, srcI8, AscendC::RoundMode::CAST_NONE, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(f0, h0, AscendC::RoundMode::CAST_NONE, 256);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t g = 0; g < 8U; ++g) {
        float sc = srcScale.GetValue(g);
        AscendC::Muls(f0[g * 32U], f0[g * 32U], sc, 32);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dstBf16, f0, AscendC::RoundMode::CAST_RINT, 256);
    AscendC::PipeBarrier<PIPE_V>();
}

// Quantize one 256-bf16 chunk -> 160 B TQ4_G32 (WHT-32 + 8x Group-32 Asymmetric U4 [0..15] + 8x fp16 scale + 8x fp16 min)
// Packed byte layout: byte[j] = (u4[j] & 0xF) | (u4[j + 128] << 4) for j = 0..127.
QSA_KERNEL_INLINE void QuantizeChunkTq4G32(
    AscendC::LocalTensor<uint8_t> &dstU8,
    AscendC::LocalTensor<bfloat16_t> &srcBf16,
    AscendC::LocalTensor<uint8_t> &workU8)
{
    AscendC::LocalTensor<float> f0 = workU8.ReinterpretCast<float>();
    AscendC::LocalTensor<float> f1 = workU8[1024].ReinterpretCast<float>();
    AscendC::LocalTensor<float> f2 = workU8[2048].ReinterpretCast<float>();
    AscendC::LocalTensor<half> h0 = workU8[3072].ReinterpretCast<half>();

    AscendC::Cast(f0, srcBf16, AscendC::RoundMode::CAST_NONE, 256);
    AscendC::PipeBarrier<PIPE_V>();

    // Orthogonal strided WHT-32 destroys channel outliers across all 256 dims
    Wht32StridedInPlace(f0, f1);

    // Group-32 Max -> f1[g*32 + 0..7]
    AscendC::Max(f2[0], f0[0], f0[16], 16, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(f1[0], f2[0], f2[8], 8, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::PipeBarrier<PIPE_V>();

    // Group-32 Min -> f2[g*32 + 0..7]
    AscendC::Min(f2[16], f0[0], f0[16], 16, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Min(f2[0], f2[16], f2[24], 8, 8, AscendC::BinaryRepeatParams(1, 1, 1, 4, 4, 4));
    AscendC::PipeBarrier<PIPE_V>();

    // Compute 8 scales & mins in f32, cast to fp16 in dstU8[128..160), and normalize each group to [0, 15]
    AscendC::LocalTensor<int32_t> i0 = workU8[3584].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<float> metaF32 = workU8[4608].ReinterpretCast<float>(); // [0..7]=scale, [8..15]=min
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (uint32_t g = 0; g < 8U; ++g) {
        uint32_t base = g * 32U;
        float mx = f1.GetValue(base);
        float mn = f2.GetValue(base);
        for (uint32_t j = 1U; j < 8U; ++j) {
            float vx = f1.GetValue(base + j);
            float vn = f2.GetValue(base + j);
            if (vx > mx) mx = vx;
            if (vn < mn) mn = vn;
        }
        float sc = (mx - mn) * (1.0f / 15.0f);
        if (sc < 1e-5f) sc = 1e-5f;
        metaF32.SetValue(g, sc);
        metaF32.SetValue(8U + g, mn);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    // Store 16 fp16 values (8 scales + 8 mins = 32 B) at dstU8[128..160)
    AscendC::LocalTensor<half> dstMetaH = dstU8[128].ReinterpretCast<half>();
    AscendC::Cast(dstMetaH, metaF32, AscendC::RoundMode::CAST_RINT, 16);
    AscendC::PipeBarrier<PIPE_V>();
    // Round-trip fp16 meta back to f32 so quantization uses exact stored scale/min
    AscendC::Cast(metaF32, dstMetaH, AscendC::RoundMode::CAST_NONE, 16);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    for (uint32_t g = 0; g < 8U; ++g) {
        uint32_t base = g * 32U;
        float sc = metaF32.GetValue(g);
        if (sc < 1e-5f) sc = 1e-5f;
        float mn = metaF32.GetValue(8U + g);
        float invSc = 1.0f / sc;
        AscendC::Adds(f0[base], f0[base], -mn, 32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(f0[base], f0[base], invSc, 32);
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Round & clamp to EXACT integer floats in {0, 1, ..., 15} via float -> int32 -> float!
    AscendC::Maxs(f0, f0, 0.0f, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(f0, f0, 15.0f, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(i0, f0, AscendC::RoundMode::CAST_RINT, 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(f0, i0, AscendC::RoundMode::CAST_NONE, 256); // exact integer floats in [0..15]
    AscendC::PipeBarrier<PIPE_V>();

    // Pack byte[j] = lo[j] + 16 * hi[j] into dstU8[0..127]
    AscendC::Muls(f1[0], f0[128], 16.0f, 128);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(f2[0], f0[0], f1[0], 128);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(h0[0], f2[0], AscendC::RoundMode::CAST_RINT, 128);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dstU8, h0[0], AscendC::RoundMode::CAST_RINT, 128);
    AscendC::PipeBarrier<PIPE_V>();
}

// Dequantize one 160 B TQ4_G32 chunk at srcU8 -> 256 bf16 (512 B) at dstBf16
QSA_KERNEL_INLINE void DequantizeChunkTq4G32(
    AscendC::LocalTensor<bfloat16_t> &dstBf16,
    AscendC::LocalTensor<uint8_t> &srcU8,
    AscendC::LocalTensor<uint8_t> &workU8)
{
    AscendC::LocalTensor<float> f0 = workU8.ReinterpretCast<float>();
    AscendC::LocalTensor<float> f1 = workU8[1024].ReinterpretCast<float>();
    AscendC::LocalTensor<float> f2 = workU8[2048].ReinterpretCast<float>();
    AscendC::LocalTensor<half> h0 = workU8[3072].ReinterpretCast<half>();
    AscendC::LocalTensor<int32_t> i0 = workU8[3584].ReinterpretCast<int32_t>();
    AscendC::LocalTensor<float> metaF32 = workU8[4608].ReinterpretCast<float>();

    // Unpack 128 uint8 -> f0[0..127] (low nibble) and f0[128..255] (high nibble)
    AscendC::Cast(h0[0], srcU8, AscendC::RoundMode::CAST_NONE, 128);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(f2[0], h0[0], AscendC::RoundMode::CAST_NONE, 128);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(f1[0], f2[0], 0.0625f, 128); // p / 16.0 (exact binary exponent shift)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(i0, f1[0], AscendC::RoundMode::CAST_FLOOR, 128); // exact hi = floor(p / 16)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(f0[128], i0, AscendC::RoundMode::CAST_NONE, 128); // hi in f0[128..255]
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(f1[0], f0[128], -16.0f, 128);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(f0[0], f2[0], f1[0], 128); // lo = p - 16 * hi in f0[0..127]

    // Cast 16 fp16 metadata -> f32
    AscendC::LocalTensor<half> srcMetaH = srcU8[128].ReinterpretCast<half>();
    AscendC::Cast(metaF32, srcMetaH, AscendC::RoundMode::CAST_NONE, 16);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t g = 0; g < 8U; ++g) {
        uint32_t base = g * 32U;
        float sc = metaF32.GetValue(g);
        float mn = metaF32.GetValue(8U + g);
        AscendC::Muls(f0[base], f0[base], sc, 32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(f0[base], f0[base], mn, 32);
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Self-inverse WHT-32 back to original attention space
    Wht32StridedInPlace(f0, f1);

    AscendC::Cast(dstBf16, f0, AscendC::RoundMode::CAST_RINT, 256);
    AscendC::PipeBarrier<PIPE_V>();
}

QSA_KERNEL_INLINE void QuantizeToken(
    AscendC::LocalTensor<uint8_t> &dstU8,
    AscendC::LocalTensor<uint8_t> &srcBf16U8,
    AscendC::LocalTensor<uint8_t> &workU8,
    uint32_t nChunks256,
    uint32_t fmt)
{
    uint32_t cBytes = FmtChunkBytes(fmt);
    for (uint32_t c = 0; c < nChunks256; ++c) {
        AscendC::LocalTensor<uint8_t> dstSlice = dstU8[c * cBytes];
        AscendC::LocalTensor<bfloat16_t> srcSlice = srcBf16U8[c * 512U].ReinterpretCast<bfloat16_t>();
        if (fmt == kFmtInt8G32) {
            QuantizeChunkInt8G32(dstSlice, srcSlice, workU8);
        } else {
            QuantizeChunkTq4G32(dstSlice, srcSlice, workU8);
        }
    }
}

// Pure-vector 4-token batched orthogonal WHT-32 (1024 floats = 4 x 256) at 100% 64-lane SIMD!
// Input: x[0..1023], scratch: tmp[0..1023]. Output written back to x[0..1023] scaled by 1/sqrt(32).
QSA_KERNEL_INLINE void Wht32Batched4InPlace(
    AscendC::LocalTensor<float> &x,
    AscendC::LocalTensor<float> &tmp)
{
    // Stage 0: stride 128 floats (16 blocks), 4 tokens x 128 floats -> tmp
    AscendC::Add(tmp[0],   x[0],  x[128], 64, 4, AscendC::BinaryRepeatParams(1, 1, 1, 32, 32, 32));
    AscendC::Add(tmp[64],  x[64], x[192], 64, 4, AscendC::BinaryRepeatParams(1, 1, 1, 32, 32, 32));
    AscendC::Sub(tmp[128], x[0],  x[128], 64, 4, AscendC::BinaryRepeatParams(1, 1, 1, 32, 32, 32));
    AscendC::Sub(tmp[192], x[64], x[192], 64, 4, AscendC::BinaryRepeatParams(1, 1, 1, 32, 32, 32));
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 1: stride 64 floats (8 blocks), 8 pairs across 4 tokens -> x
    AscendC::Add(x[0],  tmp[0], tmp[64], 64, 8, AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    AscendC::Sub(x[64], tmp[0], tmp[64], 64, 8, AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 2: stride 32 floats (4 blocks), 16 pairs across 4 tokens -> tmp
    AscendC::Add(tmp[0],  x[0], x[32], 32, 16, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    AscendC::Sub(tmp[32], x[0], x[32], 32, 16, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 3: stride 16 floats (2 blocks), 32 pairs across 4 tokens at full 64-lane SIMD -> x
    AscendC::Add(x[0],  tmp[0], tmp[16], 64, 4, AscendC::BinaryRepeatParams(4, 4, 4, 32, 32, 32));
    AscendC::Add(x[8],  tmp[8], tmp[24], 64, 4, AscendC::BinaryRepeatParams(4, 4, 4, 32, 32, 32));
    AscendC::Sub(x[16], tmp[0], tmp[16], 64, 4, AscendC::BinaryRepeatParams(4, 4, 4, 32, 32, 32));
    AscendC::Sub(x[24], tmp[8], tmp[24], 64, 4, AscendC::BinaryRepeatParams(4, 4, 4, 32, 32, 32));
    AscendC::PipeBarrier<PIPE_V>();

    // Stage 4: stride 8 floats (1 block = 32B), 64 pairs across 4 tokens at full 64-lane SIMD -> tmp
    AscendC::Add(tmp[0], x[0], x[8], 64, 8, AscendC::BinaryRepeatParams(2, 2, 2, 16, 16, 16));
    AscendC::Sub(tmp[8], x[0], x[8], 64, 8, AscendC::BinaryRepeatParams(2, 2, 2, 16, 16, 16));
    AscendC::PipeBarrier<PIPE_V>();

    // Normalize by 1/sqrt(32) -> x
    AscendC::Muls(x, tmp, kInvSqrt32, 1024);
    AscendC::PipeBarrier<PIPE_V>();
}

// Pure-vector 4-token batched INT8_G32 dequant (4 x 288 B = 1152 B -> 1024 bf16 = 2048 B).
// ZERO V_S barriers, ZERO scalar loops, ONE Brcb + ONE 32-repeat vector Mul!
QSA_KERNEL_INLINE void DequantizeGroup4Int8G32(
    AscendC::LocalTensor<bfloat16_t> &dstBf16,
    AscendC::LocalTensor<uint8_t> &srcCompU8,
    AscendC::LocalTensor<uint8_t> &workU8)
{
    AscendC::LocalTensor<float> fTok = workU8.ReinterpretCast<float>();
    AscendC::LocalTensor<float> brcbBuf = workU8[8192].ReinterpretCast<float>();
    AscendC::LocalTensor<uint8_t> dataU8 = workU8[10240];
    AscendC::LocalTensor<float> metaF32 = workU8[11264].ReinterpretCast<float>();
    AscendC::LocalTensor<half> hBuf = workU8[11776].ReinterpretCast<half>();

    // 1. De-interleave 4 tokens x (256 B int8 | 32 B scales) in UB (8 vector cycles total)
    AscendC::LocalTensor<uint16_t> srcU16 = srcCompU8.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> dstDataU16 = dataU8.ReinterpretCast<uint16_t>();
    AscendC::Copy(dstDataU16, srcU16, 128, 4, AscendC::CopyRepeatParams(1, 1, 8, 9));

    AscendC::LocalTensor<float> srcScaleF32 = srcCompU8[256].ReinterpretCast<float>();
    AscendC::Copy(metaF32, srcScaleF32, 8, 4, AscendC::CopyRepeatParams(1, 1, 1, 9));
    AscendC::PipeBarrier<PIPE_V>();

    // 2. Cast 1024 int8 -> half -> float AND broadcast 32 scales -> 32 blocks
    AscendC::LocalTensor<int8_t> dataI8 = dataU8.ReinterpretCast<int8_t>();
    AscendC::Cast(hBuf, dataI8, AscendC::RoundMode::CAST_NONE, 1024);
    AscendC::Brcb(brcbBuf, metaF32, 4, AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Cast(fTok, hBuf, AscendC::RoundMode::CAST_NONE, 1024);
    AscendC::PipeBarrier<PIPE_V>();

    // 3. Scale ALL 32 groups of 32 floats in ONE hardware vector instruction!
    AscendC::Mul(fTok, fTok, brcbBuf, 32, 32, AscendC::BinaryRepeatParams(1, 1, 0, 4, 4, 1));
    AscendC::PipeBarrier<PIPE_V>();

    // 4. Cast 1024 float -> bfloat16
    AscendC::Cast(dstBf16, fTok, AscendC::RoundMode::CAST_RINT, 1024);
    AscendC::PipeBarrier<PIPE_V>();
}

// Pure-vector 4-token batched TQ4_G32 dequant (4 x 160 B = 640 B -> 1024 bf16 = 2048 B).
// ZERO V_S barriers, ZERO scalar loops, 64-lane SIMD WHT-32 across all 4 tokens!
QSA_KERNEL_INLINE void DequantizeGroup4Tq4G32(
    AscendC::LocalTensor<bfloat16_t> &dstBf16,
    AscendC::LocalTensor<uint8_t> &srcCompU8,
    AscendC::LocalTensor<uint8_t> &workU8)
{
    AscendC::LocalTensor<float> fTok = workU8.ReinterpretCast<float>();
    AscendC::LocalTensor<float> fTmp = workU8[4096].ReinterpretCast<float>();
    AscendC::LocalTensor<float> brcbBuf = workU8[8192].ReinterpretCast<float>();
    AscendC::LocalTensor<uint8_t> dataU8 = workU8[10240];
    AscendC::LocalTensor<half> metaH = workU8[11264].ReinterpretCast<half>();
    AscendC::LocalTensor<float> metaF32 = workU8[11392].ReinterpretCast<float>(); // 256B = 64 floats
    AscendC::LocalTensor<half> hBuf = workU8[11776].ReinterpretCast<half>();
    AscendC::LocalTensor<int32_t> iBuf = workU8[13824].ReinterpretCast<int32_t>();

    // 1. De-interleave 4 tokens x (128 B u4 | 32 B fp16 meta) in UB
    AscendC::LocalTensor<uint16_t> srcU16 = srcCompU8.ReinterpretCast<uint16_t>();
    AscendC::LocalTensor<uint16_t> dstDataU16 = dataU8.ReinterpretCast<uint16_t>();
    AscendC::Copy(dstDataU16, srcU16, 64, 4, AscendC::CopyRepeatParams(1, 1, 4, 5));

    AscendC::LocalTensor<half> srcMetaH = srcCompU8[128].ReinterpretCast<half>();
    AscendC::Copy(metaH, srcMetaH, 16, 4, AscendC::CopyRepeatParams(1, 1, 1, 5));
    AscendC::PipeBarrier<PIPE_V>();

    // 2. Unpack ALL 512 packed uint8 -> lo (fTmp[0..511]) and hi (fTmp[512..1023])
    //    Also cast 64 fp16 meta -> 64 fp32 -> Brcb 64 blocks!
    AscendC::Cast(hBuf, dataU8, AscendC::RoundMode::CAST_NONE, 512);
    AscendC::Cast(metaF32, metaH, AscendC::RoundMode::CAST_NONE, 64);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Cast(fTmp[0], hBuf, AscendC::RoundMode::CAST_NONE, 512);
    AscendC::Brcb(brcbBuf, metaF32, 8, AscendC::BrcbRepeatParams(1, 8));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Muls(fTmp[512], fTmp[0], 0.0625f, 512);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(iBuf, fTmp[512], AscendC::RoundMode::CAST_FLOOR, 512);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(fTmp[512], iBuf, AscendC::RoundMode::CAST_NONE, 512); // hi in fTmp[512..1023]
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(fTok[512], fTmp[512], -16.0f, 512);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(fTmp[0], fTmp[0], fTok[512], 512); // lo in fTmp[0..511]
    AscendC::PipeBarrier<PIPE_V>();

    // 3. Re-interleave (lo[t*128], hi[t*128]) -> fTok[t*256 .. t*256+255]
    AscendC::Copy(fTok[0],   fTmp[0],   64, 4, AscendC::CopyRepeatParams(1, 1, 32, 16));
    AscendC::Copy(fTok[64],  fTmp[64],  64, 4, AscendC::CopyRepeatParams(1, 1, 32, 16));
    AscendC::Copy(fTok[128], fTmp[512], 64, 4, AscendC::CopyRepeatParams(1, 1, 32, 16));
    AscendC::Copy(fTok[192], fTmp[576], 64, 4, AscendC::CopyRepeatParams(1, 1, 32, 16));
    AscendC::PipeBarrier<PIPE_V>();

    // 4. Dequantize ALL 4 tokens x 8 groups of 32 floats with ZERO scalar reads
    for (uint32_t t = 0; t < 4U; ++t) {
        AscendC::Mul(fTok[t * 256U], fTok[t * 256U], brcbBuf[t * 128U], 32, 8, AscendC::BinaryRepeatParams(1, 1, 0, 4, 4, 1));
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t t = 0; t < 4U; ++t) {
        AscendC::Add(fTok[t * 256U], fTok[t * 256U], brcbBuf[t * 128U + 64U], 32, 8, AscendC::BinaryRepeatParams(1, 1, 0, 4, 4, 1));
    }
    AscendC::PipeBarrier<PIPE_V>();

    // 5. Batched 64-lane SIMD Inverse WHT-32 across all 4 tokens
    Wht32Batched4InPlace(fTok, fTmp);

    // 6. Cast 1024 float -> bfloat16
    AscendC::Cast(dstBf16, fTok, AscendC::RoundMode::CAST_RINT, 1024);
    AscendC::PipeBarrier<PIPE_V>();
}

QSA_KERNEL_INLINE void DequantizeGroupHalf(
    AscendC::LocalTensor<uint8_t> &dstBf16U8,
    AscendC::LocalTensor<uint8_t> &srcCompU8,
    AscendC::LocalTensor<uint8_t> &workU8,
    uint32_t nChunks256,
    uint32_t fmt)
{
    if (nChunks256 == 1U) {
        AscendC::LocalTensor<bfloat16_t> dstBf16 = dstBf16U8.ReinterpretCast<bfloat16_t>();
        if (fmt == kFmtInt8G32) {
            DequantizeGroup4Int8G32(dstBf16, srcCompU8, workU8);
        } else {
            DequantizeGroup4Tq4G32(dstBf16, srcCompU8, workU8);
        }
        return;
    }
    uint32_t cBytes = FmtChunkBytes(fmt);
    uint32_t tokCompBytes = nChunks256 * cBytes;
    uint32_t tokBf16Bytes = nChunks256 * 512U;
    for (uint32_t lane = 0; lane < 4U; ++lane) {
        for (uint32_t c = 0; c < nChunks256; ++c) {
            AscendC::LocalTensor<uint8_t> srcSlice = srcCompU8[lane * tokCompBytes + c * cBytes];
            AscendC::LocalTensor<bfloat16_t> dstSlice = dstBf16U8[lane * tokBf16Bytes + c * 512U].ReinterpretCast<bfloat16_t>();
            if (fmt == kFmtInt8G32) {
                DequantizeChunkInt8G32(dstSlice, srcSlice, workU8);
            } else {
                DequantizeChunkTq4G32(dstSlice, srcSlice, workU8);
            }
        }
    }
}

// ============================================================================
// 1. QsaDvaKvStoreV2Kernel (supports BF16 coalesced + on-the-fly INT8/K8V4/K4V4)
// ============================================================================
class QsaDvaKvStoreV2Kernel {
public:
    QSA_KERNEL_INLINE void Init(
        AscendC::TPipe *pipe,
        GM_ADDR key_gm, GM_ADDR val_gm, GM_ADDR slot_mapping_gm,
        GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
        uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
        uint32_t token_elems, uint32_t kv_mode,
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
        tokenElems_ = token_elems;
        nChunks256_ = token_elems / 256U;
        bf16TokBytes_ = token_elems * 2U;
        kvMode_ = kv_mode;
        l1IsBf16_ = ModeL1IsBf16(kv_mode);
        kFmt_ = ModeToKFmt(kv_mode);
        vFmt_ = ModeToVFmt(kv_mode);
        kTokBytes_ = (kv_mode == 0U) ? bf16TokBytes_ : (nChunks256_ * FmtChunkBytes(kFmt_));
        vTokBytes_ = (kv_mode == 0U) ? bf16TokBytes_ : (nChunks256_ * FmtChunkBytes(vFmt_));
        dvaKGrpBytes_ = 4U * kTokBytes_;
        dvaVGrpBytes_ = 4U * vTokBytes_;
        dvaGrpTotalBytes_ = dvaKGrpBytes_ + dvaVGrpBytes_;
        keyRowStrideBytes_ = key_row_stride_bytes;
        valRowStrideBytes_ = val_row_stride_bytes;
        slotIsInt32_ = (slot_is_int32 != 0U);
        kvContiguous_ = (keyRowStrideBytes_ == bf16TokBytes_ && valRowStrideBytes_ == bf16TokBytes_);

        pipe_->InitBuffer(slotBuf_, kStoreBatchTokens * sizeof(int64_t) + 64);
        if (kvMode_ == 0U) {
            pipe_->InitBuffer(bf16Que_, 2, kStoreBf16BufBytes);
        } else {
            if (l1IsBf16_) {
                pipe_->InitBuffer(bf16Que_, 2, kStoreHybridBf16BufBytes);
            }
            pipe_->InitBuffer(inQue_, 2, 2048);  // holds K+V BF16 for 1 token (up to H_kv=2: 2048 B)
            pipe_->InitBuffer(outQue_, 2, 2048); // holds K+V compressed for 1 token
            pipe_->InitBuffer(vecWorkBuf_, kVecWorkBytes);
        }
    }

    QSA_KERNEL_INLINE int64_t GetSlot(
        AscendC::LocalTensor<int64_t> &slot64,
        AscendC::LocalTensor<int32_t> &slot32,
        uint32_t idx) const
    {
        return slotIsInt32_ ? static_cast<int64_t>(slot32.GetValue(idx)) : slot64.GetValue(idx);
    }

    QSA_KERNEL_INLINE void ProcessBf16(uint32_t start, uint32_t end)
    {
        AscendC::LocalTensor<int64_t> slot64 = slotBuf_.Get<int64_t>();
        AscendC::LocalTensor<int32_t> slot32 = slotBuf_.Get<int32_t>();
        AscendC::GlobalTensor<uint8_t> srcGm, dstGm;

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
                if (s0 < 0 || static_cast<uint64_t>(s0) >= maxSlots_) { i++; continue; }
                uint64_t u0 = static_cast<uint64_t>(s0);
                uint32_t run = 1;
                uint64_t kDst = 0ULL, vDst = 0ULL;

                if (u0 < hbmSlots_) {
                    if (kvContiguous_) {
                        while (i + run < batch && (run + 1U) * bf16TokBytes_ <= kStoreBf16BufBytes) {
                            int64_t sn = GetSlot(slot64, slot32, i + run);
                            if (sn == s0 + static_cast<int64_t>(run) && static_cast<uint64_t>(sn) < hbmSlots_) run++;
                            else break;
                        }
                    }
                    kDst = hbmKAddr_ + u0 * static_cast<uint64_t>(bf16TokBytes_);
                    vDst = hbmVAddr_ + u0 * static_cast<uint64_t>(bf16TokBytes_);
                } else {
                    uint64_t dvaSlot0 = u0 - hbmSlots_;
                    uint64_t grp0 = dvaSlot0 >> 2;
                    uint64_t lane0 = dvaSlot0 & 3ULL;
                    if (kvContiguous_) {
                        while (i + run < batch && (lane0 + run) < 4ULL) {
                            int64_t sn = GetSlot(slot64, slot32, i + run);
                            if (sn == s0 + static_cast<int64_t>(run) && static_cast<uint64_t>(sn) < maxSlots_) run++;
                            else break;
                        }
                    }
                    kDst = dvaBase_ + grp0 * static_cast<uint64_t>(dvaGrpTotalBytes_) + lane0 * bf16TokBytes_;
                    vDst = kDst + dvaKGrpBytes_;
                }

                uint32_t copyBytes = run * bf16TokBytes_;
                uint64_t kSrcOff = static_cast<uint64_t>(cur + i) * keyRowStrideBytes_;
                uint64_t vSrcOff = static_cast<uint64_t>(cur + i) * valRowStrideBytes_;

                // Overlap K MTE3 store with V MTE2 load via depth-2 queue!
                AscendC::LocalTensor<uint8_t> kBuf = bf16Que_.AllocTensor<uint8_t>();
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(keyAddr_ + kSrcOff), copyBytes);
                GmToUbPad(kBuf, srcGm, copyBytes);
                bf16Que_.EnQue(kBuf);

                AscendC::LocalTensor<uint8_t> vBuf = bf16Que_.AllocTensor<uint8_t>();
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(valAddr_ + vSrcOff), copyBytes);
                GmToUbPad(vBuf, srcGm, copyBytes);
                bf16Que_.EnQue(vBuf);

                kBuf = bf16Que_.DeQue<uint8_t>();
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(kDst), copyBytes);
                UbToGmPad(dstGm, kBuf, copyBytes);
                bf16Que_.FreeTensor(kBuf);

                vBuf = bf16Que_.DeQue<uint8_t>();
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(vDst), copyBytes);
                UbToGmPad(dstGm, vBuf, copyBytes);
                bf16Que_.FreeTensor(vBuf);

                i += run;
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            cur += batch;
        }
    }

    QSA_KERNEL_INLINE void ProcessCompressed(uint32_t start, uint32_t end)
    {
        AscendC::LocalTensor<int64_t> slot64 = slotBuf_.Get<int64_t>();
        AscendC::LocalTensor<int32_t> slot32 = slotBuf_.Get<int32_t>();
        AscendC::LocalTensor<uint8_t> workU8 = vecWorkBuf_.Get<uint8_t>();
        AscendC::GlobalTensor<uint8_t> srcGm, dstGm;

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
                if (s0 < 0 || static_cast<uint64_t>(s0) >= maxSlots_) { i++; continue; }
                uint64_t u0 = static_cast<uint64_t>(s0);

                // Hybrid L1 BF16 fast path: zero-quantization coalesced DMA straight into HBM!
                if (l1IsBf16_ && u0 < hbmSlots_) {
                    uint32_t run = 1;
                    if (kvContiguous_) {
                        while (i + run < batch && (run + 1U) * bf16TokBytes_ <= kStoreHybridBf16BufBytes) {
                            int64_t sn = GetSlot(slot64, slot32, i + run);
                            if (sn == s0 + static_cast<int64_t>(run) && static_cast<uint64_t>(sn) < hbmSlots_) run++;
                            else break;
                        }
                    }
                    uint32_t copyBytes = run * bf16TokBytes_;
                    uint64_t kSrcOff = static_cast<uint64_t>(cur + i) * keyRowStrideBytes_;
                    uint64_t vSrcOff = static_cast<uint64_t>(cur + i) * valRowStrideBytes_;
                    uint64_t kDst = hbmKAddr_ + u0 * static_cast<uint64_t>(bf16TokBytes_);
                    uint64_t vDst = hbmVAddr_ + u0 * static_cast<uint64_t>(bf16TokBytes_);

                    AscendC::LocalTensor<uint8_t> kBuf = bf16Que_.AllocTensor<uint8_t>();
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(keyAddr_ + kSrcOff), copyBytes);
                    GmToUbPad(kBuf, srcGm, copyBytes);
                    bf16Que_.EnQue(kBuf);

                    AscendC::LocalTensor<uint8_t> vBuf = bf16Que_.AllocTensor<uint8_t>();
                    srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(valAddr_ + vSrcOff), copyBytes);
                    GmToUbPad(vBuf, srcGm, copyBytes);
                    bf16Que_.EnQue(vBuf);

                    kBuf = bf16Que_.DeQue<uint8_t>();
                    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(kDst), copyBytes);
                    UbToGmPad(dstGm, kBuf, copyBytes);
                    bf16Que_.FreeTensor(kBuf);

                    vBuf = bf16Que_.DeQue<uint8_t>();
                    dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(vDst), copyBytes);
                    UbToGmPad(dstGm, vBuf, copyBytes);
                    bf16Que_.FreeTensor(vBuf);

                    i += run;
                    continue;
                }

                uint64_t kDst = 0ULL, vDst = 0ULL;
                if (u0 < hbmSlots_) {
                    kDst = hbmKAddr_ + u0 * static_cast<uint64_t>(kTokBytes_);
                    vDst = hbmVAddr_ + u0 * static_cast<uint64_t>(vTokBytes_);
                } else {
                    uint64_t dvaSlot = u0 - hbmSlots_;
                    uint64_t grp = dvaSlot >> 2;
                    uint64_t lane = dvaSlot & 3ULL;
                    kDst = dvaBase_ + grp * static_cast<uint64_t>(dvaGrpTotalBytes_) + lane * kTokBytes_;
                    vDst = dvaBase_ + grp * static_cast<uint64_t>(dvaGrpTotalBytes_) + dvaKGrpBytes_ + lane * vTokBytes_;
                }

                uint64_t kSrcOff = static_cast<uint64_t>(cur + i) * keyRowStrideBytes_;
                uint64_t vSrcOff = static_cast<uint64_t>(cur + i) * valRowStrideBytes_;

                // CopyIn K+V BF16
                AscendC::LocalTensor<uint8_t> inBuf = inQue_.AllocTensor<uint8_t>();
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(keyAddr_ + kSrcOff), bf16TokBytes_);
                GmToUbPad(inBuf, srcGm, bf16TokBytes_);
                AscendC::LocalTensor<uint8_t> inV = inBuf[bf16TokBytes_];
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(valAddr_ + vSrcOff), bf16TokBytes_);
                GmToUbPad(inV, srcGm, bf16TokBytes_);
                inQue_.EnQue(inBuf);

                // Compute Quantize K & V in UB
                inBuf = inQue_.DeQue<uint8_t>();
                AscendC::LocalTensor<uint8_t> outBuf = outQue_.AllocTensor<uint8_t>();
                AscendC::LocalTensor<uint8_t> inV2 = inBuf[bf16TokBytes_];
                AscendC::LocalTensor<uint8_t> outV = outBuf[kTokBytes_];
                QuantizeToken(outBuf, inBuf, workU8, nChunks256_, kFmt_);
                QuantizeToken(outV, inV2, workU8, nChunks256_, vFmt_);
                inQue_.FreeTensor(inBuf);
                outQue_.EnQue(outBuf);

                // CopyOut compressed K & V
                outBuf = outQue_.DeQue<uint8_t>();
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(kDst), kTokBytes_);
                UbToGmPad(dstGm, outBuf, kTokBytes_);
                AscendC::LocalTensor<uint8_t> outV2 = outBuf[kTokBytes_];
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(vDst), vTokBytes_);
                UbToGmPad(dstGm, outV2, vTokBytes_);
                outQue_.FreeTensor(outBuf);

                i++;
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            cur += batch;
        }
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
        if (kvMode_ == 0U) ProcessBf16(start, end);
        else ProcessCompressed(start, end);
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> slotBuf_, vecWorkBuf_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> bf16Que_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQue_;
    uint32_t aivNum_, aivIdx_;
    uint64_t keyAddr_, valAddr_, slotAddr_, hbmKAddr_, hbmVAddr_, hbmSlots_, dvaBase_, maxSlots_;
    uint64_t keyRowStrideBytes_, valRowStrideBytes_;
    uint32_t numTokens_, tokenElems_, nChunks256_, bf16TokBytes_, kvMode_, kFmt_, vFmt_;
    uint32_t kTokBytes_, vTokBytes_, dvaKGrpBytes_, dvaVGrpBytes_, dvaGrpTotalBytes_;
    bool l1IsBf16_, slotIsInt32_, kvContiguous_;
};

// ============================================================================
// 2. QsaDvaKvGatherDecodeV2Kernel
//    - Adaptive 2D AIV team scheduling (block-contiguous rows -> 87.5% BT hit on DFlash2!)
//    - True hardware double-buffered pipelining (MTE2 || VEC || MTE3)
//    - Transparent on-the-fly INT8 / K8V4-TQ / K4V4-TQ dequant -> BF16 GBSA scratch!
// ============================================================================
class QsaDvaKvGatherDecodeV2Kernel {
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
        uint32_t token_elems, uint32_t kv_mode)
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
        tokenElems_ = token_elems;
        nChunks256_ = token_elems / 256U;
        bf16TokBytes_ = token_elems * 2U;
        bf16GrpHalfBytes_ = 4U * bf16TokBytes_;
        scratchRowBytes_ = static_cast<uint64_t>(scratch_pages_per_row) * 32ULL * static_cast<uint64_t>(bf16GrpHalfBytes_);

        kvMode_ = kv_mode;
        l1IsBf16_ = ModeL1IsBf16(kv_mode);
        kFmt_ = ModeToKFmt(kv_mode);
        vFmt_ = ModeToVFmt(kv_mode);
        l1KGrpBytes_ = l1IsBf16_ ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(kFmt_));
        l1VGrpBytes_ = l1IsBf16_ ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(vFmt_));
        dvaKGrpBytes_ = (kv_mode == 0U) ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(kFmt_));
        dvaVGrpBytes_ = (kv_mode == 0U) ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(vFmt_));
        dvaGrpTotalBytes_ = dvaKGrpBytes_ + dvaVGrpBytes_;

        if (kvMode_ == 0U) {
            pipe_->InitBuffer(bf16Que_, 2, kMaxGroupTotalBytes);
        } else {
            pipe_->InitBuffer(inQue_, 2, kMaxGroupTotalBytes);
            pipe_->InitBuffer(outQue_, 2, kMaxGroupTotalBytes);
            pipe_->InitBuffer(vecWorkBuf_, kVecWorkBytes);
        }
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
        if (logPage < 0 || static_cast<uint32_t>(logPage) >= tableCols_) return 0;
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
        if (p < 0 || static_cast<uint32_t>(p) >= maxPhysPages_) return 0;
        return p;
    }

    QSA_KERNEL_INLINE void LoadGroupIntoUb(
        AscendC::LocalTensor<uint8_t> &dstUb,
        int32_t physPage,
        int32_t inPageG)
    {
        if (static_cast<uint32_t>(physPage) < hbmPhysPages_) {
            uint64_t idxG = static_cast<uint64_t>(physPage) * 32ULL + static_cast<uint64_t>(inPageG);
            AscendC::GlobalTensor<uint8_t> srcKGm, srcVGm;
            srcKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmKAddr_ + idxG * l1KGrpBytes_), l1KGrpBytes_);
            srcVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmVAddr_ + idxG * l1VGrpBytes_), l1VGrpBytes_);
            GmToUbPad(dstUb, srcKGm, l1KGrpBytes_);
            AscendC::LocalTensor<uint8_t> dstV = dstUb[l1KGrpBytes_];
            GmToUbPad(dstV, srcVGm, l1VGrpBytes_);
        } else {
            uint64_t dvaPage = static_cast<uint64_t>(physPage) - static_cast<uint64_t>(hbmPhysPages_);
            uint64_t srcDva = dvaBase_ + (dvaPage * 32ULL + static_cast<uint64_t>(inPageG)) * static_cast<uint64_t>(dvaGrpTotalBytes_);
            AscendC::GlobalTensor<uint8_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(srcDva), dvaGrpTotalBytes_);
            GmToUbPad(dstUb, srcGm, dvaGrpTotalBytes_);
        }
    }

    QSA_KERNEL_INLINE void StoreBf16GroupOut(
        AscendC::LocalTensor<uint8_t> &srcUb,
        uint64_t dstK,
        uint64_t dstV)
    {
        AscendC::GlobalTensor<uint8_t> dstKGm, dstVGm;
        dstKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstK), bf16GrpHalfBytes_);
        dstVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstV), bf16GrpHalfBytes_);
        UbToGmPad(dstKGm, srcUb, bf16GrpHalfBytes_);
        AscendC::LocalTensor<uint8_t> srcV = srcUb[bf16GrpHalfBytes_];
        UbToGmPad(dstVGm, srcV, bf16GrpHalfBytes_);
    }

    QSA_KERNEL_INLINE void ProcessRowGroupsPipelined(
        AscendC::LocalTensor<int32_t> &validG,
        AscendC::LocalTensor<int32_t> &btLocal,
        AscendC::LocalTensor<int32_t> &sc,
        int32_t req,
        uint32_t cachedBtCols,
        uint32_t validCnt,
        int32_t maxFullGroup,
        uint32_t totalJobs,
        uint64_t rowDstKBase,
        uint64_t rowDstVBase,
        uint32_t laneInTeam,
        uint32_t teamSize)
    {
        if (laneInTeam >= totalJobs) return;

        if (kvMode_ == 0U) {
            // 2-stage software-pipelined BF16 path: overlap MTE2(next) with MTE3(prev)!
            uint32_t kPrev = laneInTeam;
            int32_t origG0 = (kPrev < validCnt) ? validG.GetValue(kPrev) : maxFullGroup;
            int32_t phys0 = LookupPhysPageSafe(btLocal, sc, req, origG0 >> 5, cachedBtCols);
            AscendC::LocalTensor<uint8_t> buf0 = bf16Que_.AllocTensor<uint8_t>();
            LoadGroupIntoUb(buf0, phys0, origG0 & 31);
            bf16Que_.EnQue(buf0);

            for (uint32_t k = laneInTeam + teamSize; k < totalJobs; k += teamSize) {
                // Issue MTE2 load for k BEFORE draining MTE3 for kPrev -> true MTE2 || MTE3 overlap!
                int32_t origG = (k < validCnt) ? validG.GetValue(k) : maxFullGroup;
                int32_t phys = LookupPhysPageSafe(btLocal, sc, req, origG >> 5, cachedBtCols);
                AscendC::LocalTensor<uint8_t> nextBuf = bf16Que_.AllocTensor<uint8_t>();
                LoadGroupIntoUb(nextBuf, phys, origG & 31);
                bf16Que_.EnQue(nextBuf);

                AscendC::LocalTensor<uint8_t> prevBuf = bf16Que_.DeQue<uint8_t>();
                StoreBf16GroupOut(
                    prevBuf,
                    rowDstKBase + static_cast<uint64_t>(kPrev) * bf16GrpHalfBytes_,
                    rowDstVBase + static_cast<uint64_t>(kPrev) * bf16GrpHalfBytes_);
                bf16Que_.FreeTensor(prevBuf);
                kPrev = k;
            }
            // Epilogue: drain final buffer
            AscendC::LocalTensor<uint8_t> lastBuf = bf16Que_.DeQue<uint8_t>();
            StoreBf16GroupOut(
                lastBuf,
                rowDstKBase + static_cast<uint64_t>(kPrev) * bf16GrpHalfBytes_,
                rowDstVBase + static_cast<uint64_t>(kPrev) * bf16GrpHalfBytes_);
            bf16Que_.FreeTensor(lastBuf);
        } else {
            // True 3-stage double-buffered compressed pipeline: MTE2(k) || VEC(kVec) || MTE3(kOut)!
            AscendC::LocalTensor<uint8_t> workU8 = vecWorkBuf_.Get<uint8_t>();

            // Prologue: kick off MTE2 load for first group
            uint32_t kVec = laneInTeam;
            uint32_t kOut = 0U;
            bool hasOut = false;
            int32_t origG0 = (kVec < validCnt) ? validG.GetValue(kVec) : maxFullGroup;
            int32_t phys0 = LookupPhysPageSafe(btLocal, sc, req, origG0 >> 5, cachedBtCols);
            bool vecIsL1Bf16 = (l1IsBf16_ && static_cast<uint32_t>(phys0) < hbmPhysPages_);
            AscendC::LocalTensor<uint8_t> in0 = inQue_.AllocTensor<uint8_t>();
            LoadGroupIntoUb(in0, phys0, origG0 & 31);
            inQue_.EnQue(in0);

            for (uint32_t k = laneInTeam + teamSize; k < totalJobs; k += teamSize) {
                // Stage 1 (MTE2): Prefetch group k into slot 2 of inQue_
                int32_t origG = (k < validCnt) ? validG.GetValue(k) : maxFullGroup;
                int32_t phys = LookupPhysPageSafe(btLocal, sc, req, origG >> 5, cachedBtCols);
                bool nextIsL1Bf16 = (l1IsBf16_ && static_cast<uint32_t>(phys) < hbmPhysPages_);
                AscendC::LocalTensor<uint8_t> nextIn = inQue_.AllocTensor<uint8_t>();
                LoadGroupIntoUb(nextIn, phys, origG & 31);
                inQue_.EnQue(nextIn);

                // Stage 2 (VEC): Pure-vector copy (L1 BF16) or dequantize (compressed) -> outQue_
                AscendC::LocalTensor<uint8_t> curIn = inQue_.DeQue<uint8_t>();
                AscendC::LocalTensor<uint8_t> curOut = outQue_.AllocTensor<uint8_t>();
                if (vecIsL1Bf16) {
                    AscendC::LocalTensor<uint16_t> dstU16 = curOut.ReinterpretCast<uint16_t>();
                    AscendC::LocalTensor<uint16_t> srcU16 = curIn.ReinterpretCast<uint16_t>();
                    AscendC::Copy(dstU16, srcU16, 128, (2U * bf16GrpHalfBytes_) / 256U, AscendC::CopyRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::LocalTensor<uint8_t> curInV = curIn[dvaKGrpBytes_];
                    AscendC::LocalTensor<uint8_t> curOutV = curOut[bf16GrpHalfBytes_];
                    DequantizeGroupHalf(curOut, curIn, workU8, nChunks256_, kFmt_);
                    DequantizeGroupHalf(curOutV, curInV, workU8, nChunks256_, vFmt_);
                }
                inQue_.FreeTensor(curIn);
                outQue_.EnQue(curOut);

                // Stage 3 (MTE3): Drain previous kOut while VEC & MTE2 keep running!
                if (hasOut) {
                    AscendC::LocalTensor<uint8_t> prevOut = outQue_.DeQue<uint8_t>();
                    StoreBf16GroupOut(
                        prevOut,
                        rowDstKBase + static_cast<uint64_t>(kOut) * bf16GrpHalfBytes_,
                        rowDstVBase + static_cast<uint64_t>(kOut) * bf16GrpHalfBytes_);
                    outQue_.FreeTensor(prevOut);
                }
                kOut = kVec;
                hasOut = true;
                kVec = k;
                vecIsL1Bf16 = nextIsL1Bf16;
            }
            // Epilogue: VEC final group kVec, then drain kOut (if any) and kVec
            AscendC::LocalTensor<uint8_t> lastIn = inQue_.DeQue<uint8_t>();
            AscendC::LocalTensor<uint8_t> lastOut = outQue_.AllocTensor<uint8_t>();
            if (vecIsL1Bf16) {
                AscendC::LocalTensor<uint16_t> dstU16 = lastOut.ReinterpretCast<uint16_t>();
                AscendC::LocalTensor<uint16_t> srcU16 = lastIn.ReinterpretCast<uint16_t>();
                AscendC::Copy(dstU16, srcU16, 128, (2U * bf16GrpHalfBytes_) / 256U, AscendC::CopyRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::LocalTensor<uint8_t> lastInV = lastIn[dvaKGrpBytes_];
                AscendC::LocalTensor<uint8_t> lastOutV = lastOut[bf16GrpHalfBytes_];
                DequantizeGroupHalf(lastOut, lastIn, workU8, nChunks256_, kFmt_);
                DequantizeGroupHalf(lastOutV, lastInV, workU8, nChunks256_, vFmt_);
            }
            inQue_.FreeTensor(lastIn);
            outQue_.EnQue(lastOut);

            if (hasOut) {
                AscendC::LocalTensor<uint8_t> prevOut = outQue_.DeQue<uint8_t>();
                StoreBf16GroupOut(
                    prevOut,
                    rowDstKBase + static_cast<uint64_t>(kOut) * bf16GrpHalfBytes_,
                    rowDstVBase + static_cast<uint64_t>(kOut) * bf16GrpHalfBytes_);
                outQue_.FreeTensor(prevOut);
            }
            AscendC::LocalTensor<uint8_t> finalOut = outQue_.DeQue<uint8_t>();
            StoreBf16GroupOut(
                finalOut,
                rowDstKBase + static_cast<uint64_t>(kVec) * bf16GrpHalfBytes_,
                rowDstVBase + static_cast<uint64_t>(kVec) * bf16GrpHalfBytes_);
            outQue_.FreeTensor(finalOut);
        }
    }

    QSA_KERNEL_INLINE void Process()
    {
        if (numRows_ == 0 || numReqs_ == 0 || maxPhysPages_ == 0) return;

        // Adaptive 2D team assignment:
        //   - When numRows < aivNum: multiple cores team up per row (100% AIV utilization even at B=1!).
        //   - When numRows >= aivNum: each core owns a contiguous slice of rows (zero redundant metadata/BT traffic!).
        uint32_t numTeams = (numRows_ < aivNum_) ? numRows_ : aivNum_;
        uint32_t teamBase = aivNum_ / numTeams;
        uint32_t teamRem = aivNum_ % numTeams;
        uint32_t bigCores = teamRem * (teamBase + 1U);
        uint32_t teamId = 0U, laneInTeam = 0U, teamSize = 1U;
        if (aivIdx_ < bigCores) {
            teamSize = teamBase + 1U;
            teamId = aivIdx_ / teamSize;
            laneInTeam = aivIdx_ % teamSize;
        } else {
            teamSize = teamBase;
            uint32_t remIdx = aivIdx_ - bigCores;
            teamId = teamRem + remIdx / teamSize;
            laneInTeam = remIdx % teamSize;
        }

        // Block-contiguous row ownership -> DFlash2's 8 tokens/req stay on SAME core -> 87.5% BT cache hit!
        uint32_t rBase = numRows_ / numTeams;
        uint32_t rRem = numRows_ % numTeams;
        uint32_t rCount = rBase + (teamId < rRem ? 1U : 0U);
        uint32_t rStart = teamId * rBase + (teamId < rRem ? teamId : rRem);
        uint32_t rEnd = rStart + rCount;

        AscendC::LocalTensor<int32_t> idxIn = idxInBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> validG = validBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> idxOut = idxOutBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> sc = scalarBuf_.Get<int32_t>();
        AscendC::LocalTensor<int32_t> btLocal = btBuf_.Get<int32_t>();

        int32_t cachedBtReq = -1;
        uint32_t cachedBtCols = 0U;

        for (uint32_t row = rStart; row < rEnd; ++row) {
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

            if (laneInTeam == 0U) {
                for (uint32_t c = 0; c < validCnt; ++c) idxOut.SetValue(c, static_cast<int32_t>(c));
                for (uint32_t c = validCnt; c < groupsCap_; ++c) idxOut.SetValue(c, -1);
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

                ProcessRowGroupsPipelined(
                    validG, btLocal, sc, req, cachedBtCols,
                    validCnt, maxFullGroup, totalJobs,
                    rowDstKBase, rowDstVBase,
                    laneInTeam, teamSize);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> bf16Que_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vecWorkBuf_, idxInBuf_, validBuf_, idxOutBuf_, scalarBuf_, btBuf_;
    uint32_t aivNum_, aivIdx_;
    uint64_t compactIdxAddr_, blockTableAddr_, tokToReqAddr_, posAddr_, seqLensAddr_;
    uint64_t hbmKAddr_, hbmVAddr_, dvaBase_;
    uint32_t hbmPhysPages_;
    uint64_t outKAddr_, outVAddr_, outSparseIdxAddr_, outSparseCntAddr_, outVisLensAddr_;
    uint32_t numRows_, numReqs_, groupsCap_, idxWidth_, idxRowStride_, tableCols_, btRowStride_, maxPhysPages_;
    uint64_t scratchRowBytes_;
    uint32_t tokenElems_, nChunks256_, bf16TokBytes_, bf16GrpHalfBytes_;
    uint32_t kvMode_, kFmt_, vFmt_, l1KGrpBytes_, l1VGrpBytes_, dvaKGrpBytes_, dvaVGrpBytes_, dvaGrpTotalBytes_;
    bool l1IsBf16_;
};

// ============================================================================
// 3. QsaDvaKvGatherFlatV2Kernel (pipelined flat gather + on-the-fly dequant for prefill)
// ============================================================================
class QsaDvaKvGatherFlatV2Kernel {
public:
    QSA_KERNEL_INLINE void Init(
        AscendC::TPipe *pipe,
        GM_ADDR unique_4tok_ids_gm, GM_ADDR req_block_table_gm,
        GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
        uint64_t dva_base,
        GM_ADDR scratch_k_gm, GM_ADDR scratch_v_gm,
        uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
        uint32_t token_elems, uint32_t kv_mode)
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
        tokenElems_ = token_elems;
        nChunks256_ = token_elems / 256U;
        bf16TokBytes_ = token_elems * 2U;
        bf16GrpHalfBytes_ = 4U * bf16TokBytes_;
        kvMode_ = kv_mode;
        l1IsBf16_ = ModeL1IsBf16(kv_mode);
        kFmt_ = ModeToKFmt(kv_mode);
        vFmt_ = ModeToVFmt(kv_mode);
        l1KGrpBytes_ = l1IsBf16_ ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(kFmt_));
        l1VGrpBytes_ = l1IsBf16_ ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(vFmt_));
        dvaKGrpBytes_ = (kv_mode == 0U) ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(kFmt_));
        dvaVGrpBytes_ = (kv_mode == 0U) ? bf16GrpHalfBytes_ : (4U * nChunks256_ * FmtChunkBytes(vFmt_));
        dvaGrpTotalBytes_ = dvaKGrpBytes_ + dvaVGrpBytes_;

        if (kvMode_ == 0U) {
            pipe_->InitBuffer(bf16Que_, 2, kMaxGroupTotalBytes);
        } else {
            pipe_->InitBuffer(inQue_, 2, kMaxGroupTotalBytes);
            pipe_->InitBuffer(outQue_, 2, kMaxGroupTotalBytes);
            pipe_->InitBuffer(vecWorkBuf_, kVecWorkBytes);
        }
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
        if (logPage < 0 || static_cast<uint32_t>(logPage) >= tableCols_) return 0;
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
        if (p < 0 || static_cast<uint32_t>(p) >= maxPhysPages_) return 0;
        return p;
    }

    QSA_KERNEL_INLINE void LoadGroupIntoUb(AscendC::LocalTensor<uint8_t> &dstUb, int32_t physPage, int32_t inPageG)
    {
        if (static_cast<uint32_t>(physPage) < hbmPhysPages_) {
            uint64_t idxG = static_cast<uint64_t>(physPage) * 32ULL + static_cast<uint64_t>(inPageG);
            AscendC::GlobalTensor<uint8_t> srcKGm, srcVGm;
            srcKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmKAddr_ + idxG * l1KGrpBytes_), l1KGrpBytes_);
            srcVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(hbmVAddr_ + idxG * l1VGrpBytes_), l1VGrpBytes_);
            GmToUbPad(dstUb, srcKGm, l1KGrpBytes_);
            AscendC::LocalTensor<uint8_t> dstV = dstUb[l1KGrpBytes_];
            GmToUbPad(dstV, srcVGm, l1VGrpBytes_);
        } else {
            uint64_t dvaPage = static_cast<uint64_t>(physPage) - static_cast<uint64_t>(hbmPhysPages_);
            uint64_t srcDva = dvaBase_ + (dvaPage * 32ULL + static_cast<uint64_t>(inPageG)) * static_cast<uint64_t>(dvaGrpTotalBytes_);
            AscendC::GlobalTensor<uint8_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(srcDva), dvaGrpTotalBytes_);
            GmToUbPad(dstUb, srcGm, dvaGrpTotalBytes_);
        }
    }

    QSA_KERNEL_INLINE void StoreBf16GroupOut(AscendC::LocalTensor<uint8_t> &srcUb, uint64_t dstK, uint64_t dstV)
    {
        AscendC::GlobalTensor<uint8_t> dstKGm, dstVGm;
        dstKGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstK), bf16GrpHalfBytes_);
        dstVGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dstV), bf16GrpHalfBytes_);
        UbToGmPad(dstKGm, srcUb, bf16GrpHalfBytes_);
        AscendC::LocalTensor<uint8_t> srcV = srcUb[bf16GrpHalfBytes_];
        UbToGmPad(dstVGm, srcV, bf16GrpHalfBytes_);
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

        uint32_t cur = start;
        while (cur < end) {
            uint32_t batch = (end - cur > 256U) ? 256U : (end - cur);
            AscendC::GlobalTensor<int32_t> gIn;
            gIn.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(uniqAddr_) + cur, batch);
            GmToUbPad(chunkIn, gIn, batch * sizeof(int32_t));
            AscendC::PipeBarrier<PIPE_ALL>();

            if (kvMode_ == 0U) {
                int32_t orig0 = chunkIn.GetValue(0);
                int32_t phys0 = LookupPhysPageSafe(btLocal, sc, (orig0 >= 0) ? (orig0 >> 5) : 0, cachedBtCols);
                AscendC::LocalTensor<uint8_t> b0 = bf16Que_.AllocTensor<uint8_t>();
                LoadGroupIntoUb(b0, phys0, (orig0 >= 0) ? (orig0 & 31) : 0);
                bf16Que_.EnQue(b0);

                for (uint32_t i = 1U; i < batch; ++i) {
                    int32_t origG = chunkIn.GetValue(i);
                    int32_t phys = LookupPhysPageSafe(btLocal, sc, (origG >= 0) ? (origG >> 5) : 0, cachedBtCols);
                    AscendC::LocalTensor<uint8_t> nb = bf16Que_.AllocTensor<uint8_t>();
                    LoadGroupIntoUb(nb, phys, (origG >= 0) ? (origG & 31) : 0);
                    bf16Que_.EnQue(nb);

                    AscendC::LocalTensor<uint8_t> pb = bf16Que_.DeQue<uint8_t>();
                    uint64_t slotPrev = static_cast<uint64_t>(cur + i - 1U);
                    StoreBf16GroupOut(pb, dstKAddr_ + slotPrev * bf16GrpHalfBytes_, dstVAddr_ + slotPrev * bf16GrpHalfBytes_);
                    bf16Que_.FreeTensor(pb);
                }
                AscendC::LocalTensor<uint8_t> lb = bf16Que_.DeQue<uint8_t>();
                uint64_t slotLast = static_cast<uint64_t>(cur + batch - 1U);
                StoreBf16GroupOut(lb, dstKAddr_ + slotLast * bf16GrpHalfBytes_, dstVAddr_ + slotLast * bf16GrpHalfBytes_);
                bf16Que_.FreeTensor(lb);
            } else {
                AscendC::LocalTensor<uint8_t> workU8 = vecWorkBuf_.Get<uint8_t>();
                int32_t orig0 = chunkIn.GetValue(0);
                int32_t phys0 = LookupPhysPageSafe(btLocal, sc, (orig0 >= 0) ? (orig0 >> 5) : 0, cachedBtCols);
                bool vecIsL1Bf16 = (l1IsBf16_ && static_cast<uint32_t>(phys0) < hbmPhysPages_);
                AscendC::LocalTensor<uint8_t> in0 = inQue_.AllocTensor<uint8_t>();
                LoadGroupIntoUb(in0, phys0, (orig0 >= 0) ? (orig0 & 31) : 0);
                inQue_.EnQue(in0);
                bool hasOut = false;
                uint64_t slotOut = 0ULL;
                uint64_t slotVec = static_cast<uint64_t>(cur);

                for (uint32_t i = 1U; i < batch; ++i) {
                    int32_t origG = chunkIn.GetValue(i);
                    int32_t phys = LookupPhysPageSafe(btLocal, sc, (origG >= 0) ? (origG >> 5) : 0, cachedBtCols);
                    bool nextIsL1Bf16 = (l1IsBf16_ && static_cast<uint32_t>(phys) < hbmPhysPages_);
                    AscendC::LocalTensor<uint8_t> nIn = inQue_.AllocTensor<uint8_t>();
                    LoadGroupIntoUb(nIn, phys, (origG >= 0) ? (origG & 31) : 0);
                    inQue_.EnQue(nIn);

                    AscendC::LocalTensor<uint8_t> cIn = inQue_.DeQue<uint8_t>();
                    AscendC::LocalTensor<uint8_t> cOut = outQue_.AllocTensor<uint8_t>();
                    if (vecIsL1Bf16) {
                        AscendC::LocalTensor<uint16_t> dstU16 = cOut.ReinterpretCast<uint16_t>();
                        AscendC::LocalTensor<uint16_t> srcU16 = cIn.ReinterpretCast<uint16_t>();
                        AscendC::Copy(dstU16, srcU16, 128, (2U * bf16GrpHalfBytes_) / 256U, AscendC::CopyRepeatParams(1, 1, 8, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        AscendC::LocalTensor<uint8_t> cInV = cIn[dvaKGrpBytes_];
                        AscendC::LocalTensor<uint8_t> cOutV = cOut[bf16GrpHalfBytes_];
                        DequantizeGroupHalf(cOut, cIn, workU8, nChunks256_, kFmt_);
                        DequantizeGroupHalf(cOutV, cInV, workU8, nChunks256_, vFmt_);
                    }
                    inQue_.FreeTensor(cIn);
                    outQue_.EnQue(cOut);

                    if (hasOut) {
                        AscendC::LocalTensor<uint8_t> pOut = outQue_.DeQue<uint8_t>();
                        StoreBf16GroupOut(pOut, dstKAddr_ + slotOut * bf16GrpHalfBytes_, dstVAddr_ + slotOut * bf16GrpHalfBytes_);
                        outQue_.FreeTensor(pOut);
                    }
                    slotOut = slotVec;
                    hasOut = true;
                    slotVec = static_cast<uint64_t>(cur + i);
                    vecIsL1Bf16 = nextIsL1Bf16;
                }
                AscendC::LocalTensor<uint8_t> lIn = inQue_.DeQue<uint8_t>();
                AscendC::LocalTensor<uint8_t> lOut = outQue_.AllocTensor<uint8_t>();
                if (vecIsL1Bf16) {
                    AscendC::LocalTensor<uint16_t> dstU16 = lOut.ReinterpretCast<uint16_t>();
                    AscendC::LocalTensor<uint16_t> srcU16 = lIn.ReinterpretCast<uint16_t>();
                    AscendC::Copy(dstU16, srcU16, 128, (2U * bf16GrpHalfBytes_) / 256U, AscendC::CopyRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::LocalTensor<uint8_t> lInV = lIn[dvaKGrpBytes_];
                    AscendC::LocalTensor<uint8_t> lOutV = lOut[bf16GrpHalfBytes_];
                    DequantizeGroupHalf(lOut, lIn, workU8, nChunks256_, kFmt_);
                    DequantizeGroupHalf(lOutV, lInV, workU8, nChunks256_, vFmt_);
                }
                inQue_.FreeTensor(lIn);
                outQue_.EnQue(lOut);

                if (hasOut) {
                    AscendC::LocalTensor<uint8_t> pOut = outQue_.DeQue<uint8_t>();
                    StoreBf16GroupOut(pOut, dstKAddr_ + slotOut * bf16GrpHalfBytes_, dstVAddr_ + slotOut * bf16GrpHalfBytes_);
                    outQue_.FreeTensor(pOut);
                }
                AscendC::LocalTensor<uint8_t> fOut = outQue_.DeQue<uint8_t>();
                StoreBf16GroupOut(fOut, dstKAddr_ + slotVec * bf16GrpHalfBytes_, dstVAddr_ + slotVec * bf16GrpHalfBytes_);
                outQue_.FreeTensor(fOut);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            cur += batch;
        }
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2> bf16Que_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inQue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> outQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vecWorkBuf_, chunkIdxBuf_, scalarBuf_, btBuf_;
    uint32_t aivNum_, aivIdx_;
    uint64_t uniqAddr_, btAddr_, hbmKAddr_, hbmVAddr_, dvaBase_, dstKAddr_, dstVAddr_;
    uint32_t hbmPhysPages_, numUnique_, tableCols_, maxPhysPages_;
    uint32_t tokenElems_, nChunks256_, bf16TokBytes_, bf16GrpHalfBytes_;
    uint32_t kvMode_, kFmt_, vFmt_, l1KGrpBytes_, l1VGrpBytes_, dvaKGrpBytes_, dvaVGrpBytes_, dvaGrpTotalBytes_;
    bool l1IsBf16_;
};

extern "C" __global__ __aicore__ void qsa_dva_kv_store_v2_kernel(
    GM_ADDR key_gm, GM_ADDR val_gm, GM_ADDR slot_mapping_gm,
    GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
    uint32_t token_elems, uint32_t kv_mode,
    uint64_t key_row_stride_bytes, uint64_t val_row_stride_bytes,
    uint32_t slot_is_int32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    QsaDvaKvStoreV2Kernel op;
    op.Init(&pipe, key_gm, val_gm, slot_mapping_gm, hbm_k_gm, hbm_v_gm, hbm_phys_pages,
            dva_base, num_tokens, max_phys_pages, token_elems, kv_mode,
            key_row_stride_bytes, val_row_stride_bytes, slot_is_int32);
    op.Process();
}

extern "C" __global__ __aicore__ void qsa_dva_kv_gather_decode_v2_kernel(
    GM_ADDR compact_indices_gm, GM_ADDR block_table_gm,
    GM_ADDR token_to_req_gm, GM_ADDR logical_positions_gm, GM_ADDR seq_lens_gm,
    GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    GM_ADDR out_k_gm, GM_ADDR out_v_gm,
    GM_ADDR out_sparse_idx_gm, GM_ADDR out_sparse_count_gm, GM_ADDR out_visible_lens_gm,
    uint32_t num_rows, uint32_t num_reqs, uint32_t groups_cap,
    uint32_t idx_row_stride, uint32_t table_cols, uint32_t bt_row_stride,
    uint32_t max_phys_pages, uint32_t scratch_pages_per_row,
    uint32_t token_elems, uint32_t kv_mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    QsaDvaKvGatherDecodeV2Kernel op;
    op.Init(&pipe, compact_indices_gm, block_table_gm, token_to_req_gm, logical_positions_gm, seq_lens_gm,
            hbm_k_gm, hbm_v_gm, hbm_phys_pages, dva_base,
            out_k_gm, out_v_gm, out_sparse_idx_gm, out_sparse_count_gm, out_visible_lens_gm,
            num_rows, num_reqs, groups_cap, idx_row_stride, table_cols, bt_row_stride,
            max_phys_pages, scratch_pages_per_row, token_elems, kv_mode);
    op.Process();
}

extern "C" __global__ __aicore__ void qsa_dva_kv_gather_flat_v2_kernel(
    GM_ADDR unique_4tok_ids_gm, GM_ADDR req_block_table_gm,
    GM_ADDR hbm_k_gm, GM_ADDR hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    GM_ADDR scratch_k_gm, GM_ADDR scratch_v_gm,
    uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
    uint32_t token_elems, uint32_t kv_mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    QsaDvaKvGatherFlatV2Kernel op;
    op.Init(&pipe, unique_4tok_ids_gm, req_block_table_gm, hbm_k_gm, hbm_v_gm, hbm_phys_pages,
            dva_base, scratch_k_gm, scratch_v_gm, num_unique, table_cols, max_phys_pages,
            token_elems, kv_mode);
    op.Process();
}

void LaunchQsaDvaKvStoreV2(
    void *key_gm, void *val_gm, void *slot_mapping_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
    uint32_t token_elems, uint32_t kv_mode,
    uint64_t key_row_stride_bytes, uint64_t val_row_stride_bytes,
    uint32_t slot_is_int32,
    uint32_t block_dim, void *stream)
{
    qsa_dva_kv_store_v2_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(key_gm),
        reinterpret_cast<GM_ADDR>(val_gm),
        reinterpret_cast<GM_ADDR>(slot_mapping_gm),
        reinterpret_cast<GM_ADDR>(hbm_k_gm),
        reinterpret_cast<GM_ADDR>(hbm_v_gm),
        hbm_phys_pages, dva_base, num_tokens, max_phys_pages,
        token_elems, kv_mode, key_row_stride_bytes, val_row_stride_bytes, slot_is_int32);
}

void LaunchQsaDvaKvGatherDecodeV2(
    void *compact_indices_gm, void *block_table_gm,
    void *token_to_req_gm, void *logical_positions_gm, void *seq_lens_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    void *out_k_gm, void *out_v_gm,
    void *out_sparse_idx_gm, void *out_sparse_count_gm, void *out_visible_lens_gm,
    uint32_t num_rows, uint32_t num_reqs, uint32_t groups_cap,
    uint32_t idx_row_stride, uint32_t table_cols, uint32_t bt_row_stride,
    uint32_t max_phys_pages, uint32_t scratch_pages_per_row,
    uint32_t token_elems, uint32_t kv_mode,
    uint32_t block_dim, void *stream)
{
    qsa_dva_kv_gather_decode_v2_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(compact_indices_gm),
        reinterpret_cast<GM_ADDR>(block_table_gm),
        reinterpret_cast<GM_ADDR>(token_to_req_gm),
        reinterpret_cast<GM_ADDR>(logical_positions_gm),
        reinterpret_cast<GM_ADDR>(seq_lens_gm),
        reinterpret_cast<GM_ADDR>(hbm_k_gm),
        reinterpret_cast<GM_ADDR>(hbm_v_gm),
        hbm_phys_pages, dva_base,
        reinterpret_cast<GM_ADDR>(out_k_gm),
        reinterpret_cast<GM_ADDR>(out_v_gm),
        reinterpret_cast<GM_ADDR>(out_sparse_idx_gm),
        reinterpret_cast<GM_ADDR>(out_sparse_count_gm),
        reinterpret_cast<GM_ADDR>(out_visible_lens_gm),
        num_rows, num_reqs, groups_cap, idx_row_stride, table_cols, bt_row_stride,
        max_phys_pages, scratch_pages_per_row, token_elems, kv_mode);
}

void LaunchQsaDvaKvGatherFlatV2(
    void *unique_4tok_ids_gm, void *req_block_table_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    void *scratch_k_gm, void *scratch_v_gm,
    uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
    uint32_t token_elems, uint32_t kv_mode,
    uint32_t block_dim, void *stream)
{
    qsa_dva_kv_gather_flat_v2_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(unique_4tok_ids_gm),
        reinterpret_cast<GM_ADDR>(req_block_table_gm),
        reinterpret_cast<GM_ADDR>(hbm_k_gm),
        reinterpret_cast<GM_ADDR>(hbm_v_gm),
        hbm_phys_pages, dva_base,
        reinterpret_cast<GM_ADDR>(scratch_k_gm),
        reinterpret_cast<GM_ADDR>(scratch_v_gm),
        num_unique, table_cols, max_phys_pages, token_elems, kv_mode);
}
