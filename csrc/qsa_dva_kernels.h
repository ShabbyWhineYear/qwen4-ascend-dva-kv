#ifndef QSA_DVA_KERNELS_H
#define QSA_DVA_KERNELS_H

#include <cstdint>

// kv_mode:
//   0 = BF16       (L1=BF16,     L2=BF16       -> 4096 B / 4-tok group, 1.00x, bit-exact)
//   1 = INT8_G32   (L1=INT8_G32, L2=INT8_G32   -> 2304 B / 4-tok group, 1.78x)
//   2 = K8V4_TQ    (L1=K8V4_TQ,  L2=K8V4_TQ    -> 1792 B / 4-tok group, 2.29x)
//   3 = K4V4_TQ    (L1=K4V4_TQ,  L2=K4V4_TQ    -> 1280 B / 4-tok group, 3.20x)
//   4 = HYB_INT8   (L1=BF16,     L2=INT8_G32   -> Zero-copy BF16 L1 + 1.78x L2)
//   5 = HYB_K8V4   (L1=BF16,     L2=K8V4_TQ    -> Zero-copy BF16 L1 + 2.29x L2)
//   6 = HYB_K4V4   (L1=BF16,     L2=K4V4_TQ    -> Zero-copy BF16 L1 + 3.20x L2)

void LaunchQsaDvaKvStoreV2(
    void *key_gm, void *val_gm, void *slot_mapping_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
    uint32_t token_elems, uint32_t kv_mode,
    uint64_t key_row_stride_bytes, uint64_t val_row_stride_bytes,
    uint32_t slot_is_int32,
    uint32_t block_dim, void *stream);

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
    uint32_t block_dim, void *stream);

void LaunchQsaDvaKvGatherFlatV2(
    void *unique_4tok_ids_gm, void *req_block_table_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    void *scratch_k_gm, void *scratch_v_gm,
    uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
    uint32_t token_elems, uint32_t kv_mode,
    uint32_t block_dim, void *stream);

#endif // QSA_DVA_KERNELS_H
