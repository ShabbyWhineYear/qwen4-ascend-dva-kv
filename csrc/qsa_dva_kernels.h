#ifndef QSA_DVA_KERNELS_H
#define QSA_DVA_KERNELS_H

#include <cstdint>

void LaunchQsaDvaKvStore(
    void *key_gm, void *val_gm, void *slot_mapping_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base, uint32_t num_tokens, uint32_t max_phys_pages,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint64_t key_row_stride_bytes, uint64_t val_row_stride_bytes,
    uint32_t slot_is_int32,
    uint32_t block_dim, void *stream);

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
    uint32_t block_dim, void *stream);

void LaunchQsaDvaKvGatherFlat(
    void *unique_4tok_ids_gm, void *req_block_table_gm,
    void *hbm_k_gm, void *hbm_v_gm, uint32_t hbm_phys_pages,
    uint64_t dva_base,
    void *scratch_k_gm, void *scratch_v_gm,
    uint32_t num_unique, uint32_t table_cols, uint32_t max_phys_pages,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint32_t block_dim, void *stream);

void LaunchQsaDvaKvGatherUnion(
    void *union_idx_gm, void *union_count_gm, void *req_block_table_gm,
    uint64_t dva_base,
    void *scratch_k_gm, void *scratch_v_gm, void *out_union_idx_gm,
    uint32_t num_groups, uint32_t width, uint32_t table_cols,
    uint32_t max_phys_pages, uint32_t max_u_per_group,
    uint32_t token_bytes, uint32_t group_half_bytes,
    uint32_t block_dim, void *stream);

#endif // QSA_DVA_KERNELS_H
