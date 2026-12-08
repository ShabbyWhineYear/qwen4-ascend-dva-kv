#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "qsa_dva_kernels.h"

namespace {

constexpr uint32_t kDefaultBlockDim = 40;

static inline bool inner_dims_contiguous(const at::Tensor &t) {
    const int64_t nd = t.dim();
    if (nd <= 1) return true;
    int64_t expected = 1;
    for (int64_t d = nd - 1; d >= 1; --d) {
        if (t.size(d) > 1 && t.stride(d) != expected) {
            return false;
        }
        expected *= t.size(d);
    }
    return true;
}

void py_kv_store(
    const at::Tensor &key_in,
    const at::Tensor &value_in,
    const at::Tensor &slot_mapping_in,
    int64_t dva_base_signed,
    int64_t max_phys_pages_signed,
    int64_t hbm_k_addr_signed,
    int64_t hbm_v_addr_signed,
    int64_t hbm_phys_pages_signed)
{
    at::Tensor key = inner_dims_contiguous(key_in) ? key_in : key_in.contiguous();
    at::Tensor value = inner_dims_contiguous(value_in) ? value_in : value_in.contiguous();
    at::Tensor slot_mapping = slot_mapping_in.is_contiguous() ? slot_mapping_in : slot_mapping_in.contiguous();

    TORCH_CHECK(
        slot_mapping.scalar_type() == at::kInt || slot_mapping.scalar_type() == at::kLong,
        "slot_mapping must be int32 or int64");
    const uint32_t slot_is_int32 = (slot_mapping.scalar_type() == at::kInt) ? 1U : 0U;
    const uint32_t num_tokens = static_cast<uint32_t>(std::min<int64_t>(key.size(0), slot_mapping.numel()));
    if (num_tokens == 0 || max_phys_pages_signed <= 0) return;

    const uint32_t token_bytes = static_cast<uint32_t>((key.numel() / key.size(0)) * key.element_size());
    const uint32_t group_half_bytes = 4U * token_bytes;
    const uint64_t key_row_stride_bytes = static_cast<uint64_t>(key.stride(0)) * static_cast<uint64_t>(key.element_size());
    const uint64_t val_row_stride_bytes = static_cast<uint64_t>(value.stride(0)) * static_cast<uint64_t>(value.element_size());
    const uint64_t dva_base = static_cast<uint64_t>(dva_base_signed);
    const uint32_t max_phys_pages = static_cast<uint32_t>(max_phys_pages_signed);
    void *hk_ptr = reinterpret_cast<void *>(static_cast<uint64_t>(hbm_k_addr_signed));
    void *hv_ptr = reinterpret_cast<void *>(static_cast<uint64_t>(hbm_v_addr_signed));
    const uint32_t hbm_phys_pages = (hbm_phys_pages_signed > 0) ? static_cast<uint32_t>(hbm_phys_pages_signed) : 0U;
    const int dev_idx = key.device().index();

    c10_npu::OptionalNPUGuard guard(key.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);

    void *k_ptr = key.data_ptr();
    void *v_ptr = value.data_ptr();
    void *s_ptr = slot_mapping.data_ptr();
    uint32_t bdim = std::min<uint32_t>(kDefaultBlockDim, num_tokens);

    auto cb = [=]() -> int {
        LaunchQsaDvaKvStore(
            k_ptr, v_ptr, s_ptr, hk_ptr, hv_ptr, hbm_phys_pages,
            dva_base, num_tokens, max_phys_pages, token_bytes, group_half_bytes,
            key_row_stride_bytes, val_row_stride_bytes, slot_is_int32, bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("qsa_dva_kv_store", cb);
}

void py_kv_gather_decode(
    const at::Tensor &compact_indices_in,
    const at::Tensor &block_table_in,
    const at::Tensor &token_to_req_in,
    const at::Tensor &logical_positions_in,
    const at::Tensor &seq_lens_in,
    int64_t dva_base_signed,
    int64_t max_phys_pages_signed,
    at::Tensor &out_k,
    at::Tensor &out_v,
    at::Tensor &out_sparse_idx,
    at::Tensor &out_sparse_count,
    at::Tensor &out_visible_lens,
    int64_t scratch_pages_per_row,
    int64_t hbm_k_addr_signed,
    int64_t hbm_v_addr_signed,
    int64_t hbm_phys_pages_signed)
{
    at::Tensor compact_indices = (compact_indices_in.scalar_type() == at::kInt && compact_indices_in.stride(1) == 1)
        ? compact_indices_in : compact_indices_in.to(at::kInt).contiguous();
    at::Tensor block_table = (block_table_in.scalar_type() == at::kInt && block_table_in.stride(1) == 1)
        ? block_table_in : block_table_in.to(at::kInt).contiguous();
    at::Tensor token_to_req = (token_to_req_in.scalar_type() == at::kInt && token_to_req_in.is_contiguous())
        ? token_to_req_in : token_to_req_in.to(at::kInt).contiguous();
    at::Tensor logical_positions = (logical_positions_in.scalar_type() == at::kInt && logical_positions_in.is_contiguous())
        ? logical_positions_in : logical_positions_in.to(at::kInt).contiguous();
    at::Tensor seq_lens = (seq_lens_in.scalar_type() == at::kInt && seq_lens_in.is_contiguous())
        ? seq_lens_in : seq_lens_in.to(at::kInt).contiguous();

    TORCH_CHECK(out_k.is_contiguous() && out_v.is_contiguous(), "out_k/out_v must be contiguous");
    TORCH_CHECK(out_sparse_idx.is_contiguous() && out_sparse_count.is_contiguous() && out_visible_lens.is_contiguous(),
                "out_sparse_idx/count/visible_lens must be contiguous");

    const uint32_t num_rows = static_cast<uint32_t>(compact_indices.size(0));
    if (num_rows == 0 || max_phys_pages_signed <= 0) return;
    const uint32_t num_reqs = static_cast<uint32_t>(block_table.size(0));
    const uint32_t groups_cap = static_cast<uint32_t>(compact_indices.size(1) - 3);
    const uint32_t idx_row_stride = static_cast<uint32_t>(compact_indices.stride(0));
    const uint32_t table_cols = static_cast<uint32_t>(block_table.size(1));
    const uint32_t bt_row_stride = static_cast<uint32_t>(block_table.stride(0));
    const uint32_t token_bytes = static_cast<uint32_t>(out_k.size(2) * out_k.size(3) * out_k.element_size());
    const uint32_t group_half_bytes = 4U * token_bytes;
    const uint64_t dva_base = static_cast<uint64_t>(dva_base_signed);
    const uint32_t max_phys_pages = static_cast<uint32_t>(max_phys_pages_signed);
    const uint32_t sppr = static_cast<uint32_t>(scratch_pages_per_row);
    void *hk_ptr = reinterpret_cast<void *>(static_cast<uint64_t>(hbm_k_addr_signed));
    void *hv_ptr = reinterpret_cast<void *>(static_cast<uint64_t>(hbm_v_addr_signed));
    const uint32_t hbm_phys_pages = (hbm_phys_pages_signed > 0) ? static_cast<uint32_t>(hbm_phys_pages_signed) : 0U;
    const int dev_idx = out_k.device().index();

    c10_npu::OptionalNPUGuard guard(out_k.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);

    void *ci_ptr = compact_indices.data_ptr();
    void *bt_ptr = block_table.data_ptr();
    void *tr_ptr = token_to_req.data_ptr();
    void *lp_ptr = logical_positions.data_ptr();
    void *sl_ptr = seq_lens.data_ptr();
    void *ok_ptr = out_k.data_ptr();
    void *ov_ptr = out_v.data_ptr();
    void *oi_ptr = out_sparse_idx.data_ptr();
    void *oc_ptr = out_sparse_count.data_ptr();
    void *ol_ptr = out_visible_lens.data_ptr();

    auto cb = [=]() -> int {
        LaunchQsaDvaKvGatherDecode(
            ci_ptr, bt_ptr, tr_ptr, lp_ptr, sl_ptr,
            hk_ptr, hv_ptr, hbm_phys_pages, dva_base,
            ok_ptr, ov_ptr, oi_ptr, oc_ptr, ol_ptr,
            num_rows, num_reqs, groups_cap, idx_row_stride, table_cols, bt_row_stride,
            max_phys_pages, sppr, token_bytes, group_half_bytes,
            kDefaultBlockDim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("qsa_dva_kv_gather_decode", cb);
}

void py_kv_gather_flat(
    const at::Tensor &unique_4tok_ids_in,
    const at::Tensor &req_block_table_in,
    int64_t dva_base_signed,
    int64_t max_phys_pages_signed,
    at::Tensor &scratch_k,
    at::Tensor &scratch_v,
    int64_t hbm_k_addr_signed,
    int64_t hbm_v_addr_signed,
    int64_t hbm_phys_pages_signed)
{
    at::Tensor uniq = (unique_4tok_ids_in.scalar_type() == at::kInt && unique_4tok_ids_in.is_contiguous())
        ? unique_4tok_ids_in : unique_4tok_ids_in.to(at::kInt).contiguous();
    at::Tensor bt = (req_block_table_in.scalar_type() == at::kInt && req_block_table_in.is_contiguous())
        ? req_block_table_in : req_block_table_in.to(at::kInt).contiguous();
    TORCH_CHECK(scratch_k.is_contiguous() && scratch_v.is_contiguous(), "scratch_k/v must be contiguous");

    const uint32_t num_unique = static_cast<uint32_t>(uniq.numel());
    if (num_unique == 0 || max_phys_pages_signed <= 0) return;
    const uint32_t table_cols = static_cast<uint32_t>(bt.numel());
    const uint32_t token_bytes = static_cast<uint32_t>(scratch_k.size(2) * scratch_k.size(3) * scratch_k.element_size());
    const uint32_t group_half_bytes = 4U * token_bytes;
    const uint64_t dva_base = static_cast<uint64_t>(dva_base_signed);
    const uint32_t max_phys_pages = static_cast<uint32_t>(max_phys_pages_signed);
    void *hk_ptr = reinterpret_cast<void *>(static_cast<uint64_t>(hbm_k_addr_signed));
    void *hv_ptr = reinterpret_cast<void *>(static_cast<uint64_t>(hbm_v_addr_signed));
    const uint32_t hbm_phys_pages = (hbm_phys_pages_signed > 0) ? static_cast<uint32_t>(hbm_phys_pages_signed) : 0U;
    const int dev_idx = scratch_k.device().index();

    c10_npu::OptionalNPUGuard guard(scratch_k.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);

    void *u_ptr = uniq.data_ptr();
    void *bt_ptr = bt.data_ptr();
    void *sk_ptr = scratch_k.data_ptr();
    void *sv_ptr = scratch_v.data_ptr();
    uint32_t bdim = std::min<uint32_t>(kDefaultBlockDim, num_unique);

    auto cb = [=]() -> int {
        LaunchQsaDvaKvGatherFlat(
            u_ptr, bt_ptr, hk_ptr, hv_ptr, hbm_phys_pages, dva_base, sk_ptr, sv_ptr,
            num_unique, table_cols, max_phys_pages, token_bytes, group_half_bytes,
            bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("qsa_dva_kv_gather_flat", cb);
}

void py_kv_gather_union(
    const at::Tensor &union_idx_in,
    const at::Tensor &union_count_in,
    const at::Tensor &req_block_table_in,
    int64_t dva_base_signed,
    int64_t max_phys_pages_signed,
    at::Tensor &scratch_k,
    at::Tensor &scratch_v,
    at::Tensor &out_union_idx,
    int64_t max_u_per_group)
{
    at::Tensor union_idx = union_idx_in.to(at::kInt).contiguous();
    at::Tensor union_count = union_count_in.to(at::kInt).contiguous();
    at::Tensor req_bt = req_block_table_in.to(at::kInt).contiguous();
    TORCH_CHECK(scratch_k.is_contiguous() && scratch_v.is_contiguous() && out_union_idx.is_contiguous(),
                "scratch/out tensors must be contiguous");
    const uint32_t num_groups = static_cast<uint32_t>(union_idx.size(1));
    const uint32_t width = static_cast<uint32_t>(union_idx.size(2));
    if (num_groups == 0 || width == 0 || max_phys_pages_signed <= 0 || max_u_per_group <= 0) return;
    const uint32_t table_cols = static_cast<uint32_t>(req_bt.numel());
    const uint32_t token_bytes = static_cast<uint32_t>(scratch_k.size(2) * scratch_k.size(3) * scratch_k.element_size());
    const uint32_t group_half_bytes = 4U * token_bytes;
    const uint64_t dva_base = static_cast<uint64_t>(dva_base_signed);
    const uint32_t max_phys_pages = static_cast<uint32_t>(max_phys_pages_signed);
    const uint32_t max_u = static_cast<uint32_t>(max_u_per_group);
    const int dev_idx = scratch_k.device().index();

    c10_npu::OptionalNPUGuard guard(scratch_k.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);

    void *ui_ptr = union_idx.data_ptr();
    void *uc_ptr = union_count.data_ptr();
    void *bt_ptr = req_bt.data_ptr();
    void *sk_ptr = scratch_k.data_ptr();
    void *sv_ptr = scratch_v.data_ptr();
    void *ou_ptr = out_union_idx.data_ptr();

    auto cb = [=]() -> int {
        LaunchQsaDvaKvGatherUnion(
            ui_ptr, uc_ptr, bt_ptr, dva_base, sk_ptr, sv_ptr, ou_ptr,
            num_groups, width, table_cols, max_phys_pages, max_u,
            token_bytes, group_half_bytes, kDefaultBlockDim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("qsa_dva_kv_gather_union", cb);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kv_store", &py_kv_store,
          "Hybrid L1 HBM + L2 Host DVA KV store",
          py::arg("key"), py::arg("value"), py::arg("slot_mapping"),
          py::arg("dva_base"), py::arg("max_phys_pages"),
          py::arg("hbm_k_addr") = 0, py::arg("hbm_v_addr") = 0, py::arg("hbm_phys_pages") = 0);
    m.def("kv_gather_decode", &py_kv_gather_decode,
          "Hybrid L1 HBM + L2 Host DVA decode sparse gather + direct GBSA outputs",
          py::arg("compact_indices"), py::arg("block_table"), py::arg("token_to_req"),
          py::arg("logical_positions"), py::arg("seq_lens"),
          py::arg("dva_base"), py::arg("max_phys_pages"),
          py::arg("out_k"), py::arg("out_v"), py::arg("out_sparse_idx"),
          py::arg("out_sparse_count"), py::arg("out_visible_lens"), py::arg("scratch_pages_per_row"),
          py::arg("hbm_k_addr") = 0, py::arg("hbm_v_addr") = 0, py::arg("hbm_phys_pages") = 0);
    m.def("kv_gather_flat", &py_kv_gather_flat,
          "Hybrid L1 HBM + L2 Host DVA flat deduplicated gather for mixed chunked prefill",
          py::arg("unique_4tok_ids"), py::arg("req_block_table"),
          py::arg("dva_base"), py::arg("max_phys_pages"),
          py::arg("scratch_k"), py::arg("scratch_v"),
          py::arg("hbm_k_addr") = 0, py::arg("hbm_v_addr") = 0, py::arg("hbm_phys_pages") = 0);
    m.def("kv_gather_union", &py_kv_gather_union, "Legacy per-group Host DVA->NPU Union-8 sparse gather");
}
