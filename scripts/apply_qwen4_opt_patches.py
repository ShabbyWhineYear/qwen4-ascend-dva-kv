#!/usr/bin/env python3
"""Apply Qwen4-35B-A3B v2 optimization patches onto vllm + vllm-ascend (idempotent).

Patches applied (verified against vllm-ascend:v0.34.0rc1-qwen4moe):
  1. vllm#72364: Qwen4Exp DFlash2/DSpark support + EagleModelMixin + SupportsEagle3 +
     exact `block_input` auxiliary hidden state capture (required by RadixArk/Qwen4-35B-A3B-Dflash2)
  2. vllm-ascend#22253: Qwen4Exp DFlash2 SlidingWindowSpec cache classification +
     FA3 target routing (including BOTH Qwen4Exp* AND released Qwen4Moe* / qwen4_moe* aliases)
  3. vllm-ascend#25956: DFlash2 fast torch.index_select codebook row gathers in _score_edges
  4. vllm-ascend#24887: Fused in-place Triton QSA output-gate activation (qsa_sigmoid_mul_)
  5. Hybrid QSA circular-buffer ring-capacity LCM block-size alignment (BF16 GDN + DFlash2-7)
  6. Multi-pool KVCacheBlockCopy.kv_cache_group_id tagging for independent-pool CoW copies
  7. Native CANN npu_add_rms_norm on Ascend 910B (fixes missing AddRmsNormBias tiling for DFlash2)
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path


def _find_pkg_parent(pkg_name: str, fallback: str) -> Path:
    spec = importlib.util.find_spec(pkg_name)
    if spec and spec.origin:
        return Path(spec.origin).resolve().parent.parent
    p = Path(fallback)
    if p.is_dir():
        return p
    raise RuntimeError(f"Cannot locate {pkg_name} installation directory (tried spec & {fallback})")


VLLM_ROOT = _find_pkg_parent("vllm", "/vllm-workspace/vllm")
ASCEND_ROOT = _find_pkg_parent("vllm_ascend", "/vllm-workspace/vllm-ascend")


def replace_exact(path: Path, old: str, new: str, *, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"[SKIP already applied] {label}")
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Patch {label} failed on {path}: expected 1 match, found {count}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[OK] {label}")


def patch_vllm_model_config() -> None:
    p = VLLM_ROOT / "vllm/model_executor/models/config.py"
    old = """        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.method not in {
            "mtp",
            "ngram",
            "ngram_gpu",
        }:
            raise NotImplementedError(
                "Qwen4Exp speculative decoding supports only its native MTP "
                "checkpoint and linear n-gram proposers"
            )"""
    new = """        spec_config = vllm_config.speculative_config
        if spec_config is not None:
            supports_aux_spec = (
                current_platform.is_cuda_alike() or current_platform.is_out_of_tree()
            )
            supported_methods = {"mtp", "ngram", "ngram_gpu"}
            if supports_aux_spec:
                supported_methods.update({"dflash", "dspark"})
            if spec_config.method not in supported_methods:
                raise NotImplementedError(
                    "Qwen4Exp speculative decoding supports only DSpark, DFlash, "
                    "its native MTP checkpoint, and linear n-gram proposers"
                )"""
    replace_exact(p, old, new, label="vllm#72364 allow dflash/dspark in Qwen4Exp config")


def patch_vllm_speculative_overrides() -> None:
    p = VLLM_ROOT / "vllm/config/speculative.py"
    text = p.read_text(encoding="utf-8")
    if "_DRAFT_HF_OVERRIDE_KEYS" in text:
        print("[SKIP already applied] vllm#72364 forward aux_hidden_state override")
        return
    if "_ROPE_HF_OVERRIDE_KEYS" in text and "if key in _ROPE_HF_OVERRIDE_KEYS:" in text:
        old1 = '        "partial_rotary_factor",\n    }\n)'
        new1 = (
            '        "partial_rotary_factor",\n    }\n)\n'
            '_DRAFT_HF_OVERRIDE_KEYS = _ROPE_HF_OVERRIDE_KEYS | frozenset({"aux_hidden_state"})'
        )
        replace_exact(p, old1, new1, label="vllm#72364 define _DRAFT_HF_OVERRIDE_KEYS")
        replace_exact(
            p,
            "if key in _ROPE_HF_OVERRIDE_KEYS:",
            "if key in _DRAFT_HF_OVERRIDE_KEYS:",
            label="vllm#72364 use _DRAFT_HF_OVERRIDE_KEYS",
        )
    else:
        print("[INFO] speculative.py does not use _ROPE_HF_OVERRIDE_KEYS; skipping optional override forward")


def patch_vllm_qwen4_exp_amd_model() -> None:
    p = VLLM_ROOT / "vllm/models/qwen4_exp/amd/model.py"

    # 1. Imports
    replace_exact(
        p,
        "from collections.abc import Iterable\nfrom itertools import islice",
        "from bisect import bisect_left\nfrom collections.abc import Iterable\nfrom itertools import islice",
        label="vllm#72364 import bisect_left",
    )
    replace_exact(
        p,
        """from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsHCSP,""",
        """from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsHCSP,""",
        label="vllm#72364 import EagleModelMixin & SupportsEagle3",
    )

    # 2. Qwen4ExpDecoderLayer.forward: capture block_input right after attn_hc.mix/combine_and_mix
    replace_exact(
        p,
        """        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:""",
        """        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        return_aux_hidden_state: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):""",
        label="vllm#72364 DecoderLayer.forward signature",
    )
    replace_exact(
        p,
        """        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.use_hc_sequence_parallel:""",
        """        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        captured_aux = block_input if return_aux_hidden_state else None
        if self.use_hc_sequence_parallel:""",
        label="vllm#72364 capture block_input aux hidden state",
    )
    replace_exact(
        p,
        """                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        return hidden_states, mlp_out, injection""",
        """                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        if captured_aux is not None:
            return hidden_states, mlp_out, injection, captured_aux
        return hidden_states, mlp_out, injection""",
        label="vllm#72364 return captured_aux from DecoderLayer.forward",
    )

    # 3. Qwen4ExpModel inherits EagleModelMixin + resolves block_input source + captures aux taps
    replace_exact(
        p,
        """class Qwen4ExpModel(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER""",
        """class Qwen4ExpModel(EagleModelMixin, nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER
    supports_aux_hidden_states_over_pp = True
    _aux_hidden_state_source: str = "hc_mean\"""",
        label="vllm#72364 Qwen4ExpModel inherits EagleModelMixin",
    )
    replace_exact(
        p,
        """        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs:""",
        """        spec_config = vllm_config.speculative_config
        self._aux_hidden_state_source = self._resolve_aux_hidden_state_source(
            spec_config
        )
        # MTP HC multi-stream outputs:""",
        label="vllm#72364 resolve aux_hidden_state_source in __init__",
    )
    replace_exact(
        p,
        """    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(""",
        """    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @staticmethod
    def _resolve_aux_hidden_state_source(spec_config: object | None) -> str:
        draft_model_config = getattr(spec_config, "draft_model_config", None)
        draft_hf_cfg = getattr(draft_model_config, "hf_config", None)
        aux_source = getattr(draft_hf_cfg, "aux_hidden_state", None)
        if aux_source is None or aux_source == "":
            draft_architectures = set(
                getattr(draft_model_config, "architectures", ()) or ()
            )
            draft_architectures.update(getattr(draft_hf_cfg, "architectures", ()) or ())
            aux_source = (
                "block_input"
                if "DFlash2DraftModel" in draft_architectures
                else "hc_mean"
            )
        if aux_source not in ("hc_mean", "block_input"):
            raise ValueError(
                f"Unsupported Qwen4Exp aux_hidden_state source: {aux_source!r}. "
                "Expected 'hc_mean' or 'block_input'."
            )
        return str(aux_source)

    def _cache_aux_pp_layout(self) -> None:
        if self._aux_hidden_state_source != "block_input":
            super()._cache_aux_pp_layout()
            return
        from vllm.distributed.parallel_state import model_parallel_is_initialized

        if not model_parallel_is_initialized():
            return
        pp = get_pp_group()
        if pp.world_size < 2 or pp.is_first_rank:
            return
        self._aux_slot_base_cached = bisect_left(
            self.aux_hidden_state_layers, self.start_layer
        )
        self._aux_first_local_layer = self.start_layer

    def aux_hidden_state_slot_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if self._aux_hidden_state_source != "block_input":
            return super().aux_hidden_state_slot_keys()
        pp = get_pp_group()
        if pp.world_size < 2:
            return (), ()
        base = self._aux_slot_base_cached
        end = (
            base
            if pp.is_last_rank
            else bisect_left(self.aux_hidden_state_layers, self.end_layer)
        )
        key = self.AUX_HIDDEN_STATE_KEY
        return (
            tuple(f"{key}{i}" for i in range(base)),
            tuple(f"{key}{i}" for i in range(base, end)),
        )

    def _reduce_hc_aux_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.unflatten(
            -1, (self.config.hc_count, self.config.hidden_size)
        ).mean(dim=1)

    def forward(""",
        label="vllm#72364 add aux hidden state helper methods",
    )

    replace_exact(
        p,
        """        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )""",
        """        full_num_tokens = positions.shape[-1]
        aux_hidden_states: list[torch.Tensor] = []
        if get_pp_group().is_first_rank and 0 in self.aux_hidden_state_layers:
            aux_hidden_states.append(self._reduce_hc_aux_hidden(hidden_states))
        block_output = None
        injection = None
        last_layer = None
        use_block_input_aux = self._aux_hidden_state_source == "block_input"
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            capture_here = (
                use_block_input_aux
                and layer_idx > 0
                and layer_idx in self.aux_hidden_state_layers
            )
            layer_out = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                return_aux_hidden_state=capture_here,
            )
            if capture_here:
                hidden_states, block_output, injection, aux_state = layer_out
                aux_hidden_states.append(aux_state)
            else:
                hidden_states, block_output, injection = layer_out""",
        label="vllm#72364 capture layer aux hidden states in Qwen4ExpModel.forward",
    )

    replace_exact(
        p,
        """                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                # Gather LM-head and MTP states together when both are needed.
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states""",
        """                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed
            if (
                not use_block_input_aux
                and (layer_idx + 1) in self.aux_hidden_state_layers
            ):
                if block_output is not None and injection is not None:
                    hidden_states = layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                aux_hidden_states.append(self._reduce_hc_aux_hidden(hidden_states))

        if not get_pp_group().is_last_rank:
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            if self.use_hc_sequence_parallel and aux_hidden_states:
                hidden_size = self.config.hidden_size
                packed_aux = sp_all_gather(torch.cat(aux_hidden_states, dim=-1))[
                    :full_num_tokens
                ]
                aux_hidden_states = list(packed_aux.split(hidden_size, dim=-1))
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        if block_output is not None and injection is not None:
            multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        else:
            multi_hidden, sample_hidden_states, _ = final_mixer.mix(hidden_states)
        if (
            use_block_input_aux
            and self.config.num_hidden_layers in self.aux_hidden_state_layers
        ):
            aux_hidden_states.append(sample_hidden_states)
        if self.use_hc_sequence_parallel:
            hidden_size = self.config.hidden_size
            if self._mtp_hidden_buffer is not None or aux_hidden_states:
                to_gather = [sample_hidden_states]
                split_sizes = [hidden_size]
                if self._mtp_hidden_buffer is not None:
                    to_gather.append(multi_hidden)
                    split_sizes.append(self.config.hc_count * hidden_size)
                if aux_hidden_states:
                    to_gather.extend(aux_hidden_states)
                    split_sizes.extend([hidden_size] * len(aux_hidden_states))
                packed_hidden_states = sp_all_gather(torch.cat(to_gather, dim=-1))[
                    :full_num_tokens
                ]
                parts = list(packed_hidden_states.split(split_sizes, dim=-1))
                sample_hidden_states = parts[0].contiguous()
                part_idx = 1
                if self._mtp_hidden_buffer is not None:
                    multi_hidden = parts[part_idx]
                    part_idx += 1
                if aux_hidden_states:
                    aux_hidden_states = parts[part_idx:]
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ].contiguous()
        if self._mtp_hidden_buffer is not None:
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states""",
        label="vllm#72364 gather and return aux_hidden_states in Qwen4ExpModel.forward",
    )

    replace_exact(
        p,
        """class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):""",
        """class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsEagle3,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):""",
        label="vllm#72364 Qwen4ExpForCausalLM inherits SupportsEagle3",
    )


def patch_ascend_cache_config() -> None:
    p = ASCEND_ROOT / "vllm_ascend/models/qwen4_exp/cache_config.py"
    replace_exact(
        p,
        """    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,""",
        """    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,""",
        label="vllm-ascend#22253 import SlidingWindowSpec",
    )
    replace_exact(
        p,
        """def _classify_spec(layer_name: str, spec: KVCacheSpec) -> str | None:
    if isinstance(spec, HiddenStateCacheSpec):
        return HIDDEN
    if layer_name.endswith(".raw_key_cache") and isinstance(spec, CircularBufferSpec):
        return QSA_RAW
    if (
        layer_name.endswith(".compressed_key_cache")
        and isinstance(spec, MLAAttentionSpec)
        and get_kv_cache_compression_ratio(spec) > 1
    ):
        return QSA_COMPRESSED
    if layer_name.endswith(".attn") and isinstance(spec, FullAttentionSpec):""",
        """def _classify_spec(layer_name: str, spec: KVCacheSpec, is_draft: bool = False) -> str | None:
    if isinstance(spec, HiddenStateCacheSpec):
        return HIDDEN
    if layer_name.endswith(".raw_key_cache") and isinstance(spec, CircularBufferSpec):
        return QSA_RAW
    if (
        layer_name.endswith(".compressed_key_cache")
        and isinstance(spec, MLAAttentionSpec)
        and get_kv_cache_compression_ratio(spec) > 1
    ):
        return QSA_COMPRESSED
    if is_draft and isinstance(spec, SlidingWindowSpec):
        return HIDDEN
    if layer_name.endswith(".attn") and isinstance(spec, FullAttentionSpec):""",
        label="vllm-ascend#22253 classify draft SlidingWindowSpec as HIDDEN",
    )
    replace_exact(
        p,
        """    for group_id, group in enumerate(kv_cache_groups):
        member_specs = _group_member_specs(group)
        for layer_name in group.layer_names:
            owner_group_ids[layer_name] = group_id
            spec = member_specs[layer_name]
            role = _classify_spec(layer_name, spec)""",
        """    for group_id, group in enumerate(kv_cache_groups):
        is_draft = getattr(group, "is_eagle_group", False)
        member_specs = _group_member_specs(group)
        for layer_name in group.layer_names:
            owner_group_ids[layer_name] = group_id
            spec = member_specs[layer_name]
            role = _classify_spec(layer_name, spec, is_draft or getattr(spec, "is_draft", False))""",
        label="vllm-ascend#22253 pass is_draft to _classify_spec",
    )


def patch_ascend_platform_fa3() -> None:
    p = ASCEND_ROOT / "vllm_ascend/platform.py"
    replace_exact(
        p,
        """        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }""",
        """        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    }""",
        label="vllm-ascend#22253 add Qwen4Exp + Qwen4Moe to _QWEN_FA3_ARCHITECTURES",
    )
    replace_exact(
        p,
        'and target_text_config.model_type in ("glm_moe_dsa", "glm5_next_text")',
        'and target_text_config.model_type in ("glm_moe_dsa", "glm5_next_text", "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")',
        label="vllm-ascend#22253 allow qwen4_exp/qwen4_moe in _is_supported_flash_attn_draft",
    )


def patch_ascend_dflash2_score_edges() -> None:
    p = ASCEND_ROOT / "vllm_ascend/models/qwen3_dflash2.py"
    old = """    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]"""
    new = """    successors = torch.index_select(successor_table, 0, candidate_ids.reshape(-1)).view(
        *candidate_ids.shape, successor_table.shape[-1]
    )
    anchor_token_ids = torch.where(
        anchor_token_ids < 0, anchor_token_ids + predecessor_table.shape[0], anchor_token_ids
    )
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = torch.index_select(predecessor_table, 0, predecessor_ids.reshape(-1)).view(
        *predecessor_ids.shape, predecessor_table.shape[-1]
    )"""
    replace_exact(p, old, new, label="vllm-ascend#25956 index_select codebook gathers in DFlash2")


def patch_ascend_triton_qsa_gate() -> None:
    gate_path = ASCEND_ROOT / "vllm_ascend/ops/triton/qwen4_exp/gate.py"
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_src = '''# SPDX-License-Identifier: Apache-2.0
"""Fused QSA output-gate activation for Ascend (from vllm-ascend#24887)."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_PREFILL_MIN_ROWS = 128
_MAX_TILE_ELEMENTS = 8192


@triton.jit(do_not_specialize=["num_actual_tokens", "rows"])
def _qsa_sigmoid_mul_kernel(
    output_ptr,
    gate_ptr,
    output_row_stride,
    gate_row_stride,
    width,
    rows,
    num_actual_tokens,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    FLAT: tl.constexpr,
):
    if FLAT:
        output_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        gate_offsets = output_offsets
        mask = output_offsets < rows * width
        live = output_offsets < num_actual_tokens * width
    else:
        row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
        offsets = tl.arange(0, BLOCK_SIZE)[None, :]
        output_offsets = row * output_row_stride + offsets
        gate_offsets = row * gate_row_stride + offsets
        mask = (offsets < width) & (row < rows)
        live = row < num_actual_tokens
    values = tl.load(output_ptr + output_offsets, mask=mask & live, other=0.0).to(tl.float32)
    gates = tl.load(gate_ptr + gate_offsets, mask=mask & live, other=0.0).to(tl.float32)
    tl.store(
        output_ptr + output_offsets,
        tl.where(live, values * tl.sigmoid(gates), 0.0),
        mask=mask,
    )


def qsa_sigmoid_mul_(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    if output.shape != gate.shape:
        raise ValueError("QSA output and gate must have the same shape")
    rows, width = output.shape
    if output.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("QSA output and gate must be contiguous in the last dimension")
    if width > _MAX_TILE_ELEMENTS:
        raise ValueError("QSA gate width must not exceed 8192")
    if rows == 0 or width == 0:
        return
    flat = rows >= _PREFILL_MIN_ROWS and output.is_contiguous() and gate.is_contiguous()
    block_size = _MAX_TILE_ELEMENTS if flat else triton.next_power_of_2(width)
    block_rows = min(8, max(1, _MAX_TILE_ELEMENTS // block_size)) if rows >= _PREFILL_MIN_ROWS and not flat else 1
    programs = triton.cdiv(rows * width, block_size) if flat else triton.cdiv(rows, block_rows)
    _qsa_sigmoid_mul_kernel[(programs,)](
        output,
        gate,
        output.stride(0),
        gate.stride(0),
        width,
        rows,
        num_actual_tokens,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        FLAT=flat,
        num_warps=8,
    )


def _qsa_sigmoid_mul_fake(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    return None


direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_sigmoid_mul_",
    op_func=qsa_sigmoid_mul_,
    fake_impl=_qsa_sigmoid_mul_fake,
    mutates_args=["output"],
    dispatch_key="PrivateUse1",
)

__all__ = ["qsa_sigmoid_mul_"]
'''
    gate_path.write_text(gate_src, encoding="utf-8")
    print(f"[OK] vllm-ascend#24887 wrote {gate_path}")

    # Import gate module in vllm_ascend/models/qwen4_exp/qsa.py so custom op is registered
    ascend_qsa = ASCEND_ROOT / "vllm_ascend/models/qwen4_exp/qsa.py"
    qsa_text = ascend_qsa.read_text(encoding="utf-8")
    import_line = "from vllm_ascend.ops.triton.qwen4_exp import gate as _qsa_gate_op  # noqa: F401\n"
    if "_qsa_gate_op" not in qsa_text:
        ascend_qsa.write_text(qsa_text + "\n" + import_line, encoding="utf-8")
        print("[OK] vllm-ascend#24887 registered qsa_sigmoid_mul_ in ascend qsa.py")

    # Wire fused in-place Triton gate into amd/qsa.py
    amd_qsa = VLLM_ROOT / "vllm/models/qwen4_exp/amd/qsa.py"
    replace_exact(
        amd_qsa,
        """            flat_output = attn_output.view(num_tokens, -1)
            flat_output = flat_output * torch.sigmoid(gate.view(num_tokens, -1))
            output, _ = self.o_proj(flat_output)""",
        """            flat_output = attn_output.view(num_tokens, -1)
            gate_2d = gate.view(num_tokens, -1)
            if (
                flat_output.device.type == "npu"
                and flat_output.stride(1) == 1
                and gate_2d.stride(1) == 1
                and flat_output.shape[1] <= 8192
                and hasattr(torch.ops.vllm, "qwen4_exp_ascend_qsa_sigmoid_mul_")
            ):
                torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(flat_output, gate_2d, num_tokens)
            else:
                flat_output = flat_output * torch.sigmoid(gate_2d)
            output, _ = self.o_proj(flat_output)""",
        label="vllm-ascend#24887 wire fused qsa_sigmoid_mul_ (prepare path)",
    )
    replace_exact(
        amd_qsa,
        """        flat_output = attn_output.view(num_tokens, -1)
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = self.o_proj(flat_output)""",
        """        flat_output = attn_output.view(num_tokens, -1)
        if gate is not None:
            gate_2d = gate.view(num_tokens, -1)
            if (
                flat_output.device.type == "npu"
                and flat_output.stride(1) == 1
                and gate_2d.stride(1) == 1
                and flat_output.shape[1] <= 8192
                and hasattr(torch.ops.vllm, "qwen4_exp_ascend_qsa_sigmoid_mul_")
            ):
                torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(flat_output, gate_2d, num_tokens)
            else:
                flat_output = flat_output * torch.sigmoid(gate_2d)
        output, _ = self.o_proj(flat_output)""",
        label="vllm-ascend#24887 wire fused qsa_sigmoid_mul_ (standard path)",
    )


def patch_vllm_hybrid_qsa_ring_alignment() -> None:
    """Include QSA raw-key ring capacity in hybrid block-size LCM alignment.

    When speculative decoding (e.g. DFlash2 with num_speculative_tokens=7 -> ring
    capacity 12) is combined with smaller Mamba states (e.g. BF16 GDN SSM state),
    kernel_block_alignment_size=128 alone can pick 640 which is not divisible by 12.
    Folding any circular-buffer ring capacity into the alignment LCM guarantees valid
    block sizes (e.g. 768) for all speculative lengths and Mamba dtypes.
    """
    p = VLLM_ROOT / "vllm/platforms/interface.py"
    old = """        if cache_config.mamba_cache_mode == "align":
            # Internal prefill checkpoints land on block boundaries.
            kernel_block_alignment_size = lcm(
                kernel_block_alignment_size,
                get_mamba_prefill_checkpoint_alignment(vllm_config) or 1,
            )"""
    new = """        if cache_config.mamba_cache_mode == "align":
            # Internal prefill checkpoints land on block boundaries.
            kernel_block_alignment_size = lcm(
                kernel_block_alignment_size,
                get_mamba_prefill_checkpoint_alignment(vllm_config) or 1,
            )
        # Fold QSA circular-buffer ring capacity (round_up(compress_ratio + num_spec, compress_ratio))
        # into the hybrid block alignment LCM so ring capacity always divides block_size.
        from vllm.utils.math_utils import round_up as _round_up_ring

        for _layer in vllm_config.compilation_config.static_forward_context.values():
            _cr = getattr(_layer, "compress_ratio", None)
            if isinstance(_cr, int) and _cr > 1 and hasattr(_layer, "rope_position_offset"):
                _ring_cap = _round_up_ring(_cr + vllm_config.num_speculative_tokens, _cr)
                kernel_block_alignment_size = lcm(kernel_block_alignment_size, _ring_cap)"""
    replace_exact(p, old, new, label="vllm hybrid block-size LCM includes QSA ring capacity")


def patch_ascend_layernorm_native_add_rms_norm() -> None:
    """Use native CANN torch_npu.npu_add_rms_norm when custom AddRmsNormBias tiling is unavailable.

    On Ascend 910B4 (A2), _cann_ops_custom's AddRmsNormBias lacks a registered tiling
    function (EZ1008), causing DFlash2's Qwen3 RMSNorm(x, residual) layers to crash during
    profiling. Native CANN npu_add_rms_norm (+ optional bias add) is natively tiled on all
    Ascend SoCs and requires zero extra ops when bias is None.
    """
    p = ASCEND_ROOT / "vllm_ascend/ops/layernorm.py"
    old = """        if residual is not None:
            if enable_custom_op():
                x, _, residual = torch.ops._C_ascend.npu_add_rms_norm_bias(
                    x, residual, self.weight, self.bias, self.variance_epsilon
                )
            else:
                # Under VLLM_BATCH_INVARIANT, batch_invariant.py patches npu_add_rms_norm
                # for bitwise batch invariance; bias is added elementwise below.
                x, _, residual = torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
                if self.bias is not None:
                    x.add_(self.bias)
            return x, residual"""
    new = """        if residual is not None:
            x, _, residual = torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            if self.bias is not None:
                x.add_(self.bias)
            return x, residual"""
    replace_exact(p, old, new, label="ascend layernorm use native CANN npu_add_rms_norm on 910B4")


def patch_vllm_cow_copy_group_id() -> None:
    """Attach kv_cache_group_id to KVCacheBlockCopy for multi-pool hybrid KV layouts.

    When hybrid KV groups use independent block pools with different block counts
    (e.g. tiered QSA pool + bounded GDN pool + bounded DraftSWA pool), copy-on-write
    block copies must identify their originating group so workers copy only that
    pool's tensors using that pool's true block count.
    """
    utils_p = VLLM_ROOT / "vllm/v1/core/kv_cache_utils.py"
    replace_exact(
        utils_p,
        """class KVCacheBlockCopy(NamedTuple):
    src_block_id: int
    dst_block_id: int""",
        """class KVCacheBlockCopy(NamedTuple):
    src_block_id: int
    dst_block_id: int
    kv_cache_group_id: int = -1""",
        label="vllm KVCacheBlockCopy add kv_cache_group_id",
    )

    mgr_p = VLLM_ROOT / "vllm/v1/core/kv_cache_manager.py"
    replace_exact(
        mgr_p,
        """        pending_copies: list[tuple[KVCacheBlock, KVCacheBlock]] = []
        for mgr in self.coordinator.single_type_managers:
            pending_copies.extend(mgr.take_pending_cow_copies())
        copies = [
            KVCacheBlockCopy(
                src_block_id=source_block.block_id,
                dst_block_id=cow_block.block_id,
            )
            for source_block, cow_block in pending_copies
        ]
        retained_blocks = [block for pair in pending_copies for block in pair]""",
        """        pending_copies: list[tuple[int, KVCacheBlock, KVCacheBlock]] = []
        for mgr in self.coordinator.single_type_managers:
            gid = mgr.kv_cache_group_id
            for src_blk, dst_blk in mgr.take_pending_cow_copies():
                pending_copies.append((gid, src_blk, dst_blk))
        copies = [
            KVCacheBlockCopy(
                src_block_id=source_block.block_id,
                dst_block_id=cow_block.block_id,
                kv_cache_group_id=gid,
            )
            for gid, source_block, cow_block in pending_copies
        ]
        retained_blocks = [
            block for _, src_blk, dst_blk in pending_copies for block in (src_blk, dst_blk)
        ]""",
        label="vllm take_kv_cache_block_copies preserve kv_cache_group_id",
    )


def main() -> None:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    patch_vllm_model_config()
    patch_vllm_speculative_overrides()
    patch_vllm_qwen4_exp_amd_model()
    patch_ascend_cache_config()
    patch_ascend_platform_fa3()
    patch_ascend_dflash2_score_edges()
    patch_ascend_triton_qsa_gate()
    patch_vllm_hybrid_qsa_ring_alignment()
    patch_vllm_cow_copy_group_id()
    patch_ascend_layernorm_native_add_rms_norm()
    print("=== ALL QWEN4-OPT PATCHES APPLIED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
