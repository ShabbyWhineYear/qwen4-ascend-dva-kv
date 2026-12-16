#!/usr/bin/env python3
"""Apply Qwen4-35B-A3B v3 optimization patches onto vllm + vllm-ascend (idempotent).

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
  8. Qwen4 GDN RecoverSSM (`--use-replayssm`) full-stack enablement (qwen_gdn_recoverssm,
     qwen4_exp model & cache_config optional `r3` replay slab, BaseMambaAttentionMetadataBuilder
     shape guard for mixed 1-tensor PLE / 3-tensor GDN layers)
  9. Generalized Dual-Track Align Lifecycle in AscendMambaHybridModelState for hybrid models
     mixing RecoverSSM layers (GDN) with non-RecoverSSM Mamba layers (PLE ShortConv)
 10. Ascend A2/A3 Pure-Cube + 1D-Unrolled WY-Gram GDN RecoverSSM Verify fast path (2.0x-2.37x
     speedup at B=32..128 inside NPUGraph, BF16-exact max_diff ~6e-5; ASCEND_RECOVERSSM_CUBE_WY=1)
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
    replace_exact(
        p,
        """    if isinstance(spec, MambaSpec):
        if len(spec.shapes) == 2:
            return GDN
        if len(spec.shapes) == 1:
            return PLE""",
        """    if isinstance(spec, MambaSpec):
        if len(spec.shapes) in (2, 3):
            return GDN
        if len(spec.shapes) == 1:
            return PLE""",
        label="recoverssm classify 3-tensor GDN MambaSpec in cache_config",
    )
    replace_exact(
        p,
        """    gdn_specs = [spec for _, spec in role_members[GDN] if isinstance(spec, MambaSpec)]
    max_ssm_bytes = max(_state_bytes(spec, 1) for spec in gdn_specs)
    conv_bytes = max(_state_bytes(spec, 0) for spec in gdn_specs)""",
        """    gdn_specs = [spec for _, spec in role_members[GDN] if isinstance(spec, MambaSpec)]
    max_ssm_bytes = max(_state_bytes(spec, 1) for spec in gdn_specs)
    conv_bytes = max(_state_bytes(spec, 0) for spec in gdn_specs)
    max_replay_bytes = max((_state_bytes(spec, 2) for spec in gdn_specs if len(spec.shapes) == 3), default=0)""",
        label="recoverssm compute max_replay_bytes in Qwen4 KV layout",
    )
    replace_exact(
        p,
        """    state_stride = round_up(max(conv_bytes + max_ssm_bytes, *(k + v for k, v in main_pages)), subpage_alignment)
    regions = [
        SlabRegion("r0", 0, state_stride, num_blocks),
        SlabRegion("r1", 0, conv_bytes, num_blocks, state_stride),
        SlabRegion("r2", conv_bytes, max_ssm_bytes, num_blocks, state_stride),
    ]""",
        """    r3_offset = round_up(conv_bytes + max_ssm_bytes, alignment)
    gdn_page_bytes = (r3_offset + max_replay_bytes) if max_replay_bytes > 0 else (conv_bytes + max_ssm_bytes)
    state_stride = round_up(max(gdn_page_bytes, *(k + v for k, v in main_pages)), subpage_alignment)
    regions = [
        SlabRegion("r0", 0, state_stride, num_blocks),
        SlabRegion("r1", 0, conv_bytes, num_blocks, state_stride),
        SlabRegion("r2", conv_bytes, max_ssm_bytes, num_blocks, state_stride),
    ]
    if max_replay_bytes > 0:
        regions.append(SlabRegion("r3", r3_offset, max_replay_bytes, num_blocks, state_stride))""",
        label="recoverssm add optional r3 replay slab region in Qwen4 KV layout",
    )
    replace_exact(
        p,
        """    if not any(isinstance(spec, MambaSpec) and len(spec.shapes) == 2 for spec in kv_cache_spec.values()):
        raise ValueError("Qwen4 QSA cache layout requires GDN state specs")""",
        """    if not any(isinstance(spec, MambaSpec) and len(spec.shapes) in (2, 3) for spec in kv_cache_spec.values()):
        raise ValueError("Qwen4 QSA cache layout requires GDN state specs")""",
        label="recoverssm accept 2-or-3-tensor GDN specs in composite group prep",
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


def patch_ascend_qwen_gdn_recoverssm() -> None:
    """Register Qwen4Exp and Qwen4Moe models with Ascend Qwen GDN RecoverSSM."""
    p = ASCEND_ROOT / "vllm_ascend/models/qwen_gdn_recoverssm.py"
    replace_exact(
        p,
        """_GDN_MODEL_TYPES = frozenset(
    {
        "qwen3_5_moe_text",
        "qwen3_5_text",
        "qwen3_next",
    }
)""",
        """_GDN_MODEL_TYPES = frozenset(
    {
        "qwen3_5_moe_text",
        "qwen3_5_text",
        "qwen3_next",
        "qwen4_exp_text",
        "qwen4_exp",
        "qwen4_moe_text",
        "qwen4_moe",
    }
)""",
        label="recoverssm register qwen4_exp/qwen4_moe model types",
    )
    replace_exact(
        p,
        """_GDN_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
)""",
        """_GDN_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    }
)""",
        label="recoverssm register Qwen4Exp/Qwen4Moe architectures",
    )


def patch_ascend_qwen4_exp_model_recoverssm() -> None:
    """Delegate Qwen4Exp GDN state shape/dtype hooks to qwen_gdn_recoverssm."""
    p = ASCEND_ROOT / "vllm_ascend/models/qwen4_exp/model.py"
    replace_exact(
        p,
        """    @classmethod
    def get_gdn_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        upstream_shape = super().get_gdn_mamba_state_shape_from_config
        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            return upstream_shape(vllm_config)
        from vllm_ascend.ops.head_parallel import get_head_sharded_state_shape

        return get_head_sharded_state_shape(vllm_config, upstream_shape)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        # vLLM uses these specs to align attention pages. PLE has a private
        # dense bank; only GDN's complete conv+SSM state shares QSA pages.
        return tuple(spec for spec in super().get_mamba_specs_from_config(vllm_config) if len(spec.shapes) == 2)""",
        """    @classmethod
    def get_gdn_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        from vllm_ascend.models.qwen_gdn_recoverssm import gdn_mamba_state_dtype_from_config

        return gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_gdn_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        from vllm_ascend.models.qwen_gdn_recoverssm import gdn_mamba_state_shape_from_config

        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            return gdn_mamba_state_shape_from_config(vllm_config)
        from vllm_ascend.ops.head_parallel import get_head_sharded_state_shape

        return get_head_sharded_state_shape(vllm_config, gdn_mamba_state_shape_from_config)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        # vLLM uses these specs to align attention pages. PLE has a private
        # dense bank; only GDN's complete conv+SSM(+replay) state shares QSA pages.
        return tuple(spec for spec in super().get_mamba_specs_from_config(vllm_config) if len(spec.shapes) in (2, 3))""",
        label="recoverssm wire AscendQwen4ExpForCausalLM GDN shape/dtype/specs",
    )
    replace_exact(
        p,
        """    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)""",
        """    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)""",
        label="recoverssm forward get_mamba_state_dtype_from_config on VL model",
    )


def patch_vllm_mamba_attn_replayssm_guard() -> None:
    """Guard BaseMambaAttentionMetadataBuilder.use_replayssm on 5-tensor ReplaySSM specs.

    Prevents IndexError on kv_cache_spec.shapes[4] when a hybrid model also has
    non-5-tensor Mamba layers (e.g. 1-tensor PLE ShortConv or 3-tensor GDN RecoverSSM).
    """
    p = VLLM_ROOT / "vllm/v1/attention/backends/mamba_attn.py"
    replace_exact(
        p,
        "        self.use_replayssm = vllm_config.cache_config.use_replayssm\n"
        "        self.replayssm_buffer_len = vllm_config.cache_config.replayssm_buffer_len",
        "        self.use_replayssm = vllm_config.cache_config.use_replayssm and len(kv_cache_spec.shapes) >= 5\n"
        "        self.replayssm_buffer_len = vllm_config.cache_config.replayssm_buffer_len",
        label="vllm mamba_attn guard use_replayssm on 5-tensor spec",
    )


def patch_ascend_mamba_hybrid_dual_track() -> None:
    """Add Dual-Track Align Lifecycle to AscendMambaHybridModelState.

    Hybrid architectures with both RecoverSSM layers (e.g. GDN) and standard
    non-RecoverSSM Mamba layers (e.g. PLE ShortConv) must isolate their
    num_accepted_tokens_gpu and _mamba_state_idx_gpu lifecycles so RecoverSSM's
    commit_step reset cannot clobber non-RecoverSSM state-index alignment.
    """
    p = ASCEND_ROOT / "vllm_ascend/worker/v2/model_states/mamba_hybrid.py"
    replace_exact(
        p,
        """from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridAttnMetadata,
    MambaHybridModelState,
)""",
        """from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridAttnMetadata,
    MambaHybridModelState,
    _fill_num_accepted_kernel,
    _scatter_num_accepted_kernel,
)""",
        label="dual-track align import accepted-token scatter/fill kernels",
    )
    replace_exact(
        p,
        """    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._layerwise_mamba_copy: _LayerwiseMambaCopyState | None = None
        self._layer_state_ranges: dict[str, tuple[int, int]] | None = None
        self._pending_bulk_copy: tuple[MambaSpecDecodeGPUContext, int, torch.Tensor] | None = None""",
        """    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._layerwise_mamba_copy: _LayerwiseMambaCopyState | None = None
        self._layer_state_ranges: dict[str, tuple[int, int]] | None = None
        self._pending_bulk_copy: tuple[MambaSpecDecodeGPUContext, int, torch.Tensor] | None = None
        self._mixed_recoverssm_checked: bool = False
        self._has_mixed_recoverssm: bool = False
        self._recoverssm_align_ctx: MambaSpecDecodeGPUContext | None = None
        self._non_recoverssm_align_ctx: MambaSpecDecodeGPUContext | None = None
        if self.recoverssm is not None:
            self._recoverssm_num_accepted_gpu = torch.ones(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            if self._align_mode:
                self._recoverssm_state_idx_gpu = torch.zeros(
                    self.max_num_reqs, dtype=torch.int32, device=self.device
                )
                self._recoverssm_src_col_gpu = torch.full(
                    (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
                )
                self._recoverssm_src_off_gpu = torch.zeros(
                    self.max_num_reqs, dtype=torch.int32, device=self.device
                )

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        if self.recoverssm is not None:
            self._recoverssm_num_accepted_gpu[req_index].fill_(1)
            if self._align_mode:
                self._recoverssm_state_idx_gpu[req_index].copy_(self._mamba_state_idx_gpu[req_index])

    @staticmethod
    def _slice_mamba_ctx(
        ctx: MambaSpecDecodeGPUContext,
        indices: list[int],
    ) -> MambaSpecDecodeGPUContext:
        idx_t = torch.tensor(indices, dtype=torch.long, device=ctx.state_base_addrs.device)
        return MambaSpecDecodeGPUContext(
            state_base_addrs=ctx.state_base_addrs.index_select(0, idx_t).contiguous(),
            state_block_strides=ctx.state_block_strides.index_select(0, idx_t).contiguous(),
            state_elem_sizes=ctx.state_elem_sizes.index_select(0, idx_t).contiguous(),
            state_inner_sizes=ctx.state_inner_sizes.index_select(0, idx_t).contiguous(),
            state_conv_widths=ctx.state_conv_widths.index_select(0, idx_t).contiguous(),
            state_group_indices=ctx.state_group_indices.index_select(0, idx_t).contiguous(),
            state_dim_row_count=ctx.state_dim_row_count.index_select(0, idx_t).contiguous(),
            state_dim_row_stride=ctx.state_dim_row_stride.index_select(0, idx_t).contiguous(),
            block_size=ctx.block_size,
            num_states=len(indices),
            mamba_group_ids=ctx.mamba_group_ids,
            num_groups=ctx.num_groups,
            num_accepted_tokens_snapshot=torch.zeros_like(ctx.num_accepted_tokens_snapshot),
            block_table_ptrs=ctx.block_table_ptrs,
            aligned_index_block_table_ptrs=ctx.aligned_index_block_table_ptrs,
            aligned_state_indices=ctx.aligned_state_indices,
            is_initialized=True,
            replayssm=ctx.replayssm,
        )

    def _ensure_mixed_recoverssm_split(
        self,
        kv_cache_config: KVCacheConfig | None = None,
        ctx: MambaSpecDecodeGPUContext | None = None,
    ) -> None:
        if self._mixed_recoverssm_checked or self.recoverssm is None:
            return
        forward_context = self.vllm_config.compilation_config.static_forward_context
        if kv_cache_config is not None and ctx is not None and ctx.is_initialized:
            rec_indices: list[int] = []
            non_rec_indices: list[int] = []
            idx = 0
            for mamba_group_id in self._mamba_group_ids:
                group = kv_cache_config.kv_cache_groups[mamba_group_id]
                for layer_name in group.layer_names:
                    spec = mamba_utils._get_mamba_spec_for_layer(group, layer_name)
                    layer = forward_context[layer_name]
                    n_states = len(self._mamba_state_copy_funcs[spec.mamba_type])
                    target = rec_indices if getattr(layer, "use_gdn_recoverssm", False) else non_rec_indices
                    target.extend(range(idx, idx + n_states))
                    idx += n_states
            self._mixed_recoverssm_checked = True
            if rec_indices and non_rec_indices:
                self._has_mixed_recoverssm = True
                self._recoverssm_align_ctx = self._slice_mamba_ctx(ctx, rec_indices)
                self._non_recoverssm_align_ctx = self._slice_mamba_ctx(ctx, non_rec_indices)
        elif kv_cache_config is None:
            from vllm.model_executor.layers.mamba.abstract import MambaBase

            has_rec = False
            has_non_rec = False
            for layer in forward_context.values():
                if isinstance(layer, MambaBase):
                    if getattr(layer, "use_gdn_recoverssm", False):
                        has_rec = True
                    else:
                        has_non_rec = True
            self._mixed_recoverssm_checked = True
            self._has_mixed_recoverssm = has_rec and has_non_rec""",
        label="dual-track align add split state buffers & helper methods",
    )
    replace_exact(
        p,
        """                self._mamba_state_copy_funcs,
                [block_tables[gid] for gid in mamba_group_ids],
            )
        return ctx""",
        """                self._mamba_state_copy_funcs,
                [block_tables[gid] for gid in mamba_group_ids],
            )
        if self.recoverssm is not None and not self._mixed_recoverssm_checked:
            self._ensure_mixed_recoverssm_split(kv_cache_config, ctx)
        return ctx""",
        label="dual-track align initialize split in _ensure_align_ctx",
    )
    replace_exact(
        p,
        """        ctx = self._ensure_align_ctx(kv_cache_config, mamba_group_ids, block_tables)

        # The state-advance + pre-copy kernels run every step; they fast-exit
        # per request when src_col < 0 or src_col == dst_col, so no copy
        # happens on steps that don't cross a block boundary.
        grid = ((num_reqs + _PREPROCESS_BLOCK_SIZE - 1) // _PREPROCESS_BLOCK_SIZE,)""",
        """        ctx = self._ensure_align_ctx(kv_cache_config, mamba_group_ids, block_tables)

        grid = ((num_reqs + _PREPROCESS_BLOCK_SIZE - 1) // _PREPROCESS_BLOCK_SIZE,)
        if self._has_mixed_recoverssm and self._non_recoverssm_align_ctx is not None and self._recoverssm_align_ctx is not None:
            # Dual-track align preprocess: keep non-RecoverSSM (e.g. PLE short-conv)
            # and RecoverSSM (e.g. GDN) state indices & acceptance counts decoupled.
            preprocess_mamba_align_fused_kernel[grid](
                input_batch.idx_mapping,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                input_batch.query_start_loc,
                self.num_accepted_tokens_gpu,
                self._mamba_src_col_gpu,
                self._mamba_src_off_gpu,
                num_reqs,
                BLOCK_SIZE=_PREPROCESS_BLOCK_SIZE,
                MAMBA_BLOCK_SIZE=mamba_spec.block_size,
            )
            self._non_recoverssm_align_ctx.run_fused_precopy(
                num_reqs,
                self._mamba_state_idx_gpu,
                self._mamba_src_col_gpu,
                self._mamba_src_off_gpu,
                input_batch.idx_mapping,
            )
            preprocess_mamba_align_fused_kernel[grid](
                input_batch.idx_mapping,
                self._recoverssm_state_idx_gpu,
                num_computed_tokens,
                input_batch.query_start_loc,
                self._recoverssm_num_accepted_gpu,
                self._recoverssm_src_col_gpu,
                self._recoverssm_src_off_gpu,
                num_reqs,
                BLOCK_SIZE=_PREPROCESS_BLOCK_SIZE,
                MAMBA_BLOCK_SIZE=mamba_spec.block_size,
            )
            self._recoverssm_align_ctx.run_fused_precopy(
                num_reqs,
                self._recoverssm_state_idx_gpu,
                self._recoverssm_src_col_gpu,
                self._recoverssm_src_off_gpu,
                input_batch.idx_mapping,
            )
            return

        # The state-advance + pre-copy kernels run every step; they fast-exit
        # per request when src_col < 0 or src_col == dst_col, so no copy
        # happens on steps that don't cross a block boundary.""",
        label="dual-track align split preprocess_state precopy",
    )
    replace_exact(
        p,
        """        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            input_batch.idx_mapping,
        )

    def copy_state_after_kv_load(self) -> None:""",
        """        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            input_batch.idx_mapping,
        )

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        if self.recoverssm is not None and not self._mixed_recoverssm_checked:
            self._ensure_mixed_recoverssm_split()
        if not self._has_mixed_recoverssm:
            super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
            return
        num_reqs = idx_mapping.shape[0]
        if num_reqs:
            if not isinstance(num_sampled, int):
                _scatter_num_accepted_kernel[(num_reqs,)](
                    idx_mapping,
                    num_sampled,
                    self.num_accepted_tokens_gpu,
                )
            else:
                _fill_num_accepted_kernel[(num_reqs,)](
                    idx_mapping,
                    self.num_accepted_tokens_gpu,
                    max(num_sampled, 1),
                )
        if self.recoverssm is not None:
            self.recoverssm.commit_step(
                num_sampled,
                idx_mapping,
                state_indices=(self._recoverssm_state_idx_gpu if self._align_mode else None),
                num_accepted_tokens=self._recoverssm_num_accepted_gpu,
            )
        if (
            num_reqs
            and self._align_mode
            and num_computed_tokens is not None
            and self._non_recoverssm_align_ctx is not None
        ):
            self._non_recoverssm_align_ctx.run_fused_postprocess_align(
                num_reqs,
                self.num_accepted_tokens_gpu,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                idx_mapping,
            )

    def copy_state_after_kv_load(self) -> None:""",
        label="dual-track align override postprocess_state for mixed RecoverSSM",
    )


def patch_ascend_gdn_recoverssm_cube_wy() -> None:
    """Add Ascend A2/A3 Pure-Cube + 1D-Unrolled WY-Gram GDN RecoverSSM Verify fast path."""
    p = ASCEND_ROOT / "vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py"
    replace_exact(
        p,
        '"""Verify a paged GDN window and emit replay records on Ascend."""\n\nimport torch',
        '"""Verify a paged GDN window and emit replay records on Ascend."""\n\nimport os\n\nimport torch',
        label="cube-wy import os in gdn_recoverssm_verify",
    )
    replace_exact(
        p,
        """        if pid_v == 0:
            tl.store(record_ptr + (V + offs_k) * stride_replay_dim, normalized_k, mask_k)
            tl.store(record_ptr + (V + K) * stride_replay_dim, decay)


def validate_gdn_state_replay(checkpoint, replay, hv, dv, dk, spec_query_len):""",
        """        if pid_v == 0:
            tl.store(record_ptr + (V + offs_k) * stride_replay_dim, normalized_k, mask_k)
            tl.store(record_ptr + (V + K) * stride_replay_dim, decay)


# ---------------------------------------------------------------------------
# Ascend Cube-WY Accelerated RecoverSSM Verify (rows >= 16, K=V=128, BM<=8)
# ---------------------------------------------------------------------------
# Exploits the exact algebraic WY identity for short speculative windows:
#   1. Reads checkpoint S_0 [128, 128] BF16 ONCE on the pure Cube engine:
#      [P, R] = S_0 @ [K^T, Q^T]  (eliminating 8x full-state vector updates).
#   2. Computes 8x8 causal Gram recurrence in pure 1D contiguous [128] vector ops.
# Speeds up B=32..128 RecoverSSM verify by 2.0x-2.37x inside NPUGraph with
# BF16-exact accuracy (max diff ~6e-5 vs sequential FP32 reference).

_CUBE_WY_WORKSPACES: dict[tuple[torch.device, int, int], dict[str, torch.Tensor]] = {}
_CUBE_WY_MIN_ROWS = 16


def _get_cube_wy_workspace(device: torch.device, hk: int, hv: int, rows: int) -> dict[str, torch.Tensor]:
    key = (device, hk, hv)
    ws = _CUBE_WY_WORKSPACES.get(key)
    if ws is None or int(ws["cap"]) < rows:
        cap = max(128, 1 << (rows - 1).bit_length())
        ws = {
            "cap": cap,
            "kq_t": torch.empty((cap * hk, 128, 16), device=device, dtype=torch.bfloat16),
            "pr": torch.empty((cap * hv, 128, 16), device=device, dtype=torch.float32),
            "pr_t": torch.empty((cap * hv, 16, 128), device=device, dtype=torch.float32),
            "gram_bf": torch.empty((cap * hk, 16, 16), device=device, dtype=torch.bfloat16),
            "gram": torch.empty((cap * hk, 16, 16), device=device, dtype=torch.float32),
            "k_norm": torch.empty((cap * hk, 8, 128), device=device, dtype=torch.float32),
            "g_log": torch.empty((cap * hv, 8), device=device, dtype=torch.float32),
            "beta": torch.empty((cap * hv, 8), device=device, dtype=torch.float32),
        }
        _CUBE_WY_WORKSPACES[key] = ws
    return ws


@triton.jit
def _gdn_recoverssm_stage0_gqa_kernel(
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    query_start_loc_ptr,
    kq_t_ptr,
    k_norm_ptr,
    g_log_ptr,
    beta_ptr,
    scale,
    softplus_beta,
    softplus_threshold,
    stride_a_t: tl.constexpr,
    stride_a_h: tl.constexpr,
    stride_b_t: tl.constexpr,
    stride_b_h: tl.constexpr,
    stride_q_t: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_qsl: tl.constexpr,
    NUM_KEY_HEADS: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    GQA: tl.constexpr,
    BK: tl.constexpr,
    BM: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
):
    pid_kh = tl.program_id(0)
    pid_b = tl.program_id(1)
    bos = tl.load(query_start_loc_ptr + pid_b * stride_qsl).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_qsl).to(tl.int64)
    query_len = eos - bos
    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < query_len
    tok = bos + offs_m

    q_f = tl.load(
        q_ptr + tok[:, None] * stride_q_t + pid_kh * stride_q_h + offs_k[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    k_f = tl.load(
        k_ptr + tok[:, None] * stride_k_t + pid_kh * stride_k_h + offs_k[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    if USE_QK_L2NORM:
        q_f = q_f * tl.rsqrt(tl.sum(q_f * q_f, axis=1)[:, None] + 1e-6)
        k_f = k_f * tl.rsqrt(tl.sum(k_f * k_f, axis=1)[:, None] + 1e-6)
    q_f = q_f * scale

    bkh = pid_b * NUM_KEY_HEADS + pid_kh
    tl.store(k_norm_ptr + bkh * BM * BK + offs_m[:, None] * BK + offs_k[None, :], k_f)

    base_kqt = kq_t_ptr + bkh * BK * (2 * BM)
    tl.store(base_kqt + offs_k[:, None] * (2 * BM) + offs_m[None, :], tl.trans(k_f).to(tl.bfloat16))
    tl.store(base_kqt + offs_k[:, None] * (2 * BM) + (BM + offs_m[None, :]), tl.trans(q_f).to(tl.bfloat16))

    for g_idx in tl.static_range(GQA):
        vh = pid_kh * GQA + g_idx
        neg_A = -tl.exp(tl.load(A_log_ptr + vh).to(tl.float32))
        dt_bias = tl.load(dt_bias_ptr + vh).to(tl.float32)
        a_f = tl.load(a_ptr + tok * stride_a_t + vh * stride_a_h, mask=mask_m, other=0.0).to(tl.float32)
        b_f = tl.load(b_ptr + tok * stride_b_t + vh * stride_b_h, mask=mask_m, other=0.0).to(tl.float32)
        x = a_f + dt_bias
        sp = tl.where(
            softplus_beta * x <= softplus_threshold,
            tl.log(1.0 + tl.exp(softplus_beta * x)) / softplus_beta,
            x,
        )
        g_log = tl.where(mask_m, neg_A * sp, 0.0)
        beta = tl.where(mask_m, tl.sigmoid(b_f), 0.0)
        bvh = pid_b * NUM_VALUE_HEADS + vh
        tl.store(g_log_ptr + bvh * BM + offs_m, g_log)
        tl.store(beta_ptr + bvh * BM + offs_m, beta)


@triton.jit
def _gdn_recoverssm_stage1_cube_kernel(
    state_ptr,
    state_indices_ptr,
    kq_t_ptr,
    pr_ptr,
    null_block_id,
    stride_sidx: tl.constexpr,
    state_strides: tl.constexpr,
    NUM_KEY_HEADS: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    GQA: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BM2: tl.constexpr,
):
    stride_sb: tl.constexpr = state_strides[0]
    stride_sh: tl.constexpr = state_strides[1]
    stride_sv: tl.constexpr = state_strides[2]
    stride_sk: tl.constexpr = state_strides[3]

    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)
    sidx = tl.load(state_indices_ptr + pid_b * stride_sidx).to(tl.int64)
    if sidx <= null_block_id:
        return

    offs_v = tl.arange(0, BV)
    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BM2)
    kh = pid_h // GQA
    bkh = pid_b * NUM_KEY_HEADS + kh
    bvh = pid_b * NUM_VALUE_HEADS + pid_h

    s0 = tl.load(
        state_ptr + sidx * stride_sb + pid_h * stride_sh + offs_v[:, None] * stride_sv + offs_k[None, :] * stride_sk
    )
    kqt = tl.load(kq_t_ptr + bkh * BK * BM2 + offs_k[:, None] * BM2 + offs_n[None, :])
    pr = tl.dot(s0, kqt, out_dtype=tl.float32)
    tl.store(pr_ptr + bvh * BV * BM2 + offs_v[:, None] * BM2 + offs_n[None, :], pr)


@triton.jit
def _gdn_recoverssm_stage2_1d_vec_kernel(
    pr_t_ptr,
    gram_ptr,
    k_norm_ptr,
    g_log_ptr,
    beta_ptr,
    v_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    out_ptr,
    replay_ptr,
    null_block_id,
    stride_v_t: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_sidx: tl.constexpr,
    replay_strides: tl.constexpr,
    NUM_KEY_HEADS: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    GQA: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BM: tl.constexpr,
):
    stride_rb: tl.constexpr = replay_strides[0]
    stride_rh: tl.constexpr = replay_strides[1]
    stride_rp: tl.constexpr = replay_strides[2]
    stride_rd: tl.constexpr = replay_strides[3]

    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)
    bos = tl.load(query_start_loc_ptr + pid_b * stride_qsl).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_qsl).to(tl.int64)
    if bos == eos:
        return
    query_len = eos - bos
    sidx = tl.load(state_indices_ptr + pid_b * stride_sidx).to(tl.int64)

    offs_v = tl.arange(0, BV)
    offs_k = tl.arange(0, BK)
    offs_m = tl.arange(0, BM)
    mask_m = offs_m < query_len
    tok = bos + offs_m

    if sidx <= null_block_id:
        tl.store(out_ptr + tok[:, None] * stride_o_t + pid_h * stride_o_h + offs_v[None, :], 0.0, mask=mask_m[:, None])
        return

    kh = pid_h // GQA
    bkh = pid_b * NUM_KEY_HEADS + kh
    bvh = pid_b * NUM_VALUE_HEADS + pid_h

    g0 = tl.load(g_log_ptr + bvh * BM + 0); b0 = tl.load(beta_ptr + bvh * BM + 0); c0 = g0; G0 = tl.exp(c0)
    g1 = tl.load(g_log_ptr + bvh * BM + 1); b1 = tl.load(beta_ptr + bvh * BM + 1); c1 = c0 + g1; G1 = tl.exp(c1)
    g2 = tl.load(g_log_ptr + bvh * BM + 2); b2 = tl.load(beta_ptr + bvh * BM + 2); c2 = c1 + g2; G2 = tl.exp(c2)
    g3 = tl.load(g_log_ptr + bvh * BM + 3); b3 = tl.load(beta_ptr + bvh * BM + 3); c3 = c2 + g3; G3 = tl.exp(c3)
    g4 = tl.load(g_log_ptr + bvh * BM + 4); b4 = tl.load(beta_ptr + bvh * BM + 4); c4 = c3 + g4; G4 = tl.exp(c4)
    g5 = tl.load(g_log_ptr + bvh * BM + 5); b5 = tl.load(beta_ptr + bvh * BM + 5); c5 = c4 + g5; G5 = tl.exp(c5)
    g6 = tl.load(g_log_ptr + bvh * BM + 6); b6 = tl.load(beta_ptr + bvh * BM + 6); c6 = c5 + g6; G6 = tl.exp(c6)
    g7 = tl.load(g_log_ptr + bvh * BM + 7); b7 = tl.load(beta_ptr + bvh * BM + 7); c7 = c6 + g7; G7 = tl.exp(c7)

    BM2: tl.constexpr = 2 * BM
    gb = gram_ptr + bkh * BM2 * BM2
    prb = pr_t_ptr + bvh * BM2 * BV
    vb = v_ptr + pid_h * stride_v_h
    ob = out_ptr + pid_h * stride_o_h
    rb = replay_ptr + sidx * stride_rb + pid_h * stride_rh

    p0 = tl.load(prb + 0 * BV + offs_v)
    r0 = tl.load(prb + 8 * BV + offs_v)
    v0 = tl.load(vb + (bos + 0) * stride_v_t + offs_v).to(tl.float32)
    u0 = (v0 - G0 * p0) * b0
    o0 = G0 * r0 + tl.load(gb + 8 * BM2 + 0) * u0
    tl.store(ob + (bos + 0) * stride_o_t + offs_v, o0)
    tl.store(rb + 0 * stride_rp + offs_v * stride_rd, u0)

    if query_len > 1:
        p1 = tl.load(prb + 1 * BV + offs_v)
        r1 = tl.load(prb + 9 * BV + offs_v)
        v1 = tl.load(vb + (bos + 1) * stride_v_t + offs_v).to(tl.float32)
        e10 = tl.exp(c1 - c0)
        u1 = (v1 - G1 * p1 - e10 * tl.load(gb + 1 * BM2 + 0) * u0) * b1
        o1 = G1 * r1 + e10 * tl.load(gb + 9 * BM2 + 0) * u0 + tl.load(gb + 9 * BM2 + 1) * u1
        tl.store(ob + (bos + 1) * stride_o_t + offs_v, o1)
        tl.store(rb + 1 * stride_rp + offs_v * stride_rd, u1)
    else:
        u1 = tl.zeros((BV,), dtype=tl.float32)

    if query_len > 2:
        p2 = tl.load(prb + 2 * BV + offs_v)
        r2 = tl.load(prb + 10 * BV + offs_v)
        v2 = tl.load(vb + (bos + 2) * stride_v_t + offs_v).to(tl.float32)
        e20 = tl.exp(c2 - c0); e21 = tl.exp(c2 - c1)
        u2 = (v2 - G2 * p2 - e20 * tl.load(gb + 2 * BM2 + 0) * u0 - e21 * tl.load(gb + 2 * BM2 + 1) * u1) * b2
        o2 = G2 * r2 + e20 * tl.load(gb + 10 * BM2 + 0) * u0 + e21 * tl.load(gb + 10 * BM2 + 1) * u1 + tl.load(gb + 10 * BM2 + 2) * u2
        tl.store(ob + (bos + 2) * stride_o_t + offs_v, o2)
        tl.store(rb + 2 * stride_rp + offs_v * stride_rd, u2)
    else:
        u2 = tl.zeros((BV,), dtype=tl.float32)

    if query_len > 3:
        p3 = tl.load(prb + 3 * BV + offs_v)
        r3 = tl.load(prb + 11 * BV + offs_v)
        v3 = tl.load(vb + (bos + 3) * stride_v_t + offs_v).to(tl.float32)
        e30 = tl.exp(c3 - c0); e31 = tl.exp(c3 - c1); e32 = tl.exp(c3 - c2)
        u3 = (v3 - G3 * p3 - e30 * tl.load(gb + 3 * BM2 + 0) * u0 - e31 * tl.load(gb + 3 * BM2 + 1) * u1 - e32 * tl.load(gb + 3 * BM2 + 2) * u2) * b3
        o3 = G3 * r3 + e30 * tl.load(gb + 11 * BM2 + 0) * u0 + e31 * tl.load(gb + 11 * BM2 + 1) * u1 + e32 * tl.load(gb + 11 * BM2 + 2) * u2 + tl.load(gb + 11 * BM2 + 3) * u3
        tl.store(ob + (bos + 3) * stride_o_t + offs_v, o3)
        tl.store(rb + 3 * stride_rp + offs_v * stride_rd, u3)
    else:
        u3 = tl.zeros((BV,), dtype=tl.float32)

    if query_len > 4:
        p4 = tl.load(prb + 4 * BV + offs_v)
        r4 = tl.load(prb + 12 * BV + offs_v)
        v4 = tl.load(vb + (bos + 4) * stride_v_t + offs_v).to(tl.float32)
        e40 = tl.exp(c4 - c0); e41 = tl.exp(c4 - c1); e42 = tl.exp(c4 - c2); e43 = tl.exp(c4 - c3)
        u4 = (v4 - G4 * p4 - e40 * tl.load(gb + 4 * BM2 + 0) * u0 - e41 * tl.load(gb + 4 * BM2 + 1) * u1 - e42 * tl.load(gb + 4 * BM2 + 2) * u2 - e43 * tl.load(gb + 4 * BM2 + 3) * u3) * b4
        o4 = G4 * r4 + e40 * tl.load(gb + 12 * BM2 + 0) * u0 + e41 * tl.load(gb + 12 * BM2 + 1) * u1 + e42 * tl.load(gb + 12 * BM2 + 2) * u2 + e43 * tl.load(gb + 12 * BM2 + 3) * u3 + tl.load(gb + 12 * BM2 + 4) * u4
        tl.store(ob + (bos + 4) * stride_o_t + offs_v, o4)
        tl.store(rb + 4 * stride_rp + offs_v * stride_rd, u4)
    else:
        u4 = tl.zeros((BV,), dtype=tl.float32)

    if query_len > 5:
        p5 = tl.load(prb + 5 * BV + offs_v)
        r5 = tl.load(prb + 13 * BV + offs_v)
        v5 = tl.load(vb + (bos + 5) * stride_v_t + offs_v).to(tl.float32)
        e50 = tl.exp(c5 - c0); e51 = tl.exp(c5 - c1); e52 = tl.exp(c5 - c2); e53 = tl.exp(c5 - c3); e54 = tl.exp(c5 - c4)
        u5 = (v5 - G5 * p5 - e50 * tl.load(gb + 5 * BM2 + 0) * u0 - e51 * tl.load(gb + 5 * BM2 + 1) * u1 - e52 * tl.load(gb + 5 * BM2 + 2) * u2 - e53 * tl.load(gb + 5 * BM2 + 3) * u3 - e54 * tl.load(gb + 5 * BM2 + 4) * u4) * b5
        o5 = G5 * r5 + e50 * tl.load(gb + 13 * BM2 + 0) * u0 + e51 * tl.load(gb + 13 * BM2 + 1) * u1 + e52 * tl.load(gb + 13 * BM2 + 2) * u2 + e53 * tl.load(gb + 13 * BM2 + 3) * u3 + e54 * tl.load(gb + 13 * BM2 + 4) * u4 + tl.load(gb + 13 * BM2 + 5) * u5
        tl.store(ob + (bos + 5) * stride_o_t + offs_v, o5)
        tl.store(rb + 5 * stride_rp + offs_v * stride_rd, u5)
    else:
        u5 = tl.zeros((BV,), dtype=tl.float32)

    if query_len > 6:
        p6 = tl.load(prb + 6 * BV + offs_v)
        r6 = tl.load(prb + 14 * BV + offs_v)
        v6 = tl.load(vb + (bos + 6) * stride_v_t + offs_v).to(tl.float32)
        e60 = tl.exp(c6 - c0); e61 = tl.exp(c6 - c1); e62 = tl.exp(c6 - c2); e63 = tl.exp(c6 - c3); e64 = tl.exp(c6 - c4); e65 = tl.exp(c6 - c5)
        u6 = (v6 - G6 * p6 - e60 * tl.load(gb + 6 * BM2 + 0) * u0 - e61 * tl.load(gb + 6 * BM2 + 1) * u1 - e62 * tl.load(gb + 6 * BM2 + 2) * u2 - e63 * tl.load(gb + 6 * BM2 + 3) * u3 - e64 * tl.load(gb + 6 * BM2 + 4) * u4 - e65 * tl.load(gb + 6 * BM2 + 5) * u5) * b6
        o6 = G6 * r6 + e60 * tl.load(gb + 14 * BM2 + 0) * u0 + e61 * tl.load(gb + 14 * BM2 + 1) * u1 + e62 * tl.load(gb + 14 * BM2 + 2) * u2 + e63 * tl.load(gb + 14 * BM2 + 3) * u3 + e64 * tl.load(gb + 14 * BM2 + 4) * u4 + e65 * tl.load(gb + 14 * BM2 + 5) * u5 + tl.load(gb + 14 * BM2 + 6) * u6
        tl.store(ob + (bos + 6) * stride_o_t + offs_v, o6)
        tl.store(rb + 6 * stride_rp + offs_v * stride_rd, u6)
    else:
        u6 = tl.zeros((BV,), dtype=tl.float32)

    if query_len > 7:
        p7 = tl.load(prb + 7 * BV + offs_v)
        r7 = tl.load(prb + 15 * BV + offs_v)
        v7 = tl.load(vb + (bos + 7) * stride_v_t + offs_v).to(tl.float32)
        e70 = tl.exp(c7 - c0); e71 = tl.exp(c7 - c1); e72 = tl.exp(c7 - c2); e73 = tl.exp(c7 - c3); e74 = tl.exp(c7 - c4); e75 = tl.exp(c7 - c5); e76 = tl.exp(c7 - c6)
        u7 = (v7 - G7 * p7 - e70 * tl.load(gb + 7 * BM2 + 0) * u0 - e71 * tl.load(gb + 7 * BM2 + 1) * u1 - e72 * tl.load(gb + 7 * BM2 + 2) * u2 - e73 * tl.load(gb + 7 * BM2 + 3) * u3 - e74 * tl.load(gb + 7 * BM2 + 4) * u4 - e75 * tl.load(gb + 7 * BM2 + 5) * u5 - e76 * tl.load(gb + 7 * BM2 + 6) * u6) * b7
        o7 = G7 * r7 + e70 * tl.load(gb + 15 * BM2 + 0) * u0 + e71 * tl.load(gb + 15 * BM2 + 1) * u1 + e72 * tl.load(gb + 15 * BM2 + 2) * u2 + e73 * tl.load(gb + 15 * BM2 + 3) * u3 + e74 * tl.load(gb + 15 * BM2 + 4) * u4 + e75 * tl.load(gb + 15 * BM2 + 5) * u5 + e76 * tl.load(gb + 15 * BM2 + 6) * u6 + tl.load(gb + 15 * BM2 + 7) * u7
        tl.store(ob + (bos + 7) * stride_o_t + offs_v, o7)
        tl.store(rb + 7 * stride_rp + offs_v * stride_rd, u7)

    k_f = tl.load(k_norm_ptr + bkh * BM * BK + offs_m[:, None] * BK + offs_k[None, :])
    g_vec = tl.load(g_log_ptr + bvh * BM + offs_m)
    tl.store(rb + offs_m[:, None] * stride_rp + (BV + offs_k[None, :]) * stride_rd, k_f, mask=mask_m[:, None])
    tl.store(rb + offs_m * stride_rp + (BV + BK) * stride_rd, tl.exp(g_vec), mask=mask_m)


def validate_gdn_state_replay(checkpoint, replay, hv, dv, dk, spec_query_len):""",
        label="cube-wy add Stage0/Stage1-Cube/Stage2-1D-Vec Triton kernels",
    )
    replace_exact(
        p,
        """    if rows and tokens:
        block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE)
        # Larger A5 tiles reduce repeated K-side loads when the remaining grid
        # still has enough programs to keep the device occupied.
        is_a5 = is_950()""",
        """    if rows and tokens:
        is_a5 = is_950()
        cube_wy_enabled = os.environ.get(
            "ASCEND_RECOVERSSM_CUBE_WY",
            os.environ.get("VLLM_ASCEND_RECOVERSSM_CUBE_WY", "1"),
        ) == "1"
        if (
            not is_a5
            and rows >= _CUBE_WY_MIN_ROWS
            and spec_query_len <= 8
            and dk == 128
            and dv == 128
            and checkpoint_state.dtype == torch.bfloat16
            and hv % hk == 0
            and cube_wy_enabled
        ):
            gqa = hv // hk
            ws = _get_cube_wy_workspace(q.device, hk, hv, rows)
            kq_t_buf = ws["kq_t"]
            pr_buf = ws["pr"]
            pr_t_buf = ws["pr_t"]
            gram_bf_buf = ws["gram_bf"]
            gram_buf = ws["gram"]
            k_norm_buf = ws["k_norm"]
            g_log_buf = ws["g_log"]
            beta_buf = ws["beta"]
            _gdn_recoverssm_stage0_gqa_kernel[(hk, rows)](
                A_log,
                a,
                b,
                dt_bias,
                q,
                k,
                query_start_loc,
                kq_t_buf,
                k_norm_buf,
                g_log_buf,
                beta_buf,
                scale,
                softplus_beta,
                softplus_threshold,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                q.stride(1),
                q.stride(2),
                k.stride(1),
                k.stride(2),
                query_start_loc.stride(0),
                NUM_KEY_HEADS=hk,
                NUM_VALUE_HEADS=hv,
                GQA=gqa,
                BK=128,
                BM=8,
                USE_QK_L2NORM=use_qk_l2norm_in_kernel,
            )
            kqt_v = kq_t_buf[: rows * hk]
            gbf_v = gram_bf_buf[: rows * hk]
            gf_v = gram_buf[: rows * hk]
            torch.bmm(kqt_v.transpose(1, 2), kqt_v, out=gbf_v)
            gf_v.copy_(gbf_v)
            _gdn_recoverssm_stage1_cube_kernel[(hv, rows)](
                checkpoint_state,
                state_indices,
                kq_t_buf,
                pr_buf,
                0,
                state_indices.stride(0),
                checkpoint_state.stride(),
                NUM_KEY_HEADS=hk,
                NUM_VALUE_HEADS=hv,
                GQA=gqa,
                BK=128,
                BV=128,
                BM2=16,
            )
            pr_t_buf[: rows * hv].copy_(pr_buf[: rows * hv].transpose(1, 2))
            _gdn_recoverssm_stage2_1d_vec_kernel[(hv, rows)](
                pr_t_buf,
                gram_buf,
                k_norm_buf,
                g_log_buf,
                beta_buf,
                v,
                query_start_loc,
                state_indices,
                out,
                replay_cache,
                0,
                v.stride(1),
                v.stride(2),
                out.stride(1),
                out.stride(2),
                query_start_loc.stride(0),
                state_indices.stride(0),
                replay_cache.stride(),
                NUM_KEY_HEADS=hk,
                NUM_VALUE_HEADS=hv,
                GQA=gqa,
                BK=128,
                BV=128,
                BM=8,
            )
            return out

        block_v = min(triton.next_power_of_2(dv), RECOVERSSM_VALUE_TILE)
        # Larger A5 tiles reduce repeated K-side loads when the remaining grid
        # still has enough programs to keep the device occupied.""",
        label="cube-wy dispatch Ascend A2/A3 Cube-WY verify fast path",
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
    patch_ascend_qwen_gdn_recoverssm()
    patch_ascend_qwen4_exp_model_recoverssm()
    patch_vllm_mamba_attn_replayssm_guard()
    patch_ascend_mamba_hybrid_dual_track()
    patch_ascend_gdn_recoverssm_cube_wy()
    print("=== ALL QWEN4-OPT PATCHES APPLIED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
