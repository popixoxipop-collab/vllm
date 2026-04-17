# SPDX-License-Identifier: Apache-2.0
"""
adaptive_expert_quant.py
========================
Adaptive Expert Quantization (AEQ) — per-expert mixed precision for MoE models.

Core idea: expert importance profiling shows extreme long-tail distribution.
R01 experts (top-1 per layer) handle 4.8% of traffic with imp=0.81,
while R64+ experts handle <0.1% each. Uniform quantization wastes precision
on low-importance experts and degrades high-importance ones equally.

AEQ assigns different bit-widths per expert based on importance:
  R01:     BF16  (full precision, ~36 experts)
  R02-R08: FP8   (optional, ~252 experts)
  R09+:    MXFP4 (default quantized, ~4320 experts)

This module wraps FusedMoE to split expert dispatch by dtype group,
running optimized kernels per group and combining outputs.

Usage (inside vLLM apply_model or after model load):
    from vllm.model_executor.layers.fused_moe.adaptive_expert_quant import (
        apply_adaptive_expert_quant,
    )

    apply_adaptive_expert_quant(
        model,
        expert_ranking="expert_ranking.json",
        bf16_budget=32,
    )
"""
from __future__ import annotations

import gc
import json
import os
import re
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# caching_allocator_warmup 패치 (transformers 5.x MXFP4 OOM 방지)
try:
    import transformers.modeling_utils as _tmu
    _tmu.caching_allocator_warmup = lambda *a, **kw: None
except (ImportError, AttributeError):
    pass

from vllm.logger import init_logger

logger = init_logger(__name__)


class AdaptiveExpertDispatcher(nn.Module):
    """
    Per-expert mixed precision dispatcher.

    Wraps the original MoE experts module and splits dispatch into:
    - BF16 group: high-importance experts with full precision weights
    - Default group: remaining experts using original quantized forward
    """

    def __init__(
        self,
        original_experts: nn.Module,
        bf16_weights: dict[int, dict[str, torch.Tensor]],
        num_experts: int,
        activation_alpha: float = 1.702,
        activation_limit: float = 7.0,
    ):
        super().__init__()
        self.original_experts = original_experts
        self.bf16_expert_ids = set(bf16_weights.keys())
        self.num_experts = num_experts
        self._alpha = activation_alpha
        self._limit = activation_limit

        self._bf16_gate_up = nn.ParameterDict()
        self._bf16_down = nn.ParameterDict()
        for eid, weights in bf16_weights.items():
            self._bf16_gate_up[str(eid)] = nn.Parameter(
                weights["gate_up"], requires_grad=False,
            )
            self._bf16_down[str(eid)] = nn.Parameter(
                weights["down"], requires_grad=False,
            )

        n_bf16 = len(bf16_weights)
        bf16_mb = sum(
            w.numel() * 2 for ws in bf16_weights.values() for w in ws.values()
        ) / 1e6
        logger.info(
            "AEQ: %d BF16 experts (%.0fMB) + %d default experts",
            n_bf16, bf16_mb, num_experts - n_bf16,
        )

    def _apply_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """SwiGLU-OAI activation (matches GPT-OSS experts)."""
        guf = gate_up.float()
        gate = guf[..., ::2].clamp(max=self._limit)
        up = guf[..., 1::2].clamp(min=-self._limit, max=self._limit)
        return ((up + 1) * (gate * torch.sigmoid(gate * self._alpha))).to(
            gate_up.dtype
        )

    def _bf16_expert_forward(
        self, expert_id: int, hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        eid = str(expert_id)
        h = hidden_states.to(self._bf16_gate_up[eid].dtype)
        gate_up = h @ self._bf16_gate_up[eid]
        activated = self._apply_activation(gate_up)
        return activated.to(self._bf16_down[eid].dtype) @ self._bf16_down[eid]

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_indices: torch.Tensor,
        routing_weights: torch.Tensor,
    ) -> torch.Tensor:
        next_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(
            router_indices, num_classes=self.num_experts,
        ).permute(2, 1, 0)

        for ei in torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero():
            eidx = int(ei[0])
            if eidx >= self.num_experts:
                continue

            top_k_pos, token_idx = torch.where(expert_mask[eidx])

            if eidx in self.bf16_expert_ids:
                out = self._bf16_expert_forward(eidx, hidden_states[token_idx])
            else:
                h = hidden_states[token_idx]
                single_ri = torch.full(
                    (len(token_idx), 1), eidx,
                    dtype=router_indices.dtype, device=router_indices.device,
                )
                single_rw = torch.ones(
                    (len(token_idx), 1),
                    dtype=routing_weights.dtype, device=routing_weights.device,
                )
                out = self.original_experts(h, single_ri, single_rw)

            next_states.index_add_(
                0, token_idx,
                (out * routing_weights[token_idx, top_k_pos, None]).to(
                    hidden_states.dtype
                ),
            )

        return next_states


def load_expert_bf16_weights(
    model_path: str,
    layer_idx: int,
    expert_ids: list[int],
) -> dict[int, dict[str, torch.Tensor]]:
    """Load specific expert weights from safetensors and convert to BF16."""
    from safetensors import safe_open

    try:
        from transformers.integrations.mxfp4 import _convert_moe_packed_tensors
    except ImportError:
        from transformers.integrations.mxfp4 import (
            convert_moe_packed_tensors as _convert_moe_packed_tensors,
        )

    idx_file = os.path.join(model_path, "model.safetensors.index.json")
    with open(idx_file) as f:
        weight_map = json.load(f)["weight_map"]

    snap_dir = os.path.dirname(idx_file)
    prefix = f"model.layers.{layer_idx}.mlp.experts."
    needed = [
        "gate_up_proj_blocks", "gate_up_proj_scales",
        "down_proj_blocks", "down_proj_scales",
    ]

    shard_keys: dict[str, list[tuple[str, str]]] = {}
    for attr in needed:
        shard = weight_map.get(prefix + attr)
        if shard:
            shard_keys.setdefault(shard, []).append((attr, prefix + attr))

    if not shard_keys:
        raise RuntimeError(f"L{layer_idx}: weight_map blocks not found")

    loaded: dict[str, torch.Tensor] = {}
    for shard_file, key_pairs in shard_keys.items():
        with safe_open(
            os.path.join(snap_dir, shard_file), framework="pt", device="cpu",
        ) as f:
            for attr, full_key in key_pairs:
                loaded[attr] = f.get_tensor(full_key)

    gate_up_full = _convert_moe_packed_tensors(
        loaded["gate_up_proj_blocks"].cpu(),
        loaded["gate_up_proj_scales"].cpu(),
        dtype=torch.bfloat16,
    )
    down_full = _convert_moe_packed_tensors(
        loaded["down_proj_blocks"].cpu(),
        loaded["down_proj_scales"].cpu(),
        dtype=torch.bfloat16,
    )
    del loaded

    result = {}
    for eid in expert_ids:
        result[eid] = {
            "gate_up": gate_up_full[eid].clone(),
            "down": down_full[eid].clone(),
        }

    del gate_up_full, down_full
    gc.collect()
    return result


def apply_adaptive_expert_quant(
    model: nn.Module,
    expert_ranking: dict | str | Path,
    bf16_budget: int = 32,
    model_path: str | None = None,
    strategy: str = "r01",
) -> dict[int, list[int]]:
    """
    Apply Adaptive Expert Quantization to a loaded model.

    Args:
        model: Loaded MoE model
        expert_ranking: Path to expert_ranking.json or loaded dict
        bf16_budget: Max number of experts to convert to BF16
        model_path: Path to safetensors (auto-detected if None)
        strategy: "r01" (one per layer) or "global_topk" (global ranking)

    Returns:
        dequant_map: {layer_idx: [expert_ids]} applied
    """
    if isinstance(expert_ranking, (str, Path)):
        with open(expert_ranking) as f:
            ranking = json.load(f)
    else:
        ranking = expert_ranking

    # Build dequant map
    dequant_map: dict[int, list[int]] = {}

    if strategy == "r01":
        layer_top1: dict[int, dict] = {}
        for entry in ranking.get("global", []):
            li = entry["layer"]
            if li not in layer_top1:
                layer_top1[li] = entry
        sorted_r01 = sorted(
            layer_top1.values(), key=lambda x: x["importance"], reverse=True,
        )[:bf16_budget]
        for entry in sorted_r01:
            dequant_map.setdefault(entry["layer"], []).append(entry["expert_id"])
    elif strategy == "global_topk":
        for entry in ranking["global"][:bf16_budget]:
            dequant_map.setdefault(entry["layer"], []).append(entry["expert_id"])

    # Find model path
    if model_path is None:
        import glob as _g
        for pattern in [
            "/kaggle/input/**/model.safetensors.index.json",
            "/tmp/.cache_hf/**/model.safetensors.index.json",
        ]:
            hits = _g.glob(pattern, recursive=True)
            if hits:
                model_path = os.path.dirname(hits[0])
                break
        if model_path is None:
            raise RuntimeError("model.safetensors.index.json not found")

    layers = _get_model_layers(model)

    total_params = 0
    for layer_idx in sorted(dequant_map):
        expert_ids = dequant_map[layer_idx]
        layer = layers[layer_idx]
        mlp = layer.mlp
        expert_module = getattr(mlp, "experts", mlp)

        logger.info("AEQ L%d: %d experts → BF16 %s", layer_idx, len(expert_ids), expert_ids)

        bf16_weights = load_expert_bf16_weights(model_path, layer_idx, expert_ids)

        try:
            dev = next(p.device for p in expert_module.parameters())
        except StopIteration:
            dev = torch.device("cuda")

        for eid in bf16_weights:
            bf16_weights[eid] = {k: v.to(dev) for k, v in bf16_weights[eid].items()}

        alpha = float(getattr(expert_module, "alpha", 1.702))
        limit = float(getattr(expert_module, "limit", 7.0))
        num_experts = getattr(expert_module, "num_experts", 128)

        dispatcher = AdaptiveExpertDispatcher(
            original_experts=expert_module,
            bf16_weights=bf16_weights,
            num_experts=num_experts,
            activation_alpha=alpha,
            activation_limit=limit,
        )

        mlp.experts = dispatcher

        def _aeq_forward(self_mlp, hidden_states):
            bsz, seq, hdim = hidden_states.shape
            hs = hidden_states.reshape(-1, hdim)
            _, router_scores, router_indices = self_mlp.router(hs)
            hs = self_mlp.experts(hs, router_indices, router_scores)
            return hs.reshape(bsz, seq, hdim), router_scores

        mlp.forward = types.MethodType(_aeq_forward, mlp)

        n_params = sum(p.numel() for p in dispatcher._bf16_gate_up.parameters()) + \
                   sum(p.numel() for p in dispatcher._bf16_down.parameters())
        total_params += n_params

        torch.cuda.empty_cache()
        vram = torch.cuda.memory_allocated() / 1e9
        logger.info(
            "AEQ L%d: done %d experts BF16 (%dM params), VRAM=%.1fGB",
            layer_idx, len(expert_ids), n_params // 1_000_000, vram,
        )

    total_vram = torch.cuda.memory_allocated() / 1e9
    total_gpu = 0.0
    if torch.cuda.is_available():
        total_gpu = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info(
        "AEQ complete: %d layers, %d experts, %dM params, VRAM=%.1f/%.1fGB",
        len(dequant_map),
        sum(len(v) for v in dequant_map.values()),
        total_params // 1_000_000,
        total_vram, total_gpu,
    )

    return dequant_map


def _get_model_layers(model: nn.Module) -> list:
    """Extract layer list from model (supports multiple architectures)."""
    for attr in ("model", "transformer", "gpt_neox"):
        inner = getattr(model, attr, None)
        if inner is None:
            continue
        for la in ("layers", "h", "blocks"):
            ls = getattr(inner, la, None)
            if ls is not None:
                return list(ls)

    layers_dict: dict[int, nn.Module] = {}
    for name, mod in model.named_modules():
        m = re.match(r"^.*\.layers\.(\d+)$", name)
        if m:
            layers_dict[int(m.group(1))] = mod
    if layers_dict:
        return [layers_dict[i] for i in sorted(layers_dict)]

    raise RuntimeError(f"Cannot find layers in {type(model).__name__}")
