# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-channel symmetric int8 weight quantization preview & serialized footprint estimator."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TypedDict

import torch
from torch import Tensor

from .models import TopoCrfModel, count_parameters


class WeightFootprintDict(TypedDict):
    """Typed JSON representation of WeightFootprint."""

    num_params: int
    fp32_bytes: int
    fp32_kib: float
    fp16_bytes: int
    fp16_kib: float
    int8_bytes: int
    int8_kib: float
    quantized_weight_params: int
    fp32_kept_params: int
    num_scales: int


@dataclass(frozen=True, slots=True)
class WeightFootprint:
    """Serialized weight footprint across fp32, fp16, and per-channel symmetric int8."""

    num_params: int
    fp32_bytes: int
    fp16_bytes: int
    int8_bytes: int
    quantized_weight_params: int
    fp32_kept_params: int
    num_scales: int

    def to_dict(self) -> WeightFootprintDict:
        return {
            "num_params": self.num_params,
            "fp32_bytes": self.fp32_bytes,
            "fp32_kib": self.fp32_bytes / 1024.0,
            "fp16_bytes": self.fp16_bytes,
            "fp16_kib": self.fp16_bytes / 1024.0,
            "int8_bytes": self.int8_bytes,
            "int8_kib": self.int8_bytes / 1024.0,
            "quantized_weight_params": self.quantized_weight_params,
            "fp32_kept_params": self.fp32_kept_params,
            "num_scales": self.num_scales,
        }


def _is_quantizable_matrix_param(name: str, param: Tensor) -> bool:
    """Selects Conv1d, Linear, and GRU 2D/3D weight matrices (keeps LayerNorm, biases, CRF in fp32)."""
    if name.startswith("crf."):
        return False
    if param.ndim < 2:
        return False
    return "weight" in name


def quantize_tensor_per_channel_sym_int8(weight: Tensor) -> Tensor:
    """Per-output-channel symmetric int8 fake-quantization (dim 0 = output channel)."""
    w = weight.detach().to(torch.float32)
    reduce_dims = tuple(range(1, w.ndim))
    max_abs = w.abs().amax(dim=reduce_dims, keepdim=True)
    scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return (q * scale).to(weight.dtype)


def estimate_weight_footprint(model: TopoCrfModel) -> WeightFootprint:
    """Computes exact serialized fp32, fp16, and per-channel symmetric int8 weight byte sizes."""
    total_params = count_parameters(model)
    quant_params = 0
    fp32_kept = 0
    num_scales = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_quantizable_matrix_param(name, param):
            quant_params += param.numel()
            num_scales += int(param.shape[0])
        else:
            fp32_kept += param.numel()
    return WeightFootprint(
        num_params=total_params,
        fp32_bytes=total_params * 4,
        fp16_bytes=total_params * 2,
        int8_bytes=quant_params * 1 + fp32_kept * 4 + num_scales * 4,
        quantized_weight_params=quant_params,
        fp32_kept_params=fp32_kept,
        num_scales=num_scales,
    )


def clone_with_int8_weight_preview(model: TopoCrfModel) -> TopoCrfModel:
    """Returns a deep-copied model with per-channel symmetric int8 fake-quantized weight matrices."""
    q_model = copy.deepcopy(model)
    with torch.no_grad():
        for name, param in q_model.named_parameters():
            if param.requires_grad and _is_quantizable_matrix_param(name, param):
                param.copy_(quantize_tensor_per_channel_sym_int8(param))
    return q_model
