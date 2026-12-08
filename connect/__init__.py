from __future__ import annotations
import logging
import random
from typing import Optional, Sequence
import os
import math

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any, Callable
import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    from torch import _dynamo as _torch_dynamo
except ImportError:
    _torch_dynamo = None


def _disable_dynamo(fn):
    if _torch_dynamo is None:
        return fn
    return _torch_dynamo.disable(fn)


_METRICS = (
    "x_norm2", "f_par_norm2", "f_ortho_norm2",
    "rho_par", "rho_ortho", "cos_x_out"
)

TAG2ID = {"attn": 0, "mlp": 1, "conv": 2}
ID2TAG = {v: k for k, v in TAG2ID.items()}
N_TAG   = len(TAG2ID)

_KNOWN_PATTERNS = (
    "rezero_constrained",
    "rezero",
    "rescale_stream",
    # HOUSEHOLDER_RESIDUAL_PATCH_V1
    "householder",
    "householder_attenuation",
    "householder_identity",
    # TRI_COMPONENT_FIXED_V1
    "tri_component",
)

_METHOD_ALIASES = {
    "radial_sde": "sde",
    "chi": "sde",
    "chi_sde": "sde",
    "orthogonal_sde": "sde",
    "ours": "sde",
}

@dataclass
class ConnStat:
    module_name  : str   # module name (e.g. attn, mlp, conv)
    block_id     : int   # block id
    x_norm2      : float # residual stream scale
    f_par_norm2  : float # attention/MLP's x parallel component
    f_ortho_norm2: float # attention/MLP's x orthogonal component
    rho_par      : float # x parallel component ratio
    rho_ortho    : float # x orthogonal component ratio
    cos_x_out    : float # x and attention/MLP's cosine similarity
    extras       : Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_list(cls, t: list) -> "ConnStat":
        module_id_or_name = t[0]
        if isinstance(module_id_or_name, str):
            assert module_id_or_name in TAG2ID, f"Unknown module name: {module_id_or_name}"
            module_name = module_id_or_name
        else:
            module_idx = int(module_id_or_name)
            assert module_idx in ID2TAG, f"Unknown module id: {module_idx}"
            module_name = ID2TAG[module_idx]

        block_id = int(t[1])
        return cls(module_name, block_id, *t[2:])     # type: ignore

    def metrics(self) -> Dict[str, float]:
        """Return a dictionary of the scalar metrics stored in this object."""
        metrics = {k: getattr(self, k) for k in _METRICS}
        metrics.update({f"pattern/{k}": v for k, v in self.extras.items()})
        return metrics

@dataclass
class RawConnStat:
    dim          : int          # dimension of the residual stream
    eps          : torch.Tensor # eps for numerical stability
    x            : torch.Tensor # residual stream
    f_x          : torch.Tensor # attention/MLP/conv(if channel-wise) output

    # Optional or computed later
    stream       : Optional[torch.Tensor]

    dot          : Optional[torch.Tensor] = None # dot product
    x_norm2      : Optional[torch.Tensor] = None # residual stream scale
    f_par        : Optional[torch.Tensor] = None # attention/MLP's x parallel component
    f_ortho      : Optional[torch.Tensor] = None # attention/MLP's x orthogonal component
    pattern      : str = "default"
    extras       : Dict[str, torch.Tensor] = field(default_factory=dict)

def _normalize_method_and_pattern(method: str, pattern: Optional[str]) -> Tuple[str, str]:
    if not method:
        raise ValueError("connect method must be a non-empty string")

    method_norm = method.strip().lower().replace("-", "_")
    pattern_norm = (pattern or "default").strip().lower().replace("-", "_")
    pattern_norm = pattern_norm.lstrip("_") or "default"

    inferred_pattern: Optional[str] = None
    for candidate in _KNOWN_PATTERNS:
        suffix = f"_{candidate}"
        if method_norm.endswith(suffix):
            method_norm = method_norm[: -len(suffix)]
            inferred_pattern = candidate
            break
        if method_norm == candidate:
            method_norm = "linear"
            inferred_pattern = candidate
            break

    if inferred_pattern is not None:
        if pattern_norm in ("default", "none"):
            pattern_norm = inferred_pattern
        elif pattern_norm != inferred_pattern:
            raise ValueError(
                f"pattern mismatch: pattern='{pattern_norm}' conflicts with method-derived pattern '{inferred_pattern}'"
            )

    if pattern_norm not in ("default", "none") and pattern_norm not in _KNOWN_PATTERNS:
        raise ValueError(f"unknown connection pattern: {pattern_norm}")

    base_method = method_norm or "linear"
    return base_method, pattern_norm


def _ensure_components(results: RawConnStat) -> RawConnStat:
    """Ensure dot/x_norm2/f_par/f_ortho are populated on the RawConnStat."""
    if (
        results.dot is not None
        and results.x_norm2 is not None
        and results.f_par is not None
        and results.f_ortho is not None
    ):
        return results

    dim = results.dim
    eps = results.eps
    x = results.x
    f_x = results.f_x

    dot = (x * f_x).sum(dim, keepdim=True)
    x_norm2 = (x * x).sum(dim, keepdim=True).float().clamp_min(eps)
    scale = (dot / x_norm2).to(dtype=x.dtype)
    f_par = scale * x
    f_ortho = f_x - f_par

    results.dot = dot
    results.x_norm2 = x_norm2
    results.f_par = f_par
    results.f_ortho = f_ortho
    return results

def _orthogonal_channel(x: torch.Tensor, f_x: torch.Tensor, dim: int, eps: torch.Tensor) -> Tuple[torch.Tensor, RawConnStat]:
    """
    orthogonal residual connection
    x   : residual stream
    f_x : attention/MLP/conv(if channel-wise) output
    """
    # eps      = eps.to(x.device) # torch.compiler hate this
    dot      = (x * f_x).sum(dim, keepdim=True)
    x_norm2  = (x * x  ).sum(dim, keepdim=True).float() + eps
    scale = (dot / x_norm2).to(dtype=x.dtype)  # [B,1]
    f_par = scale * x
    f_ortho = f_x - f_par

    results = RawConnStat(
        dim=dim,
        eps=eps,
        x=x,
        f_x=f_x,
        stream=None,
        dot=dot,
        x_norm2=x_norm2,
        f_par=f_par,
        f_ortho=f_ortho,
    )
    return f_ortho, results

def _orthogonal_global(x: torch.Tensor, f_x: torch.Tensor, dim: int, eps: torch.Tensor) -> Tuple[torch.Tensor, RawConnStat]:
    """
    orthogonal residual connection
    x   : residual stream
    f_x : conv output
    """    
    original_shape = x.shape
    positive_dim = dim if dim >= 0 else len(original_shape) + dim

    # eps = eps.to(x.device)
    x_view   = x.flatten(dim)          # [B, CHW...]
    f_view   = f_x.flatten(dim)        # same
    dot      = (x_view * f_view).sum(dim=dim, keepdim=True)  # [B,1]
    x_norm2  = (x_view * x_view).sum(dim=dim, keepdim=True).float() + eps

    scale = (dot / x_norm2).to(dtype=x.dtype)  # [B,1]
    unsqueeze_times = len(original_shape) - positive_dim - 1
    for _ in range(unsqueeze_times):
        scale = scale.unsqueeze(-1)
    f_par = scale * x  # broadcast
    f_ortho = f_x - f_par

    results = RawConnStat(
        dim=dim,
        eps=eps,
        x=x,
        f_x=f_x,
        stream=None,
        dot=dot,
        x_norm2=x_norm2,
        f_par=f_par,
        f_ortho=f_ortho,
    )
    return f_ortho, results




# AROR_HIERARCHICAL_METRIC_V3

def _aror_env_float(name: str, default: float) -> float:
    value = float(os.environ.get(name, str(default)))
    if not torch.isfinite(torch.tensor(value, dtype=torch.float32)):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _aror_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "1" if default else "0")
    normalized = str(raw).strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be boolean-like, got {raw!r}")


def _aror_env_int_list(name: str, default: str) -> List[int]:
    raw = os.environ.get(name, default)
    try:
        values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError(
            f"{name} must be comma-separated integers, got {raw!r}"
        ) from error
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain positive integers, got {values}")
    return values


def _aror_env_float_list(name: str, count: int) -> List[float]:
    raw = os.environ.get(name, "")
    if raw.strip():
        try:
            values = [
                float(item.strip()) for item in raw.split(",") if item.strip()
            ]
        except ValueError as error:
            raise ValueError(
                f"{name} must be comma-separated floats, got {raw!r}"
            ) from error
        if len(values) != count:
            raise ValueError(f"{name} needs {count} values, got {len(values)}")
    else:
        values = [1.0 / count] * count
    if any(
        (not torch.isfinite(torch.tensor(value))) or value < 0.0
        for value in values
    ):
        raise ValueError(
            f"{name} must contain finite nonnegative weights, got {values}"
        )
    total = sum(values)
    if total <= 0.0:
        raise ValueError(f"{name} weights must sum to a positive number")
    return [value / total for value in values]


def _aror_metric_channel_dim(x: torch.Tensor) -> int:
    if x.ndim == 3:
        return 2
    if x.ndim == 4:
        return 1
    raise ValueError(
        "AROR supports ViT [B,N,C] and CNN [B,C,H,W] tensors; "
        f"got shape={tuple(x.shape)}"
    )


def _aror_validate_vit_tensor(x: torch.Tensor, dim: int) -> None:
    # Kept under the original function name for backward compatibility.
    positive_dim = dim if dim >= 0 else x.ndim + dim
    expected = _aror_metric_channel_dim(x)
    if positive_dim != expected:
        raise ValueError(
            "AROR metric projection must reduce over the feature/channel axis; "
            f"got shape={tuple(x.shape)}, dim={dim}, expected_dim={expected}"
        )
def _aror_group_statistic(
    x: torch.Tensor,
    *,
    groups: int,
    statistic: str,
    layout: str,
) -> torch.Tensor:
    # Unified ViT/CNN implementation.
    #
    # Let x_b have one feature/channel axis C and structural axes Omega.
    # For each channel group G_k, compute
    #   m_{b,k} = mean_{c in G_k, s in Omega} phi(x_{b,s,c})
    # where phi(z)=z^2 for second moment and centered z^2 for variance.
    #
    # ViT : x=[B,N,C], channel_dim=2, Omega=tokens N.
    # CNN : x=[B,C,H,W], channel_dim=1, Omega=pixels HxW.
    #
    # The same equal-as-possible contiguous partition is used in both
    # architecture families. When C is divisible by K, all groups are equal.
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    if statistic not in ("second_moment", "variance"):
        raise ValueError(
            "RIEMANN_STAT must be second_moment or variance, "
            f"got {statistic!r}"
        )
    if layout not in ("contiguous", "interleaved"):
        raise ValueError(
            "RIEMANN_LAYOUT must be contiguous or interleaved, "
            f"got {layout!r}"
        )

    channel_dim = _aror_metric_channel_dim(x)
    channels = int(x.shape[channel_dim])
    if groups > channels:
        raise ValueError(
            f"metric groups={groups} exceed feature channels={channels}"
        )

    x_fp32 = x.float()
    batch = int(x.shape[0])
    reduce_dims = tuple(range(1, x.ndim))
    output_shape = [batch] + [1] * (x.ndim - 1)
    pieces = []

    if layout == "contiguous":
        base, remainder = divmod(channels, groups)
        start = 0
        for group_id in range(groups):
            group_width = base + (1 if group_id < remainder else 0)
            end = start + group_width
            index = torch.arange(start, end, device=x.device)
            chunk = x_fp32.index_select(channel_dim, index)

            if statistic == "second_moment":
                value = chunk.square().mean(
                    dim=reduce_dims,
                    keepdim=True,
                )
            else:
                mean = chunk.mean(dim=reduce_dims, keepdim=True)
                value = (chunk - mean).square().mean(
                    dim=reduce_dims,
                    keepdim=True,
                )

            expanded_shape = list(output_shape)
            expanded_shape[channel_dim] = group_width
            pieces.append(value.expand(*expanded_shape))
            start = end

        return torch.cat(pieces, dim=channel_dim)

    output = torch.empty(
        *output_shape[:channel_dim],
        channels,
        *output_shape[channel_dim + 1:],
        device=x.device,
        dtype=torch.float32,
    )
    for group_id in range(groups):
        index = torch.arange(
            group_id,
            channels,
            groups,
            device=x.device,
        )
        chunk = x_fp32.index_select(channel_dim, index)
        if statistic == "second_moment":
            value = chunk.square().mean(
                dim=reduce_dims,
                keepdim=True,
            )
        else:
            mean = chunk.mean(dim=reduce_dims, keepdim=True)
            value = (chunk - mean).square().mean(
                dim=reduce_dims,
                keepdim=True,
            )

        expanded_shape = list(output_shape)
        expanded_shape[channel_dim] = int(index.numel())
        output.index_copy_(
            channel_dim,
            index,
            value.expand(*expanded_shape),
        )
    return output
def _aror_raw_metric_for_scale(
    x: torch.Tensor,
    *,
    groups: int,
    statistic: str,
    layout: str,
    q: float,
    eps_value: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    stat = _aror_group_statistic(
        x,
        groups=groups,
        statistic=statistic,
        layout=layout,
    )
    channel_dim = _aror_metric_channel_dim(x)
    raw = torch.pow(stat + eps_value, -q)
    raw = raw / raw.mean(
        dim=channel_dim, keepdim=True
    ).clamp_min(eps_value)
    anisotropy = torch.log(stat + eps_value).std(
        dim=channel_dim,
        keepdim=True,
        unbiased=False,
    )
    return raw, anisotropy
def _aror_context_rho(
    base_rho: float,
    *,
    block_id: Optional[int],
    num_blocks: Optional[int],
    tag: Optional[str],
) -> float:
    mode = os.environ.get("RIEMANN_APPLY_MODE", "all").strip().lower()
    tag_norm = (tag or "").strip().lower()
    total = int(num_blocks or os.environ.get("RIEMANN_NUM_BLOCKS", "6"))
    total = max(1, total)
    index = int(block_id or 0) % total

    if mode == "all":
        return base_rho
    if mode == "attn_only":
        return base_rho if tag_norm == "attn" else 0.0
    if mode == "mlp_only":
        return base_rho if tag_norm == "mlp" else 0.0
    # AROR_DEPTH_PIECEWISE_V5
    if mode in ("depth_increase", "depth_decrease"):
        start = _aror_env_float("RIEMANN_DEPTH_RHO_START", 0.1)
        end = _aror_env_float("RIEMANN_DEPTH_RHO_END", 0.7)
        if not 0.0 <= start <= 1.0 or not 0.0 <= end <= 1.0:
            raise ValueError("Depth rho endpoints must lie in [0,1]")
        fraction = 0.0 if total == 1 else index / float(total - 1)
        if mode == "depth_decrease":
            fraction = 1.0 - fraction
        return start + (end - start) * fraction
    if mode == "depth_piecewise":
        high = _aror_env_float("RIEMANN_DEPTH_RHO_HIGH", 0.6)
        low = _aror_env_float("RIEMANN_DEPTH_RHO_LOW", 0.2)
        split = _aror_env_float("RIEMANN_DEPTH_SPLIT", 0.5)
        if not 0.0 <= high <= 1.0 or not 0.0 <= low <= 1.0:
            raise ValueError("Piecewise rho values must lie in [0,1]")
        if not 0.0 < split < 1.0:
            raise ValueError("RIEMANN_DEPTH_SPLIT must lie in (0,1)")
        boundary = max(1, min(total - 1, int(round(total * split))))
        return high if index < boundary else low
    raise ValueError(
        "RIEMANN_APPLY_MODE must be all, attn_only, mlp_only, "
        "depth_increase, depth_decrease, or depth_piecewise; "
        f"got {mode!r}"
    )


def _riemann_metric_weights(
    x: torch.Tensor,
    *,
    dim: int,
    eps: torch.Tensor,
    groups: int,
    block_id: Optional[int] = None,
    num_blocks: Optional[int] = None,
    tag: Optional[str] = None,
    return_meta: bool = False,
):
    """Construct a state-dependent SPD diagonal/block metric."""
    _aror_validate_vit_tensor(x, dim)

    q = _aror_env_float("RIEMANN_Q", 0.5)
    base_rho = _aror_env_float("RIEMANN_RHO", 0.5)
    if q < 0.0:
        raise ValueError(f"RIEMANN_Q must be >= 0, got {q}")
    if not 0.0 <= base_rho <= 1.0:
        raise ValueError(f"RIEMANN_RHO must lie in [0,1], got {base_rho}")

    statistic = os.environ.get(
        "RIEMANN_STAT", "second_moment"
    ).strip().lower()
    layout = os.environ.get(
        "RIEMANN_LAYOUT", "contiguous"
    ).strip().lower()
    metric_mode = os.environ.get(
        "RIEMANN_METRIC_MODE", "single"
    ).strip().lower()
    eps_value = eps.to(device=x.device, dtype=torch.float32)

    if metric_mode == "single":
        scales = [groups]
    elif metric_mode == "multiscale":
        scales = _aror_env_int_list("RIEMANN_SCALES", "2,6")
    else:
        raise ValueError(
            "RIEMANN_METRIC_MODE must be 'single' or 'multiscale', "
            f"got {metric_mode!r}"
        )

    alpha = _aror_env_float_list("RIEMANN_SCALE_WEIGHTS", len(scales))
    raw_metrics: List[torch.Tensor] = []
    anisotropies: List[torch.Tensor] = []
    for scale in scales:
        raw_scale, anisotropy_scale = _aror_raw_metric_for_scale(
            x,
            groups=scale,
            statistic=statistic,
            layout=layout,
            q=q,
            eps_value=eps_value,
        )
        raw_metrics.append(raw_scale)
        anisotropies.append(anisotropy_scale)

    fusion = os.environ.get(
        "RIEMANN_FUSION", "arithmetic"
    ).strip().lower()
    if len(raw_metrics) == 1:
        fused = raw_metrics[0]
    elif fusion == "arithmetic":
        fused = sum(
            weight * metric
            for weight, metric in zip(alpha, raw_metrics)
        )
    elif fusion in ("logeuclidean", "log_euclidean"):
        log_fused = sum(
            weight * torch.log(metric.clamp_min(eps_value))
            for weight, metric in zip(alpha, raw_metrics)
        )
        fused = torch.exp(log_fused)
    else:
        raise ValueError(
            "RIEMANN_FUSION must be arithmetic or logeuclidean, "
            f"got {fusion!r}"
        )
    metric_channel_dim = _aror_metric_channel_dim(x)
    fused = fused / fused.mean(
        dim=metric_channel_dim, keepdim=True
    ).clamp_min(eps_value)

    context_rho = _aror_context_rho(
        base_rho,
        block_id=block_id,
        num_blocks=num_blocks,
        tag=tag,
    )
    rho_mode = os.environ.get(
        "RIEMANN_RHO_MODE", "fixed"
    ).strip().lower()
    anisotropy = sum(
        weight * value for weight, value in zip(alpha, anisotropies)
    )
    if rho_mode == "fixed":
        rho_eff = torch.full_like(anisotropy, context_rho)
    elif rho_mode == "anisotropy":
        tau = _aror_env_float("RIEMANN_ANISO_TAU", 0.05)
        rho_max = _aror_env_float("RIEMANN_RHO_MAX", 1.0)
        if tau <= 0.0:
            raise ValueError(f"RIEMANN_ANISO_TAU must be > 0, got {tau}")
        if not 0.0 <= rho_max <= 1.0:
            raise ValueError(
                f"RIEMANN_RHO_MAX must lie in [0,1], got {rho_max}"
            )
        gate = anisotropy / (anisotropy + tau)
        rho_eff = rho_max * gate
        if context_rho == 0.0:
            rho_eff = torch.zeros_like(rho_eff)
    else:
        raise ValueError(
            "RIEMANN_RHO_MODE must be fixed or anisotropy, "
            f"got {rho_mode!r}"
        )

    weights = (1.0 - rho_eff) + rho_eff * fused
    metric_min = _aror_env_float("RIEMANN_METRIC_MIN", 0.25)
    metric_max = _aror_env_float("RIEMANN_METRIC_MAX", 4.0)
    if not 0.0 < metric_min <= metric_max:
        raise ValueError(
            "RIEMANN_METRIC_MIN/MAX must satisfy 0 < min <= max; "
            f"got {metric_min}, {metric_max}"
        )
    weights = weights.clamp(metric_min, metric_max)

    if _aror_env_bool("RIEMANN_DETACH", True):
        weights = weights.detach()
        rho_eff = rho_eff.detach()
        anisotropy = anisotropy.detach()
    weights = weights.to(dtype=x.dtype)

    if return_meta:
        meta = {
            "riemann_effective_rho": rho_eff.float().mean(),
            "riemann_anisotropy": anisotropy.float().mean(),
            "riemann_scale_count": torch.tensor(
                float(len(scales)),
                device=x.device,
                dtype=torch.float32,
            ),
        }
        return weights, meta
    return weights


def _aror_euclidean_orthogonal(
    x: torch.Tensor,
    f_x: torch.Tensor,
    *,
    dim: int,
    eps: torch.Tensor,
) -> torch.Tensor:
    dot = (x * f_x).sum(dim, keepdim=True)
    norm2 = x.float().square().sum(dim, keepdim=True).clamp_min(eps)
    return f_x - (dot.float() / norm2).to(dtype=x.dtype) * x


def _aror_apply_update_mode(
    x: torch.Tensor,
    tangent: torch.Tensor,
    euclidean_tangent: torch.Tensor,
    metric: torch.Tensor,
    *,
    dim: int,
    eps: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    mode = os.environ.get(
        "RIEMANN_UPDATE_MODE", "ambient"
    ).strip().lower()
    extras: Dict[str, torch.Tensor] = {}
    if mode == "ambient":
        return tangent, extras

    tangent_norm = torch.sqrt(
        tangent.float().square().sum(dim, keepdim=True).clamp_min(eps)
    )
    euclidean_norm = torch.sqrt(
        euclidean_tangent.float().square().sum(
            dim, keepdim=True
        ).clamp_min(eps)
    )
    if mode == "norm_match":
        ratio = euclidean_norm / tangent_norm
        delta = tangent * ratio.to(dtype=tangent.dtype)
        extras["riemann_norm_match_ratio"] = ratio.detach().mean()
        return delta, extras

    gx_norm2 = (
        metric.float() * x.float().square()
    ).sum(dim, keepdim=True).clamp_min(eps)
    if mode == "retraction":
        raw_next = x + tangent
        gy_norm2 = (
            metric.float() * raw_next.float().square()
        ).sum(dim, keepdim=True).clamp_min(eps)
        factor = torch.sqrt(gx_norm2 / gy_norm2)
        next_x = raw_next * factor.to(dtype=x.dtype)
        extras["riemann_retraction_factor"] = factor.detach().mean()
        return next_x - x, extras

    if mode == "geodesic":
        tau = _aror_env_float("RIEMANN_TAU", 0.5)
        max_angle = _aror_env_float("RIEMANN_MAX_ANGLE", 1.4)
        radius = torch.sqrt(gx_norm2)
        tangent_g_norm = torch.sqrt(
            (metric.float() * tangent.float().square())
            .sum(dim, keepdim=True)
            .clamp_min(eps)
        )
        angle = (
            tau * tangent_g_norm / radius.clamp_min(eps)
        ).clamp_max(max_angle)
        unit_tangent = tangent / tangent_g_norm.to(dtype=tangent.dtype)
        next_x = (
            torch.cos(angle).to(dtype=x.dtype) * x
            + radius.to(dtype=x.dtype)
            * torch.sin(angle).to(dtype=x.dtype)
            * unit_tangent
        )
        extras["riemann_geodesic_angle"] = angle.detach().mean()
        return next_x - x, extras

    raise ValueError(
        "RIEMANN_UPDATE_MODE must be ambient, norm_match, retraction, "
        f"or geodesic; got {mode!r}"
    )


def _orthogonal_riemann_metric(
    x: torch.Tensor,
    f_x: torch.Tensor,
    dim: int,
    eps: torch.Tensor,
    *,
    groups: int,
    block_id: Optional[int] = None,
    num_blocks: Optional[int] = None,
    tag: Optional[str] = None,
) -> Tuple[torch.Tensor, RawConnStat]:
    metric, metric_meta = _riemann_metric_weights(
        x,
        dim=dim,
        eps=eps,
        groups=groups,
        block_id=block_id,
        num_blocks=num_blocks,
        tag=tag,
        return_meta=True,
    )

    metric_dot = (metric * x * f_x).sum(dim, keepdim=True)
    metric_x_norm2 = (
        metric.float() * x.float().square()
    ).sum(dim, keepdim=True).clamp_min(eps)
    scale = (metric_dot.float() / metric_x_norm2).to(dtype=x.dtype)
    f_par = scale * x
    tangent = f_x - f_par
    euclidean_tangent = _aror_euclidean_orthogonal(
        x, f_x, dim=dim, eps=eps
    )
    delta, update_extras = _aror_apply_update_mode(
        x,
        tangent,
        euclidean_tangent,
        metric,
        dim=dim,
        eps=eps,
    )

    euclidean_dot = (x * delta).sum(dim, keepdim=True)
    euclidean_x_norm2 = x.float().square().sum(
        dim, keepdim=True
    ).clamp_min(eps)
    results = RawConnStat(
        dim=dim,
        eps=eps,
        x=x,
        f_x=delta,
        stream=None,
        dot=euclidean_dot,
        x_norm2=euclidean_x_norm2,
        f_par=f_par,
        f_ortho=delta,
    )

    metric_fp32 = metric.detach().float()
    metric_residual_dot = (metric * x * tangent).sum(
        dim, keepdim=True
    )
    results.extras["riemann_metric_mean"] = metric_fp32.mean()
    results.extras["riemann_metric_std"] = metric_fp32.std(
        unbiased=False
    )
    results.extras["riemann_metric_min"] = metric_fp32.min()
    results.extras["riemann_metric_max"] = metric_fp32.max()
    results.extras["riemann_orthogonality_abs"] = (
        metric_residual_dot.detach().float().abs().mean()
    )
    results.extras["riemann_projection_change_ratio"] = (
        (tangent.detach().float() - euclidean_tangent.detach().float())
        .square()
        .sum(dim, keepdim=True)
        .sqrt()
        / euclidean_tangent.detach().float()
        .square()
        .sum(dim, keepdim=True)
        .sqrt()
        .clamp_min(eps)
    ).mean()
    results.extras.update(metric_meta)
    results.extras.update(update_extras)
    return delta, results


def _orthogonal_riemann_diag(
    x: torch.Tensor,
    f_x: torch.Tensor,
    dim: int,
    eps: torch.Tensor,
    *,
    block_id: Optional[int] = None,
    num_blocks: Optional[int] = None,
    tag: Optional[str] = None,
) -> Tuple[torch.Tensor, RawConnStat]:
    positive_dim = dim if dim >= 0 else x.ndim + dim
    return _orthogonal_riemann_metric(
        x,
        f_x,
        dim,
        eps,
        groups=int(x.shape[positive_dim]),
        block_id=block_id,
        num_blocks=num_blocks,
        tag=tag,
    )
def _orthogonal_riemann_group(
    x: torch.Tensor,
    f_x: torch.Tensor,
    dim: int,
    eps: torch.Tensor,
    *,
    block_id: Optional[int] = None,
    num_blocks: Optional[int] = None,
    tag: Optional[str] = None,
) -> Tuple[torch.Tensor, RawConnStat]:
    groups = int(os.environ.get("RIEMANN_GROUPS", "6"))
    return _orthogonal_riemann_metric(
        x,
        f_x,
        dim,
        eps,
        groups=groups,
        block_id=block_id,
        num_blocks=num_blocks,
        tag=tag,
    )


# AROR_RADIAL_DECAY_V4

def _aror_identity_decay_alpha(
    *,
    block_id: Optional[int],
    num_blocks: Optional[int],
    tag: Optional[str],
) -> float:
    # Unified depth-normalized schedule over actual residual additions.
    #
    # The same schedule is used for every architecture:
    #   alpha_j = 1 - (1-alpha_min) * j/(J-1),
    # where j indexes residual additions and J is their total count.
    #
    # ViT: two additions per block (Attention, then MLP).
    # CNN: one addition per residual block.
    if not _aror_env_bool("IDENTITY_DECAY_ENABLE", False):
        return 1.0

    alpha_min = _aror_env_float("IDENTITY_DECAY_ALPHA_MIN", 0.8)
    if not 0.0 < alpha_min <= 1.0:
        raise ValueError(
            "IDENTITY_DECAY_ALPHA_MIN must lie in (0,1], "
            f"got {alpha_min}"
        )

    total_blocks = int(
        num_blocks or os.environ.get("RIEMANN_NUM_BLOCKS", "6")
    )
    total_blocks = max(1, total_blocks)
    block_index = int(block_id or 0) % total_blocks
    tag_norm = (tag or "").strip().lower()

    index_mode = os.environ.get(
        "IDENTITY_DECAY_INDEX_MODE",
        "residual",
    ).strip().lower()

    if index_mode == "residual":
        inferred = 2 if tag_norm in ("attn", "mlp") else 1
        connections_per_block = int(
            os.environ.get(
                "IDENTITY_DECAY_CONNECTIONS_PER_BLOCK",
                str(inferred),
            )
        )
        if connections_per_block <= 0:
            raise ValueError(
                "IDENTITY_DECAY_CONNECTIONS_PER_BLOCK must be positive"
            )

        if connections_per_block == 1:
            offset = 0
        elif tag_norm == "mlp":
            offset = 1
        elif tag_norm == "attn":
            offset = 0
        else:
            offset = int(
                os.environ.get("IDENTITY_DECAY_SUBLAYER_INDEX", "0")
            )

        if not 0 <= offset < connections_per_block:
            raise ValueError(
                "Residual sublayer offset is outside the configured "
                f"connections_per_block={connections_per_block}"
            )

        total_steps = max(
            1,
            total_blocks * connections_per_block,
        )
        step = min(
            total_steps - 1,
            block_index * connections_per_block + offset,
        )

    elif index_mode == "connection":
        # Backward-compatible Transformer convention.
        offset = 1 if tag_norm == "mlp" else 0
        total_steps = max(1, 2 * total_blocks)
        step = min(total_steps - 1, 2 * block_index + offset)

    elif index_mode == "block":
        # Backward-compatible CNN convention.
        total_steps = total_blocks
        step = block_index

    else:
        raise ValueError(
            "IDENTITY_DECAY_INDEX_MODE must be residual, connection, "
            f"or block; got {index_mode!r}"
        )

    fraction = (
        0.0
        if total_steps == 1
        else step / float(total_steps - 1)
    )
    schedule = os.environ.get(
        "IDENTITY_DECAY_SCHEDULE",
        "linear",
    ).strip().lower()

    if schedule == "linear":
        progress = fraction
    elif schedule == "cosine":
        progress = 0.5 - 0.5 * math.cos(math.pi * fraction)
    elif schedule == "constant":
        progress = 1.0
    else:
        raise ValueError(
            "IDENTITY_DECAY_SCHEDULE must be linear, cosine, or "
            f"constant; got {schedule!r}"
        )

    alpha = 1.0 - (1.0 - alpha_min) * progress
    return float(alpha)
def _aror_identity_decay_stream(
    x: torch.Tensor,
    delta: torch.Tensor,
    *,
    block_id: Optional[int],
    num_blocks: Optional[int],
    tag: Optional[str],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    alpha = _aror_identity_decay_alpha(
        block_id=block_id,
        num_blocks=num_blocks,
        tag=tag,
    )
    alpha_tensor = torch.tensor(
        alpha,
        device=x.device,
        dtype=x.dtype,
    )
    stream = alpha_tensor * x + delta

    radial_delta = (alpha_tensor - 1.0) * x
    radial_reduce_dims = tuple(range(1, x.ndim))
    extras = {
        "identity_decay_alpha": torch.tensor(
            alpha,
            device=x.device,
            dtype=torch.float32,
        ),
        "identity_decay_enabled": torch.tensor(
            float(alpha < 1.0),
            device=x.device,
            dtype=torch.float32,
        ),
        "identity_decay_radial_norm2": (
            radial_delta.detach()
            .float()
            .square()
            .sum(dim=radial_reduce_dims)
            .mean()
        ),
    }
    return stream, extras
# AROR_UNIFIED_CNN_VIT_V10

def _negative(x: torch.Tensor, f_x: torch.Tensor, dim: int, eps: torch.Tensor) -> Tuple[torch.Tensor, RawConnStat]:
    """
    negative residual connection
    x   : residual stream
    f_x : attention/MLP/conv(if channel-wise) output
    """
    # eps = eps.to(x.device)
    stream = x - f_x
    dot = (x * f_x).sum(dim, keepdim=True)
    x_norm2 = (x * x).sum(dim, keepdim=True).float()
    x_norm2 = x_norm2.clamp_min(eps)  # numerical stability

    f_par = (dot / x_norm2).to(dtype=x.dtype) * x  # [B,1]
    f_ortho = f_x - f_par

    results = RawConnStat(
        dim=dim,
        eps=eps,
        x=x,
        f_x=f_x,
        stream=stream,
        dot=dot,
        x_norm2=x_norm2,
        f_par=f_par,
        f_ortho=f_ortho,
    )
    return stream, results

def _rezero(x: torch.Tensor, f_x: torch.Tensor, dim: int, eps: torch.Tensor, alpha: torch.Tensor) -> Tuple[torch.Tensor, RawConnStat]:
    """
    ReZero residual connection
    x   : residual stream
    f_x : attention/MLP/conv(if channel-wise) output
    alpha : learnable scalar parameter
    """
    stream = x + alpha * f_x
    dot = (x * f_x).sum(dim, keepdim=True)
    x_norm2 = (x * x).sum(dim, keepdim=True).float()
    x_norm2 = x_norm2.clamp_min(eps)  # numerical stability

    f_par = (dot / x_norm2).to(dtype=x.dtype) * x  # [B,1]
    f_ortho = f_x - f_par

    results = RawConnStat(
        dim=dim,
        eps=eps,
        x=x,
        f_x=f_x,
        stream=stream,
        dot=dot,
        x_norm2=x_norm2,
        f_par=f_par,
        f_ortho=f_ortho,
        pattern="rezero",
    )
    results.extras["alpha"] = alpha.detach()
    return stream, results

def _rezero_constrained(x: torch.Tensor, f_x: torch.Tensor, dim: int, eps: torch.Tensor, theta: torch.Tensor) -> Tuple[torch.Tensor, RawConnStat]:
    """
    ReZero residual connection with constrained alpha
    x   : residual stream
    f_x : attention/MLP/conv(if channel-wise) output
    theta : unconstrained learnable parameter
    """
    
    # sin^2 + cos^2 = 1
    alpha = torch.cos(theta)
    beta = torch.sin(theta)
    
    dot = (x * f_x).sum(dim, keepdim=True)
    x_norm2 = (x * x).sum(dim, keepdim=True).float()
    x_norm2 = x_norm2.clamp_min(eps)  # numerical stability

    f_par = (dot / x_norm2).to(dtype=x.dtype) * x  # [B,1]
    f_ortho = f_x - f_par

    f_par = (alpha * f_par).to(dtype=x.dtype)  # scale parallel component
    f_ortho = (beta * f_ortho).to(dtype=x.dtype)  # scale orthogonal component

    stream = x + f_par + f_ortho
    results = RawConnStat(
        dim=dim,
        eps=eps,
        x=x,
        f_x=f_x,
        stream=stream,
        dot=dot,
        x_norm2=x_norm2,
        f_par=f_par,
        f_ortho=f_ortho,
        pattern="rezero_constrained",
    )
    results.extras["theta"] = theta.detach()
    results.extras["alpha"] = alpha.detach()
    results.extras["beta"] = beta.detach()
    return stream, results


def connect(
    x: torch.Tensor,
    f_x: torch.Tensor,
    *,
    method: str = "linear",
    orthogonal_method: str = "feature",
    dim: int = -1,
    eps: float | torch.Tensor = 1e-6,
    perturbation: Optional[float] = None,
    pattern: Optional[str] = None,
    sde_alpha: Optional[torch.Tensor] = None,
    sde_beta: Optional[torch.Tensor] = None,
    sde_sigma2: float | torch.Tensor = 1.0,
    sde_noise: bool = True,
    alpha: Optional[torch.Tensor] = None,
    theta: Optional[torch.Tensor] = None,
    rescale_alpha: Optional[torch.Tensor] = None,
    rescale_proj: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    rescale_mode: Optional[str] = None,
    aror_block_id: Optional[int] = None,
    aror_num_blocks: Optional[int] = None,
    aror_tag: Optional[str] = None,
) -> Tuple[torch.Tensor, RawConnStat]:
    if perturbation is not None:
        f_x = f_x + torch.randn_like(f_x) * perturbation

    method, pattern = _normalize_method_and_pattern(method, pattern)
    method = _METHOD_ALIASES.get(method, method)

    if isinstance(eps, float):
        eps_tensor = torch.tensor([eps], device=x.device, dtype=torch.float32)
    else:
        eps_tensor = eps.to(device=x.device, dtype=torch.float32)

    if method == "linear":

        # TRI_COMPONENT_FIXED_V1
        if pattern == "tri_component":
            if orthogonal_method == "global":
                _, results = _orthogonal_global(
                    x, f_x, dim, eps_tensor
                )
            elif orthogonal_method == "feature":
                _, results = _orthogonal_channel(
                    x, f_x, dim, eps_tensor
                )
            else:
                raise ValueError(
                    "tri_component supports orthogonal_method "
                    "'feature' or 'global', got "
                    f"{orthogonal_method!r}"
                )

            if (
                results.dot is None
                or results.x_norm2 is None
                or results.f_ortho is None
            ):
                raise RuntimeError(
                    "tri_component decomposition is incomplete"
                )

            try:
                lambda_ortho = float(
                    os.environ.get("TRI_ORTHO_SCALE", "1.0")
                )
                lambda_pos = float(
                    os.environ.get("TRI_POS_SCALE", "0.0")
                )
                lambda_neg = float(
                    os.environ.get("TRI_NEG_SCALE", "0.0")
                )
            except ValueError as error:
                raise ValueError(
                    "TRI_ORTHO_SCALE, TRI_POS_SCALE, and "
                    "TRI_NEG_SCALE must be valid floats"
                ) from error

            for name, value in (
                ("TRI_ORTHO_SCALE", lambda_ortho),
                ("TRI_POS_SCALE", lambda_pos),
                ("TRI_NEG_SCALE", lambda_neg),
            ):
                if not torch.isfinite(
                    torch.tensor(value, dtype=torch.float32)
                ):
                    raise ValueError(
                        f"{name} must be finite, got {value}"
                    )

            scale = (
                results.dot / results.x_norm2
            ).to(dtype=x.dtype)

            positive_parallel = torch.clamp(
                scale, min=0.0
            ) * x
            negative_parallel = torch.clamp(
                scale, max=0.0
            ) * x

            stream = (
                x
                + lambda_ortho * results.f_ortho
                + lambda_pos * positive_parallel
                + lambda_neg * negative_parallel
            )

            results.stream = stream
            results.pattern = pattern

            scale_detached = scale.detach().float()
            pos_mask = scale_detached > 0
            neg_mask = scale_detached < 0

            results.extras["tri_lambda_ortho"] = torch.tensor(
                lambda_ortho,
                device=x.device,
                dtype=torch.float32,
            )
            results.extras["tri_lambda_pos"] = torch.tensor(
                lambda_pos,
                device=x.device,
                dtype=torch.float32,
            )
            results.extras["tri_lambda_neg"] = torch.tensor(
                lambda_neg,
                device=x.device,
                dtype=torch.float32,
            )
            results.extras["tri_positive_fraction"] = (
                pos_mask.float().mean()
            )
            results.extras["tri_negative_fraction"] = (
                neg_mask.float().mean()
            )

            return stream, results

        # HOUSEHOLDER_RESIDUAL_PATCH_V1
        if pattern in (
            "householder",
            "householder_attenuation",
            "householder_identity",
        ):
            if alpha is None:
                raise ValueError(f"pattern '{pattern}' requires alpha")

            if orthogonal_method == "global":
                _, results = _orthogonal_global(
                    x, f_x, dim, eps_tensor
                )
            elif orthogonal_method == "feature":
                _, results = _orthogonal_channel(
                    x, f_x, dim, eps_tensor
                )
            else:
                raise ValueError(
                    "Householder patterns support orthogonal_method "
                    "'feature' or 'global', got "
                    f"{orthogonal_method!r}"
                )

            f_par = results.f_par
            f_ortho = results.f_ortho
            if f_par is None or f_ortho is None:
                raise RuntimeError(
                    "Householder decomposition did not produce components"
                )

            alpha_cast = alpha.to(device=x.device, dtype=x.dtype)

            if pattern == "householder":
                # H_x(f) = f - 2 Proj_x(f) = f_ortho - f_par
                reflected = f_ortho - f_par

                # Adaptive Householder residual mixing:
                # y = x + (1-alpha)f + alpha H_x(f)
                #   = x + f - 2 alpha f_parallel
                stream = (
                    x
                    + (1.0 - alpha_cast) * f_x
                    + alpha_cast * reflected
                )
            elif pattern == "householder_attenuation":
                # Ablation: only attenuate the shortcut.
                stream = (1.0 - alpha_cast) * x + f_x
            else:
                # Ablation: preserve x and only reflect the aligned residual.
                stream = x + f_x - 2.0 * alpha_cast * f_par

            results.stream = stream
            results.pattern = pattern
            alpha_detached = alpha.detach().float()
            results.extras["householder_alpha_mean"] = (
                alpha_detached.mean()
            )
            results.extras["householder_alpha_std"] = (
                alpha_detached.std(unbiased=False)
            )
            results.extras["householder_alpha_min"] = (
                alpha_detached.min()
            )
            results.extras["householder_alpha_max"] = (
                alpha_detached.max()
            )
            return stream, results

        if orthogonal_method == "negative":
            if pattern not in ("default", "none"):
                raise ValueError("negative residual connection does not support auxiliary patterns")
            stream, results = _negative(x, f_x, dim, eps_tensor)
            results.pattern = "negative"
            return stream, results

        if pattern == "rezero":
            if alpha is None:
                raise ValueError("pattern 'rezero' requires an alpha parameter")
            stream, results = _rezero(x, f_x, dim, eps_tensor, alpha)
            return stream, results

        if pattern == "rezero_constrained":
            if theta is None:
                raise ValueError("pattern 'rezero_constrained' requires a theta parameter")
            stream, results = _rezero_constrained(x, f_x, dim, eps_tensor, theta)
            return stream, results

        dot = (x * f_x).sum(dim, keepdim=True)
        x_norm2 = (x * x).sum(dim, keepdim=True).float().clamp_min(eps_tensor)
        scale = (dot / x_norm2).to(dtype=x.dtype)
        f_par = scale * x
        f_ortho = f_x - f_par
        stream, identity_decay_linear_meta = _aror_identity_decay_stream(
            x,
            f_x,
            block_id=aror_block_id,
            num_blocks=aror_num_blocks,
            tag=aror_tag,
        )
        results = RawConnStat(
            dim=dim,
            eps=eps_tensor,
            x=x,
            f_x=f_x,
            stream=stream,
            dot=dot,
            x_norm2=x_norm2,
            f_par=f_par,
            f_ortho=f_ortho,
        )
        results.extras.update(identity_decay_linear_meta)
    elif method == "sde":
        if pattern not in ("default", "none"):
            raise ValueError("sde connect method currently supports pattern 'default'/'none' only")
        if sde_alpha is None:
            raise ValueError("sde connect method requires sde_alpha tensor")
        if sde_beta is None:
            raise ValueError("sde connect method requires sde_beta tensor")

        if orthogonal_method == "global":
            results_with_stat = _orthogonal_global(x, f_x, dim, eps_tensor)
        elif orthogonal_method == "feature":
            results_with_stat = _orthogonal_channel(x, f_x, dim, eps_tensor)
        else:
            raise ValueError(f"unknown orthogonal method: {orthogonal_method}")

        f_ortho, results = results_with_stat

        # Radial SDE (Chi / isotropic Gaussian radius target)
        # d = feature dimension of each residual vector
        d = int(x.size(dim))
        sigma2 = sde_sigma2
        if isinstance(sigma2, float):
            if sigma2 <= 0:
                raise ValueError("sde_sigma2 must be > 0")
            sigma2_t = torch.tensor([sigma2], device=x.device, dtype=torch.float32)
        else:
            sigma2_t = sigma2.to(device=x.device, dtype=torch.float32).clamp_min(1e-12)

        # r in fp32 for stability (shape keeps dim)
        if results.x_norm2 is None:
            x_norm2 = (x * x).sum(dim, keepdim=True).float().clamp_min(eps_tensor)
            results.x_norm2 = x_norm2
        else:
            x_norm2 = results.x_norm2.float().clamp_min(eps_tensor)

        r = torch.sqrt(x_norm2)
        inv_r = 1.0 / r
        alpha_fp32 = sde_alpha.to(device=x.device, dtype=torch.float32)
        beta_fp32 = sde_beta.to(device=x.device, dtype=torch.float32)

        drift = alpha_fp32 * (((d - 1.0) * inv_r) - (r / sigma2_t))
        entropy_term = (d - 1.0) * inv_r
        restoring_term = -(r / sigma2_t)

        if sde_noise and torch.any(beta_fp32 > 0):
            xi = torch.randn_like(r)
            noise = beta_fp32 * xi
            apply_noise_val = torch.tensor([1.0], device=x.device)
        else:
            # Keep beta in the graph even when noise is disabled (e.g. drift-only runs),
            # otherwise DDP can complain about unused parameters for trainable beta scales.
            noise = torch.zeros_like(drift) + (beta_fp32 * 0.0)
            apply_noise_val = torch.tensor([0.0], device=x.device)

        delta_r = drift + noise
        u = x / r.to(dtype=x.dtype)
        delta_x_rad = delta_r.to(dtype=x.dtype) * u

        stream = x + f_ortho + delta_x_rad
        results.stream = stream
        results.pattern = pattern
        results.extras["sde_alpha"] = alpha_fp32.detach()
        results.extras["sde_beta"] = beta_fp32.detach()
        results.extras["sde_sigma2"] = sigma2_t.detach()
        results.extras["sde_apply_noise"] = apply_noise_val
        results.extras["sde_r_mean"] = r.detach().mean()
        results.extras["sde_r_std"] = r.detach().std(unbiased=False)
        results.extras["sde_entropy_mean"] = entropy_term.detach().mean()
        results.extras["sde_restoring_mean"] = restoring_term.detach().mean()
        results.extras["sde_drift_mean"] = drift.detach().mean()
        results.extras["sde_noise_mean"] = noise.detach().mean()
        results.extras["sde_delta_r_rms"] = torch.sqrt((delta_r * delta_r).detach().mean().clamp_min(0.0))
        delta_x_rad_norm2 = (delta_x_rad.detach() * delta_x_rad.detach()).sum(dim, keepdim=True).mean()
        results.extras["sde_delta_x_rad_norm2"] = delta_x_rad_norm2
        results.extras["sde_rho_rad"] = (delta_x_rad_norm2 / x_norm2.detach().mean().clamp_min(eps_tensor)).detach()
        return stream, results
    elif method == "orthogonal":
        if orthogonal_method == "global":
            results_with_stat = _orthogonal_global(x, f_x, dim, eps_tensor)
        elif orthogonal_method == "feature":
            results_with_stat = _orthogonal_channel(x, f_x, dim, eps_tensor)
        elif orthogonal_method == "riemann_diag":
            results_with_stat = _orthogonal_riemann_diag(
                x,
                f_x,
                dim,
                eps_tensor,
                block_id=aror_block_id,
                num_blocks=aror_num_blocks,
                tag=aror_tag,
            )
        elif orthogonal_method == "riemann_group":
            results_with_stat = _orthogonal_riemann_group(
                x,
                f_x,
                dim,
                eps_tensor,
                block_id=aror_block_id,
                num_blocks=aror_num_blocks,
                tag=aror_tag,
            )
        else:
            raise ValueError(f"unknown orthogonal method: {orthogonal_method}")
        f_ortho, results = results_with_stat
        if pattern in ("default", "none"):
            stream, identity_decay_orthogonal_meta = (
                _aror_identity_decay_stream(
                    x,
                    f_ortho,
                    block_id=aror_block_id,
                    num_blocks=aror_num_blocks,
                    tag=aror_tag,
                )
            )
            results.stream = stream
            results.extras.update(identity_decay_orthogonal_meta)
            results.pattern = pattern
            return stream, results
    else:
        raise ValueError(f"unknown connect method: {method}")

    if pattern in ("default", "none"):
        results.pattern = pattern
        return stream, results

    if pattern == "rezero":
        if alpha is None:
            raise ValueError("pattern 'rezero' requires an alpha parameter")
        if method == "linear":
            stream, results = _rezero(x, f_x, dim, eps_tensor, alpha)
            results.pattern = pattern
            return stream, results

        if method == "orthogonal":
            results = _ensure_components(results)
            raw_f_ortho = results.f_ortho
            if raw_f_ortho is None:
                raise RuntimeError("orthogonal rezero expects f_ortho to be available")
            scaled_f_ortho = (alpha.to(dtype=raw_f_ortho.dtype) * raw_f_ortho)
            results.extras["alpha"] = alpha.detach()
            raw_norm = (raw_f_ortho * raw_f_ortho).sum(dim, keepdim=True).mean().detach()
            results.extras["f_ortho_raw_norm2"] = raw_norm
            results.f_ortho = scaled_f_ortho
            results.f_x = scaled_f_ortho
            results.stream = x + scaled_f_ortho
            results.dot = (results.x * results.f_x).sum(dim, keepdim=True)
            results.pattern = pattern
            return results.stream, results

        raise ValueError(f"pattern 'rezero' unsupported for method='{method}'")

    if pattern == "rezero_constrained":
        if theta is None:
            raise ValueError("pattern 'rezero_constrained' requires a theta parameter")

        alpha_val = torch.cos(theta)
        beta_val = torch.sin(theta)

        if method == "linear":
            stream, results = _rezero_constrained(x, f_x, dim, eps_tensor, theta)
            results.pattern = pattern
            return stream, results

        if method == "orthogonal":
            results = _ensure_components(results)
            raw_f_par = results.f_par
            raw_f_ortho = results.f_ortho
            if raw_f_ortho is None:
                raise RuntimeError("orthogonal rezero_constrained expects f_ortho to be available")

            alpha_cast = alpha_val.to(dtype=x.dtype)
            beta_cast = beta_val.to(dtype=x.dtype)
            scaled_f_par = alpha_cast * raw_f_par if raw_f_par is not None else None
            scaled_f_ortho = beta_cast * raw_f_ortho

            results.extras["theta"] = theta.detach()
            results.extras["alpha"] = alpha_val.detach()
            results.extras["beta"] = beta_val.detach()
            if raw_f_par is not None:
                raw_par_norm = (raw_f_par * raw_f_par).sum(dim, keepdim=True).mean().detach()
                results.extras["f_par_raw_norm2"] = raw_par_norm
                results.f_par = scaled_f_par
            raw_ortho_norm = (raw_f_ortho * raw_f_ortho).sum(dim, keepdim=True).mean().detach()
            results.extras["f_ortho_raw_norm2"] = raw_ortho_norm
            results.f_ortho = scaled_f_ortho
            results.f_x = scaled_f_ortho if scaled_f_par is None else (scaled_f_par + scaled_f_ortho)
            results.stream = x + results.f_x
            results.dot = (results.x * results.f_x).sum(dim, keepdim=True)
            results.pattern = pattern
            return results.stream, results

        raise ValueError(f"pattern 'rezero_constrained' unsupported for method='{method}'")

    if pattern == "rescale_stream":
        results = _ensure_components(results)
        rescale_mode = (rescale_mode or "scalar").lower()

        if rescale_mode == "conv1x1":
            if rescale_proj is None:
                raise ValueError("rescale_mode 'conv1x1' requires rescale_proj callable")
            scaled_x = rescale_proj(x)
            if isinstance(rescale_proj, nn.Module) and hasattr(rescale_proj, "weight"):
                results.extras["rescale_conv_weight_norm"] = rescale_proj.weight.detach().norm().unsqueeze(0)
            results.extras["rescale_mode"] = torch.tensor([1.0], device=x.device)
        else:
            if rescale_alpha is None:
                raise ValueError("pattern 'rescale_stream' with scalar mode requires rescale_alpha")
            scaled_x = (1 + rescale_alpha.to(dtype=x.dtype)) * x
            results.extras["rescale_alpha"] = rescale_alpha.detach()
            results.extras["rescale_mode"] = torch.tensor([0.0], device=x.device)

        delta_parallel = scaled_x - x

        raw_f_par = results.f_par
        if raw_f_par is not None:
            raw_par_norm = (raw_f_par * raw_f_par).sum(dim, keepdim=True).mean().detach()
            results.extras["f_par_raw_norm2"] = raw_par_norm

        f_ortho = results.f_ortho
        if f_ortho is None:
            f_ortho = torch.zeros_like(delta_parallel)
            results.f_ortho = f_ortho

        results.f_par = delta_parallel
        results.f_x = delta_parallel + f_ortho
        results.stream = scaled_x + f_ortho
        results.dot = (results.x * results.f_x).sum(dim, keepdim=True)

        scaled_norm2 = (scaled_x * scaled_x).sum(dim, keepdim=True).float().clamp_min(eps_tensor)
        results.extras["scaled_x_norm2"] = scaled_norm2.detach().mean()
        if results.x_norm2 is None:
            results.x_norm2 = (results.x * results.x).sum(dim, keepdim=True).float().clamp_min(eps_tensor)
        ratio = (scaled_norm2 / results.x_norm2).mean().detach()
        results.extras["stream_scale_ratio"] = ratio
        results.pattern = pattern
        return results.stream, results

    raise ValueError(f"unknown connection pattern: {pattern}")

def _stats(results: RawConnStat) -> Dict[str, torch.Tensor]:
    dim = results.dim
    eps = results.eps
    
    # Calculate x_norm2 if not available
    if results.x_norm2 is None:
        x_norm2 = (results.x * results.x).sum(dim, keepdim=True).clamp_min(eps)
    else:
        x_norm2 = results.x_norm2
    
    # Calculate dot if not available
    if results.dot is None:
        dot = (results.x * results.f_x).sum(dim, keepdim=True)
    else:
        dot = results.dot
    
    # Calculate f_par and f_par_norm2
    if results.f_par is None:
        scale = (dot / x_norm2).to(dtype=results.x.dtype)
        f_par = scale * results.x
        f_par_norm2 = (f_par * f_par).sum(dim, keepdim=True).clamp_min(eps)
    else:
        f_par_norm2 = (results.f_par * results.f_par).sum(dim, keepdim=True).clamp_min(eps)
    
    # Calculate f_ortho and f_ortho_norm2
    if results.f_ortho is None:
        if results.f_par is None:
            scale = (dot / x_norm2).to(dtype=results.x.dtype)
            f_par = scale * results.x
        else:
            f_par = results.f_par
        f_ortho = results.f_x - f_par
        f_ortho_norm2 = (f_ortho * f_ortho).sum(dim, keepdim=True).clamp_min(eps)
    else:
        f_ortho_norm2 = (results.f_ortho * results.f_ortho).sum(dim, keepdim=True).clamp_min(eps)
    
    # Calculate f_x_norm2 for normalization
    f_x_norm2 = (results.f_x * results.f_x).sum(dim, keepdim=True).clamp_min(eps)
    
    # Calculate cosine similarity
    denom = torch.sqrt(x_norm2 * f_x_norm2)
    cos = dot / denom

    return {
        "x_norm2": x_norm2.mean().detach(),
        "f_par_norm2": f_par_norm2.mean().detach(),
        "f_ortho_norm2": f_ortho_norm2.mean().detach(),
        "rho_par": (f_par_norm2 / x_norm2).mean().detach(),
        "rho_ortho": (f_ortho_norm2 / x_norm2).mean().detach(),
        "cos_x_out": cos.mean().detach(),
    }

def set_connect(
    module: torch.nn.Module,
    pattern: Optional[Sequence[int]] = None,
    prob: Optional[float] = None,
    default: str = "linear",
    logger: Optional[logging.Logger] = None,
):
    """
    Walk `module`, locate all sub‐modules that support an orthogonal/linear connect_method
    (either via `.connect_method` or a `._res_kwargs['method']` or `.residual_kwargs['method']`),
    and set each one’s method.

    Args:
        module:   root module to search (e.g. your ViT or ResNet).
        pattern:  if given, a list of block indices that should be 'orthogonal'; all others become 'linear'.
        prob:     if given (and pattern is None), for each block choose 'orthogonal' with this probability.
        default:  fallback method when neither pattern nor prob is set.
        logger:   optional logger to record which block gets which method.
    """
    # gather all sub‐modules that support a connect‐method
    blocks = []
    for m in module.modules():
        if hasattr(m, "connect_method") or hasattr(m, "_res_kwargs") or hasattr(m, "residual_kwargs"):
            blocks.append(m)

    for idx, blk in enumerate(blocks):
        # decide method for this block
        if pattern is not None:
            method = "orthogonal" if idx in pattern else "linear"
        elif prob is not None:
            method = "orthogonal" if random.random() < prob else "linear"
        else:
            method = default

        # apply it
        if hasattr(blk, "connect_method"):
            blk.connect_method = method
        elif hasattr(blk, "_res_kwargs"):
            blk._res_kwargs["method"] = method
        else:  # hasattr(blk, 'residual_kwargs')
            blk.residual_kwargs["method"] = method

        if logger is not None:
            logger.info(f"Block {idx}: connect_method={method}")

class ConnLoggerMixin:
    """
    ConnLoggerMixin is a mixin class for logging connection statistics in neural networks.
    It collects statistics about the connection between the input and output tensors
    during the forward pass of the network. The statistics include norms, ratios,
    and cosine similarities of the tensors involved in the connection.
    """
    _global_block_id = 0

    def __init__(self, log_interval=50, log_activations=True):
        super().__init__()
        self.log_interval   = log_interval
        self.log_activations = log_activations
        self.block_id = ConnLoggerMixin._global_block_id
        ConnLoggerMixin._global_block_id += 1
        self._step_stats: List[ConnStat] = []  # 변경: 텐서 dict 대신 ConnStat 바로 저장
        self._call_counter = 0  # 추가: 내부 호출 카운터
        self._pattern_params = nn.ParameterDict()
        self._pattern_modules = nn.ModuleDict()

    # to read the step (kept for backward compatibility, currently unused)
    def set_step_fn(self, fn):
        self._get_step = fn

    def enable_activation_logging(self):
        self.log_activations = True

    def disable_activation_logging(self):
        self.log_activations = False

    def _connect_and_collect(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        *,
        tag="conv",
        method="orthogonal",
        orthogonal_method="feature",
        eps=None,
        perturbation=None,
        pattern: str = "default",
        rescale_mode: Optional[str] = None,
    ):
        assert tag in TAG2ID, f"Unknown tag: {tag}"
        vec_dim = 1 if tag == "conv" else -1   # channel vs hidden
        if tag == "conv" and orthogonal_method not in (
            "negative", "riemann_diag", "riemann_group"
        ):
            orthogonal_method = "feature"

        if not torch.is_tensor(eps):
            eps = torch.tensor([1e-6], device=x.device, dtype=torch.float32)
        else:
            if eps.device != x.device:
                raise RuntimeError(f"eps on {eps.device}, x on {x.device}")   # for debug
        pattern_kwargs = self._pattern_kwargs(tag, pattern, rescale_mode)
        method_kwargs = self._method_kwargs(tag, method, x)
        stream, results = connect(
            x, out,
            dim=vec_dim,
            method=method, orthogonal_method=orthogonal_method,
            perturbation=perturbation, eps=eps,
            pattern=pattern,
            aror_block_id=self.block_id,
            aror_num_blocks=(
                int(self.aror_num_blocks)
                if getattr(self, "aror_num_blocks", None) is not None
                else int(os.environ.get("RIEMANN_NUM_BLOCKS", "6"))
            ),
            aror_tag=tag,
            **pattern_kwargs,
            **method_kwargs,
        )
        stream = stream.to(x.dtype)
        
        # 수정: log_interval 주기로만 수집 (환경변수로 강제 가능)
        self._call_counter += 1
        # Collect only every log_interval-th call (simplified; env override removed)
        should_log = (
            self.log_activations and (self._call_counter % max(1, self.log_interval) == 0)
        )
        if should_log:
            self._store_stats(tag, self.block_id, results)
        return stream

    def _pattern_kwargs(
        self,
        tag: str,
        pattern: Optional[str],
        rescale_mode: Optional[str],
    ) -> Dict[str, Any]:
        if pattern is None:
            pattern = "default"
        pattern = pattern.lower()
        if pattern in ("default", "none"):
            return {}


        # TRI_COMPONENT_FIXED_V1
        if pattern == "tri_component":
            return {}
        # HOUSEHOLDER_RESIDUAL_PATCH_V1
        if pattern in (
            "householder",
            "householder_attenuation",
            "householder_identity",
        ):
            key = f"{tag}_householder_alpha"
            if key not in self._pattern_params:
                raise RuntimeError(
                    f"missing Householder alpha parameter for tag '{tag}'"
                )

            # SCHEDULED_HOUSEHOLDER_V1
            raw_alpha = self._pattern_params[key]
            schedule_enabled = bool(
                getattr(
                    self,
                    "_householder_schedule_enabled",
                    False,
                )
            )

            if schedule_enabled:
                progress = float(
                    getattr(
                        self,
                        "_householder_schedule_progress",
                        1.0,
                    )
                )

                # alpha_eff(t)
                # = 0.5 + g(t) * (alpha_target - 0.5)
                effective_alpha = (
                    0.5
                    + progress * (raw_alpha - 0.5)
                )
            else:
                effective_alpha = raw_alpha

            return {"alpha": effective_alpha}

        if pattern == "rezero":
            key = f"{tag}_alpha"
            if key not in self._pattern_params:
                raise RuntimeError(f"missing ReZero alpha parameter for tag '{tag}'")
            return {"alpha": self._pattern_params[key]}

        if pattern == "rezero_constrained":
            key = f"{tag}_theta"
            if key not in self._pattern_params:
                raise RuntimeError(f"missing constrained ReZero theta parameter for tag '{tag}'")
            return {"theta": self._pattern_params[key]}

        if pattern == "rescale_stream":
            mode = (rescale_mode or "scalar").lower()
            if mode == "conv1x1":
                key = f"{tag}_rescale_proj"
                if key not in self._pattern_modules:
                    raise RuntimeError(f"missing rescale projection module for tag '{tag}'")
                return {
                    "rescale_proj": self._pattern_modules[key],
                    "rescale_mode": mode,
                }
            key = f"{tag}_rescale_alpha"
            if key not in self._pattern_params:
                raise RuntimeError(f"missing rescale alpha parameter for tag '{tag}'")
            return {
                "rescale_alpha": self._pattern_params[key],
                "rescale_mode": mode,
            }

        raise ValueError(f"unknown residual pattern '{pattern}'")

    def _method_kwargs(self, tag: str, method: str, x: torch.Tensor) -> Dict[str, Any]:
        method_norm = (method or "").strip().lower().replace("-", "_")
        method_norm = _METHOD_ALIASES.get(method_norm, method_norm)
        if method_norm != "sde":
            return {}

        sigma2 = getattr(self, "sde_sigma2", 1.0)
        noise_mode = getattr(self, "sde_noise_mode", "train")
        noise_mode = (noise_mode or "train")
        # YAML 1.1 treats "off"/"on" as booleans; be forgiving for configs.
        if isinstance(noise_mode, bool):
            noise_mode = "off" if not noise_mode else "train"
        noise_mode = str(noise_mode).strip().lower()
        if noise_mode in ("false", "0", "no", "off"):
            noise_mode = "off"
        elif noise_mode in ("true", "1", "yes", "on"):
            noise_mode = "train"
        if noise_mode not in ("train", "always", "off"):
            raise ValueError(f"unknown sde_noise_mode: {noise_mode}")
        apply_noise = (noise_mode == "always") or (noise_mode == "train" and self.training)

        raw_alpha_key = f"{tag}_sde_raw_alpha"
        raw_beta_scale_key = f"{tag}_sde_raw_beta_scale"
        if isinstance(self._pattern_params, nn.ParameterDict) and raw_alpha_key in self._pattern_params:
            raw_alpha = self._pattern_params[raw_alpha_key]
            alpha = F.softplus(raw_alpha)
            if raw_beta_scale_key in self._pattern_params:
                beta_scale = self._pattern_params[raw_beta_scale_key]
                beta = torch.sqrt(2.0 * alpha) * torch.exp(beta_scale)
            else:
                beta = torch.sqrt(2.0 * alpha)
            return {"sde_alpha": alpha, "sde_beta": beta, "sde_sigma2": sigma2, "sde_noise": apply_noise}

        alpha_val = float(getattr(self, "sde_alpha", 0.0))
        beta_val = getattr(self, "sde_beta", None)
        alpha = torch.tensor([alpha_val], device=x.device, dtype=torch.float32)
        if beta_val is None:
            beta = torch.sqrt(2.0 * alpha)
        else:
            beta = torch.tensor([float(beta_val)], device=x.device, dtype=torch.float32)
        return {"sde_alpha": alpha, "sde_beta": beta, "sde_sigma2": sigma2, "sde_noise": apply_noise}

    @_disable_dynamo
    def _store_stats(self, tag: str, block_id: int, results: RawConnStat):
        if not isinstance(results, RawConnStat):
            return
        with torch.no_grad():
            metrics = _stats(results)  # dict[str, tensor]
            # 즉시 스칼라화 → compile 그래프에 텐서 참조 남기지 않음
            scalar_metrics = {k: v.item() for k, v in metrics.items()}
        extras: Dict[str, float] = {}
        for key, value in (results.extras or {}).items():
            if isinstance(value, torch.Tensor):
                if value.numel() == 0:
                    continue
                if value.numel() == 1:
                    extras[key] = value.detach().item()
                else:
                    extras[f"{key}_mean"] = value.detach().float().mean().item()
            elif isinstance(value, (float, int)):
                extras[key] = float(value)
        self._step_stats.append(
            ConnStat(
                module_name=tag,
                block_id=block_id,
                extras=extras,
                **scalar_metrics,
            )
        )

    def pop_stats(self, *, scalarize: bool = True) -> list:
        cached = list(self._step_stats)
        self._step_stats.clear()
        if not scalarize:
            return []
        # 이미 ConnStat 형태
        return cached


if __name__ == "__main__":
    # Test the connect function
    x = torch.randn(2, 3, 4)
    f = torch.randn_like(x)
    y = connect(x, f, method="linear", dim=-1)
    assert torch.allclose(y, x + f), "linear connection failed"

    y = connect(x, f, method="orthogonal", dim=-1)
    assert torch.allclose(
        ((y - x) * x).sum(-1), torch.zeros_like(x[...,0]), atol=1e-5
    ), "orthogonal connection failed"
