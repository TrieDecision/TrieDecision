"""Inference kernels for hybrid Qwen3.5 full-attention and Gated DeltaNet layers."""
from __future__ import annotations

from contextlib import nullcontext
import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except ImportError:
    _flash_attn_varlen_func = None


def has_flash_varlen() -> bool:
    return _flash_attn_varlen_func is not None


def fast_linear(mod: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast linear projection supporting both plain nn.Linear and PEFT LoRA layers."""
    base = getattr(mod, "base_layer", None)
    if (
        base is not None
        and not getattr(mod, "merged", False)
        and not getattr(mod, "disable_adapters", False)
    ):
        active = getattr(mod, "active_adapters", None)
        if active and len(active) == 1:
            ad = active[0]
            if ad in mod.lora_A and getattr(mod, "use_dora", {}).get(ad, False) is False:
                out = F.linear(x, base.weight, base.bias)
                la = mod.lora_A[ad]
                lb = mod.lora_B[ad]
                return out + F.linear(F.linear(x, la.weight, la.bias), lb.weight, lb.bias) * mod.scaling[ad]
    if type(mod) is torch.nn.Linear:
        return F.linear(x, mod.weight, mod.bias)
    return mod(x)


def apply_rope_flat(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Qwen3.5 partial/full RoPE to packed [T, H, D] query/key tensors."""
    rdim = cos.shape[-1]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    if rdim == q.shape[-1]:
        qr, qp = q, None
        kr, kp = k, None
    else:
        qr, qp = q[..., :rdim], q[..., rdim:]
        kr, kp = k[..., :rdim], k[..., rdim:]
    half = rdim // 2
    q_rot = torch.cat((-qr[..., half:], qr[..., :half]), dim=-1)
    k_rot = torch.cat((-kr[..., half:], kr[..., :half]), dim=-1)
    q_out = qr * cos_u + q_rot * sin_u
    k_out = kr * cos_u + k_rot * sin_u
    if qp is not None:
        q_out = torch.cat((q_out, qp), dim=-1)
        k_out = torch.cat((k_out, kp), dim=-1)
    return q_out, k_out


def flash_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    scale: float,
) -> torch.Tensor:
    if _flash_attn_varlen_func is None or not q.is_cuda:
        raise RuntimeError("flash_attn_varlen_func requires CUDA with flash-attn installed")
    return _flash_attn_varlen_func(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_q,
        max_k,
        dropout_p=0.0,
        softmax_scale=scale,
        causal=False,
    )


def sdpa_bidirectional(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact-length bidirectional Flash SDPA fallback when flash-attn varlen is unavailable."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    ctx = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if q.is_cuda else nullcontext()
    with ctx:
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
            enable_gqa=True,
        )
    return y.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1).contiguous()


def linear_attention_core(
    module: torch.nn.Module,
    raw: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    previous: tuple[torch.Tensor, torch.Tensor] | None = None,
    lengths: torch.Tensor | None = None,
    return_state: bool = True,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Causal conv1d + Gated DeltaNet recurrence with explicit ancestor state forking."""
    b, _, t = raw.shape
    hist = None if previous is None else previous[0]
    joined = raw if hist is None else torch.cat([hist, raw], dim=-1)
    if module.causal_conv1d_fn is not None:
        cv = module.causal_conv1d_fn(
            x=joined.contiguous(),
            weight=module.conv1d.weight.squeeze(1),
            bias=module.conv1d.bias,
            activation=module.activation,
            seq_idx=None,
        )
    else:
        cv = F.silu(module.conv1d(joined)[:, :, : joined.shape[-1]])
    cv = cv[:, :, -t:].transpose(1, 2)
    q, k, v = torch.split(cv, [module.key_dim, module.key_dim, module.value_dim], dim=-1)
    q = q.reshape(b, t, -1, module.head_k_dim)
    k = k.reshape(b, t, -1, module.head_k_dim)
    v = v.reshape(b, t, -1, module.head_v_dim)
    repeat = module.num_v_heads // module.num_k_heads
    if repeat > 1:
        q = q.repeat_interleave(repeat, dim=2)
        k = k.repeat_interleave(repeat, dim=2)
    if lengths is not None:
        pos = torch.arange(t, device=raw.device) if positions is None else positions
        valid = pos[None, :] < lengths[:, None]
        g = g.masked_fill(~valid[:, :, None], 0)
        beta = beta.masked_fill(~valid[:, :, None], 0)
    y, state = module.chunk_gated_delta_rule(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g=g,
        beta=beta,
        initial_state=None if previous is None else previous[1],
        output_final_state=return_state,
        use_qk_l2norm_in_kernel=True,
    )
    if not return_state:
        return y, None
    kh = module.conv_kernel_size - 1
    history = (
        F.pad(joined, (max(0, kh - joined.shape[-1]), 0))[:, :, -kh:]
        if kh
        else joined[:, :, :0]
    )
    if lengths is not None and kh:
        prior = hist if hist is not None else raw.new_zeros((b, raw.shape[1], kh))
        padded = torch.cat((prior, raw), dim=-1)
        idx = lengths[:, None, None] + torch.arange(kh, device=raw.device)[None, None, :]
        history = padded.gather(2, idx.expand(-1, raw.shape[1], -1))
    return y, (history, state)
