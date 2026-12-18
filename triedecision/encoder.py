"""Three-level Trie encoder: L1 Shared Context -> L2 Isolated Questions -> L3 Isolated Candidates.

- Full-attention layers (L_full): inter-level unidirectional progression (C -> Q_i -> A_{i,j})
  with intra-block bidirectional interaction, strict cross-question and cross-candidate isolation.
- Linear-attention layers (L_lin): causal Gated DeltaNet with explicit state forking
  at L1 -> L2 and L2 -> L3 boundaries, preventing any lateral mixing.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .kernels import (
    apply_rope_flat,
    fast_linear,
    flash_varlen,
    has_flash_varlen,
    linear_attention_core,
    sdpa_bidirectional,
)


def _fast_mlp_block(mlp: nn.Module, ln: nn.Module, x: torch.Tensor) -> torch.Tensor:
    h = ln(x)
    g = fast_linear(mlp.gate_proj, h)
    u = fast_linear(mlp.up_proj, h)
    return x + fast_linear(mlp.down_proj, F.silu(g) * u)


def _fast_mlp(layer: nn.Module, x: torch.Tensor, tile: int) -> torch.Tensor:
    if x.shape[0] <= tile:
        return _fast_mlp_block(layer.mlp, layer.post_attention_layernorm, x)
    return torch.cat(
        [_fast_mlp_block(layer.mlp, layer.post_attention_layernorm, v) for v in x.split(tile, dim=0)],
        dim=0,
    )


def _build_tree_metadata(
    c_len: int,
    qlens: list[int],
    alens: list[int],
    owners: list[int],
    token_budget: int,
    candidate_batch: int,
    device: torch.device,
) -> dict[str, Any]:
    q_cnt = len(qlens)
    a_cnt = len(alens)
    t_c = c_len
    t_q = sum(qlens)
    t_a = sum(alens)
    w_q = max(qlens)

    q_offs = [0]
    for l in qlens:
        q_offs.append(q_offs[-1] + l)
    a_offs = [0]
    for l in alens:
        a_offs.append(a_offs[-1] + l)

    a_last_idx = torch.tensor(
        [t_c + t_q + a_offs[j + 1] - 1 for j in range(a_cnt)],
        device=device,
        dtype=torch.long,
    )
    qlens_t = torch.tensor(qlens, device=device, dtype=torch.long)
    owners_t = torch.tensor(owners, device=device, dtype=torch.long)
    zero_t = torch.zeros(q_cnt, device=device, dtype=torch.long)

    cu_c = torch.tensor([0, t_c], device=device, dtype=torch.int32)
    q_single = q_cnt == 1
    c_range = list(range(t_c))

    if q_single:
        cu_q1 = torch.tensor([0, t_q], device=device, dtype=torch.int32)
        cu_cq1 = torch.tensor([0, t_c + t_q], device=device, dtype=torch.int32)
        q_varlen = None
    else:
        cu_q1 = cu_cq1 = None
        q_varlen = []
        i = 0
        while i < q_cnt:
            start = i
            kv_tot = 0
            while i < q_cnt:
                need = t_c + qlens[i]
                if i > start and (kv_tot + need > token_budget or i - start >= candidate_batch):
                    break
                kv_tot += need
                i += 1
            end = i
            cu_q_list, cu_k_list, kv_parts = [0], [0], []
            max_q_c = max_k_c = 0
            for idx in range(start, end):
                ql = qlens[idx]
                kl = t_c + ql
                max_q_c = max(max_q_c, ql)
                max_k_c = max(max_k_c, kl)
                cu_q_list.append(cu_q_list[-1] + ql)
                cu_k_list.append(cu_k_list[-1] + kl)
                kv_parts.extend(c_range)
                kv_parts.extend(range(t_c + q_offs[idx], t_c + q_offs[idx + 1]))
            q_varlen.append(
                (
                    q_offs[start],
                    q_offs[end],
                    torch.tensor(kv_parts, device=device, dtype=torch.long),
                    torch.tensor(cu_q_list, device=device, dtype=torch.int32),
                    torch.tensor(cu_k_list, device=device, dtype=torch.int32),
                    max_q_c,
                    max_k_c,
                )
            )

    a_varlen = []
    j = 0
    while j < a_cnt:
        start = j
        kv_tot = 0
        while j < a_cnt:
            o = owners[j]
            need = t_c + qlens[o] + alens[j]
            if j > start and (kv_tot + need > token_budget or j - start >= candidate_batch):
                break
            kv_tot += need
            j += 1
        end = j
        cu_q_list, cu_k_list, kv_parts = [0], [0], []
        max_q_c = max_k_c = 0
        for idx in range(start, end):
            o = owners[idx]
            ql = qlens[o]
            al = alens[idx]
            kl = t_c + ql + al
            max_q_c = max(max_q_c, al)
            max_k_c = max(max_k_c, kl)
            cu_q_list.append(cu_q_list[-1] + al)
            cu_k_list.append(cu_k_list[-1] + kl)
            kv_parts.extend(c_range)
            kv_parts.extend(range(t_c + q_offs[o], t_c + q_offs[o + 1]))
            kv_parts.extend(range(t_c + t_q + a_offs[idx], t_c + t_q + a_offs[idx + 1]))
        a_varlen.append(
            (
                a_offs[start],
                a_offs[end],
                torch.tensor(kv_parts, device=device, dtype=torch.long),
                torch.tensor(cu_q_list, device=device, dtype=torch.int32),
                torch.tensor(cu_k_list, device=device, dtype=torch.int32),
                max_q_c,
                max_k_c,
            )
        )

    # Exact-length SDPA fallback groups (used only when flash-attn varlen is unavailable)
    q_sdpa_spans = [(q_offs[i], q_offs[i + 1]) for i in range(q_cnt)]
    a_sdpa_spans = [(a_offs[j], a_offs[j + 1], owners[j]) for j in range(a_cnt)]

    q_uniform = t_q == q_cnt * w_q
    q_flat_to_pad = (
        None
        if q_uniform
        else torch.tensor(
            [i * w_q + t for i, l in enumerate(qlens) for t in range(l)],
            device=device,
            dtype=torch.long,
        )
    )
    q_positions = torch.arange(w_q, device=device)

    a_lin_chunks = []
    j = 0
    while j < a_cnt:
        start = j
        max_w = 0
        while j < a_cnt:
            cand_w = max(max_w, alens[j])
            cnt = j - start + 1
            if j > start and (cnt * cand_w > token_budget or cnt > candidate_batch):
                break
            max_w = cand_w
            j += 1
        end = j
        cnt = end - start
        tok_s, tok_e = a_offs[start], a_offs[end]
        chunk_lens = alens[start:end]
        uniform = tok_e - tok_s == cnt * max_w
        flat_to_pad = (
            None
            if uniform
            else torch.tensor(
                [li * max_w + t for li, l in enumerate(chunk_lens) for t in range(l)],
                device=device,
                dtype=torch.long,
            )
        )
        a_lin_chunks.append((tok_s, tok_e, cnt, max_w, uniform, flat_to_pad, owners_t[start:end]))

    return {
        "T_c": t_c,
        "T_q": t_q,
        "T_a": t_a,
        "T_all": t_c + t_q + t_a,
        "Q": q_cnt,
        "A": a_cnt,
        "W_q": w_q,
        "a_last_idx": a_last_idx,
        "qlens_t": qlens_t,
        "owners_t": owners_t,
        "zero_t": zero_t,
        "cu_c": cu_c,
        "q_single": q_single,
        "cu_q1": cu_q1,
        "cu_cq1": cu_cq1,
        "q_varlen": q_varlen,
        "a_varlen": a_varlen,
        "q_sdpa_spans": q_sdpa_spans,
        "a_sdpa_spans": a_sdpa_spans,
        "q_uniform": q_uniform,
        "q_flat_to_pad": q_flat_to_pad,
        "q_positions": q_positions,
        "a_lin_chunks": a_lin_chunks,
    }


def _trie_layer_forward(
    layer: nn.Module,
    x: torch.Tensor,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    meta: dict[str, Any],
    mlp_tile: int,
    use_varlen: bool,
) -> torch.Tensor:
    t_c, t_q, t_a, t_all = meta["T_c"], meta["T_q"], meta["T_a"], meta["T_all"]
    xn = layer.input_layernorm(x)

    if layer.layer_type == "full_attention":
        att = layer.self_attn
        d = att.head_dim
        qg = fast_linear(att.q_proj, xn).view(t_all, -1, d * 2)
        q_all, gate_all = qg.chunk(2, dim=-1)
        q_all = att.q_norm(q_all)
        k_all = att.k_norm(fast_linear(att.k_proj, xn).view(t_all, -1, d))
        v_all = fast_linear(att.v_proj, xn).view(t_all, -1, d)
        q_all, k_all = apply_rope_flat(q_all, k_all, cos_all, sin_all)

        qc, qq, qa = q_all.split((t_c, t_q, t_a), dim=0)
        kc, vc = k_all[:t_c], v_all[:t_c]
        scale = att.scaling

        if use_varlen:
            yc = flash_varlen(qc, kc, vc, meta["cu_c"], meta["cu_c"], t_c, t_c, scale)
            if meta["q_single"]:
                yq = flash_varlen(
                    qq,
                    k_all[: t_c + t_q],
                    v_all[: t_c + t_q],
                    meta["cu_q1"],
                    meta["cu_cq1"],
                    t_q,
                    t_c + t_q,
                    scale,
                )
            else:
                yq_parts = [
                    flash_varlen(
                        qq[qs:qe],
                        k_all.index_select(0, kv_idx),
                        v_all.index_select(0, kv_idx),
                        cu_q,
                        cu_k,
                        mq,
                        mk,
                        scale,
                    )
                    for qs, qe, kv_idx, cu_q, cu_k, mq, mk in meta["q_varlen"]
                ]
                yq = yq_parts[0] if len(yq_parts) == 1 else torch.cat(yq_parts, dim=0)

            ya_parts = [
                flash_varlen(
                    qa[a_s:a_e],
                    k_all.index_select(0, kv_idx),
                    v_all.index_select(0, kv_idx),
                    cu_q,
                    cu_k,
                    mq,
                    mk,
                    scale,
                )
                for a_s, a_e, kv_idx, cu_q, cu_k, mq, mk in meta["a_varlen"]
            ]
            ya = ya_parts[0] if len(ya_parts) == 1 else torch.cat(ya_parts, dim=0)
            y_all = torch.cat((yc, yq, ya), dim=0).reshape(t_all, -1)
        else:
            # Portable SDPA fallback (exact same tree visibility, no flash-attn required)
            yc = sdpa_bidirectional(
                qc.transpose(0, 1).unsqueeze(0),
                kc.transpose(0, 1).unsqueeze(0),
                vc.transpose(0, 1).unsqueeze(0),
                scale,
            )[0]
            yq_parts = []
            for qs, qe in meta["q_sdpa_spans"]:
                kq = torch.cat((kc, k_all[t_c + qs : t_c + qe]), dim=0)
                vq = torch.cat((vc, v_all[t_c + qs : t_c + qe]), dim=0)
                yq_parts.append(
                    sdpa_bidirectional(
                        qq[qs:qe].transpose(0, 1).unsqueeze(0),
                        kq.transpose(0, 1).unsqueeze(0),
                        vq.transpose(0, 1).unsqueeze(0),
                        scale,
                    )[0]
                )
            ya_parts = []
            for a_s, a_e, owner in meta["a_sdpa_spans"]:
                qs, qe = meta["q_sdpa_spans"][owner]
                ka = torch.cat((kc, k_all[t_c + qs : t_c + qe], k_all[t_c + t_q + a_s : t_c + t_q + a_e]), dim=0)
                va = torch.cat((vc, v_all[t_c + qs : t_c + qe], v_all[t_c + t_q + a_s : t_c + t_q + a_e]), dim=0)
                ya_parts.append(
                    sdpa_bidirectional(
                        qa[a_s:a_e].transpose(0, 1).unsqueeze(0),
                        ka.transpose(0, 1).unsqueeze(0),
                        va.transpose(0, 1).unsqueeze(0),
                        scale,
                    )[0]
                )
            y_all = torch.cat([yc, *yq_parts, *ya_parts], dim=0)

        x = x + fast_linear(att.o_proj, y_all * gate_all.reshape(t_all, -1).sigmoid())
    else:
        m = layer.linear_attn
        raw_all = fast_linear(m.in_proj_qkv, xn)
        g_all = -m.A_log.float().exp() * F.softplus(fast_linear(m.in_proj_a, xn).float() + m.dt_bias)
        beta_all = fast_linear(m.in_proj_b, xn).sigmoid()
        z_all = fast_linear(m.in_proj_z, xn).reshape(-1, m.head_v_dim)

        # Level 1: Shared context C
        raw_c = raw_all[:t_c].transpose(0, 1).unsqueeze(0)
        yc, state_c = linear_attention_core(m, raw_c, g_all[:t_c].unsqueeze(0), beta_all[:t_c].unsqueeze(0))
        yc_flat = yc[0]

        # Level 2: Forked isolated questions Q_1..Q_M
        q_start, q_end = t_c, t_c + t_q
        if meta["q_single"]:
            raw_q = raw_all[q_start:q_end].transpose(0, 1).unsqueeze(0)
            yq, state_q = linear_attention_core(
                m,
                raw_q,
                g_all[q_start:q_end].unsqueeze(0),
                beta_all[q_start:q_end].unsqueeze(0),
                previous=state_c,
            )
            yq_flat = yq[0]
        else:
            q_cnt, w_q = meta["Q"], meta["W_q"]
            qstate = tuple(s.index_select(0, meta["zero_t"]).contiguous() for s in state_c)
            if meta["q_uniform"]:
                raw_q = raw_all[q_start:q_end].view(q_cnt, w_q, -1).transpose(1, 2)
                g_q = g_all[q_start:q_end].view(q_cnt, w_q, -1)
                b_q = beta_all[q_start:q_end].view(q_cnt, w_q, -1)
                yq, state_q = linear_attention_core(m, raw_q, g_q, b_q, previous=qstate)
                yq_flat = yq.reshape(t_q, m.num_v_heads, m.head_v_dim)
            else:
                idx = meta["q_flat_to_pad"]
                raw_q = (
                    raw_all.new_zeros((q_cnt * w_q, raw_all.shape[-1]))
                    .index_copy_(0, idx, raw_all[q_start:q_end])
                    .view(q_cnt, w_q, -1)
                    .transpose(1, 2)
                )
                g_q = (
                    g_all.new_zeros((q_cnt * w_q, g_all.shape[-1]))
                    .index_copy_(0, idx, g_all[q_start:q_end])
                    .view(q_cnt, w_q, -1)
                )
                b_q = (
                    beta_all.new_zeros((q_cnt * w_q, beta_all.shape[-1]))
                    .index_copy_(0, idx, beta_all[q_start:q_end])
                    .view(q_cnt, w_q, -1)
                )
                yq, state_q = linear_attention_core(
                    m,
                    raw_q,
                    g_q,
                    b_q,
                    previous=qstate,
                    lengths=meta["qlens_t"],
                    positions=meta["q_positions"],
                )
                yq_flat = yq.reshape(q_cnt * w_q, m.num_v_heads, m.head_v_dim).index_select(0, idx)

        # Level 3: Forked isolated candidates A_{i,j}
        a_base = q_end
        ya_parts = []
        for tok_s, tok_e, cnt, max_w, uniform, flat_to_pad, owner_slice in meta["a_lin_chunks"]:
            previous = tuple(s.index_select(0, owner_slice).contiguous() for s in state_q)
            s_i, e_i = a_base + tok_s, a_base + tok_e
            if uniform:
                raw_a = raw_all[s_i:e_i].view(cnt, max_w, -1).transpose(1, 2)
                g_a = g_all[s_i:e_i].view(cnt, max_w, -1)
                b_a = beta_all[s_i:e_i].view(cnt, max_w, -1)
                ya_c, _ = linear_attention_core(m, raw_a, g_a, b_a, previous=previous, return_state=False)
                ya_parts.append(ya_c.reshape(tok_e - tok_s, m.num_v_heads, m.head_v_dim))
            else:
                raw_a = (
                    raw_all.new_zeros((cnt * max_w, raw_all.shape[-1]))
                    .index_copy_(0, flat_to_pad, raw_all[s_i:e_i])
                    .view(cnt, max_w, -1)
                    .transpose(1, 2)
                )
                g_a = (
                    g_all.new_zeros((cnt * max_w, g_all.shape[-1]))
                    .index_copy_(0, flat_to_pad, g_all[s_i:e_i])
                    .view(cnt, max_w, -1)
                )
                b_a = (
                    beta_all.new_zeros((cnt * max_w, beta_all.shape[-1]))
                    .index_copy_(0, flat_to_pad, beta_all[s_i:e_i])
                    .view(cnt, max_w, -1)
                )
                ya_c, _ = linear_attention_core(m, raw_a, g_a, b_a, previous=previous, return_state=False)
                ya_parts.append(
                    ya_c.reshape(cnt * max_w, m.num_v_heads, m.head_v_dim).index_select(0, flat_to_pad)
                )
        ya_flat = ya_parts[0] if len(ya_parts) == 1 else torch.cat(ya_parts, dim=0)

        y_all = torch.cat((yc_flat, yq_flat, ya_flat), dim=0).reshape(-1, m.head_v_dim)
        y_all = m.norm(y_all, z_all).reshape(t_all, -1)
        x = x + fast_linear(m.out_proj, y_all)

    return _fast_mlp(layer, x, mlp_tile)


class TrieDecisionEncoder(nn.Module):
    """Encodes three-level Trie batches and extracts terminal RMSNorm candidate representations."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        token_budget: int = 32768,
        candidate_batch: int = 256,
        mlp_tile: int = 4096,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.token_budget = token_budget
        self.candidate_batch = candidate_batch
        self.mlp_tile = mlp_tile
        text = next((m for m in backbone.modules() if type(m).__name__ == "Qwen3_5TextModel"), None)
        if text is None:
            raise ValueError("TrieDecisionEncoder requires a Qwen3.5 multimodal backbone")
        object.__setattr__(self, "text", text)

    def _positions(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        ids = inputs["input_ids"]
        mm_types = inputs.get("mm_token_type_ids")
        if mm_types is None:
            mm_types = (ids == self.backbone.config.image_token_id).long()
        return self.backbone.get_rope_index(
            input_ids=ids,
            mm_token_type_ids=mm_types,
            image_grid_thw=inputs.get("image_grid_thw"),
            attention_mask=inputs.get("attention_mask"),
        )[0]

    def encode_tree(
        self,
        context: dict[str, torch.Tensor],
        questions: list[list[int]],
        suffixes: list[list[list[int]]],
    ) -> torch.Tensor:
        device = next(self.backbone.parameters()).device
        d = {k: v.to(device, non_blocking=True) for k, v in context.items()}
        if d["input_ids"].shape[0] != 1:
            raise ValueError("Each tree must share exactly one common context")

        emb = self.backbone.get_input_embeddings()
        c = emb(d["input_ids"])
        if "pixel_values" in d:
            image = self.backbone.get_image_features(
                d["pixel_values"], d["image_grid_thw"], return_dict=True
            )
            image = torch.cat(image.pooler_output, dim=0).to(c.device, c.dtype)
            mask, _ = self.backbone.get_placeholder_mask(
                d["input_ids"], inputs_embeds=c, image_features=image
            )
            c = c.masked_scatter(mask, image)

        cp = self._positions(d)
        qlens = list(map(len, questions))
        answers = [s for group in suffixes for s in group]
        alens = list(map(len, answers))
        owners = [i for i, group in enumerate(suffixes) for _ in group]
        if not qlens or not alens or min(qlens + alens) < 1:
            raise ValueError("Empty question or candidate branch")

        c_len = c.shape[1]
        meta = _build_tree_metadata(
            c_len, qlens, alens, owners, self.token_budget, self.candidate_batch, device
        )

        qa_ids = torch.tensor(
            [tok for q in questions for tok in q] + [tok for a in answers for tok in a],
            device=device,
            dtype=torch.long,
        )
        x = torch.cat((c[0], emb(qa_ids)), dim=0)

        # Depth-aligned 3D M-RoPE coordinates for Q_i and A_{i,j}
        c_max = int(cp.max().item())
        q_pos_1d = [c_max + 1 + t for l in qlens for t in range(l)]
        a_pos_1d = [c_max + 1 + qlens[owners[j]] + t for j, l in enumerate(alens) for t in range(l)]
        qa_pos = torch.tensor(q_pos_1d + a_pos_1d, device=device, dtype=cp.dtype)[None, None].expand(
            3, 1, -1
        )
        all_pos = torch.cat((cp, qa_pos), dim=-1)
        cos_all, sin_all = self.text.rotary_emb(x.unsqueeze(0), all_pos)
        cos_all, sin_all = cos_all[0], sin_all[0]

        use_varlen = device.type == "cuda" and has_flash_varlen()
        for layer in self.text.layers:
            x = _trie_layer_forward(layer, x, cos_all, sin_all, meta, self.mlp_tile, use_varlen)
        return self.text.norm(x.index_select(0, meta["a_last_idx"]))

    def forward(self, trees: list[dict[str, Any]]) -> tuple[torch.Tensor, list[int]]:
        features: list[torch.Tensor] = []
        counts: list[int] = []
        for tree in trees:
            counts.extend(map(len, tree["suffixes"]))
            features.append(self.encode_tree(tree["context"], tree["questions"], tree["suffixes"]))
        if not features:
            raise ValueError("Empty tree batch")
        return torch.cat(features, dim=0), counts
