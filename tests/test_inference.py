"""Standalone unit tests for TrieDecision inference primitives."""
from __future__ import annotations

import torch

from triedecision.head import CandidateSetHead
from triedecision.prompt import PromptBuilder
from triedecision.schema import Candidate, Decision, decode


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) % 251 + 1 for ch in text]


class _DummyProcessor:
    def __init__(self) -> None:
        self.tokenizer = _DummyTokenizer()

    def __call__(self, text, images=None, return_tensors="pt"):
        ids = self.tokenizer.encode(text[0])
        t = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


def test_branch_local_prompt_excludes_answer_set() -> None:
    pb = PromptBuilder(_DummyProcessor(), style="branch-local")
    d_choice = Decision(
        id="c1",
        mode="choice",
        context="Evidence text.",
        question="Pick one.",
        candidates=(Candidate("a", "Option Alpha"), Candidate("b", "Option Beta")),
    )
    q_ids = pb.question_ids(d_choice)
    # Reordering or mutating candidates must produce identical L2 question IDs
    d_mut = Decision(
        id="c1",
        mode="choice",
        context="Evidence text.",
        question="Pick one.",
        candidates=(Candidate("x", "Completely different text"), Candidate("y", "Another option")),
    )
    assert q_ids == pb.question_ids(d_mut)

    # Score mode embeds only each candidate's own rating in L3
    d_score = Decision(
        id="s1",
        mode="score",
        context="Evidence text.",
        question="Rate quality.",
        candidates=(Candidate("1", "Poor", value=1.0), Candidate("2", "Great", value=2.0)),
    )
    t0 = pb.candidate_text(d_score.candidates[0], "score")
    assert '"rating":1.0' in t0 and "Poor" in t0 and "Great" not in t0


def test_set_head_permutation_equivariance_and_arbitrary_k() -> None:
    torch.manual_seed(0)
    head = CandidateSetHead(hidden_size=32, width=16, heads=4, layers=2).eval()
    with torch.no_grad():
        head.output.weight.normal_(0, 0.1)

    # Multi-question batch with varying K (K=3 and K=7)
    x_q1 = torch.randn(3, 32)
    x_q2 = torch.randn(7, 32)
    out = head(torch.cat([x_q1, x_q2], dim=0), [3, 7]).flatten()

    # Permute q1 candidates and confirm exact equivariance + zero effect on q2
    perm = [2, 0, 1]
    out_perm = head(torch.cat([x_q1[perm], x_q2], dim=0), [3, 7]).flatten()
    assert torch.allclose(out_perm[:3], out[:3][perm], atol=1e-6)
    assert torch.allclose(out_perm[3:], out[3:], atol=1e-6)


def test_decode_all_modes() -> None:
    d_choice = Decision(
        id="d1",
        mode="choice",
        context="ctx",
        question="q",
        candidates=(Candidate("a", "A"), Candidate("b", "B")),
    )
    r_c = decode(d_choice, torch.tensor([0.0, 2.0]))
    assert r_c["answer"] == "b"
    assert abs(sum(r_c["probabilities"].values()) - 1.0) < 1e-6

    d_noul = Decision(
        id="d2",
        mode="noul",
        context="ctx",
        question="q",
        candidates=(Candidate("yes", "prop"),),
    )
    r_n = decode(d_noul, torch.tensor([2.0]))
    assert r_n["answer"] is True and r_n["probability"] > 0.8

    d_score = Decision(
        id="d3",
        mode="score",
        context="ctx",
        question="q",
        candidates=(Candidate("lo", "Low", value=0.0), Candidate("hi", "High", value=10.0)),
    )
    r_s = decode(d_score, torch.tensor([0.0, 0.0]))
    assert abs(r_s["score"] - 5.0) < 1e-5
