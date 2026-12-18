"""Typed decision schema and probability decoding."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

import torch


@dataclass(frozen=True)
class Candidate:
    """Single candidate answer identified by an opaque routing ID."""

    id: str
    description: str
    value: float | None = None


@dataclass(frozen=True)
class Decision:
    """Typed single-pass decision request over text or multimodal context.

    Modes:
        - ``choice``: Single-choice selection over arbitrary open-vocabulary candidates (K >= 2).
        - ``noul``: Binary proposition verification (K == 1 affirmative hypothesis).
        - ``score``: Ordinal rating over ordered levels with finite numeric values (K >= 2).
        - ``multilabel``: Independent binary judgments over multiple candidates (K >= 1).
    """

    id: str
    context: Any
    question: str
    candidates: tuple[Candidate, ...]
    mode: str = "choice"
    images: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in {"choice", "noul", "score", "multilabel"}:
            raise ValueError(f"Unsupported mode: {self.mode}")
        if not self.candidates or len({c.id for c in self.candidates}) != len(self.candidates):
            raise ValueError("Candidates must be nonempty with unique IDs")
        if any(not c.description.strip() for c in self.candidates):
            raise ValueError("Every candidate must have a nonempty semantic description")
        if self.mode == "noul" and len(self.candidates) != 1:
            raise ValueError("noul mode requires exactly one affirmative candidate")
        if self.mode in {"choice", "score"} and len(self.candidates) < 2:
            raise ValueError("choice and score modes require at least two candidates")
        if self.mode == "score":
            values = [c.value for c in self.candidates]
            if any(v is None or not math.isfinite(v) for v in values):
                raise ValueError("score mode requires finite numeric values for all candidates")
            if len(set(values)) != len(values):
                raise ValueError("score candidate values must be unique")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Decision":
        row = dict(data)
        row["candidates"] = tuple(
            c if isinstance(c, Candidate) else Candidate(**c) for c in row["candidates"]
        )
        row["images"] = tuple(row.get("images", ()))
        allowed = {"id", "context", "question", "candidates", "mode", "images", "metadata"}
        return cls(**{k: v for k, v in row.items() if k in allowed})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decode(
    decision: Decision,
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Decode raw candidate scalar logits into calibrated probabilities and typed outputs."""
    if not math.isfinite(temperature) or temperature <= 0 or not 0.0 <= threshold <= 1.0:
        raise ValueError("Invalid temperature or threshold")
    if (
        logits.ndim != 1
        or logits.numel() != len(decision.candidates)
        or not bool(torch.isfinite(logits).all())
    ):
        raise ValueError("Expected one finite scalar logit per candidate")

    scaled = logits.float() / temperature
    categorical = decision.mode in {"choice", "score"}
    probs = scaled.softmax(-1) if categorical else scaled.sigmoid()
    prob_map = {c.id: float(p) for c, p in zip(decision.candidates, probs)}
    result: dict[str, Any] = {
        "id": decision.id,
        "mode": decision.mode,
        "probabilities": prob_map,
        "logits": scaled.tolist(),
    }

    if categorical:
        max_p = probs.max()
        tied = [i for i, p in enumerate(probs) if p == max_p]
        chosen = min(tied, key=lambda i: decision.candidates[i].id)
        result["answer"] = decision.candidates[chosen].id
        result["max_probability"] = float(max_p)
        if decision.mode == "score":
            result["score"] = sum(
                float(p) * float(c.value) for p, c in zip(probs, decision.candidates)
            )
    elif decision.mode == "noul":
        result["answer"] = bool(probs[0] >= threshold)
        result["probability"] = float(probs[0])
    else:
        result["answer"] = [c.id for c, p in zip(decision.candidates, probs) if p >= threshold]
    return result
