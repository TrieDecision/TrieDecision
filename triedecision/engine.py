"""High-throughput thread-safe inference engine and JSONL CLI for TrieDecision."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import threading
from typing import Any

import torch

from .model import load_model
from .prompt import pack_trees
from .schema import Decision, decode


class TrieDecisionEngine:
    """Thread-safe inference engine supporting multi-question shared-context Trie batching.

    Because TrieDecision enforces strict cross-question isolation, large multi-question
    requests can be safely chunked (``max_questions_per_pass``) or bisected on GPU OOM
    without changing any predicted probabilities.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        base_model: str | None = None,
        device: str = "cuda:0",
        max_questions_per_pass: int = 16,
    ) -> None:
        self.model, self.prompt, self.config = load_model(
            model_dir, base_model=base_model, device=device
        )
        self.device = torch.device(device)
        self.max_questions_per_pass = max_questions_per_pass
        self._lock = threading.RLock()

    @torch.inference_mode()
    def decide(
        self,
        decisions: list[Decision],
        *,
        temperature: float = 1.0,
        threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        if not decisions:
            return []
        with self._lock:
            return self._decide_safe(decisions, temperature=temperature, threshold=threshold)

    def _run_batch(
        self,
        decisions: list[Decision],
        *,
        temperature: float,
        threshold: float,
    ) -> list[dict[str, Any]]:
        trees, order = pack_trees(
            self.prompt,
            decisions,
            max_group_tokens=self.config.get("token_budget", 32768),
        )
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            logits = self.model(trees)
        out: list[dict[str, Any] | None] = [None] * len(decisions)
        offset = 0
        for idx in order:
            row = decisions[idx]
            k = len(row.candidates)
            out[idx] = decode(
                row,
                logits[offset : offset + k].cpu(),
                temperature=temperature,
                threshold=threshold,
            )
            offset += k
        return out  # type: ignore[return-value]

    def _decide_safe(
        self,
        decisions: list[Decision],
        *,
        temperature: float,
        threshold: float,
    ) -> list[dict[str, Any]]:
        if len(decisions) > self.max_questions_per_pass:
            results: list[dict[str, Any]] = []
            step = self.max_questions_per_pass
            for start in range(0, len(decisions), step):
                results.extend(
                    self._decide_safe(
                        decisions[start : start + step],
                        temperature=temperature,
                        threshold=threshold,
                    )
                )
            return results

        oom = False
        try:
            return self._run_batch(decisions, temperature=temperature, threshold=threshold)
        except torch.cuda.OutOfMemoryError:
            if len(decisions) <= 1:
                raise
            oom = True

        if oom:
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(decisions) // 2
            return self._decide_safe(
                decisions[:mid], temperature=temperature, threshold=threshold
            ) + self._decide_safe(
                decisions[mid:], temperature=temperature, threshold=threshold
            )
        raise RuntimeError("Unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrieDecision inference on a JSONL file.")
    parser.add_argument("--model", required=True, help="Path to exported TrieDecision release dir")
    parser.add_argument("--base-model", default=None, help="Optional local path or HF ID for Qwen3.5-4B")
    parser.add_argument("--input", required=True, help="Input JSONL file (Decision or {decisions: [...]})")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    out_path = Path(args.output)
    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")

    engine = TrieDecisionEngine(args.model, base_model=args.base_model, device=args.device)
    with open(args.input, encoding="utf-8") as src, open(out_path, "x", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            is_batch = isinstance(payload, dict) and "decisions" in payload
            rows = payload["decisions"] if is_batch else [payload]
            decisions = [Decision.from_dict(r) for r in rows]
            results = engine.decide(decisions, temperature=args.temperature, threshold=args.threshold)
            dst.write(json.dumps(results if is_batch else results[0], ensure_ascii=False) + "\n")
            dst.flush()


if __name__ == "__main__":
    main()
