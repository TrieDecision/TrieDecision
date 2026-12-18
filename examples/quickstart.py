"""Minimal Python quickstart for TrieDecision inference."""
from __future__ import annotations

import argparse
import json

from triedecision import Candidate, Decision, TrieDecisionEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a quick TrieDecision inference demo.")
    parser.add_argument("--model", required=True, help="Path to exported TrieDecision release dir")
    parser.add_argument("--base-model", default=None, help="Optional local path or HF ID for Qwen3.5-4B")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    engine = TrieDecisionEngine(args.model, base_model=args.base_model, device=args.device)

    shared_context = (
        "Order #4821: Customer purchased running shoes on Dec 10. "
        "Package arrived damaged on Dec 14 and the customer requested a replacement."
    )
    decisions = [
        Decision(
            id="queue_choice",
            mode="choice",
            context=shared_context,
            question="Select the appropriate support queue.",
            candidates=(
                Candidate("shipping", "Delivery tracking or late shipment"),
                Candidate("damage", "Damaged item replacement or refund"),
                Candidate("billing", "Billing or invoice inquiry"),
            ),
        ),
        Decision(
            id="is_damaged",
            mode="noul",
            context=shared_context,
            question="Did the item arrive damaged?",
            candidates=(Candidate("yes", "The package arrived damaged."),),
        ),
        Decision(
            id="urgency_score",
            mode="score",
            context=shared_context,
            question="Rate the urgency level.",
            candidates=(
                Candidate("low", "Low urgency", value=1.0),
                Candidate("medium", "Medium urgency", value=2.0),
                Candidate("high", "High urgency", value=3.0),
            ),
        ),
    ]

    results = engine.decide(decisions)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
