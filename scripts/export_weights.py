"""Sanitize and export a trained TrieDecision checkpoint for public open-source release.

Strips all training states (optimizer, scheduler, RNG), internal file paths, and private
metadata, producing a lightweight, non-pickle safetensors release directory:

  <output_dir>/
    ├── config.json
    ├── lora_adapter.safetensors
    └── scoring_head.safetensors

Optionally supports ``--merge-lora`` to fuse LoRA weights into a standalone Qwen3.5-4B
Hugging Face model directory alongside ``scoring_head.safetensors``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file
import torch


def export_release(
    checkpoint_path: Path,
    output_dir: Path,
    *,
    base_model_id: str = "Qwen/Qwen3.5-4B",
    prompt_style: str | None = None,
    merge_lora: bool = False,
    local_base_model: str | None = None,
) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    src_cfg = ck["config"]

    style = prompt_style or src_cfg.get("prompt_style")
    if style != "branch-local":
        raise ValueError(
            f"Checkpoint prompt_style must be 'branch-local' (got {style!r}) so candidate "
            "interaction occurs exclusively in the Symmetric Set Interaction head."
        )

    head_state = {
        k: v.detach().cpu().float().contiguous() for k, v in ck["decision"].items()
    }
    lora_state = {}
    for k, v in ck["trainable"].items():
        if k.startswith("scorer.backbone.") and ".lora_" in k:
            clean_key = k[len("scorer.backbone.") :]
            lora_state[clean_key] = v.detach().cpu().to(torch.bfloat16).contiguous()

    if not lora_state:
        raise ValueError("No LoRA adapter tensors found in checkpoint['trainable']")
    if not head_state:
        raise ValueError("No scoring head tensors found in checkpoint['decision']")

    save_file(head_state, str(output_dir / "scoring_head.safetensors"))

    public_cfg = {
        "architecture": "TrieDecision-v1",
        "base_model": base_model_id,
        "merged": merge_lora,
        "prompt_style": style,
        "max_length": int(src_cfg.get("max_length", 49152)),
        "token_budget": int(src_cfg.get("token_budget", 32768)),
        "candidate_batch": int(src_cfg.get("candidate_batch", 256)),
        "mlp_tile": int(src_cfg.get("mlp_tile", 4096)),
        "min_pixels": 4096,
        "max_pixels": 262144,
        "head": {
            "width": int(src_cfg["head"]["width"]),
            "heads": int(src_cfg["head"]["heads"]),
            "layers": int(src_cfg["head"]["layers"]),
        },
        "lora": {
            "r": int(src_cfg["lora_rank"]),
            "alpha": int(src_cfg["lora_alpha"]),
            "dropout": float(src_cfg.get("lora_dropout", 0.0)),
            "target_modules": src_cfg["lora_targets"],
        },
    }

    if merge_lora:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        src_base = local_base_model or src_cfg["base"]
        lm = Qwen3_5ForConditionalGeneration.from_pretrained(
            src_base, torch_dtype=torch.bfloat16, trust_remote_code=False
        )
        peft_backbone = get_peft_model(
            lm.model,
            LoraConfig(
                r=public_cfg["lora"]["r"],
                lora_alpha=public_cfg["lora"]["alpha"],
                lora_dropout=public_cfg["lora"]["dropout"],
                bias="none",
                target_modules=public_cfg["lora"]["target_modules"],
            ),
        )
        missing, unexpected = peft_backbone.load_state_dict(lora_state, strict=False)
        missing_lora = [k for k in missing if ".lora_" in k]
        if missing_lora or unexpected:
            raise ValueError(f"LoRA load mismatch: missing={missing_lora[:5]}, unexpected={unexpected[:5]}")
        lm.model = peft_backbone.merge_and_unload()
        lm.save_pretrained(output_dir, safe_serialization=True)
        processor = AutoProcessor.from_pretrained(src_base, min_pixels=4096, max_pixels=262144)
        processor.save_pretrained(output_dir)
        public_cfg.pop("lora")
        # Save TrieDecision metadata in triedecision_config.json without overwriting HF config.json
        (output_dir / "triedecision_config.json").write_text(
            json.dumps(public_cfg, indent=2) + "\n", encoding="utf-8"
        )
    else:
        save_file(lora_state, str(output_dir / "lora_adapter.safetensors"))
        (output_dir / "config.json").write_text(
            json.dumps(public_cfg, indent=2) + "\n", encoding="utf-8"
        )

    # Privacy sanity check: ensure no absolute local filesystem paths leaked into JSON configs
    for jf in output_dir.glob("*config.json"):
        txt = jf.read_text(encoding="utf-8")
        for forbidden in ("/mnt/", "/Users/", "/home/", "/root/"):
            if forbidden in txt:
                raise ValueError(f"Sanitization check failed: found local path {forbidden!r} in {jf.name}")

    print(
        f"Exported clean TrieDecision release to {output_dir} "
        f"(prompt_style={style}, lora_tensors={len(lora_state)}, head_tensors={len(head_state)}, merged={merge_lora})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sanitized public TrieDecision inference weights.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Input checkpoint.pt")
    parser.add_argument("--output", required=True, type=Path, help="Output release directory")
    parser.add_argument("--base-model-id", default="Qwen/Qwen3.5-4B", help="Public HF base model ID")
    parser.add_argument("--prompt-style", default=None, choices=["branch-local"])
    parser.add_argument("--merge-lora", action="store_true", help="Fuse LoRA into standalone HF weights")
    parser.add_argument("--local-base-model", default=None, help="Local base path used only during --merge-lora")
    args = parser.parse_args()
    export_release(
        args.checkpoint,
        args.output,
        base_model_id=args.base_model_id,
        prompt_style=args.prompt_style,
        merge_lora=args.merge_lora,
        local_base_model=args.local_base_model,
    )


if __name__ == "__main__":
    main()
