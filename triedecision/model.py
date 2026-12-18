"""TrieDecision model definition and public checkpoint loader."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .encoder import TrieDecisionEncoder
from .head import CandidateSetHead
from .prompt import PromptBuilder


class TrieDecisionModel(nn.Module):
    """Complete TrieDecision architecture: TrieDecisionEncoder + FP32 CandidateSetHead."""

    def __init__(
        self,
        backbone: nn.Module,
        head: CandidateSetHead,
        *,
        token_budget: int = 32768,
        candidate_batch: int = 256,
        mlp_tile: int = 4096,
    ) -> None:
        super().__init__()
        self.encoder = TrieDecisionEncoder(
            backbone,
            token_budget=token_budget,
            candidate_batch=candidate_batch,
            mlp_tile=mlp_tile,
        )
        self.head = head.float()

    def forward(self, trees: list[dict[str, Any]]) -> torch.Tensor:
        hidden, counts = self.encoder(trees)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.head(hidden.float(), counts).flatten().float()


def load_model(
    model_dir: str | Path,
    *,
    base_model: str | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[TrieDecisionModel, PromptBuilder, dict[str, Any]]:
    """Load a published TrieDecision release directory for inference.

    Expected files inside ``model_dir``:
      - ``config.json``
      - ``scoring_head.safetensors``
      - ``lora_adapter.safetensors`` (for lightweight adapter release)
        OR standalone Hugging Face model weights when ``merged=True`` in ``config.json``.
    """
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    model_path = Path(model_dir)
    if not model_path.exists():
        from huggingface_hub import snapshot_download

        model_path = Path(snapshot_download(repo_id=str(model_dir)))
    cfg_file = model_path / "triedecision_config.json"
    if not cfg_file.exists():
        cfg_file = model_path / "config.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    merged = bool(cfg.get("merged", False))
    backbone_source = str(model_path) if merged else (base_model or cfg["base_model"])

    lm = Qwen3_5ForConditionalGeneration.from_pretrained(
        backbone_source,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    backbone = lm.model
    processor = AutoProcessor.from_pretrained(
        backbone_source,
        min_pixels=cfg.get("min_pixels", 4096),
        max_pixels=cfg.get("max_pixels", 262144),
    )
    processor.tokenizer.pad_token = processor.tokenizer.pad_token or processor.tokenizer.eos_token

    if not merged:
        lora_cfg = cfg["lora"]
        backbone = get_peft_model(
            backbone,
            LoraConfig(
                r=lora_cfg["r"],
                lora_alpha=lora_cfg["alpha"],
                lora_dropout=lora_cfg.get("dropout", 0.0),
                bias="none",
                target_modules=lora_cfg["target_modules"],
            ),
        )
        lora_state = load_file(str(model_path / "lora_adapter.safetensors"), device="cpu")
        missing, unexpected = backbone.load_state_dict(lora_state, strict=False)
        missing_lora = [k for k in missing if ".lora_" in k]
        if missing_lora or unexpected:
            raise ValueError(
                f"LoRA state mismatch: missing={missing_lora[:5]}, unexpected={unexpected[:5]}"
            )

    head_cfg = cfg["head"]
    hidden_size = lm.config.text_config.hidden_size
    head = CandidateSetHead(
        hidden_size=hidden_size,
        width=head_cfg["width"],
        heads=head_cfg["heads"],
        layers=head_cfg["layers"],
    ).float()
    head_state = load_file(str(model_path / "scoring_head.safetensors"), device="cpu")
    head.load_state_dict(head_state, strict=True)

    model = TrieDecisionModel(
        backbone=backbone,
        head=head,
        token_budget=cfg.get("token_budget", 32768),
        candidate_batch=cfg.get("candidate_batch", 256),
        mlp_tile=cfg.get("mlp_tile", 4096),
    )
    model.to(device=device)
    model.head.float()
    model.eval()

    prompt = PromptBuilder(
        processor,
        max_length=cfg.get("max_length", 49152),
        style=cfg.get("prompt_style", "branch-local"),
    )
    return model, prompt, cfg
