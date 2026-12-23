"""LoRA / QLoRA / full SFT with TRL + PEFT + MLflow. Hardware-gated; `--dry-run` never loads a model.

  python -m legalai.training.train_sft --config configs/lora.yaml --dry-run
  python -m legalai.training.train_sft --config configs/qlora.yaml          # GPU only
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from ..config import PROJECT_ROOT
from ..logging_utils import get_logger
from .formatter import load_sft_rows, to_text_rows
from .hardware import check_feasible, detect_hardware, hardware_dict

log = get_logger(__name__)


class LoraCfg(BaseModel):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str | list[str] = "all-linear"


class TrainConfig(BaseModel):
    mode: Literal["lora", "qlora", "full"] = "lora"
    base_model: str
    train_file: str
    val_file: str | None = None
    output_dir: str = "models/run"
    seed: int = 42
    max_length: int = 1024
    epochs: float = 3
    learning_rate: float = 2e-4
    per_device_batch_size: int = 4
    grad_accum: int = 4
    lora: LoraCfg = LoraCfg()
    eval_steps: int = 25
    save_steps: int = 25
    max_steps: int = -1                 # >0 overrides epochs (used by smoke tests)
    mlflow_experiment: str = "algerian-legal-ai"


def _abs(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str) -> TrainConfig:
    return TrainConfig.model_validate(yaml.safe_load(open(path, encoding="utf-8")))


def set_seed(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)  # noqa: E702
    from transformers import set_seed as hf_seed
    hf_seed(seed)


def run(cfg: TrainConfig, *, dry_run: bool = False, allow_cpu: bool = False, model=None, tokenizer=None) -> dict:
    hw = detect_hardware()
    warnings = check_feasible(cfg.mode, cfg.base_model, hw, allow_cpu=allow_cpu,
                              params_b=0.0 if model is not None else None)
    out_dir = _abs(cfg.output_dir)
    train_rows = load_sft_rows(_abs(cfg.train_file))
    val_rows = load_sft_rows(_abs(cfg.val_file)) if cfg.val_file and _abs(cfg.val_file).exists() else []
    plan = {"config": cfg.model_dump(), "hardware": hardware_dict(hw), "warnings": warnings,
            "n_train": len(train_rows), "n_val": len(val_rows)}
    if dry_run:
        log.info("DRY RUN OK:\n%s", json.dumps(plan, indent=2, default=str))
        return plan

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg.seed)
    tok = tokenizer or AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if model is None:
        kwargs = {}
        if cfg.mode == "qlora":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        elif hw.cuda:
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)

    peft_cfg = None if cfg.mode == "full" else LoraConfig(
        r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules, task_type="CAUSAL_LM")

    train_ds = Dataset.from_list(to_text_rows(train_rows, tok))
    eval_ds = Dataset.from_list(to_text_rows(val_rows, tok)) if val_rows else None

    # MLflow 3.x deprecates the file store -> default to a local SQLite backend.
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    os.environ["MLFLOW_EXPERIMENT_NAME"] = cfg.mlflow_experiment
    # Gradient checkpointing saves memory for qlora/full on GPU; flag was renamed in transformers 5.
    ckpt_on = bool(hw.cuda and cfg.mode in ("qlora", "full"))
    ckpt_kw = ({"activation_checkpointing": ckpt_on} if "activation_checkpointing" in SFTConfig.__dataclass_fields__
               else {"gradient_checkpointing": ckpt_on})
    args = SFTConfig(
        output_dir=str(out_dir), num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate, per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size, gradient_accumulation_steps=cfg.grad_accum,
        eval_strategy="steps" if eval_ds is not None else "no", eval_steps=cfg.eval_steps,
        save_strategy="steps", save_steps=cfg.save_steps, save_total_limit=2, logging_steps=5, seed=cfg.seed,
        report_to=["mlflow"], dataset_text_field="text", max_length=cfg.max_length,
        bf16=hw.cuda and torch.cuda.is_bf16_supported(), fp16=hw.cuda and not torch.cuda.is_bf16_supported(),
        use_cpu=not hw.cuda, **ckpt_kw,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tok, peft_config=peft_cfg)
    result = trainer.train()
    trainer.save_model(str(out_dir / "final"))
    tok.save_pretrained(str(out_dir / "final"))
    plan["train_metrics"] = {k: float(v) for k, v in result.metrics.items() if isinstance(v, (int, float))}
    plan["versions"] = _versions()
    (out_dir / "run_manifest.json").write_text(json.dumps(plan, indent=2, default=str))
    return plan


def _versions() -> dict:
    import peft, torch, transformers, trl  # noqa: E401
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "trl": trl.__version__}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), dry_run=a.dry_run, allow_cpu=a.allow_cpu)


if __name__ == "__main__":
    main()
