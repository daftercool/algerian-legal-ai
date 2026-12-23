"""Smoke test: exercises the real TRL+PEFT+MLflow path on a tiny RANDOM model (no downloads).

This verifies library/API compatibility only. It says NOTHING about model quality.
"""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("mlflow")

from legalai.exceptions import HardwareError  # noqa: E402
from legalai.training.hardware import HardwareInfo, check_feasible  # noqa: E402
from legalai.training.train_sft import TrainConfig, run  # noqa: E402

TEXTS = [
    {"instruction": "Quelle est la durée maximale ?", "context": "Article 4 : quatre heures.", "response": "Quatre heures [1].", "language": "fr"},
    {"instruction": "What is the fee?", "context": "Article 3: 1000 units.", "response": "1000 units [1].", "language": "en"},
    {"instruction": "Capital of France?", "context": "Article 3: 1000 units.", "response": "x", "answerable": False, "language": "en"},
] * 4


def _tiny_model_and_tokenizer(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel()
    corpus = [json.dumps(r) for r in TEXTS] + ["### System: ### User: ### Assistant: SOURCES: QUESTION:"]
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", "<pad>", "<eos>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    cfg = LlamaConfig(vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256)
    return LlamaForCausalLM(cfg), tok


def test_lora_two_steps_on_tiny_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    data = tmp_path / "sft.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in TEXTS), encoding="utf-8")
    cfg = TrainConfig(mode="lora", base_model="tiny-random", train_file=str(data), val_file=str(data),
                      output_dir=str(tmp_path / "out"), max_steps=2, per_device_batch_size=2, grad_accum=1,
                      eval_steps=1, save_steps=2, max_length=128)
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    plan = run(cfg, allow_cpu=True, model=model, tokenizer=tok)
    assert (tmp_path / "out" / "final").exists()
    assert (tmp_path / "out" / "run_manifest.json").exists()
    assert "train_loss" in plan["train_metrics"]


def test_dry_run_loads_no_model(tmp_path):
    data = tmp_path / "sft.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in TEXTS), encoding="utf-8")
    cfg = TrainConfig(mode="lora", base_model="Qwen/Qwen2.5-0.5B-Instruct", train_file=str(data), output_dir=str(tmp_path))
    plan = run(cfg, dry_run=True, allow_cpu=True)
    assert plan["n_train"] == len(TEXTS)


def test_hardware_gate_blocks_expensive_modes():
    cpu = HardwareInfo(cuda=False, gpu_name=None, vram_gb=0, ram_gb=8, cpu_count=2, bitsandbytes=False)
    with pytest.raises(HardwareError):
        check_feasible("qlora", "Qwen/Qwen2.5-7B", cpu)
    with pytest.raises(HardwareError):
        check_feasible("full", "Qwen/Qwen2.5-0.5B", cpu)
    with pytest.raises(HardwareError):
        check_feasible("lora", "Qwen/Qwen2.5-0.5B", cpu)  # no --allow-cpu
    small_gpu = HardwareInfo(cuda=True, gpu_name="T4", vram_gb=16, ram_gb=32, cpu_count=8, bitsandbytes=True)
    with pytest.raises(HardwareError):
        check_feasible("full", "Qwen/Qwen2.5-7B", small_gpu)
    assert check_feasible("qlora", "Qwen/Qwen2.5-7B", small_gpu) == []
