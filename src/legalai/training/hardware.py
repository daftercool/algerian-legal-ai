"""Hardware detection + feasibility gate so expensive training never starts blindly."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from ..exceptions import HardwareError


@dataclass
class HardwareInfo:
    cuda: bool
    gpu_name: str | None
    vram_gb: float
    ram_gb: float
    cpu_count: int
    bitsandbytes: bool


def detect_hardware() -> HardwareInfo:
    import torch
    cuda = torch.cuda.is_available()
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9 if cuda else 0.0
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError):
        ram = 0.0
    try:
        import bitsandbytes  # noqa: F401
        bnb = cuda
    except Exception:
        bnb = False
    return HardwareInfo(cuda, torch.cuda.get_device_name(0) if cuda else None, round(vram, 1), round(ram, 1),
                        os.cpu_count() or 1, bnb)


def estimate_params_b(model_name: str) -> float | None:
    """Crude size guess from the name (e.g. '...-0.5B-...', '7b'). None if unknown."""
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", model_name.replace("-", " ").replace("_", " "))
    return float(m.group(1)) if m else None


def check_feasible(mode: str, base_model: str, hw: HardwareInfo, *, allow_cpu: bool = False,
                   params_b: float | None = None) -> list[str]:
    """Return warnings; raise HardwareError if the requested mode cannot work. Rules of thumb, not guarantees."""
    warnings: list[str] = []
    p = params_b if params_b is not None else estimate_params_b(base_model)
    if mode == "qlora":
        if not hw.cuda or not hw.bitsandbytes:
            raise HardwareError("QLoRA needs a CUDA GPU with bitsandbytes. Use mode=lora on CPU, or run on a GPU box.")
        if p and hw.vram_gb < 0.7 * p + 3:
            raise HardwareError(f"~{0.7 * p + 3:.0f} GB VRAM suggested for QLoRA on a {p}B model; found {hw.vram_gb} GB")
    elif mode == "lora":
        if not hw.cuda:
            if not allow_cpu:
                raise HardwareError("No GPU detected. LoRA on CPU is only sensible for tiny models; pass --allow-cpu to force.")
            if p and p > 1.0:
                raise HardwareError(f"{p}B model on CPU is impractical; use a GPU.")
            warnings.append("Training on CPU: expect very slow steps.")
        elif p and hw.vram_gb < 2.2 * p + 2:
            raise HardwareError(f"~{2.2 * p + 2:.0f} GB VRAM suggested for fp16 LoRA on a {p}B model; found {hw.vram_gb} GB")
    elif mode == "full":
        if not hw.cuda:
            raise HardwareError("Full fine-tuning requires a GPU.")
        if p and hw.vram_gb < 16 * p + 4:
            raise HardwareError(f"Full FT needs ~{16 * p + 4:.0f} GB VRAM for a {p}B model (AdamW); found {hw.vram_gb} GB")
    else:
        raise HardwareError(f"Unknown mode {mode}")
    return warnings


def hardware_dict(hw: HardwareInfo) -> dict:
    return asdict(hw)
