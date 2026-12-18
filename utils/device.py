from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VisibleGPU:
    index: int
    name: str
    free_bytes: int | None
    total_bytes: int | None


def list_gpus() -> list[VisibleGPU]:
    """List CUDA-visible devices in PyTorch's logical device order."""
    if not torch.cuda.is_available():
        print("No CUDA GPUs visible to PyTorch.")
        return []

    devices = []
    get_memory = getattr(torch.cuda, "mem_get_info", None)
    gib = 1024**3
    for index in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(index)
        free = None
        total = None
        if get_memory is not None:
            try:
                free, total = get_memory(index)
            except (RuntimeError, NotImplementedError, TypeError):
                total = torch.cuda.get_device_properties(index).total_memory
        else:
            total = torch.cuda.get_device_properties(index).total_memory
        devices.append(VisibleGPU(index, name, free, total))
        free_label = f"{free / gib:.2f} GB" if free is not None else "unavailable"
        total_label = f"{total / gib:.2f} GB" if total is not None else "unavailable"
        print(f"[GPU {index}] {name} | Free: {free_label} / Total: {total_label}")
    return devices


def select_device(specification: str, devices: list[VisibleGPU]) -> torch.device:
    if specification == "cpu":
        return torch.device("cpu")
    if specification == "auto":
        if not devices:
            return torch.device("cpu")
        if any(gpu.free_bytes is None for gpu in devices):
            print("CUDA free memory query incomplete. Auto selection uses cuda:0.")
            return torch.device("cuda:0")
        best = max(devices, key=lambda gpu: gpu.free_bytes)
        return torch.device("cuda", best.index)

    try:
        requested = torch.device(specification)
    except (RuntimeError, ValueError) as exc:
        raise ValueError("Expected --device auto, cpu, cuda, or cuda:<index>") from exc
    if requested.type != "cuda":
        raise ValueError("Expected --device auto, cpu, cuda, or cuda:<index>")
    index = requested.index if requested.index is not None else 0
    if index >= len(devices):
        raise ValueError(f"Requested cuda:{index}, but PyTorch sees {len(devices)} CUDA GPUs.")
    return torch.device("cuda", index)
