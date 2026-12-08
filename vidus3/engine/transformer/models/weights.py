"""Modified to support the official four-way Pro export on a single device."""

from __future__ import annotations

import json
import math
import mmap
import os
import warnings
from contextlib import contextmanager
from collections.abc import Collection
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
import torch


class ReadOnlyShard:
    """Read-only CPU source for inference. Never use its tensors as scratch space."""
    _types = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
              "I8": torch.int8, "I32": torch.int32, "I64": torch.int64, "U8": torch.uint8}

    def __init__(self, source, handle):
        self.keys = source.keys
        self.get_slice = source.get_slice
        self.filename = handle.name
        info = os.fstat(handle.fileno())
        self.identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        self.data = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        length = int.from_bytes(self.data[:8], "little")
        if not 0 < length <= min(len(self.data) - 8, 100_000_000):
            raise ValueError("Invalid safetensors header length")
        self.base = 8 + length
        self.header = json.loads(self.data[8:self.base])
        self.header.pop("__metadata__", None)
        if set(self.keys()) != set(self.header):
            raise ValueError("Inconsistent safetensors header")

    def get_tensor(self, name):
        view = self.get_slice(name)
        entry = self.header[name]
        shape = view.get_shape()
        dtype = self._types[view.get_dtype()]
        start, end = entry["data_offsets"]
        count = math.prod(shape)
        if (entry["shape"] != shape or entry["dtype"] != view.get_dtype()
                or not 0 <= start <= end <= len(self.data) - self.base
                or end - start != count * dtype.itemsize):
            raise ValueError(f"Invalid safetensors entry: {name}")
        if not count:
            return torch.empty(shape, device="cpu", dtype=dtype)
        # frombuffer retains the mapping for as long as its storage is used.
        # All mutable inference work is done on separate CUDA copies.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable.*", category=UserWarning)
            value = torch.frombuffer(self.data, dtype=dtype, count=count, offset=self.base + start).view(shape)
            if end - start >= 1 << 20:
                value._vidu_source = (self.filename, self.base + start, self.identity)
            return value


@contextmanager
def open_shard(path, *, readonly=False):
    # On Windows copy-on-write reserves the whole Pro model against the commit
    # limit, even on a streaming run. Validate with safetensors, then map read-only.
    if os.name == "nt" and readonly:
        try:
            reader = safe_open(str(path), framework="pt", device="cpu", backend="pread")
        except TypeError:  # Older safetensors in an existing host
            pass
        else:
            with reader as source, path.open("rb") as f:
                yield ReadOnlyShard(source, f)
            return
    with safe_open(str(path), framework="pt", device="cpu") as source:
        yield source


def local_partition(model, name, value, target):
    """Map packed TP4 projections without decoding, averaging or requantizing their scales."""
    from ..modules.quantized import W4A8Linear, GroupedW4A8Linear
    prefix, attr = name.rsplit(".", 1)
    module = model.get_submodule(prefix)
    if value.ndim != target.ndim + 1 or value.shape[0] != 4:
        raise ValueError(f"{name}: unexpected partition geometry {tuple(value.shape)}")
    if isinstance(module, nn.Linear) and prefix.endswith((".router.proj", ".router.gate")):
        axis = 0 if prefix.endswith(".proj") else 1
        result = torch.cat(value.unbind(0), dim=axis)
        if result.shape != target.shape:
            raise ValueError(f"{name}: router geometry is inconsistent")
        return result
    if not isinstance(module, (W4A8Linear, GroupedW4A8Linear)):
        raise ValueError(f"{name}: unsupported local tensor partition")
    if prefix.endswith((".x_qkv", ".a_qkv", ".c_qkv", ".linear_fc1")):
        partition = "column"
    elif prefix.endswith((".a_proj", ".c_proj", ".linear_fc2")):
        partition = "row"
    else:
        raise ValueError(f"{name}: unknown W4A8 partition")
    expected = list(target.shape)
    if partition == "column":
        axis = -1 if attr == "channel_scale" else -2
        n = expected[axis]
        expected[axis] = ((n + 511) // 512) * 128 if prefix.endswith(".linear_fc1") else n // 4
    elif attr != "channel_scale":
        per_rank = (module.in_features + 511) // 512 * 128
        expected[-1] = per_rank // {"weight":2, "group_scale":16, "inv_smooth":1}[attr]
    if tuple(value.shape[1:]) != tuple(expected) or attr not in module._buffers:
        raise ValueError(f"{name}: expected four partitions of shape {expected}, got {tuple(value.shape)}")
    module.local_tp = partition
    module._buffers[attr] = target.new_empty(value.shape)
    return value


def resolve_checkpoint(path: str | Path, subfolder: str | None = None) -> tuple[dict, Path]:
    root = Path(path).expanduser()
    folder = Path(subfolder or "")
    if folder.is_absolute() or ".." in folder.parts:
        raise ValueError("subfolder must be relative to the model directory")
    if root.is_file():
        if subfolder:
            raise ValueError("subfolder cannot be used with a checkpoint file")
        checkpoint = root
    else:
        if not root.is_dir():
            if (isinstance(path, Path) or root.is_absolute() or str(path).startswith(".")
                    or root.suffix in (".json", ".safetensors")):
                raise FileNotFoundError(root)
            root = Path(snapshot_download(
                repo_id=str(path),
                allow_patterns=[(folder / name).as_posix() for name in
                                ("config.json", "export_manifest.json", "model*.safetensors", "model.safetensors.index.json")],
            ))
        directory = root / folder
        index = directory / "model.safetensors.index.json"
        checkpoint = index if index.is_file() else directory / "model.safetensors"
    # Do not resolve Hub symlinks: config.json is beside the link, not the blob.
    config_path = checkpoint.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {config_path}")
    return config, checkpoint


def load_weights(model: nn.Module, path: Path, *, tp_rank: int = 0, tp_size: int = 1,
                 unused_checkpoint_keys: Collection[str] = ()) -> None:
    """Read shared tensors or this rank's leading-axis slice; never quantize or repack."""
    expected = model.state_dict()
    rank_keys = set()
    for prefix, module in model.named_modules():
        partition = getattr(module, "tp_partition", None)
        if partition is not None:
            rank_keys.update(f"{prefix}.{name}" for name in module.state_dict()
                             if not (partition == "column" and name == "inv_smooth"))
    if path.name.endswith(".safetensors.index.json"):
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        shards = {}
        for name, filename in weight_map.items():
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename: {filename!r}")
            shards.setdefault(path.parent / filename, []).append(name)
    else:
        shards = {path: None}
    state = {}
    for filename, names in shards.items():
        with open_shard(filename, readonly=tp_size == 1 and model.device.type == "cuda") as source:
            if names is not None and set(source.keys()) != set(names):
                raise ValueError(f"{filename}: shard keys do not match the HF index")
            for name in source.keys() if names is None else names:
                if name not in expected:
                    if name in unused_checkpoint_keys:
                        continue
                    raise ValueError(f"Unexpected weight: {name}")
                target = expected[name]
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                stored_shape = (tp_size, *target.shape) if name in rank_keys else tuple(target.shape)
                if shape != stored_shape and tp_size == 1 and getattr(model, "gemm_backend", None) == "w4a8":
                    value = local_partition(model, name, source.get_tensor(name), target)
                elif shape != stored_shape and tp_size == 1 and len(shape) == len(stored_shape) + 1 and shape[0] > 1:
                    value = _merge_tp_partitions(name, source.get_tensor(name), stored_shape)
                elif shape != stored_shape:
                    raise ValueError(f"{name}: expected stored shape {stored_shape}, got {shape}")
                elif name in rank_keys:
                    value = view[tp_rank]
                else:
                    value = source.get_tensor(name)
                if value.dtype != target.dtype:
                    raise ValueError(f"{name}: expected {target.dtype}, got {value.dtype}")
                state[name] = value
    model.load_state_dict(state, strict=True, assign=True)



def _merge_tp_partitions(name, tensor, target):
    """Rebuild a single-GPU tensor from an N-way tensor-parallel bf16 export (concat on the one split axis)."""
    import torch
    n, part, target = tensor.shape[0], tuple(tensor.shape[1:]), tuple(target)
    if len(part) != len(target):
        raise ValueError(f"{name}: rank mismatch {part} vs {target}")
    axes = [i for i in range(len(target))
            if part[i] * n == target[i] and all(part[j] == target[j] for j in range(len(target)) if j != i)]
    if len(axes) != 1:
        raise ValueError(f"{name}: cannot merge {n} partitions of {part} into {target} (axes={axes})")
    return torch.cat(list(tensor.unbind(0)), dim=axes[0]).contiguous()
