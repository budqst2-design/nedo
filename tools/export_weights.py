# Copyright 2026 budqst
# SPDX-License-Identifier: Apache-2.0
"""Inspect and export NeDO PyTorch checkpoints to portable binary weight files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

# Binary tensor alignment in bytes for GPU storage buffer and SIMD friendly loads.
TENSOR_ALIGNMENT_BYTES = 64

# Manifest schema identifier written alongside every exported weight binary.
MANIFEST_FORMAT_VERSION = "nedo_weights_v1"


def align_up(value: int, alignment: int) -> int:
    """Rounds `value` up to the next multiple of `alignment`."""
    remainder = value % alignment
    return value if remainder == 0 else value + (alignment - remainder)


def load_nedo_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Loads a NeDO checkpoint on CPU using safe weights-only deserialization."""
    import torch

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "network" not in payload:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain a 'network' state dict.")
    return payload


def extract_network_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Extracts plain JSON-serializable network hyperparameters from a checkpoint."""
    raw_cfg = payload.get("config", {})
    if isinstance(raw_cfg, dict) and "network" in raw_cfg:
        raw_cfg = raw_cfg["network"]
    if hasattr(raw_cfg, "__dict__") and not isinstance(raw_cfg, dict):
        raw_cfg = dict(vars(raw_cfg))
    if not isinstance(raw_cfg, dict):
        return {}
    return {
        str(k): (v if isinstance(v, (int, float, str, bool)) else str(v))
        for k, v in raw_cfg.items()
    }


def inspect_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Returns parameter counts, network config, and tensor metadata without writing files."""
    payload = load_nedo_checkpoint(checkpoint_path)
    state_dict = payload["network"]
    total_params = 0
    tensors: list[dict[str, Any]] = []
    for name, tensor in state_dict.items():
        shape = [int(dim) for dim in tensor.shape]
        numel = int(tensor.numel())
        total_params += numel
        tensors.append({
            "name": str(name),
            "shape": shape,
            "numel": numel,
            "source_dtype": str(tensor.dtype).replace("torch.", ""),
        })
    return {
        "source": checkpoint_path.name,
        "network_config": extract_network_config(payload),
        "total_parameters": total_params,
        "tensors": tensors,
    }


def export_checkpoint(checkpoint_path: Path, output_dir: Path, dtype_name: str) -> tuple[Path, Path]:
    """Exports checkpoint tensors into an aligned little-endian binary blob and JSON manifest."""
    import numpy as np

    np_dtype = np.dtype("<f2" if dtype_name == "float16" else "<f4")
    payload = load_nedo_checkpoint(checkpoint_path)
    state_dict = payload["network"]

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = checkpoint_path.stem
    bin_path = output_dir / f"{stem}.weights.bin"
    manifest_path = output_dir / f"{stem}.manifest.json"

    cursor = 0
    total_params = 0
    descriptors: list[dict[str, Any]] = []
    chunks: list[bytes] = []

    for name, tensor in state_dict.items():
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np_dtype)
        raw_bytes = arr.tobytes(order="C")
        padded_offset = align_up(cursor, TENSOR_ALIGNMENT_BYTES)
        if padded_offset > cursor:
            chunks.append(b"\x00" * (padded_offset - cursor))
        chunks.append(raw_bytes)
        cursor = padded_offset + len(raw_bytes)
        total_params += int(arr.size)
        descriptors.append({
            "name": str(name),
            "shape": [int(dim) for dim in arr.shape],
            "numel": int(arr.size),
            "dtype": dtype_name,
            "byte_offset": padded_offset,
            "byte_length": len(raw_bytes),
        })

    blob = b"".join(chunks)
    bin_path.write_bytes(blob)
    sha256 = hashlib.sha256(blob).hexdigest()

    manifest = {
        "format": MANIFEST_FORMAT_VERSION,
        "source_checkpoint": checkpoint_path.name,
        "weights_file": bin_path.name,
        "weights_sha256": sha256,
        "total_bytes": len(blob),
        "tensor_alignment_bytes": TENSOR_ALIGNMENT_BYTES,
        "dtype": dtype_name,
        "total_parameters": total_params,
        "network_config": extract_network_config(payload),
        "tensors": descriptors,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return bin_path, manifest_path


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments for inspecting or exporting NeDO checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to a NeDO .pt checkpoint file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/exported_weights"),
        help="Directory for generated .weights.bin and .manifest.json files.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Output floating-point storage type (default: float32).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Print checkpoint summary JSON without writing output files.",
    )
    return parser.parse_args()


def main() -> int:
    """Runs checkpoint inspection or portable binary weight export."""
    args = parse_args()
    if args.inspect_only:
        summary = inspect_checkpoint(args.checkpoint)
        print(json.dumps(summary, indent=2))
        return 0

    bin_path, manifest_path = export_checkpoint(args.checkpoint, args.output_dir, args.dtype)
    print(f"Exported weights:  {bin_path}")
    print(f"Exported manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
