#!/usr/bin/env python3
"""Deterministic KTEDGE01 weight exporter for pinned NVIDIA Kumo-Tabular-Small checkpoints.

Produces two compile-time-static artifacts (zero calibration data, zero 4-bit):
  - clf (variant 1): small/classifier.pt (~29.1 MB)
  - reg (variant 2): small/regressor.pt  (~31.1 MB)

Also writes worker/generated/artifact-kumo-{clf,reg}.json and verifies every
tensor from the checkpoint is accounted for.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "model/lock-kumo.json").read_text())

MAGIC = b"KTEDGE01"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_checkpoint(kind: str) -> Path:
    entry = LOCK["models"][kind]
    p = Path(
        hf_hub_download(
            LOCK["repo"],
            filename=entry["file"],
            revision=LOCK["revision"],
        )
    )
    actual = sha256_file(p)
    if actual != entry["sha256"]:
        raise RuntimeError(
            f"{kind}/{entry['file']}: sha256 mismatch {actual} != {entry['sha256']}"
        )
    return p


class Writer:
    def __init__(self, f):
        self.f = f
        self.pos = 0

    def align16(self):
        pad = (16 - (self.pos % 16)) % 16
        if pad:
            self.f.write(b"\x00" * pad)
            self.pos += pad

    def write_bytes(self, b: bytes):
        self.f.write(b)
        self.pos += len(b)

    def write_f32(self, t: torch.Tensor):
        self.align16()
        a = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
        assert np.isfinite(a).all(), "Non-finite FP32 parameter"
        self.write_bytes(a.tobytes())

    def write_f16(self, t: torch.Tensor):
        self.align16()
        a = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f2")
        assert np.isfinite(a).all(), "FP16 overflow"
        self.write_bytes(a.tobytes())

    def write_q8_g64(self, t: torch.Tensor):
        self.align16()
        w = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float64)
        n, m = w.shape
        assert m % 64 == 0, f"Q8_G64 requires width multiple of 64, got {m}"
        ng = m // 64
        wg = w.reshape(n, ng, 64)
        scale = np.max(np.abs(wg), axis=-1, keepdims=True) / 127.0
        safe = np.where(scale > 0, scale, 1.0)
        q = np.clip(np.rint(wg / safe), -127, 127)
        den = np.sum(q * q, axis=-1, keepdims=True)
        num = np.sum(wg * q, axis=-1, keepdims=True)
        scale = np.divide(num, den, out=scale.copy(), where=den > 0)
        scales_f16 = np.ascontiguousarray(scale.reshape(n, ng), dtype="<f2")
        assert np.isfinite(scales_f16).all(), "Q8_G64 scale FP16 overflow"
        q_i8 = np.ascontiguousarray(q.astype(np.int8))
        self.write_bytes(scales_f16.tobytes())
        self.align16()
        self.write_bytes(q_i8.tobytes())


def write_transformer_block(
    w: Writer,
    sd: dict[str, torch.Tensor],
    prefix: str,
    has_head_scale: bool,
    has_gate: bool,
    used: set[str],
):
    def get(suffix: str) -> torch.Tensor:
        k = f"{prefix}.{suffix}"
        used.add(k)
        return sd[k]

    w.write_f32(get("query_norm.weight"))
    w.write_f32(get("key_value_norm.weight"))
    w.write_q8_g64(get("attn.qkv_lin.weight"))
    w.write_f32(get("attn.qkv_lin.bias"))
    if has_head_scale:
        w.write_f32(get("attn.sdpa.query_scaling.head_scale"))
    if has_gate:
        w.write_f16(get("attn.sdpa.query_scaling.gate.0.weight"))
        w.write_f32(get("attn.sdpa.query_scaling.gate.0.bias"))
        w.write_f16(get("attn.sdpa.query_scaling.gate.2.weight"))
        w.write_f32(get("attn.sdpa.query_scaling.gate.2.bias"))
    w.write_q8_g64(get("attn.out_lin.weight"))
    w.write_f32(get("attn.out_lin.bias"))
    w.write_f32(get("mlp.0.weight"))
    w.write_q8_g64(get("mlp.1.weight"))
    w.write_f32(get("mlp.1.bias"))
    w.write_q8_g64(get("mlp.3.weight"))
    w.write_f32(get("mlp.3.bias"))


def pack_variant(kind: str) -> dict:
    entry = LOCK["models"][kind]
    ckpt_path = ensure_checkpoint(kind)
    sd: dict[str, torch.Tensor] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    used: set[str] = set()

    def get(k: str) -> torch.Tensor:
        used.add(k)
        return sd[k]

    out_dir = ROOT / ".cache/artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / entry["artifact"]

    with tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as tf:
        tmp_path = Path(tf.name)
        w = Writer(tf)
        # 16-byte header
        w.write_bytes(MAGIC + struct.pack("<II", entry["variant_id"], 0))

        # 1. CellEmbedding + readout + row y injection
        w.write_f32(get("row_embedding.cell_embedding.num_freq"))
        w.write_f32(get("row_embedding.cell_embedding.cat_freq"))
        w.write_f16(get("row_embedding.cell_embedding.num_lin.weight"))
        w.write_f32(get("row_embedding.cell_embedding.num_lin.bias"))
        w.write_f16(get("row_embedding.cell_embedding.cat_lin.weight"))
        w.write_f32(get("row_embedding.cell_embedding.cat_lin.bias"))
        w.write_f16(get("row_embedding.cell_embedding.nan_lin.weight"))
        w.write_f16(get("row_embedding.readout_token"))
        if kind == "clf":
            w.write_f16(get("row_embedding.y_emb.weight"))
        else:
            w.write_f16(get("row_embedding.y_lin.weight"))

        # 2. RowEmbedding 4 layers
        for i in range(4):
            w.write_f16(get(f"row_embedding.col_blocks.{i}.inducing_points"))
            write_transformer_block(
                w, sd, f"row_embedding.col_blocks.{i}.inducing_block", True, False, used
            )
            write_transformer_block(
                w, sd, f"row_embedding.col_blocks.{i}.output_block", False, False, used
            )
            write_transformer_block(
                w, sd, f"row_embedding.row_blocks.{i}", True, True, used
            )
            # Mark RoPE inv_freq buffers as accounted for (computed analytically in Rust)
            used.add(f"row_embedding.row_blocks.{i}.attn.query_transform.0.inv_freq")
            used.add(f"row_embedding.row_blocks.{i}.attn.key_transform.0.inv_freq")

        w.write_f32(get("row_embedding.norm.weight"))

        # 3. ICLBlock
        if kind == "clf":
            w.write_f16(get("icl_block.y_emb.weight"))
        else:
            w.write_f16(get("icl_block.y_lin.weight"))

        for i in range(12):
            write_transformer_block(w, sd, f"icl_block.layers.{i}", True, False, used)

        w.write_f32(get("icl_block.norm.weight"))
        w.write_f16(get("icl_block.head.0.weight"))
        w.write_f32(get("icl_block.head.0.bias"))
        w.write_f16(get("icl_block.head.2.weight"))
        w.write_f32(get("icl_block.head.2.bias"))
        w.align16()
        total_bytes = w.pos

    unused = sorted(set(sd.keys()) - used)
    if unused:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Unpacked tensors in {kind}: {unused}")

    tmp_path.replace(out_path)
    digest = sha256_file(out_path)
    meta = {
        "format": "KTEDGE01",
        "variant": kind,
        "variant_id": entry["variant_id"],
        "task": entry["task"],
        "out_channels": entry["out_channels"],
        "key": entry["artifact"],
        "bytes": total_bytes,
        "sha256": digest,
        "source_repo": LOCK["repo"],
        "source_revision": LOCK["revision"],
        "source_file": entry["file"],
        "source_sha256": entry["sha256"],
    }
    gen_dir = ROOT / "worker/generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    meta_path = gen_dir / f"artifact-kumo-{kind}.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Packed {kind}: {out_path} ({total_bytes:,} B = {total_bytes / 1e6:.2f} MB, sha256={digest[:16]}...)")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["clf", "reg", "all"], default="all")
    args = parser.parse_args()
    variants = ["clf", "reg"] if args.variant == "all" else [args.variant]
    for v in variants:
        pack_variant(v)


if __name__ == "__main__":
    main()
