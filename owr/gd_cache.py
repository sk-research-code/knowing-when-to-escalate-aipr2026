"""Grounding DINO-T output cache (spec 20): run once, read everywhere."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from owr import cache_io
from owr.cache_io import PARTITIONS, ROOT, SEALED, SHARD, sha256_file, shard_ids  # noqa: F401 (re-exported)
from owr.gd_prompt import GD_WEIGHTS, GDPrompt, class_scores

CACHE_DIR = ROOT / "cache" / "gd"
KEEP = 300
CKPT_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"


# --- selection ------------------------------------------------------------------------


def select_queries(scores: torch.Tensor, keep: int = KEEP) -> torch.Tensor:
    """Indices of the ``keep`` queries with the highest max class score, best first.
    ``scores``: (Q, K)."""
    return scores.max(1).values.topk(keep).indices


def official_top_pairs(scores: np.ndarray, boxes: np.ndarray, k: int = KEEP):
    """Official GroundingDINO COCO-eval selection: top-k (query, class) pairs by score.

    Returns (scores (k,), labels (k,) class index, boxes (k, 4)). ``scores`` is (Q, K).
    """
    flat = scores.reshape(-1)
    idx = np.argpartition(-flat, k - 1)[:k]
    idx = idx[np.argsort(-flat[idx], kind="stable")]
    q, c = np.divmod(idx, scores.shape[1])
    return flat[idx], c, boxes[q]


# --- inference ------------------------------------------------------------------------


@dataclass
class ImageOut:
    image_id: int
    size_hw: tuple[int, int]
    query_idx: np.ndarray  # (KEEP,) int16
    boxes: np.ndarray  # (KEEP, 4) float32 xyxy pixels
    scores: np.ndarray  # (KEEP, 65) float32


def preprocess(processor, prompt: GDPrompt, image):
    """CPU side, safe to run on a prefetch thread. Returns (encoding, (w, h))."""
    enc = processor(images=image, text=prompt.text, return_tensors="pt")
    if tuple(enc["input_ids"][0].tolist()) != prompt.input_ids:
        raise RuntimeError("processor produced different token ids than the mapped prompt")
    return enc, image.size


@torch.no_grad()
def infer_encoded(model, prompt: GDPrompt, enc, size_wh, image_id: int, device) -> ImageOut:
    out = model(**enc.to(device))
    scores = class_scores(out.logits[0], prompt)  # (900, 65)
    q = select_queries(scores)
    w, h = size_wh
    cx, cy, bw, bh = out.pred_boxes[0, q].unbind(-1)
    boxes = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], -1)
    return ImageOut(image_id, (h, w), q.cpu().numpy().astype(np.int16),
                    boxes.float().cpu().numpy(), scores[q].float().cpu().numpy())


def infer_one(model, processor, prompt: GDPrompt, image, image_id: int, device) -> ImageOut:
    enc, size = preprocess(processor, prompt, image)
    return infer_encoded(model, prompt, enc, size, image_id, device)


def load_model(device):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    proc = AutoProcessor.from_pretrained(str(GD_WEIGHTS), local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(str(GD_WEIGHTS), local_files_only=True)
    return model.to(device).eval(), proc


# --- storage --------------------------------------------------------------------------


def write_shard(path: Path, outs: list[ImageOut]) -> None:
    cache_io.atomic_savez(path,
                          image_id=np.array([o.image_id for o in outs], dtype=np.int64),
                          size_hw=np.array([o.size_hw for o in outs], dtype=np.int32),
                          query_idx=np.stack([o.query_idx for o in outs]),
                          boxes=np.stack([o.boxes for o in outs]),
                          scores=np.stack([o.scores for o in outs]))


def shard_path(partition: str, i: int) -> Path:
    return CACHE_DIR / partition / f"shard_{i:04d}.npz"


def load_partition(partition: str, *, unseal: bool = False) -> dict[str, np.ndarray]:
    return cache_io.load_partition(CACHE_DIR, partition, unseal=unseal)
