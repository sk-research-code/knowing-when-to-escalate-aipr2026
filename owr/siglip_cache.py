"""SigLIP external semantic router cache (spec 10.4, 10.5). Phase 6."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from owr import cache_io
from owr.cache_io import ROOT
from owr.ovcoco_split import EVAL_CLASSES

CACHE_DIR = ROOT / "cache" / "siglip"
WEIGHTS = ROOT / "weights/siglip_base"
REPO = "google/siglip-base-patch16-224"
COMMIT = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
CKPT_SHA256 = "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"
TEMPLATE = "a photo of a {}."
D_EMBED = 768


def load_model(device):
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(str(WEIGHTS), local_files_only=True).to(device).eval()
    proc = AutoProcessor.from_pretrained(str(WEIGHTS), local_files_only=True)
    return model, proc


def _embed(out) -> torch.Tensor:
    """L2-normalised pooled embedding. transformers 5.x returns a ModelOutput from
    get_*_features; SiglipModel.forward itself uses ``.pooler_output`` then normalises."""
    e = out.pooler_output if hasattr(out, "pooler_output") else out
    return e / e.norm(p=2, dim=-1, keepdim=True)


@torch.no_grad()
def text_embeddings(model, proc, device) -> torch.Tensor:
    """(65, 768) L2-normalised text embeddings, EVAL_CLASSES order. Computed once per run."""
    t = proc(text=[TEMPLATE.format(c) for c in EVAL_CLASSES], padding="max_length", return_tensors="pt").to(device)
    return _embed(model.get_text_features(**t))


@torch.no_grad()
def infer(model, pixel_values: torch.Tensor, text_emb: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Returns (sim_eval (65,), image_embed (768,)). Logit = scale * cos + bias, as SigLIP's own head
    (equality with SiglipModel.forward's logits_per_image is tested)."""
    e = _embed(model.get_image_features(pixel_values=pixel_values))
    logits = (e @ text_emb.T) * model.logit_scale.exp() + model.logit_bias
    return logits[0].float().cpu().numpy(), e[0].half().cpu().numpy()


def write_shard(path: Path, image_ids, sims, embeds) -> None:
    cache_io.atomic_savez(path, image_id=np.asarray(image_ids, np.int64),
                          sim_eval=np.stack(sims).astype(np.float32), image_embed=np.stack(embeds))


def shard_path(partition: str, i: int) -> Path:
    return CACHE_DIR / partition / f"shard_{i:04d}.npz"


def load_partition(partition: str, *, unseal: bool = False, keys=None):
    return cache_io.load_partition(CACHE_DIR, partition, unseal=unseal, keys=keys)
