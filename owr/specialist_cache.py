"""Specialist (RT-DETRv2-R50, 48 base classes) output cache (spec 20, 20.1)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from owr import cache_io
from owr.cache_io import ROOT

CACHE_DIR = ROOT / "cache" / "specialist"
UPSTREAM = ROOT / "third_party/rtdetr_upstream/rtdetrv2_pytorch"
CONFIG = ROOT / "configs/specialist_rtdetrv2_r50_ovcoco48.yml"
CHECKPOINT = ROOT / "runs/specialist/main/best.pth"
INPUT_HW = (640, 640)
N_QUERIES, N_LAYERS, N_CLASSES, D_MODEL = 300, 6, 48, 256
ARRAYS = ("final_boxes", "final_logits", "layer_boxes", "layer_logits", "layer_embeds",
          "enc_topk_embeds", "enc_topk_logits", "enc_pooled")


# --- model ----------------------------------------------------------------------------


def load_model(device):
    """Frozen specialist: best.pth, EMA weights, deploy mode. Returns (model, postprocessor, epoch)."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from src.core import YAMLConfig

    cwd = os.getcwd()
    os.chdir(UPSTREAM)  # upstream resolves its include paths relative to the cwd
    try:
        cfg = YAMLConfig(str(CONFIG))
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        cfg.model.load_state_dict(state["ema"]["module"])
        model = cfg.model.deploy().to(device).eval()
        post = cfg.postprocessor.to(device).eval()  # NOT .deploy(): that returns ONNX-style tuples
    finally:
        os.chdir(cwd)
    dec = model.decoder
    assert not dec.learn_query_content and dec.query_select_method == "default"
    assert dec.num_queries == N_QUERIES and dec.decoder.num_layers == N_LAYERS
    return model, post, int(state["last_epoch"])


def preprocess(image) -> torch.Tensor:
    """PIL image -> (3, 640, 640) float in [0, 1]: the upstream validation transform."""
    import torchvision.transforms.v2 as T

    return T.Compose([T.Resize(INPUT_HW), T.ToImage(), T.ToDtype(torch.float32, scale=True)])(image)


@torch.no_grad()
def forward_all(model, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """One forward pass keeping every decoder layer. Mirrors RTDETRTransformerv2.forward /
    _get_decoder_input / TransformerDecoder.forward (rtdetrv2_decoder.py) in eval mode."""
    from src.zoo.rtdetr.utils import inverse_sigmoid

    dec = model.decoder
    feats = model.encoder(model.backbone(x))  # 3 levels, (B, 256, H, W)
    pooled = torch.stack([torch.stack([f.mean((2, 3)), f.amax((2, 3))], 1) for f in feats], 1)  # (B, 3, 2, 256)

    memory, spatial_shapes = dec._get_encoder_input(feats)
    # Upstream masks only the copy used for query selection; the decoder gets the unmasked memory.
    output_memory = dec.enc_output(dec.valid_mask.to(memory.dtype) * memory)
    enc_logits = dec.enc_score_head(output_memory)
    enc_coord_unact = dec.enc_bbox_head(output_memory) + dec.anchors
    topk_memory, topk_logits, topk_coord_unact = dec._select_topk(output_memory, enc_logits, enc_coord_unact,
                                                                   dec.num_queries)
    target = topk_memory
    ref = F.sigmoid(topk_coord_unact)

    boxes, logits, embeds = [], [], []
    for i, layer in enumerate(dec.decoder.layers):
        target = layer(target, ref.unsqueeze(2), memory, spatial_shapes, None, None, dec.query_pos_head(ref))
        ref = F.sigmoid(dec.dec_bbox_head[i](target) + inverse_sigmoid(ref))
        boxes.append(ref)
        logits.append(dec.dec_score_head[i](target))
        embeds.append(target)
    return {"layer_boxes": torch.stack(boxes, 1), "layer_logits": torch.stack(logits, 1),
            "layer_embeds": torch.stack(embeds, 1), "enc_topk_embeds": topk_memory,
            "enc_topk_logits": topk_logits, "enc_pooled": pooled}


def to_pixels_xyxy(cxcywh: torch.Tensor, size_wh) -> torch.Tensor:
    w, h = size_wh
    cx, cy, bw, bh = cxcywh.unbind(-1)
    return torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], -1)


def postprocess(logits: np.ndarray, boxes_xyxy: np.ndarray, k: int = N_QUERIES):
    """Upstream RTDETRPostProcessor (focal-loss branch) on cached final outputs:
    top-k (query, class) pairs by sigmoid score. Returns (scores, labels 0..47, boxes)."""
    s = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    flat = s.reshape(-1)
    idx = np.argsort(-flat, kind="stable")[:k]
    q, c = np.divmod(idx, logits.shape[1])
    return flat[idx], c, boxes_xyxy[q]


# --- storage --------------------------------------------------------------------------


@dataclass
class ImageOut:
    image_id: int
    size_hw: tuple[int, int]
    arrays: dict[str, np.ndarray]


def infer_one(model, x: torch.Tensor, size_wh, image_id: int, device) -> ImageOut:
    out = {k: v[0] for k, v in forward_all(model, x[None].to(device)).items()}
    arr = {
        "final_boxes": to_pixels_xyxy(out["layer_boxes"][-1], size_wh).float().cpu().numpy(),
        "final_logits": out["layer_logits"][-1].float().cpu().numpy(),
    }
    for k in ("layer_boxes", "layer_logits", "layer_embeds", "enc_topk_embeds", "enc_topk_logits", "enc_pooled"):
        arr[k] = out[k].half().cpu().numpy()
    w, h = size_wh
    return ImageOut(image_id, (h, w), arr)


def write_shard(path: Path, outs: list[ImageOut]) -> None:
    cache_io.atomic_savez(path,
                          image_id=np.array([o.image_id for o in outs], dtype=np.int64),
                          size_hw=np.array([o.size_hw for o in outs], dtype=np.int32),
                          **{k: np.stack([o.arrays[k] for o in outs]) for k in ARRAYS})


def shard_path(partition: str, i: int) -> Path:
    return CACHE_DIR / partition / f"shard_{i:04d}.npz"


# --- novelty reference bank (spec 11-D, 20.1) ------------------------------------------

BANK_DIR = ROOT / "cache" / "specialist_bank"
BANK_TOPK = 10  # "top-10 objectness queries" (spec 20.1)
BANK_ARRAYS = ("enc_pooled", "top_embeds", "top_scores", "top_labels")


def bank_record(out: ImageOut) -> dict[str, np.ndarray]:
    """Reduce one image to what the Specialist-train reference bank stores: pooled encoder
    features plus the final-layer embeddings of the BANK_TOPK queries with the highest max
    class score (RT-DETR has no separate objectness head; max class score plays that role)."""
    qmax = 1.0 / (1.0 + np.exp(-out.arrays["final_logits"].astype(np.float64)))
    top = np.argsort(-qmax.max(1), kind="stable")[:BANK_TOPK]
    return {"enc_pooled": out.arrays["enc_pooled"],
            "top_embeds": out.arrays["layer_embeds"][-1][top],
            "top_scores": qmax.max(1)[top].astype(np.float32),
            "top_labels": qmax.argmax(1)[top].astype(np.int16)}


def bank_shard_path(i: int) -> Path:
    return BANK_DIR / f"shard_{i:04d}.npz"


def write_bank_shard(path: Path, image_ids, records: list[dict]) -> None:
    cache_io.atomic_savez(path, image_id=np.asarray(image_ids, np.int64),
                          **{k: np.stack([r[k] for r in records]) for k in BANK_ARRAYS})


def load_bank() -> dict[str, np.ndarray]:
    """The whole Specialist-train bank, checksum-verified (it is not a routing partition)."""
    return cache_io.load_partition(BANK_DIR.parent, BANK_DIR.name)


def load_partition(partition: str, *, unseal: bool = False, keys: tuple[str, ...] | None = None):
    """``keys`` e.g. ("image_id", "final_boxes", "final_logits") skips the big embeddings."""
    return cache_io.load_partition(CACHE_DIR, partition, unseal=unseal, keys=keys)
