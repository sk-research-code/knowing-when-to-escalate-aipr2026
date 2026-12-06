# Reproduction

Run the commands below from the repository root to rerun the GPU experiments. Retraining can change the selected checkpoint and the results. For tables and figures from the saved report, see the [README quick start](README.md#start-here).

## 1. Environment and tests

The experiment environment uses Python 3.10 and PyTorch 2.6.0 / torchvision 0.21.0. Install an appropriate PyTorch build for your hardware (the study used CUDA 12.4). Keep the PyTorch versions matched. Other recorded direct versions are pinned in `requirements.txt`; this is not a complete historical transitive lockfile.

```bash
uv venv --python 3.10
uv pip install torch==2.6.0 torchvision==0.21.0
uv pip install -r requirements.txt
uv run --no-project python -m scripts.prepare --config-only
uv run --no-project python -m pytest -q
```

Tests use synthetic inputs unless explicitly requiring locally supplied COCO annotations. They do not download models or run detector inference. Shell examples below assume the venv is activated:

```bash
. .venv/bin/activate
```

The ZIP excludes Git metadata. If starting from the ZIP rather than a clone, initialize a clean local repository before creating cache manifests or evaluating:

```bash
git init -b main
git add .
git commit -m "Import research release"
```

Linux/NVIDIA CUDA is the supported training path. The study used A100 GPUs for specialist training and a V100 32 GB for inference/timing. Plan for tens of GB of caches/model artifacts in addition to COCO; training and full evaluation are substantial jobs, not a quick-start demonstration. In a finite Linux cgroup, cache workers guard unreclaimable memory at the smaller of 15 GiB or 75% of the cgroup limit. No default guard applies on an unlimited host. Override with `OWR_MEMORY_GUARD_GIB` (0 disables); this is a safety limit, not a measured resource minimum.

## 2. Data and upstream code

Obtain COCO 2017 images/instance annotations from https://cocodataset.org/#download under the applicable terms. Arrange:

```text
data/annotations/instances_train2017.json
data/annotations/instances_val2017.json
data/images/train2017/*.jpg
data/images/val2017/*.jpg
```

Use the supplied `outputs/phase1/split_*.json` IDs; do not repartition for the reference reproduction. Class names and COCO/head mappings are in `owr/ovcoco_split.py`. Specialist optimization/holdout contain 95,761/2,000 images; Router-dev/Calibration contain 8,000/2,000; final evaluation filters val2017 to 4,836 images.

Fetch RT-DETR separately (do not copy a different latest checkout):

```bash
mkdir -p third_party
git clone https://github.com/lyuwenyu/RT-DETR.git third_party/rtdetr_upstream
git -C third_party/rtdetr_upstream checkout 29320b6fd828f8e0987a71426cf2d961b09dfed7
```

Review its license and dependencies. The included experiment requirements cover training, not optional ONNX export. Download the ImageNet-only backbone from:

https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth

Place it at `weights/backbone/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth`.
Expected SHA256: `641dc59835d5228e6013ac45acb633592ec825144fb3d78055bc07699f404353`.

Prepare training annotations, development utility GT and local config:

```bash
python -m scripts.prepare
python -m scripts.build_specialist_annotations
```

Generated config paths are local; do not commit the generated YAML. Training uses the same recipe/holdout rule, with restart-safe best-checkpoint handling retained in `jobs/_train_entry.py`.

```bash
python jobs/train_specialist.py
```

The launcher uses all visible GPUs; set `CUDA_VISIBLE_DEVICES` to choose them. Their count must divide the fixed total batch of 16. Resume is automatic from `runs/specialist/main/last.pth`; inference loads EMA weights from `best.pth`. Only load checkpoints you trust. The paper selected epoch 62; a new training run may select another epoch.

## 3. Frozen external models

Download complete model/processor/tokenizer files with the pinned revisions below. No credentials should be embedded in code.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "IDEA-Research/grounding-dino-tiny",
    revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
    local_dir="weights/grounding_dino_tiny",
    ignore_patterns=["pytorch_model.bin"],
)
snapshot_download(
    "google/siglip-base-patch16-224",
    revision="7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    local_dir="weights/siglip_base",
    ignore_patterns=["pytorch_model.bin"],
)
```

The cache scripts check the expected safetensors hashes (recorded in `owr/gd_cache.py` and `owr/siglip_cache.py`) and load local weights only. Check each model's upstream license/model card before use. The generalist sees all 65 evaluation names; router name restrictions do not restrict the generalist prompt.

## 4. Cache detector outputs and reference representations

These commands process the frozen partitions; manifests are required. Test caches can be generated, but development loaders keep them sealed by default.

```bash
python -m scripts.run_gd_cache
python -m scripts.run_gd_cache --manifest
python -m scripts.run_specialist_cache
python -m scripts.run_specialist_cache --manifest
python -m scripts.run_specialist_cache --bank
python -m scripts.run_specialist_cache --bank --manifest
python -m scripts.run_siglip_cache
python -m scripts.run_siglip_cache --manifest
```

The specialist reference bank covers the 97,761-image specialist pool. Fitted routers alone are not self-contained: internal distance features need this bank/PCA/covariance/neighbor reconstruction, and E2 requires Router-dev SigLIP embeddings. Use fresh caches after changing models/features; cached features are not automatically invalidated by all source changes. Cache manifests require an initialized Git repository with a commit.

## 5. Fit routers on development data

```bash
python -m scripts.tau_sweep
python -m scripts.phase6_baselines
python -m scripts.phase7_internal
python -m scripts.freeze_r_star
python -m scripts.phase8_dev --jobs 2
```

Phase 7 creates the feature caches and calibration selections consumed by Phase 8. Phase 6 requires the SigLIP cache's own `cache/siglip/latency.json`, produced by caching. The tau sweep verifies the calibration choice; downstream utility code uses the study's fixed `TAU = 0.42` rather than reading an arbitrary new sweep optimum. Do not silently change it when comparing against the supplied reference. Hyperparameters are selected at 30% calls; the primary budget rule selects 50% separately.

Category-restricted fitting excludes held-out-category images but retains globally selected utility calibration, shared representation banks and the common budget. It is not fully category-disjoint development.

## 6. Evaluate without overwriting reference results

`artifacts/` holds the immutable reference results. New final evaluations default to `outputs/reproduction/`; a completed output directory refuses another run. The evaluation still requires the caches and bank above. Choose either supplied frozen router coefficients (`artifacts/frozen_routers.json`) or your refitted coefficients (`outputs/phase8/frozen_routers.json`); do not mix a newly trained specialist with old coefficients and call that an exact reproduction.

For the refitted pipeline:

```bash
python -m scripts.final_eval --rehearse calibration --jobs 2 \
  --frozen outputs/phase8/frozen_routers.json
# Review the development rehearsal; then commit the code/settings you will run.
git add .
git add -f outputs/phase8/frozen_routers.json outputs/phase8/r_star.json
git commit -m "Freeze reproduction settings"
python -m scripts.final_eval --i-have-sign-off --jobs 2 \
  --frozen outputs/phase8/frozen_routers.json
```

The final invocation requires a clean committed tree and explicit acknowledgment that the test set is opened. It computes AP and 2,000 paired bootstrap resamples. Preserve results, do not tune against them. The original fixed-selection bootstrap and BH families are unchanged; intervals exclude retraining and new-pool re-ranking uncertainty. Utility thresholds all retained-query novel pairs; AP uses global top-300 query–class pairs then novel filtering and evaluation caps.

`artifacts/latency.json` contains the paper's V100 component timings and is the evaluator's default. To measure your own timings, run `python -m scripts.latency` before evaluation, then pass `--latency outputs/reproduction/latency.json` to `scripts.final_eval`. New measurements never replace the reference timings. Generalist-call reduction is not equivalent to measured end-to-end runtime reduction.

Optional: `python -m scripts.exploratory_novel_only` reruns the explicitly post-hoc composition analysis using supplied frozen routers. It does not establish the causal effect of retraining on novel-only scenes.
