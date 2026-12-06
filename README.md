# Knowing When to Escalate

Research code for **Knowing When to Escalate: Budgeted Specialist–Generalist Routing for Object Detection** accepted at **AIPR Workshop 2026**; Awaiting publication in Springer LNCS. Final publication DOI will be added when available.

A specialist detects its familiar categories on every image. A router allocates a limited number of calls to a fixed open-vocabulary generalist, whose novel-category detections supplement unchanged specialist output.

## Main finding

On the study's COCO 48-base/17-novel split, full internal routing improves novel AP50 over confidence by **3.24 AP points** at 50% generalist calls (95% interval 0.61–5.91). Base-name SigLIP is stronger at that budget. Internal + named SigLIP retains **89.8%** of always-escalate novel AP50 with half the calls. Confidence outperforms full internal routing at 5% calls.

## Start here

Use Python 3.10 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```bash
uv venv --python 3.10
uv pip install -r requirements-results.txt
uv run --no-project python -m scripts.results
uv run --no-project python -m scripts.paper_figures
```

The scripts regenerate tables and plots in `outputs/displays/` from the saved report.

For tests and the full GPU experiment, see [REPRODUCE.md](REPRODUCE.md).

## What's included

- `owr/` contains the routing and evaluation code.
- `scripts/`, `jobs/`, and `configs/` cover data preparation, training, caching, evaluation, and result displays.
- `tests/` contains unit tests and checks that use local COCO annotations when available.
- `artifacts/` holds the reference report, frozen router coefficients, calibration outputs, timings, and provenance.
- `outputs/phase1/` contains the frozen COCO image-ID lists.

The full experiment requires COCO and upstream model downloads, specialist training, and reconstruction of the reference bank.

## License

The original research code in this repository is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

Third-party software, pretrained models, datasets, and associated assets remain subject to their respective licenses and terms of use. These are not relicensed by this repository.

## Citation

This repository accompanies *Knowing When to Escalate: Budgeted Specialist–Generalist Routing for Object Detection*, accepted at AIPR Workshop 2026 and awaiting publication in Springer's Lecture Notes in Computer Science (LNCS).
