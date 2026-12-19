<h1 align="center">SeedCut: Uncertainty-Guided Re-Looking for Visually Grounded VQA</h1>

<p align="center">
  <a href="https://github.com/Huytutu/SeedCut"><img src="https://img.shields.io/badge/GitHub-Code-black" alt="GitHub Code"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.1+-ee4c2c" alt="PyTorch">
  <img src="https://img.shields.io/badge/Training-free-green" alt="Training-free">
</p>

<p align="center"><b>Huy Nguyen</b></p>

## Overview

### Abstract

Large vision-language models (LVLMs) often answer multiple-choice questions about high-resolution images without
attending to the small region that actually decides the answer. **SeedCut** is a training-free *re-look* pipeline:
it measures where the model's own answer uncertainty points in the image, turns those locations into compact
regions, and lets the model answer again from the full image plus one masked view. No parameters are updated.

### Pipeline

1. **Uncertainty (U).** Backpropagate the answer entropy to the visual tokens (entropy-gradient grounding).
2. **Seed.** Take local maxima of the uncertainty map as region seeds.
3. **Cut.** Grow each seed into a half-maximum region; rank regions and remove nested ones.
4. **Select.** Score regions against the question's noun phrases with LatentLens and keep the best ones.
5. **Re-look.** Answer again from the full image and one masked view; fall back to the full-image answer if the
   masked view gives no parsable answer.

## Highlights

- **Training-free and model-agnostic:** no SFT, RL or reward model.
- **Three backbones:** Qwen2.5-VL-7B (default), InternVL3-8B and LLaVA-1.6-Mistral-7B.
- **Safe by construction:** a failed step falls back to the base answer.
- **High-resolution aware:** Qwen2.5-VL runs at up to 12.8 MP; the uncertainty backward uses gradient
  checkpointing and fits on two 24 GB GPUs.
- **Benchmark prompts built in:** `vstar`, `hrbench`, `mmerw`.

## Usage

### Install

```bash
git clone https://github.com/Huytutu/SeedCut.git && cd SeedCut
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Word bank

LatentLens needs a contextual word bank from the backbone's own language model at layer 24. For Qwen2.5-VL-7B:

```bash
huggingface-cli download McGill-NLP/contextual_embeddings-qwen2.5-vl-7b \
    --include "layer_24/*" --local-dir data/latentlens/qwen2.5-vl-7b
```

With `huggingface_hub>=1.0`, use `hf download` with the same arguments. Expected layout (`data/` is git-ignored):

```text
SeedCut/data/latentlens/qwen2.5-vl-7b/layer_24/embeddings_cache.pt
```

`embeddings_cache.pt` has sha256 `92cd6f0724dcda56838aadcf11de13157dee48246f73ed1e9633c7da4d0979e5`. The first run
saves `layer_24/prototypes.pt` next to it, so the folder must be writable. Use `SEEDCUT_BANK=<dir>` to keep the bank
elsewhere. For InternVL3-8B and LLaVA-1.6, build the layer-24 bank with the LatentLens recipe and place it at
`data/latentlens/internvl3-8b/layer_24/` or `data/latentlens/llava-1.6-mistral-7b/layer_24/`.

### Quick demo

Three V*Bench questions are in `examples/samples.json`; `--sample` downloads that image from
[`craigwu/vstar_bench`](https://huggingface.co/datasets/craigwu/vstar_bench):

```bash
python run.py --sample 0   # 0: glove material (A); 1: dustpan color (C); 2: motorcycle vs. dog (A)
```

On your own image:

```bash
python run.py --image img.jpg --question "What is the color of the umbrella?" --options red blue green yellow
```

| Flag | Meaning |
| --- | --- |
| `--model` | `Qwen/Qwen2.5-VL-7B-Instruct` (default), `OpenGVLab/InternVL3-8B-hf`, `llava-hf/llava-v1.6-mistral-7b-hf`; hub id or local path |
| `--prompt` | `vstar` (default), `hrbench`, `mmerw` |
| `--max-pixels` | Input budget; Qwen2.5-VL default is 12,845,056 (12.8 MP) |

Decoding is greedy. The output lists selected regions, noun phrases, the masked view's box, the answer with the
view (`look_pred`) and the final answer (`final_pred`).

## Repository Layout

```text
.
├── seedcut/
│   ├── uncertainty.py   # answer-entropy gradient on visual tokens (U)
│   ├── propose.py       # Seed, Cut, region ranking, phrase scores for Select
│   ├── semantic.py      # LatentLens word bank, question phrases, patch z-scores
│   ├── pipeline.py      # run_record: Select -> masked view -> answer (+ fallback)
│   ├── model.py         # Qwen2.5-VL loading, prompts, generation
│   ├── internvl.py      # InternVL3-8B backend (up to 40 tiles)
│   └── llava_next.py    # LLaVA-1.6-Mistral-7B backend (AnyRes)
├── examples/samples.json
├── run.py               # one image, one question
└── requirements.txt
```

## Related

[`Seed-Cut-Select`](https://github.com/Huytutu/Seed-Cut-Select) is a smaller variant for Qwen2.5-VL-7B using
relative uncertainty (`rrnorm`) and a seeded normalized cut.

## Notes

- This repository is a minimal implementation; benchmark evaluation scripts and cached runs are not included.
- Results are not reported here. Add them once they come from a reproducible evaluation run.
