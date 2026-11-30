<div align="center">

# RuleLens

**RuleLens: Knowledge-Guided Abstract Visual Reasoning with a Small Vision-Language Model as Dual Lenses**

[![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)](#citation)
[![Data](https://img.shields.io/badge/Data-Zenodo-blue)](https://doi.org/10.5281/zenodo.24649699)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](requirements.txt)

English | [简体中文](README_zh-CN.md)

</div>

RuleLens solves numerical and attribute **abstract visual reasoning (AVR)** puzzles by writing the domain knowledge down explicitly, and asks a small vision-language model only for what that knowledge cannot provide.

- **Explicit knowledge**: a visual attribute ontology (149 attributes, 8 families) and a typed rule grammar; the answer comes from Bayesian rule induction.
- **A small model as two lenses**: a 4B VLM (Qwen3-VL-4B-Instruct) judges local structure at skeleton candidates (close-up lens) and routes each puzzle to the attribute families it likely tests (wide lens).
- **Traceable and local**: every answer decomposes into attribute → rule → readings, and the whole system runs on a single consumer GPU.

## News

- **2026-11** Code released. Data, model weights and predictions are on Zenodo ([10.5281/zenodo.24649699](https://doi.org/10.5281/zenodo.24649699)).

## Overview

<p align="center"><img src="assets/overview.png" width="100%"></p>

```
image ─► layout parsing ─► per-panel readings ─► Bayesian rule induction ─► attribute weights × wide-lens gate ─► answer
                           ├─ pixel attributes (classical)
                           └─ structural attributes (skeleton candidates + close-up lens)
```

## Results

Accuracy (%) on all numerical and attribute items of VisuRiddles (VR) and VisuLogic (VL), 781 puzzles in total.

| Method | VR Num. | VR Attr. | VL Quant. | VL Attr. | Overall |
|---|---:|---:|---:|---:|---:|
| *RuleLens and small open models* | | | | | |
| Qwen3-VL-4B zero-shot | 26.0 | 25.0 | 27.2 | 24.4 | 26.2 |
| Qwen3-VL-4B, 247-sample vote | 27.2 | 25.0 | 26.3 | 23.2 | 26.1 |
| Qwen3-VL-4B end-to-end fine-tuned | 29.2 | 21.9 | 24.4 | 17.1 | 24.8 |
| Qwen3-VL-8B zero-shot | 24.8 | 26.0 | 28.9 | 28.0 | 27.1 |
| Qwen3-VL-8B-Thinking | 30.0 | 27.1 | 26.9 | 24.4 | 27.7 |
| VisuLogic-7B-RL (official prompt) | 26.8 | 30.2 | 28.6 | 25.6 | 27.9 |
| InternVL3.5-8B | 27.2 | 27.1 | 24.4 | 29.3 | 26.1 |
| GLM-4.6V-Flash (10B) | 24.0 | 38.5 | 25.8 | 25.6 | 26.8 |
| Gemma-4-12B | 28.8 | 34.4 | 29.2 | 18.3 | 28.6 |
| Qwen3-VL-32B-Instruct | 30.0 | 30.2 | 24.6 | 28.0 | 27.4 |
| RuleLens without the model (classical readings) | 54.4 | 57.3 | 52.7 | 52.4 | 53.8 |
| **RuleLens (4B)** | **55.6** | **66.7** | **56.9** | **58.5** | **57.9** |
| *Reference: large and closed models (via API)* | | | | | |
| GLM-5.3-Flash (open weights) | 39.6 | 56.2 | 36.0 | 37.8 | 39.8 |
| DeepSeek-V4.1-Flash (open weights) | 36.8 | 42.7 | 29.7 | 26.8 | 33.3 |
| Qwen3.8-Max (open weights) | 48.0 | 63.5 | 46.5 | 48.8 | 49.3 |
| GPT-6-luna | 33.2 | 50.0 | 34.3 | 26.8 | 35.1 |
| Gemini-3.8-Flash | 57.2 | 72.9 | 53.8 | 56.1 | 57.5 |
| GPT-6-sol | 41.6 | 59.4 | 39.9 | 39.0 | 42.8 |
| GPT-6.1-sol | 64.8 | 63.5 | 60.1 | 62.2 | 62.2 |

Reasoning budget is 32k output tokens. GLM-5.3-Flash is scored as returned, since its API does not enforce the limit. With a larger budget, GLM-5.3-Flash reaches 41.9 (strict 64k; 44.0 as run) and DeepSeek-V4.1-Flash 36.9 (64k). GLM-5.3-Flash with a zoom tool reaches 38.7 (32k, as returned), 49.2 (strict 64k) and 50.2 (as run). Closed models were evaluated in November 2026. Per-item answers for all rows are in the data package; `scripts/score_external.py` and `scripts/reproduce_test.py` reproduce the numbers.

See the paper for ablations and the zoom-tool comparison.

## Installation

```bash
git clone https://github.com/17605201371/RuleLens-AVR.git
cd RuleLens-AVR
pip install -r requirements.txt        # layout, readings, solver, reproduction (CPU)
pip install -r requirements-gpu.txt    # the two lenses and LoRA training (GPU)
```

We used vLLM 0.11.0 on a single RTX 4090 (BF16). The base model is [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

## Data

| What | Where |
|---|---|
| VisuLogic images | [VisuLogic/VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic) (Apache-2.0) |
| VisuRiddles images | [yh0075/VisuRiddles](https://huggingface.co/datasets/yh0075/VisuRiddles) |
| VisuLogic-Train (development set) | [VisuLogic/VisuLogic-Train](https://huggingface.co/datasets/VisuLogic/VisuLogic-Train) |
| Splits, dedup audit, labels, solver inputs, attribute weights and gates, LoRA adapters of the close-up lens, predictions | [Zenodo](https://doi.org/10.5281/zenodo.24649699) |
| Images of the 35 development items with `FP`/`FN` IDs | [Release v1.0](https://github.com/17605201371/RuleLens-AVR/releases/tag/v1.0) |

The part of the synthetic training data that is re-rendered from [GePBench](https://github.com/Changhao-Xiang/GePBench) shape descriptions is not redistributed (GePBench has no license).

Expected layout after download:

```
data/
├── dev_cache.npz, dev_cv_predictions.json      # development set (1,307 items)
├── test_cache.npz, test_predictions.json       # test set (781 items)
├── models/                                     # final weights and gate
├── lenses/                                     # LoRA adapters of the close-up lens
├── external_models/                            # per-item answers of baselines and external models
├── splits/, dedup/
└── README.md
```

## Quick start: reproduce the reported numbers (CPU only)

Download the data package from [Zenodo](https://doi.org/10.5281/zenodo.24649699) and unpack it as `data/`. No benchmark images or GPU are needed.

```bash
python scripts/reproduce_dev.py  --check data/dev_cv_predictions.json   # dev CV: RuleLens 723.3/1307, 0 mismatches
python scripts/reproduce_dev.py  --public-gate                          # gate with public labels only: 721.0
python scripts/reproduce_test.py --check data/test_predictions.json     # test: RuleLens 452/781 (57.9%), 0 mismatches
python scripts/score_external.py                                        # all baselines and external models (Table 3)
```

`reproduce_dev.py` retrains the attribute weights and the gate in every fold and takes about 30 s on one CPU thread; the other scripts finish in seconds. The data package has its own `README.md` describing every file.

## Run on your own puzzles

`items.jsonl` holds one puzzle per line: `{"id": ..., "image": path to the whole image, "question": stem and option text}`.

```bash
python scripts/prepare.py       --items items.jsonl --out work                      # layout, panels, local candidates (CPU)
python scripts/close_up_lens.py --model <close-up lens> --work work                 # local judgements (GPU)
python scripts/wide_lens.py     --model <Qwen3-VL-4B-Instruct> --work work          # whole-image features (GPU, optional)
python scripts/solve.py         --work work                                         # rule induction, answer and trace (CPU)
```

`work/answers.jsonl` holds the answer, the option scores and the decomposition of the chosen option's score over attributes.

## Training the close-up lens

```bash
python scripts/train_lora.py --model <Qwen3-VL-4B-Instruct> --data data/local_train --out runs/lens --steps 1376 --bs 16 --res 336
```

## Repository structure

```
rulelens/
├── layout*.py, panels.py              layout parsing
├── pixel.py, black_units.py, sym_axes.py, strokes.py    pixel attributes
├── skeleton.py, scope.py, local_crops.py                 skeleton candidates and structural attributes
├── scene_graph.py, scene3.py, derive.py                  regions, components and derived attributes
├── readings.py                        entry point for per-panel readings
├── rules.py                           typed rule grammar and Bayesian rule induction
└── solver.py                          attribute weights, wide-lens gate and solver
scripts/
├── prepare.py, close_up_lens.py, wide_lens.py, solve.py  the four steps
├── train_lora.py                      close-up lens training
└── reproduce_dev.py, reproduce_test.py, score_external.py  reproduce the reported numbers
```

Code comments are in Chinese.

## Citation

```bibtex
@article{rulelens2026,
  title   = {RuleLens: Knowledge-Guided Abstract Visual Reasoning with a Small Vision-Language Model as Dual Lenses},
  author  = {Zheng, Shuoshuo and Yang, Xianmin and Li, Kangkang},
  journal = {Manuscript submitted to Knowledge-Based Systems},
  year    = {2026}
}
```

## Acknowledgements

We thank the authors of [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic), [VisuRiddles](https://huggingface.co/datasets/yh0075/VisuRiddles), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [vLLM](https://github.com/vllm-project/vllm) and [GePBench](https://github.com/Changhao-Xiang/GePBench).

## License

Code is released under the [Apache 2.0 License](LICENSE). Benchmark data follow their original licenses.
