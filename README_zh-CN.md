<div align="center">

# RuleLens

**RuleLens：以小型视觉语言模型为双透镜的知识引导抽象视觉推理**

[![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)](#引用)
[![Data](https://img.shields.io/badge/Data-Zenodo-blue)](https://doi.org/10.5281/zenodo.24649699)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

[English](README.md) | 简体中文

</div>

RuleLens 求解数量类和属性类的**抽象视觉推理（AVR）**题。它把领域知识显式写出来，只让一个小型视觉语言模型做知识写不出来的部分。

- **显式知识**：视觉属性本体（149 个属性、8 个属性族）加类型化规则文法，答案由贝叶斯规则归纳给出。
- **小模型充当两枚透镜**：4B 视觉语言模型（Qwen3-VL-4B-Instruct）作为近镜判断骨架候选处的局部结构，作为广镜判断题目考查哪一族属性。
- **可追溯、可本地部署**：每个答案都能分解到“属性 → 规则 → 读数”，单张消费级显卡即可运行。

## 动态

- **2026-11** 代码公开。数据、模型权重和预测结果已发布在 Zenodo（[10.5281/zenodo.24649699](https://doi.org/10.5281/zenodo.24649699)）。

## 方法概览

<p align="center"><img src="assets/overview.png" width="100%"></p>

```
原图 ─► 版面解析 ─► 逐格读数 ─► 贝叶斯规则归纳 ─► 属性权重 × 广镜门控 ─► 答案
                    ├─ 像素属性（经典算法）
                    └─ 结构属性（骨架候选 + 近镜）
```

## 结果

VisuRiddles（VR）和 VisuLogic（VL）中数量类、属性类的全部 781 题，准确率（%）：

| 方法 | VR 数量 | VR 属性 | VL 数量 | VL 属性 | 合计 |
|---|---:|---:|---:|---:|---:|
| *RuleLens 与中小规模开源模型* | | | | | |
| Qwen3-VL-4B 零样本 | 26.0 | 25.0 | 27.2 | 24.4 | 26.2 |
| Qwen3-VL-4B 整题采样 247 次投票 | 27.2 | 25.0 | 26.3 | 23.2 | 26.1 |
| Qwen3-VL-4B 端到端微调 | 29.2 | 21.9 | 24.4 | 17.1 | 24.8 |
| Qwen3-VL-8B 零样本 | 24.8 | 26.0 | 28.9 | 28.0 | 27.1 |
| Qwen3-VL-8B-Thinking | 30.0 | 27.1 | 26.9 | 24.4 | 27.7 |
| VisuLogic-7B-RL（官方提示词） | 26.8 | 30.2 | 28.6 | 25.6 | 27.9 |
| InternVL3.5-8B | 27.2 | 27.1 | 24.4 | 29.3 | 26.1 |
| GLM-4.6V-Flash（10B） | 24.0 | 38.5 | 25.8 | 25.6 | 26.8 |
| Gemma-4-12B | 28.8 | 34.4 | 29.2 | 18.3 | 28.6 |
| Qwen3-VL-32B-Instruct | 30.0 | 30.2 | 24.6 | 28.0 | 27.4 |
| RuleLens 不用模型（经典读数） | 54.4 | 57.3 | 52.7 | 52.4 | 53.8 |
| **RuleLens（4B）** | **55.6** | **66.7** | **56.9** | **58.5** | **57.9** |
| *参照：大规模与闭源模型（经接口）* | | | | | |
| GLM-5.3-Flash（权重开源 320B） | 39.6 | 56.2 | 36.0 | 37.8 | 39.8 |
| DeepSeek-V4.1-Flash（权重开源 552B） | 36.8 | 42.7 | 29.7 | 26.8 | 33.3 |
| Qwen3.8-Max（权重开源） | 48.0 | 63.5 | 46.5 | 48.8 | 49.3 |
| GPT-6-luna（闭源） | 33.2 | 50.0 | 34.3 | 26.8 | 35.1 |
| Gemini-3.8-Flash（闭源） | 57.2 | 72.9 | 53.8 | 56.1 | 57.5 |
| GPT-6-sol（闭源） | 41.6 | 59.4 | 39.9 | 39.0 | 42.8 |
| GPT-6.1-sol（闭源） | 64.8 | 63.5 | 60.1 | 62.2 | 62.2 |

推理预算为 32k 输出 token。GLM-5.3-Flash 的接口不严格执行上限，表中按实际返回计。放宽预算后，GLM-5.3-Flash 为 41.9（严格 64k；按实际运行 44.0），DeepSeek-V4.1-Flash 为 36.9（64k）。GLM-5.3-Flash 加放大工具为 38.7（32k，按实际返回）、49.2（严格 64k）、50.2（按实际运行）。闭源模型于 2026 年 11 月评测。各行的逐题答案在数据包中，`scripts/score_external.py` 和 `scripts/reproduce_test.py` 可复现这些数字。

消融和放大工具对照见论文。

## 安装

```bash
git clone https://github.com/17605201371/RuleLens-AVR.git
cd RuleLens-AVR
pip install -r requirements.txt        # 版面、读数、求解、复现（CPU）
pip install -r requirements-gpu.txt    # 两枚透镜与 LoRA 训练（GPU）
```

我们在单张 RTX 4090 上用 vLLM 0.11.0（BF16）。底座模型为 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。

## 数据

| 内容 | 获取 |
|---|---|
| VisuLogic 原图 | [VisuLogic/VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic)（Apache-2.0） |
| VisuRiddles 原图 | [yh0075/VisuRiddles](https://huggingface.co/datasets/yh0075/VisuRiddles) |
| VisuLogic-Train（开发集） | [VisuLogic/VisuLogic-Train](https://huggingface.co/datasets/VisuLogic/VisuLogic-Train) |
| 题号划分、去重审计、标注、求解输入、属性权重与门控、近镜 LoRA 适配器、预测 | [Zenodo](https://doi.org/10.5281/zenodo.24649699) |
| 开发集中 35 道 `FP`/`FN` 题的题图 | [Release v1.0](https://github.com/17605201371/RuleLens-AVR/releases/tag/v1.0) |

合成训练数据中由 [GePBench](https://github.com/Changhao-Xiang/GePBench) 形状描述重新渲染的部分不再分发（GePBench 没有许可）。

下载后的目录结构：

```
data/
├── dev_cache.npz, dev_cv_predictions.json      # 开发集（1307 题）
├── test_cache.npz, test_predictions.json       # 测试集（781 题）
├── models/                                     # 定型权重与门控
├── lenses/                                     # 近镜的 LoRA 适配器
├── external_models/                            # 对照与外部模型的逐题答案
├── splits/, dedup/
└── README.md
```

## 快速开始：复现论文数字（只需 CPU）

从 [Zenodo](https://doi.org/10.5281/zenodo.24649699) 下载数据包，解压为 `data/`。不需要基准原图，也不需要 GPU。

```bash
python scripts/reproduce_dev.py  --check data/dev_cv_predictions.json   # 开发集交叉验证：RuleLens 723.3/1307，与存档 0 处不一致
python scripts/reproduce_dev.py  --public-gate                          # 只用公开标签的门控：721.0
python scripts/reproduce_test.py --check data/test_predictions.json     # 测试集：RuleLens 452/781（57.9%），0 处不一致
python scripts/score_external.py                                        # 全部对照与外部模型（表 3）
```

`reproduce_dev.py` 每折重训属性权重和门控，单线程 CPU 约 30 秒；其余脚本几秒即可完成。数据包内的 `README.md` 说明了每个文件。

## 在自己的题目上运行

`items.jsonl` 每行一题：`{"id": ..., "image": 整题图像路径, "question": 题干与选项文字}`。

```bash
python scripts/prepare.py       --items items.jsonl --out work                      # 版面、逐格小图、局部候选（CPU）
python scripts/close_up_lens.py --model <近镜> --work work                          # 近镜：局部判断（GPU）
python scripts/wide_lens.py     --model <Qwen3-VL-4B-Instruct> --work work          # 广镜：整题特征（GPU，可省）
python scripts/solve.py         --work work                                         # 规则归纳，输出答案与依据（CPU）
```

结果在 `work/answers.jsonl`，含答案、各选项得分，以及所选答案的得分在各属性上的分解。

## 训练近镜

```bash
python scripts/train_lora.py --model <Qwen3-VL-4B-Instruct> --data data/local_train --out runs/lens --steps 1376 --bs 16 --res 336
```

## 目录结构

```
rulelens/
├── layout*.py, panels.py              版面解析
├── pixel.py, black_units.py, sym_axes.py, strokes.py    像素属性
├── skeleton.py, scope.py, local_crops.py                 骨架候选与结构属性
├── scene_graph.py, scene3.py, derive.py                  面、部件与派生属性
├── readings.py                        逐格读数的入口
├── rules.py                           类型化规则文法与贝叶斯规则归纳
└── solver.py                          属性权重、广镜门控与求解入口
scripts/
├── prepare.py, close_up_lens.py, wide_lens.py, solve.py  四步运行
├── train_lora.py                      近镜训练
└── reproduce_dev.py, reproduce_test.py, score_external.py  复现论文数字
```

## 引用

```bibtex
@article{rulelens2026,
  title   = {RuleLens: Knowledge-Guided Abstract Visual Reasoning with a Small Vision-Language Model as Dual Lenses},
  author  = {Zheng, Shuoshuo and Yang, Xianmin and Li, Kangkang},
  journal = {Manuscript submitted to Knowledge-Based Systems},
  year    = {2026}
}
```

## 致谢

感谢 [VisuLogic](https://huggingface.co/datasets/VisuLogic/VisuLogic)、[VisuRiddles](https://huggingface.co/datasets/yh0075/VisuRiddles)、[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)、[vLLM](https://github.com/vllm-project/vllm) 和 [GePBench](https://github.com/Changhao-Xiang/GePBench) 的作者。

## 许可

代码采用 [Apache 2.0](LICENSE) 许可。基准数据遵守各自的原始许可。
