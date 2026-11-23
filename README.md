<h1 align="center">PiPCount</h1>

<p align="center">
  <strong>Pixel-level Point Counter with Density Feature Coupling for Text-Guided Object Counting</strong>
</p>

<!-- <p align="center"> -->
  <!-- <a href="https://mengqi-lei.github.io/count-anything-projectpage/"><img src="https://img.shields.io/badge/Project-Page-purple" alt="Project Page"></a> -->
  <!-- <a href="https://huggingface.co/shunpeng0717/PiPCount/tree/main"><img src="https://img.shields.io/badge/Hugging%20Face-Model-yellow" alt="Hugging Face Model"></a> -->
  <!-- <a href="https://arxiv.org/abs/2605.30846"><img src="https://img.shields.io/badge/arXiv-2605.30846-b31b1b" alt="arXiv Paper"></a> -->
  <!-- <a href="assets/paper/Count-Anything.pdf"><img src="https://img.shields.io/badge/Paper-PDF-blue" alt="Paper PDF"></a> -->
<!-- </p> -->

<!-- <p align="center">
  <a href="README.md">English</a> |
  <a href="README_CN.md">中文</a>
</p> -->

<p align="center">
  <img src="assets/model.png" alt="PiPCount Framework" width="100%">
</p>

<!-- <p align="center">
  <strong>✨Play with the demo: <a href="https://huggingface.co/spaces/MengqiLei/count-anything-demo">🔗Huggingface Demo</a></strong>
</p> -->

<!-- ## News -->

<!-- - **2026-07-02:** 🔥 [CLOC-v1.1](data/README.md#cloc-v11-released) is released. Specifically, we conducted a more meticulous manual review of the CLOC Test set annotations, removing or re-annotating a small number of samples with obvious noise to provide a more accurate evaluation of counting performance. -->
<!-- - **2026-11-07:** 📄 Our paper is available on arXiv: [PiPCount](https://arxiv.org/abs/2605.30846). -->

## Overview

This repository introduces **PiPCount**, a point counter for text-guided object counting. Given an image and a natural-language query, PiPCount returns an instance-grounded set of target points.

## Quick Start

### 1. Environment Setup

- Create a conda environment and install the required dependencies:

  ```bash
  conda create -n pipcount python=3.12.13 -y
  conda activate pipcount
  pip install -r requirements.txt
  ```

- Install PyTorch and torchvision builds that match your local CUDA toolchain. You may refer to our environment:

  ```text
  Python                   3.12.13
  timm                     1.0.28
  torch                    2.5.1+cu124
  torchvision              0.20.1+cu124
  ```

### 2. Weight Preparation

- 🔥 To **validate** the dataset, download `pipcount_fsc147.pt`, `pipcount_rec8k.pt` from [Google Drive](https://drive.google.com/drive/folders/18H28ZM0c9yQSsMuqZtEGGtJGANFZ53NW?usp=sharing). After downloading, place the file at:

  ```text
  checkpoints/pipcount_fsc147.pt
  ```

- 💡 To **train or fine-tune** PiPCount from the SAM3 initialization, download the official `sam3.pt` from [Hugging Face](https://huggingface.co/facebook/sam3) or [ModelScope](https://www.modelscope.cn/models/facebook/sam3). After downloading, place it at:

  ```text
  pretrained/sam3.pt
  ```

### 3. Data Preparation

- The datasets can be downloaded at: [FSC-147](https://github.com/cvlab-stonybrook/LearningToCountEverything) | [CARPK](https://lafi.github.io/LPN/) | [REC-8K](https://github.com/sydai/referring-expression-counting).

- We have standardized the annotation format across all datasets. The corresponding files are obtained from `./data`. You can also convert formats from the official files using scripts in `./utils/`. Place the following annotation files into the root directory of the corresponding dataset:

  ```text
  datasets
  ├─FSC-147/   
  │  ├─gt_density_map_adaptive_384_VarV2/ 
  │  ├─images_384_VarV2/ 
  │  ├─train_split_expanded_by_class.json
  │  ├─val_split_expanded_by_class.json
  │  ├─test_split_expanded_by_class.json
  │
  CARPK_devkit/data/
  │  ├─Annotations/ 
  │  ├─Images/ 
  │  ├─test_split_expanded_by_class.json
  │
  ├─REC-8K/    
  │  ├─rec-8k/ 
  │  ├─train_split_expanded_by_class.json
  │  ├─val_split_expanded_by_class.json
  │  ├─test_split_expanded_by_class.json
  ...
  ```

### 4. Training

- Firstly, Changing data paths or the output directory, edit:

    ```text
    config/train_fsc147.yaml
    ```

- Start training with `train.sh`:

  ```bash
  CUDA_VISIBLE_DEVICES=0,1 \
  NUM_GPUS=2 \
  CONFIG_PATH="${CONFIG_PATH:-config/train_fsc147.yaml}" \
  bash train.sh
  ```

- After training starts, logs, visualizations, and checkpoints are saved by default to:

  ```text
  exp/train_fsc147_pipcount/
  ```

- Similarly, modify the configuration YAML file from `config/` to **train on other datasets**.

### 5. Validation & Testing

- Run standalone validation with `test.sh`:

  ```bash
  CUDA_VISIBLE_DEVICES=0,1 \
  NUM_GPUS=2 \
  CONFIG_PATH="${CONFIG_PATH:-config/test_fsc147.yaml}" \
  bash test.sh
  ```

- Evaluation logs and point predictions are saved by default to:

  ```text
  exp/train_fsc147_pipcount/
    log.txt
    predictions.json
  ```

### 6. Eval Localization Metrics (F1)

To calculate the F1 score, ensure that `predictions.json` has been generated via the test script; then, adjust the parameters in `./utils/eval_f1.sh` and execute the following command::

```bash
bash eval_f1.sh
```

<!-- ## Citation

If you find our model useful in your research, please consider citing:

```bibtex
@article{lei2026count_anything,
  title={Count Anything},
  author={Lei, Mengqi and Cheng, Shuokun and Bao, Wei and Du, Shaoyi and Yong, Jun-Hai and Li, Siqi and Gao, Yue},
  journal={arXiv preprint arXiv:2605.30846},
  year={2026}
}
``` -->
