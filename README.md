<h1 align="center">PiPCount</h1>

<p align="center">
  <strong>Density-Point Feature Coupling for Open-World Counting</strong>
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

This repository introduces **PiPCount**, a point counter for open-world object counting. Given an image and a natural-language query or visual exampler prompts, PiPCount returns an instance-grounded set of target points.

## Updates
<!-- - **2026-12-24:** 📄 Our paper is available on arXiv: [PiPCount](https://arxiv.org/abs/2605.30846). -->
- **2026-12-22:** ⌨️ Our code and model weights is released: [Google Drive](https://drive.google.com/drive/folders/18H28ZM0c9yQSsMuqZtEGGtJGANFZ53NW?usp=sharing) | [Hugging Face](https://huggingface.co/shunpeng0717/PiPCount/tree/main) | [ModelScope](https://www.modelscope.cn/models/shunpeng/PiPCount/files).

## Quick Start

### 1. Environment Setup

- Create a conda environment and install the required dependencies:

  ```bash
  conda create -n pipcount python=3.12.13 -y
  conda activate pipcount
  pip install -r requirements.txt
  ```

- Install PyTorch and torchvision builds that match your local CUDA toolchain. You may refer to our environment:

  ```bash
  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
  ```

### 2. Weight Preparation

- 🔥 To **validate** the dataset, download `pipcount_fsc147_text_prompt.pt`, `pipcount_rec8k.pt` and other weights from [Google Drive](https://drive.google.com/drive/folders/18H28ZM0c9yQSsMuqZtEGGtJGANFZ53NW?usp=sharing) | [Hugging Face](https://huggingface.co/shunpeng0717/PiPCount/tree/main) | [ModelScope](https://www.modelscope.cn/models/shunpeng/PiPCount/files). After downloading, place the file at `./checkpoints`:

  ```text
  PiPCount
  ├─checkpoints/   
  │  ├─pipcount_fsc147_text_prompt.pt
  │  ├─pipcount_fsc147_visual_prompt.pt
  │  ├─pipcount_fsc147_visual_and_text_prompt.pt
  │  ├─pipcount_rec8k.pt
  ```

- 💡 To **train or fine-tune** PiPCount from the SAM3 initialization, download the official `sam3.pt` from [Hugging Face](https://huggingface.co/facebook/sam3) or [ModelScope](https://www.modelscope.cn/models/facebook/sam3). After downloading, place it at `./pretrained`:

  ```text
  pretrained/sam3.pt
  ```

### 3. Data Preparation

- The datasets can be downloaded at: [FSC-147](https://github.com/cvlab-stonybrook/LearningToCountEverything) | [CARPK](https://lafi.github.io/LPN/) | [REC-8K](https://github.com/sydai/referring-expression-counting) | [FSCD-147](https://github.com/niki-amini-naieni/CountGDPlusPlus/) | [ShanghaiTech](https://www.kaggle.com/api/v1/datasets/download/xyyu18/shanghaitech-crowd-counting-dataset).

- We have standardized the annotation format across all datasets. The corresponding files are obtained from `./data`. Place the following annotation files into the root directory of the corresponding dataset:

  ```text
  datasets
  ├─FSC-147/   
  │  ├─gt_density_map_adaptive_384_VarV2/ 
  │  ├─images_384_VarV2/ 
  │  ├─train_fsc147.json
  │  ├─val_fsc147.json
  │  ├─test_fsc147.json
  │
  ├─CARPK_devkit/data/
  │  ├─Annotations/ 
  │  ├─Images/ 
  │  ├─test_carpk.json
  │
  ├─REC-8K/    
  │  ├─rec-8k/ 
  │  ├─train_rec8k.json
  │  ├─val_rec8k.json
  │  ├─test_rec8k.json
  ...  
  ```

- [Optinal] Generate density map for training on REC-8K, run the following command:

  ```bash
  cd ./utils
  python gen_density_4_rec8k.py --data_path /root/path/of/rec8k/
  ```

### 4. Train

- Firstly, Changing annotation file paths and the img folder in config files, edit:

    ```text
    config/train_fsc147_zero_shot.yaml
    ```

- Start training with `train.sh`:

  ```bash
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/train_fsc147_zero_shot.yaml" bash train.sh
  ```

- After training starts, logs, visualizations, and checkpoints are saved by default to:

  ```text
  exp/train_fsc147_pipcount/
  ```

- Similarly, modify the configuration YAML file from `./config` to **train model under other setup**.

### 5. Validation & Test

- To test the PiPCount on **FSC-147**, run the following commands:

  ```bash
  # zero shot setting
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_fsc147_zero_shot.yaml" bash test.sh
  # few shot setting
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_fsc147_few_shot.yaml" bash test.sh
  # multi-prompt setting
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_fsc147_multi_prompt.yaml" bash test.sh
  ```
- To test the PiPCount on **FSCD-147**, run the following commands:

  ```bash
  # zero shot setting
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_fscd147_zero_shot.yaml" bash test.sh
  # few shot setting
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_fscd147_few_shot.yaml" bash test.sh
  ```

- To test the cross-dataset generalization on **CARPK** and **ShanghaiTech**, run the following commands:

  ```bash
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_carpk.yaml" bash test.sh
  # part a as default , changing annotation file path for part b
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_shanghaitech.yaml" bash test.sh
  ```

- To test the referring expression counting on **REC-8K**, run the following commands:

  ```bash
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_rec8k.yaml" bash test.sh
  # F1 value, To calculate the F1 score, ensure that `predictions.json` has been generated via the test script; then, adjust the parameters in `./utils/eval_f1.sh`
  cd ./utils
  bash eval_f1.sh
  ```

- To test the PiPCount with super-resolution and cropping strategies on FSCD-147, download the super-resolution file from [CountGD++](https://github.com/niki-amini-naieni/CountGDPlusPlus/), run the following command:

  ```bash
  # zero shot setting
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_fscd147_zero_shot_crop.yaml" bash test.sh
  # few shot setting
  CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 CONFIG_PATH="config/test_fscd147_few_shot_crop.yaml" bash test.sh
  ```

<!-- - Evaluation logs and point predictions are saved by default to:

  ```text
  exp/
  ├─train_fsc147_pipcount/
  │  ├─log.txt
  │  ├─predictions.json
  ``` -->

<!-- ### 6. Others -->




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
