# Riemannian Orthogonal Residual Updates with Radial Forgetting for Deep Neural Networks (AAAI 2027)

[Binghao Ye](https://scholar.google.hk/citations?user=ZQLwkfAAAAAJ), Wenjuan Li, [Bing Li](https://scholar.google.hk/citations?user=tddnkNYAAAAJ), Haifeng Wang, [Dong Liang](https://scholar.google.hk/citations?user=3cAJWoIAAAAJ), and [Kun Shang](https://scholar.google.hk/citations?user=N3ZIPaoAAAAJ)


Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences

Institute of Automation, Chinese Academy of Sciences

---

:rocket: :rocket: :rocket: **News**:

- **Dec. 1, 2026**: Accepted by AAAI 2027.
- **Dec. 8, 2026**: Initial code release.

## Abstract

Residual connections are fundamental to modern deep neural networks, yet their standard additive form merges the module output with the shortcut feature without considering their directional relationship. Repeated accumulation of components parallel to the shortcut feature may introduce directional redundancy and limit the expressive capacity of the network. To address this issue, we propose Riemannian Orthogonal Residual (ROR) with radial forgetting, which jointly regulates newly introduced directions and shortcut information. Specifically, ROR constructs an adaptive metric from multiscale group-wise magnitude statistics. The metric characterizes feature anisotropy and appropriately defines orthogonality between the module output and the shortcut feature. ROR then retains only the metric-orthogonal component of the module output, enabling each layer to learn richer representations. Furthermore, depth-dependent radial forgetting progressively attenuates the shortcut feature. This preserves training stability while allowing orthogonal updates to induce larger directional changes in deeper layers and reshape the representation more effectively, enhancing the modeling capacity of the network. Our method readily extends to both convolutional and Transformer architectures. Extensive experiments across multiple architectures and datasets demonstrate the effectiveness of our method. For example, on ImageNet-1k, our method achieves 78.33% top-1 accuracy with ViT-B, outperforming the standard residual connection by 5.06%.

![Overview of the proposed method](figure1.png)

For help or issues using this repository, please submit a GitHub issue.

For other communications related to this repository, please contact `bh.ye@siat.ac.cn`.

## Get Started

The current release includes training scripts and configurations for ViT-S and ViT-B on ImageNet-1k. Run the following commands from the repository root.

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Dataset Preparation

Set the ImageNet-1k dataset path (the `CLS-LOC` directory containing the class-organized `train/` and `val/` directories) and the output path for the torchvision ImageNet index.

```bash
export LOCAL_IMAGENET_ROOT="/path/to/ILSVRC/Data/CLS-LOC"
export TORCHVISION_IMAGENET_INDEX="/path/to/index"

python prepare_torchvision_imagenet_index.py
```

### 3. ViT-S Example

```bash
bash run_imagenet.sh S
```

### 4. ViT-B Example

```bash
bash run_imagenet.sh B
```

The training script uses four GPUs and a global batch size of 4096 by default. You can override these settings using the environment variables `NUM_GPUS` and `GLOBAL_BATCH_SIZE`. Training results and logs are saved under `results/` and `logs/`, respectively.
