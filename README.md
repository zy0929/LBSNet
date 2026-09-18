<h1 align="center">🧠 LBSNet</h1>

<p align="center">
  <strong>Lightweight Brain State Modeling via Learnable Spectral Prototypes for EEG-Based Fatigue Detection</strong>
</p>

<p align="center">
  Kun Jia, Zhenyu Cao, Hanlin Yu, Zeyuan Li, Yixuan Liu, Zhongye Xia, <strong>Sen Song</strong>, and <strong>Zhiyuan Ma</strong><br>
  School of Biomedical Engineering, Tsinghua Medicine, Tsinghua University, Beijing, China
</p>

## 📖 Overview

LBSNet connects local spectral patterns with temporal aggregation for EEG-based fatigue detection. It learns a compact set of spectral prototypes to describe brain states within short windows, then uses these states to determine each window's contribution to the final prediction.

![LBSNet architecture](figure/architecture.png)

The model consists of four components:

1. **Spatiotemporal Encoder** extracts features from five EEG bands using band-specific temporal convolutions and shared spatial projections.
2. **Cross-Band Recalibration** adapts the contribution of each band using global log-power descriptors.
3. **State-Guided Temporal Aggregation** matches local spectral descriptors to learnable prototypes and uses their assignments and learned importance to aggregate window-level power.
4. **Classifier** maps the aggregated log-power features to alert or fatigue predictions through a compact multilayer perceptron.

## ✨ Highlights

- **Prototype-based brain-state modeling:** shared learnable prototypes represent local relative spectral patterns, and prototype assignments are combined with learned importance to guide temporal aggregation.
- **Lightweight architecture:** shared spatial projections, low-dimensional state matching, and a compact classifier provide a favorable accuracy-efficiency trade-off with a small parameter budget and low computational cost.
- **Experimental validation:** LBSNet outperforms seven representative baselines on SEED-VIG and SADT. Ablation and visualization analyses in the paper support the effectiveness of prototype-guided temporal weighting and show that the learned prototypes capture distinct spectral patterns.

## 📂 Code Structure

```text
LBSNet/
├── config/                  # Model and training configurations
│   ├── LBSNet.yaml
│   └── ...                  # One YAML file per baseline
├── figure/
│   └── architecture.png
├── model/
│   ├── LBSNet.py
│   ├── EEGNet.py
│   ├── TCNet.py
│   ├── Conformer.py
│   ├── Deformer.py
│   ├── BiConformer.py
│   ├── DSAINet.py
│   └── MBSTFormer.py
├── preprocess/
│   ├── SADT.py
│   └── SEED_VIG.py
├── utils/
│   ├── load_data.py
│   ├── load_model.py
│   └── util.py
├── train_kfold.py           # Five-fold training, validation, and testing
└── README.md
```

## 🗂️ Data Preparation

Obtain the datasets from their providers:

- **SADT:** the balanced [EEG driver drowsiness dataset](https://figshare.com/articles/dataset/EEG_driver_drowsiness_dataset/14273687), derived from the sustained-attention driving task dataset.
- **SEED-VIG:** request access through the [official SEED-VIG website](https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html).

Arrange the files as follows:

```text
<data_root>/
├── SADT/
│   └── dataset.mat
└── SEED_VIG/
    ├── Raw_Data/
    │   ├── 1_20151124_noon_2.mat
    │   └── ...
    └── perclos_labels/
        ├── 1_20151124_noon_2.mat
        └── ...
```

### Set local paths

Before running training, update these paths in the source files:

| File | Required change |
| --- | --- |
| [preprocess/SADT.py](preprocess/SADT.py) | Set `root_dir` to your `SADT` directory. |
| [preprocess/SEED_VIG.py](preprocess/SEED_VIG.py) | Set `root_dir` to your `SEED_VIG` directory. |
| [train_kfold.py](train_kfold.py) | Replace the weight root `/mnt/data2/mazhiyuan/LBSNet/weight` in all four save paths with a writable location, such as `./weight`. |

## 🚀 Training and Evaluation

Run the training commands below from the repository root.

### LBSNet configuration

[config/LBSNet.yaml](config/LBSNet.yaml) automatically uses `M=2, R=4` for SADT and `M=4, R=2` for SEED-VIG.

### SADT

```bash
python train_kfold.py \
  --config config/LBSNet.yaml \
  --dataset SADT \
  --batch-size 128 \
  --lr 0.001 \
  --epochs 100 \
  --seed 42 \
  --device 0
```

### SEED-VIG

```bash
python train_kfold.py \
  --config config/LBSNet.yaml \
  --dataset SEED_VIG \
  --batch-size 128 \
  --lr 0.001 \
  --epochs 100 \
  --seed 42 \
  --device 0
```

### Command-line arguments

| Argument | Description |
| --- | --- |
| `--config` | Path to a model YAML configuration. |
| `--dataset` | `SADT` or `SEED_VIG`. |
| `--device` | CUDA device index, default `0`. The script uses CPU if CUDA is unavailable. |
| `--seed` | Random seed; overrides the YAML setting. |
| `--batch-size` | Batch size; overrides the YAML setting. |
| `--lr` | Learning rate; overrides the YAML setting. |
| `--epochs` | Number of training epochs; overrides the YAML setting. |

To run a baseline, use its configuration file. For example:

```bash
python train_kfold.py --config config/EEGNet.yaml --dataset SADT --seed 42 --device 0
```

The other baseline configurations are `TCNet.yaml`, `Conformer.yaml`, `Deformer.yaml`, `BiConformer.yaml`, `DSAINet.yaml`, and `MBSTFormer.yaml` in `config/`.
