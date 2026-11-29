# AI-generated image detection

CSCI 594 Deep Learning, Team 5. This project compares a scratch CNN, ConvNeXt
V2-Tiny, and MambaVision-T on CIFAKE and GenImage. The experiments cover CIFAKE
training augmentation, five-fold evaluation on GenImage, transfer in both
directions, and a post hoc test of transfer through a 32 × 32 intermediate resize.

## Setup

Use Python 3.12 on Linux. The CNN-32 experiments run on CPU. The report's 224 × 224
training and evaluation used an NVIDIA GPU with CUDA and mixed precision.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
```

For ConvNeXt's CIFAKE run, create the CUDA 13.2 environment used in the report:

```bash
python -m venv .venv-gpu
.venv-gpu/bin/python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
.venv-gpu/bin/python -m pip install -r requirements-convnext.txt
```

For MambaVision, CNN-224, and all GenImage folds, use the CUDA 13.0 environment:

```bash
python -m venv .venv-mamba
.venv-mamba/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
.venv-mamba/bin/python -m pip install -r requirements-mamba.txt \
    'https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
.venv-mamba/bin/python -m pip check
```

The Mamba wheel requires CPython 3.12 on Linux x86-64. For other CUDA configurations,
use the [PyTorch installation instructions](https://pytorch.org/get-started/locally/)
and a compatible Mamba wheel. Recorded environments and hyperparameters are in
[configs/](configs/). Downloads of pretrained weights are cached under `data/.cache/`.

## Get and prepare data

Run these commands from the repository root with `.venv` active. CIFAKE is sufficient
for the CPU baseline. The data and training seeds are fixed at 42.

```bash
python -m pip install kaggle
./scripts/download_data.sh cifake
python prepare_data.py
```

Use a [configured Kaggle CLI](https://github.com/Kaggle/kaggle-cli) or download
[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
manually and place the original download at `archive.zip`. Preparation verifies
the archive and the tracked CIFAKE manifest and audit before installing the
extracted images. It preserves the official 20,000-image test set and removes
identical-pixel overlap between training and test. The remaining training pool is
split approximately 80/20 within each class. See the [CIFAKE project](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images) for dataset terms.

```bash
./scripts/download_data.sh genimage-test
python prepare_genimage.py

python -m pip install pyarrow==26.0.1
./scripts/download_data.sh genimage-train
python prepare_genimage_train.py
```

The downloader fetches the [GenImage test archive](https://huggingface.co/datasets/jzousz/GenImage/blob/71c983e6262684bc2c6b6af99582e8f568c259a5/genimage_test.zip)
(25.4 GB) and nine [pinned training shards](https://huggingface.co/datasets/naatee/genimage-subset-9/tree/435d4bab5387e8dbd0746f6c63d34c7e8467818f)
(about 4.7 GB combined). Allow additional disk space for the extracted samples.
The first preparation command extracts a balanced 10,000-image test sample.
The second builds the 8,000-image development sample, with 800 images for
validation and 7,200 images partitioned into five balanced folds. Both scripts
check against the tracked splits. See the [GenImage project](https://github.com/GenImage-Dataset/GenImage)
for dataset terms and citation information. Raw data lives outside Git.

## Train and evaluate

Every command uses seed 42. Training saves the configuration, epoch history, and
the checkpoint with the highest validation FAKE F1. Choose a new output path when
repeating a run. Evaluation uses REAL = 0 and FAKE = 1.

For the CPU baseline and the augmentation comparison:

```bash
python train.py --device cpu --output runs/cnn-baseline
python train.py --device cpu --augment --output runs/cnn-augmented
python evaluate.py runs/cnn-baseline/best.pt --batch-size 64
```

For the remaining CIFAKE runs:

```bash
common=(--device cuda --amp --augment --batch-size 16 --workers 2 --epochs 20 --lr 0.0001 --seed 42)
.venv-mamba/bin/python -u train.py --model small-cnn-224 "${common[@]}" --output runs/cnn-224
.venv-gpu/bin/python -u train.py --model convnextv2-tiny "${common[@]}" --output runs/convnextv2
.venv-mamba/bin/python -u train.py --model mambavision-t "${common[@]}" --output runs/mambavision
```

For GenImage cross-validation, each command trains and evaluates all five
held-out folds for one model. The fixed validation set selects the checkpoint
before the held-out fold is scored.

```bash
./scripts/train_genimage_folds.sh small-cnn-224
./scripts/train_genimage_folds.sh convnextv2-tiny
./scripts/train_genimage_folds.sh mambavision-t
```

### Final checkpoints and report evaluation

Download `checkpoints.tar.gz` and `SHA256SUMS` from the
[v1.0 release](https://github.com/Nocs782/ai-generated-image-detection/releases/tag/v1.0)
and place them in the repository root:

```bash
sha256sum -c SHA256SUMS
tar -xzf checkpoints.tar.gz
```

The archive supplies the five CIFAKE-trained checkpoints at epochs 20, 20, 20,
11, and 20, respectively, for CNN-32, CNN-32 + augmentation, CNN-224, ConvNeXt,
and MambaVision. It also supplies the GenImage fold checkpoints selected for
transfer to CIFAKE:

| Model | Fold | Epoch |
|---|---:|---:|
| CNN-224 | 4 | 15 |
| ConvNeXt V2-Tiny | 2 | 16 |
| MambaVision-T | 1 | 3 |

To evaluate a released checkpoint on CIFAKE with just the CPU setup:

```bash
python evaluate.py checkpoints/cnn-baseline/best.pt --batch-size 64
```

With the CIFAKE and GenImage test data plus all three environments in place, run
the report's final test evaluations in one command:

```bash
./scripts/evaluate_report.sh
```

This evaluates the five CIFAKE-trained checkpoints on CIFAKE and on GenImage
with both resize settings. It evaluates the three selected GenImage fold
checkpoints on CIFAKE. Fresh metrics are saved next to the extracted checkpoints.
The 32-pixel diagnostic keeps checkpoints, images, labels, and normalization
fixed and changes the resize pipeline.

## Saved results

- [Test metrics table](results/metrics.csv) and per-run metrics, confusion matrices,
  and epoch logs under [results/](results/).
- [CIFAKE learning curves](results/cifake-learning-curves.pdf) and a
  [results notebook](notebooks/results.ipynb) that summarizes the saved scores.
- [Run configurations](configs/) and [split manifests and audits](splits/).

ConvNeXt reached 98.20% accuracy on CIFAKE and 92.80% mean FAKE F1 over the five
GenImage folds. The 224 × 224 models achieved 47.24% to 50.10% accuracy with
standard resizing across the two transfer directions. Adding the 32 × 32 stage
increased CIFAKE-to-GenImage accuracy for those models by 9.39 to 10.80 percentage
points while reducing FAKE F1.

## Tests and lint

```bash
python -m unittest discover -s tests -v
python -m pip install ruff==0.17.6
ruff check --select E4,E7,E9,F .
```

The suite covers split reconstruction, duplicate handling, model and checkpoint
loading, augmentation, metrics, and cross-dataset preprocessing. Optional model
and CUDA checks run when their dependencies and hardware are available.
