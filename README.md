# Cat Emotion Classification

## Project Overview

This project aims to classify a cat's apparent emotional state from an RGB image using machine learning.

## Emotion Classes

- Angry
- Disgusted
- Happy
- Normal
- Sad
- Scared
- Surprised

## Cat Emotion Labeling Guide


### Angry
The cat may have its mouth open with its teeth exposed, as if hissing. Its ears may turn sideways or back, and its eyes may narrow, giving its face a tense or displeased expression.

### Disgusted
The cat may crouch with its head lowered and neck extended. Its mouth may be open, with its tongue sticking out or its face appearing tense, as if gagging.

### Happy
The cat may have softly narrowed eyes, naturally upright ears, and a relaxed face and body. A playful cat may have wide eyes, forward-facing ears, and an engaged posture.

### Normal
The cat is calmly sitting, standing, lying down, or looking around. Its face and body appear relaxed, with its ears in a natural position.

### Sad
The cat may hold its head low, look downward, and position its ears slightly to the sides. Its posture may appear slumped or withdrawn, though these signs alone do not confirm sadness.

### Scared
The cat may arch its back with its fur puffed up, or crouch low with its body tucked in. Its ears may be flattened against its head, and its eyes may be wide with dilated pupils.

### Surprised
The cat may have wide, round eyes, ears pointing forward, and a raised head. Its mouth may be slightly open, and its posture may appear alert or tense.


## Dataset

### Train/Val Dataset

The [original Roboflow dataset](https://universe.roboflow.com/cats-xofvm/cat-emotions)
(CC BY 4.0) has 502 training images and 169 validation images.

The [filtered dataset listed on main](https://drive.google.com/drive/folders/1I05ivcjqH53FJsgWI1tjT3nbG3ZI_vfQ?usp=share_link)
has 472 training and 168 validation images. The published CLIP retraining
experiment used a separate snapshot with 476 training and 165 validation
images. See [CLIP experiment results](results/clip/README.md) for each run's
data source.

### Test Dataset

[link](https://drive.google.com/drive/u/3/folders/1mMzxZGDdZW76yve9x_6-i0aGpZC3SZfM)

Collected by ourselves.

The Roboflow images are used for training and validation only; final evaluation
uses only the self-collected test set (place it in `CatEmotions/test/`).

Organize the dataset with the same class subfolders under each split:

```text
CatEmotions/
  train/<class_name>/*.jpg
  valid/<class_name>/*.jpg
  test/<class_name>/*.jpg     # self-collected; a class may be missing or empty
```

## Results

### Roboflow validation set (no self-collected test set yet)

All numbers below are on the Roboflow validation split (169 images, so one image
is 0.6 percentage points). Validation accuracy was also used to choose
hyperparameters and the best epoch, so it is optimistic. Final numbers will come
from the self-collected test set and will be added here.

Trained on an RTX 5080 (each end-to-end run takes about one minute). Always
predicting the largest class (Happy, 37 of 169) would score 21.9%.

| Method | Trainable params | Val acc. (best epoch / setting) | Val balanced acc. | Val acc. (mean of last 5 epochs) |
|---|---|---|---|---|
| KNN on raw pixels, 32x32 (baseline, k=31) | 0 | 18.3% | 20.4% | - |
| KNN on frozen ResNet-50 features (k=9) | 0 | 40.2% | 41.1% | - |
| KNN on frozen ViT-B/16 features (k=3) | 0 | 38.5% | 39.9% | - |
| Logistic regression on frozen ResNet-50 features (C=0.003) | - | 53.8% | 58.1% | - |
| Logistic regression on frozen ViT-B/16 features (C=0.03) | - | 63.3% | 63.8% | - |
| Logistic regression on frozen ConvNeXt-T features (C=0.03) | - | 64.5% | 65.3% | - |
| ViT-B/16 linear probe, no augmentation (`ViT_noaug`) | 5K | 62.1% | 63.0% | 60.4% |
| ViT-B/16 linear probe, strong augmentation (`ViT`) | 5K | 61.5% | 62.3% | 59.8% |
| ViT-B/16, last 2 blocks fine-tuned (`ViT_u2`) | 14.2M | 62.7% | 65.9% | 61.2% |
| `ViT_u2` + class-weighted loss (`ViT_u2_cw`) | 14.2M | 62.7% | 64.2% | 61.5% |
| ViT-B/16, last 4 blocks fine-tuned (`ViT_u4`) | 28.4M | 66.3% | 66.9% | 65.2% |
| ViT-B/16, last 6 blocks fine-tuned (`ViT_u6`) | 42.5M | 70.4% | 70.7% | 67.5% |
| **ViT-B/16, last 8 blocks fine-tuned (`ViT_u8`)** | 56.7M | **69.2%** | **69.4%** | **68.5%** |
| ResNet-50, last stage fine-tuned (`ResNet50_u1`) | 15.0M | 66.3% | 68.0% | 65.0% |
| ConvNeXt-T, last stage fine-tuned (`ConvNeXt-T_u1`) | 15.5M | 66.9% | 68.8% | 61.1% |

The strongest configurations were retrained with two more random seeds (mean ±
standard deviation over 3 seeds):

| Config | Val acc. (best epoch) | Val acc. (mean of last 5 epochs) |
|---|---|---|
| `ViT_u8` | **69.6% ± 1.2%** | 65.0% ± 3.1% |
| `ViT_u6` | 68.4% ± 2.1% | 64.7% ± 2.5% |
| `ResNet50_u1` | 67.1% ± 1.4% | 64.9% ± 1.0% |
| `ViT_u4` | 65.7% ± 0.6% | 63.4% ± 1.8% |
| `ConvNeXt-T_u1` | 65.3% ± 1.5% | 60.6% ± 2.5% |

Fine-tuning settings: AdamW, head lr 5e-4 (ViT) or 1e-3 (CNNs), unfrozen backbone
layers at 0.05x (ViT) or 0.1x (CNNs) of that, cosine schedule, label smoothing
0.1, weight decay 0.01, batch size 16, 20 epochs, strong augmentation, best epoch
kept by validation accuracy. Full settings for every run are in
[`results/validation_summary.md`](results/validation_summary.md) and
`results/<run>_history.json`.

Findings:

- **Pretrained features are essential.** With the same KNN classifier, raw pixels
  reach 18.3% (below always guessing Happy) and pretrained features about 40%.
  A tuned linear classifier on frozen features reaches about 64%.
- **Fine-tuning more ViT blocks helps, with diminishing returns.** Best-epoch
  accuracy rises from about 62% (head only) to 63%, 66%, 68% and 70% with 2, 4,
  6 and 8 blocks unfrozen. On the last-5-epoch average, 4, 6 and 8 blocks differ
  by less than the seed-to-seed spread.
- **The top configurations are not separable on validation.** `ViT_u8`, `ViT_u6`
  and `ResNet50_u1` differ by 1 to 2.5 points, while the same configuration
  varies by several points across seeds.
- **ConvNeXt-T peaks early and then degrades** (last-5 average 60.6%); its first
  run's 66.9% was a favorable peak.
- **All fine-tuned models overfit:** training accuracy reaches 99 to 100% while
  validation plateaus around 65 to 70%, usually by epoch 4 to 7. ResNet-50 is
  the most stable across epochs and seeds.
- **Augmentation and class weighting did not help** here (the training set is
  roughly balanced across classes).

**Model selection (made on validation, before looking at the test set):**
`ViT_u8` (`weights/ViT_u8_best.pth`, seed 42) is the proposed model, as it has
the highest seed-averaged validation accuracy. `ResNet50_u1` is kept as the CNN
comparison, and the KNN pixel baseline, frozen-feature classifiers and the ViT
linear probe are the other comparisons on the test set.

Training curves: [`ViT_u8`](results/ViT_u8_training.png),
[`ResNet50_u1`](results/ResNet50_u1_training.png),
[`ConvNeXt-T_u1`](results/ConvNeXt-T_u1_training.png). Hyperparameter sweeps and
confusion matrices for the classical baselines are in `results/`. Console logs of
every run are in `results/logs/`.

To reproduce:

```bash
python -m scripts.run_experiments --data CatEmotions
python -m scripts.run_experiments --data CatEmotions --phases 2 3 --only ViT_u4 ViT_u6 ViT_u8 ResNet50_u1 ConvNeXt-T_u1 --seeds 1 2 --skip-existing
```

### Self-collected test set

To be added.

## Setup

Windows (PowerShell) with an NVIDIA GPU; `nvidia-smi` should report CUDA 13.0 or newer (needed for RTX 50-series):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy pandas matplotlib scikit-learn scipy Pillow
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
```

Then run the commands below with `.venv\Scripts\python` in place of `python`.
macOS / Linux: `python -m venv .venv && .venv/bin/pip install -r requirements.txt`.

## Models

| Name | Type | What is trained |
|---|---|---|
| `knn-pixels32` | KNN on raw pixels (32×32 RGB, standardized) | nothing; k and weighting chosen on valid |
| `knn-<backbone>` | KNN on frozen pretrained features (cosine) | nothing; k and weighting chosen on valid |
| `logreg-<backbone>` | Logistic regression on frozen pretrained features | linear classifier; C and class weighting chosen on valid |
| `ViT`, `ResNet50`, `ConvNeXt-T` | Pretrained network, end to end with `scripts.train` | new head (`--unfreeze 0`), or head + last N blocks/stages (`--unfreeze N`) |

Backbones (`--model` / `--features`): `ViT` (ViT-B/16), `ResNet50`, `ConvNeXt-T`,
all ImageNet-pretrained from torchvision. Weights download on first use.

## Training

```bash
python -m scripts.train --data ./CatEmotions --model ViT
python -m scripts.train --data ./CatEmotions --model ViT --unfreeze 2 --lr 5e-4 --backbone-lr-mult 0.05 --scheduler cosine --label-smoothing 0.1
python -m scripts.train --data ./CatEmotions --model ResNet50 --unfreeze 1 --lr 1e-3 --scheduler cosine
```

Main options (`python -m scripts.train --help` lists all):

- `--unfreeze N`: 0 = linear probe with a frozen backbone (default). N > 0 also
  fine-tunes the last N ViT encoder blocks (of 12) or CNN stages (of 4).
- `--lr` is the head's learning rate; unfrozen backbone layers use
  `lr * --backbone-lr-mult` (default 0.1).
- `--aug none|strong`, `--weight-decay`, `--label-smoothing`, `--class-weights`
  (inverse-frequency loss weights), `--scheduler none|cosine`, `--seed`.
- `--device auto` picks CUDA, then Apple MPS, then CPU.
- `--tag` adds a suffix to the run name, e.g. `--tag cw`.

Frozen layers, including their BatchNorm statistics, stay in evaluation mode
during training.

The run name is `<model>[_u<N>][_<tag>]`, e.g. `ViT`, `ViT_u2`, `ViT_u2_cw`.
The best validation checkpoint is saved to `weights/<run>_best.pth` (weights are
ignored by Git), and the training curves to `results/<run>_training.png` and
`results/<run>_history.json`. Checkpoints include the model name, number of
unfrozen blocks, weights, class names, image size, epoch, validation accuracy and
the training arguments.

To add another backbone, define a builder in `models.py` that accepts
`num_classes`, `img_size`, `pretrained` and `unfreeze`, replaces its final linear
layer with `_replace_head`, and register it in `MODEL_BUILDERS`. It then works with
`--model`, `--features` and the evaluator.

### Training augmentation

Augmentation is applied online, generating fresh variations as training images
are loaded. The current ViT and CNN trainer enables this pipeline by default with
`--aug strong`. The pipeline applies these steps in order:

| Step | Settings |
| --- | --- |
| Resize | `--img-size` × `--img-size`, bilinear interpolation with antialiasing |
| Random resized crop | 50% chance; retain 90–100% of resized image area; aspect ratio 0.95–1.05 |
| Horizontal flip | 50% chance |
| Random affine | Rotation within ±8°; horizontal/vertical translation up to 3% of image dimensions |
| Color jitter | 80% chance; brightness/contrast factors 0.8–1.2, saturation factors 0.85–1.15, hue shift within ±0.02 |
| Gaussian blur | 10% chance; 3 × 3 kernel, sigma 0.1–0.6 |
| Tensor conversion and normalization | ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)` |

`--aug none` applies only resizing, tensor conversion, and normalization.

The pipeline limits geometric changes to help preserve facial and ear cues.
Affine transforms use ImageNet mean-colored borders. Validation and test images
always use resizing and normalization only.

Compare augmentation against no augmentation using validation accuracy, keeping
other training settings the same. Save each experiment separately:

```bash
python -m scripts.train --data ./CatEmotions --aug none --weights-dir weights/none
python -m scripts.train --data ./CatEmotions --aug strong --weights-dir weights/strong
```

Improved accuracy must be confirmed experimentally. Select the training setup
using validation results before evaluating the selected checkpoint on the test set.

## Classical baselines on fixed features

```bash
python -m scripts.frozen_features --data ./CatEmotions --features pixels --classifier knn      # proposal baseline
python -m scripts.frozen_features --data ./CatEmotions --features ResNet50 --classifier knn
python -m scripts.frozen_features --data ./CatEmotions --features ViT --classifier logreg
```

Features are extracted once and cached in `features_cache/`, so these runs take
seconds after the first one and work on a CPU. The script sweeps k (KNN) or C
(logistic regression) with and without class balancing, selects the setting with
the best validation accuracy, and evaluates it on valid and test. The validation
numbers are therefore optimistic; use test for the final comparison.

## Test Evaluation

```bash
python -m scripts.evaluate --data ./CatEmotions --checkpoint weights/ViT_u2_best.pth
python -m scripts.evaluate --data ./CatEmotions --checkpoint weights/ViT_u2_best.pth --split valid
```

The evaluator restores the model, unfrozen layers and image size from the
checkpoint and uses the training class order. Test folders must be a subset of
the training classes (names are case-sensitive); a class with no test images is
reported as N/A. Test images use deterministic resizing and normalization without
augmentation. Evaluation does not download pretrained weights or train the model.

Every evaluation (here and in `scripts.frozen_features`) writes to `results/`:

- `<run>_<split>_preds.csv`: one row per image with label, prediction and class probabilities
- `<run>_<split>_metrics.json`: accuracy, balanced accuracy, macro F1, per-class accuracy, confusion matrix
- `<run>_<split>_confusion.png`: confusion matrix

Use a checkpoint produced by the current training entry point. The legacy
baseline's `weights/vit_baseline.pth` contains only a state dictionary and is not
compatible with this evaluator.

## Comparing models

```bash
python -m scripts.compare results/knn-pixels32_test_preds.csv results/logreg-ViT_test_preds.csv \
    results/ViT_u2_test_preds.csv --reference ViT_u2 --valence --out results/test_comparison.md
python -m scripts.summarize_runs        # results/validation_summary.md
```

`scripts.compare` checks that all files cover the same images with the same
labels, then reports accuracy with a 95% bootstrap confidence interval, balanced
accuracy and macro F1, and runs exact McNemar tests on each pair (paired on the
same images, Holm-corrected). `--reference NAME` tests one model against each
other model only, which keeps the number of tests small. `--valence` adds 3-way
accuracy after grouping emotions into positive (Happy), neutral (Normal,
Surprised) and negative (Angry, Disgusted, Sad, Scared).

McNemar tests the variation from the choice of test images. To also show the
variation from training randomness, retrain the final configuration with a few
seeds (`--seed 1 --tag seed1`, ...) and report the spread.

`scripts.summarize_runs` collects the validation results of every run (settings,
trainable parameters, best epoch, training time) into one table.

## Full experiment plan

```bash
python -m scripts.run_experiments --data ./CatEmotions
python -m scripts.run_experiments --data ./CatEmotions --phases 1        # CPU-friendly part only
python -m scripts.run_experiments --data ./CatEmotions --skip-existing   # resume, or add test results later
```

Phase 1 runs the classical baselines (CPU is fine). Phase 2 trains the
end-to-end variants (augmentation, number of unfrozen blocks, backbone, class
weighting) and wants a GPU or Apple MPS. Phase 3 writes
`results/validation_summary.md` and, if `CatEmotions/test/` exists,
`results/test_comparison.md`. Every run's console output is saved to
`results/logs/`. When the test set arrives later, rerun with `--skip-existing`:
networks are not retrained, only evaluated on test. If the GPU runs out of
memory, add `--batch-size 8`.

## Demo

```bash
python -m scripts.predict --checkpoint weights/ViT_u2_best.pth my_cat.jpg
python -m scripts.predict --checkpoint weights/ViT_u2_best.pth photos/ --figure-dir results/demo
```

Prints the top classes with probabilities; `--figure-dir` saves each photo next
to a bar chart of the predicted probabilities.

## Original ViT Baseline

`python -m scripts.vit_baseline` is the first standalone experiment:

- Model: Pretrained ViT-B/16
- Training strategy: Linear probing with a frozen encoder
- Input size: 224 × 224
- Batch size: 8
- Epochs: 30
- Learning rate: 5e-4
- Optimizer: AdamW
- Loss function: Cross-entropy loss
- Best validation accuracy: about 60% (`vit_baseline_training.png`, `vit_baseline_confusion_matrix.png`)

No additional data cleaning, augmentation, or class balancing is applied to this
baseline. The `ViT_noaug` run in `scripts/run_experiments.py` reproduces it with
the shared training script.

## Code Layout

```text
Cat-Emotion-Detection/
├── scripts/
│   ├── __init__.py
│   ├── train.py             # Train a network and save the best checkpoint and curves
│   ├── evaluate.py          # Evaluate a checkpoint on test (or another split)
│   ├── frozen_features.py   # KNN / logistic regression on pixels or frozen features
│   ├── compare.py           # Bootstrap CIs and McNemar significance tests
│   ├── summarize_runs.py    # Validation results of all runs in one table
│   ├── predict.py           # Predict emotions for new photos (demo)
│   ├── run_experiments.py   # Full experiment plan (all platforms)
│   └── vit_baseline.py      # Original standalone ViT experiment
├── weights/                 # Saved model checkpoints (ignored by Git)
├── results/                 # Curves, prediction files, metrics, comparison tables
├── models.py                # Model builders, registry, freezing and checkpoint loading
├── features.py              # Pixel and frozen-backbone features with caching
├── data_loader.py           # Training, validation, and test loaders
├── metrics.py               # Shared inference, metrics, prediction files and plots
├── utils.py                 # Device selection and seeding
├── requirements.txt
└── README.md
```

Run scripts from the project root with `python -m scripts.<name>`.

## Evaluation Metrics

- Overall accuracy, with a 95% bootstrap confidence interval
- Per-class accuracy
- Balanced accuracy (mean of per-class accuracies over the classes present)
- Macro F1-score
- Confusion matrix
- Exact McNemar test between models (paired, Holm-corrected)
- Optional 3-way valence accuracy

## Future Work

- Dataset cleaning (near-duplicate removal) before training
- Evaluation on independently collected cat photos

## Supervised CLIP experiment

Use Python 3.10 or newer and install `requirements.txt`. Place the Roboflow
export in `CatEmotions/train/<class>/` and `CatEmotions/valid/<class>/`.

```bash
python -m scripts.train_clip --data ./CatEmotions --text guideline
python -m scripts.train_clip --data ./CatEmotions --text names
```

Both runs freeze the pretrained CLIP ViT-B/32 encoders and fit an image
adapter using the training labels. The first uses the full class descriptions
in `guideline.txt`. The second uses class-name prompts with the same training
defaults. Each run selects its checkpoint by validation accuracy and saves
the adapter, class descriptions, training history, accuracy, balanced accuracy,
macro F1, and confusion matrix under `results/clip/`. The first run downloads
the pretrained CLIP weights.

### Zero-shot, few-shot, and independent test evaluation

```bash
python -m scripts.clip_baselines --data CatEmotions --test CatEmotions/test
python -m scripts.evaluate_clip --test CatEmotions/test --checkpoint results/clip/clip_guideline_seed42.pth
python -m scripts.evaluate_clip --test CatEmotions/test --checkpoint results/clip/clip_names_seed42.pth
```

The few-shot experiments use 1, 5, or 10 images per class from the Roboflow
training split with 10 random seeds. They compare image prototypes alone and
equal-weight image/text cosine scores using class names or the full guideline.
Recorded metrics and results are in [the CLIP results summary](results/clip/README.md).

## Local web demo

Install `requirements.txt`, then start the app from the project root. The
repository includes the [trained guideline adapter](results/clip/eMEOWtion2_retrain/clip_guideline_strong_seed42.pth).
The first run loads the pretrained CLIP backbone from the local cache or Hugging Face.

```bash
python -m scripts.serve_clip
```

Open http://127.0.0.1:8765. The default checkpoint is the updated-data
guideline + strong adapter. Use `--checkpoint` to choose another trained CLIP
adapter or `--model` to point to a local pretrained CLIP model directory.
The server binds to loopback and processes uploaded photos in memory.
The bundled photo is [So happy smiling cat](https://commons.wikimedia.org/wiki/File:So_happy_smiling_cat.jpg)
by Yumi Kimura, licensed under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).
