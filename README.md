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

Original: [Cat Emotions Classification Dataset by CATS](https://universe.roboflow.com/cats-xofvm/cat-emotions), licensed under CC BY 4.0.

- Training images: 472
- Validation images: 168
- Total images: 640

We removed some of the picture that does not match our label descriptions.

[link](https://drive.google.com/drive/folders/1I05ivcjqH53FJsgWI1tjT3nbG3ZI_vfQ?usp=share_link)

### Test Dataset

[link](https://drive.google.com/drive/u/3/folders/1mMzxZGDdZW76yve9x_6-i0aGpZC3SZfM)

Collected by ourselves.

## ViT Baseline

- Model: Pretrained ViT-B/16
- Training strategy: Linear probing with a frozen encoder
- Input size: 224 × 224
- Batch size: 8
- Epochs: 15
- Learning rate: 1e-4
- Optimizer: AdamW
- Loss function: Cross-entropy loss

These settings describe the original baseline experiment, not the defaults of
`scripts/train.py`. No additional data cleaning, augmentation, or class balancing
was applied to that baseline.

## Training

Select a model with `--model` (currently `ViT`, also the default):

```bash
python -m scripts.train --data ./CatEmotions --model ViT
python -m scripts.train --data ./CatEmotions --aug strong --model ViT --lr 5e-4
```

ViT uses pretrained ViT-B/16 weights with a frozen encoder and a trainable
classification head. The weights download on first use. Use `--img-size 224`
(the default) for this model. To disable training augmentation, add `--aug none`.
Run `python -m scripts.train --help` to see all training options.

| Training argument | Default |
| --- | --- |
| `--data` | `./dataset` (expects `train/` and `valid/`) |
| `--model` | `ViT` |
| `--aug` | `strong` |
| `--lr` | `1e-4` |
| `--batch-size` | `16` |
| `--epochs` | `20` |
| `--img-size` | `224` |
| `--num-workers` | `2` |
| `--weights-dir` | `weights` |

### Training augmentation

Augmentation is applied online, generating fresh variations as training images
are loaded. There is one augmentation pipeline, enabled by default with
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
`strong` is the name of the single enabled pipeline; there is no `light` preset.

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

The best validation checkpoint is saved to `weights/ViT_best.pth`. Use
`--weights-dir <folder>` to select another output folder. Checkpoints include the
model name (`model_name`), weights (`model_state_dict`), class names
(`class_names`), image size (`img_size`), augmentation mode (`aug_mode`), epoch
(`epoch`), and validation accuracy (`val_accuracy`, stored as a fraction).
Training and validation accuracy are displayed as percentages with one decimal
place. Earlier checkpoints may not contain `aug_mode`; test evaluation does not
require that field.
Each run with the same model and weights directory overwrites that model's best
checkpoint. Weight files are ignored by Git.

To add another model, define a builder in `models.py` that accepts `num_classes`
and `img_size`, plus a `pretrained` flag (disable downloads when `False`), then
register it in `MODEL_BUILDERS`. Registered names become
available automatically through `--model`.

## Test Evaluation

Organize the dataset with the same class subfolders under each split:

```text
CatEmotions/
  train/<class_name>/*.jpg
  valid/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

Evaluate the saved checkpoint on the test split:

```bash
python -m scripts.evaluate --data ./CatEmotions --checkpoint weights/ViT_best.pth
```

The evaluator restores the model and image
size from the checkpoint and checks that test classes match the training class
mapping. Test images use deterministic resizing and normalization without
augmentation. Evaluation does not download pretrained weights or train the model.
The test split is used only by this separate evaluator; validation selects the
best checkpoint during training.

Use a checkpoint produced by the current training entry point. The legacy
baseline's `weights/vit_baseline.pth` contains only a state dictionary and is not
compatible with this evaluator.

## Code Layout

```text
Cat-Emotion-Detection/
├── scripts/
│   ├── __init__.py
│   ├── train.py         # Train a model and save the best checkpoint
│   ├── evaluate.py      # Evaluate a checkpoint on the test split
│   └── vit_baseline.py  # Original standalone ViT experiment
├── weights/             # Saved model checkpoints (ignored by Git)
├── models.py            # Model builders and registry
├── data_loader.py       # Training, validation, and test loaders
├── metrics.py           # Shared validation/test inference and metrics
├── requirements.txt
└── README.md
```

Run scripts from the project root with `python -m scripts.<name>`. For example,
`python -m scripts.vit_baseline` runs the original baseline. Training and test
evaluation each have a single entry point in `scripts/`; shared code lives in
the root modules.

## Evaluation Metrics

- Overall accuracy
- Per-class accuracy
- Balanced accuracy
- Macro F1-score
- Confusion matrix

## Future Work

- KNN baseline
- CNN-based classification
- Dataset cleaning and augmentation
- Partial and full ViT fine-tuning
- Evaluation on independently collected cat photos
