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
The cat arches its back, raises its fur, and opens its eyes wide. It often opens its mouth and lets out a low growl.

### Disgusted
The cat usually crouches with its head lowered and its neck extended. Some cats open their mouths and stick out their tongues while retching or vomiting.

### Happy
When relaxed and content, the cat may have slightly narrowed eyes, naturally upright ears, and a relaxed face and body. When playful, it may stare intently at something with wide, round eyes and dilated pupils.

### Normal
Use when the cat is calmly sitting, standing, resting, or looking around with a relaxed face and body.

### Sad
The cat may lower its head, look down, and hold its ears slightly to the sides. It may also seem less active or engaged than usual.

### Scared
The cat’s body is tense, its ears are pinned tightly back against its head, and its eyes are wide and round. It may arch its back with its fur raised or crouch and tuck its body in.

### Surprised
Use when a sudden event prompts a brief flinch or quick head turn. Wide eyes can support the label when the trigger is known.


## Dataset

Train/Val Dataset: [Cat Emotions Classification Dataset by CATS](https://universe.roboflow.com/cats-xofvm/cat-emotions), licensed under CC BY 4.0.

- Training images: 502
- Validation images: 169
- Total images: 671

Test Dataset: [link](https://drive.google.com/drive/u/3/folders/1mMzxZGDdZW76yve9x_6-i0aGpZC3SZfM)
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

No additional data cleaning, augmentation, or class balancing is applied to the baseline.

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

The best validation checkpoint is saved to `weights/ViT_best.pth`. Use
`--weights-dir <folder>` to select another output folder. Checkpoints include the
model name, weights, class names, image size, epoch, and validation accuracy.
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
