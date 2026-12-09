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

## Dataset

Dataset: [Cat Emotions Classification Dataset by CATS](https://universe.roboflow.com/cats-xofvm/cat-emotions), licensed under CC BY 4.0.

- Training images: 502
- Validation images: 169
- Total images: 671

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
python train.py --data ./CatEmotions --model ViT
python train.py --data ./CatEmotions --aug strong --model ViT --lr 5e-4
```

ViT uses pretrained ViT-B/16 weights with a frozen encoder and a trainable
classification head. The weights download on first use. Use `--img-size 224`
(the default) for this model. To disable training augmentation, add `--aug none`.
Run `python train.py --help` to see all training options.

To add another model, define a builder in `models.py` that accepts `num_classes`
and `img_size`, then register it in `MODEL_BUILDERS`. Registered names become
available automatically through `--model`.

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
