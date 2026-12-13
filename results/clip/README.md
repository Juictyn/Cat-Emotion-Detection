# CLIP experiment results

All experiments use OpenAI CLIP ViT-B/32. The **pre-filtering** training split
is the original 502-image Roboflow split. The **post-filtering** training split
is the 476-image split in the updated eMEOWtion folder. The first two tables
report results on the original 169-image validation set and 75-image test set.
The supervised adapters use seed 42 and select checkpoints by validation
accuracy. Zero-shot and few-shot leave CLIP weights frozen.

## Zero-shot and supervised

| Method | Training data | Validation accuracy | Test accuracy | Test macro F1 |
| --- | --- | ---: | ---: | ---: |
| Zero-shot, class names | None | 52.1% | 38.7% (29/75) | 0.362 |
| Zero-shot, guideline | None | 23.7% | 24.0% (18/75) | 0.169 |
| Supervised, class names | Pre-filtering (502 images) | 74.0% | 36.0% (27/75) | 0.364 |
| Supervised, guideline | Pre-filtering (502 images) | 73.4% | 42.7% (32/75) | 0.418 |

## Few-shot

Accuracy means and standard deviations across 10 support draws. The image/text
runs reuse the same support examples sampled from the 502-image training pool.
They average the image and text cosine
scores with equal weight. The weights were fixed before evaluating.

| Shots per class | Text | Support image source | Validation accuracy | Test accuracy |
| ---: | --- | --- | ---: | ---: |
| 1 | Images only | Pre-filtering Roboflow train split | 31.0% ± 9.1 | 18.3% ± 4.9 |
| 1 | Class names | Pre-filtering Roboflow train split | 39.9% ± 7.7 | 24.0% ± 3.4 |
| 1 | Guideline | Pre-filtering Roboflow train split | 36.4% ± 8.3 | 20.1% ± 6.0 |
| 5 | Images only | Pre-filtering Roboflow train split | 51.5% ± 4.5 | 24.0% ± 6.3 |
| 5 | Class names | Pre-filtering Roboflow train split | 59.5% ± 4.3 | 32.7% ± 5.7 |
| 5 | Guideline | Pre-filtering Roboflow train split | 51.4% ± 2.1 | 25.7% ± 5.3 |
| 10 | Images only | Pre-filtering Roboflow train split | 58.3% ± 4.2 | 29.3% ± 6.7 |
| 10 | Class names | Pre-filtering Roboflow train split | 64.4% ± 2.9 | 38.5% ± 5.0 |
| 10 | Guideline | Pre-filtering Roboflow train split | 56.1% ± 3.2 | 30.4% ± 4.9 |

The 10-shot class-name run improved mean validation accuracy over the zero-shot
class-name run. Their test accuracy was similar. Both supervised adapters missed
all 14 Normal test images. The 75-image test set and single supervised seed
limit the conclusions about relative performance.

The [image-only results](clip_fewshot_prototypes.json) contain support draws.
The [image/text results](clip_fewshot_image_text.json) use the same seed and shot
keys. Supervised history JSONs retain the local cache path originally passed as
the model argument. The pretrained model is OpenAI CLIP ViT-B/32.

## Retraining on the updated eMEOWtion dataset

This experiment trains two new adapters on the updated 476-image training
split, selects epochs on 165 validation images, and evaluates on 83 test
images. Both runs freeze CLIP, use seed 42, and train for 20 epochs. For each
training image, the adapter samples from the original view and two fixed
random views from the historical CLIP strong pipeline (random resized crop,
flip, ±15° rotation, and ±15% color jitter) with CLIP normalization. Validation and test images use deterministic preprocessing.

```bash
python -m scripts.clip_augmentation --supervised-only --augmentation strong \
  --data "/path/to/441 final project eMEOWtion-2/Cat Emotions" \
  --test "/path/to/441 final project eMEOWtion-2/test" \
  --output results/clip/eMEOWtion2_retrain/metrics.json
```

| Text input | Training data | Selected epoch | Validation accuracy | Test accuracy | Test macro F1 | Test Normal recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Class names | Post-filtering (476 images) | 1 | 79.4% (131/165) | 32.5% (27/83) | 0.362 | 11.1% (2/18) |
| Updated guideline | Post-filtering (476 images) | 2 | 78.2% (129/165) | 42.2% (35/83) | 0.448 | 22.2% (4/18) |

The [metrics file](eMEOWtion2_retrain/metrics.json) records the prompts,
training histories, and confusion matrices. Download the
[guideline adapter checkpoint](eMEOWtion2_retrain/clip_guideline_strong_seed42.pth)
or the [class-name adapter checkpoint](eMEOWtion2_retrain/clip_names_strong_seed42.pth).
Each checkpoint pairs with the pretrained `openai/clip-vit-base-patch32`
backbone, which the inference script downloads on first use unless it is cached.
Earlier experiments in this document used the guideline from commit `7320b3c`.
