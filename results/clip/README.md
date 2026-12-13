# CLIP experiment results

OpenAI CLIP ViT-B/32, with 502 Roboflow training images, 169 Roboflow validation
images, and 75 separately collected test images. Training and inference used
fixed CLIP preprocessing. The supervised adapter runs used seed 42, with the
checkpoint selected by validation accuracy. The zero-shot and few-shot runs
used frozen CLIP without updating weights.

## Zero-shot and supervised

| Method | Validation accuracy | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| Zero-shot, class names | 52.1% | 38.7% (29/75) | 0.362 |
| Zero-shot, guideline | 23.7% | 24.0% (18/75) | 0.169 |
| Supervised, class names | 74.0% | 36.0% (27/75) | 0.364 |
| Supervised, guideline | 73.4% | 42.7% (32/75) | 0.418 |

## Few-shot

Accuracy means and standard deviations across 10 support draws. The image/text
runs reuse the same support examples and average the image and text cosine
scores with equal weight. The weights were fixed before evaluating.

| Shots per class | Text | Validation accuracy | Test accuracy |
| ---: | --- | ---: | ---: |
| 1 | Images only | 31.0% ± 9.1 | 18.3% ± 4.9 |
| 1 | Class names | 39.9% ± 7.7 | 24.0% ± 3.4 |
| 1 | Guideline | 36.4% ± 8.3 | 20.1% ± 6.0 |
| 5 | Images only | 51.5% ± 4.5 | 24.0% ± 6.3 |
| 5 | Class names | 59.5% ± 4.3 | 32.7% ± 5.7 |
| 5 | Guideline | 51.4% ± 2.1 | 25.7% ± 5.3 |
| 10 | Images only | 58.3% ± 4.2 | 29.3% ± 6.7 |
| 10 | Class names | 64.4% ± 2.9 | 38.5% ± 5.0 |
| 10 | Guideline | 56.1% ± 3.2 | 30.4% ± 4.9 |

The 10-shot class-name run improved mean validation accuracy over the zero-shot
class-name run. Their test accuracy was similar. Both supervised adapters missed
all 14 Normal test images. The 75-image test set and single supervised seed
limit the conclusions about relative performance.

The [image-only results](clip_fewshot_prototypes.json) contain support draws.
The [image/text results](clip_fewshot_image_text.json) use the same seed and shot
keys. Supervised history JSONs retain the local cache path originally passed as
the model argument. The pretrained model is OpenAI CLIP ViT-B/32.
