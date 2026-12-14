# Cat Emotion Classification

We classify the apparent expression of a cat in an RGB photo as Angry, Disgusted, Happy, Normal, Sad, Scared or Surprised. These labels describe human judgments of a photo. They do not establish the animal's internal state.

## Final results

**Our final model is a CLIP ViT-B/32 image adapter whose class prototypes are the descriptions in `guideline.txt`.** It scored 42.17% (35 of 83) on our self-collected test photos, with 44.67% balanced accuracy and 0.448 macro F1. We chose CLIP on validation: both CLIP adapters (78.18% and 79.39% on the 165 revised validation images) beat every ImageNet model (at most 69.70%). The two prompt variants differ by two validation images, so validation does not separate them.

| Model (trained on the revised data with augmentation) | Validation | Test (83 photos) |
|---|---:|---:|
| **CLIP adapter, guideline prompts (final)** | **78.18%** | **42.17%** |
| CLIP adapter, class-name prompts | 79.39% | 32.53% |
| ViT-B/16, last 2 blocks fine-tuned | 63.03% | 31.33% |
| ViT-B/16, last 8 blocks fine-tuned | 69.70% | 24.10% |
| Logistic regression on frozen ViT | 63.03% | 24.10% |
| KNN on 32x32 pixels | 19.39% | 14.46% |
| Always predict Normal | n/a | 21.69% |

Chance is 14.29%. CLIP details are in [the CLIP results summary](results/clip/README.md) and [its metrics file](results/clip/eMEOWtion2_retrain/metrics.json). The [web demo](#local-web-demo) runs the final adapter.

### ImageNet ViT and classical baselines

Among the ImageNet-based models, ViT-B/16 with the last two blocks fine-tuned on the revised data with augmentation scored highest on the 83 test photos. It classified 26 correctly (31.33%), compared with 20 (24.10%) for the same architecture trained on the original images without augmentation. It also had the highest balanced accuracy (33.59%) and macro F1 (28.43%) among these models.

[All 16 runs](results/original_vs_revised/runs.csv) · [Paired test results](results/original_vs_revised/comparison.csv) · [Model weights](results/original_vs_revised/weights) · [Curves, predictions and metrics](results/original_vs_revised)

### Test accuracy by training strategy

The last column measures revised minus original accuracy in percentage points, calculated before rounding. Both groups used the same 83 test files and labels.

| Model | Original, no augmentation | Revised + augmentation | Change (pp) |
|---|---:|---:|---:|
| KNN on 32x32 pixels (k=31) | 10.84% | 14.46% | +3.61 |
| KNN on frozen ViT (k=3) | 12.05% | 15.66% | +3.61 |
| Logistic regression on frozen ViT (C=0.03) | 22.89% | 24.10% | +1.20 |
| ViT linear probe | 25.30% | 27.71% | +2.41 |
| ViT last 2 blocks | 24.10% | 31.33% | +7.23 |
| ViT last 4 blocks | 25.30% | 24.10% | -1.20 |
| ViT last 6 blocks | 21.69% | 24.10% | +2.41 |
| ViT last 8 blocks | 20.48% | 24.10% | +3.61 |
| **Mean across models** | **20.33%** | **23.19%** | **+2.86** |

Seven of eight models improved on this test set. The largest gain came from unfreezing two blocks (+7.23 points). Unfreezing four blocks was the only setting that declined, by one correct prediction. The mean gives each model equal weight.

### What changed with fine-tuning depth?

On the revised data, validation accuracy rose from 63.03% at two blocks to 69.70% at eight. Test accuracy fell from 31.33% to 24.10%. The four-, six- and eight-block models each got 20 test photos right. The eight-block validation-to-test gap was 45.60 points. This pattern is consistent with overfitting or differences between data sources. The experiment cannot distinguish those explanations.

For the two-block revised model, recall ranged from 8/10 for Scared to 1/18 for Normal. A classifier that always predicts Normal would get 18/83 (21.69%) correct.

| Training and validation, best test run | Test confusion matrix |
|---|---|
| ![Two-block learning curves](results/original_vs_revised/ViT_u2_aug_training.png) | ![Two-block confusion matrix](results/original_vs_revised/ViT_u2_aug_test_confusion.png) |

### All 16 runs

Validation accuracy uses the selected checkpoint for neural networks. Balanced accuracy averages recall over classes. Macro F1 gives each class equal weight. All scores below are percentages.

| Model | Training group | Val accuracy | Test accuracy | Test balanced accuracy | Test macro F1 |
|---|---|---:|---:|---:|---:|
| KNN on 32x32 pixels (k=31) | Original | 18.93% | 10.84% | 10.61% | 9.11% |
| KNN on 32x32 pixels (k=31) | Revised + aug | 19.39% | 14.46% | 14.91% | 11.40% |
| KNN on frozen ViT (k=3) | Original | 38.46% | 12.05% | 12.55% | 11.60% |
| KNN on frozen ViT (k=3) | Revised + aug | 40.61% | 15.66% | 16.57% | 14.72% |
| Logistic regression on frozen ViT (C=0.03) | Original | 65.09% | 22.89% | 24.83% | 22.74% |
| Logistic regression on frozen ViT (C=0.03) | Revised + aug | 63.03% | 24.10% | 25.75% | 24.04% |
| ViT linear probe | Original | 54.44% | 25.30% | 26.94% | 23.28% |
| ViT linear probe | Revised + aug | 53.94% | 27.71% | 29.56% | 25.43% |
| ViT last 2 blocks | Original | 62.13% | 24.10% | 26.39% | 24.57% |
| ViT last 2 blocks | Revised + aug | 63.03% | 31.33% | 33.59% | 28.43% |
| ViT last 4 blocks | Original | 64.50% | 25.30% | 27.92% | 24.24% |
| ViT last 4 blocks | Revised + aug | 66.06% | 24.10% | 26.26% | 22.26% |
| ViT last 6 blocks | Original | 66.86% | 21.69% | 23.87% | 20.46% |
| ViT last 6 blocks | Revised + aug | 69.09% | 24.10% | 25.78% | 23.21% |
| ViT last 8 blocks | Original | 66.86% | 20.48% | 22.58% | 20.56% |
| ViT last 8 blocks | Revised + aug | 69.70% | 24.10% | 25.70% | 22.89% |

### Data and interpretation

Train/Val Dataset: [Cat Emotions Classification Dataset by CATS](https://universe.roboflow.com/cats-xofvm/cat-emotions), licensed under CC BY 4.0.

Revised train/validation images after label review: [Google Drive](https://drive.google.com/drive/folders/1I05ivcjqH53FJsgWI1tjT3nbG3ZI_vfQ?usp=share_link)

Test Dataset: [link](https://drive.google.com/drive/u/3/folders/1mMzxZGDdZW76yve9x_6-i0aGpZC3SZfM)

| Group | Train | Validation | Test | Training transforms |
|---|---:|---:|---:|---|
| CatEmotions_Original | 502 | 169 | 83 | Resize and model-specific preprocessing |
| CatEmotions_Revised | 476 | 165 | 83 | Strong augmentation after label review |

The team removed 26 training images and four validation images with questionable labels. Neither group used YOLO cropping. Validation and test images received deterministic preprocessing. The runner checks that both test sets have identical relative paths, labels and image contents.

**Limits.** Cleaning and augmentation changed together, so the comparison measures their combined effect. Validation splits differ. Each setting used one seed, and one test image changes accuracy by 1.20 points. Earlier experiments used some of these test photos, and we compared multiple models on this set. Treat the ranking as exploratory. A fresh independent set and repeated seeds would give a stronger estimate.

## Cat Emotion Labeling Guide

We used this guide to review the Roboflow labels and removed the images whose labels contradicted it. `guideline.txt` holds the class descriptions used as CLIP prompts.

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

## Reproduce the final experiment

Use Python 3.11 with the appropriate PyTorch build for your hardware. Run commands from the repository root. Install Git LFS before downloading the saved models.

~~~bash
git lfs install
git lfs pull
python -m pip install -r requirements.txt
~~~

The two dataset folders are local inputs. Each needs train, valid and test subfolders, each with the seven class folders listed above. The archived results use raw for Original and aug for Revised. Use a separate output directory to keep the published files intact.

~~~bash
python -m scripts.compare_revised --check
python -m scripts.compare_revised --device cuda --output results/reproduction
~~~

Add `--resume` to the training command to reuse completed runs with the same inputs and settings. Interrupted training starts over for that model. Omit `--device cuda` for automatic device selection.

- **Classical models.** Distance-weighted KNN uses standardized 32x32 RGB pixels or L2-normalized frozen ViT features. Logistic regression uses standardized frozen ViT features and balanced class weights. Revised training adds one augmented copy per image (952 examples).
- **Neural models.** ImageNet-pretrained ViT-B/16 uses 224x224 inputs. The linear probe trains only the classifier. Fine-tuning also updates the selected final blocks and final LayerNorm. Revised training samples fresh transforms online, including crop, flip, affine, color changes and blur.
- **Optimization.** AdamW, head learning rate 0.0005, backbone learning rate 0.00001, cosine decay, weight decay 0.05, dropout 0.3, label smoothing 0.1, batch size 16, seed 42. Training lasts up to 20 epochs with patience five on validation loss. The checkpoint with highest validation accuracy is evaluated on test.

### Use the saved models

The [weights directory](results/original_vs_revised/weights) contains ten PyTorch checkpoints and six joblib classifiers (about 3.46 GB total). The joblib files contain a preprocessing pipeline, fitted estimator and class names. Frozen-feature classifiers also require the pretrained ViT extractor. Only load serialized models from trusted sources.

~~~bash
python -m scripts.evaluate --checkpoint results/original_vs_revised/weights/ViT_u2_aug_best.pth --data CatEmotions_Revised --results-dir results/reevaluation --num-workers 0
python -m scripts.predict --checkpoint results/original_vs_revised/weights/ViT_u2_aug_best.pth photos/
~~~

### Other experiments

[Earlier validation experiments and additional script documentation](https://github.com/Juictyn/Cat-Emotion-Detection/blob/79360b79a9918eb9351f8a7bc4f58957b2e70878/README.md) cover CNN baselines, parameter sweeps and the original training plan. Those runs used a different protocol. The optional whole-cat crop script requires the packages in `requirements-yolo.txt` and a local YOLO11n checkpoint at `weights/yolo11n.pt`.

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
