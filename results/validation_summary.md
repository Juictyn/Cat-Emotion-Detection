# Validation results (model selection)

Validation accuracy was used to pick hyperparameters and epochs, so it is optimistic; report final numbers on the test set.

| Run | Type | Selected settings | Trainable params | Val acc. (best epoch) | Val balanced acc. | Val acc. (mean of last 5 epochs) | Best epoch | Train min |
|---|---|---|---|---|---|---|---|---|
| ViT_u8_seed1 | end-to-end | unfreeze=8, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 56,709,895 | 71.0% | 71.2% | 63.7% | 7 | 1.0 |
| ViT_u6 | end-to-end | unfreeze=6, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 42,534,151 | 70.4% | 70.7% | 67.5% | 7 | 0.9 |
| ViT_u8 | end-to-end | unfreeze=8, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 56,709,895 | 69.2% | 69.4% | 68.5% | 16 | 1.0 |
| ResNet50_u1_seed2 | end-to-end | unfreeze=1, aug=strong, lr=0.001, bb_lr_mult=0.1, ls=0.1, class_w=False, sched=cosine, epochs=20 | 14,979,079 | 68.6% | 68.6% | 65.9% | 9 | 0.7 |
| ViT_u6_seed1 | end-to-end | unfreeze=6, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 42,534,151 | 68.6% | 68.6% | 62.6% | 6 | 0.9 |
| ViT_u8_seed2 | end-to-end | unfreeze=8, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 56,709,895 | 68.6% | 70.3% | 62.7% | 4 | 1.0 |
| ConvNeXt-T_u1 | end-to-end | unfreeze=1, aug=strong, lr=0.001, bb_lr_mult=0.1, ls=0.1, class_w=False, sched=cosine, epochs=20 | 15,477,511 | 66.9% | 68.8% | 61.1% | 6 | 0.6 |
| ResNet50_u1 | end-to-end | unfreeze=1, aug=strong, lr=0.001, bb_lr_mult=0.1, ls=0.1, class_w=False, sched=cosine, epochs=20 | 14,979,079 | 66.3% | 68.0% | 65.0% | 6 | 0.6 |
| ResNet50_u1_seed1 | end-to-end | unfreeze=1, aug=strong, lr=0.001, bb_lr_mult=0.1, ls=0.1, class_w=False, sched=cosine, epochs=20 | 14,979,079 | 66.3% | 65.5% | 63.9% | 10 | 0.6 |
| ViT_u4 | end-to-end | unfreeze=4, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 28,358,407 | 66.3% | 66.9% | 65.2% | 6 | 0.8 |
| ViT_u6_seed2 | end-to-end | unfreeze=6, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 42,534,151 | 66.3% | 66.0% | 63.9% | 3 | 0.9 |
| ViT_u4_seed2 | end-to-end | unfreeze=4, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 28,358,407 | 65.7% | 66.8% | 63.3% | 5 | 0.8 |
| ConvNeXt-T_u1_seed2 | end-to-end | unfreeze=1, aug=strong, lr=0.001, bb_lr_mult=0.1, ls=0.1, class_w=False, sched=cosine, epochs=20 | 15,477,511 | 65.1% | 67.1% | 62.8% | 4 | 0.7 |
| ViT_u4_seed1 | end-to-end | unfreeze=4, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 28,358,407 | 65.1% | 65.7% | 61.5% | 6 | 0.8 |
| logreg-ConvNeXt-T | fixed features | C=0.03, class_weight=balanced | - | 64.5% | 65.3% | - | - | - |
| ConvNeXt-T_u1_seed1 | end-to-end | unfreeze=1, aug=strong, lr=0.001, bb_lr_mult=0.1, ls=0.1, class_w=False, sched=cosine, epochs=20 | 15,477,511 | 63.9% | 66.8% | 58.0% | 5 | 0.7 |
| logreg-ViT | fixed features | C=0.03, class_weight=balanced | - | 63.3% | 63.8% | - | - | - |
| ViT_u2_cw | end-to-end | unfreeze=2, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=True, sched=cosine, epochs=20 | 14,182,663 | 62.7% | 64.2% | 61.5% | 7 | 0.8 |
| ViT_u2 | end-to-end | unfreeze=2, aug=strong, lr=0.0005, bb_lr_mult=0.05, ls=0.1, class_w=False, sched=cosine, epochs=20 | 14,182,663 | 62.7% | 65.9% | 61.2% | 10 | 0.9 |
| ViT_noaug | end-to-end | unfreeze=0, aug=none, lr=0.0005, bb_lr_mult=0.1, ls=0.0, class_w=False, sched=none, epochs=30 | 5,383 | 62.1% | 63.0% | 60.4% | 28 | 1.0 |
| ViT | end-to-end | unfreeze=0, aug=strong, lr=0.0005, bb_lr_mult=0.1, ls=0.0, class_w=False, sched=none, epochs=30 | 5,383 | 61.5% | 62.3% | 59.8% | 24 | 0.9 |
| logreg-ResNet50 | fixed features | C=0.003, class_weight=balanced | - | 53.8% | 58.1% | - | - | - |
| knn-ResNet50 | fixed features | k=9, weights=distance | - | 40.2% | 41.1% | - | - | - |
| knn-ViT | fixed features | k=3, weights=distance | - | 38.5% | 39.9% | - | - | - |
| knn-pixels32 | fixed features | k=31, weights=distance | - | 18.3% | 20.4% | - | - | - |

## Across random seeds (end-to-end runs)

Mean ± standard deviation over training seeds.

| Config | Seeds | Val acc. (best epoch) | Val acc. (mean of last 5 epochs) |
|---|---|---|---|
| ViT_u8 | 3 | 69.6% ± 1.2% | 65.0% ± 3.1% |
| ResNet50_u1 | 3 | 67.1% ± 1.4% | 64.9% ± 1.0% |
| ViT_u6 | 3 | 68.4% ± 2.1% | 64.7% ± 2.5% |
| ViT_u4 | 3 | 65.7% ± 0.6% | 63.4% ± 1.8% |
| ConvNeXt-T_u1 | 3 | 65.3% ± 1.5% | 60.6% ± 2.5% |
