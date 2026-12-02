# Excluded: ResNet-50 with timm `resnet50.a1_in1k` weights (first Kaggle run of the ResNet-50 kernel)

These runs are kept for the record but are NOT used in the paper.

With the shared protocol (AdamW, lr 1e-4, 15 epochs), the `a1_in1k` weights barely trained: validation balanced
accuracy started at chance (0.143 after epoch 1, vs 0.55 for EfficientNet-B0) and was still rising at epoch 15
(best 0.506 grouped / 0.549 random). Test balanced accuracy 0.455 (grouped) and 0.488 (random) reflects
under-fitting, not the backbone. ResNet-50 is re-run with torchvision ImageNet weights (`resnet50.tv_in1k`),
the weights most prior dermoscopy papers use, in a separate kernel.
