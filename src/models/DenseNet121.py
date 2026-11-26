from torchvision.models import densenet121, DenseNet121_Weights
import torch.nn as nn


def transfrLrnDenseNet121(num_classes=4, pretrained=True, freeze_backbone=False):

    # Load DenseNet121 with pretrained ImageNet weights
    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    # if no specified weights, initializes randomly.
    # V1 is the current DenseNet121 ImageNet weight set.

    model = densenet121(weights=weights)

    # Optionally freeze the pretrained backbone
    if freeze_backbone:
        # if False, all parameters remain trainable (full fine-tuning).
        # if True, pretrained parameters are frozen and only the
        # newly added classifier will be trainable.
        for param in model.parameters():
            param.requires_grad = False

    # Replace original classification layer
    in_features = model.classifier.in_features

    model.classifier = nn.Linear(in_features, num_classes)

    # DenseNet121's classifier maps:
    # 1024 features -> 1000 ImageNet classes
    #
    # We replace it with:
    # 1024 features -> num_classes
    #
    # Output for a batch of 32 images:
    # [32, num_classes]

    return model
