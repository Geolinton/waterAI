from torch import nn
from torchvision.models import resnet50, ResNet50_Weights


def transfrLrnResnet50(num_classes=4, pretrained=True, freeze_backbone=False):
    # Load ResNet-50 with pretrained ImageNet weights

    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    # if no specified weights, then initializes randomly.
    # V2 is the current default but we specify for reproducibility.
    # if we specify DEFAULT, it could change in the future.

    model = resnet50(weights=weights)

    # Optionally freeze the pretrained backbone (the base)
    if freeze_backbone:
        # if False, all parameters remain trainable (full fine-tuning).
        # if True, pretrained paras are frozen, and only newly added layer will have trainable parameters.
        for param in model.parameters():
            # we freeze everything before replacing the classifier. new layer is created here.
            param.requires_grad = False

    # Replace the original classification layer (the head)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    # ResNet-50 already contains an FCN layer called fc,
    # that maps 2048 features to 1000 ImageNet Classes, so we replace it with out_features=num_classes.
    # Output for one batch of 32 images will be [32,num_classes].

    return model
