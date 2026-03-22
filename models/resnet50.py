import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

def build_model(num_classes: int = 14, pretrained: bool = True) -> nn.Module:
    
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)
    
    if pretrained:
        # Freeze all base layers 
        for param in model.parameters():
            param.requires_grad = False
            
    #replace the final fully connected layer.
    #pyTorch automatically sets requires_grad=True for this new layer.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    #Returns the model with the modified final layer and frozen base layers (if pretrained is True).
    return model