import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

#function takes int num_classes for the output classes and bool pretrained for image pretrained weights
def build_model(num_classes=14, pretrained=True):
  weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
  model = mobilenet_v2(weights=weights)
  if pretrained:
      for param in model.features.parameters():
          param.requires_grad = False

  for param in model.features.parameters():
    param.requires_grad = False

  in_features = model.classifier[1].in_features
  model.classifier[1] = nn.Linear(in_features, num_classes)

  #returns the model with a custom classifier head
  return model
