import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

def build_model(num_classes=14, pretrained=True):
	weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
	model = vgg16(weights=weights)

	if pretrained:
		for param in model.parameters():
			param.requires_grad = False
	
	for param in model.classifier.parameters():
		param.requires_grad = False

	# Replace the final fully connected layer to match the number of classes
	in_features = model.classifier[6].in_features
	model.classifier[6] = nn.Linear(in_features, num_classes)

	return model