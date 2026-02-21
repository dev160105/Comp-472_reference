import torch
import torch.nn as nn


class VGG16(nn.Module):
	"""VGG-16 model (from "Very Deep Convolutional Networks for Large-Scale Image Recognition").

	- 13 convolutional layers and 3 fully-connected layers
	- Uses nn.Sequential for the feature extractor blocks
	- Assumes input images of size (3, 224, 224) so the classifier input is 512*7*7
	"""

	def __init__(self, num_classes: int = 1000):
		super(VGG16, self).__init__()

		# Features (convolutional blocks)
		self.features = nn.Sequential(
			# Block 1
			nn.Conv2d(3, 64, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(64, 64, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(kernel_size=2, stride=2),

			# Block 2
			nn.Conv2d(64, 128, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(128, 128, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(kernel_size=2, stride=2),

			# Block 3
			nn.Conv2d(128, 256, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(256, 256, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(256, 256, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(kernel_size=2, stride=2),

			# Block 4
			nn.Conv2d(256, 512, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(512, 512, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(512, 512, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(kernel_size=2, stride=2),

			# Block 5
			nn.Conv2d(512, 512, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(512, 512, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(512, 512, kernel_size=3, padding=1),
			nn.ReLU(inplace=True),
			nn.MaxPool2d(kernel_size=2, stride=2),
		)

		# Classifier
		self.classifier = nn.Sequential(
			nn.Linear(512 * 7 * 7, 4096),
			nn.ReLU(inplace=True),
			nn.Dropout(p=0.5),
			nn.Linear(4096, 4096),
			nn.ReLU(inplace=True),
			nn.Dropout(p=0.5),
			nn.Linear(4096, num_classes),
		)

		# Initialize weights (following common conv net init)
		self._initialize_weights()

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.features(x)
		x = torch.flatten(x, 1)  # flatten all dimensions except batch
		x = self.classifier(x)
		return x

	def _initialize_weights(self):
		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
				if m.bias is not None:
					nn.init.constant_(m.bias, 0)
			elif isinstance(m, nn.Linear):
				nn.init.normal_(m.weight, 0, 0.01)
				nn.init.constant_(m.bias, 0)


if __name__ == "__main__":
	# Example usage: instantiate, move to device, and run a forward pass
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = VGG16(num_classes=1000).to(device)
	print(f"Using device: {device}")

	# Dummy input with shape (batch_size, 3, 224, 224)
	dummy = torch.randn(2, 3, 224, 224, device=device)
	out = model(dummy)
	print("Output shape:", out.shape)


# Builder functions expected by training/train.py's loader
def build_model(num_classes: int = 1000, pretrained: bool = False) -> VGG16:
	"""Compatibility wrapper used by the training script.

	The `pretrained` arg is accepted for API compatibility but ignored (no pretrained weights).
	"""
	return VGG16(num_classes=num_classes)


def create_model(num_classes: int = 1000, pretrained: bool = False) -> VGG16:
	return build_model(num_classes=num_classes, pretrained=pretrained)


def get_model(num_classes: int = 1000, pretrained: bool = False) -> VGG16:
	return build_model(num_classes=num_classes, pretrained=pretrained)

