import os
import torch

print("Loading pre-trained CIFAR-10 ResNet model from chenyaofo/pytorch-cifar-models...")
model = torch.hub.load('chenyaofo/pytorch-cifar-models', 'cifar10_resnet20', pretrained=True, trust_repo=True)
os.makedirs("models", exist_ok=True)
torch.save({"state_dict": model.state_dict()}, "models/resnet20_cifar10.pth")
print("[SUCCESS] Loaded pre-trained CIFAR-10 model and saved state_dict to `models/resnet20_cifar10.pth`!", flush=True)
