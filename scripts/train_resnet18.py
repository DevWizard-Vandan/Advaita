import os
import sys
import argparse
from pathlib import Path

import torch
torch.set_num_threads(4)
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import torchvision
import torchvision.transforms as transforms
import torchvision.models as models


def get_resnet18_model(num_classes=10):
    """
    Constructs a standard ResNet-18 modified for 32x32 images (10 classes).
    """
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, num_classes, bias=True)
    return model


def get_synthetic_image_dataloaders(n_train=2000, n_test=500, num_classes=10, batch_size=64, seed=42):
    torch.manual_seed(seed)
    x_train = torch.randn(n_train, 3, 32, 32)
    y_train = torch.randint(0, num_classes, (n_train,))
    for i in range(n_train):
        c = y_train[i].item()
        x_train[i, :, c % 3, :] += (c + 1) * 0.5

    x_test = torch.randn(n_test, 3, 32, 32)
    y_test = torch.randint(0, num_classes, (n_test,))
    for i in range(n_test):
        c = y_test[i].item()
        x_test[i, :, c % 3, :] += (c + 1) * 0.5

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def evaluate(model, test_loader, criterion, device="cpu"):
    model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item() * targets.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100.0 * correct / total
    avg_loss = test_loss / total
    return acc, avg_loss


def train_resnet18(epochs=5, lr=0.01, save_path="models/resnet18_cifar10.pth"):
    print(f"=== Training ResNet-18 Showcase Model ({epochs} epochs, lr={lr}) ===", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    train_loader, test_loader = get_synthetic_image_dataloaders()
    model = get_resnet18_model(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * targets.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        train_acc = 100.0 * correct / total
        test_acc, test_loss = evaluate(model, test_loader, criterion, device=device)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Acc: {train_acc:5.2f}% | Test Acc: {test_acc:5.2f}% (Loss: {test_loss:.4f})", flush=True)

        if test_acc > best_acc:
            best_acc = test_acc

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "test_acc": best_acc,
        "epochs": epochs,
        "model_type": "resnet18"
    }
    torch.save(checkpoint, save_path)
    print(f"\n[SUCCESS] Saved trained ResNet-18 model checkpoint to `{save_path}` (Test Acc: {best_acc:.2f}%)", flush=True)
    return save_path, best_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet-18 showcase model for Advaita Feasibility Engine")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.003, help="Learning rate")
    parser.add_argument("--output", type=str, default="models/resnet18_cifar10.pth", help="Checkpoint output path")

    args = parser.parse_args()
    train_resnet18(epochs=args.epochs, lr=args.lr, save_path=args.output)
