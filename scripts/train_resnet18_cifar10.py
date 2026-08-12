import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models

def main():
    print("=== Training ResNet-18 on Real CIFAR-10 Dataset ===", flush=True)

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_dir = 'data/cifar10_full/cifar10/train'
    test_dir = 'data/cifar10_full/cifar10/test'
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        print(f"Error: Dataset paths missing.")
        return

    train_dataset = torchvision.datasets.ImageFolder(root=train_dir, transform=transform_train)
    val_dataset = torchvision.datasets.ImageFolder(root=test_dir, transform=transform_test)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4)

    print(f"Loaded Real CIFAR-10 ImageFolder: {len(train_dataset)} train samples, {len(val_dataset)} val samples across {len(train_dataset.classes)} classes.")

    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, 10, bias=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    best_acc = 0.0
    for epoch in range(1, 16):
        model.train()
        train_loss, correct, total = 0, 0, 0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, preds = out.max(1)
            total += y_b.size(0)
            correct += preds.eq(y_b).sum().item()

        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                out = model(x_b)
                _, preds = out.max(1)
                val_total += y_b.size(0)
                val_correct += preds.eq(y_b).sum().item()

        val_acc = 100.0 * val_correct / val_total
        print(f"Epoch {epoch:02d}/15: Train Acc = {100.0*correct/total:.2f}%, Val Acc = {val_acc:.2f}%", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs("models", exist_ok=True)
            checkpoint = {
                "state_dict": model.state_dict(),
                "accuracy": best_acc
            }
            torch.save(checkpoint, "models/resnet18_real_cifar10.pth")
            print(f"  -> Saved best checkpoint (`models/resnet18_real_cifar10.pth`) with Val Acc = {best_acc:.2f}%", flush=True)

    print(f"\n[SUCCESS] Completed Real CIFAR-10 ResNet-18 training. Peak Val Acc = {best_acc:.2f}%")

if __name__ == "__main__":
    main()
