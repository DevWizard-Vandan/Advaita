import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from aihwkit.nn import AnalogSequential, AnalogLinear
from aihwkit.optim import AnalogSGD
from aihwkit.simulator.configs import InferenceRPUConfig

def main():
    print("==================================================")
    print("    PROJECT ADVAITA: REAL-WORLD EDGE AI (MNIST)   ")
    print("==================================================")
    print("Simulating 3-Layer Analog Memristor Crossbar Array")
    print("InferenceRPUConfig: Active Phase-Change Memory Drift & Noise\n")
    
    # 1. Reproducibility
    torch.manual_seed(42)
    
    # 2. Load MNIST Dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    print("Downloading/Loading MNIST Dataset...")
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training Samples   : {len(train_dataset)}")
    print(f"Testing Samples    : {len(test_dataset)}")
    print(f"Batch Size         : {batch_size}\n")
    
    # 3. Create 3-Layer Analog Sequential Network (784 -> 128 -> 64 -> 10)
    rpu_config = InferenceRPUConfig()
    
    model = AnalogSequential(
        AnalogLinear(784, 128, rpu_config=rpu_config),
        nn.Sigmoid(),
        AnalogLinear(128, 64, rpu_config=rpu_config),
        nn.Sigmoid(),
        AnalogLinear(64, 10, rpu_config=rpu_config)
    )
    
    print("Architecture       : 784 -> AnalogLinear(128) -> Sigmoid -> AnalogLinear(64) -> Sigmoid -> AnalogLinear(10)")
    
    # 4. Instantiate Analog SGD Optimizer and CrossEntropy Loss
    learning_rate = 0.1
    optimizer = AnalogSGD(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Optimizer          : AnalogSGD (lr={learning_rate})")
    print(f"Loss Function      : CrossEntropyLoss\n")
    
    # 5. Training and Validation Loop (4 Epochs)
    num_epochs = 4
    print("------------------- Training Loop -------------------")
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in train_loader:
            # Flatten 28x28 images to 784-D vector
            images = images.view(images.size(0), -1)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        epoch_loss = running_loss / total_train
        train_acc = (correct_train / total_train) * 100.0
        
        # Validation Step
        model.eval()
        correct_test = 0
        total_test = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.view(images.size(0), -1)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()
                
        val_acc = (correct_test / total_test) * 100.0
        
        print(f"Epoch [{epoch}/{num_epochs}] | Train Loss: {epoch_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Accuracy: {val_acc:.2f}%")
        
    print("-----------------------------------------------------")
    print(f"\nFINAL RESULT: Final Validation Accuracy = {val_acc:.2f}%")
    if val_acc >= 85.0:
        print("SUCCESS: Analog Memristor Network passed the 85%+ Accuracy Target!")
    else:
        print("Completed Analog Vision Execution.")
    print("==================================================")

if __name__ == "__main__":
    main()
