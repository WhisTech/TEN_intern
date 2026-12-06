import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class MNISTMLP(nn.Module):
    """Small fully-connected neural network for 28x28 MNIST images."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.network(x)


def train_mnist(data_dir, records=40000, epochs=3, batch_size=128,
                learning_rate=0.001, random_state=42):
    if records < 2 or records > 60000:
        raise ValueError("records must be between 2 and 60000.")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive.")

    torch.manual_seed(random_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.ToTensor()
    dataset = datasets.MNIST(root=str(data_dir), train=True, download=True,
                             transform=transform)

    # Use exactly the requested number of training records, capped at MNIST's
    # 60,000-image training split. A held-out 20% of this subset is used for test.
    subset = Subset(dataset, range(records))
    train_count = int(records * 0.8)
    test_count = records - train_count
    generator = torch.Generator().manual_seed(random_state)
    train_set, test_set = torch.utils.data.random_split(
        subset, [train_count, test_count], generator=generator
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    model = MNISTMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
    training_seconds = time.perf_counter() - start

    start = time.perf_counter()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    inference_seconds = time.perf_counter() - start

    return {
        "dataset": "MNIST",
        "records": records,
        "train_records": train_count,
        "test_records": test_count,
        "epochs": epochs,
        "device": str(device),
        "accuracy": correct / total if total else 0.0,
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
    }
