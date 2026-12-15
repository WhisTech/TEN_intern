from __future__ import annotations
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


class DigitMLP(nn.Module):
    """Small fully connected network for 28x28 grayscale digit images."""
    def __init__(self, hidden_sizes=(256, 128)):
        super().__init__()
        if not hidden_sizes or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in hidden_sizes
        ):
            raise ValueError("hidden_sizes must contain positive integers.")
        layers = [nn.Flatten(), nn.Linear(784, hidden_sizes[0]), nn.ReLU()]
        for left, right in zip(hidden_sizes, hidden_sizes[1:]):
            layers.extend([nn.Linear(left, right), nn.ReLU()])
        layers.append(nn.Linear(hidden_sizes[-1], 10))
        self.network = nn.Sequential(*layers)

    def forward(self, images):
        return self.network(images)


class AugmentedMNIST(Dataset):
    """Original MNIST train samples plus deterministic augmented train-only views."""
    def __init__(self, base, total_records, seed):
        if total_records < len(base):
            self.base = Subset(base, range(total_records))
        else:
            self.base = base
        self.total_records = total_records
        self.seed = seed
        self.augmentation = transforms.RandomAffine(
            degrees=12, translate=(0.08, 0.08), scale=(0.92, 1.08)
        )

    def __len__(self):
        return self.total_records

    def __getitem__(self, index):
        if index < len(self.base):
            return self.base[index]
        source_index = (index - len(self.base) + self.seed) % len(self.base)
        image, label = self.base[source_index]
        local_rng = random.Random(self.seed + index)
        random_state = random.getstate()
        random.seed(local_rng.randrange(0, 2**31 - 1))
        try:
            image = self.augmentation(image)
        finally:
            random.setstate(random_state)
        return image, label


def _select_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; set device to auto or cpu.")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda.")
    return torch.device(requested)


def train_mnist(config):
    section = config["mnist"]
    seed = int(config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    device = _select_device(config.get("device", "auto"))
    data_dir = Path(section.get("data_dir", "./data"))
    output_dir = Path(section.get("output_dir", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    all_start = time.perf_counter()
    data_start = time.perf_counter()
    try:
        base_train = datasets.MNIST(str(data_dir), train=True, download=True,
                                    transform=transforms.ToTensor())
        test_set = datasets.MNIST(str(data_dir), train=False, download=True,
                                  transform=transforms.ToTensor())
    except Exception as exc:
        raise RuntimeError(
            f"MNIST load/download failed. Check network and write access to {data_dir}: {exc}"
        ) from exc
    records = int(section["training_records"])
    train_set = AugmentedMNIST(base_train, records, seed)
    data_seconds = time.perf_counter() - data_start

    workers = int(section.get("num_workers", 0))
    batch_size = int(section["batch_size"])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=workers, pin_memory=device.type == "cuda")

    model = DigitMLP(section.get("hidden_sizes", [256, 128])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(section["learning_rate"]))
    loss_fn = nn.CrossEntropyLoss()
    epochs = int(section["epochs"])

    train_start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        loss_sum = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            count += labels.size(0)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {loss_sum / max(count, 1):.4f}")
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    eval_seconds = time.perf_counter() - eval_start

    checkpoint = output_dir / "mnist_mlp_state_dict.pth"
    try:
        torch.save({
            "model_state_dict": model.cpu().state_dict(),
            "hidden_sizes": list(section.get("hidden_sizes", [256, 128])),
            "classes": 10, "training_records_presented": records, "seed": seed,
        }, checkpoint)
    except OSError as exc:
        raise RuntimeError(f"Could not save checkpoint at {checkpoint}: {exc}") from exc

    total_seconds = time.perf_counter() - all_start
    report = {
        "device": str(device),
        "original_training_records": len(base_train),
        "augmented_views": max(0, records - len(base_train)),
        "training_records_presented": records,
        "official_test_records": total,
        "test_accuracy": correct / total if total else 0.0,
        "data_preparation_seconds": data_seconds,
        "training_seconds": train_seconds,
        "evaluation_seconds": eval_seconds,
        "total_seconds": total_seconds,
        "examples_per_second": records * epochs / train_seconds if train_seconds else 0.0,
        "checkpoint": str(checkpoint),
    }
    print("\\n--- MNIST timing and evaluation report ---")
    for key, value in report.items():
        print(f"{key}: {value}")
    return report
