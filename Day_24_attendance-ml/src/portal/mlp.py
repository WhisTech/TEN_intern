"""Task 1 - light MLP for handwritten digit classification (MNIST).

Portal use-case: reading handwritten roll-number digits from scanned attendance sheets.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .config import Settings
from .errors import DataError, ModelError, ValidationError
from .timing import Timings

IMG = 28
NUM_CLASSES = 10


# ----------------------------------------------------------------------------- input checks
def validate_images(images) -> torch.Tensor:
    """Return a uint8/float tensor shaped (N, 28, 28) or raise ValidationError.

    Accepts uint8 (0-255) or float in [0, 1]; (N, 784) is reshaped to (N, 28, 28).
    """
    try:
        x = torch.as_tensor(images)
    except Exception as exc:  # noqa: BLE001 - any conversion failure is a validation failure
        raise ValidationError(f"images could not be converted to a tensor: {exc}") from None
    if x.ndim == 2 and x.shape[1] == IMG * IMG:
        x = x.reshape(-1, IMG, IMG)
    if x.ndim != 3 or x.shape[1:] != (IMG, IMG):
        raise ValidationError(f"images must have shape (N, 28, 28) or (N, 784), got {tuple(x.shape)}")
    if x.shape[0] == 0:
        raise ValidationError("images is empty (0 records)")
    if x.dtype == torch.uint8:
        return x
    if not x.is_floating_point():
        raise ValidationError(f"images dtype must be uint8 or float, got {x.dtype}")
    if not torch.isfinite(x).all():
        raise ValidationError("images contain NaN or Inf")
    if x.min() < 0 or x.max() > 1:
        raise ValidationError("float images must be scaled to [0, 1]")
    return x


def validate_labels(labels, n: int) -> torch.Tensor:
    try:
        y = torch.as_tensor(labels)
    except Exception as exc:  # noqa: BLE001
        raise ValidationError(f"labels could not be converted to a tensor: {exc}") from None
    if y.ndim != 1 or y.shape[0] != n:
        raise ValidationError(f"labels must be 1-D with {n} items, got shape {tuple(y.shape)}")
    if y.is_floating_point() or y.dtype == torch.bool:
        raise ValidationError(f"labels must be integers, got {y.dtype}")
    if y.min() < 0 or y.max() >= NUM_CLASSES:
        raise ValidationError(f"labels must be in 0..{NUM_CLASSES - 1}")
    return y.long()


def _to_float(batch: torch.Tensor) -> torch.Tensor:
    """uint8 -> [0,1] and standardise with the usual MNIST mean/std."""
    b = batch.float() / 255.0 if batch.dtype == torch.uint8 else batch.float()
    return (b - 0.1307) / 0.3081


# ----------------------------------------------------------------------------- data
def make_synthetic(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline stand-in for MNIST (used by CI/tests): noisy per-digit prototypes. NOT real digits."""
    if n < 1:
        raise ValidationError("n must be >= 1")
    proto_gen = torch.Generator().manual_seed(1234)  # same prototypes for every call
    protos = (torch.rand(NUM_CLASSES, IMG, IMG, generator=proto_gen) > 0.7).float() * 200
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, NUM_CLASSES, (n,), generator=gen)
    noise = torch.randn(n, IMG, IMG, generator=gen) * 90
    images = (protos[labels] + noise).clamp(0, 255).to(torch.uint8)
    return images, labels


def load_mnist(data_dir: str, train: bool, limit: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Download (with torchvision's md5 check) and return MNIST tensors."""
    try:
        from torchvision import datasets
    except ImportError as exc:
        raise DataError("torchvision is not installed (pip install -r requirements.txt)") from exc
    try:
        ds = datasets.MNIST(root=data_dir, train=train, download=True)
    except Exception as exc:  # noqa: BLE001 - network/disk/checksum errors
        raise DataError(
            f"could not load MNIST ({exc}). No internet? Re-run with --synthetic for an offline demo."
        ) from exc
    images, labels = ds.data, ds.targets
    if limit is not None:
        if limit > images.shape[0]:
            raise ValidationError(f"requested {limit} records but MNIST has only {images.shape[0]}")
        images, labels = images[:limit], labels[:limit]
    return images, labels


# ----------------------------------------------------------------------------- model
class DigitMLP(nn.Module):
    """784 -> hidden... -> 10. Default 784-128-64-10 (~109k params): light enough for a CPU."""

    def __init__(self, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        prev = IMG * IMG
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, NUM_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _device(pref: str) -> torch.device:
    if pref == "cuda" and not torch.cuda.is_available():
        raise ModelError("PORTAL_DEVICE=cuda but CUDA is not available")
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def train(model: DigitMLP, images, labels, s: Settings, device: torch.device) -> list[float]:
    """Plain mini-batch training on in-memory tensors (no DataLoader overhead). Returns epoch losses."""
    x, y = validate_images(images), None
    y = validate_labels(labels, x.shape[0])
    x, y = x.to(device), y.to(device)
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=s.lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(s.seed)
    losses: list[float] = []
    for _ in range(s.epochs):
        perm = torch.randperm(x.shape[0], generator=gen).to(device)
        total = 0.0
        for i in range(0, x.shape[0], s.batch_size):
            idx = perm[i : i + s.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(_to_float(x[idx])), y[idx])
            if not torch.isfinite(loss):
                raise ModelError("training diverged (loss is NaN/Inf); lower PORTAL_LR")
            loss.backward()
            opt.step()
            total += loss.item() * idx.shape[0]
        losses.append(total / x.shape[0])
    return losses


@torch.no_grad()
def predict_digits(model: DigitMLP, images, batch_size: int = 2048, device: torch.device | None = None) -> torch.Tensor:
    """Validated batched inference. Returns a LongTensor of predicted digits."""
    x = validate_images(images)
    device = device or next(model.parameters()).device
    model.eval()
    out = [model(_to_float(x[i : i + batch_size].to(device))).argmax(1).cpu() for i in range(0, x.shape[0], batch_size)]
    return torch.cat(out)


def save_model(model: DigitMLP, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)  # state_dict only: no pickled code objects


def load_model(path: Path, hidden: tuple[int, ...], dropout: float = 0.1) -> DigitMLP:
    if not path.is_file():
        raise ModelError(f"checkpoint not found: {path}")
    model = DigitMLP(hidden, dropout)
    try:
        # weights_only=True refuses to unpickle arbitrary objects (security).
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"could not load checkpoint {path}: {exc}") from exc
    return model


# ----------------------------------------------------------------------------- pipeline
def run_mlp(s: Settings, timings: Timings) -> dict:
    """Train on `records` samples (default 60,000), evaluate, then classify all of them; time every step."""
    torch.manual_seed(s.seed)
    device = _device(s.device)

    with timings.measure("mlp_load_data"):
        if s.use_synthetic:
            x_train, y_train = make_synthetic(s.records, s.seed)
            x_test, y_test = make_synthetic(min(10_000, s.records), s.seed + 1)
        else:
            x_train, y_train = load_mnist(s.data_dir, True, limit=s.records)
            x_test, y_test = load_mnist(s.data_dir, False)

    model = DigitMLP(s.hidden_sizes, s.dropout)
    with timings.measure("mlp_train"):
        losses = train(model, x_train, y_train, s, device)

    with timings.measure("mlp_classify_all_records"):  # inference over every one of the N records
        preds = predict_digits(model, x_train, device=device)
    with timings.measure("mlp_evaluate_test"):
        test_acc = (predict_digits(model, x_test, device=device) == validate_labels(y_test, x_test.shape[0])).float().mean().item()

    save_model(model.cpu(), s.out_path / "mlp.pt")
    return {
        "records_processed": int(preds.shape[0]),
        "epochs": s.epochs,
        "final_train_loss": round(losses[-1], 4),
        "test_accuracy": round(test_acc, 4),
        "data_source": "synthetic" if s.use_synthetic else "mnist",
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
