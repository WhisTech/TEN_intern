import dataclasses

import pytest
import torch

from portal.config import Settings
from portal.errors import ModelError, ValidationError
from portal.mlp import DigitMLP, load_model, make_synthetic, predict_digits, run_mlp, save_model, train, validate_images, validate_labels
from portal.timing import Timings


def small_settings(tmp_path, **kw):
    return dataclasses.replace(Settings(), records=600, epochs=2, use_synthetic=True, output_dir=str(tmp_path), **kw)


def test_validate_images_accepts_flat_and_square():
    assert validate_images(torch.zeros(3, 784, dtype=torch.uint8)).shape == (3, 28, 28)
    assert validate_images(torch.rand(2, 28, 28)).shape == (2, 28, 28)


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(0, 28, 28, dtype=torch.uint8),  # empty
        torch.zeros(3, 10, 10),  # wrong shape
        torch.zeros(5),  # wrong rank
        torch.full((1, 28, 28), float("nan")),  # NaN
        torch.full((1, 28, 28), 255.0),  # float not scaled to [0,1]
        torch.zeros(1, 28, 28, dtype=torch.int32),  # unsupported dtype
        "not an image",
    ],
)
def test_validate_images_rejects(bad):
    with pytest.raises(ValidationError):
        validate_images(bad)


@pytest.mark.parametrize("bad", [torch.tensor([0, 10]), torch.tensor([-1, 2]), torch.tensor([0.5, 1.0]), torch.tensor([[1, 2]]), torch.tensor([1])])
def test_validate_labels_rejects(bad):
    with pytest.raises(ValidationError):
        validate_labels(bad, 2)


def test_model_learns_synthetic_digits(tmp_path):
    s = small_settings(tmp_path)
    x, y = make_synthetic(600, 0)
    model = DigitMLP()
    losses = train(model, x, y, s, torch.device("cpu"))
    assert losses[-1] < losses[0]
    assert (predict_digits(model, x) == y).float().mean() > 0.9


def test_single_record_and_batch_boundaries(tmp_path):
    x, _ = make_synthetic(5, 1)
    model = DigitMLP()
    assert predict_digits(model, x[:1]).shape == (1,)
    assert predict_digits(model, x, batch_size=2).shape == (5,)  # uneven last batch


def test_save_load_roundtrip_and_missing_file(tmp_path):
    m = DigitMLP()
    save_model(m, tmp_path / "m.pt")
    m2 = load_model(tmp_path / "m.pt", (128, 64))
    x, _ = make_synthetic(4, 2)
    assert torch.equal(predict_digits(m, x), predict_digits(m2, x))
    with pytest.raises(ModelError):
        load_model(tmp_path / "nope.pt", (128, 64))


def test_corrupt_checkpoint_rejected(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(ModelError):
        load_model(bad, (128, 64))


def test_run_mlp_reports_timings(tmp_path):
    t = Timings()
    out = run_mlp(small_settings(tmp_path), t)
    assert out["records_processed"] == 600 and "mlp_train" in t.data
    assert (tmp_path / "mlp.pt").is_file()


def test_diverging_training_is_reported(tmp_path):
    s = dataclasses.replace(small_settings(tmp_path), lr=1.0, epochs=30)
    x, y = make_synthetic(200, 0)
    # Either it converges or it raises a clean ModelError - it must never crash with a raw error.
    try:
        train(DigitMLP(), x, y, s, torch.device("cpu"))
    except ModelError:
        pass
