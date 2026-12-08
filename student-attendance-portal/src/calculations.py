
"""NumPy vector, tensor, dot-product, and linear-algebra demonstrations."""
from __future__ import annotations
import numpy as np


def attendance_vector(statuses: np.ndarray) -> np.ndarray:
    """Convert status labels to numeric attendance: Present/Late=1, Absent=0."""
    values = np.asarray(statuses)
    allowed = {"Present", "Absent", "Late"}
    invalid = set(np.unique(values).tolist()) - allowed
    if invalid:
        raise ValueError(f"Unsupported statuses: {sorted(invalid)}")
    return np.isin(values, ["Present", "Late"]).astype(np.float64)


def vectorized_attendance_percentage(status_matrix: np.ndarray) -> np.ndarray:
    """Calculate per-student attendance percentage across axis 1."""
    matrix = np.asarray(status_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("status_matrix must be a 2D array.")
    if matrix.shape[1] == 0:
        raise ValueError("Each student must have at least one attendance entry.")
    if not np.isfinite(matrix).all() or not np.isin(matrix, [0, 1]).all():
        raise ValueError("Attendance matrix must contain only finite 0/1 values.")
    return matrix.mean(axis=1) * 100.0


def weighted_subject_scores(attendance_counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Use a dot product to calculate weighted attendance scores."""
    counts = np.asarray(attendance_counts, dtype=np.float64)
    weight_array = np.asarray(weights, dtype=np.float64)
    if counts.ndim != 1 or weight_array.ndim != 1:
        raise ValueError("Counts and weights must both be 1D arrays.")
    if counts.shape[0] != weight_array.shape[0]:
        raise ValueError("Counts and weights must have equal lengths.")
    if not np.isfinite(counts).all() or not np.isfinite(weight_array).all():
        raise ValueError("Counts and weights must be finite.")
    return np.dot(counts, weight_array)


def rotate_2d(points: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Apply a 2D rotation matrix to an (n, 2) array of points."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (n, 2).")
    if not np.isfinite(points).all() or not np.isfinite(angle_degrees):
        raise ValueError("Points and angle must be finite.")
    theta = np.deg2rad(angle_degrees)
    transform = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)],
    ])
    return points @ transform.T


def build_attendance_tensor(
    binary_attendance: np.ndarray,
    n_students: int,
    n_subjects: int,
    n_days: int,
) -> np.ndarray:
    """Reshape flat binary attendance into (students, subjects, days)."""
    values = np.asarray(binary_attendance, dtype=np.float64)
    expected = n_students * n_subjects * n_days
    if min(n_students, n_subjects, n_days) <= 0:
        raise ValueError("Tensor dimensions must all be positive.")
    if values.ndim != 1 or values.size != expected:
        raise ValueError(f"Expected {expected} values for requested tensor shape.")
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError("Tensor input must contain only finite 0/1 values.")
    return values.reshape(n_students, n_subjects, n_days)


def tensor_subject_attendance(tensor: np.ndarray) -> np.ndarray:
    """Return attendance percentages by subject across students and days."""
    values = np.asarray(tensor, dtype=np.float64)
    if values.ndim != 3 or 0 in values.shape:
        raise ValueError("tensor must be a non-empty 3D array.")
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError("Tensor must contain only finite 0/1 values.")
    return values.mean(axis=(0, 2)) * 100.0
