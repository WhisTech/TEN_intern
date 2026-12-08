
import numpy as np
import pytest
from src.calculations import (
    attendance_vector,
    build_attendance_tensor,
    rotate_2d,
    tensor_subject_attendance,
    vectorized_attendance_percentage,
    weighted_subject_scores,
)


def test_attendance_vector():
    result = attendance_vector(np.array(["Present", "Absent", "Late"]))
    np.testing.assert_array_equal(result, [1.0, 0.0, 1.0])


def test_unknown_status_rejected():
    with pytest.raises(ValueError):
        attendance_vector(np.array(["Excused"]))


def test_vectorized_percentages():
    matrix = np.array([[1, 1, 0], [0, 0, 1]])
    np.testing.assert_allclose(vectorized_attendance_percentage(matrix), [200/3, 100/3])


def test_matrix_invalid_shape_rejected():
    with pytest.raises(ValueError):
        vectorized_attendance_percentage(np.array([1, 0, 1]))


def test_dot_product():
    assert weighted_subject_scores(np.array([10, 20]), np.array([1.0, 0.5])) == pytest.approx(20)


def test_dot_product_length_mismatch_rejected():
    with pytest.raises(ValueError):
        weighted_subject_scores(np.array([1, 2]), np.array([1]))


def test_rotation_90_degrees():
    result = rotate_2d(np.array([[1, 0]]), 90)
    np.testing.assert_allclose(result, [[0, 1]], atol=1e-7)


def test_tensor_shape_and_subject_rates():
    values = np.array([1, 0, 1, 1, 1, 0, 0, 0])
    tensor = build_attendance_tensor(values, 2, 2, 2)
    assert tensor.shape == (2, 2, 2)
    np.testing.assert_allclose(tensor_subject_attendance(tensor), [50, 50])


def test_tensor_wrong_size_rejected():
    with pytest.raises(ValueError):
        build_attendance_tensor(np.array([1, 0]), 2, 2, 2)
