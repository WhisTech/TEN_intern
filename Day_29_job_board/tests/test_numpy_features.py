import numpy as np
import pytest
from job_board.numpy_features import build_feature_matrix, standardize_matrix, calculate_ranking_signal

def test_feature_matrix_shape(sample_jobs):
    matrix = build_feature_matrix(sample_jobs)
    assert matrix.shape == (len(sample_jobs), 5)
    assert np.isfinite(matrix).all()

def test_standardization_zero_variance_is_safe():
    matrix = np.array([[1., 5.], [2., 5.], [3., 5.]])
    standardized, means, stds = standardize_matrix(matrix)
    assert np.isfinite(standardized).all()
    assert stds[1] == 0
    assert np.allclose(standardized[:, 1], 0)

def test_dot_product_scores_shape(sample_jobs):
    matrix = build_feature_matrix(sample_jobs)
    assert calculate_ranking_signal(matrix).shape == (len(sample_jobs),)

def test_non_finite_matrix_fails():
    with pytest.raises(ValueError):
        standardize_matrix(np.array([[1., np.nan]]))

def test_wrong_dimensions_fail():
    with pytest.raises(ValueError):
        standardize_matrix(np.array([1., 2.]))
