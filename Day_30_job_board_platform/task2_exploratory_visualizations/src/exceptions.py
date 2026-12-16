class VisualizationPipelineError(Exception):
    """Base exception for Task 2 visualization pipeline."""


class ConfigValidationError(VisualizationPipelineError):
    """Raised when configuration is invalid."""


class DataValidationError(VisualizationPipelineError):
    """Raised when input data fails validation checks."""


class SecurityViolationError(VisualizationPipelineError):
    """Raised when unsafe file paths are detected."""
