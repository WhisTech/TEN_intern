class PipelineError(Exception):
    """Base exception for the Job Board pre-processing pipeline."""


class ConfigValidationError(PipelineError):
    """Raised when external YAML configuration is invalid."""


class DataValidationError(PipelineError):
    """Raised when input data fails schema, bounds, or quality checks."""


class SecurityViolationError(PipelineError):
    """Raised when unsafe file paths or payloads are detected."""
