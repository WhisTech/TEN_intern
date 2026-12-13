"""Project-specific exceptions so the CLI can show clean messages."""


class FinTrackError(Exception):
    """Base class for all expected, user-facing errors."""


class ConfigError(FinTrackError):
    """Bad or missing settings."""


class DataValidationError(FinTrackError):
    """Input data failed validation."""
