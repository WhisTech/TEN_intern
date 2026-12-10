"""Small exception hierarchy so the CLI can show clean messages instead of tracebacks."""


class PortalError(Exception):
    exit_code = 1


class ConfigError(PortalError):
    exit_code = 2


class ValidationError(PortalError):
    exit_code = 3


class DataError(PortalError):
    exit_code = 4


class ModelError(PortalError):
    exit_code = 5
