"""Shared readiness errors for live sensor adapters."""


class NotReady(Exception):
    """Wait for aligned sensor data and restart the temporal window."""
