"""Pytest configuration for the receiver-function test suite."""
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: end-to-end sampling tests; run with `pytest -m slow` or plain `pytest`",
    )
