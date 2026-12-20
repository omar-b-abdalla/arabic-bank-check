"""Smoke tests confirming the package imports and the SmokeConfig defaults are stable."""

from __future__ import annotations

from checks.utils.smoke import SmokeConfig


def test_package_imports() -> None:
    import checks  # noqa: F401


def test_smoke_config_defaults() -> None:
    cfg = SmokeConfig()
    assert cfg.samples == 8
    assert cfg.epochs == 2
    assert cfg.batch_size == 1
    assert cfg.device == "cpu"
