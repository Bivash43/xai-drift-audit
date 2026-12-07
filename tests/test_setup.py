"""Smoke tests verifying package structure and starter configuration."""

from pathlib import Path

import yaml

import xai_drift_audit
from xai_drift_audit.data import loader
from xai_drift_audit.drift import psi
from xai_drift_audit.explain import shap_explainer
from xai_drift_audit.metrics import stability
from xai_drift_audit.models import train

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports() -> None:
    """All core package modules are importable."""
    assert xai_drift_audit is not None
    assert all(m is not None for m in (loader, psi, shap_explainer, stability, train))


def test_default_config_loads() -> None:
    """Starter YAML configuration exists and has expected sections."""
    config_path = ROOT / "configs" / "default.yaml"
    assert config_path.is_file()

    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    for section in ("data", "model", "drift", "explain", "tracking"):
        assert section in config
