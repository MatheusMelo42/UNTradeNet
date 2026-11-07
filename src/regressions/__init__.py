"""Regression modules (MRQAP, PPML, robustness)."""

from src.regressions.mrqap import run as run_mrqap
from src.regressions.ppml_gravity import run as run_ppml
from src.regressions.robustness import run_robustness

__all__ = ["run_mrqap", "run_ppml", "run_robustness"]
