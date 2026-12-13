"""Predictability-aware surrogate science.

The package treats a surrogate as a *provisional* model of a dynamical system:
it is learned from observations, used to explore cheaply, and periodically
checked against an exact oracle.  The first-class objects are therefore not
only models, but also observation regimes, predictability horizons, and oracle
budgets.
"""

from .config import AtlasConfig, ModelConfig, load_config
from .version import __version__

__all__ = ["AtlasConfig", "ModelConfig", "load_config", "__version__"]
