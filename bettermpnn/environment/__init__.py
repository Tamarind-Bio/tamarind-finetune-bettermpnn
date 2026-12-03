# Vendored, unmodified: Tamarind-Bio/tamarind-tools-bettermpnn @ bettermpnn/environment/__init__.py @ 941fd96b49 (default branch HEAD when audited). MIT, BetterMPNN Authors (fork of Terry-Wang-Lynx/BetterMPNN);
# licence text in bettermpnn/LICENSE.
from .base import Environment, EvalResult

__all__ = ["Environment", "EvalResult", "build_environment", "ENVIRONMENTS"]

# environment.type -> "module:ClassName". Imported lazily so that selecting one
# backend does not require the other's dependencies to be installed.
ENVIRONMENTS = {
    "alphafold3": "bettermpnn.environment.alphafold3:AlphaFold3Environment",
    "protenix": "bettermpnn.environment.protenix:ProtenixEnvironment",
}


def build_environment(env_config, **kwargs) -> Environment:
    """Construct the Environment named by ``env_config.type``.

    Replaces the hardcoded AlphaFold3 import in cli.py, so adding a backend is a
    new module plus one row above rather than an edit to the CLI. An unknown
    type is a hard error naming the valid set: falling back to a default would
    score every design with a predictor the user did not ask for.
    """
    import importlib

    name = (getattr(env_config, "type", "") or "").strip().lower()
    if name not in ENVIRONMENTS:
        raise ValueError(
            f"Unknown environment.type {name!r}. "
            f"Valid: {', '.join(sorted(ENVIRONMENTS))}."
        )
    module_path, class_name = ENVIRONMENTS[name].split(":")
    cls = getattr(importlib.import_module(module_path), class_name)
    return cls(env_config, **kwargs)
