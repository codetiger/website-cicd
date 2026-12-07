"""The Anny model with every parameter it has switched on, built once per rig and process."""
from __future__ import annotations

import functools
import logging
import warnings

# Rigs Anny ships. `anny` (104 bones) is its own; the others are MPFB2's, for other tools.
RIGS = ("anny", "makehuman", "game_engine", "mixamo", "cmu_mb")


@functools.lru_cache(maxsize=None)
def load_model(rig: str = "anny"):
    """Anny with all 11 phenotypes, all 256 local changes and all 52 facial actions.

    Linear blend skinning (not Anny's default warp kernel), so the glTF a viewer
    skins with the same weights matches what the model computes, and every output
    stays differentiable for fitting. The first call per rig builds Anny's cache
    (~25 s); later ones load it (~2 s).
    """
    if rig not in RIGS:
        raise ValueError(f"unknown rig {rig!r}; one of {', '.join(RIGS)}")
    logging.getLogger("warp").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import warp

        warp.config.quiet = True  # before anny imports it, or it prints its banner
        import anny

        model = anny.Anny(
            rig=rig,
            local_changes="all",
            facial_actions="all",
            phenotypes="all",
            skinning_method="lbs",
            pose_parameterization="local-ref",
        )
    model.eval()
    return model


def anny_version() -> str:
    import anny

    return anny.__version__
