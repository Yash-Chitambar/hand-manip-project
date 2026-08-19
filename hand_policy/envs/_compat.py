"""Compatibility shims for upstream version skew. Import this BEFORE mujoco_playground.

Why this exists
---------------
`mujoco_playground` (0.2.0) still calls `jax.numpy.clip(x, a_max=...)`. JAX deprecated the
`a_min`/`a_max` keywords in 0.4.27 and removed them in 0.6, so on a current JAX the LEAP hand
envs raise `TypeError: clip() got an unexpected keyword argument 'a_max'` on the first step --
after reset succeeds, which makes it look like your code broke rather than the library.

The alternative was pinning jax<0.6, which drags flax and brax back to versions whose
dependency `pytinyrenderer` does not build on Apple Silicon. So: shim one function.

Delete this file (and its import in mjx_vec_env.py) once playground ships the fix; check with
    grep -rn "a_max" $(python -c "import mujoco_playground,os;print(os.path.dirname(mujoco_playground.__file__))")
"""

from __future__ import annotations


def patch_jnp_clip() -> bool:
    """Restore a_min/a_max kwargs on jax.numpy.clip. Returns True if a patch was applied."""
    import jax.numpy as jnp

    if getattr(jnp.clip, "_hand_policy_shim", False):
        return True

    import inspect

    try:
        params = inspect.signature(jnp.clip).parameters
    except (TypeError, ValueError):
        params = {}
    if "a_max" in params:
        return False  # old JAX; nothing to do

    _orig = jnp.clip

    def clip(x, min=None, max=None, a_min=None, a_max=None, **kw):
        return _orig(x, a_min if min is None else min, a_max if max is None else max, **kw)

    clip._hand_policy_shim = True
    jnp.clip = clip
    return True
