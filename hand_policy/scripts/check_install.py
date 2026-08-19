"""Sanity-check the whole stack. Run this first, on BOTH machines.

    python -m hand_policy.scripts.check_install
"""

from __future__ import annotations

import platform
import sys


def main() -> int:
    ok = True
    print(f"python  {sys.version.split()[0]}  ({platform.machine()} / {platform.system()})")

    try:
        import jax

        devs = jax.devices()
        print(f"jax     {jax.__version__}  devices={devs}")
        if devs[0].platform == "gpu":
            print("        -> GPU backend: MJX will be fast. This is your training box.")
        else:
            print("        -> CPU backend: MJX will be SLOW. Prototype here, train elsewhere.")
    except Exception as e:
        ok = False
        print(f"jax     FAILED: {e}")

    try:
        import torch

        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        extra = f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""
        print(f"torch   {torch.__version__}  best device={dev}{extra}")
    except Exception as e:
        ok = False
        print(f"torch   FAILED: {e}")

    try:
        import mujoco

        print(f"mujoco  {mujoco.__version__}")
    except Exception as e:
        ok = False
        print(f"mujoco  FAILED: {e}")

    try:
        from mujoco_playground import manipulation

        hands = [e for e in manipulation.ALL_ENVS if "Leap" in e]
        print(f"playground  hand envs: {hands}")
    except Exception as e:
        ok = False
        print(f"playground  FAILED: {e}")

    try:
        from hand_policy.config import EnvConfig

        print(f"hand_policy  importable, default env = {EnvConfig().env_name}")
    except Exception as e:
        ok = False
        print(f"hand_policy  FAILED: {e}")

    print("\nOK" if ok else "\nSOMETHING IS BROKEN -- fix before Lesson 1")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
