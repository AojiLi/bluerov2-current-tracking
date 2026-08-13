# Isaac Lab checks

These scripts exercise the retained BlueROV2 Heavy simulation integration.
They must run from an environment with Isaac Lab and PyTorch installed.

```bash
python sim_checks/verify_thrusters.py
python sim_checks/release_tests.py --headless
```

- `verify_thrusters.py` checks the eight-thruster geometry and wrench rank.
- `release_tests.py` checks neutral release, surge response, and yaw decay.
