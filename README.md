# Learning to Hold Station

Conditional integration for 6-DOF control of underwater vehicles in time-varying currents.

Isaac Lab environment, training and evaluation code for **conditional integration
driven by control allocation** — a 6-DOF low-level tracker for a BlueROV2 Heavy
that keeps its accuracy when the current changes.

The policy observes a leaky, saturating integral of the pose error on top of the
usual 17 proprioceptive values. The thruster allocation matrix and the per-thruster
saturation are known in advance, so the part of a commanded wrench that the
thrusters cannot deliver can be computed exactly and projected back onto the six
control axes. An axis stops integrating only while its error asks for more force
in a direction the thrusters have already rejected. This adds no network
parameters, no observation dimensions and no current estimator.

## Installation

Requires Isaac Sim and Isaac Lab (developed against Isaac Sim 5.1 / Isaac Lab
0.54). Follow the Isaac Lab install guide, then run everything with the
interpreter that provides Isaac Lab:

```bash
git clone https://github.com/AojiLi/bluerov2-current-tracking.git
cd bluerov2-current-tracking
pip install -e .            # into the Isaac Lab environment
```

The pure Torch/NumPy parts (planner, PI controller, integral gate) run without
Isaac Lab:

```bash
python -m pytest -q
```

## Training

Four matched variants isolate each change. They share the reward, the PPO
hyper-parameters, the domain randomization and the training budget; the MLP
variants also share the network width.

```bash
python scripts/train_tracker.py --headless --variant lts                 --agent mlp
python scripts/train_tracker.py --headless --variant current             --agent mlp
python scripts/train_tracker.py --headless --variant current_integral    --agent mlp
python scripts/train_tracker.py --headless --variant current_integral_aw --agent mlp
```

| Variant | Observation | Current during training | Integral update |
|---|---|---|---|
| `lts` | 17-D | no | — |
| `current` | 17-D | yes | — |
| `current_integral` | 23-D | yes | leaky, saturating |
| `current_integral_aw` | 23-D | yes | leaky, saturating, allocation-gated |

Default budget is 1,500 PPO iterations with 2,048 environments — about five
minutes for an MLP on a single RTX 5070 Ti Laptop GPU. A checkpoint is written
every 50 iterations.

## Evaluation

Station keeping in fixed currents, over eight headings, with paired dynamics
samples:

```bash
python scripts/eval_strong_current.py --headless \
  --variant current_integral_aw --agent mlp \
  --checkpoint weights/aw_mlp/seed42.pt \
  --speeds 0,0.4,0.8,1.0,1.2 --directions-deg 0,45,90,135,180,225,270,315
```

Time-varying currents (`--scenario`): `sine` sweeps 0.4–1.2 m/s with an
eight-second period, `turn` rotates a 1.2 m/s current by 90 degrees after six
seconds, `turbulence` adds a clipped low-pass perturbation to a 0.8 m/s base
current, and `overload_release` holds 1.4 m/s for six seconds and then drops to
0.6 m/s.

```bash
python scripts/eval_strong_current.py --headless --scenario overload_release \
  --variant current_integral_aw --agent mlp \
  --checkpoint weights/aw_mlp/seed42.pt --record-time-series
```

Adverse dynamics are selected one at a time with `--thrust-scale`,
`--drag-scale`, `--battery-voltage-v` and `--cop-offset-m`. The same evaluator
runs the classical PI through the identical 6-D wrench interface with
`--controller pi`.

Closed-loop path following on a shared A* reference:

```bash
python scripts/eval_astar_tracking.py --headless --route turn \
  --controller policy --variant current_integral_aw --agent mlp \
  --checkpoint weights/aw_mlp/seed42.pt --record-trace
```

## Pretrained weights

`weights/` holds the 19 checkpoints behind the reported numbers — five training
seeds for the two integral MLPs and three for the other variants. Each was
selected on a separate validation seed from six candidates declared before
training, then frozen before the test bank was run once.
`weights/checkpoints.json` records which PPO iteration each file corresponds to.

```
weights/
├── lts_mlp/seed{42,43,44}.pt
├── current_mlp/seed{42,43,44}.pt
├── integral_mlp/seed{42..46}.pt
├── integral_gru/seed{42,43,44}.pt
└── aw_mlp/seed{42..46}.pt
```

## Figures

`scripts/plot_paper_figures.py` rebuilds every figure from the JSON summaries the
evaluators write, so no number is transcribed by hand. Run the evaluations first,
then:

```bash
python scripts/plot_paper_figures.py --only headline mechanism astar
```

`scripts/capture_isaac_figures.py` renders the scene stills headlessly in Isaac
Sim.

## Notes

- Every controller — learned or classical — outputs the same normalized 6-D
  wrench and goes through the same ArduSub VECTORED_6DOF allocation and
  per-thruster saturation, so swapping controllers never changes the allocator,
  the command range or the simulated dynamics.
- The current model is spatially uniform and horizontal. Evaluation can add a
  simplified pressure-centre moment, but there is no shear, wave, tether or CFD
  model.
- A* is static, CPU-based, two-dimensional and uses exact AABB maps. Obstacles
  serve as a geometric failure criterion; no collision impulse is simulated.
- The vehicle model and thruster layout come from
  [clydemcqueen/bluerov2_gz](https://github.com/clydemcqueen/bluerov2_gz) (MIT).

## Citation

The accompanying manuscript is in preparation; please cite this repository until
it appears.

## License

MIT. See `LICENSE`.
