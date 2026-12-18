# ETH Zurich Terrain-Grounded Imagination

The modules in this directory are distributed under the accompanying [MIT license](LICENSE). They come from the ANYmal implementation of [Terrain-Grounded Imagination](https://github.com/leggedrobotics/terrain-grounded-imagination), by Matthias Heyrman and Marco Hutter, pinned at [ac75a32](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal). The source paths are relative to `tgi_anymal/src/tgi_anymal/` unless indicated otherwise.

| T1 file | ETH source and adaptation |
| --- | --- |
| `field.py`, `heightmap.py` | `mdp/field.py`, `mdp/heightmap.py`, unmodified. The height and risk grids are constructed from the same toy dimensions as the mjlab scene. |
| `terrain.py` | `mdp/terrain.py`, adapted nominal height and per-foot radii. `../wheel_geometry.py` replaces rear contact geometry with independent finite-cylinder contacts against the floor and static primitives. The original scan remains an input feature. |
| `rotations.py` | `mdp/rotations.py`, reproduced from the ANYmal package. |
| `networks.py` | `world_model/networks.py` and `mdp/mdp.py`. Keeps the ANYmal impulse model with frame-local increments, terrain-normal contact forces in a friction cone, contact Jacobian and learned force-to-state mapping. It uses 14 joint states, 12 actions, four feet, 13 reporting groups, 21 force application points and periodic phase inputs. Passive wheel dynamics are handled in `../wheel_dynamics.py`. The normalizers, policy and critic use float32 on CPU and CUDA. |
| `foothold.py` | `foot_pred/{model,labels,trainer}.py` and the shared `fpm/src/fpm/foot_pred/model.py` (repository root). Adapts the FPM architecture, contact-sequence labels and Huber objective. The targets are four yaw-local horizontal displacements from the current foot positions to the next real touchdown. Each foot's label has its own validity mask. |
| `returns.py` | `training/trainer.py`. Extracts the event-gated policy return and critic lambda return. The task supplies touchdown events and terminations. The learner adds per-sector wheel impact onsets. The policy return pays the reward on the event step and bootstraps from its post-step state. The optional T1 collision risk extension multiplies both imagined continuation terms by the conditional survival probability. Real targets use solver terminations. |

`../learner.py` assembles these modules with the mjlab T1 task. It uses supervised state, forces and loads on short autoregressive windows, BPTT through a frozen model and a critic fitted on real and imagined trajectories. The simulator provides the geometry of two forefeet and two passive rear wheels and differentiable terrain observations.

## TGI warm-up

[`training/trainer.py`](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal/src/tgi_anymal/training/trainer.py#L401-L438) and [`training/config.py`](https://github.com/leggedrobotics/terrain-grounded-imagination/blob/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal/src/tgi_anymal/training/config.py#L83-L93) define the model-only and fixed-scan phases. The T1 adaptation in `../warmup.py` refreshes per-foot labels on every 40-step rollout, uses T1 neutral scan centres, and reserves eight WM subupdates for the initial model-only phase. See [the course](../../CONTACT_COURSE.md) for batch sizes and transfer rules.
