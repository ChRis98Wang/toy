# ETH Zurich Terrain-Grounded Imagination

The modules in this directory are distributed under the accompanying [MIT license](LICENSE). They come from the ANYmal implementation of [Terrain-Grounded Imagination](https://github.com/leggedrobotics/terrain-grounded-imagination), by Matthias Heyrman and Marco Hutter, pinned at [ac75a32](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal). The source paths are relative to `tgi_anymal/src/tgi_anymal/` unless indicated otherwise.

| T1 file | ETH source and adaptation |
| --- | --- |
| `field.py`, `heightmap.py` | `mdp/field.py`, `mdp/heightmap.py`, unmodified. The height and risk grids are constructed from the same toy dimensions as the mjlab scene. |
| `terrain.py` | `mdp/terrain.py`, adapted nominal height and per-foot radii. `../task.py` applies finite-width wheel support in the returned surface-normal direction. The field still looks up the nearest column to the wheel center, so it approximates curved side contacts. |
| `rotations.py` | `mdp/rotations.py`, reproduced from the ANYmal package. |
| `networks.py` | `world_model/networks.py` and `mdp/mdp.py`. Keeps the ANYmal impulse model with frame-local increments, terrain-normal contact forces in a friction cone, contact Jacobian and learned force-to-state mapping. It uses 14 joint states, 12 actions, four feet, 13 contact bodies and periodic phase inputs. The normalizers, policy and critic use float32 on CPU and CUDA. |
| `foothold.py` | `foot_pred/{model,labels,trainer}.py` and the shared `fpm/src/fpm/foot_pred/model.py` (repository root). Adapts the FPM architecture, contact-sequence labels and Huber objective. The targets are four yaw-local horizontal displacements from the current foot positions to the next real touchdown. Each foot's label has its own validity mask. |
| `returns.py` | `training/trainer.py`. Extracts the event-gated policy return and critic lambda return. The task supplies touchdown events and terminations. The policy return pays the reward on the event step and bootstraps from its post-step state. The optional T1 toy-risk experiment discounts imagined continuations by the probability of avoiding an over-limit contact. |

`../learner.py` assembles these modules with the mjlab T1 task. It uses supervised state, forces and loads on short autoregressive windows, BPTT through a frozen model and a critic fitted on real and imagined trajectories. The simulator provides the geometry of two forefeet and two passive rear wheels and differentiable terrain observations.
