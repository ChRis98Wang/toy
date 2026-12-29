"""Training-only, independent MJWarp solver for same-state landing trials.

A group is one source world. Its arms share the exact integration state, physical
domain and applied wrench tape. Only motor controls may differ within a group.
No Lab callbacks, policy state, reset logic or random streams run in this scene.
"""

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from qyro_t1.lab_contacts import _reduce, _sole
from qyro_t1.lab_faults import SUBSTEPS, SolverFaults, epa_workspace
from t1 import robot
from t1.eth.rotations import quat_to_mat


# Match ToyPhysics.initialize and lab_layout.install_layout, respectively.
_DERIVED = ("body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0")
_LAYOUT = ("geom_pos", "geom_quat", "geom_size", "geom_aabb", "geom_rbound", "geom_rgba")


class ParallelPhysics:
    """Persistent G*K fork worlds. Call snapshot before the first recorded command."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, env, groups: int, arms: int):
        sim = env.sim
        if groups < 1 or arms < 2:
            raise ValueError("Need at least one source world and two landing trials")
        self.sim = sim
        self.shape = (groups, arms)
        self.n = n = groups * arms
        self.device = dev = sim.wp_data.qpos.device
        self._stream = wp.get_stream(dev).cuda_stream if dev.is_cuda else None
        self._check_stream()
        self._ready = False
        self._graph = None
        self._primed = False
        m = sim.mj_model
        if m.nu != 12 or m.nq != 21 or abs(m.opt.timestep - .004) > 1e-9:
            raise ValueError("Expected T1 direct joint control at 4 ms")
        fields = set(vars(sim.model))
        if "body_mass" in fields:
            fields.update(_DERIVED)
        with wp.ScopedDevice(dev):
            self.model = mjw.put_model(m, batch_sizes=dict.fromkeys(fields, n))
            self.model.opt.warn_overflow = sim.wp_model.opt.warn_overflow
            self.data = d = mjw.make_data(
                m, nworld=n, nconmax=sim.wp_data.naconmax // sim.num_envs, njmax=sim.wp_data.njmax)
            self._faults = SolverFaults(d)
            width = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)
            self._all = wp.empty((sim.num_envs, width), dtype=float, device=dev)
            self._picked = wp.empty((n, width), dtype=float, device=dev)

        # set_const has already calculated the derived arrays in live precision.
        # Keep model and data addresses stable across all future graph replays.
        self._gathers = [(wp.to_torch(getattr(sim.wp_model, key)), wp.to_torch(getattr(self.model, key)))
                         for key in sorted(fields)]
        # World geoms are welded. MJWarp skips their poses during kinematics.
        self._gathers.extend((wp.to_torch(getattr(sim.wp_data, key)), wp.to_torch(getattr(d, key)))
                             for key in ("geom_xpos", "geom_xquat"))
        self._gathers.append((wp.to_torch(self._all), wp.to_torch(self._picked)))
        if any(src.shape[0] != sim.num_envs for src, _ in self._gathers):
            raise ValueError("Physical domain must be batched per source world")
        self._ctrl = wp.to_torch(d.ctrl).view(groups, arms, m.nu)
        self._xfrc = wp.to_torch(d.xfrc_applied).view(groups, arms, m.nbody, 6)
        self._qpos = wp.to_torch(d.qpos).view(groups, arms, m.nq)
        self._groups = wp.from_torch(env.legs.groups.clone())
        self._live_toys = env.legs.toy_indices
        self._toys = wp.from_torch(self._live_toys.clone())
        self._ids = wp.from_torch(torch.arange(d.naconmax, device=self._ctrl.device, dtype=torch.int32))
        self._raw = wp.zeros(d.naconmax, dtype=wp.spatial_vector, device=dev)
        self._sole = wp.zeros((n, 2, 4), dtype=float, device=dev)
        self._sole_view = wp.to_torch(self._sole).view(groups, arms, 2, 4)
        # _reduce with num_toys=0 retains the 13 body peaks, skips the optional
        # per-object summary. The chassis (last slot) cannot label a leg.
        self._contacts = wp.zeros(65 * n, dtype=float, device=dev)
        self._body = wp.to_torch(self._contacts)[52*n:].view(groups, arms, 13)

    def _check_stream(self):
        if self.device.is_cuda:
            stream = wp.get_stream(self.device).cuda_stream
            if not stream or stream != self._stream or stream != torch.cuda.current_stream(self.device.alias).cuda_stream:
                raise RuntimeError("Fork physics needs the shared non-default Warp/Torch stream")

    @torch.no_grad()
    def snapshot(self, lanes: torch.Tensor):
        """Duplicate selected source lanes, including warm start and applied forces."""
        self._ready = False
        if (lanes.shape != (self.shape[0],) or lanes.dtype != torch.long
                or lanes.device != self._ctrl.device):
            raise ValueError("Expected device-local int64 lane indices [G]")
        self._check_stream()
        with wp.ScopedDevice(self.device):
            side = lanes.repeat_interleave(self.shape[1])
            mjw.get_state(self.sim.wp_model, self.sim.wp_data, self._all, mjw.State.INTEGRATION)
            for src, dst in self._gathers:
                torch.index_select(src, 0, side, out=dst)
            for key in _LAYOUT:
                wp.copy(getattr(self.model, key), getattr(self.sim.wp_model, key))
            wp.to_torch(self._toys).copy_(self._live_toys)
            mjw.set_state(self.model, self.data, self._picked, mjw.State.INTEGRATION)
        self._ready = True

    def _solve(self):
        d, dev = self.data, self.device
        with epa_workspace():
            d.overflow.zero_()
            mjw.step(self.model, d)
        mjw.contact_force(self.model, d, self._ids, True, self._raw)
        c = d.contact
        wp.launch(_reduce, dim=self._raw.size, device=dev,
                  inputs=[d.nacon, c.worldid, c.geom, self._raw, self._groups,
                          self._toys, .5, self.n, 0, wp.vec2i(-1, -1)],
                  outputs=[self._contacts, None])
        wp.launch(_sole, dim=self._raw.size, device=dev,
                  inputs=[d.nacon, c.worldid, c.geom, c.frame, self._raw, self._groups],
                  outputs=[self._sole])
        self._faults.record()

    @torch.no_grad()
    def run(self, ctrl: torch.Tensor, xfrc: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run [ticks,5,G,K,12] delayed commands and [ticks,5,G,bodies,6] wrenches."""
        if not self._ready:
            raise RuntimeError("A fresh snapshot is required for every trial")
        if (ctrl.ndim != 5 or not len(ctrl) or ctrl.shape[1:] != (SUBSTEPS, *self._ctrl.shape)
                or xfrc.shape != (len(ctrl), SUBSTEPS, self.shape[0], *self._xfrc.shape[-2:])
                or any(x.device != self._ctrl.device or x.dtype != torch.float32 for x in (ctrl, xfrc))):
            raise ValueError("Invalid delayed motor command or external wrench tape")
        self._check_stream()
        self._ready = False
        # Keep a malformed tape out of the solver without a host synchronization.
        bad_ctrl = ~torch.isfinite(ctrl)
        bad_wrench = ~torch.isfinite(xfrc)
        fault = bad_ctrl.any((1, 4)) | bad_wrench.any((1, 3, 4))[..., None]
        ctrl = ctrl.masked_fill(bad_ctrl, 0.)
        xfrc = xfrc.masked_fill(bad_wrench, 0.)
        shape = (len(ctrl), *self.shape)
        poses = ctrl.new_empty((*shape, 21))
        sole = ctrl.new_empty((*shape, 2, 4))
        leg = ctrl.new_empty((*shape, 4))
        foot = torch.empty_like(leg)
        with wp.ScopedDevice(self.device):
            for t in range(len(ctrl)):
                if self.device.is_cuda and self._primed and self._graph is None:
                    # Same capture discipline as Lab, no live sim.step or post_step.
                    self._graph = self.sim.capture(self._solve)
                self._sole.zero_()
                self._contacts.zero_()
                for j in range(SUBSTEPS):
                    self._ctrl.copy_(ctrl[t, j])
                    self._xfrc.copy_(xfrc[t, j, :, None])
                    if self._graph is None:
                        self._solve()
                    else:
                        wp.capture_launch(self._graph)
                self._primed = True
                poses[t].copy_(self._qpos)
                sole[t].copy_(self._sole_view)
                # FOOT geometry, including side contact. Housing is a shank geometry.
                foot[t].copy_(self._body[..., :4])
                leg[t].copy_(self._body[..., :12].unflatten(-1, (3, 4)).amax(-2))
                # Broad/narrow phase share storage across trials. On fatal
                # overflow, other lanes' missing contacts cannot certify safety.
                fault[t] |= self._faults.local.view(self.shape) | self._faults.fatal.any()
        # mjw.step leaves site_xpos at the pre-integration state. Compute FK
        # directly from the final qpos of each 20 ms interval instead.
        base, quat, joints = poses.split((3, 4, 14), dim=-1)
        with torch.autocast(device_type=poses.device.type, enabled=False):
            R = quat_to_mat(quat)
            xy = robot.feet(base, R, joints)[..., :2]
        fault |= ~(torch.isfinite(leg).all(-1) & torch.isfinite(sole).all((-2, -1))
                   & torch.isfinite(xy).all((-2, -1)))
        return dict(sole_toy_peak_n=sole[..., 0, :], sole_surface_peak_n=sole[..., 1, :],
                    foot_toy_peak_n=foot, leg_toy_peak_n=leg, sole_xy=xy, base=base, upright=R[..., 2, 2], fault=fault)
