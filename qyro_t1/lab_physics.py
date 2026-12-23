"""Headless Isaac Lab 3.1 PhysicsManager for the original Toy MJCF and contact IDs."""

import gc
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp
from isaaclab.physics import PhysicsCfg, PhysicsManager
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass

from .lab_faults import LIMITS, SUBSTEPS, SolverFaults, epa_workspace


class ToyPhysics(PhysicsManager):
    graph_warmup_ticks = SUBSTEPS

    def initialize(self, sim_context):
        super().initialize(sim_context)
        self.graph = None
        self.post_step = None
        self.replays = self.ticks = 0
        self.num_envs = self._cfg.worlds
        self.mj_model = m = mujoco.MjModel.from_xml_string(self._cfg.xml)
        m.opt.timestep = sim_context.cfg.dt
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        # Cone type also determines MJWarp constraint layouts. Set it before
        # put_model/make_data and never switch it on a captured graph.
        m.opt.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                      "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[self._cfg.contact_cone]
        m.opt.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
        m.opt.gravity[:] = sim_context.cfg.gravity
        m.opt.iterations, m.opt.ls_iterations, m.opt.ccd_iterations = 12, 8, 32
        m.opt.impratio, m.opt.tolerance, m.opt.ls_tolerance = 1.0, 1e-8, 0.01
        self.mj_data = mujoco.MjData(m)
        mujoco.mj_forward(m, self.mj_data)
        fields = self._cfg.fields
        sizes = dict.fromkeys(fields, self.num_envs)
        if "body_mass" in sizes:
            sizes.update(
                dict.fromkeys(
                    ("body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0"),
                    self.num_envs,
                )
            )
        self.wp_model = mjw.put_model(m, batch_sizes=sizes)
        self.wp_model.opt.warn_overflow &= ~LIMITS
        self.wp_data = mjw.make_data(m, nworld=self.num_envs, nconmax=64, njmax=256)
        self.faults = SolverFaults(self.wp_data)
        self.data = SimpleNamespace(
            **{k: wp.to_torch(getattr(self.wp_data, k)) for k in ("qpos", "qvel", "ctrl", "xfrc_applied")}
        )
        self.model = SimpleNamespace(**{k: wp.to_torch(getattr(self.wp_model, k)) for k in fields})
        self.defaults = {k: getattr(self.model, k)[0].clone() for k in fields}

    def get_default_field(self, name):
        return self.defaults[name]

    def close(self):
        try:
            super().close()
        finally:
            # Lab's base close clears callbacks and the simulation reference.
            # The contact decoder and solver graph are owned by this subclass.
            self.graph = self.post_step = None

    def get_scene_data_backend(self):
        # No USD scene or visualizer consumers in this headless collector.
        return None

    def reset(self, soft=False):
        mjw.reset_data(self.wp_model, self.wp_data)

    def forward(self):
        with epa_workspace():
            self.wp_data.overflow.zero_()
            mjw.forward(self.wp_model, self.wp_data)

    def _solve(self):
        # Unlike Newton, raw MJWarp 4.1 leaves overflow bits set until reset.
        # Clear before each solve, including on graph replay, to count hits once.
        with epa_workspace():
            self.wp_data.overflow.zero_()
            mjw.step(self.wp_model, self.wp_data)
        if self.post_step is not None:
            self.post_step()
        self.faults.record()

    def check_step(self):
        # Isaac Lab also calls this after every tick. No readback or allocation:
        # LabEnv consumes the sticky masks with its 20 ms reset decision.
        return self.faults.fatal, self.faults.local

    def capture(self, fn):
        # The headless trainer already binds Warp and Torch to one non-default
        # stream. Keep that dependency and use Lab Newton's thread-local mode.
        if not self._device.startswith("cuda"):
            return super().capture(fn)
        stream = wp.get_stream(self._device)
        if not stream.cuda_stream or stream.cuda_stream != torch.cuda.current_stream(self._device).cuda_stream:
            raise RuntimeError("Toy physics graph requires one shared non-default Warp and Torch stream")
        enabled = gc.isenabled()
        gc.disable()
        try:
            with wp.ScopedCapture(stream=stream, capture_mode=wp.CaptureMode.THREAD_LOCAL) as capture:
                fn()
            return capture.graph
        finally:
            if enabled:
                gc.enable()

    def after_replay(self, num_steps):
        self.ticks += num_steps
        self.replays += num_steps
        return num_steps

    def step(self):
        if self._cfg.graph and self._device.startswith("cuda") and self.ticks >= self.graph_warmup_ticks:
            if self.graph is None:
                self.graph = self.capture(self._solve)
            wp.capture_launch(self.graph)
            self.replays += 1
        else:
            self._solve()
        self.ticks += 1
        return 1


@configclass
class ToyPhysicsCfg(PhysicsCfg):
    class_type: type = ToyPhysics
    worlds: int = 1
    xml: str = ""
    fields: tuple = ()
    graph: bool = False
    contact_cone: str = "pyramidal"


def context(xml, worlds, device, dt, fields=(), graph=False, *, contact_cone="pyramidal"):
    if contact_cone not in ("pyramidal", "elliptic"):
        raise ValueError("Unknown Toy contact cone")
    if SimulationContext.instance() is not None:
        raise RuntimeError("Toy needs one isolated Isaac Lab simulation per process")
    config = ToyPhysicsCfg(xml=xml, worlds=worlds, fields=fields, graph=graph, contact_cone=contact_cone)
    return SimulationContext(SimulationCfg(device=device, dt=dt, physics=config, visualizer_cfgs=[]))
