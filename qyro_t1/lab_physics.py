"""Headless Isaac Lab 3.1 PhysicsManager for the original Toy MJCF and contact IDs."""

from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import warp as wp
from isaaclab.physics import PhysicsCfg, PhysicsManager
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass


class ToyPhysics(PhysicsManager):
    graph_warmup_ticks = 5

    def initialize(self, sim_context):
        super().initialize(sim_context)
        self.graph = None
        self.replays = self.ticks = 0
        self.num_envs = self._cfg.worlds
        self.mj_model = m = mujoco.MjModel.from_xml_string(self._cfg.xml)
        m.opt.timestep = sim_context.cfg.dt
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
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
        self.wp_data = mjw.make_data(m, nworld=self.num_envs, nconmax=64, njmax=256)
        self.data = SimpleNamespace(
            **{k: wp.to_torch(getattr(self.wp_data, k)) for k in ("qpos", "qvel", "ctrl", "xfrc_applied")}
        )
        self.model = SimpleNamespace(**{k: wp.to_torch(getattr(self.wp_model, k)) for k in fields})
        self.defaults = {k: getattr(self.model, k)[0].clone() for k in fields}

    def get_default_field(self, name):
        return self.defaults[name]

    def get_scene_data_backend(self):
        # No USD scene or visualizer consumers in this headless collector.
        return None

    def reset(self, soft=False):
        mjw.reset_data(self.wp_model, self.wp_data)

    def forward(self):
        mjw.forward(self.wp_model, self.wp_data)

    def step(self):
        if self._cfg.graph and self._device.startswith("cuda") and self.ticks >= self.graph_warmup_ticks:
            if self.graph is None:
                self.graph = self.capture(lambda: mjw.step(self.wp_model, self.wp_data))
            wp.capture_launch(self.graph)
            self.replays += 1
        else:
            mjw.step(self.wp_model, self.wp_data)
        self.ticks += 1
        return 1


@configclass
class ToyPhysicsCfg(PhysicsCfg):
    class_type: type = ToyPhysics
    worlds: int = 1
    xml: str = ""
    fields: tuple = ()
    graph: bool = False


def context(xml, worlds, device, dt, fields=(), graph=False):
    if SimulationContext.instance() is not None:
        raise RuntimeError("Toy needs one isolated Isaac Lab simulation per process")
    config = ToyPhysicsCfg(xml=xml, worlds=worlds, fields=fields, graph=graph)
    return SimulationContext(SimulationCfg(device=device, dt=dt, physics=config, visualizer_cfgs=[]))
