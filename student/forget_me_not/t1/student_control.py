"""One-shot handoff from a frozen FMN actor to the joint delay line.

Only Play and student Eval use this path. The simulator may render sensors and
observe the transition, but cannot supply a plan, replacement or residual.
"""
import torch

from .distill_policy import JointStudent
from .train import _sample_action


class StudentCommands:
    def __init__(self, stream):
        self.model = stream.model
        self.lanes = stream.env.num_envs
        self.pending = None
        self.ticks = 0
        self.check(stream)
        self.clipped = torch.zeros((), dtype=torch.long, device=self.model.home.device)

    def check(self, stream):
        legs = stream.env.legs
        if (not isinstance(self.model, JointStudent) or self.model is not stream.model
                or self.model.training or stream.teacher is not None or stream.teacher_graph is not None
                or stream.demo_count or stream.ppo is not None or stream.ppo_lanes is not None
                or stream.fast or stream.adaptive or stream.dagger_mse or not legs.student_only or legs.labels
                or legs.pending_plan is not None or legs.label_graph is not None):
            raise RuntimeError("Student-only control requires a frozen student without training or teacher state")

    @torch.no_grad()
    def predict(self, stream, obs, fresh_ids):
        self.check(stream)
        if self.pending is not None:
            raise RuntimeError("Unconsumed student action")
        if obs.keys() - {"proprio", "command", "depth", "fresh", "depth_age_s"}:
            raise RuntimeError("Unexpected student input")
        mean, stream.state, obs["choice"] = _sample_action(self.model, obs, stream.state, fresh_ids)
        if mean.shape != (self.lanes, 12):
            raise RuntimeError("Expected one 12-joint student action per environment")
        # Inf would otherwise be silently turned into a valid joint limit.
        raw = self.model.home + self.model.joint_scale * mean
        if not (torch.isfinite(raw).all() & ~(stream.takeover | stream.demo).any()):
            raise RuntimeError("Invalid student action or nonzero takeover mask before physics")
        # Play can pause here. Keep an independent reference computed from
        # the same fixed home, scale and limits as the deployment controller.
        expected = raw.clamp(self.model.lo, self.model.hi)
        sensors = dict(proprio=obs["proprio"], command=obs["command"])
        if self.model.ik_alpha:
            from .nominal_gait import RESIDUAL_SCALE, nominal_action
            m = self.model
            nominal = nominal_action(**sensors, home=m.home, joint_scale=m.joint_scale, lo=m.lo, hi=m.hi)
            assisted = m.home + m.joint_scale * (nominal + RESIDUAL_SCALE * mean.tanh())
            limited = assisted.clamp(m.lo, m.hi)
            clipped = ((raw != expected) & (m.ik_alpha < 1.)) | (assisted != limited)
            expected = torch.lerp(expected, limited, m.ik_alpha)
        else:
            clipped = raw != expected
        self.pending = expected, clipped.sum()
        return self.model.decode(mean, **sensors), obs

    def consume(self, target):
        """Check the final target immediately before actuator delay, once per tick."""
        if self.pending is None:
            raise RuntimeError("Missing or replayed student action before actuator delay")
        (expected, clipped), self.pending = self.pending, None
        if (expected.dtype != target.dtype or expected.device != target.device
                or not torch.equal(target, expected)):
            raise RuntimeError("Modified student action before actuator delay")
        self.clipped.add_(clipped)
        self.ticks += 1

    def audit(self):
        return dict(source="student.act", checked_at="before_actuator_delay",
                    control_ticks=self.ticks, student_commands=self.ticks * self.lanes,
                    teacher_commands=0, clipped_joints=int(self.clipped))
