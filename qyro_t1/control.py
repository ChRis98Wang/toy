"""mjlab adapter for the shared Toy transition collector."""
from mjlab.managers.action_manager import ActionTerm
from .leg_control import LegControl


class LegAction(LegControl, ActionTerm):
    def __init__(self, cfg, env, settings, kd):
        super().__init__(cfg, env)
        self.setup(cfg, env, settings, kd)
