"""K: causal per-leg features and impact forecasts feed one joint policy."""
import torch
from torch import nn
from torch.nn import functional as F

from .foot_memory import TTL

MARKER = "_spatial_actor_v1"
WINDOW_WIDTH = 4 * 4 * 2
LEG_WIDTH = 32
NEW_COLUMNS = WINDOW_WIDTH + 4 * LEG_WIDTH


class SpatialReadout(nn.Linear):
    """Project each leg separately, sharing weights across the four legs."""

    def __init__(self):
        # Sparse support + veto (two signs, four quadrants, four values),
        # plus the dilated field's probability and two local derivatives.
        super().__init__(2 * 4 * 4 + 3, LEG_WIDTH)
        self.mask_input = None  # Evaluation override, never persisted.
        self.register_buffer("units", torch.tensor([1., 1., 1., 1. / TTL] * 8), persistent=False)

    def forward(self, evidence, field):
        # The bank is stored sign-major. Group all 8 slots of one leg together
        # before projecting, preserving FL, FR, RL, RR at the actor boundary.
        slots = evidence.detach().unflatten(-1, (2, 4, 16)).transpose(-3, -2).flatten(-2)
        local = torch.cat((slots * self.units, field.detach().unflatten(-1, (4, 3))), -1)
        return F.elu(super().forward(local)).flatten(-2)


@torch.no_grad()
def install(model, frequency):
    """Convert a loaded I policy in place, or build K before a strict restore.

    Keep the trained residual encoder, FMN and motor MLP. Only the masked
    odometry suffix of the first linear layer is replaced. Zero new columns
    preserve the original *base* motor command, not the removed corrections.
    """
    from .distill_protocol import SPATIAL_ACTOR

    a, bank, field, risk = model.actor, model.foot_memory, model.risk_field, model.future_risk
    if (model.spatial_actor is not None or not model.adaptive_distill or not model.sync_read
            or model.plan_action is not None or bank is None or risk is None or risk.windows is None
            or field is None or field.control_mode != "future" or risk.field_predict is None
            or frequency not in (1.92, 2.56, 3.2)):
        raise ValueError("K requires synchronized Trot, a ToF bank, a future field and four forecasts")
    old = a.module[0]
    shared = a.residual_encoder[0].out_features + a.memory_dim
    if (not a.odometer_head_mask or a.module_config_dict.memory_combine_method != "concat"
            or old.in_features != shared + a.odometer_width):
        raise ValueError("K needs a concatenated FMN head with masked odometry")
    with torch.random.fork_rng(devices=[]):
        new = nn.Linear(shared + NEW_COLUMNS, old.out_features).to(old.weight)
        model.spatial_actor = SpatialReadout().to(old.weight).train(model.training)
    new.weight[:, :shared].copy_(old.weight[:, :shared])
    new.weight[:, shared:].zero_()
    new.bias.copy_(old.bias)
    a.module[0] = new.train(old.training)
    # No point selection, persistent swing lock, or correction parameters.
    model.candidates = field.sweep = None
    field.map_mode = "anchored"
    bank.frequency, bank.read_mode = frequency, "all"
    bank.stationary_bootstrap = bank.local_read = True
    bank.action_enabled = risk.enabled = False
    bank.spatial = bank.query = bank.mapper = None
    risk.correct = risk.field_correct = risk.windows.reaction = None
    model.action_profile = SPATIAL_ACTOR
    model.register_buffer(MARKER, model.home.new_ones((), dtype=torch.uint8))
    return model
