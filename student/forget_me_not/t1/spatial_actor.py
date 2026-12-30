"""K joint actors. The choice of inputs changes the motor layer itself."""
import torch
from torch import nn
from torch.nn import functional as F

from .distill_protocol import K_MODES
from .foot_memory import TTL

MARKER = "_spatial_actor_v1"
CONCAT_MARKER = "_k_concat_v1"
MAP_CONCAT_MARKER = "_k_map_concat_v1"
HISTORY_MARKERS = {
    "concat": CONCAT_MARKER,
    "map-concat": MAP_CONCAT_MARKER,
    "wheel-risk": "_k_wheel_risk_v1",
}
WINDOW_WIDTH = 4 * 4 * 2
MAP_READ_WIDTH = 32
LEG_WIDTH = 32
NEW_COLUMNS = WINDOW_WIDTH + 4 * LEG_WIDTH
TIME_WIDTHS = {"cumulative": WINDOW_WIDTH, "lead": 3 * 4 * 2, "off": 0}


class _Readout:
    """Build exactly the same actor features during sampling and replay."""

    @property
    def side_history(self):
        return K_MODES[self.inputs].side_history

    @property
    def map_history(self):
        return self.landing_bank or K_MODES[self.inputs].map_history

    @property
    def landing_bank(self):
        return hasattr(self, "landing_reader")

    @property
    def wheel_risk(self):
        return K_MODES[self.inputs].wheel_risk

    @property
    def map_width(self):
        if self.landing_bank:
            return self.landing_reader.read_width
        from .map_history import MAP_WIDTH, WHEEL_MAP_WIDTH
        return WHEEL_MAP_WIDTH if self.wheel_risk else MAP_WIDTH

    def actor_input(self, head, windows, evidence, field):
        spec = K_MODES[self.inputs]
        parts = [head]
        if spec.temporal != "off":
            time = windows.detach()
            if spec.temporal == "lead":
                # Nested CDF differences give first-crossing mass after 40 ms.
                # Never look ahead in the rollout or condition on observed hits.
                time = torch.diff(time, dim=-3).clamp_min(0.)
            time = time.flatten(-3)
            parts.append(torch.zeros_like(time) if self.mask_input == "time" else time)
        if spec.spatial:
            local = self(evidence, field)
            parts.append(torch.zeros_like(local) if self.mask_input == "space" else local)
        return torch.cat(parts, -1) if len(parts) > 1 else head


class ReducedReadout(_Readout, nn.Module):
    """No spatial projection or unused action weights."""

    def __init__(self, inputs):
        super().__init__()
        self.inputs = inputs
        self.mask_input = None


class SpatialReadout(_Readout, nn.Linear):
    """Project each leg separately, sharing weights across the four legs."""

    def __init__(self, inputs="full", *, landing_context=None, parallel_footholds=False, path=False, trajectory=False):
        # Sparse support + veto (two signs, four quadrants, four values),
        # plus the landing Transformer read or the legacy field triplet.
        from .landing_transformer import LandingTransformer, OUTPUT
        super().__init__(2 * 4 * 4 + (OUTPUT if landing_context else 3), LEG_WIDTH)
        if landing_context:
            self.landing_reader = LandingTransformer(landing_context, parallel_footholds=parallel_footholds,
                                                     path=path, trajectory=trajectory)
        self.inputs = inputs
        self.mask_input = None  # Evaluation override, never persisted.
        self.register_buffer("units", torch.tensor([1., 1., 1., 1. / TTL] * 8), persistent=False)

    def forward(self, evidence, field):
        # The bank is stored sign-major. Group all 8 slots of one leg together
        # before projecting, preserving FL, FR, RL, RR at the actor boundary.
        slots = evidence.detach().unflatten(-1, (2, 4, 16)).transpose(-3, -2).flatten(-2)
        # Only the Transformer read can carry action gradients. The legacy
        # per-leg map summary and the sparse measurements are constants.
        context = field if self.landing_bank else field.detach().unflatten(-1, (4, 3))
        local = torch.cat((slots * self.units, context), -1)
        return F.elu(super().forward(local)).flatten(-2)


@torch.no_grad()
def install(model, frequency, inputs="full", *, motion_k=False):
    """Install a direct actor on a fresh or loaded backbone before optimizer setup.

    Keep the trained residual encoder, FMN and motor MLP. Only the masked
    odometry suffix of the first linear layer is replaced. Zero new columns
    preserve the original *base* motor command, not the removed corrections.
    """
    from .distill_protocol import SPATIAL_ACTOR
    from .rl_clock import HZ

    if inputs not in K_MODES:
        raise ValueError("Unknown K actor inputs")
    a, bank, field, risk = model.actor, model.foot_memory, model.risk_field, model.future_risk
    if (model.spatial_actor is not None or not model.adaptive_distill or not model.sync_read
            or model.plan_action is not None or bank is None or risk is None or risk.windows is None
            or field is None or field.control_mode != "future" or risk.field_predict is None
            or (frequency not in (1.92, 2.56, 3.2) and not (
                frequency == HZ and inputs == "full" and motion_k and field.path_footholds))):
        raise ValueError("K requires synchronized Trot, a ToF bank, a future field and four forecasts")
    old = a.module[0]
    shared = a.residual_encoder[0].out_features + a.memory_dim
    if (not a.odometer_head_mask or a.module_config_dict.memory_combine_method != "concat"
            or old.in_features != shared + a.odometer_width):
        raise ValueError("K needs a concatenated FMN head with masked odometry")
    spec = K_MODES[inputs]
    extra = TIME_WIDTHS[spec.temporal] + (4 * LEG_WIDTH if spec.spatial else 0)
    if spec.side_history:
        # The sync reader supplies a separate history read before actor_input.
        extra += WINDOW_WIDTH
    if spec.map_history:
        extra += MAP_READ_WIDTH
    with torch.random.fork_rng(devices=[]):
        # Initialize shared projections before any mode-dependent random draw.
        if field.sole and (inputs != "full" or not motion_k):
            raise ValueError("Landing memory requires K-Motion Full")
        readout = (SpatialReadout(inputs, landing_context=shared if field.sole else None,
                                  parallel_footholds=field.parallel_footholds, path=field.path_footholds,
                                  trajectory=field.trajectory_footholds)
                   if spec.spatial else ReducedReadout(inputs))
        if spec.map_history:
            from .risk_field import RES
            # Use each pooled 2x2 cell's centre. No bias keeps empty reads silent.
            readout.register_buffer("map_centres", field._centres[::2, ::2] + .5 * RES, persistent=False)
            readout.map_encoder = nn.Sequential(nn.Linear(readout.map_width, MAP_READ_WIDTH, bias=False), nn.ELU())
            if spec.wheel_risk:
                field.enable_wheel_risk()
        if motion_k:
            from .k_motion import MotionFusion, WIDTH
            from .k_motion_forecast import LegForecast
            readout.motion = MotionFusion(shared + extra)
            new = nn.Linear(2 * WIDTH, old.out_features).to(old.weight)
            risk.leg_refine = LegForecast().to(old.weight).train(model.training)
        else:
            new = nn.Linear(shared + extra, old.out_features).to(old.weight)
        model.spatial_actor = readout.to(old.weight).train(model.training)
        if spec.write_risk:
            # Same initial actions as Pure. A zero forecast after reset must
            # remain a no-op even after the projection has learned.
            writer = nn.Linear(WINDOW_WIDTH, a.embedding.in_features, bias=False)
            nn.init.zeros_(writer.weight)
            model.risk_writer = writer.to(old.weight).train(model.training)
    if not motion_k:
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
    if inputs in HISTORY_MARKERS:
        # K-Lite has the same linear shape but consumes the current forecast.
        # A distinct key also prevents a raw strict state-dict interchange.
        model.register_buffer(HISTORY_MARKERS[inputs], model.home.new_ones((), dtype=torch.uint8))
    return model
