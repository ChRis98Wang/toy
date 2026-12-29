"""Run the author's Torch ForgetMeNotMemory on an asynchronous T1 sensor stream.

Only a newly arrived depth image creates a token. At intermediate control
ticks the GRU still updates the old tokens' poses, and the residual branch
sees the latest proprioception (including the gait clock).
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import yaml

from . import map_history
from .depth import FAR, NEAR
from .spatial_actor import WINDOW_WIDTH
from .sync_read import HISTORY, RECENT, exposure_offset

from forget_me_not.algorithms.modules.memory import AuxTerrainTarget
from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import (
    ForgetMeNotMemory, pose_advance_torch,
)


@lru_cache(maxsize=1)
def _preset():
    config = Path(__file__).resolve().parents[2] / "configs/stones/fgn.yaml"
    if not config.is_file():  # Installed wheel has the exact actor subtree.
        with Path(__file__).with_name("assets").joinpath("stones_actor.yaml").open() as f:
            return yaml.safe_load(f)
    with config.open() as f:
        return yaml.safe_load(f)["algo"]["config"]["module_dict"]["actor"]


def actor_config(profile):
    cfg = deepcopy(_preset())
    if profile == "small":
        # Preserve the full 40 + 160 temporal capacity even on CPU.
        cfg.update(txl_d_model=64, txl_nhead=4, txl_num_layers=2,
                   txl_dim_feedforward=128, obs_encoding_dim=96)
        cfg["layer_config"]["hidden_dims"] = [128, 64]
        cfg["odometer"].update(hidden_dim=64, encoding_dim=64)
    elif profile == "compact":
        # Same six layers, 32 channels per head and 40 + 160 memory slots.
        # Keep the full odometer, sensor encoders and motor interface.
        cfg.update(txl_d_model=128, txl_nhead=4, txl_num_layers=6,
                   txl_dim_feedforward=512, obs_encoding_dim=128)
    elif profile == "m":
        from .legacy_m import LONG, RECENT
        cfg.update(txl_d_model=192, txl_nhead=6, txl_num_layers=4,
                   txl_dim_feedforward=512, obs_encoding_dim=192,
                   txl_recent_entries=RECENT, txl_memory_length=RECENT + LONG, txl_retention_half_life=8)
        cfg["layer_config"]["hidden_dims"] = [256, 128]
    elif profile != "paper":
        raise ValueError("profile should be small, compact, m or paper")
    cfg["output_dim"] = [12]
    cfg["odometer"]["input_terms"] = ["proprio"]
    cfg["odometer"]["gyro_waist_dofs"] = []
    for key in ("odometer", "layer_config"):
        cfg[key] = SimpleNamespace(**cfg[key])
    return SimpleNamespace(**cfg)


def _mirror():
    # Reflection across the sagittal plane. Angular velocity is axial.
    indices, sign = list(range(6)), [-1, 1, -1, 1, -1, 1]
    for offset in (6, 18, 30):
        for leg in (1, 0, 3, 2):
            indices.extend(range(offset + leg * 3, offset + leg * 3 + 3))
            sign.extend([-1, 1, 1])
    # Left/right reflection is a half-cycle shift of a diagonal trot.
    return indices + [42, 43], sign + [-1, -1]


class T1Policy(nn.Module):
    """Asymmetric actor-critic. Only value() has access to simulation labels."""

    def __init__(self, profile="small", command_mode="velocity", camera="legacy"):
        super().__init__()
        self.profile = profile
        self.camera = camera
        self.sync_reader = None
        if command_mode not in ("velocity", "waypoint"):
            raise ValueError(f"Unsupported command mode {command_mode!r}")
        self.command_mode = command_mode
        self.command_dim = 5 if command_mode == "waypoint" else 3
        if command_mode == "waypoint":
            self.register_buffer("waypoint_scale", torch.tensor([.2, .2, 1., 1., .02]), persistent=False)
        cfg = actor_config(profile)
        terms = {"proprio": 44, "command": self.command_dim, "camera_depth": 42 * 72}
        self.actor = a = ForgetMeNotMemory(
            {"actor_obs": sum(terms.values())}, cfg, {"actor_obs": 1},
            obs_term_dims={"actor_obs": terms},
            obs_term_shapes={"actor_obs": {"camera_depth": (1, 42, 72)}},
            aux_terrain_target=AuxTerrainTarget(0, 81, tuple(range(45, 81)), tuple(range(36))),
        )
        a.set_odometer_mirror(*_mirror())
        a.init_backbone_parameters()
        a.init_side_odometer()
        # Start close to the T1 IK baseline, not a random absolute posture.
        nn.init.orthogonal_(a.module[-1].weight, gain=0.01)
        nn.init.zeros_(a.module[-1].bias)
        self.depth_dim = cfg.observation_encoders["camera_depth"][-1]
        self.plan_action = None
        self.foot_memory = None
        self.future_risk = None
        self.candidates = None
        self.risk_field = None
        self.spatial_actor = None
        self.risk_writer = None
        self.log_std = nn.Parameter(torch.full((12,), -2.6))
        self.critic = nn.Sequential(nn.Linear(44 + self.command_dim + 81 + 3, 256), nn.ELU(),
                                    nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
        self.register_buffer("scale", torch.tensor([.25] * 3 + [1.] * 15 + [.05] * 12 + [1.] * 14))

    def load_transfer(self, state_dict, source_mode):
        """Load weights for a fresh run. Normal checkpoint resumes always load strictly."""
        if source_mode == self.command_mode:
            return self.load_state_dict(state_dict, strict=True)
        if (source_mode, self.command_mode) != ("velocity", "waypoint"):
            raise ValueError(f"Unsupported command transfer {source_mode!r} to {self.command_mode!r}")
        # Only these projections consume [proprio, command, vision or critic labels].
        # Preserve both flanks and initialize the new columns to zero, equivalent
        # to the source policy evaluated with a zero velocity command.
        weights = state_dict.copy()
        start = self.scale.numel()
        for name in ("actor.memory_encoder.0.weight", "actor.residual_encoder.0.weight", "critic.0.weight"):
            old = weights.get(name)
            rows, width = self.get_parameter(name).shape
            if old is None or old.shape != (rows, width - self.command_dim + 3):
                raise ValueError(f"Expected a matching velocity checkpoint at {name}")
            weights[name] = torch.cat((old[:, :start], old.new_zeros((rows, self.command_dim)), old[:, start+3:]), 1)
        return self.load_state_dict(weights, strict=True)

    def encode_depth(self, image):
        """V25 keeps the complete 0.25–6 m interval, including its far return."""
        if self.camera == "tof_v25":
            return (image.clamp(NEAR, FAR) - (NEAR+FAR)/2) / ((FAR-NEAR)/2)
        return (image.clamp(.2, 4.) - 2.1) / 1.9

    def encode_command(self, command):
        """Normalize heading-frame xy by 5 m and remaining time by 50 s at the network boundary."""
        if command.shape[-1] != self.command_dim:
            raise ValueError(f"Expected {self.command_dim} values for {self.command_mode} commands")
        return command * self.waypoint_scale if self.command_mode == "waypoint" else command

    def initial(self, batch_size):
        """One row per robot: transformer cache, side GRU state, latest CNN feature."""
        extra = HISTORY * 3 if self.sync_reader is not None else 0
        extra += self._bias_size + self._side_size + getattr(self.plan_action, "state_size", 0)
        extra += getattr(self.risk_field, "state_size", 0)
        extra += getattr(self.candidates, "state_size", 0)
        if self.foot_memory is not None:
            extra += self.foot_memory.state_size
        return self.scale.new_zeros((batch_size, self.actor.state_dim + self.depth_dim + extra))

    @property
    def _risk_history_size(self):
        return RECENT * WINDOW_WIDTH if getattr(self.spatial_actor, "side_history", False) else 0

    @property
    def _side_size(self):
        if getattr(self.spatial_actor, "map_history", False):
            if self.spatial_actor.landing_bank:
                from .landing_bank import SLOT, PARALLEL_SLOT, PATH_SLOT
                if self.risk_field.path_footholds:
                    return RECENT * PATH_SLOT
                return RECENT * (PARALLEL_SLOT if self.risk_field.parallel_footholds else SLOT)
            return RECENT * (self.spatial_actor.map_width + 4)
        return self._risk_history_size

    @property
    def replay_forecasts(self):
        """Both delayed K variants reuse the forecasts issued during collection."""
        return self.risk_writer is not None or self._risk_history_size > 0

    def _risk_history(self, state):
        """K-Concat's separate FIFO, aligned with the eight newest visual keys."""
        if self._risk_history_size:
            start = self.actor.state_dim + self.depth_dim + HISTORY * 3
            return state.detach()[:, start:start + self._risk_history_size].view(-1, RECENT, WINDOW_WIDTH)
        return None

    def _map_history(self, state):
        """Map-only side data. Its geometry is independent of the FMN exposure tags."""
        if getattr(self.spatial_actor, "map_history", False):
            start = self.actor.state_dim + self.depth_dim + HISTORY * 3
            return state.detach()[:, start:start + self._side_size].view(len(state), RECENT, -1)
        return None

    @property
    def _bias_size(self):
        if hasattr(getattr(self.spatial_actor, "landing_reader", None), "bias_mode"):
            from .trajectory_bias import CACHE
            return 4 * CACHE
        return 0

    def _bias_state(self, state):
        # After the field, before the foot bank. No change to the FMN or map offsets.
        width = self._bias_size
        if width:
            end = -self.foot_memory.state_size
            return state[:, end - width:end].unflatten(-1, (4, width // 4))
        return None

    def _candidate_state(self, state):
        width = getattr(self.candidates, "state_size", 0)
        if width:
            end = -self.foot_memory.state_size
            return state[:, end - width:end]
        return None

    def _risk_field_state(self, state):
        width = getattr(self.risk_field, "state_size", 0)
        if width:
            end = -(self.foot_memory.state_size + self._bias_size + getattr(self.candidates, "state_size", 0))
            return state[:, end - width:end]
        return None

    def _split_action_state(self, state):
        """Base FMN, optional plan lock or risk FIFO, field, candidate lock, then ToF memory.

        Collection writes the lock view in place. Packed replay reads the same
        offset even when a rollout starts halfway through a swing.
        """
        if self.foot_memory is not None:
            tail = (self.foot_memory.state_size + self._side_size + self._bias_size
                    + getattr(self.candidates, "state_size", 0)
                    + getattr(self.risk_field, "state_size", 0))
            state = state[:, :-tail]
        lock_width = getattr(self.plan_action, "state_size", 0)
        if lock_width:
            return state[:, :-lock_width], state[:, -lock_width:]
        return state, None

    def value(self, proprio, command, height, velocity):
        x = torch.cat((proprio * self.scale, self.encode_command(command), 5 * height, velocity), -1)
        return self.critic(x).squeeze(-1)

    def act(self, proprio, command, depth, fresh, state, *, replay_choice=None, fresh_ids=None,
            depth_age_s=None):
        """Process one 20 ms tick. Inputs are batched; depth is optical Z in metres.

        During replay pass each tick's original aux['choice']. Reset done rows to
        zero before the next episode. Detach state only at rollout boundaries.
        When the CPU already knows which rows got a frame, pass their indices
        in fresh_ids (equivalent to fresh.nonzero().flatten().tolist()). This
        avoids a device-to-host synchronization on each CUDA control tick.
        """
        return self._actor_tick(proprio, command, depth, fresh, state, replay_choice=replay_choice,
                                fresh_ids=fresh_ids, depth_age_s=depth_age_s)

    def risk_token_delta(self, previous):
        """Project issued forecasts, never labels or a prediction from this token.

        The projection learns from the action path. Its input is fixed for
        each rollout, so PPO cannot backpropagate into the probability head.
        """
        if self.spatial_actor.mask_input == "memory":
            previous = torch.zeros_like(previous)
        return self.risk_writer(previous.detach())

    def _risk_action(self, mean, head, memory, sensors, evidence, field, *, risk_read=None,
                     step=None, auxiliary=None, bias_cache=None, done=None):
        """One inference/replay contract for the forecast and its action path."""
        # K forecasts before acting. Reuse the normalized previous command
        # (part of real proprioception) in the old proposal input columns.
        context = sensors[..., 30:42] if self.spatial_actor is not None else mean
        if self.profile == "m":
            logits, correction = self.future_risk(memory, sensors, evidence, context, *risk_read)
            if auxiliary is not None:
                auxiliary["timing_logits"] = logits
            return mean + correction / self.joint_scale, (logits[..., :2], correction)
        result = self.future_risk(memory, sensors, evidence, context, field_features=field)
        if self.spatial_actor is None:
            return mean + result[1] / self.joint_scale, result
        action = self._forecast_motor(head, sensors, step, result[2], evidence, field, risk_read,
                                      auxiliary=auxiliary, bias_cache=bias_cache, done=done)
        return action, result

    def _forecast_motor(self, head, sensors, step, windows, evidence, field, risk_read, *,
                        auxiliary=None, mask=None, bias_cache=None, done=None, bias_mode=None):
        """Shared by online control, training replay and fixed-input sensitivity reads."""
        if self.spatial_actor.landing_bank:
            # Sole logits -> detached bank -> map Transformer -> spatial
            # projection. Do not concatenate the raw probability as a shortcut.
            if self.risk_field.path_footholds:
                from .path_risk import mask_read, mask_tokens
                mask = mask or self.spatial_actor.mask_input
                logits, tokens = self.risk_field.paths(
                    sensors, step, field, mask_read(risk_read, mask), self.home, self.foot_memory.frequency)
                if auxiliary is not None:
                    auxiliary["path_logits"] = logits
                if self.risk_field.trajectory_footholds and sensors.ndim == 2:
                    # Snapshot issued probabilities before the physics trial. Never
                    # fill validation scores from a post-update training replay.
                    self.risk_field._last_trajectory = tokens[..., -4:].detach()
                risk_read = mask_tokens(tokens, mask)
            reader = self.spatial_actor.landing_reader
            if hasattr(reader, "bias_mode"):
                field, next_bias = reader(head, sensors, risk_read, cache=bias_cache,
                                          done=done, bias_mode=bias_mode)
                if auxiliary is not None:
                    auxiliary["v4_cache"] = next_bias
            else:
                field = reader(head, sensors, risk_read)
            if self.spatial_actor.mask_input == "memory":
                field = torch.zeros_like(field)
        elif risk_read is not None:
            if self.spatial_actor.map_history:
                risk_read = risk_read.detach().float()
                if self.spatial_actor.mask_input == "wheel":
                    # Before projection, hide only the two assembly planes.
                    # Preserve generic risk, coverage and the stored read.
                    cells = map_history.H * map_history.W
                    risk_read = risk_read.clone()
                    risk_read[..., cells:3*cells] = 0.
                risk_read = self.spatial_actor.map_encoder(risk_read)
            # Late fusion only. Masking this input also masks all past writes
            # immediately, without invalidating visual memory or diagnostics.
            if self.spatial_actor.mask_input == "memory":
                risk_read = torch.zeros_like(risk_read)
            head = torch.cat((head, risk_read), -1)
        # Gradients through the probability values would let PPO reshape
        # their semantics. Keep the per-leg encoder trainable independently.
        inputs = self.spatial_actor.actor_input(head, windows, evidence, field)
        return self._motor(inputs, sensors, step)

    def _motor(self, inputs, sensors, step):
        motion = getattr(self.spatial_actor, "motion", None)
        if motion is not None:
            inputs = motion(sensors, step, inputs)
        return self.actor.module(inputs)

    def _actor_tick(self, proprio, command, depth, fresh, state, *, fresh_ids, depth_age_s,
                    replay_choice=None, rollout_odometer=None, selection=None):
        """JointStudent.sample_inplace owns mutable state and only needs mean and choice."""
        inplace = rollout_odometer is not None
        if inplace and (torch.is_grad_enabled() or state.requires_grad or replay_choice is not None):
            raise ValueError("In-place sampling requires detached rollout state and no replay")
        storage = state
        risk_history = self._risk_history(storage)
        maps = self._map_history(storage)
        state, lock = self._split_action_state(state)
        complete = state
        a = self.actor
        n = a.state_dim - a.odometer_side_state_dim
        if self.sync_reader is not None:
            if depth_age_s is None or depth_age_s.shape != fresh.shape:
                raise ValueError("Expected ToF exposure age per lane")
            state, history = state.split((n + a.odometer_side_state_dim + self.depth_dim, HISTORY * 3), -1)
        memory, odo, vision = state.split((n, a.odometer_side_state_dim, self.depth_dim), dim=-1)
        p = proprio * self.scale
        x = a.odo_encoder(torch.cat((p, a.mirror_observation(p)), dim=0))
        # Recurrent Linear and LayerNorm save their inputs for backward.
        # A tiny view would pin the whole 200-token state for every 50 Hz tick.
        if torch.is_grad_enabled():
            odo = odo.clone()
        if inplace:
            step, next_odo = rollout_odometer(x, odo)
        else:
            increments, next_odo = a._side_odometer_step(
                torch.cat(x.chunk(2), dim=-1), odo[None], a.reference_step_input(p)
            )
            step = increments[:, :3]
        tail = ()
        if self.sync_reader is not None:
            window = torch.cat((history.view(-1, HISTORY, 3), step.detach()[:, None]), 1)
            tail = (window[:, 1:].flatten(1),)
        ids = fresh.nonzero(as_tuple=True)[0] if fresh_ids is None else fresh_ids
        count = len(ids)
        full = count > 0 and count == len(p)
        if count:
            if not full:
                ids = torch.as_tensor(ids, dtype=torch.long).to(p.device, non_blocking=True)
            image = (depth if full else depth.index_select(0, ids)).flatten(1)
            latent = a.observation_encoders["actor_obs_camera_depth"](self.encode_depth(image))
            vision = latent if full else vision.index_copy(0, ids, latent)
        features = torch.cat((p, self.encode_command(command), vision), dim=-1)
        residual = a.residual_encoder(features)
        if count:
            token = a.memory_encoder(features if full else features.index_select(0, ids))
            if self.risk_writer is not None:
                # At this point the state still holds the t-1 forecast. The
                # current forecast depends on the FMN read below. No new ToF
                # delivery means no write, regardless of the control rate.
                previous = self.window_probabilities(storage).flatten(1)
                token = token + self.risk_token_delta(previous if full else previous.index_select(0, ids))
            # Only rollout owns the full input. Gather from contiguous rows
            # to avoid materializing a contiguous bank for a sparse arrival.
            if full:
                active = memory if inplace else memory.clone()
            else:
                active = storage.index_select(0, ids)[:, :n] if inplace else memory.index_select(0, ids)
            active[:, a.cache_state_dim + a.memory_dim] = a.frame_stride
            a._pose_step = step.detach() if full else step.detach().index_select(0, ids)
            entry_pose = None
            if self.sync_reader is not None:
                entry_pose = exposure_offset(window if full else window.index_select(0, ids),
                                             depth_age_s if full else depth_age_s.index_select(0, ids))
            if replay_choice is not None and not full:
                replay_choice = replay_choice.index_select(0, ids)
            _, new, selected = a._backbone_step(
                token, active[None], sequence_grad=True, return_choice=True,
                replay_choice=replay_choice, entry_pose=entry_pose, inplace_fresh=inplace,
            )
        if inplace:
            updated = complete
            updated[:, n:].copy_(torch.cat((next_odo[0], vision, *tail), -1))
        if full:
            # The backbone already advanced every pose and produced every row.
            if not inplace:
                updated = torch.cat((new[0], next_odo[0], vision, *tail), -1)
            choice = selected
        else:
            # Between camera arrivals only pose tags and the small state tail
            # change. Never rewrite the held Transformer bank in rollout.
            valid = memory[:, a.cache_state_dim - a.memory_length:a.cache_state_dim] > .5
            tags = pose_advance_torch(a._split_pose(memory), step.detach()) * valid[:, None]
            if inplace:
                a._split_pose(memory).copy_(tags)
            else:
                updated = torch.cat((memory[:, :-3*a.memory_length], tags.flatten(1), next_odo[0], vision, *tail), -1)
            choice = p.new_zeros((len(p), a.long_term_length), dtype=torch.bool)
            if count:
                updated[:, :n].index_copy_(0, ids, new[0])
                choice.index_copy_(0, ids, selected)
        readout = updated[:, a.cache_state_dim:a.cache_state_dim + a.memory_dim]
        if torch.is_grad_enabled():
            readout = readout.clone()
        risk_read = None
        if self.sync_reader is not None:
            if risk_history is not None and count:
                # Advance alongside a delivered visual key, before the forecast
                # for this tick has been computed. Leave held lanes untouched.
                prior = self.window_probabilities(storage).detach().flatten(1)
                shifted = torch.cat((risk_history[:, 1:], prior[:, None]), 1)
                if not full:
                    shifted = torch.where(fresh[:, None, None], shifted, risk_history)
                if inplace:
                    risk_history.copy_(shifted)
                else:
                    risk_history = shifted
            late_pool = maps is not None and not self.spatial_actor.landing_bank
            readout = self.sync_reader.online(a, updated, readout, features[..., :-self.depth_dim],
                                              depth_age_s, risk_history, return_weights=late_pool)
            if self.profile == "m":
                readout, sole, context, _ = readout
                risk_read = (sole, context)
            elif late_pool:
                readout, map_weights = readout
            elif risk_history is not None:
                readout, risk_read = readout
                if not inplace:
                    updated = torch.cat((updated, risk_history.flatten(1)), -1)
        # All online heads read the same normalized memory for this tick.
        if inplace:
            memory_features = a._memory_features(readout)
            # Auxiliary labels are trained in packed replay. The T1 policy
            # masks integrated odometry at the action head in both paths.
            head = a._combine_memory(memory_features, residual)
            if self.spatial_actor is None:
                head = torch.cat((head, head.new_zeros((len(head), a.odometer_width))), -1)
            aux = {"choice": choice}
        else:
            head = a._head_input(readout, residual)
            if self.spatial_actor is not None:
                # The K contract verifies [encoded sensors, normalized FMN].
                memory_features = head[..., -a.memory_dim:]
            else:
                if self.plan_action is not None or self.foot_memory is not None:
                    memory_features = a._memory_features(readout)
                head = a._with_estimate(head, increments)
            aux = dict(height=a.aux_terrain_prediction, velocity=a.aux_odometry_prediction,
                       stationary=a.aux_stationary_logit, step=step, choice=choice)
        # Pure robot inference strips the auxiliary spatial modules at load.
        # Training and evaluation retain them for diagnostics and supervision.
        mean = (self._motor(head, features[..., :49], step)
                if self.spatial_actor is None or self.foot_memory is None else None)
        if self.plan_action is not None:
            inputs = (memory_features, p, features[..., 44:49])
            if lock is not None:
                delta, locked = self.plan_action.online(*inputs, step.detach(), lock)
                if inplace:
                    lock.copy_(locked)
                    updated = storage
                else:
                    updated = torch.cat((updated, locked), -1)
            else:
                delta = self.plan_action(*inputs)
            mean = mean + delta / self.joint_scale
        if self.foot_memory is not None:
            # No planner/teacher inputs. Use the same detached, body-local
            # increments as FMN and gravity from the raw proprio stream.
            # Both heads consume the same calibrated V25 exposure. Reuse only
            # this tick's projected returns, never a cached or privileged map.
            bank, g_hist, projection = self.foot_memory.observe(
                storage, proprio[:, 3:6], window, depth, depth_age_s, ids,
                with_dense=self.risk_field is not None,
            )
            rf_state = self._risk_field_state(storage)
            previous = self._candidate_state(storage)
            centres = None
            if self.spatial_actor is not None or (previous is not None and not self.candidates.ablate):
                from .foot_memory import touchdown_centres
                frequency = self.foot_memory.frequency if self.spatial_actor is not None else self.candidates.frequency
                centres = touchdown_centres(proprio, step, frequency)
            evidence = self.foot_memory.read(self.foot_memory.points(bank), proprio, step, centres=centres)
            if self.spatial_actor is None:
                delta = self.foot_memory(evidence, features[..., :49])
                mean = mean + delta / self.joint_scale
            field_features = field_cost = None
            if self.risk_field is not None:
                rf_grid, rf_history = self.risk_field.update_grid(
                    rf_state, step.detach(), depth, g_hist, window, depth_age_s, ids, projection=projection
                )
                if self.risk_field.path_footholds:
                    map_prob, rf_prob = self.risk_field.predict_delivered(rf_state, rf_grid, memory_features, ids)
                else:
                    map_prob = self.risk_field(rf_grid, memory_features).detach().sigmoid()
                    rf_prob = map_prob[:, 0] if map_prob.ndim == 4 else map_prob
                if maps is not None:
                    if self.spatial_actor.landing_bank:
                        from . import landing_bank
                        maps = landing_bank.update(maps, step, map_prob, rf_grid[:, 3], ids, inplace=inplace)
                        if self.risk_field.path_footholds:
                            risk_read, address, patch = landing_bank.read_candidates(maps, centres, rf_grid[:, 3])
                            self.risk_field._last_patch_addresses = patch
                            self.risk_field._last_centres = centres.detach()
                            self.risk_field._last_addresses = address
                        else:
                            risk_read = landing_bank.read(maps, centres, rf_grid[:, 3])
                    else:
                        maps = map_history.update_history(maps, step, map_prob, rf_grid[:, 3], ids, inplace=inplace)
                        risk_read = map_history.read_history(
                            maps, map_weights, self.spatial_actor.map_centres, current_seen=rf_grid[:, 3])
                    self.risk_field._last_map_read = risk_read
                    aux["map_read"] = risk_read
                    if not inplace:
                        updated = torch.cat((updated, maps.flatten(1)), -1)
                rf_next = self.risk_field.pack_state(rf_prob, rf_grid, rf_history, out=rf_state if inplace else None)
                if not inplace:
                    updated = torch.cat((updated, rf_next), -1)
                aux["risk_field_prob"] = rf_prob
                if self.risk_field.control_mode == "future":
                    from .foot_memory import touchdown_centres
                    from .risk_field import relief_features, sample_leg_features
                    rf_centres = centres
                    if rf_centres is None:
                        freq = self.foot_memory.frequency or getattr(self.candidates, "frequency", None) or 2.56
                        rf_centres = touchdown_centres(proprio, step, freq)
                    if self.risk_field.sole:
                        # The separate whole-leg predictor gets measured ToF
                        # relief only. No raw safety score may bypass memory.
                        field_features = relief_features(rf_grid[:, 0], rf_centres, rf_grid[:, 3])
                    else:
                        field_features = sample_leg_features(rf_prob, rf_centres)
                    self.risk_field._last_features = field_features
                    aux["field_features"] = field_features
                    sweep = self.risk_field.sweep
                    if sweep is not None and centres is not None:
                        hubs = sweep.hubs(proprio[:, 6:18] + self.home, proprio[:, 3:6])
                        targets = centres[:, :, None] + self.candidates.xy
                        field_cost = sweep(rf_prob, rf_grid[:, 3] > .5, targets, hubs)
                        self.risk_field._last_cost = field_cost
                        aux["field_cost"] = field_cost
            if self.candidates is not None and not self.candidates.ablate:
                inputs = (memory_features, features[..., :49], evidence, step)
                if previous is not None:
                    _, _, _, correction, current = self.candidates.locked(
                        *inputs, previous, centres=centres, field_cost=field_cost, selection=selection)
                else:
                    _, _, _, correction = self.candidates(*inputs)
                mean = mean + correction / self.joint_scale
            if previous is not None:
                if self.candidates.ablate:
                    current = torch.zeros_like(previous)
                if inplace:
                    previous.copy_(current)
                else:
                    updated = torch.cat((updated, current), -1)
            if self.future_risk is not None:
                from .future_risk import probabilities
                bias_cache = self._bias_state(storage)
                mean, result = self._risk_action(
                    mean, head, memory_features, features[..., :49], evidence, field_features,
                    risk_read=risk_read, step=step, bias_cache=bias_cache,
                    auxiliary=aux if self.profile == "m" or bias_cache is not None else None)
                if bias_cache is not None:
                    next_bias = aux.pop("v4_cache")
                    if inplace:
                        bias_cache.copy_(next_bias)
                    else:
                        updated = torch.cat((updated, next_bias.flatten(1)), -1)
                if len(result) == 3:
                    aux["risk_windows"] = result[2]
                    aux["future_prob"] = result[2][..., 2, :, :]  # 120 ms reference
                    telemetry = result[2].detach().flatten(-3)
                else:
                    aux["future_prob"] = probabilities(result[0])
                    telemetry = aux["future_prob"].detach().flatten(-2)
                    if self.profile == "m":
                        from .legacy_m import near_probabilities
                        aux["near_prob"] = near_probabilities(aux.pop("timing_logits"))
                        telemetry = torch.cat((telemetry, aux["near_prob"].detach().flatten(-2)), -1)
                evidence = torch.cat((telemetry, evidence), -1)
            if inplace:
                storage[:, -self.foot_memory.state_size:].copy_(torch.cat((evidence, bank), -1))
                updated = storage
            else:
                updated = torch.cat((updated, evidence, bank), -1)
        return mean, updated, aux
