"""Capture the Lab solver's contact decoding on the same Warp stream as mjw.step."""

import mujoco_warp as mjw
import warp as wp


@wp.kernel
def _reduce(
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    wrench: wp.array(dtype=wp.spatial_vector),
    groups: wp.array(dtype=wp.int64),
    toy_ids: wp.array(dtype=wp.int64),
    limit: float,
    n: int,
    num_toys: int,
    housing_ids: wp.vec2i,
    output: wp.array(dtype=float),
    housing_peaks: wp.array2d(dtype=float),
):
    i = wp.tid()
    # Capacity can be much larger than the active prefix. Padded records may
    # contain stale or invalid geometry ids, so do not even read them.
    if i >= count[0]:
        return
    lane = worlds[i]
    pair = pairs[i]
    if lane < 0 or lane >= n or wp.min(pair[0], pair[1]) < 0 or wp.max(pair[0], pair[1]) >= groups.shape[0]:
        return
    a = int(groups[pair[0]])
    b = int(groups[pair[1]])
    body = wp.max(a, b)
    surface = wp.min(a, b)
    if body < 0 or body >= 13 or surface >= 0:
        return

    # Contact frame points from geom 0 to geom 1. Accumulate the force on
    # the robot, with exactly the same sign as Simulator.forces.
    f = wp.spatial_top(wrench[i])
    if a >= 0:
        f = -f
    row = 13 * lane + body
    for axis in range(3):
        wp.atomic_add(output, row * 4 + axis, f[axis])
    if surface != -2:
        return
    sq = wp.dot(f, f)
    # Channel 4 uses the original fixed 0.5 N label. The episode guard and
    # wheel hit labels separately use the configured limit.
    if sq > 0.25:
        wp.atomic_add(output, row * 4 + 3, 1.0)
    strength = wp.sqrt(sq)
    wp.atomic_max(output, 52 * n + row, strength)
    if housing_peaks:
        # Both cylinders share their shank's body ID. Match only the
        # inboard housing by geometry, before any per-toy thresholding.
        geom = pair[0] if a >= 0 else pair[1]
        if geom == housing_ids[0]:
            wp.atomic_max(housing_peaks, lane, 0, strength)
        elif geom == housing_ids[1]:
            wp.atomic_max(housing_peaks, lane, 1, strength)
    if strength > limit:
        toy = int(toy_ids[pair[0]])
        if b == -2:
            toy = int(toy_ids[pair[1]])
        if toy >= 0 and toy < num_toys:
            wp.atomic_max(output, 65 * n + lane * num_toys + toy, strength)


@wp.kernel
def _sole(
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    frame: wp.array(dtype=wp.mat33),
    wrench: wp.array(dtype=wp.spatial_vector),
    groups: wp.array(dtype=wp.int64),
    peaks: wp.array3d(dtype=float),
):
    """Bottom peaks: toy, either surface. Optional third channel sums floor Fz."""
    i = wp.tid()
    if i >= count[0]:
        return
    lane = worlds[i]
    pair = pairs[i]
    if lane < 0 or lane >= peaks.shape[0] or wp.min(pair[0], pair[1]) < 0 or wp.max(pair[0], pair[1]) >= groups.shape[0]:
        return
    a = int(groups[pair[0]])
    b = int(groups[pair[1]])
    leg = wp.max(a, b)
    surface = wp.min(a, b)
    # Only FOOT geometries. RL_knee_1 and RR_knee_1 (housings) are groups 6/7.
    if leg < 0 or leg > 3 or (surface != -1 and surface != -2):
        return
    # Same +/- convention and inclusive 45-degree bottom cone as WheelLabels.
    # Side friction alone cannot qualify, even beside a strong ground contact.
    sign = float(1.0)
    if a >= 0:
        sign = -1.0
    normal = frame[i][0] * sign
    if normal[2] <= 0.0 or normal[2] * normal[2] < normal[0] * normal[0] + normal[1] * normal[1]:
        return
    f = wp.spatial_top(wrench[i]) * sign
    sq = wp.dot(f, f)
    if not (f[2] > 0.0 and wp.dot(f, normal) > 0.0):
        return
    # Optional gait supervision on the live scene only. Separate at the solver
    # contact, before summing ground and toy under the same foot. Divide by the
    # number of physics ticks in JointControl, including ticks without load.
    if surface == -1 and peaks.shape[1] == 3:
        wp.atomic_add(peaks, lane, 2, leg, f[2])
    if sq > 0.25:
        strength = wp.sqrt(sq)
        if surface == -2:
            wp.atomic_max(peaks, lane, 0, leg, strength)
        wp.atomic_max(peaks, lane, 1, leg, strength)


class FastContacts:
    """Stable graph buffers for one Lab scene. Consume once per physics tick."""

    def __init__(self, legs):
        if legs.episodes is None or legs.cfg.limit_n is None:
            raise ValueError("FastContacts requires a continuing Toy course with a force limit")
        self.model, self.data = legs.sim.wp_model, legs.sim.wp_data
        self.ids, self.raw, self.wheels = legs.wp_ids, legs.raw, legs.wheel_labels
        self.limit = float(legs.cfg.limit_n)
        self.n, self.num_toys = n, toys = legs.n, legs.episodes.num_toys
        self.groups, self.toy_ids = wp.from_torch(legs.groups), wp.from_torch(legs.toy_indices)
        # A single captured memset clears all per-tick buffers. WheelLabels
        # keeps its own five-tick force and torque accumulators.
        self.buffer = wp.empty(n * (65 + toys), dtype=float, device=self.raw.device)
        storage = wp.to_torch(self.buffer)
        self.forces = storage[:52*n].view(n, 13, 4)
        self.body_peaks = storage[52*n:65*n].view(n, 13)
        self.toy_peaks = storage[65*n:].view(n, toys)
        self.housing_ids, self.housing_peaks = wp.vec2i(-1, -1), None
        self.sole_peaks = None

    def enable_sole_peaks(self, *, ground_load=False):
        """Allocate once before graph capture. The owner clears once per 20 ms."""
        channels = 3 if ground_load else 2
        if self.sole_peaks is None:
            self.sole_peaks = wp.zeros((self.n, channels, 4), dtype=float, device=self.raw.device)
        if self.sole_peaks.shape[1] != channels:
            raise ValueError("Cannot change the sole channels after allocation")
        return wp.to_torch(self.sole_peaks)

    def enable_wheel_assembly(self, model):
        """Before graph capture, opt into housing maxima cleared once per control step."""
        if self.housing_peaks is None:
            self.housing_ids = wp.vec2i(model.geom("RL_knee_1").id, model.geom("RR_knee_1").id)
            self.housing_peaks = wp.zeros((self.n, 2), dtype=float, device=self.raw.device)
        return wp.to_torch(self.housing_peaks)

    def sample(self):
        """Capture alongside the solver. No Torch dispatch or host count reads."""
        self.buffer.zero_()
        mjw.contact_force(self.model, self.data, self.ids, True, self.raw)
        self.wheels.sample(self.data, self.raw, self.limit)
        c = self.data.contact
        wp.launch(
            _reduce, dim=self.raw.size, device=self.raw.device,
            inputs=[self.data.nacon, c.worldid, c.geom, self.raw, self.groups,
                    self.toy_ids, self.limit, self.n, self.num_toys, self.housing_ids],
            outputs=[self.buffer, self.housing_peaks],
        )
        if self.sole_peaks is not None:
            wp.launch(_sole, dim=self.raw.size, device=self.raw.device,
                      inputs=[self.data.nacon, c.worldid, c.geom, c.frame, self.raw, self.groups],
                      outputs=[self.sole_peaks])

    def consume(self, substep, guard, episodes):
        """Run the same guard and debounce logic as the reference collector."""
        if guard.limit_n != self.limit or episodes.num_toys != self.num_toys:
            raise ValueError("Contact configuration changed. Rebuild the scene and its graph.")
        episodes.observe_peaks(self.toy_peaks)
        guard.observe_peaks(substep, self.body_peaks, record_feet=True)
        # The next replay clears storage. Never expose a view to the caller.
        return self.forces.clone()
