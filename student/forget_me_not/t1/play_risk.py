"""Read-only student telemetry. Measured toy contacts are for scoring after step() only."""

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")


def _lane(x):
    return x[0].detach().cpu().numpy().copy()


def capture(model, state, frame):
    """Copy the issued network outputs without a second forward or any simulator labels."""
    field = getattr(model, "risk_field", None)
    if field is not None:
        prob, observed = model.risk_field_map(state)
        p, seen = _lane(prob.float()), _lane(observed)
        frame.update(risk_field_prob=p, risk_field_obs=seen.astype(np.float32))
        if field.sole:
            valid = seen & np.isfinite(p) & (p >= 0.) & (p <= 1.)
            frame.update(foothold_safety=np.where(valid, 1. - p, np.nan), foothold_observed=valid)
        if field.path_footholds:
            # V2 retains the fine raster in its delivery frame between ToF writes.
            frame["risk_field_pose"] = _lane(model._map_history(state)[:, -1, -4:].float())
    future = getattr(model, "future_risk", None)
    if future is not None:
        frame["future_prob"] = _lane(model.risk_probabilities(state))
        if future.windows is not None:
            frame["future_windows"] = _lane(model.window_probabilities(state))


def display_field(frame):
    """Return a high-is-green scalar and visibility. Only sole heads have a probability scale."""
    if "foothold_safety" in frame:
        return frame["foothold_safety"], frame["foothold_observed"]
    return 1. - frame["risk_field_prob"], frame["risk_field_obs"] > .5


def project(frame, qpos):
    """Observed grid centres in viewer world XY. Undo the current-in-source transform once."""
    from .foot_memory import TTL
    from .risk_field import X_MIN, Y_MIN, X_SPAN, Y_SPAN

    green, seen = display_field(frame)
    dx, dy, turn, age = frame.get("risk_field_pose", (0., 0., 0., 0.))
    valid = seen & np.isfinite(green) & (green >= 0.) & (green <= 1.)
    if not np.isfinite([dx, dy, turn, age]).all() or not 0. <= age < TTL:
        valid[:] = False
        dx = dy = turn = 0.
    i, j = np.nonzero(valid)
    res = X_SPAN / green.shape[0]
    loc = np.column_stack((X_MIN + (i + .5) * res - dx,
                           Y_MIN + (j + .5) * Y_SPAN / green.shape[1] - dy))
    w, x, y, z = qpos[3:7]
    heading = np.arctan2(2. * (w*z + x*y), 1. - 2. * (y*y + z*z)) - turn
    c, s = np.cos(heading), np.sin(heading)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return loc @ rotation[:2, :2].T + qpos[:2], green[i, j], rotation, res


def draw(scene, frame, qpos, palette):
    """Paint only evidence-backed NN cells. Do not change the physics scene or the camera."""
    import mujoco

    if "risk_field_prob" not in frame:
        return "No network map in this student"
    xy, green, rotation, res = project(frame, qpos)
    room = max(0, scene.maxgeom - scene.ngeom)
    if len(green) > room:
        # Capacity is viewer-dependent. Keep the riskiest tiles and report clipping.
        use = np.argsort(green, kind="stable")[:room]
    else:
        use = np.arange(len(green))
    color = palette(green[None], np.ones((1, len(green)), bool))[0, ::-1]
    rgba = np.full((len(green), 4), .58, np.float32)
    rgba[:, :3] = color / 255.
    half = np.array([.48 * res, .48 * res, .0005])
    pos = np.column_stack((xy, np.full(len(green), .0016)))
    axes = rotation.ravel()
    for index in use:
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, half, pos[index], axes, rgba[index])
        geom.emission, geom.specular = .45, 0.
        scene.ngeom += 1
    name = ("NN touchdown   red: low safety   green: high safety" if "foothold_safety" in frame
            else "NN toy proximity   red: near   green: far   (score only)")
    return f"{name}   {len(use)}/{len(green)} cells"


class LandingCheck:
    """Single-episode viewer for the same fresh-map/first-touch pairs used by eval."""

    def __init__(self, lanes):
        from .sole_field import SoleEvaluator

        self.reader = SoleEvaluator(lanes)
        self.source_tick = -1
        self.last = None
        # [count, observed toy taps, sum predicted safe] per predicted safety band.
        self.edges = (.0, .5, .75, .9, 1.)
        self.bins = np.zeros((len(self.edges) - 1, 3))

    def record(self, row, info, tick, dump=None):
        """Called after physics. Keep the exact scored map for comparison with the live map."""
        cell, valid, risk, hit = self.reader.record(
            row, info, ~info["numeric_reset"], row["done"], inspect=True)
        if bool(row["fresh"][0]):
            self.source_tick = tick
        keep = _lane(valid)
        if keep.any() or dump is not None:
            safety = np.where(keep, 1. - _lane(risk), np.nan)
            index = np.where(keep, _lane(cell), -1)
            actual = _lane(hit) & keep
            if dump is not None:
                dump.update(landing_scored=keep, landing_cell=index,
                            landing_map_tick=np.where(keep, self.source_tick, -1),
                            landing_safety=safety, landing_hit=actual,
                            sole_xy=_lane(info["sole_xy"]), sole_toy_peak_n=_lane(info["sole_toy_peak_n"]),
                            sole_surface_peak_n=_lane(info["sole_surface_peak_n"]))
        if not keep.any():
            return False
        for k in np.flatnonzero(keep):
            band = np.searchsorted(np.asarray(self.edges[1:-1], safety.dtype), safety[k], side="right")
            self.bins[band] += [1., float(actual[k]), safety[k]]
        # Display one example when multiple feet land together. Score all of them.
        k = int(np.argmax(np.where(keep, safety + 2. * actual, -1.)))
        seen = _lane(self.reader.seen)
        prob = np.where(seen, 1. - _lane(self.reader.prob), np.nan)
        self.last = dict(leg=LEGS[k], safety=safety[k], hit=actual[k], tick=tick,
                         source_tick=self.source_tick, field=prob, seen=seen,
                         cell=np.unravel_index(index[k], seen.shape))
        return bool((actual & (safety >= .9)).any())

    def report(self):
        stats = self.reader.report()
        bands = []
        for i, (count, hits, total) in enumerate(self.bins):
            band = dict(lower=self.edges[i], upper=self.edges[i+1], count=int(count), toy_hits=int(hits))
            if count:
                band.update(predicted_safe=total / count, observed_safe=1. - hits / count)
            bands.append(band)
        stats["safety_bins"] = bands
        return stats
