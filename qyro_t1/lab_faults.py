"""Per-lane MJWarp 4.1 overflow handling for five-sample Toy control steps."""

from contextlib import contextmanager
from threading import RLock

import mujoco_warp as mjw
from mujoco_warp._src import collision_convex, collision_flex
import warp as wp


EPA_EDGES = 64
SUBSTEPS = 5
_workspace_lock = RLock()


@contextmanager
def epa_workspace():
    """Scope MJWarp's host scratch allocation override to eager solve or capture."""
    # The 4.1 allocators import independent copies of this constant. Kernels read
    # the allocated array width, so a captured graph keeps it after restoration.
    with _workspace_lock:
        previous = {}
        try:
            for module in (collision_convex, collision_flex):
                width = module.MJ_MAX_EPAHORIZON
                if width < EPA_EDGES:
                    previous[module] = width
                    module.MJ_MAX_EPAHORIZON = EPA_EDGES
            yield
        finally:
            for module, width in previous.items():
                module.MJ_MAX_EPAHORIZON = width


Flag = mjw.OverflowType
LIMITS = int(Flag.ITERATIONS | Flag.LS_ITERATIONS)
LOCAL = int(Flag.BADQACC | Flag.EPA_HORIZON)
# Plain integer complement also catches future, unknown overflow codes.
FATAL = ~(LOCAL | LIMITS)
_STAT_KEYS = (
    "lab_iterations_hits", "lab_ls_iterations_hits", "lab_epa_hits",
    "lab_badqacc_hits", "lab_nonfinite_hits",
)


@wp.kernel
def _record(
    overflow: wp.array[int],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    qacc: wp.array2d[float],
    slots: wp.array[int],
    history: wp.array2d[int],
    nonfinite: wp.array2d[bool],
    fatal: wp.array[bool],
    local: wp.array[bool],
    counts: wp.array[int],
):
    # The cursor stays on device. A one-tick CUDA graph must write all five
    # distinct history rows when replayed, including the first tick after capture.
    i = wp.tid()
    slot = slots[i]
    bits = overflow[i]
    history[slot, i] = bits
    bad = bool(False)
    for j in range(qpos.shape[1]):
        if not wp.isfinite(qpos[i, j]):
            bad = True
    for j in range(qvel.shape[1]):
        if not wp.isfinite(qvel[i, j]) or not wp.isfinite(qacc[i, j]):
            bad = True
    nonfinite[slot, i] = bad
    fatal[i] = (slot != 0 and fatal[i]) or (bits & FATAL) != 0
    local[i] = (slot != 0 and local[i]) or (bits & LOCAL) != 0 or bad
    slots[i] = (slot + 1) % SUBSTEPS
    if bits & Flag.ITERATIONS:
        wp.atomic_add(counts, 0, 1)
    if bits & Flag.LS_ITERATIONS:
        wp.atomic_add(counts, 1, 1)
    if bits & Flag.EPA_HORIZON:
        wp.atomic_add(counts, 2, 1)
    if bits & Flag.BADQACC:
        wp.atomic_add(counts, 3, 1)
    if bad:
        wp.atomic_add(counts, 4, 1)


class SolverFaults:
    """Device-owned history and sticky masks, with host reads only for reports."""

    def __init__(self, data):
        overflow = data.overflow
        n, device = overflow.size, overflow.device
        slots = wp.zeros(n, dtype=int, device=device)
        history = wp.zeros((SUBSTEPS, n), dtype=int, device=device)
        nonfinite = wp.zeros((SUBSTEPS, n), dtype=bool, device=device)
        fatal = wp.zeros(n, dtype=bool, device=device)
        local = wp.zeros(n, dtype=bool, device=device)
        counts = wp.zeros(len(_STAT_KEYS), dtype=int, device=device)
        self._buffers = [
            overflow, data.qpos, data.qvel, data.qacc,
            slots, history, nonfinite, fatal, local, counts,
        ]
        self.nonfinite = wp.to_torch(nonfinite)
        self.history = wp.to_torch(history)
        self.fatal = wp.to_torch(fatal)
        self.local = wp.to_torch(local)
        self.counts = wp.to_torch(counts)

    def record(self):
        overflow = self._buffers[0]
        wp.launch(_record, dim=overflow.size, inputs=self._buffers, device=overflow.device)

    def stats(self):
        """Read and reset substep × world counts once per rollout."""
        values = self.counts.tolist()
        self.counts.zero_()
        return dict(zip(_STAT_KEYS, values))

    def describe(self, ids):
        """Read only affected lanes, excluding harmless solver limit flags."""
        details = []
        columns = self.history[:, ids].T.tolist()
        invalid = self.nonfinite[:, ids].T.tolist()
        for env, column, bad in zip(ids.tolist(), columns, invalid):
            flags = 0
            first = None
            for tick, bits in enumerate(column):
                if bits & ~LIMITS or bad[tick]:
                    flags |= bits & ~LIMITS
                    if first is None:
                        first = tick
            name = (Flag(flags).name or str(flags)) if flags else ""
            if any(bad):
                name = f"{name}|NONFINITE" if name else "NONFINITE"
            details.append(dict(env=env, bits=flags, flags=name, first_substep=first))
        return details
