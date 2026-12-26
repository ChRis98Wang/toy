"""Keep only delivered ToF frames until a student rollout is replayed."""
import numpy as np
import torch


def accept_exposures(previous, ticks, due, delay, frozen, reset, *, history_ticks=0):
    """Update per-lane exposure stamps. The new stance fills the pre-start FIFO."""
    previous[reset] = -history_ticks - 1
    stamp = np.maximum(ticks[due] - delay, -history_ticks)
    accepted = ~frozen & (stamp > previous[due])
    previous[due] = np.where(accepted, stamp, previous[due])
    return due[~accepted]


class DepthFrames:
    """Collect asynchronous arrivals without keeping references to held images.

    The camera already knows the same unique lane IDs on host and device.
    Compute destinations on the host while collecting, then upload them once.
    A reset can trigger an extra exposure so no fixed frame count is assumed.
    """

    def __init__(self):
        self._counts = None
        self._pixels = []
        self._slots = []

    @torch.no_grad()
    def append(self, image, fresh_device_ids, fresh_ids):
        # Snapshot arrivals before the camera overwrites its delivery buffer.
        part = image.index_select(0, fresh_device_ids) if len(fresh_device_ids) else image[:0]
        self.append_selected(part, len(image), fresh_ids)

    @torch.no_grad()
    def append_selected(self, part, count, fresh_ids):
        """Take ownership of a preselected copy (e.g. the pre-reset risk grid)."""
        shape = (count, *part.shape[1:])
        if self._counts is None:
            self._counts = np.zeros(count, dtype=np.int64)
            self._shape = shape
            self._empty = part.new_empty(0)
        if shape != self._shape or len(part) != len(fresh_ids):
            raise ValueError("Inconsistent ToF batch or arrival count")
        if not len(fresh_ids):
            return
        lanes = np.asarray(fresh_ids, dtype=np.int64)
        self._slots.append(self._counts[lanes] * count + lanes)
        self._counts[lanes] += 1
        self._pixels.append(part)

    @torch.no_grad()
    def pack(self):
        """Consume the rollout and return [max arrivals, lanes, H, W].

        packed_replay masks padded frames using the original per-tick fresh
        flags, including when a lane only uses its pre-rollout visual state.
        """
        if self._counts is None:
            raise ValueError("Append a tick before packing ToF frames")
        frames = max(1, int(self._counts.max()))
        self._counts = None
        if not self._pixels:
            return self._empty.new_zeros((frames, *self._shape))
        # Copy each arrival directly to its final slot. Concatenating all
        # arrivals first can require a second, variable-sized ~800 MiB buffer.
        slots = torch.from_numpy(np.concatenate(self._slots)).to(self._empty.device, non_blocking=True)
        self._slots.clear()
        result = self._empty.new_zeros((frames, *self._shape))
        flat = result.flatten(0, 1)
        offset = 0
        for part in self._pixels:
            flat.index_copy_(0, slots.narrow(0, offset, len(part)), part)
            offset += len(part)
        self._pixels.clear()
        return result
