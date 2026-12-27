"""TensorBoard scalar bridge. Also used as source in the read-only SSH collector."""

import heapq
import math
import os
import re
import struct
import threading
import time
from pathlib import Path

if __package__:
    from .probe import _DISTILL_GROUPS, _DISTILL_SCORES, _DISTILL_STATES

_TB_NAMES = {
    "train/mean_reward": "reward",
    "train/reward": "reward",
    "train/mean_episode_length": "mean_episode_length",
    "loss/value_function": "critic_loss",
    "loss/surrogate": "policy_loss",
    "loss/learning_rate": "actor_lr",
    "loss/entropy": "entropy",
    "perf/total_fps": "steps_per_s",
    "perf/iteration_time": "elapsed_s",
}
_TB_STATES = {
    **_DISTILL_STATES,
    "training_phase": ("model_warmup", "fixed_scan", "learned_scan"),
    "actor_graph": ("off", "idle", "warming", "replay", "split_eager", "capture_failed"),
    "risk_feedback": ("on", "shadow"),
    "toy_risk": ("off", "shadow", "expected"),
    "strict_demotion_reason": ("low_goal",),
    "contact_course": ("classic", "progressive"),
    "strict_decision": ("collect", "hold", "promote", "demote", "warmup"),
    "block_decision": ("collect", "hold", "promote", "demote", "warmup"),
    "block_gate_result": ("pass", "goal_rate", "mean_events", "gentle_rate", "mean_peak", "no_episodes"),
    # Existing mirrors use these integer indices. Append new clock types only.
    "gait": ("trot", "cat-smooth", "cat", "trot-precision"),
    "lab_task": ("cat-waypoint-risk", "cat-waypoint-c-dr", "trot-waypoint-c-dr"),
    "toy_shapes": ("classic", "rich"),
}
# FMN's native SummaryWriter uses train/* tags and a separate gait enum.
# A Toy mirror of the same student uses Toy/* and the original enum above.
_FMN_GAITS = ("cat-smooth", "trot-precision")


def _distill_scalars(row):
    """Normalize FMN scalar groups after all tags of this step have arrived."""
    scores = {}
    for tag, number in row.items():
        group, _, field = tag.partition("/")
        if group in _DISTILL_GROUPS and field in _DISTILL_SCORES:
            scores.setdefault(group, {})[field] = int(number) if int(number) == number else number
    row.update(scores)
    # Native K reuses the H code in earlier mirrors. Require a recognized
    # input mode in this step, including when only metadata has been flushed.
    if row.get("ToyState/mixed_variant") == 6 and row.get("k_inputs") in _DISTILL_STATES["k_inputs"]:
        row["mixed_variant"] = "K"
    # Do not turn other tasks' generic train/loss etc. into FMN training data.
    student = (row.get("task") == "toys-distill" or scores or "train/student_updates" in row
               or "train/joint_mae_rad" in row or row.get("mixed_variant") == "K")
    # Decode only after the full step. In reverse scans a gait tag can arrive
    # before task, scores or the scalar namespace identifying the writer.
    if "ToyState/gait" in row:
        names = _FMN_GAITS if student and any(k.startswith("train/") for k in row) else _TB_STATES["gait"]
        code = row["ToyState/gait"]
        if 0 <= code < len(names) and code == int(code):
            row["gait"] = names[int(code)]
    if student:
        for tag, number in list(row.items()):
            group, _, field = tag.partition("/")
            if (group == "train" and field != "iteration" and field not in _DISTILL_GROUPS
                    and (re.fullmatch(r"[a-z][a-z0-9_]{0,95}", field)
                         or re.fullmatch(r"future_(contact|hard)_(pred|rate)_(FL|FR|RL|RR)", field))):
                row.setdefault(field, int(number) if int(number) == number else number)


def _tb_records(path, *, prefix=None):
    """Yield complete TFRecords newest first, including during an append.

    A new SSH process has no retained event loader. Scan non-overlapping 64 KiB
    blocks backwards with 12 bytes of header lookahead. Scalar records fit a
    3-byte length (the other 5 bytes are zero). Require BOTH CRC32C checks.
    Bound each file scan to 16 MiB and skip plugin payloads over 1 MiB.
    """
    from google.protobuf.message import DecodeError
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c

    with path.open("rb") as stream:
        end = stream.seek(0, os.SEEK_END)
        if prefix is not None:
            end = min(end, prefix)
        boundary = end
        stop = max(0, end - (16 << 20))
        while end > stop:
            start = max(stop, end - 65536)
            stream.seek(start)
            block = stream.read(end - start + 12)
            for hit in reversed(list(re.finditer(rb"[\x01-\xff]\x00{5}", block))):
                # The last nonzero byte in the little-endian length.
                for pos in range(hit.start(), hit.start() - 3, -1):
                    if pos < 0 or start + pos >= end or pos + 12 > len(block):
                        continue
                    size, crc = struct.unpack_from("<QI", block, pos)
                    if not 0 < size <= 1 << 20 or start + pos + size + 16 > boundary:
                        continue
                    if masked_crc32c(block[pos : pos + 8]) != crc:
                        continue
                    if pos + size + 16 <= len(block):
                        data = block[pos + 12 : pos + size + 16]
                    else:
                        stream.seek(start + pos + 12)
                        data = stream.read(size + 4)
                    if len(data) != size + 4 or masked_crc32c(data[:-4]) != int.from_bytes(
                        data[-4:], "little"
                    ):
                        continue
                    boundary = start + pos
                    try:
                        yield Event.FromString(data[:-4])
                    except DecodeError:
                        pass
                    break
            end = start


def _tb_scalar(value):
    if value.HasField("simple_value"):
        number = value.simple_value
    elif value.HasField("tensor"):
        # Never materialize an image, histogram or arbitrary tensor shape.
        tensor = value.tensor
        if tensor.tensor_shape.unknown_rank or any(d.size != 1 for d in tensor.tensor_shape.dim):
            return None
        from tensorboard.util.tensor_util import make_ndarray

        try:
            number = make_ndarray(tensor).item()
        except (KeyError, TypeError, ValueError, IndexError):
            return None
    else:
        return None
    return number if isinstance(number, (int, float)) and math.isfinite(number) else None


def read_events(path, tail, since=None):
    """Read the most recent steps across event files. 'since' is inclusive.

    Assume monotonically increasing scalar steps within each individual file.
    Re-read the boundary step so tags flushed separately can be merged.
    """
    if tail < 1:
        return []
    steps, rows = [], {}
    files = [p for p in Path(path).glob("events.out.tfevents.*") if not p.is_symlink() and p.is_file()]
    files.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    before = None
    for i, file in enumerate(files):
        for event in _tb_records(file):
            step = event.step
            if not event.HasField("summary") or (before is not None and step >= before):
                continue
            if (since is not None and step < since) or (len(steps) >= tail and step < steps[0]):
                break
            for value in event.summary.value:
                tag = value.tag
                if not tag or tag in ("iteration", "_wall_time") or len(tag) > 256:
                    continue
                number = _tb_scalar(value)
                if number is None:
                    continue
                if step not in rows:
                    heapq.heappush(steps, step)
                    if len(steps) > tail:
                        del rows[heapq.heappop(steps)]
                    rows[step] = {"iteration": step, "_wall_time": 0.0}
                row = rows[step]
                if math.isfinite(event.wall_time):
                    row["_wall_time"] = max(row["_wall_time"], event.wall_time)
                row.setdefault(tag, number)
                group, _, suffix = tag.partition("/")
                alias = _TB_NAMES.get(tag.lower())
                if group.lower() == "toy" and suffix.count("/") <= 1:
                    alias = suffix.rsplit("/", 1)[-1]
                if alias and not alias.startswith("_") and alias != "iteration":
                    row.setdefault(alias, number)
                if group == "ToyState" and suffix in _TB_STATES and suffix != "gait":
                    names = _TB_STATES[suffix]
                    if 0 <= number < len(names) and number == int(number):
                        row.setdefault(suffix, names[int(number)])
        if i + 1 < len(files):
            # FMN's SummaryWriter(purge_step=...) emits SessionLog.START in
            # the new file header. A short reverse scan may never reach it.
            # Ignore superseded steps/tags only in earlier files.
            for event in _tb_records(file, prefix=4096):
                if event.HasField("session_log") and event.session_log.status == event.session_log.START:
                    before = event.step if before is None else min(before, event.step)
            if before is not None and (
                (since is not None and since >= before) or (len(steps) >= tail and steps[0] >= before)
            ):
                break
    for row in rows.values():
        _distill_scalars(row)
    return [rows[s] for s in sorted(steps)]


def _tb_group(field):
    if field.startswith(("block_", "strict_", "episode_", "toy_")) or field in (
        "toys", "teacher_toys", "course_max_toys"
    ):
        return "Course"
    if field.endswith(("_ms", "_mib", "_per_s")) or field.startswith(("graph_", "elapsed_", "torch_")):
        return "Perf"
    if field.startswith(("wheel_", "wm_wheel")):
        return "Wheel"
    if field.startswith(("wm_", "fpm_", "risk_", "contact_")):
        return "Model"
    if field.endswith("per_foot") or field.startswith(
        ("gait_", "stance_", "swing_", "field_", "front_", "rear_")
    ):
        return "Gait"
    return "Train"


def _tb_components(key, value):
    if not isinstance(value, (list, tuple)):
        yield key, value
    elif key.endswith("per_foot") and len(value) == 4:
        for leg, scalar in zip(("FL", "FR", "RL", "RR"), value):
            yield f"{key}/{leg}", scalar
    elif key.startswith("wheel_") and len(value) == 2:
        for leg, item in zip(("RL", "RR"), value):
            if isinstance(item, (list, tuple)) and len(item) == 4:
                for side, scalar in zip(("bottom", "top", "front", "rear"), item):
                    yield f"{key}/{leg}/{side}", scalar
            else:
                yield f"{key}/{leg}", item


def _tb_values(row):
    for key, value in row.items():
        if key == "iteration" or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,120}", key):
            continue
        if key in _TB_STATES and value in _TB_STATES[key]:
            yield "ToyState/" + key, _TB_STATES[key].index(value)
            continue
        if key in _DISTILL_GROUPS and isinstance(value, dict):
            for field, scalar in value.items():
                if field in _DISTILL_SCORES and type(scalar) in (int, float) and abs(scalar) <= 3.4028234e38:
                    yield key + "/" + field, float(scalar)
            continue
        for field, scalar in _tb_components(key, value):
            if isinstance(scalar, (int, float)) and abs(scalar) <= 3.4028234e38:
                yield f"Toy/{_tb_group(key)}/{field}", float(scalar)


class Mirror:
    """Append one event per complete JSONL step. Use a different key for a fresh run."""

    def __init__(self, root):
        self.root = Path(root)
        self._writers = {}
        self._last = {}
        self._lock = threading.Lock()

    def append(self, key, rows):
        if not key or key in (".", "..") or Path(key).name != key or "\\" in key:
            raise ValueError("TensorBoard run key must be a single directory name")
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.record_writer import RecordWriter

        with self._lock:
            directory = self.root / key
            if directory.is_symlink():
                raise ValueError("Refusing to write through a symlink")
            if key not in self._last:
                recent = read_events(directory, 1)
                self._last[key] = recent[-1]["iteration"] if recent else -1
            valid = [r for r in rows if type(r.get("iteration")) is int and 0 <= r["iteration"] < 2**63]
            for row in sorted(valid, key=lambda r: r["iteration"]):
                step = row["iteration"]
                if step <= self._last[key]:
                    continue
                values = [Summary.Value(tag=tag, simple_value=v) for tag, v in _tb_values(row)]
                if not values:
                    continue
                if key not in self._writers:
                    directory.mkdir(parents=True, exist_ok=True)
                    file = directory / f"events.out.tfevents.{time.time_ns()}.{os.getpid()}.toy"
                    writer = self._writers[key] = RecordWriter(file.open("xb"))
                    writer.write(
                        Event(wall_time=time.time(), file_version="brain.Event:2").SerializeToString()
                    )
                stamp = row.get("_wall_time")
                if not isinstance(stamp, (int, float)) or not 0 < stamp < 1e12:
                    stamp = time.time()
                event = Event(step=step, wall_time=stamp, summary=Summary(value=values))
                self._writers[key].write(event.SerializeToString())
                self._last[key] = step
            if key in self._writers:
                self._writers[key].flush()

    def close(self):
        with self._lock:
            for writer in self._writers.values():
                writer.close()
            self._writers.clear()
            self._last.clear()
