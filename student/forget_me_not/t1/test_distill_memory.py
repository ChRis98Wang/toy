"""Regression tests for GPU limits, depth packing and mixed resumption."""
from unittest.mock import Mock, patch

import pytest
import torch

from .distill import _resume_size
from .distill_frames import DepthFrames
from .distill_memory import MIB, MixedMemory
from .distill_pair import tune


def _cuda(backend="native", fraction=1.):
    cuda = Mock()
    cuda.mem_get_info.return_value = (8200 * MIB, 24081 * MIB)
    cuda.memory.get_allocator_backend.return_value = backend
    cuda.memory.get_per_process_memory_fraction.return_value = fraction
    cuda.memory_reserved.return_value = 19000 * MIB
    cuda.memory_allocated.return_value = 11593 * MIB
    return cuda


def test_low_water_mark_and_normal_rollout():
    cuda = _cuda()
    memory = MixedMemory(cuda, "cuda:0")
    cuda.memory.set_per_process_memory_fraction.assert_called_once_with(.8, "cuda:0")
    assert not memory.after_update(2400 * MIB, False)["torch_cache_trim"]
    assert not memory.after_update(3500 * MIB, True)["torch_cache_trim"]
    cuda.empty_cache.assert_not_called()
    assert cuda.mem_get_info.call_count == 1
    assert memory.after_update(2400 * MIB, True)["torch_cache_trim"]
    low = memory.after_update(236 * MIB, False)
    assert (low["device_free_before_trim_mib"], low["device_free_after_trim_mib"]) == (236, 8200)
    assert cuda.empty_cache.call_count == 2
    cuda.memory_reserved.return_value = cuda.memory_allocated.return_value
    assert not memory.after_update(80 * MIB, False)["torch_cache_trim"]


@pytest.mark.parametrize("backend,limit", [("native", .65), ("cudaMallocAsync", 1.)])
def test_existing_limit_and_alternate_allocator(backend, limit):
    cuda = _cuda(backend, limit)
    MixedMemory(cuda, "cuda:0")
    cuda.memory.set_per_process_memory_fraction.assert_not_called()


def test_same_frames_and_padding_no_full_concatenation():
    frames = DepthFrames()
    image = torch.arange(4 * 3 * 2).reshape(4, 3, 2).float()
    frames.append(image, torch.empty(0, dtype=torch.long), [])
    assert torch.equal(frames.pack(), torch.zeros_like(image[None]))
    reference = image.new_zeros(3, *image.shape)
    counts = [0] * len(image)
    for ids in ([1, 3, 2], [], [2, 1], [3], [2]):
        frames.append(image, torch.tensor(ids, dtype=torch.long), ids)
        for lane in ids:
            reference[counts[lane], lane].copy_(image[lane])
            counts[lane] += 1
        image.add_(100)
    with patch.object(torch, "cat", side_effect=AssertionError("full-frame temporary")):
        assert torch.equal(frames.pack(), reference)


def test_resize_preserves_original_steps_and_schedule():
    saved = dict(curriculum="mixed_v1", num_envs=2688, steps=128, seed=31517)
    ck = dict(iteration=183, config=saved)
    new = dict(saved, num_envs=2048)
    assert _resume_size(ck, new, 2688) == (2688, 62963712)
    for config, old in [(new, None), (new, 3000), (dict(new, steps=64), 2688),
                        (dict(new, seed=0), 2688), (dict(new, num_envs=4096), 2688)]:
        with pytest.raises(ValueError):
            _resume_size(ck, config, old)
    with pytest.raises(ValueError):
        _resume_size(dict(ck, config=dict(saved, curriculum="student_v2")), new, 2688)
    resumed = dict(config=new, mixed_initial_envs=2688, steps_collected=63225856, iteration=184)
    assert _resume_size(resumed, new, None) == (2688, 63225856)
    assert _resume_size(resumed, dict(new, num_envs=1536), 2048) == (2688, 63225856)


def test_tuner_prefers_memory_headroom_when_speeds_are_close():
    def probe(i, lanes, batch):
        larger = lanes > 2048 or batch > 64
        return [dict(peak_mib=20300 if larger else 17000, steps_per_second=40100 if larger else 40000)] * 2

    chosen, _ = tune(20480, probe)
    assert (chosen["num_envs"], chosen["batch_envs"]) == (2048, 64)
