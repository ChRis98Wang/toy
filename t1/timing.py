"""Sparse stage timing on the training stream without synchronizing each stage."""

import time

import torch


class StepTimer:
    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.events = []
        self.mark("start")

    def mark(self, name):
        if self.cuda:
            stamp = torch.cuda.Event(enable_timing=True)
            stamp.record(torch.cuda.current_stream(self.device))
        else:
            stamp = time.perf_counter()
        self.events.append((name, stamp))

    def report(self):
        # Learner.update has already materialized loss scalars on the host.
        if self.cuda:
            self.events[-1][1].synchronize()
        result = {}
        for (_, a), (name, b) in zip(self.events, self.events[1:]):
            ms = a.elapsed_time(b) if self.cuda else (b - a) * 1000
            result[name + "_ms"] = round(ms, 2)
        if self.cuda:
            for key, counter in (
                ("allocated", torch.cuda.memory_allocated), ("reserved", torch.cuda.memory_reserved),
                ("peak_allocated", torch.cuda.max_memory_allocated), ("peak_reserved", torch.cuda.max_memory_reserved),
            ):
                result[f"torch_{key}_mib"] = round(counter(self.device) / (1024**2), 1)
            # Device-wide snapshot (including desktop, Warp and graph pools).
            # This is sampled at iteration end and is not a free-memory minimum.
            free, total = torch.cuda.mem_get_info(self.device)
            result["gpu_free_end_mib"] = round(free / (1024**2), 1)
            result["gpu_total_mib"] = round(total / (1024**2), 1)
        return result
