"""Sparse stage timing on the training stream without synchronizing each stage."""

import time

import torch


class StepTimer:
    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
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
            result["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(self.device) / (1024**2), 1)
        return result
