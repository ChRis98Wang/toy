"""Leave room for MJWarp outside the Torch allocator in mixed student jobs."""

MIB = 1 << 20


class MixedMemory:
    def __init__(self, cuda, device):
        self.cuda, self.device = cuda, device
        _, total = cuda.mem_get_info(device)
        self.limit_mib = None
        # One visible device, one training process. Only adjust the native
        # allocator and never increase a tighter limit set by the caller.
        memory = cuda.memory
        backend = memory.get_allocator_backend()
        if backend == "native" and hasattr(memory, "get_per_process_memory_fraction"):
            current = memory.get_per_process_memory_fraction(device)
            fraction = max(.80, 1. - 5120 * MIB / total)
            if fraction < current:
                memory.set_per_process_memory_fraction(fraction, device)
            self.limit_mib = round(total * min(current, fraction) / MIB, 1)
        print(f"Mixed CUDA: {backend}, Torch limit MiB={self.limit_mib}, "
              "cache release below 2048 MiB free (3072 before layout change)", flush=True)

    def after_update(self, free, change_layout):
        """Called after the existing update sync, never inside collection or graph replay."""
        cuda, device = self.cuda, self.device
        threshold = (3072 if change_layout else 2048) * MIB
        reserved = cuda.memory_reserved(device)
        allocated = cuda.memory_allocated(device)
        trim = free < threshold and reserved > allocated
        after = free
        if trim:
            # Let other allocators reuse idle blocks. Never destroy a live
            # graph, clear the Warp pools or retry a partially executed step.
            cuda.empty_cache()
            after = cuda.mem_get_info(device)[0]
        return dict(torch_limit_mib=self.limit_mib,
                    torch_reserved_end_mib=round(reserved / MIB, 1),
                    torch_allocated_end_mib=round(allocated / MIB, 1),
                    device_free_before_trim_mib=round(free / MIB, 1),
                    device_free_after_trim_mib=round(after / MIB, 1),
                    torch_cache_trim=trim)
