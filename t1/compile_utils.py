"""Opt-in Inductor fusion for stateless geometry/reward operations only."""
import os
import warnings
from functools import wraps

import torch

_compiled = set()
_fallbacks = set()


def compile_report():
    return {"compiled_functions": sorted(_compiled - _fallbacks),
            "compile_fallbacks": sorted(_fallbacks)}


def compile_cuda(fn):
    """Leave control flow, RNG, replay buffers and graph ownership in eager Python."""
    name = fn.__module__ + "." + fn.__qualname__
    compiled = None
    failed = False

    @wraps(fn)
    def dispatch(*args, **kwargs):
        nonlocal compiled, failed
        if failed or os.getenv("TOY_COMPILE", "0") != "1" or not any(
            isinstance(t, torch.Tensor) and t.is_cuda for t in args
        ):
            return fn(*args, **kwargs)
        if compiled is None and torch.cuda.is_current_stream_capturing():
            return fn(*args, **kwargs)
        try:
            if compiled is None:
                compiled = torch.compile(fn, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False})
            out = compiled(*args, **kwargs)
            _compiled.add(name)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            if torch.cuda.is_current_stream_capturing():
                raise
            failed = True
            _fallbacks.add(name)
            warnings.warn(f"Using eager {fn.__name__} after compiler failure: {str(exc)[:240]}", RuntimeWarning)
            return fn(*args, **kwargs)
    return dispatch
