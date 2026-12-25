"""Per-region GPU timing for one engine step, off by default (bench_ep.py profile).

Wrap a piece of the forward pass in `with region("moe.w13"):`. While a recording is
active, region() puts a CUDA event on the current stream before and after the block, and
stop_regions() sums the elapsed time per name. The time is GPU wall time on the compute
stream, so it also counts idle gaps inside the block (a collective waiting for the slower
rank, kernels waiting on CPU launches in eager mode). That is intended: it shows where a
step spends its time, not only which kernels run.

When no recording is active (normal runs, CUDA-graph capture) region() returns a shared
no-op context manager, so the instrumentation costs one function call.
"""

import contextlib

import torch

_NOOP = contextlib.nullcontext()
_events: list | None = None        # [(name, start_event, end_event)] while recording
_begin: torch.cuda.Event | None = None


@contextlib.contextmanager
def _timed(name: str):
    start = torch.cuda.Event(enable_timing=True)
    start.record()
    try:
        yield
    finally:
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        _events.append((name, start, end))


def region(name: str):
    if _events is None or torch.cuda.is_current_stream_capturing():
        return _NOOP
    return _timed(name)


def start_regions():
    global _events, _begin
    _events = []
    _begin = torch.cuda.Event(enable_timing=True)
    _begin.record()


def stop_regions() -> dict:
    """Returns {"total_ms": step GPU time, "regions": {name: [ms, calls]}}."""
    global _events, _begin
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    torch.cuda.synchronize()
    regions: dict[str, list] = {}
    for name, s, e in _events:
        entry = regions.setdefault(name, [0.0, 0])
        entry[0] += s.elapsed_time(e)
        entry[1] += 1
    total = _begin.elapsed_time(end)
    _events = _begin = None
    return {"total_ms": total, "regions": regions}
