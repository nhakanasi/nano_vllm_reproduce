"""ThunderEP: expert-parallel All-Gather / Reduce-Scatter staged through host memory.

Re-implementation of "Efficient Expert-Parallel Communication on PCIe-Connected Consumer
GPUs" (Lee et al., arXiv 2609.40093) from the paper's description; section numbers below
refer to it. Target: GPUs that cannot reach each other directly (no P2P), so every byte
crosses PCIe into host memory and back anyway.

Ideas, and where each lives in this file
  4.2  Single step: a sender writes its shard to pinned host memory once and every other
       rank reads it from there. NCCL's ring relays shards GPU -> host -> GPU N-1 times.
       Per GPU this moves N*S bytes instead of 2(N-1)*S (equal at N = 2).
  4.3  Prefill moves data with the copy (DMA) engines, chunked, uploads and downloads on
       separate streams so they overlap; SMs stay free.            -> _DmaChannel
  4.4  Completion flags live apart from the payload, one writer per flag, so no atomics
       on host memory; receivers wait per sender; two staging buffers alternate by round
       and a buffer is reused only once every receiver has acknowledged it (credits).
  4.5  Decode moves data with SM kernels and keeps the round number in device memory,
       so the same CUDA graph replays correctly every step.          -> _SmChannel
  4.2  Reduce-Scatter reduction placement: on the destination GPU (the paper's choice), or
       partially on the CPU in host memory (rejected in the paper for host DRAM bandwidth).
       Both exist here; "auto" measures this machine and picks one.   -> _calibrate_reduce

  4.5  Prefill overlaps expert compute with both transfers: local tokens first, then each
       remote chunk as it lands, uploading its output right away.    -> moe_overlapped

Not implemented: routing-aware All-to-All (left as future work in the paper).

Shared memory layout, one region per channel ("sm" for decode, "dma" for prefill):
  data   [2 buffers][N senders][N slots][cap elements]   All-Gather uses slot 0,
                                                         Reduce-Scatter uses slot = destination
  flags  [2][N senders][N destinations] int32   sender progress; see "rounds" below
  acks   [2][N receivers] int32                 last round a receiver finished reading a buffer
  res    [2][N destinations][cap]               CPU-reduce result (dma channel only)
  res_flags, res_acks [2][N] int32              CPU-reduce result published / consumed

Rounds: every collective on a channel is one round r = 1, 2, ...; it uses buffer r % 2.
A flag holds r * C + (chunks written), so it only grows and never needs resetting
(C = chunk count, 1 on the SM channel). Before writing buffer b in round r a sender waits
until every receiver acked round r - 2, the previous user of that buffer.
"""

import ctypes
import os
import queue
import threading
import time
from multiprocessing import shared_memory

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from nanovllm.distributed.ep_comm import sequential_moe
from nanovllm.utils.context import get_context


# --------------------------------------------------------------------------------------
# Host memory shared by all ranks: POSIX shm, pinned and mapped into each GPU's address space
# --------------------------------------------------------------------------------------

def _cudart():
    # PyTorch has already loaded the CUDA runtime; find it by soname, or in the
    # nvidia-cuda-runtime pip package that pip-installed PyTorch builds ship with.
    try:
        lib = ctypes.CDLL("libcudart.so.12")
    except OSError:
        import glob
        import nvidia.cuda_runtime
        lib = ctypes.CDLL(glob.glob(os.path.join(nvidia.cuda_runtime.__path__[0], "lib", "libcudart.so*"))[0])
    lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
    lib.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    return lib


class _DevPtr:
    """A device address Triton can take as a typed pointer argument."""

    def __init__(self, ptr: int, dtype: torch.dtype):
        self.ptr, self.dtype = ptr, dtype

    def data_ptr(self) -> int:
        return self.ptr


class _SharedHostMemory:
    """Rank 0 creates the segment, the others attach; each registers it with CUDA as
    portable + mapped (what NCCL's SHM transport does), which gives
      cpu(dtype, off, n)  a CPU tensor view, pinned, for cudaMemcpyAsync (DMA engines)
      dev(dtype, off)     a device pointer for kernels (loads/stores go over PCIe)"""

    def __init__(self, rank: int, size: int, cpu_group):
        name = [f"thunderep_{os.getpid()}"] if rank == 0 else [None]
        if rank == 0:
            self.shm = shared_memory.SharedMemory(name=name[0], create=True, size=size)   # zero-filled
        dist.broadcast_object_list(name, src=0, group=cpu_group)
        if rank != 0:
            self.shm = shared_memory.SharedMemory(name=name[0])
        self.rank, self.size = rank, size
        self._anchor = (ctypes.c_char * size).from_buffer(self.shm.buf)
        self.host_ptr = ctypes.addressof(self._anchor)
        self.rt = _cudart()
        err = self.rt.cudaHostRegister(ctypes.c_void_p(self.host_ptr), size, 1 | 2)   # portable | mapped
        assert err == 0, f"cudaHostRegister failed ({err})"
        dptr = ctypes.c_void_p()
        err = self.rt.cudaHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(self.host_ptr), 0)
        assert err == 0, f"cudaHostGetDevicePointer failed ({err})"
        self.dev_ptr = dptr.value
        dist.barrier(group=cpu_group)

    def cpu(self, dtype: torch.dtype, offset: int, numel: int) -> torch.Tensor:
        return torch.frombuffer(self.shm.buf, dtype=dtype, count=numel, offset=offset)

    def dev(self, dtype: torch.dtype, offset: int) -> _DevPtr:
        return _DevPtr(self.dev_ptr + offset, dtype)

    def close(self):
        self.rt.cudaHostUnregister(ctypes.c_void_p(self.host_ptr))
        del self._anchor
        self.shm.close()
        if self.rank == 0:
            self.shm.unlink()


class _Layout:
    """Byte offsets of one channel's regions inside the shared segment."""

    def __init__(self, base: int, world: int, cap: int, itemsize: int, with_res: bool):
        align = lambda n: (n + 4095) // 4096 * 4096
        self.cap = cap
        self.data = base
        self.flags = align(self.data + 2 * world * world * cap * itemsize)
        self.acks = self.flags + 2 * world * world * 4
        self.res_flags = self.acks + 2 * world * 4
        self.res_acks = self.res_flags + 2 * world * 4
        self.res = align(self.res_acks + 2 * world * 4)
        self.end = align(self.res + (2 * world * cap * itemsize if with_res else 0))


# --------------------------------------------------------------------------------------
# Triton building blocks
# --------------------------------------------------------------------------------------

@triton.jit
def _fence_sys(x):
    """fence.sc.sys: earlier stores (including over PCIe) are visible system-wide before
    anything after it. Returns x so later stores can depend on it and stay ordered."""
    return tl.inline_asm_elementwise("fence.sc.sys; mov.b32 $0, $1;", "=r,r", [x],
                                     dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _spin_until(ptr, target):
    # Loaded value carried explicitly: Triton mis-types a load inside a while condition
    # when this function is inlined into a loop.
    v = tl.load(ptr, volatile=True)
    while v < target:
        v = tl.load(ptr, volatile=True)


# Waiting pattern used by the SM kernels ("gate"): only program 0 polls host memory over
# PCIe; the other programs watch a word in device memory that program 0 raises
# (paper 4.4: one polling thread per sender, the rest wait in GPU memory). Gate words only
# grow, so they never need resetting. Written inline in each kernel because Triton 3.6
# mis-types a while loop inlined through two levels of @triton.jit helpers.
#
#     if pid == 0:
#         _spin_until(host_word, target)
#         tl.atomic_max(gate_word, target, sem="release", scope="gpu")
#     else:
#         _spin_until(gate_word, target)
#     _fence_sys(target)      # acquire side: payload reads cannot run ahead of the flag


@triton.jit
def _grid_done(counter_ptr, num_programs):
    """Returns True in exactly one program: the last to arrive. Each program releases its
    stores at system scope first, so the last one may publish a flag for all of them."""
    old = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="sys")
    return old == num_programs - 1


# ---- SM channel (decode): one send kernel + one receive kernel per collective ----------

@triton.jit
def _sm_send_kernel(
    src_ptr,            # All-Gather: x (T, H); Reduce-Scatter: y_all (N*T, H)
    local_out_ptr,      # All-Gather: out (N*T, H), receives this rank's own rows here
    data_ptr, flags_ptr, acks_ptr, round_ptr, counter_ptr, gate_ptr,
    numel, cap, me, N,
    IS_GATHER: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    r = tl.load(round_ptr) + 1                  # this collective's round, from device memory
    b = r % 2
    # Credits: every receiver finished reading round r-2 from buffer b.
    for q in range(N):
        if q != me:
            if pid == 0:
                _spin_until(acks_ptr + b * N + q, r - 2)
                tl.atomic_max(gate_ptr + q, r - 2, sem="release", scope="gpu")
            else:
                _spin_until(gate_ptr + q, r - 2)
            _fence_sys(r - 2)
    my_block = data_ptr + ((b * N + me) * N).to(tl.int64) * cap
    offs = tl.arange(0, BLOCK)
    if IS_GATHER:
        for start in range(pid * BLOCK, numel, G * BLOCK):
            m = start + offs < numel
            v = tl.load(src_ptr + start + offs, mask=m)
            tl.store(my_block + start + offs, v, mask=m)                    # slot 0, to host
            tl.store(local_out_ptr + me * numel + start + offs, v, mask=m)  # own rows, local
    else:
        for d in range(N):
            if d != me:
                for start in range(pid * BLOCK, numel, G * BLOCK):
                    m = start + offs < numel
                    v = tl.load(src_ptr + d * numel + start + offs, mask=m)
                    tl.store(my_block + d * cap + start + offs, v, mask=m)  # slot d, to host
    if _grid_done(counter_ptr, G):
        r = _fence_sys(r)
        for d in range(N):
            if d != me:
                tl.store(flags_ptr + (b * N + me) * N + d, r)
        _fence_sys(r)
        tl.store(counter_ptr, 0)


@triton.jit
def _sm_recv_kernel(
    local_ptr,          # Reduce-Scatter: y_all (N*T, H), this rank's own partial rows
    out_ptr,            # All-Gather: out (N*T, H); Reduce-Scatter: out (T, H)
    data_ptr, flags_ptr, acks_ptr, round_ptr, counter_ptr, gate_ptr,
    numel, cap, me, N,
    IS_GATHER: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    r = tl.load(round_ptr) + 1
    b = r % 2
    offs = tl.arange(0, BLOCK)
    if IS_GATHER:
        for p in range(N):
            if p != me:
                # wait per sender
                if pid == 0:
                    _spin_until(flags_ptr + (b * N + p) * N + me, r)
                    tl.atomic_max(gate_ptr + p, r, sem="release", scope="gpu")
                else:
                    _spin_until(gate_ptr + p, r)
                _fence_sys(r)
                src = data_ptr + ((b * N + p) * N).to(tl.int64) * cap
                for start in range(pid * BLOCK, numel, G * BLOCK):
                    m = start + offs < numel
                    v = tl.load(src + start + offs, mask=m, cache_modifier=".cv")
                    tl.store(out_ptr + p * numel + start + offs, v, mask=m)
    else:
        for p in range(N):
            if p != me:
                if pid == 0:
                    _spin_until(flags_ptr + (b * N + p) * N + me, r)
                    tl.atomic_max(gate_ptr + p, r, sem="release", scope="gpu")
                else:
                    _spin_until(gate_ptr + p, r)
                _fence_sys(r)
        for start in range(pid * BLOCK, numel, G * BLOCK):
            m = start + offs < numel
            acc = tl.load(local_ptr + me * numel + start + offs, mask=m).to(tl.float32)
            for p in range(N):
                if p != me:
                    src = data_ptr + ((b * N + p) * N + me).to(tl.int64) * cap
                    acc += tl.load(src + start + offs, mask=m, cache_modifier=".cv").to(tl.float32)
            tl.store(out_ptr + start + offs, acc.to(out_ptr.dtype.element_ty), mask=m)
    if _grid_done(counter_ptr, G):
        r = _fence_sys(r)
        tl.store(acks_ptr + b * N + me, r)      # buffer b may be reused by the senders
        tl.store(round_ptr, r)                  # the next collective is round r + 1
        tl.store(counter_ptr, 0)


# ---- DMA channel (prefill): tiny control kernels around cudaMemcpyAsync ----------------

@triton.jit
def _wait_kernel(ptr, stride, count, skip, target):
    """Wait until ptr[i * stride] >= target for every i < count except i == skip."""
    for i in range(count):
        if i != skip:
            _spin_until(ptr + i * stride, target)


@triton.jit
def _publish_kernel(ptr, stride, count, skip, value):
    """Set ptr[i * stride] = value for every i < count except skip, after a system fence
    (the preceding copy on this stream has already finished)."""
    v = _fence_sys(value)
    for i in range(count):
        if i != skip:
            tl.store(ptr + i * stride, v)
    _fence_sys(v)


def _wait(ptr, target, count=1, skip=-1, stride=1):
    _wait_kernel[(1,)](ptr, stride, count, skip, target)


def _publish(ptr, value, count=1, skip=-1, stride=1):
    _publish_kernel[(1,)](ptr, stride, count, skip, value)


# --------------------------------------------------------------------------------------
# Channels
# --------------------------------------------------------------------------------------

class _SmChannel:
    """Decode path: SM kernels, round number kept on the device (CUDA-graph safe)."""

    BLOCK = 1024
    MAX_PROGRAMS = 16   # must stay co-resident: programs wait on program 0 (the "gate" pattern)

    def __init__(self, mem: _SharedHostMemory, lay: _Layout, rank: int, world: int, dtype: torch.dtype):
        self.rank, self.world, self.cap = rank, world, lay.cap
        self.data = mem.dev(dtype, lay.data)
        self.flags = mem.dev(torch.int32, lay.flags)
        self.acks = mem.dev(torch.int32, lay.acks)
        self.round = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.counters = torch.zeros(2, dtype=torch.int32, device="cuda")     # send, recv grid barriers
        self.gates = torch.zeros(2, world, dtype=torch.int32, device="cuda")  # send (credits), recv (flags)

    def _launch(self, is_gather, src, numel, recv_in, out):
        assert numel <= self.cap, f"{numel} elements exceed the SM channel capacity {self.cap}"
        grid = (min(triton.cdiv(numel, self.BLOCK), self.MAX_PROGRAMS),)
        common = (self.data, self.flags, self.acks, self.round)
        _sm_send_kernel[grid](src, out, *common, self.counters[0:], self.gates[0],
                              numel, self.cap, self.rank, self.world, IS_GATHER=is_gather, BLOCK=self.BLOCK)
        _sm_recv_kernel[grid](recv_in, out, *common, self.counters[1:], self.gates[1],
                              numel, self.cap, self.rank, self.world, IS_GATHER=is_gather, BLOCK=self.BLOCK)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(self.world * x.size(0), x.size(1), dtype=x.dtype, device=x.device)
        self._launch(True, x, x.numel(), out, out)
        return out

    def reduce_scatter(self, y: torch.Tensor) -> torch.Tensor:
        T = y.size(0) // self.world
        out = torch.empty(T, y.size(1), dtype=y.dtype, device=y.device)
        self._launch(False, y, T * y.size(1), y, out)
        return out


class _DmaChannel:
    """Prefill path: copy engines move the payload, SMs only run 1-thread-block control
    kernels. The round number is tracked on the host (prefill is never graph-captured).

    Streams per collective (paper Fig. 8b):
        upload    wait credits | copy chunk 0 | flag | copy chunk 1 | flag | ...
        download  wait flag(p, chunk 0) | copy | wait flag(p, chunk 1) | copy | ... | ack
    so the download of chunk c overlaps the upload of chunk c+1.
    """

    def __init__(self, mem: _SharedHostMemory, lay: _Layout, rank: int, world: int,
                 dtype: torch.dtype, num_chunks: int, reduce_on: str):
        self.rank, self.world, self.cap, self.C = rank, world, lay.cap, num_chunks
        self.reduce_on = reduce_on
        self.round = 0
        self.data_cpu = mem.cpu(dtype, lay.data, 2 * world * world * lay.cap).view(2, world, world, lay.cap)
        self.res_cpu = mem.cpu(dtype, lay.res, 2 * world * lay.cap).view(2, world, lay.cap)
        self.flags = mem.dev(torch.int32, lay.flags)
        self.acks = mem.dev(torch.int32, lay.acks)
        self.res_flags = mem.dev(torch.int32, lay.res_flags)
        self.res_acks = mem.dev(torch.int32, lay.res_acks)
        self.flags_cpu = mem.cpu(torch.int32, lay.flags, 2 * world * world).view(2, world, world)
        self.acks_cpu = mem.cpu(torch.int32, lay.acks, 2 * world).view(2, world)
        self.res_flags_cpu = mem.cpu(torch.int32, lay.res_flags, 2 * world).view(2, world)
        self.res_acks_cpu = mem.cpu(torch.int32, lay.res_acks, 2 * world).view(2, world)
        self.up = torch.cuda.Stream()
        self.down = torch.cuda.Stream()
        self.jobs = None
        if reduce_on == "cpu":
            self.jobs = queue.Queue()
            self.reducer = threading.Thread(target=self._cpu_reduce_loop, daemon=True)
            self.reducer.start()

    # Pointer arithmetic on the mapped region (int32 words for flags and acks).
    def _flag(self, b, sender, dest=0):
        return _DevPtr(self.flags.ptr + ((b * self.world + sender) * self.world + dest) * 4, torch.int32)

    def _word(self, base, b, i):
        return _DevPtr(base.ptr + (b * self.world + i) * 4, torch.int32)

    def _chunks(self, rows, width):
        """Up to C pieces of a (rows, width) tensor as flat (start, end) element ranges.
        Edges fall on row boundaries so expert compute can start on a piece once it lands."""
        step = triton.cdiv(rows, self.C)
        return [(s * width, min(s + step, rows) * width) for s in range(0, rows, step)]

    def _begin(self):
        self.round += 1
        start = torch.cuda.Event()
        start.record()
        self.up.wait_event(start)
        self.down.wait_event(start)
        return self.round, self.round % 2

    def _end(self):
        main = torch.cuda.current_stream()
        main.wait_stream(self.up)
        main.wait_stream(self.down)

    def _upload(self, r, b, src_rows, slot, dests):
        """Copy src_rows into data[b][me][slot] chunk by chunk, publishing progress to dests."""
        me, N = self.rank, self.world
        with torch.cuda.stream(self.up):
            if r > 2:
                _wait(self._word(self.acks, b, 0), r - 2, count=N, skip=me)        # credits
            flat = src_rows.reshape(-1)
            for c, (s, e) in enumerate(self._chunks(*src_rows.shape)):
                self.data_cpu[b, me, slot, s:e].copy_(flat[s:e], non_blocking=True)
                for d in dests:
                    _publish(self._flag(b, me, d), r * self.C + c + 1)

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        me, N = self.rank, self.world
        T, numel = x.size(0), x.numel()
        assert numel <= self.cap, f"{numel} elements exceed the DMA channel capacity {self.cap}"
        out = torch.empty(N * T, x.size(1), dtype=x.dtype, device=x.device)
        r, b = self._begin()
        self._upload(r, b, x, 0, [d for d in range(N) if d != me])
        with torch.cuda.stream(self.down):
            for p in range(N):
                if p == me:
                    continue
                dst = out[p * T:(p + 1) * T].view(-1)
                for c, (s, e) in enumerate(self._chunks(T, x.size(1))):
                    _wait(self._flag(b, p, me), r * self.C + c + 1)
                    dst[s:e].copy_(self.data_cpu[b, p, 0, s:e], non_blocking=True)
            _publish(self._word(self.acks, b, me), r)
        out[me * T:(me + 1) * T].copy_(x)
        self._end()
        return out

    def reduce_scatter(self, y: torch.Tensor) -> torch.Tensor:
        me, N = self.rank, self.world
        T = y.size(0) // N
        numel = T * y.size(1)
        assert numel <= self.cap, f"{numel} elements exceed the DMA channel capacity {self.cap}"
        rows = lambda r_: y[r_ * T:(r_ + 1) * T]
        r, b = self._begin()
        # Upload each destination's block to its own slot; release each one when written.
        with torch.cuda.stream(self.up):
            if r > 2:
                _wait(self._word(self.acks, b, 0), r - 2, count=N, skip=me)
            for d in range(N):
                if d == me:
                    continue
                flat = rows(d).reshape(-1)
                for c, (s, e) in enumerate(self._chunks(T, y.size(1))):
                    self.data_cpu[b, me, d, s:e].copy_(flat[s:e], non_blocking=True)
                    _publish(self._flag(b, me, d), r * self.C + c + 1)
        if self.reduce_on == "gpu":
            # Destination GPU reduction: download all N-1 remote blocks, add them here.
            recv = torch.empty(N - 1, numel, dtype=y.dtype, device=y.device)
            with torch.cuda.stream(self.down):
                for i, p in enumerate(q for q in range(N) if q != me):
                    for c, (s, e) in enumerate(self._chunks(T, y.size(1))):
                        _wait(self._flag(b, p, me), r * self.C + c + 1)
                        recv[i, s:e].copy_(self.data_cpu[b, p, me, s:e], non_blocking=True)
                _publish(self._word(self.acks, b, me), r)
        else:
            # Partial CPU reduction: this rank's reducer thread sums the remote blocks in
            # host memory; only the one summed block crosses PCIe back to the GPU.
            recv = torch.empty(1, numel, dtype=y.dtype, device=y.device)
            self.jobs.put((r, b, numel, len(self._chunks(T, y.size(1)))))
            with torch.cuda.stream(self.down):
                _wait(self._word(self.res_flags, b, me), r)
                recv[0].copy_(self.res_cpu[b, me, :numel], non_blocking=True)
                _publish(self._word(self.res_acks, b, me), r)
        self._end()
        out = rows(me).float().add_(recv.float().sum(0).view(T, -1))
        return out.to(y.dtype)

    # ---- prefill compute overlap (paper 4.5) --------------------------------------------

    def moe_overlapped(self, x: torch.Tensor, experts) -> torch.Tensor:
        """reduce_scatter(experts(all_gather(x))) with expert compute overlapping both
        transfers. Same two rounds, flags and buffers as calling all_gather then
        reduce_scatter; only the order of work on the three streams changes:

          compute  experts(local) | wait (p,0) experts(p,0) | wait (p,1) experts(p,1) | ... | sum
          up       gather x (0) (1) ...   | after experts(p,c): upload output (p,c) ...
          down     gather (p,0) (p,1) ... | scatter: peers' partials for our tokens, chunk by chunk

        Local tokens are computed first, so the gather download hides behind them. Each
        remote chunk's output is uploaded as soon as it is computed, so its upload hides
        behind the next chunk's compute, and the peers' partials for our tokens arrive while
        we are still computing theirs. What stays exposed: the wait for the first remote chunk
        if local compute is shorter than its download, and the last chunk's upload+download.

        Deadlock rule: a spin-wait may only be queued once the work that satisfies it is
        queued on every rank, or will be without this rank's host making progress. The host
        can block inside this function (a stream sync in the expert code, or a cudaMalloc
        that synchronizes the device), and a GPU spinning on a flag that the peer's host has
        not queued yet would then never drain. So scatter downloads of chunk c are queued
        only after this rank queued its chunk-c uploads to every peer; the peers do the same,
        and the rank furthest behind can always drain. Work goes chunk-major (chunk c of every
        peer, then chunk c+1) so this holds for any N.

        `experts` maps (rows, H) tokens to their (rows, H) partial output from this rank's
        experts; it is applied to the local tokens and then to each remote chunk separately.
        """
        from nanovllm.utils.profiling import region
        assert self.reduce_on == "gpu", "overlap needs the reduction on the GPU"
        me, N = self.rank, self.world
        T, H = x.shape
        numel = T * H
        assert numel <= self.cap, f"{numel} elements exceed the DMA channel capacity {self.cap}"
        chunks = self._chunks(T, H)
        peers = [(me + i) % N for i in range(1, N)]
        compute = torch.cuda.current_stream()
        remote = torch.empty(N, T, H, dtype=x.dtype, device=x.device)    # slot me unused
        recv = torch.empty(N - 1, numel, dtype=x.dtype, device=x.device)

        # Gather round: as in all_gather, plus an event when each remote chunk has landed.
        rg, bg = self._begin()
        self._upload(rg, bg, x, 0, peers)
        landed = {}
        with torch.cuda.stream(self.down):
            for c, (s, e) in enumerate(chunks):
                for p in peers:
                    _wait(self._flag(bg, p, me), rg * self.C + c + 1)
                    remote[p].view(-1)[s:e].copy_(self.data_cpu[bg, p, 0, s:e], non_blocking=True)
                    landed[p, c] = torch.cuda.Event()
                    landed[p, c].record()
            _publish(self._word(self.acks, bg, me), rg)

        # Scatter round: uploads follow compute; downloads follow this rank's own uploads.
        self.round += 1
        rs, bs = self.round, self.round % 2
        with torch.cuda.stream(self.up):
            if rs > 2:
                _wait(self._word(self.acks, bs, 0), rs - 2, count=N, skip=me)    # credits

        y_local = experts(x)
        for c, (s, e) in enumerate(chunks):
            for p in peers:
                with region("comm.dispatch"):                 # exposed wait for the chunk
                    compute.wait_event(landed[p, c])
                y = experts(remote[p].view(-1)[s:e].view(-1, H))
                done = torch.cuda.Event()
                done.record()
                y.record_stream(self.up)                      # freed here, still read by up
                with torch.cuda.stream(self.up):
                    self.up.wait_event(done)
                    self.data_cpu[bs, me, p, s:e].copy_(y.view(-1), non_blocking=True)
                    _publish(self._flag(bs, me, p), rs * self.C + c + 1)
            with torch.cuda.stream(self.down):
                for i, p in enumerate(peers):
                    _wait(self._flag(bs, p, me), rs * self.C + c + 1)
                    recv[i, s:e].copy_(self.data_cpu[bs, p, me, s:e], non_blocking=True)
        with torch.cuda.stream(self.down):
            _publish(self._word(self.acks, bs, me), rs)

        with region("comm.combine"):                          # exposed tail of the transfers
            self._end()
            out = y_local.float().add_(recv.float().sum(0).view(T, H))
            return out.to(x.dtype)

    # ---- partial CPU reduction (reduce_on == "cpu") -----------------------------------

    def _cpu_reduce_loop(self):
        me, N = self.rank, self.world
        while True:
            job = self.jobs.get()
            if job is None:
                return
            r, b, numel, num_chunks = job
            # res[b] is free once the GPU downloaded round r-2's result from it.
            self._host_wait(self.res_acks_cpu, (b, me), r - 2)
            acc = None
            for p in range(N):
                if p == me:
                    continue
                self._host_wait(self.flags_cpu, (b, p, me), r * self.C + num_chunks)   # all chunks in
                block = self.data_cpu[b, p, me, :numel]
                acc = block.float() if acc is None else acc.add_(block.float())
            self.res_cpu[b, me, :numel].copy_(acc)
            # x86 keeps stores in order: the result is visible before these flags.
            self.acks_cpu[b, me] = r          # senders may reuse buffer b
            self.res_flags_cpu[b, me] = r     # the GPU may download the result

    @staticmethod
    def _host_wait(view, index, target):
        while int(view[index]) < target:
            time.sleep(0)                     # yield the GIL to the thread launching kernels

    def close(self):
        if self.jobs is not None:
            self.jobs.put(None)
            self.reducer.join()


# --------------------------------------------------------------------------------------
# Public backend
# --------------------------------------------------------------------------------------

class ThunderEP:

    def __init__(self, rank: int, world: int, cpu_group, max_tokens: int, max_decode_tokens: int,
                 hidden: int, dtype: torch.dtype, num_chunks: int = 4, reduce_on: str = "gpu",
                 overlap: bool = False):
        self.rank, self.world = rank, world
        item = torch.tensor([], dtype=dtype).element_size()
        sm = _Layout(0, world, max_decode_tokens * hidden, item, with_res=False)
        dma = _Layout(sm.end, world, max_tokens * hidden, item, with_res=True)
        self.mem = _SharedHostMemory(rank, dma.end, cpu_group)
        if reduce_on == "auto":
            reduce_on = self._calibrate_reduce(cpu_group, dtype, max_tokens * hidden, dma)
        self.reduce_on = reduce_on
        self.overlap = overlap and reduce_on == "gpu"
        self.sm = _SmChannel(self.mem, sm, rank, world, dtype)
        self.dma = _DmaChannel(self.mem, dma, rank, world, dtype, num_chunks, reduce_on)

    def _channel(self):
        # Prefill: DMA engines (large, eager). Decode: SM kernels (small, inside CUDA graphs).
        return self.dma if get_context().is_prefill else self.sm

    def dispatch(self, x: torch.Tensor) -> torch.Tensor:
        return self._channel().all_gather(x)

    def combine(self, y: torch.Tensor) -> torch.Tensor:
        return self._channel().reduce_scatter(y)

    def moe(self, x: torch.Tensor, experts) -> torch.Tensor:
        """combine(experts(dispatch(x))); in prefill the expert compute overlaps the
        transfers. Decode has too little compute to hide anything and stays sequential."""
        if self.overlap and get_context().is_prefill:
            return self.dma.moe_overlapped(x, experts)
        return sequential_moe(self, x, experts)

    def _calibrate_reduce(self, cpu_group, dtype, cap, lay) -> str:
        """Pick the combine reduction placement for this machine (paper 4.2).

        Per destination and per byte of shard S:
          gpu  download (N-1) blocks over PCIe, add on the GPU      ~ (N-1)*S / B_h2d
          cpu  CPU sums (N-1) blocks in host DRAM, download one    ~ t_sum(N-1) + S / B_h2d
        Measured with a prefill-sized shard. This ignores that the N GPUs share PCIe
        lanes and DRAM bandwidth while they all do this at once, which hurts the cpu
        option more (it adds DRAM reads on top of the DMA traffic); treat a narrow win
        for "cpu" as a tie. At N = 2 there is a single remote block, nothing to sum, and
        "gpu" always wins.
        """
        N = self.world
        if N <= 2:
            choice = "gpu"
        else:
            numel = min(cap, 8 << 20)               # up to 16 MB in fp16/bf16
            blocks = self.mem.cpu(dtype, lay.data, N * numel).view(N, numel)
            dev = torch.empty(numel, dtype=dtype, device="cuda")
            # PCIe host -> device bandwidth from this shared, pinned region
            dev.copy_(blocks[0], non_blocking=True)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(5):
                dev.copy_(blocks[0], non_blocking=True)
            torch.cuda.synchronize()
            t_h2d = (time.perf_counter() - t) / 5
            # CPU sum of N-1 blocks, the way the reducer thread does it (first pass warms up)
            def cpu_sum():
                acc = blocks[1].float()
                for p in range(2, N):
                    acc.add_(blocks[p].float())
                blocks[0].copy_(acc)
            cpu_sum()
            t = time.perf_counter()
            for _ in range(3):
                cpu_sum()
            t_sum = (time.perf_counter() - t) / 3
            est = torch.tensor([(N - 1) * t_h2d, t_sum + t_h2d], dtype=torch.float64)
            dist.all_reduce(est, group=cpu_group)  # average the ranks: all must choose alike
            est /= N
            choice = "gpu" if est[0] <= est[1] else "cpu"
            if self.rank == 0:
                print(f"[thunderep] reduce calibration, {numel * dev.element_size() / 2**20:.2f} MB shard, {N} ranks: "
                      f"gpu {est[0] * 1e3:.2f} ms, cpu {est[1] * 1e3:.2f} ms -> {choice}", flush=True)
        return choice

    def close(self):
        torch.cuda.synchronize()
        self.dma.close()
        self.mem.close()
