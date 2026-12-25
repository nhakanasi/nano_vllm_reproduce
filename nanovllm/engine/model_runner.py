import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.distributed import init_parallel, set_ep_comm, get_ep_comm
from nanovllm.distributed.ep_comm import make_ep_comm
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.granite_moe import GraniteMoeForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.utils import profiling
from nanovllm.utils.profiling import region

MODELS = {
    "qwen3": Qwen3ForCausalLM,
    "granitemoe": GraniteMoeForCausalLM,
}


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.world_size
        self.ep_size = config.expert_parallel_size
        self.rank = rank
        self.event = event

        # More ranks than GPUs is only for testing EP on one machine: NCCL refuses two
        # ranks on one GPU, so the ranks talk over gloo and MoE traffic must use ThunderEP,
        # which only needs host memory.
        num_gpus = torch.cuda.device_count()
        shared_gpu = self.world_size > num_gpus
        if shared_gpu:
            assert self.ep_size > 1 and config.ep_comm == "thunderep", \
                f"{self.world_size} ranks on {num_gpus} GPU(s) needs expert_parallel_size > 1 and ep_comm='thunderep'"
        dist.init_process_group("gloo" if shared_gpu else "nccl", "tcp://localhost:2333",
                                world_size=self.world_size, rank=rank)
        # Host-side control traffic (sampled tokens, block counts) goes over gloo.
        self.cpu_group = dist.new_group(backend="gloo") if self.world_size > 1 else None
        torch.cuda.set_device(rank % num_gpus)
        init_parallel(config.tensor_parallel_size, self.ep_size, rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        if self.ep_size > 1:
            max_tokens = max(config.max_num_batched_tokens, min(config.max_num_seqs, 512))
            set_ep_comm(make_ep_comm(config, rank, self.cpu_group, max_tokens, hf_config.hidden_size, hf_config.dtype))
        self.model = MODELS[hf_config.model_type](hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        if get_ep_comm() is not None:
            get_ep_comm().close()
            set_ep_comm(None)
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // config.tensor_parallel_size
        head_dim = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // hf_config.num_attention_heads
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        if config.num_kvcache_blocks <= 0:
            config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        if self.world_size > 1:
            # The scheduler on rank 0 sizes every rank's block pool from its own count.
            n = torch.tensor([config.num_kvcache_blocks])
            dist.all_reduce(n, dist.ReduceOp.MIN, group=self.cpu_group)
            config.num_kvcache_blocks = int(n)
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence], num_rows: int | None = None):
        # Padding rows (EP) point at block 0: they are masked out but must be valid addresses.
        num_rows = num_rows or len(seqs)
        max_len = max([len(seq.block_table) for seq in seqs] + [1])
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables += [[0] * max_len] * (num_rows - len(seqs))
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence], pad_to: int = 0):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        # EP: pad with one dummy sequence so every rank sends equal shards. Its tokens
        # attend only to themselves, write no KV (slot -1) and its logits are dropped.
        pad = pad_to - len(input_ids)
        if pad > 0:
            input_ids.extend([0] * pad)
            positions.extend(range(pad))
            cu_seqlens_q.append(cu_seqlens_q[-1] + pad)
            cu_seqlens_k.append(cu_seqlens_k[-1] + pad)
            max_seqlen_q = max(pad, max_seqlen_q)
            max_seqlen_k = max(pad, max_seqlen_k)
            if hasattr(self, "kv_cache"):
                slot_mapping.extend([-1] * pad)
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs, len(cu_seqlens_q) - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence], pad_to: int = 0):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        # EP: padding rows write no KV (slot -1) and attend to nothing (length 0).
        pad = pad_to - len(seqs)
        input_ids += [0] * pad
        positions += [0] * pad
        slot_mapping += [-1] * pad
        context_lens += [0] * pad
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs, len(context_lens))
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            hidden_states = self.model(input_ids, positions)
            with region("lm_head"):
                return self.model.compute_logits(hidden_states)
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            with region("graph.replay"):
                graph.replay()
            with region("lm_head"):
                return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        if self.ep_size > 1:
            return self.run_ep(seqs, is_prefill)
        with region("host.prepare"):
            input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
            temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        with region("sample"):
            token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    def run_ep(self, seqs: list[Sequence], is_prefill: bool) -> list[int] | None:
        """One step with data-parallel attention: every rank gets the whole batch, runs
        its own sequences (unassigned warmup sequences run everywhere), samples them, and
        rank 0 collects the tokens in batch order."""
        mine = [seq for seq in seqs if seq.ep_rank in (self.rank, -1)]
        # Pad every rank to the largest rank's token count (vLLM does the same across
        # DP ranks): the All-Gather and Reduce-Scatter move equal-sized shards.
        load = [0] * self.ep_size
        for seq in seqs:
            n = seq.num_scheduled_tokens if is_prefill else 1
            for r in ([seq.ep_rank] if seq.ep_rank >= 0 else range(self.ep_size)):
                load[r] += n
        with region("host.prepare"):
            if is_prefill:
                input_ids, positions = self.prepare_prefill(mine, max(load))
            else:
                input_ids, positions = self.prepare_decode(mine, max(load))
        logits = self.run_model(input_ids, positions, is_prefill)
        with region("sample"):
            token_ids = self.sampler(logits[:len(mine)], self.prepare_sample(mine)).tolist() if mine else []
        reset_context()
        # Host round trip over gloo; the same cost for every ep_comm backend.
        with region("host.gather_tokens"):
            gathered = [None] * self.ep_size if self.rank == 0 else None
            dist.gather_object(token_ids, gathered, dst=0, group=self.cpu_group)
        if self.rank != 0:
            return None
        streams = [iter(tokens) for tokens in gathered]
        return [next(streams[max(seq.ep_rank, 0)]) for seq in seqs]

    # ---- profiling (bench_ep.py profile); called through call() so every rank runs them ----

    def set_eager(self, eager: bool):
        """Decode without CUDA graphs, so per-region timing can see inside the model."""
        self.enforce_eager = eager or self.config.enforce_eager

    def prof_begin(self, kind: str):
        """kind 'regions': CUDA-event time per named region; 'kernels': torch.profiler."""
        torch.cuda.synchronize()
        self._prof = None
        if kind == "regions":
            profiling.start_regions()
        else:
            self._prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
            self._prof.start()

    def prof_end(self, top: int = 15):
        """Stops the recording; rank 0 returns every rank's result, other ranks None."""
        torch.cuda.synchronize()
        if self._prof is None:
            result = profiling.stop_regions()
        else:
            self._prof.stop()
            rows = []
            for e in self._prof.key_averages():
                t = getattr(e, "self_device_time_total", None)
                if t is None:
                    t = getattr(e, "self_cuda_time_total", 0)
                if t > 0:
                    rows.append((e.key, e.count, t / 1e3))
            rows.sort(key=lambda r: -r[2])
            result = {"kernels": rows[:top], "kernel_total_ms": sum(r[2] for r in rows)}
            self._prof = None
        if self.world_size == 1:
            return [result]
        gathered = [None] * self.world_size if self.rank == 0 else None
        dist.gather_object(result, gathered, dst=0, group=self.cpu_group)
        return gathered

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
