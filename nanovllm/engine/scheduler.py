from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    """One scheduler (on rank 0) for all ranks.

    With expert parallelism every rank runs attention for its own sequences and keeps
    their KV cache, so each rank has its own block pool and token budget. A sequence is
    pinned to a rank when it is first admitted (seq.ep_rank) and stays there. Every step
    is all-prefill or all-decode on every rank, because the MoE collectives need all
    ranks in the same forward pass. Without EP there is one rank and this is the
    original nano-vllm scheduler.
    """

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.num_ranks = config.expert_parallel_size
        self.block_managers = [BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
                               for _ in range(self.num_ranks)]
        self.rank_load = [0] * self.num_ranks        # sequences pinned to each rank
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    @property
    def block_manager(self) -> BlockManager:
        return self.block_managers[0]

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def _pick_rank(self, budget: list[int]) -> int:
        # Least-loaded rank keeps decode batches even; ties go to the most prefill budget.
        return min(range(self.num_ranks), key=lambda r: (self.rank_load[r], -budget[r]))

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        budget = [self.max_num_batched_tokens] * self.num_ranks
        num_seqs = [0] * self.num_ranks

        # prefill
        while self.waiting:
            seq = self.waiting[0]
            r = seq.ep_rank if seq.ep_rank >= 0 else self._pick_rank(budget)
            block_manager = self.block_managers[r]
            remaining = budget[r]
            if remaining == 0 or num_seqs[r] >= self.max_num_seqs:
                break
            if not seq.block_table:
                num_cached_blocks = block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and num_seqs[r]:  # only the first seq of a rank may be chunked
                break
            if not seq.block_table:
                block_manager.allocate(seq, num_cached_blocks)
                if seq.ep_rank < 0:
                    seq.ep_rank = r
                    self.rank_load[r] += 1
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            budget[r] -= seq.num_scheduled_tokens
            num_seqs[r] += 1
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        num_running = len(self.running)
        for _ in range(num_running):
            if not self.running:
                break
            seq = self.running.popleft()
            r = seq.ep_rank
            if num_seqs[r] >= self.max_num_seqs:
                self.running.append(seq)               # this rank is full this step
                continue
            block_manager = self.block_managers[r]
            while not block_manager.can_append(seq):
                victim = next((s for s in reversed(self.running) if s.ep_rank == r), None)
                if victim is not None:                 # preempt the newest sequence of the same rank
                    self.running.remove(victim)
                    self.preempt(victim)
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                block_manager.may_append(seq)
                num_seqs[r] += 1
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _release(self, seq: Sequence):
        self.block_managers[seq.ep_rank].deallocate(seq)
        self.rank_load[seq.ep_rank] -= 1
        seq.ep_rank = -1

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self._release(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_managers[seq.ep_rank].hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self._release(seq)
                self.running.remove(seq)
