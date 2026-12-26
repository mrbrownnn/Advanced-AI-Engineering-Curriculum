"""Provided. Candidates, SLOs and request streams. Device numbers and prices are ASSUMED INPUTS."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GIB = 2**30


@dataclass(frozen=True)
class Candidate:
    name: str
    gpus: int
    weight_bytes: int                # stored
    kv_bytes_per_token: int
    matmul_flops_per_token: float
    context_flops_per_token: float   # per retained token, per generated token
    flops_per_s: float               # attainable, whole replica
    hbm_bytes_per_s: float           # attainable, whole replica
    price_per_hour: float
    network_bytes_per_token: float = 0.0   # all-to-all payload of one token, all layers
    network_bytes_per_s: float = 0.0       # per GPU
    gamma: float = 1.0                     # receiver imbalance
    expert_weight_bytes: int = 0           # part of weight_bytes held by routed experts
    expert_share: float = 0.0              # chance that one token calls a given expert
    usable_gib_per_gpu: float = 68         # for weights plus KV

    @property
    def kv_pool_bytes(self) -> int:
        return int(self.gpus * self.usable_gib_per_gpu * GIB) - self.weight_bytes

    def weight_read_bytes(self, tokens: int) -> float:
        """Weights read by one step that runs `tokens` tokens. An expert nobody calls is not read.
        Above about 150 tokens this is within 1% of weight_bytes."""
        untouched = (1 - self.expert_share) ** tokens if self.expert_share else 0.0
        return self.weight_bytes - self.expert_weight_bytes * untouched


# Weights, KV and FLOPs: Lab A, README Lessons 24.1 and 24.2.
GQA = Candidate("gqa", 8, 145_412_407_296, 327_680, 2 * 71_458_357_248, 4 * 8192 * 80, 6.4e15, 24e12, 24.0)
# K and V projections widen: 9,395,240,960 more matmul parameters.
MHA = Candidate("mha", 8, 164_205_182_976, 2_621_440, 2 * 80_853_598_208, 4 * 8192 * 80, 6.4e15, 24e12, 24.0)
# DeepSeek-V3 manifest on 16 GPUs in two nodes. Matmul parameters: attention, dense layers, 9 experts in
# each of 58 layers, LM head. Context FLOPs assume that every head scores and sums the 576-wide latent.
# As in the Lesson 24.4 screen, every token pays the slow link for 9 experts, 3 bytes per element.
MOE = Candidate("moe", 16, 688_574_839_360, 70_272,
                2 * (61 * 187_107_328 + 3 * 3 * 7168 * 18_432 + 22_988_980_224 + 129_280 * 7168),
                4 * 128 * 576 * 61, 12.8e15, 48e12, 48.0,
                network_bytes_per_token=58 * 9 * 7168 * 3, network_bytes_per_s=60e9, gamma=1.3,
                expert_weight_bytes=653_908_770_816, expert_share=8 / 256)

SCHEDULER_CAP = 128
# README section 08. Each class needs at least 95% of its requests inside both limits.
SLOS = {"chat": {"ttft_s": 0.8, "tpot_s": 0.040}, "documents": {"ttft_s": 6.0, "tpot_s": 0.060}}


@dataclass(frozen=True)
class Request:
    kind: str
    arrival_s: float
    prompt: int
    output: int


def _lognormal(rng, mean, sigma, n):
    return np.maximum(1, np.rint(rng.lognormal(np.log(mean) - sigma**2 / 2, sigma, n))).astype(int)


def mixed_stream(rate: float, seconds: float, seed: int, document_share: float = 0.3) -> list[Request]:
    """Open-loop Poisson. Means follow README section 08; output lengths are this lab's choice.

    One seed gives the same requests to every candidate at one rate."""
    rng = np.random.default_rng((seed, round(rate * 1000)))
    n = rng.poisson(rate * seconds)
    arrivals = np.sort(rng.uniform(0, seconds, n))
    document = rng.random(n) < document_share
    prompt = np.where(document, _lognormal(rng, 13_200, 0.5, n), _lognormal(rng, 2_100, 0.8, n))
    output = _lognormal(rng, 300, 0.6, n)
    return [Request("documents" if d else "chat", float(t), int(p), int(o))
            for d, t, p, o in zip(document, arrivals, prompt, output)]


def fixed_stream(rate: float, seconds: float, seed: int, context: int = 8192) -> list[Request]:
    """Lesson 24.3 shape: every sequence retains `context` tokens on average while it decodes."""
    arrivals = np.random.default_rng((seed, 7)).exponential(1 / rate, int(rate * seconds * 1.2)).cumsum()
    return [Request("chat", float(t), context - 256, 512) for t in arrivals if t < seconds]
