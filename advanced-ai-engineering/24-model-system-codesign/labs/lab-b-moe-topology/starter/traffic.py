"""Bytes on each link for one MoE layer, and the time they take (Lesson 24.4). You write this file."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Traffic:
    """Copies of one hidden state, counted per device for the DISPATCH direction.

    Combine sends the same copies back, so its send counts are these receive counts.
    """
    inter_send: np.ndarray
    inter_recv: np.ndarray
    intra_send: np.ndarray
    intra_recv: np.ndarray


def imbalance(load: np.ndarray) -> float:
    """Gamma: the largest device load over the mean over ALL devices. 1.0 when there is no load."""
    raise NotImplementedError("HINT: an idle device still belongs to the collective.")


def count_copies(cluster, source: np.ndarray, serving: np.ndarray, dedup: bool) -> Traffic:
    """source: [tokens] device that owns each token. serving: [tokens, k] device per selected expert.

    dedup=False: one copy per selected expert, straight from source to serving device.
    dedup=True: for every OTHER node that serves the token, one copy crosses to a relay, the device
    on that node with the same local rank as the source. The relay then sends one copy per selected
    expert inside the node.
    In both cases experts on the source's own node get one intra-node copy each. A copy from a device to
    itself is free. Links are "inter" when source and target are on different nodes.
    """
    raise NotImplementedError("HINT: two experts on one remote node are one slow copy and two fast ones.")


def layer_seconds(cluster, traffic: Traffic, width: int, dispatch_bytes: float, combine_bytes: float) -> dict[str, float]:
    """{"inter": s, "intra": s} for dispatch plus combine of one layer, latency ignored.

    A link is full duplex, so a direction takes as long as the busier of send and receive. The slowest
    device sets the time of each tier. The two tiers run one after the other.
    """
    raise NotImplementedError("HINT: does the mean device finish the collective, or the last one?")


def screen_seconds(tokens: int, k: int, width: int, element_bytes: float, bytes_per_s: float,
                   gamma: float = 1.0) -> float:
    """The payload screen of Lesson 24.4 for one layer: every copy uses one link, alpha = 0.
    element_bytes is dispatch plus combine bytes per element."""
    raise NotImplementedError("HINT: bytes over bandwidth, times the imbalance.")


def threshold_bandwidth(tokens: int, k: int, width: int, element_bytes: float, layers: int,
                        compute_s: float, gamma: float = 1.0) -> float:
    """Bandwidth (bytes/s) at which the screen, summed over `layers`, equals compute_s."""
    raise NotImplementedError("HINT: solve the screen for the bandwidth. Use this for your prediction.")
