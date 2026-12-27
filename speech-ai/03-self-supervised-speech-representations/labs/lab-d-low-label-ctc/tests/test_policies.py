import pytest
import torch
from finetune import Policy, reinit_top, set_trainable
from torch import nn
from toy_ctc import dataset, finetune, load_for_finetuning, score
from toyssl import LAYERS, PHONES, WIDTH, ToyEncoder, World


def trainable(policy, step):
    encoder, head = ToyEncoder(), nn.Linear(WIDTH, PHONES + 1)
    for p in [*encoder.parameters(), *head.parameters()]:
        p.requires_grad_(step % 2 == 0)       # the starting flags must not matter
    set_trainable(encoder, head, policy, step)
    assert all(p.requires_grad for p in head.parameters()), "HINT: the new head trains in every phase."
    flags = {}
    for name, p in encoder.named_parameters():
        flags.setdefault(name.split(".")[0], set()).add(p.requires_grad)
    assert all(len(v) == 1 for v in flags.values()), f"HINT: treat each part as a whole: {flags}"
    return {name for name, v in flags.items() if v == {True}}


def test_schedule_of_the_standard_policy():
    p = Policy("p", head_only_steps=5)
    assert trainable(p, 0) == set() and trainable(p, 4) == set(), "HINT: steps 0 to 4 are five head-only steps."
    assert trainable(p, 5) == {"position", "masked_spec_embed", "blocks"}, \
        "HINT: after the phase, everything trains except the convolutional front."


def test_schedule_without_freezing_or_phase():
    assert trainable(Policy("p", head_only_steps=0), 0) == {"position", "masked_spec_embed", "blocks"}, \
        "HINT: zero head-only steps means that the Transformer trains from step 0."
    p = Policy("p", head_only_steps=2, freeze_front=False)
    assert trainable(p, 1) == set(), "HINT: the head-only phase also holds for a front that trains later."
    assert "front" in trainable(p, 2), "HINT: this policy does not freeze the front."


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_reinit_replaces_only_the_top():
    encoder, _ = load_for_finetuning("toy-cluster")
    before, _ = load_for_finetuning("toy-cluster")
    reinit_top(encoder, 2, seed=7)
    changed = [i for i in range(LAYERS) if not same(encoder.blocks[i], before.blocks[i])]
    assert changed == [LAYERS - 2, LAYERS - 1], f"HINT: the top is next to the head. Changed blocks: {changed}"
    assert same(encoder.front, before.front) and same(encoder.position, before.position), "HINT: touch blocks only."
    assert not same(encoder.blocks[-1], encoder.blocks[-2]), "HINT: the new blocks must not be copies of each other."


def test_reinit_zero_is_a_no_op_and_seeding_is_local():
    encoder, _ = load_for_finetuning("toy-cluster")
    before, _ = load_for_finetuning("toy-cluster")
    reinit_top(encoder, 0, seed=1)
    assert same(encoder, before), "HINT: with k = 0, a slice like [-k:] is the whole list."
    torch.manual_seed(3)
    want = torch.rand(4)
    torch.manual_seed(3)
    reinit_top(encoder, 1, seed=1)
    assert torch.equal(torch.rand(4), want), "HINT: the caller's random state changed. Policies then see different data order."
    again, _ = load_for_finetuning("toy-cluster")
    reinit_top(again, 1, seed=1)
    assert same(again, encoder), "HINT: the same seed must give the same new blocks."


def test_training_respects_the_policy_and_learns():
    world = World()
    x, y = dataset(world, 12, 5)
    encoder, _ = load_for_finetuning("toy-cluster")
    before, _ = load_for_finetuning("toy-cluster")
    head = finetune(encoder, Policy("p", head_only_steps=10), x, y, seed=0, steps=60)["head"]
    assert same(encoder.front, before.front), "HINT: a frozen front must stay bit for bit identical."
    assert not same(encoder.blocks[0], before.blocks[0]), "HINT: the blocks train after the first phase."
    error = sum(score(encoder, head, x, y)) / sum(len(t) for t in y)
    assert error < 0.8, f"HINT: 60 steps should fit part of 12 utterances. Training error rate {error:.2f}"
