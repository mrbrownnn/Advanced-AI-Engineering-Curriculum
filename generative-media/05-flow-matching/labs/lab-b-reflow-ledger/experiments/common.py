"""Helper for the two Lab B experiments: training the base model and one reflow round."""
from bugged_pairs import PairBuffer
from flow import cfm_loss
from reflow import generate_pairs
from solvers import euler, time_grid
from toy import fit, independent_batches, rng, sample_data, sample_noise, sliced_w2

BATCH, BASE_STEPS, SAMPLES, NFES = 256, 2400, 8000, (1, 2, 4, 8, 32)
HELD_OUT = sample_data(SAMPLES, rng(900))
NOISE = sample_noise(SAMPLES, rng(500))


def train_base(seed):
    return fit(cfm_loss, independent_batches(BATCH, seed), BASE_STEPS, seed)


def reflow_round(teacher, pairs, generation_steps, train_steps, seed):
    """Continue from the teacher's weights, on pairs that the teacher generated."""
    z0, z1 = generate_pairs(teacher, sample_noise(pairs, rng(4000 + seed)), generation_steps)
    buffer = PairBuffer(z0, z1, BATCH, seed)
    return fit(cfm_loss, buffer.next_batch, train_steps, seed, start=teacher)


def curve(model):
    return {n: sliced_w2(euler(model, NOISE, time_grid(n))[-1], HELD_OUT) for n in NFES}
