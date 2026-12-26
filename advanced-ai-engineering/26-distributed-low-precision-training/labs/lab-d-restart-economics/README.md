# LAB D — Source Trace and Restart Economics

**Hardware**: CPU (failure and storage simulation, restore drill) plus a TRACE part (static source reading)
**Effort**: 3h, plus 1.5h for the source trace

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 26.1, 26.5-26.6).

## Situation

Operations reports "checkpoint complete" every 20 minutes. After an outage, the newest two
checkpoints do not restore. You will work out how often to checkpoint, build the queue between
"staged" and "durable", and write the code that finds a checkpoint you can trust. Then you will
read the pinned sources for the same ideas.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/economics.py`: the waste formula, the best interval, an MTBF fit from a log, a test for
   bursts, and an interval that respects the upload time.
2. `starter/uploads.py`: the upload queue, with backpressure, failed uploads, and crashes.
3. `starter/restore.py`: find the newest checkpoint that passes every check.

Provided, read them: `cluster.py` (failure logs and a **simulated** job; its assumptions are at the
top) and `disk.py` (a directory of real files, with faults you can switch on).

`waste()` is per unit of useful time. The experiment reports waste as a share of elapsed time.
Convert with W / (1 + W) before you compare them.

## BREAK

1. Planted bug: `starter/bugged_store.py` writes the checkpoints. It survives a kill at any point,
   and it round-trips correctly. Some checkpoints it writes pass every check and are still wrong.
   Write `restore.py` first, then find the fault with `disk.py`, and fix the store in place.
   `test_a_flipped_byte_during_the_save` stays red until you do.
2. Slow the storage down (upload 45 min, interval 20 min). What happens to the restore point with an
   open queue, and with one snapshot in flight?
3. Use the bursty failures. Which assumption of the formula is broken, and does the fitted interval
   still win?
4. Run the drill. After each fault, does the run end in the same state as a run that never failed?

## Source trace (static reading, 1.5h)

The questions are in `report.md`. Use only these pins:

- `pytorch/pytorch` at `38cca96300da024842405ecefa081e4761254922`:
  `torch/distributed/fsdp/_fully_shard/_fully_shard.py`,
  `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py`,
  `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py`,
  `torch/distributed/checkpoint/state_dict_saver.py`
- `NVIDIA/TransformerEngine` at `ef2bf753080c088aa3fb3f1adb3d49713272c67a`:
  `transformer_engine/common/recipe/__init__.py`,
  `transformer_engine/common/recipe/delayed_scaling.cu`,
  `transformer_engine/common/recipe/fp8_block_scaling.cu`

Open a raw file as `https://raw.githubusercontent.com/<repo>/<commit>/<path>`. Mark anything you did
not read as `TODO_VERIFY`. Reading a configuration does not prove hardware support or accuracy.

## Coverage of the spec

| §06 item | Here | Left for a real system |
|---|---|---|
| Failure process, interval, stall, upload time, uploads that fail, snapshots in flight | simulated | your interruption log and storage |
| Restart time | constant 600 s; change `Job.restart` | measured detection, allocation, and restore |
| Memory and I/O interference | queue depth, and an assumed slowdown per snapshot | measured |
| Kill, corruption, restore drill | real files, tiny state, one process | distributed state, storage worker |
| Correlated failures | bursts in time | a rack outage that also hits storage |
| FSDP2, Transformer Engine, `async_save` | source questions | an executed run |

## Run

```bash
cd 26-distributed-low-precision-training/labs/lab-d-restart-economics
python -m pytest tests -q
python experiments/run_policies.py    # fitted and copied intervals, two failure processes
python experiments/run_drill.py       # restore after five faults
```

## Submit

`report.md` with the trace answers, your `starter/` with the repaired store, and the `results/`
directories you cite.
