# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. The pipeline is simulated. None of these numbers
describes a pyannote release.

## Planted bug

`starter/bugged_long_file.py` calls `score` on each block, and `score` then finds a new best label
mapping *for that block*. DER is defined with one mapping for the whole file. A speaker who is called
"0" in the first minutes and "1" later is an identity error. With a mapping per block it is
forgiven. Miss, false alarm, and total do not depend on the mapping, so they stay right.

| Case | Confusion, block scorer | Confusion, whole file |
|---|---|---|
| test case "drift", blocks of 30 s (seconds) | 0.0 | 106.2 |
| experiment, V1 + V2 clustering (share) | 0.124 | 0.138 |
| experiment, V1 / V1 + V2 segmentation / V1 + V2 embedding | 0.010 / 0.005 / 0.009 | the same |

The error is one-sided: the block scorer can only flatter. It is invisible on systems with stable
labels, so a comparison on a good system passes. Shortest route: score one output with two block
lengths; the answer must not depend on them. Fix: compute `best_mapping` once over the full UEM with the same
options, and pass it to every block.

## Scoring matrix (12 simulated meetings, 2020 reference boundaries)

DER, with confusion in brackets:

| System | Collar 0, overlap | Collar 0, skipped | Collar 0.5, overlap | Collar 0.5, skipped |
|---|---|---|---|---|
| V1 | 0.111 (0.010) | 0.091 (0.010) | 0.018 (0.003) | 0.008 (0.002) |
| V2 | 0.048 (0.006) | 0.034 (0.005) | 0.008 (0.003) | 0.003 (0.002) |
| V1 + V2 segmentation | 0.047 (0.005) | 0.034 (0.005) | 0.008 (0.002) | 0.003 (0.002) |
| V1 + V2 embedding | 0.110 (0.009) | 0.090 (0.009) | 0.018 (0.002) | 0.008 (0.002) |
| V1 + V2 clustering | 0.241 (0.138) | 0.227 (0.148) | 0.156 (0.138) | 0.147 (0.141) |

**Hypothesis: did not hold for V1 against V2.** V2 wins under all four settings, and confusion does
not rise. Two other pairs do show confusion moving against DER, but by about 0.001 or less, which is
no practical effect. The order is also partly an input: V2 was assumed better in two stages. The run
shows other things:

- The convention changes the *size* of the gap by a factor of about ten: 0.062 with no collar
  (95% interval over meetings 0.055 to 0.069), 0.005 with a 0.5 s collar and overlap skipped.
  V1's errors sit at the boundaries, and the collar deletes them.
- The two conventions reach further than the release. V1 with a collar (0.018) looks better than V2
  without one (0.048). That is Incident 07.1 with the roles reversed.
- The same printed collar of 0.25 gives V1 0.053 under pyannote semantics and 0.018 under md-eval semantics.
  pyannote 0.5 and md-eval 0.25 agree exactly here, since one scorer computes both. The real test needs both tools.

## The swap that fails

V2's clustering on V1's embeddings gives confusion 0.138, against 0.010 and 0.006 for the two complete
versions, and 1.1 speakers too few. `fa` and the threshold were tuned with V2's cleaner embeddings
(per-frame noise 0.9 against 1.1). This is the warning in Lesson 7.4: such values do not transfer
between embedding models. The better component is worse in the wrong company.

## DER against the quiet speaker

V2 has DER 0.048, JER 0.111, and still loses 31% of the quietest speaker's time (V1: 0.111, 0.178,
34%). DER improved by more than half, the quiet speaker by 3 points. Quiet speakers have short turns,
so boundary errors take a larger share of them. JER shows part of this, a per-speaker number all of it.

## Trace

V1, first meeting: segmentation (291, 100, 3), count (3000,), embeddings (579, 24), clustering (579,),
reconstruction (3000, 2). The formula gives floor((300 - 10) / 1) + 1 = 291 chunks, and at most
873 embeddings. The clustering threshold of each version was chosen on 12 other meetings.
