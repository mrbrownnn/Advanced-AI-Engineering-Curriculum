# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted code bug (Lab D has
it). Its BREAK is the set of consistency illusions below.

## Reference run (toy sampler, 1,500 questions per split, m = 10, simulation)

Costs: gain 1, harm 4, fallback 0.3, fallback success 0.9, failed fallback 1.0. The queue
takes at most half of the traffic. Delivering everything has utility -0.377 at accuracy 0.725.

| signal | AUROC | calls | coverage | risk | utility | rejected (model was right) |
|---|---|---|---|---|---|---|
| likelihood | 0.428 | 1 | 0.983 | 0.273 | -0.367 | 25 (15) |
| P(True) | 0.587 | 2 | 0.627 | 0.231 | **-0.245** | 559 (363) |
| entropy, surface judge | 0.402 | 11 | 0.983 | 0.276 | -0.380 | 25 (19) |
| entropy, loose judge | 0.574 | 11 | 0.748 | 0.244 | -0.266 | 378 (239) |
| entropy, semantic judge | 0.535 | 11 | 0.694 | 0.254 | -0.308 | 459 (310) |
| entropy, audited clusters | 0.561 | 11 | 0.729 | 0.244 | -0.270 | 407 (261) |

Judge errors in pairs of samples: surface 11,196 splits; semantic 1,242 splits; loose 2,649
merges. No judge makes both kinds of error here.

## Did the hypothesis hold?

Yes, with a warning. On `paraphrase` questions mean entropy falls from 1.772 to 0.564 nats.
That direction could not have failed: `semantic` only merges `surface` clusters, and merging
cannot raise entropy. The part that could have failed is ranking. Inside `paraphrase` the
AUROC rises only from 0.728 to 0.769. Wording noise adds a similar amount of entropy to
every paraphrase question, so it mostly shifts the slice as a block. The larger benefit
appears when one threshold must serve all kinds: overall AUROC goes from 0.402 to 0.535.

The second half held too: every `misconception` answer was accepted (153 of 153, all wrong).

## Expected answers

- **More samples do not help with misconceptions.** Their accept rate is 0.84 at m = 2 and
  1.00 at m = 10 and m = 20. Samples from one belief repeat that belief. Only evidence
  from outside the model can catch them.
- **Loose judge.** It repairs `alias` (H 0.869 -> 0.574) and destroys `near_miss`: entropy
  is 0 for all of them, AUROC is 0.5, and all 17 wrong answers are accepted. Its overall
  AUROC and utility are the best of the entropy signals, so the overall numbers hide this.
  Only the audit and the per-kind table show it.
- **Overall AUROC below 0.5** for likelihood is caused by the mix. Inside each kind that
  has right and wrong answers it is 0.85 or more. Confident misconceptions and unlucky
  wordings of right answers pull the pooled number down.
- **Best operating point here** is P(True), with 2 calls. It wins on this mix because
  sampling adds cost and still accepts misconceptions. P(True) accepts 142 of 153 of them,
  so it does not solve that problem either. P(True) is simulated, so this ranking says
  nothing about real models.
- **False rejects on `multi`:** the semantic judge rejects 118 right answers. High entropy
  over several valid answers is not an error signal. Detect the question type, or return
  the set of answers.
- **Selection split.** With the semantic judge, m = 5 gives lower test utility (-0.423) than
  delivering everything (-0.377). A threshold can fail to transfer. This is one seed;
  repeat over seeds before you rank sample counts.
- **Fallback success 0.5:** every threshold moves toward more delivery. The semantic judge
  (-0.392) is then worse than always delivering (-0.377). P(True) (-0.336), loose (-0.342)
  and audited (-0.344) are still better.
