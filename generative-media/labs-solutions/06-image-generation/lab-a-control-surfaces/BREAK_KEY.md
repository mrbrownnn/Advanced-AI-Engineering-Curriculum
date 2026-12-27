# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. Lab A has no planted bug (Lab B has one). All numbers are from the reference
run: 4 prompts x 5 seeds, 30 DDIM steps, the same noise in every setting.

## Cost questions

E / F per image: 60/30, 60/60, 30/30, 42/30, 36/18, and 26/18. In the last row the loop starts at index 12, so only
indices 12-19 (8 steps) are guided. Recorded calls match in every setting.

## Guidance

| w | Noisy captions: alignment, right shape, diversity, saturated | Clean captions: the same |
|---|---|---|
| 1 | 61.1, 0.75, 1.70, 0.011 | 82.3, 1.00, 1.48, 0.012 |
| 3 | 79.8, 1.00, 1.54, 0.020 | 81.7, 1.00, 1.35, 0.019 |
| 5 | 78.1, 1.00, 1.56, 0.033 | 80.1, 1.00, 1.37, 0.044 |
| 7.5 | 76.5, 1.00, 1.58, 0.060 | 77.0, 1.00, 1.39, 0.088 |
| 12 | 74.3, 1.00, 1.74, 0.118 | 74.0, 1.00, 1.54, 0.182 |

**Hypothesis: partly held.**

- "Alignment rises, then flattens": held only for the noisy-caption model, and it falls slowly after w = 3 instead of
  staying flat. For the clean-caption model there is nothing to repair, and alignment only falls. The 30% caption noise
  is an assumption of this lab. It decides whether guidance has something to fix.
- "Diversity falls": true from w = 1 to 3 in both models, then false. It rises again at large w, because saturated,
  off-distribution images are also far apart in feature space. A diversity number needs a quality check next to it.
  With 5 seeds per prompt the small differences between w = 3 and 7.5 should not be interpreted.
- Guidance on indices 8-19 only: alignment 80.2 and saturation 0.018 with E = 42, against 78.1 and 0.033 with E = 60.
  The alignment difference is within its uncertainty.

## Break cases

1. Negative prompt at w = 1: pixel change exactly 0, and E stays 30. At w = 5 the mean change is 0.101.
2. Strength (prompt and init image disagree):

| Strength | Alignment | Right shape | Change when the init image is swapped |
|---|---|---|---|
| 0.3 | 37.2 | 0.45 | 0.247 |
| 0.6 | 72.0 | 0.90 | 0.134 |
| 0.9 | 78.6 | 1.00 | 0.041 |
| 1.0 | 78.3 | 1.00 | 0.025 |

   At strength 1.0 the init image still matters a little. All steps run, but the loop starts from
   sqrt(ABAR[999]) = 0.068 times the init image plus noise, not from pure noise. "Strength 1.0 ignores the init image"
   is an approximation. It would be exact only for a schedule that ends at zero signal.
3. Wrong resolution: the 8x8 map raises ValueError. Resized to 16x16 it runs, and edge F1 against the true map falls
   from 0.92 to 0.67, alignment from 80.2 to 69.0. No error appears. Only the metrics show it.

## Control scale (w = 3, edge F1 with tol = 0)

| Scale | Map agrees: edge F1, alignment | Map conflicts: edge F1, alignment, right shape |
|---|---|---|
| 0 | 0.42, 79.8 | 0.41, 79.8, 1.00 |
| 0.25 | 0.59, 80.6 | 0.52, 81.3, 1.00 |
| 0.5 | 0.75, 81.3 | 0.61, 78.2, 0.95 |
| 1.0 | 0.92, 80.2 | 0.77, 57.0, 0.70 |
| 1.5 | 0.96, 79.6 | 0.86, 30.9, 0.35 |

**Hypothesis:** edge agreement rises in both cases. Alignment falls only when the map conflicts with the prompt. With a
map that agrees, the change is within the noise. The fall is therefore caused by the conflict, not by the scale alone.

- Scale 0 reproduces the base model with a largest pixel difference of 0.
- Edge F1 at scale 0 is 0.4, not 0, because all shapes sit near the center. With tol = 1 it would be above 0.8, which
  is why the experiment uses tol = 0. A learner who reports F1 without this baseline overstates the control.
- Standard errors of alignment are 1 to 2 where all shapes are right, and 4 to 9 where they are mixed.
