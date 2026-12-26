# Module 25 — Pretraining Dynamics & Scaling

## 00 Why This Module Exists

A pretraining run is decided before it starts.

- Model size, token count, learning rate, schedule, parametrization, and data mixture are committed on the basis of a forecast from small proxy runs.
- The expensive run then either confirms the forecast or exposes it.
- This module teaches how to make that forecast, how to state the conditions under which it is invalid, and how to keep the run stable long enough to test it.

```mermaid
flowchart TD
    IN["<b>Inputs</b><br/>compute budget C · unique tokens U · inference demand"]
    S1["<b>1. Proxy sweep</b><br/>width/depth · LR · mixture<br/>matched schedules · total-param accounting · seeds"]
    S2["<b>2. Fit</b><br/>L(N,D) · mixing law · LR optimum vs width"]
    P2["prediction + interval + invalidating conditions"]
    S3["<b>3. Target config</b><br/>N, D · parametrization (SP/muP) · schedule (cosine/WSD) · mixture<br/>stability stack: QK-norm · z-loss · epsilon · warmup · skip/rollback"]
    S4["<b>4. Monitored run</b><br/>loss · grad norm · max attention logit · log Z · LR · spikes"]

    subgraph FIN["<b>5. Finish</b>"]
        direction LR
        F1["decay / cooldown"] --> F2["checkpoint average / soup"] --> F3["held-out loss vs forecast"] --> F4["post-training (Module 19)"]
    end

    IN --> S1 --> S2 --> S3 --> S4 --> FIN
    S2 --> P2
```

- `C`: compute budget (FLOPs); `U`: unique tokens; `N`: parameters; `D`: training tokens; `L(N,D)`: loss model; `LR`: learning rate; `SP`/`muP`: standard / Maximal Update parametrization; `WSD`: warmup-stable-decay; `log Z`: log partition function of output logits.

Prior modules:
- Module 00: experimental units, confidence intervals, and falsification (Lessons 0.3, 0.5, 0.7).
- Module 01: softmax and logits (Lesson 1.2), attention scores (Lesson 1.3), RMSNorm (Lesson 1.5), parameter and FLOP accounting (Lesson 1.6).
- Module 08: data lineage and deduplication (Lessons 8.1, 8.4).
- Module 19: Adam model states (Lesson 19.2).

This module owns compute-optimal allocation, scaling-law fitting and its failure, parametrization and hyperparameter transfer, loss-spike and logit-growth instabilities, learning-rate schedules, data-mixture optimization, and checkpoint averaging.

Owned elsewhere:
- Fine-tuning and adaptation: Module 19.
- Data lineage, deduplication, and contamination mechanics: Module 08.
- Distributed training memory, sharding, parallelism, and FP8 training: Module 26 (cross-referenced only).

**Research cutoff:** 2026-09-30. Sources were opened on 2026-10-12; claims about later work are not made.

**Module Orientation**
- **Engineering Problem**: Predict a large run's loss and good hyperparameters from small proxies, state when the prediction is invalid, and keep the run stable enough to test it.
- **What You Will Do**:
  - Derive compute-optimal allocations under competing published fits.
  - Fit and stress a scaling law on proxy runs.
  - Implement muP and show learning-rate drift under standard parametrization.
  - Induce and fix attention-logit and output-logit instabilities.
  - Trace z-loss, skip-step, and schedule code at a pinned OLMo-core commit.
  - Compare cosine and warmup-stable-decay schedules.
  - Optimize a data mixture on proxies and test whether it transfers.
  - Average checkpoints.
- **Environment**: Python 3.10+, NumPy/SciPy, PyTorch.
  - Hardware tiers: `CPU`, `COLAB-GPU` (one free/low-tier Colab GPU), and `TRACE` (pinned source or published-log replay). No local GPU is assumed.
  - Models are tiny decoders (≤ ~50M parameters) on public text.
- **Evidence Rule**: Keep source observations (**O**), explicit derivations (**D**), and measurement-dependent hypotheses (**H**) separate. Author-reported results are labeled as such. All numbers in worked examples are synthetic or recomputed from cited fits and are labeled.
- **If You Only Have One Week**: Lessons 25.1, 25.2, 25.4 — they allocate compute, fit a scaling law and state when it fails, and keep the run stable enough to test it; μP, schedules, and data mixtures build on those three.

## 01 Baseline Assumptions

- Module 00: claims and estimands, experimental units and pairing, confidence intervals, and falsification (Lessons 0.1, 0.3, 0.5, 0.7).
- Module 01: softmax and logits (Lesson 1.2), attention scores (Lesson 1.3), RMSNorm numerics (Lesson 1.5), and the FMA-as-two parameter/FLOP convention (Lesson 1.6). The $6ND$ training rule is taught here (Lesson 25.1), not assumed.
- Module 02: honest timing and profiling, used only to report throughput in labs.
- Module 08: data lineage, deduplication, and contamination (Lessons 8.1, 8.4). Mixture weighting and repetition scaling are taught here.
- Module 19: model states under mixed-precision Adam (Lesson 19.2). Adam's epsilon and per-layer learning rates are taught here in Lessons 25.3–25.4.
- Not assumed: scaling-law functional forms, μP, training-stability mechanisms, schedule design, and mixture optimization. All are taught on first use.

## 02 Target Mastery

```yaml
depth_contract:
  conceptual: REQUIRED
  mechanistic: REQUIRED
  mathematical: REQUIRED
  quantitative: REQUIRED
  implementation: REQUIRED
  source_code: REQUIRED
  instrumentation: REQUIRED
  experimental: REQUIRED
  statistical: REQUIRED
  production_reasoning: REQUIRED
  failure_analysis: REQUIRED
  falsification: REQUIRED
  security: NOT_APPLICABLE
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: REQUIRED

estimated_effort:
  instruction: 5h        # 6 lessons x 50m
  guided_practice: 2.5h  # 6 lessons x 25m
  labs: 13h              # LAB A 3h + LAB B 3.5h + LAB C 3.5h + LAB D 3h
  assessment: 3h
  source_trace: 1.5h     # counted once; shared by Lessons 25.4-25.5 and LAB C
  total: 25h
```

The learner must:
- allocate compute with a stated loss model and explain why published allocations disagree;
- fit a scaling law on proxies, forecast a held-out run with an interval, and name the changes that would void the forecast;
- implement μP and show when standard parametrization fails to transfer a learning rate;
- induce and diagnose logit-growth instabilities, and trace their mitigations in pinned source;
- choose a schedule with its budget consequences;
- optimize a mixture while testing whether it transfers across scale;
- average checkpoints with a stated same-basin assumption.

---

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    subgraph PLAN["Plan (Lessons 25.1–25.2)"]
        direction TB
        K1["<b>Compute accounting</b><br/>6ND · parameter counting"]
        K2["<b>Loss model</b><br/>E + A/N^α + B/D^β"]
        K3["<b>Compute-optimal allocation</b><br/>confounds: schedule · warmup · counting · optimizer tuning<br/>+ inference demand"]
        K4["<b>Forecast validity</b><br/>irreducible term · seeds · number of runs<br/>repetition · downstream metrics"]
        K1 --> K2 --> K3 --> K4
    end
    subgraph RUN["Run (Lessons 25.3–25.6)"]
        direction TB
        K5["<b>Parametrization</b><br/>SP · μP · depth transfer"]
        K6["<b>Stability</b><br/>attention-logit growth · output-logit drift · epsilon · spikes<br/>QK-norm · z-loss · soft-cap · skip/rollback"]
        K7["<b>Schedule</b><br/>cosine vs WSD · cooldown · decay floor"]
        K8["<b>Mixture and averaging</b><br/>proxy mixture search · transfer risk<br/>checkpoint averaging · souping"]
        K5 --> K6 --> K7 --> K8
    end
    K4 --> K5
```

- Each step enables the next:
  - Parametrization makes proxy hyperparameters mean something at scale.
  - Stability keeps the run alive.
  - Schedule makes checkpoints and budgets comparable.
- Symbols: `N` parameters, `D` training tokens, `E` irreducible loss, `A, B, α, β` fitted constants (Lesson 25.1); `SP`/`μP` standard / Maximal Update parametrization; `WSD` warmup-stable-decay.
- Cross-cutting risks: confounded fits, invariants silently changed between proxy and target, and rankings inside seed noise.

## 04 Lessons

### Lesson 25.1 — Compute Accounting and Compute-Optimal Allocation

**Engineering Question:**
Given a FLOP budget, how many parameters and how many tokens, and why did the field publish two different answers?

**Concepts & Definitions:**
- **Training compute**: Kaplan et al. estimate non-embedding training compute as $C \approx 6N$ FLOPs per token, i.e. $C\approx 6ND$ (**O**, CLM-001).
  - $N$ excludes vocabulary and positional embeddings.
  - The 6 is $2$ (forward, FMA-as-two from Module 01, Lesson 1.6) $\times 3$ (backward ≈ twice forward).
  - It omits the context-dependent attention term.
  - *Where*:
    - $C$: total training FLOPs
    - $N$: (non-embedding) parameter count
    - $D$: training tokens processed (not unique tokens)
  - *Step-by-step*:
    - Forward: each parameter takes part in one multiply-add per token, i.e. $2$ FLOPs, so $\approx 2N$ per token.
    - Backward: gradients with respect to both activations and weights, about twice the forward work, $\approx 4N$.
    - Forward + backward: $2N + 4N = 6N$ per token; times $D$ tokens gives $C\approx 6ND$.
  - *Example*:
    - $N=10^9$, $D=2\times10^{10}$: $C\approx 6\times10^9\times2\times10^{10}=1.2\times10^{20}$ FLOPs.
    - Conversely, $D = C/(6N)$: at fixed $C$, doubling $N$ halves $D$.
- **Compute-optimal allocation**: the $(N, D)$ that minimizes final loss at fixed $C$. It is defined only relative to a loss model and a training procedure.
- **Kaplan allocation** (**O**, CLM-002); classified LEGACY as an allocation rule:
  - $N_{opt}\propto C^{0.73}$, $D\propto C^{0.27}$, with large models stopped well short of convergence.
  - All their runs used a fixed $2.5\times10^5$ steps with cosine decay to zero.
- **Chinchilla allocation** (**O**, CLM-003):
  - Three methods give $a = 0.50, 0.49, 0.46$ and $b = 0.50, 0.51, 0.54$.
  - Parametric fit: $L(N,D) = E + A/N^\alpha + B/D^\beta$ with $E=1.69$, $A=406.4$, $B=410.7$, $\alpha=0.34$, $\beta=0.28$.
  - Chinchilla (70B, 1.4T tokens) used the same FLOPs as Gopher.
  - *Where*:
    - $L$: final pretraining loss (cross-entropy per token)
    - $E$: irreducible loss (what an infinite model on infinite data would still pay)
    - $A/N^\alpha$: penalty for finite model size; $B/D^\beta$: penalty for finite data (in this module $B$ always means this fitted coefficient, not batch size)
    - $\alpha,\beta>0$: how fast each penalty shrinks
    - $a$, $b$: exponents in $N_{opt}\propto C^a$, $D_{opt}\propto C^b$; since $C\propto ND$, $a+b=1$ (e.g. $0.46+0.54$)
  - *Reading exponents*:
    - $a=0.50$: 10× more compute buys $10^{0.5}\approx3.16$× more parameters and $3.16$× more tokens.
    - Kaplan's $a=0.73$ instead puts $10^{0.73}\approx5.4$× into parameters and only $10^{0.27}\approx1.9$× into tokens.
  - *Cross-entropy and perplexity*:
    - Per-token loss is $-\log p(\text{next token})$ averaged over tokens.
    - Perplexity is $e^{L}$ when $L$ is in nats.
    - E.g. $L=2.33$ corresponds to perplexity $e^{2.33}\approx10.3$: the model is as uncertain as a uniform choice among ~10 tokens.
- **Why they disagree** (several confounds, none sufficient alone):
  - Hoffmann et al. (**O**, CLM-004):
    - A fixed token count and schedule across model sizes makes intermediate losses overestimates.
    - A cosine cycle overshooting the run by more than 25% noticeably degrades performance.
  - Pearce and Song: counting non-embedding parameters at small scale gives a local exponent of 0.74–0.78 (**O**, CLM-006).
  - Porian et al. (**O**, CLM-007):
    - Confounds: last-layer FLOPs, warmup duration, and scale-dependent optimizer tuning.
    - Correcting them moved their exponent from ≈0.86 to ≈0.50.
    - They report careful LR decay was *not* essential in their reproduction.
  - Besiroglu et al. (**O**, CLM-005):
    - The Chinchilla Approach-3 fit itself had procedural errors.
    - Their refit: $E=1.8172$, $A=482.01$, $B=2085.43$, $\alpha=0.3478$, $\beta=0.3658$, about 20 tokens per parameter.
- **Inference-aware allocation** (**O**, CLM-010):
  - Add $2N$ FLOPs per inference token to the objective (forward pass only, so $2N$ rather than $6N$).
  - This favors smaller models trained longer when inference demand is large (~1B requests).
  - Sardana et al. report one case of a 16B model on 3.35T tokens replacing a 30B-Chinchilla-quality model at 17% lower cost.

**Mechanism Explanation:**
At fixed $C$, a larger $N$ lowers the $A/N^\alpha$ term but forces fewer tokens, which raises $B/D^\beta$. The optimum balances the marginal gains, which is why the exponents depend only on $\alpha$ and $\beta$.

Anything that biases the measured loss at a given $(N,D)$ biases $\alpha$ and $\beta$, and therefore the allocation:
- A schedule not decayed at the measured checkpoint inflates loss for short runs of large models.
- Excluding embeddings changes $N$ most at small scale.
- Untuned small models look worse than they are.

The allocation is a property of the measurement procedure as much as of the model.

```mermaid
flowchart LR
    CF["confound<br/>undecayed schedule · embedding counting · untuned small models"] --> ML["biased measured loss<br/>at each (N, D)"]
    ML --> EX["biased fitted α, β"]
    EX --> AL["biased exponent a = β/(α+β)<br/>→ biased allocation"]
```

- `α`, `β`: fitted decay exponents of the model-size and data penalties; `a`: allocation exponent in N_opt ∝ C^a.

**Quantitative Model / Derivation (D, CLM-008):**
Minimize $E + AN^{-\alpha} + B(C/6N)^{-\beta}$ over $N$:
$$N_{opt}=G\left(\tfrac{C}{6}\right)^{a},\quad D_{opt}=G^{-1}\left(\tfrac{C}{6}\right)^{b},\quad G=\left(\tfrac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}},\quad a=\tfrac{\beta}{\alpha+\beta},\ b=\tfrac{\alpha}{\alpha+\beta}.$$

where:
- $N_{opt}$ — compute-optimal parameter count (parameters).
- $D_{opt}$ — compute-optimal training tokens (tokens).
- $C$ — training compute (FLOPs); $C/6$ is in token-parameters.
- $G$ — constant set by the fit, using the parameter/token counting convention above.
- $E, A, B, \alpha, \beta$ — fitted loss-model constants defined above.
- $a, b$ — allocation exponents, $a+b=1$.

Assumptions: $C=6ND$ exactly; single epoch over unique data; the fitted form holds at target scale.

*Step-by-step (substitution):*
1. Fix $C$ and eliminate $D$ with $D=C/(6N)$: $L(N)=E+AN^{-\alpha}+B\left(\tfrac{C}{6}\right)^{-\beta}N^{\beta}$.
2. Set $dL/dN=0$: $-\alpha AN^{-\alpha-1}+\beta B\left(\tfrac{C}{6}\right)^{-\beta}N^{\beta-1}=0$.
3. Multiply by $N$: $\alpha AN^{-\alpha}=\beta B\left(\tfrac{C}{6}\right)^{-\beta}N^{\beta}=\beta B D^{-\beta}$. At the optimum, the marginal gain from a bit more $N$ equals the marginal loss from the matching cut in $D$.
4. Solve for $N$: $N^{\alpha+\beta}=\tfrac{\alpha A}{\beta B}\left(\tfrac{C}{6}\right)^{\beta}$, so $N_{opt}=G\,(C/6)^{\beta/(\alpha+\beta)}$ with $G$ as above.
5. Then $D_{opt}=(C/6)/N_{opt}=G^{-1}(C/6)^{1-a}=G^{-1}(C/6)^{b}$, since $1-a=\alpha/(\alpha+\beta)=b$.

So $a$ depends only on $\alpha,\beta$; $A$ and $B$ only shift the constant $G$. Tokens per parameter at the optimum is $D_{opt}/N_{opt}=G^{-2}(C/6)^{b-a}$, which is constant in $C$ only when $\alpha=\beta$.

**Worked Example (recomputed from published fits; $C=10^{21}$ FLOPs):**
1. $C/6 = 1.667\times10^{20}$ token-parameters.
2. *Hoffmann (rounded)*: $N\approx1.82\times10^9$, $D\approx9.1\times10^{10}$, ≈50 tokens/parameter, predicted $L\approx2.33$.
   - $a = 0.28/0.62 = 0.4516$.
   - $G=(0.34\cdot406.4/(0.28\cdot410.7))^{1/0.62}\approx1.345$.
   - $N=1.345\times(1.667\times10^{20})^{0.4516}\approx1.82\times10^9$.
   - $D=(1.667\times10^{20})/N\approx9.1\times10^{10}$; check $6ND\approx10^{21}$.
   - Loss: $1.69+406.4/N^{0.34}+410.7/D^{0.28}\approx1.69+0.289+0.350=2.33$.
   - Optimality check (step 3 above): $0.34\times0.289\approx0.28\times0.350\approx0.098$.
3. *Besiroglu refit*: $N\approx2.78\times10^9$, $D\approx6.0\times10^{10}$, ≈22 tokens/parameter, predicted $L\approx2.31$.
   - $a=0.3658/0.7136\approx0.5126$.
   - $G\approx0.1196$.
4. *Chinchilla's own budget*: $6\times70\times10^9\times1.4\times10^{12}=5.88\times10^{23}$.
   - The rounded fit puts the optimum at ≈32.5B/3.0T.
   - The refit puts it at ≈73B/1.34T, close to the actual run.
5. *Interpretation and limits*:
   - The same data and the same functional form give a 1.5× different model size at $10^{21}$ because of the fit procedure alone.
   - The "20 tokens per parameter" heuristic is a property of one refit, data set, and tokenizer, not a constant.
   - The predicted losses differ by only ≈0.02, so the loss surface is flat near the optimum, and inference cost (CLM-010) can move the decision more than the fit error.

**Knowledge Check:**
1. Why does Kaplan's fixed $2.5\times10^5$-step cosine schedule bias the allocation toward larger models?
2. What two quantities fully determine the allocation exponent $a$ in the parametric model?
3. Under what serving forecast is training past the compute-optimal point the cheaper total-cost choice?

**Guided Practice:**
1. For $C\in\{10^{20},10^{22}\}$, compute $N_{opt}, D_{opt}$ under both parameter sets.
2. Add an inference load of $I$ tokens at $2N$ FLOPs each.
3. Find the $I$ at which a model half the compute-optimal size (trained to the same predicted loss) becomes cheaper in total FLOPs.
4. State every assumption.

**Feedback Contract:**
- *Expected Evidence*: Both allocations with $G, a, b$ shown; predicted losses; the inference break-even $I$ with the equal-loss constraint solved, not assumed.
- *Common Failure*: Quoting "20 tokens per parameter" as a law, or counting $6N$ with total parameters in one place and non-embedding in another.
- *Diagnostic Hint*: Which parameter count did the fit use, and was each training run's schedule matched to its own length?
- *Concept to Revisit*: FLOP Accounting (Module 01, Lesson 1.6).

**Learning Outcome:**
Allocate a compute budget under a stated loss model, explain each published confound behind the Kaplan/Chinchilla disagreement, and include inference demand in the decision.

*(Effort: 50m instruction, 25m practice)*

---

### Lesson 25.2 — Fitting Scaling Laws and Knowing When They Fail

**Engineering Question:**
How accurate is a forecast from proxy runs, and which changes make it meaningless?

**Concepts & Definitions:**
- **Irreducible loss** $E$: the asymptote of the loss model. A pure power law $kN^{-p}$ has none.
- **Absolute relative error (ARE)**: $|L_{pred}-L_{obs}|/L_{obs}$ on a held-out larger run ($L_{pred}$ forecast loss, $L_{obs}$ observed loss). Choshen et al. report (**O**, CLM-011):
  - ≈4% as the best typically achieved;
  - initialization noise of up to 4% in loss;
  - better fits from intermediate checkpoints and from dropping the first ~10B tokens;
  - about 5 models as a safe minimum.
- **Fit-procedure sensitivity**: the Chinchilla replication shows that loss averaging versus summing, rounding, and optimizer termination change the fitted parameters and their stated intervals (**O**, CLM-005).
- **Data-constrained regime** (**O**, CLM-009):
  - Up to 4 epochs of repetition gave negligible loss change versus unique data.
  - Effective tokens follow $D' = U_D + U_D R^*_D(1-e^{-R_D/R^*_D})$ with $R^*_D\approx15.4$, beyond which returns diminish extremely fast.
  - $R^*_D$ is a decay constant, not the point where repeats become worthless.
  - *Where*: $U_D$ = unique tokens; $R_D$ = number of *repeats* beyond the first epoch (so total tokens $D=U_D(1+R_D)$, and 4 epochs means $R_D=3$); $R^*_D$ = fitted decay constant; $D'$ = effective unique-token equivalent that replaces $D$ in $B/D^\beta$.
  - *Reading it*:
    - Small $R_D$: $1-e^{-R_D/R^*_D}\approx R_D/R^*_D$, so $D'\approx U_D(1+R_D)=D$ (repeats count almost fully).
    - $R_D\to\infty$: $D'\to U_D(1+R^*_D)\approx16.4\,U_D$. No amount of repetition is worth more than ~16 epochs of unique data.
  - *Example*: $U_D=100$B, $R_D=3$:
    - $e^{-3/15.4}\approx0.823$, so $1-0.823=0.177$.
    - $D'=100\text{B}\times(1+15.4\times0.177)\approx373$B, versus $D=400$B trained.
- **Downstream unpredictability**: in one meta-analysis, downstream-task scaling was predictable in only 39% of cases (**O**, CLM-012; FRONTIER). Forecast validation loss; check task metrics separately.
- **Proxy invariants**: data mixture, tokenizer, parametrization, schedule family, and unique-data regime must be the same in proxy and target.

**Mechanism Explanation:**
In log–log space, $E + AN^{-\alpha}$ is convex: its slope flattens toward 0 as $N$ grows.
- A straight line fitted over a short range is steeper than the curve's tail and runs below the asymptote when extrapolated.
- The fit can look excellent in range and be badly wrong out of range.
- Seed noise sets a floor on what any fit can resolve.
- Changing an invariant changes $E$, $A$, or $\alpha$ themselves, so the proxy points no longer describe the target.
- Repetition replaces $D$ with a smaller $D'$, so a compute-optimal plan that assumed unique data overstates its token benefit.

*Log–log slope, step by step (D):* a pure power law $L=kN^{-p}$ gives $\log L=\log k-p\log N$, a straight line with slope $-p$. With an irreducible term, $L=E+AN^{-\alpha}$, the local slope is
$$\frac{d\log L}{d\log N}=\frac{N}{L}\frac{dL}{dN}=\frac{-\alpha AN^{-\alpha}}{L}=-\alpha\,\frac{L-E}{L}.$$

where:
- $L$ — loss (nats per token); $N$ — parameters.
- $k, p$ — constant and exponent of a pure power law (no irreducible term).
- $E, A, \alpha$ — irreducible loss, size coefficient, size exponent.

It equals $-\alpha$ only when $E=0$ and shrinks in magnitude as $L$ approaches $E$. For the synthetic truth below ($E=1.8$, $\alpha=0.34$):
- $N=10^7$: slope $\approx-0.164$.
- $N=1.6\times10^8$: $-0.090$.
- $N=10^9$: $-0.055$.
- $N=10^{10}$: $-0.028$.

A line fitted on $10^7$–$1.6\times10^8$ averages a slope of ≈−0.125, far steeper than the tail, so it undershoots.

**Quantitative Model / Derivation:**
- Forecast with interval: fit on $k\ge5$ runs; bootstrap over runs and seeds; report $L_{pred}$ with a prediction interval widened by the seed spread at the largest proxy.
- Pre-registered validity test (**H**, CLM-014): with all invariants held, the held-out loss at 4–10× proxy compute lies within the declared tolerance; changing one invariant pushes it outside.

**Worked Example (synthetic, noiseless; D, CLM-013):**
1. *Truth*: $L = 1.8 + 400/N^{0.34}$.
   - Proxies at $N = 1,2,4,8,16\times10^7$ give $L = 3.468, 3.117, 2.841, 2.622, 2.450$.
2. *Pure power-law fit*: $L \approx 25.76\,N^{-0.1252}$. Maximum in-range residual 1.3%.
   - Fit = least-squares line through $(\log N,\log L)$; slope $-0.1252$, intercept $\log 25.76$.
3. *Extrapolation*:
   - At $N=10^9$ it predicts 1.923 versus a true 2.148 (−10.5%).
   - At $10^{10}$ it predicts 1.441 versus 1.959 (−26.4%), below the irreducible loss.
   - ARE $=|1.441-1.959|/1.959\approx0.264$; $10^{10}$ is $62.5\times$ the largest proxy.
4. *With an $E$ term misjudged by ±0.1*: predictions at $10^{10}$ are 1.907 or 2.016 (−2.6% / +2.9%).
   - Method: fix $E=1.7$ or $1.9$, fit $A,\alpha$ as a line through $(\log N,\log(L-E))$.
5. *Repetition (D, from CLM-009's form)*, with $U_D = 100$B unique tokens:
   - 400B trained tokens ($R_D=3$): $D'\approx373$B (93%).
   - 1.6T ($R_D=15$): $D'\approx1.06$T (66%).
   - 4T ($R_D=39$): $D'\approx1.52$T (38%).
6. *Interpretation and limits*:
   - In-range fit quality says almost nothing about extrapolation.
   - The irreducible term matters more than the exponent.
   - Repetition silently turns a planned token count into fewer effective tokens.
   - All values are synthetic or recomputed.

**Knowledge Check:**
1. Why can a fit with 1% in-range residual be 26% wrong at 60× scale?
2. Why must proxy schedules be matched to each proxy's own token budget?
3. Which of these voids a forecast: changing the tokenizer, adding a seed, switching SP to μP, going from 2 to 20 epochs?

**Guided Practice:**
Given loss curves from six proxy runs (provided synthetic CSV with seed replicates):
1. Fit both the pure and the $E$-term forms.
2. Bootstrap a 90% prediction interval at 8× the largest proxy.
3. State whether a supplied "observed" target loss falsifies the fit.

**Feedback Contract:**
- *Expected Evidence*: Both fits with parameters, bootstrap method, prediction interval including seed spread, a list of held invariants, and the decision.
- *Common Failure*: Reporting $R^2$ in range as forecast quality, or fitting to intermediate checkpoints of runs whose schedules had not decayed.
- *Diagnostic Hint*: Plot residuals against $\log N$. Is there curvature the model cannot express?
- *Concept to Revisit*: Confidence Intervals and Sample Size (Module 00, Lesson 0.5).

**Learning Outcome:**
Fit and stress a scaling law, forecast a held-out run with an honest interval, and list the conditions that invalidate the forecast.

*(Effort: 50m instruction, 25m practice)*

---

### Lesson 25.3 — Parametrization and Hyperparameter Transfer: SP versus μP

**Engineering Question:**
Can a learning rate tuned on a 40M-parameter proxy be used unchanged on a 7B target?

**Concepts & Definitions:**
- **Standard parametrization (SP)**: one global learning rate and fan-in initialization for all matrices. Under SP the optimal learning rate shifts with width (**O**, CLM-015).
- **Maximal Update Parametrization (μP)**: per-layer scaling of initialization, multipliers, and Adam learning rate so that updates stay order-one as width grows (**O**, CLM-016).

  - Tensor Programs V, Table 3:
    - Adam LR: 1 for input weights and biases; $1/\text{fan-in}$ for hidden and output weights.
    - Init variance: $1/\text{fan-in}$ for input and hidden; $1/\text{fan-in}^2$ for output.

  - The equivalent Table 8 form puts a $1/\text{fan-in}$ multiplier on the output layer.
  - Attention uses $q^\top k/d$ instead of $q^\top k/\sqrt d$ ($q, k$ query/key vectors, $d$ head dimension).
- **μTransfer**: tune on a narrow proxy, copy to the wide target. Yang et al. report (**O**, CLM-015):
  - outperforming published 6.7B GPT-3 numbers from a 40M proxy at a tuning cost of 7% of pretraining;
  - published BERT-large numbers from a 13M proxy at a tuning cost equal to one BERT-large pretraining;
  - optimization HPs, init, and multipliers transfer; regularization HPs such as dropout and weight decay are listed as not transferring.
- **SP can transfer too**: Everett et al., at up to 26.8B parameters, report that all parameterizations can transfer with per-layer LR prescriptions and that their SP prescription outperformed μP (**O**, CLM-017; FRONTIER).
- **Depth transfer** (**O**, CLM-018; FRONTIER, author-reported):
  - Scale residual branches by $L^{-\alpha}$ (here $L$ = number of layers and $\alpha$ a depth exponent, not the loss or the Chinchilla exponent).
  - With $\alpha=1$ (CompleteP) this is reported to give depth-wise transfer over 2–128 layers.
  - Reported 11.8–34.4% FLOP savings over μP at 1.9B.
- **Adam epsilon**: gradient RMS shrinks with scale, so a fixed $\epsilon$ (1e-8) can dominate the denominator.
  - Adam's per-entry step is $\eta\,\hat m/(\sqrt{\hat v}+\epsilon)$, where $\hat m$ and $\hat v$ are running means of the gradient $g$ and of $g^2$.
  - If $|g|\gg\epsilon$: step $\approx\pm\eta$.
  - If $|g|\approx10^{-9}$ with $\epsilon=10^{-8}$: step $\approx\eta\cdot10^{-9}/(1.1\times10^{-8})\approx0.09\,\eta$, so the effective LR silently drops ~11×.
  - Wortsman et al. (**O**, CLM-021):
    - Lowering it to 1e-15 improved loss for a 4.8B model at LR 0.3, while 1e-6 diverged.
    - μParam stabilized the optimal LR but did not reduce LR sensitivity.

**Mechanism Explanation:**
- Under SP with Adam, each hidden-weight entry moves by about the learning rate regardless of width.
- A matrix–vector product sums $n$ such changes, so the change in activations grows with width $n$.
- The stable learning rate therefore falls roughly as $1/n$.
- μP divides the hidden learning rate by fan-in so that the activation change stays constant, which pins the optimum.
- The output layer needs an extra $1/\text{fan-in}$ so logits do not blow up as width grows.

Transfer is a statement about *optimum location*, not about loss: μP does not promise a better loss, only a learning rate that means the same thing at every width.

**Quantitative Model / Derivation:**
For a hidden matrix $W\in\mathbb{R}^{n\times n}$ updated by Adam with entries $\approx\pm\eta$ and input entries $x_j=\Theta(1)$:
- The coordinate change is $\Delta(Wx)_i=\sum_j\Delta W_{ij}x_j=\Theta(\eta\, n)$ when updates and inputs are correlated (as they are after training aligns them).
- Holding $\Delta(Wx)_i=\Theta(1)$ requires $\eta\propto1/n$, which is μP's hidden-layer rule.
- *Where*: $n$ = width (fan-in); $\eta$ = learning rate; $W$ = hidden weight matrix; $x$ = input vector; $\Theta(\cdot)$ = "same order as", ignoring constants.
- *Step by step*:
  1. Adam normalizes each entry, so $|\Delta W_{ij}|\approx\eta$ regardless of width.
  2. If the signs of $\Delta W_{ij}$ and $x_j$ are aligned, the $n$ terms add coherently: $\sum_j \eta\cdot\Theta(1)=\Theta(\eta n)$. (If they were independent random signs they would add as $\sqrt n$; training creates the alignment, so the $n$ case is the one to guard against.)
  3. Setting $\eta n=\text{const}$ gives $\eta\propto1/n$.

**Worked Example (synthetic proxy-to-target transfer):**
- *Setup*: proxy width 256 with tuned global Adam LR $\eta^*=3\times10^{-3}$; target width 4096 (16× wider).
- *SP, copied LR*: per the derivation, the target's hidden activations move ≈16× more per step than at the proxy.
  - Proxy: $\eta n=3\times10^{-3}\cdot256=0.768$.
  - Target: $\eta n=3\times10^{-3}\cdot4096=12.3$.
  - If the proxy's optimum sits within 4× of its own divergence point (an assumption typical of tuned optima), the copied LR is past divergence.
- *SP, hand-scaled*: dividing by 16 gives $1.875\times10^{-4}$ for hidden weights.
  - But that also shrinks embedding LR, which should not scale with width.
  - This is why a single global SP LR cannot match per-layer needs.
- *μP*: write the hidden-layer LR as $\eta_{base}\cdot256/\text{fan-in}$ ($\eta_{base}$ = the LR tuned at the proxy).
  - Hidden weights at the target: $3\times10^{-3}\times256/4096=1.875\times10^{-4}$.
  - Input weights keep $3\times10^{-3}$.
  - The output layer gets the $1/\text{fan-in}$ multiplier.
  - One base LR now has the same meaning at both widths.
- *Interpretation and limits*: the factor-16 argument is an asymptotic order, not an exact constant. Whether the optimum drifts in practice at small widths is the LAB B hypothesis (**H**, CLM-019).

**Knowledge Check:**
1. Why does μP not guarantee a lower loss than a well-tuned SP run?
2. Which hyperparameters did Tensor Programs V find do not transfer, and why might that be?
3. What happens to Adam's update when gradient RMS falls below $\epsilon$?

**Guided Practice:**
1. Take a 4-layer decoder.
2. Implement μP per Table 8 (output multiplier, per-group Adam LRs, $1/d$ attention).
3. Write a coordinate check: train 3 steps at widths 64–1024 and plot the RMS change of each layer's output.
4. Show the curves are flat under μP and growing under SP.

**Feedback Contract:**
- *Expected Evidence*: Per-group LR table, init variances, attention scale, and coordinate-check plots for SP and μP.
- *Common Failure*: Scaling only the hidden LR and forgetting the output multiplier, or leaving $1/\sqrt d$ attention, so logits still grow with width.
- *Diagnostic Hint*: Which layer's activation RMS changes with width in the coordinate check?
- *Concept to Revisit*: Adam States (Module 19, Lesson 19.2); Attention Scores (Module 01, Lesson 1.3).

**Learning Outcome:**
Implement μP, verify it with a coordinate check, and predict when a proxy-tuned learning rate will or will not transfer under SP.

*(Effort: 50m instruction, 25m practice)*

---

### Lesson 25.4 — Instabilities: Logit Growth, Loss Spikes, and Their Mitigations

**Engineering Question:**
Why does a run that trained fine for 100k steps suddenly diverge, and which signal would have warned you?

**Concepts & Definitions:**
- **Attention-logit growth**: attention logits grow until attention weights collapse to one-hot vectors (attention entropy collapse) (**O**, CLM-020). ViT-22B saw this around 8B parameters with logits exceeding 50,000 in magnitude (**O**, CLM-022).
- **QK-norm**: normalize queries and keys before the dot product (**O**, CLM-020, CLM-022). OLMo 2 applies RMSNorm to query and key projections (**O**, CLM-024).
- **Output-logit divergence**: the LM-head logits drift.
  - Wortsman et al. report this in models without weight decay regardless of scale and resolved by **z-loss**, an auxiliary $k\log^2 Z$ with $k=10^{-4}$ (**O**, CLM-020).
  - PaLM used the same auxiliary loss (**O**, CLM-023).
- **Logit soft-capping**: $z\leftarrow s\tanh(z/s)$, with $s=50$ for attention and $30$ for the final layer in Gemma 2 (**O**, CLM-026).
  - $z$: logit; $s$: soft-cap value.
  - Kimi K2 notes that $q\cdot k$ can still grow before capping and that QK-norm does not apply to MLA.
  - It introduces QK-Clip (per-head rescaling of query/key weights, threshold $\tau=100$).
  - It reports 15.5T tokens with zero loss spike (**O**, CLM-027; FRONTIER, author-reported).
- **Loss spike**: a sudden loss jump that may or may not recover.
  - PaLM (**O**, CLM-023):
    - Saw ~20 spikes in its largest run despite clipping.
    - Restarted ~100 steps earlier and skipped ~200–500 batches.
    - Attributed spikes to data batches combined with a parameter state.
  - OLMo 2 reports that filtering documents with 32+ repeated n-grams eliminates many spikes, alongside architectural changes (**O**, CLM-024).
  - Takase et al. report that small sub-layer init plus embeddings with standard deviation near 1 avoided spikes in their runs (**O**, CLM-025).
- **LR sensitivity**: the expected deviation from optimal loss across three orders of magnitude of LR.
  - Longer warmup and LR-independent weight decay reduce it.
  - Depth raises it faster than width (**O**, CLM-020, CLM-021).

**Mechanism Explanation — Pinned OLMo-core Trace (O, CLM-028):**
Two mechanisms must stay separate:
- Cross-entropy depends only on logit *differences*, so a constant shift of all output logits costs nothing and can drift.
- Attention logits are $q\cdot k$, which grows with the product of the norms, so modest norm growth produces large logit gaps.

```mermaid
flowchart LR
    subgraph OUT["Output logits"]
        O1["constant shift of all logits"] --> O2["CE unchanged<br/>log Z drifts"]
        O2 --> O3["z-loss<br/>restoring force on free shift"]
    end
    subgraph ATT["Attention logits"]
        A1["query + key norm growth"] --> A2["larger q · k gaps"] --> A3["one-hot attention<br/>entropy collapse"]
        A2 --> A4["QK-norm / soft-cap / QK-Clip<br/>(scoped mechanisms above)"]
    end
```

- `CE`: cross-entropy; `Z`: output-logit partition function; `q`, `k`: query and key vectors; `QK-norm`: query/key normalization; `QK-Clip`: per-head query/key weight rescaling.

At OLMo-core commit `5f6f58a133e7ef577d596295f2c8db4651c27857` (static inspection, 2026-10-12):
1. `src/olmo_core/nn/functional/cross_entropy_loss.py::cross_entropy_loss` casts logits to float32, computes cross-entropy, and when `compute_z_loss` is set adds `z_loss_multiplier * logsumexp(logits)^2` averaged over non-ignored labels (default multiplier `1e-4`).
2. `src/olmo_core/optim/skip_step_optimizer.py::SkipStepOptimizer.get_step_factor`:
   - Returns 0 (skip) when the latest loss (and grad norm, when tracked) exceeds the rolling mean by more than `sigma_factor` (default 6) standard deviations.
   - Window: `rolling_interval_length` (default 128); active after 64 entries.
   - Computed as a tensor to avoid a host sync.
3. `src/olmo_core/nn/transformer/config.py::TransformerConfig.olmo2_7B` defaults to `qk_norm=True` with the `reordered_norm` block.
4. `src/scripts/train/OLMo2/OLMo2-7B.py::build_train_module_config` sets `z_loss_multiplier=1e-5`, `max_grad_norm=1.0`, zero weight decay on `embeddings.weight`, and `CosWithWarmup(warmup_steps=2000)`.

The OLMo 2 paper's Table 1 gives the z-loss weight as $10^{-5}$ while Section 3.3.3 says $10^{-4}$ (**O**, CLM-024). The script matches the table. Which value the published run used is `TODO_VERIFY`.

**Quantitative Model / Derivation (D, CLM-029):**
- $\text{CE}=\log Z - z_y$ is unchanged by $z\to z+c$, while $\log Z\to\log Z+c$.
- z-loss gradient: $\partial(k\log^2Z)/\partial z_j = 2k\log Z\,p_j$, summing to $2k\log Z$ per position. This is a restoring force on the free shift.
- Two-key attention with logit gap $\Delta$: weight $=1/(1+e^{-\Delta})$. Scaling $|q|$ and $|k|$ by $g$ scales $\Delta$ by $g^2$.

*Where*:
- $z_j$: output logit for vocabulary token $j$; $y$: correct next token
- $Z=\sum_j e^{z_j}$: partition function, so $\log Z=\text{logsumexp}(z)$ (unrelated to compute $C$ or the Chinchilla coefficients)
- $p_j=e^{z_j}/Z$: softmax probability
- $k$: z-loss weight; $c$: any constant
- $\Delta$: difference between two attention logits; $g$: norm growth factor

*Step by step*:
1. CE $=-\log p_y=-\log(e^{z_y}/Z)=\log Z-z_y$. Adding $c$ to every logit multiplies $Z$ by $e^c$, so $\log Z$ gains $c$ and $z_y$ gains $c$: CE is unchanged, $\log Z$ is not.
2. $\partial\log Z/\partial z_j=e^{z_j}/Z=p_j$. Chain rule: $\partial(k\log^2Z)/\partial z_j=2k\log Z\cdot p_j$. Since $\sum_j p_j=1$, the total push on the logits is $2k\log Z$, pointing toward $\log Z=0$.
3. Softmax over two keys: weight on key 1 $=e^{s_1}/(e^{s_1}+e^{s_2})=1/(1+e^{-(s_1-s_2)})$. Logits are $s=q\cdot k$, so multiplying both $q$ and $k$ by $g$ multiplies every $s$, and hence $\Delta$, by $g^2$.

**Worked Example (synthetic):**
1. *z-loss scale*: $\log Z = 30$, $k=10^{-4}$.
   - z-loss $=10^{-4}\times30^2=0.09$ per token.
   - Summed logit gradient $=2\times10^{-4}\times30=0.006$: small next to a CE near 2 but always pointing toward $\log Z=0$.
   - At $k=10^{-5}$ both are 10× smaller.
2. *Attention collapse*:
   - $\Delta=2$ gives a top weight of $1/(1+e^{-2})=0.881$.
   - If query and key norms each grow 3×, $\Delta=2\times3^2=18$.
   - The top weight becomes $1-1.52\times10^{-8}$: the head attends to a single key, and the gradient through the softmax nearly vanishes for all others.
3. *Skip-step trigger*: rolling loss mean 2.40, standard deviation 0.02, `sigma_factor` 6.
   - Threshold: $2.40+0.12=2.52$.
   - A step at loss 2.55 is skipped; a step at 2.50 is applied.
4. *Interpretation and limits*:
   - These mechanisms explain *how* logits drift and how mitigations bound them, not *when* a given run diverges.
   - Skip-step thresholds trade missed spikes against skipped legitimate steps after a distribution change.

**Knowledge Check:**
1. Why can output logits drift without the training loss noticing?
2. Why does soft-capping not stop $q\cdot k$ from growing, and what does QK-Clip do instead?
3. A spike recurs at the same data position after a rollback. What does that suggest, and what does it not prove?

**Guided Practice:**
Use a small decoder at a deliberately high learning rate:
1. Log per-layer max attention logit, attention entropy, mean $\log Z$, loss, and grad norm every step.
2. Identify which signal moves first before divergence.
3. Add QK-norm, then z-loss, and record which signal each removes.
4. Trace the four OLMo-core symbols above by file and line.

**Feedback Contract:**
- *Expected Evidence*: Time-aligned plots of the five signals for baseline and each mitigation; the leading indicator named with its lead time; a source trace with commit, file, symbol, and what was statically inspected.
- *Common Failure*: Logging only loss and grad norm, so the cause is invisible until divergence; or claiming z-loss "fixes spikes" without showing $\log Z$ was the drifting quantity.
- *Diagnostic Hint*: Did $|\log Z|$ or max attention logit trend upward before the loss did?
- *Concept to Revisit*: Softmax and Logits (Module 01, Lesson 1.2); RMSNorm Numerics (Module 01, Lesson 1.5).

**Learning Outcome:**
Instrument a pretraining run for logit-growth instabilities, attribute a divergence to its mechanism, apply and verify the matching mitigation, and trace it in pinned source.

*(Effort: 50m instruction, 25m practice; source trace shared, 1.5h total)*

---

### Lesson 25.5 — Learning-Rate Schedules: Cosine, Warmup-Stable-Decay, and Decay to Zero

**Engineering Question:**
Which schedule lets you stop, extend, or compare runs without retraining from scratch?

**Concepts & Definitions:**
- **Warmup**: linear increase from ~0 to peak. Longer warmup reduces LR sensitivity (**O**, CLM-021).
- **Cosine**: $\eta(t)=\eta_{min}+(\eta_{max}-\eta_{min})(1+\cos(\pi t/T))/2$, tied to a known length $T$. Overshooting $T$ by more than 25% degrades performance (**O**, CLM-004).
  - *Where*: $\eta(t)$ = LR at step $t$; $\eta_{max}$ = peak LR; $\eta_{min}$ = floor; $T$ = steps in the cosine phase. With warmup of $w$ steps, $t$ is counted from the end of warmup and $T$ is total steps minus $w$ (as in the worked example below).
  - *Reading it*: $t=0$ gives $\cos 0=1$, so $\eta=\eta_{max}$; $t=T/2$ gives $\cos(\pi/2)=0$, so $\eta$ is the midpoint; $t=T$ gives $\cos\pi=-1$, so $\eta=\eta_{min}$.
  - *Linear warmup*: $\eta(t)=\eta_{max}\,t/w$ for $t<w$; e.g. with $w=2{,}000$, step 500 runs at 25% of peak.
- **Warmup-Stable-Decay (WSD)**: warmup, constant peak, then a decreasing decay function over a short final phase.
  - MiniCPM found 10% decay sufficient in its setup and uses WSD to reuse checkpoints for continued training and scaling studies (**O**, CLM-032).
  - Hägele et al. report (**O**, CLM-031):
    - constant LR plus cooldown matches cosine;
    - gains plateau near 20% cooldown;
    - a (1-sqrt) shape beat linear;
    - reuse cuts scaling-sweep runs by about an order of magnitude.
- **Why loss drops in the decay**:
  - River-valley conjecture: the high-LR phase progresses along a valley floor while oscillating across it; decay removes the oscillation (**O**, CLM-033; FRONTIER).
  - A convex-optimization bound reproduces the cooldown benefit (**O**, CLM-036; FRONTIER).
- **Decay floor**:
  - Bergsma et al. report linear decay to zero beat cosine to 10% at compute-optimal data sizes, with a 610M model at 80 tokens/parameter beating 10×-decay at 200 tokens/parameter (**O**, CLM-034; abstract-level).
  - OLMo 2 decays linearly to zero in mid-training (**O**, CLM-046).
- **Schedule-aware loss law**: $L(s)=L_0+A\,S_1^{-\alpha}-C\,S_2$ (**O**, CLM-035; FRONTIER).
  - $s$: training step; $S_1=\sum_{i\le s}\eta_i$: LR area (sum of LRs so far); $S_2$: annealing area.
  - $L_0, A, \alpha, C$: this law's own fitted constants, not the irreducible loss, Chinchilla coefficient, or compute budget of Lesson 25.1.

**Mechanism Explanation — Pinned Schedule Trace (O, CLM-037):**
At the same OLMo-core commit, `src/olmo_core/optim/scheduler.py`:
- `WSD.get_lr` returns `_linear_warmup` up to `warmup`, `initial_lr` in the stable phase, and `_linear_decay(initial_lr, t_max - current, decay, decay_min_lr)` in the last `decay` steps (default `decay_fraction=0.1`, `decay_min_lr=0.0`).
- `CosWithWarmup.get_lr` warms up linearly, then follows the cosine above with `eta_min = initial_lr * alpha_f` and `alpha_f` defaulting to 0.1, i.e. it decays to 10% of peak, not to zero.

Only a decayed checkpoint is a valid scaling-curve point.
- A cosine checkpoint at step $t<T$ is at an intermediate LR, so its loss is not the loss of a $t$-step run.
- A WSD trunk checkpoint has never decayed, so its loss is also not final.
- WSD makes producing one cheap: branch a short decay off the trunk.

```mermaid
flowchart LR
    W["warmup"] --> TR["stable trunk"]
    TR --> B1["branch at 18k"] --> D1["2k decay"] --> T1["20k-budget checkpoint"]
    TR --> B2["branch at 54k"] --> D2["6k decay"] --> T2["60k-budget checkpoint"]
    TR --> B3["branch at 90k"] --> D3["10k decay"] --> T3["100k-budget checkpoint"]
```

- Worked example below: WSD = warmup-stable-decay; `k` = thousand steps; `f = 0.1` is decay fraction. Only branch endpoints are valid scaling points; trunk points are not decayed.

**Quantitative Model / Derivation (D, CLM-038):**
Branch cost for budgets $T_1<\dots<T_k$ with decay fraction $f$:
- WSD costs $T_k(1-f)+\sum_i fT_i$ steps (the trunk plus each decay).
- Independent cosine runs cost $\sum_i T_i$ steps.
- $T_i$: step budget of run $i$; $k$: number of budgets; $f$: dimensionless decay fraction.
- *Step by step*:
  - The trunk runs at constant LR up to the start of the longest decay: $T_k-fT_k=T_k(1-f)$.
  - Each budget $T_i$ branches at $T_i(1-f)$ (inside the trunk, so free) and pays only its decay of $fT_i$ steps.
  - Total $=T_k(1-f)+f\sum_i T_i$.

**Worked Example (synthetic run; peak $3\times10^{-4}$, 2,000 warmup steps, $T=100{,}000$):**
1. *LR at step 50,000*: cosine to 10% gives $3\times10^{-5}+2.7\times10^{-4}(1+\cos(\pi\cdot48{,}000/98{,}000))/2\approx1.69\times10^{-4}$. WSD gives $3\times10^{-4}$.
   - $\eta_{min}=0.1\times3\times10^{-4}=3\times10^{-5}$; $\eta_{max}-\eta_{min}=2.7\times10^{-4}$.
   - Cosine position: $t=50{,}000-2{,}000=48{,}000$ of $T-w=98{,}000$ cosine steps.
   - $\cos(0.4898\pi)\approx0.032$, so the factor is $(1+0.032)/2\approx0.516$.
   - $\eta\approx3\times10^{-5}+2.7\times10^{-4}\times0.516\approx1.69\times10^{-4}$.
2. *LR area $S_1$*: summed over all steps, ≈16.5 (cosine) versus ≈28.2 (WSD with 10% linear decay).
   - WSD by triangles and rectangles:
     - Warmup: $\tfrac12\cdot2{,}000\cdot3\times10^{-4}=0.3$.
     - Stable: $88{,}000\cdot3\times10^{-4}=26.4$.
     - Decay: $\tfrac12\cdot10{,}000\cdot3\times10^{-4}=1.5$.
     - Total: $28.2$.
   - Cosine:
     - Warmup: $0.3$.
     - Cosine phase: $98{,}000\times$ the cosine's average LR, which is the midpoint $(3\times10^{-5}+3\times10^{-4})/2=1.65\times10^{-4}$, giving $16.17$.
     - Total: $0.3+16.17\approx16.5$.
3. *Budgets 20k, 60k, 100k*:
   - Three cosine runs cost 180k steps.
   - One WSD trunk to 90k plus decays of 2k (from 18k), 6k (from 54k), and 10k (from 90k) costs 108k steps, a 40% saving.
   - Formula check with $f=0.1$: $100\text{k}\times0.9+0.1\times(20+60+100)\text{k}=90\text{k}+18\text{k}=108\text{k}$.
   - Saving: $1-108/180=0.40$.
4. *Interpretation and limits*:
   - A larger $S_1$ does not by itself mean lower loss; the annealing term matters (CLM-035).
   - The 40% depends on the budget set.
   - Whether a WSD branch matches a matched cosine run within seed noise on your model is the LAB D hypothesis (**H**, CLM-049).

**Knowledge Check:**
1. Why is a WSD trunk checkpoint not a valid point on a scaling curve, and how do you make one?
2. What happens to a cosine run if you decide at 80% of $T$ to train 50% longer?
3. Why might decaying to zero beat decaying to 10% of peak?

**Guided Practice:**
Implement cosine and WSD from the formulas, check your values against `WSD.get_lr` and `CosWithWarmup.get_lr` semantics at five steps, and plan a WSD branching layout for four budgets with total-step cost and the decay length of each branch.

**Feedback Contract:**
- *Expected Evidence*: LR tables matching the pinned semantics (including the 10% cosine floor), the branching plan with cost, and which checkpoints are valid scaling points.
- *Common Failure*: Fitting a scaling law to undecayed checkpoints, or assuming the library cosine decays to zero.
- *Diagnostic Hint*: What was the LR at the checkpoint you are comparing, and what was it at the end of the competing run?
- *Concept to Revisit*: Schedule confound (Lesson 25.1).

**Learning Outcome:**
Choose and implement a schedule, plan budget-agnostic training with WSD, and identify which checkpoints are comparable.

*(Effort: 50m instruction, 25m practice; source trace shared with Lesson 25.4)*

---

### Lesson 25.6 — Data Mixtures and Checkpoint Averaging

**Engineering Question:**
How do you choose domain weights with small runs, and how do you know the choice survives scaling?

**Concepts & Definitions:**
- **Data mixture**: domain weights $h$ over sources, applied after Module 08's lineage and dedup. It is a hyperparameter of the run, so it must be held fixed for any scaling forecast (Lesson 25.2).
- **Proxy mixture search**:
  - DoReMi: a 280M proxy with Group DRO over domains sets weights for an 8B model; on The Pile it reports +6.5 points average few-shot accuracy and 2.6× fewer steps to baseline accuracy (**O**, CLM-039).
  - RegMix: 512 models of 1M parameters for 1B tokens fit a mixture-to-performance regression; the chosen mixture trained a 1B model for 25B tokens that was best among 64 candidates (**O**, CLM-041).
- **Mixing laws**: Ye et al. predict loss from proportions and nest this with step and size laws
  - a 1B/100B-token run matched default-mixture performance at 48% more steps (**O**, CLM-040).
  - Shukor et al. predict loss from $(N, D, h)$ and report extrapolation from small runs (**O**, CLM-042).
  - The functional forms were not read (`TODO_VERIFY`).
- **Transfer risk**: AutoScale reports that mixtures that win at small scale may not keep their advantage at larger scale (**O**, CLM-043; contradicts the scale-invariance assumed in CLM-041).
- **Checkpoint averaging**:
  - LAWA: averaging trajectory checkpoints helps early in training, more so at high LR and with wider spacing (**O**, CLM-045).
  - Pre-trained Model Averaging: averaging constant-LR-phase checkpoints under WSD can match an annealed model and predict annealing, with optimal intervals scaling with model size (**O**, CLM-044; FRONTIER).
  - Souping: OLMo 2 averages checkpoints annealed on different permutations of the same mix and reports equal or better performance than any single run (**O**, CLM-046).
  - Same-basin precondition: model soups average fine-tuned models from one pretrained initialization that often lie in a single low-error basin (**O**, CLM-047).

**Mechanism Explanation:**
A mixture changes which loss the model is minimizing.
- The target metric (a weighted held-out loss or task suite) depends on per-domain losses, each with its own scaling.
- If domains scale at different rates, the optimal mixture moves with $N$ and $D$: the AutoScale failure.

Averaging works for the same reason decay works in the river-valley picture:
- Checkpoints oscillating across the valley average to a point nearer its floor.
- Averaging points from different basins can land on a ridge, so the precondition is a shared trajectory or initialization.

```mermaid
flowchart TD
    P["proxy runs: candidate mixtures"] --> FIT["fit per-domain losses"] --> CH["choose proxy mixture"]
    CH --> SC["test candidate ranks at larger scale"]
    SC --> NS{"gap larger than seed spread?"}
    NS -->|no| NR["cannot rank candidates"]
    NS -->|yes| R{"rank preserved?"}
    R -->|yes| TR["evidence for transfer<br/>on tested scales"]
    R -->|no| F["proxy advantage did not transfer<br/>(AutoScale risk)"]
```

- Diagram summarizes the rank-preservation test in the guided practice; it does not assume scale-invariance.

**Quantitative Model / Derivation (D, CLM-048):**
- Mixture objective: $L_{tgt}(h)=\sum_d w_d L_d(h_d)$ subject to $\sum_d h_d=1$.
  - *Where*:
    - $d$: domain index
    - $h_d$: training share of domain $d$ (what you choose)
    - $w_d$: importance of domain $d$ in the target metric (fixed by the goal, not chosen by training)
    - $L_d(h_d)$: held-out loss on domain $d$, which falls as its share rises
  - Shifting share to one domain helps it and hurts the others, so the optimum balances marginal gains $w_d\,|dL_d/dh_d|$ across domains.
- Averaging in a toy valley $L=f(x)+5y^2$: averaging $y$ reduces the mountain term; averaging $x$ lags the river progress.

**Worked Example (synthetic):**
1. *Mixture*: $L_{web}(h)=2.0+0.30h^{-0.5}$, $L_{code}(h)=1.2+0.10h^{-0.5}$, target $=0.7L_{web}+0.3L_{code}$, with $h$ the code share and $L_{web}$ evaluated at the web share $1-h$.
   - At $h=0.20$:
     - $L_{web}(0.8)=2.0+0.30/\sqrt{0.8}\approx2.3354$.
     - $L_{code}(0.2)=1.2+0.10/\sqrt{0.2}\approx1.4236$.
     - Target $=0.7\times2.3354+0.3\times1.4236\approx2.0619$.
   - Grid over code share:
     - 0.15 → 2.0652;
     - 0.20 → 2.0619;
     - 0.25 → 2.0625;
     - 0.30 → 2.0658.
   - The optimum is ≈0.20, but 0.15–0.30 all lie within 0.004. If seed spread is 0.01, these mixtures cannot be ranked.
2. *Averaging*: three checkpoints at $(x,y)=(1.0,+0.30),(1.1,-0.25),(1.2,+0.20)$.
   - $x$ = position along the valley (training progress); $y$ = displacement across it (oscillation).
   - Last checkpoint: mountain term $5\cdot0.20^2=0.20$.
   - Average: $\bar y=(0.30-0.25+0.20)/3\approx0.083$.
   - Averaged mountain term: $5\times0.083^2\approx0.035$.
   - But $\bar x=1.10$ versus the last $x=1.2$: the average sits 0.10 behind on the river.
3. *Interpretation and limits*:
   - The flat region means mixture tuning is mostly about avoiding bad corners, not finding a sharp optimum.
   - Averaging trades river progress for a smaller oscillation term, which is why it pays most at high LR.
   - Real domains transfer to each other; this toy does not.

**Knowledge Check:**
1. Why must a mixture be fixed before fitting a size-scaling law?
2. What evidence would show a proxy-optimal mixture did not transfer?
3. Why can averaging two independently pretrained models fail when averaging two checkpoints of one run works?

**Guided Practice:**
With per-domain loss curves from proxy runs at two sizes (provided):
1. Fit a per-domain power law in $h$.
2. Choose a mixture at each size.
3. Test whether the rank of three candidate mixtures is preserved beyond seed spread.
4. Average the last $k\in\{2,4,8\}$ trunk checkpoints of a WSD run and compare with the decayed branch.

**Feedback Contract:**
- *Expected Evidence*: Fitted per-domain curves, the chosen mixture per scale, rank-preservation test with seed spread, and averaged versus decayed losses.
- *Common Failure*: Declaring a mixture winner from a gap smaller than seed noise, or averaging checkpoints across a learning-rate decay boundary without noting it.
- *Diagnostic Hint*: Is your mixture gap larger than twice the seed spread at *both* scales?
- *Concept to Revisit*: Data Lineage and Deduplication (Module 08, Lessons 8.1, 8.4).

**Learning Outcome:**
Optimize a data mixture with proxies, test its transfer across scale, and apply checkpoint averaging with a stated same-basin assumption.

*(Effort: 50m instruction, 25m practice)*

---

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Kaplan et al., 2020; $6N$ rule and power-law forms. Its allocation exponent is LEGACY.
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Hoffmann et al., 2022; parametric loss and Chinchilla allocation.
- [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) — Besiroglu et al., 2024; fit-procedure sensitivity.
- [Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907) — Pearce and Song, TMLR 2024.
- [Resolving Discrepancies in Compute-Optimal Scaling](https://arxiv.org/abs/2406.19146) — Porian et al., NeurIPS 2024.
- [Scaling Vision Transformers to 22B](https://arxiv.org/abs/2302.05442) — Dehghani et al., 2023; origin of QK-norm at scale.
- [PaLM](https://arxiv.org/abs/2204.02311) — Chowdhery et al., 2022; z-loss and spike rollback.
- [DoReMi](https://arxiv.org/abs/2305.10429) — Xie et al., NeurIPS 2023; [Model soups](https://arxiv.org/abs/2203.05482) — Wortsman et al., ICML 2022 (cross-reference only).

**CURRENT DEFAULT** (scoped as engineering baselines, not claims of universal adoption):
- Inference-aware allocation ([Sardana et al.](https://arxiv.org/abs/2401.00448), ICML 2024).
- Repetition-aware data planning ([Muennighoff et al.](https://arxiv.org/abs/2305.16264), NeurIPS 2023).
- Forecast tolerances from [Choshen et al.](https://arxiv.org/abs/2410.11840).
- Width-wise HP transfer ([Tensor Programs V](https://arxiv.org/abs/2203.03466)).
- QK-norm, z-loss, and small Adam epsilon ([Wortsman et al.](https://arxiv.org/abs/2309.14322), 2023; [OLMo 2](https://arxiv.org/abs/2501.00656)).
- WSD/constant-plus-cooldown schedules ([MiniCPM](https://arxiv.org/abs/2404.06395); [Hägele et al.](https://arxiv.org/abs/2405.18392), NeurIPS 2024).
- Annealing plus souping (OLMo 2).

**WORKLOAD-DEPENDENT:** logit soft-capping ([Gemma 2](https://arxiv.org/abs/2408.00118)); embedding-scale spike prevention ([Spike No More](https://arxiv.org/abs/2312.16903), COLM 2025); trajectory averaging ([LAWA](https://arxiv.org/abs/2306.03241), workshop).

**FRONTIER:**
- Per-layer SP transfer and Adam-atan2 ([Everett et al.](https://arxiv.org/abs/2407.05872), ICML 2024).
- Depth transfer ([CompleteP](https://arxiv.org/abs/2505.01618), NeurIPS 2025).
- QK-Clip ([Kimi K2](https://arxiv.org/abs/2507.20534), 2025).
- Downstream unpredictability ([Lourie et al.](https://arxiv.org/abs/2507.00885), EMNLP Findings 2025).
- River-valley WSD theory ([Wen et al.](https://arxiv.org/abs/2410.05192)).
- Convex-bound schedule theory ([Schaipp et al.](https://arxiv.org/abs/2501.18965), 2025).
- Decay to zero ([Straight to Zero](https://arxiv.org/abs/2502.15938), ICLR 2025).
- LR-annealing loss law ([Tissue et al.](https://arxiv.org/abs/2408.11029)).
- Mixing laws ([Ye et al.](https://arxiv.org/abs/2403.16952), ICLR 2025; [Shukor et al.](https://arxiv.org/abs/2507.09404), 2025).
- Regression mixtures ([RegMix](https://arxiv.org/abs/2407.01492), ICLR 2025).
- Scale-dependent mixtures ([AutoScale](https://arxiv.org/abs/2407.20177), COLM 2025).
- Pretraining model merging ([Li et al.](https://arxiv.org/abs/2505.12082), 2025).

**LEGACY / INSUFFICIENT:**
- Kaplan's $C^{0.73}$ allocation as a planning rule.
- Fitting scaling laws to intermediate checkpoints of a single long cosine run.
- A global SP learning rate copied from a narrow proxy.
- Logging only loss and grad norm.
- Fixed Adam $\epsilon=10^{-8}$ at scale without checking gradient RMS.
- Mixture winners declared inside seed noise.

**PRODUCTION SOURCE TRACE**
- Repository: `allenai/OLMo-core`
- Revision: `5f6f58a133e7ef577d596295f2c8db4651c27857` (committed 2026-10-03)
- Verified: 2026-10-12; static inspection only.
- Files/symbols: `src/olmo_core/nn/functional/cross_entropy_loss.py::cross_entropy_loss`
  - `src/olmo_core/optim/skip_step_optimizer.py::SkipStepOptimizer.get_step_factor`
  - `src/olmo_core/optim/scheduler.py::{WSD.get_lr, CosWithWarmup.get_lr, _linear_warmup, _linear_decay}`
  - `src/olmo_core/nn/transformer/config.py::TransformerConfig.olmo2_7B`
  - `src/scripts/train/OLMo2/OLMo2-7B.py::build_train_module_config`.
- Not traced: the attention module's QK-norm application and the train-module call path into `cross_entropy_loss`.

---

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY` and record a run manifest:
- model shape (width, depth, heads), total and non-embedding parameter counts;
- parametrization (SP or μP, with per-group LR and init table);
- optimizer with $\beta_1,\beta_2,\epsilon$, weight decay, and clipping;
- schedule type, warmup, decay length and floor;
- data snapshot ID, mixture weights, tokenizer, unique tokens and epochs;
- stability options (QK-norm, z-loss weight, soft-cap);
- seeds and hardware tier.

Labs use public text or labeled synthetic data. Hardware tiers are `CPU`, `COLAB-GPU`, or `TRACE`; no local GPU is assumed. Lab code is not provided in this revision.

### LAB A — Scaling-Law Forecast and Its Failure
- **Hardware**: `CPU` for fitting on provided loss logs; `COLAB-GPU` optional for generating proxy runs (≤ ~20M parameters).
- **Objective**: Fit $E + A/N^\alpha$ and $E+A/N^\alpha+B/D^\beta$ on ≥5 proxy runs with schedules matched to each budget, forecast a held-out larger run with a bootstrap prediction interval, and compute compute-optimal allocations under both published parameter sets.
- **Pre-Registered Hypothesis**: CLM-014, with the tolerance and invariants declared before the held-out run is revealed.
- **Independent Variables**: Functional form (pure power law vs. with $E$), number of proxy runs, parameter-counting convention, schedule matching (matched vs. intermediate checkpoints of one long cosine run), unique-token count.
- **Dependent Variables**: Fitted parameters with intervals, ARE at the held-out scale, allocation exponent $a$, effective tokens $D'$.
- **Break & Falsify**: Refit using intermediate checkpoints of one long cosine run and report the change in $a$.
  - Refit with non-embedding counts.
  - Repeat a 1/4-size unique-data subset for 4 and 16 epochs and test whether loss follows $D'$.
  - The forecast hypothesis is falsified if, with invariants held, the held-out loss lies outside the prediction interval.
- **Alignment**: Lessons 25.1–25.2.
- **Effort Estimate**: 3h total.

### LAB B — SP versus μP Learning-Rate Transfer
- **Hardware**: `COLAB-GPU`.
- **Objective**: Train 4-layer decoders at widths 128, 256, 512, 1024 under SP and μP over a ≥7-point log-spaced LR grid with 2 seeds, locate the LR optimum per width, and measure the loss lost by transferring the smallest width's LR.
- **Pre-Registered Hypothesis**: CLM-019.
- **Independent Variables**: Parametrization, width, LR, Adam $\epsilon$ ($10^{-8}$ vs. $10^{-15}$); depth (4 vs. 16) as a secondary axis.
- **Dependent Variables**: Final validation loss per (width, LR), fitted argmin LR, transfer loss gap, coordinate-check activation RMS change.
- **Break & Falsify**: Remove only the output multiplier from μP and show the optimum drifts again.
  - Change depth at fixed width and test whether μP's optimum moves (it is not designed for depth
  - CLM-018).
  - The hypothesis is falsified if μP's argmin moves more than one grid step across width, or SP's does not move, with seed spread below the shift.
- **Alignment**: Lesson 25.3.
- **Effort Estimate**: 3.5h total.

### LAB C — Inducing and Fixing Logit-Growth Instabilities
- **Hardware**: `COLAB-GPU` for training; `TRACE` for the OLMo-core source trace.
- **Objective**: Train a small decoder without weight decay across an LR grid spanning three orders of magnitude, log max attention logit, attention entropy, mean $\log Z$, loss, and grad norm, and compare baseline, QK-norm, z-loss ($10^{-4}$ and $10^{-5}$), and both.
  - Implement a skip-step rule matching `SkipStepOptimizer.get_step_factor` and complete the pinned source trace.
- **Pre-Registered Hypothesis**: CLM-030.
- **Independent Variables**: LR, QK-norm on/off, z-loss weight, weight decay on/off, warmup length, Adam $\epsilon$.
- **Dependent Variables**: LR sensitivity, leading indicator and its lead time before divergence, final loss, number of skipped steps.
- **Break & Falsify**: Inject a batch of a repeated n-gram sequence at a fixed step and test whether it triggers a spike, whether skip-step catches it, and whether a rollback-and-skip removes it.
  - The hypothesis is falsified if divergence occurs without preceding logit or $\log Z$ growth, or a mitigation does not reduce LR sensitivity beyond seed spread.
- **Alignment**: Lesson 25.4 and Incident 25.1.
- **Effort Estimate**: 3.5h total (source trace counted separately, 1.5h).

### LAB D — Schedules, Mixtures, and Checkpoint Averaging
- **Hardware**: `COLAB-GPU`.
- **Objective**: Compare cosine runs at three budgets against one WSD trunk with three branched decays; average trunk checkpoints and compare with the decayed branch; choose a three-domain mixture at the smallest scale and test rank preservation at 8× compute.
- **Pre-Registered Hypothesis**: CLM-049.
- **Independent Variables**: Schedule (cosine to 10%, cosine to 0, WSD linear, WSD 1-sqrt), decay fraction, averaging window and spacing, mixture weights, scale.
- **Dependent Variables**: Final validation loss per budget with seed spread, compute spent, averaged-checkpoint loss, per-domain and target loss per mixture and scale.
- **Break & Falsify**: Run a cosine schedule for 30% past its $T$ and show the degradation.
  - Average checkpoints from two different seeds and show the failure.
  - The hypothesis is falsified if WSD is worse than cosine beyond seed spread at a budget, averaging does not beat the last trunk checkpoint, or a mixture gap larger than 2× seed spread reverses between scales.
- **Alignment**: Lessons 25.5–25.6.
- **Effort Estimate**: 3h total.

---

## 07 Break / Incident Scenarios

### Incident 25.1 — The Forecast That Missed

- **Incident Symptoms**:
  - A team forecast a 7B run's final loss from six proxy runs (25M–400M) and committed compute. At 60% of tokens, loss is 6% above the forecast curve.
  - Two loss spikes occurred at about 35% and 52% of training. The first recovered within ~200 steps; the second recovered more slowly. Grad norm rose sharply at both.
  - Since the proxies were run, the team (a) switched the mixture to add 20% more code, (b) moved the tokenizer to a larger vocabulary, (c) changed from cosine to WSD for the target only, (d) disabled z-loss "for speed", and (e) widened the model from the proxy's aspect ratio without μP.
  - Proxy losses were taken at intermediate checkpoints of each proxy's cosine schedule.
- **Diagnostic Protocol (Task)**:
  1. *Formulate Competing Hypotheses*:
     - forecast invalid because proxies were not decayed (schedule confound);
     - forecast invalid because the target is in WSD's stable phase, which runs above a decayed curve by design;
     - invariant change: mixture or tokenizer;
     - learning rate not transferred (SP, wider target);
     - output-logit drift after z-loss removal;
     - attention-logit growth;
     - data-triggered spikes;
     - genuine extrapolation error within seed noise.
  2. *Rank Initial Plausibility*: Use the change list, but note that (c) alone predicts a gap above a decayed forecast without any defect, and that several changes interact.
  3. *Identify Missing Evidence*: Proxy and target manifests; LR at each compared checkpoint; per-domain loss; max attention logit and $\log Z$ histories; data positions of spike batches; seed spread at the largest proxy; whether the forecast curve represents decayed or undecayed loss.
  4. *Design Discriminating Tests*:
     - Branch a short decay off the current trunk and compare the decayed loss with the forecast.
     - Refit the proxies using decayed endpoints only.
     - Re-run the two largest proxies with the new tokenizer and mixture.
     - Plot $\log Z$ and max attention logit around both spikes; replay the spike batches from the pre-spike checkpoint with and without z-loss.
     - Run a short LR sweep at a mid-size width to locate the target's LR optimum under SP.
  5. *Execute Causal Diagnosis*: Report how much of the 6% each test explains, which causes interact, and what remains unexplained.
  6. *Prescribe Mitigation and Prevention*: Re-enable z-loss and add QK-norm if logits drifted
    - rollback-and-skip for data-triggered spikes
    - refit with decayed, invariant-matched proxies
    - adopt μP or per-layer LRs for future proxy work
    - manifest checks that block invariant changes between proxy and target.
  7. *Remeasure*: Decayed-branch loss versus the refit forecast with its interval, $\log Z$ and attention-logit histories, and the spike count over the next 10% of tokens.

---

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem: Planning a Domain-Specialized Base Model

A company will pretrain a base model for code and technical documentation.

Constraints:
- **Compute.** $10^{23}$ training FLOPs.
- **Data.** 600B unique tokens after Module 08 dedup and decontamination: 250B code, 350B web/technical text.
- **Serving.** Expected 2×10^12 inference tokens over the model's lifetime.
- **Proxy budget.** 3% of the target compute for all proxy work.
- **Architecture.** Standard attention (not MLA); the team uses AdamW.
- **Reporting.** Leadership wants the forecast loss "with a guarantee."

**Required Deliverables**:
1. Allocation under both the Hoffmann and Besiroglu fits, then an inference-aware revision, with every assumption stated. Reference check: at $10^{23}$ the fits give ≈14.6B/1.14T and ≈29.4B/0.57T respectively.
2. Repetition plan: epochs per domain implied by your token count and the effective-token penalty from the data-constrained law.
3. Proxy plan within the 3% budget: sizes, seeds, matched schedules (or WSD branches), invariants held, and the forecast tolerance with its basis.
4. Parametrization and LR plan: μP or SP with per-layer LRs, the proxy sweep, and Adam $\epsilon$.
5. Stability stack and monitoring: QK-norm, z-loss weight, warmup, the signals logged, skip-step or rollback policy, with the pinned OLMo-core trace as reference.
6. Schedule: cosine or WSD, decay length and floor, and which checkpoints are valid forecast points.
7. Mixture: proxy search method, rank-preservation test across scale, and the decision rule if the ranking does not transfer.
8. A response to "guarantee": the forecast interval, the conditions that void it, and the monitoring that would detect a miss early.
9. Diagnosis and remediation for Incident 25.1.

## 09 Required Evidence & Rubric

### Required Artifact: Production Source Trace
Trace z-loss computation, skip-step decision, the OLMo 2 model config's QK-norm and norm-placement defaults, the OLMo 2 7B training script's z-loss weight and schedule, and `WSD.get_lr` / `CosWithWarmup.get_lr` at the pinned OLMo-core commit.

- State what was statically inspected and what, if anything, was executed, and list the call paths not traced.

### Rubric Dimensions
- **Allocation Reasoning**:
  - *Insufficient* quotes a tokens-per-parameter rule.
  - *Competent* derives allocation from a stated loss model and explains at least two confounds.
  - *Strong* compares fits, adds inference cost, and shows how flat the loss is near the optimum.
- **Forecast Validity**:
  - *Insufficient* reports an in-range fit.
  - *Competent* forecasts with an interval from matched-schedule proxies.
  - *Strong* lists invariants, quantifies seed noise, accounts for repetition, and names the observation that would void the forecast.
- **Parametrization**:
  - *Insufficient* copies a proxy LR.
  - *Competent* implements μP with a coordinate check.
  - *Strong* shows SP drift, explains depth limits, and justifies μP versus per-layer SP.
- **Stability Diagnosis**:
  - *Insufficient* lowers the LR after divergence.
  - *Competent* logs logit signals and applies a matching mitigation.
  - *Strong* identifies the leading indicator, separates logit-growth from data-triggered spikes, and ties mitigations to pinned source.
- **Schedules, Mixtures, Averaging**:
  - *Insufficient* compares undecayed checkpoints or declares mixture winners inside noise.
  - *Competent* uses decayed comparison points and seed spread.
  - *Strong* plans WSD branches by cost, tests mixture transfer across scale, and states the basin assumption for averaging.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence |
|---|---|---|---|---|
| Compute-optimal allocation | 25.1 | LAB A | Deliverable 1 | Allocation table under both fits; inference-aware revision |
| Scaling-law forecast and validity | 25.2 | LAB A | Deliverables 2, 3, 8; Incident steps 1–4 | Fits, prediction interval, invariant list, repetition analysis |
| HP transfer (SP vs μP) | 25.3 | LAB B | Deliverable 4; Incident step 4 | LR-optimum plots per width; coordinate check |
| Instability diagnosis and source trace | 25.4 | LAB C | Deliverable 5; Section 09 artifact; Incident steps 3–7 | Logit/log Z traces, LR sensitivity, OLMo-core trace |
| Schedule design | 25.5 | LAB D | Deliverable 6; Incident step 4 | Branch plan with cost; cosine vs WSD losses |
| Mixture optimization and averaging | 25.6 | LAB D | Deliverable 7 | Rank-preservation test; averaged vs decayed losses |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria
A learner successfully completing Module 25 must be able to:
1. Allocate a compute budget between parameters and tokens under a stated loss model, including inference demand, and explain why Kaplan and Chinchilla disagree.
2. Fit a scaling law on proxies, forecast a held-out run with an interval, and state the conditions that invalidate the forecast, including data repetition.
3. Implement μP, verify it, and predict when a learning rate will not transfer under SP.
4. Instrument, diagnose, and mitigate attention-logit growth, output-logit drift, and loss spikes, and trace the mitigations in pinned source.
5. Choose cosine or WSD with its budget consequences and identify which checkpoints are comparable.
6. Optimize a data mixture on proxies, test its transfer across scale, and use checkpoint averaging with a stated basin assumption.

### Module Wrap-Up (Final Mental Model Reconstruction)
- **The Core Invariant**: A forecast from small runs is valid only while the procedure that produced the small runs (counting, schedule, parametrization, data, tokenizer, stability stack) is the procedure of the large run. Every published disagreement in this module is a broken invariant.
- **The Planning Path**: budget and data → allocation under a fitted loss → proxy sweep with matched schedules and μP → forecast with interval and voiding conditions → stable run with logit monitoring → decay and averaging → compare decayed loss with forecast.
- Instabilities are logit growth until shown otherwise, but data-triggered spikes are a separate class.
  - Schedules decide which checkpoints mean anything.
  - Mixtures are hyperparameters that may not transfer.
  - Module 26 takes the chosen configuration and makes it fit and run across many devices
  - Module 19 adapts the result.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
