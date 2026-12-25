# Vision-Language Module 07 — Multimodal Data Mixtures, Forgetting, and Preference Tuning

## 00 Why This Module Exists

A VLM's training data is never one dataset. It is a list of sources (web captions, synthetic dense captions, VQA, OCR, grounding, charts, text-only chat) plus a rule that decides how often each source is drawn. That rule is a hyperparameter with large effects, and it is the part of a VLM recipe most often copied without measurement.
- The same 665K-sample list can teach a model to describe images or to answer "Yes." to everything, depending on response formats and sampling. The same replay share can protect math or not, depending on which text source is replayed.
- Synthetic captions can add detail or import a captioner's hallucinations. Preference tuning can reduce hallucination or learn a text-only preference that ignores the image.
- None of this shows up in the training loss. It shows up as a benchmark that rose while the assistant got worse, a text skill that quietly fell, or a source that contributed no gradient at all.

```mermaid
flowchart LR
    S1["web captions"] --> M["mixture rule: weights, caps, repeats"]
    S2["synthetic captions"] --> M
    S3["VQA / OCR / charts / grounding"] --> M
    S4["text-only chat and reasoning"] --> M
    M --> B["batches: samples -> supervised tokens"]
    B --> SFT["pretraining / SFT"]
    SFT --> P["preference pairs: image, prompt, chosen, rejected"]
    P --> PO["DPO / MPO / mDPO"]
    PO --> E["visual metrics + text-only regression + hallucination"]
```
- Legend: SFT: supervised fine-tuning; DPO: direct preference optimization; MPO: mixed preference optimization (InternVL3); mDPO: conditional multimodal DPO.

*Notation note.*
- $n_i$ is the size of source $i$ (samples unless stated); $p_i$ its sampling probability; $S$ the number of samples drawn in a run; $e_i = p_i S / n_i$ its effective epochs.
- $\alpha$ is the sampling exponent ($p_i \propto n_i^{\alpha}$). DataComp-VLM writes the same family with a temperature $T = 1/\alpha$; this module converts every DataComp-VLM value to $\alpha$.
- $\bar t_i$ is the mean number of supervised (loss-bearing) tokens per sample of source $i$.
- $\beta$ is the DPO KL coefficient. $u(y \mid m) = \log \pi_\theta(y \mid m,q) - \log \pi_{\text{ref}}(y \mid m,q)$ is a log-ratio with image $m$ and prompt $q$.
- $r$ is the text-only replay share.

Scope boundaries:
- Staged training (align → SFT → unfreeze), chat templates, image placeholders and loss masks belong to Vision-Language Module 06. This module uses the loss mask as a given and only asks how much supervised signal each source contributes.
- Measuring hallucination (CHAIR, POPE) belongs to Vision-Language Module 10; this module cites hallucination numbers only to judge data and preference recipes.
- Benchmark scoring contracts, contamination statistics and confidence intervals for model comparison belong to Vision-Language Module 11.
- Contrastive pretraining data curation (CLIP/SigLIP filtering) belongs to Vision-Language Module 03; DPO/RLHF systems engineering in general belongs to core [Module 27](../../advanced-ai-engineering/27-rl-post-training-systems/README.md).

**Research cutoff:** 2026-12-22.
- Papers were read from PDF text extraction on 2026-12-22 at the sections named in the registry. Table numbers taken from text extraction are labelled author-reported. Four items left open on 2026-12-22 were resolved on 2026-12-23 from the arXiv HTML versions and, for mDPO, the released code (CLM-032): Cambrian-7M category shares; the Srivastava et al. Table 3 column mapping; DataComp-VLM mix percentages are sample shares, not token shares; mDPO's degraded image keeps 1–20% of the image area.
- DA-DPO (arXiv 2601.00623) was read at abstract level only. Eagle 2 and LLaVA-OneVision were read in excerpts.
- Source files were read at pinned commits of haotian-liu/LLaVA, LLaVA-VL/LLaVA-NeXT, OpenGVLab/InternVL, allenai/molmo and huggingface/trl on 2026-12-22. Nothing was executed.

**Module Orientation**

- **Engineering problem:** design, audit and debug the data mixture and the preference stage of a VLM so that visual gains, text-only skills and grounding in the image are all measured, not assumed.
- **What you will do:**
  - turn a list of sources into sampling probabilities, effective epochs and supervised-token shares;
  - choose between proportional, temperature/square-root and capped sampling and predict what each does to small and large sources;
  - place caption, interleaved, instruction and text-only data across stages and scale, using published ratios as reference points;
  - audit synthetic captions for detail, hallucination and real effect;
  - measure forgetting of text skills as a paired difference and pick learning-rate, LoRA and replay levers;
  - build a text-only replay arm and find its non-monotone optimum;
  - write DPO, reward-model and conditional-preference losses and test whether a preference stage actually uses the image.
- **Environment:** Python 3.10+, PyTorch, a small open VLM (≤2B LLM) with a LLaVA-style or Molmo-style data loader, and TRL for preference training. The arithmetic check runs on CPU with the standard library. LAB A is CPU-only; LABs B–E need one GPU for small-model runs or can be done on supplied logs.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to their model, data, scale and evaluation suite.
- **If You Only Have One Week**: Lessons 7.1, 7.5 and 7.7. They cover the sample-versus-token ledger, how forgetting is measured and moved, and how a preference stage can ignore the image. Sampling rules, ratios, synthetic data and replay build on those three.

## 01 Baseline Assumptions

- Core [Module 00](../../advanced-ai-engineering/00-scientific-ai-engineering/README.md): experimental units, paired comparisons, uncertainty and causal diagnosis.
- Core [Module 08](../../advanced-ai-engineering/08-ai-data-engineering/README.md): data provenance, deduplication and contamination checks.
- Core [Module 19](../../advanced-ai-engineering/19-model-adaptation/README.md): fine-tuning, LoRA and learning-rate schedules.
- Vision-Language Module 05 (encoder-projector-LM blueprint) and Module 06 (stages, chat templates, loss masks with `IGNORE_INDEX`).
- Mathematical prerequisites: probability distributions over a finite set, expectations, logistic and log-sigmoid functions, KL divergence, and the binomial standard error.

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
  security: SELECTIVE
  economics: SELECTIVE
  architecture_tradeoff: SELECTIVE
  research_connection: REQUIRED

estimated_effort:
  instruction: 7h
  guided_practice: 3.5h
  labs: 17h
  assessment: 3h
  source_trace: 2h
  total: 32.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 17h (3h + 3h + 3h + 4h + 4h). The 2h source-trace budget covers the LLaVA, LLaVA-NeXT, InternVL, Molmo and TRL loaders and losses together.

The learner must be able to write any mixture as probabilities, epochs and supervised-token shares; predict and measure the effect of a sampling rule; defend a caption/instruction/text ratio as workload-dependent with sources on both sides; quantify forgetting with paired intervals; choose replay by measurement; and show that a preference stage conditions on the image.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    SRC["sources: size n_i, type, answer length"] --> RULE["sampling rule: proportional, alpha, cap, repeat"]
    RULE --> LEDGER["ledger: p_i, epochs e_i, token share"]
    LEDGER --> RATIO["type ratios: caption / interleaved / instruction / text"]
    RATIO --> STAGE["where in training: LLM pretraining, VLM pretraining, SFT"]
    SYN["synthetic captions and QA"] --> SRC
    STAGE --> FORGET["forgetting: text skills, perception, style"]
    FORGET --> LEVERS["levers: LR, LoRA, replay, data-hybrid"]
    LEVERS --> PREF["preference stage: DPO, RM + KL, mDPO, MPO"]
    PREF --> CHECK["image-conditioning check + text regression"]
```
- Legend: RM: reward model; LR: learning rate; LoRA: low-rank adaptation.

Keep four loss boundaries separate:

1. **Ledger loss:** the run trained on a different mixture than the one written down (wrong unit, a source silently masked, a repeat factor nobody computed).
2. **Allocation loss:** the ledger is right, but the allocation is wrong for this model size, token budget or target skill.
3. **Retention loss:** visual skill rose and a text or perception skill fell, and nobody measured the second.
4. **Preference-conditioning loss:** the preference stage moved style or length, or learned a text-only preference, instead of grounding answers in the image.

The learner should be able to name which boundary a given symptom crosses before changing any weight.

## 04 Lessons

### Lesson 7.1 — The Mixture Is a Sampling Distribution: Sources, Samples, and Supervised Tokens

**Engineering Question:** When a recipe says "we trained on these 10 datasets", what distribution did the model actually see, counted in samples and in supervised tokens?

**Concepts & Definitions:**
- **Data mixture:** a set of sources with sizes $n_i$ and a rule producing sampling probabilities $p_i$. LLaVA-1.5's 665K SFT mix lists LLaVA 158K, ShareGPT 40K, VQAv2 83K, GQA 72K, OKVQA 9K, OCRVQA 80K, A-OKVQA 66K, TextCaps 22K, RefCOCO 48K and VG 86K (Table 7, "Total 665K"); App. A.2 says "All data splits are concatenated together and sampled with the same probability" (**O**, CLM-001).
- **Concatenation sampling:** concatenating and shuffling makes $p_i = n_i/\sum_j n_j$, proportional sampling. LLaVA-Instruct-158K itself is 58K conversations, 23K detailed descriptions and 77K complex reasoning, uniformly sampled (**O**, CLM-001).
- **Effective epochs:** $e_i = p_i S / n_i$; under concatenation every source has the same $e_i$.
- **Supervised-token share:** the share of loss-bearing tokens from each source, $p_i \bar t_i / \sum_j p_j \bar t_j$. It differs from the sample share whenever answer lengths differ (**D**, CLM-025).
- **Loss reduction:** how token losses are averaged. InternVL's `len2weight` returns weight 1 per token for `'token'` (the default), $1/x$ for `'sample'` and $1/\sqrt{x}$ for `'square'`, where $x$ is the sample's token count (**O**, CLM-004).
- **Response-format prompt:** an instruction appended to short-answer data, such as "Answer the question using a single word or phrase.", so that the model learns when to be terse (**O**, CLM-001).

**Mechanism Explanation:**
- The gradient sees tokens, not datasets. With per-token loss averaging, a source of long answers carries more of the gradient than its sample count suggests, and a source of one-word VQA answers carries less.
- Short-answer academic VQA is cheap to include and dominates by sample count in LLaVA-1.5 (VQAv2, GQA, OCRVQA, A-OKVQA together are 301K of 665K). Without format prompts, the model cannot tell when a one-word answer is wanted; with them, the prompt carries that decision (**O**, CLM-001).
- A source can also contribute zero gradient while it is "in" the mixture. In LLaVA's `preprocess_v1`, if the tokenized length of the templated conversation does not match the expected length, the whole target is set to `IGNORE_INDEX` (`-100`) and only a warning is printed (**O**, CLM-002). One badly templated source is then present in the sample ledger and absent from the token ledger.
- Code trace of the masking path at the pinned LLaVA commit (`llava/train/train.py`, static reading) (**O**, CLM-002):

```text
preprocess_v1 (L414)
  build conversation with the template -> tokenize -> targets = input_ids.clone()
  for each turn: mask the instruction part with IGNORE_INDEX (-100)
  if cur_len != total_len:                      # L486-491
      target[:] = IGNORE_INDEX                  # every label of the sample is dropped
      print("WARNING: tokenization mismatch: ... (ignored)")
```
- LLaVA-1.5 §5.1 reports that "with only 50% of the samples, the model still maintains more than 98% of the full dataset performance" (author-reported) (**O**, CLM-001). A mixture is not a fixed point: many samples are redundant, and halving them is a legitimate experiment.

**Quantitative Model / Derivation:**

$$
p_i = \frac{w_i}{\sum_j w_j}, \qquad e_i = \frac{p_i S}{n_i}, \qquad \tau_i = \frac{p_i\,\bar t_i}{\sum_j p_j\,\bar t_j}
$$

where:
- $w_i$ is the unnormalized weight of source $i$ ($w_i = n_i$ for concatenation);
- $S$ is the number of samples drawn; $e_i$ the effective epochs of source $i$;
- $\bar t_i$ is the mean supervised tokens per sample after the loss mask (Vision-Language Module 06);
- $\tau_i$ is the supervised-token share under per-token loss averaging.

Step by step:
1. List sources with $n_i$ and pick weights $w_i$.
2. Normalize to $p_i$; check $\sum_i p_i = 1$.
3. Compute $e_i$ for the planned $S$; any $e_i > 1$ means repetition.
4. Measure $\bar t_i$ from decoded masks, not from raw text length.
5. Compute $\tau_i$. Report both $p_i$ and $\tau_i$.

**Break cases:**
- A loader prints "WARNING: tokenization mismatch" and continues: the source is in $p_i$ but has $\bar t_i = 0$ (**O**, CLM-002, CLM-023).
- Two loaders that both say "mix these files" sample differently: LLaVA concatenates (proportional), Molmo draws by weights, InternVL can resample by $\sqrt{n_i}$ (Lesson 7.2).
- Switching loss reduction from `'token'` to `'sample'` silently changes every $\tau_i$ without touching the data files (**O**, CLM-004).

**Worked Example (LLaVA-1.5 665K and an invented answer-length table):**
- Table 7 rows sum to 664K, one less than the printed total because of rounding (**O**, CLM-001).
- ShareGPT (40K) is the only text-only source by this module's classification: $40/665 = 6.0\%$ of samples (**D**, CLM-025).
- Invented ledger at $p = (0.473, 0.334, 0.193)$ for captions, visual instructions and text-only (these probabilities come from Lesson 7.2) with mean supervised tokens $(60, 20, 150)$: products $(28.4, 6.7, 28.9)$, token shares $(0.443, 0.104, 0.452)$. Text-only is 19% of samples and 45% of supervised tokens (**D**, CLM-025).

**Knowledge Check:** Why can two runs with identical data files have different supervised-token shares? Why does a tokenization-mismatch warning change the mixture?

**Guided Practice:** (a) With the same $p$, change the text-only mean to 50 tokens and recompute $\tau$. (b) For your own SFT mix, decode 200 masked samples per source and fill a ledger: $n_i$, $p_i$, $e_i$, $\bar t_i$, $\tau_i$, and the count of fully masked samples.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Products $(28.4, 6.7, 9.65)$, shares about $(0.635, 0.150, 0.216)$.
  - (b) A ledger whose $p_i$ sum to 1, with $\bar t_i$ measured from decoded labels and a non-empty "fully masked" column (zero is a measured value, not a default).
- *Common Failure*: Reporting the mixture by sample count while the loss averages per token.
- *Diagnostic Hint*: Count labels not equal to `-100` per source over a few hundred batches; a source with zero is a ledger loss, not a data-quality problem.
- *Concept to Revisit*: Loss mask and `IGNORE_INDEX` (Vision-Language Module 06).

**Learning Outcome:** Write any mixture as probabilities, epochs and supervised-token shares, and detect a source that contributes no gradient.

*(Effort: 60m instruction, 30m practice)*

### Lesson 7.2 — Temperature Sampling, Per-Source Caps, and Repetition

**Engineering Question:** When sources differ in size by 100x, should small sources be up-sampled, large ones capped, or neither, and how do you know?

**Concepts & Definitions:**
- **Temperature (exponent) sampling:** $p_i \propto n_i^{\alpha}$. mT5 uses it to "boost" low-resource languages, notes prior values 0.7, 0.3 and 0.2, and uses $\alpha = 0.3$ (**O**, CLM-006). It is an NLP rule carried into VLM loaders, not a VLM finding.
- **Square-root sampling ($\alpha = 0.5$):** Molmo samples "datasets at rates proportional to the square root of their size, with manual down weighting of some very large synthetic datasets", and up-weights pointing data (**O**, CLM-005).
- **Per-source cap:** keep at most $t$ samples from each source. Cambrian-1 reports that "a threshold between 250k and 350k work the best" in its Table 7 setting (**O**, CLM-007).
- **Repeat factor / subsample:** a per-file multiplier. InternVL's `repeat_time` below 1 keeps the first fraction of the file (`raw_data[:int(len*repeat_time)]`, not a random subset); above 1 it must be an integer and the list is repeated (**O**, CLM-004). LLaVA-NeXT's YAML loader accepts `all`, `first:N`, `end:N`, `random:N` and `N%` per file before concatenating (**O**, CLM-003).
- **Data repetition:** effective epochs above 1. DataComp-VLM reports that each doubling of repetition of instruction data costs roughly 0.5–1.0 points of Core Avg (author-reported) (**O**, CLM-008).

**Mechanism Explanation:**
- $\alpha < 1$ shrinks large sources more than small ones because $n^\alpha$ grows slower than $n$. At fixed $S$, the small source is repeated and the large one is no longer seen once. Flattening is therefore a trade: diversity of skills against repetition of the small sources and under-use of the large ones.
- Molmo implements the rule as a mixture of mixtures: each group gives every member weight $\sqrt{\text{size}}$, where `size` can be overridden per dataset, then scales the group by its own `rate`; the iterator draws a batch's sources with `rng.choice(..., p=self.mixture_rates)`, or, with `stratify`, picks the most under-represented source each step (**O**, CLM-005). The override is how "manual down weighting" is expressed in code.
- InternVL offers $\sqrt{n_i}$ resampling behind `use_data_resampling`, which defaults to False; with it off and no packing, sources are concatenated (proportional) (**O**, CLM-004). Reading a paper that says "square-root sampling" does not tell you what the released config does.
- DataComp-VLM tested the exponent directly at small scale on a balanced mix with $T \in \{0.5, 0.8, 1, 2, 4\}$: $T=1$ (length-proportional) was near-optimal, $T=2$ ($\alpha = 0.5$) scored 42.4% (−1.7 pp) and $T=4$ ($\alpha = 0.25$) 40.0% (−4.1 pp) (author-reported) (**O**, CLM-009). This contradicts the habit of flattening by default; it does not show flattening never helps a specific skill.
- Caps act only on the largest sources and leave small ones untouched, so they remove dominance without repeating anything.

**Quantitative Model / Derivation:**

$$
p_i(\alpha) = \frac{n_i^{\alpha}}{\sum_j n_j^{\alpha}}, \qquad e_i(\alpha) = \frac{p_i(\alpha)\,S}{n_i}, \qquad n_i^{\text{cap}} = \min(n_i, t)
$$

where:
- $\alpha = 1$ is proportional, $\alpha = 0$ uniform over sources; DataComp-VLM's $T$ equals $1/\alpha$;
- $t$ is the per-source cap applied before proportional sampling;
- $S$ is the total number of samples drawn.

Step by step:
1. Compute $n_i^\alpha$ and normalize.
2. Multiply by $S$ and divide by $n_i$ for epochs; flag sources above about 4 epochs (DataComp-VLM saw gradual loss up to ~4x and clear degradation at ~8x, author-reported) (**O**, CLM-008).
3. For a cap, replace $n_i$ by $\min(n_i, t)$ and sample proportionally.
4. Then compute supervised-token share (Lesson 7.1); the exponent acts on samples, the gradient on tokens.

**Break cases:**
- A paper's "sqrt sampling" reproduced with the loader's default (proportional): the mixture differs by up to 2x per source with no error.
- `repeat_time: 0.5` on a file sorted by difficulty or source: the "subsample" is the first half, a biased slice (**O**, CLM-004).
- `random:N` in LLaVA-NeXT uses `random.shuffle` without a visible seed in the code read: two runs can train on different subsets (**O**, CLM-003).
- $\alpha$ tuned at a small proxy scale and carried to a larger run: mixture rankings can flip with scale (Lesson 7.3).

**Worked Example (sources 600K, 300K, 100K; $S = 10^6$):**

| rule | $p$ | epochs |
|---|---|---|
| $\alpha = 1$ | (0.600, 0.300, 0.100) | (1.00, 1.00, 1.00) |
| $\alpha = 0.5$ | (0.473, 0.334, 0.193) | (0.79, 1.11, 1.93) |
| $\alpha = 0.3$ (mT5) | (0.417, 0.339, 0.244) | (0.70, 1.13, 2.44) |
| $\alpha = 0$ | (0.333, 0.333, 0.333) | (0.56, 1.11, 3.33) |
| cap $t = 300$K | (0.429, 0.429, 0.143) | each capped sample seen 1.43x |

At $\alpha = 0.5$ the 100K source is seen almost twice and the 600K source is no longer seen in full. With a 300K cap, 300K of the 600K samples are never used; the remaining capped pool is drawn with equal probability per sample (**D**, CLM-024).

Hypothesis for LAB B: at a fixed token budget, $\alpha < 1$ raises the metric tied to the smallest source and lowers the aggregate at small scale, and the sign of the aggregate effect can change with scale (**H**, CLM-029).

**Knowledge Check:** Why does a per-source cap never repeat a sample while $\alpha < 1$ does? What does DataComp-VLM's $T = 2$ correspond to in mT5's notation?

**Guided Practice:** (a) For sizes (2M, 500K, 100K) and $S = 2$M, compute $p$ and epochs at $\alpha = 0.5$ and with a 300K cap. (b) Read your loader's mixture code and write down, with file and line, which rule it applies by default and which config key changes it.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\alpha=0.5$: $p \approx (0.580, 0.290, 0.130)$, epochs $\approx (0.58, 1.16, 2.59)$; cap: pool (300K, 300K, 100K), $p \approx (0.429, 0.429, 0.143)$, $S/700\text{K} \approx 2.86$ passes over the capped pool.
  - (b) A cited line such as InternVL `use_data_resampling` (default False) or Molmo `np.sqrt(size)`.
- *Common Failure*: Copying a paper's sampling sentence without checking the config that produced its checkpoint.
- *Diagnostic Hint*: Log the realized source counts of the first 10K samples and compare with $p$; any loader surprise shows up there.
- *Concept to Revisit*: Effective epochs (Lesson 7.1).

**Learning Outcome:** Choose and implement proportional, exponent and cap rules, predict their epochs, and verify them from loader logs.

*(Effort: 60m instruction, 30m practice)*

### Lesson 7.3 — Ratios Across Stages and Scale: Caption, Interleaved, Instruction, and Text

**Engineering Question:** What share of caption, interleaved, instruction and text-only data should each stage use, and why do published answers disagree?

**Concepts & Definitions:**
- **Type ratio:** the share of each data type, independent of which datasets fill it.
- **MM1 reference:** the base pretraining ablation mix was 45% captions, 45% interleaved and 10% text-only; Data Lesson 3 calls a caption/interleaved/text ratio of 5:5:1 "a good balance" (author-reported) (**O**, CLM-010).
- **InternVL3 native pretraining:** language and multimodal data in one pretraining stage at "a 1:3 ratio of language to multimodal data", about 200B tokens (50B language, 150B multimodal), followed by SFT and then MPO (author-reported) (**O**, CLM-011).
- **DCVLM-Baseline:** "10% image-caption pairs, 5% multimodal documents, 15% text-only, and 70% multimodal instruction-tuning data" (author-reported) (**O**, CLM-008). These are **sample shares**. The limitations section says the paper "operationalized data mixing at the sample level, i.e. we fix the data type ratios based on the number of samples" (**O**, CLM-032). Because sample lengths differ by type, the token shares are very different (worked example below).
- **Scale-aware mixing:** DataComp-VLM's finding that "mixture rankings established at small scale do not transfer reliably to larger scales" (**O**, CLM-008).
- **Pretraining-time image data:** Keh et al. add image-caption data to LLM pretraining (90% text, 10% captions) at different checkpoints of a 1B-scale model (**O**, CLM-012).

**Mechanism Explanation:**
- Captions teach alignment of visual features to words. Interleaved documents teach multi-image and long-context use. Instruction data teaches the task format. Text-only data keeps the LLM's language prior in distribution.
- DataComp-VLM fixed text-only at 15% and documents at 5% and swept the caption/instruction axis across 1B/2B/4B models and 6.25B/12.5B/25B tokens. The instruction-heavy mix (10/70) started as the worst at 1B × 6.25B and became the best at 2B × 25B and 4B × 25B; at small scale the caption-heavy mix (65/15) won (author-reported) (**O**, CLM-008). The 15% text share is a fixed setting, not a measured optimum.
- Keh et al. report the opposite direction for one specific question. In their 1B setup, image instruction data in the image-text share of pretraining lowered vision-language results: "The presence of image instruction tuning data in pre-training harms downstream evaluations", although it slightly helped text-only tasks (author-reported) (**O**, CLM-012).
- The two results are not a contradiction to be resolved by picking a winner. They differ in scale (1B models and 28B tokens versus up to 4B and 25B in a scaling grid), in where instruction data enters (inside 10% of an LLM pretraining run versus 70% of a VLM training mix on a pretrained LLM), and in evaluation protocol. Teach the choice as WORKLOAD-DEPENDENT and validate it at more than one point of your own scaling ladder (**O**, CLM-008, CLM-012).
- When images enter matters too. Keh et al. report that adding images at 80% of LLM pretraining helps vision and keeps text high, that adding them from scratch hurt both at their scale, and an average 2% gain over six tasks for 1B against adding vision to a finished LLM (author-reported) (**O**, CLM-012). Han et al. find that the LLM's text-only mixture already shapes later VQA, with best results near 60% reasoning and 15% visual-world text in 30B-token blends for a 3B LLM (author-reported) (**O**, CLM-012).
- Stage-1 alignment data (data-mix angle only; staging itself is Vision-Language Module 06): Prismatic reports that single-stage training (no projector-only stage on caption data) maintains or improves aggregate performance and saves 20–25% of training cost, while Cambrian-1 Finding 3 reports that "Two-stage training is beneficial; more adapter data further improves results" with 0, 0.5M and 1.2M adapter samples (author-reported) (**O**, CLM-013). For the mixture designer this means a caption-alignment set is a budget line to ablate, not a fixed requirement or a known waste. The two studies differ in encoders and data; Cambrian tests non-language-supervised encoders as well.

**Quantitative Model / Derivation:**

$$
B_k = f_k\,B, \qquad f_k = \frac{a_k}{\sum_j a_j}, \qquad f_k^{\text{tok}} = \frac{s_k\,\bar L_k}{\sum_j s_j\,\bar L_j}, \qquad \text{rank}_{(N,D)}(\text{mix}) \neq \text{rank}_{(N',D')}(\text{mix}) \text{ in general}
$$

where:
- $B$ is the total token budget of a stage and $f_k$ the token share of type $k$, $B_k$ its budget;
- $a_k$ are ratio parts (5:5:1 or 1:3);
- $s_k$ is a published **sample** share and $\bar L_k$ the mean tokens per sample of type $k$ (all tokens, including visual tokens, when $B$ counts all tokens); $f_k^{\text{tok}}$ converts sample shares to token shares;
- $(N, D)$ is model size and token budget; the last statement is DataComp-VLM's empirical crossover, not a theorem.

Step by step:
1. Find the unit of the published ratio (samples or tokens) in the paper's text, not from the figure.
2. Convert it into token shares: directly for token ratios, through $\bar L_k$ for sample ratios.
3. Multiply by your budget to get tokens per type, then ask whether your sources can fill each type without exceeding ~4 epochs.
4. Pick at least two scale points and run the candidate mixes at both before choosing.

**Break cases:**
- Copying DCVLM's 70% instruction share into a small proxy run: at 1B × 6.25B that mix was the worst of the three (author-reported) (**O**, CLM-008).
- Filling a 70% instruction share from a small instruction pool: DataComp-VLM's repetition test (described in the text as the benchmark's medium scale) gives Core Avg 51.7 unique, 50.2 at ~2x, 49.8 at ~4x and 48.6 at ~8x, against 50.9 balanced, 50.3 caption-heavy and 48.8 base mix, all unique (author-reported) (**O**, CLM-008).
- Category ratios inside instruction data: Cambrian-1 reports "an excessive OCR ratio compromises general VQA and vision-centric performance". Its released Cambrian-7M instruction mix is, by sample count (Fig. 9), General 33.3%, OCR 27.6%, Language 23.8%, Counting 8.5%, Math 3.2%, Science 2.9% and Code 0.8% (author-reported) (**O**, CLM-032). That is the shipped mix, not the 1.35M-sample pilot mix that ranked best in the ratio ablation (Fig. 11). Language here is text-only instruction data, so text is about a quarter of the samples.

**Worked Example (budget arithmetic):**
- MM1 5:5:1 → 45.5% captions, 45.5% interleaved, 9.1% text-only (**D**, CLM-026).
- InternVL3 1:3 of 200B → 50B language, 150B multimodal (**D**, CLM-026).
- DCVLM-Baseline is a sample mix, so a token budget needs tokens per sample. DataComp-VLM App. E reports pool densities (InternVL-2.5 tokenizer, visual tokens included): captions are 74% of the 3.9B samples and 83% of the 6.0T tokens, so $0.83 \cdot 6.0\text{T} / (0.74 \cdot 3.9\text{B}) \approx 1{,}726$ tokens per sample; documents ~3K, text-only 440, instruction ~2.2K (author-reported) (**O**, CLM-032).
- Assume the drawn samples have the pool-average length of their type. Then an average sample drawn from the 10/5/15/70 mix carries $0.10 \cdot 1726 + 0.05 \cdot 3000 + 0.15 \cdot 440 + 0.70 \cdot 2200 = 172.6 + 150 + 66 + 1540 = 1928.6$ tokens. Token shares are about 8.9% captions, 7.8% documents, 3.4% text-only and 79.9% instruction (**D**, CLM-026).
- At a 200B-token budget that is about 18B, 16B, 7B and 160B tokens. The 15% text-only sample share is only about 3% of tokens. With an invented 2B-token unique instruction pool, 160B is about 80 epochs, far past the ~8x point where the paper saw degradation. So a pool this small cannot fill the mix (**D**, CLM-026).

**Knowledge Check:** Why can Keh et al. and DataComp-VLM both be right about instruction data? What does a crossover between 1B × 6.25B and 2B × 25B imply for a team that only tunes mixtures on a small proxy?

**Guided Practice:** (a) For a 60B-token budget and MM1's 5:5:1, compute tokens per type. (b) Design a two-scale mixture experiment (three mixes × two scale points) for your setting and write which result would change your choice.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) About 27.3B, 27.3B and 5.5B tokens.
  - (b) A 3 × 2 grid with the token budget per cell, epochs per source, and a pre-stated decision rule (for example "pick the mix that wins at the larger point unless it loses more than 1 pp on text-only").
- *Common Failure*: Treating one published ratio as a default and not stating its scale.
- *Diagnostic Hint*: Plot every candidate mix's score against compute; crossing lines mean the small-scale ranking is not a decision.
- *Concept to Revisit*: Effective epochs and repetition (Lesson 7.2).

**Learning Outcome:** Translate published type ratios into budgets, state their scale and conditions, and design a scale-aware mixture comparison.

*(Effort: 60m instruction, 30m practice)*

### Lesson 7.4 — Synthetic and Recaptioned Data: Detail, Hallucination, and Null Results

**Engineering Question:** When does replacing or adding captions and QA written by a model help a VLM, and how do you check that it did?

**Concepts & Definitions:**
- **Synthetic caption:** a caption written by a model (a proprietary VLM or a trained captioner) rather than a human or alt-text. ShareGPT4V collected 100K GPT4-Vision captions (average 942 characters) and expanded them to 1.2M with a captioner trained on them (author-reported) (**O**, CLM-014).
- **Recaptioning:** rewriting the captions of an existing image pool. Li et al. recaptioned 1.3B DataComp-1B images with a LLaMA-3-based model and report gains for CLIP and text-to-image models, not for generative VLM pretraining (author-reported) (**O**, CLM-014).
- **Synthetic knowledge data:** LLaVA-OneVision reports that "almost all (accounting for 99.8%) of the high-quality knowledge data is synthetic" (**O**, CLM-014).
- **Caption hallucination rate:** the share of captions with content not in the image, judged by a model or humans. Zhang et al. report a held-out non-hallucination rate rising from 48.3% to 77.9% for their 7B captioner trained with continuous DPO; on their Table 1, Recap-DataComp-1B has a 29.7% non-hallucination rate (24.9% in the hallucination-rate column) and their recaption of it 73.3% (5.64%) (author-reported, author-run judge) (**O**, CLM-015).
- **Annotation granularity versus resolution:** LLaVA-1.5 §5.2 attributes some hallucination to training annotations more detailed than the input resolution lets the model see (**O**, CLM-001).

**Mechanism Explanation:**
- A synthetic caption is a training target. Its detail becomes the model's detail and its errors become the model's errors. A captioner that mentions a "red umbrella" not in the image teaches the student to mention unseen objects.
- Detail beyond what the student can resolve is a special case: the caption may be true, but at 336 px the student cannot see it, so it learns to produce plausible detail without visual evidence (**O**, CLM-001).
- Gains are conditional. MM1 Data Lesson 4 reports that VeCap synthetic captions, "only 7%" of caption data, gave +2.4% and +4% absolute few-shot gains (author-reported) (**O**, CLM-010). DataComp-VLM App. H.5 rewrote only the DataComp-1B captions (about 30% of its mix; the other sources already had synthetic captions) and reports validation averages of 44.1 for alt-text, 43.2 for synthetic-short and 44.0 for synthetic-spatial (author-reported) (**O**, CLM-009). The correct reading is "recaptioning did not help in that setting", not "recaptioning never helps".
- Synthetic data is now the bulk of instruction and knowledge data in open recipes (LLaVA-OneVision's 99.8%), so its audit is part of the mixture ledger, not an optional extra (**O**, CLM-014).
- Contamination: a teacher that saw your evaluation images, or a synthetic QA set generated from benchmark images, inflates scores. Detection belongs to core Module 08 and Vision-Language Module 11.

**Quantitative Model / Derivation:**

$$
h_{\text{mix}} = \sum_i \tau_i\, h_i, \qquad \Delta h_{\text{mix}} = \tau_s\,(h_s' - h_s)
$$

where:
- $h_i$ is the hallucination rate of source $i$'s targets (from an audit sample);
- $\tau_i$ is its supervised-token share (Lesson 7.1) used as a first-order weight;
- $s$ is the source being recaptioned, $h_s'$ its new rate.

Step by step:
1. Audit a random sample of each synthetic source with the same judge and definition.
2. Weight the rates by token share to estimate how much hallucinated supervision the mixture carries.
3. Predict the change from recaptioning one source, then measure model-level hallucination (Vision-Language Module 10) to see whether the prediction holds.

This is a bookkeeping model, not a prediction of model hallucination; it tells you where hallucinated supervision lives (**D**, CLM-025).

**Break cases:**
- Recaptioning only one source when others are already synthetic: the change is small by construction, and a null result is expected (**O**, CLM-009).
- Comparing hallucination rates across papers with different judges: Zhang et al.'s numbers come from their own judge and metric definition (**O**, CLM-015).
- Dense captions at high detail fed to a low-resolution student (**O**, CLM-001).

**Worked Example (invented token shares, Zhang et al. rates):** a caption source with $\tau_s = 0.30$ carries targets at a 24.9% hallucination rate; recaptioning to 5.64% lowers the token-weighted rate contributed by that source from $0.30 \times 0.249 = 0.0747$ to $0.30 \times 0.0564 = 0.0169$, a reduction of 0.0578 in $h_{\text{mix}}$. If the other 70% of tokens carry 10% hallucinated content, $h_{\text{mix}}$ goes from 0.1447 to 0.0869 (**D**, CLM-025).

**Knowledge Check:** Why can a synthetic caption that is entirely true still teach hallucination? Why is DataComp-VLM's recaptioning result weak evidence against recaptioning in general?

**Guided Practice:** (a) Repeat the worked example with $\tau_s = 0.10$. (b) Audit 100 samples from one synthetic source in your mix: mark each caption as fully supported, contains unsupported content, or unresolvable at training resolution.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Source contribution 0.0249 → 0.0056; with 90% of tokens at 10%, $h_{\text{mix}}$ goes from 0.1149 to 0.0956.
  - (b) A 3-way count with inter-rater notes, the training resolution stated, and examples of the "unresolvable" class.
- *Common Failure*: Citing a synthetic dataset's benefit without stating which sources it replaced and at what share.
- *Diagnostic Hint*: Crop the image to what the training resolution preserves before judging whether a detail is visible.
- *Concept to Revisit*: Supervised-token share (Lesson 7.1).

**Learning Outcome:** Audit synthetic sources for detail and hallucination, estimate their weight in the mixture, and read recaptioning results with their scope.

*(Effort: 60m instruction, 30m practice)*

### Lesson 7.5 — Catastrophic Forgetting of Text and Perception Skills

**Engineering Question:** Which skills does multimodal training cost, how do you measure the loss honestly, and which training levers move it first?

**Concepts & Definitions:**
- **Catastrophic forgetting:** loss of a previously learned skill when training on a new distribution. In VLMs it appears as weaker text-only reasoning, coding or instruction following, and also as lost perception skills.
- **Perception forgetting:** Zhai et al.'s EMT evaluates MLLMs as image classifiers and finds that the vision encoder's classification skill is lost; their §5.2–5.3 report that moderate fine-tuning helps non-target tasks while excessive fine-tuning causes forgetting and answers in the fine-tuning set's style "disregarding the questions" (**O**, CLM-016).
- **NLG versus NLU forgetting:** Srivastava et al. report average forgetting of −0.15 on NLU and 5.31 on NLG (their Table 1 sign convention; negative means text accuracy rose) (author-reported) (**O**, CLM-017). Whether the base or the instruction-tuned LLM forgets more depends on the model family (see below).
- **Task overfitting:** He Li et al. show that narrow fine-tuning on one task template makes the model answer that template regardless of the question: out-of-distribution text on in-distribution images falls from 53.35 to 42.95 even with regularization, and to 5.55 with a class-label distractor (author-reported) (**O**, CLM-018).
- **Answer machine:** Cambrian-1's name for a model that scores well on short-answer benchmarks but replies curtly in chat, attributed to short-answer-heavy mixtures and mitigated with system prompts (**O**, CLM-007).
- **Paired regression:** evaluate base and new model on the same $n$ items; $b$ items lost, $c$ gained; $\Delta = (c-b)/n$ (**D**, CLM-028).

**Mechanism Explanation:**
- Multimodal SFT moves the LLM toward image-conditioned, often short answers. Text prompts that need long reasoning become rarer in training and the corresponding behaviour decays.
- The learning rate is the first lever. He Li et al. report, as Δ pp against zero-shot on two held-out forgetting metrics: full LLM fine-tuning at 1e-5 gives −16.56 and −33.64; LoRA at 1e-4 gives +0.46 and −2.97; full fine-tuning at 1e-6 gives +1.06 and −1.51, while projector-only training at 1e-6 reaches 4.70 pp less target accuracy than full fine-tuning at 1e-5 (Table 1 caption; this one is not measured against zero-shot) (author-reported) (**O**, CLM-018). For reference, LLaVA-1.5's SFT script uses 2e-5 (**O**, CLM-002).
- What is lost depends on the base, and not in one direction. Srivastava et al.'s Table 2 supports "instruction tuning reduces forgetting" for Pythia-1.4B only: base 2.18 against instruction-tuned −1.16. For LLaMA-2 7B it is reversed: base −1.84 against instruction-tuned Vicuna-1.5 −0.36, so the base model forgets less. The paper's prose generalizes from Pythia; use the table (author-reported) (**O**, CLM-017). Measure your own base and instruct candidates before relying on either.
- Regularization is a lever too. In Srivastava et al.'s Table 3 (Pythia-160M, base NL accuracy 32.61), text forgetting (NL Δ, lower is better) is 7.83 for naive fine-tuning, 1.69 for LoRA, 2.68 for mSGM and 2.83 for Soft Targets. Soft Targets has the best vision-language average (10.57, against 5.29 naive). The text says Soft Targets has "the least linguistic forgetting", but in the table LoRA has the least (author-reported) (**O**, CLM-032). The usual trade appears again: the method that forgets least is not the one that learns the new task best.
- Forgetting is uneven across text skills. In Molmo's Table 13, Qwen2-7B scores MATH 40.3 and the Molmo-7B-D VLM 11.5, while MMLU goes from 70.2 to 64.6 (author-reported) (**O**, CLM-019). A single text average hides a 28.8-point drop on one skill.
- Style forgetting is a separate failure: the model keeps knowledge but answers in the dominant source's format (EMT's "disregarding the questions", Cambrian's answer machine) (**O**, CLM-016, CLM-007).

**Quantitative Model / Derivation:**

$$
\Delta = \frac{c - b}{n}, \qquad \mathrm{SE}(\Delta) \approx \frac{1}{n}\sqrt{b + c - \frac{(b-c)^2}{n}}, \qquad q_U(b+c=0) = 1 - 0.025^{1/n}
$$

where:
- $n$ is the number of items; $b$ items the base got right and the new model wrong, $c$ the reverse;
- $\mathrm{SE}$ is the Wald standard error of the paired difference; use it only when $b + c \ge 20$ (rule of thumb);
- $q_U$ is the exact one-sided 97.5% upper bound on the discordance rate when no item changed, which bounds $|\Delta|$.

Step by step:
1. Score base and candidate on the same frozen item set, per item.
2. Count $b$ and $c$; concordant items cancel.
3. Compute $\Delta \pm 1.96\,\mathrm{SE}$ when discordances are plentiful; otherwise report the exact bound.
4. Report per skill (math, code, knowledge, instruction following), never one average. Comparing models across benchmarks with multiple-testing control belongs to Vision-Language Module 11.

**Break cases:**
- Comparing base and candidate on different item samples: the interval no longer pairs and is much wider.
- No item changed on 500 items: the Wald interval is $[0, 0]$, which falsely claims zero regression; the exact bound is 0.74 points (**D**, CLM-028).
- A text-only evaluation set that overlaps the replay data (Lesson 7.6): forgetting appears to vanish for the wrong reason.

**Worked Example:**
- Paired regression on 500 text items: base correct on 310; $b = 60$, $c = 25$. New correct 275; $\Delta = -0.070$; $\mathrm{SE} = \sqrt{85 - 35^2/500}/500 = 0.0182$; 95% interval $[-0.106, -0.034]$ (**D**, CLM-028).
- Molmo Table 13: MATH 40.3 → 11.5 is −28.8 points; GSM-8K 71.8 → 58.8 is −13.0; HumanEval 47.6 → 36.6 is −11.0; MMLU 70.2 → 64.6 is −5.6 (author-reported inputs) (**D**, CLM-028).

**Knowledge Check:** Why is the learning rate a forgetting lever before data is? Why does a text average hide Molmo's MATH drop?

**Guided Practice:** (a) Compute $\Delta$ and its 95% interval for $n = 1000$, $b = 40$, $c = 30$. (b) For your base and tuned VLM, run per-item text evaluations on four skills and report $\Delta$ per skill with intervals or exact bounds.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $\Delta = -0.010$; $\mathrm{SE} = \sqrt{70 - 0.1}/1000 \approx 0.00836$; interval about $[-0.026, 0.006]$, which includes zero.
  - (b) A per-skill table with $b$, $c$, $\Delta$ and interval; skills with $b+c<20$ reported with the exact bound.
- *Common Failure*: Reporting "text performance preserved" from one averaged benchmark.
- *Diagnostic Hint*: Save per-item correctness for both models; $b$ and $c$ come straight from that table.
- *Concept to Revisit*: Paired comparison (core Module 00).

**Learning Outcome:** Measure forgetting per skill with paired intervals and choose learning-rate and adapter levers before data levers.

*(Effort: 60m instruction, 30m practice)*

### Lesson 7.6 — Text-Only Replay and Data-Hybrid Fine-Tuning

**Engineering Question:** How much text-only (or diverse) data should be mixed back in, which data, and how do you find the share without assuming the curve?

**Concepts & Definitions:**
- **Text-only replay:** keeping a share $r$ of text-only data in a multimodal stage. Published reference points: ~6% of samples in LLaVA-1.5 (ShareGPT), 9.1% in MM1's 5:5:1, 15% of samples fixed in DCVLM, 25% language in InternVL3 pretraining (**O**, CLM-001, CLM-010, CLM-008, CLM-011).
- **Replay source:** what is replayed matters as much as how much. Molmo's Table 13 tests adding the Tulu 3 text SFT set in full and down-sampled to 10% (author-reported) (**O**, CLM-019).
- **Data-hybrid fine-tuning:** mixing diverse instruction data (not necessarily text-only or in-domain images) into a narrow fine-tune. He Li et al. report that raising LLaVA-665K to 50% of the fine-tuning set keeps ImageNet-VQA within about 1 pp of the pure condition while markedly improving the forgetting metric; at 70% there were no further gains (author-reported) (**O**, CLM-018).
- **Pretraining-time mixing:** InternVL3 and Keh et al. put text and images in the same pretraining run rather than repairing text after the fact (**O**, CLM-011, CLM-012).

**Mechanism Explanation:**
- Replay keeps text prompts in distribution for the tuned model. It competes for the same token budget as visual data, so too much replay dilutes visual learning.
- The curve is not known to be monotone. Molmo's Table 13 (columns MMLU, MMLU-Pro, GSM-8K, MATH, ARC-C, HumanEval; then an 11-benchmark multimodal average):

| model | MMLU | MMLU-Pro | GSM-8K | MATH | ARC-C | HumanEval | MM 11-avg |
|---|---|---|---|---|---|---|---|
| Qwen2-7B (LLM) | 70.2 | 42.1 | 71.8 | 40.3 | 87.5 | 47.6 | – |
| Molmo-7B-D | 64.6 | 32.2 | 58.8 | 11.5 | 81.5 | 36.6 | 76.9 |
| + Tulu 3 | 64.9 | 38.6 | 67.7 | 8.3 | 84.5 | 51.2 | 76.9 |
| + Tulu 3 ×0.1 | 65.4 | 37.3 | 71.2 | 27.5 | 84.9 | 55.5 | 77.1 |

(author-reported) (**O**, CLM-019).
- Three lessons from that table: the 10% down-sample beats the full set on five of six text columns, so more replay is not monotonically better; replay does not restore MMLU (65.4 against 70.2); and replay can exceed the base LLM on a skill (HumanEval 55.5 against 47.6), which says the replay set teaches, not only preserves.
- Data-hybrid results say that diversity, not text-only-ness, is what counters task overfitting: OCR-VQA and LLaVA-665K helped where an in-style classification set (Flowers102) gave only marginal gains (author-reported) (**O**, CLM-018).
- Replay is not the first lever. Lesson 7.5's learning-rate and LoRA results come before it; pretraining-time mixing is the structural alternative.

**Quantitative Model / Derivation:**

$$
r = \frac{x + n_{\text{txt}}}{N + x}, \qquad x = \frac{rN - n_{\text{txt}}}{1 - r}, \qquad r_{\tau} = \frac{r\,\bar t_{\text{txt}}}{r\,\bar t_{\text{txt}} + (1-r)\,\bar t_{\text{mm}}}
$$

where:
- $N$ is the current mixture size and $n_{\text{txt}}$ the text-only samples already in it;
- $x$ is the number of text-only samples to add to reach sample share $r$;
- $r_\tau$ is the resulting supervised-token share, with mean supervised tokens $\bar t_{\text{txt}}$ and $\bar t_{\text{mm}}$.

Step by step:
1. Find $n_{\text{txt}}$ in your current ledger.
2. Solve for $x$ at each candidate $r$.
3. Convert to token share; replay with long answers takes much more gradient than its sample share.
4. Run the sweep with total training tokens fixed and per-skill paired $\Delta$ (Lesson 7.5).

**Break cases:**
- Replay data overlapping the text evaluation set: regression "disappears" because of contamination.
- Holding samples fixed instead of tokens: long text replay then lengthens the run and confounds the comparison.
- Replaying a chat set to fix math: Molmo's full Tulu 3 lowered MATH from 11.5 to 8.3 (author-reported) (**O**, CLM-019).

**Worked Example:**
- LLaVA-1.5 already has $n_{\text{txt}} = 40$K of $N = 665$K. To reach DCVLM's 15% sample share: $x = (0.15 \cdot 665 - 40)/0.85 = 70.3$K added text samples (**D**, CLM-028).
- If text answers average 200 supervised tokens and multimodal answers 50, a 15% sample share is a $0.15 \cdot 200 / (0.15 \cdot 200 + 0.85 \cdot 50) = 41.4\%$ token share (invented lengths) (**D**, CLM-028).
- Molmo replay effect on MATH: ×0.1 replay recovers $27.5 - 11.5 = 16.0$ points of the 28.8 lost; full replay loses a further 3.2 (**D**, CLM-028).

Hypothesis for LAB D: with total tokens fixed, per-skill text regression is smallest at an interior replay share and the best share differs by skill (math versus knowledge) (**H**, CLM-030).

**Knowledge Check:** Why can a 10% sample of a replay set beat the full set? Why did data-hybrid training work with images from a different distribution?

**Guided Practice:** (a) Compute $x$ to reach $r = 10\%$ and $r = 25\%$ from the LLaVA-1.5 ledger. (b) Plan a replay sweep $r \in \{0, 5, 10, 25\}\%$ with two replay sources (chat-heavy and math-heavy), fixed tokens, and the evaluation sets you will freeze before running.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $r=10\%$: $x = (66.5 - 40)/0.9 = 29.4$K; $r=25\%$: $x = (166.25 - 40)/0.75 = 168.3$K.
  - (b) A plan with token budgets, overlap checks between replay and evaluation sets, and a pre-stated rule for choosing $r$ per skill.
- *Common Failure*: Pre-registering a monotone curve and reporting the largest $r$ as "safest".
- *Diagnostic Hint*: Plot per-skill $\Delta$ and the visual metric against $r$ on the same axes; an interior minimum in regression is a finding, not noise, if intervals support it.
- *Concept to Revisit*: Supervised-token share (Lesson 7.1); paired regression (Lesson 7.5).

**Learning Outcome:** Size a replay or data-hybrid arm in samples and tokens, choose its source by the skill at risk, and find its share by measurement.

*(Effort: 60m instruction, 30m practice)*

### Lesson 7.7 — Multimodal Preference Tuning: DPO, Reward Models, and Image-Conditioned Pairs

**Engineering Question:** How does a preference stage change a VLM, and how do you make sure it learns preferences that depend on the image?

**Concepts & Definitions:**
- **Preference pair:** (image $m$, prompt $q$, chosen $y_w$, rejected $y_l$). The "data mixture" of a preference stage is the set of pairs and how they were made.
- **DPO:** $L = -\log \sigma\big(\beta\,u(y_w \mid m) - \beta\,u(y_l \mid m)\big)$, as restated in mDPO §2 (**O**, CLM-021). TRL's `DPOConfig` defaults `beta` to 0.1 and `loss_type` to `["sigmoid"]`; the trainer computes `-F.logsigmoid(self.beta * delta_score)`; `DataCollatorForVisionPreference` repeats each example's images for chosen and rejected (**O**, CLM-020).
- **Reward model + KL (RLHF):** LLaVA-RLHF trains a reward model with $-\mathbb{E}[\log\sigma(r(I,x,y_i) - r(I,x,y_{1-i}))]$ on about 10K human preferences (about $3000), optimizes with a per-token KL penalty, and adds factual information to the reward model to reduce reward hacking (author-reported) (**O**, CLM-022).
- **AI feedback:** RLAIF-V generates candidates under deconfounded conditions and scores them by divide-and-conquer AI feedback; it reports 80.7% lower object hallucination and 33.7% lower overall hallucination for a 7B model (author-reported) (**O**, CLM-022).
- **Unconditional preference:** mDPO §2.2 shows that DPO with the image removed performs similarly or slightly better on MMHalBench than DPO with the image, meaning standard multimodal DPO can learn a text-only preference (author-reported) (**O**, CLM-021).
- **Conditional and anchored preference (mDPO):** $L_{\text{mDPO}} = L_{\text{DPO}_m} + L_{\text{CoPO}} + L_{\text{AncPO}}$. CoPO keeps the response fixed and changes the image; AncPO with anchor $\delta$ (default 0) keeps the chosen reward positive (**O**, CLM-021).
- **MPO (InternVL3):** $L = w_p L_p + w_q L_q + w_g L_g$, preference (DPO with KL coefficient $\beta$), quality and generation terms, applied after SFT; InternVL's DPO trainer sums comma-separated `loss_type` entries weighted by `{type}_loss_weight` (**O**, CLM-011).
- **Pair difficulty:** DA-DPO's abstract argues that difficulty imbalance in preference pairs, with easy pairs dominating, causes overfitting, and proposes difficulty-aware weighting (abstract-level reading) (**O**, CLM-022).

**Mechanism Explanation:**
- DPO raises the log-ratio of the chosen response relative to the rejected one. If chosen and rejected differ in ways that a text-only model can detect (length, hedging, mentions of objects that are usually hallucinated), the model can lower the loss without looking at the image. That is mDPO's unconditional-preference finding (**O**, CLM-021).
```mermaid
sequenceDiagram
    participant C as "vision collator"
    participant P as "policy"
    participant R as "frozen reference"
    participant L as "loss"
    C->>P: "image x2, prompt x2, chosen + rejected"
    C->>R: "same batch"
    P->>L: "log pi(y_w|m,q), log pi(y_l|m,q)"
    R->>L: "log pi_ref(y_w|m,q), log pi_ref(y_l|m,q)"
    L->>P: "-log sigmoid(beta * margin), weight sigmoid(-beta * margin)"
```
- Legend: TRL repeats each example's images for the chosen and rejected halves of the batch (**O**, CLM-020); nothing in this path checks that the margin depends on the image.
- CoPO makes the image the only variable: same $y_w$, original image $m_w$ versus a degraded $m_l$. The loss is low only if the model assigns more likelihood to $y_w$ given the right image. mDPO's default $m_l$ is made by "randomly cropping less than 20% of the original image" (Table 3: crop 0–20% beats 20–50%, a random image and MoCo v2 augmentation). The prose does not say whether 20% is kept or removed; the released code does. `crop_images` in `bunny/modeling_bunny_phi.py` calls `v2.RandomResizedCrop(size=image.size()[-2:], scale=(0.01, 0.2))`, so $m_l$ keeps a random 1–20% of the image area and is resized back to the input size (**O**, CLM-032). In that code the path sits behind a flag named `mask_visual_tokens` and the trainer calls the result "imageless", but the image is cropped, not removed. Policy and reference each call the forward pass separately, so each draws its own random crop: $\pi_\theta(y_w \mid m_l)$ and $\pi_{\text{ref}}(y_w \mid m_l)$ are not scored on the same $m_l$, although the paper's equation implies one $m_l$ (static reading) (**O**, CLM-032).
- DPO can lower the chosen response's likelihood as long as the rejected one falls faster. AncPO's anchor penalizes a negative chosen reward (**O**, CLM-021).
- Easy pairs (large margin) have small gradients and contribute little after early training, while hard or noisy pairs dominate later updates; the mix of pair difficulty is a data-mixture question for the preference stage (**D**, CLM-027). DA-DPO's overfitting argument is read at abstract level only (**O**, CLM-022).
- Preference data inherits the mixture problem: a preference set built only from captioning prompts moves captioning behaviour and can still regress text skills; evaluate it with Lesson 7.5's per-skill paired $\Delta$.

**Quantitative Model / Derivation:**

$$
L_{\text{DPO}} = -\log\sigma\big(\beta\,[u(y_w \mid m_w) - u(y_l \mid m_w)]\big), \qquad L_{\text{CoPO}} = -\log\sigma\big(\beta\,[u(y_w \mid m_w) - u(y_w \mid m_l)]\big)
$$

$$
L_{\text{AncPO}} = -\log\sigma\big(\beta\,u(y_w \mid m_w) - \delta\big), \qquad \frac{\partial L_{\text{DPO}}}{\partial d} = -\beta\,\sigma(-\beta d), \qquad L_{\text{RM}} = -\log\sigma\big(r(I,x,y_w) - r(I,x,y_l)\big)
$$

where:
- $u(y \mid m) = \log\pi_\theta(y \mid m,q) - \log\pi_{\text{ref}}(y \mid m,q)$;
- $d$ is the log-ratio margin inside the DPO bracket, $u(y_w \mid m_w) - u(y_l \mid m_w)$;
- $\beta$ is the KL coefficient (TRL default 0.1), $\delta$ the anchor (mDPO default 0);
- $r$ is a learned reward model used by RLHF before a KL-penalized policy optimization.

Step by step:
1. Score chosen and rejected under the policy and the frozen reference, with the same image.
2. Form the margin, scale by $\beta$, apply $-\log\sigma$.
3. For CoPO, rescore the chosen response with the degraded image instead of the rejected response.
4. For AncPO, add the term that is small only when the chosen log-ratio is positive.
5. The gradient weight $\sigma(-\beta d)$ shows which pairs still teach: 0.5 at $d=0$, 0.27 at $d=+10$, 0.73 at $d=-10$ for $\beta = 0.1$.

**Break cases:**
- Chosen and rejected differ mainly in length: the model learns length (RLAIF-V uses length normalization against a short-answer bias) (**O**, CLM-022).
- The preference collator drops or truncates images: TRL issue #7701 reports "tokens: 872, features: 18432" in VLM DPO; issue #8342 reports vision collators never appending EOS for non-conversational data in SFT, DPO and KTO, closed as not planned (**O**, CLM-023).
- A reward model trained without image-grounded facts is hacked by fluent but unsupported answers; LLaVA-RLHF's factual augmentation targets this (**O**, CLM-022).

**Worked Example (per-pair losses, $\beta = 0.1$):**
- DPO margin $d = 0$: $\log 2 = 0.693$; $d = +10$: $\log(1 + e^{-1}) = 0.313$; $d = -10$: $\log(1 + e^{1}) = 1.313$ (**D**, CLM-027).
- CoPO check: $u(y_w \mid m_w) = 4.0$ and $u(y_w \mid m_l) = 3.8$ give margin 0.2 and loss $\log(1 + e^{-0.02}) = 0.683$, nearly the uninformed 0.693: the model barely uses the image for this response (**D**, CLM-027).
- AncPO with $\delta = 0$ and $u(y_w \mid m_w) = -2$: loss $\log(1 + e^{0.2}) = 0.798$, flagging a chosen response whose likelihood fell below the reference (**D**, CLM-027).
- LLaVA-RLHF cost: $3000 / 10{,}000 = \$0.30$ per human comparison (author-reported inputs) (**D**, CLM-027).

Hypothesis for LAB E: after standard DPO on a VLM preference set, the policy's preference margin on held-out pairs changes little when the image is replaced by a mismatched image; adding CoPO-style pairs makes the margin drop sharply under the mismatch (**H**, CLM-031).

**Knowledge Check:** Why can multimodal DPO lower its loss without using the image? Why does the DPO gradient weight fall for pairs the model already ranks correctly?

**Guided Practice:** (a) Compute the DPO loss and gradient weight for $d = +30$ and $d = -3$ at $\beta = 0.1$. (b) In TRL at the pinned commit, find where images are repeated for chosen and rejected and where the sigmoid loss is computed; write the two lines with file and line in your trace.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $d=+30$: loss 0.0486, weight 0.0474; $d=-3$: loss 0.8544, weight 0.5744.
  - (b) `images = [...] * 2  # repeat for chosen and rejected` (L309) and `-F.logsigmoid(self.beta * delta_score)` (L1541) in `trl/trainer/dpo_trainer.py`.
- *Common Failure*: Reporting lower hallucination after DPO without checking that the margin depends on the image.
- *Diagnostic Hint*: Recompute held-out margins with images shuffled across pairs; an image-blind policy keeps its margins.
- *Concept to Revisit*: Hallucination metrics (Vision-Language Module 10); per-skill regression (Lesson 7.5).

**Learning Outcome:** Write and trace DPO, reward-model, CoPO/AncPO and MPO objectives, and test whether a preference stage conditions on the image.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) — Haotian Liu et al. (2023), NeurIPS 2023. Reading pointers: §3 (158K composition), §4.3/§5 uniform sampling of the three types (**O**, CLM-001).
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) — Haotian Liu et al. (2023), CVPR 2024. Reading pointers: Table 7 mixture, App. A.2 sampling, §5.1 downsampling, §5.2 granularity and hallucination, response-format prompts (**O**, CLM-001).
- [mT5: A massively multilingual pre-trained text-to-text transformer](https://arxiv.org/abs/2010.11934) — Linting Xue et al. (2020). Reading pointer: §3 temperature sampling, $\alpha = 0.3$ (**O**, CLM-006).
- [Direct preference optimization as restated in mDPO](https://arxiv.org/abs/2406.11839) — Fei Wang et al. (2024), EMNLP 2024, §2 (**O**, CLM-021).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-001, CLM-005, CLM-008, CLM-018, CLM-019 and CLM-021; not a survey of industry practice): a written ledger with $p_i$, epochs and supervised-token share per source, checked against realized loader counts; proportional or square-root sampling chosen by a two-scale experiment, with per-source caps or manual overrides for very large synthetic sources and no source above ~4 epochs; response-format prompts on short-answer data; text-only or diverse replay sized by a measured sweep, a low learning rate or LoRA for the LLM before any replay; per-skill paired text regression with every visual gain; preference tuning with an image-conditioning check (CoPO-style pairs or a shuffled-image margin test) and an anchor or equivalent against chosen-likelihood collapse.

**WORKLOAD-DEPENDENT:**
- Instruction data share. DataComp-VLM: instruction-heavy mixes scale better and win at 2B × 25B and 4B × 25B, caption-heavy wins at 1B × 6.25B (**O**, CLM-008). Keh et al.: image instruction data in the image share of LLM pretraining harms downstream vision-language evaluations at 1B scale (**O**, CLM-012). Both are author-reported, differ in scale, stage and protocol; validate on your own scaling ladder.
- Stage-1 alignment data as a budget line. Prismatic: single-stage training without projector pretraining maintains or improves performance and saves 20–25% cost; Cambrian-1: two-stage training helps and more adapter data helps further (**O**, CLM-013). The staging decision itself belongs to Vision-Language Module 06.
- Sampling exponent: Molmo uses square-root with manual down-weighting (**O**, CLM-005); DataComp-VLM finds length-proportional near-optimal and flattening harmful at small scale (**O**, CLM-009).
- Text share: MM1 ~9%, LLaVA-1.5 ~6% of samples, DCVLM 15% of samples (fixed, not swept; about 3% of tokens at pool-average lengths, **D**, CLM-026), InternVL3 25% of pretraining tokens (**O**, CLM-010, CLM-001, CLM-008, CLM-011). Compare them only after converting to one unit.
- Synthetic captions: MM1 small positive, DataComp-VLM null in its setting, ShareGPT4V and Recap-DataComp positive in theirs (**O**, CLM-010, CLM-009, CLM-014).
- Forgetting by base model: instruction tuning reduced forgetting for Pythia-1.4B and not for LLaMA-2 7B in the same study (**O**, CLM-017).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [DataComp-VLM: Improved Open Datasets for Vision-Language Models](https://arxiv.org/abs/2606.28551) — Matteo Farina et al. (2026, preprint, v3): scale-aware mixing, repetition tolerance, temperature and recaptioning appendices (**O**, CLM-008, CLM-009).
- [Should VLMs be Pre-trained with Image Data?](https://arxiv.org/abs/2503.07603) — Sedrick Keh et al. (2025), ICLR 2025 (**O**, CLM-012).
- [Learning to See Before Seeing: Demystifying LLM Visual Priors from Language Pre-training](https://arxiv.org/abs/2509.26625) — Junlin Han et al. (2025) (**O**, CLM-012).
- [InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models](https://arxiv.org/abs/2504.10479) — Jinguo Zhu et al. (2025): native 1:3 pretraining; SFT then MPO (**O**, CLM-011).
- [Eagle 2: Building Post-Training Data Strategies from Scratch for Frontier Vision-Language Models](https://arxiv.org/abs/2501.14818) — Zhiqi Li et al. (2025): data filtering, per-source caps and K-means selection; read in excerpts, not cited for numbers (**O**, CLM-007).
- [Low-hallucination Synthetic Captions for Large-Scale Vision-Language Model Pre-training](https://arxiv.org/abs/2504.13123) — Xinsong Zhang et al. (2025) (**O**, CLM-015).
- [Fine-tuning MLLMs Without Forgetting Is Easier Than You Think](https://arxiv.org/abs/2603.14493) — He Li et al. (2026) (**O**, CLM-018).
- [DA-DPO: Cost-efficient Difficulty-aware Preference Optimization for Reducing MLLM Hallucinations](https://arxiv.org/abs/2601.00623) — Longtian Qiu et al. (2026), TMLR: abstract-level only (**O**, CLM-022).
- Other sources used: [MM1](https://arxiv.org/abs/2403.09611) (**O**, CLM-010); [Cambrian-1](https://arxiv.org/abs/2406.16860), NeurIPS 2024 (**O**, CLM-007); [Prismatic VLMs](https://arxiv.org/abs/2402.07865), ICML 2024 (**O**, CLM-013); [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) (**O**, CLM-014); [ShareGPT4V](https://arxiv.org/abs/2311.12793) and [Recap-DataComp-1B](https://arxiv.org/abs/2406.08478) (**O**, CLM-014); [Molmo and PixMo](https://arxiv.org/abs/2409.17146) (**O**, CLM-005, CLM-019); [EMT](https://arxiv.org/abs/2309.10313) (**O**, CLM-016); [Srivastava et al.](https://arxiv.org/abs/2410.19925), CoLLAs 2025 (**O**, CLM-017); [LLaVA-RLHF](https://arxiv.org/abs/2309.14525) and [RLAIF-V](https://arxiv.org/abs/2405.17220) (**O**, CLM-022).

**LEGACY / INSUFFICIENT:**
- a mixture stated as a list of dataset names, or by sample count only;
- "we kept some text data" without a share, a source and a measured per-skill effect;
- temperature flattening applied by default without a scale check;
- synthetic captions added without a hallucination audit or a stated replaced share;
- a single text-average reported as "no forgetting";
- multimodal DPO reported by a hallucination score alone, with no image-conditioning check;
- mixture rankings from one small proxy scale.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| haotian-liu/LLaVA @ `c121f0432da27facab705978f83c4ada465e46fd` | `llava/train/train.py`; `llava/constants.py` | `preprocess_v1` (L414; mismatch L486-491), `_mask_targets` (L276), `preprocess_plain` (L588); `IGNORE_INDEX` | whole sample masked on length mismatch with only a warning; `IGNORE_INDEX = -100` (**O**, CLM-002) |
| haotian-liu/LLaVA @ same | `scripts/v1_5/pretrain.sh`, `scripts/v1_5/finetune.sh` | data path and LR flags | 558K caption set at 1e-3 projector-only; `llava_v1_5_mix665k.json` at 2e-5 (**O**, CLM-002) |
| LLaVA-VL/LLaVA-NeXT @ `bce12e479bc4dfee2b9c50c88137b01ff51bd483` | `llava/train/train.py` | `LazySupervisedDataset.__init__` (L959; YAML L978-1027) | per-file `sampling_strategy`: `all`, `first:N`, `end:N`, `random:N`, `N%`, then concatenation (**O**, CLM-003) |
| OpenGVLab/InternVL @ `2410d1dbf208f0e799459aff9376e5747dbf41a2` | `internvl_chat/internvl/train/internvl_chat_finetune.py` | `repeat_time` (L339-345); `use_data_resampling` (L755-758, L777-780); `len2weight` (L786-795) | first-fraction subsample; sqrt resampling off by default; token/sample/square loss weights (**O**, CLM-004) |
| OpenGVLab/InternVL @ same | `internvl_chat/internvl/train/trainer_dpo.py` | `loss_type` split and `{type}_loss_weight` (L254-270) | MPO-style weighted sum of preference losses (**O**, CLM-011) |
| allenai/molmo @ `793fa387edfd6fd0f5b21eb8e0a7620a1f3799e1` | `olmo/data/__init__.py`; `olmo/config.py`; `olmo/data/iterable_dataset_mixture.py` | `build_train_dataloader` root-size mixture (L165-177); `RootSizeMixture`; `IterableDatasetMixture._get_next_sources` (L49-68) | sqrt(size) with per-dataset size override; `rng.choice(..., p=mixture_rates)` or stratified (**O**, CLM-005) |
| huggingface/trl @ `0c20001ed88dc3d83b67143c3b5acd8766b1c2fb` | `trl/trainer/dpo_trainer.py`; `trl/trainer/dpo_config.py` | `DataCollatorForVisionPreference` (L219, L309); sigmoid loss (L1541); `beta`, `loss_type` defaults | images repeated for chosen/rejected; `beta` 0.1; `["sigmoid"]` (**O**, CLM-020) |
| luka-group/mDPO @ `2221bb317a29dfe0f8d2c710cd8572e9d7ec101a` | `bunny/modeling_bunny_phi.py` | `crop_images` (L2358-2364) | `RandomResizedCrop(scale=(0.01, 0.2))`: the degraded image keeps 1–20% of the area, resized back; a fresh crop per forward call (**O**, CLM-032) |

Scope statement: all traces are static readings at the listed commits, nothing was executed. Loader defaults change between releases; log realized source counts in every run instead of trusting a config file. LLaVA-NeXT's `train_dpo.py` (`LLaVADPOTrainer`, ~L1787) was located but not traced in detail.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Mixture Ledger and Loader Audit

- **Objective:** build a mixture ledger for a real SFT mix (for example LLaVA-1.5 665K) and verify it against what a loader actually emits, in samples and in supervised tokens.
- **Pre-Registered Hypothesis:** realized source counts over 20K samples match $p_i$ within binomial error; supervised-token shares differ from sample shares by more than 10 points for at least one source; at least one source has a non-zero fully-masked rate under a mismatched template.
- **Independent Variables:** sampling rule (concatenation, sqrt, cap), loss reduction (`token`, `sample`, `square`), template (matched or deliberately mismatched).
- **Dependent Variables:** realized counts, $\bar t_i$, $\tau_i$, fully masked samples per source, tokenization-mismatch warnings.
- **Break & Falsify:** template one source with a different chat format and confirm that the LLaVA-style loader masks it entirely; set InternVL-style `repeat_time: 0.5` on a sorted file and show the biased subset.
- **Alignment:** Lessons 7.1 and 7.2.
- **Effort Estimate:** 3h (CPU).

### LAB B — Sampling Rule and Scale Sweep

- **Objective:** compare proportional, $\alpha = 0.5$ and capped sampling at a fixed token budget on a small VLM at two scale points.
- **Pre-Registered Hypothesis:** $\alpha = 0.5$ raises the metric tied to the smallest source and lowers the aggregate at the smaller scale; the aggregate ranking of rules is not the same at both scale points (**H**, CLM-029).
- **Independent Variables:** sampling rule, cap $t$, model size or token budget (two points).
- **Dependent Variables:** per-source-linked metrics, aggregate score, epochs per source, text-only paired $\Delta$.
- **Break & Falsify:** push $\alpha$ to 0 so the smallest source repeats more than 8x; report the metric tied to it and the aggregate.
- **Alignment:** Lessons 7.2 and 7.3.
- **Effort Estimate:** 3h.

### LAB C — Synthetic Caption Audit and Swap

- **Objective:** audit one caption source, recaption it with a stronger captioner, and measure the effect on a caption-grounded hallucination metric and a VQA metric.
- **Pre-Registered Hypothesis:** the token-weighted hallucination estimate falls as in Lesson 7.4; model-level gains are small if the other sources are already synthetic.
- **Independent Variables:** caption source (original, synthetic), captioner, share of the mixture recaptioned, training resolution.
- **Dependent Variables:** audited hallucination rate per source, $h_{\text{mix}}$, model hallucination metric (Vision-Language Module 10), VQA accuracy.
- **Break & Falsify:** use captions more detailed than the training resolution can resolve and show the change in unsupported mentions.
- **Alignment:** Lesson 7.4.
- **Effort Estimate:** 3h.

### LAB D — Forgetting Levers and Replay Sweep

- **Objective:** measure per-skill text regression under learning-rate, LoRA and replay levers, with total training tokens fixed.
- **Pre-Registered Hypothesis:** lowering the LLM learning rate or using LoRA reduces regression more than any replay share at the default LR; per-skill regression is smallest at an interior replay share, and the best share differs between math and knowledge items (**H**, CLM-030).
- **Independent Variables:** LLM learning rate, LoRA versus full, replay share $r \in \{0, 5, 10, 25\}\%$, replay source (chat-heavy or math-heavy).
- **Dependent Variables:** per-skill paired $\Delta$ with intervals or exact bounds, visual metric, answer length on chat prompts.
- **Break & Falsify:** use a replay source that overlaps the text evaluation items and show the regression vanishing for the wrong reason; train only on a single short-answer template and record the "answer machine" style.
- **Alignment:** Lessons 7.5 and 7.6.
- **Effort Estimate:** 4h.

### LAB E — Image-Conditioned Preference Tuning

- **Objective:** run DPO on a small VLM with TRL and test whether it learns image-dependent preferences; add CoPO-style pairs and an anchor and compare.
- **Pre-Registered Hypothesis:** standard DPO margins on held-out pairs change little under image shuffling; CoPO pairs make margins image-dependent (**H**, CLM-031).
- **Independent Variables:** objective (DPO, DPO + CoPO, DPO + CoPO + AncPO), $\beta$, pair source and difficulty mix, degraded-image construction.
- **Dependent Variables:** held-out margin with matched and shuffled images, chosen log-ratio, hallucination metric, per-skill text $\Delta$, mean response length.
- **Break & Falsify:** build pairs whose chosen response is always longer and show the policy learning length; truncate inputs below the visual-token count and record the collator error or silent mismatch. For CoPO, compare one shared degraded image $m_l$ for policy and reference against independent crops per call (as in mDPO's released code, CLM-032), and report the variance of the CoPO term under each.
- **Alignment:** Lesson 7.7.
- **Effort Estimate:** 4h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

def probs(sizes, a):
    w = [n ** a for n in sizes]
    return [x / sum(w) for x in w]

def r3(xs):
    return [round(x, 3) for x in xs]

# Lesson 7.1: LLaVA-1.5 Table 7 and the token ledger
rows = [158, 40, 83, 72, 9, 80, 66, 22, 48, 86]
assert sum(rows) == 664
assert round(40 / 665, 3) == 0.060
assert 83 + 72 + 80 + 66 == 301
assert 58 + 23 + 77 == 158
N = [600_000, 300_000, 100_000]
S = 1_000_000
P = probs(N, 0.5)
assert r3(P) == [0.473, 0.334, 0.193]
m = [p * t for p, t in zip(P, [60, 20, 150])]
assert [round(x, 1) for x in m] == [28.4, 6.7, 28.9]
assert r3([x / sum(m) for x in m]) == [0.443, 0.104, 0.452]
m2 = [p * t for p, t in zip(P, [60, 20, 50])]
assert [round(x / sum(m2), 3) for x in m2] == [0.635, 0.15, 0.216]

# Lesson 7.2: exponent sampling, epochs, caps
def epochs(sizes, p, s):
    return [round(pi * s / n, 2) for pi, n in zip(p, sizes)]
assert epochs(N, probs(N, 1.0), S) == [1.0, 1.0, 1.0]
assert epochs(N, P, S) == [0.79, 1.11, 1.93]
P3 = probs(N, 0.3)
assert r3(P3) == [0.417, 0.339, 0.244] and epochs(N, P3, S) == [0.7, 1.13, 2.44]
P0 = probs(N, 0.0)
assert r3(P0) == [0.333, 0.333, 0.333] and epochs(N, P0, S) == [0.56, 1.11, 3.33]
cap = [min(n, 300_000) for n in N]
assert r3([c / sum(cap) for c in cap]) == [0.429, 0.429, 0.143]
assert round(S / sum(cap), 2) == 1.43
N2 = [2_000_000, 500_000, 100_000]
P2 = probs(N2, 0.5)
assert r3(P2) == [0.58, 0.29, 0.13] and epochs(N2, P2, 2_000_000) == [0.58, 1.16, 2.59]
cap2 = [min(n, 300_000) for n in N2]
assert cap2 == [300_000, 300_000, 100_000] and round(2_000_000 / sum(cap2), 2) == 2.86
assert 1 / 2 == 0.5 and 1 / 4 == 0.25                         # DCVLM T=2, T=4 as alpha
assert round(44.1 - 42.4, 1) == 1.7 and round(44.1 - 40.0, 1) == 4.1   # implied T=1 score

# Lesson 7.3: ratios and budgets
assert [round(x / 11, 3) for x in (5, 5, 1)] == [0.455, 0.455, 0.091]
assert (200 * 1 / 4, 200 * 3 / 4) == (50.0, 150.0)
cap_density = 0.83 * 6.0e12 / (0.74 * 3.9e9)                  # DCVLM pool: tokens per caption sample
assert round(cap_density) == 1726
dens = [cap_density, 3000, 440, 2200]                          # caption, document, text-only, instruction
samp = [0.10, 0.05, 0.15, 0.70]                                # DCVLM-Baseline is a SAMPLE mix
tok = [s * d for s, d in zip(samp, dens)]
assert round(sum(tok), 1) == 1928.6                            # tokens per drawn sample
tshare = [t / sum(tok) for t in tok]
assert [round(100 * x, 1) for x in tshare] == [8.9, 7.8, 3.4, 79.9]
assert [round(200 * x) for x in tshare] == [18, 16, 7, 160]
assert round(200 * tshare[3] / 2) == 80                        # epochs of an invented 2B-token pool
assert [round(60 * x / 11, 1) for x in (5, 5, 1)] == [27.3, 27.3, 5.5]
assert round(51.7 - 50.2, 1) == 1.5 and round(50.2 - 49.8, 1) == 0.4 and round(49.8 - 48.6, 1) == 1.2

# Lesson 7.4: token-weighted hallucination of targets
def hmix(tau_s, h_s, h_rest):
    return tau_s * h_s + (1 - tau_s) * h_rest
assert round(0.30 * 0.249, 4) == 0.0747 and round(0.30 * 0.0564, 4) == 0.0169
assert round(0.0747 - 0.0169, 4) == 0.0578
assert round(hmix(0.30, 0.249, 0.10), 4) == 0.1447 and round(hmix(0.30, 0.0564, 0.10), 4) == 0.0869
assert round(0.10 * 0.249, 4) == 0.0249 and round(0.10 * 0.0564, 4) == 0.0056
assert round(hmix(0.10, 0.249, 0.10), 4) == 0.1149 and round(hmix(0.10, 0.0564, 0.10), 4) == 0.0956
assert round(77.9 - 48.3, 1) == 29.6

# Lesson 7.5: paired regression and Molmo deltas
def paired(b, c, n):
    d = (c - b) / n
    se = math.sqrt(b + c - (b - c) ** 2 / n) / n
    return d, se
d, se = paired(60, 25, 500)
assert 310 - 60 + 25 == 275 and d == -0.07 and round(se, 4) == 0.0182
assert [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)] == [-0.106, -0.034]
assert round(1 - 0.025 ** (1 / 500), 4) == 0.0074
d2, se2 = paired(40, 30, 1000)
assert d2 == -0.01 and round(se2, 5) == 0.00836
assert [round(d2 - 1.96 * se2, 3), round(d2 + 1.96 * se2, 3)] == [-0.026, 0.006]
base = {"MMLU": 70.2, "GSM8K": 71.8, "MATH": 40.3, "HumanEval": 47.6}
molmo = {"MMLU": 64.6, "GSM8K": 58.8, "MATH": 11.5, "HumanEval": 36.6}
drops = {k: round(molmo[k] - base[k], 1) for k in base}
assert drops == {"MMLU": -5.6, "GSM8K": -13.0, "MATH": -28.8, "HumanEval": -11.0}
nl_acc = {"naive": 24.78, "lora": 30.92, "msgm": 29.93, "soft": 29.78}   # Srivastava Table 3, Pythia-160M
nl_delta = {k: round(32.61 - v, 2) for k, v in nl_acc.items()}
assert nl_delta == {"naive": 7.83, "lora": 1.69, "msgm": 2.68, "soft": 2.83}
assert min(nl_delta, key=nl_delta.get) == "lora"                # not Soft Targets, despite the prose
assert 2.18 > -1.16 and -1.84 < -0.36                           # Table 2: Pythia base forgets more; LLaMA-2 base less
cambrian = [33.3, 27.6, 23.8, 8.5, 3.2, 2.9, 0.8]               # Cambrian-7M sample shares, rounded
assert round(sum(cambrian), 1) == 100.1

# Lesson 7.6: replay sizing and Molmo Table 13
def add_text(r, n_total, n_txt):
    return (r * n_total - n_txt) / (1 - r)
assert round(add_text(0.15, 665, 40), 1) == 70.3
assert round(add_text(0.10, 665, 40), 1) == 29.4 and round(add_text(0.25, 665, 40), 1) == 168.3
assert round(0.15 * 200 / (0.15 * 200 + 0.85 * 50), 3) == 0.414
full = [64.9, 38.6, 67.7, 8.3, 84.5, 51.2]
tenth = [65.4, 37.3, 71.2, 27.5, 84.9, 55.5]
assert sum(t > f for t, f in zip(tenth, full)) == 5
assert round(27.5 - 11.5, 1) == 16.0 and round(11.5 - 8.3, 1) == 3.2 and 65.4 < 70.2 and 55.5 > 47.6

# Lesson 7.7: DPO, CoPO, AncPO, gradient weights, RLHF cost
def dpo(margin, beta=0.1):
    return math.log1p(math.exp(-beta * margin))
def sig(x):
    return 1 / (1 + math.exp(-x))
assert [round(dpo(x), 3) for x in (0, 10, -10)] == [0.693, 0.313, 1.313]
assert [round(sig(-0.1 * x), 2) for x in (0, 10, -10)] == [0.5, 0.27, 0.73]
assert round(dpo(4.0 - 3.8), 3) == 0.683
assert round(math.log1p(math.exp(-(0.1 * -2.0 - 0.0))), 3) == 0.798
assert round(dpo(30), 4) == 0.0486 and round(sig(-3.0), 4) == 0.0474
assert round(dpo(-3), 4) == 0.8544 and round(sig(0.3), 4) == 0.5744
assert 3000 / 10_000 == 0.30
```

## 07 Break / Incident Scenarios

### Incident 07.1 — Higher VQA, a Curt Assistant, Lost Math, and a Preference Stage That Ignores Images

**Incident Symptoms:**
A release retrains a VLM with a new SFT mixture (more short-answer VQA, two new chart and OCR sources, synthetic recaptions of the caption set, text-only replay switched from a math-heavy set to a chat set) and adds a DPO stage on AI-labelled pairs. VQA and chart benchmarks rise. Users report one-word answers in chat, worse step-by-step math in text-only conversations, and confident descriptions of objects that are not in the photo. A hallucination benchmark nevertheless improved after DPO. The training logs show thousands of "WARNING: tokenization mismatch" lines from one new source, and the new chart source shows lower than expected chart accuracy.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** ledger loss (the mismatched source was fully masked, so it contributed no gradient); short-answer token dominance without format prompts (answer machine); replay source switched away from math; learning rate raised with the new recipe; synthetic recaptions adding unsupported detail; flattening that repeated small chart sources many times; DPO learning a text-only preference (length, hedging) instead of image grounding; DPO collator truncating image tokens; benchmark contamination from synthetic QA built on evaluation images.
2. **Identify Missing Evidence:** realized per-source counts and supervised tokens for both releases; fully-masked rate per source; sampling rule and epochs per source; per-skill paired text $\Delta$ for SFT and for SFT + DPO; LLM learning rate and adapter config; hallucination audit of the recaptioned set; DPO margins with matched and shuffled images; collator input lengths against visual-token counts; overlap between synthetic QA images and benchmark images.
3. **Design Discriminating Measurements:** replay the loader for 20K samples and compare $\tau_i$ between releases; re-template the masked source and count labels; retrain small-model arms that change one factor (replay source, LR, format prompts, recaptions); compute DPO margins under image shuffling; evaluate the SFT checkpoint and the DPO checkpoint separately on per-skill text sets and a no-image prompt set.
4. **Rank Explanations:** order by which single-factor arm reproduces each symptom; treat the hallucination-benchmark gain as unexplained until the shuffled-image margin test and the contamination check are done; do not blame "the new data" before the ledger matches the run.
5. **Intervene:** fix the template for the masked source; add response-format prompts; restore a math-capable replay source at a measured share; lower the LLM learning rate or use LoRA; cap or down-weight sources above ~4 epochs; rebuild preference pairs with length control and CoPO-style image pairs plus an anchor.
6. **Remeasure:** ledger against realized counts, per-skill paired $\Delta$ with intervals, answer-length distribution on chat prompts, model hallucination with Vision-Language Module 10 metrics, shuffled-image DPO margins, and VQA and chart scores against the previous release.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Adding Document and Chart Skills to a Deployed Assistant VLM

A company runs a VLM assistant used for general chat (60% text-only traffic), photo questions and, soon, invoices, charts and screenshots. You must add document and chart skills with a fixed training budget and three release gates: no per-skill text regression beyond 1 point (with interval), chart accuracy above a target, and a hallucination rate no worse than the current release.

**Required Deliverables:**
1. a mixture ledger for the new run: sources, $n_i$, rule, $p_i$, epochs, $\bar t_i$, $\tau_i$, fully-masked rate, synthetic flag and generator;
2. a sampling-rule decision (proportional, exponent, caps) backed by a two-scale experiment;
3. type ratios for each stage with the published reference points and the conflicting evidence named (instruction share, stage-1 data);
4. a synthetic-data audit for every generated source with hallucination rate and resolution check;
5. a forgetting plan: LR/LoRA choice and a replay sweep with per-skill paired $\Delta$;
6. a preference stage plan with pair construction, difficulty mix, an image-conditioning test and an anchor;
7. a pinned source trace of the loader's mixture code, the mask code and the preference collator and loss;
8. an incident diagnosis separating ledger, allocation, retention and preference-conditioning loss.

## 09 Required Evidence & Rubric

### Required Artifact: Mixture Card and Release Report

Submit the ledger checked against realized loader counts, sampling and scale experiments, synthetic-data audits, per-skill regression tables, replay sweep, preference-stage tests, source trace and the release or rollback decision.

### Rubric Dimensions

- **Ledger:** *Insufficient* lists dataset names. *Competent* gives $p_i$ and epochs. *Strong* adds supervised-token share, fully-masked rate and a match against realized counts.
- **Allocation:** *Insufficient* copies one published ratio. *Competent* states the ratio's scale and source. *Strong* runs a two-scale comparison and cites both sides of each conflict.
- **Synthetic data:** *Insufficient* assumes synthetic helps. *Competent* audits hallucination. *Strong* ties audit rates to token share and to measured model behaviour.
- **Retention:** *Insufficient* reports one text average. *Competent* reports per-skill paired $\Delta$. *Strong* separates LR/LoRA, replay and data-hybrid effects and chooses by measured curves.
- **Preference:** *Insufficient* reports a hallucination score after DPO. *Competent* controls length and traces the loss. *Strong* proves image dependence with a shuffled-image or CoPO test and guards chosen likelihood.
- **Operations:** *Insufficient* trusts configs. *Competent* pins commits. *Strong* logs realized counts, masked samples and collator lengths in every run and alerts on them.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Mixture ledger in samples and tokens | 7.1 | 7.1 Guided Practice (a) token share, (b) ledger; LAB A | Mastery deliverable 1; Incident 07.1 step 3 (loader replay) | LAB A ledger with realized counts and fully-masked rates |
| Sampling rules, caps and repetition | 7.2 | 7.2 Guided Practice (a) epochs, (b) loader code; LABs A, B | Mastery deliverable 2 | LAB B rule × scale table with epochs per source |
| Type ratios across stage and scale | 7.3 | 7.3 Guided Practice (a) budgets, (b) two-scale design; LAB B | Mastery deliverable 3 | LAB B scale crossover plot; cited conflict table |
| Synthetic data audit | 7.4 | 7.4 Guided Practice (a) $h_{\text{mix}}$, (b) audit; LAB C | Mastery deliverable 4; Incident 07.1 step 2 | LAB C audit counts and model-level hallucination |
| Forgetting measurement and levers | 7.5 | 7.5 Guided Practice (a) interval, (b) per-skill table; LAB D | Mastery deliverable 5; Incident 07.1 steps 3–6 | LAB D per-skill paired $\Delta$ under LR/LoRA arms |
| Replay and data-hybrid sizing | 7.6 | 7.6 Guided Practice (a) sizing, (b) sweep plan; LAB D | Mastery deliverable 5 | LAB D replay curves per skill with overlap check |
| Preference tuning with image conditioning | 7.7 | 7.7 Guided Practice (a) losses, (b) TRL trace; LAB E | Mastery deliverable 6; Incident 07.1 step 3 (shuffled margins) | LAB E matched vs shuffled margins for DPO and CoPO arms |
| Pinned source trace | 7.1, 7.2, 7.7; §05 Production Source Trace | LABs A, E source reading | Mastery deliverable 7 | Trace of LLaVA masks, LLaVA-NeXT/InternVL/Molmo mixture code TRL DPO collator and loss, and the mDPO degraded-image crop at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can write a mixture as probabilities, epochs and supervised-token shares checked against the loader; choose a sampling rule and type ratios by a scale-aware experiment while citing both sides of the published conflicts; audit synthetic data; measure forgetting per skill with paired intervals and pick LR, LoRA and replay by measurement; and show that a preference stage depends on the image.

### Module Wrap-Up (Final Mental Model Reconstruction)

A VLM learns what its loader feeds it, token by token. Four questions decide most outcomes: did the run see the mixture you wrote down, was that mixture right for this model size and budget, what did it cost the skills you did not train on, and did the preference stage look at the image. Answer each with a measurement before changing a weight.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per training run that meets the release gates, with GPU hours per mixture arm and the cost per preference pair (human, AI-labelled or synthetic).
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.4](../../advanced-ai-engineering/23-observability-reliability/README.md): emit realized source counts, supervised tokens per source, fully-masked samples, tokenization-mismatch warnings, epochs per source, DPO chosen log-ratio and margin, and collator input lengths; alert on a source whose supervised-token count drops to zero.
- [Core Module 08](../../advanced-ai-engineering/08-ai-data-engineering/README.md): provenance and contamination checks for every synthetic source and every replay set.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
