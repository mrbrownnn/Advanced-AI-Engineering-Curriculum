# Vision-Language Module 03 — Contrastive Image-Text Pretraining

## 00 Why This Module Exists

A contrastive image-text model is trained to do one thing: give each image a higher score with its own caption than with the other captions in the batch, and the reverse. CLIP does this with a softmax over the batch. SigLIP does it with an independent yes/no decision for every pair.
- The loss, the temperature or bias, the batch that supplies the negatives, and the data that fills the batch are four separate design variables. Each one has its own failure.
- Most of those failures do not show up as "the model is bad". They show up as a loss that looks too low, a temperature stuck at its clamp, a run that got no better at 4x the batch, a framework default that differs from the paper, or a filtered dataset that lost its long tail.

```mermaid
flowchart LR
    P["web image-alt-text pool"] --> C["curation: filter, dedup, balance"]
    C --> B["batch of N pairs"]
    B --> EI["image tower + projection + L2 norm"]
    B --> ET["text tower + projection + L2 norm"]
    EI --> S["N x N cosine matrix"]
    ET --> S
    S --> L1["CLIP: softmax rows and columns, learned temperature"]
    S --> L2["SigLIP: sigmoid per pair, learned scale and bias"]
```
- Legend: N: global batch size; the diagonal of the cosine matrix holds the matching pairs; "pool" is the uncurated candidate set.

*Notation note.*
- $u_i$, $v_j$ are L2-normalized image and text embeddings; $s_{ij} = u_i^\top v_j$ is their cosine.
- CLIP: $\tau$ is the temperature, $\lambda = 1/\tau$ the logit scale, and $\theta = \ln \lambda$ the stored parameter (`logit_scale` in code).
- SigLIP: $t = e^{t'}$ is the learned scale, $b$ the learned bias, $z_{ij} = +1$ on the diagonal and $-1$ elsewhere.
- $N$ is the global batch, $P$ the number of devices, $n = N/P$ the local batch, $k$ the number of accumulation micro-batches.

Scope boundaries:
- Image preprocessing, patchify and the ViT encoder belong to Vision-Language Module 01; native-resolution and NaFlex variants belong to Vision-Language Module 02.
- Zero-shot classification, prompt ensembles, image-text retrieval metrics, compositionality and counting limits, the modality gap and late-interaction document retrieval belong to Vision-Language Module 04. This module stops at the trained encoder pair.
- Using a contrastive encoder as the vision tower of a generative VLM (and which layer to read features from) belongs to Vision-Language Module 05.
- Multimodal instruction-tuning data mixtures belong to Vision-Language Module 07. This module covers curation of pretraining pairs only.

**Research cutoff:** 2026-12-22.
- Papers were read in the arXiv versions downloaded on 2026-12-22, with page references from those PDFs. Frontier papers are cited at the level the registry states (FALCON and CABS at abstract/Table 1 level).
- Source files were read statically at pinned commits of openai/CLIP, mlfoundations/open_clip, google-research/big_vision, huggingface/transformers, facebookresearch/MetaCLIP and mlfoundations/datacomp on 2026-12-22. One library behaviour was executed rather than read: SigLIP 2 tokenizer loading at the pinned transformers commit (tokenizer files only, no model weights, in a verification pass on 2026-12-23 that also checked the CLIP venue; Lesson 3.5, CLM-033).
- The open_clip trace replaces the one in the 2026-11-28 revision. Since open_clip PR #1318 (merged 2026-12-18), `ClipLoss` ignores `local_loss` and `gather_with_grad`, and `SigLipLoss` distributed modes are `gather`, `bidir`, `a2a` and `permute` (**O**, CLM-005, CLM-017).
- Open verification item: SigLIP 2's learnable scale/bias initialization values; the paper says only "original implementation" (TODO_VERIFY, CLM-032). No lesson uses them as constants.
- Docs-versus-code finding: transformers' SigLIP 2 docs say lowercasing is applied automatically, but at the pinned commit `AutoTokenizer` lowercases only the NaFlex checkpoints, not the fixed-resolution ones (**O**, CLM-033). Lesson 3.5 and LAB C teach this as a failure mode and a load-time check.

**Module Orientation**

- **Engineering problem:** pretrain or fine-tune a contrastive image-text encoder pair so that the loss, temperature or bias, batch and data choices are each justified by a number, and so that a run that looks converged really is.
- **What you will do:**
  - compute CLIP and SigLIP losses by hand on a 3 x 3 batch and match a library;
  - derive why the learned temperature runs to its clamp and what the clamp means;
  - size the logit matrix, all-gather and negative count of a distributed contrastive batch;
  - trace open_clip's `ClipLoss`, `SigLipLoss` and `--accum-freq` gradient caching at a pinned commit;
  - read SigLIP's bias initialization as a prior and find where framework defaults depart from the paper;
  - filter, deduplicate and balance a small web-caption pool, and measure what each step removes.
- **Environment:** Python 3.10+, PyTorch with `torch.distributed` (gloo on CPU is enough for LAB B), open_clip or transformers for loaders, a few thousand image-caption pairs with precomputed features, and one GPU optional. No large-scale pretraining is required; the arithmetic check runs on CPU with the standard library.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and hypotheses that need measurement (**H**). Paper numbers are author-reported and scoped to their data, model and compute.
- **If You Only Have One Week**: Lessons 3.1, 3.4 and 3.6. They cover what the softmax loss rewards, what the sigmoid loss and its bias change, and how the training pairs are chosen. Temperature, distributed batches, scale engineering and balancing build on those three.

## 01 Baseline Assumptions

- Vision-Language Module 01: an image encoder maps a preprocessed image to one pooled vector.
- Core [Module 01](../../advanced-ai-engineering/01-foundation-model-internals/README.md): softmax, cross-entropy, transformer encoders.
- Core [Module 09](../../advanced-ai-engineering/09-retrieval-engineering/README.md), Lessons 9.2 and 9.7: dense dual encoders, cosine versus inner product, hard negatives and in-batch contrastive fine-tuning for text retrieval.
- Core [Module 26](../../advanced-ai-engineering/26-distributed-low-precision-training/README.md): data parallelism, all-gather, low-precision reductions.
- Core [Module 08](../../advanced-ai-engineering/08-ai-data-engineering/README.md): dataset lineage, deduplication and filtering as versioned pipeline steps.
- Mathematical prerequisites: dot products, softmax and log-sum-exp, the logistic sigmoid, derivatives of log-sum-exp, and expected counts under independent sampling.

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
  statistical: SELECTIVE
  production_reasoning: REQUIRED
  failure_analysis: REQUIRED
  falsification: REQUIRED
  security: NOT_APPLICABLE
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: SELECTIVE

estimated_effort:
  instruction: 7h
  guided_practice: 3.5h
  labs: 14h
  assessment: 3h
  source_trace: 2h
  total: 29.5h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–E total 14h (3h + 3h + 3h + 3h + 2h). The 2h source-trace budget covers openai/CLIP, open_clip, big_vision, transformers, MetaCLIP and datacomp together.

The learner must be able to derive and compute both contrastive objectives, explain and bound the learned temperature, size and trace a distributed contrastive loss, set and check SigLIP's scale and bias initialization across codebases, and design a curation pipeline (filter, dedup, balance) whose effect on the pool is measured rather than assumed.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    POOL["web pool: noisy alt-text pairs"] --> FILT["score filter: CLIP score, DFN, image-based"]
    FILT --> DEDUP["semantic dedup"]
    DEDUP --> BAL["metadata balancing: t per entry"]
    BAL --> BATCH["batch construction: global N, online curation"]
    BATCH --> ENC["two towers + L2 norm"]
    ENC --> SIM["cosine matrix, N x N"]
    SIM --> SOFT["InfoNCE / CLIP: row + column softmax, temperature"]
    SIM --> SIGM["SigLIP: per-pair sigmoid, scale t, bias b"]
    SOFT --> DIST["distributed loss: gather, local queries, gradient cache"]
    SIGM --> RING["distributed loss: gather, ring exchange, chunks"]
    DIST --> OUT["trained encoder pair -> Module 04 / 05"]
    RING --> OUT
```
- Legend: DFN: data filtering network; t per entry: MetaCLIP's per-concept cap; ring exchange: passing text blocks between neighbouring devices.

Keep four loss boundaries separate:

1. **Objective loss:** the loss is computed wrongly or normalized differently from the paper (wrong reduction, missing direction, unnormalized embeddings), so its value and gradients mean something else.
2. **Scale and prior loss:** temperature, scale or bias start or end in a bad place (no clamp, zero bias, framework zeros), so training is slow, unstable or stuck.
3. **Batch loss:** the negatives are not the ones you think (per-device only, naive accumulation, false negatives), or the batch is beyond the point where more negatives help.
4. **Data loss:** the pairs are noisy, duplicated, head-heavy or filtered with a biased scorer, so the objective is optimized well on the wrong distribution.

Name which boundary a symptom crosses before changing a hyperparameter.

## 04 Lessons

### Lesson 3.1 — InfoNCE and the CLIP Symmetric Loss

**Engineering Question:** What exactly does the CLIP loss reward, and what does a low loss on a batch certify?

**Concepts & Definitions:**
- **InfoNCE:** a categorical cross-entropy that scores the positive among $N$ candidates. van den Oord et al. show $I(x, c) \ge \log N - \mathcal{L}_N$, a bound that "becomes tighter as N becomes larger" (**O**, CLM-001).
- **Symmetric CLIP loss:** InfoNCE over rows (image→text) and over columns (text→image), averaged; Figure 3 of the CLIP paper gives the pseudocode `(loss_i + loss_t)/2` (**O**, CLM-002).
- **Positive and in-batch negatives:** for image $i$ the positive is caption $i$; the other $N-1$ captions in the batch are negatives. A caption that also describes image $i$ is a **false negative**.
- **Embedding normalization:** both reference implementations L2-normalize the features before the product, so $s_{ij}$ is a cosine in $[-1, 1]$ (**O**, CLM-004).
- **In-batch estimator bias:** the in-batch loss is a biased estimate of the "global" contrastive objective over the whole dataset; SogCLR and NeuCLIP build estimators of the per-sample normalizer to correct this (**O**, CLM-010).

**Mechanism Explanation:**
- The loss compares candidates only inside the batch. An easy batch gives little gradient. A near-duplicate caption elsewhere in the batch is pushed away as if it were wrong.
- The two directions are different softmaxes over the same matrix. A row softmax asks "which caption for this image?"; a column softmax asks "which image for this caption?". A hub caption that scores high against many images hurts the column direction more.
- CLIP trains on 400 million image-text pairs (**O**, CLM-002); at that scale most of the work is in the data and the batch, not in the loss formula.
- The $\log N$ bound limits what the loss can *certify* about mutual information. It is not a bound on model quality, and a lower loss on a larger batch is not directly comparable to a loss on a smaller one.
- The in-batch normalizer $\sum_j e^{\lambda s_{ij}}$ is a sample of a dataset-wide sum, so its log is biased; this is one reason small batches underperform and why per-sample normalizer estimators can partly replace batch size (**O**, CLM-010).

**Quantitative Model / Derivation:**

$$
\mathcal{L}_{\text{CLIP}} = \frac{1}{2N}\sum_{i=1}^{N}\Big[\ell^{\,i\to t}_i + \ell^{\,t\to i}_i\Big], \qquad \ell^{\,i\to t}_i = -\lambda s_{ii} + \log\sum_{j=1}^{N} e^{\lambda s_{ij}}, \qquad \ell^{\,t\to i}_i = -\lambda s_{ii} + \log\sum_{j=1}^{N} e^{\lambda s_{ji}}
$$

$$
I(u; v) \ge \log N - \mathcal{L}_{\text{InfoNCE}}, \qquad \mathcal{L}\big|_{s_{ij}\,\equiv\,c} = \log N
$$

where:
- $s_{ij} = u_i^\top v_j$ with $\|u_i\| = \|v_j\| = 1$;
- $\lambda = 1/\tau$ is the logit scale;
- $\ell^{\,i\to t}_i$ is the row-$i$ cross-entropy, $\ell^{\,t\to i}_i$ the column-$i$ cross-entropy;
- the second line is the InfoNCE bound (**O**, CLM-001) and the loss value when all similarities are equal (uniform softmax).

Step by step:
1. Scale every cosine by $\lambda$ to get logits.
2. For row $i$: log-sum-exp over the row minus the diagonal logit.
3. For column $i$: the same down the column.
4. Average the $2N$ terms. The loss is $\log N$ at a uniform start and approaches 0 only if every positive dominates its row and column.

**Break cases:**
- Unnormalized embeddings: $\lambda$ now multiplies dot products of arbitrary length and the clamp of Lesson 3.2 no longer bounds the logits.
- Only one direction implemented: the loss value looks plausible but the text tower gets a different gradient.
- Duplicate or near-duplicate captions in one batch: the loss is bounded away from 0 even for a perfect model.

**Worked Example (3 x 3 batch, $\tau = 0.1$, so $\lambda = 10$):**

| | caption 1 | caption 2 | caption 3 |
|---|---|---|---|
| image 1 | **0.8** | 0.2 | 0.1 |
| image 2 | 0.3 | **0.7** | 0.2 |
| image 3 | 0.1 | 0.4 | **0.6** |

- Row logits $(8,2,1)$, $(3,7,2)$, $(1,4,6)$. Image→text losses: 0.0034, 0.0247, 0.1328; mean 0.0537.
- Column logits $(8,3,1)$, $(2,7,4)$, $(1,2,6)$. Text→image losses: 0.0076, 0.0550, 0.0247; mean 0.0291.
- $\mathcal{L}_{\text{CLIP}} = (0.0537 + 0.0291)/2 = 0.0414$ (**D**, CLM-011).
- Image 3 dominates because caption 2 scores 0.4 against it, only 0.2 below its positive. At a uniform start the same batch would give $\ln 3 = 1.0986$.
- Bound: $\ln 32{,}768 = 10.40$ nats is the most a 32,768 batch can certify; a batch of 10 certifies at most $\ln 10 = 2.30$ (**D**, CLM-012).

**Knowledge Check:** Why does a batch with two captions that describe the same image have a loss floor above zero? Why is "loss 2.1 at batch 4,096" not comparable with "loss 2.1 at batch 32,768"?

**Guided Practice:** (a) Set caption 3 equal to caption 2 (copy row and column values so that image 2 and image 3 each score 0.7 against both captions 2 and 3) and recompute the image→text loss for row 2 at $\lambda = 10$. (b) Implement the symmetric loss with `F.cross_entropy(logits, arange)` and `F.cross_entropy(logits.T, arange)`, reproduce 0.0414, and check against transformers' `image_text_contrastive_loss` (**O**, CLM-004).

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Row 2 logits $(3, 7, 7)$: loss $= \ln(e^3 + 2e^7) - 7 = 0.7023$, even though the model ranks both true descriptions first.
  - (b) Loss within $10^{-4}$ of 0.0414 for both implementations.
- *Common Failure*: Treating the loss value as a quality metric across batch sizes.
- *Diagnostic Hint*: Log $\log N$ next to the loss; plot loss as a fraction of $\log N$ when comparing runs with different batches.
- *Concept to Revisit*: InfoNCE bound; false negatives.

**Learning Outcome:** Compute the CLIP loss by hand, explain what it certifies and what it does not, and name the estimator bias in the in-batch normalizer.

*(Effort: 60m instruction, 30m practice)*

### Lesson 3.2 — Learned Temperature: Initialization, Gradient, and the Clamp

**Engineering Question:** Why does CLIP learn its temperature, why does it need a clamp, and what do the clamp bounds mean in $\tau$?

**Concepts & Definitions:**
- **CLIP temperature:** "initialized to the equivalent of 0.07" and "clipped to prevent scaling the logits by more than 100 which we found necessary to prevent training instability" (CLIP §2.5) (**O**, CLM-003).
- **Log parameterization:** openai/CLIP stores `logit_scale = log(1/0.07)` and uses `logit_scale.exp()`; transformers' CLIP config sets `logit_scale_init_value = 2.6592` (**O**, CLM-004).
- **Clamp:** open_clip clamps `logit_scale` to $[0, \ln 100]$ after every optimizer step (`clamp_logit_scale`, called right after `optimizer.step()`) (**O**, CLM-006). openai/CLIP has no training loop and therefore no clamp (**O**, CLM-004).
- **ALIGN's choice:** a learnable temperature initialized to 1.0 and shared by both directions, plus label smoothing 0.1 (**O**, CLM-008).

**Mechanism Explanation:**
- With $\lambda$ fixed, a small $\tau$ makes the softmax sharp: the hardest negatives carry nearly all the gradient. A large $\tau$ spreads gradient over all negatives.
- Learning $\lambda$ lets the model pick its own sharpness. But once every positive is the top entry of its row, increasing $\lambda$ always lowers the loss (derivation below). Nothing inside the loss stops $\lambda$; only the clamp does.
- The clamp $\theta \in [0, \ln 100]$ means $\lambda \in [1, 100]$ and $\tau \in [0.01, 1]$. The lower bound 0 is rarely hit; the upper bound is where long runs often sit.
- Parameterizing $\theta = \ln \lambda$ keeps $\lambda > 0$ and makes the gradient on $\theta$ equal to $\lambda$ times the gradient on $\lambda$, so the update grows with the scale.
- $\ln(1/0.07) = 2.65926$. transformers stores 2.6592 and openai/CLIP computes the log at runtime; the two differ in the fifth decimal, which matters only for bit-exact parity tests (**D**, CLM-011).
- Label smoothing (ALIGN) gives the positive probability a target below 1, so the loss no longer rewards $\lambda \to \infty$ in the same way (**O**, CLM-008).

**Quantitative Model / Derivation:**

$$
\frac{\partial \ell^{\,i\to t}_i}{\partial \lambda} = -s_{ii} + \sum_{j} p_{ij}\, s_{ij} = -\Big(s_{ii} - \mathbb{E}_{p_i}[s]\Big), \qquad p_{ij} = \frac{e^{\lambda s_{ij}}}{\sum_{k} e^{\lambda s_{ik}}}, \qquad \frac{\partial \ell}{\partial \theta} = \lambda \frac{\partial \ell}{\partial \lambda}
$$

where:
- $\ell^{\,i\to t}_i$ is the row-$i$ loss of Lesson 3.1;
- $p_{ij}$ is the row softmax; $\mathbb{E}_{p_i}[s]$ is the softmax-weighted mean cosine in row $i$;
- $\theta = \ln \lambda$ is the stored parameter.

Step by step:
1. Differentiate $-\lambda s_{ii} + \log\sum_j e^{\lambda s_{ij}}$ in $\lambda$: the log-sum-exp derivative is the softmax mean of $s_{ij}$.
2. If $s_{ii}$ is the strict row maximum, $s_{ii} > \mathbb{E}_{p_i}[s]$ for every finite $\lambda$, so the gradient is negative: the loss falls as $\lambda$ grows.
3. Hence gradient descent keeps increasing $\lambda$ on a batch the model already ranks correctly; the clamp at $\lambda = 100$ stops it (**D**, CLM-011).
4. If a negative beats the positive, the sign can flip and $\lambda$ shrinks: the temperature trades off hard batches against easy ones.

**Break cases:**
- No clamp in a custom training loop (copying openai/CLIP's model without open_clip's train step): $\lambda$ grows without bound and logits overflow in low precision.
- Clamp applied before the optimizer step instead of after: the stored value can exceed the bound for one step.
- Fine-tuning a model whose $\lambda$ sits at 100 with a much smaller batch: the softmax is near one-hot on easy negatives and gradients vanish.

**Worked Example (same 3 x 3 matrix):**
- $\lambda = 10$ ($\tau = 0.1$): $\mathcal{L} = 0.0414$. Row gradients $\partial \ell_i / \partial \lambda$: $-0.0021$, $-0.0104$, $-0.0266$, all negative because each positive is its row maximum.
- $\lambda = 1/0.07 = 14.29$: image→text 0.0203, text→image 0.0065, $\mathcal{L} = 0.0134$ (lower, as the gradient predicted).
- $\lambda = 1$ (the clamp's lower bound, $\tau = 1$): $\mathcal{L} = 0.8073$, close to $\ln 3 = 1.0986$.
- Clamp: $e^{\ln 100} = 100$, $\tau_{\min} = 0.01$; $e^0 = 1$, $\tau_{\max} = 1$ (**D**, CLM-011).

**Knowledge Check:** Why does a correctly ranked batch always push $\lambda$ upward? What would ALIGN's label smoothing change in step 2 of the derivation?

**Guided Practice:** (a) Compute $\partial \ell / \partial \theta$ for row 3 at $\lambda = 10$. (b) Train projection heads on frozen features with a learned $\theta$, with and without a clamp, and log $\lambda$ per step for 2,000 steps.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $10 \times (-0.0266) = -0.266$.
  - (b) Two curves of $\lambda$ versus step: the clamped run saturates at 100; the unclamped run keeps rising on easy data, with the step where it crosses 100 recorded.
- *Common Failure*: Reading `logit_scale` from a checkpoint as $\lambda$ instead of $\ln \lambda$.
- *Diagnostic Hint*: Log `logit_scale.exp()` and its fraction of steps at the clamp; a run that sits at the clamp for most steps has a temperature hyperparameter, not a learned one.
- *Concept to Revisit*: Log parameterization; temperature clamp.

**Learning Outcome:** Derive the temperature gradient, predict when the clamp binds, and check temperature initialization and clamping across codebases.

*(Effort: 60m instruction, 30m practice)*

### Lesson 3.3 — Batch Size, Negatives, and the Distributed Contrastive Loss

**Engineering Question:** How do you build a 32,768-pair contrastive batch across devices, what does it cost, and when do more negatives stop helping?

**Concepts & Definitions:**
- **Sharded similarity:** CLIP uses "a very large minibatch size of 32,768", with the similarity computation "sharded with individual GPUs computing only the subset of the pairwise similarities necessary for their local batch embeddings" (**O**, CLM-003).
- **Local queries, gathered candidates:** at the pinned open_clip commit, `ClipLoss.get_logits` scores local image features against all-gathered text features (and local text against gathered images); `get_ground_truth` offsets labels by `num_logits * rank`; the loss is `(cross_entropy(logits_per_image) + cross_entropy(logits_per_text)) / 2` (**O**, CLM-005).
- **Legacy flags ignored:** the docstring says "The legacy local_loss and gather_with_grad arguments are accepted but ignored"; passing `False` with `world_size > 1` emits a `FutureWarning` (a warning, not an exception) (**O**, CLM-005).
- **Gradient caching (`--accum-freq`):** open_clip first computes features for $k$ micro-batches under `no_grad`, then re-runs each micro-batch with gradients and "use[s] the cached features from the other batches as negatives", stepping the optimizer once (**O**, CLM-007).
- **Batch saturation:** SigLIP reports that "performance for both sigmoid and softmax saturate at around 32 k batch size" (**O**, CLM-013).
- **Locked-image tuning (LiT):** keep a pretrained image tower frozen and train only the text tower; the LiT paper reports this works best among its variants, with 85.2% ImageNet zero-shot for ViT-g/14 (author-reported) (**O**, CLM-009).

**Mechanism Explanation:**
- Embedding cost grows linearly with $N$; the logit matrix grows with $N^2$. At small embedding width and large $N$, the matrix and the gather set the batch limit, not the towers.
- Each device needs logits only for its own $n$ queries against all $N$ candidates: an $n \times N$ slice. It must still receive every candidate embedding.
- Labels must be global indices. Rank $r$'s local query $i$ has its positive at column $nr + i$ of the gathered matrix; forgetting the offset trains every rank against rank 0's captions.
- The gather must carry gradients back to the remote features, otherwise each rank updates its tower only through its own queries. The pinned `ClipLoss` always gathers with gradients (**O**, CLM-005); older tutorials that set `gather_with_grad=False` no longer change the behaviour.
- Naive gradient accumulation (independent micro-batches with their own in-batch loss) optimizes a different objective: each positive sees $n-1$ negatives instead of $kn-1$ (**D**, CLM-012). The old claim "gradient accumulation does not reproduce a large contrastive batch" holds for this naive form only.
- open_clip's feature cache is a different algorithm. By the chain rule, summing the per-micro-batch backward passes of the window-wide loss gives the window gradient, provided the two forward passes produce the same features (same augmentation, dropout off or seeded, no batch-statistics layers) (**D**, CLM-012). Exact equality is not claimed by the source; it is LAB B's hypothesis (**H**, CLM-028).
- Cost of the cache: $2k$ tower forwards and $k$ backwards instead of $k$ forwards and $k$ backwards, plus $k$ evaluations of the window-wide logit matrix (**D**, CLM-012).
- More negatives are not monotonically better. SigLIP's multilingual Table 2 holds ImageNet zero-shot at 73.2 from 32k to 128k (73.1 at 240k) while Chinese retrieval falls from 32.5 at 32k to 23.7 at 240k; Cherti et al. find 32K versus 86–88K batches differ by 0.2–0.5% in their setup (author-reported) (**O**, CLM-013).
- LiT is a cost lever: a frozen image tower removes the image backward pass and lets image features be precomputed, which is why it is the cheap route when you cannot afford full pretraining (**O**, CLM-009).

**Quantitative Model / Derivation:**

$$
M_{\text{full}} = N^2 s, \qquad M_{\text{local}} = n N s, \qquad C_{\text{gather}} = N d\, s_e, \qquad \text{label}(r, i) = n r + i
$$

$$
\text{neg}_{\text{naive}} = n - 1, \qquad \text{neg}_{\text{cache}} = k n - 1, \qquad \nabla_\phi \mathcal{L}(f_1, \dots, f_k) = \sum_{j=1}^{k} \Big(\frac{\partial \mathcal{L}}{\partial f_j}\Big)^{\!\top} \frac{\partial f_j}{\partial \phi}
$$

where:
- $N$ is the global batch, $P$ devices, $n = N/P$ the local batch, $s$ bytes per logit (4 in fp32), $d$ embedding width, $s_e$ bytes per embedding value;
- $M_{\text{local}}$ is one device's slice of the image→text logits (the text→image slice is the same size);
- $C_{\text{gather}}$ is the gathered embeddings for one modality on each device;
- in the accumulation line, $n$ is the micro-batch size, $k$ the number of micro-batches, $f_j$ the features of micro-batch $j$ and $\phi$ the tower parameters; replay $j$ computes exactly the $j$-th term because the other $f_{j'}$ are cached constants.

Step by step:
1. Count the logits a device materializes: $n \times N$ per direction.
2. Count bytes received per modality: $N \times d \times s_e$.
3. For accumulation, count negatives per positive in each scheme.
4. For the cache, add one extra forward per micro-batch and $k$ evaluations of the window loss.

**Break cases:**
- Labels without the rank offset: the loss is finite and falls, but each rank learns the wrong pairing for every rank but 0.
- Mixed per-rank batch sizes: the docstring's equivalence "With equal per-rank batch sizes, averaging these losses ... gives the global-batch result" no longer holds (**O**, CLM-005).
- Gradient caching with stochastic augmentation drawn twice or dropout on: replay features differ from cached features and the summed gradient is no longer the window gradient.
- Scaling the batch beyond saturation for a short schedule: SigLIP's Figure 3 shows very large batches underperforming when the number of seen examples is fixed (**O**, CLM-013).

**Worked Example (CLIP-scale batch):** $N = 32{,}768$, $P = 256$, fp32 logits, $d = 512$, bf16 embeddings.
- $M_{\text{full}} = 32{,}768^2 \times 4 = 4{,}294{,}967{,}296$ B (4.29 GB) if one device held it.
- $n = 128$; $M_{\text{local}} = 128 \times 32{,}768 \times 4 = 16{,}777{,}216$ B (16.8 MB) per direction.
- $C_{\text{gather}} = 32{,}768 \times 512 \times 2 = 33{,}554{,}432$ B (33.6 MB) per modality, about 67 MB for both.
- Rank 3's labels are $384, \dots, 511$.
- Without the gather, each rank's softmax sees 127 negatives: the certifiable bound drops from $\ln 32{,}768 = 10.40$ to $\ln 128 = 4.85$ nats.
- Naive accumulation of $k = 4$ micro-batches of 8,192: 8,191 negatives per positive and bound $\ln 8{,}192 = 9.01$; with the feature cache, 32,767 and 10.40. The cache costs 8 forwards and 4 backwards instead of 4 and 4 (**D**, CLM-012).

**Knowledge Check:** Which bug gives a falling loss and a model that pairs images with the wrong captions: a missing rank offset or a gather without gradients? Why does LiT make large batches cheaper?

**Guided Practice:** (a) For $N = 65{,}536$ on $P = 512$ devices with $d = 768$ and bf16 embeddings, compute $n$, $M_{\text{local}}$ in fp32 and $C_{\text{gather}}$. (b) In open_clip at the pinned commit, find where labels are offset by rank and where cached features are reused, and record file, symbol and line.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $n = 128$; $M_{\text{local}} = 128 \times 65{,}536 \times 4 = 33{,}554{,}432$ B; $C_{\text{gather}} = 65{,}536 \times 768 \times 2 = 100{,}663{,}296$ B per modality.
  - (b) `labels = labels + num_logits * self.rank` in `ClipLoss.get_ground_truth` (`src/open_clip/loss.py`); the cached-feature replay in `_train_step_eager` (`src/open_clip_train/train.py`, L182–262).
- *Common Failure*: Comparing batch sizes at different numbers of seen pairs, so batch is confounded with training length.
- *Diagnostic Hint*: Fix seen pairs, log negatives per positive and steps, and plot quality against both.
- *Concept to Revisit*: Local queries and gathered candidates; gradient caching.

**Learning Outcome:** Size and implement a distributed contrastive batch, choose between naive accumulation, feature caching and LiT, and justify a batch size with saturation evidence.

*(Effort: 60m instruction, 30m practice)*

### Lesson 3.4 — The SigLIP Sigmoid Loss: Per-Pair Decisions, Bias Prior, and Initialization

**Engineering Question:** What changes when every image-caption pair is an independent binary decision, and why does the bias need a strongly negative start?

**Concepts & Definitions:**
- **Pairwise sigmoid loss:** each of the $N^2$ pairs is a binary classification with label $z_{ij}$; the sum over all pairs is normalized by $1/|B|$ (the number of images) (**O**, CLM-014).
- **Scale and bias:** logits are $t\,s_{ij} + b$ with $t = e^{t'}$; the paper initializes "t' and b to log 10 and −10" (**O**, CLM-014).
- **Imbalance:** at a 16k batch there are "268 M negative examples for only 16 k positive ones" (**O**, CLM-014).
- **Initialization ablation:** at batch 8k, Base model, 900M examples, ImageNet zero-shot is 63.0 for $(b = -10, t' = \log 10)$, 62.0 without bias, 61.7 for $b = 0$, 61.0 for $t' = \log 1$, and 53.7 for $(b = 0, t' = \log 1)$ (author-reported) (**O**, CLM-015).
- **Global versus row-wise thresholds:** Bangachev et al. prove that zero sigmoid loss corresponds to a constellation where positives exceed $m + b_{\text{rel}}$ and negatives fall below $-m + b_{\text{rel}}$, so one global threshold separates matches from non-matches; InfoNCE only guarantees row-wise ranking (**O**, CLM-020).

**Mechanism Explanation:**
- No row or column normalization: a pair's probability $\sigma(t s_{ij} + b)$ does not depend on which other captions are in the batch.
- With $N$ positives and $N^2 - N$ negatives, a start at $b = 0$ predicts 0.5 for every pair and the loss is almost entirely negatives. A strongly negative $b$ predicts "no match" everywhere, so the negative term starts near zero and early gradient goes to the positives.
- Reading $b$ as a prior: with all cosines near 0, $\sigma(b)$ is the predicted match rate. Setting $\sigma(b) = 1/N$ gives $b^* = -\ln(N-1)$; at $N = 32{,}768$ that is $-10.40$, close to the paper's $-10$; at $N = 512$ it is $-6.24$. This is a derived reading of the constant, not the authors' stated rationale (**D**, CLM-016).
- big_vision's small COCO LiT example config uses `temperature_init = 10.0` and `bias_init = -2.71` at batch 512, which shows the bias is a recipe choice, not a universal constant (**O**, CLM-018).
- The geometry result explains why the bias should be learnable: the relative bias $b_{\text{rel}} = \lim b/t$ sets where the global threshold sits. Note the sign convention: the paper writes $t\langle U, V\rangle - b$, so its $b$ is minus SigLIP's (**O**, CLM-020).

**Quantitative Model / Derivation:**

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{N} \log \sigma\big(z_{ij}\,(t\, s_{ij} + b)\big), \qquad \mathcal{L}\big|_{s \equiv 0,\, b = 0} = N \ln 2, \qquad \frac{\mathcal{L}_{\text{neg}}}{\mathcal{L}}\Big|_{s \equiv 0,\, b = 0} = \frac{N-1}{N}
$$

$$
\sigma(b^*) = \frac{1}{N} \;\Rightarrow\; b^* = -\ln(N - 1)
$$

where:
- $\sigma(x) = 1/(1 + e^{-x})$; $z_{ij} = +1$ if $i = j$, else $-1$;
- $t > 0$ is the scale, $b$ the bias; the $1/N$ divides by the number of images, not by the number of pairs;
- $b^*$ is the bias whose prior match rate equals the true positive fraction $1/N$ at zero similarity.

Step by step:
1. Each pair has logit $t s_{ij} + b$.
2. A positive costs $-\log\sigma(\text{logit})$; a negative costs $-\log\sigma(-\text{logit})$.
3. Sum all $N^2$ costs and divide by $N$: the loss per image.
4. At zero similarity and zero bias every pair costs $\ln 2$, so per image $N \ln 2$, of which $(N-1)\ln 2$ is negatives.
5. Solve $\sigma(b) = 1/N$ for the prior-matching bias.

**Break cases:**
- Dividing by $N^2$ (mean over pairs) or by $N^3$ (mean then $/N$): the loss and gradients shrink by $N$ or $N^2$ and the run looks "converged" at once (see Lesson 3.5).
- Forgetting the sign flip for negatives: every pair is trained as a positive.
- A from-config model in a framework that zeros both parameters: training starts at $t = 1$, $b = 0$, the worst cell of Table 4 (Lesson 3.5).

**Worked Example (same 3 x 3 matrix):**
- Initialization, $s \equiv 0$, $t = 10$, $b = -10$: each positive $-\log\sigma(-10) = 10.0000$, three positives 30.0001; each negative $-\log\sigma(10) = 0.0000454$, six negatives 0.0003; loss $30.0004/3 = 10.0001$.
- Same with $b = 0$: every pair $\ln 2$, loss $3\ln 2 = 2.0794$. At $N = 32{,}768$ negatives are $32{,}767/32{,}768 = 99.997\%$ of that loss.
- Trained state $t = 10$, $b = -5$: row 1 logits $(3, -3, -4)$, probabilities $(0.953, 0.047, 0.018)$; positives sum 0.4888, negatives 0.5737, loss $1.0625/3 = 0.3541$.
- Imbalance at 16,384: $16{,}384^2 - 16{,}384 = 268{,}419{,}072$ negatives (the paper's "268 M").
- Prior: $\sigma(-10) = 4.54 \times 10^{-5}$ against $1/32{,}768 = 3.05 \times 10^{-5}$; $\sigma(-2.71) = 0.0624$ against $1/512 = 0.00195$ (**D**, CLM-016).
- Table 4 gap between the best and worst initialization: $63.0 - 53.7 = 9.3$ points (author-reported) (**O**, CLM-015).

**Knowledge Check:** Why can a SigLIP probability be read for one pair in isolation while a CLIP probability cannot? Why does a strongly negative bias make early training focus on positives?

**Guided Practice:** (a) Compute $b^*$ for $N = 4{,}096$ and the loss per image at $s \equiv 0$, $t = 10$, $b = b^*$ for that $N$ (one positive and $N-1$ negatives). (b) Implement the loss in PyTorch, reproduce 10.0001, 2.0794 and 0.3541, and assert $N \ln 2$ at zero similarity and bias for $N = 7$.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $b^* = -\ln 4{,}095 = -8.318$; per image $-\log\sigma(b^*) + 4{,}095 \cdot (-\log\sigma(-b^*)) = 8.318 + 1.000 = 9.318$ (each negative costs $\ln(1 + 1/4095)$).
  - (b) All four values within $10^{-4}$.
- *Common Failure*: Comparing SigLIP and CLIP loss values directly; they have different scales and different minima.
- *Diagnostic Hint*: At step 0 the loss must be close to $-b$ plus a small negative term; any other value means a wrong reduction or initialization.
- *Concept to Revisit*: Bias as prior; pairwise normalization.

**Learning Outcome:** Compute the SigLIP loss, interpret the bias as a prior, and predict the step-0 loss from $N$, $t$ and $b$.

*(Effort: 60m instruction, 30m practice)*

### Lesson 3.5 — Sigmoid Loss at Scale: Chunking, Ring Exchange, Reductions, and SigLIP 2

**Engineering Question:** How is the sigmoid loss computed across many devices without the full matrix, what do current codebases actually do, and what does SigLIP 2 add on top?

**Concepts & Definitions:**
- **Chunked implementation:** because pairs do not compete, SigLIP computes the loss block by block while devices exchange text embeddings; per-device pairwise memory is "reduced from $|B|^2$ to $b^2$", enabling "batch sizes over 1 million" (**O**, CLM-014).
- **open_clip `SigLipLoss` at the pin:** logits are cast to fp32 before reduction ("an fp16/bfloat16 reduction can overflow"); loss is `-F.logsigmoid(labels * logits).sum() / image_features.shape[0]`; `dist_impl` is `gather` (default), `bidir`, `a2a` or `permute` (PyTorch 2.16+), with `reduce`→`gather` and `shift`→`bidir` as deprecated aliases; `chunk_size` gives "Pairwise activation memory: O(chunk_size * N) instead of O(B * N)" (**O**, CLM-017).
- **big_vision:** `siglip.py`'s loss multiplies logits by `t` and adds `b`, builds labels `-ones + 2*eye`, sums per row and takes the mean; `TwoTowerModel` class defaults are `temperature_init = 1.0`, `bias_init = None`, so paper values come from configs (**O**, CLM-018).
- **transformers `SiglipModel`:** `logits_per_text * logit_scale.exp() + logit_bias`, loss `nll.mean()` of per-row sums; `_init_weights` zeros both `logit_scale` and `logit_bias`, so a from-config model starts at $t = 1$, $b = 0$ (**O**, CLM-019).
- **SigLIP 2 text contract:** the paper sets "the text length to 64" and uses the multilingual Gemma tokenizer after "transforming the text to lower case"; big_vision's SigLIP 2 demo applies `lower()` and `tok(length=64, ...)` (**O**, CLM-034).
- **SigLIP 2:** batch 32k, 40B examples, the sigmoid loss plus a LocCa-style captioning decoder with equal weight, self-distillation and masked prediction in the last 20% of training, and ACID online data curation that forms the 32k batch from a 64k super-batch; sizes B 86M, L 303M, So400m 400M, g 1B (author-reported) (**O**, CLM-021).

**Mechanism Explanation:**
- In `gather` mode each rank all-gathers text features, scores its local block with positives, and adds `negative_only` losses for every remote block. In `bidir` mode text blocks travel around a ring to both neighbours; only the local block has positives (**O**, CLM-017).
- `chunk_size` splits the local queries, so memory scales with the chunk, not with the local batch.
- Reductions are where SigLIP bugs hide. All three reference codes divide the sum over pairs by the number of images (**O**, CLM-017, CLM-018, CLM-019). A user report in big_vision issue #115 computes `-torch.mean(F.logsigmoid(labels*logits)) / n`, which is the sum divided by $n^3$: $n^2$ times smaller than the reference loss, with gradients scaled the same way (**D**, CLM-016).
- big_vision's open issue #130 notes that its `siglip.py` has no chunked loss; the chunked algorithm of the paper is not what that file runs (**O**, CLM-018).
- Framework defaults differ from the paper. A transformers model built from a config (not from a checkpoint) starts at $(t, b) = (1, 0)$, the configuration that scored 53.7 in Table 4 (**O**, CLM-019, CLM-015). open_clip's `--siglip` flag sets $\ln 10$ and $-10$ (**O**, CLM-006).
- SigLIP 2 changes the default recipe but keeps the sigmoid loss. Its scale and bias initialization are described only as the "original implementation", so the exact values are not restated in the paper (TODO_VERIFY, CLM-032). Read the trained `logit_scale` and `logit_bias` from the checkpoint instead of assuming $\ln 10$ and $-10$.
- Text contract: the text tower was trained on lowercased text padded to 64 tokens (**O**, CLM-034). The serving path must reproduce both, and a framework can silently fail to.
- Docs versus code at the pinned transformers commit (**O**, CLM-033):
  - fixed-resolution checkpoints (for example `google/siglip2-base-patch16-224`, `google/siglip2-so400m-patch14-384`) have `model_type: "siglip"`. Only `"siglip2"` is in `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS`, so `AutoTokenizer` keeps the Hub's `GemmaTokenizer`. That class ignores the `do_lower_case: true` in `tokenizer_config.json`, and `tokenizer.json`'s normalizer only replaces spaces with `▁`;
  - NaFlex checkpoints (`model_type: "siglip2"`) are rerouted to `Siglip2Tokenizer`, which adds a `Lowercase` normalizer;
  - executed: "A Photo of a CAT" and "a photo of a cat" give different ids for the two fixed-resolution checkpoints and equal ids for the two NaFlex checkpoints; passing `do_lower_case=True` changes nothing;
  - transformers' SigLIP 2 docs say lowercasing is applied automatically for `so400m-patch14-384`. The code does not do this. The docs describe intent; only a load-time assertion shows what your pinned stack does.
- Padding is a second, separate trap: a bare tokenizer call does not pad ("a cat" gives 3 ids). Pass `padding="max_length", max_length=64`, as the docs show; `Siglip2Processor` (NaFlex) defaults to it (**O**, CLM-034).
- The retrieval consequence is a hypothesis to measure: mismatched case or padding degrades retrieval for mixed-case queries (**H**, CLM-029).

**Quantitative Model / Derivation:**

$$
M_{\text{pair}}^{\text{gather}} = n \cdot N \cdot s, \qquad M_{\text{pair}}^{\text{chunk}} = c \cdot N \cdot s, \qquad \mathcal{L}_{\text{bug}} = \frac{1}{n}\cdot\frac{1}{n^2}\sum_{i,j} \ell_{ij} = \frac{\mathcal{L}_{\text{ref}}}{n^2}
$$

where:
- $n$ is the local batch, $N$ the candidates scored, $s$ bytes per logit, $c$ the open_clip `chunk_size`;
- $\ell_{ij}$ is the per-pair loss; $\mathcal{L}_{\text{ref}} = \frac{1}{n}\sum_{i,j} \ell_{ij}$ is the reference reduction.

Step by step:
1. In `gather` mode a rank's pairwise activations hold $n \times N$ logits (blockwise, but all retained for backward unless chunked).
2. With `chunk_size` $c$, only $c \times N$ at a time.
3. For the reduction bug: `mean` divides the $n^2$ pair sum by $n^2$, the extra `/ n` divides again.

**Break cases:**
- Reducing in bf16: at large batches the sum over pairs can overflow even though each pair is finite; open_clip upcasts for this reason (**O**, CLM-017).
- Passing `dist_impl='shift'` from an old script: it now runs `bidir` with a `FutureWarning`; `reduce` now runs `gather` (**O**, CLM-017).
- Initializing a SigLIP model from config in transformers and training without setting $t'$ and $b$.
- Serving a fixed-resolution SigLIP 2 checkpoint through `AutoTokenizer` and trusting the docs' "lowercased automatically": "Nike" and "nike" are different token sequences to a tower that only ever saw lowercase (**O**, CLM-033).
- Tokenizing without `padding="max_length", max_length=64`: sequence length differs from training (**O**, CLM-034).

**Worked Example:**
- Reduction bug at $n = 64$, initialization $s \equiv 0$, $t = 10$, $b = -10$: reference loss per image $10 + 63 \times 0.0000454 = 10.0029$; buggy loss $10.0029 / 64^2 = 0.00244$. The run reports a loss near 0.002 at step 0 (**D**, CLM-016).
- Chunking at $n = 4{,}096$ local, $N = 32{,}768$, fp32: $4{,}096 \times 32{,}768 \times 4 = 536{,}870{,}912$ B (537 MB) of pairwise logits; with `chunk_size` 512: $67{,}108{,}864$ B (67 MB), 8x less.
- SigLIP 2's ACID keep ratio: $32\text{k} / 64\text{k} = 0.5$ of each super-batch (author-reported) (**O**, CLM-021).

**Knowledge Check:** Why does the sigmoid loss allow a ring exchange where the softmax loss needs a global normalizer per row? A colleague reports SigLIP loss 0.002 at step 0 with batch 64; what do you check first?

**Guided Practice:** (a) Compute the buggy step-0 loss at $n = 256$ and the same initialization. (b) Build a transformers `SiglipModel` from its config and from a pretrained checkpoint; print `logit_scale.exp()` and `logit_bias` for both, and record the transformers commit. (c) Load `AutoTokenizer` for `google/siglip2-base-patch16-224` and `google/siglip2-base-patch16-naflex`; print the tokenizer class and compare `input_ids` for "A Photo of a CAT" and "a photo of a cat", then for "a cat" with and without `padding="max_length", max_length=64`.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Reference $10 + 255 \times 0.0000454 = 10.0116$; buggy $10.0116 / 65{,}536 = 0.000153$.
  - (b) From config: $t = 1$, $b = 0$; from checkpoint: the trained values, which must be reported rather than assumed.
  - (c) At transformers `0012fdd5`: `GemmaTokenizer` with different ids for the fixed-resolution checkpoint, `Siglip2Tokenizer` with equal ids for NaFlex; 3 ids unpadded and 64 padded. At another commit, record what you observe: a different result is a change in the library, not an error in the exercise.
- *Common Failure*: Treating a very small step-0 loss as fast convergence; trusting library docs for a preprocessing contract instead of asserting it on token ids.
- *Diagnostic Hint*: Assert the step-0 loss against Lesson 3.4's prediction before training any real step.
- *Concept to Revisit*: Reduction; framework initialization defaults.

**Learning Outcome:** Choose a distributed sigmoid-loss implementation, verify its reduction and initialization against the paper at a pinned commit, and state what SigLIP 2 adds beyond the loss.

*(Effort: 60m instruction, 30m practice)*

### Lesson 3.6 — Data Curation I: Noisy Web Pairs, Score Filtering, and Deduplication

**Engineering Question:** Which web image-text pairs should a contrastive model train on, and how do you know a filter helped rather than just shrank the pool?

**Concepts & Definitions:**
- **Noisy web pairs:** ALIGN trains on 1.8B alt-text pairs with only frequency-based filtering and reports that scale compensates for noise; its Table 8 shows that fewer in-batch negatives hurt (**O**, CLM-008).
- **CLIP-score filtering:** keep a pair if a reference CLIP model's image-text cosine exceeds a threshold. DataComp's `laion2b` baseline is OpenAI B/32 CLIP score $\ge 0.28$ plus an English filter; `get_threshold` turns a target keep fraction into a threshold (**O**, CLM-023).
- **DataComp benchmark:** fixed training recipe, the dataset is the variable. At xlarge (12.8B pool), ImageNet accuracy: no filtering 0.723; LAION-2B filter 0.755; CLIP L/14 top 30% 0.764; image-based ∩ CLIP score 0.792, keeping 12.8B, 1.3B, 3.8B and 1.4B pairs (author-reported) (**O**, CLM-023).
- **Data filtering networks (DFN):** a filter model's own downstream accuracy does not predict how good a dataset it selects; DFN-5B trains a ViT-H to 84.4% ImageNet (author-reported) (**O**, CLM-024).
- **Semantic deduplication (SemDeDup):** cluster embeddings and remove near-duplicates; the authors remove 50% of LAION-440M with minimal performance loss (author-reported) (**O**, CLM-024).
- **OpenAI's curation:** CLIP §2.2 describes only an outline: 400M pairs from public internet sources whose text includes one of 500,000 queries, approximately class-balanced "by including up to 20,000 (image, text) pairs per query" (**O**, CLM-031). The query list, sources, matching and filters are not published; MetaCLIP says the specifics "have remained a mystery" and reconstructs them (Lesson 3.7).

**Mechanism Explanation:**
- A contrastive loss treats every pair as a true match. A mismatched pair is a wrong positive and also a batch of wrong negatives for everyone else.
- Score filtering removes mismatches but inherits the scorer's biases. A threshold set with an English CLIP removes non-English and unusual-but-correct pairs together.
- Filtering by fraction is not filtering by quality. DataComp's best row keeps about the same number of pairs as LAION-2B (1.4B vs 1.3B) yet scores 3.7 points higher, so what is kept matters more than how much (**D**, CLM-026).
- Duplicates waste compute and act as false negatives when two copies land in the same batch. SemDeDup removes them in embedding space, so the threshold is a semantic decision and must be checked by inspection.
- The DataComp threshold code keeps scores $\ge$ the value at sorted index $\lfloor nf \rfloor$, so it keeps $\lfloor nf \rfloor + 1$ items with distinct scores: one more than the nominal fraction, negligible at pool scale but visible on a 10-item test (**D**, CLM-026).

**Quantitative Model / Derivation:**

$$
\text{keep}(x) = \mathbb{1}\big[\text{score}(x) \ge \theta_f\big], \qquad \theta_f = \text{sort}_{\downarrow}(\text{score})\big[\lfloor |D| f \rfloor\big], \qquad \Delta_{\text{acc}} = \text{acc}(D_{\text{filt}}) - \text{acc}(D_{\text{pool}})
$$

where:
- $D$ is the pool, $f$ the target keep fraction and $\theta_f$ the threshold computed by `get_threshold` (**O**, CLM-023);
- $\Delta_{\text{acc}}$ is measured with a fixed training recipe and a fixed number of seen samples, as in DataComp.

Step by step:
1. Score every pair with a fixed, versioned scorer.
2. Sort descending and read the threshold at index $\lfloor |D| f \rfloor$.
3. Keep pairs at or above the threshold; count what is kept, by language and by concept.
4. Train with the same recipe and seen-sample budget; compare to the unfiltered pool.

**Break cases:**
- Filtering with the same model you then evaluate against: the filter selects for that model's preferences.
- Comparing filtered and unfiltered datasets at different numbers of seen samples: the filter's effect is confounded with epochs.
- A semantic-dedup threshold tuned on one domain applied to product photos where near-identical images with different captions are the point.

**Worked Example:**
- DataComp xlarge: image-based ∩ CLIP score minus no filtering $= 0.792 - 0.723 = 0.069$ (6.9 points), keeping $1.4/12.8 = 10.9\%$ of the pool; LAION-2B filter keeps $1.3/12.8 = 10.2\%$ for 0.755; CLIP L/14 top 30% keeps 3.8B for 0.764 (author-reported numbers; arithmetic **D**, CLM-026).
- Threshold on ten synthetic scores $[0.35, 0.31, 0.30, 0.29, 0.28, 0.27, 0.25, 0.22, 0.20, 0.15]$ with $f = 0.3$: index 3 gives $\theta = 0.29$ and four pairs are kept, not three (**D**, CLM-026).
- With the fixed LAION-style threshold 0.28 the same list keeps five pairs.

**Knowledge Check:** Why can a filter that removes 90% of a pool improve accuracy at the same compute? Why does DFN's result warn against picking the best-scoring CLIP model as the filter?

**Guided Practice:** (a) On the ten-score list, compute the kept count for $f = 0.5$ with the DataComp rule and with the exact top-$\lfloor |D| f \rfloor$ rule. (b) Score 5,000 pairs with an open CLIP checkpoint, sweep thresholds $\{0.20, 0.24, 0.28, 0.32\}$, and report kept count by caption language and 20 random rejected pairs at each threshold.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) Index 5 gives $\theta = 0.27$: six kept with the DataComp rule, five with exact top-$k$.
  - (b) A table of kept fraction per language and a labelled sample of rejected pairs showing which are true mismatches.
- *Common Failure*: Reporting only the kept fraction, not what kind of pairs were removed.
- *Diagnostic Hint*: Read the rejected pairs just below the threshold; that is where the filter's bias lives.
- *Concept to Revisit*: Score filtering; filter-induced bias.

**Learning Outcome:** Design and evaluate a score filter and a semantic dedup step with a fixed recipe, and state what each removes.

*(Effort: 60m instruction, 30m practice)*

### Lesson 3.7 — Data Curation II: Metadata Balancing, Multilingual Scaling, and Online Batch Curation

**Engineering Question:** How do you keep the long tail of concepts and languages in a curated pool, and how do you curate the batch itself during training?

**Concepts & Definitions:**
- **MetaCLIP balancing:** match captions against a metadata list of entries (concepts), count matches per entry, and keep a pair matched to entry $e$ with probability $t / \max(\text{count}_e, t)$; the paper uses $t = 20$k for its 400M and 1B sets and $t = 170$k for 2.5B (**O**, CLM-025). The 400M value equals CLIP's stated cap of "up to 20,000 (image, text) pairs per query" (**O**, CLM-031).
- **MetaCLIP code:** `balancing.py` sets `entry_count[entry_count < t] = t; entry_prob = t / entry_count`, and a pair is kept if any of its matched entries is drawn; `balance_sampling.py` implements the same rule over an inverted index (**O**, CLM-025).
- **Meta CLIP 2:** worldwide curation with per-language metadata; English is 44% of pairs, so the global batch is scaled 2.3x to keep English seen pairs comparable; the "curse of multilinguality" is broken at ViT-H/14 with scaled seen pairs and persists at ViT-L/14 (author-reported) (**O**, CLM-022).
- **Online curation:** SigLIP 2's ACID selects the training batch from a larger super-batch during training (**O**, CLM-021); CABS builds batches by concept online (DM/FM variants), and FALCON learns batch construction that controls false negatives, reporting that hard-negative mining without false-negative control degrades results (author-reported) (**O**, CLM-027).

**Mechanism Explanation:**
- Web text is head-heavy: a few entries (common words) match millions of captions while most entries match a few. Uniform sampling spends most of the budget on the head.
- The cap $t$ flattens the head: an entry with count above $t$ contributes about $t$ pairs in expectation; tail entries keep everything. CLIP's paper gives only this outline (500,000 queries, up to 20,000 pairs per query); MetaCLIP's $t$ and its matching code are a reconstruction, not OpenAI's pipeline (**O**, CLM-031, CLM-025).
- A pair that matches several entries is kept if any draw succeeds, so its keep probability is $1 - \prod_e (1 - p_e)$, higher than any single $p_e$.
- The demo `balancing.py` iterates over each record's texts and appends the record once per text that passes, so a record with several texts can appear more than once; the pipeline implementation works on unique pair offsets (**O**, CLM-025).
- Multilingual data competes with English for the same capacity and seen-pair budget. Meta CLIP 2 scales the batch so the English share of the budget does not shrink, and still finds that model size decides whether the English regression disappears (**O**, CLM-022).
- Online curation moves selection into the training loop: it reacts to the current model but costs extra forward passes on the super-batch, and its selection biases are as real as an offline filter's (F1's explicit de-biasing step exists for this reason) (**O**, CLM-021).
- Hard-negative mining is curation of negatives. Without a false-negative control it selects near-duplicates as negatives and hurts (**O**, CLM-027); compare core [Module 09](../../advanced-ai-engineering/09-retrieval-engineering/README.md), Lesson 9.7.
- Hypothesis for LAB E: at a fixed pair budget, balancing raises tail-concept retrieval relative to uniform sampling and a pure score filter, at some cost on head concepts (**H**, CLM-030).

**Quantitative Model / Derivation:**

$$
p_e = \frac{t}{\max(c_e, t)}, \qquad \mathbb{E}[\text{kept}_e] \approx \min(c_e, t), \qquad p(\text{keep pair } x) = 1 - \prod_{e \in E(x)} \big(1 - p_e\big), \qquad B_{\text{global}}' = \frac{B_{\text{global}}}{\rho_{\text{en}}}
$$

where:
- $c_e$ is the match count of entry $e$, $t$ the cap, $E(x)$ the entries matched by pair $x$;
- $\mathbb{E}[\text{kept}_e]$ counts pairs matched to $e$ that survive their own entry's draw (pairs kept through other entries add to it);
- $\rho_{\text{en}}$ is the English share of pairs; the last expression is the batch that keeps English pairs per batch constant (**D**, CLM-026).

Step by step:
1. Count matches per entry over the pool.
2. Raise counts below $t$ to $t$; set $p_e = t / c_e$.
3. For each pair, draw each matched entry; keep if any draw succeeds.
4. Report the kept count per entry and the head share before and after.

**Break cases:**
- Choosing $t$ by copying a paper value at a different pool size: $t$ = 20k on a 50M pool keeps almost everything.
- Metadata in one language applied to a multilingual pool: non-English concepts never match and are dropped or never balanced.
- Online selection that uses the model being trained as the only scorer: early mistakes are reinforced.

**Worked Example ($t = 20{,}000$):**
- Entries with counts 5,000, 20,000 and 1,000,000 get $p_e = 1.0, 1.0, 0.02$; expected kept 5,000, 20,000, 20,000.
- Pool share of the head entry: before $1{,}000{,}000 / 1{,}025{,}000 = 97.6\%$; after $20{,}000 / 45{,}000 = 44.4\%$.
- A caption matching two head entries with $p = 0.02$ each: $1 - 0.98^2 = 0.0396$; matching one head and one tail entry: 1.0.
- Meta CLIP 2: $1 / 0.44 = 2.27$, consistent with the reported 2.3x batch (**D**, CLM-026).

**Knowledge Check:** Why does balancing increase the effective number of distinct concepts per batch? What does the Meta CLIP 2 result say about whether data alone can fix a multilingual regression?

**Guided Practice:** (a) With $t = 1{,}000$ and counts $[50, 900, 3{,}000, 40{,}000]$, compute $p_e$, expected kept per entry and the largest entry's share before and after. (b) Run MetaCLIP-style balancing on a 50k-caption pool with a 500-entry metadata list; report the kept count, the per-entry histogram before and after, and the number of duplicate records produced by the demo code path.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $p = [1, 1, 0.333, 0.025]$; expected kept $[50, 900, 1{,}000, 1{,}000]$; largest share $40{,}000/43{,}950 = 91.0\%$ before, $1{,}000/2{,}950 = 33.9\%$ after.
  - (b) Histograms on a log axis showing the flattened head, and a dedup count by record id.
- *Common Failure*: Reporting only the total kept count, which hides whether the head was flattened.
- *Diagnostic Hint*: Plot kept count per entry against original count; the curve must bend at $t$.
- *Concept to Revisit*: Per-entry cap; any-entry keep rule.

**Learning Outcome:** Balance a pool with a per-entry cap, predict its effect on head and tail, and decide when online batch curation is worth its cost.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) — van den Oord, Li, Vinyals (2018). Reading pointer: §2.3, Eq. 4 and the bound $I \ge \log N - \mathcal{L}_N$ (p.3–4) (**O**, CLM-001).
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) — Radford et al., ICML 2021, PMLR 139:8748–8763 (**O**, CLM-031). Reading pointers: §2.2 dataset outline (p.3–4); Figure 3 pseudocode (p.5); §2.5 Training (temperature, clipping, batch, sharding); Tables 18–20 (p.48) hyperparameters (**O**, CLM-002, CLM-003).
- [Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision](https://arxiv.org/abs/2102.05918) — Jia et al., ICML 2021. Reading pointers: p.3 data, p.4 temperature and label smoothing, Table 8 (**O**, CLM-008).
- [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) — Zhai et al., ICCV 2023. Reading pointers: §3.2, Algorithm 1, §3.3, Figure 3, Table 2, Table 4 (**O**, CLM-014, CLM-015, CLM-013).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-013, CLM-014, CLM-017, CLM-021 and CLM-023; not a survey of industry adoption): a sigmoid loss with learnable scale and bias initialized near $t = 10$ and $b \approx -\ln N$ (checked at step 0), reduced in fp32 and divided by the number of images; a global batch near 32k unless a measured curve says otherwise; a distributed implementation chosen by memory (gather for moderate $N$, ring or chunks beyond); a curated pool built by versioned score filtering plus semantic dedup plus concept balancing, evaluated at fixed recipe and seen pairs. Recent open encoders (SigLIP 2) add captioning, self-distillation and online curation on top of the contrastive loss, so the loss explains ranking behaviour but not every feature property (**O**, CLM-021).

**WORKLOAD-DEPENDENT:**
- softmax (CLIP) versus sigmoid (SigLIP): both saturate near 32k in the SigLIP study; the sigmoid wins at small batches and on memory (**O**, CLM-013, CLM-014);
- naive accumulation versus feature-cached accumulation versus LiT when the batch does not fit (**O**, CLM-007, CLM-009);
- $t$ for balancing, filter threshold and scorer, dedup threshold (**O**, CLM-023, CLM-025);
- [Reproducible scaling laws for contrastive language-image learning](https://arxiv.org/abs/2212.07143) — Cherti et al., CVPR 2023: scaling laws with open data; batch effects are small at their scale (**O**, CLM-013);
- [LiT: Zero-Shot Transfer with Locked-image text Tuning](https://arxiv.org/abs/2111.07991) — Zhai et al., CVPR 2022 (**O**, CLM-009);
- [Provable Stochastic Optimization for Global Contrastive Learning: Small Batch Does Not Harm Performance](https://arxiv.org/abs/2202.12387) — Yuan et al., ICML 2022 (**O**, CLM-010);
- [DataComp](https://arxiv.org/abs/2304.14108) — Gadre et al., NeurIPS 2023 Datasets and Benchmarks (**O**, CLM-023); [Data Filtering Networks](https://arxiv.org/abs/2309.17425) — Fang et al. (2023) and [SemDeDup](https://arxiv.org/abs/2303.09540) — Abbas et al. (2023) (**O**, CLM-024); [Demystifying CLIP Data](https://arxiv.org/abs/2309.16671) — Xu et al. (2023) (**O**, CLM-025).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features](https://arxiv.org/abs/2502.14786) — Tschannen et al. (2025): sigmoid loss plus captioning decoder, self-distillation, masked prediction, ACID online curation, de-biasing; changes the CURRENT DEFAULT from "loss only" to "loss plus auxiliary objectives" (**O**, CLM-021).
- [Meta CLIP 2: A Worldwide Scaling Recipe](https://arxiv.org/abs/2507.22062) — Chuang et al. (2025): worldwide metadata, 2.3x batch, curse of multilinguality broken at ViT-H/14 only (**O**, CLM-022).
- [Global Minimizers of Sigmoid Contrastive Loss](https://arxiv.org/abs/2509.18552) — Bangachev et al., NeurIPS 2025: constellations, global thresholdability, relative bias (**O**, CLM-020).
- [NeuCLIP: Efficient Large-Scale CLIP Training with Neural Normalizer Optimization](https://arxiv.org/abs/2511.08417) — Wei et al., ICLR 2026: a network predicts per-sample log-normalizers (**O**, CLM-010).
- [Concept-Aware Batch Sampling Improves Language-Image Pretraining](https://arxiv.org/abs/2511.20643) — Ghosh et al., CVPR 2026, and [FALCON](https://arxiv.org/abs/2505.11192) — Kim et al., CVPR 2026: online, concept-aware and false-negative-aware batch construction (**O**, CLM-027).
- [No Hard Negatives Required](https://arxiv.org/abs/2603.25722) — Pham et al. (2026): compositionality from concept-centric captions; read at abstract level and taught in Vision-Language Module 04.

**LEGACY / INSUFFICIENT:**
- a hand-written training loop around openai/CLIP's model with no temperature clamp;
- SigLIP initialized from a framework default ($t = 1$, $b = 0$) or reduced by mean over pairs;
- naive gradient accumulation presented as equivalent to a large contrastive batch;
- tutorials that rely on `local_loss=False`, `gather_with_grad=False` or `dist_impl='shift'`/`'reduce'` behaving as they did before open_clip PR #1318;
- "bigger batch is always better" without a fixed seen-pair comparison;
- a single CLIP-score threshold chosen without inspecting what it removes, or a curation result reported at a different training budget.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| openai/CLIP @ `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` | `clip/model.py` | `CLIP.__init__` (L295), `CLIP.forward` (L363) | `logit_scale = log(1/0.07)`; L2 norm; `logit_scale.exp()`; no clamp (**O**, CLM-004) |
| huggingface/transformers @ `0012fdd57534259b2415c32ae0b7430bdf6bc4ea` | `src/transformers/models/clip/modeling_clip.py`, `configuration_clip.py` | `image_text_contrastive_loss` (L51); `logit_scale_init_value` | `(caption_loss + image_loss) / 2.0`; 2.6592 (**O**, CLM-004) |
| mlfoundations/open_clip @ `8a018929df0d805ae19f564912a52f47a020623f` | `src/open_clip/loss.py` | `ClipLoss` (L60), `get_ground_truth` (L96), `get_logits` (L109) | local × gathered logits; rank label offset; legacy flags ignored with `FutureWarning` (**O**, CLM-005) |
| open_clip @ same | `src/open_clip/loss.py` | `SigLipLoss` (L393), `_loss` (L453), `_chunked_loss` (L472), `forward` (L576) | fp32 reduction; `sum / B`; `gather`/`bidir`/`a2a`/`permute`; aliases; `chunk_size` (**O**, CLM-017) |
| open_clip @ same | `src/open_clip_train/main.py`; `src/open_clip/model.py`; `src/open_clip/task/image_text_task.py`; `src/open_clip_train/train.py` | `--siglip` init (L243–245); defaults (L421–422); `clamp_logit_scale` (L99); clamp call (L178–179) | $\ln 10$ / $-10$ for SigLIP; $\ln(1/0.07)$ default; clamp $[0, \ln 100]$ after step (**O**, CLM-006) |
| open_clip @ same | `src/open_clip_train/train.py`; `src/open_clip_train/params.py` | `_train_step_eager` (L182–262); `--accum-freq` | `no_grad` feature cache, replay with cached negatives; rejected for models without cached accumulation (**O**, CLM-007) |
| google-research/big_vision @ `7f662cea36eedf97ec34719202edfe3f1953de5b` | `big_vision/trainers/proj/image_text/siglip.py`; `big_vision/models/proj/image_text/two_towers.py`; `big_vision/configs/proj/image_text/siglip_lit_coco.py` | `update_fn.loss_fn` (~L287–308); `TwoTowerModel`; config | `-ones + 2*eye`; per-row sum then mean; class defaults 1.0/None; config 10.0/−2.71 (**O**, CLM-018) |
| transformers @ same | `src/transformers/models/siglip/modeling_siglip.py` | `SiglipModel.forward`; `_init_weights` (L415–416) | `exp(scale)` and bias; `nll.mean()`; zeros init for both (**O**, CLM-019) |
| transformers @ same | `src/transformers/models/auto/tokenization_auto.py`; `src/transformers/models/siglip2/tokenization_siglip2.py` | `TOKENIZER_MAPPING_NAMES` (L344–345); `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS` (~L402–445); `AutoTokenizer.from_pretrained` (~L875–910); `Siglip2Tokenizer` | `"siglip2"` (NaFlex) rerouted to `Siglip2Tokenizer` with `Lowercase`; `"siglip"` (fixed-resolution) keeps Hub `GemmaTokenizer`, no lowercasing; executed (**O**, CLM-033) |
| facebookresearch/MetaCLIP @ `f47f7841f6a91cc5676729a3d125519393d87d1e` | `metaclip/metaclip1/balancing.py`; `metaclip/metaclip1/indexing/balance_sampling.py` | `main`, `balance_sampling` | `t / max(count, t)`; any-entry keep; demo appends per text (**O**, CLM-025) |
| mlfoundations/datacomp @ `4a8df1992566ef8334773f7152e1855b1f716162` | `baselines/apply_filter.py` | `laion2b` branch; `get_threshold` | B/32 score $\ge 0.28$ + English; fraction → threshold at sorted index (**O**, CLM-023) |

Scope statement: all traces are static readings at the listed commits on 2026-12-22, except the SigLIP 2 tokenizer row, whose behaviour was also executed (tokenizer files only). open_clip's loss file was rewritten five days before the cutoff; re-pin and re-read before relying on a mode name. Line numbers are from the pinned files and move between commits.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — CLIP Loss and Learned Temperature

- **Objective:** implement the symmetric loss and the log-parameterized temperature, match two libraries, and observe the temperature run to its clamp.
- **Pre-Registered Hypothesis:** the hand loss matches open_clip's `ClipLoss` and transformers' `image_text_contrastive_loss` within $10^{-5}$; with a learned $\theta$ on easy frozen features, $\lambda$ reaches 100 and stays clamped, and the unclamped run keeps growing (**D**, CLM-011).
- **Independent Variables:** $\lambda$ fixed versus learned, clamp on/off, label smoothing 0 versus 0.1, duplicate-caption rate in the batch.
- **Dependent Variables:** loss, loss as a fraction of $\log N$, $\lambda$ per step, fraction of steps at the clamp, validation Recall@1 on held-out pairs.
- **Break & Falsify:** drop L2 normalization on one side; implement only the image→text direction; inject 10% duplicate captions; read `logit_scale` as $\lambda$.
- **Alignment:** Lessons 3.1 and 3.2.
- **Effort Estimate:** 3h.

### LAB B — Simulated Multi-Rank ClipLoss and Gradient Caching

- **Objective:** run a 4-process CPU `torch.distributed` (gloo) contrastive loss on frozen-feature projection heads, then compare full-batch, naive-accumulated and feature-cached gradients.
- **Pre-Registered Hypothesis:** with dropout off and fixed inputs, the feature-cached gradient equals the full-batch gradient to floating-point tolerance and the naive-accumulated gradient does not; with dropout on, the cached gradient deviates (**H**, CLM-028).
- **Independent Variables:** world size, local batch, accumulation scheme ($k$), rank label offset on/off, dropout on/off.
- **Dependent Variables:** max absolute gradient difference to the full batch, loss value, negatives per positive, forward/backward counts and wall time.
- **Break & Falsify:** remove the `num_logits * rank` offset; gather without gradients; use different per-rank batch sizes; re-draw augmentation between cache and replay.
- **Alignment:** Lesson 3.3.
- **Effort Estimate:** 3h.

### LAB C — SigLIP Loss, Bias Prior, Reduction, and Framework Defaults

- **Objective:** implement the sigmoid loss, assert the step-0 loss from $N$, $t$ and $b$, and audit three codebases' initialization and reduction at their pinned commits.
- **Pre-Registered Hypothesis:** the step-0 loss equals $-\log\sigma(b) + (N-1)(-\log\sigma(-b))$ at $s \approx 0$ (**D**, CLM-016); a from-config transformers model starts at $(1, 0)$ (**O**, CLM-019); on a small LiT run, $b = 0$ initialization trains slower than $b = -\ln(N-1)$; mixed-case text queries to a SigLIP 2 checkpoint lose retrieval quality when case and padding are not reproduced (**H**, CLM-029).
- **Independent Variables:** $b$ init $\in \{0, -\ln(N-1), -10\}$, $t'$ init $\in \{0, \ln 10\}$, reduction (reference, mean over pairs, mean/n), text preprocessing path (lowercase on/off, padding mode).
- **Dependent Variables:** step-0 loss, loss curve, learned $t$ and $b$, Recall@1 on held-out pairs, cosine between text embeddings of "Dog" and "dog" under each path, and a load-time contract check: tokenizer class and whether `input_ids("Dog") == input_ids("dog")` for a fixed-resolution and a NaFlex SigLIP 2 checkpoint (predicted at the pinned commit: unequal and equal, **O**, CLM-033).
- **Break & Falsify:** reduce in bf16 at a large synthetic batch; use the buggy `mean / n`; build `SiglipModel` from config and train; serve a fixed-resolution SigLIP 2 checkpoint through `AutoTokenizer` relying on the docs' automatic lowercasing, then add explicit `lower()` and confirm the contract check passes. If the case-variant cosine and Recall@1 do not move between the two paths, CLM-029 is falsified for that checkpoint.
- **Alignment:** Lessons 3.4 and 3.5.
- **Effort Estimate:** 3h.

### LAB D — CLIP-Score Filtering and Semantic Deduplication

- **Objective:** score a 20k-pair web sample, sweep the filter threshold and a dedup threshold, train LiT-style text heads on each subset at fixed seen pairs, and record what each step removed.
- **Pre-Registered Hypothesis:** accuracy is non-monotone in the threshold at fixed seen pairs, and the best threshold removes a disproportionate share of non-English or rare-concept pairs (**H**, CLM-030).
- **Independent Variables:** scorer checkpoint, threshold or keep fraction, dedup cosine threshold, seen-pair budget (fixed).
- **Dependent Variables:** kept count by language and concept, held-out retrieval Recall@1, labelled precision of rejected pairs near the threshold, duplicate clusters removed.
- **Break & Falsify:** use the evaluation model as the scorer; compare subsets at different epochs; set the dedup threshold so loose that paraphrases are removed.
- **Alignment:** Lesson 3.6.
- **Effort Estimate:** 3h.

### LAB E — MetaCLIP Balancing on a Small Caption Pool

- **Objective:** implement metadata matching and per-entry balancing on a 50k-caption pool, compare with uniform sampling and score filtering at the same pair budget.
- **Pre-Registered Hypothesis:** at a fixed budget, balancing raises tail-concept retrieval and lowers the head share, at some cost on head concepts (**H**, CLM-030).
- **Independent Variables:** $t$, metadata list (English only versus multilingual), selection method (uniform, score filter, balancing), pair budget (fixed).
- **Dependent Variables:** per-entry kept histogram, head share, tail-concept and head-concept Recall@1, duplicate records from the demo path.
- **Break & Falsify:** copy $t = 20$k to the 50k pool; use English-only metadata on multilingual captions; append per text as the demo does and count duplicates.
- **Alignment:** Lesson 3.7.
- **Effort Estimate:** 2h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))

S = [[0.8, 0.2, 0.1], [0.3, 0.7, 0.2], [0.1, 0.4, 0.6]]

def clip_parts(M, lam):
    n = len(M)
    L = [[lam * x for x in r] for r in M]
    i2t = [lse(L[i]) - L[i][i] for i in range(n)]
    t2i = [lse([L[r][i] for r in range(n)]) - L[i][i] for i in range(n)]
    return i2t, t2i, (sum(i2t) / n + sum(t2i) / n) / 2

# Lesson 3.1: CLIP loss, uniform start, bounds
i2t, t2i, loss = clip_parts(S, 10)
assert [round(x, 4) for x in i2t] == [0.0034, 0.0247, 0.1328]
assert [round(x, 4) for x in t2i] == [0.0076, 0.0550, 0.0247]
assert round(sum(i2t) / 3, 4) == 0.0537 and round(sum(t2i) / 3, 4) == 0.0291 and round(loss, 4) == 0.0414
assert math.isclose(clip_parts([[0.5] * 3] * 3, 10)[2], math.log(3))
assert round(math.log(3), 4) == 1.0986
assert round(math.log(32768), 2) == 10.40 and round(math.log(10), 2) == 2.30
assert round(lse([3, 7, 7]) - 7, 4) == 0.7023

# Lesson 3.2: temperature gradient, init, clamp
def dlam(row, i, lam):
    z = [lam * x for x in row]
    Z = lse(z)
    return sum(math.exp(v - Z) * s for v, s in zip(z, row)) - row[i]
g = [dlam(S[i], i, 10) for i in range(3)]
assert [round(x, 4) for x in g] == [-0.0021, -0.0104, -0.0266] and all(x < 0 for x in g)
assert round(10 * g[2], 3) == -0.266
a, b, l07 = clip_parts(S, 1 / 0.07)
assert round(sum(a) / 3, 4) == 0.0203 and round(sum(b) / 3, 4) == 0.0065 and round(l07, 4) == 0.0134
assert round(clip_parts(S, 1)[2], 4) == 0.8073
assert round(math.log(1 / 0.07), 4) == 2.6593 and abs(math.log(1 / 0.07) - 2.6592) < 1e-4
assert round(math.log(100), 4) == 4.6052 and math.isclose(math.exp(math.log(100)), 100)
assert math.isclose(1 / 100, 0.01) and math.exp(0) == 1

# Lesson 3.3: distributed batch accounting
N, P, d = 32768, 256, 512
n = N // P
assert n == 128 and N * N * 4 == 4_294_967_296
assert n * N * 4 == 16_777_216 and N * d * 2 == 33_554_432
assert round(2 * 33_554_432 / 1e6) == 67
assert list(range(n * 3, n * 4))[0] == 384 and list(range(n * 3, n * 4))[-1] == 511
assert round(math.log(128), 2) == 4.85 and round(math.log(8192), 2) == 9.01
k, micro = 4, 8192
assert k * micro == N and micro - 1 == 8191 and k * micro - 1 == 32767
assert (2 * k, k) == (8, 4)
assert 65536 // 512 == 128 and 128 * 65536 * 4 == 33_554_432 and 65536 * 768 * 2 == 100_663_296
assert round(73.2 - 73.1, 1) == 0.1 and round(32.5 - 23.7, 1) == 8.8

# Lesson 3.4: SigLIP loss, imbalance, prior
def sig(x):
    return 1 / (1 + math.exp(-x))
def nls(x):  # -log sigmoid(x), stable
    return math.log1p(math.exp(-x)) if x > -30 else -x
def siglip_parts(M, t, b):
    m = len(M)
    pos = sum(nls(t * M[i][i] + b) for i in range(m))
    neg = sum(nls(-(t * M[i][j] + b)) for i in range(m) for j in range(m) if i != j)
    return pos, neg, (pos + neg) / m
Z = [[0.0] * 3 for _ in range(3)]
pos, neg, l0 = siglip_parts(Z, 10, -10)
assert round(pos, 4) == 30.0001 and round(neg, 4) == 0.0003 and round(l0, 4) == 10.0001
assert round(nls(-10), 4) == 10.0000 and round(nls(10), 7) == 0.0000454
assert math.isclose(siglip_parts(Z, 10, 0)[2], 3 * math.log(2)) and round(3 * math.log(2), 4) == 2.0794
pos, neg, lt = siglip_parts(S, 10, -5)
assert round(pos, 4) == 0.4888 and round(neg, 4) == 0.5737 and round(lt, 4) == 0.3541
assert [round(sig(10 * x - 5), 3) for x in S[0]] == [0.953, 0.047, 0.018]
assert round(32767 / 32768 * 100, 3) == 99.997
assert 16384 ** 2 - 16384 == 268_419_072
assert round(-math.log(32767), 2) == -10.40 and round(-math.log(511), 2) == -6.24
assert round(sig(-10) * 1e5, 2) == 4.54 and round(1 / 32768 * 1e5, 2) == 3.05
assert round(sig(-2.71), 4) == 0.0624 and round(1 / 512, 5) == 0.00195
assert round(63.0 - 53.7, 1) == 9.3
bs = -math.log(4095)
assert round(bs, 3) == -8.318
per_img = nls(bs) + 4095 * nls(-bs)
assert round(4095 * nls(-bs), 3) == 1.000 and round(per_img, 3) == 9.318

# Lesson 3.5: reduction bug, chunk memory, ACID ratio
def step0_ref(n, t=10, b=-10):
    return nls(b) + (n - 1) * nls(-b)
assert round(step0_ref(64), 4) == 10.0029 and round(step0_ref(64) / 64 ** 2, 5) == 0.00244
assert round(step0_ref(256), 4) == 10.0116 and round(step0_ref(256) / 256 ** 2, 6) == 0.000153
assert 4096 * 32768 * 4 == 536_870_912 and 512 * 32768 * 4 == 67_108_864
assert 536_870_912 // 67_108_864 == 8
assert 32 / 64 == 0.5

# Lesson 3.6: DataComp arithmetic and threshold rule
assert round(0.792 - 0.723, 3) == 0.069 and round(0.792 - 0.755, 3) == 0.037
assert round(1.4 / 12.8 * 100, 1) == 10.9 and round(1.3 / 12.8 * 100, 1) == 10.2
scores = [0.35, 0.31, 0.30, 0.29, 0.28, 0.27, 0.25, 0.22, 0.20, 0.15]
def datacomp_keep(xs, f):
    th = sorted(xs, reverse=True)[int(len(xs) * f)]
    return th, sum(1 for x in xs if x >= th)
assert datacomp_keep(scores, 0.3) == (0.29, 4)
assert datacomp_keep(scores, 0.5) == (0.27, 6) and int(len(scores) * 0.5) == 5
assert sum(1 for x in scores if x >= 0.28) == 5

# Lesson 3.7: MetaCLIP balancing, Meta CLIP 2 batch
def probs(counts, t):
    return [t / max(c, t) for c in counts]
assert probs([5000, 20000, 1_000_000], 20000) == [1.0, 1.0, 0.02]
kept = [min(c, 20000) for c in (5000, 20000, 1_000_000)]
assert kept == [5000, 20000, 20000] and sum(kept) == 45000
assert round(1_000_000 / 1_025_000 * 100, 1) == 97.6 and round(20000 / 45000 * 100, 1) == 44.4
assert round(1 - 0.98 ** 2, 4) == 0.0396 and 1 - (1 - 0.02) * (1 - 1.0) == 1.0
p = probs([50, 900, 3000, 40000], 1000)
assert [round(x, 3) for x in p] == [1.0, 1.0, 0.333, 0.025]
assert [min(c, 1000) for c in (50, 900, 3000, 40000)] == [50, 900, 1000, 1000]
assert round(40000 / 43950 * 100, 1) == 91.0 and round(1000 / 2950 * 100, 1) == 33.9
assert round(1 / 0.44, 2) == 2.27
```

## 07 Break / Incident Scenarios

### Incident 03.1 — A SigLIP Retrain That "Converged" at Step 0 and a Search Index That Lost Capitalized Queries

**Incident Symptoms:**
A team moves its product-search encoder from an open_clip CLIP run to an in-house SigLIP run on transformers, and at the same time refreshes the training pool with a stricter CLIP-score filter and doubles the global batch from 32k to 64k "for more negatives". The new training dashboard shows loss 0.002 at step 0 and almost flat afterwards. Offline English retrieval is slightly worse than the old model; Chinese-language retrieval is much worse; the learned bias stays near 0 for the first 10k steps. A parallel experiment that serves a public SigLIP 2 checkpoint instead shows good offline numbers, but after deployment capitalized one-word queries ("Nike", "iPhone") return near-identical results. A distributed fine-tune launched from an old script logs `FutureWarning` about `local_loss` and `dist_impl='shift'`.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** wrong loss reduction (mean over pairs or `mean / n`); from-config initialization at $(t, b) = (1, 0)$; bf16 reduction overflow; batch beyond saturation for the multilingual slice; filter removed non-English pairs; dedup or balancing step skipped in the refresh; serving tokenizer not reproducing training-time case and padding; legacy distributed flags now ignored or aliased; plain data or traffic shift.
2. **Identify Missing Evidence:** loss code and reduction; initial `logit_scale.exp()` and `logit_bias`; dtype of the reduction; global batch, seen pairs and steps for both runs; kept count per language before and after the new filter; transformers and open_clip commits; serving tokenizer class, lowercasing and padding settings; text-embedding cosine for case variants.
3. **Design Discriminating Measurements:** compute the predicted step-0 loss for the configured $N$, $t$, $b$ and compare with 0.002 (a ratio near $n^2$ identifies the `mean / n` bug); print initial $(t, b)$ from the model object; re-run 1k steps with the reference reduction and $(\ln 10, -10)$; compare per-language kept fractions under old and new filter; train the 32k and 64k configurations to the same seen pairs on a small scale; check whether the serving checkpoint is fixed-resolution (`model_type: "siglip"`, `GemmaTokenizer`, no lowercasing at the pinned commit) or NaFlex, compare `input_ids` for "Nike" and "nike", then embed both through the serving path and the training path and compare cosines.
4. **Rank Explanations:** order by the first measurement that diverges from prediction; do not attribute the Chinese regression to the batch size before excluding the filter's language effect, and do not attribute the capitalization collapse to the model before checking the tokenizer path.
5. **Intervene:** fix the reduction and initialization; set the batch from a seen-pair-matched curve; rebalance or relax the filter for non-English pairs; lowercase in application code and pad to 64 for the text tower, and assert case-variant token equality at load rather than trusting library docs; replace legacy flags with explicit current `dist_impl` values.
6. **Remeasure:** step-0 loss against prediction, learned $(t, b)$ trajectory, per-language retrieval with uncertainty, kept-count report per language and concept, case-variant cosine on a fixed query list, and the warning-free distributed launch.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — A Multilingual Product-Image Encoder on a Fixed Budget

A retailer wants its own image-text encoder for catalog search in four languages. It has 300M scraped product image-caption pairs, a 256-GPU allocation for two weeks, and a requirement that brand names (often capitalized, often rare) are retrievable. Pretraining from scratch, LiT on a public image tower, and fine-tuning a public SigLIP 2 checkpoint are all on the table.

**Required Deliverables:**
1. choice of loss (softmax or sigmoid) and route (from scratch, LiT, fine-tune), with the cost argument in GPU-hours and the evidence it rests on;
2. hand computation of both losses on a 3 x 3 batch of your own, and the step-0 loss predicted for your planned $N$, $t$, $b$;
3. temperature or scale/bias plan: initialization, clamp, and the telemetry that shows whether it binds;
4. distributed loss design: global batch, local batch, logit memory, gather size, accumulation scheme, and a seen-pair-matched batch-size curve from a small run;
5. curation pipeline: scorer and threshold, dedup threshold, balancing $t$ with per-language metadata, each with a kept-count report and a sample of removed pairs;
6. pinned source trace of the loss, initialization, clamp and accumulation code you will run;
7. text-preprocessing contract for the text tower (case, padding, max length) with a case-variant test;
8. an incident diagnosis separating objective, scale/prior, batch and data loss.

## 09 Required Evidence & Rubric

### Required Artifact: Contrastive Pretraining Run Card

Submit the loss and initialization audit, step-0 prediction versus observation, temperature/scale telemetry, distributed accounting, batch-size curve, curation reports, source trace, text-contract test and the Incident 03.1 diagnosis.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "CLIP aligns images and text". *Competent* explains row and column softmaxes, per-pair sigmoids and in-batch negatives. *Strong* predicts the effect of temperature, bias prior and false negatives before measuring.
- **Mathematics:** *Insufficient* quotes the formulas. *Competent* computes losses, gradients and memory. *Strong* derives the temperature runaway and the step-0 loss and checks them against a run.
- **Implementation:** *Insufficient* uses library defaults. *Competent* pins commits and reads the loss code. *Strong* finds where reductions, initializations and distributed modes differ across codebases and asserts them at load.
- **Scale:** *Insufficient* uses the largest batch that fits. *Competent* sizes logit memory and gathers. *Strong* justifies the batch with a seen-pair-matched curve and picks accumulation or LiT by cost.
- **Data:** *Insufficient* applies a threshold. *Competent* reports kept counts. *Strong* shows what each curation step removes by language and concept and measures its effect at a fixed recipe.
- **Operations:** *Insufficient* trusts a falling loss. *Competent* logs scale, bias and loss against $\log N$. *Strong* has step-0 assertions, a text-contract test and a rollback path.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| InfoNCE and CLIP loss | 3.1 | 3.1 Guided Practice (a) duplicate captions, (b) library match; LAB A | Mastery deliverable 2 | LAB A hand-versus-library loss table |
| Learned temperature | 3.2 | 3.2 Guided Practice (a) $\partial\ell/\partial\theta$, (b) clamp run; LAB A | Mastery deliverable 3 | LAB A $\lambda$-per-step curves with clamp fraction |
| Distributed batch and accumulation | 3.3 | 3.3 Guided Practice (a) sizing, (b) source trace; LAB B | Mastery deliverables 4, 6; Incident 03.1 step 3 | LAB B gradient-difference table for full, naive and cached |
| SigLIP loss and bias prior | 3.4 | 3.4 Guided Practice (a) $b^*$ and step-0 loss, (b) implementation; LAB C | Mastery deliverable 2; Incident 03.1 step 3 | LAB C step-0 prediction versus observation |
| Sigmoid loss at scale and framework defaults | 3.5 | 3.5 Guided Practice (a) reduction bug, (b) init audit; LAB C | Mastery deliverables 6, 7; Incident 03.1 steps 3–5 | LAB C init/reduction audit across three codebases and case-variant cosines |
| Score filtering and dedup | 3.6 | 3.6 Guided Practice (a) threshold rule, (b) sweep; LAB D | Mastery deliverable 5 | LAB D kept-by-language table and labelled rejected sample |
| Balancing and online curation | 3.7 | 3.7 Guided Practice (a) cap arithmetic, (b) balancing run; LAB E | Mastery deliverable 5 | LAB E per-entry histograms and head/tail Recall@1 |
| Pinned source trace | 3.2, 3.3, 3.5, 3.7; §05 Production Source Trace | LABs A, B, C, E source reading | Mastery deliverable 6 | Trace of `ClipLoss`, `SigLipLoss`, `clamp_logit_scale`, `_train_step_eager`, `SiglipModel._init_weights`, MetaCLIP balancing at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can compute both contrastive losses and their step-0 values, derive why the temperature needs a clamp, size and trace a distributed contrastive loss including accumulation, audit scale, bias and reduction across codebases at pinned commits, and build a curation pipeline whose filter, dedup and balancing effects are measured by language and concept at a fixed training budget.

### Module Wrap-Up (Final Mental Model Reconstruction)

Contrastive pretraining is a ranking objective over a batch built from a curated pool. Four things set the outcome: the objective as actually reduced in code, the scale and bias that set its sharpness and prior, the negatives that the batch really supplies, and the pairs that curation let into the pool. Check each one with a number before trusting a falling loss.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per seen pair and per point of held-out retrieval, with the extra forward passes of gradient caching and online curation counted.
- [Lesson 22.2](../../advanced-ai-engineering/22-ai-economics/README.md): build-versus-reuse for from-scratch pretraining, LiT and checkpoint fine-tuning.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit loss and $\log N$, `logit_scale.exp()`, bias, fraction of steps at the clamp, global and local batch, accumulation scheme, loss reduction dtype, library commits, curation manifest version and tokenizer class; alert on step-0 loss deviating from prediction and on scale pinned at a bound.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
