# Vision-Language Module 04 — Zero-Shot Transfer and Multimodal Retrieval

## 00 Why This Module Exists

A trained contrastive dual encoder gives you two functions: one maps an image to a unit vector, the other maps text to a unit vector. Everything this module teaches is built from cosine similarities between those vectors.
- A zero-shot classifier is a set of text vectors used as classifier weights. Image search is a ranked list of cosines. Document page search is many cosines per page, combined by a max and a sum.
- The failures are just as concrete. A softmax over five candidate labels gets read as "the image contains a dog", a prompt template moves accuracy by more than the model upgrade did, a Recall@1 is computed with a different tie rule from the paper's, a pooled vector cannot tell "a horse riding a person" from "a person riding a horse", and a page index grows 30 times larger than the single-vector one it replaced.
- None of these are training problems. They come from how the trained encoder is used, scored and measured, so they can be found and fixed without retraining.

```mermaid
flowchart LR
    IMG["image / page image"] --> IE["image tower + projection"] --> IV["unit vector (or one per patch)"]
    TXT["class prompts / queries"] --> TE["text tower + projection"] --> TV["unit vector (or one per token)"]
    IV --> S["cosine scores"]
    TV --> S
    S --> ZS["zero-shot: argmax over class prompts"]
    S --> RET["retrieval: rank corpus, Recall@K / nDCG"]
    S --> LI["late interaction: MaxSim per page"]
```
- Legend: tower: the image or text encoder; MaxSim: sum over query tokens of the best-matching page vector (Lesson 4.6).

*Notation note.*
- $u_x$ is the L2-normalized image embedding; $w_c$ the normalized class (text) embedding; $s = u \cdot v$ a cosine.
- $\lambda$ is the logit scale (inverse temperature). $K$ is the cutoff in Recall@K; $N$ is corpus size.
- Ranks are **0-based** in formulas and code (rank 0 = top), as in open_clip; "median rank" is reported 1-based.
- For late interaction, $N_q$ is the number of query vectors, $N_d$ the number of page vectors, $D$ the vector dimension.

Scope boundaries:
- How the encoder was trained (InfoNCE, CLIP symmetric loss, temperature, batch size, SigLIP) belongs to [Vision-Language Module 03](../03-contrastive-image-text-pretraining/README.md). This module takes a trained checkpoint as given.
- Image preprocessing, patchify and ViT token counts belong to [Vision-Language Module 01](../01-vision-transformer-encoders/README.md); using encoder features inside a generative VLM belongs to Vision-Language Module 05.
- OCR pipelines, document understanding benchmarks (DocVQA, ChartQA, OCRBench) and pixel budgets for legibility belong to [Vision-Language Module 09](../09-document-understanding-ocr/README.md). Here document pages appear only as retrieval targets.
- BM25, ANN indexes, hybrid fusion and text ColBERT engineering belong to core [Module 09](../../advanced-ai-engineering/09-retrieval-engineering/README.md). Serving encoders and visual-token prefill belong to [Vision-Language Module 12](../12-vlm-serving/README.md).

**Research cutoff:** 2026-12-22.
- CLIP (arXiv 2103.00020), Winoground, ARO, SugarCrepe, CountBench, ColBERT, ColPali, LIMIT and Nemotron ColEmbed V2 were read from their PDFs; 2601.20844, 2602.24264 and ViDoRe V3 were read for the claims cited (CLM-019); the other papers were read at abstract level. The registry records which.
- Source files were read at pinned commits of openai/CLIP, mlfoundations/open_clip, illuin-tech/colpali and stanford-futuredata/ColBERT on 2026-12-22. The open_clip pin moves to `8a01892…` from the older `0b347c22…` used by the previous satellite README.
- Open verification item: typical matched and random-pair cosine values (`TODO_VERIFY`, CLM-012; LAB B measures them). Venues come from an arXiv comment, a PDF header or the proceedings page; ViDoRe V3's venue is not confirmed and is not given.

**Module Orientation**

- **Engineering problem:** use a pretrained image-text encoder as a zero-shot classifier, an image search engine and a document page retriever, with scores, metrics and limits that you can state and defend.
- **What you will do:**
  - build a zero-shot classifier from prompts and read its probabilities correctly;
  - compare three prompt-ensemble rules and test descriptor methods against a random-word control;
  - compute Recall@K, median rank and the effect of tie rules and multi-caption protocols, and audit them in open_clip source;
  - probe word order, binding, counting and negation with chance-calibrated tests and a text-only control;
  - score page images with late interaction (MaxSim), trace it in colpali-engine at a pinned commit, and find where the code differs from the paper;
  - size and compress a multi-vector page index.
- **Environment:** Python 3.10+, PyTorch, `open_clip` and `colpali-engine` at the pinned commits, a small labelled image set (a few hundred images), an image-caption set (about 1000 pairs), and a few hundred PDF pages. CPU is enough for LABs A–C with small checkpoints; LAB D needs one GPU with about 16 GB for a ColPali-family model. The arithmetic check runs on CPU with the standard library.
- **Evidence rule:** separate source observations (**O**), derivations (**D**) and measurement-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to their model, data and hardware.
- **If You Only Have One Week**: Lessons 4.1, 4.3 and 4.6. They cover what a zero-shot probability means, how retrieval metrics are actually computed, and how late interaction scores a page. Ensembles, probes and storage build on those three.

## 01 Baseline Assumptions

- [Vision-Language Module 03](../03-contrastive-image-text-pretraining/README.md): a contrastive dual encoder produces unit vectors whose cosine ranks matched pairs above unmatched ones.
- Core [Module 09](../../advanced-ai-engineering/09-retrieval-engineering/README.md), Lessons 9.2, 9.5 and 9.6: dense dual encoders, ColBERT late interaction for text, Recall@k and nDCG@k with its gain and discount conventions.
- Core [Module 07](../../advanced-ai-engineering/07-model-behavior-uncertainty/README.md), Lesson 7.2: confidence is not calibration.
- Core [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md), Lesson 15.4: paired comparisons and bootstrap or Wilson intervals.
- Mathematical prerequisites: dot products of unit vectors, softmax, argmax and max, counting (binomial coefficients), bytes and binary prefixes.

## 02 Target Mastery

```yaml
depth_contract:
  conceptual: REQUIRED
  mechanistic: REQUIRED
  mathematical: REQUIRED
  quantitative: REQUIRED
  implementation: REQUIRED
  source_code: REQUIRED
  instrumentation: SELECTIVE
  experimental: REQUIRED
  statistical: REQUIRED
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
  labs: 13h
  assessment: 3h
  source_trace: 1.5h
  total: 28h
```

Lesson instruction totals 420m (seven lessons at 60m); guided practice totals 210m (seven at 30m). LABs A–D total 13h (3h + 3h + 3h + 4h). The 1.5h source-trace budget covers openai/CLIP, open_clip, colpali-engine and ColBERT together.

The learner must be able to build and read a zero-shot classifier, choose and implement an ensemble rule, compute retrieval metrics under a stated protocol and reproduce them from source, design probes that separate real dual-encoder limits from benchmark artefacts, and operate a late-interaction page index whose scores, storage and compression are measured rather than assumed.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    CK["trained dual encoder + its preprocessing"] --> ZS["zero-shot classifier: prompts as weights"]
    ZS --> ENS["prompt ensembles, descriptors, learned prompts"]
    CK --> RET["image-text retrieval: ranks, Recall@K"]
    RET --> GAP["modality gap: cosines not comparable"]
    CK --> LIM["single-vector limits"]
    LIM --> COMP["word order and binding probes"]
    LIM --> CNT["counting, negation, top-k sets"]
    CK --> LI["late interaction: one vector per token or patch"]
    LI --> CP["ColPali page retrieval"]
    CP --> STO["storage ledger: pooling, pruning, dimension"]
```
- Legend: top-k sets: which groups of documents can appear together in a top-k list (Lesson 4.5).

Keep four contracts separate:

1. **Embedding contract:** checkpoint, preprocessing (resize, crop, mean/std), tokenizer and context length, projection, normalization, and for multi-vector models the query prefix and augmentation tokens.
2. **Score contract:** cosine (single vector) or MaxSim (multi-vector); the logit scale and candidate set only when probabilities are reported; direction (text→image or image→text).
3. **Metric contract:** rank base, tie rule, positives per query, direction, cutoff, and whether the number is accuracy, Recall@K, median rank or nDCG@K.
4. **Capability contract:** which query types (order, binding, counts, negation, combinations) the encoder has been shown to handle on your probes.

The learner should be able to name which contract a given symptom breaks before changing the model.

## 04 Lessons

### Lesson 4.1 — Zero-Shot Classification: Prompts as Classifier Weights

**Engineering Question:** How does a dual encoder classify images it was never trained to label, and what does its softmax output mean?

**Concepts & Definitions:**
- **Zero-shot classification:** embed one text per class (the class name, or a prompt containing it), then predict the class whose text embedding has the highest cosine with the image embedding. The text encoder synthesizes the weights of a linear classifier; CLIP reports 76.2% zero-shot ImageNet top-1 against 11.5% for Visual N-Grams (author-reported) (**O**, CLM-001).
- **Classifier weights $w_c$:** the normalized text embeddings of the class prompts, stacked into a matrix $W$ of shape (classes, $D$). Computing them once and caching them is what makes zero-shot serving cheap.
- **Logit scale $\lambda$:** the trained inverse temperature. The openai/CLIP README computes `(100.0 * image_features @ text_features.T).softmax(dim=-1)` (**O**, CLM-003).
- **Candidate-set softmax:** the softmax normalizes over the listed classes only. An open_clip maintainer puts it as: you can only ask how likely an image matches a text *relative to other targets* (**O**, CLM-006).
- **Embedding contract:** CLIP's tokenizer has `context_length=77` and raises `RuntimeError` on over-long input unless `truncate=True`; preprocessing is bicubic `Resize`, `CenterCrop` and CLIP mean/std normalization (**O**, CLM-003).

**Mechanism Explanation:**
- The encoder was trained to rank a matching caption above others in a batch (Vision-Language Module 03). Zero-shot classification reuses that ranking: the "captions" are now your class prompts, and the correct class is the caption that ranks first.
- The argmax depends only on cosine order, so it does not change with $\lambda$. The probabilities change with $\lambda$ and with the candidate list: add a near-duplicate class and every probability moves.
- That is why a softmax output is not a presence probability. "0.95 dog" means "dog ranks well above cat and fox for this image", not "a dog is in the image". For non-exclusive tags (several labels per image) open_clip#318 discusses the same problem and the instability of thresholding raw similarity (**O**, CLM-006).
- Scope of use: CLIP's own paper lists weak performance on fine-grained classes (cars, flowers, aircraft) and on counting, and near-random results on novel tasks such as classifying the distance to the nearest car; the model card puts deployed use out of scope without in-domain testing on a fixed class taxonomy (**O**, CLM-001).

**Quantitative Model / Derivation:**

$$
p(c \mid x) = \frac{\exp(\lambda\, u_x \cdot w_c)}{\sum_{c' \in \mathcal{C}} \exp(\lambda\, u_x \cdot w_{c'})}, \qquad \hat{c} = \arg\max_{c \in \mathcal{C}} u_x \cdot w_c
$$

where:
- $u_x$ is the normalized image embedding of image $x$;
- $w_c$ is the normalized text embedding for class $c$;
- $\mathcal{C}$ is the candidate set of classes you listed;
- $\lambda$ is the logit scale (100 in the openai/CLIP README example).

Step by step:
1. Embed every class prompt once; normalize; stack into $W$.
2. Embed the image with the checkpoint's own preprocessing; normalize.
3. Compute $W u_x$, the cosines.
4. For a decision, take the argmax. For a reported probability, multiply by $\lambda$ and softmax over $\mathcal{C}$, and report $\mathcal{C}$ with it.

**Break cases:**
- Thresholding $p(c|x) > 0.5$ to decide "tag present": the threshold's meaning changes with the number and similarity of candidates.
- Writing your own resize/normalize instead of loading the checkpoint's transform: accuracy changes with no model change (Lesson 4.2, CLM-006).
- Captions longer than 77 tokens with `truncate=True`: silent truncation of the part that carried the class name.

**Worked Example (synthetic cosines):** an image scores 0.28, 0.31 and 0.22 against "cat", "dog" and "fox".
- At $\lambda = 100$: logits 28, 31, 22; $p = (0.0474, 0.9525, 0.0001)$ (**D**, CLM-005).
- At $\lambda = 10$: $p = (0.3450, 0.4657, 0.1893)$. Same argmax, very different "confidence".
- Remove "fox": $p(\text{dog}) = 1/(1 + e^{-3}) = 0.9526$. Add a fourth class "puppy" with cosine 0.31: $p(\text{dog}) = 0.4878$. The image did not change; the candidate set did (**D**, CLM-005).

**Knowledge Check:** Why is the zero-shot argmax independent of $\lambda$ while the probability is not? A product manager asks for "the probability that an upload contains a weapon" from a 40-class zero-shot tagger; what do you answer?

**Guided Practice:** (a) For cosines (0.25, 0.27) between "a cat" and "a dog", compute $p(\text{dog})$ at $\lambda = 100$ and the cosine gap at which $p(\text{dog}) = 0.99$. (b) With a pretrained checkpoint, classify 100 images into 10 classes, then add 10 distractor classes that are near-synonyms and record how top-1 and mean max-probability change.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $p = 1/(1 + e^{-2}) = 0.8808$; $p = 0.99$ needs $\lambda \Delta = \ln 99 = 4.595$, i.e. a cosine gap of 0.0460.
  - (b) A table of top-1 and mean max-probability with and without distractors, the class lists, the checkpoint and its preprocessing recorded.
- *Common Failure*: Reporting the softmax probability as calibrated confidence without the candidate list.
- *Diagnostic Hint*: Print the top-3 cosines, not only the probabilities; a 0.03 cosine gap is often all there is.
- *Concept to Revisit*: Candidate-set softmax; logit scale.

**Learning Outcome:** Build a zero-shot classifier from prompts, state what its probability means, and choose argmax, per-class thresholds or a different model for a given labelling task.

*(Effort: 60m instruction, 30m practice)*

### Lesson 4.2 — Prompt Templates, Ensembles, and Descriptors

**Engineering Question:** How much does the wording of class prompts matter, how should several prompts per class be combined, and how do you know a "better prompt" method is doing what it claims?

**Concepts & Definitions:**
- **Prompt template:** a string such as "A photo of a {label}." CLIP reports this default improves ImageNet accuracy by 1.3% over the bare label, and recommends task-specific templates such as "A photo of a {label}, a type of pet." or "a satellite photo of a {label}." (**O**, CLM-002).
- **Prompt ensemble:** several templates per class. CLIP ensembles 80 templates for ImageNet, gaining a further 3.5% over the single default prompt; together, prompt engineering and ensembling improve ImageNet accuracy by almost 5% (author-reported) (**O**, CLM-002).
- **Embedding-space ensemble:** average the template embeddings into one class vector. CLIP chooses this "over the embedding space instead of probability space" so that the averaged vectors are cached and the ensemble costs the same as one classifier (**O**, CLM-002).
- **Descriptor classification:** score a class by averaging the image's score over LLM-generated descriptions of the class (Menon and Vondrick, Section 2.1 Eq. 1) (**O**, CLM-007).
- **Random-descriptor control:** WaffleCLIP replaces those descriptors with random words and characters and reports comparable gains (author-reported), so any descriptor method should be compared against random descriptors (**O**, CLM-007).
- **Prompt learning:** CoOp models the prompt's context words with learnable vectors while the pre-trained parameters stay fixed (**O**, CLM-007). It needs labelled examples, so it is few-shot adaptation, not zero-shot.

**Mechanism Explanation:**
- A class vector is an estimate of "where captions about this class sit" in text-embedding space. One template is one noisy sample; averaging several reduces the noise from wording.
- The openai/CLIP notebook does it in three steps: normalize each template embedding, take the mean, normalize the mean again (`class_embeddings /= class_embeddings.norm(...)`, `.mean(dim=0)`, `class_embedding /= class_embedding.norm()`) (**O**, CLM-003). open_clip's `build_zero_shot_classifier` does mean over templates then normalization, and ships `OPENAI_IMAGENET_TEMPLATES` (80) and `SIMPLE_IMAGENET_TEMPLATES` (7) (**O**, CLM-004).
- The final normalization matters because templates that disagree average to a shorter vector. Without it, a class whose templates agree gets a larger score just for agreeing.
- Probability-space ensembling (softmax per template, then average) is a different estimator. It is more expensive, since it needs one forward score per template at serving time, and it can pick a different class.
- Why the random control: averaging over any extra words changes the class vector, and some of the "descriptor gain" may come from averaging alone. WaffleCLIP's result is the reason to measure it rather than assume semantic content did the work (**O**, CLM-007).
- Template sensitivity is large on unusual domains: openai/CLIP#412 reports MNIST at 10–20% with bare labels and a commenter reports about 40% for ViT-B/32 with "a photo of the number {}"; #164 reports CIFAR10/MNIST numbers that do not reproduce the paper (user reports, not maintainer-confirmed) (**O**, CLM-006).

**Quantitative Model / Derivation:**

$$
w_c^{\text{emb}} = \frac{\bar{t}_c}{\lVert \bar{t}_c \rVert},\quad \bar{t}_c = \frac{1}{M}\sum_{m=1}^{M} \frac{t_{c,m}}{\lVert t_{c,m} \rVert}, \qquad p^{\text{prob}}(c \mid x) = \frac{1}{M}\sum_{m=1}^{M} \operatorname{softmax}_{c}\big(\lambda\, u_x \cdot \hat{t}_{c,m}\big)
$$

where:
- $t_{c,m}$ is the text embedding of template $m$ filled with class $c$, and $\hat{t}_{c,m}$ its normalized version;
- $M$ is the number of templates, shared across classes;
- $\lVert \bar{t}_c \rVert \le 1$, with equality only when all templates of class $c$ point the same way.

Step by step:
1. Embed and normalize every (class, template) string.
2. Embedding space: average per class, re-normalize, score once per image.
3. Without re-normalization the class score is $\lVert \bar{t}_c \rVert \cos(\cdot)$: template agreement leaks into the score.
4. Probability space: softmax over classes separately for each template, average the $M$ distributions.

**Break cases:**
- Mean without re-normalization: classes with consistent templates win more often.
- Template lists edited between evaluation and production: the "same model" has a different classifier.
- Descriptor or LLM-prompt gains reported without the random-descriptor control.
- Using CoOp weights trained on one label set as a "zero-shot" result on another.

**Worked Example (synthetic 2-D unit vectors):** image at 0°; class A templates at −10° and +10°; class B templates at +5° and +10°; template $m$ is the same wording for both classes.

| rule | score A | score B | picks |
|---|---|---|---|
| normalize, mean, re-normalize | 1.0000 | 0.9914 | A |
| mean without re-normalization | 0.9848 | 0.9905 | B |
| probability space, $\lambda = 100$ | p(A) = (0.2426 + 0.5)/2 = 0.3713 | 0.6287 | B |

- A's two templates disagree but straddle the image, so A's re-normalized mean points exactly at it. Before re-normalization its mean has norm 0.9848, B's 0.9990.
- Per template, B wins template 1 (cos 0.9962 vs 0.9848) and ties template 2, so probability averaging favours B (**D**, CLM-008).
- The three rules are different estimators. The toy shows they can disagree; it does not show which is more accurate on real data, which LAB A measures.

Hypothesis for LAB A: the 7-template embedding-space ensemble beats the single default template, and random descriptors recover most of the descriptor gain (**H**, CLM-029).

**Knowledge Check:** Why does CLIP's choice of embedding-space ensembling make serving cost independent of the number of templates? What would you need to see before attributing a descriptor method's gain to the descriptors' meaning?

**Guided Practice:** (a) In the worked example, move B's second template from +10° to 0°; recompute all three rules. (b) In open_clip at the pinned commit, find where template embeddings are averaged and normalized and state whether each template embedding is normalized before the mean in that path.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) B's templates at +5° and 0°: re-normalized mean at 2.5°, score 0.9990; A still 1.0000 and wins; without re-normalization B scores $\cos 2.5° \cdot \cos 2.5° = 0.9981$ and wins against A's 0.9848; probability space: template 1 B wins, template 2 B wins (1.0 vs 0.9848), so B.
  - (b) `build_zero_shot_classifier` L22, the `reshape(...).mean(dim=1)` and the norm division at L68–69, plus the `encode_text` call and its normalize argument at the pin.
- *Common Failure*: Comparing ensembles on different template lists or different preprocessing.
- *Diagnostic Hint*: Log $\lVert \bar{t}_c \rVert$ per class; a wide spread means template agreement is affecting un-normalized scores.
- *Concept to Revisit*: Embedding-space ensemble; random-descriptor control.

**Learning Outcome:** Implement and justify an ensemble rule, and evaluate prompt and descriptor methods against the right controls.

*(Effort: 60m instruction, 30m practice)*

### Lesson 4.3 — Image-Text Retrieval Metrics: Ranks, Ties, Protocols

**Engineering Question:** When two papers report "Recall@1 on COCO", what exactly did each compute, and how do you make your own number comparable?

**Concepts & Definitions:**
- **Rank:** the number of candidates ranked above the positive (0-based). open_clip's `_paired_retrieval_ranks` counts candidates with a higher score plus tied candidates with a lower index (**O**, CLM-009).
- **Recall@K (one positive per query):** the share of queries whose positive has rank $< K$. open_clip reports `np.mean(ranks < k)` for $k \in \{1, 5, 10\}$, plus mean rank (mean + 1) and median rank (`floor(median) + 1`), in both directions (**O**, CLM-009).
- **One-positive assumption:** `_paired_retrieval_ranks` raises `ValueError` unless image and text features have the same shape: item $i$ matches item $i$ only (**O**, CLM-009). Protocols with five captions per image need other code.
- **Multi-positive protocol:** with several captions per image, image→text rank is usually the best (minimum) rank over the image's positives. This is the common COCO/Flickr convention assumed here, not read from a pinned codebase (**D**, CLM-010).
- **Modality gap:** image and text embeddings of a contrastive model sit apart in the shared space, a gap the authors tie to initialization and to temperature-dependent contrastive optimization (**O**, CLM-011). Absolute cross-modal cosine values are therefore not comparable with within-modality cosines. Liang et al. measure the gap as the Euclidean distance between the mean image and mean text embedding, 0.82 for CLIP on 5,000 MSCOCO validation pairs (Section 4.2; a centre distance, not a cosine) (**O**, CLM-011). They do not report typical matched and random-pair cosines, and no other source read does (`TODO_VERIFY`, CLM-012); LAB B measures them per checkpoint.
- **nDCG@K:** graded, position-discounted metric used for document retrieval (ColPali reports nDCG@5). Its definition and conventions are taught in core Lesson 9.6.

**Mechanism Explanation:**
- Retrieval with a dual encoder is dense retrieval: encode the corpus once, encode the query, rank by cosine. Exact versus ANN search is a core Module 09 topic; here the index is exact, so every difference is a metric or contract difference.
- Ties are not rare: duplicate images, near-duplicate captions and low-precision scores create them. A tie rule decides who gets rank 0. open_clip favours the lower index, so with duplicates, the later query loses.
- Directions differ: image→text and text→image Recall@1 are different numbers on the same data, and the paper you compare against may report only one.
- A protocol with five captions per image is usually easier for image→text at small $K$ (five chances to rank first; at larger $K$ the five-times-longer candidate list can reverse this) and gives five text queries per image for text→image. Comparing it with a one-caption number is invalid.
- Cosine thresholds ("return results with similarity > 0.3") do not transfer between checkpoints, because the gap and score distribution are checkpoint-specific (**O**, CLM-011). Measure them per checkpoint (LAB B).

**Quantitative Model / Derivation:**

$$
r_q = \big|\{\, j \ne q^{+} : s_{qj} > s_{q q^{+}} \,\}\big| + \big|\{\, j < q^{+} : s_{qj} = s_{q q^{+}} \,\}\big|, \qquad \text{R@}K = \frac{1}{|Q|}\sum_{q \in Q} \mathbb{1}[r_q < K], \qquad r_q^{\text{multi}} = \min_{p \in P_q} r_{q,p}
$$

where:
- $q^{+}$ is the index of the positive for query $q$, and $s_{qj}$ the score of candidate $j$;
- the second term is open_clip's tie rule (lower-index candidates win ties);
- $P_q$ is the set of positives under a multi-positive protocol, $r_{q,p}$ the rank of positive $p$ ignoring other positives;
- random-ranking baseline: $\mathbb{E}[\text{R@}K] = K/N$ for $N$ candidates.

Step by step:
1. Score every query against every candidate (exact search).
2. For each query, count candidates strictly above the positive, add ties with lower index.
3. Recall@K is the share of ranks below $K$; median rank is the median of ranks, floored, plus 1.
4. State direction, positives per query, tie rule and $N$ next to the number.

**Break cases:**
- Five-captions-per-image data passed through a one-positive metric by truncating to the first caption: a different, harder benchmark, reported under the old name.
- Mixed precision scores producing ties that the tie rule resolves against later items.
- A cosine threshold copied from another checkpoint: recall collapses or floods with junk.

**Worked Example (synthetic ranks):**
- Five queries with 0-based ranks [0, 3, 12, 1, 0]: R@1 = 0.4, R@5 = 0.8, R@10 = 0.8; sorted [0, 0, 1, 3, 12], median 1, reported median rank 2; mean rank 4.2 (**D**, CLM-010).
- Multi-positive: an image whose five captions rank [7, 2, 9, 4, 11] has rank 2: a hit at R@5, a miss at R@1.
- Ties: two identical captions at indices 3 and 4 both score highest for their own image. Caption 3 is ranked above caption 4 for image 4, so image 4's R@1 is 0 although its scores are identical (**D**, CLM-010).
- Random baseline: with $N = 1000$ candidates, R@10 by chance is 0.01.

Hypothesis for LAB B: a contract break (crop, missing normalization, checkpoint mismatch) costs more Recall@K than any reasonable template choice, and a checkpoint mismatch drives Recall@K toward $K/N$ (**H**, CLM-030).

**Knowledge Check:** Why can image→text Recall@1 under a five-caption protocol exceed text→image Recall@1 on the same model? What tie rule makes your metric deterministic, and which results does it disadvantage?

**Guided Practice:** (a) For ranks [2, 0, 0, 7, 1, 15, 4, 0], compute R@1, R@5, R@10, median rank and mean rank. (b) Run open_clip's `get_clip_metrics` on 1000 image-caption pairs, then duplicate 50 images and recompute; report which metrics moved and why.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) R@1 = 3/8 = 0.375, R@5 = 6/8 = 0.75, R@10 = 7/8 = 0.875; sorted [0,0,0,1,2,4,7,15], median 1.5, floor 1, reported 2; mean rank 29/8 + 1 = 4.625.
  - (b) Both directions before and after, with the count of tied top scores, explained by the tie rule.
- *Common Failure*: Reporting one direction and one protocol without saying so.
- *Diagnostic Hint*: Count exact ties in the top-1 score per query before computing anything.
- *Concept to Revisit*: Rank definition; multi-positive protocol; modality gap.

**Learning Outcome:** Compute and audit retrieval metrics under an explicit protocol, and reject comparisons whose protocols differ.

*(Effort: 60m instruction, 30m practice)*

### Lesson 4.4 — Compositionality: Word Order, Binding, and Hackable Benchmarks

**Engineering Question:** Can a single pooled image vector and a single pooled text vector tell "a mug on a laptop" from "a laptop on a mug", and how do you measure that without fooling yourself?

**Concepts & Definitions:**
- **Compositional probe:** a test set of captions (or images) that share words but differ in order, attribute binding or relation, so that only structure separates right from wrong.
- **Winoground scores:** for images $I_0, I_1$ and captions $C_0, C_1$, the *text score* is 1 when each image prefers its own caption, the *image score* is 1 when each caption prefers its own image, and the *group score* requires both. Table 3: chance 25.00/25.00/16.67, humans 89.50/88.50/85.50, CLIP ViT-B/32 30.75/10.50/8.00 (author-reported) (**O**, CLM-013).
- **Order probe and NegCLIP:** ARO's order tests offer five candidate captions (chance 20%); NegCLIP fine-tunes CLIP with word-order and composition hard negatives and reports COCO Order 46%→86%, Flickr30k Order 59%→91%, VG-Relation 63%→81%, VG-Attribution 62%→71% (author-reported) (**O**, CLM-013).
- **Benchmark hackability:** SugarCrepe shows text-only models, which never see the image, beat VLMs on earlier benchmarks such as ARO and CREPE, because the wrong captions are often ungrammatical or implausible (**O**, CLM-014).
- **Text-only baseline:** a language-model plausibility score of each caption alone. If it beats chance on a probe, the probe measures language priors, not vision.
- **Bag-of-words behaviour:** the dual encoder's score behaves as if word order and binding were ignored. Its cause is debated (below).

**Mechanism Explanation:**
- A batch of web captions rarely contains two captions with the same words in a different order, so the contrastive objective is rarely forced to encode order. Matching the set of objects is usually enough to win the batch.
- Probes therefore show failures, but the probe itself can fail. When the wrong caption is "the grass is eating the horse", a text-only model rejects it without looking at the image. SugarCrepe builds fluent wrong captions to remove that shortcut; on it OpenAI ViT-B-32 CLIP scores Replace object/attribute/relation 90.92/80.08/69.20, Swap object/attribute 61.38/63.96 and Add object/attribute 77.21/68.79, against human 97–100 and a text-only Vera baseline around 49–50 (author-reported) (**O**, CLM-014). NegCLIP's gains are smaller there than on ARO (**O**, CLM-014).
- So the old claim "compositional probes stay near chance" is too strong: replacing an object is easy (≈91%); swapping two words that both appear in the image is hard (≈61% against 50% chance).
- What causes it is open in 2025–2026 work (**O**, CLM-015):
  - Koishigarina et al. report that binding is linearly recoverable *within* each modality's embedding, and that a linear map on text embeddings improves cross-modal binding: present but misaligned.
  - Pham et al. (C2LIP) name long training captions and final global pooling as root causes and train with short concept-centric caption parts plus attention pooling, without hard negatives.
  - Lo proves conditional obstructions for single-inner-product dual encoders, including a bound on how much the contrastive objective rewards binding (theory preprint, unreviewed).
  - Uselis, Dittadi and Oh argue that, for linear readouts trained by gradient descent to generalize to unseen concept combinations, embeddings must be a sum of per-concept components with orthogonal cross-concept difference directions, and that linear probes over $k$ concepts need $D \ge k$. They measure only partial factorization in CLIP, SigLIP and DINO (projected $R^2$ about 0.4–0.6 against a random baseline of 0.12–0.42), and the degree correlates with compositional accuracy (author-reported) (**O**, CLM-019).

| account | where the binding information is | cheapest test on your system |
|---|---|---|
| misaligned but present (Koishigarina et al.) | inside each modality's embedding | linear probe for binding on frozen text and image embeddings; a linear map on text embeddings |
| captions and pooling (C2LIP) | lost at global pooling during training | compare probe scores of a model with attention pooling, if one is available |
| objective-level limit (Lo) | not rewarded by the contrastive objective | none directly; check whether swap-type gains survive on fresh probes |
| partial linear factorization (Uselis et al.) | present, but only partly as additive orthogonal per-concept parts | fit per-concept components to embeddings of a concept grid and report $R^2$ against a random-embedding baseline |

- Engineering consequence: before retraining, test a linear head on frozen embeddings (cheap); treat the C2LIP and theory results as hypotheses to measure on your probes.

**Quantitative Model / Derivation:**

$$
f = \mathbb{1}\big[s(C_0,I_0) > s(C_1,I_0)\big]\,\mathbb{1}\big[s(C_1,I_1) > s(C_0,I_1)\big], \quad g = \mathbb{1}\big[s(C_0,I_0) > s(C_0,I_1)\big]\,\mathbb{1}\big[s(C_1,I_1) > s(C_1,I_0)\big], \quad h = f\,g
$$

$$
P_{\text{chance}}(f) = P_{\text{chance}}(g) = \tfrac{1}{2}\cdot\tfrac{1}{2} = \tfrac{1}{4}, \qquad P_{\text{chance}}(h) = \frac{2!\,2!}{4!} = \frac{1}{6}
$$

where:
- $f$, $g$, $h$ are the text, image and group scores of one example (Winoground Section 3.2, Eq. 1–3) (**O**, CLM-013);
- $s(C, I)$ is the model's score for a caption-image pair;
- chance assumes the four scores are exchangeable and untied.

Step by step:
1. Text score: two comparisons over disjoint pairs, each true with probability 1/2 by chance.
2. Image score: same structure on columns.
3. Group: both matched scores must beat both mismatched scores, i.e. the matched pairs must be the top two of four; there are $2!\,2!$ such orderings of 24 (**D**, CLM-018).

**Break cases:**
- A probe set built by a template that produces implausible negatives: high scores that a text-only model also gets.
- Reporting text score only: CLIP's image score (10.50) is far below chance even when its text score is above it.
- Fine-tuning on hard negatives from the same generator as the probe: benchmark-specific gains.

**Worked Example (one Winoground-style item, synthetic scores):** $s(C_0,I_0) = 0.31$, $s(C_1,I_0) = 0.27$, $s(C_0,I_1) = 0.33$, $s(C_1,I_1) = 0.34$.
- Text score: 0.31 > 0.27 and 0.34 > 0.33, so $f = 1$.
- Image score: $s(C_0,I_0) = 0.31 < s(C_0,I_1) = 0.33$, so $g = 0$, and $h = 0$.
- Reading: image $I_1$ scores high against every caption. An image that is "caption-like" for both captions breaks the image score while leaving the text score intact, which is how CLIP can be above chance on text and below chance on image.
- Scale of the evidence: Winoground has 400 examples (**O**, CLM-013), so CLIP's group score 8.00 is 32 examples; per-tag slices of a few dozen examples have wide intervals.

**Knowledge Check:** Why is chance for the group score 1/6 rather than 1/16? Why must a compositional probe report a text-only baseline next to the model score?

**Guided Practice:** (a) For $s(C_0,I_0) = 0.30$, $s(C_1,I_0) = 0.32$, $s(C_0,I_1) = 0.25$, $s(C_1,I_1) = 0.29$, compute $f$, $g$, $h$. (b) Write 30 swap pairs (two objects or two attributes exchanged) for images you have; score them with the dual encoder and with a text-only LM; report both with intervals.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $f$: 0.30 > 0.32 is false, so $f = 0$; $g$: 0.30 > 0.25 and 0.29 > 0.32 is false, so $g = 0$; $h = 0$.
  - (b) A table with model accuracy, text-only accuracy and a Wilson interval for each, the 30 pairs listed.
- *Common Failure*: Concluding "the model understands order" from a probe the text-only model also passes.
- *Diagnostic Hint*: Shuffle images across items; if the score barely changes, the probe is not measuring vision.
- *Concept to Revisit*: Benchmark hackability; Winoground scores.

**Learning Outcome:** Build and score compositional probes with chance levels and text-only controls, and state which account of bag-of-words behaviour your evidence supports.

*(Effort: 60m instruction, 30m practice)*

### Lesson 4.5 — Counting, Negation, and Combinatorial Limits of a Single Vector

**Engineering Question:** Which query types should never be sent to a single-vector image or document index, and how would you know?

**Concepts & Definitions:**
- **Counting failure:** CountBench has 540 image-text pairs, 60 for each number from "two" to "ten". Paiss et al. report CLIP-B/32 counting accuracy 31.67%, rising to 75.93% with a counting loss, mean deviation 1.53 → 0.49, and ImageNet zero-shot 62.93 → 64.06 (author-reported) (**O**, CLM-016). CLIP's own paper lists counting as a weakness (**O**, CLM-001).
- **Negation failure:** NegBench evaluates negation over 18 task variations and 79k examples and finds VLMs often at chance; fine-tuning CLIP on synthetic negated captions gives +10% recall on negated queries and +28% on negated multiple-choice questions (author-reported) (**O**, CLM-016).
- **Top-k representability:** whether some query vector can place exactly a given set of $k$ documents at the top. LIMIT argues the embedding dimension bounds how many such sets a single-vector retriever can realize (**O**, CLM-017).
- **LIMIT dataset:** 50k documents, 1000 queries, $k = 2$; queries are simple ("who likes X") but the required top-2 sets are combinatorially diverse (**O**, CLM-017).

**Mechanism Explanation:**
- Counting and negation fail for the same reason as order: web captions seldom contrast "three dogs" with "four dogs", or "a street without cars" with "a street with cars", inside one batch. The text embedding of "no cars" stays close to "cars".
- Both are fixable with targeted training data (counting loss, negated captions), at a measured cost to other abilities (CountBench reports ImageNet improving slightly; check your own) (**O**, CLM-016).
- LIMIT is a different, structural argument. A single vector per document and per query defines top-k by inner product. As the number of distinct required top-k sets grows, a fixed dimension eventually cannot realize them all, whatever the training.
- Results on full LIMIT (R@2/10/100): Qwen3 4096-d 0.8/1.8/4.8, GTE-ModernColBERT 23.1/34.6/54.8, BM25 85.7/90.4/93.6. On the 46-document version (R@2/10/20): E5-Mistral 4096-d 29.5/68.1/85.2, GTE-ModernColBERT 83.5/97.6/99.1, BM25 97.8/100/100 (author-reported) (**O**, CLM-017).
- Reading: lexical BM25 does best, late interaction (many vectors per document) is far better than single-vector but not solved. LIMIT is a text benchmark; transfer to image retrieval is an inference.
- Counterpoint: Wang et al. (2601.20844) prove that realizing every top-$\le k$ set *exactly* (zero margin) needs only $\Theta(k)$ dimensions, independent of corpus size: between $k-1$ and $2k$ for inner-product and Euclidean scores, at most $2k+1$ for cosine. With a positive margin on normalized vectors, corpus size returns. On LIMIT, untrained random token-sum single vectors at 4096-d reach R@2 0.706 (full) and 0.9545 (small). The paper states it does not refute LIMIT's positive-margin lower bound and does not claim learned retrieval is easy (author-reported) (**O**, CLM-019).
- Teach the tension as *representability is not learnability*: a dimension that can represent every top-k set exactly does not mean training finds those embeddings, or finds them with a usable margin.

**Quantitative Model / Derivation:**

$$
\text{Top}_k(q) = \operatorname*{arg\,top\text{-}k}_{d \in \mathcal{D}} \; \langle e(q), e(d) \rangle, \qquad \#\{\text{possible top-}k\text{ sets}\} = \binom{N}{k}
$$

where:
- $e(\cdot)$ is the single-vector embedding of a query or document in $\mathbb{R}^{D}$;
- $\mathcal{D}$ is the corpus of $N$ documents;
- the question LIMIT asks is how many of the $\binom{N}{k}$ sets are realizable for a given $D$.

Step by step:
1. Count the sets your queries need: one per distinct relevant group.
2. Compare with what the index can realize; LIMIT's small version uses $N = 46$ so that $\binom{46}{2} = 1035$ covers the 1000 queries (**D**, CLM-018).
3. At $N = 50{,}000$, $\binom{N}{2} = 1{,}249{,}975{,}000$ possible top-2 sets (**D**, CLM-018).
4. If the needed combinations are many and arbitrary, plan for lexical, multi-vector or reranking stages.

**Break cases:**
- "Photos with exactly three people" or "pages that mention X but not Y" sent to a single-vector index: results look plausible and are wrong.
- Concluding "dimension is the bottleneck" without a lexical or multi-vector baseline on the same queries.
- Reading 2601.20844 as refuting LIMIT: it bounds exact, zero-margin representability of free embeddings, while LIMIT's bound is about a positive margin.

**Worked Example (scoping a query log):** a product-image search logs 10,000 queries. Classify them by type with the probes of LAB C.
- Assume (synthetic) 6% contain a number word and 3% contain a negation ("without", "no").
- Per CLM-016 and CLM-001, both types are known weak spots of CLIP-style encoders; route them to a filter on structured attributes or to a VLM reranker, and measure on your probes before and after.
- For combinations ("red mug and blue laptop together"), compute how many distinct object pairs the catalogue has: with 50,000 products, 1,249,975,000 pairs, far more than any query log covers; LIMIT's argument says some of those top-2 sets will not be reachable with one vector (**D**, CLM-018).

**Knowledge Check:** Why does a fine-tuning fix for negation not answer LIMIT's argument? What baseline must you run before blaming embedding dimension?

**Guided Practice:** (a) Compute $\binom{20}{2}$ and $\binom{20}{3}$ and say which is closer to a 1000-query budget. (b) Build a LIMIT-style synthetic test: 40 documents, all 780 pairs as relevant sets; fit free query and document vectors by gradient descent at $D \in \{2, 4, 8, 16\}$ and record the share of pairs realized exactly.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) 190 and 1140; the triples are closer to 1000.
  - (b) A plot of realized share against $D$, with the optimizer, seeds and stopping rule recorded; stated as free-embedding representability, not as a trained model's ability. Prediction from 2601.20844: an exact inner-product solution exists for every top-2 set at $D = 4$ ($\le 2k$), so a realized share below 1 at $D \ge 4$ is an optimization or margin result, not a dimension limit (bound: **O**, CLM-019).
- *Common Failure*: Reading a low realized share at small $D$ as proof for real models of 1024 dimensions.
- *Diagnostic Hint*: Run BM25 or exact attribute filters on the same queries; if they solve it, the limit is in the embedding, not the data.
- *Concept to Revisit*: Top-k representability; counting and negation failures.

**Learning Outcome:** Identify query types that a single-vector index cannot be trusted with and route them to measured alternatives.

*(Effort: 60m instruction, 30m practice)*

### Lesson 4.6 — Late Interaction for Document Pages: ColBERT to ColPali

**Engineering Question:** How does ColPali retrieve PDF pages from their images without OCR, and what do its scores mean?

**Concepts & Definitions:**
- **Late interaction:** encode query and document separately into one vector per token (or patch), then score with MaxSim: for each query vector, the best-matching document vector, summed over query vectors. ColBERT introduced it for passages, with `[Q]`/`[D]` markers and `[mask]` padding of queries as query augmentation, and reports over 170× speedup and 14,000× fewer FLOPs than BERT re-rankers (author-reported) (**O**, CLM-020).
- **ColPali:** a page image goes through PaliGemma-3B; each output token is projected to $D = 128$ and scored with $LI(q,d) = \sum_i \max_j \langle E_q(i) \mid E_d(j) \rangle$ (Eq. 1). A page yields 1024 image-patch vectors plus 6 text-token vectors. Training: 118,695 query-page pairs, LoRA $\alpha = 32$, $r = 32$, batch 32, lr 5e-5, 1 epoch, loss = softplus of hardest in-batch negative minus positive (Eq. 2) (**O**, CLM-021).
- **Query augmentation (version-pinned fact):** the paper appends **5 `<unused0>` tokens** to the query (**O**, CLM-021). colpali-engine at commit `97487f8` appends `query_augmentation_token * 10`, and `query_augmentation_token` returns the tokenizer's **pad token** (**O**, CLM-023). Same idea, different count and token; query vectors and raw score ranges differ between the paper and the code.
- **Training loss at the pin:** `ColbertPairwiseCELoss`, which the ColPali train configs instantiate with no arguments, defaults to `temperature=1.0` and `normalize_scores=True`. It divides each MaxSim score by the query's count of non-zero vectors, then computes `softplus((neg_scores - pos_scores) / self.temperature)`. The paper's Eq. 2 uses raw sums with no temperature, so the real paper-versus-code difference is the length normalization. The 0.02 default in the same file belongs to the other losses (`ColbertLoss`, the negative-CE variants, `ColbertSigmoidLoss`) (**O**, CLM-023).
- **MaxSim asymmetry:** $s(q,d) \ne s(d,q)$ in general; a colpali contributor states this is by design (colpali#239) (**O**, CLM-024).

**Mechanism Explanation:**
- A single pooled page vector must summarize a whole page; late interaction keeps every patch, so a query token such as "revenue" can match the one patch where that word or chart sits. The page encoder runs offline; at query time only the query is encoded (**O**, CLM-020).
- Why it matters for documents: ColPali reports ViDoRe average nDCG@5 81.3 against 67.0 for an OCR + captioning + BGE-M3 pipeline, 58.8 for single-vector BiPali and 51.4 for SigLIP; offline indexing 0.39 s per page versus 7.22 s for the parsing pipeline on an L4; query encoding about 30 ms; late-interaction scoring about 1 ms per 1000 pages (author-reported) (**O**, CLM-022).
- Code path at the pin: projections L2-normalized and multiplied by the attention mask (padding outputs become zero vectors); `_torch_maxsim` is `einsum("bnd,csd->bcns").amax(dim=3).sum(dim=2)`; `score_multi_vector` pads documents with `padding_value=0` in batches of 128 (**O**, CLM-023). ColBERT's `colbert_score_reduce` does the same max-then-sum (**O**, CLM-020).
- The pinned code path for one query against stored pages:

```mermaid
sequenceDiagram
    participant U as "user query"
    participant P as "processor (process_queries)"
    participant M as "ColPali model"
    participant S as "score_multi_vector"
    U->>P: "text"
    P->>M: "tokens + pad token x 10"
    M->>S: "N_q x 128 unit vectors (masked)"
    S->>S: "pad pages with 0, batches of 128"
    S->>S: "einsum, amax over page vectors, sum over query vectors"
    S-->>U: "one raw score per page"
```

- What the score is not: it is a sum over query vectors, so it grows with query length. A repository collaborator in colpali#64 explains this and that padding must be removed when normalizing by length (**O**, CLM-024). Training divides by query length but `score_multi_vector` returns raw sums (**O**, CLM-023). A raw-score threshold is not a relevance probability.
- Direction: page→text retrieval with a model trained for text→page is a different function. In colpali#239 a user saw image→text Top-1 0.0022 against text→image 0.4708 on their data (which also had duplicate images with different texts) (**O**, CLM-024).
- Variable-length pages: ColQwen2 pages have about 768 vectors varying per image; zeros in stored embeddings are batch padding (colpali#79) (**O**, CLM-024).
- Ablations: halving patches to 512 costs 24.8 nDCG@5; ColQwen2 adds 5.3; removing query augmentation makes no significant difference in English (author-reported) (**O**, CLM-022).

**Quantitative Model / Derivation:**

$$
LI(q,d) = \sum_{i=1}^{N_q} \max_{1 \le j \le N_d} \langle E_q(i), E_d(j) \rangle, \qquad -N_q \le LI(q,d) \le N_q, \qquad \text{cost}(q,d) = N_q \, N_d \, D
$$

where:
- $E_q(i)$ and $E_d(j)$ are unit vectors for query token $i$ and page vector $j$;
- $N_q$ includes augmentation tokens (5 in the paper, 10 in the pinned code) and $N_d$ includes any stored padding;
- cost counts multiply-adds of brute-force scoring for one query-page pair.

Step by step:
1. Similarity matrix of $N_q \times N_d$ dot products.
2. Max over page vectors for each query vector (`amax(dim=3)`).
3. Sum over query vectors (`sum(dim=2)`).
4. Properties: adding a page vector can only raise or keep each max, so the score never drops; a zero padding vector wins a max only when all real similarities are negative; swapping roles changes which side is maxed over (**D**, CLM-025).

**Break cases:**
- One raw-score threshold for all queries: long queries pass, short relevant ones fail.
- Upgrading colpali-engine between index build and query time without re-checking query processing (5 vs 10 augmentation tokens across versions changes the score range).
- Using the page index for "find text similar to this page" (reverse direction).
- Storing padded zero vectors from batched encoding.

**Worked Example (toy 2-D MaxSim):** $q = [(1,0), (0,1)]$, $d = [(1,0), (0.6,0.8), (0,-1)]$.
- Query token 1: max(1, 0.6, 0) = 1; token 2: max(0, 0.8, −1) = 0.8; score 1.8 (**D**, CLM-025).
- Asymmetry: $d' = [(1,0), (1,0)]$ as query against $q$ scores 1 + 1 = 2; $q$ against $d'$ scores 1 + 0 = 1.
- Length: an 8-token query has at most 8 + 5 = 13 vectors in the paper's setup and 8 + 10 = 18 in the pinned code (ignoring prompt-prefix tokens), so raw-score bounds are 13 and 18; scores from the two versions are not comparable (**D**, CLM-025).
- Cost: one 18-vector query against one 1030-vector page at $D = 128$ is $18 \times 1030 \times 128 = 2{,}373{,}120$ multiply-adds (**D**, CLM-025).

**Knowledge Check:** Why can adding blank-background patches to a page never lower its MaxSim score, and why does that not make blank pages rank high? Why must you record the colpali-engine version along with the index?

**Guided Practice:** (a) Score $q = [(0.6, 0.8), (1, 0)]$ against $d = [(0,1), (0.8, 0.6)]$ in both directions. (b) At the pinned commit, open `processing_utils.py` and `processing_colpali.py`, and write down the augmentation token, its count, the visual prompt prefix and the padding value, with line numbers.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $q \to d$: token 1 max(0.8, 0.96) = 0.96, token 2 max(0, 0.8) = 0.8, score 1.76; $d \to q$: (0,1) max(0.8, 0) = 0.8, (0.8,0.6) max(0.96, 0.8) = 0.96, score 1.76 (equal here by symmetry of the example; check with a third page vector added).
  - (b) Pad token × 10 at `process_queries` L56, `"<image><bos>Describe the image."`, `padding_value=0` at `score_multi_vector` L134, contrasted with the paper's 5 `<unused0>`.
- *Common Failure*: Quoting the paper's query augmentation as what the library does.
- *Diagnostic Hint*: Print the processed query token ids and count the trailing augmentation tokens.
- *Concept to Revisit*: MaxSim; query augmentation; asymmetry.

**Learning Outcome:** Explain and trace ColPali scoring at a pinned commit, and state what its scores can and cannot be used for.

*(Effort: 60m instruction, 30m practice)*

### Lesson 4.7 — Multi-Vector Storage: Pooling, Pruning, Dimension, and Budgets

**Engineering Question:** How big is a page index with one vector per patch, and which knob (vector count, dimension, precision) buys the most storage per point of retrieval quality?

**Concepts & Definitions:**
- **Storage ledger:** bytes per page = vectors × dimension × bytes per value; index metadata comes on top.
- **Token pooling:** merge similar page vectors. ColPali reports hierarchical mean pooling with factor 3 removes 66.7% of vectors while keeping 97.8% of performance, with the text-dense Shift set the outlier (author-reported) (**O**, CLM-022). colpali-engine's `HierarchicalTokenPooler` builds the $N_d \times N_d$ matrix $1 - \cos$ and passes it to SciPy's `linkage(..., method="ward", metric="euclidean")`, which treats a 2-D array as observation vectors. The clustering is therefore Ward on Euclidean distances between *rows* of that matrix, not on $1 - \cos$ as a distance. It keeps `max(token_length // pool_factor, 1)` clusters, and L2-normalizes cluster means (**O**, CLM-023).
- **Token pruning:** drop page vectors. Ma et al. report random pruning beats more elaborate pruning but is still unsatisfactory and argue pruning needs query information; their merging method keeps 98.2% of performance at 11.8% of memory. Liu et al. (Structural Anchor Pruning) dispute that, keeping 93–96% of NDCG@5 on ViDoRe v1 while pruning 90% of visual tokens, training-free and query-agnostic; Yan et al. propose prune-then-merge (author-reported) (**O**, CLM-028).
- **Dimension:** Nemotron ColEmbed V2 Table 7 (1M pages, fp16, 773 vectors per page, 8B model): 4096-d 5897.5 GB at NDCG@10 62.29, 512-d 737.2 GB at 59.81, 128-d 184.3 GB at 59.40 (a 4-seed ablation average; do not mix with the 63.42 headline of the merged model) (author-reported) (**O**, CLM-027).
- **Test-time vector budget:** MetaEmbed appends a fixed number of learnable Meta Tokens and trains them Matryoshka-style so the number of query and candidate vectors can be chosen at test time, from (1,1) to (16,64) (**O**, CLM-027).
- **Fixed-dimensional encoding:** MUVERA maps a set of vectors to one vector whose inner product approximates multi-vector similarity, so standard single-vector MIPS can fetch candidates for MaxSim reranking (**O**, CLM-027).

**Mechanism Explanation:**
- Single-vector page search stores one vector per page; ColPali stores about a thousand. ColPali reports 257.5 KB per page in float16 against 8.60 KB for BGE-M3 (**O**, CLM-022): the quality comes with a 30× storage bill.
- Three independent knobs act on the ledger: vectors per page (pooling, pruning, meta tokens), dimension (128 in ColPali; Nemotron shows 4096→128 costs about 2.9 NDCG@10 points for 32× less space), and precision (fp16 → int8 or 1-bit codes).
- Pooling works because many patches are redundant (white background). It hurts where every patch carries text, which is why the text-dense set is the outlier (**O**, CLM-022).
- The pruning debate is live: whether a page's important patches can be found without the query (F10 says largely no; SAP says yes from middle layers). Treat each as a method to benchmark on your own slices (**O**, CLM-028).
- ViDoRe V3 (2601.08620) has 10 datasets (2 private), 26,000 pages and 3,099 human-verified queries in 6 languages, and scores retrieval with NDCG@10. Table 1 macro-averages: ColEmbed-3B-v2 59.8, Jina-v4 57.6 (visual late interaction) and 50.4 (textual), ColPali 43.1, BM25S 20.3 (author-reported) (**O**, CLM-019).
- Read with care. ColPali's 43.1 there and 81.3 on ViDoRe v1 use different tasks and metrics (NDCG@10 against nDCG@5), so they are not a like-for-like drop. The authors include Illuin (ColPali) and NVIDIA (ColEmbed) staff, so the benchmark's builders also evaluate their own models.

**Quantitative Model / Derivation:**

$$
B_{\text{page}} = N_d \cdot D \cdot b, \qquad B_{\text{index}} = P \cdot B_{\text{page}}, \qquad N_d^{\text{pooled}} = \max\Big(\Big\lfloor \frac{N_d}{f} \Big\rfloor, 1\Big)
$$

where:
- $N_d$ is vectors per page, $D$ the dimension, $b$ bytes per value (2 for fp16, 1/8 for 1-bit);
- $P$ is the number of pages; $f$ the pool factor (the `max(token_length // pool_factor, 1)` rule of the pinned pooler);
- metadata, IDs and ANN structures are excluded.

Step by step:
1. ColPali page: $1030 \times 128 \times 2 = 263{,}680$ B $= 257.5$ KiB; the paper's "257.5 KB" is binary kilobytes (**D**, CLM-026).
2. 1M pages: $263{,}680 \times 10^6 / 2^{30} = 245.6$ GiB.
3. 1-bit codes: $1030 \times 128 / 8 = 16{,}480$ B per page (arithmetic only; no quality claim).
4. Pool factor 3 on all 1030 vectors: 343 vectors, −66.7% (the paper pools image vectors; this is an illustration).
5. Nemotron check: $773 \times 4096 \times 2 \times 10^6 / 2^{30} = 5897.5$ and at 128-d 184.3, so the table's "GB" values are GiB arithmetic; 128/4096 = 3.125% (**D**, CLM-026).

**Break cases:**
- Planning capacity in decimal GB from a table computed in GiB: about 7% short.
- Pooling evaluated on an average only: text-dense slices regress unseen.
- Mixing a merged model's headline score with an ablation table's dimension trade-off.
- Stored zero-padding vectors from batched ColQwen-style encoding (Lesson 4.6).

**Worked Example (a 2M-page archive on a 200 GiB budget):**
- Uncompressed ColPali: $2 \times 245.6 = 491.1$ GiB, over budget.
- Pool factor 3 on image vectors (1024 → 341, plus 6 text vectors = 347): $347 \times 128 \times 2 = 88{,}832$ B per page, $2\text{M} \times 88{,}832 / 2^{30} = 165.5$ GiB: fits, with quality to be measured per slice (**D**, CLM-026 method).
- Alternative: keep 1030 vectors and store int8 (1 byte): 245.6 GiB, over budget. The pooling decision is forced by the budget; the slice check decides whether it is acceptable.

Hypothesis for LAB D: pool factor 3 keeps most nDCG@5 on visually sparse pages but loses more on text-dense pages, and removing stored padding cuts bytes without changing scores, except where every real similarity of a query token is negative (**H**, CLM-032).

**Knowledge Check:** Which of vector count, dimension and precision does pooling change, and which does Nemotron's Table 7 vary? Why does a 1-bit storage figure say nothing about retrieval quality?

**Guided Practice:** (a) Compute bytes per page and 1M-page GiB for 768 vectors at 128-d fp16 (a ColQwen2-like page). (b) Pool a 200-page index at factors 1, 2, 3, 5 with `HierarchicalTokenPooler` and record bytes per page and nDCG@5 on two pre-labelled slices.

**Feedback Contract:**
- *Expected Evidence*:
  - (a) $768 \times 128 \times 2 = 196{,}608$ B = 192 KiB; 1M pages = 183.1 GiB.
  - (b) A table of factor, bytes per page and per-slice nDCG@5 with paired intervals, slices fixed before measuring.
- *Common Failure*: Reporting compression ratios without the quality denominator, or quality without the ledger.
- *Diagnostic Hint*: Plot quality against bytes per page per slice; the knee differs by slice.
- *Concept to Revisit*: Storage ledger; token pooling.

**Learning Outcome:** Size a multi-vector page index, choose among pooling, pruning, dimension and precision with a stated budget, and verify the choice per slice.

*(Effort: 60m instruction, 30m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) — Radford et al. (2021). Reading pointers: Section 3.1.2 (zero-shot transfer), Section 3.1.4 and Figure 4 (prompt engineering and ensembling), Section 6 (limitations) (**O**, CLM-001, CLM-002). ICML 2021 (PMLR 139).
- [Mind the Gap](https://arxiv.org/abs/2203.02053) — Liang et al., NeurIPS 2022. Abstract; Section 4.2 and Figure 3 for the 0.82 centre distance (**O**, CLM-011).
- [Winoground](https://arxiv.org/abs/2204.03162) — Thrush et al., CVPR 2022. Section 3.2, Table 3 (**O**, CLM-013).
- [When and why vision-language models behave like bags-of-words (ARO)](https://arxiv.org/abs/2210.01936) — Yuksekgonul et al., ICLR 2023. Sections 3–4 (**O**, CLM-013).
- [SugarCrepe](https://arxiv.org/abs/2306.14610) — Hsieh et al., NeurIPS 2023 Datasets and Benchmarks. Tables 5–6 (**O**, CLM-014).
- [ColBERT](https://arxiv.org/abs/2004.12832) — Khattab and Zaharia, SIGIR 2020. Section 3 (**O**, CLM-020).
- [ColPali](https://arxiv.org/abs/2407.01449) — Faysse et al., ICLR 2025. Sections 4.1–4.2, 5.2, 6; Tables 2, 4, 5, 7; Figure 3 (**O**, CLM-021, CLM-022).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-002, CLM-004, CLM-009, CLM-014, CLM-022 and CLM-023; not a survey of industry adoption): a pretrained open checkpoint loaded with its own preprocessing; zero-shot classifiers built as cached embedding-space ensembles with re-normalization and pinned template lists, argmax for single-label and per-class thresholds measured on in-domain data for multi-label; retrieval metrics computed with a stated rank base, tie rule, positives protocol and direction; compositional and negation probes with text-only controls kept as a regression suite; ColPali-family late interaction for visually rich page search, with the library version, query processing and storage ledger recorded, and pooling chosen by slice-level measurement.

**WORKLOAD-DEPENDENT:**
- template lists and task-specific prompts; embedding-space versus probability-space ensembles (Lesson 4.2);
- [CoOp](https://arxiv.org/abs/2109.01134) (IJCV 2022) when labelled examples exist; [descriptor classification](https://arxiv.org/abs/2210.07183) (ICLR 2023) always against the [WaffleCLIP](https://arxiv.org/abs/2306.07282) (ICCV 2023) random control (**O**, CLM-007);
- [Teaching CLIP to Count to Ten](https://arxiv.org/abs/2302.12066) (ICCV 2023) and [NegBench](https://arxiv.org/abs/2501.09425) (CVPR 2025) when counts or negation matter (**O**, CLM-016);
- pool factor, dimension and precision for page indexes (Lesson 4.7).

**FRONTIER / NEWER WORK** (author-reported; none replaces a measured baseline):
- [CLIP Behaves like a Bag-of-Words Model Cross-modally but not Uni-modally](https://arxiv.org/abs/2502.03566) — Koishigarina, Uselis and Oh, ICLR 2026: binding present unimodally, recoverable with a linear map (**O**, CLM-015).
- [No Hard Negatives Required (C2LIP)](https://arxiv.org/abs/2603.25722) — Pham et al., CVPR 2026: long captions and global pooling as causes (**O**, CLM-015).
- [The Limits of Binding in Dual Encoders](https://arxiv.org/abs/2608.15971) — Lo (2026 preprint, theory) (**O**, CLM-015).
- [On the Theoretical Limitations of Embedding-Based Retrieval (LIMIT)](https://arxiv.org/abs/2508.21038) — Weller et al., ICLR 2026 (**O**, CLM-017). Counterpoint [R^{2k} is Theoretically Large Enough for Embedding-based Top-k Retrieval](https://arxiv.org/abs/2601.20844) — Wang et al., ICML 2026 per arXiv comment: exact top-k representability in $\Theta(k)$ dimensions, with no refutation of LIMIT's margin bound (**O**, CLM-019).
- [Compositional Generalization Requires Linear, Orthogonal Representations in Vision Embedding Models](https://arxiv.org/abs/2602.24264) — Uselis, Dittadi and Oh, ICML 2026 per arXiv comment: partial linear factorization in CLIP, SigLIP and DINO (**O**, CLM-019).
- [Nemotron ColEmbed V2](https://arxiv.org/abs/2602.03992) — de Souza P. Moreira et al., LIR workshop @ ECIR 2026: dimension versus storage, Table 7 (**O**, CLM-027).
- [MetaEmbed](https://arxiv.org/abs/2509.18095) — Xiao et al., ICLR 2026 Oral: test-time vector budgets; leaderboard numbers not extracted (**O**, CLM-027).
- [MUVERA](https://arxiv.org/abs/2405.19504) — Dhulipala et al., NeurIPS 2024: fixed-dimensional encodings (**O**, CLM-027).
- [Towards Storage-Efficient Visual Document Retrieval](https://arxiv.org/abs/2506.04997) (ACL 2025 Findings), [Structural Anchor Pruning](https://arxiv.org/abs/2601.20107) (EMNLP 2026 Main) and [Prune-then-Merge](https://arxiv.org/abs/2602.19549) (ACL 2026 Findings): the pruning-versus-merging debate (**O**, CLM-028).
- [ViDoRe V3](https://arxiv.org/abs/2601.08620) — Loison et al. (2026; venue not confirmed): a newer, multilingual document retrieval benchmark built partly by the authors of the models it ranks (**O**, CLM-019).

**LEGACY / INSUFFICIENT:**
- softmax zero-shot probabilities read as presence or calibrated confidence;
- bare class names or a single unpinned template in production;
- Recall@K without direction, protocol and tie rule; cosine thresholds copied across checkpoints;
- compositional claims from hackable benchmarks without a text-only baseline;
- the paper's query augmentation (5 `<unused0>`) assumed to be what the current library does;
- page indexes sized without a ledger, or compressed on an average score only.

**PRODUCTION SOURCE TRACE**

| Repository @ commit | File | Symbol | What to observe |
|---|---|---|---|
| openai/CLIP @ `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` | `notebooks/Prompt_Engineering_for_ImageNet.ipynb` | `zeroshot_classifier` | normalize → mean → re-normalize; 80 templates (**O**, CLM-003) |
| openai/CLIP @ same | `clip/clip.py`; `README.md`; `model-card.md` | `tokenize`, `_transform`; README usage; L46, L106 | context 77, `RuntimeError`; bicubic resize + center crop; scale-100 softmax; out-of-scope uses (**O**, CLM-003, CLM-001) |
| mlfoundations/open_clip @ `8a018929df0d805ae19f564912a52f47a020623f` | `src/open_clip/zero_shot_classifier.py`; `zero_shot_metadata.py` | `build_zero_shot_classifier` (L22, L68–69); template lists | mean over templates then normalize; 80 and 7 templates (**O**, CLM-004) |
| mlfoundations/open_clip @ same | `src/open_clip_train/metrics.py` | `_paired_retrieval_ranks` (L95, tie rule L158), `_add_rank_metrics` (L172) | one-positive shape check; 0-based ranks; R@1/5/10; median rank (**O**, CLM-009) |
| illuin-tech/colpali @ `97487f8871ff4d5d2284411fe61bdcd2cfe99894` | `colpali_engine/utils/maxsim.py`; `utils/processing_utils.py`; `models/paligemma/colpali/` | `_torch_maxsim` (L29–31); `score_multi_vector` (L134); `process_queries` (L56); `query_augmentation_token` | einsum max-sum; pad 0, batch 128; pad token × 10 (**O**, CLM-023) |
| illuin-tech/colpali @ same | `compression/token_pooling/hierarchical_token_pooling.py`; `loss/late_interaction_losses.py` | `HierarchicalTokenPooler` (L118–121, L122, L138); `ColbertModule._inbatch_scores` (L107–109); `ColbertPairwiseCELoss` (L274, defaults L287–288) | Ward on rows of the 1 − cos matrix, `token_length // pool_factor`; scores divided by query length, softplus with temperature 1.0 (**O**, CLM-023) |
| stanford-futuredata/ColBERT @ `cc4f3dc91c0b45d2d08c251d9d95178285c65f1c` | `colbert/modeling/colbert.py` | `colbert_score_reduce` (L132), `colbert_score` (L158) | max over document tokens, sum over query tokens (**O**, CLM-020) |

Scope statement: all traces are static readings at the listed commits on 2026-12-22. Line numbers and defaults (augmentation count, loss temperature and score normalization, padding) are version-pinned; assert them in your own environment before depending on them.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Zero-Shot Classifiers, Ensembles, and the Random-Descriptor Control

- **Objective:** build zero-shot classifiers for a 10-class image set with bare labels, one template, the 7 simple templates (embedding space and probability space), LLM descriptors and random descriptors, and compare them with paired intervals.
- **Pre-Registered Hypothesis:** the 7-template embedding-space ensemble beats the default template, which beats bare labels; random descriptors land within the interval of LLM descriptors (**H**, CLM-029).
- **Independent Variables:** prompt source, ensemble rule (with and without re-normalization), logit scale, candidate set size.
- **Dependent Variables:** top-1 and top-5 with paired bootstrap intervals, mean max-probability, class-vector norms.
- **Break & Falsify:** use a hand-written preprocessing transform; drop re-normalization; add 10 near-synonym distractor classes; threshold softmax at 0.5 for multi-label tags.
- **Alignment:** Lessons 4.1 and 4.2.
- **Effort Estimate:** 3h.

### LAB B — Retrieval Metrics Under Contract Changes

- **Objective:** compute both-direction R@1/5/10 and median rank on 1000 image-caption pairs with open_clip's metric code, then break one contract field at a time.
- **Pre-Registered Hypothesis:** a crop, normalization or checkpoint mismatch costs more R@K than the spread across templates, and a checkpoint mismatch approaches $K/N$ (**H**, CLM-030).
- **Independent Variables:** preprocessing, corpus versus query checkpoint, normalization side, duplicates (ties), positives protocol.
- **Dependent Variables:** R@K both directions, median rank, tie counts, distributions of matched and random-pair cosines per checkpoint (this resolves CLM-012 for your checkpoints).
- **Break & Falsify:** index with checkpoint A and query with B; remove normalization from the corpus only; duplicate 50 images; truncate five-caption data to one caption.
- **Alignment:** Lesson 4.3 and Incident 04.1.
- **Effort Estimate:** 3h.

### LAB C — Compositional, Counting, and Negation Probes with a Text-Only Control

- **Objective:** build a probe suite (swap, replace, add, count, negation) on your own images, score it with the dual encoder and a text-only LM, and run the LIMIT-style free-embedding experiment of Lesson 4.5.
- **Pre-Registered Hypothesis:** swap probes near chance, replace probes well above; the text-only baseline beats chance on at least one probe type (**H**, CLM-031).
- **Independent Variables:** probe type, checkpoint, linear head on frozen text embeddings (yes/no), embedding dimension in the synthetic test.
- **Dependent Variables:** per-type accuracy with Wilson intervals, Winoground-style text/image/group scores against 1/4, 1/4, 1/6, realized share of top-2 sets.
- **Break & Falsify:** generate negatives from an implausible template; shuffle images across items; evaluate a hard-negative fine-tune on probes from the same generator.
- **Alignment:** Lessons 4.4 and 4.5.
- **Effort Estimate:** 3h.

### LAB D — ColPali Page Retrieval and the Storage Ledger

- **Objective:** index a few hundred PDF pages with a ColPali-family model at the pinned colpali-engine commit, reproduce MaxSim by hand for one query-page pair, and measure storage and nDCG@5 under pooling and padding removal.
- **Pre-Registered Hypothesis:** pool factor 3 keeps most nDCG@5 on sparse pages and loses more on text-dense pages; removing stored padding cuts bytes without changing scores, except where every real similarity of a query token is negative (**H**, CLM-032).
- **Independent Variables:** pool factor, padding storage, query augmentation count (as processed), direction, raw versus length-normalized threshold.
- **Dependent Variables:** bytes per page, nDCG@5 per slice with paired intervals, score ranges by query length, query and scoring latency (hardware-specific).
- **Break & Falsify:** query a page index in the reverse direction; use one raw-score threshold for queries of 3 and 20 tokens; build the index and the query processor at different library versions.
- **Alignment:** Lessons 4.6 and 4.7.
- **Effort Estimate:** 4h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

def softmax(logits):
    m = max(logits)
    e = [math.exp(z - m) for z in logits]
    return [v / sum(e) for v in e]

def r4(v):
    return [round(x, 4) for x in v]

# Lesson 4.1: zero-shot probabilities depend on scale and candidate set
cos = [0.28, 0.31, 0.22]
assert r4(softmax([100 * c for c in cos])) == [0.0474, 0.9525, 0.0001]
assert r4(softmax([10 * c for c in cos])) == [0.345, 0.4657, 0.1893]
assert round(softmax([28, 31])[1], 4) == 0.9526
assert round(softmax([28, 31, 22, 31])[1], 4) == 0.4878
assert round(softmax([25, 27])[1], 4) == 0.8808
assert round(math.log(99) / 100, 4) == 0.046

# Lesson 4.2: three ensemble rules on 2-D unit vectors
def u(deg):
    r = math.radians(deg)
    return (math.cos(r), math.sin(r))
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]
def mean(vs):
    return (sum(v[0] for v in vs) / len(vs), sum(v[1] for v in vs) / len(vs))
def ensembles(x, A, B, lam=100):
    mA, mB = mean(A), mean(B)
    nA, nB = math.hypot(*mA), math.hypot(*mB)
    renorm = (dot(x, mA) / nA, dot(x, mB) / nB)
    raw = (dot(x, mA), dot(x, mB))
    per_t = [softmax([lam * dot(x, a), lam * dot(x, b)])[0] for a, b in zip(A, B)]
    return renorm, raw, per_t, sum(per_t) / len(per_t), (nA, nB)
x = u(0)
renorm, raw, per_t, pA, norms = ensembles(x, [u(-10), u(10)], [u(5), u(10)])
assert r4(renorm) == [1.0, 0.9914] and renorm[0] > renorm[1]
assert r4(raw) == [0.9848, 0.9905] and raw[0] < raw[1]
assert r4(per_t) == [0.2426, 0.5] and round(pA, 4) == 0.3713
assert r4(norms) == [0.9848, 0.999]
renorm2, raw2, per_t2, pA2, _ = ensembles(x, [u(-10), u(10)], [u(5), u(0)])
assert round(renorm2[1], 4) == 0.999 and renorm2[0] > renorm2[1]
assert round(raw2[1], 4) == 0.9981 and raw2[1] > raw2[0] and pA2 < 0.5
assert round(1.3 + 3.5, 1) == 4.8   # "almost 5%"

# Lesson 4.3: ranks, Recall@K, median rank (open_clip conventions)
def metrics(ranks):
    n = len(ranks)
    s = sorted(ranks)
    med = (s[(n - 1) // 2] + s[n // 2]) / 2
    return [sum(r < k for r in ranks) / n for k in (1, 5, 10)], math.floor(med) + 1, sum(ranks) / n + 1
assert metrics([0, 3, 12, 1, 0]) == ([0.4, 0.8, 0.8], 2, 4.2)
rk, med, mr = metrics([2, 0, 0, 7, 1, 15, 4, 0])
assert rk == [0.375, 0.75, 0.875] and med == 2 and mr == 4.625
assert min([7, 2, 9, 4, 11]) == 2
def rank(scores, pos):
    return sum(1 for j, s in enumerate(scores) if j != pos and (s > scores[pos] or (s == scores[pos] and j < pos)))
assert rank([0.1, 0.2, 0.3, 0.9, 0.9], 4) == 1 and rank([0.1, 0.2, 0.3, 0.9, 0.9], 3) == 0
assert 10 / 1000 == 0.01

# Lesson 4.4: Winoground scores and chance levels
import itertools
def wino(s00, s10, s01, s11):   # s(Ci, Ij) written s_ij: s10 = s(C1, I0), s01 = s(C0, I1)
    f = s00 > s10 and s11 > s01
    g = s00 > s01 and s11 > s10
    return int(f), int(g), int(f and g)
assert wino(0.31, 0.27, 0.33, 0.34) == (1, 0, 0)
assert wino(0.30, 0.32, 0.25, 0.29) == (0, 0, 0)
perms = list(itertools.permutations(range(4)))
chance = [sum(wino(*p)[i] for p in perms) / len(perms) for i in range(3)]
assert chance[0] == 0.25 and chance[1] == 0.25 and math.isclose(chance[2], 1 / 6)
assert round(100 / 6, 2) == 16.67 and round(0.08 * 400) == 32
assert 9 * 60 == 540

# Lesson 4.5: combinatorics of top-k sets
assert math.comb(46, 2) == 1035 and math.comb(46, 2) > 1000
assert math.comb(50000, 2) == 1_249_975_000
assert math.comb(20, 2) == 190 and math.comb(20, 3) == 1140
assert math.comb(40, 2) == 780

# Lesson 4.6: MaxSim, asymmetry, bounds, cost
def maxsim(q, d):
    return sum(max(dot(a, b) for b in d) for a in q)
q = [(1, 0), (0, 1)]
d = [(1, 0), (0.6, 0.8), (0, -1)]
assert [max(dot(a, b) for b in d) for a in q] == [1, 0.8] and math.isclose(maxsim(q, d), 1.8)
dp = [(1, 0), (1, 0)]
assert maxsim(dp, q) == 2 and maxsim(q, dp) == 1
assert maxsim(q, d + [(0.0, 0.0)]) >= maxsim(q, d)
assert maxsim([(0, 1)], [(0, -1), (0.0, 0.0)]) == 0 and maxsim([(0, 1)], [(0, -1)]) == -1
q2, d2 = [(0.6, 0.8), (1, 0)], [(0, 1), (0.8, 0.6)]
assert math.isclose(maxsim(q2, d2), 1.76) and math.isclose(maxsim(d2, q2), 1.76)
assert 8 + 5 == 13 and 8 + 10 == 18
assert 18 * 1030 * 128 == 2_373_120

# Lesson 4.7: storage ledger
GiB = 2 ** 30
page = 1030 * 128 * 2
assert page == 263_680 and page / 1024 == 257.5
assert round(page * 1e6 / GiB, 1) == 245.6 and round(2 * page * 1e6 / GiB, 1) == 491.1
assert 1030 * 128 // 8 == 16_480
assert 1030 // 3 == 343 and round(1 - 343 / 1030, 3) == 0.667
assert max(1024 // 3, 1) + 6 == 347 and 347 * 128 * 2 == 88_832
assert round(2e6 * 88_832 / GiB, 1) == 165.5 and 165.5 < 200
assert round(2e6 * 1030 * 128 / GiB, 1) == 245.6
assert round(773 * 4096 * 2 * 1e6 / GiB, 1) == 5897.5
assert round(773 * 512 * 2 * 1e6 / GiB, 1) == 737.2
assert round(773 * 128 * 2 * 1e6 / GiB, 1) == 184.3 and 128 / 4096 == 0.03125
assert round(62.29 - 59.40, 2) == 2.89
assert 768 * 128 * 2 == 196_608 and 196_608 / 1024 == 192 and round(196_608 * 1e6 / GiB, 1) == 183.1
assert round(10 ** 9 / GiB, 3) == 0.931   # decimal GB vs GiB, about 7% apart
```

## 07 Break / Incident Scenarios

### Incident 04.1 — Page Search Regresses After a "Better" Model and a Library Upgrade

**Incident Symptoms:**
An enterprise search team replaces an OCR + single-vector page index with a ColPali-family index and, in the same release, upgrades colpali-engine and the CLIP checkpoint behind its photo-tagging service. Offline nDCG@5 on the team's benchmark improved. In production: (1) a raw-score cut-off ("show results with score ≥ 12") drops most results for short queries and admits junk for long ones; (2) the index is about 1.4× larger than the capacity forecast; (3) older pages, indexed before the library upgrade, are retrieved less often than new pages for the same queries; (4) a new "find related text for this page" feature returns near-random results; (5) the photo tagger's "probability of damage" now exceeds 0.9 on many undamaged photos after two new tag classes were removed from the candidate list. No errors are logged.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** query-length dependence of raw MaxSim scores (CLM-024, CLM-025); stored zero-padding vectors from batched encoding (CLM-024); capacity forecast in decimal GB against GiB arithmetic (CLM-026); query processing changed between versions (augmentation token and count, CLM-023) while old pages were encoded under the old version; a page encoder change between index builds; reverse-direction use of an asymmetric score (CLM-024); candidate-set softmax read as presence probability (CLM-005, CLM-006); a real query-traffic shift.
2. **Identify Missing Evidence:** colpali-engine version and processor config per index shard and at query time; processed query token ids; stored vectors per page and the count of all-zero vectors; the capacity worksheet's units; the photo tagger's candidate list before and after; per-query score ranges by query length; a judged sample split by page index date.
3. **Design Discriminating Measurements:** plot raw score against $N_q$ for judged relevant pairs (a slope means threshold-by-length); count zero vectors per page and recompute bytes without them; re-encode 200 old pages with the current version and compare exact MaxSim rankings for the same queries (recovery means version mix); score the "related text" feature in both directions on a labelled sample; recompute tagger softmax with the old candidate list on the same photos.
4. **Rank Explanations:** order by which measurement first separates new from old behaviour; do not attribute the regression to the model before excluding version mix, padding and thresholding.
5. **Intervene:** replace the raw threshold with a per-query rank cut-off or a length-normalized score measured on judged data; strip padding before storage; pin and record the library version and processor config per shard and re-encode old shards; restrict "related text" to a model trained for that direction; switch the tagger to per-class thresholds measured in-domain.
6. **Remeasure:** nDCG@5 by index date and query length, bytes per page, recall of the related-text feature in its own direction, and tagger precision/recall per class with intervals.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Insurance Claims Photos and Policy Documents

An insurer wants one system for two uses: zero-shot multi-label tagging of claim photos into 25 damage types (several may apply per photo), and search over 5 million pages of scanned policy and claim PDFs, many with tables and stamps. The storage budget for the page index is 600 GiB, queries are in two languages, and adjusters often search with counts ("two damaged windows") and exclusions ("water damage not caused by flooding"). The team may fine-tune heads but cannot pretrain.

**Required Deliverables:**
1. the four contracts (embedding, score, metric, capability) for both uses, every field named;
2. a zero-shot tagger with a pinned template list and ensemble rule, its per-class thresholds measured on in-domain photos, and the reason softmax is not used for multi-label;
3. retrieval metrics for the page search with direction, protocol, tie rule and nDCG@5 conventions stated, reproduced by your own code and matched to open_clip's or ColPali's definitions where applicable;
4. a probe suite for counts, negation and swaps with chance levels and a text-only control, and a routing rule for query types the encoders fail;
5. a storage ledger for 5M pages at the chosen vector count, dimension and precision that fits 600 GiB in GiB arithmetic, with per-slice (tables vs text vs photos) quality at each compression step;
6. a pinned source trace for zero-shot classifier construction, retrieval ranks, MaxSim and query processing, including the paper-versus-code query augmentation difference;
7. a diagnosis of Incident 04.1 separating threshold, version, padding, direction and candidate-set causes.

## 09 Required Evidence & Rubric

### Required Artifact: Multimodal Retrieval Release Report

Submit the contract sheets, zero-shot classifier construction and thresholds, LAB A–D tables with intervals, probe suite and text-only controls, storage ledger, pinned source trace, and the Incident 04.1 diagnosis with the rollback decision.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "CLIP understands images and text". *Competent* explains prompts as classifier weights, ranks and MaxSim. *Strong* predicts how scale, candidate set, query length and direction change each score before measuring.
- **Mathematics:** *Insufficient* quotes Recall@K. *Competent* computes ranks, chance levels, MaxSim and storage. *Strong* derives the chance levels and bounds and checks them against measurements.
- **Measurement:** *Insufficient* reports one number. *Competent* states protocol, direction and intervals. *Strong* reproduces numbers from pinned source and shows which differences are protocol differences.
- **Limits:** *Insufficient* trusts benchmark scores. *Competent* runs probes. *Strong* uses text-only controls and routes failing query types with evidence.
- **Operations:** *Insufficient* ignores versions. *Competent* pins checkpoints. *Strong* records library version, query processing and storage ledger per shard and has a rollback.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Zero-shot classification and its probabilities | 4.1 | 4.1 Guided Practice (a) gap for 0.99, (b) distractor classes; LAB A | Mastery deliverables 1–2; Incident 04.1 step 3 (tagger) | LAB A top-1 and max-probability with and without distractors |
| Prompt ensembles and descriptor controls | 4.2 | 4.2 Guided Practice (a) three rules, (b) open_clip trace; LAB A | Mastery deliverable 2 | LAB A paired table incl. random descriptors |
| Retrieval metrics and protocols | 4.3 | 4.3 Guided Practice (a) ranks, (b) duplicates; LAB B | Mastery deliverable 3; Incident 04.1 step 3 | LAB B both-direction metrics, tie counts, cosine distributions |
| Compositional probes | 4.4 | 4.4 Guided Practice; LAB C | Mastery deliverable 4 | LAB C per-type accuracy with text-only control |
| Counting, negation, top-k limits | 4.5 | 4.5 Guided Practice (a) combinatorics, (b) free embeddings; LAB C | Mastery deliverable 4 | LAB C realized-share plot and routing rule |
| Late interaction and ColPali scoring | 4.6 | 4.6 Guided Practice (a) MaxSim, (b) source trace; LAB D | Mastery deliverables 3, 6; Incident 04.1 steps 1–5 | LAB D hand MaxSim match, score-vs-length plot |
| Multi-vector storage and compression | 4.7 | 4.7 Guided Practice; LAB D | Mastery deliverable 5 | LAB D ledger and per-slice nDCG@5 |
| Pinned source trace | 4.1, 4.2, 4.3, 4.6, 4.7; §05 Production Source Trace | LABs A, B, D source reading | Mastery deliverable 6 | Trace of `zeroshot_classifier`, `build_zero_shot_classifier`, `_paired_retrieval_ranks`, `_torch_maxsim`, `process_queries` at pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can build a zero-shot classifier and say what its probability means, implement and justify an ensemble rule with controls, compute retrieval metrics under a stated protocol and reproduce them from source, probe dual-encoder limits with chance levels and text-only baselines, and operate a late-interaction page index with traced scoring, measured thresholds and a storage ledger, all with versions pinned.

### Module Wrap-Up (Final Mental Model Reconstruction)

Every use of a dual encoder is a cosine with a contract around it. Zero-shot classification fixes the candidate texts, retrieval fixes the rank and protocol, late interaction fixes the query processing and the max-sum, and storage fixes vectors × dimension × bytes. Most regressions come from a contract field that changed silently, not from the model, so check those fields before changing the model.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per indexed page includes the storage ledger and the re-encoding of every shard on each encoder or library upgrade.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit checkpoint, library version, processor config (augmentation token and count), direction and query length with every query, and vectors per page with every index write, so Incident 04.1 is visible in telemetry.
- [Module 15](../../advanced-ai-engineering/15-evaluation-engineering/README.md): keep the probe suite and the judged retrieval sample as release gates with intervals.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
