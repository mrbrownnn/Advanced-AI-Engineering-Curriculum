# VLM Track Roadmap

The track has 12 modules, each covering one kind of knowledge, in the same format as the core modules: a README with 7 lessons and 4–5 labs, a `KNOWLEDGE_MODEL.yaml`, and an evidence registry in [research-registry/](research-registry/). Validate it with `python tools/validate_curriculum.py --root ../vision-language-models` from `advanced-ai-engineering/`.

| # | Module | Focus | Effort |
|---|--------|-------|--------|
| 01 | [Vision Transformer Encoders](01-vision-transformer-encoders/) | Preprocessing contract, patchify, ViT, position tables, encoder FLOPs | 29h |
| 02 | [Dynamic Resolution and Visual Tokens](02-dynamic-resolution-visual-tokens/) | Tiling/AnyRes, native resolution, M-RoPE, pixel caps, token merging | 32.5h |
| 03 | [Contrastive Image-Text Pretraining](03-contrastive-image-text-pretraining/) | InfoNCE, CLIP, temperature, negatives, SigLIP/SigLIP 2, curation | 29.5h |
| 04 | [Zero-Shot Transfer and Multimodal Retrieval](04-zero-shot-transfer-multimodal-retrieval/) | Zero-shot prompts, retrieval metrics, dual-encoder limits, ColPali | 28h |
| 05 | [Connectors and Fusion](05-vlm-connectors-fusion/) | MLP projector, Q-Former, resamplers, cross-attention, early fusion | 31.5h |
| 06 | [Multimodal Instruction Tuning](06-multimodal-instruction-tuning/) | Training stages, chat templates, image placeholders, loss masks | 31.5h |
| 07 | [Multimodal Data Mixtures, Forgetting, and Preference Tuning](07-multimodal-data-mixtures/) | Mixtures, recaptioning, text forgetting, replay, multimodal DPO | 32.5h |
| 08 | [Visual Grounding](08-visual-grounding/) | Coordinates as tokens, quantization rules, IoU, COCO AP | 27.5h |
| 09 | [Document Understanding and OCR](09-document-understanding-ocr/) | Pixel budgets, legibility, OCR vs OCR-free, document scoring | 31.5h |
| 10 | [Multimodal Hallucination](10-multimodal-hallucination/) | CHAIR, POPE, parsers, language priors, decoding mitigations | 31.5h |
| 11 | [VLM Benchmarking](11-vlm-benchmarking/) | Scoring contracts, answer extraction, statistics, contamination, judges | 30.5h |
| 12 | [VLM Serving](12-vlm-serving/) | Visual KV ledger, encoder prefill and TTFT, scheduling, token reduction, security | 31.5h |

## Dependency order

```mermaid
flowchart LR
    M01["01 ViT encoders"] --> M02["02 Dynamic resolution"]
    M01 --> M03["03 Contrastive pretraining"]
    M03 --> M04["04 Zero-shot / retrieval"]
    M02 --> M05["05 Connectors / fusion"]
    M03 --> M05
    M05 --> M06["06 Instruction tuning"]
    M06 --> M07["07 Data mixtures"]
    M05 --> M08["08 Grounding"]
    M02 --> M09["09 Documents / OCR"]
    M06 --> M10["10 Hallucination"]
    M10 --> M11["11 Benchmarking"]
    M09 --> M11
    M02 --> M12["12 Serving"]
    M05 --> M12
```

## Pacing

- Each module README budgets 27.5–32.5h, and the full track totals 367h. That is far more than the Month 2 slot in the root [ROADMAP](../ROADMAP.md), so treat the full track as a specialization rather than a side track.
- **Month 2 slot (80/20):** modules 01, 02, 05, 10 and 12 cover the path from pixels to visual tokens to a served, measured VLM.
- **Training depth:** add 03, 06 and 07.
- **Applications and evaluation depth:** add 04, 08, 09 and 11.
- Within each module, the "If You Only Have One Week" line in Module Orientation names the lessons to do first.
