# Speech AI Track Roadmap

The track has 13 modules, each covering one kind of knowledge, in the same format as the core modules: a README with 6–7 lessons and 4–5 labs, a `KNOWLEDGE_MODEL.yaml`, and an evidence registry in [research-registry/](research-registry/). Validate it with `python tools/validate_curriculum.py --root ../speech-ai` from `advanced-ai-engineering/`.

| # | Module | Focus | Effort |
|---|--------|-------|--------|
| 01 | [Digital Audio Signals](01-digital-audio-signals/) | Sampling, aliasing, dither, resampling, loudness | 21.5h |
| 02 | [Spectral Features](02-spectral-features/) | STFT, windows, mel/log-mel, MFCC, extractor parity | 23.5h |
| 03 | [Self-Supervised Speech Representations](03-self-supervised-speech-representations/) | wav2vec 2.0, HuBERT, WavLM, masking, layer probing | 37h |
| 04 | [Neural Audio Codecs](04-neural-audio-codecs/) | RVQ/FSQ, EnCodec, DAC, Mimi, bitrate accounting | 34h |
| 05 | [CTC and Transducer ASR](05-ctc-transducer-asr/) | CTC, RNN-T/TDT, Conformer, beam search, timestamps | 32.5h |
| 06 | [Encoder-Decoder ASR (Whisper-Style AED)](06-encoder-decoder-asr/) | Whisper-style AED, long-form, fallback, hallucination | 32.5h |
| 07 | [Voice Activity Detection and Speaker Diarization](07-vad-diarization/) | VAD, speaker embeddings, clustering, DER/JER | 32.5h |
| 08 | [Acoustic Models for Text-to-Speech](08-acoustic-model-tts/) | Text frontend, Tacotron 2, FastSpeech 2, VITS, flow matching | 32h |
| 09 | [Neural Vocoders](09-neural-vocoders/) | HiFi-GAN, BigVGAN, Vocos, mel-contract mismatch | 32h |
| 10 | [Codec Language Model TTS](10-codec-language-model-tts/) | VALL-E, CosyVoice, zero-shot cloning, watermarking | 30.5h |
| 11 | [Streaming Speech Systems](11-streaming-speech-systems/) | Chunking, lookahead, LocalAgreement, jitter buffers, RTF | 25.5h |
| 12 | [Speech Evaluation](12-speech-evaluation/) | WER/CER normalization, MOS/MUSHRA, UTMOS, latency, CIs | 29.5h |
| 13 | [Voice Agent Systems](13-voice-agent-systems/) | Cascaded and full-duplex agents, turn-taking, barge-in | 29h |

## Dependency order

```mermaid
flowchart LR
    M01["01 Signals"] --> M02["02 Spectral features"]
    M02 --> M03["03 SSL representations"]
    M02 --> M05["05 CTC / transducer"]
    M02 --> M06["06 Encoder-decoder ASR"]
    M02 --> M07["07 VAD / diarization"]
    M01 --> M04["04 Neural codecs"]
    M02 --> M08["08 Acoustic-model TTS"]
    M08 --> M09["09 Vocoders"]
    M04 --> M10["10 Codec-LM TTS"]
    M05 --> M11["11 Streaming systems"]
    M06 --> M11
    M09 --> M11
    M05 --> M12["12 Evaluation"]
    M06 --> M12
    M11 --> M13["13 Voice agents"]
    M12 --> M13
```

## Pacing

- Each module README budgets 21.5–37h, and the full track totals 392h. That is far more than the Month 3 slot in the root [ROADMAP](../ROADMAP.md), so treat the full track as a specialization rather than a side track.
- **Month 3 slot (80/20):** modules 01, 02, 06, 11, 12 and 13 cover the path from audio to a measured, real-time voice agent.
- **ASR depth:** add 03, 05 and 07.
- **TTS depth:** add 04, 08, 09 and 10.
- Within each module, the "If You Only Have One Week" line in Module Orientation names the lessons to do first.
