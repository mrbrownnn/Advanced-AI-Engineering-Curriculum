<div align="center">

# Advanced AI Engineering Curriculum

**Learn how AI systems work under the hood, how they fail in production, and how to prove your fix worked.**

From KV cache and GPU serving to RAG, agents, evals, and security. For engineers who can already call an LLM API.

[![GitHub stars](https://img.shields.io/github/stars/mrbrownnn/Advanced-AI-Engineering-Curriculum?style=flat&logo=github)](https://github.com/mrbrownnn/Advanced-AI-Engineering-Curriculum/stargazers)
![Modules](https://img.shields.io/badge/modules-70-7aa2f7)
![Lessons](https://img.shields.io/badge/lessons-430-7aa2f7)
![arXiv papers](https://img.shields.io/badge/arXiv_papers_cited-900%2B-bb9af7)

[Pick a path](#pick-your-path) · [Browse modules](#the-core-32-modules) · [Try a lab](#try-a-lab-in-2-minutes) · [Roadmap](ROADMAP.md)

</div>

---

## Can you explain these?

- **The same 1080p image can take 32, 576, 1,948, or 2,691 token positions**, depending on the vision pipeline. What does that do to your memory? → [Module 21](advanced-ai-engineering/21-multimodal-ai-systems/)
- **Retries creep from 1.04 to 1.31 per accepted task.** Spend per task rises 26%, while the dashboard reports savings. → [Module 22](advanced-ai-engineering/22-ai-economics/)
- **One study measured multi-agent setups from +80.8% to −70.0%** against a single agent, depending on the task. When is the split worth it? → [Module 37](advanced-ai-engineering/37-multi-agent-systems/)
- **Millions of tests pass, and production still charges a customer twice.** What did the tests never exercise? → [Module 16](advanced-ai-engineering/16-falsification-engineering/)

If you want to answer these with numbers instead of guesses, this repo is for you.

## What you get

| | |
|---|---|
| **32 core and expert modules** | Model internals, inference, retrieval, agents, evals, security, cost, and training systems |
| **38 satellite modules** | Vision-language, speech, generative media, and world models |
| **A production incident in every core and expert module** | Symptoms first; you find the cause |
| **212 hands-on labs** | Starter code, tests, and answer keys for 30 of the 32 core and expert modules, plus all Generative Media, World Models and Speech AI modules. Almost all run on a laptop CPU. Many hide a bug for you to find |
| **Traceable claims** | Core modules label key claims and link them to a source registry |

## How you learn

Every topic runs through the same loop:

```mermaid
flowchart LR
    B["BUILD<br/>it from scratch"] --> M["MEASURE<br/>against a prediction"] --> K["BREAK<br/>it on purpose"] --> E["EXPLAIN<br/>the root cause"] --> I["IMPROVE<br/>with evidence"] --> D["DEFEND<br/>the trade-off"]
    D -.-> B
```

Getting it to run is only the first step. You finish a module when you can say what broke, why, and when you would choose differently. The full standard is in the [Depth Contract](advanced-ai-engineering/DEPTH-CONTRACT.md).

## Pick your path

| You want to… | Path | Time |
|---|---|---|
| Build RAG, agents, and AI products | [Application AI Engineer](PATHS.md#1-application-ai-engineer--16-weeks-465h-29-hweek) | ≈16 weeks, 465h |
| Serve models faster and cheaper | [Inference / Platform Engineer](PATHS.md#2-inference--platform-ai-engineer--14-weeks-357h-255-hweek) | ≈14 weeks, 357h |
| Own the whole stack | [Full Track](PATHS.md#3-full-track--26-weeks-845860h-3233-hweek) | 26 weeks, ≈850h |

**Short on time?** Open any core module and look for **If You Only Have One Week**. It names the lessons to read first.

**Before you start:** you should be comfortable with Python and have used an LLM API. This is not a beginner course.

## Try a lab in 2 minutes

This one runs on a CPU, with no API key. You need Python 3.10+.

```bash
git clone https://github.com/mrbrownnn/Advanced-AI-Engineering-Curriculum.git
cd Advanced-AI-Engineering-Curriculum
python3 -m venv .venv && source .venv/bin/activate
pip install pytest hypothesis numpy pyyaml

cd advanced-ai-engineering/03-kv-cache-engineering/labs/lab-a-kv-allocation-simulator
python -m pytest tests -q
```

You should see **12 failing tests**. That is the starting point: implement the KV cache memory model and allocator in `starter/` until they pass. The failures include hints.

## The core: 32 modules

### Foundations and inference

| Module | The question it answers |
|---|---|
| [00 Scientific AI Engineering](advanced-ai-engineering/00-scientific-ai-engineering/) | Is this improvement real, or just noise? |
| [01 Foundation Model Internals](advanced-ai-engineering/01-foundation-model-internals/) | What happens inside a forward pass? |
| [02 Inference & GPU Fundamentals](advanced-ai-engineering/02-inference-gpu-fundamentals/) | What is actually limiting my GPU? |
| [03 KV Cache Engineering](advanced-ai-engineering/03-kv-cache-engineering/) | Where did all the memory go? |
| [04 Serving, Scheduling, Capacity](advanced-ai-engineering/04-serving-scheduling-capacity/) | How do I hit latency targets under load? |
| [05 Inference Optimization](advanced-ai-engineering/05-inference-optimization/) | Which speedups survive end to end? |
| [06 Reasoning & Test-Time Compute](advanced-ai-engineering/06-reasoning-test-time-compute/) | When is more thinking worth the cost? |

### Data, retrieval, and context

| Module | The question it answers |
|---|---|
| [07 Model Behavior & Uncertainty](advanced-ai-engineering/07-model-behavior-uncertainty/) | When should I trust the model's confidence? |
| [08 AI Data Engineering](advanced-ai-engineering/08-ai-data-engineering/) | Is my "clean" dataset actually clean? |
| [09 Retrieval Engineering](advanced-ai-engineering/09-retrieval-engineering/) | At which stage did the right document get lost? |
| [10 Advanced RAG](advanced-ai-engineering/10-advanced-rag/) | Is the answer fresh and supported by its sources? |
| [11 Context & Memory Engineering](advanced-ai-engineering/11-context-memory-engineering/) | What belongs in context, and what in memory? |

### Agents

| Module | The question it answers |
|---|---|
| [12 Agent Loop Engineering](advanced-ai-engineering/12-agent-loop-engineering/) | How do I control what an agent does and when it stops? |
| [13 Harness Engineering](advanced-ai-engineering/13-harness-engineering/) | How do I turn a model API into a reliable contract? |
| [14 Durable Agent Runtime](advanced-ai-engineering/14-durable-agent-runtime/) | What happens when an agent crashes mid-action? |
| [37 Multi-Agent Systems](advanced-ai-engineering/37-multi-agent-systems/) | When do several agents beat one? |
| [38 Tool Ecosystem & Protocols](advanced-ai-engineering/38-tool-ecosystem-protocols/) | How do I use MCP and third-party tools safely? |

### Evals, security, and adaptation

| Module | The question it answers |
|---|---|
| [15 Evaluation Engineering](advanced-ai-engineering/15-evaluation-engineering/) | Can I trust my LLM judge? |
| [16 Falsification Engineering](advanced-ai-engineering/16-falsification-engineering/) | What would prove my system wrong? |
| [17 Harness Evolution](advanced-ai-engineering/17-harness-evolution/) | How do I change models or prompts without regressions? |
| [18 AI Security](advanced-ai-engineering/18-ai-security/) | What still holds after a prompt injection succeeds? |
| [19 Model Adaptation](advanced-ai-engineering/19-model-adaptation/) | Fine-tune, prompt, retrieve, or route? |
| [39 Feedback Loop & AI Product](advanced-ai-engineering/39-feedback-loop-ai-product/) | Does a thumbs-up mean the answer was good? |

### Production at scale

| Module | The question it answers |
|---|---|
| [20 Distributed Inference](advanced-ai-engineering/20-distributed-inference/) | When should a model span multiple GPUs? |
| [21 Multimodal AI Systems](advanced-ai-engineering/21-multimodal-ai-systems/) | What does an image really cost to serve? |
| [22 AI Economics](advanced-ai-engineering/22-ai-economics/) | What does one *successful* task cost? |
| [23 Observability & Reliability](advanced-ai-engineering/23-observability-reliability/) | Why is the dashboard green while users complain? |
| [24 Model-System Co-design](advanced-ai-engineering/24-model-system-codesign/) | How does model architecture change the whole stack? |

### Expert: training systems

| Module | The question it answers |
|---|---|
| [25 Pretraining Dynamics & Scaling](advanced-ai-engineering/25-pretraining-dynamics-scaling/) | Can small runs predict the expensive one? |
| [26 Distributed & Low-Precision Training](advanced-ai-engineering/26-distributed-low-precision-training/) | What does each memory saving cost me? |
| [27 RL Post-Training Systems](advanced-ai-engineering/27-rl-post-training-systems/) | What is my RL loss really estimating? |
| [28 MoE Training Dynamics](advanced-ai-engineering/28-moe-training-dynamics/) | How do I keep experts balanced? |

Modules 29–36 are planned; see the [Expert Track](advanced-ai-engineering/EXPERT-TRACK.md).

## Go wider: satellite tracks

Enough depth to read new papers and reason about real systems in neighboring fields.

| Track | Modules | Covers |
|---|---:|---|
| [Vision-Language Models](vision-language-models/) | 12 | Visual tokens, connectors, grounding, OCR, VLM serving |
| [Speech AI](speech-ai/) | 13 | Audio features, ASR, TTS, streaming, voice agents |
| [Generative Media](generative-media/) | 7 | Diffusion, flow matching, image and video generation |
| [World Models & Embodied AI](world-models-embodied-ai/) | 6 | Planning, vision-language-action, sim-to-real |

There is also a [paper library](paper-library/), sorted by topic.

## Project status

This is a living curriculum, so here is what is and isn't done:

- **Written:** all 32 core and expert modules, and all 38 satellite modules.
- **Labs:** 212 packages. They cover every core and expert module except 25 and 28, and every Generative Media, World Models and Speech AI module. Modules 25 and 28 and Vision-Language have written lab specs only. Many labs use simulations or small toy models, and each one says so. Some optional GPU parts have not been run yet.
- **Checks:** a [validator](advanced-ai-engineering/tools/validate_curriculum.py) checks the core modules' structure and evidence links. It cannot guarantee that every technical claim is correct.

Found a mistake? [Open an issue](https://github.com/mrbrownnn/Advanced-AI-Engineering-Curriculum/issues) with a source or a counterexample. To add content, read [CONTRIBUTING.md](advanced-ai-engineering/CONTRIBUTING.md) first.

## License

Free to use, share, and adapt with credit. Written content is under [CC BY 4.0](LICENSE); code is under [MIT](LICENSE-CODE).

---

<div align="center">

**If this helps you, [star the repo](https://github.com/mrbrownnn/Advanced-AI-Engineering-Curriculum) so other engineers can find it.**

</div>
