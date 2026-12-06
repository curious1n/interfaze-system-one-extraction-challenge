# System One Extraction Challenge (BLR 2026) — Dual-Track Build

> **Status:** Active Pre-Event Build (**Phase 5 in progress** — target event: [Interfaze System One Extraction Challenge, Bengaluru — Dec 13, 2026](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026))  
> **Base Model (Iteration 1):** [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (native 256K context, ≤ 9B budget; config-driven to scale to `9B` on event day)  
> **Benchmark:** [`interfaze-ai/sob`](https://huggingface.co/datasets/interfaze-ai/sob) (full 5,324-row held-out evaluation + 256K long-context probe)

Building an end-to-end **evaluate → train → optimize → compare** pipeline for ultra-fast, schema-strict **System-1 structured extraction** — emitting minified JSON on token 1 (`{`) with zero `<think>` overhead over standard OpenAI Chat Completions (`vLLM`-native).

> **Pre-Event Openness Policy:** Model weights, training scripts, and post-training recipes remain private until after the Dec 13 competition. This repository shares our live benchmark progress, high-level dual-track roadmap, and standalone deterministic `JigsawStack/sob` scoring & failure-taxonomy utilities. Full weights and training code will be open-sourced post-event.

---

## Live `interfaze-ai/sob` Benchmark Progress

Evaluated on the **full 5,324-row official held-out set** (`default/test` 5,000 + `image/train` 209 + `audio/train` 115) using exact deterministic [`JigsawStack/sob`](https://github.com/JigsawStack/sob) scoring (`ground_truth`, Draft7 schema compliance, hardening & coverage gates, official cross-modality weights) plus an uncontended `c=1` **256K long-context latency probe** on identical GPU hardware.

<p align="center">
  <img src="assets/sob_progress.svg" alt="SOB Accuracy vs Latency Progress (A0 to A2)" width="820" />
</p>

| Run | Track | Variant | Text Val Acc | Image Val Acc | Audio Val Acc | Overall Val Acc | JSON Pass | Avg E2E Latency (Short, `c=1`) | Avg E2E Latency (`128K`) | Token-1 `{` / `0%` Think | `vLLM` Native? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0-think` | A (Base) | `Qwen3.5-4B` default (824-row subset*) | `0.0279` (`0.7325`†) | `0.0489` (`0.3418`†) | `0.0191` (`0.0284`†) | `0.0286` (`0.6984`†) | `0.0359` (`0.8226`†) | `9,686 ms` | *N/A* (`13.6 s` @32K) | `0%` | Yes |
| `A0-sys1` | A (Base) | `Qwen3.5-4B` no-think baseline | `0.7876` | `0.5414` | `0.1831` | `0.7622` | `0.9616` | `390 ms` | `4.14 s` (`10.0 s` @245K) | `—` | Yes |
| `A1` | A (SFT) | `Qwen3.5-4B` System-1 SFT (0 custom kwargs) | **`0.8461`** | **`0.5760`** | `0.1799` | **`0.8182`** | **`0.9879`** | **`263 ms`** (`-32.7%`) | **`3.96 s`** (`9.8 s` @245K) | **`100%`** | Yes |
| `A2` | A (RLVR) | `A1` + Verifiable SOB RL (0 custom kwargs) | **`0.8480`** | **`0.5809`** | `0.1785` | **`0.8201`** | **`0.9894`** (`99.63%` text) | **`259–291 ms`**‡ | `4.00 s` (`10.0 s` @245K) | **`100%`** | Yes |
| `A3` | A (Pruned) | Architecture-aligned Pruned Speed-Reader | *In Progress* | *In Progress* | *In Progress* | *In Progress* | *In Progress* | *In Progress* | *In Progress* | *Target: `100%`* | Yes |
| `B1` | B (Hybrid) | Jev-for-Extraction 3-Lane Hybrid Prototype | *Queued* | *Queued* | *Queued* | *Queued* | *Queued* | *Queued* | *Queued* | *Custom API* | Custom |

\* `A0-think` evaluated on a stratified 824-row official subset (`500` text + `209` image + `115` audio) due to ~25× decode latency; `†` shows score after post-hoc `</think>` stripping.  
‡ Identical `4.0 ms/tok` TPOT and decode length (`59.9` mean tokens) to `A1`; short-doc range reflects single-node TTFT variance.

### Highlights So Far
- **+5.79 pts Overall SOB Value Accuracy** over zero-shot System-1 `Qwen/Qwen3.5-4B` (`0.7622 → 0.8201`), reaching **`0.8480` on Text** and **`0.5809` on Image** (+3.95 pts with zero training on the image split).
- **Zero-Kwargs System-1 Contract:** `100.0%` Token-1 `{` and `0.0%` `<think>` emissions across all 5,324 evaluation requests using standard OpenAI Chat Completions on vanilla `vLLM` (no custom `chat_template_kwargs` needed).
- **~33% Lower Short-Document Latency & 256K Long-Context Stability:** Short/medium E2E latency dropped from `390 ms → ~260 ms` (`c=1`), while maintaining **`100%` JSON compliance up to `245K` context** and **`0.9000` needle accuracy at both `128K` and `240K`**.
- **Strict Zero-Leakage Discipline:** Programmatically verified `0` context/record overlaps against all four held-out splits (`default/validation`, `default/test`, `image/train`, `audio/train`) before any training.
- **Compute Discipline:** All evaluations, baselines, SFT, RLVR, and 256K probes through Phase 4 completed in **under \$17** of GPU spend (well within our \$60 pre-event budget).

---

## Dual-Track Architecture

All models across both tracks are benchmarked on the **exact same deterministic SOB evaluation harness and GPU hardware** for an apples-to-apples Accuracy × Latency comparison:

```mermaid
flowchart LR
    DOC["Document + JSON Schema\n(Short → 256K Context)"] --> EVAL["Shared Deterministic SOB Eval Harness\n(5,324 Official Rows + 256K Latency Probe)"]

    subgraph TA["Track A — Competition-Safe Speed-Reader (Native vLLM)"]
        A0["A0: Qwen3.5-4B Baseline"] --> A1["A1: System-1 SFT\n(Done: 0.8182)"]
        A1 --> A2["A2: Verifiable SOB RL\n(Done: 0.8201)"]
        A2 --> A3["A3: Pruned Speed-Reader\n(In Progress)"]
    end

    subgraph TB["Track B — Hybrid 'Jev-for-Extraction' Prototype (Up Next)"]
        PRE["Single-Pass Shared Prefill"] --> L1["Lane 1: 0-Token Presence / Enum Head"]
        PRE --> L2["Lane 2: 0-Token Span-Pointer Head"]
        PRE --> L3["Lane 3: Selective Autoregressive Fallback"]
    end

    EVAL --> TA
    EVAL --> TB
    TA --> SPACE["Public HF Space (Coming Soon)\nPareto Explorer + Side-by-Side Diffs + Live Arena"]
    TB --> SPACE
```

---

## Public Hugging Face Space — *Coming Soon (Phase 7)*

Once Tracks A and B finish benchmarking, we are publishing an interactive **Public Hugging Face Space** (without exposing pre-event model weights):
1. **Tab 1 — SOB Pareto Explorer & Diff Viewer (Always-On):** Interactive Value Accuracy × Latency frontier across `A0`, `A1`, `A2`, `A3`, and `B1`, filterable by modality (`text` / `image` / `audio`) and context length (`short` → `245K`), plus curated side-by-side JSON diffs and Track B lane breakdowns (`%` of fields resolved in `0` decode tokens).
2. **Tab 2 — Live Model Arena (Rate-Limited):** Paste a custom document + JSON schema to race Track A vs. Track B live against private serverless endpoints (protected by rate limits and input caps).

See [ROADMAP.md](./ROADMAP.md) for live phase-by-phase progress.

---

## Included Open-Source Utility: Deterministic SOB Scorer & Failure Taxonomy

This repository includes our standalone, tested deterministic evaluation library built to match [`JigsawStack/sob`](https://github.com/JigsawStack/sob) exactly, extended with **System-1 contract telemetry** and **10-way failure-mode diagnostics**:

- [`src/prompts.py`](src/prompts.py) — Official `JigsawStack/sob` system/user prompt builders.
- [`src/sob_metrics.py`](src/sob_metrics.py) — Exact deterministic scorer (`Draft7Validator`, positional leaf flattening, `leaf_value_em`, SQuAD-style `value_token_f1`, hardening & modality coverage gates, `strict_json_em`, cross-modality weighting) + System-1 telemetry (`starts_with_brace`, `has_think_block`, `has_markdown_fence`) + failure taxonomy (`null_for_optional_key`, `coverage_gate_zeroed`, `array_length_mismatch`, `type_error`, `value_near_match_case_or_ws`, etc.).
- [`tests/test_sob_metrics.py`](tests/test_sob_metrics.py) — Unit tests covering schema hardening, optional-key `null` traps, text vs. image/audio coverage gates, `<think>` parsing behavior, positional array order, and cross-modality aggregation.

### Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### Example Usage

```python
from src.sob_metrics import evaluate_prediction

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "nickname": {"type": "string"},
    },
    "required": ["name", "age"],
}
ground_truth = {"name": "Ada Lovelace", "age": 36}

result = evaluate_prediction(
    raw_response='{"name":"Ada Lovelace","age":36}',
    ground_truth=ground_truth,
    schema=schema,
    modality="text",
    schema_complexity="hard",
)
print(result["leaf_value_em"], result["starts_with_brace"], result["failure_modes"])
# 1.0 1.0 []
```
