# System One Extraction Challenge (BLR 2026) — Dual-Track Build

> **Status:** **Iteration 1 Complete (Phases 0–7 Verified)** — prepared for [Interfaze System One Extraction Challenge, Bengaluru — Dec 13, 2026](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026)  
> **Interactive Demo & Pareto Explorer:** [**Live Hugging Face Space (`sys1-extraction-arena`)**](https://huggingface.co/spaces/curieous/sys1-extraction-arena)  
> **Base Model (Iteration 1):** [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (native 256K context, ≤ 9B budget; config-driven to scale to `9B` on event day)  
> **Benchmark:** [`interfaze-ai/sob`](https://huggingface.co/datasets/interfaze-ai/sob) (full 5,324-row held-out evaluation + 256K long-context probe)

An end-to-end **evaluate → train → prune → hybridize → publish** pipeline for ultra-fast, schema-strict **System-1 structured extraction** — emitting minified JSON on token 1 (`{`) with zero `<think>` overhead over standard OpenAI Chat Completions (`vLLM`-native), alongside a **0-token hybrid extraction prototype** inspired by System-1 / Jev principles.

> **Pre-Event Openness Policy:** Trained model checkpoints remain in private Hugging Face repositories and training/post-training recipes stay private until after the Dec 13 competition. Explore full interactive benchmark plots, failure-mode ablations, and 28 zero-leakage side-by-side diffs right now in the [**Public Hugging Face Space**](https://huggingface.co/spaces/curieous/sys1-extraction-arena), or run the standalone deterministic `JigsawStack/sob` scoring & failure-taxonomy utilities in this repo. Full weights and training code will be open-sourced post-event.

---

## Final Iteration 1 `interfaze-ai/sob` Benchmark Results

All variants evaluated on the **exact same 5,324-row official held-out set** (`default/test` 5,000 + `image/train` 209 + `audio/train` 115) using deterministic [`JigsawStack/sob`](https://github.com/JigsawStack/sob) scoring (`ground_truth`, Draft7 schema compliance, hardening & coverage gates, official cross-modality weights) plus an uncontended `c=1` **256K long-context latency probe** on `1× NVIDIA H100 80GB`.

<p align="center">
  <img src="assets/sob_progress.svg" alt="SOB Dual-Track Accuracy vs Latency Frontier (A0, A1, A2, A3, B1)" width="840" />
</p>

| Run | Track | Variant | Text Val Acc | Image Val Acc | Audio Val Acc | Overall Val Acc | JSON Pass | Avg E2E Latency (Short, `c=1`) | Avg E2E Latency (`128K`) | Token-1 `{` / `0%` Think | `vLLM` Native? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0-think` | A (Base) | `Qwen3.5-4B` default (824-row subset*) | `0.0279` (`0.7325`†) | `0.0489` (`0.3418`†) | `0.0191` (`0.0284`†) | `0.0286` (`0.6984`†) | `0.0359` (`0.8226`†) | `9,686 ms` | *N/A* (`13.6 s` @32K) | `0%` | Yes |
| `A0-sys1` | A (Base) | `Qwen3.5-4B` zero-shot no-think | `0.7876` | `0.5414` | `0.1831` | `0.7622` | `0.9616` | `390 ms` | `4.14 s` (`10.0 s` @245K) | `100%` | Yes |
| `A1` | A (SFT) | `Qwen3.5-4B` System-1 SFT (0 custom kwargs) | `0.8461` | `0.5760` | `0.1799` | `0.8182` | `0.9879` | `263 ms` (`-32.7%`) | `3.96 s` (`9.8 s` @245K) | **`100%`** | Yes |
| **`A2`** | **A (RLVR)** | **Best 4B Track A — SFT + Verifiable SOB RL (0 kwargs)** | **`0.8480`** | **`0.5809`** | `0.1785` | **`0.8201`** | **`0.9894`** (`99.63%` text) | `259–291 ms`‡ | `4.00 s` (`10.0 s` @245K) | **`100%`** | **Yes** |
| **`A3`** | **A (Pruned)** | **24L Pruned Speed-Reader (`3.31B` text, `-25%` layers, 0 kwargs)** | `0.7962` | `0.4214` | `0.1024` | `0.7631` *(> `A0`!)* | `0.9708` | **`213 ms`** (`-45%` vs `A0`) | **`3.15 s`** (`7.8 s` @245K) | **`100%`** | **Yes** |
| **`B1`** | **B (Hybrid)** | **Jev-for-Extraction 3-Lane Hybrid (`+13.7M` parallel heads)** | `0.8267` | **`0.5809`** | `0.1785` | **`0.8002`** | **`0.9894`** (`99.63%` text) | **`108 ms`** (0-tok; `2.2 ms` heads)§ | `5.86 s` (0-tok eager PyTorch)§ | **`100%`** | Custom |

\* `A0-think` evaluated on a stratified 824-row official subset (`500` text + `209` image + `115` audio) due to ~25× decode latency; `†` shows score after post-hoc `</think>` stripping.  
‡ Identical `4.0 ms/tok` TPOT and decode length (`59.9` mean tokens) to `A1`; short-doc range reflects single-node TTFT variance.  
§ `B1` resolves **`20.1%` of all SOB docs (`1,071 / 5,324`, `21.4%` on text)** in **0 generated output tokens** (`108.2 ms` eager PyTorch E2E; `2.21 ms` parallel head latency) with `0.0%` false-positive 0-token emissions on audio.

### Key Iteration 1 Takeaways
- **Best Accuracy (`A2`, Native `vLLM`):** **`0.8201`** overall SOB Value Accuracy (**+5.79 pts** over zero-shot `A0-sys1`), reaching **`0.8480` on Text**, **`0.5809` on Image** (+3.95 pts zero-shot), **`98.94%` JSON Pass** (`99.63%` text), and **`0.9000` needle accuracy at both `128K` and `240K`**.
- **Fastest Native `vLLM` Model (`A3`, 24L Pruned):** Removing 25% of transformer layers (`32L → 24L`, `3.31B` text params) and healing still **beats full 32L `A0-sys1`** on overall SOB accuracy (`0.7631` vs `0.7622`; `0.7962` text) while cutting short E2E latency to **`213 ms`** (`-45%` vs `A0-sys1`, `-27%` vs `A2`) and `128K`/`245K` latency by `21–24%` (`100%` JSON pass up to `245K`).
- **Fastest Short-Doc Prototype (`B1`, Jev-for-Extraction Hybrid):** Lightweight `13.7M`-param parallel readout heads atop frozen `A2` resolve **`1,071 / 5,324` (`20.1%`)** full documents in **0 decode tokens** at **`108.2 ms`** short E2E (`2.21 ms` heads) while preserving **`0.8002`** overall SOB accuracy (`0.8267` text, `0.5809` image, `98.94%` JSON pass) and delegating `100%` of abstractive audio transcripts cleanly to fallback.
- **Verified Zero-Kwargs Vanilla `vLLM` Serving:** Both promoted Track A checkpoints (`A2` and `A3`) were pulled fresh from private Hugging Face repos into vanilla `vLLM` with zero custom code and zero `chat_template_kwargs`, passing `100%` JSON / Draft7 / Token-1 `{` and `0%` `<think>`.
- **Zero-Leakage & Compute Efficiency:** Certified `0` overlaps against all four held-out splits (`default/validation`, `default/test`, `image/train`, `audio/train`). All 8 phases (baselines, SFT, RLVR, 20L + 24L pruning/healing, Track B hybrid training/serving, final evals, and deployment) completed in **\$32.00 total GPU spend** (under half our \$60 budget cap).

---

## Dual-Track Architecture

```mermaid
flowchart LR
    DOC["Document + JSON Schema\n(Short → 256K Context)"] --> EVAL["Shared Deterministic SOB Eval Harness\n(5,324 Official Rows + 256K Latency Probe)"]

    subgraph TA["Track A — Competition-Safe Speed-Reader (Native vLLM)"]
        A0["A0: Qwen3.5-4B Baseline\n(0.7622 • 390 ms)"] --> A1["A1: System-1 SFT\n(0.8182 • 263 ms)"]
        A1 --> A2["A2: Verifiable SOB RL\n(0.8201 • ~259 ms)"]
        A2 --> A3["A3: 24L Pruned Speed-Reader\n(0.7631 • 213 ms)"]
    end

    subgraph TB["Track B — Hybrid 'Jev-for-Extraction' Prototype (0-Tok + Fallback)"]
        PRE["Single-Pass Shared Prefill"] --> L1["Lane 1: 0-Token Presence / Enum Head"]
        PRE --> L2["Lane 2: 0-Token Span-Pointer Head"]
        PRE --> L3["Lane 3: Selective Autoregressive Fallback"]
        L1 & L2 & L3 --> B1["B1: Hybrid Serving API\n(0.8002 • 108 ms 0-tok • 20.1% 0-tok docs)"]
    end

    EVAL --> TA
    EVAL --> TB
    TA --> SPACE["Live Public HF Space\n(sys1-extraction-arena)"]
    TB --> SPACE
```

---

## Public Hugging Face Space — Live Now

Explore the full interactive showcase at **[https://huggingface.co/spaces/curieous/sys1-extraction-arena](https://huggingface.co/spaces/curieous/sys1-extraction-arena)**:
1. **Tab 1 — SOB Pareto Explorer & Diff Viewer (Always-On):** Interactive Accuracy × Latency frontier across `A0-think`, `A0-sys1`, `A1`, `A2`, `A3`, and `B1`, filterable by modality (`text` / `image` / `audio`) and context length (`short` → `245K`), failure-mode ablation tables, and **28 curated zero-leakage held-out JSON diffs** with Track B 3-lane attribution.
2. **Tab 2 — Live Model Arena (Toggleable, Rate-Limited):** Paste a custom document + JSON schema to race models live against private scale-to-zero serverless endpoints (guarded by a kill switch, per-IP rate limits, and input caps; rests at \$0 idle GPU when paused).

See [ROADMAP.md](./ROADMAP.md) for the complete Iteration 1 milestone log.

---

## Included Open-Source Utility: Deterministic SOB Scorer & Failure Taxonomy

This repository ships our standalone, tested deterministic evaluation library matching [`JigsawStack/sob`](https://github.com/JigsawStack/sob) exactly, extended with **System-1 contract telemetry** and **10-way failure-mode diagnostics**:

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
