# Build Roadmap — System One Extraction Challenge (Iteration 1)

**Target Event:** [Interfaze System One Extraction Challenge — Bengaluru, Dec 13, 2026](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026)  
**Base Model (Iteration 1):** `Qwen/Qwen3.5-4B` (scaling recipe to `≤9B` on event day)  
**Current Status:** **Phase 5 in progress** (Phases 0–4 completed under \$17 cumulative GPU spend)

---

## Phase Checklist

### Phase 0 — Environment, Benchmark Audit & Repo Scaffolding
- [x] Verify cloud GPU & Hugging Face Hub pipelines and persistent artifact caching
- [x] Audit `interfaze-ai/sob` dataset splits & official `JigsawStack/sob` deterministic scoring contract
- [x] Inspect `Qwen/Qwen3.5-4B` long-context (256K) configuration, hybrid layer structure, and chat template behavior

### Phase 1 — Reproducible Eval Harness & `Qwen/Qwen3.5-4B` Baselines (`A0`)
- [x] Build OpenAI-compatible `vLLM` evaluation runner on cloud GPUs
- [x] Implement 2-tier evaluation: Fast Dev Slice (`500` rows), Full Official SOB (`5,324` rows), and `256K` long-context latency probe (`32K / 128K / 245K`)
- [x] Run **A0 Baselines** (`A0-think` default vs. `A0-sys1` thinking-disabled)
- [x] Build granular failure-mode taxonomy (`null_for_optional_key`, `coverage_gate_zeroed`, `type_error`, `array_length_mismatch`, `<think>` overhead)

### Phase 2 — Zero-Leakage Data Pipeline & Robustness Augmentation
- [x] Construct clean, deduplicated, 100% Draft7-valid minified JSON training corpus strictly from `default/train`
- [x] Add long-context (`16K–128K`) and noisy-modality (OCR / transcript) synthetic robustness splits
- [x] Programmatically certify **0 overlaps** against `default/validation`, `default/test`, `image/train`, and `audio/train`

### Phase 3 — Track A1: System-1 SFT (`Qwen/Qwen3.5-4B`)
- [x] Train multi-stage short + long-context System-1 SFT checkpoint preserving native `262,144` context window
- [x] Export standalone merged checkpoint with thinking-off default (zero custom serving kwargs)
- [x] Evaluate **A1** on Full 5,324-row SOB (`0.8182` Val Acc, `+5.60 pts`) and 256K Probe (`263 ms` short E2E, `-32.7%` latency, `100%` Token-1 `{`)

### Phase 4 — Track A2: Verifiable-Reward RL (`GRPO`)
- [x] Implement deterministic verifiable SOB reward suite with full unit-test coverage
- [x] Run online verifiable RL post-training targeting hard schema/coverage/modality error cases
- [x] Evaluate **A2** on Full 5,324-row SOB (**`0.8201`** overall, **`0.8480`** text, **`0.5809`** image, **`98.94%`** JSON pass) and 256K Probe (`0.9000` needle accuracy @128K & 240K)

### Phase 5 — Track A3: Pruned Speed-Reader *(In Progress)*
- [ ] Profile layer/block importance on held-out validation
- [ ] Prune architecture-aligned blocks and verify native vanilla `vLLM` loading
- [ ] Heal pruned weights and benchmark Accuracy × Latency Pareto trade-off vs. `A1` / `A2`
- [ ] *(Optional)* Benchmark speculative decoding / multi-token prediction speedup on minified JSON

### Phase 6 — Track B: "Jev-for-Extraction" Hybrid Prototype *(Up Next)*
- [ ] Build schema-to-lane router (0-token presence/enum head, 0-token verbatim span-pointer head, selective autoregressive fallback)
- [ ] Train shared-prefill parallel extraction heads on `Qwen/Qwen3.5-4B`
- [ ] Serve behind an OpenAI-compatible `/v1/chat/completions` wrapper and profile `%` of fields resolved in `0` decode tokens

### Phase 7 — Final Comparison, Private Checkpoints & Public HF Space *(Upcoming)*
- [ ] Run final apples-to-apples Full 5,324-row SOB + 256K Latency sweep across `A0`, `A1`, `A2`, `A3`, and `B1`
- [ ] Publish **Public Hybrid Hugging Face Space** (Tab 1: Always-On SOB Pareto Explorer & Diff Viewer; Tab 2: Rate-Limited Live Arena)
- [ ] Keep model weights & full recipes private until post-Dec 13, then open-source everything
