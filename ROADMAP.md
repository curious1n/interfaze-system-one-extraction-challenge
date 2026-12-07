# Build Roadmap — System One Extraction Challenge (Iteration 1)

**Target Event:** [Interfaze System One Extraction Challenge — Bengaluru, Dec 13, 2026](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026)  
**Public Interactive Showcase:** [Hugging Face Space — `sys1-extraction-arena`](https://huggingface.co/spaces/curieous/sys1-extraction-arena)  
**Base Model (Iteration 1):** `Qwen/Qwen3.5-4B` (config-driven to scale to `≤9B` on event day)  
**Current Status:** **Iteration 1 Complete (All Phases 0–7 Verified — \$32.00 / \$60.00 Total GPU Spend)**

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

### Phase 5 — Track A3: Architecture-Aligned Pruned Speed-Reader (`24L`)
- [x] Exhaustively profile hybrid layer/block importance on held-out validation
- [x] Prune architecture-aligned blocks (`32L → 24L`, `3.31B` text params) and verify immediate native vanilla `vLLM` loading with zero custom code
- [x] Run knowledge-distillation healing and benchmark Accuracy × Latency Pareto trade-off: **`0.7631` overall SOB (`0.7962` text — beats full 32L `A0-sys1`!) at `213 ms` short (`-45%` vs `A0`) and `3.15 s` @128K (`7.8 s` @245K)**
- [x] Benchmark ngram speculative decoding on minified JSON (verified native compatibility; measured overhead vs. short minified decode length)

### Phase 6 — Track B: "Jev-for-Extraction" Hybrid Prototype (`B1`)
- [x] Build static schema-to-lane router (0-token presence/enum head, 0-token verbatim span-pointer head, selective autoregressive fallback)
- [x] Train lightweight `13.7M`-param parallel readout heads atop frozen `A2` strictly on de-leaked training data
- [x] Serve behind an OpenAI-compatible `/v1/chat/completions` wrapper (streaming & non-streaming) with verified KV-cache continuation parity
- [x] Evaluate **B1** on Full 5,324-row Official SOB: **`0.8002`** overall (`0.8267` text, `0.5809` image, `98.94%` JSON pass), resolving **`1,071 / 5,324` (`20.1%` overall / `21.4%` text)** full documents in **0 decode tokens** at **`108.2 ms`** short E2E (`2.21 ms` heads)

### Phase 7 — Final Consolidation, Private Release & Public Hybrid HF Space
- [x] Consolidate apples-to-apples Full 5,324-row SOB + 256K Latency benchmarks & 28 zero-leakage curated held-out diffs across `A0`, `A1`, `A2`, `A3`, and `B1`
- [x] Upload Track A (`A2`, `A3`) and Track B (`B1`) checkpoints to **private** Hugging Face repositories (programmatically audited `private=True`)
- [x] Smoke-test fresh pull of private Track A checkpoints into vanilla `vLLM` with zero local cache and zero custom kwargs (`100%` JSON / Draft7 / Token-1 `{`, `0%` `<think>`)
- [x] Deploy scale-to-zero Live Arena backend (`\$0` idle GPU when paused) and publish [**Public Hybrid Hugging Face Space (`sys1-extraction-arena`)**](https://huggingface.co/spaces/curieous/sys1-extraction-arena) (`RUNNING`, both tabs end-to-end verified)

---

## Next Up (Event Day — Dec 13, 2026)
- [ ] Scale the verified Iteration 1 recipe to `≤9B` (`Qwen3.5-9B`) with event-day compute credits and compare `4B` vs. `9B` on the live leaderboard
- [ ] Open-source full training pipelines, recipes, and checkpoints after the competition concludes
