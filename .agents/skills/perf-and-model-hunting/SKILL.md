---
name: perf-and-model-hunting
description: "Use when looking for new performance patches or new model support to add to this llama.cpp build. Perf: triage upstream PRs/commits and watchlists, trial patches in an isolated tree, run interleaved A/B/B/A benchmarks and GPU correctness gates, integrate or reject with evidence. Models: check whether upstream supports a Hugging Face model, classify converter-only alias vs new C++ architecture vs backend work, and check local feasibility. Trigger phrases: find performance patches, try this PR, add model support, does upstream support model X, benchmark a patch, hunt for wins."
---

# Hunting for performance patches and model support

Read `AGENTS.md` first. Evidence over claims; never invent numbers; never disturb the
live environment or busy GPUs. Update `arch/patches/README.md` with every trial outcome
(accepted, deferred, rejected) so future agents don't repeat work.

## Part A — Performance (and correctness-fix) patch hunting

### A1. Discovery

Sources, in order:
1. Upstream `master` commits since the current pin for perf/model fixes that aren't in
   the series yet (read commit messages, check `src/ggml-cuda`, `src/ggml-cpu`,
   `conversion/`, model files).
2. Open/updated PRs on `ggml-org/llama.cpp` matching this machine's workloads:
   - Gemma 4 family (12B/26B/A4B, E2B/E4B), Qwen3.5/3.8/4 MoE + loop variants;
   - long-context quantized-KV decode (q4_0/q8_0/f8_e4m3), sparse/QSA attention;
   - dual-GPU RTX 4080 + RTX 3060 layer split, MTP/DFlash, multimodal/projector cache
     reuse;
   - Zen 5 CPU offload/AVX-512 kernels (Q4_K, Q8_0/Q4_0, IQ2/IQ3, FP4, CPU FA).
   Query the GitHub API or `gh pr list`; check PR state (open, mergeable/conflicting,
   last update, author evidence) and whether it is already in the ledger's
   "Open upstream candidates" / "Watch list" / community-builds sections.
3. The ledger's "Open upstream candidates" and "Watch list" sections: revalidate stale
   entries (PR still open? diff still applies to current pin? issue still real?).

Quick apply check against the current patched tree before investing:

```sh
git -C <trial-worktree> apply --check arch/patches/<candidate>.patch   # individual check
```

Use the patch diff against the **same** baseline commit as the existing series so you can
tell whether a conflict is real or caused by another patch. Record overlaps with existing
patches (e.g. `#35868` vs `#31802` vs `#34607` all touch `fattn-vec`/MMA routing).

### A2. Trial protocol (isolated, reproducible)

1. Create a scratch checkout at the current upstream pin + full series
   (`.agents/skills/upstream-rebase/scripts/replay-patch-series.sh` leaves the worktree
   when it fails; otherwise make one manually and apply `_patches` in order).
2. Build **baseline** and **candidate** from the same revision, same flags
   (`arch/build-config.sh`), same model/quant/KV type/context depth/offload/placement/
   ubatch/flags. Prefer two build dirs from the same source tree with only the candidate
   patch differing, or baseline and candidate isolated checkouts matching the same recipe.
3. Correctness first:
   - CPU CTest for anything touching shared/CPU code; backend op tests for kernels:
     `test-backend-ops test -b CUDA0 -o <OP> ...` on both SM 86 (3060) and SM 89 (4080),
     plus `Vulkan0` if Vulkan shaders/code touched;
   - `compute-sanitizer --tool memcheck` on CUDA kernel paths (e.g. via
     `arch/tests/cuda-ldmatrix.cpp` / stress helper under `arch/src/investigate-408507/`);
   - `test-llama-archs -a <arch>` for model changes;
   - check both cards' behavior; don't let an Ada-only assumption break SM86.
4. Performance: interleaved **A/B/B/A** runs, several repeats, identical model hash,
   quant, KV type, depth, flags, and GPU UUID pinning (`CUDA_VISIBLE_DEVICES=<UUID>`).
   Record for every run: pp rate, tg rate, VRAM peak, host RAM, accepted drafts (MTP/
   DFlash), prompt-cache behavior, output determinism/sampling check. Check GPU is idle
   and not serving a live job before starting.
5. Provide opt-out/control path where the patch supports one (env switches like
   `GGML_CUDA_FATTN_MMA_FUSED=0`, `GGML_CUDA_FATTN_MMA_FUSED_F8=0`,
   `LLAMA_SHARE_COMPUTE_BUFFERS=0`, `QWEN4_LOOP_ADAPTER`, etc.) and confirm dispatch
   actually takes the patched code path.
6. Regression handling: if the candidate helps one workload and regresses another by a
   meaningful margin, add a gated local fix (like the pre-Ada `F8_E4M3` gate in
   `perf-35868` or `nstages==2` guard in `perf-31802`) and re-test both; otherwise reject
   and record the measured numbers in the ledger.

### A3. Integration bar (accept or reject)

Accept into the series only when:
- it shows a meaningful, reproducible local win on this machine's real workloads, or fixes
  a reproducible correctness bug;
- correctness gates pass on SM86/SM89 (and Vulkan/CPU if touched);
- provenance is recorded: PR/fork URL + commit tip, what it changes, local fixes carried,
  what was tested (README ledger entries follow existing `perf-*`/`fix-*` table style);
- `NOTICE.md` is updated if license/provenance changes;
- patch named `perf-<PR>-<topic>.patch` / `fix-<PR>-<topic>.patch`, focused scope;
- `_patches`/`_patch_sums` updated, `just verify` passes, replay hash matches package
  build source, and final validation per `validate-patch-series`.

Rejected or deferred trials stay documented in `arch/patches/README.md` with the measured
reason (never delete the evidence; never claim a win you didn't measure).

## Part B — Model support triage and adding a model family

### B1. Question: does upstream support model X already?

1. Run the triage script (fetches HF `config.json`, extracts architectures / model_type /
   text+vision configs / layer_types / special keys, greps upstream converter + runtime):

   ```sh
   .agents/skills/perf-and-model-hunting/scripts/triage-hf-model.sh <org/model-id> [llama-src-or-bare-mirror]
   ```

   Default source is the current package build source
   (`arch/src/build/llama.cpp-git/src/llama.cpp-git`) or the bare mirror if absent.
2. Check upstream PRs/issues/commits on GitHub for the model names (`Agnes`, `Agnes-AI`,
   `agnes_moe`); search open PRs and recently merged commits.
3. On HF, check the model repo card/metadata: pipeline tag, license, `auto_map` custom code,
   official serving plugin (e.g. `vllm_plugin/`), and community GGUF repos (they often
   include a minimal converter or llama.cpp patch and report whether C++ runtime changes
   were required).
4. Check the local pin too (`7d9b57b` etc.) — upstream master may be 6 commits ahead only;
   if a mapping exists locally, note it.

### B2. Classify and act

| Case | Action |
| --- | --- |
| Upstream already supports it | Nothing to add; verify conversion/loading with the local build if asked. |
| Converter-only alias | Add a patch to `conversion/__init__.py` + `conversion/<family>.py` mapping new class names and layer-type aliases onto an existing arch (e.g. Agnes `AgnesMoeForConditionalGeneration` + `agnes_delta_attention`/`agnes_global_attention` → `qwen4exp`, no C++ change). Record as a converter patch in the ledger; no CUDA build changes needed but include in replay/checksum/validation. |
| Needs new C++ architecture support | Port the upstream/fork PR (patch named `model-<PR>-<topic>.patch`), check licensing (update NOTICE if e.g. Apache/AGPL bits), run `test-llama-archs -a <arch>` on CPU/CUDA0/CUDA1/Vulkan if available, include in series metadata + ledger + full validation. |
| Needs new kernels/backend work | Separate effort; measure feasibility on this 16 GB + 12 GB pair and report before adding large patches. |

Practical feasibility notes for this machine:
- Split-package GPU VRAM budget: 4080 16 GB + 3060 12 GB; large MoE/VLM BF16 weights may
  need quantized community GGUF (e.g. Q4_K_M/IQ4_XS) and CPU-resident embedding tables
  (`-ot "<tensor>=CPU"`), matching the Qwen4Exp/PLE pattern.
- Check the model license (`LICENSE`, `NOTICE.md`) and record provenance.
- Model patch files must still be real files in `arch/patches/`, flat names, SHA-256 in
  `_patch_sums`, order in `_patches`, documented in `arch/patches/README.md`.

### B3. Report to the user

State clearly: upstream support status (with evidence: source hits, PR/issue search,
commit diff), what kind of patch is needed (converter-only vs C++ runtime), whether a
community GGUF/patch exists, and the exact patches added if requested. Never blur
"community conversion works with converter alias" into "upstream supports it".
