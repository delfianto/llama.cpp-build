# AGENTS.md — Personal llama.cpp Build

This repository is a personal Arch Linux packaging and patch-maintenance repo for
llama.cpp. It is not a fork with its own branch history: upstream `master` is tracked
directly, and a flat series of local patches is applied on top during `makepkg`.

The goal is a **fast, feature-rich personal build that stays correct**. Performance
patches and experimental model/feature patches are welcome, but correctness,
provenance, and reproducible validation are hard requirements. Do not treat a
successful compile as sufficient evidence.

## Target machine and environment

- CPU: AMD Ryzen 9 9950X (Zen 5), AVX-512 / VBMI / VNNI / BF16.
- GPU: NVIDIA RTX 4080 (16 GB, SM 89) and RTX 3060 (12 GB, SM 86), Arch Linux.
- The build also emits SM 120 code for newer NVIDIA GPUs.
- Packages conflict with the distro packages `ggml`, `ggml-cuda`, `ggml-vulkan`,
  and `llama-cpp`.
- The workstation may be serving live long-running workloads on either GPU. Inspect
  `nvidia-smi`, `ps`, and free VRAM before any GPU test.

## Non-negotiable rules

1. **Correctness is the gate.** Every patch addition, rebase, or build change must
   preserve correctness on the prior workloads. Performance patches must be
   validated with interleaved comparisons, not only a single lucky run.
2. **Do not disturb the live environment without explicit permission.** Do not
   install packages, restart servers, kill model jobs, change GPU clocks/power
   limits, reset GPUs, or delete evidence/core dumps unless the user asks. Building
   packages under `arch/pkg/` is safe; installing them is a separate decision.
3. **Never silently drop a patch, hunk, or local fix to make a rebase succeed.**
   Resolve the conflict, adapt the local fix with an explanation, or retire a patch
   only when it is genuinely upstream/obsolete and document that in
   `arch/patches/README.md`.
4. **Every patch needs provenance and a reason.** Record the upstream PR/fork and
   revision, what it changes, local fixes carried on top, and what was tested.
   `arch/patches/README.md` is the patch ledger; keep it accurate.
5. **Evidence over claims.** Report the exact revision, commands, test scope, and
   results. If a test was skipped or a build tree was not cleaned, say so. Keep the
   distinction between `just verify` (metadata only), CPU CTest, GPU backend tests,
   and real-model replay explicit.
6. **Keep licenses intact.** See `NOTICE.md`. FlashAlign is AGPL-3.0-only;
   `feat-qwen4-loop-mtp.patch` contains Apache-2.0 loop additions; everything else
   is MIT/upstream diffs. Do not relicense or strip notices.

## Repository layout

| Path | Purpose |
| --- | --- |
| `justfile` | Fetch, build, install, list, verify, clean commands |
| `arch/PKGBUILD` | Split-package recipe; authoritative `_patches` order and `_patch_sums` |
| `arch/build-config.sh` | CMake profile for Zen 5 + CUDA + Vulkan |
| `arch/.SRCINFO` | Generated package metadata; update with `just srcinfo` |
| `arch/patches/*.patch` | Flat patch series (no symlinks; `makepkg` requires flat names) |
| `arch/patches/README.md` | Patch provenance, rebase notes, audits, validation results |
| `arch/tests/cuda-ldmatrix.cpp` | Deterministic CUDA shape probe for Gemma 4 12B kernels |
| `arch/tests/gemma-cache-replay.py` | Synthetic Gemma 4 prompt-cache replay client |
| `README.md` | User-facing build/install/usage documentation |
| `NOTICE.md` | Per-file license map and redistribution notes |
| `arch/src/` | Gitignored source mirror, build tree, investigation artifacts |
| `arch/pkg/` | Gitignored finished `.pkg.tar.zst` packages |
| `.agents/skills/` | Agent skills for repeatable maintenance workflows (SKILL.md + bundled scripts) |

`arch/src/investigate-*` may contain valuable evidence (core-dump analyses, logs,
patched test builds, offline fixtures). Treat it as scratch/evidence, do not delete
it casually, and note that it is not tracked by Git.

## Current state snapshot (2026-12-31)

This is a snapshot, not a permanent contract. Verify current state before acting.

- Upstream baseline: `7d9b57b782f3a37bbbae382aa725c459ff0b5705` (`7d9b57b`).
- Current package version: `1798725690.7d9b57b-1` in `arch/PKGBUILD` / `.SRCINFO`.
- Patch series: **38 patches**, applied in the order in `arch/PKGBUILD`:
  - 2 feature/local patches: `feat-flashalign-91ac473.patch`,
    `feat-qwen4-loop-mtp.patch`
  - 10 correctness fixes: `fix-34213`, `fix-34228`, `fix-34319`, `fix-31621`,
    `fix-34123`, `fix-31483`, `fix-31161`, `fix-25592`, `fix-36388`, `fix-31845`
  - 9 model/driver patches: `model-32766-dory2.patch`,
    `model-32766-dory2-vulkan.patch`, `model-29823-ouro`, `model-34289-deepseek-vl2-tiny`,
    `model-36004-olmicro`, `model-32200-raon1-nano`, `model-32588-sensenova-loop`,
    `model-33298-bailingmoe2-loop`, `model-33432-olala`
  - 17 performance patches: `perf-35868`, `perf-34808`, `perf-34075`, `perf-33767`,
    `perf-34444`, `perf-33331`, `perf-30036`, `perf-35985`, `perf-35550`,
    `perf-34493`, `perf-34926`, `perf-35948`, `perf-35006`, `perf-29397`,
    `perf-34607`, `perf-34724`, `perf-31802`
- Last full validation on `7d9b57b`: 38/38 patches applied cleanly from a clean
  checkout; replayed Git tree hash matched package build source
  (`9800139c4387604e18f997d816d23318f2a0bbba`); split packages built; `just verify`
  passed; CTest 74/74 (CPU test build); `gguf-py` 17/17; offline server tests 14/14;
  package smoke passed on both GPUs (CUDA probe hash-identical + Compute Sanitizer
  clean, `GATED_DELTA_NET` CUDA0 13/13 and Vulkan0 20/20, completion output identical
  on CPU/CUDA0/Vulkan0).
- Built packages live in `arch/pkg/` and may **not** have been installed. Check the
  installed binary version before assuming a running server uses this build.
- Changes in the working tree may be uncommitted. Inspect `git status`/`git diff`
  before editing or committing; do not commit unless the user asks.

## Build system

`arch/build-config.sh` is the source of truth for the package build profile:
Release, GCC `-O3 -march=znver5 -mtune=znver5 -mprefer-vector-width=512`,
AVX-512/VBMI/VNNI/BF16, OpenMP, LTO, shared libraries, dynamic backends in
`/usr/lib/ggml`, CUDA architectures `86-real;89-real;120`, CUDA graphs, all Flash
Attention quant combinations, NCCL, Vulkan, server/tools/mtmd, and OpenSSL. RPC,
BLAS, tests, examples, and the app are off for the release package. The package
finally produces four split packages: `ggml-git`, `ggml-cuda-git`,
`ggml-vulkan-git`, `llama.cpp-git`.

Commands from the repository root:

```sh
just fetch                 # update shallow upstream mirror in arch/src/llama.cpp-git
just verify                # syntax/justfmt/SRCINFO/whitespace only; does not compile
just pkg build             # fetch upstream, then build all split packages
just pkg build all         # explicit equivalent
just list                  # show expected package names and whether built
just srcinfo               # regenerate arch/.SRCINFO
just build [target]        # alias for just pkg build
just install [target]      # build/fetch, then sudo pacman -U selected packages
just clean                 # remove build tree, staging, and arch/pkg archives
```

`target` (`all`, `ggml`/`cpu`, `cuda`, `vulkan`, `llama`) only selects which
already-built packages `install` uses; every build produces all four packages. Use
`BUILD_JOBS=8 just pkg build` if 16 parallel CUDA compilations pressure the host.

**Important:** `just pkg` / `just build` runs `just fetch` first, which moves the
shared shallow mirror to the latest upstream `master`. That is wrong when you need
to test or rebuild a pinned revision without moving the shared checkout. For a
pinned experiment, clone/check out the exact commit in an isolated directory and
build there (separate CMake build directory or a scratch copy of the recipe with
`SRCDEST`/`BUILDDIR`/`PKGDEST` pointed at the pinned source). Do not move
`arch/src/llama.cpp-git` under a test that is trying to hold one variable fixed.

The release package build takes ~15–20 minutes for a clean CUDA compile. Prefer
incremental builds while iterating on a single patch, then do one full package build
and fresh-tree replay for the final state.

## Patch series maintenance

### Ordering and metadata

`arch/PKGBUILD` has two parallel arrays: `_patches` and `_patch_sums`. `prepare()`
verifies every SHA-256 checksum against `arch/patches/<name>` and applies each patch
with `git apply --index` from `$startdir/patches/`. `makepkg` cannot follow
symlinks, so all patches must be real files in `arch/patches/`.

When changing a patch or the series:

1. Update the patch file(s) in `arch/patches/`.
2. Update `_patches` order and matching `_patch_sums` in `arch/PKGBUILD` (one
   checksum per patch, same order).
3. Record provenance, conflict resolution, and validation in
   `arch/patches/README.md`; update `NOTICE.md` if licensing/provenance changes.
4. Run `just srcinfo` after `pkgver`/metadata changes.
5. Run `just verify`.
6. Repro the series from a clean checkout and compare the resulting tree to the
   package build source.
7. Run the validation levels below before reporting done.

Check checksums independently without waiting for a full build:

```sh
# Verify every _patch_sums entry matches arch/patches/<_patches[i]>
bash -euo pipefail -c '
mapfile -t patches < <(sed -n "/^_patches=(/,/^)/p" arch/PKGBUILD | sed "1d;\$d" | awk "{print \$1}")
mapfile -t sums < <(sed -n "/^_patch_sums=(/,/^)/p" arch/PKGBUILD | sed "1d;\$d" | tr -d "'\'' ")
for i in "${!patches[@]}"; do
  printf "%s  %s\n" "${sums[$i]}" "arch/patches/${patches[$i]}" | sha256sum -c --quiet -
done'
```

Clean-series replay check against the package build source:

```sh
rm -rf /tmp/opencode/patch-replay
git clone --shared arch/src/llama.cpp-git /tmp/opencode/patch-replay
git -C /tmp/opencode/patch-replay checkout <upstream-commit>
# apply each patch in _patches order with: git -C /tmp/opencode/patch-replay apply --index <patch>
git -C /tmp/opencode/patch-replay write-tree
git -C arch/src/build/llama.cpp-git/src/llama.cpp-git write-tree
```

The two tree hashes should match. Ignore gitignored/generated test artifacts such
as `models/ggml-vocabs` and `.pytest_cache` when diffing worktrees.

### Provenance and naming

Use descriptive names (`fix-<issue/PR>-<topic>.patch`, `perf-<PR>-<topic>.patch`,
`model-<PR>-<name>.patch`, `feat-<name>-<rev>.patch`). Keep each patch focused.
Do not squash unrelated fixes into a performance patch. If upstream merges a
patch (`shared-draft-buffers`, `responses-tool-completion`, `#34310`,
`fix-34469`, etc. have been retired before), remove it from the series and say so
in the README instead of carrying a duplicate.

### Local fixes that must survive rebases

The performance/model patches are not verbatim upstream diffs. Preserve these
known local fixes and re-check them on every rebase:

- `perf-35868`: gate `F8_E4M3` out of `vec_inplace` below Ada (`sm_89`); otherwise
  RTX 3060 decode regresses heavily.
- `perf-34607`: loop `j < ncols1` and guard `!bias_indexed` so `#35868` with
  `ncols2 > 1` does not read wrong mask rows.
- `perf-31802`: guard `nstages==2` for dense `DKQ=512, ncols1>=2`; drop duplicate
  `cp_async_ca_8`; exclude `bias_indexed` in `fused_q_applies()` (fixed illegal
  memory access); keep the shared route policy (`f8_e4m3` fused on Ada+ only,
  unfused MMA on prefill `Q->ne[1] > 8`, `DKQ=128 q4_0` decode on `fattn-vec`).
- `perf-35948`: both `ldmatrix` calls use `tile_V_cur`; preserve the folded hunk
  fix.
- `perf-35006`: `amax == 0` guard in `norm.cu`; obsolete `D2S6` branch removed.
- `perf-34493`: condition rebased to `!vec_inplace` (was `!quantized`).
- `model-32766-dory2`: preserve upstream BF16 GDN prologue and
  `ssm_householder_count`; keep the extra QKV-offset argument in GDN tests and pass
  the independent key width after it.
- `model-32766-dory2-vulkan`: push constants must fit the 128-byte
  `static_assert`; derive value width from dispatch Z / columns per workgroup.
  Do not restore the old extra push-constant fields.
- `model-33432-olala`: keep HY V4 Next DFly and OLALA tensor-map entries distinct.
- `model-32588-sensenova-loop`: anchor the shared graph implementation to
  `llama_model_qwen35`; shorter context also matches `Qwen3Next` and breaks compile.
- `feat-flashalign-91ac473`: pass the prompt-cache context size (`4096` in the test);
  compute the projection test graph through the dynamically loaded CPU backend;
  keep the extended allow-list and per-profile adapter lifetime semantics.
- `fix-31845-gguf-roundtrip`: C++ writer serializes four tensor dimensions; tests
  normalize data to 4D while retaining exact byte/value comparisons.
- `fix-36388-cuda-ldmatrix`: keep explicit `.shared` 32-bit addresses via
  `__cvta_generic_to_shared` for the eight inline-PTX `ldmatrix` loads.

If a rebase changes any of these, re-validate the affected kernel/op; do not just
trust context matching.

### Adding performance or experimental patches

Trial first in an isolated source tree. Keep the package series clean until the
trial demonstrates a local win or fixes a reproducible correctness bug.

- Build baseline and candidate from the **same upstream revision** and same build
  flags.
- Benchmark with interleaved A/B/B/A runs on identical model, quant, KV type,
  context depth, offload/placement, ubatch, and flags. Record prompt-processing and
  token-generation rates, VRAM, accepted drafts, prompt-cache behavior, and output
  determinism/sampling differences.
- Favor changes that help this machine's real workloads: Gemma 4 (12B/26B/A4B,
  E2B/E4B), Qwen3.5/3.8/4 MoE and loop variants, long-context quantized-KV decode,
  dual-GPU RTX 4080 + RTX 3060 layer split, multimodal/projector cache reuse,
  MTP/DFlash, and Zen 5 CPU offload.
- Run backend op tests and Compute Sanitizer for new CUDA kernels. Check both
  SM 86 and SM 89 behavior; avoid Ada-only assumptions on Turing/Ampere.
- Give risky features an opt-out/control path where available (for example
  `GGML_CUDA_FATTN_MMA_FUSED=0`/route switches, `LLAMA_SHARE_COMPUTE_BUFFERS=0`,
  `QWEN4_LOOP_ADAPTER`/`QWEN4_ANTI_SPIRAL` env controls).
- Upstream `arch/patches/README.md` contains deferred candidates and rejected
  trials. Do not add them blindly; check whether the issue/PR is still open and
  whether newer upstream code already supersedes it.

## Validation playbook

Use the strongest practical level for the change. For a full refresh/rebase or
package release, run all of them. Report exactly what was run and the revision.

### 1. Metadata and patch integrity

- `just verify`.
- Checksums match `_patch_sums`; patch count/order matches README.
- Clean replay of all patches on the upstream revision produces the same Git tree
  as the package build source.
- `just list` shows all four packages built.

### 2. CPU CTest suite

The test build is a separate CMake tree with `LLAMA_BUILD_TESTS=ON` (CPU-only is
enough for this suite: `GGML_CUDA=OFF`, `GGML_VULKAN=OFF`, `GGML_LTO=OFF`).

```sh
cmake -S <patched-source> -B <test-build> -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_LTO=OFF -DGGML_NATIVE=OFF
cmake --build <test-build> --parallel 16
ctest --test-dir <test-build> --output-on-failure
```

Expected on `7d9b57b`: 74/74 pass. This suite includes FlashAlign output/ownership,
backend-ops groups, grammar/parser, server-component, and model-data tests, but it
does not exercise the CUDA or Vulkan kernels.

### 3. GGUF Python tests

Run from the patched source checkout. The three CLI round-trip tests skip unless
`LLAMA_TEST_QUANTIZE_BIN` points at a real `llama-quantize` binary; skipped tests
are not a pass for those cases.

```sh
cd <patched-source>/gguf-py
LLAMA_TEST_QUANTIZE_BIN=<build>/bin/llama-quantize \
  python3 -m pytest tests -q
# Expected: 17 passed
```

### 4. Offline server tests

Hugging Face downloads are rate-limited. Reuse the local fixture cache and Python
venv from the investigation directory if present
(`arch/src/investigate-408507/fixtures`, `servervenv`) and set:

- `LLAMA_CACHE=<fixtures>`
- `LLAMA_SERVER_BIN_PATH=<build>/bin/llama-server`
- `PATH=<servervenv>/bin:$PATH`
- unique `PORT` and `LLAMA_SERVER_TEST_PORT_BASE`

Server presets need their fixture GGUF files and `tmp/` copies (for example
`stories15M-q4_0.gguf`, `moe_shakespeare15M.gguf`) available offline. Targeted
groups used on `7d9b57b`:

- `unit/test_cache_disk.py` — 11 tests
- `unit/test_cache_reuse_mtmd.py` — 2 tests with the projector loaded
- `unit/test_speculative.py::test_mtp_repeated_request_is_identical` — 1 test

Preload presets offline in the test runner (override `ServerPreset.load_all`) if
network access is unavailable. Expected total: 14 passed. Do not report a skip as
a pass.

### 5. Package smoke tests (GPU coverage)

Build/extract the four split packages into a temporary root and run binaries with
the extracted libraries without installing. The existing untracked harness
`arch/src/investigate-408507/pkg-smoke` shows the full pattern; it uses `bwrap` to
bind the extracted `/usr/lib/ggml` over the system path and `LD_LIBRARY_PATH`
pointing at the extracted libs.

Coverage expected for a package release:

- `llama-server --version` reports the expected commit and build.
- `llama-server --list-devices` shows CUDA and Vulkan devices.
- Compile `arch/tests/cuda-ldmatrix.cpp` against the extracted headers/libs and run
  it on each GPU:
  - `CUDA_VISIBLE_DEVICES=<GPU UUID> GGML_CUDA_DISABLE_GRAPHS=1`
  - Run 1000 iterations per case, then `compute-sanitizer --tool memcheck
    --error-exitcode 44` for 2 iterations, and `cmp` the two output files.
  - Probe cases: `n in {16,55,128,4,1}`, `depth in {256,512,0}` — 15 cases:
    Q4_0 KV Flash Attention for depths 256/512 and a 3840×15360 Q4_K projection.
  - Gotcha: the probe opens output files with `"wbx"` and fails if the output path
    already exists; delete old `.bin` files first.
- `test-backend-ops` (`GATED_DELTA_NET` filtered with `-o GATED_DELTA_NET -p
  "key_size=|offset_qkv="`) on `CUDA0` and `Vulkan0`:
  - CUDA0 reports **13/13** passed (unsupported CUDA shapes are not counted);
    Vulkan0 reports **20/20**. Do not assert a fixed `20/20` for both.
- `llama-completion` with `tests/stories15M-q4_0.gguf` on `--device none`,
  `CUDA0`, and `Vulkan0`; compare outputs for identical text.
- If the package is a pinned crash-fix candidate, also run the targeted replay in
  section "Crash investigation".

### 6. GPU safety while testing

- Check `nvidia-smi` and running `llama-server` processes first. Never start a
  full-model replay or memory-heavy test on a card that is serving a live job with
  insufficient free VRAM. The partial replay helper waits for at least ~5.5 GB free
  on the chosen card.
- Use `CUDA_VISIBLE_DEVICES=<UUID>` to pin each test to a specific GPU.
- Confirm graphics and memory clock offsets are zero before and after tests. Do not
  change clocks, power limits, or GPU reset state as a "test".
- Keep test server ports/instances separate from the live service and clean up
  killed test workers. `ulimit -c 0` avoids filling disk with crash dumps during
  deliberate stress tests.
- Do not run `just clean` while you still need package rollback artifacts or
  investigation logs.

## Upstream refresh and rebase playbook

1. `just fetch` and record the new upstream HEAD (`git -C arch/src/llama.cpp-git
   log -1 --format='%H %s'`).
2. Work in an isolated checkout of that commit. Apply the existing 38-patch series
   in `_patches` order with `git apply --index`, stopping at each conflict.
3. Resolve conflicts preserving local intent and upstream's new fields/arguments.
   Re-read the patch before/after diff; do not accept a semantic drop just because
   `git apply` succeeded. Check file placement when similar classes exist (for
   example SenseNova vs Qwen3Next/Qwen3.5).
4. Update patch files and recompute `_patch_sums`. If a patch is now upstream,
   remove it and note the retirement; if an upstream fix replaces a local fix,
   verify the replacement covers the local regression before dropping anything.
5. Update `arch/PKGBUILD` `pkgver`/`pkgrel` as appropriate; run `just srcinfo`.
6. Run clean replay, `just verify`, full build, CTest, GGUF Python, offline server,
   and package smoke. Update the validation section in `arch/patches/README.md` with
   the new baseline, date, and exact results.
7. Report: upstream revision, patch rebase/conflict summary, packages built, tests
   run, and anything left unverified. Leave the live workload/install untouched
   unless the user asks to roll it out.

Known rebase traps encountered on `7d9b57b` (check `arch/patches/README.md` top
table for current details):

- Dory2 GDN tests changed signature with upstream QKV offset argument; pass the new
  bool and keep the independent key width after it.
- Dory2 Vulkan push-constant limit is exactly 128 bytes; preserve BF16 dispatch and
  all three offsets while deriving value width from dispatch dimensions.
- OLALA and HY V4 Next DFly tensor maps must remain separate entries.
- SenseNova graph code must anchor to `llama_model_qwen35`, not `Qwen3Next`.
- FlashAlign tests need the prompt-cache context size and dynamic CPU backend load.
- GGUF writer now emits four dimensions; fix Python test expectations rather than
  loosening byte/value comparisons.
- `fix-31845` and `fix-36388` are local patches; re-check whether upstream has
  since absorbed them and retire them if it has.

## Crash investigation context (Gemma 4 12B Heretic / RTX 4080)

This is the reason `fix-36388-cuda-ldmatrix.patch` is in the series. Do not lose
the evidence or overclaim a root cause.

- On 2026-12-31 a `llama-server` worker (Gemma 4 12B Heretic Q4_K_M + BF16 mmproj,
  PID 408507) hit an NVIDIA Xid 13 (out-of-range address), CUDA illegal memory
  access, and aborted in `ggml_cuda_mul_mat_q_few` on the RTX 4080 after ~33k tasks.
- A second crash at 21:07 hit the same card with identical NVIDIA error registers
  while surfacing in RMSNorm with 55 tokens. Kernel-level attribution from
  `cudaGetLastError()` can reflect an earlier asynchronous error, so the named
  kernel is not proof of the culprit.
- The 4080 had active +150 MHz core / +1500 MHz memory offsets at the first crash.
  The offsets are now zero; pass a VRAM memtest does not exercise the shared-memory
  `ldmatrix` instruction path involved in the upstream report. Keep offsets at zero.
- Upstream issue [#36037](https://github.com/ggml-org/llama.cpp/issues/36037) reports
  matching error values. PR [#36388](https://github.com/ggml-org/llama.cpp/pull/36388)
  (`e75546374b5f`) changes inline-PTX `ldmatrix` loads in
  `ggml/src/ggml-cuda/mma.cuh` to explicit 32-bit shared-memory addresses via
  `__cvta_generic_to_shared`; that is our `fix-36388-cuda-ldmatrix.patch`.
- Evidence so far: unmodified vs patched builds at `52df7c2` produced byte-identical
  outputs across all 15 tensor cases; both builds passed Compute Sanitizer and a
  120,000-operation Flash Attention stress run at zero offsets; an unpatched 4080
  completed 512 synthetic chat requests after the clock reset; `7d9b57b` packages
  pass the probe + sanitizer on both GPUs. This is a mitigation candidate, not a
  proven fix — the original failure is intermittent and hardware/driver causes
  remain possible.
- Artifacts: original core dump still accessible via `coredumpctl debug 408507`;
  investigation logs/builds under `arch/src/investigate-408507/`. Do not delete
  these unless asked.
- `arch/tests/cuda-ldmatrix.cpp`: standalone synthetic probe for the observed
  shapes; writes raw FP32 output bytes for exact comparison and asserts finite,
  nonzero norms.
- `arch/tests/gemma-cache-replay.py`: requires a fresh dedicated server with the
  Gemma 4 model/projector (flags in `arch/patches/README.md`), cycles 421/405/575/444
  prompt tokens incl. BOS for 512 requests, and checks the expected one-token cache
  reuse pattern. It was designed to reproduce request/cache state without the live
  server; keep model/projector paths and temp ports isolated from production.

## Agent skills

Repeatable workflows are packaged as skills under `.agents/skills/` (used by codex,
antigravity, pi, and opencode). Load the matching skill before doing the work:

| Skill | Use for |
| --- | --- |
| `upstream-rebase` | Syncing the patch series to a new upstream commit, resolving conflicts, preserving local fixes, retiring mainlined patches, updating `_patch_sums`/`.SRCINFO`/ledger/docs. Bundled scripts: `check-patch-sums.sh`, `replay-patch-series.sh`. |
| `validate-patch-series` | Metadata checks, clean replay hash match, CPU CTest, gguf-py, offline server tests, extracted-package GPU smoke tests, and exact reporting rules. |
| `optimized-build` | Split-package builds (latest vs pinned), incremental CMake iteration, GPU/live-env safety checks, `BUILD_JOBS`, flag-change discipline. |
| `perf-and-model-hunting` | Finding/trialing upstream perf patches (interleaved A/B/B/A, SM86/SM89 correctness gates, accept/reject bar) and triaging HF models (upstream support check, converter-only alias vs C++ patch). Bundled script: `triage-hf-model.sh`. |

Scripts compute the repo root from `git rev-parse --show-toplevel`; run them from anywhere
inside the repo. Keep skill instructions and scripts updated when repo paths or expected
test counts change.

## Working style for agents

- Be concrete and technical. Start by checking `git status`, `arch/PKGBUILD`, and
  `arch/patches/README.md`; do not assume the repo is at the snapshot above.
- Prefer small, staged changes with validation at each step. Keep live workloads
  running; use spare GPU capacity or the idle card and ask before anything invasive.
- When editing docs, update both `README.md` (user-facing) and
  `arch/patches/README.md` (patch ledger) when relevant.
- Never invent benchmark numbers or test results. If a tool/command fails, record
  the actual failure and fix the harness rather than hiding it.
- Finish with a clear summary: what changed, what was built/tested, exact results,
  what was left uninstalled/untested, and any risks.
