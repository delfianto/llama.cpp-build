---
name: validate-patch-series
description: "Use when proving a patch series, rebase, or build change is correct on this repo. Runs and interprets the metadata check, clean patch replay, CPU CTest suite, gguf-py pytest suite, offline llama-server tests, and extracted-package GPU smoke tests, with exact pass criteria and reporting rules. Trigger phrases: run correctness tests, validate levels, run ctest, run package smoke, test the build, verify results."
---

# Validate the patch series / build (correctness gate)

Use after any patch addition, rebase, or build-config change. Run all levels for a full
refresh/package release; for a focused patch experiment run the affected levels plus CPU
CTest and report honestly what was not run.

Read `AGENTS.md` first (target machine, GPU safety, non-negotiables). Never disturb live
servers or kill jobs. Check `nvidia-smi`, `ps`, and free VRAM before any GPU test; pin
tests with `CUDA_VISIBLE_DEVICES=<UUID>`. Confirm GPU clock offsets are zero and leave
them zero. `ulimit -c 0` in stress loops. Don't delete evidence.

## Level 1 — metadata and patch integrity (fast, always)

```sh
just verify
.agents/skills/upstream-rebase/scripts/check-patch-sums.sh
```

Then clean replay against the pinned upstream commit:

```sh
.agents/skills/upstream-rebase/scripts/replay-patch-series.sh <upstream-commit> /tmp/replay-$(date +%s)
```

Pass: script prints `OK: N/N patches applied`, the replay tree hash equals
`git -C arch/src/build/llama.cpp-git/src/llama.cpp-git write-tree` (package build source),
or the script reports the actual mismatch for investigation. Ignore gitignored generated
artifacts (`models/ggml-vocabs`, `.pytest_cache`) when diffing worktrees.

`just verify` covers `bash -n` on PKGBUILD/build-config.sh, `just --fmt --check`,
`.SRCINFO` diff, and `git diff --check`.

## Level 2 — CPU CTest suite

Separate CPU-only test tree (do not reuse the release build dir):

```sh
src=<patched-source>
bld=/tmp/llama-ctest-$(date +%Y%m%d)
cmake -S "$src" -B "$bld" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_LTO=OFF -DGGML_NATIVE=OFF
cmake --build "$bld" --parallel 16
ctest --test-dir "$bld" --output-on-failure
```

- Fully clean the test build when validating a final state (stale objects hide failures).
- Baseline expectation on `7d9b57b`: **74/74 pass**. On a newer upstream or changed patch
  set the count may change — report the actual total and any failure output.
- Covers FlashAlign output/ownership, backend-ops groups, grammar/parser, server components,
  model-data. It does **not** exercise CUDA or Vulkan kernels.
- Existing scratch test build may exist at `arch/src/investigate-408507/tests` (untracked,
  from the last refresh). Prefer a fresh tree for a release validation; record what you used.

## Level 3 — GGUF Python tests

Run from the patched source checkout; the three CLI round-trip tests skip without
`LLAMA_TEST_QUANTIZE_BIN`, and a skip is not a pass:

```sh
cd <patched-source>/gguf-py
LLAMA_TEST_QUANTIZE_BIN=<test-or-release-build>/bin/llama-quantize \
  python3 -m pytest tests -q
```

Baseline expectation: **17 passed** (including the three CLI round trips).

## Level 4 — offline server tests

Do not rely on Hugging Face downloads (rate-limited). Reuse the fixture cache and venv if
present under `arch/src/investigate-408507/` (`fixtures/`, `servervenv/`); otherwise
prepare an offline cache with the required preset GGUFs first and say so.

```sh
lab=arch/src/investigate-408507
export LLAMA_CACHE=$PWD/$lab/fixtures
export LLAMA_SERVER_BIN_PATH=<build>/bin/llama-server
export PATH=$PWD/$lab/servervenv/bin:$PATH
export PORT=48xxx
export LLAMA_SERVER_TEST_PORT_BASE=49xxx
python3 -m pytest \
  <patched-source>/tools/server/tests/unit/test_cache_disk.py \
  <patched-source>/tools/server/tests/unit/test_cache_reuse_mtmd.py \
  <patched-source>/tools/server/tests/unit/test_speculative.py::test_mtp_repeated_request_is_identical \
  -q
```

- Baseline expectation: **14 passed** = 11 disk-cache + 2 multimodal cache-reuse with
  projector + 1 repeated MTP request.
- Keep ports unique and separate from the live service; clean up test workers.
- If presets try to hit the network, preload the preset fixture GGUFs into `tmp/`
  (e.g. `stories15M-q4_0.gguf`, `moe_shakespeare15M.gguf`) and override
  `ServerPreset.load_all` in the test runner to serve them offline. Record any such
  harness change; never report a skipped test as passed.

## Level 5 — package smoke (GPU coverage)

Extract the freshly built split packages into a temp root; don't install unless the user asks.
Pattern: `arch/src/investigate-408507/pkg-smoke` (untracked harness; copy/adapt it and
update the package version glob to the current `pkgver`) using `bwrap` to bind the
extracted `/usr/lib/ggml` over the system path and `LD_LIBRARY_PATH` to the extracted libs.

Checks expected for a package release:

1. `llama-server --version` reports the expected commit/build; `--list-devices` shows
   CUDA and Vulkan devices.
2. Compile `arch/tests/cuda-ldmatrix.cpp` against extracted headers/libs and run on each
   GPU (`CUDA_VISIBLE_DEVICES=<UUID>`, `GGML_CUDA_DISABLE_GRAPHS=1`):
   - 1000 iterations per case → output file; then `compute-sanitizer --tool memcheck
     --error-exitcode 44` for 2 iterations → second file; `cmp` must match.
   - 15 cases cover `n in {16,55,128,4,1}`, `depth in {256,512,0}`:
     Q4_0 KV Flash Attention at depths 256/512 plus a 3840×15360 Q4_K projection.
   - Probe opens output with `"wbx"` — delete old `.bin` files first.
3. `test-backend-ops test -b CUDA0 -o GATED_DELTA_NET -p "key_size=|offset_qkv="` and
   same for `Vulkan0`:
   - CUDA0 expected **13/13** passed (unsupported shapes not counted);
   - Vulkan0 expected **20/20** passed. Don't force 20/20 on both.
4. `llama-completion` with `tests/stories15M-q4_0.gguf` on `--device none`, `CUDA0`,
   `Vulkan0` with fixed `--temp 0 --seed` and short `-n`; outputs must be identical
   (deterministic comparison). Adjust binary path if `llama-cli` vs `llama-completion`.

Check GPU free memory before each step; if a card is busy serving a live job with
insufficient free VRAM, wait or run only the idle card and report the skipped GPU test.

## Reporting format (mandatory)

For each level: level name, exact revision, command or harness used, exact result
(e.g. `74/74`, `17 passed`, `14 passed`, `GATED_DELTA_NET CUDA0 13/13`), and pass/fail.
Explicitly list skipped/unrun tests and why. Keep the distinction between `just verify`
(metadata), CPU CTest, GPU backend tests, and real-model replay explicit. Never claim a
pass you did not observe.
