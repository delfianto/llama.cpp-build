# Experimental patches

## Patch hunting trial on 2027-01-01 (14-candidate bundle, not integrated)

An isolated trial at the `7d9b57b` pin + the 38-patch series. Nothing below is in the package series. Baseline and candidate were built from the same tree with the `arch/build-config.sh` profile except Vulkan off, `GGML_BACKEND_DL=OFF`, `LLAMA_BUILD_TESTS=ON` (LTO on). Trees: `/tmp/opencode/hunt-base` (baseline), `/tmp/opencode/rebase` (candidate, commit `9d8529e`). Builds: `/var/tmp/eni-trial/build-{base,cand}`. Combined candidate diff: `/tmp/opencode/candidate-combined.patch`.

### Candidates and rebase results

| PR | Tip inspected | Result on patched tree | Notes |
| --- | --- | --- | --- |
| [#36409](https://github.com/ggml-org/llama.cpp/pull/36409) | `a097e9b86ae0` (draft) | applies (local guard fix) | ptxas `-O1` for `ncols1_8-ncols2_8` on sm_89. The PR guard `(^|;)(89|sm_89)(;|$)` does not match our `86-real;89-real;120`; local version matches `(sm_)?89(-real|-virtual)?`. Confirmed active: exactly one TU gets `-Xptxas -O1`. |
| [#36110](https://github.com/ggml-org/llama.cpp/pull/36110) | `95101c02bd5d` | applies | CPU F32 ADD chain fusion (MoE expert sum). CPU timing not measured (host was busy with a live frame-extraction job). |
| [#36431](https://github.com/ggml-org/llama.cpp/pull/36431) | `cd505fe4244d` (draft) | applies (merged with #36164, #36297) | 32-bit expert-offset widening in MMVQ/MMQ. Merged by hand: mmvq row-offset helper uses `int64_t`, MMQ MoE `offset_x` is `int64_t`. |
| [#36079](https://github.com/ggml-org/llama.cpp/pull/36079) | `bab8bc4bb7cc` | applies | q8_0→f16 convert OOB read; covered by correctness only. |
| [#36363](https://github.com/ggml-org/llama.cpp/pull/36363) | `0784e272ac6d` | applies | Vectorized `moe_weighted_reduction`. |
| [#36265](https://github.com/ggml-org/llama.cpp/pull/36265) | `abe06e053bb8` | applies | Sliding window in fused SSM convolution (Qwen hybrids). Model-level check not run. |
| [#36437](https://github.com/ggml-org/llama.cpp/pull/36437) | `bb777d7a323c` | applies | CPU `MUL_MAT_ID` workspace size. Timing not measured. |
| [#36394](https://github.com/ggml-org/llama.cpp/pull/36394) | `da489b33a831` | applies | Fused single-block radix `TOP_K`. |
| [#36372](https://github.com/ggml-org/llama.cpp/pull/36372) | `5b5a4a7445ae` | applies | DFlash2 candidate selection on CPU when `lm_head` is split. Not exercised (no DFlash setup run). |
| [#36172](https://github.com/ggml-org/llama.cpp/pull/36172) | `5676741f4f9c` | applies | Aligned 32-bit MXFP4 loads in MMVQ/MMQ. |
| [#36331](https://github.com/ggml-org/llama.cpp/pull/36331) | `f2d9df75f4d7` | applies | Few-row MMQ for IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS. |
| [#36164](https://github.com/ggml-org/llama.cpp/pull/36164) | `9fe1d3502364` | rebased (fuzz) | MMVQ partial-block row reuse. Content identical to the PR diff; merged with #36431's 64-bit offsets. |
| [#36297](https://github.com/ggml-org/llama.cpp/pull/36297) | `2832dfb1f186` | rebased (fuzz) | MMQ kernel for Q4_K/Q5_K MoE experts. Content identical to the PR diff; merged with #36431's `int64_t` offset in the tile iterator. |
| [#33283](https://github.com/ggml-org/llama.cpp/pull/33283) | `c640b83a6f11` | rebased by hand | `--moe-cache-split`. The PR predates upstream's `host_size`/`--moe-cache-fit`; rebuilt on the current `llama_moe_cache` ctor and `common_moe_cache_fit` weight function, docs and `test-arg-parser` cases updated. |

### Not rebased

- **#36130** (`a59270b91846`, AVX-512 IQ2_XXS/IQ2_S): redundant with our `perf-33331`, which already installs AVX-512 VNNI paths for those two kernels. Bluntly stacking would put two AVX-512 implementations in the same `#if` branch. Needs an implementation-swap A/B, not a rebase.
- **#36016** (`7352b7d549de`, shared expert gate / GDN norm / SILU-SCALE fusions): its diff creates `mm-small-m.cu/.cuh` from scratch, but upstream merged #36014 and that file now exists with a different implementation (384 vs 499 lines). Requires a kernel-level merge, not mechanical conflict resolution.

### Correctness (candidate)

- `test-arg-parser`: all tests OK (includes new `--moe-cache-split` cases).
- `test-backend-ops test -b CUDA0/CUDA1 -o MUL_MAT_ID,TOP_K,SSM_CONV,CPY,MUL_MAT`: all passed on both the 4080 and the 3060.
- `cuda-ldmatrix` probe, 15 cases (n in {16,55,128,4,1} × depth {256,512,0}), 1000 iterations: byte-identical to baseline on the 4080, no failures.
- `compute-sanitizer --tool memcheck`: 0 errors on the 4080.

### Performance (measured on an otherwise idle machine unless noted)

Kernel-level (`test-backend-ops perf`, RTX 3060, 4080 busy at the time so replay later):

- `TOP_K`: 197 shared cases, candidate faster on 127 (>3%) and slower on 9 (>3%), median 1.72×; worst regressions are `ne=[32768,1,1,1],k=2048` (12.5 → 26.1 µs) and `ne=[1000,2,1,1],k=16` (24.0 → 34.5 µs).
- `MUL_MAT_ID`: two repeats, median 1.00×; consistent 1.5–1.6× wins on `q4_K` shared-gate shapes (`n_mats=256/128, n=4/256`), and some `q6_K`/`iq2_xs` shapes 10–15% slower in both repeats (e.g. `q6_K, n_mats=128, n=512`: 1074 → 1207 µs). Needs isolation before any of these are accepted.

End-to-end (`llama-bench`, `-lm none`, interleaved A/B/B/A, 2 runs each side):

| Model / placement | pp | tg |
| --- | --- | --- |
| MiniCPM5-15B-A2.5B Q4_K_M, RTX 3060 | base 3290 → cand 3717 t/s (+12.9%, tight) | 122.3 → 120.2 t/s (−1.7%, tight) |
| MiniCPM5-15B-A2.5B Q4_K_M, RTX 4080 | base 11114 → cand 12091 t/s (+8.8%) | 228.6 → 228.5 t/s (flat) |
| Ornith-1.5-35B-A3B Q4_K_M, 4080+3060 split | pp2048: 5646 → 6579 t/s (+16.5%, tight); pp512 unstable | 134.8 → 133.9 t/s (−0.7%) |

CPU-only follow-up (2027-01-01, `CUDA_VISIBLE_DEVICES=""`, `-ngl 0 -t 16 -lm none`): MiniCPM5-15B-A2.5B Q4_K_M at pp512 320 t/s base vs 316 t/s cand, tg128 26.1 t/s base (24.6/27.5) vs 27.7 t/s cand (27.2/28.2) — no regression from the CPU patches (#36110, #36437); the delta is within host noise (background load average 23–25 during the run).

Caveats: a live frame-extraction job (16 Python workers, load average ~220, 5.4 GiB on the 4080) ran during much of the session; short pp512 runs on the 21 GiB dual-GPU model were bimodal on both builds, so only the pp2048 and tight pp512 numbers are quoted. #36265 model-level behaviour and #36372 DFlash were not timed.

Next step is isolation: the bundle's pp gain on Q4_K MoE models points at #36297; the `MUL_MAT_ID`/`TOP_K` regressions need per-patch attribution before anything enters the series.

## Package refresh on 2027-01-01

Upstream moved to [`6ea86e8`](https://github.com/ggml-org/llama.cpp/commit/6ea86e8) (10 commits after `7d9b57b`: jinja filter fixes, Vulkan MoE-cache shaders, pixtral mmproj conversion, SYCL FA grouping). The 38-patch series applies unchanged; clean replay on `6ea86e8` yields tree `b4b860fc733dc953bb7fd13bca9006a3d1c1c4f1`. `pkgver` is `1798741199.6ea86e8`. After `just clean`, `just pkg build` produced all four split packages (`ggml`, `ggml-cuda`, `ggml-vulkan`, `llama.cpp`) with no build errors, and `just verify` passes. Not yet re-run on this baseline: CTest, gguf-py, offline server tests, extracted-package GPU smoke.

## Package refresh on 2026-12-31

The package uses [`7d9b57b`](https://github.com/ggml-org/llama.cpp/commit/7d9b57b782f3a37bbbae382aa725c459ff0b5705). All 38 patches apply in the order in [PKGBUILD](../PKGBUILD). The historical audits below record results against their own baselines.

| Patch | Rebase details |
| --- | --- |
| [Dory2](model-32766-dory2.patch) | Keep the new QKV offset argument in the Gated Delta Net tests. Pass the independent key width after it. |
| [Dory2 Vulkan](model-32766-dory2-vulkan.patch) | Keep BF16 dispatch and all three offsets. Derive the value width from the Z workgroup count and columns per workgroup so the push constants still fit in 128 bytes. |
| [OLALA](model-33432-olala.patch) | Keep the HY V4 Next DFly and OLALA tensor maps as distinct entries. |
| [SenseNova Loop](model-32588-sensenova-loop.patch) | Anchor the shared graph implementation to Qwen3.5. Shorter context also matched Qwen3Next and broke compilation. |
| [FlashAlign](feat-flashalign-91ac473.patch) | Pass the context size to the prompt-cache test and compute the projection test graph through the dynamically loaded CPU backend. |
| [GGUF round trip](fix-31845-gguf-roundtrip.patch) | Match the four dimensions serialized by the [C++ writer](https://github.com/ggml-org/llama.cpp/pull/31845). Keep exact checks on the quantized data and decoded values for both the original CLI output and its copy. |

### Validation on `7d9b57b`

- Replaying all 38 patches with `git apply --index` on a clean `7d9b57b` checkout produces the same Git tree (`9800139c4387604e18f997d816d23318f2a0bbba`) as the package build source, and `just verify` passes.
- The split-package build produced `1798725690.7d9b57b-1` for `ggml`, `ggml-cuda`, `ggml-vulkan`, and `llama.cpp`.
- `ctest` on the patched CPU test build passed 74/74. The `gguf-py` tests passed 17/17 with `LLAMA_TEST_QUANTIZE_BIN` pointing at the built `llama-quantize`, including the three CLI round trips. The 14 offline server tests passed: 11 disk-cache tests, 2 multimodal cache-reuse tests, and 1 repeated MTP request test.
- Smoke tests of the extracted packages passed on both GPUs. The CUDA probe ran 1000 iterations of every tensor case with identical output hashes and zero Compute Sanitizer errors on each card. `GATED_DELTA_NET` passed 13/13 on CUDA0 and 20/20 on Vulkan0, and `llama-completion` produced identical `stories15M-q4_0` output on CPU, CUDA0, and Vulkan0.

### CUDA shared memory addressing

[fix-36388-cuda-ldmatrix.patch](fix-36388-cuda-ldmatrix.patch) follows [PR #36388 at `e75546374b5f`](https://github.com/ggml-org/llama.cpp/pull/36388/commits/e75546374b5fcbb20191cc5791e7fa031047f8a1). It uses explicit 32-bit shared-memory addresses for the eight inline PTX `ldmatrix` loads. This is a candidate mitigation for [Ada Xid 13 reports](https://github.com/ggml-org/llama.cpp/issues/36037). The upstream report includes a remaining 256-wide attention failure. A CUDA error reported after a kernel launch can originate in an earlier operation.

The [CUDA probe](../tests/cuda-ldmatrix.cpp) exercises 256- and 512-wide Flash Attention with Q4_0 KV and a 3840 by 15360 Q4_K projection. It uses deterministic synthetic tensors and checks the last output of each case for finite, nonzero values. Compare builds on the same GPU, with matching GGML headers and libraries. Run from the repository root with the original and candidate library directories in `BEFORE` and `AFTER`.

```sh
work=$(mktemp -d)
g++ -std=c++17 -O2 arch/tests/cuda-ldmatrix.cpp -o "$work/probe" \
    -L/usr/lib/ggml -lggml-cuda -lggml-base -lggml
export CUDA_VISIBLE_DEVICES=0 GGML_CUDA_DISABLE_GRAPHS=1
LD_LIBRARY_PATH="$BEFORE" "$work/probe" 1000 "$work/before.bin"
LD_LIBRARY_PATH="$AFTER" "$work/probe" 1000 "$work/after.bin"
cmp "$work/before.bin" "$work/after.bin"
LD_LIBRARY_PATH="$AFTER" compute-sanitizer --tool memcheck --error-exitcode 1 \
    "$work/probe" 2 "$work/checked.bin"
cmp "$work/after.bin" "$work/checked.bin"
```

The [server replay](../tests/gemma-cache-replay.py) uses synthetic text with the Gemma 4 12B Q4_K_M model and BF16 projector. Start a dedicated server with an empty cache for each run. Use a GPU with enough free memory for the model and set `MODEL` and `MMPROJ` to the two GGUF paths.

```sh
CUDA_VISIBLE_DEVICES=0 llama-server -m "$MODEL" --mmproj "$MMPROJ" \
    --host 127.0.0.1 --port 48336 --device CUDA0 -ngl 999 -fa on \
    -c 4096 -b 256 -ub 128 -t 8 -tb 8 -np 1 -ctk q4_0 -ctv q4_0 \
    --cache-ram 1024 --reasoning off --jinja --temp 0 --repeat-penalty 1
```

Once the server is ready, run `python arch/tests/gemma-cache-replay.py --port 48336 --requests 512` in a second terminal. The script cycles through 421, 405, 575 and 444 prompt tokens including BOS. It checks that the server reuses exactly one token after the first request. The 1 GiB cache accelerates evictions and each response is capped at four tokens. The original requests and exact GPU scheduling are unknown.

## Earlier audits

Audit date: 2026-12-28. Source baseline: [llama.cpp master at `126f6a9`](https://github.com/ggml-org/llama.cpp/commit/126f6a93c9b2d0350522780dc2dd9430c2822c9c). Target: Ryzen 9 9950X, RTX 3060 (SM 86, 12 GB), RTX 4080 (SM 89, 16 GB), Arch Linux. The [package build profile](../build-config.sh) also emits SM 120 code. [PKGBUILD](../PKGBUILD) applies FlashAlign, the retained local correctness patches, and the newer smaller model-family patches below in order. Two previous patches, `responses-tool-completion.patch` and `shared-draft-buffers.patch`, are now upstream and were retired from the series.

Name local patches after the feature, such as `feat-flashalign-91ac473.patch`. Record the upstream base, source PR or fork revision, and local verification next to each one. The checks below use each PR's full diff against the same clean upstream tree. **Applies** means a Git apply check passed. All community performance figures below came from the PR or fork authors. See the local trial for workstation build and inference results.

At upstream `ce54623`, the SWA slot-restore fix (#34469), MiniCPM-o 5.5 support (#35686), and CUDA MoE MMQ pipelining (#34310) are included in llama.cpp. The package uses the upstream versions and rebases the Dory 2.0, Vulkan GDN, and CUDA fused attention patches for this revision. The validation results below refer to the original audit baseline.

## Newer model family patches

Applied after the ten existing patches against upstream `126f6a9` (2026-12-28), scoped to model families practical on a 16–24 GB GPU or the local RTX 4080 (16 GB) + RTX 3060 (12 GB) pair.

| Patch | Source and tip | Model family | Notes and local verification |
| --- | --- | --- | --- |
| [model-32766-dory2.patch](model-32766-dory2.patch) | [#32766](https://github.com/ggml-org/llama.cpp/pull/32766) · `957aeb2e512b` (draft, includes [#32765](https://github.com/ggml-org/llama.cpp/pull/32765) · `7ae61ddb8abf`) | NVIDIA Nemotron-Labs Dory 2.0 4B (looped GDP + attention hybrid) | Rebased onto `126f6a9` (preserves upstream BF16 GDN prologue and `ssm_householder_count`, overrides `get_memory_layers()`, routes `llama_model_n_layer_offload()` via `n_layer_physical()`, ports backend-ops tests to `fusion.cpp`/`recurrent.cpp`, adds missing `llama-kv-cache.h` include in `moshi.cpp` exposed by unity build shift). `GATED_DELTA_NET`: CPU 122/122, CUDA0 111/111; `GATED_DELTA_NET_CACHE_FUSION`: CUDA0/CUDA1 9/9; `test-llama-archs -a dory2`: 5/5 passed (CUDA0/1, Vulkan0/1, CPU). |
| [model-32766-dory2-vulkan.patch](model-32766-dory2-vulkan.patch) | [orfeomorello gist](https://gist.github.com/orfeomorello/8e692f9d9d71f93a1c9a1b4d7a948306) (linked from `#32766`) | Vulkan rectangular `GATED_DELTA_NET` | Rebased push-constant/shader line offsets onto `model-32766-dory2.patch` (128-byte push constant `static_assert` intact; `use_cm` stays gated on `S_k == S_v == 128`). `GATED_DELTA_NET` Vulkan0: 109/109 passed; `dory2` Vulkan0/1 passed in `test-llama-archs`. |
| [model-29823-ouro.patch](model-29823-ouro.patch) | [#29823](https://github.com/ggml-org/llama.cpp/pull/29823) · `9228d7a72a49` | ByteDance Ouro 1.4B / 2.6B (looped LM) | Applied cleanly on top of `model-32766-dory2-vulkan.patch`. `test-llama-archs -a ouro`: 6/6 passed (CUDA0/1, Vulkan0/1, CPU, Meta) with roundtrip OK. |
| `model-35686-minicpmo5-5.patch` | [#35686](https://github.com/ggml-org/llama.cpp/pull/35686) · `8e3b1655eaec` | MiniCPM-o 5.5 35B-A3B (text + vision) | Applied cleanly. Fits dual-GPU 12+16 GB (same size class as Qwen4-35B-A3B). Compile-verified inside `llama`/`mtmd`/`llama-server`. |
| [model-34289-deepseek-vl2-tiny.patch](model-34289-deepseek-vl2-tiny.patch) | [#34289](https://github.com/ggml-org/llama.cpp/pull/34289) · `e016280ac2a0` | DeepSeek-VL2 tiny (~3B-A1B MoE VLM) | Applied cleanly. Vision encoder layered on existing `DEEPSEEK2OCR`. Compile-verified inside `mtmd`/`llama-server`. |
| [model-36004-olmicro.patch](model-36004-olmicro.patch) | [#36004](https://github.com/ggml-org/llama.cpp/pull/36004) · `fba658cd3896` | AllenAI Olmicro 275M–2.7B (GDN + NoPE hybrid) | Rebased 1 switch case in `llama-arch.cpp`. `test-llama-archs -a olmicro`: 5/5 passed (CUDA0/1, Vulkan0/1, CPU) with roundtrip OK. |
| [model-32200-raon1-nano.patch](model-32200-raon1-nano.patch) | [#32200](https://github.com/ggml-org/llama.cpp/pull/32200) · `638838766ac2` | KRAFTON Raon-1-nano 3.1B / 1.5B eff. (RDA + gated MLA + mHC + PLE) | Rebased 1 line in `llama-context.cpp`. `test-llama-archs -a raon1nano`: roundtrip and mixed-batch OK on all 5 backends; CUDA1 (3060) passed NMSE (`5.99e-07`), while CUDA0 (`3.36e-04`, test build used `86-real` only) and Vulkan0/1 (`9.25e-04`) exceeded the default synthetic NMSE threshold. |
| [model-32588-sensenova-loop.patch](model-32588-sensenova-loop.patch) | [#32588](https://github.com/ggml-org/llama.cpp/pull/32588) · `35a8a4cba4c8` | SenseNova Loop 9B (text + vision + MTP) | Rebased `llama-arch.cpp`, `qwen35.cpp`, and `models.h` (corrected `graph_base` placement onto `llama_model_qwen35`). `test-llama-archs -a sensenova_loop`: 5/5 passed (CUDA0/1, Vulkan0/1, CPU). |
| [model-33298-bailingmoe2-loop.patch](model-33298-bailingmoe2-loop.patch) | [#33298](https://github.com/ggml-org/llama.cpp/pull/33298) · `a9cbbc9507f2` | `bailingmoe2_loop` (e.g. WebBrain-RingLoop-16B-A1.4B) | Rebased `llama-arch.cpp`, `llama-context.cpp` (`sched_copy_experts` guard), `test-llama-archs.cpp`, and `models.h` (placed after `llama_model_bailingmoe2`); trimmed trailing blank line in `conversion/bailingmoe.py`. `test-llama-archs -a bailingmoe2_loop`: 6/6 passed (CUDA0/1, Vulkan0/1, CPU, Meta). |
| [model-33432-olala.patch](model-33432-olala.patch) | [#33432](https://github.com/ggml-org/llama.cpp/pull/33432) · `904d2a9731f2` | Olala v1.0 mini 7A1B (Mamba-3 MIMO + diff TPA + latent MoE) | Rebased registry hunks and overrode `get_memory_layers()` in `src/models/olala.cpp`. `test-llama-archs -a olala`: 5/5 passed (CUDA0/1, Vulkan0/1, CPU) with roundtrip OK. |

Skipped larger or stalled model PRs: ERNIE 5.5 (`#33875`, 280B-A14B), GigaChat 4 (`#32767`, 708B-A41B), Maxwell-V1 MoE (`#32643`, 35B draft), and Tencent Hy4 (`#33997`, abandoned draft).

All 20 patches apply cleanly in sequence on `126f6a9` (`git apply --index`). Verification build used GCC 16.2.1, CUDA 13.5 (`86-real`, `f16-f16` FA for quick compile), Vulkan, Zen 5 CPU flags, and `LLAMA_BUILD_TESTS=ON`.

## Verified performance patches (18 PRs)

Applied after the 20 model/correctness patches against upstream `126f6a9` (2026-12-28). Exported cleanly in exact order and verified byte-exact against the tested `perf-wt-b` tree (`git apply --index` 38/38 on clean `126f6a9`).

| Patch | Source | Scope and local fixes |
| --- | --- | --- |
| [perf-35868-fa-vec-quant.patch](perf-35868-fa-vec-quant.patch) | [#35868](https://github.com/ggml-org/llama.cpp/pull/35868) | CUDA vectorized quant K/V + GQA grouping in `fattn-vec`. **Local fix:** gated `F8_E4M3` out of `vec_inplace` below Ada (`sm_89`) so RTX 3060 (`sm_86`) avoids a `-41.90%` decode regression (`31.15 → 18.10 t/s`). |
| `perf-34310-moe-mmq-pipe.patch` | [#34310](https://github.com/ggml-org/llama.cpp/pull/34310) | CUDA 2-stage `cp.async` pipelined quantized MoE MMQ (`Q4_K`/`Q5_K`/`IQ4_XS`). |
| [perf-34808-gdn-rms-gate.patch](perf-34808-gdn-rms-gate.patch) | [#34808](https://github.com/ggml-org/llama.cpp/pull/34808) | CUDA GDN gated RMSNorm fusion (`SILU`/`SIGMOID`). |
| [perf-34075-qsa-q4-decode.patch](perf-34075-qsa-q4-decode.patch) | [#34075](https://github.com/ggml-org/llama.cpp/pull/34075) | CUDA sparse FA decode row converter for `q4_0` KV (`qwen4exp` QSA). |
| [perf-33767-mtp-no-pp.patch](perf-33767-mtp-no-pp.patch) | [#33767](https://github.com/ggml-org/llama.cpp/pull/33767) | Disable pipeline parallelism on the MTP draft context (dual-GPU `-sm layer`). |
| [perf-34444-async-upload.patch](perf-34444-async-upload.patch) | [#34444](https://github.com/ggml-org/llama.cpp/pull/34444) | Concurrent split-weight upload across backends via `set_tensor_2d_async`. |
| [perf-33331-avx512-iq2-iq3.patch](perf-33331-avx512-iq2-iq3.patch) | [#33331](https://github.com/ggml-org/llama.cpp/pull/33331) | Zen 5 AVX-512 VBMI/VNNI `vec_dot` for `IQ2`/`IQ3`. |
| [perf-30036-avx512-q8-q4.patch](perf-30036-avx512-q8-q4.patch) | [#30036](https://github.com/ggml-org/llama.cpp/pull/30036) | Zen 5 AVX-512 VNNI 16x4 repack kernels for `Q8_0`/`Q4_0`. |
| [perf-35985-avx512-fp4.patch](perf-35985-avx512-fp4.patch) | [#35985](https://github.com/ggml-org/llama.cpp/pull/35985) | Zen 5 AVX-512 `NVFP4`/`MXFP4` `sgemm` and `vec_dot`. |
| [perf-35550-cpu-fa-tiled.patch](perf-35550-cpu-fa-tiled.patch) | [#35550](https://github.com/ggml-org/llama.cpp/pull/35550) | CPU tiled FA for 2–63 token batches. |
| [perf-34493-ada-fa-thresh.patch](perf-34493-ada-fa-thresh.patch) | [#34493](https://github.com/ggml-org/llama.cpp/pull/34493) | Ada (`sm_89`) lower FA MMA threshold `8192 → 4096` for GQA 8 / 2 KV heads (rebased `!quantized → !vec_inplace`). |
| [perf-34926-set-rows-q8.patch](perf-34926-set-rows-q8.patch) | [#34926](https://github.com/ggml-org/llama.cpp/pull/34926) | CUDA parallel F32→Q8_0 `SET_ROWS` (code-only). |
| [perf-35948-fa-d512-pipe.patch](perf-35948-fa-d512-pipe.patch) | [#35948](https://github.com/ggml-org/llama.cpp/pull/35948) | CUDA `sm_86`/`sm_89`/`sm_120` 2-stage `cp.async` for `DKQ=512` MMA FA (folded hunk #7 fix; both `ldmatrix` calls use `tile_V_cur`). |
| [perf-35006-rms-q8-mmq.patch](perf-35006-rms-q8-mmq.patch) | [#35006](https://github.com/ggml-org/llama.cpp/pull/35006) | CUDA RMSNorm Q8_1 dense MMQ reuse (removed obsolete `D2S6` branch and added `amax == 0` guard in `norm.cu`). |
| [perf-29397-avx512-q4k.patch](perf-29397-avx512-q4k.patch) | [#29397](https://github.com/ggml-org/llama.cpp/pull/29397) | Zen 5 AVX-512 VNNI+VBMI `Q4_K` 8x8 repack GEMM (`repack.cpp` only; MSVC CMake fix already upstream). |
| [perf-34607-fa-vec-mask.patch](perf-34607-fa-vec-mask.patch) | [#34607](https://github.com/ggml-org/llama.cpp/pull/34607) | Skip fully masked tiles in CUDA `fattn-vec` (code-only). **Local fix:** loop `j < ncols1` and guard `!bias_indexed` to prevent reading wrong mask rows when `#35868` sets `ncols2 > 1`. |
| [perf-34724-mmvf-small-k.patch](perf-34724-mmvf-small-k.patch) | [#34724](https://github.com/ggml-org/llama.cpp/pull/34724) | One warp per row in `mmvf` for small `K <= 1536` batch=1 f16/bf16 (code-only). |
| [perf-31802-fa-mma-fused.patch](perf-31802-fa-mma-fused.patch) | [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) | CUDA fused quantized-KV `fattn-mma-f16` (`q8_0`/`q4_0`/`f8_e4m3`). **Local fixes:** rebased alongside `#35948` (`nstages==2` guarded for dense `DKQ=512, ncols1>=2`), dropped duplicate `cp_async_ca_8`, excluded `bias_indexed` in `fused_q_applies()` (fixed illegal memory access), and added shared `ggml_cuda_fattn_mma_f16_fused_q_route_ok()` policy (`f8_e4m3` fused on Ada+ only; unfused MMA on `Q->ne[1] > 8` prefill; `DKQ=128 q4_0` decode kept on `#35868` `fattn-vec`). |

### Validation (`86-real;89-real`, CUDA 13.5, GCC 16.2.1, `f16-f16;q8_0-q8_0;q4_0-q4_0;f8_e4m3-f8_e4m3`)

- **RTX 4080 (`sm_89`)**: `FLASH_ATTN_EXT,MUL_MAT` `9112/9112` passed (`perf-17`); final tuned `perf-18` `FLASH_ATTN_EXT` `5078/5078` passed.
- **RTX 3060 (`sm_86`)**: `FLASH_ATTN_EXT,MUL_MAT,SET_ROWS,RMS_NORM,MUL_MAT_ID` `11243/11243` passed (`perf-17`); final tuned `perf-18` `FLASH_ATTN_EXT` `5078/5078` passed.

### Final interleaved `A/B/B/A` benchmarks (`base` vs `perf-18`, default env)

| Suite | Model | KV | Depth | Test | base (t/s) | perf-18 (t/s) | Delta |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| RTX 3060 (`sm_86`) | Anubis-8B-Q4_K_M | q8_0 | 16384 | pp512 / tg128 | 1368.49 / 38.46 | 1388.41 / 48.09 | **+1.46% / +25.04%** |
| RTX 3060 (`sm_86`) | Anubis-8B-Q4_K_M | q4_0 | 16384 | pp512 / tg128 | 1377.34 / 38.38 | 1389.46 / 53.59 | **+0.88% / +39.63%** |
| RTX 3060 (`sm_86`) | Anubis-8B-Q4_K_M | q4_0 | 32768 | pp512 / tg64 | 1003.49 / 27.58 | 1009.73 / 47.21 | **+0.62% / +71.18%** |
| RTX 3060 (`sm_86`) | Anubis-8B-Q4_K_M | f8_e4m3 | 16384 | pp512 / tg128 | 1402.03 / 31.12 | 1413.81 / 31.12 | **+0.84% / -0.02%** |
| RTX 3060 (`sm_86`) | MiniCPM5-15B-A2.5B | q8_0 | 8192 | pp2048 / tg128 | 2285.80 / 86.35 | 2318.97 / 121.13 | **+1.45% / +40.27%** |
| RTX 4080 (`sm_89`) | Anubis-8B-Q4_K_M | q8_0 | 16384 | pp512 / tg128 | 5319.58 / 96.15 | 5387.81 / 105.11 | **+1.28% / +9.32%** |
| RTX 4080 (`sm_89`) | Anubis-8B-Q4_K_M | q4_0 | 32768 | pp512 / tg64 | 3894.08 / 78.20 | 3902.15 / 100.89 | **+0.21% / +29.02%** |
| RTX 4080 (`sm_89`) | Anubis-8B-Q4_K_M | f8_e4m3 | 16384 | pp512 / tg128 | 5492.68 / 104.26 | 5631.08 / 109.26 | **+2.52% / +4.80%** |
| RTX 4080 (`sm_89`) | MiniCPM5-15B-A2.5B | q8_0 | 8192 | pp2048 / tg128 | 8580.35 / 212.43 | 8701.09 / 254.42 | **+1.41% / +19.76%** |
| Dual 4080+3060 | Gemma4-26B-A4B | q8_0 | 16384 | pp2048 / tg128 | 3797.61 / 80.36 | 4298.13 / 86.76 | **+13.18% / +7.96%** |
| Dual 4080+3060 | Gemma4-26B-A4B | q4_0 | 16384 | pp2048 / tg128 | 3824.28 / 80.63 | 4255.98 / 88.99 | **+11.29% / +10.36%** |
| Dual 4080+3060 | Muse-1.5-30B | q8_0 | 16384 | pp1024 / tg128 | 1234.06 / 26.45 | 1251.80 / 28.47 | **+1.44% / +7.65%** |
| Dual 4080+3060 | Qwen3.8-27B | q8_0 | 16384 | pp1024 / tg128 | 1142.61 / 23.77 | 1153.24 / 24.92 | **+0.93% / +4.84%** |

Additional `perf-17` clean baselines: RTX 3060 `Gemma4-E4B` pp `+8.66%` (`f16`) / `+9.41%` (`q8_0`) / `+8.85%` (`q4_0`), `Qwen3.5-9B` pp `+2.07%` to `+2.36%` / `q4_0` tg `+4.70%`; RTX 4080 `Gemma4-E4B-Q8_0` `+1.16%` pp / `+0.84%` tg, `Qwen3.5-9B` pp `+0.96%` to `+1.19%` / `q4_0` tg `+2.27%`; Dual-GPU `Ornith-35B-A3B` `+1.36%` to `+1.73%` pp / `q8_0` tg `+2.65%`; Zen 5 CPU (`-ngl 0 -t 16`, `perf-15`): `Gemma4-E4B-Q4_K_XL` `+0.61%` pp / `+0.13%` tg, `Anubis-8B-Q4_K_M` `+0.18%` pp / `+0.37%` tg. Note `#36014` (`mm-small-m.cu`) is already verbatim upstream in `126f6a9`.

Deferred / not included: `#33283` (`--moe-cache-split`, clean rebase candidate for asymmetric 4080+3060 MoE caching), `#36016` (`gemv16` + `shexp_gate_kernel`; `norm-gated` overlaps `#34808`), `#31641`, `#33881`, `#30489`, and `#35106`.

### Qwen4 loop + MTP patch (ported, 2026-12-28)

[feat-qwen4-loop-mtp.patch](feat-qwen4-loop-mtp.patch) ports the `src/`-only Open-Channel Looped Recurrence + MTP + MoE-cache-sharing core from [`TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF`](https://huggingface.co/TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF) `champ_llama_cpp.patch` (Apache-2.0, vs `a105b19`; adapter `sliderforthewin/Looped-Qwen4-35B-A3B`; ~1,350 lines of `qwen4-bw120` SM 120 CUDA kernels stripped) onto `126f6a9` + the 38 patches above.

- **Key rebase & multi-GPU fixes:**
  - Preserved upstream `nextn.hnorm` `{ hc_dim }`, `tap_layer_inp` / `embeddings_layer_inp_attn`, `build_cvec(res_hc, ip)`, and F32 casts around adapter ops for BF16 `cparams.act_type` safety.
  - Reused upstream `llama-moe-cache.cpp` `phys_il` deduplication by keying `phys_owners` on backing data pointer and forwarding `alias_experts[ip]` bindings to the canonical physical layer's slot.
  - Overrode `llama_model_qwen4exp::n_layer_physical()` and `layer_to_physical(int il)` so `-sm layer` splits the 41 physical layers evenly across `CUDA0`/`CUDA1` instead of assigning all 40 physical layers to `CUDA0` and only virtual aliases to `CUDA1`; placed the 22.81 MiB adapter buffer on `dev_layer(core_start)`.
  - Omitted `et_bias_inp` from `graph_mtp` (applied in main `graph::graph` logits only) and guarded `sched_copy_experts()` on non-empty `QWEN4_LOOP_ADAPTER`.
- **Env vars:** `QWEN4_LOOP_ADAPTER=<path to qwen4_loop_adapter.bin>` (SHA-256 `8b5484a1294ca53ccfc2e9e25c497204058c9465cb6d04a0d983213c9a02035b`), optional `QWEN4_ANTI_SPIRAL=1` (`QWEN4_RAMP_LOW`/`HIGH`/`XHIGH`/`MAX`), `QWEN4_LOOP_CD_OMEGA`, `QWEN4_LOOP_RICCATI_RHO`, `QWEN4_LOOP_GS_SCALE`/`GM_SCALE`/`GAMMA_SCALE`.
- **Validation (`Qwen4-35B-A3B-UD-Q4_K_M`, embedded `blk.40` MTP, `86-real;89-real`, `f16;q8_0;q4_0;f8_e4m3`, `-c 4096 -fa on -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2`, 180 greedy tokens):**

| Case | Config | PP (t/s) | TG (t/s) | MTP accept (mean len) | VRAM (MiB) / MoE cache |
| --- | --- | ---: | ---: | --- | --- |
| A | Control: Loop OFF, MTP ON, 4080 + 8500 MiB cache | 73.29 | 104.88 | 105/148 (70.95%, 2.42) | 12367 (8496.76 MiB for 19744 MiB, 92.14% hit) |
| B | Loop `T=3`, MTP OFF, 4080 + 8500 MiB cache | 18.93 | 59.64 | — | 12429 (8495.07 MiB for 19216 MiB, 96.22% hit) |
| C | Loop `T=3`, MTP ON, 4080 + 8500 MiB cache | 18.08 | 80.94 | 105/147 (71.43%, 2.42) | 12585 (8496.76 MiB for 19744 MiB, 95.50% hit) |
| D | Loop `T=3`, MTP ON, `ANTI_SPIRAL=1`, 4080 + cache | 18.14 | 80.95 | 105/147 (71.43%, 2.42) | 12585 (exact match vs C, 582 chars) |
| E | Loop `T=3`, MTP ON, Dual `4080+3060` VRAM (`-sm layer`) | 130.67 | 74.84 | 106/145 (73.10%, 2.45) | 13267 + 10545 (`12177+10047 MiB`, 42/42 offloaded) |
| F | Loop `T=3`, MTP ON, Dual `4080+3060` + 14000 MiB cache | 16.15 | 59.16 | 106/145 (73.10%, 2.45) | 10609 + 7757 (`11008+8736=19744 MiB`, 97.79% hit; exact match vs E, 634 chars) |
| G | Control: Loop OFF, MTP ON, Dual `4080+3060` VRAM | 117.12 | 111.45 | 101/155 (65.16%, 2.29) | 13129 + 10515 (`12177+10047 MiB`, 42/42 offloaded) |

- **Other `llama.cpp` Qwen4 loop patches (not included):** [`internet-projects/looped-qwen4`](https://github.com/internet-projects/looped-qwen4) `qwen4exp-loop.patch` (vs `4066b9d`, `--loop-file`/`--loop 1/2/3`/`--loop-cd`, Jason Titus v2.2 94 MB GGUF, disables MTP while looping); [`AtomicChat/Qwen4-35B-A3B-Looped-AD-Q4`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Looped-AD-Q4) `llama-qwen4-loop.patch` (155 lines, Shokou1 weightless L20–23 loop, skips embedded MTP block); upstream feature request [`#34081`](https://github.com/ggml-org/llama.cpp/issues/34081) remains open.
- **Conditional / dynamic ("adaptive") loop (not yet ported to `llama.cpp`):** [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX) (macOS MLX) and [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) (Apache-2.0, NVIDIA `vLLM`/`SGLang`/`Transformers` plugins) use a zero-parameter 4-stream HC pairwise unit-residual syndrome at `L27` for dynamic $T \in \{1, 2, 3\}$ exit plus `commit_p1` 1x cache (passes 2–3 read shadow views).

## Local patches

### FlashAlign

[feat-flashalign-91ac473.patch](feat-flashalign-91ac473.patch) ports [Aevonix's llama.cpp patch at `91ac473`](https://github.com/Aevonix/FlashAlign/tree/91ac473433d51372ccb44b5cbedfba8a5c511487/engines/llamacpp) from its original upstream base `8642541`. The port uses the current upstream prompt scheduler and retains the adapter and scale associated with each cached prefix. Live profile retirement preserves the IDs of adapters still present. The related [upstream control-vector PR #34010](https://github.com/ggml-org/llama.cpp/pull/34010) was closed without merging and uses a different mechanism.

Local CalicoAlign extensions widen the output-projection allow-list beyond upstream's `gemma4`/`qwen35`: dense `llama` and `muse-glimmer` use the standard `attn_output`/`ffn_down` sites, while `qwen35moe` and `qwen4exp` add `token_embd`, `ssm_out`, shared-expert `ffn_down_shexp` and combined routed-expert `ffn_down_exps`
output sites (plus `ple_value` for `qwen4exp`). The routed-expert site stores
one shared basis per layer and applies it to the combined routed-MLP output
after `build_moe_ffn`; it is not a per-expert adapter. Gemma 4 MoE, MiniCPM5 MoE and GPT-OSS MoE also accept `ffn_down_exps` with
the same combined-output hook. LFM3 and Nanbeige use the standard dense site
hooks, and LFM3 also accepts `shortconv.out_proj.weight` through
`build_lora_mm`. The Nemotron-H MoE allow-list also accepts Mamba `ssm_out` sites so hybrid Mamba/MoE edits can be fitted. The local patch was compiled at `a730967` and smoke-tested by loading synthetic adapters against local `llama` (Anubis Mini 8B), `qwen35moe` (Ornith-1.5-35B-A3B) and `qwen4exp` (Qwen4-35B-A3B) models; `/lora-adapters` reported the loaded adapters. Newer-family allow-list entries cover `dory2` (attention, FFN, GDP `ssm_out`), `sensenova_loop` (Qwen3.5-style dense/SSM/token sites), and `raon1nano` (dense attention/FFN sites). The new combined routed-expert hook was smoke-tested with a synthetic `blk.0.ffn_down_exps.weight` projection on Ornith and Qwen4: the server loaded the adapter, built the graph, and completed a one-token request.

Verified that the exported diff reproduces the local source tree. CPU verification passed three C++ tests and all 24 Aevonix test cases, including signed requests, live profile replacement, rollback, and cache eviction. CUDA verification used CUDA 13.5, with the RTX 3060 as the sole visible device. The local Gemma 4 E2B HauhauCS Q4_K_P GGUF answered `42` to a simple chat prompt. A temporary synthetic profile on the same model changed token probabilities and correctly isolated the prompt cache at scales 0, 0.5, and 1. The repeated prompts reused 17 tokens at each scale, including when returning to 0. llama.cpp reported all 36 layers offloaded, with Gemma's input-side tensors still using host memory. This verifies the runtime and cache path. Aevonix's published Gemma refusal-reduction profile is for the pinned 26B A4B checkpoint.

To apply the diff to an isolated checkout of the recorded base, run these commands from the root of this build-recipe repository.

```sh
repo_root=$(pwd)
git -C /path/to/llama.cpp apply --check "$repo_root/arch/patches/feat-flashalign-91ac473.patch"
git -C /path/to/llama.cpp apply "$repo_root/arch/patches/feat-flashalign-91ac473.patch"
```

Use Aevonix's standalone launcher with the locally built binary and GGUF Python module. Its managed installer pins the original engine revision. The FlashAlign additions are AGPL-3.0-only and upstream llama.cpp is MIT. Keep the upstream license and Aevonix's notices with any redistribution. The full licence is at [`../../LICENSE-AGPL-3.0`](../../LICENSE-AGPL-3.0) and the repository notice map is [`../../NOTICE.md`](../../NOTICE.md). [Runtime setup and licenses](https://github.com/Aevonix/FlashAlign/tree/91ac473433d51372ccb44b5cbedfba8a5c511487/engines/llamacpp)

### Existing patch audit (2026-12-28)

Checked all ten existing patches against upstream `126f6a9` and their GitHub tips:

- **Unchanged upstream:** [fix-34213-mtp-reset.patch](fix-34213-mtp-reset.patch) (`#34213` · `16d749acb152`), [fix-34123-json-schema-grammar.patch](fix-34123-json-schema-grammar.patch) (`#34123` · `83cfabe8c950`), [fix-31161-ngram-cache-bounds.patch](fix-31161-ngram-cache-bounds.patch) (`#31161` · `a3c549b32a55`), and [feat-flashalign-91ac473.patch](feat-flashalign-91ac473.patch) (`Aevonix/FlashAlign` HEAD remains `91ac473433d5`).
- **Rebased upstream with no semantic code changes** (only context lines/index hashes/blank-line whitespace shifted): [fix-34228-gemma-tool-json.patch](fix-34228-gemma-tool-json.patch) (`#34228` · `c3e099915ca5`, was `f5ca60aa2ce7`), [fix-31621-multimodal-prompt-cache.patch](fix-31621-multimodal-prompt-cache.patch) (`#31621` · `52da2dcd7e72`, was `ba407159aca1`), `fix-34469-swa-slot-restore.patch` (`#34469` · `d7490f0ab777`, was `345392902fa3`), and [fix-25592-recurrent-checkpoints.patch](fix-25592-recurrent-checkpoints.patch) (`#25592` · `5537c12a5c52`, was `54beccde49da`).
- **Closed upstream without merging:** [fix-34319-dflash-vision.patch](fix-34319-dflash-vision.patch) (`#34319`) was closed in favor of merged [#34486](https://github.com/ggml-org/llama.cpp/pull/34486), which synthesizes degenerate M-RoPE sections `[n_rot/2, 0, 0, 0]` for older DFlash GGUFs but does **not** include `ensure_contiguous_to` zero-filling of skipped pinned image rows in `common/speculative.cpp`; retained pending real-checkpoint verification. [fix-31483-swa-cache-rollback.patch](fix-31483-swa-cache-rollback.patch) (`#31483`) was closed without merging (2026-12-20) and `126f6a9` still lacks its guard in `llama_memory_hybrid_iswa::seq_rm`; retained.

### Retired patches

The former `shared-draft-buffers.patch` (PR [#34202](https://github.com/ggml-org/llama.cpp/pull/34202)) and `responses-tool-completion.patch` (PR [#31638](https://github.com/ggml-org/llama.cpp/pull/31638)) are merged into current upstream `a730967` and were removed from the series. Keep `upstream` fresh when auditing the remaining local patches.

## Local correctness trial

The trial starts with upstream `a730967` and [feat-flashalign-91ac473.patch](feat-flashalign-91ac473.patch), then applies these upstream diffs in the order shown. They were checked sequentially against that tree. All files below are the original PR diffs except where noted.

| Patch | Source and tip | Behavior under test |
| --- | --- | --- |
| [fix-34213-mtp-reset.patch](fix-34213-mtp-reset.patch) | [#34213](https://github.com/ggml-org/llama.cpp/pull/34213) · `16d749acb152` | Reset carried MTP state when a fresh sequence starts. |
| [fix-34228-gemma-tool-json.patch](fix-34228-gemma-tool-json.patch) | [#34228](https://github.com/ggml-org/llama.cpp/pull/34228) · `f5ca60aa2ce7` | Parse standard JSON strings and escaped strings in Gemma tool arguments, including streamed chunks. |
| [fix-34319-dflash-vision.patch](fix-34319-dflash-vision.patch) | [#34319](https://github.com/ggml-org/llama.cpp/pull/34319) · `d5bb2d0f8c96` | Keep the separate draft KV positions consecutive across an image. |
| [fix-31621-multimodal-prompt-cache.patch](fix-31621-multimodal-prompt-cache.patch) | [#31621](https://github.com/ggml-org/llama.cpp/pull/31621) · `ba407159aca1` | Shift reusable text-only KV chunks when the vision projector is loaded. |
| [fix-34123-json-schema-grammar.patch](fix-34123-json-schema-grammar.patch) | [#34123](https://github.com/ggml-org/llama.cpp/pull/34123) · `83cfabe8c950` | Enforce integer bounds and attach regex quantifiers to the correct character. |
| [fix-31483-swa-cache-rollback.patch](fix-31483-swa-cache-rollback.patch) | [#31483](https://github.com/ggml-org/llama.cpp/pull/31483) · `35e2854b2724` | Reject sliding-window rollback when the required KV cells have already been overwritten. |
| `fix-34469-swa-slot-restore.patch` | [#34469](https://github.com/ggml-org/llama.cpp/pull/34469) · `345392902fa3` | Save enough cache state with `--swa-full` to reuse a prefix after restoring a slot. |
| [fix-31161-ngram-cache-bounds.patch](fix-31161-ngram-cache-bounds.patch) | [#31161](https://github.com/ggml-org/llama.cpp/pull/31161) · `a3c549b32a55` | Stop looking up draft n-grams longer than the current prompt. |
| [fix-25592-recurrent-checkpoints.patch](fix-25592-recurrent-checkpoints.patch) | [#25592](https://github.com/ggml-org/llama.cpp/pull/25592) · `54beccde49da` | Restore hybrid/recurrent checkpoints only at the exact position they cover. |

Deferred [token ID validation #34206](https://github.com/ggml-org/llama.cpp/pull/34206) after a conflict in `server-context.cpp`, and [DFlash reserve sizing #33537](https://github.com/ggml-org/llama.cpp/pull/33537) after a conflict in `llama-model.cpp`. Draft-simple KV reuse [#34270](https://github.com/ggml-org/llama.cpp/pull/34270) passed the apply check and is a separate experiment because the author observed a same-seed sampled output difference.

### RTX 3060 results

The comparison used CUDA 13.5 with only the RTX 3060 visible. The baseline was the FlashAlign build at `e3473aa`. The trial used the same source and settings plus the eleven diffs above. The primary checkpoints were the local Gemma 4 E2B Q4_K_P with its vision projector and a pinned [Qwen3.5 0.8B MTP Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF/tree/cf8a611f6ed2c2060046219a19f12cd3d5ecd67c). The Gemma MTP test used the [E2B Q4_0 assistant](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/2a8538c2e2d4687953a86c422c7c623cfd022880). The separate DFlash test used [Qwen3.5 4B Q4_K_M with its BF16 projector](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d974efc48399cb58957ad49c8b26bf5a109c) and the [Q4_K_M DFlash draft](https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF/tree/a79bafa7f383f8627f925250f547fe1ebbc43ff6). The 4B trial placed some layers and the image projector on the CPU.

| Check | Baseline | Trial stack |
| --- | --- | --- |
| Gemma edited text, projector loaded | 120 tokens evaluated | 1 token evaluated |
| Gemma switches from an image-containing prompt to text | 218 tokens evaluated | 218 tokens evaluated. The next text-only edit again evaluated 1 token. |
| Gemma restores a saved slot and branches beyond the SWA window | 0 tokens reused | 301 tokens reused, matching the live slot. Generated tokens agreed. |
| Qwen repeats the same seeded MTP request after a different seed | Drafted/accepted counts varied between 146/45 and 143/46. Sampled tokens matched. | All three same-seed runs produced 146/45 with the same sampled tokens, with sharing enabled or disabled. |
| Qwen 4B vision with DFlash | Text drafted 87 tokens. The image request returned HTTP 500. | Text still drafted 87 tokens, and the image request answered “red” with buffer sharing enabled and disabled. |
| Qwen hits the Responses output limit | `completed` in JSON and SSE | `incomplete` in both, with `max_output_tokens` in JSON |
| Qwen edited prefix and fresh prefill | The edited request reused 314 tokens and matched the fresh output. | The same 314-token reuse and matching output. This is a regression check for recurrent checkpoints. |

With sharing enabled, Qwen's two schedulers used one 11.46 MiB CUDA compute buffer. With sharing disabled on the same build they used 11.46 + 6.57 MiB. Gemma likewise used one 18.27 MiB buffer in the sharing run, compared with 18.27 + 4.00 MiB on the baseline. For Qwen 4B DFlash the two schedulers shared one 244.70 MiB buffer, compared with 244.70 + 48.41 MiB with sharing disabled on the same build. These are compute-buffer figures, excluding model weights and KV caches.

Eight selected CTest targets passed, including the Gemma tool parser, schema grammar, Responses server component, n-gram draft cache, and allocator coverage. The sliding-window rollback regression passed on a synthetic Gemma fixture. All 24 Aevonix tests passed. A separate Gemma E2B run with MTP, shared buffers, and a synthetic FlashAlign projection preserved isolation across profile strengths 0, 0.5, and 1. The Qwen 0.8B checkpoint gave the same incorrect arithmetic answer in both builds, so the trial scores engine behavior separately from answer quality.

## Open upstream candidates

### Status update for earlier watchlist (2026-12-28)

- **Merged upstream into `126f6a9`:** [#33473](https://github.com/ggml-org/llama.cpp/pull/33473) (borrow prefill scratch for MoE cache), [#34267](https://github.com/ggml-org/llama.cpp/pull/34267) (CPU MoE share within graph), [#34318](https://github.com/ggml-org/llama.cpp/pull/34318) (`--moe-cache-fit`), [#34386](https://github.com/ggml-org/llama.cpp/pull/34386) (tile `ssm_conv_state` fusion), [#34215](https://github.com/ggml-org/llama.cpp/pull/34215) (BF16 `SSM_CONV` and GDN q/k/v), [#33019](https://github.com/ggml-org/llama.cpp/pull/33019) (split gate/up small-k MMVQ), [#31234](https://github.com/ggml-org/llama.cpp/pull/31234) (`q4_0`/`q8_0` K/V tile kernel), and [#34122](https://github.com/ggml-org/llama.cpp/pull/34122) (RMSNorm `q8_1` fusion).
- **Closed without merging:** [#33946](https://github.com/ggml-org/llama.cpp/pull/33946) (layer-wise host MoE prefill) and [#34389](https://github.com/ggml-org/llama.cpp/pull/34389) (capture prompt graphs on receiving GPUs).

### New high-leverage performance PRs (NVIDIA SM 86/89, multi-GPU, Zen 5)

| PR and tip | Target | Reported evidence (PR author) |
| --- | --- | --- |
| [#35868](https://github.com/ggml-org/llama.cpp/pull/35868) · `a1d25191b076` (open, mergeable) | CUDA `fattn-vec` (`q8_0`/`q4_0`/BF16/FP8 KV) | Vectorized quantized K/V reads + GQA head grouping. `+17.7%` to `+111.2%` long-context decode on Qwen3-VL-8B (`16k–128k`, RTX 5080); `+7.3%` to `+30.5%` on hybrid Qwen3.8-27B (`32k–128k`). |
| [#35948](https://github.com/ggml-org/llama.cpp/pull/35948) · `7e85b7a26fc2` (open) | CUDA `sm_86`/`sm_89`/`sm_120` `DKQ=512` FA | 2-stage `cp.async` pipelining for `DKQ=DV=512` MMA FlashAttention. Measured directly on RTX 3090 (`sm_86`): `+11.3%` to `+13.8%` prefill on Gemma 4 26B A4B (`d32768`), `+7.2%` to `+8.5%` on Gemma 4 E4B. |
| [#34310](https://github.com/ggml-org/llama.cpp/pull/34310) · `e6bc5a3e91d8` (open, mergeable, updated 2026-12-28) | CUDA quantized MoE MMQ (`Q4_K`/`Q5_K`/`IQ4_XS`) | Two-stage `cp.async` pipelined MoE MMQ with expert-ordered tiles. `+6.3%` to `+8.4%` prefill on Qwen4-35B-A3B `UD-Q4_K_M`. |
| [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) · `755cb27fe3db` (draft, mergeable, updated 2026-12-25) | CUDA Ada/Ampere quantized MMA FA (`q8_0`/`q4_0`/`f8_e4m3`) | Eliminates f16 KV scratch copy (`~0.5–1 GiB/GPU` saved on Ada `sm_89`). `+7%` to `+29%` vs best master route (`+61%` to `+79%` same-route at 64k–171k). Check overlap with `#35868` before combining. |
| [#34493](https://github.com/ggml-org/llama.cpp/pull/34493) · `f54bde9a8173` (open, mergeable) | CUDA Ada (`sm_89`, RTX 4080) | Lowers Ada FA MMA threshold from 8192 to 4096 for GQA 8 / 2 KV heads (`-0.9%` to `-3.7%` decode latency on L4/L20/4090). |
| [#33767](https://github.com/ggml-org/llama.cpp/pull/33767) · `c7d814559c2d` (open, mergeable) | Multi-GPU `-sm layer` + MTP | Disables pipeline parallelism on the MTP draft context (`~170 MiB` VRAM saved, `+10%` to `+38%` PP at 24k–96k on 2-GPU). |
| [#34444](https://github.com/ggml-org/llama.cpp/pull/34444) · `5f8822b3e272` (open, mergeable) | Multi-GPU / RPC weight upload | Concurrent split-weight upload across backends via `set_tensor_2d_async`. |
| [#33283](https://github.com/ggml-org/llama.cpp/pull/33283) · `c640b83a6f11` (open, conflicting) | Asymmetric dual-GPU MoE cache | Adds `--moe-cache-split` to proportion MoE cache independently of `--tensor-split` (4080 16 GB + 3060 12 GB). |
| [#34808](https://github.com/ggml-org/llama.cpp/pull/34808) · `8247a31aec13` (open, mergeable) | CUDA GDN models (`qwen35`/`qwen35moe`/`qwen4exp`) | Fused gated RMS norm (`+0.5–2.4%` prefill). |
| [#34926](https://github.com/ggml-org/llama.cpp/pull/34926) · `5d0b1868a9e9` (open, conflicting) | CUDA Q8_0 KV cache writes | Parallelized F32→Q8_0 `SET_ROWS` (`+1.5%` to `+2.7%` PP4096 on RTX 4090). |
| [#36016](https://github.com/ggml-org/llama.cpp/pull/36016) / [#36014](https://github.com/ggml-org/llama.cpp/pull/36014) | CUDA decode fusions (Qwen4-35B-A3B) | Shared expert gate + GDN gated norm + SILU/SCALE (`+2%` to `+3%` decode on Qwen4-35B-A3B). |
| [#30489](https://github.com/ggml-org/llama.cpp/pull/30489) · `730f0425773c` (open, conflicting) | CUDA MMQ prefill | Fuses GLU into Q8_1 activation quantization for down-projection MMQ. |
| [#35006](https://github.com/ggml-org/llama.cpp/pull/35006) · `181961d5991b` (open, conflicting) | CUDA dense MMQ prefill | Reuses RMSNorm Q8_1 packed activations in dense MMQ. |
| [#34075](https://github.com/ggml-org/llama.cpp/pull/34075) · `73603f530580` (open, mergeable) | CUDA `qwen4exp` QSA (`q4_0` KV) | Sparse FA decode row converter for `q4_0` KV (`51 → 96 tok/s` at 131k on RTX 3090). |
| [#29397](https://github.com/ggml-org/llama.cpp/pull/29397) · `51073eff8f59` (open, conflicting) | Zen 5 AVX-512 VNNI+VBMI (`Q4_K`) | `Q4_K` 8x8 repack GEMM (`380.5 → 568.1 tok/s` pp512 on Ryzen AI MAX+ 395). |
| [#33331](https://github.com/ggml-org/llama.cpp/pull/33331) · `019b57a447bd` (open, mergeable) | Zen 5 AVX-512 VBMI/VNNI (`IQ2`/`IQ3`) | `1.15×–2.3×` faster single-thread `vec_dot` for `IQ2_*`/`IQ3_*`. |
| [#30036](https://github.com/ggml-org/llama.cpp/pull/30036) · `40288286c4fd` (open, mergeable, updated 2026-12-27) | Zen 5 AVX-512 VNNI (`Q8_0`/`Q4_0`) | 16x4 `vpdpbusd` repack kernels. |
| [#35985](https://github.com/ggml-org/llama.cpp/pull/35985) · `9e157db673ab` (open) | Zen 5 AVX-512 (`NVFP4`/`MXFP4`) | Native AVX-512 `sgemm` and `vec_dot` for FP4 formats. |
| [#35550](https://github.com/ggml-org/llama.cpp/pull/35550) · `6bcfeac69f8d` / [#35106](https://github.com/ggml-org/llama.cpp/pull/35106) · `8c628fb0caaf` | CPU FlashAttention | Tiled FA for 2–63 token batches (speculative/chat) and quantized split-KV decode. |

### Newer prefill and MoE leads

| Candidate and inspected tip | Apply check on upstream and FlashAlign | What the evidence supports |
| --- | --- | --- |
| [#33946 · Layer-wise prefill for host MoE experts](https://github.com/ggml-org/llama.cpp/pull/33946) · `904728e090ec` · draft | Conflicts in `src/llama-context.cpp` and `src/llama-moe-cache.cpp` | Highest upside for long Qwen MoE prompts with CPU-resident experts. It stages expert weights once per batch per layer group. At pp16384, the author reported 707 → 5490 tok/s at ubatch 1024. Their faster stock configuration reached 2366 tok/s at ubatch 4096. An independent RTX 5080 Q4 run reported 1535 → 3664 at ubatch 1024, with stock reaching 3301 at ubatch 4096. The author's Q8 test used about 1.6 GiB of staging for group 1 or 6.4 GiB for group 4, outside automatic memory fitting. Batch cancellation and multi-GPU behavior are open points. Supports `qwen35moe` and `qwen4exp`. The author suggested pursuing #33473 first. |
| [#33473 · Borrow prefill scratch memory for MoE decode cache](https://github.com/ggml-org/llama.cpp/pull/33473) · `3878802fa14c` | Conflicts in `src/llama-moe-cache.cpp` and `tests/test-llama-archs.cpp` | Reuses idle prefill scratch when generating with the MoE cache enabled. The author reports 12% faster decode on a 5090 with Qwen3.8-Flash-Next and an 18.5 GB expert cache. A short 64-token run regressed by about 3% while the cache refilled. The review asks for tests in the new MoE cache suite. |
| [#34267 · Keep CPU expert-cache misses inside the graph](https://github.com/ggml-org/llama.cpp/pull/34267) · `eff34ec5a5ba` · draft | Conflicts in `ggml/src/ggml-cuda/internal-ops.cu` | About 9% lower decode time in one PRO 6000 test with a 3300 MiB cache and CPU share 0.5. The path needs two free CPU threads. It does little when CPU share is zero. |
| [#34386 · Tile the CUDA state-space convolution for prefill](https://github.com/ggml-org/llama.cpp/pull/34386) · `d2e880937326` | Applies | Small alternative for the local Qwen hybrids. The author measured up to 3.9% faster Qwen3.5-9B prefill on an RTX 4070 Super at ubatch 2048, with unchanged decode and perplexity in that test. |
| [#34215 · Add BF16 state-space convolution and delta-net inputs](https://github.com/ggml-org/llama.cpp/pull/34215) · `038b4ba8e239` | Applies | The quoted 8–9% DGX Spark gains used a separate graph prototype. The current PR adds operator support, so wait for the model graph change before running an end-to-end comparison. |

### First trials

| Candidate and inspected tip | Apply check | Why trial it here |
| --- | --- | --- |
| [#34213 · Reset MTP state between fresh requests](https://github.com/ggml-org/llama.cpp/pull/34213) · `16d749acb152` | Applies | Small correctness fix when using native MTP. The author reproduced request-order-dependent drafts at a fixed seed and added a regression test. Repeat uncached and cached requests on the local Qwen MTP and a Gemma MTP pair with their matching heads. |
| [#31621 · Reuse shifted text prefixes with a vision projector loaded](https://github.com/ggml-org/llama.cpp/pull/31621) · `ba407159aca1` | Applies | Good match for the local Gemma vision server. An edited E4B text prompt dropped from 350 ms to 40 ms in the author's RTX 3080 Laptop test. Test edited text with the E2B projector loaded, then alternating text and image requests. For Gemma, KV shifting requires `--swa-full`, which adds VRAM use. |
| [#29397 · AVX-512 VNNI + VBMI for Q4_K repack GEMM](https://github.com/ggml-org/llama.cpp/pull/29397) · `51073eff8f59` | Applies | The strongest CPU candidate for this Zen 5 build. The author's Ryzen AI MAX+ 395 went from 381 to 568 tok/s on Q4_K_M pp512 and remained at 41.2 tok/s on tg64. Measure CPU prefill and CPU-offloaded layers. The diff targets the repacked GEMM path. |
| [#34202 · Share compute buffers between target and draft contexts](https://github.com/ggml-org/llama.cpp/pull/34202) · `c4b0ddd3984a` | Applies | Potentially useful on the 12 GB card with MTP, DFlash, or a matching external draft. The author recovered 137 MiB in DFlash and about 650 MiB in one MTP configuration. The schedulers must use the same devices and buffer types, and pipeline parallelism disables sharing. Compare VRAM and accepted drafts with `LLAMA_SHARE_COMPUTE_BUFFERS=0` and with sharing enabled. |
| [#33019 · Small-row CUDA matvec](https://github.com/ggml-org/llama.cpp/pull/33019) · `73728b85d22f` | Applies | Tested by the author on the same RTX 3060 and CUDA 13.5. Qwen2.5 3B Q3_K_M rose from 115 to 139 tok/s. The 3B Q4_K_M, 8B models, and OLMoE were essentially flat. A focused two-file experiment for small models and eligible quants. |
| [#34228 · Parse standard JSON strings in Gemma 4 tool calls](https://github.com/ggml-org/llama.cpp/pull/34228) · `f5ca60aa2ce7` | Applies | Test if Gemma serves tools. The PR covers tool string arguments and streaming, including escaped text streamed in fragments. The author forced the affected syntax on E2B. The incident involved 12B, which the author did not test. |

These six diffs also passed an individual apply check against the FlashAlign tree. Build and test each independently before combining them. In particular, both the shared scheduler and FlashAlign manage graph lifetime, which warrants an additional profile-eviction test if they are combined.

### Workload-specific candidates

| Candidate and inspected tip | Apply check | When it earns a trial |
| --- | --- | --- |
| [#31802 · Fuse quantized CUDA KV dequantization into Flash Attention](https://github.com/ggml-org/llama.cpp/pull/31802) · `df5adf0122d9` · draft | Applies | Long-context Qwen and Gemma with eligible Q8_0, Q4_0, or FP8 KV and the matching kernel route. The author reports about 0.5–1 GiB/GPU scratch savings on some Ada configurations. For dense 27B, the reported decode gain at deepest tested context was 79% against the same unified-KV path and 7% against the faster upstream route. Use `GGML_CUDA_FATTN_MMA_FUSED=0` as an extra control and verify actual dispatch. |
| [#34389 · Capture prefill CUDA graphs on receiving GPUs](https://github.com/ggml-org/llama.cpp/pull/34389) · `97db144b7b92` | Applies | Relevant to long prompts on layer-split hybrid Qwen models across the 4080 and 3060. The author measured +15% at 8k and +26% at 16k with an ubatch of 2048 on four V100s over NVLink. Cold graph setup can cost time, and the author did not test an NCCL build. Compare cold and warm prefill on our PCIe pair when both cards are free. |
| [#34075 · Q4_0 sparse CUDA KV row conversion](https://github.com/ggml-org/llama.cpp/pull/34075) · `73603f530580` | Applies | A one-file diff for the newer `qwen4exp` QSA models. On an RTX 3090 the author went from 51 to 96 tok/s at 131k context, almost matching Q8_0 KV. Existing `qwen35` and Gemma checkpoints do not use that QSA route. Benchmark upstream Q8_0 first. |
| [#34480 · Sparse CUDA attention fallback on low VRAM](https://github.com/ggml-org/llama.cpp/pull/34480) · `58fa2c7ed777` | Applies | A capacity test for Qwen4 QSA. The author could load Qwen4 at 196k on a 5060 + 3060 pair where baseline allocation failed. The fallback can cost prefill speed. GLM shares parts of the patch and lacked real-weight validation in the report. Test only after reproducing a sparse-context OOM. |
| [#34270 · Keep valid draft-simple KV rows](https://github.com/ggml-org/llama.cpp/pull/34270) · `ce7cdb98eb63` | Applies | For a single external `draft-simple` implementation with partial KV removal. The reported +12.4% came from a PRO 6000. Greedy samples agreed, and 299 of 300 same-seed sampled cases agreed on that GPU. Test with a compatible external draft before considering it for sampled serving. |
| [#34319 · Fix DFlash/DFlash2 image requests](https://github.com/ggml-org/llama.cpp/pull/34319) · `d5bb2d0f8c96` | Applies | Relevant if a vision-capable Qwen server uses DFlash. The author reproduced and fixed a Qwen4 image request returning HTTP 500 on Metal. Repeat the image case on CUDA and verify that text still drafts. |
| [#24156 · Reclaim mmap pages after CPU repacking](https://github.com/ggml-org/llama.cpp/pull/24156) · `10a3f96b7ef9` | Applies | Useful when the host runs several models or retains substantial CPU-resident weights. Linux RSS decreased after load in the author's tests, including about 13 GiB on CPU Qwen3-30B-A3B. Peak loader RSS and full GPU offload did not improve. Compare PSS/RSS, page faults, and warm inference under host-memory pressure. |

### Watch list

- **MoE host offload.** Upstream can already compute a share of expert-cache misses on the 9950X. Try the upstream tuning script and establish a fixed CPU-share baseline against the local Qwen MoE before comparing forks. [#33283](https://github.com/ggml-org/llama.cpp/pull/33283) is attractive for the unequal cards because it sizes the per-device expert cache separately from the model split. Its diff conflicts on this base. [#34318](https://github.com/ggml-org/llama.cpp/pull/34318) is draft, stacked on open [#34267](https://github.com/ggml-org/llama.cpp/pull/34267), and also needs a rebase. The larger adaptive offload draft [#30971](https://github.com/ggml-org/llama.cpp/pull/30971) conflicts across the GPU, CPU, and scheduler code. [Upstream MoE cache guide](https://github.com/ggml-org/llama.cpp/blob/e3473aa5c01f53482aaa1bb5174e26673faf2ccf/docs/moe-cache.md)
- **Disk prompt caching.** Draft [#32303](https://github.com/ggml-org/llama.cpp/pull/32303) applies. Its alternative [#34409](https://github.com/ggml-org/llama.cpp/pull/34409) conflicts and adds a default quota plus startup LoRA metadata. A workable trial needs two-restart tests with the same prefix, measurement on the chosen disk, and adapter/cache separation. FlashAlign's existing lifecycle intentionally relies on an in-memory cache.
- **Other CUDA kernels.** [#31234](https://github.com/ggml-org/llama.cpp/pull/31234) applies and was compiled by the author on Ampere and Ada. The new tile dispatch preference targets RDNA shapes, so the evidence for a gain here is weak. [#34310](https://github.com/ggml-org/llama.cpp/pull/34310) applies and reports about 6–8% faster selected MoE prefill cases on DGX Spark. [#34122](https://github.com/ggml-org/llama.cpp/pull/34122) applies and reports small Blackwell decode gains. It does not run with `GGML_CUDA_GRAPH_OPT=1`. Both need independent SM 86/89 results. The host-mapped sparse KV path [#33774](https://github.com/ggml-org/llama.cpp/pull/33774) applies and targets QSA models at unusually long contexts. Its main published comparison used Windows and an RTX 5070 Laptop.
- **Other CPU and speculative work.** [#30036](https://github.com/ggml-org/llama.cpp/pull/30036) applies and has a 9950X result for Q4_0/Q8_0 repacking. [#33343](https://github.com/ggml-org/llama.cpp/pull/33343) applies, but its fast path targets AVX-VNNI without AVX-512, so #29397 is the relevant Q4_K patch. Draft [#30196](https://github.com/ggml-org/llama.cpp/pull/30196), draft [#25144](https://github.com/ggml-org/llama.cpp/pull/25144), and diffusion self-speculation [#31732](https://github.com/ggml-org/llama.cpp/pull/31732) conflict. Adaptive MTP [#27210](https://github.com/ggml-org/llama.cpp/pull/27210) closed without merging.

## Community builds to compare separately

| Project | Where it might help | What to measure |
| --- | --- | --- |
| [tandem.cpp](https://github.com/ewhacc/tandem.cpp) · [`v0.7.3` (`b22c7816ae`)](https://github.com/ewhacc/tandem.cpp/releases/tag/v0.7.3) | Linux CUDA MoE models with experts in system RAM or on disk. Its single-user expert cache and overlapped CPU/GPU work are a fit for a 16 GB or 12 GB card with the 9950X. (Updated from `6bf15136c20b` on 2026-12-18.) | Compare the same MoE and quant against current upstream with expert caching and CPU share tuned, at matching context, RAM, and layer placement. Keep approximate expert skipping disabled for the comparison. Reference the author's [per-model results](https://github.com/ewhacc/tandem.cpp/blob/main/docs/results.md). |
| [llamAmpere](https://github.com/JakeATX/llamAmpere) · [`v0.9.4.1` (`fde14de97d`)](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9.4.1) | Ampere-specific long-context attention, KV formats, and speculative decoding. The author documents a 12 GB configuration, with much of the headline testing on 3090-class cards. (Updated from `v0.8.2.3` on 2026-12-28.) | Compare one 3060 with its memory held constant. Separate the effects of quant, KV codec, and draft configuration from kernel speed. Use an independent build because the fork bundles these changes. |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · `4502d8ede3` | Specialized quant and CPU/MoE kernels. A useful reference for host offload and model-specific kernel work. (Updated from `29158b37a74d` on 2026-12-28.) | Use a separate checkout and a quant both builds can load. Fork-only quant or model-format differences make a speed ratio hard to attribute to an individual patch. |

## Baseline and test order

The November audit's few-row CUDA MMQ [#31533](https://github.com/ggml-org/llama.cpp/pull/31533) and CPU MoE cache misses [#30966](https://github.com/ggml-org/llama.cpp/pull/30966) have merged. The current upstream tree also includes [tensor parallelism #19378](https://github.com/ggml-org/llama.cpp/pull/19378), [Q8_0 sparse CUDA decode #33682](https://github.com/ggml-org/llama.cpp/pull/33682), expert replacement policies, and native MTP and DFlash. Use the existing paths as controls. Keep layer split as the mixed-GPU baseline. Communication patterns, supported KV formats, and memory fitting differ with tensor split. [Upstream multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/e3473aa5c01f53482aaa1bb5174e26673faf2ccf/docs/multi-gpu.md)

1. Use the E2B on the 3060 for the projector cache and tool parser tests. Use a compatible Qwen or Gemma MTP model to check request repeatability before and after #34213.
2. Run #29397 CPU-only with an eligible Q4_K_M model at pp512 and pp2048, then include tg128 as a control. Try #33019 separately on eligible small CUDA models.
3. Test #34202 with a matched single-GPU draft and target before dual-GPU trials. For larger Qwen and Gemma profiles, measure #31802 and #34389 independently at fixed context depths and offload settings.
4. Build baseline and candidate from the same revision with the native recipe flags. Interleave repeated runs. Record the exact upstream base and patch tip, GPU UUIDs, flags, model hash, KV types and placement, uncached prefill, prompt-cache reuse, decode rate, accepted drafts, and peak GPU/host memory. Confirm deterministic output or characterize any sampling differences before deciding whether to offer a patch as an opt-in build.

The first trials have clean source diffs and concrete local workloads. Package integration can follow once one of those trials demonstrates a meaningful gain or reproduces and fixes a correctness problem.
