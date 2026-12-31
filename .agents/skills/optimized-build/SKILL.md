---
name: optimized-build
description: "Use when building the optimized Arch split packages or a quick incremental test build for this machine (Ryzen 9950X Zen 5 + RTX 4080 SM89 + RTX 3060 SM86 + Vulkan). Covers build profile facts, GPU/live-env safety checks, latest-upstream vs pinned-commit builds without moving the shared mirror, incremental CMake iteration, job pressure, and post-build verification. Trigger phrases: build packages, optimized build, makepkg, rebuild with patches, pinned build, BUILD_JOBS."
---

# Optimized builds (llama.cpp split packages)

Source of truth for flags: `arch/build-config.sh`. Recipe: `arch/PKGBUILD` (4 split
packages: `ggml-git`, `ggml-cuda-git`, `ggml-vulkan-git`, `llama.cpp-git`). Read
`AGENTS.md` first.

## Profile facts (don't change casually)

- Release; GCC `-O3 -march=znver5 -mtune=znver5 -mprefer-vector-width=512`;
  AVX-512/VBMI/VNNI/BF16; OpenMP; LTO; shared libs; dynamic backends in `/usr/lib/ggml`.
- CUDA archs `86-real;89-real;120`; CUDA graphs; all FA quant combos; NCCL; Vulkan;
  server/tools/mtmd; OpenSSL. RPC/BLAS/tests/examples/app OFF for the release package.
- `options=(!buildflags !lto !debug)` in PKGBUILD; profile is authoritative.
- Version format: `pkgver=<commit-unix-ts>.<short-sha>`, `pkgrel=N`.
- A clean CUDA build is ~15–20 minutes. `BUILD_JOBS=8 just pkg build` when 16 parallel
  CUDA compilations pressure the host.

## Safety before building / GPU tests

```sh
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,clocks.mem,clocks.sm --format=csv
ps -eo pid,etime,cmd | grep -E 'llama-server|llama-cli|llama-completion' | grep -v grep
```

- Do **not** kill model jobs, restart servers, reset GPUs, touch clocks/power, install
  packages, or run `just clean` while rollback artifacts/logs are still needed — unless
  the user asked.
- `ulimit -c 0` for deliberate stress runs.
- Never assume a live server is running the new package: check
  `llama-server --version` / installed package version vs `arch/pkg/` contents.

## Build recipes

### A. Latest upstream master (normal package refresh)

```sh
BUILD_JOBS=8 just pkg build
```

This runs `just fetch` first and **moves the shared shallow mirror**
`arch/src/llama.cpp-git` to latest upstream master. Only use when no pinned experiment
depends on the mirror staying put. Outputs packages under `arch/pkg/`; `just list` shows
built/missing and `makepkg -D arch --packagelist` prints full names.

Install is separate and requires explicit permission:

```sh
just install <all|ggml|cpu|cuda|vulkan|llama>
```

### B. Pinned commit / patched source (no mirror move)

`just pkg`/`just build` calls `fetch` and would move the mirror. For a pinned experiment
build in an isolated directory instead:

```sh
# 1. isolated checked-out source at exact commit + patch series
work=/tmp/llama-pinned-$(date +%Y%m%d)
git init -q "$work"
git -C "$work" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$work" fetch --depth=1 origin <commit>
git -C "$work" checkout -q FETCH_HEAD
for p in $(sed -n '/^_patches=(/,/^)/p' arch/PKGBUILD | sed '1d;$d' | awk '{print $1}'); do
  git -C "$work" apply --index "arch/patches/$p"
done

# 2a. Quick direct CMake build using the same profile (fast iteration, no package)
bash arch/build-config.sh "$work" "$work/build"
cmake --build "$work/build" --parallel 8

# 2b. Proper split packages from an isolated recipe copy
pkgdir=/tmp/pkg-pinned-$(date +%Y%m%d)
mkdir -p "$pkgdir"
cp -a arch "$pkgdir/arch"          # copy recipe + patches; keep .SRCINFO
# edit $pkgdir/arch/PKGBUILD: point source/srcdir or pre-seed $SRCDEST with the pinned tree
# simplest: pass env overrides when invoking makepkg from the repo root with a pinned source:
SRCDEST=/tmp/srcdest-pinned PKGDEST=/tmp/pkgs-pinned BUILDDIR=/tmp/build-pinned \
  makepkg -D <recipe-dir> --holdver --force
```

Do not move `arch/src/llama.cpp-git` itself. If you copy the recipe, remember `source`
and `prepare()` in PKGBUILD fetch/extract from `SRCDEST`; for pinned builds prime
`SRCDEST` with the pinned checkout/tarball name `llama.cpp-git` and confirm `pkgver()`
reports the pinned commit (`git show -s --format='%ct %h' HEAD`).

### C. Incremental edits to a patch during iteration

Keep one scratch source tree + CMake build dir (e.g. `$work` + `$work/build` above),
edit source, `cmake --build --parallel 8`; re-export patch diffs from git with
`git -C "$work" diff --cached` and update checksums. Only after the trial passes do a
full `BUILD_JOBS=8 just pkg build` + fresh-tree replay validation.

### D. Test build (CTest) is separate

The release package has `LLAMA_BUILD_TESTS=OFF` and LTO/CUDA on. The CPU CTest suite is a
separate CPU-only tree — see the `validate-patch-series` skill. Don't conflate a compile of
the release tree with test coverage.

## Flag changes (only when requested or trialed)

- Any change to `arch/build-config.sh` (compiler flags, `-march`, LTO, CUDA archs, FA quant
  list, OpenMP) must preserve correctness on existing workloads and be justified by
  measurements (interleaved runs) or a concrete requirement.
- Keep CUDA arch `86-real;89-real;120` unless the user asks; SM86 regression checks matter for
  the 3060.
- Keep `GGML_AVX512*` Zen 5 settings aligned with the CPU; don't set `GGML_NATIVE=ON`
  in the package profile without reason.
- After a flag change: rebuild, rerun metadata + CPU CTest + relevant GPU op tests
  (SM86 and SM89), and update `README.md` + `arch/patches/README.md` if the profile changed.

## Post-build checklist

- `just list` (or `ls arch/pkg/*.pkg.tar.zst`) and record exact split package filenames
  and `pkgver`.
- `just verify` still passes.
- If a full refresh: run the `validate-patch-series` gate (metadata, replay hash match,
  CTest, gguf-py, offline server, package smoke).
- Leave packages uninstalled unless the user says install. Report: revision built, commands,
  build job count, elapsed time if notable, package paths, tests run, what was skipped.
