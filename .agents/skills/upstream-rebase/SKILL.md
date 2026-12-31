---
name: upstream-rebase
description: "Use when moving this repo's llama.cpp patch series to a new upstream master or commit. Covers fetching/recording the new baseline, replaying the flat patch series in an isolated tree, resolving conflicts while preserving documented local fixes, retiring patches that upstream mainlined, updating PKGBUILD checksums/.SRCINFO/ledger/docs, and running the correctness gate. Trigger phrases: sync upstream, rebase patches, refresh package, conflict in arch/patches, retire patch, upstream bumped."
---

# Upstream rebase / patch-series refresh

You are operating on `/srv/build/llama-cpp-build`: a flat local patch series applied by
`arch/PKGBUILD` on top of upstream `ggml-org/llama.cpp`. Read `AGENTS.md` first — its
non-negotiables are binding. This skill is the repeatable procedure; the ledger is
`arch/patches/README.md`.

## Ground rules

- **Never silently drop a patch, hunk, or local fix.** Resolve or adapt it; retire only
  when upstream genuinely absorbed the whole intent (including local fixes) and record it.
- **Never disturb the live environment** (running models, GPUs, installed packages,
  evidence dirs under `arch/src/investigate-*`) without explicit permission.
- **Never run `just pkg` / `just fetch` while holding a pinned test.** `just fetch` moves
  the shared shallow mirror `arch/src/llama.cpp-git`. Use isolated scratch dirs instead.
- Don't commit unless the user asks.
- Correctness is the gate; a compile is not evidence.

## Procedure

### 0. Snapshot current state

```sh
git status --short
git log -1 --oneline
grep -n '^pkgver=' arch/PKGBUILD
git -C arch/src/llama.cpp-git log -1 --format='%H %s'
.agents/skills/upstream-rebase/scripts/check-patch-sums.sh
just verify
```

Record: current upstream pin (from `pkgver` and README refresh table), patch count,
whether the working tree has uncommitted changes. Never start from a dirty tree without
noting what's there.

### 1. Get the new upstream commit (isolated)

Check latest upstream without moving the shared mirror:

```sh
git ls-remote https://github.com/ggml-org/llama.cpp.git refs/heads/master
```

To pull one exact commit into scratch (shallow, isolated):

```sh
work=/tmp/llama-rebase-$(date +%Y%m%d)
git init -q "$work"
git -C "$work" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$work" fetch --depth=1 origin <upstream-sha>
git -C "$work" checkout -q FETCH_HEAD
git -C "$work" log -1 --format='%H %ci %s'
```

Only run `just fetch` when you are ready to move the shared mirror to latest master and
no pinned experiment depends on it.

Also diff the delta between old pin and new commit (`git log --oneline <old>..<new>`
if history is available, or `compare` API) and note commits touching files your patches
modify.

### 2. Replay the series, rebase one conflict at a time

Fast check with the replay script (clones from the shared mirror, fetches the commit if
missing, applies in `_patches` order, compares tree to package build source):

```sh
.agents/skills/upstream-rebase/scripts/replay-patch-series.sh <upstream-sha> /tmp/llama-replay-$(date +%s)
```

If a patch fails, continue manually in that kept scratch worktree:

```sh
# inspect failure
git -C "$work" status --short
git -C "$work" diff --name-only --diff-filter=U
# resolve with the original patch as the semantic reference
git -C "$work" apply --3way --index /srv/build/llama-cpp-build/arch/patches/<patch>
# edit conflicted files, then:
git -C "$work" add <files>
git -C "$work" diff --cached --check <pre-tree>
git -C "$work" diff --cached <pre-tree> > /tmp/rebased/<patch>
```

(`<pre-tree>` = `git -C "$work" write-tree` captured before applying that patch; the full
`rebase.sh` / `refresh.py` helpers in `arch/src/investigate-408507/` show the same flow
and are safe to crib from, but they are untracked scratch and may reference old paths.)

Rules while resolving:
- Compare the **old vs new patch diff** for semantic drops. A clean `git apply` does not
  prove intent survived: upstream may add a field, rename a variable, or change a loop
  bound that makes an old hunk a no-op.
- Re-read the patch file before/after and keep its size/scope focused.
- Check the local-fix list in `AGENTS.md` "Local fixes that must survive rebases" and the
  "Rebase details" table at the top of `arch/patches/README.md` for every patch you touch.
  Re-validate the affected kernel/op; don't just trust context matching.
- Known traps: Dory2 GDN test signature, Dory2 Vulkan 128-byte push-constant limit,
  OLALA vs HY V4 Next DFly tensor-map entries, SenseNova anchor on `llama_model_qwen35`,
  FlashAlign prompt-cache context size + dynamic CPU backend, GGUF writer 4D dims,
  `#36388` `__cvta_generic_to_shared` ldmatrix addresses, `#35868` pre-Ada f8_e4m3 gate,
  `#34607` ncols1 / bias_indexed guard, `#31802` nstages/dense DKQ/bias_indexed rules.

### 3. Retirement audit (is any patch now mainlined?)

For each patch in `_patches`, before rebasing or after a clean apply:

1. Search upstream commits for the PR number / marker:
   `git -C "$work" log --all --grep='#<pr>' --oneline` (use full history clone if the
   shallow tail is insufficient), or inspect GitHub PR state/merge commit via API.
2. Try reverse-apply against the unpatched upstream tree:
   `git -C "$work" apply --reverse --check arch/patches/<patch>` — clean reverse means
   the diff's content is already present, but it does **not** cover local additions.
3. Verify every local fix listed for that patch is present in the new upstream code
   (grep the actual symbols/guards). Only retire if upstream covers all of it.
4. When retiring: remove from `_patches` **and** the matching `_patch_sums` entry, delete
   the patch file, add a line to the README "Retired patches" section with the upstream
   commit/PR, and check `NOTICE.md` for license/provenance impact.

If only part of a patch is upstream, shrink the patch to the remaining local delta
instead of replacing it wholesale.

### 4. Update metadata and docs

1. Recompute checksums after editing/adding/removing patches:

   ```sh
   .agents/skills/upstream-rebase/scripts/check-patch-sums.sh
   ```

   Fix `_patch_sums` in `arch/PKGBUILD` in the same order as `_patches` (the script prints
   the new sha256 for drifted entries). Order must match `_patches`.
2. Update `pkgver` in `arch/PKGBUILD` (`<committer-unix-ts>.<short-sha>`; `pkgver()` in
   the recipe derives it from the checkout — compute with `git -C "$work" show -s
   --format='%ct %h' HEAD`). Bump `pkgrel` only if needed.
3. `just srcinfo` to regenerate `arch/.SRCINFO`.
4. Update `arch/patches/README.md`:
   - new "Package refresh on <date>" top section with target commit, patch count, table
     of conflict resolutions and the local fixes preserved;
   - validation results for the new baseline (exact numbers from step 6);
   - retire/deferred sections if touched.
5. Update the "Current state snapshot" section in `AGENTS.md` (baseline hash, package
   version, patch count, validation summary).
6. Update `README.md` if user-facing build/usage details changed; `NOTICE.md` if
   licenses/provenance changed.
7. `just verify` (syntax, justfile format, `.SRCINFO` diff, whitespace).

### 5. Package build and correctness gate

Build with `BUILD_JOBS=8 just pkg build` (see the `optimized-build` skill for details;
a clean CUDA compile is ~15–20 min). Then run the full gate in the
`validate-patch-series` skill:

1. metadata + checksums + `just verify`;
2. clean replay tree hash equals package build source tree hash;
3. CPU CTest (expected 74/74 on the 7d9b57b baseline — expect the new count, report actual);
4. gguf-py pytest (expected 17 passed, 3 CLI round-trips need `LLAMA_TEST_QUANTIZE_BIN`);
5. offline server tests (expected 14 passed: 11 disk cache + 2 cache_reuse_mtmd + 1 MTP);
6. package smoke on both GPUs (CUDA probe + sanitizer + `GATED_DELTA_NET` +
   `llama-completion` parity).

If working on a pinned experiment, do not move the shared mirror; build from a scratch
copy of the recipe with isolated `SRCDEST`/`BUILDDIR`/`PKGDEST` (see `optimized-build`).

### 6. Report to the user

Include, concisely:
- upstream commit (full sha + date + subject) and old → new delta summary;
- patch count before → after; list of rebased patches and what each conflict was;
- retired patches and why (upstream PR/commit);
- local fixes verified;
- exact commands + results for each validation level, and anything skipped/unverified;
- package filenames and versions built;
- whether anything was installed (default: no) and any uncommitted tree state.

Never invent a benchmark number or test pass. If a level was not run, say so.
