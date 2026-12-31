#!/usr/bin/env bash
# Replay the full patch series onto a clean upstream commit in an isolated worktree.
# Never moves arch/src/llama.cpp-git (the shared shallow mirror).
#
# Usage: replay-patch-series.sh <upstream-commit> [scratch-dir]
# Exit: 0 all patches applied (prints tree hash), 1 apply/build failure (prints failing patch)
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <upstream-commit> [scratch-dir]" >&2
    exit 2
fi
commit=$1
root=$(git rev-parse --show-toplevel)
mirror="$root/arch/src/llama.cpp-git"
patch_dir="$root/arch/patches"
pkg="$root/arch/PKGBUILD"
origin_url="https://github.com/ggml-org/llama.cpp.git"

if [[ -n "${2:-}" ]]; then
    work=$2
    if [[ -e "$work" ]]; then
        echo "Scratch dir already exists: $work (choose a fresh path)" >&2
        exit 2
    fi
else
    work=$(mktemp -d "${TMPDIR:-/tmp}/llama-patch-replay.XXXXXX")
fi

# Clone from the local mirror when possible (fast, offline), otherwise fetch the
# exact commit shallow from GitHub into the scratch clone.
git clone -q --shared --no-checkout "$mirror" "$work" 2>/dev/null || {
    mkdir -p "$work"
    git -C "$work" init -q
    git -C "$work" remote add origin "$origin_url"
}
if ! git -C "$work" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    git -C "$work" fetch --depth=1 -q "$origin_url" "$commit"
fi
git -C "$work" checkout -q --detach "$commit"

mapfile -t patches < <(sed -n '/^_patches=(/,/^)/p' "$pkg" | sed '1d;$d' | awk '{print $1}')
if [[ ${#patches[@]} -eq 0 ]]; then
    echo "FAIL: parsed no _patches entries from $pkg" >&2
    exit 1
fi

n=0
for patch in "${patches[@]}"; do
    n=$((n + 1))
    file="$patch_dir/$patch"
    if [[ ! -f "$file" ]]; then
        echo "FAIL [${n}/${#patches[@]}]: missing patch file $file"
        echo "scratch dir kept at $work"
        exit 1
    fi
    if ! git -C "$work" apply --index "$file" 2>"$work/.apply-error"; then
        echo "FAIL [${n}/${#patches[@]}]: $patch did not apply on ${commit}"
        sed 's/^/  /' "$work/.apply-error"
        echo "--- unmerged paths ---"
        git -C "$work" diff --name-only --diff-filter=U | sed 's/^/  /'
        echo "--- git status ---"
        git -C "$work" status --short | head -30
        echo "scratch dir kept at $work"
        exit 1
    fi
done
rm -f "$work/.apply-error"

tree=$(git -C "$work" write-tree)
echo "OK: ${#patches[@]}/${#patches[@]} patches applied on $commit"
echo "tree: $tree"

pkg_src="$root/arch/src/build/llama.cpp-git/src/llama.cpp-git"
if [[ -d "$pkg_src/.git" ]]; then
    pkg_tree=$(git -C "$pkg_src" write-tree 2>/dev/null || true)
    if [[ -n "$pkg_tree" ]]; then
        if [[ "$pkg_tree" == "$tree" ]]; then
            echo "package build source tree matches: $pkg_tree"
            rm -rf "$work"
            echo "scratch dir removed ($work)"
            exit 0
        fi
        echo "WARNING: package build source tree differs"
        echo "  replay:  $tree"
        echo "  pkg src: $pkg_tree"
        echo "scratch dir kept at $work"
        git -C "$pkg_src" status --short | head -20 | sed 's/^/  pkg-src /'
        exit 0
    fi
fi
echo "scratch dir kept at $work"
