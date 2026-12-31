#!/usr/bin/env bash
# Verify arch/PKGBUILD _patch_sums against arch/patches/*.patch.
# Usage: check-patch-sums.sh  (run from anywhere inside the repo)
set -euo pipefail
root=$(git rev-parse --show-toplevel)
pkg="$root/arch/PKGBUILD"

mapfile -t patches < <(sed -n '/^_patches=(/,/^)/p' "$pkg" | sed '1d;$d' | awk '{print $1}')
mapfile -t sums < <(sed -n '/^_patch_sums=(/,/^)/p' "$pkg" | sed '1d;$d' | tr -d "' " | awk '{print $1}')

if [[ ${#patches[@]} -eq 0 ]]; then
    echo "FAIL: parsed no _patches entries from $pkg" >&2
    exit 1
fi
if [[ ${#patches[@]} -ne ${#sums[@]} ]]; then
    echo "FAIL: ${#patches[@]} _patches entries but ${#sums[@]} _patch_sums entries" >&2
    exit 1
fi

fail=0
for i in "${!patches[@]}"; do
    f="$root/arch/patches/${patches[$i]}"
    if [[ ! -f "$f" ]]; then
        echo "MISSING ${patches[$i]}"
        fail=1
        continue
    fi
    if ! printf '%s  %s\n' "${sums[$i]}" "$f" | sha256sum -c --quiet - 2>/dev/null; then
        echo "DRIFT   ${patches[$i]} (updating checksum: ${sums[$i]} -> $(sha256sum "$f" | awk '{print $1}'))"
        fail=1
    fi
done

# Stale patch files not referenced by the recipe.
while IFS= read -r name; do
    found=0
    for p in "${patches[@]}"; do
        [[ "$p" == "$name" ]] && { found=1; break; }
    done
    if [[ $found -eq 0 ]]; then
        echo "ORPHAN  arch/patches/$name (not in _patches)"
    fi
done < <(cd "$root/arch/patches" && ls -1 *.patch 2>/dev/null)

if [[ $fail -ne 0 ]]; then
    echo "FAIL: patch checksums do not match _patch_sums" >&2
    exit 1
fi
echo "OK: ${#patches[@]}/${#patches[@]} patch checksums match _patch_sums"
