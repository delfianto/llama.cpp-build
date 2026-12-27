# Upstream HEAD, Zen 5, and only the CUDA GPUs installed in this machine.
arch_dir := justfile_directory() / "arch"
source_dir := arch_dir / "src"
build_dir := source_dir / "build"
package_dir := arch_dir / "pkg"
mirror := source_dir / "llama.cpp-git"
checkout := build_dir / "llama.cpp-git/src/llama.cpp-git"
source_url := "https://github.com/ggml-org/llama.cpp.git"

_default:
    @just --list --unsorted

# Fetch current upstream master into a shared shallow source cache.
fetch:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p "{{ source_dir }}"
    if [[ ! -d "{{ mirror }}" ]]; then
        git clone --bare --depth=1 --single-branch --branch master "{{ source_url }}" "{{ mirror }}"
    fi
    git -C "{{ mirror }}" remote set-url origin "{{ source_url }}"
    git -C "{{ mirror }}" fetch --depth=1 --no-tags origin +refs/heads/master:refs/heads/master
    git -C "{{ mirror }}" symbolic-ref HEAD refs/heads/master
    git -C "{{ mirror }}" log -1 --format='%h %s'

# Build and optionally install split Arch packages (target: all|ggml|cpu|cuda|vulkan|llama).
pkg action="build" target="": fetch
    #!/usr/bin/env bash
    set -euo pipefail
    export SRCDEST="{{ source_dir }}" PKGDEST="{{ package_dir }}" BUILDDIR="{{ build_dir }}"
    action={{ quote(action) }}
    target={{ quote(target) }}
    usage='Usage: just pkg [build|install] [all|ggml|cpu|cuda|vulkan|llama] (action defaults to build)'
    if [[ -z $target ]]; then
        case $action in
            all|ggml|cpu|cuda|vulkan|llama) target=$action; action=build ;;
            *) target=all ;;
        esac
    fi
    case $action in
        build|install) ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
    case $target in
        all|ggml|cpu|cuda|vulkan|llama) ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
    # makepkg's plain git fetch cannot update shallow roots in an existing checkout.
    if [[ -d "{{ checkout }}/.git" ]]; then
        git -C "{{ checkout }}" fetch --update-shallow
    fi
    makepkg -D "{{ arch_dir }}" --holdver --force
    if [[ $action == install ]]; then
        mapfile -t all_pkgs < <(makepkg -D "{{ arch_dir }}" --packagelist)
        selected=()
        for p in "${all_pkgs[@]}"; do
            base=$(basename "$p")
            case $target in
                all)
                    selected+=("$p")
                    ;;
                ggml|cpu)
                    [[ $base == ggml-git-* ]] && selected+=("$p")
                    ;;
                cuda)
                    [[ $base == ggml-git-* || $base == ggml-cuda-git-* ]] && selected+=("$p")
                    ;;
                vulkan)
                    [[ $base == ggml-git-* || $base == ggml-vulkan-git-* ]] && selected+=("$p")
                    ;;
                llama)
                    [[ $base == ggml-git-* || $base == llama.cpp-git-* ]] && selected+=("$p")
                    ;;
            esac
        done
        sudo pacman -U "${selected[@]}"
    fi

# Build split packages (alias for `just pkg build`).
build target="all": (pkg "build" target)

# Build and install split packages (all, ggml/cpu, cuda, vulkan, or llama).
install target="all": (pkg "install" target)

# Show expected split package filenames and build status.
list:
    #!/usr/bin/env bash
    set -euo pipefail
    export SRCDEST="{{ source_dir }}" PKGDEST="{{ package_dir }}" BUILDDIR="{{ build_dir }}"
    mapfile -t packages < <(makepkg -D "{{ arch_dir }}" --packagelist)
    for p in "${packages[@]}"; do
        if [[ -f "$p" ]]; then
            printf 'built   %s\n' "$p"
        else
            printf 'missing %s\n' "$p"
        fi
    done

srcinfo:
    cd arch && makepkg --printsrcinfo > .SRCINFO

# Check recipe syntax and metadata without compiling.
verify:
    bash -n arch/PKGBUILD
    bash -n arch/build-config.sh
    just --fmt --check
    cd arch && makepkg --printsrcinfo | diff - .SRCINFO
    git diff --check

# Keep sources; remove generated build trees and packages.
clean:
    rm -rf "{{ build_dir }}" "{{ package_dir }}"
