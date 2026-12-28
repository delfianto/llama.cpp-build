# llama.cpp packages for Arch Linux

Build native Arch Linux packages for llama.cpp with an AMD Zen 5 CPU backend, NVIDIA CUDA, and Vulkan GPU backends. The recipe tracks upstream `master`, applies the local patch series, and produces four packages: `ggml-git`, `ggml-cuda-git`, `ggml-vulkan-git`, and `llama.cpp-git`.

The default profile targets AMD Zen 5 processors such as the Ryzen 9 9950X and NVIDIA GPUs with compute capability 8.6, 8.9, or 12.0, including the RTX 3060, RTX 4080, and RTX 50 series. The Vulkan backend is cross-vendor and also covers AMD RDNA3/4 and Intel GPUs. Run the build commands from the repository root as your normal user.

## Dependencies and build

```sh
sudo pacman -S --needed base-devel git just cmake ninja cuda nccl openssl vulkan-headers
just pkg
```

The [build profile](arch/build-config.sh) sets GCC `-O3`, `-march=znver5`, `-mtune=znver5`, a 512-bit vector preference, AVX-512/VBMI/VNNI/BF16, OpenMP, and LTO. CUDA targets are `86-real;89-real;120` (native SASS for RTX 3000 SM 86, RTX 4000 SM 89, and RTX 5000 SM 120, plus PTX `compute_120` for newer architectures). CUDA graphs, all supported Flash Attention KV quant combinations, NCCL, Vulkan, server/tools, and multimodal support are enabled. Other accelerator backends and RPC are disabled. The Vulkan build fetches its pinned Shaderc/glslang/SPIRV-Tools sources with CMake FetchContent.

The CPU backend handles tokenization, sampling, and operations that cannot be offloaded. The explicit Zen 5 flags specialize that backend even with `GGML_NATIVE=OFF`. llama.cpp selects CUDA MMQ or cuBLAS kernels at runtime.

GCC must support `znver5` and pass the CUDA toolkit's host-compiler checks.

The default is 16 concurrent jobs. All Flash Attention quant combinations take time to compile:

```sh
BUILD_JOBS=8 just pkg
```

## Split packages

`arch/PKGBUILD` builds four split packages:

| Package | Contents |
| --- | --- |
| `ggml-git` | `libggml.so`, `libggml-base.so`, Zen 5 `libggml-cpu.so`, headers, CMake config |
| `ggml-cuda-git` | `libggml-cuda.so` (RTX 3000+ CUDA backend) |
| `ggml-vulkan-git` | `libggml-vulkan.so` (AMD/Intel/NVIDIA Vulkan backend) |
| `llama.cpp-git` | `llama-server`, CLI/quant/bench/mtmd tools, `libllama`, `libmtmd`, systemd unit |

Both `just build [target]` and `just install [target]` accept `all` (default), `ggml`/`cpu`, `cuda`, `vulkan`, or `llama`. Every build produces all split packages. The target selects which packages the install step uses.

### Vulkan / AMD RDNA3

`ggml-vulkan-git` provides `/usr/lib/ggml/libggml-vulkan.so` and depends on `ggml-git` and `vulkan-icd-loader`; the vendor Vulkan driver is installed separately. For an AMD RX 7900 XT (RDNA3 / gfx1100), install Mesa RADV and verify device discovery:

```sh
sudo pacman -S --needed vulkan-radeon
vulkaninfo --summary
llama-server --list-devices
```

Use `--device Vulkan0` (or the matching Vulkan device index) to select it. CUDA and Vulkan backends can be installed together and selected per process with `--device`.

`just pkg all` is shorthand for `just pkg build all`.

## Source and version tracking

`just pkg` fetches current upstream `master` into the shallow bare repository `arch/src/llama.cpp-git/`. It runs `makepkg --holdver --force` from `arch/` so the package uses the fetched revision. The package version contains the commit timestamp and short hash, and `makepkg` updates `arch/PKGBUILD`'s `pkgver` when that revision changes.

```sh
git -C arch/src/llama.cpp-git log -1 --format='%H %s'
just list
just srcinfo
just verify
```

Refresh `.SRCINFO` after a version or package metadata change. `just verify` checks shell syntax, justfile formatting, metadata consistency, and whitespace. It does not compile or test inference.

Because the source checkout is shallow, the binary's build count can be 1. Use the reported commit hash to identify it.

To invoke `makepkg` directly with the same layout, run this from `arch/`.

```sh
SRCDEST="$PWD/src" BUILDDIR="$PWD/src/build" PKGDEST="$PWD/pkg" makepkg
```

## Install packages

```sh
just pkg install
# Or by target (all|ggml|cpu|cuda|vulkan|llama):
just install all
just install llama
```

Both fetch and build current upstream HEAD before invoking `sudo pacman -U`. To install an existing build, use `just list` for the exact archive paths under `arch/pkg/` and pass the matching split packages to `sudo pacman -U`. The custom packages conflict with the corresponding Arch and CachyOS packages `ggml`, `ggml-cuda`, `ggml-vulkan`, and `llama-cpp`.

Installation does not restart an existing server. A process already running can retain its old loaded binaries and libraries until restarted.

## Start the server

```sh
llama-server -m /path/model.gguf -ngl 99 -fa on -t 16 \
  -c 8192 --parallel 1 --jinja --host 127.0.0.1 --port 8080
```

For vision, add `--mmproj /path/matching-mmproj.gguf`. Use the projector belonging to the model. Input formats and modalities depend on upstream model support. The package includes `llama-mtmd-cli` for direct multimodal checks and an optional dependency on `ffmpeg` for video input.

```sh
llama-server --version
llama-server --list-devices
llama-server --help
```

Help output is the reference for flags accepted by that build of moving upstream HEAD.

On a multi-GPU system, use `nvidia-smi -L` to find the GPU UUID, then set `CUDA_VISIBLE_DEVICES=<GPU-UUID>` before the command to restrict inference to that card. If you use multiple GPUs, check layer and KV placement in the startup logs.

## Check the API

After the server starts, check readiness, model discovery, and text completion.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"temperature":0}'
```

With a vision model and its projector loaded, use a local PNG to check image input.

```sh
python - <<'PYIMAGE' | curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @-
import base64, json
from pathlib import Path

image = base64.b64encode(Path("image.png").read_bytes()).decode()
print(json.dumps({
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image briefly."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}}
    ]}],
    "max_tokens": 256,
    "temperature": 0
}))
PYIMAGE
```

Use the MIME type matching the image format and check that the response describes the actual image.

## Optional systemd service

The package installs `llama.cpp.service` and backs up `/etc/conf.d/llama.cpp` as a package configuration file. Set `LLAMA_ARGS` there, for example:

```sh
LLAMA_ARGS="--model /path/to/model.gguf --ctx-size 8192 --parallel 1 --n-gpu-layers 99 --flash-attn on --threads 16 --jinja --host 127.0.0.1 --port 8080"
```

Use literal arguments and paths in this environment file. Shell substitutions are unavailable. The included service has no `User=` directive and runs with system-service defaults. Review the unit if you need a dedicated service account or different runtime restrictions.

```sh
sudo systemctl enable --now llama.cpp.service
systemctl status llama.cpp.service
journalctl -u llama.cpp.service -f
# After changing LLAMA_ARGS or installing a new package:
sudo systemctl restart llama.cpp.service
```

Enable or start the service explicitly after package installation.

## Build output and cleanup

| Path | Contents |
| --- | --- |
| `arch/src/llama.cpp-git/` | Shallow upstream Git mirror |
| `arch/src/build/llama.cpp-git/src/` | makepkg checkout and CMake build tree |
| `arch/src/build/llama.cpp-git/src/build/bin/` | Uninstalled binaries and libraries |
| `arch/src/build/llama.cpp-git/pkg/` | Package staging |
| `arch/pkg/` | Finished Arch packages |

Uninstalled build-tree binaries are useful for testing before installation. An extracted package may need `LD_LIBRARY_PATH` pointing to its extracted `usr/lib`; prefer a normal package installation for regular operation.

```sh
just clean
```

This removes the build tree, staging, and finished archives. The upstream Git mirror stays in `arch/src/`. Preserve any package you need for rollback before cleaning.

## Package patch series

The [patch notes](arch/patches/README.md) list the local patches, their upstream revisions, and test results. `prepare()` in `arch/PKGBUILD` verifies `_patch_sums` and applies `_patches` in order from `arch/patches/` (no symlinks; `makepkg` only allows flat local filenames in `source=()`), stopping the build if a checksum or patch fails. When updating the series, update `_patches` and `_patch_sums` in `arch/PKGBUILD`, then run `just srcinfo` from the repository root.

## Licensing

The build recipe and non-FlashAlign/non-Qwen4-loop patches are MIT; see `LICENSE`. The
FlashAlign patch is AGPL-3.0-only, copyright Aevonix Inc and contributors; see
`LICENSE-AGPL-3.0`. The Qwen4 Open-Channel Loop patch (`arch/patches/feat-qwen4-loop-mtp.patch`)
carries Apache-2.0 terms for its ported loop additions (upstream `champ_llama_cpp.patch`
from `TheBi11iona1re/Qwen4-35B-A3B-OBLITERATED-Looped-Q4_K_M-GGUF`). Upstream llama.cpp
remains MIT. `llama.cpp-git` declares `MIT`, `AGPL-3.0-only`, and `Apache-2.0` on
`llama.cpp-git`, and installs the upstream and Aevonix notices under
`/usr/share/licenses/llama.cpp-git/`.

See [NOTICE.md](NOTICE.md) for the per-file licence map and redistribution
notes. The root `LICENSE` does not relicense `arch/patches/feat-flashalign-91ac473.patch`.

