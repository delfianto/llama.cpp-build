# Experimental patches

Audit date: 2026-12-12. Source baseline: [llama.cpp master at `e3473aa`](https://github.com/ggml-org/llama.cpp/commit/e3473aa5c01f53482aaa1bb5174e26673faf2ccf). Target: Ryzen 9 9950X, RTX 3060 (SM 86, 12 GB), RTX 4080 (SM 89, 16 GB), Arch Linux. The [package build profile](../arch/build-config.sh) also emits SM 120 code. [PKGBUILD](../arch/PKGBUILD) applies FlashAlign followed by the eleven patches in the local correctness trial.

Name local patches after the feature, such as `flashalign.patch`. Record the upstream base, source PR or fork revision, and local verification next to each one. The checks below use each PR's full diff against the same clean upstream tree. **Applies** means a Git apply check passed. All community performance figures below came from the PR or fork authors. See the local trial for workstation build and inference results.

## Local patches

### FlashAlign

[flashalign.patch](flashalign.patch) ports [Aevonix's llama.cpp patch at `91ac473`](https://github.com/Aevonix/FlashAlign/tree/91ac473433d51372ccb44b5cbedfba8a5c511487/engines/llamacpp) from its original upstream base `8642541`. The port uses the current upstream prompt scheduler and retains the adapter and scale associated with each cached prefix. Live profile retirement preserves the IDs of adapters still present. The related [upstream control-vector PR #34010](https://github.com/ggml-org/llama.cpp/pull/34010) was closed without merging and uses a different mechanism.

Local CalicoAlign extensions widen the output-projection allow-list beyond upstream's `gemma4`/`qwen35`: dense `llama` and `muse-glimmer` use the standard `attn_output`/`ffn_down` sites, while `qwen35moe` and `qwen4exp` add `token_embd`, `ssm_out` and shared-expert `ffn_down_shexp` sites (plus `ple_value` for `qwen4exp`). Routed 3D expert tensors remain outside the per-site adapter. The local patch was compiled at `e73bdeb` and smoke-tested by loading synthetic adapters against local `llama` (Anubis Mini 8B), `qwen35moe` (Ornith-1.5-35B-A3B) and `qwen4exp` (Qwen4-35B-A3B) models; `/lora-adapters` reported the loaded adapters.

Verified that the exported diff reproduces the local source tree. CPU verification passed three C++ tests and all 24 Aevonix test cases, including signed requests, live profile replacement, rollback, and cache eviction. CUDA verification used CUDA 13.5, with the RTX 3060 as the sole visible device. The local Gemma 4 E2B HauhauCS Q4_K_P GGUF answered `42` to a simple chat prompt. A temporary synthetic profile on the same model changed token probabilities and correctly isolated the prompt cache at scales 0, 0.5, and 1. The repeated prompts reused 17 tokens at each scale, including when returning to 0. llama.cpp reported all 36 layers offloaded, with Gemma's input-side tensors still using host memory. This verifies the runtime and cache path. Aevonix's published Gemma refusal-reduction profile is for the pinned 26B A4B checkpoint.

To apply the diff to an isolated checkout of the recorded base, run these commands from the root of this build-recipe repository.

```sh
repo_root=$(pwd)
git -C /path/to/llama.cpp apply --check "$repo_root/patch/flashalign.patch"
git -C /path/to/llama.cpp apply "$repo_root/patch/flashalign.patch"
```

Use Aevonix's standalone launcher with the locally built binary and GGUF Python module. Its managed installer pins the original engine revision. The FlashAlign additions are AGPL-3.0-only and upstream llama.cpp is MIT. Keep the upstream license and Aevonix's notices with any redistribution. The full licence is at [`../LICENSE-AGPL-3.0`](../LICENSE-AGPL-3.0) and the repository notice map is [`../NOTICE.md`](../NOTICE.md). [Runtime setup and licenses](https://github.com/Aevonix/FlashAlign/tree/91ac473433d51372ccb44b5cbedfba8a5c511487/engines/llamacpp)

### Shared draft compute buffers

[shared-draft-buffers.patch](shared-draft-buffers.patch) is the full diff from [PR #34202](https://github.com/ggml-org/llama.cpp/pull/34202) at `c4b0ddd3984a9d6bb1fea69ae8c44f7e9db53225`. It applies cleanly to both upstream `e3473aa` and the FlashAlign tree. The reworked allocator depends on [#34398](https://github.com/ggml-org/llama.cpp/pull/34398), which is already upstream.

This is the first performance patch I'd trial on the 3060. A target model and its speculative draft take turns computing, so they can reuse the same compute buffers when they use the same devices and buffer types and pipeline parallelism is disabled. The author reported 137 MiB saved on DFlash and about 650 MiB on Qwen4 MTP, with matching greedy outputs in those tests. These are compute-buffer savings. The target and draft still allocate their own weights and KV state. An A/B run on the 3060 with `LLAMA_SHARE_COMPUTE_BUFFERS=0` as the control can measure the savings on a matching Gemma MTP pair. An additional profile-eviction test is needed before using the combined build because both patches affect graph lifetime.

Both trees passed the local Git apply check. See the local trial for the combined build.

## Local correctness trial

The trial starts with upstream `e3473aa` and [flashalign.patch](flashalign.patch), then applies these upstream diffs in the order shown. They were checked sequentially against that tree. All files below are the original PR diffs.

| Patch | Source and tip | Behavior under test |
| --- | --- | --- |
| [mtp-reset.patch](mtp-reset.patch) | [#34213](https://github.com/ggml-org/llama.cpp/pull/34213) · `16d749acb152` | Reset carried MTP state when a fresh sequence starts. |
| [gemma-tool-json.patch](gemma-tool-json.patch) | [#34228](https://github.com/ggml-org/llama.cpp/pull/34228) · `f5ca60aa2ce7` | Parse standard JSON strings and escaped strings in Gemma tool arguments, including streamed chunks. |
| [dflash-vision.patch](dflash-vision.patch) | [#34319](https://github.com/ggml-org/llama.cpp/pull/34319) · `d5bb2d0f8c96` | Keep the separate draft KV positions consecutive across an image. |
| [multimodal-prompt-cache.patch](multimodal-prompt-cache.patch) | [#31621](https://github.com/ggml-org/llama.cpp/pull/31621) · `ba407159aca1` | Shift reusable text-only KV chunks when the vision projector is loaded. |
| [json-schema-grammar.patch](json-schema-grammar.patch) | [#34123](https://github.com/ggml-org/llama.cpp/pull/34123) · `83cfabe8c950` | Enforce integer bounds and attach regex quantifiers to the correct character. |
| [swa-cache-rollback.patch](swa-cache-rollback.patch) | [#31483](https://github.com/ggml-org/llama.cpp/pull/31483) · `35e2854b2724` | Reject sliding-window rollback when the required KV cells have already been overwritten. |
| [swa-slot-restore.patch](swa-slot-restore.patch) | [#34469](https://github.com/ggml-org/llama.cpp/pull/34469) · `345392902fa3` | Save enough cache state with `--swa-full` to reuse a prefix after restoring a slot. |
| [responses-tool-completion.patch](responses-tool-completion.patch) | [#31638](https://github.com/ggml-org/llama.cpp/pull/31638) · `f04a3fd4b5a7` | Emit the tool argument completion event and report token-limit truncation as incomplete. |
| [ngram-cache-bounds.patch](ngram-cache-bounds.patch) | [#31161](https://github.com/ggml-org/llama.cpp/pull/31161) · `a3c549b32a55` | Stop looking up draft n-grams longer than the current prompt. |
| [recurrent-checkpoints.patch](recurrent-checkpoints.patch) | [#25592](https://github.com/ggml-org/llama.cpp/pull/25592) · `54beccde49da` | Restore hybrid/recurrent checkpoints only at the exact position they cover. |
| [shared-draft-buffers.patch](shared-draft-buffers.patch) | [#34202](https://github.com/ggml-org/llama.cpp/pull/34202) · `c4b0ddd3984a` | Share compute memory between draft and target schedulers on the same devices. |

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
| [tandem.cpp](https://github.com/ewhacc/tandem.cpp) · `6bf15136c20b` | Linux CUDA MoE models with experts in system RAM or on disk. Its single-user expert cache and overlapped CPU/GPU work are a fit for a 16 GB or 12 GB card with the 9950X. | Compare the same MoE and quant against current upstream with expert caching and CPU share tuned, at matching context, RAM, and layer placement. Keep approximate expert skipping disabled for the comparison. Reference the author's [per-model results](https://github.com/ewhacc/tandem.cpp/blob/main/docs/results.md). |
| [llamAmpere](https://github.com/JakeATX/llamAmpere) · [v0.8.2.3](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.2.3) | Ampere-specific long-context attention, KV formats, and speculative decoding. The author documents a 12 GB configuration, with much of the headline testing on 3090-class cards. | Compare one 3060 with its memory held constant. Separate the effects of quant, KV codec, and draft configuration from kernel speed. Use an independent build because the fork bundles these changes. |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · `29158b37a74d` | Specialized quant and CPU/MoE kernels. A useful reference for host offload and model-specific kernel work. | Use a separate checkout and a quant both builds can load. Fork-only quant or model-format differences make a speed ratio hard to attribute to an individual patch. |

## Baseline and test order

The November audit's few-row CUDA MMQ [#31533](https://github.com/ggml-org/llama.cpp/pull/31533) and CPU MoE cache misses [#30966](https://github.com/ggml-org/llama.cpp/pull/30966) have merged. The current upstream tree also includes [tensor parallelism #19378](https://github.com/ggml-org/llama.cpp/pull/19378), [Q8_0 sparse CUDA decode #33682](https://github.com/ggml-org/llama.cpp/pull/33682), expert replacement policies, and native MTP and DFlash. Use the existing paths as controls. Keep layer split as the mixed-GPU baseline. Communication patterns, supported KV formats, and memory fitting differ with tensor split. [Upstream multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/e3473aa5c01f53482aaa1bb5174e26673faf2ccf/docs/multi-gpu.md)

1. Use the E2B on the 3060 for the projector cache and tool parser tests. Use a compatible Qwen or Gemma MTP model to check request repeatability before and after #34213.
2. Run #29397 CPU-only with an eligible Q4_K_M model at pp512 and pp2048, then include tg128 as a control. Try #33019 separately on eligible small CUDA models.
3. Test #34202 with a matched single-GPU draft and target before dual-GPU trials. For larger Qwen and Gemma profiles, measure #31802 and #34389 independently at fixed context depths and offload settings.
4. Build baseline and candidate from the same revision with the native recipe flags. Interleave repeated runs. Record the exact upstream base and patch tip, GPU UUIDs, flags, model hash, KV types and placement, uncached prefill, prompt-cache reuse, decode rate, accepted drafts, and peak GPU/host memory. Confirm deterministic output or characterize any sampling differences before deciding whether to offer a patch as an opt-in build.

The first trials have clean source diffs and concrete local workloads. Package integration can follow once one of those trials demonstrates a meaningful gain or reproduces and fixes a correctness problem.
