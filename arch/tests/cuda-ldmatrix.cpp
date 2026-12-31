// Exercise the Gemma 4 12B CUDA shapes without loading model weights.
// Write exact FP32 output bytes for comparison between two backends.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <ggml.h>

#include <charconv>
#include <cmath>
#include <cstdio>
#include <random>
#include <string_view>
#include <vector>

static void fill(ggml_tensor * tensor, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> values(ggml_nelements(tensor));
    for (auto & value : values) {
        value = (int(rng() % 2048) - 1024) / 1024.f;
    }
    std::vector<char> data(ggml_nbytes(tensor));
    auto size = ggml_quantize_chunk(tensor->type, values.data(), data.data(), 0,
                                    ggml_nrows(tensor), tensor->ne[0], nullptr);
    GGML_ASSERT(size == data.size());
    ggml_backend_tensor_set(tensor, data.data(), 0, size);
}

static void run(ggml_backend_t backend, int n, int depth, int iterations, FILE * output) {
    auto * ctx = ggml_init({8 << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    ggml_tensor * dst;
    std::vector<ggml_tensor *> inputs;
    if (depth == 0) {
        auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 3840, 15360);
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3840, n);
        inputs = {weights, x};
        dst = ggml_mul_mat(ctx, weights, x);
    } else {
        // Local and global attention. Match the cache's interleaved head strides.
        const int heads = depth == 256 ? 8 : 1;
        auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, depth, 16, n);
        auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, depth, heads, 512);
        auto * v = ggml_dup_tensor(ctx, k);
        auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 512, n);
        inputs = {q, k, v, mask};
        auto permute = [&](ggml_tensor * t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
        dst = ggml_flash_attn_ext(ctx, permute(q), permute(k), permute(v), mask,
                                  1.f / std::sqrt(float(depth)), 0.f, 0.f);
    }
    ggml_build_forward_expand(graph, dst);
    GGML_ASSERT(ggml_backend_supports_op(backend, dst));
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    unsigned seed = 1;
    for (auto * input : inputs) {
        fill(input, seed++);
    }
    fprintf(stderr, "%s n=%d depth=%d iterations=%d\n", ggml_op_name(dst->op), n, depth, iterations);
    for (int i = 0; i < iterations; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        if (i % 128 == 127) {
            ggml_backend_synchronize(backend);
        }
    }
    ggml_backend_synchronize(backend);
    std::vector<float> values(ggml_nelements(dst));
    ggml_backend_tensor_get(dst, values.data(), 0, ggml_nbytes(dst));
    double norm = 0;
    for (float x : values) {
        norm += double(x) * x;
    }
    GGML_ASSERT(std::isfinite(norm) && norm > 0);
    GGML_ASSERT(fwrite(values.data(), sizeof(float), values.size(), output) == values.size());
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    int iterations = 0;
    const std::string_view arg = argc == 3 ? argv[1] : "";
    const auto result = std::from_chars(arg.begin(), arg.end(), iterations);
    if (result.ec != std::errc{} || result.ptr != arg.end() || iterations < 1) {
        fprintf(stderr, "Usage: %s iterations output.bin\n", argv[0]);
        return 1;
    }
    FILE * output = fopen(argv[2], "wbx");
    if (!output) {
        perror(argv[2]);
        return 1;
    }
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    for (int n : {16, 55, 128, 4, 1}) {
        for (int depth : {256, 512, 0}) {
            run(backend, n, depth, iterations, output);
        }
    }
    ggml_backend_free(backend);
    return fclose(output) != 0;
}
