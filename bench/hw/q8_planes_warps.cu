// E037. Same DP4A code as the engine, specialised at compile time for each CTA geometry.
// Usage: q8_planes_warps TRUNK.gguf BYTE_OFFSET ROWS K  (one Q8_0 tensor, GPU 0).
#include "../../crates/wm-cuda/kernels/q8_0_matvec_dp4a.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

template <typename T> static T* device(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template <int Warps>
static void launch(const uint8_t* w, const int8_t* x, const float* d, float* y, int rows, int k, cudaStream_t stream) {
    q8_0_matvec_dp4a_k<1, true, Warps><<<(rows + Warps - 1) / Warps, dim3(32, Warps), 0, stream>>>(w, x, d, y, rows, k);
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const int rows = std::atoi(argv[3]), k = std::atoi(argv[4]);
    if (rows <= 0 || k <= 0 || k % 32) return 2;
    const size_t blocks = (size_t) rows * (k / 32), bytes = blocks * 34;
    std::vector<uint8_t> native(bytes), planes(bytes);
    std::ifstream gguf(argv[1], std::ios::binary);
    gguf.seekg(std::stoll(argv[2]));
    if (!gguf.read(reinterpret_cast<char*>(native.data()), bytes)) return 2;
    for (size_t b = 0; b < blocks; b++) {
        std::memcpy(&planes[b * 32], &native[b * 34 + 2], 32);
        std::memcpy(&planes[blocks * 32 + b * 2], &native[b * 34], 2);
    }

    check(cudaSetDevice(0));
    constexpr int launches = 64, working_set = 16 << 20;
    const int slots = std::min<size_t>((working_set + bytes - 1) / bytes, launches);
    auto* w = device<uint8_t>(slots * bytes);
    auto* x = device<int8_t>(k);
    auto* d = device<float>(k / 32);
    auto* y = device<float>(rows);
    std::vector<int8_t> host_x(k);
    std::vector<float> host_d(k / 32);
    for (int i = 0; i < k; i++) host_x[i] = (i * 31 % 255) - 127;
    for (int i = 0; i < k / 32; i++) host_d[i] = 0.0001f * (1 + i % 13);
    check(cudaMemcpy(x, host_x.data(), k, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d, host_d.data(), host_d.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(w, native.data(), bytes, cudaMemcpyHostToDevice));
    if (wm_q8_0_matvec_dp4a(w, x, d, y, rows, k, 1, nullptr)) return 1;
    std::vector<float> expected(rows), got(rows);
    check(cudaMemcpy(expected.data(), y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < slots; i++)
        check(cudaMemcpy(w + i * bytes, planes.data(), bytes, cudaMemcpyHostToDevice));

    constexpr int warps[] = {4, 1, 2, 8, 16};
    decltype(&launch<4>) kernels[] = {launch<4>, launch<1>, launch<2>, launch<8>, launch<16>};
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    cudaGraphExec_t graphs[5];
    for (int i = 0; i < 5; i++) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int j = 0; j < launches; j++)
            kernels[i](w + (j % slots) * bytes, x, d, y, rows, k, stream);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&graphs[i], graph, 0));
        check(cudaGraphDestroy(graph));
        check(cudaGraphLaunch(graphs[i], stream));
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(got.data(), y, rows * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(expected.data(), got.data(), rows * sizeof(float))) return 1;
    }

    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int round = 0; round < 10; round++) {
        for (int j = 0; j < 5; j++) {
            const int arm = (round + (round < 5 ? j : 4 - j)) % 5;
            check(cudaEventRecord(start, stream));
            check(cudaGraphLaunch(graphs[arm], stream));
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            std::printf("{\"rows\":%d,\"k\":%d,\"warps\":%d,\"round\":%d,\"slots\":%d,\"us\":%.5f}\n",
                        rows, k, warps[arm], round, slots, 1000 * ms / launches);
        }
    }
    for (auto graph : graphs) check(cudaGraphExecDestroy(graph));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(stream));
    check(cudaFree(y));
    check(cudaFree(d));
    check(cudaFree(x));
    check(cudaFree(w));
}
