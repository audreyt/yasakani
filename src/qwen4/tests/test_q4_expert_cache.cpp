// SPDX-License-Identifier: Apache-2.0
// Exercise mapped host reads, VRAM hits and evictions through the production LNORD kernels.
#include "engine_qwen4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace yskn_q4;

namespace {
using Row = std::array<uint32_t, 8>;
using Counters = std::array<unsigned long long, 4>;
constexpr int width = 2048;
constexpr int inner = 512;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void gpu(cudaError_t status) {
  check(status == cudaSuccess, cudaGetErrorString(status));
}
void option(const char* name, const char* value) {
#ifdef _WIN32
  check(_putenv_s(name, value) == 0, "set test option");
#else
  check(setenv(name, value, 1) == 0, "set test option");
#endif
}

struct Fixture {
  cudaStream_t stream{};
  Q4MoeLnordWorkspace ws{};
  std::vector<void*> device, pinned;
  std::vector<Q4LayerWeights> layers{2};
  Q4XCache cache{};
  uint32_t* ids{};
  float *out{}, *weights{}, *input{};
  std::mt19937 rng{2753};

  void* allocate(size_t bytes) {
    void* ptr = nullptr;
    gpu(cudaMalloc(&ptr, bytes));
    device.push_back(ptr);
    return ptr;
  }
  template<class T>
  T* upload(const std::vector<T>& values) {
    auto* ptr = static_cast<T*>(allocate(values.size() * sizeof(T)));
    gpu(cudaMemcpy(ptr, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
  }
  const uint4* codes(size_t bytes) {
    void *host = nullptr, *mapped = nullptr;
    gpu(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    pinned.push_back(host);
    auto* words = static_cast<uint32_t*>(host);
    for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) words[i] = rng();
    gpu(cudaHostGetDevicePointer(&mapped, host, 0));
    return static_cast<const uint4*>(mapped);
  }
  explicit Fixture(const char* window, bool debug = true, const char* slots = "16") {
    gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    gpu(ws.allocate(2));
    ids = static_cast<uint32_t*>(allocate(16 * sizeof(uint32_t)));
    out = static_cast<float*>(allocate(2 * width * sizeof(float)));
    weights = upload(std::vector<float>(16, 0.125f));
    std::vector<float> x(2 * width);
    for (float& v : x) v = (int(rng() % 1009) - 504) / 1024.f;
    input = upload(x);
    auto* signs = upload(std::vector<int8_t>(width, 1));
    std::vector<uint16_t> lut(4096);
    for (auto& v : lut) v = uint16_t(rng());
    for (auto& layer : layers) {
      layer.moe_is_lnord = true;
      auto& w = layer.moe_lnord;
      w.K_w13 = 4;
      w.K_w2 = &layer == &layers.front() ? 4 : 6;
      w.experts_in_host = true;
      w.w13_lno = codes(256 * q4_lnord_matrix_bytes(2 * inner, width, w.K_w13));
      w.w2_lno = codes(256 * q4_lnord_matrix_bytes(width, inner, w.K_w2));
      w.w13_lut8 = w.w2_lut8 = upload(lut);
      w.w13_tau = upload(std::vector<float>(256 * 2 * inner, 0x1p-9f));
      w.w2_tau = upload(std::vector<float>(256 * width, 0x1p-9f));
      w.sg_in_w13 = w.sg_in_w2 = w.sg_out_w2 = signs;
    }
    option("YSKN_Q4_EXPERT_CACHE_SLOTS", slots);
    option("YSKN_Q4_EXPERT_CACHE_PREFILL", "1");
    option("YSKN_Q4_EXPERT_CACHE_CHECK", debug ? "1" : "0");
    option("YSKN_Q4_EXPERT_CACHE_CLOCK0", "4294967293");
    option("YSKN_Q4_EXPERT_CACHE_WINDOW", window);
    cache = make_q4_expert_cache(layers, 2, [this](size_t n) { return allocate(n); });
  }
  ~Fixture() {
    cudaStreamSynchronize(stream);
    ws.free_all();
    for (void* p : device) cudaFree(p);
    for (void* p : pinned) cudaFreeHost(p);
    cudaStreamDestroy(stream);
  }
  Counters stats() const {
    Counters st{};
    gpu(cudaStreamSynchronize(stream));
    gpu(cudaMemcpy(st.data(), cache.stats, sizeof(st), cudaMemcpyDeviceToHost));
    check(st[2] == 0, "cache table invariant");
    return st;
  }
  std::vector<float> run(Q4MoeLnordWeights w, int rows) {
    std::vector<float> answer(rows * width);
    gpu(cudaMemsetAsync(out, 0xff, answer.size() * sizeof(float), stream));
    launch_q4_moe_lnord_fused9(input, ids, weights, w, nullptr, nullptr, out, rows, 8, false, ws, stream);
    gpu(cudaStreamSynchronize(stream));
    gpu(cudaMemcpy(answer.data(), out, answer.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return answer;
  }
  // Return the number of distinct hits, not the number of filled slots.
  int route(int l, const Row& row, bool graph = false, int rows = 1) {
    auto direct = layers[l].moe_lnord;
    direct.w13_eptr = direct.w2_eptr = nullptr;
    direct.w13_eptr_mt = direct.w2_eptr_mt = nullptr;
    for (int i = 0; i < rows; ++i)
      gpu(cudaMemcpy(ids + i * 8, row.data(), sizeof(row), cudaMemcpyHostToDevice));
    const auto expected = run(direct, rows);
    const auto before = stats();
    if (graph) gpu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (rows == 1) launch_q4_xcache_resolve_fill(cache, l, ids, stream);
    if (graph) {
      cudaGraph_t g{};
      cudaGraphExec_t exec{};
      gpu(cudaStreamEndCapture(stream, &g));
      gpu(cudaGraphInstantiate(&exec, g, 0));
      gpu(cudaGraphLaunch(exec, stream));
      gpu(cudaStreamSynchronize(stream));
      gpu(cudaGraphExecDestroy(exec));
      gpu(cudaGraphDestroy(g));
    }
    const auto actual = run(layers[l].moe_lnord, rows);
    check(std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)) == 0, "LNORD output changed");
    check(std::all_of(actual.begin(), actual.end(), [](float f) { return std::isfinite(f); }) &&
          std::any_of(actual.begin(), actual.end(), [](float f) { return f != 0; }), "invalid test output");
    const auto after = stats();
    auto unique = row;
    std::sort(unique.begin(), unique.end());
    const size_t n = std::unique(unique.begin(), unique.end()) - unique.begin();
    check(after[0] + after[1] - before[0] - before[1] == (rows == 1 ? n : 0), "lookup accounting");
    return int(after[0] - before[0]);
  }
};

constexpr Row hot{0, 1, 2, 3, 4, 5, 6, 7};
constexpr Row scan{8, 9, 10, 11, 12, 13, 14, 15};
constexpr Row repeat{19, 19, 19, 19, 19, 19, 19, 19};
void warm(Fixture& f) {
  check(f.route(0, hot) == 0 && f.route(1, hot) == 0, "initial loads");
  check(f.route(0, hot) == 8 && f.route(1, hot) == 8, "empty slots must fill immediately");
}
void scan_test(const char* window, int expected) {
  Fixture f(window);
  warm(f);
  check(f.route(0, scan, true) == 0, "new scan");
  check(f.stats()[3] == static_cast<unsigned>(expected), "bypasses differ from the scan");
  check(f.route(0, hot) == expected, "cold scan displaced hot experts");
  check(f.route(0, scan) == 8 - expected, "wrong admission on first scan");
  check(f.route(0, scan) == 8, "repeat did not enter the cache");
}
void partial_test() {
  Fixture f("1", true, "19");
  warm(f);
  f.route(0, scan);
  check(f.stats()[3] == 5, "three free slots must not require a repeat");
  check(f.route(0, scan, true) == 3 && f.route(0, scan) == 8, "partly filled cache");
}
void shift_test() {
  Fixture f("8");
  warm(f);
  const Row shift{32, 33, 34, 35, 36, 37, 38, 39};
  const Row other{40, 41, 42, 43, 44, 45, 46, 47};
  check(f.route(0, scan) == 0 && f.route(0, scan) == 0, "first burst must learn reuse");
  check(f.route(0, shift) == 0 && f.route(0, shift, true) == 8, "reused bursts should admit on first touch");
  check(f.route(0, other) == 0 && f.route(0, shift) == 8, "isolated burst");
  check(f.route(0, hot) == 0 && f.route(0, hot) == 0, "filter must resume after one-off burst");
}
void recovery_test() {
  Fixture f("8");
  warm(f);
  for (int i = 0; i < 2; ++i) {
    f.route(0, scan);
    f.route(1, scan);
    f.route(0, hot);
    f.route(1, hot);
  }
  for (int i = 0; i < 2; ++i) {
    f.route(0, hot);
    f.route(1, hot);
  }
  const Row fresh{24, 25, 26, 27, 28, 29, 30, 31};
  f.route(0, fresh);
  check(f.route(0, hot) == 8, "recovery after a scan must not train eager admission");
}
void invalid_test() {
  std::vector<Q4LayerWeights> layers(1);
  option("YSKN_Q4_EXPERT_CACHE_SLOTS", "16");
  for (const auto* text : {"-1", "65536", "4x", "abc"}) {
    option("YSKN_Q4_EXPERT_CACHE_WINDOW", text);
    try {
      make_q4_expert_cache(layers, 1, [](size_t) -> void* { throw std::runtime_error("unexpected allocation"); });
    } catch (const std::runtime_error& e) {
      if (std::strstr(e.what(), "YSKN_Q4_EXPERT_CACHE_WINDOW")) continue;
      throw;
    }
    throw std::runtime_error("accepted invalid admission window");
  }
}
void age_test() {
  Fixture f("2");
  warm(f);
  check(f.route(0, repeat) == 0, "duplicate must not admit in one call");
  f.route(0, hot);
  f.route(0, hot);
  check(f.route(0, repeat) == 0 && f.route(0, hot) == 8, "expired miss");
  for (int i = 0; i < 4; ++i) f.route(1, hot);
  check(f.route(0, repeat, true) == 0, "repeat at window boundary");
  check(f.route(0, repeat) == 1, "same-layer window or duplicate accounting");
  const Row mixed{19, 20, 21, 22, 23, 24, 25, 26};
  check(f.route(0, mixed) == 1, "mixed direct and cached reads");
  f.route(0, mixed, false, 2);
  check(f.route(0, mixed) == 1 && f.route(0, mixed) == 8, "read-only prefill or same-call eviction");
}
}  // namespace

#include "q4_expert_cache_replay.hpp"

int main(int argc, char** argv) try {
  if (argc == 2 && std::string(argv[1]) == "--bench") return benchmark();
  if (argc != 1) return 2;
  scan_test("", 0);
  scan_test("0", 0);
  std::puts("LRU control passed");
  scan_test("2", 8);
  age_test();
  partial_test();
  shift_test();
  recovery_test();
  invalid_test();
  std::puts("expert cache admission and LNORD parity passed");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "expert cache test: %s\n", e.what());
  return 1;
}
