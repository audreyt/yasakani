// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Standalone Engine Implementation
// (v7: DenseTurbo 1-KRN Out+HC / 1-KRN HC_pre / 1020-CTA Head + Prefill BF16-TC + DFlash2 + Native LNORD + PLE4)
#include "engine_qwen4.hpp"
#include "q4_prefill_chunk.hpp"
#include "q4_h2d_stage.hpp"
#include "q4_logit_readout.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <chrono>
#include <random>

namespace yskn_q4 {

// HIP has separate fused epilogues which do not expose the FFN row.
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
static constexpr bool kLnordHcSteering = false;
#else
static constexpr bool kLnordHcSteering = true;
#endif
namespace {

#if !defined(YSKN_HIP_RDNA4)
// Opt in once per process; HIP keeps its existing prefill scheduling and staging.
bool ple_pipeline_on() {
  static const bool on = [] {
    const char* v = std::getenv("YSKN_Q4_PLE_PIPELINE");
    return v != nullptr && std::strcmp(v, "1") == 0;
  }();
  return on;
}
#endif
// YSKN_Q4_VRAM_TRACE=1: one stderr line per device allocation of the engine (phase tag, bytes asked, free/total from
// cudaMemGetInfo before and after), a line at each load phase, and the name of the reservation that failed when one
// does.  Off (the default) the allocation path is the same as before: no cudaMemGetInfo, no output.
bool vram_trace_on() {
  static const bool on = [] {
    const char* v = std::getenv("YSKN_Q4_VRAM_TRACE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return on;
}
const char* g_vram_phase = "init";
size_t g_vram_phase_bytes = 0;
size_t g_vram_n = 0;
std::string g_vram_tag;  // the tensor / buffer the next alloc_gpu belongs to (set by the upload helpers)
struct VramTag {  // scoped name for the trace
  std::string prev;
  explicit VramTag(const std::string& n) : prev(g_vram_tag) { if (vram_trace_on()) g_vram_tag = n; }
  ~VramTag() { if (vram_trace_on()) g_vram_tag = prev; }
};

void vram_trace_phase(const char* phase, size_t engine_bytes) {
  if (!vram_trace_on()) return;
  size_t fr = 0, tot = 0;
  (void) cudaMemGetInfo(&fr, &tot);
  std::fprintf(stderr, "[q4-vram] phase %-12s done: %8.2f MiB in this phase | engine counter %9.2f MiB | free %9.2f / %9.2f MiB\n",
               g_vram_phase, double(g_vram_phase_bytes) / 1048576.0, double(engine_bytes) / 1048576.0,
               double(fr) / 1048576.0, double(tot) / 1048576.0);
  g_vram_phase = phase;
  g_vram_phase_bytes = 0;
}

// cudaMalloc with the trace above.  `what` names the reservation in the trace and in the error.
cudaError_t traced_malloc(void** p, size_t sz, const char* what) {
  if (!vram_trace_on()) return cudaMalloc(p, sz);
  size_t f0 = 0, tot = 0, f1 = 0;
  (void) cudaMemGetInfo(&f0, &tot);
  const cudaError_t e = cudaMalloc(p, sz);
  (void) cudaMemGetInfo(&f1, &tot);
  ++g_vram_n;
  if (e == cudaSuccess) g_vram_phase_bytes += sz;
  if (e != cudaSuccess || sz >= (1u << 20) || std::getenv("YSKN_Q4_VRAM_TRACE_ALL") != nullptr)
    std::fprintf(stderr, "[q4-vram] #%zu %-12s %-28s %10.3f MiB | free %9.2f -> %9.2f MiB%s\n", g_vram_n, g_vram_phase,
                 what ? what : "?", double(sz) / 1048576.0, double(f0) / 1048576.0, double(f1) / 1048576.0,
                 e == cudaSuccess ? "" : "  <-- FAILED");
  return e;
}

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
    const char* prefix = "HIP error in ";
#else
    const char* prefix = "CUDA error in ";
#endif
    throw std::runtime_error(std::string(prefix) + what + ": " + cudaGetErrorString(e));
  }
}

struct Q4GraphCaptureGuard {
  cudaStream_t st = nullptr;
  bool capturing = false;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;

  explicit Q4GraphCaptureGuard(cudaStream_t s) : st(s) {}

  void begin(cudaStreamCaptureMode mode, const char* what) {
    ck(cudaStreamBeginCapture(st, mode), what);
    capturing = true;
  }

  void end_and_instantiate(cudaGraphExec_t* dst, const char* end_what, const char* inst_what) {
    capturing = false;
    ck(cudaStreamEndCapture(st, &graph), end_what);
    const cudaError_t ei = cudaGraphInstantiate(&exec, graph, 0);
    if (graph) {
      (void)cudaGraphDestroy(graph);
      graph = nullptr;
    }
    if (ei != cudaSuccess) {
      exec = nullptr;
      throw std::runtime_error(std::string(inst_what) + " failed: " + cudaGetErrorString(ei));
    }
    *dst = exec;
    exec = nullptr;
  }

  ~Q4GraphCaptureGuard() noexcept {
    if (capturing && st) {
      cudaGraph_t discarded = nullptr;
      (void)cudaStreamEndCapture(st, &discarded);
      if (discarded) (void)cudaGraphDestroy(discarded);
    }
    if (graph) {
      (void)cudaGraphDestroy(graph);
      graph = nullptr;
    }
    if (exec) {
      (void)cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
  }
};

#if defined(YSKN_HIP_RDNA4)
std::atomic<int> g_q4_live_engines_rdna4{0};
constexpr size_t kQ4GdnChunk64S1Smem =
    sizeof(uint32_t) * (64u * 36u + 128u * 36u);  // 27,648 B (27.0 KiB; matches Q4_GDN_S1_SMEM_HIP, 2 CTAs/WGP)
#else
constexpr size_t kQ4GdnChunk64S1Smem =
    sizeof(float) * (64u * 136u + 64u * 68u + 64u * 136u);  // 87,040 B (85.0 KiB; exceeds AMD 64 KiB LDS)
#endif
constexpr size_t kQ4VisionAttnSmem = 56320u;                // 55.0 KiB (fits inside 64 KiB AMD LDS)

inline int lnord_k_idx(int k) {
  if (k == 4) return 0;
  if (k == 6) return 1;
  if (k == 8) return 2;
  throw std::runtime_error("Unsupported LNORD K=" + std::to_string(k));
}

// Host IEEE-754 half <-> float & PLE FP8-E4M3 helpers matching q4_hc_ple.cu bit-for-bit (used only in PLE_MMAP mode).
inline float f16_to_f32_host(uint16_t h) {
  const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
  const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
  const uint32_t mant = uint32_t(h) & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 14u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

inline uint16_t f32_to_f16_host(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(float));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 255u) {
    if (mant == 0u) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | 0x7E00u | (mant >> 13));
  }
  int32_t new_exp = int32_t(exp) - 127 + 15;
  if (new_exp >= 31) return uint16_t(sign | 0x7C00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return uint16_t(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = uint32_t(14 - new_exp);
    const uint32_t half_bit = 1u << (shift - 1u);
    const uint32_t rounded = (m + half_bit - 1u + ((m >> shift) & 1u)) >> shift;
    return uint16_t(sign | rounded);
  }
  const uint32_t round_bias = 0x00000FFFu + ((mant >> 13) & 1u);
  uint32_t m_round = mant + round_bias;
  if (m_round & 0x00800000u) {
    m_round = 0;
    ++new_exp;
    if (new_exp >= 31) return uint16_t(sign | 0x7C00u);
  }
  return uint16_t(sign | (uint32_t(new_exp) << 10) | (m_round >> 13));
}

inline float ple_e4m3_host(uint8_t b) {
  const uint16_t h = uint16_t(((uint32_t(b) & 0x80u) << 8) | ((uint32_t(b) & 0x7Fu) << 7));
  return f16_to_f32_host(h) * 256.0f;
}

struct PrefillProf {
  enum Cat {
    P_EMB_PLE = 0,
    P_HC_PRE,
    P_GDN_QKVZ,
    P_GDN_WY,
    P_GDN_NORM,
    P_GDN_OUT_HC,
    P_QSA_QKV,
    P_QSA_PREP,
    P_QSA_IDX,
    P_QSA_ATTN,
    P_QSA_O_HC,
    P_MOE_ROUTER,
    P_MOE_ROUTED,
    P_MOE_SHARED,
    P_MLP_HC,
    P_LOGITS,
    P_DFLASH_KV,
    P_NUM
  };
  static constexpr const char* kNames[P_NUM] = {
      "embed+ple", "hc_pre (x80)", "gdn.qkvz+ab (x30)", "gdn.chunk64 (x30)",
      "gdn.norm_gate (x30)", "gdn.out+hc (x30)", "qsa.qkv_idx (x10)", "qsa.prep (x10)",
      "qsa.idx_sel (x10)", "qsa.attn (x10)", "qsa.o+hc (x10)", "moe.router (x40)",
      "moe.routed (x40)", "moe.shared (x40)", "mlp.hc_comb (x40)", "final_hc+lm_head",
      "dflash.commit_kv"
  };
  struct Span { cudaEvent_t a, b; int cat; };
  std::vector<Span> spans;
  bool active = false;
  static bool enabled() {
    static int v = -1;
    if (v < 0) {
      const char* e = std::getenv("YSKN_Q4_PROF_PREFILL");
      v = (e && e[0] == '1') ? 1 : 0;
    }
    return v != 0;
  }
  void begin() {
    active = enabled();
    spans.clear();
  }
  void mark_a(int cat, cudaStream_t s) {
    if (!active) return;
    Span sp{};
    cudaEventCreate(&sp.a);
    cudaEventCreate(&sp.b);
    sp.cat = cat;
    cudaEventRecord(sp.a, s);
    spans.push_back(sp);
  }
  void mark_b(cudaStream_t s) {
    if (!active || spans.empty()) return;
    cudaEventRecord(spans.back().b, s);
  }
  void abort() {
    if (!active) return;
    for (auto& sp : spans) {
      cudaEventDestroy(sp.a);
      cudaEventDestroy(sp.b);
    }
    spans.clear();
    active = false;
  }
  void finish_and_print(int N_tok, cudaStream_t s) {
    if (!active) return;
    cudaStreamSynchronize(s);
    double sum[P_NUM] = {};
    int cnt[P_NUM] = {};
    double tot = 0.0;
    for (auto& sp : spans) {
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, sp.a, sp.b);
      sum[sp.cat] += ms;
      cnt[sp.cat]++;
      tot += ms;
      cudaEventDestroy(sp.a);
      cudaEventDestroy(sp.b);
    }
    spans.clear();
    active = false;
    std::fprintf(stderr, "\n=== PREFILL BREAKDOWN (N=%d, summed GPU=%.2f ms, %.1f tok/s) ===\n",
                 N_tok, tot, N_tok / std::max(tot * 1e-3, 1e-9));
    for (int c = 0; c < P_NUM; ++c) {
      if (cnt[c] > 0) {
        std::fprintf(stderr, "  %-20s : %7.2f ms (%5.1f%%)  [calls=%d]\n",
                     kNames[c], sum[c], 100.0 * sum[c] / std::max(tot, 1e-9), cnt[c]);
      }
    }
    std::fflush(stderr);
  }
};
static PrefillProf g_pf_prof;

inline Q4Nvfp4WeightView as_nvfp4_view(const Q4Weight& w) {
  return Q4Nvfp4WeightView{
      static_cast<const uint8_t*>(w.data),
      static_cast<const uint8_t*>(w.scale),
      w.outer, w.rows, w.cols};
}

inline Q4Q8WeightView as_q8_view(const Q4Weight& w) {
  return Q4Q8WeightView{
      static_cast<const int8_t*>(w.data),
      static_cast<const __half*>(w.scale),
      w.rows, w.cols};
}

inline Q4Mxfp8WeightView as_mxfp8_view(const Q4Weight& w) {
  return Q4Mxfp8WeightView{
      static_cast<const uint8_t*>(w.data),
      static_cast<const uint8_t*>(w.scale),
      nullptr, w.rows, w.cols};
}

inline Q4LnordDenseWeightView as_lnord_view(const Q4Weight& w) {
  return Q4LnordDenseWeightView{
      static_cast<const uint4*>(w.data),
      w.lut8,
      static_cast<const float*>(w.scale),
      w.sg_in, w.rows, w.cols, w.lnord_k};
}

inline DFlashWeight to_dflash_weight(const Q4Weight& w) {
  DFlashWeight d{};
  d.dtype = w.dtype;
  d.rows = w.rows;
  d.cols = w.cols;
  d.data = w.data;
  d.scale = w.scale;
  d.outer = w.outer;
  d.lut8 = w.lut8;
  d.lut_f16 = w.lut_f16;
  d.sg_in = w.sg_in;
  d.lnord_k = w.lnord_k;
  return d;
}

}  // namespace

void* EngineQwen4::alloc_gpu(size_t bytes) {
  void* p = nullptr;
  const size_t sz = std::max<size_t>(bytes, 256);
  const char* what = g_vram_tag.empty() ? "buffer" : g_vram_tag.c_str();
  const cudaError_t e = traced_malloc(&p, sz, what);
  if (e != cudaSuccess && vram_trace_on())
    throw std::runtime_error(std::string("CUDA error in cudaMalloc (") + what + ", " + std::to_string(sz) + " B, phase " +
                             g_vram_phase + "): " + cudaGetErrorString(e));
  ck(e, "cudaMalloc");
  gpu_allocs_.push_back(p);
  vram_alloc_ += sz;
  return p;
}

float* EngineQwen4::upload_f32(const Yqk4Container& c, const std::string& name) {
  VramTag vt(name);
  const auto& e = c.entry(name);
  float* p = static_cast<float*>(alloc_gpu(e.bytes));
  ck(q4_h2d_staged(p, c.ptr(name), e.bytes), name.c_str());
  return p;
}

const int8_t* EngineQwen4::get_lnord_sign(int n, int offset) {
  const auto key = std::make_pair(n, offset);
  auto it = d_lnord_signs_.find(key);
  if (it != d_lnord_signs_.end()) return it->second;
  auto host_sg = q4_mulberry32_signs(n, offset, lnord_sign_seed_);
  int8_t* d = static_cast<int8_t*>(alloc_gpu(host_sg.size()));
  ck(cudaMemcpy(d, host_sg.data(), host_sg.size(), cudaMemcpyHostToDevice), "lnord_sign");
  d_lnord_signs_[key] = d;
  return d;
}

float* EngineQwen4::upload_f16_as_tau(const Yqk4Container& c, const std::string& sc_name, float gamma_K) {
  const auto& e = c.entry(sc_name);
  const size_t count = e.bytes / sizeof(uint16_t);
  struct TmpGpuFree {
    cudaStream_t st = nullptr;
    uint16_t* ptr = nullptr;
    bool synced = false;
    ~TmpGpuFree() noexcept {
      if (ptr) {
        if (!synced && st) (void)cudaStreamSynchronize(st);
        (void)cudaFree(ptr);
      }
    }
  } tmp_guard{st_, nullptr, false};
  VramTag vt(sc_name + "->tau");
  ck(traced_malloc(reinterpret_cast<void**>(&tmp_guard.ptr), std::max<size_t>(e.bytes, 256), "tmp f16 sc"), "tmp f16 sc");
  // Copy on the same stream as the kernel that reads it: a cudaMemcpy from pageable (mmapped) memory may return
  // before the DMA completes, and st_ is non-blocking, so it is not ordered after the legacy-stream copy.
  ck(q4_h2d_staged(tmp_guard.ptr, c.ptr(sc_name), e.bytes, st_), sc_name.c_str());
  float* d_tau = static_cast<float*>(alloc_gpu(count * sizeof(float)));
  launch_q4_f16_to_tau(tmp_guard.ptr, gamma_K, d_tau, count, st_);
  ck(cudaStreamSynchronize(st_), "f16_to_tau sync");
  tmp_guard.synced = true;
  return d_tau;
}

Q4Weight EngineQwen4::upload_linear(const Yqk4Container& c, const std::string& name, bool has_rot_out) {
  VramTag vt(name);
  Q4Weight w{};
  if (c.has(name)) {
    const auto& e = c.entry(name);
    w.dtype = e.dtype;
    w.rows = e.shape[0];
    w.cols = e.shape[1];
    if (w.dtype == DT_BF16 &&
        e.bytes != static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * sizeof(uint16_t)) {
      throw std::runtime_error("Invalid BF16 byte size for linear weight: " + name);
    }
    void* d = alloc_gpu(e.bytes);
    ck(q4_h2d_staged(d, c.ptr(name), e.bytes), name.c_str());
    w.data = d;
  } else if (c.has(name + ".q")) {
    const auto& eq = c.entry(name + ".q");
    const auto& es = c.entry(name + ".s");
    w.dtype = DT_Q8_32;
    w.rows = eq.shape[0];
    w.cols = eq.shape[1];
    void* dq = alloc_gpu(eq.bytes);
    void* ds = alloc_gpu(es.bytes);
    ck(q4_h2d_staged(dq, c.ptr(name + ".q"), eq.bytes), (name + ".q").c_str());
    ck(q4_h2d_staged(ds, c.ptr(name + ".s"), es.bytes), (name + ".s").c_str());
    w.data = dq;
    w.scale = ds;
  } else if (c.has(name + ".w")) {
    const auto& ew = c.entry(name + ".w");
    const auto& es = c.entry(name + ".s");
    const auto& eo = c.entry(name + ".o");
    w.dtype = DT_NVFP4;
    w.rows = ew.shape[0];
    w.cols = ew.shape[1];
    void* dw = alloc_gpu(ew.bytes);
    void* ds = alloc_gpu(es.bytes);
    void* d_o = alloc_gpu(eo.bytes);
    ck(q4_h2d_staged(dw, c.ptr(name + ".w"), ew.bytes), (name + ".w").c_str());
    ck(q4_h2d_staged(ds, c.ptr(name + ".s"), es.bytes), (name + ".s").c_str());
    ck(q4_h2d_staged(d_o, c.ptr(name + ".o"), eo.bytes), (name + ".o").c_str());
    w.data = dw;
    w.scale = ds;
    w.outer = static_cast<const float*>(d_o);
  } else if (c.has(name + ".m")) {
    const auto& em = c.entry(name + ".m");
    const auto& ee = c.entry(name + ".e");
    w.dtype = DT_MXFP8;
    w.rows = em.shape[0];
    w.cols = em.shape[1];
    void* dm = alloc_gpu(em.bytes);
    void* de = alloc_gpu(ee.bytes);
    ck(q4_h2d_staged(dm, c.ptr(name + ".m"), em.bytes), (name + ".m").c_str());
    ck(q4_h2d_staged(de, c.ptr(name + ".e"), ee.bytes), (name + ".e").c_str());
    w.data = dm;
    w.scale = de;
  } else if (c.has(name + ".row")) {
    const auto& er = c.entry(name + ".row");
    const auto& esc = c.entry(name + ".sc");
    const uint8_t k = *c.ptr(name + ".meta_k");
    const int ki = lnord_k_idx(k);
    if (!d_lnord_lut_f16_[ki]) throw std::runtime_error("Missing lnord.lut_k for " + name);
    w.dtype = DT_LNORD_ROW;
    w.rows = er.shape[0];
    w.cols = er.shape[1];
    w.lnord_k = k;
    void* dr = alloc_gpu(er.bytes);
    void* ds = alloc_gpu(esc.bytes);
    ck(q4_h2d_staged(dr, c.ptr(name + ".row"), er.bytes), (name + ".row").c_str());
    ck(q4_h2d_staged(ds, c.ptr(name + ".sc"), esc.bytes), (name + ".sc").c_str());
    w.data = dr;
    w.scale = ds;
    w.lut_f16 = d_lnord_lut_f16_[ki];
    w.sg_in = get_lnord_sign(w.cols, 0);
    has_lnord_ = true;
  } else if (c.has(name + ".lno")) {
    const auto& el = c.entry(name + ".lno");
    const int k = lnord_k_from_dtype(el.dtype);
    const int ki = lnord_k_idx(k);
    if (!d_lnord_lut8_[ki]) throw std::runtime_error("Missing lnord.lut8_k for " + name);
    w.dtype = el.dtype;
    w.rows = el.shape[0];
    w.cols = el.shape[1];
    w.lnord_k = k;
    void* dl = alloc_gpu(el.bytes);
    ck(q4_h2d_staged(dl, c.ptr(name + ".lno"), el.bytes), (name + ".lno").c_str());
    w.data = dl;
    w.scale = upload_f16_as_tau(c, name + ".sc", lnord_gamma_[ki]);
    w.lut8 = d_lnord_lut8_[ki];
    w.sg_in = get_lnord_sign(w.cols, 0);
    w.sg_out = has_rot_out ? get_lnord_sign(w.rows, w.cols) : nullptr;
    has_lnord_ = true;
  } else {
    throw std::runtime_error("Missing linear weight: " + name);
  }
  return w;
}

EngineQwen4::EngineQwen4(const std::string& yq4_path, const std::string& ple_path,
                         int max_ctx, bool use_rotg4, const std::string& dflash2_path,
                         int ple_mode_req)
    : max_ctx_(max_ctx), use_rotg4_(use_rotg4) {
  {  // a saved conversation state only serves this load (q4_state_blob.hpp)
    std::random_device rd;
    instance_id_ = (uint64_t(rd()) << 32) ^ uint64_t(rd()) ^
                   uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) * 0x9E3779B97F4A7C15ull;
    if (instance_id_ == 0) instance_id_ = 1;
  }
  struct CtorCleanupGuard {
    EngineQwen4* self = nullptr;
    bool committed = false;
    ~CtorCleanupGuard() noexcept {
      if (!committed && self) self->release_resources();
    }
  } ctor_guard{this, false};
  reset_token_history(0);
  ck(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "streamCreate");
  ck(cudaStreamCreateWithFlags(&st_ple_, cudaStreamNonBlocking), "streamCreate PLE");
  vram_trace_phase("luts+ple", vram_bytes());  // free here = after the CUDA context and the two streams
  ck(cudaEventCreateWithFlags(&ev_ple_start_, cudaEventDisableTiming), "ev_ple_start");
  ck(cudaEventCreateWithFlags(&ev_ple_done_, cudaEventDisableTiming), "ev_ple_done");
  int cur_dev = 0;
  ck(cudaGetDevice(&cur_dev), "cudaGetDevice");
  if (const char* mode = std::getenv("YSKN_Q4_DYNAMIC_KV"); mode && *mode && std::strcmp(mode, "0")) {
    if (std::strcmp(mode, "1") || !use_rotg4_)
      throw std::invalid_argument("YSKN_Q4_DYNAMIC_KV requires 0 or 1 and RotG4");
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
    kv_pages_ = std::make_unique<Q4CudaKv>(max_ctx_, Q4KvDevice(cur_dev));
#else
    throw std::runtime_error("YSKN_Q4_DYNAMIC_KV requires CUDA");
#endif
  }
  ck(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, cur_dev), "getSMCount");

  is_hip_ = q4_is_hip_build();
  sim_sm70_ = q4_is_sm70_sim_build();
  sim_amd_ = q4_is_amd_sim_build();

#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
  {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, cur_dev), "cudaGetDeviceProperties");
    sm_major_ = prop.major;
    sm_minor_ = prop.minor;
    warp_size_ = prop.warpSize;
    if (warp_size_ != 32) {
      throw std::runtime_error(
          std::string("EngineQwen4 HIP requires an AMD RDNA Wave32 GPU (warpSize=32), got ") +
          prop.name + " (warpSize=" + std::to_string(warp_size_) + ")");
    }
    const size_t hw_lds = (prop.sharedMemPerBlock > 0)
                              ? static_cast<size_t>(prop.sharedMemPerBlock)
                              : kQ4AmdLdsLimitBytes;
    max_smem_per_block_ = std::min(hw_lds, kQ4AmdLdsLimitBytes);
    std::string arch_name(prop.gcnArchName);
    const size_t colon = arch_name.find(':');
    if (colon != std::string::npos) arch_name.resize(colon);
    backend_tag_ = arch_name.empty() ? "Backend=HIP(AMD)" : ("Backend=HIP(AMD:" + arch_name + ")");
    if (sim_amd_) backend_tag_ += " Sim=AMD-RDNA-Wave32-64KiB";
    else if (sim_sm70_) backend_tag_ += " Sim=V100-sm70";
  }
#else
  {
    if (cudaDeviceGetAttribute(&sm_major_, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess) {
      (void)cudaGetLastError();
      sm_major_ = 0;
    }
    if (cudaDeviceGetAttribute(&sm_minor_, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess) {
      (void)cudaGetLastError();
      sm_minor_ = 0;
    }
    const int sm_code = sm_major_ * 10 + sm_minor_;
    if (sm_major_ > 0 && sm_code < 70) {
      throw std::runtime_error("EngineQwen4 requires NVIDIA compute capability 7.0 (Volta V100) or newer; got sm_" +
                               std::to_string(sm_code));
    }
    int optin_smem = 0;
    if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, cur_dev) != cudaSuccess ||
        optin_smem <= 0) {
      (void)cudaGetLastError();
      if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlock, cur_dev) != cudaSuccess ||
          optin_smem <= 0) {
        (void)cudaGetLastError();
        optin_smem = (sm_major_ == 7) ? static_cast<int>(kQ4Sm70SmemLimitBytes) : 49152;
      }
    }
    max_smem_per_block_ = static_cast<size_t>(optin_smem);
    warp_size_ = 32;
    backend_tag_ = "Backend=CUDA(sm_" + std::to_string(sm_code) + ")";
    if (sim_amd_) {
      backend_tag_ += " Sim=AMD-RDNA-Wave32-64KiB";
    } else if (sim_sm70_) {
      backend_tag_ += " Sim=V100-sm70";
    }
  }
#endif

  is_amd_mode_ = is_hip_ || sim_amd_;
  is_sm70_mode_ = !is_amd_mode_ && (sim_sm70_ || (sm_major_ > 0 && (sm_major_ * 10 + sm_minor_) < 80));
  if (is_amd_mode_) {
    max_smem_per_block_ = std::min(max_smem_per_block_, kQ4AmdLdsLimitBytes);
  } else if (is_sm70_mode_) {
    max_smem_per_block_ = std::min(max_smem_per_block_, kQ4Sm70SmemLimitBytes);
  }
  if (is_amd_mode_ || is_sm70_mode_) {
    // Disable Hopper/Blackwell PDL on V100, AMD HIP, and virtual-silicon simulation paths.
    q4_set_pdl_mask(0);
  }

  // Keep CUDA Graphs enabled by default on native CUDA GPUs (Volta sm_70 through Blackwell sm_120a)
  // and RDNA 4 (YSKN_HIP_RDNA4); keep other AMD HIP / AMD virtual-silicon default OFF unless
  // explicitly overridden with YSKN_Q4_CUDA_GRAPH=1 (or YSKN_Q4_GRAPH=1), and allow disabling via =0.
#if defined(YSKN_HIP_RDNA4)
  graph_allowed_ = !sim_amd_;
#else
  graph_allowed_ = !is_amd_mode_;
#endif
  if (const char* cg = std::getenv("YSKN_Q4_CUDA_GRAPH")) {
    graph_allowed_ = (std::atoi(cg) != 0);
  } else if (const char* cg2 = std::getenv("YSKN_Q4_GRAPH")) {
    graph_allowed_ = (std::atoi(cg2) != 0);
  }

  // GDN WY chunk64 prefill requires 85 KiB dynamic SMEM (Stage 1) + sm_80+ TF32 MMA on CUDA,
  // or 44 KiB LDS (kQ4GdnChunk64S1Smem) + native gfx12 FP16 WMMA on RDNA 4 (YSKN_HIP_RDNA4).
  // Other AMD and V100 paths can use the smaller portable WY workspace.
#if defined(YSKN_HIP_RDNA4)
  use_gdn_chunk64_ = (!sim_amd_ && !is_sm70_mode_ && max_smem_per_block_ >= kQ4GdnChunk64S1Smem);
#else
  use_gdn_chunk64_ = (!is_amd_mode_ && !is_sm70_mode_ && max_smem_per_block_ >= kQ4GdnChunk64S1Smem);
#endif
  if (const char* gc = std::getenv("YSKN_Q4_GDN_CHUNK64")) {
    use_gdn_chunk64_ = (std::atoi(gc) != 0);
  }
  if (use_gdn_chunk64_ && (is_amd_mode_ || is_sm70_mode_)) {
    validate_dynamic_smem(kQ4GdnChunk64S1Smem, "EngineQwen4::init(gdn_prefill_chunk64 S1_SMEM)");
  }

  if (const char* tm = std::getenv("Q4_DFLASH_TAP")) {
    dflash_tap_mode_ = std::atoi(tm);
  }
  hybrid_.init_from_env();

  Yqk4Container c;
  c.open(yq4_path);
  H_ = c.meta.at("hidden_size").get<int>();
  L_ = c.meta.at("num_layers").get<int>();
  V_ = c.meta.at("vocab_size").get<int>();
  hc_ = c.meta.at("hc_count").get<int>();
  hc_lr_ = c.meta.at("hc_lowrank").get<int>();
  eps_ = c.meta.at("rms_norm_eps").get<float>();
  rope_theta_ = c.meta.at("rope_theta").get<float>();
  const int ple_layer = c.meta.at("ple_layer").get<int>();
  ple_layer_idx_ = ple_layer;
  const auto ltypes = c.meta.at("layer_types").get<std::vector<int>>();

  // Optional YASAKANI LNORD metadata & shared LUTs (LNORD_FORMAT_SPEC.md)
  if (c.meta.contains("lnord") && c.meta["lnord"].is_object()) {
    const auto& lm = c.meta["lnord"];
    lnord_sign_seed_ = lm.value("sign_seed", 7u);
    lnord_sh_gu_contig_ = (lm.value("sh_gu_layout", std::string("")) == "contiguous_gate_up");
  }
  const int ks[3] = {4, 6, 8};
  for (int ki = 0; ki < 3; ++ki) {
    const std::string ks_str = std::to_string(ks[ki]);
    if (c.has("lnord.lut_k" + ks_str)) {
      const auto& e = c.entry("lnord.lut_k" + ks_str);
      d_lnord_lut_f16_[ki] = static_cast<uint16_t*>(alloc_gpu(e.bytes));
      ck(q4_h2d_staged(d_lnord_lut_f16_[ki], c.ptr("lnord.lut_k" + ks_str), e.bytes), "lut_f16");
      has_lnord_ = true;
    }
    if (c.has("lnord.lut8_k" + ks_str)) {
      const auto& e = c.entry("lnord.lut8_k" + ks_str);
      d_lnord_lut8_[ki] = static_cast<uint16_t*>(alloc_gpu(e.bytes));
      ck(q4_h2d_staged(d_lnord_lut8_[ki], c.ptr("lnord.lut8_k" + ks_str), e.bytes), "lut8");
      has_lnord_ = true;
    }
    if (c.has("lnord.gamma_k" + ks_str)) {
      std::memcpy(&lnord_gamma_[ki], c.ptr("lnord.gamma_k" + ks_str), sizeof(float));
    }
  }

  {
    ple_mmap_.open(ple_path);
    bool is_ple4 = false;
    const Ple8Header ph = parse_ple_header_any(ple_mmap_.base, ple_mmap_.size, is_ple4);
    const size_t tbytes = is_ple4 ? (size_t(ph.total_rows) * 66ull) : (size_t(ph.total_rows) * ph.dim);
    ple_total_rows_ = ph.total_rows;
    ple_meta_.is_ple4 = is_ple4;
    ple_meta_.weight_scale = ph.weight_scale;
    ple_meta_.eos_id = ph.eos_token_id;
    std::memcpy(ple_meta_.mult, ph.multipliers, sizeof(ple_meta_.mult));
    std::memcpy(ple_meta_.vsizes, ph.vocab_sizes, sizeof(ple_meta_.vsizes));
    std::memcpy(ple_meta_.offsets, ph.offsets, sizeof(ple_meta_.offsets));

    bool want_mmap = (ple_mode_req == 3);  // YSKN_Q4_PLE_MMAP
    if (!want_mmap) {
      std::printf("[EngineQwen4] Allocating %.2f GiB Pinned Mapped Host RAM for PLE %s table...\n",
                  double(tbytes) / (1024.0 * 1024.0 * 1024.0), is_ple4 ? "Q4_0" : "FP8");
      std::fflush(stdout);
      cudaError_t ce = cudaHostAlloc(&h_ple_pinned_, tbytes, cudaHostAllocMapped);
      if (ce != cudaSuccess) {
        (void)cudaGetLastError();
        std::printf("[EngineQwen4] Pinned PLE allocation (%.2f GiB) failed (%s); falling back to NVMe mmap mode...\n",
                    double(tbytes) / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(ce));
        std::fflush(stdout);
        want_mmap = true;
      } else {
        void* dev_ptr = nullptr;
        cudaError_t ge = cudaHostGetDevicePointer(&dev_ptr, h_ple_pinned_, 0);
        if (ge != cudaSuccess || !dev_ptr) {
          (void)cudaGetLastError();
          std::printf("[EngineQwen4] cudaHostGetDevicePointer for PLE failed (%s); falling back to NVMe mmap mode...\n",
                      cudaGetErrorString(ge));
          std::fflush(stdout);
          cudaFreeHost(h_ple_pinned_);
          h_ple_pinned_ = nullptr;
          want_mmap = true;
        } else {
          host_ple_bytes_ = tbytes;
          std::memcpy(h_ple_pinned_, ple_mmap_.base + 512, tbytes);
          ple_meta_.d_ple_fp8 = static_cast<const uint8_t*>(dev_ptr);
          ple_mmap_.release_file_pages();
          ple_mmap_.close();
        }
      }
    }
    if (want_mmap) {
      ple_is_mmap_ = true;
      ple_meta_.d_ple_fp8 = nullptr;
      const size_t f32_bytes = size_t(kTmax) * 2048ull * sizeof(float);
      const size_t f16_bytes = size_t(kTmax) * 2048ull * sizeof(uint16_t);
      ck(cudaMallocHost(&h_ple_stage_f32_, f32_bytes), "cudaMallocHost PLE mmap f32 stage");
      ck(cudaMallocHost(&h_ple_stage_h_, f16_bytes), "cudaMallocHost PLE mmap f16 stage");
      ck(cudaEventCreateWithFlags(&ev_ple_stage_done_, cudaEventDisableTiming), "ev_ple_stage_done");
      for (int b = 0; b < 256; ++b) {
        ple_e4m3_lut_[b] = ple_e4m3_host(static_cast<uint8_t>(b)) * ph.weight_scale;
      }
      host_ple_bytes_ = f32_bytes + f16_bytes;
#if !defined(YSKN_HIP_RDNA4)
      ple_pipeline_ = ple_pipeline_on();
      if (ple_pipeline_) {
        ck(cudaMallocHost(&h_ple_stage_next_f32_, f32_bytes), "cudaMallocHost PLE mmap next f32 stage");
        ck(cudaMallocHost(&h_ple_stage_next_h_, f16_bytes), "cudaMallocHost PLE mmap next f16 stage");
        host_ple_bytes_ += f32_bytes + f16_bytes;
      }
#endif
      std::printf("[EngineQwen4] Using NVMe mmap for PLE %s table (%.2f GiB file, %.2f MiB pinned staging)...\n",
                  is_ple4 ? "Q4_0" : "FP8",
                  double(tbytes) / (1024.0 * 1024.0 * 1024.0),
                  double(host_ple_bytes_) / (1024.0 * 1024.0));
      std::fflush(stdout);
    }
  }
  d_ple_ctx2_ = static_cast<int32_t*>(alloc_gpu(2 * sizeof(int32_t)));

  vram_trace_phase("embed+head", vram_bytes());
  embed_ = upload_linear(c, "embed", /*has_rot_out=*/false);
  lm_head_ = upload_linear(c, "lm_head", /*has_rot_out=*/false);
  final_hc_norm_ = upload_f32(c, "final_hc.norm");
  final_hc_down_ = upload_linear(c, "final_hc.down", false);
  final_hc_up_ = upload_linear(c, "final_hc.up", false);
  hc_is_q8_ = (final_hc_down_.dtype == DT_Q8_32);
  hc_is_nvfp4_ = (final_hc_down_.dtype == DT_NVFP4);
  hc_is_mxfp8_ = (final_hc_down_.dtype == DT_MXFP8);

  n_gdn_base_ = 0;
  n_qsa_base_ = 0;
  for (int i = 0; i < L_; ++i) {
    if (ltypes[i] == 1) ++n_qsa_base_;
    else ++n_gdn_base_;
  }

  // Optional Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`)
  const char* loop_env = std::getenv("YSKN_Q4_LOOP_ADAPTER");
  if (!loop_env || !loop_env[0]) {
    loop_env = std::getenv("YSKN_LOOP_ADAPTER");
  }
  if (loop_env && loop_env[0]) {
    int loop_max_tok = kTmax;
    if (const char* lc = std::getenv("YSKN_Q4_LOOP_CHUNK")) {
      const int v = std::atoi(lc);
      if (v >= 8) loop_max_tok = std::min(v, kTmax);
    }
    Q4LoopLoadOptions lopt{};
    lopt.ckpt_path = loop_env;
    lopt.num_layers = L_;
    lopt.hc_count = hc_;
    lopt.hidden_size = H_;
    lopt.read_env = true;
    q4_loop_load(loop_, lopt, loop_max_tok, /*alloc_own_norm_scratch=*/false);
    if (loop_.on) {
      if (ple_layer_idx_ >= loop_.cfg.core_start && ple_layer_idx_ < loop_.cfg.core_end) {
        throw std::runtime_error("EngineQwen4: PLE layer cannot lie inside looped core range");
      }
      const int eff_L = L_ + (loop_.cfg.num_passes - 1) * (loop_.cfg.core_end - loop_.cfg.core_start);
      std::printf("[EngineQwen4] Loop adapter loaded: %s (fmt=%s, T=%d -> %dL, core=[%d..%d), mixers=%zu, omega=%.2f, ref=%s, think_only=%d%s, adapter=%.2f MiB, scratch=%.2f MiB, chunk<=%d)\n",
                  loop_.cfg.resolved_ckpt_path.c_str(),
                  q4_loop_format_name(loop_.cfg.format),
                  loop_.cfg.num_passes, eff_L,
                  loop_.cfg.core_start, loop_.cfg.core_end,
                  loop_.mixers.size(),
                  loop_.cfg.cd_omega,
                  loop_.cfg.cd_ref_first ? "first" : "prev",
                  loop_.cfg.cd_think_only ? 1 : 0,
                  loop_.cfg.zero_mode ? ", ZERO_MODE" : "",
                  double(loop_.adapter_bytes) / (1024.0 * 1024.0),
                  double(loop_.scratch_bytes) / (1024.0 * 1024.0),
                  loop_.max_tokens);
      std::fflush(stdout);
    }
  }

  const int n_loop_extra = loop_.on ? (loop_.cfg.num_passes - 1) : 0;
  int core_gdn = 0, core_qsa = 0;
  if (loop_.on) {
    for (int i = loop_.cfg.core_start; i < loop_.cfg.core_end; ++i) {
      if (ltypes[i] == 1) ++core_qsa;
      else ++core_gdn;
    }
  }
  n_gdn_total_ = n_gdn_base_ + n_loop_extra * core_gdn;
  n_qsa_total_ = n_qsa_base_ + n_loop_extra * core_qsa;

  vram_trace_phase("gdn-state", vram_bytes());
  { VramTag vt("gdn_S_pool+conv_pool");
  d_gdn_S_pool_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * 32ull * 128 * 128 * sizeof(float)));
  d_gdn_conv_pool_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * 8192ull * 3 * sizeof(float)));
  }
  vram_trace_phase("layers", vram_bytes());

  if (const char* he = std::getenv("YSKN_Q4_HOST_EXPERT_LAYERS")) {
    char* end = nullptr;
    const long v = std::strtol(he, &end, 10);
    if (end == he || *end != '\0' || v < 0 || v > L_) {
      throw std::runtime_error(std::string("YSKN_Q4_HOST_EXPERT_LAYERS must be an integer in [0, ") + std::to_string(L_) +
                               "], got '" + he + "'");
    }
    host_expert_layers_ = int(v);
  }
  if (host_expert_layers_ > 0) {
    std::printf("[EngineQwen4] host expert layers: the routed-expert codes of layers %d..%d go to pinned mapped host RAM "
                "(YSKN_Q4_HOST_EXPERT_LAYERS=%d)\n", L_ - host_expert_layers_, L_ - 1, host_expert_layers_);
    std::fflush(stdout);
  }
  layers_.resize(L_);
  const int max_groups = (max_ctx_ + 3) / 4;
  auto kv_array = [&](int heads, size_t row_bytes, int group = 1) -> void* {
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
    if (kv_pages_) return kv_pages_->reserve(heads, row_bytes, group);
#endif
    return alloc_gpu(size_t(heads) * size_t(group == 4 ? max_groups : max_ctx_) * row_bytes);
  };
  auto allocate_rotg4 = [&](Q4RotG4Layer& rot) {
    rot.enabled = true;
    rot.max_ctx = max_ctx_;
    rot.kp = static_cast<uint8_t*>(kv_array(2, 128));
    rot.vp = static_cast<uint8_t*>(kv_array(2, 128));
    rot.ks = static_cast<uint64_t*>(kv_array(2, sizeof(uint64_t)));
    rot.vs = static_cast<uint64_t*>(kv_array(2, sizeof(uint64_t)));
    rot.ksink = static_cast<uint16_t*>(alloc_gpu(size_t(2) * Q4RotG4Layer::kSinks * 256 * 2));
    rot.vsink = static_cast<uint16_t*>(alloc_gpu(size_t(2) * Q4RotG4Layer::kSinks * 256 * 2));
    rot.kring = static_cast<uint16_t*>(alloc_gpu(size_t(2) * Q4RotG4Layer::kRing * 256 * 2));
    rot.vring = static_cast<uint16_t*>(alloc_gpu(size_t(2) * Q4RotG4Layer::kRing * 256 * 2));
    rot.rtag = static_cast<int32_t*>(alloc_gpu(size_t(Q4RotG4Layer::kRing) * sizeof(int32_t)));
  };
  int gi = 0, qi = 0;
  for (int i = 0; i < L_; ++i) {
    auto& lw = layers_[i];
    const std::string p = "L" + std::to_string(i) + ".";
    lw.is_qsa = (ltypes[i] == 1);
    lw.has_ple = (i == ple_layer);
    if (lw.is_qsa) lw.qsa_idx = qi++;
    else lw.gdn_idx = gi++;

    lw.attn_hc_norm = upload_f32(c, p + "attn_hc.norm");
    lw.attn_hc_down = upload_linear(c, p + "attn_hc.down", false);
    lw.attn_hc_inj = upload_linear(c, p + "attn_hc.inj", false);
    lw.attn_hc_up = upload_linear(c, p + "attn_hc.up", false);

    lw.mlp_hc_norm = upload_f32(c, p + "mlp_hc.norm");
    lw.mlp_hc_down = upload_linear(c, p + "mlp_hc.down", false);
    lw.mlp_hc_inj = upload_linear(c, p + "mlp_hc.inj", false);
    lw.mlp_hc_up = upload_linear(c, p + "mlp_hc.up", false);

    if (lw.has_ple) {
      lw.ple_key = upload_linear(c, p + "ple.key_proj", /*has_rot_out=*/true);
      lw.ple_val = upload_linear(c, p + "ple.val_proj", /*has_rot_out=*/true);
      lw.ple_norm_key = upload_f32(c, p + "ple.norm_key");
      lw.ple_norm_query = upload_f32(c, p + "ple.norm_query");
      lw.ple_norm_conv = upload_f32(c, p + "ple.norm_conv");
      lw.ple_conv1d = upload_f32(c, p + "ple.conv1d");
      lw.ple_conv_st = static_cast<float*>(alloc_gpu(8192ull * 9 * sizeof(float)));
    }

    if (!lw.is_qsa) {
      lw.gdn_qkvz = upload_linear(c, p + "gdn.qkvz", /*has_rot_out=*/true);
      lw.gdn_ab = upload_linear(c, p + "gdn.ab", false);
      lw.gdn_out = upload_linear(c, p + "gdn.out", /*has_rot_out=*/true);
      lw.gdn_conv1d = upload_f32(c, p + "gdn.conv1d");
      lw.gdn_A_log = upload_f32(c, p + "gdn.A_log");
      lw.gdn_dt_bias = upload_f32(c, p + "gdn.dt_bias");
      lw.gdn_norm = upload_f32(c, p + "gdn.norm");
      lw.gdn_conv_st = d_gdn_conv_pool_ + size_t(lw.gdn_idx) * 8192ull * 3;
      lw.gdn_S = d_gdn_S_pool_ + size_t(lw.gdn_idx) * 32ull * 128 * 128;
    } else {
      const bool has_unified = c.has(p + "qsa.qkv_idx") || c.has(p + "qsa.qkv_idx.q") ||
                               c.has(p + "qsa.qkv_idx.w") || c.has(p + "qsa.qkv_idx.m") ||
                               c.has(p + "qsa.qkv_idx.lno");
      if (has_unified) {
        lw.qsa_split_qkv = false;
        lw.qsa_qkv_idx = upload_linear(c, p + "qsa.qkv_idx", false);
      } else {
        lw.qsa_split_qkv = true;
        qsa_has_split_ = true;
        lw.qsa_qkv = upload_linear(c, p + "qsa.qkv", /*has_rot_out=*/true);
        lw.qsa_idx_qk = upload_linear(c, p + "qsa.idx_qk", /*has_rot_out=*/false);
      }
      lw.qsa_o = upload_linear(c, p + "qsa.o", /*has_rot_out=*/true);
      lw.qsa_q_norm = upload_f32(c, p + "qsa.q_norm");
      lw.qsa_k_norm = upload_f32(c, p + "qsa.k_norm");
      lw.qsa_iq_norm = upload_f32(c, p + "qsa.iq_norm");
      lw.qsa_ik_norm = upload_f32(c, p + "qsa.ik_norm");

      if (!use_rotg4_) {
        const size_t kv_bytes = size_t(2) * max_ctx_ * 256 * sizeof(uint16_t);
        lw.k_bf16 = static_cast<uint16_t*>(alloc_gpu(kv_bytes));
        lw.v_bf16 = static_cast<uint16_t*>(alloc_gpu(kv_bytes));
      } else {
        allocate_rotg4(lw.rotg4);
      }
      lw.idx_kp_fp8 = static_cast<uint8_t*>(kv_array(1, 128, 4));
      lw.idx_kp_sc = static_cast<float*>(kv_array(1, sizeof(float), 4));
      lw.idx_tail_k = static_cast<float*>(alloc_gpu(128 * sizeof(float)));
      lw.idx_tail_pos0 = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
      lw.idx_tail_len = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
    }

    lw.moe_router = upload_linear(c, p + "moe.router", false);
    lw.sh_gu = upload_linear(c, p + "sh.gu", /*has_rot_out=*/true);
    lw.sh_down = upload_linear(c, p + "sh.down", /*has_rot_out=*/true);
    lw.sh_gu_contiguous = lnord_sh_gu_contig_ || is_lnord_dtype(lw.sh_gu.dtype);
    lw.sh_gate = upload_f32(c, p + "sh.gate");

    auto up_raw = [&](const std::string& n) -> void* {
      VramTag vt(n);
      const auto& e = c.entry(n);
      void* d = alloc_gpu(e.bytes);
      ck(q4_h2d_staged(d, c.ptr(n), e.bytes), n.c_str());
      return d;
    };
    const bool host_experts = host_expert_layers_ > 0 && i >= L_ - host_expert_layers_;
    // Same bytes, same layout, one allocation per tensor (page-aligned base, like cudaMalloc's); only the residence changes.
    auto up_host = [&](const std::string& n) -> void* {
      const auto& e = c.entry(n);
      const size_t sz = std::max<size_t>(e.bytes, 256);
      void* hp = nullptr;
      cudaError_t ae = cudaHostAlloc(&hp, sz, cudaHostAllocMapped);
      if (ae != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error("YSKN_Q4_HOST_EXPERT_LAYERS: cudaHostAlloc(" + std::to_string(sz) + " B) for " + n +
                                 " failed (" + cudaGetErrorString(ae) + "); " + std::to_string(host_expert_bytes_ >> 20) +
                                 " MiB were already pinned.  Lower the value, free host RAM or raise the memlock limit.");
      }
      host_expert_allocs_.p.push_back(hp);  // freed by the destructor even if the next step throws
      std::memcpy(hp, c.ptr(n), e.bytes);
      void* dp = nullptr;
      cudaError_t ge = cudaHostGetDevicePointer(&dp, hp, 0);
      if (ge != cudaSuccess || !dp) {
        (void)cudaGetLastError();
        throw std::runtime_error("YSKN_Q4_HOST_EXPERT_LAYERS: cudaHostGetDevicePointer for " + n + " failed (" +
                                 cudaGetErrorString(ge) + ")");
      }
      host_expert_bytes_ += sz;
      return dp;
    };

    if (c.has(p + "moe.w13.lno")) {
      lw.moe_is_lnord = true;
      moe_is_lnord_ = true;
      has_lnord_ = true;
      const auto& e13 = c.entry(p + "moe.w13.lno");
      const int k13 = lnord_k_from_dtype(e13.dtype);
      const int ki13 = lnord_k_idx(k13);
      if (!d_lnord_lut8_[ki13]) {
        throw std::runtime_error("Missing lnord.lut8_k" + std::to_string(k13) + " for " + p + "moe.w13");
      }
      const auto& e2 = c.entry(p + "moe.w2.lno");
      const int k2 = lnord_k_from_dtype(e2.dtype);
      const int ki2 = lnord_k_idx(k2);
      if (!d_lnord_lut8_[ki2]) {
        throw std::runtime_error("Missing lnord.lut8_k" + std::to_string(k2) + " for " + p + "moe.w2");
      }
      lw.moe_lnord.K = k13;
      lw.moe_lnord.K_w13 = k13;
      lw.moe_lnord.K_w2 = k2;
      lw.moe_lnord.E = 256;
      lw.moe_lnord.H = H_;
      lw.moe_lnord.I = 512;
      lw.moe_lnord.experts_in_host = host_experts;
      lw.moe_lnord.w13_lno = static_cast<const uint4*>(host_experts ? up_host(p + "moe.w13.lno") : up_raw(p + "moe.w13.lno"));
      lw.moe_lnord.w13_lut8 = d_lnord_lut8_[ki13];
      lw.moe_lnord.w13_lut_stride = 0;
      lw.moe_lnord.w13_tau = upload_f16_as_tau(c, p + "moe.w13.sc", lnord_gamma_[ki13]);
      lw.moe_lnord.w2_lno = static_cast<const uint4*>(host_experts ? up_host(p + "moe.w2.lno") : up_raw(p + "moe.w2.lno"));
      lw.moe_lnord.w2_lut8 = d_lnord_lut8_[ki2];
      lw.moe_lnord.w2_lut_stride = 0;
      lw.moe_lnord.w2_tau = upload_f16_as_tau(c, p + "moe.w2.sc", lnord_gamma_[ki2]);
      lw.moe_lnord.sg_in_w13 = get_lnord_sign(H_, 0);
      lw.moe_lnord.sg_out_g = get_lnord_sign(512, H_);
      lw.moe_lnord.sg_out_u = get_lnord_sign(512, H_ + 512);
      lw.moe_lnord.sg_in_w2 = get_lnord_sign(512, 0);
      lw.moe_lnord.sg_out_w2 = get_lnord_sign(H_, 512);
    } else {
      lw.w13 = static_cast<uint8_t*>(up_raw(p + "moe.w13"));
      lw.w13_sc = static_cast<uint8_t*>(up_raw(p + "moe.w13_sc"));
      lw.w13_outer = static_cast<float*>(up_raw(p + "moe.w13_outer"));
      lw.w2 = static_cast<uint8_t*>(up_raw(p + "moe.w2"));
      lw.w2_sc = static_cast<uint8_t*>(up_raw(p + "moe.w2_sc"));
      lw.w2_outer = static_cast<float*>(up_raw(p + "moe.w2_outer"));
    }
  }

  // Allocate state-only Extra-Pass slots when Loop adapter is active (0 B weight duplication!)
  if (loop_.on) {
    const int cs = loop_.cfg.core_start;
    const int ce = loop_.cfg.core_end;
    const int clen = ce - cs;
    loop_slots_.resize(size_t(n_loop_extra));
    int next_gi = n_gdn_base_;
    int next_qi = n_qsa_base_;
    for (int e = 0; e < n_loop_extra; ++e) {
      loop_slots_[size_t(e)].resize(size_t(clen));
      for (int j = 0; j < clen; ++j) {
        const int lid = cs + j;
        auto& sl = loop_slots_[size_t(e)][size_t(j)];
        sl.layer_id = lid;
        sl.is_qsa = layers_[size_t(lid)].is_qsa;
        if (!sl.is_qsa) {
          sl.gdn_slot_idx = next_gi++;
          sl.gdn_conv_st = d_gdn_conv_pool_ + size_t(sl.gdn_slot_idx) * 8192ull * 3;
          sl.gdn_S = d_gdn_S_pool_ + size_t(sl.gdn_slot_idx) * 32ull * 128 * 128;
        } else {
          sl.qsa_slot_idx = next_qi++;
          if (!use_rotg4_) {
            const size_t kv_bytes = size_t(2) * max_ctx_ * 256 * sizeof(uint16_t);
            sl.k_bf16 = static_cast<uint16_t*>(alloc_gpu(kv_bytes));
            sl.v_bf16 = static_cast<uint16_t*>(alloc_gpu(kv_bytes));
          } else {
            allocate_rotg4(sl.rotg4);
          }
          sl.idx_kp_fp8 = static_cast<uint8_t*>(kv_array(1, 128, 4));
          sl.idx_kp_sc = static_cast<float*>(kv_array(1, sizeof(float), 4));
          sl.idx_tail_k = static_cast<float*>(alloc_gpu(128 * sizeof(float)));
          sl.idx_tail_pos0 = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
          sl.idx_tail_len = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
        }
      }
    }
  }

#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
  if (kv_pages_) kv_pages_->seal();
#endif
  if (host_expert_layers_ > 0) {
    std::printf("[EngineQwen4] host expert layers: %d, %.1f MiB of expert codes in pinned mapped host RAM (not in VRAM)\n",
                host_expert_layers_, double(host_expert_bytes_) / 1048576.0);
    std::fflush(stdout);
  }
  // Experimental: YSKN_Q4_EXPERT_CACHE_SLOTS=S caches up to S routed experts of the host-resident layers in VRAM (decode only).
  if (const char* xs = std::getenv("YSKN_Q4_EXPERT_CACHE_SLOTS"); xs && std::atoi(xs) > 0 && host_expert_layers_ > 0) {
    VramTag vt_xc("expert cache");
    Q4XCache c{};
    c.M = host_expert_layers_;
    // At least 16 slots (one call resolves up to 8 experts and never evicts its own); more slots than cached experts
    // (256 per layer) would never be used.
    c.S = std::min(std::max(16, std::atoi(xs)), c.M * 256);
    c.L0 = L_ - c.M;
    std::vector<const uint4*> h_b13(c.M), h_b2(c.M);
    std::vector<unsigned long long> h_n13(c.M), h_n2(c.M);
    for (int l = 0; l < c.M; ++l) {
      const auto& mw = layers_[size_t(c.L0 + l)].moe_lnord;
      if (!layers_[size_t(c.L0 + l)].moe_is_lnord || !mw.w13_lno || !mw.w2_lno)
        throw std::runtime_error("YSKN_Q4_EXPERT_CACHE_SLOTS: host layer " + std::to_string(c.L0 + l) + " is not LNORD");
      h_b13[l] = mw.w13_lno;
      h_b2[l] = mw.w2_lno;
      h_n13[l] = q4_lnord_matrix_bytes(2 * mw.I, mw.H, mw.effective_k_w13()) / 16;
      h_n2[l] = q4_lnord_matrix_bytes(mw.H, mw.I, mw.effective_k_w2()) / 16;
      c.slot13 = std::max(c.slot13, h_n13[l]);
      c.slot2 = std::max(c.slot2, h_n2[l]);
    }
    const size_t pool_bytes = size_t(c.S) * size_t(c.slot13 + c.slot2) * 16;
    try {
      c.pool13 = static_cast<uint4*>(alloc_gpu(size_t(c.S) * c.slot13 * 16));
      c.pool2 = static_cast<uint4*>(alloc_gpu(size_t(c.S) * c.slot2 * 16));
    } catch (const std::runtime_error& ex) {
      // Keeps the original text (a load out of device memory is recognised by it) and names what did not fit.
      throw std::runtime_error(std::string(ex.what()) + " (expert cache: " + std::to_string(c.S) + " slots need " +
                               std::to_string(pool_bytes >> 20) + " MiB of VRAM; use fewer slots or more host expert layers)");
    }
    c.map = static_cast<int32_t*>(alloc_gpu(size_t(c.M) * 256 * sizeof(int32_t)));
    c.owner = static_cast<int32_t*>(alloc_gpu(size_t(c.S) * sizeof(int32_t)));
    c.stamp = static_cast<unsigned long long*>(alloc_gpu(size_t(c.S) * sizeof(unsigned long long)));
    c.clock = static_cast<unsigned long long*>(alloc_gpu(sizeof(unsigned long long)));
    c.miss = static_cast<int32_t*>(alloc_gpu(17 * sizeof(int32_t)));
    c.stats = static_cast<unsigned long long*>(alloc_gpu(3 * sizeof(unsigned long long)));
    if (const char* ck_env = std::getenv("YSKN_Q4_EXPERT_CACHE_CHECK"); ck_env && std::atoi(ck_env) > 0) c.check = 1;
    // Test hook: start the clock elsewhere (e.g. 4294967000 to cross the 32-bit boundary within a run).
    unsigned long long clock0 = 0;
    if (const char* c0 = std::getenv("YSKN_Q4_EXPERT_CACHE_CLOCK0"); c0 && *c0) clock0 = std::strtoull(c0, nullptr, 10);
    auto** e13 = static_cast<const uint4**>(alloc_gpu(size_t(c.M) * 256 * sizeof(void*)));
    auto** e2 = static_cast<const uint4**>(alloc_gpu(size_t(c.M) * 256 * sizeof(void*)));
    auto** b13 = static_cast<const uint4**>(alloc_gpu(size_t(c.M) * sizeof(void*)));
    auto** b2 = static_cast<const uint4**>(alloc_gpu(size_t(c.M) * sizeof(void*)));
    auto* n13 = static_cast<unsigned long long*>(alloc_gpu(size_t(c.M) * sizeof(unsigned long long)));
    auto* n2 = static_cast<unsigned long long*>(alloc_gpu(size_t(c.M) * sizeof(unsigned long long)));
    std::vector<const uint4*> h_e13(size_t(c.M) * 256), h_e2(size_t(c.M) * 256);
    for (int l = 0; l < c.M; ++l)
      for (int e = 0; e < 256; ++e) {
        h_e13[size_t(l) * 256 + e] = h_b13[l] + size_t(e) * h_n13[l];
        h_e2[size_t(l) * 256 + e] = h_b2[l] + size_t(e) * h_n2[l];
      }
    ck(cudaMemset(c.map, 0xFF, size_t(c.M) * 256 * sizeof(int32_t)), "xcache map");
    ck(cudaMemset(c.owner, 0xFF, size_t(c.S) * sizeof(int32_t)), "xcache owner");
    {
      // Unused slots start at clock0 (the oldest possible), so they are taken before any used slot.
      std::vector<unsigned long long> h_stamp(size_t(c.S), clock0);
      ck(cudaMemcpy(c.stamp, h_stamp.data(), h_stamp.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "xcache stamp");
    }
    ck(cudaMemcpy(c.clock, &clock0, sizeof(unsigned long long), cudaMemcpyHostToDevice), "xcache clock");
    ck(cudaMemset(c.miss, 0, 17 * sizeof(int32_t)), "xcache miss");
    ck(cudaMemset(c.stats, 0, 3 * sizeof(unsigned long long)), "xcache stats");
    ck(cudaMemcpy(e13, h_e13.data(), h_e13.size() * sizeof(void*), cudaMemcpyHostToDevice), "xcache eptr13");
    ck(cudaMemcpy(e2, h_e2.data(), h_e2.size() * sizeof(void*), cudaMemcpyHostToDevice), "xcache eptr2");
    ck(cudaMemcpy(b13, h_b13.data(), h_b13.size() * sizeof(void*), cudaMemcpyHostToDevice), "xcache base13");
    ck(cudaMemcpy(b2, h_b2.data(), h_b2.size() * sizeof(void*), cudaMemcpyHostToDevice), "xcache base2");
    ck(cudaMemcpy(n13, h_n13.data(), h_n13.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "xcache n13");
    ck(cudaMemcpy(n2, h_n2.data(), h_n2.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "xcache n2");
    c.eptr13 = e13;
    c.eptr2 = e2;
    c.base13 = b13;
    c.base2 = b2;
    c.n13 = n13;
    c.n2 = n2;
    // Experimental: YSKN_Q4_EXPERT_CACHE_PREFILL=1 also lets the T > 1 kernels read the experts that are in a slot (read only).
    bool xc_prefill = false;
    if (const char* xp = std::getenv("YSKN_Q4_EXPERT_CACHE_PREFILL"); xp && std::atoi(xp) > 0) xc_prefill = true;
    for (int l = 0; l < c.M; ++l) {
      auto& mw = layers_[size_t(c.L0 + l)].moe_lnord;
      mw.w13_eptr = e13 + size_t(l) * 256;
      mw.w2_eptr = e2 + size_t(l) * 256;
      if (xc_prefill) {
        mw.w13_eptr_mt = mw.w13_eptr;
        mw.w2_eptr_mt = mw.w2_eptr;
      }
    }
    xcache_ = c;
    std::printf("[EngineQwen4] expert cache: %d slots (%.1f MiB VRAM) for the last %d host layers (%d..%d), %s%s\n",
                c.S, double(pool_bytes) / 1048576.0, c.M, c.L0, L_ - 1,
                xc_prefill ? "decode fills, prompt reads use the slots" : "decode only", c.check ? ", invariant check ON" : "");
    std::fflush(stdout);
  }
  vram_trace_phase("activations", vram_bytes());
  VramTag vt_act("activations(kTmax)");
  d_ids_ = static_cast<int32_t*>(alloc_gpu(kTmax * sizeof(int32_t)));
  d_pos0_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
  d_tok_out_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
  d_H_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 8192 * 4));
  d_Hn_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 8192 * 4));
  d_Hn_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 8192 * 2));
  d_Hn_qx_ = static_cast<int32_t*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_Hn_xsc_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 256 * 4));
  d_hc_lo_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 256 * 4));
  d_hc_lo_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 256 * 2));
  d_hc_inj_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4 * 4));
#if defined(YSKN_HIP_RDNA4)
  d_hc_inj_part4_ = static_cast<float*>(alloc_gpu(size_t(4) * kTmax * 4 * sizeof(float)));
  d_hc_r_inv_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4 * sizeof(float)));
#endif
  d_x_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_x_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 2048 * 2));
  d_y_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_ple_emb_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_ple_emb_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 2048 * 2));
  d_ple_k_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 8192 * 4));
  d_ple_v_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_ple_gv_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 8192 * 4));
  d_ple_gvn_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 8192 * 4));
  d_qkvz_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 12288 * 4));
  d_ab_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 64 * 4));
  d_gq_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_gk_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_gv_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4096 * 4));
  d_gz_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4096 * 4));
  d_gbeta_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 32 * 4));
  d_gg_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 32 * 4));
  d_gcore_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4096 * 4));
  d_gout_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4096 * 4));
  d_gout_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 4096 * 2));
  d_qsa_in_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 9856 * 4));
  if (qsa_has_split_) {
    d_qsa_qkv_tmp_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 9216 * 4));
    d_qsa_idx_tmp_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 640 * 4));
  }
  d_qsa_q_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4096 * 4));
  d_qsa_gate_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4096 * 4));
  d_qsa_iq_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 512 * 4));
  d_qsa_out_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4096 * 4));
  d_qsa_out_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 4096 * 2));
  if (use_rotg4_ && n_qsa_total_ > 0) {
    const size_t saved_bytes = size_t(2) * kTmax * 256 * sizeof(uint16_t);
    d_qsa_saved_k_ = static_cast<uint16_t*>(alloc_gpu(saved_bytes));
    d_qsa_saved_v_ = static_cast<uint16_t*>(alloc_gpu(saved_bytes));
    d_qsa_saved_tags_ = static_cast<int32_t*>(alloc_gpu(kTmax * sizeof(int32_t)));
  }
  const size_t qsa_sp_slots = size_t(std::max(kTmax * 2, 32 * 16));
  d_qsa_pm_ = static_cast<float*>(alloc_gpu(qsa_sp_slots * 16 * 4));
  d_qsa_pl_ = static_cast<float*>(alloc_gpu(qsa_sp_slots * 16 * 4));
  d_qsa_po_ = static_cast<float*>(alloc_gpu(qsa_sp_slots * 16 * 256 * 4));
  d_sel_idx_ = static_cast<int32_t*>(alloc_gpu(size_t(kTmax) * kQsaSelectedKeys * sizeof(int32_t)));
#if defined(YSKN_HIP_RDNA4)
  const int idx_score_t = (max_ctx_ > 131072) ? 64 : 512;
#else
  const int idx_score_t = (max_ctx_ > 131072) ? 64 : kTmax;
#endif
  idx_score_rows_ = idx_score_t;
  d_idx_scores_ = static_cast<float*>(alloc_gpu(size_t(idx_score_t) * max_groups * sizeof(float)));
  d_rlog_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 256 * 4));
  d_eid_ = static_cast<uint32_t*>(alloc_gpu(size_t(kTmax) * 8 * sizeof(uint32_t)));
  d_ew_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 8 * 4));
  d_sh_g_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 4));
  d_moe_act_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 9 * 512 * 2));
  d_sh_gu_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 1024 * 4));
  d_sh_act_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 512 * 4));
  d_sh_act_h_ = static_cast<__half*>(alloc_gpu(size_t(kTmax) * 512 * 2));
  d_sh_out_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 2048 * 4));
  d_logits_ = static_cast<float*>(alloc_gpu(size_t(V_) * sizeof(float)));
  d_arg_val_ = static_cast<float*>(alloc_gpu(kArgScratchSize * sizeof(float)));
  d_arg_idx_ = static_cast<int32_t*>(alloc_gpu(kArgScratchSize * sizeof(int32_t)));
  d_bar_ = static_cast<int32_t*>(alloc_gpu(1024 * sizeof(int32_t)));
  if (has_lnord_) {
    d_lnord_qx_ = static_cast<int8_t*>(alloc_gpu(size_t(kTmax) * 4096));
    d_lnord_al_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 8 * sizeof(float)));
  }
  d_q8_qx_tmp_ = static_cast<int32_t*>(alloc_gpu(size_t(kTmax) * 1024 * sizeof(int32_t)));
  d_q8_xsc_tmp_ = static_cast<float*>(alloc_gpu(size_t(kTmax) * 128 * sizeof(float)));

  vram_trace_phase("workspaces", vram_bytes());
  ck(dt_ws_.allocate(16), "dt_ws_.allocate");
#if defined(YSKN_HIP_RDNA4)
  ck(cudaEventCreateWithFlags(&ev_pf_chunk_[0], cudaEventDisableTiming), "ev_pf_chunk_0");
  ck(cudaEventCreateWithFlags(&ev_pf_chunk_[1], cudaEventDisableTiming), "ev_pf_chunk_1");
  if (lm_head_.dtype == DT_Q8_32 && lm_head_.cols == 2048) {
    ck(head_screen_.build_from_q8(as_q8_view(lm_head_), 16, nullptr), "head_screen_.build_from_q8");
  }
#endif
  if (use_gdn_chunk64_) {
#if defined(YSKN_HIP_RDNA4)
    gdn_wy_ = q4_gdn_chunk_create(16, st_);
#else
    gdn_wy_ = q4_gdn_chunk_create(8, st_);
#endif
  }
  if (moe_is_lnord_) {
    ck(moe_lnord_ws_.allocate(kTmax, H_, 512), "moe_lnord_ws_.allocate");
    vram_alloc_ += 44ull * 1024 * 1024;
  } else {
    ck(moe_turbo_ws_.allocate(kTmax, H_, 512, 2), "moe_turbo_ws_.allocate");
    vram_alloc_ += 44ull * 1024 * 1024;
  }

  vram_trace_phase("dflash2", vram_bytes());
  if (!dflash2_path.empty()) {
    load_dflash2(dflash2_path);
  }
  vram_trace_phase("graphs/reset", vram_bytes());

  // Drain all legacy-stream (stream-0) weight/table uploads and workspace memsets
  // before non-blocking streams (`st_`, `st_ple_`) execute `reset()` or inference.
  ck(cudaStreamSynchronize(nullptr), "init legacy stream sync");

  reset();
  if (!use_gdn_chunk64_ && max_ctx_ >= 64) {
    gdn_wy_ = q4_gdn_chunk_try_create_fallback(st_);
  }
  vram_trace_phase("ready", vram_bytes());
  const char* head_s = lm_head_.dtype == DT_LNORD_K8 ? "LNORD-K8"
                       : (lm_head_.dtype == DT_NVFP4 ? "NVFP4"
                       : (lm_head_.dtype == DT_Q8_32 ? "Q8" : "BF16"));
  const char* hc_s = hc_is_nvfp4_ ? "NVFP4" : (hc_is_mxfp8_ ? "MXFP8" : (hc_is_q8_ ? "Q8" : "BF16"));
  const char* moe_s = moe_is_lnord_ ? "LNORD" : "NVFP4";
  const char* ple_s = ple_is_mmap_
                          ? (ple_meta_.is_ple4 ? "PLE4-mmap" : "PLE8-mmap")
                          : (ple_meta_.is_ple4 ? "PLE4" : "PLE8");
  std::string loop_s = "OFF";
  if (loop_.on) {
    char lbuf[160];
    const int eff_L = L_ + (loop_.cfg.num_passes - 1) * (loop_.cfg.core_end - loop_.cfg.core_start);
    std::snprintf(lbuf, sizeof(lbuf), "T%d(%dL,omega=%.2f,ref=%s,think=%d,fmt=%s%s)",
                  loop_.cfg.num_passes, eff_L, loop_.cfg.cd_omega,
                  loop_.cfg.cd_ref_first ? "first" : "prev",
                  loop_.cfg.cd_think_only ? 1 : 0,
                  q4_loop_format_name(loop_.cfg.format),
                  loop_.cfg.zero_mode ? ",ZERO" : "");
    loop_s = lbuf;
  }
  std::printf("[EngineQwen4 v12-UltraFused-Tap4-LNORD-M8] Ready! %s | MaxSMEM=%zu KiB | Graph=%s | GDNChunk64=%s | VRAM=%.2f GiB | Host PLE=%.2f GiB (%s) | KV=%s | MoE=%s | HC=%s | Head=%s | DFlash2=%s | HybridLookup=%s(n>=%d,min=%d,hist>=%d) | Loop=%s | Vision=OnDemand | SMs=%d\n",
              backend_tag_.c_str(),
              max_smem_per_block_ / 1024u,
              graph_allowed_ ? "ON" : "OFF(safe)",
              use_gdn_chunk64_ ? "ON" : (gdn_wy_ ? "ON(portable)" : "OFF(safe)"),
              double(vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
              double(host_ple_bytes_) / (1024.0 * 1024.0 * 1024.0),
              ple_s,
              use_rotg4_ ? "RotG4-256" : "BF16",
              moe_s, hc_s, head_s, dflash_ ? "ON" : "OFF",
              hybrid_.enabled() ? "ON" : "OFF", hybrid_.min_ngram(), hybrid_.min_cand(), hybrid_.min_hist(),
              loop_s.c_str(), num_sms_);
  std::fflush(stdout);
#if defined(YSKN_HIP_RDNA4)
  g_q4_live_engines_rdna4.fetch_add(1, std::memory_order_relaxed);
  rdna4_counted_ = true;
#endif
  ctor_guard.committed = true;
}

EngineQwen4::~EngineQwen4() {
  if (xcache_.stats != nullptr) {
    unsigned long long st[3] = {0, 0, 0};
    if (cudaMemcpy(st, xcache_.stats, sizeof(st), cudaMemcpyDeviceToHost) == cudaSuccess) {
      std::printf("[EngineQwen4] expert cache stats: hits=%llu misses=%llu (%.2f%% hit)", st[0], st[1],
                  (st[0] + st[1]) ? 100.0 * double(st[0]) / double(st[0] + st[1]) : 0.0);
      if (xcache_.check) std::printf(" invariant_violations=%llu", st[2]);
      std::printf("\n");
      std::fflush(stdout);
    } else {
      (void)cudaGetLastError();
    }
    xcache_ = Q4XCache{};
  }
  if (hybrid_.debug_log() && hybrid_.stats().total_rounds > 0) {
    hybrid_.print_stats(stderr);
  }
  release_resources();
}

void EngineQwen4::release_resources() noexcept {
  // Unconditionally drain in-flight kernels/DMAs on both CUDA and HIP BEFORE destroying graphs
  // or freeing any device/pinned buffers (prevents ~EngineQwen4() stream race!).
  if (st_) {
    (void)cudaStreamSynchronize(st_);
  }
  if (st_ple_) {
    (void)cudaStreamSynchronize(st_ple_);
  }
  ple_stage_busy_ = false;

  destroy_graph();
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
  kv_pages_.reset();
#endif
  free_ckpt_slots();
  steer_.clear();
  loop_.free_all();
  vision_.reset();
  dflash_.reset();
#if defined(YSKN_HIP_RDNA4)
  head_screen_.free_all();
#endif
  dt_ws_.free_all();
  moe_turbo_ws_.free_all();
  moe_lnord_ws_.free_all();
  if (gdn_wy_) {
    q4_gdn_chunk_destroy(gdn_wy_);
    gdn_wy_ = nullptr;
  }
  if (h_spec_logits_) {
    (void)cudaFreeHost(h_spec_logits_);
    h_spec_logits_ = nullptr;
  }
  if (h_ver_pin_) {
    (void)cudaFreeHost(h_ver_pin_);
    h_ver_pin_ = nullptr;
  }
  if (h_ple_stage_f32_) {
    (void)cudaFreeHost(h_ple_stage_f32_);
    h_ple_stage_f32_ = nullptr;
  }
  if (h_ple_stage_h_) {
    (void)cudaFreeHost(h_ple_stage_h_);
    h_ple_stage_h_ = nullptr;
  }
#if !defined(YSKN_HIP_RDNA4)
  if (h_ple_stage_next_f32_) {
    (void)cudaFreeHost(h_ple_stage_next_f32_);
    h_ple_stage_next_f32_ = nullptr;
  }
  if (h_ple_stage_next_h_) {
    (void)cudaFreeHost(h_ple_stage_next_h_);
    h_ple_stage_next_h_ = nullptr;
  }
#endif
  if (h_ple_pinned_) {
    (void)cudaFreeHost(h_ple_pinned_);
    h_ple_pinned_ = nullptr;
  }
  ple_mmap_.close();
#if defined(YSKN_HIP_RDNA4)
  bool free_fp8_scratch = false;
  if (rdna4_counted_) {
    free_fp8_scratch = (g_q4_live_engines_rdna4.fetch_sub(1, std::memory_order_acq_rel) <= 1);
    rdna4_counted_ = false;
  } else {
    free_fp8_scratch = (g_q4_live_engines_rdna4.load(std::memory_order_acquire) <= 0);
  }
  q4_fp8_cache_release_ptrs(gpu_allocs_.data(), gpu_allocs_.size(), free_fp8_scratch);
  if (d_qsa_predec_k_) {
    (void)cudaFree(d_qsa_predec_k_);
    d_qsa_predec_k_ = nullptr;
  }
  if (d_qsa_predec_v_) {
    (void)cudaFree(d_qsa_predec_v_);
    d_qsa_predec_v_ = nullptr;
  }
  if (d_qsa_predec_mask_) {
    (void)cudaFree(d_qsa_predec_mask_);
    d_qsa_predec_mask_ = nullptr;
  }
#endif
  for (void* p : gpu_allocs_) {
    if (p) (void)cudaFree(p);
  }
  gpu_allocs_.clear();
#if defined(YSKN_HIP_RDNA4)
  if (ev_pf_chunk_[0]) {
    (void)cudaEventDestroy(ev_pf_chunk_[0]);
    ev_pf_chunk_[0] = nullptr;
  }
  if (ev_pf_chunk_[1]) {
    (void)cudaEventDestroy(ev_pf_chunk_[1]);
    ev_pf_chunk_[1] = nullptr;
  }
#endif
  host_expert_allocs_.release();
  if (ev_ple_stage_done_) {
    (void)cudaEventDestroy(ev_ple_stage_done_);
    ev_ple_stage_done_ = nullptr;
  }
  if (ev_ple_start_) {
    (void)cudaEventDestroy(ev_ple_start_);
    ev_ple_start_ = nullptr;
  }
  if (ev_ple_done_) {
    (void)cudaEventDestroy(ev_ple_done_);
    ev_ple_done_ = nullptr;
  }
  if (st_ple_) {
    (void)cudaStreamDestroy(st_ple_);
    st_ple_ = nullptr;
  }
  if (st_) {
    (void)cudaStreamDestroy(st_);
    st_ = nullptr;
  }
}

void EngineQwen4::sync_streams_quiescent() {
  if (st_ple_) ck(cudaStreamSynchronize(st_ple_), "sync st_ple");
  if (st_) ck(cudaStreamSynchronize(st_), "sync st");
  ple_stage_busy_ = false;
}

bool EngineQwen4::dynamic_kv() const {
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
  return bool(kv_pages_);
#else
  return false;
#endif
}

size_t EngineQwen4::kv_mapped_bytes() const {
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
  if (kv_pages_) return kv_pages_->bytes();
#endif
  return 0;
}

void EngineQwen4::reserve_kv(int end) {
  if (end < 0 || end > kv_limit_) throw std::runtime_error("KV reservation exceeds max_ctx");
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
  if (kv_pages_ && end > kv_pages_->covered()) {
    sync_streams_quiescent();
    try {
      kv_pages_->ensure(end);
    } catch (const Q4KvOom& ex) {
      throw Q4KvRefused(ex.what());  // ensure has rolled back all new pages
    }
  }
#endif
}

void EngineQwen4::set_kv_limit(int limit) {
  if (!dynamic_kv() || limit < 1 || limit > max_ctx_ || limit < pos_)
    throw std::invalid_argument("Invalid KV limit for this engine or live prefix");
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
  sync_streams_quiescent();
  kv_pages_->trim(pos_, limit);
  kv_limit_ = limit;
#endif
}

void EngineQwen4::trim_kv() {
  if (dynamic_kv()) set_kv_limit(kv_limit_);
}

void EngineQwen4::set_dflash_tap_mode(int mode) {
  if (mode == dflash_tap_mode_) return;
  sync_streams_quiescent();
  destroy_graph();
  dflash_tap_mode_ = mode;
  invalidate_checkpoints();
}

void EngineQwen4::set_loop_omega(float omega) {
  if (!std::isfinite(omega)) {
    throw std::runtime_error("EngineQwen4::set_loop_omega: non-finite omega");
  }
  if (!loop_.on) {
    if (omega == 0.0f) return;
    throw std::runtime_error("EngineQwen4::set_loop_omega: loop adapter is not active");
  }
  if (omega == loop_.cfg.cd_omega) return;
  sync_streams_quiescent();
  destroy_graph();
  if (omega != 0.0f) {
    q4_loop_ensure_cd_buffers(loop_);
  }
  loop_.cfg.cd_omega = omega;
  invalidate_checkpoints();
}

void EngineQwen4::destroy_graph() {
  if (decode_graph_) {
    cudaGraphExecDestroy(decode_graph_);
    decode_graph_ = nullptr;
  }
  graph_gcap_ = 0;
  if (verify_graph_) {
    cudaGraphExecDestroy(verify_graph_);
    verify_graph_ = nullptr;
  }
  vgraph_gcap_ = 0;
  if (verify_only_graph_) {
    cudaGraphExecDestroy(verify_only_graph_);
    verify_only_graph_ = nullptr;
  }
  vonly_gcap_ = 0;
#if defined(YSKN_HIP_RDNA4)
  if (verify_only_graph_m16_) {
    cudaGraphExecDestroy(verify_only_graph_m16_);
    verify_only_graph_m16_ = nullptr;
  }
  vonly16_gcap_ = 0;
  if (commit_graph_m16_) {
    cudaGraphExecDestroy(commit_graph_m16_);
    commit_graph_m16_ = nullptr;
  }
#endif
  if (commit_graph_) {
    cudaGraphExecDestroy(commit_graph_);
    commit_graph_ = nullptr;
  }
}

Q4QsaRingSnapshot EngineQwen4::qsa_ring_snapshot(size_t qsa_idx) const {
  const size_t row_offset = qsa_idx * kVerMaxT;
  const size_t kv_offset = row_offset * 2 * 256;
  return {d_ver_rtag_snap_ + row_offset, d_ver_rk8_snap_ + kv_offset, d_ver_rv8_snap_ + kv_offset};
}

void EngineQwen4::ensure_verify_buffers() {
  if (verify_bufs_ready_) return;
  if (lm_head_.dtype != DT_NVFP4 && lm_head_.dtype != DT_Q8_32 && lm_head_.dtype != DT_LNORD_K8) {
    d_logits_8_ = static_cast<float*>(alloc_gpu(size_t(kVerMaxT) * V_ * sizeof(float)));
  }
  // Place verify argmax output immediately after d_ids_[0..kVerMaxT-1] -> single D2H readback
  d_ver_toks_out_ = d_ids_ + kVerMaxT;
  d_n_commit_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
  ck(cudaMallocHost(&h_ver_pin_, size_t(2 * kVerMaxT) * sizeof(int32_t)), "cudaMallocHost h_ver_pin");
  d_ver_gdn_qkvz8_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * size_t(kVerMaxT) * 8192 * sizeof(float)));
  d_ver_gdn_q8_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * size_t(kVerMaxT) * 2048 * sizeof(float)));
  d_ver_gdn_k8_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * size_t(kVerMaxT) * 2048 * sizeof(float)));
  d_ver_gdn_v8_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * size_t(kVerMaxT) * 4096 * sizeof(float)));
  d_ver_gdn_b8_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * size_t(kVerMaxT) * 32 * sizeof(float)));
  d_ver_gdn_g8_ = static_cast<float*>(alloc_gpu(size_t(n_gdn_total_) * size_t(kVerMaxT) * 32 * sizeof(float)));
  d_ver_rtag_snap_ = static_cast<int32_t*>(alloc_gpu(size_t(n_qsa_total_) * size_t(kVerMaxT) * sizeof(int32_t)));
  d_ver_rk8_snap_ = static_cast<uint16_t*>(alloc_gpu(size_t(n_qsa_total_) * size_t(kVerMaxT) * 2 * 256 * sizeof(uint16_t)));
  d_ver_rv8_snap_ = static_cast<uint16_t*>(alloc_gpu(size_t(n_qsa_total_) * size_t(kVerMaxT) * 2 * 256 * sizeof(uint16_t)));
  d_ver_idx_k_snap_ = static_cast<float*>(alloc_gpu(size_t(n_qsa_total_) * size_t(kVerMaxT) * 128 * sizeof(float)));
  d_ver_idx_m_snap_ = static_cast<int32_t*>(alloc_gpu(size_t(n_qsa_total_) * size_t(kVerMaxT) * 2 * sizeof(int32_t)));

  std::vector<Q4QsaVerifyMeta> h_metas(n_qsa_total_);
  auto fill_qsa_meta = [&](size_t q, const Q4RotG4Layer& rotg4,
                           float* idx_tail_k, int32_t* idx_tail_pos0, int32_t* idx_tail_len) {
    Q4QsaVerifyMeta& m = h_metas[q];
    m.rotg4 = rotg4;
    m.ring_snapshot = qsa_ring_snapshot(q);
    m.idx_tail_k = idx_tail_k;
    m.idx_tail_pos0 = idx_tail_pos0;
    m.idx_tail_len = idx_tail_len;
    m.snap_idx_k8 = d_ver_idx_k_snap_ + q * size_t(kVerMaxT) * 128;
    m.snap_idx_m8 = d_ver_idx_m_snap_ + q * size_t(kVerMaxT) * 2;
  };
  for (const auto& lw : layers_) {
    if (!lw.is_qsa) continue;
    fill_qsa_meta(size_t(lw.qsa_idx), lw.rotg4, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : loop_slots_) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      fill_qsa_meta(size_t(sl.qsa_slot_idx), sl.rotg4, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }
  d_qsa_metas_ = static_cast<Q4QsaVerifyMeta*>(alloc_gpu(std::max<size_t>(1, n_qsa_total_) * sizeof(Q4QsaVerifyMeta)));
  if (n_qsa_total_ > 0) {
    // Upload on `st_` and synchronize before `h_metas` leaves scope so non-blocking `st_`
    // never races against a legacy-stream pageable H2D copy.
    ck(cudaMemcpyAsync(d_qsa_metas_, h_metas.data(), size_t(n_qsa_total_) * sizeof(Q4QsaVerifyMeta),
                       cudaMemcpyHostToDevice, st_), "upload qsa_metas");
    ck(cudaStreamSynchronize(st_), "upload qsa_metas sync");
  }
  verify_bufs_ready_ = true;
}

void EngineQwen4::ensure_spec_sampling_host_buf() {
  if (h_spec_logits_) return;
  ck(cudaMallocHost(&h_spec_logits_, size_t(V_) * sizeof(float)), "cudaMallocHost h_spec_logits");
}

void EngineQwen4::compute_slot_logits_to_host(int slot, float* h_out, bool apply_suppress) {
  const float* x_row = d_x_ + size_t(slot) * H_;
  const __half* x_h_row = d_x_h_ + size_t(slot) * H_;
  const float* src_dev = d_logits_;
  if (lm_head_.dtype == DT_NVFP4) {
    ck(q4_lm_head_argmax_nvfp4(dt_ws_, as_nvfp4_view(lm_head_), x_h_row, d_tok_out_, nullptr, d_logits_, false, st_),
       "spec logits nvfp4");
  } else if (lm_head_.dtype == DT_Q8_32) {
    ck(q4_lm_head_argmax_q8(dt_ws_, as_q8_view(lm_head_), x_row, d_tok_out_, nullptr, d_logits_, false, st_),
       "spec logits q8");
  } else if (lm_head_.dtype == DT_LNORD_K8) {
    ck(q4_lm_head_argmax_lnord_k8(dt_ws_, as_lnord_view(lm_head_), x_row, d_tok_out_, nullptr, d_logits_, false, st_),
       "spec logits lnord");
  } else if (d_logits_8_ != nullptr) {
    src_dev = d_logits_8_ + size_t(slot) * V_;
  } else {
    run_linear(lm_head_, x_row, x_h_row, d_logits_, 1, false);
  }
  ck(cudaMemcpyAsync(h_out, src_dev, size_t(V_) * sizeof(float), cudaMemcpyDeviceToHost, st_), "spec logits d2h");
  ck(cudaStreamSynchronize(st_), "spec logits sync");
  if (apply_suppress) apply_suppress_host(h_out);
}

void EngineQwen4::commit_verify_tokens(const int32_t* ids_batch, int n_commit, int pos0) {
  const int32_t nc = static_cast<int32_t>(n_commit);
  Q4DFlash2::set_int_async(d_n_commit_, nc, st_);
  if (n_gdn_total_ > 0) {
    launch_q4_gdn_commit_all(d_ver_gdn_q8_, d_ver_gdn_k8_, d_ver_gdn_v8_,
                             d_ver_gdn_b8_, d_ver_gdn_g8_, d_gdn_S_pool_, d_n_commit_, n_gdn_total_, st_);
    launch_q4_gdn_conv_commit_all(d_ver_gdn_qkvz8_, d_gdn_conv_pool_, d_n_commit_, n_gdn_total_, st_);
  }
  if (n_qsa_total_ > 0) {
    launch_q4_qsa_restore_all(d_qsa_metas_, d_pos0_, d_n_commit_, n_qsa_total_, st_);
  }
  launch_q4_ple_commit_all(
      (ple_layer_idx_ >= 0) ? layers_[ple_layer_idx_].ple_conv_st : nullptr,
      d_ple_gvn_, d_ids_, d_ple_ctx2_, d_n_commit_, st_);
  if (loop_.on) {
    launch_q4_loop_think_commit(loop_.d_row_think_mask, d_n_commit_, loop_.d_think_state, st_);
  }
  if (dflash_) {
    dflash_->record_commit_kv_dyn(d_n_commit_, d_pos0_, st_);
    dflash_->set_kv_pos(pos0 + nc);
  }
  ck(cudaStreamSynchronize(st_), "verify commit sync");
  if (n_commit >= 2) {
    ple_ctx2_h_[0] = ids_batch[n_commit - 2];
    ple_ctx2_h_[1] = ids_batch[n_commit - 1];
  } else if (n_commit == 1) {
    ple_ctx2_h_[0] = ple_ctx2_h_[1];
    ple_ctx2_h_[1] = ids_batch[0];
  }
  hybrid_.append_tokens(ids_batch, n_commit);
  append_committed_tokens(ids_batch, n_commit);
  pos_ = pos0 + n_commit;
  frontier_logits_.publish(pos_, n_commit - 1);
}

void EngineQwen4::ensure_commit_graph() {
  if (!graph_allowed_ || commit_graph_) return;
  Q4GraphCaptureGuard cg(st_);
  // Single-stream zero-fork unified commit graph (eliminates fork/join overhead & SM contention!):
  // runs L2-hot k_gdn_commit_all + gdn_conv + qsa_restore + ple_commit (+ loop_think_commit) -> dflash commit_kv in 1 launch!
  cg.begin(cudaStreamCaptureModeRelaxed, "commit beginCapture");
  if (n_gdn_total_ > 0) {
    launch_q4_gdn_commit_all(d_ver_gdn_q8_, d_ver_gdn_k8_, d_ver_gdn_v8_,
                             d_ver_gdn_b8_, d_ver_gdn_g8_, d_gdn_S_pool_, d_n_commit_, n_gdn_total_, st_);
    launch_q4_gdn_conv_commit_all(d_ver_gdn_qkvz8_, d_gdn_conv_pool_, d_n_commit_, n_gdn_total_, st_);
  }
  if (n_qsa_total_ > 0) {
    launch_q4_qsa_restore_all(d_qsa_metas_, d_pos0_, d_n_commit_, n_qsa_total_, st_);
  }
  launch_q4_ple_commit_all(
      (ple_layer_idx_ >= 0) ? layers_[ple_layer_idx_].ple_conv_st : nullptr,
      d_ple_gvn_, d_ids_, d_ple_ctx2_, d_n_commit_, st_);
  if (loop_.on) {
    launch_q4_loop_think_commit(loop_.d_row_think_mask, d_n_commit_, loop_.d_think_state, st_);
  }
  if (dflash_) {
    dflash_->record_commit_kv_dyn(d_n_commit_, d_pos0_, st_);
  }
  cg.end_and_instantiate(&commit_graph_, "commit endCapture", "commit graphInstantiate");
}

#if defined(YSKN_HIP_RDNA4)
void EngineQwen4::ensure_commit_graph_m16() {
  if (!graph_allowed_ || commit_graph_m16_) return;
  Q4GraphCaptureGuard cg(st_);
  cg.begin(cudaStreamCaptureModeRelaxed, "commit16 beginCapture");
  if (n_gdn_total_ > 0) {
    launch_q4_gdn_commit_all(d_ver_gdn_q8_, d_ver_gdn_k8_, d_ver_gdn_v8_,
                             d_ver_gdn_b8_, d_ver_gdn_g8_, d_gdn_S_pool_, d_n_commit_, n_gdn_total_, st_, 16);
    launch_q4_gdn_conv_commit_all(d_ver_gdn_qkvz8_, d_gdn_conv_pool_, d_n_commit_, n_gdn_total_, st_);
  }
  if (n_qsa_total_ > 0) {
    launch_q4_qsa_restore_all(d_qsa_metas_, d_pos0_, d_n_commit_, n_qsa_total_, st_, 16);
  }
  launch_q4_ple_commit_all(
      (ple_layer_idx_ >= 0) ? layers_[ple_layer_idx_].ple_conv_st : nullptr,
      d_ple_gvn_, d_ids_, d_ple_ctx2_, d_n_commit_, st_);
  if (loop_.on) {
    launch_q4_loop_think_commit(loop_.d_row_think_mask, d_n_commit_, loop_.d_think_state, st_);
  }
  if (dflash_) {
    dflash_->record_commit_kv_dyn16(d_n_commit_, d_pos0_, st_);
  }
  cg.end_and_instantiate(&commit_graph_m16_, "commit16 endCapture", "commit16 graphInstantiate");
}
#endif

void EngineQwen4::load_dflash2(const std::string& yskn_path) {
  sync_streams_quiescent();
  destroy_graph();
  invalidate_checkpoints();
  ensure_verify_buffers();
  dflash_ = std::make_unique<Q4DFlash2>();
  dflash_->init(yskn_path, to_dflash_weight(embed_), st_, kTmax);
#if defined(YSKN_HIP_RDNA4)
  if (head_screen_.ready()) dflash_->set_head_screen(&head_screen_);
#endif
  ck(cudaStreamSynchronize(nullptr), "load_dflash2 legacy stream sync");
  if (st_) ck(cudaStreamSynchronize(st_), "load_dflash2 stream sync");
  std::printf("[EngineQwen4] DFlash2 loaded: %s (%.2f GiB VRAM, mode=%s, block=8, tap_mode=%d)\n",
              yskn_path.c_str(), double(dflash_->vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
              dflash_->config().mode.c_str(), dflash_tap_mode_);
  std::fflush(stdout);
}

void EngineQwen4::load_vision(const std::string& yskn_path) {
  validate_dynamic_smem(kQ4VisionAttnSmem, "EngineQwen4::load_vision(k_attn_hd72)");
  auto vis = std::make_unique<Qwen4VisionEngine>();
  std::string err;
  if (!vis->load(yskn_path, /*initial_max_patches=*/4096, st_, &err)) {
    throw std::runtime_error("EngineQwen4::load_vision failed: " + err);
  }
  vision_ = std::move(vis);
  std::printf("[EngineQwen4] Vision Tower loaded on-demand: %s (mode=%s, %.2f GiB VRAM)\n",
              yskn_path.c_str(), vision_->mode().c_str(),
              double(vision_vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
  std::fflush(stdout);
}

void EngineQwen4::add_steer(const std::string& steer_spec) {
  sync_streams_quiescent();
  destroy_graph();
  steer_.add_spec(steer_spec, H_, L_, st_);
  invalidate_checkpoints();
  std::printf("[EngineQwen4] Steer #%d loaded (%zu KiB VRAM active)\n",
              steer_.count(), steer_.vram_bytes() / 1024u);
  std::fflush(stdout);
}

void EngineQwen4::clear_steer() {
  if (steer_.count() > 0 || steer_.has_any()) {
    sync_streams_quiescent();
    destroy_graph();
  }
  steer_.clear();
  invalidate_checkpoints();
}

void EngineQwen4::set_suppress(const int32_t* ids, int n) {
  if (n < 0 || (n > 0 && !ids)) {
    throw std::invalid_argument("Invalid yskn_q4_set_suppress arguments");
  }
  if (n == 0) {
    suppress_ids_.clear();
    suppress_mask_.clear();
    suppress_active_ = false;
    return;
  }
  std::vector<uint8_t> new_mask(static_cast<size_t>(V_), 0);
  std::vector<int32_t> uniq;
  uniq.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const int32_t id = ids[i];
    if (id < 0 || id >= V_) {
      throw std::invalid_argument("Suppress token ID out of range [0, " + std::to_string(V_) + "): " + std::to_string(id));
    }
    if (!new_mask[static_cast<size_t>(id)]) {
      new_mask[static_cast<size_t>(id)] = 1;
      uniq.push_back(id);
    }
  }
  if (V_ - static_cast<int>(uniq.size()) < 20) {
    throw std::invalid_argument("Suppression mask must leave at least 20 unmasked tokens");
  }
  std::sort(uniq.begin(), uniq.end());
  suppress_mask_ = std::move(new_mask);
  suppress_ids_ = std::move(uniq);
  suppress_active_ = !suppress_ids_.empty();
}

void EngineQwen4::apply_suppress_host(float* logits) const noexcept {
  if (!suppress_active_ || !logits) return;
  for (const int32_t id : suppress_ids_) {
    if (id >= 0 && id < V_) logits[id] = -INFINITY;
  }
}

int32_t EngineQwen4::argmax_unmasked_host(const float* logits) const noexcept {
  int32_t best_id = -1;
  float best_val = 0.0f;
  const bool check_mask = suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_;
  for (int i = 0; i < V_; ++i) {
    if (check_mask && suppress_mask_[static_cast<size_t>(i)]) continue;
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (best_id < 0 || v > best_val) {
      best_id = i;
      best_val = v;
    }
  }
  if (best_id >= 0) return best_id;
  for (int i = 0; i < V_; ++i) {
    if (!check_mask || !suppress_mask_[static_cast<size_t>(i)]) return i;
  }
  return 0;
}

int32_t EngineQwen4::resolve_unmasked_greedy_last_tok(int32_t gpu_tok) {
  if (!suppress_active_) return gpu_tok;
  if (gpu_tok >= 0 && gpu_tok < V_ &&
      static_cast<int>(suppress_mask_.size()) >= V_ &&
      !suppress_mask_[static_cast<size_t>(gpu_tok)]) {
    return gpu_tok;
  }
  materialize_logits();
  ensure_spec_sampling_host_buf();
  ck(cudaMemcpyAsync(h_spec_logits_, d_logits_, size_t(V_) * sizeof(float), cudaMemcpyDeviceToHost, st_), "suppress last d2h");
  ck(cudaStreamSynchronize(st_), "suppress last sync");
  apply_suppress_host(h_spec_logits_);
  return argmax_unmasked_host(h_spec_logits_);
}

void EngineQwen4::unload_vision() {
  if (vision_) {
    vision_->unload();
    vision_.reset();
  }
}

int EngineQwen4::encode_image_patches(const float* patches_f32, int grid_t, int grid_h, int grid_w,
                                      uint16_t* out_embeds_bf16, int max_out_toks) {
  if (!has_vision()) throw std::runtime_error("Vision tower not loaded; call load_vision() first");
  if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 ||
      (grid_h % kVisMerge) != 0 || (grid_w % kVisMerge) != 0) {
    throw std::runtime_error("Invalid vision grid_t/grid_h/grid_w (grid_h/grid_w must be positive multiples of 2)");
  }
  const int64_t hw64 = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
  if (hw64 <= 0 || hw64 > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(grid_t)) {
    throw std::runtime_error("encode_image_patches: grid_t * grid_h * grid_w overflow");
  }
  const int64_t merge2 = static_cast<int64_t>(kVisMerge) * static_cast<int64_t>(kVisMerge);
  const int64_t n_toks64 = (static_cast<int64_t>(grid_t) * hw64) / merge2;
  if (n_toks64 <= 0 || max_out_toks <= 0 || n_toks64 > static_cast<int64_t>(max_out_toks)) {
    throw std::runtime_error("encode_image_patches: output tokens exceed max_out_toks");
  }
  const int n_toks = static_cast<int>(n_toks64);
  if (static_cast<size_t>(n_toks) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(kVisOutDim) * sizeof(uint16_t))) {
    throw std::runtime_error("encode_image_patches: output byte count overflow");
  }
  const size_t nbytes = size_t(n_toks) * kVisOutDim * sizeof(uint16_t);
  uint16_t* d_out = nullptr;
  ck(cudaMalloc(&d_out, nbytes), "vision temp d_out");
  std::string err;
  const bool ok = vision_->encode_image(patches_f32, grid_t, grid_h, grid_w, d_out, false, st_, &err);
  if (!ok) {
    cudaFree(d_out);
    throw std::runtime_error("encode_image_patches failed: " + err);
  }
  cudaError_t ce = cudaMemcpyAsync(out_embeds_bf16, d_out, nbytes, cudaMemcpyDeviceToHost, st_);
  cudaError_t se = (ce == cudaSuccess) ? cudaStreamSynchronize(st_) : ce;
  cudaFree(d_out);
  ck(se, "encode_image_patches d2h/sync");
  return n_toks;
}

int EngineQwen4::encode_rgb_u8(const uint8_t* rgb_u8, int n_frames, int height_px, int width_px,
                               uint16_t* out_embeds_bf16, int max_out_toks) {
  if (!has_vision()) throw std::runtime_error("Vision tower not loaded; call load_vision() first");
  if (n_frames <= 0 || height_px <= 0 || width_px <= 0 || (height_px % 32) != 0 || (width_px % 32) != 0) {
    throw std::runtime_error("encode_rgb_u8: height_px and width_px must be positive multiples of 32");
  }
  const int grid_t = (n_frames + 1) / 2;
  const int grid_h = height_px / kVisPatch;
  const int grid_w = width_px / kVisPatch;
  const int64_t hw64 = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
  if (grid_t <= 0 || hw64 <= 0 || hw64 > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(grid_t)) {
    throw std::runtime_error("encode_rgb_u8: grid_t * grid_h * grid_w overflow");
  }
  const int64_t merge2 = static_cast<int64_t>(kVisMerge) * static_cast<int64_t>(kVisMerge);
  const int64_t n_toks64 = (static_cast<int64_t>(grid_t) * hw64) / merge2;
  if (n_toks64 <= 0 || max_out_toks <= 0 || n_toks64 > static_cast<int64_t>(max_out_toks)) {
    throw std::runtime_error("encode_rgb_u8: output tokens exceed max_out_toks");
  }
  const int n_toks = static_cast<int>(n_toks64);
  if (static_cast<size_t>(n_toks) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(kVisOutDim) * sizeof(uint16_t))) {
    throw std::runtime_error("encode_rgb_u8: output byte count overflow");
  }
  const size_t nbytes = size_t(n_toks) * kVisOutDim * sizeof(uint16_t);
  uint16_t* d_out = nullptr;
  ck(cudaMalloc(&d_out, nbytes), "vision rgb temp d_out");
  std::string err;
  const bool ok = vision_->encode_rgb_u8(rgb_u8, n_frames, height_px, width_px, d_out, false, st_, &err);
  if (!ok) {
    cudaFree(d_out);
    throw std::runtime_error("encode_rgb_u8 failed: " + err);
  }
  cudaError_t ce = cudaMemcpyAsync(out_embeds_bf16, d_out, nbytes, cudaMemcpyDeviceToHost, st_);
  cudaError_t se = (ce == cudaSuccess) ? cudaStreamSynchronize(st_) : ce;
  cudaFree(d_out);
  ck(se, "encode_rgb_u8 d2h/sync");
  return n_toks;
}

void EngineQwen4::reset() {
  reset_state();
  trim_kv();
}

void EngineQwen4::reset_state() {
  // Keep decode_graph_, verify_graph_, commit_graph_ cached across resets (all buffer addresses are fixed,
  // and sparse/gcap/rope_delta guards automatically recapture if needed!).
  pos_ = 0;
  rope_delta_ = 0;
  staged_verify_active_ = false;
  staged_verify_M_ = 0;
  staged_verify_pos0_ = 0;
  frontier_logits_.invalidate();
  rng_.reseed(samp_cfg_.seed);
  cancel_token_.clear();
  ck(cudaMemsetAsync(d_bar_, 0, 1024 * sizeof(int32_t), st_), "reset d_bar");
  ple_ctx2_h_[0] = ple_meta_.eos_id;
  ple_ctx2_h_[1] = ple_meta_.eos_id;
  ck(cudaMemcpyAsync(d_ple_ctx2_, ple_ctx2_h_, sizeof(ple_ctx2_h_), cudaMemcpyHostToDevice, st_), "reset ple_ctx2");
  if (n_gdn_total_ > 0) {
    ck(cudaMemsetAsync(d_gdn_conv_pool_, 0, size_t(n_gdn_total_) * 8192ull * 3 * sizeof(float), st_), "reset gdn_conv");
    ck(cudaMemsetAsync(d_gdn_S_pool_, 0, size_t(n_gdn_total_) * 32ull * 128 * 128 * sizeof(float), st_), "reset gdn_S");
  }
  for (auto& lw : layers_) {
    if (lw.has_ple) ck(cudaMemsetAsync(lw.ple_conv_st, 0, 8192ull * 9 * 4, st_), "reset ple_conv");
    if (lw.is_qsa) {
      if (lw.rotg4.enabled) ck(cudaMemsetAsync(lw.rotg4.rtag, 0, Q4RotG4Layer::kRing * 4, st_), "reset rtag");
      ck(cudaMemsetAsync(lw.idx_tail_k, 0, 128 * 4, st_), "reset idx_tail_k");
      ck(cudaMemsetAsync(lw.idx_tail_pos0, 0, 4, st_), "reset idx_tail_pos0");
      ck(cudaMemsetAsync(lw.idx_tail_len, 0, 4, st_), "reset idx_tail_len");
    }
  }
  for (auto& pass_slots : loop_slots_) {
    for (auto& sl : pass_slots) {
      if (sl.is_qsa) {
        if (sl.rotg4.enabled) ck(cudaMemsetAsync(sl.rotg4.rtag, 0, Q4RotG4Layer::kRing * 4, st_), "reset loop rtag");
        ck(cudaMemsetAsync(sl.idx_tail_k, 0, 128 * 4, st_), "reset loop idx_tail_k");
        ck(cudaMemsetAsync(sl.idx_tail_pos0, 0, 4, st_), "reset loop idx_tail_pos0");
        ck(cudaMemsetAsync(sl.idx_tail_len, 0, 4, st_), "reset loop idx_tail_len");
      }
    }
  }
  if (loop_.on) {
    q4_loop_reset_state(loop_, st_);
  }
  if (dflash_) dflash_->reset();
  hybrid_.reset();
  invalidate_checkpoints();
  reset_token_history(0);
  ck(cudaStreamSynchronize(st_), "reset sync");
  if (st_ple_) ck(cudaStreamSynchronize(st_ple_), "reset ple sync");
  ple_stage_busy_ = false;
}

void EngineQwen4::truncate_history(int new_pos) {
  hybrid_.truncate(new_pos);
}

void EngineQwen4::stage_ple_mmap_async(const int32_t* ids, int T) {
  if (!ple_is_mmap_ || T <= 0) return;
  if (T > kTmax) throw std::runtime_error("EngineQwen4::stage_ple_mmap_async T exceeds kTmax");
  if (ple_stage_busy_) {
    ck(cudaEventSynchronize(ev_ple_stage_done_), "ple stage sync");
    ple_stage_busy_ = false;
  }
  build_ple_host(ids, T, ple_ctx2_h_[0], ple_ctx2_h_[1], h_ple_stage_f32_, h_ple_stage_h_);
  upload_ple_host_async(T, h_ple_stage_f32_, h_ple_stage_h_);
}

void EngineQwen4::build_ple_host(const int32_t* ids, int T, int32_t ctx_prev2, int32_t ctx_prev1,
                                 float* dst_f32, uint16_t* dst_h) const {
  const uint8_t* table = ple_mmap_.base + 512;
  const int32_t eos = ple_meta_.eos_id;
  const uint64_t m0 = uint64_t(ple_meta_.mult[0]);
  const uint64_t m1 = uint64_t(ple_meta_.mult[1]);
  const uint64_t m2 = uint64_t(ple_meta_.mult[2]);
  const bool is_ple4 = ple_meta_.is_ple4;

  for (int t = 0; t < T; ++t) {
    const int32_t c0 = ids[t];
    int32_t c1 = (t >= 1) ? ids[t - 1] : ctx_prev1;
    int32_t c2 = (t >= 2) ? ids[t - 2] : ((t == 1) ? ctx_prev1 : ctx_prev2);
    if (c1 == eos) {
      c1 = eos;
      c2 = eos;
    } else if (c2 == eos) {
      c2 = eos;
    }
    const uint64_t base_mix = (uint64_t(uint32_t(c0)) * m0) ^ (uint64_t(uint32_t(c1)) * m1);
    const uint64_t mix_tri = base_mix ^ (uint64_t(uint32_t(c2)) * m2);

    float* out_f = dst_f32 + size_t(t) * 2048u;
    uint16_t* out_h = dst_h + size_t(t) * 2048u;

    for (int h = 0; h < 16; ++h) {
      const uint64_t mixed = (h < 8) ? base_mix : mix_tri;
      const uint64_t vsz = (ple_meta_.vsizes[h] > 0) ? uint64_t(ple_meta_.vsizes[h]) : 0ull;
      const uint64_t row = (vsz > 0ull) ? ((mixed % vsz) + uint64_t(ple_meta_.offsets[h])) : ple_total_rows_;
      float* dst_f = out_f + size_t(h) * 128u;
      uint16_t* dst_h = out_h + size_t(h) * 128u;
      if (row >= ple_total_rows_) {
        std::memset(dst_f, 0, 128u * sizeof(float));
        std::memset(dst_h, 0, 128u * sizeof(uint16_t));
        continue;
      }
      if (!is_ple4) {
        const uint8_t* src = table + size_t(row) * 128u;
        for (int d = 0; d < 128; ++d) {
          const float val = ple_e4m3_lut_[src[d]];
          dst_f[d] = val;
          dst_h[d] = f32_to_f16_host(val);
        }
      } else {
        const uint8_t* rec = table + size_t(row) * 66u;
        const uint16_t s16 = uint16_t(rec[0]) | (uint16_t(rec[1]) << 8);
        const float sc = f16_to_f32_host(s16);
        for (int j = 0; j < 64; ++j) {
          const uint8_t qb = rec[2 + j];
          const float v0 = float(int(qb & 0x0Fu) - 8) * sc;
          const float v1 = float(int(qb >> 4) - 8) * sc;
          dst_f[2 * j] = v0;
          dst_f[2 * j + 1] = v1;
          dst_h[2 * j] = f32_to_f16_host(v0);
          dst_h[2 * j + 1] = f32_to_f16_host(v1);
        }
      }
    }
  }
}

void EngineQwen4::upload_ple_host_async(int T, const float* src_f32, const uint16_t* src_h) {
  ck(cudaMemcpyAsync(d_ple_emb_, src_f32, size_t(T) * 2048u * sizeof(float),
                     cudaMemcpyHostToDevice, st_), "ple mmap H2D f32");
  ck(cudaMemcpyAsync(d_ple_emb_h_, src_h, size_t(T) * 2048u * sizeof(uint16_t),
                     cudaMemcpyHostToDevice, st_), "ple mmap H2D f16");
  ck(cudaEventRecord(ev_ple_stage_done_, st_), "rec ple_stage_done");
  ple_stage_busy_ = true;
}

void EngineQwen4::run_linear(const Q4Weight& w, const float* x, const __half* x_h, float* y, int T, bool use_pdl,
                             bool lnord_pre_rotated, bool q8_prepped, bool verify_mode) {
  const int ver_cap = verify_mode ? kVerMaxT : 8;
  if (is_lnord_dtype(w.dtype)) {
    if (T <= 8 && (w.lnord_k == 6 || w.lnord_k == 8)) {
      const bool pdl_lno = use_pdl || ((q4_get_pdl_mask() & 8) != 0);
      ck(q4_dense_gemv_lnord(dt_ws_, as_lnord_view(w), x, y, T, lnord_pre_rotated, pdl_lno, st_), "gemv_lnord");
      if (w.sg_out) launch_q4_lnord_rot_out_inplace(y, w.sg_out, w.rows, T, st_);
    } else if (lnord_pre_rotated) {
      launch_q4_lnord_dense_linear_prepped(
          static_cast<const uint4*>(w.data), w.lut8, static_cast<const float*>(w.scale),
          w.sg_out, w.lnord_k, d_lnord_qx_, d_lnord_al_, y, w.rows, w.cols, T, false, st_);
    } else {
      launch_q4_lnord_dense_linear(
          static_cast<const uint4*>(w.data), w.lut8, static_cast<const float*>(w.scale),
          w.sg_in, w.sg_out, w.lnord_k, x, y, w.rows, w.cols, T, d_lnord_qx_, d_lnord_al_, false, st_);
    }
    return;
  }
  // M=2..8: High-occupancy 128-bit Burst Tensor Core (Split-K=4 for N<=4096, 1-warp/CTA for N>4096!)
  if (T >= 2 && T <= 8 && w.dtype == DT_NVFP4 && x_h && (w.cols & 127) == 0) {
    launch_q4_linear_tc_m8(w, x, x_h, nullptr, nullptr, y, T, st_, false);
    return;
  }
  if (T >= 2 && T <= ver_cap && w.dtype == DT_Q8_32 && (w.cols & 63) == 0) {
    const bool pdl_q8 = ((q4_get_pdl_mask() & 8) != 0);
    ck(q4_dense_quant_q8(x, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, w.cols, pdl_q8, st_), "quant_q8_m8");
    launch_q4_linear_tc_m8(w, x, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, y, T, st_, false);
    return;
  }
  // M=1: 128-bit Vectorized 512/1020-CTA GEMV (100% RTX 5090 saturation!)
  if (T <= 8 && w.dtype == DT_NVFP4 && x_h) {
    ck(q4_dense_gemv_nvfp4(as_nvfp4_view(w), x_h, y, T, use_pdl, st_), "gemv_nvfp4");
    return;
  }
  if (T <= 8 && w.dtype == DT_Q8_32) {
    if (!q8_prepped) {
      ck(q4_dense_quant_q8(x, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, w.cols, use_pdl, st_), "quant_q8");
    }
    ck(q4_dense_gemv_q8(as_q8_view(w), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, y, T, use_pdl, st_), "gemv_q8");
    return;
  }
  if (T >= 2 && T <= 8 && (w.dtype == DT_BF16 || w.dtype == DT_MXFP8) && w.rows >= 64 && (w.cols & 31) == 0) {
    launch_q4_linear_tc_m8(w, x, nullptr, nullptr, nullptr, y, T, st_, false);
    return;
  }
  if (T >= 16 && w.dtype == DT_Q8_32 && (w.cols & 63) == 0 && w.cols <= 4096) {
#if defined(YSKN_HIP_RDNA4)
    if (T >= 512 && w.rows >= 512 && w.rows <= 16384 && (w.cols & 127) == 0 &&
        launch_q4_linear_fp8_f32_hip(w, x, reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_,
                                     y, T, st_, false, q8_prepped)) {
      return;
    }
    if (!q8_prepped) {
      launch_q4_quant_q8_prefill(x, d_q8_qx_tmp_, d_q8_xsc_tmp_, T, w.cols, st_);
    }
#else
    launch_q4_quant_q8_prefill(x, d_q8_qx_tmp_, d_q8_xsc_tmp_, T, w.cols, st_);
#endif
    launch_q4_linear_q8_prepped(w, d_q8_qx_tmp_, d_q8_xsc_tmp_, y, T, st_, false);
    return;
  }
  launch_q4_linear(w, x, x_h, y, T, st_);
}

void EngineQwen4::run_hc_pre(const Q4Weight& down, const Q4Weight* inj_opt, const Q4Weight& up,
                             const float* Hn, const __half* Hn_h, const int32_t* Hn_qx, const float* Hn_xsc,
                             float* x_out, __half* x_h_out, float* inj_out, int T, bool use_pdl,
                             bool quant_x_q8, const float* inj_part4_opt, bool use_hn_h, bool hn_fp8_in,
                             bool verify_mode) {
  const int ver_cap = verify_mode ? kVerMaxT : 8;
  const uint16_t* w_inj_u16 = (inj_opt && inj_opt->dtype == DT_BF16)
                                  ? static_cast<const uint16_t*>(inj_opt->data)
                                  : nullptr;
  // T == 1: Zero-SMEM, 100% pre-wait weight prefetch, mid-kernel PDL trigger pair (beats 422+ tok/s!)
  if (T == 1) {
    if (down.dtype == DT_MXFP8 && up.dtype == DT_MXFP8) {
      ck(q4_hc_pre_mxfp8(dt_ws_, as_mxfp8_view(down), w_inj_u16, as_mxfp8_view(up),
                         Hn, Hn_h, x_out, x_h_out, inj_out, 1, /*single_kernel_m1=*/false, use_pdl, st_), "hc_pre_mxfp8_m1");
      return;
    }
#if defined(YSKN_HIP_RDNA4)
    if (down.dtype == DT_Q8_32 && up.dtype == DT_Q8_32 && Hn_qx != nullptr && Hn_xsc != nullptr &&
        down.rows == 256 && down.cols == 8192 && up.rows == 8192 && up.cols == 256) {
      ck(q4_hc_pre_fused_q8_m1_hip(dt_ws_, as_q8_view(down), w_inj_u16, as_q8_view(up),
                                   Hn, Hn_qx, Hn_xsc, x_out, x_h_out, inj_out,
                                   quant_x_q8 ? dt_ws_.d_qx_tmp : nullptr,
                                   quant_x_q8 ? dt_ws_.d_xsc_tmp : nullptr, st_),
         "hc_pre_fused_q8_m1_hip");
      return;
    }
#endif
    launch_q4_hc_down_inj_act(down, inj_opt, Hn, Hn_h, Hn_qx, Hn_xsc,
                              d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, inj_out, 1, st_);
#if defined(YSKN_HIP_RDNA4)
    launch_q4_hc_up_mix_mean(up, Hn, d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, x_out, x_h_out, 1, st_,
                             quant_x_q8 ? dt_ws_.d_qx_tmp : nullptr,
                             quant_x_q8 ? dt_ws_.d_xsc_tmp : nullptr);
#else
    (void)quant_x_q8;
    launch_q4_hc_up_mix_mean(up, Hn, d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, x_out, x_h_out, 1, st_);
#endif
    return;
  }
  // T == 2..8: High-occupancy 260-CTA Down + 512-CTA Up 8x weight-reuse PDL HC_pre!
  if (T <= 8 && down.dtype == DT_NVFP4 && up.dtype == DT_NVFP4) {
    ck(q4_hc_pre_nvfp4(dt_ws_, as_nvfp4_view(down), w_inj_u16, as_nvfp4_view(up),
                       Hn, Hn_h, x_out, x_h_out, inj_out, T, /*single_kernel_m1=*/false, use_pdl, st_), "hc_pre_nvfp4");
    return;
  }
  if (T <= ver_cap && down.dtype == DT_Q8_32 && up.dtype == DT_Q8_32) {
    ck(q4_hc_pre_q8(dt_ws_, as_q8_view(down), w_inj_u16, as_q8_view(up),
                    Hn, Hn_qx, Hn_xsc, x_out, x_h_out, inj_out, T, /*single_kernel_m1=*/false, use_pdl, st_), "hc_pre_q8");
    return;
  }
  if (T <= 8 && down.dtype == DT_MXFP8 && up.dtype == DT_MXFP8) {
    ck(q4_hc_pre_mxfp8(dt_ws_, as_mxfp8_view(down), w_inj_u16, as_mxfp8_view(up),
                       Hn, Hn_h, x_out, x_h_out, inj_out, T, /*single_kernel_m1=*/false, use_pdl, st_), "hc_pre_mxfp8");
    return;
  }
  if (T >= 16) {
    if ((down.dtype == DT_NVFP4 && up.dtype == DT_NVFP4 && Hn_h != nullptr) ||
        (down.dtype == DT_Q8_32 && up.dtype == DT_Q8_32 && Hn_qx != nullptr && Hn_xsc != nullptr)) {
#if defined(YSKN_HIP_RDNA4)
      const bool fused_q8_out = (quant_x_q8 && T >= 128 && down.dtype == DT_Q8_32 && up.dtype == DT_Q8_32);
      launch_q4_hc_pre_prefill(down, inj_opt, up, Hn, Hn_h, Hn_qx, Hn_xsc,
                               d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, d_qkvz_,
                               x_out, x_h_out, inj_out, T, st_,
                               fused_q8_out ? d_q8_qx_tmp_ : nullptr,
                               fused_q8_out ? d_q8_xsc_tmp_ : nullptr,
                               inj_part4_opt, use_hn_h, hn_fp8_in);
#else
      (void)inj_part4_opt; (void)use_hn_h; (void)hn_fp8_in;
      launch_q4_hc_pre_prefill(down, inj_opt, up, Hn, Hn_h, Hn_qx, Hn_xsc,
                               d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, d_qkvz_,
                               x_out, x_h_out, inj_out, T, st_);
#endif
      return;
    }
    // Fallback BF16 Tensor Core GEMM Prefill HC path (e.g. MXFP8/BF16 HC)
    launch_q4_linear(down, Hn, Hn_h, d_hc_lo_, T, st_);
    if (inj_opt && inj_out) {
      launch_q4_linear(*inj_opt, Hn, Hn_h, inj_out, T, st_);
    }
    launch_q4_hc_post_down_inj(d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, inj_out, T, st_);
    launch_q4_linear(up, d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, d_qkvz_, T, st_);
    launch_q4_hc_post_up_mix(d_qkvz_, Hn, x_out, x_h_out, T, st_);
    return;
  }
  if (down.dtype == DT_MXFP8 && up.dtype == DT_MXFP8) {
    launch_q4_hc_down_inj_mxfp8(static_cast<const uint8_t*>(down.data), static_cast<const uint8_t*>(down.scale),
                                w_inj_u16, Hn, d_hc_lo_, nullptr, inj_out, T, st_);
    launch_q4_hc_up_mix_mean_mxfp8(static_cast<const uint8_t*>(up.data), static_cast<const uint8_t*>(up.scale),
                                   Hn, d_hc_lo_, x_out, x_h_out, T, st_);
    return;
  }
  launch_q4_hc_down_inj_act(down, inj_opt, Hn, Hn_h, Hn_qx, Hn_xsc,
                            d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, inj_out, T, st_);
  launch_q4_hc_up_mix_mean(up, Hn, d_hc_lo_, hc_is_nvfp4_ ? d_hc_lo_h_ : nullptr, x_out, x_h_out, T, st_);
}

void EngineQwen4::run_out_hc_combine(const Q4Weight& w_out, const float* act_f32, const __half* act_h,
                                     const Q4HcCombineNormDesc& hc_desc, int T, bool use_pdl, bool act_prepped,
                                     int layer_idx, bool verify_mode) {
  const int ver_cap = verify_mode ? kVerMaxT : 8;
  const bool do_steer = (layer_idx >= 0 && steer_.has_attn(layer_idx));
  // LNORD with output rotation (gdn.out / qsa.o in P2/P3/P4): 128-CTA LNORD GEMV (PDL!) + 1x-FWHT 512-thr float4 HC_combine_norm!
  if (is_lnord_dtype(w_out.dtype) && w_out.sg_out != nullptr && w_out.rows == H_) {
    const bool pdl_lno = use_pdl || ((q4_get_pdl_mask() & 8) != 0);
    if (T <= 8 && (w_out.lnord_k == 6 || w_out.lnord_k == 8)) {
      ck(q4_dense_gemv_lnord(dt_ws_, as_lnord_view(w_out), act_f32, d_y_, T, /*pre_rotated=*/act_prepped, pdl_lno, st_), "out_gemv_lnord");
    } else if (act_prepped) {
      launch_q4_lnord_dense_linear_prepped(
          static_cast<const uint4*>(w_out.data), w_out.lut8, static_cast<const float*>(w_out.scale),
          /*sg_out_opt=*/nullptr, w_out.lnord_k, d_lnord_qx_, d_lnord_al_, d_y_, w_out.rows, w_out.cols, T, false, st_);
    } else {
      launch_q4_lnord_dense_linear(
          static_cast<const uint4*>(w_out.data), w_out.lut8, static_cast<const float*>(w_out.scale),
          w_out.sg_in, /*sg_out_opt=*/nullptr, w_out.lnord_k, act_f32, d_y_, w_out.rows, w_out.cols, T,
          d_lnord_qx_, d_lnord_al_, false, st_);
    }
    if (!do_steer) {
      launch_q4_lnord_rot_out_hc_combine_norm(
          d_y_, w_out.sg_out, hc_desc.H, hc_desc.inj4, hc_desc.next_w1p,
          hc_desc.Hn_next, hc_desc.Hn_h_next, hc_desc.Hn_qx_next, hc_desc.Hn_xsc_next,
          T, hc_desc.eps, st_);
      return;
    }
    launch_q4_lnord_rot_out_inplace(d_y_, w_out.sg_out, H_, T, st_);
    steer_.apply_attn(layer_idx, d_y_, T, st_);
    launch_q4_hc_combine_norm(hc_desc.H, d_y_, hc_desc.inj4, hc_desc.next_w1p,
                              hc_desc.Hn_next, hc_desc.Hn_h_next, hc_desc.Hn_qx_next, hc_desc.Hn_xsc_next,
                              T, H_, hc_, eps_, st_);
    return;
  }
  if (T == 1 && is_lnord_dtype(w_out.dtype) && (w_out.lnord_k == 6 || w_out.lnord_k == 8) && !w_out.sg_out) {
    if (!do_steer) {
      ck(q4_dense_out_hc_lnord(dt_ws_, as_lnord_view(w_out), act_f32, hc_desc, 1, /*pre_rotated=*/act_prepped, use_pdl, st_), "out_hc_lnord");
      return;
    }
    const bool pdl_lno = use_pdl || ((q4_get_pdl_mask() & 8) != 0);
    ck(q4_dense_gemv_lnord(dt_ws_, as_lnord_view(w_out), act_f32, d_y_, 1, /*pre_rotated=*/act_prepped, pdl_lno, st_), "out_gemv_lnord_steer");
    steer_.apply_attn(layer_idx, d_y_, 1, st_);
    launch_q4_hc_combine_norm(hc_desc.H, d_y_, hc_desc.inj4, hc_desc.next_w1p,
                              hc_desc.Hn_next, hc_desc.Hn_h_next, hc_desc.Hn_qx_next, hc_desc.Hn_xsc_next,
                              1, H_, hc_, eps_, st_);
    return;
  }
  if (T == 1 && w_out.dtype == DT_Q8_32 && w_out.rows == H_) {
    // 512-CTA Non-Barrier Q8 GEMV + 512-thr float4 Fused-Q8 PDL HC_combine_norm (-40 spin-barriers & -40 quant_q8 launches!)
    if (!act_prepped) {
      ck(q4_dense_quant_q8(act_f32, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, w_out.cols, use_pdl, st_), "out_quant_q8_m1");
    }
    ck(q4_dense_gemv_q8(as_q8_view(w_out), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_y_, 1, use_pdl, st_), "out_gemv_q8_m1");
    if (do_steer) steer_.apply_attn(layer_idx, d_y_, 1, st_);
    launch_q4_hc_combine_norm(hc_desc.H, d_y_, hc_desc.inj4, hc_desc.next_w1p,
                              hc_desc.Hn_next, hc_desc.Hn_h_next, hc_desc.Hn_qx_next, hc_desc.Hn_xsc_next,
                              1, H_, hc_, eps_, st_);
    return;
  }
  if (!do_steer && T >= 2 && T <= ver_cap && w_out.dtype == DT_Q8_32 && w_out.rows == H_ && w_out.cols == 4096) {
    // 256-CTA Split-K=2 Zero-SHFL Q8 INT8-TC + 512-thr float4 Fused Reduce + HC_combine_norm + Q8 Quant (PDL!)
    if (!act_prepped) {
      const bool pdl_q8 = ((q4_get_pdl_mask() & 8) != 0);
      ck(q4_dense_quant_q8(act_f32, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, w_out.cols, pdl_q8, st_), "out_quant_q8_m8");
    }
    launch_q4_linear_tc_m8_q8_sk2(w_out, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, dt_ws_.d_y_part2, T, st_);
    launch_q4_hc_combine_norm(hc_desc.H, dt_ws_.d_y_part2, hc_desc.inj4, hc_desc.next_w1p,
                              hc_desc.Hn_next, hc_desc.Hn_h_next, hc_desc.Hn_qx_next, hc_desc.Hn_xsc_next,
                              T, H_, hc_, eps_, st_, dt_ws_.d_y_part2 + size_t(T) * H_);
    return;
  }
  if (T >= 2 && T <= ver_cap && w_out.dtype == DT_Q8_32 && act_prepped && (w_out.cols & 63) == 0) {
    launch_q4_linear_tc_m8(w_out, act_f32, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_y_, T, st_, false);
  } else if (T <= 8 && w_out.dtype == DT_Q8_32 && act_prepped) {
    ck(q4_dense_gemv_q8(as_q8_view(w_out), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_y_, T, use_pdl, st_), "out_gemv_q8_prep");
  } else if (T >= 16 && w_out.dtype == DT_Q8_32 && act_prepped && (w_out.cols & 63) == 0) {
#if defined(YSKN_HIP_RDNA4)
    if (T >= 512 && w_out.rows >= 1024 && w_out.rows <= 16384 && (w_out.cols & 127) == 0 &&
        launch_q4_linear_fp8_f32_hip(w_out, nullptr, reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_,
                                     d_y_, T, st_, false, /*fp8_prepped=*/true)) {
      // Direct pre-permuted FP8 GEMM from fused gdn_norm_gate_fp8_hip
    } else
#endif
    {
      launch_q4_linear_q8_prepped(w_out, d_q8_qx_tmp_, d_q8_xsc_tmp_, d_y_, T, st_, false);
    }
  } else if (T == 1 && w_out.dtype == DT_NVFP4 && act_h && w_out.cols == 4096) {
    ck(q4_dense_gemv_nvfp4(as_nvfp4_view(w_out), act_h, d_y_, 1, use_pdl, st_), "out_gemv_nvfp4");
  } else {
    run_linear(w_out, act_f32, act_h, d_y_, T, use_pdl, false, false, verify_mode);
  }
  if (do_steer) steer_.apply_attn(layer_idx, d_y_, T, st_);
  // Zero-barrier 4-CTA PDL HC_combine_norm (eliminates all 80 WDDM spin-barrier stalls per token!)
  if (hc_desc.H != nullptr) {
    launch_q4_hc_combine_norm(hc_desc.H, d_y_, hc_desc.inj4, hc_desc.next_w1p,
                              hc_desc.Hn_next, hc_desc.Hn_h_next, hc_desc.Hn_qx_next, hc_desc.Hn_xsc_next,
                              T, H_, hc_, eps_, st_, nullptr,
                              hc_desc.next_w_inj, hc_desc.inj_part4_out, hc_desc.hn_fp8_out);
  }
}

void EngineQwen4::run_decoder_layer(
    int lid, const Q4LoopLayerSlot* extra_slot,
    int T, bool verify_m8, bool prefill_qsa, bool sparse_now, int max_groups_cap,
    bool use_pdl_hc, bool use_pdl_lin, bool pf_prof,
    bool capture_dflash_tap,
    const float* next_norm, float* next_Hn,
    const int32_t* d_mrope_pos3,
    std::vector<LayerChecksum>* out_chk,
    const uint16_t* next_w_inj,
    bool next_hn_fp8,
    bool allow_sh_overlap,
    bool attn_hc_pre_done,
    bool* next_attn_hc_done_out) {
  (void)allow_sh_overlap;
  if (next_attn_hc_done_out) *next_attn_hc_done_out = false;
  const int pmask = q4_get_pdl_mask();
  const int ver_cap = verify_m8 ? kVerMaxT : 8;
  __half* hn_h_dst = (hc_is_nvfp4_ || hc_is_mxfp8_) ? d_Hn_h_ : nullptr;
  int32_t* hn_qx_dst = hc_is_q8_ ? d_Hn_qx_ : nullptr;
  float* hn_xsc_dst = hc_is_q8_ ? d_Hn_xsc_ : nullptr;

  auto& lw = layers_[lid];
#if defined(YSKN_HIP_RDNA4)
  constexpr int kHcSubT = 512;
  const bool hc_pf_fast = (T >= 128 && hc_is_q8_ && !loop_.on && !extra_slot && d_Hn_qx_ != nullptr && d_Hn_xsc_ != nullptr);
  const bool hc_pf_hn_h = hc_pf_fast && (dflash_tap_mode_ != 5);
  const bool attn_hc_fast =
      hc_pf_fast && lw.attn_hc_down.dtype == DT_Q8_32 && lw.attn_hc_up.dtype == DT_Q8_32 &&
      lw.attn_hc_inj.dtype == DT_BF16 && lw.attn_hc_inj.data != nullptr;
  const bool attn_hc_use_h = attn_hc_fast && hc_pf_hn_h;
  const bool attn_hc_fp8 = attn_hc_fast && q4_hc_fp8_ensure_ready(lw.attn_hc_down, lw.attn_hc_up, st_);
  auto attn_skip_q8_for = [&](const Q4LayerWeights& w) -> bool {
    return (!w.is_qsa ? (w.gdn_qkvz.dtype == DT_Q8_32 && w.gdn_qkvz.cols == H_ && w.gdn_qkvz.rows >= 1024)
                      : (w.qsa_split_qkv ? (w.qsa_qkv.dtype == DT_Q8_32 && w.qsa_qkv.cols == H_ && w.qsa_qkv.rows >= 1024)
                                         : (w.qsa_qkv_idx.dtype == DT_Q8_32 && w.qsa_qkv_idx.cols == H_ && w.qsa_qkv_idx.rows >= 1024)));
  };
  auto attn_need_xh_for = [&](const Q4LayerWeights& w) -> bool {
    return (!w.is_qsa ? (w.gdn_qkvz.dtype == DT_NVFP4)
                      : (w.qsa_split_qkv ? (w.qsa_qkv.dtype == DT_NVFP4 || w.qsa_idx_qk.dtype == DT_NVFP4)
                                         : (w.qsa_qkv_idx.dtype == DT_NVFP4)));
  };
#else
  (void)next_w_inj; (void)next_hn_fp8; (void)attn_hc_pre_done;
  const bool hc_pf_fast = false;
  const bool hc_pf_hn_h = false;
  const bool attn_hc_fast = false;
  const bool attn_hc_use_h = false;
  const bool attn_hc_fp8 = false;
#endif

  // DFlash2 Tap Mode 0 (default): 4-stream mean hidden state at ENTRY of layers [19, 23, 27, 31, 35]
  if (capture_dflash_tap && dflash_ && dflash_tap_mode_ == 0 && dflash_->is_tap_layer(lid)) {
    dflash_->capture_tap(lid, d_H_, T, 0);
  }

  if (lw.has_ple && !extra_slot) {
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_EMB_PLE, st_);
    if (!ple_is_mmap_
#if defined(YSKN_HIP_RDNA4)
        && T != 1 && allow_sh_overlap
#endif
    ) {
      ck(cudaStreamWaitEvent(st_, ev_ple_done_, 0), "wait ple_done");
    }
    const bool ple_reuse =
        is_lnord_dtype(lw.ple_key.dtype) && is_lnord_dtype(lw.ple_val.dtype) &&
        lw.ple_key.sg_in == lw.ple_val.sg_in &&
        ((lw.ple_key.lnord_k == 6 || lw.ple_key.lnord_k == 8) ==
         (lw.ple_val.lnord_k == 6 || lw.ple_val.lnord_k == 8));
#if defined(YSKN_HIP_RDNA4)
    if (T == 1 && lw.ple_key.dtype == DT_Q8_32 && lw.ple_val.dtype == DT_Q8_32 &&
        lw.ple_key.cols == 2048 && lw.ple_val.cols == 2048) {
      ck(q4_dense_quant_q8(d_ple_emb_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, 2048, use_pdl_lin, st_), "quant_q8_ple");
      ck(q4_dense_gemv_q8_pair_m1_hip(
             as_q8_view(lw.ple_key), as_q8_view(lw.ple_val),
             dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_ple_k_, d_ple_v_, st_),
         "ple_kv_q8_m1");
    } else
#endif
    {
      run_linear(lw.ple_key, d_ple_emb_, d_ple_emb_h_, d_ple_k_, T, use_pdl_lin, false, false, verify_m8);
#if defined(YSKN_HIP_RDNA4)
      const bool ple_q8_reuse =
          (!verify_m8 && T >= 16 && lw.ple_key.dtype == DT_Q8_32 && lw.ple_val.dtype == DT_Q8_32 &&
           lw.ple_key.cols == lw.ple_val.cols && (lw.ple_key.cols & 63) == 0 && lw.ple_key.cols <= 4096);
      run_linear(lw.ple_val, d_ple_emb_, d_ple_emb_h_, d_ple_v_, T, use_pdl_lin, ple_reuse, ple_q8_reuse, verify_m8);
#else
      run_linear(lw.ple_val, d_ple_emb_, d_ple_emb_h_, d_ple_v_, T, use_pdl_lin, ple_reuse);
#endif
    }
    launch_q4_ple_gate_conv(
        d_H_, d_ple_k_, d_ple_v_, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
        lw.ple_conv1d, lw.ple_conv_st, d_ple_gv_, d_ple_gvn_, T, eps_, st_, /*write_state=*/!verify_m8);
#if defined(YSKN_HIP_RDNA4)
    if (T >= 512 && attn_hc_use_h && attn_hc_fp8 && attn_skip_q8_for(lw) && !attn_need_xh_for(lw)) {
      for (int t0 = 0; t0 < T; t0 += kHcSubT) {
        const int subT = std::min(kHcSubT, T - t0);
        const float* H_sub = d_H_ + size_t(t0) * 8192;
        launch_q4_hc_norm(H_sub, lw.attn_hc_norm, nullptr, nullptr,
                          hn_qx_dst, hn_xsc_dst, subT, H_, hc_, eps_, st_,
                          static_cast<const uint16_t*>(lw.attn_hc_inj.data),
                          d_hc_inj_part4_, /*hn_fp8_out=*/true, d_hc_r_inv_);
        launch_q4_hc_pre_prefill_hdirect_hip(
            lw.attn_hc_down, lw.attn_hc_up, H_sub, lw.attn_hc_norm, d_hc_r_inv_,
            hn_qx_dst, hn_xsc_dst, d_hc_inj_part4_, d_qkvz_,
            d_x_ + size_t(t0) * 2048, nullptr, d_hc_inj_ + size_t(t0) * 4, subT, st_);
      }
      attn_hc_pre_done = true;
    } else {
      launch_q4_hc_norm(d_H_, lw.attn_hc_norm,
                        attn_hc_use_h ? nullptr : d_Hn_,
                        attn_hc_use_h ? d_Hn_h_ : hn_h_dst,
                        hn_qx_dst, hn_xsc_dst, T, H_, hc_, eps_, st_,
                        attn_hc_fast ? static_cast<const uint16_t*>(lw.attn_hc_inj.data) : nullptr,
                        attn_hc_fast ? d_hc_inj_part4_ : nullptr,
                        attn_hc_fp8);
    }
#else
    launch_q4_hc_norm(d_H_, lw.attn_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, T, H_, hc_, eps_, st_);
#endif
    if (pf_prof) g_pf_prof.mark_b(st_);
  }

  // 1. Attention HC Pre-Mix (Zero-SMEM PDL @ M=1; 260/512-CTA 8x PDL @ M=8; BF16-TC GEMM @ T>=16!)
  if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_HC_PRE, st_);
#if defined(YSKN_HIP_RDNA4)
  const bool attn_skip_q8_fp8 = (T >= 512 && attn_hc_fp8 && attn_skip_q8_for(lw));
  const bool attn_hc_q8_pre =
      (!attn_skip_q8_fp8 &&
       (T == 1 || (T >= 128 && d_Hn_qx_ != nullptr && d_Hn_xsc_ != nullptr)) &&
       lw.attn_hc_down.dtype == DT_Q8_32 && lw.attn_hc_up.dtype == DT_Q8_32 &&
       ((!lw.is_qsa && lw.gdn_qkvz.dtype == DT_Q8_32 && lw.gdn_qkvz.cols == H_) ||
        (lw.is_qsa && (lw.qsa_split_qkv ? (lw.qsa_qkv.dtype == DT_Q8_32 && lw.qsa_qkv.cols == H_)
                                        : (lw.qsa_qkv_idx.dtype == DT_Q8_32 && lw.qsa_qkv_idx.cols == H_)))));
  const bool attn_need_xh = attn_need_xh_for(lw);
  if (!attn_hc_pre_done) {
    run_hc_pre(lw.attn_hc_down, &lw.attn_hc_inj, lw.attn_hc_up,
               d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_,
               d_x_, (T >= 512 && !attn_need_xh) ? nullptr : d_x_h_, d_hc_inj_, T, use_pdl_hc, attn_hc_q8_pre,
               attn_hc_fast ? d_hc_inj_part4_ : nullptr, attn_hc_use_h, attn_hc_fp8, verify_m8);
  }
#else
  const bool attn_hc_q8_pre = false;
  run_hc_pre(lw.attn_hc_down, &lw.attn_hc_inj, lw.attn_hc_up,
             d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_,
             d_x_, d_x_h_, d_hc_inj_, T, use_pdl_hc, attn_hc_q8_pre);
#endif
  if (pf_prof) g_pf_prof.mark_b(st_);

  // DFlash2 Tap Mode 4 (Official SGLang default, 2.1-2.5x accept!): next-layer attn_hc_mix (d_x_ at lid-1 in target_layer_ids)
  if (capture_dflash_tap && dflash_) {
    if (dflash_tap_mode_ == 4 && lid > 0 && dflash_->is_tap_layer(lid - 1)) {
      dflash_->capture_tap_1stream(lid - 1, d_x_, T, 0);
    } else if (dflash_tap_mode_ == 5 && lid > 0 && dflash_->is_tap_layer(lid - 1)) {
      dflash_->capture_tap(lid - 1, d_Hn_, T, 0);
    } else if (dflash_tap_mode_ == 2 && dflash_->is_tap_layer(lid)) {
      dflash_->capture_tap_1stream(lid, d_x_, T, 0);
    }
  }

  // 2. GDN or QSA Attention + Zero-Barrier Out + Attn HC Combine + MLP HC Norm!
#if defined(YSKN_HIP_RDNA4)
  const Q4Weight& w_out_attn = lw.is_qsa ? lw.qsa_o : lw.gdn_out;
  const bool mlp_hc_fast =
      hc_pf_fast && !is_lnord_dtype(w_out_attn.dtype) &&
      lw.mlp_hc_down.dtype == DT_Q8_32 && lw.mlp_hc_up.dtype == DT_Q8_32 &&
      lw.mlp_hc_inj.dtype == DT_BF16 && lw.mlp_hc_inj.data != nullptr;
  const bool mlp_hc_use_h = mlp_hc_fast && hc_pf_hn_h;
  const bool mlp_hc_fp8 = mlp_hc_fast && q4_hc_fp8_ensure_ready(lw.mlp_hc_down, lw.mlp_hc_up, st_);
  const bool mlp_skip_q8_fp8 =
      (T >= 512 && mlp_hc_fp8 && lw.moe_is_lnord && lw.sh_gu.dtype == DT_Q8_32 &&
       lw.sh_gu.cols == H_ && lw.sh_gu.rows >= 1024);
  const bool mlp_need_xh = (!lw.moe_is_lnord || lw.sh_gu.dtype == DT_NVFP4);
  const bool mlp_hc_tiled =
      (T >= 512 && mlp_hc_use_h && mlp_hc_fp8 && mlp_skip_q8_fp8 && !mlp_need_xh &&
       !steer_.has_attn(lid) && w_out_attn.dtype == DT_Q8_32 && w_out_attn.rows == H_);
  Q4HcCombineNormDesc attn_hc_desc{
      mlp_hc_tiled ? nullptr : d_H_, d_hc_inj_, lw.mlp_hc_norm,
      mlp_hc_use_h ? nullptr : d_Hn_,
      mlp_hc_use_h ? d_Hn_h_ : hn_h_dst,
      hn_qx_dst, hn_xsc_dst, eps_,
      mlp_hc_fast ? static_cast<const uint16_t*>(lw.mlp_hc_inj.data) : nullptr,
      mlp_hc_fast ? d_hc_inj_part4_ : nullptr,
      mlp_hc_fp8};
#else
  const bool mlp_hc_fast = false;
  const bool mlp_hc_use_h = false;
  Q4HcCombineNormDesc attn_hc_desc{
      d_H_, d_hc_inj_, lw.mlp_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, eps_};
#endif

  if (!lw.is_qsa) {
    const int gdn_idx = extra_slot ? extra_slot->gdn_slot_idx : lw.gdn_idx;
    float* gdn_conv_st = extra_slot ? extra_slot->gdn_conv_st : lw.gdn_conv_st;
    float* gdn_S = extra_slot ? extra_slot->gdn_S : lw.gdn_S;

    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_QKVZ, st_);
    if (T == 1 && lw.gdn_qkvz.dtype == DT_NVFP4) {
      launch_q4_gdn_qkvz_ab(lw.gdn_qkvz, lw.gdn_ab, d_x_, d_x_h_, d_qkvz_, d_ab_, 1, st_);
    } else if (T <= 8 && is_lnord_dtype(lw.gdn_qkvz.dtype) &&
               (lw.gdn_qkvz.lnord_k == 6 || lw.gdn_qkvz.lnord_k == 8) &&
               lw.gdn_qkvz.sg_out != nullptr && lw.gdn_ab.dtype == DT_BF16) {
      // Fused rot_out(qkvz[12288]) + 64-CTA 1x-read FP32-exact gdn.ab[64, 2048] in 1 PDL launch (-30 launches!)
      const bool pdl_lno = use_pdl_lin || ((pmask & 8) != 0);
      ck(q4_dense_gemv_lnord(dt_ws_, as_lnord_view(lw.gdn_qkvz), d_x_, d_qkvz_, T, false, pdl_lno, st_), "gdn_qkvz_lno");
      launch_q4_lnord_rot_out_gdn_ab(d_qkvz_, lw.gdn_qkvz.sg_out,
                                     static_cast<const uint16_t*>(lw.gdn_ab.data), d_x_, d_ab_, T, st_);
    } else {
#if defined(YSKN_HIP_RDNA4)
      if (T == 1 && lw.gdn_qkvz.dtype == DT_Q8_32 && lw.gdn_qkvz.cols == 2048 &&
          lw.gdn_ab.dtype == DT_BF16 && lw.gdn_ab.rows == 64 && lw.gdn_ab.cols == 2048) {
        if (!attn_hc_q8_pre) {
          ck(q4_dense_quant_q8(d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, 2048, use_pdl_lin, st_), "quant_q8_gdn");
        }
        ck(q4_dense_gemv_q8_gdn_ab_m1_hip(
               as_q8_view(lw.gdn_qkvz), static_cast<const uint16_t*>(lw.gdn_ab.data),
               d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_qkvz_, d_ab_, st_),
           "gdn_qkvz_ab_q8_m1");
      } else
#endif
      {
#if defined(YSKN_HIP_RDNA4)
        // Overlap independent BF16 gdn.ab on aux stream st_ple_ behind FP8 gdn.qkvz (0-ULP exact)
        if (T >= 512 && !loop_.on && !extra_slot && lid >= std::max(0, ple_layer_idx_) && st_ple_ != nullptr) {
          ck(cudaEventRecord(ev_ple_start_, st_), "rec pf_ab_start");
          ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "wait pf_ab_start");
          launch_q4_linear(lw.gdn_ab, d_x_, d_x_h_, d_ab_, T, st_ple_);
          ck(cudaEventRecord(ev_ple_done_, st_ple_), "rec pf_ab_done");
          run_linear(lw.gdn_qkvz, d_x_, d_x_h_, d_qkvz_, T, use_pdl_lin, false, attn_hc_q8_pre);
          ck(cudaStreamWaitEvent(st_, ev_ple_done_, 0), "wait pf_ab_done");
        } else
#endif
        {
          run_linear(lw.gdn_qkvz, d_x_, d_x_h_, d_qkvz_, T, use_pdl_lin, false, attn_hc_q8_pre, verify_m8);
#if defined(YSKN_HIP_RDNA4)
          if (verify_m8 && T >= 2 && T <= ver_cap) {
            launch_q4_linear_tc_m8(lw.gdn_ab, d_x_, d_x_h_, nullptr, nullptr, d_ab_, T, st_, false);
          } else
#endif
          {
            launch_q4_linear(lw.gdn_ab, d_x_, d_x_h_, d_ab_, T, st_);
          }
        }
      }
    }
    if (pf_prof) g_pf_prof.mark_b(st_);
#if defined(YSKN_HIP_RDNA4)
    if (T == 1 && !verify_m8 && lw.gdn_out.dtype == DT_Q8_32 && dt_ws_.d_bar != nullptr) {
      // 1-launch 0-ULP fused Conv1d+L2+ab + State + Norm+Gate+Q8 (-60 launches/step)
      launch_q4_gdn_m1_fused_q8_hip(
          d_qkvz_, d_ab_, lw.gdn_conv1d, gdn_conv_st, lw.gdn_A_log, lw.gdn_dt_bias, gdn_S,
          lw.gdn_norm, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp,
          dt_ws_.d_bar + 8 * Q4DenseTurboWorkspace::kBarStride, eps_, st_);
      run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, 1, use_pdl_lin, /*act_prepped=*/true, lid, false);
    } else
#endif
    {
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_WY, st_);
    if (verify_m8) {
      float* qkvz8_dst = d_ver_gdn_qkvz8_ + size_t(gdn_idx) * size_t(kVerMaxT) * 8192;
      float* q_dst = d_ver_gdn_q8_ + size_t(gdn_idx) * size_t(kVerMaxT) * 2048;
      float* k_dst = d_ver_gdn_k8_ + size_t(gdn_idx) * size_t(kVerMaxT) * 2048;
      float* v_dst = d_ver_gdn_v8_ + size_t(gdn_idx) * size_t(kVerMaxT) * 4096;
      float* b_dst = d_ver_gdn_b8_ + size_t(gdn_idx) * size_t(kVerMaxT) * 32;
      float* g_dst = d_ver_gdn_g8_ + size_t(gdn_idx) * size_t(kVerMaxT) * 32;
      // Read-only verify with fused qkvz8 save (-30 launches & -7.5 MB/rnd!)
      launch_q4_gdn_conv_l2_ab(d_qkvz_, d_ab_, lw.gdn_conv1d, gdn_conv_st, lw.gdn_A_log, lw.gdn_dt_bias,
                               q_dst, k_dst, v_dst, b_dst, g_dst, T, st_, /*write_state=*/false, qkvz8_dst);
      launch_q4_gdn_state(q_dst, k_dst, v_dst, b_dst, g_dst, gdn_S, d_gcore_, T, st_, /*write_state=*/false);
    } else if (T >= 64 && gdn_wy_ != nullptr) {
      if (use_gdn_chunk64_ && (is_amd_mode_ || is_sm70_mode_)) {
        validate_dynamic_smem(kQ4GdnChunk64S1Smem, "forward_tokens::launch_q4_gdn_prefill_chunk64");
      }
      launch_q4_gdn_prefill_chunk64(
          d_qkvz_, d_ab_, lw.gdn_conv1d, gdn_conv_st, lw.gdn_A_log, lw.gdn_dt_bias,
          d_gq_, d_gk_, d_gv_, use_gdn_chunk64_ ? d_gz_ : nullptr, d_gbeta_, d_gg_,
          gdn_S, d_gcore_, T, *gdn_wy_);
    } else {
      launch_q4_gdn_conv_l2_ab(d_qkvz_, d_ab_, lw.gdn_conv1d, gdn_conv_st, lw.gdn_A_log, lw.gdn_dt_bias,
                               d_gq_, d_gk_, d_gv_, d_gbeta_, d_gg_, T, st_, /*write_state=*/true);
      launch_q4_gdn_state(d_gq_, d_gk_, d_gv_, d_gbeta_, d_gg_, gdn_S, d_gcore_, T, st_, /*write_state=*/true);
    }
    if (pf_prof) g_pf_prof.mark_b(st_);
    if (T <= 8 && is_lnord_dtype(lw.gdn_out.dtype) &&
        (lw.gdn_out.lnord_k == 6 || lw.gdn_out.lnord_k == 8) && lw.gdn_out.sg_in != nullptr) {
      // Fused GDN norm+gate + LNORD H512 rot_in_a8 -> skips d_gout_[4096] DRAM round-trip & 30 rot_in launches!
      launch_q4_gdn_norm_gate_lnord_rot(d_gcore_, d_qkvz_, lw.gdn_norm, lw.gdn_out.sg_in,
                                        dt_ws_.d_lno_qx, dt_ws_.d_lno_alpha, T, eps_, st_);
      run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, T, use_pdl_lin, /*act_prepped=*/true, lid);
    } else if (T >= 16 && is_lnord_dtype(lw.gdn_out.dtype) && lw.gdn_out.sg_in != nullptr && lw.gdn_out.sg_out != nullptr) {
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_NORM, st_);
      launch_q4_gdn_norm_gate_lnord_rot(d_gcore_, d_qkvz_, lw.gdn_norm, lw.gdn_out.sg_in,
                                        d_lnord_qx_, d_lnord_al_, T, eps_, st_);
      if (pf_prof) g_pf_prof.mark_b(st_);
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_OUT_HC, st_);
      run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, T, use_pdl_lin, /*act_prepped=*/true, lid);
      if (pf_prof) g_pf_prof.mark_b(st_);
    } else if (T <= ver_cap && lw.gdn_out.dtype == DT_Q8_32) {
      // Fused GDN norm+gate + Q8_32 quant (0 SMEM, 0 sync) -> skips d_gout_[4096] round-trip & 30 quant launches!
      launch_q4_gdn_norm_gate_q8(d_gcore_, d_qkvz_, lw.gdn_norm,
                                 dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, eps_, st_);
      run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, T, use_pdl_lin, /*act_prepped=*/true, lid, verify_m8);
    } else if (T >= 16 && lw.gdn_out.dtype == DT_Q8_32) {
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_NORM, st_);
#if defined(YSKN_HIP_RDNA4)
      if (T >= 512 && q4_fp8_weight_ensure_ready(lw.gdn_out, st_)) {
        launch_q4_gdn_norm_gate_fp8_hip(d_gcore_, d_qkvz_, lw.gdn_norm,
                                        reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_, T, eps_, st_);
      } else
#endif
      {
        launch_q4_gdn_norm_gate_q8(d_gcore_, d_qkvz_, lw.gdn_norm,
                                   d_q8_qx_tmp_, d_q8_xsc_tmp_, T, eps_, st_);
      }
      if (pf_prof) g_pf_prof.mark_b(st_);
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_OUT_HC, st_);
      run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, T, use_pdl_lin, /*act_prepped=*/true, lid);
      if (pf_prof) g_pf_prof.mark_b(st_);
    } else {
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_NORM, st_);
      launch_q4_gdn_norm_gate(d_gcore_, d_qkvz_, lw.gdn_norm, d_gout_, d_gout_h_, T, eps_, st_);
      if (pf_prof) g_pf_prof.mark_b(st_);
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_GDN_OUT_HC, st_);
      run_out_hc_combine(lw.gdn_out, d_gout_, d_gout_h_, attn_hc_desc, T, use_pdl_lin, /*act_prepped=*/false, lid);
      if (pf_prof) g_pf_prof.mark_b(st_);
    }
    }
  } else {
    const int qsa_idx = extra_slot ? extra_slot->qsa_slot_idx : lw.qsa_idx;
    uint16_t* k_bf16 = extra_slot ? extra_slot->k_bf16 : lw.k_bf16;
    uint16_t* v_bf16 = extra_slot ? extra_slot->v_bf16 : lw.v_bf16;
    const Q4RotG4Layer rotg4 = extra_slot ? extra_slot->rotg4 : lw.rotg4;
    uint8_t* idx_kp_fp8 = extra_slot ? extra_slot->idx_kp_fp8 : lw.idx_kp_fp8;
    float* idx_kp_sc = extra_slot ? extra_slot->idx_kp_sc : lw.idx_kp_sc;
    float* idx_tail_k = extra_slot ? extra_slot->idx_tail_k : lw.idx_tail_k;
    int32_t* idx_tail_pos0 = extra_slot ? extra_slot->idx_tail_pos0 : lw.idx_tail_pos0;
    int32_t* idx_tail_len = extra_slot ? extra_slot->idx_tail_len : lw.idx_tail_len;

    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_QSA_QKV, st_);
    const float* qsa_prep_qkv = d_qsa_in_;
    const float* qsa_prep_idx_split = nullptr;
    if (lw.qsa_split_qkv) {
#if defined(YSKN_HIP_RDNA4)
      if (T == 1 && lw.qsa_qkv.dtype == DT_Q8_32 && lw.qsa_qkv.cols == 2048 &&
          lw.qsa_idx_qk.dtype == DT_Q8_32 && lw.qsa_idx_qk.cols == 2048 &&
          lw.qsa_qkv.rows == 9216 && lw.qsa_idx_qk.rows == 640) {
        if (!attn_hc_q8_pre) {
          ck(q4_dense_quant_q8(d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, 2048, use_pdl_lin, st_), "quant_q8_qsa");
        }
        ck(q4_dense_gemv_q8_pair_m1_hip(
               as_q8_view(lw.qsa_qkv), as_q8_view(lw.qsa_idx_qk),
               dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_qsa_in_, d_qsa_in_ + 9216, st_),
           "qsa_qkv_idx_q8_m1");
      } else
#endif
      {
        const bool qsa_reuse =
            is_lnord_dtype(lw.qsa_qkv.dtype) && is_lnord_dtype(lw.qsa_idx_qk.dtype) &&
            lw.qsa_qkv.sg_in == lw.qsa_idx_qk.sg_in &&
            ((lw.qsa_qkv.lnord_k == 6 || lw.qsa_qkv.lnord_k == 8) ==
             (lw.qsa_idx_qk.lnord_k == 6 || lw.qsa_idx_qk.lnord_k == 8));
        run_linear(lw.qsa_qkv, d_x_, d_x_h_, d_qsa_qkv_tmp_, T, use_pdl_lin, false, attn_hc_q8_pre, verify_m8);
#if defined(YSKN_HIP_RDNA4)
        const bool qsa_fp8_reuse =
            (T >= 512 && lw.qsa_qkv.dtype == DT_Q8_32 && lw.qsa_idx_qk.dtype == DT_Q8_32 &&
             lw.qsa_qkv.cols == lw.qsa_idx_qk.cols && (lw.qsa_qkv.cols & 127) == 0 &&
             lw.qsa_qkv.rows >= 512 && lw.qsa_idx_qk.rows >= 512 &&
             q4_fp8_weight_ensure_ready(lw.qsa_qkv, st_) && q4_fp8_weight_ensure_ready(lw.qsa_idx_qk, st_));
        const bool qsa_q8_reuse =
            (!verify_m8 && T >= 16 && T < 512 && lw.qsa_qkv.dtype == DT_Q8_32 && lw.qsa_idx_qk.dtype == DT_Q8_32 &&
             lw.qsa_qkv.cols == lw.qsa_idx_qk.cols && (lw.qsa_qkv.cols & 63) == 0 && lw.qsa_qkv.cols <= 4096);
        run_linear(lw.qsa_idx_qk, d_x_, d_x_h_, d_qsa_idx_tmp_, T, use_pdl_lin, qsa_reuse,
                   (attn_hc_q8_pre && lw.qsa_idx_qk.cols == H_) || qsa_q8_reuse || qsa_fp8_reuse, verify_m8);
        if (T >= 16) {
          // Zero-copy split QSA prep: eliminates 6.16 GB/8K d_qsa_in_ concat copy
          qsa_prep_qkv = d_qsa_qkv_tmp_;
          qsa_prep_idx_split = d_qsa_idx_tmp_;
        } else {
          launch_q4_qsa_concat_qkv_idx(d_qsa_qkv_tmp_, d_qsa_idx_tmp_, d_qsa_in_, T, st_);
        }
#else
        run_linear(lw.qsa_idx_qk, d_x_, d_x_h_, d_qsa_idx_tmp_, T, use_pdl_lin, qsa_reuse,
                   attn_hc_q8_pre && lw.qsa_idx_qk.cols == H_);
        launch_q4_qsa_concat_qkv_idx(d_qsa_qkv_tmp_, d_qsa_idx_tmp_, d_qsa_in_, T, st_);
#endif
      }
    } else {
      run_linear(lw.qsa_qkv_idx, d_x_, d_x_h_, d_qsa_in_, T, use_pdl_lin, false, attn_hc_q8_pre, verify_m8);
    }
    if (pf_prof) g_pf_prof.mark_b(st_);
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_QSA_PREP, st_);
    float* idx_k_s = verify_m8 ? (d_ver_idx_k_snap_ + size_t(qsa_idx) * size_t(kVerMaxT) * 128) : nullptr;
    int32_t* idx_m_s = verify_m8 ? (d_ver_idx_m_snap_ + size_t(qsa_idx) * size_t(kVerMaxT) * 2) : nullptr;
    Q4QsaPrefillView qsa_view{};
    if (prefill_qsa) {
      qsa_view = {pos_, T};
      if (rotg4.enabled && T > 1 && pos_ + T > kQsaSinks + kQsaRing) {
        qsa_view.k = d_qsa_saved_k_;
        qsa_view.v = d_qsa_saved_v_;
        qsa_view.tags = d_qsa_saved_tags_;
      }
    }
    launch_q4_qsa_prep(
        qsa_prep_qkv, lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_iq_norm, lw.qsa_ik_norm,
        d_pos0_, T, max_ctx_, rope_theta_, eps_,
        d_qsa_q_, d_qsa_gate_, d_qsa_iq_,
        k_bf16, v_bf16, rotg4,
        idx_kp_fp8, idx_kp_sc, idx_tail_k, idx_tail_pos0, idx_tail_len,
        st_, idx_k_s, idx_m_s, d_mrope_pos3, rope_delta_, qsa_prep_idx_split, qsa_view);
    if (pointer_capture_ && !extra_slot) {
      // Keys persist at absolute cache positions. Query scratch is local to this
      // chunk, so even a four-token tap split over two chunks is read exactly once.
      const auto& cap = *pointer_capture_;
      const int off = pos_ - cap.start_pos;
      const int width = cap.spans[1] - cap.spans[0];
      const int taps = 4 * cap.fields;
      for (int field = 0; field < cap.fields; ++field) {
        const int query = cap.spans[2 * field + 2];
        const int begin = std::max(query, off);
        const int end = std::min(query + 4, off + T);
        if (begin >= end) continue;
        const int row = qsa_idx * 16 * taps + field * 4 + begin - query;
        launch_q4_qsa_pointer(d_qsa_q_ + (begin - off) * 4096, k_bf16, rotg4, max_ctx_,
                              cap.start_pos + cap.spans[0], width, end - begin, taps,
                              cap.scores + row * width, st_);
      }
    }
    if (pf_prof) g_pf_prof.mark_b(st_);
    if (sparse_now) {
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_QSA_IDX, st_);
#if defined(YSKN_HIP_RDNA4)
      const int idx_score_t = (max_ctx_ > 131072) ? 64 : 512;
      launch_q4_qsa_index_select(d_qsa_iq_, idx_kp_fp8, idx_kp_sc, d_pos0_, T, max_groups_cap,
                                 d_sel_idx_, d_idx_scores_, st_, idx_score_t);
#else
      launch_q4_qsa_index_select(d_qsa_iq_, idx_kp_fp8, idx_kp_sc, d_pos0_, T, max_groups_cap,
                                 d_sel_idx_, d_idx_scores_, st_, idx_score_rows_);
#endif
      if (pf_prof) g_pf_prof.mark_b(st_);
    }
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_QSA_ATTN, st_);
    const Q4QsaRingSnapshot ring_snapshot =
        verify_m8 && rotg4.enabled ? qsa_ring_snapshot(qsa_idx) : Q4QsaRingSnapshot{};
#if defined(YSKN_HIP_RDNA4)
    const int ctx_end = pos_ + T;
    uint16_t* qsa_k_scr = nullptr;
    uint16_t* qsa_v_scr = nullptr;
    uint32_t* qsa_mask_scr = nullptr;
    int qsa_predec_len = 0;
    if (T >= 16 && !verify_m8 && rotg4.enabled) {
      if (ctx_end <= 32768) {
        qsa_k_scr = reinterpret_cast<uint16_t*>(d_qkvz_);
        qsa_v_scr = reinterpret_cast<uint16_t*>(d_qsa_po_);
        qsa_predec_len = ctx_end;
      } else {
        if (ctx_end > qsa_predec_cap_) {
          int new_cap = 32768;
          while (new_cap < ctx_end && new_cap < max_ctx_) new_cap <<= 1;
          if (new_cap > max_ctx_) new_cap = max_ctx_;
          const size_t kv_bytes = size_t(2) * new_cap * 256 * sizeof(uint16_t);
          if (d_qsa_predec_k_ || d_qsa_predec_v_) {
            cudaStreamSynchronize(st_);
            if (d_qsa_predec_k_) { cudaFree(d_qsa_predec_k_); d_qsa_predec_k_ = nullptr; }
            if (d_qsa_predec_v_) { cudaFree(d_qsa_predec_v_); d_qsa_predec_v_ = nullptr; }
            qsa_predec_cap_ = 0;
          }
          size_t free_b = 0, total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
              free_b > 2 * kv_bytes + (256ull << 20)) {
            uint16_t* nk = nullptr;
            uint16_t* nv = nullptr;
            if (cudaMalloc(&nk, kv_bytes) == cudaSuccess &&
                cudaMalloc(&nv, kv_bytes) == cudaSuccess) {
              d_qsa_predec_k_ = nk;
              d_qsa_predec_v_ = nv;
              qsa_predec_cap_ = new_cap;
            } else {
              if (nk) cudaFree(nk);
              if (nv) cudaFree(nv);
            }
          }
        }
        if (ctx_end <= qsa_predec_cap_ && d_qsa_predec_k_ && d_qsa_predec_v_) {
          qsa_k_scr = d_qsa_predec_k_;
          qsa_v_scr = d_qsa_predec_v_;
          qsa_predec_len = ctx_end;
        }
      }
      if (qsa_predec_len > 0 && sparse_now) {
        if (ctx_end > qsa_predec_mask_cap_) {
          int mcap = std::max(16384, qsa_predec_cap_);
          while (mcap < ctx_end && mcap < max_ctx_) mcap <<= 1;
          if (mcap > max_ctx_) mcap = max_ctx_;
          if (d_qsa_predec_mask_) {
            cudaStreamSynchronize(st_);
            cudaFree(d_qsa_predec_mask_);
            d_qsa_predec_mask_ = nullptr;
            qsa_predec_mask_cap_ = 0;
          }
          const size_t mbytes = size_t((mcap + 31) >> 5) * sizeof(uint32_t);
          if (cudaMalloc(&d_qsa_predec_mask_, mbytes) == cudaSuccess) {
            qsa_predec_mask_cap_ = mcap;
          }
        }
        if (ctx_end <= qsa_predec_mask_cap_) qsa_mask_scr = d_qsa_predec_mask_;
      }
    }
    launch_q4_qsa_attn(d_qsa_q_, d_qsa_gate_, k_bf16, v_bf16, rotg4,
                       sparse_now ? d_sel_idx_ : nullptr, d_pos0_, T, max_ctx_,
                       d_qsa_pm_, d_qsa_pl_, d_qsa_po_, d_qsa_out_,
                       (T >= 512 && lw.qsa_o.dtype != DT_NVFP4) ? nullptr : d_qsa_out_h_, st_,
                       qsa_k_scr, qsa_v_scr, qsa_predec_len, qsa_mask_scr,
                       verify_m8, ring_snapshot, qsa_view);
#else
    const bool use_qsa_predec = (T >= 16 && rotg4.enabled && (pos_ + T) <= 16384);
    launch_q4_qsa_attn(d_qsa_q_, d_qsa_gate_, k_bf16, v_bf16, rotg4,
                       sparse_now ? d_sel_idx_ : nullptr, d_pos0_, T, max_ctx_,
                       d_qsa_pm_, d_qsa_pl_, d_qsa_po_, d_qsa_out_, d_qsa_out_h_, st_,
                       use_qsa_predec ? reinterpret_cast<uint16_t*>(d_qkvz_) : nullptr,
                       use_qsa_predec ? reinterpret_cast<uint16_t*>(d_qsa_po_) : nullptr,
                       use_qsa_predec ? (pos_ + T) : 0, nullptr, false,
                       ring_snapshot, qsa_view);
#endif
    if (pf_prof) g_pf_prof.mark_b(st_);
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_QSA_O_HC, st_);
    run_out_hc_combine(lw.qsa_o, d_qsa_out_, d_qsa_out_h_, attn_hc_desc, T, use_pdl_lin, /*act_prepped=*/false, lid, verify_m8);
    if (pf_prof) g_pf_prof.mark_b(st_);
  }

  // 4. MLP HC Pre-Mix
  if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_HC_PRE, st_);
#if defined(YSKN_HIP_RDNA4)
  const bool mlp_hc_q8_pre =
      (!mlp_skip_q8_fp8 &&
       (T == 1 || (T >= 128 && lw.moe_is_lnord && d_Hn_qx_ != nullptr && d_Hn_xsc_ != nullptr)) &&
       lw.mlp_hc_down.dtype == DT_Q8_32 && lw.mlp_hc_up.dtype == DT_Q8_32 &&
       lw.sh_gu.dtype == DT_Q8_32 && lw.sh_gu.cols == H_);
  if (mlp_hc_tiled) {
    for (int t0 = 0; t0 < T; t0 += kHcSubT) {
      const int subT = std::min(kHcSubT, T - t0);
      float* H_sub = d_H_ + size_t(t0) * 8192;
      launch_q4_hc_combine_norm(
          H_sub, d_y_ + size_t(t0) * 2048, d_hc_inj_ + size_t(t0) * 4, lw.mlp_hc_norm,
          nullptr, nullptr, hn_qx_dst, hn_xsc_dst,
          subT, H_, hc_, eps_, st_, nullptr,
          static_cast<const uint16_t*>(lw.mlp_hc_inj.data), d_hc_inj_part4_,
          /*hn_fp8_out=*/true, d_hc_r_inv_, nullptr, nullptr);
      launch_q4_hc_pre_prefill_hdirect_hip(
          lw.mlp_hc_down, lw.mlp_hc_up, H_sub, lw.mlp_hc_norm, d_hc_r_inv_,
          hn_qx_dst, hn_xsc_dst, d_hc_inj_part4_, d_qkvz_,
          d_x_ + size_t(t0) * 2048, nullptr, d_hc_inj_ + size_t(t0) * 4, subT, st_);
    }
  } else {
    run_hc_pre(lw.mlp_hc_down, &lw.mlp_hc_inj, lw.mlp_hc_up,
               d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_,
               d_x_, (T >= 512 && !mlp_need_xh) ? nullptr : d_x_h_, d_hc_inj_, T, use_pdl_hc, mlp_hc_q8_pre,
               mlp_hc_fast ? d_hc_inj_part4_ : nullptr, mlp_hc_use_h, mlp_hc_fp8, verify_m8);
  }
#else
  const bool mlp_hc_q8_pre = false;
  (void)mlp_hc_fast; (void)mlp_hc_use_h;
  run_hc_pre(lw.mlp_hc_down, &lw.mlp_hc_inj, lw.mlp_hc_up,
             d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_,
             d_x_, d_x_h_, d_hc_inj_, T, use_pdl_hc, mlp_hc_q8_pre);
#endif
  if (pf_prof) g_pf_prof.mark_b(st_);

  if (capture_dflash_tap && dflash_ && dflash_tap_mode_ == 3 && dflash_->is_tap_layer(lid)) {
    dflash_->capture_tap_1stream(lid, d_x_, T, 0);
  }

  // 5. MoE Routed (8E) + Shared Expert (NVFP4 OR Ultra-Fused 9-Slot Native YASAKANI LNORD K=4/6/8!)
  if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_ROUTER, st_);
  const int8_t* sg_in_opt = (lw.moe_is_lnord && (T < 16 || verify_m8) && lw.moe_router.dtype == DT_BF16)
                                ? lw.moe_lnord.sg_in_w13 : nullptr;
  const bool pre_rot = (sg_in_opt != nullptr);
  const bool pre_grp = (lw.moe_is_lnord && T >= 2 && T <= ver_cap && lw.moe_router.dtype == DT_BF16);
  launch_q4_moe_router_route(lw.moe_router, d_x_, lw.sh_gate, d_rlog_, d_eid_, d_ew_, d_sh_g_,
                             T, 256, 8, H_, st_, sg_in_opt,
                             pre_rot ? moe_lnord_ws_.d_qx_in : nullptr,
                             pre_rot ? moe_lnord_ws_.d_alpha_in : nullptr,
                             pre_grp ? moe_lnord_ws_.d_gcount : nullptr,
                             pre_grp ? moe_lnord_ws_.d_gexp : nullptr,
                             pre_grp ? moe_lnord_ws_.d_goff : nullptr,
                             pre_grp ? moe_lnord_ws_.d_gpairs : nullptr
#if defined(YSKN_HIP_RDNA4)
                             , (T == 1) ? (dt_ws_.d_bar + 9 * Q4DenseTurboWorkspace::kBarStride) : nullptr
#endif
                             );
  if (pf_prof) g_pf_prof.mark_b(st_);
  if (T == 1 && xcache_.S > 0 && lid >= xcache_.L0 && lw.moe_is_lnord) {
    launch_q4_xcache_resolve_fill(xcache_, lid - xcache_.L0, d_eid_, st_);
  }
  const bool do_steer_ffn = steer_.has_ffn(lid);
  const bool allow_lnord_hc = !do_steer_ffn || kLnordHcSteering;
  const bool overlap_sh_q8 =
      (allow_lnord_hc && lw.moe_is_lnord &&
#if defined(YSKN_HIP_RDNA4)
       T >= 2 && allow_sh_overlap &&
#endif
       T <= ver_cap && lid >= ple_layer_idx_ &&
       lw.sh_gu.dtype == DT_Q8_32 && lw.sh_down.dtype == DT_Q8_32 && lw.sh_gate != nullptr);
  if (overlap_sh_q8) {
    // Overlap p1_max32 Q8_32 shared expert on idle st_ple_ concurrently with W13 + swiglu + W2 (router stays uncontested!).
    ck(cudaEventRecord(ev_ple_start_, st_), "sh_q8 fork rec");
    ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "sh_q8 fork wait");
    ck(q4_dense_quant_q8(d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, lw.sh_gu.cols, (pmask & 8) != 0, st_ple_), "sh_gu_quant_q8");
    if (T == 1) {
      ck(q4_dense_gemv_q8(as_q8_view(lw.sh_gu), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_gu_, 1, use_pdl_lin, st_ple_), "sh_gu_q8_m1");
    } else {
      launch_q4_linear_tc_m8(lw.sh_gu, d_x_, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_gu_, T, st_ple_, false);
    }
    launch_q4_shared_swiglu_q8(d_sh_gu_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, 512, lw.sh_gu_contiguous, st_ple_);
    if (T == 1) {
      ck(q4_dense_gemv_q8(as_q8_view(lw.sh_down), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, 1, use_pdl_lin, st_ple_), "sh_down_q8_m1");
    } else {
      launch_q4_linear_tc_m8(lw.sh_down, nullptr, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, T, st_ple_, false);
    }
    ck(cudaEventRecord(ev_ple_done_, st_ple_), "sh_q8 join rec");
  }
  bool mlp_hc_done = false;
#if defined(YSKN_HIP_RDNA4)
  const bool next_fast_pre = (next_Hn != nullptr && next_w_inj != nullptr && hc_pf_fast);
  const bool next_attn_tiled =
      (T >= 512 && !loop_.on && !extra_slot && !do_steer_ffn && next_fast_pre && hc_pf_hn_h && next_hn_fp8 &&
       lid + 1 < L_ && !layers_[lid + 1].has_ple &&
       attn_skip_q8_for(layers_[lid + 1]) && !attn_need_xh_for(layers_[lid + 1]));
  bool sh_gate_deferred = false;
#endif
  if (lw.moe_is_lnord) {
    const bool fuse_lnord_sh9 =
        allow_lnord_hc &&
        (T <= 32) &&
        is_lnord_dtype(lw.sh_gu.dtype) && is_lnord_dtype(lw.sh_down.dtype) &&
        lw.sh_gu_contiguous &&
        (lw.sh_gu.lnord_k == 6 || lw.sh_gu.lnord_k == 8) &&
        (lw.sh_gu.lnord_k == lw.sh_down.lnord_k) &&
        (lw.sh_gu.sg_in == lw.moe_lnord.sg_in_w13) &&
        (lw.sh_gu.sg_out != nullptr) &&
        (lw.sh_down.sg_in == lw.moe_lnord.sg_in_w2) &&
        (lw.sh_down.sg_out == lw.moe_lnord.sg_out_w2);
    if (fuse_lnord_sh9) {
      Q4MoeLnordShared sh{};
      sh.enabled   = true;
      sh.K_sh      = lw.sh_gu.lnord_k;
      sh.gu_lno    = static_cast<const uint4*>(lw.sh_gu.data);
      sh.gu_lut8   = lw.sh_gu.lut8;
      sh.gu_tau    = static_cast<const float*>(lw.sh_gu.scale);
      sh.down_lno  = static_cast<const uint4*>(lw.sh_down.data);
      sh.down_lut8 = lw.sh_down.lut8;
      sh.down_tau  = static_cast<const float*>(lw.sh_down.scale);
      sh.sh_g      = d_sh_g_;
      Q4MoeLnordHcDesc mlp_hc{};
      if (do_steer_ffn) mlp_hc.steer = {&steer_, lid, d_y_};
      mlp_hc.H           = d_H_;
      mlp_hc.inj4        = d_hc_inj_;
      mlp_hc.next_w1p    = next_norm;
      mlp_hc.Hn_next     = next_Hn;
      mlp_hc.Hn_h_next   = next_Hn ? hn_h_dst : nullptr;
      mlp_hc.Hn_qx_next  = next_Hn ? hn_qx_dst : nullptr;
      mlp_hc.Hn_xsc_next = next_Hn ? hn_xsc_dst : nullptr;
      mlp_hc.eps         = eps_;
      launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, &sh, &mlp_hc, nullptr,
                                 T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
      mlp_hc_done = true;
    } else {
      const bool fuse_lnord_sh =
          is_lnord_dtype(lw.sh_gu.dtype) && is_lnord_dtype(lw.sh_down.dtype) &&
          lw.sh_gu_contiguous &&
          lw.sh_gu.sg_in == lw.moe_lnord.sg_in_w13 &&
          lw.sh_down.sg_in != nullptr;
      if (allow_lnord_hc && T <= ver_cap && !fuse_lnord_sh && lw.sh_down.dtype == DT_Q8_32 && lw.sh_gate != nullptr) {
#if defined(YSKN_HIP_RDNA4)
        const bool fuse_hip_m1_sh_q8 =
            (T == 1 && !overlap_sh_q8 && mlp_hc_q8_pre &&
             lw.sh_gu.dtype == DT_Q8_32 && lw.sh_gu.rows == 1024 && lw.sh_gu.cols == 2048 &&
             lw.sh_down.dtype == DT_Q8_32 && lw.sh_down.rows == 2048 && lw.sh_down.cols == 512 &&
             lw.moe_lnord.effective_k_w13() == 8 && lw.moe_lnord.effective_k_w2() == 8);
#else
        const bool fuse_hip_m1_sh_q8 = false;
#endif
        if (!overlap_sh_q8 && !fuse_hip_m1_sh_q8) {
          run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, T, use_pdl_lin, false, mlp_hc_q8_pre, verify_m8);
          launch_q4_shared_swiglu_q8(d_sh_gu_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, 512, lw.sh_gu_contiguous, st_);
          if (T == 1) {
            ck(q4_dense_gemv_q8(as_q8_view(lw.sh_down), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, 1, use_pdl_lin, st_), "sh_down_q8_m1");
          } else {
            launch_q4_linear_tc_m8(lw.sh_down, nullptr, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, T, st_, false);
          }
        }
        Q4MoeLnordHcDesc mlp_hc{};
        if (do_steer_ffn) mlp_hc.steer = {&steer_, lid, d_y_};
        mlp_hc.H            = d_H_;
        mlp_hc.inj4         = d_hc_inj_;
        mlp_hc.next_w1p     = next_norm;
        mlp_hc.Hn_next      = next_Hn;
        mlp_hc.Hn_h_next    = next_Hn ? hn_h_dst : nullptr;
        mlp_hc.Hn_qx_next   = next_Hn ? hn_qx_dst : nullptr;
        mlp_hc.Hn_xsc_next  = next_Hn ? hn_xsc_dst : nullptr;
        mlp_hc.eps          = eps_;
        mlp_hc.sh_out_unrot = d_sh_out_;
        mlp_hc.sh_g_unrot   = d_sh_g_;
        mlp_hc.ev_sh_ready  = overlap_sh_q8 ? ev_ple_done_ : nullptr;
#if defined(YSKN_HIP_RDNA4)
        if (T == 1 && dt_ws_.d_bar != nullptr) {
          mlp_hc.arrived_hip = dt_ws_.d_bar + 9 * Q4DenseTurboWorkspace::kBarStride + 8;
        }
        if (fuse_hip_m1_sh_q8) {
          mlp_hc.sh_gu_wq         = static_cast<const int8_t*>(lw.sh_gu.data);
          mlp_hc.sh_gu_ws         = static_cast<const __half*>(lw.sh_gu.scale);
          mlp_hc.sh_down_wq       = static_cast<const int8_t*>(lw.sh_down.data);
          mlp_hc.sh_down_ws       = static_cast<const __half*>(lw.sh_down.scale);
          mlp_hc.sh_in_qx         = dt_ws_.d_qx_tmp;
          mlp_hc.sh_in_xsc        = dt_ws_.d_xsc_tmp;
          mlp_hc.sh_act_qx        = reinterpret_cast<int32_t*>(d_sh_gu_);
          mlp_hc.sh_act_xsc       = d_sh_gu_ + 256;
          mlp_hc.sh_out_dst       = d_sh_out_;
          mlp_hc.sh_gu_contiguous = lw.sh_gu_contiguous;
        }
#endif
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, &mlp_hc, nullptr,
                                   T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
        mlp_hc_done = true;
      } else if (fuse_lnord_sh) {
        if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_ROUTED, st_);
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, nullptr, d_y_,
                                   T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
        if (pf_prof) g_pf_prof.mark_b(st_);
        if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_SHARED, st_);
        // Reuse MoE's already H512-rotated & INT8-quantized (d_qx_in, d_alpha_in) for sh.gu!
        if (T <= 8 && (lw.sh_gu.lnord_k == 6 || lw.sh_gu.lnord_k == 8)) {
          ck(q4_dense_gemv_lnord_ext(as_lnord_view(lw.sh_gu), moe_lnord_ws_.d_qx_in, moe_lnord_ws_.d_alpha_in,
                                     d_sh_gu_, T, use_pdl_lin, st_), "sh_gu_lnord_ext");
        } else {
          launch_q4_lnord_dense_linear_prepped(
              static_cast<const uint4*>(lw.sh_gu.data), lw.sh_gu.lut8, static_cast<const float*>(lw.sh_gu.scale),
              /*sg_out_opt=*/nullptr, lw.sh_gu.lnord_k, moe_lnord_ws_.d_qx_in, moe_lnord_ws_.d_alpha_in,
              d_sh_gu_, lw.sh_gu.rows, lw.sh_gu.cols, T, false, st_);
        }
        const bool fast_sh_down = (T <= 8 && (lw.sh_down.lnord_k == 6 || lw.sh_down.lnord_k == 8));
        int8_t* sh_qx_dst = fast_sh_down ? dt_ws_.d_lno_qx : d_lnord_qx_;
        float* sh_al_dst = fast_sh_down ? dt_ws_.d_lno_alpha : d_lnord_al_;
        launch_q4_lnord_sh_gu_swiglu_rotin(d_sh_gu_, lw.sh_gu.sg_out, lw.sh_down.sg_in,
                                           sh_qx_dst, sh_al_dst, T, st_);
        if (fast_sh_down) {
          ck(q4_dense_gemv_lnord_ext(as_lnord_view(lw.sh_down), sh_qx_dst, sh_al_dst,
                                     d_sh_out_, T, use_pdl_lin, st_), "sh_down_lnord_ext");
        } else {
          launch_q4_lnord_dense_linear_prepped(
              static_cast<const uint4*>(lw.sh_down.data), lw.sh_down.lut8, static_cast<const float*>(lw.sh_down.scale),
              /*sg_out_opt=*/nullptr, lw.sh_down.lnord_k, sh_qx_dst, sh_al_dst,
              d_sh_out_, lw.sh_down.rows, lw.sh_down.cols, T, false, st_);
        }
        launch_q4_lnord_sh_down_rotout_gate_add(d_sh_out_, lw.sh_down.sg_out, d_sh_g_, d_y_, T, st_);
        if (pf_prof) g_pf_prof.mark_b(st_);
      } else {
#if defined(YSKN_HIP_RDNA4)
        // Overlap independent FP8 Shared Expert (sh_gu + swiglu_fp8 + sh_down) on aux stream st_ple_
        // concurrently with LNORD Routed MoE on st_ (100% disjoint scratch, 0-ULP bit-identical).
        const bool overlap_pf_sh =
            (T >= 512 && !loop_.on && !extra_slot && lid >= std::max(0, ple_layer_idx_) && st_ple_ != nullptr &&
             lw.sh_gu.dtype == DT_Q8_32 && lw.sh_gu.cols == H_ && lw.sh_gu.rows >= 512 &&
             lw.sh_down.dtype == DT_Q8_32 && lw.sh_down.cols == 512 && lw.sh_down.rows >= 512 &&
             q4_fp8_weight_ensure_ready(lw.sh_gu, st_) && q4_fp8_weight_ensure_ready(lw.sh_down, st_));
        if (overlap_pf_sh) {
          ck(cudaEventRecord(ev_ple_start_, st_), "rec pf_sh_start");
          ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "wait pf_sh_start");
          launch_q4_linear_fp8_f32_hip(lw.sh_gu, d_x_, reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_,
                                       d_sh_gu_, T, st_ple_, false, /*fp8_prepped=*/false);
          launch_q4_shared_swiglu_fp8_hip(d_sh_gu_, reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_,
                                          T, 512, lw.sh_gu_contiguous, st_ple_);
          launch_q4_linear_fp8_f32_hip(lw.sh_down, nullptr, reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_,
                                       d_sh_out_, T, st_ple_, false, /*fp8_prepped=*/true);
          ck(cudaEventRecord(ev_ple_done_, st_ple_), "rec pf_sh_done");

          if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_ROUTED, st_);
          launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, nullptr, d_y_,
                                     T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
          if (pf_prof) g_pf_prof.mark_b(st_);
          ck(cudaStreamWaitEvent(st_, ev_ple_done_, 0), "wait pf_sh_done");
          if (next_attn_tiled && lw.sh_gate != nullptr && d_sh_g_ != nullptr) {
            sh_gate_deferred = true;
          } else {
            if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_SHARED, st_);
            launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, T, H_, st_);
            if (pf_prof) g_pf_prof.mark_b(st_);
          }
        } else
#endif
        {
          if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_ROUTED, st_);
          launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, nullptr, d_y_,
                                     T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
          if (pf_prof) g_pf_prof.mark_b(st_);
          if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_SHARED, st_);
#if defined(YSKN_HIP_RDNA4)
          run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, T, use_pdl_lin, false, mlp_hc_q8_pre);
#else
          run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, T, use_pdl_lin);
#endif
          if (T >= 16 && lw.sh_down.dtype == DT_Q8_32) {
#if defined(YSKN_HIP_RDNA4)
            if (T >= 512 && q4_fp8_weight_ensure_ready(lw.sh_down, st_)) {
              launch_q4_shared_swiglu_fp8_hip(d_sh_gu_, reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_,
                                              T, 512, lw.sh_gu_contiguous, st_);
              launch_q4_linear_fp8_f32_hip(lw.sh_down, nullptr, reinterpret_cast<uint8_t*>(d_q8_qx_tmp_), d_q8_xsc_tmp_,
                                           d_sh_out_, T, st_, false, /*fp8_prepped=*/true);
            } else
#endif
            {
              launch_q4_shared_swiglu_q8(d_sh_gu_, d_q8_qx_tmp_, d_q8_xsc_tmp_, T, 512, lw.sh_gu_contiguous, st_);
              launch_q4_linear_q8_prepped(lw.sh_down, d_q8_qx_tmp_, d_q8_xsc_tmp_, d_sh_out_, T, st_, false);
            }
          } else {
            launch_q4_shared_swiglu(d_sh_gu_, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr,
                                    T, 512, lw.sh_gu_contiguous, st_);
            run_linear(lw.sh_down, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr, d_sh_out_, T, use_pdl_lin);
          }
#if defined(YSKN_HIP_RDNA4)
          if (next_attn_tiled && lw.sh_gate != nullptr && d_sh_g_ != nullptr) {
            sh_gate_deferred = true;
          } else
#endif
          {
            launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, T, H_, st_);
          }
          if (pf_prof) g_pf_prof.mark_b(st_);
        }
      }
    }
  } else if (T == 1) {
    const bool fuse_sh_m1 = (lw.sh_gu.dtype == DT_NVFP4 && lw.sh_down.dtype == DT_NVFP4);
    launch_q4_moe_nvfp4_fused9(
        d_x_h_, d_eid_, d_ew_, fuse_sh_m1 ? d_sh_g_ : nullptr,
        lw.w13, lw.w13_sc, lw.w13_outer,
        lw.w2, lw.w2_sc, lw.w2_outer,
        fuse_sh_m1 ? &lw.sh_gu : nullptr, fuse_sh_m1 ? &lw.sh_down : nullptr,
        d_moe_act_h_, d_y_, 1, H_, 512, 8, st_);
    if (!fuse_sh_m1) {
      run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, 1, use_pdl_lin);
      launch_q4_shared_swiglu(d_sh_gu_, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr,
                              1, 512, lw.sh_gu_contiguous, st_);
      run_linear(lw.sh_down, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr, d_sh_out_, 1, use_pdl_lin);
      launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, 1, H_, st_);
    }
  } else {
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_ROUTED, st_);
    launch_q4_moe_nvfp4_turbo(
        d_x_, d_eid_, d_ew_,
        lw.w13, lw.w13_sc, lw.w13_outer,
        lw.w2, lw.w2_sc, lw.w2_outer,
        d_y_, T, H_, 512, 8, moe_turbo_ws_, st_, /*tc_planes=*/2, Q4MoeForcePath::AUTO);
    if (pf_prof) g_pf_prof.mark_b(st_);
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MOE_SHARED, st_);
    run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, T, use_pdl_lin);
    launch_q4_shared_swiglu(d_sh_gu_, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr,
                            T, 512, lw.sh_gu_contiguous, st_);
    run_linear(lw.sh_down, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr, d_sh_out_, T, use_pdl_lin);
    launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, T, H_, st_);
    if (pf_prof) g_pf_prof.mark_b(st_);
  }

  // 6. Zero-Barrier 4-CTA PDL MLP HC Combine + Next Layer Attn HC Norm (skipped if fused into LNORD MoE!)
  if (!mlp_hc_done) {
    if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_MLP_HC, st_);
    if (do_steer_ffn) {
      steer_.apply_ffn(lid, d_y_, T, st_);
    }
#if defined(YSKN_HIP_RDNA4)
    const bool next_fast = (next_Hn != nullptr && next_w_inj != nullptr && hc_pf_fast);
    const bool next_use_h = next_fast && hc_pf_hn_h;
    if (next_attn_tiled) {
      const auto& nlw = layers_[lid + 1];
      for (int t0 = 0; t0 < T; t0 += kHcSubT) {
        const int subT = std::min(kHcSubT, T - t0);
        float* H_sub = d_H_ + size_t(t0) * 8192;
        launch_q4_hc_combine_norm(
            H_sub, d_y_ + size_t(t0) * 2048, d_hc_inj_ + size_t(t0) * 4, next_norm,
            nullptr, nullptr, hn_qx_dst, hn_xsc_dst,
            subT, H_, hc_, eps_, st_, nullptr,
            next_w_inj, d_hc_inj_part4_, /*hn_fp8_out=*/true, d_hc_r_inv_,
            sh_gate_deferred ? (d_sh_out_ + size_t(t0) * 2048) : nullptr,
            sh_gate_deferred ? (d_sh_g_ + t0) : nullptr);
        launch_q4_hc_pre_prefill_hdirect_hip(
            nlw.attn_hc_down, nlw.attn_hc_up, H_sub, nlw.attn_hc_norm, d_hc_r_inv_,
            hn_qx_dst, hn_xsc_dst, d_hc_inj_part4_, d_qkvz_,
            d_x_ + size_t(t0) * 2048, nullptr, d_hc_inj_ + size_t(t0) * 4, subT, st_);
      }
      if (next_attn_hc_done_out) *next_attn_hc_done_out = true;
    } else {
      launch_q4_hc_combine_norm(d_H_, d_y_, d_hc_inj_, next_norm,
                                next_use_h ? nullptr : next_Hn,
                                next_use_h ? d_Hn_h_ : (next_Hn ? hn_h_dst : nullptr),
                                next_Hn ? hn_qx_dst : nullptr, next_Hn ? hn_xsc_dst : nullptr,
                                T, H_, hc_, eps_, st_, nullptr,
                                next_fast ? next_w_inj : nullptr,
                                next_fast ? d_hc_inj_part4_ : nullptr,
                                next_fast && next_hn_fp8);
    }
#else
    launch_q4_hc_combine_norm(d_H_, d_y_, d_hc_inj_, next_norm,
                              next_Hn, next_Hn ? hn_h_dst : nullptr,
                              next_Hn ? hn_qx_dst : nullptr, next_Hn ? hn_xsc_dst : nullptr,
                              T, H_, hc_, eps_, st_);
#endif
    if (pf_prof) g_pf_prof.mark_b(st_);
  }

  // DFlash2 Tap Mode 1: 4-stream mean hidden state at EXIT of layers [19, 23, 27, 31, 35]
  if (capture_dflash_tap && dflash_ && dflash_tap_mode_ == 1 && dflash_->is_tap_layer(lid)) {
    dflash_->capture_tap(lid, d_H_, T, 0);
  }

  if (out_chk && (lid == 0 || lid == 1 || lid == 2 || lid == 3 || lid == 19 || lid == 23 || lid == 27 || lid == 31 || lid == 35 || lid == 39)) {
    std::vector<float> h_last(8192);
    ck(cudaMemcpyAsync(h_last.data(), d_H_ + size_t(T - 1) * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToHost, st_), "chk copy");
    ck(cudaStreamSynchronize(st_), "chk sync");
    double ss = 0.0, sm = 0.0;
    for (float v : h_last) { ss += double(v) * v; sm += double(v); }
    LayerChecksum lc;
    lc.layer = lid;
    lc.rms = float(std::sqrt(ss / 8192.0));
    lc.sum = float(sm);
    for (int k = 0; k < 4; ++k) lc.head4[k] = h_last[k];
    out_chk->push_back(lc);
  }
}

void EngineQwen4::forward_tokens(int T, bool need_logits, std::vector<LayerChecksum>* out_chk,
                                 int sparse_gcap_override, bool verify_m8,
                                 const int32_t* d_mrope_pos3,
                                 const uint16_t* d_vis_bf16,
                                 const int32_t* d_vis_pos_idx, int n_vis_toks,
                                 bool lm_argmax_only,
                                 bool allow_sh_overlap,
                                 bool prefill_qsa) {
  if (loop_.on && T > loop_.max_tokens) {
    throw std::runtime_error("EngineQwen4::forward_tokens T=" + std::to_string(T) +
                             " exceeds loop_.max_tokens=" + std::to_string(loop_.max_tokens));
  }
#if !defined(YSKN_HIP_RDNA4)
  (void)lm_argmax_only;
#endif
  const int pmask = q4_get_pdl_mask();
  const bool use_pdl_hc = (T <= 8) && ((pmask & 1) != 0);
  const bool use_pdl_lin = (T == 1) && ((pmask & 8) != 0);
  const bool use_pdl_arg = (T == 1) && ((pmask & 32) != 0);
  const bool pf_prof = (T >= 64) && g_pf_prof.active;

  __half* hn_h_dst = (hc_is_nvfp4_ || hc_is_mxfp8_) ? d_Hn_h_ : nullptr;
  int32_t* hn_qx_dst = hc_is_q8_ ? d_Hn_qx_ : nullptr;
  float* hn_xsc_dst = hc_is_q8_ ? d_Hn_xsc_ : nullptr;

  // In M=8/M=16 verify mode: snapshot all QSA RotG4 ring slots (base + Extra Passes) inside verify_graph_ in 1 single kernel
  if (verify_m8 && n_qsa_total_ > 0) {
    launch_q4_qsa_rotg4_snap_all(d_qsa_metas_, d_pos0_, n_qsa_total_, st_, T);
  }

  if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_EMB_PLE, st_);
  if (!ple_is_mmap_) {
#if defined(YSKN_HIP_RDNA4)
    if (T == 1 || !allow_sh_overlap) {
      launch_q4_ple_hash_gather(ple_meta_, d_ids_, d_ple_ctx2_, d_ple_emb_, d_ple_emb_h_, T, st_,
                                /*update_ctx2=*/!verify_m8);
    } else
#endif
    {
      ck(cudaEventRecord(ev_ple_start_, st_), "rec ple_start");
      ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "wait ple_start");
      launch_q4_ple_hash_gather(ple_meta_, d_ids_, d_ple_ctx2_, d_ple_emb_, d_ple_emb_h_, T, st_ple_,
                                /*update_ctx2=*/!verify_m8);
      ck(cudaEventRecord(ev_ple_done_, st_ple_), "rec ple_done");
    }
  }

  launch_q4_embed_broadcast(embed_, d_ids_, d_H_, T, st_);
  if (n_vis_toks > 0 && d_vis_bf16 && d_vis_pos_idx) {
    launch_q4_embed_inject_vision(d_H_, d_vis_bf16, d_vis_pos_idx, n_vis_toks, H_, st_);
  }

  // Prepare indices if the last row needs them. Split attention selects per row.
  const bool sparse_now = q4_qsa_is_sparse(pos_ + T - 1);
  const int max_groups_cap = (sparse_gcap_override > 0) ? sparse_gcap_override : ((pos_ + T) / 4);

#if defined(YSKN_HIP_RDNA4)
  const bool hc_pf_fast = (L_ > 0 && T >= 128 && hc_is_q8_ && !loop_.on && d_Hn_qx_ != nullptr && d_Hn_xsc_ != nullptr);
  const bool hc_pf_hn_h = hc_pf_fast && (dflash_tap_mode_ != 5);
  const bool l0_fast =
      hc_pf_fast && layers_[0].attn_hc_down.dtype == DT_Q8_32 && layers_[0].attn_hc_up.dtype == DT_Q8_32 &&
      layers_[0].attn_hc_inj.dtype == DT_BF16 && layers_[0].attn_hc_inj.data != nullptr;
  const bool l0_use_h = l0_fast && hc_pf_hn_h;
  const bool l0_fp8 = l0_fast && q4_hc_fp8_ensure_ready(layers_[0].attn_hc_down, layers_[0].attn_hc_up, st_);
  const bool l0_skip_q8 =
      L_ > 0 && (!layers_[0].is_qsa ? (layers_[0].gdn_qkvz.dtype == DT_Q8_32 && layers_[0].gdn_qkvz.cols == H_ && layers_[0].gdn_qkvz.rows >= 1024)
                          : (layers_[0].qsa_split_qkv ? (layers_[0].qsa_qkv.dtype == DT_Q8_32 && layers_[0].qsa_qkv.cols == H_ && layers_[0].qsa_qkv.rows >= 1024)
                                                      : (layers_[0].qsa_qkv_idx.dtype == DT_Q8_32 && layers_[0].qsa_qkv_idx.cols == H_ && layers_[0].qsa_qkv_idx.rows >= 1024)));
  const bool l0_need_xh =
      L_ > 0 && (!layers_[0].is_qsa ? (layers_[0].gdn_qkvz.dtype == DT_NVFP4)
                          : (layers_[0].qsa_split_qkv ? (layers_[0].qsa_qkv.dtype == DT_NVFP4 || layers_[0].qsa_idx_qk.dtype == DT_NVFP4)
                                                      : (layers_[0].qsa_qkv_idx.dtype == DT_NVFP4)));
  bool attn_hc_pre_done = false;
  if (L_ == 0) {
    // 0-layer test fixture: skip layer 0 HC norm.
  } else if (T >= 512 && l0_use_h && l0_fp8 && !loop_.on && !layers_[0].has_ple && l0_skip_q8 && !l0_need_xh) {
    constexpr int kHcSubT = 512;
    for (int t0 = 0; t0 < T; t0 += kHcSubT) {
      const int subT = std::min(kHcSubT, T - t0);
      const float* H_sub = d_H_ + size_t(t0) * 8192;
      launch_q4_hc_norm(H_sub, layers_[0].attn_hc_norm, nullptr, nullptr,
                        hn_qx_dst, hn_xsc_dst, subT, H_, hc_, eps_, st_,
                        static_cast<const uint16_t*>(layers_[0].attn_hc_inj.data),
                        d_hc_inj_part4_, /*hn_fp8_out=*/true, d_hc_r_inv_);
      launch_q4_hc_pre_prefill_hdirect_hip(
          layers_[0].attn_hc_down, layers_[0].attn_hc_up, H_sub, layers_[0].attn_hc_norm, d_hc_r_inv_,
          hn_qx_dst, hn_xsc_dst, d_hc_inj_part4_, d_qkvz_,
          d_x_ + size_t(t0) * 2048, nullptr, d_hc_inj_ + size_t(t0) * 4, subT, st_);
    }
    attn_hc_pre_done = true;
  } else {
    launch_q4_hc_norm(d_H_, layers_[0].attn_hc_norm,
                      l0_use_h ? nullptr : d_Hn_,
                      l0_use_h ? d_Hn_h_ : hn_h_dst,
                      hn_qx_dst, hn_xsc_dst, T, H_, hc_, eps_, st_,
                      l0_fast ? static_cast<const uint16_t*>(layers_[0].attn_hc_inj.data) : nullptr,
                      l0_fast ? d_hc_inj_part4_ : nullptr,
                      l0_fp8);
  }
#else
  if (L_ > 0) {
    launch_q4_hc_norm(d_H_, layers_[0].attn_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, T, H_, hc_, eps_, st_);
  }
#endif
  if (pf_prof) g_pf_prof.mark_b(st_);

  if (!loop_.on) {
    for (int i = 0; i < L_; ++i) {
      const float* next_norm = nullptr;
      float* next_Hn = nullptr;
      const uint16_t* next_w_inj = nullptr;
      bool next_hn_fp8 = false;
      if (i + 1 < L_) {
        if (!layers_[i + 1].has_ple) {
          next_norm = layers_[i + 1].attn_hc_norm;
          next_Hn = d_Hn_;
#if defined(YSKN_HIP_RDNA4)
          if (hc_pf_fast && layers_[i + 1].attn_hc_down.dtype == DT_Q8_32 &&
              layers_[i + 1].attn_hc_up.dtype == DT_Q8_32 &&
              layers_[i + 1].attn_hc_inj.dtype == DT_BF16 && layers_[i + 1].attn_hc_inj.data != nullptr) {
            next_w_inj = static_cast<const uint16_t*>(layers_[i + 1].attn_hc_inj.data);
            next_hn_fp8 = q4_hc_fp8_ensure_ready(layers_[i + 1].attn_hc_down, layers_[i + 1].attn_hc_up, st_);
          }
#endif
        }
      } else {
        next_norm = final_hc_norm_;
        next_Hn = d_Hn_;
      }
#if defined(YSKN_HIP_RDNA4)
      bool next_attn_done = false;
      run_decoder_layer(i, nullptr, T, verify_m8, prefill_qsa, sparse_now, max_groups_cap,
                        use_pdl_hc, use_pdl_lin, pf_prof, /*capture_dflash_tap=*/true,
                        next_norm, next_Hn, d_mrope_pos3, out_chk, next_w_inj, next_hn_fp8,
                        allow_sh_overlap, attn_hc_pre_done, &next_attn_done);
      attn_hc_pre_done = next_attn_done;
#else
      run_decoder_layer(i, nullptr, T, verify_m8, prefill_qsa, sparse_now, max_groups_cap,
                        use_pdl_hc, use_pdl_lin, pf_prof, /*capture_dflash_tap=*/true,
                        next_norm, next_Hn, d_mrope_pos3, out_chk, next_w_inj, next_hn_fp8,
                        allow_sh_overlap);
#endif
    }
  } else {
    const int cs = loop_.cfg.core_start;
    const int ce = loop_.cfg.core_end;
    const int clen = ce - cs;
    const int n_extra = loop_.cfg.num_passes - 1;
    const size_t h_bytes = size_t(T) * size_t(hc_) * size_t(H_) * sizeof(float);
    const bool use_cd = (loop_.cfg.cd_omega != 0.0f);

    auto make_loop_next_norm = [&](const float* w1p) -> Q4LoopHcNextNormDesc {
      Q4LoopHcNextNormDesc d{};
      d.next_w1p = w1p;
      d.Hn_next = w1p ? d_Hn_ : nullptr;
      d.Hn_h_next = w1p ? hn_h_dst : nullptr;
      d.Hn_qx_next = w1p ? hn_qx_dst : nullptr;
      d.Hn_xsc_next = w1p ? hn_xsc_dst : nullptr;
      d.eps = eps_;
      return d;
    };

    // 1. Prelude L0..core_start-1 (includes L1 PLE, executed once)
    for (int i = 0; i < cs; ++i) {
      const float* next_norm = nullptr;
      float* next_Hn = nullptr;
      if (!layers_[i + 1].has_ple) {
        next_norm = layers_[i + 1].attn_hc_norm;
        next_Hn = d_Hn_;
      }
      run_decoder_layer(i, nullptr, T, verify_m8, prefill_qsa, sparse_now, max_groups_cap,
                        use_pdl_hc, use_pdl_lin, pf_prof, /*capture_dflash_tap=*/true,
                        next_norm, next_Hn, d_mrope_pos3, out_chk);
    }
    ck(cudaMemcpyAsync(loop_.anchor, d_H_, h_bytes, cudaMemcpyDeviceToDevice, st_), "loop copy anchor");

    // 2. Core Pass 0: core_start..core_end-1 (base slots; DFlash2 tap deferred to final pass)
    for (int i = cs; i < ce; ++i) {
      const float* next_norm = nullptr;
      float* next_Hn = nullptr;
      if (i + 1 < ce) {
        next_norm = layers_[i + 1].attn_hc_norm;
        next_Hn = d_Hn_;
      }
      run_decoder_layer(i, nullptr, T, verify_m8, prefill_qsa, sparse_now, max_groups_cap,
                        use_pdl_hc, use_pdl_lin, pf_prof, /*capture_dflash_tap=*/false,
                        next_norm, next_Hn, d_mrope_pos3, nullptr);
    }
    ck(cudaMemcpyAsync(loop_.m_prev, d_H_, h_bytes, cudaMemcpyDeviceToDevice, st_), "loop copy m_prev p0");
    if (use_cd && loop_.cfg.cd_ref_first) {
      ck(cudaMemcpyAsync(loop_.m0, d_H_, h_bytes, cudaMemcpyDeviceToDevice, st_), "loop copy m0");
    }

    // 3. Extra Passes e = 0..T-2 (independent GDN & QSA slots, shared weights)
    for (int e = 0; e < n_extra; ++e) {
      const bool is_last_pass = (e == n_extra - 1);
      // Disjoint dead engine scratch buffers d_qkvz_ & d_qsa_in_ -> zero aliasing with d_Hn_ and 0 B extra VRAM
      const Q4LoopHcNextNormDesc ws_nn =
          (!loop_.has_mixer(cs)) ? make_loop_next_norm(layers_[cs].attn_hc_norm) : Q4LoopHcNextNormDesc{};
      launch_q4_loop_workspace_entry(
          loop_.anchor, loop_.m_prev, loop_.ws, e,
          loop_.cfg.s_hat_rms_match, loop_.cfg.delta_rms_match, eps_,
          d_H_, d_qkvz_, d_qsa_in_, loop_.ws_stats, loop_.ws_mid,
          ws_nn.next_w1p ? &ws_nn : nullptr, T, st_);

      for (int j = 0; j < clen; ++j) {
        const int lid = cs + j;
        if (const Q4LoopCrossMixer* mx = loop_.mixer_for(lid)) {
          const Q4LoopHcNextNormDesc mx_nn = make_loop_next_norm(layers_[lid].attn_hc_norm);
          launch_q4_loop_cross_mixer(
              d_H_, loop_.m_prev, *mx, e,
              loop_.cfg.delta_rms_match, eps_,
              d_qkvz_, loop_.ws_mid, &mx_nn, T, st_);
        }

        const float* next_norm = nullptr;
        float* next_Hn = nullptr;
        if (j + 1 < clen) {
          if (!loop_.has_mixer(lid + 1)) {
            next_norm = layers_[lid + 1].attn_hc_norm;
            next_Hn = d_Hn_;
          }
        } else if (is_last_pass && !use_cd) {
          if (ce < L_) {
            if (!layers_[ce].has_ple) {
              next_norm = layers_[ce].attn_hc_norm;
              next_Hn = d_Hn_;
            }
          } else {
            next_norm = final_hc_norm_;
            next_Hn = d_Hn_;
          }
        }

        run_decoder_layer(lid, &loop_slots_[size_t(e)][size_t(j)],
                          T, verify_m8, prefill_qsa, sparse_now, max_groups_cap,
                          use_pdl_hc, use_pdl_lin, pf_prof,
                          /*capture_dflash_tap=*/is_last_pass,
                          next_norm, next_Hn, d_mrope_pos3,
                          is_last_pass ? out_chk : nullptr);
      }

      if (!is_last_pass) {
        ck(cudaMemcpyAsync(loop_.m_prev, d_H_, h_bytes, cudaMemcpyDeviceToDevice, st_), "loop copy m_prev");
      }
    }

    // 4. <think> state tracking + optional LoopCD-Hidden
    launch_q4_loop_think_mask(
        d_ids_, T, /*commit_now=*/!verify_m8,
        loop_.cfg.think_start_id, loop_.cfg.think_end_id,
        loop_.d_think_state, loop_.d_row_think_mask, st_);
    if (use_cd) {
      const float* m_ref = loop_.cfg.cd_ref_first ? loop_.m0 : loop_.m_prev;
      const int32_t* row_mask = loop_.cfg.cd_think_only ? loop_.d_row_think_mask : nullptr;
      launch_q4_loop_cd_hidden(
          d_H_, m_ref, loop_.cfg.cd_omega,
          loop_.cfg.cd_rms_match, loop_.cfg.cd_per_stream,
          loop_.cfg.cd_outlier_thresh, eps_,
          row_mask, T, st_);
      const float* coda_norm = (ce < L_) ? (!layers_[ce].has_ple ? layers_[ce].attn_hc_norm : nullptr) : final_hc_norm_;
      if (coda_norm) {
        launch_q4_hc_norm(d_H_, coda_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, T, H_, hc_, eps_, st_);
      }
    }

    // 5. Coda core_end..L_-1 (base slots, DFlash2 tap enabled)
    for (int i = ce; i < L_; ++i) {
      const float* next_norm = nullptr;
      float* next_Hn = nullptr;
      if (i + 1 < L_) {
        if (!layers_[i + 1].has_ple) {
          next_norm = layers_[i + 1].attn_hc_norm;
          next_Hn = d_Hn_;
        }
      } else {
        next_norm = final_hc_norm_;
        next_Hn = d_Hn_;
      }
      run_decoder_layer(i, nullptr, T, verify_m8, prefill_qsa, sparse_now, max_groups_cap,
                        use_pdl_hc, use_pdl_lin, pf_prof, /*capture_dflash_tap=*/true,
                        next_norm, next_Hn, d_mrope_pos3, out_chk);
    }
  }

  if (need_logits) {
    if (verify_m8) {
      // Batch-8 final HC + 1020-CTA Fused M=8 Tensor Core LM Head + Per-Token Argmax!
      // Skip 7.95 MB d_logits_8_ DRAM writes (get_logits() lazily computes 1-row logits from d_x_ if requested!).
      run_hc_pre(final_hc_down_, nullptr, final_hc_up_,
                 d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_,
                 d_x_, d_x_h_, nullptr, T, use_pdl_hc, false, nullptr, false, false, /*verify_mode=*/true);
      if (lm_head_.dtype == DT_NVFP4) {
        launch_q4_lm_head_tc_m8_argmax(lm_head_, d_x_, d_x_h_, nullptr, nullptr,
                                       nullptr, d_arg_val_, d_arg_idx_, d_ver_toks_out_, T, st_);
      } else if (lm_head_.dtype == DT_Q8_32) {
#if defined(YSKN_HIP_RDNA4)
        if (head_screen_.ready() && T <= head_screen_.max_M) {
          ck(q4_lm_head_argmax_q8_screen_mN_hip(
                 dt_ws_, head_screen_, as_q8_view(lm_head_), d_x_,
                 d_arg_val_, d_arg_idx_, d_ver_toks_out_, T, st_),
             "lmhead_q8_screen_mN");
        } else
#endif
        {
          ck(q4_dense_quant_q8(d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, H_, (pmask & 32) != 0, st_), "quant_q8_lm8");
          launch_q4_lm_head_tc_m8_argmax(lm_head_, d_x_, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp,
                                         nullptr, d_arg_val_, d_arg_idx_, d_ver_toks_out_, T, st_);
        }
      } else if (lm_head_.dtype == DT_LNORD_K8) {
        ck(q4_lm_head_argmax_lnord_k8_m8(dt_ws_, as_lnord_view(lm_head_), d_x_,
                                         nullptr, d_arg_val_, d_arg_idx_, d_ver_toks_out_, T, st_), "lmhead_lnord_m8");
      } else {
        run_linear(lm_head_, d_x_, d_x_h_, d_logits_8_, T, /*use_pdl=*/false);
        launch_q4_argmax_batch(d_logits_8_, V_, T, d_arg_val_, d_arg_idx_, d_ver_toks_out_, st_);
      }
    } else {
      if (pf_prof) g_pf_prof.mark_a(PrefillProf::P_LOGITS, st_);
      const float* hn_last = d_Hn_ + size_t(T - 1) * 8192;
      const __half* hn_h_last = d_Hn_h_ + size_t(T - 1) * 8192;
      const int32_t* hn_qx_last = d_Hn_qx_ + size_t(T - 1) * 2048;
      const float* hn_xsc_last = d_Hn_xsc_ + size_t(T - 1) * 256;
      run_hc_pre(final_hc_down_, nullptr, final_hc_up_,
                 hn_last, hn_h_last, hn_qx_last, hn_xsc_last,
                 d_x_, d_x_h_, nullptr, 1, use_pdl_hc);
      if (lm_head_.dtype == DT_NVFP4) {
        ck(q4_lm_head_argmax_nvfp4(dt_ws_, as_nvfp4_view(lm_head_), d_x_h_, d_tok_out_, nullptr, d_logits_, use_pdl_arg, st_), "lmhead_nvfp4");
      } else if (lm_head_.dtype == DT_Q8_32) {
#if defined(YSKN_HIP_RDNA4)
        if (lm_argmax_only && head_screen_.ready()) {
          ck(q4_lm_head_argmax_q8_screen_m1_hip(dt_ws_, head_screen_, as_q8_view(lm_head_),
                                                d_x_, d_tok_out_, nullptr, st_), "lmhead_q8_screen");
        } else
#endif
        {
          ck(q4_lm_head_argmax_q8(dt_ws_, as_q8_view(lm_head_), d_x_, d_tok_out_, nullptr, d_logits_, use_pdl_arg, st_), "lmhead_q8");
        }
      } else if (lm_head_.dtype == DT_LNORD_K8) {
        ck(q4_lm_head_argmax_lnord_k8(dt_ws_, as_lnord_view(lm_head_), d_x_, d_tok_out_, nullptr, d_logits_, use_pdl_arg, st_), "lmhead_lnord");
      } else {
        run_linear(lm_head_, d_x_, d_x_h_, d_logits_, 1, use_pdl_lin);
        launch_q4_argmax(d_logits_, V_, d_arg_val_, d_arg_idx_, d_tok_out_, st_);
      }
      if (pf_prof) g_pf_prof.mark_b(st_);
    }
  }
}

void EngineQwen4::prefill_pointer(const int32_t* ids, int n_tokens, const int32_t* spans, int n_spans,
                                  float* out, int out_floats) {
  if (spans[0] < 0 || spans[1] <= spans[0] || spans[1] > n_tokens)
    throw std::invalid_argument("Invalid Clef source span");
  const int fields = n_spans - 1;
  const int width = spans[1] - spans[0];
  if (width * fields > 32768)
    throw std::invalid_argument("Clef source tokens times fields exceeds 32768");
  for (int i = 1; i < n_spans; ++i) {
    const int begin = spans[2 * i], end = spans[2 * i + 1];
    if (begin < spans[2 * i - 1] || end > n_tokens || end <= begin || end - begin != 4)
      throw std::invalid_argument("Expected ordered four-token Clef queries after the source");
  }
  const int count = 160 * fields * 4 * width;
  if (out_floats < count) throw std::invalid_argument("Clef pointer output buffer too small");
  if (L_ != 40 || n_qsa_base_ != 10)
    throw std::invalid_argument("Clef requires ten full-attention layers in a 40-layer model");
  for (int lid = 3; lid < L_; lid += 4) {
    if (!layers_[lid].is_qsa) throw std::invalid_argument("Clef requires full attention at layers 3,7,...,39");
  }

  PointerCapture cap{spans, fields, pos_, nullptr};
  const size_t bytes = size_t(count) * sizeof(float);
  ck(cudaMalloc(&cap.scores, bytes), "Clef pointer allocation");
  struct Release {
    const PointerCapture*& active;
    ~Release() {
      cudaFree(active->scores);
      active = nullptr;
    }
  };
  pointer_capture_ = &cap;
  Release release{pointer_capture_};
  prefill(std::vector<int32_t>(ids, ids + n_tokens));
  ck(cudaMemcpy(out, cap.scores, bytes, cudaMemcpyDeviceToHost), "Clef pointer readback");
  if (!std::all_of(out, out + count, [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("Nonfinite Clef pointer scores");
}

int32_t EngineQwen4::prefill(const std::vector<int32_t>& ids, std::vector<LayerChecksum>* out_chk,
                             float* out_hidden) {
  const int N = static_cast<int>(ids.size());
  if (N < 0 || N > kv_limit_ - pos_) {
    throw std::runtime_error("EngineQwen4::prefill exceeds max_ctx");
  }
  if (rope_delta_ == 0 && pos_ > 0 && N > 0) {
    // Capture pre-turn boundary before appending Turn K tokens without altering chunk boundaries.
    capture_prompt_boundary_checkpoint();
  }
  return prefill_internal(ids.data(), N, out_chk, /*capture_prompt_ckpt=*/(rope_delta_ == 0), out_hidden);
}

int32_t EngineQwen4::prefill_internal(const int32_t* ids, int N, std::vector<LayerChecksum>* out_chk,
                                      bool capture_prompt_ckpt, float* out_hidden,
                                      bool compute_logits) {
  if (N <= 0 || !ids) {
    throw std::invalid_argument("EngineQwen4::prefill invalid ids");
  }
  if (N > kv_limit_ - pos_) {
    throw std::runtime_error("EngineQwen4::prefill exceeds max_ctx");
  }
  reserve_kv(pos_ + N);
  frontier_logits_.invalidate();
  const bool do_pf_prof = (N >= 512) && PrefillProf::enabled();
  if (do_pf_prof) g_pf_prof.begin();
#if defined(YSKN_HIP_RDNA4)
  const int idx_chunk_cap = kTmax;
#else
  // The indexer scores in slices of idx_score_rows_ (see launch_q4_qsa_index_select), so long contexts no longer
  // need 64-token prefill chunks to keep the score scratch small.
  const int idx_chunk_cap = kTmax;
#endif
  const int loop_chunk_cap = loop_.on ? loop_.max_tokens : kTmax;
  const bool align_tail = yskn_q4::align_prefill_tail();
  const int pos_end = pos_ + N;
  const int dfl_keep_start = std::max(0, pos_end - Q4DFlash2::kWin);
  auto check_prefill_cancel = [&]() {
    if (cancel_token_.is_cancelled()) {
      (void)cudaStreamSynchronize(st_);
      if (st_ple_) (void)cudaStreamSynchronize(st_ple_);
      ple_stage_busy_ = false;
      if (do_pf_prof) g_pf_prof.abort();
      throw std::runtime_error("EngineQwen4::prefill cancelled");
    }
  };
  int off = 0;
  int appended_off = 0;
#if defined(YSKN_HIP_RDNA4)
  int pf_chunk_idx = 0;
#else
  const bool pipeline_ple = ple_is_mmap_ && ple_pipeline_;
  float* const ple_f32[2] = {h_ple_stage_f32_, h_ple_stage_next_f32_};
  uint16_t* const ple_h[2] = {h_ple_stage_h_, h_ple_stage_next_h_};
  int ple_slot = 0;
  int ple_ready_off = -1, ple_ready_T = 0;
  int32_t ple_ready_ctx2 = 0, ple_ready_ctx1 = 0;
  auto ple_chunk_T = [&](int chunk_pos, int chunk_off) {
    const int chunk_cap = q4_qsa_is_sparse(chunk_pos + kTmax - 1) ? idx_chunk_cap : kTmax;
    return yskn_q4::prefill_chunk_rows(N - chunk_off, std::min(chunk_cap, loop_chunk_cap), align_tail);
  };
  auto prepare_ple = [&](int chunk_off, int chunk_T) {
    build_ple_host(ids + chunk_off, chunk_T, ple_ctx2_h_[0], ple_ctx2_h_[1],
                   ple_f32[ple_slot], ple_h[ple_slot]);
    ple_ready_off = chunk_off;
    ple_ready_T = chunk_T;
    ple_ready_ctx2 = ple_ctx2_h_[0];
    ple_ready_ctx1 = ple_ctx2_h_[1];
  };
  if (pipeline_ple && N > 0) {
    check_prefill_cancel();
    // A may still be the source of a previous decode/verify staging upload.
    if (ple_stage_busy_) {
      ck(cudaEventSynchronize(ev_ple_stage_done_), "ple stage sync");
      ple_stage_busy_ = false;
    }
    prepare_ple(0, ple_chunk_T(pos_, 0));
  }
#endif
  while (off < N) {
    check_prefill_cancel();
#if defined(YSKN_HIP_RDNA4)
    // Dense prefix uses 1024-token chunks;
    // sparse long-context chunks (pos >= 2048) use kTmax=2048 to halve MoE weight bandwidth
    int cap = (pos_ < 2048) ? std::min(1024, kTmax) : idx_chunk_cap;
#else
    int cap = q4_qsa_is_sparse(pos_ + kTmax - 1) ? idx_chunk_cap : kTmax;
#endif
    cap = std::min(cap, loop_chunk_cap);
    const int T = yskn_q4::prefill_chunk_rows(N - off, cap, align_tail);
    const bool is_last = (off + T == N);
    ck(cudaMemcpyAsync(d_ids_, ids + off, T * sizeof(int32_t), cudaMemcpyHostToDevice, st_), "prefill ids");
#if defined(YSKN_HIP_RDNA4)
    if (!ple_is_mmap_) {
      Q4DFlash2::set_int_async(d_pos0_, pos_, st_);
    } else
#endif
    {
      ck(cudaMemcpyAsync(d_pos0_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "prefill pos0");
    }
#if !defined(YSKN_HIP_RDNA4)
    if (pipeline_ple) {
      // Recheck the actual chunk after cancellation/checkpoint handling. A stale
      // prediction is discarded, not partially reused, even if its T matches.
      if (ple_ready_off != off || ple_ready_T != T ||
          ple_ready_ctx2 != ple_ctx2_h_[0] || ple_ready_ctx1 != ple_ctx2_h_[1]) {
        prepare_ple(off, T);
      }
      upload_ple_host_async(T, ple_f32[ple_slot], ple_h[ple_slot]);
    } else
#endif
    if (ple_is_mmap_) stage_ple_mmap_async(ids + off, T);
    forward_tokens(T, is_last && compute_logits, is_last ? out_chk : nullptr, -1, false,
                   nullptr, nullptr, nullptr, 0, false, true, /*prefill_qsa=*/true);
    ck(cudaGetLastError(), "prefill forward_tokens");
    if (out_hidden) {
      // The normal last-token logits path already collapsed the last row into
      // d_x_. Save it before reusing that scratch for the other final HC rows.
      const bool collapsed_last = (is_last && compute_logits);
      const int rows = collapsed_last ? (T - 1) : T;
      if (collapsed_last) {
        ck(cudaMemcpyAsync(out_hidden + size_t(off + rows) * H_, d_x_, H_ * sizeof(float),
                           cudaMemcpyDeviceToHost, st_), "Clef final hidden row");
      }
      if (rows > 0) {
        run_hc_pre(final_hc_down_, nullptr, final_hc_up_, d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_,
                   d_x_, d_x_h_, nullptr, rows, /*use_pdl=*/false);
        ck(cudaMemcpyAsync(out_hidden + size_t(off) * H_, d_x_, size_t(rows) * H_ * sizeof(float),
                           cudaMemcpyDeviceToHost, st_), "Clef hidden rows");
      }
    }
    if (dflash_) {
      if (pos_ + T <= dfl_keep_start) {
        // Circular DFlash2 KV ring (kWin=2048): later chunks in this prefill completely overwrite these slots!
        dflash_->set_kv_pos(pos_ + T);
      } else {
        if (do_pf_prof) g_pf_prof.mark_a(PrefillProf::P_DFLASH_KV, st_);
        dflash_->commit_kv(T, pos_, /*use_graph=*/false);
        if (do_pf_prof) g_pf_prof.mark_b(st_);
      }
    }
    if (T >= 2) {
      ple_ctx2_h_[0] = ids[off + T - 2];
      ple_ctx2_h_[1] = ids[off + T - 1];
    } else if (T == 1) {
      ple_ctx2_h_[0] = ple_ctx2_h_[1];
      ple_ctx2_h_[1] = ids[off];
    }
    pos_ += T;
    off += T;
    if (!is_last) {
#if !defined(YSKN_HIP_RDNA4)
      if (pipeline_ple) {
        // GPU is executing the current chunk. Build only into the other pair:
        // its previous H2D (two chunks ago) completed at the preceding chunk
        // sync. The current pair is reusable only AFTER the sync below.
        ple_slot ^= 1;
        // The unmodified context update above is also correct for T==1 and
        // continuation at pos_>0; never read ids[off-2] across the prompt start.
        prepare_ple(off, ple_chunk_T(pos_, off));
      }
#endif
#if defined(YSKN_HIP_RDNA4)
      if (!ple_is_mmap_) {
        // 1-chunk-behind pipelining: keep next chunk queued without draining GPU, still cancel-responsive
        const int slot = pf_chunk_idx & 1;
        ck(cudaEventRecord(ev_pf_chunk_[slot], st_), "rec pf_chunk");
        if (pf_chunk_idx >= 1) {
          ck(cudaEventSynchronize(ev_pf_chunk_[1 - slot]), "sync pf_chunk_prev");
        }
        ++pf_chunk_idx;
        check_prefill_cancel();
      } else
#endif
      {
        // Wait for this chunk before queuing the next so mid-prefill cancel aborts promptly at chunk boundaries
        // and never leaves in-flight host-memory DMA referencing `ids` if cancelled.
        ck(cudaStreamSynchronize(st_), "prefill chunk sync");
        ple_stage_busy_ = false;
        check_prefill_cancel();
      }
      if (capture_prompt_ckpt && (N - off) <= cap) {
        ck(cudaStreamSynchronize(st_), "prefill penultimate ckpt sync");
        ple_stage_busy_ = false;
        hybrid_.append_tokens(ids + appended_off, off - appended_off);
        append_committed_tokens(ids + appended_off, off - appended_off);
        appended_off = off;
        capture_prompt_boundary_checkpoint();
      }
    }
  }
  int32_t next_tok = 0;
  if (compute_logits) {
    ck(cudaMemcpyAsync(&next_tok, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "prefill tok_out");
  }
  // Overlap CPU N-gram index build behind GPU completion of final prefill chunk (0 ms TTFT overhead, zero chunk jitter!)
  if (appended_off < N) {
    hybrid_.append_tokens(ids + appended_off, N - appended_off);
    append_committed_tokens(ids + appended_off, N - appended_off);
  }
  ck(cudaStreamSynchronize(st_), "prefill sync");
  ple_stage_busy_ = false;
  check_prefill_cancel();
  if (compute_logits) {
    frontier_logits_.publish(pos_);
    next_tok = resolve_unmasked_greedy_last_tok(next_tok);
  }
  if (do_pf_prof) g_pf_prof.finish_and_print(N, st_);
  if (capture_prompt_ckpt) {
    capture_prompt_boundary_checkpoint();
  }
  return next_tok;
}

int32_t EngineQwen4::prefill_multimodal(
    const std::vector<int32_t>& ids,
    const uint16_t* vis_embeds_bf16, int n_vis_toks,
    const std::vector<GridTHW>& image_grids,
    const std::vector<GridTHW>& video_grids,
    std::vector<LayerChecksum>* out_chk) {
  if (n_vis_toks == 0 && image_grids.empty() && video_grids.empty()) {
    return prefill(ids, out_chk);
  }
  const int N = int(ids.size());
  if (N <= 0) throw std::runtime_error("EngineQwen4::prefill_multimodal empty ids");
  if (N > kv_limit_ - pos_) {
    throw std::runtime_error("EngineQwen4::prefill_multimodal exceeds max_ctx");
  }
  if (n_vis_toks > 0 && !vis_embeds_bf16) {
    throw std::runtime_error("EngineQwen4::prefill_multimodal vis_embeds_bf16 is null");
  }

  std::vector<int64_t> ids64(N);
  int n_placeholders = 0;
  for (int i = 0; i < N; ++i) {
    ids64[i] = static_cast<int64_t>(ids[i]);
    if (ids64[i] == kVisImageTokenId || ids64[i] == kVisVideoTokenId) {
      ++n_placeholders;
    }
  }
  if (n_placeholders != n_vis_toks) {
    throw std::runtime_error("EngineQwen4::prefill_multimodal placeholder count (" +
                             std::to_string(n_placeholders) + ") != n_vis_toks (" +
                             std::to_string(n_vis_toks) + ")");
  }

  const MRoPEPositions mrope = compute_mrope_position_ids(ids64, image_grids, video_grids);
  reserve_kv(pos_ + N);
  const int base_rope = pos_ + rope_delta_;

  struct TempMmBufs {
    cudaStream_t st = nullptr;
    int32_t* d_mrope = nullptr;
    uint16_t* d_vis = nullptr;
    int32_t* d_vpos = nullptr;
    ~TempMmBufs() {
      if (st) cudaStreamSynchronize(st);
      if (d_vpos) cudaFree(d_vpos);
      if (d_vis) cudaFree(d_vis);
      if (d_mrope) cudaFree(d_mrope);
    }
  } tmp{st_, nullptr, nullptr, nullptr};

  const int loop_chunk_cap = loop_.on ? loop_.max_tokens : kTmax;
  const bool align_tail = yskn_q4::align_prefill_tail();
  const int chunk_max = std::min(N, loop_chunk_cap);
  ck(cudaMalloc(&tmp.d_mrope, size_t(3) * chunk_max * sizeof(int32_t)), "mm d_mrope");
  if (n_vis_toks > 0) {
    const int vis_cap = std::min(n_vis_toks, chunk_max);
    ck(cudaMalloc(&tmp.d_vis, size_t(vis_cap) * H_ * sizeof(uint16_t)), "mm d_vis");
    ck(cudaMalloc(&tmp.d_vpos, size_t(vis_cap) * sizeof(int32_t)), "mm d_vpos");
  }

  std::vector<int32_t> h_mrope3(size_t(3) * chunk_max);
  std::vector<int32_t> h_vpos;
  h_vpos.reserve(chunk_max);

#if defined(YSKN_HIP_RDNA4)
  const int idx_chunk_cap = kTmax;
#else
  // The indexer scores in slices of idx_score_rows_ (see launch_q4_qsa_index_select), so long contexts no longer
  // need 64-token prefill chunks to keep the score scratch small.
  const int idx_chunk_cap = kTmax;
#endif
  auto check_mm_cancel = [&]() {
    if (cancel_token_.is_cancelled()) {
      (void)cudaStreamSynchronize(st_);
      if (st_ple_) (void)cudaStreamSynchronize(st_ple_);
      ple_stage_busy_ = false;
      throw std::runtime_error("EngineQwen4::prefill_multimodal cancelled");
    }
  };
  int off = 0;
  int vis_cursor = 0;
  frontier_logits_.invalidate();
  while (off < N) {
    check_mm_cancel();
    int cap = q4_qsa_is_sparse(pos_ + kTmax - 1) ? idx_chunk_cap : kTmax;
    cap = std::min(cap, loop_chunk_cap);
    const int T = yskn_q4::prefill_chunk_rows(N - off, cap, align_tail);
    const bool is_last = (off + T == N);

    h_vpos.clear();
    for (int t = 0; t < T; ++t) {
      h_mrope3[t]         = base_rope + static_cast<int32_t>(mrope.pos_t[off + t]);
      h_mrope3[T + t]     = base_rope + static_cast<int32_t>(mrope.pos_h[off + t]);
      h_mrope3[2 * T + t] = base_rope + static_cast<int32_t>(mrope.pos_w[off + t]);
      if (ids64[off + t] == kVisImageTokenId || ids64[off + t] == kVisVideoTokenId) {
        h_vpos.push_back(t);
      }
    }
    const int n_vis_chunk = static_cast<int>(h_vpos.size());

    ck(cudaMemcpyAsync(d_ids_, ids.data() + off, size_t(T) * sizeof(int32_t), cudaMemcpyHostToDevice, st_), "mm ids");
    ck(cudaMemcpyAsync(d_pos0_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "mm pos0");
    if (ple_is_mmap_) stage_ple_mmap_async(ids.data() + off, T);
    ck(cudaMemcpyAsync(tmp.d_mrope, h_mrope3.data(), size_t(3) * T * sizeof(int32_t), cudaMemcpyHostToDevice, st_), "mm mrope");
    if (n_vis_chunk > 0) {
      ck(cudaMemcpyAsync(tmp.d_vis, vis_embeds_bf16 + size_t(vis_cursor) * H_,
                         size_t(n_vis_chunk) * H_ * sizeof(uint16_t), cudaMemcpyHostToDevice, st_), "mm vis");
      ck(cudaMemcpyAsync(tmp.d_vpos, h_vpos.data(), size_t(n_vis_chunk) * sizeof(int32_t),
                         cudaMemcpyHostToDevice, st_), "mm vpos");
    }

    forward_tokens(T, is_last, is_last ? out_chk : nullptr, -1, false,
                   tmp.d_mrope, n_vis_chunk > 0 ? tmp.d_vis : nullptr,
                   n_vis_chunk > 0 ? tmp.d_vpos : nullptr, n_vis_chunk, false, true, /*prefill_qsa=*/true);
    if (dflash_) {
      dflash_->commit_kv(T, pos_, /*use_graph=*/false);
    }
    if (T >= 2) {
      ple_ctx2_h_[0] = ids[off + T - 2];
      ple_ctx2_h_[1] = ids[off + T - 1];
    } else if (T == 1) {
      ple_ctx2_h_[0] = ple_ctx2_h_[1];
      ple_ctx2_h_[1] = ids[off];
    }
    pos_ += T;
    vis_cursor += n_vis_chunk;
    off += T;
    if (!is_last) {
      ck(cudaStreamSynchronize(st_), "mm prefill chunk sync");
      ple_stage_busy_ = false;
      check_mm_cancel();
    }
  }

  rope_delta_ += static_cast<int>(mrope.mrope_position_delta);

  int32_t next_tok = 0;
  ck(cudaMemcpyAsync(&next_tok, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "mm tok_out");
  hybrid_.append_tokens(ids.data(), N);
  ck(cudaStreamSynchronize(st_), "mm sync");
  ple_stage_busy_ = false;
  check_mm_cancel();
  invalidate_checkpoints();
  reset_token_history(pos_);
  frontier_logits_.publish(pos_);
  next_tok = resolve_unmasked_greedy_last_tok(next_tok);
  return next_tok;
}

int32_t EngineQwen4::decode_one(int32_t tok_id, bool use_graph, bool update_draft) {
  if (pos_ + 1 > kv_limit_) {
    throw std::runtime_error("EngineQwen4::decode_one exceeds max_ctx");
  }
  reserve_kv(pos_ + 1);
  maybe_capture_rolling_checkpoint();
  frontier_logits_.invalidate();
  const bool sparse_now = q4_qsa_is_sparse(pos_);
  const int cur_groups = (pos_ + 1) / 4;
  const int max_groups_alloc = (max_ctx_ + 3) / 4;
  const int need_gcap = sparse_now ? std::min(max_groups_alloc, ((cur_groups + 4095) / 4096) * 4096) : 0;

  ck(cudaMemcpyAsync(d_ids_, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "dec id");
  ck(cudaMemcpyAsync(d_pos0_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "dec pos0");
  if (ple_is_mmap_) stage_ple_mmap_async(&tok_id, 1);

  const bool eff_graph = use_graph && graph_allowed_;
  if (eff_graph) {
    if (!decode_graph_ || graph_sparse_ != sparse_now || (sparse_now && need_gcap > graph_gcap_) ||
        graph_rope_delta_ != rope_delta_) {
      if (decode_graph_) { cudaGraphExecDestroy(decode_graph_); decode_graph_ = nullptr; }
      Q4GraphCaptureGuard cg(st_);
      cg.begin(cudaStreamCaptureModeRelaxed, "beginCapture");
      forward_tokens(1, true, nullptr, need_gcap, false, nullptr, nullptr, nullptr, 0, /*lm_argmax_only=*/true);
      cg.end_and_instantiate(&decode_graph_, "endCapture", "graphInstantiate");
      graph_sparse_ = sparse_now;
      graph_gcap_ = need_gcap;
      graph_rope_delta_ = rope_delta_;
    }
    ck(cudaGraphLaunch(decode_graph_, st_), "graphLaunch");
  } else {
    forward_tokens(1, true, nullptr, need_gcap, false, nullptr, nullptr, nullptr, 0, /*lm_argmax_only=*/true);
    ck(cudaGetLastError(), "decode_one forward_tokens");
  }
  if (dflash_ && update_draft) {
    dflash_->commit_kv(1, pos_, eff_graph);
  }
  ple_ctx2_h_[0] = ple_ctx2_h_[1];
  ple_ctx2_h_[1] = tok_id;
  hybrid_.append_token(tok_id);
  append_committed_tokens(&tok_id, 1);
  pos_ += 1;
  int32_t next_tok = 0;
  ck(cudaMemcpyAsync(&next_tok, d_tok_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "dec tok_out");
  ck(cudaStreamSynchronize(st_), "dec sync");
  ple_stage_busy_ = false;
  int logits_slot = -1;
#if defined(YSKN_HIP_RDNA4)
  if (lm_head_.dtype == DT_Q8_32 && head_screen_.ready()) {
    logits_slot = 0;
  }
#endif
  frontier_logits_.publish(pos_, logits_slot);
  return resolve_unmasked_greedy_last_tok(next_tok);
}

SpecRoundResult EngineQwen4::decode_speculative_round(
    int32_t frontier_tok, int max_draft,
    const int32_t* stop_ids, int n_stop_ids,
    int32_t* out_tokens, int max_out, bool use_graph) {
  SpecRoundResult res{};
  auto is_stop = [&](int32_t id) -> bool {
    for (int i = 0; i < n_stop_ids; ++i) {
      if (stop_ids[i] == id) return true;
    }
    return false;
  };

  const bool eff_graph = use_graph && graph_allowed_;
  if (!dflash_ || max_draft <= 0 || max_out <= 1 || pos_ + 8 > kv_limit_) {
    int32_t nxt = decode_one(frontier_tok, eff_graph, true);
    if (samp_cfg_.stochastic()) {
      materialize_logits();
      ensure_spec_sampling_host_buf();
      ck(cudaMemcpyAsync(h_spec_logits_, d_logits_, size_t(V_) * sizeof(float),
                         cudaMemcpyDeviceToHost, st_), "spec fallback logits d2h");
      ck(cudaStreamSynchronize(st_), "spec fallback logits sync");
      apply_suppress_host(h_spec_logits_);
      nxt = q4_sample_from_logits(h_spec_logits_, V_, samp_cfg_, rng_, spec_dist_scratch_);
      if (suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_ &&
          (nxt < 0 || nxt >= V_ || suppress_mask_[static_cast<size_t>(nxt)])) {
        nxt = argmax_unmasked_host(h_spec_logits_);
      }
    }
    if (out_tokens && max_out > 0) out_tokens[0] = nxt;
    res.n_tokens = 1;
    res.n_drafted = 0;
    res.n_accepted = 0;
    res.stopped = is_stop(nxt);
    return res;
  }

  reserve_kv(pos_ + 8);  // verifier writes the whole tile, including rejected draft positions
  ensure_verify_buffers();
  maybe_capture_rolling_checkpoint();
  frontier_logits_.invalidate();
  const int pos0 = pos_;
#if defined(YSKN_HIP_RDNA4)
  const bool can_m16 = (pos0 + 16 <= max_ctx_) && (!loop_.on || loop_.max_tokens >= 16);
  const int max_ver_draft = can_m16 ? (kVerMaxT - 1) : 7;
  const int draft_cap_req = std::min(max_ver_draft, std::min(max_draft, max_out - 1));
#else
  const int draft_cap_req = std::min(7, std::min(max_draft, max_out - 1));
#endif

  // Helper to lazily capture/launch the Verify-Only M=8 CUDA Graph (shared by Hybrid Lookup hits & PLE_MMAP!)
  const bool sparse_now = q4_qsa_is_sparse(pos0 + 7);
  const int cur_groups = (pos0 + 8) / 4;
  const int max_groups_alloc = (max_ctx_ + 3) / 4;
  const int need_gcap = sparse_now ? std::min(max_groups_alloc, ((cur_groups + 4095) / 4096) * 4096) : 0;

  auto run_verify_only_m8 = [&]() {
    if (eff_graph) {
      if (!verify_only_graph_ || vonly_sparse_ != sparse_now || (sparse_now && need_gcap > vonly_gcap_) ||
          vonly_rope_delta_ != rope_delta_) {
        if (verify_only_graph_) { cudaGraphExecDestroy(verify_only_graph_); verify_only_graph_ = nullptr; }
        Q4GraphCaptureGuard cg(st_);
        cg.begin(cudaStreamCaptureModeRelaxed, "ver_only beginCapture");
#if defined(YSKN_HIP_RDNA4)
        forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true,
                       nullptr, nullptr, nullptr, 0, false, /*allow_sh_overlap=*/false);
#else
        forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
#endif
        cg.end_and_instantiate(&verify_only_graph_, "ver_only endCapture", "ver_only graphInstantiate");
        vonly_sparse_ = sparse_now;
        vonly_gcap_ = need_gcap;
        vonly_rope_delta_ = rope_delta_;
      }
      ck(cudaGraphLaunch(verify_only_graph_, st_), "ver_only graphLaunch");
    } else {
      forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
      ck(cudaGetLastError(), "verify_only forward_tokens");
    }
  };

#if defined(YSKN_HIP_RDNA4)
  bool did_m16_verify = false;
  const bool sparse_now16 = q4_qsa_is_sparse(pos0 + 15);
  const int cur_groups16 = (pos0 + 16) / 4;
  const int need_gcap16 = sparse_now16 ? std::min(max_groups_alloc, ((cur_groups16 + 4095) / 4096) * 4096) : 0;
  auto run_verify_only_m16 = [&]() {
    did_m16_verify = true;
    if (eff_graph) {
      if (!verify_only_graph_m16_ || vonly16_sparse_ != sparse_now16 ||
          (sparse_now16 && need_gcap16 > vonly16_gcap_) || vonly16_rope_delta_ != rope_delta_) {
        if (verify_only_graph_m16_) { cudaGraphExecDestroy(verify_only_graph_m16_); verify_only_graph_m16_ = nullptr; }
        Q4GraphCaptureGuard cg(st_);
        cg.begin(cudaStreamCaptureModeRelaxed, "ver_only16 beginCapture");
        forward_tokens(16, true, nullptr, need_gcap16, /*verify_m8=*/true,
                       nullptr, nullptr, nullptr, 0, false, /*allow_sh_overlap=*/false);
        cg.end_and_instantiate(&verify_only_graph_m16_, "ver_only16 endCapture", "ver_only16 graphInstantiate");
        vonly16_sparse_ = sparse_now16;
        vonly16_gcap_ = need_gcap16;
        vonly16_rope_delta_ = rope_delta_;
      }
      ck(cudaGraphLaunch(verify_only_graph_m16_, st_), "ver_only16 graphLaunch");
    } else {
      forward_tokens(16, true, nullptr, need_gcap16, /*verify_m8=*/true);
      ck(cudaGetLastError(), "verify_only16 forward_tokens");
    }
  };

  auto run_unified_dflash_m8 = [&]() {
    Q4DFlash2::set_two_ints_async(d_ids_, frontier_tok, d_pos0_, pos0, st_);
    if (eff_graph) {
      if (!verify_graph_ || vgraph_sparse_ != sparse_now || (sparse_now && need_gcap > vgraph_gcap_) ||
          vgraph_rope_delta_ != rope_delta_) {
        if (verify_graph_) { cudaGraphExecDestroy(verify_graph_); verify_graph_ = nullptr; }
        Q4GraphCaptureGuard cg(st_);
        cg.begin(cudaStreamCaptureModeRelaxed, "ver beginCapture");
        dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/false);
        forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
        cg.end_and_instantiate(&verify_graph_, "ver endCapture", "ver graphInstantiate");
        vgraph_sparse_ = sparse_now;
        vgraph_gcap_ = need_gcap;
        vgraph_rope_delta_ = rope_delta_;
      }
      ck(cudaGraphLaunch(verify_graph_, st_), "ver graphLaunch");
    } else {
      dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/false);
      forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
      ck(cudaGetLastError(), "verify forward_tokens");
    }
    ck(cudaMemcpyAsync(h_ver_pin_, d_ids_, size_t(kVerMaxT + 8) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver d2h24");
    ck(cudaStreamSynchronize(st_), "ver sync");
    ple_stage_busy_ = false;
  };

  // Hybrid copy/DFlash2 controller (TensorFold patch 0010, Apache-2.0):
  //   mode 0 = plain DFlash2 (M=8)
  //   mode 1 = whole copy (streak bypass or copy_agree=1, M=16 when n_cand > 7)
  //   mode 2 = DFlash2(7) + copy_tail / local cursor resume (M=16)
  // Fast host pre-check keeps non-repeating rounds on the unified single-launch verify_graph_ (0 extra sync, 0 ROCm stall).
  int hybrid_mode = 0;
  int hybrid_match_pos = -1;
  bool hybrid_resumed = false;
  int draft_cap = std::min(7, draft_cap_req);
  bool use_lookup = false;
  HybridProposal lprop{};

  if (can_m16 && draft_cap_req > 7 && hybrid_.enabled() && hybrid_.history_size() >= hybrid_.min_hist() && !ple_is_mmap_) {
    int32_t copy_cands[15] = {};
    if (hybrid_.in_copy_streak() &&
        hybrid_.try_streak_copy(frontier_tok, 4, draft_cap_req, copy_cands, lprop)) {
      // Active verbatim copy streak: bypass DFlash2 completely and verify up to 15 drafts (M=16 or M=8)
      if (lprop.n_cand > 7) {
        int32_t ids16[16];
        ids16[0] = frontier_tok;
        for (int k = 0; k < lprop.n_cand; ++k) ids16[1 + k] = copy_cands[k];
        for (int k = lprop.n_cand; k < 15; ++k) ids16[1 + k] = copy_cands[lprop.n_cand - 1];
        std::memcpy(h_ver_pin_, ids16, 16 * sizeof(int32_t));
        Q4DFlash2::set_verify_ids16_pos_async(d_ids_, ids16, d_pos0_, pos0, st_);
        run_verify_only_m16();
        ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver streak d2h16");
      } else {
        int32_t ids8[8];
        ids8[0] = frontier_tok;
        for (int k = 0; k < lprop.n_cand; ++k) ids8[1 + k] = copy_cands[k];
        for (int k = lprop.n_cand; k < 7; ++k) ids8[1 + k] = copy_cands[lprop.n_cand - 1];
        std::memcpy(h_ver_pin_, ids8, 8 * sizeof(int32_t));
        Q4DFlash2::set_verify_ids8_pos_async(d_ids_, ids8, d_pos0_, pos0, st_);
        run_verify_only_m8();
        ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver streak d2h8");
      }
      ck(cudaStreamSynchronize(st_), "ver streak sync");
      ple_stage_busy_ = false;
      hybrid_mode = 1;
      hybrid_match_pos = lprop.match_pos;
      draft_cap = lprop.n_cand;
      use_lookup = true;
    } else {
      const bool has_whole = hybrid_.peek_whole_copy(frontier_tok, 6, draft_cap_req, copy_cands, lprop);
      const bool has_cursor = (hybrid_.copy_cursor_src() >= 0);
      if (has_whole || has_cursor) {
        // Potential copy entry or cursor resume: draft 7 tokens first, then check copy_agree=1 or copy_tail/resume.
        Q4DFlash2::set_two_ints_async(d_ids_, frontier_tok, d_pos0_, pos0, st_);
        dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/eff_graph);
        h_ver_pin_[0] = frontier_tok;
        ck(cudaMemcpyAsync(h_ver_pin_ + 1, d_ids_ + 1, 7 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver dfl7 d2h");
        ck(cudaStreamSynchronize(st_), "ver dfl7 sync");

        const int32_t* dfl7 = h_ver_pin_ + 1;
        int32_t tail_cands[8] = {};
        int n_tail = 0, tail_pos = -1;
        bool did_resume = false;
        const int max_tail = std::min(8, draft_cap_req - 7);
        const bool whole_ok = (has_whole && copy_cands[0] == dfl7[0]);
        if (whole_ok) {
          hybrid_.record_whole_copy_hit(lprop);
        }
        const bool resume_whole_ok =
            (!whole_ok && has_cursor &&
             hybrid_.try_resume_whole_copy(dfl7, 7, 6, draft_cap_req, copy_cands, lprop));
        if (whole_ok || resume_whole_ok) {
          if (lprop.n_cand > 7) {
            int32_t ids16[16];
            ids16[0] = frontier_tok;
            for (int k = 0; k < lprop.n_cand; ++k) ids16[1 + k] = copy_cands[k];
            for (int k = lprop.n_cand; k < 15; ++k) ids16[1 + k] = copy_cands[lprop.n_cand - 1];
            std::memcpy(h_ver_pin_, ids16, 16 * sizeof(int32_t));
            Q4DFlash2::set_verify_ids16_pos_async(d_ids_, ids16, d_pos0_, pos0, st_);
            run_verify_only_m16();
            ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver agree d2h16");
          } else {
            int32_t ids8[8];
            ids8[0] = frontier_tok;
            for (int k = 0; k < lprop.n_cand; ++k) ids8[1 + k] = copy_cands[k];
            for (int k = lprop.n_cand; k < 7; ++k) ids8[1 + k] = copy_cands[lprop.n_cand - 1];
            std::memcpy(h_ver_pin_, ids8, 8 * sizeof(int32_t));
            Q4DFlash2::set_verify_ids8_pos_async(d_ids_, ids8, d_pos0_, pos0, st_);
            run_verify_only_m8();
            ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver agree d2h8");
          }
          ck(cudaStreamSynchronize(st_), "ver agree sync");
          ple_stage_busy_ = false;
          hybrid_mode = 1;
          hybrid_match_pos = lprop.match_pos;
          draft_cap = lprop.n_cand;
          use_lookup = true;
        } else if (max_tail >= 3 &&
                   hybrid_.try_copy_tail_or_resume(frontier_tok, dfl7, 7, 3, max_tail,
                                                   tail_cands, n_tail, tail_pos, did_resume)) {
          int32_t ids16[16];
          ids16[0] = frontier_tok;
          for (int k = 0; k < 7; ++k) ids16[1 + k] = dfl7[k];
          for (int k = 0; k < n_tail; ++k) ids16[8 + k] = tail_cands[k];
          for (int k = 7 + n_tail; k < 15; ++k) ids16[1 + k] = tail_cands[n_tail - 1];
          std::memcpy(h_ver_pin_, ids16, 16 * sizeof(int32_t));
          Q4DFlash2::set_verify_ids16_pos_async(d_ids_, ids16, d_pos0_, pos0, st_);
          run_verify_only_m16();
          ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver tail d2h16");
          ck(cudaStreamSynchronize(st_), "ver tail sync");
          ple_stage_busy_ = false;
          hybrid_mode = 2;
          hybrid_match_pos = tail_pos;
          hybrid_resumed = did_resume;
          draft_cap = 7 + n_tail;
        } else {
          // d_ids_[0..7] already holds [frontier_tok, dfl7[0..6]] on GPU -> launch single-stream M=8 verify directly
          run_verify_only_m8();
          ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver dfl8 d2h8");
          ck(cudaStreamSynchronize(st_), "ver dfl8 sync");
          ple_stage_busy_ = false;
          hybrid_mode = 0;
          draft_cap = 7;
        }
      } else {
        // No 5-gram match and no active copy cursor -> zero-sync unified DFlash2 + M=8 Verify graph
        run_unified_dflash_m8();
        hybrid_mode = 0;
        draft_cap = 7;
      }
    }
  } else {
    // Standard M=8 path (short history, draft_cap_req <= 7, lookup disabled, or PLE_MMAP)
    const int cap8 = std::min(7, draft_cap_req);
    int32_t lookup_cands[7] = {};
    use_lookup = hybrid_.try_propose(frontier_tok, cap8, lookup_cands, lprop);
    draft_cap = use_lookup ? std::min(lprop.n_cand, cap8) : cap8;
    if (use_lookup) {
      int32_t ids8[8];
      ids8[0] = frontier_tok;
      for (int k = 0; k < lprop.n_cand; ++k) ids8[1 + k] = lookup_cands[k];
      for (int k = lprop.n_cand; k < 7; ++k) ids8[1 + k] = lookup_cands[lprop.n_cand - 1];
      std::memcpy(h_ver_pin_, ids8, 8 * sizeof(int32_t));
      Q4DFlash2::set_verify_ids8_pos_async(d_ids_, ids8, d_pos0_, pos0, st_);
      if (ple_is_mmap_) {
        stage_ple_mmap_async(ids8, 8);
      }
      run_verify_only_m8();
      ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver lookup d2h8");
      ck(cudaStreamSynchronize(st_), "ver lookup sync");
      ple_stage_busy_ = false;
    } else {
      Q4DFlash2::set_two_ints_async(d_ids_, frontier_tok, d_pos0_, pos0, st_);
      if (ple_is_mmap_) {
        dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/eff_graph);
        ck(cudaMemcpyAsync(h_ver_pin_, d_ids_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver mmap ids");
        ck(cudaStreamSynchronize(st_), "ver mmap draft sync");
        ple_stage_busy_ = false;
        stage_ple_mmap_async(h_ver_pin_, 8);
        run_verify_only_m8();
        ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver mmap d2h8");
        ck(cudaStreamSynchronize(st_), "ver mmap sync");
        ple_stage_busy_ = false;
      } else if (eff_graph) {
        if (!verify_graph_ || vgraph_sparse_ != sparse_now || (sparse_now && need_gcap > vgraph_gcap_) ||
            vgraph_rope_delta_ != rope_delta_) {
          if (verify_graph_) { cudaGraphExecDestroy(verify_graph_); verify_graph_ = nullptr; }
          Q4GraphCaptureGuard cg(st_);
          cg.begin(cudaStreamCaptureModeRelaxed, "ver beginCapture");
          dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/false);
          forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
          cg.end_and_instantiate(&verify_graph_, "ver endCapture", "ver graphInstantiate");
          vgraph_sparse_ = sparse_now;
          vgraph_gcap_ = need_gcap;
          vgraph_rope_delta_ = rope_delta_;
        }
        ck(cudaGraphLaunch(verify_graph_, st_), "ver graphLaunch");
        ck(cudaMemcpyAsync(h_ver_pin_, d_ids_, size_t(kVerMaxT + 8) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver d2h24");
        ck(cudaStreamSynchronize(st_), "ver sync");
        ple_stage_busy_ = false;
      } else {
        dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/false);
        forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
        ck(cudaGetLastError(), "verify forward_tokens");
        ck(cudaMemcpyAsync(h_ver_pin_, d_ids_, size_t(kVerMaxT + 8) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver d2h24");
        ck(cudaStreamSynchronize(st_), "ver sync");
        ple_stage_busy_ = false;
      }
    }
    hybrid_mode = -1;
  }

  const int32_t* verify_ids = h_ver_pin_;            // [0..kVerMaxT-1]
  const int32_t* drafted    = h_ver_pin_ + 1;        // [0..kVerMaxT-2]
  const int32_t* ver_toks   = h_ver_pin_ + kVerMaxT; // [0..kVerMaxT-1]
#else
  // 0. Lossless Hybrid Prompt-Lookup N-gram Controller (< 1 us host O(1) lookup!):
  //    When prompt/history N-gram (n=5,4,3) yields >= YSKN_Q4_LOOKUP_MIN candidates (and passes miss guard),
  //    BYPASS the entire DFlash2 GPU pass and feed candidates straight into exact M=8 target Verify!
  int32_t lookup_cands[7] = {};
  HybridProposal lprop{};
  const bool use_lookup = hybrid_.try_propose(frontier_tok, draft_cap_req, lookup_cands, lprop);

  if (use_lookup) {
    int32_t ids8[8];
    ids8[0] = frontier_tok;
    for (int k = 0; k < lprop.n_cand; ++k) ids8[1 + k] = lookup_cands[k];
    for (int k = lprop.n_cand; k < 7; ++k) ids8[1 + k] = lookup_cands[lprop.n_cand - 1];
    std::memcpy(h_ver_pin_, ids8, 8 * sizeof(int32_t));
    Q4DFlash2::set_verify_ids8_pos_async(d_ids_, ids8, d_pos0_, pos0, st_);
    if (ple_is_mmap_) {
      // Zero extra GPU sync in PLE_MMAP mode: all 8 IDs are already on CPU!
      stage_ple_mmap_async(ids8, 8);
    }
    run_verify_only_m8();
    // Only need 32B pinned D2H of ver_toks[0..7] (d_ids_[8..15]); ids8[0..7] already in h_ver_pin_[0..7]!
    ck(cudaMemcpyAsync(h_ver_pin_ + 8, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver lookup d2h8");
    ck(cudaStreamSynchronize(st_), "ver lookup sync");
    ple_stage_busy_ = false;
  } else {
    // 1+2. Zero-Sync Unified DFlash2 Draft(7) + Batch-8 Read-Only Verify!
    Q4DFlash2::set_two_ints_async(d_ids_, frontier_tok, d_pos0_, pos0, st_);

    if (ple_is_mmap_) {
      // PLE_MMAP mode: draft 7 tokens first, read back the 8 candidate IDs (32 B), stage their PLE rows via OS page cache,
      // then run the cached M=8 verify_only_graph_. Pinned PLE modes take the zero-overhead else branch below.
      dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/eff_graph);
      ck(cudaMemcpyAsync(h_ver_pin_, d_ids_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver mmap ids");
      ck(cudaStreamSynchronize(st_), "ver mmap draft sync");
      ple_stage_busy_ = false;
      stage_ple_mmap_async(h_ver_pin_, 8);
      run_verify_only_m8();
      ck(cudaMemcpyAsync(h_ver_pin_ + 8, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver mmap d2h8");
      ck(cudaStreamSynchronize(st_), "ver mmap sync");
      ple_stage_busy_ = false;
    } else if (eff_graph) {
      if (!verify_graph_ || vgraph_sparse_ != sparse_now || (sparse_now && need_gcap > vgraph_gcap_) ||
          vgraph_rope_delta_ != rope_delta_) {
        if (verify_graph_) { cudaGraphExecDestroy(verify_graph_); verify_graph_ = nullptr; }
        Q4GraphCaptureGuard cg(st_);
        cg.begin(cudaStreamCaptureModeRelaxed, "ver beginCapture");
        dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/false);
        forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
        cg.end_and_instantiate(&verify_graph_, "ver endCapture", "ver graphInstantiate");
        vgraph_sparse_ = sparse_now;
        vgraph_gcap_ = need_gcap;
        vgraph_rope_delta_ = rope_delta_;
      }
      ck(cudaGraphLaunch(verify_graph_, st_), "ver graphLaunch");
      // Single 64-byte pinned D2H readback of BOTH [frontier, drafted[0..6]] (d_ids_[0..7]) AND ver_toks[0..7] (d_ids_[8..15])!
      ck(cudaMemcpyAsync(h_ver_pin_, d_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver d2h16");
      ck(cudaStreamSynchronize(st_), "ver sync");
      ple_stage_busy_ = false;
    } else {
      dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), /*use_graph=*/false);
      forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
      ck(cudaGetLastError(), "verify forward_tokens");
      ck(cudaMemcpyAsync(h_ver_pin_, d_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_), "ver d2h16");
      ck(cudaStreamSynchronize(st_), "ver sync");
      ple_stage_busy_ = false;
    }
  }

  const int32_t* verify_ids = h_ver_pin_;      // [0..7]
  const int32_t* drafted    = h_ver_pin_ + 1;  // [0..6]
  const int32_t* ver_toks   = h_ver_pin_ + 8;  // [0..7]

  // 3. Exact Verification + Stop-Token Handling:
  //    - temperature <= 0.0: 100% untouched greedy fast path (zero extra overhead!).
  //    - temperature >  0.0: exact lossless Leviathan et al. (2023) Theorem 1 rejection sampling
  //      for deterministic drafts (reuses single d_logits_ buffer -> 0 B extra VRAM!).
  const int draft_cap = use_lookup ? std::min(lprop.n_cand, draft_cap_req) : draft_cap_req;
#endif
  int n_draft_acc = 0;
  bool hit_stop = false;
  int n_emit = 0;
  if (!samp_cfg_.stochastic()) {
    auto pick_unmasked_slot = [&](int slot, int32_t gpu_tok) -> int32_t {
      if (!suppress_active_) return gpu_tok;
      if (gpu_tok >= 0 && gpu_tok < V_ &&
          static_cast<int>(suppress_mask_.size()) >= V_ &&
          !suppress_mask_[static_cast<size_t>(gpu_tok)]) {
        return gpu_tok;
      }
      ensure_spec_sampling_host_buf();
      compute_slot_logits_to_host(slot, h_spec_logits_);
      return argmax_unmasked_host(h_spec_logits_);
    };
    for (int k = 0; k < draft_cap; ++k) {
      const int32_t tok = pick_unmasked_slot(k, ver_toks[k]);
      if (out_tokens) out_tokens[n_emit] = tok;
      ++n_emit;
      if (is_stop(tok)) {
        hit_stop = true;
        break;
      }
      if (tok == drafted[k]) {
        ++n_draft_acc;
      } else {
        break;
      }
    }
    if (!hit_stop && n_draft_acc == draft_cap && n_emit < max_out) {
      const int32_t bonus_tok = pick_unmasked_slot(draft_cap, ver_toks[draft_cap]);
      if (out_tokens) out_tokens[n_emit] = bonus_tok;
      ++n_emit;
      if (is_stop(bonus_tok)) hit_stop = true;
    }
  } else {
    ensure_spec_sampling_host_buf();
    for (int k = 0; k < draft_cap; ++k) {
      compute_slot_logits_to_host(k, h_spec_logits_);
      Q4SpecAcceptResult vr = q4_speculative_verify_slot(
          h_spec_logits_, V_, drafted[k], samp_cfg_, rng_, spec_dist_scratch_);
      if (suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_ &&
          (vr.token < 0 || vr.token >= V_ || suppress_mask_[static_cast<size_t>(vr.token)])) {
        vr.token = argmax_unmasked_host(h_spec_logits_);
        vr.accepted = (vr.token == drafted[k]);
      }
      if (out_tokens) out_tokens[n_emit] = vr.token;
      ++n_emit;
      if (vr.accepted) {
        ++n_draft_acc;
        if (is_stop(vr.token)) {
          hit_stop = true;
          break;
        }
      } else {
        if (is_stop(vr.token)) hit_stop = true;
        break;
      }
    }
    if (!hit_stop && n_draft_acc == draft_cap && n_emit < max_out) {
      compute_slot_logits_to_host(draft_cap, h_spec_logits_);
      int32_t bonus_tok = q4_sample_from_logits(
          h_spec_logits_, V_, samp_cfg_, rng_, spec_dist_scratch_);
      if (suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_ &&
          (bonus_tok < 0 || bonus_tok >= V_ || suppress_mask_[static_cast<size_t>(bonus_tok)])) {
        bonus_tok = argmax_unmasked_host(h_spec_logits_);
      }
      if (out_tokens) out_tokens[n_emit] = bonus_tok;
      ++n_emit;
      if (is_stop(bonus_tok)) hit_stop = true;
    }
  }

#if defined(YSKN_HIP_RDNA4)
  if (hybrid_mode >= 0) {
    hybrid_.observe_hybrid_round(hybrid_mode, hybrid_match_pos, hybrid_resumed,
                                 (hybrid_mode == 2) ? 7 : 0, draft_cap, n_draft_acc, hit_stop);
  } else if (use_lookup) {
    hybrid_.observe_lookup_result(lprop, draft_cap, n_draft_acc);
  } else {
    hybrid_.observe_dflash_result(draft_cap, n_draft_acc);
  }
#else
  if (use_lookup) {
    hybrid_.observe_lookup_result(lprop, draft_cap, n_draft_acc);
  } else {
    hybrid_.observe_dflash_result(draft_cap, n_draft_acc);
  }
#endif

  // 4+5. Single-Stream Zero-Fork Device-Parameterized Commit Graph:
  //      GDN S_pool + gdn_conv + qsa_restore + ple_commit -> INT8-TC PDL DFlash2 KV Commit!
  const int32_t n_commit = n_emit;
  Q4DFlash2::set_int_async(d_n_commit_, n_commit, st_);
  if (eff_graph) {
#if defined(YSKN_HIP_RDNA4)
    if (did_m16_verify || n_commit > 8) {
      ensure_commit_graph_m16();
      ck(cudaGraphLaunch(commit_graph_m16_, st_), "commit16 graphLaunch");
    } else
#endif
    {
      ensure_commit_graph();
      ck(cudaGraphLaunch(commit_graph_, st_), "commit graphLaunch");
    }
  } else {
    if (n_gdn_total_ > 0) {
#if defined(YSKN_HIP_RDNA4)
      launch_q4_gdn_commit_all(d_ver_gdn_q8_, d_ver_gdn_k8_, d_ver_gdn_v8_,
                               d_ver_gdn_b8_, d_ver_gdn_g8_, d_gdn_S_pool_, d_n_commit_, n_gdn_total_, st_,
                               did_m16_verify ? 16 : 8);
#else
      launch_q4_gdn_commit_all(d_ver_gdn_q8_, d_ver_gdn_k8_, d_ver_gdn_v8_,
                               d_ver_gdn_b8_, d_ver_gdn_g8_, d_gdn_S_pool_, d_n_commit_, n_gdn_total_, st_);
#endif
      launch_q4_gdn_conv_commit_all(d_ver_gdn_qkvz8_, d_gdn_conv_pool_, d_n_commit_, n_gdn_total_, st_);
    }
    if (n_qsa_total_ > 0) {
#if defined(YSKN_HIP_RDNA4)
      launch_q4_qsa_restore_all(d_qsa_metas_, d_pos0_, d_n_commit_, n_qsa_total_, st_, did_m16_verify ? 16 : 8);
#else
      launch_q4_qsa_restore_all(d_qsa_metas_, d_pos0_, d_n_commit_, n_qsa_total_, st_);
#endif
    }
    launch_q4_ple_commit_all(
        (ple_layer_idx_ >= 0) ? layers_[ple_layer_idx_].ple_conv_st : nullptr,
        d_ple_gvn_, d_ids_, d_ple_ctx2_, d_n_commit_, st_);
    if (loop_.on) {
      launch_q4_loop_think_commit(loop_.d_row_think_mask, d_n_commit_, loop_.d_think_state, st_);
    }
#if defined(YSKN_HIP_RDNA4)
    if (n_commit > 8) {
      dflash_->record_commit_kv_dyn16(d_n_commit_, d_pos0_, st_);
    } else
#endif
    {
      dflash_->record_commit_kv_dyn(d_n_commit_, d_pos0_, st_);
    }
  }
  dflash_->set_kv_pos(pos0 + n_commit);

  // Keep host mirror of ple_ctx2_h_ and N-gram lookup history strictly synchronized!
  if (n_commit >= 2) {
    ple_ctx2_h_[0] = verify_ids[n_commit - 2];
    ple_ctx2_h_[1] = verify_ids[n_commit - 1];
  } else {
    ple_ctx2_h_[0] = ple_ctx2_h_[1];
    ple_ctx2_h_[1] = verify_ids[0];
  }
  hybrid_.append_tokens(verify_ids, n_commit);
  append_committed_tokens(verify_ids, n_commit);

  pos_ = pos0 + n_commit;
  frontier_logits_.publish(pos_, n_commit - 1);

  res.n_tokens = n_emit;
  res.n_drafted = draft_cap;
  res.n_accepted = n_draft_acc;
  res.stopped = hit_stop;
  return res;
}

void EngineQwen4::materialize_logits() {
  if (!has_frontier_logits()) {
    throw std::logic_error("Frontier logits are unavailable at the current position. Run a forward pass first.");
  }
  const int slot = frontier_logits_.slot();
  if (slot < 0) return;
  const float* x_row = d_x_ + size_t(slot) * H_;
  const __half* x_h_row = d_x_h_ + size_t(slot) * H_;
  if (lm_head_.dtype == DT_NVFP4) {
    ck(q4_lm_head_argmax_nvfp4(dt_ws_, as_nvfp4_view(lm_head_), x_h_row, d_tok_out_, nullptr, d_logits_, false, st_), "lazy logits nvfp4");
  } else if (lm_head_.dtype == DT_Q8_32) {
    ck(q4_lm_head_argmax_q8(dt_ws_, as_q8_view(lm_head_), x_row, d_tok_out_, nullptr, d_logits_, false, st_), "lazy logits q8");
  } else if (lm_head_.dtype == DT_LNORD_K8) {
    ck(q4_lm_head_argmax_lnord_k8(dt_ws_, as_lnord_view(lm_head_), x_row, d_tok_out_, nullptr, d_logits_, false, st_), "lazy logits lnord");
  } else {
    run_linear(lm_head_, x_row, x_h_row, d_logits_, 1, false);
  }
  frontier_logits_.mark_materialized();
}

template <class Read>
bool EngineQwen4::read_frontier_logits(Read&& read) {
  if (!has_frontier_logits()) return false;
  try {
    materialize_logits();
    read();
  } catch (...) {
    frontier_logits_.invalidate();
    throw;
  }
  return true;
}

bool EngineQwen4::get_logits(std::vector<float>& out) {
  return read_frontier_logits([&] {
    out.resize(V_);
    ck(cudaMemcpyAsync(out.data(), d_logits_, size_t(V_) * sizeof(float), cudaMemcpyDeviceToHost, st_), "get_logits");
    ck(cudaStreamSynchronize(st_), "get_logits sync");
    apply_suppress_host(out.data());
  });
}

bool EngineQwen4::get_selected_logits(const int32_t* token_ids, int n_tokens, float* out_logits) {
  return read_frontier_logits([&] {
    cudaError_t status = cudaSuccess;
    for (int offset = 0; offset < n_tokens;) {
      const int count = std::min(n_tokens - offset, kArgScratchSize);
      status = cudaMemcpyAsync(d_arg_idx_, token_ids + offset, count * sizeof(int32_t), cudaMemcpyHostToDevice, st_);
      if (status != cudaSuccess) break;
      status = launch_q4_gather_logits(d_logits_, d_arg_idx_, count, d_arg_val_, st_);
      if (status != cudaSuccess) break;
      status = cudaMemcpyAsync(out_logits + offset, d_arg_val_, count * sizeof(float), cudaMemcpyDeviceToHost, st_);
      if (status != cudaSuccess) break;
      offset += count;
    }
    // Drain queued host transfers before returning, including on an enqueue failure.
    const cudaError_t sync = cudaStreamSynchronize(st_);
    ck(status, "get_selected_logits");
    ck(sync, "get_selected_logits sync");
  });
}

bool EngineQwen4::get_topk_logits(int k, int32_t* out_ids, float* out_vals) {
  return read_frontier_logits([&] {
    if (!d_logit_tiles_) {
      d_logit_tiles_ = static_cast<LogitTile*>(alloc_gpu(size_t(logit_tile_count(V_)) * sizeof(LogitTile)));
    }
    cudaError_t status = launch_q4_topk_logits(d_logits_, V_, k, d_logit_tiles_, d_arg_idx_, d_arg_val_, st_);
    if (status == cudaSuccess) {
      status = cudaMemcpyAsync(out_ids, d_arg_idx_, k * sizeof(int32_t), cudaMemcpyDeviceToHost, st_);
    }
    if (status == cudaSuccess) {
      status = cudaMemcpyAsync(out_vals, d_arg_val_, k * sizeof(float), cudaMemcpyDeviceToHost, st_);
    }
    const cudaError_t sync = cudaStreamSynchronize(st_);
    ck(status, "get_topk_logits");
    ck(sync, "get_topk_logits sync");
  });
}

void EngineQwen4::verify_stage_m8_impl(
    const int32_t* tokens, int32_t n,
    float* logits_out, int32_t* argmax_out, float* top1_val_out) {
  auto scan_row_top1 = [&](const float* row, int32_t& out_id, float& out_val) {
    int32_t best_id = -1;
    float best_val = 0.0f;
    const bool check_mask = suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_;
    for (int v = 0; v < V_; ++v) {
      if (check_mask && suppress_mask_[static_cast<size_t>(v)]) continue;
      const float x = row[v];
      if (!std::isfinite(x)) continue;
      if (best_id < 0 || x > best_val) {
        best_id = static_cast<int32_t>(v);
        best_val = x;
      }
    }
    if (best_id < 0) {
      best_id = argmax_unmasked_host(row);
      best_val = (best_id >= 0 && best_id < V_) ? row[best_id] : std::numeric_limits<float>::quiet_NaN();
    }
    out_id = best_id;
    out_val = best_val;
  };

  reserve_kv(pos_ + 8);  // Both staged v2 and immediate verification write all eight rows.
  ensure_verify_buffers();
  maybe_capture_rolling_checkpoint();
  frontier_logits_.invalidate();
  int32_t ids8[8];
  for (int i = 0; i < n; ++i) ids8[i] = tokens[i];
  for (int i = n; i < 8; ++i) ids8[i] = tokens[n - 1];

  const int pos0 = pos_;
  const bool sparse_now = q4_qsa_is_sparse(pos0 + 7);
  const int cur_groups = (pos0 + 8) / 4;
  const int max_groups_alloc = (max_ctx_ + 3) / 4;
  const int need_gcap = sparse_now ? std::min(max_groups_alloc, ((cur_groups + 4095) / 4096) * 4096) : 0;

  Q4DFlash2::set_verify_ids8_pos_async(d_ids_, ids8, d_pos0_, pos0, st_);
  if (ple_is_mmap_) stage_ple_mmap_async(ids8, 8);
  forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
  ck(cudaGetLastError(), "verify_batch_logits forward_tokens");

  if (logits_out || top1_val_out || suppress_active_) {
    if (!logits_out) ensure_spec_sampling_host_buf();
    for (int k = 0; k < n; ++k) {
      float* row = logits_out ? (logits_out + size_t(k) * size_t(V_)) : h_spec_logits_;
      compute_slot_logits_to_host(k, row, /*apply_suppress=*/true);
      if (argmax_out || top1_val_out) {
        int32_t best_id = 0;
        float best_val = 0.0f;
        scan_row_top1(row, best_id, best_val);
        if (argmax_out) argmax_out[k] = best_id;
        if (top1_val_out) top1_val_out[k] = best_val;
      }
    }
    ple_stage_busy_ = false;
  } else {
    if (argmax_out) {
      ck(cudaMemcpyAsync(h_ver_pin_ + kVerMaxT, d_ver_toks_out_, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_),
         "verify_batch d2h8");
    }
    ck(cudaStreamSynchronize(st_), "verify_batch sync");
    ple_stage_busy_ = false;
    if (argmax_out) {
      for (int k = 0; k < n; ++k) argmax_out[k] = h_ver_pin_[kVerMaxT + k];
    }
  }

  std::memcpy(staged_verify_ids8_, ids8, sizeof(ids8));
  staged_verify_pos0_ = pos0;
  staged_verify_M_ = n;
  staged_verify_active_ = true;
}

void EngineQwen4::verify_stage_m8(const int32_t* ids, int M, float* out_logits_opt, int32_t* out_argmax) {
  if (!ids || M < 1 || M > 8) {
    throw std::invalid_argument("EngineQwen4::verify_stage_m8 requires 1 <= M <= 8 and non-null ids");
  }
  for (int i = 0; i < M; ++i) {
    if (ids[i] < 0 || ids[i] >= V_) {
      throw std::invalid_argument("EngineQwen4::verify_stage_m8 token ID out of range: " + std::to_string(ids[i]));
    }
  }
  if (pos_ + M > kv_limit_) {
    throw std::runtime_error("EngineQwen4::verify_stage_m8 exceeds max_ctx");
  }
  if (pos_ + 8 > kv_limit_ || (loop_.on && loop_.max_tokens < 8)) {
    throw std::runtime_error("EngineQwen4::verify_stage_m8: insufficient tail headroom for M=8 read-only verify");
  }
  if (cancel_token_.is_cancelled()) {
    throw std::runtime_error("EngineQwen4::verify_stage_m8 cancelled");
  }
  staged_verify_active_ = false;
  verify_stage_m8_impl(ids, M, out_logits_opt, out_argmax, nullptr);
}

void EngineQwen4::verify_commit_m8(int n_commit) {
  if (!staged_verify_active_) {
    throw std::runtime_error("EngineQwen4::verify_commit_m8: no staged verify pass");
  }
  if (n_commit < 1 || n_commit > staged_verify_M_) {
    throw std::invalid_argument("EngineQwen4::verify_commit_m8: n_commit out of range");
  }
  if (staged_verify_pos0_ != pos_) {
    staged_verify_active_ = false;
    throw std::runtime_error("EngineQwen4::verify_commit_m8: position changed since verify_stage_m8");
  }
  const int pos0 = staged_verify_pos0_;
  int32_t ids8[8];
  std::memcpy(ids8, staged_verify_ids8_, sizeof(ids8));
  staged_verify_active_ = false;
  staged_verify_M_ = 0;
  staged_verify_pos0_ = 0;
  commit_verify_tokens(ids8, n_commit, pos0);
}

void EngineQwen4::verify_batch_logits(
    const int32_t* tokens, int32_t n,
    float* logits_out, int32_t* argmax_out, float* top1_val_out) {
  if (!tokens || n < 1 || n > 8) {
    throw std::invalid_argument("EngineQwen4::verify_batch_logits requires 1 <= n <= 8 and non-null tokens");
  }
  if (!logits_out && !argmax_out && !top1_val_out) {
    throw std::invalid_argument("EngineQwen4::verify_batch_logits requires at least one non-null output buffer");
  }
  for (int32_t i = 0; i < n; ++i) {
    if (tokens[i] < 0 || tokens[i] >= V_) {
      throw std::invalid_argument("EngineQwen4::verify_batch_logits token ID out of range: " + std::to_string(tokens[i]));
    }
  }
  if (n > kv_limit_ - pos_) {
    throw std::runtime_error("EngineQwen4::verify_batch_logits exceeds max_ctx");
  }
  if (cancel_token_.is_cancelled()) {
    throw std::runtime_error("EngineQwen4::verify_batch_logits cancelled");
  }

  auto scan_row_top1 = [&](const float* row, int32_t& out_id, float& out_val) {
    int32_t best_id = -1;
    float best_val = 0.0f;
    const bool check_mask = suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_;
    for (int v = 0; v < V_; ++v) {
      if (check_mask && suppress_mask_[static_cast<size_t>(v)]) continue;
      const float x = row[v];
      if (!std::isfinite(x)) continue;
      if (best_id < 0 || x > best_val) {
        best_id = static_cast<int32_t>(v);
        best_val = x;
      }
    }
    if (best_id < 0) {
      best_id = argmax_unmasked_host(row);
      best_val = (best_id >= 0 && best_id < V_) ? row[best_id] : std::numeric_limits<float>::quiet_NaN();
    }
    out_id = best_id;
    out_val = best_val;
  };

  if (pos_ + 8 <= kv_limit_ && (!loop_.on || loop_.max_tokens >= 8)) {
    verify_stage_m8_impl(tokens, n, logits_out, argmax_out, top1_val_out);
    verify_commit_m8(n);
    return;
  }

  // Reserve the entire serial tail before committing its first token.
  reserve_kv(pos_ + n);
  if (!logits_out && top1_val_out) ensure_spec_sampling_host_buf();
  for (int k = 0; k < n; ++k) {
    const int32_t nxt = decode_one(tokens[k], /*use_graph=*/false, /*update_draft=*/true);
    if (logits_out || top1_val_out) {
      materialize_logits();
      float* row = logits_out ? (logits_out + size_t(k) * size_t(V_)) : h_spec_logits_;
      ck(cudaMemcpyAsync(row, d_logits_, size_t(V_) * sizeof(float), cudaMemcpyDeviceToHost, st_), "verify_batch tail d2h");
      ck(cudaStreamSynchronize(st_), "verify_batch tail sync");
      apply_suppress_host(row);
      if (argmax_out || top1_val_out) {
        int32_t best_id = 0;
        float best_val = 0.0f;
        scan_row_top1(row, best_id, best_val);
        if (argmax_out) argmax_out[k] = best_id;
        if (top1_val_out) top1_val_out[k] = best_val;
      }
    } else if (argmax_out) {
      argmax_out[k] = nxt;
    }
  }
}

void EngineQwen4::verify_nll(
    const int32_t* tokens, int32_t n_tokens, int32_t eval_start,
    float* nll_out, int32_t* argmax_out, float* margin_out,
    int32_t* nonfinite_out) {
  if (!tokens || n_tokens < 2 || eval_start < 0 || eval_start >= n_tokens - 1) {
    throw std::invalid_argument("EngineQwen4::verify_nll requires n_tokens >= 2 and 0 <= eval_start < n_tokens - 1");
  }
  if (!nll_out && !argmax_out && !margin_out && !nonfinite_out) {
    throw std::invalid_argument("EngineQwen4::verify_nll requires at least one non-null output buffer");
  }
  for (int32_t i = 0; i < n_tokens; ++i) {
    if (tokens[i] < 0 || tokens[i] >= V_) {
      throw std::invalid_argument("EngineQwen4::verify_nll token ID out of range: " + std::to_string(tokens[i]));
    }
  }
  const int32_t n_feed = n_tokens - 1;
  if (n_feed > kv_limit_ - pos_) {
    throw std::runtime_error("EngineQwen4::verify_nll exceeds max_ctx");
  }
  if (cancel_token_.is_cancelled()) {
    throw std::runtime_error("EngineQwen4::verify_nll cancelled");
  }

  // Reserve all padded verification tiles before committing the prefix.
  const int64_t padded = int64_t(pos_) + eval_start + ((int64_t(n_feed) - eval_start + 7) / 8) * 8;
  reserve_kv(padded <= kv_limit_ ? int(padded) : pos_ + n_feed);
  if (eval_start > 0) {
    std::vector<int32_t> prefix(tokens, tokens + eval_start);
    (void)prefill(prefix, nullptr);
  }

  ensure_spec_sampling_host_buf();
  const int32_t n_eval = n_tokens - eval_start - 1;
  int64_t total_nonfinite = 0;

  auto eval_row = [&](const float* logits, int32_t target, int32_t out_i) {
    double top1_val = -std::numeric_limits<double>::infinity();
    double top2_val = -std::numeric_limits<double>::infinity();
    int32_t top1_id = 0;
    int64_t row_nf = 0;
    for (int v = 0; v < V_; ++v) {
      const float xf = logits[v];
      if (!std::isfinite(xf)) {
        ++row_nf;
        continue;
      }
      const double x = static_cast<double>(xf);
      if (x > top1_val) {
        top2_val = top1_val;
        top1_val = x;
        top1_id = static_cast<int32_t>(v);
      } else if (x > top2_val) {
        top2_val = x;
      }
    }
    if (row_nf > 0) {
      const int64_t cap = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
      total_nonfinite = std::min<int64_t>(cap, total_nonfinite + row_nf);
      if (nll_out) nll_out[out_i] = std::numeric_limits<float>::quiet_NaN();
      if (argmax_out) argmax_out[out_i] = top1_id;
      if (margin_out) margin_out[out_i] = std::numeric_limits<float>::quiet_NaN();
      return;
    }
    if (nll_out) {
      double sum_exp = 0.0;
      for (int v = 0; v < V_; ++v) {
        sum_exp += std::exp(static_cast<double>(logits[v]) - top1_val);
      }
      const double lse = top1_val + std::log(sum_exp);
      double nll = lse - static_cast<double>(logits[target]);
      if (nll < 0.0 && nll > -1e-6) nll = 0.0;
      nll_out[out_i] = static_cast<float>(nll);
    }
    if (argmax_out) argmax_out[out_i] = top1_id;
    if (margin_out) {
      margin_out[out_i] = (V_ >= 2 && std::isfinite(top2_val))
                              ? static_cast<float>(top1_val - top2_val)
                              : 0.0f;
    }
  };

  int32_t done = 0;
  while (done < n_eval) {
    if (cancel_token_.is_cancelled()) {
      (void)cudaStreamSynchronize(st_);
      if (st_ple_) (void)cudaStreamSynchronize(st_ple_);
      ple_stage_busy_ = false;
      throw std::runtime_error("EngineQwen4::verify_nll cancelled");
    }
    const int chunk = std::min<int>(8, n_eval - done);
    const int32_t* chunk_toks = tokens + eval_start + done;

    if (pos_ + 8 <= kv_limit_ && (!loop_.on || loop_.max_tokens >= 8)) {
      ensure_verify_buffers();
      frontier_logits_.invalidate();
      int32_t ids8[8];
      for (int i = 0; i < chunk; ++i) ids8[i] = chunk_toks[i];
      for (int i = chunk; i < 8; ++i) ids8[i] = chunk_toks[chunk - 1];

      const int pos0 = pos_;
      const bool sparse_now = q4_qsa_is_sparse(pos0 + 7);
      const int cur_groups = (pos0 + 8) / 4;
      const int max_groups_alloc = (max_ctx_ + 3) / 4;
      const int need_gcap = sparse_now ? std::min(max_groups_alloc, ((cur_groups + 4095) / 4096) * 4096) : 0;

      Q4DFlash2::set_verify_ids8_pos_async(d_ids_, ids8, d_pos0_, pos0, st_);
      if (ple_is_mmap_) stage_ple_mmap_async(ids8, 8);
      forward_tokens(8, true, nullptr, need_gcap, /*verify_m8=*/true);
      ck(cudaGetLastError(), "verify_nll forward_tokens");

      for (int k = 0; k < chunk; ++k) {
        compute_slot_logits_to_host(k, h_spec_logits_, /*apply_suppress=*/false);
        eval_row(h_spec_logits_, tokens[eval_start + done + k + 1], done + k);
      }
      ple_stage_busy_ = false;
      commit_verify_tokens(ids8, chunk, pos0);
    } else {
      for (int k = 0; k < chunk; ++k) {
        (void)decode_one(chunk_toks[k], /*use_graph=*/false, /*update_draft=*/true);
        materialize_logits();
        ck(cudaMemcpyAsync(h_spec_logits_, d_logits_, size_t(V_) * sizeof(float), cudaMemcpyDeviceToHost, st_),
           "verify_nll tail d2h");
        ck(cudaStreamSynchronize(st_), "verify_nll tail sync");
        eval_row(h_spec_logits_, tokens[eval_start + done + k + 1], done + k);
      }
    }
    done += chunk;
  }

  if (nonfinite_out) {
    *nonfinite_out = static_cast<int32_t>(total_nonfinite);
  }
}

void EngineQwen4::profile_decode(int iters) {
  if (iters <= 0 || int64_t(pos_) + iters + 4 > kv_limit_)
    throw std::invalid_argument("profile_decode exceeds max_ctx");
  reserve_kv(pos_ + iters + 4);
  frontier_logits_.invalidate();
  if (!graph_allowed_ || loop_.on) {
    cudaEvent_t step_start = nullptr, step_end = nullptr;
    ck(cudaEventCreate(&step_start), "prof evStart");
    ck(cudaEventCreate(&step_end), "prof evEnd");
    double tot_wall_ms = 0.0;
    int32_t tok = 1000;
    for (int it = -4; it < iters; ++it) {
      const bool sparse_now = q4_qsa_is_sparse(pos_);
      const int max_groups_cap = sparse_now ? std::min((max_ctx_ + 3) / 4, (((pos_ + 1) / 4 + 4095) / 4096) * 4096) : 0;
      ck(cudaMemcpyAsync(d_ids_, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "p id");
      ck(cudaMemcpyAsync(d_pos0_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "p pos0");
      if (ple_is_mmap_) stage_ple_mmap_async(&tok, 1);
      ck(cudaEventRecord(step_start, st_), "prof stepStart");
      forward_tokens(1, true, nullptr, max_groups_cap);
      ck(cudaEventRecord(step_end, st_), "prof stepEnd");
      ck(cudaStreamSynchronize(st_), "profSync");
      ple_stage_busy_ = false;
      pos_ += 1;
      if (it < 0) continue;
      float sms = 0.0f;
      ck(cudaEventElapsedTime(&sms, step_start, step_end), "stepElapsed");
      tot_wall_ms += sms;
    }
    const double avg_wall = tot_wall_ms / std::max(1, iters);
    std::printf("\n=== M=1 Non-Graph Safe Profile (%s, avg over %d steps, wall=%.3f ms -> %.1f tok/s) ===\n",
                backend_tag_.c_str(), iters, avg_wall, 1000.0 / std::max(avg_wall, 1e-6));
    std::fflush(stdout);
    cudaEventDestroy(step_start);
    cudaEventDestroy(step_end);
    return;
  }
  enum Cat {
    C_L4_HC_PRE = 0,
    C_L4_GDN_QKVZ_AB,
    C_L4_GDN_CONV_L2,
    C_L4_GDN_STATE,
    C_L4_GDN_NORM,
    C_L4_GDN_OUT_HC,
    C_L4_MOE_ROUTER,
    C_L4_MOE_W13_W2,
    C_L4_MLP_HC_COMB,
    C_L7_QSA_QKV,
    C_L7_QSA_PREP,
    C_L7_QSA_ATTN,
    C_L7_QSA_O_HC,
    C_FINAL_HC,
    C_LM_HEAD_ARGMAX,
    C_NUM
  };
  static const char* kNames[C_NUM] = {
      "GDN L4: HC_pre 1-KRN (x80)",   "GDN L4: gdn.qkvz+ab (x30)",
      "GDN L4: gdn.conv+l2 (x30)",    "GDN L4: gdn.state128 (x30)",
      "GDN L4: gdn.norm_gate (x30)",  "GDN L4: gdn.out+HC 1K (x30)",
      "GDN L4: moe.router (x40)",     "GDN L4: moe.w13+w2 (x40)",
      "GDN L4: mlp HC_comb (x40)",    "QSA L7: qsa.qkv_idx (x10)",
      "QSA L7: qsa.prep (x10)",       "QSA L7: qsa.attn (x10)",
      "QSA L7: qsa.o+HC 1K (x10)",    "Final HC 1-KRN (x1)",
      "LM Head+Argmax 1020 (x1)"
  };
  static const int kMult[C_NUM] = {80, 30, 30, 30, 30, 30, 40, 40, 40, 10, 10, 10, 10, 1, 1};

  struct EvSpan { cudaEvent_t a, b; int cat; };
  std::vector<EvSpan> spans;
  auto alloc_ev = []() { cudaEvent_t e; ck(cudaEventCreate(&e), "evCreate"); return e; };

  cudaEvent_t step_start = alloc_ev();
  cudaEvent_t step_end = alloc_ev();
  const int pmask = q4_get_pdl_mask();
  const bool use_pdl_hc = (pmask & 1) != 0;
  const bool use_pdl_lin = (pmask & 8) != 0;
  const bool use_pdl_arg = (pmask & 32) != 0;
  __half* hn_h_dst = (hc_is_nvfp4_ || hc_is_mxfp8_) ? d_Hn_h_ : nullptr;
  int32_t* hn_qx_dst = hc_is_q8_ ? d_Hn_qx_ : nullptr;
  float* hn_xsc_dst = hc_is_q8_ ? d_Hn_xsc_ : nullptr;

  const bool sparse_now = q4_qsa_is_sparse(pos_);
  const int max_groups_cap = sparse_now ? std::min((max_ctx_ + 3) / 4, (((pos_ + 1) / 4 + 4095) / 4096) * 4096) : 0;

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t prof_exec = nullptr;
  Q4GraphCaptureGuard prof_cg(st_);
  auto mark_a = [&](int cat) {
    spans.push_back({alloc_ev(), alloc_ev(), cat});
    ck(cudaEventRecordWithFlags(spans.back().a, st_, cudaEventRecordExternal), "evA");
  };
  auto mark_b = [&]() {
    ck(cudaEventRecordWithFlags(spans.back().b, st_, cudaEventRecordExternal), "evB");
  };

  prof_cg.begin(cudaStreamCaptureModeRelaxed, "profBeginCapture");
  ck(cudaEventRecordWithFlags(step_start, st_, cudaEventRecordExternal), "stepStart");

  if (!ple_is_mmap_) {
    ck(cudaEventRecord(ev_ple_start_, st_), "rec ple_start");
    ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "wait ple_start");
    launch_q4_ple_hash_gather(ple_meta_, d_ids_, d_ple_ctx2_, d_ple_emb_, d_ple_emb_h_, 1, st_ple_);
    ck(cudaEventRecord(ev_ple_done_, st_ple_), "rec ple_done");
  }
  launch_q4_embed_broadcast(embed_, d_ids_, d_H_, 1, st_);
  if (L_ > 0) {
    launch_q4_hc_norm(d_H_, layers_[0].attn_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, 1, H_, hc_, eps_, st_);
  }

  for (int i = 0; i < L_; ++i) {
    auto& lw = layers_[i];
    const bool p_gdn = (i == 4);
    const bool p_qsa = (i == 7);
    if (lw.has_ple) {
      if (!ple_is_mmap_) {
        ck(cudaStreamWaitEvent(st_, ev_ple_done_, 0), "wait ple_done");
      }
      const bool ple_reuse =
          is_lnord_dtype(lw.ple_key.dtype) && is_lnord_dtype(lw.ple_val.dtype) &&
          lw.ple_key.sg_in == lw.ple_val.sg_in &&
          ((lw.ple_key.lnord_k == 6 || lw.ple_key.lnord_k == 8) ==
           (lw.ple_val.lnord_k == 6 || lw.ple_val.lnord_k == 8));
      run_linear(lw.ple_key, d_ple_emb_, d_ple_emb_h_, d_ple_k_, 1, use_pdl_lin, false);
      run_linear(lw.ple_val, d_ple_emb_, d_ple_emb_h_, d_ple_v_, 1, use_pdl_lin, ple_reuse);
      launch_q4_ple_gate_conv(
          d_H_, d_ple_k_, d_ple_v_, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
          lw.ple_conv1d, lw.ple_conv_st, d_ple_gv_, d_ple_gvn_, 1, eps_, st_);
      launch_q4_hc_norm(d_H_, lw.attn_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, 1, H_, hc_, eps_, st_);
    }

    if (p_gdn) mark_a(C_L4_HC_PRE);
    run_hc_pre(lw.attn_hc_down, &lw.attn_hc_inj, lw.attn_hc_up,
               d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_, d_x_, d_x_h_, d_hc_inj_, 1, use_pdl_hc);
    if (p_gdn) mark_b();

    Q4HcCombineNormDesc attn_hc_desc{
        d_H_, d_hc_inj_, lw.mlp_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, eps_};

    if (!lw.is_qsa) {
      if (p_gdn) mark_a(C_L4_GDN_QKVZ_AB);
      if (lw.gdn_qkvz.dtype == DT_NVFP4) {
        launch_q4_gdn_qkvz_ab(lw.gdn_qkvz, lw.gdn_ab, d_x_, d_x_h_, d_qkvz_, d_ab_, 1, st_);
      } else if (is_lnord_dtype(lw.gdn_qkvz.dtype) &&
                 (lw.gdn_qkvz.lnord_k == 6 || lw.gdn_qkvz.lnord_k == 8) &&
                 lw.gdn_qkvz.sg_out != nullptr && lw.gdn_ab.dtype == DT_BF16) {
        ck(q4_dense_gemv_lnord(dt_ws_, as_lnord_view(lw.gdn_qkvz), d_x_, d_qkvz_, 1, false, use_pdl_lin, st_), "prof gdn_qkvz_lno");
        launch_q4_lnord_rot_out_gdn_ab(d_qkvz_, lw.gdn_qkvz.sg_out,
                                       static_cast<const uint16_t*>(lw.gdn_ab.data), d_x_, d_ab_, 1, st_);
      } else {
        run_linear(lw.gdn_qkvz, d_x_, d_x_h_, d_qkvz_, 1, use_pdl_lin);
        launch_q4_linear(lw.gdn_ab, d_x_, d_x_h_, d_ab_, 1, st_);
      }
      if (p_gdn) mark_b();
      if (p_gdn) mark_a(C_L4_GDN_CONV_L2);
      launch_q4_gdn_conv_l2_ab(d_qkvz_, d_ab_, lw.gdn_conv1d, lw.gdn_conv_st, lw.gdn_A_log, lw.gdn_dt_bias,
                               d_gq_, d_gk_, d_gv_, d_gbeta_, d_gg_, 1, st_);
      if (p_gdn) mark_b();
      if (p_gdn) mark_a(C_L4_GDN_STATE);
      launch_q4_gdn_state(d_gq_, d_gk_, d_gv_, d_gbeta_, d_gg_, lw.gdn_S, d_gcore_, 1, st_);
      if (p_gdn) mark_b();
      if (is_lnord_dtype(lw.gdn_out.dtype) &&
          (lw.gdn_out.lnord_k == 6 || lw.gdn_out.lnord_k == 8) && lw.gdn_out.sg_in != nullptr) {
        if (p_gdn) mark_a(C_L4_GDN_NORM);
        launch_q4_gdn_norm_gate_lnord_rot(d_gcore_, d_qkvz_, lw.gdn_norm, lw.gdn_out.sg_in,
                                          dt_ws_.d_lno_qx, dt_ws_.d_lno_alpha, 1, eps_, st_);
        if (p_gdn) mark_b();
        if (p_gdn) mark_a(C_L4_GDN_OUT_HC);
        run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, 1, use_pdl_lin, /*act_prepped=*/true, i);
        if (p_gdn) mark_b();
      } else if (lw.gdn_out.dtype == DT_Q8_32) {
        if (p_gdn) mark_a(C_L4_GDN_NORM);
        launch_q4_gdn_norm_gate_q8(d_gcore_, d_qkvz_, lw.gdn_norm,
                                   dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, eps_, st_);
        if (p_gdn) mark_b();
        if (p_gdn) mark_a(C_L4_GDN_OUT_HC);
        run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, 1, use_pdl_lin, /*act_prepped=*/true, i);
        if (p_gdn) mark_b();
      } else {
        if (p_gdn) mark_a(C_L4_GDN_NORM);
        launch_q4_gdn_norm_gate(d_gcore_, d_qkvz_, lw.gdn_norm, d_gout_, d_gout_h_, 1, eps_, st_);
        if (p_gdn) mark_b();
        if (p_gdn) mark_a(C_L4_GDN_OUT_HC);
        run_out_hc_combine(lw.gdn_out, d_gout_, d_gout_h_, attn_hc_desc, 1, use_pdl_lin, /*act_prepped=*/false, i);
        if (p_gdn) mark_b();
      }
    } else {
      if (p_qsa) mark_a(C_L7_QSA_QKV);
      if (lw.qsa_split_qkv) {
        const bool qsa_reuse =
            is_lnord_dtype(lw.qsa_qkv.dtype) && is_lnord_dtype(lw.qsa_idx_qk.dtype) &&
            lw.qsa_qkv.sg_in == lw.qsa_idx_qk.sg_in &&
            ((lw.qsa_qkv.lnord_k == 6 || lw.qsa_qkv.lnord_k == 8) ==
             (lw.qsa_idx_qk.lnord_k == 6 || lw.qsa_idx_qk.lnord_k == 8));
        run_linear(lw.qsa_qkv, d_x_, d_x_h_, d_qsa_qkv_tmp_, 1, use_pdl_lin, false);
        run_linear(lw.qsa_idx_qk, d_x_, d_x_h_, d_qsa_idx_tmp_, 1, use_pdl_lin, qsa_reuse);
        launch_q4_qsa_concat_qkv_idx(d_qsa_qkv_tmp_, d_qsa_idx_tmp_, d_qsa_in_, 1, st_);
      } else {
        run_linear(lw.qsa_qkv_idx, d_x_, d_x_h_, d_qsa_in_, 1, use_pdl_lin, false);
      }
      if (p_qsa) mark_b();
      if (p_qsa) mark_a(C_L7_QSA_PREP);
      launch_q4_qsa_prep(
          d_qsa_in_, lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_iq_norm, lw.qsa_ik_norm,
          d_pos0_, 1, max_ctx_, rope_theta_, eps_,
          d_qsa_q_, d_qsa_gate_, d_qsa_iq_,
          lw.k_bf16, lw.v_bf16, lw.rotg4,
          lw.idx_kp_fp8, lw.idx_kp_sc, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len,
          st_, nullptr, nullptr, nullptr, rope_delta_);
      if (p_qsa) mark_b();
      if (p_qsa) mark_a(C_L7_QSA_ATTN);
      if (sparse_now) {
        launch_q4_qsa_index_select(d_qsa_iq_, lw.idx_kp_fp8, lw.idx_kp_sc, d_pos0_, 1, max_groups_cap,
                                   d_sel_idx_, d_idx_scores_, st_);
      }
      launch_q4_qsa_attn(d_qsa_q_, d_qsa_gate_, lw.k_bf16, lw.v_bf16, lw.rotg4,
                         sparse_now ? d_sel_idx_ : nullptr, d_pos0_, 1, max_ctx_,
                         d_qsa_pm_, d_qsa_pl_, d_qsa_po_, d_qsa_out_, d_qsa_out_h_, st_);
      if (p_qsa) mark_b();
      if (p_qsa) mark_a(C_L7_QSA_O_HC);
      run_out_hc_combine(lw.qsa_o, d_qsa_out_, d_qsa_out_h_, attn_hc_desc, 1, use_pdl_lin, /*act_prepped=*/false, i);
      if (p_qsa) mark_b();
    }

    run_hc_pre(lw.mlp_hc_down, &lw.mlp_hc_inj, lw.mlp_hc_up,
               d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_, d_x_, d_x_h_, d_hc_inj_, 1, use_pdl_hc);

    const float* next_norm = (i + 1 < L_) ? (!layers_[i + 1].has_ple ? layers_[i + 1].attn_hc_norm : nullptr) : final_hc_norm_;
    float* next_Hn = next_norm ? d_Hn_ : nullptr;

    if (p_gdn) mark_a(C_L4_MOE_ROUTER);
    const int8_t* sg_in_opt = (lw.moe_is_lnord && lw.moe_router.dtype == DT_BF16) ? lw.moe_lnord.sg_in_w13 : nullptr;
    const bool pre_rot = (sg_in_opt != nullptr);
    launch_q4_moe_router_route(lw.moe_router, d_x_, lw.sh_gate, d_rlog_, d_eid_, d_ew_, d_sh_g_,
                               1, 256, 8, H_, st_, sg_in_opt,
                               pre_rot ? moe_lnord_ws_.d_qx_in : nullptr,
                               pre_rot ? moe_lnord_ws_.d_alpha_in : nullptr);
    if (p_gdn) mark_b();
    if (p_gdn) mark_a(C_L4_MOE_W13_W2);
    const bool do_steer_ffn = steer_.has_ffn(i);
    const bool allow_lnord_hc = !do_steer_ffn || kLnordHcSteering;
    const bool overlap_sh_q8 =
        (allow_lnord_hc && lw.moe_is_lnord && i >= ple_layer_idx_ &&
         lw.sh_gu.dtype == DT_Q8_32 && lw.sh_down.dtype == DT_Q8_32 && lw.sh_gate != nullptr);
    if (overlap_sh_q8) {
      ck(cudaEventRecord(ev_ple_start_, st_), "prof sh_q8 fork rec");
      ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "prof sh_q8 fork wait");
      ck(q4_dense_quant_q8(d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, lw.sh_gu.cols, use_pdl_lin, st_ple_), "prof sh_gu_quant_q8");
      ck(q4_dense_gemv_q8(as_q8_view(lw.sh_gu), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_gu_, 1, use_pdl_lin, st_ple_), "prof sh_gu_q8");
      launch_q4_shared_swiglu_q8(d_sh_gu_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, 512, lw.sh_gu_contiguous, st_ple_);
      ck(q4_dense_gemv_q8(as_q8_view(lw.sh_down), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, 1, use_pdl_lin, st_ple_), "prof sh_down_q8");
      ck(cudaEventRecord(ev_ple_done_, st_ple_), "prof sh_q8 join rec");
    }
    bool mlp_hc_done = false;
    if (lw.moe_is_lnord) {
      const bool fuse_lnord_sh9 =
          allow_lnord_hc &&
          is_lnord_dtype(lw.sh_gu.dtype) && is_lnord_dtype(lw.sh_down.dtype) &&
          lw.sh_gu_contiguous &&
          (lw.sh_gu.lnord_k == 6 || lw.sh_gu.lnord_k == 8) &&
          (lw.sh_gu.lnord_k == lw.sh_down.lnord_k) &&
          (lw.sh_gu.sg_in == lw.moe_lnord.sg_in_w13) &&
          (lw.sh_gu.sg_out != nullptr) &&
          (lw.sh_down.sg_in == lw.moe_lnord.sg_in_w2) &&
          (lw.sh_down.sg_out == lw.moe_lnord.sg_out_w2);
      if (fuse_lnord_sh9) {
        Q4MoeLnordShared sh{};
        sh.enabled   = true;
        sh.K_sh      = lw.sh_gu.lnord_k;
        sh.gu_lno    = static_cast<const uint4*>(lw.sh_gu.data);
        sh.gu_lut8   = lw.sh_gu.lut8;
        sh.gu_tau    = static_cast<const float*>(lw.sh_gu.scale);
        sh.down_lno  = static_cast<const uint4*>(lw.sh_down.data);
        sh.down_lut8 = lw.sh_down.lut8;
        sh.down_tau  = static_cast<const float*>(lw.sh_down.scale);
        sh.sh_g      = d_sh_g_;
        Q4MoeLnordHcDesc mlp_hc{};
        if (do_steer_ffn) mlp_hc.steer = {&steer_, i, d_y_};
        mlp_hc.H           = d_H_;
        mlp_hc.inj4        = d_hc_inj_;
        mlp_hc.next_w1p    = next_norm;
        mlp_hc.Hn_next     = next_Hn;
        mlp_hc.Hn_h_next   = next_Hn ? hn_h_dst : nullptr;
        mlp_hc.Hn_qx_next  = next_Hn ? hn_qx_dst : nullptr;
        mlp_hc.Hn_xsc_next = next_Hn ? hn_xsc_dst : nullptr;
        mlp_hc.eps         = eps_;
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, &sh, &mlp_hc, nullptr,
                                   1, 8, pre_rot, moe_lnord_ws_, st_);
        mlp_hc_done = true;
      } else if (allow_lnord_hc && lw.sh_down.dtype == DT_Q8_32 && lw.sh_gate != nullptr) {
        if (!overlap_sh_q8) {
          run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, 1, use_pdl_lin);
          launch_q4_shared_swiglu_q8(d_sh_gu_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, 1, 512, lw.sh_gu_contiguous, st_);
          ck(q4_dense_gemv_q8(as_q8_view(lw.sh_down), dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, 1, use_pdl_lin, st_), "prof sh_down_q8");
        }
        Q4MoeLnordHcDesc mlp_hc{};
        if (do_steer_ffn) mlp_hc.steer = {&steer_, i, d_y_};
        mlp_hc.H            = d_H_;
        mlp_hc.inj4         = d_hc_inj_;
        mlp_hc.next_w1p     = next_norm;
        mlp_hc.Hn_next      = next_Hn;
        mlp_hc.Hn_h_next    = next_Hn ? hn_h_dst : nullptr;
        mlp_hc.Hn_qx_next   = next_Hn ? hn_qx_dst : nullptr;
        mlp_hc.Hn_xsc_next  = next_Hn ? hn_xsc_dst : nullptr;
        mlp_hc.eps          = eps_;
        mlp_hc.sh_out_unrot = d_sh_out_;
        mlp_hc.sh_g_unrot   = d_sh_g_;
        mlp_hc.ev_sh_ready  = overlap_sh_q8 ? ev_ple_done_ : nullptr;
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, &mlp_hc, nullptr,
                                   1, 8, pre_rot, moe_lnord_ws_, st_);
        mlp_hc_done = true;
      } else {
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, nullptr, d_y_,
                                   1, 8, pre_rot, moe_lnord_ws_, st_);
        run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, 1, use_pdl_lin);
        launch_q4_shared_swiglu(d_sh_gu_, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr,
                                1, 512, lw.sh_gu_contiguous, st_);
        run_linear(lw.sh_down, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr, d_sh_out_, 1, use_pdl_lin);
        launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, 1, H_, st_);
      }
    } else {
      const bool fuse_sh = (lw.sh_gu.dtype == DT_NVFP4 && lw.sh_down.dtype == DT_NVFP4);
      launch_q4_moe_nvfp4_fused9(
          d_x_h_, d_eid_, d_ew_, fuse_sh ? d_sh_g_ : nullptr, lw.w13, lw.w13_sc, lw.w13_outer,
          lw.w2, lw.w2_sc, lw.w2_outer,
          fuse_sh ? &lw.sh_gu : nullptr, fuse_sh ? &lw.sh_down : nullptr,
          d_moe_act_h_, d_y_, 1, H_, 512, 8, st_);
      if (!fuse_sh) {
        run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, 1, use_pdl_lin);
        launch_q4_shared_swiglu(d_sh_gu_, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr,
                                1, 512, lw.sh_gu_contiguous, st_);
        run_linear(lw.sh_down, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr, d_sh_out_, 1, use_pdl_lin);
        launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, 1, H_, st_);
      }
    }
    if (p_gdn) mark_b();

    if (!mlp_hc_done) {
      if (p_gdn) mark_a(C_L4_MLP_HC_COMB);
      if (do_steer_ffn) steer_.apply_ffn(i, d_y_, 1, st_);
      launch_q4_hc_combine_norm(d_H_, d_y_, d_hc_inj_, next_norm,
                                next_Hn, next_Hn ? hn_h_dst : nullptr,
                                next_Hn ? hn_qx_dst : nullptr, next_Hn ? hn_xsc_dst : nullptr,
                                1, H_, hc_, eps_, st_);
      if (p_gdn) mark_b();
    }
  }

  mark_a(C_FINAL_HC);
  run_hc_pre(final_hc_down_, nullptr, final_hc_up_,
             d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_, d_x_, d_x_h_, nullptr, 1, use_pdl_hc);
  mark_b();

  mark_a(C_LM_HEAD_ARGMAX);
  if (lm_head_.dtype == DT_NVFP4) {
    ck(q4_lm_head_argmax_nvfp4(dt_ws_, as_nvfp4_view(lm_head_), d_x_h_, d_tok_out_, nullptr, d_logits_, use_pdl_arg, st_), "prof lmhead_nvfp4");
  } else if (lm_head_.dtype == DT_Q8_32) {
    ck(q4_lm_head_argmax_q8(dt_ws_, as_q8_view(lm_head_), d_x_, d_tok_out_, nullptr, d_logits_, use_pdl_arg, st_), "prof lmhead_q8");
  } else if (lm_head_.dtype == DT_LNORD_K8) {
    ck(q4_lm_head_argmax_lnord_k8(dt_ws_, as_lnord_view(lm_head_), d_x_, d_tok_out_, nullptr, d_logits_, use_pdl_arg, st_), "prof lmhead_lnord");
  } else {
    run_linear(lm_head_, d_x_, d_x_h_, d_logits_, 1, use_pdl_lin);
    launch_q4_argmax(d_logits_, V_, d_arg_val_, d_arg_idx_, d_tok_out_, st_);
  }
  mark_b();

  ck(cudaEventRecordWithFlags(step_end, st_, cudaEventRecordExternal), "stepEnd");
  prof_cg.end_and_instantiate(&prof_exec, "profEndCapture", "profInstantiate");

  double acc_ms[C_NUM] = {};
  double tot_wall_ms = 0.0;
  int32_t tok = 1000;
  for (int it = -4; it < iters; ++it) {
    ck(cudaMemcpyAsync(d_ids_, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "p id");
    ck(cudaMemcpyAsync(d_pos0_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "p pos0");
    if (ple_is_mmap_) stage_ple_mmap_async(&tok, 1);
    ck(cudaGraphLaunch(prof_exec, st_), "profLaunch");
    ck(cudaStreamSynchronize(st_), "profSync");
    ple_stage_busy_ = false;
    pos_ += 1;
    if (it < 0) continue;
    float sms = 0.0f;
    ck(cudaEventElapsedTime(&sms, step_start, step_end), "stepElapsed");
    tot_wall_ms += sms;
    for (const auto& sp : spans) {
      float ms = 0.0f;
      ck(cudaEventElapsedTime(&ms, sp.a, sp.b), "spanElapsed");
      acc_ms[sp.cat] += ms;
    }
  }
  const double avg_wall = tot_wall_ms / iters;
  double proj_tot = 0.0;
  std::printf("\n=== v12-UltraFused M=1 CUDA Graph Breakdown (avg over %d steps, wall=%.3f ms -> %.1f tok/s) ===\n",
              iters, avg_wall, 1000.0 / avg_wall);
  for (int c = 0; c < C_NUM; ++c) {
    const double one_us = (acc_ms[c] / iters) * 1000.0;
    const double est_ms = (acc_ms[c] / iters) * kMult[c];
    proj_tot += est_ms;
    std::printf("  %-30s : %6.2f us/call | est %6.3f ms/tok (%5.1f%%)\n",
                kNames[c], one_us, est_ms, 100.0 * est_ms / avg_wall);
  }
  std::printf("  %-30s : est_sum = %.3f ms vs actual_wall = %.3f ms\n", "TOTAL", proj_tot, avg_wall);
  std::fflush(stdout);

  cudaGraphExecDestroy(prof_exec);
  for (auto& sp : spans) { cudaEventDestroy(sp.a); cudaEventDestroy(sp.b); }
  cudaEventDestroy(step_start);
  cudaEventDestroy(step_end);
}

void EngineQwen4::profile_verify_m8(int iters) {
  if (iters <= 0 || int64_t(pos_) + 4LL * iters + 20 > kv_limit_)
    throw std::invalid_argument("profile_verify_m8 exceeds max_ctx");
  reserve_kv(pos_ + 4 * iters + 20);
  frontier_logits_.invalidate();
  ensure_verify_buffers();
  if (!graph_allowed_ || loop_.on) {
    cudaEvent_t step_start = nullptr, step_end = nullptr, c_start = nullptr, c_end = nullptr;
    ck(cudaEventCreate(&step_start), "m8 evStart");
    ck(cudaEventCreate(&step_end), "m8 evEnd");
    ck(cudaEventCreate(&c_start), "m8 cStart");
    ck(cudaEventCreate(&c_end), "m8 cEnd");
    double tot_wall_ms = 0.0, tot_commit_ms = 0.0, tot_draft_ms = 0.0;
    int32_t ids8[8] = {1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007};
    const int32_t n_commit_test = 4;
    for (int it = -4; it < iters; ++it) {
      if (dflash_) {
        Q4DFlash2::set_two_ints_async(d_ids_, ids8[0], d_pos0_, pos_, st_);
        ck(cudaEventRecord(c_start, st_), "drStart");
        dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), false);
        ck(cudaEventRecord(c_end, st_), "drEnd");
        ck(cudaEventSynchronize(c_end), "drSync");
        if (it >= 0) { float dms = 0.0f; ck(cudaEventElapsedTime(&dms, c_start, c_end), "drEl"); tot_draft_ms += dms; }
      }
      const bool sparse_now = q4_qsa_is_sparse(pos_ + 7);
      const int max_groups_cap = sparse_now ? std::min((max_ctx_ + 3) / 4, (((pos_ + 8) / 4 + 4095) / 4096) * 4096) : 0;
      ck(cudaMemcpyAsync(d_ids_, ids8, 8 * sizeof(int32_t), cudaMemcpyHostToDevice, st_), "m8 ids");
      ck(cudaMemcpyAsync(d_pos0_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "m8 pos0");
      if (ple_is_mmap_) stage_ple_mmap_async(ids8, 8);
      ck(cudaEventRecord(step_start, st_), "m8 stepStart");
      forward_tokens(8, true, nullptr, max_groups_cap, /*verify_m8=*/true);
      ck(cudaEventRecord(step_end, st_), "m8 stepEnd");
      ck(cudaStreamSynchronize(st_), "m8 profSync");
      ple_stage_busy_ = false;
      if (it >= 0) { float sms = 0.0f; ck(cudaEventElapsedTime(&sms, step_start, step_end), "m8 stepEl"); tot_wall_ms += sms; }
      Q4DFlash2::set_int_async(d_n_commit_, n_commit_test, st_);
      ck(cudaEventRecord(c_start, st_), "cmStart");
      if (n_gdn_total_ > 0) {
        launch_q4_gdn_commit_all(d_ver_gdn_q8_, d_ver_gdn_k8_, d_ver_gdn_v8_,
                                 d_ver_gdn_b8_, d_ver_gdn_g8_, d_gdn_S_pool_, d_n_commit_, n_gdn_total_, st_);
        launch_q4_gdn_conv_commit_all(d_ver_gdn_qkvz8_, d_gdn_conv_pool_, d_n_commit_, n_gdn_total_, st_);
      }
      if (n_qsa_total_ > 0) {
        launch_q4_qsa_restore_all(d_qsa_metas_, d_pos0_, d_n_commit_, n_qsa_total_, st_);
      }
      launch_q4_ple_commit_all(
          (ple_layer_idx_ >= 0) ? layers_[ple_layer_idx_].ple_conv_st : nullptr,
          d_ple_gvn_, d_ids_, d_ple_ctx2_, d_n_commit_, st_);
      if (loop_.on) {
        launch_q4_loop_think_commit(loop_.d_row_think_mask, d_n_commit_, loop_.d_think_state, st_);
      }
      if (dflash_) dflash_->record_commit_kv_dyn(d_n_commit_, d_pos0_, st_);
      ck(cudaEventRecord(c_end, st_), "cmEnd");
      ck(cudaEventSynchronize(c_end), "cmSync");
      if (it >= 0) { float cms = 0.0f; ck(cudaEventElapsedTime(&cms, c_start, c_end), "cmEl"); tot_commit_ms += cms; }
      if (dflash_) dflash_->set_kv_pos(pos_ + n_commit_test);
      pos_ += n_commit_test;
    }
    const double avg_wall = tot_wall_ms / std::max(1, iters);
    const double avg_com  = tot_commit_ms / std::max(1, iters);
    const double avg_dr   = tot_draft_ms / std::max(1, iters);
    std::printf("\n=== M=8 Verify Non-Graph Safe Profile (%s, avg over %d rounds, verify=%.3f ms | commit=%.3f ms | draft=%.3f ms | total=%.3f ms/rnd) ===\n",
                backend_tag_.c_str(), iters, avg_wall, avg_com, avg_dr, avg_wall + avg_com + avg_dr);
    hybrid_.print_stats(stdout);
    std::fflush(stdout);
    cudaEventDestroy(c_start);
    cudaEventDestroy(c_end);
    cudaEventDestroy(step_start);
    cudaEventDestroy(step_end);
    return;
  }
  ensure_commit_graph();
  enum Cat {
    C_L4_HC_PRE = 0,
    C_L4_GDN_QKVZ_AB,
    C_L4_GDN_CONV_L2,
    C_L4_GDN_STATE,
    C_L4_GDN_NORM,
    C_L4_GDN_OUT_HC,
    C_L4_MOE_ROUTER,
    C_L4_MOE_W13_W2,
    C_L4_MLP_HC_COMB,
    C_L7_QSA_QKV,
    C_L7_QSA_PREP,
    C_L7_QSA_ATTN,
    C_L7_QSA_O_HC,
    C_FINAL_HC,
    C_LM_HEAD_M8,
    C_NUM
  };
  static const char* kNames[C_NUM] = {
      "M8 L4: HC_pre 8x (x80)",       "M8 L4: gdn.qkvz+ab (x30)",
      "M8 L4: gdn.conv+l2 (x30)",    "M8 L4: gdn.state_m8 (x30)",
      "M8 L4: gdn.norm_gate (x30)",  "M8 L4: gdn.out+HC (x30)",
      "M8 L4: moe.router (x40)",     "M8 L4: moe.w13+w2+sh (x40)",
      "M8 L4: mlp HC_comb (x40)",    "M8 L7: qsa.qkv_idx (x10)",
      "M8 L7: qsa.prep (x10)",       "M8 L7: qsa.attn (x10)",
      "M8 L7: qsa.o+HC (x10)",       "M8 Final HC (x1)",
      "M8 LM Head+Argmax 1020 (x1)"
  };
  static const int kMult[C_NUM] = {80, 30, 30, 30, 30, 30, 40, 40, 40, 10, 10, 10, 10, 1, 1};

  struct EvSpan { cudaEvent_t a, b; int cat; };
  std::vector<EvSpan> spans;
  auto alloc_ev = []() { cudaEvent_t e; ck(cudaEventCreate(&e), "evCreate"); return e; };

  cudaEvent_t step_start = alloc_ev();
  cudaEvent_t step_end = alloc_ev();
  const int pmask = q4_get_pdl_mask();
  const bool use_pdl_hc = ((pmask & 1) != 0);
  __half* hn_h_dst = (hc_is_nvfp4_ || hc_is_mxfp8_) ? d_Hn_h_ : nullptr;
  int32_t* hn_qx_dst = hc_is_q8_ ? d_Hn_qx_ : nullptr;
  float* hn_xsc_dst = hc_is_q8_ ? d_Hn_xsc_ : nullptr;
  const int T = 8;
  const bool sparse_now = q4_qsa_is_sparse(pos_ + T - 1);
  const int max_groups_cap = sparse_now ? std::min((max_ctx_ + 3) / 4, (((pos_ + T) / 4 + 4095) / 4096) * 4096) : 0;

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t prof_exec = nullptr;
  Q4GraphCaptureGuard prof_cg(st_);
  auto mark_a = [&](int cat) {
    spans.push_back({alloc_ev(), alloc_ev(), cat});
    ck(cudaEventRecordWithFlags(spans.back().a, st_, cudaEventRecordExternal), "m8 evA");
  };
  auto mark_b = [&]() {
    ck(cudaEventRecordWithFlags(spans.back().b, st_, cudaEventRecordExternal), "m8 evB");
  };

  prof_cg.begin(cudaStreamCaptureModeRelaxed, "m8 profBeginCapture");
  ck(cudaEventRecordWithFlags(step_start, st_, cudaEventRecordExternal), "m8 stepStart");

  if (n_qsa_total_ > 0) launch_q4_qsa_rotg4_snap_all(d_qsa_metas_, d_pos0_, n_qsa_total_, st_);
  if (!ple_is_mmap_) {
    ck(cudaEventRecord(ev_ple_start_, st_), "m8 rec ple_start");
    ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "m8 wait ple_start");
    launch_q4_ple_hash_gather(ple_meta_, d_ids_, d_ple_ctx2_, d_ple_emb_, d_ple_emb_h_, T, st_ple_, false);
    ck(cudaEventRecord(ev_ple_done_, st_ple_), "m8 rec ple_done");
  }
  launch_q4_embed_broadcast(embed_, d_ids_, d_H_, T, st_);
  if (L_ > 0) {
    launch_q4_hc_norm(d_H_, layers_[0].attn_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, T, H_, hc_, eps_, st_);
  }

  for (int i = 0; i < L_; ++i) {
    auto& lw = layers_[i];
    const bool p_gdn = (i == 4);
    const bool p_qsa = (i == 7);
    if (dflash_ && dflash_tap_mode_ == 0 && dflash_->is_tap_layer(i)) dflash_->capture_tap(i, d_H_, T, 0);
    if (lw.has_ple) {
      if (!ple_is_mmap_) {
        ck(cudaStreamWaitEvent(st_, ev_ple_done_, 0), "m8 wait ple_done");
      }
      const bool ple_reuse =
          is_lnord_dtype(lw.ple_key.dtype) && is_lnord_dtype(lw.ple_val.dtype) &&
          lw.ple_key.sg_in == lw.ple_val.sg_in &&
          ((lw.ple_key.lnord_k == 6 || lw.ple_key.lnord_k == 8) ==
           (lw.ple_val.lnord_k == 6 || lw.ple_val.lnord_k == 8));
      run_linear(lw.ple_key, d_ple_emb_, d_ple_emb_h_, d_ple_k_, T, false, false);
      run_linear(lw.ple_val, d_ple_emb_, d_ple_emb_h_, d_ple_v_, T, false, ple_reuse);
      launch_q4_ple_gate_conv(d_H_, d_ple_k_, d_ple_v_, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                              lw.ple_conv1d, lw.ple_conv_st, d_ple_gv_, d_ple_gvn_, T, eps_, st_, false);
      launch_q4_hc_norm(d_H_, lw.attn_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, T, H_, hc_, eps_, st_);
    }

    if (p_gdn) mark_a(C_L4_HC_PRE);
    run_hc_pre(lw.attn_hc_down, &lw.attn_hc_inj, lw.attn_hc_up,
               d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_, d_x_, d_x_h_, d_hc_inj_, T, use_pdl_hc);
    if (p_gdn) mark_b();
    if (dflash_) {
      if (dflash_tap_mode_ == 4 && i > 0 && dflash_->is_tap_layer(i - 1)) {
        dflash_->capture_tap_1stream(i - 1, d_x_, T, 0);
      } else if (dflash_tap_mode_ == 5 && i > 0 && dflash_->is_tap_layer(i - 1)) {
        dflash_->capture_tap(i - 1, d_Hn_, T, 0);
      } else if (dflash_tap_mode_ == 2 && dflash_->is_tap_layer(i)) {
        dflash_->capture_tap_1stream(i, d_x_, T, 0);
      }
    }

    Q4HcCombineNormDesc attn_hc_desc{
        d_H_, d_hc_inj_, lw.mlp_hc_norm, d_Hn_, hn_h_dst, hn_qx_dst, hn_xsc_dst, eps_};

    if (!lw.is_qsa) {
      if (p_gdn) mark_a(C_L4_GDN_QKVZ_AB);
      if (is_lnord_dtype(lw.gdn_qkvz.dtype) &&
          (lw.gdn_qkvz.lnord_k == 6 || lw.gdn_qkvz.lnord_k == 8) &&
          lw.gdn_qkvz.sg_out != nullptr && lw.gdn_ab.dtype == DT_BF16) {
        const bool pdl_lno = ((pmask & 8) != 0);
        ck(q4_dense_gemv_lnord(dt_ws_, as_lnord_view(lw.gdn_qkvz), d_x_, d_qkvz_, T, false, pdl_lno, st_), "m8 gdn_qkvz_lno");
        launch_q4_lnord_rot_out_gdn_ab(d_qkvz_, lw.gdn_qkvz.sg_out,
                                       static_cast<const uint16_t*>(lw.gdn_ab.data), d_x_, d_ab_, T, st_);
      } else {
        run_linear(lw.gdn_qkvz, d_x_, d_x_h_, d_qkvz_, T, false);
        launch_q4_linear(lw.gdn_ab, d_x_, d_x_h_, d_ab_, T, st_);
      }
      if (p_gdn) mark_b();
      if (p_gdn) mark_a(C_L4_GDN_CONV_L2);
      float* qkvz8_dst = d_ver_gdn_qkvz8_ + size_t(lw.gdn_idx) * 8ull * 8192;
      float* q_dst = d_ver_gdn_q8_ + size_t(lw.gdn_idx) * 8ull * 2048;
      float* k_dst = d_ver_gdn_k8_ + size_t(lw.gdn_idx) * 8ull * 2048;
      float* v_dst = d_ver_gdn_v8_ + size_t(lw.gdn_idx) * 8ull * 4096;
      float* b_dst = d_ver_gdn_b8_ + size_t(lw.gdn_idx) * 8ull * 32;
      float* g_dst = d_ver_gdn_g8_ + size_t(lw.gdn_idx) * 8ull * 32;
      launch_q4_gdn_conv_l2_ab(d_qkvz_, d_ab_, lw.gdn_conv1d, lw.gdn_conv_st, lw.gdn_A_log, lw.gdn_dt_bias,
                               q_dst, k_dst, v_dst, b_dst, g_dst, T, st_, false, qkvz8_dst);
      if (p_gdn) mark_b();
      if (p_gdn) mark_a(C_L4_GDN_STATE);
      launch_q4_gdn_state(q_dst, k_dst, v_dst, b_dst, g_dst, lw.gdn_S, d_gcore_, T, st_, false);
      if (p_gdn) mark_b();
      if (is_lnord_dtype(lw.gdn_out.dtype) &&
          (lw.gdn_out.lnord_k == 6 || lw.gdn_out.lnord_k == 8) && lw.gdn_out.sg_in != nullptr) {
        if (p_gdn) mark_a(C_L4_GDN_NORM);
        launch_q4_gdn_norm_gate_lnord_rot(d_gcore_, d_qkvz_, lw.gdn_norm, lw.gdn_out.sg_in,
                                          dt_ws_.d_lno_qx, dt_ws_.d_lno_alpha, T, eps_, st_);
        if (p_gdn) mark_b();
        if (p_gdn) mark_a(C_L4_GDN_OUT_HC);
        run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, T, false, true, i);
        if (p_gdn) mark_b();
      } else if (lw.gdn_out.dtype == DT_Q8_32) {
        if (p_gdn) mark_a(C_L4_GDN_NORM);
        launch_q4_gdn_norm_gate_q8(d_gcore_, d_qkvz_, lw.gdn_norm, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, eps_, st_);
        if (p_gdn) mark_b();
        if (p_gdn) mark_a(C_L4_GDN_OUT_HC);
        run_out_hc_combine(lw.gdn_out, d_gout_, nullptr, attn_hc_desc, T, false, true, i);
        if (p_gdn) mark_b();
      } else {
        if (p_gdn) mark_a(C_L4_GDN_NORM);
        launch_q4_gdn_norm_gate(d_gcore_, d_qkvz_, lw.gdn_norm, d_gout_, d_gout_h_, T, eps_, st_);
        if (p_gdn) mark_b();
        if (p_gdn) mark_a(C_L4_GDN_OUT_HC);
        run_out_hc_combine(lw.gdn_out, d_gout_, d_gout_h_, attn_hc_desc, T, false, false, i);
        if (p_gdn) mark_b();
      }
    } else {
      if (p_qsa) mark_a(C_L7_QSA_QKV);
      if (lw.qsa_split_qkv) {
        const bool qsa_reuse =
            is_lnord_dtype(lw.qsa_qkv.dtype) && is_lnord_dtype(lw.qsa_idx_qk.dtype) &&
            lw.qsa_qkv.sg_in == lw.qsa_idx_qk.sg_in &&
            ((lw.qsa_qkv.lnord_k == 6 || lw.qsa_qkv.lnord_k == 8) ==
             (lw.qsa_idx_qk.lnord_k == 6 || lw.qsa_idx_qk.lnord_k == 8));
        run_linear(lw.qsa_qkv, d_x_, d_x_h_, d_qsa_qkv_tmp_, T, false, false);
        run_linear(lw.qsa_idx_qk, d_x_, d_x_h_, d_qsa_idx_tmp_, T, false, qsa_reuse);
        launch_q4_qsa_concat_qkv_idx(d_qsa_qkv_tmp_, d_qsa_idx_tmp_, d_qsa_in_, T, st_);
      } else {
        run_linear(lw.qsa_qkv_idx, d_x_, d_x_h_, d_qsa_in_, T, false, false);
      }
      if (p_qsa) mark_b();
      if (p_qsa) mark_a(C_L7_QSA_PREP);
      const size_t row_offset = size_t(lw.qsa_idx) * kVerMaxT;
      float* idx_k_s = d_ver_idx_k_snap_ + row_offset * 128;
      int32_t* idx_m_s = d_ver_idx_m_snap_ + row_offset * 2;
      launch_q4_qsa_prep(
          d_qsa_in_, lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_iq_norm, lw.qsa_ik_norm,
          d_pos0_, T, max_ctx_, rope_theta_, eps_,
          d_qsa_q_, d_qsa_gate_, d_qsa_iq_,
          lw.k_bf16, lw.v_bf16, lw.rotg4,
          lw.idx_kp_fp8, lw.idx_kp_sc, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len,
          st_, idx_k_s, idx_m_s, nullptr, rope_delta_);
      if (p_qsa) mark_b();
      if (p_qsa) mark_a(C_L7_QSA_ATTN);
      if (sparse_now) {
        launch_q4_qsa_index_select(d_qsa_iq_, lw.idx_kp_fp8, lw.idx_kp_sc, d_pos0_, T, max_groups_cap,
                                   d_sel_idx_, d_idx_scores_, st_);
      }
      launch_q4_qsa_attn(d_qsa_q_, d_qsa_gate_, lw.k_bf16, lw.v_bf16, lw.rotg4,
                         sparse_now ? d_sel_idx_ : nullptr, d_pos0_, T, max_ctx_,
                         d_qsa_pm_, d_qsa_pl_, d_qsa_po_, d_qsa_out_, d_qsa_out_h_, st_,
                         nullptr, nullptr, 0, nullptr, false,
                         lw.rotg4.enabled ? qsa_ring_snapshot(lw.qsa_idx) : Q4QsaRingSnapshot{});
      if (p_qsa) mark_b();
      if (p_qsa) mark_a(C_L7_QSA_O_HC);
      run_out_hc_combine(lw.qsa_o, d_qsa_out_, d_qsa_out_h_, attn_hc_desc, T, false, false, i);
      if (p_qsa) mark_b();
    }

    run_hc_pre(lw.mlp_hc_down, &lw.mlp_hc_inj, lw.mlp_hc_up,
               d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_, d_x_, d_x_h_, d_hc_inj_, T, use_pdl_hc);

    const float* next_norm = (i + 1 < L_) ? (!layers_[i + 1].has_ple ? layers_[i + 1].attn_hc_norm : nullptr) : final_hc_norm_;
    float* next_Hn = next_norm ? d_Hn_ : nullptr;

    if (p_gdn) mark_a(C_L4_MOE_ROUTER);
    const int8_t* sg_in_opt = (lw.moe_is_lnord && lw.moe_router.dtype == DT_BF16) ? lw.moe_lnord.sg_in_w13 : nullptr;
    const bool pre_rot = (sg_in_opt != nullptr);
    const bool pre_grp = (lw.moe_is_lnord && lw.moe_router.dtype == DT_BF16);
    launch_q4_moe_router_route(lw.moe_router, d_x_, lw.sh_gate, d_rlog_, d_eid_, d_ew_, d_sh_g_,
                               T, 256, 8, H_, st_, sg_in_opt,
                               pre_rot ? moe_lnord_ws_.d_qx_in : nullptr,
                               pre_rot ? moe_lnord_ws_.d_alpha_in : nullptr,
                               pre_grp ? moe_lnord_ws_.d_gcount : nullptr,
                               pre_grp ? moe_lnord_ws_.d_gexp : nullptr,
                               pre_grp ? moe_lnord_ws_.d_goff : nullptr,
                               pre_grp ? moe_lnord_ws_.d_gpairs : nullptr
#if defined(YSKN_HIP_RDNA4)
                               , (T == 1) ? (dt_ws_.d_bar + 9 * Q4DenseTurboWorkspace::kBarStride) : nullptr
#endif
                               );
    if (p_gdn) mark_b();
    if (p_gdn) mark_a(C_L4_MOE_W13_W2);
    const bool do_steer_ffn = steer_.has_ffn(i);
    const bool allow_lnord_hc = !do_steer_ffn || kLnordHcSteering;
    const bool overlap_sh_q8 =
        (allow_lnord_hc && lw.moe_is_lnord && i >= ple_layer_idx_ &&
         lw.sh_gu.dtype == DT_Q8_32 && lw.sh_down.dtype == DT_Q8_32 && lw.sh_gate != nullptr);
    if (overlap_sh_q8) {
      ck(cudaEventRecord(ev_ple_start_, st_), "m8 sh_q8 fork rec");
      ck(cudaStreamWaitEvent(st_ple_, ev_ple_start_, 0), "m8 sh_q8 fork wait");
      ck(q4_dense_quant_q8(d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, lw.sh_gu.cols, (pmask & 8) != 0, st_ple_), "m8 sh_gu_quant_q8");
      launch_q4_linear_tc_m8(lw.sh_gu, d_x_, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_gu_, T, st_ple_, false);
      launch_q4_shared_swiglu_q8(d_sh_gu_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, 512, lw.sh_gu_contiguous, st_ple_);
      launch_q4_linear_tc_m8(lw.sh_down, nullptr, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, T, st_ple_, false);
      ck(cudaEventRecord(ev_ple_done_, st_ple_), "m8 sh_q8 join rec");
    }
    bool mlp_hc_done = false;
    if (lw.moe_is_lnord) {
      const bool fuse_lnord_sh9 =
          allow_lnord_hc &&
          is_lnord_dtype(lw.sh_gu.dtype) && is_lnord_dtype(lw.sh_down.dtype) &&
          lw.sh_gu_contiguous &&
          (lw.sh_gu.lnord_k == 6 || lw.sh_gu.lnord_k == 8) &&
          (lw.sh_gu.lnord_k == lw.sh_down.lnord_k) &&
          (lw.sh_gu.sg_in == lw.moe_lnord.sg_in_w13) &&
          (lw.sh_gu.sg_out != nullptr) &&
          (lw.sh_down.sg_in == lw.moe_lnord.sg_in_w2) &&
          (lw.sh_down.sg_out == lw.moe_lnord.sg_out_w2);
      if (fuse_lnord_sh9) {
        Q4MoeLnordShared sh{};
        sh.enabled   = true;
        sh.K_sh      = lw.sh_gu.lnord_k;
        sh.gu_lno    = static_cast<const uint4*>(lw.sh_gu.data);
        sh.gu_lut8   = lw.sh_gu.lut8;
        sh.gu_tau    = static_cast<const float*>(lw.sh_gu.scale);
        sh.down_lno  = static_cast<const uint4*>(lw.sh_down.data);
        sh.down_lut8 = lw.sh_down.lut8;
        sh.down_tau  = static_cast<const float*>(lw.sh_down.scale);
        sh.sh_g      = d_sh_g_;
        Q4MoeLnordHcDesc mlp_hc{};
        if (do_steer_ffn) mlp_hc.steer = {&steer_, i, d_y_};
        mlp_hc.H           = d_H_;
        mlp_hc.inj4        = d_hc_inj_;
        mlp_hc.next_w1p    = next_norm;
        mlp_hc.Hn_next     = next_Hn;
        mlp_hc.Hn_h_next   = next_Hn ? hn_h_dst : nullptr;
        mlp_hc.Hn_qx_next  = next_Hn ? hn_qx_dst : nullptr;
        mlp_hc.Hn_xsc_next = next_Hn ? hn_xsc_dst : nullptr;
        mlp_hc.eps         = eps_;
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, &sh, &mlp_hc, nullptr,
                                   T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
        mlp_hc_done = true;
      } else if (allow_lnord_hc && lw.sh_down.dtype == DT_Q8_32 && lw.sh_gate != nullptr) {
        if (!overlap_sh_q8) {
          run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, T, false);
          launch_q4_shared_swiglu_q8(d_sh_gu_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, 512, lw.sh_gu_contiguous, st_);
          launch_q4_linear_tc_m8(lw.sh_down, nullptr, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, d_sh_out_, T, st_, false);
        }
        Q4MoeLnordHcDesc mlp_hc{};
        if (do_steer_ffn) mlp_hc.steer = {&steer_, i, d_y_};
        mlp_hc.H            = d_H_;
        mlp_hc.inj4         = d_hc_inj_;
        mlp_hc.next_w1p     = next_norm;
        mlp_hc.Hn_next      = next_Hn;
        mlp_hc.Hn_h_next    = next_Hn ? hn_h_dst : nullptr;
        mlp_hc.Hn_qx_next   = next_Hn ? hn_qx_dst : nullptr;
        mlp_hc.Hn_xsc_next  = next_Hn ? hn_xsc_dst : nullptr;
        mlp_hc.eps          = eps_;
        mlp_hc.sh_out_unrot = d_sh_out_;
        mlp_hc.sh_g_unrot   = d_sh_g_;
        mlp_hc.ev_sh_ready  = overlap_sh_q8 ? ev_ple_done_ : nullptr;
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, &mlp_hc, nullptr,
                                   T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
        mlp_hc_done = true;
      } else {
        launch_q4_moe_lnord_fused9(d_x_, d_eid_, d_ew_, lw.moe_lnord, nullptr, nullptr, d_y_,
                                   T, 8, pre_rot, moe_lnord_ws_, st_, pre_grp);
        run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, T, false);
        launch_q4_shared_swiglu(d_sh_gu_, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr,
                                T, 512, lw.sh_gu_contiguous, st_);
        run_linear(lw.sh_down, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr, d_sh_out_, T, false);
        launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, T, H_, st_);
      }
    } else {
      launch_q4_moe_nvfp4_turbo(
          d_x_, d_eid_, d_ew_, lw.w13, lw.w13_sc, lw.w13_outer, lw.w2, lw.w2_sc, lw.w2_outer,
          d_y_, T, H_, 512, 8, moe_turbo_ws_, st_, 2, Q4MoeForcePath::AUTO);
      run_linear(lw.sh_gu, d_x_, d_x_h_, d_sh_gu_, T, false);
      launch_q4_shared_swiglu(d_sh_gu_, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr,
                              T, 512, lw.sh_gu_contiguous, st_);
      run_linear(lw.sh_down, d_sh_act_, lw.sh_down.dtype == DT_NVFP4 ? d_sh_act_h_ : nullptr, d_sh_out_, T, false);
      launch_q4_shared_gate_add(d_x_, lw.sh_gate, d_sh_g_, d_sh_out_, d_y_, T, H_, st_);
    }
    if (p_gdn) mark_b();

    if (!mlp_hc_done) {
      if (p_gdn) mark_a(C_L4_MLP_HC_COMB);
      if (do_steer_ffn) steer_.apply_ffn(i, d_y_, T, st_);
      launch_q4_hc_combine_norm(d_H_, d_y_, d_hc_inj_, next_norm,
                                next_Hn, next_Hn ? hn_h_dst : nullptr,
                                next_Hn ? hn_qx_dst : nullptr, next_Hn ? hn_xsc_dst : nullptr,
                                T, H_, hc_, eps_, st_);
      if (p_gdn) mark_b();
    }
    if (dflash_ && dflash_tap_mode_ == 1 && dflash_->is_tap_layer(i)) dflash_->capture_tap(i, d_H_, T, 0);
  }

  mark_a(C_FINAL_HC);
  run_hc_pre(final_hc_down_, nullptr, final_hc_up_,
             d_Hn_, d_Hn_h_, d_Hn_qx_, d_Hn_xsc_, d_x_, d_x_h_, nullptr, T, use_pdl_hc);
  mark_b();

  mark_a(C_LM_HEAD_M8);
  if (lm_head_.dtype == DT_NVFP4) {
    launch_q4_lm_head_tc_m8_argmax(lm_head_, d_x_, d_x_h_, nullptr, nullptr,
                                   nullptr, d_arg_val_, d_arg_idx_, d_ver_toks_out_, T, st_);
  } else if (lm_head_.dtype == DT_Q8_32) {
    ck(q4_dense_quant_q8(d_x_, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp, T, H_, (pmask & 32) != 0, st_), "m8 quant_q8_lm");
    launch_q4_lm_head_tc_m8_argmax(lm_head_, d_x_, nullptr, dt_ws_.d_qx_tmp, dt_ws_.d_xsc_tmp,
                                   nullptr, d_arg_val_, d_arg_idx_, d_ver_toks_out_, T, st_);
  } else if (lm_head_.dtype == DT_LNORD_K8) {
    ck(q4_lm_head_argmax_lnord_k8_m8(dt_ws_, as_lnord_view(lm_head_), d_x_,
                                     nullptr, d_arg_val_, d_arg_idx_, d_ver_toks_out_, T, st_), "m8 lmhead_lnord");
  } else {
    run_linear(lm_head_, d_x_, d_x_h_, d_logits_8_, T, false);
    launch_q4_argmax_batch(d_logits_8_, V_, T, d_arg_val_, d_arg_idx_, d_ver_toks_out_, st_);
  }
  mark_b();

  ck(cudaEventRecordWithFlags(step_end, st_, cudaEventRecordExternal), "m8 stepEnd");
  prof_cg.end_and_instantiate(&prof_exec, "m8 profEndCapture", "m8 profInstantiate");

  double acc_ms[C_NUM] = {};
  double tot_wall_ms = 0.0;
  double tot_commit_ms = 0.0;
  double tot_draft_ms = 0.0;
  int32_t ids8[8] = {1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007};
  const int32_t n_commit_test = 4;
  ensure_commit_graph();
  cudaEvent_t c_start = alloc_ev(), c_end = alloc_ev();
  for (int it = -4; it < iters; ++it) {
    if (dflash_) {
      Q4DFlash2::set_two_ints_async(d_ids_, ids8[0], d_pos0_, pos_, st_);
      ck(cudaEventRecord(c_start, st_), "drStart");
      dflash_->draft_block_async(d_ids_, d_pos0_, d_ids_ + 1, to_dflash_weight(lm_head_), true);
      ck(cudaEventRecord(c_end, st_), "drEnd");
      ck(cudaEventSynchronize(c_end), "drSync");
      if (it >= 0) { float dms = 0.0f; ck(cudaEventElapsedTime(&dms, c_start, c_end), "drEl"); tot_draft_ms += dms; }
    }
    // Use fixed ids8 for target verify profiling (apples-to-apples with baseline MoE routing!)
    ck(cudaMemcpyAsync(d_ids_, ids8, 8 * sizeof(int32_t), cudaMemcpyHostToDevice, st_), "m8 ids");
    ck(cudaMemcpyAsync(d_pos0_, &pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st_), "m8 pos0");
    if (ple_is_mmap_) stage_ple_mmap_async(ids8, 8);
    ck(cudaGraphLaunch(prof_exec, st_), "m8 profLaunch");
    ck(cudaStreamSynchronize(st_), "m8 profSync");
    ple_stage_busy_ = false;
    if (it >= 0) {
      float sms = 0.0f;
      ck(cudaEventElapsedTime(&sms, step_start, step_end), "m8 stepElapsed");
      tot_wall_ms += sms;
      for (const auto& sp : spans) {
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, sp.a, sp.b), "m8 spanElapsed");
        acc_ms[sp.cat] += ms;
      }
    }
    Q4DFlash2::set_int_async(d_n_commit_, n_commit_test, st_);
    ck(cudaEventRecord(c_start, st_), "cmStart");
    ck(cudaGraphLaunch(commit_graph_, st_), "m8 commitLaunch");
    ck(cudaEventRecord(c_end, st_), "cmEnd");
    ck(cudaEventSynchronize(c_end), "cmSync");
    if (it >= 0) { float cms = 0.0f; ck(cudaEventElapsedTime(&cms, c_start, c_end), "cmEl"); tot_commit_ms += cms; }
    if (dflash_) dflash_->set_kv_pos(pos_ + n_commit_test);
    pos_ += n_commit_test;
  }
  const double avg_wall = tot_wall_ms / iters;
  const double avg_com  = tot_commit_ms / iters;
  const double avg_dr   = tot_draft_ms / iters;
  double proj_tot = 0.0;
  std::printf("\n=== v12-UltraFused M=8 Verify CUDA Graph Breakdown (avg over %d rounds, verify=%.3f ms | commit=%.3f ms | draft=%.3f ms | total=%.3f ms/rnd) ===\n",
              iters, avg_wall, avg_com, avg_dr, avg_wall + avg_com + avg_dr);
  for (int c = 0; c < C_NUM; ++c) {
    const double one_us = (acc_ms[c] / iters) * 1000.0;
    const double est_ms = (acc_ms[c] / iters) * kMult[c];
    proj_tot += est_ms;
    std::printf("  %-30s : %6.2f us/call | est %6.3f ms/rnd (%5.1f%%)\n",
                kNames[c], one_us, est_ms, 100.0 * est_ms / avg_wall);
  }
  std::printf("  %-30s : est_sum = %.3f ms vs actual_verify = %.3f ms (+commit %.3f +draft %.3f = %.3f ms/rnd)\n",
              "TOTAL", proj_tot, avg_wall, avg_com, avg_dr, avg_wall + avg_com + avg_dr);
  hybrid_.print_stats(stdout);
  std::fflush(stdout);

  cudaGraphExecDestroy(prof_exec);
  for (auto& sp : spans) { cudaEventDestroy(sp.a); cudaEventDestroy(sp.b); }
  cudaEventDestroy(c_start);
  cudaEventDestroy(c_end);
  cudaEventDestroy(step_start);
  cudaEventDestroy(step_end);
}

// ---- saved conversation state (yskn_q4_state_*, the conversation cache) -------------------------------------------------------
Q4StateConfig EngineQwen4::state_config() const {
  Q4StateConfig c;
  c.n_gdn = n_gdn_total_;  // the layers of the model, then the extra-pass slots of Looped-Qwen4 (--loop T)
  c.n_qsa = n_qsa_total_;
  c.H = H_;
  c.V = V_;
  c.max_ctx = max_ctx_;
  c.kv_rotg4 = use_rotg4_ ? 1 : 0;
  c.ple_mode = ple_mode();
  c.has_ple_conv = (ple_layer_idx_ >= 0 && ple_layer_idx_ < int(layers_.size()) && layers_[ple_layer_idx_].has_ple) ? 1 : 0;
  c.has_draft = dflash_ ? 1 : 0;
  c.tap_mode = dflash_tap_mode_;
  c.hybrid_on = hybrid_.enabled() ? 1 : 0;
  if (loop_.on) {
    c.loop_passes = loop_.cfg.num_passes;
    c.loop_core_start = loop_.cfg.core_start;
    c.loop_core_end = loop_.cfg.core_end;
    c.loop_think_only = loop_.cfg.cd_think_only ? 1 : 0;
    std::memcpy(&c.loop_omega_bits, &loop_.cfg.cd_omega, sizeof(float));
  }
  c.steer_hash = steer_.steer_hash();
  return c;
}

// Visit each device range in blob order. A null device pointer marks the reserved
// space for unavailable logits. Segment sizes always sum to q4_state_payload_bytes.
template <class F>
void EngineQwen4::state_segments(bool logits_valid, F&& f) const {
  const size_t P = size_t(pos_ > 0 ? pos_ : 0), M = size_t(max_ctx_);
  // the pools hold the base layers [0, n_gdn_base_) and then the extra-pass slots [n_gdn_base_, n_gdn_total_)
  if (n_gdn_total_ > 0) {
    f(d_gdn_S_pool_, size_t(n_gdn_total_) * kQ4GdnSBytes);
    f(d_gdn_conv_pool_, size_t(n_gdn_total_) * kQ4GdnConvBytes);
  }
  if (state_config().has_ple_conv) f(layers_[ple_layer_idx_].ple_conv_st, kQ4PleConvBytes);
  f(d_ple_ctx2_, 2 * sizeof(int32_t));
  // one QSA layer (a base layer or an extra-pass slot: the same buffers, the same layout [2 KV heads, max_ctx])
  auto qsa = [&](const Q4RotG4Layer& rotg4, uint16_t* k_bf16, uint16_t* v_bf16, uint8_t* idx_kp_fp8, float* idx_kp_sc,
                 float* idx_tail_k, int32_t* idx_tail_pos0, int32_t* idx_tail_len) {
    if (rotg4.enabled) {
      for (int h = 0; h < 2; ++h) f(rotg4.kp + (size_t(h) * M) * 128, P * 128);
      for (int h = 0; h < 2; ++h) f(rotg4.vp + (size_t(h) * M) * 128, P * 128);
      for (int h = 0; h < 2; ++h) f(rotg4.ks + size_t(h) * M, P * 8);
      for (int h = 0; h < 2; ++h) f(rotg4.vs + size_t(h) * M, P * 8);
      f(rotg4.ksink, kQ4SinkBytes);
      f(rotg4.vsink, kQ4SinkBytes);
      f(rotg4.kring, kQ4RingBytes);
      f(rotg4.vring, kQ4RingBytes);
      f(rotg4.rtag, kQ4RtagBytes);
    } else {
      for (int h = 0; h < 2; ++h) f(k_bf16 + (size_t(h) * M) * 256, P * 256 * 2);
      for (int h = 0; h < 2; ++h) f(v_bf16 + (size_t(h) * M) * 256, P * 256 * 2);
    }
    f(idx_kp_fp8, (P / 4) * 128);
    f(idx_kp_sc, (P / 4) * 4);
    f(idx_tail_k, 128 * 4);
    f(idx_tail_pos0, 4);
    f(idx_tail_len, 4);
  };
  for (const auto& lw : layers_) {
    if (!lw.is_qsa) continue;
    qsa(lw.rotg4, lw.k_bf16, lw.v_bf16, lw.idx_kp_fp8, lw.idx_kp_sc, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : loop_slots_) {  // Looped-Qwen4: the QSA slots of each extra pass, in pass order
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      qsa(sl.rotg4, sl.k_bf16, sl.v_bf16, sl.idx_kp_fp8, sl.idx_kp_sc, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }
  if (dflash_) {
    for (int l = 0; l < Q4DFlash2::kLayers; ++l) {
      f(dflash_->ring_k(l), Q4DFlash2::kRingBytes);
      f(dflash_->ring_v(l), Q4DFlash2::kRingBytes);
    }
  }
  if (loop_.on) f(loop_.d_think_state, sizeof(int32_t));  // the committed <think> flag (k_q4_loop_think_commit)
  f(logits_valid ? d_logits_ : nullptr, size_t(V_) * sizeof(float));
}

uint64_t EngineQwen4::state_bytes() const {
  if (pos_ < 1) throw Q4StateBadCall("state_bytes: the engine holds no conversation (position 0)");
  return q4_state_blob_bytes(state_config(), pos_);
}

uint64_t EngineQwen4::state_save(void* host, uint64_t cap) {
  if (pos_ < 1) throw Q4StateBadCall("state_save: the engine holds no conversation (position 0)");
  if (rope_delta_ != 0) throw Q4StateBadCall("state_save: multimodal (3D MRoPE) state is not saved");
  const Q4StateConfig cfg = state_config();
  const uint64_t need = q4_state_blob_bytes(cfg, pos_);
  const uint64_t host_n = q4_state_host_bytes(cfg, pos_);
  if (!host || cap < need) throw Q4StateBadCall("state_save: the buffer needs " + std::to_string(need) + " bytes");
  if (hybrid_.enabled() && hybrid_.history_size() != pos_)
    throw Q4StateBadCall("state_save: the lookup history (" + std::to_string(hybrid_.history_size()) +
                         " tokens) is not the conversation (" + std::to_string(pos_) + ")");
  // quiescent point: the commit of a speculative round (st_ple_) and the PLE staging are over
  const bool logits_valid = has_frontier_logits();
  ck(cudaStreamSynchronize(st_ple_), "state_save sync ple");
  if (logits_valid) materialize_logits();
  ck(cudaStreamSynchronize(st_), "state_save sync");
  ple_stage_busy_ = false;
  uint8_t* const base = static_cast<uint8_t*>(host);
  uint8_t* w = base + sizeof(Q4StateHeader);
  cudaError_t ce = cudaSuccess;  // the first failed enqueue; later copies are skipped
  state_segments(logits_valid, [&](const void* d, size_t bytes) {
    if (!d) {
      std::memset(w, 0, bytes);
    } else if (bytes && ce == cudaSuccess) {
      ce = cudaMemcpyAsync(w, d, bytes, cudaMemcpyDeviceToHost, st_);
    }
    w += bytes;
  });
  const cudaError_t se = cudaStreamSynchronize(st_);  // the copies queued are over before the buffer goes back
  if (ce == cudaSuccess) ce = se;
  if (ce == cudaSuccess) ce = cudaGetLastError();
  if (ce != cudaSuccess) throw std::runtime_error(std::string("state_save CUDA: ") + cudaGetErrorString(ce));
  if (uint64_t(w - base) + host_n != need) throw std::runtime_error("state_save: internal size mismatch");
  if (!hybrid_.save_host_state(w, size_t(host_n), pos_)) throw std::runtime_error("state_save: lookup state not saved");
  const uint32_t crc = q4_crc32c(0, base + sizeof(Q4StateHeader), size_t(need - sizeof(Q4StateHeader)));
  const int32_t dkv = dflash_ ? dflash_->kv_pos() : 0;
  const Q4StateHeader hd = q4_state_make_header(
      cfg, instance_id_, pos_, rope_delta_, dkv, ple_ctx2_h_[0], ple_ctx2_h_[1], crc, logits_valid);
  std::memcpy(base, &hd, sizeof hd);
  return need;
}

void EngineQwen4::state_restore(const void* host, uint64_t n) {
  const Q4StateConfig cfg = state_config();
  Q4StateHeader hd{};
  std::string why;
  if (!q4_state_check(host, n, cfg, instance_id_, &hd, &why)) throw Q4StateRefused("state_restore: " + why);
  if (!dflash_ && hd.draft_kv_pos != 0) throw Q4StateRefused("state_restore: drafter position without a drafter");
  // the host section is parsed into a new controller before anything is written; it replaces hybrid_ only at the end
  HybridSpecController hy;
  if (!q4_state_take_host(hybrid_, host, n, hd, &hy, &why)) throw Q4StateRefused("state_restore: " + why);
  if (hd.pos > kv_limit_) throw Q4StateRefused("state_restore: prefix exceeds active KV limit");
  reserve_kv(hd.pos);
  // from here on the live state is overwritten: wait for everything in flight on it first
  ck(cudaStreamSynchronize(st_ple_), "state_restore sync ple");
  ck(cudaStreamSynchronize(st_), "state_restore sync");
  ple_stage_busy_ = false;
  const int32_t old_pos = pos_;
  frontier_logits_.invalidate();
  pos_ = hd.pos;  // the segment sizes follow the saved position
  const uint8_t* r = static_cast<const uint8_t*>(host) + sizeof(Q4StateHeader);
  cudaError_t ce = cudaSuccess;
  state_segments(!hd.logits_unavailable, [&](void* d, size_t bytes) {
    if (d && bytes && ce == cudaSuccess) ce = cudaMemcpyAsync(d, r, bytes, cudaMemcpyHostToDevice, st_);
    r += bytes;
  });
  const cudaError_t se = cudaStreamSynchronize(st_);  // the copies are over before the caller may reuse the buffer
  if (ce == cudaSuccess) ce = se;
  if (ce == cudaSuccess) ce = cudaGetLastError();
  const bool size_ok = uint64_t(r - static_cast<const uint8_t*>(host)) + hd.host_bytes == n;
  if (ce != cudaSuccess || !size_ok) {
    pos_ = old_pos;
    try { reset(); } catch (...) {}
    if (ce != cudaSuccess) throw std::runtime_error(std::string("state_restore CUDA: ") + cudaGetErrorString(ce) + " (engine reset)");
    throw std::runtime_error("state_restore: internal size mismatch (engine reset)");
  }
  rope_delta_ = 0;
  ple_ctx2_h_[0] = hd.ple_ctx2_0;
  ple_ctx2_h_[1] = hd.ple_ctx2_1;
  if (dflash_) dflash_->set_kv_pos(hd.draft_kv_pos);
  hybrid_ = std::move(hy);
  invalidate_checkpoints();
  if (hybrid_.enabled() && static_cast<int32_t>(hybrid_.history_tokens().size()) == pos_) {
    reset_token_history(0);
    const auto& htoks = hybrid_.history_tokens();
    if (!htoks.empty()) {
      append_committed_tokens(htoks.data(), static_cast<int>(htoks.size()));
    }
  } else {
    reset_token_history(pos_);
  }
  if (!hd.logits_unavailable) frontier_logits_.publish(pos_);
  capture_prompt_boundary_checkpoint();
  trim_kv();
}

// ---- lightweight 4-slot host-pinned non-KV recurrent checkpoint ring (`yskn_q4_truncate`) -------------------------------------
template <class F>
void EngineQwen4::ckpt_segments(F&& f) const {
  if (n_gdn_total_ > 0) {
    f(d_gdn_S_pool_, size_t(n_gdn_total_) * kQ4GdnSBytes);
    f(d_gdn_conv_pool_, size_t(n_gdn_total_) * kQ4GdnConvBytes);
  }
  if (state_config().has_ple_conv) f(layers_[ple_layer_idx_].ple_conv_st, kQ4PleConvBytes);
  f(d_ple_ctx2_, 2 * sizeof(int32_t));
  auto qsa_non_kv = [&](const Q4RotG4Layer& rotg4, float* idx_tail_k, int32_t* idx_tail_pos0, int32_t* idx_tail_len) {
    if (rotg4.enabled) {
      f(rotg4.ksink, kQ4SinkBytes);
      f(rotg4.vsink, kQ4SinkBytes);
      f(rotg4.kring, kQ4RingBytes);
      f(rotg4.vring, kQ4RingBytes);
      f(rotg4.rtag, kQ4RtagBytes);
    }
    f(idx_tail_k, 128 * 4);
    f(idx_tail_pos0, 4);
    f(idx_tail_len, 4);
  };
  for (const auto& lw : layers_) {
    if (!lw.is_qsa) continue;
    qsa_non_kv(lw.rotg4, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : loop_slots_) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      qsa_non_kv(sl.rotg4, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }
  if (dflash_) {
    for (int l = 0; l < Q4DFlash2::kLayers; ++l) {
      f(dflash_->ring_k(l), Q4DFlash2::kRingBytes);
      f(dflash_->ring_v(l), Q4DFlash2::kRingBytes);
    }
  }
  if (loop_.on) f(loop_.d_think_state, sizeof(int32_t));
}

bool EngineQwen4::ensure_ckpt_slot_buf(RecurrentCheckpointSlot& slot, size_t need_bytes) noexcept {
  if (need_bytes == 0) return false;
  if (slot.host_buf && slot.host_cap >= need_bytes) return true;
  if (slot.host_buf) {
    if (slot.host_pinned) {
      (void)cudaFreeHost(slot.host_buf);
    } else {
      std::free(slot.host_buf);
    }
    slot.host_buf = nullptr;
    slot.host_cap = 0;
    slot.host_pinned = false;
  }
  void* p = nullptr;
  if (cudaHostAlloc(&p, need_bytes, cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
    slot.host_buf = static_cast<uint8_t*>(p);
    slot.host_cap = need_bytes;
    slot.host_pinned = true;
    return true;
  }
  (void)cudaGetLastError();  // clear sticky error on host-pinned OOM and fall back to pageable malloc
  p = std::malloc(need_bytes);
  if (!p) return false;
  slot.host_buf = static_cast<uint8_t*>(p);
  slot.host_cap = need_bytes;
  slot.host_pinned = false;
  return true;
}

void EngineQwen4::free_ckpt_slots() noexcept {
  for (auto& slot : ckpt_slots_) {
    slot.meta = Q4CheckpointSlotMeta{};
    slot.hybrid_blob.clear();
    slot.hybrid_blob.shrink_to_fit();
    if (slot.host_buf) {
      if (slot.host_pinned) {
        (void)cudaFreeHost(slot.host_buf);
      } else {
        std::free(slot.host_buf);
      }
      slot.host_buf = nullptr;
      slot.host_cap = 0;
      slot.host_pinned = false;
    }
  }
  ckpt_ring_cursor_ = 0;
}

void EngineQwen4::invalidate_checkpoints() noexcept {
  for (auto& slot : ckpt_slots_) {
    slot.meta.valid = false;
  }
  ckpt_ring_cursor_ = 0;
}

void EngineQwen4::reset_token_history(int32_t base_pos) {
  ++prefix_branch_epoch_;
  fed_history_base_pos_ = (base_pos >= 0) ? base_pos : 0;
  fed_history_.clear();
  prefix_hashes_.clear();
  uint64_t seed = kQ4Fnv1aOffset;
  seed = q4_fnv1a_u64(seed, instance_id_);
  seed = q4_fnv1a_u64(seed, prefix_branch_epoch_);
  seed = q4_fnv1a_u32(seed, static_cast<uint32_t>(fed_history_base_pos_));
  prefix_hashes_.push_back(seed);
}

void EngineQwen4::append_committed_tokens(const int32_t* ids, int count) {
  if (!ids || count <= 0) return;
  if (prefix_hashes_.empty()) {
    reset_token_history(pos_);
  }
  const size_t next_sz = fed_history_.size() + static_cast<size_t>(count);
  fed_history_.reserve(next_sz);
  prefix_hashes_.reserve(next_sz + 1u);
  uint64_t h = prefix_hashes_.back();
  for (int i = 0; i < count; ++i) {
    fed_history_.push_back(ids[i]);
    h = q4_fnv1a_u32(h, static_cast<uint32_t>(ids[i]));
    prefix_hashes_.push_back(h);
  }
}

uint64_t EngineQwen4::current_prefix_hash_at(int32_t pos) const noexcept {
  if (pos < fed_history_base_pos_) return 0;
  const size_t idx = static_cast<size_t>(pos - fed_history_base_pos_);
  if (idx >= prefix_hashes_.size()) return 0;
  return prefix_hashes_[idx];
}

bool EngineQwen4::prefix_hash_matches(int32_t pos, uint64_t expected) const noexcept {
  if (expected == 0 || pos < fed_history_base_pos_) return false;
  const size_t idx = static_cast<size_t>(pos - fed_history_base_pos_);
  return idx < prefix_hashes_.size() && prefix_hashes_[idx] == expected;
}

bool EngineQwen4::capture_checkpoint_to_slot(int slot_idx) noexcept {
  if (slot_idx < 0 || slot_idx >= kQ4CkptTotalSlots || pos_ <= 0 || rope_delta_ != 0) {
    return false;
  }
  RecurrentCheckpointSlot& slot = ckpt_slots_[static_cast<size_t>(slot_idx)];
  try {
    const uint64_t ph = current_prefix_hash_at(pos_);
    if (ph == 0) return false;
    if (hybrid_.enabled() && hybrid_.history_size() != pos_) return false;

    sync_streams_quiescent();

    const Q4StateConfig cfg = state_config();
    const uint64_t dev_bytes64 = q4_ckpt_device_bytes(cfg);
    if (dev_bytes64 == 0 || dev_bytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return false;
    }
    const size_t dev_bytes = static_cast<size_t>(dev_bytes64);
    if (!ensure_ckpt_slot_buf(slot, dev_bytes)) {
      slot.meta.valid = false;
      return false;
    }

    uint8_t* w = slot.host_buf;
    cudaError_t ce = cudaSuccess;
    ckpt_segments([&](const void* d, size_t bytes) {
      if (bytes && ce == cudaSuccess) {
        ce = cudaMemcpyAsync(w, d, bytes, cudaMemcpyDeviceToHost, st_);
      }
      w += bytes;
    });
    const cudaError_t se = cudaStreamSynchronize(st_);
    if (ce == cudaSuccess) ce = se;
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (ce != cudaSuccess || static_cast<size_t>(w - slot.host_buf) != dev_bytes) {
      slot.meta.valid = false;
      return false;
    }

    const size_t hy_bytes = hybrid_.host_state_bytes(pos_);
    slot.hybrid_blob.resize(hy_bytes);
    if (!hybrid_.save_host_state(slot.hybrid_blob.data(), hy_bytes, pos_)) {
      slot.meta.valid = false;
      return false;
    }

    slot.meta.valid = true;
    slot.meta.pos = pos_;
    slot.meta.draft_kv_pos = dflash_ ? dflash_->kv_pos() : 0;
    slot.meta.ple_ctx2_0 = ple_ctx2_h_[0];
    slot.meta.ple_ctx2_1 = ple_ctx2_h_[1];
    slot.meta.steer_hash = cfg.steer_hash;
    slot.meta.loop_passes = cfg.loop_passes;
    slot.meta.loop_omega_bits = cfg.loop_omega_bits;
    slot.meta.prefix_hash = ph;
    return true;
  } catch (...) {
    slot.meta.valid = false;
    return false;
  }
}

void EngineQwen4::capture_prompt_boundary_checkpoint() noexcept {
  if (pos_ <= 0 || rope_delta_ != 0) return;
  const uint64_t ph = current_prefix_hash_at(pos_);
  if (ph == 0) return;
  const Q4StateConfig cfg = state_config();
  for (int i = 0; i < kQ4CkptPromptRingSlots; ++i) {
    const Q4CheckpointSlotMeta& m = ckpt_slots_[static_cast<size_t>(i)].meta;
    if (m.valid && m.pos == pos_ && m.prefix_hash == ph &&
        m.steer_hash == cfg.steer_hash &&
        m.loop_passes == cfg.loop_passes &&
        m.loop_omega_bits == cfg.loop_omega_bits) {
      return;
    }
  }
  const int slot_idx = ckpt_ring_cursor_;
  if (capture_checkpoint_to_slot(slot_idx)) {
    ckpt_ring_cursor_ = (ckpt_ring_cursor_ + 1) % kQ4CkptPromptRingSlots;
  }
}

void EngineQwen4::maybe_capture_rolling_checkpoint() noexcept {
  if (pos_ <= 0 || rope_delta_ != 0) return;
  const Q4StateConfig cfg = state_config();
  int32_t best_pos = 0;
  for (int i = 0; i < kQ4CkptTotalSlots; ++i) {
    const Q4CheckpointSlotMeta& m = ckpt_slots_[static_cast<size_t>(i)].meta;
    if (!m.valid || m.pos <= 0 || m.pos > pos_) continue;
    if (m.steer_hash != cfg.steer_hash || m.loop_passes != cfg.loop_passes || m.loop_omega_bits != cfg.loop_omega_bits) {
      continue;
    }
    if (!prefix_hash_matches(m.pos, m.prefix_hash)) continue;
    if (m.pos > best_pos) best_pos = m.pos;
  }
  if (best_pos <= 0 || (pos_ - best_pos) >= kQ4CkptRollingStride) {
    (void)capture_checkpoint_to_slot(kQ4CkptPromptRingSlots);
  }
}

bool EngineQwen4::truncate(int32_t new_pos) {
  if (new_pos < 0 || new_pos > pos_) {
    throw std::invalid_argument("EngineQwen4::truncate: new_pos out of range");
  }
  if (new_pos == pos_) {
    hybrid_.truncate(new_pos);
    return true;
  }
  if (new_pos == 0) {
    reset();
    return true;
  }
  if (rope_delta_ != 0) {
    return false;
  }

  const Q4StateConfig cfg = state_config();
  const int32_t hist_end_pos = fed_history_base_pos_ + static_cast<int32_t>(fed_history_.size());
  Q4CheckpointSlotMeta metas[kQ4CkptTotalSlots];
  for (int i = 0; i < kQ4CkptTotalSlots; ++i) {
    metas[i] = ckpt_slots_[static_cast<size_t>(i)].meta;
  }
  const int best_idx = q4_select_checkpoint_slot(
      metas, kQ4CkptTotalSlots, new_pos,
      fed_history_base_pos_, hist_end_pos,
      cfg.steer_hash, cfg.loop_passes, cfg.loop_omega_bits,
      [&](int32_t p, uint64_t ph) { return prefix_hash_matches(p, ph); });
  if (best_idx < 0) {
    if (new_pos <= kQ4CkptMaxReplayFromZero && fed_history_base_pos_ == 0 && new_pos <= hist_end_pos) {
      std::vector<int32_t> replay_from_zero(
          fed_history_.begin(), fed_history_.begin() + static_cast<ptrdiff_t>(new_pos));
      // Replaying from zero must not release the only backing for this prefix
      // and then fail to get it back after the recurrent state was reset.
      reset_state();
      (void)prefill_internal(replay_from_zero.data(), new_pos, nullptr,
                             /*capture_prompt_ckpt=*/true, /*out_hidden=*/nullptr,
                             /*compute_logits=*/false);
      trim_kv();
      return true;
    }
    return false;
  }

  const RecurrentCheckpointSlot& slot = ckpt_slots_[static_cast<size_t>(best_idx)];
  const int32_t slot_pos = slot.meta.pos;
  const int32_t replay_len = new_pos - slot_pos;
  const size_t dev_bytes = static_cast<size_t>(q4_ckpt_device_bytes(cfg));
  if (!slot.host_buf || slot.host_cap < dev_bytes) {
    return false;
  }

  std::vector<int32_t> replay_ids;
  if (replay_len > 0) {
    if (slot_pos < fed_history_base_pos_ || new_pos > hist_end_pos) {
      return false;
    }
    const size_t rel0 = static_cast<size_t>(slot_pos - fed_history_base_pos_);
    const size_t rel1 = static_cast<size_t>(new_pos - fed_history_base_pos_);
    replay_ids.assign(fed_history_.begin() + static_cast<ptrdiff_t>(rel0),
                      fed_history_.begin() + static_cast<ptrdiff_t>(rel1));
  }

  HybridSpecController hy = hybrid_.fresh_like();
  std::string why;
  if (!hy.load_host_state(slot.hybrid_blob.data(), slot.hybrid_blob.size(), slot_pos, &why)) {
    return false;
  }

  sync_streams_quiescent();
  frontier_logits_.invalidate();
  const uint8_t* r = slot.host_buf;
  cudaError_t ce = cudaSuccess;
  ckpt_segments([&](void* d, size_t bytes) {
    if (bytes && ce == cudaSuccess) {
      ce = cudaMemcpyAsync(d, r, bytes, cudaMemcpyHostToDevice, st_);
    }
    r += bytes;
  });
  const cudaError_t se = cudaStreamSynchronize(st_);
  if (ce == cudaSuccess) ce = se;
  if (ce == cudaSuccess) ce = cudaGetLastError();
  const bool size_ok = (static_cast<size_t>(r - slot.host_buf) == dev_bytes);
  if (ce != cudaSuccess || !size_ok) {
    try { reset(); } catch (...) {}
    if (ce != cudaSuccess) {
      throw std::runtime_error(std::string("truncate CUDA restore failed: ") + cudaGetErrorString(ce) + " (engine reset)");
    }
    throw std::runtime_error("truncate: internal checkpoint size mismatch (engine reset)");
  }

  pos_ = slot_pos;
  rope_delta_ = 0;
  ple_ctx2_h_[0] = slot.meta.ple_ctx2_0;
  ple_ctx2_h_[1] = slot.meta.ple_ctx2_1;
  if (dflash_) dflash_->set_kv_pos(slot.meta.draft_kv_pos);
  hybrid_ = std::move(hy);

  // Rewind live token history & prefix hashes to `slot_pos` before optional replay,
  // and drop any checkpoint slots beyond `new_pos` whose main QSA KV range will be overwritten.
  const size_t keep_rel = static_cast<size_t>(slot_pos - fed_history_base_pos_);
  fed_history_.resize(keep_rel);
  prefix_hashes_.resize(keep_rel + 1u);
  for (auto& s : ckpt_slots_) {
    if (s.meta.valid && s.meta.pos > new_pos) {
      s.meta.valid = false;
    }
  }

  if (replay_len > 0) {
    (void)prefill_internal(replay_ids.data(), replay_len, nullptr,
                           /*capture_prompt_ckpt=*/false, /*out_hidden=*/nullptr,
                           /*compute_logits=*/false);
  }
  trim_kv();
  return true;
}

}  // namespace yskn_q4
