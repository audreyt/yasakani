// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Host-RAM State Snapshot & Prefix KV Validity Guard (`Q4VkStateSnapshot`) for `EngineQwen4Vk`.
// Matches `src/qwen4/engine_qwen4.cpp::save_state / restore_state` (~82.5 MiB at T=1, 64B-aligned)
// so System One / Clairic prefix branching restores bit-for-bit (`max|diff| == 0.0`).
#include "engine_qwen4_vk.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace yskn_q4_vk {

namespace {

inline size_t align64(size_t v) noexcept {
  return q4_vk_align64(v);
}

inline uint8_t* alloc_aligned64(size_t bytes) {
  return q4_vk_aligned_alloc64(bytes);
}

}  // namespace

void EngineQwen4Vk::reset_kv_prefix_hash() {
  uint64_t x = (++kv_write_nonce_) ^ 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  kv_prefix_hash_.assign(1, x ^ (x >> 31));
}

void EngineQwen4Vk::record_kv_prefix_tokens(int pos0, const int32_t* ids, int count, uint64_t salt) {
  if (pos0 < 0 || count <= 0 || !ids) return;
  if (static_cast<size_t>(pos0) >= kv_prefix_hash_.size()) {
    reset_kv_prefix_hash();
    return;
  }
  const uint64_t nonce = ++kv_write_nonce_;
  kv_prefix_hash_.resize(static_cast<size_t>(pos0) + static_cast<size_t>(count) + 1u);
  uint64_t h = kv_prefix_hash_[static_cast<size_t>(pos0)];
  for (int i = 0; i < count; ++i) {
    uint64_t z = h ^ (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) +
                      0x9E3779B97F4A7C15ULL + (nonce << 7) + salt);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    h = z ^ (z >> 31);
    kv_prefix_hash_[static_cast<size_t>(pos0 + i + 1)] = h;
  }
}

std::unique_ptr<Q4VkStateSnapshot> EngineQwen4Vk::save_state() {
  if (ctx_) ctx_->wait_idle();

  if (pos_ > 0 && logits_dirty_) {
    materialize_dirty_logits();
  }

  auto snap = std::make_unique<Q4VkStateSnapshot>();
  snap->owner = this;
  snap->pos = pos_;
  snap->rope_delta = rope_delta_;
  snap->has_multimodal = has_multimodal_;
  if (static_cast<size_t>(pos_) < kv_prefix_hash_.size()) {
    snap->kv_prefix_hash = kv_prefix_hash_[static_cast<size_t>(pos_)];
  } else {
    throw std::runtime_error("EngineQwen4Vk::save_state: internal kv_prefix_hash desync");
  }
  snap->ple_ctx2[0] = ple_ctx2_h_[0];
  snap->ple_ctx2[1] = ple_ctx2_h_[1];
  snap->n_gdn_total = n_gdn_total_;
  snap->n_qsa_total = n_qsa_total_;
  snap->vocab_size = V_;
  snap->use_rotg4 = use_rotg4_;
  snap->has_ple = (ple_layer_idx_ >= 0 &&
                   static_cast<size_t>(ple_layer_idx_) < model_.layers.size() &&
                   model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st.valid());
  snap->has_loop_think = (loop_ && loop_->on());
  snap->has_dflash = (dflash_ != nullptr);
  snap->dflash_kv_pos = dflash_ ? dflash_->kv_pos() : 0;
  snap->has_logits = (pos_ > 0);

  size_t off = 0;

  constexpr size_t kGdnSBytesPerLayer = 32ull * 128u * 128u * sizeof(float);
  constexpr size_t kGdnConvBytesPerLayer = 8192ull * 3u * sizeof(float);
  constexpr size_t kPleConvBytes = 8192ull * 9u * sizeof(float);
  constexpr size_t kRtagBytes = static_cast<size_t>(Q4VkRotG4Layer::kRing) * sizeof(int32_t);
  constexpr size_t kRingPlaneBytes =
      static_cast<size_t>(2) * static_cast<size_t>(Q4VkRotG4Layer::kRing) * 256u * sizeof(uint16_t);
  constexpr size_t kIdxTailKBytes = 128u * sizeof(float);

  snap->off_gdn_S = off;
  snap->bytes_gdn_S = static_cast<size_t>(n_gdn_total_) * kGdnSBytesPerLayer;
  off = align64(off + snap->bytes_gdn_S);

  snap->off_gdn_conv = off;
  snap->bytes_gdn_conv = static_cast<size_t>(n_gdn_total_) * kGdnConvBytesPerLayer;
  off = align64(off + snap->bytes_gdn_conv);

  snap->off_ple_conv = off;
  snap->bytes_ple_conv = snap->has_ple ? kPleConvBytes : 0u;
  off = align64(off + snap->bytes_ple_conv);

  snap->off_qsa_ring = off;
  snap->stride_qsa_ring = use_rotg4_ ? align64(kRtagBytes + 2u * kRingPlaneBytes) : 0u;
  off = align64(off + static_cast<size_t>(n_qsa_total_) * snap->stride_qsa_ring);

  snap->off_qsa_idx_tail = off;
  snap->stride_qsa_idx_tail = align64(kIdxTailKBytes + 2u * sizeof(int32_t));
  off = align64(off + static_cast<size_t>(n_qsa_total_) * snap->stride_qsa_idx_tail);

  snap->off_dflash_kv = off;
  snap->bytes_dflash_kv = snap->has_dflash ? Q4VkDFlash2::kv_snapshot_bytes() : 0u;
  off = align64(off + snap->bytes_dflash_kv);

  snap->off_logits = off;
  snap->bytes_logits = snap->has_logits ? (static_cast<size_t>(V_) * sizeof(float)) : 0u;
  off = align64(off + snap->bytes_logits);

  snap->host_bytes = std::max<size_t>(64u, off);
  snap->host_buf = alloc_aligned64(snap->host_bytes);
  if (!snap->host_buf) {
    throw std::runtime_error("EngineQwen4Vk::save_state: out of host memory");
  }

  // 1. GDN S & conv states (fast single pool copy when contiguous, per-layer fallback otherwise).
  if (snap->bytes_gdn_S > 0) {
    if (model_.gdn_S_pool.valid() && model_.gdn_S_pool.size >= snap->bytes_gdn_S) {
      read_slice(model_.gdn_S_pool, snap->host_buf + snap->off_gdn_S, snap->bytes_gdn_S);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_S.valid()) {
          read_slice(lw.gdn_S,
                     snap->host_buf + snap->off_gdn_S + static_cast<size_t>(lw.gdn_idx) * kGdnSBytesPerLayer,
                     kGdnSBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_S.valid()) {
            read_slice(sl.gdn_S,
                       snap->host_buf + snap->off_gdn_S + static_cast<size_t>(sl.gdn_slot_idx) * kGdnSBytesPerLayer,
                       kGdnSBytesPerLayer);
          }
        }
      }
    }
  }

  if (snap->bytes_gdn_conv > 0) {
    if (model_.gdn_conv_pool.valid() && model_.gdn_conv_pool.size >= snap->bytes_gdn_conv) {
      read_slice(model_.gdn_conv_pool, snap->host_buf + snap->off_gdn_conv, snap->bytes_gdn_conv);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_conv_st.valid()) {
          read_slice(lw.gdn_conv_st,
                     snap->host_buf + snap->off_gdn_conv + static_cast<size_t>(lw.gdn_idx) * kGdnConvBytesPerLayer,
                     kGdnConvBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_conv_st.valid()) {
            read_slice(sl.gdn_conv_st,
                       snap->host_buf + snap->off_gdn_conv + static_cast<size_t>(sl.gdn_slot_idx) * kGdnConvBytesPerLayer,
                       kGdnConvBytesPerLayer);
          }
        }
      }
    }
  }

  // 2. Layer-1 PLE dilated conv state.
  if (snap->bytes_ple_conv > 0) {
    read_slice(model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st,
               snap->host_buf + snap->off_ple_conv, snap->bytes_ple_conv);
  }

  // 3. QSA RotG4 rolling rings (`rtag`, `kring`, `vring`) and FP8 indexer tails (base + loop passes).
  auto save_qsa_slot = [&](size_t q, const Q4VkRotG4Layer& rotg4,
                           const VkBufSlice& idx_tail_k,
                           const VkBufSlice& idx_tail_pos0,
                           const VkBufSlice& idx_tail_len) {
    if (use_rotg4_ && rotg4.enabled) {
      uint8_t* dst = snap->host_buf + snap->off_qsa_ring + q * snap->stride_qsa_ring;
      read_slice(rotg4.rtag, dst, kRtagBytes);
      dst += kRtagBytes;
      read_slice(rotg4.kring, dst, kRingPlaneBytes);
      dst += kRingPlaneBytes;
      read_slice(rotg4.vring, dst, kRingPlaneBytes);
    }
    uint8_t* td = snap->host_buf + snap->off_qsa_idx_tail + q * snap->stride_qsa_idx_tail;
    read_slice(idx_tail_k, td, kIdxTailKBytes);
    read_slice(idx_tail_pos0, td + kIdxTailKBytes, sizeof(int32_t));
    read_slice(idx_tail_len, td + kIdxTailKBytes + sizeof(int32_t), sizeof(int32_t));
  };

  for (const auto& lw : model_.layers) {
    if (!lw.is_qsa) continue;
    save_qsa_slot(static_cast<size_t>(lw.qsa_idx), lw.rotg4, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : model_.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      save_qsa_slot(static_cast<size_t>(sl.qsa_slot_idx), sl.rotg4, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }

  // 4. DFlash2 KV ring, last logits, loop <think> state, and HybridLookup history.
  if (snap->has_dflash) {
    dflash_->save_kv_snapshot(snap->host_buf + snap->off_dflash_kv);
  }
  if (snap->has_logits) {
    read_slice(model_.scratch.logits, snap->host_buf + snap->off_logits, snap->bytes_logits);
    snap->last_tok_out = last_tok_out_;
  }
  if (snap->has_loop_think) {
    snap->loop_think_state = loop_->get_think_state();
  }
  snap->hybrid_state.resize(hybrid_.host_state_bytes(pos_));
  if (!hybrid_.save_host_state(snap->hybrid_state.data(), snap->hybrid_state.size(), pos_)) {
    throw std::runtime_error("EngineQwen4Vk::save_state: hybrid lookup state mismatch");
  }
  return snap;
}

void EngineQwen4Vk::restore_state(const Q4VkStateSnapshot& snap) {
  if (snap.owner != this) {
    throw std::invalid_argument("EngineQwen4Vk::restore_state: snapshot belongs to a different engine");
  }
  const bool cur_has_ple = (ple_layer_idx_ >= 0 &&
                            static_cast<size_t>(ple_layer_idx_) < model_.layers.size() &&
                            model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st.valid());
  if (snap.n_gdn_total != n_gdn_total_ || snap.n_qsa_total != n_qsa_total_ ||
      snap.vocab_size != V_ || snap.use_rotg4 != use_rotg4_ ||
      snap.has_ple != cur_has_ple || snap.has_dflash != (dflash_ != nullptr) || !snap.host_buf) {
    throw std::invalid_argument("EngineQwen4Vk::restore_state: snapshot geometry mismatch");
  }
  if (snap.pos < 0 || snap.pos > max_ctx_ ||
      static_cast<size_t>(snap.pos) >= kv_prefix_hash_.size() ||
      kv_prefix_hash_[static_cast<size_t>(snap.pos)] != snap.kv_prefix_hash) {
    throw std::invalid_argument(
        "EngineQwen4Vk::restore_state: prefix KV cache was invalidated by reset or earlier overwrite");
  }

  if (ctx_) ctx_->wait_idle();
  cancel_flag_.store(false, std::memory_order_relaxed);

  constexpr size_t kGdnSBytesPerLayer = 32ull * 128u * 128u * sizeof(float);
  constexpr size_t kGdnConvBytesPerLayer = 8192ull * 3u * sizeof(float);
  constexpr size_t kRtagBytes = static_cast<size_t>(Q4VkRotG4Layer::kRing) * sizeof(int32_t);
  constexpr size_t kRingPlaneBytes =
      static_cast<size_t>(2) * static_cast<size_t>(Q4VkRotG4Layer::kRing) * 256u * sizeof(uint16_t);
  constexpr size_t kIdxTailKBytes = 128u * sizeof(float);

  // 1. Restore GDN S & conv states.
  if (snap.bytes_gdn_S > 0) {
    if (model_.gdn_S_pool.valid() && model_.gdn_S_pool.size >= snap.bytes_gdn_S) {
      write_slice(model_.gdn_S_pool, snap.host_buf + snap.off_gdn_S, snap.bytes_gdn_S);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_S.valid()) {
          write_slice(lw.gdn_S,
                      snap.host_buf + snap.off_gdn_S + static_cast<size_t>(lw.gdn_idx) * kGdnSBytesPerLayer,
                      kGdnSBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_S.valid()) {
            write_slice(sl.gdn_S,
                        snap.host_buf + snap.off_gdn_S + static_cast<size_t>(sl.gdn_slot_idx) * kGdnSBytesPerLayer,
                        kGdnSBytesPerLayer);
          }
        }
      }
    }
  }

  if (snap.bytes_gdn_conv > 0) {
    if (model_.gdn_conv_pool.valid() && model_.gdn_conv_pool.size >= snap.bytes_gdn_conv) {
      write_slice(model_.gdn_conv_pool, snap.host_buf + snap.off_gdn_conv, snap.bytes_gdn_conv);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_conv_st.valid()) {
          write_slice(lw.gdn_conv_st,
                      snap.host_buf + snap.off_gdn_conv + static_cast<size_t>(lw.gdn_idx) * kGdnConvBytesPerLayer,
                      kGdnConvBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_conv_st.valid()) {
            write_slice(sl.gdn_conv_st,
                        snap.host_buf + snap.off_gdn_conv + static_cast<size_t>(sl.gdn_slot_idx) * kGdnConvBytesPerLayer,
                        kGdnConvBytesPerLayer);
          }
        }
      }
    }
  }

  // 2. Restore Layer-1 PLE dilated conv state.
  if (snap.bytes_ple_conv > 0) {
    write_slice(model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st,
                snap.host_buf + snap.off_ple_conv, snap.bytes_ple_conv);
  }

  // 3. Restore QSA RotG4 rings & FP8 indexer tails.
  auto restore_qsa_slot = [&](size_t q, const Q4VkRotG4Layer& rotg4,
                              const VkBufSlice& idx_tail_k,
                              const VkBufSlice& idx_tail_pos0,
                              const VkBufSlice& idx_tail_len) {
    if (use_rotg4_ && rotg4.enabled) {
      const uint8_t* src = snap.host_buf + snap.off_qsa_ring + q * snap.stride_qsa_ring;
      write_slice(rotg4.rtag, src, kRtagBytes);
      src += kRtagBytes;
      write_slice(rotg4.kring, src, kRingPlaneBytes);
      src += kRingPlaneBytes;
      write_slice(rotg4.vring, src, kRingPlaneBytes);
    }
    const uint8_t* ts = snap.host_buf + snap.off_qsa_idx_tail + q * snap.stride_qsa_idx_tail;
    write_slice(idx_tail_k, ts, kIdxTailKBytes);
    write_slice(idx_tail_pos0, ts + kIdxTailKBytes, sizeof(int32_t));
    write_slice(idx_tail_len, ts + kIdxTailKBytes + sizeof(int32_t), sizeof(int32_t));
  };

  for (const auto& lw : model_.layers) {
    if (!lw.is_qsa) continue;
    restore_qsa_slot(static_cast<size_t>(lw.qsa_idx), lw.rotg4, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : model_.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      restore_qsa_slot(static_cast<size_t>(sl.qsa_slot_idx), sl.rotg4, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }

  // 4. Restore DFlash2 KV ring, last logits, PLE ctx2, and loop <think> state.
  if (snap.has_dflash) {
    dflash_->restore_kv_snapshot(snap.host_buf + snap.off_dflash_kv, snap.dflash_kv_pos);
  }
  if (snap.has_logits) {
    write_slice(model_.scratch.logits, snap.host_buf + snap.off_logits, snap.bytes_logits);
    last_tok_out_ = snap.last_tok_out;
    if (model_.scratch.tok_out.valid()) {
      write_slice(model_.scratch.tok_out, &last_tok_out_, sizeof(int32_t));
    }
  } else {
    last_tok_out_ = 0;
  }

  ple_ctx2_h_[0] = snap.ple_ctx2[0];
  ple_ctx2_h_[1] = snap.ple_ctx2[1];
  if (model_.scratch.ple_ctx2.valid()) {
    write_slice(model_.scratch.ple_ctx2, ple_ctx2_h_, sizeof(ple_ctx2_h_));
  }
  if (snap.has_loop_think && loop_ && loop_->on()) {
    loop_->set_think_state(snap.loop_think_state);
  }

  pos_ = snap.pos;
  rope_delta_ = snap.rope_delta;
  has_multimodal_ = snap.has_multimodal;
  logits_dirty_ = false;
  last_logits_slot_ = 0;
  rng_.reseed(samp_cfg_.seed);

  // 5. Restore HybridLookup state cleanly using upstream HybridSpecController serialization.
  std::string why;
  if (!hybrid_.load_host_state(snap.hybrid_state.data(), snap.hybrid_state.size(), snap.pos, &why)) {
    throw std::runtime_error("EngineQwen4Vk::restore_state: " + why);
  }
}

// ===================================================================================================================
// ConvCache v3 Full Conversation State Serialization (`yskn_q4_state_*`, `q4_state_blob.hpp`)
// ===================================================================================================================

yskn_q4::Q4StateConfig EngineQwen4Vk::state_config() const {
  yskn_q4::Q4StateConfig c;
  c.n_gdn = n_gdn_total_;
  c.n_qsa = n_qsa_total_;
  c.H = H_;
  c.V = V_;
  c.max_ctx = max_ctx_;
  c.kv_rotg4 = use_rotg4_ ? 1 : 0;
  c.ple_mode = ple_mode();
  c.has_ple_conv = (ple_layer_idx_ >= 0 &&
                    static_cast<size_t>(ple_layer_idx_) < model_.layers.size() &&
                    model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st.valid())
                       ? 1
                       : 0;
  c.has_draft = dflash_ ? 1 : 0;
  c.tap_mode = dflash_tap_mode_;
  c.hybrid_on = hybrid_.enabled() ? 1 : 0;
  if (loop_ && loop_->on()) {
    const auto& lcfg = loop_->config();
    c.loop_passes = lcfg.num_passes;
    c.loop_core_start = lcfg.core_start;
    c.loop_core_end = lcfg.core_end;
    c.loop_think_only = lcfg.cd_think_only ? 1 : 0;
    std::memcpy(&c.loop_omega_bits, &lcfg.cd_omega, sizeof(float));
  }
  c.steer_hash = steer_ ? steer_->steer_hash() : 0ULL;
  return c;
}

uint64_t EngineQwen4Vk::state_bytes() const {
  if (pos_ < 1) {
    throw yskn_q4::Q4StateBadCall("state_bytes: the engine holds no conversation (position 0)");
  }
  return yskn_q4::q4_state_blob_bytes(state_config(), pos_);
}

template <class F>
void EngineQwen4Vk::state_segments(F&& f) const {
  const size_t P = static_cast<size_t>(pos_ > 0 ? pos_ : 0);
  const size_t M = static_cast<size_t>(max_ctx_);
  const yskn_q4::Q4StateConfig cfg = state_config();

  auto emit_sub = [&](const VkBufSlice& base, size_t off, size_t bytes) {
    if (bytes == 0) return;
    if (base.valid() && off + bytes <= base.size) {
      f(base.sub(off, bytes), bytes);
    } else {
      f(VkBufSlice{}, bytes);
    }
  };

  if (n_gdn_total_ > 0) {
    const size_t s_tot = static_cast<size_t>(n_gdn_total_) * static_cast<size_t>(yskn_q4::kQ4GdnSBytes);
    const size_t c_tot = static_cast<size_t>(n_gdn_total_) * static_cast<size_t>(yskn_q4::kQ4GdnConvBytes);
    if (model_.gdn_S_pool.valid() && model_.gdn_S_pool.size >= s_tot) {
      f(model_.gdn_S_pool.sub(0u, s_tot), s_tot);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa) emit_sub(lw.gdn_S, 0u, static_cast<size_t>(yskn_q4::kQ4GdnSBytes));
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa) emit_sub(sl.gdn_S, 0u, static_cast<size_t>(yskn_q4::kQ4GdnSBytes));
        }
      }
    }
    if (model_.gdn_conv_pool.valid() && model_.gdn_conv_pool.size >= c_tot) {
      f(model_.gdn_conv_pool.sub(0u, c_tot), c_tot);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa) emit_sub(lw.gdn_conv_st, 0u, static_cast<size_t>(yskn_q4::kQ4GdnConvBytes));
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa) emit_sub(sl.gdn_conv_st, 0u, static_cast<size_t>(yskn_q4::kQ4GdnConvBytes));
        }
      }
    }
  }

  if (cfg.has_ple_conv) {
    emit_sub(model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st,
             0u, static_cast<size_t>(yskn_q4::kQ4PleConvBytes));
  }
  emit_sub(model_.scratch.ple_ctx2, 0u, 2u * sizeof(int32_t));

  auto qsa_segs = [&](const Q4VkRotG4Layer& rotg4,
                      const VkBufSlice& k_bf16, const VkBufSlice& v_bf16,
                      const VkBufSlice& idx_kp_fp8, const VkBufSlice& idx_kp_sc,
                      const VkBufSlice& idx_tail_k, const VkBufSlice& idx_tail_pos0, const VkBufSlice& idx_tail_len) {
    if (use_rotg4_) {
      for (size_t h = 0; h < 2u; ++h) emit_sub(rotg4.kp, (h * M) * 128u, P * 128u);
      for (size_t h = 0; h < 2u; ++h) emit_sub(rotg4.vp, (h * M) * 128u, P * 128u);
      for (size_t h = 0; h < 2u; ++h) emit_sub(rotg4.ks, (h * M) * 8u, P * 8u);
      for (size_t h = 0; h < 2u; ++h) emit_sub(rotg4.vs, (h * M) * 8u, P * 8u);
      emit_sub(rotg4.ksink, 0u, static_cast<size_t>(yskn_q4::kQ4SinkBytes));
      emit_sub(rotg4.vsink, 0u, static_cast<size_t>(yskn_q4::kQ4SinkBytes));
      emit_sub(rotg4.kring, 0u, static_cast<size_t>(yskn_q4::kQ4RingBytes));
      emit_sub(rotg4.vring, 0u, static_cast<size_t>(yskn_q4::kQ4RingBytes));
      emit_sub(rotg4.rtag, 0u, static_cast<size_t>(yskn_q4::kQ4RtagBytes));
    } else {
      for (size_t h = 0; h < 2u; ++h) emit_sub(k_bf16, (h * M) * 256u * 2u, P * 256u * 2u);
      for (size_t h = 0; h < 2u; ++h) emit_sub(v_bf16, (h * M) * 256u * 2u, P * 256u * 2u);
    }
    emit_sub(idx_kp_fp8, 0u, (P / 4u) * 128u);
    emit_sub(idx_kp_sc, 0u, (P / 4u) * 4u);
    emit_sub(idx_tail_k, 0u, 128u * 4u);
    emit_sub(idx_tail_pos0, 0u, 4u);
    emit_sub(idx_tail_len, 0u, 4u);
  };

  for (const auto& lw : model_.layers) {
    if (!lw.is_qsa) continue;
    qsa_segs(lw.rotg4, lw.k_bf16, lw.v_bf16, lw.idx_kp_fp8, lw.idx_kp_sc,
             lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : model_.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      qsa_segs(sl.rotg4, sl.k_bf16, sl.v_bf16, sl.idx_kp_fp8, sl.idx_kp_sc,
               sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }
}

uint64_t EngineQwen4Vk::state_save(void* host, uint64_t cap) {
  if (pos_ < 1) {
    throw yskn_q4::Q4StateBadCall("state_save: the engine holds no conversation (position 0)");
  }
  if (rope_delta_ != 0 || has_multimodal_) {
    throw yskn_q4::Q4StateBadCall("state_save: multimodal (3D MRoPE) state is not saved");
  }
  const yskn_q4::Q4StateConfig cfg = state_config();
  const uint64_t need = yskn_q4::q4_state_blob_bytes(cfg, pos_);
  const uint64_t host_n = yskn_q4::q4_state_host_bytes(cfg, pos_);
  if (!host || cap < need) {
    throw yskn_q4::Q4StateBadCall("state_save: the buffer needs " + std::to_string(need) + " bytes");
  }
  if (hybrid_.enabled() && hybrid_.history_size() != pos_) {
    throw yskn_q4::Q4StateBadCall("state_save: the lookup history (" + std::to_string(hybrid_.history_size()) +
                                  " tokens) is not the conversation (" + std::to_string(pos_) + ")");
  }

  if (ctx_) ctx_->wait_idle();
  if (logits_dirty_) {
    materialize_dirty_logits();
  }

  uint8_t* const base = static_cast<uint8_t*>(host);
  uint8_t* w = base + sizeof(yskn_q4::Q4StateHeader);

  state_segments([&](const VkBufSlice& sl, size_t bytes) {
    if (bytes == 0) return;
    if (sl.valid()) {
      read_slice(sl, w, bytes);
    } else {
      std::memset(w, 0, bytes);
    }
    w += bytes;
  });

  if (dflash_) {
    const size_t dfl_bytes = Q4VkDFlash2::kv_snapshot_bytes();
    dflash_->save_kv_snapshot(w);
    w += dfl_bytes;
  }
  if (loop_ && loop_->on()) {
    const int32_t ts = loop_->get_think_state();
    std::memcpy(w, &ts, sizeof(int32_t));
    w += sizeof(int32_t);
  }
  const size_t logits_bytes = static_cast<size_t>(V_) * sizeof(float);
  if (model_.scratch.logits.valid()) {
    read_slice(model_.scratch.logits, w, logits_bytes);
  } else {
    std::memset(w, 0, logits_bytes);
  }
  w += logits_bytes;

  if (static_cast<uint64_t>(w - base) + host_n != need) {
    throw std::runtime_error("state_save: internal size mismatch");
  }
  if (!hybrid_.save_host_state(w, static_cast<size_t>(host_n), pos_)) {
    throw std::runtime_error("state_save: lookup state not saved");
  }
  const uint32_t crc = yskn_q4::q4_crc32c(
      0, base + sizeof(yskn_q4::Q4StateHeader), static_cast<size_t>(need - sizeof(yskn_q4::Q4StateHeader)));
  const int32_t dkv = dflash_ ? dflash_->kv_pos() : 0;
  const yskn_q4::Q4StateHeader hd = yskn_q4::q4_state_make_header(
      cfg, instance_id_, pos_, rope_delta_, dkv, ple_ctx2_h_[0], ple_ctx2_h_[1], crc);
  std::memcpy(base, &hd, sizeof(hd));
  return need;
}

void EngineQwen4Vk::state_restore(const void* host, uint64_t n) {
  const yskn_q4::Q4StateConfig cfg = state_config();
  yskn_q4::Q4StateHeader hd{};
  std::string why;
  if (!yskn_q4::q4_state_check(host, n, cfg, instance_id_, &hd, &why)) {
    throw yskn_q4::Q4StateRefused("state_restore: " + why);
  }
  if (!dflash_ && hd.draft_kv_pos != 0) {
    throw yskn_q4::Q4StateRefused("state_restore: drafter position without a drafter");
  }
  yskn_q4::HybridSpecController hy = hybrid_.fresh_like();
  const uint8_t* host_sec = static_cast<const uint8_t*>(host) + yskn_q4::q4_state_host_offset(hd);
  if (!hy.load_host_state(host_sec, hd.host_bytes, hd.pos, &why)) {
    throw yskn_q4::Q4StateRefused("state_restore: " + why);
  }

  if (ctx_) ctx_->wait_idle();
  const int32_t old_pos = pos_;
  pos_ = hd.pos;
  const uint8_t* r = static_cast<const uint8_t*>(host) + sizeof(yskn_q4::Q4StateHeader);

  try {
    state_segments([&](const VkBufSlice& sl, size_t bytes) {
      if (bytes == 0) return;
      if (sl.valid()) {
        write_slice(sl, r, bytes);
      }
      r += bytes;
    });

    if (dflash_) {
      const size_t dfl_bytes = Q4VkDFlash2::kv_snapshot_bytes();
      dflash_->restore_kv_snapshot(r, hd.draft_kv_pos);
      r += dfl_bytes;
    }
    if (loop_ && loop_->on()) {
      int32_t ts = 0;
      std::memcpy(&ts, r, sizeof(int32_t));
      loop_->set_think_state(ts);
      r += sizeof(int32_t);
    }
    const size_t logits_bytes = static_cast<size_t>(V_) * sizeof(float);
    if (model_.scratch.logits.valid()) {
      write_slice(model_.scratch.logits, r, logits_bytes);
    }
    const float* saved_logits = reinterpret_cast<const float*>(r);
    last_tok_out_ = argmax_unmasked_host(saved_logits);
    if (model_.scratch.tok_out.valid()) {
      write_slice(model_.scratch.tok_out, &last_tok_out_, sizeof(int32_t));
    }
    r += logits_bytes;

    if (static_cast<uint64_t>(r - static_cast<const uint8_t*>(host)) + hd.host_bytes != n) {
      throw std::runtime_error("state_restore: internal size mismatch");
    }
  } catch (...) {
    pos_ = old_pos;
    try { reset(); } catch (...) {}
    throw;
  }

  rope_delta_ = 0;
  has_multimodal_ = false;
  ple_ctx2_h_[0] = hd.ple_ctx2_0;
  ple_ctx2_h_[1] = hd.ple_ctx2_1;
  if (model_.scratch.ple_ctx2.valid()) {
    write_slice(model_.scratch.ple_ctx2, ple_ctx2_h_, sizeof(ple_ctx2_h_));
  }
  logits_dirty_ = false;
  last_logits_slot_ = 0;
  cancel_flag_.store(false, std::memory_order_relaxed);
  hybrid_ = std::move(hy);

  reset_kv_prefix_hash();
  if (hybrid_.enabled() && static_cast<int32_t>(hybrid_.history_tokens().size()) == pos_ && pos_ > 0) {
    record_kv_prefix_tokens(0, hybrid_.history_tokens().data(), pos_);
  }
}

}  // namespace yskn_q4_vk
