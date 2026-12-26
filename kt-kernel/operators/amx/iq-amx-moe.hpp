#ifndef CPUINFER_OPERATOR_AMX_IQ_AMX_MOE_H
#define CPUINFER_OPERATOR_AMX_IQ_AMX_MOE_H

/**
 * @file iq-amx-moe.hpp
 * @brief GGUF IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / GGUF-MXFP4 routed
 *        experts on the AMX-BF16 IQ kernel (la/amx_iq_amx_kernel.hpp).
 *
 * This is the P2 glue between the P1 decode kernel and the generic
 * AMX_MOE_BASE (SwiGLU clamp, top-k combine, NUMA pool).  It has to solve one
 * problem the MXFP4 MoE (fp4-amx-moe.hpp) does not have: a layer's gate/up and
 * down projections generally use *different* GGUF formats (e.g. gate/up
 * IQ2_XXS + down IQ3_XXS), while AMX_MOE_BASE is parameterised by a single
 * kernel type T.
 *
 *   * `IQMoeKernel<GK, DK>` shims that: it inherits the gate/up kernel GK
 *     (tile geometry, BufferA, BufferC, AView, config()) and replaces the
 *     BufferB *slot* with a small tagged holder that owns either a GK buffer
 *     (gate/up) or a DK buffer (down).  `buffer_b_required_size_impl` and
 *     `make_buffer_b_impl` select the decoder from the (n, k) shape.
 *   * Every IQ kernel instantiation shares M_STEP=96 / K_STEP=32 / N_STEP=16 /
 *     N_BLOCK=256 / K_BLOCK=7168, so `BufferABF16Impl<K>` and
 *     `BufferCFP32NStep16Impl<K>` have identical layout for all seven formats.
 *     The GEMM driver below therefore keeps the gate/up A/C buffer objects and
 *     only instantiates the down kernel's `amx_gemm` / decode hook.
 *
 * Weight residency: each projection is packed once (`from_raw_mat_strided`)
 * straight out of the mmapped GGUF tensor into a 64-byte aligned BufferB owned
 * by AMX_MOE_BASE; the Python side keeps the mmap alive.  IQ2/IQ3 pack to
 * exactly the raw GGUF size, IQ3_S to 1.0364x (4-bit scale expansion), MXFP4 to
 * 1.0x.  CPU-only experts and the in-register AMX path only; GPU staging and
 * GPU-TP weight exchange throw.
 *
 * NUMA/TP: TP_MOE_Common splits `intermediate_size` evenly over the pool's
 * subpools (4 NUMA nodes here) and merges the 4 partial down outputs.  An even
 * 2304/4 = 576 split is *not* representable for the IQ formats: a GGUF
 * IQ2/IQ3 block covers 256 values and `BufferB`'s k must be a whole number of
 * blocks (the packer reads 256-value blocks).  `adjust_config()` therefore
 * re-splits the intermediate dimension in 256-value blocks (9 blocks over 4
 * nodes -> 3/2/2/2 = 768/512/512/512), keeping gate/up n slices and down k
 * slices identical per NUMA node.  Format alignment is preserved exactly; only
 * the per-node balance becomes 1.5:1.  tp_count == 1 is of course unchanged.
 *
 * Cross-process CPU-expert TP (`--kt-cpu-expert-tp shard`) reuses the same
 * machinery at one level up: Python hands this process only its own 256-block
 * slice of the intermediate dimension (9 blocks over 2 ranks -> 5/4 =
 * 1280/1024) with per-expert pointers pre-offset into the mmap, and sets
 * `source_intermediate_size` to the full checkpoint intermediate so the `down`
 * row pitch stays the unsharded one.  The `TP_MOE` below then splits *that
 * local slice* over the process's NUMA subpools.  The per-rank output is a
 * partial sum the caller all-reduces across TP ranks.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "la/amx_iq_amx_kernel.hpp"
#include "la/amx_iq_gemv.hpp"
#include "moe_base.hpp"

namespace iq_amx_moe {

/// GGML type ids of the routed-expert weight formats of the P2 checkpoint.
enum GgmlTypeId : int {
  kIq2Xxs = 16,
  kIq2Xs = 17,
  kIq3Xxs = 18,
  kIq3S = 21,
  kIq2S = 22,
  kMxfp4 = 39,
};

/// Decoder policy -> GGML type id (for the `gate_type`/`down_type` guard).
template <typename Dec>
struct TypeId;
template <>
struct TypeId<amx::Iq2XxsDecoder> {
  static constexpr int value = kIq2Xxs;
};
template <>
struct TypeId<amx::Iq2XsDecoder> {
  static constexpr int value = kIq2Xs;
};
template <>
struct TypeId<amx::Iq3XxsDecoder> {
  static constexpr int value = kIq3Xxs;
};
template <>
struct TypeId<amx::Iq3SDecoder> {
  static constexpr int value = kIq3S;
};
template <>
struct TypeId<amx::Iq2SDecoder> {
  static constexpr int value = kIq2S;
};
template <>
struct TypeId<amx::Mxfp4Decoder> {
  static constexpr int value = kMxfp4;
};

/**
 * Split of the intermediate dimension over the pool's NUMA parts.
 *
 * Two modes:
 *  * default (`KT_AMXIQ_SPLIT64` off): the 256-value-block split.  Only kicks in
 *    when the plain even split would not be a whole number of GGUF IQ2/IQ3
 *    blocks (2304 / 4 = 576 -> 768/512/512/512); otherwise the historical even
 *    split is kept unchanged.
 *  * `KT_AMXIQ_SPLIT64=1`: 64-value-chunk split.  2304 = 36 x 64 -> 4 x 576, so
 *    every NUMA part gets the same number of values (and the same number of
 *    32-value GGUF groups).  A part is then not a whole number of 256-value
 *    blocks and may start inside one; the packer/BufferB handle that through the
 *    intra-block group offset (see BufferBIQ2AMXImpl::from_raw_mat_groups).
 *    Only used when the plain even split is *not* already block aligned, so
 *    shapes like 2048/4 = 512 keep the historical layout bit for bit.
 *
 * `full` is the *unsharded* intermediate size, `idx` the NUMA/TP part index.
 */
struct TpSplit {
  static bool split64() { return amx::iq_split64_mode() != 0; }

  static bool block_split(int full, int nparts) {
    if (nparts <= 1 || full <= 0 || nparts > full) return false;
    if (full % 256 != 0) return false;
    const int uniform = full / nparts;
    return (uniform % 256 != 0) && (full / 256 >= nparts);
  }

  /// 64-value-chunk split: every part gets exactly `full / nparts` values, a
  /// whole number of 32-value GGUF groups (2 per 64-value chunk).
  static bool chunk_split(int full, int nparts) {
    if (!split64() || nparts <= 1 || full <= 0 || nparts > full) return false;
    if (full % nparts != 0) return false;
    const int uniform = full / nparts;
    if (uniform % 256 == 0) return false;  // the even split is already block aligned
    return uniform % 64 == 0 && uniform >= 64;
  }

  /// {first intermediate column, length} of part `idx`.
  static std::pair<int, int> part(int full, int nparts, int idx) {
    if (chunk_split(full, nparts)) {
      const int uniform = full / nparts;
      return {uniform * idx, uniform};
    }
    if (!block_split(full, nparts)) {
      const int uniform = full / nparts;
      return {uniform * idx, uniform};
    }
    const int blocks = full / 256;
    const int base = blocks / nparts;
    const int extra = blocks % nparts;
    int off = 0;
    for (int i = 0; i < idx; ++i) off += (base + (i < extra ? 1 : 0)) * 256;
    return {off, (base + (idx < extra ? 1 : 0)) * 256};
  }
};

}  // namespace iq_amx_moe

// ===========================================================================
// Kernel shim: gate/up kernel GK + down kernel DK in one AMX_MOE_BASE slot.
// ===========================================================================
template <typename GK, typename DK>
struct IQMoeKernel : public GK {
  using GateKernel = GK;
  using DownKernel = DK;
  using BufferA = typename GK::BufferA;
  using BufferC = typename GK::BufferC;

  /// Decode-friendly n-split granularity (P3-opt).  AMX_MOE_BASE creates
  /// `T::recommended_nth(n)` tasks per (expert, projection), so the stock
  /// `ceil(n / 256)` count is 3 for the 576-column per-NUMA intermediate slice
  /// and 2 for the 512-column ones: gate/up then has 6 experts x 2 projections
  /// x 3 = 36 equal-cost tasks over the 16 worker threads of a NUMA subpool,
  /// i.e. 2.25 waves -> the phase runs 3 waves and ~25 % of the gate/up time is
  /// lost to the tail.  8 tasks per (expert, projection) make that 96 tasks =
  /// 6.0 waves for every NUMA part of the 2304/4 split (and give the low-M
  /// kernel 16-column aligned ranges of 4-6 blocks).  The count is only ever
  /// *raised*, so the 28-way down split and every other shape keep their stock
  /// granularity; the prefill gate/up count is pinned back to the stock value by
  /// AMX_IQ_MOE_TP::prefill_gate_up_nth, and the weight-load packing keeps using
  /// GK/DK::recommended_nth directly, so no packed layout changes.
  static int recommended_nth(int n) {
    const int base = GK::recommended_nth(n);
    if (amx::iq_amx_lowm_mode() == 0) return base;
    const int want = amx::iq_amx_lowm_nth();
    if (want <= 0) return base;
    // AMX_MOE_BASE::apply_activation_to walks a task's intermediate range in
    // 32-value chunks (`for (j = n_start; j < n_end; j += 32)`), so an n-split
    // boundary that is not 32-column aligned makes the *last* chunk of a task
    // spill up to 16 columns into the next range -- and, for the final task,
    // past the end of the per-expert row (observed: cos 0.91 with nth = 16 for
    // the 768-column NUMA part, whose 48 blocks / 16 = 3 blocks = 48 columns is
    // not a multiple of 32).  Only ever raise the count to a value that keeps
    // every task on a whole, *even* number of 16-column blocks; otherwise keep
    // the stock count.
    const int blocks = n / GK::TILE_N;
    if (blocks <= 0) return base;
    int nth = (want < blocks) ? want : blocks;
    while (nth > 1 && (blocks % nth != 0 || (blocks / nth) % 2 != 0)) --nth;
    return (nth > base) ? nth : base;
  }

  /// One BufferB *slot* of AMX_MOE_BASE.  Exactly one member is populated:
  /// gate/up buffers hold the gate/up decoder, the down buffer the down one.
  struct BufferB {
    std::shared_ptr<typename GK::BufferB> gate_up;
    std::shared_ptr<typename DK::BufferB> down;
  };
};

// ===========================================================================
// AMX_IQ_MOE_TP: one NUMA/TP part of a GGUF IQ MoE layer.
// ===========================================================================
template <class GK, class DK>
class AMX_IQ_MOE_TP : public AMX_MOE_BASE<IQMoeKernel<GK, DK>, AMX_IQ_MOE_TP<GK, DK>> {
 protected:
  using Kernel = IQMoeKernel<GK, DK>;
  using Base = AMX_MOE_BASE<Kernel, AMX_IQ_MOE_TP<GK, DK>>;

 public:
  using typename Base::input_t;
  using typename Base::output_t;

  static constexpr int kGateTypeId = iq_amx_moe::TypeId<typename GK::Decoder>::value;
  static constexpr int kDownTypeId = iq_amx_moe::TypeId<typename DK::Decoder>::value;

  /// Re-split the intermediate dimension in whole 256-value blocks (see
  /// iq_amx_moe::TpSplit).  TP_MOE_Common has already divided the full
  /// intermediate size evenly over the pool's subpools, so it is recovered as
  /// `per_part * nparts`.
  static GeneralMOEConfig adjust_config(GeneralMOEConfig cfg, int part) {
    if (cfg.pool == nullptr) return cfg;
    const int nparts = cfg.pool->config.subpool_count;
    if (nparts <= 1 || part < 0 || part >= nparts) return cfg;
    const int full = cfg.intermediate_size * nparts;
    cfg.intermediate_size = iq_amx_moe::TpSplit::part(full, nparts, part).second;
    return cfg;
  }

  AMX_IQ_MOE_TP() = default;
  /// Used when a part is constructed directly (the TP_MOE specialization below
  /// constructs AMX_MOE_BASE with an already block-split config, exactly like
  /// the existing AMX MoE classes; see the note there).  This ctor keeps the
  /// class usable on its own and re-splits the even per-part slice recovered
  /// from the full intermediate size.
  AMX_IQ_MOE_TP(GeneralMOEConfig config, int tp_part_idx_ = 0)
      : Base(adjust_config(config, tp_part_idx_), tp_part_idx_) {}

  // ==========================================================================
  // Validation
  // ==========================================================================
  void derived_init() {
    const auto& q = this->config_.quant_config;
    if (q.group_size != 32 || q.zero_point) {
      throw std::runtime_error("IQ-AMX requires quant_config.group_size == 32 and zero_point == false");
    }
    if (this->config_.gate_type != kGateTypeId || this->config_.up_type != kGateTypeId) {
      throw std::runtime_error("IQ-AMX gate/up format mismatch: this binding decodes GGML type " +
                               std::to_string(kGateTypeId) + ", MOEConfig has gate_type=" +
                               std::to_string(this->config_.gate_type) + " up_type=" +
                               std::to_string(this->config_.up_type));
    }
    if (this->config_.down_type != kDownTypeId) {
      throw std::runtime_error("IQ-AMX down format mismatch: this binding decodes GGML type " +
                               std::to_string(kDownTypeId) +
                               ", MOEConfig has down_type=" + std::to_string(this->config_.down_type));
    }
    const int inter_gran = iq_amx_moe::TpSplit::split64() ? 64 : GK::Decoder::kBlockValues;
    if (this->config_.intermediate_size % inter_gran != 0) {
      throw std::runtime_error("IQ-AMX: the per-NUMA intermediate slice (" +
                               std::to_string(this->config_.intermediate_size) +
                               ") must be a whole number of " + std::to_string(inter_gran) +
                               "-value chunks; use tp_count 1, an intermediate_size divisible by tp_count*256,"
                               " or KT_AMXIQ_SPLIT64=1 with an intermediate_size divisible by tp_count*64");
    }
    if (this->config_.gate_projs.empty() || this->config_.up_projs.empty() ||
        this->config_.down_projs.empty()) {
      throw std::runtime_error(
          "IQ-AMX needs per-expert GGUF pointers (gate_projs/up_projs/down_projs); the P2 GGUF loader provides "
          "them before construction.");
    }
    gemv_ensure();
    printf(
        "Created IQ-AMX MoE TP %d at numa %d (gate/up type %d, down type %d, inter_part %d, hidden %d, "
        "M_STEP=%d K_STEP=%d N_STEP=%d, gemv=%d)\n",
        this->tp_part_idx, numa_node_of_cpu(sched_getcpu()), kGateTypeId, kDownTypeId,
        this->config_.intermediate_size, this->config_.hidden_size, Kernel::M_STEP, Kernel::K_STEP, Kernel::N_STEP,
        amx::iq_gemv_mode());
  }

  // ==========================================================================
  // CRTP buffer creation.  AMX_MOE_BASE allocates the BufferB blocks itself
  // with std::aligned_alloc(64, ...) -- the 64 B alignment the IQ packer and
  // the AMX tile loads require is never left to the caller.
  // ==========================================================================
  size_t buffer_a_required_size_impl(size_t m, size_t k) const { return GK::BufferA::required_size(m, k); }
  size_t buffer_b_required_size_impl(size_t n, size_t k) const {
    if (is_down_proj(n, k)) return DK::BufferB::required_size(n, k);
    return GK::BufferB::required_size(n, k);
  }
  size_t buffer_c_required_size_impl(size_t m, size_t n) const { return GK::BufferC::required_size(m, n); }

  std::shared_ptr<typename GK::BufferA> make_buffer_a_impl(size_t m, size_t k, void* data) const {
    return std::make_shared<typename GK::BufferA>(static_cast<int>(m), static_cast<int>(k), data);
  }
  std::shared_ptr<typename Kernel::BufferB> make_buffer_b_impl(size_t n, size_t k, void* data) const {
    auto bb = std::make_shared<typename Kernel::BufferB>();
    if (is_down_proj(n, k)) {
      bb->down = std::make_shared<typename DK::BufferB>(static_cast<int>(n), static_cast<int>(k), data);
    } else {
      bb->gate_up = std::make_shared<typename GK::BufferB>(static_cast<int>(n), static_cast<int>(k), data);
    }
    return bb;
  }
  std::shared_ptr<typename GK::BufferC> make_buffer_c_impl(size_t m, size_t n, void* data) const {
    return std::make_shared<typename GK::BufferC>(static_cast<int>(m), static_cast<int>(n), data);
  }

  /// AMX_MOE_BASE asks for three BufferB shapes: (inter, hidden) twice for
  /// gate/up and (hidden, inter) once for down.  inter != hidden here.
  bool is_down_proj(size_t n, size_t k) const {
    return n == static_cast<size_t>(this->config_.hidden_size) &&
           k == static_cast<size_t>(this->config_.intermediate_size);
  }

  // ==========================================================================
  // P5a: Q8_K int8 GEMV scratch (P5b: m <= 8 decode/verify shapes, all formats)
  //
  // The activation of a projection is quantized *once* per (expert, projection)
  // in the AMX_MOE_BASE prepare hooks -- those run before the phase's jobs are
  // dispatched, so the n-split tasks of the phase only read it.  The storage is
  // static because the CRTP part objects are constructed as bare
  // AMX_MOE_BASE instances (a derived data member would sit outside the object,
  // see the note on TP_MOE); one instance per (GK, DK) binding, indexed
  // [part][slot][row] so the 4 NUMA parts never share a buffer.
  // ==========================================================================
  static constexpr int kGemvRows = 8;  // P5b: 1..8 (DSpark verify T ~ 4..6)
  /// >= the largest number of activated experts per token (topk + deferred); an
  /// expert that does not fit falls back to AMX-BF16 instead of sharing a slot.
  static constexpr int kGemvSlots = 32;
  static inline std::vector<int8_t> gemv_qs_[2];
  static inline std::vector<float> gemv_ds_[2];
  static inline int gemv_k_[2] = {0, 0};
  static inline int gemv_parts_ = 0;

  /// True when either projection of this binding has a GEMV implementation
  /// (all six formats since P5b: IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/MXFP4).
  static constexpr bool kGemvGate = amx::IqGemvSupported<typename GK::Decoder>::value;
  static constexpr bool kGemvDown = amx::IqGemvSupported<typename DK::Decoder>::value;

  /// (Re)allocate the scratch for this (binding, pool, hidden/inter) shape.
  ///
  /// The four NUMA/TP parts do NOT agree on k: `adjust_config` splits the
  /// intermediate dimension in 256-value blocks (768/512/512/512), so the down
  /// projection's k is 768 on part 0 and 512 on the others.  The scratch is
  /// therefore sized for the *maximum* k seen (grow-only, so the result is
  /// independent of the order in which the parts are constructed -- they are
  /// built by a work-stealing job) and every part lays its rows out with its own
  /// k inside its own [part][slot] window.
  void gemv_ensure() {
    if (amx::iq_gemv_mode() == 0 || (!kGemvGate && !kGemvDown)) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    const int parts = (this->config_.pool != nullptr) ? this->config_.pool->config.subpool_count : 1;
    const int ks[2] = {this->config_.hidden_size, this->config_.intermediate_size};
    bool realloc = (gemv_parts_ != parts);
    int kmax[2];
    for (int p = 0; p < 2; ++p) {
      kmax[p] = std::max(gemv_k_[p], ks[p]);
      realloc = realloc || (kmax[p] != gemv_k_[p]);
    }
    if (!realloc) return;
    gemv_parts_ = parts;
    for (int p = 0; p < 2; ++p) {
      gemv_k_[p] = kmax[p];
      const size_t base = static_cast<size_t>(parts) * kGemvSlots * kGemvRows;
      gemv_qs_[p].assign(base * kmax[p], 0);
      // One fp32 per 32 values: covers both Q8_K (k/256 scales, first k/256
      // slots per row used) and KT_AMXIQ_GEMV_ACT32 (k/32 scales), so flipping
      // the env switch needs no reallocation.
      gemv_ds_[p].assign(base * (kmax[p] / 32), 0.0f);
    }
  }

  /// Position of `expert_idx` in the current forward's activated-expert map
  /// (m_expert_id_map_ is filled before the prepare hooks run, and both the
  /// quantizer and the GEMV dispatch resolve the slot the same way).
  int gemv_slot(int expert_idx) const {
    const int n = static_cast<int>(this->m_expert_id_map_.size());
    for (int i = 0; i < n && i < kGemvSlots; ++i) {
      if (this->m_expert_id_map_[i] == expert_idx) return i;
    }
    return -1;
  }

  int8_t* gemv_qs_ptr(int proj, int slot) {
    return gemv_qs_[proj].data() +
           (static_cast<size_t>(this->tp_part_idx) * kGemvSlots + slot) * kGemvRows * gemv_k_[proj];
  }
  float* gemv_ds_ptr(int proj, int slot) {
    return gemv_ds_[proj].data() +
           (static_cast<size_t>(this->tp_part_idx) * kGemvSlots + slot) * kGemvRows * gemv_ds_stride(proj);
  }
  /// Per-row pitch (fp32) of the activation-scale scratch: k/32 (ACT32), with
  /// the Q8_K path writing only the first k/256 slots of each row.
  int gemv_ds_stride(int proj) const { return gemv_k_[proj] / 32; }

  /// Q8_K-quantize the rows of one projection's activation (no-op when the GEMV
  /// is disabled or the shape is outside m <= kGemvRows).  `k` is this part's
  /// projection length; the rows of one (part, slot) window are laid out with
  /// stride `k` and the window itself is `gemv_k_[proj]` (the max over parts).
  void gemv_quantize(int proj, int expert_idx, const ggml_bf16_t* src, int rows, int ld, int k) {
    if (amx::iq_gemv_mode() == 0 || src == nullptr || rows <= 0 || rows > kGemvRows) return;
    if (k <= 0 || k > gemv_k_[proj] || gemv_qs_[proj].empty() || ld < k) return;
    const int slot = gemv_slot(expert_idx);
    if (slot < 0) return;
    int8_t* qs = gemv_qs_ptr(proj, slot);
    float* ds = gemv_ds_ptr(proj, slot);
    const int stride = gemv_ds_stride(proj);
    const int blk = (amx::iq_gemv_act32() != 0) ? 32 : 256;
    // S2: the KT_AMXIQ_SPLIT64 down projection has k = 576, i.e. two whole
    // 256-value Q8_K blocks plus a 64-value tail (quantize_q8_ceil_bf16).  The
    // ACT32 variant covers every k % 32 == 0 shape and needs no special case.
    const bool ceil_q8k = (blk == 256) && (k % 256 != 0) && (k % 32 == 0);
    if (k % blk != 0 && !ceil_q8k) return;
    if (ld == k) {
      if (ceil_q8k) {
        amx::quantize_q8_ceil_bf16(src, rows, k, qs, ds, stride);
      } else {
        amx::quantize_q8_blocks_bf16(src, rows, k, blk, qs, ds, stride);
      }
    } else {
      for (int r = 0; r < rows; ++r) {
        if (ceil_q8k) {
          amx::quantize_q8_ceil_bf16(src + static_cast<size_t>(r) * ld, 1, k, qs + static_cast<size_t>(r) * k,
                                     ds + static_cast<size_t>(r) * stride, stride);
        } else {
          amx::quantize_q8_blocks_bf16(src + static_cast<size_t>(r) * ld, 1, k, blk,
                                       qs + static_cast<size_t>(r) * k, ds + static_cast<size_t>(r) * stride,
                                       stride);
        }
      }
    }
  }

  /// BufferA repack (base behaviour, the AMX path needs it) + Q8_K activation.
  void prepare_decode_gate_input(int expert_idx, int qlen, const void* input) {
    Base::prepare_decode_gate_input(expert_idx, qlen, input);
    gemv_quantize(0, expert_idx, static_cast<const ggml_bf16_t*>(input), qlen, this->config_.hidden_size,
                  this->config_.hidden_size);
  }
  void prepare_prefill_gate_input(int expert_idx) {
    Base::prepare_prefill_gate_input(expert_idx);
    gemv_quantize(0, expert_idx, this->m_local_input_ptr_[expert_idx], this->m_local_num_[expert_idx],
                  this->config_.hidden_size, this->config_.hidden_size);
  }
  void prepare_decode_down_input(int expert_idx, int qlen) {
    Base::prepare_decode_down_input(expert_idx, qlen);
    // The per-NUMA-part SwiGLU buffer is *part-local* (its gate/up output holds
    // this part's intermediate slice), and BufferB's down k = 0 is that same
    // slice's first column, so no global k offset is applied here.
    gemv_quantize(1, expert_idx, this->m_local_gate_output_ptr_[expert_idx], qlen,
                  this->config_.intermediate_size, this->config_.intermediate_size);
  }
  void prepare_prefill_down_input(int expert_idx) {
    Base::prepare_prefill_down_input(expert_idx);
    gemv_quantize(1, expert_idx, this->m_local_gate_output_ptr_[expert_idx], this->m_local_num_[expert_idx],
                  this->config_.intermediate_size, this->config_.intermediate_size);
  }

  /// Can (qlen, m) use the int8 GEMV for `proj` with hidden/inter k == gemv_k_?
  bool gemv_ready(int proj, int expert_idx, int m, int qlen, int k) {
    if (proj == 0 ? !kGemvGate : !kGemvDown) return false;
    if (amx::iq_gemv_mode() == 0) return false;
    if (m <= 0 || m > kGemvRows) return false;
    if (qlen > amx::iq_gemv_max_rows()) return false;
    if (gemv_qs_[proj].empty() || k > gemv_k_[proj]) return false;
    return gemv_slot(expert_idx) >= 0;
  }

  // ==========================================================================
  // GEMM dispatch
  //
  // v1 uses one path for decode and prefill: A is repacked into the k-tiled
  // BufferA by AMX_MOE_BASE (`from_mat`), the kernel accumulates into the fp32
  // BufferC and the base epilogue converts to BF16.  The n split over the
  // worker threads is the IQ kernel's 16-row aligned `split_range_n`, so the
  // fused-BF16 direct-A prefill path of the FP4 AMX MoE is *not* used (it would
  // need the padded row-major A; P2b can add it behind the same hooks).
  // ==========================================================================
  template <typename K, typename BA, typename BC>
  static void gemm_impl(int m, int n, int n_start, int n_end, int k, BA* ba, typename K::BufferB* bb, BC* bc,
                        int m_start = 0, int m_end = -1) {
    if (n_start >= n_end) return;
    if (m_end < 0) m_end = m;
    const bool fused = bc->dst_bf16 != nullptr;
    const int dst_ld = bc->n;
    for (int m_begin = m_start; m_begin < m_end; m_begin += K::M_STEP) {
      typename K::AView av;
      av.base = ba->get_submat(m, k, m_begin, 0);
      av.row_stride = K::K_STEP;
      av.mt_stride = static_cast<size_t>(K::TILE_M) * K::K_STEP;
      av.kstep_stride = K::M_STEP;
      for (int n_begin = n_start; n_begin < n_end; n_begin += K::N_STEP) {
        alignas(64) float cbuf[K::M_STEP * K::N_STEP];
        float* c = fused ? cbuf : bc->get_submat(m, n, m_begin, n_begin);
        K::amx_gemm(m, n, k, m_begin, n_begin, av, bb, c, bc->dst_bf16, dst_ld);
      }
    }
  }

  void do_gate_up_gemm(bool do_up, int expert_idx, int ith, int nth, int qlen) {
    const int m = this->m_local_num_[expert_idx];
    if (m <= 0) return;
    const int n = this->config_.intermediate_size;
    const int k = this->config_.hidden_size;
    auto& bb = do_up ? this->up_bb_[expert_idx] : this->gate_bb_[expert_idx];
    auto& bc = do_up ? this->up_bc_[expert_idx] : this->gate_bc_[expert_idx];
    const auto [n0, n1] = GK::split_range_n(n, ith, nth);
    if (n0 >= n1) return;
    // P3-opt low-M dispatch (m <= 8, qlen <= 8): one 16-row A/C tile, C tile kept
    // on the stack and the BF16 rows written straight into the projection output
    // (`dst_bf16`), which also turns the caller's BufferC::to_mat into a no-op.
    // Same decode, same k order, same tdpbf16ps sequence -> bit-identical output.
    // P5a: int8 VNNI GEMV (IQ2_XXS/IQ3_XXS) for the m <= 4 decode/verify shapes.
    // It writes the projection's BF16 output directly and sets `dst_bf16` so the
    // caller's BufferC::to_mat stays a no-op, exactly like the low-M path.
    if constexpr (kGemvGate) {
      if (gemv_ready(0, expert_idx, m, qlen, k)) {
        ggml_bf16_t* dst = (do_up ? this->m_local_up_output_ptr_ : this->m_local_gate_output_ptr_)[expert_idx];
        const int slot = gemv_slot(expert_idx);
        bc->dst_bf16 = dst;
        amx::iq_gemv<GK>(m, n0, n1, k, gemv_qs_ptr(0, slot), gemv_ds_ptr(0, slot), gemv_ds_stride(0),
                         bb->gate_up.get(), dst, bc->n);
        return;
      }
    }
    if (amx::iq_amx_lowm_mode() != 0 && qlen <= 8 && m <= 8) {
      bc->dst_bf16 = (do_up ? this->m_local_up_output_ptr_ : this->m_local_gate_output_ptr_)[expert_idx];
      amx::iq_amx_ring_cfg() = amx::iq_amx_lowm_ring_cfg();
      gemm_impl<GK>(m, n, n0, n1, k, this->gate_up_ba_[expert_idx].get(), bb->gate_up.get(), bc.get(), 0, m);
      return;
    }
    bc->dst_bf16 = nullptr;
    amx::iq_amx_ring_cfg() = amx::IqAmxRingCfg{};
    gemm_impl<GK>(m, n, n0, n1, k, this->gate_up_ba_[expert_idx].get(), bb->gate_up.get(), bc.get());
  }

  void do_down_gemm(int expert_idx, int ith, int nth, int qlen) {
    const int m = this->m_local_num_[expert_idx];
    if (m <= 0) return;
    const int n = this->config_.hidden_size;
    const int k = this->config_.intermediate_size;
    auto& bb = this->down_bb_[expert_idx];
    auto& bc = this->down_bc_[expert_idx];
    const auto [n0, n1] = DK::split_range_n(n, ith, nth);
    if (n0 >= n1) return;
    if constexpr (kGemvDown) {
      if (gemv_ready(1, expert_idx, m, qlen, k)) {
        ggml_bf16_t* dst = this->m_local_down_output_ptr_[expert_idx];
        const int slot = gemv_slot(expert_idx);
        bc->dst_bf16 = dst;
        amx::iq_gemv<DK>(m, n0, n1, k, gemv_qs_ptr(1, slot), gemv_ds_ptr(1, slot), gemv_ds_stride(1),
                         bb->down.get(), dst, bc->n);
        return;
      }
    }
    if (amx::iq_amx_lowm_mode() != 0 && qlen <= 8 && m <= 8) {
      bc->dst_bf16 = this->m_local_down_output_ptr_[expert_idx];
      amx::iq_amx_ring_cfg() = amx::iq_amx_lowm_ring_cfg();
      gemm_impl<DK>(m, n, n0, n1, k, this->down_ba_[expert_idx].get(), bb->down.get(), bc.get(), 0, m);
      return;
    }
    bc->dst_bf16 = nullptr;
    amx::iq_amx_ring_cfg() = amx::IqAmxRingCfg{};
    gemm_impl<DK>(m, n, n0, n1, k, this->down_ba_[expert_idx].get(), bb->down.get(), bc.get());
  }

  /// Gate/up task count hook (AMX_MOE_BASE): real prompts (qlen > 8) keep the
  /// stock per-NUMA count so the prefill GEMM's A-block L2 reuse pattern is
  /// unchanged; the low-M verify/decode shapes (qlen <= 8) use the decode-friendly
  /// count of IQMoeKernel::recommended_nth.  The down job always uses
  /// T::recommended_nth(hidden_size), i.e. the stock 28-way split.
  int prefill_gate_up_nth(int n, int qlen) const {
    if (qlen > 1 && qlen <= 8) return Kernel::recommended_nth(n);
    return GK::recommended_nth(n);
  }


  // ==========================================================================
  // Weight load (driven by TP_MOE<AMX_IQ_MOE_TP<GK, DK>>::load_weights, which
  // owns the checkpoint pointers and the TP slicing).
  // ==========================================================================
  void load_weights() {}

  void write_weights_to_buffer(int gpu_tp_count, int cpu_tp_count, int expert_id, const GeneralMOEConfig& full_config,
                               const std::vector<uintptr_t>& w13_weight_ptrs,
                               const std::vector<uintptr_t>& w13_scale_ptrs,
                               const std::vector<uintptr_t>& w2_weight_ptrs,
                               const std::vector<uintptr_t>& w2_scale_ptrs) const {
    (void)gpu_tp_count;
    (void)cpu_tp_count;
    (void)expert_id;
    (void)full_config;
    (void)w13_weight_ptrs;
    (void)w13_scale_ptrs;
    (void)w2_weight_ptrs;
    (void)w2_scale_ptrs;
    throw std::runtime_error(
        "IQ-AMX keeps the GGUF blocks in the AMX VNNI-chunk BufferB layout; GPU-TP staging is not supported "
        "(CPU-only experts).");
  }
};

// ===========================================================================
// TP_MOE specialization: pack the GGUF tensors straight into BufferB.
// ===========================================================================
template <typename GK, typename DK>
class TP_MOE<AMX_IQ_MOE_TP<GK, DK>>
    : public TP_MOE<AMX_MOE_BASE<IQMoeKernel<GK, DK>, AMX_IQ_MOE_TP<GK, DK>>> {
 public:
  using Base = TP_MOE<AMX_MOE_BASE<IQMoeKernel<GK, DK>, AMX_IQ_MOE_TP<GK, DK>>>;
  using MoeBase = AMX_MOE_BASE<IQMoeKernel<GK, DK>, AMX_IQ_MOE_TP<GK, DK>>;
  using MoeTp = AMX_IQ_MOE_TP<GK, DK>;

  /// Custom construction.  TP_MOE_Common can only divide the intermediate
  /// dimension *evenly* over the pool's subpools, and an even 2304/4 = 576
  /// slice is not a whole number of 256-value GGUF blocks (the IQ packer works
  /// on whole blocks).  Its `PartFactory` hook lets us hand each NUMA part a
  /// block-aligned slice (768/512/512/512) while keeping every part's gate/up n
  /// range identical to its down k range -- the merge across the 4 partial down
  /// outputs still reconstructs the full intermediate dimension.
  ///
  /// Note: like every other AMX MoE in this tree (AMX_FP4_AMX_MOE_TP, ...) the
  /// part object is a bare AMX_MOE_BASE; the CRTP `derived()` hooks are
  /// provided by AMX_IQ_MOE_TP and the class deliberately adds no data members.
  explicit TP_MOE(const GeneralMOEConfig& cfg) : Base(cfg, make_part_factory(cfg)) {}

  ~TP_MOE() { release_packed_weights(); }

  /// One part per NUMA subpool, each with its block-aligned intermediate slice.
  static typename Base::PartFactory make_part_factory(const GeneralMOEConfig& cfg) {
    const int nparts = (cfg.pool != nullptr) ? cfg.pool->config.subpool_count : 1;
    const int full = cfg.intermediate_size;
    return [full, nparts](const GeneralMOEConfig& part_cfg, int i) -> std::unique_ptr<MoeBase> {
      GeneralMOEConfig part = part_cfg;
      part.intermediate_size = iq_amx_moe::TpSplit::part(full, nparts, i).second;
      return std::unique_ptr<MoeBase>(new MoeBase(part, i));
    };
  }

  /// AMX_MOE_BASE hands the three per-expert BufferB blocks to
  /// std::aligned_alloc() but never frees them (production keeps every layer
  /// alive for the whole run).  A caller that builds and destroys layers
  /// sequentially -- the P2a load/RSS harness, a model reload -- would
  /// otherwise leak one packed layer per construction, so release them with the
  /// owning TP layer.  The workspace itself is released by ~TP_MOE_Common.
  void release_packed_weights() {
    for (auto& tp : this->tps) {
      if (tp == nullptr) continue;
      for (auto* vec : {&tp->gate_bb_, &tp->up_bb_, &tp->down_bb_}) {
        for (auto& bb : *vec) {
          if (bb == nullptr) continue;
          auto release = [](auto& buf) {
            if (buf && buf->b != nullptr) {
              std::free(buf->b);
              buf->b = nullptr;
              buf->d = nullptr;
            }
          };
          release(bb->gate_up);
          release(bb->down);
        }
      }
    }
  }

  // ==========================================================================
  // Weight load: one task per (expert, TP part, n/k range).  The source
  // pointers address the *full* checkpoint tensor of each expert; the row
  // offset (gate/up n split) and the in-row byte offset (down k split) select
  // this part's slice.
  // ==========================================================================
  void load_weights() override {
    auto& config = this->config;
    auto& tps = this->tps;
    const int tp_count = this->tp_count;
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = static_cast<const uint64_t*>(config.physical_to_logical_map);

    if (config.gate_projs.empty() || config.up_projs.empty() || config.down_projs.empty()) {
      throw std::runtime_error(
          "IQ-AMX requires per-expert checkpoint pointers (gate_projs/up_projs/down_projs); the P2 GGUF loader "
          "provides them.");
    }
    if (config.quant_config.group_size != 32 || config.quant_config.zero_point) {
      throw std::runtime_error("IQ-AMX requires quant_config.group_size == 32 without zero points");
    }
    for (const auto* lst : {&config.gate_projs, &config.up_projs, &config.down_projs}) {
      if (lst->size() < 1 || (*lst)[0].size() < static_cast<size_t>(config.expert_num)) {
        throw std::runtime_error("IQ-AMX per-expert pointer list is shorter than expert_num");
      }
    }

    const int hidden = config.hidden_size;
    const int inter_full = config.intermediate_size;
    const int expert_num = config.expert_num;
    // Both row pitches are *full* tensor pitches: the TP slicing changes the
    // row offset (gate/up n split) or the byte offset inside each row (down k
    // split), never the source row length.
    const size_t gu_row_bytes =
        static_cast<size_t>(hidden) / GK::Decoder::kBlockValues * GK::Decoder::kBlockBytes;
    // Cross-process CPU-expert TP (`--kt-cpu-expert-tp shard`): the Python side
    // keeps every expert but passes only this rank's 256-value-block
    // intermediate slice as `intermediate_size` (1280/1024 of 2304 for tp2) and
    // offsets the per-expert pointers into the GGUF mmap.  The `down` rows are
    // still pitched by the *full* checkpoint intermediate size, so the source
    // pitch comes from source_intermediate_size (0 = unsharded).  The same
    // field is then what the per-part k offsets below are relative to the
    // (already offset) base pointer, so no extra global offset is applied.
    const int inter_src = (config.source_intermediate_size > 0) ? config.source_intermediate_size : inter_full;
    if (inter_src % DK::Decoder::kBlockValues != 0) {
      throw std::runtime_error("IQ-AMX: source intermediate size " + std::to_string(inter_src) +
                               " is not a whole number of " + std::to_string(DK::Decoder::kBlockValues) +
                               "-value GGUF blocks");
    }
    const size_t dn_row_bytes =
        static_cast<size_t>(inter_src) / DK::Decoder::kBlockValues * DK::Decoder::kBlockBytes;

    std::vector<std::exception_ptr> errors(tp_count);
    pool->dispense_backend()->do_numa_job([&, this](int i) {
      try {
        const auto [inter_off, inter_part] = iq_amx_moe::TpSplit::part(inter_full, tp_count, i);
        const size_t dn_k_byte_off =
            static_cast<size_t>(inter_off) / DK::Decoder::kBlockValues * DK::Decoder::kBlockBytes;
        // S2: a 64-value-chunk part may start inside a 256-value source block, in
        // which case the down k split is a *group* offset (inter_off / 32) and the
        // packer re-derives the block / intra-block address of every group.  A 0
        // group offset -- and every default-mode part -- keeps the block-byte path.
        const bool chunk_k = (inter_off % static_cast<int>(DK::Decoder::kBlockValues)) != 0;
        const int dn_k_group_off = inter_off / 32;
        const int nth_gu = GK::recommended_nth(inter_part);
        const int nth_d = DK::recommended_nth(hidden);
        printf("IQ-AMX TP %d: inter [%d, %d) of %d (gate/up n split, down k split; source pitch %d), "
               "nth_gu=%d nth_d=%d%s\n",
               i, inter_off, inter_off + inter_part, inter_full, inter_src, nth_gu, nth_d,
               chunk_k ? " [64-chunk group-offset pack]" : "");

        // gate/up: TP splits n (rows) -> row_off = inter_off, k stays full.
        pool->get_subpool(i)->do_work_stealing_job(
            nth_gu * expert_num, nullptr,
            [&, i, nth_gu, inter_off](int task_id) {
              const int expert_idx = task_id / nth_gu;
              const int ith = task_id % nth_gu;
              const uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
              const uint8_t* gate_src = static_cast<const uint8_t*>(config.gate_projs[0][logical]);
              const uint8_t* up_src = static_cast<const uint8_t*>(config.up_projs[0][logical]);
              tps[i]->gate_bb_[expert_idx]->gate_up->from_raw_mat_strided(gate_src, gu_row_bytes, 0, inter_off, ith,
                                                                         nth_gu);
              tps[i]->up_bb_[expert_idx]->gate_up->from_raw_mat_strided(up_src, gu_row_bytes, 0, inter_off, ith,
                                                                       nth_gu);
            },
            nullptr);

        // down: TP splits k (256-value blocks, or 32-value groups for a 64-chunk
        // part) -> src_k offset, row_off = 0.
        pool->get_subpool(i)->do_work_stealing_job(
            nth_d * expert_num, nullptr,
            [&, i, nth_d, dn_k_byte_off, dn_k_group_off, chunk_k](int task_id) {
              const int expert_idx = task_id / nth_d;
              const int ith = task_id % nth_d;
              const uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
              const uint8_t* down_src = static_cast<const uint8_t*>(config.down_projs[0][logical]);
              if (chunk_k) {
                tps[i]->down_bb_[expert_idx]->down->from_raw_mat_groups(down_src, dn_row_bytes, dn_k_group_off, 0,
                                                                       ith, nth_d);
              } else {
                tps[i]->down_bb_[expert_idx]->down->from_raw_mat_strided(down_src, dn_row_bytes, dn_k_byte_off, 0,
                                                                        ith, nth_d);
              }
            },
            nullptr);
        printf("IQ-AMX TP %d load weight done (inter_part=%d, hidden=%d).\n", i, inter_part, hidden);
      } catch (...) {
        errors[i] = std::current_exception();
      }
    });
    for (int i = 0; i < tp_count; ++i) {
      if (!errors[i]) continue;
      try {
        std::rethrow_exception(errors[i]);
      } catch (const std::exception& e) {
        throw std::runtime_error("IQ-AMX weight load failed on TP/NUMA " + std::to_string(i) + ": " + e.what());
      }
    }
    this->weights_loaded = true;
  }

  void write_weight_scale_to_buffer(int gpu_tp_count, int expert_id, const std::vector<uintptr_t>& w13_weight_ptrs,
                                    const std::vector<uintptr_t>& w13_scale_ptrs,
                                    const std::vector<uintptr_t>& w2_weight_ptrs,
                                    const std::vector<uintptr_t>& w2_scale_ptrs) {
    (void)gpu_tp_count;
    (void)expert_id;
    (void)w13_weight_ptrs;
    (void)w13_scale_ptrs;
    (void)w2_weight_ptrs;
    (void)w2_scale_ptrs;
    throw std::runtime_error("IQ-AMX does not support GPU-TP weight staging (CPU-only experts).");
  }
};

#endif  // CPUINFER_OPERATOR_AMX_IQ_AMX_MOE_H
