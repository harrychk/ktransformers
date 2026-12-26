#ifndef CPUINFER_OPERATOR_AMX_FP4_AMX_MOE_H
#define CPUINFER_OPERATOR_AMX_FP4_AMX_MOE_H

/**
 * @file fp4-amx-moe.hpp
 * @brief MXFP4 MoE on Intel AMX-BF16 with the FP4 -> BF16 decode fused into the
 *        K loop (see la/amx_fp4_amx_kernel.hpp for the kernel and the buffer
 *        layout).
 *
 * Structurally this is AMX_FP4_MOE_TP from fp4-moe.hpp with three differences:
 *   * it dispatches to amx::fp4_amx_mat_mul (AMX tiles) instead of the
 *     AVX512-BF16 matvec/matmat of GemmKernel224MXFP4SmallKGroup;
 *   * it keeps the packed FP4 bytes as the resident weight format, so a layer
 *     costs 0.5 B/weight (6.8 GB) instead of 2 B/weight (27.2 GB);
 *   * the loads read the checkpoint tensors directly (no 6.8 GB row-major
 *     staging copy) and repack them into the AMX VNNI-chunk order in place.
 *
 * The activation buffer layout is the plain k-ordered one (no
 * `from_mat_natural`) because the decode emits k-ordered BF16 pairs directly,
 * so `prepare_decode_*` / `apply_decode_activation` are the AMX_MOE_BASE
 * defaults.
 */

#include <atomic>
#include <cstdio>
#include <cstdlib>

#include "la/amx_fp4_amx_kernel.hpp"
#include "moe_base.hpp"

template <class T = amx::GemmKernel224MXFP4AMX>
class AMX_FP4_AMX_MOE_TP : public AMX_MOE_BASE<T, AMX_FP4_AMX_MOE_TP<T>> {
 protected:
  using Base = AMX_MOE_BASE<T, AMX_FP4_AMX_MOE_TP<T>>;
  using Base::config_;
  using Base::down_ba_;
  using Base::down_bb_;
  using Base::down_bc_;
  using Base::gate_bb_;
  using Base::gate_bc_;
  using Base::gate_up_ba_;
  using Base::m_local_down_output_ptr_;
  using Base::m_local_gate_output_ptr_;
  using Base::m_local_input_ptr_;
  using Base::m_local_num_;
  using Base::m_local_swiglu_output_ptr_;
  using Base::m_local_up_output_ptr_;
  using Base::tp_part_idx;
  using Base::up_bb_;
  using Base::up_bc_;

 public:
  using typename Base::input_t;
  using typename Base::output_t;

  AMX_FP4_AMX_MOE_TP() = default;
  AMX_FP4_AMX_MOE_TP(GeneralMOEConfig config, int tp_part_idx_ = 0) : Base(config, tp_part_idx_) {}

  void derived_init() {
    auto& quant_config = config_.quant_config;
    if (quant_config.group_size != T::K_STEP || quant_config.zero_point) {
      throw std::runtime_error("MXFP4-AMX only supports group_size 32 without zero points");
    }
    if (config_.gate_projs.empty() && config_.gate_proj == nullptr) {
      throw std::runtime_error("MXFP4-AMX only supports packed FP4 weights with KGroup scales");
    }
    printf("Created MXFP4-AMX MoE TP %d at numa %d (M_STEP=%d N_STEP=%d K_STEP=%d, decode-in-registers)\n", tp_part_idx,
           numa_node_of_cpu(sched_getcpu()), T::M_STEP, T::N_STEP, T::K_STEP);
  }

  ~AMX_FP4_AMX_MOE_TP() = default;

  // ==========================================================================
  // CRTP buffer creation
  // ==========================================================================
  size_t buffer_a_required_size_impl(size_t m, size_t k) const { return T::BufferA::required_size(m, k); }
  size_t buffer_b_required_size_impl(size_t n, size_t k) const {
    return T::BufferB::required_size(n, k, config_.quant_config.group_size);
  }
  size_t buffer_c_required_size_impl(size_t m, size_t n) const { return T::BufferC::required_size(m, n); }

  std::shared_ptr<typename T::BufferA> make_buffer_a_impl(size_t m, size_t k, void* data) const {
    return std::make_shared<typename T::BufferA>(m, k, data);
  }
  std::shared_ptr<typename T::BufferB> make_buffer_b_impl(size_t n, size_t k, void* data) const {
    return std::make_shared<typename T::BufferB>(n, k, config_.quant_config.group_size, data);
  }
  std::shared_ptr<typename T::BufferC> make_buffer_c_impl(size_t m, size_t n, void* data) const {
    return std::make_shared<typename T::BufferC>(m, n, data);
  }

  // ==========================================================================
  // Prefill staging/epilogue hooks: with the direct-A kernel there is no A
  // repack and the BF16 epilogue happens inside the GEMM, so no `to_mat`.
  // ==========================================================================
  void prepare_prefill_gate_input(int expert_idx) { (void)expert_idx; }
  void prepare_prefill_down_input(int expert_idx) { (void)expert_idx; }

  /// Pad the gathered gate/up activation rows by 32 bf16 (one 64 B line): the
  /// kernel reads A straight from this buffer with row_stride = k + 32, which
  /// de-aliases the m-tile A loads in L1 (see prefill_a_row_pad in moe_base).
  static constexpr size_t prefill_a_row_pad() { return 32; }

  /// The down projection reads its A operand (the SwiGLU output) with the same
  /// L1-set problem as the gate/up A above.  Padding its row stride de-aliases
  /// those A-tile loads; apply_activation writes the padded layout directly, so
  /// there is no extra copy, and only the prefill GEMM reads it, so decode is
  /// untouched.  AMXFP4_DOWNPAD=0 disables it for A/B.
  static size_t prefill_down_a_row_pad() {
    static const size_t v = []() {
      const char* s = std::getenv("AMXFP4_DOWNPAD");
      return (s != nullptr && s[0] == '0') ? static_cast<size_t>(0) : static_cast<size_t>(32);
    }();
    return v;
  }

  /// B-stream ring depth / prefetch distance for the prefill GEMMs (0 = the
  /// round-3 two-buffer loop).  Separate knobs for gate/up and down because the
  /// down projection has only intermediate/32 = 18-72 k groups, where a deep
  /// prologue is a larger fraction of the work.  Defaults are the tuned fast
  /// path (AMXFP4_GU_RING=3 AMXFP4_GU_PFD=4 AMXFP4_ORDER=1, AMXFP4_DN_RING=3
  /// AMXFP4_DN_PFD=3); the decode path resets the thread-local setting, so
  /// qlen == 1 is unaffected.
  static amx::Fp4AmxRingCfg gate_up_ring_cfg() {
    static const amx::Fp4AmxRingCfg cfg =
        amx::fp4_amx_ring_cfg_from_env("AMXFP4_GU_RING", "AMXFP4_GU_PFD", "AMXFP4_ORDER", 3, 4, 1);
    return cfg;
  }
  static amx::Fp4AmxRingCfg down_ring_cfg() {
    static const amx::Fp4AmxRingCfg cfg =
        amx::fp4_amx_ring_cfg_from_env("AMXFP4_DN_RING", "AMXFP4_DN_PFD", "AMXFP4_ORDER", 3, 3, 1);
    return cfg;
  }

  /// Ring/prefetch setting for the low-M n-split tasks.  They stream one 256 B
  /// k-group per iteration straight from DRAM, so the default prefill distance
  /// (4 groups = 1 KB) is shorter than the ~100 ns DRAM latency at the low-M
  /// consumption rate; 8 groups is the measured sweet spot.  Separate knobs so
  /// the 4K prefill path keeps its own tuned defaults.
  static amx::Fp4AmxRingCfg lowm_gate_up_ring_cfg() {
    static const amx::Fp4AmxRingCfg cfg = amx::fp4_amx_ring_cfg_from_env(
        "KT_AMXFP4_LOWM_GU_RING", "KT_AMXFP4_LOWM_GU_PFD", "KT_AMXFP4_LOWM_ORDER", 4, 8, 1);
    return cfg;
  }
  static amx::Fp4AmxRingCfg lowm_down_ring_cfg() {
    static const amx::Fp4AmxRingCfg cfg = amx::fp4_amx_ring_cfg_from_env(
        "KT_AMXFP4_LOWM_DN_RING", "KT_AMXFP4_LOWM_DN_PFD", "KT_AMXFP4_LOWM_ORDER", 4, 8, 1);
    return cfg;
  }

  /// Low-M gate/up task count (mode 2, verify qlen 2..8 only).  The stock
  /// recommended_nth(576) = 3 hands each expert projection to 3 tasks; the
  /// low-M path splits n, so a finer split can balance the pool better.
  /// KT_AMXFP4_LOWM_GU_NTH selects it (0 = stock, default).  Capped by the
  /// 16-column granularity of n and by twice the NUMA pool size so the task
  /// queue stays bounded; qlen>8 or mode != 2 keep the original count.
  int prefill_gate_up_nth(int n, int qlen) const {
    const int base = T::recommended_nth(n);
    if (amx::fp4_amx_lowm_mode() != 2 || qlen <= 1 || qlen > 8) {
      // High-M prefill task granularity.  The stock count is one task per
      // 256-column n block (3 for the 576-column per-NUMA intermediate slice),
      // which leaves threads idle on the hot-expert tail of real (skewed)
      // routing: the 4K prompt's hot expert owns ~4.4K rows, i.e. ~46 m blocks
      // in three tasks.  A 24-way m split cuts the tail without changing the
      // kernel, the k order or the n range of a task -> bit-identical output.
      // Default 24 only for prompts >= 512 tokens; short prompts (a single m
      // block per expert) and the low-M (qlen 2..8) verify path keep the stock
      // count, where the finer split would only add no-op tasks.
      // KT_AMXFP4_PREFILL_GU_NTH=0 restores the stock count, N overrides it.
      if (qlen >= 512) {
        const char* s = std::getenv("KT_AMXFP4_PREFILL_GU_NTH");
        const int want = (s != nullptr && s[0] != '\0') ? std::atoi(s) : 24;
        if (want > 0) return want;
      }
      return base;
    }
    const int want = amx::fp4_amx_lowm_gu_nth();
    if (want <= 0) return base;
    int pool_threads = 16;
    if (config_.pool != nullptr && tp_part_idx >= 0 &&
        tp_part_idx < static_cast<int>(config_.pool->config.subpool_thread_count.size())) {
      pool_threads = config_.pool->config.subpool_thread_count[tp_part_idx];
    }
    int cap = std::min(std::max(1, n / 16), std::max(1, 2 * pool_threads));
    return std::min(want, cap);
  }

  void epilogue_gate_up(bool do_up, int expert_idx, int ith, int nth, int qlen) {
    if (qlen > 1) return;  // written by fp4_amx_mat_mul_direct_a_range
    Base::epilogue_gate_up(do_up, expert_idx, ith, nth, qlen);
  }

  void epilogue_down(int expert_idx, int ith, int nth, int qlen) {
    if (qlen > 1) return;
    Base::epilogue_down(expert_idx, ith, nth, qlen);
  }

  // ==========================================================================
  // GEMM dispatch
  //
  // Prefill (qlen > 1, AMX_MOE_BASE::forward_prefill):
  //   * A is read straight from the gathered row-major m x k block
  //     (m_local_input_ / m_local_gate_output_, lda = k) with the AMX tiles
  //     strided by k, so no `from_mat` repack of the activations is needed;
  //   * the epilogue writes BF16 rows directly out of the C tiles into
  //     m_local_*_output_ (no fp32 C buffer, no `to_mat` pass); the matching
  //     `to_mat` call in AMX_MOE_BASE becomes a no-op because dst_bf16 is set.
  // Decode (qlen == 1) keeps the k-tiled BufferA + fp32 C path, which pads the
  // single input row to a full 16-row tile.
  // ==========================================================================
  static bool lowm_debug_enabled() {
    static const bool v = std::getenv("KT_AMXFP4_LOWM_DEBUG") != nullptr;
    return v;
  }
  static void lowm_debug(const char* phase, int qlen, int m, int ith, int nth, int mode) {
    if (!lowm_debug_enabled()) return;
    static std::atomic<long> calls{0};
    const long c = calls.fetch_add(1);
    if (c < 24 || (c % 100000) == 0) {
      fprintf(stderr, "[lowm-dbg] call=%ld %s qlen=%d m=%d ith=%d nth=%d mode=%d\n", c, phase, qlen, m, ith, nth,
              mode);
      fflush(stderr);
    }
  }

  void do_gate_up_gemm(bool do_up, int expert_idx, int ith, int nth, int qlen) {
    int m = m_local_num_[expert_idx];
    const int n = config_.intermediate_size;
    const int k = config_.hidden_size;
    const int lowm_mode = amx::fp4_amx_lowm_mode();
    lowm_debug(do_up ? "up" : "gate", qlen, m, ith, nth, lowm_mode);
    // Low-M verify/decode dispatch: qlen <= 8 and per-expert m <= 8.  The task
    // `ith` owns a 16-column aligned slice of n (not an m block), so all nth
    // tasks do real work for an expert whose m is 1, instead of nth-1 of them
    // returning immediately.  Every column is still written exactly once.
    if (lowm_mode != 0 && qlen > 1 && qlen <= 8 && m <= 8) {
      int n0, n1;
      amx::fp4_amx_lowm_split_n(n, ith, nth, n0, n1);
      if (n0 >= n1) return;
      auto& bb = do_up ? up_bb_[expert_idx] : gate_bb_[expert_idx];
      ggml_bf16_t* dst = (do_up ? m_local_up_output_ptr_ : m_local_gate_output_ptr_)[expert_idx];
      if (lowm_mode == 1) {
        const ggml_bf16_t* a = m_local_input_ptr_[expert_idx];
        const int a_lda = k + static_cast<int>(prefill_a_row_pad());
        amx::LowMInput in{a, static_cast<size_t>(a_lda), 32};
        if (amx::fp4_amx_lowm_mat_mul<T>(in, m, n, n0, n1, k, bb.get(), dst, n)) return;
      }
      auto& bc = do_up ? up_bc_[expert_idx] : gate_bc_[expert_idx];
      bc->dst_bf16 = dst;
      amx::fp4_amx_ring_cfg() = lowm_gate_up_ring_cfg();
      const ggml_bf16_t* a = m_local_input_ptr_[expert_idx];
      const int a_lda = k + static_cast<int>(prefill_a_row_pad());
      if (amx::fp4_amx_lowm_n2_enabled()) {
        typename T::AView av;
        av.base = a;
        av.row_stride = static_cast<size_t>(a_lda);
        av.mt_stride = static_cast<size_t>(T::TILE_M) * a_lda;
        av.kstep_stride = 1;
        const amx::Fp4AmxRingCfg ring = lowm_gate_up_ring_cfg();
        if (amx::fp4_amx_lowm_n2_range<T>(m, n, k, av, bb.get(), bc.get(), n0, n1, ring.depth, ring.pfd,
                                          ring.dec_first)) {
          return;
        }
      }
      amx::fp4_amx_mat_mul_direct_a_range<T>(m, n, k, config_.quant_config.group_size, a, a_lda, bb.get(), bc.get(),
                                             n0, n1, 0, m);
      return;
    }
    if (qlen > 1) {
      // Prefill: the task's `ith` selects a slice of this expert's *m blocks*
      // (not of n), and one task covers the whole n range of both projections.
      // A thread therefore walks all n blocks of its own A rows, so the
      // gathered A block is fetched from DRAM once and stays L2-hot for the
      // remaining n blocks and for the up projection.  Splitting n across
      // threads instead multiplies the A DRAM traffic by the thread count.
      // The m split keeps the tasks small enough for real (skewed) routing,
      // where a single expert can own thousands of rows (m/M_STEP blocks).
      const int n_mb = (m + T::M_STEP - 1) / T::M_STEP;
      const int mb0 = static_cast<int>(static_cast<long>(ith) * n_mb / nth);
      const int mb1 = static_cast<int>(static_cast<long>(ith + 1) * n_mb / nth);
      gate_bc_[expert_idx]->dst_bf16 = m_local_gate_output_ptr_[expert_idx];
      up_bc_[expert_idx]->dst_bf16 = m_local_up_output_ptr_[expert_idx];
      if (mb0 >= mb1 || do_up) return;
      const ggml_bf16_t* a = m_local_input_ptr_[expert_idx];
      const int a_lda = k + static_cast<int>(prefill_a_row_pad());
      amx::fp4_amx_ring_cfg() = gate_up_ring_cfg();
      for (int proj = 0; proj < 2; ++proj) {
        auto& bb = proj ? up_bb_[expert_idx] : gate_bb_[expert_idx];
        auto& bc = proj ? up_bc_[expert_idx] : gate_bc_[expert_idx];
        amx::fp4_amx_mat_mul_direct_a_range<T>(m, n, k, config_.quant_config.group_size, a, a_lda, bb.get(),
                                               bc.get(), 0, n, mb0 * T::M_STEP, mb1 * T::M_STEP);
      }
    } else {
      // qlen == 1 decode: same low-M n split, reading the k-tiled BufferA
      // layout (one 32-wide k group per row at stride K_STEP*M_STEP).  The
      // caller's to_mat is disabled by seeding bc->dst_bf16.  Mode 1 uses the
      // AVX512-BF16 kernel, mode 2 keeps the AMX kernel but with the balanced
      // n split and the low-M ring/prefetch config (the stock decode driver
      // resets the ring to the serial two-buffer loop with no prefetch).
      if (lowm_mode != 0 && m <= 8) {
        int n0, n1;
        amx::fp4_amx_lowm_split_n(n, ith, nth, n0, n1);
        if (n0 < n1) {
          auto& bb = do_up ? up_bb_[expert_idx] : gate_bb_[expert_idx];
          auto& bc = do_up ? up_bc_[expert_idx] : gate_bc_[expert_idx];
          ggml_bf16_t* dst = (do_up ? m_local_up_output_ptr_ : m_local_gate_output_ptr_)[expert_idx];
          if (lowm_mode == 1) {
            const ggml_bf16_t* a = gate_up_ba_[expert_idx]->get_submat(m, k, 0, 0);
            amx::LowMInput in{a, 32, static_cast<size_t>(T::K_STEP) * T::M_STEP};
            if (amx::fp4_amx_lowm_mat_mul<T>(in, m, n, n0, n1, k, bb.get(), dst, n)) {
              bc->dst_bf16 = dst;
              return;
            }
          } else {
            bc->dst_bf16 = dst;
            amx::fp4_amx_ring_cfg() = lowm_gate_up_ring_cfg();
            if (amx::fp4_amx_lowm_n2_enabled()) {
              typename T::AView av;
              av.base = gate_up_ba_[expert_idx]->get_submat(m, k, 0, 0);
              av.row_stride = T::K_STEP;
              av.mt_stride = static_cast<size_t>(T::TILE_M) * T::K_STEP;
              av.kstep_stride = T::M_STEP;
              const amx::Fp4AmxRingCfg ring = lowm_gate_up_ring_cfg();
              if (amx::fp4_amx_lowm_n2_range<T>(m, n, k, av, bb.get(), bc.get(), n0, n1, ring.depth, ring.pfd,
                                                ring.dec_first)) {
                return;
              }
            }
            amx::fp4_amx_mat_mul_ktiled_range<T>(m, n, k, config_.quant_config.group_size,
                                                 gate_up_ba_[expert_idx], bb.get(), bc.get(), n0, n1);
            return;
          }
        }
      }
      auto& bb = do_up ? up_bb_[expert_idx] : gate_bb_[expert_idx];
      auto& bc = do_up ? up_bc_[expert_idx] : gate_bc_[expert_idx];
      bc->dst_bf16 = nullptr;
      amx::fp4_amx_mat_mul<T>(m, n, k, config_.quant_config.group_size, gate_up_ba_[expert_idx], bb, bc, ith, nth);
    }
  }

  void do_down_gemm(int expert_idx, int ith, int nth, int qlen) {
    int m = m_local_num_[expert_idx];
    const int n = config_.hidden_size;
    const int k = config_.intermediate_size;
    const int lowm_mode = amx::fp4_amx_lowm_mode();
    lowm_debug("down", qlen, m, ith, nth, lowm_mode);
    if (lowm_mode != 0 && qlen > 1 && qlen <= 8 && m <= 8) {
      int n0, n1;
      amx::fp4_amx_lowm_split_n(n, ith, nth, n0, n1);
      if (n0 >= n1) return;
      const size_t down_pad = prefill_down_a_row_pad();
      const bool padded = (down_pad != 0) && (m_local_swiglu_output_ptr_[expert_idx] != nullptr);
      const ggml_bf16_t* a = padded ? m_local_swiglu_output_ptr_[expert_idx] : m_local_gate_output_ptr_[expert_idx];
      const int a_lda = k + static_cast<int>(padded ? down_pad : 0);
      ggml_bf16_t* dst = m_local_down_output_ptr_[expert_idx];
      if (lowm_mode == 1) {
        amx::LowMInput in{a, static_cast<size_t>(a_lda), 32};
        if (amx::fp4_amx_lowm_mat_mul<T>(in, m, n, n0, n1, k, down_bb_[expert_idx].get(), dst, n)) return;
      }
      down_bc_[expert_idx]->dst_bf16 = dst;
      amx::fp4_amx_ring_cfg() = lowm_down_ring_cfg();
      if (amx::fp4_amx_lowm_n2_enabled()) {
        typename T::AView av;
        av.base = a;
        av.row_stride = static_cast<size_t>(a_lda);
        av.mt_stride = static_cast<size_t>(T::TILE_M) * a_lda;
        av.kstep_stride = 1;
        const amx::Fp4AmxRingCfg ring = lowm_down_ring_cfg();
        if (amx::fp4_amx_lowm_n2_range<T>(m, n, k, av, down_bb_[expert_idx].get(), down_bc_[expert_idx].get(), n0,
                                          n1, ring.depth, ring.pfd, ring.dec_first)) {
          return;
        }
      }
      amx::fp4_amx_mat_mul_direct_a_range<T>(m, n, k, config_.quant_config.group_size, a, a_lda,
                                             down_bb_[expert_idx].get(), down_bc_[expert_idx].get(), n0, n1, 0, m);
      return;
    }
    if (qlen > 1) {
      // Same m-block split as do_gate_up_gemm; the whole n range per task.
      const int n_mb = (m + T::M_STEP - 1) / T::M_STEP;
      const int mb0 = static_cast<int>(static_cast<long>(ith) * n_mb / nth);
      const int mb1 = static_cast<int>(static_cast<long>(ith + 1) * n_mb / nth);
      down_bc_[expert_idx]->dst_bf16 = m_local_down_output_ptr_[expert_idx];
      if (mb0 >= mb1) return;
      // A operand: the padded SwiGLU buffer when the pad is enabled (the
      // activation wrote it directly), otherwise the dense swiglu output.
      const size_t down_pad = prefill_down_a_row_pad();
      const bool padded = (down_pad != 0) && (m_local_swiglu_output_ptr_[expert_idx] != nullptr);
      const ggml_bf16_t* a = padded ? m_local_swiglu_output_ptr_[expert_idx] : m_local_gate_output_ptr_[expert_idx];
      const int a_lda = k + static_cast<int>(padded ? down_pad : 0);
      amx::fp4_amx_ring_cfg() = down_ring_cfg();
      amx::fp4_amx_mat_mul_direct_a_range<T>(m, n, k, config_.quant_config.group_size, a, a_lda,
                                             down_bb_[expert_idx].get(), down_bc_[expert_idx].get(), 0, n,
                                             mb0 * T::M_STEP, mb1 * T::M_STEP);
    } else {
      if (lowm_mode != 0 && m <= 8) {
        int n0, n1;
        amx::fp4_amx_lowm_split_n(n, ith, nth, n0, n1);
        if (n0 < n1) {
          ggml_bf16_t* dst = m_local_down_output_ptr_[expert_idx];
          if (lowm_mode == 1) {
            const ggml_bf16_t* a = down_ba_[expert_idx]->get_submat(m, k, 0, 0);
            amx::LowMInput in{a, 32, static_cast<size_t>(T::K_STEP) * T::M_STEP};
            if (amx::fp4_amx_lowm_mat_mul<T>(in, m, n, n0, n1, k, down_bb_[expert_idx].get(), dst, n)) {
              down_bc_[expert_idx]->dst_bf16 = dst;
              return;
            }
          } else {
            down_bc_[expert_idx]->dst_bf16 = dst;
            amx::fp4_amx_ring_cfg() = lowm_down_ring_cfg();
            if (amx::fp4_amx_lowm_n2_enabled()) {
              typename T::AView av;
              av.base = down_ba_[expert_idx]->get_submat(m, k, 0, 0);
              av.row_stride = T::K_STEP;
              av.mt_stride = static_cast<size_t>(T::TILE_M) * T::K_STEP;
              av.kstep_stride = T::M_STEP;
              const amx::Fp4AmxRingCfg ring = lowm_down_ring_cfg();
              if (amx::fp4_amx_lowm_n2_range<T>(m, n, k, av, down_bb_[expert_idx].get(),
                                                down_bc_[expert_idx].get(), n0, n1, ring.depth, ring.pfd,
                                                ring.dec_first)) {
                return;
              }
            }
            amx::fp4_amx_mat_mul_ktiled_range<T>(m, n, k, config_.quant_config.group_size, down_ba_[expert_idx],
                                                 down_bb_[expert_idx].get(), down_bc_[expert_idx].get(), n0, n1);
            return;
          }
        }
      }
      down_bc_[expert_idx]->dst_bf16 = nullptr;
      amx::fp4_amx_mat_mul<T>(m, n, k, config_.quant_config.group_size, down_ba_[expert_idx], down_bb_[expert_idx],
                              down_bc_[expert_idx], ith, nth);
    }
  }

  // ==========================================================================
  // Weight load: one (expert, TP part, n range) task at a time.  The source
  // pointers address the *full* checkpoint tensor; row/group offsets for this
  // TP part are supplied by TP_MOE<AMX_FP4_AMX_MOE_TP<K>>::load_weights.
  // ==========================================================================
  void load_weights() {
    // Driven by TP_MOE<AMX_FP4_AMX_MOE_TP<K>>::load_weights, which owns the
    // checkpoint pointers and the TP slicing.
  }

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
        "MXFP4-AMX keeps weights in the AMX VNNI-chunk layout; GPU-TP staging is not supported. "
        "Use method MXFP4 for hybrid GPU/CPU expert placement.");
  }
};

// ===========================================================================
// TP_MOE specialization: load straight from the checkpoint tensors.
// ===========================================================================
template <typename K>
class TP_MOE<AMX_FP4_AMX_MOE_TP<K>> : public TP_MOE<AMX_MOE_BASE<K, AMX_FP4_AMX_MOE_TP<K>>> {
 public:
  using Base = TP_MOE<AMX_MOE_BASE<K, AMX_FP4_AMX_MOE_TP<K>>>;
  using Base::Base;

  void load_weights() override {
    auto& config = this->config;
    auto& tps = this->tps;
    const int tp_count = this->tp_count;
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;
    const int group_size = config.quant_config.group_size;

    if (config.gate_projs.empty()) {
      throw std::runtime_error(
          "MXFP4-AMX requires per-expert checkpoint pointers (gate_projs/up_projs/down_projs); "
          "the Python MXFP4/AMXFP4 loader provides them.");
    }
    if (group_size != K::K_STEP) throw std::runtime_error("MXFP4-AMX requires group_size == 32");
    if (config.intermediate_size % tp_count) throw std::runtime_error("intermediate_size must divide tp_count");

    const int inter_full = config.intermediate_size;
    const int hidden = config.hidden_size;

    std::vector<std::exception_ptr> errors(tp_count);
    pool->dispense_backend()->do_numa_job([&, this](int i) {
      try {
        auto& tpc = tps[i]->config_;
        const int inter_part = tpc.intermediate_size;
        const int nth_gu = K::recommended_nth(inter_part);
        const int nth_d = K::recommended_nth(hidden);

        const size_t gate_row_off_bytes = static_cast<size_t>(i) * inter_part * (hidden / 2);
        const size_t gate_row_off = static_cast<size_t>(i) * inter_part;  // rows of the scale matrix
        const size_t down_group_off = static_cast<size_t>(i) * (inter_part / group_size);
        const size_t full_gu_group_stride = static_cast<size_t>(hidden) / group_size;
        const size_t full_down_group_stride = static_cast<size_t>(inter_full) / group_size;
        const size_t full_down_row_bytes = static_cast<size_t>(inter_full) / 2;

        // gate/up: TP split along n (rows) -> advance the source pointer
        pool->get_subpool(i)->do_work_stealing_job(
            nth_gu * tpc.expert_num, nullptr,
            [&, this, i, nth_gu, gate_row_off_bytes, hidden](int task_id) {
              const int expert_idx = task_id / nth_gu;
              const int ith = task_id % nth_gu;
              const uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
              const size_t row_bytes = static_cast<size_t>(hidden) / 2;
              tps[i]->gate_bb_[expert_idx]->from_raw_mat_strided(
                  (const uint8_t*)config.gate_projs[0][logical] + gate_row_off_bytes, row_bytes, 0, ith, nth_gu);
              tps[i]->up_bb_[expert_idx]->from_raw_mat_strided(
                  (const uint8_t*)config.up_projs[0][logical] + gate_row_off_bytes, row_bytes, 0, ith, nth_gu);
            },
            nullptr);

        // down: TP split along k (groups) -> byte offset inside each row
        pool->get_subpool(i)->do_work_stealing_job(
            nth_d * tpc.expert_num, nullptr,
            [&, this, i, nth_d, down_group_off, full_down_row_bytes](int task_id) {
              const int expert_idx = task_id / nth_d;
              const int ith = task_id % nth_d;
              const uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
              tps[i]->down_bb_[expert_idx]->from_raw_mat_strided((const uint8_t*)config.down_projs[0][logical],
                                                                 full_down_row_bytes, down_group_off * (group_size / 2),
                                                                 ith, nth_d);
            },
            nullptr);

        // scales: one task per expert covers every row / group of this part
        pool->get_subpool(i)->do_work_stealing_job(
            tpc.expert_num, nullptr,
            [&, this, i, down_group_off, full_gu_group_stride, full_down_group_stride, gate_row_off](int task_id) {
              const uint64_t logical = expert_map(physical_to_logical_map, task_id);
              // gate/up: TP splits n -> the part's rows start at i*inter_part
              // down:    TP splits k -> the part's groups start at down_group_off
              tps[i]->gate_bb_[task_id]->load_scale_e8_strided((const ggml_bf16_t*)config.gate_scales[0][logical],
                                                               full_gu_group_stride, 0, gate_row_off);
              tps[i]->up_bb_[task_id]->load_scale_e8_strided((const ggml_bf16_t*)config.up_scales[0][logical],
                                                             full_gu_group_stride, 0, gate_row_off);
              tps[i]->down_bb_[task_id]->load_scale_e8_strided((const ggml_bf16_t*)config.down_scales[0][logical],
                                                               full_down_group_stride, down_group_off, 0);
            },
            nullptr);
        printf("MXFP4-AMX TP %d load weight done (inter_part=%d, hidden=%d).\n", i, inter_part, hidden);
      } catch (...) {
        errors[i] = std::current_exception();
      }
    });
    for (int i = 0; i < tp_count; ++i) {
      if (!errors[i]) continue;
      try {
        std::rethrow_exception(errors[i]);
      } catch (const std::exception& e) {
        throw std::runtime_error("MXFP4-AMX weight load failed on TP/NUMA " + std::to_string(i) + ": " + e.what());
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
    throw std::runtime_error("MXFP4-AMX does not support GPU-TP weight staging");
  }
};

#endif  // CPUINFER_OPERATOR_AMX_FP4_AMX_MOE_H
