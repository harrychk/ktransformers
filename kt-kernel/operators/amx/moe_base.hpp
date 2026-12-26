/**
 * @Description  : Common AMX MoE base class extracted from K2 implementation.
 * @Author       : oql, Codex and Claude
 * @Date         : 2025-12-09
 * @Version      : 0.1.0
 * @LastEditors  : oql, Codex and Claude
 * @LastEditTime : 2025-12-09
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_OPERATOR_AMX_MOE_BASE_H
#define CPUINFER_OPERATOR_AMX_MOE_BASE_H

// #define FORWARD_TIME_PROFILE

#if defined(KT_ARM_SFT)
#include "operators/arm/simd_compat.hpp"
#else
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../cpu_backend/shared_mem_buffer.h"
#include "../../cpu_backend/worker_pool.h"
#include "../common.hpp"
#include "../moe-tp.hpp"
#include "la/amx.hpp"
#include "llama.cpp/ggml.h"

template <class T, class Derived>
class AMX_MOE_BASE {
 public:
  int tp_part_idx = 0;

  ggml_bf16_t* m_local_input_ = nullptr;
  ggml_bf16_t* m_local_gate_output_ = nullptr;
  ggml_bf16_t* m_local_up_output_ = nullptr;
  ggml_bf16_t* m_local_down_output_ = nullptr;
  /// Prefill-only padded destination of the SwiGLU output, i.e. the down
  /// projection's A operand (row pitch intermediate_size +
  /// prefill_down_a_row_pad).  apply_activation writes it directly, so the pad
  /// costs no copy.  Only allocated when the derived kernel asks for a non-zero
  /// pad; decode keeps using the dense m_local_gate_output_ layout, so its path
  /// stays byte-identical.
  ggml_bf16_t* m_local_swiglu_output_ = nullptr;

  /// AMXINT4 token-level A path (kernels with K::TOKEN_LEVEL_A): the qlen x
  /// hidden int8 activation matrix plus the per-token fp32 scale.  It is
  /// produced once per forward and then only gathered per expert, instead of
  /// gathering the bf16 rows topk times and re-running amax/scale/quantise for
  /// every (token, expert) pair.  Null for every other kernel.
  int8_t* m_quant_a_ = nullptr;
  float* m_quant_a_scale_ = nullptr;
  /// expert -> token ids in gather order, i.e. position p of expert e is
  /// token m_local_token_ids_[e][p] (ascending token order, matching the
  /// m_local_pos_ assignment).  Only maintained by the token-level A path.
  std::vector<std::vector<int>> m_local_token_ids_;
  /// Set by forward_prefill while its down GEMM runs: the int4 down epilogue
  /// then writes bf16 directly (K::FUSED_DOWN_BF16) and epilogue_down must not
  /// run to_mat.  Decode and the SFT forward never set it.
  bool m_prefill_down_fused_ = false;
  /// Same for gate/up.  On by default for AMXINT4 prefill since the fused
  /// epilogue proved bit-identical and ~1.7 ms faster at 4096 tokens;
  /// KT_INT4_FUSED_GATEUP=0 restores the fp32 C + to_mat path for A/B.
  bool m_prefill_gate_up_fused_ = false;

  std::vector<std::vector<int>> m_local_pos_;
  std::vector<int> m_local_num_;
  std::vector<int> m_expert_id_map_;
  std::vector<ggml_bf16_t*> m_local_input_ptr_;
  std::vector<ggml_bf16_t*> m_local_gate_output_ptr_;
  std::vector<ggml_bf16_t*> m_local_up_output_ptr_;
  std::vector<ggml_bf16_t*> m_local_down_output_ptr_;
  std::vector<ggml_bf16_t*> m_local_swiglu_output_ptr_;

  std::vector<std::shared_ptr<typename T::BufferA>> gate_up_ba_;
  std::vector<std::shared_ptr<typename T::BufferB>> gate_bb_;
  std::vector<std::shared_ptr<typename T::BufferC>> gate_bc_;
  std::vector<std::shared_ptr<typename T::BufferB>> up_bb_;
  std::vector<std::shared_ptr<typename T::BufferC>> up_bc_;
  std::vector<std::shared_ptr<typename T::BufferA>> down_ba_;
  std::vector<std::shared_ptr<typename T::BufferB>> down_bb_;
  std::vector<std::shared_ptr<typename T::BufferC>> down_bc_;

  size_t pool_count_ = 0;
  size_t gate_up_ba_pool_bytes_ = 0;
  size_t gate_bc_pool_bytes_ = 0;
  size_t up_bc_pool_bytes_ = 0;
  size_t down_ba_pool_bytes_ = 0;
  size_t down_bc_pool_bytes_ = 0;
  void* gate_up_ba_pool_ = nullptr;
  void* gate_bc_pool_ = nullptr;
  void* up_bc_pool_ = nullptr;
  void* down_ba_pool_ = nullptr;
  void* down_bc_pool_ = nullptr;

  // Contiguous 64B-aligned forward BufferB pools (one per proj per tp_part).
  // Owned by AMX_MOE_BASE and freed in ~AMX_MOE_BASE().
  void* gate_bb_pool_ = nullptr;
  void* up_bb_pool_ = nullptr;
  void* down_bb_pool_ = nullptr;
  size_t gate_bb_expert_bytes_ = 0;
  size_t up_bb_expert_bytes_ = 0;
  size_t down_bb_expert_bytes_ = 0;
  size_t gate_bb_pool_bytes_ = 0;
  size_t up_bb_pool_bytes_ = 0;
  size_t down_bb_pool_bytes_ = 0;

  GeneralMOEConfig config_;
  using input_t = ggml_bf16_t;
  using output_t = float;
  static constexpr double ELEMENT_SIZE = T::ELEMENT_SIZE;

  AMX_MOE_BASE(GeneralMOEConfig config, int tp_part_idx_) : tp_part_idx(tp_part_idx_), config_(config) {
    init();
    derived()->derived_init();
  }

  void set_staged_weight_pointers(void* gate, void* up, void* down, void* gate_scale, void* up_scale,
                                  void* down_scale) {
    config_.gate_proj = gate;
    config_.up_proj = up;
    config_.down_proj = down;
    config_.gate_scale = gate_scale;
    config_.up_scale = up_scale;
    config_.down_scale = down_scale;
  }

  void clear_staged_weight_pointers() {
    set_staged_weight_pointers(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  }

  void free_forward_bb_pools() noexcept {
    std::free(gate_bb_pool_);
    std::free(up_bb_pool_);
    std::free(down_bb_pool_);
    gate_bb_pool_ = up_bb_pool_ = down_bb_pool_ = nullptr;
  }

  void init() {
    if (config_.load && config_.path == "") {
      config_.load = false;
    }

    MemoryRequest mem_requests;
    const size_t ml = config_.max_len;
    const size_t k_tok = config_.num_experts_per_tok;
    const size_t H = config_.hidden_size;
    const size_t I = config_.intermediate_size;
    mem_requests.append_pointer(&m_local_input_, sizeof(ggml_bf16_t) * k_tok * ml * (H + Derived::prefill_a_row_pad()));
    if constexpr (amx::token_level_a_v<T>) {
      // One int8 row + one fp32 scale per token (a few tens of MB), replacing
      // topk redundant bf16 quantisation passes.  m_local_input_ stays
      // allocated because the SFT builds/fp4 kernels still gather bf16 into it
      // (only the AMX INT4 prefill path bypasses it).
      mem_requests.append_pointer(&m_quant_a_, sizeof(int8_t) * ml * H);
      mem_requests.append_pointer(&m_quant_a_scale_, sizeof(float) * ml);
    }
    if (!config_.reuse_recompute_workspace) {
      mem_requests.append_pointer(&m_local_gate_output_, sizeof(ggml_bf16_t) * k_tok * ml * I);
      mem_requests.append_pointer(&m_local_up_output_, sizeof(ggml_bf16_t) * k_tok * ml * I);
      mem_requests.append_pointer(&m_local_down_output_, sizeof(ggml_bf16_t) * k_tok * ml * H);
      const size_t down_pad = Derived::prefill_down_a_row_pad();
      if (down_pad != 0) {
        mem_requests.append_pointer(&m_local_swiglu_output_, sizeof(ggml_bf16_t) * k_tok * ml * (I + down_pad));
      }
    }

    m_local_pos_.resize(config_.max_len);
    for (int i = 0; i < config_.max_len; i++) {
      m_local_pos_[i].resize(config_.num_experts_per_tok);
    }
    m_expert_id_map_.resize(config_.expert_num);
    m_local_num_.resize(config_.expert_num);
    m_local_input_ptr_.resize(config_.expert_num);
    m_local_gate_output_ptr_.resize(config_.expert_num);
    m_local_up_output_ptr_.resize(config_.expert_num);
    m_local_down_output_ptr_.resize(config_.expert_num);
    m_local_swiglu_output_ptr_.resize(config_.expert_num);
    if constexpr (amx::token_level_a_v<T>) {
      m_local_token_ids_.resize(config_.expert_num);
    }

    auto alloc_bb_pool = [](size_t expert_num, size_t raw_bytes, size_t& stride, size_t& total) -> void* {
      // 64B-align per-expert stride; for BF16 with n,k multiples of 32, raw_bytes is a multiple of 2048B (zero
      // padding).
      stride = (raw_bytes + 63) & ~static_cast<size_t>(63);
      total = expert_num * stride;
      if (total == 0) return nullptr;
      void* ptr = nullptr;
      if (posix_memalign(&ptr, 64, total) != 0 || ptr == nullptr) {
        throw std::runtime_error("AMX_MOE_BASE: posix_memalign failed (" + std::to_string(total) + " bytes)");
      }
      return ptr;
    };

    try {
      const size_t gu_bytes = buffer_b_required_size(config_.intermediate_size, config_.hidden_size);
      const size_t dn_bytes = buffer_b_required_size(config_.hidden_size, config_.intermediate_size);
      gate_bb_pool_ = alloc_bb_pool(config_.expert_num, gu_bytes, gate_bb_expert_bytes_, gate_bb_pool_bytes_);
      up_bb_pool_ = alloc_bb_pool(config_.expert_num, gu_bytes, up_bb_expert_bytes_, up_bb_pool_bytes_);
      down_bb_pool_ = alloc_bb_pool(config_.expert_num, dn_bytes, down_bb_expert_bytes_, down_bb_pool_bytes_);
    } catch (...) {
      free_forward_bb_pools();
      throw;
    }

    for (size_t i = 0; i < config_.expert_num; i++) {
      gate_up_ba_.push_back(make_buffer_a(config_.max_len, config_.hidden_size, nullptr));
      gate_bc_.push_back(make_buffer_c(config_.max_len, config_.intermediate_size, nullptr));
      up_bc_.push_back(make_buffer_c(config_.max_len, config_.intermediate_size, nullptr));
      down_ba_.push_back(make_buffer_a(config_.max_len, config_.intermediate_size, nullptr));
      down_bc_.push_back(make_buffer_c(config_.max_len, config_.hidden_size, nullptr));

      auto* g_ptr = gate_bb_pool_ ? static_cast<uint8_t*>(gate_bb_pool_) + i * gate_bb_expert_bytes_ : nullptr;
      auto* u_ptr = up_bb_pool_ ? static_cast<uint8_t*>(up_bb_pool_) + i * up_bb_expert_bytes_ : nullptr;
      auto* d_ptr = down_bb_pool_ ? static_cast<uint8_t*>(down_bb_pool_) + i * down_bb_expert_bytes_ : nullptr;
      gate_bb_.push_back(make_buffer_b(config_.intermediate_size, config_.hidden_size, g_ptr));
      up_bb_.push_back(make_buffer_b(config_.intermediate_size, config_.hidden_size, u_ptr));
      down_bb_.push_back(make_buffer_b(config_.hidden_size, config_.intermediate_size, d_ptr));
    }
    // TODO: need update to all *.hpp
    // (config_.expert_num * T::M_STEP) in pool_count_ is to ensure padding for each experts.
    pool_count_ = (size_t)config_.max_len * config_.num_experts_per_tok + config_.expert_num * T::M_STEP;

    gate_up_ba_pool_bytes_ = buffer_a_required_size(pool_count_, config_.hidden_size) + pool_count_ * 64;
    gate_bc_pool_bytes_ = buffer_c_required_size(pool_count_, config_.intermediate_size) + pool_count_ * 64;
    up_bc_pool_bytes_ = buffer_c_required_size(pool_count_, config_.intermediate_size) + pool_count_ * 64;
    down_ba_pool_bytes_ = buffer_a_required_size(pool_count_, config_.intermediate_size) + pool_count_ * 64;
    down_bc_pool_bytes_ = buffer_c_required_size(pool_count_, config_.hidden_size) + pool_count_ * 64;

    if (!config_.reuse_recompute_workspace) {
      mem_requests.append_pointer(&gate_up_ba_pool_, gate_up_ba_pool_bytes_);
      mem_requests.append_pointer(&gate_bc_pool_, gate_bc_pool_bytes_);
      mem_requests.append_pointer(&up_bc_pool_, up_bc_pool_bytes_);
      mem_requests.append_pointer(&down_ba_pool_, down_ba_pool_bytes_);
      mem_requests.append_pointer(&down_bc_pool_, down_bc_pool_bytes_);
    }

    shared_mem_buffer_numa.alloc(tp_part_idx, this, mem_requests);
  }

  ~AMX_MOE_BASE() {
    shared_mem_buffer_numa.dealloc(tp_part_idx, this);
    free_forward_bb_pools();
  }

  std::pair<void*, size_t> forward_weight_pool_ptr(int proj) const {
    if (proj == 0) return {gate_bb_pool_, gate_bb_pool_bytes_};
    if (proj == 1) return {up_bb_pool_, up_bb_pool_bytes_};
    if (proj == 2) return {down_bb_pool_, down_bb_pool_bytes_};
    throw std::invalid_argument("invalid proj index");
  }

  size_t forward_weight_expert_bytes_for(int proj) const {
    if (proj == 0) return gate_bb_expert_bytes_;
    if (proj == 1) return up_bb_expert_bytes_;
    if (proj == 2) return down_bb_expert_bytes_;
    throw std::invalid_argument("invalid proj index");
  }

  void warm_up() {
    int qlen = config_.max_len;
    std::vector<uint8_t> input(sizeof(ggml_bf16_t) * qlen * config_.hidden_size);
    std::vector<uint8_t> output(sizeof(ggml_bf16_t) * qlen * config_.hidden_size);
    std::vector<int64_t> expert_ids(qlen * config_.num_experts_per_tok);
    std::vector<float> weights(qlen * config_.num_experts_per_tok);
    for (int i = 0; i < qlen * config_.num_experts_per_tok; i++) {
      expert_ids[i] = i % config_.expert_num;
      weights[i] = 0.01;
    }
    forward(qlen, config_.num_experts_per_tok, expert_ids.data(), weights.data(), input.data(), output.data());
  }

  void forward(int qlen, int k, const int64_t* expert_ids, const float* weights, const void* input, void* output) {
    if (qlen > 1) {
      forward_prefill(qlen, k, expert_ids, weights, input, output);
    } else {
      forward_decode(k, expert_ids, weights, input, output);
    }
  }

  template <typename... Args>
  void load_weights(Args&&... args) {
    derived()->load_weights(std::forward<Args>(args)...);
  }

  template <typename... Args>
  void write_weights_to_buffer(Args&&... args) const {
    derived_const()->write_weights_to_buffer(std::forward<Args>(args)...);
  }

  void forward_prefill(int qlen, int k, const int64_t* expert_ids, const float* weights, const void* input,
                       void* output) {
    auto pool = config_.pool->get_subpool(tp_part_idx);
#ifdef FORWARD_TIME_PROFILE
    auto start_time = std::chrono::high_resolution_clock::now();
    auto last = start_time;
    long prepare_time = 0, cpy_input_time = 0, q_input_time = 0, up_gate_time = 0;
    long act_time = 0, q_down_time = 0, down_time = 0, weight_time = 0;
    int max_local_num = 0;
#endif

    int activated_expert = 0;
    std::fill(m_local_num_.begin(), m_local_num_.end(), 0);
    if constexpr (amx::token_level_a_v<T>) {
      for (auto& tokens : m_local_token_ids_) tokens.clear();
    }
    for (int i = 0; i < qlen; i++) {
      for (int j = 0; j < k; j++) {
        if (config_.should_skip_expert(expert_ids[i * k + j])) {
          continue;
        }
        const int expert = static_cast<int>(expert_ids[i * k + j]);
        m_local_pos_[i][j] = m_local_num_[expert]++;
        if constexpr (amx::token_level_a_v<T>) {
          m_local_token_ids_[expert].push_back(i);
        }
      }
    }

    for (int i = 0; i < config_.expert_num; i++) {
      if (m_local_num_[i] > 0) {
#ifdef FORWARD_TIME_PROFILE
        max_local_num = std::max(max_local_num, m_local_num_[i]);
#endif
        m_expert_id_map_[activated_expert] = i;
        activated_expert++;
      }
    }

    size_t offset = 0;
    void* gate_up_ba_pool_ptr = gate_up_ba_pool_;
    void* gate_bc_pool_ptr = gate_bc_pool_;
    void* up_bc_pool_ptr = up_bc_pool_;
    void* down_ba_pool_ptr = down_ba_pool_;
    void* down_bc_pool_ptr = down_bc_pool_;
    constexpr size_t M_STEP = T::M_STEP;
    auto align64 = [](size_t v) { return (v + 63) & (~(size_t)63); };
    size_t used_pool_m = 0;
    size_t used_pool_bytes_a = 0, used_pool_bytes_bc_gate = 0, used_pool_bytes_bc_up = 0, used_pool_bytes_ba_down = 0,
           used_pool_bytes_bc_down = 0;

    // Padded SwiGLU destination for the down projection's A operand.  Only when
    // the kernel asked for the pad (prefill_down_a_row_pad) and init() allocated
    // it; otherwise the down projection reads the dense swiglu output as before.
    const size_t down_a_pad = Derived::prefill_down_a_row_pad();
    const bool down_a_padded = (down_a_pad != 0) && (m_local_swiglu_output_ != nullptr);
    for (int i = 0; i < config_.expert_num; i++) {
      m_local_input_ptr_[i] = m_local_input_ + offset * (config_.hidden_size + Derived::prefill_a_row_pad());
      m_local_gate_output_ptr_[i] = m_local_gate_output_ + offset * config_.intermediate_size;
      m_local_up_output_ptr_[i] = m_local_up_output_ + offset * config_.intermediate_size;
      m_local_down_output_ptr_[i] = m_local_down_output_ + offset * config_.hidden_size;
      if (down_a_padded) {
        m_local_swiglu_output_ptr_[i] = m_local_swiglu_output_ + offset * (config_.intermediate_size + down_a_pad);
      }
      offset += m_local_num_[i];

      if (m_local_num_[i] == 0) {
        continue;
      }

      size_t max_m = (m_local_num_[i] + M_STEP - 1) / M_STEP * M_STEP;
      gate_up_ba_[i]->max_m = max_m;
      gate_up_ba_[i]->set_data(gate_up_ba_pool_ptr);
      size_t ba_size = align64(buffer_a_required_size(max_m, config_.hidden_size));
      gate_up_ba_pool_ptr = (void*)((uintptr_t)gate_up_ba_pool_ptr + ba_size);

      gate_bc_[i]->max_m = max_m;
      gate_bc_[i]->set_data(gate_bc_pool_ptr);
      size_t bc_gate_size = align64(buffer_c_required_size(max_m, config_.intermediate_size));
      gate_bc_pool_ptr = (void*)((uintptr_t)gate_bc_pool_ptr + bc_gate_size);

      up_bc_[i]->max_m = max_m;
      up_bc_[i]->set_data(up_bc_pool_ptr);
      size_t bc_up_size = align64(buffer_c_required_size(max_m, config_.intermediate_size));
      up_bc_pool_ptr = (void*)((uintptr_t)up_bc_pool_ptr + bc_up_size);

      down_ba_[i]->max_m = max_m;
      down_ba_[i]->set_data(down_ba_pool_ptr);
      size_t ba_down_size = align64(buffer_a_required_size(max_m, config_.intermediate_size));
      down_ba_pool_ptr = (void*)((uintptr_t)down_ba_pool_ptr + ba_down_size);

      down_bc_[i]->max_m = max_m;
      down_bc_[i]->set_data(down_bc_pool_ptr);
      size_t bc_down_size = align64(buffer_c_required_size(max_m, config_.hidden_size));
      down_bc_pool_ptr = (void*)((uintptr_t)down_bc_pool_ptr + bc_down_size);

      used_pool_m += max_m;
      used_pool_bytes_a += ba_size;
      used_pool_bytes_bc_gate += bc_gate_size;
      used_pool_bytes_bc_up += bc_up_size;
      used_pool_bytes_ba_down += ba_down_size;
      used_pool_bytes_bc_down += bc_down_size;
    }

    assert(used_pool_m <= pool_count_);
    assert(used_pool_bytes_a <= gate_up_ba_pool_bytes_);
    assert(used_pool_bytes_bc_gate <= gate_bc_pool_bytes_);
    assert(used_pool_bytes_bc_up <= up_bc_pool_bytes_);
    assert(used_pool_bytes_ba_down <= down_ba_pool_bytes_);
    assert(used_pool_bytes_bc_down <= down_bc_pool_bytes_);

    // Env-gated AMXINT4 prefill stage profile (KT_INT4_PROFILE=1).  This is
    // independent of FORWARD_TIME_PROFILE so the split is readable without a
    // rebuild; it is compiled only for the token-level A kernel.
    const bool prof4 = amx::token_level_a_v<T> && int4_profile_enabled();
    std::chrono::steady_clock::time_point pr_t[8];
    if (prof4) pr_t[0] = std::chrono::steady_clock::now();

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      prepare_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    auto direct_or_pool = [&](int count, auto&& fn) {
      if (qlen < 10) {
        for (int i = 0; i < count; i++) {
          fn(i);
        }
      } else {
        pool->do_work_stealing_job(count, nullptr, fn, nullptr);
      }
    };

    auto gather_bf16_rows = [&]() {
      direct_or_pool(qlen, [&](int i) {
        for (int j = 0; j < k; j++) {
          if (config_.should_skip_expert(expert_ids[i * k + j])) {
            continue;
          }
          memcpy(m_local_input_ptr_[expert_ids[i * k + j]] +
                     m_local_pos_[i][j] * (config_.hidden_size + Derived::prefill_a_row_pad()),
                 (ggml_bf16_t*)input + i * config_.hidden_size, sizeof(ggml_bf16_t) * config_.hidden_size);
        }
      });
    };
    if constexpr (amx::token_level_a_v<T>) {
      if (int4_old_a()) {
        gather_bf16_rows();
      } else {
        // Token-level A: quantise every activation row exactly once, in parallel
        // over rows.  Each expert's A buffer then only receives the int8 bytes
        // of its own tokens (prepare_prefill_gate_input).  This is
        // bit-identical to the old per-expert path because the gather it
        // replaced was a plain memcpy of the same bf16 rows.
        direct_or_pool(qlen, [&](int i) {
          T::BufferA::quantize_tokens(m_quant_a_ + (size_t)i * config_.hidden_size, m_quant_a_scale_ + i,
                                      (const ggml_bf16_t*)input + (size_t)i * config_.hidden_size, 1,
                                      config_.hidden_size);
        });
      }
    } else {
      gather_bf16_rows();
    }

    if (prof4) pr_t[1] = std::chrono::steady_clock::now();

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      cpy_input_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    direct_or_pool(activated_expert, [this](int task_id) {
      int expert_idx = m_expert_id_map_[task_id];
      derived()->prepare_prefill_gate_input(expert_idx);
    });

    if (prof4) pr_t[2] = std::chrono::steady_clock::now();

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      q_input_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

#ifdef FORWARD_TIME_PROFILE
    std::atomic<long> gemm_us_gate_up{0}, tomat_us_gate_up{0}, gemm_us_down{0}, tomat_us_down{0};
#endif
    int nth = derived()->prefill_gate_up_nth(config_.intermediate_size, qlen);
    if constexpr (amx::fused_down_bf16_v<T>) {
      m_prefill_gate_up_fused_ = int4_fused_gate_up();
    }
    pool->do_work_stealing_job(
        nth * activated_expert * 2, [](int _) { T::config(); },
        [this, nth, qlen
#ifdef FORWARD_TIME_PROFILE
         ,
         &gemm_us_gate_up, &tomat_us_gate_up
#endif
    ](int task_id2) {
          int task_id = task_id2 / 2;
          bool do_up = task_id2 % 2;
          int expert_idx = m_expert_id_map_[task_id / nth];

          int ith = task_id % nth;
#ifdef FORWARD_TIME_PROFILE
          auto t0 = std::chrono::high_resolution_clock::now();
#endif
          derived()->do_gate_up_gemm(do_up, expert_idx, ith, nth, qlen);
#ifdef FORWARD_TIME_PROFILE
          auto t1 = std::chrono::high_resolution_clock::now();
#endif
          derived()->epilogue_gate_up(do_up, expert_idx, ith, nth, qlen);
#ifdef FORWARD_TIME_PROFILE
          auto t2 = std::chrono::high_resolution_clock::now();
          gemm_us_gate_up += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
          tomat_us_gate_up += std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
#endif
        },
        nullptr);

    if constexpr (amx::fused_down_bf16_v<T>) {
      m_prefill_gate_up_fused_ = false;
    }
    if (prof4) pr_t[3] = std::chrono::steady_clock::now();

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      up_gate_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    // SwiGLU goes straight into the (optionally padded) down-projection A
    // buffer: no extra copy, and the padded row pitch de-aliases the down
    // kernel's A-tile loads in L1 (see prefill_down_a_row_pad).
    if (down_a_padded) {
      apply_activation_to(activated_expert, nth, qlen, m_local_swiglu_output_ptr_,
                          config_.intermediate_size + down_a_pad);
    } else {
      apply_activation(activated_expert, nth, qlen);
    }

    if (prof4) pr_t[4] = std::chrono::steady_clock::now();

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      act_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    pool->do_work_stealing_job(
        activated_expert, nullptr,
        [this](int task_id) { derived()->prepare_prefill_down_input(m_expert_id_map_[task_id]); }, nullptr);

    if (prof4) pr_t[5] = std::chrono::steady_clock::now();

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      q_down_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    // The int4 down epilogue writes the bf16 output directly
    // (GemmKernel224Int4::apply_scale_to_bf16), so epilogue_down must not run
    // the fp32 C -> bf16 pass for this forward.  Only set while this GEMM runs:
    // decode and the SFT forward keep the historical path.
    if constexpr (amx::fused_down_bf16_v<T>) {
      m_prefill_down_fused_ = true;
    }
    nth = T::recommended_nth(config_.hidden_size);
    pool->do_work_stealing_job(
        nth * activated_expert, [](int _) { T::config(); },
        [this, nth, qlen
#ifdef FORWARD_TIME_PROFILE
         ,
         &gemm_us_down, &tomat_us_down
#endif
    ](int task_id) {
          int expert_idx = m_expert_id_map_[task_id / nth];
          int ith = task_id % nth;
#ifdef FORWARD_TIME_PROFILE
          auto t0 = std::chrono::high_resolution_clock::now();
#endif
          derived()->do_down_gemm(expert_idx, ith, nth, qlen);
#ifdef FORWARD_TIME_PROFILE
          auto t1 = std::chrono::high_resolution_clock::now();
#endif
          derived()->epilogue_down(expert_idx, ith, nth, qlen);
#ifdef FORWARD_TIME_PROFILE
          auto t2 = std::chrono::high_resolution_clock::now();
          gemm_us_down += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
          tomat_us_down += std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
#endif
        },
        nullptr);
    if constexpr (amx::fused_down_bf16_v<T>) {
      m_prefill_down_fused_ = false;
    }

    if (prof4) pr_t[6] = std::chrono::steady_clock::now();

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      down_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    pool->do_work_stealing_job(
        qlen, nullptr,
        [this, output, k, expert_ids, weights](int i) {
          for (int e = 0; e < config_.hidden_size; e += 32) {
            __m512 x0 = _mm512_setzero_ps();
            __m512 x1 = _mm512_setzero_ps();
            for (int j = 0; j < k; j++) {
              if (config_.should_skip_expert(expert_ids[i * k + j])) {
                continue;
              }
              __m512 weight = _mm512_set1_ps(weights[i * k + j]);
              __m512 down_output0, down_output1;
              avx512_32xbf16_to_32xfp32((__m512i*)(m_local_down_output_ptr_[expert_ids[i * k + j]] +
                                                   m_local_pos_[i][j] * config_.hidden_size + e),
                                        &down_output0, &down_output1);
              x0 = _mm512_fmadd_ps(down_output0, weight, x0);
              x1 = _mm512_fmadd_ps(down_output1, weight, x1);
            }
            auto f32out = (__m512*)((float*)output + i * config_.hidden_size + e);
            f32out[0] = x0;
            f32out[1] = x1;
          }
        },
        nullptr);

    if (prof4) {
      pr_t[7] = std::chrono::steady_clock::now();
      auto ms = [](auto a, auto b) {
        return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count() / 1000.0;
      };
      printf(
          "[int4prof] numa=%d qlen=%d experts=%d a_quant=%.2fms a_gather=%.2fms gateup=%.2fms act=%.2fms "
          "downq=%.2fms down=%.2fms merge=%.2fms total=%.2fms\n",
          tp_part_idx, qlen, activated_expert, ms(pr_t[0], pr_t[1]), ms(pr_t[1], pr_t[2]), ms(pr_t[2], pr_t[3]),
          ms(pr_t[3], pr_t[4]), ms(pr_t[4], pr_t[5]), ms(pr_t[5], pr_t[6]), ms(pr_t[6], pr_t[7]),
          ms(pr_t[0], pr_t[7]));
      fflush(stdout);
    }

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      weight_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    auto forward_total_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    printf(
        "Profiling Results (numa[%d]): activated_expert: %d, prepare: %ld us, cpy_input: %ld us, q_input: %ld us, "
        "up_gate: %ld us [gemm %ld + tomat %ld], act: %ld us, q_down: %ld us, down: %ld us [gemm %ld + tomat %ld], "
        "weight: %ld us, total: %ld us, max_local_num: %d, qlen: %d\n",
        tp_part_idx, activated_expert, prepare_time, cpy_input_time, q_input_time, up_gate_time,
        gemm_us_gate_up.load(), tomat_us_gate_up.load(), act_time, q_down_time, down_time, gemm_us_down.load(),
        tomat_us_down.load(), weight_time, forward_total_time, max_local_num, qlen);
#endif
  }

  void forward_decode(int k, const int64_t* expert_ids, const float* weights, const void* input, void* output) {
    int qlen = 1;
    auto pool = config_.pool->get_subpool(tp_part_idx);
#ifdef FORWARD_TIME_PROFILE
    auto start_time = std::chrono::high_resolution_clock::now();
    auto last = start_time;
    long q_input_time = 0, up_gate_time = 0, act_time = 0, q_down_time = 0, down_time = 0, weight_time = 0;
#endif

    int activated_expert = 0;
    std::fill(m_local_num_.begin(), m_local_num_.end(), 0);
    for (int i = 0; i < k; i++) {
      if (config_.should_skip_expert(expert_ids[i])) {
        continue;
      }
      m_expert_id_map_[activated_expert] = expert_ids[i];
      m_local_pos_[0][i] = 0;
      m_local_num_[expert_ids[i]] = qlen;
      activated_expert++;
    }

    size_t offset = 0;
    for (int i = 0; i < activated_expert; i++) {
      auto expert_idx = m_expert_id_map_[i];
      m_local_gate_output_ptr_[expert_idx] = m_local_gate_output_ + offset * config_.intermediate_size;
      m_local_up_output_ptr_[expert_idx] = m_local_up_output_ + offset * config_.intermediate_size;
      m_local_down_output_ptr_[expert_idx] = m_local_down_output_ + offset * config_.hidden_size;
      offset += qlen;
    }

    void* gate_bc_pool_ptr = gate_bc_pool_;
    void* up_bc_pool_ptr = up_bc_pool_;
    void* down_ba_pool_ptr = down_ba_pool_;
    void* down_bc_pool_ptr = down_bc_pool_;
    constexpr size_t M_STEP = T::M_STEP;
    auto align64 = [](size_t v) { return (v + 63) & (~(size_t)63); };
    size_t used_pool_m = 0;
    size_t used_pool_bytes_bc_gate = 0, used_pool_bytes_bc_up = 0, used_pool_bytes_ba_down = 0,
           used_pool_bytes_bc_down = 0;
    for (int i = 0; i < activated_expert; i++) {
      auto expert_idx = m_expert_id_map_[i];
      size_t max_m = (qlen + M_STEP - 1) / M_STEP * M_STEP;

      gate_bc_[expert_idx]->max_m = max_m;
      gate_bc_[expert_idx]->set_data(gate_bc_pool_ptr);
      size_t bc_gate_size = align64(buffer_c_required_size(max_m, config_.intermediate_size));
      gate_bc_pool_ptr = (void*)((uintptr_t)gate_bc_pool_ptr + bc_gate_size);

      up_bc_[expert_idx]->max_m = max_m;
      up_bc_[expert_idx]->set_data(up_bc_pool_ptr);
      size_t bc_up_size = align64(buffer_c_required_size(max_m, config_.intermediate_size));
      up_bc_pool_ptr = (void*)((uintptr_t)up_bc_pool_ptr + bc_up_size);

      down_ba_[expert_idx]->max_m = max_m;
      down_ba_[expert_idx]->set_data(down_ba_pool_ptr);
      size_t ba_down_size = align64(buffer_a_required_size(max_m, config_.intermediate_size));
      down_ba_pool_ptr = (void*)((uintptr_t)down_ba_pool_ptr + ba_down_size);

      down_bc_[expert_idx]->max_m = max_m;
      down_bc_[expert_idx]->set_data(down_bc_pool_ptr);
      size_t bc_down_size = align64(buffer_c_required_size(max_m, config_.hidden_size));
      down_bc_pool_ptr = (void*)((uintptr_t)down_bc_pool_ptr + bc_down_size);

      used_pool_m += max_m;
      used_pool_bytes_bc_gate += bc_gate_size;
      used_pool_bytes_bc_up += bc_up_size;
      used_pool_bytes_ba_down += ba_down_size;
      used_pool_bytes_bc_down += bc_down_size;
    }
    assert(used_pool_m <= pool_count_);
    assert(used_pool_bytes_bc_gate <= gate_bc_pool_bytes_);
    assert(used_pool_bytes_bc_up <= up_bc_pool_bytes_);
    assert(used_pool_bytes_ba_down <= down_ba_pool_bytes_);
    assert(used_pool_bytes_bc_down <= down_bc_pool_bytes_);

    void* gate_up_ba_pool_ptr = gate_up_ba_pool_;
    for (int i = 0; i < activated_expert; i++) {
      auto expert_idx = m_expert_id_map_[i];
      size_t max_m = (qlen + M_STEP - 1) / M_STEP * M_STEP;
      gate_up_ba_[expert_idx]->max_m = max_m;
      gate_up_ba_[expert_idx]->set_data(gate_up_ba_pool_ptr);
      size_t ba_size = align64(buffer_a_required_size(max_m, config_.hidden_size));
      gate_up_ba_pool_ptr = (void*)((uintptr_t)gate_up_ba_pool_ptr + ba_size);
      derived()->prepare_decode_gate_input(expert_idx, qlen, input);
    }

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      q_input_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    int nth = T::recommended_nth(config_.intermediate_size);
    pool->do_work_stealing_job(
        nth * activated_expert * 2, [](int _) { T::config(); },
        [this, nth, qlen](int task_id2) {
          int task_id = task_id2 / 2;
          bool do_up = task_id2 % 2;
          int expert_idx = m_expert_id_map_[task_id / nth];

          int ith = task_id % nth;
          derived()->do_gate_up_gemm(do_up, expert_idx, ith, nth, qlen);
          if (do_up) {
            up_bc_[expert_idx]->to_mat(qlen, m_local_up_output_ptr_[expert_idx], ith, nth);
          } else {
            gate_bc_[expert_idx]->to_mat(qlen, m_local_gate_output_ptr_[expert_idx], ith, nth);
          }
        },
        nullptr);

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      up_gate_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    derived()->apply_decode_activation(activated_expert, nth, qlen);

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      act_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    pool->do_work_stealing_job(
        activated_expert, nullptr,
        [this, qlen](int task_id) {
          int expert_idx = m_expert_id_map_[task_id];
          derived()->prepare_decode_down_input(expert_idx, qlen);
        },
        nullptr);

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      q_down_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    nth = T::recommended_nth(config_.hidden_size);
    pool->do_work_stealing_job(
        nth * activated_expert, [](int _) { T::config(); },
        [this, nth, qlen](int task_id) {
          int expert_idx = m_expert_id_map_[task_id / nth];
          int ith = task_id % nth;
          derived()->do_down_gemm(expert_idx, ith, nth, qlen);
          down_bc_[expert_idx]->to_mat(qlen, m_local_down_output_ptr_[expert_idx], ith, nth);
        },
        nullptr);

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      down_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    for (int e = 0; e < config_.hidden_size; e += 32) {
      __m512 x0 = _mm512_setzero_ps();
      __m512 x1 = _mm512_setzero_ps();
      for (int j = 0; j < k; j++) {
        if (config_.should_skip_expert(expert_ids[j])) {
          continue;
        }
        __m512 weight = _mm512_set1_ps(weights[j]);
        __m512 down_output0, down_output1;
        avx512_32xbf16_to_32xfp32(
            (__m512i*)(m_local_down_output_ptr_[expert_ids[j]] + m_local_pos_[0][j] * config_.hidden_size + e),
            &down_output0, &down_output1);
        x0 = _mm512_fmadd_ps(down_output0, weight, x0);
        x1 = _mm512_fmadd_ps(down_output1, weight, x1);
      }
      auto f32out = (__m512*)((float*)output + e);
      f32out[0] = x0;
      f32out[1] = x1;
    }

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      weight_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    auto forward_total_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    printf(
        "Profiling Results (numa[%d]): activated_expert: %d, q_input: %ld us, "
        "up_gate: %ld us, act: %ld us, q_down: %ld us, down: %ld us, weight: %ld us, total: %ld us\n",
        tp_part_idx, activated_expert, q_input_time, up_gate_time, act_time, q_down_time, down_time, weight_time,
        forward_total_time);
#endif
  }

 protected:
  /// Gate/up prefill task-count hook.  The default is the per-kernel n-block
  /// count (T::recommended_nth).  A kernel may return a finer split for shapes
  /// where the n split, not the m split, owns the parallelism -- the AMXFP4
  /// low-M verify path (m=1 per expert) overrides it.  Only the gate/up job
  /// uses this; the down job keeps T::recommended_nth(hidden_size).
  /// A/B switches for the AMXINT4 prefill optimisations (default: on).
  /// KT_INT4_OLD_A=1 restores the bf16 gather + per-expert from_mat quantisation;
  /// KT_INT4_OLD_DOWN=1 restores the fp32 C + BufferC::to_mat down epilogue.
  /// Both paths are bit-compatible by construction; the switches exist so the
  /// two can be timed/compared from one build.
  static bool int4_old_a() {
    static const bool v = []() {
      const char* e = std::getenv("KT_INT4_OLD_A");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
  }
  static bool int4_old_down() {
    static const bool v = []() {
      const char* e = std::getenv("KT_INT4_OLD_DOWN");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
  }
  /// Fuse the gate/up bf16 epilogue (default ON; KT_INT4_FUSED_GATEUP=0 off).
  static bool int4_fused_gate_up() {
    static const bool v = []() {
      const char* e = std::getenv("KT_INT4_FUSED_GATEUP");
      return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return v;
  }
  /// AMX/vec crossover for the AMXINT4 GEMMs: qlen >= this uses the AMX kernel,
  /// below it the AVX-512 vec kernel.  Default 0 (always AMX): with the B
  /// pipeline + stack-C epilogue the AMX kernel beat the vec kernel at every
  /// measured qlen (1/16/64/128/256/512/1024), so the old 4*E/topk=256 formula
  /// no longer marks a useful crossover.  KT_INT4_AMX_MIN_QLEN overrides it
  /// (0 = always AMX, huge = always vec) for A/B.
  static int int4_amx_min_qlen() {
    static const int v = []() {
      const char* e = std::getenv("KT_INT4_AMX_MIN_QLEN");
      return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    return v;
  }

  /// KT_INT4_PROFILE=1 enables the per-forward AMXINT4 prefill stage print.
  static bool int4_profile_enabled() {
    static const bool enabled = []() {
      const char* e = std::getenv("KT_INT4_PROFILE");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
  }

  int prefill_gate_up_nth(int n, int qlen) const {
    (void)qlen;
    return T::recommended_nth(n);
  }

  /// Extra bf16 elements per row of the gathered prefill activation matrix
  /// (m_local_input_, the gate/up A operand).  The AMXFP4 kernel sets 32 so the
  /// A-tile loads of the up to 6 m tiles of one k step land in different L1
  /// sets: with the dense stride (k = 5120 -> 10240 B = 160 cache lines) the 16
  /// rows of a tile map onto 2 sets and every m tile onto the same 2 sets,
  /// which thrashes the 12-way L1d and costs ~65 cycles per k step.  0 keeps
  /// the dense layout that BufferA::from_mat and the other kernels expect.
  static constexpr size_t prefill_a_row_pad() { return 0; }

  /// Extra bf16 elements per row of the *down* projection's A operand (the
  /// SwiGLU output).  Same L1-set argument as prefill_a_row_pad: the AMXFP4
  /// kernel asks for 32 and then reads the padded swiglu buffer with
  /// lda = intermediate_size + 32, which costs no repack and no copy because
  /// apply_activation writes the padded layout directly.  0 keeps the dense
  /// in-place swiglu layout that every other kernel uses.
  static constexpr size_t prefill_down_a_row_pad() { return 0; }

  Derived* derived() { return static_cast<Derived*>(this); }
  const Derived* derived_const() const { return static_cast<const Derived*>(this); }

  /// Prefill hooks: the default repacks the gathered activations into the
  /// k-tiled BufferA layout.  Kernels that read A directly out of the gathered
  /// m x k block (lda = k) override these as no-ops.
  void prepare_prefill_gate_input(int expert_idx) {
    if constexpr (amx::token_level_a_v<T>) {
      if (!int4_old_a()) {
        gate_up_ba_[expert_idx]->from_int8_rows(m_quant_a_, m_quant_a_scale_,
                                                m_local_token_ids_[expert_idx].data(),
                                                m_local_num_[expert_idx]);
        return;
      }
    }
    gate_up_ba_[expert_idx]->from_mat(m_local_num_[expert_idx], m_local_input_ptr_[expert_idx], 0, 1);
  }

  void prepare_prefill_down_input(int expert_idx) {
    down_ba_[expert_idx]->from_mat(m_local_num_[expert_idx], m_local_gate_output_ptr_[expert_idx], 0, 1);
  }

  /// Epilogue hooks: the default converts the fp32 C buffer to BF16 (to_mat).
  /// Kernels whose epilogue already wrote BF16 inside the GEMM override these.
  void epilogue_gate_up(bool do_up, int expert_idx, int ith, int nth, int qlen) {
    (void)qlen;
    if constexpr (amx::fused_down_bf16_v<T>) {
      if (m_prefill_gate_up_fused_) {
        (void)expert_idx;
        (void)ith;
        (void)nth;
        return;
      }
    }
    if (do_up) {
      up_bc_[expert_idx]->to_mat(m_local_num_[expert_idx], m_local_up_output_ptr_[expert_idx], ith, nth);
    } else {
      gate_bc_[expert_idx]->to_mat(m_local_num_[expert_idx], m_local_gate_output_ptr_[expert_idx], ith, nth);
    }
  }

  void epilogue_down(int expert_idx, int ith, int nth, int qlen) {
    (void)qlen;
    if constexpr (amx::fused_down_bf16_v<T>) {
      if (!int4_old_down()) {
        // forward_prefill's down GEMM already wrote bf16 through the fused
        // epilogue (apply_scale_to_bf16); nothing left to convert.
        (void)expert_idx;
        (void)ith;
        (void)nth;
        return;
      }
    }
    down_bc_[expert_idx]->to_mat(m_local_num_[expert_idx], m_local_down_output_ptr_[expert_idx], ith, nth);
  }

  void prepare_decode_gate_input(int expert_idx, int qlen, const void* input) {
    gate_up_ba_[expert_idx]->from_mat(qlen, (ggml_bf16_t*)input, 0, 1);
  }

  void prepare_decode_down_input(int expert_idx, int qlen) {
    down_ba_[expert_idx]->from_mat(qlen, m_local_gate_output_ptr_[expert_idx], 0, 1);
  }

  void apply_decode_activation(int activated_expert, int nth, int qlen) {
    apply_activation(activated_expert, nth, qlen);
  }

  // ============================================================================
  // Derived class initialization hook
  // Called after base class init() completes, allows derived classes to perform
  // their own initialization that depends on base class being fully initialized
  // ============================================================================
  void derived_init() {
    // Default implementation does nothing - derived classes can override
  }

  // ============================================================================
  // Virtual points for buffer creation and size calculation
  // Default implementations use group_size (for KGroup quantization like K2)
  // Derived classes (like moe.hpp) can override to not use group_size
  // ============================================================================

  size_t buffer_a_required_size(size_t m, size_t k) const { return derived_const()->buffer_a_required_size_impl(m, k); }
  size_t buffer_b_required_size(size_t n, size_t k) const { return derived_const()->buffer_b_required_size_impl(n, k); }
  size_t buffer_c_required_size(size_t m, size_t n) const { return derived_const()->buffer_c_required_size_impl(m, n); }

  std::shared_ptr<typename T::BufferA> make_buffer_a(size_t m, size_t k, void* data) const {
    return derived_const()->make_buffer_a_impl(m, k, data);
  }
  std::shared_ptr<typename T::BufferB> make_buffer_b(size_t n, size_t k, void* data) const {
    return derived_const()->make_buffer_b_impl(n, k, data);
  }
  std::shared_ptr<typename T::BufferC> make_buffer_c(size_t m, size_t n, void* data) const {
    return derived_const()->make_buffer_c_impl(m, n, data);
  }

  void apply_activation(int activated_expert, int nth, int qlen) {
    apply_activation_to(activated_expert, nth, qlen, m_local_gate_output_ptr_);
  }

  void apply_activation_to(int activated_expert, int nth, int qlen, const std::vector<ggml_bf16_t*>& destination_ptrs,
                           size_t dst_pitch = 0) {
    auto pool = config_.pool->get_subpool(tp_part_idx);
    if (dst_pitch == 0) dst_pitch = static_cast<size_t>(config_.intermediate_size);
    auto fn = [this, nth, &destination_ptrs, dst_pitch](int task_id) {
      int expert_idx = m_expert_id_map_[task_id / nth];
      int ith = task_id % nth;
      auto [n_start, n_end] = T::split_range_n(config_.intermediate_size, ith, nth);
      for (int i = 0; i < m_local_num_[expert_idx]; i++) {
        ggml_bf16_t* gate_output_ptr = &m_local_gate_output_ptr_[expert_idx][i * config_.intermediate_size];
        ggml_bf16_t* up_output_ptr = &m_local_up_output_ptr_[expert_idx][i * config_.intermediate_size];
        ggml_bf16_t* destination_ptr = &destination_ptrs[expert_idx][i * dst_pitch];
        for (int j = n_start; j < n_end; j += 32) {
          __m512 gate_val0, gate_val1, up_val0, up_val1;
          avx512_32xbf16_to_32xfp32((__m512i*)(gate_output_ptr + j), &gate_val0, &gate_val1);
          avx512_32xbf16_to_32xfp32((__m512i*)(up_output_ptr + j), &up_val0, &up_val1);
          __m512 result0 = amx::act_fn(gate_val0, up_val0, config_.swiglu_limit, config_.swiglu_alpha);
          __m512 result1 = amx::act_fn(gate_val1, up_val1, config_.swiglu_limit, config_.swiglu_alpha);
          avx512_32xfp32_to_32xbf16(&result0, &result1, (__m512i*)(destination_ptr + j));
        }
      }
    };

    if (activated_expert == 0) {
      return;
    }

    if (qlen < 10) {
      for (int task_id = 0; task_id < nth * activated_expert; task_id++) {
        fn(task_id);
      }
    } else {
      pool->do_work_stealing_job(nth * activated_expert, nullptr, fn, nullptr);
    }
  }
};

// ============================================================================
// TP_MOE specialization for AMX_MOE_BASE derived classes
// ============================================================================

template <class T, class Derived>
class TP_MOE<AMX_MOE_BASE<T, Derived>> : public TP_MOE_Common<AMX_MOE_BASE<T, Derived>> {
 public:
  using TP_MOE_Common<AMX_MOE_BASE<T, Derived>>::TP_MOE_Common;

  // Default load_weights implementation - can be overridden by derived TP_MOE classes
  void load_weights() override { throw std::runtime_error("Not Implemented"); }

  void write_weight_scale_to_buffer(int gpu_tp_count, int gpu_experts_num,
                                    const std::vector<uintptr_t>& w13_weight_ptrs,
                                    const std::vector<uintptr_t>& w13_scale_ptrs,
                                    const std::vector<uintptr_t>& w2_weight_ptrs,
                                    const std::vector<uintptr_t>& w2_scale_ptrs) {
    throw std::runtime_error("Not Implemented");
  }

  void merge_results(int qlen, void* output, bool incremental) override {
    auto& config = this->config;
    auto& tp_count = this->tp_count;
    auto& local_output_numa = this->local_output_numa;
    auto& tp_configs = this->tp_configs;

    auto merge_fn = [this, output, incremental, &config, &tp_count, &local_output_numa, &tp_configs](int token_nth) {
      float* merge_to = local_output_numa[0] + token_nth * tp_configs[0].hidden_size;
      if (incremental) {
        for (int e = 0; e < config.hidden_size; e += 32) {
          __m512 x0, x1;
          avx512_32xbf16_to_32xfp32((__m512i*)((ggml_bf16_t*)output + token_nth * config.hidden_size + e), &x0, &x1);
          *((__m512*)(merge_to + e)) = _mm512_add_ps(*((__m512*)(merge_to + e)), x0);
          *((__m512*)(merge_to + e + 16)) = _mm512_add_ps(*((__m512*)(merge_to + e + 16)), x1);
        }
      }
      for (int i = 1; i < tp_count; i++) {
        float* merge_from = local_output_numa[i] + token_nth * tp_configs[i].hidden_size;
        for (int e = 0; e < tp_configs[i].hidden_size; e += 16) {
          *((__m512*)(merge_to + e)) = _mm512_add_ps(*((__m512*)(merge_to + e)), *((__m512*)(merge_from + e)));
        }
      }
      for (int e = 0; e < config.hidden_size; e += 32) {
        __m512 x0 = *(__m512*)(merge_to + e);
        __m512 x1 = *(__m512*)(merge_to + e + 16);
        avx512_32xfp32_to_32xbf16(&x0, &x1, (__m512i*)((ggml_bf16_t*)output + token_nth * config.hidden_size + e));
      }
    };

    auto pool = config.pool;

    // The 4 -> 1 NUMA partial-sum combine used to run on WorkerPool's public
    // do_work_stealing_job, which always dispatches to subpool 0 (16 of the 64
    // threads).  This spreads the token range over every subpool instead: each
    // token's adds are unchanged and in the same order, so the output stays
    // bit-identical.  On by default for prefill-sized batches; the env
    // KT_AMXFP4_MERGE_MT=0 restores the single-subpool combine for A/B.
    const char* merge_mt_env = std::getenv("KT_AMXFP4_MERGE_MT");
    const bool merge_mt = (merge_mt_env == nullptr || merge_mt_env[0] != '0') && qlen >= 64;
    if (merge_mt) {
      const int nsub = static_cast<int>(pool->config.subpool_count);
      pool->dispense_backend()->do_numa_job([&](int numa_id) {
        const int lo = static_cast<int>(static_cast<long>(qlen) * numa_id / nsub);
        const int hi = static_cast<int>(static_cast<long>(qlen) * (numa_id + 1) / nsub);
        auto sub = pool->get_subpool(numa_id);
        sub->do_work_stealing_job(hi - lo, nullptr, [&](int k) { merge_fn(lo + k); }, nullptr);
      });
    } else {
      auto direct_or_pool = [&](int count, auto&& fn) {
        if (qlen < 10) {
          for (int i = 0; i < count; i++) {
            fn(i);
          }
        } else {
          pool->do_work_stealing_job(count, nullptr, fn, nullptr);
        }
      };

      direct_or_pool(qlen, merge_fn);
    }
  }

  void merge_results(int qlen, void* output) override { merge_results(qlen, output, false); }
};

#endif  // CPUINFER_OPERATOR_AMX_MOE_BASE_H
