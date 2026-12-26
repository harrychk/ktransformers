#ifndef AMX_FP4_AMX_KERNEL_HPP
#define AMX_FP4_AMX_KERNEL_HPP

/**
 * @file amx_fp4_amx_kernel.hpp
 * @brief MXFP4 (E2M1 nibble + UE8M0 group-32 scale) MoE GEMM on Intel AMX
 *        (tdpbf16ps) with the FP4 -> BF16 decode fused into the K loop.
 *
 * Unlike GemmKernel224MXFP4SmallKGroup (operators/amx/fp4-moe.hpp), which is an
 * AVX512-BF16 mat-vec/mat-mat kernel driven by _mm512_dpbf16_ps, this kernel
 * keeps the checkpoint's packed FP4 bytes as the resident weight format and
 * feeds AMX's 16x32 BF16 tiles with values decoded in registers.
 *
 * Weight traffic is therefore 0.5 byte/element (6.8 GB for a 384-expert,
 * H=5120/I=2304 layer) instead of 2 bytes/element for a materialised BF16 copy
 * (27.2 GB).  No FP4 -> BF16 pass and no int4 conversion exists anywhere.
 *
 * ---------------------------------------------------------------------------
 * BufferB layout (the key to a one-store-per-64-bytes decode)
 * ---------------------------------------------------------------------------
 * AMX's tdpbf16ps consumes B as a "VNNI" tile: 16 rows (k pairs) x 16 output
 * rows n, each row holding n*2 bf16 => row kp = [n0 k=2kp, n0 k=2kp+1,
 * n1 k=2kp, n1 k=2kp+1, ...].  A single output row n's 32 values are therefore
 * *not* contiguous in the tile.
 *
 * We store the packed nibbles pre-transposed into that exact shape, per
 * 16-row block of n and per 32-wide k group (== one UE8M0 scale group):
 *
 *   b[((nb * (k/32) + g) * 16 + kp) * 16 + j] = packed[nb*16 + j][g*16 + kp]
 *
 * i.e. a 16x16 byte transpose of each (16 n) x (32 k) block, done once at
 * weight-load time.  Decoding 16 bytes of one chunk yields the 32 bf16 values
 * of one complete VNNI tile row (64 bytes) -> one contiguous 64 B store, no
 * per-value scatter.
 *
 * Scales are repacked the same way: s[(nb*(k/32) + g)*16 + j] = e8m0 code of
 * row nb*16+j for group g (`load_scale_e8`).
 *
 * ---------------------------------------------------------------------------
 * Decode math
 * ---------------------------------------------------------------------------
 * E2M1 values {0,+-0.5,+-1,+-1.5,+-2,+-3,+-4,+-6} are exact in BF16 (<= 2
 * mantissa bits) and an E8M0 code c is the power of two 2^(c-127).  Scaling is
 * therefore an exact signed exponent add of (c-127) << 7 on the BF16 bit
 * pattern, masked so that +0.0 / -0.0 stay zero.  This is bit-identical to the
 * reference dequant (fp32 multiply by the power of two, then round to bf16).
 *
 * Note: E8M0 code 0 (2^-127) is a BF16 *subnormal* and cannot be produced by an
 * exponent add; `load_scale_e8` rejects it (see kRejectZeroScaleCode).  The
 * V4.1-Flash checkpoint uses codes 119..124 only.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include "amx_config.hpp"
#include "amx_raw_buffers.hpp"
#include "amx_utils.hpp"

namespace amx {

// E2M1 nibble (bit3 = sign) -> BF16 bit pattern, indexed by the raw nibble.
// 0x0000(+0) 0x3F00(0.5) 0x3F80(1) 0x3FC0(1.5) 0x4000(2) 0x4040(3)
// 0x4080(4) 0x40C0(6), then the same magnitudes with the sign bit set.
// Entries 16..31 are zero padding so the whole 64-byte register is a LUT.
alignas(64) static constexpr uint16_t kFp4E2M1Bf16[32] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0, 0x8000, 0xBF00, 0xBF80, 0xBFC0,
    0xC000, 0xC040, 0xC080, 0xC0C0, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000};

// [0,0,1,1,...,15,15] - duplicates one E8M0 code per VNNI tile row (2 k values).
alignas(64) static constexpr uint16_t kFp4DupWordIdx[32] = {0, 0, 1,  1,  2,  2,  3,  3,  4,  4,  5,  5,  6,  6,  7,  7,
                                                        8, 8, 9,  9,  10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15};

// 0x7FFF per 16-bit lane: strips the sign so -0.0 is recognised as zero.
alignas(64) static constexpr uint16_t kFp4AbsMask[32] = {
    0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF,
    0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF,
    0x7FFF, 0x7FFF, 0x7FFF, 0x7FFF};

// ---------------------------------------------------------------------------
// AVX512-VBMI decode tables (see decode_group_vbmi).
// ---------------------------------------------------------------------------
// vpermb index: 4 copies of each of the 16 packed bytes of one chunk.
alignas(64) static const uint8_t kFp4Dup4Idx[64] = {
    0,  0,  0,  0,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  4,  5,  5,  5,  5,  6,
    6,  6,  6,  7,  7,  7,  7,  8,  8,  8,  8,  9,  9,  9,  9,  10, 10, 10, 10, 11, 11, 11, 11, 12, 12,
    12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15};
// byte mask: even 16-bit lane (low nibble) keeps 0x0F, odd lane (high nibble) 0xF0
alignas(64) static const uint8_t kFp4NibMask4[64] = {
    0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0,
    0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0,
    0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0,
    0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0, 0x0F, 0x0F, 0xF0, 0xF0};
// per-16-bit-lane shift: low-nibble lane unshifted, high-nibble lane >> 4
alignas(64) static const uint16_t kFp4NibShift4[32] = {0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4,
                                                       0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4};
// 128-byte vpermi2b table: [0,16) = low byte of the E2M1 bf16, [16,32) = high byte.
struct Fp4ByteTable {
  uint8_t b[128];
  constexpr Fp4ByteTable() : b{} {
    for (int i = 0; i < 16; ++i) {
      b[i] = static_cast<uint8_t>(kFp4E2M1Bf16[i] & 0xFF);
      b[16 + i] = static_cast<uint8_t>(kFp4E2M1Bf16[i] >> 8);
    }
  }
};
alignas(64) static constexpr Fp4ByteTable kFp4ByteTbl{};

// ---------------------------------------------------------------------------
// Runtime switches, read once per process, so a single build can A/B the
// decode and the loop shape (AMXFP4_DECODE=0|1, AMXFP4_PIPE=0|1|2).
// Defaults are the fast paths; both are bit-identical to the baseline.
// ---------------------------------------------------------------------------
inline int fp4_amx_decode_variant() {
  static const int v = []() {
    const char* s = std::getenv("AMXFP4_DECODE");
    return (s != nullptr && s[0] == '0') ? 0 : 1;
  }();
  return v;
}
inline int fp4_amx_pipe_mode() {
  static const int v = []() {
    const char* s = std::getenv("AMXFP4_PIPE");
    return (s != nullptr) ? std::atoi(s) : 1;
  }();
  return v;
}

// ---------------------------------------------------------------------------
// Deeper B-stream pipeline ("opt A", round 4).  `depth` staging buffers are
// kept in a ring, so the decode of k group g+depth-1 is issued while the AMX
// unit still has depth-1 groups of tdpbf16ps queued; `pfd` additionally
// prefetches the 4 cache lines (one full group) of group g+pfd; `dec_first`
// issues the far decode before the current dp's instead of after them.
// depth <= 1 selects the round-3 two-buffer loop above.
//
// The setting is thread-local and is assigned only by the prefill driver tasks;
// the decode driver resets it (see fp4_amx_mat_mul), so qlen == 1 keeps the
// round-3 two-buffer path byte-for-byte.  Output is bit-identical in every
// case: each group is decoded exactly once from the same bytes, and the k order
// and every tdpbf16ps are unchanged -- only the staging address rotates and the
// decode is issued earlier.
// ---------------------------------------------------------------------------
struct Fp4AmxRingCfg {
  int depth = 0;
  int pfd = 0;
  bool dec_first = false;
};

inline Fp4AmxRingCfg& fp4_amx_ring_cfg() {
  static thread_local Fp4AmxRingCfg cfg;
  return cfg;
}

inline Fp4AmxRingCfg fp4_amx_ring_cfg_from_env(const char* depth_env, const char* pfd_env, const char* order_env,
                                               int default_depth, int default_pfd, int default_order) {
  auto read_int = [](const char* name, int fallback) {
    const char* s = (name != nullptr) ? std::getenv(name) : nullptr;
    return (s != nullptr) ? std::atoi(s) : fallback;
  };
  Fp4AmxRingCfg cfg;
  cfg.depth = read_int(depth_env, default_depth);
  cfg.pfd = read_int(pfd_env, default_pfd);
  cfg.dec_first = read_int(order_env, default_order) != 0;
  if (cfg.depth < 0) cfg.depth = 0;
  if (cfg.depth > 5) cfg.depth = 5;  // ring capacity
  if (cfg.pfd < 0) cfg.pfd = 0;
  return cfg;
}

// ===========================================================================
// BufferB: packed FP4 nibbles in VNNI-chunk-transposed order + UE8M0 codes.
// ===========================================================================
template <typename K>
struct BufferBMXFP4AMXImpl {
  using dt = uint8_t;
  uint8_t* b;  // [n/16][k/32][16 chunks][16 bytes]  (packed E2M1 nibbles)
  uint8_t* s;  // [n/16][k/32][16]                  (UE8M0 codes)
  int n, k, k_group_size, k_group_count;

  static constexpr bool SCALE = true;
  static constexpr int N_STEP = K::N_STEP;
  static constexpr int K_STEP = K::K_STEP;

  /// E8M0 code 0 (2^-127) decodes to a BF16 subnormal, which an exponent add
  /// cannot produce.  No real MXFP4 checkpoint we know of uses it; reject it
  /// loudly instead of silently returning a wrong (2^-126) value.
  static constexpr bool kRejectZeroScaleCode = true;

  static size_t required_size(int n, int k, int k_group_size) {
    size_t weights = static_cast<size_t>(n) * k / 2;
    size_t weights_aligned = (weights + 63) & ~static_cast<size_t>(63);
    size_t scales = static_cast<size_t>(n) * (k / k_group_size);
    return weights_aligned + scales + 64;
  }

  BufferBMXFP4AMXImpl(int n_, int k_, int k_group_size_, void* ptr) : n(n_), k(k_), k_group_size(k_group_size_) {
    if (n % N_STEP || k % k_group_size || k_group_size % K_STEP) {
      printf("BufferBMXFP4AMXImpl: n=%d k=%d N_STEP=%d k_group_size=%d K_STEP=%d\n", n, k, N_STEP, k_group_size,
             K_STEP);
      throw std::runtime_error("MXFP4-AMX requires n % 16 == 0, k % 32 == 0 and group_size == 32");
    }
    k_group_count = k / k_group_size;
    set_data(ptr);
  }

  void set_data(void* ptr) {
    if (ptr == nullptr) {
      b = nullptr;
      s = nullptr;
      return;
    }
    if (reinterpret_cast<intptr_t>(ptr) % 64) throw std::runtime_error("MXFP4-AMX BufferB needs 64-byte alignment");
    b = reinterpret_cast<uint8_t*>(ptr);
    s = b + ((((static_cast<size_t>(n) * k / 2) + 63) & ~static_cast<size_t>(63)));
  }

  /// Repack one expert's row-major packed nibbles ([n][k/2], low nibble = even k)
  /// into the VNNI-chunk-transposed layout.  `src_row_bytes` is the source row
  /// pitch and `src_k_byte_off` the byte offset of this buffer's first k group
  /// (non-zero only for a K-split, i.e. the down projection under TP).  The
  /// caller is responsible for any *row* offset (gate/up TP split) by advancing
  /// `proj`.  Parallelised over 16-row blocks via K::split_range_n.
  void from_raw_mat_strided(const uint8_t* proj, size_t src_row_bytes, size_t src_k_byte_off, int ith, int nth) {
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    if (n_start >= n_end) return;
    alignas(64) uint8_t tmp[16][16];
    for (int nb = n_start; nb < n_end; nb += 16) {
      uint8_t* dst_nb = b + static_cast<size_t>(nb / 16) * k_group_count * 256;
      for (int g = 0; g < k_group_count; ++g) {
        for (int j = 0; j < 16; ++j) {
          const uint8_t* src = proj + static_cast<size_t>(nb + j) * src_row_bytes + src_k_byte_off +
                               static_cast<size_t>(g) * 16;
          _mm_store_si128(reinterpret_cast<__m128i*>(tmp[j]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
        }
        uint8_t* dst = dst_nb + static_cast<size_t>(g) * 256;
        for (int kp = 0; kp < 16; ++kp) {
          uint8_t* out = dst + kp * 16;
          for (int j = 0; j < 16; ++j) out[j] = tmp[j][kp];
        }
      }
    }
  }

  void from_raw_mat(uint8_t* proj, int ith, int nth) {
    from_raw_mat_strided(proj, static_cast<size_t>(k) / 2, 0, ith, nth);
  }

  /// bf16 scales [n][k/32] (the layout MXFP4SafeTensorLoader hands over: UE8M0
  /// is exactly representable in bf16, so only the exponent byte is kept).
  /// `src_group_stride` is the source's k-group pitch (full k/32, i.e. not the
  /// TP-sliced one), `src_group_off` the first k group and `src_row_off` the
  /// first row of this TP part (gate/up split n, down splits k).
  void load_scale_e8_strided(const ggml_bf16_t* source, size_t src_group_stride, size_t src_group_off,
                             size_t src_row_off = 0) {
    for (int nb = 0; nb + 16 <= n; nb += 16) {
      uint8_t* dst_nb = s + static_cast<size_t>(nb / 16) * k_group_count * 16;
      for (int j = 0; j < 16; ++j) {
        const ggml_bf16_t* row =
            source + (src_row_off + static_cast<size_t>(nb + j)) * src_group_stride + src_group_off;
        for (int g = 0; g < k_group_count; ++g) {
          uint16_t b16;
          std::memcpy(&b16, row + g, sizeof(b16));
          const uint8_t exponent = static_cast<uint8_t>((b16 >> 7) & 0xFF);
          if (kRejectZeroScaleCode && exponent == 0) {
            throw std::runtime_error(
                "MXFP4-AMX: E8M0 scale code 0 (2^-127) is a bf16 subnormal and cannot be applied by the "
                "kernel's exact exponent add");
          }
          dst_nb[static_cast<size_t>(g) * 16 + j] = exponent;
        }
      }
    }
  }

  void load_scale_e8(const ggml_bf16_t* source) { load_scale_e8_strided(source, k_group_count, 0, 0); }

  /// First byte of the (nb, g) chunk block: 16 chunks * 16 rows * 1 k pair.
  const uint8_t* get_group_chunks(int n_begin, int k_group) const {
    return b + (static_cast<size_t>(n_begin / 16) * k_group_count + k_group) * 256;
  }

  /// First byte of the (nb, g) scale block: 16 row codes.
  const uint8_t* get_group_codes(int n_begin, int k_group) const {
    return s + (static_cast<size_t>(n_begin / 16) * k_group_count + k_group) * 16;
  }

  // ---- interface parity with BufferBInt4KGroupImpl (float scales) ----------
  float* d = nullptr;  // unused: MXFP4-AMX keeps one-byte E8M0 codes only

  float scale_at(int row, int group) const {
    const uint32_t bits = static_cast<uint32_t>(s[static_cast<size_t>(row / 16) * k_group_count * 16 + group * 16 +
                                                  (row % 16)])
                          << 23;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  void copy_scale_to_bf16(ggml_bf16_t* destination, size_t offset, size_t count) const {
    // offset is a row-major [n][k_group_count] element index; only used by the
    // GPU-TP staging path, which this kernel does not support.
    for (size_t i = 0; i < count; ++i) {
      const size_t idx = offset + i;
      const int row = static_cast<int>(idx / k_group_count);
      const int group = static_cast<int>(idx % k_group_count);
      const uint8_t code = s[static_cast<size_t>(row / 16) * k_group_count * 16 + group * 16 + (row % 16)];
      const uint16_t bits = code == 0 ? 0x0040 : static_cast<uint16_t>(code) << 7;
      std::memcpy(destination + i, &bits, sizeof(bits));
    }
  }
};

// ===========================================================================
// BufferC: fp32 accumulator with N_STEP == 16 tiles (BufferCFP32Impl::to_mat
// hard-codes a 32-wide conversion, so a 16-wide variant is needed).
// ===========================================================================
template <typename K>
struct BufferCFP32NStep16Impl {
  float* c;
  int max_m, n;
  /// When non-null the kernel writes the epilogue straight to this BF16 matrix
  /// (row pitch `n`) and `to_mat` becomes a no-op: the fp32 C buffer is then
  /// only a per-call scratch inside fp4_amx_mat_mul, which removes a full
  /// fp32 C write + fp32 C read pass per projection.
  ggml_bf16_t* dst_bf16 = nullptr;
  static constexpr int M_STEP = K::M_STEP;
  static constexpr int N_STEP = K::N_STEP;
  static constexpr int N_BLOCK = K::N_BLOCK;

  static size_t required_size(int max_m, int n) { return sizeof(float) * static_cast<size_t>(max_m) * n; }

  BufferCFP32NStep16Impl(int max_m_, int n_, void* ptr) : max_m(max_m_), n(n_) {
    // max_m is only a capacity hint (AMX_MOE_BASE re-points it per expert with
    // round-up(m, M_STEP)), so only n has to be tile aligned.
    if (n % N_STEP) throw std::runtime_error("BufferCFP32NStep16Impl: n must be a multiple of N_STEP");
    set_data(ptr);
  }

  void set_data(void* ptr) {
    if (ptr != nullptr && reinterpret_cast<intptr_t>(ptr) % 64) throw std::runtime_error("BufferC needs 64B alignment");
    c = reinterpret_cast<float*>(ptr);
  }

  float* get_submat(int m, int n, int m_begin, int n_begin) {
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    n_begin -= n_block_begin;
    return c + static_cast<size_t>(m_block_size) * n_block_begin + static_cast<size_t>(m_begin) * n_block_size +
           static_cast<size_t>(n_begin) * M_STEP;
  }

  void to_mat(int m, ggml_bf16_t* dst, int ith, int nth) {
    if (dst_bf16 != nullptr) return;  // already converted inside the kernel
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    for (int m_begin = 0; m_begin < m; m_begin += M_STEP) {
      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int i = 0; i < M_STEP && m_begin + i < m; i++) {
          const float* x = c + static_cast<size_t>(m_block_size) * n_block_begin +
                           static_cast<size_t>(m_begin) * n_block_size + static_cast<size_t>(n_begin) * M_STEP +
                           static_cast<size_t>(i) * N_STEP;
          ggml_bf16_t* out = dst + static_cast<size_t>(m_begin + i) * n + n_block_begin + n_begin;
#if defined(__AVX512BF16__)
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(x))));
#else
          for (int j = 0; j < N_STEP; ++j) out[j] = GGML_FP32_TO_BF16(x[j]);
#endif
        }
      }
    }
  }
};

// ===========================================================================
// The kernel
// ===========================================================================
/// Defined after the kernel struct; declared here because the low-M decode
/// variant selection is a non-dependent name used inside the class template.
inline int fp4_amx_lowm_dec_mode();

template <int N_MT_>
struct GemmKernel224MXFP4AMXImpl {
  using dt = uint8_t;
  using output_t = float;
  static constexpr double ELEMENT_SIZE = 0.5;
  static constexpr int TILE_M = 16;
  static constexpr int TILE_K = 32;
  static constexpr int TILE_N = 16;
  static constexpr int VNNI_BLK = 2;

  /// m tiles resident in C: M_STEP = N_MT * 16 rows.  Larger M_STEP amortises
  /// both the weight read and the decode over more tokens.
  static constexpr int N_MT = N_MT_;
  static constexpr int M_STEP = TILE_M * N_MT_;
  static constexpr int N_STEP = TILE_N;  // 16: 6 m tiles + A + B fit in 8 AMX tiles
  static constexpr int K_STEP = TILE_K;  // == the MXFP4 group size

  static inline const int N_BLOCK = 256;
  static inline const int K_BLOCK = 7168;  // >= max(hidden, intermediate): one k block

  static std::string name() { return "MXFP4_AMX"; }
  static int recommended_nth(int n) { return (n + N_BLOCK - 1) / N_BLOCK; }
  static std::pair<int, int> split_range_n(int n, int ith, int nth) {
    int n_start = N_BLOCK * ith;
    int n_end = std::min(n, N_BLOCK * (ith + 1));
    return {n_start, n_end};
  }
  static void config() {
#ifdef HAVE_AMX
    enable_amx();
    TileConfig tile_config;
    tile_config.set_row_col(0, TILE_M, TILE_K * sizeof(ggml_bf16_t));                 // A: 16 x 32 bf16
    tile_config.set_row_col(1, TILE_K / VNNI_BLK, TILE_N * VNNI_BLK * sizeof(ggml_bf16_t));  // B: 16 x 32 bf16
    for (int i = 2; i < 8; i++) tile_config.set_row_col(i, TILE_M, TILE_N * sizeof(output_t));  // C: 16 x 16 fp32
    tile_config.set_config();
#endif
  }

  using BufferA = BufferABF16Impl<GemmKernel224MXFP4AMXImpl>;
  using BufferB = BufferBMXFP4AMXImpl<GemmKernel224MXFP4AMXImpl>;
  using BufferC = BufferCFP32NStep16Impl<GemmKernel224MXFP4AMXImpl>;

  /**
   * Decode one 32-wide k group (16 chunks) of one 16-row block of n into the
   * 16x32 BF16 AMX tile `out` (VNNI order: row kp = [n0 k2kp, n0 k2kp+1, ...]).
   *
   * Baseline variant: nibble split with 256-bit unpack/permute2x128, then one
   * vpermw per 32 values into the E2M1 bf16 LUT.  ~11 shuffle uops per 64
   * decoded values.  Kept as the A/B reference; bit-identical to _vbmi.
   */
  __attribute__((always_inline)) static inline void decode_group(const uint8_t* chunks, const uint8_t* codes,
                                                                 ggml_bf16_t* out) {
#if defined(__AVX512BW__)
    const __m512i lut = _mm512_load_si512(reinterpret_cast<const void*>(kFp4E2M1Bf16));
    const __m512i abs_mask = _mm512_load_si512(reinterpret_cast<const void*>(kFp4AbsMask));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i bias = _mm512_set1_epi16(127 << 7);
    // E8M0 code -> bf16 exponent delta, duplicated once per VNNI tile row.
    const __m512i codes_w =
        _mm512_cvtepu8_epi16(_mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
    const __m512i delta = _mm512_sub_epi16(
        _mm512_slli_epi16(_mm512_permutexvar_epi16(_mm512_load_si512(reinterpret_cast<const void*>(kFp4DupWordIdx)),
                                                   codes_w),
                          7),
        bias);
    for (int kp = 0; kp < 16; kp += 2) {
      // Two chunks = two VNNI tile rows = 32 packed bytes (32 rows x 1 k pair).
      const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(chunks + kp * 16));
      const __m128i x0 = _mm256_castsi256_si128(x);
      const __m128i x1 = _mm256_extracti128_si256(x, 1);
      const __m256i lo = _mm256_set_m128i(_mm_and_si128(_mm_set1_epi8(0x0F), x1),
                                          _mm_and_si128(_mm_set1_epi8(0x0F), x0));
      const __m256i hi = _mm256_set_m128i(_mm_and_si128(_mm_set1_epi8(0x0F), _mm_srli_epi16(x1, 4)),
                                          _mm_and_si128(_mm_set1_epi8(0x0F), _mm_srli_epi16(x0, 4)));
      const __m256i u0 = _mm256_unpacklo_epi8(lo, hi);  // lane = [lo0,hi0,...,lo7,hi7]
      const __m256i u1 = _mm256_unpackhi_epi8(lo, hi);  // lane = [lo8,hi8,...,lo15,hi15]
      for (int t = 0; t < 2; t++) {
        const __m256i nib = _mm256_permute2x128_si256(u0, u1, t ? 0x31 : 0x20);  // 32 nibbles, k order
        const __m512i idx = _mm512_cvtepu8_epi16(nib);
        const __m512i v = _mm512_permutexvar_epi16(idx, lut);
        const __mmask32 nonzero = _mm512_cmpneq_epi16_mask(_mm512_and_si512(v, abs_mask), zero);
        const __m512i scaled = _mm512_mask_add_epi16(v, nonzero, v, delta);
        _mm512_storeu_si512(reinterpret_cast<void*>(out + (kp + t) * 32), scaled);
      }
    }
    (void)mask0f;
#else
    throw std::runtime_error("MXFP4-AMX decode requires AVX512BW");
#endif
  }

  /**
   * Same, AVX512-VBMI variant: 2 shuffle uops per 32 decoded values instead of
   * ~5.5, i.e. 4 per 64 instead of 11.
   *
   * One chunk is 16 packed bytes = 32 nibbles = 32 bf16 = one VNNI tile row:
   *   dup = vpermb(dup4, chunk)    each source byte 4x -> [b,b,b,b]
   *   m   = dup & nibmask4         lane0 = lo|lo<<8, lane1 = 16hi|16hi<<8
   *   t   = srlv(m, {0,4})         lane0 = lo|lo<<8, lane1 = hi|hi<<8
   *   idx = t | 0x1000             byte pair = [lo, lo+16] / [hi, hi+16]
   *   out = vpermi2b(tbl, idx)     2 bytes per value straight out of the LUT
   * then the same exact E8M0 exponent add as decode_group.  Bit-identical: the
   * table is the same E2M1 map and the scale is the same exponent add.
   */
  __attribute__((always_inline)) static inline void decode_group_vbmi(const uint8_t* chunks, const uint8_t* codes,
                                                                      ggml_bf16_t* out) {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    const __m512i tbl_lo = _mm512_load_si512(reinterpret_cast<const void*>(kFp4ByteTbl.b));
    const __m512i tbl_hi = _mm512_load_si512(reinterpret_cast<const void*>(kFp4ByteTbl.b + 64));
    const __m512i dup_idx = _mm512_load_si512(reinterpret_cast<const void*>(kFp4Dup4Idx));
    const __m512i nib_mask = _mm512_load_si512(reinterpret_cast<const void*>(kFp4NibMask4));
    const __m512i nib_shift = _mm512_load_si512(reinterpret_cast<const void*>(kFp4NibShift4));
    const __m512i add16 = _mm512_set1_epi16(0x1000);
    const __m512i abs_mask = _mm512_load_si512(reinterpret_cast<const void*>(kFp4AbsMask));
    const __m512i bias = _mm512_set1_epi16(127 << 7);
    const __m512i codes_w =
        _mm512_cvtepu8_epi16(_mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
    const __m512i delta = _mm512_sub_epi16(
        _mm512_slli_epi16(_mm512_permutexvar_epi16(_mm512_load_si512(reinterpret_cast<const void*>(kFp4DupWordIdx)),
                                                   codes_w),
                          7),
        bias);
    for (int kp = 0; kp < 16; ++kp) {
      const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(chunks + kp * 16));
      const __m512i dup = _mm512_permutexvar_epi8(dup_idx, _mm512_zextsi128_si512(x));
      const __m512i nib = _mm512_srlv_epi16(_mm512_and_si512(dup, nib_mask), nib_shift);
      const __m512i idx = _mm512_or_si512(nib, add16);
      const __m512i v = _mm512_permutex2var_epi8(tbl_lo, idx, tbl_hi);
      const __mmask32 nonzero = _mm512_test_epi16_mask(v, abs_mask);
      _mm512_storeu_si512(reinterpret_cast<void*>(out + kp * 32),
                          _mm512_mask_add_epi16(v, nonzero, v, delta));
    }
#else
    decode_group(chunks, codes, out);
#endif
  }

  /// DEC selects the decode variant (0 = baseline unpack+LUT, 1 = VBMI).
  template <int DEC>
  __attribute__((always_inline)) static inline void decode_group_sel(const uint8_t* chunks, const uint8_t* codes,
                                                                     ggml_bf16_t* out) {
    if constexpr (DEC == 1) {
      decode_group_vbmi(chunks, codes, out);
    } else {
      decode_group(chunks, codes, out);
    }
  }

  /// Two-chunk interleaved VBMI decode: decodes k pairs (kp, kp+1) with two
  /// independent instruction chains.  Byte-for-byte identical output to two
  /// calls of decode_group_sel<1> (same LUT, same E8M0 exponent add); it only
  /// exposes more ILP to the scheduler.
  __attribute__((always_inline)) static inline void decode_group_sel2(const uint8_t* chunks, const uint8_t* codes,
                                                                     ggml_bf16_t* out) {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    const __m512i tbl_lo = _mm512_load_si512(reinterpret_cast<const void*>(kFp4ByteTbl.b));
    const __m512i tbl_hi = _mm512_load_si512(reinterpret_cast<const void*>(kFp4ByteTbl.b + 64));
    const __m512i dup_idx = _mm512_load_si512(reinterpret_cast<const void*>(kFp4Dup4Idx));
    const __m512i nib_mask = _mm512_load_si512(reinterpret_cast<const void*>(kFp4NibMask4));
    const __m512i nib_shift = _mm512_load_si512(reinterpret_cast<const void*>(kFp4NibShift4));
    const __m512i add16 = _mm512_set1_epi16(0x1000);
    const __m512i abs_mask = _mm512_load_si512(reinterpret_cast<const void*>(kFp4AbsMask));
    const __m512i dup_word = _mm512_load_si512(reinterpret_cast<const void*>(kFp4DupWordIdx));
    const __m512i c127 = _mm512_set1_epi16(127);
    // One E8M0 code per n row for the whole 32-k group: the same delta scales
    // every k pair of both chunks.
    const __m512i codes_w =
        _mm512_cvtepu8_epi16(_mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
    const __m512i delta =
        _mm512_slli_epi16(_mm512_permutexvar_epi16(dup_word, _mm512_sub_epi16(codes_w, c127)), 7);
#pragma GCC unroll 8
    for (int kp = 0; kp < 16; kp += 2) {
      const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(chunks + kp * 16));
      const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(chunks + (kp + 1) * 16));
      const __m512i dup0 = _mm512_permutexvar_epi8(dup_idx, _mm512_zextsi128_si512(x0));
      const __m512i dup1 = _mm512_permutexvar_epi8(dup_idx, _mm512_zextsi128_si512(x1));
      const __m512i nib0 = _mm512_srlv_epi16(_mm512_and_si512(dup0, nib_mask), nib_shift);
      const __m512i nib1 = _mm512_srlv_epi16(_mm512_and_si512(dup1, nib_mask), nib_shift);
      const __m512i v0 = _mm512_permutex2var_epi8(tbl_lo, _mm512_or_si512(nib0, add16), tbl_hi);
      const __m512i v1 = _mm512_permutex2var_epi8(tbl_lo, _mm512_or_si512(nib1, add16), tbl_hi);
      const __mmask32 nz0 = _mm512_test_epi16_mask(v0, abs_mask);
      const __mmask32 nz1 = _mm512_test_epi16_mask(v1, abs_mask);
      _mm512_storeu_si512(reinterpret_cast<void*>(out + kp * 32),
                          _mm512_mask_add_epi16(v0, nz0, v0, delta));
      _mm512_storeu_si512(reinterpret_cast<void*>(out + (kp + 1) * 32),
                          _mm512_mask_add_epi16(v1, nz1, v1, delta));
    }
#else
    decode_group_sel<1>(chunks, codes, out);
#endif
  }

  /// A tile addressing.  The kernel reads A through this descriptor so the same
  /// tile code serves both
  ///   * the k-tiled BufferABF16Impl layout (row_stride = K_STEP,
  ///     mt_stride = TILE_M*K_STEP, kstep_stride = M_STEP), and
  ///   * a plain row-major m x k block read *directly* out of the gathered
  ///     activations (row_stride = k, mt_stride = TILE_M*k, kstep_stride = 1),
  ///     which removes the `from_mat` repack of the activations entirely.
  struct AView {
    const ggml_bf16_t* base = nullptr;  ///< element (m_begin, k = 0)
    size_t row_stride = TILE_K;         ///< elements between adjacent m rows
    size_t mt_stride = TILE_M * TILE_K; ///< elements between adjacent 16-row tiles
    size_t kstep_stride = M_STEP;       ///< elements advanced per k element
  };

  // AMX tile indices are encoded as instruction immediates and GCC only accepts
  // a literal token there (a folded template constant is rejected by the
  // assembler), so each C tile is written out explicitly.  NM <= 6 by
  // construction: 6 C tiles + A + B = the 8 architectural tiles.

  template <int NM>
  __attribute__((always_inline)) static inline void zero_c_tiles() {
    if constexpr (NM >= 1) _tile_zero(2);
    if constexpr (NM >= 2) _tile_zero(3);
    if constexpr (NM >= 3) _tile_zero(4);
    if constexpr (NM >= 4) _tile_zero(5);
    if constexpr (NM >= 5) _tile_zero(6);
    if constexpr (NM >= 6) _tile_zero(7);
  }

  /// Load the NM A tiles of one k step and accumulate them into the C tiles.
  template <int NM>
  __attribute__((always_inline)) static inline void dp_c_tiles(const AView& a) {
    const size_t lda = a.row_stride * sizeof(ggml_bf16_t);
    const ggml_bf16_t* p = a.base;
    if constexpr (NM >= 1) {
      _tile_loadd(0, p, lda);
      _tile_dpbf16ps(2, 0, 1);
    }
    if constexpr (NM >= 2) {
      p += a.mt_stride;
      _tile_loadd(0, p, lda);
      _tile_dpbf16ps(3, 0, 1);
    }
    if constexpr (NM >= 3) {
      p += a.mt_stride;
      _tile_loadd(0, p, lda);
      _tile_dpbf16ps(4, 0, 1);
    }
    if constexpr (NM >= 4) {
      p += a.mt_stride;
      _tile_loadd(0, p, lda);
      _tile_dpbf16ps(5, 0, 1);
    }
    if constexpr (NM >= 5) {
      p += a.mt_stride;
      _tile_loadd(0, p, lda);
      _tile_dpbf16ps(6, 0, 1);
    }
    if constexpr (NM >= 6) {
      p += a.mt_stride;
      _tile_loadd(0, p, lda);
      _tile_dpbf16ps(7, 0, 1);
    }
  }

  template <int NM>
  __attribute__((always_inline)) static inline void store_c_tiles(float* c) {
    constexpr size_t kCStride = static_cast<size_t>(TILE_M) * N_STEP;  // floats per C tile
    if constexpr (NM >= 1) _tile_stored(2, c + 0 * kCStride, N_STEP * sizeof(float));
    if constexpr (NM >= 2) _tile_stored(3, c + 1 * kCStride, N_STEP * sizeof(float));
    if constexpr (NM >= 3) _tile_stored(4, c + 2 * kCStride, N_STEP * sizeof(float));
    if constexpr (NM >= 4) _tile_stored(5, c + 3 * kCStride, N_STEP * sizeof(float));
    if constexpr (NM >= 5) _tile_stored(6, c + 4 * kCStride, N_STEP * sizeof(float));
    if constexpr (NM >= 6) _tile_stored(7, c + 5 * kCStride, N_STEP * sizeof(float));
  }

  /// Epilogue: convert the fp32 C tiles straight into rows of a BF16 matrix
  /// with pitch `dst_ld` (the projection's output, i.e. m_local_*_output_).
  /// Identical rounding to BufferCFP32NStep16Impl::to_mat (RNE).
  template <int NM>
  __attribute__((always_inline)) static inline void store_bf16_tiles(const float* c, ggml_bf16_t* dst, int dst_ld,
                                                                    int m_valid) {
    constexpr size_t kCStride = static_cast<size_t>(TILE_M) * N_STEP;
    for (int t = 0; t < NM; ++t) {
      const int rows = std::min(TILE_M, m_valid - t * TILE_M);
      const float* ct = c + static_cast<size_t>(t) * kCStride;
      ggml_bf16_t* out = dst + static_cast<size_t>(t) * TILE_M * dst_ld;
      for (int i = 0; i < rows; ++i) {
        const float* x = ct + static_cast<size_t>(i) * N_STEP;
        ggml_bf16_t* y = out + static_cast<size_t>(i) * dst_ld;
#if defined(__AVX512BF16__)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y),
                            reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_load_ps(x))));
#else
        for (int j = 0; j < N_STEP; ++j) y[j] = GGML_FP32_TO_BF16(x[j]);
#endif
      }
    }
  }

  /**
   * GEMM for one (m block, n block): C[M_STEP x N_STEP] += A[m][k] * W[n][k].
   * `c` is an M_STEP x N_STEP fp32 scratch owned by the caller; when
   * `dst_bf16` is non-null the result is converted to BF16 rows of it.
   *
   * Pipelined variant (variant 1/2 in fp4_amx_pipe_mode()): the B tile of k
   * step g+1 is decoded into the *other* half of a 2 KB staging buffer while
   * the four/six tdpbf16ps of step g are still in the AMX unit, so the decode
   * (~2 shuffle uops per 32 values with DEC=1) is hidden behind the AMX work
   * instead of being serialised with it.  Numerically identical: the k order
   * and every tdpbf16ps are unchanged, only the staging address alternates.
   */
  template <int NM, int DEC, bool DP_FIRST>
  __attribute__((always_inline)) static inline void gemm_tiles_pipe(int m, int k, int m_begin, int n_begin,
                                                                   const AView& av, BufferB* bb, float* c,
                                                                   ggml_bf16_t* dst_bf16, int dst_ld) {
#ifdef HAVE_AMX
    zero_c_tiles<NM>();
    alignas(64) ggml_bf16_t staging[2][TILE_K * TILE_N];
    const int n_groups = k / K_STEP;
    const uint8_t* chunks = bb->get_group_chunks(n_begin, 0);
    const uint8_t* codes = bb->get_group_codes(n_begin, 0);
    decode_group_sel<DEC>(chunks, codes, staging[0]);
    AView step = av;
    for (int g = 0; g < n_groups; ++g) {
      _tile_loadd(1, staging[g & 1], TILE_N * VNNI_BLK * sizeof(ggml_bf16_t));
      step.base = av.base + static_cast<size_t>(g * K_STEP) * av.kstep_stride;
      if constexpr (DP_FIRST) {
        dp_c_tiles<NM>(step);
        if (g + 1 < n_groups) decode_group_sel<DEC>(chunks + 256, codes + 16, staging[(g + 1) & 1]);
      } else {
        if (g + 1 < n_groups) decode_group_sel<DEC>(chunks + 256, codes + 16, staging[(g + 1) & 1]);
        dp_c_tiles<NM>(step);
      }
      chunks += 256;
      codes += 16;
    }
    store_c_tiles<NM>(c);
    if (dst_bf16 != nullptr) {
      store_bf16_tiles<NM>(c, dst_bf16 + static_cast<size_t>(m_begin) * dst_ld + n_begin, dst_ld,
                           std::min(m - m_begin, M_STEP));
    }
#else
    (void)m;
    (void)k;
    (void)m_begin;
    (void)n_begin;
    (void)av;
    (void)bb;
    (void)c;
    (void)dst_bf16;
    (void)dst_ld;
    throw std::runtime_error("MXFP4-AMX requires AMX-BF16");
#endif
  }

  /// Ring-pipelined variant (opt A): `depth` staging buffers (<= kRing), decode
  /// of group g+depth-1 issued while groups g..g+depth-2 are still in flight,
  /// plus an optional explicit prefetch of the B chunk `pfd` groups ahead.
  ///
  /// Bit-identical to gemm_tiles_pipe: every group is decoded exactly once from
  /// the same bytes, the k order and every tdpbf16ps are unchanged, only the
  /// staging address rotates and the decode is issued earlier.
  template <int NM, int DEC>
  __attribute__((always_inline)) static inline void gemm_tiles_ring(int m, int k, int m_begin, int n_begin,
                                                                   const AView& av, BufferB* bb, float* c,
                                                                   ggml_bf16_t* dst_bf16, int dst_ld, int depth,
                                                                   int pfd, bool dec_first) {
#ifdef HAVE_AMX
    constexpr int kRing = 5;
    zero_c_tiles<NM>();
    alignas(64) ggml_bf16_t staging[kRing][TILE_K * TILE_N];
    const int n_groups = k / K_STEP;
    const uint8_t* chunks = bb->get_group_chunks(n_begin, 0);
    const uint8_t* codes = bb->get_group_codes(n_begin, 0);
    const int n_pre = std::min(depth - 1, n_groups);
    for (int p = 0; p < n_pre; ++p) {
      decode_group_sel<DEC>(chunks + static_cast<size_t>(256) * p, codes + static_cast<size_t>(16) * p, staging[p]);
    }
    AView step = av;
    for (int g = 0; g < n_groups; ++g) {
      _tile_loadd(1, staging[g % kRing], TILE_N * VNNI_BLK * sizeof(ggml_bf16_t));
      if (pfd > 0 && g + pfd < n_groups) {
        const uint8_t* pf = chunks + static_cast<size_t>(256) * (g + pfd);
        _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 192), _MM_HINT_T0);
      }
      step.base = av.base + static_cast<size_t>(g * K_STEP) * av.kstep_stride;
      const int far = g + depth - 1;
      if (dec_first) {
        if (far < n_groups) {
          decode_group_sel<DEC>(chunks + static_cast<size_t>(256) * far, codes + static_cast<size_t>(16) * far,
                                staging[far % kRing]);
        }
        dp_c_tiles<NM>(step);
      } else {
        dp_c_tiles<NM>(step);
        if (far < n_groups) {
          decode_group_sel<DEC>(chunks + static_cast<size_t>(256) * far, codes + static_cast<size_t>(16) * far,
                                staging[far % kRing]);
        }
      }
    }
    store_c_tiles<NM>(c);
    if (dst_bf16 != nullptr) {
      store_bf16_tiles<NM>(c, dst_bf16 + static_cast<size_t>(m_begin) * dst_ld + n_begin, dst_ld,
                           std::min(m - m_begin, M_STEP));
    }
#else
    (void)m; (void)k; (void)m_begin; (void)n_begin; (void)av; (void)bb; (void)c; (void)dst_bf16; (void)dst_ld;
    (void)depth; (void)pfd; (void)dec_first;
    throw std::runtime_error("MXFP4-AMX requires AMX-BF16");
#endif
  }

  /// Low-M N=2 interleaved variant: two adjacent 16-column output blocks per
  /// call, sharing one A tile (one 16-row activation tile is reused for both
  /// N blocks, halving the A-tile traffic of the m=1 verify shape) and using
  /// two B streams (B tiles 1/2) and two C tile sets (3/4).  The decode of one
  /// block's k group can overlap the other block's tdpbf16ps because the two
  /// C accumulators are independent.
  ///
  /// Bit-identical to gemm_tiles_ring<1>: block b's k order is unchanged, its
  /// staged BF16 bytes are the same, and its tdpbf16ps sequence is the same
  /// (C0 += A*B0 and C1 += A*B1 are separate exact fp32 accumulations).
  template <int DEC>
  __attribute__((always_inline)) static inline void gemm_tiles_ring_n2(int m, int k, int n_begin, const AView& av,
                                                                     BufferB* bb, float* c, ggml_bf16_t* dst_bf16,
                                                                     int dst_ld, int depth, int pfd,
                                                                     bool dec_first) {
#ifdef HAVE_AMX
    constexpr int kRing = 5;
    _tile_zero(3);
    _tile_zero(4);
    alignas(64) ggml_bf16_t staging[kRing][2][TILE_K * TILE_N];
    const int n_groups = k / K_STEP;
    const uint8_t* chunks0 = bb->get_group_chunks(n_begin, 0);
    const uint8_t* chunks1 = bb->get_group_chunks(n_begin + TILE_N, 0);
    const uint8_t* codes0 = bb->get_group_codes(n_begin, 0);
    const uint8_t* codes1 = bb->get_group_codes(n_begin + TILE_N, 0);
    const int n_pre = std::min(depth - 1, n_groups);
    const bool dec2 = (DEC == 1) && fp4_amx_lowm_dec_mode() == 1;
    for (int p = 0; p < n_pre; ++p) {
      if (dec2) {
        decode_group_sel2(chunks0 + static_cast<size_t>(256) * p, codes0 + static_cast<size_t>(16) * p, staging[p][0]);
        decode_group_sel2(chunks1 + static_cast<size_t>(256) * p, codes1 + static_cast<size_t>(16) * p, staging[p][1]);
      } else {
        decode_group_sel<DEC>(chunks0 + static_cast<size_t>(256) * p, codes0 + static_cast<size_t>(16) * p,
                              staging[p][0]);
        decode_group_sel<DEC>(chunks1 + static_cast<size_t>(256) * p, codes1 + static_cast<size_t>(16) * p,
                              staging[p][1]);
      }
    }
    AView step = av;
    for (int g = 0; g < n_groups; ++g) {
      _tile_loadd(1, staging[g % kRing][0], TILE_N * VNNI_BLK * sizeof(ggml_bf16_t));
      _tile_loadd(2, staging[g % kRing][1], TILE_N * VNNI_BLK * sizeof(ggml_bf16_t));
      if (pfd > 0 && g + pfd < n_groups) {
        const uint8_t* pf0 = chunks0 + static_cast<size_t>(256) * (g + pfd);
        const uint8_t* pf1 = chunks1 + static_cast<size_t>(256) * (g + pfd);
        _mm_prefetch(reinterpret_cast<const char*>(pf0), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf0 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf0 + 128), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf0 + 192), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf1), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf1 + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf1 + 128), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf1 + 192), _MM_HINT_T0);
      }
      step.base = av.base + static_cast<size_t>(g * K_STEP) * av.kstep_stride;
      const int far = g + depth - 1;
      if (dec_first) {
        if (far < n_groups) {
          if (dec2) {
            decode_group_sel2(chunks0 + static_cast<size_t>(256) * far, codes0 + static_cast<size_t>(16) * far,
                              staging[far % kRing][0]);
            decode_group_sel2(chunks1 + static_cast<size_t>(256) * far, codes1 + static_cast<size_t>(16) * far,
                              staging[far % kRing][1]);
          } else {
            decode_group_sel<DEC>(chunks0 + static_cast<size_t>(256) * far, codes0 + static_cast<size_t>(16) * far,
                                  staging[far % kRing][0]);
            decode_group_sel<DEC>(chunks1 + static_cast<size_t>(256) * far, codes1 + static_cast<size_t>(16) * far,
                                  staging[far % kRing][1]);
          }
        }
        _tile_loadd(0, step.base, step.row_stride * sizeof(ggml_bf16_t));
        _tile_dpbf16ps(3, 0, 1);
        _tile_dpbf16ps(4, 0, 2);
      } else {
        _tile_loadd(0, step.base, step.row_stride * sizeof(ggml_bf16_t));
        _tile_dpbf16ps(3, 0, 1);
        _tile_dpbf16ps(4, 0, 2);
        if (far < n_groups) {
          if (dec2) {
            decode_group_sel2(chunks0 + static_cast<size_t>(256) * far, codes0 + static_cast<size_t>(16) * far,
                              staging[far % kRing][0]);
            decode_group_sel2(chunks1 + static_cast<size_t>(256) * far, codes1 + static_cast<size_t>(16) * far,
                              staging[far % kRing][1]);
          } else {
            decode_group_sel<DEC>(chunks0 + static_cast<size_t>(256) * far, codes0 + static_cast<size_t>(16) * far,
                                  staging[far % kRing][0]);
            decode_group_sel<DEC>(chunks1 + static_cast<size_t>(256) * far, codes1 + static_cast<size_t>(16) * far,
                                  staging[far % kRing][1]);
          }
        }
      }
    }
    constexpr size_t kCStride = static_cast<size_t>(TILE_M) * N_STEP;
    _tile_stored(3, c, N_STEP * sizeof(float));
    _tile_stored(4, c + kCStride, N_STEP * sizeof(float));
    if (dst_bf16 != nullptr) {
      const int rows = std::min(m, TILE_M);
      for (int i = 0; i < rows; ++i) {
        const float* x0 = c + static_cast<size_t>(i) * N_STEP;
        const float* x1 = c + kCStride + static_cast<size_t>(i) * N_STEP;
        ggml_bf16_t* y = dst_bf16 + static_cast<size_t>(i) * dst_ld;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y),
                            reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_load_ps(x0))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + TILE_N),
                            reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_load_ps(x1))));
      }
    }
#else
    (void)m; (void)k; (void)n_begin; (void)av; (void)bb; (void)c; (void)dst_bf16; (void)dst_ld;
    (void)depth; (void)pfd; (void)dec_first;
    throw std::runtime_error("MXFP4-AMX requires AMX-BF16");
#endif
  }

  /// Baseline loop shape (v2): decode the whole group into one 1 KB staging
  /// buffer, tile-load it, then run the dp's; strict store->tileload handoff.
  template <int NM, int DEC>
  __attribute__((always_inline)) static inline void gemm_tiles_serial(int m, int k, int m_begin, int n_begin,
                                                                     const AView& av, BufferB* bb, float* c,
                                                                     ggml_bf16_t* dst_bf16, int dst_ld) {
#ifdef HAVE_AMX
    zero_c_tiles<NM>();
    alignas(64) ggml_bf16_t staging[TILE_K * TILE_N];
    AView step = av;
    for (int k_begin = 0; k_begin < k; k_begin += K_STEP) {
      const int g = k_begin / K_STEP;
      decode_group_sel<DEC>(bb->get_group_chunks(n_begin, g), bb->get_group_codes(n_begin, g), staging);
      _tile_loadd(1, staging, TILE_N * VNNI_BLK * sizeof(ggml_bf16_t));
      step.base = av.base + static_cast<size_t>(k_begin) * av.kstep_stride;
      dp_c_tiles<NM>(step);
    }
    store_c_tiles<NM>(c);
    if (dst_bf16 != nullptr) {
      store_bf16_tiles<NM>(c, dst_bf16 + static_cast<size_t>(m_begin) * dst_ld + n_begin, dst_ld,
                           std::min(m - m_begin, M_STEP));
    }
#else
    (void)m; (void)k; (void)m_begin; (void)n_begin; (void)av; (void)bb; (void)c; (void)dst_bf16; (void)dst_ld;
    throw std::runtime_error("MXFP4-AMX requires AMX-BF16");
#endif
  }

  template <int NM>
  __attribute__((always_inline)) static inline void gemm_tiles_variant(int m, int k, int m_begin, int n_begin,
                                                                      const AView& av, BufferB* bb, float* c,
                                                                      ggml_bf16_t* dst_bf16, int dst_ld) {
    const int dec = fp4_amx_decode_variant();
    const int pipe = fp4_amx_pipe_mode();
    const Fp4AmxRingCfg ring = fp4_amx_ring_cfg();
    if (ring.depth >= 2) {
      if (dec == 1) {
        gemm_tiles_ring<NM, 1>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld, ring.depth, ring.pfd,
                               ring.dec_first);
      } else {
        gemm_tiles_ring<NM, 0>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld, ring.depth, ring.pfd,
                               ring.dec_first);
      }
    } else if (pipe == 0) {
      if (dec == 1) {
        gemm_tiles_serial<NM, 1>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
      } else {
        gemm_tiles_serial<NM, 0>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
      }
    } else if (pipe == 1) {
      if (dec == 1) {
        gemm_tiles_pipe<NM, 1, false>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
      } else {
        gemm_tiles_pipe<NM, 0, false>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
      }
    } else {
      if (dec == 1) {
        gemm_tiles_pipe<NM, 1, true>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
      } else {
        gemm_tiles_pipe<NM, 0, true>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
      }
    }
  }

  static void amx_gemm(int m, int n, int k, int m_begin, int n_begin, const AView& av, BufferB* bb, float* c,
                       ggml_bf16_t* dst_bf16, int dst_ld) {
    const int n_mt = std::min((std::min(m - m_begin, M_STEP) + TILE_M - 1) / TILE_M, N_MT);
    switch (n_mt) {
      case 1:
        gemm_tiles_variant<1>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
        break;
      case 2:
        gemm_tiles_variant<2>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
        break;
      case 3:
        gemm_tiles_variant<3>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
        break;
      case 4:
        gemm_tiles_variant<4>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
        break;
      case 5:
        gemm_tiles_variant<5>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
        break;
      default:
        gemm_tiles_variant<N_MT>(m, k, m_begin, n_begin, av, bb, c, dst_bf16, dst_ld);
        break;
    }
  }
};

using GemmKernel224MXFP4AMX = GemmKernel224MXFP4AMXImpl<6>;  // M_STEP = 96
using GemmKernel224MXFP4AMX4 = GemmKernel224MXFP4AMXImpl<4>;  // M_STEP = 64 (alternate)

// ===========================================================================
// Low-M decode-specialized path: AVX512-BF16 GEMV/GEMM for per-expert m <= 8.
//
// The AMX tile engine is a 16-row machine: at the DSpark verify shapes a
// per-expert m of 1..3 still costs one full 16x16x32 tdpbf16ps per k group and
// one 1 KB staged tile load, so the expert's 1.47 MB weight shard is consumed
// at ~5.4 GB/s per thread even though 15/16 of every A tile is padding.  This
// path keeps the *same* packed FP4 VNNI-chunk weight layout (no repack, no
// extra weight bytes) but turns the k loop into a pure AVX512-BF16 datapath:
//
//   * one 16-byte chunk = 16 n rows x one k pair.  VBMI decode (vpermb +
//     vpermi2b + exact E8M0 exponent add) yields one zmm B operand whose
//     32-bit lane j holds [w(n_j,k0), w(n_j,k1)].
//   * one vpbroadcastd of the activation pair [a(k0),a(k1)] is the A operand.
//     _mm512_dpbf16_ps then produces, in lane j, the partial dot for n row j --
//     no horizontal reduction and no transposes are needed.
//   * the 16 lanes of the accumulator therefore are 16 consecutive output
//     columns, i.e. exactly the memory order of the BF16 epilogue.
//
// Numerics are the same as the AMX path (FP4 nibble LUT + exact E8M0 exponent
// add, fp32 accumulation, RNE to BF16); only the fp32 summation order differs.
//
// A is read through LowMInput so the same kernel serves
//   * the prefill/verify path (row-major gathered activations, lda = k + pad),
//   * the qlen == 1 decode path (k-tiled BufferABF16Impl, 32 bf16 per row per
//     k group at stride M_STEP).
// ===========================================================================
struct LowMInput {
  const ggml_bf16_t* base = nullptr;  ///< element (m row 0, k 0)
  size_t row_stride = 0;              ///< bf16 elements between adjacent m rows
  size_t group_stride = 0;            ///< bf16 elements between adjacent k groups
};

/// KT_AMXFP4_LOWM selects the per-expert low-M dispatch (per-expert m <= 8 and
/// qlen <= 8 only; every other shape keeps the AMX path):
///   0 (default) - current AMX path, one m-block split task per expert
///   1           - AVX512-BF16 low-M kernel, n-split tasks
///   2           - AMX kernel over n-split tasks (task-granularity A/B only)
inline int fp4_amx_lowm_mode() {
  static const int v = []() {
    const char* s = std::getenv("KT_AMXFP4_LOWM");
    int m = (s != nullptr) ? std::atoi(s) : 0;
    return (m < 0) ? 0 : (m > 2 ? 2 : m);
  }();
  return v;
}

inline bool fp4_amx_lowm_enabled() { return fp4_amx_lowm_mode() != 0; }

/// 16-column aligned, balanced [begin, end) split of `n` over `nth` tasks.
inline void fp4_amx_lowm_split_n(int n, int ith, int nth, int& begin, int& end) {
  const int blocks = n / 16;
  if (nth <= 0 || ith < 0 || ith >= nth) {
    begin = end = 0;
    return;
  }
  begin = (blocks * ith / nth) * 16;
  end = (blocks * (ith + 1) / nth) * 16;
}

/// Low-M gate/up task count override (mode 2, verify qlen 2..8 only).
/// 0 (default) keeps the kernel's stock recommended_nth(n) = ceil(n/256),
/// which is 3 for the 576-wide TP/NUMA shard of DSV4.1.
inline int fp4_amx_lowm_gu_nth() {
  static const int v = []() {
    const char* s = std::getenv("KT_AMXFP4_LOWM_GU_NTH");
    int n = (s != nullptr) ? std::atoi(s) : 0;
    return (n < 0) ? 0 : (n > 64 ? 64 : n);
  }();
  return v;
}

/// Low-M decode variant (mode 2 low-M kernels only):
///   0 (default) - current per-chunk VBMI decode
///   1           - two-chunk interleaved VBMI decode (same bytes, same result;
///                 only the instruction stream is interleaved to expose ILP)
inline int fp4_amx_lowm_dec_mode() {
  static const int v = []() {
    const char* s = std::getenv("KT_AMXFP4_LOWM_DEC");
    int n = (s != nullptr) ? std::atoi(s) : 0;
    return (n < 0) ? 0 : (n > 1 ? 1 : n);
  }();
  return v;
}

/// Low-M N=2 interleaved kernel switch (mode 2, per-expert m<=8 / qlen<=8).
/// 1 processes two adjacent 16-column N blocks per call (two B streams, two C
/// tile sets, shared A tile); the per-block k order and every tdpbf16ps are
/// unchanged, so the BF16 output is bit-identical to the single-block path.
inline bool fp4_amx_lowm_n2_enabled() {
  static const bool v = []() {
    const char* s = std::getenv("KT_AMXFP4_LOWM_N2");
    return s != nullptr && s[0] != '\0' && s[0] != '0';
  }();
  return v;
}

/// Smallest of the compile-time specialisations (1..8) that covers `m`.
inline int fp4_amx_lowm_specialization(int m) {
  static const int max_m = []() {
    const char* s = std::getenv("KT_AMXFP4_LOWM_MAXM");
    int v = (s != nullptr) ? std::atoi(s) : 8;
    if (v < 1) v = 1;
    if (v > 8) v = 8;
    return v;
  }();
  if (m < 1) return 1;
  if (m > max_m) return 0;
  return m;
}

#if defined(__AVX512BF16__) && defined(__AVX512VBMI__)
/// One 16-row n block of the low-M kernel.  `out` points at column n_block of
/// the m output rows (row pitch `out_ld`); `chunks`/`codes` at k group 0.
template <int M, int ACCS, int PF>
__attribute__((always_inline)) static inline void fp4_lowm_block(const uint8_t* chunks, const uint8_t* codes,
                                                                 const LowMInput& in, int n_groups, ggml_bf16_t* out,
                                                                 int out_ld) {
  const __m512i lut_lo = _mm512_load_si512(reinterpret_cast<const void*>(kFp4ByteTbl.b));
  const __m512i lut_hi = _mm512_load_si512(reinterpret_cast<const void*>(kFp4ByteTbl.b + 64));
  const __m512i dup_idx = _mm512_load_si512(reinterpret_cast<const void*>(kFp4Dup4Idx));
  const __m512i nib_mask = _mm512_load_si512(reinterpret_cast<const void*>(kFp4NibMask4));
  const __m512i nib_shift = _mm512_load_si512(reinterpret_cast<const void*>(kFp4NibShift4));
  const __m512i add16 = _mm512_set1_epi16(0x1000);
  const __m512i abs_mask = _mm512_load_si512(reinterpret_cast<const void*>(kFp4AbsMask));
  const __m512i dup_word = _mm512_load_si512(reinterpret_cast<const void*>(kFp4DupWordIdx));
  const __m512i c127 = _mm512_set1_epi16(127);
  const __m512 zero = _mm512_setzero_ps();

  __m512 acc[M][ACCS];
#pragma GCC unroll 8
  for (int r = 0; r < M; ++r)
#pragma GCC unroll 8
    for (int a = 0; a < ACCS; ++a) acc[r][a] = zero;

  const ggml_bf16_t* rowp[M];
#pragma GCC unroll 8
  for (int r = 0; r < M; ++r) rowp[r] = in.base + static_cast<size_t>(r) * in.row_stride;

  if constexpr (M == 1) {
    // m == 1 (the DSpark verify/draft shape): apply the E8M0 group scale to the
    // fp32 group *sum* instead of to each BF16 weight.  A power-of-two scale is
    // exact, so this is the same arithmetic (only the fp32 summation order
    // differs) and it removes the per-chunk zero test + masked exponent add
    // from the hot loop.  Four independent temp accumulators keep the dpbf16
    // dependency chain at 4 instead of 16.
    __m512 t0 = zero, t1 = zero, t2 = zero, t3 = zero;
    for (int g = 0; g < n_groups; ++g) {
      const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))), 23));
      if constexpr (PF > 0) {
        if ((g & 3) == 0 && g + PF < n_groups) {
          const char* p = reinterpret_cast<const char*>(chunks) + static_cast<size_t>(PF) * 256;
          _mm_prefetch(p, _MM_HINT_T0);
          _mm_prefetch(p + 64, _MM_HINT_T0);
          _mm_prefetch(p + 128, _MM_HINT_T0);
          _mm_prefetch(p + 192, _MM_HINT_T0);
        }
      }
#pragma GCC unroll 16
      for (int kp = 0; kp < 16; ++kp) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(chunks + kp * 16));
        const __m512i dup = _mm512_permutexvar_epi8(dup_idx, _mm512_zextsi128_si512(x));
        const __m512i nib = _mm512_srlv_epi16(_mm512_and_si512(dup, nib_mask), nib_shift);
        const __m512i idx = _mm512_or_si512(nib, add16);
        const __m512i v = _mm512_permutex2var_epi8(lut_lo, idx, lut_hi);
        const __m512bh a =
            reinterpret_cast<__m512bh>(_mm512_set1_epi32(reinterpret_cast<const int32_t*>(rowp[0])[kp]));
        if ((kp & 3) == 0) {
          t0 = _mm512_dpbf16_ps(t0, a, reinterpret_cast<__m512bh>(v));
        } else if ((kp & 3) == 1) {
          t1 = _mm512_dpbf16_ps(t1, a, reinterpret_cast<__m512bh>(v));
        } else if ((kp & 3) == 2) {
          t2 = _mm512_dpbf16_ps(t2, a, reinterpret_cast<__m512bh>(v));
        } else {
          t3 = _mm512_dpbf16_ps(t3, a, reinterpret_cast<__m512bh>(v));
        }
      }
      const __m512 s = _mm512_add_ps(_mm512_add_ps(t0, t1), _mm512_add_ps(t2, t3));
      acc[0][g & (ACCS - 1)] = _mm512_fmadd_ps(s, scale, acc[0][g & (ACCS - 1)]);
      t0 = t1 = t2 = t3 = zero;
      chunks += 256;
      codes += 16;
      rowp[0] += in.group_stride;
    }
  } else {
    for (int g = 0; g < n_groups; ++g) {
      // Per-row E8M0 exponent delta, duplicated once per 32-bit lane (2 k values).
      const __m512i codes_w =
          _mm512_cvtepu8_epi16(_mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
      const __m512i delta = _mm512_slli_epi16(
          _mm512_permutexvar_epi16(dup_word, _mm512_sub_epi16(codes_w, c127)), 7);
      if constexpr (PF > 0) {
        if ((g & 3) == 0 && g + PF < n_groups) {
          const char* p = reinterpret_cast<const char*>(chunks) + static_cast<size_t>(PF) * 256;
          _mm_prefetch(p, _MM_HINT_T0);
          _mm_prefetch(p + 64, _MM_HINT_T0);
          _mm_prefetch(p + 128, _MM_HINT_T0);
          _mm_prefetch(p + 192, _MM_HINT_T0);
        }
      }
#pragma GCC unroll 16
      for (int kp = 0; kp < 16; ++kp) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(chunks + kp * 16));
        const __m512i dup = _mm512_permutexvar_epi8(dup_idx, _mm512_zextsi128_si512(x));
        const __m512i nib = _mm512_srlv_epi16(_mm512_and_si512(dup, nib_mask), nib_shift);
        const __m512i idx = _mm512_or_si512(nib, add16);
        const __m512i v = _mm512_permutex2var_epi8(lut_lo, idx, lut_hi);
        const __mmask32 nonzero = _mm512_test_epi16_mask(v, abs_mask);
        const __m512bh w = reinterpret_cast<__m512bh>(_mm512_mask_add_epi16(v, nonzero, v, delta));
#pragma GCC unroll 8
        for (int r = 0; r < M; ++r) {
          const __m512bh a =
              reinterpret_cast<__m512bh>(_mm512_set1_epi32(reinterpret_cast<const int32_t*>(rowp[r])[kp]));
          acc[r][kp & (ACCS - 1)] = _mm512_dpbf16_ps(acc[r][kp & (ACCS - 1)], a, w);
        }
      }
      chunks += 256;
      codes += 16;
#pragma GCC unroll 8
      for (int r = 0; r < M; ++r) rowp[r] += in.group_stride;
    }
  }

#pragma GCC unroll 8
  for (int r = 0; r < M; ++r) {
    __m512 s = acc[r][0];
#pragma GCC unroll 8
    for (int a = 1; a < ACCS; ++a) s = _mm512_add_ps(s, acc[r][a]);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<size_t>(r) * out_ld),
                        reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(s)));
  }
}

template <typename K, int M>
__attribute__((always_inline)) static inline void fp4_lowm_impl(const LowMInput& in, int n, int n_start, int n_end,
                                                               int k, typename K::BufferB* bb, ggml_bf16_t* dst,
                                                               int dst_ld) {
  constexpr int ACCS = (M <= 1) ? 8 : (M <= 4 ? 4 : 2);
  constexpr int PF = 8;
  const int n_groups = k / 32;
  for (int nb = n_start; nb < n_end; nb += 16) {
    fp4_lowm_block<M, ACCS, PF>(bb->get_group_chunks(nb, 0), bb->get_group_codes(nb, 0), in, n_groups,
                                dst + static_cast<size_t>(nb), dst_ld);
  }
  (void)n;
}
#endif  // AVX512-BF16 + VBMI

/// Low-M GEMM over an explicit n range.  `dst` is the BF16 output matrix of the
/// projection (row pitch `dst_ld`); the m rows are written at columns
/// [n_start, n_end).  Returns false when the shape is not handled, in which
/// case the caller must use the AMX path.
template <typename K>
inline bool fp4_amx_lowm_mat_mul(const LowMInput& in, int m, int n, int n_start, int n_end, int k,
                                 typename K::BufferB* bb, ggml_bf16_t* dst, int dst_ld) {
#if defined(__AVX512BF16__) && defined(__AVX512VBMI__)
  if (m < 1 || m > 8 || n_start < 0 || n_end > n || n_start >= n_end) return false;
  if ((n_start & 15) != 0 || (n_end & 15) != 0) return false;
  if ((k & 31) != 0) return false;
  switch (m) {
    case 1:
      fp4_lowm_impl<K, 1>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
    case 2:
      fp4_lowm_impl<K, 2>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
    case 3:
      fp4_lowm_impl<K, 3>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
    case 4:
      fp4_lowm_impl<K, 4>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
    case 5:
      fp4_lowm_impl<K, 5>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
    case 6:
      fp4_lowm_impl<K, 6>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
    case 7:
      fp4_lowm_impl<K, 7>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
    default:
      fp4_lowm_impl<K, 8>(in, n, n_start, n_end, k, bb, dst, dst_ld);
      break;
  }
  return true;
#else
  (void)in;
  (void)m;
  (void)n;
  (void)n_start;
  (void)n_end;
  (void)k;
  (void)bb;
  (void)dst;
  (void)dst_ld;
  return false;
#endif
}

// ===========================================================================
// Drivers (mirror amx::float_mat_vec / float_mat_vec_kgroup)
// ===========================================================================
/// Core driver.  `a == nullptr` reads A from the k-tiled BufferA (decode path);
/// otherwise A is read directly from the row-major m x k block at `a` with row
/// pitch `lda` elements (prefill path, no repack).
template <typename K>
inline void fp4_amx_mat_mul_impl(int m, int n, int n_start, int n_end, int k, int k_group_size, const ggml_bf16_t* a,
                                 int lda, typename K::BufferA* ba, typename K::BufferB* bb,
                                 typename K::BufferC* bc, int m_start = 0, int m_end = -1) {
  if (n_start >= n_end) return;
  if (m_end < 0) m_end = m;
  const bool fused = bc->dst_bf16 != nullptr;
  const int dst_ld = bc->n;
  for (int m_begin = m_start; m_begin < m_end; m_begin += K::M_STEP) {
    typename K::AView av;
    if (a != nullptr) {
      av.base = a + static_cast<size_t>(m_begin) * lda;
      av.row_stride = static_cast<size_t>(lda);
      av.mt_stride = static_cast<size_t>(K::TILE_M) * lda;
      av.kstep_stride = 1;
    } else {
      av.base = ba->get_submat(m, k, m_begin, 0);
      av.row_stride = K::K_STEP;
      av.mt_stride = K::TILE_M * K::K_STEP;
      av.kstep_stride = K::M_STEP;
    }
    for (int n_begin = n_start; n_begin < n_end; n_begin += K::N_STEP) {
      alignas(64) float cbuf[K::M_STEP * K::N_STEP];
      float* c = fused ? cbuf : bc->get_submat(m, n, m_begin, n_begin);
      K::amx_gemm(m, n, k, m_begin, n_begin, av, bb, c, bc->dst_bf16, dst_ld);
    }
  }
  (void)k_group_size;
}

/// A from the k-tiled BufferA layout (used by the decode path, where the single
/// input row is padded to a full 16-row tile by BufferABF16Impl::from_mat).
template <typename K>
inline void fp4_amx_mat_mul(int m, int n, int k, int k_group_size, std::shared_ptr<typename K::BufferA> ba,
                            std::shared_ptr<typename K::BufferB> bb, std::shared_ptr<typename K::BufferC> bc,
                            int ith, int nth) {
  // Decode path (qlen == 1): keep the round-3 two-buffer loop.  A worker thread
  // may have run a prefill GEMM earlier and left a ring depth in its
  // thread-local slot, so clear it here.
  fp4_amx_ring_cfg() = Fp4AmxRingCfg{};
  auto [n_start, n_end] = K::split_range_n(n, ith, nth);
  fp4_amx_mat_mul_impl<K>(m, n, n_start, n_end, k, k_group_size, nullptr, 0, ba.get(), bb.get(), bc.get());
}

/// K-tiled BufferA with an explicit n range: the qlen == 1 decode path splits
/// n over the worker threads, and the low-M variant wants a 16-column aligned
/// balanced split plus its own ring/prefetch config (the caller sets it; this
/// entry point does not reset it, unlike fp4_amx_mat_mul).
template <typename K>
inline void fp4_amx_mat_mul_ktiled_range(int m, int n, int k, int k_group_size,
                                         std::shared_ptr<typename K::BufferA> ba, typename K::BufferB* bb,
                                         typename K::BufferC* bc, int n_start, int n_end) {
  fp4_amx_mat_mul_impl<K>(m, n, n_start, n_end, k, k_group_size, nullptr, 0, ba.get(), bb, bc);
}

/// Low-M N=2 interleaved GEMM over an explicit n range.  The range is walked in
/// adjacent 16-column pairs by gemm_tiles_ring_n2 (shared A tile, two B streams,
/// two C tile sets); an odd trailing 16-column block is finished by the
/// single-block AMX kernel, so any 16-aligned range is handled and every output
/// column is written exactly once with the same k order as before.
/// Returns false when the shape/layout does not fit, in which case the caller
/// must use the single-block path.
template <typename K>
inline bool fp4_amx_lowm_n2_range(int m, int n, int k, const typename K::AView& av, typename K::BufferB* bb,
                                  typename K::BufferC* bc, int n_start, int n_end, int depth, int pfd,
                                  bool dec_first) {
#if defined(HAVE_AMX) && defined(__AVX512BF16__)
  if (bb == nullptr || bc == nullptr || bc->dst_bf16 == nullptr) return false;
  if (m < 1 || m > K::TILE_M) return false;
  if (n_start < 0 || n_end > n || n_start >= n_end) return false;
  if (((n_start | n_end) & 15) != 0) return false;
  const int dst_ld = bc->n;
  ggml_bf16_t* dst = bc->dst_bf16;
  alignas(64) float cbuf[2 * static_cast<int>(K::TILE_M) * K::N_STEP];
  int nb = n_start;
  if (fp4_amx_decode_variant() == 1) {
    for (; nb + 2 * K::TILE_N <= n_end; nb += 2 * K::TILE_N) {
      K::template gemm_tiles_ring_n2<1>(m, k, nb, av, bb, cbuf, dst + static_cast<size_t>(nb), dst_ld, depth, pfd,
                                        dec_first);
    }
  } else {
    for (; nb + 2 * K::TILE_N <= n_end; nb += 2 * K::TILE_N) {
      K::template gemm_tiles_ring_n2<0>(m, k, nb, av, bb, cbuf, dst + static_cast<size_t>(nb), dst_ld, depth, pfd,
                                        dec_first);
    }
  }
  if (nb < n_end) K::amx_gemm(m, n, k, 0, nb, av, bb, cbuf, dst, dst_ld);
  (void)k;
  return true;
#else
  (void)m; (void)n; (void)k; (void)av; (void)bb; (void)bc; (void)n_start; (void)n_end; (void)depth; (void)pfd;
  (void)dec_first;
  return false;
#endif
}

/// A read directly from a gathered row-major m x k block (lda = k): skips the
/// activation repack entirely and writes BF16 straight from the C tiles.
template <typename K>
inline void fp4_amx_mat_mul_direct_a(int m, int n, int k, int k_group_size, const ggml_bf16_t* a, int lda,
                                     std::shared_ptr<typename K::BufferB> bb,
                                     std::shared_ptr<typename K::BufferC> bc, int ith, int nth) {
  auto [n_start, n_end] = K::split_range_n(n, ith, nth);
  fp4_amx_mat_mul_impl<K>(m, n, n_start, n_end, k, k_group_size, a, lda, nullptr, bb.get(), bc.get());
}

/// Same, but over an explicit n range.  The prefill path hands one task per
/// (expert, projection) the full [0, n) range: a single thread then walks all
/// n blocks of that expert, so its gathered A block is pulled into L2 once
/// instead of once per n-range thread (the n-range split multiplies the A
/// DRAM traffic by the number of threads sharing an expert).
template <typename K>
inline void fp4_amx_mat_mul_direct_a_range(int m, int n, int k, int k_group_size, const ggml_bf16_t* a, int lda,
                                           typename K::BufferB* bb, typename K::BufferC* bc, int n_start, int n_end,
                                           int m_start = 0, int m_end = -1) {
  fp4_amx_mat_mul_impl<K>(m, n, n_start, n_end, k, k_group_size, a, lda, nullptr, bb, bc, m_start, m_end);
}

}  // namespace amx

#endif  // AMX_FP4_AMX_KERNEL_HPP
