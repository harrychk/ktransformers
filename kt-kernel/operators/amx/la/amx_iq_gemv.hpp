#ifndef AMX_IQ_GEMV_HPP
#define AMX_IQ_GEMV_HPP

/**
 * @file amx_iq_gemv.hpp
 * @brief P5a/P5b: int8 VNNI GEMV for the m = 1..8 decode/verify shapes, for all
 *        six GGUF IQ/MXFP4 routed-expert formats of the P2 checkpoint.
 *
 * The AMX-BF16 IQ kernel (amx_iq_amx_kernel.hpp) decodes each weight group into
 * a 1 KB VNNI *bf16* staging tile and feeds it to `tdpbf16ps`.  At m = 1 the
 * decode of that tile dominates (~80 % of a group's cost, P3_OPT_REPORT.md) and
 * the AMX unit itself is ~13 %: the tile is 4x larger than the int8 information
 * it carries, it has to be transposed into the VNNI pair layout, and every value
 * carries an individual bf16 rounding.
 *
 * This header keeps the same GGUF bytes resident (no extra memory, no
 * conversion pass) but decodes a 32-value group of *one* weight row into 32
 * int8 magnitudes and does the dot product in the integer domain against a
 * Q8_K (or per-32 Q8) activation, exactly like llama.cpp's
 * `ggml_vec_dot_iq*_q8_K`:
 *
 *   w[n][32k..32k+31] = d_w * (2*sc+1) * coef * grid_signed     (grid bytes, sign)
 *   a[32k..32k+31]    = d_a  * q8                                (Q8_K, 1 scale / 256)
 *   out[n]           += d_w * (2*sc+1) * coef * d_a * sum_i(w_i * q8_i)
 *
 * so the per-32 scale multiplies an int32 sum (one float multiply per 256
 * values), the sign is applied to the 32 activation bytes with one `vpsignb`,
 * and `(2*sc+1)` is folded into the integer domain with `vpmaddwd` -- no bf16
 * conversion and no staging tile.
 *
 * P5b adds the four remaining formats.  Only the per-format `IqGemvPolicy<>`
 * differs; the framework (Q8_K quantizer, 16-column block, 4 accumulator
 * chains, bf16 epilogue) is shared:
 *
 *   IQ2_XS  9 B/32: 4 x (9-bit grid + 7-bit ksigns code) + one byte holding two
 *            4-bit sub-scales (low nibble -> k 0..15, high -> k 16..31);
 *            coef 0.125 (d*(0.5+sc)*0.25), two scale halves.
 *   IQ2_S  10 B/32: 4 x (10-bit grid + 8-bit sign mask) + the same two 4-bit
 *            sub-scales; coef 0.125, two scale halves (8-bit masks need the
 *            256-entry sign table, not the 128-entry 7-bit code one).
 *   IQ3_S  14 B/32: 8 x 9-bit grid (alphabet {1,3,...,15} -> the grid *bytes*
 *            are the magnitudes) + one 4-bit sub-scale (expanded to a byte in
 *            the packed group) + 4 sign-mask bytes; coef 1.0 (d*(1+2*sc)).
 *   MXFP4  16 B/32 + 1 B e8m0: 16 nibble-pair bytes (low nibble = k=2kp, high =
 *            2kp+1, the FP4 AMX kernel's k-pair order) + one UE8M0 code per 32
 *            values.  Magnitudes are ggml's doubled E2M1 table
 *            {0,1,2,3,4,6,8,12} (one 16-entry `vpshufb`), the sign is nibble
 *            bit 3 (applied to the activations with `vpsignb`, so a second
 *            16-entry `vpshufb`), and the group scale is ggml's own
 *            `d = e8m0_to_fp32_half(e) = 2^(e-128)` (coef 1), i.e. one fp32
 *            multiply per group and *no* 256-value scale block --
 *            `kScalePerGroup`.
 *
 * Numerics of the group scale are the *same fp32 products* as the bf16 decoder:
 * `d * (0.5 + sc) * 0.25` (IQ2*) / `d * (1 + 2*sc)` (IQ3_S) / `2^(e-127) * E2M1`
 * (MXFP4) are folded into `d * (2*sc+1) * 0.125` / `* 1.0` / `2^(e-127)` here,
 * which is the same single fp32 rounding because the rescalings are exact.
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "amx_iq_amx_kernel.hpp"

namespace amx {

// ===========================================================================
// Runtime switches (KT_AMXIQ_GEMV, KT_AMXIQ_GEMV_MAXM, KT_AMXIQ_GEMV_ACT32)
// ===========================================================================
/// KT_AMXIQ_GEMV: 0 = never use the int8 GEMV (behaviour identical to P3-opt),
/// 1 (default) = use it for the m <= KT_AMXIQ_GEMV_MAXM / qlen <= MAXM shapes.
inline int& iq_gemv_mode_ref() {
  static int v = []() {
    const char* s = std::getenv("KT_AMXIQ_GEMV");
    if (s == nullptr || s[0] == '\0') return 1;
    return (std::atoi(s) != 0) ? 1 : 0;
  }();
  return v;
}
inline int iq_gemv_mode() { return iq_gemv_mode_ref(); }

/// Largest m (tokens per expert / qlen) the GEMV handles; larger m falls back to
/// the AMX-BF16 path (prefill).
///
/// Default 4, measured (P5B_REPORT.md §5, layer 6): T=1 x1.86, T=2 x1.54,
/// T=4 x1.25, but T=6 x0.87 and T=8 x0.60 -- from m >= 5 the AMX-BF16 path
/// amortises its weight decode over enough rows to beat the GEMV, so the
/// default stays at the P5a value.  Instantiations exist up to 8
/// (`KT_AMXIQ_GEMV_MAXM=6/8`) for experiments only.
inline int iq_gemv_max_rows() {
  static const int v = []() {
    const char* s = std::getenv("KT_AMXIQ_GEMV_MAXM");
    int n = (s != nullptr) ? std::atoi(s) : 4;
    if (n < 1) n = 1;
    if (n > 8) n = 8;  // template instantiations exist for 1..8
    return n;
  }();
  return v;
}

/// KT_AMXIQ_GEMV_ACT32: 0 (default) = Q8_K activation quantization, one fp32
/// scale per 256 values (llama.cpp/fastllm semantics); 1 = one fp32 scale per
/// 32 values (Q8_0-like, ~1.3x smaller quantization error on the activations at
/// the cost of one fp32 multiply per group instead of per 256 values).
inline int& iq_gemv_act32_ref() {
  static int v = []() {
    const char* s = std::getenv("KT_AMXIQ_GEMV_ACT32");
    if (s == nullptr || s[0] == '\0') return 0;
    return (std::atoi(s) != 0) ? 1 : 0;
  }();
  return v;
}
inline int iq_gemv_act32() { return iq_gemv_act32_ref(); }

// ===========================================================================
// Int8 activation quantization
// ===========================================================================
/**
 * Quantize `rows` rows of `k` bf16 activations into blocks of `blk` values
 * (`blk` = 256 for Q8_K, 32 for the per-32 variant):
 *   ds[r][b]          = max|x| / 127            (one fp32 scale per block)
 *   qs[r][b*blk + j]  = round_to_nearest_even(x / ds)
 * `qs` is [rows][k] int8, `ds` is [rows][ds_stride] fp32 (`ds_stride` is the
 * per-row pitch, `k/blk` values are written).  `k` must be a multiple of `blk`.
 *
 * Rounding is RNE (`vcvtps2dq`); llama.cpp's reference uses `roundf` (half away
 * from zero), which only differs on exact ties -- i.e. never for the
 * quantisation noise budget of P5A_REPORT.md §3.
 */
inline void quantize_q8_blocks_bf16(const ggml_bf16_t* src, int rows, int k, int blk, int8_t* qs, float* ds,
                                   int ds_stride) {
  if (blk != 32 && blk != 256) throw std::runtime_error("quantize_q8_blocks_bf16: blk must be 32 or 256");
  if (k % blk != 0) throw std::runtime_error("quantize_q8_blocks_bf16: k must be a multiple of blk");
  const int nblocks = k / blk;
  const int chunks = blk / 16;
  for (int r = 0; r < rows; ++r) {
    const ggml_bf16_t* xr = src + static_cast<size_t>(r) * k;
    int8_t* qr = qs + static_cast<size_t>(r) * k;
    float* dr = ds + static_cast<size_t>(r) * ds_stride;
    for (int b = 0; b < nblocks; ++b) {
      const ggml_bf16_t* x = xr + static_cast<size_t>(b) * blk;
      __m512 f[16];
      __m512 vmax = _mm512_setzero_ps();
      for (int i = 0; i < chunks; ++i) {
        // bf16 is the upper half of fp32: widen 16 lanes with a shift.
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16 * i));
        f[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        vmax = _mm512_max_ps(vmax, _mm512_abs_ps(f[i]));
      }
      const float amax = _mm512_reduce_max_ps(vmax);
      const float d = amax * (1.0f / 127.0f);
      dr[b] = d;
      const float iscale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const __m512 viscale = _mm512_set1_ps(iscale);
      const __m512i vmaxi = _mm512_set1_epi32(127);
      const __m512i vmini = _mm512_set1_epi32(-127);
      for (int i = 0; i < chunks; ++i) {
        __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(f[i], viscale));  // RNE
        q = _mm512_min_epi32(_mm512_max_epi32(q, vmini), vmaxi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(qr + static_cast<size_t>(b) * blk + 16 * i),
                         _mm512_cvtepi32_epi8(q));
      }
    }
  }
}

/// Q8_K (one scale per 256 values) -- the llama.cpp semantics, kept as the
/// default entry point.
inline void quantize_q8_k_bf16(const ggml_bf16_t* src, int rows, int k, int8_t* qs, float* ds) {
  if (k % 256 != 0) throw std::runtime_error("quantize_q8_k_bf16: k must be a multiple of 256");
  quantize_q8_blocks_bf16(src, rows, k, 256, qs, ds, k / 256);
}

/**
 * S2: Q8_K quantization of a k that is a multiple of 32 but not of 256 (the
 * `KT_AMXIQ_SPLIT64` down projection, k = 576).  Same per-block arithmetic as
 * quantize_q8_blocks_bf16 with blk == 256, but the last block covers the
 * remaining `k % 256` values (a whole number of 16-value chunks) and uses its
 * own amax.  Blocks are aligned to this part's first value, exactly like the
 * historical per-part Q8_K blocks of the 256-value split.
 */
inline void quantize_q8_ceil_bf16(const ggml_bf16_t* src, int rows, int k, int8_t* qs, float* ds, int ds_stride) {
  if (k % 32 != 0) throw std::runtime_error("quantize_q8_ceil_bf16: k must be a multiple of 32");
  const int nblocks = (k + 255) / 256;
  for (int r = 0; r < rows; ++r) {
    const ggml_bf16_t* xr = src + static_cast<size_t>(r) * k;
    int8_t* qr = qs + static_cast<size_t>(r) * k;
    float* dr = ds + static_cast<size_t>(r) * ds_stride;
    for (int b = 0; b < nblocks; ++b) {
      const int n = std::min(256, k - b * 256);
      const int chunks = n / 16;
      const ggml_bf16_t* x = xr + static_cast<size_t>(b) * 256;
      __m512 f[16];
      __m512 vmax = _mm512_setzero_ps();
      for (int i = 0; i < chunks; ++i) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16 * i));
        f[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        vmax = _mm512_max_ps(vmax, _mm512_abs_ps(f[i]));
      }
      const float amax = _mm512_reduce_max_ps(vmax);
      const float d = amax * (1.0f / 127.0f);
      dr[b] = d;
      const float iscale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const __m512 viscale = _mm512_set1_ps(iscale);
      const __m512i vmaxi = _mm512_set1_epi32(127);
      const __m512i vmini = _mm512_set1_epi32(-127);
      for (int i = 0; i < chunks; ++i) {
        __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(f[i], viscale));  // RNE
        q = _mm512_min_epi32(_mm512_max_epi32(q, vmini), vmaxi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(qr + static_cast<size_t>(b) * 256 + 16 * i),
                         _mm512_cvtepi32_epi8(q));
      }
    }
  }
}

// ===========================================================================
// Sign masks
// ===========================================================================
/// `vpsignb` wants a byte per value (0x01 = keep, 0xFF = negate).  IQ2_XXS,
/// IQ3_XXS, IQ2_XS and IQ3_S store a 7-bit *sign code*, so these expand the
/// shared 7-bit alphabet `ksigns_iq2xs` (ggml's, via kIq2xsSigns) to 8 bytes of
/// +1/-1.
struct IqSignPm1 {
  uint64_t v[128];
  constexpr IqSignPm1() : v{} {
    for (int c = 0; c < 128; ++c) {
      uint64_t m = 0;
      for (int t = 0; t < 8; ++t) {
        const uint64_t byte = ((kIq2xsSigns[c] >> t) & 1u) ? 0xFFull : 0x01ull;
        m |= byte << (8 * t);
      }
      v[c] = m;
    }
  }
};
alignas(64) static constexpr IqSignPm1 kIqSignPm1{};

/// IQ2_S stores an 8-bit sign *mask* per 8 values (bit t = sign of value t), not
/// a 7-bit code, so it needs the raw-bit expansion over all 256 masks.
struct IqSignMaskPm1 {
  uint64_t v[256];
  constexpr IqSignMaskPm1() : v{} {
    for (int c = 0; c < 256; ++c) {
      uint64_t m = 0;
      for (int t = 0; t < 8; ++t) {
        const uint64_t byte = ((c >> t) & 1) ? 0xFFull : 0x01ull;
        m |= byte << (8 * t);
      }
      v[c] = m;
    }
  }
};
alignas(64) static constexpr IqSignMaskPm1 kIqSignMaskPm1{};

// ===========================================================================
// Per-format GEMV policies
// ===========================================================================
/**
 * Decode one 32-value group of one weight row into
 *   `mag`  32 unsigned magnitude bytes (the GGUF grid bytes; IQ2 {8,25,43},
 *          IQ3 {1,3,...,15}, MXFP4 E2M1 {0,1,2,3,4,6,8,12} -- all fit the
 *          unsigned operand of vpmaddubsw)
 *   `sgn`  32 +1/-1 bytes for `vpsignb` (the sign is applied to the
 *          *activation*, which is 32 bytes, instead of the weights)
 *   `scv`  16 int16 lanes = the `(2*sc+1)` sub-block scale of each *pair* of
 *          values, i.e. one lane per int16 output of vpmaddubsw (lane 0 covers
 *          k = 0..1, lane 7 k = 14..15, lane 8 k = 16..17, ...).  A format with
 *          two 4-bit sub-scales per 32 values (IQ2_XS/IQ2_S: low nibble for
 *          k < 16, high for k >= 16) puts a different int16 in the two halves;
 *          everything else broadcasts one value -- which is exactly the P5a
 *          `set1_epi16(2*sc+1)` code, so the IQ2_XXS/IQ3_XXS numerics are
 *          unchanged.
 * and expose the fp32 group scale as
 *   `group_d()` = d_w * (2*sc+1) * coef  folded to `d_w * coef` (the int16
 *   vector carries the (2*sc+1) factor).
 */
template <typename DEC>
struct IqGemvPolicy;  // one specialization per IqGemvSupported format

template <>
struct IqGemvPolicy<Iq2XxsDecoder> {
  static constexpr int kRaw = Iq2XxsDecoder::kRawGroupBytes;  // 8 B / 32 values
  static constexpr float kCoef = 0.125f;                      // d*(2sc+1)*0.125
  static constexpr bool kScalePerGroup = false;               // one d per 256 values

  static inline void decode_row(const uint8_t* q, __m256i& mag, __m256i& sgn, __m256i& scv) {
    const uint32_t aux = *reinterpret_cast<const uint32_t*>(q + 4);
    const uint32_t q32 = *reinterpret_cast<const uint32_t*>(q);  // 4 index bytes in one load
    mag = _mm256_set_epi64x(static_cast<long long>(kIq2xxsGrid[(q32 >> 24) & 0xFF]),
                            static_cast<long long>(kIq2xxsGrid[(q32 >> 16) & 0xFF]),
                            static_cast<long long>(kIq2xxsGrid[(q32 >> 8) & 0xFF]),
                            static_cast<long long>(kIq2xxsGrid[q32 & 0xFF]));
    sgn = _mm256_set_epi64x(static_cast<long long>(kIqSignPm1.v[(aux >> 21) & 127]),
                            static_cast<long long>(kIqSignPm1.v[(aux >> 14) & 127]),
                            static_cast<long long>(kIqSignPm1.v[(aux >> 7) & 127]),
                            static_cast<long long>(kIqSignPm1.v[aux & 127]));
    scv = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(aux >> 28) + 1));
  }

  static inline float group_d(const uint16_t* dbase, int kb, int /*l*/, int j) {
    return iq_fp16_to_fp32(dbase[static_cast<size_t>(kb) * 16 + j]) * kCoef;
  }
};

template <>
struct IqGemvPolicy<Iq3XxsDecoder> {
  static constexpr int kRaw = Iq3XxsDecoder::kRawGroupBytes;  // 12 B / 32 values
  static constexpr float kCoef = 0.25f;                       // d*(2sc+1)*0.25
  static constexpr bool kScalePerGroup = false;

  static inline void decode_row(const uint8_t* q, __m256i& mag, __m256i& sgn, __m256i& scv) {
    const uint32_t aux = *reinterpret_cast<const uint32_t*>(q + 8);
    const uint64_t q8 = *reinterpret_cast<const uint64_t*>(q);  // 8 index bytes in one load
    mag = _mm256_set_epi32(static_cast<int>(kIq3xxsGrid[(q8 >> 56) & 0xFF]),
                           static_cast<int>(kIq3xxsGrid[(q8 >> 48) & 0xFF]),
                           static_cast<int>(kIq3xxsGrid[(q8 >> 40) & 0xFF]),
                           static_cast<int>(kIq3xxsGrid[(q8 >> 32) & 0xFF]),
                           static_cast<int>(kIq3xxsGrid[(q8 >> 24) & 0xFF]),
                           static_cast<int>(kIq3xxsGrid[(q8 >> 16) & 0xFF]),
                           static_cast<int>(kIq3xxsGrid[(q8 >> 8) & 0xFF]),
                           static_cast<int>(kIq3xxsGrid[q8 & 0xFF]));
    sgn = _mm256_set_epi64x(static_cast<long long>(kIqSignPm1.v[(aux >> 21) & 127]),
                            static_cast<long long>(kIqSignPm1.v[(aux >> 14) & 127]),
                            static_cast<long long>(kIqSignPm1.v[(aux >> 7) & 127]),
                            static_cast<long long>(kIqSignPm1.v[aux & 127]));
    scv = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(aux >> 28) + 1));
  }

  static inline float group_d(const uint16_t* dbase, int kb, int /*l*/, int j) {
    return iq_fp16_to_fp32(dbase[static_cast<size_t>(kb) * 16 + j]) * kCoef;
  }
};

/**
 * IQ2_XS: packed group = 8 B qs (4 little-endian uint16: 9-bit iq2xs_grid index +
 * 7-bit sign code) + 1 B with two 4-bit sub-scales (low -> l = 0,1 -> k 0..15,
 * high -> l = 2,3 -> k 16..31).  Value k = 8*l + 2*p + t is grid_l byte (2p+t),
 * so the 4 grid qwords concatenate in order and the sign code of l applies to
 * its 8 bytes.  `d * (0.5 + sc) * 0.25 == d * (2*sc+1) * 0.125`.
 */
template <>
struct IqGemvPolicy<Iq2XsDecoder> {
  static constexpr int kRaw = Iq2XsDecoder::kRawGroupBytes;  // 9 B / 32 values
  static constexpr float kCoef = 0.125f;
  static constexpr bool kScalePerGroup = false;

  static inline void decode_row(const uint8_t* q, __m256i& mag, __m256i& sgn, __m256i& scv) {
    const uint16_t w0 = *reinterpret_cast<const uint16_t*>(q);
    const uint16_t w1 = *reinterpret_cast<const uint16_t*>(q + 2);
    const uint16_t w2 = *reinterpret_cast<const uint16_t*>(q + 4);
    const uint16_t w3 = *reinterpret_cast<const uint16_t*>(q + 6);
    mag = _mm256_set_epi64x(static_cast<long long>(kIq2xsGrid[w3 & 511u]),
                            static_cast<long long>(kIq2xsGrid[w2 & 511u]),
                            static_cast<long long>(kIq2xsGrid[w1 & 511u]),
                            static_cast<long long>(kIq2xsGrid[w0 & 511u]));
    sgn = _mm256_set_epi64x(static_cast<long long>(kIqSignPm1.v[w3 >> 9]),
                            static_cast<long long>(kIqSignPm1.v[w2 >> 9]),
                            static_cast<long long>(kIqSignPm1.v[w1 >> 9]),
                            static_cast<long long>(kIqSignPm1.v[w0 >> 9]));
    const int sc_lo = static_cast<int>(q[8] & 0x0F);
    const int sc_hi = static_cast<int>(q[8] >> 4);
    // lanes 0..7 = values 0..15 (sub-scale lo), lanes 8..15 = values 16..31.
    // Two broadcasts + a dword blend, not a 16-argument vpinsrw chain.
    scv = _mm256_blend_epi32(_mm256_set1_epi16(static_cast<short>(2 * sc_lo + 1)),
                             _mm256_set1_epi16(static_cast<short>(2 * sc_hi + 1)), 0xF0);
  }

  static inline float group_d(const uint16_t* dbase, int kb, int /*l*/, int j) {
    return iq_fp16_to_fp32(dbase[static_cast<size_t>(kb) * 16 + j]) * kCoef;
  }
};

/**
 * IQ2_S: packed group = 4 B qs (8-bit index low byte per l) + 1 B qh (2 high
 * index bits per l) + 4 B sign masks (one byte per l, bit t = value 8*l+t) +
 * 1 B with the two 4-bit sub-scales (low -> k 0..15, high -> k 16..31).
 * The 10-bit grid index selects an 8-byte iq2s_grid row (alphabet {8,25,43}).
 */
template <>
struct IqGemvPolicy<Iq2SDecoder> {
  static constexpr int kRaw = Iq2SDecoder::kRawGroupBytes;  // 10 B / 32 values
  static constexpr float kCoef = 0.125f;
  static constexpr bool kScalePerGroup = false;

  static inline void decode_row(const uint8_t* q, __m256i& mag, __m256i& sgn, __m256i& scv) {
    const int qh = q[4];
    const int i0 = static_cast<int>(q[0]) | (((qh >> 0) & 3) << 8);
    const int i1 = static_cast<int>(q[1]) | (((qh >> 2) & 3) << 8);
    const int i2 = static_cast<int>(q[2]) | (((qh >> 4) & 3) << 8);
    const int i3 = static_cast<int>(q[3]) | (((qh >> 6) & 3) << 8);
    mag = _mm256_set_epi64x(static_cast<long long>(kIq2sGrid[i3]), static_cast<long long>(kIq2sGrid[i2]),
                            static_cast<long long>(kIq2sGrid[i1]), static_cast<long long>(kIq2sGrid[i0]));
    sgn = _mm256_set_epi64x(static_cast<long long>(kIqSignMaskPm1.v[q[8]]),
                            static_cast<long long>(kIqSignMaskPm1.v[q[7]]),
                            static_cast<long long>(kIqSignMaskPm1.v[q[6]]),
                            static_cast<long long>(kIqSignMaskPm1.v[q[5]]));
    const int sc_lo = static_cast<int>(q[9] & 0x0F);
    const int sc_hi = static_cast<int>(q[9] >> 4);
    scv = _mm256_blend_epi32(_mm256_set1_epi16(static_cast<short>(2 * sc_lo + 1)),
                             _mm256_set1_epi16(static_cast<short>(2 * sc_hi + 1)), 0xF0);
  }

  static inline float group_d(const uint16_t* dbase, int kb, int /*l*/, int j) {
    return iq_fp16_to_fp32(dbase[static_cast<size_t>(kb) * 16 + j]) * kCoef;
  }
};

/**
 * IQ3_S: packed group = 8 B qs (index low bytes, two per l) + 1 B qh (one high
 * bit per index) + 1 B sub-scale (the nibble expanded to a byte) + 4 B sign
 * masks.  iq3s_grid's alphabet is {1,3,...,15} stored *as bytes*, so the grid
 * bytes are the magnitudes directly (the bf16 decoder looks them up as
 * 2*code+1).  Value k = 8*l + 0..3 is grid[i1_l] byte 0..3, k = 8*l + 4..7 is
 * grid[i2_l] byte 0..3, sign bit 8*l + t of the sign byte of l.  Scale is
 * `d * (1 + 2*sc)`, i.e. `d * (2*sc+1)` with coef 1.
 */
template <>
struct IqGemvPolicy<Iq3SDecoder> {
  static constexpr int kRaw = Iq3SDecoder::kRawGroupBytes;  // 14 B / 32 values
  static constexpr float kCoef = 1.0f;
  static constexpr bool kScalePerGroup = false;

  static inline void decode_row(const uint8_t* q, __m256i& mag, __m256i& sgn, __m256i& scv) {
    const uint64_t qs = *reinterpret_cast<const uint64_t*>(q);
    const int qh = q[8];
    uint32_t sg;
    std::memcpy(&sg, q + 10, sizeof(sg));
    const uint32_t g0 = kIq3sGrid[static_cast<int>((qs >> 0) & 0xFFu) | (((qh >> 0) & 1) << 8)];
    const uint32_t g1 = kIq3sGrid[static_cast<int>((qs >> 8) & 0xFFu) | (((qh >> 1) & 1) << 8)];
    const uint32_t g2 = kIq3sGrid[static_cast<int>((qs >> 16) & 0xFFu) | (((qh >> 2) & 1) << 8)];
    const uint32_t g3 = kIq3sGrid[static_cast<int>((qs >> 24) & 0xFFu) | (((qh >> 3) & 1) << 8)];
    const uint32_t g4 = kIq3sGrid[static_cast<int>((qs >> 32) & 0xFFu) | (((qh >> 4) & 1) << 8)];
    const uint32_t g5 = kIq3sGrid[static_cast<int>((qs >> 40) & 0xFFu) | (((qh >> 5) & 1) << 8)];
    const uint32_t g6 = kIq3sGrid[static_cast<int>((qs >> 48) & 0xFFu) | (((qh >> 6) & 1) << 8)];
    const uint32_t g7 = kIq3sGrid[static_cast<int>((qs >> 56) & 0xFFu) | (((qh >> 7) & 1) << 8)];
    mag = _mm256_set_epi64x((static_cast<uint64_t>(g7) << 32) | g6, (static_cast<uint64_t>(g5) << 32) | g4,
                            (static_cast<uint64_t>(g3) << 32) | g2, (static_cast<uint64_t>(g1) << 32) | g0);
    sgn = _mm256_set_epi64x(static_cast<long long>(kIqSignMaskPm1.v[(sg >> 24) & 0xFF]),
                            static_cast<long long>(kIqSignMaskPm1.v[(sg >> 16) & 0xFF]),
                            static_cast<long long>(kIqSignMaskPm1.v[(sg >> 8) & 0xFF]),
                            static_cast<long long>(kIqSignMaskPm1.v[sg & 0xFF]));
    scv = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(q[9]) + 1));
  }

  static inline float group_d(const uint16_t* dbase, int kb, int /*l*/, int j) {
    return iq_fp16_to_fp32(dbase[static_cast<size_t>(kb) * 16 + j]) * kCoef;
  }
};

/**
 * MXFP4 (GGUF_TYPE_MXFP4, the layer's down projection on 7 layers): packed group
 * = 16 nibble-pair bytes (`pack_group` re-orders GGUF's (low = k, high = k+16)
 * into the FP4 AMX kernel's k-pair order, so byte t holds k = 2t and 2t+1) and
 * one UE8M0 code per 32 values (kScaleBlockValues == 32 -> one scale per group,
 * `kScalePerGroup`).
 *
 *   value(2t)   = 2^(e-127) * E2M1(nibble_t & 7) * sign(bit 3)
 *   value(2t+1) = 2^(e-127) * E2M1(nibble_t >> 4) * sign(bit 7)
 *
 * and `2^(e-127) == e8m0_to_fp32_half(e) * 2` exactly (P1b2b §3), so the fp32
 * group scale is `Mxfp4Decoder::e8m0_to_fp32_half(e) * 2` and coef is 1.
 */
template <>
struct IqGemvPolicy<Mxfp4Decoder> {
  static constexpr int kRaw = Mxfp4Decoder::kRawGroupBytes;  // 16 B / 32 values
  static constexpr float kCoef = 1.0f;
  static constexpr bool kScalePerGroup = true;

  static inline void decode_row(const uint8_t* q, __m256i& mag, __m256i& sgn, __m256i& scv) {
    // One 16-entry vpshufb doubles as the E2M1 magnitude table and as the
    // nibble -> +1/-1 byte table (entries 8..15 are the negative magnitudes).
    alignas(64) static constexpr int8_t kMagLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};
    alignas(64) static constexpr int8_t kSgnLut[16] = {1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1};
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
    const __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
    const __m128i mag_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kMagLut));
    const __m128i sgn_lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kSgnLut));
    const __m128i mag_lo = _mm_shuffle_epi8(mag_lut, lo);
    const __m128i mag_hi = _mm_shuffle_epi8(mag_lut, hi);
    const __m128i sgn_lo = _mm_shuffle_epi8(sgn_lut, lo);
    const __m128i sgn_hi = _mm_shuffle_epi8(sgn_lut, hi);
    // Interleave: byte 2t = low nibble (k=2t), byte 2t+1 = high nibble (k=2t+1).
    mag = _mm256_set_m128i(_mm_unpackhi_epi8(mag_lo, mag_hi), _mm_unpacklo_epi8(mag_lo, mag_hi));
    sgn = _mm256_set_m128i(_mm_unpackhi_epi8(sgn_lo, sgn_hi), _mm_unpacklo_epi8(sgn_lo, sgn_hi));
    scv = _mm256_set1_epi16(1);  // no sub-block scale: (2*0+1)
  }

  static inline float group_d(const uint16_t* dbase, int kb, int l, int j) {
    const int g = kb * 8 + l;
    const uint8_t e = reinterpret_cast<const uint8_t*>(dbase)[static_cast<size_t>(g) * 16 + j];
    // GGML's own scale: `d = ggml_e8m0_to_fp32_half(e)` = 2^(e-128), which
    // multiplies the *doubled* E2M1 table {0,1,2,3,4,6,8,12} that
    // `kIqMxfp4Values` holds -- i.e. 2^(e-127) * E2M1.  Do NOT fold the 2 into
    // the scale here: the magnitudes above are already the doubled ones.
    return Mxfp4Decoder::e8m0_to_fp32_half(e);
  }
};

template <typename DEC>
struct IqGemvSupported {
  static constexpr bool value = false;
};
template <>
struct IqGemvSupported<Iq2XxsDecoder> {
  static constexpr bool value = true;
};
template <>
struct IqGemvSupported<Iq3XxsDecoder> {
  static constexpr bool value = true;
};
template <>
struct IqGemvSupported<Iq2XsDecoder> {
  static constexpr bool value = true;
};
template <>
struct IqGemvSupported<Iq2SDecoder> {
  static constexpr bool value = true;
};
template <>
struct IqGemvSupported<Iq3SDecoder> {
  static constexpr bool value = true;
};
template <>
struct IqGemvSupported<Mxfp4Decoder> {
  static constexpr bool value = true;
};

// ===========================================================================
// The GEMV
// ===========================================================================
inline float iq_gemv_hsum_ps(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

/**
 * One 16-column block (16 consecutive weight rows n) over the full k.
 *
 * Loop order: column (weight row) outer, group inner.  The 16 rows' packed
 * group bytes for one 32-value group are contiguous (16 * kRawGroupBytes, i.e.
 * 128 B for IQ2 / 192 B for IQ3 / 256 B for MXFP4), so the 16 column passes
 * sweep the same L1-resident 16 * k/32 * kRaw bytes -- the weight stream is read
 * from DRAM exactly once per block.
 *
 * `act_qs`/`act_d` hold M quantized activations ([M][k] int8 / [M][ds] fp32).
 * `act32` = 0: one fp32 activation scale per 256 values, applied once per
 * 256-value block (P5a path, llama.cpp Q8_K semantics).  `act32` = 1: one fp32
 * scale per 32-value group, applied per group (~8x more fp32 multiplies, but
 * the activation quantization error drops by the 256->32 amax reduction).
 */
/**
 * S2 (`KT_AMXIQ_SPLIT64`): one 16-column block of a part whose k range is not a
 * whole number of 256-value blocks and whose first 32-value group sits at
 * `d_group_off` inside its source 256-value block (0..7).
 *
 * Only the block structure of the *weight* scales changes: the packed group
 * bytes are still 16 rows x kRaw B per 32-value group, and the activation
 * quantization still uses this part's own 256-value blocks (the last one may be
 * short, see quantize_q8_ceil_bf16 below), so the two block indexes -- the
 * weight's `(d_group_off + g) / 8` and the activation's `g / 8` -- are
 * independent.  That forces the per-group epilogue of the ACT32 path (one fp32
 * multiply per 32 values instead of one per 256); measured cost of the same
 * epilogue in P5b was +7 % on the whole layer.
 */
template <int M, typename POL>
__attribute__((always_inline)) inline void iq_gemv_block_chunk(
    int k, const int8_t* act_qs, const float* act_d, int act_d_stride, bool act32, const uint8_t* gbase,
    int group_bytes, const uint16_t* dbase, float* res /* [M][16] */, int d_group_off) {
  constexpr int kRaw = POL::kRaw;
  const int n_groups = k / 32;
  constexpr int kAcc = (M <= 4) ? 4 : 2;
  for (int j = 0; j < 16; ++j) {
    __m256 accf[M];
#pragma GCC unroll 4
    for (int r = 0; r < M; ++r) accf[r] = _mm256_setzero_ps();
    const uint8_t* qrow = gbase + static_cast<size_t>(j) * kRaw;
    // Walk the k range in "scale runs": a run shares one weight scale (a run is
    // one 256-value weight block, or a single group for a per-group-scale
    // format) *and* one activation scale (the part's own 256-value block, or one
    // group for ACT32).  Inside a run the int32 sums are exact, so the run needs
    // only one fp32 epilogue -- the same arithmetic and the same instruction mix
    // as the historical 8-groups-per-block loop.  For a 576-value part with a
    // 32-group offset that is 5 runs instead of 2.25 blocks.
    // One 32-value group into a fixed accumulator set (`acc` must be a
    // register-resident array of M __m256i; the caller passes s0..s3 by name so
    // the compiler keeps them in registers).
    auto dot_one = [&](int gg, __m256i* acc) {
      __m256i mag, sgn, scv;
      POL::decode_row(qrow + static_cast<size_t>(gg) * group_bytes, mag, sgn, scv);
#pragma GCC unroll 4
      for (int r = 0; r < M; ++r) {
        const __m256i a = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(act_qs + static_cast<size_t>(r) * k + static_cast<size_t>(gg) * 32));
        const __m256i as = _mm256_sign_epi8(a, sgn);
        const __m256i dot = _mm256_maddubs_epi16(mag, as);
        const __m256i p = _mm256_madd_epi16(dot, scv);
        acc[r] = _mm256_add_epi32(acc[r], p);
      }
    };
    int g = 0;
    while (g < n_groups) {
      const int gb = d_group_off + g;
      const int wend = POL::kScalePerGroup ? (g + 1) : ((gb / 8 + 1) * 8 - d_group_off);
      const int aend = act32 ? (g + 1) : ((g / 8 + 1) * 8);
      const int gend = std::min(n_groups, std::min(wend, aend));
      const float dw = POL::group_d(dbase, gb / 8, gb % 8, j);
      __m256i s0[M], s1[M], s2[M], s3[M];
#pragma GCC unroll 4
      for (int r = 0; r < M; ++r)
        s0[r] = s1[r] = s2[r] = s3[r] = _mm256_setzero_si256();
      // 4 independent int32 chains, exactly the aligned path's ILP: the
      // per-group chain (decode -> maddubs -> madd -> add) is ~11 cycles, so one
      // accumulator would be latency-bound.  The runs are 1..8 groups long, so
      // the 4-way body plus an explicit 0..3 tail keeps the accumulators in
      // registers (a `sumi[gg & 3]` index would be spilled to the stack).
      int gg = g;
      const int n4 = (gend - g) >> 2;
      for (int i = 0; i < n4; ++i) {
        dot_one(gg, s0);
        dot_one(gg + 1, s1);
        dot_one(gg + 2, s2);
        dot_one(gg + 3, s3);
        gg += 4;
      }
      const int tail = (gend - g) & 3;
      if (tail >= 1) dot_one(gg, s0);
      if (tail >= 2) dot_one(gg + 1, s1);
      if (tail >= 3) dot_one(gg + 2, s2);
      const size_t di = act32 ? static_cast<size_t>(g) : static_cast<size_t>(g / 8);
#pragma GCC unroll 4
      for (int r = 0; r < M; ++r) {
        const __m256i s32 = _mm256_add_epi32(_mm256_add_epi32(s0[r], s1[r]), _mm256_add_epi32(s2[r], s3[r]));
        const float s = dw * act_d[static_cast<size_t>(r) * act_d_stride + di];
        accf[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(s), accf[r]);
      }
      g = gend;
    }
#pragma GCC unroll 4
    for (int r = 0; r < M; ++r) res[static_cast<size_t>(r) * 16 + j] = iq_gemv_hsum_ps(accf[r]);
  }
}

template <int M, typename POL>
inline void iq_gemv_block(int k, const int8_t* act_qs, const float* act_d, int act_d_stride, bool act32,
                          const uint8_t* gbase, int group_bytes, const uint16_t* dbase,
                          float* res /* [M][16] */, int d_group_off = 0) {
  if (__builtin_expect(d_group_off != 0 || (k % 256) != 0, 0)) {
    iq_gemv_block_chunk<M, POL>(k, act_qs, act_d, act_d_stride, act32, gbase, group_bytes, dbase, res, d_group_off);
    return;
  }
  const int kb_count = k / 256;
  constexpr int kRaw = POL::kRaw;
  // A per-group weight scale (MXFP4: one e8m0 code per 32 values) can only be
  // applied per group -- the int32 sum of a group must be scaled before it is
  // added to the next group's.  The Q8_K fast path below (one fp32 multiply per
  // 256 values, after all 8 groups have been summed in int32) is valid only when
  // the whole 256-value block shares one weight scale *and* one activation
  // scale, i.e. not for `kScalePerGroup` formats and not for ACT32.
  const bool per_group_epilogue = act32 || POL::kScalePerGroup;
  // Four independent int32 accumulators: the per-group chain
  // (sign -> maddubs -> maddwd -> add) is ~11 cycles, so a single accumulator
  // would make the 8-group block latency-bound (measured 14 cycles/group);
  // with 4 chains it is throughput-bound (~6 cycles/group).
  // 4 chains for M <= 4 (unchanged P5a code path): with 8 rows the 8*4 int32
  // accumulators alone would exceed the 32 architectural ymm registers, so the
  // large-M shapes use 2 chains -- M rows already supply the instruction-level
  // parallelism, and the int32 accumulation is exact, so the result is
  // bit-identical either way.
  constexpr int kAcc = (M <= 4) ? 4 : 2;
  for (int j = 0; j < 16; ++j) {
    __m256 accf[M];
#pragma GCC unroll 4
    for (int r = 0; r < M; ++r) accf[r] = _mm256_setzero_ps();
    const uint8_t* qrow = gbase + static_cast<size_t>(j) * kRaw;
    for (int kb = 0; kb < kb_count; ++kb) {
      // Weight scale of this (256-value block, row): one fp16 d per block for the
      // IQ formats (constant over the 8 groups -> hoisted), one e8m0 code per
      // group for MXFP4 (re-loaded per group below).
      float dw = POL::group_d(dbase, kb, 0, j);
      __m256i sumi[M][kAcc];
#pragma GCC unroll 4
      for (int r = 0; r < M; ++r)
#pragma GCC unroll 4
        for (int a = 0; a < kAcc; ++a) sumi[r][a] = _mm256_setzero_si256();
#pragma GCC unroll 8
      for (int l = 0; l < 8; ++l) {
        const int g = kb * 8 + l;
        __m256i mag, sgn, scv;
        POL::decode_row(qrow + static_cast<size_t>(g) * group_bytes, mag, sgn, scv);
        if constexpr (POL::kScalePerGroup) dw = POL::group_d(dbase, kb, l, j);
#pragma GCC unroll 4
        for (int r = 0; r < M; ++r) {
          const __m256i a = _mm256_loadu_si256(
              reinterpret_cast<const __m256i*>(act_qs + static_cast<size_t>(r) * k + static_cast<size_t>(g) * 32));
          // sign on the 32 activation bytes, then unsigned-by-signed 8-bit MAC.
          const __m256i as = _mm256_sign_epi8(a, sgn);
          const __m256i dot = _mm256_maddubs_epi16(mag, as);  // 16 x int16
          // (2*sc+1) folded into the int16->int32 widening; one lane per 4 values.
          const __m256i p = _mm256_madd_epi16(dot, scv);
          if (__builtin_expect(per_group_epilogue, 0)) {
            // ACT32: this group's activation scale; otherwise the 256-value
            // activation scale, but still multiplied per group because the
            // weight scale `dw` changes per group.
            const size_t di = static_cast<size_t>(r) * act_d_stride + (act32 ? g : kb);
            const float s = dw * act_d[di];
            accf[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s), accf[r]);
          } else {
            sumi[r][l & (kAcc - 1)] = _mm256_add_epi32(sumi[r][l & (kAcc - 1)], p);
          }
        }
      }
      if (__builtin_expect(per_group_epilogue, 0)) continue;
#pragma GCC unroll 4
      for (int r = 0; r < M; ++r) {
        __m256i s32 = sumi[r][0];
#pragma GCC unroll 4
        for (int a = 1; a < kAcc; ++a) s32 = _mm256_add_epi32(s32, sumi[r][a]);
        const float s = dw * act_d[static_cast<size_t>(r) * act_d_stride + kb];
        accf[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(s), accf[r]);
      }
    }
#pragma GCC unroll 4
    for (int r = 0; r < M; ++r) res[static_cast<size_t>(r) * 16 + j] = iq_gemv_hsum_ps(accf[r]);
  }
}

/**
 * int8 GEMV of a packed IQ/MXFP4 weight matrix against M quantized activations.
 *
 *   out[r * out_ld + n] = sum_k  w[n][k] * act[r][k]        (bf16, RNE)
 *
 * `bb` is the kernel's packed BufferB (weight rows n in 16-row blocks),
 * `[n_start, n_end)` must be 16-column aligned (the MoE n split is).
 */
template <int M, typename K>
inline void iq_gemv_impl(int n_start, int n_end, int k, const int8_t* act_qs, const float* act_d, int act_d_stride,
                         bool act32, const typename K::BufferB* bb, ggml_bf16_t* out, int out_ld) {
  using POL = IqGemvPolicy<typename K::Decoder>;
  static_assert(IqGemvSupported<typename K::Decoder>::value, "no int8 GEMV for this GGUF format yet");
  for (int nb = n_start; nb < n_end; nb += 16) {
    const uint8_t* gbase = bb->get_group_chunks(nb, 0);
    const uint16_t* dbase = bb->get_group_d(nb, 0);
    alignas(64) float res[M * 16];
    iq_gemv_block<M, POL>(k, act_qs, act_d, act_d_stride, act32, gbase, static_cast<int>(K::Decoder::kGroupBytes),
                          dbase, res, bb->k_group_off);
    for (int r = 0; r < M; ++r) {
      const __m512 v = _mm512_load_ps(res + static_cast<size_t>(r) * 16);
      const __m256i b = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(v));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<size_t>(r) * out_ld + nb), b);
    }
  }
}

/// fp32-output variant (debug / numeric checks).
template <int M, typename K>
inline void iq_gemv_impl_f32(int n_start, int n_end, int k, const int8_t* act_qs, const float* act_d, int act_d_stride,
                             bool act32, const typename K::BufferB* bb, float* out, int out_ld) {
  using POL = IqGemvPolicy<typename K::Decoder>;
  static_assert(IqGemvSupported<typename K::Decoder>::value, "no int8 GEMV for this GGUF format yet");
  for (int nb = n_start; nb < n_end; nb += 16) {
    const uint8_t* gbase = bb->get_group_chunks(nb, 0);
    const uint16_t* dbase = bb->get_group_d(nb, 0);
    alignas(64) float res[M * 16];
    iq_gemv_block<M, POL>(k, act_qs, act_d, act_d_stride, act32, gbase, static_cast<int>(K::Decoder::kGroupBytes),
                          dbase, res, bb->k_group_off);
    for (int r = 0; r < M; ++r) {
      std::memcpy(out + static_cast<size_t>(r) * out_ld + nb, res + static_cast<size_t>(r) * 16, 16 * sizeof(float));
    }
  }
}

/// m-row dispatch (1..8).
template <typename K>
inline void iq_gemv(int m, int n_start, int n_end, int k, const int8_t* act_qs, const float* act_d, int act_d_stride,
                    const typename K::BufferB* bb, ggml_bf16_t* out, int out_ld) {
  const bool act32 = iq_gemv_act32() != 0;
  switch (m) {
    case 1:
      iq_gemv_impl<1, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 2:
      iq_gemv_impl<2, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 3:
      iq_gemv_impl<3, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 4:
      iq_gemv_impl<4, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 5:
      iq_gemv_impl<5, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 6:
      iq_gemv_impl<6, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 7:
      iq_gemv_impl<7, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 8:
      iq_gemv_impl<8, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    default:
      throw std::runtime_error("iq_gemv: m must be in 1..8");
  }
}

template <typename K>
inline void iq_gemv_f32(int m, int n_start, int n_end, int k, const int8_t* act_qs, const float* act_d,
                        int act_d_stride, const typename K::BufferB* bb, float* out, int out_ld) {
  const bool act32 = iq_gemv_act32() != 0;
  switch (m) {
    case 1:
      iq_gemv_impl_f32<1, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 2:
      iq_gemv_impl_f32<2, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 3:
      iq_gemv_impl_f32<3, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 4:
      iq_gemv_impl_f32<4, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 5:
      iq_gemv_impl_f32<5, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 6:
      iq_gemv_impl_f32<6, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 7:
      iq_gemv_impl_f32<7, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    case 8:
      iq_gemv_impl_f32<8, K>(n_start, n_end, k, act_qs, act_d, act_d_stride, act32, bb, out, out_ld);
      break;
    default:
      throw std::runtime_error("iq_gemv_f32: m must be in 1..8");
  }
}

}  // namespace amx

#endif  // AMX_IQ_GEMV_HPP
