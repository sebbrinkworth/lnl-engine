/* Fast per-output-channel quantization + signed-H64 helpers for LFM3-VL-2B packs.
 * Mirrors engine/src/kg.rs and nemotron-npu repack_nemotron_npu.rs exactly:
 *   - I8: scale = amax/127; code = clamp(roundf(w/scale), -127, 127)  (round half away)
 *   - I4 default: scale = amax/7.5; code = clamp(roundf((w + 8s)/s), 0, 15) - 8
 *   - I4 MSE: 21 alpha candidates (0.40 + 0.03*step), round-to-nearest-even,
 *     closed-form LS scale s_opt = sum(w*q)/sum(q*q), pick min squared error,
 *     final codes at best scale (round-to-nearest-even).
 *   - H64s forward:  v -> FWHT64(v * signs) / 8 per 64-element block
 *     H64s inverse:  v -> signs * FWHT64(v) / 8
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <omp.h>

static inline float amax_f32(const float* w, int cols) {
    float am = 0.0f;
    for (int k = 0; k < cols; ++k) {
        float a = fabsf(w[k]);
        if (a > am) am = a;
    }
    return am;
}

static inline void put_i4(uint8_t* dst, int k, int code) {
    uint8_t nib = (uint8_t)(code & 0xF);
    int off = k >> 1;
    if ((k & 1) == 0) dst[off] |= nib;
    else dst[off] |= (uint8_t)(nib << 4);
}

void quant_i8_rows(const float* w, int rows, int cols, uint8_t* codes,
                   int stride, float* scales) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + (size_t)r * cols;
        uint8_t* dst = codes + (size_t)r * stride;
        memset(dst, 0, (size_t)stride);
        float am = amax_f32(wr, cols);
        float s = (am == 0.0f) ? 1.0f : (am / 127.0f);
        float inv = 1.0f / s;
        for (int k = 0; k < cols; ++k) {
            float v = wr[k] / s;
            float qf = roundf(v);
            if (qf < -127.0f) qf = -127.0f;
            if (qf > 127.0f) qf = 127.0f;
            dst[k] = (uint8_t)((int8_t)qf);
        }
        (void)inv;
        scales[r] = s;
    }
}

void quant_i4_default_rows(const float* w, int rows, int cols, uint8_t* codes,
                           int stride, float* scales) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + (size_t)r * cols;
        uint8_t* dst = codes + (size_t)r * stride;
        memset(dst, 0, (size_t)stride);
        float am = amax_f32(wr, cols);
        float s = (am == 0.0f) ? 1.0f : (am / 7.5f);
        float eight_s = 8.0f * s;
        for (int k = 0; k < cols; ++k) {
            float qf = roundf((wr[k] + eight_s) / s);
            if (qf < 0.0f) qf = 0.0f;
            if (qf > 15.0f) qf = 15.0f;
            int code = (int)qf - 8;
            put_i4(dst, k, code);
        }
        scales[r] = s;
    }
}

static inline float rnd_even_f32(float x) {
    return nearbyintf(x);
}

void quant_i4_mse_rows(const float* w, int rows, int cols, uint8_t* codes,
                       int stride, float* scales) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* wr = w + (size_t)r * cols;
        uint8_t* dst = codes + (size_t)r * stride;
        memset(dst, 0, (size_t)stride);
        float am = amax_f32(wr, cols);
        float best_s = (am == 0.0f) ? 1.0f : (am / 7.5f);
        double best_err = DBL_MAX;
        if (am > 0.0f) {
            for (int step = 0; step <= 20; ++step) {
                float alpha = 0.40f + 0.03f * (float)step;
                float s0 = alpha * am / 7.5f;
                if (s0 <= 0.0f) continue;
                float inv_s0 = 1.0f / s0;
                double wq_sum = 0.0, qq_sum = 0.0;
                for (int k = 0; k < cols; ++k) {
                    float wv = wr[k];
                    float qf = rnd_even_f32(wv * inv_s0 + 8.0f);
                    if (qf < 0.0f) qf = 0.0f;
                    if (qf > 15.0f) qf = 15.0f;
                    float q = qf - 8.0f;
                    wq_sum += (double)wv * (double)q;
                    qq_sum += (double)(q * q);
                }
                if (qq_sum <= 0.0) continue;
                float s_opt = (float)(wq_sum / qq_sum);
                if (s_opt <= 0.0f) continue;
                float inv_opt = 1.0f / s_opt;
                double err = 0.0;
                for (int k = 0; k < cols; ++k) {
                    float wv = wr[k];
                    float qf = rnd_even_f32(wv * inv_opt + 8.0f);
                    if (qf < 0.0f) qf = 0.0f;
                    if (qf > 15.0f) qf = 15.0f;
                    float q = qf - 8.0f;
                    double d = (double)wv - (double)q * (double)s_opt;
                    err += d * d;
                }
                if (err < best_err) {
                    best_err = err;
                    best_s = s_opt;
                }
            }
        }
        float inv = 1.0f / best_s;
        for (int k = 0; k < cols; ++k) {
            float qf = rnd_even_f32(wr[k] * inv + 8.0f);
            if (qf < 0.0f) qf = 0.0f;
            if (qf > 15.0f) qf = 15.0f;
            int code = (int)qf - 8;
            put_i4(dst, k, code);
        }
        scales[r] = best_s;
    }
}

static inline void fwht64_inplace(float* v) {
    /* Standard in-order FWHT butterfly over 64 elements (f32). */
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

void h64_forward_rows(float* w, int rows, int cols, const float* signs) {
    int nblk = cols / 64;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        float* wr = w + (size_t)r * cols;
        for (int b = 0; b < nblk; ++b) {
            float* v = wr + (size_t)b * 64;
            const float* sg = signs + (size_t)b * 64;
            float tmp[64];
            for (int j = 0; j < 64; ++j) tmp[j] = v[j] * sg[j];
            fwht64_inplace(tmp);
            for (int j = 0; j < 64; ++j) v[j] = tmp[j] * 0.125f;
        }
    }
}

void h64_inverse_rows(float* w, int rows, int cols, const float* signs) {
    int nblk = cols / 64;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        float* wr = w + (size_t)r * cols;
        for (int b = 0; b < nblk; ++b) {
            float* v = wr + (size_t)b * 64;
            const float* sg = signs + (size_t)b * 64;
            float tmp[64];
            for (int j = 0; j < 64; ++j) tmp[j] = v[j];
            fwht64_inplace(tmp);
            for (int j = 0; j < 64; ++j) v[j] = tmp[j] * 0.125f * sg[j];
        }
    }
}

/* Compute exact per-row max abs of a chunk (f32) for test/verify. */
void row_amax(const float* w, int rows, int cols, float* out) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) out[r] = amax_f32(w + (size_t)r * cols, cols);
}
