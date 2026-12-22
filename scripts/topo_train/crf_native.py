# SPDX-License-Identifier: AGPL-3.0-or-later
"""On-demand compiled C99+OpenMP sparse-transition CRF Forward-Backward, Viterbi, and Marginals kernel.

Eliminates per-timestep PyTorch dispatcher overhead and exploits the ~97% sparsity of the
expanded 23-state semi-Markov CRF transition graph (`E = 41`, ~53 legal edges vs 1,681 dense).
Produces fp32-equivalent outputs (`< 1e-5` max abs diff) vs the `@torch.jit.script` reference
with deterministic batch-order reductions and automatic fallback when `gcc` is unavailable.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CRF_NEG_INF (-1.0e30f)

static inline float clamp_max_f(float x, float hi) {
    return x > hi ? hi : x;
}

static inline float clamp_min_f(float x, float lo) {
    return x < lo ? lo : x;
}

static void build_sparse_csr(
    int S,
    const uint8_t* trans_allowed,
    int* in_off,
    int* in_src,
    int* out_off,
    int* out_dst
) {
    int pos = 0;
    for (int v = 0; v < S; ++v) {
        in_off[v] = pos;
        for (int u = 0; u < S; ++u) {
            if (trans_allowed[u * S + v]) {
                in_src[pos++] = u;
            }
        }
    }
    in_off[S] = pos;

    pos = 0;
    for (int u = 0; u < S; ++u) {
        out_off[u] = pos;
        for (int v = 0; v < S; ++v) {
            if (trans_allowed[u * S + v]) {
                out_dst[pos++] = v;
            }
        }
    }
    out_off[S] = pos;
}

void crf_forward_dp_c(
    int T,
    int B,
    int S,
    int n_threads,
    const float* emit_t,        /* [T, B, S] */
    const float* start_s,       /* [S] */
    const float* end_s,         /* [S] */
    const float* trans_s,       /* [S, S] */
    const int64_t* lengths,     /* [B] */
    const uint8_t* allowed_t,   /* [T, B, S] */
    const uint8_t* start_al,    /* [S] */
    const uint8_t* end_al,      /* [S] */
    const uint8_t* trans_al,    /* [S, S] */
    float* log_z_out,           /* [B] */
    uint8_t* end_any_out,       /* [B] */
    float* alpha_out,           /* [T, B, S] */
    uint8_t* alpha_valid_out    /* [T, B, S] */
) {
    int* in_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* in_src = (int*)malloc((size_t)(S * S) * sizeof(int));
    int* out_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* out_dst = (int*)malloc((size_t)(S * S) * sizeof(int));
    build_sparse_csr(S, trans_al, in_off, in_src, out_off, out_dst);

    const size_t stride_t = (size_t)B * (size_t)S;
    int threads = n_threads > 0 ? n_threads : 1;
    if (threads > B) threads = B;

    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int b = 0; b < B; ++b) {
        int L = (int)lengths[b];
        if (L <= 0 || L > T) {
            log_z_out[b] = 0.0f;
            end_any_out[b] = 0;
            continue;
        }
        /* t = 0 */
        const float* e0 = emit_t + (size_t)b * (size_t)S;
        const uint8_t* al0 = allowed_t + (size_t)b * (size_t)S;
        float* a0 = alpha_out + (size_t)b * (size_t)S;
        uint8_t* av0 = alpha_valid_out + (size_t)b * (size_t)S;
        for (int s = 0; s < S; ++s) {
            uint8_t ok = (start_al[s] && al0[s]) ? 1 : 0;
            av0[s] = ok;
            a0[s] = ok ? (start_s[s] + e0[s]) : 0.0f;
        }

        /* t = 1..L-1 */
        for (int t = 1; t < L; ++t) {
            const float* prev_a = alpha_out + (size_t)(t - 1) * stride_t + (size_t)b * (size_t)S;
            const uint8_t* prev_v = alpha_valid_out + (size_t)(t - 1) * stride_t + (size_t)b * (size_t)S;
            const float* et = emit_t + (size_t)t * stride_t + (size_t)b * (size_t)S;
            const uint8_t* alt = allowed_t + (size_t)t * stride_t + (size_t)b * (size_t)S;
            float* cur_a = alpha_out + (size_t)t * stride_t + (size_t)b * (size_t)S;
            uint8_t* cur_v = alpha_valid_out + (size_t)t * stride_t + (size_t)b * (size_t)S;

            for (int v = 0; v < S; ++v) {
                if (!alt[v]) {
                    cur_v[v] = 0;
                    cur_a[v] = 0.0f;
                    continue;
                }
                int k0 = in_off[v];
                int k1 = in_off[v + 1];
                float m = CRF_NEG_INF;
                int any_v = 0;
                for (int k = k0; k < k1; ++k) {
                    int u = in_src[k];
                    if (prev_v[u]) {
                        float sc = prev_a[u] + trans_s[u * S + v];
                        if (!any_v || sc > m) {
                            m = sc;
                            any_v = 1;
                        }
                    }
                }
                if (!any_v) {
                    cur_v[v] = 0;
                    cur_a[v] = 0.0f;
                    continue;
                }
                float sum_e = 0.0f;
                for (int k = k0; k < k1; ++k) {
                    int u = in_src[k];
                    if (prev_v[u]) {
                        float sc = prev_a[u] + trans_s[u * S + v];
                        sum_e += expf(sc - m);
                    }
                }
                cur_v[v] = 1;
                cur_a[v] = et[v] + m + logf(clamp_min_f(sum_e, 1.0e-38f));
            }
        }

        /* End partition at t = L - 1 */
        const float* last_a = alpha_out + (size_t)(L - 1) * stride_t + (size_t)b * (size_t)S;
        const uint8_t* last_v = alpha_valid_out + (size_t)(L - 1) * stride_t + (size_t)b * (size_t)S;
        float m = CRF_NEG_INF;
        int any_end = 0;
        for (int s = 0; s < S; ++s) {
            if (last_v[s] && end_al[s]) {
                float sc = last_a[s] + end_s[s];
                if (!any_end || sc > m) {
                    m = sc;
                    any_end = 1;
                }
            }
        }
        if (!any_end) {
            log_z_out[b] = 0.0f;
            end_any_out[b] = 0;
        } else {
            float sum_e = 0.0f;
            for (int s = 0; s < S; ++s) {
                if (last_v[s] && end_al[s]) {
                    sum_e += expf((last_a[s] + end_s[s]) - m);
                }
            }
            log_z_out[b] = m + logf(clamp_min_f(sum_e, 1.0e-38f));
            end_any_out[b] = 1;
        }
    }

    free(in_off);
    free(in_src);
    free(out_off);
    free(out_dst);
}

void crf_backward_dp_c(
    int T,
    int B,
    int S,
    int n_threads,
    const float* grad_log_z,    /* [B] */
    const float* emit_t,        /* [T, B, S] */
    const float* end_s,         /* [S] */
    const float* trans_s,       /* [S, S] */
    const int64_t* lengths,     /* [B] */
    const uint8_t* allowed_t,   /* [T, B, S] */
    const uint8_t* end_al,      /* [S] */
    const uint8_t* trans_al,    /* [S, S] */
    const float* log_z,         /* [B] */
    const float* alpha,         /* [T, B, S] */
    const uint8_t* alpha_valid, /* [T, B, S] */
    float* grad_emit_out,       /* [T, B, S] (pre-zeroed) */
    float* grad_start_out,      /* [S] (pre-zeroed) */
    float* grad_end_out,        /* [S] (pre-zeroed) */
    float* grad_trans_out       /* [S, S] (pre-zeroed) */
) {
    int* in_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* in_src = (int*)malloc((size_t)(S * S) * sizeof(int));
    int* out_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* out_dst = (int*)malloc((size_t)(S * S) * sizeof(int));
    build_sparse_csr(S, trans_al, in_off, in_src, out_off, out_dst);

    /* Per-sequence accumulators for 100% deterministic batch-order reduction across OpenMP threads. */
    float* gt_per_b = (float*)calloc((size_t)B * (size_t)S * (size_t)S, sizeof(float));
    float* gs_per_b = (float*)calloc((size_t)B * (size_t)S, sizeof(float));
    float* ge_per_b = (float*)calloc((size_t)B * (size_t)S, sizeof(float));

    const size_t stride_t = (size_t)B * (size_t)S;
    int threads = n_threads > 0 ? n_threads : 1;
    if (threads > B) threads = B;

    #pragma omp parallel num_threads(threads)
    {
        float* beta_next = (float*)malloc((size_t)S * sizeof(float));
        uint8_t* beta_next_v = (uint8_t*)malloc((size_t)S * sizeof(uint8_t));
        float* beta_cur = (float*)malloc((size_t)S * sizeof(float));
        uint8_t* beta_cur_v = (uint8_t*)malloc((size_t)S * sizeof(uint8_t));
        float* emit_plus_beta = (float*)malloc((size_t)S * sizeof(float));

        #pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < B; ++b) {
            int L = (int)lengths[b];
            if (L <= 0 || L > T) {
                continue;
            }
            const float lz = log_z[b];
            const float gz = grad_log_z[b];
            float* gt_b = gt_per_b + (size_t)b * (size_t)S * (size_t)S;
            float* gs_b = gs_per_b + (size_t)b * (size_t)S;
            float* ge_b = ge_per_b + (size_t)b * (size_t)S;

            /* t = L - 1 */
            {
                int t = L - 1;
                const uint8_t* alt = allowed_t + (size_t)t * stride_t + (size_t)b * (size_t)S;
                const float* at = alpha + (size_t)t * stride_t + (size_t)b * (size_t)S;
                const uint8_t* avt = alpha_valid + (size_t)t * stride_t + (size_t)b * (size_t)S;
                float* get = grad_emit_out + (size_t)t * stride_t + (size_t)b * (size_t)S;

                for (int s = 0; s < S; ++s) {
                    uint8_t ev = (end_al[s] && alt[s]) ? 1 : 0;
                    beta_cur_v[s] = ev;
                    beta_cur[s] = ev ? end_s[s] : 0.0f;
                    if (avt[s] && ev) {
                        float lp = clamp_max_f(at[s] + beta_cur[s] - lz, 20.0f);
                        float wp = expf(lp) * gz;
                        get[s] = wp;
                        ge_b[s] = wp;
                        if (t == 0) {
                            gs_b[s] = wp;
                        }
                    } else {
                        get[s] = 0.0f;
                    }
                }
                memcpy(beta_next, beta_cur, (size_t)S * sizeof(float));
                memcpy(beta_next_v, beta_cur_v, (size_t)S * sizeof(uint8_t));
            }

            /* t = L - 2 down to 0 */
            for (int t = L - 2; t >= 0; --t) {
                const float* et_next = emit_t + (size_t)(t + 1) * stride_t + (size_t)b * (size_t)S;
                const uint8_t* alt = allowed_t + (size_t)t * stride_t + (size_t)b * (size_t)S;
                const float* at = alpha + (size_t)t * stride_t + (size_t)b * (size_t)S;
                const uint8_t* avt = alpha_valid + (size_t)t * stride_t + (size_t)b * (size_t)S;
                float* get = grad_emit_out + (size_t)t * stride_t + (size_t)b * (size_t)S;

                for (int v = 0; v < S; ++v) {
                    emit_plus_beta[v] = et_next[v] + beta_next[v];
                }

                for (int u = 0; u < S; ++u) {
                    int k0 = out_off[u];
                    int k1 = out_off[u + 1];

                    /* Edge gradient accumulation (depends on alpha_valid[t, u] & beta_next_v[v]) */
                    if (avt[u]) {
                        const float au_minus_lz = at[u] - lz;
                        for (int k = k0; k < k1; ++k) {
                            int v = out_dst[k];
                            if (beta_next_v[v]) {
                                float lp = clamp_max_f(au_minus_lz + trans_s[u * S + v] + emit_plus_beta[v], 20.0f);
                                gt_b[u * S + v] += expf(lp) * gz;
                            }
                        }
                    }

                    /* Beta recursion (requires allowed_t[t, u]) */
                    if (!alt[u]) {
                        beta_cur_v[u] = 0;
                        beta_cur[u] = 0.0f;
                        get[u] = 0.0f;
                        continue;
                    }
                    float m = CRF_NEG_INF;
                    int any_v = 0;
                    for (int k = k0; k < k1; ++k) {
                        int v = out_dst[k];
                        if (beta_next_v[v]) {
                            float sc = trans_s[u * S + v] + emit_plus_beta[v];
                            if (!any_v || sc > m) {
                                m = sc;
                                any_v = 1;
                            }
                        }
                    }
                    if (!any_v) {
                        beta_cur_v[u] = 0;
                        beta_cur[u] = 0.0f;
                        get[u] = 0.0f;
                        continue;
                    }
                    float sum_e = 0.0f;
                    for (int k = k0; k < k1; ++k) {
                        int v = out_dst[k];
                        if (beta_next_v[v]) {
                            float sc = trans_s[u * S + v] + emit_plus_beta[v];
                            sum_e += expf(sc - m);
                        }
                    }
                    beta_cur_v[u] = 1;
                    beta_cur[u] = m + logf(clamp_min_f(sum_e, 1.0e-38f));

                    if (avt[u]) {
                        float lp = clamp_max_f(at[u] + beta_cur[u] - lz, 20.0f);
                        float wp = expf(lp) * gz;
                        get[u] = wp;
                        if (t == 0) {
                            gs_b[u] = wp;
                        }
                    } else {
                        get[u] = 0.0f;
                    }
                }
                memcpy(beta_next, beta_cur, (size_t)S * sizeof(float));
                memcpy(beta_next_v, beta_cur_v, (size_t)S * sizeof(uint8_t));
            }
        }

        free(beta_next);
        free(beta_next_v);
        free(beta_cur);
        free(beta_cur_v);
        free(emit_plus_beta);
    }

    for (int b = 0; b < B; ++b) {
        const float* gt_b = gt_per_b + (size_t)b * (size_t)S * (size_t)S;
        const float* gs_b = gs_per_b + (size_t)b * (size_t)S;
        const float* ge_b = ge_per_b + (size_t)b * (size_t)S;
        for (int i = 0; i < S * S; ++i) grad_trans_out[i] += gt_b[i];
        for (int s = 0; s < S; ++s) {
            grad_start_out[s] += gs_b[s];
            grad_end_out[s] += ge_b[s];
        }
    }

    free(gt_per_b);
    free(gs_per_b);
    free(ge_per_b);
    free(in_off);
    free(in_src);
    free(out_off);
    free(out_dst);
}

void crf_viterbi_dp_c(
    int T,
    int B,
    int S,
    int n_threads,
    const float* emit_t,        /* [T, B, S] */
    const float* start_s,       /* [S] */
    const float* end_s,         /* [S] */
    const float* trans_s,       /* [S, S] */
    const int64_t* lengths,     /* [B] */
    const uint8_t* start_al,    /* [S] */
    const uint8_t* end_al,      /* [S] */
    const uint8_t* trans_al,    /* [S, S] */
    int64_t* best_last_out,     /* [B] */
    uint8_t* valid_end_out,     /* [B] */
    int64_t* backpointers_out   /* [T, B, S] */
) {
    int* in_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* in_src = (int*)malloc((size_t)(S * S) * sizeof(int));
    int* out_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* out_dst = (int*)malloc((size_t)(S * S) * sizeof(int));
    build_sparse_csr(S, trans_al, in_off, in_src, out_off, out_dst);

    const size_t stride_t = (size_t)B * (size_t)S;
    int threads = n_threads > 0 ? n_threads : 1;
    if (threads > B) threads = B;

    #pragma omp parallel num_threads(threads)
    {
        float* score = (float*)malloc((size_t)S * sizeof(float));
        uint8_t* valid = (uint8_t*)malloc((size_t)S * sizeof(uint8_t));
        float* next_score = (float*)malloc((size_t)S * sizeof(float));
        uint8_t* next_valid = (uint8_t*)malloc((size_t)S * sizeof(uint8_t));

        #pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < B; ++b) {
            int L = (int)lengths[b];
            if (L <= 0 || L > T) {
                best_last_out[b] = 0;
                valid_end_out[b] = 0;
                continue;
            }
            const float* e0 = emit_t + (size_t)b * (size_t)S;
            for (int s = 0; s < S; ++s) {
                valid[s] = start_al[s] ? 1 : 0;
                score[s] = valid[s] ? (start_s[s] + e0[s]) : CRF_NEG_INF;
            }
            for (int t = 1; t < L; ++t) {
                const float* et = emit_t + (size_t)t * stride_t + (size_t)b * (size_t)S;
                int64_t* bpt = backpointers_out + (size_t)t * stride_t + (size_t)b * (size_t)S;
                for (int v = 0; v < S; ++v) {
                    int k0 = in_off[v];
                    int k1 = in_off[v + 1];
                    float best_sc = CRF_NEG_INF;
                    int best_u = 0;
                    int any_v = 0;
                    for (int k = k0; k < k1; ++k) {
                        int u = in_src[k];
                        if (valid[u]) {
                            float sc = score[u] + trans_s[u * S + v] + et[v];
                            if (!any_v || sc > best_sc) {
                                best_sc = sc;
                                best_u = u;
                                any_v = 1;
                            }
                        }
                    }
                    next_valid[v] = (uint8_t)any_v;
                    next_score[v] = any_v ? best_sc : CRF_NEG_INF;
                    bpt[v] = (int64_t)best_u;
                }
                memcpy(score, next_score, (size_t)S * sizeof(float));
                memcpy(valid, next_valid, (size_t)S * sizeof(uint8_t));
            }
            float best_f = CRF_NEG_INF;
            int best_s = 0;
            int any_e = 0;
            for (int s = 0; s < S; ++s) {
                if (valid[s] && end_al[s]) {
                    float sc = score[s] + end_s[s];
                    if (!any_e || sc > best_f) {
                        best_f = sc;
                        best_s = s;
                        any_e = 1;
                    }
                }
            }
            best_last_out[b] = (int64_t)best_s;
            valid_end_out[b] = (uint8_t)any_e;
        }

        free(score);
        free(valid);
        free(next_score);
        free(next_valid);
    }

    free(in_off);
    free(in_src);
    free(out_off);
    free(out_dst);
}

void crf_marginals_dp_c(
    int T,
    int B,
    int S,
    int n_threads,
    const float* emit_t,        /* [T, B, S] */
    const float* start_s,       /* [S] */
    const float* end_s,         /* [S] */
    const float* trans_s,       /* [S, S] */
    const int64_t* lengths,     /* [B] */
    const uint8_t* start_al,    /* [S] */
    const uint8_t* end_al,      /* [S] */
    const uint8_t* trans_al,    /* [S, S] */
    float* post_bts_out,        /* [B, T, S] (pre-zeroed) */
    float* log_z_out,           /* [B] */
    uint8_t* end_any_out        /* [B] */
) {
    int* in_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* in_src = (int*)malloc((size_t)(S * S) * sizeof(int));
    int* out_off = (int*)malloc((size_t)(S + 1) * sizeof(int));
    int* out_dst = (int*)malloc((size_t)(S * S) * sizeof(int));
    build_sparse_csr(S, trans_al, in_off, in_src, out_off, out_dst);

    const size_t stride_t = (size_t)B * (size_t)S;
    int threads = n_threads > 0 ? n_threads : 1;
    if (threads > B) threads = B;

    #pragma omp parallel num_threads(threads)
    {
        float* alpha = (float*)malloc((size_t)T * (size_t)S * sizeof(float));
        uint8_t* alpha_v = (uint8_t*)malloc((size_t)T * (size_t)S * sizeof(uint8_t));
        float* beta_next = (float*)malloc((size_t)S * sizeof(float));
        uint8_t* beta_next_v = (uint8_t*)malloc((size_t)S * sizeof(uint8_t));
        float* beta_cur = (float*)malloc((size_t)S * sizeof(float));
        uint8_t* beta_cur_v = (uint8_t*)malloc((size_t)S * sizeof(uint8_t));
        float* epb = (float*)malloc((size_t)S * sizeof(float));
        float* joint = (float*)malloc((size_t)S * sizeof(float));

        #pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < B; ++b) {
            int L = (int)lengths[b];
            if (L <= 0 || L > T) {
                log_z_out[b] = 0.0f;
                end_any_out[b] = 0;
                continue;
            }
            const float* e0 = emit_t + (size_t)b * (size_t)S;
            for (int s = 0; s < S; ++s) {
                alpha_v[s] = start_al[s] ? 1 : 0;
                alpha[s] = alpha_v[s] ? (start_s[s] + e0[s]) : 0.0f;
            }
            for (int t = 1; t < L; ++t) {
                const float* pa = alpha + (size_t)(t - 1) * (size_t)S;
                const uint8_t* pv = alpha_v + (size_t)(t - 1) * (size_t)S;
                const float* et = emit_t + (size_t)t * stride_t + (size_t)b * (size_t)S;
                float* ca = alpha + (size_t)t * (size_t)S;
                uint8_t* cv = alpha_v + (size_t)t * (size_t)S;
                for (int v = 0; v < S; ++v) {
                    int k0 = in_off[v];
                    int k1 = in_off[v + 1];
                    float m = CRF_NEG_INF;
                    int any_v = 0;
                    for (int k = k0; k < k1; ++k) {
                        int u = in_src[k];
                        if (pv[u]) {
                            float sc = pa[u] + trans_s[u * S + v];
                            if (!any_v || sc > m) {
                                m = sc;
                                any_v = 1;
                            }
                        }
                    }
                    if (!any_v) {
                        cv[v] = 0;
                        ca[v] = 0.0f;
                        continue;
                    }
                    float sum_e = 0.0f;
                    for (int k = k0; k < k1; ++k) {
                        int u = in_src[k];
                        if (pv[u]) {
                            sum_e += expf((pa[u] + trans_s[u * S + v]) - m);
                        }
                    }
                    cv[v] = 1;
                    ca[v] = et[v] + m + logf(clamp_min_f(sum_e, 1.0e-38f));
                }
            }
            const float* la = alpha + (size_t)(L - 1) * (size_t)S;
            const uint8_t* lv = alpha_v + (size_t)(L - 1) * (size_t)S;
            float m_end = CRF_NEG_INF;
            int any_end = 0;
            for (int s = 0; s < S; ++s) {
                if (lv[s] && end_al[s]) {
                    float sc = la[s] + end_s[s];
                    if (!any_end || sc > m_end) {
                        m_end = sc;
                        any_end = 1;
                    }
                }
            }
            if (!any_end) {
                log_z_out[b] = 0.0f;
                end_any_out[b] = 0;
                continue;
            }
            float sum_end = 0.0f;
            for (int s = 0; s < S; ++s) {
                if (lv[s] && end_al[s]) {
                    sum_end += expf((la[s] + end_s[s]) - m_end);
                }
            }
            log_z_out[b] = m_end + logf(clamp_min_f(sum_end, 1.0e-38f));
            end_any_out[b] = 1;

            /* Backward pass + row-normalized marginal posteriors */
            for (int t = L - 1; t >= 0; --t) {
                if (t == L - 1) {
                    for (int s = 0; s < S; ++s) {
                        beta_cur_v[s] = end_al[s] ? 1 : 0;
                        beta_cur[s] = beta_cur_v[s] ? end_s[s] : 0.0f;
                    }
                } else {
                    const float* et_next = emit_t + (size_t)(t + 1) * stride_t + (size_t)b * (size_t)S;
                    for (int v = 0; v < S; ++v) epb[v] = et_next[v] + beta_next[v];
                    for (int u = 0; u < S; ++u) {
                        int k0 = out_off[u];
                        int k1 = out_off[u + 1];
                        float m = CRF_NEG_INF;
                        int any_v = 0;
                        for (int k = k0; k < k1; ++k) {
                            int v = out_dst[k];
                            if (beta_next_v[v]) {
                                float sc = trans_s[u * S + v] + epb[v];
                                if (!any_v || sc > m) {
                                    m = sc;
                                    any_v = 1;
                                }
                            }
                        }
                        if (!any_v) {
                            beta_cur_v[u] = 0;
                            beta_cur[u] = 0.0f;
                            continue;
                        }
                        float sum_e = 0.0f;
                        for (int k = k0; k < k1; ++k) {
                            int v = out_dst[k];
                            if (beta_next_v[v]) {
                                sum_e += expf((trans_s[u * S + v] + epb[v]) - m);
                            }
                        }
                        beta_cur_v[u] = 1;
                        beta_cur[u] = m + logf(clamp_min_f(sum_e, 1.0e-38f));
                    }
                }

                const float* at = alpha + (size_t)t * (size_t)S;
                const uint8_t* avt = alpha_v + (size_t)t * (size_t)S;
                float* pout = post_bts_out + ((size_t)b * (size_t)T + (size_t)t) * (size_t)S;
                float rmax = CRF_NEG_INF;
                int any_r = 0;
                for (int s = 0; s < S; ++s) {
                    if (avt[s] && beta_cur_v[s]) {
                        float j = at[s] + beta_cur[s];
                        joint[s] = j;
                        if (!any_r || j > rmax) {
                            rmax = j;
                            any_r = 1;
                        }
                    }
                }
                if (any_r) {
                    float wsum = 0.0f;
                    for (int s = 0; s < S; ++s) {
                        if (avt[s] && beta_cur_v[s]) {
                            float w = expf(joint[s] - rmax);
                            pout[s] = w;
                            wsum += w;
                        } else {
                            pout[s] = 0.0f;
                        }
                    }
                    float inv_w = 1.0f / clamp_min_f(wsum, 1.0e-38f);
                    for (int s = 0; s < S; ++s) {
                        pout[s] *= inv_w;
                    }
                }
                memcpy(beta_next, beta_cur, (size_t)S * sizeof(float));
                memcpy(beta_next_v, beta_cur_v, (size_t)S * sizeof(uint8_t));
            }
        }

        free(alpha);
        free(alpha_v);
        free(beta_next);
        free(beta_next_v);
        free(beta_cur);
        free(beta_cur_v);
        free(epb);
        free(joint);
    }

    free(in_off);
    free(in_src);
    free(out_off);
    free(out_dst);
}
"""

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_LOAD_ATTEMPTED: bool = False


def _default_cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cand = base / "pvault_topo_crf"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    except OSError:
        return Path("/tmp/pvault_topo_crf")


def _load_native_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_LOAD_ATTEMPTED
    if _LIB_LOAD_ATTEMPTED:
        return _LIB_CACHE
    _LIB_LOAD_ATTEMPTED = True
    if os.environ.get("PVAULT_DISABLE_NATIVE_CRF", "").strip() in ("1", "true", "TRUE"):
        return None
    gcc = shutil.which("gcc")
    if gcc is None:
        return None

    digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache_dir = _default_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libpvault_crf_dp_{digest}.so"
        if not so_path.is_file():
            pid = os.getpid()
            tmp_c = cache_dir / f".tmp_crf_dp_{digest}.{pid}.c"
            tmp_so = cache_dir / f".tmp_crf_dp_{digest}.{pid}.so"
            try:
                tmp_c.write_text(_C_SOURCE, encoding="utf-8")
                cmd = [
                    gcc,
                    "-O3",
                    "-march=native",
                    "-fopenmp",
                    "-shared",
                    "-fPIC",
                    "-std=c99",
                    str(tmp_c),
                    "-o",
                    str(tmp_so),
                    "-lm",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    print(
                        f"[topo_train.crf_native] gcc build failed (falling back to TorchScript): {proc.stderr.strip()}",
                        file=sys.stderr,
                        flush=True,
                    )
                    tmp_so.unlink(missing_ok=True)
                    return None
                os.replace(tmp_so, so_path)
            finally:
                tmp_c.unlink(missing_ok=True)
                tmp_so.unlink(missing_ok=True)

        lib = ctypes.CDLL(str(so_path))
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_int = ctypes.c_int

        lib.crf_forward_dp_c.argtypes = [
            c_int, c_int, c_int, c_int,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_i64_p,
            c_u8_p, c_u8_p, c_u8_p, c_u8_p,
            c_f32_p, c_u8_p, c_f32_p, c_u8_p,
        ]
        lib.crf_forward_dp_c.restype = None

        lib.crf_backward_dp_c.argtypes = [
            c_int, c_int, c_int, c_int,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_i64_p,
            c_u8_p, c_u8_p, c_u8_p,
            c_f32_p, c_f32_p, c_u8_p,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ]
        lib.crf_backward_dp_c.restype = None

        lib.crf_viterbi_dp_c.argtypes = [
            c_int, c_int, c_int, c_int,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_i64_p,
            c_u8_p, c_u8_p, c_u8_p,
            c_i64_p, c_u8_p, c_i64_p,
        ]
        lib.crf_viterbi_dp_c.restype = None

        lib.crf_marginals_dp_c.argtypes = [
            c_int, c_int, c_int, c_int,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_i64_p,
            c_u8_p, c_u8_p, c_u8_p,
            c_f32_p, c_f32_p, c_u8_p,
        ]
        lib.crf_marginals_dp_c.restype = None

        _LIB_CACHE = lib
        return lib
    except Exception as err:
        print(
            f"[topo_train.crf_native] Native load skipped (falling back to TorchScript): {err}",
            file=sys.stderr,
            flush=True,
        )
        return None


def is_native_crf_available() -> bool:
    """Returns True iff the compiled C99+OpenMP sparse CRF shared library is loaded."""
    return _load_native_lib() is not None


def _f32_ptr(arr: np.ndarray[tuple[int, ...], np.dtype[np.float32]]) -> object:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _u8_ptr(arr: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]) -> object:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _i64_ptr(arr: np.ndarray[tuple[int, ...], np.dtype[np.int64]]) -> object:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def crf_forward_dp_native(
    emit_t: Tensor,
    start_s: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    allowed_t: Tensor,
    start_allowed: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Runs sparse C99+OpenMP forward DP on CPU tensors, or returns None to fall back."""
    if emit_t.device.type != "cpu":
        return None
    lib = _load_native_lib()
    if lib is None:
        return None

    t_max, batch_size, num_states = int(emit_t.shape[0]), int(emit_t.shape[1]), int(emit_t.shape[2])
    n_threads = max(1, int(torch.get_num_threads()))

    emit_np = emit_t.detach().contiguous().numpy()
    start_np = start_s.detach().contiguous().numpy()
    end_np = end_s.detach().contiguous().numpy()
    trans_np = trans_s.detach().contiguous().numpy()
    len_np = lengths.detach().to(torch.int64).contiguous().numpy()
    al_np = allowed_t.detach().to(torch.uint8).contiguous().numpy()
    sal_np = start_allowed.detach().to(torch.uint8).contiguous().numpy()
    eal_np = end_allowed.detach().to(torch.uint8).contiguous().numpy()
    tal_np = trans_allowed.detach().to(torch.uint8).contiguous().numpy()

    log_z = torch.empty((batch_size,), dtype=torch.float32)
    end_any_u8 = torch.empty((batch_size,), dtype=torch.uint8)
    alpha = torch.zeros((t_max, batch_size, num_states), dtype=torch.float32)
    alpha_valid_u8 = torch.zeros((t_max, batch_size, num_states), dtype=torch.uint8)

    lib.crf_forward_dp_c(
        t_max, batch_size, num_states, n_threads,
        _f32_ptr(emit_np), _f32_ptr(start_np), _f32_ptr(end_np), _f32_ptr(trans_np),
        _i64_ptr(len_np), _u8_ptr(al_np), _u8_ptr(sal_np), _u8_ptr(eal_np), _u8_ptr(tal_np),
        _f32_ptr(log_z.numpy()), _u8_ptr(end_any_u8.numpy()),
        _f32_ptr(alpha.numpy()), _u8_ptr(alpha_valid_u8.numpy()),
    )
    return log_z, end_any_u8.ne(0), alpha, alpha_valid_u8.ne(0)


def crf_backward_dp_native(
    grad_log_z: Tensor,
    emit_t: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    allowed_t: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
    log_z: Tensor,
    alpha: Tensor,
    alpha_valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Runs sparse C99+OpenMP backward DP on CPU tensors, or returns None to fall back."""
    if emit_t.device.type != "cpu":
        return None
    lib = _load_native_lib()
    if lib is None:
        return None

    t_max, batch_size, num_states = int(emit_t.shape[0]), int(emit_t.shape[1]), int(emit_t.shape[2])
    n_threads = max(1, int(torch.get_num_threads()))

    gz_np = grad_log_z.detach().to(torch.float32).contiguous().numpy()
    emit_np = emit_t.detach().contiguous().numpy()
    end_np = end_s.detach().contiguous().numpy()
    trans_np = trans_s.detach().contiguous().numpy()
    len_np = lengths.detach().to(torch.int64).contiguous().numpy()
    al_np = allowed_t.detach().to(torch.uint8).contiguous().numpy()
    eal_np = end_allowed.detach().to(torch.uint8).contiguous().numpy()
    tal_np = trans_allowed.detach().to(torch.uint8).contiguous().numpy()
    lz_np = log_z.detach().contiguous().numpy()
    a_np = alpha.detach().contiguous().numpy()
    av_np = alpha_valid.detach().to(torch.uint8).contiguous().numpy()

    grad_emit = torch.zeros((t_max, batch_size, num_states), dtype=torch.float32)
    grad_start = torch.zeros((num_states,), dtype=torch.float32)
    grad_end = torch.zeros((num_states,), dtype=torch.float32)
    grad_trans = torch.zeros((num_states, num_states), dtype=torch.float32)

    lib.crf_backward_dp_c(
        t_max, batch_size, num_states, n_threads,
        _f32_ptr(gz_np), _f32_ptr(emit_np), _f32_ptr(end_np), _f32_ptr(trans_np),
        _i64_ptr(len_np), _u8_ptr(al_np), _u8_ptr(eal_np), _u8_ptr(tal_np),
        _f32_ptr(lz_np), _f32_ptr(a_np), _u8_ptr(av_np),
        _f32_ptr(grad_emit.numpy()), _f32_ptr(grad_start.numpy()),
        _f32_ptr(grad_end.numpy()), _f32_ptr(grad_trans.numpy()),
    )
    return grad_emit, grad_start, grad_end, grad_trans


def crf_viterbi_dp_native(
    emit_t: Tensor,
    start_s: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    start_allowed: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Runs sparse C99+OpenMP Viterbi DP on CPU tensors, or returns None to fall back."""
    if emit_t.device.type != "cpu":
        return None
    lib = _load_native_lib()
    if lib is None:
        return None

    t_max, batch_size, num_states = int(emit_t.shape[0]), int(emit_t.shape[1]), int(emit_t.shape[2])
    n_threads = max(1, int(torch.get_num_threads()))

    emit_np = emit_t.detach().contiguous().numpy()
    start_np = start_s.detach().contiguous().numpy()
    end_np = end_s.detach().contiguous().numpy()
    trans_np = trans_s.detach().contiguous().numpy()
    len_np = lengths.detach().to(torch.int64).contiguous().numpy()
    sal_np = start_allowed.detach().to(torch.uint8).contiguous().numpy()
    eal_np = end_allowed.detach().to(torch.uint8).contiguous().numpy()
    tal_np = trans_allowed.detach().to(torch.uint8).contiguous().numpy()

    best_last = torch.zeros((batch_size,), dtype=torch.int64)
    valid_end_u8 = torch.zeros((batch_size,), dtype=torch.uint8)
    backpointers = torch.zeros((t_max, batch_size, num_states), dtype=torch.int64)

    lib.crf_viterbi_dp_c(
        t_max, batch_size, num_states, n_threads,
        _f32_ptr(emit_np), _f32_ptr(start_np), _f32_ptr(end_np), _f32_ptr(trans_np),
        _i64_ptr(len_np), _u8_ptr(sal_np), _u8_ptr(eal_np), _u8_ptr(tal_np),
        _i64_ptr(best_last.numpy()), _u8_ptr(valid_end_u8.numpy()),
        _i64_ptr(backpointers.numpy()),
    )
    return best_last, valid_end_u8.ne(0), backpointers


def crf_marginals_dp_native(
    emit_t: Tensor,
    start_s: Tensor,
    end_s: Tensor,
    trans_s: Tensor,
    lengths: Tensor,
    start_allowed: Tensor,
    end_allowed: Tensor,
    trans_allowed: Tensor,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Runs sparse C99+OpenMP Forward-Backward marginals on CPU tensors, or returns None to fall back."""
    if emit_t.device.type != "cpu":
        return None
    lib = _load_native_lib()
    if lib is None:
        return None

    t_max, batch_size, num_states = int(emit_t.shape[0]), int(emit_t.shape[1]), int(emit_t.shape[2])
    n_threads = max(1, int(torch.get_num_threads()))

    emit_np = emit_t.detach().contiguous().numpy()
    start_np = start_s.detach().contiguous().numpy()
    end_np = end_s.detach().contiguous().numpy()
    trans_np = trans_s.detach().contiguous().numpy()
    len_np = lengths.detach().to(torch.int64).contiguous().numpy()
    sal_np = start_allowed.detach().to(torch.uint8).contiguous().numpy()
    eal_np = end_allowed.detach().to(torch.uint8).contiguous().numpy()
    tal_np = trans_allowed.detach().to(torch.uint8).contiguous().numpy()

    post_bts = torch.zeros((batch_size, t_max, num_states), dtype=torch.float32)
    log_z = torch.zeros((batch_size,), dtype=torch.float32)
    end_any_u8 = torch.zeros((batch_size,), dtype=torch.uint8)

    lib.crf_marginals_dp_c(
        t_max, batch_size, num_states, n_threads,
        _f32_ptr(emit_np), _f32_ptr(start_np), _f32_ptr(end_np), _f32_ptr(trans_np),
        _i64_ptr(len_np), _u8_ptr(sal_np), _u8_ptr(eal_np), _u8_ptr(tal_np),
        _f32_ptr(post_bts.numpy()), _f32_ptr(log_z.numpy()), _u8_ptr(end_any_u8.numpy()),
    )
    return post_bts, log_z, end_any_u8.ne(0)
