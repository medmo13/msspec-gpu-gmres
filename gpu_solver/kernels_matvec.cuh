#pragma once
// GPU matrix-free operator kernels for MsSpec PED multiple scattering.
// Step 1B: K0 (FP64 reference), K1 (tiled direct Gaunt), K3_v3 (1-thread/channel register-reuse axial).

#include "gmres_common.cuh"

namespace gmres_gpu {

// ---------------------------------------------------------------------------
// Precision conversion & vector arithmetic kernels
// ---------------------------------------------------------------------------
__global__ void copy_f64_to_f32_kernel(size_t count, const double2 *src, float2 *dst) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = make_float2((float)src[i].x, (float)src[i].y);
}

__global__ void copy_f32_to_f64_kernel(size_t count, const float2 *src, double2 *dst) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = make_double2((double)src[i].x, (double)src[i].y);
}

__global__ void scale_copy_f64_kernel(int n, const double2 *src, double2 *dst, double inv_norm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = make_double2(src[i].x * inv_norm, src[i].y * inv_norm);
}

__global__ void r_sub_ax_f64_kernel(size_t count, const double2 *bpre, const double2 *ax, double2 *r) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) r[i] = make_double2(bpre[i].x - ax[i].x, bpre[i].y - ax[i].y);
}

__global__ void scale_copy_f64_to_f32_kernel(int n, const double2 *__restrict__ src, float2 *__restrict__ dst, double inv_norm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    double2 v = src[i];
    dst[i] = make_float2((float)(v.x * inv_norm), (float)(v.y * inv_norm));
  }
}

__global__ void scale_copy_f32_kernel(int n, const float2 *__restrict__ src, float2 *__restrict__ dst, float inv_norm) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float2 v = src[i];
    dst[i] = make_float2(v.x * inv_norm, v.y * inv_norm);
  }
}

__global__ void axpy_scaled_f32_to_f64_kernel(int n, const float2 *__restrict__ src, double2 *__restrict__ dst, double scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float2 sv = src[i];
    double2 dv = dst[i];
    dv.x += scale * (double)sv.x;
    dv.y += scale * (double)sv.y;
    dst[i] = dv;
  }
}

__global__ void add_vec_f32_kernel(int count, const float2 *__restrict__ dh, float2 *__restrict__ h) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    float2 a = h[i];
    float2 b = dh[i];
    h[i] = make_float2(a.x + b.x, a.y + b.y);
  }
}

struct ActiveIdx16 {
  int idx[16];
};

__global__ void pack_active_v_f32_kernel(
    int n, int nact, size_t v_rhs_stride, int j, ActiveIdx16 aidx,
    const float2 *__restrict__ d_V32, float2 *__restrict__ d_PACK32) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int k = blockIdx.y;
  if (k < nact && i < n) {
    int ir = aidx.idx[k];
    d_PACK32[(size_t)k * n + i] = d_V32[(size_t)ir * v_rhs_stride + (size_t)j * n + i];
  }
}

__global__ void vec_norm2_batch_f64_kernel(int n, int nact, const double2 *__restrict__ w, double *__restrict__ norms_out) {
  __shared__ double sm[256];
  int idx = blockIdx.x;
  if (idx >= nact) return;
  const double2 *vec = w + (size_t)idx * n;
  double sum = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    double2 v = vec[i];
    sum += v.x * v.x + v.y * v.y;
  }
  int tid = threadIdx.x;
  sm[tid] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sm[tid] += sm[tid + off];
    __syncthreads();
  }
  if (tid == 0) norms_out[idx] = sqrt(sm[0]);
}

__global__ void vec_norm2_batch_f32_kernel(int n, int nact, const float2 *__restrict__ w, double *__restrict__ norms_out) {
  __shared__ double sm[256];
  int idx = blockIdx.x;
  if (idx >= nact) return;
  const float2 *vec = w + (size_t)idx * n;
  double sum = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float2 v = vec[i];
    double vx = (double)v.x, vy = (double)v.y;
    sum += vx * vx + vy * vy;
  }
  int tid = threadIdx.x;
  sm[tid] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sm[tid] += sm[tid + off];
    __syncthreads();
  }
  if (tid == 0) norms_out[idx] = sqrt(sm[0]);
}

// ---------------------------------------------------------------------------
// Kernel K3_v3: 1-Thread-Per-Channel Register-Reuse Axial Kernel (qmax <= 256)
// Compile-time R_TILE in {1, 2, 3, 4, 5, 6, 7, 8, 10}, USE_TAYLOR, USE_CSR, ADD_IDENTITY.
// Zero stack frame, zero spills, zero runtime LUT loads inside pair loop.
// ---------------------------------------------------------------------------
template <bool ADD_IDENTITY, bool USE_CSR, bool USE_TAYLOR, int R_TILE>
__global__ void k3_axial_reg_f32_kernel(
    int n, int na, int nact, int rhs_off,
    int lmaxmax, int qmax, int d_stride, int g_stride,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_g_off,
    const int *__restrict__ atom_lmax,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const float2 *__restrict__ atom_tl,
    const PairDesc *__restrict__ pairs,
    const float2 *__restrict__ pairs_taylor,
    const int *__restrict__ csr_off,
    const int *__restrict__ csr_col,
    const int *__restrict__ shell_leff,
    const float *__restrict__ d_table,
    const float *__restrict__ dp_table,
    const float2 *__restrict__ g_table,
    const float2 *__restrict__ gp_table,
    const float2 *__restrict__ x_in,
    float2 *__restrict__ y_out,
    int split_j) {
  extern __shared__ char smem_raw[];
  constexpr int R_STRIDE = (R_TILE % 2 == 0) ? (R_TILE + 1) : R_TILE;

  const int k = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int ch = tid;
  const int L1 = lmaxmax + 1;

  const int lmk = atom_lmax[k];
  const int qk = atom_q[k];
  const int kbase = atom_base[k];

  float2 *bufA = (float2 *)smem_raw;
  float2 *bufB = bufA + qmax * R_STRIDE;
  float2 *sm_ephi = bufB + qmax * R_STRIDE;

  const int my_l = (ch < qmax) ? g_ch_l[ch] : 0;
  const int my_m = (ch < qmax) ? g_ch_m[ch] : 0;
  const int my_am = abs(my_m);
  const int my_lm_odd = (ch < qmax) ? ((my_l + my_am) & 1) : 0;
  const int my_l2 = my_l * my_l;
  const int my_dim = 2 * my_l + 1;
  const int my_doff = (ch < qmax) ? g_l_d_off[my_l] : 0;
  const int my_d_row_off = my_doff + (my_m + my_l) * my_dim;
  const int my_d_col_off = my_doff + (my_m + my_l);
  const int my_g_blk_off = (ch < qmax)
      ? (g_m_g_off[my_m + lmaxmax] + (my_l - my_am) * (L1 - my_am) - my_am)
      : 0;

  float2 acc[R_TILE];
  #pragma unroll
  for (int r = 0; r < R_TILE; ++r) {
    acc[r] = make_float2(0.0f, 0.0f);
  }

  int p_start = 0, p_end = 0;
  if (USE_CSR) {
    int c0 = csr_off[k];
    int deg = csr_off[k + 1] - c0;
    p_start = c0 + (deg * s) / split_j;
    p_end = c0 + (deg * (s + 1)) / split_j;
  } else {
    p_start = (na * s) / split_j;
    p_end = (na * (s + 1)) / split_j;
  }

  for (int p = p_start; p < p_end; ++p) {
    int j = USE_CSR ? csr_col[p] : p;
    if (!USE_CSR && j == k) continue;
    const size_t p_idx = USE_CSR ? (size_t)p : ((size_t)k * na + j);
    const PairDesc pd = pairs[p_idx];

    compute_sm_ephi_warp(tid, lmaxmax, pd.cos_phi, pd.sin_phi, sm_ephi);
    __syncthreads();

    const int leff = shell_leff ? shell_leff[pd.r_id] : lmaxmax;
    const int lmj = atom_lmax[j];
    const int l_pair_j = (leff < lmj) ? leff : lmj;
    const int qj_eff = (l_pair_j + 1) * (l_pair_j + 1);
    const int l_pair_k = (leff < lmk) ? leff : lmk;
    const int qk_eff = (l_pair_k + 1) * (l_pair_k + 1);
    const int jbase = atom_base[j];

    const uint32_t th_idx = pd.th_id_and_flags & 0x7fffffffu;
    const bool th_flip = (pd.th_id_and_flags & 0x80000000u) != 0;
    const float *__restrict__ D = d_table + (size_t)th_idx * d_stride;
    const float *__restrict__ Dp = (USE_TAYLOR && dp_table) ? (dp_table + (size_t)th_idx * d_stride) : nullptr;
    const float2 *__restrict__ G = g_table + (size_t)pd.r_id * g_stride;
    const float2 *__restrict__ Gp = (USE_TAYLOR && gp_table) ? (gp_table + (size_t)pd.r_id * g_stride) : nullptr;
    const float2 pt = (USE_TAYLOR && pairs_taylor) ? pairs_taylor[p_idx] : make_float2(0.0f, 0.0f);
    const float dr = pt.x;
    const float dth = pt.y;

    // Stage 1: Coalesced load X_j * exp(+i m phi) -> bufA[ch * R_STRIDE + r]
    if (ch < qj_eff) {
      float2 ep = sm_ephi[my_am];
      if (my_m < 0) ep.y = -ep.y;
      if (th_flip && my_lm_odd) { ep.x = -ep.x; ep.y = -ep.y; }
      float2 *__restrict__ outA = bufA + ch * R_STRIDE;
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        float2 xv = x_in[(size_t)(rhs_off + r) * n + (jbase + ch)];
        outA[r] = cmul_f2(xv, ep);
      }
    }
    __syncthreads();

    // Stage 2: Rotate source (D matrix row reused across R_TILE RHS) -> bufB
    if (ch < qj_eff) {
      float2 sr[R_TILE];
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
      for (int kcol = 0; kcol < my_dim; ++kcol) {
        float dval = D[my_d_row_off + kcol];
        if (Dp) dval = fmaf(dth, Dp[my_d_row_off + kcol], dval);
        const float2 *__restrict__ xrow = bufA + (my_l2 + kcol) * R_STRIDE;
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 xv = xrow[r];
          sr[r].x = fmaf(dval, xv.x, sr[r].x);
          sr[r].y = fmaf(dval, xv.y, sr[r].y);
        }
      }
      float2 *__restrict__ outB = bufB + ch * R_STRIDE;
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) outB[r] = sr[r];
    }
    __syncthreads();

    // Stage 3: Axial translation along z (G_ax reused across R_TILE RHS) -> bufA
    if (ch < qk_eff) {
      float2 sr[R_TILE];
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
      if (my_am <= l_pair_j) {
        for (int ls = my_am; ls <= l_pair_j; ++ls) {
          float2 gval = G[my_g_blk_off + ls];
          if (Gp) {
            float2 gpv = Gp[my_g_blk_off + ls];
            gval.x = fmaf(dr, gpv.x, gval.x);
            gval.y = fmaf(dr, gpv.y, gval.y);
          }
          const float2 *__restrict__ xb = bufB + (ls * ls + ls + my_m) * R_STRIDE;
          #pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            float2 xrv = xb[r];
            sr[r].x = fmaf(gval.x, xrv.x, sr[r].x);
            sr[r].x = fmaf(-gval.y, xrv.y, sr[r].x);
            sr[r].y = fmaf(gval.x, xrv.y, sr[r].y);
            sr[r].y = fmaf(gval.y, xrv.x, sr[r].y);
          }
        }
      }
      float2 *__restrict__ outA = bufA + ch * R_STRIDE;
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) outA[r] = sr[r];
    }
    __syncthreads();

    // Stage 4: Rotate back + exp(-i m phi) -> acc[0..R_TILE-1]
    if (ch < qk_eff) {
      float2 sr[R_TILE];
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
      for (int mrot_i = 0; mrot_i < my_dim; ++mrot_i) {
        int dpos = my_d_col_off + mrot_i * my_dim;
        float dval = D[dpos];
        if (Dp) dval = fmaf(dth, Dp[dpos], dval);
        const float2 *__restrict__ yr = bufA + (my_l2 + mrot_i) * R_STRIDE;
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 yv = yr[r];
          sr[r].x = fmaf(dval, yv.x, sr[r].x);
          sr[r].y = fmaf(dval, yv.y, sr[r].y);
        }
      }
      float2 ep = sm_ephi[my_am];
      if (my_m > 0) ep.y = -ep.y;
      if (th_flip && my_lm_odd) { ep.x = -ep.x; ep.y = -ep.y; }
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        float2 rot = cmul_f2(sr[r], ep);
        acc[r].x += rot.x;
        acc[r].y += rot.y;
      }
    }
    __syncthreads();
  }

  // Final output write (coalesced across ch = tid)
  if (ch < qk) {
    if (split_j == 1) {
      if (ADD_IDENTITY) {
        float2 tlk = atom_tl[(size_t)k * L1 + my_l];
        float2 cscale = make_float2((float)kFourPi * tlk.y, -(float)kFourPi * tlk.x);
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 sc = cmul_f2(cscale, acc[r]);
          float2 xk = x_in[(size_t)(rhs_off + r) * n + (kbase + ch)];
          y_out[(size_t)(rhs_off + r) * n + (kbase + ch)] = make_float2(xk.x + sc.x, xk.y + sc.y);
        }
      } else {
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 prev = y_out[(size_t)(rhs_off + r) * n + (kbase + ch)];
          y_out[(size_t)(rhs_off + r) * n + (kbase + ch)] = make_float2(prev.x + acc[r].x, prev.y + acc[r].y);
        }
      }
    } else {
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        y_out[((size_t)s * nact + (rhs_off + r)) * n + (kbase + ch)] = acc[r];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel K3_large_q_reg: Single-Pass Multi-Channel Register-Tiled Kernel (256 < qmax <= 1280)
// bdim = 256, ch = tid + c * 256 for c = 0..CH_PER_THREAD-1.
// Reuses single float2 sr[R_TILE] across c in Stages 2/3/4 and caches 4 ints/ch.
// ---------------------------------------------------------------------------
template <bool ADD_IDENTITY, bool USE_CSR, bool USE_TAYLOR, int CH_PER_THREAD, int R_TILE>
__global__ void k3_axial_large_q_reg_f32_kernel(
    int n, int na, int nact, int rhs_off,
    int lmaxmax, int qmax, int d_stride, int g_stride,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_g_off,
    const int *__restrict__ atom_lmax,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const float2 *__restrict__ atom_tl,
    const PairDesc *__restrict__ pairs,
    const float2 *__restrict__ pairs_taylor,
    const int *__restrict__ csr_off,
    const int *__restrict__ csr_col,
    const int *__restrict__ shell_leff,
    const float *__restrict__ d_table,
    const float *__restrict__ dp_table,
    const float2 *__restrict__ g_table,
    const float2 *__restrict__ gp_table,
    const float2 *__restrict__ x_in,
    float2 *__restrict__ y_out,
    int split_j) {
  extern __shared__ char smem_raw[];
  constexpr int R_STRIDE = (R_TILE % 2 == 0) ? (R_TILE + 1) : R_TILE;
  constexpr int BDIM = 256;

  const int k = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int L1 = lmaxmax + 1;

  const int lmk = atom_lmax[k];
  const int qk = atom_q[k];
  const int kbase = atom_base[k];

  float2 *bufA = (float2 *)smem_raw;
  float2 *bufB = bufA + qmax * R_STRIDE;
  float2 *sm_ephi = bufB + qmax * R_STRIDE;

  int my_l[CH_PER_THREAD];
  int my_m[CH_PER_THREAD];
  int my_doff[CH_PER_THREAD];
  int my_g_blk_off[CH_PER_THREAD];
  #pragma unroll
  for (int c = 0; c < CH_PER_THREAD; ++c) {
    const int ch = tid + c * BDIM;
    if (ch < qmax) {
      const int l = g_ch_l[ch];
      const int m = g_ch_m[ch];
      const int am = abs(m);
      my_l[c] = l;
      my_m[c] = m;
      my_doff[c] = g_l_d_off[l];
      my_g_blk_off[c] = g_m_g_off[m + lmaxmax] + (l - am) * (L1 - am) - am;
    } else {
      my_l[c] = 0;
      my_m[c] = 0;
      my_doff[c] = 0;
      my_g_blk_off[c] = 0;
    }
  }

  float2 acc[CH_PER_THREAD][R_TILE];
  #pragma unroll
  for (int c = 0; c < CH_PER_THREAD; ++c) {
    #pragma unroll
    for (int r = 0; r < R_TILE; ++r) {
      acc[c][r] = make_float2(0.0f, 0.0f);
    }
  }

  int p_start = 0, p_end = 0;
  if (USE_CSR) {
    int c0 = csr_off[k];
    int deg = csr_off[k + 1] - c0;
    p_start = c0 + (deg * s) / split_j;
    p_end = c0 + (deg * (s + 1)) / split_j;
  } else {
    p_start = (na * s) / split_j;
    p_end = (na * (s + 1)) / split_j;
  }

  for (int p = p_start; p < p_end; ++p) {
    int j = USE_CSR ? csr_col[p] : p;
    if (!USE_CSR && j == k) continue;
    const size_t p_idx = USE_CSR ? (size_t)p : ((size_t)k * na + j);
    const PairDesc pd = pairs[p_idx];

    compute_sm_ephi_warp(tid, lmaxmax, pd.cos_phi, pd.sin_phi, sm_ephi);
    __syncthreads();

    const int leff = shell_leff ? shell_leff[pd.r_id] : lmaxmax;
    const int lmj = atom_lmax[j];
    const int l_pair_j = (leff < lmj) ? leff : lmj;
    const int qj_eff = (l_pair_j + 1) * (l_pair_j + 1);
    const int l_pair_k = (leff < lmk) ? leff : lmk;
    const int qk_eff = (l_pair_k + 1) * (l_pair_k + 1);
    const int jbase = atom_base[j];

    const uint32_t th_idx = pd.th_id_and_flags & 0x7fffffffu;
    const bool th_flip = (pd.th_id_and_flags & 0x80000000u) != 0;
    const float *__restrict__ D = d_table + (size_t)th_idx * d_stride;
    const float *__restrict__ Dp = (USE_TAYLOR && dp_table) ? (dp_table + (size_t)th_idx * d_stride) : nullptr;
    const float2 *__restrict__ G = g_table + (size_t)pd.r_id * g_stride;
    const float2 *__restrict__ Gp = (USE_TAYLOR && gp_table) ? (gp_table + (size_t)pd.r_id * g_stride) : nullptr;
    const float2 pt = (USE_TAYLOR && pairs_taylor) ? pairs_taylor[p_idx] : make_float2(0.0f, 0.0f);
    const float dr = pt.x;
    const float dth = pt.y;

    // Stage 1: Coalesced load X_j * exp(+i m phi) -> bufA
    #pragma unroll
    for (int c = 0; c < CH_PER_THREAD; ++c) {
      const int ch = tid + c * BDIM;
      if (ch < qj_eff) {
        const int l = my_l[c];
        const int m = my_m[c];
        const int am = abs(m);
        float2 ep = sm_ephi[am];
        if (m < 0) ep.y = -ep.y;
        if (th_flip && ((l + am) & 1)) { ep.x = -ep.x; ep.y = -ep.y; }
        float2 *__restrict__ outA = bufA + ch * R_STRIDE;
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 xv = x_in[(size_t)(rhs_off + r) * n + (jbase + ch)];
          outA[r] = cmul_f2(xv, ep);
        }
      }
    }
    __syncthreads();

    // Stage 2: Rotate source -> bufB
    #pragma unroll
    for (int c = 0; c < CH_PER_THREAD; ++c) {
      const int ch = tid + c * BDIM;
      if (ch < qj_eff) {
        const int l = my_l[c];
        const int m = my_m[c];
        const int dim = 2 * l + 1;
        const int l2 = l * l;
        const int d_row_off = my_doff[c] + (m + l) * dim;
        float2 sr[R_TILE];
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
        for (int kcol = 0; kcol < dim; ++kcol) {
          float dval = D[d_row_off + kcol];
          if (Dp) dval = fmaf(dth, Dp[d_row_off + kcol], dval);
          const float2 *__restrict__ xrow = bufA + (l2 + kcol) * R_STRIDE;
          #pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            float2 xv = xrow[r];
            sr[r].x = fmaf(dval, xv.x, sr[r].x);
            sr[r].y = fmaf(dval, xv.y, sr[r].y);
          }
        }
        float2 *__restrict__ outB = bufB + ch * R_STRIDE;
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) outB[r] = sr[r];
      }
    }
    __syncthreads();

    // Stage 3: Axial translation along z -> bufA
    #pragma unroll
    for (int c = 0; c < CH_PER_THREAD; ++c) {
      const int ch = tid + c * BDIM;
      if (ch < qk_eff) {
        const int m = my_m[c];
        const int am = abs(m);
        float2 sr[R_TILE];
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
        if (am <= l_pair_j) {
          const int g_blk_off = my_g_blk_off[c];
          for (int ls = am; ls <= l_pair_j; ++ls) {
            float2 gval = G[g_blk_off + ls];
            if (Gp) {
              float2 gpv = Gp[g_blk_off + ls];
              gval.x = fmaf(dr, gpv.x, gval.x);
              gval.y = fmaf(dr, gpv.y, gval.y);
            }
            const float2 *__restrict__ xb = bufB + (ls * ls + ls + m) * R_STRIDE;
            #pragma unroll
            for (int r = 0; r < R_TILE; ++r) {
              float2 xrv = xb[r];
              sr[r].x = fmaf(gval.x, xrv.x, sr[r].x);
              sr[r].x = fmaf(-gval.y, xrv.y, sr[r].x);
              sr[r].y = fmaf(gval.x, xrv.y, sr[r].y);
              sr[r].y = fmaf(gval.y, xrv.x, sr[r].y);
            }
          }
        }
        float2 *__restrict__ outA = bufA + ch * R_STRIDE;
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) outA[r] = sr[r];
      }
    }
    __syncthreads();

    // Stage 4: Rotate back + exp(-i m phi) -> acc
    #pragma unroll
    for (int c = 0; c < CH_PER_THREAD; ++c) {
      const int ch = tid + c * BDIM;
      if (ch < qk_eff) {
        const int l = my_l[c];
        const int m = my_m[c];
        const int am = abs(m);
        const int dim = 2 * l + 1;
        const int l2 = l * l;
        const int d_col_off = my_doff[c] + (m + l);
        float2 sr[R_TILE];
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
        for (int mrot_i = 0; mrot_i < dim; ++mrot_i) {
          int dpos = d_col_off + mrot_i * dim;
          float dval = D[dpos];
          if (Dp) dval = fmaf(dth, Dp[dpos], dval);
          const float2 *__restrict__ yr = bufA + (l2 + mrot_i) * R_STRIDE;
          #pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            float2 yv = yr[r];
            sr[r].x = fmaf(dval, yv.x, sr[r].x);
            sr[r].y = fmaf(dval, yv.y, sr[r].y);
          }
        }
        float2 ep = sm_ephi[am];
        if (m > 0) ep.y = -ep.y;
        if (th_flip && ((l + am) & 1)) { ep.x = -ep.x; ep.y = -ep.y; }
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 rot = cmul_f2(sr[r], ep);
          acc[c][r].x += rot.x;
          acc[c][r].y += rot.y;
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int c = 0; c < CH_PER_THREAD; ++c) {
    const int ch = tid + c * BDIM;
    if (ch < qk) {
      if (split_j == 1) {
        if (ADD_IDENTITY) {
          float2 tlk = atom_tl[(size_t)k * L1 + my_l[c]];
          float2 cscale = make_float2((float)kFourPi * tlk.y, -(float)kFourPi * tlk.x);
          #pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            float2 sc = cmul_f2(cscale, acc[c][r]);
            float2 xk = x_in[(size_t)(rhs_off + r) * n + (kbase + ch)];
            y_out[(size_t)(rhs_off + r) * n + (kbase + ch)] = make_float2(xk.x + sc.x, xk.y + sc.y);
          }
        } else {
          #pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            float2 prev = y_out[(size_t)(rhs_off + r) * n + (kbase + ch)];
            y_out[(size_t)(rhs_off + r) * n + (kbase + ch)] = make_float2(prev.x + acc[c][r].x, prev.y + acc[c][r].y);
          }
        }
      } else {
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          y_out[((size_t)s * nact + (rhs_off + r)) * n + (kbase + ch)] = acc[c][r];
        }
      }
    }
  }
}

// Fallback single-RHS kernel for extreme lmax (qmax > 1280 or smem > 96 KiB)
template <bool ADD_IDENTITY, bool USE_CSR>
__global__ void k3_axial_large_q_f32_kernel(
    int n, int na, int nact, int rhs_idx,
    int lmaxmax, int qmax, int d_stride, int g_stride,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_g_off,
    const int *__restrict__ atom_lmax,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const float2 *__restrict__ atom_tl,
    const PairDesc *__restrict__ pairs,
    const float2 *__restrict__ pairs_taylor,
    const int *__restrict__ csr_off,
    const int *__restrict__ csr_col,
    const int *__restrict__ shell_leff,
    const float *__restrict__ d_table,
    const float *__restrict__ dp_table,
    const float2 *__restrict__ g_table,
    const float2 *__restrict__ gp_table,
    const float2 *__restrict__ x_in,
    float2 *__restrict__ y_out,
    int split_j) {
  extern __shared__ char smem_raw[];
  const int k = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int L1 = lmaxmax + 1;
  const int lmk = atom_lmax[k];
  const int qk = atom_q[k];
  const int kbase = atom_base[k];

  float2 *bufA = (float2 *)smem_raw;
  float2 *bufB = bufA + qmax;
  float2 *sm_ephi = bufB + qmax;

  int n_passes = (qk + bdim - 1) / bdim;
  int p_start = 0, p_end = 0;
  if (USE_CSR) {
    int c0 = csr_off[k];
    int deg = csr_off[k + 1] - c0;
    p_start = c0 + (deg * s) / split_j;
    p_end = c0 + (deg * (s + 1)) / split_j;
  } else {
    p_start = (na * s) / split_j;
    p_end = (na * (s + 1)) / split_j;
  }

  for (int pass = 0; pass < n_passes; ++pass) {
    int ch_out = pass * bdim + tid;
    float2 acc = make_float2(0.0f, 0.0f);
    for (int p = p_start; p < p_end; ++p) {
      int j = USE_CSR ? csr_col[p] : p;
      if (!USE_CSR && j == k) continue;
      const size_t p_idx = USE_CSR ? (size_t)p : ((size_t)k * na + j);
      const PairDesc pd = pairs[p_idx];
      compute_sm_ephi_warp(tid, lmaxmax, pd.cos_phi, pd.sin_phi, sm_ephi);
      __syncthreads();

      const int leff = shell_leff ? shell_leff[pd.r_id] : lmaxmax;
      const int lmj = atom_lmax[j];
      const int l_pair_j = (leff < lmj) ? leff : lmj;
      const int qj_eff = (l_pair_j + 1) * (l_pair_j + 1);
      const int l_pair_k = (leff < lmk) ? leff : lmk;
      const int qk_eff = (l_pair_k + 1) * (l_pair_k + 1);
      const int jbase = atom_base[j];
      const uint32_t th_idx = pd.th_id_and_flags & 0x7fffffffu;
      const bool th_flip = (pd.th_id_and_flags & 0x80000000u) != 0;
      const float *__restrict__ D = d_table + (size_t)th_idx * d_stride;
      const float *__restrict__ Dp = dp_table ? (dp_table + (size_t)th_idx * d_stride) : nullptr;
      const float2 *__restrict__ G = g_table + (size_t)pd.r_id * g_stride;
      const float2 *__restrict__ Gp = gp_table ? (gp_table + (size_t)pd.r_id * g_stride) : nullptr;
      const float2 pt = pairs_taylor ? pairs_taylor[p_idx] : make_float2(0.0f, 0.0f);
      const float dr = pt.x;
      const float dth = pt.y;

      for (int ch = tid; ch < qj_eff; ch += bdim) {
        int l = g_ch_l[ch], m = g_ch_m[ch], am = abs(m);
        float2 ep = sm_ephi[am];
        if (m < 0) ep.y = -ep.y;
        if (th_flip && ((l + am) & 1)) { ep.x = -ep.x; ep.y = -ep.y; }
        bufA[ch] = cmul_f2(x_in[(size_t)rhs_idx * n + jbase + ch], ep);
      }
      __syncthreads();
      for (int ch = tid; ch < qj_eff; ch += bdim) {
        int l = g_ch_l[ch], m = g_ch_m[ch], dim = 2 * l + 1;
        int dbase = g_l_d_off[l] + (m + l) * dim;
        float sr = 0.0f, si = 0.0f;
        for (int kc = 0; kc < dim; ++kc) {
          float dv = Dp ? fmaf(dth, Dp[dbase + kc], D[dbase + kc]) : D[dbase + kc];
          float2 xv = bufA[l * l + kc];
          sr = fmaf(dv, xv.x, sr); si = fmaf(dv, xv.y, si);
        }
        bufB[ch] = make_float2(sr, si);
      }
      __syncthreads();
      for (int ch = tid; ch < qk_eff; ch += bdim) {
        int lt = g_ch_l[ch], m = g_ch_m[ch], am = abs(m);
        float sr = 0.0f, si = 0.0f;
        if (am <= l_pair_j) {
          int goff = g_m_g_off[m + lmaxmax] + (lt - am) * (L1 - am) - am;
          for (int ls = am; ls <= l_pair_j; ++ls) {
            float2 gv = G[goff + ls];
            if (Gp) {
              float2 gpv = Gp[goff + ls];
              gv.x = fmaf(dr, gpv.x, gv.x); gv.y = fmaf(dr, gpv.y, gv.y);
            }
            float2 xv = bufB[ls * ls + ls + m];
            sr = fmaf(gv.x, xv.x, sr); sr = fmaf(-gv.y, xv.y, sr);
            si = fmaf(gv.x, xv.y, si); si = fmaf(gv.y, xv.x, si);
          }
        }
        bufA[ch] = make_float2(sr, si);
      }
      __syncthreads();
      if (ch_out < qk_eff) {
        int lt = g_ch_l[ch_out], m = g_ch_m[ch_out], am = abs(m), dim = 2 * lt + 1;
        int dbase = g_l_d_off[lt] + (m + lt);
        float sr = 0.0f, si = 0.0f;
        for (int mi = 0; mi < dim; ++mi) {
          float dv = Dp ? fmaf(dth, Dp[dbase + mi * dim], D[dbase + mi * dim]) : D[dbase + mi * dim];
          float2 yv = bufA[lt * lt + mi];
          sr = fmaf(dv, yv.x, sr); si = fmaf(dv, yv.y, si);
        }
        float2 ep = sm_ephi[am]; if (m > 0) ep.y = -ep.y;
        if (th_flip && ((lt + am) & 1)) { ep.x = -ep.x; ep.y = -ep.y; }
        float2 rot = cmul_f2(make_float2(sr, si), ep);
        acc.x += rot.x; acc.y += rot.y;
      }
      __syncthreads();
    }
    if (ch_out < qk) {
      if (split_j == 1) {
        if (ADD_IDENTITY) {
          float2 tlk = atom_tl[(size_t)k * L1 + g_ch_l[ch_out]];
          float2 cscale = make_float2((float)kFourPi * tlk.y, -(float)kFourPi * tlk.x);
          float2 sc = cmul_f2(cscale, acc);
          float2 xk = x_in[(size_t)rhs_idx * n + (kbase + ch_out)];
          y_out[(size_t)rhs_idx * n + (kbase + ch_out)] = make_float2(xk.x + sc.x, xk.y + sc.y);
        } else {
          float2 prev = y_out[(size_t)rhs_idx * n + (kbase + ch_out)];
          y_out[(size_t)rhs_idx * n + (kbase + ch_out)] = make_float2(prev.x + acc.x, prev.y + acc.y);
        }
      } else {
        y_out[((size_t)s * nact + rhs_idx) * n + (kbase + ch_out)] = acc;
      }
    }
  }
}

__global__ void finalize_split_j_f32(
    int n, int nact, int split_j, int lmaxmax,
    const int *__restrict__ row_atom,
    const int *__restrict__ row_l,
    const float2 *__restrict__ atom_tl,
    const float2 *__restrict__ x_in,
    const float2 *__restrict__ partial,
    float2 *__restrict__ y_out) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)n * (size_t)nact;
  if (idx >= total) return;
  int row = (int)(idx % (size_t)n);
  int rhs = (int)(idx / (size_t)n);
  float2 sum = make_float2(0.0f, 0.0f);
  for (int s = 0; s < split_j; ++s) {
    float2 pv = partial[((size_t)s * nact + rhs) * n + row];
    sum.x += pv.x;
    sum.y += pv.y;
  }
  int k = row_atom[row];
  int lt = row_l[row];
  float2 tlk = atom_tl[(size_t)k * (lmaxmax + 1) + lt];
  float2 cscale = make_float2((float)kFourPi * tlk.y, -(float)kFourPi * tlk.x);
  float2 sc = cmul_f2(cscale, sum);
  float2 xk = x_in[(size_t)rhs * n + row];
  y_out[(size_t)rhs * n + row] = make_float2(xk.x + sc.x, xk.y + sc.y);
}

// ---------------------------------------------------------------------------
// Kernel K0: Reference FP64 fused axial kernel (packed G_ax + LUT)
// ---------------------------------------------------------------------------
__global__ void k0_axial_fused_f64(
    int n, int na, int nact, int rhs_off, int rhs_tile,
    int lmaxmax, int qmax, int d_stride, int g_stride,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_g_off,
    const int *__restrict__ atom_lmax,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const double2 *__restrict__ atom_tl,
    const PairDescF64 *__restrict__ pairs,
    const double *__restrict__ d_table,
    const double2 *__restrict__ g_table,
    const double2 *__restrict__ x_in,
    double2 *__restrict__ y_out) {
  extern __shared__ char smem64_raw[];
  const int k = blockIdx.x;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int qk = atom_q[k];
  const int kbase = atom_base[k];
  const int L1 = lmaxmax + 1;
  const int buf_elems = qmax * rhs_tile;

  double2 *bufA = (double2 *)smem64_raw;
  double2 *bufB = bufA + buf_elems;
  double2 *sm_ephi = bufB + buf_elems;
  int *sm_ch_l = (int *)(sm_ephi + L1);
  int *sm_ch_m = sm_ch_l + qmax;
  int *sm_d_off = sm_ch_m + qmax;
  int *sm_m_g_off = sm_d_off + L1;

  for (int i = tid; i < qmax; i += bdim) {
    sm_ch_l[i] = g_ch_l[i];
    sm_ch_m[i] = g_ch_m[i];
  }
  for (int i = tid; i < L1; i += bdim) sm_d_off[i] = g_l_d_off[i];
  for (int i = tid; i < 2 * lmaxmax + 1; i += bdim) sm_m_g_off[i] = g_m_g_off[i];
  __syncthreads();

  constexpr int MAX_REG = 16;
  double2 acc[MAX_REG];
  const int total_k = qk * rhs_tile;
  for (int idx = tid, slot = 0; idx < total_k && slot < MAX_REG; idx += bdim, ++slot) {
    acc[slot] = make_double2(0.0, 0.0);
  }

  for (int j = 0; j < na; ++j) {
    if (j == k) continue;
    const PairDescF64 pd = pairs[(size_t)k * na + j];
    if (tid <= lmaxmax) {
      double s, c;
      sincos((double)tid * pd.phi, &s, &c);
      sm_ephi[tid] = make_double2(c, s);
    }
    __syncthreads();

    const double *__restrict__ D = d_table + (size_t)pd.th_id * d_stride;
    const double2 *__restrict__ G = g_table + (size_t)pd.r_id * g_stride;
    const int lmj = atom_lmax[j];
    const int qj = atom_q[j];
    const int jbase = atom_base[j];

    const int total_j = qj * rhs_tile;
    for (int idx = tid; idx < total_j; idx += bdim) {
      int r = idx / qj;
      int ch = idx - r * qj;
      double2 xv = x_in[(size_t)(rhs_off + r) * n + (jbase + ch)];
      int m = sm_ch_m[ch];
      double2 ep = sm_ephi[abs(m)];
      if (m < 0) ep.y = -ep.y;
      bufA[idx] = cmul_d2(xv, ep);
    }
    __syncthreads();

    for (int idx = tid; idx < total_j; idx += bdim) {
      int r = idx / qj;
      int ch = idx - r * qj;
      int l = sm_ch_l[ch];
      int m_out = sm_ch_m[ch];
      int dim = 2 * l + 1;
      const double *__restrict__ drow = D + sm_d_off[l] + (m_out + l) * dim;
      const double2 *__restrict__ xrow = bufA + r * qj + l * l;
      double sr = 0.0, si = 0.0;
      for (int kcol = 0; kcol < dim; ++kcol) {
        double dval = drow[kcol];
        double2 xv = xrow[kcol];
        sr += dval * xv.x;
        si += dval * xv.y;
      }
      bufB[idx] = make_double2(sr, si);
    }
    __syncthreads();

    for (int idx = tid; idx < total_k; idx += bdim) {
      int r = idx / qk;
      int ch = idx - r * qk;
      int lt = sm_ch_l[ch];
      int m = sm_ch_m[ch];
      int am = abs(m);
      double sr = 0.0, si = 0.0;
      if (am <= lmj) {
        int blen = L1 - am;
        const double2 *__restrict__ Grow = G + sm_m_g_off[m + lmaxmax] + (lt - am) * blen - am;
        const double2 *__restrict__ xr_rhs = bufB + r * qj;
        for (int ls = am; ls <= lmj; ++ls) {
          double2 gval = Grow[ls];
          double2 xrv = xr_rhs[ls * ls + ls + m];
          sr += gval.x * xrv.x - gval.y * xrv.y;
          si += gval.x * xrv.y + gval.y * xrv.x;
        }
      }
      bufA[idx] = make_double2(sr, si);
    }
    __syncthreads();

    for (int idx = tid, slot = 0; idx < total_k && slot < MAX_REG; idx += bdim, ++slot) {
      int r = idx / qk;
      int ch = idx - r * qk;
      int lt = sm_ch_l[ch];
      int m = sm_ch_m[ch];
      int dim = 2 * lt + 1;
      const double *__restrict__ dcol = D + sm_d_off[lt] + (m + lt);
      const double2 *__restrict__ yr_row = bufA + r * qk + lt * lt;
      double sr = 0.0, si = 0.0;
      for (int mrot_i = 0; mrot_i < dim; ++mrot_i) {
        double dval = dcol[mrot_i * dim];
        double2 yv = yr_row[mrot_i];
        sr += dval * yv.x;
        si += dval * yv.y;
      }
      double2 ep = sm_ephi[abs(m)];
      if (m > 0) ep.y = -ep.y;
      double2 rot = cmul_d2(make_double2(sr, si), ep);
      acc[slot].x += rot.x;
      acc[slot].y += rot.y;
    }
    __syncthreads();
  }

  const double2 *__restrict__ tlk_arr = atom_tl + (size_t)k * L1;
  for (int idx = tid, slot = 0; idx < total_k && slot < MAX_REG; idx += bdim, ++slot) {
    int r = idx / qk;
    int ch = idx - r * qk;
    int lt = sm_ch_l[ch];
    double2 tlk = tlk_arr[lt];
    double2 cscale = make_double2(kFourPi * tlk.y, -kFourPi * tlk.x);
    double2 sc = cmul_d2(cscale, acc[slot]);
    double2 xk = x_in[(size_t)(rhs_off + r) * n + (kbase + ch)];
    y_out[(size_t)(rhs_off + r) * n + (kbase + ch)] = make_double2(xk.x + sc.x, xk.y + sc.y);
  }
}

// ---------------------------------------------------------------------------
// Kernel K1: Tiled Direct Gaunt (O(N * slab_cols) tile + cublasCgemm)
// ---------------------------------------------------------------------------
__global__ void k1_assemble_tile_kernel(
    int n, int na, int j_start, int j_end, int slab_col0, int slab_cols,
    int lmaxmax, int qmax, int ngcache,
    const int *__restrict__ row_atom,
    const int *__restrict__ row_l,
    const int *__restrict__ row_m,
    const int *__restrict__ row_ch,
    const float2 *__restrict__ atom_tl,
    const int *__restrict__ atom_base,
    const float *__restrict__ gntab,
    const float2 *__restrict__ slab_h,
    const float2 *__restrict__ slab_y,
    const float *__restrict__ slab_att,
    float2 *__restrict__ tile) {
  size_t elem = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)n * (size_t)slab_cols;
  if (elem >= total) return;
  int row = (int)(elem % (size_t)n);
  int col = (int)(elem / (size_t)n);
  int global_col = slab_col0 + col;

  int katom = row_atom[row];
  int jatom = j_start;
  while (jatom + 1 < j_end && atom_base[jatom + 1] <= global_col) ++jatom;
  if (katom == jatom) {
    tile[elem] = make_float2(row == global_col ? 1.0f : 0.0f, 0.0f);
    return;
  }

  int jch = global_col - atom_base[jatom];
  int lj = (int)floorf(sqrtf((float)jch + 0.25f));
  while (lj * lj > jch) --lj;
  while ((lj + 1) * (lj + 1) <= jch) ++lj;
  int mj = jch - lj * lj - lj;

  int lk = row_l[row];
  int mk = row_m[row];
  int kch = row_ch[row];

  int pair_idx = (jatom - j_start) * na + katom;
  int l_str = 2 * lmaxmax + 1;
  int y_str = l_str * l_str;
  const float2 *__restrict__ H = slab_h + (size_t)pair_idx * l_str;
  const float2 *__restrict__ Y = slab_y + (size_t)pair_idx * y_str;
  const float att = slab_att[pair_idx];
  const float *__restrict__ gcol = gntab + (size_t)(ngcache + 1) * ((size_t)jch + (size_t)qmax * kch);

  int m = mj - mk;
  int am = abs(m);
  float sr = 0.0f, si = 0.0f;
  for (int L = abs(lk - lj); L <= lk + lj; L += 2) {
    if (am > L) continue;
    float2 h = H[L];
    float2 y = Y[L * L + L + m];
    float2 hy = cmul_f2(h, y);
    float pr = hy.x, pi = hy.y;
    int mod4 = L & 3;
    if (mod4 == 1) { pr = -hy.y; pi = hy.x; }
    else if (mod4 == 2) { pr = -hy.x; pi = -hy.y; }
    else if (mod4 == 3) { pr = hy.y; pi = -hy.x; }
    float g = gcol[L];
    sr = fmaf(pr, g, sr);
    si = fmaf(pi, g, si);
  }
  float scale = att * (float)kFourPi;
  float2 sc = make_float2(-si * scale, sr * scale);
  float2 tlk = atom_tl[(size_t)katom * (lmaxmax + 1) + lk];
  float2 prod = cmul_f2(tlk, sc);
  tile[elem] = make_float2(-prod.x, -prod.y);
}

// ---------------------------------------------------------------------------
// Kernel K2: On-the-Fly Disordered Axial Kernel (zero O(N^2) table storage)
// Computes FP64 Miller downward Hankel + cooperative FP32 Risbo Wigner-d in smem
// and contracts against compact 22 KiB Gaunt weights.
// ---------------------------------------------------------------------------
template <int R_TILE>
__global__ void k2_axial_onthefly_f32_kernel(
    int n, int na, int nact, int rhs_off,
    int lmaxmax, int qmax, int d_stride,
    double vk_re, double vk_im,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_pos_off,
    const int *__restrict__ atom_lmax,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const float2 *__restrict__ atom_tl,
    const double *__restrict__ coords,
    const float *__restrict__ wgnt_pos,
    const float2 *__restrict__ x_in,
    float2 *__restrict__ y_out,
    int split_j) {
  extern __shared__ char smem_raw[];
  constexpr int R_STRIDE = (R_TILE % 2 == 0) ? (R_TILE + 1) : R_TILE;

  const int k = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int ch = tid;
  const int L1 = lmaxmax + 1;
  const int M2 = 2 * lmaxmax + 1;

  const int lmk = atom_lmax[k];
  const int qk = atom_q[k];
  const int kbase = atom_base[k];

  float2 *bufA = (float2 *)smem_raw;
  float2 *bufB = bufA + qmax * R_STRIDE;
  float2 *sm_ephi = bufB + qmax * R_STRIDE;
  float2 *sm_hl1 = sm_ephi + L1;
  float *sm_D = (float *)(sm_hl1 + M2);
  size_t d_bytes = max((size_t)d_stride * sizeof(float), (size_t)M2 * 2 * sizeof(double));
  // Align to 8 bytes for double scratch overlay during Hankel pass
  size_t d_off_f = (d_bytes + 7) / sizeof(float);
  if (d_off_f & 1) ++d_off_f;
  float *sm_qp0 = sm_D + d_off_f;
  float *sm_qp1 = sm_qp0 + M2 * M2;

  __shared__ float sm_c_half, sm_s_half, sm_phi_f;

  const int my_l = (ch < qmax) ? g_ch_l[ch] : 0;
  const int my_m = (ch < qmax) ? g_ch_m[ch] : 0;
  const int my_am = abs(my_m);
  const int my_l2 = my_l * my_l;
  const int my_dim = 2 * my_l + 1;
  const int my_doff = (ch < qmax) ? g_l_d_off[my_l] : 0;
  const int my_d_row_off = my_doff + (my_m + my_l) * my_dim;
  const int my_d_col_off = my_doff + (my_m + my_l);
  const int my_w_row_off = (ch < qmax)
      ? (g_m_pos_off[my_am] + (my_l - my_am) * (L1 - my_am) - my_am)
      : 0;

  const double xk = coords[3 * k + 0], yk = coords[3 * k + 1], zk = coords[3 * k + 2];

  float2 acc[R_TILE];
  #pragma unroll
  for (int r = 0; r < R_TILE; ++r) acc[r] = make_float2(0.0f, 0.0f);

  const int j_start = (na * s) / split_j;
  const int j_end = (na * (s + 1)) / split_j;

  for (int j = j_start; j < j_end; ++j) {
    if (j == k) continue;
    const int lmj = atom_lmax[j];
    const int qj = atom_q[j];
    const int jbase = atom_base[j];

    // 0a. Thread 0 computes pair geometry + exact FP64 Miller Hankel into sm_hl1
    if (tid == 0) {
      double dx = xk - coords[3 * j + 0];
      double dy = yk - coords[3 * j + 1];
      double dz = zk - coords[3 * j + 2];
      double r = sqrt(dx * dx + dy * dy + dz * dz);
      double ct = fmax(-1.0, fmin(1.0, dz / r));
      double theta = acos(ct);
      double phi = atan2(dy, dx);
      sm_c_half = (float)cos(0.5 * theta);
      sm_s_half = (float)sin(0.5 * theta);
      sm_phi_f = (float)phi;

      const int lms = 2 * lmaxmax;
      double xkr = vk_re * r;
      if (xkr <= 1.0e-12) {
        for (int l = 0; l <= lms; ++l) sm_hl1[l] = make_float2(0.0f, 0.0f);
      } else {
        double *sm_jl = (double *)sm_D;
        double *sm_scal = sm_jl + (lms + 1);
        const double ECH = 37.0, COMP = 1.0e37, COMM = 1.0e-37;
        int nx = (int)xkr;
        int nrec = 5 * ((lms > nx) ? lms : nx) + 20;
        double f_p1 = 0.0, s_p1 = 0.0, f_c = 1.0, s_c = 0.0;
        for (int l = nrec - 1; l >= 1; --l) {
          double ren = exp(s_c - s_p1);
          double val = -ren * f_p1 + (double)(2 * l + 1) * f_c / xkr;
          double echel = 0.0, sc_m1 = s_c;
          double av = fabs(val);
          if (av > COMP) echel = -ECH;
          else if (av < COMM && av > 0.0) echel = ECH;
          if (echel != 0.0) { sc_m1 += echel; val *= exp(echel); }
          if (l - 1 <= lms) {
            sm_jl[l - 1] = val;
            sm_scal[l - 1] = sc_m1;
          }
          f_p1 = f_c; s_p1 = s_c;
          f_c = val; s_c = sc_m1;
        }
        double jl0 = sin(xkr) / xkr;
        double cnorm = jl0 / sm_jl[0];
        double gl_m1 = -cos(xkr) / xkr;
        double gl_0 = (lms >= 1) ? (gl_m1 / xkr - sin(xkr) / xkr) : 0.0;
        double att = exp(-vk_im * r);
        for (int l = 0; l <= lms; ++l) {
          double jl = (l == 0) ? jl0 : cnorm * sm_jl[l] * exp(sm_scal[0] - sm_scal[l]);
          double gl;
          if (l == 0) gl = gl_m1;
          else if (l == 1) gl = gl_0;
          else {
            gl = -gl_m1 + (double)(2 * l - 1) * gl_0 / xkr;
            gl_m1 = gl_0;
            gl_0 = gl;
          }
          double hr = jl, hi = gl;
          int mod4 = l & 3;
          if (mod4 == 1) { hr = -gl; hi = jl; }
          else if (mod4 == 2) { hr = -jl; hi = -gl; }
          else if (mod4 == 3) { hr = gl; hi = -jl; }
          sm_hl1[l] = make_float2((float)(hr * att), (float)(hi * att));
        }
      }
      sm_qp0[0] = 1.0f;
    }
    __syncthreads();

    // 0b. Parallel ephi + cooperative Risbo Wigner-d recurrence into sm_D
    for (int m = tid; m <= lmaxmax; m += bdim) {
      float sc_s, sc_c;
      __sincosf((float)m * sm_phi_f, &sc_s, &sc_c);
      sm_ephi[m] = make_float2(sc_c, sc_s);
    }
    if (tid == 0) sm_D[0] = 1.0f;
    __syncthreads();

    const int l_pair_max = (lmj > lmk) ? lmj : lmk;
    const int maxk = 2 * l_pair_max;
    const float chalf = sm_c_half, shalf = sm_s_half;
    float *Q = sm_qp0;
    float *P = sm_qp1;
    for (int rk = 1; rk <= maxk; ++rk) {
      int dim_k = rk + 1;
      int tot_k = dim_k * dim_k;
      float invk = 1.0f / (float)rk;
      for (int idx = tid; idx < tot_k; idx += bdim) {
        int a = idx / dim_k;
        int b = idx - a * dim_k;
        float sa1 = sqrtf((float)a), sa0 = sqrtf((float)(rk - a));
        float sb1 = sqrtf((float)b), sb0 = sqrtf((float)(rk - b));
        float sum = 0.0f;
        if (a > 0 && b > 0) sum += sa1 * sb1 * chalf * Q[(a - 1) * rk + (b - 1)];
        if (a > 0 && b < rk) sum += sa1 * sb0 * shalf * Q[(a - 1) * rk + b];
        if (a < rk && b > 0) sum -= sa0 * sb1 * shalf * Q[a * rk + (b - 1)];
        if (a < rk && b < rk) sum += sa0 * sb0 * chalf * Q[a * rk + b];
        float val = sum * invk;
        P[idx] = val;
        if ((rk & 1) == 0) {
          int l = rk >> 1;
          sm_D[g_l_d_off[l] + idx] = val;
        }
      }
      __syncthreads();
      float *tmp = Q; Q = P; P = tmp;
    }

    // Stage 1: Coalesced load X_j * exp(+i m phi) -> bufA
    if (ch < qj) {
      float2 ep = sm_ephi[my_am];
      if (my_m < 0) ep.y = -ep.y;
      float2 *__restrict__ outA = bufA + ch * R_STRIDE;
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        float2 xv = x_in[(size_t)(rhs_off + r) * n + (jbase + ch)];
        outA[r] = cmul_f2(xv, ep);
      }
    }
    __syncthreads();

    // Stage 2: Rotate source via sm_D -> bufB
    if (ch < qj) {
      float2 sr[R_TILE];
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
      for (int kcol = 0; kcol < my_dim; ++kcol) {
        float dval = sm_D[my_d_row_off + kcol];
        const float2 *__restrict__ xrow = bufA + (my_l2 + kcol) * R_STRIDE;
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 xv = xrow[r];
          sr[r].x = fmaf(dval, xv.x, sr[r].x);
          sr[r].y = fmaf(dval, xv.y, sr[r].y);
        }
      }
      float2 *__restrict__ outB = bufB + ch * R_STRIDE;
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) outB[r] = sr[r];
    }
    __syncthreads();

    // Stage 3: On-the-fly axial translation from sm_hl1 + wgnt_pos -> bufA
    if (ch < qk) {
      float2 sr[R_TILE];
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
      if (my_am <= lmj) {
        for (int ls = my_am; ls <= lmj; ++ls) {
          int lmin = abs(my_l - ls);
          int nL = (my_l + ls - lmin) >> 1;
          int wbase = (my_w_row_off + ls) * L1;
          float gr = 0.0f, gi = 0.0f;
          for (int li = 0; li <= nL; ++li) {
            float w = wgnt_pos[wbase + li];
            float2 h = sm_hl1[lmin + 2 * li];
            gr = fmaf(w, h.x, gr);
            gi = fmaf(w, h.y, gi);
          }
          const float2 *__restrict__ xb = bufB + (ls * ls + ls + my_m) * R_STRIDE;
          #pragma unroll
          for (int r = 0; r < R_TILE; ++r) {
            float2 xrv = xb[r];
            sr[r].x = fmaf(gr, xrv.x, sr[r].x);
            sr[r].x = fmaf(-gi, xrv.y, sr[r].x);
            sr[r].y = fmaf(gr, xrv.y, sr[r].y);
            sr[r].y = fmaf(gi, xrv.x, sr[r].y);
          }
        }
      }
      float2 *__restrict__ outA = bufA + ch * R_STRIDE;
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) outA[r] = sr[r];
    }
    __syncthreads();

    // Stage 4: Rotate back via sm_D + exp(-i m phi) -> acc
    if (ch < qk) {
      float2 sr[R_TILE];
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) sr[r] = make_float2(0.0f, 0.0f);
      for (int mrot_i = 0; mrot_i < my_dim; ++mrot_i) {
        float dval = sm_D[my_d_col_off + mrot_i * my_dim];
        const float2 *__restrict__ yr = bufA + (my_l2 + mrot_i) * R_STRIDE;
        #pragma unroll
        for (int r = 0; r < R_TILE; ++r) {
          float2 yv = yr[r];
          sr[r].x = fmaf(dval, yv.x, sr[r].x);
          sr[r].y = fmaf(dval, yv.y, sr[r].y);
        }
      }
      float2 ep = sm_ephi[my_am];
      if (my_m > 0) ep.y = -ep.y;
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        float2 rot = cmul_f2(sr[r], ep);
        acc[r].x += rot.x;
        acc[r].y += rot.y;
      }
    }
    __syncthreads();
  }

  if (ch < qk) {
    if (split_j == 1) {
      float2 tlk = atom_tl[(size_t)k * L1 + my_l];
      float2 cscale = make_float2((float)kFourPi * tlk.y, -(float)kFourPi * tlk.x);
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        float2 sc = cmul_f2(cscale, acc[r]);
        float2 xk = x_in[(size_t)(rhs_off + r) * n + (kbase + ch)];
        y_out[(size_t)(rhs_off + r) * n + (kbase + ch)] = make_float2(xk.x + sc.x, xk.y + sc.y);
      }
    } else {
      #pragma unroll
      for (int r = 0; r < R_TILE; ++r) {
        y_out[((size_t)s * nact + (rhs_off + r)) * n + (kbase + ch)] = acc[r];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel K4 Helpers: Displacement-Grouped GEMM (FP32 / TF32 / Scaled Split FP16)
// ---------------------------------------------------------------------------
__global__ void k4_build_blocks_f32_kernel(
    int na, int n_grp, int grp_off, int lmaxmax, int qmax, int q_pad,
    int d_stride, int g_stride,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_g_off,
    const PairDesc *__restrict__ grp_rep_pairs, // [n_grp_total], canonical +dr
    const float2 *__restrict__ atom_tl,
    const float *__restrict__ d_table,
    const float2 *__restrict__ g_table,
    float2 *__restrict__ blk_out) {
  extern __shared__ char smem_raw[];
  const int L1 = lmaxmax + 1;
  float2 *sm_ephi = (float2 *)smem_raw;
  int *sm_ch_l = (int *)(sm_ephi + L1);
  int *sm_ch_m = sm_ch_l + qmax;
  int *sm_d_off = sm_ch_m + qmax;
  int *sm_m_g_off = sm_d_off + L1;

  int tid = threadIdx.x;
  int bdim = blockDim.x;
  for (int i = tid; i < qmax; i += bdim) {
    sm_ch_l[i] = g_ch_l[i];
    sm_ch_m[i] = g_ch_m[i];
  }
  for (int i = tid; i < L1; i += bdim) sm_d_off[i] = g_l_d_off[i];
  for (int i = tid; i < 2 * lmaxmax + 1; i += bdim) sm_m_g_off[i] = g_m_g_off[i];
  __syncthreads();

  int lg = blockIdx.x;
  if (lg >= n_grp) return;
  int g = grp_off + lg;
  // Pass pairs indexed at [0 * na + 0] via base pointer trick & dummy (k=0,j=0)
  const PairDesc pd = grp_rep_pairs[g];
  const uint32_t th_idx = pd.th_id_and_flags & 0x7fffffffu;
  const float *__restrict__ D = d_table + (size_t)th_idx * d_stride;
  const float2 *__restrict__ G = g_table + (size_t)pd.r_id * g_stride;
  compute_sm_ephi_warp(tid, lmaxmax, pd.cos_phi, pd.sin_phi, sm_ephi);
  __syncthreads();

  float2 *out_blk = blk_out + (size_t)lg * q_pad * q_pad;
  int total = q_pad * q_pad;
  for (int idx = tid; idx < total; idx += bdim) {
    int kch = idx % q_pad;
    int jch = idx / q_pad;
    if (kch >= qmax || jch >= qmax) {
      out_blk[idx] = make_float2(0.0f, 0.0f);
      continue;
    }
    int lt = sm_ch_l[kch];
    int mk = sm_ch_m[kch];
    int ls = sm_ch_l[jch];
    int ms = sm_ch_m[jch];
    int mlim = (lt < ls) ? lt : ls;
    int dim_t = 2 * lt + 1;
    int dim_s = 2 * ls + 1;
    int doff_t = sm_d_off[lt] + (mk + lt);
    int doff_s = sm_d_off[ls] + (ms + ls);
    float sr = 0.0f, si = 0.0f;
    for (int mrot = -mlim; mrot <= mlim; ++mrot) {
      int am = abs(mrot);
      float dt = D[doff_t + (mrot + lt) * dim_t];
      float ds = D[doff_s + (mrot + ls) * dim_s];
      float2 gv = G[sm_m_g_off[mrot + lmaxmax] + (lt - am) * (L1 - am) + (ls - am)];
      sr = fmaf(dt * ds, gv.x, sr);
      si = fmaf(dt * ds, gv.y, si);
    }
    float2 eps = sm_ephi[abs(ms)]; if (ms < 0) eps.y = -eps.y;
    float2 epk = sm_ephi[abs(mk)]; if (mk > 0) epk.y = -epk.y;
    out_blk[idx] = cmul_f2(make_float2(sr, si), cmul_f2(eps, epk));
  }
}

__global__ void k4_c32_to_split_f16_scaled_kernel(
    int n_grp, int qmax, int q_pad,
    const float2 *__restrict__ blk_c32,
    __half *__restrict__ blk_re_h,
    __half *__restrict__ blk_im_h,
    float *__restrict__ blk_scale) {
  __shared__ float sm_max[256];
  int g = blockIdx.x;
  if (g >= n_grp) return;
  int tid = threadIdx.x;
  size_t stride = (size_t)q_pad * q_pad;
  const float2 *in_b = blk_c32 + (size_t)g * stride;

  float mx = 0.0f;
  for (size_t idx = tid; idx < stride; idx += blockDim.x) {
    float2 v = in_b[idx];
    mx = fmaxf(mx, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
  sm_max[tid] = mx;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sm_max[tid] = fmaxf(sm_max[tid], sm_max[tid + off]);
    __syncthreads();
  }
  float scale = fmaxf(sm_max[0] / 256.0f, 1.0e-30f);
  if (tid == 0) blk_scale[g] = scale;
  float inv_s = 1.0f / scale;

  __half *ore = blk_re_h + (size_t)g * stride;
  __half *oim = blk_im_h + (size_t)g * stride;
  for (size_t idx = tid; idx < stride; idx += blockDim.x) {
    float2 v = in_b[idx];
    ore[idx] = __float2half(v.x * inv_s);
    oim[idx] = __float2half(v.y * inv_s);
  }
}

__global__ void k4_find_x_max_abs_kernel(size_t count, const float2 *__restrict__ x, unsigned int *d_max_bits) {
  __shared__ float sm[256];
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  float mx = 0.0f;
  for (size_t i = idx; i < count; i += (size_t)gridDim.x * blockDim.x) {
    float2 v = x[i];
    mx = fmaxf(mx, fmaxf(fabsf(v.x), fabsf(v.y)));
  }
  int tid = threadIdx.x;
  sm[tid] = mx;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sm[tid] = fmaxf(sm[tid], sm[tid + off]);
    __syncthreads();
  }
  if (tid == 0 && sm[0] > 0.0f) atomicMax(d_max_bits, __float_as_uint(sm[0]));
}

__global__ void k4_gather_pairs_f32_kernel(
    int n, int nact, int n_pairs, int q_pad,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const int *__restrict__ pair_src,
    const int *__restrict__ pair_sgn,
    const int *__restrict__ pair_col0,
    const float2 *__restrict__ x_in,
    float2 *__restrict__ x_pack) {
  int p = blockIdx.x;
  if (p >= n_pairs) return;
  int j = pair_src[p];
  int qj = atom_q[j];
  int jbase = atom_base[j];
  int sgn = pair_sgn[p];
  int col0 = pair_col0[p] * nact;

  for (int ch = threadIdx.x; ch < q_pad; ch += blockDim.x) {
    if (ch < qj) {
      float par = (sgn < 0 && (g_ch_l[ch] & 1)) ? -1.0f : 1.0f;
      for (int r = 0; r < nact; ++r) {
        float2 xv = x_in[(size_t)r * n + (jbase + ch)];
        x_pack[(size_t)(col0 + r) * q_pad + ch] = make_float2(xv.x * par, xv.y * par);
      }
    } else {
      for (int r = 0; r < nact; ++r) {
        x_pack[(size_t)(col0 + r) * q_pad + ch] = make_float2(0.0f, 0.0f);
      }
    }
  }
}

__global__ void k4_gather_pairs_f16_kernel(
    int n, int nact, int n_pairs, int q_pad,
    const unsigned int *__restrict__ d_x_max_bits,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const int *__restrict__ pair_src,
    const int *__restrict__ pair_sgn,
    const int *__restrict__ pair_col0,
    const float2 *__restrict__ x_in,
    __half *__restrict__ x_re_h,
    __half *__restrict__ x_im_h) {
  int p = blockIdx.x;
  if (p >= n_pairs) return;
  int j = pair_src[p];
  int qj = atom_q[j];
  int jbase = atom_base[j];
  int sgn = pair_sgn[p];
  int col0 = pair_col0[p] * nact;
  float xmax = __uint_as_float(*d_x_max_bits);
  float xsc = fmaxf(xmax / 256.0f, 1.0e-30f);
  float inv_xsc = 1.0f / xsc;

  for (int ch = threadIdx.x; ch < q_pad; ch += blockDim.x) {
    if (ch < qj) {
      float mult = inv_xsc * ((sgn < 0 && (g_ch_l[ch] & 1)) ? -1.0f : 1.0f);
      for (int r = 0; r < nact; ++r) {
        float2 xv = x_in[(size_t)r * n + (jbase + ch)];
        size_t out_i = (size_t)(col0 + r) * q_pad + ch;
        x_re_h[out_i] = __float2half(xv.x * mult);
        x_im_h[out_i] = __float2half(xv.y * mult);
      }
    } else {
      for (int r = 0; r < nact; ++r) {
        size_t out_i = (size_t)(col0 + r) * q_pad + ch;
        x_re_h[out_i] = __float2half(0.0f);
        x_im_h[out_i] = __float2half(0.0f);
      }
    }
  }
}

__global__ void k4_scatter_add_f32_kernel(
    int n, int nact, int n_pairs, int q_pad,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const int *__restrict__ pair_dst,
    const int *__restrict__ pair_sgn,
    const int *__restrict__ pair_col0,
    const float2 *__restrict__ y_pack,
    float2 *__restrict__ y_accum) {
  int p = blockIdx.x;
  if (p >= n_pairs) return;
  int k = pair_dst[p];
  int qk = atom_q[k];
  int kbase = atom_base[k];
  int sgn = pair_sgn[p];
  int col0 = pair_col0[p] * nact;

  for (int ch = threadIdx.x; ch < qk; ch += blockDim.x) {
    float par = (sgn < 0 && (g_ch_l[ch] & 1)) ? -1.0f : 1.0f;
    for (int r = 0; r < nact; ++r) {
      float2 yv = y_pack[(size_t)(col0 + r) * q_pad + ch];
      float *dst = (float *)&y_accum[(size_t)r * n + (kbase + ch)];
      atomicAdd(dst, yv.x * par);
      atomicAdd(dst + 1, yv.y * par);
    }
  }
}

__global__ void k4_scatter_add_fp16_kernel(
    int n, int nact, int n_pairs, int q_pad,
    const unsigned int *__restrict__ d_x_max_bits,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const int *__restrict__ pair_dst,
    const int *__restrict__ pair_sgn,
    const int *__restrict__ pair_col0,
    const int *__restrict__ pair_rep_gid,
    const float *__restrict__ grp_scale,
    const float *__restrict__ y_re,
    const float *__restrict__ y_im,
    float2 *__restrict__ y_accum) {
  int p = blockIdx.x;
  if (p >= n_pairs) return;
  int k = pair_dst[p];
  int qk = atom_q[k];
  int kbase = atom_base[k];
  int sgn = pair_sgn[p];
  int col0 = pair_col0[p] * nact;
  float xmax = __uint_as_float(*d_x_max_bits);
  float xsc = fmaxf(xmax / 256.0f, 1.0e-30f);
  float scale = grp_scale[pair_rep_gid[p]] * xsc;

  for (int ch = threadIdx.x; ch < qk; ch += blockDim.x) {
    float mult = scale * ((sgn < 0 && (g_ch_l[ch] & 1)) ? -1.0f : 1.0f);
    for (int r = 0; r < nact; ++r) {
      size_t idx = (size_t)(col0 + r) * q_pad + ch;
      float *dst = (float *)&y_accum[(size_t)r * n + (kbase + ch)];
      atomicAdd(dst, y_re[idx] * mult);
      atomicAdd(dst + 1, y_im[idx] * mult);
    }
  }
}

__global__ void k4_finalize_y_kernel(
    int n, int nact, int lmaxmax,
    const int *__restrict__ row_atom,
    const int *__restrict__ row_l,
    const float2 *__restrict__ atom_tl,
    const float2 *__restrict__ x_in,
    float2 *__restrict__ y_inout) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)n * (size_t)nact;
  if (idx >= total) return;
  int row = (int)(idx % (size_t)n);
  int k = row_atom[row];
  int lt = row_l[row];
  float2 tlk = atom_tl[(size_t)k * (lmaxmax + 1) + lt];
  float2 cscale = make_float2((float)kFourPi * tlk.y, -(float)kFourPi * tlk.x);
  float2 sc = cmul_f2(cscale, y_inout[idx]);
  float2 xk = x_in[idx];
  y_inout[idx] = make_float2(xk.x + sc.x, xk.y + sc.y);
}

} // namespace gmres_gpu
