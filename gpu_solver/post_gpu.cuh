#ifndef MSSPEC_POST_GPU_CUH
#define MSSPEC_POST_GPU_CUH

#include <cuda_runtime.h>
#include <cuComplex.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef MSSPEC_POST_SQ4PI_INV
#define MSSPEC_POST_SQ4PI_INV 0.28209479177387814
#define MSSPEC_POST_SQR3_INV 0.48860251190291992
#define MSSPEC_POST_PI 3.14159265358979323846
#define MSSPEC_POST_TWO_PI 6.28318530717958647692
#define MSSPEC_POST_INV_TWO_PI 0.15915494309189533577
#endif

// Kernel computing far-field detector amplitudes across all angles (1 block per angle).
// Reproduces HARSPH + PHDDIF_MI lines 814-972 per active emission column in parallel.
__global__ void post_project_f64_kernel(
    int npts,
    int na,
    int ncols_act,
    int linmax,
    int lmax_all,
    int lme,
    int qmax_all,
    int expf_stride,
    int iatts,
    int idwsph,
    int ispeed,
    double zsurfe,
    double gamma_val,
    double vk_re,
    double vk_im,
    double vk2_val,
    double rsj,
    const float *__restrict__ thetar,
    const float *__restrict__ phir,
    const float *__restrict__ dirana,
    const float *__restrict__ atom_xyz,
    const float *__restrict__ atom_zsurf,
    const float *__restrict__ atom_uj2,
    const int *__restrict__ atom_lmax,
    const int *__restrict__ atom_is_em,
    const double *__restrict__ fsq,
    const double *__restrict__ expf2,
    const float2 *__restrict__ tau_act,
    float2 *__restrict__ amp_out) {
  extern __shared__ unsigned char smem_raw[];
  int q_alloc = (lmax_all + 2) * (lmax_all + 2);
  double2 *sm_ylm = (double2 *)smem_raw;
  double *sm_red = (double *)(sm_ylm + q_alloc);

  const int p = blockIdx.x;
  if (p >= npts) return;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = bdim >> 5;

  const double theta = (double)thetar[p];
  const double phi = (double)phir[p];
  double x = cos(theta);
  if (fabs(x) < 1.0e-4) x = 0.0;
  if (fabs(x + 1.0) < 1.0e-4) x = -1.0;
  if (fabs(x - 1.0) < 1.0e-4) x = 1.0;

  // Step 1: Compute spherical harmonics HARSPH(0..lmax_all) in parallel across m = 0..lmax_all
  if (tid <= lmax_all) {
    const int m = tid;
    if (m == 0) {
      sm_ylm[0] = make_double2(MSSPEC_POST_SQ4PI_INV, 0.0);
      if (lmax_all >= 1) {
        sm_ylm[1 * 1 + 1] = make_double2(x * MSSPEC_POST_SQR3_INV, 0.0);
      }
      double ym2 = MSSPEC_POST_SQ4PI_INV;
      double ym1 = x * MSSPEC_POST_SQR3_INV;
      for (int l = 2; l <= lmax_all; ++l) {
        double invl = 1.0 / (double)l;
        double yl = x * sqrt(4.0 - invl * invl) * ym1 -
                    (1.0 - invl) * sqrt(1.0 + 2.0 / ((double)l - 1.5)) * ym2;
        sm_ylm[l * l + l] = make_double2(yl, 0.0);
        ym2 = ym1;
        ym1 = yl;
      }
    } else {
      double s_sq = sqrt(fmax(0.0, 1.0 - x * x));
      double amp_c = ((theta >= 0.0) && (theta <= MSSPEC_POST_PI)) ? (-0.5 * s_sq) : (0.5 * s_sq);
      double c1 = (m & 1) ? -1.0 : 1.0;
      double m_amp = 1.0;
      for (int k = 0; k < m; ++k) m_amp *= amp_c;
      double s_mp, c_mp;
      sincos((double)m * phi, &s_mp, &c_mp);
      double2 coef = make_double2(m_amp * c_mp, m_amp * s_mp);
      double fsqm = fsq[m] * MSSPEC_POST_SQ4PI_INV;
      double2 ymm = make_double2(coef.x * fsqm, coef.y * fsqm);
      int imm = m * m + m;
      sm_ylm[imm + m] = ymm;
      sm_ylm[imm - m] = make_double2(c1 * ymm.x, -c1 * ymm.y);

      double symmp = sqrt((double)(m + m + 3)) * x;
      double2 ymmp = make_double2(symmp * ymm.x, symmp * ymm.y);
      if (m + 1 <= lmax_all) {
        int imp1 = (m + 1) * (m + 1) + (m + 1);
        sm_ylm[imp1 + m] = ymmp;
        sm_ylm[imp1 - m] = make_double2(c1 * ymmp.x, -c1 * ymmp.y);
      }

      double2 ylm2 = ymm;
      double2 ylm1 = ymmp;
      for (int l = m + 2; l <= lmax_all; ++l) {
        double e_lm1 = expf2[(l - 1) * expf_stride + m];
        double e_lm2 = expf2[(l - 2) * expf_stride + m];
        double e_l = expf2[l * expf_stride + m];
        double a1 = x * (double)(l + l - 1) * e_lm1;
        double a2 = (double)(l + m - 1) * e_lm2;
        double inv_den = 1.0 / (e_l * (double)(l - m));
        double2 ylm = make_double2((a1 * ylm1.x - a2 * ylm2.x) * inv_den,
                                   (a1 * ylm1.y - a2 * ylm2.y) * inv_den);
        int il = l * l + l;
        sm_ylm[il + m] = ylm;
        sm_ylm[il - m] = make_double2(c1 * ylm.x, -c1 * ylm.y);
        ylm2 = ylm1;
        ylm1 = ylm;
      }
    }
  }
  __syncthreads();

  const double dir_x = (double)dirana[3 * p + 0];
  const double dir_y = (double)dirana[3 * p + 1];
  const double dir_z = (double)dirana[3 * p + 2];
  const double attse = (iatts == 1) ? exp(-zsurfe * gamma_val / dir_z) : 1.0;

  // Step 2: Stride atoms and accumulate column-tiled far-field sums
  for (int c0 = 0; c0 < ncols_act; c0 += 16) {
    const int nc_blk = min(16, ncols_act - c0);
    double acc_re[16];
    double acc_im[16];
    for (int i = 0; i < 16; ++i) {
      acc_re[i] = 0.0;
      acc_im[i] = 0.0;
    }

    for (int a = tid; a < na; a += bdim) {
      const int lma = atom_lmax[a];
      const int qa = (lma + 1) * (lma + 1);
      double att_re = 1.0;
      double att_im = 0.0;

      if (a == 0) {
        att_re = attse;
        att_im = 0.0;
      } else {
        const double xoj = (double)atom_xyz[3 * a + 0];
        const double yoj = (double)atom_xyz[3 * a + 1];
        const double zoj = (double)atom_xyz[3 * a + 2];
        const double roj = sqrt(xoj * xoj + yoj * yoj + zoj * zoj);
        const double zsurfj = (double)atom_zsurf[a];
        const double attsj = (iatts == 1) ? exp(-zsurfj * gamma_val / dir_z) : 1.0;
        const double csthjr = (roj > 1.0e-12) ? ((xoj * dir_x + yoj * dir_y + zoj * dir_z) / roj) : 1.0;

        double dwter = 1.0;
        if (!(idwsph == 1 && ispeed == 1)) {
          double ctrois1 = (roj > 1.0e-12) ? (zoj / roj) : 0.0;
          if (ctrois1 > 1.0) ctrois1 = 1.0;
          if (ctrois1 < -1.0) ctrois1 = -1.0;
          double ujj = (double)atom_uj2[a];
          if (fabs(zsurfj) <= 1.0e-4) {
            double cskz2j = 1.0;
            if (fabs(csthjr - 1.0) > 1.0e-4) {
              double dz = dir_z - ctrois1;
              cskz2j = (dz * dz) / (2.0 - 2.0 * csthjr);
            }
            ujj = ujj * (1.0 + cskz2j * (rsj - 1.0));
          }
          if (idwsph != 1) {
            dwter = exp(-vk2_val * ujj * (1.0 - csthjr));
          }
        }

        if (atom_is_em[a]) {
          att_re = attse * dwter;
          att_im = 0.0;
        } else {
          const double rc = roj * csthjr;
          const double mag = attsj * dwter * exp(vk_im * rc);
          double s_ph, c_ph;
          sincos(vk_re * rc, &s_ph, &c_ph);
          att_re = mag * c_ph;
          att_im = -mag * s_ph;
        }
      }

      const size_t atom_tau_base = (size_t)a * (size_t)ncols_act * (size_t)linmax + (size_t)c0 * (size_t)linmax;
      for (int ic = 0; ic < nc_blk; ++ic) {
        const float2 *tcol = tau_act + atom_tau_base + (size_t)ic * (size_t)linmax;
        double sum_re = 0.0;
        double sum_im = 0.0;
        for (int ch = 0; ch < qa; ++ch) {
          double2 yv = sm_ylm[ch];
          float2 tv = tcol[ch];
          sum_re += yv.x * (double)tv.x - yv.y * (double)tv.y;
          sum_im += yv.x * (double)tv.y + yv.y * (double)tv.x;
        }
        acc_re[ic] += sum_re * att_re - sum_im * att_im;
        acc_im[ic] += sum_re * att_im + sum_im * att_re;
      }
    }

    // Block reduction across 256 threads
    for (int ic = 0; ic < nc_blk; ++ic) {
      double vr = acc_re[ic];
      double vi = acc_im[ic];
      for (int off = 16; off > 0; off >>= 1) {
        vr += __shfl_down_sync(0xffffffffu, vr, off);
        vi += __shfl_down_sync(0xffffffffu, vi, off);
      }
      if (lane == 0) {
        sm_red[(warp * nc_blk + ic) * 2 + 0] = vr;
        sm_red[(warp * nc_blk + ic) * 2 + 1] = vi;
      }
    }
    __syncthreads();

    if (tid < nc_blk) {
      double tot_re = 0.0;
      double tot_im = 0.0;
      for (int w = 0; w < nwarps; ++w) {
        tot_re += sm_red[(w * nc_blk + tid) * 2 + 0];
        tot_im += sm_red[(w * nc_blk + tid) * 2 + 1];
      }
      amp_out[(size_t)p * (size_t)ncols_act + (size_t)(c0 + tid)] = make_float2((float)tot_re, (float)tot_im);
    }
    __syncthreads();
  }
}

// Fast FP32 far-field projection kernel:
// Keeps HARSPH spherical harmonics recurrence and phase-angle range reduction in FP64
// while storing Y_lm as float2 in SMEM and executing channel inner loops via FP32 FMA.
__global__ void post_project_f32_kernel(
    int npts,
    int na,
    int ncols_act,
    int linmax,
    int lmax_all,
    int lme,
    int qmax_all,
    int expf_stride,
    int iatts,
    int idwsph,
    int ispeed,
    double zsurfe,
    double gamma_val,
    double vk_re,
    double vk_im,
    double vk2_val,
    double rsj,
    const float *__restrict__ thetar,
    const float *__restrict__ phir,
    const float *__restrict__ dirana,
    const float *__restrict__ atom_xyz,
    const float *__restrict__ atom_zsurf,
    const float *__restrict__ atom_uj2,
    const int *__restrict__ atom_lmax,
    const int *__restrict__ atom_is_em,
    const double *__restrict__ fsq,
    const double *__restrict__ expf2,
    const float2 *__restrict__ tau_act,
    float2 *__restrict__ amp_out) {
  extern __shared__ unsigned char smem_raw[];
  int q_alloc = (lmax_all + 2) * (lmax_all + 2);
  float2 *sm_ylm = (float2 *)smem_raw;
  float *sm_red = (float *)(sm_ylm + q_alloc);

  const int p = blockIdx.x;
  if (p >= npts) return;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = bdim >> 5;

  const double theta = (double)thetar[p];
  const double phi = (double)phir[p];
  double x = cos(theta);
  if (fabs(x) < 1.0e-4) x = 0.0;
  if (fabs(x + 1.0) < 1.0e-4) x = -1.0;
  if (fabs(x - 1.0) < 1.0e-4) x = 1.0;

  if (tid <= lmax_all) {
    const int m = tid;
    if (m == 0) {
      sm_ylm[0] = make_float2((float)MSSPEC_POST_SQ4PI_INV, 0.0f);
      if (lmax_all >= 1) {
        sm_ylm[1 * 1 + 1] = make_float2((float)(x * MSSPEC_POST_SQR3_INV), 0.0f);
      }
      double ym2 = MSSPEC_POST_SQ4PI_INV;
      double ym1 = x * MSSPEC_POST_SQR3_INV;
      for (int l = 2; l <= lmax_all; ++l) {
        double invl = 1.0 / (double)l;
        double yl = x * sqrt(4.0 - invl * invl) * ym1 -
                    (1.0 - invl) * sqrt(1.0 + 2.0 / ((double)l - 1.5)) * ym2;
        sm_ylm[l * l + l] = make_float2((float)yl, 0.0f);
        ym2 = ym1;
        ym1 = yl;
      }
    } else {
      double s_sq = sqrt(fmax(0.0, 1.0 - x * x));
      double amp_c = ((theta >= 0.0) && (theta <= MSSPEC_POST_PI)) ? (-0.5 * s_sq) : (0.5 * s_sq);
      double c1 = (m & 1) ? -1.0 : 1.0;
      double m_amp = 1.0;
      for (int k = 0; k < m; ++k) m_amp *= amp_c;
      double s_mp, c_mp;
      sincos((double)m * phi, &s_mp, &c_mp);
      double2 coef = make_double2(m_amp * c_mp, m_amp * s_mp);
      double fsqm = fsq[m] * MSSPEC_POST_SQ4PI_INV;
      double2 ymm = make_double2(coef.x * fsqm, coef.y * fsqm);
      int imm = m * m + m;
      sm_ylm[imm + m] = make_float2((float)ymm.x, (float)ymm.y);
      sm_ylm[imm - m] = make_float2((float)(c1 * ymm.x), (float)(-c1 * ymm.y));

      double symmp = sqrt((double)(m + m + 3)) * x;
      double2 ymmp = make_double2(symmp * ymm.x, symmp * ymm.y);
      if (m + 1 <= lmax_all) {
        int imp1 = (m + 1) * (m + 1) + (m + 1);
        sm_ylm[imp1 + m] = make_float2((float)ymmp.x, (float)ymmp.y);
        sm_ylm[imp1 - m] = make_float2((float)(c1 * ymmp.x), (float)(-c1 * ymmp.y));
      }

      double2 ylm2 = ymm;
      double2 ylm1 = ymmp;
      for (int l = m + 2; l <= lmax_all; ++l) {
        double e_lm1 = expf2[(l - 1) * expf_stride + m];
        double e_lm2 = expf2[(l - 2) * expf_stride + m];
        double e_l = expf2[l * expf_stride + m];
        double a1 = x * (double)(l + l - 1) * e_lm1;
        double a2 = (double)(l + m - 1) * e_lm2;
        double inv_den = 1.0 / (e_l * (double)(l - m));
        double2 ylm = make_double2((a1 * ylm1.x - a2 * ylm2.x) * inv_den,
                                   (a1 * ylm1.y - a2 * ylm2.y) * inv_den);
        int il = l * l + l;
        sm_ylm[il + m] = make_float2((float)ylm.x, (float)ylm.y);
        sm_ylm[il - m] = make_float2((float)(c1 * ylm.x), (float)(-c1 * ylm.y));
        ylm2 = ylm1;
        ylm1 = ylm;
      }
    }
  }
  __syncthreads();

  const double dir_x = (double)dirana[3 * p + 0];
  const double dir_y = (double)dirana[3 * p + 1];
  const double dir_z = (double)dirana[3 * p + 2];
  const double attse = (iatts == 1) ? exp(-zsurfe * gamma_val / dir_z) : 1.0;

  for (int c0 = 0; c0 < ncols_act; c0 += 16) {
    const int nc_blk = min(16, ncols_act - c0);
    float acc_re[16];
    float acc_im[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      acc_re[i] = 0.0f;
      acc_im[i] = 0.0f;
    }

    for (int a = tid; a < na; a += bdim) {
      const int lma = atom_lmax[a];
      const int qa = (lma + 1) * (lma + 1);
      float att_re = 1.0f;
      float att_im = 0.0f;

      if (a == 0) {
        att_re = (float)attse;
        att_im = 0.0f;
      } else {
        const double xoj = (double)atom_xyz[3 * a + 0];
        const double yoj = (double)atom_xyz[3 * a + 1];
        const double zoj = (double)atom_xyz[3 * a + 2];
        const double roj = sqrt(xoj * xoj + yoj * yoj + zoj * zoj);
        const double zsurfj = (double)atom_zsurf[a];
        const double attsj = (iatts == 1) ? exp(-zsurfj * gamma_val / dir_z) : 1.0;
        const double csthjr = (roj > 1.0e-12) ? ((xoj * dir_x + yoj * dir_y + zoj * dir_z) / roj) : 1.0;

        double dwter = 1.0;
        if (!(idwsph == 1 && ispeed == 1)) {
          double ctrois1 = (roj > 1.0e-12) ? (zoj / roj) : 0.0;
          if (ctrois1 > 1.0) ctrois1 = 1.0;
          if (ctrois1 < -1.0) ctrois1 = -1.0;
          double ujj = (double)atom_uj2[a];
          if (fabs(zsurfj) <= 1.0e-4) {
            double cskz2j = 1.0;
            if (fabs(csthjr - 1.0) > 1.0e-4) {
              double dz = dir_z - ctrois1;
              cskz2j = (dz * dz) / (2.0 - 2.0 * csthjr);
            }
            ujj = ujj * (1.0 + cskz2j * (rsj - 1.0));
          }
          if (idwsph != 1) {
            dwter = exp(-vk2_val * ujj * (1.0 - csthjr));
          }
        }

        if (atom_is_em[a]) {
          att_re = (float)(attse * dwter);
          att_im = 0.0f;
        } else {
          const double rc = xoj * dir_x + yoj * dir_y + zoj * dir_z;
          const double mag = attsj * dwter * exp(vk_im * rc);
          double ph = vk_re * rc;
          ph -= MSSPEC_POST_TWO_PI * rint(ph * MSSPEC_POST_INV_TWO_PI);
          float s_ph, c_ph;
          __sincosf((float)ph, &s_ph, &c_ph);
          float mag_f = (float)mag;
          att_re = mag_f * c_ph;
          att_im = -mag_f * s_ph;
        }
      }

      const size_t atom_tau_base = (size_t)a * (size_t)ncols_act * (size_t)linmax + (size_t)c0 * (size_t)linmax;
      for (int ic = 0; ic < nc_blk; ++ic) {
        const float2 *tcol = tau_act + atom_tau_base + (size_t)ic * (size_t)linmax;
        float sum_re = 0.0f;
        float sum_im = 0.0f;
        for (int ch = 0; ch < qa; ++ch) {
          float2 yv = sm_ylm[ch];
          float2 tv = tcol[ch];
          sum_re = fmaf(yv.x, tv.x, sum_re);
          sum_re = fmaf(-yv.y, tv.y, sum_re);
          sum_im = fmaf(yv.x, tv.y, sum_im);
          sum_im = fmaf(yv.y, tv.x, sum_im);
        }
        acc_re[ic] = fmaf(sum_re, att_re, acc_re[ic]);
        acc_re[ic] = fmaf(-sum_im, att_im, acc_re[ic]);
        acc_im[ic] = fmaf(sum_re, att_im, acc_im[ic]);
        acc_im[ic] = fmaf(sum_im, att_re, acc_im[ic]);
      }
    }

    for (int ic = 0; ic < nc_blk; ++ic) {
      float vr = acc_re[ic];
      float vi = acc_im[ic];
      for (int off = 16; off > 0; off >>= 1) {
        vr += __shfl_down_sync(0xffffffffu, vr, off);
        vi += __shfl_down_sync(0xffffffffu, vi, off);
      }
      if (lane == 0) {
        sm_red[(warp * nc_blk + ic) * 2 + 0] = vr;
        sm_red[(warp * nc_blk + ic) * 2 + 1] = vi;
      }
    }
    __syncthreads();

    if (tid < nc_blk) {
      float tot_re = 0.0f;
      float tot_im = 0.0f;
      for (int w = 0; w < nwarps; ++w) {
        tot_re += sm_red[(w * nc_blk + tid) * 2 + 0];
        tot_im += sm_red[(w * nc_blk + tid) * 2 + 1];
      }
      amp_out[(size_t)p * (size_t)ncols_act + (size_t)(c0 + tid)] = make_float2(tot_re, tot_im);
    }
    __syncthreads();
  }
}

struct PostGpuWorkspace {
  float *d_thetar = nullptr, *d_phir = nullptr, *d_dirana = nullptr;
  float *d_xyz = nullptr, *d_zsurf = nullptr, *d_uj2 = nullptr;
  int *d_lmax = nullptr, *d_is_em = nullptr;
  double *d_fsq = nullptr, *d_expf2 = nullptr;
  float2 *d_tau = nullptr, *d_amp = nullptr;
  float2 *h_pin_tau = nullptr, *h_pin_amp = nullptr;
  cudaStream_t stream = nullptr;
  size_t cap_npts = 0, cap_ph = 0, cap_dir = 0;
  size_t cap_xyz = 0, cap_zs = 0, cap_uj = 0, cap_lm = 0, cap_em = 0;
  size_t cap_tau = 0, cap_amp = 0, cap_pin_tau = 0, cap_pin_amp = 0;
  int cap_expf = 0, cap_fsq = 0, cached_lmax_all = -1;

  void release() {
    auto fre = [](auto *&ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
    auto fre_h = [](auto *&ptr) { if (ptr) { cudaFreeHost(ptr); ptr = nullptr; } };
    fre(d_thetar); fre(d_phir); fre(d_dirana);
    fre(d_xyz); fre(d_zsurf); fre(d_uj2);
    fre(d_lmax); fre(d_is_em);
    fre(d_fsq); fre(d_expf2);
    fre(d_tau); fre(d_amp);
    fre_h(h_pin_tau); fre_h(h_pin_amp);
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    cap_npts = cap_ph = cap_dir = 0;
    cap_xyz = cap_zs = cap_uj = cap_lm = cap_em = 0;
    cap_tau = cap_amp = cap_pin_tau = cap_pin_amp = 0;
    cap_expf = cap_fsq = 0;
    cached_lmax_all = -1;
  }
};

static PostGpuWorkspace g_post_ws;

static int run_ms_gpu_post_project(
    int npts, int na, int ncols_act, int linmax, int lmax_all, int lme,
    int iatts, int idwsph, int ispeed,
    double zsurfe, double gamma_val, double vk_re, double vk_im, double vk2_val, double rsj,
    const float *thetar_h, const float *phir_h, const float *dirana_h,
    const float *atom_xyz_h, const float *atom_zsurf_h, const float *atom_uj2_h,
    const int *atom_lmax_h, const int *atom_is_em_h,
    const float2 *tau_act_h, float2 *amp_out_h) {
  auto t0 = std::chrono::steady_clock::now();
  if (npts <= 0 || na <= 0 || ncols_act <= 0) return 0;

  if (!g_post_ws.stream) {
    if (cudaStreamCreateWithFlags(&g_post_ws.stream, cudaStreamNonBlocking) != cudaSuccess) {
      return -701;
    }
  }
  cudaStream_t st = g_post_ws.stream;

  const char *prec_s = std::getenv("MSSPEC_GPU_POST_PREC");
  const bool use_fp64_post = (prec_s && std::strcmp(prec_s, "fp64") == 0);

  int expf_stride = lmax_all + 2;
  size_t fsq_len = (size_t)expf_stride;
  size_t expf_len = (size_t)expf_stride * (size_t)expf_stride;

  auto ensure_alloc = [&](auto *&ptr, size_t &cap, size_t need) -> int {
    if (need > cap) {
      if (ptr) cudaFree(ptr);
      cudaError_t err = cudaMalloc(&ptr, need * sizeof(*ptr));
      if (err != cudaSuccess) return -701;
      cap = need;
    }
    return 0;
  };
  auto ensure_int_cap = [&](auto *&ptr, int &cap, int need) -> int {
    if (need > cap) {
      if (ptr) cudaFree(ptr);
      cudaError_t err = cudaMalloc(&ptr, (size_t)need * sizeof(*ptr));
      if (err != cudaSuccess) return -701;
      cap = need;
    }
    return 0;
  };
  auto ensure_pin = [&](auto *&ptr, size_t &cap, size_t need) -> int {
    if (need > cap) {
      if (ptr) cudaFreeHost(ptr);
      cudaError_t err = cudaHostAlloc(&ptr, need * sizeof(*ptr), cudaHostAllocDefault);
      if (err != cudaSuccess) return -701;
      cap = need;
    }
    return 0;
  };

  size_t need_tau = (size_t)linmax * (size_t)ncols_act * (size_t)na;
  size_t need_amp = (size_t)npts * (size_t)ncols_act;
  if (ensure_alloc(g_post_ws.d_thetar, g_post_ws.cap_npts, (size_t)npts) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_phir, g_post_ws.cap_ph, (size_t)npts) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_dirana, g_post_ws.cap_dir, 3 * (size_t)npts) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_xyz, g_post_ws.cap_xyz, 3 * (size_t)na) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_zsurf, g_post_ws.cap_zs, (size_t)na) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_uj2, g_post_ws.cap_uj, (size_t)na) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_lmax, g_post_ws.cap_lm, (size_t)na) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_is_em, g_post_ws.cap_em, (size_t)na) != 0) return -701;
  if (ensure_int_cap(g_post_ws.d_fsq, g_post_ws.cap_fsq, (int)fsq_len) != 0) return -701;
  if (ensure_int_cap(g_post_ws.d_expf2, g_post_ws.cap_expf, (int)expf_len) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_tau, g_post_ws.cap_tau, need_tau) != 0) return -701;
  if (ensure_alloc(g_post_ws.d_amp, g_post_ws.cap_amp, need_amp) != 0) return -701;
  if (ensure_pin(g_post_ws.h_pin_tau, g_post_ws.cap_pin_tau, need_tau) != 0) return -701;
  if (ensure_pin(g_post_ws.h_pin_amp, g_post_ws.cap_pin_amp, need_amp) != 0) return -701;

  if (g_post_ws.cached_lmax_all != lmax_all) {
    std::vector<double> h_fsq(fsq_len, 1.0);
    std::vector<double> h_expf2(expf_len, 1.0);
    for (int l = 1; l <= lmax_all; ++l) {
      double xden = 1.0 / sqrt((double)(2 * l + 1));
      double f1 = lgamma((double)(l + 1));
      double f2 = log((double)(l + 1));
      for (int m = 0; m <= l; ++m) {
        double expf_ml = exp(0.5 * (lgamma((double)(l + m + 1)) - lgamma((double)(l - m + 1))));
        h_expf2[(size_t)l * expf_stride + m] = expf_ml * xden;
        if (m > 0) f2 += log((double)(1 + l + m));
      }
      h_fsq[l] = exp(0.5 * (f2 - f1));
    }
    if (cudaMemcpyAsync(g_post_ws.d_fsq, h_fsq.data(), fsq_len * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
    if (cudaMemcpyAsync(g_post_ws.d_expf2, h_expf2.data(), expf_len * sizeof(double), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
    if (cudaStreamSynchronize(st) != cudaSuccess) return -702;
    g_post_ws.cached_lmax_all = lmax_all;
  }

  std::memcpy(g_post_ws.h_pin_tau, tau_act_h, need_tau * sizeof(float2));

  if (cudaMemcpyAsync(g_post_ws.d_thetar, thetar_h, (size_t)npts * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_phir, phir_h, (size_t)npts * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_dirana, dirana_h, 3 * (size_t)npts * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_xyz, atom_xyz_h, 3 * (size_t)na * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_zsurf, atom_zsurf_h, (size_t)na * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_uj2, atom_uj2_h, (size_t)na * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_lmax, atom_lmax_h, (size_t)na * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_is_em, atom_is_em_h, (size_t)na * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;
  if (cudaMemcpyAsync(g_post_ws.d_tau, g_post_ws.h_pin_tau, need_tau * sizeof(float2), cudaMemcpyHostToDevice, st) != cudaSuccess) return -702;

  int q_alloc = (lmax_all + 2) * (lmax_all + 2);
  int qmax_all = (lmax_all + 1) * (lmax_all + 1);
  if (use_fp64_post) {
    size_t smem_bytes = (size_t)q_alloc * sizeof(double2) + (size_t)(8 * 16 * 2) * sizeof(double);
    if (smem_bytes > 48 * 1024) {
      if (cudaFuncSetAttribute(post_project_f64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes) != cudaSuccess) {
        return -703;
      }
    }
    post_project_f64_kernel<<<npts, 256, smem_bytes, st>>>(
        npts, na, ncols_act, linmax, lmax_all, lme, qmax_all, expf_stride,
        iatts, idwsph, ispeed, zsurfe, gamma_val, vk_re, vk_im, vk2_val, rsj,
        g_post_ws.d_thetar, g_post_ws.d_phir, g_post_ws.d_dirana,
        g_post_ws.d_xyz, g_post_ws.d_zsurf, g_post_ws.d_uj2, g_post_ws.d_lmax, g_post_ws.d_is_em,
        g_post_ws.d_fsq, g_post_ws.d_expf2, g_post_ws.d_tau, g_post_ws.d_amp);
  } else {
    size_t smem_bytes = (size_t)q_alloc * sizeof(float2) + (size_t)(8 * 16 * 2) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
      if (cudaFuncSetAttribute(post_project_f32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes) != cudaSuccess) {
        return -703;
      }
    }
    post_project_f32_kernel<<<npts, 256, smem_bytes, st>>>(
        npts, na, ncols_act, linmax, lmax_all, lme, qmax_all, expf_stride,
        iatts, idwsph, ispeed, zsurfe, gamma_val, vk_re, vk_im, vk2_val, rsj,
        g_post_ws.d_thetar, g_post_ws.d_phir, g_post_ws.d_dirana,
        g_post_ws.d_xyz, g_post_ws.d_zsurf, g_post_ws.d_uj2, g_post_ws.d_lmax, g_post_ws.d_is_em,
        g_post_ws.d_fsq, g_post_ws.d_expf2, g_post_ws.d_tau, g_post_ws.d_amp);
  }
  if (cudaGetLastError() != cudaSuccess) return -704;
  if (cudaMemcpyAsync(g_post_ws.h_pin_amp, g_post_ws.d_amp, need_amp * sizeof(float2), cudaMemcpyDeviceToHost, st) != cudaSuccess) return -705;
  if (cudaStreamSynchronize(st) != cudaSuccess) return -706;
  std::memcpy(amp_out_h, g_post_ws.h_pin_amp, need_amp * sizeof(float2));

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stdout, "GPU_POST npts=%d na=%d ncols=%d lmax_all=%d prec=%s post_gpu_s=%.5f\n",
          npts, na, ncols_act, lmax_all, use_fp64_post ? "fp64" : "fp32", dt);
  fflush(stdout);
  return 0;
}

#endif
