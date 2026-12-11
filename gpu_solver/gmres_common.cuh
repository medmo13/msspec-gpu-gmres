#pragma once
// Shared CUDA helpers, host physics tables, and geometry clustering for GPU GMRES.
// Only GMRES is implemented or named in this codebase.

#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuComplex.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <thread>
#include <time.h>
#include <unordered_map>
#include <vector>

namespace gmres_gpu {

static constexpr double kFourPi = 12.566370614359172953850573533118;

// ---------------------------------------------------------------------------
// Global CUDA / cuBLAS / cuSOLVER state + early-start init thread
// ---------------------------------------------------------------------------
inline int g_init_started = 0;
inline int g_init_done = 0;
inline int g_init_status = 0;
inline char g_init_msg[256] = "";
inline pthread_t g_init_thread;
inline pthread_mutex_t g_init_mutex = PTHREAD_MUTEX_INITIALIZER;
inline cudaStream_t g_stream = nullptr;
inline cublasHandle_t g_cublas = nullptr;
inline cusolverDnHandle_t g_cusolver = nullptr;

inline double now_sec() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

inline void *early_init_worker(void *) {
  if (cudaSetDevice(0) != cudaSuccess) {
    g_init_status = -1;
    snprintf(g_init_msg, sizeof(g_init_msg), "cudaSetDevice(0) failed");
    return nullptr;
  }
  if (cudaStreamCreate(&g_stream) != cudaSuccess) {
    g_init_status = -2;
    snprintf(g_init_msg, sizeof(g_init_msg), "cudaStreamCreate failed");
    return nullptr;
  }
  if (cublasCreate(&g_cublas) != CUBLAS_STATUS_SUCCESS) {
    g_init_status = -3;
    snprintf(g_init_msg, sizeof(g_init_msg), "cublasCreate failed");
    return nullptr;
  }
  if (cublasSetStream(g_cublas, g_stream) != CUBLAS_STATUS_SUCCESS) {
    g_init_status = -4;
    snprintf(g_init_msg, sizeof(g_init_msg), "cublasSetStream failed");
    return nullptr;
  }
  return nullptr;
}

inline int ensure_cuda_ready(double *wait_s) {
  double t0 = now_sec();
  pthread_mutex_lock(&g_init_mutex);
  if (!g_init_done) {
    if (g_init_started) {
      pthread_join(g_init_thread, nullptr);
    } else {
      early_init_worker(nullptr);
    }
    g_init_done = 1;
  }
  pthread_mutex_unlock(&g_init_mutex);
  *wait_s = now_sec() - t0;
  return g_init_status;
}

inline int ensure_cusolver_ready() {
  if (g_cusolver) return 0;
  if (cusolverDnCreate(&g_cusolver) != CUSOLVER_STATUS_SUCCESS) return -5;
  if (cusolverDnSetStream(g_cusolver, g_stream) != CUSOLVER_STATUS_SUCCESS) return -6;
  return 0;
}

#define CUDA_OK(call, ret_code)                                                 \
  do {                                                                          \
    cudaError_t err_ = (call);                                                  \
    if (err_ != cudaSuccess) {                                                  \
      fprintf(stderr, "GPU_GMRES CUDA error (%s): %s\n", #call,                 \
              cudaGetErrorString(err_));                                        \
      return (ret_code);                                                        \
    }                                                                           \
  } while (0)

#define CUBLAS_OK(call, ret_code)                                               \
  do {                                                                          \
    cublasStatus_t st_ = (call);                                                \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "GPU_GMRES cuBLAS error (%s): status=%d\n", #call,        \
              (int)st_);                                                        \
      return (ret_code);                                                        \
    }                                                                           \
  } while (0)

#define CUSOLVER_OK(call, ret_code)                                             \
  do {                                                                          \
    cusolverStatus_t st_ = (call);                                              \
    if (st_ != CUSOLVER_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "GPU_GMRES cuSOLVER error (%s): status=%d\n", #call,      \
              (int)st_);                                                        \
      return (ret_code);                                                        \
    }                                                                           \
  } while (0)

// ---------------------------------------------------------------------------
// Configuration enums & parsers
// ---------------------------------------------------------------------------
enum KernelKind {
  K_K0_FP64_AXIAL = 0,
  K_K1_TILED_GAUNT = 1,
  K_K2_AXIAL_ONTHEFLY = 2,
  K_K3_AXIAL_CACHED = 3,
  K_K4_DISP_FP32 = 4,
  K_K4_DISP_TF32 = 5,
  K_K4_DISP_FP16 = 6,
};

enum PrecMode { PREC_FP64 = 0, PREC_MP32 = 1, PREC_MP32_REF = 2 };

enum PrecondKind {
  PC_NONE = 0,
  PC_TREE_GPU = 1,
  PC_TREE_GPU_HOST = 2,
  PC_BLOCK_3D = 3,
  PC_POLY_NEAR = 4,
};

enum OrthoKind { ORTHO_REORTH_CLASSICAL = 0, ORTHO_MGS = 1 };

inline KernelKind parse_kernel(const char *s, bool *is_k5_alias = nullptr) {
  if (is_k5_alias) *is_k5_alias = false;
  if (!s || !*s || strcmp(s, "k3_axial_cached") == 0) return K_K3_AXIAL_CACHED;
  if (strcmp(s, "k0_fp64_axial") == 0) return K_K0_FP64_AXIAL;
  if (strcmp(s, "k1_tiled_gaunt") == 0) return K_K1_TILED_GAUNT;
  if (strcmp(s, "k2_axial_onthefly") == 0) return K_K2_AXIAL_ONTHEFLY;
  if (strcmp(s, "k4_disp_fp32") == 0) return K_K4_DISP_FP32;
  if (strcmp(s, "k4_disp_tf32") == 0) return K_K4_DISP_TF32;
  if (strcmp(s, "k4_disp_fp16") == 0) return K_K4_DISP_FP16;
  if (strcmp(s, "k5_att_pruned") == 0) {
    if (is_k5_alias) *is_k5_alias = true;
    return K_K3_AXIAL_CACHED;
  }
  return K_K3_AXIAL_CACHED;
}

inline const char *kernel_name_str(KernelKind k, bool is_k5) {
  if (is_k5) return "k5_att_pruned";
  switch (k) {
    case K_K0_FP64_AXIAL: return "k0_fp64_axial";
    case K_K1_TILED_GAUNT: return "k1_tiled_gaunt";
    case K_K2_AXIAL_ONTHEFLY: return "k2_axial_onthefly";
    case K_K3_AXIAL_CACHED: return "k3_axial_cached";
    case K_K4_DISP_FP32: return "k4_disp_fp32";
    case K_K4_DISP_TF32: return "k4_disp_tf32";
    case K_K4_DISP_FP16: return "k4_disp_fp16";
    default: return "k3_axial_cached";
  }
}

inline PrecMode parse_prec(const char *s, KernelKind k) {
  if (k == K_K0_FP64_AXIAL) return PREC_FP64;
  if (!s || !*s || strcmp(s, "mp32") == 0) return PREC_MP32;
  if (strcmp(s, "fp64") == 0) return PREC_FP64;
  if (strcmp(s, "mp32_ref") == 0) return PREC_MP32_REF;
  return PREC_MP32;
}

inline PrecondKind parse_precond(const char *s) {
  if (!s || !*s || strcmp(s, "tree_gpu") == 0) return PC_TREE_GPU;
  if (strcmp(s, "tree_gpu_host") == 0) return PC_TREE_GPU_HOST;
  if (strcmp(s, "none") == 0) return PC_NONE;
  if (strcmp(s, "block_3d") == 0) return PC_BLOCK_3D;
  if (strcmp(s, "poly_near") == 0) return PC_POLY_NEAR;
  return PC_TREE_GPU;
}

inline const char *precond_name_str(PrecondKind pc) {
  switch (pc) {
    case PC_NONE: return "none";
    case PC_TREE_GPU: return "tree_gpu";
    case PC_TREE_GPU_HOST: return "tree_gpu_host";
    case PC_BLOCK_3D: return "block_3d";
    case PC_POLY_NEAR: return "poly_near";
    default: return "tree_gpu";
  }
}

inline OrthoKind parse_ortho(const char *s) {
  if (!s || !*s || strcmp(s, "reorth_classical") == 0) return ORTHO_REORTH_CLASSICAL;
  if (strcmp(s, "mgs") == 0) return ORTHO_MGS;
  return ORTHO_REORTH_CLASSICAL;
}

inline double env_double(const char *name, double defv) {
  const char *s = getenv(name);
  if (!s || !*s) return defv;
  return atof(s);
}

inline int env_int(const char *name, int defv) {
  const char *s = getenv(name);
  if (!s || !*s) return defv;
  return atoi(s);
}

// ---------------------------------------------------------------------------
// Pair descriptors & complex device arithmetic
// ---------------------------------------------------------------------------
struct __align__(16) PairDesc {
  uint32_t r_id;
  uint32_t th_id_and_flags; // bit 31 = pi-theta symmetry flag; bits 0..30 = th_id
  float cos_phi;
  float sin_phi;
};

struct PairDescF64 {
  uint32_t r_id;
  uint32_t th_id;
  double phi;
  double cos_phi;
  double sin_phi;
};

__device__ __forceinline__ float2 cmul_f2(float2 a, float2 b) {
  return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ double2 cmul_d2(double2 a, double2 b) {
  return make_double2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

__device__ __forceinline__ void compute_sm_ephi_warp(
    int tid, int lmaxmax, float cos_phi, float sin_phi, float2 *__restrict__ sm_ephi) {
  if (tid < 32) {
    const float2 e1 = make_float2(cos_phi, sin_phi);
    float2 chunk_start = make_float2(1.0f, 0.0f);
    for (int base = 0; base <= lmaxmax; base += 32) {
      float2 val = (tid == 0) ? chunk_start : e1;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        float2 other;
        other.x = __shfl_up_sync(0xffffffffu, val.x, d);
        other.y = __shfl_up_sync(0xffffffffu, val.y, d);
        if (tid >= d) {
          val = cmul_f2(val, other);
        }
      }
      const int m = base + tid;
      if (m <= lmaxmax) sm_ephi[m] = val;
      if (base + 32 <= lmaxmax) {
        float2 end_val;
        end_val.x = __shfl_sync(0xffffffffu, val.x, 31);
        end_val.y = __shfl_sync(0xffffffffu, val.y, 31);
        chunk_start = cmul_f2(end_val, e1);
      }
    }
  }
}

inline double2 cmul_h64(double2 a, double2 b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// ---------------------------------------------------------------------------
// Host math helpers: Hankel h_l^(1), Risbo Wigner-d, Packed G_ax, SphHar, Clustering
// ---------------------------------------------------------------------------
struct HankelScratch {
  std::vector<double> flnn, scaln, jl, gl;
};

inline void calc_hankel_1_fp64(int lmax_sum, double x, std::vector<cuDoubleComplex> &hl1,
                               HankelScratch &sc) {
  hl1.resize(lmax_sum + 1);
  if (x <= 1e-12) {
    for (int l = 0; l <= lmax_sum; ++l) hl1[l] = make_cuDoubleComplex(0.0, 0.0);
    return;
  }
  const double ECH = 37.0;
  const double COMP = 1.0e37;
  const double COMM = 1.0e-37;
  const int nx = (int)x;
  const int nrec = 5 * std::max(lmax_sum, nx) + 20;

  if ((int)sc.flnn.size() < nrec + 1) {
    sc.flnn.resize(nrec + 1);
    sc.scaln.resize(nrec + 1);
  }
  double *flnn = sc.flnn.data();
  double *scaln = sc.scaln.data();
  flnn[nrec] = 0.0;
  scaln[nrec] = 0.0;
  flnn[nrec - 1] = 1.0;
  scaln[nrec - 1] = 0.0;
  for (int l = nrec - 1; l >= 1; --l) {
    double ren = exp(scaln[l] - scaln[l + 1]);
    double val = -ren * flnn[l + 1] + (double)(2 * l + 1) * flnn[l] / x;
    double echel = 0.0;
    scaln[l - 1] = scaln[l];
    double av = fabs(val);
    if (av > COMP) echel = -ECH;
    else if (av < COMM && av > 0.0) echel = ECH;
    if (echel != 0.0) {
      scaln[l - 1] += echel;
      val *= exp(echel);
    }
    flnn[l - 1] = val;
  }

  if ((int)sc.jl.size() < lmax_sum + 1) sc.jl.resize(lmax_sum + 1);
  if ((int)sc.gl.size() < lmax_sum + 2) sc.gl.resize(lmax_sum + 2);
  double *jl = sc.jl.data();
  double *gl = sc.gl.data();
  jl[0] = sin(x) / x;
  double cnorm = jl[0] / flnn[0];
  for (int l = 1; l <= lmax_sum; ++l) {
    jl[l] = cnorm * flnn[l] * exp(scaln[0] - scaln[l]);
  }

  gl[0] = -cos(x) / x;
  if (lmax_sum >= 1) gl[1] = gl[0] / x - sin(x) / x;
  for (int l = 1; l < lmax_sum; ++l) {
    gl[l + 1] = -gl[l - 1] + (double)(2 * l + 1) * gl[l] / x;
  }

  for (int l = 0; l <= lmax_sum; ++l) {
    hl1[l] = make_cuDoubleComplex(jl[l], gl[l]);
  }
}

inline void calc_hankel_1_fp64(int lmax_sum, double x, std::vector<cuDoubleComplex> &hl1) {
  HankelScratch sc;
  calc_hankel_1_fp64(lmax_sum, x, hl1, sc);
}

inline int d_shell_offset(int l) {
  return (l * (2 * l - 1) * (2 * l + 1)) / 3;
}

struct WignerScratch {
  int lmax_cap = -1;
  std::vector<double> q, p, sq;
  void ensure(int lmax) {
    if (lmax <= lmax_cap) return;
    lmax_cap = lmax;
    int m2 = 2 * lmax + 1;
    q.resize((size_t)m2 * m2);
    p.resize((size_t)m2 * m2);
    sq.resize(m2 + 1);
    for (int i = 0; i <= m2; ++i) sq[i] = sqrt((double)i);
  }
};

inline void calc_wigner_d_fp64(int lmax, double theta, double *d_out, WignerScratch &sc,
                               double *dp_out = nullptr) {
  sc.ensure(lmax);
  const double c = cos(0.5 * theta);
  const double s = sin(0.5 * theta);
  const int maxk = 2 * lmax;
  double *q = sc.q.data();
  double *p = sc.p.data();
  const double *sq = sc.sq.data();
  q[0] = 1.0;
  d_out[0] = 1.0;
  if (dp_out) dp_out[0] = 0.0;

  for (int k = 1; k <= maxk; ++k) {
    const double invk = 1.0 / (double)k;
    const int dim = k + 1;
    for (int a = 0; a <= k; ++a) {
      const double sa1 = sq[a];
      const double sa0 = sq[k - a];
      for (int b = 0; b <= k; ++b) {
        const double sb1 = sq[b];
        const double sb0 = sq[k - b];
        double sum = 0.0;
        if (a > 0 && b > 0) sum += sa1 * sb1 * c * q[(a - 1) * k + (b - 1)];
        if (a > 0 && b < k) sum += sa1 * sb0 * s * q[(a - 1) * k + b];
        if (a < k && b > 0) sum -= sa0 * sb1 * s * q[a * k + (b - 1)];
        if (a < k && b < k) sum += sa0 * sb0 * c * q[a * k + b];
        p[a * dim + b] = sum * invk;
      }
    }
    std::swap(q, p);
    if ((k & 1) == 0) {
      int l = k >> 1;
      int off = d_shell_offset(l);
      std::memcpy(d_out + off, q, (size_t)dim * (size_t)dim * sizeof(double));
      if (dp_out) {
        double *dp = dp_out + off;
        for (int a = 0; a < dim; ++a) {
          for (int b = 0; b < dim; ++b) {
            double dv = 0.0;
            if (b > 0) dv -= sq[b] * sq[k - b + 1] * q[a * dim + (b - 1)];
            if (b < k) dv += sq[k - b] * sq[b + 1] * q[a * dim + (b + 1)];
            dp[a * dim + b] = 0.5 * dv;
          }
        }
      }
    }
  }
}

inline void calc_wigner_d_fp64(int lmax, double theta, double *d_out) {
  WignerScratch sc;
  calc_wigner_d_fp64(lmax, theta, d_out, sc, nullptr);
}

inline void calc_wigner_d_deriv_fp64(int lmax, int d_stride, double theta, double *dp_out) {
  WignerScratch sc;
  std::vector<double> d_tmp(d_stride);
  calc_wigner_d_fp64(lmax, theta, d_tmp.data(), sc, dp_out);
}

// Builds packed G_ax(lt, ls, m; r) grouped contiguously by m in [-lmaxmax..+lmaxmax]:
// Inside m-block (blen = L1 - |m|), element (lt, ls) is at m_g_off[m+lmaxmax] + (lt-|m|)*blen + (ls-|m|).
inline int compute_g_pack_offsets(int lmaxmax, std::vector<int> &m_g_off) {
  const int L1 = lmaxmax + 1;
  m_g_off.resize(2 * lmaxmax + 1);
  int cur = 0;
  for (int m = -lmaxmax; m <= lmaxmax; ++m) {
    m_g_off[m + lmaxmax] = cur;
    int blen = L1 - std::abs(m);
    cur += blen * blen;
  }
  return cur;
}

inline int compute_g_pos_offsets(int lmaxmax, std::vector<int> &m_pos_off) {
  const int L1 = lmaxmax + 1;
  m_pos_off.resize(lmaxmax + 1);
  int cur = 0;
  for (int m = 0; m <= lmaxmax; ++m) {
    m_pos_off[m] = cur;
    int blen = L1 - m;
    cur += blen * blen;
  }
  return cur;
}

inline void build_wgnt_pos_f32(int lmaxmax, int qmax, int ngcache, const double *gntab,
                               std::vector<int> &m_pos_off, std::vector<float> &wgnt_out) {
  const int L1 = lmaxmax + 1;
  int npairs = compute_g_pos_offsets(lmaxmax, m_pos_off);
  wgnt_out.assign((size_t)npairs * L1, 0.0f);
  const int gstride = ngcache + 1;
  for (int m = 0; m <= lmaxmax; ++m) {
    int blen = L1 - m;
    int base_m = m_pos_off[m];
    for (int lt = m; lt <= lmaxmax; ++lt) {
      for (int ls = m; ls <= lmaxmax; ++ls) {
        int js0 = ls * ls + ls + m;
        int kt0 = lt * lt + lt + m;
        const double *gcol = gntab + (size_t)gstride * ((size_t)js0 + (size_t)qmax * (size_t)kt0);
        int pidx = base_m + (lt - m) * blen + (ls - m);
        int lmin = std::abs(ls - lt);
        int lmax_s = ls + lt;
        for (int L = lmin, li = 0; L <= lmax_s; L += 2, ++li) {
          wgnt_out[(size_t)pidx * L1 + li] =
              (float)(sqrt((double)(2 * L + 1) / kFourPi) * gcol[L]);
        }
      }
    }
  }
}

struct WgntPosTransposed64 {
  int lmaxmax = -1;
  int n_pos = 0;
  std::vector<int> pidx_lmin;
  std::vector<int> pidx_nL;
  std::vector<int> pidx_pos_g;
  std::vector<int> pidx_neg_g;
  std::vector<double> wgnt_T; // [L1 * n_pos], coalesced in pidx
};

inline void build_wgnt_pos_transposed_f64(
    int lmaxmax, int qmax, int ngcache, const double *gntab,
    const std::vector<int> &m_g_off, WgntPosTransposed64 &out) {
  const int L1 = lmaxmax + 1;
  std::vector<int> m_pos_off;
  int n_pos = compute_g_pos_offsets(lmaxmax, m_pos_off);
  out.lmaxmax = lmaxmax;
  out.n_pos = n_pos;
  out.pidx_lmin.resize(n_pos);
  out.pidx_nL.resize(n_pos);
  out.pidx_pos_g.resize(n_pos);
  out.pidx_neg_g.resize(n_pos);
  out.wgnt_T.assign((size_t)L1 * n_pos, 0.0);

  const int gstride = ngcache + 1;
  std::vector<double> sq_l_4pi(2 * lmaxmax + 2);
  for (int L = 0; L <= 2 * lmaxmax + 1; ++L) {
    sq_l_4pi[L] = sqrt((double)(2 * L + 1) / kFourPi);
  }

  for (int m = 0; m <= lmaxmax; ++m) {
    int blen = L1 - m;
    int base_m = m_pos_off[m];
    int g_pos_base = m_g_off[m + lmaxmax];
    int g_neg_base = (m > 0) ? m_g_off[-m + lmaxmax] : -1;
    for (int lt = m; lt <= lmaxmax; ++lt) {
      for (int ls = m; ls <= lmaxmax; ++ls) {
        int pidx = base_m + (lt - m) * blen + (ls - m);
        int off_in_m = (lt - m) * blen + (ls - m);
        out.pidx_pos_g[pidx] = g_pos_base + off_in_m;
        out.pidx_neg_g[pidx] = (m > 0) ? (g_neg_base + off_in_m) : -1;
        int lmin = std::abs(ls - lt);
        int lmax_s = ls + lt;
        out.pidx_lmin[pidx] = lmin;
        out.pidx_nL[pidx] = (lmax_s - lmin) >> 1;

        int js0 = ls * ls + ls + m;
        int kt0 = lt * lt + lt + m;
        const double *gcol = gntab + (size_t)gstride * ((size_t)js0 + (size_t)qmax * (size_t)kt0);
        for (int L = lmin, li = 0; L <= lmax_s; L += 2, ++li) {
          out.wgnt_T[(size_t)li * n_pos + pidx] = sq_l_4pi[L] * gcol[L];
        }
      }
    }
  }
}

struct GPackedScratch {
  HankelScratch h_sc;
  std::vector<cuDoubleComplex> hl1, hl1_p, hl1_m;
  std::vector<double2> hl1_packed;
};

inline void contract_hl1_packed_with_wgnt_fp64(
    int lmaxmax, const WgntPosTransposed64 &wt, const double2 *hl1_packed,
    int g_pack_stride, double2 *g_out) {
  const int n_pos = wt.n_pos;
  const int *lmin_arr = wt.pidx_lmin.data();
  const int *nL_arr = wt.pidx_nL.data();
  const int *pos_arr = wt.pidx_pos_g.data();
  const int *neg_arr = wt.pidx_neg_g.data();
  const double *wgnt_T = wt.wgnt_T.data();
  (void)g_pack_stride;
  for (int pidx = 0; pidx < n_pos; ++pidx) {
    int lmin = lmin_arr[pidx];
    int nL = nL_arr[pidx];
    double sr = 0.0, si = 0.0;
    for (int li = 0; li <= nL; ++li) {
      double w = wgnt_T[(size_t)li * n_pos + pidx];
      double2 h = hl1_packed[lmin + 2 * li];
      sr += w * h.x;
      si += w * h.y;
    }
    double2 gv = make_cuDoubleComplex(sr, si);
    g_out[pos_arr[pidx]] = gv;
    int ng = neg_arr[pidx];
    if (ng >= 0) g_out[ng] = gv;
  }
}

inline void build_g_axial_packed_fp64(int lmaxmax, double vk_re, double vk_im, double r,
                                      const WgntPosTransposed64 &wt, int g_pack_stride,
                                      double2 *g_out, GPackedScratch &sc) {
  if (r <= 1e-12) {
    std::fill(g_out, g_out + g_pack_stride, make_cuDoubleComplex(0.0, 0.0));
    return;
  }
  const int lms = 2 * lmaxmax;
  calc_hankel_1_fp64(lms, vk_re * r, sc.hl1, sc.h_sc);
  const double att = exp(-vk_im * r);
  sc.hl1_packed.resize(lms + 1);
  for (int L = 0; L <= lms; ++L) {
    cuDoubleComplex h = sc.hl1[L];
    double pr = h.x, pi = h.y;
    int mod4 = L & 3;
    if (mod4 == 1) { pr = -h.y; pi = h.x; }
    else if (mod4 == 2) { pr = -h.x; pi = -h.y; }
    else if (mod4 == 3) { pr = h.y; pi = -h.x; }
    sc.hl1_packed[L] = make_cuDoubleComplex(pr * att, pi * att);
  }
  contract_hl1_packed_with_wgnt_fp64(lmaxmax, wt, sc.hl1_packed.data(), g_pack_stride, g_out);
}

inline void build_g_axial_packed_deriv_fp64(int lmaxmax, double vk_re, double vk_im, double r0,
                                            const WgntPosTransposed64 &wt, int g_pack_stride,
                                            double2 *gp_out, GPackedScratch &sc) {
  const double h = std::min(1.0e-5, 0.25 * r0);
  if (h <= 1.0e-12) {
    std::fill(gp_out, gp_out + g_pack_stride, make_cuDoubleComplex(0.0, 0.0));
    return;
  }
  const int lms = 2 * lmaxmax;
  calc_hankel_1_fp64(lms, vk_re * (r0 + h), sc.hl1_p, sc.h_sc);
  calc_hankel_1_fp64(lms, vk_re * (r0 - h), sc.hl1_m, sc.h_sc);
  const double att_p = exp(-vk_im * (r0 + h));
  const double att_m = exp(-vk_im * (r0 - h));
  const double inv2h = 0.5 / h;
  sc.hl1_packed.resize(lms + 1);
  for (int L = 0; L <= lms; ++L) {
    cuDoubleComplex hp = sc.hl1_p[L], hm = sc.hl1_m[L];
    double prp = hp.x, pip = hp.y, prm = hm.x, pim = hm.y;
    int mod4 = L & 3;
    if (mod4 == 1) { prp = -hp.y; pip = hp.x; prm = -hm.y; pim = hm.x; }
    else if (mod4 == 2) { prp = -hp.x; pip = -hp.y; prm = -hm.x; pim = -hm.y; }
    else if (mod4 == 3) { prp = hp.y; pip = -hp.x; prm = hm.y; pim = -hm.x; }
    sc.hl1_packed[L] = make_cuDoubleComplex(
        (prp * att_p - prm * att_m) * inv2h,
        (pip * att_p - pim * att_m) * inv2h);
  }
  contract_hl1_packed_with_wgnt_fp64(lmaxmax, wt, sc.hl1_packed.data(), g_pack_stride, gp_out);
}

inline void build_g_axial_packed_fp64(int lmaxmax, int qmax, int ngcache, double vk_re, double vk_im,
                                      double r, const double *gntab, const int *m_g_off,
                                      int g_pack_stride, double2 *g_out) {
  const int L1 = lmaxmax + 1;
  std::fill(g_out, g_out + g_pack_stride, make_cuDoubleComplex(0.0, 0.0));
  if (r <= 1e-12) return;

  std::vector<cuDoubleComplex> hl1;
  calc_hankel_1_fp64(2 * lmaxmax, vk_re * r, hl1);
  const double att = exp(-vk_im * r);
  const int gstride = ngcache + 1;

  for (int m = -lmaxmax; m <= lmaxmax; ++m) {
    int am = std::abs(m);
    int blen = L1 - am;
    double2 *mblk = g_out + m_g_off[m + lmaxmax];
    for (int lt = am; lt <= lmaxmax; ++lt) {
      for (int ls = am; ls <= lmaxmax; ++ls) {
        int js0 = ls * ls + ls + m;
        int kt0 = lt * lt + lt + m;
        const double *gcol = gntab + (size_t)gstride * ((size_t)js0 + (size_t)qmax * (size_t)kt0);
        double sr = 0.0, si = 0.0;
        for (int L = std::abs(ls - lt); L <= ls + lt; L += 2) {
          double w = sqrt((double)(2 * L + 1) / kFourPi) * gcol[L];
          cuDoubleComplex h = hl1[L];
          double pr = h.x, pi = h.y;
          int mod4 = L & 3;
          if (mod4 == 1) { pr = -h.y; pi = h.x; }
          else if (mod4 == 2) { pr = -h.x; pi = -h.y; }
          else if (mod4 == 3) { pr = h.y; pi = -h.x; }
          sr += pr * w;
          si += pi * w;
        }
        mblk[(size_t)(lt - am) * blen + (ls - am)] =
            make_cuDoubleComplex(sr * att, si * att);
      }
    }
  }
}

inline void build_g_axial_packed_deriv_fp64(int lmaxmax, int qmax, int ngcache, double vk_re, double vk_im,
                                            double r0, const double *gntab, const int *m_g_off,
                                            int g_pack_stride, double2 *gp_out) {
  const double h = std::min(1.0e-5, 0.25 * r0);
  if (h <= 1.0e-12) {
    std::fill(gp_out, gp_out + g_pack_stride, make_cuDoubleComplex(0.0, 0.0));
    return;
  }
  std::vector<double2> g_plus(g_pack_stride), g_minus(g_pack_stride);
  build_g_axial_packed_fp64(lmaxmax, qmax, ngcache, vk_re, vk_im, r0 + h, gntab, m_g_off, g_pack_stride, g_plus.data());
  build_g_axial_packed_fp64(lmaxmax, qmax, ngcache, vk_re, vk_im, r0 - h, gntab, m_g_off, g_pack_stride, g_minus.data());
  const double inv2h = 0.5 / h;
  for (int i = 0; i < g_pack_stride; ++i) {
    gp_out[i] = make_cuDoubleComplex((g_plus[i].x - g_minus[i].x) * inv2h,
                                     (g_plus[i].y - g_minus[i].y) * inv2h);
  }
}

// Greedy 1D shell clustering within +/- tol of cluster midpoint.
// Guarantees |vals[i] - reps[ids[i]]| <= tol for every entry in vals.
inline void cluster_1d_tol(const std::vector<double> &vals, double tol,
                           std::vector<double> &reps,
                           std::vector<uint32_t> &ids,
                           std::vector<double> &deltas) {
  const size_t N = vals.size();
  reps.clear();
  ids.assign(N, 0);
  deltas.assign(N, 0.0);
  if (N == 0) return;

  struct ValIdx {
    double v;
    uint32_t id;
  };
  std::vector<ValIdx> vi(N);
  for (size_t i = 0; i < N; ++i) vi[i] = {vals[i], (uint32_t)i};
  std::sort(vi.begin(), vi.end(), [](const ValIdx &a, const ValIdx &b) { return a.v < b.v; });

  const double width = 2.0 * std::max(tol, 0.0);
  size_t i0 = 0;
  while (i0 < N) {
    double vmin = vi[i0].v;
    size_t i1 = i0;
    while (i1 + 1 < N && vi[i1 + 1].v - vmin <= width) {
      ++i1;
    }
    double vmax = vi[i1].v;
    double rep = 0.5 * (vmin + vmax);
    uint32_t cid = (uint32_t)reps.size();
    reps.push_back(rep);
    for (size_t p = i0; p <= i1; ++p) {
      uint32_t orig = vi[p].id;
      ids[orig] = cid;
      deltas[orig] = vi[p].v - rep;
    }
    i0 = i1 + 1;
  }
}

struct SphHarScratch {
  int lmax_cap = -1;
  std::vector<double> lfac;
  void ensure(int lmax_sum) {
    if (lmax_sum <= lmax_cap) return;
    lmax_cap = lmax_sum;
    lfac.assign(2 * lmax_sum + 2, 0.0);
    for (int i = 1; i <= 2 * lmax_sum + 1; ++i) lfac[i] = lfac[i - 1] + log((double)i);
  }
};

inline void calc_sph_har_exact(int lmax_sum, double x, cuDoubleComplex cf,
                               std::vector<cuDoubleComplex> &ylm, SphHarScratch &sc) {
  sc.ensure(lmax_sum);
  const double *lfac = sc.lfac.data();
  ylm.assign((size_t)(lmax_sum + 1) * (lmax_sum + 1), make_cuDoubleComplex(0.0, 0.0));
  auto dexpf2 = [&](int l, int m) -> double {
    return exp(0.5 * (lfac[l + m] - lfac[l - m])) / sqrt((double)(2 * l + 1));
  };
  const double sq4pi_inv = 1.0 / sqrt(kFourPi);
  ylm[0] = make_cuDoubleComplex(sq4pi_inv, 0.0);
  if (lmax_sum == 0) return;
  ylm[2] = make_cuDoubleComplex(x * sqrt(3.0 / kFourPi), 0.0);
  for (int l = 2; l <= lmax_sum; ++l) {
    double y = 1.0 / (double)l;
    double v = x * sqrt(4.0 - y * y) * ylm[(l - 1) * (l - 1) + (l - 1)].x -
               (1.0 - y) * sqrt(1.0 + 2.0 / ((double)l - 1.5)) * ylm[(l - 2) * (l - 2) + (l - 2)].x;
    ylm[l * l + l] = make_cuDoubleComplex(v, 0.0);
  }
  double c1 = 1.0;
  cuDoubleComplex coef = make_cuDoubleComplex(1.0, 0.0);
  cuDoubleComplex cstep = make_cuDoubleComplex(-0.5 * cf.x, -0.5 * cf.y);
  for (int m = 1; m <= lmax_sum; ++m) {
    c1 = -c1;
    coef = cmul_h64(coef, cstep);
    double dfsq_m = exp(0.5 * (lfac[2 * m + 1]) - lfac[m]);
    cuDoubleComplex ymm = make_cuDoubleComplex(sq4pi_inv * dfsq_m * coef.x, sq4pi_inv * dfsq_m * coef.y);
    ylm[m * m + m + m] = ymm;
    ylm[m * m + m - m] = make_cuDoubleComplex(c1 * ymm.x, -c1 * ymm.y);
    if (m + 1 <= lmax_sum) {
      double s = x * sqrt((double)(2 * m + 3));
      cuDoubleComplex ymmp = make_cuDoubleComplex(s * ymm.x, s * ymm.y);
      ylm[(m + 1) * (m + 1) + (m + 1) + m] = ymmp;
      ylm[(m + 1) * (m + 1) + (m + 1) - m] = make_cuDoubleComplex(c1 * ymmp.x, -c1 * ymmp.y);
    }
    for (int l = m + 2; l <= lmax_sum; ++l) {
      double dlm = dexpf2(l, m) * (double)(l - m);
      double a = x * (double)(2 * l - 1) * dexpf2(l - 1, m);
      double b = (double)(l + m - 1) * dexpf2(l - 2, m);
      cuDoubleComplex y1 = ylm[(l - 1) * (l - 1) + (l - 1) + m];
      cuDoubleComplex y2 = ylm[(l - 2) * (l - 2) + (l - 2) + m];
      cuDoubleComplex ylm_v = make_cuDoubleComplex((a * y1.x - b * y2.x) / dlm, (a * y1.y - b * y2.y) / dlm);
      ylm[l * l + l + m] = ylm_v;
      ylm[l * l + l - m] = make_cuDoubleComplex(c1 * ylm_v.x, -c1 * ylm_v.y);
    }
  }
}

inline void calc_sph_har_exact(int lmax_sum, double x, cuDoubleComplex cf,
                               std::vector<cuDoubleComplex> &ylm) {
  SphHarScratch sc;
  calc_sph_har_exact(lmax_sum, x, cf, ylm, sc);
}

// ---------------------------------------------------------------------------
// GPU FP64 Table Builders (F4)
// ---------------------------------------------------------------------------
template <bool USE_DTAYLOR>
__global__ void build_dtable_f32_kernel(
    int n_th, int lmax, int d_stride,
    const double *__restrict__ uniq_th,
    float *__restrict__ d_table32,
    float *__restrict__ dp_table32) {
  extern __shared__ char sm_raw[];
  const int th_idx = blockIdx.x;
  if (th_idx >= n_th) return;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int maxk = 2 * lmax;
  const int M2 = 2 * lmax + 1;

  double *sm_q = (double *)sm_raw;
  double *sm_p = sm_q + M2 * M2;
  double *sm_sqrt = sm_p + M2 * M2;

  for (int i = tid; i <= M2; i += bdim) {
    sm_sqrt[i] = sqrt((double)i);
  }
  if (tid == 0) {
    sm_q[0] = 1.0;
    d_table32[(size_t)th_idx * d_stride] = 1.0f;
    if (USE_DTAYLOR) dp_table32[(size_t)th_idx * d_stride] = 0.0f;
  }
  __syncthreads();

  const double th = uniq_th[th_idx];
  const double c = cos(0.5 * th);
  const double s = sin(0.5 * th);
  double *Q = sm_q;
  double *P = sm_p;

  for (int k = 1; k <= maxk; ++k) {
    const int dim = k + 1;
    const int tot = dim * dim;
    const double invk = 1.0 / (double)k;
    for (int idx = tid; idx < tot; idx += bdim) {
      const int a = idx / dim;
      const int b = idx - a * dim;
      const double sa1 = sm_sqrt[a];
      const double sa0 = sm_sqrt[k - a];
      const double sb1 = sm_sqrt[b];
      const double sb0 = sm_sqrt[k - b];
      double sum = 0.0;
      if (a > 0 && b > 0) sum += sa1 * sb1 * c * Q[(a - 1) * k + (b - 1)];
      if (a > 0 && b < k) sum += sa1 * sb0 * s * Q[(a - 1) * k + b];
      if (a < k && b > 0) sum -= sa0 * sb1 * s * Q[a * k + (b - 1)];
      if (a < k && b < k) sum += sa0 * sb0 * c * Q[a * k + b];
      P[idx] = sum * invk;
    }
    __syncthreads();
    double *tmp = Q; Q = P; P = tmp;

    if ((k & 1) == 0) {
      const int l = k >> 1;
      const int off = (l * (2 * l - 1) * (2 * l + 1)) / 3;
      float *d_dst = d_table32 + (size_t)th_idx * d_stride + off;
      float *dp_dst = USE_DTAYLOR ? (dp_table32 + (size_t)th_idx * d_stride + off) : nullptr;
      for (int idx = tid; idx < tot; idx += bdim) {
        d_dst[idx] = (float)Q[idx];
        if (USE_DTAYLOR) {
          const int a = idx / dim;
          const int b = idx - a * dim;
          double dv = 0.0;
          if (b > 0) dv -= sm_sqrt[b] * sm_sqrt[k - b + 1] * Q[a * dim + (b - 1)];
          if (b < k) dv += sm_sqrt[k - b] * sm_sqrt[b + 1] * Q[a * dim + (b + 1)];
          dp_dst[idx] = (float)(0.5 * dv);
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void compute_hankel_packed_into(
    int lms, double vk_re, double vk_im, double r, double2 *__restrict__ out) {
  const double xkr = vk_re * r;
  if (xkr <= 1.0e-12) {
    for (int l = 0; l <= lms; ++l) out[l] = make_double2(0.0, 0.0);
    return;
  }
  const double ECH = 37.0, COMP = 1.0e37, COMM = 1.0e-37;
  const int nx = (int)xkr;
  const int nrec = 5 * ((lms > nx) ? lms : nx) + 20;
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
      out[l - 1] = make_double2(val, sc_m1);
    }
    f_p1 = f_c; s_p1 = s_c;
    f_c = val; s_c = sc_m1;
  }
  const double jl0 = sin(xkr) / xkr;
  const double flnn0 = out[0].x;
  const double scal0 = out[0].y;
  const double cnorm = jl0 / flnn0;
  double gl_m1 = -cos(xkr) / xkr;
  double gl_0 = (lms >= 1) ? (gl_m1 / xkr - sin(xkr) / xkr) : 0.0;
  const double att = exp(-vk_im * r);
  for (int l = 0; l <= lms; ++l) {
    double2 cur = out[l];
    double jl = (l == 0) ? jl0 : cnorm * cur.x * exp(scal0 - cur.y);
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
    out[l] = make_double2(hr * att, hi * att);
  }
}

template <bool USE_RTAYLOR>
__global__ void build_hankel_f64_kernel(
    int n_r, int lms, double vk_re, double vk_im,
    const double *__restrict__ uniq_r,
    double2 *__restrict__ d_hl1,
    double2 *__restrict__ d_dhl1,
    double2 *__restrict__ d_hl1_tmp) {
  const int r_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (r_idx >= n_r) return;
  const int stride = lms + 1;
  const double r0 = uniq_r[r_idx];
  double2 *out = d_hl1 + (size_t)r_idx * stride;
  compute_hankel_packed_into(lms, vk_re, vk_im, r0, out);
  if (USE_RTAYLOR) {
    double2 *dout = d_dhl1 + (size_t)r_idx * stride;
    double2 *tout = d_hl1_tmp + (size_t)r_idx * stride;
    const double h = fmin(1.0e-5, 0.25 * r0);
    if (h <= 1.0e-12) {
      for (int l = 0; l <= lms; ++l) dout[l] = make_double2(0.0, 0.0);
    } else {
      compute_hankel_packed_into(lms, vk_re, vk_im, r0 + h, dout);
      compute_hankel_packed_into(lms, vk_re, vk_im, r0 - h, tout);
      const double inv2h = 0.5 / h;
      for (int l = 0; l <= lms; ++l) {
        double2 vp = dout[l], vm = tout[l];
        dout[l] = make_double2((vp.x - vm.x) * inv2h, (vp.y - vm.y) * inv2h);
      }
    }
  }
}

template <bool USE_RTAYLOR>
__global__ void build_gtable_f32_kernel(
    int n_r, int lmaxmax, int n_pos, int g_stride,
    const double2 *__restrict__ d_hl1,
    const double2 *__restrict__ d_dhl1,
    const double *__restrict__ wgnt_T,
    const int *__restrict__ pidx_lmin,
    const int *__restrict__ pidx_nL,
    const int *__restrict__ pidx_pos_g,
    const int *__restrict__ pidx_neg_g,
    float2 *__restrict__ g_table32,
    float2 *__restrict__ gp_table32) {
  extern __shared__ char sm_raw[];
  const int lms = 2 * lmaxmax;
  const int hlen = lms + 1;
  double2 *sm_hl1 = (double2 *)sm_raw;
  double2 *sm_dhl1 = USE_RTAYLOR ? (sm_hl1 + hlen) : nullptr;

  const int r_idx = blockIdx.y;
  if (r_idx >= n_r) return;
  const int tid = threadIdx.x;
  const double2 *hl1_row = d_hl1 + (size_t)r_idx * hlen;
  const double2 *dhl1_row = USE_RTAYLOR ? (d_dhl1 + (size_t)r_idx * hlen) : nullptr;
  for (int l = tid; l < hlen; l += blockDim.x) {
    sm_hl1[l] = hl1_row[l];
    if (USE_RTAYLOR) sm_dhl1[l] = dhl1_row[l];
  }
  __syncthreads();

  const int pidx = blockIdx.x * blockDim.x + tid;
  if (pidx >= n_pos) return;
  const int lmin = pidx_lmin[pidx];
  const int nL = pidx_nL[pidx];
  double sr = 0.0, si = 0.0;
  double dsr = 0.0, dsi = 0.0;
  for (int li = 0; li <= nL; ++li) {
    const double w = wgnt_T[(size_t)li * n_pos + pidx];
    const double2 h = sm_hl1[lmin + 2 * li];
    sr = fma(w, h.x, sr);
    si = fma(w, h.y, si);
    if (USE_RTAYLOR) {
      const double2 dh = sm_dhl1[lmin + 2 * li];
      dsr = fma(w, dh.x, dsr);
      dsi = fma(w, dh.y, dsi);
    }
  }
  const float2 gval = make_float2((float)sr, (float)si);
  const int pos_g = pidx_pos_g[pidx];
  const int neg_g = pidx_neg_g[pidx];
  float2 *g_dst = g_table32 + (size_t)r_idx * g_stride;
  g_dst[pos_g] = gval;
  if (neg_g >= 0) g_dst[neg_g] = gval;
  if (USE_RTAYLOR) {
    const float2 gpval = make_float2((float)dsr, (float)dsi);
    float2 *gp_dst = gp_table32 + (size_t)r_idx * g_stride;
    gp_dst[pos_g] = gpval;
    if (neg_g >= 0) gp_dst[neg_g] = gpval;
  }
}

__device__ __forceinline__ void atomicAdd_f64_smem(double *addr, double val) {
  unsigned long long *uaddr = (unsigned long long *)addr;
  unsigned long long old = *uaddr, assumed;
  do {
    assumed = old;
    old = atomicCAS(uaddr, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
}

__global__ void compute_shell_leff_kernel(
    int n_r, int lmaxmax, int g_stride, double ltrunc_tau,
    const int *__restrict__ m_g_off,
    const double *__restrict__ max_tl,
    const float2 *__restrict__ g_table32,
    int *__restrict__ shell_leff) {
  extern __shared__ double sm_e2[];
  const int r_idx = blockIdx.x;
  if (r_idx >= n_r) return;
  const int L1 = lmaxmax + 1;
  const int tid = threadIdx.x;
  for (int i = tid; i < L1; i += blockDim.x) sm_e2[i] = 0.0;
  __syncthreads();

  const float2 *grow = g_table32 + (size_t)r_idx * g_stride;
  for (int m = -lmaxmax; m <= lmaxmax; ++m) {
    const int am = abs(m);
    const int blen = L1 - am;
    const float2 *mblk = grow + m_g_off[m + lmaxmax];
    const int total = blen * blen;
    for (int idx = tid; idx < total; idx += blockDim.x) {
      const int dlt = idx / blen;
      const int dls = idx - dlt * blen;
      const int lt = am + dlt;
      const int ls = am + dls;
      const float2 gv = mblk[idx];
      const double wt = max_tl[lt];
      const double ws = max_tl[ls];
      const double e2 = (wt * wt) * (ws * ws) * ((double)gv.x * gv.x + (double)gv.y * gv.y);
      const int Lshell = (lt > ls) ? lt : ls;
      if (e2 > 0.0) atomicAdd_f64_smem(&sm_e2[Lshell], e2);
    }
  }
  __syncthreads();

  if (tid == 0) {
    double tot2 = 0.0;
    for (int lv = 0; lv <= lmaxmax; ++lv) tot2 += sm_e2[lv];
    const double thr2 = ltrunc_tau * ltrunc_tau * tot2;
    double cum = sm_e2[0];
    int le_best = lmaxmax;
    for (int le = 1; le <= lmaxmax; ++le) {
      cum += sm_e2[le];
      if (tot2 - cum <= thr2) {
        le_best = le;
        break;
      }
    }
    shell_leff[r_idx] = le_best;
  }
}

// Shared device helper: assemble dense (qmax x qmax) col-major pair block for target atom k, source atom j.
__device__ __forceinline__ void assemble_pair_block_from_tables_f32(
    int k, int j, int na, int qk, int qj, int lmaxmax, int qmax,
    int d_stride, int g_stride,
    bool use_rtaylor, bool use_dtaylor, bool apply_tmatrix,
    const int *__restrict__ sm_ch_l,
    const int *__restrict__ sm_ch_m,
    const int *__restrict__ sm_d_off,
    const int *__restrict__ sm_m_g_off,
    const float2 *__restrict__ atom_tl,
    const PairDesc *__restrict__ pairs,
    const float2 *__restrict__ pairs_taylor,
    const float *__restrict__ d_table,
    const float *__restrict__ dp_table,
    const float2 *__restrict__ g_table,
    const float2 *__restrict__ gp_table,
    float2 *__restrict__ sm_ephi,
    float2 *__restrict__ out_blk,
    int out_lda,
    int tid, int bdim) {
  const size_t p_idx = (size_t)k * na + j;
  const PairDesc pd = pairs[p_idx];
  const uint32_t th_idx = pd.th_id_and_flags & 0x7fffffffu;
  const bool th_flip = (pd.th_id_and_flags & 0x80000000u) != 0;
  const float *__restrict__ D = d_table + (size_t)th_idx * d_stride;
  const float *__restrict__ Dp = (use_dtaylor && dp_table) ? (dp_table + (size_t)th_idx * d_stride) : nullptr;
  const float2 *__restrict__ G = g_table + (size_t)pd.r_id * g_stride;
  const float2 *__restrict__ Gp = (use_rtaylor && gp_table) ? (gp_table + (size_t)pd.r_id * g_stride) : nullptr;
  const float2 pt = ((use_rtaylor || use_dtaylor) && pairs_taylor) ? pairs_taylor[p_idx] : make_float2(0.0f, 0.0f);
  const float dr = pt.x;
  const float dth = pt.y;
  const int L1 = lmaxmax + 1;

  compute_sm_ephi_warp(tid, lmaxmax, pd.cos_phi, pd.sin_phi, sm_ephi);
  __syncthreads();

  const float2 *__restrict__ tlk_arr = atom_tl + (size_t)k * L1;
  const int total = qk * qj;
  for (int idx = tid; idx < total; idx += bdim) {
    int kch = idx % qk;
    int jch = idx / qk;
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
      int pos_t = doff_t + (mrot + lt) * dim_t;
      int pos_s = doff_s + (mrot + ls) * dim_s;
      float dt = Dp ? fmaf(dth, Dp[pos_t], D[pos_t]) : D[pos_t];
      float ds = Dp ? fmaf(dth, Dp[pos_s], D[pos_s]) : D[pos_s];
      float w = dt * ds;
      int pos_g = sm_m_g_off[mrot + lmaxmax] + (lt - am) * (L1 - am) + (ls - am);
      float2 gval = G[pos_g];
      if (Gp) {
        float2 gpv = Gp[pos_g];
        gval.x = fmaf(dr, gpv.x, gval.x);
        gval.y = fmaf(dr, gpv.y, gval.y);
      }
      sr = fmaf(w, gval.x, sr);
      si = fmaf(w, gval.y, si);
    }

    // exp(+i ms phi) * exp(-i mk phi), plus pi - theta symmetry parity (-1)^(lt + mk + ls + ms)
    float2 eps = sm_ephi[abs(ms)];
    if (ms < 0) eps.y = -eps.y;
    float2 epk = sm_ephi[abs(mk)];
    if (mk > 0) epk.y = -epk.y;
    float2 phase = cmul_f2(eps, epk);
    if (th_flip && (((lt + abs(mk) + ls + abs(ms)) & 1) != 0)) {
      phase.x = -phase.x;
      phase.y = -phase.y;
    }
    float2 val = cmul_f2(make_float2(sr, si), phase);

    if (apply_tmatrix) {
      float2 tlk = tlk_arr[lt];
      float2 cscale = make_float2((float)kFourPi * tlk.y, -(float)kFourPi * tlk.x);
      val = cmul_f2(cscale, val);
    }
    out_blk[(size_t)jch * out_lda + kch] = val;
  }
  __syncthreads();
}

} // namespace gmres_gpu
