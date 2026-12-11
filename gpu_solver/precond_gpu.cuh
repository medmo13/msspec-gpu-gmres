#pragma once
// GPU Preconditioners for MsSpec PED GMRES.
// Step 1 provides P0 (none), P1_gpu (GPU-native tree setup + FP32/FP64 sweep),
// and P1_host (host-imported tree + FP32/FP64 sweep).

#include "gmres_common.cuh"

namespace gmres_gpu {

// ---------------------------------------------------------------------------
// P1 Sweep Kernels (FP32 / FP64 native accumulation, banked smem tiling)
// ---------------------------------------------------------------------------
template <typename T2, typename AccT>
__global__ void tree_up_level_kernel(
    int n, int nrhs, int rtile, int qmax, int n_parents,
    const int *__restrict__ parent_nodes,
    const int *__restrict__ p_child_off,
    const int *__restrict__ p_children,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const T2 *__restrict__ eup,
    T2 *__restrict__ b) {
  extern __shared__ char sm_raw[];
  T2 *s_bc = (T2 *)sm_raw;

  int pidx = blockIdx.x;
  if (pidx >= n_parents) return;
  int p = parent_nodes[pidx];
  int qp = atom_q[p];
  int pbase = atom_base[p];
  int c_beg = p_child_off[pidx];
  int c_end = p_child_off[pidx + 1];
  int tid = threadIdx.x;
  int bdim = blockDim.x;

  constexpr int MAX_REG = 16;
  AccT acc_r[MAX_REG], acc_i[MAX_REG];

  for (int r0 = 0; r0 < nrhs; r0 += rtile) {
    int rcur = (nrhs - r0 < rtile) ? (nrhs - r0) : rtile;
    int s_stride = rcur + 1;
    int total_p = qp * rcur;

    for (int idx = tid, slot = 0; idx < total_p && slot < MAX_REG; idx += bdim, ++slot) {
      int row = idx / rcur;
      int r = idx - row * rcur;
      T2 bp = b[(size_t)(r0 + r) * n + (pbase + row)];
      acc_r[slot] = (AccT)bp.x;
      acc_i[slot] = (AccT)bp.y;
    }

    for (int ci = c_beg; ci < c_end; ++ci) {
      int c = p_children[ci];
      int qc = atom_q[c];
      int cbase = atom_base[c];
      int total_c = qc * rcur;

      for (int li = tid; li < total_c; li += bdim) {
        int lr = li / qc;
        int lcol = li - lr * qc;
        s_bc[lcol * s_stride + lr] = b[(size_t)(r0 + lr) * n + (cbase + lcol)];
      }
      __syncthreads();

      const T2 *__restrict__ Ec_base = eup + ((size_t)c * qmax) * qmax;
      for (int idx = tid, slot = 0; idx < total_p && slot < MAX_REG; idx += bdim, ++slot) {
        int row = idx / rcur;
        int r = idx - row * rcur;
        const T2 *__restrict__ Ec = Ec_base + row;
        AccT sr = (AccT)0, si = (AccT)0;
        for (int col = 0; col < qc; ++col) {
          T2 e = Ec[(size_t)col * qmax];
          T2 v = s_bc[col * s_stride + r];
          sr += (AccT)e.x * (AccT)v.x - (AccT)e.y * (AccT)v.y;
          si += (AccT)e.x * (AccT)v.y + (AccT)e.y * (AccT)v.x;
        }
        acc_r[slot] -= sr;
        acc_i[slot] -= si;
      }
      __syncthreads();
    }

    for (int idx = tid, slot = 0; idx < total_p && slot < MAX_REG; idx += bdim, ++slot) {
      int row = idx / rcur;
      int r = idx - row * rcur;
      T2 outv;
      outv.x = (decltype(outv.x))acc_r[slot];
      outv.y = (decltype(outv.y))acc_i[slot];
      b[(size_t)(r0 + r) * n + (pbase + row)] = outv;
    }
  }
}

template <typename T2, typename AccT>
__global__ void tree_root_solve_kernel(
    int n, int nrhs, int rtile, int qmax, int root, int qroot, int rbase,
    const T2 *__restrict__ dinv,
    T2 *__restrict__ b) {
  extern __shared__ char sm_raw[];
  T2 *s_br = (T2 *)sm_raw;
  int tid = threadIdx.x;
  int bdim = blockDim.x;
  const T2 *__restrict__ D = dinv + ((size_t)root * qmax) * qmax;

  for (int r0 = 0; r0 < nrhs; r0 += rtile) {
    int rcur = (nrhs - r0 < rtile) ? (nrhs - r0) : rtile;
    int s_stride = rcur + 1;
    int total = qroot * rcur;

    for (int li = tid; li < total; li += bdim) {
      int lr = li / qroot;
      int lcol = li - lr * qroot;
      s_br[lcol * s_stride + lr] = b[(size_t)(r0 + lr) * n + (rbase + lcol)];
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += bdim) {
      int row = idx / rcur;
      int r = idx - row * rcur;
      AccT sr = (AccT)0, si = (AccT)0;
      const T2 *__restrict__ Dcol = D + row;
      for (int col = 0; col < qroot; ++col) {
        T2 d = Dcol[(size_t)col * qmax];
        T2 v = s_br[col * s_stride + r];
        sr += (AccT)d.x * (AccT)v.x - (AccT)d.y * (AccT)v.y;
        si += (AccT)d.x * (AccT)v.y + (AccT)d.y * (AccT)v.x;
      }
      T2 outv;
      outv.x = (decltype(outv.x))sr;
      outv.y = (decltype(outv.y))si;
      b[(size_t)(r0 + r) * n + (rbase + row)] = outv;
    }
    __syncthreads();
  }
}

template <typename T2, typename AccT>
__global__ void tree_down_level_kernel(
    int n, int nrhs, int rtile, int qmax, int n_nodes,
    const int *__restrict__ level_nodes,
    const int *__restrict__ atom_parent,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_base,
    const T2 *__restrict__ dinv,
    const T2 *__restrict__ edn,
    T2 *__restrict__ b) {
  extern __shared__ char sm_raw[];
  int nidx = blockIdx.x;
  if (nidx >= n_nodes) return;
  int c = level_nodes[nidx];
  int p = atom_parent[c];
  int qc = atom_q[c];
  int qp = atom_q[p];
  int cbase = atom_base[c];
  int pbase = atom_base[p];
  int tid = threadIdx.x;
  int bdim = blockDim.x;

  const T2 *__restrict__ D = dinv + ((size_t)c * qmax) * qmax;
  const T2 *__restrict__ Ed = edn + ((size_t)c * qmax) * qmax;

  for (int r0 = 0; r0 < nrhs; r0 += rtile) {
    int rcur = (nrhs - r0 < rtile) ? (nrhs - r0) : rtile;
    int s_stride = rcur + 1;
    T2 *s_bc = (T2 *)sm_raw;
    T2 *s_bp = s_bc + qc * s_stride;

    int total_c = qc * rcur;
    int total_p = qp * rcur;
    for (int li = tid; li < total_c; li += bdim) {
      int lr = li / qc;
      int lcol = li - lr * qc;
      s_bc[lcol * s_stride + lr] = b[(size_t)(r0 + lr) * n + (cbase + lcol)];
    }
    for (int li = tid; li < total_p; li += bdim) {
      int lr = li / qp;
      int lcol = li - lr * qp;
      s_bp[lcol * s_stride + lr] = b[(size_t)(r0 + lr) * n + (pbase + lcol)];
    }
    __syncthreads();

    for (int idx = tid; idx < total_c; idx += bdim) {
      int row = idx / rcur;
      int r = idx - row * rcur;
      AccT sr = (AccT)0, si = (AccT)0;
      const T2 *__restrict__ Dcol = D + row;
      for (int col = 0; col < qc; ++col) {
        T2 d = Dcol[(size_t)col * qmax];
        T2 v = s_bc[col * s_stride + r];
        sr += (AccT)d.x * (AccT)v.x - (AccT)d.y * (AccT)v.y;
        si += (AccT)d.x * (AccT)v.y + (AccT)d.y * (AccT)v.x;
      }
      AccT er = (AccT)0, ei = (AccT)0;
      const T2 *__restrict__ Edcol = Ed + row;
      for (int col = 0; col < qp; ++col) {
        T2 e = Edcol[(size_t)col * qmax];
        T2 vp = s_bp[col * s_stride + r];
        er += (AccT)e.x * (AccT)vp.x - (AccT)e.y * (AccT)vp.y;
        ei += (AccT)e.x * (AccT)vp.y + (AccT)e.y * (AccT)vp.x;
      }
      T2 outv;
      outv.x = (decltype(outv.x))(sr - er);
      outv.y = (decltype(outv.y))(si - ei);
      b[(size_t)(r0 + r) * n + (cbase + row)] = outv;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Pure-GPU Tree Setup Kernels
// ---------------------------------------------------------------------------
__global__ void assemble_tree_edge_blocks_f32_kernel(
    int na, int n_edges, int lmaxmax, int qmax, int d_stride, int g_stride,
    int use_rtaylor, int use_dtaylor,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_g_off,
    const int *__restrict__ atom_q,
    const int *__restrict__ atom_parent,
    const float2 *__restrict__ atom_tl,
    const PairDesc *__restrict__ pairs,
    const float2 *__restrict__ pairs_taylor,
    const float *__restrict__ d_table,
    const float *__restrict__ dp_table,
    const float2 *__restrict__ g_table,
    const float2 *__restrict__ gp_table,
    float2 *__restrict__ ep_out,
    float2 *__restrict__ ec_out) {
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

  int e = blockIdx.x;
  if (e >= 2 * n_edges) return;
  bool is_up = (e < n_edges);
  int c = (is_up ? e : (e - n_edges)) + 1; // child atom in 1..na-1
  int p = atom_parent[c];
  int dst = is_up ? p : c;
  int src = is_up ? c : p;
  int qk = atom_q[dst];
  int qj = atom_q[src];
  float2 *out_blk = (is_up ? ep_out : ec_out) + ((size_t)c * qmax) * qmax;

  assemble_pair_block_from_tables_f32(
      dst, src, na, qk, qj, lmaxmax, qmax, d_stride, g_stride,
      use_rtaylor != 0, use_dtaylor != 0, true,
      sm_ch_l, sm_ch_m, sm_d_off, sm_m_g_off,
      atom_tl, pairs, pairs_taylor, d_table, dp_table, g_table, gp_table,
      sm_ephi, out_blk, qmax, tid, bdim);
}

template <typename T2>
__global__ void init_identity_batches_kernel(int n_mats, int dim, T2 *mats) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)dim * dim;
  size_t total = (size_t)n_mats * stride;
  if (idx >= total) return;
  size_t elem = idx % stride;
  int r = (int)(elem % dim);
  int c = (int)(elem / dim);
  T2 v;
  v.x = (decltype(v.x))(r == c ? 1.0 : 0.0);
  v.y = (decltype(v.y))(0.0);
  mats[idx] = v;
}

template <typename T2>
__global__ void init_identity_ptr_batch_kernel(int cnt, int dim, T2 **ptrs) {
  int b = blockIdx.x;
  if (b >= cnt) return;
  T2 *m = ptrs[b];
  int total = dim * dim;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    int r = idx % dim;
    int c = idx / dim;
    T2 v;
    v.x = (decltype(v.x))(r == c ? 1.0 : 0.0);
    v.y = (decltype(v.y))(0.0);
    m[idx] = v;
  }
}

template <typename T2>
__global__ void tree_schur_subtract_kernel(
    int n_parents, int qmax,
    const int *__restrict__ parent_nodes,
    const int *__restrict__ p_child_off,
    const int *__restrict__ p_children,
    const int *__restrict__ atom_q,
    const T2 *__restrict__ sc_mats,
    T2 *__restrict__ diag_mats) {
  int pidx = blockIdx.x;
  if (pidx >= n_parents) return;
  int p = parent_nodes[pidx];
  int qp = atom_q[p];
  int c_beg = p_child_off[pidx];
  int c_end = p_child_off[pidx + 1];
  int total = qp * qp;
  size_t q2 = (size_t)qmax * qmax;
  T2 *dp = diag_mats + (size_t)p * q2;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    int r = idx % qp;
    int col = idx / qp;
    size_t off = (size_t)col * qmax + r;
    double sr = 0.0, si = 0.0;
    for (int ci = c_beg; ci < c_end; ++ci) {
      int c = p_children[ci];
      T2 s = sc_mats[(size_t)c * q2 + off];
      sr += (double)s.x;
      si += (double)s.y;
    }
    T2 cur = dp[off];
    cur.x = (decltype(cur.x))((double)cur.x - sr);
    cur.y = (decltype(cur.y))((double)cur.y - si);
    dp[off] = cur;
  }
}

// Batched LU inversion + EP/EC/Sc products helper for GPU tree setup (zero per-level H2D/sync)
inline int invert_and_schur_batch_f32(
    int cnt, int dim,
    cuComplex **d_ptrs_a, cuComplex **d_ptrs_inv,
    cuComplex **d_ptrs_ep, cuComplex **d_ptrs_ec,
    cuComplex **d_ptrs_eup, cuComplex **d_ptrs_edn,
    cuComplex **d_ptrs_sc,
    int *d_ipiv, int *d_info, bool compute_schur) {
  CUBLAS_OK(cublasCgetrfBatched(g_cublas, dim, d_ptrs_a, dim, d_ipiv, d_info, cnt), -551);
  if (dim <= 64) {
    CUBLAS_OK(cublasCgetriBatched(g_cublas, dim, (const cuComplex * const *)d_ptrs_a, dim,
                                  d_ipiv, d_ptrs_inv, dim, d_info, cnt), -552);
  } else {
    init_identity_ptr_batch_kernel<float2><<<cnt, 256, 0, g_stream>>>(cnt, dim, (float2 **)d_ptrs_inv);
    CUDA_OK(cudaGetLastError(), -552);
    int host_info = 0;
    CUBLAS_OK(cublasCgetrsBatched(g_cublas, CUBLAS_OP_N, dim, dim,
                                  (const cuComplex * const *)d_ptrs_a, dim,
                                  d_ipiv, d_ptrs_inv, dim, &host_info, cnt), -552);
    if (host_info != 0) return -553;
  }

  if (compute_schur) {
    const cuComplex one32 = make_cuComplex(1.0f, 0.0f);
    const cuComplex zero32 = make_cuComplex(0.0f, 0.0f);
    CUBLAS_OK(cublasCgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                                 &one32, (const cuComplex * const *)d_ptrs_ep, dim,
                                 (const cuComplex * const *)d_ptrs_inv, dim,
                                 &zero32, d_ptrs_eup, dim, cnt), -555);
    CUBLAS_OK(cublasCgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                                 &one32, (const cuComplex * const *)d_ptrs_inv, dim,
                                 (const cuComplex * const *)d_ptrs_ec, dim,
                                 &zero32, d_ptrs_edn, dim, cnt), -555);
    CUBLAS_OK(cublasCgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                                 &one32, (const cuComplex * const *)d_ptrs_eup, dim,
                                 (const cuComplex * const *)d_ptrs_ec, dim,
                                 &zero32, d_ptrs_sc, dim, cnt), -555);
  }
  return 0;
}

inline int invert_and_schur_batch_f64(
    int cnt, int dim,
    cuDoubleComplex **d_ptrs_a, cuDoubleComplex **d_ptrs_inv,
    cuDoubleComplex **d_ptrs_ep, cuDoubleComplex **d_ptrs_ec,
    cuDoubleComplex **d_ptrs_eup, cuDoubleComplex **d_ptrs_edn,
    cuDoubleComplex **d_ptrs_sc,
    int *d_ipiv, int *d_info, bool compute_schur) {
  CUBLAS_OK(cublasZgetrfBatched(g_cublas, dim, d_ptrs_a, dim, d_ipiv, d_info, cnt), -551);
  init_identity_ptr_batch_kernel<double2><<<cnt, 256, 0, g_stream>>>(cnt, dim, (double2 **)d_ptrs_inv);
  CUDA_OK(cudaGetLastError(), -552);
  int host_info = 0;
  CUBLAS_OK(cublasZgetrsBatched(g_cublas, CUBLAS_OP_N, dim, dim,
                                (const cuDoubleComplex * const *)d_ptrs_a, dim,
                                d_ipiv, d_ptrs_inv, dim, &host_info, cnt), -552);
  if (host_info != 0) return -553;

  if (compute_schur) {
    const cuDoubleComplex one64 = make_cuDoubleComplex(1.0, 0.0);
    const cuDoubleComplex zero64 = make_cuDoubleComplex(0.0, 0.0);
    CUBLAS_OK(cublasZgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                                 &one64, (const cuDoubleComplex * const *)d_ptrs_ep, dim,
                                 (const cuDoubleComplex * const *)d_ptrs_inv, dim,
                                 &zero64, d_ptrs_eup, dim, cnt), -555);
    CUBLAS_OK(cublasZgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                                 &one64, (const cuDoubleComplex * const *)d_ptrs_inv, dim,
                                 (const cuDoubleComplex * const *)d_ptrs_ec, dim,
                                 &zero64, d_ptrs_edn, dim, cnt), -555);
    CUBLAS_OK(cublasZgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, dim, dim, dim,
                                 &one64, (const cuDoubleComplex * const *)d_ptrs_eup, dim,
                                 (const cuDoubleComplex * const *)d_ptrs_ec, dim,
                                 &zero64, d_ptrs_sc, dim, cnt), -555);
  }
  return 0;
}

// ---------------------------------------------------------------------------
// P2 (block_3d): Compact 3D Cluster Block Jacobi Kernels
// ---------------------------------------------------------------------------
__global__ void assemble_block3d_pairs_f32_kernel(
    int na, int n_pairs, int b_pad, int lmaxmax, int qmax, int d_stride, int g_stride,
    int use_rtaylor, int use_dtaylor,
    const int *__restrict__ g_ch_l,
    const int *__restrict__ g_ch_m,
    const int *__restrict__ g_l_d_off,
    const int *__restrict__ g_m_g_off,
    const int *__restrict__ atom_q,
    const float2 *__restrict__ atom_tl,
    const PairDesc *__restrict__ pairs,
    const float2 *__restrict__ pairs_taylor,
    const float *__restrict__ d_table,
    const float *__restrict__ dp_table,
    const float2 *__restrict__ g_table,
    const float2 *__restrict__ gp_table,
    const int *__restrict__ pair_blk,
    const int *__restrict__ pair_dst,
    const int *__restrict__ pair_src,
    const int *__restrict__ pair_r0,
    const int *__restrict__ pair_c0,
    float2 *__restrict__ mats) {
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

  int p = blockIdx.x;
  if (p >= n_pairs) return;
  int b = pair_blk[p];
  int dst = pair_dst[p];
  int src = pair_src[p];
  int r0 = pair_r0[p];
  int c0 = pair_c0[p];
  int qk = atom_q[dst];
  int qj = atom_q[src];
  float2 *out_blk = mats + ((size_t)b * b_pad * b_pad) + (size_t)c0 * b_pad + r0;

  assemble_pair_block_from_tables_f32(
      dst, src, na, qk, qj, lmaxmax, qmax, d_stride, g_stride,
      use_rtaylor != 0, use_dtaylor != 0, true,
      sm_ch_l, sm_ch_m, sm_d_off, sm_m_g_off,
      atom_tl, pairs, pairs_taylor, d_table, dp_table, g_table, gp_table,
      sm_ephi, out_blk, b_pad, tid, bdim);
}

__global__ void block3d_gather_f32_kernel(
    int n, int nact, int nrhs, int n_blk, int b_pad,
    const int *__restrict__ map,
    const float2 *__restrict__ x_in,
    float2 *__restrict__ buf_in) {
  int b = blockIdx.x;
  if (b >= n_blk) return;
  for (int rl = threadIdx.x; rl < b_pad; rl += blockDim.x) {
    int gr = map[(size_t)b * b_pad + rl];
    if (gr >= 0) {
      for (int ir = 0; ir < nact; ++ir) {
        buf_in[((size_t)b * nrhs + ir) * b_pad + rl] = x_in[(size_t)ir * n + gr];
      }
    } else {
      for (int ir = 0; ir < nact; ++ir) {
        buf_in[((size_t)b * nrhs + ir) * b_pad + rl] = make_float2(0.0f, 0.0f);
      }
    }
  }
}

__global__ void block3d_scatter_f32_kernel(
    int n, int nact, int nrhs, int n_blk, int b_pad,
    const int *__restrict__ map,
    const float2 *__restrict__ buf_out,
    float2 *__restrict__ x_out) {
  int b = blockIdx.x;
  if (b >= n_blk) return;
  for (int rl = threadIdx.x; rl < b_pad; rl += blockDim.x) {
    int gr = map[(size_t)b * b_pad + rl];
    if (gr >= 0) {
      for (int ir = 0; ir < nact; ++ir) {
        x_out[(size_t)ir * n + gr] = buf_out[((size_t)b * nrhs + ir) * b_pad + rl];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// P3 (poly_near): Matrix-Free Near-Shell Polynomial Horner Step
// y = b + omega * (y - A_near * y)
// ---------------------------------------------------------------------------
__global__ void p3_horner_step_f32_kernel(
    size_t count, float omega,
    const float2 *__restrict__ b,
    const float2 *__restrict__ tmp,
    float2 *__restrict__ y) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float2 bv = b[i];
  float2 tv = tmp[i];
  float2 yv = y[i];
  y[i] = make_float2(fmaf(omega, yv.x - tv.x, bv.x), fmaf(omega, yv.y - tv.y, bv.y));
}

} // namespace gmres_gpu
