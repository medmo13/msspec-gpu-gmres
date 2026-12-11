// GPU matrix-free restarted GMRES solver for MsSpec PED multiple scattering.
// Only GMRES is implemented or named in this file.

#include "gmres_common.cuh"
#include "kernels_matvec.cuh"
#include "precond_gpu.cuh"
#include "post_gpu.cuh"
#include <random>

namespace gmres_gpu {

template <typename KernelPtr>
inline int ensure_max_smem(KernelPtr kptr, int smem_bytes) {
  if (smem_bytes <= 48 * 1024) return 0;
  static std::unordered_map<const void *, int> s_max_smem;
  static pthread_mutex_t s_smem_mtx = PTHREAD_MUTEX_INITIALIZER;
  const void *key = (const void *)kptr;
  pthread_mutex_lock(&s_smem_mtx);
  int prev = s_max_smem[key];
  if (smem_bytes > prev) {
    cudaError_t err = cudaFuncSetAttribute(
        kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (err != cudaSuccess) {
      pthread_mutex_unlock(&s_smem_mtx);
      fprintf(stderr, "GPU_GMRES cudaFuncSetAttribute(%d) failed: %s\n",
              smem_bytes, cudaGetErrorString(err));
      return -521;
    }
    s_max_smem[key] = smem_bytes;
  }
  pthread_mutex_unlock(&s_smem_mtx);
  return 0;
}

inline int get_sm_count() {
  static int s_sm_count = 0;
  if (s_sm_count <= 0) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess && v > 0) {
      s_sm_count = v;
    } else {
      s_sm_count = 16;
    }
  }
  return s_sm_count;
}

inline int choose_n_threads(int work_items) {
  int hw = (int)std::thread::hardware_concurrency();
  if (hw <= 0) hw = 8;
  return std::max(1, std::min(hw, std::min(14, work_items)));
}

template <typename Fn>
inline void parallel_for_range(int begin, int end, Fn &&fn) {
  int total = end - begin;
  if (total <= 0) return;
  int nt = choose_n_threads(total);
  if (nt <= 1) {
    fn(begin, end);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve((size_t)nt - 1);
  for (int t = 1; t < nt; ++t) {
    int b = begin + (int)(((int64_t)total * t) / nt);
    int e = begin + (int)(((int64_t)total * (t + 1)) / nt);
    threads.emplace_back([&, b, e]() { fn(b, e); });
  }
  int e0 = begin + (int)(((int64_t)total) / nt);
  fn(begin, e0);
  for (auto &th : threads) th.join();
}

template <bool ADD_IDENTITY, bool USE_CSR, bool USE_TAYLOR, int R_TILE>
inline const void *get_k3_reg_ptr() {
  return (const void *)k3_axial_reg_f32_kernel<ADD_IDENTITY, USE_CSR, USE_TAYLOR, R_TILE>;
}

template <bool ADD_IDENTITY, bool USE_CSR, bool USE_TAYLOR, int CH_PER_THREAD, int R_TILE>
inline const void *get_k3_large_ptr() {
  return (const void *)k3_axial_large_q_reg_f32_kernel<ADD_IDENTITY, USE_CSR, USE_TAYLOR, CH_PER_THREAD, R_TILE>;
}

template <bool USE_CSR, bool USE_TAYLOR>
inline int query_k3_cap(int qmax, int lmaxmax, int nrhs) {
  auto rs = [](int rt) { return (rt % 2 == 0) ? (rt + 1) : rt; };
  int max_blks = 1;
  if (qmax <= 256) {
    int bdim = (qmax <= 64) ? 64 : ((qmax <= 128) ? 128 : 256);
    int rt = 1;
    for (int cand : {10, 8, 7, 6, 5, 4, 3, 2, 1}) {
      int sm = (2 * qmax * rs(cand) + (lmaxmax + 1)) * (int)sizeof(float2);
      if (cand <= nrhs && sm <= 48 * 1024) { rt = cand; break; }
    }
    int smem_bytes = (2 * qmax * rs(rt) + (lmaxmax + 1)) * (int)sizeof(float2);
    const void *kptr = nullptr;
    switch (rt) {
      case 10: kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 10>(); break;
      case 8:  kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 8>(); break;
      case 7:  kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 7>(); break;
      case 6:  kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 6>(); break;
      case 5:  kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 5>(); break;
      case 4:  kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 4>(); break;
      case 3:  kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 3>(); break;
      case 2:  kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 2>(); break;
      default: kptr = get_k3_reg_ptr<true, USE_CSR, USE_TAYLOR, 1>(); break;
    }
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, kptr, bdim, (size_t)smem_bytes);
  } else {
    int ch_need = (qmax + 255) / 256;
    int sm_min = (2 * qmax + (lmaxmax + 1)) * (int)sizeof(float2);
    if (ch_need <= 5 && sm_min <= 96 * 1024) {
      int max_rt = (ch_need == 5) ? 5 : ((ch_need == 4) ? 7 : 10);
      int rt = 1;
      for (int cand : {10, 8, 7, 6, 5, 4, 3, 2, 1}) {
        int sm = (2 * qmax * rs(cand) + (lmaxmax + 1)) * (int)sizeof(float2);
        if (cand <= max_rt && cand <= nrhs && sm <= 96 * 1024) { rt = cand; break; }
      }
      int smem_bytes = (2 * qmax * rs(rt) + (lmaxmax + 1)) * (int)sizeof(float2);
      const void *kptr = nullptr;
      auto pick_rt_ch23 = [&](auto tag_ch) {
        constexpr int CH = decltype(tag_ch)::value;
        switch (rt) {
          case 10: return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 10>();
          case 8:  return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 8>();
          case 7:  return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 7>();
          case 6:  return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 6>();
          case 5:  return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 5>();
          case 4:  return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 4>();
          case 3:  return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 3>();
          case 2:  return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 2>();
          default: return get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, CH, 1>();
        }
      };
      if (ch_need == 2) kptr = pick_rt_ch23(std::integral_constant<int, 2>{});
      else if (ch_need == 3) kptr = pick_rt_ch23(std::integral_constant<int, 3>{});
      else if (ch_need == 4) {
        switch (rt) {
          case 7:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 4, 7>(); break;
          case 6:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 4, 6>(); break;
          case 5:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 4, 5>(); break;
          case 4:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 4, 4>(); break;
          case 3:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 4, 3>(); break;
          case 2:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 4, 2>(); break;
          default: kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 4, 1>(); break;
        }
      } else {
        switch (rt) {
          case 5:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 5, 5>(); break;
          case 4:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 5, 4>(); break;
          case 3:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 5, 3>(); break;
          case 2:  kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 5, 2>(); break;
          default: kptr = get_k3_large_ptr<true, USE_CSR, USE_TAYLOR, 5, 1>(); break;
        }
      }
      ensure_max_smem(kptr, smem_bytes);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, kptr, 256, (size_t)smem_bytes);
    } else {
      const void *kptr = (const void *)k3_axial_large_q_f32_kernel<true, USE_CSR>;
      ensure_max_smem(kptr, sm_min);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks, kptr, 256, (size_t)sm_min);
    }
  }
  return std::max(1, get_sm_count() * std::max(1, max_blks));
}

inline int compute_auto_split_j(int na, int nrhs, int qmax, int lmaxmax, bool use_csr, bool taylor) {
  if (na <= 1) return 1;
  int cap = 1;
  if (use_csr) {
    cap = taylor ? query_k3_cap<true, true>(qmax, lmaxmax, nrhs)
                 : query_k3_cap<true, false>(qmax, lmaxmax, nrhs);
  } else {
    cap = taylor ? query_k3_cap<false, true>(qmax, lmaxmax, nrhs)
                 : query_k3_cap<false, false>(qmax, lmaxmax, nrhs);
  }
  int max_sj = (na < 16) ? 8 : 4;
  int best_sj = 1;
  double best_score = 1.0e300;
  for (int sj = 1; sj <= max_sj; ++sj) {
    int waves = (na * sj + cap - 1) / cap;
    double score = ((double)waves / (double)sj) * (1.0 + 0.05 * (double)(sj - 1));
    if (score < best_score - 1.0e-12) {
      best_score = score;
      best_sj = sj;
    }
  }
  return best_sj;
}

inline int g_ws_na = 0;
inline int g_ws_nrhs = 0;
inline std::vector<int> g_ws_atom_q;
inline std::vector<int> g_ws_atom_base;
inline std::vector<double2> g_ws_x;

struct SolverGPU {
  int n = 0, na = 0, nrhs = 0, lmaxmax = 0, qmax = 0, ngcache = 0;
  double vk_re = 0.0, vk_im = 0.0;
  KernelKind kernel = K_K3_AXIAL_CACHED;
  bool is_k5_alias = false;
  PrecMode prec = PREC_MP32;
  PrecondKind precond = PC_TREE_GPU;
  OrthoKind ortho = ORTHO_REORTH_CLASSICAL;
  int split_j = 1;
  int rhs_tile = 8;

  // Device geometry / descriptors / LUTs
  int *d_atom_lmax = nullptr, *d_atom_q = nullptr, *d_atom_base = nullptr;
  int *d_row_atom = nullptr, *d_row_l = nullptr, *d_row_m = nullptr, *d_row_ch = nullptr;
  int *d_ch_l = nullptr, *d_ch_m = nullptr, *d_l_d_off = nullptr, *d_m_g_off = nullptr;
  float2 *d_atom_tl32 = nullptr;
  double2 *d_atom_tl64 = nullptr;

  std::vector<double> h_coords;
  std::vector<int> h_atom_lmax, h_atom_q, h_atom_base;
  std::vector<int> h_ch_l, h_ch_m, h_l_d_off, h_m_g_off;
  std::vector<cuDoubleComplex> h_atom_tl;
  std::vector<PairDesc> h_pairs32;
  std::vector<float2> h_pairs_taylor;
  std::vector<double> h_r_raw, h_rnn;
  WgntPosTransposed64 h_wgnt_T;

  // K3_v2 / K0 cached tables (packed G_ax + optional 1st-order Taylor derivs)
  int n_r = 0, n_th = 0, d_stride = 0, g_stride = 0;
  int use_rtaylor = 0, use_dtaylor = 0;
  PairDesc *d_pairs32 = nullptr;
  float2 *d_pairs_taylor = nullptr;
  PairDescF64 *d_pairs64 = nullptr;
  float *d_dtable32 = nullptr, *d_dptable32 = nullptr;
  float2 *d_gtable32 = nullptr, *d_gptable32 = nullptr;
  double *d_dtable64 = nullptr;
  double2 *d_gtable64 = nullptr;
  float2 *d_partial32 = nullptr;

  // K2 on-the-fly axial buffers
  double *d_coords = nullptr;
  std::vector<int> h_m_pos_off;
  std::vector<float> h_wgnt32;
  int *d_m_pos_off = nullptr;
  float *d_wgnt32 = nullptr;

  // K4 displacement-grouped GEMM + low-M tail buffers
  int q_pad = 0;
  int n_k4_grps = 0, k4_pairs_grouped = 0, k4_pairs_total = 0;
  bool k4_cache_blocks = true;
  int k4_tail_nnz = 0;
  int k4_blk_stride = 0;
  int k4_max_tile_grps = 0;
  int *d_k4_tail_off = nullptr, *d_k4_tail_col = nullptr;
  PairDesc *d_k4_tail_pairs = nullptr;
  float2 *d_k4_tail_taylor = nullptr;
  PairDesc *d_k4_rep_pairs = nullptr;
  float *d_k4_dtable32 = nullptr;
  float2 *d_k4_gtable32 = nullptr;
  float2 *d_k4_blk_c32 = nullptr;
  __half *d_k4_blk_re_h = nullptr, *d_k4_blk_im_h = nullptr;
  float *d_k4_blk_scale = nullptr;
  float2 *d_k4_xpack32 = nullptr, *d_k4_ypack32 = nullptr;
  __half *d_k4_x_re_h = nullptr, *d_k4_x_im_h = nullptr;
  float *d_k4_y_re = nullptr, *d_k4_y_im = nullptr;
  unsigned int *d_x_max_bits = nullptr;
  struct K4Bucket {
    int m_bucket = 0;
    int batch_cnt = 0;
    std::vector<int> sg_local_gid;
    std::vector<int> sg_col0_base;
    void **d_A_ptrs = nullptr;
    void **d_A_im_ptrs = nullptr;
    struct PtrsByNact {
      void **d_B = nullptr;
      void **d_B_im = nullptr;
      void **d_C = nullptr;
      void **d_C_im = nullptr;
    };
    std::unordered_map<int, PtrsByNact> by_nact;
  };
  struct K4Tile {
    int grp_beg = 0;
    int n_grp = 0;
    int n_pairs = 0;
    int total_padded_pairs = 0;
    int *d_src = nullptr, *d_dst = nullptr, *d_sgn = nullptr, *d_col0 = nullptr, *d_rep_gid = nullptr;
    std::vector<K4Bucket> buckets;
  };
  std::vector<K4Tile> k4_tiles;

  // K5 attenuation pruning & per-shell L_eff truncation
  double prune_tau = 0.0, ltrunc_tau = 0.0;
  int outer_exact = 0;
  long long pairs_kept = 0, pairs_tot = 0;
  double mean_leff = 0.0;
  int *d_k5_csr_off = nullptr, *d_k5_csr_col = nullptr, *d_shell_leff = nullptr;
  PairDesc *d_k5_csr_pairs = nullptr;
  float2 *d_k5_csr_taylor = nullptr;

  // K1 tiled Gaunt buffers
  int slab_natoms = 1;
  std::vector<float2> h_slab_h, h_slab_y;
  std::vector<float> h_slab_att;
  float *d_gnt32 = nullptr;
  float2 *d_slab_h = nullptr, *d_slab_y = nullptr, *d_tile32 = nullptr;
  float *d_slab_att = nullptr;

  // P1 tree preconditioner
  int max_depth = 0, root = 0, tree_rtile32 = 8, tree_rtile64 = 4;
  int *d_atom_parent = nullptr;
  float2 *d_dinv32 = nullptr, *d_eup32 = nullptr, *d_edn32 = nullptr;
  double2 *d_dinv64 = nullptr, *d_eup64 = nullptr, *d_edn64 = nullptr;
  std::vector<int> h_chk_p0;
  std::vector<double2> h_chk_ep64, h_chk_ec64;
  struct DepthLevel {
    int n_nodes = 0;
    std::vector<int> h_nodes;
    int *d_nodes = nullptr;
    int n_parents = 0;
    int *d_parents = nullptr, *d_p_off = nullptr, *d_p_children = nullptr;
  };
  std::vector<DepthLevel> levels;

  // P2 compact 3D cluster block Jacobi preconditioner
  int p2_n_unif = 0, p2_b_pad = 0, p2_core_dim = 0;
  int *d_p2_map = nullptr, *d_p2_core_map = nullptr;
  float2 *d_p2_inv = nullptr, *d_p2_core_inv = nullptr;
  float2 *d_p2_buf_in = nullptr, *d_p2_buf_out = nullptr;
  float2 *d_p2_core_in = nullptr, *d_p2_core_out = nullptr;
  std::vector<int> h_chk_p2_core_map, h_chk_p2_unif_map;
  std::vector<float2> h_chk_p2_core_mat, h_chk_p2_unif_mats;

  // P3 near-shell polynomial preconditioner
  int p3_order = 1, p3_nnz = 0;
  float p3_omega = 1.0f;
  int *d_p3_csr_off = nullptr, *d_p3_csr_col = nullptr;
  PairDesc *d_p3_csr_pairs = nullptr;
  float2 *d_p3_csr_taylor = nullptr;
  float2 *d_p3_b32 = nullptr, *d_p3_tmp32 = nullptr;

  // CUDA Graph cache keyed by (d_in, d_out, nact)
  struct GraphKey {
    const void *in_ptr;
    void *out_ptr;
    int nact;
    bool operator==(const GraphKey &o) const {
      return in_ptr == o.in_ptr && out_ptr == o.out_ptr && nact == o.nact;
    }
  };
  struct GraphKeyHash {
    size_t operator()(const GraphKey &k) const {
      return (size_t)(((uintptr_t)k.in_ptr >> 4) ^ (((uintptr_t)k.out_ptr >> 4) * 1315423911ULL) ^ (size_t)k.nact);
    }
  };
  std::unordered_map<GraphKey, cudaGraphExec_t, GraphKeyHash> graph_cache;
  std::unordered_map<GraphKey, cudaGraphExec_t, GraphKeyHash> graph_cache_f32;
  std::unordered_map<GraphKey, bool, GraphKeyHash> graph_warmed_f32;

  // GMRES scratch
  float2 *d_x32 = nullptr, *d_y32 = nullptr;

  void cleanup() {
    auto dfree = [](auto *&p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    for (auto &kv : graph_cache) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    graph_cache.clear();
    for (auto &kv : graph_cache_f32) {
      if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    graph_cache_f32.clear();
    graph_warmed_f32.clear();
    dfree(d_atom_lmax); dfree(d_atom_q); dfree(d_atom_base);
    dfree(d_row_atom); dfree(d_row_l); dfree(d_row_m); dfree(d_row_ch);
    dfree(d_ch_l); dfree(d_ch_m); dfree(d_l_d_off); dfree(d_m_g_off);
    dfree(d_atom_tl32); dfree(d_atom_tl64);
    dfree(d_pairs32); dfree(d_pairs_taylor); dfree(d_pairs64);
    dfree(d_dtable32); dfree(d_dptable32);
    dfree(d_gtable32); dfree(d_gptable32);
    dfree(d_dtable64); dfree(d_gtable64);
    dfree(d_partial32);
    dfree(d_coords); dfree(d_m_pos_off); dfree(d_wgnt32);
    dfree(d_k4_tail_off); dfree(d_k4_tail_col); dfree(d_k4_tail_pairs); dfree(d_k4_tail_taylor);
    dfree(d_k4_rep_pairs); dfree(d_k4_dtable32); dfree(d_k4_gtable32);
    dfree(d_k4_blk_c32); dfree(d_k4_blk_re_h); dfree(d_k4_blk_im_h); dfree(d_k4_blk_scale);
    dfree(d_k4_xpack32); dfree(d_k4_ypack32);
    dfree(d_k4_x_re_h); dfree(d_k4_x_im_h); dfree(d_k4_y_re); dfree(d_k4_y_im);
    dfree(d_x_max_bits);
    for (auto &tl : k4_tiles) {
      dfree(tl.d_src); dfree(tl.d_dst); dfree(tl.d_sgn); dfree(tl.d_col0); dfree(tl.d_rep_gid);
      for (auto &bk : tl.buckets) {
        dfree(bk.d_A_ptrs); dfree(bk.d_A_im_ptrs);
        for (auto &kv : bk.by_nact) {
          dfree(kv.second.d_B); dfree(kv.second.d_B_im);
          dfree(kv.second.d_C); dfree(kv.second.d_C_im);
        }
        bk.by_nact.clear();
      }
    }
    k4_tiles.clear();
    dfree(d_k5_csr_off); dfree(d_k5_csr_col); dfree(d_shell_leff);
    dfree(d_k5_csr_pairs); dfree(d_k5_csr_taylor);
    dfree(d_gnt32); dfree(d_slab_h); dfree(d_slab_y); dfree(d_tile32); dfree(d_slab_att);
    dfree(d_atom_parent);
    dfree(d_dinv32); dfree(d_eup32); dfree(d_edn32);
    dfree(d_dinv64); dfree(d_eup64); dfree(d_edn64);
    for (auto &lv : levels) {
      dfree(lv.d_nodes); dfree(lv.d_parents); dfree(lv.d_p_off); dfree(lv.d_p_children);
    }
    levels.clear();
    dfree(d_p2_map); dfree(d_p2_core_map);
    dfree(d_p2_inv); dfree(d_p2_core_inv);
    dfree(d_p2_buf_in); dfree(d_p2_buf_out);
    dfree(d_p2_core_in); dfree(d_p2_core_out);
    dfree(d_p3_csr_off); dfree(d_p3_csr_col); dfree(d_p3_csr_pairs); dfree(d_p3_csr_taylor);
    dfree(d_p3_b32); dfree(d_p3_tmp32);
    dfree(d_x32); dfree(d_y32);
  }

  ~SolverGPU() { cleanup(); }

  int init_matvec(
      int n_, int na_, int nrhs_, int lmaxmax_, int qmax_, int ngcache_,
      double vk_re_, double vk_im_,
      const double *coords, const int *atom_lmax, const int *atom_q, const int *atom_base,
      const cuDoubleComplex *atom_tl, const double *gntab, KernelKind kern, PrecMode pm,
      bool check_mv_exact = false) {
    n = n_; na = na_; nrhs = nrhs_; lmaxmax = lmaxmax_; qmax = qmax_; ngcache = ngcache_;
    vk_re = vk_re_; vk_im = vk_im_; kernel = kern; prec = pm;

    h_coords.assign(coords, coords + 3 * na);
    h_atom_lmax.assign(atom_lmax, atom_lmax + na);
    h_atom_q.assign(atom_q, atom_q + na);
    h_atom_base.assign(atom_base, atom_base + na);
    size_t tl_cnt = (size_t)(lmaxmax + 1) * na;
    h_atom_tl.assign(atom_tl, atom_tl + tl_cnt);

    CUDA_OK(cudaMalloc(&d_atom_lmax, na * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_atom_q, na * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_atom_base, na * sizeof(int)), -500);
    CUDA_OK(cudaMemcpyAsync(d_atom_lmax, atom_lmax, na * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_atom_q, atom_q, na * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_atom_base, atom_base, na * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);

    std::vector<int> ra(n), rl(n), rm(n), rch(n);
    for (int i = 0; i < na; ++i) {
      int b = atom_base[i];
      int lm = atom_lmax[i];
      int ch = 0;
      for (int l = 0; l <= lm; ++l) {
        for (int m = -l; m <= l; ++m) {
          ra[b + ch] = i; rl[b + ch] = l; rm[b + ch] = m; rch[b + ch] = ch;
          ++ch;
        }
      }
    }
    CUDA_OK(cudaMalloc(&d_row_atom, n * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_row_l, n * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_row_m, n * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_row_ch, n * sizeof(int)), -500);
    CUDA_OK(cudaMemcpyAsync(d_row_atom, ra.data(), n * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_row_l, rl.data(), n * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_row_m, rm.data(), n * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_row_ch, rch.data(), n * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);

    // Build shared LUTs (ch -> l, ch -> m, l -> d_off, m -> g_pack_off)
    h_ch_l.resize(qmax);
    h_ch_m.resize(qmax);
    {
      int ch = 0;
      for (int l = 0; l <= lmaxmax; ++l) {
        for (int m = -l; m <= l; ++m) {
          h_ch_l[ch] = l;
          h_ch_m[ch] = m;
          ++ch;
        }
      }
    }
    h_l_d_off.resize(lmaxmax + 1);
    for (int l = 0; l <= lmaxmax; ++l) h_l_d_off[l] = d_shell_offset(l);
    d_stride = d_shell_offset(lmaxmax + 1);
    g_stride = compute_g_pack_offsets(lmaxmax, h_m_g_off);

    CUDA_OK(cudaMalloc(&d_ch_l, qmax * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_ch_m, qmax * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_l_d_off, (lmaxmax + 1) * sizeof(int)), -500);
    CUDA_OK(cudaMalloc(&d_m_g_off, (2 * lmaxmax + 1) * sizeof(int)), -500);
    CUDA_OK(cudaMemcpyAsync(d_ch_l, h_ch_l.data(), qmax * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_ch_m, h_ch_m.data(), qmax * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_l_d_off, h_l_d_off.data(), (lmaxmax + 1) * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);
    CUDA_OK(cudaMemcpyAsync(d_m_g_off, h_m_g_off.data(), (2 * lmaxmax + 1) * sizeof(int), cudaMemcpyHostToDevice, g_stream), -500);

    std::vector<float2> tl32(tl_cnt);
    for (size_t i = 0; i < tl_cnt; ++i) tl32[i] = make_float2((float)atom_tl[i].x, (float)atom_tl[i].y);
    CUDA_OK(cudaMalloc(&d_atom_tl32, tl_cnt * sizeof(float2)), -500);
    CUDA_OK(cudaMemcpyAsync(d_atom_tl32, tl32.data(), tl_cnt * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -500);
    if (prec != PREC_MP32) {
      CUDA_OK(cudaMalloc(&d_atom_tl64, tl_cnt * sizeof(double2)), -500);
      CUDA_OK(cudaMemcpyAsync(d_atom_tl64, atom_tl, tl_cnt * sizeof(double2), cudaMemcpyHostToDevice, g_stream), -500);
    }

    CUDA_OK(cudaMalloc(&d_x32, (size_t)n * nrhs * sizeof(float2)), -500);
    CUDA_OK(cudaMalloc(&d_y32, (size_t)n * nrhs * sizeof(float2)), -500);

    pairs_tot = (long long)na * (long long)std::max(na - 1, 0);
    pairs_kept = pairs_tot;
    mean_leff = (double)lmaxmax;

    prune_tau = env_double("MSSPEC_GPU_GMRES_PRUNE_TAU", is_k5_alias ? 5.0e-3 : 0.0);
    ltrunc_tau = env_double("MSSPEC_GPU_GMRES_LTRUNC_TAU", is_k5_alias ? 1.0e-2 : 0.0);
    {
      const char *oe_env = getenv("MSSPEC_GPU_GMRES_OUTER_EXACT");
      if (oe_env && *oe_env) {
        outer_exact = (atoi(oe_env) != 0) ? 1 : 0;
      } else {
        outer_exact = (kernel == K_K4_DISP_TF32 || kernel == K_K4_DISP_FP16 ||
                       prune_tau > 0.0 || ltrunc_tau > 0.0) ? 1 : 0;
      }
    }

    const char *sj_env = getenv("MSSPEC_GPU_GMRES_SPLITJ");
    if (sj_env && *sj_env) {
      split_j = std::max(1, std::min(16, atoi(sj_env)));
    } else {
      split_j = (na < 64) ? std::min(8, (64 + na - 1) / na) : 1;
    }

    // Dynamic rhs_tile leaving room for LUTs + ephi in <= 44 KiB smem
    const int lut_bytes = (lmaxmax + 1) * 8 + (2 * qmax + 3 * lmaxmax + 4) * 4;
    const int avail_bytes = 44 * 1024 - lut_bytes;
    rhs_tile = std::min(nrhs, std::max(1, avail_bytes / std::max(2 * qmax * 8, 1)));
    if (prec != PREC_MP32) {
      rhs_tile = std::min(rhs_tile, std::max(1, avail_bytes / std::max(2 * qmax * 16, 1)));
    }
    rhs_tile = std::min(rhs_tile, (16 * 256) / std::max(qmax, 1));
    rhs_tile = std::max(1, rhs_tile);

    if (kernel == K_K1_TILED_GAUNT) {
      size_t gnt_cnt = (size_t)(ngcache + 1) * qmax * qmax;
      std::vector<float> g32(gnt_cnt);
      for (size_t i = 0; i < gnt_cnt; ++i) g32[i] = (float)gntab[i];
      CUDA_OK(cudaMalloc(&d_gnt32, gnt_cnt * sizeof(float)), -500);
      CUDA_OK(cudaMemcpyAsync(d_gnt32, g32.data(), gnt_cnt * sizeof(float), cudaMemcpyHostToDevice, g_stream), -500);

      const size_t max_tile_bytes = 32ULL * 1024ULL * 1024ULL;
      size_t bytes_per_atom = (size_t)n * qmax * sizeof(float2);
      slab_natoms = std::max(1, std::min(na, (int)(max_tile_bytes / std::max<size_t>(bytes_per_atom, 1))));
      int l_str = 2 * lmaxmax + 1;
      int y_str = l_str * l_str;
      size_t npairs = (size_t)na * slab_natoms;
      h_slab_h.resize(npairs * l_str);
      h_slab_y.resize(npairs * y_str);
      h_slab_att.resize(npairs);
      CUDA_OK(cudaMalloc(&d_slab_h, npairs * l_str * sizeof(float2)), -500);
      CUDA_OK(cudaMalloc(&d_slab_y, npairs * y_str * sizeof(float2)), -500);
      CUDA_OK(cudaMalloc(&d_slab_att, npairs * sizeof(float)), -500);
      CUDA_OK(cudaMalloc(&d_tile32, (size_t)n * slab_natoms * qmax * sizeof(float2)), -500);
      return 0;
    }

    if (kernel == K_K2_AXIAL_ONTHEFLY && prec == PREC_MP32) {
      CUDA_OK(cudaMalloc(&d_coords, (size_t)3 * na * sizeof(double)), -503);
      CUDA_OK(cudaMemcpyAsync(d_coords, coords, (size_t)3 * na * sizeof(double), cudaMemcpyHostToDevice, g_stream), -503);
      build_wgnt_pos_f32(lmaxmax, qmax, ngcache, gntab, h_m_pos_off, h_wgnt32);
      CUDA_OK(cudaMalloc(&d_m_pos_off, h_m_pos_off.size() * sizeof(int)), -503);
      CUDA_OK(cudaMalloc(&d_wgnt32, h_wgnt32.size() * sizeof(float)), -503);
      CUDA_OK(cudaMemcpyAsync(d_m_pos_off, h_m_pos_off.data(), h_m_pos_off.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -503);
      CUDA_OK(cudaMemcpyAsync(d_wgnt32, h_wgnt32.data(), h_wgnt32.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream), -503);
      if (split_j > 1) {
        CUDA_OK(cudaMalloc(&d_partial32, (size_t)split_j * n * nrhs * sizeof(float2)), -503);
      }
      return 0;
    }

    // Precompute transposed positive-m Gaunt weights once per init_matvec
    build_wgnt_pos_transposed_f64(lmaxmax, qmax, ngcache, gntab, h_m_g_off, h_wgnt_T);

    // Compute raw geometry for all off-diagonal directed pairs in parallel,
    // folding theta into [0, pi/2] via pi - theta symmetry and caching h_rnn[k].
    // Reuse identical (na, coords, dedup_tol) clustering across multi-energy calls.
    constexpr double kPi = 3.1415926535897932384626433832795;
    const size_t np_off = (size_t)na * (size_t)std::max(na - 1, 0);
    const char *dt_env = getenv("MSSPEC_GPU_GMRES_DEDUP_TOL");
    double dedup_tol = (dt_env && *dt_env) ? atof(dt_env) : (check_mv_exact ? 1.0e-8 : 2.0e-5);
    double taylor_tol = env_double("MSSPEC_GPU_GMRES_TAYLOR_TOL", 1.0e-4);

    struct CachedGeom32 {
      bool valid = false;
      int na = 0;
      double dedup_tol = 0.0;
      std::vector<double> coords;
      std::vector<double> r_raw, rnn, th_fold, phi_raw;
      std::vector<uint8_t> th_flip;
      std::vector<size_t> pair_idx_map;
      std::vector<int> pair_k_map, pair_j_map;
      bool clustered = false;
      double max_dr = 0.0, max_dth = 0.0;
      std::vector<double> uniq_r, uniq_th;
      std::vector<uint32_t> r_ids;
      std::vector<PairDesc> pairs32;
      std::vector<float2> pairs_taylor;
    };
    static CachedGeom32 s_geom_cache;

    bool geom_hit = s_geom_cache.valid && s_geom_cache.na == na &&
                    s_geom_cache.coords.size() == (size_t)3 * na &&
                    (na == 0 || memcmp(coords, s_geom_cache.coords.data(), (size_t)3 * na * sizeof(double)) == 0);
    std::vector<double> th_fold, phi_raw;
    std::vector<uint8_t> th_flip;
    std::vector<size_t> pair_idx_map;
    std::vector<int> pair_k_map, pair_j_map;

    if (geom_hit) {
      h_r_raw = s_geom_cache.r_raw;
      h_rnn = s_geom_cache.rnn;
      th_fold = s_geom_cache.th_fold;
      th_flip = s_geom_cache.th_flip;
      phi_raw = s_geom_cache.phi_raw;
      pair_idx_map = s_geom_cache.pair_idx_map;
      pair_k_map = s_geom_cache.pair_k_map;
      pair_j_map = s_geom_cache.pair_j_map;
    } else {
      h_r_raw.resize(np_off);
      h_rnn.assign(na, 1.0e300);
      th_fold.resize(np_off);
      phi_raw.resize(np_off);
      th_flip.resize(np_off);
      pair_idx_map.resize(np_off);
      pair_k_map.resize(np_off);
      pair_j_map.resize(np_off);
      if (na > 1) {
        parallel_for_range(0, na, [&](int k_beg, int k_end) {
          for (int k = k_beg; k < k_end; ++k) {
            double xk = coords[3 * k + 0], yk = coords[3 * k + 1], zk = coords[3 * k + 2];
            double rnn = 1.0e300;
            size_t p = (size_t)k * (size_t)(na - 1);
            for (int j = 0; j < na; ++j) {
              if (k == j) continue;
              double dx = xk - coords[3 * j + 0];
              double dy = yk - coords[3 * j + 1];
              double dz = zk - coords[3 * j + 2];
              double r = sqrt(dx * dx + dy * dy + dz * dz);
              if (r < rnn) rnn = r;
              double ct = std::max(-1.0, std::min(1.0, dz / r));
              double th = acos(ct);
              bool flip = (th > 0.5 * kPi);
              h_r_raw[p] = r;
              th_fold[p] = flip ? std::max(0.0, kPi - th) : th;
              th_flip[p] = flip ? 1 : 0;
              phi_raw[p] = atan2(dy, dx);
              pair_idx_map[p] = (size_t)k * na + j;
              pair_k_map[p] = k;
              pair_j_map[p] = j;
              ++p;
            }
            h_rnn[k] = rnn;
          }
        });
      }
      s_geom_cache.valid = true;
      s_geom_cache.na = na;
      s_geom_cache.clustered = false;
      s_geom_cache.coords.assign(coords, coords + (size_t)3 * na);
      s_geom_cache.r_raw = h_r_raw;
      s_geom_cache.rnn = h_rnn;
      s_geom_cache.th_fold = th_fold;
      s_geom_cache.th_flip = th_flip;
      s_geom_cache.phi_raw = phi_raw;
      s_geom_cache.pair_idx_map = pair_idx_map;
      s_geom_cache.pair_k_map = pair_k_map;
      s_geom_cache.pair_j_map = pair_j_map;
    }

    // Build FP32 clustered tables + optional 1st-order Taylor derivatives
    // Default dedup_tol = 2.0e-5 collapses REAL*4 SYM_AT jitter onto crystal shells;
    // check_mv_exact uses 1.0e-8 unless MSSPEC_GPU_GMRES_DEDUP_TOL overrides it.
    if (prec == PREC_MP32 || prec == PREC_MP32_REF) {
      std::vector<double> uniq_r, uniq_th;
      std::vector<uint32_t> r_ids;
      double max_dr = 0.0, max_dth = 0.0;

      if (geom_hit && s_geom_cache.clustered && s_geom_cache.dedup_tol == dedup_tol) {
        uniq_r = s_geom_cache.uniq_r;
        uniq_th = s_geom_cache.uniq_th;
        r_ids = s_geom_cache.r_ids;
        max_dr = s_geom_cache.max_dr;
        max_dth = s_geom_cache.max_dth;
        n_r = (int)uniq_r.size();
        n_th = (int)uniq_th.size();
        use_rtaylor = (max_dr > taylor_tol && n_r <= 8192) ? 1 : 0;
        use_dtaylor = (max_dth > taylor_tol && n_th <= 8192) ? 1 : 0;
        h_pairs32 = s_geom_cache.pairs32;
        if (use_rtaylor != 0 || use_dtaylor != 0) {
          h_pairs_taylor = s_geom_cache.pairs_taylor;
        } else {
          h_pairs_taylor.clear();
        }
      } else {
        std::vector<double> r_deltas, th_deltas;
        std::vector<uint32_t> th_ids;
        {
          std::thread t_r([&]() { cluster_1d_tol(h_r_raw, dedup_tol, uniq_r, r_ids, r_deltas); });
          cluster_1d_tol(th_fold, dedup_tol, uniq_th, th_ids, th_deltas);
          t_r.join();
        }

        n_r = (int)uniq_r.size();
        n_th = (int)uniq_th.size();

        for (double v : r_deltas) max_dr = std::max(max_dr, fabs(v));
        for (double v : th_deltas) max_dth = std::max(max_dth, fabs(v));
        use_rtaylor = (max_dr > taylor_tol && n_r <= 8192) ? 1 : 0;
        use_dtaylor = (max_dth > taylor_tol && n_th <= 8192) ? 1 : 0;
        const bool store_taylor = ((max_dr > 0.0 || max_dth > 0.0) &&
                                   (n_r <= 8192 || n_th <= 8192));

        h_pairs32.assign((size_t)na * na, PairDesc{0u, 0u, 1.0f, 0.0f});
        std::vector<float2> pairs_taylor_all;
        if (store_taylor) {
          pairs_taylor_all.assign((size_t)na * na, make_float2(0.0f, 0.0f));
        }
        if (np_off > 0) {
          auto fill_pairs = [&](int p_beg, int p_end) {
            for (int p = p_beg; p < p_end; ++p) {
              size_t idx = pair_idx_map[p];
              uint32_t th_packed = th_ids[p] | (th_flip[p] ? 0x80000000u : 0u);
              double ph = phi_raw[p];
              h_pairs32[idx] = {r_ids[p], th_packed, (float)cos(ph), (float)sin(ph)};
              if (store_taylor) {
                pairs_taylor_all[idx] = make_float2((float)r_deltas[p], (float)th_deltas[p]);
              }
            }
          };
          if (np_off >= 8192) {
            parallel_for_range(0, (int)np_off, fill_pairs);
          } else {
            fill_pairs(0, (int)np_off);
          }
        }

        s_geom_cache.clustered = true;
        s_geom_cache.dedup_tol = dedup_tol;
        s_geom_cache.max_dr = max_dr;
        s_geom_cache.max_dth = max_dth;
        s_geom_cache.uniq_r = uniq_r;
        s_geom_cache.uniq_th = uniq_th;
        s_geom_cache.r_ids = r_ids;
        s_geom_cache.pairs32 = h_pairs32;
        s_geom_cache.pairs_taylor = pairs_taylor_all;

        if (use_rtaylor != 0 || use_dtaylor != 0) {
          h_pairs_taylor = std::move(pairs_taylor_all);
        } else {
          h_pairs_taylor.clear();
        }
      }

      const bool any_taylor = (use_rtaylor != 0 || use_dtaylor != 0);

      CUDA_OK(cudaMalloc(&d_pairs32, h_pairs32.size() * sizeof(PairDesc)), -501);
      CUDA_OK(cudaMemcpyAsync(d_pairs32, h_pairs32.data(), h_pairs32.size() * sizeof(PairDesc), cudaMemcpyHostToDevice, g_stream), -501);
      if (any_taylor) {
        CUDA_OK(cudaMalloc(&d_pairs_taylor, h_pairs_taylor.size() * sizeof(float2)), -501);
        CUDA_OK(cudaMemcpyAsync(d_pairs_taylor, h_pairs_taylor.data(), h_pairs_taylor.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -501);
      }

      // Build dtable32 (and dptable32) directly on GPU in FP64 SMEM (host fallback for lmax > 38)
      size_t d_alloc_elems = std::max<size_t>(1, (size_t)n_th * d_stride);
      CUDA_OK(cudaMalloc(&d_dtable32, d_alloc_elems * sizeof(float)), -501);
      if (use_dtaylor) {
        CUDA_OK(cudaMalloc(&d_dptable32, d_alloc_elems * sizeof(float)), -501);
      }
      if (n_th > 0) {
        const int M2 = 2 * lmaxmax + 1;
        const size_t d_smem = (size_t)(2 * M2 * M2 + M2 + 1) * sizeof(double);
        if (lmaxmax <= 38 && d_smem <= 96 * 1024) {
          double *d_uniq_th = nullptr;
          CUDA_OK(cudaMalloc(&d_uniq_th, (size_t)n_th * sizeof(double)), -501);
          CUDA_OK(cudaMemcpyAsync(d_uniq_th, uniq_th.data(), (size_t)n_th * sizeof(double), cudaMemcpyHostToDevice, g_stream), -501);
          if (use_dtaylor) {
            int rc_s = ensure_max_smem((const void *)build_dtable_f32_kernel<true>, (int)d_smem);
            if (rc_s != 0) { cudaFree(d_uniq_th); return rc_s; }
            build_dtable_f32_kernel<true><<<n_th, 256, d_smem, g_stream>>>(
                n_th, lmaxmax, d_stride, d_uniq_th, d_dtable32, d_dptable32);
          } else {
            int rc_s = ensure_max_smem((const void *)build_dtable_f32_kernel<false>, (int)d_smem);
            if (rc_s != 0) { cudaFree(d_uniq_th); return rc_s; }
            build_dtable_f32_kernel<false><<<n_th, 256, d_smem, g_stream>>>(
                n_th, lmaxmax, d_stride, d_uniq_th, d_dtable32, nullptr);
          }
          CUDA_OK(cudaGetLastError(), -501);
          cudaFree(d_uniq_th);
        } else {
          std::vector<float> d32((size_t)n_th * d_stride);
          std::vector<float> dp32;
          if (use_dtaylor) dp32.resize((size_t)n_th * d_stride);
          parallel_for_range(0, n_th, [&](int i_beg, int i_end) {
            WignerScratch wsc;
            std::vector<double> tmp_d(d_stride), tmp_dp;
            if (use_dtaylor) tmp_dp.resize(d_stride);
            for (int i = i_beg; i < i_end; ++i) {
              calc_wigner_d_fp64(lmaxmax, uniq_th[i], tmp_d.data(), wsc,
                                 use_dtaylor ? tmp_dp.data() : nullptr);
              for (int j = 0; j < d_stride; ++j) d32[(size_t)i * d_stride + j] = (float)tmp_d[j];
              if (use_dtaylor) {
                for (int j = 0; j < d_stride; ++j) dp32[(size_t)i * d_stride + j] = (float)tmp_dp[j];
              }
            }
          });
          CUDA_OK(cudaMemcpyAsync(d_dtable32, d32.data(), d32.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream), -501);
          if (use_dtaylor) {
            CUDA_OK(cudaMemcpyAsync(d_dptable32, dp32.data(), dp32.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream), -501);
          }
        }
      }

      // Build gtable32 (and gptable32) on GPU in FP64 -> FP32 output
      size_t g_alloc_elems = std::max<size_t>(1, (size_t)n_r * g_stride);
      CUDA_OK(cudaMalloc(&d_gtable32, g_alloc_elems * sizeof(float2)), -501);
      if (use_rtaylor) {
        CUDA_OK(cudaMalloc(&d_gptable32, g_alloc_elems * sizeof(float2)), -501);
      }
      std::vector<int> h_shell_leff;
      if (ltrunc_tau > 0.0 && n_r > 0) h_shell_leff.assign(n_r, lmaxmax);

      if (n_r > 0) {
        const int L1 = lmaxmax + 1;
        const int lms = 2 * lmaxmax;
        const int hlen = lms + 1;
        const int n_pos = h_wgnt_T.n_pos;
        double *d_uniq_r = nullptr;
        double2 *d_hl1 = nullptr, *d_dhl1 = nullptr, *d_hl1_tmp = nullptr;
        double *d_wgnt_T = nullptr;
        int *d_plmin = nullptr, *d_pnL = nullptr, *d_ppos = nullptr, *d_pneg = nullptr;
        auto free_g_tmp = [&]() {
          if (d_uniq_r) cudaFree(d_uniq_r);
          if (d_hl1) cudaFree(d_hl1);
          if (d_dhl1) cudaFree(d_dhl1);
          if (d_hl1_tmp) cudaFree(d_hl1_tmp);
          if (d_wgnt_T) cudaFree(d_wgnt_T);
          if (d_plmin) cudaFree(d_plmin);
          if (d_pnL) cudaFree(d_pnL);
          if (d_ppos) cudaFree(d_ppos);
          if (d_pneg) cudaFree(d_pneg);
        };
        if (cudaMalloc(&d_uniq_r, (size_t)n_r * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_hl1, (size_t)n_r * hlen * sizeof(double2)) != cudaSuccess ||
            cudaMalloc(&d_wgnt_T, h_wgnt_T.wgnt_T.size() * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&d_plmin, (size_t)n_pos * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&d_pnL, (size_t)n_pos * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&d_ppos, (size_t)n_pos * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&d_pneg, (size_t)n_pos * sizeof(int)) != cudaSuccess) {
          free_g_tmp(); return -501;
        }
        if (use_rtaylor) {
          if (cudaMalloc(&d_dhl1, (size_t)n_r * hlen * sizeof(double2)) != cudaSuccess ||
              cudaMalloc(&d_hl1_tmp, (size_t)n_r * hlen * sizeof(double2)) != cudaSuccess) {
            free_g_tmp(); return -501;
          }
        }
        cudaMemcpyAsync(d_uniq_r, uniq_r.data(), (size_t)n_r * sizeof(double), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_wgnt_T, h_wgnt_T.wgnt_T.data(), h_wgnt_T.wgnt_T.size() * sizeof(double), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_plmin, h_wgnt_T.pidx_lmin.data(), (size_t)n_pos * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pnL, h_wgnt_T.pidx_nL.data(), (size_t)n_pos * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_ppos, h_wgnt_T.pidx_pos_g.data(), (size_t)n_pos * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pneg, h_wgnt_T.pidx_neg_g.data(), (size_t)n_pos * sizeof(int), cudaMemcpyHostToDevice, g_stream);

        int hblk = 128, hgrid = (n_r + hblk - 1) / hblk;
        if (use_rtaylor) {
          build_hankel_f64_kernel<true><<<hgrid, hblk, 0, g_stream>>>(
              n_r, lms, vk_re, vk_im, d_uniq_r, d_hl1, d_dhl1, d_hl1_tmp);
        } else {
          build_hankel_f64_kernel<false><<<hgrid, hblk, 0, g_stream>>>(
              n_r, lms, vk_re, vk_im, d_uniq_r, d_hl1, nullptr, nullptr);
        }
        if (cudaGetLastError() != cudaSuccess) { free_g_tmp(); return -501; }

        dim3 ggrid((n_pos + 127) / 128, n_r);
        size_t g_smem = (size_t)(use_rtaylor ? 2 : 1) * hlen * sizeof(double2);
        if (use_rtaylor) {
          build_gtable_f32_kernel<true><<<ggrid, 128, g_smem, g_stream>>>(
              n_r, lmaxmax, n_pos, g_stride, d_hl1, d_dhl1, d_wgnt_T,
              d_plmin, d_pnL, d_ppos, d_pneg, d_gtable32, d_gptable32);
        } else {
          build_gtable_f32_kernel<false><<<ggrid, 128, g_smem, g_stream>>>(
              n_r, lmaxmax, n_pos, g_stride, d_hl1, nullptr, d_wgnt_T,
              d_plmin, d_pnL, d_ppos, d_pneg, d_gtable32, nullptr);
        }
        if (cudaGetLastError() != cudaSuccess) { free_g_tmp(); return -501; }
        free_g_tmp();

        if (ltrunc_tau > 0.0) {
          std::vector<double> max_tl(L1, 0.0);
          for (int a = 0; a < na; ++a) {
            for (int lt = 0; lt <= lmaxmax; ++lt) {
              cuDoubleComplex tv = atom_tl[(size_t)a * L1 + lt];
              max_tl[lt] = std::max(max_tl[lt], hypot(tv.x, tv.y));
            }
          }
          double max_tl_all = 0.0;
          for (int lt = 0; lt <= lmaxmax; ++lt) max_tl_all = std::max(max_tl_all, max_tl[lt]);
          if (max_tl_all <= 1.0e-15) {
            for (int lt = 0; lt <= lmaxmax; ++lt) max_tl[lt] = 1.0;
          }
          double *d_max_tl = nullptr;
          CUDA_OK(cudaMalloc(&d_max_tl, (size_t)L1 * sizeof(double)), -504);
          CUDA_OK(cudaMalloc(&d_shell_leff, (size_t)n_r * sizeof(int)), -504);
          CUDA_OK(cudaMemcpyAsync(d_max_tl, max_tl.data(), (size_t)L1 * sizeof(double), cudaMemcpyHostToDevice, g_stream), -504);
          compute_shell_leff_kernel<<<n_r, 256, (size_t)L1 * sizeof(double), g_stream>>>(
              n_r, lmaxmax, g_stride, ltrunc_tau, d_m_g_off, d_max_tl, d_gtable32, d_shell_leff);
          CUDA_OK(cudaGetLastError(), -504);
          cudaFree(d_max_tl);
          if (prune_tau > 0.0 || np_off > 0) {
            CUDA_OK(cudaMemcpyAsync(h_shell_leff.data(), d_shell_leff, (size_t)n_r * sizeof(int), cudaMemcpyDeviceToHost, g_stream), -504);
            CUDA_OK(cudaStreamSynchronize(g_stream), -504);
          }
        }
      }

      // Occupancy-aware split_j (unless MSSPEC_GPU_GMRES_SPLITJ is explicitly set)
      {
        const char *sj_env = getenv("MSSPEC_GPU_GMRES_SPLITJ");
        if (!sj_env || !*sj_env) {
          bool use_csr_primary = (prune_tau > 0.0 && na > 1);
          split_j = compute_auto_split_j(na, nrhs, qmax, lmaxmax, use_csr_primary, any_taylor);
        }
      }
      if (split_j > 1) {
        CUDA_OK(cudaMalloc(&d_partial32, (size_t)split_j * n * nrhs * sizeof(float2)), -501);
      }

      if (prune_tau > 0.0 && na > 1) {
        std::vector<int> k5_off(na + 1, 0), k5_col, row_cols;
        std::vector<PairDesc> k5_pairs;
        std::vector<float2> k5_taylor;
        k5_col.reserve(np_off);
        k5_pairs.reserve(np_off);
        if (any_taylor) k5_taylor.reserve(np_off);
        double leff_sum = 0.0;
        for (int k = 0; k < na; ++k) {
          int best_j = -1;
          double best_r = 1.0e300;
          row_cols.clear();
          for (int j = 0; j < na; ++j) {
            if (j == k) continue;
            size_t pidx = (size_t)k * (na - 1) + (j < k ? j : (j - 1));
            double r = h_r_raw[pidx];
            if (r < best_r) { best_r = r; best_j = j; }
            double w = exp(-vk_im * r) / std::max(vk_re * r, 1.0);
            if (w >= prune_tau) row_cols.push_back(j);
          }
          if (row_cols.empty() && best_j >= 0) row_cols.push_back(best_j);
          for (int j : row_cols) {
            k5_col.push_back(j);
            const size_t pfull = (size_t)k * na + j;
            const PairDesc &pd = h_pairs32[pfull];
            k5_pairs.push_back(pd);
            if (any_taylor) k5_taylor.push_back(h_pairs_taylor[pfull]);
            leff_sum += (!h_shell_leff.empty()) ? (double)h_shell_leff[pd.r_id] : (double)lmaxmax;
          }
          k5_off[k + 1] = (int)k5_col.size();
        }
        pairs_kept = (long long)k5_col.size();
        mean_leff = leff_sum / (double)std::max(pairs_kept, 1LL);
        CUDA_OK(cudaMalloc(&d_k5_csr_off, k5_off.size() * sizeof(int)), -504);
        CUDA_OK(cudaMalloc(&d_k5_csr_col, std::max<size_t>(k5_col.size(), 1) * sizeof(int)), -504);
        CUDA_OK(cudaMalloc(&d_k5_csr_pairs, std::max<size_t>(k5_pairs.size(), 1) * sizeof(PairDesc)), -504);
        CUDA_OK(cudaMemcpyAsync(d_k5_csr_off, k5_off.data(), k5_off.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -504);
        if (!k5_col.empty()) {
          CUDA_OK(cudaMemcpyAsync(d_k5_csr_col, k5_col.data(), k5_col.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -504);
          CUDA_OK(cudaMemcpyAsync(d_k5_csr_pairs, k5_pairs.data(), k5_pairs.size() * sizeof(PairDesc), cudaMemcpyHostToDevice, g_stream), -504);
          if (any_taylor) {
            CUDA_OK(cudaMalloc(&d_k5_csr_taylor, k5_taylor.size() * sizeof(float2)), -504);
            CUDA_OK(cudaMemcpyAsync(d_k5_csr_taylor, k5_taylor.data(), k5_taylor.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -504);
          }
        }
      } else if (ltrunc_tau > 0.0 && np_off > 0) {
        double leff_sum = 0.0;
        for (size_t p = 0; p < np_off; ++p) leff_sum += (double)h_shell_leff[r_ids[p]];
        mean_leff = leff_sum / (double)np_off;
      }

      if (kernel == K_K2_AXIAL_ONTHEFLY && prec == PREC_MP32_REF) {
        CUDA_OK(cudaMalloc(&d_coords, (size_t)3 * na * sizeof(double)), -503);
        CUDA_OK(cudaMemcpyAsync(d_coords, coords, (size_t)3 * na * sizeof(double), cudaMemcpyHostToDevice, g_stream), -503);
        build_wgnt_pos_f32(lmaxmax, qmax, ngcache, gntab, h_m_pos_off, h_wgnt32);
        CUDA_OK(cudaMalloc(&d_m_pos_off, h_m_pos_off.size() * sizeof(int)), -503);
        CUDA_OK(cudaMalloc(&d_wgnt32, h_wgnt32.size() * sizeof(float)), -503);
        CUDA_OK(cudaMemcpyAsync(d_m_pos_off, h_m_pos_off.data(), h_m_pos_off.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -503);
        CUDA_OK(cudaMemcpyAsync(d_wgnt32, h_wgnt32.data(), h_wgnt32.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream), -503);
      }

      if (kernel == K_K4_DISP_FP32 || kernel == K_K4_DISP_TF32 || kernel == K_K4_DISP_FP16) {
        q_pad = (qmax + 7) & ~7;
        k4_pairs_total = (int)np_off;
        double k4_tol = env_double("MSSPEC_GPU_GMRES_K4_TOL", 5.0e-4);
        int m_min = std::max(2, env_int("MSSPEC_GPU_GMRES_K4_MMIN", 8));
        int k4_cache_mib = std::max(16, env_int("MSSPEC_GPU_GMRES_K4_CACHE_MIB", 256));

        struct K4RawGrp {
          double mx = 0.0, my = 0.0, mz = 0.0;
          double sx = 0.0, sy = 0.0, sz = 0.0;
          std::vector<int> dst, src, sgn;
        };
        std::vector<K4RawGrp> raw_grps;
        double cell_h = std::max(k4_tol, 1.0e-6);
        double inv_h = 1.0 / cell_h;
        double tol2 = k4_tol * k4_tol;
        double dz_dead = 0.5 * k4_tol;
        struct CellKey {
          int64_t ix, iy, iz;
          bool operator==(const CellKey &o) const { return ix == o.ix && iy == o.iy && iz == o.iz; }
        };
        struct CellHash {
          size_t operator()(const CellKey &ck) const {
            return (size_t)((uint64_t)ck.ix * 73856093ULL ^ (uint64_t)ck.iy * 19349663ULL ^ (uint64_t)ck.iz * 83492791ULL);
          }
        };
        std::unordered_map<CellKey, std::vector<int>, CellHash> spatial_grid;
        spatial_grid.reserve(np_off / 4 + 16);

        auto find_match = [&](double vx, double vy, double vz) -> int {
          int64_t cx = (int64_t)floor(vx * inv_h);
          int64_t cy = (int64_t)floor(vy * inv_h);
          int64_t cz = (int64_t)floor(vz * inv_h);
          for (int64_t dx_i = -1; dx_i <= 1; ++dx_i) {
            for (int64_t dy_i = -1; dy_i <= 1; ++dy_i) {
              for (int64_t dz_i = -1; dz_i <= 1; ++dz_i) {
                auto it = spatial_grid.find({cx + dx_i, cy + dy_i, cz + dz_i});
                if (it == spatial_grid.end()) continue;
                for (int gid : it->second) {
                  double ddx = vx - raw_grps[gid].mx;
                  double ddy = vy - raw_grps[gid].my;
                  double ddz = vz - raw_grps[gid].mz;
                  if (ddx * ddx + ddy * ddy + ddz * ddz <= tol2) return gid;
                }
              }
            }
          }
          return -1;
        };

        for (size_t p = 0; p < np_off; ++p) {
          int k = pair_k_map[p], j = pair_j_map[p];
          double dx = coords[3 * k + 0] - coords[3 * j + 0];
          double dy = coords[3 * k + 1] - coords[3 * j + 1];
          double dz = coords[3 * k + 2] - coords[3 * j + 2];
          int sgn = 1;
          if (fabs(dx) > dz_dead) sgn = (dx > 0.0) ? 1 : -1;
          else if (fabs(dy) > dz_dead) sgn = (dy > 0.0) ? 1 : -1;
          else sgn = (dz >= 0.0) ? 1 : -1;
          double vx = sgn * dx, vy = sgn * dy, vz = sgn * dz;
          int gid = find_match(vx, vy, vz);
          if (gid < 0) {
            int gid_neg = find_match(-vx, -vy, -vz);
            if (gid_neg >= 0) {
              gid = gid_neg;
              sgn = -sgn;
              vx = -vx; vy = -vy; vz = -vz;
            }
          }
          if (gid < 0) {
            gid = (int)raw_grps.size();
            K4RawGrp ng;
            ng.mx = vx; ng.my = vy; ng.mz = vz;
            raw_grps.push_back(std::move(ng));
            CellKey ck{(int64_t)floor(vx * inv_h), (int64_t)floor(vy * inv_h), (int64_t)floor(vz * inv_h)};
            spatial_grid[ck].push_back(gid);
          }
          auto &rg = raw_grps[gid];
          rg.dst.push_back(k);
          rg.src.push_back(j);
          rg.sgn.push_back(sgn);
          rg.sx += vx; rg.sy += vy; rg.sz += vz;
        }

        std::vector<int> high_ids;
        std::vector<std::vector<int>> tail_cols(na);
        k4_pairs_grouped = 0;
        for (int gi = 0; gi < (int)raw_grps.size(); ++gi) {
          if ((int)raw_grps[gi].dst.size() >= m_min) {
            high_ids.push_back(gi);
            k4_pairs_grouped += (int)raw_grps[gi].dst.size();
          } else {
            for (size_t idx = 0; idx < raw_grps[gi].dst.size(); ++idx) {
              tail_cols[raw_grps[gi].dst[idx]].push_back(raw_grps[gi].src[idx]);
            }
          }
        }
        std::sort(high_ids.begin(), high_ids.end(), [&](int a, int b) {
          return raw_grps[a].dst.size() > raw_grps[b].dst.size();
        });
        n_k4_grps = (int)high_ids.size();

        // Low-M tail CSR
        std::vector<int> tail_off_h(na + 1, 0), tail_col_h;
        std::vector<PairDesc> tail_pairs_h;
        std::vector<float2> tail_taylor_h;
        for (int k = 0; k < na; ++k) {
          std::sort(tail_cols[k].begin(), tail_cols[k].end());
          for (int j : tail_cols[k]) {
            tail_col_h.push_back(j);
            size_t pfull = (size_t)k * na + j;
            tail_pairs_h.push_back(h_pairs32[pfull]);
            if (any_taylor) tail_taylor_h.push_back(h_pairs_taylor[pfull]);
          }
          tail_off_h[k + 1] = (int)tail_col_h.size();
        }
        k4_tail_nnz = (int)tail_col_h.size();
        if (k4_tail_nnz > 0) {
          CUDA_OK(cudaMalloc(&d_k4_tail_off, tail_off_h.size() * sizeof(int)), -505);
          CUDA_OK(cudaMalloc(&d_k4_tail_col, tail_col_h.size() * sizeof(int)), -505);
          CUDA_OK(cudaMalloc(&d_k4_tail_pairs, tail_pairs_h.size() * sizeof(PairDesc)), -505);
          CUDA_OK(cudaMemcpyAsync(d_k4_tail_off, tail_off_h.data(), tail_off_h.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -505);
          CUDA_OK(cudaMemcpyAsync(d_k4_tail_col, tail_col_h.data(), tail_col_h.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -505);
          CUDA_OK(cudaMemcpyAsync(d_k4_tail_pairs, tail_pairs_h.data(), tail_pairs_h.size() * sizeof(PairDesc), cudaMemcpyHostToDevice, g_stream), -505);
          if (any_taylor) {
            CUDA_OK(cudaMalloc(&d_k4_tail_taylor, tail_taylor_h.size() * sizeof(float2)), -505);
            CUDA_OK(cudaMemcpyAsync(d_k4_tail_taylor, tail_taylor_h.data(), tail_taylor_h.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -505);
          }
        }

        if (n_k4_grps > 0) {
          // Build exact (r, th, phi) tables for canonical +dr group reps
          std::vector<double> kr_raw(n_k4_grps), kth_raw(n_k4_grps), kphi_raw(n_k4_grps);
          for (int g = 0; g < n_k4_grps; ++g) {
            const auto &rg = raw_grps[high_ids[g]];
            double inv_m = 1.0 / (double)rg.dst.size();
            double mx = rg.sx * inv_m, my = rg.sy * inv_m, mz = rg.sz * inv_m;
            double r = sqrt(mx * mx + my * my + mz * mz);
            kr_raw[g] = r;
            kth_raw[g] = acos(std::max(-1.0, std::min(1.0, mz / r)));
            kphi_raw[g] = atan2(my, mx);
          }
          std::vector<double> uniq_kr, uniq_kth, kr_del, kth_del;
          std::vector<uint32_t> kr_id, kth_id;
          cluster_1d_tol(kr_raw, 1.0e-8, uniq_kr, kr_id, kr_del);
          cluster_1d_tol(kth_raw, 1.0e-8, uniq_kth, kth_id, kth_del);
          int k4_nr = (int)uniq_kr.size(), k4_nth = (int)uniq_kth.size();
          std::vector<PairDesc> k4_reps(n_k4_grps);
          for (int g = 0; g < n_k4_grps; ++g) {
            k4_reps[g] = {kr_id[g], kth_id[g], (float)cos(kphi_raw[g]), (float)sin(kphi_raw[g])};
          }
          std::vector<float> k4_d32((size_t)k4_nth * d_stride);
          {
            WignerScratch wsc;
            std::vector<double> td64(d_stride);
            for (int i = 0; i < k4_nth; ++i) {
              calc_wigner_d_fp64(lmaxmax, uniq_kth[i], td64.data(), wsc);
              for (int j = 0; j < d_stride; ++j) k4_d32[(size_t)i * d_stride + j] = (float)td64[j];
            }
          }
          std::vector<float2> k4_g32((size_t)k4_nr * g_stride);
          {
            GPackedScratch gsc;
            std::vector<double2> tg64(g_stride);
            for (int i = 0; i < k4_nr; ++i) {
              build_g_axial_packed_fp64(lmaxmax, vk_re, vk_im, uniq_kr[i],
                                        h_wgnt_T, g_stride, tg64.data(), gsc);
              for (int j = 0; j < g_stride; ++j) k4_g32[(size_t)i * g_stride + j] = make_float2((float)tg64[j].x, (float)tg64[j].y);
            }
          }
          CUDA_OK(cudaMalloc(&d_k4_rep_pairs, k4_reps.size() * sizeof(PairDesc)), -505);
          CUDA_OK(cudaMalloc(&d_k4_dtable32, k4_d32.size() * sizeof(float)), -505);
          CUDA_OK(cudaMalloc(&d_k4_gtable32, k4_g32.size() * sizeof(float2)), -505);
          CUDA_OK(cudaMemcpyAsync(d_k4_rep_pairs, k4_reps.data(), k4_reps.size() * sizeof(PairDesc), cudaMemcpyHostToDevice, g_stream), -505);
          CUDA_OK(cudaMemcpyAsync(d_k4_dtable32, k4_d32.data(), k4_d32.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream), -505);
          CUDA_OK(cudaMemcpyAsync(d_k4_gtable32, k4_g32.data(), k4_g32.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -505);

          // Split each group into <= 128 sub-groups and assign bucket size
          const int bucket_sizes[] = {8, 12, 16, 24, 32, 48, 64, 96, 128};
          struct RawSubGrp {
            int gid = 0;
            int m_bucket = 8;
            int start = 0;
            int len = 0;
          };
          std::vector<int> grp_sg_beg(n_k4_grps), grp_sg_end(n_k4_grps);
          std::vector<RawSubGrp> subgrps;
          for (int g = 0; g < n_k4_grps; ++g) {
            const auto &rg = raw_grps[high_ids[g]];
            int M = (int)rg.dst.size();
            grp_sg_beg[g] = (int)subgrps.size();
            int nsub = (M + 127) / 128;
            int pos = 0;
            for (int si = 0; si < nsub; ++si) {
              int len = (M - pos) / (nsub - si);
              int mb = 128;
              for (int cand : bucket_sizes) {
                if (cand >= len) { mb = cand; break; }
              }
              subgrps.push_back({g, mb, pos, len});
              pos += len;
            }
            grp_sg_end[g] = (int)subgrps.size();
          }

          k4_blk_stride = q_pad * q_pad;
          bool is_fp16 = (kernel == K_K4_DISP_FP16);
          size_t ws_bytes_per_pair = is_fp16
              ? (size_t)q_pad * nrhs * (2 * sizeof(__half) + 2 * sizeof(float))
              : (size_t)q_pad * nrhs * (2 * sizeof(float2));
          int max_ws_pairs = std::max(256, (int)((64ULL * 1024ULL * 1024ULL) / std::max<size_t>(ws_bytes_per_pair, 1)));
          size_t store_blk_bytes = is_fp16
              ? (size_t)k4_blk_stride * 2 * sizeof(__half)
              : (size_t)k4_blk_stride * sizeof(float2);
          k4_cache_blocks = ((size_t)n_k4_grps * store_blk_bytes <= (size_t)k4_cache_mib * 1024ULL * 1024ULL);
          k4_max_tile_grps = k4_cache_blocks ? n_k4_grps
              : std::max(1, (int)((64ULL * 1024ULL * 1024ULL) / std::max<size_t>(k4_blk_stride * sizeof(float2), 1)));

          // Pack contiguous group intervals [g0, g1) into tiles
          int g0 = 0;
          int max_tile_ws_pairs = 0;
          while (g0 < n_k4_grps) {
            int g1 = g0;
            int pad_acc = 0;
            while (g1 < n_k4_grps) {
              int gp = 0;
              for (int si = grp_sg_beg[g1]; si < grp_sg_end[g1]; ++si) gp += subgrps[si].m_bucket;
              if (g1 > g0 && (pad_acc + gp > max_ws_pairs || (!k4_cache_blocks && (g1 - g0 + 1) > k4_max_tile_grps))) {
                break;
              }
              pad_acc += gp;
              ++g1;
            }
            K4Tile tile;
            tile.grp_beg = g0;
            tile.n_grp = g1 - g0;

            std::vector<int> h_src, h_dst, h_sgn, h_col0, h_rgid;
            int col_cur = 0;
            for (int mb : bucket_sizes) {
              K4Bucket bk;
              bk.m_bucket = mb;
              for (int g = g0; g < g1; ++g) {
                const auto &rg = raw_grps[high_ids[g]];
                int local_g = k4_cache_blocks ? g : (g - g0);
                for (int si = grp_sg_beg[g]; si < grp_sg_end[g]; ++si) {
                  const auto &sg = subgrps[si];
                  if (sg.m_bucket != mb) continue;
                  bk.sg_local_gid.push_back(local_g);
                  bk.sg_col0_base.push_back(col_cur);
                  for (int p = 0; p < sg.len; ++p) {
                    int idx = sg.start + p;
                    h_src.push_back(rg.src[idx]);
                    h_dst.push_back(rg.dst[idx]);
                    h_sgn.push_back(rg.sgn[idx]);
                    h_col0.push_back(col_cur + p);
                    h_rgid.push_back(local_g);
                  }
                  col_cur += mb;
                }
              }
              if (!bk.sg_local_gid.empty()) {
                bk.batch_cnt = (int)bk.sg_local_gid.size();
                tile.buckets.push_back(std::move(bk));
              }
            }
            tile.n_pairs = (int)h_src.size();
            tile.total_padded_pairs = col_cur;
            max_tile_ws_pairs = std::max(max_tile_ws_pairs, tile.total_padded_pairs);
            CUDA_OK(cudaMalloc(&tile.d_src, tile.n_pairs * sizeof(int)), -505);
            CUDA_OK(cudaMalloc(&tile.d_dst, tile.n_pairs * sizeof(int)), -505);
            CUDA_OK(cudaMalloc(&tile.d_sgn, tile.n_pairs * sizeof(int)), -505);
            CUDA_OK(cudaMalloc(&tile.d_col0, tile.n_pairs * sizeof(int)), -505);
            CUDA_OK(cudaMalloc(&tile.d_rep_gid, tile.n_pairs * sizeof(int)), -505);
            CUDA_OK(cudaMemcpyAsync(tile.d_src, h_src.data(), tile.n_pairs * sizeof(int), cudaMemcpyHostToDevice, g_stream), -505);
            CUDA_OK(cudaMemcpyAsync(tile.d_dst, h_dst.data(), tile.n_pairs * sizeof(int), cudaMemcpyHostToDevice, g_stream), -505);
            CUDA_OK(cudaMemcpyAsync(tile.d_sgn, h_sgn.data(), tile.n_pairs * sizeof(int), cudaMemcpyHostToDevice, g_stream), -505);
            CUDA_OK(cudaMemcpyAsync(tile.d_col0, h_col0.data(), tile.n_pairs * sizeof(int), cudaMemcpyHostToDevice, g_stream), -505);
            CUDA_OK(cudaMemcpyAsync(tile.d_rep_gid, h_rgid.data(), tile.n_pairs * sizeof(int), cudaMemcpyHostToDevice, g_stream), -505);
            k4_tiles.push_back(std::move(tile));
            g0 = g1;
          }

          int n_blk_alloc = k4_cache_blocks ? n_k4_grps : k4_max_tile_grps;
          if (!is_fp16 || !k4_cache_blocks) {
            CUDA_OK(cudaMalloc(&d_k4_blk_c32, (size_t)n_blk_alloc * k4_blk_stride * sizeof(float2)), -505);
          }
          if (is_fp16) {
            CUDA_OK(cudaMalloc(&d_k4_blk_re_h, (size_t)n_blk_alloc * k4_blk_stride * sizeof(__half)), -505);
            CUDA_OK(cudaMalloc(&d_k4_blk_im_h, (size_t)n_blk_alloc * k4_blk_stride * sizeof(__half)), -505);
            CUDA_OK(cudaMalloc(&d_k4_blk_scale, (size_t)n_blk_alloc * sizeof(float)), -505);
            CUDA_OK(cudaMalloc(&d_k4_x_re_h, (size_t)max_tile_ws_pairs * nrhs * q_pad * sizeof(__half)), -505);
            CUDA_OK(cudaMalloc(&d_k4_x_im_h, (size_t)max_tile_ws_pairs * nrhs * q_pad * sizeof(__half)), -505);
            CUDA_OK(cudaMalloc(&d_k4_y_re, (size_t)max_tile_ws_pairs * nrhs * q_pad * sizeof(float)), -505);
            CUDA_OK(cudaMalloc(&d_k4_y_im, (size_t)max_tile_ws_pairs * nrhs * q_pad * sizeof(float)), -505);
            CUDA_OK(cudaMalloc(&d_x_max_bits, sizeof(unsigned int)), -505);
          } else {
            CUDA_OK(cudaMalloc(&d_k4_xpack32, (size_t)max_tile_ws_pairs * nrhs * q_pad * sizeof(float2)), -505);
            CUDA_OK(cudaMalloc(&d_k4_ypack32, (size_t)max_tile_ws_pairs * nrhs * q_pad * sizeof(float2)), -505);
          }

          if (k4_cache_blocks) {
            int smem_k4 = (lmaxmax + 1) * 8 + (2 * qmax + 3 * lmaxmax + 4) * 4;
            float2 *d_tmp_blk = d_k4_blk_c32;
            if (is_fp16) CUDA_OK(cudaMalloc(&d_tmp_blk, (size_t)n_k4_grps * k4_blk_stride * sizeof(float2)), -505);
            k4_build_blocks_f32_kernel<<<n_k4_grps, 256, smem_k4, g_stream>>>(
                na, n_k4_grps, 0, lmaxmax, qmax, q_pad, d_stride, g_stride,
                d_ch_l, d_ch_m, d_l_d_off, d_m_g_off, d_k4_rep_pairs, d_atom_tl32,
                d_k4_dtable32, d_k4_gtable32, d_tmp_blk);
            CUDA_OK(cudaGetLastError(), -505);
            if (is_fp16) {
              k4_c32_to_split_f16_scaled_kernel<<<n_k4_grps, 256, 0, g_stream>>>(
                  n_k4_grps, qmax, q_pad, d_tmp_blk, d_k4_blk_re_h, d_k4_blk_im_h, d_k4_blk_scale);
              CUDA_OK(cudaGetLastError(), -505);
              cudaStreamSynchronize(g_stream);
              cudaFree(d_tmp_blk);
            }
          }

          for (auto &tl : k4_tiles) {
            for (auto &bk : tl.buckets) {
              int bc = bk.batch_cnt;
              if (is_fp16) {
                std::vector<void *> ha_re(bc), ha_im(bc);
                for (int i = 0; i < bc; ++i) {
                  size_t off = (size_t)bk.sg_local_gid[i] * k4_blk_stride;
                  ha_re[i] = d_k4_blk_re_h + off;
                  ha_im[i] = d_k4_blk_im_h + off;
                }
                CUDA_OK(cudaMalloc(&bk.d_A_ptrs, bc * sizeof(void *)), -505);
                CUDA_OK(cudaMalloc(&bk.d_A_im_ptrs, bc * sizeof(void *)), -505);
                CUDA_OK(cudaMemcpyAsync(bk.d_A_ptrs, ha_re.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -505);
                CUDA_OK(cudaMemcpyAsync(bk.d_A_im_ptrs, ha_im.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -505);
              } else {
                std::vector<void *> ha(bc);
                for (int i = 0; i < bc; ++i) {
                  ha[i] = d_k4_blk_c32 + (size_t)bk.sg_local_gid[i] * k4_blk_stride;
                }
                CUDA_OK(cudaMalloc(&bk.d_A_ptrs, bc * sizeof(void *)), -505);
                CUDA_OK(cudaMemcpyAsync(bk.d_A_ptrs, ha.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -505);
              }
            }
          }
        }
      }
    }

    // Exact FP64 tables (cluster at 1e-8 so exact machine-level shells stay tight, parallelized)
    if (prec == PREC_FP64 || prec == PREC_MP32_REF) {
      std::vector<double> th_raw_unfolded(np_off);
      for (size_t p = 0; p < np_off; ++p) {
        th_raw_unfolded[p] = th_flip[p] ? (kPi - th_fold[p]) : th_fold[p];
      }
      std::vector<double> uniq_r64, uniq_th64, r_del64, th_del64;
      std::vector<uint32_t> r_id64, th_id64;
      {
        std::thread t_r([&]() { cluster_1d_tol(h_r_raw, 1.0e-13, uniq_r64, r_id64, r_del64); });
        cluster_1d_tol(th_raw_unfolded, 1.0e-13, uniq_th64, th_id64, th_del64);
        t_r.join();
      }
      int nr64 = (int)uniq_r64.size();
      int nth64 = (int)uniq_th64.size();
      if (prec == PREC_FP64) { n_r = nr64; n_th = nth64; }

      std::vector<PairDescF64> p64((size_t)na * na);
      for (size_t p = 0; p < np_off; ++p) {
        double ph = phi_raw[p];
        p64[pair_idx_map[p]] = {r_id64[p], th_id64[p], ph, cos(ph), sin(ph)};
      }
      std::vector<double> d64((size_t)nth64 * d_stride);
      parallel_for_range(0, nth64, [&](int i_beg, int i_end) {
        WignerScratch wsc;
        for (int i = i_beg; i < i_end; ++i) {
          calc_wigner_d_fp64(lmaxmax, uniq_th64[i], d64.data() + (size_t)i * d_stride, wsc);
        }
      });
      std::vector<double2> g64((size_t)nr64 * g_stride);
      parallel_for_range(0, nr64, [&](int i_beg, int i_end) {
        GPackedScratch gsc;
        for (int i = i_beg; i < i_end; ++i) {
          build_g_axial_packed_fp64(lmaxmax, vk_re, vk_im, uniq_r64[i],
                                    h_wgnt_T, g_stride, g64.data() + (size_t)i * g_stride, gsc);
        }
      });
      CUDA_OK(cudaMalloc(&d_pairs64, p64.size() * sizeof(PairDescF64)), -502);
      CUDA_OK(cudaMalloc(&d_dtable64, std::max<size_t>(1, d64.size()) * sizeof(double)), -502);
      CUDA_OK(cudaMalloc(&d_gtable64, std::max<size_t>(1, g64.size()) * sizeof(double2)), -502);
      CUDA_OK(cudaMemcpyAsync(d_pairs64, p64.data(), p64.size() * sizeof(PairDescF64), cudaMemcpyHostToDevice, g_stream), -502);
      if (!d64.empty()) CUDA_OK(cudaMemcpyAsync(d_dtable64, d64.data(), d64.size() * sizeof(double), cudaMemcpyHostToDevice, g_stream), -502);
      if (!g64.empty()) CUDA_OK(cudaMemcpyAsync(d_gtable64, g64.data(), g64.size() * sizeof(double2), cudaMemcpyHostToDevice, g_stream), -502);
    }

    return 0;
  }

  void build_bfs_levels(const std::vector<int> &p0, std::vector<int> &depth) {
    depth.assign(na, 0);
    std::vector<std::vector<int>> children(na);
    for (int i = 0; i < na; ++i) {
      if (i != root) children[p0[i]].push_back(i);
    }
    std::vector<int> q_bfs;
    q_bfs.push_back(root);
    max_depth = 0;
    for (size_t qi = 0; qi < q_bfs.size(); ++qi) {
      int u = q_bfs[qi];
      for (int v : children[u]) {
        depth[v] = depth[u] + 1;
        max_depth = std::max(max_depth, depth[v]);
        q_bfs.push_back(v);
      }
    }
  }

  int upload_bfs_levels(const std::vector<int> &p0, const std::vector<int> &depth) {
    CUDA_OK(cudaMalloc(&d_atom_parent, na * sizeof(int)), -510);
    CUDA_OK(cudaMemcpyAsync(d_atom_parent, p0.data(), na * sizeof(int), cudaMemcpyHostToDevice, g_stream), -510);

    levels.resize(max_depth + 1);
    for (int d = 1; d <= max_depth; ++d) {
      std::vector<int> d_nodes_h;
      std::unordered_map<int, std::vector<int>> parent_map;
      for (int i = 0; i < na; ++i) {
        if (i != root && depth[i] == d) {
          d_nodes_h.push_back(i);
          parent_map[p0[i]].push_back(i);
        }
      }
      levels[d].h_nodes = d_nodes_h;
      levels[d].n_nodes = (int)d_nodes_h.size();
      CUDA_OK(cudaMalloc(&levels[d].d_nodes, levels[d].n_nodes * sizeof(int)), -513);
      CUDA_OK(cudaMemcpyAsync(levels[d].d_nodes, d_nodes_h.data(), levels[d].n_nodes * sizeof(int), cudaMemcpyHostToDevice, g_stream), -513);

      std::vector<int> parents_h, p_off_h(1, 0), p_children_h;
      for (const auto &kv : parent_map) {
        parents_h.push_back(kv.first);
        for (int ch : kv.second) p_children_h.push_back(ch);
        p_off_h.push_back((int)p_children_h.size());
      }
      levels[d].n_parents = (int)parents_h.size();
      CUDA_OK(cudaMalloc(&levels[d].d_parents, levels[d].n_parents * sizeof(int)), -513);
      CUDA_OK(cudaMalloc(&levels[d].d_p_off, p_off_h.size() * sizeof(int)), -513);
      CUDA_OK(cudaMalloc(&levels[d].d_p_children, p_children_h.size() * sizeof(int)), -513);
      CUDA_OK(cudaMemcpyAsync(levels[d].d_parents, parents_h.data(), levels[d].n_parents * sizeof(int), cudaMemcpyHostToDevice, g_stream), -513);
      CUDA_OK(cudaMemcpyAsync(levels[d].d_p_off, p_off_h.data(), p_off_h.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -513);
      CUDA_OK(cudaMemcpyAsync(levels[d].d_p_children, p_children_h.data(), p_children_h.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -513);
    }
    tree_rtile32 = std::min(nrhs, std::max(1, (44 * 1024) / std::max(2 * qmax * (int)sizeof(float2), 1) - 1));
    tree_rtile32 = std::min(tree_rtile32, (16 * 256) / std::max(qmax, 1));
    tree_rtile32 = std::max(1, tree_rtile32);
    tree_rtile64 = std::min(nrhs, std::max(1, (44 * 1024) / std::max(2 * qmax * (int)sizeof(double2), 1) - 1));
    tree_rtile64 = std::min(tree_rtile64, (16 * 256) / std::max(qmax, 1));
    tree_rtile64 = std::max(1, tree_rtile64);
    return 0;
  }

  // Host-imported tree setup (used only when MSSPEC_GPU_GMRES_PRECOND=tree_gpu_host)
  int init_tree_host(const int *tree_parent, const int *tree_visit,
                     const cuDoubleComplex *dinv, const cuDoubleComplex *eup, const cuDoubleComplex *edn) {
    std::vector<int> p0(na), depth(na, 0);
    root = tree_visit[0] - 1;
    for (int i = 0; i < na; ++i) p0[i] = tree_parent[i] - 1;
    build_bfs_levels(p0, depth);
    int rc = upload_bfs_levels(p0, depth);
    if (rc != 0) return rc;

    size_t blk_cnt = (size_t)na * qmax * qmax;
    if (prec != PREC_FP64) {
      std::vector<float2> dinv32(blk_cnt), eup32(blk_cnt), edn32(blk_cnt);
      for (size_t i = 0; i < blk_cnt; ++i) {
        dinv32[i] = make_float2((float)dinv[i].x, (float)dinv[i].y);
        eup32[i] = make_float2((float)eup[i].x, (float)eup[i].y);
        edn32[i] = make_float2((float)edn[i].x, (float)edn[i].y);
      }
      CUDA_OK(cudaMalloc(&d_dinv32, blk_cnt * sizeof(float2)), -511);
      CUDA_OK(cudaMalloc(&d_eup32, blk_cnt * sizeof(float2)), -511);
      CUDA_OK(cudaMalloc(&d_edn32, blk_cnt * sizeof(float2)), -511);
      CUDA_OK(cudaMemcpyAsync(d_dinv32, dinv32.data(), blk_cnt * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -511);
      CUDA_OK(cudaMemcpyAsync(d_eup32, eup32.data(), blk_cnt * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -511);
      CUDA_OK(cudaMemcpyAsync(d_edn32, edn32.data(), blk_cnt * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -511);
    } else {
      CUDA_OK(cudaMalloc(&d_dinv64, blk_cnt * sizeof(double2)), -512);
      CUDA_OK(cudaMalloc(&d_eup64, blk_cnt * sizeof(double2)), -512);
      CUDA_OK(cudaMalloc(&d_edn64, blk_cnt * sizeof(double2)), -512);
      CUDA_OK(cudaMemcpyAsync(d_dinv64, dinv, blk_cnt * sizeof(double2), cudaMemcpyHostToDevice, g_stream), -512);
      CUDA_OK(cudaMemcpyAsync(d_eup64, eup, blk_cnt * sizeof(double2), cudaMemcpyHostToDevice, g_stream), -512);
      CUDA_OK(cudaMemcpyAsync(d_edn64, edn, blk_cnt * sizeof(double2), cudaMemcpyHostToDevice, g_stream), -512);
    }
    return 0;
  }

  // Host FP64 tree edge block assembly helper (O(na) edges; used for FP64 tree and CHECK_TREE)
  void compute_tree_edges_fp64(const double *gntab, const std::vector<int> &p0,
                               std::vector<double2> &ep64_h, std::vector<double2> &ec64_h) {
    (void)gntab;
    size_t q2 = (size_t)qmax * qmax;
    size_t blk_cnt = (size_t)na * q2;
    ep64_h.assign(blk_cnt, make_double2(0.0, 0.0));
    ec64_h.assign(blk_cnt, make_double2(0.0, 0.0));
    int L1 = lmaxmax + 1;
    std::vector<double> d_buf(d_stride);
    std::vector<double2> g_buf(g_stride);
    std::vector<double2> ephi(lmaxmax + 1);
    WignerScratch wsc;
    GPackedScratch gsc;

    auto fill_edge_64 = [&](int k, int j, double2 *out_blk) {
      double dx = h_coords[3 * k + 0] - h_coords[3 * j + 0];
      double dy = h_coords[3 * k + 1] - h_coords[3 * j + 1];
      double dz = h_coords[3 * k + 2] - h_coords[3 * j + 2];
      double r = sqrt(dx * dx + dy * dy + dz * dz);
      double th = acos(std::max(-1.0, std::min(1.0, dz / r)));
      double phi = atan2(dy, dx);
      calc_wigner_d_fp64(lmaxmax, th, d_buf.data(), wsc);
      build_g_axial_packed_fp64(lmaxmax, vk_re, vk_im, r,
                                h_wgnt_T, g_stride, g_buf.data(), gsc);
      for (int m = 0; m <= lmaxmax; ++m) ephi[m] = make_double2(cos(m * phi), sin(m * phi));
      int qk = h_atom_q[k], qj = h_atom_q[j];
      for (int jch = 0; jch < qj; ++jch) {
        int ls = h_ch_l[jch], ms = h_ch_m[jch];
        for (int kch = 0; kch < qk; ++kch) {
          int lt = h_ch_l[kch], mk = h_ch_m[kch];
          int mlim = std::min(lt, ls);
          double sr = 0.0, si = 0.0;
          for (int mrot = -mlim; mrot <= mlim; ++mrot) {
            int am = abs(mrot);
            double dt = d_buf[h_l_d_off[lt] + (mrot + lt) * (2 * lt + 1) + (mk + lt)];
            double ds = d_buf[h_l_d_off[ls] + (mrot + ls) * (2 * ls + 1) + (ms + ls)];
            double w = dt * ds;
            double2 gval = g_buf[h_m_g_off[mrot + lmaxmax] + (lt - am) * (L1 - am) + (ls - am)];
            sr += w * gval.x; si += w * gval.y;
          }
          double2 eps = ephi[abs(ms)]; if (ms < 0) eps.y = -eps.y;
          double2 epk = ephi[abs(mk)]; if (mk > 0) epk.y = -epk.y;
          double2 ph = cmul_h64(eps, epk);
          double2 val = cmul_h64(make_double2(sr, si), ph);
          cuDoubleComplex tlk = h_atom_tl[(size_t)k * L1 + lt];
          double2 cs = make_double2(kFourPi * tlk.y, -kFourPi * tlk.x);
          out_blk[(size_t)jch * qmax + kch] = cmul_h64(cs, val);
        }
      }
    };

    for (int c = 1; c < na; ++c) {
      fill_edge_64(p0[c], c, ep64_h.data() + (size_t)c * q2);
      fill_edge_64(c, p0[c], ec64_h.data() + (size_t)c * q2);
    }
  }

  // Pure-GPU tree setup: host Prim MST -> GPU edge block assembly -> batched GPU LU & Schur
  int init_tree_gpu(const double *gntab, bool save_chk = false) {
    root = 0;
    std::vector<int> p0(na, 0), visited(na, 0);
    std::vector<double> best(na, 1.0e300);
    best[0] = 0.0;
    for (int it = 0; it < na; ++it) {
      int site = -1;
      double d2min = 1.0e300;
      for (int j = 0; j < na; ++j) {
        if (!visited[j] && best[j] < d2min) {
          site = j;
          d2min = best[j];
        }
      }
      if (site < 0) return -548;
      visited[site] = 1;
      double xs = h_coords[3 * site + 0], ys = h_coords[3 * site + 1], zs = h_coords[3 * site + 2];
      for (int j = 0; j < na; ++j) {
        if (!visited[j]) {
          double dx = xs - h_coords[3 * j + 0];
          double dy = ys - h_coords[3 * j + 1];
          double dz = zs - h_coords[3 * j + 2];
          double d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < best[j]) {
            best[j] = d2;
            p0[j] = site;
          }
        }
      }
    }
    std::vector<int> depth;
    build_bfs_levels(p0, depth);
    int rc = upload_bfs_levels(p0, depth);
    if (rc != 0) return rc;

    if (save_chk) {
      h_chk_p0 = p0;
      compute_tree_edges_fp64(gntab, p0, h_chk_ep64, h_chk_ec64);
    }

    size_t blk_cnt = (size_t)na * qmax * qmax;
    size_t mat_bytes = blk_cnt * (prec == PREC_FP64 ? sizeof(double2) : sizeof(float2));
    if (na <= 1) {
      // Single atom: D_inv = I
      if (prec == PREC_FP64) {
        CUDA_OK(cudaMalloc(&d_dinv64, mat_bytes), -549);
        CUDA_OK(cudaMalloc(&d_eup64, mat_bytes), -549);
        CUDA_OK(cudaMalloc(&d_edn64, mat_bytes), -549);
        init_identity_batches_kernel<double2><<<1, 256, 0, g_stream>>>(1, qmax, d_dinv64);
      } else {
        CUDA_OK(cudaMalloc(&d_dinv32, mat_bytes), -549);
        CUDA_OK(cudaMalloc(&d_eup32, mat_bytes), -549);
        CUDA_OK(cudaMalloc(&d_edn32, mat_bytes), -549);
        init_identity_batches_kernel<float2><<<1, 256, 0, g_stream>>>(1, qmax, d_dinv32);
      }
      return 0;
    }

    if (prec != PREC_FP64) {
      float2 *d_ep = nullptr, *d_ec = nullptr, *d_diag = nullptr, *d_sc = nullptr;
      cuComplex **d_ptrs[7] = {nullptr};
      int *d_ipiv = nullptr, *d_info = nullptr;
      auto free_tmp = [&]() {
        if (d_ep) cudaFree(d_ep);
        if (d_ec) cudaFree(d_ec);
        if (d_diag) cudaFree(d_diag);
        if (d_sc) cudaFree(d_sc);
        for (int k = 0; k < 7; ++k) if (d_ptrs[k]) cudaFree(d_ptrs[k]);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_info) cudaFree(d_info);
      };

      CUDA_OK(cudaMalloc(&d_dinv32, mat_bytes), -549);
      CUDA_OK(cudaMalloc(&d_eup32, mat_bytes), -549);
      CUDA_OK(cudaMalloc(&d_edn32, mat_bytes), -549);
      if (cudaMalloc(&d_ep, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_ec, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_diag, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_sc, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_ipiv, (size_t)na * qmax * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_info, (size_t)na * sizeof(int)) != cudaSuccess) {
        free_tmp(); return -549;
      }
      for (int k = 0; k < 7; ++k) {
        if (cudaMalloc(&d_ptrs[k], (size_t)na * sizeof(cuComplex *)) != cudaSuccess) {
          free_tmp(); return -549;
        }
      }
      cudaMemsetAsync(d_ep, 0, mat_bytes, g_stream);
      cudaMemsetAsync(d_ec, 0, mat_bytes, g_stream);
      cudaMemsetAsync(d_eup32, 0, mat_bytes, g_stream);
      cudaMemsetAsync(d_edn32, 0, mat_bytes, g_stream);

      // Assemble EP / EC edge blocks on GPU (if tables exist; K1/K2 fallback computes O(na) edges cleanly)
      int n_edges = na - 1;
      int smem_asm = (lmaxmax + 1) * 8 + (2 * qmax + 3 * lmaxmax + 4) * 4;
      if (d_pairs32 && d_dtable32 && d_gtable32) {
        assemble_tree_edge_blocks_f32_kernel<<<2 * n_edges, 256, smem_asm, g_stream>>>(
            na, n_edges, lmaxmax, qmax, d_stride, g_stride, use_rtaylor, use_dtaylor,
            d_ch_l, d_ch_m, d_l_d_off, d_m_g_off, d_atom_q, d_atom_parent, d_atom_tl32,
            d_pairs32, d_pairs_taylor, d_dtable32, d_dptable32, d_gtable32, d_gptable32, d_ep, d_ec);
        if (cudaGetLastError() != cudaSuccess) { free_tmp(); return -550; }
      } else {
        // Fallback O(na) tree edge assembly for K1/K2 without persistent full pair tables
        std::vector<double> r_edge(n_edges), th_edge(n_edges), phi_edge(n_edges);
        for (int c = 1; c < na; ++c) {
          int p = p0[c];
          double dx = h_coords[3 * p + 0] - h_coords[3 * c + 0];
          double dy = h_coords[3 * p + 1] - h_coords[3 * c + 1];
          double dz = h_coords[3 * p + 2] - h_coords[3 * c + 2];
          double r = sqrt(dx * dx + dy * dy + dz * dz);
          r_edge[c - 1] = r;
          th_edge[c - 1] = acos(std::max(-1.0, std::min(1.0, dz / r)));
          phi_edge[c - 1] = atan2(dy, dx);
        }
        // Build edge-only D/G tables on host for up/down directions (p->c, c->p)
        constexpr double kPi = 3.1415926535897932384626433832795;
        std::vector<double> dt_h((size_t)2 * n_edges * d_stride);
        std::vector<double2> gt_h((size_t)n_edges * g_stride);
        std::vector<float> dt32((size_t)2 * n_edges * d_stride);
        std::vector<float2> gt32((size_t)n_edges * g_stride);
        std::vector<PairDesc> p32_edge((size_t)na * na);
        WignerScratch wsc;
        GPackedScratch gsc;
        for (int c = 1; c < na; ++c) {
          int p = p0[c];
          calc_wigner_d_fp64(lmaxmax, th_edge[c - 1], dt_h.data() + (size_t)(2 * (c - 1)) * d_stride, wsc);
          calc_wigner_d_fp64(lmaxmax, kPi - th_edge[c - 1], dt_h.data() + (size_t)(2 * (c - 1) + 1) * d_stride, wsc);
          build_g_axial_packed_fp64(lmaxmax, vk_re, vk_im, r_edge[c - 1],
                                    h_wgnt_T, g_stride, gt_h.data() + (size_t)(c - 1) * g_stride, gsc);
          p32_edge[(size_t)p * na + c] = {(uint32_t)(c - 1), (uint32_t)(2 * (c - 1)), (float)cos(phi_edge[c - 1]), (float)sin(phi_edge[c - 1])};
          double rphi = phi_edge[c - 1] + (phi_edge[c - 1] >= 0 ? -kPi : kPi);
          p32_edge[(size_t)c * na + p] = {(uint32_t)(c - 1), (uint32_t)(2 * (c - 1) + 1), (float)cos(rphi), (float)sin(rphi)};
        }
        for (size_t i = 0; i < dt32.size(); ++i) dt32[i] = (float)dt_h[i];
        for (size_t i = 0; i < gt32.size(); ++i) gt32[i] = make_float2((float)gt_h[i].x, (float)gt_h[i].y);
        PairDesc *d_pe = nullptr; float *d_dte = nullptr; float2 *d_gte = nullptr;
        cudaMalloc(&d_pe, p32_edge.size() * sizeof(PairDesc));
        cudaMalloc(&d_dte, dt32.size() * sizeof(float));
        cudaMalloc(&d_gte, gt32.size() * sizeof(float2));
        cudaMemcpyAsync(d_pe, p32_edge.data(), p32_edge.size() * sizeof(PairDesc), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_dte, dt32.data(), dt32.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_gte, gt32.data(), gt32.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream);
        assemble_tree_edge_blocks_f32_kernel<<<2 * n_edges, 256, smem_asm, g_stream>>>(
            na, n_edges, lmaxmax, qmax, d_stride, g_stride, 0, 0,
            d_ch_l, d_ch_m, d_l_d_off, d_m_g_off, d_atom_q, d_atom_parent, d_atom_tl32,
            d_pe, nullptr, d_dte, nullptr, d_gte, nullptr, d_ep, d_ec);
        cudaStreamSynchronize(g_stream);
        cudaFree(d_pe); cudaFree(d_dte); cudaFree(d_gte);
      }

      {
        int blk = 256;
        int ngrid = (int)((blk_cnt + blk - 1) / blk);
        init_identity_batches_kernel<float2><<<ngrid, blk, 0, g_stream>>>(na, qmax, d_diag);
        if (cudaGetLastError() != cudaSuccess) { free_tmp(); return -550; }
      }

      // F8 zero-sync tree setup: pack level-ordered pointers for all na nodes and upload once
      std::vector<int> order_nodes;
      order_nodes.reserve(na);
      std::vector<int> level_off(max_depth + 1, 0), level_cnt(max_depth + 1, 0);
      for (int d = max_depth; d >= 1; --d) {
        level_off[d] = (int)order_nodes.size();
        level_cnt[d] = levels[d].n_nodes;
        order_nodes.insert(order_nodes.end(), levels[d].h_nodes.begin(), levels[d].h_nodes.end());
      }
      int root_off = (int)order_nodes.size();
      order_nodes.push_back(root);
      size_t q2 = (size_t)qmax * qmax;
      std::vector<cuComplex *> hp[7];
      for (int k = 0; k < 7; ++k) hp[k].resize(order_nodes.size());
      for (size_t i = 0; i < order_nodes.size(); ++i) {
        size_t ofs = (size_t)order_nodes[i] * q2;
        hp[0][i] = (cuComplex *)(d_diag + ofs);
        hp[1][i] = (cuComplex *)(d_dinv32 + ofs);
        hp[2][i] = (cuComplex *)(d_ep + ofs);
        hp[3][i] = (cuComplex *)(d_ec + ofs);
        hp[4][i] = (cuComplex *)(d_eup32 + ofs);
        hp[5][i] = (cuComplex *)(d_edn32 + ofs);
        hp[6][i] = (cuComplex *)(d_sc + ofs);
      }
      for (int k = 0; k < 7; ++k) {
        if (cudaMemcpyAsync(d_ptrs[k], hp[k].data(), order_nodes.size() * sizeof(cuComplex *),
                            cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
          free_tmp(); return -550;
        }
      }
      cudaMemsetAsync(d_info, 0, (size_t)na * sizeof(int), g_stream);

      for (int d = max_depth; d >= 1; --d) {
        int cnt = level_cnt[d];
        if (cnt <= 0) continue;
        int off = level_off[d];
        int rc_b = invert_and_schur_batch_f32(
            cnt, qmax,
            d_ptrs[0] + off, d_ptrs[1] + off, d_ptrs[2] + off, d_ptrs[3] + off,
            d_ptrs[4] + off, d_ptrs[5] + off, d_ptrs[6] + off,
            d_ipiv + (size_t)off * qmax, d_info + off, true);
        if (rc_b != 0) { free_tmp(); return rc_b; }
        if (levels[d].n_parents > 0) {
          tree_schur_subtract_kernel<float2><<<levels[d].n_parents, 256, 0, g_stream>>>(
              levels[d].n_parents, qmax, levels[d].d_parents, levels[d].d_p_off,
              levels[d].d_p_children, d_atom_q, d_sc, d_diag);
          if (cudaGetLastError() != cudaSuccess) { free_tmp(); return -556; }
        }
      }
      {
        int rc_b = invert_and_schur_batch_f32(
            1, qmax,
            d_ptrs[0] + root_off, d_ptrs[1] + root_off, d_ptrs[2] + root_off, d_ptrs[3] + root_off,
            d_ptrs[4] + root_off, d_ptrs[5] + root_off, d_ptrs[6] + root_off,
            d_ipiv + (size_t)root_off * qmax, d_info + root_off, false);
        if (rc_b != 0) { free_tmp(); return rc_b; }
      }
      std::vector<int> h_info(order_nodes.size(), 0);
      cudaMemcpyAsync(h_info.data(), d_info, order_nodes.size() * sizeof(int), cudaMemcpyDeviceToHost, g_stream);
      cudaStreamSynchronize(g_stream);
      for (size_t i = 0; i < order_nodes.size(); ++i) {
        if (h_info[i] != 0) {
          fprintf(stderr, "GPU_GMRES P1_gpu singular block at node=%d info=%d\n", order_nodes[i], h_info[i]);
          free_tmp(); return -554;
        }
      }
      free_tmp();
    } else {
      // FP64 tree setup (for K0 FP64 reference runs): reuse O(na) edge helper, batched ZGETRF/ZGEMM on GPU
      std::vector<double2> ep64_h, ec64_h;
      if (save_chk) {
        ep64_h = h_chk_ep64;
        ec64_h = h_chk_ec64;
      } else {
        compute_tree_edges_fp64(gntab, p0, ep64_h, ec64_h);
      }

      double2 *d_ep = nullptr, *d_ec = nullptr, *d_diag = nullptr, *d_sc = nullptr;
      cuDoubleComplex **d_ptrs[7] = {nullptr};
      int *d_ipiv = nullptr, *d_info = nullptr;
      auto free_tmp = [&]() {
        if (d_ep) cudaFree(d_ep);
        if (d_ec) cudaFree(d_ec);
        if (d_diag) cudaFree(d_diag);
        if (d_sc) cudaFree(d_sc);
        for (int k = 0; k < 7; ++k) if (d_ptrs[k]) cudaFree(d_ptrs[k]);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_info) cudaFree(d_info);
      };
      CUDA_OK(cudaMalloc(&d_dinv64, mat_bytes), -549);
      CUDA_OK(cudaMalloc(&d_eup64, mat_bytes), -549);
      CUDA_OK(cudaMalloc(&d_edn64, mat_bytes), -549);
      if (cudaMalloc(&d_ep, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_ec, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_diag, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_sc, mat_bytes) != cudaSuccess ||
          cudaMalloc(&d_ipiv, (size_t)na * qmax * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_info, (size_t)na * sizeof(int)) != cudaSuccess) {
        free_tmp(); return -549;
      }
      for (int k = 0; k < 7; ++k) {
        if (cudaMalloc(&d_ptrs[k], (size_t)na * sizeof(cuDoubleComplex *)) != cudaSuccess) {
          free_tmp(); return -549;
        }
      }
      cudaMemcpyAsync(d_ep, ep64_h.data(), mat_bytes, cudaMemcpyHostToDevice, g_stream);
      cudaMemcpyAsync(d_ec, ec64_h.data(), mat_bytes, cudaMemcpyHostToDevice, g_stream);
      cudaMemsetAsync(d_eup64, 0, mat_bytes, g_stream);
      cudaMemsetAsync(d_edn64, 0, mat_bytes, g_stream);
      int blk = 256, ngrid = (int)((blk_cnt + blk - 1) / blk);
      init_identity_batches_kernel<double2><<<ngrid, blk, 0, g_stream>>>(na, qmax, d_diag);

      std::vector<int> order_nodes;
      order_nodes.reserve(na);
      std::vector<int> level_off(max_depth + 1, 0), level_cnt(max_depth + 1, 0);
      for (int d = max_depth; d >= 1; --d) {
        level_off[d] = (int)order_nodes.size();
        level_cnt[d] = levels[d].n_nodes;
        order_nodes.insert(order_nodes.end(), levels[d].h_nodes.begin(), levels[d].h_nodes.end());
      }
      int root_off = (int)order_nodes.size();
      order_nodes.push_back(root);
      size_t q2 = (size_t)qmax * qmax;
      std::vector<cuDoubleComplex *> hp[7];
      for (int k = 0; k < 7; ++k) hp[k].resize(order_nodes.size());
      for (size_t i = 0; i < order_nodes.size(); ++i) {
        size_t ofs = (size_t)order_nodes[i] * q2;
        hp[0][i] = (cuDoubleComplex *)(d_diag + ofs);
        hp[1][i] = (cuDoubleComplex *)(d_dinv64 + ofs);
        hp[2][i] = (cuDoubleComplex *)(d_ep + ofs);
        hp[3][i] = (cuDoubleComplex *)(d_ec + ofs);
        hp[4][i] = (cuDoubleComplex *)(d_eup64 + ofs);
        hp[5][i] = (cuDoubleComplex *)(d_edn64 + ofs);
        hp[6][i] = (cuDoubleComplex *)(d_sc + ofs);
      }
      for (int k = 0; k < 7; ++k) {
        if (cudaMemcpyAsync(d_ptrs[k], hp[k].data(), order_nodes.size() * sizeof(cuDoubleComplex *),
                            cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
          free_tmp(); return -550;
        }
      }
      cudaMemsetAsync(d_info, 0, (size_t)na * sizeof(int), g_stream);

      for (int d = max_depth; d >= 1; --d) {
        int cnt = level_cnt[d];
        if (cnt <= 0) continue;
        int off = level_off[d];
        int rc_b = invert_and_schur_batch_f64(
            cnt, qmax,
            d_ptrs[0] + off, d_ptrs[1] + off, d_ptrs[2] + off, d_ptrs[3] + off,
            d_ptrs[4] + off, d_ptrs[5] + off, d_ptrs[6] + off,
            d_ipiv + (size_t)off * qmax, d_info + off, true);
        if (rc_b != 0) { free_tmp(); return rc_b; }
        if (levels[d].n_parents > 0) {
          tree_schur_subtract_kernel<double2><<<levels[d].n_parents, 256, 0, g_stream>>>(
              levels[d].n_parents, qmax, levels[d].d_parents, levels[d].d_p_off,
              levels[d].d_p_children, d_atom_q, d_sc, d_diag);
        }
      }
      {
        int rc_b = invert_and_schur_batch_f64(
            1, qmax,
            d_ptrs[0] + root_off, d_ptrs[1] + root_off, d_ptrs[2] + root_off, d_ptrs[3] + root_off,
            d_ptrs[4] + root_off, d_ptrs[5] + root_off, d_ptrs[6] + root_off,
            d_ipiv + (size_t)root_off * qmax, d_info + root_off, false);
        if (rc_b != 0) { free_tmp(); return rc_b; }
      }
      std::vector<int> h_info(order_nodes.size(), 0);
      cudaMemcpyAsync(h_info.data(), d_info, order_nodes.size() * sizeof(int), cudaMemcpyDeviceToHost, g_stream);
      cudaStreamSynchronize(g_stream);
      for (size_t i = 0; i < order_nodes.size(); ++i) {
        if (h_info[i] != 0) { free_tmp(); return -554; }
      }
      free_tmp();
    }
    return 0;
  }

  int matvec_f64_axial(int nact, const double2 *d_x, double2 *d_y) {
    int smem_bytes = 2 * qmax * rhs_tile * (int)sizeof(double2) +
                     (lmaxmax + 1) * (int)sizeof(double2) +
                     (2 * qmax + 3 * lmaxmax + 4) * (int)sizeof(int);
    for (int off = 0; off < nact; off += rhs_tile) {
      int cur = std::min(rhs_tile, nact - off);
      k0_axial_fused_f64<<<na, 256, smem_bytes, g_stream>>>(
          n, na, nact, off, cur, lmaxmax, qmax, d_stride, g_stride,
          d_ch_l, d_ch_m, d_l_d_off, d_m_g_off,
          d_atom_lmax, d_atom_q, d_atom_base, d_atom_tl64, d_pairs64,
          d_dtable64, d_gtable64, d_x, d_y);
      CUDA_OK(cudaGetLastError(), -520);
    }
    return 0;
  }

  template <bool ADD_IDENTITY, bool USE_CSR, bool USE_TAYLOR, int R_TILE>
  void launch_k3_tile(int nact, int rhs_off, int bdim, dim3 grid, int sj,
                      const PairDesc *pairs_ptr, const float2 *pairs_taylor_ptr,
                      const int *csr_off, const int *csr_col,
                      const int *shell_leff, const float2 *d_x, float2 *d_out) {
    constexpr int R_STRIDE = (R_TILE % 2 == 0) ? (R_TILE + 1) : R_TILE;
    int smem_bytes = (2 * qmax * R_STRIDE + (lmaxmax + 1)) * (int)sizeof(float2);
    k3_axial_reg_f32_kernel<ADD_IDENTITY, USE_CSR, USE_TAYLOR, R_TILE>
        <<<grid, bdim, smem_bytes, g_stream>>>(
            n, na, nact, rhs_off, lmaxmax, qmax, d_stride, g_stride,
            d_ch_l, d_ch_m, d_l_d_off, d_m_g_off,
            d_atom_lmax, d_atom_q, d_atom_base, d_atom_tl32, pairs_ptr, pairs_taylor_ptr,
            csr_off, csr_col, shell_leff,
            d_dtable32, d_dptable32, d_gtable32, d_gptable32, d_x, d_out, sj);
  }

  template <bool ADD_IDENTITY, bool USE_CSR, bool USE_TAYLOR, int CH_PER_THREAD, int R_TILE>
  int launch_k3_large_tile(int nact, int rhs_off, dim3 grid, int sj,
                           const PairDesc *pairs_ptr, const float2 *pairs_taylor_ptr,
                           const int *csr_off, const int *csr_col,
                           const int *shell_leff, const float2 *d_x, float2 *d_out) {
    constexpr int R_STRIDE = (R_TILE % 2 == 0) ? (R_TILE + 1) : R_TILE;
    int smem_bytes = (2 * qmax * R_STRIDE + (lmaxmax + 1)) * (int)sizeof(float2);
    int rc_s = ensure_max_smem(
        (const void *)k3_axial_large_q_reg_f32_kernel<ADD_IDENTITY, USE_CSR, USE_TAYLOR, CH_PER_THREAD, R_TILE>,
        smem_bytes);
    if (rc_s != 0) return rc_s;
    k3_axial_large_q_reg_f32_kernel<ADD_IDENTITY, USE_CSR, USE_TAYLOR, CH_PER_THREAD, R_TILE>
        <<<grid, 256, smem_bytes, g_stream>>>(
            n, na, nact, rhs_off, lmaxmax, qmax, d_stride, g_stride,
            d_ch_l, d_ch_m, d_l_d_off, d_m_g_off,
            d_atom_lmax, d_atom_q, d_atom_base, d_atom_tl32, pairs_ptr, pairs_taylor_ptr,
            csr_off, csr_col, shell_leff,
            d_dtable32, d_dptable32, d_gtable32, d_gptable32, d_x, d_out, sj);
    CUDA_OK(cudaGetLastError(), -521);
    return 0;
  }

  template <bool ADD_IDENTITY, bool USE_CSR, bool USE_TAYLOR>
  int launch_k3_large_dispatch_ch(int ch_need, int rt, int nact, int rhs_off, dim3 grid, int sj,
                                  const PairDesc *pairs_ptr, const float2 *pairs_taylor_ptr,
                                  const int *csr_off, const int *csr_col,
                                  const int *shell_leff, const float2 *d_x, float2 *d_out) {
    #define DISPATCH_LQ(CHVAL, RTVAL) \
      return launch_k3_large_tile<ADD_IDENTITY, USE_CSR, USE_TAYLOR, CHVAL, RTVAL>( \
          nact, rhs_off, grid, sj, pairs_ptr, pairs_taylor_ptr, csr_off, csr_col, shell_leff, d_x, d_out)
    if (ch_need == 2) {
      switch (rt) {
        case 10: DISPATCH_LQ(2, 10);
        case 8:  DISPATCH_LQ(2, 8);
        case 7:  DISPATCH_LQ(2, 7);
        case 6:  DISPATCH_LQ(2, 6);
        case 5:  DISPATCH_LQ(2, 5);
        case 4:  DISPATCH_LQ(2, 4);
        case 3:  DISPATCH_LQ(2, 3);
        case 2:  DISPATCH_LQ(2, 2);
        default: DISPATCH_LQ(2, 1);
      }
    } else if (ch_need == 3) {
      switch (rt) {
        case 10: DISPATCH_LQ(3, 10);
        case 8:  DISPATCH_LQ(3, 8);
        case 7:  DISPATCH_LQ(3, 7);
        case 6:  DISPATCH_LQ(3, 6);
        case 5:  DISPATCH_LQ(3, 5);
        case 4:  DISPATCH_LQ(3, 4);
        case 3:  DISPATCH_LQ(3, 3);
        case 2:  DISPATCH_LQ(3, 2);
        default: DISPATCH_LQ(3, 1);
      }
    } else if (ch_need == 4) {
      switch (rt) {
        case 7:  DISPATCH_LQ(4, 7);
        case 6:  DISPATCH_LQ(4, 6);
        case 5:  DISPATCH_LQ(4, 5);
        case 4:  DISPATCH_LQ(4, 4);
        case 3:  DISPATCH_LQ(4, 3);
        case 2:  DISPATCH_LQ(4, 2);
        default: DISPATCH_LQ(4, 1);
      }
    } else {
      switch (rt) {
        case 5:  DISPATCH_LQ(5, 5);
        case 4:  DISPATCH_LQ(5, 4);
        case 3:  DISPATCH_LQ(5, 3);
        case 2:  DISPATCH_LQ(5, 2);
        default: DISPATCH_LQ(5, 1);
      }
    }
    #undef DISPATCH_LQ
  }

  template <bool ADD_IDENTITY, bool USE_CSR>
  int dispatch_k3_reg(int nact, const PairDesc *pairs_ptr, const float2 *pairs_taylor_ptr,
                      const int *csr_off, const int *csr_col,
                      const int *shell_leff, const float2 *d_x, float2 *d_y,
                      int sj_override = -1) {
    int sj = ADD_IDENTITY ? ((sj_override > 0) ? sj_override : split_j) : 1;
    float2 *d_dst = (sj == 1) ? d_y : d_partial32;
    dim3 grid(na, sj);
    bool taylor = (use_rtaylor != 0 || use_dtaylor != 0);
    if (qmax > 256) {
      int ch_need = (qmax + 255) / 256;
      auto fits_lq = [&](int rt) {
        int rs = (rt % 2 == 0) ? (rt + 1) : rt;
        return (2 * qmax * rs + (lmaxmax + 1)) * (int)sizeof(float2) <= 96 * 1024;
      };
      if (ch_need >= 2 && ch_need <= 5 && fits_lq(1)) {
        int max_rt = (ch_need == 5) ? 5 : ((ch_need == 4) ? 7 : 10);
        int off = 0;
        while (off < nact) {
          int rem = nact - off;
          int rt = 1;
          for (int cand : {10, 8, 7, 6, 5, 4, 3, 2, 1}) {
            if (cand <= max_rt && cand <= rem && fits_lq(cand)) { rt = cand; break; }
          }
          int rc_l = taylor
              ? launch_k3_large_dispatch_ch<ADD_IDENTITY, USE_CSR, true>(
                    ch_need, rt, nact, off, grid, sj, pairs_ptr, pairs_taylor_ptr,
                    csr_off, csr_col, shell_leff, d_x, d_dst)
              : launch_k3_large_dispatch_ch<ADD_IDENTITY, USE_CSR, false>(
                    ch_need, rt, nact, off, grid, sj, pairs_ptr, pairs_taylor_ptr,
                    csr_off, csr_col, shell_leff, d_x, d_dst);
          if (rc_l != 0) return rc_l;
          off += rt;
        }
      } else {
        int smem_lq = (2 * qmax + (lmaxmax + 1)) * (int)sizeof(float2);
        int rc_s = ensure_max_smem((const void *)k3_axial_large_q_f32_kernel<ADD_IDENTITY, USE_CSR>, smem_lq);
        if (rc_s != 0) return rc_s;
        for (int off = 0; off < nact; ++off) {
          k3_axial_large_q_f32_kernel<ADD_IDENTITY, USE_CSR><<<grid, 256, smem_lq, g_stream>>>(
              n, na, nact, off, lmaxmax, qmax, d_stride, g_stride,
              d_ch_l, d_ch_m, d_l_d_off, d_m_g_off,
              d_atom_lmax, d_atom_q, d_atom_base, d_atom_tl32, pairs_ptr, pairs_taylor_ptr,
              csr_off, csr_col, shell_leff,
              d_dtable32, d_dptable32, d_gtable32, d_gptable32, d_x, d_dst, sj);
          CUDA_OK(cudaGetLastError(), -521);
        }
      }
    } else {
      int bdim = (qmax <= 64) ? 64 : ((qmax <= 128) ? 128 : 256);
      auto fits = [&](int rt) {
        int rs = (rt % 2 == 0) ? (rt + 1) : rt;
        return (2 * qmax * rs + (lmaxmax + 1)) * (int)sizeof(float2) <= 48 * 1024;
      };
      int off = 0;
      while (off < nact) {
        int rem = nact - off;
        int rt = 1;
        for (int cand : {10, 8, 7, 6, 5, 4, 3, 2, 1}) {
          if (cand <= rem && fits(cand)) { rt = cand; break; }
        }
        #define DISPATCH_RT(TFLAG, RTVAL) \
          launch_k3_tile<ADD_IDENTITY, USE_CSR, TFLAG, RTVAL>( \
              nact, off, bdim, grid, sj, pairs_ptr, pairs_taylor_ptr, csr_off, csr_col, shell_leff, d_x, d_dst)
        if (taylor) {
          switch (rt) {
            case 10: DISPATCH_RT(true, 10); break;
            case 8:  DISPATCH_RT(true, 8); break;
            case 7:  DISPATCH_RT(true, 7); break;
            case 6:  DISPATCH_RT(true, 6); break;
            case 5:  DISPATCH_RT(true, 5); break;
            case 4:  DISPATCH_RT(true, 4); break;
            case 3:  DISPATCH_RT(true, 3); break;
            case 2:  DISPATCH_RT(true, 2); break;
            default: DISPATCH_RT(true, 1); break;
          }
        } else {
          switch (rt) {
            case 10: DISPATCH_RT(false, 10); break;
            case 8:  DISPATCH_RT(false, 8); break;
            case 7:  DISPATCH_RT(false, 7); break;
            case 6:  DISPATCH_RT(false, 6); break;
            case 5:  DISPATCH_RT(false, 5); break;
            case 4:  DISPATCH_RT(false, 4); break;
            case 3:  DISPATCH_RT(false, 3); break;
            case 2:  DISPATCH_RT(false, 2); break;
            default: DISPATCH_RT(false, 1); break;
          }
        }
        #undef DISPATCH_RT
        CUDA_OK(cudaGetLastError(), -521);
        off += rt;
      }
    }
    if (sj > 1 && ADD_IDENTITY) {
      int blk = 256;
      size_t total = (size_t)n * nact;
      int nblk = (int)((total + blk - 1) / blk);
      finalize_split_j_f32<<<nblk, blk, 0, g_stream>>>(
          n, nact, sj, lmaxmax, d_row_atom, d_row_l, d_atom_tl32,
          d_x, d_partial32, d_y);
      CUDA_OK(cudaGetLastError(), -522);
    }
    return 0;
  }

  int matvec_f32_k3(int nact, const float2 *d_x, float2 *d_y) {
    return dispatch_k3_reg<true, false>(nact, d_pairs32, d_pairs_taylor, nullptr, nullptr, nullptr, d_x, d_y);
  }

  template <int R_TILE>
  int launch_k2_tile(int nact, int rhs_off, int bdim, dim3 grid, size_t smem_bytes,
                     const float2 *d_x, float2 *d_out) {
    if (smem_bytes > 48 * 1024) {
      CUDA_OK(cudaFuncSetAttribute(k2_axial_onthefly_f32_kernel<R_TILE>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes), -523);
    }
    k2_axial_onthefly_f32_kernel<R_TILE><<<grid, bdim, smem_bytes, g_stream>>>(
        n, na, nact, rhs_off, lmaxmax, qmax, d_stride, vk_re, vk_im,
        d_ch_l, d_ch_m, d_l_d_off, d_m_pos_off,
        d_atom_lmax, d_atom_q, d_atom_base, d_atom_tl32,
        d_coords, d_wgnt32, d_x, d_out, split_j);
    CUDA_OK(cudaGetLastError(), -523);
    return 0;
  }

  int matvec_f32_k2(int nact, const float2 *d_x, float2 *d_y) {
    if (qmax > 512) return -523;
    float2 *d_dst = (split_j == 1) ? d_y : d_partial32;
    dim3 grid(na, split_j);
    int bdim = (qmax <= 128) ? 128 : ((qmax <= 256) ? 256 : 512);
    const int L1 = lmaxmax + 1;
    const int M2 = 2 * lmaxmax + 1;
    size_t d_bytes = std::max((size_t)d_stride * sizeof(float), (size_t)M2 * 2 * sizeof(double));
    size_t d_off_f = (d_bytes + 7) / sizeof(float);
    if (d_off_f & 1) ++d_off_f;

    auto calc_smem = [&](int rt) -> size_t {
      int rs = (rt % 2 == 0) ? (rt + 1) : rt;
      return (size_t)(2 * qmax * rs + L1 + M2) * sizeof(float2) +
             d_off_f * sizeof(float) + (size_t)(2 * M2 * M2) * sizeof(float);
    };

    int off = 0;
    while (off < nact) {
      int rem = nact - off;
      int rt = 1;
      for (int cand : {8, 6, 4, 3, 2, 1}) {
        if (cand <= rem && calc_smem(cand) <= 44 * 1024) { rt = cand; break; }
      }
      size_t sm = calc_smem(rt);
      if (sm > 96 * 1024) return -523;
      int rc = 0;
      switch (rt) {
        case 8: rc = launch_k2_tile<8>(nact, off, bdim, grid, sm, d_x, d_dst); break;
        case 6: rc = launch_k2_tile<6>(nact, off, bdim, grid, sm, d_x, d_dst); break;
        case 4: rc = launch_k2_tile<4>(nact, off, bdim, grid, sm, d_x, d_dst); break;
        case 3: rc = launch_k2_tile<3>(nact, off, bdim, grid, sm, d_x, d_dst); break;
        case 2: rc = launch_k2_tile<2>(nact, off, bdim, grid, sm, d_x, d_dst); break;
        default: rc = launch_k2_tile<1>(nact, off, bdim, grid, sm, d_x, d_dst); break;
      }
      if (rc != 0) return rc;
      off += rt;
    }
    if (split_j > 1) {
      int blk = 256;
      size_t total = (size_t)n * nact;
      int nblk = (int)((total + blk - 1) / blk);
      finalize_split_j_f32<<<nblk, blk, 0, g_stream>>>(
          n, nact, split_j, lmaxmax, d_row_atom, d_row_l, d_atom_tl32,
          d_x, d_partial32, d_y);
      CUDA_OK(cudaGetLastError(), -524);
    }
    return 0;
  }

  int ensure_k4_bucket_ptrs(K4Bucket &bk, int nact, bool is_fp16) {
    if (bk.by_nact.find(nact) != bk.by_nact.end()) return 0;
    K4Bucket::PtrsByNact pn;
    int bc = bk.batch_cnt;
    if (is_fp16) {
      std::vector<void *> hb_re(bc), hb_im(bc), hc_re(bc), hc_im(bc);
      for (int i = 0; i < bc; ++i) {
        size_t off = (size_t)bk.sg_col0_base[i] * nact * q_pad;
        hb_re[i] = d_k4_x_re_h + off;
        hb_im[i] = d_k4_x_im_h + off;
        hc_re[i] = d_k4_y_re + off;
        hc_im[i] = d_k4_y_im + off;
      }
      CUDA_OK(cudaMalloc(&pn.d_B, bc * sizeof(void *)), -528);
      CUDA_OK(cudaMalloc(&pn.d_B_im, bc * sizeof(void *)), -528);
      CUDA_OK(cudaMalloc(&pn.d_C, bc * sizeof(void *)), -528);
      CUDA_OK(cudaMalloc(&pn.d_C_im, bc * sizeof(void *)), -528);
      CUDA_OK(cudaMemcpyAsync(pn.d_B, hb_re.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -528);
      CUDA_OK(cudaMemcpyAsync(pn.d_B_im, hb_im.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -528);
      CUDA_OK(cudaMemcpyAsync(pn.d_C, hc_re.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -528);
      CUDA_OK(cudaMemcpyAsync(pn.d_C_im, hc_im.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -528);
    } else {
      std::vector<void *> hb(bc), hc(bc);
      for (int i = 0; i < bc; ++i) {
        size_t off = (size_t)bk.sg_col0_base[i] * nact * q_pad;
        hb[i] = d_k4_xpack32 + off;
        hc[i] = d_k4_ypack32 + off;
      }
      CUDA_OK(cudaMalloc(&pn.d_B, bc * sizeof(void *)), -528);
      CUDA_OK(cudaMalloc(&pn.d_C, bc * sizeof(void *)), -528);
      CUDA_OK(cudaMemcpyAsync(pn.d_B, hb.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -528);
      CUDA_OK(cudaMemcpyAsync(pn.d_C, hc.data(), bc * sizeof(void *), cudaMemcpyHostToDevice, g_stream), -528);
    }
    bk.by_nact[nact] = pn;
    return 0;
  }

  int matvec_f32_k4(int nact, const float2 *d_x, float2 *d_y) {
    size_t y_cnt = (size_t)n * nact;
    CUDA_OK(cudaMemsetAsync(d_y, 0, y_cnt * sizeof(float2), g_stream), -528);

    bool is_fp16 = (kernel == K_K4_DISP_FP16);
    bool is_tf32 = (kernel == K_K4_DISP_TF32);
    if (is_fp16 && !k4_tiles.empty()) {
      CUDA_OK(cudaMemsetAsync(d_x_max_bits, 0, sizeof(unsigned int), g_stream), -528);
      int nblk = std::min(256, std::max(1, (int)((y_cnt + 255) / 256)));
      k4_find_x_max_abs_kernel<<<nblk, 256, 0, g_stream>>>(y_cnt, d_x, d_x_max_bits);
      CUDA_OK(cudaGetLastError(), -528);
    }

    int gather_blk = (q_pad <= 128) ? 128 : 256;
    int smem_k4 = (lmaxmax + 1) * 8 + (2 * qmax + 3 * lmaxmax + 4) * 4;
    const cuComplex one32 = make_cuComplex(1.0f, 0.0f);
    const cuComplex zero32 = make_cuComplex(0.0f, 0.0f);
    const float one_f = 1.0f, neg_f = -1.0f, zero_f = 0.0f;

    for (auto &tl : k4_tiles) {
      if (!k4_cache_blocks) {
        k4_build_blocks_f32_kernel<<<tl.n_grp, 256, smem_k4, g_stream>>>(
            na, tl.n_grp, tl.grp_beg, lmaxmax, qmax, q_pad, d_stride, g_stride,
            d_ch_l, d_ch_m, d_l_d_off, d_m_g_off, d_k4_rep_pairs, d_atom_tl32,
            d_k4_dtable32, d_k4_gtable32, d_k4_blk_c32);
        CUDA_OK(cudaGetLastError(), -528);
        if (is_fp16) {
          k4_c32_to_split_f16_scaled_kernel<<<tl.n_grp, 256, 0, g_stream>>>(
              tl.n_grp, qmax, q_pad, d_k4_blk_c32, d_k4_blk_re_h, d_k4_blk_im_h, d_k4_blk_scale);
          CUDA_OK(cudaGetLastError(), -528);
        }
      }

      size_t x_pack_elems = (size_t)tl.total_padded_pairs * nact * q_pad;
      if (is_fp16) {
        CUDA_OK(cudaMemsetAsync(d_k4_x_re_h, 0, x_pack_elems * sizeof(__half), g_stream), -528);
        CUDA_OK(cudaMemsetAsync(d_k4_x_im_h, 0, x_pack_elems * sizeof(__half), g_stream), -528);
        k4_gather_pairs_f16_kernel<<<tl.n_pairs, gather_blk, 0, g_stream>>>(
            n, nact, tl.n_pairs, q_pad, d_x_max_bits, d_ch_l, d_atom_q, d_atom_base,
            tl.d_src, tl.d_sgn, tl.d_col0, d_x, d_k4_x_re_h, d_k4_x_im_h);
      } else {
        CUDA_OK(cudaMemsetAsync(d_k4_xpack32, 0, x_pack_elems * sizeof(float2), g_stream), -528);
        k4_gather_pairs_f32_kernel<<<tl.n_pairs, gather_blk, 0, g_stream>>>(
            n, nact, tl.n_pairs, q_pad, d_ch_l, d_atom_q, d_atom_base,
            tl.d_src, tl.d_sgn, tl.d_col0, d_x, d_k4_xpack32);
      }
      CUDA_OK(cudaGetLastError(), -528);

      for (auto &bk : tl.buckets) {
        int rc = ensure_k4_bucket_ptrs(bk, nact, is_fp16);
        if (rc != 0) return rc;
        const auto &pn = bk.by_nact[nact];
        int ngemm = bk.m_bucket * nact;
        if (is_fp16) {
          CUBLAS_OK(cublasGemmBatchedEx(
              g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, q_pad, ngemm, q_pad,
              &one_f, bk.d_A_ptrs, CUDA_R_16F, q_pad,
              pn.d_B, CUDA_R_16F, q_pad,
              &zero_f, pn.d_C, CUDA_R_32F, q_pad,
              bk.batch_cnt, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), -529);
          CUBLAS_OK(cublasGemmBatchedEx(
              g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, q_pad, ngemm, q_pad,
              &neg_f, bk.d_A_im_ptrs, CUDA_R_16F, q_pad,
              pn.d_B_im, CUDA_R_16F, q_pad,
              &one_f, pn.d_C, CUDA_R_32F, q_pad,
              bk.batch_cnt, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), -529);
          CUBLAS_OK(cublasGemmBatchedEx(
              g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, q_pad, ngemm, q_pad,
              &one_f, bk.d_A_ptrs, CUDA_R_16F, q_pad,
              pn.d_B_im, CUDA_R_16F, q_pad,
              &zero_f, pn.d_C_im, CUDA_R_32F, q_pad,
              bk.batch_cnt, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), -529);
          CUBLAS_OK(cublasGemmBatchedEx(
              g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, q_pad, ngemm, q_pad,
              &one_f, bk.d_A_im_ptrs, CUDA_R_16F, q_pad,
              pn.d_B, CUDA_R_16F, q_pad,
              &one_f, pn.d_C_im, CUDA_R_32F, q_pad,
              bk.batch_cnt, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), -529);
        } else {
          cublasComputeType_t ctype = is_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
          cublasGemmAlgo_t algo = is_tf32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
          CUBLAS_OK(cublasGemmBatchedEx(
              g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, q_pad, ngemm, q_pad,
              &one32, bk.d_A_ptrs, CUDA_C_32F, q_pad,
              pn.d_B, CUDA_C_32F, q_pad,
              &zero32, pn.d_C, CUDA_C_32F, q_pad,
              bk.batch_cnt, ctype, algo), -529);
        }
      }

      if (is_fp16) {
        k4_scatter_add_fp16_kernel<<<tl.n_pairs, gather_blk, 0, g_stream>>>(
            n, nact, tl.n_pairs, q_pad, d_x_max_bits, d_ch_l, d_atom_q, d_atom_base,
            tl.d_dst, tl.d_sgn, tl.d_col0, tl.d_rep_gid, d_k4_blk_scale,
            d_k4_y_re, d_k4_y_im, d_y);
      } else {
        k4_scatter_add_f32_kernel<<<tl.n_pairs, gather_blk, 0, g_stream>>>(
            n, nact, tl.n_pairs, q_pad, d_ch_l, d_atom_q, d_atom_base,
            tl.d_dst, tl.d_sgn, tl.d_col0, d_k4_ypack32, d_y);
      }
      CUDA_OK(cudaGetLastError(), -528);
    }

    if (k4_tail_nnz > 0) {
      int rc = dispatch_k3_reg<false, true>(
          nact, d_k4_tail_pairs, d_k4_tail_taylor, d_k4_tail_off, d_k4_tail_col, nullptr, d_x, d_y);
      if (rc != 0) return rc;
    }

    int nblk = (int)((y_cnt + 255) / 256);
    k4_finalize_y_kernel<<<nblk, 256, 0, g_stream>>>(
        n, nact, lmaxmax, d_row_atom, d_row_l, d_atom_tl32, d_x, d_y);
    CUDA_OK(cudaGetLastError(), -528);
    return 0;
  }

  int matvec_f32_k1(int nact, const float2 *d_x, float2 *d_y) {
    int l_str = 2 * lmaxmax + 1;
    int y_str = l_str * l_str;
    std::vector<cuDoubleComplex> hl1, ylm;
    HankelScratch h_sc;
    SphHarScratch y_sc;

    for (int js = 0; js < na; js += slab_natoms) {
      int je = std::min(na, js + slab_natoms);
      int cur_na = je - js;
      int slab_col0 = h_atom_base[js];
      int slab_cols = 0;
      for (int j = js; j < je; ++j) slab_cols += h_atom_q[j];

      for (int j = js; j < je; ++j) {
        double xj = h_coords[3 * j + 0], yj = h_coords[3 * j + 1], zj = h_coords[3 * j + 2];
        int lmj = h_atom_lmax[j];
        for (int k = 0; k < na; ++k) {
          int pidx = (j - js) * na + k;
          if (k == j) {
            h_slab_att[pidx] = 0.0f;
            continue;
          }
          double dx = h_coords[3 * k + 0] - xj;
          double dy = h_coords[3 * k + 1] - yj;
          double dz = h_coords[3 * k + 2] - zj;
          double r = sqrt(dx * dx + dy * dy + dz * dz);
          h_slab_att[pidx] = (float)exp(-vk_im * r);
          int lsum = lmj + h_atom_lmax[k];
          calc_hankel_1_fp64(lsum, vk_re * r, hl1, h_sc);
          calc_sph_har_exact(lsum, dz / r, make_cuDoubleComplex(dx / r, dy / r), ylm, y_sc);
          float2 *hout = h_slab_h.data() + (size_t)pidx * l_str;
          float2 *yout = h_slab_y.data() + (size_t)pidx * y_str;
          for (int l = 0; l <= lsum; ++l) {
            hout[l] = make_float2((float)hl1[l].x, (float)hl1[l].y);
            for (int m = -l; m <= l; ++m) {
              cuDoubleComplex yv = ylm[l * l + l + m];
              yout[l * l + l + m] = make_float2((float)yv.x, (float)yv.y);
            }
          }
        }
      }
      size_t np = (size_t)na * cur_na;
      CUDA_OK(cudaMemcpyAsync(d_slab_h, h_slab_h.data(), np * l_str * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -525);
      CUDA_OK(cudaMemcpyAsync(d_slab_y, h_slab_y.data(), np * y_str * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -525);
      CUDA_OK(cudaMemcpyAsync(d_slab_att, h_slab_att.data(), np * sizeof(float), cudaMemcpyHostToDevice, g_stream), -525);

      size_t total = (size_t)n * slab_cols;
      int blk = 256;
      int grid = (int)((total + blk - 1) / blk);
      k1_assemble_tile_kernel<<<grid, blk, 0, g_stream>>>(
          n, na, js, je, slab_col0, slab_cols, lmaxmax, qmax, ngcache,
          d_row_atom, d_row_l, d_row_m, d_row_ch, d_atom_tl32,
          d_atom_base, d_gnt32,
          d_slab_h, d_slab_y, d_slab_att, d_tile32);
      CUDA_OK(cudaGetLastError(), -526);

      cuComplex alpha = make_cuComplex(1.0f, 0.0f);
      cuComplex beta = (js == 0) ? make_cuComplex(0.0f, 0.0f) : make_cuComplex(1.0f, 0.0f);
      CUBLAS_OK(cublasCgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            n, nact, slab_cols,
                            &alpha, (const cuComplex *)d_tile32, n,
                            (const cuComplex *)(d_x + slab_col0), n,
                            &beta, (cuComplex *)d_y, n), -527);
    }
    return 0;
  }

  int apply_matvec_f32(int nact, const float2 *d_x, float2 *d_y, bool outer_exact_call = false) {
    if (outer_exact_call && outer_exact && d_pairs32) {
      return matvec_f32_k3(nact, d_x, d_y);
    } else if (kernel == K_K1_TILED_GAUNT) {
      return matvec_f32_k1(nact, d_x, d_y);
    } else if (kernel == K_K2_AXIAL_ONTHEFLY) {
      return matvec_f32_k2(nact, d_x, d_y);
    } else if (kernel == K_K4_DISP_FP32 || kernel == K_K4_DISP_TF32 || kernel == K_K4_DISP_FP16) {
      return matvec_f32_k4(nact, d_x, d_y);
    } else if (d_k5_csr_off) {
      return dispatch_k3_reg<true, true>(
          nact, d_k5_csr_pairs, d_k5_csr_taylor, d_k5_csr_off, d_k5_csr_col, d_shell_leff, d_x, d_y);
    } else {
      return dispatch_k3_reg<true, false>(
          nact, d_pairs32, d_pairs_taylor, nullptr, nullptr, d_shell_leff, d_x, d_y);
    }
  }

  int apply_matvec(int nact, const double2 *d_x, double2 *d_y, bool force_fp64, bool outer_exact_call = false) {
    if (force_fp64 || prec == PREC_FP64) {
      if (d_pairs64) return matvec_f64_axial(nact, d_x, d_y);
    }
    size_t cnt = (size_t)n * nact;
    int blk = 256;
    int grid = (int)((cnt + blk - 1) / blk);
    copy_f64_to_f32_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_x, d_x32);
    CUDA_OK(cudaGetLastError(), -530);
    int rc = apply_matvec_f32(nact, d_x32, d_y32, outer_exact_call);
    if (rc != 0) return rc;
    copy_f32_to_f64_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_y32, d_y);
    CUDA_OK(cudaGetLastError(), -531);
    return 0;
  }

  int apply_precond_tree_f32(int nact, float2 *d_b) {
    int rcur_tile = std::min(nact, tree_rtile32);
    for (int d = max_depth; d >= 1; --d) {
      if (levels[d].n_parents > 0) {
        size_t sm = (size_t)qmax * (rcur_tile + 1) * sizeof(float2);
        tree_up_level_kernel<float2, float><<<levels[d].n_parents, 256, sm, g_stream>>>(
            n, nact, rcur_tile, qmax, levels[d].n_parents, levels[d].d_parents,
            levels[d].d_p_off, levels[d].d_p_children,
            d_atom_q, d_atom_base, d_eup32, d_b);
        CUDA_OK(cudaGetLastError(), -544);
      }
    }
    int qroot = h_atom_q[root];
    size_t sm_r = (size_t)qroot * (rcur_tile + 1) * sizeof(float2);
    tree_root_solve_kernel<float2, float><<<1, 256, sm_r, g_stream>>>(
        n, nact, rcur_tile, qmax, root, qroot, h_atom_base[root], d_dinv32, d_b);
    CUDA_OK(cudaGetLastError(), -545);
    for (int d = 1; d <= max_depth; ++d) {
      if (levels[d].n_nodes > 0) {
        size_t sm_d = (size_t)2 * qmax * (rcur_tile + 1) * sizeof(float2);
        tree_down_level_kernel<float2, float><<<levels[d].n_nodes, 256, sm_d, g_stream>>>(
            n, nact, rcur_tile, qmax, levels[d].n_nodes, levels[d].d_nodes, d_atom_parent,
            d_atom_q, d_atom_base, d_dinv32, d_edn32, d_b);
        CUDA_OK(cudaGetLastError(), -546);
      }
    }
    return 0;
  }

  int apply_precond_tree(int nact, double2 *d_b) {
    if (prec == PREC_FP64 && d_dinv64) {
      int rcur_tile = std::min(nact, tree_rtile64);
      for (int d = max_depth; d >= 1; --d) {
        if (levels[d].n_parents > 0) {
          size_t sm = (size_t)qmax * (rcur_tile + 1) * sizeof(double2);
          tree_up_level_kernel<double2, double><<<levels[d].n_parents, 256, sm, g_stream>>>(
              n, nact, rcur_tile, qmax, levels[d].n_parents, levels[d].d_parents,
              levels[d].d_p_off, levels[d].d_p_children,
              d_atom_q, d_atom_base, d_eup64, d_b);
          CUDA_OK(cudaGetLastError(), -540);
        }
      }
      int qroot = h_atom_q[root];
      size_t sm_r = (size_t)qroot * (rcur_tile + 1) * sizeof(double2);
      tree_root_solve_kernel<double2, double><<<1, 256, sm_r, g_stream>>>(
          n, nact, rcur_tile, qmax, root, qroot, h_atom_base[root], d_dinv64, d_b);
      CUDA_OK(cudaGetLastError(), -541);
      for (int d = 1; d <= max_depth; ++d) {
        if (levels[d].n_nodes > 0) {
          size_t sm_d = (size_t)2 * qmax * (rcur_tile + 1) * sizeof(double2);
          tree_down_level_kernel<double2, double><<<levels[d].n_nodes, 256, sm_d, g_stream>>>(
              n, nact, rcur_tile, qmax, levels[d].n_nodes, levels[d].d_nodes, d_atom_parent,
              d_atom_q, d_atom_base, d_dinv64, d_edn64, d_b);
          CUDA_OK(cudaGetLastError(), -542);
        }
      }
      return 0;
    }

    size_t cnt = (size_t)n * nact;
    int blk = 256;
    int grid = (int)((cnt + blk - 1) / blk);
    copy_f64_to_f32_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_b, d_x32);
    CUDA_OK(cudaGetLastError(), -543);
    int rc = apply_precond_tree_f32(nact, d_x32);
    if (rc != 0) return rc;
    copy_f32_to_f64_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_x32, d_b);
    CUDA_OK(cudaGetLastError(), -547);
    return 0;
  }

  int init_p2_block3d(const double *gntab, bool save_chk = false) {
    int p2_k = std::max(1, env_int("MSSPEC_GPU_GMRES_P2_K", 4));
    int p2_core = std::max(0, env_int("MSSPEC_GPU_GMRES_P2_CORE", 0));
    if (p2_core > na) p2_core = na;
    int k_unif = std::min(p2_k, std::max(1, 512 / std::max(qmax, 1)));

    std::vector<bool> used(na, false);
    std::vector<int> core_atoms;
    std::vector<std::vector<int>> unif_blocks;

    auto dist2_origin = [&](int i) {
      double x = h_coords[3 * i + 0], y = h_coords[3 * i + 1], z = h_coords[3 * i + 2];
      return x * x + y * y + z * z;
    };
    auto dist2_ij = [&](int i, int j) {
      double dx = h_coords[3 * i + 0] - h_coords[3 * j + 0];
      double dy = h_coords[3 * i + 1] - h_coords[3 * j + 1];
      double dz = h_coords[3 * i + 2] - h_coords[3 * j + 2];
      return dx * dx + dy * dy + dz * dz;
    };

    if (p2_core > 0) {
      int seed = -1;
      double dbest = 1.0e300;
      for (int i = 0; i < na; ++i) {
        double d2 = dist2_origin(i);
        if (d2 < dbest) { dbest = d2; seed = i; }
      }
      core_atoms.push_back(seed);
      used[seed] = true;
      std::vector<std::pair<double, int>> nbrs;
      for (int j = 0; j < na; ++j) {
        if (!used[j]) nbrs.push_back({dist2_ij(seed, j), j});
      }
      std::sort(nbrs.begin(), nbrs.end());
      for (int i = 0; i < (int)nbrs.size() && (int)core_atoms.size() < p2_core; ++i) {
        core_atoms.push_back(nbrs[i].second);
        used[nbrs[i].second] = true;
      }
    }

    int rem = na - (int)core_atoms.size();
    while (rem > 0) {
      int seed = -1;
      double dbest = 1.0e300;
      for (int i = 0; i < na; ++i) {
        if (!used[i]) {
          double d2 = dist2_origin(i);
          if (d2 < dbest) { dbest = d2; seed = i; }
        }
      }
      if (seed < 0) break;
      std::vector<int> grp;
      grp.push_back(seed);
      used[seed] = true;
      --rem;
      if (k_unif > 1 && rem > 0) {
        std::vector<std::pair<double, int>> nbrs;
        for (int j = 0; j < na; ++j) {
          if (!used[j]) nbrs.push_back({dist2_ij(seed, j), j});
        }
        std::sort(nbrs.begin(), nbrs.end());
        for (int i = 0; i < (int)nbrs.size() && (int)grp.size() < k_unif; ++i) {
          grp.push_back(nbrs[i].second);
          used[nbrs[i].second] = true;
          --rem;
        }
      }
      unif_blocks.push_back(std::move(grp));
    }

    p2_core_dim = 0;
    for (int a : core_atoms) p2_core_dim += h_atom_q[a];
    p2_n_unif = (int)unif_blocks.size();
    p2_b_pad = 0;
    for (const auto &g : unif_blocks) {
      int bd = 0;
      for (int a : g) bd += h_atom_q[a];
      p2_b_pad = std::max(p2_b_pad, bd);
    }

    // Build host DOF maps
    std::vector<int> core_map;
    if (p2_core_dim > 0) {
      core_map.resize(p2_core_dim);
      int pos = 0;
      for (int a : core_atoms) {
        int b = h_atom_base[a], q = h_atom_q[a];
        for (int ch = 0; ch < q; ++ch) core_map[pos++] = b + ch;
      }
      CUDA_OK(cudaMalloc(&d_p2_core_map, p2_core_dim * sizeof(int)), -560);
      CUDA_OK(cudaMemcpyAsync(d_p2_core_map, core_map.data(), p2_core_dim * sizeof(int), cudaMemcpyHostToDevice, g_stream), -560);
      if (save_chk) h_chk_p2_core_map = core_map;
    }

    std::vector<int> unif_map;
    if (p2_n_unif > 0) {
      unif_map.assign((size_t)p2_n_unif * p2_b_pad, -1);
      for (int b = 0; b < p2_n_unif; ++b) {
        int pos = 0;
        for (int a : unif_blocks[b]) {
          int base = h_atom_base[a], q = h_atom_q[a];
          for (int ch = 0; ch < q; ++ch) unif_map[(size_t)b * p2_b_pad + pos++] = base + ch;
        }
      }
      CUDA_OK(cudaMalloc(&d_p2_map, unif_map.size() * sizeof(int)), -560);
      CUDA_OK(cudaMemcpyAsync(d_p2_map, unif_map.data(), unif_map.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -560);
      if (save_chk) h_chk_p2_unif_map = unif_map;
    }

    // Ensure pair/D/G tables exist (fallback if kernel is K1/K2/K0)
    PairDesc *p_pairs = d_pairs32;
    const float2 *p_pt = d_pairs_taylor;
    float *p_dt = d_dtable32, *p_dpt = d_dptable32;
    float2 *p_gt = d_gtable32, *p_gpt = d_gptable32;
    int p_dstr = d_stride, p_gstr = g_stride, p_urt = use_rtaylor, p_udt = use_dtaylor;
    PairDesc *d_tmp_p = nullptr;
    float *d_tmp_dt = nullptr;
    float2 *d_tmp_gt = nullptr;
    auto free_pair_tmp = [&]() {
      if (d_tmp_p) cudaFree(d_tmp_p);
      if (d_tmp_dt) cudaFree(d_tmp_dt);
      if (d_tmp_gt) cudaFree(d_tmp_gt);
    };

    if (!p_pairs || !p_dt || !p_gt) {
      std::vector<double> r_loc, th_loc, ph_loc;
      std::vector<std::pair<int, int>> kj_loc;
      auto collect_blk = [&](const std::vector<int> &grp) {
        for (int k : grp) {
          for (int j : grp) {
            if (k == j) continue;
            double dx = h_coords[3 * k + 0] - h_coords[3 * j + 0];
            double dy = h_coords[3 * k + 1] - h_coords[3 * j + 1];
            double dz = h_coords[3 * k + 2] - h_coords[3 * j + 2];
            double r = sqrt(dx * dx + dy * dy + dz * dz);
            r_loc.push_back(r);
            th_loc.push_back(acos(std::max(-1.0, std::min(1.0, dz / r))));
            ph_loc.push_back(atan2(dy, dx));
            kj_loc.push_back({k, j});
          }
        }
      };
      if (p2_core_dim > 0) collect_blk(core_atoms);
      for (const auto &g : unif_blocks) collect_blk(g);

      std::vector<double> ur, uth, rdel, thdel;
      std::vector<uint32_t> rid, tid;
      cluster_1d_tol(r_loc, 1.0e-8, ur, rid, rdel);
      cluster_1d_tol(th_loc, 1.0e-8, uth, tid, thdel);
      int lnr = std::max(1, (int)ur.size()), lnth = std::max(1, (int)uth.size());
      std::vector<PairDesc> hp((size_t)na * na, PairDesc{0u, 0u, 1.0f, 0.0f});
      for (size_t idx = 0; idx < kj_loc.size(); ++idx) {
        hp[(size_t)kj_loc[idx].first * na + kj_loc[idx].second] = {
            rid[idx], tid[idx], (float)cos(ph_loc[idx]), (float)sin(ph_loc[idx])};
      }
      std::vector<float> dt((size_t)lnth * d_stride, 0.0f);
      {
        WignerScratch wsc;
        std::vector<double> td64(d_stride);
        for (int i = 0; i < (int)uth.size(); ++i) {
          calc_wigner_d_fp64(lmaxmax, uth[i], td64.data(), wsc);
          for (int j = 0; j < d_stride; ++j) dt[(size_t)i * d_stride + j] = (float)td64[j];
        }
      }
      std::vector<float2> gt((size_t)lnr * g_stride, make_float2(0.0f, 0.0f));
      {
        GPackedScratch gsc;
        std::vector<double2> tg64(g_stride);
        for (int i = 0; i < (int)ur.size(); ++i) {
          build_g_axial_packed_fp64(lmaxmax, vk_re, vk_im, ur[i],
                                    h_wgnt_T, g_stride, tg64.data(), gsc);
          for (int j = 0; j < g_stride; ++j) gt[(size_t)i * g_stride + j] = make_float2((float)tg64[j].x, (float)tg64[j].y);
        }
      }
      CUDA_OK(cudaMalloc(&d_tmp_p, hp.size() * sizeof(PairDesc)), -560);
      CUDA_OK(cudaMalloc(&d_tmp_dt, dt.size() * sizeof(float)), -560);
      CUDA_OK(cudaMalloc(&d_tmp_gt, gt.size() * sizeof(float2)), -560);
      CUDA_OK(cudaMemcpyAsync(d_tmp_p, hp.data(), hp.size() * sizeof(PairDesc), cudaMemcpyHostToDevice, g_stream), -560);
      CUDA_OK(cudaMemcpyAsync(d_tmp_dt, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream), -560);
      CUDA_OK(cudaMemcpyAsync(d_tmp_gt, gt.data(), gt.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -560);
      p_pairs = d_tmp_p; p_pt = nullptr; p_dt = d_tmp_dt; p_gt = d_tmp_gt;
      p_dpt = nullptr; p_gpt = nullptr; p_urt = 0; p_udt = 0;
    }

    int smem_asm = (lmaxmax + 1) * 8 + (2 * qmax + 3 * lmaxmax + 4) * 4;

    // Build & invert core block if p2_core_dim > 0
    if (p2_core_dim > 0) {
      size_t core_elems = (size_t)p2_core_dim * p2_core_dim;
      CUDA_OK(cudaMalloc(&d_p2_core_inv, core_elems * sizeof(float2)), -561);
      CUDA_OK(cudaMalloc(&d_p2_core_in, (size_t)p2_core_dim * nrhs * sizeof(float2)), -561);
      CUDA_OK(cudaMalloc(&d_p2_core_out, (size_t)p2_core_dim * nrhs * sizeof(float2)), -561);

      float2 *d_core_mat = nullptr;
      int *d_ipiv = nullptr, *d_info = nullptr;
      cuComplex *d_work = nullptr;
      auto free_core_tmp = [&]() {
        if (d_core_mat) cudaFree(d_core_mat);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_info) cudaFree(d_info);
        if (d_work) cudaFree(d_work);
      };
      if (cudaMalloc(&d_core_mat, core_elems * sizeof(float2)) != cudaSuccess ||
          cudaMalloc(&d_ipiv, p2_core_dim * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_info, sizeof(int)) != cudaSuccess) {
        free_core_tmp(); free_pair_tmp(); return -561;
      }
      int blk = 256, ngrid = (int)((core_elems + blk - 1) / blk);
      init_identity_batches_kernel<float2><<<ngrid, blk, 0, g_stream>>>(1, p2_core_dim, d_core_mat);
      init_identity_batches_kernel<float2><<<ngrid, blk, 0, g_stream>>>(1, p2_core_dim, d_p2_core_inv);

      std::vector<int> cp_blk, cp_dst, cp_src, cp_r0, cp_c0;
      std::vector<int> loc_off(core_atoms.size(), 0);
      for (size_t i = 1; i < core_atoms.size(); ++i) loc_off[i] = loc_off[i - 1] + h_atom_q[core_atoms[i - 1]];
      for (size_t ri = 0; ri < core_atoms.size(); ++ri) {
        for (size_t ci = 0; ci < core_atoms.size(); ++ci) {
          if (ri == ci) continue;
          cp_blk.push_back(0);
          cp_dst.push_back(core_atoms[ri]);
          cp_src.push_back(core_atoms[ci]);
          cp_r0.push_back(loc_off[ri]);
          cp_c0.push_back(loc_off[ci]);
        }
      }
      if (!cp_blk.empty()) {
        int np = (int)cp_blk.size();
        int *d_pb = nullptr, *d_pd = nullptr, *d_ps = nullptr, *d_pr = nullptr, *d_pc = nullptr;
        cudaMalloc(&d_pb, np * sizeof(int)); cudaMalloc(&d_pd, np * sizeof(int));
        cudaMalloc(&d_ps, np * sizeof(int)); cudaMalloc(&d_pr, np * sizeof(int)); cudaMalloc(&d_pc, np * sizeof(int));
        cudaMemcpyAsync(d_pb, cp_blk.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pd, cp_dst.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_ps, cp_src.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pr, cp_r0.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pc, cp_c0.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        assemble_block3d_pairs_f32_kernel<<<np, 256, smem_asm, g_stream>>>(
            na, np, p2_core_dim, lmaxmax, qmax, p_dstr, p_gstr, p_urt, p_udt,
            d_ch_l, d_ch_m, d_l_d_off, d_m_g_off, d_atom_q, d_atom_tl32,
            p_pairs, p_pt, p_dt, p_dpt, p_gt, p_gpt, d_pb, d_pd, d_ps, d_pr, d_pc, d_core_mat);
        cudaStreamSynchronize(g_stream);
        cudaFree(d_pb); cudaFree(d_pd); cudaFree(d_ps); cudaFree(d_pr); cudaFree(d_pc);
        if (cudaGetLastError() != cudaSuccess) { free_core_tmp(); free_pair_tmp(); return -562; }
      }
      if (save_chk) {
        h_chk_p2_core_mat.resize(core_elems);
        cudaMemcpy(h_chk_p2_core_mat.data(), d_core_mat, core_elems * sizeof(float2), cudaMemcpyDeviceToHost);
      }

      if (p2_core_dim <= 512) {
        cuComplex **d_ptrs_pair = nullptr;
        CUDA_OK(cudaMalloc(&d_ptrs_pair, 2 * sizeof(cuComplex *)), -563);
        cuComplex *h_pair[2] = {(cuComplex *)d_core_mat, (cuComplex *)d_p2_core_inv};
        CUDA_OK(cudaMemcpyAsync(d_ptrs_pair, h_pair, 2 * sizeof(cuComplex *), cudaMemcpyHostToDevice, g_stream), -563);
        int rc_b = invert_and_schur_batch_f32(
            1, p2_core_dim,
            d_ptrs_pair, d_ptrs_pair + 1,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            d_ipiv, d_info, false);
        int h_info = 0;
        if (rc_b == 0) {
          cudaMemcpyAsync(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost, g_stream);
          cudaStreamSynchronize(g_stream);
        }
        cudaFree(d_ptrs_pair);
        if (rc_b != 0 || h_info != 0) {
          fprintf(stderr, "GPU_GMRES P2 core block singular/failed rc=%d info=%d\n", rc_b, h_info);
          free_core_tmp(); free_pair_tmp(); return -564;
        }
      } else {
        if (ensure_cusolver_ready() != 0) { free_core_tmp(); free_pair_tmp(); return -563; }
        int lwork = 0;
        CUSOLVER_OK(cusolverDnCgetrf_bufferSize(g_cusolver, p2_core_dim, p2_core_dim,
                                                (cuComplex *)d_core_mat, p2_core_dim, &lwork), -563);
        if (cudaMalloc(&d_work, std::max(1, lwork) * sizeof(cuComplex)) != cudaSuccess) {
          free_core_tmp(); free_pair_tmp(); return -563;
        }
        CUSOLVER_OK(cusolverDnCgetrf(g_cusolver, p2_core_dim, p2_core_dim,
                                     (cuComplex *)d_core_mat, p2_core_dim, d_work, d_ipiv, d_info), -563);
        int h_info = 0;
        cudaMemcpyAsync(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);
        if (h_info != 0) {
          fprintf(stderr, "GPU_GMRES P2 core block singular info=%d\n", h_info);
          free_core_tmp(); free_pair_tmp(); return -564;
        }
        CUSOLVER_OK(cusolverDnCgetrs(g_cusolver, CUBLAS_OP_N, p2_core_dim, p2_core_dim,
                                     (const cuComplex *)d_core_mat, p2_core_dim, d_ipiv,
                                     (cuComplex *)d_p2_core_inv, p2_core_dim, d_info), -563);
        cudaMemcpyAsync(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost, g_stream);
        cudaStreamSynchronize(g_stream);
        if (h_info != 0) { free_core_tmp(); free_pair_tmp(); return -564; }
      }
      free_core_tmp();
    }

    // Build & invert uniform batched blocks
    if (p2_n_unif > 0) {
      size_t q2 = (size_t)p2_b_pad * p2_b_pad;
      size_t unif_elems = (size_t)p2_n_unif * q2;
      CUDA_OK(cudaMalloc(&d_p2_inv, unif_elems * sizeof(float2)), -565);
      CUDA_OK(cudaMalloc(&d_p2_buf_in, (size_t)p2_n_unif * p2_b_pad * nrhs * sizeof(float2)), -565);
      CUDA_OK(cudaMalloc(&d_p2_buf_out, (size_t)p2_n_unif * p2_b_pad * nrhs * sizeof(float2)), -565);

      float2 *d_unif_mat = nullptr;
      cuComplex **d_ptrs_a = nullptr, **d_ptrs_inv = nullptr;
      int *d_ipiv = nullptr, *d_info = nullptr;
      auto free_unif_tmp = [&]() {
        if (d_unif_mat) cudaFree(d_unif_mat);
        if (d_ptrs_a) cudaFree(d_ptrs_a);
        if (d_ptrs_inv) cudaFree(d_ptrs_inv);
        if (d_ipiv) cudaFree(d_ipiv);
        if (d_info) cudaFree(d_info);
      };
      if (cudaMalloc(&d_unif_mat, unif_elems * sizeof(float2)) != cudaSuccess ||
          cudaMalloc(&d_ptrs_a, p2_n_unif * sizeof(cuComplex *)) != cudaSuccess ||
          cudaMalloc(&d_ptrs_inv, p2_n_unif * sizeof(cuComplex *)) != cudaSuccess ||
          cudaMalloc(&d_ipiv, (size_t)p2_n_unif * p2_b_pad * sizeof(int)) != cudaSuccess ||
          cudaMalloc(&d_info, p2_n_unif * sizeof(int)) != cudaSuccess) {
        free_unif_tmp(); free_pair_tmp(); return -565;
      }
      int blk = 256, ngrid = (int)((unif_elems + blk - 1) / blk);
      init_identity_batches_kernel<float2><<<ngrid, blk, 0, g_stream>>>(p2_n_unif, p2_b_pad, d_unif_mat);

      std::vector<int> up_blk, up_dst, up_src, up_r0, up_c0;
      for (int b = 0; b < p2_n_unif; ++b) {
        const auto &grp = unif_blocks[b];
        std::vector<int> loc_off(grp.size(), 0);
        for (size_t i = 1; i < grp.size(); ++i) loc_off[i] = loc_off[i - 1] + h_atom_q[grp[i - 1]];
        for (size_t ri = 0; ri < grp.size(); ++ri) {
          for (size_t ci = 0; ci < grp.size(); ++ci) {
            if (ri == ci) continue;
            up_blk.push_back(b);
            up_dst.push_back(grp[ri]);
            up_src.push_back(grp[ci]);
            up_r0.push_back(loc_off[ri]);
            up_c0.push_back(loc_off[ci]);
          }
        }
      }
      if (!up_blk.empty()) {
        int np = (int)up_blk.size();
        int *d_pb = nullptr, *d_pd = nullptr, *d_ps = nullptr, *d_pr = nullptr, *d_pc = nullptr;
        cudaMalloc(&d_pb, np * sizeof(int)); cudaMalloc(&d_pd, np * sizeof(int));
        cudaMalloc(&d_ps, np * sizeof(int)); cudaMalloc(&d_pr, np * sizeof(int)); cudaMalloc(&d_pc, np * sizeof(int));
        cudaMemcpyAsync(d_pb, up_blk.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pd, up_dst.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_ps, up_src.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pr, up_r0.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        cudaMemcpyAsync(d_pc, up_c0.data(), np * sizeof(int), cudaMemcpyHostToDevice, g_stream);
        assemble_block3d_pairs_f32_kernel<<<np, 256, smem_asm, g_stream>>>(
            na, np, p2_b_pad, lmaxmax, qmax, p_dstr, p_gstr, p_urt, p_udt,
            d_ch_l, d_ch_m, d_l_d_off, d_m_g_off, d_atom_q, d_atom_tl32,
            p_pairs, p_pt, p_dt, p_dpt, p_gt, p_gpt, d_pb, d_pd, d_ps, d_pr, d_pc, d_unif_mat);
        cudaStreamSynchronize(g_stream);
        cudaFree(d_pb); cudaFree(d_pd); cudaFree(d_ps); cudaFree(d_pr); cudaFree(d_pc);
        if (cudaGetLastError() != cudaSuccess) { free_unif_tmp(); free_pair_tmp(); return -566; }
      }
      if (save_chk) {
        h_chk_p2_unif_mats.resize(unif_elems);
        cudaMemcpy(h_chk_p2_unif_mats.data(), d_unif_mat, unif_elems * sizeof(float2), cudaMemcpyDeviceToHost);
      }

      std::vector<cuComplex *> ha(p2_n_unif), hinv(p2_n_unif);
      for (int b = 0; b < p2_n_unif; ++b) {
        ha[b] = (cuComplex *)(d_unif_mat + (size_t)b * q2);
        hinv[b] = (cuComplex *)(d_p2_inv + (size_t)b * q2);
      }
      cudaMemcpyAsync(d_ptrs_a, ha.data(), p2_n_unif * sizeof(cuComplex *), cudaMemcpyHostToDevice, g_stream);
      cudaMemcpyAsync(d_ptrs_inv, hinv.data(), p2_n_unif * sizeof(cuComplex *), cudaMemcpyHostToDevice, g_stream);

      CUBLAS_OK(cublasCgetrfBatched(g_cublas, p2_b_pad, d_ptrs_a, p2_b_pad, d_ipiv, d_info, p2_n_unif), -567);
      if (p2_b_pad <= 64) {
        CUBLAS_OK(cublasCgetriBatched(g_cublas, p2_b_pad, (const cuComplex * const *)d_ptrs_a, p2_b_pad,
                                      d_ipiv, d_ptrs_inv, p2_b_pad, d_info, p2_n_unif), -567);
      } else {
        init_identity_ptr_batch_kernel<float2><<<p2_n_unif, 256, 0, g_stream>>>(
            p2_n_unif, p2_b_pad, (float2 **)d_ptrs_inv);
        CUDA_OK(cudaGetLastError(), -567);
        int hinfo_st = 0;
        CUBLAS_OK(cublasCgetrsBatched(g_cublas, CUBLAS_OP_N, p2_b_pad, p2_b_pad,
                                      (const cuComplex * const *)d_ptrs_a, p2_b_pad,
                                      d_ipiv, d_ptrs_inv, p2_b_pad, &hinfo_st, p2_n_unif), -567);
        if (hinfo_st != 0) { free_unif_tmp(); free_pair_tmp(); return -568; }
      }
      std::vector<int> h_info(p2_n_unif, 0);
      cudaMemcpyAsync(h_info.data(), d_info, p2_n_unif * sizeof(int), cudaMemcpyDeviceToHost, g_stream);
      cudaStreamSynchronize(g_stream);
      for (int b = 0; b < p2_n_unif; ++b) {
        if (h_info[b] != 0) {
          fprintf(stderr, "GPU_GMRES P2 block=%d singular info=%d\n", b, h_info[b]);
          free_unif_tmp(); free_pair_tmp(); return -568;
        }
      }
      free_unif_tmp();
    }

    free_pair_tmp();
    return 0;
  }

  int apply_precond_block3d_f32(int nact, float2 *d_b) {
    const cuComplex one32 = make_cuComplex(1.0f, 0.0f);
    const cuComplex zero32 = make_cuComplex(0.0f, 0.0f);

    if (p2_n_unif > 0) {
      int tblk = std::min(256, std::max(32, p2_b_pad));
      block3d_gather_f32_kernel<<<p2_n_unif, tblk, 0, g_stream>>>(
          n, nact, nrhs, p2_n_unif, p2_b_pad, d_p2_map, d_b, d_p2_buf_in);
      CUDA_OK(cudaGetLastError(), -569);
      CUBLAS_OK(cublasCgemmStridedBatched(
          g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
          p2_b_pad, nact, p2_b_pad, &one32,
          (const cuComplex *)d_p2_inv, p2_b_pad, (long long)p2_b_pad * p2_b_pad,
          (const cuComplex *)d_p2_buf_in, p2_b_pad, (long long)p2_b_pad * nrhs,
          &zero32, (cuComplex *)d_p2_buf_out, p2_b_pad, (long long)p2_b_pad * nrhs,
          p2_n_unif), -569);
      block3d_scatter_f32_kernel<<<p2_n_unif, tblk, 0, g_stream>>>(
          n, nact, nrhs, p2_n_unif, p2_b_pad, d_p2_map, d_p2_buf_out, d_b);
      CUDA_OK(cudaGetLastError(), -569);
    }

    if (p2_core_dim > 0) {
      int tblk = std::min(256, std::max(32, p2_core_dim));
      block3d_gather_f32_kernel<<<1, tblk, 0, g_stream>>>(
          n, nact, nrhs, 1, p2_core_dim, d_p2_core_map, d_b, d_p2_core_in);
      CUDA_OK(cudaGetLastError(), -569);
      CUBLAS_OK(cublasCgemm(
          g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
          p2_core_dim, nact, p2_core_dim, &one32,
          (const cuComplex *)d_p2_core_inv, p2_core_dim,
          (const cuComplex *)d_p2_core_in, p2_core_dim,
          &zero32, (cuComplex *)d_p2_core_out, p2_core_dim), -569);
      block3d_scatter_f32_kernel<<<1, tblk, 0, g_stream>>>(
          n, nact, nrhs, 1, p2_core_dim, d_p2_core_map, d_p2_core_out, d_b);
      CUDA_OK(cudaGetLastError(), -569);
    }
    return 0;
  }

  int apply_precond_block3d(int nact, double2 *d_b) {
    size_t cnt = (size_t)n * nact;
    int blk = 256, grid = (int)((cnt + blk - 1) / blk);
    copy_f64_to_f32_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_b, d_x32);
    CUDA_OK(cudaGetLastError(), -569);
    int rc = apply_precond_block3d_f32(nact, d_x32);
    if (rc != 0) return rc;
    copy_f32_to_f64_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_x32, d_b);
    CUDA_OK(cudaGetLastError(), -569);
    return 0;
  }

  int init_p3_poly_near(const double *gntab) {
    (void)gntab;
    double rcut_mult = env_double("MSSPEC_GPU_GMRES_P3_RCUT_MULT", 1.15);
    p3_order = std::max(1, std::min(2, env_int("MSSPEC_GPU_GMRES_P3_ORDER", 1)));
    p3_omega = (float)env_double("MSSPEC_GPU_GMRES_P3_OMEGA", 1.0);

    std::vector<int> csr_off(na + 1, 0), csr_col;
    std::vector<PairDesc> csr_pairs;
    std::vector<float2> csr_taylor;

    if (d_dtable32 && d_gtable32 && !h_pairs32.empty() && !h_r_raw.empty()) {
      // Single pass reusing precomputed h_r_raw and h_rnn from init_matvec (zero sqrt/acos/atan2)
      const bool has_taylor = !h_pairs_taylor.empty();
      csr_col.reserve((size_t)na * 16);
      csr_pairs.reserve((size_t)na * 16);
      if (has_taylor) csr_taylor.reserve((size_t)na * 16);
      for (int k = 0; k < na; ++k) {
        const double rcut = rcut_mult * h_rnn[k];
        for (int j = 0; j < na; ++j) {
          if (j == k) continue;
          const size_t pidx = (size_t)k * (size_t)(na - 1) + (j < k ? j : (j - 1));
          if (h_r_raw[pidx] <= rcut) {
            csr_col.push_back(j);
            const size_t pfull = (size_t)k * na + j;
            csr_pairs.push_back(h_pairs32[pfull]);
            if (has_taylor) csr_taylor.push_back(h_pairs_taylor[pfull]);
          }
        }
        csr_off[k + 1] = (int)csr_col.size();
      }
      p3_nnz = (int)csr_col.size();
    } else {
      // Compact near-shell D/G tables when kernel is K1/K2/K0 (single distance pass + acos/atan2 only for r <= rcut)
      std::vector<double> r_near, th_near, ph_near, row_dist(na);
      for (int k = 0; k < na; ++k) {
        double xk = h_coords[3 * k + 0], yk = h_coords[3 * k + 1], zk = h_coords[3 * k + 2];
        double rnn = 1.0e300;
        for (int j = 0; j < na; ++j) {
          if (j == k) continue;
          double dx = xk - h_coords[3 * j + 0], dy = yk - h_coords[3 * j + 1], dz = zk - h_coords[3 * j + 2];
          double r = sqrt(dx * dx + dy * dy + dz * dz);
          row_dist[j] = r;
          if (r < rnn) rnn = r;
        }
        double rcut = rcut_mult * rnn;
        for (int j = 0; j < na; ++j) {
          if (j == k) continue;
          double r = row_dist[j];
          if (r <= rcut) {
            double dx = xk - h_coords[3 * j + 0], dy = yk - h_coords[3 * j + 1], dz = zk - h_coords[3 * j + 2];
            csr_col.push_back(j);
            r_near.push_back(r);
            th_near.push_back(acos(std::max(-1.0, std::min(1.0, dz / r))));
            ph_near.push_back(atan2(dy, dx));
          }
        }
        csr_off[k + 1] = (int)csr_col.size();
      }
      p3_nnz = (int)csr_col.size();

      std::vector<double> ur, uth, rdel, thdel;
      std::vector<uint32_t> rid, tid;
      cluster_1d_tol(r_near, 1.0e-8, ur, rid, rdel);
      cluster_1d_tol(th_near, 1.0e-8, uth, tid, thdel);
      csr_pairs.resize(p3_nnz);
      for (int p = 0; p < p3_nnz; ++p) {
        csr_pairs[p] = {rid[p], tid[p], (float)cos(ph_near[p]), (float)sin(ph_near[p])};
      }
      int lnr = std::max(1, (int)ur.size()), lnth = std::max(1, (int)uth.size());
      std::vector<float> dt((size_t)lnth * d_stride, 0.0f);
      {
        WignerScratch wsc;
        std::vector<double> td64(d_stride);
        for (int i = 0; i < (int)uth.size(); ++i) {
          calc_wigner_d_fp64(lmaxmax, uth[i], td64.data(), wsc);
          for (int j = 0; j < d_stride; ++j) dt[(size_t)i * d_stride + j] = (float)td64[j];
        }
      }
      std::vector<float2> gt((size_t)lnr * g_stride, make_float2(0.0f, 0.0f));
      {
        GPackedScratch gsc;
        std::vector<double2> tg64(g_stride);
        for (int i = 0; i < (int)ur.size(); ++i) {
          build_g_axial_packed_fp64(lmaxmax, vk_re, vk_im, ur[i],
                                    h_wgnt_T, g_stride, tg64.data(), gsc);
          for (int j = 0; j < g_stride; ++j) gt[(size_t)i * g_stride + j] = make_float2((float)tg64[j].x, (float)tg64[j].y);
        }
      }
      CUDA_OK(cudaMalloc(&d_dtable32, dt.size() * sizeof(float)), -570);
      CUDA_OK(cudaMalloc(&d_gtable32, gt.size() * sizeof(float2)), -570);
      CUDA_OK(cudaMemcpyAsync(d_dtable32, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice, g_stream), -570);
      CUDA_OK(cudaMemcpyAsync(d_gtable32, gt.data(), gt.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -570);
    }

    CUDA_OK(cudaMalloc(&d_p3_csr_off, csr_off.size() * sizeof(int)), -570);
    CUDA_OK(cudaMalloc(&d_p3_csr_col, std::max<size_t>(csr_col.size(), 1) * sizeof(int)), -570);
    CUDA_OK(cudaMalloc(&d_p3_csr_pairs, std::max<size_t>(csr_pairs.size(), 1) * sizeof(PairDesc)), -570);
    CUDA_OK(cudaMalloc(&d_p3_b32, (size_t)n * nrhs * sizeof(float2)), -570);
    CUDA_OK(cudaMalloc(&d_p3_tmp32, (size_t)n * nrhs * sizeof(float2)), -570);
    CUDA_OK(cudaMemcpyAsync(d_p3_csr_off, csr_off.data(), csr_off.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -570);
    if (p3_nnz > 0) {
      CUDA_OK(cudaMemcpyAsync(d_p3_csr_col, csr_col.data(), csr_col.size() * sizeof(int), cudaMemcpyHostToDevice, g_stream), -570);
      CUDA_OK(cudaMemcpyAsync(d_p3_csr_pairs, csr_pairs.data(), csr_pairs.size() * sizeof(PairDesc), cudaMemcpyHostToDevice, g_stream), -570);
      if (!csr_taylor.empty()) {
        CUDA_OK(cudaMalloc(&d_p3_csr_taylor, csr_taylor.size() * sizeof(float2)), -570);
        CUDA_OK(cudaMemcpyAsync(d_p3_csr_taylor, csr_taylor.data(), csr_taylor.size() * sizeof(float2), cudaMemcpyHostToDevice, g_stream), -570);
      }
    }
    return 0;
  }

  int apply_precond_poly_near_f32(int nact, float2 *d_b) {
    if (p3_nnz == 0) return 0;
    size_t cnt = (size_t)n * nact;
    int blk = 256, grid = (int)((cnt + blk - 1) / blk);
    CUDA_OK(cudaMemcpyAsync(d_p3_b32, d_b, cnt * sizeof(float2), cudaMemcpyDeviceToDevice, g_stream), -571);
    const int p3_sj = (na < get_sm_count() && d_partial32 != nullptr) ? split_j : 1;
    for (int it = 0; it < p3_order; ++it) {
      int rc = dispatch_k3_reg<true, true>(nact, d_p3_csr_pairs, d_p3_csr_taylor, d_p3_csr_off, d_p3_csr_col, nullptr, d_b, d_p3_tmp32, p3_sj);
      if (rc != 0) return rc;
      p3_horner_step_f32_kernel<<<grid, blk, 0, g_stream>>>(cnt, p3_omega, d_p3_b32, d_p3_tmp32, d_b);
      CUDA_OK(cudaGetLastError(), -571);
    }
    return 0;
  }

  int apply_precond_poly_near(int nact, double2 *d_b) {
    if (p3_nnz == 0) return 0;
    size_t cnt = (size_t)n * nact;
    int blk = 256, grid = (int)((cnt + blk - 1) / blk);
    copy_f64_to_f32_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_b, d_x32);
    CUDA_OK(cudaGetLastError(), -571);
    int rc = apply_precond_poly_near_f32(nact, d_x32);
    if (rc != 0) return rc;
    copy_f32_to_f64_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_x32, d_b);
    CUDA_OK(cudaGetLastError(), -571);
    return 0;
  }

  int apply_precond_f32(int nact, float2 *d_b) {
    if (precond == PC_NONE) return 0;
    if (precond == PC_BLOCK_3D) return apply_precond_block3d_f32(nact, d_b);
    if (precond == PC_POLY_NEAR) return apply_precond_poly_near_f32(nact, d_b);
    return apply_precond_tree_f32(nact, d_b);
  }

  int apply_precond(int nact, double2 *d_b) {
    if (precond == PC_NONE) return 0;
    if (precond == PC_BLOCK_3D) return apply_precond_block3d(nact, d_b);
    if (precond == PC_POLY_NEAR) return apply_precond_poly_near(nact, d_b);
    return apply_precond_tree(nact, d_b);
  }

  int apply_matvec_then_precond_f64(
      int nact, const double2 *d_x, double2 *d_y,
      bool force_fp64, bool outer_exact_call, cudaEvent_t ev_mid = nullptr) {
    if (force_fp64 || prec == PREC_FP64) {
      int rc = apply_matvec(nact, d_x, d_y, force_fp64, outer_exact_call);
      if (rc != 0) return rc;
      if (ev_mid) cudaEventRecord(ev_mid, g_stream);
      return apply_precond(nact, d_y);
    }
    size_t cnt = (size_t)n * nact;
    int blk = 256, grid = (int)((cnt + blk - 1) / blk);
    copy_f64_to_f32_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_x, d_x32);
    CUDA_OK(cudaGetLastError(), -530);
    int rc = apply_matvec_f32(nact, d_x32, d_y32, outer_exact_call);
    if (rc != 0) return rc;
    if (ev_mid) cudaEventRecord(ev_mid, g_stream);
    rc = apply_precond_f32(nact, d_y32);
    if (rc != 0) return rc;
    copy_f32_to_f64_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_y32, d_y);
    CUDA_OK(cudaGetLastError(), -531);
    return 0;
  }

  int apply_matvec_precond_graphed_f32(int nact, const float2 *d_in, float2 *d_out, bool &use_graph) {
    if (!use_graph) {
      int rc = apply_matvec_f32(nact, d_in, d_out, false);
      if (rc != 0) return rc;
      return apply_precond_f32(nact, d_out);
    }
    GraphKey gk{d_in, d_out, nact};
    auto it = graph_cache_f32.find(gk);
    if (it == graph_cache_f32.end()) {
      // Warm up dynamic SMEM attributes and cuBLAS state on first pass when qmax > 256
      if (qmax > 256 && graph_warmed_f32.find(gk) == graph_warmed_f32.end()) {
        graph_warmed_f32[gk] = true;
        int rc = apply_matvec_f32(nact, d_in, d_out, false);
        if (rc == 0) rc = apply_precond_f32(nact, d_out);
        return rc;
      }
      CUDA_OK(cudaStreamSynchronize(g_stream), -580);
      cudaError_t c0 = cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed);
      if (c0 != cudaSuccess) {
        cudaGetLastError();
        use_graph = false;
        int rc = apply_matvec_f32(nact, d_in, d_out, false);
        if (rc == 0) rc = apply_precond_f32(nact, d_out);
        return rc;
      }
      int rc = apply_matvec_f32(nact, d_in, d_out, false);
      if (rc == 0) rc = apply_precond_f32(nact, d_out);
      cudaGraph_t graph = nullptr;
      cudaError_t c_err = cudaStreamEndCapture(g_stream, &graph);
      if (rc != 0 || c_err != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        if (rc != 0) return rc;
        cudaGetLastError();
        use_graph = false;
        rc = apply_matvec_f32(nact, d_in, d_out, false);
        if (rc == 0) rc = apply_precond_f32(nact, d_out);
        return rc;
      }
      cudaGraphExec_t exec = nullptr;
      cudaError_t i_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
      cudaGraphDestroy(graph);
      if (i_err != cudaSuccess || !exec) {
        cudaGetLastError();
        use_graph = false;
        rc = apply_matvec_f32(nact, d_in, d_out, false);
        if (rc == 0) rc = apply_precond_f32(nact, d_out);
        return rc;
      }
      it = graph_cache_f32.emplace(gk, exec).first;
    }
    CUDA_OK(cudaGraphLaunch(it->second, g_stream), -582);
    return 0;
  }

  int apply_matvec_precond_graphed(int nact, const double2 *d_in, double2 *d_out, bool use_graph) {
    if (!use_graph) {
      return apply_matvec_then_precond_f64(nact, d_in, d_out, false, false, nullptr);
    }
    GraphKey gk{d_in, d_out, nact};
    auto it = graph_cache.find(gk);
    if (it == graph_cache.end()) {
      CUDA_OK(cudaStreamSynchronize(g_stream), -580);
      CUDA_OK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed), -580);
      int rc = apply_matvec_then_precond_f64(nact, d_in, d_out, false, false, nullptr);
      cudaGraph_t graph = nullptr;
      cudaError_t c_err = cudaStreamEndCapture(g_stream, &graph);
      if (rc != 0 || c_err != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        return (rc != 0) ? rc : -580;
      }
      cudaGraphExec_t exec = nullptr;
      CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), -581);
      cudaGraphDestroy(graph);
      it = graph_cache.emplace(gk, exec).first;
    }
    CUDA_OK(cudaGraphLaunch(it->second, g_stream), -582);
    return 0;
  }
};

inline bool block_qr_gpu(const double2 *d_in, int n, int p, double2 *d_out,
                         std::vector<cuDoubleComplex> &R_host) {
  CUDA_OK(cudaMemcpyAsync(d_out, d_in, (size_t)n * p * sizeof(double2), cudaMemcpyDeviceToDevice, g_stream), false);
  R_host.assign((size_t)p * p, make_cuDoubleComplex(0.0, 0.0));
  double max_diag = 0.0;
  for (int c = 0; c < p; ++c) {
    cuDoubleComplex *qc = (cuDoubleComplex *)(d_out + (size_t)c * n);
    for (int pass = 0; pass < 2; ++pass) {
      for (int r = 0; r < c; ++r) {
        const cuDoubleComplex *qr = (const cuDoubleComplex *)(d_out + (size_t)r * n);
        cuDoubleComplex hij;
        if (cublasZdotc(g_cublas, n, qr, 1, qc, 1, &hij) != CUBLAS_STATUS_SUCCESS) return false;
        cuDoubleComplex neg_hij = make_cuDoubleComplex(-hij.x, -hij.y);
        if (cublasZaxpy(g_cublas, n, &neg_hij, qr, 1, qc, 1) != CUBLAS_STATUS_SUCCESS) return false;
        R_host[(size_t)c * p + r].x += hij.x;
        R_host[(size_t)c * p + r].y += hij.y;
      }
    }
    double nrm = 0.0;
    if (cublasDznrm2(g_cublas, n, qc, 1, &nrm) != CUBLAS_STATUS_SUCCESS) return false;
    if (!std::isfinite(nrm) || nrm <= 1.0e-280 || (c > 0 && nrm <= 1.0e-12 * std::max(max_diag, 1.0))) {
      return false;
    }
    max_diag = std::max(max_diag, nrm);
    R_host[(size_t)c * p + c] = make_cuDoubleComplex(nrm, 0.0);
    scale_copy_f64_kernel<<<(n + 255) / 256, 256, 0, g_stream>>>(n, d_out + (size_t)c * n, d_out + (size_t)c * n, 1.0 / nrm);
  }
  return true;
}

inline bool solve_block_ls_host(
    int k_blk, int p,
    const std::vector<cuDoubleComplex> &H_blk, int ld_h,
    const std::vector<cuDoubleComplex> &B0,
    std::vector<cuDoubleComplex> &Y_out,
    std::vector<double> &est_norms) {
  int M = (k_blk + 1) * p;
  int K = k_blk * p;
  std::vector<cuDoubleComplex> A((size_t)M * K);
  for (int c = 0; c < K; ++c) {
    for (int r = 0; r < M; ++r) A[(size_t)c * M + r] = H_blk[(size_t)c * ld_h + r];
  }
  std::vector<cuDoubleComplex> RHS((size_t)M * p, make_cuDoubleComplex(0.0, 0.0));
  for (int c = 0; c < p; ++c) {
    for (int r = 0; r < p; ++r) RHS[(size_t)c * M + r] = B0[(size_t)c * p + r];
  }

  std::vector<cuDoubleComplex> u(M);
  for (int c = 0; c < K; ++c) {
    int len = M - c;
    double norm2 = 0.0;
    for (int i = 0; i < len; ++i) {
      cuDoubleComplex v = A[(size_t)c * M + (c + i)];
      u[i] = v;
      norm2 += v.x * v.x + v.y * v.y;
    }
    double sigma = sqrt(norm2);
    if (sigma == 0.0 || !std::isfinite(sigma)) return false;
    double a0 = hypot(u[0].x, u[0].y);
    cuDoubleComplex phase = (a0 > 0.0)
        ? make_cuDoubleComplex(u[0].x / a0, u[0].y / a0)
        : make_cuDoubleComplex(1.0, 0.0);
    u[0].x += phase.x * sigma;
    u[0].y += phase.y * sigma;
    double u2 = 0.0;
    for (int i = 0; i < len; ++i) u2 += u[i].x * u[i].x + u[i].y * u[i].y;
    if (u2 <= 1.0e-300) continue;
    double tau_h = 2.0 / u2;

    A[(size_t)c * M + c] = make_cuDoubleComplex(-phase.x * sigma, -phase.y * sigma);
    for (int i = 1; i < len; ++i) A[(size_t)c * M + (c + i)] = make_cuDoubleComplex(0.0, 0.0);

    for (int col = c + 1; col < K; ++col) {
      double sr = 0.0, si = 0.0;
      for (int i = 0; i < len; ++i) {
        cuDoubleComplex av = A[(size_t)col * M + (c + i)];
        sr += u[i].x * av.x + u[i].y * av.y;
        si += u[i].x * av.y - u[i].y * av.x;
      }
      sr *= tau_h; si *= tau_h;
      for (int i = 0; i < len; ++i) {
        A[(size_t)col * M + (c + i)].x -= u[i].x * sr - u[i].y * si;
        A[(size_t)col * M + (c + i)].y -= u[i].x * si + u[i].y * sr;
      }
    }
    for (int ir = 0; ir < p; ++ir) {
      double sr = 0.0, si = 0.0;
      for (int i = 0; i < len; ++i) {
        cuDoubleComplex rv = RHS[(size_t)ir * M + (c + i)];
        sr += u[i].x * rv.x + u[i].y * rv.y;
        si += u[i].x * rv.y - u[i].y * rv.x;
      }
      sr *= tau_h; si *= tau_h;
      for (int i = 0; i < len; ++i) {
        RHS[(size_t)ir * M + (c + i)].x -= u[i].x * sr - u[i].y * si;
        RHS[(size_t)ir * M + (c + i)].y -= u[i].x * si + u[i].y * sr;
      }
    }
  }

  est_norms.assign(p, 0.0);
  for (int ir = 0; ir < p; ++ir) {
    double e2 = 0.0;
    for (int r = K; r < M; ++r) {
      cuDoubleComplex v = RHS[(size_t)ir * M + r];
      e2 += v.x * v.x + v.y * v.y;
    }
    est_norms[ir] = sqrt(e2);
  }

  Y_out.resize((size_t)K * p);
  for (int ir = 0; ir < p; ++ir) {
    for (int i = K - 1; i >= 0; --i) {
      cuDoubleComplex sum = RHS[(size_t)ir * M + i];
      for (int l = i + 1; l < K; ++l) {
        cuDoubleComplex ail = A[(size_t)l * M + i];
        cuDoubleComplex yl = Y_out[(size_t)ir * K + l];
        sum.x -= ail.x * yl.x - ail.y * yl.y;
        sum.y -= ail.x * yl.y + ail.y * yl.x;
      }
      cuDoubleComplex aii = A[(size_t)i * M + i];
      double denom = aii.x * aii.x + aii.y * aii.y;
      if (denom == 0.0) return false;
      Y_out[(size_t)ir * K + i] = make_cuDoubleComplex(
          (sum.x * aii.x + sum.y * aii.y) / denom,
          (sum.y * aii.x - sum.x * aii.y) / denom);
    }
  }
  return true;
}

__attribute__((constructor)) static void gmres_gpu_ctor() {
  const char *e = getenv("MSSPEC_GPU_GMRES");
  const char *es = getenv("MSSPEC_GPU_EARLY_START");
  if (e && e[0] == '1' && !(es && es[0] == '0')) {
    g_init_started = 1;
    if (pthread_create(&g_init_thread, nullptr, early_init_worker, nullptr) != 0) {
      g_init_started = 0;
    }
  }
}

struct GmresPinnedStage {
  size_t cap_norms = 0, cap_h32 = 0, cap_y32 = 0, cap_ptrs = 0;
  double *norms = nullptr;
  float2 *h32 = nullptr;
  float2 *y32 = nullptr;
  void **ptrs = nullptr;

  template <typename T>
  static void ensure_buf(T *&ptr, size_t &cap, size_t need) {
    if (need <= cap) return;
    if (ptr) cudaFreeHost(ptr);
    ptr = nullptr;
    cap = 0;
    if (need == 0) return;
    if (cudaHostAlloc(&ptr, need * sizeof(T), cudaHostAllocDefault) == cudaSuccess) {
      cap = need;
    }
  }

  bool ensure(int nrhs, int mmax) {
    ensure_buf(norms, cap_norms, (size_t)std::max(nrhs, 1));
    ensure_buf(h32, cap_h32, (size_t)(mmax + 1) * std::max(nrhs, 1));
    ensure_buf(y32, cap_y32, (size_t)(mmax + 1) * std::max(nrhs, 1));
    ensure_buf(ptrs, cap_ptrs, (size_t)4 * std::max(nrhs, 1));
    return norms && h32 && y32 && ptrs;
  }
};

inline GmresPinnedStage g_pin_stage;

} // namespace gmres_gpu

// ---------------------------------------------------------------------------
// Fortran-callable entry point
// ---------------------------------------------------------------------------
extern "C" void gmres_gpu_solve_(
    const int *n_p,
    const int *na_p,
    const int *nrhs_p,
    const int *lmaxmax_p,
    const int *qmax_p,
    const int *ngcache_p,
    const double *vk_re_p,
    const double *vk_im_p,
    const double *coords,
    const int *atom_lmax,
    const int *atom_q,
    const int *atom_base,
    const cuDoubleComplex *atom_tl,
    const double *gntab,
    const cuDoubleComplex *b_in,
    cuDoubleComplex *x_out,
    const int *use_tree_p,
    const int *tree_parent,
    const int *tree_visit,
    const cuDoubleComplex *dinv,
    const cuDoubleComplex *eup,
    const cuDoubleComplex *edn,
    const int *maxit_p,
    const double *tol_p,
    const int *restart_p,
    const int *check_mv_p,
    const cuDoubleComplex *x_check,
    const cuDoubleComplex *y_ref_check,
    const int *check_tree_p,
    const cuDoubleComplex *y_tree_ref_check,
    int *info_p) {
  using namespace gmres_gpu;
  *info_p = 0;
  double init_wait_s = 0.0;
  if (ensure_cuda_ready(&init_wait_s) != 0) {
    fprintf(stderr, "GPU_GMRES init failed: %s\n", g_init_msg);
    *info_p = -300;
    return;
  }

  const int n = *n_p, na = *na_p, nrhs = *nrhs_p;
  const int lmaxmax = *lmaxmax_p, qmax = *qmax_p, ngcache = *ngcache_p;
  const double vk_re = *vk_re_p, vk_im = *vk_im_p;
  const int maxit = *maxit_p;
  const double tol = *tol_p;
  int mmax = std::max(2, *restart_p);
  const char *r_env = getenv("MSSPEC_GPU_GMRES_RESTART");
  if (r_env && *r_env) {
    int rv = atoi(r_env);
    if (rv >= 2 && rv <= 40) mmax = rv;
  }

  const char *kern_s = getenv("MSSPEC_GPU_GMRES_KERNEL");
  const char *prec_s = getenv("MSSPEC_GPU_GMRES_PREC");
  const char *pc_s = getenv("MSSPEC_GPU_GMRES_PRECOND");
  const char *or_s = getenv("MSSPEC_GPU_GMRES_ORTHO");

  bool is_k5 = false;
  KernelKind kern = parse_kernel(kern_s, &is_k5);
  PrecMode pm = parse_prec(prec_s, kern);
  PrecondKind pc = parse_precond(pc_s);
  if (pc == PC_TREE_GPU_HOST && *use_tree_p != 1) pc = PC_TREE_GPU;
  OrthoKind orth = parse_ortho(or_s);

  int use_block = (env_int("MSSPEC_GPU_GMRES_BLOCK", 0) == 1 && nrhs > 1) ? 1 : 0;
  bool graph_safe_k = (kern == K_K0_FP64_AXIAL || kern == K_K2_AXIAL_ONTHEFLY || kern == K_K3_AXIAL_CACHED);
  bool graph_safe_pc = (pc == PC_NONE || pc == PC_TREE_GPU || pc == PC_TREE_GPU_HOST || pc == PC_BLOCK_3D || pc == PC_POLY_NEAR);
  const char *gr_env = getenv("MSSPEC_GPU_GMRES_GRAPH");
  int want_graph = (gr_env && *gr_env)
      ? ((atoi(gr_env) == 1) ? 1 : 0)
      : ((pc == PC_TREE_GPU || pc == PC_TREE_GPU_HOST || n >= 40000) ? 1 : 0);
  int use_graph = (want_graph == 1 && graph_safe_k && graph_safe_pc) ? 1 : 0;
  int use_warmstart = (env_int("MSSPEC_GPU_GMRES_WARMSTART", 0) == 1) ? 1 : 0;
  const bool use_fp32_inner = (pm != PREC_FP64 && use_block == 0);

  const char *kern_name = kernel_name_str(kern, is_k5);
  const char *prec_name = (pm == PREC_FP64) ? "fp64" : (pm == PREC_MP32_REF ? "mp32_ref" : "mp32");
  const char *pc_name = precond_name_str(pc);
  const char *or_name = (orth == ORTHO_MGS) ? "mgs" : "reorth_classical";

  double t_setup0 = now_sec();
  SolverGPU solver;
  solver.is_k5_alias = is_k5;
  solver.precond = pc;
  solver.ortho = orth;

  int rc = solver.init_matvec(n, na, nrhs, lmaxmax, qmax, ngcache, vk_re, vk_im,
                              coords, atom_lmax, atom_q, atom_base, atom_tl, gntab, kern, pm,
                              (*check_mv_p == 1));
  if (rc != 0) { *info_p = rc; return; }
  if (pc == PC_TREE_GPU_HOST && *use_tree_p == 1) {
    rc = solver.init_tree_host(tree_parent, tree_visit, dinv, eup, edn);
    if (rc != 0) { *info_p = rc; return; }
  } else if (pc == PC_TREE_GPU) {
    rc = solver.init_tree_gpu(gntab, (*check_tree_p == 1));
    if (rc != 0) { *info_p = rc; return; }
  } else if (pc == PC_BLOCK_3D) {
    rc = solver.init_p2_block3d(gntab, (*check_tree_p == 1));
    if (rc != 0) { *info_p = rc; return; }
  } else if (pc == PC_POLY_NEAR) {
    rc = solver.init_p3_poly_near(gntab);
    if (rc != 0) { *info_p = rc; return; }
  }

  if (!g_pin_stage.ensure(nrhs, mmax)) {
    *info_p = -310;
    return;
  }

  double2 *d_V = nullptr, *d_BPRE = nullptr, *d_R = nullptr, *d_X = nullptr;
  double2 *d_PACK = nullptr, *d_W = nullptr, *d_AX = nullptr;
  double2 *d_h_all = nullptr, *d_dh_all = nullptr, *d_y_vec = nullptr;
  float2 *d_V32 = nullptr, *d_PACK32 = nullptr, *d_W32 = nullptr;
  float2 *d_h32_all = nullptr, *d_dh32_all = nullptr, *d_y32_vec = nullptr;
  void **d_bptrs = nullptr;
  double *d_wnorm_all = nullptr;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;

  auto free_ws = [&]() {
    if (ev0) { cudaEventDestroy(ev0); ev0 = nullptr; }
    if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
    if (ev2) { cudaEventDestroy(ev2); ev2 = nullptr; }
    if (ev3) { cudaEventDestroy(ev3); ev3 = nullptr; }
    if (d_V) cudaFree(d_V);
    if (d_BPRE) cudaFree(d_BPRE);
    if (d_R) cudaFree(d_R);
    if (d_X) cudaFree(d_X);
    if (d_PACK) cudaFree(d_PACK);
    if (d_W) cudaFree(d_W);
    if (d_AX) cudaFree(d_AX);
    if (d_h_all) cudaFree(d_h_all);
    if (d_dh_all) cudaFree(d_dh_all);
    if (d_y_vec) cudaFree(d_y_vec);
    if (d_V32) cudaFree(d_V32);
    if (d_PACK32) cudaFree(d_PACK32);
    if (d_W32) cudaFree(d_W32);
    if (d_h32_all) cudaFree(d_h32_all);
    if (d_dh32_all) cudaFree(d_dh32_all);
    if (d_y32_vec) cudaFree(d_y32_vec);
    if (d_bptrs) cudaFree(d_bptrs);
    if (d_wnorm_all) cudaFree(d_wnorm_all);
  };

  size_t vec_bytes = (size_t)n * nrhs * sizeof(double2);
  size_t vec32_bytes = (size_t)n * nrhs * sizeof(float2);
  size_t v_bytes = (size_t)n * (mmax + 1) * nrhs * sizeof(double2);
  size_t v32_bytes = (size_t)n * (mmax + 1) * nrhs * sizeof(float2);
  size_t h_all_cnt = (size_t)(mmax + 1) * std::max(nrhs * nrhs, 1);
  size_t y_vec_cnt = (size_t)(mmax + 1) * std::max(nrhs * nrhs, 1);
  bool need_f64_inner = !use_fp32_inner;
  bool need_f64_chk = (need_f64_inner || *check_mv_p == 1 || *check_tree_p == 1);

  if (cudaEventCreate(&ev0) != cudaSuccess ||
      cudaEventCreate(&ev1) != cudaSuccess ||
      cudaEventCreate(&ev2) != cudaSuccess ||
      cudaEventCreate(&ev3) != cudaSuccess ||
      cudaMalloc(&d_BPRE, vec_bytes) != cudaSuccess ||
      cudaMalloc(&d_R, vec_bytes) != cudaSuccess ||
      cudaMalloc(&d_X, vec_bytes) != cudaSuccess ||
      cudaMalloc(&d_AX, vec_bytes) != cudaSuccess ||
      cudaMalloc(&d_wnorm_all, std::max(nrhs, 1) * sizeof(double)) != cudaSuccess ||
      (need_f64_chk && (cudaMalloc(&d_PACK, vec_bytes) != cudaSuccess ||
                        cudaMalloc(&d_W, vec_bytes) != cudaSuccess)) ||
      (need_f64_inner && (cudaMalloc(&d_V, v_bytes) != cudaSuccess ||
                          cudaMalloc(&d_h_all, h_all_cnt * sizeof(double2)) != cudaSuccess ||
                          cudaMalloc(&d_dh_all, h_all_cnt * sizeof(double2)) != cudaSuccess ||
                          cudaMalloc(&d_y_vec, y_vec_cnt * sizeof(double2)) != cudaSuccess)) ||
      (use_fp32_inner && (cudaMalloc(&d_V32, v32_bytes) != cudaSuccess ||
                          cudaMalloc(&d_PACK32, vec32_bytes) != cudaSuccess ||
                          cudaMalloc(&d_W32, vec32_bytes) != cudaSuccess ||
                          cudaMalloc(&d_h32_all, (size_t)(mmax + 1) * std::max(nrhs, 1) * sizeof(float2)) != cudaSuccess ||
                          cudaMalloc(&d_dh32_all, (size_t)(mmax + 1) * std::max(nrhs, 1) * sizeof(float2)) != cudaSuccess ||
                          cudaMalloc(&d_y32_vec, (size_t)(mmax + 1) * std::max(nrhs, 1) * sizeof(float2)) != cudaSuccess ||
                          cudaMalloc(&d_bptrs, (size_t)4 * std::max(nrhs, 1) * sizeof(void *)) != cudaSuccess))) {
    fprintf(stderr, "GPU_GMRES cudaMalloc workspace failed\n");
    free_ws();
    *info_p = -310;
    return;
  }
  if (use_fp32_inner) {
    cudaMemsetAsync(d_h32_all, 0, (size_t)(mmax + 1) * std::max(nrhs, 1) * sizeof(float2), g_stream);
    cudaMemsetAsync(d_dh32_all, 0, (size_t)(mmax + 1) * std::max(nrhs, 1) * sizeof(float2), g_stream);
  }

  if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
    free_ws(); *info_p = -311; return;
  }
  double setup_s = now_sec() - t_setup0;

  if (*check_mv_p == 1) {
    if (cudaMemcpyAsync(d_PACK, x_check, vec_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        solver.apply_matvec(nrhs, d_PACK, d_W, false, false) != 0 ||
        cudaStreamSynchronize(g_stream) != cudaSuccess) {
      free_ws(); *info_p = -320; return;
    }
    std::vector<cuDoubleComplex> yg((size_t)n * nrhs);
    cudaMemcpy(yg.data(), d_W, vec_bytes, cudaMemcpyDeviceToHost);
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < yg.size(); ++i) {
      double dr = yg[i].x - y_ref_check[i].x;
      double di = yg[i].y - y_ref_check[i].y;
      err2 += dr * dr + di * di;
      ref2 += y_ref_check[i].x * y_ref_check[i].x + y_ref_check[i].y * y_ref_check[i].y;
    }
    double rel = sqrt(err2) / std::max(sqrt(ref2), 1e-300);
    printf("GPU_GMRES_CHECK_MV kernel=%s prec=%s rel_err=%.6e\n", kern_name, prec_name, rel);
    fflush(stdout);
  }

  if (*check_tree_p == 1 && (pc == PC_TREE_GPU || pc == PC_BLOCK_3D || (pc == PC_TREE_GPU_HOST && *use_tree_p == 1))) {
    if (cudaMemcpyAsync(d_W, b_in, vec_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        solver.apply_precond(nrhs, d_W) != 0 ||
        cudaStreamSynchronize(g_stream) != cudaSuccess) {
      free_ws(); *info_p = -321; return;
    }
    std::vector<cuDoubleComplex> yt((size_t)n * nrhs);
    cudaMemcpy(yt.data(), d_W, vec_bytes, cudaMemcpyDeviceToHost);
    double err2 = 0.0, ref2 = 0.0;
    if (pc == PC_TREE_GPU_HOST) {
      for (size_t i = 0; i < yt.size(); ++i) {
        double dr = yt[i].x - y_tree_ref_check[i].x;
        double di = yt[i].y - y_tree_ref_check[i].y;
        err2 += dr * dr + di * di;
        ref2 += y_tree_ref_check[i].x * y_tree_ref_check[i].x + y_tree_ref_check[i].y * y_tree_ref_check[i].y;
      }
    } else if (pc == PC_BLOCK_3D) {
      std::vector<double2> y_blk(yt.size(), make_double2(0.0, 0.0));
      if (solver.p2_core_dim > 0) {
        int cd = solver.p2_core_dim;
        for (int ir = 0; ir < nrhs; ++ir) {
          for (int r = 0; r < cd; ++r) {
            double sr = 0.0, si = 0.0;
            for (int col = 0; col < cd; ++col) {
              float2 a = solver.h_chk_p2_core_mat[(size_t)col * cd + r];
              cuDoubleComplex z = yt[(size_t)ir * n + solver.h_chk_p2_core_map[col]];
              sr += (double)a.x * z.x - (double)a.y * z.y;
              si += (double)a.x * z.y + (double)a.y * z.x;
            }
            y_blk[(size_t)ir * n + solver.h_chk_p2_core_map[r]] = make_double2(sr, si);
          }
        }
      }
      int bp = solver.p2_b_pad;
      size_t q2 = (size_t)bp * bp;
      for (int b = 0; b < solver.p2_n_unif; ++b) {
        const float2 *Ab = solver.h_chk_p2_unif_mats.data() + (size_t)b * q2;
        const int *mp = solver.h_chk_p2_unif_map.data() + (size_t)b * bp;
        for (int ir = 0; ir < nrhs; ++ir) {
          for (int r = 0; r < bp; ++r) {
            int gr = mp[r];
            if (gr < 0) continue;
            double sr = 0.0, si = 0.0;
            for (int col = 0; col < bp; ++col) {
              int gc = mp[col];
              if (gc < 0) continue;
              float2 a = Ab[(size_t)col * bp + r];
              cuDoubleComplex z = yt[(size_t)ir * n + gc];
              sr += (double)a.x * z.x - (double)a.y * z.y;
              si += (double)a.x * z.y + (double)a.y * z.x;
            }
            y_blk[(size_t)ir * n + gr] = make_double2(sr, si);
          }
        }
      }
      for (size_t i = 0; i < y_blk.size(); ++i) {
        double dr = y_blk[i].x - b_in[i].x;
        double di = y_blk[i].y - b_in[i].y;
        err2 += dr * dr + di * di;
        ref2 += b_in[i].x * b_in[i].x + b_in[i].y * b_in[i].y;
      }
    } else {
      std::vector<double2> y_at(yt.size());
      for (size_t i = 0; i < yt.size(); ++i) y_at[i] = make_double2(yt[i].x, yt[i].y);
      size_t q2 = (size_t)qmax * qmax;
      for (int c = 1; c < na; ++c) {
        int p = solver.h_chk_p0[c];
        int qp = solver.h_atom_q[p], qc = solver.h_atom_q[c];
        int pbase = solver.h_atom_base[p], cbase = solver.h_atom_base[c];
        const double2 *epc = solver.h_chk_ep64.data() + (size_t)c * q2;
        const double2 *ecc = solver.h_chk_ec64.data() + (size_t)c * q2;
        for (int ir = 0; ir < nrhs; ++ir) {
          for (int r = 0; r < qp; ++r) {
            double sr = 0.0, si = 0.0;
            for (int col = 0; col < qc; ++col) {
              double2 e = epc[(size_t)col * qmax + r];
              cuDoubleComplex x = yt[(size_t)ir * n + (cbase + col)];
              sr += e.x * x.x - e.y * x.y;
              si += e.x * x.y + e.y * x.x;
            }
            y_at[(size_t)ir * n + (pbase + r)].x += sr;
            y_at[(size_t)ir * n + (pbase + r)].y += si;
          }
          for (int r = 0; r < qc; ++r) {
            double sr = 0.0, si = 0.0;
            for (int col = 0; col < qp; ++col) {
              double2 e = ecc[(size_t)col * qmax + r];
              cuDoubleComplex x = yt[(size_t)ir * n + (pbase + col)];
              sr += e.x * x.x - e.y * x.y;
              si += e.x * x.y + e.y * x.x;
            }
            y_at[(size_t)ir * n + (cbase + r)].x += sr;
            y_at[(size_t)ir * n + (cbase + r)].y += si;
          }
        }
      }
      for (size_t i = 0; i < y_at.size(); ++i) {
        double dr = y_at[i].x - b_in[i].x;
        double di = y_at[i].y - b_in[i].y;
        err2 += dr * dr + di * di;
        ref2 += b_in[i].x * b_in[i].x + b_in[i].y * b_in[i].y;
      }
    }
    double rel = sqrt(err2) / std::max(sqrt(ref2), 1e-300);
    printf("GPU_GMRES_CHECK_TREE precond=%s prec=%s rel_err=%.6e\n", pc_name, prec_name, rel);
    fflush(stdout);
  }

  int rho_m = env_int("MSSPEC_GPU_RHO_PROBE", 0);
  if (rho_m > 0) {
    rho_m = std::min(rho_m, std::min(n, 200));
    int rho_precond = env_int("MSSPEC_GPU_RHO_PRECOND", 0);
    const char *rho_dump = std::getenv("MSSPEC_GPU_RHO_DUMP");
    double trho0 = now_sec();

    double2 *d_vr = nullptr, *d_wr = nullptr, *d_hr = nullptr, *d_dhr = nullptr;
    auto free_rho = [&]() {
      if (d_vr) cudaFree(d_vr);
      if (d_wr) cudaFree(d_wr);
      if (d_hr) cudaFree(d_hr);
      if (d_dhr) cudaFree(d_dhr);
    };
    if (cudaMalloc(&d_vr, (size_t)n * (rho_m + 1) * sizeof(double2)) != cudaSuccess ||
        cudaMalloc(&d_wr, (size_t)n * sizeof(double2)) != cudaSuccess ||
        cudaMalloc(&d_hr, (size_t)(rho_m + 1) * sizeof(double2)) != cudaSuccess ||
        cudaMalloc(&d_dhr, (size_t)(rho_m + 1) * sizeof(double2)) != cudaSuccess) {
      free_rho();
      free_ws();
      *info_p = -391;
      return;
    }

    std::vector<double2> h_v0(n);
    std::mt19937_64 rng_rho(20260401ULL);
    std::normal_distribution<double> nd_rho(0.0, 1.0);
    double nrm0 = 0.0;
    for (int i = 0; i < n; ++i) {
      double re = nd_rho(rng_rho), im = nd_rho(rng_rho);
      h_v0[i] = make_double2(re, im);
      nrm0 += re * re + im * im;
    }
    double inv0 = 1.0 / std::sqrt(std::max(nrm0, 1.0e-300));
    for (int i = 0; i < n; ++i) {
      h_v0[i].x *= inv0;
      h_v0[i].y *= inv0;
    }
    if (cudaMemcpyAsync(d_vr, h_v0.data(), (size_t)n * sizeof(double2), cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
      free_rho();
      free_ws();
      *info_p = -392;
      return;
    }

    std::vector<double2> H_rho((size_t)rho_m * rho_m, make_double2(0.0, 0.0));
    std::vector<double2> h1_h(rho_m + 1), h2_h(rho_m + 1);
    cuDoubleComplex one64_r = make_cuDoubleComplex(1.0, 0.0);
    cuDoubleComplex zero64_r = make_cuDoubleComplex(0.0, 0.0);
    cuDoubleComplex neg64_r = make_cuDoubleComplex(-1.0, 0.0);

    int m_done = rho_m;
    for (int j = 0; j < rho_m; ++j) {
      const double2 *d_vj = d_vr + (size_t)j * n;
      int rrc = solver.apply_matvec(1, d_vj, d_wr, solver.d_pairs64 != nullptr, true);
      if (rrc == 0 && rho_precond == 1) {
        rrc = solver.apply_precond(1, d_wr);
      }
      if (rrc != 0) {
        free_rho();
        free_ws();
        *info_p = rrc;
        return;
      }

      // Compute w = (I - A) v_j (if rho_precond==0) or (I - M^-1 A) v_j (if rho_precond==1).
      int blk_r = 256, grid_r = (n + blk_r - 1) / blk_r;
      r_sub_ax_f64_kernel<<<grid_r, blk_r, 0, g_stream>>>((size_t)n, d_vj, d_wr, d_wr);
      if (cudaGetLastError() != cudaSuccess) {
        free_rho();
        free_ws();
        *info_p = -393;
        return;
      }

      int hlen = j + 1;
      if (cublasZgemv(g_cublas, CUBLAS_OP_C, n, hlen, &one64_r,
                      (const cuDoubleComplex *)d_vr, n, (const cuDoubleComplex *)d_wr, 1,
                      &zero64_r, (cuDoubleComplex *)d_hr, 1) != CUBLAS_STATUS_SUCCESS ||
          cublasZgemv(g_cublas, CUBLAS_OP_N, n, hlen, &neg64_r,
                      (const cuDoubleComplex *)d_vr, n, (const cuDoubleComplex *)d_hr, 1,
                      &one64_r, (cuDoubleComplex *)d_wr, 1) != CUBLAS_STATUS_SUCCESS ||
          cublasZgemv(g_cublas, CUBLAS_OP_C, n, hlen, &one64_r,
                      (const cuDoubleComplex *)d_vr, n, (const cuDoubleComplex *)d_wr, 1,
                      &zero64_r, (cuDoubleComplex *)d_dhr, 1) != CUBLAS_STATUS_SUCCESS ||
          cublasZgemv(g_cublas, CUBLAS_OP_N, n, hlen, &neg64_r,
                      (const cuDoubleComplex *)d_vr, n, (const cuDoubleComplex *)d_dhr, 1,
                      &one64_r, (cuDoubleComplex *)d_wr, 1) != CUBLAS_STATUS_SUCCESS) {
        free_rho();
        free_ws();
        *info_p = -394;
        return;
      }

      cudaMemcpyAsync(h1_h.data(), d_hr, (size_t)hlen * sizeof(double2), cudaMemcpyDeviceToHost, g_stream);
      cudaMemcpyAsync(h2_h.data(), d_dhr, (size_t)hlen * sizeof(double2), cudaMemcpyDeviceToHost, g_stream);
      if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
        free_rho();
        free_ws();
        *info_p = -395;
        return;
      }
      for (int r = 0; r < hlen; ++r) {
        H_rho[(size_t)r * rho_m + j] = make_double2(h1_h[r].x + h2_h[r].x, h1_h[r].y + h2_h[r].y);
      }

      double h_next = 0.0;
      if (cublasDznrm2(g_cublas, n, (const cuDoubleComplex *)d_wr, 1, &h_next) != CUBLAS_STATUS_SUCCESS ||
          !std::isfinite(h_next)) {
        free_rho();
        free_ws();
        *info_p = -390;
        return;
      }
      if (h_next <= 1.0e-14) {
        m_done = j + 1;
        break;
      }
      if (j + 1 < rho_m) {
        H_rho[(size_t)(j + 1) * rho_m + j] = make_double2(h_next, 0.0);
        scale_copy_f64_kernel<<<grid_r, blk_r, 0, g_stream>>>(
            n, d_wr, d_vr + (size_t)(j + 1) * n, 1.0 / h_next);
        if (cudaGetLastError() != cudaSuccess) {
          free_rho();
          free_ws();
          *info_p = -396;
          return;
        }
      }
    }

    if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
      free_rho();
      free_ws();
      *info_p = -397;
      return;
    }
    double rho_wall_s = now_sec() - trho0;

    if (rho_dump && rho_dump[0]) {
      std::FILE *fp_r = std::fopen(rho_dump, "wb");
      if (fp_r) {
        int32_t m_out = (int32_t)m_done;
        std::fwrite(&m_out, sizeof(int32_t), 1, fp_r);
        for (int r = 0; r < m_done; ++r) {
          std::fwrite(&H_rho[(size_t)r * rho_m], sizeof(double2), (size_t)m_done, fp_r);
        }
        std::fclose(fp_r);
      }
    }

    free_rho();
    printf("GPU_RHO_PROBE precond_mode=%d prec=%s m=%d wall_s=%.4f\n",
           rho_precond, prec_name, m_done, rho_wall_s);
    fflush(stdout);
    if (env_int("MSSPEC_GPU_RHO_EXIT", 1) == 1) {
      std::memset(x_out, 0, vec_bytes);
      free_ws();
      *info_p = 0;
      return;
    }
  }

  double t_solve0 = now_sec();
  double matvec_s = 0.0, precond_s = 0.0, ortho_s = 0.0;
  int n_matvec = 0;
  int ws_used = 0;

  auto accum_event = [&](cudaEvent_t a, cudaEvent_t b, double &acc_s) {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess) {
      acc_s += 1.0e-3 * (double)ms;
    }
  };

  if (cudaMemcpyAsync(d_BPRE, b_in, vec_bytes, cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
      cudaMemsetAsync(d_X, 0, vec_bytes, g_stream) != cudaSuccess) {
    free_ws(); *info_p = -330; return;
  }

  cudaEventRecord(ev0, g_stream);
  if (solver.apply_precond(nrhs, d_BPRE) != 0) {
    free_ws(); *info_p = -331; return;
  }
  cudaEventRecord(ev1, g_stream);
  cudaMemcpyAsync(d_R, d_BPRE, vec_bytes, cudaMemcpyDeviceToDevice, g_stream);
  vec_norm2_batch_f64_kernel<<<std::max(nrhs, 1), 256, 0, g_stream>>>(n, nrhs, d_BPRE, d_wnorm_all);
  if (cudaGetLastError() != cudaSuccess) {
    free_ws(); *info_p = -151; return;
  }
  cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nrhs * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
  if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
    free_ws(); *info_p = -151; return;
  }
  accum_event(ev0, ev1, precond_s);

  std::vector<double> bnorms(nrhs, 0.0), rnorms(nrhs, 0.0), beta_rhs(nrhs, 0.0), cr(mmax * nrhs, 0.0);
  std::vector<int> active(nrhs, 1), inner(nrhs, 0), ksteps(nrhs, 0), iters(nrhs, 0), aidx(nrhs, 0), broke(nrhs, 0);

  for (int ir = 0; ir < nrhs; ++ir) {
    bnorms[ir] = g_pin_stage.norms[ir];
    if (!std::isfinite(bnorms[ir])) { free_ws(); *info_p = -151 - ir; return; }
    if (bnorms[ir] <= 1.0e-280) active[ir] = 0;
  }

  if (use_warmstart == 1 && !(*check_mv_p == 1) && !(*check_tree_p == 1)) {
    std::vector<double2> ws_local;
    {
      pthread_mutex_lock(&g_init_mutex);
      if (g_ws_na == na && g_ws_nrhs == nrhs && (int)g_ws_atom_q.size() == na && !g_ws_x.empty()) {
        int n_old = 0;
        for (int a = 0; a < na; ++a) n_old += g_ws_atom_q[a];
        if ((int)g_ws_x.size() == n_old * nrhs) {
          ws_local.assign((size_t)n * nrhs, make_double2(0.0, 0.0));
          for (int ir = 0; ir < nrhs; ++ir) {
            for (int a = 0; a < na; ++a) {
              int qc = std::min(g_ws_atom_q[a], atom_q[a]);
              const double2 *src_a = g_ws_x.data() + (size_t)ir * n_old + g_ws_atom_base[a];
              double2 *dst_a = ws_local.data() + (size_t)ir * n + atom_base[a];
              std::memcpy(dst_a, src_a, (size_t)qc * sizeof(double2));
            }
          }
        }
      }
      pthread_mutex_unlock(&g_init_mutex);
    }
    if (!ws_local.empty()) {
      cudaMemcpyAsync(d_X, ws_local.data(), vec_bytes, cudaMemcpyHostToDevice, g_stream);
      cudaEventRecord(ev0, g_stream);
      rc = solver.apply_matvec_then_precond_f64(nrhs, d_X, d_AX, pm == PREC_MP32_REF, true, ev1);
      if (rc != 0) { free_ws(); *info_p = rc; return; }
      cudaEventRecord(ev2, g_stream);
      size_t cnt = (size_t)n * nrhs;
      r_sub_ax_f64_kernel<<<(int)((cnt + 255) / 256), 256, 0, g_stream>>>(cnt, d_BPRE, d_AX, d_R);
      vec_norm2_batch_f64_kernel<<<std::max(nrhs, 1), 256, 0, g_stream>>>(n, nrhs, d_R, d_wnorm_all);
      cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nrhs * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
      cudaStreamSynchronize(g_stream);
      accum_event(ev0, ev1, matvec_s);
      ++n_matvec;
      accum_event(ev1, ev2, precond_s);
      for (int ir = 0; ir < nrhs; ++ir) {
        double rnorm_ws = g_pin_stage.norms[ir];
        if (std::isfinite(rnorm_ws) && rnorm_ws < bnorms[ir]) {
          ws_used = 1;
        } else {
          cudaMemsetAsync(d_X + (size_t)ir * n, 0, (size_t)n * sizeof(double2), g_stream);
          cudaMemcpyAsync(d_R + (size_t)ir * n, d_BPRE + (size_t)ir * n, (size_t)n * sizeof(double2), cudaMemcpyDeviceToDevice, g_stream);
        }
      }
    }
  }

  auto any_active = [&]() {
    for (int ir = 0; ir < nrhs; ++ir) if (active[ir]) return true;
    return false;
  };

  size_t v_rhs_stride = (size_t)n * (mmax + 1);
  const cuDoubleComplex one64 = make_cuDoubleComplex(1.0, 0.0);
  const cuDoubleComplex zero64 = make_cuDoubleComplex(0.0, 0.0);
  const cuDoubleComplex neg64 = make_cuDoubleComplex(-1.0, 0.0);
  const cuComplex one32 = make_cuComplex(1.0f, 0.0f);
  const cuComplex zero32 = make_cuComplex(0.0f, 0.0f);
  const cuComplex neg32 = make_cuComplex(-1.0f, 0.0f);

  // Optional Block GMRES outer loop (shared block subspace across active RHS columns)
  bool block_fallback = false;
  if (use_block == 1) {
    std::vector<cuDoubleComplex> H_blk, B0, R_sub, Y_blk;
    std::vector<double> est_norms;
    std::vector<cuDoubleComplex> h_step, dh_step;
    std::vector<int> b_act_idx(nrhs);

    auto blas_chk = [&](cublasStatus_t st, int code) -> bool {
      if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "GPU_GMRES Block cuBLAS error status=%d\n", (int)st);
        free_ws(); *info_p = code;
        return false;
      }
      return true;
    };

    while (any_active()) {
      vec_norm2_batch_f64_kernel<<<std::max(nrhs, 1), 256, 0, g_stream>>>(n, nrhs, d_R, d_wnorm_all);
      cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nrhs * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
      cudaStreamSynchronize(g_stream);

      int p_act = 0;
      for (int ir = 0; ir < nrhs; ++ir) {
        if (!active[ir]) continue;
        double beta = g_pin_stage.norms[ir];
        if (!std::isfinite(beta)) { free_ws(); *info_p = -161 - ir; return; }
        if (beta <= tol * std::max(bnorms[ir], 1.0e-280)) {
          active[ir] = 0;
        } else {
          b_act_idx[p_act] = ir;
          cudaMemcpyAsync(d_PACK + (size_t)p_act * n, d_R + (size_t)ir * n,
                          (size_t)n * sizeof(double2), cudaMemcpyDeviceToDevice, g_stream);
          ++p_act;
        }
      }
      if (p_act == 0) break;
      if (p_act == 1) {
        block_fallback = true;
        break;
      }
      for (int idx = 0; idx < p_act; ++idx) {
        if (iters[b_act_idx[idx]] >= maxit) { free_ws(); *info_p = -201 - b_act_idx[idx]; return; }
      }

      if (!block_qr_gpu(d_PACK, n, p_act, d_V, B0)) {
        block_fallback = true;
        break;
      }

      int ld_h = (mmax + 1) * p_act;
      H_blk.assign((size_t)ld_h * (mmax * p_act), zero64);
      int k_blk = 0;
      bool breakdown_qr = false;
      for (int j = 0; j < mmax && iters[b_act_idx[0]] < maxit; ++j) {
        const double2 *cur_v = d_V + (size_t)j * n * p_act;
        bool step_graphed = (use_graph == 1);
        if (step_graphed) {
          cudaEventRecord(ev0, g_stream);
          rc = solver.apply_matvec_precond_graphed(p_act, cur_v, d_W, true);
          if (rc != 0) { free_ws(); *info_p = rc; return; }
          cudaEventRecord(ev1, g_stream);
        } else {
          cudaEventRecord(ev0, g_stream);
          rc = solver.apply_matvec_then_precond_f64(p_act, cur_v, d_W, false, false, ev1);
          if (rc != 0) { free_ws(); *info_p = rc; return; }
          cudaEventRecord(ev2, g_stream);
        }
        ++n_matvec;

        double to0_host = now_sec();
        int k_prev = (j + 1) * p_act;
        if (!blas_chk(cublasZgemm(g_cublas, CUBLAS_OP_C, CUBLAS_OP_N, k_prev, p_act, n, &one64,
                                  (const cuDoubleComplex *)d_V, n, (const cuDoubleComplex *)d_W, n,
                                  &zero64, (cuDoubleComplex *)d_h_all, k_prev), -170)) return;
        if (!blas_chk(cublasZgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, p_act, k_prev, &neg64,
                                  (const cuDoubleComplex *)d_V, n, (const cuDoubleComplex *)d_h_all, k_prev,
                                  &one64, (cuDoubleComplex *)d_W, n), -170)) return;
        if (!blas_chk(cublasZgemm(g_cublas, CUBLAS_OP_C, CUBLAS_OP_N, k_prev, p_act, n, &one64,
                                  (const cuDoubleComplex *)d_V, n, (const cuDoubleComplex *)d_W, n,
                                  &zero64, (cuDoubleComplex *)d_dh_all, k_prev), -170)) return;
        if (!blas_chk(cublasZgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, p_act, k_prev, &neg64,
                                  (const cuDoubleComplex *)d_V, n, (const cuDoubleComplex *)d_dh_all, k_prev,
                                  &one64, (cuDoubleComplex *)d_W, n), -170)) return;

        size_t scnt = (size_t)k_prev * p_act;
        h_step.resize(scnt);
        dh_step.resize(scnt);
        cudaMemcpyAsync(h_step.data(), d_h_all, scnt * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, g_stream);
        cudaMemcpyAsync(dh_step.data(), d_dh_all, scnt * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, g_stream);
        cudaEventRecord(ev3, g_stream);
        cudaStreamSynchronize(g_stream);
        accum_event(ev0, ev1, matvec_s);
        if (!step_graphed) accum_event(ev1, ev2, precond_s);
        accum_event(step_graphed ? ev1 : ev2, ev3, ortho_s);
        double to_h0 = now_sec();
        for (int c = 0; c < p_act; ++c) {
          for (int r = 0; r < k_prev; ++r) {
            size_t si = (size_t)c * k_prev + r;
            H_blk[(size_t)(j * p_act + c) * ld_h + r] = make_cuDoubleComplex(
                h_step[si].x + dh_step[si].x, h_step[si].y + dh_step[si].y);
          }
        }

        if (!block_qr_gpu(d_W, n, p_act, d_V + (size_t)(j + 1) * n * p_act, R_sub)) {
          breakdown_qr = true;
          ortho_s += now_sec() - to_h0;
          break;
        }
        for (int c = 0; c < p_act; ++c) {
          for (int r = 0; r < p_act; ++r) {
            H_blk[(size_t)(j * p_act + c) * ld_h + (k_prev + r)] = R_sub[(size_t)c * p_act + r];
          }
        }
        k_blk = j + 1;
        for (int idx = 0; idx < p_act; ++idx) iters[b_act_idx[idx]] += 1;

        bool ls_ok = solve_block_ls_host(k_blk, p_act, H_blk, ld_h, B0, Y_blk, est_norms);
        ortho_s += now_sec() - to_h0;
        (void)to0_host;
        if (!ls_ok) {
          breakdown_qr = true;
          break;
        }
        bool est_conv = true;
        for (int idx = 0; idx < p_act; ++idx) {
          if (est_norms[idx] > tol * std::max(bnorms[b_act_idx[idx]], 1.0e-280)) {
            est_conv = false;
            break;
          }
        }
        if (est_conv) break;
      }

      if (k_blk == 0 && breakdown_qr) {
        block_fallback = true;
        break;
      }

      if (k_blk > 0 && solve_block_ls_host(k_blk, p_act, H_blk, ld_h, B0, Y_blk, est_norms)) {
        int k_cols = k_blk * p_act;
        cudaMemcpyAsync(d_y_vec, Y_blk.data(), (size_t)k_cols * p_act * sizeof(cuDoubleComplex),
                        cudaMemcpyHostToDevice, g_stream);
        if (!blas_chk(cublasZgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, p_act, k_cols, &one64,
                                  (const cuDoubleComplex *)d_V, n, (const cuDoubleComplex *)d_y_vec, k_cols,
                                  &zero64, (cuDoubleComplex *)d_PACK, n), -170)) return;
        for (int idx = 0; idx < p_act; ++idx) {
          int ir = b_act_idx[idx];
          if (!blas_chk(cublasZaxpy(g_cublas, n, &one64,
                                    (const cuDoubleComplex *)(d_PACK + (size_t)idx * n), 1,
                                    (cuDoubleComplex *)(d_X + (size_t)ir * n), 1), -170)) return;
        }
      }

      cudaEventRecord(ev0, g_stream);
      rc = solver.apply_matvec_then_precond_f64(nrhs, d_X, d_AX, pm == PREC_MP32_REF, true, ev1);
      if (rc != 0) { free_ws(); *info_p = rc; return; }
      cudaEventRecord(ev2, g_stream);

      {
        size_t cnt = (size_t)n * nrhs;
        r_sub_ax_f64_kernel<<<(int)((cnt + 255) / 256), 256, 0, g_stream>>>(cnt, d_BPRE, d_AX, d_R);
      }
      vec_norm2_batch_f64_kernel<<<std::max(nrhs, 1), 256, 0, g_stream>>>(n, nrhs, d_R, d_wnorm_all);
      cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nrhs * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
      cudaStreamSynchronize(g_stream);
      accum_event(ev0, ev1, matvec_s);
      ++n_matvec;
      accum_event(ev1, ev2, precond_s);

      bool all_conv = true;
      for (int ir = 0; ir < nrhs; ++ir) {
        if (!active[ir]) continue;
        rnorms[ir] = g_pin_stage.norms[ir];
        if (!std::isfinite(rnorms[ir])) { free_ws(); *info_p = -191 - ir; return; }
        if (rnorms[ir] <= tol * std::max(bnorms[ir], 1.0e-280)) {
          active[ir] = 0;
        } else {
          all_conv = false;
        }
      }
      if (all_conv) break;
      if (breakdown_qr) {
        block_fallback = true;
        break;
      }
      for (int ir = 0; ir < nrhs; ++ir) {
        if (active[ir] && iters[ir] >= maxit) { free_ws(); *info_p = -201 - ir; return; }
      }
    }
  }

  // Independent GMRES loop (default FP32 inner Arnoldi + FP64 outer defect, or FP64 fallback)
  if (!use_block || block_fallback) {
    std::vector<cuDoubleComplex> H((mmax + 1) * mmax * nrhs), G((mmax + 1) * nrhs), SN(mmax * nrhs);
    std::vector<cuDoubleComplex> h_all_h((size_t)(mmax + 1) * nrhs), dh_all_h((size_t)(mmax + 1) * nrhs);
    std::vector<cuDoubleComplex> y_host(mmax + 1);
    std::vector<double> wnorm_all_h(nrhs, 0.0);

    while (any_active()) {
      std::fill(H.begin(), H.end(), zero64);
      std::fill(G.begin(), G.end(), zero64);
      std::fill(ksteps.begin(), ksteps.end(), 0);
      std::fill(inner.begin(), inner.end(), 0);

      vec_norm2_batch_f64_kernel<<<std::max(nrhs, 1), 256, 0, g_stream>>>(n, nrhs, d_R, d_wnorm_all);
      cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nrhs * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
      if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
        free_ws(); *info_p = -161; return;
      }

      for (int ir = 0; ir < nrhs; ++ir) {
        if (!active[ir]) continue;
        double beta = g_pin_stage.norms[ir];
        if (!std::isfinite(beta)) { free_ws(); *info_p = -161 - ir; return; }
        if (beta <= tol * std::max(bnorms[ir], 1.0e-280)) {
          active[ir] = 0;
        } else {
          beta_rhs[ir] = beta;
          int blk = 256, grid = (n + blk - 1) / blk;
          if (use_fp32_inner) {
            scale_copy_f64_to_f32_kernel<<<grid, blk, 0, g_stream>>>(
                n, d_R + (size_t)ir * n, d_V32 + (size_t)ir * v_rhs_stride, 1.0 / beta);
          } else {
            scale_copy_f64_kernel<<<grid, blk, 0, g_stream>>>(
                n, d_R + (size_t)ir * n, d_V + (size_t)ir * v_rhs_stride, 1.0 / beta);
          }
          G[ir * (mmax + 1) + 0] = make_cuDoubleComplex(beta, 0.0);
          inner[ir] = 1;
        }
      }
      if (!any_active()) break;

      for (int j = 0; j < mmax; ++j) {
        int nact = 0;
        for (int ir = 0; ir < nrhs; ++ir) {
          if (inner[ir] && iters[ir] < maxit) {
            aidx[nact] = ir;
            ++nact;
          }
        }
        if (nact == 0) break;

        if (use_fp32_inner) {
          if (nact <= 16) {
            ActiveIdx16 a16{};
            for (int idx = 0; idx < nact; ++idx) a16.idx[idx] = aidx[idx];
            dim3 pgrid((n + 255) / 256, nact);
            pack_active_v_f32_kernel<<<pgrid, 256, 0, g_stream>>>(n, nact, v_rhs_stride, j, a16, d_V32, d_PACK32);
          } else {
            for (int idx = 0; idx < nact; ++idx) {
              cudaMemcpyAsync(d_PACK32 + (size_t)idx * n,
                              d_V32 + (size_t)aidx[idx] * v_rhs_stride + (size_t)j * n,
                              (size_t)n * sizeof(float2), cudaMemcpyDeviceToDevice, g_stream);
            }
          }

          bool step_graphed = (use_graph == 1);
          if (step_graphed) {
            bool ug = true;
            cudaEventRecord(ev0, g_stream);
            rc = solver.apply_matvec_precond_graphed_f32(nact, d_PACK32, d_W32, ug);
            if (rc != 0) { free_ws(); *info_p = rc; return; }
            cudaEventRecord(ev1, g_stream);
            if (!ug) use_graph = 0;
          } else {
            cudaEventRecord(ev0, g_stream);
            rc = solver.apply_matvec_f32(nact, d_PACK32, d_W32, false);
            if (rc != 0) { free_ws(); *info_p = rc; return; }
            cudaEventRecord(ev1, g_stream);
            rc = solver.apply_precond_f32(nact, d_W32);
            if (rc != 0) { free_ws(); *info_p = rc; return; }
            cudaEventRecord(ev2, g_stream);
          }
          ++n_matvec;

          if (orth == ORTHO_REORTH_CLASSICAL) {
            int hlen = j + 1;
            if (nact == nrhs) {
              cublasCgemmStridedBatched(
                  g_cublas, CUBLAS_OP_C, CUBLAS_OP_N, hlen, 1, n, &one32,
                  (const cuComplex *)d_V32, n, (long long)v_rhs_stride,
                  (const cuComplex *)d_W32, n, (long long)n,
                  &zero32, (cuComplex *)d_h32_all, mmax + 1, (long long)(mmax + 1), nact);
              cublasCgemmStridedBatched(
                  g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, 1, hlen, &neg32,
                  (const cuComplex *)d_V32, n, (long long)v_rhs_stride,
                  (const cuComplex *)d_h32_all, mmax + 1, (long long)(mmax + 1),
                  &one32, (cuComplex *)d_W32, n, (long long)n, nact);
              cublasCgemmStridedBatched(
                  g_cublas, CUBLAS_OP_C, CUBLAS_OP_N, hlen, 1, n, &one32,
                  (const cuComplex *)d_V32, n, (long long)v_rhs_stride,
                  (const cuComplex *)d_W32, n, (long long)n,
                  &zero32, (cuComplex *)d_dh32_all, mmax + 1, (long long)(mmax + 1), nact);
              cublasCgemmStridedBatched(
                  g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, 1, hlen, &neg32,
                  (const cuComplex *)d_V32, n, (long long)v_rhs_stride,
                  (const cuComplex *)d_dh32_all, mmax + 1, (long long)(mmax + 1),
                  &one32, (cuComplex *)d_W32, n, (long long)n, nact);
            } else {
              for (int idx = 0; idx < nact; ++idx) {
                int ir = aidx[idx];
                g_pin_stage.ptrs[0 * nact + idx] = (void *)(d_V32 + (size_t)ir * v_rhs_stride);
                g_pin_stage.ptrs[1 * nact + idx] = (void *)(d_W32 + (size_t)idx * n);
                g_pin_stage.ptrs[2 * nact + idx] = (void *)(d_h32_all + (size_t)idx * (mmax + 1));
                g_pin_stage.ptrs[3 * nact + idx] = (void *)(d_dh32_all + (size_t)idx * (mmax + 1));
              }
              cudaMemcpyAsync(d_bptrs, g_pin_stage.ptrs, (size_t)4 * nact * sizeof(void *), cudaMemcpyHostToDevice, g_stream);
              const cuComplex * const *vp = (const cuComplex * const *)(d_bptrs + 0 * nact);
              cuComplex * const *wp = (cuComplex * const *)(d_bptrs + 1 * nact);
              cuComplex * const *hp = (cuComplex * const *)(d_bptrs + 2 * nact);
              cuComplex * const *dhp = (cuComplex * const *)(d_bptrs + 3 * nact);
              cublasCgemmBatched(g_cublas, CUBLAS_OP_C, CUBLAS_OP_N, hlen, 1, n, &one32, vp, n, (const cuComplex * const *)wp, n, &zero32, hp, mmax + 1, nact);
              cublasCgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, 1, hlen, &neg32, vp, n, (const cuComplex * const *)hp, mmax + 1, &one32, wp, n, nact);
              cublasCgemmBatched(g_cublas, CUBLAS_OP_C, CUBLAS_OP_N, hlen, 1, n, &one32, vp, n, (const cuComplex * const *)wp, n, &zero32, dhp, mmax + 1, nact);
              cublasCgemmBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, 1, hlen, &neg32, vp, n, (const cuComplex * const *)dhp, mmax + 1, &one32, wp, n, nact);
            }
            int hcnt = nact * (mmax + 1);
            add_vec_f32_kernel<<<(hcnt + 255) / 256, 256, 0, g_stream>>>(hcnt, d_dh32_all, d_h32_all);
            vec_norm2_batch_f32_kernel<<<nact, 256, 0, g_stream>>>(n, nact, d_W32, d_wnorm_all);
            cudaEventRecord(ev3, g_stream);
            cudaMemcpyAsync(g_pin_stage.h32, d_h32_all, (size_t)hcnt * sizeof(float2), cudaMemcpyDeviceToHost, g_stream);
            cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nact * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
            cudaStreamSynchronize(g_stream);
            accum_event(ev0, ev1, matvec_s);
            if (!step_graphed) accum_event(ev1, ev2, precond_s);
            accum_event(step_graphed ? ev1 : ev2, ev3, ortho_s);
            for (int idx = 0; idx < nact; ++idx) {
              int ir = aidx[idx];
              cuDoubleComplex *H_ir = H.data() + (size_t)ir * (mmax + 1) * mmax;
              for (int i = 0; i <= j; ++i) {
                float2 hv = g_pin_stage.h32[(size_t)idx * (mmax + 1) + i];
                H_ir[j * (mmax + 1) + i] = make_cuDoubleComplex((double)hv.x, (double)hv.y);
              }
              wnorm_all_h[idx] = g_pin_stage.norms[idx];
            }
          } else {
            for (int idx = 0; idx < nact; ++idx) {
              int ir = aidx[idx];
              cuComplex *V_ir = (cuComplex *)(d_V32 + (size_t)ir * v_rhs_stride);
              cuComplex *W_idx = (cuComplex *)(d_W32 + (size_t)idx * n);
              cuDoubleComplex *H_ir = H.data() + (size_t)ir * (mmax + 1) * mmax;
              for (int i = 0; i <= j; ++i) {
                cuComplex hij;
                cublasCdotc(g_cublas, n, V_ir + (size_t)i * n, 1, W_idx, 1, &hij);
                cuComplex neg_hij = make_cuComplex(-hij.x, -hij.y);
                cublasCaxpy(g_cublas, n, &neg_hij, V_ir + (size_t)i * n, 1, W_idx, 1);
                H_ir[j * (mmax + 1) + i] = make_cuDoubleComplex((double)hij.x, (double)hij.y);
              }
            }
            vec_norm2_batch_f32_kernel<<<nact, 256, 0, g_stream>>>(n, nact, d_W32, d_wnorm_all);
            cudaEventRecord(ev3, g_stream);
            cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nact * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
            cudaStreamSynchronize(g_stream);
            accum_event(ev0, ev1, matvec_s);
            if (!step_graphed) accum_event(ev1, ev2, precond_s);
            accum_event(step_graphed ? ev1 : ev2, ev3, ortho_s);
            for (int idx = 0; idx < nact; ++idx) wnorm_all_h[idx] = g_pin_stage.norms[idx];
          }
        } else {
          for (int idx = 0; idx < nact; ++idx) {
            cudaMemcpyAsync(d_PACK + (size_t)idx * n,
                            d_V + (size_t)aidx[idx] * v_rhs_stride + (size_t)j * n,
                            (size_t)n * sizeof(double2), cudaMemcpyDeviceToDevice, g_stream);
          }

          bool step_graphed = (use_graph == 1);
          if (step_graphed) {
            cudaEventRecord(ev0, g_stream);
            rc = solver.apply_matvec_precond_graphed(nact, d_PACK, d_W, true);
            if (rc != 0) { free_ws(); *info_p = rc; return; }
            cudaEventRecord(ev1, g_stream);
          } else {
            cudaEventRecord(ev0, g_stream);
            rc = solver.apply_matvec_then_precond_f64(nact, d_PACK, d_W, false, false, ev1);
            if (rc != 0) { free_ws(); *info_p = rc; return; }
            cudaEventRecord(ev2, g_stream);
          }
          ++n_matvec;

          if (orth == ORTHO_REORTH_CLASSICAL) {
            int hlen = j + 1;
            for (int idx = 0; idx < nact; ++idx) {
              int ir = aidx[idx];
              cuDoubleComplex *V_ir = (cuDoubleComplex *)(d_V + (size_t)ir * v_rhs_stride);
              cuDoubleComplex *W_idx = (cuDoubleComplex *)(d_W + (size_t)idx * n);
              cuDoubleComplex *dh1 = (cuDoubleComplex *)(d_h_all + (size_t)idx * (mmax + 1));
              cuDoubleComplex *dh2 = (cuDoubleComplex *)(d_dh_all + (size_t)idx * (mmax + 1));
              cublasZgemv(g_cublas, CUBLAS_OP_C, n, hlen, &one64, V_ir, n, W_idx, 1, &zero64, dh1, 1);
              cublasZgemv(g_cublas, CUBLAS_OP_N, n, hlen, &neg64, V_ir, n, dh1, 1, &one64, W_idx, 1);
              cublasZgemv(g_cublas, CUBLAS_OP_C, n, hlen, &one64, V_ir, n, W_idx, 1, &zero64, dh2, 1);
              cublasZgemv(g_cublas, CUBLAS_OP_N, n, hlen, &neg64, V_ir, n, dh2, 1, &one64, W_idx, 1);
            }
            vec_norm2_batch_f64_kernel<<<nact, 256, 0, g_stream>>>(n, nact, d_W, d_wnorm_all);
            cudaEventRecord(ev3, g_stream);
            cudaMemcpyAsync(h_all_h.data(), d_h_all, (size_t)nact * (mmax + 1) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, g_stream);
            cudaMemcpyAsync(dh_all_h.data(), d_dh_all, (size_t)nact * (mmax + 1) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost, g_stream);
            cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nact * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
            cudaStreamSynchronize(g_stream);
            accum_event(ev0, ev1, matvec_s);
            if (!step_graphed) accum_event(ev1, ev2, precond_s);
            accum_event(step_graphed ? ev1 : ev2, ev3, ortho_s);
            for (int idx = 0; idx < nact; ++idx) {
              int ir = aidx[idx];
              cuDoubleComplex *H_ir = H.data() + (size_t)ir * (mmax + 1) * mmax;
              for (int i = 0; i <= j; ++i) {
                size_t hi = (size_t)idx * (mmax + 1) + i;
                H_ir[j * (mmax + 1) + i] = make_cuDoubleComplex(h_all_h[hi].x + dh_all_h[hi].x,
                                                                h_all_h[hi].y + dh_all_h[hi].y);
              }
              wnorm_all_h[idx] = g_pin_stage.norms[idx];
            }
          } else {
            for (int idx = 0; idx < nact; ++idx) {
              int ir = aidx[idx];
              cuDoubleComplex *V_ir = (cuDoubleComplex *)(d_V + (size_t)ir * v_rhs_stride);
              cuDoubleComplex *W_idx = (cuDoubleComplex *)(d_W + (size_t)idx * n);
              cuDoubleComplex *H_ir = H.data() + (size_t)ir * (mmax + 1) * mmax;
              for (int i = 0; i <= j; ++i) {
                cuDoubleComplex hij;
                cublasZdotc(g_cublas, n, V_ir + (size_t)i * n, 1, W_idx, 1, &hij);
                cuDoubleComplex neg_hij = make_cuDoubleComplex(-hij.x, -hij.y);
                cublasZaxpy(g_cublas, n, &neg_hij, V_ir + (size_t)i * n, 1, W_idx, 1);
                H_ir[j * (mmax + 1) + i] = hij;
              }
            }
            vec_norm2_batch_f64_kernel<<<nact, 256, 0, g_stream>>>(n, nact, d_W, d_wnorm_all);
            cudaEventRecord(ev3, g_stream);
            cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nact * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
            cudaStreamSynchronize(g_stream);
            accum_event(ev0, ev1, matvec_s);
            if (!step_graphed) accum_event(ev1, ev2, precond_s);
            accum_event(step_graphed ? ev1 : ev2, ev3, ortho_s);
            for (int idx = 0; idx < nact; ++idx) wnorm_all_h[idx] = g_pin_stage.norms[idx];
          }
        }

        double to_host0 = now_sec();
        for (int idx = 0; idx < nact; ++idx) {
          int ir = aidx[idx];
          cuDoubleComplex *H_ir = H.data() + (size_t)ir * (mmax + 1) * mmax;
          double wnorm = wnorm_all_h[idx];
          if (!std::isfinite(wnorm)) { free_ws(); *info_p = -171 - ir; return; }
          H_ir[j * (mmax + 1) + (j + 1)] = make_cuDoubleComplex(wnorm, 0.0);

          for (int i = 0; i < j; ++i) {
            cuDoubleComplex hi = H_ir[j * (mmax + 1) + i];
            cuDoubleComplex hip1 = H_ir[j * (mmax + 1) + i + 1];
            double c_i = cr[ir * mmax + i];
            cuDoubleComplex s_i = SN[ir * mmax + i];
            cuDoubleComplex s_conj = make_cuDoubleComplex(s_i.x, -s_i.y);
            cuDoubleComplex ha = make_cuDoubleComplex(c_i * hi.x + s_i.x * hip1.x - s_i.y * hip1.y,
                                                      c_i * hi.y + s_i.x * hip1.y + s_i.y * hip1.x);
            cuDoubleComplex hb = make_cuDoubleComplex(-s_conj.x * hi.x + s_conj.y * hi.y + c_i * hip1.x,
                                                      -s_conj.x * hi.y - s_conj.y * hi.x + c_i * hip1.y);
            H_ir[j * (mmax + 1) + i] = ha;
            H_ir[j * (mmax + 1) + i + 1] = hb;
          }
          cuDoubleComplex ha = H_ir[j * (mmax + 1) + j];
          cuDoubleComplex hb = H_ir[j * (mmax + 1) + j + 1];
          double aha = hypot(ha.x, ha.y), ahb = hypot(hb.x, hb.y);
          double rad = hypot(aha, ahb);
          cuDoubleComplex top;
          if (aha == 0.0) {
            cr[ir * mmax + j] = 0.0;
            SN[ir * mmax + j] = make_cuDoubleComplex(1.0, 0.0);
            top = hb;
          } else {
            cr[ir * mmax + j] = aha / rad;
            cuDoubleComplex phase = make_cuDoubleComplex(ha.x / aha, ha.y / aha);
            cuDoubleComplex hb_conj = make_cuDoubleComplex(hb.x, -hb.y);
            cuDoubleComplex phb = cmul_h64(phase, hb_conj);
            SN[ir * mmax + j] = make_cuDoubleComplex(phb.x / rad, phb.y / rad);
            top = make_cuDoubleComplex(phase.x * rad, phase.y * rad);
          }
          H_ir[j * (mmax + 1) + j] = top;
          H_ir[j * (mmax + 1) + j + 1] = zero64;

          double cj = cr[ir * mmax + j];
          cuDoubleComplex sj = SN[ir * mmax + j];
          cuDoubleComplex sj_conj = make_cuDoubleComplex(sj.x, -sj.y);
          cuDoubleComplex gj = G[ir * (mmax + 1) + j];
          cuDoubleComplex gjp1 = G[ir * (mmax + 1) + j + 1];
          G[ir * (mmax + 1) + j] = make_cuDoubleComplex(cj * gj.x + sj.x * gjp1.x - sj.y * gjp1.y,
                                                        cj * gj.y + sj.x * gjp1.y + sj.y * gjp1.x);
          G[ir * (mmax + 1) + j + 1] = make_cuDoubleComplex(-sj_conj.x * gj.x + sj_conj.y * gj.y + cj * gjp1.x,
                                                            -sj_conj.x * gj.y - sj_conj.y * gj.x + cj * gjp1.y);

          ksteps[ir] = j + 1;
          iters[ir] += 1;
          double est = hypot(G[ir * (mmax + 1) + j + 1].x, G[ir * (mmax + 1) + j + 1].y);
          if (est <= tol * std::max(bnorms[ir], 1.0e-280)) {
            inner[ir] = 0;
          } else if (wnorm > 1.0e-14) {
            int blk = 256, grid = (n + blk - 1) / blk;
            if (use_fp32_inner) {
              scale_copy_f32_kernel<<<grid, blk, 0, g_stream>>>(
                  n, d_W32 + (size_t)idx * n,
                  d_V32 + (size_t)ir * v_rhs_stride + (size_t)(j + 1) * n, (float)(1.0 / wnorm));
            } else {
              scale_copy_f64_kernel<<<grid, blk, 0, g_stream>>>(
                  n, d_W + (size_t)idx * n,
                  d_V + (size_t)ir * v_rhs_stride + (size_t)(j + 1) * n, 1.0 / wnorm);
            }
          } else {
            inner[ir] = 0;
            broke[ir] = 1;
          }
        }
        ortho_s += now_sec() - to_host0;
      }

      std::vector<cuDoubleComplex> y_all_h;
      if (!use_fp32_inner) y_all_h.assign((size_t)(mmax + 1) * nrhs, zero64);
      bool any_ksteps = false;
      for (int ir = 0; ir < nrhs; ++ir) {
        int ks = ksteps[ir];
        if (ks <= 0) continue;
        any_ksteps = true;
        const cuDoubleComplex *H_ir = H.data() + (size_t)ir * (mmax + 1) * mmax;
        for (int i = ks - 1; i >= 0; --i) {
          cuDoubleComplex ha = G[ir * (mmax + 1) + i];
          for (int l = i + 1; l < ks; ++l) {
            cuDoubleComplex hil = H_ir[l * (mmax + 1) + i];
            cuDoubleComplex yl = y_host[l];
            ha.x -= hil.x * yl.x - hil.y * yl.y;
            ha.y -= hil.x * yl.y + hil.y * yl.x;
          }
          cuDoubleComplex hii = H_ir[i * (mmax + 1) + i];
          double denom = hii.x * hii.x + hii.y * hii.y;
          if (denom == 0.0) { free_ws(); *info_p = -181 - ir; return; }
          y_host[i] = make_cuDoubleComplex((ha.x * hii.x + ha.y * hii.y) / denom,
                                           (ha.y * hii.x - ha.x * hii.y) / denom);
        }
        if (use_fp32_inner) {
          double br = beta_rhs[ir];
          double inv_br = (br > 0.0) ? (1.0 / br) : 1.0;
          float2 *y32_dst = g_pin_stage.y32 + (size_t)ir * (mmax + 1);
          for (int i = 0; i < ks; ++i) {
            y32_dst[i] = make_float2((float)(y_host[i].x * inv_br), (float)(y_host[i].y * inv_br));
          }
        } else {
          cuDoubleComplex *y64_dst = y_all_h.data() + (size_t)ir * (mmax + 1);
          for (int i = 0; i < ks; ++i) y64_dst[i] = y_host[i];
        }
      }
      if (any_ksteps) {
        if (use_fp32_inner) {
          cudaMemcpyAsync(d_y32_vec, g_pin_stage.y32, (size_t)nrhs * (mmax + 1) * sizeof(float2), cudaMemcpyHostToDevice, g_stream);
          for (int ir = 0; ir < nrhs; ++ir) {
            int ks = ksteps[ir];
            if (ks <= 0) continue;
            float2 *pack_ir = d_PACK32 + (size_t)ir * n;
            const float2 *y32_ir = d_y32_vec + (size_t)ir * (mmax + 1);
            cublasCgemv(g_cublas, CUBLAS_OP_N, n, ks, &one32,
                        (const cuComplex *)(d_V32 + (size_t)ir * v_rhs_stride), n,
                        (const cuComplex *)y32_ir, 1, &zero32, (cuComplex *)pack_ir, 1);
            int blk = 256, grid = (n + blk - 1) / blk;
            axpy_scaled_f32_to_f64_kernel<<<grid, blk, 0, g_stream>>>(n, pack_ir, d_X + (size_t)ir * n, beta_rhs[ir]);
          }
        } else {
          cudaMemcpyAsync(d_y_vec, y_all_h.data(), (size_t)nrhs * (mmax + 1) * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice, g_stream);
          for (int ir = 0; ir < nrhs; ++ir) {
            int ks = ksteps[ir];
            if (ks <= 0) continue;
            const cuDoubleComplex *y64_ir = (const cuDoubleComplex *)(d_y_vec + (size_t)ir * (mmax + 1));
            cublasZgemv(g_cublas, CUBLAS_OP_N, n, ks, &one64,
                        (const cuDoubleComplex *)(d_V + (size_t)ir * v_rhs_stride), n,
                        y64_ir, 1, &one64, (cuDoubleComplex *)(d_X + (size_t)ir * n), 1);
          }
        }
      }

      cudaEventRecord(ev0, g_stream);
      rc = solver.apply_matvec_then_precond_f64(nrhs, d_X, d_AX, pm == PREC_MP32_REF, true, ev1);
      if (rc != 0) { free_ws(); *info_p = rc; return; }
      cudaEventRecord(ev2, g_stream);

      {
        size_t cnt = (size_t)n * nrhs;
        int blk = 256, grid = (int)((cnt + blk - 1) / blk);
        r_sub_ax_f64_kernel<<<grid, blk, 0, g_stream>>>(cnt, d_BPRE, d_AX, d_R);
      }
      vec_norm2_batch_f64_kernel<<<std::max(nrhs, 1), 256, 0, g_stream>>>(n, nrhs, d_R, d_wnorm_all);
      cudaMemcpyAsync(g_pin_stage.norms, d_wnorm_all, (size_t)nrhs * sizeof(double), cudaMemcpyDeviceToHost, g_stream);
      cudaStreamSynchronize(g_stream);
      accum_event(ev0, ev1, matvec_s);
      ++n_matvec;
      accum_event(ev1, ev2, precond_s);

      for (int ir = 0; ir < nrhs; ++ir) {
        if (active[ir] || broke[ir]) {
          rnorms[ir] = g_pin_stage.norms[ir];
          if (!std::isfinite(rnorms[ir])) { free_ws(); *info_p = -191 - ir; return; }
          if (rnorms[ir] <= tol * std::max(bnorms[ir], 1.0e-280)) {
            active[ir] = 0;
            broke[ir] = 0;
          } else if (broke[ir] || iters[ir] >= maxit) {
            free_ws(); *info_p = -201 - ir; return;
          }
        }
      }
    }
  }

  cudaMemcpy(x_out, d_X, vec_bytes, cudaMemcpyDeviceToHost);
  if (use_warmstart == 1 && !(*check_mv_p == 1) && !(*check_tree_p == 1)) {
    pthread_mutex_lock(&g_init_mutex);
    g_ws_na = na;
    g_ws_nrhs = nrhs;
    g_ws_atom_q.assign(atom_q, atom_q + na);
    g_ws_atom_base.assign(atom_base, atom_base + na);
    g_ws_x.assign((const double2 *)x_out, (const double2 *)x_out + (size_t)n * nrhs);
    pthread_mutex_unlock(&g_init_mutex);
  }
  double solve_s = now_sec() - t_solve0;

  size_t mem_free = 0, mem_total = 0;
  cudaMemGetInfo(&mem_free, &mem_total);
  double vram_used_mb = (double)(mem_total - mem_free) / (1024.0 * 1024.0);

  int iters_max = 0;
  for (int ir = 0; ir < nrhs; ++ir) {
    if (iters[ir] > iters_max) iters_max = iters[ir];
    printf(" TREE_GMRES iterations,rhs=%12d%12d\n", iters[ir], ir + 1);
  }
  double k4_cov = (solver.k4_pairs_total > 0)
      ? (double)solver.k4_pairs_grouped / (double)solver.k4_pairs_total : 0.0;
  int block_used = (use_block == 1 && !block_fallback) ? 1 : 0;
  printf("GPU_GMRES kernel=%s prec=%s ortho=%s precond=%s split_j=%d rhs_tile=%d n=%d na=%d nrhs=%d "
         "n_r=%d n_th=%d init_wait_s=%.4f setup_s=%.4f solve_s=%.4f matvec_s=%.4f precond_s=%.4f "
         "ortho_s=%.4f n_matvec=%d iters_max=%d vram_mb=%.1f "
         "pairs_kept=%lld pairs_tot=%lld mean_leff=%.2f k4_grps=%d k4_cov=%.3f "
         "block=%d graph=%d ws_used=%d\n",
         kern_name, prec_name, or_name, pc_name, solver.split_j, solver.rhs_tile, n, na, nrhs,
         solver.n_r, solver.n_th, init_wait_s, setup_s, solve_s, matvec_s, precond_s, ortho_s,
         n_matvec, iters_max, vram_used_mb,
         solver.pairs_kept, solver.pairs_tot, solver.mean_leff, solver.n_k4_grps, k4_cov,
         block_used, use_graph, ws_used);
  fflush(stdout);

  free_ws();
}

extern "C" void ms_gpu_post_project_(
    const int *npts_p,
    const int *na_p,
    const int *ncols_act_p,
    const int *linmax_p,
    const int *lmax_all_p,
    const int *lme_p,
    const int *iatts_p,
    const int *idwsph_p,
    const int *ispeed_p,
    const double *zsurfe_p,
    const double *gamma_p,
    const double *vk_re_p,
    const double *vk_im_p,
    const double *vk2_p,
    const double *rsj_p,
    const float *thetar_h,
    const float *phir_h,
    const float *dirana_h,
    const float *atom_xyz_h,
    const float *atom_zsurf_h,
    const float *atom_uj2_h,
    const int *atom_lmax_h,
    const int *atom_is_em_h,
    const float2 *tau_act_h,
    float2 *amp_out_h,
    int *info_p) {
  using namespace gmres_gpu;
  *info_p = 0;
  double init_wait_s = 0.0;
  if (ensure_cuda_ready(&init_wait_s) != 0) {
    fprintf(stderr, "GPU_POST init failed: %s\n", g_init_msg);
    *info_p = -700;
    return;
  }
  *info_p = run_ms_gpu_post_project(
      *npts_p, *na_p, *ncols_act_p, *linmax_p, *lmax_all_p, *lme_p,
      *iatts_p, *idwsph_p, *ispeed_p,
      *zsurfe_p, *gamma_p, *vk_re_p, *vk_im_p, *vk2_p, *rsj_p,
      thetar_h, phir_h, dirana_h,
      atom_xyz_h, atom_zsurf_h, atom_uj2_h, atom_lmax_h, atom_is_em_h,
      tau_act_h, amp_out_h);
}
