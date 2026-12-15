// Training kernels for catanrl's graph network (models/graph_sparse.py, message_passing: kernel):
// the gathers over the neighbour tables, forward and backward. A table is idx [D, K] (int64 flat
// rows of the source) with weights w [D, K] (0: no neighbour); out[d] = sum_k w[d, k] * src[idx[d, k]].
// The gradient of a gather is the same gather of the gradient over the transposed table, so no
// kernel here scatters: every output row is written by one warp, without atomics, and the
// results are the same bits on every run. Matrix products stay in cuBLAS (F.linear).
// As in graph_kernels.cu the trunk's width is a constant of the build (a warp works on one row,
// each lane holds hidden / 32 of its units in registers): -DCATANRL_HPL, one extension per width
// (graph_kernels.py train_kernels_for). Structs are passed and selected by value.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace {

#ifndef CATANRL_HPL
#define CATANRL_HPL 3     // hidden 96
#endif
constexpr int HPL = CATANRL_HPL;  // hidden / 32
constexpr int H = 32 * HPL;

// acc += sum_k w[d, k] * src[idx[d, k]] (the row's columns off .. off + H of a row `stride` wide).
template <int K>
__device__ __forceinline__ void gather_row(float acc[HPL], const float* __restrict__ src, int stride, int off,
                                           const long* __restrict__ idx, const float* __restrict__ w, long d,
                                           int lane) {
  for (int k = 0; k < K; ++k) {
    const float ww = w[d * K + k];
    const float* s = src + idx[d * K + k] * (long)stride + off + lane;
    for (int j = 0; j < HPL; ++j) acc[j] += ww * s[32 * j];
  }
}

__device__ __forceinline__ void store(float* dst, const float acc[HPL], int lane) {
  for (int j = 0; j < HPL; ++j) dst[lane + 32 * j] = acc[j];
}

__device__ __forceinline__ void load(float acc[HPL], const float* src, int lane) {
  for (int j = 0; j < HPL; ++j) acc[j] = src[lane + 32 * j];
}

// One warp per destination row.
template <int K>
__global__ void gather_sum_kernel(const float* __restrict__ src, const long* __restrict__ idx,
                                  const float* __restrict__ w, float* __restrict__ out, long count) {
  const long d = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (d >= count) return;
  float acc[HPL] = {};
  gather_row<K>(acc, src, H, 0, idx, w, d, lane);
  store(out + d * H, acc, lane);
}

struct Tables {
  const long *nn, *nt, *ne, *tn, *en;        // idx: [BN, 3] x 3, [BT, 6], [BE, 2]
  const float *wnn, *wnt, *wne, *wtn, *wen;  // the weights on those entries
  long BN, BT, BE;
};

// A layer's GEMM inputs. blockIdx.y picks the entity type; one warp per row:
//   XN[d] = [n[d] | sum nn | sum nt (of t) | sum ne (of e)], XT[d] = [t[d] | sum tn (of n)],
//   XE[d] = [e[d] | sum en (of n)].
__global__ void assemble_kernel(const float* __restrict__ n, const float* __restrict__ t, const float* __restrict__ e,
                                Tables a, float* __restrict__ XN, float* __restrict__ XT, float* __restrict__ XE) {
  const long d = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (blockIdx.y == 0) {
    if (d >= a.BN) return;
    float* out = XN + d * 4 * H;
    float v[HPL];
    load(v, n + d * H, lane);
    store(out, v, lane);
    float a1[HPL] = {}, a2[HPL] = {}, a3[HPL] = {};
    gather_row<3>(a1, n, H, 0, a.nn, a.wnn, d, lane);
    gather_row<3>(a2, t, H, 0, a.nt, a.wnt, d, lane);
    gather_row<3>(a3, e, H, 0, a.ne, a.wne, d, lane);
    store(out + H, a1, lane);
    store(out + 2 * H, a2, lane);
    store(out + 3 * H, a3, lane);
  } else if (blockIdx.y == 1) {
    if (d >= a.BT) return;
    float* out = XT + d * 2 * H;
    float v[HPL];
    load(v, t + d * H, lane);
    store(out, v, lane);
    float a1[HPL] = {};
    gather_row<6>(a1, n, H, 0, a.tn, a.wtn, d, lane);
    store(out + H, a1, lane);
  } else {
    if (d >= a.BE) return;
    float* out = XE + d * 2 * H;
    float v[HPL];
    load(v, e + d * H, lane);
    store(out, v, lane);
    float a1[HPL] = {};
    gather_row<2>(a1, n, H, 0, a.en, a.wen, d, lane);
    store(out + H, a1, lane);
  }
}

// assemble's gradient; the weights are the transposed ones (wnn on nn's entries, wnt on nt's: the
// transpose of tile <- node, wne on ne's: of edge <- node, wtn on tn's: of node <- tile, wen on
// en's: of node <- edge):
//   gn[s] = GN[s, 0:H] + sum nn GN[., H:2H] + sum nt GT[., H:2H] + sum ne GE[., H:2H]
//   gt[s] = GT[s, 0:H] + sum tn GN[., 2H:3H],   ge[s] = GE[s, 0:H] + sum en GN[., 3H:4H].
__global__ void assemble_backward_kernel(const float* __restrict__ GN, const float* __restrict__ GT,
                                         const float* __restrict__ GE, Tables a, float* __restrict__ gn,
                                         float* __restrict__ gt, float* __restrict__ ge) {
  const long d = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  float acc[HPL];
  if (blockIdx.y == 0) {
    if (d >= a.BN) return;
    load(acc, GN + d * 4 * H, lane);
    gather_row<3>(acc, GN, 4 * H, H, a.nn, a.wnn, d, lane);
    gather_row<3>(acc, GT, 2 * H, H, a.nt, a.wnt, d, lane);
    gather_row<3>(acc, GE, 2 * H, H, a.ne, a.wne, d, lane);
    store(gn + d * H, acc, lane);
  } else if (blockIdx.y == 1) {
    if (d >= a.BT) return;
    load(acc, GT + d * 2 * H, lane);
    gather_row<6>(acc, GN, 4 * H, 2 * H, a.tn, a.wtn, d, lane);
    store(gt + d * H, acc, lane);
  } else {
    if (d >= a.BE) return;
    load(acc, GE + d * 2 * H, lane);
    gather_row<2>(acc, GN, 4 * H, 3 * H, a.en, a.wen, d, lane);
    store(ge + d * H, acc, lane);
  }
}

void check(const torch::Tensor& x, int64_t width, const char* what) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat && x.is_contiguous() && x.dim() == 2 &&
              x.size(1) == width, what, ": expected a contiguous CUDA float32 tensor ", width, " wide");
}

void check_table(const torch::Tensor& idx, const torch::Tensor& w, int64_t rows, int64_t most, const char* what) {
  TORCH_CHECK(idx.is_cuda() && idx.scalar_type() == torch::kLong && idx.is_contiguous() && idx.dim() == 2 &&
              idx.size(0) == rows && idx.size(1) == most, what, ": expected a contiguous CUDA int64 table [", rows,
              ", ", most, "]");
  TORCH_CHECK(w.is_cuda() && w.scalar_type() == torch::kFloat && w.is_contiguous() && w.sizes() == idx.sizes(),
              what, ": the weights are float32 of the table's shape");
}

Tables tables(const torch::Tensor& nn, const torch::Tensor& nt, const torch::Tensor& ne, const torch::Tensor& tn,
              const torch::Tensor& en, const torch::Tensor& wnn, const torch::Tensor& wnt, const torch::Tensor& wne,
              const torch::Tensor& wtn, const torch::Tensor& wen, int64_t BN, int64_t BT, int64_t BE) {
  check_table(nn, wnn, BN, 3, "node <- node");
  check_table(nt, wnt, BN, 3, "node <- tile");
  check_table(ne, wne, BN, 3, "node <- edge");
  check_table(tn, wtn, BT, 6, "tile <- node");
  check_table(en, wen, BE, 2, "edge <- node");
  return Tables{nn.data_ptr<long>(), nt.data_ptr<long>(), ne.data_ptr<long>(), tn.data_ptr<long>(),
                en.data_ptr<long>(), wnn.data_ptr<float>(), wnt.data_ptr<float>(), wne.data_ptr<float>(),
                wtn.data_ptr<float>(), wen.data_ptr<float>(), BN, BT, BE};
}

dim3 grid(int64_t most, int types, int threads) {
  return dim3((unsigned)((most * 32 + threads - 1) / threads), types);
}

}  // namespace

// out [D, H] = sum_k w[d, k] * x[idx[d, k]]; x [S, H], idx / w [D, K], K in 2, 3, 6.
torch::Tensor gather_sum(torch::Tensor x, torch::Tensor idx, torch::Tensor w) {
  check(x, H, "gather_sum");
  check_table(idx, w, idx.size(0), idx.size(1), "gather_sum");
  const long D = idx.size(0);
  auto out = torch::empty({D, H}, x.options());
  if (D == 0) return out;
  const int threads = 256;
  const dim3 blocks = grid(D, 1, threads);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float* xs = x.data_ptr<float>();
  const long* is = idx.data_ptr<long>();
  const float* ws = w.data_ptr<float>();
  float* os = out.data_ptr<float>();
  switch (idx.size(1)) {
    case 2: gather_sum_kernel<2><<<blocks, threads, 0, stream>>>(xs, is, ws, os, D); break;
    case 3: gather_sum_kernel<3><<<blocks, threads, 0, stream>>>(xs, is, ws, os, D); break;
    case 6: gather_sum_kernel<6><<<blocks, threads, 0, stream>>>(xs, is, ws, os, D); break;
    default: TORCH_CHECK(false, "gather_sum: tables of 2, 3 or 6 neighbours, not ", idx.size(1));
  }
  return out;
}

std::vector<torch::Tensor> assemble(torch::Tensor n, torch::Tensor t, torch::Tensor e, torch::Tensor nn,
                                    torch::Tensor nt, torch::Tensor ne, torch::Tensor tn, torch::Tensor en,
                                    torch::Tensor wnn, torch::Tensor wnt, torch::Tensor wne, torch::Tensor wtn,
                                    torch::Tensor wen) {
  check(n, H, "assemble (nodes)");
  check(t, H, "assemble (tiles)");
  check(e, H, "assemble (edges)");
  const long BN = n.size(0), BT = t.size(0), BE = e.size(0);
  Tables a = tables(nn, nt, ne, tn, en, wnn, wnt, wne, wtn, wen, BN, BT, BE);
  auto XN = torch::empty({BN, 4 * H}, n.options()), XT = torch::empty({BT, 2 * H}, n.options()),
       XE = torch::empty({BE, 2 * H}, n.options());
  const long most = std::max(BN, std::max(BT, BE));
  if (most > 0) {
    const int threads = 256;
    assemble_kernel<<<grid(most, 3, threads), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        n.data_ptr<float>(), t.data_ptr<float>(), e.data_ptr<float>(), a, XN.data_ptr<float>(),
        XT.data_ptr<float>(), XE.data_ptr<float>());
  }
  return {XN, XT, XE};
}

std::vector<torch::Tensor> assemble_backward(torch::Tensor GN, torch::Tensor GT, torch::Tensor GE, torch::Tensor nn,
                                             torch::Tensor nt, torch::Tensor ne, torch::Tensor tn, torch::Tensor en,
                                             torch::Tensor wnn, torch::Tensor wnt, torch::Tensor wne,
                                             torch::Tensor wtn, torch::Tensor wen) {
  check(GN, 4 * H, "assemble_backward (nodes)");
  check(GT, 2 * H, "assemble_backward (tiles)");
  check(GE, 2 * H, "assemble_backward (edges)");
  const long BN = GN.size(0), BT = GT.size(0), BE = GE.size(0);
  Tables a = tables(nn, nt, ne, tn, en, wnn, wnt, wne, wtn, wen, BN, BT, BE);
  auto gn = torch::empty({BN, H}, GN.options()), gt = torch::empty({BT, H}, GN.options()),
       ge = torch::empty({BE, H}, GN.options());
  const long most = std::max(BN, std::max(BT, BE));
  if (most > 0) {
    const int threads = 256;
    assemble_backward_kernel<<<grid(most, 3, threads), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        GN.data_ptr<float>(), GT.data_ptr<float>(), GE.data_ptr<float>(), a, gn.data_ptr<float>(),
        gt.data_ptr<float>(), ge.data_ptr<float>());
  }
  return {gn, gt, ge};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather_sum", &gather_sum);
  m.def("assemble", &assemble);
  m.def("assemble_backward", &assemble_backward);
  m.attr("hidden") = H;
}
