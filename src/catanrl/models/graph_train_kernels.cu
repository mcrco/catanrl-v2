// Training kernels for catanrl's graph network (models/graph_sparse.py, message_passing: kernel):
// the gathers over the neighbour tables, forward and backward. A table is idx [D, K] (int64 flat
// rows of the source) with weights w [D, K] (0: no neighbour); out[d] = sum_k w[d, k] * src[idx[d, k]].
// The gradient of a gather is the same gather of the gradient over the transposed table, so no
// kernel here scatters: every output row is written by one warp, without atomics, and the
// results are the same bits on every run. Matrix products stay in cuBLAS (F.linear).
// The fused layer (norm_assemble, residual and their gradients) also takes LayerNorm, the
// residual step, the relu and the padding mask off PyTorch: one pass over the embeddings each.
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

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// A row's LayerNorm statistics: v becomes (v - mean) * rstd, and rstd is returned.
__device__ __forceinline__ float normalize(float v[HPL], float eps) {
  float s = 0.f;
  for (int k = 0; k < HPL; ++k) s += v[k];
  const float mean = warp_sum(s) / H;
  float q = 0.f;
  for (int k = 0; k < HPL; ++k) { v[k] -= mean; q += v[k] * v[k]; }
  const float rstd = rsqrtf(warp_sum(q) / H + eps);
  for (int k = 0; k < HPL; ++k) v[k] *= rstd;
  return rstd;
}

struct Norm {
  const float* y;      // [count, H]
  const float* g; const float* b;  // [H] LayerNorm weight and bias
  float* X; int stride;            // the GEMM input: LayerNorm(y) goes to its first H columns
  long count;
};

// One warp per row of the three types: X[d, 0:H] = LayerNorm(y[d]).
__global__ void norm_kernel(Norm a0, Norm a1, Norm a2, float eps) {
  const Norm a = blockIdx.y == 0 ? a0 : blockIdx.y == 1 ? a1 : a2;
  const long d = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (d >= a.count) return;
  float v[HPL];
  load(v, a.y + d * H, lane);
  normalize(v, eps);
  for (int k = 0; k < HPL; ++k) { const int h = lane + 32 * k; a.X[d * a.stride + h] = v[k] * a.g[h] + a.b[h]; }
}

// The gathered columns of the GEMM inputs, from their first H columns (in place: a row's other
// columns are written from other rows' first columns, which this kernel never writes).
__global__ void fill_kernel(Tables a, float* XN, float* XT, float* XE) {
  const long d = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (blockIdx.y == 0) {
    if (d >= a.BN) return;
    float a1[HPL] = {}, a2[HPL] = {}, a3[HPL] = {};
    gather_row<3>(a1, XN, 4 * H, 0, a.nn, a.wnn, d, lane);
    gather_row<3>(a2, XT, 2 * H, 0, a.nt, a.wnt, d, lane);
    gather_row<3>(a3, XE, 2 * H, 0, a.ne, a.wne, d, lane);
    float* out = XN + d * 4 * H;
    store(out + H, a1, lane);
    store(out + 2 * H, a2, lane);
    store(out + 3 * H, a3, lane);
  } else if (blockIdx.y == 1) {
    if (d >= a.BT) return;
    float a1[HPL] = {};
    gather_row<6>(a1, XN, 4 * H, 0, a.tn, a.wtn, d, lane);
    store(XT + d * 2 * H + H, a1, lane);
  } else {
    if (d >= a.BE) return;
    float a1[HPL] = {};
    gather_row<2>(a1, XN, 4 * H, 0, a.en, a.wen, d, lane);
    store(XE + d * 2 * H + H, a1, lane);
  }
}

struct NormBack {
  const float* y;   // [count, H] the LayerNorm's input
  const float* g;   // [H] its weight
  float* gy;        // [count, H] the gradient of y
  float* pg; float* pb;  // [warps, H] partial sums of the weight's and the bias' gradients
  long count; int warps;
};

// norm + fill's gradient. Each warp takes the rows warp, warp + warps, ...: for a row, the
// gradient of its LayerNorm output (its own columns of the GEMM input's gradient plus the
// transposed gathers, as assemble_backward_kernel), then LayerNorm's backward into gy; the
// LayerNorm parameters' gradients are summed per warp (pg, pb: the caller sums the warps).
__global__ void norm_backward_kernel(const float* __restrict__ GN, const float* __restrict__ GT,
                                     const float* __restrict__ GE, Tables a, NormBack n0, NormBack n1, NormBack n2,
                                     float eps) {
  const int type = blockIdx.y;
  const NormBack n = type == 0 ? n0 : type == 1 ? n1 : n2;
  const long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= n.warps) return;
  float sg[HPL] = {}, sb[HPL] = {};
  for (long d = warp; d < n.count; d += n.warps) {
    float gz[HPL];
    if (type == 0) {
      load(gz, GN + d * 4 * H, lane);
      gather_row<3>(gz, GN, 4 * H, H, a.nn, a.wnn, d, lane);
      gather_row<3>(gz, GT, 2 * H, H, a.nt, a.wnt, d, lane);
      gather_row<3>(gz, GE, 2 * H, H, a.ne, a.wne, d, lane);
    } else if (type == 1) {
      load(gz, GT + d * 2 * H, lane);
      gather_row<6>(gz, GN, 4 * H, 2 * H, a.tn, a.wtn, d, lane);
    } else {
      load(gz, GE + d * 2 * H, lane);
      gather_row<2>(gz, GN, 4 * H, 3 * H, a.en, a.wen, d, lane);
    }
    float z[HPL];
    load(z, n.y + d * H, lane);
    const float rstd = normalize(z, eps);
    float s1 = 0.f, s2 = 0.f;
    for (int k = 0; k < HPL; ++k) {
      const float t = gz[k] * n.g[lane + 32 * k];
      sb[k] += gz[k];
      sg[k] += gz[k] * z[k];
      gz[k] = t;
      s1 += t;
      s2 += t * z[k];
    }
    const float m1 = warp_sum(s1) / H, m2 = warp_sum(s2) / H;
    for (int k = 0; k < HPL; ++k) n.gy[d * H + lane + 32 * k] = rstd * (gz[k] - m1 - z[k] * m2);
  }
  store(n.pg + warp * H, sg, lane);
  store(n.pb + warp * H, sb, lane);
}

struct Residual {
  const float* x; const float* u; const float* b; const float* valid;  // [count, H] x 2, [H], [count]
  float* y;
  long count;
};

// y = (x + relu(u + b)) * valid, one warp per row of the three types.
__global__ void residual_kernel(Residual a0, Residual a1, Residual a2) {
  const Residual a = blockIdx.y == 0 ? a0 : blockIdx.y == 1 ? a1 : a2;
  const long d = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (d >= a.count) return;
  const float m = a.valid[d];
  for (int k = 0; k < HPL; ++k) {
    const int h = lane + 32 * k;
    a.y[d * H + h] = (a.x[d * H + h] + fmaxf(a.u[d * H + h] + a.b[h], 0.f)) * m;
  }
}

struct ResidualBack {
  const float* gy; const float* u; const float* b; const float* valid;
  float* gx; float* gu;
  float* pb;  // [warps, H] partial sums of the bias' gradient
  long count; int warps;
};

// residual_kernel's gradient: gx = gy * valid, gu = gx where u + b > 0; the bias' gradient per warp.
__global__ void residual_backward_kernel(ResidualBack a0, ResidualBack a1, ResidualBack a2) {
  const ResidualBack a = blockIdx.y == 0 ? a0 : blockIdx.y == 1 ? a1 : a2;
  const long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= a.warps) return;
  float sb[HPL] = {};
  for (long d = warp; d < a.count; d += a.warps) {
    const float m = a.valid[d];
    for (int k = 0; k < HPL; ++k) {
      const int h = lane + 32 * k;
      const float gx = a.gy[d * H + h] * m;
      const float gu = a.u[d * H + h] + a.b[h] > 0.f ? gx : 0.f;
      a.gx[d * H + h] = gx;
      a.gu[d * H + h] = gu;
      sb[k] += gu;
    }
  }
  store(a.pb + warp * H, sb, lane);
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

namespace {

constexpr int WARPS = 2048;  // the warps a type's backward sums its parameter gradients over

void check_vector(const torch::Tensor& x, int64_t size, const char* what) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat && x.is_contiguous() && x.dim() == 1 &&
              x.size(0) == size, what, ": expected a contiguous CUDA float32 vector of ", size);
}

}  // namespace

// y: the three types' embeddings [B*N, H], [B*T, H], [B*E, H]; g, b: their LayerNorm weights and
// biases; then the tables as assemble. Returns the GEMM inputs XN [B*N, 4H], XT, XE [., 2H].
std::vector<torch::Tensor> norm_assemble(std::vector<torch::Tensor> y, std::vector<torch::Tensor> g,
                                         std::vector<torch::Tensor> b, double eps, torch::Tensor nn, torch::Tensor nt,
                                         torch::Tensor ne, torch::Tensor tn, torch::Tensor en, torch::Tensor wnn,
                                         torch::Tensor wnt, torch::Tensor wne, torch::Tensor wtn, torch::Tensor wen) {
  TORCH_CHECK(y.size() == 3 && g.size() == 3 && b.size() == 3, "norm_assemble: three entity types");
  const int widths[3] = {4 * H, 2 * H, 2 * H};
  std::vector<torch::Tensor> X(3);
  Norm n[3];
  long most = 0;
  for (int t = 0; t < 3; ++t) {
    check(y[t], H, "norm_assemble");
    check_vector(g[t], H, "norm_assemble (weight)");
    check_vector(b[t], H, "norm_assemble (bias)");
    X[t] = torch::empty({y[t].size(0), widths[t]}, y[t].options());
    n[t] = Norm{y[t].data_ptr<float>(), g[t].data_ptr<float>(), b[t].data_ptr<float>(), X[t].data_ptr<float>(),
                widths[t], y[t].size(0)};
    most = std::max(most, (long)y[t].size(0));
  }
  Tables a = tables(nn, nt, ne, tn, en, wnn, wnt, wne, wtn, wen, y[0].size(0), y[1].size(0), y[2].size(0));
  if (most > 0) {
    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream();
    norm_kernel<<<grid(most, 3, threads), threads, 0, stream>>>(n[0], n[1], n[2], (float)eps);
    fill_kernel<<<grid(most, 3, threads), threads, 0, stream>>>(a, X[0].data_ptr<float>(), X[1].data_ptr<float>(),
                                                                 X[2].data_ptr<float>());
  }
  return X;
}

// G: the gradients of norm_assemble's outputs; y, g: its inputs; the tables with the transposed
// weights as assemble_backward. Returns gy x 3, then the partial sums [warps, H] of the LayerNorm
// weights' gradients x 3 and of the biases' x 3 (sum each over its first dimension).
std::vector<torch::Tensor> norm_assemble_backward(std::vector<torch::Tensor> G, std::vector<torch::Tensor> y,
                                                  std::vector<torch::Tensor> g, double eps, torch::Tensor nn,
                                                  torch::Tensor nt, torch::Tensor ne, torch::Tensor tn,
                                                  torch::Tensor en, torch::Tensor wnn, torch::Tensor wnt,
                                                  torch::Tensor wne, torch::Tensor wtn, torch::Tensor wen) {
  TORCH_CHECK(G.size() == 3 && y.size() == 3 && g.size() == 3, "norm_assemble_backward: three entity types");
  const int widths[3] = {4 * H, 2 * H, 2 * H};
  std::vector<torch::Tensor> gy(3), pg(3), pb(3);
  NormBack n[3];
  int most = 0;
  for (int t = 0; t < 3; ++t) {
    check(G[t], widths[t], "norm_assemble_backward (gradient)");
    check(y[t], H, "norm_assemble_backward");
    check_vector(g[t], H, "norm_assemble_backward (weight)");
    TORCH_CHECK(G[t].size(0) == y[t].size(0), "norm_assemble_backward: the gradient's rows");
    const long count = y[t].size(0);
    const int warps = (int)std::min<long>(count, WARPS);
    gy[t] = torch::empty({count, H}, y[t].options());
    pg[t] = torch::empty({warps, H}, y[t].options());
    pb[t] = torch::empty({warps, H}, y[t].options());
    n[t] = NormBack{y[t].data_ptr<float>(), g[t].data_ptr<float>(), gy[t].data_ptr<float>(),
                    pg[t].data_ptr<float>(), pb[t].data_ptr<float>(), count, warps};
    most = std::max(most, warps);
  }
  Tables a = tables(nn, nt, ne, tn, en, wnn, wnt, wne, wtn, wen, y[0].size(0), y[1].size(0), y[2].size(0));
  if (most > 0) {
    const int threads = 256;
    norm_backward_kernel<<<grid(most, 3, threads), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        G[0].data_ptr<float>(), G[1].data_ptr<float>(), G[2].data_ptr<float>(), a, n[0], n[1], n[2], (float)eps);
  }
  return {gy[0], gy[1], gy[2], pg[0], pg[1], pg[2], pb[0], pb[1], pb[2]};
}

// y = (x + relu(u + b)) * valid for the three types: x, u [count, H], b [H], valid [count].
std::vector<torch::Tensor> residual(std::vector<torch::Tensor> x, std::vector<torch::Tensor> u,
                                    std::vector<torch::Tensor> b, std::vector<torch::Tensor> valid) {
  TORCH_CHECK(x.size() == 3 && u.size() == 3 && b.size() == 3 && valid.size() == 3, "residual: three entity types");
  std::vector<torch::Tensor> y(3);
  Residual a[3];
  long most = 0;
  for (int t = 0; t < 3; ++t) {
    check(x[t], H, "residual");
    check(u[t], H, "residual (update)");
    check_vector(b[t], H, "residual (bias)");
    check_vector(valid[t], x[t].size(0), "residual (valid)");
    TORCH_CHECK(u[t].size(0) == x[t].size(0), "residual: the update's rows");
    y[t] = torch::empty_like(x[t]);
    a[t] = Residual{x[t].data_ptr<float>(), u[t].data_ptr<float>(), b[t].data_ptr<float>(),
                    valid[t].data_ptr<float>(), y[t].data_ptr<float>(), x[t].size(0)};
    most = std::max(most, (long)x[t].size(0));
  }
  if (most > 0) {
    const int threads = 256;
    residual_kernel<<<grid(most, 3, threads), threads, 0, at::cuda::getCurrentCUDAStream()>>>(a[0], a[1], a[2]);
  }
  return y;
}

// residual's gradient: gx x 3, gu x 3, then the partial sums [warps, H] of the biases' gradients x 3.
std::vector<torch::Tensor> residual_backward(std::vector<torch::Tensor> gy, std::vector<torch::Tensor> u,
                                             std::vector<torch::Tensor> b, std::vector<torch::Tensor> valid) {
  TORCH_CHECK(gy.size() == 3 && u.size() == 3 && b.size() == 3 && valid.size() == 3,
              "residual_backward: three entity types");
  std::vector<torch::Tensor> gx(3), gu(3), pb(3);
  ResidualBack a[3];
  int most = 0;
  for (int t = 0; t < 3; ++t) {
    check(gy[t], H, "residual_backward");
    check(u[t], H, "residual_backward (update)");
    check_vector(b[t], H, "residual_backward (bias)");
    check_vector(valid[t], gy[t].size(0), "residual_backward (valid)");
    TORCH_CHECK(u[t].size(0) == gy[t].size(0), "residual_backward: the update's rows");
    const long count = gy[t].size(0);
    const int warps = (int)std::min<long>(count, WARPS);
    gx[t] = torch::empty_like(gy[t]);
    gu[t] = torch::empty_like(gy[t]);
    pb[t] = torch::empty({warps, H}, gy[t].options());
    a[t] = ResidualBack{gy[t].data_ptr<float>(), u[t].data_ptr<float>(), b[t].data_ptr<float>(),
                        valid[t].data_ptr<float>(), gx[t].data_ptr<float>(), gu[t].data_ptr<float>(),
                        pb[t].data_ptr<float>(), count, warps};
    most = std::max(most, warps);
  }
  if (most > 0) {
    const int threads = 256;
    residual_backward_kernel<<<grid(most, 3, threads), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        a[0], a[1], a[2]);
  }
  return {gx[0], gx[1], gx[2], gu[0], gu[1], gu[2], pb[0], pb[1], pb[2]};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("norm_assemble", &norm_assemble);
  m.def("norm_assemble_backward", &norm_assemble_backward);
  m.def("residual", &residual);
  m.def("residual_backward", &residual_backward);
  m.def("gather_sum", &gather_sum);
  m.def("assemble", &assemble);
  m.def("assemble_backward", &assemble_backward);
  m.attr("hidden") = H;
}
