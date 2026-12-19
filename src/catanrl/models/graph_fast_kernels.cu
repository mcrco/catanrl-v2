// The trunk kernels of models/graph_fast.py (train.luck_kernels / rollout_kernels: fast16): the
// layer with its matrix product first and its messages after. A type's normalized rows go once
// through one GEMM whose output holds the row's own update and the messages it sends, side by
// side; the residual step then gathers the neighbours' messages itself. No gathered GEMM input is
// written or read, and the embeddings between the layers are half: the kernels here are bound by
// memory, not arithmetic. Sums and LayerNorms are float. A half that is not finite sets bit 2 of
// the flag, as in graph_kernels.cu. The trunk's width is a constant of the build (-DCATANRL_HPL).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {

#ifndef CATANRL_HPL
#define CATANRL_HPL 3
#endif
constexpr int HPL = CATANRL_HPL;  // hidden / 32
constexpr int H = 32 * HPL;
constexpr float HALF_MAX = 65504.f;
constexpr int NONFINITE = 2;

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ __half to_half(float v, bool& bad) {
  bad |= !(fabsf(v) <= HALF_MAX);
  return __float2half(v);
}

// Not checked here: a half that is not finite stays so in the sum, which to_half checks. (The relu
// would turn a nan into 0: the steps test the update before it.)
__device__ __forceinline__ void add_row(float v[HPL], const __half* s, float scale, int lane) {
  for (int k = 0; k < HPL; ++k) v[k] += scale * __half2float(s[lane + 32 * k]);
}

__device__ __forceinline__ void layer_norm(float v[HPL], const float* g, const float* bt, float eps, int lane) {
  float s = 0.f;
  for (int k = 0; k < HPL; ++k) s += v[k];
  const float mean = warp_sum(s) / H;
  float q = 0.f;
  for (int k = 0; k < HPL; ++k) { v[k] -= mean; q += v[k] * v[k]; }
  const float rstd = rsqrtf(warp_sum(q) / H + eps);
  for (int k = 0; k < HPL; ++k) { const int h = lane + 32 * k; v[k] = v[k] * rstd * g[h] + bt[h]; }
}

struct Type {
  __half* x;           // [count, H] the embedding, updated in place
  const float* valid;  // [count]
  __half* z;           // [count, H] its LayerNorm (the next GEMM's input), or null
  const float* g; const float* b; float eps;
  int count, per_row;
  const float* ub;     // the update's bias (a step), the LayerNorm weight (an injection)
  const float* ib; float ieps;
  const __half* u;     // the injection's projection
};

struct Lists {
  const int *nn, *nnc, *nt, *ntc, *ne, *nec, *tn, *tnc, *en, *enc;
  int N, T, E;
};

__device__ __forceinline__ void finish(const Type& a, float v[HPL], int w, int lane, bool bad, int* flag) {
  for (int k = 0; k < HPL; ++k) a.x[(long)w * H + lane + 32 * k] = to_half(v[k], bad);
  if (a.z) {
    layer_norm(v, a.g, a.b, a.eps, lane);
    for (int k = 0; k < HPL; ++k) a.z[(long)w * H + lane + 32 * k] = to_half(v[k], bad);
  }
  if (bad) atomicOr(flag, NONFINITE);
}

// x = relu(LN(u + gb)) * valid, z = LN(x); gb [B, 3 H]: the global state's part of each type.
__global__ void inject_kernel(Type a0, Type a1, Type a2, const float* gb, int* flag) {
  const Type a = blockIdx.y == 0 ? a0 : blockIdx.y == 1 ? a1 : a2;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= a.count) return;
  const float* g = gb + (long)(w / a.per_row) * 3 * H + blockIdx.y * H;
  float v[HPL];
  for (int k = 0; k < HPL; ++k) v[k] = __half2float(a.u[(long)w * H + lane + 32 * k]) + g[lane + 32 * k];
  layer_norm(v, a.ub, a.ib, a.ieps, lane);
  bool bad = false;
  const float m = a.valid[w];
  for (int k = 0; k < HPL; ++k) { bad |= !isfinite(v[k]); v[k] = fmaxf(v[k], 0.f) * m; }
  finish(a, v, w, lane, bad, flag);
}

template <int K>
__device__ __forceinline__ void mean_rows(float v[HPL], const __half* Y, int stride, int off, const int* idx,
                                          const int* cnt, int w, int base, int lane) {
  const int c = cnt[w] < K ? cnt[w] : K;
  const float scale = 1.f / (float)(c > 0 ? c : 1);
  for (int j = 0; j < c; ++j) add_row(v, Y + (long)(base + idx[w * K + j]) * stride + off, scale, lane);
}

// x = (x + relu(u + bias)) * valid with u the row's own product plus the means of its
// neighbours' messages: YN = n @ [node self | node <- node | tile <- node | edge <- node],
// YT = t @ [tile self | node <- tile], YE = e @ [edge self | node <- edge]. Then z = LN(x).
__global__ void step_kernel(Type a0, Type a1, Type a2, Lists l, const __half* YN, const __half* YT,
                            const __half* YE, int* flag) {
  const int type = blockIdx.y;
  const Type a = type == 0 ? a0 : type == 1 ? a1 : a2;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= a.count) return;
  const int b = w / a.per_row;
  float u[HPL] = {};
  if (type == 0) {
    add_row(u, YN + (long)w * 4 * H, 1.f, lane);
    mean_rows<3>(u, YN, 4 * H, H, l.nn, l.nnc, w, b * l.N, lane);
    mean_rows<3>(u, YT, 2 * H, H, l.nt, l.ntc, w, b * l.T, lane);
    mean_rows<3>(u, YE, 2 * H, H, l.ne, l.nec, w, b * l.E, lane);
  } else if (type == 1) {
    add_row(u, YT + (long)w * 2 * H, 1.f, lane);
    mean_rows<6>(u, YN, 4 * H, 2 * H, l.tn, l.tnc, w, b * l.N, lane);
  } else {
    add_row(u, YE + (long)w * 2 * H, 1.f, lane);
    mean_rows<2>(u, YN, 4 * H, 3 * H, l.en, l.enc, w, b * l.N, lane);
  }
  bool bad = false;
  const float m = a.valid[w];
  for (int k = 0; k < HPL; ++k) {
    const int h = lane + 32 * k;
    bad |= !isfinite(u[k]);
    u[k] = (__half2float(a.x[(long)w * H + h]) + fmaxf(u[k] + a.ub[h], 0.f)) * m;
  }
  finish(a, u, w, lane, bad, flag);
}

struct Plain { const float* u; const float* b; __half* x; int count; };

// x = relu(u + b), the three types' first projections. (Every read before the first write, here and
// in the other kernels: the pointers may alias for all the compiler knows, so a read after a write
// waits for it, which made this one 15 times slower.)
__global__ void relu_kernel(Plain a0, Plain a1, Plain a2, int* flag) {
  const Plain a = blockIdx.y == 0 ? a0 : blockIdx.y == 1 ? a1 : a2;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= a.count) return;
  bool bad = false;
  float v[HPL];
  for (int k = 0; k < HPL; ++k) v[k] = a.u[(long)w * H + lane + 32 * k] + a.b[lane + 32 * k];
  for (int k = 0; k < HPL; ++k) bad |= !(fabsf(v[k]) <= HALF_MAX);
  for (int k = 0; k < HPL; ++k) a.x[(long)w * H + lane + 32 * k] = __float2half(fmaxf(v[k], 0.f));
  if (bad) atomicOr(flag, NONFINITE);
}

// [masked mean of nodes | tiles | edges | glob] per row: one warp per (row, type), then the glob.
__global__ void pool_kernel(Type a0, Type a1, Type a2, float* pooled, int P) {
  const int type = blockIdx.y;
  const Type a = type == 0 ? a0 : type == 1 ? a1 : a2;
  const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (b >= a.count / a.per_row) return;
  float v[HPL] = {}, c = 0.f;
  for (int i = 0; i < a.per_row; ++i) {
    const long w = (long)b * a.per_row + i;
    const float m = a.valid[w];
    c += m;
    add_row(v, a.x + w * H, m, lane);
  }
  for (int k = 0; k < HPL; ++k) pooled[(long)b * P + type * H + lane + 32 * k] = v[k] / fmaxf(c, 1.f);
}

// The road head's first hidden layer: relu(own product + the sum of both ends' + bias).
// Y [BN, width] at column off holds the nodes' part, R [BE, Hr] the edges' (in place).
__global__ void road_kernel(__half* __restrict__ R, const __half* __restrict__ Y, int stride, int off, int Hr,
                            const float* __restrict__ b, const int* __restrict__ en, const int* __restrict__ enc,
                            int count, int E, int N, int* flag) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (w >= count) return;
  bool bad = false;
  const int c = enc[w] < 2 ? enc[w] : 2;
  for (int h = lane; h < Hr; h += 32) {
    float v = __half2float(R[(long)w * Hr + h]) + b[h];
    for (int j = 0; j < c; ++j) v += __half2float(Y[(long)((w / E) * N + en[w * 2 + j]) * stride + off + h]);
    bad |= !isfinite(v);
    R[(long)w * Hr + h] = to_half(fmaxf(v, 0.f), bad);
  }
  if (bad) atomicOr(flag, NONFINITE);
}

using Tensors = std::vector<torch::Tensor>;

__half* half_ptr(const torch::Tensor& t, int64_t width) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kHalf && t.is_contiguous() && t.dim() == 2 &&
              t.size(1) == width, "graph_fast: expected a contiguous CUDA half tensor ", width, " wide");
  return (__half*)t.data_ptr();
}

constexpr int THREADS = 256;
dim3 grid(int most) { return dim3((most * 32 + THREADS - 1) / THREADS, 3); }

// ln: the LayerNorm after it, weight and bias per type (empty: none, z unused).
int types(Type a[3], const Tensors& x, const Tensors& valid, const Tensors& z, const Tensors& g, const Tensors& b,
          const std::vector<double>& eps, const std::vector<int64_t>& per_row) {
  int most = 0;
  for (int t = 0; t < 3; ++t) {
    const bool next = !g.empty();
    a[t] = Type{half_ptr(x[t], H), valid[t].data_ptr<float>(), next ? half_ptr(z[t], H) : nullptr,
                next ? g[t].data_ptr<float>() : nullptr, next ? b[t].data_ptr<float>() : nullptr,
                next ? (float)eps[t] : 0.f, (int)valid[t].numel(), (int)per_row[t], nullptr, nullptr, 0.f, nullptr};
    TORCH_CHECK(x[t].size(0) == valid[t].numel(), "graph_fast: rows");
    most = std::max(most, a[t].count);
  }
  return most;
}

}  // namespace

void inject(Tensors x, Tensors u, torch::Tensor gb, Tensors ig, Tensors ib, std::vector<double> ieps, Tensors valid,
            Tensors z, Tensors g, Tensors b, std::vector<double> eps, std::vector<int64_t> per_row,
            torch::Tensor flag) {
  Type a[3];
  const int most = types(a, x, valid, z, g, b, eps, per_row);
  for (int t = 0; t < 3; ++t) {
    a[t].u = half_ptr(u[t], H);
    a[t].ub = ig[t].data_ptr<float>();
    a[t].ib = ib[t].data_ptr<float>();
    a[t].ieps = (float)ieps[t];
  }
  TORCH_CHECK(gb.is_contiguous() && gb.size(1) == 3 * H, "graph_fast: the injections' global part");
  inject_kernel<<<grid(most), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(a[0], a[1], a[2], gb.data_ptr<float>(),
                                                                              flag.data_ptr<int>());
}

// lists: nn, nnc, nt, ntc, ne, nec, tn, tnc, en, enc (graph_kernels' topo).
void step(Tensors x, Tensors Y, Tensors ub, Tensors valid, Tensors z, Tensors g, Tensors b, std::vector<double> eps,
          std::vector<int64_t> per_row, Tensors lists, torch::Tensor flag) {
  Type a[3];
  const int most = types(a, x, valid, z, g, b, eps, per_row);
  for (int t = 0; t < 3; ++t) a[t].ub = ub[t].data_ptr<float>();
  auto p = [&](int i) { return lists[i].data_ptr<int>(); };
  Lists l{p(0), p(1), p(2), p(3), p(4), p(5), p(6), p(7), p(8), p(9), (int)per_row[0], (int)per_row[1],
          (int)per_row[2]};
  step_kernel<<<grid(most), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      a[0], a[1], a[2], l, half_ptr(Y[0], 4 * H), half_ptr(Y[1], 2 * H), half_ptr(Y[2], 2 * H), flag.data_ptr<int>());
}

Tensors relu_bias(Tensors u, Tensors b, torch::Tensor flag) {
  Plain a[3];
  Tensors x(3);
  int most = 0;
  for (int t = 0; t < 3; ++t) {
    TORCH_CHECK(u[t].scalar_type() == torch::kFloat && u[t].is_contiguous() && u[t].size(1) == H, "graph_fast: rows");
    x[t] = torch::empty_like(u[t], u[t].options().dtype(torch::kHalf));
    a[t] = Plain{u[t].data_ptr<float>(), b[t].data_ptr<float>(), half_ptr(x[t], H), (int)u[t].size(0)};
    most = std::max(most, a[t].count);
  }
  relu_kernel<<<grid(most), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(a[0], a[1], a[2], flag.data_ptr<int>());
  return x;
}

torch::Tensor pool(Tensors x, Tensors valid, torch::Tensor glob, std::vector<int64_t> per_row) {
  Type a[3];
  types(a, x, valid, {}, {}, {}, {}, per_row);
  const int B = glob.size(0), P = 3 * H + glob.size(1);
  auto pooled = torch::empty({B, P}, glob.options());
  pool_kernel<<<grid(B), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(a[0], a[1], a[2], pooled.data_ptr<float>(),
                                                                          P);
  pooled.narrow(1, 3 * H, glob.size(1)).copy_(glob);
  return pooled;
}

void road(torch::Tensor R, torch::Tensor Y, int64_t off, torch::Tensor b, torch::Tensor en, torch::Tensor enc,
          int64_t E, int64_t N, torch::Tensor flag) {
  const int count = R.size(0);
  road_kernel<<<(count * 32 + THREADS - 1) / THREADS, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      half_ptr(R, R.size(1)), half_ptr(Y, Y.size(1)), (int)Y.size(1), (int)off, (int)R.size(1), b.data_ptr<float>(),
      en.data_ptr<int>(), enc.data_ptr<int>(), count, (int)E, (int)N, flag.data_ptr<int>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("inject", &inject);
  m.def("step", &step);
  m.def("relu_bias", &relu_bias);
  m.def("pool", &pool);
  m.def("road", &road);
  m.attr("hidden") = H;
}
