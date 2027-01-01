// Same nodal Euler scheme as particle.py, with a counter-based Gaussian stream.
struct NormalPair {
    float price;
    float independent;
};

__device__ __forceinline__ NormalPair normal_pair(
    unsigned particle, unsigned step, unsigned seed
) {
    unsigned c0 = particle;
    unsigned c1 = step;
    unsigned c2 = 0u;
    unsigned c3 = 0u;
    unsigned k0 = seed;
    unsigned k1 = 0x6A09E667u;
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const unsigned hi0 = __umulhi(0xD2511F53u, c0);
        const unsigned hi1 = __umulhi(0xCD9E8D57u, c2);
        const unsigned lo0 = 0xD2511F53u * c0;
        const unsigned lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const float u = (float(c0 >> 9) + 0.5f) * (1.0f / 8388608.0f);
    const float v = (float(c1 >> 9) + 0.5f) * (1.0f / 8388608.0f);
    const float radius = sqrtf(-2.0f * logf(u));
    float sn, cs;
    sincosf(6.283185307179586f * v, &sn, &cs);
    return {radius * cs, radius * sn};
}

__device__ __forceinline__ NormalPair step_normals(
    unsigned particle, int step, int stride, unsigned seed
) {
    NormalPair p = normal_pair(particle, unsigned(step * stride), seed);
    if (stride == 1) return p;
    for (int j = 1; j < stride; ++j) {
        const NormalPair q = normal_pair(particle, unsigned(step * stride + j), seed);
        p.price += q.price;
        p.independent += q.independent;
    }
    const float scale = rsqrtf(float(stride));
    return {p.price * scale, p.independent * scale};
}

__device__ __forceinline__ float factor_normal(NormalPair p, float rho, float rho2) {
    return rho * p.price + rho2 * p.independent;
}

extern "C" __global__ void fill_rough_noise(
    float* noise, int batch, int steps, int fft_size, int offset,
    int stride, unsigned seed, float rho, float rho2, float sqrt_h
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = batch * fft_size;
    if (tid >= size) return;
    const int j = tid % fft_size;
    const int i = offset + tid / fft_size;
    noise[tid] = j < steps
        ? sqrt_h * factor_normal(step_normals(i, j, stride, seed), rho, rho2)
        : 0.0f;
}

extern "C" __global__ void diagnostic_normals(
    float* price, float* factor, int n, int steps, int stride,
    unsigned seed, float rho, float rho2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * steps) return;
    const NormalPair g = step_normals(i % n, i / n, stride, seed);
    price[i] = g.price;
    factor[i] = factor_normal(g, rho, rho2);
}

__device__ __forceinline__ void node_weights(
    float x, float inv_eps, int center, int nodes, int& j, float& fraction
) {
    const float u = fminf(fmaxf(x * inv_eps + float(center), 0.0f), float(nodes) - 1.001f);
    j = int(u);
    fraction = u - float(j);
}

extern "C" __global__ void deposit(
    const float* x, const float* variance, float* partial,
    int count, int center, int nodes, float inv_eps
) {
    extern __shared__ float histogram[];
    for (int k = threadIdx.x; k < 2 * nodes; k += blockDim.x) histogram[k] = 0.0f;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int j;
        float frac;
        node_weights(x[i], inv_eps, center, nodes, j, frac);
        const float a = variance[i];
        atomicAdd(histogram + j, 1.0f - frac);
        atomicAdd(histogram + j + 1, frac);
        atomicAdd(histogram + nodes + j, (1.0f - frac) * a);
        atomicAdd(histogram + nodes + j + 1, frac * a);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < 2 * nodes; k += blockDim.x)
        partial[blockIdx.x * 2 * nodes + k] = histogram[k];
}

extern "C" __global__ void reduce_nodes(
    const float* partial, float* reciprocal, double* masses, double* weighted,
    int count, int nodes, int blocks
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nodes) return;
    double a = 0.0;
    double b = 0.0;
    for (int k = 0; k < blocks; ++k) {
        a += partial[k * 2 * nodes + j];
        b += partial[k * 2 * nodes + nodes + j];
    }
    masses[j] = a / double(count);
    weighted[j] = b / double(count);
    reciprocal[j] = (b > 0.0) ? float(a / b) : 0.0f;
}

extern "C" __global__ void advance(
    float* x, float* variance, float* ou, float* max_x, float* x_half,
    const float* reciprocal, const float* rough,
    int count, int center, int nodes, float inv_eps, int step, int stride,
    unsigned seed, int is_rough, int rough_offset, int mark_half,
    int mark_barrier, float rho, float rho2, float sqrt_h, float h,
    float sigma_shift, float persistence, float innovation,
    float beta, float variance_shift, float lower, float upper
) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    int j;
    float frac;
    const float old_x = x[id];
    node_weights(old_x, inv_eps, center, nodes, j, frac);
    const float g = (step == 0) ? 1.0f
        : (1.0f - frac) * reciprocal[j] + frac * reciprocal[j + 1];
    const float sigma = 0.2f * (1.0f - 0.5f * tanhf(2.0f * old_x)) + sigma_shift;
    const float c = (sigma * sigma) * g * variance[id];
    const NormalPair z = step_normals(id, step, stride, seed);
    const float new_x = old_x + (sqrtf(c) * sqrt_h * z.price - 0.5f * c * h);
    x[id] = new_x;

    float z_new;
    if (is_rough) {
        z_new = rough[rough_offset * count + id];
    } else {
        z_new = persistence * ou[id] + innovation * factor_normal(z, rho, rho2);
        ou[id] = z_new;
    }
    variance[id] = fminf(fmaxf(expf(beta * z_new - variance_shift), lower), upper);
    if (mark_barrier && new_x > max_x[id]) max_x[id] = new_x;
    if (mark_half) x_half[id] = new_x;
}
