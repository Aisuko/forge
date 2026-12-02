// q4_0 weights (non-transposed, n % 32 == 0) variant of matmul.wgsl.
// Tiled batched matmul: C[b] = alpha * A[b] @ B[b] (+ bias, broadcast over rows).
//
// A: [batch, m, k], or [batch, k, m] if trans_a == 1
//    (a_stride per batch, or 0 to broadcast one A)
// B: [batch, k, n] if trans_b == 0, [batch, n, k] if trans_b == 1
//    (b_stride per batch, or 0 to broadcast one B)
// C: [batch, m, n]
// bias: [n], added when has_bias == 1 (bind a 1-element dummy otherwise).
//
// Register-tiled: a 64x64 output block per workgroup, 4x4 outputs per thread,
// accumulated over 16-deep k-tiles staged in workgroup memory.
//
// The tile shape is what the arithmetic costs. The predecessor gave each
// thread one output, so every fused multiply-add needed two workgroup-memory
// reads — a ratio that pins the kernel to shared-memory bandwidth, and it
// measured 1.1 TFLOP/s against an RTX A5000's 27.8 TFLOP/s fp32 peak. Holding
// a 4x4 block in registers instead amortizes 8 reads over 16 FMAs, a 4x better
// ratio, and the reads are `vec4`-shaped so they issue as 128-bit loads.
//
// Sizes: asub is 64x17 and bsub 16x64 f32 = 8.5 KiB, inside the 16 KiB
// workgroup-storage floor that WebGPU guarantees everywhere. The 17 is
// deliberate padding — at a stride of 16 the four rows a thread reads land in
// one bank, and every warp serializes on the conflict.

struct Params {
    m: u32,
    k: u32,
    n: u32,
    batch: u32,
    a_stride: u32,
    b_stride: u32,
    trans_b: u32,
    has_bias: u32,
    alpha: f32,
    // Column-chunked output: this dispatch computes n columns of a wider
    // [m, n_out] matrix, writing at column offset n_off.
    n_off: u32,
    n_out: u32,
    trans_a: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

const BM: u32 = 64u; // output rows per workgroup
const BN: u32 = 64u; // output cols per workgroup
const BK: u32 = 16u; // k-tile depth
const TM: u32 = 4u;  // output rows per thread
const TN: u32 = 4u;  // output cols per thread
const AS: u32 = 17u; // asub row stride: BK + 1, to break the bank conflict
const THREADS: u32 = 256u;

var<workgroup> asub: array<f32, 1088>; // BM * AS
var<workgroup> bsub: array<f32, 1024>; // BK * BN

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bat = wid.z;
    let a_base = bat * p.a_stride;
    let b_base = bat * p.b_stride;
    let row0 = wid.y * BM;
    let col0 = wid.x * BN;
    let tid = lid.y * 16u + lid.x;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let ntiles = (p.k + BK - 1u) / BK;
    for (var t = 0u; t < ntiles; t = t + 1u) {
        let kt = t * BK;

        // ── stage A's tile. Both index maps walk `tid` along the axis that is
        // contiguous in memory for that layout, so the global loads coalesce
        // either way round.
        for (var i = 0u; i < 4u; i = i + 1u) {
            let idx = tid + i * THREADS;
            var r: u32;
            var kk: u32;
            if (p.trans_a == 0u) {
                r = idx / BK;
                kk = idx % BK;
            } else {
                kk = idx / BM;
                r = idx % BM;
            }
            let grow = row0 + r;
            let gk = kt + kk;
            var v = 0.0;
            if (grow < p.m && gk < p.k) {
                if (p.trans_a == 0u) {
                    v = a[a_base + grow * p.k + gk];
                } else {
                    v = a[a_base + gk * p.m + grow];
                }
            }
            asub[r * AS + kk] = v;
        }

        // ── stage B's tile: 16 k x 64 cols of q4_0 is 128 words (one word =
        // 8 columns of one k). Tiles are [tile][k][4 words], so a run of k
        // is contiguous in memory.
        if (tid < 128u) {
            let kk = tid / 8u;
            let cwi = tid % 8u;
            let gk = kt + kk;
            let gcol = col0 + cwi * 8u;
            var v0 = vec4<f32>(0.0);
            var v1 = vec4<f32>(0.0);
            if (gk < p.k && gcol < p.n) {
                let tile = gcol >> 5u;
                let w = b[tile * p.k * 4u + gk * 4u + ((gcol & 31u) >> 3u)];
                let si = tile * p.k + gk;
                let d = unpack2x16float(b[(p.n >> 5u) * p.k * 4u + (si >> 1u)])[si & 1u];
                v0 = (vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) - 8.0) * d;
                v1 = (vec4<f32>((vec4<u32>(w) >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(15u)) - 8.0) * d;
            }
            let o = kk * BN + cwi * 8u;
            bsub[o] = v0.x;
            bsub[o + 1u] = v0.y;
            bsub[o + 2u] = v0.z;
            bsub[o + 3u] = v0.w;
            bsub[o + 4u] = v1.x;
            bsub[o + 5u] = v1.y;
            bsub[o + 6u] = v1.z;
            bsub[o + 7u] = v1.w;
        }

        workgroupBarrier();

        let ar = lid.y * TM;
        let bc = lid.x * TN;
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let av = vec4<f32>(
                asub[(ar + 0u) * AS + kk],
                asub[(ar + 1u) * AS + kk],
                asub[(ar + 2u) * AS + kk],
                asub[(ar + 3u) * AS + kk],
            );
            let bo = kk * BN + bc;
            let bv = vec4<f32>(bsub[bo], bsub[bo + 1u], bsub[bo + 2u], bsub[bo + 3u]);
            acc0 = fma(vec4<f32>(av.x), bv, acc0);
            acc1 = fma(vec4<f32>(av.y), bv, acc1);
            acc2 = fma(vec4<f32>(av.z), bv, acc2);
            acc3 = fma(vec4<f32>(av.w), bv, acc3);
        }

        workgroupBarrier();
    }

    write_row(row0 + lid.y * TM + 0u, col0 + lid.x * TN, bat, acc0);
    write_row(row0 + lid.y * TM + 1u, col0 + lid.x * TN, bat, acc1);
    write_row(row0 + lid.y * TM + 2u, col0 + lid.x * TN, bat, acc2);
    write_row(row0 + lid.y * TM + 3u, col0 + lid.x * TN, bat, acc3);
}

fn write_row(grow: u32, gcol0: u32, bat: u32, acc: vec4<f32>) {
    if (grow >= p.m) {
        return;
    }
    let base = bat * p.m * p.n_out + grow * p.n_out + p.n_off;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let gcol = gcol0 + j;
        if (gcol < p.n) {
            var v = acc[j] * p.alpha;
            if (p.has_bias == 1u) {
                v = v + bias[gcol];
            }
            c[base + gcol] = v;
        }
    }
}
