struct Params {
    m: u32,
    k: u32,
    n: u32,
    trans_b: u32,
    has_bias: u32,
    alpha: f32,
    n_off: u32,
    n_out: u32,
    nsplit: u32,
    per: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

fn put(row: u32, col: u32, split: u32, v: f32) {
    if (p.nsplit == 1u) {
        var y = v * p.alpha;
        if (p.has_bias == 1u) {
            y = y + bias[col];
        }
        out[row * p.n_out + p.n_off + col] = y;
    } else {
        out[(split * p.m + row) * p.n + col] = v;
    }
}

fn quad(w: u32, d: f32) -> vec4<f32> {
    let q = (vec4<i32>(bitcast<i32>(w)) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
    return vec4<f32>(q) * d;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let split = wid.y;
    let k0 = split * p.per;
    let k1 = min(k0 + p.per, p.k);
    let t = wid.x * 64u + lid.x;
    if (t >= p.n) {
        return;
    }
    var acc = vec4<f32>(0.0);
    for (var kk = k0; kk < k1; kk = kk + 8u) {
        let i = t * p.k + kk;
        let base = (i >> 5u) * 9u;
        let w = base + 1u + ((i & 31u) >> 2u);
        let d = unpack2x16float(b[base]).x;
        let lo = quad(b[w], d);
        let hi = quad(b[w + 1u], d);
        for (var r = 0u; r < p.m; r = r + 1u) {
            let o = r * p.k + kk;
            let alo = vec4<f32>(a[o], a[o + 1u], a[o + 2u], a[o + 3u]);
            let ahi = vec4<f32>(a[o + 4u], a[o + 5u], a[o + 6u], a[o + 7u]);
            acc[r] = acc[r] + dot(alo, lo) + dot(ahi, hi);
        }
    }
    for (var r = 0u; r < p.m; r = r + 1u) {
        put(r, t, split, acc[r]);
    }
}
