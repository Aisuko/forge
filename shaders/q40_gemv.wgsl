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

var<workgroup> red: array<f32, 2048>;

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

fn lo4(w: u32) -> vec4<f32> {
    return vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) - 8.0;
}

fn hi4(w: u32) -> vec4<f32> {
    return vec4<f32>((vec4<u32>(w) >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(15u)) - 8.0;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
//EXTRA
) {
    let split = wid.y;
    let k0 = split * p.per;
    let k1 = min(k0 + p.per, p.k);
    let tile = wid.x;
    let cw = lid.x & 3u;
    let kl = lid.x >> 2u;
    let sbase = (p.n >> 5u) * p.k * 4u;

    var acc: array<vec4<f32>, 8>;
    for (var k = k0 + kl; k < k1; k = k + 16u) {
        let w = b[tile * p.k * 4u + k * 4u + cw];
        let si = tile * p.k + k;
        let d = unpack2x16float(b[sbase + (si >> 1u)])[si & 1u];
        let lo = lo4(w) * d;
        let hi = hi4(w) * d;
        for (var r = 0u; r < p.m; r = r + 1u) {
            let av = a[r * p.k + k];
            acc[2u * r] = fma(vec4<f32>(av), lo, acc[2u * r]);
            acc[2u * r + 1u] = fma(vec4<f32>(av), hi, acc[2u * r + 1u]);
        }
    }

//REDUCE
    for (var r = 0u; r < p.m; r = r + 1u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            red[((r * 32u + cw * 8u + j) * 16u) + kl] = acc[2u * r][j];
            red[((r * 32u + cw * 8u + 4u + j) * 16u) + kl] = acc[2u * r + 1u][j];
        }
    }
    workgroupBarrier();
    for (var o = lid.x; o < p.m * 32u; o = o + 64u) {
        var sum = 0.0;
        for (var l = 0u; l < 16u; l = l + 1u) {
            sum = sum + red[o * 16u + l];
        }
        put(o >> 5u, tile * 32u + (o & 31u), split, sum);
    }
}
