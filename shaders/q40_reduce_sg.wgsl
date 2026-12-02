    let sgid = lid.x / sgs;
    let nsg = 64u / sgs;
    for (var r = 0u; r < p.m; r = r + 1u) {
        var lo = acc[2u * r];
        var hi = acc[2u * r + 1u];
        for (var off = 4u; off < sgs; off = off << 1u) {
            lo = lo + subgroupShuffleXor(lo, off);
            hi = hi + subgroupShuffleXor(hi, off);
        }
        if (sgi < 4u) {
            for (var j = 0u; j < 4u; j = j + 1u) {
                red[((r * 32u + cw * 8u + j) * 16u) + sgid] = lo[j];
                red[((r * 32u + cw * 8u + 4u + j) * 16u) + sgid] = hi[j];
            }
        }
    }
    workgroupBarrier();
    for (var o = lid.x; o < p.m * 32u; o = o + 64u) {
        var sum = 0.0;
        for (var l = 0u; l < nsg; l = l + 1u) {
            sum = sum + red[o * 16u + l];
        }
        put(o >> 5u, tile * 32u + (o & 31u), split, sum);
    }
}
