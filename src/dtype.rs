#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    U32,
    Q4,
    Q8,
    Q40,
}

pub const Q4_GROUP: usize = 64;

const Q4_BLOCK: usize = 10;

#[derive(Clone, Debug, PartialEq)]
pub struct Q4 {
    numel: usize,
    blocks: Vec<u32>,
}

impl Q4 {
    pub fn groups(numel: usize) -> usize {
        numel.div_ceil(Q4_GROUP).max(1)
    }

    pub fn device_bytes(numel: usize) -> usize {
        Self::groups(numel) * Q4_BLOCK * 4
    }

    pub fn quantize(data: &[f32]) -> Q4 {
        let n = data.len();
        let mut blocks = vec![0u32; Self::groups(n) * Q4_BLOCK];
        for (g, block) in blocks.chunks_exact_mut(Q4_BLOCK).enumerate() {
            let group = &data[(g * Q4_GROUP).min(n)..((g + 1) * Q4_GROUP).min(n)];
            let (min, max) = group
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
            let scale = if max > min { (max - min) / 15.0 } else { 1.0 };
            block[0] = scale.to_bits();
            block[1] = min.to_bits();
            for (j, &x) in group.iter().enumerate() {
                let q = ((x - min) / scale).round().clamp(0.0, 15.0) as u32;
                block[2 + j / 8] |= q << (j % 8 * 4);
            }
        }
        Q4 { numel: n, blocks }
    }

    pub fn from_fzm(numel: usize, groups: &[u8], packed: &[u8]) -> Q4 {
        let mut blocks = vec![0u32; Self::groups(numel) * Q4_BLOCK];
        for (g, block) in blocks.chunks_exact_mut(Q4_BLOCK).enumerate() {
            let word = |i: usize| u32::from_le_bytes(groups[i..i + 4].try_into().unwrap());
            block[0] = word(g * 8);
            block[1] = word(g * 8 + 4);
            let bytes = &packed[(g * 32).min(packed.len())..((g + 1) * 32).min(packed.len())];
            for (i, &b) in bytes.iter().enumerate() {
                block[2 + i / 4] |= (b as u32) << (i % 4 * 8);
            }
        }
        Q4 { numel, blocks }
    }

    pub fn write_fzm(&self, out: &mut Vec<u8>) {
        for block in self.blocks.chunks_exact(Q4_BLOCK) {
            out.extend_from_slice(&block[0].to_le_bytes());
            out.extend_from_slice(&block[1].to_le_bytes());
        }
        let packed: Vec<u8> = self
            .blocks
            .chunks_exact(Q4_BLOCK)
            .flat_map(|b| b[2..].iter().flat_map(|w| w.to_le_bytes()))
            .take(self.numel.div_ceil(2))
            .collect();
        out.extend_from_slice(&packed);
    }

    pub(crate) fn from_blocks(numel: usize, blocks: Vec<u32>) -> Q4 {
        Q4 { numel, blocks }
    }

    pub fn numel(&self) -> usize {
        self.numel
    }

    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    pub fn dequant(&self) -> Vec<f32> {
        (0..self.numel)
            .map(|i| {
                let b = &self.blocks[i / Q4_GROUP * Q4_BLOCK..];
                let q = (b[2 + i % Q4_GROUP / 8] >> (i % 8 * 4)) & 15;
                q as f32 * f32::from_bits(b[0]) + f32::from_bits(b[1])
            })
            .collect()
    }

    pub fn slice(&self, start: usize, len: usize) -> Q4 {
        assert!(start.is_multiple_of(Q4_GROUP) && start + len <= self.numel);
        let first = start / Q4_GROUP;
        let end = first + Self::groups(len);
        Q4 {
            numel: len,
            blocks: self.blocks[first * Q4_BLOCK..end * Q4_BLOCK].to_vec(),
        }
    }
}

pub const Q8_GROUP: usize = 32;

const Q8_BLOCK: usize = 9;

pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let round = (rem > mid || (rem == mid && half & 1 == 1)) as u16;
        return sign | (half + round);
    }
    let half = sign | ((exp as u16) << 10) | (man >> 13) as u16;
    let rem = man & 0x1fff;
    half + (rem > 0x1000 || (rem == 0x1000 && half & 1 == 1)) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    match exp {
        0 if man == 0 => f32::from_bits(sign),
        0 => {
            let v = man as f32 * (1.0 / 16_777_216.0);
            if sign != 0 { -v } else { v }
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 13)),
    }
}

/// Q8_0: 32 int8 per block with an f16 scale, value = q * d.
/// Device block is 9 u32: scale bits, then 8 words of 4 packed int8.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8 {
    numel: usize,
    blocks: Vec<u32>,
}

impl Q8 {
    pub fn groups(numel: usize) -> usize {
        numel.div_ceil(Q8_GROUP).max(1)
    }

    pub fn device_bytes(numel: usize) -> usize {
        Self::groups(numel) * Q8_BLOCK * 4
    }

    pub fn from_parts(numel: usize, scales: &[u16], quants: &[i8]) -> Q8 {
        let mut blocks = vec![0u32; Self::groups(numel) * Q8_BLOCK];
        for (g, block) in blocks.chunks_exact_mut(Q8_BLOCK).enumerate() {
            block[0] = scales[g] as u32;
            for (j, &q) in quants[(g * Q8_GROUP).min(numel)..((g + 1) * Q8_GROUP).min(numel)]
                .iter()
                .enumerate()
            {
                block[1 + j / 4] |= (q as u8 as u32) << (j % 4 * 8);
            }
        }
        Q8 { numel, blocks }
    }

    pub fn quantize(data: &[f32]) -> Q8 {
        let n = data.len();
        let groups = Self::groups(n);
        let mut scales = Vec::with_capacity(groups);
        let mut quants = Vec::with_capacity(n);
        for g in 0..groups {
            let group = &data[(g * Q8_GROUP).min(n)..((g + 1) * Q8_GROUP).min(n)];
            let amax = group.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let h = f32_to_f16(amax / 127.0);
            let d = f16_to_f32(h);
            scales.push(h);
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            quants.extend(
                group
                    .iter()
                    .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8),
            );
        }
        Self::from_parts(n, &scales, &quants)
    }

    pub fn write_fzm(&self, out: &mut Vec<u8>) {
        for block in self.blocks.chunks_exact(Q8_BLOCK) {
            out.extend_from_slice(&(block[0] as u16).to_le_bytes());
        }
        let quants: Vec<u8> = self
            .blocks
            .chunks_exact(Q8_BLOCK)
            .flat_map(|b| b[1..].iter().flat_map(|w| w.to_le_bytes()))
            .take(self.numel)
            .collect();
        out.extend_from_slice(&quants);
    }

    pub fn from_fzm(numel: usize, scales: &[u8], quants: &[u8]) -> Q8 {
        let scales: Vec<u16> = scales
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let quants: Vec<i8> = quants.iter().map(|&b| b as i8).collect();
        Self::from_parts(numel, &scales, &quants)
    }

    pub(crate) fn from_blocks(numel: usize, blocks: Vec<u32>) -> Q8 {
        Q8 { numel, blocks }
    }

    pub fn numel(&self) -> usize {
        self.numel
    }

    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    pub fn dequant(&self) -> Vec<f32> {
        (0..self.numel)
            .map(|i| {
                let b = &self.blocks[i / Q8_GROUP * Q8_BLOCK..];
                let q = (b[1 + i % Q8_GROUP / 4] >> (i % 4 * 8)) as u8 as i8;
                q as f32 * f16_to_f32(b[0] as u16)
            })
            .collect()
    }

    pub fn slice(&self, start: usize, len: usize) -> Q8 {
        assert!(start.is_multiple_of(Q8_GROUP) && start + len <= self.numel);
        let first = start / Q8_GROUP;
        let end = first + Self::groups(len);
        Q8 {
            numel: len,
            blocks: self.blocks[first * Q8_BLOCK..end * Q8_BLOCK].to_vec(),
        }
    }
}

pub const Q40_GROUP: usize = 32;

/// Q4_0: g32 symmetric, f16 scale, value = (q - 8) * d, 4.5 bits/weight.
/// Device layout for a `[rows, cols]` matrix, `cols % 32 == 0`, split into
/// `cols / 32` column tiles: a nibble plane of u32 words laid out
/// `[tile][row][4]`, then a plane of f16 scale pairs laid out `[tile][row]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Q40 {
    rows: usize,
    cols: usize,
    words: Vec<u32>,
}

impl Q40 {
    pub fn supports(cols: usize) -> bool {
        cols > 0 && cols.is_multiple_of(Q40_GROUP)
    }

    pub fn device_bytes(numel: usize) -> usize {
        (numel / 8 + (numel / Q40_GROUP).div_ceil(2)) * 4
    }

    fn scale_base(rows: usize, cols: usize) -> usize {
        rows * cols / 8
    }

    pub fn from_parts(rows: usize, cols: usize, scales: &[u16], quants: &[u8]) -> Q40 {
        assert!(Self::supports(cols) && scales.len() * Q40_GROUP == rows * cols);
        let tiles = cols / Q40_GROUP;
        let base = Self::scale_base(rows, cols);
        let mut words = vec![0u32; base + (rows * tiles).div_ceil(2)];
        for r in 0..rows {
            for t in 0..tiles {
                let g = r * tiles + t;
                let si = t * rows + r;
                words[base + si / 2] |= (scales[g] as u32) << (si % 2 * 16);
                for j in 0..Q40_GROUP {
                    let q = quants[g * Q40_GROUP + j] as u32;
                    words[t * rows * 4 + r * 4 + j / 8] |= q << (j % 8 * 4);
                }
            }
        }
        Q40 { rows, cols, words }
    }

    pub fn quantize(data: &[f32], rows: usize, cols: usize) -> Q40 {
        assert_eq!(data.len(), rows * cols);
        let groups = data.len() / Q40_GROUP;
        let mut scales = Vec::with_capacity(groups);
        let mut quants = Vec::with_capacity(data.len());
        for group in data.chunks_exact(Q40_GROUP) {
            let mx = group
                .iter()
                .fold(0.0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
            let h = f32_to_f16(mx / -8.0);
            let d = f16_to_f32(h);
            scales.push(h);
            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
            quants.extend(
                group
                    .iter()
                    .map(|&x| (x * inv + 8.5).floor().clamp(0.0, 15.0) as u8),
            );
        }
        Self::from_parts(rows, cols, &scales, &quants)
    }

    fn scale(&self, r: usize, t: usize) -> u16 {
        let si = t * self.rows + r;
        (self.words[Self::scale_base(self.rows, self.cols) + si / 2] >> (si % 2 * 16)) as u16
    }

    fn quant(&self, r: usize, c: usize) -> u8 {
        let w = self.words[c / Q40_GROUP * self.rows * 4 + r * 4 + c % Q40_GROUP / 8];
        (w >> (c % 8 * 4)) as u8 & 15
    }

    pub fn write_fzm(&self, out: &mut Vec<u8>) {
        let tiles = self.cols / Q40_GROUP;
        for r in 0..self.rows {
            for t in 0..tiles {
                out.extend_from_slice(&self.scale(r, t).to_le_bytes());
            }
        }
        for r in 0..self.rows {
            for c in (0..self.cols).step_by(2) {
                out.push(self.quant(r, c) | self.quant(r, c + 1) << 4);
            }
        }
    }

    pub fn from_fzm(rows: usize, cols: usize, scales: &[u8], packed: &[u8]) -> Q40 {
        let scales: Vec<u16> = scales
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let quants: Vec<u8> = packed.iter().flat_map(|&b| [b & 15, b >> 4]).collect();
        Self::from_parts(rows, cols, &scales, &quants)
    }

    pub(crate) fn from_words(rows: usize, cols: usize, words: Vec<u32>) -> Q40 {
        Q40 { rows, cols, words }
    }

    pub fn numel(&self) -> usize {
        self.rows * self.cols
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn dequant(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.numel());
        for r in 0..self.rows {
            for c in 0..self.cols {
                let d = f16_to_f32(self.scale(r, c / Q40_GROUP));
                out.push((self.quant(r, c) as i32 - 8) as f32 * d);
            }
        }
        out
    }
}
