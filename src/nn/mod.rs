//! Minimal neural-network modules — exactly what GPT-2 needs.

use crate::error::Result;
use crate::ops::{self, MatmulSpec};
use crate::tensor::Tensor;

/// y = x @ W + b, with W stored [in_features, out_features].
///
/// This matches the HF GPT-2 "Conv1D" convention, so checkpoint weights load
/// without transposition.
pub struct Linear {
    pub w: Tensor,
    pub b: Option<Tensor>,
}

impl Linear {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        ops::matmul(x, &self.w, self.b.as_ref(), MatmulSpec::default())
    }
}

pub struct LayerNorm {
    pub gamma: Tensor,
    pub beta: Tensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        ops::layernorm(x, &self.gamma, &self.beta, self.eps)
    }
}

/// Token + positional embedding table. The token table is stored row-chunked
/// so no single GPU binding exceeds the device limit; on CPU it is one chunk.
pub struct Embedding {
    /// Row chunks of the [vocab, n_embd] token table.
    pub wte_chunks: Vec<Tensor>,
    /// Rows per chunk (the last chunk may be smaller).
    pub chunk_rows: usize,
    /// [n_ctx, n_embd]
    pub wpe: Tensor,
}

impl Embedding {
    /// Split a host-side [vocab, n_embd] table into device chunks that each
    /// fit in a single binding on `device`.
    pub fn from_host_wte(
        wte: &[f32],
        vocab: usize,
        n_embd: usize,
        wpe: Tensor,
        device: &crate::device::Device,
    ) -> Result<Self> {
        let row_bytes = n_embd * 4;
        let max_rows = (device.max_binding_bytes() / row_bytes).min(vocab);
        let chunk_rows = max_rows.max(1);
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < vocab {
            let rows = chunk_rows.min(vocab - start);
            chunks.push(Tensor::from_f32(
                &wte[start * n_embd..(start + rows) * n_embd],
                [rows, n_embd],
                device,
            )?);
            start += rows;
        }
        Ok(Embedding {
            wte_chunks: chunks,
            chunk_rows,
            wpe,
        })
    }

    pub fn from_q4_wte(
        wte: &crate::dtype::Q4,
        vocab: usize,
        n_embd: usize,
        wpe: Tensor,
        device: &crate::device::Device,
    ) -> Result<Self> {
        let group = crate::dtype::Q4_GROUP;
        Self::from_quant_wte(
            vocab,
            n_embd,
            wpe,
            device,
            group,
            crate::dtype::Q4::device_bytes,
            || wte.dequant(),
            |start, len, shape, device| Tensor::from_q4(&wte.slice(start, len), shape, device),
        )
    }

    pub fn from_q8_wte(
        wte: &crate::dtype::Q8,
        vocab: usize,
        n_embd: usize,
        wpe: Tensor,
        device: &crate::device::Device,
    ) -> Result<Self> {
        let group = crate::dtype::Q8_GROUP;
        Self::from_quant_wte(
            vocab,
            n_embd,
            wpe,
            device,
            group,
            crate::dtype::Q8::device_bytes,
            || wte.dequant(),
            |start, len, shape, device| Tensor::from_q8(&wte.slice(start, len), shape, device),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_quant_wte(
        vocab: usize,
        n_embd: usize,
        wpe: Tensor,
        device: &crate::device::Device,
        group: usize,
        device_bytes: fn(usize) -> usize,
        dequant: impl FnOnce() -> Vec<f32>,
        chunk: impl Fn(usize, usize, [usize; 2], &crate::device::Device) -> Result<Tensor>,
    ) -> Result<Self> {
        if matches!(device, crate::device::Device::Cpu) {
            return Self::from_host_wte(&dequant(), vocab, n_embd, wpe, device);
        }
        let unit = group / gcd(n_embd, group);
        let fit = device.max_binding_bytes() / device_bytes(unit * n_embd);
        let chunk_rows = (fit.max(1) * unit).min(vocab);
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < vocab {
            let rows = chunk_rows.min(vocab - start);
            chunks.push(chunk(
                start * n_embd,
                rows * n_embd,
                [rows, n_embd],
                device,
            )?);
            start += rows;
        }
        Ok(Embedding {
            wte_chunks: chunks,
            chunk_rows,
            wpe,
        })
    }

    /// ids: u32 tensor `[t]`; `pos` is the absolute position of `ids[0]`.
    pub fn forward(&self, ids: &Tensor, pos: usize) -> Result<Tensor> {
        self.forward_batched(ids, pos, 0)
    }

    /// ids: `[batch * seq]`, `batch` stacked sequences whose positions each
    /// restart at `pos`. `seq = 0` means one sequence — [`Embedding::forward`].
    pub fn forward_batched(&self, ids: &Tensor, pos: usize, seq: usize) -> Result<Tensor> {
        ops::embedding_chunked(
            ids,
            &self.wte_chunks,
            self.chunk_rows,
            Some(&self.wpe),
            pos,
            seq,
        )
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
