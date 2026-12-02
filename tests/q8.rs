use forge::dtype::Q8;
use forge::ops::{self, MatmulSpec};
use forge::{DType, Device, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn wgpu_device() -> Device {
    static DEV: std::sync::OnceLock<Device> = std::sync::OnceLock::new();
    DEV.get_or_init(|| Device::wgpu().expect("wgpu device"))
        .clone()
}

fn rand_vec(rng: &mut StdRng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
}

fn assert_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length mismatch");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1.0 + y.abs()),
            "{what}: element {i} differs: {x} vs {y}"
        );
    }
}

#[test]
fn q8_quantization_error_is_small() {
    let mut rng = StdRng::seed_from_u64(1);
    let data = rand_vec(&mut rng, 1000);
    let deq = Q8::quantize(&data).dequant();
    assert_close(&deq, &data, 0.005, "q8 dequant");
}

#[test]
fn q8_tensor_reads_back_dequantized() {
    let mut rng = StdRng::seed_from_u64(2);
    let q = Q8::quantize(&rand_vec(&mut rng, 37 * 11));
    let t = Tensor::from_q8(&q, [37, 11], &wgpu_device()).unwrap();
    assert_eq!(t.dtype(), DType::Q8);
    assert_eq!(t.to_vec_f32().unwrap(), q.dequant());
    assert!(t.narrow_rows(0, 1).is_err());
    assert!(ops::add(&t, &t).is_err());
}

#[test]
fn q8_transposed_matmul_matches_dequantized_reference() {
    let gpu = wgpu_device();
    let mut rng = StdRng::seed_from_u64(3);
    for (m, k, n) in [
        (1, 768, 1000),
        (3, 64, 70),
        (4, 256, 33),
        (17, 96, 100),
        (300, 128, 64),
    ] {
        let a = rand_vec(&mut rng, m * k);
        let q = Q8::quantize(&rand_vec(&mut rng, n * k));
        let want = ops::matmul(
            &Tensor::from_f32(&a, [m, k], &Device::Cpu).unwrap(),
            &Tensor::from_f32(&q.dequant(), [n, k], &Device::Cpu).unwrap(),
            None,
            MatmulSpec {
                trans_b: true,
                ..Default::default()
            },
        )
        .unwrap();
        let got = ops::matmul(
            &Tensor::from_f32(&a, [m, k], &gpu).unwrap(),
            &Tensor::from_q8(&q, [n, k], &gpu).unwrap(),
            None,
            MatmulSpec {
                trans_b: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(
            &got.to_vec_f32().unwrap(),
            &want.to_vec_f32().unwrap(),
            1e-3,
            &format!("q8 matmul {m}x{k}x{n}"),
        );
    }
}

#[test]
fn q8_embedding_matches_dequantized_reference() {
    let gpu = wgpu_device();
    let mut rng = StdRng::seed_from_u64(4);
    let (vocab, d) = (90, 48);
    let q = Q8::quantize(&rand_vec(&mut rng, vocab * d));
    let wpe = Tensor::from_f32(&rand_vec(&mut rng, 16 * d), [16, d], &gpu).unwrap();
    let want =
        forge::nn::Embedding::from_host_wte(&q.dequant(), vocab, d, wpe.clone(), &gpu).unwrap();
    let got = forge::nn::Embedding::from_q8_wte(&q, vocab, d, wpe, &gpu).unwrap();
    let ids = Tensor::from_u32(&[3, 89, 0, 41, 7], [5], &gpu).unwrap();
    assert_close(
        &got.forward(&ids, 2).unwrap().to_vec_f32().unwrap(),
        &want.forward(&ids, 2).unwrap().to_vec_f32().unwrap(),
        1e-6,
        "q8 embedding",
    );
}
