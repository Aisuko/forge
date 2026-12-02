use forge::dtype::Q40;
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
fn q40_quantization_error_is_small() {
    let mut rng = StdRng::seed_from_u64(1);
    let data = rand_vec(&mut rng, 8 * 64);
    let deq = Q40::quantize(&data, 8, 64).dequant();
    assert_close(&deq, &data, 0.1, "q40 dequant");
}

#[test]
fn q40_tensor_reads_back_dequantized() {
    let mut rng = StdRng::seed_from_u64(2);
    let q = Q40::quantize(&rand_vec(&mut rng, 37 * 64), 37, 64);
    let t = Tensor::from_q40(&q, [37, 64], &wgpu_device()).unwrap();
    assert_eq!(t.dtype(), DType::Q40);
    assert_eq!(t.to_vec_f32().unwrap(), q.dequant());
    assert!(t.narrow_rows(0, 1).is_err());
    assert!(ops::add(&t, &t).is_err());
}

#[test]
fn q40_fzm_round_trip_is_exact() {
    let mut rng = StdRng::seed_from_u64(3);
    let q = Q40::quantize(&rand_vec(&mut rng, 5 * 96), 5, 96);
    let mut bytes = Vec::new();
    q.write_fzm(&mut bytes);
    let (scales, packed) = bytes.split_at(5 * 3 * 2);
    assert_eq!(Q40::from_fzm(5, 96, scales, packed), q);
}

#[test]
fn q40_matmul_matches_dequantized_reference() {
    let gpu = wgpu_device();
    let mut rng = StdRng::seed_from_u64(4);
    for (m, k, n, trans_b) in [
        (1, 768, 2304, false),
        (1, 3072, 768, false),
        (2, 64, 96, false),
        (4, 256, 160, false),
        (3, 100, 64, false),
        (17, 128, 64, false),
        (70, 64, 192, false),
        (70, 64, 96, false),
        (300, 384, 1536, false),
        (1, 768, 96, true),
        (5, 64, 128, true),
    ] {
        let (rows, cols) = if trans_b { (n, k) } else { (k, n) };
        let a = rand_vec(&mut rng, m * k);
        let q = Q40::quantize(&rand_vec(&mut rng, k * n), rows, cols);
        let bias = rand_vec(&mut rng, n);
        let spec = MatmulSpec {
            trans_b,
            ..Default::default()
        };
        let want = ops::matmul(
            &Tensor::from_f32(&a, [m, k], &Device::Cpu).unwrap(),
            &Tensor::from_f32(&q.dequant(), [rows, cols], &Device::Cpu).unwrap(),
            Some(&Tensor::from_f32(&bias, [n], &Device::Cpu).unwrap()),
            spec,
        )
        .unwrap();
        let got = ops::matmul(
            &Tensor::from_f32(&a, [m, k], &gpu).unwrap(),
            &Tensor::from_q40(&q, [rows, cols], &gpu).unwrap(),
            Some(&Tensor::from_f32(&bias, [n], &gpu).unwrap()),
            spec,
        )
        .unwrap();
        assert_close(
            &got.to_vec_f32().unwrap(),
            &want.to_vec_f32().unwrap(),
            2e-3,
            &format!("q40 matmul {m}x{k}x{n} trans_b={trans_b}"),
        );
    }
}
