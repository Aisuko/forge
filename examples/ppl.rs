//! GPT-2 perplexity and top-1 agreement on wgpu.
//!
//!   cargo run --release --example ppl -- --model models/gpt2/model.fzm \
//!     --ref models/gpt2/model.safetensors --windows 16
//!
//! Flags: --model FILE  [--ref FILE] [--config FILE] [--ids FILE] [--windows N]

use forge::{Device, Gpt2, Gpt2Config};

const WINDOW: usize = 1024;

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
        .0 as u32
}

fn nll(row: &[f32], target: usize) -> f64 {
    let max = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let lse = row
        .iter()
        .map(|&x| (x as f64 - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    lse - row[target] as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let model_path = get("--model").expect("--model FILE");
    let config = match get("--config") {
        Some(p) => Gpt2Config::from_json(p)?,
        None => Gpt2Config::from_json("models/gpt2/config.json")?,
    };
    let ids_path = get("--ids").unwrap_or_else(|| "data/tinyshakespeare.ids".into());
    let windows: usize = get("--windows").map_or(4, |s| s.parse().expect("--windows"));

    let bytes = std::fs::read(&ids_path)?;
    let ids: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let windows = windows.min((ids.len() - 1) / WINDOW);

    let device = Device::wgpu()?;
    let model = Gpt2::from_checkpoint(&model_path, config.clone(), &device)?;
    let reference = match get("--ref") {
        Some(p) => Some(Gpt2::from_checkpoint(&p, config.clone(), &device)?),
        None => None,
    };
    let vocab = config.vocab_size;

    let (mut total, mut count, mut agree) = (0.0f64, 0usize, 0usize);
    for w in 0..windows {
        let input = &ids[w * WINDOW..(w + 1) * WINDOW];
        let targets = &ids[w * WINDOW + 1..(w + 1) * WINDOW + 1];
        let logits = model.forward(input)?.to_vec_f32()?;
        let ref_logits = match &reference {
            Some(r) => Some(r.forward(input)?.to_vec_f32()?),
            None => None,
        };
        for (t, &target) in targets.iter().enumerate() {
            let row = &logits[t * vocab..(t + 1) * vocab];
            total += nll(row, target as usize);
            count += 1;
            if let Some(rl) = &ref_logits
                && argmax(row) == argmax(&rl[t * vocab..(t + 1) * vocab])
            {
                agree += 1;
            }
        }
    }

    println!("model    {model_path}");
    println!("windows  {windows} x {WINDOW}");
    println!("ppl      {:.2}", (total / count as f64).exp());
    if reference.is_some() {
        println!("top1     {:.1}%", 100.0 * agree as f64 / count as f64);
    }
    Ok(())
}
