#[macro_use]
mod metal;
mod chat;
mod cli;
mod config;
mod convert;
mod dflash;
mod engine;
mod generate;
mod json;
mod live;
mod media;
mod modelfile;
mod safetensors;
mod sampler;
mod server;
mod setup;
mod tokenizer;
mod unicode_tables;
mod vision;

use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("run") => cli::run(&args[2..], false),
        Some("chat") => cli::run(&args[2..], true),
        Some("serve") => server::serve(&args[2..]),
        Some("convert") => {
            let int4 = args.get(2).cloned().unwrap_or(setup::path("int4"));
            let edit = args.get(3).map(|s| s.as_str()).filter(|s| *s != "none");
            let out = args.get(4).cloned().unwrap_or(setup::uncensored());
            convert::run(&int4, edit, &out);
        }
        Some("convert-drafter") => {
            let dir = args.get(2).cloned().unwrap_or(setup::path("drafter"));
            let out = args.get(3).cloned().unwrap_or(setup::drafter());
            convert::run_drafter(&dir, &out);
        }
        Some("bench") => {
            let pl: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(128);
            let gl: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(64);
            let mut eng = engine::Engine::load(&setup::default_model(), (pl + gl + 64).max(8192));
            let t0 = Instant::now();
            eng.forward(&[200000], 0, 1);
            println!("warm-up pass: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            let mut rng = 0x1234_5678_9abc_def0u64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng % 150000) as u32 + 1000
            };
            let prompt: Vec<u32> = (0..pl).map(|_| next()).collect();
            let t0 = Instant::now();
            eng.forward(&prompt, 0, 1);
            let pf = t0.elapsed().as_secs_f64();
            println!(
                "prefill {pl} tokens: {:.1} ms -> {:.1} tok/s",
                pf * 1e3,
                pl as f64 / pf
            );
            let wb = eng.weight_bytes_per_token();
            if let Ok(spec) = std::env::var("PROFILE") {
                let mut it = spec.split(',');
                let bs: usize = it.next().unwrap().parse().unwrap();
                let path = if it.next() == Some("mv") {
                    engine::Path::Matvec
                } else {
                    engine::Path::Gemm
                };
                let toks: Vec<u32> = (0..bs).map(|_| next()).collect();
                eng.profile = Some(vec![]);
                eng.forward_pass(&toks, pl, 1, path);
                let p = eng.profile.take().unwrap();
                let total: f64 = p.iter().map(|x| x.1).sum();
                println!(
                    "profile batch {bs} {path:?}: total {:.2} ms (sum of per-op command buffers)",
                    total * 1e3
                );
                for (n, t, c) in &p {
                    println!(
                        "  {n:20} {:8.2} ms  {:5.1}%  ({c} dispatches)",
                        t * 1e3,
                        t / total * 100.0
                    );
                }
            }
            if std::env::var("BATCH_SWEEP").is_ok() {
                for &bs in &std::env::var("BATCH_SWEEP")
                    .unwrap()
                    .split(",")
                    .filter_map(|x| x.parse::<usize>().ok())
                    .collect::<Vec<_>>()
                {
                    let toks: Vec<u32> = (0..bs).map(|_| next()).collect();
                    for path in [engine::Path::Matvec, engine::Path::Gemm] {
                        if path == engine::Path::Matvec && bs > engine::MV_MAX_B {
                            continue;
                        }
                        let mut best = f64::MAX;
                        for _ in 0..3 {
                            eng.forward_pass(&toks, pl, 1, path);
                            best = best.min(eng.last_gpu_ms);
                        }
                        println!(
                            "batch {bs:4} {path:?}: gpu {best:8.2} ms  ({:.1} tok/s)",
                            bs as f64 / best * 1e3
                        );
                    }
                }
            }
            let mut walls = vec![];
            let mut gpus = vec![];
            for i in 0..gl {
                let t = next();
                let t0 = Instant::now();
                eng.forward(&[t], pl + i, 1);
                walls.push(t0.elapsed().as_secs_f64());
                gpus.push(eng.last_gpu_ms / 1e3);
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            let mean_wall = walls.iter().sum::<f64>() / gl as f64;
            let w = med(&mut walls);
            let g = med(&mut gpus);
            println!(
                "decode {gl} tokens: mean {:.2} ms/tok = {:.2} tok/s | median wall {:.2} ms, median gpu {:.2} ms",
                mean_wall * 1e3,
                1.0 / mean_wall,
                w * 1e3,
                g * 1e3
            );
            println!(
                "weights/token {:.3} GB -> effective bandwidth {:.1} GB/s (gpu time), roofline 285.7 GB/s (hwbench peak) -> {:.1} tok/s max",
                wb as f64 / 1e9,
                wb as f64 / g / 1e9,
                285.7e9 / wb as f64
            );
        }
        Some("ppl") => {
            let text = std::fs::read_to_string(&args[2]).unwrap();
            let path = if args.get(3).map(|s| s.as_str()) == Some("mv") {
                engine::Path::Matvec
            } else {
                engine::Path::Gemm
            };
            let maxt: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(2048);
            let tok = tokenizer::Tokenizer::load(&setup::tokenizer()).unwrap();
            let mut ids = tok.encode(&text, true, false);
            ids.truncate(maxt + 1);
            let mut eng = engine::Engine::load(&setup::default_model(), 8192);
            let chunk: usize = args
                .get(5)
                .map(|s| s.parse().unwrap())
                .unwrap_or(if path == engine::Path::Matvec { 8 } else { 16 })
                .clamp(1, engine::MAX_LOGITS);
            let t0 = Instant::now();
            let (mut nll, mut n, mut top1) = (0.0f64, 0usize, 0usize);
            let mut pos = 0;
            while pos + 1 < ids.len() {
                let b = chunk.min(ids.len() - 1 - pos);
                eng.forward_pass(&ids[pos..pos + b], pos, b, path);
                for i in 0..b {
                    let l = eng.logits_row(i);
                    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
                    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
                    let target = ids[pos + i + 1] as usize;
                    nll += lse - l[target] as f64;
                    let am = l
                        .iter()
                        .enumerate()
                        .fold((0, f32::MIN), |a, (j, &x)| if x > a.1 { (j, x) } else { a })
                        .0;
                    top1 += (am == target) as usize;
                    n += 1;
                }
                pos += b;
            }
            println!(
                "ppl {:?} on {} ({} tokens): mean NLL {:.5}  perplexity {:.4}  top1 acc {:.4}  ({:.1}s)",
                path,
                args[2],
                n,
                nll / n as f64,
                (nll / n as f64).exp(),
                top1 as f64 / n as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        Some("selftest") => {
            let mut eng = engine::Engine::load(&setup::default_model(), 4096);
            for which in ["qkvg", "o", "gu", "down"] {
                for t in [1usize, 5, 16, 17, 30, 33, 64, 100, 182, 512] {
                    let e = eng.test_gemm(t, which);
                    println!(
                        "gemm {which:5} T={t:3}: max err / rms {e:.2e} {}",
                        if e < 1e-4 { "OK" } else { "FAIL" }
                    );
                }
            }
            if eng.pre8.is_some() {
                for t in [100usize, 512] {
                    for (line, ok) in eng.test_prefill_ops(t) {
                        println!("{line} {}", if ok { "OK" } else { "FAIL" });
                    }
                }
            }
            if eng.npu && std::env::var("MG15_NPU").as_deref() != Ok("1") {
                for (t, r, sg, per) in engine::GEMM2_TILES {
                    let cap = eng.tile_capacity(t, r, sg);
                    println!(
                        "tile {t}x{r}x{sg}: {cap} results per thread in the driver, {per} in the kernel {}",
                        if cap == per { "OK" } else { "FAIL" }
                    );
                }
            }
            let shard = setup::vision_file();
            if std::path::Path::new(&shard).exists() {
                let eye = vision::Vision::load(
                    &eng.dev,
                    &shard,
                    eng.cfg.hidden,
                    eng.cfg.rms_eps,
                    eng.npu,
                )
                .unwrap_or_else(|e| panic!("{e}"));
                for (line, ok) in eye.selftest() {
                    println!("{line} {}", if ok { "OK" } else { "FAIL" });
                }
            } else {
                println!("vision: skipped, {shard} is not on disk");
            }
        }
        Some("--help") | Some("-h") | Some("help") | None => print!("{}", cli::HELP),
        Some(x) => {
            eprintln!("mg15: unknown command {x}\n\n{}", cli::HELP);
            std::process::exit(2);
        }
    }
}
