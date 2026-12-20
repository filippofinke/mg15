use crate::cli::Opts;
use crate::convert;
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::process::Command;

pub const UNCENSORED: &str = "models/glimmer-30b-uncensored.glim";
pub const ORIGINAL: &str = "models/glimmer-30b.glim";
pub const TOKENIZER: &str = "models/int4/tokenizer.json";
pub const DRAFTER: &str = "models/drafter.glim";
const INT4_DIR: &str = "models/int4";
const DRAFTER_DIR: &str = "models/drafter";
const EDIT: &str = "models/hf/abliteration_edit.safetensors";
const INT4_REPO: &str = "meta-models/Muse-Glimmer-1.5-30B-INT4";
const EDIT_REPO: &str = "OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored";
const DRAFTER_REPO: &str = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant";
const SHARDS: [&str; 4] = [
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
];
const SHARDS_GB: f64 = 16.1;
const MODEL_GB: f64 = 14.4;
const DRAFTER_GB: f64 = 1.8;

fn fail(msg: &str) -> ! {
    eprintln!("mg15: {msg}");
    std::process::exit(1);
}

fn exists(path: &str) -> bool {
    Path::new(path).exists()
}

pub fn default_model() -> &'static str {
    if !exists(UNCENSORED) && exists(ORIGINAL) {
        ORIGINAL
    } else {
        UNCENSORED
    }
}

fn fetch(repo: &str, file: &str, dest: &str) {
    if exists(dest) {
        return;
    }
    if let Some(dir) = Path::new(dest).parent() {
        std::fs::create_dir_all(dir)
            .unwrap_or_else(|e| fail(&format!("cannot create {}: {e}", dir.display())));
    }
    let part = format!("{dest}.part");
    let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
    eprintln!("[mg15] downloading {repo}/{file}");
    for _ in 0..30 {
        match Command::new("curl")
            .args([
                "-fL",
                "-C",
                "-",
                "--retry",
                "5",
                "--retry-delay",
                "3",
                "-#",
                "-o",
                &part,
                &url,
            ])
            .status()
        {
            Ok(s) if s.success() => {
                std::fs::rename(&part, dest)
                    .unwrap_or_else(|e| fail(&format!("cannot write {dest}: {e}")));
                return;
            }
            Ok(_) => std::thread::sleep(std::time::Duration::from_secs(3)),
            Err(e) => fail(&format!("cannot run curl: {e}")),
        }
    }
    fail(&format!(
        "download of {url} failed; run the same command again to resume"
    ));
}

fn free_gb(dir: &str) -> Option<f64> {
    let out = Command::new("df").args(["-k", dir]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let kb: f64 = text
        .lines()
        .nth(1)?
        .split_whitespace()
        .nth(3)?
        .parse()
        .ok()?;
    Some(kb * 1024.0 / 1e9)
}

fn ask() -> bool {
    if !std::io::stdin().is_terminal() {
        fail(
            "no model in models/ yet. Run again with --uncensored or --original to download and convert one (18 GB), or pass --model <file.glim>.",
        );
    }
    eprintln!("mg15: first run, no model in models/ yet. Which weights?");
    eprintln!(
        "  1) uncensored  Muse Glimmer 1.5 30B with the refusal direction removed (OpenUncensored)"
    );
    eprintln!("  2) original    Meta's weights, unmodified");
    eprintln!(
        "Either one downloads 18 GB from Hugging Face and needs about 34 GB of free disk space."
    );
    loop {
        eprint!("Choice [1/2]: ");
        std::io::stderr().flush().ok();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            fail("no choice made");
        }
        match line.trim().to_ascii_lowercase().as_str() {
            "1" | "u" | "uncensored" => return true,
            "2" | "o" | "original" => return false,
            _ => {}
        }
    }
}

fn convert_to(out: &str, run: impl FnOnce(&str)) {
    let part = format!("{out}.part");
    run(&part);
    std::fs::rename(&part, out).unwrap_or_else(|e| fail(&format!("cannot write {out}: {e}")));
}

pub fn ensure(o: &mut Opts) {
    if o.model_set {
        return;
    }
    let uncensored = match o.variant {
        Some(v) => v,
        None if exists(UNCENSORED) => true,
        None if exists(ORIGINAL) => false,
        None => ask(),
    };
    o.model = if uncensored { UNCENSORED } else { ORIGINAL }.into();
    let need_model = !exists(&o.model);
    let need_drafter = o.drafter.as_deref() == Some(DRAFTER) && !exists(DRAFTER);
    let need_shards = need_model && SHARDS.iter().any(|s| !exists(&format!("{INT4_DIR}/{s}")));
    let need_drafter_source = need_drafter && !exists(&format!("{DRAFTER_DIR}/model.safetensors"));
    std::fs::create_dir_all("models")
        .unwrap_or_else(|e| fail(&format!("cannot create models/: {e}")));
    let need_gb = if need_shards { SHARDS_GB } else { 0.0 }
        + if need_model { MODEL_GB } else { 0.0 }
        + if need_drafter { DRAFTER_GB } else { 0.0 }
        + if need_drafter_source { DRAFTER_GB } else { 0.0 };
    if let Some(free) = free_gb("models").filter(|free| *free < need_gb + 1.0) {
        fail(&format!(
            "setup needs about {:.0} GB of disk space, {:.0} GB are free",
            need_gb + 1.0,
            free
        ));
    }
    if need_model {
        fetch(INT4_REPO, "config.json", &format!("{INT4_DIR}/config.json"));
        for s in SHARDS {
            fetch(INT4_REPO, s, &format!("{INT4_DIR}/{s}"));
        }
        if uncensored {
            fetch(EDIT_REPO, "abliteration_edit.safetensors", EDIT);
        }
        eprintln!(
            "[mg15] converting the weights to {} (about 15 seconds)",
            o.model
        );
        convert_to(&o.model, |part| {
            convert::run(INT4_DIR, uncensored.then_some(EDIT), part)
        });
    }
    if !o.tokenizer_set {
        fetch(INT4_REPO, "tokenizer.json", TOKENIZER);
    }
    if need_drafter {
        fetch(
            DRAFTER_REPO,
            "config.json",
            &format!("{DRAFTER_DIR}/config.json"),
        );
        fetch(
            DRAFTER_REPO,
            "model.safetensors",
            &format!("{DRAFTER_DIR}/model.safetensors"),
        );
        eprintln!("[mg15] converting the drafter to {DRAFTER}");
        convert_to(DRAFTER, |part| convert::run_drafter(DRAFTER_DIR, part));
    }
    if need_model {
        eprintln!(
            "[mg15] setup done. The downloaded {INT4_DIR}/*.safetensors (16 GB) are only needed to convert the other variant."
        );
    }
}
