use crate::cli::Opts;
use crate::convert;
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

fn has_local_model() -> bool {
    exists("models/int4")
        || std::fs::read_dir("models")
            .map(|d| {
                d.flatten()
                    .any(|e| e.path().extension().is_some_and(|x| x == "glim"))
            })
            .unwrap_or(false)
}

pub fn home() -> &'static str {
    static HOME: OnceLock<String> = OnceLock::new();
    HOME.get_or_init(|| {
        if let Ok(dir) = std::env::var("MG15_HOME") {
            return dir;
        }
        if has_local_model() {
            return "models".into();
        }
        match std::env::var("HOME") {
            Ok(h) => format!("{h}/.mg15"),
            Err(_) => "models".into(),
        }
    })
}

pub fn path(name: &str) -> String {
    format!("{}/{name}", home())
}

pub fn uncensored() -> String {
    path("glimmer-30b-uncensored.glim")
}

pub fn original() -> String {
    path("glimmer-30b.glim")
}

pub fn tokenizer() -> String {
    path("int4/tokenizer.json")
}

pub fn drafter() -> String {
    path("drafter.glim")
}

pub fn vision_file() -> String {
    path(&format!("int4/{}", SHARDS[3]))
}

pub fn vision_weights() -> Result<String, String> {
    let dest = vision_file();
    if !exists(&dest) {
        eprintln!("[mg15] the vision encoder is not on disk yet (1.7 GB)");
        fetch(INT4_REPO, SHARDS[3], &dest);
    }
    Ok(dest)
}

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

pub fn default_model() -> String {
    if !exists(&uncensored()) && exists(&original()) {
        original()
    } else {
        uncensored()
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
        fail(&format!(
            "no model in {} yet. Run again with --uncensored or --original to download and convert one (18 GB), or pass --model <file.glim>.",
            home()
        ));
    }
    eprintln!(
        "mg15: first run, no model in {} yet. Which weights?",
        home()
    );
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
    let (int4_dir, drafter_dir, edit) = (
        path("int4"),
        path("drafter"),
        path("hf/abliteration_edit.safetensors"),
    );
    let uncensored = match o.variant {
        Some(v) => v,
        None if exists(&uncensored()) => true,
        None if exists(&original()) => false,
        None => ask(),
    };
    o.model = if uncensored {
        self::uncensored()
    } else {
        original()
    };
    let need_model = !exists(&o.model);
    let need_drafter = o.drafter.as_deref() == Some(drafter().as_str()) && !exists(&drafter());
    let need_shards = need_model && SHARDS.iter().any(|s| !exists(&format!("{int4_dir}/{s}")));
    let need_drafter_source = need_drafter && !exists(&format!("{drafter_dir}/model.safetensors"));
    std::fs::create_dir_all(home())
        .unwrap_or_else(|e| fail(&format!("cannot create {}: {e}", home())));
    let need_gb = if need_shards { SHARDS_GB } else { 0.0 }
        + if need_model { MODEL_GB } else { 0.0 }
        + if need_drafter { DRAFTER_GB } else { 0.0 }
        + if need_drafter_source { DRAFTER_GB } else { 0.0 };
    if let Some(free) = free_gb(home()).filter(|free| *free < need_gb + 1.0) {
        fail(&format!(
            "setup needs about {:.0} GB of disk space, {:.0} GB are free",
            need_gb + 1.0,
            free
        ));
    }
    if need_model {
        fetch(INT4_REPO, "config.json", &format!("{int4_dir}/config.json"));
        for s in SHARDS {
            fetch(INT4_REPO, s, &format!("{int4_dir}/{s}"));
        }
        if uncensored {
            fetch(EDIT_REPO, "abliteration_edit.safetensors", &edit);
        }
        eprintln!(
            "[mg15] converting the weights to {} (about 15 seconds)",
            o.model
        );
        convert_to(&o.model, |part| {
            convert::run(&int4_dir, uncensored.then_some(edit.as_str()), part)
        });
    }
    if !o.tokenizer_set {
        fetch(INT4_REPO, "tokenizer.json", &tokenizer());
    }
    if need_drafter {
        fetch(
            DRAFTER_REPO,
            "config.json",
            &format!("{drafter_dir}/config.json"),
        );
        fetch(
            DRAFTER_REPO,
            "model.safetensors",
            &format!("{drafter_dir}/model.safetensors"),
        );
        eprintln!("[mg15] converting the drafter to {}", drafter());
        convert_to(&drafter(), |part| convert::run_drafter(&drafter_dir, part));
    }
    if need_model {
        eprintln!(
            "[mg15] setup done. Of the downloaded {int4_dir}/*.safetensors (16 GB), images and videos need the last file; the others are only needed to convert the other variant."
        );
    }
}
