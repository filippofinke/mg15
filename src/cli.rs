use crate::chat::{self, Event, Message, OutputParser};
use crate::engine::Engine;
use crate::generate::Session;
use crate::sampler::{Sampler, SamplerCfg};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};

static GENERATING: AtomicBool = AtomicBool::new(false);
static INTERRUPTED: AtomicBool = AtomicBool::new(false);
unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn _exit(code: i32) -> !;
}
extern "C" fn on_sigint(_: i32) {
    if GENERATING.load(Ordering::SeqCst) {
        INTERRUPTED.store(true, Ordering::SeqCst);
    } else {
        unsafe { _exit(130) }
    }
}

pub const HELP: &str = "\
mg15: a Rust + Metal inference engine for Muse Glimmer 1.5 30B on Apple Silicon

USAGE
  mg15 run [options] \"prompt\"        one answer, streamed (prompt from stdin if omitted)
  mg15 chat [options]                 interactive multi-turn chat (/image <file>, /video <file>, /reset,
                                      /quit, Ctrl+C stops an answer)
  mg15 serve [options]                OpenAI-compatible HTTP server (chat completions with streaming,
                                      tools, reasoning, images and videos; the prompt cache carries over
                                      between requests)

OPTIONS
  -e, --effort <low|medium|high|xhigh>  reasoning effort (default xhigh)
  -s, --system <text>         system prompt
  -i, --image <file|URL>      attach an image to the prompt (repeatable; png, jpeg, heic, webp, ...)
  -v, --video <file|URL>      attach a video to the prompt (repeatable; mp4, mov, m4v), read at
                              2 frames per second, fewer when it is too long for the context
      --image-tokens <n>      most tokens one image may take (default 4096, the model's own limit;
                              smaller is faster and reads less fine detail)
  -n, --max-tokens <n>        max new tokens per answer (default 2048)
  -t, --temp <x>              temperature (default 1.0)      --greedy   temperature 0
      --top-k <n>             (default 64)                   --top-p <x> (default 0.95)
      --seed <n>              sampling seed
      --hide-reasoning        do not print the model's reasoning
      --raw                   no chat template: plain text continuation of the prompt
      --ctx <n>               context size in tokens (default 262144)
      --no-stats              do not print speed statistics
      --no-draft              plain decoding (no speculative decoding with the DFlash-2 drafter)
      --drafter <file>        drafter model (default drafter.glim in the model folder)
      --exact-prefill         read prompts with fp16 activations, like decoding, instead of
                              INT8 (the model's training recipe): 1.7x slower prompt processing
      --gpu-only              do not use the M5 neural accelerators (GPU matrix units only)
      --npu                   use Apple's MetalPerformancePrimitives header (reference)
                              for prompts and batches: 2-5x faster there, but Apple-written code
      --host <addr>           serve: address to listen on (default 127.0.0.1)
      --port <n>              serve: port (default 8080)
      --api-key <key>         serve: require the header Authorization: Bearer <key>
      --chat-memory <GB>      serve: memory for chats set aside while another one runs, so that
                              switching between them does not read them again (default: a
                              quarter of the RAM above 24 GB; 0 keeps one chat only)
      --uncensored | --original   which weights to use (and to set up, if neither is there yet)
  -m, --model <file.glim>     a specific model file (no automatic setup)
      --tokenizer <file>      (default int4/tokenizer.json in the model folder)

SETUP
  None. The first run of run, chat or serve asks which weights you want (uncensored or Meta's
  original), downloads them from Hugging Face (18 GB, resumable) and converts them into the model
  folder: ~/.mg15, or ./models if that already holds a model. MG15_HOME overrides both.
  By hand: mg15 convert <int4 dir> <edit.safetensors | none> <out.glim>, mg15 convert-drafter

TOOLS
  mg15 bench [prompt_len] [gen_len]               synthetic prompt and decoding speed
  mg15 ppl <text file> [mv|gemm] [n] [batch]      perplexity of a text
  mg15 selftest                                   checks the Metal kernels against the CPU
";

pub struct Opts {
    pub model: String,
    pub tokenizer: String,
    pub max_new: usize,
    pub sampler: SamplerCfg,
    pub effort: String,
    pub system: Option<String>,
    pub raw: bool,
    pub hide_reasoning: bool,
    pub ctx: usize,
    pub stats: bool,
    pub drafter: Option<String>,
    pub positional: Vec<String>,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub chat_memory: Option<f64>,
    pub max_new_set: bool,
    pub model_set: bool,
    pub tokenizer_set: bool,
    pub variant: Option<bool>,
    pub media: Vec<crate::json::Json>,
    pub image_tokens: usize,
}

pub fn parse_opts(args: &[String]) -> Opts {
    let mut o = Opts {
        model: crate::setup::uncensored(),
        tokenizer: crate::setup::tokenizer(),
        max_new: 2048,
        sampler: SamplerCfg::default(),
        effort: "xhigh".into(),
        system: None,
        raw: false,
        hide_reasoning: false,
        ctx: 262144,
        stats: true,
        drafter: Some(crate::setup::drafter()),
        positional: vec![],
        host: "127.0.0.1".into(),
        port: 8080,
        api_key: None,
        chat_memory: None,
        max_new_set: false,
        model_set: false,
        tokenizer_set: false,
        variant: None,
        media: vec![],
        image_tokens: crate::vision::IMAGE_MAX_TOKENS,
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || {
            i += 1;
            args.get(i)
                .cloned()
                .unwrap_or_else(|| panic!("{a} needs a value"))
        };
        match a {
            "--model" | "-m" => {
                o.model = val();
                o.model_set = true;
            }
            "--tokenizer" => {
                o.tokenizer = val();
                o.tokenizer_set = true;
            }
            "--uncensored" => o.variant = Some(true),
            "--original" => o.variant = Some(false),
            "--max-tokens" | "-n" => {
                o.max_new = val().parse().unwrap();
                o.max_new_set = true;
            }
            "--host" => o.host = val(),
            "--port" => o.port = val().parse().unwrap(),
            "--api-key" => o.api_key = Some(val()),
            "--temp" | "-t" => o.sampler.temperature = val().parse().unwrap(),
            "--top-k" => o.sampler.top_k = val().parse().unwrap(),
            "--top-p" => o.sampler.top_p = val().parse().unwrap(),
            "--seed" => o.sampler.seed = val().parse().unwrap(),
            "--greedy" => o.sampler.temperature = 0.0,
            "--effort" | "-e" => o.effort = val(),
            "--system" | "-s" => o.system = Some(val()),
            "--image" | "-i" => o
                .media
                .push(crate::media::part(crate::media::Kind::Image, &val())),
            "--image-tokens" => o.image_tokens = val().parse().unwrap(),
            "--video" | "-v" => o
                .media
                .push(crate::media::part(crate::media::Kind::Video, &val())),
            "--raw" => o.raw = true,
            "--hide-reasoning" => o.hide_reasoning = true,
            "--ctx" => o.ctx = val().parse().unwrap(),
            "--chat-memory" => o.chat_memory = Some(val().parse().unwrap()),
            "--no-stats" => o.stats = false,
            "--no-draft" => o.drafter = None,
            "--drafter" => o.drafter = Some(val()),
            "--exact-prefill" => unsafe { std::env::set_var("MG15_PREFILL", "f16") },
            "--gpu-only" => unsafe { std::env::set_var("MG15_NPU", "0") },
            "--npu" => unsafe { std::env::set_var("MG15_NPU", "1") },
            "--help" | "-h" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            x if x.starts_with('-') && x.len() > 1 => {
                eprintln!("unknown option {x}\n\n{HELP}");
                std::process::exit(2);
            }
            _ => o.positional.push(args[i].clone()),
        }
        i += 1;
    }
    o
}

const DIM: &str = "\x1b[2m";
const CYAN: &str = "\x1b[36m";
const RESET: &str = "\x1b[0m";

struct Printer {
    parser: OutputParser,
    dec: StreamDecoder,
    hide_reasoning: bool,
    raw: bool,
    thinking_shown: bool,
    out: std::io::Stdout,
}

impl Printer {
    fn on_token(&mut self, tok: &Tokenizer, id: u32) {
        let mut out = self.out.lock();
        if self.raw {
            let s = if id >= 200000 {
                String::from_utf8_lossy(&tok.token_bytes(id)).into_owned()
            } else {
                self.dec.push(tok, id)
            };
            let _ = write!(out, "{s}");
            let _ = out.flush();
            return;
        }
        let piece = if id >= 200000 {
            let mut s = self.dec.flush();
            s += &String::from_utf8_lossy(&tok.token_bytes(id));
            let flushed = s
                .strip_suffix(&*String::from_utf8_lossy(&tok.token_bytes(id)))
                .unwrap_or("")
                .to_string();
            if !flushed.is_empty() {
                self.emit(&mut out, &flushed);
            }
            String::from_utf8_lossy(&tok.token_bytes(id)).into_owned()
        } else {
            self.dec.push(tok, id)
        };
        if !piece.is_empty() {
            self.emit(&mut out, &piece);
        }
        let _ = out.flush();
    }
    fn emit(&mut self, out: &mut std::io::StdoutLock, piece: &str) {
        for ev in self.parser.feed(piece) {
            match ev {
                Event::Channel(c) => {
                    if c == "self" {
                        if !self.hide_reasoning {
                            let _ = write!(out, "{DIM}[thinking] ");
                        } else {
                            let _ = write!(out, "{DIM}thinking...{RESET}");
                            self.thinking_shown = true;
                        }
                    } else if self.thinking_shown {
                        let _ = write!(out, "\r\x1b[2K");
                        self.thinking_shown = false;
                        if c != "user" {
                            let _ = write!(out, "{CYAN}[{c}]{RESET} ");
                        }
                    } else if c != "user" {
                        let _ = write!(out, "{CYAN}[{c}]{RESET} ");
                    }
                }
                Event::Text(t) => {
                    if self.parser.channel == "self" && self.hide_reasoning {
                        continue;
                    }
                    let _ = write!(out, "{t}");
                }
                Event::EndMessage => {
                    if self.parser.channel == "self" {
                        if !self.hide_reasoning {
                            let _ = write!(out, "{RESET}\n\n");
                        }
                    } else {
                        let _ = writeln!(out);
                    }
                }
            }
        }
    }
}

fn print_stats(st: &crate::generate::Stats) {
    let spec = if st.draft_s > 0.0 {
        format!(
            " | speculative: {:.2} tok/pass, {}/{} drafts accepted, draft {:.2}s",
            st.gen_tokens as f64 / (st.forward_passes - 1).max(1) as f64,
            st.accepted,
            st.drafted,
            st.draft_s
        )
    } else {
        String::new()
    };
    eprintln!(
        "{DIM}[prompt {} tok ({} cached) prefill {:.2}s = {:.1} tok/s | generated {} tok in {:.2}s = {:.2} tok/s | gpu {:.2}s sample {:.3}s{spec}]{RESET}",
        st.prompt_tokens,
        st.reused_tokens,
        st.prefill_s,
        st.prefill_tps(),
        st.gen_tokens,
        st.decode_s,
        st.decode_tps(),
        st.decode_gpu_s,
        st.sample_s
    );
}

pub const STOP: [u32; 2] = [200008, 200001];

pub fn load(o: &Opts) -> (Tokenizer, Engine) {
    for (f, what) in [(&o.model, "model"), (&o.tokenizer, "tokenizer")] {
        if !std::path::Path::new(f).exists() {
            eprintln!(
                "mg15: {what} file {f} not found.\nPass an existing file with --model/--tokenizer, or leave them out to have it set up."
            );
            std::process::exit(1);
        }
    }
    if !["low", "medium", "high", "xhigh"].contains(&o.effort.as_str()) {
        eprintln!("mg15: --effort must be low, medium, high or xhigh");
        std::process::exit(2);
    }
    let tok = Tokenizer::load(&o.tokenizer).unwrap_or_else(|e| panic!("{e}"));
    let mut eng = Engine::load(&o.model, o.ctx);
    eng.image_tokens = o.image_tokens.clamp(1, crate::vision::IMAGE_MAX_TOKENS);
    if let Some(d) = &o.drafter {
        if std::path::Path::new(d).exists() {
            eng.load_drafter(d);
        } else if *d != crate::setup::drafter() {
            eprintln!("mg15: drafter file {d} not found");
            std::process::exit(1);
        }
    }
    let t0 = std::time::Instant::now();
    eng.forward(&[200000; 32], 0, 1);
    eng.forward(&[200000], 0, 1);
    if eng.draft.is_some() {
        let (rows, path) = if eng.npu {
            (crate::dflash::BLOCK, crate::engine::Path::Gemm)
        } else {
            (
                if eng.pipes.mvh.is_empty() {
                    4
                } else {
                    crate::engine::MV_MAX_B
                },
                crate::engine::Path::Matvec,
            )
        };
        eng.draft_block(200000, 1, rows - 1, None);
        eng.forward_pass(&vec![200000; rows], 0, rows, path);
    }
    eprintln!("[mg15] GPU warm-up {:.2}s", t0.elapsed().as_secs_f64());
    (tok, eng)
}

pub fn run(args: &[String], interactive: bool) {
    let mut o = parse_opts(args);
    crate::setup::ensure(&mut o);
    let o = o;
    unsafe {
        signal(2, on_sigint);
    }
    let (tok, mut eng) = load(&o);
    let mut sampler = Sampler::new(o.sampler);
    let stop = STOP;
    let mut session = Session::new();
    let date = chat::today();
    let mut history: Vec<Message> = vec![];
    if let Some(s) = &o.system {
        history.push(Message {
            role: "system".into(),
            content: s.clone(),
            media: vec![],
        });
    }

    let one_turn = |eng: &mut Engine,
                    session: &mut Session,
                    sampler: &mut Sampler,
                    history: &mut Vec<Message>,
                    user: &str,
                    media: Vec<crate::json::Json>| {
        let budget = o.ctx.saturating_sub(o.max_new.min(o.ctx / 2)).max(16);
        let prompt = if o.raw {
            if !media.is_empty() {
                eprintln!("{DIM}(--raw has no chat template: attachments ignored){RESET}");
            }
            let mut p = tok.encode(user, true, true);
            if p.len() > budget {
                eprintln!(
                    "{DIM}(prompt of {} tokens truncated to its last {budget}){RESET}",
                    p.len()
                );
                let cut = p.len() - budget;
                p.drain(1..=cut);
            }
            p
        } else {
            history.push(Message {
                role: "user".into(),
                content: user.to_string(),
                media,
            });
            loop {
                let rendered = chat::render(history, &o.effort, Some(&date));
                let p = match eng.prompt_tokens(&tok, &rendered, true) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("mg15: {e}");
                        history.pop();
                        return;
                    }
                };
                let first = history.iter().position(|m| m.role != "system").unwrap();
                if p.len() <= budget || history.len() - first <= 1 {
                    if p.len() > budget {
                        eprintln!(
                            "{DIM}(message too long for --ctx {}: {} tokens){RESET}",
                            o.ctx,
                            p.len()
                        );
                        history.pop();
                        return;
                    }
                    break p;
                }
                history.remove(first);
                if history
                    .get(first)
                    .map(|m| m.role == "assistant")
                    .unwrap_or(false)
                {
                    history.remove(first);
                }
                eprintln!("{DIM}(context full: dropped the oldest turn){RESET}");
            }
        };
        let mut pr = Printer {
            parser: OutputParser::new(),
            dec: StreamDecoder::new(),
            hide_reasoning: o.hide_reasoning,
            raw: o.raw,
            thinking_shown: false,
            out: std::io::stdout(),
        };
        INTERRUPTED.store(false, Ordering::SeqCst);
        GENERATING.store(true, Ordering::SeqCst);
        let st = session.generate(eng, &prompt, sampler, o.max_new, &stop, |id| {
            pr.on_token(&tok, id);
            !INTERRUPTED.load(Ordering::SeqCst)
        });
        GENERATING.store(false, Ordering::SeqCst);
        if pr.thinking_shown {
            print!("\r\x1b[2K");
        }
        if st.gen_tokens >= o.max_new && !INTERRUPTED.load(Ordering::SeqCst) {
            println!("{RESET}");
            eprintln!("{DIM}(stopped at --max-tokens {}){RESET}", o.max_new);
        }
        if INTERRUPTED.load(Ordering::SeqCst) {
            println!("{RESET}");
            eprintln!("{DIM}(interrupted){RESET}");
        }
        if !o.raw {
            history.push(Message {
                role: "assistant".into(),
                content: pr.parser.answer.trim().to_string(),
                media: vec![],
            });
        } else {
            println!();
        }
        if o.stats {
            print_stats(&st);
        }
    };

    if !interactive {
        let prompt = o.positional.join(" ");
        let prompt = if prompt.is_empty() {
            let mut s = String::new();
            std::io::stdin().lock().read_line(&mut s).unwrap();
            s
        } else {
            prompt
        };
        one_turn(
            &mut eng,
            &mut session,
            &mut sampler,
            &mut history,
            &prompt,
            o.media.clone(),
        );
        return;
    }
    eprintln!(
        "{DIM}Muse Glimmer 1.5 30B ({}) | effort={} temp={} top_k={} top_p={} | /image <file>, /video <file> attach, /reset clears, /quit exits{RESET}",
        o.model, o.effort, o.sampler.temperature, o.sampler.top_k, o.sampler.top_p
    );
    let stdin = std::io::stdin();
    let mut pending = o.media.clone();
    loop {
        eprint!("\n{CYAN}> {RESET}");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap() == 0 {
            break;
        }
        let line = line.trim_end_matches('\n').to_string();
        match line.trim() {
            "" => continue,
            "/quit" | "/exit" => break,
            "/reset" => {
                history.retain(|m| m.role == "system");
                pending.clear();
                eprintln!("{DIM}(conversation cleared){RESET}");
                continue;
            }
            cmd if cmd.starts_with("/image") || cmd.starts_with("/video") => {
                let kind = if cmd.starts_with("/image") {
                    crate::media::Kind::Image
                } else {
                    crate::media::Kind::Video
                };
                let rest = cmd[6..].trim();
                let (target, text) = crate::media::split_locator(rest);
                if target.is_empty() {
                    eprintln!("{DIM}(usage: {} <file or URL> [message]){RESET}", &cmd[..6]);
                    continue;
                }
                if !crate::media::is_remote(&target)
                    && !std::path::Path::new(&crate::media::local_path(&target)).is_file()
                {
                    eprintln!("{DIM}(no such file: {target}){RESET}");
                    continue;
                }
                pending.push(crate::media::part(kind, &target));
                if text.is_empty() {
                    eprintln!("{DIM}(attached: it goes with your next message){RESET}");
                    continue;
                }
                one_turn(
                    &mut eng,
                    &mut session,
                    &mut sampler,
                    &mut history,
                    &text,
                    std::mem::take(&mut pending),
                );
                continue;
            }
            _ => {}
        }
        one_turn(
            &mut eng,
            &mut session,
            &mut sampler,
            &mut history,
            &line,
            std::mem::take(&mut pending),
        );
    }
}
