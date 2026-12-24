use crate::config::Config;
use crate::metal::*;
use crate::modelfile::ModelFile;
use std::rc::Rc;
use std::time::Instant;

pub const SHADERS: &str = include_str!("shaders/kernels.metal");
pub const NPU_SHADERS: &str = include_str!("shaders/npu.metal");
pub const NPU_OWN_SHADERS: &str = include_str!("shaders/npu_own.metal");
const APPLE10: i64 = 1010;

pub const MAX_T: usize = 512;
pub const MV_MAX_B: usize = 8;
pub const MAX_LOGITS: usize = 32;

#[derive(Clone, Copy)]
pub struct Lin {
    pub q: usize,
    pub s: usize,
    pub n: usize,
    pub k: usize,
    pub src: u8,
}

pub struct LayerW {
    pub in_norm: usize,
    pub qkvg: Lin,
    pub o: Lin,
    pub post_attn_norm: usize,
    pub pre_ff_norm: usize,
    pub gu: Lin,
    pub down: Lin,
    pub post_ff_norm: usize,
    pub abl_attn: usize,
    pub abl_mlp: usize,
    pub s_attn: f32,
    pub s_mlp: f32,
    pub rope: bool,
    pub kv_cap: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MvArgs {
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) b: u32,
    pub(crate) ldx: u32,
    pub(crate) ldy: u32,
    pub(crate) aux: u32,
    pub(crate) f0: f32,
    pub(crate) f1: f32,
}
#[repr(C)]
pub(crate) struct EmbArgs {
    pub(crate) h: u32,
    pub(crate) eps: f32,
}
#[repr(C)]
pub(crate) struct NormArgs {
    pub(crate) h: u32,
    pub(crate) eps: f32,
}
#[repr(C)]
pub(crate) struct ResArgs {
    pub(crate) h: u32,
    pub(crate) s: f32,
    pub(crate) eps_post: f32,
    pub(crate) eps_next: f32,
}
#[repr(C)]
pub(crate) struct QkvArgs {
    pub(crate) heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) qkvg_ld: u32,
    pub(crate) pos0: u32,
    pub(crate) cap: u32,
    pub(crate) rope: u32,
    pub(crate) eps: f32,
    pub(crate) qscale: f32,
    pub(crate) has_w: u32,
    pub(crate) qh_rows: u32,
}
#[repr(C)]
pub(crate) struct AmArgs {
    pub(crate) rows: u32,
    pub(crate) rows_pad: u32,
    pub(crate) cols: u32,
    pub(crate) ncols: u32,
    pub(crate) sbase: u32,
    pub(crate) cap: u32,
    pub(crate) pos0: u32,
    pub(crate) window: u32,
    pub(crate) heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) nsplit: u32,
    pub(crate) split: u32,
    pub(crate) scale: f32,
    pub(crate) skip: u32,
}
#[repr(C)]
pub(crate) struct AttnArgs {
    pub(crate) heads: u32,
    pub(crate) kv_heads: u32,
    pub(crate) pos0: u32,
    pub(crate) cap: u32,
    pub(crate) window: u32,
    pub(crate) chunk: u32,
    pub(crate) nsplit: u32,
    pub(crate) scale: f32,
    pub(crate) qkvg_ld: u32,
    pub(crate) gate_off: u32,
    pub(crate) kv_end: u32,
}
#[repr(C)]
pub(crate) struct QuantArgs {
    pub(crate) k: u32,
    pub(crate) ldx: u32,
}
#[repr(C)]
pub(crate) struct GemmArgs {
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) t: u32,
    pub(crate) ldy: u32,
    pub(crate) epi: u32,
    pub(crate) f0: f32,
    pub(crate) f1: f32,
    pub(crate) gps: u32,
}

pub(crate) struct Pipes {
    pub(crate) mv: Vec<(usize, [Pipeline; 3], [usize; 3])>,
    pub(crate) mvh: Vec<(usize, [Pipeline; 3], usize)>,
    pub(crate) embed: Pipeline,
    pub(crate) rmsnorm: Pipeline,
    pub(crate) residual: Pipeline,
    pub(crate) residual_q: Pipeline,
    pub(crate) quant_swiglu_hin: Pipeline,
    pub(crate) qkv: Pipeline,
    pub(crate) attn: Pipeline,
    pub(crate) combine: Pipeline,
    pub(crate) quant: Pipeline,
    pub(crate) quant_swiglu: Pipeline,
    pub(crate) quant_h: Pipeline,
    pub(crate) quant_swiglu_h: Pipeline,
    pub(crate) gemm2: Vec<(usize, usize, usize, Pipeline, Pipeline)>,
    pub(crate) gemm_sg: [(usize, usize, Pipeline); 6],
    pub(crate) gemm_rg: [(usize, usize, Pipeline); 4],
    pub(crate) attn_gqa16: Pipeline,
    pub(crate) gemm_reduce: Pipeline,
    pub(crate) copy_rows: Pipeline,
    pub(crate) dense: Pipeline,
    pub(crate) dconv: Pipeline,
    pub(crate) add_rows: Pipeline,
    pub(crate) argmax: Pipeline,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Path {
    Matvec,
    Gemm,
}

pub struct Engine {
    pub cfg: Config,
    pub dev: Device,
    pub w: Buffer,
    pub layers: Vec<LayerW>,
    pub(crate) embed: Lin,
    pub(crate) lm: Lin,
    pub(crate) final_norm: usize,
    pub(crate) pipes: Pipes,
    pub(crate) kc: Vec<Buffer>,
    pub(crate) vc: Vec<Buffer>,
    pub max_ctx: usize,
    pub(crate) x: Buffer,
    pub(crate) xn: Buffer,
    pub(crate) qkvg: Buffer,
    pub(crate) q: Buffer,
    pub(crate) part: Buffer,
    pub(crate) att: Buffer,
    pub(crate) y: Buffer,
    pub(crate) ff: Buffer,
    pub(crate) xq: Buffer,
    pub(crate) xsc: Buffer,
    pub(crate) xgs: Buffer,
    pub(crate) splitk: Buffer,
    pub splitk_target_tgs: usize,
    pub logits: Buffer,
    pub(crate) toks: Buffer,
    pub(crate) inv_freq: Buffer,
    pub(crate) max_split: usize,
    pub nsg: usize,
    pub gemm_min_t: usize,
    pub gemm2_tile: Option<(usize, usize, usize)>,
    pub attn_gqa: bool,
    pub attn_tgs: usize,
    pub attn_bdiv: bool,
    pub rg_rows: usize,
    pub dblock: Option<usize>,
    pub dprof: bool,
    pub kv_high: usize,
    ring_base: usize,
    snaps: Vec<Rc<Snap>>,
    pub pre8: Option<[Pipeline; 3]>,
    pub prefill_i8: bool,
    pub prefill_attn: bool,
    pub attn_mm: Option<Pipeline>,
    pub(crate) qh: Buffer,
    pub act_f16: bool,
    pub npu: bool,
    pub capture_layers: Vec<usize>,
    pub opt: u32,
    pub captured: Buffer,
    pub want_argmax: bool,
    pub(crate) argmax_out: Buffer,
    pub dw: Option<Buffer>,
    pub draft: Option<crate::dflash::Drafter>,
    pub last_gpu_ms: f64,
    pub profile: Option<Vec<(&'static str, f64, usize)>>,
    pub seen: crate::vision::Store,
    pub vision: Option<crate::vision::Vision>,
    pub image_tokens: usize,
    seen_runs: Vec<(usize, usize, usize, usize)>,
}

const ATT_CHUNK: usize = 1024;
const SPLITK_BYTES: usize = 64 << 20;
pub const GEMM2_TILES: [(usize, usize, usize, usize); 10] = [
    (16, 64, 4, 8),
    (16, 64, 8, 8),
    (16, 128, 4, 16),
    (16, 128, 8, 8),
    (32, 64, 4, 16),
    (32, 128, 4, 32),
    (32, 128, 8, 16),
    (64, 64, 4, 32),
    (64, 128, 4, 64),
    (64, 128, 8, 32),
];
const WIDE_ROWS: usize = 16384;
const ROLLBACK: usize = 3584;
const MAX_SNAPS: usize = 2;
const KEPT_ROWS: usize = 1024;

pub(crate) struct Ring<'a> {
    pub(crate) buf: &'a Buffer,
    pub(crate) heads: usize,
    pub(crate) cap: usize,
    pub(crate) dim: usize,
    pub(crate) window: usize,
}

impl Ring<'_> {
    fn words(&self, pos: usize) -> usize {
        self.heads * pos.min(self.window) * self.dim
    }

    fn runs(&self, pos: usize) -> Vec<(usize, usize)> {
        let mut runs = vec![];
        for h in 0..self.heads {
            let mut p = pos - pos.min(self.window);
            while p < pos {
                let slot = p % self.cap;
                let n = (pos - p).min(self.cap - slot);
                runs.push(((h * self.cap + slot) * self.dim, n * self.dim));
                p += n;
            }
        }
        runs
    }

    fn save(&self, pos: usize, out: &mut [u16]) {
        let ring = self.buf.as_slice::<u16>();
        let mut at = 0;
        for (from, n) in self.runs(pos) {
            out[at..at + n].copy_from_slice(&ring[from..from + n]);
            at += n;
        }
    }

    fn load(&self, pos: usize, saved: &[u16]) {
        let ring = self.buf.as_mut_slice::<u16>();
        let mut at = 0;
        for (to, n) in self.runs(pos) {
            ring[to..to + n].copy_from_slice(&saved[at..at + n]);
            at += n;
        }
    }
}

pub(crate) struct Snap {
    pos: usize,
    data: Vec<u16>,
    base: bool,
}

#[derive(Default)]
pub struct Kept {
    blocks: Vec<Rc<Vec<u16>>>,
    snaps: Vec<Rc<Snap>>,
}

impl Kept {
    pub fn len(&self) -> usize {
        self.at(usize::MAX)
    }

    pub fn at(&self, common: usize) -> usize {
        self.snaps
            .iter()
            .map(|s| s.pos)
            .filter(|&p| p <= common)
            .max()
            .unwrap_or(0)
    }

    pub fn bytes(&self) -> f64 {
        let blocks = self
            .blocks
            .iter()
            .map(|b| (b.len() * 2) as f64 / Rc::strong_count(b) as f64);
        let snaps = self
            .snaps
            .iter()
            .map(|s| (s.data.len() * 2) as f64 / Rc::strong_count(s) as f64);
        blocks.chain(snaps).sum()
    }

    pub fn fork(&self, shared: usize) -> Kept {
        Kept {
            blocks: self.blocks[..(shared / KEPT_ROWS).min(self.blocks.len())].to_vec(),
            snaps: self
                .snaps
                .iter()
                .filter(|s| s.base && s.pos <= shared)
                .cloned()
                .collect(),
        }
    }
}
const ATT_COLS: usize = 1024;
const ATT_ROWS: usize = 32;
const ATT_KEYS: usize = 128;
pub const PRE8_MIN_T: usize = 17;

pub(crate) struct Rec<'a> {
    pub(crate) dev: &'a Device,
    pub(crate) shared: Option<(CommandBuffer, Encoder)>,
    pub(crate) profile: Option<&'a mut Vec<(&'static str, f64, usize)>>,
    pub(crate) gpu_s: f64,
}
impl<'a> Rec<'a> {
    pub(crate) fn op(&mut self, name: &'static str, f: impl FnOnce(&Encoder)) {
        match &mut self.profile {
            None => f(&self.shared.as_ref().unwrap().1),
            Some(p) => {
                let cb = self.dev.command_buffer();
                let e = cb.encoder();
                f(&e);
                e.end();
                cb.commit();
                cb.wait();
                let t = cb.gpu_time();
                self.gpu_s += t;
                match p.iter_mut().find(|x| x.0 == name) {
                    Some(x) => {
                        x.1 += t;
                        x.2 += 1;
                    }
                    None => p.push((name, t, 1)),
                }
            }
        }
    }
    pub(crate) fn finish(self) -> f64 {
        if let Some((cb, e)) = self.shared {
            e.end();
            cb.commit();
            cb.wait();
            return cb.gpu_time();
        }
        self.gpu_s
    }
}

impl Engine {
    pub fn load(path: &str, max_ctx: usize) -> Engine {
        let t0 = Instant::now();
        let mf = ModelFile::open(path).unwrap_or_else(|e| panic!("{e}"));
        let cfg = Config::from_json(&mf.config);
        let dev = Device::new();
        let w = dev.buffer(mf.data_bytes as usize);
        mf.read_data_into(w.as_mut_slice::<u8>());
        let load_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "[mg15] loaded {:.2} GB of weights in {:.2}s ({:.1} GB/s)",
            mf.data_bytes as f64 / 1e9,
            load_s,
            mf.data_bytes as f64 / 1e9 / load_s
        );
        let off = |n: &str| mf.entry(n).offset as usize;
        let lin = |n: &str| {
            let e = mf.entry(&format!("{n}.q"));
            Lin {
                q: e.offset as usize,
                s: off(&format!("{n}.s")),
                n: e.shape[0],
                k: e.shape[1],
                src: 0,
            }
        };
        assert_eq!(
            mf.meta.get("layout").and_then(|l| l.as_str()),
            Some("s4t128"),
            "old .glim layout: re-run `mg15 convert`"
        );
        let abl = mf.meta.at("abl_s").as_arr();
        let window = cfg.sliding_window;
        let layers: Vec<LayerW> = (0..cfg.layers)
            .map(|l| LayerW {
                in_norm: off(&format!("l{l}.in_norm")),
                qkvg: lin(&format!("l{l}.qkvg")),
                o: lin(&format!("l{l}.o")),
                post_attn_norm: off(&format!("l{l}.post_attn_norm")),
                pre_ff_norm: off(&format!("l{l}.pre_ff_norm")),
                gu: lin(&format!("l{l}.gu")),
                down: lin(&format!("l{l}.down")),
                post_ff_norm: off(&format!("l{l}.post_ff_norm")),
                abl_attn: off(&format!("l{l}.abl_attn")),
                abl_mlp: off(&format!("l{l}.abl_mlp")),
                s_attn: abl[l].as_arr()[0].as_f64().unwrap() as f32,
                s_mlp: abl[l].as_arr()[1].as_f64().unwrap() as f32,
                rope: cfg.layer_rope[l],
                kv_cap: if cfg.layer_rope[l] {
                    (window + MAX_T + ROLLBACK).min(max_ctx)
                } else {
                    max_ctx
                },
            })
            .collect();
        let lib = dev.library(SHADERS);
        let p = |n: &str| dev.pipeline(&lib, n);
        let auto = std::env::var("MG15_NPU").is_err();
        let npu_mode = std::env::var("MG15_NPU").unwrap_or_else(|_| "2".into());
        let npu_own = npu_mode == "2";
        let npu_lib = if auto {
            let lib = if dev.supports_family(APPLE10) {
                dev.try_library(NPU_OWN_SHADERS).ok()
            } else {
                None
            };
            if lib.is_none() {
                eprintln!(
                    "[mg15] {} has no M5 neural accelerators (or macOS is older than 26): GPU-only path",
                    dev.name()
                );
            }
            lib
        } else if npu_mode == "1" || npu_mode == "2" {
            Some(dev.library(if npu_own {
                NPU_OWN_SHADERS
            } else {
                NPU_SHADERS
            }))
        } else {
            None
        };
        let npu = npu_lib.is_some();
        let r1: Vec<usize> = std::env::var("MG15_MVR")
            .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
            .unwrap_or(vec![8, 4, 8]);
        let variants = [
            (1usize, [r1[0], r1[1], r1[2]]),
            (2, [8, 4, 8]),
            (4, [4, 4, 4]),
            (8, [4, 4, 4]),
        ];
        let mv = variants
            .iter()
            .map(|&(b, r)| {
                (
                    b,
                    [
                        p(&format!("mv_q4_r{}_b{}_e0", r[0], b)),
                        p(&format!("mv_q4_r{}_b{}_e1", r[1], b)),
                        p(&format!("mv_q4_r{}_b{}_e2", r[2], b)),
                    ],
                    r,
                )
            })
            .collect();
        let mvh_r: usize = std::env::var("MG15_MVH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let mvh = if mvh_r == 0 {
            vec![]
        } else {
            [2usize, 4, 8]
                .iter()
                .map(|&b| {
                    (
                        b,
                        [0, 1, 2].map(|e| p(&format!("mv_h_r{mvh_r}_b{b}_e{e}"))),
                        mvh_r,
                    )
                })
                .collect()
        };
        let pipes = Pipes {
            mv,
            mvh,
            embed: p("embed_q4"),
            rmsnorm: p("rmsnorm"),
            residual: p("residual_norm"),
            residual_q: p("residual_norm_q8"),
            quant_swiglu_hin: p("quant_swiglu_i8_h"),
            qkv: p("qkv_prep"),
            attn: p("attn_decode"),
            combine: p("attn_combine"),
            quant: p("quant_i8"),
            quant_swiglu: p("quant_swiglu_i8"),
            quant_h: p("quant_f16"),
            quant_swiglu_h: p("quant_swiglu_f16"),
            gemm2: match &npu_lib {
                Some(nl) => GEMM2_TILES
                    .iter()
                    .map(|&(t, r, sg, _)| {
                        let q = |n: &str| dev.pipeline(nl, n);
                        if npu_own {
                            (
                                t,
                                r,
                                sg,
                                q(&format!("gemm6_t{t}_r{r}_s{sg}")),
                                q(&format!("gemm6_t{t}_r{r}_s{sg}")),
                            )
                        } else {
                            (
                                t,
                                r,
                                sg,
                                q(&format!("gemm2_t{t}_r{r}_s{sg}")),
                                q(&format!("gemm2_t{t}_r{r}_s{sg}_h")),
                            )
                        }
                    })
                    .collect(),
                None => vec![],
            },
            attn_gqa16: p("attn_gqa16"),
            gemm_rg: [(8, 2), (8, 4), (16, 2), (16, 4)]
                .map(|(t, r)| (t, r * 32, p(&format!("gemm_rg_t{t}_b{r}")))),
            gemm_sg: [(8, 64), (16, 64), (32, 64), (8, 128), (16, 128), (32, 128)]
                .map(|(t, r)| (t, r, p(&format!("gemm_sg_t{t}_r{r}")))),
            gemm_reduce: p("gemm_reduce"),
            copy_rows: p("copy_rows"),
            dense: p("dense_f16"),
            dconv: p("dconv"),
            add_rows: p("add_rows"),
            argmax: p("argmax_rows"),
        };
        let d = cfg.head_dim;
        let mut kc = vec![];
        let mut vc = vec![];
        for l in &layers {
            kc.push(dev.buffer(cfg.kv_heads * l.kv_cap * d * 2));
            vc.push(dev.buffer(cfg.kv_heads * l.kv_cap * d * 2));
        }
        let h = cfg.hidden;
        let t = MAX_T;
        let max_split = max_ctx.div_ceil(ATT_CHUNK);
        let inv_freq = dev.buffer(d / 2 * 4);
        {
            let f = inv_freq.as_mut_slice::<f32>();
            for i in 0..d / 2 {
                f[i] = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / d as f32);
            }
        }
        let pre8 = match &npu_lib {
            Some(nl) if npu_own && std::env::var("MG15_PREFILL").as_deref() != Ok("f16") => {
                let check = dev.pipeline(nl, "gemm8_check");
                let out = dev.buffer(32 * 4);
                let cb = dev.command_buffer();
                let e = cb.encoder();
                e.set_pipeline(&check);
                e.set_buffer(0, &out, 0);
                e.dispatch(size3(1, 1, 1), size3(32, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
                out.as_slice::<u32>()[..32]
                    .iter()
                    .all(|&v| v == 1)
                    .then(|| {
                        [
                            dev.pipeline(nl, "gemm8_s4"),
                            dev.pipeline(nl, "gemm8_s4_h"),
                            dev.pipeline(nl, "gemm8_s4_p"),
                        ]
                    })
            }
            _ => None,
        };
        let attn_mm = match &npu_lib {
            Some(nl) if npu_own && std::env::var("MG15_ATTN_MM").as_deref() != Ok("0") => {
                Some(dev.pipeline(nl, "attn_f"))
            }
            _ => None,
        };
        let am_rows = (MAX_T * cfg.heads / cfg.kv_heads).next_multiple_of(ATT_ROWS);
        let qh = dev.buffer(cfg.kv_heads * am_rows * d * 2);
        let e = Engine {
            embed: lin("embed"),
            lm: lin("lm_head"),
            final_norm: off("final_norm"),
            x: dev.buffer(t * h * 4),
            xn: dev.buffer(t * h * 4),
            qkvg: dev.buffer(t * cfg.qkvg_rows() * 4),
            q: dev.buffer(t * cfg.q_dim() * 4),
            part: dev.buffer(t * cfg.heads * (max_split + 1) * (d + 2) * 4),
            att: dev.buffer(t * cfg.q_dim() * 4),
            y: dev.buffer(t * h * 4),
            ff: dev.buffer(t * 2 * cfg.inter * 4),
            xq: dev.buffer(t * cfg.inter.max(5 * cfg.hidden) * 2),
            captured: dev.buffer(t * 5 * cfg.hidden * 4),
            argmax_out: dev.buffer(MAX_LOGITS * 4),
            xsc: dev.buffer((t + 64) * 4),
            xgs: dev.buffer((t + 64) * (cfg.inter.max(5 * cfg.hidden) / 256) * 4),
            splitk: dev.buffer(SPLITK_BYTES),
            splitk_target_tgs: std::env::var("MG15_SPLITK")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(640),
            logits: dev.buffer(MAX_LOGITS * cfg.vocab * 4),
            toks: dev.buffer(t * 4),
            inv_freq,
            kc,
            vc,
            max_ctx,
            max_split,
            pipes,
            layers,
            w,
            cfg,
            dev,
            nsg: std::env::var("MG15_NSG")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2),
            gemm_min_t: 2,
            capture_layers: vec![],
            opt: std::env::var("MG15_OPT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(31),
            want_argmax: false,
            dw: None,
            draft: None,
            act_f16: !npu
                || std::env::var("MG15_NPU").map(|v| v != "1").unwrap_or(true)
                || std::env::var("MG15_ACT").as_deref() != Ok("i8"),
            npu,
            gemm2_tile: std::env::var("MG15_TILE").ok().map(|v| {
                let mut it = v.split('x').map(|x| x.parse().unwrap());
                (
                    it.next().unwrap(),
                    it.next().unwrap(),
                    it.next().unwrap_or(4),
                )
            }),
            attn_gqa: std::env::var("MG15_ATTN").as_deref() != Ok("0"),
            attn_tgs: std::env::var("MG15_ATTN_TGS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(40),
            attn_bdiv: std::env::var("MG15_ATTN_BDIV").as_deref() != Ok("0"),
            rg_rows: std::env::var("MG15_RG")
                .map(|v| v.parse::<usize>().unwrap_or(0))
                .unwrap_or(128),
            dblock: std::env::var("MG15_DBLOCK")
                .ok()
                .and_then(|x| x.parse::<usize>().ok()),
            dprof: std::env::var("MG15_DPROF").is_ok(),
            kv_high: 0,
            ring_base: 0,
            snaps: vec![],
            prefill_i8: pre8.is_some(),
            prefill_attn: attn_mm.is_some(),
            pre8,
            attn_mm,
            qh,
            last_gpu_ms: 0.0,
            profile: None,
            seen: Default::default(),
            vision: None,
            image_tokens: crate::vision::IMAGE_MAX_TOKENS,
            seen_runs: vec![],
        };
        eprintln!("[mg15] ready in {:.2}s", t0.elapsed().as_secs_f64());
        e
    }

    pub(crate) fn mv(
        &self,
        e: &Encoder,
        lin: &Lin,
        x: &Buffer,
        x_off: usize,
        ldx: usize,
        y: &Buffer,
        ldy: usize,
        b: usize,
        epi: usize,
    ) {
        if b >= 2 && !self.pipes.mvh.is_empty() {
            let vi = self
                .pipes
                .mvh
                .iter()
                .position(|(mb, _, _)| *mb >= b)
                .expect("batch too large for matvec");
            let (_, pipes, r) = &self.pipes.mvh[vi];
            let n_out = if epi == 1 { lin.n / 2 } else { lin.n };
            let args = MvArgs {
                n: lin.n as u32,
                k: lin.k as u32,
                b: b as u32,
                ldx: ldx as u32,
                ldy: ldy as u32,
                aux: (lin.n / 2) as u32,
                f0: self.cfg.output_multiplier,
                f1: self.cfg.softcap,
            };
            self.quant_h(e, x, x_off, ldx, lin.k, b);
            e.set_pipeline(&pipes[epi]);
            e.set_buffer(0, self.wbuf(lin), lin.q);
            e.set_buffer(1, self.wbuf(lin), lin.s);
            e.set_buffer(2, &self.xq, 0);
            e.set_buffer(3, y, 0);
            e.set_bytes(4, &args);
            e.set_buffer(5, &self.xsc, 0);
            e.set_buffer(6, &self.xgs, 0);
            let rows_per_tg = self.nsg * r;
            e.dispatch(
                size3(n_out.div_ceil(rows_per_tg), 1, 1),
                size3(32 * self.nsg, 1, 1),
            );
            return;
        }
        let vi = self
            .pipes
            .mv
            .iter()
            .position(|(mb, _, _)| *mb >= b)
            .expect("batch too large for matvec");
        let pipe = &self.pipes.mv[vi].1[epi];
        let r = self.pipes.mv[vi].2[epi];
        let n_out = if epi == 1 { lin.n / 2 } else { lin.n };
        let args = MvArgs {
            n: lin.n as u32,
            k: lin.k as u32,
            b: b as u32,
            ldx: ldx as u32,
            ldy: ldy as u32,
            aux: (lin.n / 2) as u32,
            f0: self.cfg.output_multiplier,
            f1: self.cfg.softcap,
        };
        e.set_pipeline(pipe);
        e.set_buffer(0, self.wbuf(lin), lin.q);
        e.set_buffer(1, self.wbuf(lin), lin.s);
        e.set_buffer(2, x, x_off);
        e.set_buffer(3, y, 0);
        e.set_bytes(4, &args);
        let rows_per_tg = self.nsg * r;
        e.dispatch(
            size3(n_out.div_ceil(rows_per_tg), 1, 1),
            size3(32 * self.nsg, 1, 1),
        );
    }

    pub(crate) fn quant_h(
        &self,
        e: &Encoder,
        x: &Buffer,
        x_off: usize,
        ldx: usize,
        k: usize,
        t: usize,
    ) {
        e.set_pipeline(&self.pipes.quant_h);
        e.set_buffer(0, x, x_off);
        e.set_buffer(1, &self.xq, 0);
        e.set_buffer(2, &self.xsc, 0);
        e.set_buffer(3, &self.xgs, 0);
        e.set_bytes(
            4,
            &QuantArgs {
                k: k as u32,
                ldx: ldx as u32,
            },
        );
        e.dispatch(size3(t, 1, 1), size3(1024, 1, 1));
    }

    pub fn act_i8(&self, t: usize) -> bool {
        !self.act_f16 || (self.prefill_i8 && self.pre8.is_some() && t >= PRE8_MIN_T)
    }

    pub(crate) fn quant_swiglu(&self, e: &Encoder, t: usize, half: bool) {
        let inter = self.cfg.inter;
        if !half {
            return self.quant(e, &self.ff, 0, 2 * inter, inter, t, true);
        }
        e.set_pipeline(&self.pipes.quant_swiglu_hin);
        e.set_buffer(0, &self.ff, 0);
        e.set_buffer(1, &self.xq, 0);
        e.set_buffer(2, &self.xsc, 0);
        e.set_buffer(3, &self.xgs, 0);
        e.set_bytes(
            4,
            &QuantArgs {
                k: inter as u32,
                ldx: 2 * inter as u32,
            },
        );
        e.dispatch(size3(t, 1, 1), size3(1024, 1, 1));
    }

    pub(crate) fn quant(
        &self,
        e: &Encoder,
        x: &Buffer,
        x_off: usize,
        ldx: usize,
        k: usize,
        t: usize,
        swiglu: bool,
    ) {
        e.set_pipeline(match (!self.act_i8(t), swiglu) {
            (false, false) => &self.pipes.quant,
            (false, true) => &self.pipes.quant_swiglu,
            (true, false) => &self.pipes.quant_h,
            (true, true) => &self.pipes.quant_swiglu_h,
        });
        e.set_buffer(0, x, x_off);
        e.set_buffer(1, &self.xq, 0);
        e.set_buffer(2, &self.xsc, 0);
        e.set_buffer(3, &self.xgs, 0);
        e.set_bytes(
            4,
            &QuantArgs {
                k: k as u32,
                ldx: ldx as u32,
            },
        );
        e.dispatch(size3(t, 1, 1), size3(1024, 1, 1));
    }

    fn split_plan(&self, lin: &Lin, t: usize, nt: usize, mt: usize) -> (usize, usize) {
        let groups = lin.k / 256;
        let base_tgs = t.div_ceil(nt) * lin.n.div_ceil(mt);
        let mut splits = 1;
        if self.splitk_target_tgs > 0 && base_tgs < self.splitk_target_tgs {
            splits = self
                .splitk_target_tgs
                .div_ceil(base_tgs)
                .min(groups / 2)
                .max(1);
            while splits > 1 && splits * t * lin.n * 4 > SPLITK_BYTES {
                splits -= 1;
            }
        }
        let gps = groups.div_ceil(splits);
        (groups.div_ceil(gps), gps)
    }

    fn pre8_on(&self, t: usize) -> bool {
        self.pre8.is_some() && self.act_f16 && self.prefill_i8 && t >= PRE8_MIN_T
    }

    fn half_out(&self, lin: &Lin, t: usize) -> bool {
        self.opt & 1 != 0
            && self.pre8_on(t)
            && lin.n.is_multiple_of(64)
            && self.split_plan(lin, t, 64, 64).0 == 1
    }

    pub(crate) fn gemm(&self, e: &Encoder, lin: &Lin, y: &Buffer, ldy: usize, t: usize, epi: u32) {
        let rg = self.rg_rows;
        let (pipe, nt, mt, sg) = if let (Some(p), true) = (&self.pre8, self.pre8_on(t)) {
            let plain = epi == 0
                && self.opt & 16 != 0
                && lin.n.is_multiple_of(64)
                && self.split_plan(lin, t, 64, 64).0 == 1;
            (
                &p[if epi == 3 {
                    1
                } else if plain {
                    2
                } else {
                    0
                }],
                64,
                64,
                4,
            )
        } else if !self.npu && t <= 16 && rg > 0 && self.gemm2_tile.is_none() {
            let nt = if t <= 8 { 8 } else { 16 };
            let e = self
                .pipes
                .gemm_rg
                .iter()
                .find(|x| x.0 == nt && x.1 == rg)
                .expect("no such gemm_rg tile");
            (&e.2, nt, rg, 4)
        } else if !self.npu {
            let (nt, mt) = self.gemm2_tile.map(|x| (x.0, x.1)).unwrap_or(if t <= 8 {
                (8, 128)
            } else {
                (16, 128)
            });
            let e = self
                .pipes
                .gemm_sg
                .iter()
                .find(|x| x.0 == nt && x.1 == mt)
                .expect("no such gemm_sg tile");
            (&e.2, nt, mt, 4)
        } else {
            let (tt, rr, sg) = self.gemm2_tile.unwrap_or(if t > 16 {
                (32, 128, 4)
            } else if lin.n > WIDE_ROWS {
                (16, 64, 8)
            } else {
                (16, 128, 4)
            });
            let e = self
                .pipes
                .gemm2
                .iter()
                .find(|x| x.0 == tt && x.1 == rr && x.2 == sg)
                .expect("no such gemm2 tile");
            let p = if self.act_f16 { &e.4 } else { &e.3 };
            (p, tt, rr, sg)
        };
        let (splits, gps) = self.split_plan(lin, t, nt, mt);
        assert!(epi != 3 || splits == 1);
        let args = GemmArgs {
            n: lin.n as u32,
            k: lin.k as u32,
            t: t as u32,
            ldy: ldy as u32,
            epi,
            f0: self.cfg.output_multiplier,
            f1: self.cfg.softcap,
            gps: gps as u32,
        };
        e.set_pipeline(pipe);
        e.set_buffer(0, self.wbuf(lin), lin.q);
        e.set_buffer(1, self.wbuf(lin), lin.s);
        e.set_buffer(2, &self.xq, 0);
        e.set_buffer(3, &self.xsc, 0);
        e.set_buffer(4, &self.xgs, 0);
        e.set_buffer(5, if splits > 1 { &self.splitk } else { y }, 0);
        e.set_bytes(6, &args);
        e.dispatch(
            size3(t.div_ceil(nt), lin.n.div_ceil(mt), splits),
            size3(32 * sg, 1, 1),
        );
        if splits > 1 {
            e.set_pipeline(&self.pipes.gemm_reduce);
            e.set_buffer(0, &self.splitk, 0);
            e.set_buffer(1, y, 0);
            e.set_bytes(2, &args);
            e.set_bytes(3, &(splits as u32));
            e.dispatch(size3(lin.n.div_ceil(256), t, 1), size3(256, 1, 1));
        }
    }

    pub(crate) fn wbuf(&self, lin: &Lin) -> &Buffer {
        if lin.src == 1 {
            self.dw.as_ref().unwrap()
        } else {
            &self.w
        }
    }

    pub fn forward(&mut self, tokens: &[u32], pos0: usize, n_logits: usize) {
        let mut done = 0;
        while done < tokens.len() {
            let b = (tokens.len() - done).min(MAX_T);
            let last = done + b == tokens.len();
            let nl = if last { n_logits.min(b) } else { 0 };
            let path = if b >= self.gemm_min_t {
                Path::Gemm
            } else {
                Path::Matvec
            };
            self.forward_pass(&tokens[done..done + b], pos0 + done, nl, path);
            done += b;
        }
    }

    pub fn forward_pass(&mut self, tokens: &[u32], pos0: usize, n_logits: usize, path: Path) {
        let _pool = AutoreleasePool::new();
        let b = tokens.len();
        assert!(b <= MAX_T && n_logits <= MAX_LOGITS);
        assert!(path == Path::Gemm || b <= MV_MAX_B);
        assert!(pos0 + b <= self.max_ctx, "context overflow");
        self.kv_high = if pos0 == 0 {
            b
        } else {
            self.kv_high.max(pos0 + b)
        };
        if pos0 == 0 {
            self.ring_base = 0;
        }
        self.snaps.retain(|s| s.pos <= pos0);
        self.seen_runs.clear();
        for (i, (dst, &tok)) in self.toks.as_mut_slice::<u32>()[..b]
            .iter_mut()
            .zip(tokens)
            .enumerate()
        {
            if tok & crate::vision::FLAG == 0 {
                *dst = tok;
                continue;
            }
            *dst = 0;
            let (item, row) = self
                .seen
                .locate(tok)
                .expect("image token without its image");
            match self.seen_runs.last_mut() {
                Some(r) if r.1 == item && r.2 + r.3 == row && r.0 + r.3 == i => r.3 += 1,
                _ => self.seen_runs.push((i, item, row, 1)),
            }
        }
        let mut prof = self.profile.take();
        let shared = if prof.is_none() {
            let cb = self.dev.command_buffer();
            let e = cb.encoder();
            Some((cb, e))
        } else {
            None
        };
        let mut rec = Rec {
            dev: &self.dev,
            shared,
            profile: prof.as_mut(),
            gpu_s: 0.0,
        };
        self.encode(&mut rec, b, pos0, n_logits, path);
        let t = rec.finish();
        self.profile = prof;
        self.last_gpu_ms = t * 1e3;
    }

    pub fn see(
        &mut self,
        tok: &crate::tokenizer::Tokenizer,
        src: &crate::media::Source,
    ) -> Result<Vec<u32>, String> {
        use crate::media::Kind;
        use crate::vision;
        let key = src.key();
        if let Some(tokens) = self.seen.find(key) {
            return Ok(tokens);
        }
        let hidden = self.cfg.hidden;
        if self.vision.is_none() {
            let shard = crate::setup::vision_weights()?;
            let t0 = std::time::Instant::now();
            crate::live::status(|| "loading the vision encoder".into());
            self.vision = Some(vision::Vision::load(
                &self.dev,
                &shard,
                hidden,
                self.cfg.rms_eps,
                self.npu,
            )?);
            crate::live::note(format!(
                "vision encoder loaded in {:.1} s",
                t0.elapsed().as_secs_f64()
            ));
        }
        let eye = self.vision.as_mut().unwrap();
        eye.image_max = self.image_tokens;
        let eye = &*eye;
        let t0 = std::time::Instant::now();
        crate::live::status(|| {
            match src.kind {
                Kind::Image => "reading an image",
                Kind::Video => "reading a video",
            }
            .into()
        });
        match src.kind {
            Kind::Image => {
                let px = crate::media::decode_image(&src.data)?;
                let emb = eye.image(&px);
                let rows = emb.len() / hidden;
                crate::live::note(format!(
                    "image {}x{}: {rows} tokens, read in {:.2} s",
                    px.w,
                    px.h,
                    t0.elapsed().as_secs_f64()
                ));
                Ok(self.seen.insert(&self.dev, key, hidden, &emb, |base| {
                    vision::image_tokens(base, rows)
                }))
            }
            Kind::Video => {
                let room = self.max_ctx * 3 / 4 / (vision::FRAME_MAX_TOKENS + 8);
                let most = (room.max(1) * 2).min(vision::VIDEO_MAX_FRAMES);
                let (frames, times) = crate::media::decode_video(src, most)?;
                let (emb, per_group) = eye.video(&frames);
                let stamps: Vec<Vec<u32>> = times
                    .iter()
                    .step_by(2)
                    .map(|t| tok.encode(&format!("Time: {t:.1}s"), false, false))
                    .collect();
                crate::live::note(format!(
                    "video {}x{}, {} frames over {:.1} s: {} tokens, read in {:.2} s",
                    frames[0].w,
                    frames[0].h,
                    frames.len(),
                    times.last().copied().unwrap_or(0.0),
                    emb.len() / hidden,
                    t0.elapsed().as_secs_f64()
                ));
                Ok(self.seen.insert(&self.dev, key, hidden, &emb, |base| {
                    vision::video_tokens(base, per_group, &stamps)
                }))
            }
        }
    }

    pub fn prompt_tokens(
        &mut self,
        tok: &crate::tokenizer::Tokenizer,
        prompt: &crate::chat::Prompt,
        files: bool,
    ) -> Result<Vec<u32>, String> {
        let ids = tok.encode(&prompt.text, false, true);
        if prompt.media.is_empty() {
            return Ok(ids);
        }
        self.seen.begin();
        let mut media = vec![];
        for part in &prompt.media {
            media.push(self.see(tok, &crate::media::from_part(part, files)?)?);
        }
        crate::vision::expand(&ids, &media)
    }

    fn rings(&self) -> Vec<Ring<'_>> {
        let own = self
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.rope)
            .flat_map(|(li, l)| {
                [&self.kc[li], &self.vc[li]].map(|buf| Ring {
                    buf,
                    heads: self.cfg.kv_heads,
                    cap: l.kv_cap,
                    dim: self.cfg.head_dim,
                    window: self.cfg.sliding_window,
                })
            });
        match &self.draft {
            Some(d) => own.chain(d.rings()).collect(),
            None => own.collect(),
        }
    }

    fn lost(&self, common: usize) -> bool {
        let ring = self
            .layers
            .iter()
            .filter(|l| l.rope)
            .map(|l| l.kv_cap)
            .min()
            .unwrap_or(usize::MAX);
        let lost =
            |window: usize, cap: usize, end: usize| common.saturating_sub(window) + cap < end;
        common < self.ring_base
            || lost(self.cfg.sliding_window, ring, self.kv_high)
            || (self.draft.is_some()
                && lost(
                    crate::dflash::WINDOW,
                    crate::dflash::CAP,
                    self.kv_high + crate::dflash::BLOCK,
                ))
    }

    pub fn snapshot(&mut self, pos: usize, base: bool) {
        if pos == 0 || self.lost(pos) || self.snaps.iter().any(|s| s.pos == pos) {
            return;
        }
        let plain = self.snaps.iter().filter(|s| !s.base).count();
        let old = match self.snaps.iter().position(|s| s.base == base) {
            Some(i) if base || plain >= MAX_SNAPS => Some(self.snaps.remove(i)),
            _ => None,
        };
        let mut data = old
            .and_then(|s| Rc::try_unwrap(s).ok())
            .map(|s| s.data)
            .unwrap_or_default();
        let rings = self.rings();
        data.clear();
        data.resize(rings.iter().map(|r| r.words(pos)).sum(), 0);
        let mut at = 0;
        for r in &rings {
            let n = r.words(pos);
            r.save(pos, &mut data[at..at + n]);
            at += n;
        }
        drop(rings);
        self.snaps.push(Rc::new(Snap { pos, data, base }));
    }

    fn rewind(&mut self, snap: &Snap) {
        let mut at = 0;
        for r in &self.rings() {
            let n = r.words(snap.pos);
            r.load(snap.pos, &snap.data[at..at + n]);
            at += n;
        }
        self.kv_high = snap.pos;
        self.ring_base = snap.pos;
    }

    pub fn reach(&self, common: usize) -> usize {
        if !self.lost(common) {
            return common;
        }
        self.snaps
            .iter()
            .map(|s| s.pos)
            .filter(|&p| p <= common)
            .max()
            .unwrap_or(0)
    }

    pub fn resume_point(&mut self, common: usize) -> usize {
        self.snaps.retain(|s| s.pos <= common);
        if !self.lost(common) {
            return common;
        }
        let Some(snap) = self.snaps.iter().max_by_key(|s| s.pos).cloned() else {
            return 0;
        };
        self.rewind(&snap);
        snap.pos
    }

    fn streams(&self) -> usize {
        2 * self.cfg.kv_heads * self.layers.iter().filter(|l| !l.rope).count()
    }

    fn wide(&self, p0: usize, rows: usize, lo: usize) -> Vec<(&Buffer, usize, usize)> {
        let (heads, dim) = (self.cfg.kv_heads, self.cfg.head_dim);
        let mut runs = vec![];
        let mut stream = 0;
        for (li, l) in self.layers.iter().enumerate().filter(|(_, l)| !l.rope) {
            for buf in [&self.kc[li], &self.vc[li]] {
                for h in 0..heads {
                    runs.push((
                        buf,
                        (h * l.kv_cap + lo) * dim,
                        (stream * rows + lo - p0) * dim,
                    ));
                    stream += 1;
                }
            }
        }
        runs
    }

    pub fn park(&mut self, kept: &mut Kept, same: usize, end: usize) {
        if self.snaps.is_empty() {
            self.snapshot(end, false);
        }
        kept.snaps.retain(|s| s.pos <= same);
        for s in self.snaps.drain(..) {
            if !kept.snaps.iter().any(|k| k.pos == s.pos) {
                kept.snaps.push(s);
            }
        }
        let top = |base: bool| {
            kept.snaps
                .iter()
                .filter(|s| s.base == base)
                .map(|s| s.pos)
                .max()
        };
        let (anchor, last) = (top(true), top(false));
        kept.snaps
            .retain(|s| Some(s.pos) == if s.base { anchor } else { last });
        let len = kept.len();
        let dim = self.cfg.head_dim;
        kept.blocks.truncate(same.min(len) / KEPT_ROWS);
        let mut p = kept.blocks.len() * KEPT_ROWS;
        while p < len {
            let rows = (len - p).min(KEPT_ROWS);
            let runs = self.wide(p, rows, p);
            let mut block = vec![0u16; runs.len() * rows * dim];
            for (buf, from, to) in runs {
                block[to..to + rows * dim]
                    .copy_from_slice(&buf.as_slice::<u16>()[from..from + rows * dim]);
            }
            kept.blocks.push(Rc::new(block));
            p += rows;
        }
    }

    pub fn bring(&mut self, kept: &Kept, from: usize, at: usize) {
        let dim = self.cfg.head_dim;
        let mut p = 0;
        for block in &kept.blocks {
            let rows = block.len() / (self.streams() * dim);
            let (lo, hi) = (from.max(p), at.min(p + rows));
            if lo < hi {
                for (buf, to, from) in self.wide(p, rows, lo) {
                    buf.as_mut_slice::<u16>()[to..to + (hi - lo) * dim]
                        .copy_from_slice(&block[from..from + (hi - lo) * dim]);
                }
            }
            p += rows;
        }
        self.snaps.clear();
        if let Some(snap) = kept.snaps.iter().find(|s| s.pos == at).cloned() {
            self.rewind(&snap);
            self.snaps.push(snap);
        }
    }

    pub(crate) fn encode(&self, rec: &mut Rec, b: usize, pos0: usize, n_logits: usize, path: Path) {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        rec.op("embed+norm", |e| {
            e.set_pipeline(&self.pipes.embed);
            e.set_buffer(0, &self.w, self.embed.q);
            e.set_buffer(1, &self.w, self.embed.s);
            e.set_buffer(2, &self.toks, 0);
            e.set_buffer(3, &self.x, 0);
            e.set_bytes(
                4,
                &EmbArgs {
                    h: h as u32,
                    eps: cfg.rms_eps,
                },
            );
            e.dispatch(size3(b, 1, 1), size3(1024, 1, 1));
            for &(dst, item, row, len) in &self.seen_runs {
                e.set_pipeline(&self.pipes.copy_rows);
                e.set_buffer(0, &self.seen.items[item].buf, row * h * 4);
                e.set_buffer(1, &self.x, 0);
                e.set_bytes(2, &[h as u32, h as u32, (dst * h) as u32]);
                e.dispatch(size3((h / 4).div_ceil(256), len, 1), size3(256, 1, 1));
            }
            e.set_pipeline(&self.pipes.rmsnorm);
            e.set_buffer(0, &self.x, 0);
            e.set_buffer(1, &self.w, self.layers[0].in_norm);
            e.set_buffer(2, &self.xn, 0);
            e.set_bytes(
                3,
                &NormArgs {
                    h: h as u32,
                    eps: cfg.rms_eps,
                },
            );
            e.dispatch(size3(b, 1, 1), size3(1024, 1, 1));
        });

        let qkvg_ld = cfg.qkvg_rows();
        let gate_off = cfg.q_dim() + 2 * cfg.kv_dim();
        let gemm = path == Path::Gemm;
        let fuse = gemm && self.act_i8(b) && self.opt & 2 != 0;
        let last_layer = self.layers.len() - 1;
        for (li, l) in self.layers.iter().enumerate() {
            if gemm {
                if !fuse || li == 0 {
                    rec.op("quant", |e| self.quant(e, &self.xn, 0, h, h, b, false));
                }
                rec.op("gemm qkvg", |e| {
                    self.gemm(e, &l.qkvg, &self.qkvg, qkvg_ld, b, 0)
                });
            } else {
                rec.op("mv qkvg", |e| {
                    self.mv(e, &l.qkvg, &self.xn, 0, h, &self.qkvg, qkvg_ld, b, 0)
                });
            }
            let am = self.attn_mm.as_ref().filter(|_| {
                self.prefill_attn
                    && b >= PRE8_MIN_T
                    && cfg.heads == 16 * cfg.kv_heads
                    && l.kv_cap % ATT_KEYS == 0
            });
            rec.op("qkv_prep", |e| {
                e.set_pipeline(&self.pipes.qkv);
                e.set_buffer(0, &self.qkvg, 0);
                e.set_buffer(1, &self.q, 0);
                e.set_buffer(2, &self.kc[li], 0);
                e.set_buffer(3, &self.vc[li], 0);
                e.set_buffer(4, &self.inv_freq, 0);
                e.set_bytes(
                    5,
                    &QkvArgs {
                        heads: cfg.heads as u32,
                        kv_heads: cfg.kv_heads as u32,
                        qkvg_ld: qkvg_ld as u32,
                        pos0: pos0 as u32,
                        cap: l.kv_cap as u32,
                        rope: l.rope as u32,
                        eps: cfg.rms_eps,
                        qscale: cfg.qk_scale,
                        has_w: 0,
                        qh_rows: am
                            .map(|_| (b * cfg.heads / cfg.kv_heads).next_multiple_of(ATT_ROWS))
                            .unwrap_or(0) as u32,
                    },
                );
                e.set_buffer(6, &self.inv_freq, 0);
                e.set_buffer(7, &self.inv_freq, 0);
                e.set_buffer(8, &self.qh, 0);
                e.dispatch(size3(cfg.heads + 2 * cfg.kv_heads, b, 1), size3(64, 1, 1));
            });
            if li == last_layer
                && n_logits == 0
                && self.opt & 8 != 0
                && !self.capture_layers.contains(&li)
            {
                break;
            }
            let window = if l.rope { cfg.sliding_window } else { 0 };
            let span = if window > 0 {
                (pos0 + b).min(window)
            } else {
                pos0 + b
            };
            let gqa = cfg.heads == 16 * cfg.kv_heads && self.attn_gqa;
            let tgt = if self.attn_bdiv {
                self.attn_tgs.div_ceil(b.max(1)).max(1)
            } else {
                self.attn_tgs
            };
            let chunk = if gqa && b > 16 {
                ATT_CHUNK
            } else if gqa {
                (span * cfg.kv_heads).div_ceil(tgt).div_ceil(32).clamp(1, 8) * 32
            } else {
                ATT_CHUNK
            };
            let max_splits = self.max_split * MAX_T / b.max(1);
            let chunk = chunk.max(span.div_ceil(max_splits).div_ceil(32) * 32);
            let lo_min = if window > 0 && pos0 + 1 > window {
                pos0 + 1 - window
            } else {
                0
            };
            let am_base = lo_min / ATT_KEYS * ATT_KEYS;
            let nsplit = if am.is_some() {
                1
            } else {
                span.div_ceil(chunk).max(1)
            };
            let aa = AttnArgs {
                heads: cfg.heads as u32,
                kv_heads: cfg.kv_heads as u32,
                pos0: pos0 as u32,
                cap: l.kv_cap as u32,
                window: window as u32,
                chunk: chunk as u32,
                nsplit: nsplit as u32,
                scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                qkvg_ld: qkvg_ld as u32,
                gate_off: gate_off as u32,
                kv_end: 0,
            };
            if let Some(pf) = am {
                let rows = b * cfg.heads / cfg.kv_heads;
                let rows_pad = rows.next_multiple_of(ATT_ROWS);
                let ma = AmArgs {
                    rows: rows as u32,
                    rows_pad: rows_pad as u32,
                    cols: ATT_COLS as u32,
                    ncols: (pos0 + b - am_base).next_multiple_of(ATT_KEYS) as u32,
                    sbase: am_base as u32,
                    cap: l.kv_cap as u32,
                    pos0: pos0 as u32,
                    window: window as u32,
                    heads: cfg.heads as u32,
                    kv_heads: cfg.kv_heads as u32,
                    nsplit: 1,
                    split: 0,
                    scale: aa.scale,
                    skip: 1,
                };
                rec.op("attn fused", |e| {
                    e.set_pipeline(pf);
                    e.set_buffer(0, &self.qh, 0);
                    e.set_buffer(1, &self.kc[li], 0);
                    e.set_buffer(2, &self.vc[li], 0);
                    e.set_buffer(3, &self.part, 0);
                    e.set_bytes(4, &ma);
                    e.dispatch(
                        size3(1, rows_pad / ATT_ROWS, cfg.kv_heads),
                        size3(128, 1, 1),
                    );
                });
            }
            rec.op(
                if am.is_some() {
                    "attn combine"
                } else if l.rope {
                    "attn sliding"
                } else {
                    "attn global"
                },
                |e| {
                    if am.is_none() {
                        e.set_pipeline(if gqa {
                            &self.pipes.attn_gqa16
                        } else {
                            &self.pipes.attn
                        });
                        e.set_buffer(0, &self.q, 0);
                        e.set_buffer(1, &self.kc[li], 0);
                        e.set_buffer(2, &self.vc[li], 0);
                        e.set_buffer(3, &self.part, 0);
                        e.set_bytes(4, &aa);
                        e.dispatch(
                            size3(if gqa { cfg.kv_heads } else { cfg.heads }, nsplit, b),
                            size3(256, 1, 1),
                        );
                    }
                    e.set_pipeline(&self.pipes.combine);
                    e.set_buffer(0, &self.part, 0);
                    e.set_buffer(1, &self.qkvg, 0);
                    e.set_buffer(2, &self.att, 0);
                    e.set_bytes(3, &aa);
                    e.dispatch(size3(cfg.heads, b, 1), size3(cfg.head_dim, 1, 1));
                },
            );
            if gemm {
                rec.op("quant", |e| {
                    self.quant(e, &self.att, 0, cfg.q_dim(), cfg.q_dim(), b, false)
                });
                rec.op("gemm o", |e| self.gemm(e, &l.o, &self.y, h, b, 0));
            } else {
                rec.op("mv o", |e| {
                    self.mv(e, &l.o, &self.att, 0, cfg.q_dim(), &self.y, h, b, 0)
                });
            }
            rec.op("residual", |e| {
                self.residual(
                    e,
                    b,
                    l.abl_attn,
                    l.s_attn,
                    l.post_attn_norm,
                    l.pre_ff_norm,
                    cfg.rms_eps,
                    fuse,
                )
            });
            if gemm {
                if !fuse {
                    rec.op("quant", |e| self.quant(e, &self.xn, 0, h, h, b, false));
                }
                let half = self.half_out(&l.gu, b);
                rec.op("gemm gate_up", |e| {
                    self.gemm(
                        e,
                        &l.gu,
                        &self.ff,
                        2 * cfg.inter,
                        b,
                        if half { 3 } else { 0 },
                    )
                });
                rec.op("quant swiglu", |e| self.quant_swiglu(e, b, half));
                rec.op("gemm down", |e| self.gemm(e, &l.down, &self.y, h, b, 0));
            } else {
                rec.op("mv gate_up+swiglu", |e| {
                    self.mv(e, &l.gu, &self.xn, 0, h, &self.ff, cfg.inter, b, 1)
                });
                rec.op("mv down", |e| {
                    self.mv(e, &l.down, &self.ff, 0, cfg.inter, &self.y, h, b, 0)
                });
            }
            let next = if li + 1 < self.layers.len() {
                self.layers[li + 1].in_norm
            } else {
                self.final_norm
            };
            rec.op("residual", |e| {
                self.residual(
                    e,
                    b,
                    l.abl_mlp,
                    l.s_mlp,
                    l.post_ff_norm,
                    next,
                    cfg.rms_eps,
                    fuse && li < last_layer,
                )
            });
            if let Some(j) = self.capture_layers.iter().position(|&c| c == li) {
                let ld = self.capture_layers.len() * h;
                rec.op("capture", |e| {
                    e.set_pipeline(&self.pipes.copy_rows);
                    e.set_buffer(0, &self.x, 0);
                    e.set_buffer(1, &self.captured, 0);
                    e.set_bytes(2, &[h as u32, ld as u32, (j * h) as u32]);
                    e.dispatch(size3(h / 4, b, 1), size3(256, 1, 1));
                });
            }
        }
        if n_logits > 0 {
            let first = b - n_logits;
            if gemm {
                rec.op("quant", |e| {
                    self.quant(e, &self.xn, first * h * 4, h, h, n_logits, false)
                });
                rec.op("gemm lm_head", |e| {
                    self.gemm(e, &self.lm, &self.logits, cfg.vocab, n_logits, 2)
                });
            } else {
                rec.op("mv lm_head", |e| {
                    self.mv(
                        e,
                        &self.lm,
                        &self.xn,
                        first * h * 4,
                        h,
                        &self.logits,
                        cfg.vocab,
                        n_logits,
                        2,
                    )
                });
            }
            if self.want_argmax {
                rec.op("argmax", |e| {
                    e.set_pipeline(&self.pipes.argmax);
                    e.set_buffer(0, &self.logits, 0);
                    e.set_buffer(1, &self.argmax_out, 0);
                    e.set_bytes(2, &(cfg.vocab as u32));
                    e.dispatch(size3(n_logits, 1, 1), size3(1024, 1, 1));
                });
            }
        }
        if self.draft.is_some() {
            rec.op("drafter ctx", |e| self.ctx_encode(e, b, pos0));
        }
    }

    pub(crate) fn residual(
        &self,
        e: &Encoder,
        b: usize,
        abl: usize,
        s: f32,
        post: usize,
        next: usize,
        eps_next: f32,
        quant: bool,
    ) {
        e.set_pipeline(if quant {
            &self.pipes.residual_q
        } else {
            &self.pipes.residual
        });
        e.set_buffer(0, &self.y, 0);
        e.set_buffer(1, &self.w, abl);
        e.set_buffer(2, &self.w, post);
        e.set_buffer(3, &self.x, 0);
        e.set_buffer(4, &self.w, next);
        e.set_buffer(5, if quant { &self.xq } else { &self.xn }, 0);
        if quant {
            e.set_buffer(7, &self.xsc, 0);
            e.set_buffer(8, &self.xgs, 0);
        }
        e.set_bytes(
            6,
            &ResArgs {
                h: self.cfg.hidden as u32,
                s,
                eps_post: self.cfg.post_eps,
                eps_next,
            },
        );
        e.dispatch(size3(b, 1, 1), size3(1024, 1, 1));
    }

    pub fn tile_capacity(&self, t: usize, r: usize, sg: usize) -> usize {
        let lib = self.dev.library(NPU_OWN_SHADERS);
        let p = self
            .dev
            .pipeline(&lib, &format!("gemm6_cap_t{t}_r{r}_s{sg}"));
        let out = self.dev.buffer(64);
        let cb = self.dev.command_buffer();
        let e = cb.encoder();
        e.set_pipeline(&p);
        e.set_buffer(0, &out, 0);
        e.dispatch(size3(1, 1, 1), size3(32 * sg, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        out.as_slice::<u32>()[0] as usize
    }

    pub fn test_gemm(&mut self, t: usize, which: &str) -> f64 {
        let l = &self.layers[0];
        let lin = match which {
            "qkvg" => l.qkvg,
            "o" => l.o,
            "down" => l.down,
            _ => l.gu,
        };
        let k = lin.k;
        let mut rng = 0x9E3779B97F4A7C15u64;
        {
            let x = self.ff.as_mut_slice::<f32>();
            for v in x[..t * k].iter_mut() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *v = ((rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0;
            }
        }
        let cb = self.dev.command_buffer();
        let e = cb.encoder();
        self.quant(&e, &self.ff, 0, k, k, t, false);
        self.gemm(&e, &lin, self.qkvg_test_out(), lin.n, t, 0);
        e.end();
        cb.commit();
        cb.wait();
        let xq: Vec<f64> = if !self.act_i8(t) {
            self.xq.as_slice::<u16>()[..t * k]
                .iter()
                .map(|&h| crate::safetensors::f16_to_f32(h) as f64)
                .collect()
        } else {
            self.xq.as_slice::<i8>()[..t * k]
                .iter()
                .map(|&v| v as f64)
                .collect()
        };
        let xsc = self.xsc.as_slice::<f32>();
        let y = self.qkvg_test_out().as_slice::<f32>().to_vec();
        let w = self.w.as_slice::<u8>();
        let s = &self.w.as_slice::<u8>()[lin.s..];
        let g = k / 256;
        let mut max_abs: f64 = 0.0;
        let mut sumsq = 0.0f64;
        let mut cnt = 0.0f64;
        let rows: Vec<usize> = (0..lin.n).step_by(lin.n / 97).collect();
        for ti in 0..t {
            for &r in &rows {
                let mut acc = 0.0f64;
                for c in 0..k {
                    let byte = w[lin.q
                        + ((r / 128) * g + c / 256) * 16384
                        + (r % 128) * 128
                        + (c % 256) / 2]
                        ^ 0x88;
                    let q = if c % 2 == 0 { byte & 15 } else { byte >> 4 } as f64;
                    let gi = r * g + c / 256;
                    let sc = crate::safetensors::f16_to_f32(u16::from_le_bytes([
                        s[gi * 4],
                        s[gi * 4 + 1],
                    ])) as f64;
                    let of = crate::safetensors::f16_to_f32(u16::from_le_bytes([
                        s[gi * 4 + 2],
                        s[gi * 4 + 3],
                    ])) as f64;
                    acc += (q + of) * sc * xq[ti * k + c];
                }
                acc *= xsc[ti] as f64;
                let got = y[ti * lin.n + r] as f64;
                max_abs = max_abs.max((got - acc).abs());
                sumsq += acc * acc;
                cnt += 1.0;
            }
        }
        max_abs / (sumsq / cnt).sqrt()
    }
    pub fn test_prefill_ops(&mut self, t: usize) -> Vec<(String, bool)> {
        assert!(
            self.pre8_on(t),
            "the INT8 prefill kernel is not active for {t} tokens"
        );
        let (h, inter, eps) = (self.cfg.hidden, self.cfg.inter, self.cfg.rms_eps);
        let (abl, s, post, next, gu) = {
            let l = &self.layers[0];
            (l.abl_attn, l.s_attn, l.post_attn_norm, l.pre_ff_norm, l.gu)
        };
        let mut rng = 0xD1B54A32D192ED03u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    ((rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
                })
                .collect()
        };
        let (y0, x0, a0) = (rnd(t * h), rnd(t * h), rnd(t * h));
        let run = |f: &dyn Fn(&Encoder)| {
            let cb = self.dev.command_buffer();
            let e = cb.encoder();
            f(&e);
            e.end();
            cb.commit();
            cb.wait();
        };
        let g = h / 256;
        let mut out = vec![];
        let pass = |fused: bool| {
            self.y.as_mut_slice::<f32>()[..t * h].copy_from_slice(&y0);
            self.x.as_mut_slice::<f32>()[..t * h].copy_from_slice(&x0);
            run(&|e| {
                self.residual(e, t, abl, s, post, next, eps, fused);
                if !fused {
                    self.quant(e, &self.xn, 0, h, h, t, false);
                }
            });
            (
                self.x.as_slice::<f32>()[..t * h].to_vec(),
                self.xq.as_slice::<i8>()[..t * h].to_vec(),
                self.xsc.as_slice::<f32>()[..t].to_vec(),
                self.xgs.as_slice::<i32>()[..t * g].to_vec(),
            )
        };
        let (xa, qa, sa, _) = pass(false);
        let (xb, qb, sb, gb) = pass(true);
        let dx = xa
            .iter()
            .zip(&xb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dq = qa
            .iter()
            .zip(&qb)
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        let nq = qa.iter().zip(&qb).filter(|(a, b)| a != b).count();
        let sums = (0..t * g).all(|i| {
            gb[i]
                == qb[i * 256..(i + 1) * 256]
                    .iter()
                    .map(|&v| v as i32)
                    .sum::<i32>()
        });
        out.push((
            format!("residual+quant fused, T={t}: x max |d| {dx:.1e}, scales equal {}, int8 values differing {nq} of {} (max step {dq}), group sums {}", sa == sb, t * h, if sums { "exact" } else { "wrong" }),
            dx == 0.0 && sa == sb && dq <= 1 && nq * 1000 <= t * h && sums,
        ));
        let pass = |half: bool| {
            self.xn.as_mut_slice::<f32>()[..t * h].copy_from_slice(&a0);
            run(&|e| {
                self.quant(e, &self.xn, 0, h, h, t, false);
                self.gemm(e, &gu, &self.ff, 2 * inter, t, if half { 3 } else { 0 });
            });
            let pre: Vec<f32> = if half {
                self.ff.as_slice::<u16>()[..t * 2 * inter]
                    .iter()
                    .map(|&v| crate::safetensors::f16_to_f32(v))
                    .collect()
            } else {
                self.ff.as_slice::<f32>()[..t * 2 * inter].to_vec()
            };
            run(&|e| self.quant_swiglu(e, t, half));
            (
                pre,
                self.xq.as_slice::<i8>()[..t * inter].to_vec(),
                self.xsc.as_slice::<f32>()[..t].to_vec(),
            )
        };
        assert!(
            self.split_plan(&gu, t, 64, 64).0 == 1,
            "T={t} uses split-K, which keeps fp32 output"
        );
        let (fa, qa, sa) = pass(false);
        let (fb, qb, sb) = pass(true);
        let rms =
            (fa.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / fa.len() as f64).sqrt();
        let rel = fa
            .iter()
            .zip(&fb)
            .map(|(&a, &b)| (a as f64 - b as f64).abs() / (a.abs() as f64 + 1e-3 * rms))
            .fold(0.0f64, f64::max);
        let mut step = 0.0f64;
        let mut nq = 0;
        for ti in 0..t {
            for i in 0..inter {
                let (a, b) = (qa[ti * inter + i], qb[ti * inter + i]);
                nq += (a != b) as usize;
                step = step.max(
                    (a as f64 * sa[ti] as f64 - b as f64 * sb[ti] as f64).abs() / sa[ti] as f64,
                );
            }
        }
        out.push((
            format!("gate/up output in fp16, T={t}: max relative error {rel:.1e} (rms {rms:.2}), after SwiGLU + INT8: {nq} of {} values differ, largest difference {step:.2} quantization steps", t * inter),
            rel <= 5e-4 && step <= 1.5 && fb.iter().all(|v| v.is_finite()),
        ));
        out
    }
    fn qkvg_test_out(&self) -> &Buffer {
        &self.ff
    }

    #[allow(dead_code)]
    pub fn argmax_rows(&self, n: usize) -> Vec<u32> {
        self.argmax_out.as_slice::<u32>()[..n].to_vec()
    }

    pub fn logits_row(&self, i: usize) -> &[f32] {
        let v = self.cfg.vocab;
        &self.logits.as_slice::<f32>()[i * v..(i + 1) * v]
    }

    pub fn weight_bytes_per_token(&self) -> usize {
        let lin = |l: &Lin| l.n * l.k / 2 + l.n * (l.k / 256) * 4;
        let mut t = lin(&self.lm);
        for l in &self.layers {
            t += lin(&l.qkvg) + lin(&l.o) + lin(&l.gu) + lin(&l.down);
        }
        t
    }
}
