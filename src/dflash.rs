use crate::engine::*;
use crate::metal::*;
use crate::modelfile::ModelFile;
use crate::safetensors::f16_to_f32;
use crate::sampler::Sampler;

pub const BLOCK: usize = 16;
pub const MASK: u32 = 201818;
pub const FEAT_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
pub const CAP: usize = 8192;
pub const WINDOW: usize = 2048;
const NH: usize = 32;
const NKV: usize = 8;
const D: usize = 128;
const RANK: usize = 256;
const NCAND: usize = 16;
const CONV_N: usize = 1664;

pub struct DLayer {
    in_norm: usize,
    post_norm: usize,
    q_norm: usize,
    k_norm: usize,
    qkv: Lin,
    kv: Lin,
    o: Lin,
    gu: Lin,
    down: Lin,
    aconv_base: usize,
    aconv_proj: usize,
    mconv_base: usize,
    mconv_proj: usize,
}

pub struct Drafter {
    layers: Vec<DLayer>,
    fc: Lin,
    hidden_norm: usize,
    norm: usize,
    sel_proj: usize,
    sel_a: usize,
    sel_b: usize,
    inter: usize,
    kc: Vec<Buffer>,
    vc: Vec<Buffer>,
    xc: Buffer,
    dl: Buffer,
    g: Buffer,
    ctx: Buffer,
}

pub struct Draft {
    pub tokens: Vec<u32>,
    pub q: Vec<Vec<(u32, f32)>>,
    pub conf: Vec<f32>,
}

#[repr(C)]
struct DenseArgs {
    n: u32,
    k: u32,
    t: u32,
    ldx: u32,
    ldy: u32,
}
#[repr(C)]
struct ConvArgs {
    h: u32,
    t: u32,
    side: u32,
    ldd: u32,
}

impl Drafter {
    pub(crate) fn rings(&self) -> impl Iterator<Item = Ring<'_>> {
        self.kc.iter().chain(&self.vc).map(|buf| Ring {
            buf,
            heads: NKV,
            cap: CAP,
            dim: D,
            window: WINDOW,
        })
    }
}

impl Engine {
    pub fn load_drafter(&mut self, path: &str) {
        let t0 = std::time::Instant::now();
        let mf = ModelFile::open(path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            mf.meta.get("layout").and_then(|l| l.as_str()),
            Some("s4t128")
        );
        let buf = self.dev.buffer(mf.data_bytes as usize);
        mf.read_data_into(buf.as_mut_slice::<u8>());
        let off = |n: &str| mf.entry(n).offset as usize;
        let lin = |n: &str| {
            let e = mf.entry(&format!("{n}.q"));
            Lin {
                q: e.offset as usize,
                s: off(&format!("{n}.s")),
                n: e.shape[0],
                k: e.shape[1],
                src: 1,
            }
        };
        let h = self.cfg.hidden;
        let nl = mf.config.at("num_hidden_layers").as_f64().unwrap() as usize;
        let inter = mf.config.at("intermediate_size").as_f64().unwrap() as usize;
        let layers = (0..nl)
            .map(|l| {
                let qkv = lin(&format!("d{l}.qkv"));
                let g = qkv.k / 256;
                let kv = Lin {
                    q: qkv.q + (NH * D / 128) * g * 16384,
                    s: qkv.s + NH * D * g * 4,
                    n: 2 * NKV * D,
                    k: qkv.k,
                    src: 1,
                };
                DLayer {
                    in_norm: off(&format!("d{l}.in_norm")),
                    post_norm: off(&format!("d{l}.post_norm")),
                    q_norm: off(&format!("d{l}.q_norm")),
                    k_norm: off(&format!("d{l}.k_norm")),
                    qkv,
                    kv,
                    o: lin(&format!("d{l}.o")),
                    gu: lin(&format!("d{l}.gu")),
                    down: lin(&format!("d{l}.down")),
                    aconv_base: off(&format!("d{l}.aconv_base")),
                    aconv_proj: off(&format!("d{l}.aconv_proj")),
                    mconv_base: off(&format!("d{l}.mconv_base")),
                    mconv_proj: off(&format!("d{l}.mconv_proj")),
                }
            })
            .collect();
        let d = Drafter {
            layers,
            fc: lin("fc"),
            hidden_norm: off("hidden_norm"),
            norm: off("norm"),
            sel_proj: off("sel_proj"),
            sel_a: off("sel_a"),
            sel_b: off("sel_b"),
            inter,
            kc: (0..nl)
                .map(|_| self.dev.buffer(NKV * CAP * D * 2))
                .collect(),
            vc: (0..nl)
                .map(|_| self.dev.buffer(NKV * CAP * D * 2))
                .collect(),
            xc: self.dev.buffer(BLOCK * h * 4),
            dl: self.dev.buffer(BLOCK * CONV_N * 4),
            g: self.dev.buffer(BLOCK * RANK * 4),
            ctx: self.dev.buffer(MAX_T * h * 4),
        };
        self.dw = Some(buf);
        self.draft = Some(d);
        self.capture_layers = FEAT_LAYERS.to_vec();
        eprintln!(
            "[mg15] drafter: {:.2} GB in {:.2}s",
            mf.data_bytes as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
    }

    fn d_norm(&self, e: &Encoder, x: &Buffer, x_off: usize, w: usize, y: &Buffer, t: usize) {
        e.set_pipeline(&self.pipes.rmsnorm);
        e.set_buffer(0, x, x_off);
        e.set_buffer(1, self.dw.as_ref().unwrap(), w);
        e.set_buffer(2, y, x_off);
        e.set_bytes(
            3,
            &NormArgs {
                h: self.cfg.hidden as u32,
                eps: 1e-5,
            },
        );
        e.dispatch(size3(t, 1, 1), size3(1024, 1, 1));
    }

    fn d_dense(
        &self,
        e: &Encoder,
        w: usize,
        n: usize,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        t: usize,
    ) {
        let h = self.cfg.hidden;
        e.set_pipeline(&self.pipes.dense);
        e.set_buffer(0, self.dw.as_ref().unwrap(), w);
        e.set_buffer(1, x, x_off);
        e.set_buffer(2, y, 0);
        e.set_bytes(
            3,
            &DenseArgs {
                n: n as u32,
                k: h as u32,
                t: t as u32,
                ldx: h as u32,
                ldy: n as u32,
            },
        );
        e.dispatch(size3(n.div_ceil(8), 1, 1), size3(256, 1, 1));
    }

    fn d_conv(&self, e: &Encoder, x: &Buffer, base: usize, side: u32, y: &Buffer, bs: usize) {
        let h = self.cfg.hidden;
        let d = self.draft.as_ref().unwrap();
        e.set_pipeline(&self.pipes.dconv);
        e.set_buffer(0, x, 0);
        e.set_buffer(1, &d.dl, 0);
        e.set_buffer(2, self.dw.as_ref().unwrap(), base);
        e.set_buffer(3, y, 0);
        e.set_bytes(
            4,
            &ConvArgs {
                h: h as u32,
                t: bs as u32,
                side,
                ldd: CONV_N as u32,
            },
        );
        e.dispatch(size3(h.div_ceil(256), bs, 1), size3(256, 1, 1));
    }

    fn d_add(&self, e: &Encoder, x: &Buffer, y: &Buffer, bs: usize) {
        e.set_pipeline(&self.pipes.add_rows);
        e.set_buffer(0, x, 0);
        e.set_buffer(1, y, 0);
        let n = bs * self.cfg.hidden;
        e.dispatch(size3(n / 256, 1, 1), size3(256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn d_qkv_prep(
        &self,
        e: &Encoder,
        l: usize,
        src: &Buffer,
        ld: usize,
        heads: usize,
        pos0: usize,
        t: usize,
    ) {
        let d = self.draft.as_ref().unwrap();
        let dw = self.dw.as_ref().unwrap();
        e.set_pipeline(&self.pipes.qkv);
        e.set_buffer(0, src, 0);
        e.set_buffer(1, &self.q, 0);
        e.set_buffer(2, &d.kc[l], 0);
        e.set_buffer(3, &d.vc[l], 0);
        e.set_buffer(4, &self.inv_freq, 0);
        e.set_bytes(
            5,
            &QkvArgs {
                heads: heads as u32,
                kv_heads: NKV as u32,
                qkvg_ld: ld as u32,
                pos0: pos0 as u32,
                cap: CAP as u32,
                rope: 1,
                eps: 1e-5,
                qscale: 1.0,
                has_w: 1,
                qh_rows: 0,
            },
        );
        e.set_buffer(6, dw, d.layers[l].q_norm);
        e.set_buffer(7, dw, d.layers[l].k_norm);
        e.set_buffer(8, &self.qh, 0);
        e.dispatch(size3(heads + 2 * NKV, t, 1), size3(64, 1, 1));
    }

    pub(crate) fn ctx_encode(&self, e: &Encoder, rows: usize, pos0: usize) {
        let h = self.cfg.hidden;
        let d = self.draft.as_ref().unwrap();
        let fk = 5 * h;
        self.quant(e, &self.captured, 0, fk, fk, rows, false);
        self.gemm(e, &d.fc, &d.ctx, h, rows, 0);
        self.d_norm(e, &d.ctx, 0, d.hidden_norm, &d.ctx, rows);
        self.quant(e, &d.ctx, 0, h, h, rows, false);
        for l in 0..d.layers.len() {
            self.gemm(e, &d.layers[l].kv, &self.qkvg, 2 * NKV * D, rows, 0);
            self.d_qkv_prep(e, l, &self.qkvg, 2 * NKV * D, 0, pos0, rows);
        }
    }

    fn draft_encode(&self, rec: &mut Rec, n: usize, len: usize, bs: usize) {
        let mvp = bs <= MV_MAX_B && !self.npu && !self.pipes.mvh.is_empty();
        let h = self.cfg.hidden;
        let v = self.cfg.vocab;
        let d = self.draft.as_ref().unwrap();
        rec.op("embed", |e| {
            e.set_pipeline(&self.pipes.embed);
            e.set_buffer(0, &self.w, self.embed.q);
            e.set_buffer(1, &self.w, self.embed.s);
            e.set_buffer(2, &self.toks, 0);
            e.set_buffer(3, &self.x, 0);
            e.set_bytes(
                4,
                &EmbArgs {
                    h: h as u32,
                    eps: -1.0,
                },
            );
            e.dispatch(size3(bs, 1, 1), size3(1024, 1, 1));
        });
        let lo = (n + 1).saturating_sub(WINDOW);
        let span = n + bs - lo;
        let nsplit = span.div_ceil(1024);
        for (li, l) in d.layers.iter().enumerate() {
            rec.op("norm+conv", |e| {
                self.d_norm(e, &self.x, 0, l.in_norm, &self.xn, bs);
                self.d_dense(e, l.aconv_proj, CONV_N, &self.xn, 0, &d.dl, bs);
                self.d_conv(e, &self.xn, l.aconv_base, 0, &d.xc, bs);
            });
            rec.op("qkv", |e| {
                if mvp {
                    self.mv(
                        e,
                        &l.qkv,
                        &d.xc,
                        0,
                        h,
                        &self.qkvg,
                        (NH + 2 * NKV) * D,
                        bs,
                        0,
                    );
                } else {
                    self.quant(e, &d.xc, 0, h, h, bs, false);
                    self.gemm(e, &l.qkv, &self.qkvg, (NH + 2 * NKV) * D, bs, 0);
                }
                self.d_qkv_prep(e, li, &self.qkvg, (NH + 2 * NKV) * D, NH, n, bs);
            });
            let aa = AttnArgs {
                heads: NH as u32,
                kv_heads: NKV as u32,
                pos0: n as u32,
                cap: CAP as u32,
                window: WINDOW as u32,
                chunk: 1024,
                nsplit: nsplit as u32,
                scale: 1.0 / (D as f32).sqrt(),
                qkvg_ld: ((NH + 2 * NKV) * D) as u32,
                gate_off: 0,
                kv_end: (n + bs) as u32,
            };
            rec.op("attn", |e| {
                e.set_pipeline(&self.pipes.attn);
                e.set_buffer(0, &self.q, 0);
                e.set_buffer(1, &d.kc[li], 0);
                e.set_buffer(2, &d.vc[li], 0);
                e.set_buffer(3, &self.part, 0);
                e.set_bytes(4, &aa);
                e.dispatch(size3(NH, nsplit, bs), size3(256, 1, 1));
                e.set_pipeline(&self.pipes.combine);
                e.set_buffer(0, &self.part, 0);
                e.set_buffer(1, &self.qkvg, 0);
                e.set_buffer(2, &self.att, 0);
                e.set_bytes(3, &aa);
                e.dispatch(size3(NH, bs, 1), size3(D, 1, 1));
            });
            rec.op("o", |e| {
                if mvp {
                    self.mv(e, &l.o, &self.att, 0, NH * D, &self.y, h, bs, 0);
                } else {
                    self.quant(e, &self.att, 0, NH * D, NH * D, bs, false);
                    self.gemm(e, &l.o, &self.y, h, bs, 0);
                }
            });
            rec.op("norm+conv", |e| {
                self.d_conv(e, &self.y, l.aconv_base, 1, &d.xc, bs);
                self.d_add(e, &self.x, &d.xc, bs);
                self.d_norm(e, &self.x, 0, l.post_norm, &self.xn, bs);
                self.d_dense(e, l.mconv_proj, CONV_N, &self.xn, 0, &d.dl, bs);
                self.d_conv(e, &self.xn, l.mconv_base, 0, &d.xc, bs);
            });
            rec.op("gate_up", |e| {
                if mvp {
                    self.mv(e, &l.gu, &d.xc, 0, h, &self.ff, d.inter, bs, 1);
                } else {
                    self.quant(e, &d.xc, 0, h, h, bs, false);
                    self.gemm(e, &l.gu, &self.ff, 2 * d.inter, bs, 0);
                }
            });
            rec.op("down", |e| {
                if mvp {
                    self.mv(e, &l.down, &self.ff, 0, d.inter, &self.y, h, bs, 0);
                } else {
                    self.quant(e, &self.ff, 0, 2 * d.inter, d.inter, bs, true);
                    self.gemm(e, &l.down, &self.y, h, bs, 0);
                }
            });
            rec.op("norm+conv", |e| {
                self.d_conv(e, &self.y, l.mconv_base, 1, &d.xc, bs);
                self.d_add(e, &self.x, &d.xc, bs);
            });
        }
        rec.op("lm_head", |e| {
            self.d_norm(e, &self.x, 0, d.norm, &self.xn, bs);
            if len <= MV_MAX_B && !self.npu {
                self.mv(e, &self.lm, &self.xn, h * 4, h, &self.logits, v, len, 0);
            } else {
                self.quant(e, &self.xn, h * 4, h, h, len, false);
                self.gemm(e, &self.lm, &self.logits, v, len, 0);
            }
        });
        rec.op("sel_proj", |e| {
            self.d_dense(e, d.sel_proj, RANK, &self.xn, h * 4, &d.g, len);
        });
    }

    pub fn draft_block(
        &mut self,
        anchor: u32,
        n: usize,
        len: usize,
        sampler: Option<&mut Sampler>,
    ) -> Draft {
        let v = self.cfg.vocab;
        let bs = match self.dblock {
            Some(m) => m.max(len + 1).min(BLOCK),
            None if self.npu => BLOCK,
            None if len <= 1 => 2,
            None if len <= 7 => 8,
            None => BLOCK,
        };
        {
            let t = self.toks.as_mut_slice::<u32>();
            t[0] = anchor;
            for x in t[1..bs].iter_mut() {
                *x = MASK;
            }
        }
        let mut prof: Option<Vec<(&'static str, f64, usize)>> =
            if self.dprof { Some(Vec::new()) } else { None };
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
        self.draft_encode(&mut rec, n, len, bs);
        self.last_gpu_ms = rec.finish() * 1e3;
        if let Some(p) = prof {
            let tot: f64 = p.iter().map(|x| x.1).sum();
            for (name, t, c) in &p {
                eprintln!(
                    "  {name:12} {:7.2} ms {:5.1}%  x{c}",
                    t * 1e3,
                    100.0 * t / tot
                );
            }
        }
        let d = self.draft.as_ref().unwrap();
        let dw = self.dw.as_ref().unwrap().as_slice::<u16>();
        let a_tab = &dw[d.sel_a / 2..];
        let b_tab = &dw[d.sel_b / 2..];
        let g = d.g.as_slice::<f32>();
        let logits = self.logits.as_slice::<f32>();
        let mut sampler = sampler;
        let mut prev = anchor;
        let mut out = Draft {
            tokens: Vec::with_capacity(len),
            q: Vec::new(),
            conf: Vec::with_capacity(len),
        };
        let mut cand: Vec<(f32, u32)> = Vec::with_capacity(NCAND + 1);
        for slot in 0..len {
            let row = &logits[slot * v..(slot + 1) * v];
            crate::sampler::top_k(row, NCAND, &mut cand);
            let ge = &g[slot * RANK..(slot + 1) * RANK];
            let ap = &a_tab[prev as usize * RANK..(prev as usize + 1) * RANK];
            let mut ag = [0.0f32; RANK];
            for r in 0..RANK {
                ag[r] = f16_to_f32(ap[r]) * ge[r];
            }
            let scores: Vec<f32> = cand
                .iter()
                .map(|&(u, c)| {
                    let bp = &b_tab[c as usize * RANK..(c as usize + 1) * RANK];
                    let mut s = 0.0f32;
                    for r in 0..RANK {
                        s += ag[r] * f16_to_f32(bp[r]);
                    }
                    u + s
                })
                .collect();
            let pick = match sampler.as_deref_mut() {
                Some(sm) if sm.cfg.temperature > 0.0 => {
                    let t = sm.cfg.temperature;
                    let m = scores.iter().cloned().fold(f32::MIN, f32::max);
                    let ex: Vec<f32> = scores.iter().map(|&s| ((s - m) / t).exp()).collect();
                    let z: f32 = ex.iter().sum();
                    let q: Vec<(u32, f32)> = cand
                        .iter()
                        .zip(&ex)
                        .map(|(&(_, c), &x)| (c, x / z))
                        .collect();
                    let mut u = sm.uniform();
                    let mut k = q.len() - 1;
                    for (i, &(_, p)) in q.iter().enumerate() {
                        if u < p {
                            k = i;
                            break;
                        }
                        u -= p;
                    }
                    out.conf.push(q.iter().map(|x| x.1).fold(0.0, f32::max));
                    out.q.push(q);
                    k
                }
                _ => {
                    let mut k = 0;
                    for i in 1..scores.len() {
                        if scores[i] > scores[k] {
                            k = i;
                        }
                    }
                    let z: f32 = scores.iter().map(|&s| (s - scores[k]).exp()).sum();
                    out.conf.push(1.0 / z);
                    k
                }
            };
            prev = cand[pick].1;
            out.tokens.push(prev);
        }
        out
    }
}
