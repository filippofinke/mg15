use crate::metal::{AutoreleasePool, Buffer, Device, Encoder, Pipeline, size3};
use crate::safetensors::{SafeTensors, bf16_to_f32, f16_to_f32};

pub const SHADERS: &str = include_str!("shaders/vision.metal");
pub const NPU_SHADERS: &str = include_str!("shaders/vision_npu.metal");
const NPU_TILES: [(usize, usize, usize, usize); 4] = [
    (16, 32, 4, 8),
    (32, 32, 4, 8),
    (16, 128, 4, 16),
    (128, 64, 4, 64),
];
pub const FLAG: u32 = 1 << 31;
pub const IMAGE_TOKEN: u32 = 200092;
pub const VIDEO_TOKEN: u32 = 200091;
const IMAGE_START: u32 = 200080;
const IMAGE_END: u32 = 200081;
const VIDEO_START: u32 = 200082;
const VIDEO_END: u32 = 200083;
const VIDEO_SEP: u32 = 200087;

const H: usize = 1536;
const HEADS: usize = 16;
const HD: usize = 96;
const LAYERS: usize = 50;
const MLP: usize = 8960;
const SIDE: usize = 32;
pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
pub const PDIM: usize = 2 * 3 * PATCH * PATCH;
const MDIM: usize = MERGE * MERGE * H;
const AH: usize = 4096;
const FULL: [usize; 13] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49];
const NORM_EPS: f32 = 1e-5;
const ROPE_THETA: f32 = 10000.0;
pub const IMAGE_MAX_TOKENS: usize = 4096;
pub const FRAME_MAX_TOKENS: usize = 256;
pub const VIDEO_MAX_FRAMES: usize = 600;
pub const VIDEO_FPS: f64 = 2.0;
const PAIRS: usize = 1 << 21;
const WIDE: usize = 5000;
const MLP_CHUNK: usize = 8192;
const BATCH_PATCHES: usize = 4608;
const STORE_ROWS: usize = 12288;
const BAND_MIN: usize = 1 << 16;

const W_QKV: usize = 0;
const W_PROJ: usize = 3 * H * H;
const W_FC1: usize = W_PROJ + H * H;
const W_FC2: usize = W_FC1 + MLP * H;
const W_LAYER: usize = W_FC2 + H * MLP;
const P_QKV: usize = 0;
const P_PROJ: usize = 3 * H;
const P_FC1: usize = P_PROJ + H;
const P_FC2: usize = P_FC1 + MLP;
const P_N1W: usize = P_FC2 + H;
const P_N1B: usize = P_N1W + H;
const P_N2W: usize = P_N1B + H;
const P_N2B: usize = P_N2W + H;
const P_LAYER: usize = P_N2B + H;
const M_PATCH: usize = 0;
const M_A1: usize = H * PDIM;
const M_A2: usize = M_A1 + AH * MDIM;
const M_OUT: usize = M_A2 + AH * AH;

const E_GELU: u32 = 1;
const E_HALF: u32 = 2;
const E_ADD: u32 = 4;
const E_TSCALE: u32 = 8;
const E_BIAS: u32 = 16;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn half(f: f32) -> u16 {
    let bits: u32;
    unsafe {
        std::arch::asm!(
            "fcvt {h:h}, {s:s}",
            "fmov {o:w}, {h:s}",
            s = in(vreg) f,
            h = out(vreg) _,
            o = out(reg) bits,
            options(pure, nomem, nostack)
        );
    }
    bits as u16
}

#[cfg(not(target_arch = "aarch64"))]
pub fn half(f: f32) -> u16 {
    crate::safetensors::f32_to_f16(f)
}

fn f16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn fill_int4(st: &SafeTensors, name: &str, k: usize, dst: &mut [u16]) {
    let p = st.read(&format!("{name}.weight_packed"));
    let s = f16s(&st.read(&format!("{name}.weight_scale")));
    let m = f16s(&st.read(&format!("{name}.weight_min")));
    let g = k / 32;
    assert_eq!(p.len() * 2, dst.len(), "{name}: size mismatch");
    for (r, row) in dst.chunks_exact_mut(k).enumerate() {
        for gi in 0..g {
            let (sc, mn) = (s[r * g + gi], m[r * g + gi]);
            let lut: [u16; 16] = std::array::from_fn(|q| half(q as f32 * sc + mn));
            let src = &p[r * k / 2 + gi * 16..][..16];
            for (i, &b) in src.iter().enumerate() {
                row[gi * 32 + 2 * i] = lut[(b & 15) as usize];
                row[gi * 32 + 2 * i + 1] = lut[(b >> 4) as usize];
            }
        }
    }
}

fn fill_int8(st: &SafeTensors, name: &str, k: usize, dst: &mut [u16]) {
    let q = st.read(&format!("{name}.weight"));
    let s = f16s(&st.read(&format!("{name}.weight_scale")));
    let g = k / 32;
    assert_eq!(q.len(), dst.len(), "{name}: size mismatch");
    for (r, row) in dst.chunks_exact_mut(k).enumerate() {
        for gi in 0..g {
            let sc = s[r * g + gi];
            for i in 0..32 {
                row[gi * 32 + i] = half(q[r * k + gi * 32 + i] as i8 as f32 * sc);
            }
        }
    }
}

fn fill_dense(st: &SafeTensors, name: &str, dst: &mut [u16]) {
    let b = st.read(name);
    assert_eq!(b.len(), dst.len() * 2, "{name}: size mismatch");
    for (d, c) in dst.iter_mut().zip(b.chunks_exact(2)) {
        *d = half(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
    }
}

fn fill_f32(st: &SafeTensors, name: &str, dst: &mut [f32]) {
    let v = st.read_f32(name);
    assert_eq!(v.len(), dst.len(), "{name}: size mismatch");
    dst.copy_from_slice(&v);
}

#[repr(C)]
struct GemmArgs {
    r: u32,
    k: u32,
    t: u32,
    ldw: u32,
    ldx: u32,
    ldy: u32,
    wz: u32,
    xz: u32,
    yz: u32,
    sz: u32,
    epi: u32,
    acc_scale: f32,
    out_scale: f32,
}

struct Mm<'a> {
    w: (&'a Buffer, usize),
    x: (&'a Buffer, usize),
    y: (&'a Buffer, usize),
    bias: Option<(&'a Buffer, usize)>,
    tscale: Option<&'a Buffer>,
    r: usize,
    k: usize,
    t: usize,
    ldw: usize,
    ldx: usize,
    ldy: usize,
    z: usize,
    wz: usize,
    xz: usize,
    yz: usize,
    sz: usize,
    epi: u32,
    acc_scale: f32,
    out_scale: f32,
}

impl<'a> Mm<'a> {
    fn new(
        w: (&'a Buffer, usize),
        x: (&'a Buffer, usize),
        y: (&'a Buffer, usize),
        r: usize,
        k: usize,
        t: usize,
    ) -> Mm<'a> {
        Mm {
            w,
            x,
            y,
            bias: None,
            tscale: None,
            r,
            k,
            t,
            ldw: k,
            ldx: k,
            ldy: r,
            z: 1,
            wz: 0,
            xz: 0,
            yz: 0,
            sz: 0,
            epi: 0,
            acc_scale: 1.0,
            out_scale: 1.0,
        }
    }
}

pub struct Vision {
    dev: Device,
    gemm: Vec<((usize, usize), Pipeline)>,
    fast: Vec<((usize, usize), Pipeline)>,
    layernorm: Pipeline,
    rope: Pipeline,
    softmax: Pipeline,
    attn: Vec<(usize, Pipeline)>,
    merge: Pipeline,
    layers: Vec<(Buffer, Buffer)>,
    misc: Buffer,
    norms: Buffer,
    zero: Buffer,
    pos: Vec<f32>,
    out: usize,
    eps: f32,
    plain: std::cell::Cell<bool>,
    pub image_max: usize,
}

impl Vision {
    pub fn load(
        dev: &Device,
        shard: &str,
        out: usize,
        eps: f32,
        npu: bool,
    ) -> Result<Vision, String> {
        let st = SafeTensors::open_file(shard)?;
        if !st.tensors.contains_key("model.vision_projection.weight") {
            return Err(format!("{shard} does not hold the vision encoder"));
        }
        let lib = dev.try_library(SHADERS)?;
        let gemm = [(16, 32), (32, 32), (16, 128), (32, 128)]
            .into_iter()
            .map(|(nt, mt)| ((nt, mt), dev.pipeline(&lib, &format!("vgemm_t{nt}_r{mt}"))))
            .collect();
        let mut fast = vec![];
        let mut attn = vec![];
        if let Some(nl) = npu.then(|| dev.try_library(NPU_SHADERS).ok()).flatten() {
            let probe = dev.buffer(64);
            for (nt, mt, sg, per) in NPU_TILES {
                let cb = dev.command_buffer();
                let e = cb.encoder();
                let cap = dev.pipeline(&nl, &format!("vgemm_m_cap_t{nt}_r{mt}_s{sg}"));
                e.set_pipeline(&cap);
                e.set_buffer(0, &probe, 0);
                e.dispatch(size3(1, 1, 1), size3(32 * sg, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
                if probe.as_slice::<u32>()[0] as usize == per {
                    fast.push((
                        (nt, mt),
                        dev.pipeline(&nl, &format!("vgemm_m_t{nt}_r{mt}_s{sg}")),
                    ));
                }
            }
            for rows in [32, 64] {
                let cb = dev.command_buffer();
                let e = cb.encoder();
                let cap = dev.pipeline(&nl, &format!("vattn_cap_b{rows}"));
                e.set_pipeline(&cap);
                e.set_buffer(0, &probe, 0);
                e.dispatch(size3(1, 1, 1), size3(128, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
                let got = probe.as_slice::<u32>();
                if (got[0] as usize, got[1] as usize) == (rows, rows * 3 / 4) {
                    attn.push((rows, dev.pipeline(&nl, &format!("vattn_b{rows}"))));
                }
            }
            if fast.len() != NPU_TILES.len() || attn.len() != 2 {
                fast.clear();
            }
        }
        let layers: Vec<(Buffer, Buffer)> = (0..LAYERS)
            .map(|_| (dev.buffer(W_LAYER * 2 + 4096), dev.buffer(P_LAYER * 4)))
            .collect();
        let tower = "model.vision_tower";
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    loop {
                        let li = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if li >= LAYERS {
                            break;
                        }
                        let (wb, pb) = &layers[li];
                        let w = wb.as_mut_slice::<u16>();
                        let p = pb.as_mut_slice::<f32>();
                        let pre = format!("{tower}.layers.{li}");
                        for (i, n) in ["q_proj", "k_proj"].iter().enumerate() {
                            fill_int4(
                                &st,
                                &format!("{pre}.attn.{n}"),
                                H,
                                &mut w[i * H * H..][..H * H],
                            );
                        }
                        fill_int8(
                            &st,
                            &format!("{pre}.attn.v_proj"),
                            H,
                            &mut w[2 * H * H..][..H * H],
                        );
                        fill_int4(
                            &st,
                            &format!("{pre}.attn.proj"),
                            H,
                            &mut w[W_PROJ..][..H * H],
                        );
                        fill_int4(
                            &st,
                            &format!("{pre}.mlp.fc1"),
                            H,
                            &mut w[W_FC1..][..MLP * H],
                        );
                        fill_int8(
                            &st,
                            &format!("{pre}.mlp.fc2"),
                            MLP,
                            &mut w[W_FC2..][..H * MLP],
                        );
                        for (i, n) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
                            fill_f32(
                                &st,
                                &format!("{pre}.attn.{n}.bias"),
                                &mut p[P_QKV + i * H..][..H],
                            );
                        }
                        fill_f32(&st, &format!("{pre}.attn.proj.bias"), &mut p[P_PROJ..][..H]);
                        fill_f32(&st, &format!("{pre}.mlp.fc1.bias"), &mut p[P_FC1..][..MLP]);
                        fill_f32(&st, &format!("{pre}.mlp.fc2.bias"), &mut p[P_FC2..][..H]);
                        fill_f32(&st, &format!("{pre}.norm1.weight"), &mut p[P_N1W..][..H]);
                        fill_f32(&st, &format!("{pre}.norm1.bias"), &mut p[P_N1B..][..H]);
                        fill_f32(&st, &format!("{pre}.norm2.weight"), &mut p[P_N2W..][..H]);
                        fill_f32(&st, &format!("{pre}.norm2.bias"), &mut p[P_N2B..][..H]);
                    }
                });
            }
        });
        let misc = dev.buffer((M_OUT + out * AH) * 2 + 4096);
        let m = misc.as_mut_slice::<u16>();
        fill_dense(
            &st,
            &format!("{tower}.patch_embedder.patch_embedding.weight"),
            &mut m[M_PATCH..][..H * PDIM],
        );
        fill_dense(
            &st,
            "model.vision_adapter.fc1.weight",
            &mut m[M_A1..][..AH * MDIM],
        );
        fill_dense(
            &st,
            "model.vision_adapter.fc2.weight",
            &mut m[M_A2..][..AH * AH],
        );
        fill_dense(
            &st,
            "model.vision_projection.weight",
            &mut m[M_OUT..][..out * AH],
        );
        let norms = dev.buffer(4 * H * 4);
        let nb = norms.as_mut_slice::<f32>();
        for (i, n) in [
            "ln_pre.weight",
            "ln_pre.bias",
            "ln_post.weight",
            "ln_post.bias",
        ]
        .iter()
        .enumerate()
        {
            fill_f32(&st, &format!("{tower}.{n}"), &mut nb[i * H..][..H]);
        }
        let pos = st.read_f32(&format!(
            "{tower}.patch_embedder.position_embedding_table.weight"
        ));
        assert_eq!(pos.len(), SIDE * SIDE * H);
        Ok(Vision {
            dev: dev.clone(),
            gemm,
            fast,
            plain: std::cell::Cell::new(false),
            image_max: IMAGE_MAX_TOKENS,
            layernorm: dev.pipeline(&lib, "vlayernorm"),
            rope: dev.pipeline(&lib, "vrope"),
            softmax: dev.pipeline(&lib, "vsoftmax"),
            attn,
            merge: dev.pipeline(&lib, "vmerge"),
            layers,
            misc,
            norms,
            zero: dev.buffer(64),
            pos,
            out,
            eps,
        })
    }

    fn mm(&self, e: &Encoder, m: Mm) {
        let fast = !self.fast.is_empty() && !self.plain.get();
        let (nt, mt) = match (m.t <= 16, m.r < 128, fast) {
            (true, true, _) => (16, 32),
            (true, false, _) => (16, 128),
            (false, true, _) => (32, 32),
            (false, false, true) => (128, 64),
            (false, false, false) => (32, 128),
        };
        let set = if fast { &self.fast } else { &self.gemm };
        let p = &set.iter().find(|g| g.0 == (nt, mt)).unwrap().1;
        e.set_pipeline(p);
        e.set_buffer(0, m.w.0, m.w.1 * 2);
        e.set_buffer(1, m.x.0, m.x.1 * 2);
        e.set_buffer(2, m.y.0, m.y.1 * if m.epi & E_HALF != 0 { 2 } else { 4 });
        let mut epi = m.epi;
        match m.bias {
            Some((b, off)) => {
                e.set_buffer(3, b, off * 4);
                epi |= E_BIAS;
            }
            None => e.set_buffer(3, &self.zero, 0),
        }
        match m.tscale {
            Some(b) => {
                e.set_buffer(4, b, 0);
                epi |= E_TSCALE;
            }
            None => e.set_buffer(4, &self.zero, 0),
        }
        e.set_bytes(
            5,
            &GemmArgs {
                r: m.r as u32,
                k: m.k as u32,
                t: m.t as u32,
                ldw: m.ldw as u32,
                ldx: m.ldx as u32,
                ldy: m.ldy as u32,
                wz: m.wz as u32,
                xz: m.xz as u32,
                yz: m.yz as u32,
                sz: m.sz as u32,
                epi,
                acc_scale: m.acc_scale,
                out_scale: m.out_scale,
            },
        );
        e.dispatch(
            size3(m.t.div_ceil(nt), m.r.div_ceil(mt), m.z),
            size3(128, 1, 1),
        );
    }

    fn norm(
        &self,
        e: &Encoder,
        x: &Buffer,
        p: (&Buffer, usize, usize),
        y: &Buffer,
        n: usize,
        half_out: bool,
    ) {
        e.set_pipeline(&self.layernorm);
        e.set_buffer(0, x, 0);
        e.set_buffer(1, p.0, p.1 * 4);
        e.set_buffer(2, p.0, p.2 * 4);
        e.set_buffer(3, y, 0);
        e.set_bytes(4, &[H as u32, NORM_EPS.to_bits(), half_out as u32]);
        e.dispatch(size3(n, 1, 1), size3(256, 1, 1));
    }

    pub fn encode(&self, patches: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let _pool = AutoreleasePool::new();
        let dev = &self.dev;
        let (hw, n) = (h * w, t * h * w);
        let m = n / (MERGE * MERGE);
        assert_eq!(patches.len(), n * PDIM);
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut win: Vec<(usize, usize)> = vec![];
        for f in 0..t {
            for wy in 0..h.div_ceil(SIDE) {
                for wx in 0..w.div_ceil(SIDE) {
                    let start = order.len();
                    for y in wy * SIDE..h.min((wy + 1) * SIDE) {
                        for x in wx * SIDE..w.min((wx + 1) * SIDE) {
                            order.push(f * hw + y * w + x);
                        }
                    }
                    win.push((start, order.len()));
                }
            }
        }
        let full: Vec<(usize, usize)> = (0..t).map(|f| (f * hw, (f + 1) * hw)).collect();
        let mut inv = vec![0u32; n];
        for (pos, &nat) in order.iter().enumerate() {
            inv[nat] = pos as u32;
        }

        let xp = dev.buffer((n + 128) * PDIM * 2);
        bands(
            &mut xp.as_mut_slice::<u16>()[..n * PDIM],
            PDIM,
            |pos, dst| {
                for (d, &v) in dst.iter_mut().zip(&patches[order[pos] * PDIM..][..PDIM]) {
                    *d = half(v);
                }
            },
        );
        let x = dev.buffer(n * H * 4);
        let cs = dev.buffer(n * HD * 4);
        let frame_pos = self.position_embeddings(h, w);
        let inv_freq: Vec<f32> = (0..HD / 4)
            .map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f32 / (HD / 2) as f32))
            .collect();
        for (pos, &nat) in order.iter().enumerate() {
            let p = nat % hw;
            x.as_mut_slice::<f32>()[pos * H..][..H].copy_from_slice(&frame_pos[p * H..][..H]);
            let row = &mut cs.as_mut_slice::<f32>()[pos * HD..][..HD];
            let (col, line) = ((p % w + 1) as f32, (p / w + 1) as f32);
            for (i, &f) in inv_freq.iter().enumerate() {
                let (a, b) = (col * f, line * f);
                row[i] = a.cos();
                row[HD / 4 + i] = b.cos();
                row[HD / 2 + i] = a.sin();
                row[HD / 2 + HD / 4 + i] = b.sin();
            }
        }

        let cap = |nk: usize| {
            let nk8 = nk.div_ceil(8) * 8;
            ((PAIRS / nk8) / 32 * 32).max(32).min(nk.div_ceil(32) * 32)
        };
        let pairs = win
            .iter()
            .chain(&full)
            .map(|&(a, b)| cap(b - a) * (b - a).div_ceil(8) * 8)
            .max()
            .unwrap();
        let widest = full
            .iter()
            .map(|&(a, b)| (b - a).div_ceil(8) * 8)
            .max()
            .unwrap();
        let xn = dev.buffer((n + 128) * H * 2);
        let qkv = dev.buffer(n * 3 * H * 4);
        let q = dev.buffer((HEADS * n + 160) * HD * 2);
        let k = dev.buffer((HEADS * n + 160) * HD * 2);
        let vt = dev.buffer((HEADS * n + 160) * HD * 2);
        let ao = dev.buffer((n + 128) * H * 2);
        let packed = !self.fast.is_empty() && !self.plain.get();
        let sc = dev.buffer(if packed { 64 } else { HEADS * pairs * 4 });
        let pr = dev.buffer(if packed {
            64
        } else {
            (HEADS * pairs + 32 * widest) * 2
        });
        let rs = dev.buffer(HEADS * (n + 32) * 4);
        let chunk = n.min(MLP_CHUNK);
        let hb = dev.buffer((chunk + 128) * MLP * 2);

        let cb = dev.command_buffer();
        let e = cb.encoder();
        let submit = |f: &dyn Fn(&Encoder)| f(&e);
        submit(&|e| {
            let mut g = Mm::new((&self.misc, M_PATCH), (&xp, 0), (&x, 0), H, PDIM, n);
            g.epi = E_ADD;
            self.mm(e, g);
            self.norm(e, &x, (&self.norms, 0, H), &x, n, false);
        });
        for li in 0..LAYERS {
            let (lw, lp) = &self.layers[li];
            let segs = if FULL.contains(&li) { &full } else { &win };
            submit(&|e| {
                self.norm(e, &x, (lp, P_N1W, P_N1B), &xn, n, true);
                let mut g = Mm::new((lw, W_QKV), (&xn, 0), (&qkv, 0), 3 * H, H, n);
                g.bias = Some((lp, P_QKV));
                self.mm(e, g);
                e.set_pipeline(&self.rope);
                e.set_buffer(0, &qkv, 0);
                e.set_buffer(1, &cs, 0);
                e.set_buffer(2, &q, 0);
                e.set_buffer(3, &k, 0);
                e.set_buffer(4, &vt, 0);
                e.set_bytes(
                    5,
                    &[n as u32, (HD as f32).powf(-0.5).to_bits(), packed as u32],
                );
                e.dispatch(size3(1, HEADS, n), size3(HD / 2, 1, 1));
                for &(a, b) in segs {
                    let nk = b - a;
                    if packed {
                        let (rows, p) = &self.attn[(nk > WIDE) as usize];
                        e.set_pipeline(p);
                        e.set_buffer(0, &q, 0);
                        e.set_buffer(1, &k, 0);
                        e.set_buffer(2, &vt, 0);
                        e.set_buffer(3, &ao, 0);
                        e.set_bytes(4, &[n as u32, a as u32, nk as u32, H as u32]);
                        e.dispatch(size3(nk.div_ceil(*rows), HEADS, 1), size3(128, 1, 1));
                        continue;
                    }
                    let nk8 = nk.div_ceil(8) * 8;
                    let rows = cap(nk);
                    let mut q0 = 0;
                    while q0 < nk {
                        let tq = rows.min(nk - q0);
                        let mut g =
                            Mm::new((&k, a * HD), (&q, (a + q0) * HD), (&sc, 0), nk, HD, tq);
                        g.ldy = nk8;
                        g.z = HEADS;
                        g.wz = n * HD;
                        g.xz = n * HD;
                        g.yz = rows * nk8;
                        self.mm(e, g);
                        e.set_pipeline(&self.softmax);
                        e.set_buffer(0, &sc, 0);
                        e.set_buffer(1, &pr, 0);
                        e.set_buffer(2, &rs, 0);
                        e.set_bytes(3, &[nk as u32, nk8 as u32, rows as u32]);
                        e.dispatch(size3(tq, HEADS, 1), size3(128, 1, 1));
                        let mut g = Mm::new((&vt, a), (&pr, 0), (&ao, (a + q0) * H), HD, nk8, tq);
                        g.ldw = n;
                        g.ldy = H;
                        g.z = HEADS;
                        g.wz = HD * n;
                        g.xz = rows * nk8;
                        g.yz = HD;
                        g.sz = rows;
                        g.tscale = Some(&rs);
                        g.epi = E_HALF;
                        self.mm(e, g);
                        q0 += tq;
                    }
                }
                let mut g = Mm::new((lw, W_PROJ), (&ao, 0), (&x, 0), H, H, n);
                g.bias = Some((lp, P_PROJ));
                g.epi = E_ADD;
                self.mm(e, g);
                self.norm(e, &x, (lp, P_N2W, P_N2B), &xn, n, true);
                let mut c0 = 0;
                while c0 < n {
                    let tc = chunk.min(n - c0);
                    let mut g = Mm::new((lw, W_FC1), (&xn, c0 * H), (&hb, 0), MLP, H, tc);
                    g.bias = Some((lp, P_FC1));
                    g.epi = E_GELU | E_HALF;
                    g.out_scale = 0.125;
                    self.mm(e, g);
                    let mut g = Mm::new((lw, W_FC2), (&hb, 0), (&x, c0 * H), H, MLP, tc);
                    g.bias = Some((lp, P_FC2));
                    g.epi = E_ADD;
                    g.acc_scale = 8.0;
                    self.mm(e, g);
                    c0 += tc;
                }
            });
        }
        let src = dev.buffer(m * 4 * 4);
        let (mh, mw) = (h / MERGE, w / MERGE);
        for (i, s) in src.as_mut_slice::<u32>()[..m * 4].iter_mut().enumerate() {
            let (mi, sub) = (i / 4, i % 4);
            let (f, by, bx) = (mi / (mh * mw), mi % (mh * mw) / mw, mi % mw);
            *s = inv[f * hw + (by * MERGE + sub / MERGE) * w + bx * MERGE + sub % MERGE];
        }
        let mg = dev.buffer((m + 128) * MDIM * 2);
        let g1 = dev.buffer((m + 128) * AH * 2);
        let g2 = dev.buffer((m + 128) * AH * 2);
        let out = dev.buffer(m * self.out * 4);
        submit(&|e| {
            self.norm(e, &x, (&self.norms, 2 * H, 3 * H), &xn, n, true);
            e.set_pipeline(&self.merge);
            e.set_buffer(0, &xn, 0);
            e.set_buffer(1, &src, 0);
            e.set_buffer(2, &mg, 0);
            e.dispatch(size3(H.div_ceil(256), m, 1), size3(256, 1, 1));
            let mut g = Mm::new((&self.misc, M_A1), (&mg, 0), (&g1, 0), AH, MDIM, m);
            g.epi = E_GELU | E_HALF;
            self.mm(e, g);
            let mut g = Mm::new((&self.misc, M_A2), (&g1, 0), (&g2, 0), AH, AH, m);
            g.epi = E_GELU | E_HALF;
            self.mm(e, g);
            self.mm(
                e,
                Mm::new((&self.misc, M_OUT), (&g2, 0), (&out, 0), self.out, AH, m),
            );
        });
        e.end();
        cb.commit();
        cb.wait();
        let mut res = out.as_slice::<f32>()[..m * self.out].to_vec();
        for row in res.chunks_exact_mut(self.out) {
            let ms = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / self.out as f64;
            let s = (1.0 / (ms + self.eps as f64).sqrt()) as f32;
            row.iter_mut().for_each(|v| *v *= s);
        }
        res
    }

    fn position_embeddings(&self, h: usize, w: usize) -> Vec<f32> {
        let taps = |index: usize, size: usize| -> [(usize, f32); 2] {
            let src = (index as f32 + 0.5) * SIDE as f32 / size as f32 - 0.5;
            let fl = src.floor();
            std::array::from_fn(|off| {
                let raw = fl as i64 + off as i64;
                let wgt = (1.0 - (src - fl - off as f32).abs()).max(0.0);
                let ok = raw >= 0 && raw < SIDE as i64;
                (
                    raw.clamp(0, SIDE as i64 - 1) as usize,
                    if ok { wgt } else { 0.0 },
                )
            })
        };
        let mut out = vec![0f32; h * w * H];
        for (p, row) in out.chunks_exact_mut(H).enumerate() {
            for (hi, hw) in taps(p / h, w) {
                for (wi, ww) in taps(p % h, h) {
                    let wgt = hw * ww;
                    if wgt != 0.0 {
                        let src = &self.pos[(hi * SIDE + wi) * H..][..H];
                        row.iter_mut().zip(src).for_each(|(d, &s)| *d += s * wgt);
                    }
                }
            }
        }
        out
    }
}

pub struct Pixels {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

pub fn grid_for(h: usize, w: usize, max_tokens: usize) -> (usize, usize) {
    let unit = (PATCH * MERGE) as f64;
    let (mut ih, mut iw) = (h as f64 / unit, w as f64 / unit);
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt();
        iw = ih * ratio;
    }
    let want = h as f64 / w as f64;
    let mut best: Option<((usize, usize), (f64, f64))> = None;
    for gh in [ih.floor() as usize, ih.ceil() as usize] {
        for gw in [iw.floor() as usize, iw.ceil() as usize] {
            if gh < 1 || gw < 1 || gh * gw > max_tokens {
                continue;
            }
            let score = (
                (gh as f64 / gw as f64 - want).abs(),
                ((gh * gw) as f64 - ih * iw).abs(),
            );
            if best.is_none_or(|(_, s)| score < s) {
                best = Some(((gh, gw), score));
            }
        }
    }
    best.map(|b| b.0)
        .unwrap_or(((ih.round() as usize).max(1), (iw.round() as usize).max(1)))
}

fn lanczos(x: f64) -> f64 {
    let sinc = |v: f64| {
        if v == 0.0 {
            1.0
        } else {
            (v * std::f64::consts::PI).sin() / (v * std::f64::consts::PI)
        }
    };
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

const RESAMPLE_BITS: u32 = 22;

fn resample_taps(src: usize, dst: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = src as f64 / dst as f64;
    let filter_scale = scale.max(1.0);
    let support = 3.0 * filter_scale;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = ((center + support + 0.5) as i64).min(src as i64) as usize;
            let mut k: Vec<f64> = (lo..hi)
                .map(|x| lanczos((x as f64 - center + 0.5) / filter_scale))
                .collect();
            let sum: f64 = k.iter().sum();
            if sum != 0.0 {
                k.iter_mut().for_each(|v| *v /= sum);
            }
            let fixed = k
                .iter()
                .map(|&v| {
                    let s = v * (1u32 << RESAMPLE_BITS) as f64;
                    (if v < 0.0 { s - 0.5 } else { s + 0.5 }) as i32
                })
                .collect();
            (lo, fixed)
        })
        .collect()
}

fn bands<T: Send>(out: &mut [T], stride: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = out.len() / stride;
    let workers = std::thread::available_parallelism()
        .map_or(4, |c| c.get())
        .min(out.len() / BAND_MIN)
        .max(1);
    let share = rows.div_ceil(workers).max(1);
    std::thread::scope(|s| {
        for (part, band) in out.chunks_mut(share * stride).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, row) in band.chunks_exact_mut(stride).enumerate() {
                    f(part * share + i, row);
                }
            });
        }
    });
}

pub fn resize(src: &Pixels, w: usize, h: usize) -> Pixels {
    let clip = |v: i32| (v >> RESAMPLE_BITS).clamp(0, 255) as u8;
    let mut cur = Pixels {
        w: src.w,
        h: src.h,
        rgb: src.rgb.clone(),
    };
    if w != cur.w {
        let taps = resample_taps(cur.w, w);
        let mut out = vec![0u8; w * cur.h * 3];
        bands(&mut out, w * 3, |y, dst| {
            let row = &cur.rgb[y * cur.w * 3..][..cur.w * 3];
            for ((lo, k), px) in taps.iter().zip(dst.chunks_exact_mut(3)) {
                let mut acc = [1i32 << (RESAMPLE_BITS - 1); 3];
                for (j, &kv) in k.iter().enumerate() {
                    let s = &row[(lo + j) * 3..][..3];
                    acc[0] += s[0] as i32 * kv;
                    acc[1] += s[1] as i32 * kv;
                    acc[2] += s[2] as i32 * kv;
                }
                px.copy_from_slice(&[clip(acc[0]), clip(acc[1]), clip(acc[2])]);
            }
        });
        cur = Pixels {
            w,
            h: cur.h,
            rgb: out,
        };
    }
    if h != cur.h {
        let taps = resample_taps(cur.h, h);
        let stride = cur.w * 3;
        let mut out = vec![0u8; stride * h];
        bands(&mut out, stride, |y, dst| {
            let (lo, k) = &taps[y];
            let mut acc = vec![1i32 << (RESAMPLE_BITS - 1); stride];
            for (j, &kv) in k.iter().enumerate() {
                let row = &cur.rgb[(lo + j) * stride..][..stride];
                for (a, &s) in acc.iter_mut().zip(row) {
                    *a += s as i32 * kv;
                }
            }
            for (d, &a) in dst.iter_mut().zip(&acc) {
                *d = clip(a);
            }
        });
        cur = Pixels {
            w: cur.w,
            h,
            rgb: out,
        };
    }
    cur
}

pub fn patchify(frames: &[&Pixels]) -> (Vec<f32>, usize, usize) {
    let (h, w) = (frames[0].h, frames[0].w);
    let (gh, gw) = (h / PATCH, w / PATCH);
    let plane = PATCH * PATCH;
    let mut out = vec![0f32; gh * gw * PDIM];
    bands(&mut out, PDIM, |p, dst| {
        let (gy, gx) = (p / gw, p % gw);
        for (f, frame) in frames.iter().enumerate() {
            for py in 0..PATCH {
                let row = &frame.rgb[((gy * PATCH + py) * w + gx * PATCH) * 3..][..PATCH * 3];
                for px in 0..PATCH {
                    for c in 0..3 {
                        dst[(f * 3 + c) * plane + py * PATCH + px] =
                            row[px * 3 + c] as f32 / 127.5 - 1.0;
                    }
                }
            }
        }
    });
    (out, gh, gw)
}

fn spread<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = std::thread::available_parallelism()
        .map_or(4, |c| c.get())
        .min(items.len().max(1));
    let share = items.len().div_ceil(workers).max(1);
    std::thread::scope(|s| {
        let jobs: Vec<_> = items
            .chunks(share)
            .map(|part| s.spawn(|| part.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    })
}

impl Vision {
    pub fn image(&self, px: &Pixels) -> Vec<f32> {
        let (gh, gw) = grid_for(px.h, px.w, self.image_max);
        let r = resize(px, gw * PATCH * MERGE, gh * PATCH * MERGE);
        let (patches, ph, pw) = patchify(&[&r, &r]);
        self.encode(&patches, 1, ph, pw)
    }

    pub fn video(&self, frames: &[Pixels]) -> (Vec<f32>, usize) {
        let (gh, gw) = grid_for(frames[0].h, frames[0].w, FRAME_MAX_TOKENS);
        let small: Vec<Pixels> = spread(frames, |f| {
            resize(f, gw * PATCH * MERGE, gh * PATCH * MERGE)
        });
        let groups: Vec<(&Pixels, &Pixels)> = small
            .chunks(2)
            .map(|c| (&c[0], c.last().unwrap()))
            .collect();
        let per_group = gh * gw * MERGE * MERGE;
        let batch = (BATCH_PATCHES / per_group).max(1);
        let mut out = Vec::with_capacity(groups.len() * gh * gw * self.out);
        for chunk in groups.chunks(batch) {
            let patches = spread(chunk, |(a, b)| patchify(&[a, b]).0).concat();
            out.extend(self.encode(&patches, chunk.len(), gh * MERGE, gw * MERGE));
        }
        (out, gh * gw)
    }
}

const GOLD: [[f32; 4]; 3] = [
    [46.476, 78.360, -55.741, -53.523],
    [40.653, 72.181, -75.771, -38.937],
    [37.257, -30.953, -35.374, -62.338],
];
const GOLD_GRID: (usize, usize, usize) = (2, 34, 36);

fn hashed(i: usize) -> f32 {
    ((i as u32).wrapping_mul(2654435761) >> 8) as f32 / 16777216.0 * 2.0 - 1.0
}

fn projections(row: &[f32]) -> [f32; 4] {
    std::array::from_fn(|k| {
        row.iter()
            .enumerate()
            .map(|(j, &v)| {
                let h = (j as u32 + 1)
                    .wrapping_mul(2654435761)
                    .wrapping_mul(2 * k as u32 + 1);
                if (h >> 16) & 1 == 1 {
                    v as f64
                } else {
                    -(v as f64)
                }
            })
            .sum::<f64>() as f32
    })
}

impl Vision {
    fn check_gemm(&self, t: usize, r: usize, k: usize, epi: u32) -> f64 {
        let (w, x, y, bias) = (
            self.dev.buffer((r + 128) * k * 2),
            self.dev.buffer((t + 128) * k * 2),
            self.dev.buffer(t * r * 4),
            self.dev.buffer(r * 4),
        );
        let fill = |b: &Buffer, n: usize, seed: usize, scale: f32| -> Vec<f32> {
            let dst = &mut b.as_mut_slice::<u16>()[..n];
            dst.iter_mut()
                .enumerate()
                .map(|(i, d)| {
                    *d = half(hashed(i + seed) * scale);
                    crate::safetensors::f16_to_f32(*d)
                })
                .collect()
        };
        let wv = fill(&w, r * k, 1, 0.05);
        let xv = fill(&x, t * k, 77777, 2.0);
        let bv: Vec<f32> = (0..r).map(|i| hashed(i + 5) * 0.5).collect();
        bias.as_mut_slice::<f32>()[..r].copy_from_slice(&bv);
        let cb = self.dev.command_buffer();
        let e = cb.encoder();
        let mut g = Mm::new((&w, 0), (&x, 0), (&y, 0), r, k, t);
        g.bias = Some((&bias, 0));
        g.epi = epi;
        self.mm(&e, g);
        e.end();
        cb.commit();
        cb.wait();
        let got = &y.as_slice::<f32>()[..t * r];
        let (mut worst, mut sq) = (0f64, 0f64);
        for tt in 0..t {
            for rr in 0..r {
                let mut acc = bv[rr] as f64;
                for kk in 0..k {
                    acc += wv[rr * k + kk] as f64 * xv[tt * k + kk] as f64;
                }
                if epi & E_GELU != 0 {
                    acc = 0.5 * acc * (1.0 + erf(acc / std::f64::consts::SQRT_2));
                }
                worst = worst.max((acc - got[tt * r + rr] as f64).abs());
                sq += acc * acc;
            }
        }
        worst / (sq / (t * r) as f64).sqrt()
    }

    pub fn selftest(&self) -> Vec<(String, bool)> {
        let mut out = vec![];
        let paths: &[(&str, bool)] = if self.fast.is_empty() {
            &[("gpu", true)]
        } else {
            &[("gpu", true), ("accelerator", false)]
        };
        for &(name, plain) in paths {
            self.plain.set(plain);
            for (t, r, k, epi) in [
                (5, 96, 96, 0),
                (16, 200, 1176, 0),
                (70, 1536, 1536, E_GELU),
                (33, 4608, 1536, 0),
            ] {
                let e = self.check_gemm(t, r, k, epi);
                out.push((
                    format!("vision gemm {name} T={t} R={r} K={k}: max err / rms {e:.2e}"),
                    e < 2e-3,
                ));
            }
        }
        let (t, h, w) = GOLD_GRID;
        let patches: Vec<f32> = (0..t * h * w * PDIM).map(hashed).collect();
        let rows = t * (h / MERGE) * (w / MERGE);
        for &(name, plain) in paths {
            self.plain.set(plain);
            let t0 = std::time::Instant::now();
            let emb = self.encode(&patches, t, h, w);
            let dt = t0.elapsed().as_secs_f64();
            let mut worst = 0f32;
            for (i, row) in [0, rows / 2, rows - 1].into_iter().enumerate() {
                let p = projections(&emb[row * self.out..][..self.out]);
                for (a, b) in p.iter().zip(&GOLD[i]) {
                    worst = worst.max((a - b).abs());
                }
            }
            out.push((
                format!(
                    "vision encoder {name}: {} patches in {dt:.2} s, distance from the reference {worst:.2} (limit 1.5)",
                    t * h * w
                ),
                worst < 1.5,
            ));
        }
        self.plain.set(false);
        out
    }
}

fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let y = 1.0
        - t * (-x * x - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 { y } else { -y }
}

pub struct Item {
    pub key: u64,
    pub base: u32,
    pub rows: usize,
    pub tokens: Vec<u32>,
    pub buf: Buffer,
    epoch: u64,
}

#[derive(Default)]
pub struct Store {
    pub items: Vec<Item>,
    next: u32,
    epoch: u64,
}

impl Store {
    pub fn begin(&mut self) {
        self.epoch += 1;
    }

    pub fn find(&mut self, key: u64) -> Option<Vec<u32>> {
        let epoch = self.epoch;
        self.items.iter_mut().find(|i| i.key == key).map(|i| {
            i.epoch = epoch;
            i.tokens.clone()
        })
    }

    pub fn insert(
        &mut self,
        dev: &Device,
        key: u64,
        width: usize,
        emb: &[f32],
        layout: impl Fn(u32) -> Vec<u32>,
    ) -> Vec<u32> {
        let rows = emb.len() / width;
        let buf = dev.buffer(emb.len() * 4);
        buf.as_mut_slice::<f32>()[..emb.len()].copy_from_slice(emb);
        let base = self.next;
        self.next += rows as u32;
        let tokens = layout(base);
        self.items.push(Item {
            key,
            base,
            rows,
            tokens: tokens.clone(),
            buf,
            epoch: self.epoch,
        });
        let mut total: usize = self.items.iter().map(|i| i.rows).sum();
        let epoch = self.epoch;
        self.items.retain(|i| {
            if total > STORE_ROWS && i.epoch < epoch {
                total -= i.rows;
                false
            } else {
                true
            }
        });
        tokens
    }

    pub fn locate(&self, token: u32) -> Option<(usize, usize)> {
        let row = token & !FLAG;
        self.items
            .iter()
            .position(|i| row >= i.base && ((row - i.base) as usize) < i.rows)
            .map(|i| (i, (row - self.items[i].base) as usize))
    }
}

pub fn image_tokens(base: u32, rows: usize) -> Vec<u32> {
    let mut t = vec![IMAGE_START];
    t.extend((0..rows as u32).map(|i| FLAG | (base + i)));
    t.push(IMAGE_END);
    t
}

pub fn video_tokens(base: u32, per_group: usize, stamps: &[Vec<u32>]) -> Vec<u32> {
    let mut t = vec![VIDEO_START];
    for (g, stamp) in stamps.iter().enumerate() {
        t.extend_from_slice(stamp);
        t.extend((0..per_group as u32).map(|i| FLAG | (base + (g * per_group) as u32 + i)));
        t.push(if g + 1 < stamps.len() {
            VIDEO_SEP
        } else {
            VIDEO_END
        });
    }
    t
}

pub fn expand(tokens: &[u32], media: &[Vec<u32>]) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(tokens.len() + media.iter().map(|m| m.len()).sum::<usize>());
    let mut next = media.iter();
    for &t in tokens {
        if t == IMAGE_TOKEN || t == VIDEO_TOKEN {
            out.extend_from_slice(
                next.next()
                    .ok_or("more media placeholders than attachments")?,
            );
        } else {
            out.push(t);
        }
    }
    if next.next().is_some() {
        return Err("more attachments than media placeholders".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_follows_the_aspect_ratio_under_the_token_limit() {
        assert_eq!(grid_for(600, 900, 4096), (22, 33));
        assert_eq!(grid_for(437, 611, 4096), (15, 21));
        assert_eq!(grid_for(437, 611, 144), (10, 14));
        assert_eq!(grid_for(10, 10, 4096), (1, 1));
        let (gh, gw) = grid_for(3024, 4032, 4096);
        assert!(gh * gw <= 4096 && gh * gw > 3900);
        assert!((gh as f64 / gw as f64 - 0.75).abs() < 0.01);
    }

    #[test]
    fn resizing_keeps_flat_colour_and_size() {
        let src = Pixels {
            w: 50,
            h: 30,
            rgb: [10u8, 200, 77].repeat(50 * 30),
        };
        let out = resize(&src, 28, 56);
        assert_eq!((out.w, out.h), (28, 56));
        assert!(out.rgb.chunks_exact(3).all(|p| p == [10, 200, 77]));
        assert_eq!(resize(&src, 50, 30).rgb, src.rgb);
    }

    #[test]
    fn patches_are_laid_out_frame_channel_row_column() {
        let mut a = Pixels {
            w: 28,
            h: 14,
            rgb: vec![0; 28 * 14 * 3],
        };
        let b = Pixels {
            w: 28,
            h: 14,
            rgb: vec![255; 28 * 14 * 3],
        };
        a.rgb[(3 * 28 + 14 + 5) * 3 + 1] = 255;
        let (p, gh, gw) = patchify(&[&a, &b]);
        assert_eq!((gh, gw, p.len()), (1, 2, 2 * PDIM));
        let hit = PDIM + 196 + 3 * 14 + 5;
        assert_eq!(p[hit], 1.0);
        assert_eq!(p[hit - 1], -1.0);
        assert!(p[PDIM + 3 * 196..].iter().all(|&v| v == 1.0));
    }

    #[test]
    fn placeholders_expand_into_media_tokens_in_order() {
        let image = image_tokens(7, 2);
        assert_eq!(image, [IMAGE_START, FLAG | 7, FLAG | 8, IMAGE_END]);
        let video = video_tokens(20, 2, &[vec![1, 2], vec![3]]);
        assert_eq!(
            video,
            [
                VIDEO_START,
                1,
                2,
                FLAG | 20,
                FLAG | 21,
                VIDEO_SEP,
                3,
                FLAG | 22,
                FLAG | 23,
                VIDEO_END
            ]
        );
        let out = expand(
            &[5, IMAGE_TOKEN, 6, VIDEO_TOKEN],
            &[image.clone(), video.clone()],
        )
        .unwrap();
        assert_eq!(out.len(), 2 + image.len() + video.len());
        assert_eq!(out[0], 5);
        assert_eq!(out[1 + image.len()], 6);
        assert!(expand(&[IMAGE_TOKEN], &[]).is_err());
        assert!(expand(&[5], &[image]).is_err());
    }
}
