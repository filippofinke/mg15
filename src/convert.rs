use crate::config::Config;
use crate::json::{self, Json};
use crate::modelfile::Writer;
use crate::safetensors::SafeTensors;

fn group_pairs(st: &SafeTensors, base: &str) -> Vec<u8> {
    let s = st.read(&format!("{base}.weight_scale"));
    let o = st.read(&format!("{base}.weight_offset"));
    assert_eq!(s.len(), o.len());
    let mut out = Vec::with_capacity(s.len() * 2);
    for (a, b) in s.chunks_exact(2).zip(o.chunks_exact(2)) {
        out.extend_from_slice(a);
        out.extend_from_slice(b);
    }
    out
}

pub const TILE_ROWS: usize = 128;
const TILE_DOC: &str = "linear weights: signed int4 (q-8), low nibble = even column, stored as tiles of 128 rows x 256 \
columns (16 KiB, row-major inside the tile: row stride 128 B); tile (rt, g) at ((rt * K/256) + g) * 16 KiB; rows padded to \
a multiple of 128 (bytes only, shape keeps the real row count). Scales: f16x2 (scale, offset) [rows_padded, K/256]. \
w = (q + offset) * scale. The embedding is plain row-major (one row read per token).";

fn tile_codes(codes: &[u8], rows: usize, k: usize) -> Vec<u8> {
    let g = k / 256;
    let rows_p = rows.div_ceil(TILE_ROWS) * TILE_ROWS;
    let mut out = vec![0x88u8; rows_p * k / 2];
    for r in 0..rows {
        let (rt, ri) = (r / TILE_ROWS, r % TILE_ROWS);
        for gi in 0..g {
            let dst = ((rt * g + gi) * TILE_ROWS + ri) * 128;
            let src = r * k / 2 + gi * 128;
            out[dst..dst + 128].copy_from_slice(&codes[src..src + 128]);
        }
    }
    out
}

fn add_linear(
    w: &mut Writer,
    st: &SafeTensors,
    name: &str,
    parts: &[String],
    k: usize,
    tiled: bool,
) {
    let mut codes = Vec::new();
    let mut pairs = Vec::new();
    let mut rows = 0;
    for p in parts {
        let info = st.info(&format!("{p}.weight_packed")).clone();
        assert_eq!(info.shape[1] * 2, k, "{p}: K mismatch");
        rows += info.shape[0];
        codes.extend(
            st.read(&format!("{p}.weight_packed"))
                .iter()
                .map(|b| b ^ 0x88),
        );
        pairs.extend_from_slice(&group_pairs(st, p));
    }
    if tiled {
        let codes = tile_codes(&codes, rows, k);
        pairs.resize(rows.div_ceil(TILE_ROWS) * TILE_ROWS * (k / 256) * 4, 0);
        w.add(&format!("{name}.q"), "s4t128", &[rows, k], &codes);
    } else {
        w.add(&format!("{name}.q"), "s4", &[rows, k], &codes);
    }
    w.add(&format!("{name}.s"), "f16x2", &[rows, k / 256], &pairs);
}

pub fn run(int4_dir: &str, edit_path: Option<&str>, out: &str) {
    let t0 = std::time::Instant::now();
    let cfg_json =
        json::parse(&std::fs::read_to_string(format!("{int4_dir}/config.json")).unwrap()).unwrap();
    let cfg = Config::from_hf(&cfg_json);
    eprintln!("config: {cfg:?}");
    let st = SafeTensors::open_dir(int4_dir).unwrap();
    let edit = edit_path.map(|p| SafeTensors::open_file(p).unwrap());

    let mut w = Writer::create(out, 1 << 20);
    let h = cfg.hidden;
    let lm = "model.language_model";
    add_linear(
        &mut w,
        &st,
        "embed",
        &[format!("{lm}.embed_tokens")],
        h,
        false,
    );

    let mut abl_s = vec![];
    for l in 0..cfg.layers {
        let p = format!("{lm}.layers.{l}");
        let norm = |n: &str, plus_one: bool| -> Vec<f32> {
            st.read_f32(&format!("{p}.{n}.weight"))
                .iter()
                .map(|x| if plus_one { 1.0 + x } else { *x })
                .collect()
        };
        let in_n = norm("input_layernorm", true);
        if l == 0 {
            let raw = st.read_f32(&format!("{p}.input_layernorm.weight"));
            let mean = raw.iter().sum::<f32>() / raw.len() as f32;
            eprintln!("layer0 input_layernorm raw mean {mean:.4} (Gemma-style: gain is 1+w)");
        }
        w.add_f32(&format!("l{l}.in_norm"), &[h], &in_n);
        add_linear(
            &mut w,
            &st,
            &format!("l{l}.qkvg"),
            &[
                format!("{p}.self_attn.q_proj"),
                format!("{p}.self_attn.k_proj"),
                format!("{p}.self_attn.v_proj"),
                format!("{p}.self_attn.gate_proj"),
            ],
            h,
            true,
        );
        add_linear(
            &mut w,
            &st,
            &format!("l{l}.o"),
            &[format!("{p}.self_attn.o_proj")],
            cfg.q_dim(),
            true,
        );
        w.add_f32(
            &format!("l{l}.post_attn_norm"),
            &[h],
            &norm("post_attention_layernorm", true),
        );
        w.add_f32(
            &format!("l{l}.pre_ff_norm"),
            &[h],
            &norm("pre_feedforward_layernorm", true),
        );
        add_linear(
            &mut w,
            &st,
            &format!("l{l}.gu"),
            &[format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")],
            h,
            true,
        );
        add_linear(
            &mut w,
            &st,
            &format!("l{l}.down"),
            &[format!("{p}.mlp.down_proj")],
            cfg.inter,
            true,
        );
        w.add_f32(
            &format!("l{l}.post_ff_norm"),
            &[h],
            &norm("post_feedforward_layernorm", true),
        );

        let mut pair = vec![];
        for kind in ["attn", "mlp"] {
            let (v, s) = match &edit {
                Some(e) => (
                    e.read_f32(&format!("V.layers.{l}.{kind}.V")),
                    e.read_f32(&format!("V.layers.{l}.{kind}.s"))[0],
                ),
                None => (vec![0.0; h], 0.0),
            };
            assert_eq!(v.len(), h);
            w.add_f32(&format!("l{l}.abl_{kind}"), &[h], &v);
            pair.push(Json::Num(s as f64));
        }
        abl_s.push(Json::Arr(pair));
        if l % 8 == 0 {
            eprintln!("layer {l} done ({:.1}s)", t0.elapsed().as_secs_f64());
        }
    }
    let fnorm = st.read_f32(&format!("{lm}.norm.weight"));
    eprintln!(
        "final norm mean {:.4} (weight used as-is)",
        fnorm.iter().sum::<f32>() / fnorm.len() as f32
    );
    w.add_f32("final_norm", &[h], &fnorm);
    add_linear(&mut w, &st, "lm_head", &["lm_head".to_string()], h, true);

    let meta = Json::Obj(vec![
        ("source".into(), Json::Str("meta-models/Muse-Glimmer-1.5-30B-INT4".into())),
        (
            "edit".into(),
            Json::Str(edit_path.map(|_| "OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored abliteration_edit (rmean28_s1.0)").unwrap_or("none").into()),
        ),
        ("abl_s".into(), Json::Arr(abl_s)),
        ("layout".into(), Json::Str("s4t128".into())),
        ("layout_doc".into(), Json::Str(TILE_DOC.into())),
    ]);
    w.finish(cfg.to_json(), meta);
    eprintln!("wrote {out} in {:.1}s", t0.elapsed().as_secs_f64());
}

pub fn run_drafter(dir: &str, out: &str) {
    let t0 = std::time::Instant::now();
    let st = SafeTensors::open_file(&format!("{dir}/model.safetensors")).unwrap();
    let cfg = json::parse(&std::fs::read_to_string(format!("{dir}/config.json")).unwrap()).unwrap();
    let h = cfg.at("hidden_size").as_f64().unwrap() as usize;
    let layers = cfg.at("num_hidden_layers").as_f64().unwrap() as usize;
    let mut w = Writer::create(out, 1 << 20);
    let f16 = |w: &mut Writer, name: &str, src: &str| {
        let v = st.read_f32(src);
        let m = v.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        assert!(m < 60000.0, "{src}: max |x| {m} does not fit fp16");
        let b: Vec<u8> = v
            .iter()
            .flat_map(|&x| crate::safetensors::f32_to_f16(x).to_le_bytes())
            .collect();
        let shape = st.info(src).shape.clone();
        w.add(name, "f16", &shape, &b);
    };
    add_linear(&mut w, &st, "fc", &["fc".to_string()], 5 * h, true);
    w.add_f32("hidden_norm", &[h], &st.read_f32("hidden_norm.weight"));
    w.add_f32("norm", &[h], &st.read_f32("norm.weight"));
    for l in 0..layers {
        let p = format!("layers.{l}");
        w.add_f32(
            &format!("d{l}.in_norm"),
            &[h],
            &st.read_f32(&format!("{p}.input_layernorm.weight")),
        );
        w.add_f32(
            &format!("d{l}.post_norm"),
            &[h],
            &st.read_f32(&format!("{p}.post_attention_layernorm.weight")),
        );
        w.add_f32(
            &format!("d{l}.q_norm"),
            &[128],
            &st.read_f32(&format!("{p}.self_attn.q_norm.weight")),
        );
        w.add_f32(
            &format!("d{l}.k_norm"),
            &[128],
            &st.read_f32(&format!("{p}.self_attn.k_norm.weight")),
        );
        let a = format!("{p}.self_attn");
        add_linear(
            &mut w,
            &st,
            &format!("d{l}.qkv"),
            &[
                format!("{a}.q_proj"),
                format!("{a}.k_proj"),
                format!("{a}.v_proj"),
            ],
            h,
            true,
        );
        add_linear(
            &mut w,
            &st,
            &format!("d{l}.o"),
            &[format!("{a}.o_proj")],
            4096,
            true,
        );
        add_linear(
            &mut w,
            &st,
            &format!("d{l}.gu"),
            &[format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")],
            h,
            true,
        );
        add_linear(
            &mut w,
            &st,
            &format!("d{l}.down"),
            &[format!("{p}.mlp.down_proj")],
            19968,
            true,
        );
        for (tag, src) in [("aconv", "attention_conv"), ("mconv", "mlp_conv")] {
            w.add_f32(
                &format!("d{l}.{tag}_base"),
                &[2, 2, h],
                &st.read_f32(&format!("{p}.{src}.base_kernel")),
            );
            f16(
                &mut w,
                &format!("d{l}.{tag}_proj"),
                &format!("{p}.{src}.kernel_projection.weight"),
            );
        }
        eprintln!(
            "drafter layer {l} done ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );
    }
    f16(
        &mut w,
        "sel_proj",
        "candidate_selector.hidden_projection.weight",
    );
    f16(&mut w, "sel_a", "candidate_selector.predecessor_codebook");
    f16(&mut w, "sel_b", "candidate_selector.successor_codebook");
    let meta = Json::Obj(vec![
        (
            "source".into(),
            Json::Str("meta-models/Muse-Glimmer-1.5-30B-INT4-assistant".into()),
        ),
        ("layout".into(), Json::Str("s4t128".into())),
    ]);
    w.finish(cfg, meta);
    eprintln!("wrote {out} in {:.1}s", t0.elapsed().as_secs_f64());
}
