use crate::json::Json;

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub layer_rope: Vec<bool>,
    pub sliding_window: usize,
    pub rms_eps: f32,
    pub post_eps: f32,
    pub qk_scale: f32,
    pub output_multiplier: f32,
    pub softcap: f32,
    pub bos: u32,
    pub eos: Vec<u32>,
    pub group: usize,
}

impl Config {
    pub fn from_hf(c: &Json) -> Config {
        let t = c.get("text_config").unwrap_or(c);
        let lt: Vec<bool> = t
            .at("layer_types")
            .as_arr()
            .iter()
            .map(|x| x.as_str() == Some("sliding_attention"))
            .collect();
        let lr: Vec<bool> = t
            .at("layer_rope_theta")
            .as_arr()
            .iter()
            .map(|x| x.as_f64().unwrap() != 0.0)
            .collect();
        assert_eq!(lt, lr, "sliding layers are exactly the RoPE layers");
        Config {
            hidden: t.at("hidden_size").as_usize(),
            inter: t.at("intermediate_size").as_usize(),
            layers: t.at("num_hidden_layers").as_usize(),
            heads: t.at("num_attention_heads").as_usize(),
            kv_heads: t.at("num_key_value_heads").as_usize(),
            head_dim: t.at("head_dim").as_usize(),
            vocab: t.at("vocab_size").as_usize(),
            rope_theta: t.at("rope_parameters").at("rope_theta").as_f64().unwrap() as f32,
            layer_rope: lr,
            sliding_window: t.at("sliding_window").as_usize(),
            rms_eps: t.at("rms_norm_eps").as_f64().unwrap() as f32,
            post_eps: t.at("post_norm_eps").as_f64().unwrap() as f32,
            qk_scale: t.at("qk_scale_factor").as_f64().unwrap() as f32,
            output_multiplier: t.at("output_multiplier").as_f64().unwrap() as f32,
            softcap: t.at("final_logit_softcapping").as_f64().unwrap() as f32,
            bos: t.at("bos_token_id").as_usize() as u32,
            eos: vec![200001, 200008],
            group: 256,
        }
    }
    pub fn to_json(&self) -> Json {
        let n = |v: f64| Json::Num(v);
        Json::Obj(vec![
            ("hidden".into(), n(self.hidden as f64)),
            ("inter".into(), n(self.inter as f64)),
            ("layers".into(), n(self.layers as f64)),
            ("heads".into(), n(self.heads as f64)),
            ("kv_heads".into(), n(self.kv_heads as f64)),
            ("head_dim".into(), n(self.head_dim as f64)),
            ("vocab".into(), n(self.vocab as f64)),
            ("rope_theta".into(), n(self.rope_theta as f64)),
            (
                "layer_rope".into(),
                Json::Arr(self.layer_rope.iter().map(|&b| Json::Bool(b)).collect()),
            ),
            ("sliding_window".into(), n(self.sliding_window as f64)),
            ("rms_eps".into(), n(self.rms_eps as f64)),
            ("post_eps".into(), n(self.post_eps as f64)),
            ("qk_scale".into(), n(self.qk_scale as f64)),
            ("output_multiplier".into(), n(self.output_multiplier as f64)),
            ("softcap".into(), n(self.softcap as f64)),
            ("bos".into(), n(self.bos as f64)),
            (
                "eos".into(),
                Json::Arr(self.eos.iter().map(|&e| n(e as f64)).collect()),
            ),
            ("group".into(), n(self.group as f64)),
        ])
    }
    pub fn from_json(j: &Json) -> Config {
        let f = |k: &str| j.at(k).as_f64().unwrap();
        Config {
            hidden: f("hidden") as usize,
            inter: f("inter") as usize,
            layers: f("layers") as usize,
            heads: f("heads") as usize,
            kv_heads: f("kv_heads") as usize,
            head_dim: f("head_dim") as usize,
            vocab: f("vocab") as usize,
            rope_theta: f("rope_theta") as f32,
            layer_rope: j
                .at("layer_rope")
                .as_arr()
                .iter()
                .map(|b| b.as_bool().unwrap())
                .collect(),
            sliding_window: f("sliding_window") as usize,
            rms_eps: f("rms_eps") as f32,
            post_eps: f("post_eps") as f32,
            qk_scale: f("qk_scale") as f32,
            output_multiplier: f("output_multiplier") as f32,
            softcap: f("softcap") as f32,
            bos: f("bos") as u32,
            eos: j
                .at("eos")
                .as_arr()
                .iter()
                .map(|e| e.as_usize() as u32)
                .collect(),
            group: f("group") as usize,
        }
    }
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    pub fn qkvg_rows(&self) -> usize {
        2 * self.q_dim() + 2 * self.kv_dim()
    }
}
