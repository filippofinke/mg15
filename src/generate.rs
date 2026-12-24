use crate::engine::{Engine, Kept, MAX_T, Path};
use crate::sampler::Sampler;
use std::time::Instant;

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub prefill_s: f64,
    pub gen_tokens: usize,
    pub decode_s: f64,
    pub forward_passes: usize,
    pub decode_gpu_s: f64,
    pub sample_s: f64,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_s: f64,
}
impl Stats {
    pub fn prefill_tps(&self) -> f64 {
        (self.prompt_tokens - self.reused_tokens) as f64 / self.prefill_s.max(1e-9)
    }
    pub fn decode_tps(&self) -> f64 {
        self.gen_tokens as f64 / self.decode_s.max(1e-9)
    }
}

fn reading(done: usize, new: usize, cached: usize, t0: Instant) {
    crate::live::status(|| {
        let rate = match t0.elapsed().as_secs_f64() {
            s if done > 0 && s > 0.0 => format!(", {:.0} tok/s", done as f64 / s),
            _ => String::new(),
        };
        let kept = if cached > 0 {
            format!(" ({cached} already cached)")
        } else {
            String::new()
        };
        format!("reading the prompt: {done} of {new} tokens{kept}{rate}")
    });
}

struct Chat {
    id: u64,
    tokens: Vec<u32>,
    kept: Kept,
    used: u64,
}

pub struct Session {
    pub cached: Vec<u32>,
    pub tuner: Option<Tuner>,
    pub room: f64,
    chats: Vec<Chat>,
    live: Option<u64>,
    asked: usize,
    dirty: bool,
    clock: u64,
}

const ANCHOR_MIN: usize = 2048;

fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub const MAX_DRAFT: usize = crate::dflash::BLOCK - 1;
const PLANS: [usize; 4] = [1, 3, 7, MAX_DRAFT];
const PLAN_TOK: [f64; 4] = [1.6, 2.1, 2.6, 3.0];
const CONF_EDGES: [f32; 7] = [0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999];
const CONF_PRIOR: [f64; 8] = [0.15, 0.27, 0.40, 0.56, 0.71, 0.81, 0.93, 0.99];
const CONF_PRIOR_N: f64 = 16.0;
const CONF_DECAY: f64 = 0.995;
const TAIL_PRIOR: (f64, f64) = (16.0, 8.0);
const TAIL_DECAY: f64 = 0.98;
const RATE_PRIOR_N: f64 = 4.0;
const RATE_DECAY: f64 = 0.95;
const LOAD_GAIN: f64 = 0.15;
const EXPLORE_EVERY: usize = 16;

struct Costs {
    plain: f64,
    pass: (f64, f64),
    draft: [f64; 4],
}

const NPU_COSTS: Costs = Costs {
    plain: 51.0,
    pass: (57.5, 1.07),
    draft: [14.0; 4],
};
const GPU_COSTS: Costs = Costs {
    plain: 51.5,
    pass: (44.0, 6.6),
    draft: [8.0, 14.0, 14.0, 26.5],
};

pub struct Tuner {
    costs: &'static Costs,
    opts: &'static [usize],
    tried: [f64; 8],
    ok: [f64; 8],
    opt_tok: [f64; 4],
    opt_ms: [f64; 4],
    tok: f64,
    ms: f64,
    tail: (f64, f64),
    load: f64,
    cur: Option<(usize, bool)>,
    fixed: Option<usize>,
    pub steps: usize,
}

fn conf_bin(c: f32) -> usize {
    CONF_EDGES
        .iter()
        .position(|&e| c < e)
        .unwrap_or(CONF_EDGES.len())
}

impl Tuner {
    pub fn new(npu: bool) -> Tuner {
        let mut t = Tuner {
            costs: if npu { &NPU_COSTS } else { &GPU_COSTS },
            opts: if npu { &[3] } else { &[0, 1, 2] },
            tried: [CONF_PRIOR_N; 8],
            ok: CONF_PRIOR.map(|p| p * CONF_PRIOR_N),
            opt_tok: PLAN_TOK.map(|x| x * RATE_PRIOR_N),
            opt_ms: [0.0; 4],
            tok: 0.0,
            ms: 0.0,
            tail: TAIL_PRIOR,
            load: 1.0,
            cur: None,
            fixed: std::env::var("MG15_DLEN").ok().and_then(|v| v.parse().ok()),
            steps: 0,
        };
        for i in 0..PLANS.len() {
            t.opt_ms[i] = RATE_PRIOR_N * (t.costs.draft[i] + t.pass(PLANS[i].min(5) + 1));
        }
        let top = *t.opts.last().unwrap();
        t.tok = 2.0 * t.opt_tok[top];
        t.ms = 2.0 * t.opt_ms[top];
        t
    }
    fn pass(&self, rows: usize) -> f64 {
        if rows <= 1 {
            self.costs.plain
        } else {
            self.costs.pass.0 + self.costs.pass.1 * rows as f64
        }
    }
    pub fn model_ms(&self, len: usize) -> (f64, f64) {
        (
            self.cur.map(|(i, _)| self.costs.draft[i]).unwrap_or(0.0),
            self.pass(len + 1),
        )
    }
    pub fn plan(&mut self, cap: usize) -> usize {
        self.steps += 1;
        if let Some(f) = self.fixed {
            let len = f.min(cap);
            self.cur = PLANS
                .iter()
                .position(|&l| l >= len)
                .filter(|_| len > 0)
                .map(|i| (i, false));
            return len;
        }
        let rate = |i: usize| self.opt_tok[i] / self.opt_ms[i];
        let mut best: Option<usize> = None;
        for k in 0..self.opts.len() {
            if rate(self.opts[k])
                > best
                    .map(|b| rate(self.opts[b]))
                    .unwrap_or(1.0 / self.costs.plain)
            {
                best = Some(k);
            }
        }
        if self.steps.is_multiple_of(EXPLORE_EVERY) {
            let turn = self.steps / EXPLORE_EVERY;
            best = match best {
                None => Some(turn % self.opts.len()),
                Some(k) if turn.is_multiple_of(2) && k + 1 < self.opts.len() => Some(k + 1),
                Some(k) if turn % 2 == 1 && k > 0 => Some(k - 1),
                other => other,
            };
        }
        let len = best.map(|k| PLANS[self.opts[k]].min(cap)).unwrap_or(0);
        self.cur = best
            .filter(|_| len > 0)
            .map(|k| (self.opts[k], PLANS[self.opts[k]] <= cap));
        len
    }
    pub fn trim(&self, conf: &[f32]) -> usize {
        if self.fixed.is_some() {
            return conf.len();
        }
        let (a, b) = self.costs.pass;
        let per_ms = self.load * self.tok / self.ms;
        let first = per_ms * (a + 2.0 * b - self.costs.plain).max(b);
        let next = per_ms * b;
        let mut cum = 1.0;
        let mut len = 0;
        for (i, &c) in conf.iter().enumerate() {
            let k = conf_bin(c);
            cum *= self.ok[k] / self.tried[k];
            let keep = if i == 0 {
                cum * (1.0 + self.tail.0 / self.tail.1) >= first
            } else {
                cum >= next
            };
            if !keep {
                break;
            }
            len = i + 1;
        }
        len
    }
    pub fn record(&mut self, len: usize, acc: usize, conf: &[f32], draft_ms: f64, pass_ms: f64) {
        let (dm, pm) = self.model_ms(len);
        let pred = self.load * (dm + pm);
        let total = (draft_ms + pass_ms).clamp(0.5 * pred, 2.0 * pred);
        let got = (1 + acc) as f64;
        self.tok = RATE_DECAY * self.tok + got;
        self.ms = RATE_DECAY * self.ms + total;
        if let Some((i, true)) = self.cur {
            self.opt_tok[i] = RATE_DECAY * self.opt_tok[i] + got;
            self.opt_ms[i] = RATE_DECAY * self.opt_ms[i] + total / self.load;
        }
        self.load = (self.load * (1.0 + LOAD_GAIN * (total / pred - 1.0))).clamp(0.25, 16.0);
        if acc > 0 {
            self.tail = (
                TAIL_DECAY * self.tail.0 + (acc - 1) as f64,
                TAIL_DECAY * self.tail.1 + 1.0,
            );
        }
        for (i, &c) in conf.iter().enumerate().take(len.min(acc + 1)) {
            let k = conf_bin(c);
            self.tried[k] = CONF_DECAY * self.tried[k] + 1.0;
            self.ok[k] = CONF_DECAY * self.ok[k] + if i < acc { 1.0 } else { 0.0 };
        }
    }
}

impl Session {
    pub fn new() -> Self {
        Session {
            cached: vec![],
            tuner: None,
            room: 0.0,
            chats: vec![],
            live: None,
            asked: 0,
            dirty: false,
            clock: 0,
        }
    }

    fn held(&self) -> f64 {
        self.chats
            .iter()
            .map(|c| c.kept.bytes() + (c.tokens.len() * 4) as f64)
            .sum()
    }

    fn park(&mut self, eng: &mut Engine, hold: Option<u64>) -> usize {
        if !self.dirty || self.cached.is_empty() {
            return 0;
        }
        self.dirty = false;
        let own = self
            .live
            .and_then(|id| self.chats.iter().position(|c| c.id == id));
        let (i, same) = match own {
            Some(i) => (i, shared(&self.chats[i].tokens, &self.cached)),
            None => {
                let near = self
                    .chats
                    .iter()
                    .map(|c| (shared(&c.tokens, &self.cached), c))
                    .max_by_key(|x| x.0);
                let (same, kept) = match near {
                    Some((s, c)) => (s, c.kept.fork(s)),
                    None => (0, Kept::default()),
                };
                self.chats.push(Chat {
                    id: self.clock,
                    tokens: vec![],
                    kept,
                    used: 0,
                });
                self.live = Some(self.clock);
                (self.chats.len() - 1, same)
            }
        };
        let c = &mut self.chats[i];
        eng.park(&mut c.kept, same, self.cached.len());
        let len = c.kept.len();
        c.tokens.clear();
        c.tokens.extend_from_slice(&self.cached[..len]);
        c.used = self.clock;
        if len == 0 {
            self.chats.remove(i);
        }
        while self.held() > self.room {
            let old = self
                .chats
                .iter()
                .enumerate()
                .filter(|(_, c)| Some(c.id) != hold)
                .min_by_key(|(_, c)| c.used)
                .map(|(i, _)| i);
            let Some(i) = old else { break };
            let gone = self.chats.remove(i);
            if self.live == Some(gone.id) {
                self.live = None;
            }
            crate::live::note(format!(
                "dropped a kept chat to make room: {} tokens",
                gone.tokens.len()
            ));
        }
        len
    }

    fn settle(&mut self, eng: &mut Engine, prompt: &[u32]) -> (usize, usize) {
        let top = prompt.len() - 1;
        let here = shared(&self.cached, prompt).min(top);
        if self.room <= 0.0 {
            return (eng.resume_point(here), 0);
        }
        self.clock += 1;
        let mut parked = 0;
        if here + 1 < self.asked {
            parked = self.park(eng, None);
            self.live = None;
        }
        let pick = |s: &Session| {
            s.chats
                .iter()
                .map(|c| (c.kept.at(shared(&c.tokens, prompt).min(top)), c.id))
                .max()
        };
        if let Some((far, id)) = pick(self)
            && far > eng.reach(here)
        {
            parked += self.park(eng, Some(id));
        }
        let at = match pick(self) {
            Some((far, id)) if far > eng.reach(here) => {
                let c = self.chats.iter_mut().find(|c| c.id == id).unwrap();
                eng.bring(&c.kept, shared(&c.tokens, &self.cached), far);
                c.used = self.clock;
                self.cached.clear();
                self.cached.extend_from_slice(&c.tokens[..far]);
                self.live = (far == c.tokens.len()).then_some(id);
                far
            }
            _ => eng.resume_point(here),
        };
        let fork = match self.live {
            None => self
                .chats
                .iter()
                .map(|c| shared(&c.tokens, prompt).min(top))
                .max()
                .unwrap_or(0),
            Some(_) => 0,
        };
        if parked > 0 || at > here {
            let gb = self.held() / 1e9;
            let n = self.chats.len();
            crate::live::note(match (parked, at > here) {
                (0, _) => format!("picked up a kept chat at {at} tokens ({n} kept, {gb:.1} GB)"),
                (p, true) => format!(
                    "switched chats: kept {p} tokens, picked up at {at} ({n} kept, {gb:.1} GB)"
                ),
                (p, false) => {
                    format!("new chat, kept the last one: {p} tokens ({n} kept, {gb:.1} GB)")
                }
            });
        }
        self.asked = prompt.len();
        self.dirty = true;
        (
            at,
            if fork >= at && fork >= ANCHOR_MIN {
                fork
            } else {
                0
            },
        )
    }

    pub fn generate_spec(
        &mut self,
        eng: &mut Engine,
        prompt: &[u32],
        sampler: &mut Sampler,
        max_new: usize,
        stop: &[u32],
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Stats {
        let mut st = Stats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let (common, anchor) = self.settle(eng, prompt);
        st.reused_tokens = common;
        self.cached.truncate(common);
        let t0 = Instant::now();
        let greedy = sampler.cfg.temperature <= 0.0;
        let mut pos = common;
        if pos == anchor {
            eng.snapshot(pos, true);
        }
        reading(0, prompt.len() - common, common, t0);
        while pos < prompt.len() {
            let mut b = (prompt.len() - pos).min(MAX_T);
            if pos < anchor && anchor < pos + b {
                b = anchor - pos;
            }
            let last = pos + b == prompt.len();
            let path = if b >= eng.gemm_min_t {
                Path::Gemm
            } else {
                Path::Matvec
            };
            eng.want_argmax = false;
            eng.forward_pass(&prompt[pos..pos + b], pos, if last { 1 } else { 0 }, path);
            st.forward_passes += 1;
            pos += b;
            if pos == anchor {
                eng.snapshot(pos, true);
            }
            reading(pos - common, prompt.len() - common, common, t0);
        }
        eng.snapshot(prompt.len() - 1, false);
        self.cached.extend_from_slice(&prompt[common..]);
        st.prefill_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let tlog = std::env::var("MG15_TLOG").is_ok();
        let tsim = std::env::var("MG15_TSIM").is_ok();
        let npu = eng.npu;
        let tuner = self.tuner.get_or_insert_with(|| Tuner::new(npu));
        let mut next = sampler.sample(eng.logits_row(0));
        'outer: loop {
            st.gen_tokens += 1;
            let go = on_token(next);
            if stop.contains(&next)
                || !go
                || st.gen_tokens >= max_new
                || self.cached.len() + 2 >= eng.max_ctx
            {
                break;
            }
            let n = self.cached.len();
            let cap = crate::dflash::BLOCK
                .saturating_sub(1)
                .min(max_new - st.gen_tokens)
                .min(eng.max_ctx - n - 2);
            let plan = tuner.plan(cap);
            let td = Instant::now();
            let draft = if plan > 0 {
                Some(eng.draft_block(
                    next,
                    n,
                    plan,
                    if greedy { None } else { Some(&mut *sampler) },
                ))
            } else {
                None
            };
            st.draft_s += td.elapsed().as_secs_f64();
            let draft_ms = if tsim {
                tuner.model_ms(0).0
            } else {
                td.elapsed().as_secs_f64() * 1e3
            };
            let draft_gpu = if plan > 0 { eng.last_gpu_ms } else { 0.0 };
            let len = draft.as_ref().map(|d| tuner.trim(&d.conf)).unwrap_or(0);
            let tv = Instant::now();
            let Some(draft) = draft.filter(|_| len > 0) else {
                eng.forward_pass(&[next], n, 1, Path::Matvec);
                st.decode_gpu_s += eng.last_gpu_ms / 1e3;
                st.forward_passes += 1;
                self.cached.push(next);
                let ts = Instant::now();
                next = sampler.sample(eng.logits_row(0));
                st.sample_s += ts.elapsed().as_secs_f64();
                let pass_ms = if tsim {
                    tuner.model_ms(0).1
                } else {
                    tv.elapsed().as_secs_f64() * 1e3
                };
                if tlog {
                    eprintln!(
                        "step {:3} plan {plan:2} len  0 acc  0 draft {draft_ms:6.2} dgpu {draft_gpu:6.2} verify {pass_ms:6.2} vgpu {:6.2} total {:6.2}",
                        tuner.steps,
                        eng.last_gpu_ms,
                        draft_ms + pass_ms
                    );
                }
                tuner.record(0, 0, &[], draft_ms, pass_ms);
                continue;
            };
            let mut toks = [0u32; crate::dflash::BLOCK];
            toks[0] = next;
            toks[1..=len].copy_from_slice(&draft.tokens[..len]);
            eng.want_argmax = greedy;
            let vpath = if !eng.npu
                && len < crate::engine::MV_MAX_B
                && (len < 4 || !eng.pipes.mvh.is_empty())
            {
                Path::Matvec
            } else {
                Path::Gemm
            };
            eng.forward_pass(&toks[..len + 1], n, len + 1, vpath);
            eng.want_argmax = false;
            st.decode_gpu_s += eng.last_gpu_ms / 1e3;
            st.forward_passes += 1;
            st.drafted += len;
            let ts = Instant::now();
            let (acc, bonus) = if greedy {
                let am = eng.argmax_rows(len + 1);
                let a = draft.tokens[..len]
                    .iter()
                    .zip(&am)
                    .take_while(|(d, t)| d == t)
                    .count();
                (a, am[a])
            } else {
                let mut a = 0;
                let mut bonus = None;
                while a < len {
                    let p = sampler.distribution(eng.logits_row(a));
                    let d = draft.tokens[a];
                    let pd = p.iter().find(|x| x.0 == d).map(|x| x.1).unwrap_or(0.0);
                    let qd = draft.q[a]
                        .iter()
                        .find(|x| x.0 == d)
                        .map(|x| x.1)
                        .unwrap_or(1.0);
                    if sampler.uniform() < (pd / qd).min(1.0) {
                        a += 1;
                        continue;
                    }
                    let resid: Vec<(u32, f32)> = p
                        .iter()
                        .map(|&(id, pp)| {
                            (
                                id,
                                (pp - draft.q[a]
                                    .iter()
                                    .find(|x| x.0 == id)
                                    .map(|x| x.1)
                                    .unwrap_or(0.0))
                                .max(0.0),
                            )
                        })
                        .collect();
                    let z: f32 = resid.iter().map(|x| x.1).sum();
                    let pick = if z > 0.0 { resid } else { p };
                    let z: f32 = pick.iter().map(|x| x.1).sum();
                    let mut u = sampler.uniform() * z;
                    let mut tok = pick.last().unwrap().0;
                    for &(id, pp) in &pick {
                        if u < pp {
                            tok = id;
                            break;
                        }
                        u -= pp;
                    }
                    bonus = Some(tok);
                    break;
                }
                let b = bonus.unwrap_or_else(|| sampler.sample(eng.logits_row(len)));
                (a, b)
            };
            st.sample_s += ts.elapsed().as_secs_f64();
            st.accepted += acc;
            self.cached.push(next);
            let pass_ms = if tsim {
                tuner.model_ms(len).1
            } else {
                tv.elapsed().as_secs_f64() * 1e3
            };
            if tlog {
                eprintln!(
                    "step {:3} plan {plan:2} len {len:2} acc {acc:2} draft {draft_ms:6.2} dgpu {draft_gpu:6.2} verify {pass_ms:6.2} vgpu {:6.2} total {:6.2}",
                    tuner.steps,
                    eng.last_gpu_ms,
                    draft_ms + pass_ms
                );
                let c: Vec<String> = draft.conf.iter().map(|x| format!("{x:.4}")).collect();
                eprintln!("conf {acc} {}", c.join(" "));
            }
            tuner.record(len, acc, &draft.conf, draft_ms, pass_ms);
            for &d in &draft.tokens[..acc] {
                self.cached.push(d);
                st.gen_tokens += 1;
                let go = on_token(d);
                if stop.contains(&d) || !go || st.gen_tokens >= max_new {
                    break 'outer;
                }
            }
            next = bonus;
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        st
    }

    pub fn generate(
        &mut self,
        eng: &mut Engine,
        prompt: &[u32],
        sampler: &mut Sampler,
        max_new: usize,
        stop: &[u32],
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Stats {
        if eng.draft.is_some() {
            return self.generate_spec(eng, prompt, sampler, max_new, stop, on_token);
        }
        let mut st = Stats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let (common, anchor) = self.settle(eng, prompt);
        st.reused_tokens = common;
        self.cached.truncate(common);
        let t0 = Instant::now();
        let mut pos = common;
        if pos == anchor {
            eng.snapshot(pos, true);
        }
        reading(0, prompt.len() - common, common, t0);
        while pos < prompt.len() {
            let mut b = (prompt.len() - pos).min(MAX_T);
            if pos < anchor && anchor < pos + b {
                b = anchor - pos;
            }
            let last = pos + b == prompt.len();
            let path = if b >= eng.gemm_min_t {
                Path::Gemm
            } else {
                Path::Matvec
            };
            eng.forward_pass(&prompt[pos..pos + b], pos, if last { 1 } else { 0 }, path);
            pos += b;
            if pos == anchor {
                eng.snapshot(pos, true);
            }
            reading(pos - common, prompt.len() - common, common, t0);
        }
        eng.snapshot(prompt.len() - 1, false);
        st.forward_passes += 1;
        self.cached.extend_from_slice(&prompt[common..]);
        st.prefill_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let ts = Instant::now();
        let mut next = sampler.sample(eng.logits_row(0));
        st.sample_s += ts.elapsed().as_secs_f64();
        loop {
            st.gen_tokens += 1;
            let go = on_token(next);
            if stop.contains(&next)
                || !go
                || st.gen_tokens >= max_new
                || self.cached.len() + 1 >= eng.max_ctx
            {
                break;
            }
            let pos = self.cached.len();
            eng.forward(&[next], pos, 1);
            st.decode_gpu_s += eng.last_gpu_ms / 1e3;
            st.forward_passes += 1;
            self.cached.push(next);
            let ts = Instant::now();
            next = sampler.sample(eng.logits_row(0));
            st.sample_s += ts.elapsed().as_secs_f64();
        }
        st.decode_s = t1.elapsed().as_secs_f64();
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(t: &mut Tuner, conf: f32, accepted: bool, slow: f64) -> (usize, usize) {
        let plan = t.plan(MAX_DRAFT);
        let confs = vec![conf; plan];
        let len = t.trim(&confs);
        let (draft, pass) = t.model_ms(len);
        t.record(
            len,
            if accepted { len } else { 0 },
            &confs,
            draft * slow,
            pass * slow,
        );
        (plan, len)
    }

    #[test]
    fn perfect_drafts_are_always_checked_in_full() {
        let mut t = Tuner::new(true);
        for _ in 0..500 {
            assert_eq!(step(&mut t, 0.9999, true, 1.0), (MAX_DRAFT, MAX_DRAFT));
        }
    }

    #[test]
    fn checking_resumes_after_contention() {
        let mut t = Tuner::new(true);
        for _ in 0..30 {
            step(&mut t, 0.9999, true, 2.5);
        }
        for _ in 0..60 {
            step(&mut t, 0.1, false, 2.5);
        }
        let full = (0..300)
            .filter(|_| step(&mut t, 0.9999, true, 1.0).1 == MAX_DRAFT)
            .count();
        assert!(full >= 250, "{full}");
    }

    #[test]
    fn one_stalled_step_does_not_stop_drafting() {
        let mut t = Tuner::new(true);
        for _ in 0..100 {
            step(&mut t, 0.9, true, 1.0);
        }
        step(&mut t, 0.9, true, 60.0);
        for _ in 0..40 {
            assert_eq!(step(&mut t, 0.9, true, 1.0).0, MAX_DRAFT);
        }
    }

    #[test]
    fn slow_machine_still_falls_back_to_plain_decoding() {
        let mut t = Tuner::new(true);
        for _ in 0..1600 {
            step(&mut t, 0.9999, true, 1.35);
        }
        for _ in 0..100 {
            step(&mut t, 0.1, false, 1.35);
        }
        let plain = (0..160)
            .filter(|_| step(&mut t, 0.1, false, 1.35).0 == 0)
            .count();
        assert_eq!(plain, 150);
    }

    #[test]
    fn gpu_only_probes_every_block_size() {
        let mut t = Tuner::new(false);
        let mut seen = [false; MAX_DRAFT + 1];
        for _ in 0..400 {
            seen[step(&mut t, 0.1, false, 1.0).0] = true;
        }
        assert!(seen[0] && seen[1] && seen[3] && seen[7] && !seen[MAX_DRAFT]);
    }

    #[test]
    fn a_capped_plan_leaves_the_rates_alone() {
        let mut t = Tuner::new(true);
        let before = (t.opt_tok, t.opt_ms);
        for _ in 0..50 {
            let plan = t.plan(1);
            t.record(0, 0, &[], 14.0, 51.0);
            assert_eq!(plan, 1);
        }
        assert_eq!(before, (t.opt_tok, t.opt_ms));
    }
}
