#[derive(Clone, Copy, Debug)]
pub struct SamplerCfg {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}
impl Default for SamplerCfg {
    fn default() -> Self {
        SamplerCfg {
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
            seed: 0,
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerCfg,
    state: u64,
    idx: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(cfg: SamplerCfg) -> Sampler {
        let seed = if cfg.seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64
                | 1
        } else {
            cfg.seed
        };
        Sampler {
            cfg,
            state: seed,
            idx: Vec::with_capacity(1024),
        }
    }
    pub fn uniform(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let r = self.state.wrapping_mul(0x2545F4914F6CDD1D);
        (r >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn argmax(logits: &[f32]) -> u32 {
        let mut best = 0;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        best as u32
    }

    pub fn distribution(&mut self, logits: &[f32]) -> Vec<(u32, f32)> {
        let k = self.cfg.top_k.max(1).min(logits.len());
        top_k(logits, k, &mut self.idx);
        let t = self.cfg.temperature.max(1e-6);
        let m = self.idx[0].0;
        let mut probs: Vec<(u32, f32)> = self
            .idx
            .iter()
            .map(|&(v, i)| (i, ((v - m) / t).exp()))
            .collect();
        let s: f32 = probs.iter().map(|x| x.1).sum();
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (j, p) in probs.iter_mut().enumerate() {
            p.1 /= s;
            cum += p.1;
            if cum >= self.cfg.top_p {
                cut = j + 1;
                break;
            }
        }
        probs.truncate(cut);
        let s2: f32 = probs.iter().map(|x| x.1).sum();
        for p in probs.iter_mut() {
            p.1 /= s2;
        }
        probs
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.temperature <= 0.0 {
            return Self::argmax(logits);
        }
        let d = self.distribution(logits);
        let mut u = self.uniform();
        for &(t, p) in &d {
            if u < p {
                return t;
            }
            u -= p;
        }
        d.last().unwrap().0
    }
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn top_k(row: &[f32], k: usize, best: &mut Vec<(f32, u32)>) {
    best.clear();
    let mut thresh = f32::NEG_INFINITY;
    let scan = |best: &mut Vec<(f32, u32)>, thresh: &mut f32, base: usize, xs: &[f32]| {
        for (j, &x) in xs.iter().enumerate() {
            if best.len() < k || x > *thresh {
                let pos = best.partition_point(|b| b.0 >= x);
                best.insert(pos, (x, (base + j) as u32));
                if best.len() > k {
                    best.pop();
                }
                if best.len() == k {
                    *thresh = best[k - 1].0;
                }
            }
        }
    };
    let mut i = k.min(row.len());
    best.extend(
        row[..i]
            .iter()
            .enumerate()
            .map(|(j, &x)| (if x.is_nan() { f32::NEG_INFINITY } else { x }, j as u32)),
    );
    best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    if best.len() == k {
        thresh = best[k - 1].0;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let p = row.as_ptr();
        while i + 64 <= row.len() {
            let mut m = vld1q_f32(p.add(i));
            for j in 1..16 {
                m = vmaxq_f32(m, vld1q_f32(p.add(i + 4 * j)));
            }
            if !(vmaxvq_f32(m) <= thresh) {
                scan(best, &mut thresh, i, &row[i..i + 64]);
            }
            i += 64;
        }
    }
    scan(best, &mut thresh, i, &row[i..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(row: &[f32], k: usize) -> Vec<(f32, u32)> {
        let mut all: Vec<(f32, u32)> = row
            .iter()
            .enumerate()
            .filter(|x| !x.1.is_nan())
            .map(|(i, &x)| (x, i as u32))
            .collect();
        all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        all.truncate(k);
        all
    }

    fn row(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0
            })
            .collect()
    }

    #[test]
    fn top_k_matches_a_full_sort() {
        let mut best = vec![];
        for (n, k) in [
            (1000, 64),
            (202048, 64),
            (700, 16),
            (64, 64),
            (50, 64),
            (4096, 4096),
        ] {
            let r = row(n, n as u64);
            top_k(&r, k, &mut best);
            assert_eq!(best, reference(&r, k), "{n} {k}");
        }
    }

    #[test]
    fn a_nan_does_not_hide_the_rest_of_its_block() {
        let mut best = vec![];
        for at in [3usize, 70, 131, 500, 999] {
            let mut r = row(1000, 7);
            r[at] = f32::NAN;
            r[at + 1 - 2 * (at % 2)] = 50.0;
            top_k(&r, 8, &mut best);
            assert_eq!(best, reference(&r, 8), "{at}");
        }
    }
}
