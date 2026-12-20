#![allow(dead_code)]

use crate::json::{self, Json};
use crate::unicode_tables as uni;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    h: u64,
}

const FX_K: u64 = 0xf135_7aea_2e62_a9c5;

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.h = (self.h.rotate_left(26) ^ w).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut c = bytes.chunks_exact(8);
        for ch in &mut c {
            self.add(u64::from_le_bytes(ch.try_into().unwrap()));
        }
        let r = c.remainder();
        if !r.is_empty() {
            let mut buf = [0u8; 8];
            buf[..r.len()].copy_from_slice(r);
            self.add(u64::from_le_bytes(buf) ^ ((r.len() as u64) << 59));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.h;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

fn fx_map<K, V>(cap: usize) -> FxMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, Default::default())
}

fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable =
            (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    map
}

fn unicode_to_bytes() -> Vec<i16> {
    let mut inv = vec![-1i16; 0x144];
    for (b, c) in bytes_to_unicode().iter().enumerate() {
        inv[*c as usize] = b as i16;
    }
    inv
}

fn byte_level_to_bytes(s: &str, inv: &[i16]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
        let b = *inv.get(c as usize)?;
        if b < 0 {
            return None;
        }
        out.push(b as u8);
    }
    Some(out)
}

pub struct Tokenizer {
    vocab: FxMap<Box<[u8]>, u32>,
    id_bytes: Vec<Box<[u8]>>,
    merges: FxMap<u64, u64>,
    byte_ids: [u32; 256],
    specials: FxMap<Box<[u8]>, u32>,
    special_lens: Vec<usize>,
    special_first: [bool; 256],
    bos_id: Option<u32>,
}

impl Tokenizer {
    pub fn load(path: &str) -> Result<Tokenizer, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let root = json::parse(&text)?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Json) -> Result<Tokenizer, String> {
        let model = root.get("model").ok_or("tokenizer.json: missing 'model'")?;
        if model.get("type").and_then(|t| t.as_str()) != Some("BPE") {
            return Err("tokenizer.json: only BPE models are supported".into());
        }
        let inv = unicode_to_bytes();

        let vocab_json = model
            .get("vocab")
            .ok_or("tokenizer.json: missing model.vocab")?
            .as_obj();
        let mut vocab: FxMap<Box<[u8]>, u32> = fx_map(vocab_json.len());
        let mut by_str: FxMap<&str, u32> = fx_map(vocab_json.len());
        let mut id_bytes: Vec<Box<[u8]>> = Vec::new();
        for (tok, id) in vocab_json {
            let id = id.as_f64().ok_or("vocab id is not a number")? as u32;
            let bytes = byte_level_to_bytes(tok, &inv)
                .ok_or_else(|| format!("vocab token {tok:?} is not byte-level"))?;
            if id_bytes.len() <= id as usize {
                id_bytes.resize(id as usize + 1, Box::default());
            }
            id_bytes[id as usize] = bytes.clone().into_boxed_slice();
            vocab.insert(bytes.into_boxed_slice(), id);
            by_str.insert(tok.as_str(), id);
        }

        let mut byte_ids = [0u32; 256];
        for b in 0..256usize {
            byte_ids[b] = *vocab
                .get(&[b as u8][..])
                .ok_or_else(|| format!("byte {b:#x} missing from vocab"))?;
        }

        let merges_json = model.get("merges").map(|m| m.as_arr()).unwrap_or(&[]);
        let mut merges: FxMap<u64, u64> = fx_map(merges_json.len());
        let mut joined = String::new();
        for (rank, m) in merges_json.iter().enumerate() {
            let (a, b) = match m {
                Json::Arr(p) if p.len() == 2 => {
                    (p[0].as_str().unwrap_or(""), p[1].as_str().unwrap_or(""))
                }
                Json::Str(s) => s
                    .split_once(' ')
                    .ok_or_else(|| format!("bad merge {s:?}"))?,
                _ => return Err(format!("bad merge entry #{rank}")),
            };
            let ia = *by_str
                .get(a)
                .ok_or_else(|| format!("merge token {a:?} not in vocab"))?;
            let ib = *by_str
                .get(b)
                .ok_or_else(|| format!("merge token {b:?} not in vocab"))?;
            joined.clear();
            joined.push_str(a);
            joined.push_str(b);
            let inew = *by_str
                .get(joined.as_str())
                .ok_or_else(|| format!("merge result {joined:?} not in vocab"))?;
            merges.insert(
                ((ia as u64) << 32) | ib as u64,
                ((rank as u64) << 32) | inew as u64,
            );
        }

        let mut specials: FxMap<Box<[u8]>, u32> = fx_map(4096);
        let mut special_lens = Vec::new();
        let mut special_first = [false; 256];
        for t in root.get("added_tokens").map(|a| a.as_arr()).unwrap_or(&[]) {
            let content = t
                .get("content")
                .and_then(|c| c.as_str())
                .ok_or("added token without content")?;
            let id = t
                .get("id")
                .and_then(|i| i.as_f64())
                .ok_or("added token without id")? as u32;
            if content.is_empty() {
                continue;
            }
            if id_bytes.len() <= id as usize {
                id_bytes.resize(id as usize + 1, Box::default());
            }
            id_bytes[id as usize] = content.as_bytes().into();
            specials.insert(content.as_bytes().into(), id);
            special_first[content.as_bytes()[0] as usize] = true;
            if !special_lens.contains(&content.len()) {
                special_lens.push(content.len());
            }
        }
        special_lens.sort_unstable_by(|a, b| b.cmp(a));

        let mut bos_id = None;
        if let Some(pp) = root.get("post_processor")
            && let Some(first) = pp.get("single").map(|s| s.as_arr()).and_then(|s| s.first())
            && let Some(name) = first
                .get("SpecialToken")
                .and_then(|s| s.get("id"))
                .and_then(|s| s.as_str())
        {
            bos_id = specials.get(name.as_bytes()).copied();
        }

        Ok(Tokenizer {
            vocab,
            id_bytes,
            merges,
            byte_ids,
            specials,
            special_lens,
            special_first,
            bos_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_bytes.len()
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        if let Some(&id) = self.specials.get(s.as_bytes()) {
            return Some(id);
        }
        if let Some(b) = byte_level_to_bytes(s, &unicode_to_bytes())
            && let Some(&id) = self.vocab.get(&b[..])
        {
            return Some(id);
        }
        self.vocab.get(s.as_bytes()).copied()
    }

    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.id_bytes
            .get(id as usize)
            .map(|b| b.to_vec())
            .unwrap_or_default()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(b) = self.id_bytes.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn encode(&self, text: &str, add_bos: bool, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        if add_bos && let Some(b) = self.bos_id {
            out.push(b);
        }
        let mut scratch = Scratch::default();
        if !allow_special || self.specials.is_empty() {
            self.encode_plain(text, &mut out, &mut scratch);
            return out;
        }
        let bytes = text.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < bytes.len() {
            if self.special_first[bytes[i] as usize]
                && let Some((len, id)) = self.special_at(&bytes[i..])
            {
                self.encode_plain(&text[start..i], &mut out, &mut scratch);
                out.push(id);
                i += len;
                start = i;
                continue;
            }
            i += 1;
        }
        self.encode_plain(&text[start..], &mut out, &mut scratch);
        out
    }

    fn special_at(&self, b: &[u8]) -> Option<(usize, u32)> {
        for &l in &self.special_lens {
            if l <= b.len()
                && let Some(&id) = self.specials.get(&b[..l])
            {
                return Some((l, id));
            }
        }
        None
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>, s: &mut Scratch) {
        if text.is_empty() {
            return;
        }
        let mut pieces = std::mem::take(&mut s.pieces);
        pre_tokenize(text, &mut s.chars, &mut pieces);
        for &(a, b) in &pieces {
            self.bpe(&text.as_bytes()[a..b], out, s);
        }
        s.pieces = pieces;
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>, s: &mut Scratch) {
        if let Some(&id) = self.vocab.get(piece) {
            out.push(id);
            return;
        }
        let n = piece.len();
        let ids = &mut s.ids;
        let prev = &mut s.prev;
        let next = &mut s.next;
        ids.clear();
        prev.clear();
        next.clear();
        for (i, &b) in piece.iter().enumerate() {
            ids.push(self.byte_ids[b as usize]);
            prev.push(i as u32 as i32 - 1);
            next.push(if i + 1 < n { i as i32 + 1 } else { -1 });
        }
        let heap = &mut s.heap;
        heap.clear();
        let rank_of = |a: u32, b: u32| self.merges.get(&(((a as u64) << 32) | b as u64)).copied();
        for i in 0..n.saturating_sub(1) {
            if let Some(m) = rank_of(ids[i], ids[i + 1]) {
                heap.push(Reverse(((m >> 32) as u32, i as u32)));
            }
        }
        while let Some(Reverse((rank, pos))) = heap.pop() {
            let pos = pos as usize;
            if ids[pos] == u32::MAX || next[pos] < 0 {
                continue;
            }
            let nx = next[pos] as usize;
            let Some(m) = rank_of(ids[pos], ids[nx]) else {
                continue;
            };
            if (m >> 32) as u32 != rank {
                continue;
            }
            ids[pos] = m as u32;
            ids[nx] = u32::MAX;
            next[pos] = next[nx];
            if next[pos] >= 0 {
                prev[next[pos] as usize] = pos as i32;
            }
            if prev[pos] >= 0 {
                let p = prev[pos] as usize;
                if let Some(m) = rank_of(ids[p], ids[pos]) {
                    heap.push(Reverse(((m >> 32) as u32, p as u32)));
                }
            }
            if next[pos] >= 0
                && let Some(m) = rank_of(ids[pos], ids[next[pos] as usize])
            {
                heap.push(Reverse(((m >> 32) as u32, pos as u32)));
            }
        }
        let mut i = 0i32;
        while i >= 0 {
            out.push(ids[i as usize]);
            i = next[i as usize];
        }
    }
}

#[derive(Default)]
struct Scratch {
    chars: Vec<(char, u8, u32)>,
    pieces: Vec<(usize, usize)>,
    ids: Vec<u32>,
    prev: Vec<i32>,
    next: Vec<i32>,
    heap: BinaryHeap<Reverse<(u32, u32)>>,
}

fn ascii_flags(c: u8) -> u8 {
    match c {
        b'A'..=b'Z' => uni::UPPER,
        b'a'..=b'z' => uni::LOWER,
        b'0'..=b'9' => uni::NUM,
        b'\t' | b'\n' | 0x0B | 0x0C | b'\r' | b' ' => uni::SPACE,
        _ => 0,
    }
}

const CLS_A: u8 = uni::UPPER | uni::MODLO | uni::MARK;
const CLS_B: u8 = uni::LOWER | uni::MODLO | uni::MARK;
const CLS_L: u8 = uni::UPPER | uni::LOWER | uni::MODLO;

pub fn pre_tokenize_ranges(text: &str, pieces: &mut Vec<(usize, usize)>) {
    let mut chars = Vec::new();
    pre_tokenize(text, &mut chars, pieces);
}

fn pre_tokenize(text: &str, chars: &mut Vec<(char, u8, u32)>, pieces: &mut Vec<(usize, usize)>) {
    chars.clear();
    pieces.clear();
    for (off, c) in text.char_indices() {
        let f = if c.is_ascii() {
            ascii_flags(c as u8)
        } else {
            uni::flags(c)
        };
        chars.push((c, f, off as u32));
    }
    let n = chars.len();
    let off = |i: usize| {
        if i < n {
            chars[i].2 as usize
        } else {
            text.len()
        }
    };
    let m = Matcher { c: chars };
    let mut i = 0;
    let mut gap_start = 0;
    while i < n {
        match m.match_at(i) {
            Some(e) => {
                if gap_start < i {
                    pieces.push((off(gap_start), off(i)));
                }
                pieces.push((off(i), off(e)));
                i = e;
                gap_start = e;
            }
            None => i += 1,
        }
    }
    if gap_start < n {
        pieces.push((off(gap_start), text.len()));
    }
}

struct Matcher<'a> {
    c: &'a [(char, u8, u32)],
}

impl Matcher<'_> {
    #[inline]
    fn ch(&self, i: usize) -> char {
        self.c[i].0
    }
    #[inline]
    fn has(&self, i: usize, cls: u8) -> bool {
        i < self.c.len() && self.c[i].1 & cls != 0
    }
    #[inline]
    fn is_prefix(&self, i: usize) -> bool {
        i < self.c.len()
            && !matches!(self.ch(i), '\r' | '\n')
            && self.c[i].1 & (CLS_L | uni::NUM) == 0
    }
    #[inline]
    fn is_punct(&self, i: usize) -> bool {
        i < self.c.len() && self.c[i].1 & (CLS_L | uni::NUM | uni::SPACE) == 0
    }
    #[inline]
    fn is_crlf(&self, i: usize) -> bool {
        i < self.c.len() && matches!(self.ch(i), '\r' | '\n')
    }
    #[inline]
    fn run(&self, mut i: usize, cls: u8) -> usize {
        while self.has(i, cls) {
            i += 1;
        }
        i
    }

    fn contraction(&self, i: usize) -> usize {
        if i >= self.c.len() || self.ch(i) != '\'' {
            return i;
        }
        let fold = |j: usize| -> char {
            if j >= self.c.len() {
                return '\0';
            }
            match self.ch(j) {
                '\u{17F}' => 's',
                c => c.to_ascii_lowercase(),
            }
        };
        let (a, b) = (fold(i + 1), fold(i + 2));
        match a {
            's' | 't' | 'm' | 'd' => i + 2,
            'r' | 'v' if b == 'e' => i + 3,
            'l' if b == 'l' => i + 3,
            _ => i,
        }
    }

    fn match_at(&self, i: usize) -> Option<usize> {
        let n = self.c.len();
        let starts: [Option<usize>; 2] =
            [if self.is_prefix(i) { Some(i + 1) } else { None }, Some(i)];

        for p in starts.iter().flatten().copied() {
            let a_end = self.run(p, CLS_A);
            let mut q = a_end;
            loop {
                if self.has(q, CLS_B) {
                    return Some(self.contraction(self.run(q, CLS_B)));
                }
                if q == p {
                    break;
                }
                q -= 1;
            }
        }
        for p in starts.iter().flatten().copied() {
            let a_end = self.run(p, CLS_A);
            if a_end > p {
                return Some(self.contraction(self.run(a_end, CLS_B)));
            }
        }
        if self.has(i, uni::NUM) {
            let mut e = i + 1;
            while e < i + 3 && self.has(e, uni::NUM) {
                e += 1;
            }
            return Some(e);
        }
        let p = if self.ch(i) == ' ' && self.is_punct(i + 1) {
            Some(i + 1)
        } else if self.is_punct(i) {
            Some(i)
        } else {
            None
        };
        if let Some(p) = p {
            let mut e = p;
            while self.is_punct(e) {
                e += 1;
            }
            while e < n && matches!(self.ch(e), '\r' | '\n' | '/') {
                e += 1;
            }
            return Some(e);
        }
        if !self.has(i, uni::SPACE) {
            return None;
        }
        let ws_end = self.run(i, uni::SPACE);
        let mut q = ws_end;
        while q > i {
            q -= 1;
            if self.is_crlf(q) {
                let mut e = q;
                while self.is_crlf(e) {
                    e += 1;
                }
                return Some(e);
            }
        }
        if ws_end == n || ws_end - i == 1 {
            Some(ws_end)
        } else {
            Some(ws_end - 1)
        }
    }
}

#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        if let Some(b) = tok.id_bytes.get(id as usize) {
            self.pending.extend_from_slice(b);
        }
        self.drain(false)
    }

    pub fn flush(&mut self) -> String {
        self.drain(true)
    }

    fn drain(&mut self, finish: bool) -> String {
        let mut out = String::new();
        let mut start = 0;
        loop {
            match std::str::from_utf8(&self.pending[start..]) {
                Ok(s) => {
                    out.push_str(s);
                    start = self.pending.len();
                    break;
                }
                Err(e) => {
                    let ok = start + e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[start..ok]).unwrap());
                    match e.error_len() {
                        Some(len) => {
                            out.push('\u{FFFD}');
                            start = ok + len;
                        }
                        None => {
                            start = ok;
                            if finish {
                                out.push('\u{FFFD}');
                                start = self.pending.len();
                            }
                            break;
                        }
                    }
                }
            }
        }
        self.pending.drain(..start);
        out
    }
}
