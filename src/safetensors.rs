use crate::json;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub file: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub len: usize,
}

pub struct SafeTensors {
    pub tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    pub fn open_dir(dir: &str) -> Result<SafeTensors, String> {
        let mut files: Vec<String> = std::fs::read_dir(dir)
            .map_err(|e| format!("{dir}: {e}"))?
            .filter_map(|e| e.ok())
            .map(|e| e.path().to_string_lossy().into_owned())
            .filter(|p| p.ends_with(".safetensors"))
            .collect();
        files.sort();
        let mut st = SafeTensors {
            tensors: HashMap::new(),
        };
        for f in files {
            st.add_file(&f)?;
        }
        Ok(st)
    }
    pub fn open_file(path: &str) -> Result<SafeTensors, String> {
        let mut st = SafeTensors {
            tensors: HashMap::new(),
        };
        st.add_file(path)?;
        Ok(st)
    }
    fn add_file(&mut self, path: &str) -> Result<(), String> {
        let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(n) as usize;
        let mut h = vec![0u8; n];
        f.read_exact(&mut h).map_err(|e| e.to_string())?;
        let hj = json::parse(std::str::from_utf8(&h).map_err(|e| e.to_string())?)?;
        let base = 8 + n as u64;
        for (k, v) in hj.as_obj() {
            if k == "__metadata__" {
                continue;
            }
            let offs = v.at("data_offsets").as_arr();
            let (a, b) = (offs[0].as_usize() as u64, offs[1].as_usize() as u64);
            self.tensors.insert(
                k.clone(),
                TensorInfo {
                    file: path.to_string(),
                    dtype: v.at("dtype").as_str().unwrap().to_string(),
                    shape: v
                        .at("shape")
                        .as_arr()
                        .iter()
                        .map(|x| x.as_usize())
                        .collect(),
                    start: base + a,
                    len: (b - a) as usize,
                },
            );
        }
        Ok(())
    }
    pub fn info(&self, name: &str) -> &TensorInfo {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("tensor {name} not found"))
    }
    pub fn read(&self, name: &str) -> Vec<u8> {
        let t = self.info(name);
        let mut f = File::open(&t.file).unwrap();
        f.seek(SeekFrom::Start(t.start)).unwrap();
        let mut v = vec![0u8; t.len];
        f.read_exact(&mut v).unwrap();
        v
    }
    pub fn read_f32(&self, name: &str) -> Vec<f32> {
        let t = self.info(name).clone();
        let b = self.read(name);
        match t.dtype.as_str() {
            "F32" => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "BF16" => b
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "F16" => b
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            d => panic!("read_f32: unsupported dtype {d} for {name}"),
        }
    }
}

pub fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_roundtrip() {
        for h in 0u16..=0xffff {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "h={h:#x} f={f}");
        }
    }
}
