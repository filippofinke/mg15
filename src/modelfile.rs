use crate::json::{self, Json};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

pub const MAGIC: &[u8; 8] = b"GLIMMER1";
pub const DATA_ALIGN: u64 = 16384;
pub const TENSOR_ALIGN: u64 = 4096;

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
}

pub struct Writer {
    file: File,
    entries: Vec<Entry>,
    data_start: u64,
    cursor: u64,
    header_reserve: u64,
}

impl Writer {
    pub fn create(path: &str, header_reserve: u64) -> Writer {
        let file = File::create(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let data_start = (16 + header_reserve).div_ceil(DATA_ALIGN) * DATA_ALIGN;
        Writer {
            file,
            entries: vec![],
            data_start,
            cursor: 0,
            header_reserve,
        }
    }
    pub fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
        self.cursor = self.cursor.div_ceil(TENSOR_ALIGN) * TENSOR_ALIGN;
        self.file
            .seek(SeekFrom::Start(self.data_start + self.cursor))
            .unwrap();
        self.file.write_all(bytes).unwrap();
        self.entries.push(Entry {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            offset: self.cursor,
            nbytes: bytes.len() as u64,
        });
        self.cursor += bytes.len() as u64;
    }
    pub fn add_f32(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.add(name, "f32", shape, &b);
    }
    pub fn finish(mut self, config: Json, meta: Json) {
        let tensors = Json::Arr(
            self.entries
                .iter()
                .map(|e| {
                    Json::Obj(vec![
                        ("name".into(), Json::Str(e.name.clone())),
                        ("dtype".into(), Json::Str(e.dtype.clone())),
                        (
                            "shape".into(),
                            Json::Arr(e.shape.iter().map(|&s| Json::Num(s as f64)).collect()),
                        ),
                        ("offset".into(), Json::Num(e.offset as f64)),
                        ("nbytes".into(), Json::Num(e.nbytes as f64)),
                    ])
                })
                .collect(),
        );
        let total = self.cursor.div_ceil(DATA_ALIGN) * DATA_ALIGN;
        let mut meta = meta;
        if let Json::Obj(o) = &mut meta {
            o.push(("data_start".into(), Json::Num(self.data_start as f64)));
        }
        let header = Json::Obj(vec![
            ("config".into(), config),
            ("meta".into(), meta),
            ("data_bytes".into(), Json::Num(total as f64)),
            ("tensors".into(), tensors),
        ])
        .to_string();
        assert!(
            (header.len() as u64) <= self.header_reserve,
            "header too large: {}",
            header.len()
        );
        self.file.set_len(self.data_start + total).unwrap();
        self.file.seek(SeekFrom::Start(0)).unwrap();
        self.file.write_all(MAGIC).unwrap();
        self.file
            .write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        self.file.write_all(header.as_bytes()).unwrap();
        self.file.sync_all().unwrap();
    }
}

pub struct ModelFile {
    pub path: String,
    pub config: Json,
    pub meta: Json,
    pub entries: HashMap<String, Entry>,
    pub data_start: u64,
    pub data_bytes: u64,
}

impl ModelFile {
    pub fn open(path: &str) -> Result<ModelFile, String> {
        let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut m = [0u8; 16];
        f.read_exact(&mut m).map_err(|e| e.to_string())?;
        if &m[0..8] != MAGIC {
            return Err(format!("{path}: not a .glim file"));
        }
        let hl = u64::from_le_bytes(m[8..16].try_into().unwrap());
        let mut h = vec![0u8; hl as usize];
        f.read_exact(&mut h).map_err(|e| e.to_string())?;
        let j = json::parse(std::str::from_utf8(&h).map_err(|e| e.to_string())?)?;
        let mut entries = HashMap::new();
        for t in j.at("tensors").as_arr() {
            let e = Entry {
                name: t.at("name").as_str().unwrap().to_string(),
                dtype: t.at("dtype").as_str().unwrap().to_string(),
                shape: t
                    .at("shape")
                    .as_arr()
                    .iter()
                    .map(|x| x.as_usize())
                    .collect(),
                offset: t.at("offset").as_usize() as u64,
                nbytes: t.at("nbytes").as_usize() as u64,
            };
            entries.insert(e.name.clone(), e);
        }
        let data_start = (16 + hl).div_ceil(DATA_ALIGN) * DATA_ALIGN;
        let data_start = j
            .at("meta")
            .get("data_start")
            .map(|v| v.as_usize() as u64)
            .unwrap_or(data_start);
        Ok(ModelFile {
            path: path.to_string(),
            config: j.at("config").clone(),
            meta: j.at("meta").clone(),
            data_bytes: j.at("data_bytes").as_usize() as u64,
            entries,
            data_start,
        })
    }
    pub fn entry(&self, name: &str) -> &Entry {
        self.entries
            .get(name)
            .unwrap_or_else(|| panic!("tensor {name} missing in {}", self.path))
    }

    pub fn read_data_into(&self, dst: &mut [u8]) {
        assert!(dst.len() as u64 >= self.data_bytes);
        let n = self.data_bytes as usize;
        let threads = 8;
        let chunk = n.div_ceil(threads).div_ceil(1 << 20) << 20;
        let path = self.path.clone();
        let start = self.data_start;
        std::thread::scope(|s| {
            for (i, part) in dst[..n].chunks_mut(chunk).enumerate() {
                let path = path.clone();
                s.spawn(move || {
                    let mut f = File::open(&path).unwrap();
                    f.seek(SeekFrom::Start(start + (i * chunk) as u64)).unwrap();
                    let mut done = 0;
                    while done < part.len() {
                        let k = f.read(&mut part[done..]).unwrap();
                        assert!(k > 0, "unexpected EOF");
                        done += k;
                    }
                });
            }
        });
    }
}
