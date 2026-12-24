use crate::json::Json;
use crate::metal::{AutoreleasePool, Id, class, from_nsstring, nsstring};
use crate::vision::{Pixels, VIDEO_FPS};
use std::ffi::c_void;
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGSize {
    w: f64,
    h: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CMTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

#[allow(clippy::duplicated_attributes)]
#[link(name = "CoreFoundation", kind = "framework")]
#[link(name = "CoreGraphics", kind = "framework")]
#[link(name = "ImageIO", kind = "framework")]
#[link(name = "CoreMedia", kind = "framework")]
#[link(name = "AVFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(o: Id);
    fn CGImageSourceCreateWithData(data: Id, options: Id) -> Id;
    fn CGImageSourceCreateThumbnailAtIndex(src: Id, index: usize, options: Id) -> Id;
    fn CGImageGetWidth(img: Id) -> usize;
    fn CGImageGetHeight(img: Id) -> usize;
    fn CGColorSpaceCreateWithName(name: Id) -> Id;
    fn CGImageGetColorSpace(img: Id) -> Id;
    fn CGColorSpaceGetModel(space: Id) -> i32;
    fn CGColorSpaceRetain(space: Id) -> Id;
    fn CGBitmapContextCreate(
        data: *mut c_void,
        w: usize,
        h: usize,
        bits: usize,
        row_bytes: usize,
        space: Id,
        info: u32,
    ) -> Id;
    fn CGContextSetRGBFillColor(ctx: Id, r: f64, g: f64, b: f64, a: f64);
    fn CGContextFillRect(ctx: Id, rect: CGRect);
    fn CGContextDrawImage(ctx: Id, rect: CGRect, image: Id);
    fn CMTimeMakeWithSeconds(seconds: f64, timescale: i32) -> CMTime;
    fn CMTimeGetSeconds(t: CMTime) -> f64;
    static kCGImageSourceCreateThumbnailFromImageAlways: Id;
    static kCGImageSourceCreateThumbnailWithTransform: Id;
    static kCGImageSourceThumbnailMaxPixelSize: Id;
    static kCGColorSpaceSRGB: Id;
    static AVMediaTypeVideo: Id;
    static _NSConcreteStackBlock: [*const c_void; 32];
}

#[repr(C)]
struct BlockInfo {
    reserved: usize,
    size: usize,
}

#[repr(C)]
struct FrameBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(*mut FrameBlock, CMTime, Id, CMTime, isize, Id),
    info: *const BlockInfo,
    grab: *const Grab,
}

static FRAME_BLOCK: BlockInfo = BlockInfo {
    reserved: 0,
    size: std::mem::size_of::<FrameBlock>(),
};

type Frame = Option<Result<Pixels, String>>;

struct Grab {
    stamps: Vec<i64>,
    got: std::sync::Mutex<(Vec<Option<Frame>>, usize)>,
    done: std::sync::Condvar,
}

unsafe extern "C" fn frame_ready(
    block: *mut FrameBlock,
    asked: CMTime,
    image: Id,
    _actual: CMTime,
    _result: isize,
    _error: Id,
) {
    let _pool = AutoreleasePool::new();
    let grab = unsafe { &*(*block).grab };
    let frame = (!image.is_null()).then(|| rasterize(image, true));
    let mut got = grab.got.lock().unwrap();
    let slot =
        (0..grab.stamps.len()).find(|&i| grab.stamps[i] == asked.value && got.0[i].is_none());
    if let Some(i) = slot {
        got.0[i] = Some(frame);
        got.1 += 1;
    }
    if got.1 == grab.stamps.len() {
        grab.done.notify_all();
    }
}

const MAX_SIDE: i32 = 8192;
const FRAME_SIDE: f64 = 1024.0;
const SKIP_LAST_ALPHA: u32 = 5;
const RGB_MODEL: i32 = 1;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Image,
    Video,
}

pub struct Source {
    pub kind: Kind,
    pub data: Vec<u8>,
    pub ext: String,
}

impl Source {
    pub fn key(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64 ^ self.kind as u64;
        for chunk in self.data.chunks(8) {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x100000001b3);
            h ^= h >> 29;
        }
        h ^ self.data.len() as u64
    }
}

fn base64(text: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return Err("invalid base64 in data URL".into()),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

fn download(url: &str) -> Result<Vec<u8>, String> {
    let _pool = AutoreleasePool::new();
    let nsurl: Id = msg!(Id; class("NSURL"), s!("URLWithString:"), nsstring(url) => Id);
    if nsurl.is_null() {
        return Err(format!("invalid URL {url}"));
    }
    let mut err: Id = ptr::null_mut();
    let data: Id = msg!(Id; class("NSData"), s!("dataWithContentsOfURL:options:error:"),
        nsurl => Id, 0usize => usize, &mut err as *mut Id => *mut Id);
    if data.is_null() {
        let why = if err.is_null() {
            "download failed".to_string()
        } else {
            from_nsstring(msg!(Id; err, s!("localizedDescription")))
        };
        return Err(format!("{url}: {why}"));
    }
    let len: usize = msg!(usize; data, s!("length"));
    let bytes: *const u8 = msg!(*const c_void; data, s!("bytes")) as *const u8;
    Ok(unsafe { std::slice::from_raw_parts(bytes, len) }.to_vec())
}

fn extension(name: &str) -> String {
    let tail = name.split(['?', '#']).next().unwrap_or("");
    let tail = tail.rsplit('/').next().unwrap_or("");
    match tail.rsplit_once('.') {
        Some((_, e)) if e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()) => {
            e.to_ascii_lowercase()
        }
        _ => String::new(),
    }
}

pub fn load(kind: Kind, locator: &str, files: bool) -> Result<Source, String> {
    if let Some(rest) = locator.strip_prefix("data:") {
        let (head, body) = rest.split_once(',').ok_or("malformed data URL")?;
        if !head.ends_with(";base64") {
            return Err("data URL must be base64 encoded".into());
        }
        let mime = head.split(';').next().unwrap_or("");
        let ext = match mime.rsplit('/').next().unwrap_or("") {
            "quicktime" => "mov",
            "x-m4v" => "m4v",
            other => other,
        };
        return Ok(Source {
            kind,
            data: base64(body)?,
            ext: ext.to_string(),
        });
    }
    if is_remote(locator) {
        return Ok(Source {
            kind,
            data: download(locator)?,
            ext: extension(locator),
        });
    }
    if !files {
        return Err("attachments must be data: URLs or http(s) URLs".into());
    }
    let path = local_path(locator);
    Ok(Source {
        kind,
        data: std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?,
        ext: extension(&path),
    })
}

pub fn is_remote(locator: &str) -> bool {
    locator.starts_with("data:")
        || locator.starts_with("http://")
        || locator.starts_with("https://")
}

pub fn local_path(locator: &str) -> String {
    let path = locator.strip_prefix("file://").unwrap_or(locator);
    match path.strip_prefix("~/") {
        Some(rest) => format!("{}/{rest}", std::env::var("HOME").unwrap_or_default()),
        None => path.to_string(),
    }
}

pub fn part(kind: Kind, locator: &str) -> Json {
    let (ty, key) = match kind {
        Kind::Image => ("image", "image"),
        Kind::Video => ("video", "video"),
    };
    Json::Obj(vec![
        ("type".into(), Json::Str(ty.into())),
        (key.into(), Json::Str(locator.into())),
    ])
}

pub fn split_locator(input: &str) -> (String, String) {
    let input = input.trim();
    if let Some(q) = input.chars().next().filter(|c| *c == '"' || *c == '\'')
        && let Some(end) = input[1..].find(q)
    {
        return (
            input[1..1 + end].to_string(),
            input[2 + end..].trim().to_string(),
        );
    }
    let mut target = String::new();
    let mut chars = input.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                if let Some((_, n)) = chars.next() {
                    target.push(n);
                }
            }
            c if c.is_whitespace() => return (target, input[i..].trim().to_string()),
            c => target.push(c),
        }
    }
    (target, String::new())
}

pub fn part_kind(part: &Json) -> Option<Kind> {
    match part.get("type").and_then(|t| t.as_str()).unwrap_or("") {
        "image" | "input_image" | "image_url" => Some(Kind::Image),
        "video" | "input_video" | "video_url" => Some(Kind::Video),
        _ => None,
    }
}

pub fn from_part(part: &Json, files: bool) -> Result<Source, String> {
    let kind = part_kind(part).ok_or("not a media part")?;
    let keys: &[&str] = match kind {
        Kind::Image => &["image_url", "image", "url", "path"],
        Kind::Video => &["video_url", "video", "url", "path"],
    };
    let locator = keys
        .iter()
        .filter_map(|k| part.get(k))
        .find_map(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
        .ok_or_else(|| {
            format!(
                "{} part without a URL",
                part.get("type").and_then(|t| t.as_str()).unwrap_or("media")
            )
        })?;
    load(kind, locator, files)
}

fn number(v: i32) -> Id {
    msg!(Id; class("NSNumber"), s!("numberWithInt:"), v => i32)
}

fn rasterize(image: Id, native: bool) -> Result<Pixels, String> {
    let (w, h) = unsafe { (CGImageGetWidth(image), CGImageGetHeight(image)) };
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    let mut rgba = vec![0u8; w * h * 4];
    unsafe {
        let own = CGImageGetColorSpace(image);
        let space = if native && !own.is_null() && CGColorSpaceGetModel(own) == RGB_MODEL {
            CGColorSpaceRetain(own)
        } else {
            CGColorSpaceCreateWithName(kCGColorSpaceSRGB)
        };
        let ctx = CGBitmapContextCreate(
            rgba.as_mut_ptr() as *mut c_void,
            w,
            h,
            8,
            w * 4,
            space,
            SKIP_LAST_ALPHA,
        );
        CFRelease(space);
        if ctx.is_null() {
            return Err("cannot create a bitmap for the image".into());
        }
        let rect = CGRect {
            x: 0.0,
            y: 0.0,
            w: w as f64,
            h: h as f64,
        };
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, rect);
        CGContextDrawImage(ctx, rect, image);
        CFRelease(ctx);
    }
    let rgb = rgba
        .chunks_exact(4)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    Ok(Pixels { w, h, rgb })
}

pub fn decode_image(data: &[u8]) -> Result<Pixels, String> {
    let _pool = AutoreleasePool::new();
    let nsdata: Id = msg!(Id; class("NSData"), s!("dataWithBytes:length:"),
        data.as_ptr() as *const c_void => *const c_void, data.len() => usize);
    let opts: Id = msg!(Id; class("NSMutableDictionary"), s!("dictionary"));
    let yes: Id = msg!(Id; class("NSNumber"), s!("numberWithBool:"), true => bool);
    let (always, transform, max_side) = unsafe {
        (
            kCGImageSourceCreateThumbnailFromImageAlways,
            kCGImageSourceCreateThumbnailWithTransform,
            kCGImageSourceThumbnailMaxPixelSize,
        )
    };
    msg!((); opts, s!("setObject:forKey:"), yes => Id, always => Id);
    msg!((); opts, s!("setObject:forKey:"), yes => Id, transform => Id);
    msg!((); opts, s!("setObject:forKey:"), number(MAX_SIDE) => Id, max_side => Id);
    let src = unsafe { CGImageSourceCreateWithData(nsdata, ptr::null_mut()) };
    if src.is_null() {
        return Err("not an image macOS can read".into());
    }
    let image = unsafe {
        let image = CGImageSourceCreateThumbnailAtIndex(src, 0, opts);
        CFRelease(src);
        image
    };
    if image.is_null() {
        return Err("not an image macOS can read".into());
    }
    let px = rasterize(image, false);
    unsafe { CFRelease(image) };
    px
}

pub fn decode_video(src: &Source, max_frames: usize) -> Result<(Vec<Pixels>, Vec<f64>), String> {
    let _pool = AutoreleasePool::new();
    let ext = if src.ext.is_empty() { "mp4" } else { &src.ext };
    let path = std::env::temp_dir().join(format!("mg15-{:016x}.{ext}", src.key()));
    std::fs::write(&path, &src.data).map_err(|e| format!("{}: {e}", path.display()))?;
    let res = video_frames(&path.to_string_lossy(), max_frames);
    std::fs::remove_file(&path).ok();
    res
}

fn video_frames(path: &str, max_frames: usize) -> Result<(Vec<Pixels>, Vec<f64>), String> {
    let url: Id = msg!(Id; class("NSURL"), s!("fileURLWithPath:"), nsstring(path) => Id);
    let asset: Id = msg!(Id; class("AVURLAsset"), s!("URLAssetWithURL:options:"), url => Id, ptr::null_mut::<c_void>() => Id);
    let video_type = unsafe { AVMediaTypeVideo };
    let tracks: Id = msg!(Id; asset, s!("tracksWithMediaType:"), video_type => Id);
    let track: Id = if tracks.is_null() {
        ptr::null_mut()
    } else {
        msg!(Id; tracks, s!("firstObject"))
    };
    if track.is_null() {
        return Err("not a video macOS can read (mp4, mov and m4v work)".into());
    }
    let length: CMTime = msg!(CMTime; asset, s!("duration"));
    let duration = unsafe { CMTimeGetSeconds(length) };
    let rate = msg!(f32; track, s!("nominalFrameRate")) as f64;
    let fps = if rate > 0.0 { rate } else { 24.0 };
    if duration.is_nan() || duration <= 0.0 {
        return Err("the video has no duration".into());
    }
    let total = ((duration * fps).round() as usize).max(1);
    let mut n = ((total as f64 * VIDEO_FPS / fps) as usize)
        .min(max_frames)
        .min(total);
    n = (n / 2 * 2).max(2).min(total);
    let generator: Id =
        msg!(Id; class("AVAssetImageGenerator"), s!("assetImageGeneratorWithAsset:"), asset => Id);
    let zero = unsafe { CMTimeMakeWithSeconds(0.0, 600) };
    msg!((); generator, s!("setAppliesPreferredTrackTransform:"), true => bool);
    msg!((); generator, s!("setRequestedTimeToleranceBefore:"), zero => CMTime);
    msg!((); generator, s!("setRequestedTimeToleranceAfter:"), zero => CMTime);
    msg!((); generator, s!("setMaximumSize:"), CGSize { w: FRAME_SIDE, h: FRAME_SIDE } => CGSize);
    let plan: Vec<(usize, CMTime)> = (0..n)
        .map(|i| {
            let index = if n > 1 {
                let step = (total - 1) as f32 / (n - 1) as f32;
                if i < n / 2 {
                    (i as f32 * step) as usize
                } else {
                    ((total - 1) as f32 - (n - 1 - i) as f32 * step) as usize
                }
            } else {
                0
            };
            let at = ((index as f64 + 0.5) / fps)
                .min(duration - 0.5 / fps)
                .max(0.0);
            (index, unsafe { CMTimeMakeWithSeconds(at, 60000) })
        })
        .collect();
    let wanted: Id = msg!(Id; class("NSMutableArray"), s!("array"));
    for (_, when) in &plan {
        let value: Id = msg!(Id; class("NSValue"), s!("valueWithCMTime:"), *when => CMTime);
        msg!((); wanted, s!("addObject:"), value => Id);
    }
    let grab = Grab {
        stamps: plan.iter().map(|(_, when)| when.value).collect(),
        got: std::sync::Mutex::new(((0..n).map(|_| None).collect(), 0)),
        done: std::sync::Condvar::new(),
    };
    let mut block = FrameBlock {
        isa: (&raw const _NSConcreteStackBlock).cast(),
        flags: 0,
        reserved: 0,
        invoke: frame_ready,
        info: &FRAME_BLOCK,
        grab: &grab,
    };
    msg!((); generator, s!("generateCGImagesAsynchronouslyForTimes:completionHandler:"),
        wanted => Id, &mut block as *mut FrameBlock => *mut FrameBlock);
    let mut got = grab.got.lock().unwrap();
    while got.1 < n {
        got = grab.done.wait(got).unwrap();
    }
    let (mut frames, mut times): (Vec<Pixels>, Vec<f64>) = (vec![], vec![]);
    for (frame, (index, _)) in std::mem::take(&mut got.0).into_iter().zip(&plan) {
        let Some(Some(px)) = frame else { continue };
        let px = px?;
        if frames.first().is_some_and(|f| f.w != px.w || f.h != px.h) {
            continue;
        }
        frames.push(px);
        times.push(*index as f64 / fps);
    }
    drop(got);
    if frames.is_empty() {
        return Err("could not decode any frame of the video".into());
    }
    Ok((frames, times))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_urls_are_decoded() {
        let src = load(Kind::Image, "data:image/png;base64,aGVsbG8gd29ybGQ=", false).unwrap();
        assert_eq!(src.data, b"hello world");
        assert_eq!(src.ext, "png");
        assert!(load(Kind::Image, "data:image/png;base64,@@", false).is_err());
        assert!(load(Kind::Image, "data:image/png,plain", false).is_err());
        assert!(load(Kind::Image, "/etc/hosts", false).is_err());
    }

    #[test]
    fn chat_attachment_lines_split_into_file_and_message() {
        assert_eq!(
            split_locator("a.png what is this?"),
            ("a.png".into(), "what is this?".into())
        );
        assert_eq!(
            split_locator("my\\ file.png hi"),
            ("my file.png".into(), "hi".into())
        );
        assert_eq!(
            split_locator("\"my file.png\" hi there"),
            ("my file.png".into(), "hi there".into())
        );
        assert_eq!(split_locator("'a b.mov'"), ("a b.mov".into(), "".into()));
        assert_eq!(split_locator(""), ("".into(), "".into()));
    }

    #[test]
    fn media_parts_are_found_in_every_api_shape() {
        let p = |t: &str| crate::json::parse(t).unwrap();
        assert_eq!(
            part_kind(&p(r#"{"type":"image_url","image_url":{"url":"x"}}"#)),
            Some(Kind::Image)
        );
        assert_eq!(
            part_kind(&p(r#"{"type":"input_video","video_url":"x"}"#)),
            Some(Kind::Video)
        );
        assert_eq!(part_kind(&p(r#"{"type":"text","text":"x"}"#)), None);
        let nested = p(r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,aGk="}}"#);
        assert_eq!(from_part(&nested, false).unwrap().data, b"hi");
        let flat = p(r#"{"type":"input_image","image_url":"data:image/jpeg;base64,aGk="}"#);
        assert_eq!(from_part(&flat, false).unwrap().ext, "jpeg");
        assert!(from_part(&p(r#"{"type":"input_image","file_id":"f1"}"#), false).is_err());
        assert_ne!(
            from_part(&nested, false).unwrap().key(),
            from_part(&flat, false).unwrap().key() ^ 1
        );
    }
}
