use std::io::IsTerminal;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[repr(C)]
struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
    gmtoff: i64,
    zone: *const u8,
}

unsafe extern "C" {
    fn time(t: *mut i64) -> i64;
    fn localtime_r(t: *const i64, tm: *mut Tm) -> *mut Tm;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

const TIOCGWINSZ: u64 = 0x4008_7468;
const REDRAW: Duration = Duration::from_millis(100);
const PLAIN_EVERY: Duration = Duration::from_secs(5);
const TAIL: usize = 48;

struct State {
    tty: bool,
    text: String,
    since: Option<Instant>,
    drawn: bool,
    said: Option<Instant>,
}

static ON: AtomicBool = AtomicBool::new(false);
static WAITING: AtomicUsize = AtomicUsize::new(0);
static STATE: Mutex<State> = Mutex::new(State {
    tty: false,
    text: String::new(),
    since: None,
    drawn: false,
    said: None,
});

fn clock() -> String {
    let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
    let tm = unsafe {
        let now = time(std::ptr::null_mut());
        localtime_r(&now, tm.as_mut_ptr());
        tm.assume_init()
    };
    format!("{:02}:{:02}:{:02}", tm.hour, tm.min, tm.sec)
}

fn width() -> usize {
    let mut size = [0u16; 4];
    let ok = unsafe { ioctl(2, TIOCGWINSZ, size.as_mut_ptr()) } == 0;
    if ok && size[1] > 20 {
        size[1] as usize
    } else {
        80
    }
}

fn fit(line: &str, cols: usize) -> String {
    let mut used = 0;
    let mut out = String::new();
    for c in line.chars() {
        let w = if (c as u32) < 0x1100 { 1 } else { 2 };
        if used + w > cols {
            break;
        }
        used += w;
        out.push(c);
    }
    out
}

fn wipe(s: &mut State) {
    if s.drawn {
        eprint!("\r\x1b[K");
        s.drawn = false;
    }
}

fn draw(s: &mut State) {
    let Some(t0) = s.since else { return };
    if s.text.is_empty() {
        return;
    }
    let waiting = match WAITING.load(Ordering::Relaxed) {
        0 => String::new(),
        n => format!(" ({n} waiting)"),
    };
    let line = format!(
        "[mg15 {}] {:.1}s{waiting} {}",
        clock(),
        t0.elapsed().as_secs_f64(),
        s.text
    );
    if s.tty {
        eprint!("\r\x1b[K\x1b[2m{}\x1b[0m", fit(&line, width() - 1));
        s.drawn = true;
    } else if s.said.is_none_or(|t| t.elapsed() >= PLAIN_EVERY) {
        eprintln!("{line}");
        s.said = Some(Instant::now());
    }
}

pub fn start() {
    STATE.lock().unwrap().tty = std::io::stderr().is_terminal();
    ON.store(true, Ordering::Relaxed);
    std::thread::spawn(|| {
        loop {
            std::thread::sleep(REDRAW);
            draw(&mut STATE.lock().unwrap());
        }
    });
}

pub fn note(msg: impl AsRef<str>) {
    if !ON.load(Ordering::Relaxed) {
        eprintln!("[mg15] {}", msg.as_ref());
        return;
    }
    let mut s = STATE.lock().unwrap();
    wipe(&mut s);
    eprintln!("[mg15 {}] {}", clock(), msg.as_ref());
    if s.tty {
        draw(&mut s);
    }
}

pub fn begin() {
    let mut s = STATE.lock().unwrap();
    s.since = Some(Instant::now());
    s.said = s.since;
    s.text.clear();
}

pub fn end() {
    let mut s = STATE.lock().unwrap();
    wipe(&mut s);
    s.since = None;
    s.text.clear();
}

pub fn status(text: impl FnOnce() -> String) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let mut s = STATE.lock().unwrap();
    if s.since.is_some() {
        s.text = text();
    }
}

pub fn queued() {
    let n = WAITING.fetch_add(1, Ordering::Relaxed) + 1;
    if STATE.lock().unwrap().since.is_some() {
        note(format!("request received, {n} waiting for the current one"));
    }
}

pub fn taken() {
    WAITING.fetch_sub(1, Ordering::Relaxed);
}

pub fn tail(text: &str) -> String {
    let mut last: Vec<char> = text
        .chars()
        .rev()
        .take(TAIL)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    last.reverse();
    last.into_iter().collect()
}
