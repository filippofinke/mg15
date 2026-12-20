#![allow(dead_code)]
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

pub type Id = *mut c_void;
pub type Sel = *const c_void;

#[allow(clippy::duplicated_attributes)]
#[link(name = "Metal", kind = "framework")]
#[link(name = "Foundation", kind = "framework")]
#[link(name = "objc")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    pub(crate) fn objc_msgSend();
    fn objc_retain(o: Id) -> Id;
    pub(crate) fn objc_release(o: Id);
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(p: *mut c_void);
}

pub fn sel(name: &str) -> Sel {
    let c = CString::new(name).unwrap();
    unsafe { sel_registerName(c.as_ptr()) }
}
pub fn class(name: &str) -> Id {
    let c = CString::new(name).unwrap();
    unsafe { objc_getClass(c.as_ptr()) }
}

macro_rules! msg {
    ($ret:ty; $obj:expr, $sel:expr $(, $a:expr => $t:ty)*) => {{
        let f: unsafe extern "C" fn($crate::metal::Id, $crate::metal::Sel $(, $t)*) -> $ret =
            unsafe { std::mem::transmute($crate::metal::objc_msgSend as unsafe extern "C" fn()) };
        unsafe { f($obj, $sel $(, $a)*) }
    }};
}

macro_rules! s {
    ($name:literal) => {{
        static mut CACHE: $crate::metal::Sel = std::ptr::null();
        #[allow(unused_unsafe)]
        let v = unsafe {
            if CACHE.is_null() {
                CACHE = $crate::metal::sel($name);
            }
            CACHE
        };
        v
    }};
}

pub struct AutoreleasePool(*mut c_void);
impl AutoreleasePool {
    pub fn new() -> Self {
        AutoreleasePool(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}

pub fn nsstring(s: &str) -> Id {
    let c = CString::new(s).unwrap();
    msg!(Id; class("NSString"), s!("stringWithUTF8String:"), c.as_ptr() => *const c_char)
}
pub fn from_nsstring(o: Id) -> String {
    if o.is_null() {
        return String::new();
    }
    let p: *const c_char = msg!(*const c_char; o, s!("UTF8String"));
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
}
fn error_string(err: Id) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    from_nsstring(msg!(Id; err, s!("localizedDescription")))
}

pub struct Obj(pub Id);
unsafe impl Send for Obj {}
unsafe impl Sync for Obj {}
impl Obj {
    fn owned(id: Id) -> Obj {
        Obj(id)
    }
    fn retained(id: Id) -> Obj {
        Obj(unsafe { objc_retain(id) })
    }
}
impl Drop for Obj {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { objc_release(self.0) }
        }
    }
}
impl Clone for Obj {
    fn clone(&self) -> Obj {
        Obj::retained(self.0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}
pub fn size3(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

pub const STORAGE_SHARED: usize = 0 << 4;
pub const STORAGE_PRIVATE: usize = 2 << 4;
pub const HAZARD_UNTRACKED: usize = 1 << 8;
pub const CACHE_DEFAULT: usize = 0;

#[derive(Clone)]
pub struct Device {
    pub dev: Obj,
    pub queue: Obj,
}

pub struct Buffer {
    pub obj: Obj,
    pub len: usize,
    pub ptr: *mut u8,
}
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
impl Buffer {
    pub fn id(&self) -> Id {
        self.obj.0
    }
    pub fn as_slice<T>(&self) -> &[T] {
        unsafe {
            std::slice::from_raw_parts(self.ptr as *const T, self.len / std::mem::size_of::<T>())
        }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice<T>(&self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len / std::mem::size_of::<T>())
        }
    }
}

pub struct Pipeline {
    pub pso: Obj,
    pub name: String,
    pub max_threads: usize,
    pub simd_width: usize,
}

impl Device {
    pub fn new() -> Device {
        let dev = unsafe { MTLCreateSystemDefaultDevice() };
        assert!(!dev.is_null(), "no Metal device");
        let queue: Id = msg!(Id; dev, s!("newCommandQueue"));
        Device {
            dev: Obj::owned(dev),
            queue: Obj::owned(queue),
        }
    }
    pub fn name(&self) -> String {
        from_nsstring(msg!(Id; self.dev.0, s!("name")))
    }
    pub fn recommended_max_working_set(&self) -> u64 {
        msg!(u64; self.dev.0, s!("recommendedMaxWorkingSetSize"))
    }
    pub fn max_buffer_length(&self) -> usize {
        msg!(usize; self.dev.0, s!("maxBufferLength"))
    }
    pub fn supports_family(&self, family: i64) -> bool {
        msg!(bool; self.dev.0, s!("supportsFamily:"), family => i64)
    }

    pub fn buffer(&self, len: usize) -> Buffer {
        let len = len.max(16);
        let b: Id = msg!(Id; self.dev.0, s!("newBufferWithLength:options:"), len => usize, STORAGE_SHARED | HAZARD_UNTRACKED => usize);
        assert!(!b.is_null(), "buffer allocation of {len} bytes failed");
        let ptr: *mut u8 = msg!(*mut c_void; b, s!("contents")) as *mut u8;
        Buffer {
            obj: Obj::owned(b),
            len,
            ptr,
        }
    }

    pub fn buffer_no_copy(&self, ptr: *mut u8, len: usize) -> Buffer {
        let b: Id = msg!(Id; self.dev.0, s!("newBufferWithBytesNoCopy:length:options:deallocator:"),
            ptr as *mut c_void => *mut c_void, len => usize, STORAGE_SHARED | HAZARD_UNTRACKED => usize, ptr::null_mut::<c_void>() => *mut c_void);
        assert!(!b.is_null(), "no-copy buffer of {len} bytes failed");
        Buffer {
            obj: Obj::owned(b),
            len,
            ptr,
        }
    }

    pub fn library(&self, src: &str) -> Obj {
        self.try_library(src)
            .unwrap_or_else(|e| panic!("Metal shader compile failed:\n{e}"))
    }

    pub fn try_library(&self, src: &str) -> Result<Obj, String> {
        let _p = AutoreleasePool::new();
        let opts: Id = msg!(Id; class("MTLCompileOptions"), s!("new"));
        msg!((); opts, s!("setMathMode:"), 2isize => isize);
        msg!((); opts, s!("setLanguageVersion:"), 0x40000usize => usize);
        let mut err: Id = ptr::null_mut();
        let lib: Id = msg!(Id; self.dev.0, s!("newLibraryWithSource:options:error:"),
            nsstring(src) => Id, opts => Id, &mut err as *mut Id => *mut Id);
        unsafe { objc_release(opts) };
        if lib.is_null() {
            return Err(error_string(err));
        }
        Ok(Obj::owned(lib))
    }

    pub fn pipeline(&self, lib: &Obj, name: &str) -> Pipeline {
        let _p = AutoreleasePool::new();
        let f: Id = msg!(Id; lib.0, s!("newFunctionWithName:"), nsstring(name) => Id);
        assert!(!f.is_null(), "kernel {name} not found");
        let mut err: Id = ptr::null_mut();
        let pso: Id = msg!(Id; self.dev.0, s!("newComputePipelineStateWithFunction:error:"), f => Id, &mut err as *mut Id => *mut Id);
        unsafe { objc_release(f) };
        if pso.is_null() {
            panic!("pipeline {name} failed: {}", error_string(err));
        }
        let max_threads = msg!(usize; pso, s!("maxTotalThreadsPerThreadgroup"));
        let simd_width = msg!(usize; pso, s!("threadExecutionWidth"));
        Pipeline {
            pso: Obj::owned(pso),
            name: name.to_string(),
            max_threads,
            simd_width,
        }
    }

    pub fn command_buffer(&self) -> CommandBuffer {
        let cb: Id = msg!(Id; self.queue.0, s!("commandBufferWithUnretainedReferences"));
        CommandBuffer {
            cb: Obj::retained(cb),
        }
    }
}

pub struct CommandBuffer {
    pub cb: Obj,
}
impl CommandBuffer {
    pub fn encoder(&self) -> Encoder {
        let e: Id = msg!(Id; self.cb.0, s!("computeCommandEncoder"));
        Encoder {
            e: Obj::retained(e),
        }
    }
    pub fn encoder_concurrent(&self) -> Encoder {
        let e: Id =
            msg!(Id; self.cb.0, s!("computeCommandEncoderWithDispatchType:"), 1usize => usize);
        Encoder {
            e: Obj::retained(e),
        }
    }
    pub fn commit(&self) {
        msg!((); self.cb.0, s!("commit"));
    }
    pub fn wait(&self) {
        msg!((); self.cb.0, s!("waitUntilCompleted"));
        let status: usize = msg!(usize; self.cb.0, s!("status"));
        if status == 5 {
            let err: Id = msg!(Id; self.cb.0, s!("error"));
            panic!("command buffer failed: {}", error_string(err));
        }
    }
    pub fn gpu_time(&self) -> f64 {
        let s: f64 = msg!(f64; self.cb.0, s!("GPUStartTime"));
        let e: f64 = msg!(f64; self.cb.0, s!("GPUEndTime"));
        e - s
    }
}

pub struct Encoder {
    pub e: Obj,
}
impl Encoder {
    #[inline]
    pub fn set_pipeline(&self, p: &Pipeline) {
        msg!((); self.e.0, s!("setComputePipelineState:"), p.pso.0 => Id);
    }
    #[inline]
    pub fn set_buffer(&self, idx: usize, b: &Buffer, offset: usize) {
        msg!((); self.e.0, s!("setBuffer:offset:atIndex:"), b.id() => Id, offset => usize, idx => usize);
    }
    #[inline]
    pub fn set_bytes<T>(&self, idx: usize, v: &T) {
        msg!((); self.e.0, s!("setBytes:length:atIndex:"), v as *const T as *const c_void => *const c_void, std::mem::size_of::<T>() => usize, idx => usize);
    }
    #[inline]
    pub fn set_threadgroup_mem(&self, idx: usize, len: usize) {
        msg!((); self.e.0, s!("setThreadgroupMemoryLength:atIndex:"), len => usize, idx => usize);
    }
    #[inline]
    pub fn dispatch(&self, groups: MTLSize, threads: MTLSize) {
        msg!((); self.e.0, s!("dispatchThreadgroups:threadsPerThreadgroup:"), groups => MTLSize, threads => MTLSize);
    }
    #[inline]
    pub fn barrier(&self) {
        msg!((); self.e.0, s!("memoryBarrierWithScope:"), 1usize => usize);
    }
    pub fn end(&self) {
        msg!((); self.e.0, s!("endEncoding"));
    }
}
