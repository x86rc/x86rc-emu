use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::engine::Engine;

#[cfg(windows)]
mod pages {
    use std::ffi::c_void;

    const COMMIT_AND_RESERVE: u32 = 0x3000;
    const RELEASE: u32 = 0x8000;
    const EXECUTE_READ_WRITE: u32 = 0x40;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(
            address: *mut c_void,
            size: usize,
            kind: u32,
            protection: u32,
        ) -> *mut c_void;
        fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
    }

    pub fn allocate(size: usize) -> *mut u8 {
        unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                size,
                COMMIT_AND_RESERVE,
                EXECUTE_READ_WRITE,
            )
        }
        .cast()
    }

    pub fn release(base: *mut u8, _: usize) {
        unsafe { VirtualFree(base.cast(), 0, RELEASE) };
    }
}

#[cfg(target_os = "linux")]
mod pages {
    use std::ffi::c_void;

    const READ_WRITE_EXECUTE: i32 = 0x7;
    const PRIVATE_ANONYMOUS: i32 = 0x22;
    const FAILED: *mut c_void = usize::MAX as *mut c_void;

    extern "C" {
        fn mmap(
            address: *mut c_void,
            size: usize,
            protection: i32,
            flags: i32,
            descriptor: i32,
            offset: isize,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, size: usize) -> i32;
    }

    pub fn allocate(size: usize) -> *mut u8 {
        let base = unsafe {
            mmap(
                std::ptr::null_mut(),
                size,
                READ_WRITE_EXECUTE,
                PRIVATE_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == FAILED {
            return std::ptr::null_mut();
        }
        base.cast()
    }

    pub fn release(base: *mut u8, size: usize) {
        unsafe { munmap(base.cast(), size) };
    }
}

pub(crate) struct Arena {
    base: NonNull<u8>,
    size: usize,
}

impl Arena {
    pub fn new(size: usize) -> Option<Arena> {
        Some(Arena {
            base: NonNull::new(pages::allocate(size))?,
            size,
        })
    }

    pub fn address(&self) -> u64 {
        self.base.as_ptr() as u64
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.size);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.base.as_ptr().add(offset),
                bytes.len(),
            )
        };
    }

    pub fn read(&self, offset: usize) -> u64 {
        assert!(offset + 8 <= self.size);
        unsafe {
            self.base
                .as_ptr()
                .add(offset)
                .cast::<u64>()
                .read_unaligned()
        }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        pages::release(self.base.as_ptr(), self.size);
    }
}

pub(crate) fn store32(address: u64, value: u32) {
    unsafe { &*(address as *const AtomicU32) }.store(value, Ordering::Release);
}

pub(crate) fn store64(address: u64, value: u64) {
    unsafe { &*(address as *const AtomicU64) }.store(value, Ordering::Release);
}

pub(crate) fn run_code<D>(start: u64, engine: &mut Engine<D>, code: u64) {
    let run: extern "win64" fn(*mut Engine<D>, u64) = unsafe { std::mem::transmute(start) };
    run(engine, code);
}

pub(crate) extern "win64" fn interpret<D>(engine: *mut Engine<D>, block: u32, index: u32) -> u64 {
    unsafe { &mut *engine }.translator_interpret(block, index)
}

pub(crate) extern "win64" fn page<D>(engine: *mut Engine<D>, block: u32, index: u32) -> u64 {
    unsafe { &mut *engine }.translator_page(block, index)
}
