#![allow(
    clippy::missing_safety_doc,
    reason = "the c header is the contract for every pointer argument"
)]

use std::ffi::c_void;
use std::time::Duration;
use std::{mem, ptr, slice};

use x86rc_emu::{
    Context, Engine, Error, HookId, InstructionHook, MemoryHook, Mode, Permission, Register,
    Result, SharedMemory, StopReason,
};

pub struct State {
    error: Option<Error>,
    hooks: Vec<HookId>,
    shared: Vec<SharedMemory>,
}

pub type Emulator = Engine<State>;

#[repr(C)]
pub struct Region {
    begin: u64,
    end: u64,
    permission: u32,
}

type CodeCallback = unsafe extern "C" fn(*mut Emulator, u64, u32, *mut c_void);
type MemoryCallback =
    unsafe extern "C" fn(*mut Emulator, i32, u64, usize, i64, *mut c_void) -> bool;
type InterruptCallback = unsafe extern "C" fn(*mut Emulator, u32, *mut c_void) -> bool;
type InstructionCallback = unsafe extern "C" fn(*mut Emulator, *mut c_void) -> bool;
type UnsupportedCallback = unsafe extern "C" fn(*mut Emulator, u64, u32, *mut c_void) -> bool;

fn error_code(error: Error) -> u32 {
    match error {
        Error::InvalidArgument => 1,
        Error::AlreadyMapped => 2,
        Error::NotMapped => 3,
        Error::ReadUnmapped(_) => 4,
        Error::WriteUnmapped(_) => 5,
        Error::FetchUnmapped(_) => 6,
        Error::ReadProtected(_) => 7,
        Error::WriteProtected(_) => 8,
        Error::FetchProtected(_) => 9,
        Error::InvalidInstruction(_) => 10,
        Error::Unsupported { .. } => 11,
        Error::Exception(_) => 12,
        Error::Busy => 13,
        _ => 14,
    }
}

fn error_detail(error: Error) -> u64 {
    match error {
        Error::ReadUnmapped(address)
        | Error::WriteUnmapped(address)
        | Error::FetchUnmapped(address)
        | Error::ReadProtected(address)
        | Error::WriteProtected(address)
        | Error::FetchProtected(address)
        | Error::InvalidInstruction(address)
        | Error::Unsupported { address, .. } => address,
        Error::Exception(vector) => u64::from(vector),
        _ => 0,
    }
}

fn stop_code(reason: StopReason) -> u32 {
    match reason {
        StopReason::Exit => 0,
        StopReason::Requested => 1,
        StopReason::Halted => 2,
        StopReason::Timeout => 3,
        StopReason::Limit => 4,
        _ => 5,
    }
}

fn finish(engine: &mut Emulator, result: Result<()>) -> u32 {
    let error = result.err();
    engine.data_mut().error = error;
    error.map_or(0, error_code)
}

fn register(number: u32) -> Result<Register> {
    let index = u8::try_from(number)
        .ok()
        .filter(|index| *index <= Register::K7 as u8)
        .ok_or(Error::InvalidArgument)?;
    Ok(unsafe { mem::transmute::<u8, Register>(index) })
}

fn track(engine: &mut Emulator, id: HookId) -> usize {
    let hooks = &mut engine.data_mut().hooks;
    hooks.push(id);
    hooks.len() - 1
}

unsafe fn items<'a, T>(data: *const T, count: usize) -> &'a [T] {
    if count == 0 {
        return &[];
    }
    unsafe { slice::from_raw_parts(data, count) }
}

#[no_mangle]
pub extern "C" fn x86rc_open(mode: u32) -> *mut Emulator {
    let mode = match mode {
        32 => Mode::Bits32,
        64 => Mode::Bits64,
        _ => return ptr::null_mut(),
    };
    let state = State {
        error: None,
        hooks: Vec::new(),
        shared: Vec::new(),
    };
    Box::into_raw(Box::new(Engine::new(mode, state)))
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_close(engine: *mut Emulator) {
    drop(unsafe { Box::from_raw(engine) });
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_error_detail(engine: *const Emulator) -> u64 {
    unsafe { &*engine }.data().error.map_or(0, error_detail)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_error_message(
    engine: *const Emulator,
    buffer: *mut u8,
    size: usize,
) -> usize {
    let Some(error) = unsafe { &*engine }.data().error else {
        return 0;
    };
    let message = error.to_string();
    if size != 0 {
        let length = message.len().min(size - 1);
        unsafe {
            buffer.copy_from_nonoverlapping(message.as_ptr(), length);
            buffer.add(length).write(0);
        }
    }
    message.len()
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_emu_start(
    engine: *mut Emulator,
    begin: u64,
    until: *const u64,
    timeout_microseconds: u64,
    count: usize,
    reason: *mut u32,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let until = unsafe { until.as_ref() }.copied();
    let timeout = (timeout_microseconds != 0).then(|| Duration::from_micros(timeout_microseconds));
    let count = (count != 0).then_some(count);
    let result = engine
        .emu_start(begin, until, timeout, count)
        .map(|stop| unsafe { reason.write(stop_code(stop)) });
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_emu_stop(engine: *mut Emulator) {
    unsafe { &mut *engine }.emu_stop();
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_set_exits(engine: *mut Emulator, exits: *const u64, count: usize) {
    unsafe { &mut *engine }.set_exits(unsafe { items(exits, count) });
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_cpuid(
    engine: *const Emulator,
    leaf: u32,
    subleaf: u32,
    values: *mut u32,
) {
    let found = unsafe { &*engine }.cpuid(leaf, subleaf);
    unsafe { values.cast::<[u32; 4]>().write(found) };
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_mem_map(
    engine: *mut Emulator,
    address: u64,
    size: u64,
    permission: u32,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = engine.mem_map(address, size, Permission::from_bits(permission));
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_shared_memory(engine: *mut Emulator, size: u64) -> usize {
    let engine = unsafe { &mut *engine };
    let memory = engine.shared_memory(size);
    let shared = &mut engine.data_mut().shared;
    shared.push(memory);
    shared.len() - 1
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_mem_map_shared(
    engine: *mut Emulator,
    address: u64,
    size: u64,
    permission: u32,
    shared: usize,
    offset: u64,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = engine
        .data()
        .shared
        .get(shared)
        .copied()
        .ok_or(Error::InvalidArgument)
        .and_then(|memory| {
            let permission = Permission::from_bits(permission);
            engine.mem_map_shared(address, size, permission, memory, offset)
        });
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_mem_unmap(engine: *mut Emulator, address: u64, size: u64) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = engine.mem_unmap(address, size);
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_mem_protect(
    engine: *mut Emulator,
    address: u64,
    size: u64,
    permission: u32,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = engine.mem_protect(address, size, Permission::from_bits(permission));
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_mem_read(
    engine: *mut Emulator,
    address: u64,
    buffer: *mut u8,
    size: usize,
) -> u32 {
    let engine = unsafe { &mut *engine };
    if size == 0 {
        return finish(engine, Ok(()));
    }
    let buffer = unsafe { slice::from_raw_parts_mut(buffer, size) };
    let result = engine.mem_read(address, buffer);
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_mem_write(
    engine: *mut Emulator,
    address: u64,
    data: *const u8,
    size: usize,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = engine.mem_write(address, unsafe { items(data, size) });
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_mem_regions(
    engine: *const Emulator,
    regions: *mut Region,
    capacity: usize,
) -> usize {
    let found = unsafe { &*engine }.mem_regions();
    for (index, region) in found.iter().take(capacity).enumerate() {
        let region = Region {
            begin: region.begin,
            end: region.end,
            permission: region.permission.bits(),
        };
        unsafe { regions.add(index).write(region) };
    }
    found.len()
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_reg_read(
    engine: *mut Emulator,
    number: u32,
    value: *mut u64,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = register(number)
        .and_then(|register| engine.reg_read(register))
        .map(|read| unsafe { value.write(read) });
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_reg_write(engine: *mut Emulator, number: u32, value: u64) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = register(number).and_then(|register| engine.reg_write(register, value));
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_reg_read_long(
    engine: *mut Emulator,
    number: u32,
    buffer: *mut u8,
    size: usize,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = register(number)
        .and_then(|register| engine.reg_read_long(register))
        .and_then(|bytes| {
            if bytes.len() != size {
                return Err(Error::InvalidArgument);
            }
            unsafe { buffer.copy_from_nonoverlapping(bytes.as_ptr(), size) };
            Ok(())
        });
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_reg_write_long(
    engine: *mut Emulator,
    number: u32,
    data: *const u8,
    size: usize,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = register(number)
        .and_then(|register| engine.reg_write_long(register, unsafe { items(data, size) }));
    finish(engine, result)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_context_save(engine: *const Emulator) -> *mut Context {
    Box::into_raw(Box::new(unsafe { &*engine }.context_save()))
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_context_restore(engine: *mut Emulator, context: *const Context) {
    unsafe { &mut *engine }.context_restore(unsafe { &*context });
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_context_free(context: *mut Context) {
    drop(unsafe { Box::from_raw(context) });
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_hook_code(
    engine: *mut Emulator,
    begin: u64,
    end: u64,
    callback: CodeCallback,
    user: *mut c_void,
) -> usize {
    let engine = unsafe { &mut *engine };
    let id = engine.add_code_hook(begin, end, move |engine, address, size| {
        unsafe { callback(engine, address, size, user) };
        Ok(())
    });
    track(engine, id)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_hook_block(
    engine: *mut Emulator,
    begin: u64,
    end: u64,
    callback: CodeCallback,
    user: *mut c_void,
) -> usize {
    let engine = unsafe { &mut *engine };
    let id = engine.add_block_hook(begin, end, move |engine, address, size| {
        unsafe { callback(engine, address, size, user) };
        Ok(())
    });
    track(engine, id)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_hook_mem(
    engine: *mut Emulator,
    kind: u32,
    begin: u64,
    end: u64,
    callback: MemoryCallback,
    user: *mut c_void,
    hook: *mut usize,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let kind = match kind {
        0 => MemoryHook::Read,
        1 => MemoryHook::Write,
        2 => MemoryHook::Invalid,
        _ => return finish(engine, Err(Error::InvalidArgument)),
    };
    let id = engine.add_mem_hook(
        kind,
        begin,
        end,
        move |engine, access, address, size, value| {
            Ok(unsafe { callback(engine, access as i32, address, size, value, user) })
        },
    );
    unsafe { hook.write(track(engine, id)) };
    finish(engine, Ok(()))
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_hook_interrupt(
    engine: *mut Emulator,
    callback: InterruptCallback,
    user: *mut c_void,
) -> usize {
    let engine = unsafe { &mut *engine };
    let id = engine
        .add_interrupt_hook(move |engine, vector| Ok(unsafe { callback(engine, vector, user) }));
    track(engine, id)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_hook_instruction(
    engine: *mut Emulator,
    kind: u32,
    callback: InstructionCallback,
    user: *mut c_void,
    hook: *mut usize,
) -> u32 {
    let engine = unsafe { &mut *engine };
    let kind = match kind {
        0 => InstructionHook::Cpuid,
        1 => InstructionHook::Rdtsc,
        2 => InstructionHook::Rdtscp,
        3 => InstructionHook::Syscall,
        4 => InstructionHook::Sysenter,
        _ => return finish(engine, Err(Error::InvalidArgument)),
    };
    let id = engine.add_instruction_hook(kind, move |engine| Ok(unsafe { callback(engine, user) }));
    unsafe { hook.write(track(engine, id)) };
    finish(engine, Ok(()))
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_hook_unsupported(
    engine: *mut Emulator,
    callback: UnsupportedCallback,
    user: *mut c_void,
) -> usize {
    let engine = unsafe { &mut *engine };
    let id = engine.add_unsupported_hook(move |engine, address, size| {
        Ok(unsafe { callback(engine, address, size, user) })
    });
    track(engine, id)
}

#[no_mangle]
pub unsafe extern "C" fn x86rc_hook_remove(engine: *mut Emulator, hook: usize) -> u32 {
    let engine = unsafe { &mut *engine };
    let result = engine
        .data()
        .hooks
        .get(hook)
        .copied()
        .ok_or(Error::InvalidArgument)
        .and_then(|id| engine.remove_hook(id));
    finish(engine, result)
}
