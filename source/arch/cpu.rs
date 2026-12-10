use crate::arch::flags::{LazyFlags, ALWAYS_SET, ARITHMETIC, DIRECTION};
use crate::arch::float::MXCSR_DEFAULT;
use crate::arch::register::{SEGMENT_CS, SEGMENT_FS, SEGMENT_GS};
use crate::arch::x87::X87;

pub(crate) const ZERO_REGISTER: u8 = 16;
pub(crate) const HIGH_BYTE: u8 = 20;
pub(crate) const ZERO_BASE: u8 = 6;
pub(crate) const RAX: u8 = 0;
pub(crate) const RCX: u8 = 1;
pub(crate) const RDX: u8 = 2;
pub(crate) const RBX: u8 = 3;
pub(crate) const RSP: u8 = 4;
pub(crate) const RBP: u8 = 5;
pub(crate) const RSI: u8 = 6;
pub(crate) const RDI: u8 = 7;

const DESCRIPTOR_LONG: u32 = 1 << 21;
const DESCRIPTOR_DEFAULT_BIG: u32 = 1 << 22;
const SINGLE_STEP_STATUS: u64 = 0x4000;
const PHYSICAL_ADDRESS_MASK: u64 = (1 << 52) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Bits32,
    Bits64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Segment {
    pub selector: u16,
    pub base: u64,
    pub limit: u32,
    pub flags: u32,
}

#[derive(Clone)]
pub(crate) struct Cpu {
    pub regs: [u64; 32],
    pub rip: u64,
    pub flags: LazyFlags,
    pub system_flags: u64,
    pub direction: bool,
    pub bases: [u64; 8],
    pub linear_mask: u64,
    pub stack_mask: u64,
    pub bits: u32,
    pub long_mode: bool,
    pub privilege: u8,
    pub segments: [Segment; 6],
    pub descriptor_base: u64,
    pub descriptor_limit: u32,
    pub control: [u64; 5],
    pub debug: [u64; 8],
    pub mxcsr: u32,
    pub zmm: [[u128; 4]; 32],
    pub k: [u64; 8],
    pub x87: X87,
    pub xcr0: u64,
    pub timestamp: u64,
    pub rng: u64,
}

impl Cpu {
    pub fn new(mode: Mode) -> Cpu {
        let mut cpu = Cpu {
            regs: [0; 32],
            rip: 0,
            flags: LazyFlags::default(),
            system_flags: ALWAYS_SET,
            direction: false,
            bases: [0; 8],
            linear_mask: u64::MAX,
            stack_mask: u64::MAX,
            bits: 64,
            long_mode: mode == Mode::Bits64,
            privilege: 0,
            segments: [Segment::default(); 6],
            descriptor_base: 0,
            descriptor_limit: 0,
            control: [0x11, 0, 0, 0, 0x50600],
            debug: [0, 0, 0, 0, 0, 0, 0xFFFF_0FF0, 0x400],
            mxcsr: MXCSR_DEFAULT,
            zmm: [[0; 4]; 32],
            k: [0; 8],
            x87: X87::new(),
            xcr0: 0xE7,
            timestamp: 0,
            rng: 0x2545_F491_4F6C_DD1D,
        };
        cpu.segments[SEGMENT_CS].flags = match mode {
            Mode::Bits64 => DESCRIPTOR_LONG,
            Mode::Bits32 => DESCRIPTOR_DEFAULT_BIG,
        };
        cpu.refresh_mode();
        cpu
    }

    pub fn refresh_mode(&mut self) {
        let code = self.segments[SEGMENT_CS].flags;
        self.bits = if self.long_mode && code & DESCRIPTOR_LONG != 0 {
            64
        } else {
            32
        };
        if self.bits == 64 {
            self.linear_mask = PHYSICAL_ADDRESS_MASK;
            self.stack_mask = u64::MAX;
            self.bases = [0; 8];
            self.bases[SEGMENT_FS] = self.segments[SEGMENT_FS].base;
            self.bases[SEGMENT_GS] = self.segments[SEGMENT_GS].base;
        } else {
            self.linear_mask = 0xFFFF_FFFF;
            self.stack_mask = 0xFFFF_FFFF;
            for (base, segment) in self.bases.iter_mut().zip(&self.segments) {
                *base = segment.base;
            }
        }
    }

    pub fn eflags(&self) -> u64 {
        self.system_flags | self.flags.all() | (u64::from(self.direction) * DIRECTION)
    }

    pub fn set_eflags(&mut self, value: u64, writable: u64) {
        let merged = (self.eflags() & !writable) | (value & writable);
        self.flags = LazyFlags::from_eflags(merged);
        self.direction = merged & DIRECTION != 0;
        self.system_flags = (merged & !(ARITHMETIC | DIRECTION)) | ALWAYS_SET;
    }

    pub fn single_stepped(&mut self) {
        self.debug[6] |= SINGLE_STEP_STATUS;
    }

    #[inline(always)]
    pub fn stack_pointer(&self) -> u64 {
        self.regs[RSP as usize] & self.stack_mask
    }

    #[inline(always)]
    pub fn set_stack_pointer(&mut self, value: u64) {
        self.regs[RSP as usize] = value & self.stack_mask;
    }
}
