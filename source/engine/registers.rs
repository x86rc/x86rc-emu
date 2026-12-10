use crate::arch::cpu::Segment;
use crate::arch::f80::F80;
use crate::arch::flags::mask;
use crate::arch::float::MXCSR_MASK;
use crate::arch::register::{Class, Register, SEGMENT_CS};
use crate::engine::{Engine, LEAVE_BLOCK, REDIRECT};
use crate::error::{Error, Result};

const NOT_PRESENT: u8 = 11;
const GENERAL_PROTECTION: u8 = 13;

impl<D> Engine<D> {
    pub fn reg_read(&self, register: Register) -> Result<u64> {
        let cpu = &self.cpu;
        Ok(match register.class() {
            Class::General { index, bits } => cpu.regs[index] & mask(bits),
            Class::HighByte { index } => (cpu.regs[index] >> 8) & 0xFF,
            Class::InstructionPointer { bits } => cpu.rip & mask(bits),
            Class::Flags => cpu.eflags(),
            Class::Segment { index } => u64::from(cpu.segments[index].selector),
            Class::SegmentBase { index } => cpu.segments[index].base,
            Class::Control { index } => cpu.control[index],
            Class::Debug { index } => cpu.debug[index],
            Class::Mxcsr => u64::from(cpu.mxcsr),
            Class::Mm { index } => cpu.x87.mm(index),
            Class::Fcw => u64::from(cpu.x87.control),
            Class::Fsw => u64::from(cpu.x87.status),
            Class::Ftw => u64::from(cpu.x87.tag),
            Class::Xcr0 => cpu.xcr0,
            Class::K { index } => cpu.k[index],
            Class::Gdtr
            | Class::Xmm { .. }
            | Class::Ymm { .. }
            | Class::Zmm { .. }
            | Class::St { .. } => return Err(Error::InvalidArgument),
        })
    }

    pub fn reg_write(&mut self, register: Register, value: u64) -> Result<()> {
        match register.class() {
            Class::General { index, bits } => {
                let keep = !mask(bits);
                self.cpu.regs[index] = (self.cpu.regs[index] & keep) | (value & !keep);
            }
            Class::HighByte { index } => {
                self.cpu.regs[index] = (self.cpu.regs[index] & !0xFF00) | ((value & 0xFF) << 8);
            }
            Class::InstructionPointer { bits } => {
                self.cpu.rip = value & mask(bits);
                self.pending |= REDIRECT;
            }
            Class::Flags => {
                self.cpu.set_eflags(value & 0xFFFF_FFFF, u64::MAX);
                self.pending |= LEAVE_BLOCK;
            }
            Class::Segment { index } => {
                let selector = value as u16;
                let plain = self.cpu.long_mode && index < 4;
                if plain {
                    self.cpu.segments[index].selector = selector;
                } else {
                    self.load_segment(index, selector)
                        .map_err(Error::Exception)?;
                }
            }
            Class::SegmentBase { index } => {
                self.cpu.segments[index].base = value;
                self.cpu.refresh_mode();
            }
            Class::Control { index } => self.cpu.control[index] = value,
            Class::Debug { index } => self.cpu.debug[index] = value,
            Class::Mxcsr => {
                if value & !u64::from(MXCSR_MASK) != 0 {
                    return Err(Error::InvalidArgument);
                }
                self.cpu.mxcsr = value as u32;
            }
            Class::Mm { index } => self.cpu.x87.regs[index].significand = value,
            Class::Fcw => {
                self.cpu.x87.control = value as u16;
                self.cpu.x87.summarize();
            }
            Class::Fsw => {
                self.cpu.x87.status = value as u16;
                self.cpu.x87.summarize();
            }
            Class::Ftw => self.cpu.x87.tag = value as u16,
            Class::Xcr0 => {
                if value & 1 == 0
                    || value & !0xE7 != 0
                    || (value & 4 != 0 && value & 2 == 0)
                    || (value & 0xE0 != 0 && value & 0xE6 != 0xE6)
                {
                    return Err(Error::InvalidArgument);
                }
                self.cpu.xcr0 = value;
            }
            Class::K { index } => self.cpu.k[index] = value,
            Class::Gdtr
            | Class::Xmm { .. }
            | Class::Ymm { .. }
            | Class::Zmm { .. }
            | Class::St { .. } => return Err(Error::InvalidArgument),
        }
        Ok(())
    }

    pub fn reg_read_long(&self, register: Register) -> Result<Box<[u8]>> {
        match register.class() {
            Class::Xmm { index } => Ok(Box::new(self.cpu.zmm[index][0].to_le_bytes())),
            Class::Ymm { index } => {
                let mut raw = [0u8; 32];
                raw[..16].copy_from_slice(&self.cpu.zmm[index][0].to_le_bytes());
                raw[16..].copy_from_slice(&self.cpu.zmm[index][1].to_le_bytes());
                Ok(Box::new(raw))
            }
            Class::Zmm { index } => {
                let mut raw = [0u8; 64];
                for (lane, chunk) in self.cpu.zmm[index].iter().zip(raw.as_chunks_mut::<16>().0) {
                    chunk.copy_from_slice(&lane.to_le_bytes());
                }
                Ok(Box::new(raw))
            }
            Class::St { index } => Ok(Box::new(self.cpu.x87.st(index).to_bytes())),
            Class::Gdtr => {
                let mut raw = [0u8; 24];
                raw[8..16].copy_from_slice(&self.cpu.descriptor_base.to_le_bytes());
                raw[16..20].copy_from_slice(&self.cpu.descriptor_limit.to_le_bytes());
                Ok(Box::new(raw))
            }
            _ => Err(Error::InvalidArgument),
        }
    }

    pub fn reg_write_long(&mut self, register: Register, value: &[u8]) -> Result<()> {
        match register.class() {
            Class::Xmm { index } => {
                let raw: [u8; 16] = value.try_into().map_err(|_| Error::InvalidArgument)?;
                self.cpu.zmm[index][0] = u128::from_le_bytes(raw);
            }
            Class::Ymm { index } => {
                let raw: [u8; 32] = value.try_into().map_err(|_| Error::InvalidArgument)?;
                let (low, high) = raw.split_at(16);
                self.cpu.zmm[index][0] = u128::from_le_bytes(low.try_into().unwrap());
                self.cpu.zmm[index][1] = u128::from_le_bytes(high.try_into().unwrap());
            }
            Class::Zmm { index } => {
                let raw: [u8; 64] = value.try_into().map_err(|_| Error::InvalidArgument)?;
                for (lane, chunk) in self.cpu.zmm[index].iter_mut().zip(raw.as_chunks::<16>().0) {
                    *lane = u128::from_le_bytes(*chunk);
                }
            }
            Class::St { index } => {
                let raw: [u8; 10] = value.try_into().map_err(|_| Error::InvalidArgument)?;
                self.cpu.x87.set_st(index, F80::from_bytes(raw));
            }
            Class::Gdtr => {
                let raw: [u8; 24] = value.try_into().map_err(|_| Error::InvalidArgument)?;
                let (base, limit) = (&raw[8..16], &raw[16..18]);
                self.cpu.descriptor_base =
                    u64::from_le_bytes(base.try_into().map_err(|_| Error::InvalidArgument)?);
                self.cpu.descriptor_limit = u32::from(u16::from_le_bytes(
                    limit.try_into().map_err(|_| Error::InvalidArgument)?,
                ));
            }
            _ => return Err(Error::InvalidArgument),
        }
        Ok(())
    }

    pub(crate) fn load_segment(&mut self, index: usize, selector: u16) -> Result<(), u8> {
        let mut segment = Segment {
            selector,
            ..Segment::default()
        };
        if selector & 0xFFFC != 0 {
            let offset = u64::from(selector & !7);
            if selector & 4 != 0 || offset + 7 > u64::from(self.cpu.descriptor_limit) {
                return Err(GENERAL_PROTECTION);
            }
            let address = self.cpu.descriptor_base.wrapping_add(offset);
            if self.memory.gap(address, 8).is_some() {
                return Err(GENERAL_PROTECTION);
            }
            let mut raw = [0u8; 8];
            self.memory.copy_out(address, &mut raw);
            let descriptor = u64::from_le_bytes(raw);
            let (low, high) = (descriptor as u32, (descriptor >> 32) as u32);
            if high & (1 << 15) == 0 {
                return Err(NOT_PRESENT);
            }
            let limit = (low & 0xFFFF) | (high & 0x000F_0000);
            segment.base = u64::from((low >> 16) | ((high & 0xFF) << 16) | (high & 0xFF00_0000));
            segment.limit = if high & (1 << 23) != 0 {
                (limit << 12) | 0xFFF
            } else {
                limit
            };
            segment.flags = high;
        }
        self.cpu.segments[index] = segment;
        if index == SEGMENT_CS {
            self.cpu.privilege = (selector & 3) as u8;
        }
        self.cpu.refresh_mode();
        self.pending |= LEAVE_BLOCK;
        Ok(())
    }
}
