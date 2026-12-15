use crate::arch::f80::{Rounding, CC_C1, EXC_INVALID, EXC_STACK, F80};

pub(crate) const TAG_VALID: u16 = 0;
pub(crate) const TAG_ZERO: u16 = 1;
pub(crate) const TAG_SPECIAL: u16 = 2;
pub(crate) const TAG_EMPTY: u16 = 3;
pub(crate) const DEFAULT_CONTROL: u16 = 0x037F;
pub(crate) const DEFAULT_TAG: u16 = 0xFFFF;

const TOP_MASK: u16 = 0x3800;
const ERROR_SUMMARY: u16 = 0x0080;
const BUSY: u16 = 0x8000;

#[derive(Clone)]
pub(crate) struct X87 {
    pub regs: [F80; 8],
    pub control: u16,
    pub status: u16,
    pub tag: u16,
    pub ip: u64,
    pub dp: u64,
    pub cs: u16,
    pub ds: u16,
    pub opcode: u16,
}

impl X87 {
    pub(crate) fn new() -> X87 {
        X87 {
            regs: [F80::ZERO; 8],
            control: DEFAULT_CONTROL,
            status: 0,
            tag: DEFAULT_TAG,
            ip: 0,
            dp: 0,
            cs: 0,
            ds: 0,
            opcode: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = X87 {
            regs: self.regs,
            ..X87::new()
        };
    }

    pub(crate) fn top(&self) -> usize {
        usize::from((self.status >> 11) & 7)
    }

    pub(crate) fn set_top(&mut self, top: usize) {
        self.status = (self.status & !TOP_MASK) | (((top & 7) as u16) << 11);
    }

    pub(crate) fn phys(&self, index: usize) -> usize {
        (self.top() + index) & 7
    }

    pub(crate) fn tag_of(&self, phys: usize) -> u16 {
        (self.tag >> (phys * 2)) & 3
    }

    pub(crate) fn set_tag(&mut self, phys: usize, tag: u16) {
        let shift = phys * 2;
        self.tag = (self.tag & !(3 << shift)) | ((tag & 3) << shift);
    }

    pub(crate) fn classify_tag(value: F80) -> u16 {
        if value.is_zero() {
            TAG_ZERO
        } else if value.exponent() == 0x7FFF || value.is_denormal() || value.is_unsupported() {
            TAG_SPECIAL
        } else {
            TAG_VALID
        }
    }

    pub(crate) fn is_empty(&self, index: usize) -> bool {
        self.tag_of(self.phys(index)) == TAG_EMPTY
    }

    pub(crate) fn rounding(&self) -> Rounding {
        Rounding::from_bits(self.control >> 10)
    }

    pub(crate) fn st(&self, index: usize) -> F80 {
        self.regs[self.phys(index)]
    }

    pub(crate) fn set_st(&mut self, index: usize, value: F80) {
        let phys = self.phys(index);
        self.regs[phys] = value;
        self.set_tag(phys, X87::classify_tag(value));
    }

    pub(crate) fn push(&mut self, value: F80) {
        if self.is_empty(7) {
            self.dec_top();
            self.set_st(0, value);
            self.set_cc(CC_C1, 0);
            return;
        }
        self.raise(EXC_INVALID | EXC_STACK);
        self.set_cc(CC_C1, CC_C1);
        if self.control & EXC_INVALID != 0 {
            self.dec_top();
            self.set_st(0, F80::IND);
        }
    }

    pub(crate) fn pop(&mut self) {
        self.free(0);
        self.inc_top();
    }

    pub(crate) fn free(&mut self, index: usize) {
        let phys = self.phys(index);
        self.set_tag(phys, TAG_EMPTY);
    }

    pub(crate) fn dec_top(&mut self) {
        self.set_top(self.top() + 7);
    }

    pub(crate) fn inc_top(&mut self) {
        self.set_top(self.top() + 1);
    }

    pub(crate) fn set_cc(&mut self, mask: u16, bits: u16) {
        self.status = (self.status & !mask) | (bits & mask);
    }

    pub(crate) fn raise(&mut self, flags: u16) {
        self.status |= flags & 0x7F;
        if self.status & !self.control & 0x3F != 0 {
            self.status |= ERROR_SUMMARY | BUSY;
        }
    }

    pub(crate) fn summarize(&mut self) {
        self.status &= !(ERROR_SUMMARY | BUSY);
        self.raise(0);
    }

    pub(crate) fn clear_exceptions(&mut self) {
        self.status &= !(0xFF | BUSY);
    }

    pub(crate) fn mm(&self, index: usize) -> u64 {
        self.regs[index & 7].significand
    }

    pub(crate) fn set_mm(&mut self, index: usize, value: u64) {
        self.regs[index & 7] = F80 {
            significand: value,
            sign_exp: 0xFFFF,
        };
        self.enter_mmx();
    }

    pub(crate) fn enter_mmx(&mut self) {
        self.set_top(0);
        for phys in 0..8 {
            self.set_tag(phys, X87::classify_tag(self.regs[phys]));
        }
    }

    pub(crate) fn emms(&mut self) {
        self.set_top(0);
        self.tag = DEFAULT_TAG;
    }

    pub(crate) fn abridged_tag(&self) -> u8 {
        (0..8)
            .filter(|&phys| self.tag_of(phys) != TAG_EMPTY)
            .fold(0, |ftw, phys| ftw | (1 << phys))
    }

    pub(crate) fn set_abridged_tag(&mut self, ftw: u8) {
        for phys in 0..8 {
            let tag = if (ftw >> phys) & 1 != 0 {
                X87::classify_tag(self.regs[phys])
            } else {
                TAG_EMPTY
            };
            self.set_tag(phys, tag);
        }
    }

    pub(crate) fn record_op(&mut self, ip: u64, cs: u16, dp: Option<(u64, u16)>, opcode: u16) {
        self.ip = ip;
        self.cs = cs;
        self.opcode = opcode & 0x7FF;
        if let Some((dp, ds)) = dp {
            self.dp = dp;
            self.ds = ds;
        }
    }
}
