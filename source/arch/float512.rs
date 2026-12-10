use crate::arch::float::{
    div_f32, div_f64, f32_to_f64, f64_to_i64, fma_f32, i64_to_f32, i64_to_f64, mul_f32, mul_f64,
    sqrt_f32, sqrt_f64, sub_f32, sub_f64, MXCSR_DAZ, MXCSR_DE, MXCSR_DEFAULT, MXCSR_FTZ, MXCSR_IE,
    MXCSR_OE, MXCSR_PE, MXCSR_RC_MASK, MXCSR_RC_SHIFT, MXCSR_UE, MXCSR_ZE, QNAN_F32, QNAN_F64,
    RC_DOWN, RC_NEAREST, RC_UP,
};

const FLAGS: u32 = MXCSR_IE | MXCSR_DE | MXCSR_ZE | MXCSR_OE | MXCSR_UE | MXCSR_PE;

type Binary = fn(u64, u64, &mut u32) -> u64;

#[derive(Clone, Copy)]
struct Format {
    bits: u32,
    fraction: u32,
    indefinite: u64,
    mul: Binary,
    sub: Binary,
}

const SINGLE: Format = Format {
    bits: 32,
    fraction: 23,
    indefinite: QNAN_F32 as u64,
    mul: |a, b, mxcsr| mul_f32(a as u32, b as u32, mxcsr).into(),
    sub: |a, b, mxcsr| sub_f32(a as u32, b as u32, mxcsr).into(),
};
const DOUBLE: Format = Format {
    bits: 64,
    fraction: 52,
    indefinite: QNAN_F64,
    mul: mul_f64,
    sub: sub_f64,
};

impl Format {
    fn sign(self) -> u64 {
        1 << (self.bits - 1)
    }

    fn bias(self) -> i32 {
        (1 << (self.bits - self.fraction - 2)) - 1
    }

    fn power(self, exponent: i32) -> u64 {
        ((exponent + self.bias()) as u64) << self.fraction
    }

    fn infinity(self, negative: bool) -> u64 {
        self.power(self.bias() + 1) | self.zero(negative)
    }

    fn zero(self, negative: bool) -> u64 {
        if negative {
            self.sign()
        } else {
            0
        }
    }

    fn negative(self, x: u64) -> bool {
        x & self.sign() != 0
    }

    fn exponent(self, x: u64) -> u64 {
        (x & !self.sign()) >> self.fraction
    }

    fn mantissa(self, x: u64) -> u64 {
        x & ((1 << self.fraction) - 1)
    }

    fn is_zero(self, x: u64) -> bool {
        x & !self.sign() == 0
    }

    fn is_inf(self, x: u64) -> bool {
        x & !self.sign() == self.infinity(false)
    }

    fn is_nan(self, x: u64) -> bool {
        x & !self.sign() > self.infinity(false)
    }

    fn is_denormal(self, x: u64) -> bool {
        self.exponent(x) == 0 && self.mantissa(x) != 0
    }

    fn is_signaling(self, x: u64) -> bool {
        self.is_nan(x) && x & self.quiet_bit() == 0
    }

    fn quiet_bit(self) -> u64 {
        1 << (self.fraction - 1)
    }

    fn quiet(self, x: u64) -> u64 {
        x | self.quiet_bit()
    }

    fn unpack(self, x: u64) -> (bool, i32, u64) {
        let exponent = self.exponent(x) as i32;
        let shift = self.bias() + self.fraction as i32;
        if exponent == 0 {
            (self.negative(x), 1 - shift, self.mantissa(x))
        } else {
            let sig = self.mantissa(x) | 1 << self.fraction;
            (self.negative(x), exponent - shift, sig)
        }
    }

    fn normalize(self, x: u64) -> (i32, u64) {
        let (_, exponent, sig) = self.unpack(x);
        let shift = sig.leading_zeros() as i32 - (63 - self.fraction as i32);
        (
            exponent - shift + self.fraction as i32,
            self.mantissa(sig << shift),
        )
    }

    fn compose(self, negative: bool, exponent: i32, sig: u64) -> u64 {
        let fraction = self.fraction as i32;
        let top = 63 - sig.leading_zeros() as i32;
        let lsb = (exponent + top - fraction).max(1 - self.bias() - fraction);
        let shift = exponent - lsb;
        let sig = if shift >= 0 {
            sig << shift
        } else {
            sig >> -shift
        };
        let field = (lsb + fraction + self.bias() - 1) as u64;
        self.zero(negative) | ((field << self.fraction) + sig)
    }

    fn integer(self, value: i32) -> u64 {
        if value == 0 {
            return 0;
        }
        self.compose(value < 0, 0, value.unsigned_abs().into())
    }
}

fn rounding(mxcsr: u32) -> u32 {
    (mxcsr & MXCSR_RC_MASK) >> MXCSR_RC_SHIFT
}

fn control(imm8: u8, mxcsr: u32) -> u32 {
    if imm8 & 4 != 0 {
        rounding(mxcsr)
    } else {
        u32::from(imm8 & 3)
    }
}

fn daz(f: Format, x: u64, mxcsr: u32) -> u64 {
    if mxcsr & MXCSR_DAZ != 0 && f.is_denormal(x) {
        x & f.sign()
    } else {
        x
    }
}

fn input(f: Format, x: u64, mxcsr: &mut u32) -> u64 {
    let x = daz(f, x, *mxcsr);
    if f.is_denormal(x) {
        *mxcsr |= MXCSR_DE;
    }
    x
}

fn invalid(f: Format, mxcsr: &mut u32) -> u64 {
    *mxcsr |= MXCSR_IE;
    f.indefinite
}

fn nan(f: Format, x: u64, mxcsr: &mut u32) -> Option<u64> {
    if f.is_signaling(x) {
        *mxcsr |= MXCSR_IE;
    }
    f.is_nan(x).then(|| f.quiet(x))
}

fn jam(sig: u128, shift: u32) -> u128 {
    if shift >= 128 {
        u128::from(sig != 0)
    } else {
        sig >> shift | u128::from(sig & ((1 << shift) - 1) != 0)
    }
}

fn round(sig: u128, shift: i32, negative: bool, rc: u32) -> (u128, bool) {
    if shift <= 0 {
        return (sig << -shift, false);
    }
    let bits = if shift >= 2 {
        jam(sig, shift as u32 - 2)
    } else {
        sig << 1
    };
    let (quotient, rest) = (bits >> 2, bits & 3);
    let up = match rc {
        RC_NEAREST => rest > 2 || rest == 2 && quotient & 1 != 0,
        RC_DOWN => negative && rest != 0,
        RC_UP => !negative && rest != 0,
        _ => false,
    };
    (quotient + u128::from(up), rest != 0)
}

fn to_unsigned(a: u64, bits: u32, truncate: bool, mxcsr: &mut u32) -> u64 {
    let indefinite = u64::MAX >> (64 - bits);
    let two63 = DOUBLE.power(63);
    let mut local = *mxcsr & !FLAGS;
    let high = (two63..DOUBLE.sign()).contains(&a);
    let x = if high {
        sub_f64(a, two63, &mut local)
    } else {
        a
    };
    let integer = f64_to_i64(x, truncate, &mut local);
    let value = if high {
        integer as u64 | 1 << 63
    } else {
        integer as u64
    };
    if local & MXCSR_IE != 0 || integer < 0 || value > indefinite {
        *mxcsr |= MXCSR_IE;
        return indefinite;
    }
    *mxcsr |= local & FLAGS;
    value
}

fn scalef(f: Format, a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    if f.is_signaling(a) || f.is_signaling(b) {
        *mxcsr |= MXCSR_IE;
    }
    if f.is_nan(a) && !f.is_signaling(a) && f.is_inf(b) {
        return if f.negative(b) { 0 } else { f.infinity(false) };
    }
    if f.is_nan(a) {
        return f.quiet(a);
    }
    if f.is_nan(b) {
        return f.quiet(b);
    }
    let a = input(f, a, mxcsr);
    let b = daz(f, b, *mxcsr);
    let negative = f.negative(a);
    if f.is_inf(b) {
        let grow = !f.negative(b);
        if grow && f.is_zero(a) || !grow && f.is_inf(a) {
            return invalid(f, mxcsr);
        }
        return if grow {
            f.infinity(negative)
        } else {
            f.zero(negative)
        };
    }
    if f.is_inf(a) || f.is_zero(a) {
        return a;
    }
    let (exponent, fraction) = f.normalize(a);
    let x = f.zero(negative) | f.power(0) | fraction;
    let (floor_negative, floor_exponent, floor_sig) = f.unpack(b);
    let floor_shift = (-floor_exponent).clamp(0, 63) as u32;
    let integer = (floor_sig >> floor_shift).min(1 << 20) as i32;
    let partial = floor_sig & ((1 << floor_shift) - 1) != 0;
    let floor = if floor_negative {
        -integer - i32::from(partial)
    } else {
        integer
    };
    let limit = f.bias() + f.fraction as i32 + 2;
    let total = (exponent + floor).clamp(-limit, limit);
    let half = total / 2;
    let x = (f.mul)(x, f.power(half), mxcsr);
    (f.mul)(x, f.power(total - half), mxcsr)
}

fn getexp(f: Format, a: u64, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = nan(f, a, mxcsr) {
        return nan;
    }
    let a = input(f, a, mxcsr);
    if f.is_zero(a) {
        return f.infinity(true);
    }
    if f.is_inf(a) {
        return f.infinity(false);
    }
    f.integer(f.normalize(a).0)
}

fn getmant(f: Format, a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = nan(f, a, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    let negative = f.negative(a) && imm8 & 4 == 0;
    if f.negative(a) && !f.is_zero(a) && imm8 & 8 != 0 {
        return invalid(f, mxcsr);
    }
    if f.is_zero(a) || f.is_inf(a) {
        return f.zero(negative) | f.power(0);
    }
    let (exponent, fraction) = f.normalize(input(f, a, mxcsr));
    let half = match imm8 & 3 {
        0 => false,
        1 => exponent & 1 != 0,
        2 => true,
        _ => fraction & f.quiet_bit() != 0,
    };
    f.zero(negative) | f.power(-i32::from(half)) | fraction
}

fn rndscale(f: Format, a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = nan(f, a, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    let scale = i32::from(imm8 >> 4);
    let (negative, exponent, sig) = f.unpack(a);
    if exponent + scale >= 0 {
        return a;
    }
    let (integer, inexact) = round(
        sig.into(),
        -exponent - scale,
        negative,
        control(imm8, *mxcsr),
    );
    if inexact && imm8 & 8 == 0 {
        *mxcsr |= MXCSR_PE;
    }
    if integer == 0 {
        return f.zero(negative);
    }
    f.compose(negative, -scale, integer as u64)
}

fn reduce(f: Format, a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = nan(f, a, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    if f.is_inf(a) {
        return 0;
    }
    let rounded = rndscale(f, a, imm8 | 8, mxcsr);
    let mut local = MXCSR_DEFAULT | control(imm8, *mxcsr) << MXCSR_RC_SHIFT;
    let mut result = (f.sub)(a, rounded, &mut local);
    let flush = *mxcsr & MXCSR_FTZ != 0 && *mxcsr & MXCSR_UE << 7 != 0;
    if flush && f.is_denormal(result) {
        result &= f.sign();
        local |= MXCSR_PE;
    }
    if local & MXCSR_PE != 0 && imm8 & 8 == 0 {
        *mxcsr |= MXCSR_PE;
    }
    result
}

fn range(f: Format, a: u64, b: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    if f.is_signaling(a) || f.is_signaling(b) {
        *mxcsr |= MXCSR_IE;
        return f.quiet(if f.is_signaling(a) { a } else { b });
    }
    let a = daz(f, a, *mxcsr);
    let b = daz(f, b, *mxcsr);
    if !f.is_nan(a) && !f.is_nan(b) && (f.is_denormal(a) || f.is_denormal(b)) {
        *mxcsr |= MXCSR_DE;
    }
    let magnitude = |x: u64| (x & !f.sign()) as i64;
    let key = |x: u64| {
        let signed = if f.negative(x) {
            -magnitude(x) - 1
        } else {
            magnitude(x)
        };
        (if imm8 & 2 != 0 { magnitude(x) } else { 0 }, signed)
    };
    let result = if f.is_nan(a) && !f.is_nan(b) {
        b
    } else if f.is_nan(a) || f.is_nan(b) || (key(a) <= key(b)) == (imm8 & 1 == 0) {
        a
    } else {
        b
    };
    match imm8 >> 2 & 3 {
        0 => result & !f.sign() | a & f.sign(),
        1 => result,
        2 => result & !f.sign(),
        _ => result | f.sign(),
    }
}

fn fpclass(f: Format, a: u64, imm8: u8, mxcsr: u32) -> bool {
    let a = daz(f, a, mxcsr);
    let negative = f.negative(a);
    let classes = [
        f.is_nan(a) && !f.is_signaling(a),
        f.is_zero(a) && !negative,
        f.is_zero(a) && negative,
        f.is_inf(a) && !negative,
        f.is_inf(a) && negative,
        f.is_denormal(a),
        negative && !f.is_nan(a) && !f.is_inf(a) && !f.is_zero(a),
        f.is_signaling(a),
    ];
    classes
        .iter()
        .enumerate()
        .any(|(bit, &class)| class && imm8 >> bit & 1 != 0)
}

fn fixupimm(f: Format, dst: u64, src: u64, table: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    let src = daz(f, src, *mxcsr);
    let token = if f.is_signaling(src) {
        1
    } else if f.is_nan(src) {
        0
    } else if f.is_zero(src) {
        2
    } else if src == f.power(0) {
        3
    } else if f.is_inf(src) {
        4 + u32::from(!f.negative(src))
    } else {
        6 + u32::from(!f.negative(src))
    };
    let (ze, ie) = match token {
        2 => (imm8 & 1, imm8 & 2),
        3 => (imm8 & 4, imm8 & 8),
        1 => (0, imm8 & 0x10),
        4 => (0, imm8 & 0x20),
        6 => (0, imm8 & 0x40),
        5 => (0, imm8 & 0x80),
        _ => (0, 0),
    };
    if ze != 0 {
        *mxcsr |= MXCSR_ZE;
    }
    if ie != 0 {
        *mxcsr |= MXCSR_IE;
    }
    let one = f.power(0);
    let max = f.infinity(false) - 1;
    match table >> (token * 4) & 0xF {
        0 => dst,
        1 => src,
        2 => f.quiet(src | f.infinity(false)),
        3 => f.indefinite,
        4 => f.infinity(true),
        5 => f.infinity(false),
        6 => f.infinity(f.negative(src)),
        7 => f.zero(true),
        8 => 0,
        9 => one | f.sign(),
        10 => one,
        11 => f.power(-1),
        12 => f.integer(90),
        13 => {
            if f.bits == 32 {
                std::f32::consts::FRAC_PI_2.to_bits().into()
            } else {
                std::f64::consts::FRAC_PI_2.to_bits()
            }
        }
        14 => max,
        _ => max | f.sign(),
    }
}

pub(crate) fn f32_to_u32(a: u32, truncate: bool, mxcsr: &mut u32) -> u32 {
    let mut local = *mxcsr;
    to_unsigned(f32_to_f64(a, &mut local), 32, truncate, mxcsr) as u32
}

pub(crate) fn f32_to_u64(a: u32, truncate: bool, mxcsr: &mut u32) -> u64 {
    let mut local = *mxcsr;
    to_unsigned(f32_to_f64(a, &mut local), 64, truncate, mxcsr)
}

pub(crate) fn f64_to_u32(a: u64, truncate: bool, mxcsr: &mut u32) -> u32 {
    to_unsigned(a, 32, truncate, mxcsr) as u32
}

pub(crate) fn f64_to_u64(a: u64, truncate: bool, mxcsr: &mut u32) -> u64 {
    to_unsigned(a, 64, truncate, mxcsr)
}

pub(crate) fn u32_to_f32(a: u32, mxcsr: &mut u32) -> u32 {
    i64_to_f32(a.into(), mxcsr)
}

pub(crate) fn u32_to_f64(a: u32, mxcsr: &mut u32) -> u64 {
    i64_to_f64(a.into(), mxcsr)
}

pub(crate) fn u64_to_f32(a: u64, mxcsr: &mut u32) -> u32 {
    match i64::try_from(a) {
        Ok(a) => i64_to_f32(a, mxcsr),
        Err(_) => i64_to_f32((a >> 1 | a & 1) as i64, mxcsr) + (1 << 23),
    }
}

pub(crate) fn u64_to_f64(a: u64, mxcsr: &mut u32) -> u64 {
    match i64::try_from(a) {
        Ok(a) => i64_to_f64(a, mxcsr),
        Err(_) => i64_to_f64((a >> 1 | a & 1) as i64, mxcsr) + (1 << 52),
    }
}

pub(crate) fn rcp14_f32(a: u32, mxcsr: u32) -> u32 {
    let mut local = MXCSR_DEFAULT | mxcsr & (MXCSR_DAZ | MXCSR_FTZ);
    div_f32(1f32.to_bits(), a, &mut local)
}

pub(crate) fn rcp14_f64(a: u64, mxcsr: u32) -> u64 {
    let mut local = MXCSR_DEFAULT | mxcsr & (MXCSR_DAZ | MXCSR_FTZ);
    div_f64(1f64.to_bits(), a, &mut local)
}

pub(crate) fn rsqrt14_f32(a: u32, mxcsr: u32) -> u32 {
    let mut local = MXCSR_DEFAULT | mxcsr & (MXCSR_DAZ | MXCSR_FTZ);
    let root = sqrt_f32(a, &mut local);
    div_f32(1f32.to_bits(), root, &mut local)
}

pub(crate) fn rsqrt14_f64(a: u64, mxcsr: u32) -> u64 {
    let mut local = MXCSR_DEFAULT | mxcsr & (MXCSR_DAZ | MXCSR_FTZ);
    let root = sqrt_f64(a, &mut local);
    div_f64(1f64.to_bits(), root, &mut local)
}

pub(crate) fn scalef_f32(a: u32, b: u32, mxcsr: &mut u32) -> u32 {
    scalef(SINGLE, a.into(), b.into(), mxcsr) as u32
}

pub(crate) fn scalef_f64(a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    scalef(DOUBLE, a, b, mxcsr)
}

pub(crate) fn getexp_f32(a: u32, mxcsr: &mut u32) -> u32 {
    getexp(SINGLE, a.into(), mxcsr) as u32
}

pub(crate) fn getexp_f64(a: u64, mxcsr: &mut u32) -> u64 {
    getexp(DOUBLE, a, mxcsr)
}

pub(crate) fn getmant_f32(a: u32, imm8: u8, mxcsr: &mut u32) -> u32 {
    getmant(SINGLE, a.into(), imm8, mxcsr) as u32
}

pub(crate) fn getmant_f64(a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    getmant(DOUBLE, a, imm8, mxcsr)
}

pub(crate) fn rndscale_f32(a: u32, imm8: u8, mxcsr: &mut u32) -> u32 {
    rndscale(SINGLE, a.into(), imm8, mxcsr) as u32
}

pub(crate) fn rndscale_f64(a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    rndscale(DOUBLE, a, imm8, mxcsr)
}

pub(crate) fn reduce_f32(a: u32, imm8: u8, mxcsr: &mut u32) -> u32 {
    reduce(SINGLE, a.into(), imm8, mxcsr) as u32
}

pub(crate) fn reduce_f64(a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    reduce(DOUBLE, a, imm8, mxcsr)
}

pub(crate) fn range_f32(a: u32, b: u32, imm8: u8, mxcsr: &mut u32) -> u32 {
    range(SINGLE, a.into(), b.into(), imm8, mxcsr) as u32
}

pub(crate) fn range_f64(a: u64, b: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    range(DOUBLE, a, b, imm8, mxcsr)
}

pub(crate) fn fpclass_f32(a: u32, imm8: u8, mxcsr: u32) -> bool {
    fpclass(SINGLE, a.into(), imm8, mxcsr)
}

pub(crate) fn fpclass_f64(a: u64, imm8: u8, mxcsr: u32) -> bool {
    fpclass(DOUBLE, a, imm8, mxcsr)
}

pub(crate) fn fixupimm_f32(dst: u32, src1: u32, table: u32, imm8: u8, mxcsr: &mut u32) -> u32 {
    fixupimm(SINGLE, dst.into(), src1.into(), table.into(), imm8, mxcsr) as u32
}

pub(crate) fn fixupimm_f64(dst: u64, src1: u64, table: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    fixupimm(DOUBLE, dst, src1, table, imm8, mxcsr)
}

pub(crate) fn f32_to_bf16(a: u32) -> u16 {
    if SINGLE.is_nan(a.into()) {
        return (a >> 16) as u16 | 0x40;
    }
    if SINGLE.is_denormal(a.into()) {
        return (a >> 16) as u16 & 0x8000;
    }
    ((a + 0x7FFF + (a >> 16 & 1)) >> 16) as u16
}

pub(crate) fn dpbf16_f32(acc: u32, a: u32, b: u32) -> u32 {
    let mut local = MXCSR_DEFAULT | MXCSR_DAZ | MXCSR_FTZ;
    let high = fma_f32(
        a & 0xFFFF_0000,
        b & 0xFFFF_0000,
        acc,
        false,
        false,
        &mut local,
    );
    fma_f32(a << 16, b << 16, high, false, false, &mut local)
}
