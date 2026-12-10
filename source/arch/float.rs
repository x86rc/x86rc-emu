use std::cmp::Ordering;

pub(crate) const MXCSR_IE: u32 = 1 << 0;
pub(crate) const MXCSR_DE: u32 = 1 << 1;
pub(crate) const MXCSR_ZE: u32 = 1 << 2;
pub(crate) const MXCSR_OE: u32 = 1 << 3;
pub(crate) const MXCSR_UE: u32 = 1 << 4;
pub(crate) const MXCSR_PE: u32 = 1 << 5;
pub(crate) const MXCSR_DAZ: u32 = 1 << 6;
pub(crate) const MXCSR_RC_SHIFT: u32 = 13;
pub(crate) const MXCSR_RC_MASK: u32 = 3 << 13;
pub(crate) const MXCSR_FTZ: u32 = 1 << 15;
pub(crate) const MXCSR_DEFAULT: u32 = 0x1F80;
pub(crate) const MXCSR_MASK: u32 = 0xFFFF;
pub(crate) const RC_NEAREST: u32 = 0;
pub(crate) const RC_DOWN: u32 = 1;
pub(crate) const RC_UP: u32 = 2;
pub(crate) const RC_ZERO: u32 = 3;
pub(crate) const QNAN_F32: u32 = 0xFFC0_0000;
pub(crate) const QNAN_F64: u64 = 0xFFF8_0000_0000_0000;

const FLAGS: u32 = MXCSR_IE | MXCSR_DE | MXCSR_ZE | MXCSR_OE | MXCSR_UE | MXCSR_PE;

#[derive(Clone, Copy)]
struct Format {
    bits: u32,
    fraction: u32,
    indefinite: u64,
}

const HALF: Format = Format {
    bits: 16,
    fraction: 10,
    indefinite: 0xFE00,
};
const SINGLE: Format = Format {
    bits: 32,
    fraction: 23,
    indefinite: QNAN_F32 as u64,
};
const DOUBLE: Format = Format {
    bits: 64,
    fraction: 52,
    indefinite: QNAN_F64,
};

type Unpacked = (bool, i32, u128);

impl Format {
    fn sign(self) -> u64 {
        1 << (self.bits - 1)
    }

    fn bias(self) -> i32 {
        (1 << (self.bits - self.fraction - 2)) - 1
    }

    fn infinity(self, negative: bool) -> u64 {
        let magnitude = ((1 << (self.bits - self.fraction - 1)) - 1) << self.fraction;
        if negative {
            magnitude | self.sign()
        } else {
            magnitude
        }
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

    fn unpack(self, x: u64) -> Unpacked {
        let exponent = self.exponent(x) as i32;
        let mantissa = u128::from(self.mantissa(x));
        let shift = self.bias() + self.fraction as i32;
        if exponent == 0 {
            (self.negative(x), 1 - shift, mantissa)
        } else {
            let implicit = 1 << self.fraction;
            (self.negative(x), exponent - shift, mantissa | implicit)
        }
    }

    fn key(self, x: u64) -> i64 {
        let magnitude = (x & !self.sign()) as i64;
        if self.negative(x) {
            -magnitude
        } else {
            magnitude
        }
    }
}

fn rounding(mxcsr: u32) -> u32 {
    (mxcsr & MXCSR_RC_MASK) >> MXCSR_RC_SHIFT
}

fn daz(f: Format, x: u64, mxcsr: u32) -> u64 {
    if mxcsr & MXCSR_DAZ != 0 && f.is_denormal(x) {
        x & f.sign()
    } else {
        x
    }
}

fn denormal(f: Format, values: &[u64], mxcsr: &mut u32) {
    if values.iter().any(|&x| f.is_denormal(x)) {
        *mxcsr |= MXCSR_DE;
    }
}

fn input(f: Format, x: u64, mxcsr: &mut u32) -> u64 {
    let x = daz(f, x, *mxcsr);
    denormal(f, &[x], mxcsr);
    x
}

fn invalid(f: Format, mxcsr: &mut u32) -> u64 {
    *mxcsr |= MXCSR_IE;
    f.indefinite
}

fn propagate(f: Format, a: u64, b: u64, mxcsr: &mut u32) -> Option<u64> {
    if f.is_signaling(a) || f.is_signaling(b) {
        *mxcsr |= MXCSR_IE;
    }
    if f.is_nan(a) {
        Some(f.quiet(a))
    } else if f.is_nan(b) {
        Some(f.quiet(b))
    } else {
        None
    }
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

fn pack(f: Format, negative: bool, exponent: i32, sig: u128, mxcsr: &mut u32) -> u64 {
    let rc = rounding(*mxcsr);
    let sign = f.zero(negative);
    let width = 128 - sig.leading_zeros() as i32;
    let precision = f.fraction as i32 + 1;
    let (mut rounded, inexact) = round(sig, width - precision, negative, rc);
    let mut top = exponent + width - 1;
    if rounded >> precision != 0 {
        rounded >>= 1;
        top += 1;
    }
    let minimum = 1 - f.bias();
    if top < minimum {
        let um = *mxcsr & (MXCSR_UE << 7) != 0;
        if !um {
            *mxcsr |= MXCSR_UE;
            if inexact {
                *mxcsr |= MXCSR_PE;
            }
            return sign;
        }
        if *mxcsr & MXCSR_FTZ != 0 {
            *mxcsr |= MXCSR_UE | MXCSR_PE;
            return sign;
        }
        let (denormal, inexact) = round(sig, minimum - f.fraction as i32 - exponent, negative, rc);
        if inexact {
            *mxcsr |= MXCSR_UE | MXCSR_PE;
        }
        return sign | denormal as u64;
    }
    if top > f.bias() {
        let om = *mxcsr & (MXCSR_OE << 7) != 0;
        *mxcsr |= MXCSR_OE;
        if om || inexact {
            *mxcsr |= MXCSR_PE;
        }
        let finite = rc == RC_ZERO || rc == RC_DOWN && !negative || rc == RC_UP && negative;
        return f.infinity(negative) - u64::from(finite);
    }
    if inexact {
        *mxcsr |= MXCSR_PE;
    }
    sign | ((top + f.bias()) as u64) << f.fraction | f.mantissa(rounded as u64)
}

fn sum(f: Format, a: Unpacked, b: Unpacked, mxcsr: &mut u32) -> u64 {
    let normalize = |(negative, exponent, sig): Unpacked| {
        if sig == 0 {
            (negative, i32::MIN, 0)
        } else {
            let shift = sig.leading_zeros() as i32 - 2;
            (negative, exponent - shift, sig << shift)
        }
    };
    let (a, b) = (normalize(a), normalize(b));
    let ((sa, ea, ma), (sb, eb, mb)) = if (a.1, a.2) >= (b.1, b.2) {
        (a, b)
    } else {
        (b, a)
    };
    let zero_sign = if sa == sb {
        sa
    } else {
        rounding(*mxcsr) == RC_DOWN
    };
    if ma == 0 {
        return f.zero(zero_sign);
    }
    let mb = jam(mb, ea.saturating_sub(eb) as u32);
    let sig = if sa == sb { ma + mb } else { ma - mb };
    if sig == 0 {
        return f.zero(zero_sign);
    }
    pack(f, sa, ea, sig, mxcsr)
}

fn add(f: Format, a: u64, b: u64, subtract: bool, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = propagate(f, a, b, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    let b = daz(f, b, *mxcsr) ^ f.zero(subtract);
    if f.is_inf(a) && f.is_inf(b) && a != b {
        return invalid(f, mxcsr);
    }
    denormal(f, &[a, b], mxcsr);
    if f.is_inf(a) {
        return a;
    }
    if f.is_inf(b) {
        return b;
    }
    sum(f, f.unpack(a), f.unpack(b), mxcsr)
}

fn mul(f: Format, a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = propagate(f, a, b, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    let b = daz(f, b, *mxcsr);
    let negative = f.negative(a) != f.negative(b);
    let infinite = f.is_inf(a) || f.is_inf(b);
    if infinite && (f.is_zero(a) || f.is_zero(b)) {
        return invalid(f, mxcsr);
    }
    denormal(f, &[a, b], mxcsr);
    if infinite {
        return f.infinity(negative);
    }
    if f.is_zero(a) || f.is_zero(b) {
        return f.zero(negative);
    }
    let (_, ea, ma) = f.unpack(a);
    let (_, eb, mb) = f.unpack(b);
    pack(f, negative, ea + eb, ma * mb, mxcsr)
}

fn div(f: Format, a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = propagate(f, a, b, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    let b = daz(f, b, *mxcsr);
    let negative = f.negative(a) != f.negative(b);
    if f.is_inf(a) && f.is_inf(b) || f.is_zero(a) && f.is_zero(b) {
        return invalid(f, mxcsr);
    }
    if f.is_zero(b) && !f.is_inf(a) {
        *mxcsr |= MXCSR_ZE;
        return f.infinity(negative);
    }
    denormal(f, &[a, b], mxcsr);
    if f.is_inf(a) {
        return f.infinity(negative);
    }
    if f.is_inf(b) || f.is_zero(a) {
        return f.zero(negative);
    }
    let (_, ea, ma) = f.unpack(a);
    let (_, eb, mb) = f.unpack(b);
    let shift = ma.leading_zeros() - 1;
    let dividend = ma << shift;
    let quotient = (dividend / mb) | u128::from(dividend % mb != 0);
    pack(f, negative, ea - shift as i32 - eb, quotient, mxcsr)
}

fn sqrt(f: Format, a: u64, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = propagate(f, a, a, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    if f.is_zero(a) {
        return a;
    }
    if f.negative(a) {
        return invalid(f, mxcsr);
    }
    denormal(f, &[a], mxcsr);
    if f.is_inf(a) {
        return a;
    }
    let (_, exponent, sig) = f.unpack(a);
    let shift = (sig.leading_zeros() as i32 - 2) & !1 | (exponent & 1);
    let radicand = sig << shift;
    let root = radicand.isqrt();
    let root = root | u128::from(root * root != radicand);
    pack(f, false, (exponent - shift) / 2, root, mxcsr)
}

fn fma(f: Format, a: u64, b: u64, c: u64, neg_prod: bool, neg_c: bool, mxcsr: &mut u32) -> u64 {
    if f.is_nan(a) || f.is_nan(b) || f.is_nan(c) {
        if f.is_signaling(a) || f.is_signaling(b) || f.is_signaling(c) {
            *mxcsr |= MXCSR_IE;
        }
        return propagate(f, a, b, mxcsr).unwrap_or(f.quiet(c));
    }
    let a = daz(f, a, *mxcsr);
    let b = daz(f, b, *mxcsr);
    let c = daz(f, c, *mxcsr) ^ f.zero(neg_c);
    let negative = f.negative(a) ^ f.negative(b) ^ neg_prod;
    let infinite = f.is_inf(a) || f.is_inf(b);
    if infinite && (f.is_zero(a) || f.is_zero(b) || f.is_inf(c) && f.negative(c) != negative) {
        return invalid(f, mxcsr);
    }
    denormal(f, &[a, b, c], mxcsr);
    if infinite {
        return f.infinity(negative);
    }
    if f.is_inf(c) {
        return c;
    }
    let (_, ea, ma) = f.unpack(a);
    let (_, eb, mb) = f.unpack(b);
    sum(f, (negative, ea + eb, ma * mb), f.unpack(c), mxcsr)
}

fn select(f: Format, a: u64, b: u64, max: bool, mxcsr: &mut u32) -> u64 {
    let a = daz(f, a, *mxcsr);
    let b = daz(f, b, *mxcsr);
    if f.is_nan(a) || f.is_nan(b) {
        *mxcsr |= MXCSR_IE;
        return b;
    }
    denormal(f, &[a, b], mxcsr);
    let (left, right) = (f.key(a), f.key(b));
    if max && left > right || !max && left < right {
        a
    } else {
        b
    }
}

fn round_integral(f: Format, a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    if let Some(nan) = propagate(f, a, a, mxcsr) {
        return nan;
    }
    let a = daz(f, a, *mxcsr);
    let (negative, exponent, sig) = f.unpack(a);
    if exponent >= 0 || sig == 0 {
        return a;
    }
    let rc = if imm8 & 4 != 0 {
        rounding(*mxcsr)
    } else {
        u32::from(imm8 & 3)
    };
    let (integer, inexact) = round(sig, -exponent, negative, rc);
    if inexact && imm8 & 8 == 0 {
        *mxcsr |= MXCSR_PE;
    }
    if integer == 0 {
        return f.zero(negative);
    }
    pack(f, negative, 0, integer, mxcsr)
}

fn compare(f: Format, a: u64, b: u64, signaling: bool, mxcsr: &mut u32) -> Option<Ordering> {
    if f.is_nan(a) || f.is_nan(b) {
        if signaling || f.is_signaling(a) || f.is_signaling(b) {
            *mxcsr |= MXCSR_IE;
        }
        return None;
    }
    let a = input(f, a, mxcsr);
    let b = input(f, b, mxcsr);
    Some(f.key(a).cmp(&f.key(b)))
}

fn predicate(f: Format, a: u64, b: u64, pred: u8, mxcsr: &mut u32) -> bool {
    let negate = pred & 4 != 0;
    let signaling = matches!(pred & 3, 1 | 2) ^ (pred & 16 != 0);
    match compare(f, a, b, signaling, mxcsr) {
        None => negate ^ (pred & 3 == 3) ^ (pred & 8 != 0),
        Some(order) => {
            let relation = match pred & 3 {
                0 => order.is_eq(),
                1 => order.is_lt(),
                2 => order.is_le(),
                _ => false,
            };
            relation ^ negate
        }
    }
}

fn comi(f: Format, a: u64, b: u64, ordered: bool, mxcsr: &mut u32) -> u64 {
    match compare(f, a, b, ordered, mxcsr) {
        None => 0x45,
        Some(Ordering::Less) => 0x01,
        Some(Ordering::Equal) => 0x40,
        Some(Ordering::Greater) => 0,
    }
}

fn to_integer(f: Format, a: u64, bits: u32, truncate: bool, mxcsr: &mut u32) -> i64 {
    let indefinite = i64::MIN >> (64 - bits);
    let a = daz(f, a, *mxcsr);
    if f.is_nan(a) || f.is_inf(a) {
        *mxcsr |= MXCSR_IE;
        return indefinite;
    }
    let (negative, exponent, sig) = f.unpack(a);
    if exponent >= 64 {
        *mxcsr |= MXCSR_IE;
        return indefinite;
    }
    let rc = if truncate { RC_ZERO } else { rounding(*mxcsr) };
    let (integer, inexact) = round(sig, -exponent, negative, rc);
    if integer > (1 << (bits - 1)) - u128::from(!negative) {
        *mxcsr |= MXCSR_IE;
        return indefinite;
    }
    if inexact {
        *mxcsr |= MXCSR_PE;
    }
    if negative {
        (integer as i64).wrapping_neg()
    } else {
        integer as i64
    }
}

fn from_integer(f: Format, value: i64, mxcsr: &mut u32) -> u64 {
    if value == 0 {
        return 0;
    }
    pack(f, value < 0, 0, value.unsigned_abs().into(), mxcsr)
}

fn convert(from: Format, to: Format, x: u64, mxcsr: &mut u32) -> u64 {
    let negative = from.negative(x);
    if from.is_nan(x) {
        if from.is_signaling(x) {
            *mxcsr |= MXCSR_IE;
        }
        let mantissa = from.mantissa(x);
        let mantissa = if to.fraction > from.fraction {
            mantissa << (to.fraction - from.fraction)
        } else {
            mantissa >> (from.fraction - to.fraction)
        };
        return to.quiet(to.infinity(negative) | mantissa);
    }
    if from.is_inf(x) {
        return to.infinity(negative);
    }
    let (_, exponent, sig) = from.unpack(x);
    if sig == 0 {
        return to.zero(negative);
    }
    pack(to, negative, exponent, sig, mxcsr)
}

pub(crate) fn add_f32(a: u32, b: u32, mxcsr: &mut u32) -> u32 {
    add(SINGLE, a.into(), b.into(), false, mxcsr) as u32
}

pub(crate) fn sub_f32(a: u32, b: u32, mxcsr: &mut u32) -> u32 {
    add(SINGLE, a.into(), b.into(), true, mxcsr) as u32
}

pub(crate) fn mul_f32(a: u32, b: u32, mxcsr: &mut u32) -> u32 {
    mul(SINGLE, a.into(), b.into(), mxcsr) as u32
}

pub(crate) fn div_f32(a: u32, b: u32, mxcsr: &mut u32) -> u32 {
    div(SINGLE, a.into(), b.into(), mxcsr) as u32
}

pub(crate) fn sqrt_f32(a: u32, mxcsr: &mut u32) -> u32 {
    sqrt(SINGLE, a.into(), mxcsr) as u32
}

pub(crate) fn min_f32(a: u32, b: u32, mxcsr: &mut u32) -> u32 {
    select(SINGLE, a.into(), b.into(), false, mxcsr) as u32
}

pub(crate) fn max_f32(a: u32, b: u32, mxcsr: &mut u32) -> u32 {
    select(SINGLE, a.into(), b.into(), true, mxcsr) as u32
}

pub(crate) fn add_f64(a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    add(DOUBLE, a, b, false, mxcsr)
}

pub(crate) fn sub_f64(a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    add(DOUBLE, a, b, true, mxcsr)
}

pub(crate) fn mul_f64(a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    mul(DOUBLE, a, b, mxcsr)
}

pub(crate) fn div_f64(a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    div(DOUBLE, a, b, mxcsr)
}

pub(crate) fn sqrt_f64(a: u64, mxcsr: &mut u32) -> u64 {
    sqrt(DOUBLE, a, mxcsr)
}

pub(crate) fn min_f64(a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    select(DOUBLE, a, b, false, mxcsr)
}

pub(crate) fn max_f64(a: u64, b: u64, mxcsr: &mut u32) -> u64 {
    select(DOUBLE, a, b, true, mxcsr)
}

pub(crate) fn fma_f32(a: u32, b: u32, c: u32, neg_prod: bool, neg_c: bool, mxcsr: &mut u32) -> u32 {
    fma(SINGLE, a.into(), b.into(), c.into(), neg_prod, neg_c, mxcsr) as u32
}

pub(crate) fn fma_f64(a: u64, b: u64, c: u64, neg_prod: bool, neg_c: bool, mxcsr: &mut u32) -> u64 {
    fma(DOUBLE, a, b, c, neg_prod, neg_c, mxcsr)
}

pub(crate) fn rcp_f32(a: u32) -> u32 {
    let mut local = MXCSR_DEFAULT | MXCSR_DAZ | MXCSR_FTZ;
    let result = div(SINGLE, 1f32.to_bits().into(), a.into(), &mut local) as u32;
    if result & 0x7FFF_FFFF == 0x0080_0000 {
        result & 0x8000_0000
    } else {
        result
    }
}

pub(crate) fn rsqrt_f32(a: u32) -> u32 {
    let mut local = MXCSR_DEFAULT | MXCSR_DAZ | MXCSR_FTZ;
    let root = sqrt(SINGLE, a.into(), &mut local);
    div(SINGLE, 1f32.to_bits().into(), root, &mut local) as u32
}

pub(crate) fn round_f32(a: u32, imm8: u8, mxcsr: &mut u32) -> u32 {
    round_integral(SINGLE, a.into(), imm8, mxcsr) as u32
}

pub(crate) fn round_f64(a: u64, imm8: u8, mxcsr: &mut u32) -> u64 {
    round_integral(DOUBLE, a, imm8, mxcsr)
}

pub(crate) fn cmp_f32(a: u32, b: u32, pred: u8, mxcsr: &mut u32) -> u32 {
    if predicate(SINGLE, a.into(), b.into(), pred & 31, mxcsr) {
        u32::MAX
    } else {
        0
    }
}

pub(crate) fn cmp_f64(a: u64, b: u64, pred: u8, mxcsr: &mut u32) -> u64 {
    if predicate(DOUBLE, a, b, pred & 31, mxcsr) {
        u64::MAX
    } else {
        0
    }
}

pub(crate) fn comi_f32(a: u32, b: u32, ordered: bool, mxcsr: &mut u32) -> u64 {
    comi(SINGLE, a.into(), b.into(), ordered, mxcsr)
}

pub(crate) fn comi_f64(a: u64, b: u64, ordered: bool, mxcsr: &mut u32) -> u64 {
    comi(DOUBLE, a, b, ordered, mxcsr)
}

pub(crate) fn f32_to_f64(a: u32, mxcsr: &mut u32) -> u64 {
    let a = input(SINGLE, a.into(), mxcsr);
    convert(SINGLE, DOUBLE, a, mxcsr)
}

pub(crate) fn f64_to_f32(a: u64, mxcsr: &mut u32) -> u32 {
    let a = input(DOUBLE, a, mxcsr);
    convert(DOUBLE, SINGLE, a, mxcsr) as u32
}

pub(crate) fn f32_to_i32(a: u32, truncate: bool, mxcsr: &mut u32) -> i32 {
    to_integer(SINGLE, a.into(), 32, truncate, mxcsr) as i32
}

pub(crate) fn f32_to_i64(a: u32, truncate: bool, mxcsr: &mut u32) -> i64 {
    to_integer(SINGLE, a.into(), 64, truncate, mxcsr)
}

pub(crate) fn f64_to_i32(a: u64, truncate: bool, mxcsr: &mut u32) -> i32 {
    to_integer(DOUBLE, a, 32, truncate, mxcsr) as i32
}

pub(crate) fn f64_to_i64(a: u64, truncate: bool, mxcsr: &mut u32) -> i64 {
    to_integer(DOUBLE, a, 64, truncate, mxcsr)
}

pub(crate) fn i32_to_f32(a: i32, mxcsr: &mut u32) -> u32 {
    from_integer(SINGLE, a.into(), mxcsr) as u32
}

pub(crate) fn i64_to_f32(a: i64, mxcsr: &mut u32) -> u32 {
    from_integer(SINGLE, a, mxcsr) as u32
}

pub(crate) fn i32_to_f64(a: i32, mxcsr: &mut u32) -> u64 {
    from_integer(DOUBLE, a.into(), mxcsr)
}

pub(crate) fn i64_to_f64(a: i64, mxcsr: &mut u32) -> u64 {
    from_integer(DOUBLE, a, mxcsr)
}

pub(crate) fn f16_to_f32(a: u16, mxcsr: &mut u32) -> u32 {
    convert(HALF, SINGLE, a.into(), mxcsr) as u32
}

pub(crate) fn f32_to_f16(a: u32, imm8: u8, mxcsr: &mut u32) -> u16 {
    let rc = if imm8 & 4 != 0 {
        rounding(*mxcsr)
    } else {
        u32::from(imm8 & 3)
    };
    let mut local = *mxcsr & !(MXCSR_RC_MASK | MXCSR_FTZ) | rc << MXCSR_RC_SHIFT;
    let a = input(SINGLE, a.into(), &mut local);
    let result = convert(SINGLE, HALF, a, &mut local) as u16;
    *mxcsr |= local & FLAGS;
    result
}
