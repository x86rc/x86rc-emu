use std::cmp::Ordering;

pub(crate) const EXC_INVALID: u16 = 0x01;
pub(crate) const EXC_DENORMAL: u16 = 0x02;
pub(crate) const EXC_ZERO_DIV: u16 = 0x04;
pub(crate) const EXC_OVERFLOW: u16 = 0x08;
pub(crate) const EXC_UNDERFLOW: u16 = 0x10;
pub(crate) const EXC_PRECISION: u16 = 0x20;
pub(crate) const EXC_STACK: u16 = 0x40;
pub(crate) const CC_C0: u16 = 0x0100;
pub(crate) const CC_C1: u16 = 0x0200;
pub(crate) const CC_C2: u16 = 0x0400;
pub(crate) const CC_C3: u16 = 0x4000;

const BIAS: i32 = 0x3FFF;
const DEFAULT: u16 = 0x037F;
const EXTENDED: u16 = 0x0300;
const INTEGER: u64 = 1 << 63;
const QUIET: u64 = 1 << 62;
const BCD_INDEFINITE: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];
const PIO2: [u64; 4] = [0, 0, 0xC000_0000_0000_0000, 0xC90F_DAA2_2168_C234];
const SQRT2: u128 = 0xB504_F333_F9DE_6484_597D_89B3_754A_BE9F;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rounding {
    Nearest = 0,
    Down = 1,
    Up = 2,
    Zero = 3,
}

impl Rounding {
    pub(crate) fn from_bits(bits: u16) -> Rounding {
        match bits & 3 {
            0 => Rounding::Nearest,
            1 => Rounding::Down,
            2 => Rounding::Up,
            _ => Rounding::Zero,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Precision {
    Single = 0,
    Double = 2,
    Extended = 3,
}

impl Precision {
    pub(crate) fn from_bits(bits: u16) -> Precision {
        match bits & 3 {
            0 => Precision::Single,
            2 => Precision::Double,
            _ => Precision::Extended,
        }
    }

    fn bits(self) -> u32 {
        match self {
            Precision::Single => 24,
            Precision::Double => 53,
            Precision::Extended => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct F80 {
    pub significand: u64,
    pub sign_exp: u16,
}

pub(crate) fn const_pi(rc: Rounding) -> F80 {
    constant(0x4000, 0xC90F_DAA2_2168_C234, true, rc)
}

pub(crate) fn const_l2t(rc: Rounding) -> F80 {
    constant(0x4000, 0xD49A_784B_CD1B_8AFE, false, rc)
}

pub(crate) fn const_l2e(rc: Rounding) -> F80 {
    constant(0x3FFF, 0xB8AA_3B29_5C17_F0BB, true, rc)
}

pub(crate) fn const_lg2(rc: Rounding) -> F80 {
    constant(0x3FFD, 0x9A20_9A84_FBCF_F798, true, rc)
}

pub(crate) fn const_ln2(rc: Rounding) -> F80 {
    constant(0x3FFE, 0xB172_17F7_D1CF_79AB, true, rc)
}

fn constant(sign_exp: u16, truncated: u64, nearest_up: bool, rc: Rounding) -> F80 {
    let up = match rc {
        Rounding::Nearest => nearest_up,
        Rounding::Up => true,
        Rounding::Down | Rounding::Zero => false,
    };
    F80 {
        significand: truncated + u64::from(up),
        sign_exp,
    }
}

impl F80 {
    pub(crate) const ZERO: F80 = F80 {
        significand: 0,
        sign_exp: 0,
    };
    pub(crate) const ONE: F80 = F80 {
        significand: INTEGER,
        sign_exp: 0x3FFF,
    };
    pub(crate) const IND: F80 = F80 {
        significand: 0xC000_0000_0000_0000,
        sign_exp: 0xFFFF,
    };
    pub(crate) const POS_INF: F80 = F80 {
        significand: INTEGER,
        sign_exp: 0x7FFF,
    };
    pub(crate) const NEG_INF: F80 = F80 {
        significand: INTEGER,
        sign_exp: 0xFFFF,
    };

    pub(crate) fn from_bytes(bytes: [u8; 10]) -> F80 {
        F80 {
            significand: u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            sign_exp: u16::from_le_bytes([bytes[8], bytes[9]]),
        }
    }

    pub(crate) fn to_bytes(self) -> [u8; 10] {
        let mut bytes = [0; 10];
        bytes[..8].copy_from_slice(&self.significand.to_le_bytes());
        bytes[8..].copy_from_slice(&self.sign_exp.to_le_bytes());
        bytes
    }

    pub(crate) fn sign(self) -> bool {
        self.sign_exp >> 15 != 0
    }

    pub(crate) fn exponent(self) -> u16 {
        self.sign_exp & 0x7FFF
    }

    pub(crate) fn neg(self) -> F80 {
        self.with_sign(!self.sign())
    }

    pub(crate) fn abs(self) -> F80 {
        self.with_sign(false)
    }

    pub(crate) fn with_sign(self, neg: bool) -> F80 {
        F80 {
            sign_exp: (self.sign_exp & 0x7FFF) | (u16::from(neg) << 15),
            ..self
        }
    }

    pub(crate) fn is_zero(self) -> bool {
        self.exponent() == 0 && self.significand == 0
    }

    pub(crate) fn is_inf(self) -> bool {
        self.exponent() == 0x7FFF && self.significand == INTEGER
    }

    pub(crate) fn is_nan(self) -> bool {
        self.exponent() == 0x7FFF && self.significand > INTEGER
    }

    pub(crate) fn is_snan(self) -> bool {
        self.is_nan() && self.significand & QUIET == 0
    }

    pub(crate) fn is_qnan(self) -> bool {
        self.is_nan() && self.significand & QUIET != 0
    }

    pub(crate) fn is_denormal(self) -> bool {
        self.exponent() == 0 && self.significand != 0
    }

    pub(crate) fn is_unsupported(self) -> bool {
        self.exponent() != 0 && self.significand & INTEGER == 0
    }

    pub(crate) fn from_f32(bits: u32) -> (F80, u16) {
        from_ieee(u64::from(bits), 8, 23)
    }

    pub(crate) fn to_f32(self, control: u16) -> (u32, u16) {
        let (bits, flags) = self.to_ieee(8, 23, control);
        (bits as u32, flags)
    }

    pub(crate) fn from_f64(bits: u64) -> (F80, u16) {
        from_ieee(bits, 11, 52)
    }

    pub(crate) fn to_f64(self, control: u16) -> (u64, u16) {
        self.to_ieee(11, 52, control)
    }

    pub(crate) fn from_i64(value: i64) -> F80 {
        F80::from_int(value < 0, value.unsigned_abs())
    }

    pub(crate) fn to_i16(self, rc: Rounding) -> (i16, u16) {
        let (value, flags) = self.to_int(16, rc);
        (value as i16, flags)
    }

    pub(crate) fn to_i32(self, rc: Rounding) -> (i32, u16) {
        let (value, flags) = self.to_int(32, rc);
        (value as i32, flags)
    }

    pub(crate) fn to_i64(self, rc: Rounding) -> (i64, u16) {
        self.to_int(64, rc)
    }

    pub(crate) fn from_bcd(bytes: [u8; 10]) -> F80 {
        let value = bytes[..9].iter().rev().fold(0, |value, &byte| {
            value * 100 + u64::from(byte >> 4) * 10 + u64::from(byte & 15)
        });
        F80::from_int(bytes[9] & 0x80 != 0, value)
    }

    pub(crate) fn to_bcd(self, rc: Rounding) -> ([u8; 10], u16) {
        let (neg, exp, sig) = self.unpack();
        if self.is_unsupported() || exp > BIAS + 63 {
            return (BCD_INDEFINITE, EXC_INVALID);
        }
        let (value, flags) = integer(neg, exp, sig, rc);
        if value > 999_999_999_999_999_999 {
            return (BCD_INDEFINITE, EXC_INVALID);
        }
        let mut digits = value as u64;
        let mut bytes = [0; 10];
        for byte in &mut bytes[..9] {
            *byte = ((digits % 10) | ((digits / 10 % 10) << 4)) as u8;
            digits /= 100;
        }
        bytes[9] = u8::from(neg) << 7;
        (bytes, flags)
    }

    pub(crate) fn add(self, rhs: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(self, rhs) {
            return nan;
        }
        let rc = Rounding::from_bits(control >> 10);
        let denormal = denormal(self, rhs);
        if self.is_inf() || rhs.is_inf() {
            if self.is_inf() && rhs.is_inf() && self.sign() != rhs.sign() {
                return (F80::IND, EXC_INVALID);
            }
            return (if self.is_inf() { self } else { rhs }, denormal);
        }
        if self.is_zero() && rhs.is_zero() {
            let neg = if self.sign() == rhs.sign() {
                self.sign()
            } else {
                rc == Rounding::Down
            };
            return (F80::ZERO.with_sign(neg), 0);
        }
        let (left, right) = (self.unpack(), rhs.unpack());
        let key = |(_, exp, sig): (bool, i32, u64)| (sig != 0, exp, sig);
        let ((neg, exp, big), (small_neg, small_exp, small)) = if key(left) >= key(right) {
            (left, right)
        } else {
            (right, left)
        };
        let big = u128::from(big) << 63;
        let small = shr_sticky(u128::from(small) << 63, (exp - small_exp) as u32);
        let sum = if neg == small_neg {
            big + small
        } else {
            big - small
        };
        if sum == 0 {
            return (F80::ZERO.with_sign(rc == Rounding::Down), denormal);
        }
        let (result, flags) = pack(neg, exp + 1, sum, control);
        (result, flags | denormal)
    }

    pub(crate) fn sub(self, rhs: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(self, rhs) {
            return nan;
        }
        self.add(rhs.neg(), control)
    }

    pub(crate) fn mul(self, rhs: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(self, rhs) {
            return nan;
        }
        let neg = self.sign() != rhs.sign();
        if (self.is_inf() && rhs.is_zero()) || (self.is_zero() && rhs.is_inf()) {
            return (F80::IND, EXC_INVALID);
        }
        let denormal = denormal(self, rhs);
        if self.is_inf() || rhs.is_inf() {
            return (F80::POS_INF.with_sign(neg), denormal);
        }
        if self.is_zero() || rhs.is_zero() {
            return (F80::ZERO.with_sign(neg), denormal);
        }
        let (_, left_exp, left) = self.unpack();
        let (_, right_exp, right) = rhs.unpack();
        let product = u128::from(left) * u128::from(right);
        let (result, flags) = pack(neg, left_exp + right_exp - BIAS + 1, product, control);
        (result, flags | denormal)
    }

    pub(crate) fn div(self, rhs: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(self, rhs) {
            return nan;
        }
        let neg = self.sign() != rhs.sign();
        if (self.is_inf() && rhs.is_inf()) || (self.is_zero() && rhs.is_zero()) {
            return (F80::IND, EXC_INVALID);
        }
        let denormal = denormal(self, rhs);
        if self.is_inf() {
            return (F80::POS_INF.with_sign(neg), denormal);
        }
        if rhs.is_zero() {
            return (F80::POS_INF.with_sign(neg), EXC_ZERO_DIV);
        }
        if self.is_zero() || rhs.is_inf() {
            return (F80::ZERO.with_sign(neg), denormal);
        }
        let (_, left_exp, left) = self.unpack();
        let (_, right_exp, right) = rhs.unpack();
        let (dividend, exp) = if left >= right {
            (u128::from(left) << 63, left_exp - right_exp + BIAS)
        } else {
            (u128::from(left) << 64, left_exp - right_exp + BIAS - 1)
        };
        let divisor = u128::from(right);
        let rest = (dividend % divisor) << 64;
        let quotient =
            ((dividend / divisor) << 64) | (rest / divisor) | u128::from(rest % divisor != 0);
        let (result, flags) = pack(neg, exp, quotient, control);
        (result, flags | denormal)
    }

    pub(crate) fn sqrt(self, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(self, self) {
            return nan;
        }
        if self.is_zero() || (self.is_inf() && !self.sign()) {
            return (self, 0);
        }
        if self.sign() {
            return (F80::IND, EXC_INVALID);
        }
        let (_, exp, sig) = self.unpack();
        let power = exp - BIAS - 63;
        let (value, half) = if power % 2 == 0 {
            (u128::from(sig) << 64, power / 2 - 32)
        } else {
            (u128::from(sig) << 63, (power - 63) / 2)
        };
        let root = value.isqrt();
        let rest = value - root * root;
        let rounded = (root << 64) | (u128::from(rest > root) << 63) | u128::from(rest != 0);
        let (result, flags) = pack(false, half + 63 + BIAS, rounded, control);
        (result, flags | denormal(self, self))
    }

    pub(crate) fn round_to_int(self, rc: Rounding) -> (F80, u16) {
        if let Some(nan) = nan_result(self, self) {
            return nan;
        }
        if i32::from(self.exponent()) >= BIAS + 63 {
            return (self, 0);
        }
        let (neg, exp, sig) = self.unpack();
        let (value, flags) = integer(neg, exp, sig, rc);
        (
            F80::from_int(neg, value as u64),
            flags | denormal(self, self),
        )
    }

    pub(crate) fn rem(self, rhs: F80, ieee: bool) -> (F80, u16, u16) {
        if let Some((nan, flags)) = nan_result(self, rhs) {
            return (nan, 0, flags);
        }
        if self.is_inf() || rhs.is_zero() {
            return (F80::IND, 0, EXC_INVALID);
        }
        let denormal = denormal(self, rhs);
        let (neg, left_exp, left) = self.unpack();
        let (_, right_exp, right) = rhs.unpack();
        let diff = left_exp - right_exp;
        let partial = diff >= 64;
        let shift = if partial { 32 | (diff & 31) } else { diff };
        if self.is_zero() || rhs.is_inf() || shift < -1 || (shift == -1 && !ieee) {
            let value = u128::from(left) << 64;
            let (result, _) = pack(neg, left_exp, value, DEFAULT);
            return (result, 0, denormal);
        }
        let divisor = u128::from(right) << 1;
        let dividend = u128::from(left) << (shift + 1);
        let (mut quotient, mut rest, mut neg) = (dividend / divisor, dividend % divisor, neg);
        if ieee && !partial && (2 * rest > divisor || (2 * rest == divisor && quotient & 1 != 0)) {
            quotient += 1;
            rest = divisor - rest;
            neg = !neg;
        }
        let bit = |index: u32, flag: u16| u16::from((quotient >> index) & 1 != 0) * flag;
        let cc = if partial {
            CC_C2
        } else {
            bit(0, CC_C1) | bit(1, CC_C3) | bit(2, CC_C0)
        };
        let (result, flags) = pack(neg, right_exp + diff - shift + 63, rest, DEFAULT);
        (result, cc, flags | denormal)
    }

    pub(crate) fn scale(self, exp: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(self, exp) {
            return nan;
        }
        let denormal = denormal(self, exp);
        if exp.is_inf() {
            let invalid = if exp.sign() {
                self.is_inf()
            } else {
                self.is_zero()
            };
            if invalid {
                return (F80::IND, EXC_INVALID);
            }
            let result = if exp.sign() { F80::ZERO } else { F80::POS_INF };
            return (result.with_sign(self.sign()), denormal);
        }
        if self.is_zero() || self.is_inf() {
            return (self, denormal);
        }
        let (_, power, bits) = exp.unpack();
        let count = if power < BIAS {
            0
        } else {
            (bits >> (63 - (power - BIAS).min(17))) as i32
        };
        let (neg, value_exp, sig) = self.unpack();
        let value_exp = if exp.sign() {
            value_exp - count
        } else {
            value_exp + count
        };
        let (result, flags) = pack(neg, value_exp, u128::from(sig) << 64, control | EXTENDED);
        (result, flags | denormal)
    }

    pub(crate) fn extract(self) -> (F80, F80, u16) {
        if let Some((nan, flags)) = nan_result(self, self) {
            return (nan, nan, flags);
        }
        if self.is_zero() {
            return (F80::NEG_INF, self, EXC_ZERO_DIV);
        }
        if self.is_inf() {
            return (F80::POS_INF, self, 0);
        }
        let (neg, exp, sig) = self.unpack();
        let significand = F80 {
            significand: sig,
            sign_exp: (u16::from(neg) << 15) | 0x3FFF,
        };
        let exponent = F80::from_i64(i64::from(exp - BIAS));
        (exponent, significand, denormal(self, self))
    }

    pub(crate) fn compare(self, rhs: F80, quiet: bool) -> (u16, u16) {
        let unordered = CC_C3 | CC_C2 | CC_C0;
        if self.is_unsupported() || rhs.is_unsupported() {
            return (unordered, EXC_INVALID);
        }
        if self.is_nan() || rhs.is_nan() {
            let invalid = !quiet || self.is_snan() || rhs.is_snan();
            return (unordered, u16::from(invalid) * EXC_INVALID);
        }
        let cc = match self.order(rhs) {
            Ordering::Less => CC_C0,
            Ordering::Equal => CC_C3,
            Ordering::Greater => 0,
        };
        (cc, denormal(self, rhs))
    }

    pub(crate) fn fxam(self, empty: bool) -> u16 {
        let class = if empty {
            CC_C3 | CC_C0
        } else if self.is_unsupported() {
            0
        } else if self.is_nan() {
            CC_C0
        } else if self.is_inf() {
            CC_C2 | CC_C0
        } else if self.is_zero() {
            CC_C3
        } else if self.is_denormal() {
            CC_C3 | CC_C2
        } else {
            CC_C2
        };
        class | (u16::from(self.sign()) * CC_C1)
    }

    pub(crate) fn sin(self, control: u16) -> (F80, u16, u16) {
        if self.is_zero() {
            return (self, 0, 0);
        }
        match self.trig() {
            Ok((sin, _, flags)) => finish(sin, flags, control),
            Err(special) => special,
        }
    }

    pub(crate) fn cos(self, control: u16) -> (F80, u16, u16) {
        if self.is_zero() {
            return (F80::ONE, 0, 0);
        }
        match self.trig() {
            Ok((_, cos, flags)) => finish(cos, flags, control),
            Err(special) => special,
        }
    }

    pub(crate) fn sincos(self, control: u16) -> (F80, F80, u16, u16) {
        if self.is_zero() {
            return (self, F80::ONE, 0, 0);
        }
        match self.trig() {
            Ok((sin, cos, flags)) => {
                let (sin, cc, sin_flags) = finish(sin, flags, control);
                let (cos, _, cos_flags) = finish(cos, flags, control);
                (sin, cos, cc, sin_flags | cos_flags)
            }
            Err((result, cc, flags)) => (result, result, cc, flags),
        }
    }

    pub(crate) fn tan(self, control: u16) -> (F80, u16, u16) {
        if self.is_zero() {
            return (self, 0, 0);
        }
        match self.trig() {
            Ok((sin, _, flags)) if self.is_tiny() => {
                let x = Wide::from_f80(self);
                if x.sig & 1 << 64 != 0 {
                    return finish(sin, flags, control);
                }
                let (tan, rounding) = pack(x.neg, x.exp + BIAS, x.sig, control | EXTENDED);
                let tiny = u16::from(tan.exponent() == 0) * EXC_UNDERFLOW;
                (tan, 0, rounding | flags | tiny | EXC_PRECISION)
            }
            Ok((sin, cos, flags)) => finish(sin.div(cos), flags, control),
            Err(special) => special,
        }
    }

    pub(crate) fn atan2(y: F80, x: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(y, x) {
            return nan;
        }
        let pi = Wide::PI;
        let angle = if y.is_inf() {
            if !x.is_inf() {
                pi.scale(-1)
            } else if x.sign() {
                pi.sub(pi.scale(-2))
            } else {
                pi.scale(-2)
            }
        } else if y.is_zero() || x.is_inf() {
            if !x.sign() {
                return (F80::ZERO.with_sign(y.sign()), denormal(y, x));
            }
            pi
        } else if x.is_zero() {
            pi.scale(-1)
        } else {
            let (y_abs, x_abs) = (Wide::from_f80(y.abs()), Wide::from_f80(x.abs()));
            let angle = if y_abs.magnitude() > x_abs.magnitude() {
                pi.scale(-1).sub(atan(x_abs.div(y_abs)))
            } else {
                atan(y_abs.div(x_abs))
            };
            if x.sign() {
                pi.sub(angle)
            } else {
                angle
            }
        };
        let (result, flags) = Wide {
            neg: y.sign(),
            ..angle
        }
        .to_f80(control);
        (result, flags | denormal(y, x))
    }

    pub(crate) fn f2xm1(self, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(self, self) {
            return nan;
        }
        if self.is_zero() {
            return (self, 0);
        }
        if self.is_inf() {
            return (if self.sign() { F80::ONE.neg() } else { self }, 0);
        }
        if self == F80::ONE.neg() {
            let half = F80 {
                significand: INTEGER,
                sign_exp: 0xBFFE,
            };
            return (half, EXC_PRECISION);
        }
        if self.exponent() >= 0x3FFF && self != F80::ONE {
            return (self, EXC_PRECISION);
        }
        let y = Wide::from_f80(self).mul(Wide::LN2);
        let mut term = y;
        let (result, flags) = series(y, |k| {
            term = term.mul(y).div_int(k + 1);
            term
        })
        .to_f80(control);
        (result, flags | denormal(self, self))
    }

    pub(crate) fn fyl2x(y: F80, x: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(y, x) {
            return nan;
        }
        if x.sign() && !x.is_zero() {
            return (F80::IND, EXC_INVALID);
        }
        let denormal = denormal(y, x);
        if x.is_zero() || x.is_inf() || x == F80::ONE || y.is_zero() || y.is_inf() {
            let log = if x.is_zero() {
                F80::NEG_INF
            } else if x.is_inf() {
                F80::POS_INF
            } else {
                match x.order(F80::ONE) {
                    Ordering::Less => F80::ONE.neg(),
                    Ordering::Equal => F80::ZERO,
                    Ordering::Greater => F80::ONE,
                }
            };
            let zero_div = x.is_zero() && !y.is_zero() && !y.is_inf();
            let (result, flags) = y.mul(log, control | EXTENDED);
            return (
                result,
                if zero_div {
                    EXC_ZERO_DIV
                } else {
                    flags | denormal
                },
            );
        }
        let x = Wide::from_f80(x);
        let log = log2(x, x.sub(Wide::ONE));
        let (result, flags) = Wide::from_f80(y).mul(log).to_f80(control);
        (result, flags | denormal)
    }

    pub(crate) fn fyl2xp1(y: F80, x: F80, control: u16) -> (F80, u16) {
        if let Some(nan) = nan_result(y, x) {
            return nan;
        }
        if x == F80::NEG_INF {
            return (F80::IND, EXC_INVALID);
        }
        let denormal = denormal(y, x);
        if x.order(F80::ONE.neg()) != Ordering::Greater {
            if y.is_zero() || y.is_inf() {
                return (y.neg(), 0);
            }
            return (x, EXC_PRECISION | denormal);
        }
        if x.is_zero() || x.is_inf() || y.is_zero() || y.is_inf() {
            let log = if x.is_zero() || x.is_inf() {
                x
            } else {
                F80::ONE.with_sign(x.sign())
            };
            let (result, flags) = y.mul(log, control | EXTENDED);
            return (result, flags | denormal);
        }
        let x = Wide::from_f80(x);
        let log = log2(Wide::ONE.add(x), x);
        let (result, flags) = Wide::from_f80(y).mul(log).to_f80(control);
        (result, flags | denormal)
    }

    fn from_int(neg: bool, value: u64) -> F80 {
        let zeros = value.leading_zeros() % 64;
        let exp = if value == 0 {
            0
        } else {
            0x3FFF + 63 - zeros as u16
        };
        F80 {
            significand: value << zeros,
            sign_exp: (u16::from(neg) << 15) | exp,
        }
    }

    fn unpack(self) -> (bool, i32, u64) {
        let zeros = if self.exponent() == 0 {
            self.significand.leading_zeros() % 64
        } else {
            0
        };
        let exp = i32::from(self.exponent().max(1)) - zeros as i32;
        (self.sign(), exp, self.significand << zeros)
    }

    pub(crate) fn quiet(self) -> F80 {
        F80 {
            significand: self.significand | QUIET,
            ..self
        }
    }

    fn order(self, rhs: F80) -> Ordering {
        let magnitude = |value: F80| (value.exponent().max(1), value.significand);
        if self.is_zero() && rhs.is_zero() {
            Ordering::Equal
        } else if self.sign() != rhs.sign() {
            if self.sign() {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        } else if self.sign() {
            magnitude(rhs).cmp(&magnitude(self))
        } else {
            magnitude(self).cmp(&magnitude(rhs))
        }
    }

    fn to_int(self, bits: u32, rc: Rounding) -> (i64, u16) {
        let invalid = (i64::MIN >> (64 - bits), EXC_INVALID);
        let (neg, exp, sig) = self.unpack();
        if self.is_unsupported() || exp > BIAS + 63 {
            return invalid;
        }
        let (value, flags) = integer(neg, exp, sig, rc);
        if value > (1 << (bits - 1)) - u128::from(!neg) {
            return invalid;
        }
        let value = value as i64;
        (if neg { value.wrapping_neg() } else { value }, flags)
    }

    fn to_ieee(self, exp_bits: u32, frac_bits: u32, control: u16) -> (u64, u16) {
        let max = (1u64 << exp_bits) - 1;
        let sign_bit = 1 << (exp_bits + frac_bits);
        let sign = u64::from(self.sign()) * sign_bit;
        let nan = (max << frac_bits) | (1 << (frac_bits - 1));
        if self.is_unsupported() {
            return (sign_bit | nan, EXC_INVALID);
        }
        if self.is_nan() {
            let payload = (self.significand << 1) >> (64 - frac_bits);
            return (
                sign | nan | payload,
                u16::from(self.is_snan()) * EXC_INVALID,
            );
        }
        if self.is_inf() {
            return (sign | (max << frac_bits), 0);
        }
        let (neg, exp, sig) = self.unpack();
        let bias = (max >> 1) as i32;
        let (exp, sig, flags) = round_float(
            neg,
            exp - BIAS + bias,
            u128::from(sig) << 64,
            frac_bits + 1,
            max as i32 - 1,
            control,
        );
        let fault = flags & (EXC_OVERFLOW | EXC_UNDERFLOW) & !control;
        if fault != 0 {
            return (0, fault);
        }
        let frac = sig & ((1 << frac_bits) - 1);
        (sign | ((exp as u64) << frac_bits) | frac, flags)
    }

    fn is_tiny(self) -> bool {
        self.exponent() < 0x3FD7
    }

    fn trig(self) -> Result<(Wide, Wide, u16), (F80, u16, u16)> {
        if let Some((nan, flags)) = nan_result(self, self) {
            return Err((nan, 0, flags));
        }
        if self.is_inf() {
            return Err((F80::IND, 0, EXC_INVALID));
        }
        if i32::from(self.exponent()) >= BIAS + 63 {
            return Err((self, CC_C2, 0));
        }
        if self.is_tiny() {
            let x = Wide::from_f80(self);
            return Ok((x.below(), Wide::ONE.below(), denormal(self, self)));
        }
        let (r, quadrant) = reduce(self.abs());
        let r2 = r.mul(r).neg();
        let mut term = r;
        let sin = series(r, |k| {
            term = term.mul(r2).div_int(2 * k * (2 * k + 1));
            term
        });
        let mut term = Wide::ONE;
        let cos = series(Wide::ONE, |k| {
            term = term.mul(r2).div_int((2 * k - 1) * 2 * k);
            term
        });
        let (sin, cos) = match quadrant & 3 {
            0 => (sin, cos),
            1 => (cos, sin.neg()),
            2 => (sin.neg(), cos.neg()),
            _ => (cos.neg(), sin),
        };
        let sin = if self.sign() { sin.neg() } else { sin };
        Ok((sin, cos, denormal(self, self)))
    }
}

fn from_ieee(bits: u64, exp_bits: u32, frac_bits: u32) -> (F80, u16) {
    let max = (1 << exp_bits) - 1;
    let neg = (bits >> (exp_bits + frac_bits)) & 1 != 0;
    let exp = ((bits >> frac_bits) & max) as i32;
    let frac = bits & ((1 << frac_bits) - 1);
    let sign = u16::from(neg) << 15;
    if exp == max as i32 {
        let value = F80 {
            significand: INTEGER | (frac << (63 - frac_bits)),
            sign_exp: sign | 0x7FFF,
        };
        return (value, u16::from(value.is_snan()) * EXC_INVALID);
    }
    if exp == 0 && frac == 0 {
        return (F80::ZERO.with_sign(neg), 0);
    }
    let bias = (max >> 1) as i32;
    if exp == 0 {
        let zeros = frac.leading_zeros();
        let exp = BIAS - bias + 64 - (frac_bits + zeros) as i32;
        let value = F80 {
            significand: frac << zeros,
            sign_exp: sign | exp as u16,
        };
        return (value, EXC_DENORMAL);
    }
    let value = F80 {
        significand: INTEGER | (frac << (63 - frac_bits)),
        sign_exp: sign | (exp - bias + BIAS) as u16,
    };
    (value, 0)
}

fn nan_result(a: F80, b: F80) -> Option<(F80, u16)> {
    if a.is_unsupported() || b.is_unsupported() {
        return Some((F80::IND, EXC_INVALID));
    }
    if !a.is_nan() && !b.is_nan() {
        return None;
    }
    let nan = if !b.is_nan() {
        a
    } else if !a.is_nan() {
        b
    } else if a.is_snan() != b.is_snan() {
        if a.is_qnan() {
            a
        } else {
            b
        }
    } else if (a.significand, b.sign_exp) >= (b.significand, a.sign_exp) {
        a
    } else {
        b
    };
    let flags = u16::from(a.is_snan() || b.is_snan()) * EXC_INVALID;
    Some((nan.quiet(), flags))
}

fn denormal(a: F80, b: F80) -> u16 {
    u16::from(a.is_denormal() || b.is_denormal()) * EXC_DENORMAL
}

fn shr_sticky(value: u128, count: u32) -> u128 {
    match count {
        0 => value,
        1..=127 => (value >> count) | u128::from(value << (128 - count) != 0),
        _ => u128::from(value != 0),
    }
}

fn round(neg: bool, value: u128, drop: u32, rc: Rounding) -> (u128, u16) {
    let kept = value >> drop;
    let rest = value & ((1 << drop) - 1);
    let half = 1 << (drop - 1);
    let up = match rc {
        Rounding::Nearest => rest > half || (rest == half && kept & 1 != 0),
        Rounding::Down => neg && rest != 0,
        Rounding::Up => !neg && rest != 0,
        Rounding::Zero => false,
    };
    let flags = (u16::from(rest != 0) * EXC_PRECISION) | (u16::from(up) * CC_C1);
    (kept + u128::from(up), flags)
}

fn integer(neg: bool, exp: i32, sig: u64, rc: Rounding) -> (u128, u16) {
    let fixed = shr_sticky(u128::from(sig) << 64, (BIAS + 63 - exp) as u32);
    round(neg, fixed, 64, rc)
}

fn round_float(
    neg: bool,
    exp: i32,
    value: u128,
    bits: u32,
    max: i32,
    control: u16,
) -> (i32, u64, u16) {
    if value == 0 {
        return (0, 0, 0);
    }
    let rc = Rounding::from_bits(control >> 10);
    let zeros = value.leading_zeros();
    let (value, exp) = (value << zeros, exp - zeros as i32);
    let (kept, flags) = round(neg, value, 128 - bits, rc);
    let (normal, kept) = if kept >> bits != 0 {
        (exp + 1, kept >> 1)
    } else {
        (exp, kept)
    };
    let wrap = (max + 2) / 4 * 3;
    if normal < 1 && control & EXC_UNDERFLOW == 0 {
        return (normal + wrap, kept as u64, flags | EXC_UNDERFLOW);
    }
    if normal > max && control & EXC_OVERFLOW == 0 {
        return (normal - wrap, kept as u64, flags | EXC_OVERFLOW);
    }
    if exp < 1 {
        let (kept, flags) = round(neg, shr_sticky(value, (1 - exp) as u32), 128 - bits, rc);
        let underflow = u16::from(normal < 1 && flags & EXC_PRECISION != 0) * EXC_UNDERFLOW;
        return ((kept >> (bits - 1)) as i32, kept as u64, flags | underflow);
    }
    if normal <= max {
        return (normal, kept as u64, flags);
    }
    let infinite = match rc {
        Rounding::Nearest => true,
        Rounding::Down => neg,
        Rounding::Up => !neg,
        Rounding::Zero => false,
    };
    if infinite {
        (
            max + 1,
            1 << (bits - 1),
            EXC_OVERFLOW | EXC_PRECISION | CC_C1,
        )
    } else {
        (max, u64::MAX >> (64 - bits), EXC_OVERFLOW | EXC_PRECISION)
    }
}

fn pack(neg: bool, exp: i32, value: u128, control: u16) -> (F80, u16) {
    let bits = Precision::from_bits(control >> 8).bits();
    let (exp, sig, flags) = round_float(neg, exp, value, bits, 0x7FFE, control);
    let value = F80 {
        significand: sig << (64 - bits),
        sign_exp: (u16::from(neg) << 15) | (exp as u16 & 0x7FFF),
    };
    (value, flags)
}

fn finish(value: Wide, flags: u16, control: u16) -> (F80, u16, u16) {
    let (result, rounding) = value.to_f80(control);
    (result, rounding & CC_C1, (rounding | flags) & !CC_C1)
}

fn reduce(x: F80) -> (Wide, i64) {
    let wide = Wide::from_f80(x);
    let quadrant = wide.mul(Wide::TWO_OVER_PI).round_int();
    if quadrant == 0 {
        return (wide, 0);
    }
    let (_, exp, sig) = x.unpack();
    let shift = (exp - BIAS + 192) as usize;
    let mut limbs = [0u64; 5];
    let value = u128::from(sig) << (shift % 64);
    limbs[shift / 64] = value as u64;
    limbs[shift / 64 + 1] = (value >> 64) as u64;
    let (mut carry, mut borrow) = (0, false);
    for (index, limb) in limbs.iter_mut().enumerate() {
        let product = PIO2
            .get(index)
            .map_or(0, |&pio2| u128::from(pio2) * quadrant as u128)
            + carry;
        carry = product >> 64;
        let (low, first) = limb.overflowing_sub(product as u64);
        let (low, second) = low.overflowing_sub(u64::from(borrow));
        *limb = low;
        borrow = first || second;
    }
    if borrow {
        let mut carry = true;
        for limb in &mut limbs {
            (*limb, carry) = (!*limb).overflowing_add(u64::from(carry));
        }
    }
    let high = (u128::from(limbs[3]) << 64) | u128::from(limbs[2]);
    let low = (u128::from(limbs[1]) << 64) | u128::from(limbs[0]);
    let r = if high == 0 {
        Wide::new(borrow, -128, low)
    } else {
        let zeros = high.leading_zeros();
        Wide {
            neg: borrow,
            exp: -(zeros as i32),
            sig: (high << zeros) | low.checked_shr(128 - zeros).unwrap_or(0),
        }
    };
    (r, quadrant)
}

fn series(first: Wide, mut next: impl FnMut(u64) -> Wide) -> Wide {
    let mut sum = first;
    for k in 1.. {
        let term = next(k);
        if term.sig == 0 {
            break;
        }
        sum = sum.add(term);
        if term.exp < sum.exp - 130 {
            break;
        }
    }
    sum
}

fn arc_series(z: Wide, hyperbolic: bool) -> Wide {
    let z2 = if hyperbolic { z.mul(z) } else { z.mul(z).neg() };
    let mut power = z;
    series(z, |k| {
        power = power.mul(z2);
        power.div_int(2 * k + 1)
    })
}

fn atan(t: Wide) -> Wide {
    if t.magnitude() > Wide::TAN_PI_8.magnitude() {
        let reduced = t.sub(Wide::ONE).div(t.add(Wide::ONE));
        Wide::PI.scale(-2).add(arc_series(reduced, false))
    } else {
        arc_series(t, false)
    }
}

fn log2(w: Wide, offset: Wide) -> Wide {
    let count = w.exp + i32::from(w.sig > SQRT2);
    let z = if count == 0 {
        offset.div(Wide::ONE.scale(1).add(offset))
    } else {
        let m = w.scale(-count);
        m.sub(Wide::ONE).div(m.add(Wide::ONE))
    };
    let fraction = arc_series(z, true).scale(1).div(Wide::LN2);
    Wide::int(i64::from(count)).add(fraction)
}

#[derive(Clone, Copy)]
struct Wide {
    neg: bool,
    exp: i32,
    sig: u128,
}

impl Wide {
    const ONE: Wide = Wide {
        neg: false,
        exp: 0,
        sig: 1 << 127,
    };
    const PI: Wide = Wide {
        neg: false,
        exp: 1,
        sig: 0xC90F_DAA2_2168_C234_C4C6_628B_80DC_1CD1,
    };
    const LN2: Wide = Wide {
        neg: false,
        exp: -1,
        sig: 0xB172_17F7_D1CF_79AB_C9E3_B398_03F2_F6AF,
    };
    const TWO_OVER_PI: Wide = Wide {
        neg: false,
        exp: -1,
        sig: 0xA2F9_836E_4E44_1529_FC27_57D1_F534_DDC0,
    };
    const TAN_PI_8: Wide = Wide {
        neg: false,
        exp: -2,
        sig: 0xD413_CCCF_E779_9211_65F6_26CD_D52A_FA7C,
    };

    fn new(neg: bool, exp: i32, sig: u128) -> Wide {
        let zeros = sig.leading_zeros() % 128;
        Wide {
            neg,
            exp: exp - zeros as i32,
            sig: sig << zeros,
        }
    }

    fn int(value: i64) -> Wide {
        Wide::new(value < 0, 127, u128::from(value.unsigned_abs()))
    }

    fn from_f80(value: F80) -> Wide {
        let (neg, exp, sig) = value.unpack();
        Wide::new(neg, exp - BIAS, u128::from(sig) << 64)
    }

    fn to_f80(self, control: u16) -> (F80, u16) {
        pack(
            self.neg,
            self.exp + BIAS,
            self.sig | u128::from(self.sig != 0),
            control | EXTENDED,
        )
    }

    fn below(self) -> Wide {
        Wide {
            sig: self.sig - 1,
            ..self
        }
    }

    fn magnitude(self) -> (bool, i32, u128) {
        (self.sig != 0, self.exp, self.sig)
    }

    fn neg(self) -> Wide {
        Wide {
            neg: !self.neg,
            ..self
        }
    }

    fn scale(self, count: i32) -> Wide {
        Wide {
            exp: self.exp + count,
            ..self
        }
    }

    fn round_int(self) -> i64 {
        let value = if self.exp < -1 {
            0
        } else {
            (((self.sig >> (126 - self.exp)) + 1) >> 1) as i64
        };
        if self.neg {
            -value
        } else {
            value
        }
    }

    fn add(self, rhs: Wide) -> Wide {
        let (big, small) = if self.magnitude() >= rhs.magnitude() {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let shift = (big.exp - small.exp) as u32;
        let shifted = small.sig.checked_shr(shift).unwrap_or(0);
        let lost = u128::from(shifted.checked_shl(shift).unwrap_or(0) != small.sig);
        if big.neg != small.neg {
            return Wide::new(big.neg, big.exp, big.sig - shifted - lost);
        }
        match big.sig.overflowing_add(shifted | lost) {
            (sig, false) => Wide { sig, ..big },
            (sig, true) => Wide {
                exp: big.exp + 1,
                sig: (sig >> 1) | (1 << 127),
                ..big
            },
        }
    }

    fn sub(self, rhs: Wide) -> Wide {
        self.add(rhs.neg())
    }

    fn mul(self, rhs: Wide) -> Wide {
        let low = u128::from(u64::MAX);
        let (a1, a0) = (self.sig >> 64, self.sig & low);
        let (b1, b0) = (rhs.sig >> 64, rhs.sig & low);
        let middle = ((a0 * b0) >> 64) + ((a1 * b0) & low) + ((a0 * b1) & low);
        let high = (a1 * b1) + ((a1 * b0) >> 64) + ((a0 * b1) >> 64) + (middle >> 64);
        Wide::new(self.neg != rhs.neg, self.exp + rhs.exp + 1, high)
    }

    fn div(self, rhs: Wide) -> Wide {
        let divisor = rhs.sig;
        let (mut rest, mut quotient, steps, exp) = if self.sig >= divisor {
            (self.sig - divisor, 1u128, 127, self.exp - rhs.exp)
        } else {
            (self.sig, 0, 128, self.exp - rhs.exp - 1)
        };
        for _ in 0..steps {
            let carry = rest >> 127 != 0;
            rest <<= 1;
            quotient <<= 1;
            if carry || rest >= divisor {
                rest = rest.wrapping_sub(divisor);
                quotient |= 1;
            }
        }
        Wide {
            neg: self.neg != rhs.neg,
            exp,
            sig: quotient,
        }
    }

    fn div_int(self, divisor: u64) -> Wide {
        let divisor = u128::from(divisor);
        let quotient = self.sig / divisor;
        let zeros = quotient.leading_zeros() % 128;
        let sig = (quotient << zeros) | (((self.sig % divisor) << zeros) / divisor);
        Wide {
            exp: self.exp - zeros as i32,
            sig,
            ..self
        }
    }
}
