use std::cmp::Ordering;
use std::marker::PhantomData;

use super::{generate, get, sx, Args, Test, Vector};
use crate::arch::flags::mask;
use crate::interpret::simd::int::{build, map, Element, Lane};

const LOW52: u64 = (1 << 52) - 1;

pub(crate) struct Lanes<L, const B: u32, const S: bool>(PhantomData<L>);

impl<L: Lane, const B: u32, const S: bool> Vector for Lanes<L, B, S> {
    const BITS: u32 = B;
    const SUPPRESS: bool = S;

    #[inline(always)]
    fn apply(s: Args) -> [u128; 4] {
        std::array::from_fn(|i| L::apply(s.a[i], s.b[i], s.imm))
    }
}

pub(crate) struct Move<const B: u32, const A: bool>;

impl<const B: u32, const A: bool> Vector for Move<B, A> {
    const BITS: u32 = B;
    const ALIGNED: bool = A;

    #[inline(always)]
    fn apply(s: Args) -> [u128; 4] {
        s.b
    }
}

pub(crate) struct Psraq;

impl Lane for Psraq {
    #[inline(always)]
    fn apply(value: u128, count: u128, _: u8) -> u128 {
        map(value, |x: i64| x >> (count as u64).min(63))
    }
}

fn elementwise(s: &Args, bits: u32, f: impl Fn(u64, u64, u64) -> u64) -> [u128; 4] {
    generate(bits, s.count(bits), |i| {
        f(get(&s.d, bits, i), get(&s.a, bits, i), get(&s.b, bits, i))
    })
}

fn rol(value: u64, count: u64, bits: u32) -> u64 {
    let count = (count % u64::from(bits)) as u32;
    if count == 0 {
        value
    } else {
        (value << count | value >> (bits - count)) & mask(bits)
    }
}

fn ror(value: u64, count: u64, bits: u32) -> u64 {
    rol(value, u64::from(bits) - count % u64::from(bits), bits)
}

fn shld(high: u64, low: u64, count: u64, bits: u32) -> u64 {
    let joined = u128::from(high) << bits | u128::from(low);
    ((joined << (count % u64::from(bits))) >> bits) as u64
}

fn shrd(high: u64, low: u64, count: u64, bits: u32) -> u64 {
    let joined = u128::from(high) << bits | u128::from(low);
    (joined >> (count % u64::from(bits))) as u64
}

fn ternary(d: u128, a: u128, b: u128, imm: u8) -> u128 {
    (0..8).filter(|k| imm >> k & 1 != 0).fold(0, |value, k| {
        let pick = |v: u128, bit: u32| if k >> bit & 1 != 0 { v } else { !v };
        value | (pick(d, 2) & pick(a, 1) & pick(b, 0))
    })
}

fn pair(low: &[u128; 4], high: &[u128; 4], bits: u32, count: u32, index: u64) -> u64 {
    let index = index as u32 & (2 * count - 1);
    if index < count {
        get(low, bits, index)
    } else {
        get(high, bits, index - count)
    }
}

fn product52(x: u64, y: u64) -> u128 {
    u128::from(x & LOW52) * u128::from(y & LOW52)
}

fn dot(s: &Args, words: bool, saturate: bool) -> [u128; 4] {
    elementwise(s, 32, |d, x, y| {
        let sum: i64 = if words {
            (0..2)
                .map(|k| i64::from((x >> (16 * k)) as i16) * i64::from((y >> (16 * k)) as i16))
                .sum()
        } else {
            (0..4)
                .map(|k| i64::from((x >> (8 * k)) as u8) * i64::from((y >> (8 * k)) as i8))
                .sum()
        };
        let total = i64::from(d as i32) + sum;
        if saturate {
            total.clamp(i32::MIN.into(), i32::MAX.into()) as u64
        } else {
            total as u64
        }
    })
}

macro_rules! generic {
    ($suppress:literal: $($name:ident = |$s:ident, $bits:ident| $body:expr;)*) => {$(
        pub(crate) struct $name<const B: u32>;

        impl<const B: u32> Vector for $name<B> {
            const BITS: u32 = B;
            const SUPPRESS: bool = $suppress;

            #[inline(always)]
            fn apply($s: Args) -> [u128; 4] {
                let $bits = B;
                $body
            }
        }
    )*};
}

macro_rules! fixed {
    ($suppress:literal: $($name:ident($bits:literal) = |$s:ident| $body:expr;)*) => {$(
        pub(crate) struct $name;

        impl Vector for $name {
            const BITS: u32 = $bits;
            const SUPPRESS: bool = $suppress;

            #[inline(always)]
            fn apply($s: Args) -> [u128; 4] {
                $body
            }
        }
    )*};
}

generic! { true:
    Abs = |s, b| elementwise(&s, b, |_, _, x| sx(x, b).unsigned_abs());
    MinS = |s, b| elementwise(&s, b, |_, x, y| if sx(x, b) < sx(y, b) { x } else { y });
    MaxS = |s, b| elementwise(&s, b, |_, x, y| if sx(x, b) > sx(y, b) { x } else { y });
    MinU = |s, b| elementwise(&s, b, |_, x, y| x.min(y));
    MaxU = |s, b| elementwise(&s, b, |_, x, y| x.max(y));
    Mull = |s, b| elementwise(&s, b, |_, x, y| x.wrapping_mul(y));
    Sllv = |s, b| elementwise(&s, b, |_, x, n| if n < b.into() { x << n } else { 0 });
    Srlv = |s, b| elementwise(&s, b, |_, x, n| if n < b.into() { x >> n } else { 0 });
    Srav = |s, b| elementwise(&s, b, |_, x, n| (sx(x, b) >> n.min(u64::from(b) - 1)) as u64);
    Rol = |s, b| elementwise(&s, b, |_, _, x| rol(x, s.imm.into(), b));
    Ror = |s, b| elementwise(&s, b, |_, _, x| ror(x, s.imm.into(), b));
    Rolv = |s, b| elementwise(&s, b, |_, x, n| rol(x, n, b));
    Rorv = |s, b| elementwise(&s, b, |_, x, n| ror(x, n, b));
    Shld = |s, b| elementwise(&s, b, |_, x, y| shld(x, y, s.imm.into(), b));
    Shrd = |s, b| elementwise(&s, b, |_, x, y| shrd(y, x, s.imm.into(), b));
    Shldv = |s, b| elementwise(&s, b, |d, x, n| shld(d, x, n, b));
    Shrdv = |s, b| elementwise(&s, b, |d, x, n| shrd(x, d, n, b));
    Popcnt = |s, b| elementwise(&s, b, |_, _, x| x.count_ones().into());
    Lzcnt = |s, b| elementwise(&s, b, |_, _, x| (x.leading_zeros() - (64 - b)).into());
    Ternlog = |s, _b| std::array::from_fn(|i| ternary(s.d[i], s.a[i], s.b[i], s.imm));
}

generic! { false:
    Conflict = |s, b| generate(b, s.count(b), |i| {
        let value = get(&s.b, b, i);
        (0..i).filter(|&j| get(&s.b, b, j) == value).fold(0, |bits, j| bits | 1 << j)
    });
    Perm = |s, b| {
        let count = s.count(b);
        generate(b, count, |i| get(&s.b, b, get(&s.a, b, i) as u32 & (count - 1)))
    };
    Permi2 = |s, b| {
        let count = s.count(b);
        generate(b, count, |i| pair(&s.a, &s.b, b, count, get(&s.d, b, i)))
    };
    Permt2 = |s, b| {
        let count = s.count(b);
        generate(b, count, |i| pair(&s.d, &s.b, b, count, get(&s.a, b, i)))
    };
    Align = |s, b| {
        let count = s.count(b);
        let shift = u32::from(s.imm) & (count - 1);
        generate(b, count, |i| pair(&s.b, &s.a, b, count, (i + shift).into()))
    };
    Shuf = |s, _b| {
        let imm = usize::from(s.imm);
        if s.width == 1 {
            [s.a[imm & 1], s.b[imm >> 1 & 1], 0, 0]
        } else {
            [s.a[imm & 3], s.a[imm >> 2 & 3], s.b[imm >> 4 & 3], s.b[imm >> 6 & 3]]
        }
    };
}

fixed! { true:
    Madd52Low(64) = |s| elementwise(&s, 64, |d, x, y| d.wrapping_add(product52(x, y) as u64 & LOW52));
    Madd52High(64) = |s| elementwise(&s, 64, |d, x, y| d.wrapping_add((product52(x, y) >> 52) as u64));
    Dpbusd(32) = |s| dot(&s, false, false);
    Dpbusds(32) = |s| dot(&s, false, true);
    Dpwssd(32) = |s| dot(&s, true, false);
    Dpwssds(32) = |s| dot(&s, true, true);
}

fixed! { false:
    PermImm(64) = |s| generate(64, s.count(64), |i| {
        get(&s.b, 64, (i & !3) + (u32::from(s.imm) >> (2 * (i & 3)) & 3))
    });
    Multishift(8) = |s| generate(8, s.count(8), |j| {
        get(&s.b, 64, j / 8).rotate_right((get(&s.a, 8, j) & 63) as u32)
    });
    Dbpsadbw(16) = |s| std::array::from_fn(|lane| {
        let (a, b) = (s.a[lane], s.b[lane]);
        let quads = build(|d| u32::load(b, u32::from(s.imm >> (2 * d)) & 3));
        build(|j| {
            let (base, w) = (j / 4 * 8, j % 4);
            (0..4)
                .map(|k| u16::from(u8::load(a, base + w / 2 * 4 + k).abs_diff(u8::load(quads, base + w + k))))
                .sum::<u16>()
        })
    });
}

fn predicate(imm: u8, order: Ordering) -> bool {
    match imm & 7 {
        0 => order.is_eq(),
        1 => order.is_lt(),
        2 => order.is_le(),
        3 => false,
        4 => order.is_ne(),
        5 => order.is_ge(),
        6 => order.is_gt(),
        _ => true,
    }
}

fn select(count: u32, f: impl Fn(u32) -> bool) -> u64 {
    (0..count)
        .filter(|&i| f(i))
        .fold(0, |bits, i| bits | 1 << i)
}

pub(crate) struct Cmp<const B: u32, const SIGNED: bool>;

impl<const B: u32, const SIGNED: bool> Test for Cmp<B, SIGNED> {
    const BITS: u32 = B;

    fn test(a: [u128; 4], b: [u128; 4], imm: u8, count: u32) -> u64 {
        let key = |value: u64| {
            if SIGNED {
                i128::from(sx(value, B))
            } else {
                i128::from(value)
            }
        };
        select(count, |i| {
            predicate(imm, key(get(&a, B, i)).cmp(&key(get(&b, B, i))))
        })
    }
}

pub(crate) struct Ptest<const B: u32>;

impl<const B: u32> Test for Ptest<B> {
    const BITS: u32 = B;

    fn test(a: [u128; 4], b: [u128; 4], imm: u8, count: u32) -> u64 {
        select(count, |i| {
            predicate(imm, (get(&a, B, i) & get(&b, B, i)).cmp(&0))
        })
    }
}

pub(crate) struct Shufbit;

impl Test for Shufbit {
    const BITS: u32 = 8;

    fn test(a: [u128; 4], b: [u128; 4], _: u8, count: u32) -> u64 {
        select(count, |i| {
            get(&a, 64, i / 8) >> (get(&b, 8, i) & 63) & 1 != 0
        })
    }
}
