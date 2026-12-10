use super::crypto::{carryless, decrypt, encrypt, inverse_mix, key_assist};
use super::{build, element, map, set_element, zip, Cross, Element, Lane};

macro_rules! lanes {
    ($($name:ident $(>> $high:literal)? = |$a:pat_param, $b:pat_param, $imm:pat_param| $body:expr;)*) => {$(
        pub(crate) struct $name;

        impl Lane for $name {
            $(const HIGH: u32 = $high;)?

            #[inline(always)]
            fn apply($a: u128, $b: u128, $imm: u8) -> u128 {
                $body
            }
        }
    )*};
}

pub(crate) struct Move;
pub(crate) struct MoveUnaligned;

impl Lane for Move {
    const ALIGNED: Option<bool> = Some(true);

    #[inline(always)]
    fn apply(_: u128, b: u128, _: u8) -> u128 {
        b
    }
}

impl Lane for MoveUnaligned {
    const ALIGNED: Option<bool> = Some(false);

    #[inline(always)]
    fn apply(_: u128, b: u128, _: u8) -> u128 {
        b
    }
}

fn horizontal<T: Element>(a: u128, b: u128, f: impl Fn(T, T) -> T) -> u128 {
    let half = 64 / T::BITS;
    build(|i| {
        let (value, k) = if i < half {
            (a, 2 * i)
        } else {
            (b, 2 * (i - half))
        };
        f(T::load(value, k), T::load(value, k + 1))
    })
}

fn pack<S: Element, T: Element>(a: u128, b: u128, f: impl Fn(S) -> T) -> u128 {
    let half = 128 / S::BITS;
    build(|i| {
        if i < half {
            f(S::load(a, i))
        } else {
            f(S::load(b, i - half))
        }
    })
}

fn unpack<T: Element>(a: u128, b: u128, high: bool) -> u128 {
    let base = if high { 64 / T::BITS } else { 0 };
    build(|i| T::load(if i % 2 == 0 { a } else { b }, base + i / 2))
}

fn shifted(count: u128, bits: u32) -> Option<u32> {
    let count = count as u64;
    (count < u64::from(bits)).then_some(count as u32)
}

fn selector(imm: u8, i: u32) -> u32 {
    u32::from(imm >> (2 * i)) & 3
}

fn chosen(imm: u8, i: u32, a: u128, b: u128) -> u128 {
    if (imm >> i) & 1 != 0 {
        b
    } else {
        a
    }
}

lanes! {
    Movq = |_, b, _| b & u128::from(u64::MAX);
    Paddb = |a, b, _| zip(a, b, u8::wrapping_add);
    Paddw = |a, b, _| zip(a, b, u16::wrapping_add);
    Paddd = |a, b, _| zip(a, b, u32::wrapping_add);
    Paddq = |a, b, _| zip(a, b, u64::wrapping_add);
    Paddsb = |a, b, _| zip(a, b, i8::saturating_add);
    Paddsw = |a, b, _| zip(a, b, i16::saturating_add);
    Paddusb = |a, b, _| zip(a, b, u8::saturating_add);
    Paddusw = |a, b, _| zip(a, b, u16::saturating_add);
    Psubb = |a, b, _| zip(a, b, u8::wrapping_sub);
    Psubw = |a, b, _| zip(a, b, u16::wrapping_sub);
    Psubd = |a, b, _| zip(a, b, u32::wrapping_sub);
    Psubq = |a, b, _| zip(a, b, u64::wrapping_sub);
    Psubsb = |a, b, _| zip(a, b, i8::saturating_sub);
    Psubsw = |a, b, _| zip(a, b, i16::saturating_sub);
    Psubusb = |a, b, _| zip(a, b, u8::saturating_sub);
    Psubusw = |a, b, _| zip(a, b, u16::saturating_sub);
    Pmullw = |a, b, _| zip(a, b, i16::wrapping_mul);
    Pmulld = |a, b, _| zip(a, b, i32::wrapping_mul);
    Pmulhw = |a, b, _| zip(a, b, |x: i16, y: i16| ((i32::from(x) * i32::from(y)) >> 16) as i16);
    Pmulhuw = |a, b, _| zip(a, b, |x: u16, y: u16| ((u32::from(x) * u32::from(y)) >> 16) as u16);
    Pmulhrsw = |a, b, _| zip(a, b, |x: i16, y: i16| {
        ((((i32::from(x) * i32::from(y)) >> 14) + 1) >> 1) as i16
    });
    Pmuludq = |a, b, _| zip(a, b, |x: u64, y: u64| (x & 0xFFFF_FFFF) * (y & 0xFFFF_FFFF));
    Pmuldq = |a, b, _| zip(a, b, |x: i64, y: i64| i64::from(x as i32) * i64::from(y as i32));
    Pmaddwd = |a, b, _| build(|i| {
        let product = |k| i32::from(i16::load(a, k)) * i32::from(i16::load(b, k));
        product(2 * i).wrapping_add(product(2 * i + 1))
    });
    Pmaddubsw = |a, b, _| build(|i| {
        let product = |k| i16::from(u8::load(a, k)) * i16::from(i8::load(b, k));
        product(2 * i).saturating_add(product(2 * i + 1))
    });
    Phaddw = |a, b, _| horizontal(a, b, i16::wrapping_add);
    Phaddd = |a, b, _| horizontal(a, b, i32::wrapping_add);
    Phaddsw = |a, b, _| horizontal(a, b, i16::saturating_add);
    Phsubw = |a, b, _| horizontal(a, b, i16::wrapping_sub);
    Phsubd = |a, b, _| horizontal(a, b, i32::wrapping_sub);
    Phsubsw = |a, b, _| horizontal(a, b, i16::saturating_sub);
    Pavgb = |a, b, _| zip(a, b, |x: u8, y: u8| ((u16::from(x) + u16::from(y) + 1) >> 1) as u8);
    Pavgw = |a, b, _| zip(a, b, |x: u16, y: u16| ((u32::from(x) + u32::from(y) + 1) >> 1) as u16);
    Psadbw = |a, b, _| build(|half: u32| {
        (8 * half..8 * half + 8)
            .map(|k| u64::from(u8::load(a, k).abs_diff(u8::load(b, k))))
            .sum::<u64>()
    });
    Mpsadbw >> 3 = |a, b, imm| {
        let (left, right) = (u32::from((imm >> 2) & 1) * 4, u32::from(imm & 3) * 4);
        build(|i| {
            (0..4)
                .map(|k| u16::from(u8::load(a, left + i + k).abs_diff(u8::load(b, right + k))))
                .sum::<u16>()
        })
    };
    Phminposuw = |_, b, _| {
        let index = (1..8).fold(0, |m, i| if u16::load(b, i) < u16::load(b, m) { i } else { m });
        u128::from(u16::load(b, index)) | u128::from(index) << 16
    };
    Pabsb = |_, b, _| map(b, i8::wrapping_abs);
    Pabsw = |_, b, _| map(b, i16::wrapping_abs);
    Pabsd = |_, b, _| map(b, i32::wrapping_abs);
    Psignb = |a, b, _| zip(a, b, |x: i8, y: i8| x.wrapping_mul(y.signum()));
    Psignw = |a, b, _| zip(a, b, |x: i16, y: i16| x.wrapping_mul(y.signum()));
    Psignd = |a, b, _| zip(a, b, |x: i32, y: i32| x.wrapping_mul(y.signum()));
    Pminsb = |a, b, _| zip(a, b, i8::min);
    Pminsw = |a, b, _| zip(a, b, i16::min);
    Pminsd = |a, b, _| zip(a, b, i32::min);
    Pminub = |a, b, _| zip(a, b, u8::min);
    Pminuw = |a, b, _| zip(a, b, u16::min);
    Pminud = |a, b, _| zip(a, b, u32::min);
    Pmaxsb = |a, b, _| zip(a, b, i8::max);
    Pmaxsw = |a, b, _| zip(a, b, i16::max);
    Pmaxsd = |a, b, _| zip(a, b, i32::max);
    Pmaxub = |a, b, _| zip(a, b, u8::max);
    Pmaxuw = |a, b, _| zip(a, b, u16::max);
    Pmaxud = |a, b, _| zip(a, b, u32::max);
    Pand = |a, b, _| a & b;
    Pandn = |a, b, _| !a & b;
    Por = |a, b, _| a | b;
    Pxor = |a, b, _| a ^ b;
    Pcmpeqb = |a, b, _| zip(a, b, |x: i8, y: i8| -i8::from(x == y));
    Pcmpeqw = |a, b, _| zip(a, b, |x: i16, y: i16| -i16::from(x == y));
    Pcmpeqd = |a, b, _| zip(a, b, |x: i32, y: i32| -i32::from(x == y));
    Pcmpeqq = |a, b, _| zip(a, b, |x: i64, y: i64| -i64::from(x == y));
    Pcmpgtb = |a, b, _| zip(a, b, |x: i8, y: i8| -i8::from(x > y));
    Pcmpgtw = |a, b, _| zip(a, b, |x: i16, y: i16| -i16::from(x > y));
    Pcmpgtd = |a, b, _| zip(a, b, |x: i32, y: i32| -i32::from(x > y));
    Pcmpgtq = |a, b, _| zip(a, b, |x: i64, y: i64| -i64::from(x > y));
    Psllw = |v, c, _| map(v, |x: u16| shifted(c, 16).map_or(0, |n| x << n));
    Pslld = |v, c, _| map(v, |x: u32| shifted(c, 32).map_or(0, |n| x << n));
    Psllq = |v, c, _| map(v, |x: u64| shifted(c, 64).map_or(0, |n| x << n));
    Psrlw = |v, c, _| map(v, |x: u16| shifted(c, 16).map_or(0, |n| x >> n));
    Psrld = |v, c, _| map(v, |x: u32| shifted(c, 32).map_or(0, |n| x >> n));
    Psrlq = |v, c, _| map(v, |x: u64| shifted(c, 64).map_or(0, |n| x >> n));
    Psraw = |v, c, _| map(v, |x: i16| x >> shifted(c, 16).unwrap_or(15));
    Psrad = |v, c, _| map(v, |x: i32| x >> shifted(c, 32).unwrap_or(31));
    Pslldq = |v, c, _| shifted(c, 16).map_or(0, |n| v << (8 * n));
    Psrldq = |v, c, _| shifted(c, 16).map_or(0, |n| v >> (8 * n));
    Vpsllvd = |a, b, _| zip(a, b, |x: u32, n: u32| x.checked_shl(n).unwrap_or(0));
    Vpsllvq = |a, b, _| zip(a, b, |x: u64, n: u64| if n < 64 { x << n } else { 0 });
    Vpsrlvd = |a, b, _| zip(a, b, |x: u32, n: u32| x.checked_shr(n).unwrap_or(0));
    Vpsrlvq = |a, b, _| zip(a, b, |x: u64, n: u64| if n < 64 { x >> n } else { 0 });
    Vpsravd = |a, b, _| zip(a, b, |x: i32, n: i32| x >> (n as u32).min(31));
    Packsswb = |a, b, _| pack(a, b, |x: i16| x.clamp(i8::MIN.into(), i8::MAX.into()) as i8);
    Packssdw = |a, b, _| pack(a, b, |x: i32| x.clamp(i16::MIN.into(), i16::MAX.into()) as i16);
    Packuswb = |a, b, _| pack(a, b, |x: i16| x.clamp(0, u8::MAX.into()) as u8);
    Packusdw = |a, b, _| pack(a, b, |x: i32| x.clamp(0, u16::MAX.into()) as u16);
    Punpcklbw = |a, b, _| unpack::<u8>(a, b, false);
    Punpcklwd = |a, b, _| unpack::<u16>(a, b, false);
    Punpckldq = |a, b, _| unpack::<u32>(a, b, false);
    Punpcklqdq = |a, b, _| unpack::<u64>(a, b, false);
    Punpckhbw = |a, b, _| unpack::<u8>(a, b, true);
    Punpckhwd = |a, b, _| unpack::<u16>(a, b, true);
    Punpckhdq = |a, b, _| unpack::<u32>(a, b, true);
    Punpckhqdq = |a, b, _| unpack::<u64>(a, b, true);
    Pshufd = |_, b, imm| build(|i| u32::load(b, selector(imm, i)));
    Pshuflw = |_, b, imm| build(|i| u16::load(b, if i < 4 { selector(imm, i) } else { i }));
    Pshufhw = |_, b, imm| build(|i| u16::load(b, if i < 4 { i } else { 4 + selector(imm, i - 4) }));
    Pshufb = |a, b, _| build(|i| {
        let control = u8::load(b, i);
        if control & 0x80 != 0 {
            0
        } else {
            u8::load(a, u32::from(control & 15))
        }
    });
    Pblendw = |a, b, imm| build(|i| u16::load(chosen(imm, i, a, b), i));
    Vpblendd >> 4 = |a, b, imm| build(|i| u32::load(chosen(imm, i, a, b), i));
    Palignr = |a, b, imm| match u32::from(imm) {
        0 => b,
        n @ 1..=15 => b >> (8 * n) | a << (128 - 8 * n),
        n @ 16..=31 => a >> (8 * (n - 16)),
        _ => 0,
    };
    Aesenc = |a, b, _| encrypt(a, false) ^ b;
    Aesenclast = |a, b, _| encrypt(a, true) ^ b;
    Aesdec = |a, b, _| decrypt(a, false) ^ b;
    Aesdeclast = |a, b, _| decrypt(a, true) ^ b;
    Aesimc = |_, b, _| inverse_mix(b);
    Aeskeygenassist = |_, b, imm| key_assist(b, imm);
    Pclmulqdq = |a, b, imm| carryless(
        (a >> (64 * (imm & 1))) as u64,
        (b >> (64 * ((imm >> 4) & 1))) as u64,
    );
}

pub(crate) struct Vperm2i128;
pub(crate) struct Vpermd;
pub(crate) struct Vpermq;

impl Cross for Vperm2i128 {
    fn apply(a: [u128; 2], b: [u128; 2], imm: u8) -> [u128; 2] {
        let pick = |control: u8| {
            if control & 8 != 0 {
                0
            } else {
                [a[0], a[1], b[0], b[1]][usize::from(control & 3)]
            }
        };
        [pick(imm), pick(imm >> 4)]
    }
}

impl Cross for Vpermd {
    fn apply(a: [u128; 2], b: [u128; 2], _: u8) -> [u128; 2] {
        let mut value = [0; 2];
        for i in 0..8 {
            set_element(
                &mut value,
                32,
                i,
                element(b, 32, element(a, 32, i) as u32 & 7),
            );
        }
        value
    }
}

impl Cross for Vpermq {
    fn apply(_: [u128; 2], b: [u128; 2], imm: u8) -> [u128; 2] {
        let mut value = [0; 2];
        for i in 0..4 {
            set_element(&mut value, 64, i, element(b, 64, selector(imm, i)));
        }
        value
    }
}
