pub(crate) mod arith;
pub(crate) mod convert;
pub(crate) mod transfer;

use crate::arch::float::{
    add_f32, add_f64, cmp_f32, cmp_f64, comi_f32, comi_f64, div_f32, div_f64, f32_to_i32,
    f32_to_i64, f64_to_i32, f64_to_i64, fma_f32, fma_f64, i64_to_f32, i64_to_f64, max_f32, max_f64,
    min_f32, min_f64, mul_f32, mul_f64, round_f32, round_f64, sqrt_f32, sqrt_f64, sub_f32, sub_f64,
};
use crate::engine::block::{Op, Trap};
use crate::engine::Engine;
use crate::interpret::operand::Outcome;
use crate::interpret::simd::{src128, src256, xmm};

pub(crate) trait Real: Copy {
    const BITS: u32;

    fn cast(raw: u128) -> Self;
    fn raw(self) -> u128;
    fn load<D>(engine: &mut Engine<D>, address: u64) -> Result<Self, Trap>;
    fn store<D>(self, engine: &mut Engine<D>, address: u64) -> Outcome;
    fn add(self, other: Self, mxcsr: &mut u32) -> Self;
    fn sub(self, other: Self, mxcsr: &mut u32) -> Self;
    fn mul(self, other: Self, mxcsr: &mut u32) -> Self;
    fn div(self, other: Self, mxcsr: &mut u32) -> Self;
    fn minimum(self, other: Self, mxcsr: &mut u32) -> Self;
    fn maximum(self, other: Self, mxcsr: &mut u32) -> Self;
    fn sqrt(self, mxcsr: &mut u32) -> Self;
    fn round(self, imm8: u8, mxcsr: &mut u32) -> Self;
    fn compare(self, other: Self, pred: u8, mxcsr: &mut u32) -> Self;
    fn comi(self, other: Self, ordered: bool, mxcsr: &mut u32) -> u64;
    fn fma(self, b: Self, c: Self, neg_prod: bool, neg_c: bool, mxcsr: &mut u32) -> Self;
    fn to_int(self, quad: bool, truncate: bool, mxcsr: &mut u32) -> u64;
    fn from_int(value: i64, mxcsr: &mut u32) -> Self;

    fn lane(value: u128, index: u32) -> Self {
        Self::cast(value >> (index * Self::BITS % 128))
    }

    fn sign(self) -> bool {
        self.raw() >> (Self::BITS - 1) != 0
    }
}

macro_rules! real {
    ($t:ty, $add:ident, $sub:ident, $mul:ident, $div:ident, $min:ident, $max:ident,
     $sqrt:ident, $round:ident, $cmp:ident, $comi:ident, $fma:ident,
     $to32:ident, $to64:ident, $from:ident) => {
        impl Real for $t {
            const BITS: u32 = <$t>::BITS;

            fn cast(raw: u128) -> Self {
                raw as $t
            }

            fn raw(self) -> u128 {
                self.into()
            }

            fn load<D>(engine: &mut Engine<D>, address: u64) -> Result<Self, Trap> {
                Ok(<$t>::from_le_bytes(engine.read(address)?))
            }

            fn store<D>(self, engine: &mut Engine<D>, address: u64) -> Outcome {
                engine.write(address, self.to_le_bytes(), self.into())
            }

            fn add(self, other: Self, mxcsr: &mut u32) -> Self {
                $add(self, other, mxcsr)
            }

            fn sub(self, other: Self, mxcsr: &mut u32) -> Self {
                $sub(self, other, mxcsr)
            }

            fn mul(self, other: Self, mxcsr: &mut u32) -> Self {
                $mul(self, other, mxcsr)
            }

            fn div(self, other: Self, mxcsr: &mut u32) -> Self {
                $div(self, other, mxcsr)
            }

            fn minimum(self, other: Self, mxcsr: &mut u32) -> Self {
                $min(self, other, mxcsr)
            }

            fn maximum(self, other: Self, mxcsr: &mut u32) -> Self {
                $max(self, other, mxcsr)
            }

            fn sqrt(self, mxcsr: &mut u32) -> Self {
                $sqrt(self, mxcsr)
            }

            fn round(self, imm8: u8, mxcsr: &mut u32) -> Self {
                $round(self, imm8, mxcsr)
            }

            fn compare(self, other: Self, pred: u8, mxcsr: &mut u32) -> Self {
                $cmp(self, other, pred, mxcsr)
            }

            fn comi(self, other: Self, ordered: bool, mxcsr: &mut u32) -> u64 {
                $comi(self, other, ordered, mxcsr)
            }

            fn fma(self, b: Self, c: Self, neg_prod: bool, neg_c: bool, mxcsr: &mut u32) -> Self {
                $fma(self, b, c, neg_prod, neg_c, mxcsr)
            }

            fn to_int(self, quad: bool, truncate: bool, mxcsr: &mut u32) -> u64 {
                if quad {
                    $to64(self, truncate, mxcsr) as u64
                } else {
                    u64::from($to32(self, truncate, mxcsr) as u32)
                }
            }

            fn from_int(value: i64, mxcsr: &mut u32) -> Self {
                $from(value, mxcsr)
            }
        }
    };
}

real!(
    u32, add_f32, sub_f32, mul_f32, div_f32, min_f32, max_f32, sqrt_f32, round_f32, cmp_f32,
    comi_f32, fma_f32, f32_to_i32, f32_to_i64, i64_to_f32
);
real!(
    u64, add_f64, sub_f64, mul_f64, div_f64, min_f64, max_f64, sqrt_f64, round_f64, cmp_f64,
    comi_f64, fma_f64, f64_to_i32, f64_to_i64, i64_to_f64
);

fn get<T: Real>(value: [u128; 2], index: u32) -> T {
    T::lane(value[(index * T::BITS / 128) as usize], index)
}

fn put<T: Real>(value: &mut [u128; 2], index: u32, lane: T) {
    let bit = index * T::BITS;
    let ones = u128::MAX >> (128 - T::BITS);
    let target = &mut value[(bit / 128) as usize];
    *target = *target & !(ones << (bit % 128)) | lane.raw() << (bit % 128);
}

fn assemble<T: Real>(count: u32, mut lane: impl FnMut(u32) -> T) -> [u128; 2] {
    let mut value = [0; 2];
    for index in 0..count {
        put(&mut value, index, lane(index));
    }
    value
}

fn map<T: Real>(lane: impl FnMut(u32) -> T) -> u128 {
    assemble(128 / T::BITS, lane)[0]
}

fn merge<T: Real>(upper: u128, low: T) -> u128 {
    upper >> T::BITS << T::BITS | low.raw()
}

fn source<D, T: Real, const MEM: bool>(engine: &mut Engine<D>, op: &Op<D>) -> Result<T, Trap> {
    if MEM {
        let address = engine.linear(op);
        T::load(engine, address)
    } else {
        Ok(T::lane(xmm(&engine.cpu, op.third), 0))
    }
}

fn vector<D, const WIDE: bool, const MEM: bool, const ALIGNED: bool>(
    engine: &mut Engine<D>,
    op: &Op<D>,
) -> Result<[u128; 2], Trap> {
    if WIDE {
        src256::<D, MEM, ALIGNED>(engine, op)
    } else {
        Ok([src128::<D, MEM, ALIGNED>(engine, op)?, 0])
    }
}
