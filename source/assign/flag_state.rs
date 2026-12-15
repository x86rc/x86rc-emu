use iced_x86::{Instruction, Mnemonic, OpKind};

use crate::assign::operand::{condition, kind, width, Kind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlagState {
    Unknown,
    Subtraction,
    Arithmetic,
}

fn shift_count(instruction: &Instruction) -> Option<u64> {
    let limit = if width(instruction, 0) == 64 { 63 } else { 31 };
    (kind(instruction, 1) == Kind::Immediate).then(|| instruction.immediate(1) & limit)
}

pub(super) fn next_flag_state(instruction: &Instruction, state: FlagState) -> FlagState {
    let same_register = instruction.op_count() == 2
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register() == instruction.op1_register();
    match instruction.mnemonic() {
        Mnemonic::Xor if same_register => FlagState::Unknown,
        Mnemonic::Sub
        | Mnemonic::Cmp
        | Mnemonic::Neg
        | Mnemonic::Cmpxchg
        | Mnemonic::Cmpsb
        | Mnemonic::Cmpsw
        | Mnemonic::Cmpsq
        | Mnemonic::Scasb
        | Mnemonic::Scasw
        | Mnemonic::Scasd
        | Mnemonic::Scasq => FlagState::Subtraction,
        Mnemonic::Cmpsd if instruction.op0_kind() != OpKind::Register => FlagState::Subtraction,
        Mnemonic::Add
        | Mnemonic::Adc
        | Mnemonic::Sbb
        | Mnemonic::And
        | Mnemonic::Or
        | Mnemonic::Xor
        | Mnemonic::Test
        | Mnemonic::Inc
        | Mnemonic::Dec
        | Mnemonic::Mul
        | Mnemonic::Imul
        | Mnemonic::Xadd
        | Mnemonic::Bsf
        | Mnemonic::Bsr => FlagState::Arithmetic,
        Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar => {
            match shift_count(instruction) {
                Some(0) => state,
                Some(_) => FlagState::Arithmetic,
                None => FlagState::Unknown,
            }
        }
        Mnemonic::Rol | Mnemonic::Ror if shift_count(instruction) == Some(0) => state,
        Mnemonic::Rol
        | Mnemonic::Ror
        | Mnemonic::Rcl
        | Mnemonic::Rcr
        | Mnemonic::Shld
        | Mnemonic::Shrd
        | Mnemonic::Clc
        | Mnemonic::Stc
        | Mnemonic::Cmc
        | Mnemonic::Lahf
        | Mnemonic::Sahf
        | Mnemonic::Fcomi
        | Mnemonic::Fcomip
        | Mnemonic::Fucomi
        | Mnemonic::Fucomip
        | Mnemonic::Comiss
        | Mnemonic::Comisd
        | Mnemonic::Ucomiss
        | Mnemonic::Ucomisd
        | Mnemonic::Vcomiss
        | Mnemonic::Vcomisd
        | Mnemonic::Vucomiss
        | Mnemonic::Vucomisd
        | Mnemonic::Ptest
        | Mnemonic::Vptest
        | Mnemonic::Vtestps
        | Mnemonic::Vtestpd
        | Mnemonic::Pcmpestri
        | Mnemonic::Pcmpestrm
        | Mnemonic::Pcmpistri
        | Mnemonic::Pcmpistrm
        | Mnemonic::Vpcmpestri
        | Mnemonic::Vpcmpestrm
        | Mnemonic::Vpcmpistri
        | Mnemonic::Vpcmpistrm
        | Mnemonic::Kortestb
        | Mnemonic::Kortestw
        | Mnemonic::Kortestd
        | Mnemonic::Kortestq
        | Mnemonic::Ktestb
        | Mnemonic::Ktestw
        | Mnemonic::Ktestd
        | Mnemonic::Ktestq
        | Mnemonic::Popcnt
        | Mnemonic::Tzcnt
        | Mnemonic::Lzcnt
        | Mnemonic::Andn
        | Mnemonic::Bextr
        | Mnemonic::Blsi
        | Mnemonic::Blsmsk
        | Mnemonic::Blsr
        | Mnemonic::Bzhi
        | Mnemonic::Adcx
        | Mnemonic::Adox
        | Mnemonic::Cmpxchg8b
        | Mnemonic::Cmpxchg16b
        | Mnemonic::Rdrand
        | Mnemonic::Rdseed => FlagState::Unknown,
        Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
            if state != FlagState::Unknown =>
        {
            FlagState::Arithmetic
        }
        _ if instruction.condition_code() != iced_x86::ConditionCode::None => {
            match (condition(instruction) >> 1, state) {
                (1 | 2 | 4, _) => state,
                (3 | 6 | 7, FlagState::Subtraction) => state,
                _ => FlagState::Unknown,
            }
        }
        _ => state,
    }
}
