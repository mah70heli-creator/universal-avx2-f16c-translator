//! Instruction emitters for lowering AVX2 and F16C to AVX1/SSE/GPR code.
//!
//! The lowering sequences are adapted from AURA's pre-Haswell rewriter
//! (`ivy_bridge_rewriter.rs`, GPL-3.0-or-later), trimmed to AVX2 and F16C and
//! extended with full 256-bit integer/permute coverage.

use anyhow::{anyhow, bail, Context, Result};
use iced_x86::{
    Code, CpuidFeature, Decoder, DecoderOptions, Encoder, Instruction, MemoryOperand, Mnemonic,
    OpKind, Register,
};

macro_rules! emit {
    ($buf:expr, $rip:expr, $code:expr) => {
        encode_into($buf, $rip, &Instruction::with($code))?
    };
    ($buf:expr, $rip:expr, $code:expr, $a:expr) => {{
        let ins = Instruction::with1($code, $a).map_err(|e| anyhow!("with1 {:?}: {e:?}", $code))?;
        encode_into($buf, $rip, &ins)?
    }};
    ($buf:expr, $rip:expr, $code:expr, $a:expr, $b:expr) => {{
        let ins =
            Instruction::with2($code, $a, $b).map_err(|e| anyhow!("with2 {:?}: {e:?}", $code))?;
        encode_into($buf, $rip, &ins)?
    }};
    ($buf:expr, $rip:expr, $code:expr, $a:expr, $b:expr, $c:expr) => {{
        let ins = Instruction::with3($code, $a, $b, $c)
            .map_err(|e| anyhow!("with3 {:?}: {e:?}", $code))?;
        encode_into($buf, $rip, &ins)?
    }};
    ($buf:expr, $rip:expr, $code:expr, $a:expr, $b:expr, $c:expr, $d:expr) => {{
        let ins = Instruction::with4($code, $a, $b, $c, $d)
            .map_err(|e| anyhow!("with4 {:?}: {e:?}", $code))?;
        encode_into($buf, $rip, &ins)?
    }};
}

pub(crate) fn try_in_place_avx1(ins: &Instruction) -> Option<Instruction> {
    let m = ins.mnemonic();

    // Kapemero's Sandy Bridge patch identifies two 128-bit broadcasts that
    // have exact AVX1 equivalents. Lower them before the general trampoline
    // planner so these hot instructions need neither a code cave nor a VEH
    // round-trip. The 32-bit broadcast is a zero-control VPSHUFD; the 64-bit
    // broadcast is VMOVDDUP. Both preserve the complete XMM result.
    if matches!(m, Mnemonic::Vbroadcastss | Mnemonic::Vpbroadcastd)
        && ins.op0_register().is_xmm()
        && ins.op1_kind() == OpKind::Register
    {
        return Instruction::with3(
            Code::VEX_Vpshufd_xmm_xmmm128_imm8,
            ins.op0_register(),
            ins.op1_register(),
            0u32,
        )
        .ok();
    }

    let code = match m {
        Mnemonic::Vpbroadcastq
            if ins.op0_register().is_xmm() && ins.op1_kind() == OpKind::Register =>
        {
            Code::VEX_Vmovddup_xmm_xmmm64
        }
        Mnemonic::Vextracti128 => Code::VEX_Vextractf128_xmmm128_ymm_imm8,
        Mnemonic::Vinserti128 => Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
        Mnemonic::Vperm2i128 => Code::VEX_Vperm2f128_ymm_ymm_ymmm256_imm8,
        Mnemonic::Vbroadcasti128 => Code::VEX_Vbroadcastf128_ymm_m128,
        Mnemonic::Vpmaskmovd => match (ins.op0_kind(), ins.op0_register().is_ymm()) {
            (OpKind::Memory, _) => {
                if ins.op2_register().is_ymm() {
                    Code::VEX_Vmaskmovps_m256_ymm_ymm
                } else {
                    Code::VEX_Vmaskmovps_m128_xmm_xmm
                }
            }
            (OpKind::Register, true) => Code::VEX_Vmaskmovps_ymm_ymm_m256,
            (OpKind::Register, false) => Code::VEX_Vmaskmovps_xmm_xmm_m128,
            _ => return None,
        },
        Mnemonic::Vpmaskmovq => match (ins.op0_kind(), ins.op0_register().is_ymm()) {
            (OpKind::Memory, _) => {
                if ins.op2_register().is_ymm() {
                    Code::VEX_Vmaskmovpd_m256_ymm_ymm
                } else {
                    Code::VEX_Vmaskmovpd_m128_xmm_xmm
                }
            }
            (OpKind::Register, true) => Code::VEX_Vmaskmovpd_ymm_ymm_m256,
            (OpKind::Register, false) => Code::VEX_Vmaskmovpd_xmm_xmm_m128,
            _ => return None,
        },
        Mnemonic::Vpblendd => {
            if ins.op0_register().is_ymm() {
                Code::VEX_Vblendps_ymm_ymm_ymmm256_imm8
            } else {
                Code::VEX_Vblendps_xmm_xmm_xmmm128_imm8
            }
        }
        Mnemonic::Vpxor if ins.op0_register().is_ymm() => Code::VEX_Vxorps_ymm_ymm_ymmm256,
        Mnemonic::Vpor if ins.op0_register().is_ymm() => Code::VEX_Vorps_ymm_ymm_ymmm256,
        Mnemonic::Vpand if ins.op0_register().is_ymm() => Code::VEX_Vandps_ymm_ymm_ymmm256,
        Mnemonic::Vpandn if ins.op0_register().is_ymm() => Code::VEX_Vandnps_ymm_ymm_ymmm256,
        _ => return None,
    };

    let mut out = *ins;
    out.set_code(code);
    Some(out)
}

/// F16C has no AVX1 opcode equivalent. Replace the conversions before the
/// title executes them, using ordinary integer instructions and AVX1 moves.

fn is_f16c(ins: &Instruction) -> bool {
    matches!(ins.mnemonic(), Mnemonic::Vcvtph2ps | Mnemonic::Vcvtps2ph)
}

const F16C_SAVED_GPRS: [Register; 7] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::R8,
    Register::R9,
    Register::R10,
    Register::R11,
];
const F16C_FRAME: i64 = 96;
const F16C_STACK_DISPLACEMENT: i64 = 160;
const F16C_SOURCE: i64 = 0;
const F16C_OUTPUT: i64 = 32;
const F16C_MXCSR: i64 = 64;
const F16C_ROUNDING: i64 = 68;

fn emit_f16c_prologue(buf: &mut Vec<u8>, cur_rip: &mut u64, ins: &Instruction) -> Result<()> {
    emit0(buf, cur_rip, Code::Pushfq)?;
    for reg in F16C_SAVED_GPRS {
        emit!(buf, cur_rip, Code::Push_r64, reg);
    }
    emit_lea_rsp(buf, cur_rip, -F16C_FRAME)?;

    let has_memory = (ins.mnemonic() == Mnemonic::Vcvtph2ps && ins.op1_kind() == OpKind::Memory)
        || (ins.mnemonic() == Mnemonic::Vcvtps2ph && ins.op0_kind() == OpKind::Memory);
    if has_memory {
        let address = mem_from_ins(ins, 0, F16C_STACK_DISPLACEMENT)?;
        emit!(buf, cur_rip, Code::Lea_r64_m, Register::R11, address);
    }
    Ok(())
}

fn emit_f16c_epilogue(buf: &mut Vec<u8>, cur_rip: &mut u64) -> Result<()> {
    emit_lea_rsp(buf, cur_rip, F16C_FRAME)?;
    for reg in F16C_SAVED_GPRS.iter().rev() {
        emit!(buf, cur_rip, Code::Pop_r64, *reg);
    }
    emit0(buf, cur_rip, Code::Popfq)?;
    Ok(())
}

fn emit_f16_to_f32_lane(
    buf: &mut Vec<u8>,
    cur_rip: &mut u64,
    source_offset: i64,
    output_offset: i64,
) -> Result<()> {
    let src = mem_base_disp(Register::RSP, source_offset);
    let out = mem_base_disp(Register::RSP, output_offset);
    emit!(buf, cur_rip, Code::Movzx_r32_rm16, Register::EAX, src);

    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EDX,
        Register::EAX
    );
    emit!(buf, cur_rip, Code::And_rm32_imm32, Register::EDX, 0x8000i32);
    emit!(buf, cur_rip, Code::Shl_rm32_imm8, Register::EDX, 16u32);

    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::ECX,
        Register::EAX
    );
    emit!(buf, cur_rip, Code::Shr_rm32_imm8, Register::ECX, 10u32);
    emit!(buf, cur_rip, Code::And_rm32_imm8, Register::ECX, 31u32);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::R8D,
        Register::EAX
    );
    emit!(buf, cur_rip, Code::And_rm32_imm32, Register::R8D, 0x3ffi32);

    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 31u32);
    let j_special = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::ECX,
        Register::ECX
    );
    let j_subnormal = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;

    emit!(buf, cur_rip, Code::Add_rm32_imm8, Register::ECX, 112i32);
    emit!(buf, cur_rip, Code::Shl_rm32_imm8, Register::ECX, 23u32);
    emit!(buf, cur_rip, Code::Shl_rm32_imm8, Register::R8D, 13u32);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::EDX
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::ECX
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::R8D
    );
    let j_normal_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_special)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::R8D,
        Register::R8D
    );
    let j_infinity = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Shl_rm32_imm8, Register::R8D, 13u32);
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_imm32,
        Register::R8D,
        0x7fc0_0000i32
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::R8D
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::EDX
    );
    let j_nan_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_infinity)?;
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_imm32,
        Register::EAX,
        0x7f80_0000u32
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::EDX
    );
    let j_infinity_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_subnormal)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::R8D,
        Register::R8D
    );
    let j_zero = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(
        buf,
        cur_rip,
        Code::Bsr_r32_rm32,
        Register::R9D,
        Register::R8D
    );
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::ECX, 23u32);
    emit!(
        buf,
        cur_rip,
        Code::Sub_rm32_r32,
        Register::ECX,
        Register::R9D
    );
    emit!(buf, cur_rip, Code::Shl_rm32_CL, Register::R8D, Register::CL);
    emit!(
        buf,
        cur_rip,
        Code::And_rm32_imm32,
        Register::R8D,
        0x007f_ffffi32
    );
    emit!(buf, cur_rip, Code::Add_rm32_imm8, Register::R9D, 103i32);
    emit!(buf, cur_rip, Code::Shl_rm32_imm8, Register::R9D, 23u32);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::EDX
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::R9D
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::R8D
    );
    let j_subnormal_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_zero)?;
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::EDX
    );
    let zero_store = *cur_rip;
    patch_rel32_here(buf, zero_store, j_normal_done)?;
    patch_rel32_here(buf, zero_store, j_nan_done)?;
    patch_rel32_here(buf, zero_store, j_infinity_done)?;
    patch_rel32_here(buf, zero_store, j_subnormal_done)?;
    emit!(buf, cur_rip, Code::Mov_rm32_r32, out, Register::EAX);
    Ok(())
}

fn emit_f16c_rounding_mode(buf: &mut Vec<u8>, cur_rip: &mut u64, imm8: u8) -> Result<()> {
    let mxcsr = mem_base_disp(Register::RSP, F16C_MXCSR);
    let mode = mem_base_disp(Register::RSP, F16C_ROUNDING);
    if imm8 & 4 != 0 {
        emit!(buf, cur_rip, Code::Stmxcsr_m32, mxcsr);
        emit!(buf, cur_rip, Code::Mov_r32_rm32, Register::R10D, mxcsr);
        emit!(buf, cur_rip, Code::Shr_rm32_imm8, Register::R10D, 13u32);
        emit!(buf, cur_rip, Code::And_rm32_imm8, Register::R10D, 3u32);
    } else {
        emit!(
            buf,
            cur_rip,
            Code::Mov_r32_imm32,
            Register::R10D,
            (imm8 & 3) as u32
        );
    }
    emit!(buf, cur_rip, Code::Mov_rm32_r32, mode, Register::R10D);
    Ok(())
}

fn emit_f32_to_f16_lane(
    buf: &mut Vec<u8>,
    cur_rip: &mut u64,
    source_offset: i64,
    output_offset: i64,
) -> Result<()> {
    let src = mem_base_disp(Register::RSP, source_offset);
    let out = mem_base_disp(Register::RSP, output_offset);
    let mode_mem = mem_base_disp(Register::RSP, F16C_ROUNDING);

    emit!(buf, cur_rip, Code::Mov_r32_rm32, Register::EAX, src);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EDX,
        Register::EAX
    );
    emit!(buf, cur_rip, Code::Shr_rm32_imm8, Register::EDX, 16u32);
    emit!(buf, cur_rip, Code::And_rm32_imm32, Register::EDX, 0x8000i32);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::ECX,
        Register::EAX
    );
    emit!(buf, cur_rip, Code::Shr_rm32_imm8, Register::ECX, 23u32);
    emit!(buf, cur_rip, Code::And_rm32_imm32, Register::ECX, 0xffi32);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::R8D,
        Register::EAX
    );
    emit!(
        buf,
        cur_rip,
        Code::And_rm32_imm32,
        Register::R8D,
        0x007f_ffffi32
    );

    emit!(buf, cur_rip, Code::Cmp_rm32_imm32, Register::ECX, 255i32);
    let j_special = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::ECX,
        Register::ECX
    );
    let j_exp_zero = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;

    emit!(buf, cur_rip, Code::Sub_rm32_imm8, Register::ECX, 112i32);
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 31i32);
    let j_overflow = emit_jcc_placeholder(buf, cur_rip, Code::Jge_rel32_64)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::ECX,
        Register::ECX
    );
    let j_subnormal = emit_jcc_placeholder(buf, cur_rip, Code::Jle_rel32_64)?;

    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::ECX
    );
    emit!(buf, cur_rip, Code::Shl_rm32_imm8, Register::EAX, 10u32);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::R9D,
        Register::R8D
    );
    emit!(buf, cur_rip, Code::Shr_rm32_imm8, Register::R9D, 13u32);
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::R9D
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::R9D,
        Register::R8D
    );
    emit!(buf, cur_rip, Code::And_rm32_imm32, Register::R9D, 0x1fffi32);
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::R9D,
        Register::R9D
    );
    let j_normal_finish = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Mov_r32_rm32, Register::R10D, mode_mem);
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::R10D, 0i32);
    let j_normal_nearest = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::R10D, 1i32);
    let j_normal_down = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::R10D, 2i32);
    let j_normal_up = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    let j_normal_finish_2 = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_normal_nearest)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm32, Register::R9D, 0x1000i32);
    let j_normal_bump_a = emit_jcc_placeholder(buf, cur_rip, Code::Ja_rel32_64)?;
    let j_normal_no_bump_a = emit_jcc_placeholder(buf, cur_rip, Code::Jb_rel32_64)?;
    emit!(buf, cur_rip, Code::Test_rm32_imm32, Register::EAX, 1i32);
    let j_normal_bump_b = emit_jcc_placeholder(buf, cur_rip, Code::Jne_rel32_64)?;
    let j_normal_no_bump_b = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_normal_down)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_normal_down_no = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    let j_normal_down_bump = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_normal_up)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_normal_up_no = emit_jcc_placeholder(buf, cur_rip, Code::Jne_rel32_64)?;
    let j_normal_up_bump = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    let normal_bump_target = *cur_rip;
    for patch in [
        j_normal_bump_a,
        j_normal_bump_b,
        j_normal_down_bump,
        j_normal_up_bump,
    ] {
        patch_rel32_here(buf, normal_bump_target, patch)?;
    }
    emit!(buf, cur_rip, Code::Inc_rm32, Register::EAX);
    let normal_finish_target = *cur_rip;
    for patch in [
        j_normal_finish,
        j_normal_finish_2,
        j_normal_no_bump_a,
        j_normal_no_bump_b,
        j_normal_down_no,
        j_normal_up_no,
    ] {
        patch_rel32_here(buf, normal_finish_target, patch)?;
    }
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::EDX
    );
    let j_normal_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_special)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::R8D,
        Register::R8D
    );
    let j_special_inf = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Shr_rm32_imm8, Register::R8D, 13u32);
    emit!(buf, cur_rip, Code::Or_rm32_imm32, Register::R8D, 0x7e00i32);
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::R8D
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::EDX
    );
    let j_nan_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;
    patch_rel32_here(buf, *cur_rip, j_special_inf)?;
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::EAX, 0x7c00u32);
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::EDX
    );
    let j_inf_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_exp_zero)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::R8D,
        Register::R8D
    );
    let j_float_zero = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    let j_float_tiny = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;
    patch_rel32_here(buf, *cur_rip, j_float_zero)?;
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::EDX
    );
    let j_zero_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_overflow)?;
    emit!(buf, cur_rip, Code::Mov_r32_rm32, Register::R10D, mode_mem);
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::R10D, 0i32);
    let j_ov_nearest = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::R10D, 1i32);
    let j_ov_down = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::R10D, 2i32);
    let j_ov_up = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::EAX, 0x7bffu32);
    let j_ov_max_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_ov_down)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_ov_down_inf = emit_jcc_placeholder(buf, cur_rip, Code::Jne_rel32_64)?;
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::EAX, 0x7bffu32);
    let j_ov_down_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_ov_up)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_ov_up_max = emit_jcc_placeholder(buf, cur_rip, Code::Jne_rel32_64)?;
    let j_ov_up_inf = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_ov_nearest)?;
    let j_ov_nearest_inf = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    let ov_inf_target = *cur_rip;
    for patch in [j_ov_down_inf, j_ov_up_inf, j_ov_nearest_inf] {
        patch_rel32_here(buf, ov_inf_target, patch)?;
    }
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::EAX, 0x7c00u32);
    let j_ov_inf_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    let ov_max_target = *cur_rip;
    for patch in [j_ov_max_done, j_ov_down_done, j_ov_up_max] {
        patch_rel32_here(buf, ov_max_target, patch)?;
    }
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::EAX, 0x7bffu32);
    let j_ov_max_finish = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    let ov_finish_target = *cur_rip;
    for patch in [j_ov_inf_done, j_ov_max_finish] {
        patch_rel32_here(buf, ov_finish_target, patch)?;
    }
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::EDX
    );
    let j_overflow_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_subnormal)?;
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::R9D, 14u32);
    emit!(
        buf,
        cur_rip,
        Code::Sub_rm32_r32,
        Register::R9D,
        Register::ECX
    );
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::R9D, 25i32);
    let j_sub_tiny = emit_jcc_placeholder(buf, cur_rip, Code::Jae_rel32_64)?;
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::R8D
    );
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_imm32,
        Register::EAX,
        0x0080_0000i32
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::R8D,
        Register::EAX
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::ECX,
        Register::R9D
    );
    emit!(buf, cur_rip, Code::Shr_rm32_CL, Register::EAX, Register::CL);
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::R9D, 1u32);
    emit!(buf, cur_rip, Code::Shl_rm32_CL, Register::R9D, Register::CL);
    emit!(buf, cur_rip, Code::Dec_rm32, Register::R9D);
    emit!(
        buf,
        cur_rip,
        Code::And_rm32_r32,
        Register::R9D,
        Register::R8D
    );
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::R9D,
        Register::R9D
    );
    let j_sub_no_round = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Dec_rm32, Register::ECX);
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::R10D, 1u32);
    emit!(
        buf,
        cur_rip,
        Code::Shl_rm32_CL,
        Register::R10D,
        Register::CL
    );
    emit!(buf, cur_rip, Code::Mov_r32_rm32, Register::ECX, mode_mem);
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 0i32);
    let j_sub_nearest = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 1i32);
    let j_sub_down = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 2i32);
    let j_sub_up = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    let j_sub_finish_no = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_sub_nearest)?;
    emit!(
        buf,
        cur_rip,
        Code::Cmp_r32_rm32,
        Register::R9D,
        Register::R10D
    );
    let j_sub_bump_a = emit_jcc_placeholder(buf, cur_rip, Code::Ja_rel32_64)?;
    let j_sub_no_a = emit_jcc_placeholder(buf, cur_rip, Code::Jb_rel32_64)?;
    emit!(buf, cur_rip, Code::Test_rm32_imm32, Register::EAX, 1i32);
    let j_sub_bump_b = emit_jcc_placeholder(buf, cur_rip, Code::Jne_rel32_64)?;
    let j_sub_no_b = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_sub_down)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_sub_down_no = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    let j_sub_down_bump = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_sub_up)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_sub_up_no = emit_jcc_placeholder(buf, cur_rip, Code::Jne_rel32_64)?;
    let j_sub_up_bump = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    let sub_bump_target = *cur_rip;
    for patch in [j_sub_bump_a, j_sub_bump_b, j_sub_down_bump, j_sub_up_bump] {
        patch_rel32_here(buf, sub_bump_target, patch)?;
    }
    emit!(buf, cur_rip, Code::Inc_rm32, Register::EAX);
    let sub_finish_target = *cur_rip;
    for patch in [
        j_sub_no_round,
        j_sub_finish_no,
        j_sub_no_a,
        j_sub_no_b,
        j_sub_down_no,
        j_sub_up_no,
    ] {
        patch_rel32_here(buf, sub_finish_target, patch)?;
    }
    emit!(
        buf,
        cur_rip,
        Code::Or_rm32_r32,
        Register::EAX,
        Register::EDX
    );
    let j_sub_done = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    let tiny_target = *cur_rip;
    for patch in [j_float_tiny, j_sub_tiny] {
        patch_rel32_here(buf, tiny_target, patch)?;
    }
    emit!(buf, cur_rip, Code::Mov_r32_rm32, Register::ECX, mode_mem);
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 1i32);
    let j_tiny_down = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 2i32);
    let j_tiny_up = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::EDX
    );
    let j_tiny_done_a = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_tiny_down)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_tiny_down_zero = emit_jcc_placeholder(buf, cur_rip, Code::Je_rel32_64)?;
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::EDX
    );
    emit!(buf, cur_rip, Code::Or_rm32_imm8, Register::EAX, 1i32);
    let j_tiny_done_b = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    patch_rel32_here(buf, *cur_rip, j_tiny_up)?;
    emit!(
        buf,
        cur_rip,
        Code::Test_rm32_r32,
        Register::EDX,
        Register::EDX
    );
    let j_tiny_up_zero = emit_jcc_placeholder(buf, cur_rip, Code::Jne_rel32_64)?;
    emit!(buf, cur_rip, Code::Mov_r32_imm32, Register::EAX, 1u32);
    let j_tiny_done_c = emit_jcc_placeholder(buf, cur_rip, Code::Jmp_rel32_64)?;

    let tiny_zero_target = *cur_rip;
    for patch in [j_tiny_down_zero, j_tiny_up_zero] {
        patch_rel32_here(buf, tiny_zero_target, patch)?;
    }
    emit!(
        buf,
        cur_rip,
        Code::Mov_r32_rm32,
        Register::EAX,
        Register::EDX
    );

    let done_target = *cur_rip;
    for patch in [
        j_normal_done,
        j_nan_done,
        j_inf_done,
        j_zero_done,
        j_overflow_done,
        j_sub_done,
        j_tiny_done_a,
        j_tiny_done_b,
        j_tiny_done_c,
    ] {
        patch_rel32_here(buf, done_target, patch)?;
    }
    emit!(buf, cur_rip, Code::Mov_rm16_r16, out, Register::AX);
    Ok(())
}

fn emit_f16c(buf: &mut Vec<u8>, cur_rip: &mut u64, ins: &Instruction) -> Result<()> {
    emit_f16c_prologue(buf, cur_rip, ins)?;

    match ins.mnemonic() {
        Mnemonic::Vcvtph2ps => {
            let dst = ins.op0_register();
            let lanes = if dst.is_ymm() { 8usize } else { 4usize };
            if ins.op1_kind() == OpKind::Register {
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vmovups_xmmm128_xmm,
                    mem_base_disp(Register::RSP, F16C_SOURCE),
                    ins.op1_register()
                );
            } else {
                let len = lanes * 2;
                emit!(
                    buf,
                    cur_rip,
                    Code::Mov_r64_rm64,
                    Register::RAX,
                    mem_base_disp(Register::R11, 0)
                );
                emit!(
                    buf,
                    cur_rip,
                    Code::Mov_rm64_r64,
                    mem_base_disp(Register::RSP, F16C_SOURCE),
                    Register::RAX
                );
                if len == 16 {
                    emit!(
                        buf,
                        cur_rip,
                        Code::Mov_r64_rm64,
                        Register::RCX,
                        mem_base_disp(Register::R11, 8)
                    );
                    emit!(
                        buf,
                        cur_rip,
                        Code::Mov_rm64_r64,
                        mem_base_disp(Register::RSP, F16C_SOURCE + 8),
                        Register::RCX
                    );
                }
            }
            for lane in 0..lanes {
                emit_f16_to_f32_lane(
                    buf,
                    cur_rip,
                    F16C_SOURCE + (lane as i64 * 2),
                    F16C_OUTPUT + (lane as i64 * 4),
                )?;
            }
            let output = mem_base_disp(Register::RSP, F16C_OUTPUT);
            if dst.is_ymm() {
                emit!(buf, cur_rip, Code::VEX_Vmovups_ymm_ymmm256, dst, output);
            } else {
                emit!(buf, cur_rip, Code::VEX_Vmovups_xmm_xmmm128, dst, output);
            }
        }
        Mnemonic::Vcvtps2ph => {
            let src = ins.op1_register();
            let lanes = if src.is_ymm() { 8usize } else { 4usize };
            if src.is_ymm() {
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vmovups_ymmm256_ymm,
                    mem_base_disp(Register::RSP, F16C_SOURCE),
                    src
                );
            } else {
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vmovups_xmmm128_xmm,
                    mem_base_disp(Register::RSP, F16C_SOURCE),
                    src
                );
            }
            emit_f16c_rounding_mode(buf, cur_rip, ins.immediate8())?;
            emit!(
                buf,
                cur_rip,
                Code::Mov_rm64_imm32,
                mem_base_disp(Register::RSP, F16C_OUTPUT),
                0i32
            );
            emit!(
                buf,
                cur_rip,
                Code::Mov_rm64_imm32,
                mem_base_disp(Register::RSP, F16C_OUTPUT + 8),
                0i32
            );
            for lane in 0..lanes {
                emit_f32_to_f16_lane(
                    buf,
                    cur_rip,
                    F16C_SOURCE + (lane as i64 * 4),
                    F16C_OUTPUT + (lane as i64 * 2),
                )?;
            }
            if ins.op0_kind() == OpKind::Register {
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vmovups_xmm_xmmm128,
                    ins.op0_register(),
                    mem_base_disp(Register::RSP, F16C_OUTPUT)
                );
            } else {
                let len = lanes * 2;
                emit!(
                    buf,
                    cur_rip,
                    Code::Mov_r64_rm64,
                    Register::RAX,
                    mem_base_disp(Register::RSP, F16C_OUTPUT)
                );
                emit!(
                    buf,
                    cur_rip,
                    Code::Mov_rm64_r64,
                    mem_base_disp(Register::R11, 0),
                    Register::RAX
                );
                if len == 16 {
                    emit!(
                        buf,
                        cur_rip,
                        Code::Mov_r64_rm64,
                        Register::RCX,
                        mem_base_disp(Register::RSP, F16C_OUTPUT + 8)
                    );
                    emit!(
                        buf,
                        cur_rip,
                        Code::Mov_rm64_r64,
                        mem_base_disp(Register::R11, 8),
                        Register::RCX
                    );
                }
            }
        }
        _ => bail!("not an F16C conversion: {:?}", ins.mnemonic()),
    }

    emit_f16c_epilogue(buf, cur_rip)
}

fn encode_into(buf: &mut Vec<u8>, cur_rip: &mut u64, ins: &Instruction) -> Result<()> {
    let mut enc = Encoder::new(64);
    let len = enc
        .encode(ins, *cur_rip)
        .map_err(|e| anyhow::anyhow!("encode {:?} at {cur_rip:#x}: {e:?}", ins.code()))?;
    let bytes = enc.take_buffer();
    debug_assert_eq!(len, bytes.len());
    buf.extend_from_slice(&bytes);
    *cur_rip += len as u64;
    Ok(())
}

fn emit0(buf: &mut Vec<u8>, cur_rip: &mut u64, code: Code) -> Result<()> {
    encode_into(buf, cur_rip, &Instruction::with(code))
}

struct Rel32Patch {
    buf_off: usize,
    after_rip: u64,
}

fn emit_jcc_placeholder(buf: &mut Vec<u8>, cur_rip: &mut u64, code: Code) -> Result<Rel32Patch> {
    let dummy = *cur_rip + 16;
    let ins = Instruction::with_branch(code, dummy)
        .map_err(|e| anyhow::anyhow!("jcc_placeholder {code:?}: {e:?}"))?;
    let start_len = buf.len();
    encode_into(buf, cur_rip, &ins)?;
    let enc_len = buf.len() - start_len;
    Ok(Rel32Patch {
        buf_off: start_len + enc_len - 4,
        after_rip: *cur_rip,
    })
}

fn patch_rel32_here(buf: &mut [u8], cur_rip: u64, patch: Rel32Patch) -> Result<()> {
    let rel = cur_rip as i64 - patch.after_rip as i64;
    let rel32 = i32::try_from(rel)?;
    buf[patch.buf_off..patch.buf_off + 4].copy_from_slice(&rel32.to_le_bytes());
    Ok(())
}

fn mem_base_disp(base: Register, disp: i64) -> MemoryOperand {
    let full = if base.is_gpr32() { 4 } else { 8 };
    let displ_size = if disp == 0 && !matches!(base, Register::RBP | Register::R13) {
        0
    } else if i8::try_from(disp).is_ok() {
        1
    } else {
        full
    };
    MemoryOperand::new(
        base,
        Register::None,
        1,
        disp,
        displ_size,
        false,
        Register::None,
    )
}

fn mem_base_index_disp(base: Register, index: Register, scale: u32, disp: i64) -> MemoryOperand {
    let full = if base.is_gpr32() || index.is_gpr32() {
        4
    } else {
        8
    };
    let displ_size = if base == Register::None {
        full
    } else if disp == 0 && !matches!(base, Register::RBP | Register::R13) {
        0
    } else if i8::try_from(disp).is_ok() {
        1
    } else {
        full
    };
    MemoryOperand::new(base, index, scale, disp, displ_size, false, Register::None)
}

fn mem_from_ins(ins: &Instruction, extra_disp: i64, sp_off: i64) -> Result<MemoryOperand> {
    let base = ins.memory_base();
    if base == Register::EIP {
        bail!("unsupported 32-bit EIP-relative operand at {:#x}", ins.ip());
    }
    if ins.is_ip_rel_memory_operand() {
        let target = ins
            .ip_rel_memory_address()
            .checked_add_signed(extra_disp)
            .context("RIP-relative address overflow")?;
        return Ok(MemoryOperand::new(
            Register::RIP,
            Register::None,
            1,
            target as i64,
            4,
            false,
            ins.segment_prefix(),
        ));
    }
    let index = ins.memory_index();
    let addr32 = base.is_gpr32() || index.is_gpr32();
    let orig_disp = if addr32 {
        ins.memory_displacement64() as i64
    } else {
        (ins.memory_displacement64() as i32) as i64
    };
    let rsp_adj = if base == Register::RSP { sp_off } else { 0 };
    let new_disp = orig_disp
        .checked_add(extra_disp)
        .and_then(|d| d.checked_add(rsp_adj))
        .context("memory displacement overflow")?;
    let disp = if addr32 {
        if new_disp < i64::from(i32::MIN) || new_disp > i64::from(u32::MAX) {
            bail!("adjusted 32-bit displacement {new_disp:#x} out of range");
        }
        new_disp
    } else {
        let disp32 = i32::try_from(new_disp)
            .with_context(|| format!("adjusted displacement {new_disp:#x} exceeds i32"))?;
        i64::from(disp32)
    };
    let full = if addr32 { 4 } else { 8 };
    let displ_size = if base == Register::None {
        full
    } else if disp == 0
        && !matches!(
            base,
            Register::RBP | Register::R13 | Register::EBP | Register::R13D
        )
    {
        0
    } else if i8::try_from(disp).is_ok() {
        1
    } else {
        full
    };
    Ok(MemoryOperand::new(
        base,
        index,
        ins.memory_index_scale(),
        disp,
        displ_size,
        false,
        ins.segment_prefix(),
    ))
}

fn emit_lea_rsp(buf: &mut Vec<u8>, cur_rip: &mut u64, delta: i64) -> Result<()> {
    emit!(
        buf,
        cur_rip,
        Code::Lea_r64_m,
        Register::RSP,
        mem_base_disp(Register::RSP, delta)
    );
    Ok(())
}

/// Exact static translation of AMD Zen 2 `clzero` (zeroes the 64-byte cache
/// line containing `[rax]` / `[eax]`, aligned down to 64 bytes), preserving
/// all registers and `RFLAGS` using pure AVX1.

fn xmm_reg(r: Register) -> Register {
    let idx = r.number();
    [
        Register::XMM0,
        Register::XMM1,
        Register::XMM2,
        Register::XMM3,
        Register::XMM4,
        Register::XMM5,
        Register::XMM6,
        Register::XMM7,
        Register::XMM8,
        Register::XMM9,
        Register::XMM10,
        Register::XMM11,
        Register::XMM12,
        Register::XMM13,
        Register::XMM14,
        Register::XMM15,
    ][idx]
}

fn ymm_reg(r: Register) -> Register {
    let idx = r.number();
    [
        Register::YMM0,
        Register::YMM1,
        Register::YMM2,
        Register::YMM3,
        Register::YMM4,
        Register::YMM5,
        Register::YMM6,
        Register::YMM7,
        Register::YMM8,
        Register::YMM9,
        Register::YMM10,
        Register::YMM11,
        Register::YMM12,
        Register::YMM13,
        Register::YMM14,
        Register::YMM15,
    ][idx]
}

const GPR64_POOL: [Register; 15] = [
    Register::R10,
    Register::R11,
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::R8,
    Register::R9,
    Register::RBX,
    Register::RSI,
    Register::RDI,
    Register::RBP,
    Register::R12,
    Register::R13,
    Register::R14,
    Register::R15,
];

fn gpr32(r: Register) -> Register {
    match r.full_register() {
        Register::RAX => Register::EAX,
        Register::RCX => Register::ECX,
        Register::RDX => Register::EDX,
        Register::RBX => Register::EBX,
        Register::RSP => Register::ESP,
        Register::RBP => Register::EBP,
        Register::RSI => Register::ESI,
        Register::RDI => Register::EDI,
        Register::R8 => Register::R8D,
        Register::R9 => Register::R9D,
        Register::R10 => Register::R10D,
        Register::R11 => Register::R11D,
        Register::R12 => Register::R12D,
        Register::R13 => Register::R13D,
        Register::R14 => Register::R14D,
        Register::R15 => Register::R15D,
        _ => unreachable!("not a GPR: {r:?}"),
    }
}

fn ins_forbidden_regs(ins: &Instruction) -> Vec<Register> {
    let mut v = Vec::with_capacity(6);
    for op in 0..ins.op_count() {
        if ins.op_kind(op) == OpKind::Register {
            v.push(ins.op_register(op));
        }
    }
    if ins.memory_base() != Register::None {
        v.push(ins.memory_base());
    }
    if ins.memory_index() != Register::None {
        v.push(ins.memory_index());
    }
    v
}

fn pick_ymm(forbidden: &[Register]) -> Register {
    for idx in 0..16 {
        if !forbidden
            .iter()
            .any(|r| (r.is_xmm() || r.is_ymm()) && r.number() == idx)
        {
            return [
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
                Register::YMM3,
                Register::YMM4,
                Register::YMM5,
                Register::YMM6,
                Register::YMM7,
                Register::YMM8,
                Register::YMM9,
                Register::YMM10,
                Register::YMM11,
                Register::YMM12,
                Register::YMM13,
                Register::YMM14,
                Register::YMM15,
            ][idx];
        }
    }
    unreachable!("16 YMM registers cannot all be forbidden")
}

fn pick_gpr(forbidden: &[Register]) -> Register {
    for &cand in &GPR64_POOL {
        if !forbidden
            .iter()
            .any(|r| r.is_gpr() && r.full_register() == cand)
        {
            return cand;
        }
    }
    unreachable!("15 GPR registers cannot all be forbidden")
}

fn is_broadcast(ins: &Instruction) -> bool {
    matches!(
        ins.mnemonic(),
        Mnemonic::Vbroadcastss
            | Mnemonic::Vbroadcastsd
            | Mnemonic::Vpbroadcastb
            | Mnemonic::Vpbroadcastw
            | Mnemonic::Vpbroadcastd
            | Mnemonic::Vpbroadcastq
    )
}

fn emit_broadcast(buf: &mut Vec<u8>, cur_rip: &mut u64, ins: &Instruction) -> Result<()> {
    let dst = ins.op0_register();
    let dst_x = xmm_reg(dst);
    let dst_y = ymm_reg(dst);
    let is_ymm = dst.is_ymm();
    let op1_mem = ins.op1_kind() == OpKind::Memory;

    match ins.mnemonic() {
        Mnemonic::Vbroadcastss => {
            if op1_mem {
                let m = mem_from_ins(ins, 0, 0)?;
                if is_ymm {
                    emit!(buf, cur_rip, Code::VEX_Vbroadcastss_ymm_m32, dst_y, m);
                } else {
                    emit!(buf, cur_rip, Code::VEX_Vmovss_xmm_m32, dst_x, m);
                    emit!(
                        buf,
                        cur_rip,
                        Code::VEX_Vpermilps_xmm_xmmm128_imm8,
                        dst_x,
                        dst_x,
                        0u32
                    );
                }
            } else {
                let src_x = xmm_reg(ins.op1_register());
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpermilps_xmm_xmmm128_imm8,
                    dst_x,
                    src_x,
                    0u32
                );
                if is_ymm {
                    emit!(
                        buf,
                        cur_rip,
                        Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
                        dst_y,
                        dst_y,
                        dst_x,
                        1u32
                    );
                }
            }
        }
        Mnemonic::Vbroadcastsd | Mnemonic::Vpbroadcastq => {
            if op1_mem {
                let m = mem_from_ins(ins, 0, 0)?;
                if is_ymm {
                    emit!(buf, cur_rip, Code::VEX_Vbroadcastsd_ymm_m64, dst_y, m);
                } else {
                    emit!(buf, cur_rip, Code::VEX_Vmovddup_xmm_xmmm64, dst_x, m);
                }
            } else {
                let src_x = xmm_reg(ins.op1_register());
                emit!(buf, cur_rip, Code::VEX_Vmovddup_xmm_xmmm64, dst_x, src_x);
                if is_ymm {
                    emit!(
                        buf,
                        cur_rip,
                        Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
                        dst_y,
                        dst_y,
                        dst_x,
                        1u32
                    );
                }
            }
        }
        Mnemonic::Vpbroadcastd => {
            if op1_mem {
                let m = mem_from_ins(ins, 0, 0)?;
                if is_ymm {
                    emit!(buf, cur_rip, Code::VEX_Vbroadcastss_ymm_m32, dst_y, m);
                } else {
                    emit!(buf, cur_rip, Code::VEX_Vmovss_xmm_m32, dst_x, m);
                    emit!(
                        buf,
                        cur_rip,
                        Code::VEX_Vpshufd_xmm_xmmm128_imm8,
                        dst_x,
                        dst_x,
                        0u32
                    );
                }
            } else {
                let src_x = xmm_reg(ins.op1_register());
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpshufd_xmm_xmmm128_imm8,
                    dst_x,
                    src_x,
                    0u32
                );
                if is_ymm {
                    emit!(
                        buf,
                        cur_rip,
                        Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
                        dst_y,
                        dst_y,
                        dst_x,
                        1u32
                    );
                }
            }
        }
        Mnemonic::Vpbroadcastw => {
            if op1_mem {
                let m = mem_from_ins(ins, 0, 0)?;
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpinsrw_xmm_xmm_r32m16_imm8,
                    dst_x,
                    dst_x,
                    m,
                    0u32
                );
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpshuflw_xmm_xmmm128_imm8,
                    dst_x,
                    dst_x,
                    0u32
                );
            } else {
                let src_x = xmm_reg(ins.op1_register());
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpshuflw_xmm_xmmm128_imm8,
                    dst_x,
                    src_x,
                    0u32
                );
            }
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vpshufd_xmm_xmmm128_imm8,
                dst_x,
                dst_x,
                0u32
            );
            if is_ymm {
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
                    dst_y,
                    dst_y,
                    dst_x,
                    1u32
                );
            }
        }
        Mnemonic::Vpbroadcastb => {
            if op1_mem {
                let m = mem_from_ins(ins, 0, 0)?;
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpinsrb_xmm_xmm_r32m8_imm8,
                    dst_x,
                    dst_x,
                    m,
                    0u32
                );
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpunpcklbw_xmm_xmm_xmmm128,
                    dst_x,
                    dst_x,
                    dst_x
                );
            } else {
                let src_x = xmm_reg(ins.op1_register());
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpunpcklbw_xmm_xmm_xmmm128,
                    dst_x,
                    src_x,
                    src_x
                );
            }
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vpshuflw_xmm_xmmm128_imm8,
                dst_x,
                dst_x,
                0u32
            );
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vpshufd_xmm_xmmm128_imm8,
                dst_x,
                dst_x,
                0u32
            );
            if is_ymm {
                emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
                    dst_y,
                    dst_y,
                    dst_x,
                    1u32
                );
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn avx2_bin128_code(m: Mnemonic) -> Option<Code> {
    use Code::*;
    Some(match m {
        Mnemonic::Vpaddb => VEX_Vpaddb_xmm_xmm_xmmm128,
        Mnemonic::Vpaddw => VEX_Vpaddw_xmm_xmm_xmmm128,
        Mnemonic::Vpaddd => VEX_Vpaddd_xmm_xmm_xmmm128,
        Mnemonic::Vpaddq => VEX_Vpaddq_xmm_xmm_xmmm128,
        Mnemonic::Vpaddsb => VEX_Vpaddsb_xmm_xmm_xmmm128,
        Mnemonic::Vpaddsw => VEX_Vpaddsw_xmm_xmm_xmmm128,
        Mnemonic::Vpaddusb => VEX_Vpaddusb_xmm_xmm_xmmm128,
        Mnemonic::Vpaddusw => VEX_Vpaddusw_xmm_xmm_xmmm128,
        Mnemonic::Vpsubb => VEX_Vpsubb_xmm_xmm_xmmm128,
        Mnemonic::Vpsubw => VEX_Vpsubw_xmm_xmm_xmmm128,
        Mnemonic::Vpsubd => VEX_Vpsubd_xmm_xmm_xmmm128,
        Mnemonic::Vpsubq => VEX_Vpsubq_xmm_xmm_xmmm128,
        Mnemonic::Vpsubsb => VEX_Vpsubsb_xmm_xmm_xmmm128,
        Mnemonic::Vpsubsw => VEX_Vpsubsw_xmm_xmm_xmmm128,
        Mnemonic::Vpsubusb => VEX_Vpsubusb_xmm_xmm_xmmm128,
        Mnemonic::Vpsubusw => VEX_Vpsubusw_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpeqb => VEX_Vpcmpeqb_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpeqw => VEX_Vpcmpeqw_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpeqd => VEX_Vpcmpeqd_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpeqq => VEX_Vpcmpeqq_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpgtb => VEX_Vpcmpgtb_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpgtw => VEX_Vpcmpgtw_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpgtd => VEX_Vpcmpgtd_xmm_xmm_xmmm128,
        Mnemonic::Vpcmpgtq => VEX_Vpcmpgtq_xmm_xmm_xmmm128,
        Mnemonic::Vpminsb => VEX_Vpminsb_xmm_xmm_xmmm128,
        Mnemonic::Vpminsw => VEX_Vpminsw_xmm_xmm_xmmm128,
        Mnemonic::Vpminsd => VEX_Vpminsd_xmm_xmm_xmmm128,
        Mnemonic::Vpminub => VEX_Vpminub_xmm_xmm_xmmm128,
        Mnemonic::Vpminuw => VEX_Vpminuw_xmm_xmm_xmmm128,
        Mnemonic::Vpminud => VEX_Vpminud_xmm_xmm_xmmm128,
        Mnemonic::Vpmaxsb => VEX_Vpmaxsb_xmm_xmm_xmmm128,
        Mnemonic::Vpmaxsw => VEX_Vpmaxsw_xmm_xmm_xmmm128,
        Mnemonic::Vpmaxsd => VEX_Vpmaxsd_xmm_xmm_xmmm128,
        Mnemonic::Vpmaxub => VEX_Vpmaxub_xmm_xmm_xmmm128,
        Mnemonic::Vpmaxuw => VEX_Vpmaxuw_xmm_xmm_xmmm128,
        Mnemonic::Vpmaxud => VEX_Vpmaxud_xmm_xmm_xmmm128,
        Mnemonic::Vpacksswb => VEX_Vpacksswb_xmm_xmm_xmmm128,
        Mnemonic::Vpackuswb => VEX_Vpackuswb_xmm_xmm_xmmm128,
        Mnemonic::Vpackssdw => VEX_Vpackssdw_xmm_xmm_xmmm128,
        Mnemonic::Vpackusdw => VEX_Vpackusdw_xmm_xmm_xmmm128,
        Mnemonic::Vpunpcklbw => VEX_Vpunpcklbw_xmm_xmm_xmmm128,
        Mnemonic::Vpunpckhbw => VEX_Vpunpckhbw_xmm_xmm_xmmm128,
        Mnemonic::Vpunpcklwd => VEX_Vpunpcklwd_xmm_xmm_xmmm128,
        Mnemonic::Vpunpckhwd => VEX_Vpunpckhwd_xmm_xmm_xmmm128,
        Mnemonic::Vpunpckldq => VEX_Vpunpckldq_xmm_xmm_xmmm128,
        Mnemonic::Vpunpckhdq => VEX_Vpunpckhdq_xmm_xmm_xmmm128,
        Mnemonic::Vpunpcklqdq => VEX_Vpunpcklqdq_xmm_xmm_xmmm128,
        Mnemonic::Vpunpckhqdq => VEX_Vpunpckhqdq_xmm_xmm_xmmm128,
        Mnemonic::Vpmullw => VEX_Vpmullw_xmm_xmm_xmmm128,
        Mnemonic::Vpmulhw => VEX_Vpmulhw_xmm_xmm_xmmm128,
        Mnemonic::Vpmulhuw => VEX_Vpmulhuw_xmm_xmm_xmmm128,
        Mnemonic::Vpmulld => VEX_Vpmulld_xmm_xmm_xmmm128,
        Mnemonic::Vpmuludq => VEX_Vpmuludq_xmm_xmm_xmmm128,
        Mnemonic::Vpmuldq => VEX_Vpmuldq_xmm_xmm_xmmm128,
        Mnemonic::Vpmaddwd => VEX_Vpmaddwd_xmm_xmm_xmmm128,
        Mnemonic::Vpsadbw => VEX_Vpsadbw_xmm_xmm_xmmm128,
        Mnemonic::Vphaddw => VEX_Vphaddw_xmm_xmm_xmmm128,
        Mnemonic::Vphaddd => VEX_Vphaddd_xmm_xmm_xmmm128,
        Mnemonic::Vphaddsw => VEX_Vphaddsw_xmm_xmm_xmmm128,
        Mnemonic::Vpshufb => VEX_Vpshufb_xmm_xmm_xmmm128,
        Mnemonic::Vpavgb => VEX_Vpavgb_xmm_xmm_xmmm128,
        Mnemonic::Vpavgw => VEX_Vpavgw_xmm_xmm_xmmm128,
        Mnemonic::Vpmaddubsw => VEX_Vpmaddubsw_xmm_xmm_xmmm128,
        Mnemonic::Vpmulhrsw => VEX_Vpmulhrsw_xmm_xmm_xmmm128,
        Mnemonic::Vpsignb => VEX_Vpsignb_xmm_xmm_xmmm128,
        Mnemonic::Vpsignw => VEX_Vpsignw_xmm_xmm_xmmm128,
        Mnemonic::Vpsignd => VEX_Vpsignd_xmm_xmm_xmmm128,
        Mnemonic::Vphsubw => VEX_Vphsubw_xmm_xmm_xmmm128,
        Mnemonic::Vphsubd => VEX_Vphsubd_xmm_xmm_xmmm128,
        Mnemonic::Vphsubsw => VEX_Vphsubsw_xmm_xmm_xmmm128,
        _ => return None,
    })
}

fn avx2_bin128_imm_code(m: Mnemonic) -> Option<Code> {
    match m {
        Mnemonic::Vpalignr => Some(Code::VEX_Vpalignr_xmm_xmm_xmmm128_imm8),
        Mnemonic::Vpblendw => Some(Code::VEX_Vpblendw_xmm_xmm_xmmm128_imm8),
        Mnemonic::Vmpsadbw => Some(Code::VEX_Vmpsadbw_xmm_xmm_xmmm128_imm8),
        _ => None,
    }
}

fn avx2_shift128_codes(m: Mnemonic) -> Option<(Option<Code>, Code)> {
    use Code::*;
    Some(match m {
        Mnemonic::Vpsllw => (Some(VEX_Vpsllw_xmm_xmm_xmmm128), VEX_Vpsllw_xmm_xmm_imm8),
        Mnemonic::Vpslld => (Some(VEX_Vpslld_xmm_xmm_xmmm128), VEX_Vpslld_xmm_xmm_imm8),
        Mnemonic::Vpsllq => (Some(VEX_Vpsllq_xmm_xmm_xmmm128), VEX_Vpsllq_xmm_xmm_imm8),
        Mnemonic::Vpsrlw => (Some(VEX_Vpsrlw_xmm_xmm_xmmm128), VEX_Vpsrlw_xmm_xmm_imm8),
        Mnemonic::Vpsrld => (Some(VEX_Vpsrld_xmm_xmm_xmmm128), VEX_Vpsrld_xmm_xmm_imm8),
        Mnemonic::Vpsrlq => (Some(VEX_Vpsrlq_xmm_xmm_xmmm128), VEX_Vpsrlq_xmm_xmm_imm8),
        Mnemonic::Vpsraw => (Some(VEX_Vpsraw_xmm_xmm_xmmm128), VEX_Vpsraw_xmm_xmm_imm8),
        Mnemonic::Vpsrad => (Some(VEX_Vpsrad_xmm_xmm_xmmm128), VEX_Vpsrad_xmm_xmm_imm8),
        Mnemonic::Vpslldq => (None, VEX_Vpslldq_xmm_xmm_imm8),
        Mnemonic::Vpsrldq => (None, VEX_Vpsrldq_xmm_xmm_imm8),
        _ => return None,
    })
}

fn avx2_extend_128(m: Mnemonic) -> Option<(Code, i64)> {
    use Code::*;
    Some(match m {
        Mnemonic::Vpmovsxbw => (VEX_Vpmovsxbw_xmm_xmmm64, 8),
        Mnemonic::Vpmovsxwd => (VEX_Vpmovsxwd_xmm_xmmm64, 8),
        Mnemonic::Vpmovsxdq => (VEX_Vpmovsxdq_xmm_xmmm64, 8),
        Mnemonic::Vpmovsxbd => (VEX_Vpmovsxbd_xmm_xmmm32, 4),
        Mnemonic::Vpmovsxwq => (VEX_Vpmovsxwq_xmm_xmmm32, 4),
        Mnemonic::Vpmovsxbq => (VEX_Vpmovsxbq_xmm_xmmm16, 2),
        Mnemonic::Vpmovzxbw => (VEX_Vpmovzxbw_xmm_xmmm64, 8),
        Mnemonic::Vpmovzxwd => (VEX_Vpmovzxwd_xmm_xmmm64, 8),
        Mnemonic::Vpmovzxdq => (VEX_Vpmovzxdq_xmm_xmmm64, 8),
        Mnemonic::Vpmovzxbd => (VEX_Vpmovzxbd_xmm_xmmm32, 4),
        Mnemonic::Vpmovzxwq => (VEX_Vpmovzxwq_xmm_xmmm32, 4),
        Mnemonic::Vpmovzxbq => (VEX_Vpmovzxbq_xmm_xmmm16, 2),
        _ => return None,
    })
}

fn avx2_unary128_code(m: Mnemonic) -> Option<Code> {
    use Code::*;
    Some(match m {
        Mnemonic::Vpabsb => VEX_Vpabsb_xmm_xmmm128,
        Mnemonic::Vpabsw => VEX_Vpabsw_xmm_xmmm128,
        Mnemonic::Vpabsd => VEX_Vpabsd_xmm_xmmm128,
        _ => return None,
    })
}

fn is_avx2_int_or_permute(ins: &Instruction) -> bool {
    let m = ins.mnemonic();
    avx2_bin128_code(m).is_some()
        || avx2_bin128_imm_code(m).is_some()
        || avx2_shift128_codes(m).is_some()
        || avx2_extend_128(m).is_some()
        || avx2_unary128_code(m).is_some()
        || matches!(
            m,
            Mnemonic::Vmovntdqa
                | Mnemonic::Vpshufd
                | Mnemonic::Vpshuflw
                | Mnemonic::Vpshufhw
                | Mnemonic::Vpblendvb
                | Mnemonic::Vpmovmskb
                | Mnemonic::Vpermq
                | Mnemonic::Vpermpd
                | Mnemonic::Vpermd
                | Mnemonic::Vpermps
                | Mnemonic::Vpsllvd
                | Mnemonic::Vpsrlvd
                | Mnemonic::Vpsravd
                | Mnemonic::Vpsllvq
                | Mnemonic::Vpsrlvq
        )
}

fn emit_avx2_int(buf: &mut Vec<u8>, cur_rip: &mut u64, ins: &Instruction) -> Result<()> {
    let m = ins.mnemonic();

    if let Some(op128) = avx2_bin128_code(m) {
        return emit_split_binary(buf, cur_rip, ins, op128, None);
    }
    if let Some(op128) = avx2_bin128_imm_code(m) {
        return emit_split_binary(buf, cur_rip, ins, op128, Some(ins.immediate8() as u32));
    }
    if let Some(op128) = avx2_unary128_code(m) {
        return emit_split_unary(buf, cur_rip, ins, op128);
    }

    if m == Mnemonic::Vmovntdqa {
        let dst_y = ins.op0_register();
        let forbidden = ins_forbidden_regs(ins);
        let t1_y = pick_ymm(&forbidden);
        let t1_x = xmm_reg(t1_y);
        let frame = 32i64;

        emit_lea_rsp(buf, cur_rip, -frame)?;
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 0),
            t1_y
        );
        let hi = mem_from_ins(ins, 16, frame)?;
        let lo = mem_from_ins(ins, 0, frame)?;
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovntdqa_xmm_m128,
            xmm_reg(dst_y),
            lo
        );
        emit!(buf, cur_rip, Code::VEX_Vmovntdqa_xmm_m128, t1_x, hi);
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
            dst_y,
            dst_y,
            t1_x,
            1u32
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t1_y,
            mem_base_disp(Register::RSP, 0)
        );
        emit_lea_rsp(buf, cur_rip, frame)?;
        return Ok(());
    }

    if m == Mnemonic::Vpblendvb {
        let dst_y = ins.op0_register();
        let src1_y = ins.op1_register();
        let mask_y = ins.op3_register();
        let op2_mem = ins.op2_kind() == OpKind::Memory;
        let mut forbidden = ins_forbidden_regs(ins);
        let t1_y = pick_ymm(&forbidden);
        forbidden.push(t1_y);
        let t2_y = pick_ymm(&forbidden);
        forbidden.push(t2_y);
        let t3_y = if op2_mem {
            None
        } else {
            Some(pick_ymm(&forbidden))
        };

        let frame = if t3_y.is_some() { 96i64 } else { 64i64 };
        emit_lea_rsp(buf, cur_rip, -frame)?;
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 0),
            t1_y
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 32),
            t2_y
        );
        if let Some(t3y) = t3_y {
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vmovups_ymmm256_ymm,
                mem_base_disp(Register::RSP, 64),
                t3y
            );
        }

        let (t1_x, t2_x) = (xmm_reg(t1_y), xmm_reg(t2_y));
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vextractf128_xmmm128_ymm_imm8,
            t1_x,
            src1_y,
            1u32
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vextractf128_xmmm128_ymm_imm8,
            t2_x,
            mask_y,
            1u32
        );
        if op2_mem {
            let hi_mem = mem_from_ins(ins, 16, frame)?;
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vpblendvb_xmm_xmm_xmmm128_xmm,
                t1_x,
                t1_x,
                hi_mem,
                t2_x
            );
            let lo_mem = mem_from_ins(ins, 0, frame)?;
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vpblendvb_xmm_xmm_xmmm128_xmm,
                xmm_reg(dst_y),
                xmm_reg(src1_y),
                lo_mem,
                xmm_reg(mask_y)
            );
        } else {
            let t3_x = xmm_reg(t3_y.expect("t3 for op2 reg"));
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vextractf128_xmmm128_ymm_imm8,
                t3_x,
                ins.op2_register(),
                1u32
            );
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vpblendvb_xmm_xmm_xmmm128_xmm,
                t1_x,
                t1_x,
                t3_x,
                t2_x
            );
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vpblendvb_xmm_xmm_xmmm128_xmm,
                xmm_reg(dst_y),
                xmm_reg(src1_y),
                xmm_reg(ins.op2_register()),
                xmm_reg(mask_y)
            );
        }
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
            dst_y,
            dst_y,
            t1_x,
            1u32
        );

        if let Some(t3y) = t3_y {
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vmovups_ymm_ymmm256,
                t3y,
                mem_base_disp(Register::RSP, 64)
            );
        }
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t2_y,
            mem_base_disp(Register::RSP, 32)
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t1_y,
            mem_base_disp(Register::RSP, 0)
        );
        emit_lea_rsp(buf, cur_rip, frame)?;
        return Ok(());
    }

    if let Some((regmem_code, imm_code)) = avx2_shift128_codes(m) {
        let dst_y = ins.op0_register();
        let src_y = ins.op1_register();
        let forbidden = ins_forbidden_regs(ins);
        let t1_y = pick_ymm(&forbidden);
        let t1_x = xmm_reg(t1_y);
        let frame = 32i64;

        emit_lea_rsp(buf, cur_rip, -frame)?;
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 0),
            t1_y
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vextractf128_xmmm128_ymm_imm8,
            t1_x,
            src_y,
            1u32
        );

        if ins.op2_kind() == OpKind::Immediate8 {
            let imm = ins.immediate8() as u32;
            emit!(buf, cur_rip, imm_code, t1_x, t1_x, imm);
            emit!(buf, cur_rip, imm_code, xmm_reg(dst_y), xmm_reg(src_y), imm);
        } else {
            let rcode = regmem_code.context("shift missing reg/mem 128 code")?;
            if ins.op2_kind() == OpKind::Memory {
                let cnt_mem = mem_from_ins(ins, 0, frame)?;
                emit!(buf, cur_rip, rcode, t1_x, t1_x, cnt_mem);
                emit!(buf, cur_rip, rcode, xmm_reg(dst_y), xmm_reg(src_y), cnt_mem);
            } else {
                let cnt_x = xmm_reg(ins.op2_register());
                emit!(buf, cur_rip, rcode, t1_x, t1_x, cnt_x);
                emit!(buf, cur_rip, rcode, xmm_reg(dst_y), xmm_reg(src_y), cnt_x);
            }
        }
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
            dst_y,
            dst_y,
            t1_x,
            1u32
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t1_y,
            mem_base_disp(Register::RSP, 0)
        );
        emit_lea_rsp(buf, cur_rip, frame)?;
        return Ok(());
    }

    if matches!(
        m,
        Mnemonic::Vpshufd | Mnemonic::Vpshuflw | Mnemonic::Vpshufhw
    ) {
        let op128 = match m {
            Mnemonic::Vpshufd => Code::VEX_Vpshufd_xmm_xmmm128_imm8,
            Mnemonic::Vpshuflw => Code::VEX_Vpshuflw_xmm_xmmm128_imm8,
            Mnemonic::Vpshufhw => Code::VEX_Vpshufhw_xmm_xmmm128_imm8,
            _ => unreachable!(),
        };
        let imm = ins.immediate8() as u32;
        let dst_y = ins.op0_register();
        let forbidden = ins_forbidden_regs(ins);
        let t1_y = pick_ymm(&forbidden);
        let t1_x = xmm_reg(t1_y);
        let frame = 32i64;

        emit_lea_rsp(buf, cur_rip, -frame)?;
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 0),
            t1_y
        );
        if ins.op1_kind() == OpKind::Memory {
            let hi = mem_from_ins(ins, 16, frame)?;
            let lo = mem_from_ins(ins, 0, frame)?;
            emit!(buf, cur_rip, op128, t1_x, hi, imm);
            emit!(buf, cur_rip, op128, xmm_reg(dst_y), lo, imm);
        } else {
            let src_y = ins.op1_register();
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vextractf128_xmmm128_ymm_imm8,
                t1_x,
                src_y,
                1u32
            );
            emit!(buf, cur_rip, op128, t1_x, t1_x, imm);
            emit!(buf, cur_rip, op128, xmm_reg(dst_y), xmm_reg(src_y), imm);
        }
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
            dst_y,
            dst_y,
            t1_x,
            1u32
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t1_y,
            mem_base_disp(Register::RSP, 0)
        );
        emit_lea_rsp(buf, cur_rip, frame)?;
        return Ok(());
    }

    if let Some((op128, src_half_bytes)) = avx2_extend_128(m) {
        let dst_y = ins.op0_register();
        let forbidden = ins_forbidden_regs(ins);
        let t1_y = pick_ymm(&forbidden);
        let t1_x = xmm_reg(t1_y);
        let frame = 32i64;

        emit_lea_rsp(buf, cur_rip, -frame)?;
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 0),
            t1_y
        );
        if ins.op1_kind() == OpKind::Memory {
            let hi = mem_from_ins(ins, src_half_bytes, frame)?;
            let lo = mem_from_ins(ins, 0, frame)?;
            emit!(buf, cur_rip, op128, t1_x, hi);
            emit!(buf, cur_rip, op128, xmm_reg(dst_y), lo);
        } else {
            let src_x = xmm_reg(ins.op1_register());
            match src_half_bytes {
                8 => emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpshufd_xmm_xmmm128_imm8,
                    t1_x,
                    src_x,
                    0xEEu32
                ),
                4 => emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpshufd_xmm_xmmm128_imm8,
                    t1_x,
                    src_x,
                    0x01u32
                ),
                2 => emit!(
                    buf,
                    cur_rip,
                    Code::VEX_Vpshuflw_xmm_xmmm128_imm8,
                    t1_x,
                    src_x,
                    0x01u32
                ),
                _ => unreachable!(),
            }
            emit!(buf, cur_rip, op128, t1_x, t1_x);
            emit!(buf, cur_rip, op128, xmm_reg(dst_y), src_x);
        }
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
            dst_y,
            dst_y,
            t1_x,
            1u32
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t1_y,
            mem_base_disp(Register::RSP, 0)
        );
        emit_lea_rsp(buf, cur_rip, frame)?;
        return Ok(());
    }

    if m == Mnemonic::Vpmovmskb {
        let dst = ins.op0_register();
        let src_y = ins.op1_register();
        let forbidden = ins_forbidden_regs(ins);
        let t1_y = pick_ymm(&forbidden);
        let t1_x = xmm_reg(t1_y);
        let tmp = pick_gpr(&forbidden);

        emit0(buf, cur_rip, Code::Pushfq)?;
        emit_lea_rsp(buf, cur_rip, -40)?;
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 0),
            t1_y
        );
        emit!(
            buf,
            cur_rip,
            Code::Mov_rm64_r64,
            mem_base_disp(Register::RSP, 32),
            tmp
        );

        emit!(
            buf,
            cur_rip,
            Code::VEX_Vextractf128_xmmm128_ymm_imm8,
            t1_x,
            src_y,
            1u32
        );
        emit!(buf, cur_rip, Code::VEX_Vpmovmskb_r32_xmm, gpr32(tmp), t1_x);
        emit!(buf, cur_rip, Code::Shl_rm32_imm8, gpr32(tmp), 16u32);
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vpmovmskb_r32_xmm,
            gpr32(dst),
            xmm_reg(src_y)
        );
        emit!(buf, cur_rip, Code::Or_r32_rm32, gpr32(dst), gpr32(tmp));

        emit!(
            buf,
            cur_rip,
            Code::Mov_r64_rm64,
            tmp,
            mem_base_disp(Register::RSP, 32)
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t1_y,
            mem_base_disp(Register::RSP, 0)
        );
        emit_lea_rsp(buf, cur_rip, 40)?;
        emit0(buf, cur_rip, Code::Popfq)?;
        return Ok(());
    }

    if matches!(m, Mnemonic::Vpermq | Mnemonic::Vpermpd) {
        let dst_y = ins.op0_register();
        let imm = ins.immediate8();
        let forbidden = ins_forbidden_regs(ins);
        let tmp = pick_gpr(&forbidden);
        // Stack: [rsp+0..32]=src, [rsp+32..64]=out, [rsp+64]=saved tmp
        let frame = 72i64;
        emit_lea_rsp(buf, cur_rip, -frame)?;
        emit!(
            buf,
            cur_rip,
            Code::Mov_rm64_r64,
            mem_base_disp(Register::RSP, 64),
            tmp
        );

        if ins.op1_kind() == OpKind::Memory {
            let mem = mem_from_ins(ins, 0, frame)?;
            emit!(buf, cur_rip, Code::VEX_Vmovups_ymm_ymmm256, dst_y, mem);
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vmovups_ymmm256_ymm,
                mem_base_disp(Register::RSP, 0),
                dst_y
            );
        } else {
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vmovups_ymmm256_ymm,
                mem_base_disp(Register::RSP, 0),
                ins.op1_register()
            );
        }
        for k in 0..4i64 {
            let sel = ((imm >> (k * 2)) & 3) as i64;
            emit!(
                buf,
                cur_rip,
                Code::Mov_r64_rm64,
                tmp,
                mem_base_disp(Register::RSP, sel * 8)
            );
            emit!(
                buf,
                cur_rip,
                Code::Mov_rm64_r64,
                mem_base_disp(Register::RSP, 32 + k * 8),
                tmp
            );
        }
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            dst_y,
            mem_base_disp(Register::RSP, 32)
        );
        emit!(
            buf,
            cur_rip,
            Code::Mov_r64_rm64,
            tmp,
            mem_base_disp(Register::RSP, 64)
        );
        emit_lea_rsp(buf, cur_rip, frame)?;
        return Ok(());
    }

    if matches!(m, Mnemonic::Vpermd | Mnemonic::Vpermps) {
        let dst_y = ins.op0_register();
        let idx_y = ins.op1_register();
        let mut forbidden = ins_forbidden_regs(ins);
        let r_idx = pick_gpr(&forbidden);
        forbidden.push(r_idx);
        let r_val = pick_gpr(&forbidden);
        // [rsp+0..32]=src, [rsp+32..64]=idx, [rsp+64..96]=out, [rsp+96]=r_idx, [rsp+104]=r_val
        emit0(buf, cur_rip, Code::Pushfq)?;
        let frame = 112i64;
        emit_lea_rsp(buf, cur_rip, -frame)?;
        let sp_off = frame + 8;
        emit!(
            buf,
            cur_rip,
            Code::Mov_rm64_r64,
            mem_base_disp(Register::RSP, 96),
            r_idx
        );
        emit!(
            buf,
            cur_rip,
            Code::Mov_rm64_r64,
            mem_base_disp(Register::RSP, 104),
            r_val
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 32),
            idx_y
        );

        if ins.op2_kind() == OpKind::Memory {
            let mem = mem_from_ins(ins, 0, sp_off)?;
            emit!(buf, cur_rip, Code::VEX_Vmovups_ymm_ymmm256, dst_y, mem);
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vmovups_ymmm256_ymm,
                mem_base_disp(Register::RSP, 0),
                dst_y
            );
        } else {
            emit!(
                buf,
                cur_rip,
                Code::VEX_Vmovups_ymmm256_ymm,
                mem_base_disp(Register::RSP, 0),
                ins.op2_register()
            );
        }

        for k in 0..8i64 {
            emit!(
                buf,
                cur_rip,
                Code::Mov_r32_rm32,
                gpr32(r_idx),
                mem_base_disp(Register::RSP, 32 + k * 4)
            );
            emit!(buf, cur_rip, Code::And_rm32_imm8, gpr32(r_idx), 7i32);
            emit!(
                buf,
                cur_rip,
                Code::Mov_r32_rm32,
                gpr32(r_val),
                mem_base_index_disp(Register::RSP, r_idx, 4, 0)
            );
            emit!(
                buf,
                cur_rip,
                Code::Mov_rm32_r32,
                mem_base_disp(Register::RSP, 64 + k * 4),
                gpr32(r_val)
            );
        }
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            dst_y,
            mem_base_disp(Register::RSP, 64)
        );
        emit!(
            buf,
            cur_rip,
            Code::Mov_r64_rm64,
            r_val,
            mem_base_disp(Register::RSP, 104)
        );
        emit!(
            buf,
            cur_rip,
            Code::Mov_r64_rm64,
            r_idx,
            mem_base_disp(Register::RSP, 96)
        );
        emit_lea_rsp(buf, cur_rip, frame)?;
        emit0(buf, cur_rip, Code::Popfq)?;
        return Ok(());
    }

    if matches!(
        m,
        Mnemonic::Vpsllvd
            | Mnemonic::Vpsrlvd
            | Mnemonic::Vpsravd
            | Mnemonic::Vpsllvq
            | Mnemonic::Vpsrlvq
    ) {
        return emit_var_shift(buf, cur_rip, ins);
    }

    bail!("unhandled avx2 int/permute {:?}", ins.mnemonic())
}

fn emit_split_unary(
    buf: &mut Vec<u8>,
    cur_rip: &mut u64,
    ins: &Instruction,
    op128: Code,
) -> Result<()> {
    let dst_y = ins.op0_register();
    let forbidden = ins_forbidden_regs(ins);
    let t1_y = pick_ymm(&forbidden);
    let t1_x = xmm_reg(t1_y);
    let frame = 32i64;

    emit_lea_rsp(buf, cur_rip, -frame)?;
    emit!(
        buf,
        cur_rip,
        Code::VEX_Vmovups_ymmm256_ymm,
        mem_base_disp(Register::RSP, 0),
        t1_y
    );
    if ins.op1_kind() == OpKind::Memory {
        let hi = mem_from_ins(ins, 16, frame)?;
        let lo = mem_from_ins(ins, 0, frame)?;
        emit!(buf, cur_rip, op128, t1_x, hi);
        emit!(buf, cur_rip, op128, xmm_reg(dst_y), lo);
    } else {
        let src_y = ins.op1_register();
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vextractf128_xmmm128_ymm_imm8,
            t1_x,
            src_y,
            1u32
        );
        emit!(buf, cur_rip, op128, t1_x, t1_x);
        emit!(buf, cur_rip, op128, xmm_reg(dst_y), xmm_reg(src_y));
    }
    emit!(
        buf,
        cur_rip,
        Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
        dst_y,
        dst_y,
        t1_x,
        1u32
    );
    emit!(
        buf,
        cur_rip,
        Code::VEX_Vmovups_ymm_ymmm256,
        t1_y,
        mem_base_disp(Register::RSP, 0)
    );
    emit_lea_rsp(buf, cur_rip, frame)?;
    Ok(())
}

fn emit_split_binary(
    buf: &mut Vec<u8>,
    cur_rip: &mut u64,
    ins: &Instruction,
    op128: Code,
    imm8: Option<u32>,
) -> Result<()> {
    let dst_y = ins.op0_register();
    let src1_y = ins.op1_register();
    let op2_mem = ins.op2_kind() == OpKind::Memory;
    let src2_same_as_src1 = !op2_mem && ins.op2_register().number() == src1_y.number();

    let mut forbidden = ins_forbidden_regs(ins);
    let t1_y = pick_ymm(&forbidden);
    forbidden.push(t1_y);
    let t2_y = if op2_mem || src2_same_as_src1 {
        None
    } else {
        Some(pick_ymm(&forbidden))
    };

    let frame = if t2_y.is_some() { 64i64 } else { 32i64 };
    emit_lea_rsp(buf, cur_rip, -frame)?;
    emit!(
        buf,
        cur_rip,
        Code::VEX_Vmovups_ymmm256_ymm,
        mem_base_disp(Register::RSP, 0),
        t1_y
    );
    if let Some(t2y) = t2_y {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, 32),
            t2y
        );
    }

    let t1_x = xmm_reg(t1_y);
    emit!(
        buf,
        cur_rip,
        Code::VEX_Vextractf128_xmmm128_ymm_imm8,
        t1_x,
        src1_y,
        1u32
    );

    let emit_op = |buf: &mut Vec<u8>,
                   cur_rip: &mut u64,
                   d: Register,
                   a: Register,
                   b_reg: Option<Register>,
                   b_mem: Option<MemoryOperand>|
     -> Result<()> {
        match (imm8, b_reg, b_mem) {
            (None, Some(r), None) => emit!(buf, cur_rip, op128, d, a, r),
            (None, None, Some(m)) => emit!(buf, cur_rip, op128, d, a, m),
            (Some(i), Some(r), None) => emit!(buf, cur_rip, op128, d, a, r, i),
            (Some(i), None, Some(m)) => emit!(buf, cur_rip, op128, d, a, m, i),
            _ => unreachable!(),
        }
        Ok(())
    };

    if op2_mem {
        let hi = mem_from_ins(ins, 16, frame)?;
        let lo = mem_from_ins(ins, 0, frame)?;
        emit_op(buf, cur_rip, t1_x, t1_x, None, Some(hi))?;
        emit_op(
            buf,
            cur_rip,
            xmm_reg(dst_y),
            xmm_reg(src1_y),
            None,
            Some(lo),
        )?;
    } else if let Some(t2y) = t2_y {
        let t2_x = xmm_reg(t2y);
        let src2_y = ins.op2_register();
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vextractf128_xmmm128_ymm_imm8,
            t2_x,
            src2_y,
            1u32
        );
        emit_op(buf, cur_rip, t1_x, t1_x, Some(t2_x), None)?;
        emit_op(
            buf,
            cur_rip,
            xmm_reg(dst_y),
            xmm_reg(src1_y),
            Some(xmm_reg(src2_y)),
            None,
        )?;
    } else {
        emit_op(buf, cur_rip, t1_x, t1_x, Some(t1_x), None)?;
        emit_op(
            buf,
            cur_rip,
            xmm_reg(dst_y),
            xmm_reg(src1_y),
            Some(xmm_reg(src1_y)),
            None,
        )?;
    }

    emit!(
        buf,
        cur_rip,
        Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
        dst_y,
        dst_y,
        t1_x,
        1u32
    );
    if let Some(t2y) = t2_y {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            t2y,
            mem_base_disp(Register::RSP, 32)
        );
    }
    emit!(
        buf,
        cur_rip,
        Code::VEX_Vmovups_ymm_ymmm256,
        t1_y,
        mem_base_disp(Register::RSP, 0)
    );
    emit_lea_rsp(buf, cur_rip, frame)?;
    Ok(())
}

fn emit_var_shift(buf: &mut Vec<u8>, cur_rip: &mut u64, ins: &Instruction) -> Result<()> {
    let m = ins.mnemonic();
    let dst = ins.op0_register();
    let src1 = ins.op1_register();
    let is_ymm = dst.is_ymm();
    let is_64 = matches!(m, Mnemonic::Vpsllvq | Mnemonic::Vpsrlvq);
    let lanes: i64 = match (is_ymm, is_64) {
        (false, false) => 4,
        (true, false) => 8,
        (false, true) => 2,
        (true, true) => 4,
    };
    let elem_bytes: i64 = if is_64 { 8 } else { 4 };

    let mut forbidden = ins_forbidden_regs(ins);
    forbidden.push(Register::RCX);
    let r_val = pick_gpr(&forbidden);
    forbidden.push(r_val);
    let r_zero = pick_gpr(&forbidden);

    // [rsp+0..32]=src1, [rsp+32..64]=cnt, [rsp+64..96]=out, [rsp+96]=rcx, [rsp+104]=r_val, [rsp+112]=r_zero
    emit0(buf, cur_rip, Code::Pushfq)?;
    let frame = 120i64;
    emit_lea_rsp(buf, cur_rip, -frame)?;
    let sp_off = frame + 8;

    emit!(
        buf,
        cur_rip,
        Code::Mov_rm64_r64,
        mem_base_disp(Register::RSP, 96),
        Register::RCX
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_rm64_r64,
        mem_base_disp(Register::RSP, 104),
        r_val
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_rm64_r64,
        mem_base_disp(Register::RSP, 112),
        r_zero
    );

    let mov_store = if is_ymm {
        Code::VEX_Vmovups_ymmm256_ymm
    } else {
        Code::VEX_Vmovups_xmmm128_xmm
    };
    let mov_load = if is_ymm {
        Code::VEX_Vmovups_ymm_ymmm256
    } else {
        Code::VEX_Vmovups_xmm_xmmm128
    };

    emit!(
        buf,
        cur_rip,
        mov_store,
        mem_base_disp(Register::RSP, 0),
        src1
    );
    if ins.op2_kind() == OpKind::Memory {
        let mem = mem_from_ins(ins, 0, sp_off)?;
        emit!(buf, cur_rip, mov_load, dst, mem);
        emit!(
            buf,
            cur_rip,
            mov_store,
            mem_base_disp(Register::RSP, 32),
            dst
        );
    } else {
        emit!(
            buf,
            cur_rip,
            mov_store,
            mem_base_disp(Register::RSP, 32),
            ins.op2_register()
        );
    }

    if m != Mnemonic::Vpsravd {
        emit!(
            buf,
            cur_rip,
            Code::Xor_r32_rm32,
            gpr32(r_zero),
            gpr32(r_zero)
        );
    } else {
        emit!(buf, cur_rip, Code::Mov_r32_imm32, gpr32(r_zero), 31u32);
    }

    for k in 0..lanes {
        if is_64 {
            emit!(
                buf,
                cur_rip,
                Code::Mov_r64_rm64,
                r_val,
                mem_base_disp(Register::RSP, k * elem_bytes)
            );
            emit!(
                buf,
                cur_rip,
                Code::Mov_r64_rm64,
                Register::RCX,
                mem_base_disp(Register::RSP, 32 + k * elem_bytes)
            );
            let scode = match m {
                Mnemonic::Vpsllvq => Code::Shl_rm64_CL,
                Mnemonic::Vpsrlvq => Code::Shr_rm64_CL,
                _ => unreachable!(),
            };
            emit!(buf, cur_rip, scode, r_val, Register::CL);
            emit!(buf, cur_rip, Code::Cmp_rm64_imm8, Register::RCX, 64i32);
            emit!(buf, cur_rip, Code::Cmovae_r64_rm64, r_val, r_zero);
            emit!(
                buf,
                cur_rip,
                Code::Mov_rm64_r64,
                mem_base_disp(Register::RSP, 64 + k * elem_bytes),
                r_val
            );
        } else {
            let v32 = gpr32(r_val);
            emit!(
                buf,
                cur_rip,
                Code::Mov_r32_rm32,
                v32,
                mem_base_disp(Register::RSP, k * elem_bytes)
            );
            emit!(
                buf,
                cur_rip,
                Code::Mov_r32_rm32,
                Register::ECX,
                mem_base_disp(Register::RSP, 32 + k * elem_bytes)
            );
            if m == Mnemonic::Vpsravd {
                // Clamp shift count cleanly to `min(ecx, 31)`: if `ecx >= 32`, use `31`.
                emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 32i32);
                emit!(
                    buf,
                    cur_rip,
                    Code::Cmovae_r32_rm32,
                    Register::ECX,
                    gpr32(r_zero)
                );
                emit!(buf, cur_rip, Code::Sar_rm32_CL, v32, Register::CL);
            } else {
                let scode = match m {
                    Mnemonic::Vpsllvd => Code::Shl_rm32_CL,
                    Mnemonic::Vpsrlvd => Code::Shr_rm32_CL,
                    _ => unreachable!(),
                };
                emit!(buf, cur_rip, scode, v32, Register::CL);
                emit!(buf, cur_rip, Code::Cmp_rm32_imm8, Register::ECX, 32i32);
                emit!(buf, cur_rip, Code::Cmovae_r32_rm32, v32, gpr32(r_zero));
            }
            emit!(
                buf,
                cur_rip,
                Code::Mov_rm32_r32,
                mem_base_disp(Register::RSP, 64 + k * elem_bytes),
                v32
            );
        }
    }

    emit!(
        buf,
        cur_rip,
        mov_load,
        dst,
        mem_base_disp(Register::RSP, 64)
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_r64_rm64,
        r_zero,
        mem_base_disp(Register::RSP, 112)
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_r64_rm64,
        r_val,
        mem_base_disp(Register::RSP, 104)
    );
    emit!(
        buf,
        cur_rip,
        Code::Mov_r64_rm64,
        Register::RCX,
        mem_base_disp(Register::RSP, 96)
    );
    emit_lea_rsp(buf, cur_rip, frame)?;
    emit0(buf, cur_rip, Code::Popfq)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Capability queries and the single entry point used by the planner
// ---------------------------------------------------------------------------

/// True when `ins` is an AVX2 or F16C instruction. Those are the only
/// instructions this crate lowers; AVX1/SSE/legacy instructions stay as-is.
pub(crate) fn needs_lowering(ins: &Instruction) -> bool {
    ins.cpuid_features()
        .iter()
        .any(|f| matches!(f, CpuidFeature::AVX2 | CpuidFeature::F16C))
}

/// True when `ins` has a complete lowering to AVX1/SSE/GPR code.
pub(crate) fn can_lower(ins: &Instruction) -> bool {
    if try_in_place_avx1(ins).is_some() {
        return true;
    }
    if !matches!(
        ins.segment_prefix(),
        Register::None | Register::DS | Register::SS | Register::CS | Register::ES
    ) {
        return false;
    }
    if is_gather(ins) {
        return can_lower_gather(ins);
    }
    if ins.is_vsib() {
        return false;
    }
    is_f16c(ins) || is_broadcast(ins) || is_avx2_int_or_permute(ins)
}

/// Emit the lowering of one unsupported instruction at `*cur_rip`.
pub(crate) fn emit_translation(
    buf: &mut Vec<u8>,
    cur_rip: &mut u64,
    ins: &Instruction,
) -> Result<()> {
    if let Some(replacement) = try_in_place_avx1(ins) {
        return encode_into(buf, cur_rip, &replacement);
    }
    if is_f16c(ins) {
        emit_f16c(buf, cur_rip, ins)
    } else if is_gather(ins) {
        emit_gather(buf, cur_rip, ins)
    } else if is_broadcast(ins) {
        emit_broadcast(buf, cur_rip, ins)
    } else if is_avx2_int_or_permute(ins) {
        emit_avx2_int(buf, cur_rip, ins)
    } else {
        bail!("no lowering for {:?} at {:#x}", ins.mnemonic(), ins.ip())
    }
}

/// Re-encode an already-supported instruction at a new address. iced-x86
/// updates RIP-relative memory operands to keep the same absolute target.
pub(crate) fn emit_relocated(
    buf: &mut Vec<u8>,
    cur_rip: &mut u64,
    ins: &Instruction,
) -> Result<()> {
    encode_into(buf, cur_rip, ins)
}

/// Returns the in-place AVX1 replacement padded with NOPs to the original
/// length, or `None` if the instruction has no exact same-or-shorter form.
/// The first decoded instruction is checked to need no further lowering.
pub(crate) fn encode_in_place(ins: &Instruction) -> Option<Vec<u8>> {
    let replacement = try_in_place_avx1(ins)?;
    let mut enc = Encoder::new(64);
    let len = enc.encode(&replacement, ins.ip()).ok()?;
    if len > ins.len() as usize {
        return None;
    }
    let mut out = enc.take_buffer();
    out.resize(ins.len() as usize, 0x90);
    let mut dec = Decoder::with_ip(64, &out, ins.ip(), DecoderOptions::NONE);
    let check = dec.decode();
    if check.is_invalid() || needs_lowering(&check) || check.len() as usize != len {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod coverage_tests {
    use super::*;

    /// Every operand form of an AVX2/F16C mnemonic shares one dispatch path.
    /// This test guards against a new iced-x86 table form being missed when
    /// the crate is updated.
    #[test]
    fn every_avx2_and_f16c_mnemonic_has_a_lowering_path() {
        let mut checked = 0usize;
        for code in Code::values() {
            if !code
                .cpuid_features()
                .iter()
                .any(|f| matches!(f, CpuidFeature::AVX2 | CpuidFeature::F16C))
            {
                continue;
            }
            let mut ins = Instruction::default();
            ins.set_code(code);
            let m = ins.mnemonic();
            let in_place_only = matches!(
                m,
                Mnemonic::Vextracti128
                    | Mnemonic::Vinserti128
                    | Mnemonic::Vperm2i128
                    | Mnemonic::Vbroadcasti128
                    | Mnemonic::Vpmaskmovd
                    | Mnemonic::Vpmaskmovq
                    | Mnemonic::Vpblendd
                    | Mnemonic::Vpxor
                    | Mnemonic::Vpor
                    | Mnemonic::Vpand
                    | Mnemonic::Vpandn
            );
            let covered = in_place_only
                || is_f16c(&ins)
                || is_broadcast(&ins)
                || is_avx2_int_or_permute(&ins)
                || gather_elem_index_bytes(m).is_some();
            assert!(covered, "no lowering dispatch for {code:?} ({m:?})");
            checked += 1;
        }
        // 176 encoded forms across 140 unique mnemonics in iced-x86 1.22.
        assert_eq!(checked, 176, "iced-x86 AVX2/F16C table changed");
    }
}

// ---------------------------------------------------------------------------
// AVX2 gather (VSIB) lowering
// ---------------------------------------------------------------------------

const GATHER_FRAME: i64 = 112;
/// Bytes between the caller's RSP and the frame's RSP: pushfq + 3 GPR pushes + 112.
const GATHER_STACK_SHIFT: i64 = 144;
const GATHER_IDX: i64 = 0;
const GATHER_MASK: i64 = 32;
const GATHER_OUT: i64 = 64;
const GATHER_BASE: i64 = 96;

/// Returns `(data element bytes, index element bytes)` for an AVX2 gather.
fn gather_elem_index_bytes(m: Mnemonic) -> Option<(i64, i64)> {
    Some(match m {
        Mnemonic::Vgatherdps | Mnemonic::Vpgatherdd => (4, 4),
        Mnemonic::Vgatherdpd | Mnemonic::Vpgatherdq => (8, 4),
        Mnemonic::Vgatherqps | Mnemonic::Vpgatherqd => (4, 8),
        Mnemonic::Vgatherqpd | Mnemonic::Vpgatherqq => (8, 8),
        _ => return None,
    })
}

fn is_gather(ins: &Instruction) -> bool {
    ins.is_vsib() && gather_elem_index_bytes(ins.mnemonic()).is_some()
}

fn can_lower_gather(ins: &Instruction) -> bool {
    if !is_gather(ins) {
        return false;
    }
    if ins.op0_kind() != OpKind::Register
        || ins.op1_kind() != OpKind::Memory
        || ins.op2_kind() != OpKind::Register
    {
        return false;
    }
    let dst = ins.op0_register();
    let mask = ins.op2_register();
    let index = ins.memory_index();
    if !(dst.is_xmm() || dst.is_ymm())
        || !(mask.is_xmm() || mask.is_ymm())
        || !(index.is_xmm() || index.is_ymm())
    {
        return false;
    }
    // The mask has the same vector width as the destination.
    if mask.is_ymm() != dst.is_ymm() {
        return false;
    }
    let base = ins.memory_base();
    if base != Register::None && !base.is_gpr64() {
        return false;
    }
    if ins.is_ip_rel_memory_operand() {
        return false;
    }
    matches!(ins.memory_index_scale(), 1 | 2 | 4 | 8)
}

/// Scalar fallback for VGATHER*: each selected lane is loaded one at a time
/// from `base + index*scale + disp`; unselected lanes become zero. All GPRs
/// and RFLAGS are preserved, and the mask register is cleared at the end.
///
/// Normal page faults from selected lanes are reported by the load itself.
/// If a caller resumes after such a fault, partially completed lanes live in
/// the scratch frame rather than in the destination register.
fn emit_gather(buf: &mut Vec<u8>, cur_rip: &mut u64, ins: &Instruction) -> Result<()> {
    let (elem_bytes, index_bytes) =
        gather_elem_index_bytes(ins.mnemonic()).context("not a gather mnemonic")?;
    let dst = ins.op0_register();
    let mask = ins.op2_register();
    let index = ins.memory_index();
    let dst_ymm = dst.is_ymm();
    let index_ymm = index.is_ymm();
    let dst_width = if dst_ymm { 32 } else { 16 };
    let index_width = if index_ymm { 32 } else { 16 };
    // For DPD/DQ XMM, the index has 4 dwords but the destination holds only
    // two qwords; use the destination capacity. For QPS/QD, the destination
    // holds four dwords but an XMM index supplies only two qwords; use the
    // index count. The minimum of both counts is exact for every form.
    let lanes = (index_width / index_bytes).min(dst_width / elem_bytes) as i64;

    emit0(buf, cur_rip, Code::Pushfq)?;
    for reg in [Register::RAX, Register::RCX, Register::RDX] {
        emit!(buf, cur_rip, Code::Push_r64, reg);
    }
    emit_lea_rsp(buf, cur_rip, -GATHER_FRAME)?;

    // Spill the index and mask vectors before using any scratch state.
    if index_ymm {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, GATHER_IDX),
            ymm_reg(index)
        );
    } else {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_xmmm128_xmm,
            mem_base_disp(Register::RSP, GATHER_IDX),
            xmm_reg(index)
        );
    }
    if dst_ymm {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymmm256_ymm,
            mem_base_disp(Register::RSP, GATHER_MASK),
            ymm_reg(mask)
        );
    } else {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_xmmm128_xmm,
            mem_base_disp(Register::RSP, GATHER_MASK),
            xmm_reg(mask)
        );
    }

    // Clear the 32-byte output buffer so unselected lanes are zero.
    for k in 0..4i64 {
        emit!(
            buf,
            cur_rip,
            Code::Mov_rm64_imm32,
            mem_base_disp(Register::RSP, GATHER_OUT + k * 8),
            0i32
        );
    }

    // Compute the base address once, relative to the caller's stack pointer.
    let base = ins.memory_base();
    let orig_disp = (ins.memory_displacement64() as i32) as i64;
    if base == Register::None {
        emit!(
            buf,
            cur_rip,
            Code::Mov_r64_imm64,
            Register::RAX,
            orig_disp as u64
        );
    } else {
        let disp = if base == Register::RSP {
            orig_disp
                .checked_add(GATHER_STACK_SHIFT)
                .filter(|d| i32::try_from(*d).is_ok())
                .context("gather displacement overflows i32")?
        } else {
            orig_disp
        };
        emit!(
            buf,
            cur_rip,
            Code::Lea_r64_m,
            Register::RAX,
            mem_base_disp(base, disp)
        );
    }
    emit!(
        buf,
        cur_rip,
        Code::Mov_rm64_r64,
        mem_base_disp(Register::RSP, GATHER_BASE),
        Register::RAX
    );

    let shift = match ins.memory_index_scale() {
        1 => 0u32,
        2 => 1,
        4 => 2,
        8 => 3,
        other => bail!("unsupported gather scale {other}"),
    };

    for k in 0..lanes {
        // Sign bit of the mask element decides whether this lane loads.
        let mask_mem = mem_base_disp(Register::RSP, GATHER_MASK + k * elem_bytes);
        if elem_bytes == 4 {
            emit!(buf, cur_rip, Code::Mov_r32_rm32, Register::EDX, mask_mem);
            emit!(
                buf,
                cur_rip,
                Code::Test_rm32_r32,
                Register::EDX,
                Register::EDX
            );
        } else {
            emit!(buf, cur_rip, Code::Mov_r64_rm64, Register::RDX, mask_mem);
            emit!(
                buf,
                cur_rip,
                Code::Test_rm64_r64,
                Register::RDX,
                Register::RDX
            );
        }
        let skip = emit_jcc_placeholder(buf, cur_rip, Code::Jns_rel32_64)?;

        emit!(
            buf,
            cur_rip,
            Code::Mov_r64_rm64,
            Register::RAX,
            mem_base_disp(Register::RSP, GATHER_BASE)
        );
        let idx_mem = mem_base_disp(Register::RSP, GATHER_IDX + k * index_bytes);
        if index_bytes == 4 {
            emit!(buf, cur_rip, Code::Movsxd_r64_rm32, Register::RCX, idx_mem);
        } else {
            emit!(buf, cur_rip, Code::Mov_r64_rm64, Register::RCX, idx_mem);
        }
        if shift != 0 {
            emit!(buf, cur_rip, Code::Shl_rm64_imm8, Register::RCX, shift);
        }
        emit!(
            buf,
            cur_rip,
            Code::Add_r64_rm64,
            Register::RAX,
            Register::RCX
        );

        let out_mem = mem_base_disp(Register::RSP, GATHER_OUT + k * elem_bytes);
        if elem_bytes == 4 {
            emit!(
                buf,
                cur_rip,
                Code::Mov_r32_rm32,
                Register::EDX,
                mem_base_disp(Register::RAX, 0)
            );
            emit!(buf, cur_rip, Code::Mov_rm32_r32, out_mem, Register::EDX);
        } else {
            emit!(
                buf,
                cur_rip,
                Code::Mov_r64_rm64,
                Register::RDX,
                mem_base_disp(Register::RAX, 0)
            );
            emit!(buf, cur_rip, Code::Mov_rm64_r64, out_mem, Register::RDX);
        }
        patch_rel32_here(buf, *cur_rip, skip)?;
    }

    // Commit the merged lanes and clear the mask vector.
    if dst_ymm {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_ymm_ymmm256,
            ymm_reg(dst),
            mem_base_disp(Register::RSP, GATHER_OUT)
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vxorps_ymm_ymm_ymmm256,
            ymm_reg(mask),
            ymm_reg(mask),
            ymm_reg(mask)
        );
    } else {
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vmovups_xmm_xmmm128,
            xmm_reg(dst),
            mem_base_disp(Register::RSP, GATHER_OUT)
        );
        emit!(
            buf,
            cur_rip,
            Code::VEX_Vxorps_xmm_xmm_xmmm128,
            xmm_reg(mask),
            xmm_reg(mask),
            xmm_reg(mask)
        );
    }

    emit_lea_rsp(buf, cur_rip, GATHER_FRAME)?;
    for reg in [Register::RDX, Register::RCX, Register::RAX] {
        emit!(buf, cur_rip, Code::Pop_r64, reg);
    }
    emit0(buf, cur_rip, Code::Popfq)?;
    Ok(())
}
