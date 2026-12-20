//! Translation-layer tests that run on every host architecture.

use avx2_f16c_translator::{
    audit_code, translate_code, translate_instruction, TranslateError, TranslateOptions,
};
use iced_x86::{
    Code, CpuidFeature, Decoder, DecoderOptions, Encoder, Instruction, MemoryOperand, Register,
};

const BASE: u64 = 0x1000_0000;

struct Asm {
    buf: Vec<u8>,
    rip: u64,
}

impl Asm {
    fn new(base: u64) -> Self {
        Self {
            buf: Vec::new(),
            rip: base,
        }
    }

    fn emit(&mut self, ins: Instruction) -> &mut Self {
        let mut enc = Encoder::new(64);
        let len = enc
            .encode(&ins, self.rip)
            .unwrap_or_else(|e| panic!("encode {:?}: {e:?}", ins.code()));
        let bytes = enc.take_buffer();
        assert_eq!(len, bytes.len());
        self.buf.extend_from_slice(&bytes);
        self.rip += len as u64;
        self
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

fn mem(base: Register) -> MemoryOperand {
    MemoryOperand::new(base, Register::None, 1, 0, 0, false, Register::None)
}

fn needs_lowering(ins: &Instruction) -> bool {
    ins.cpuid_features()
        .iter()
        .any(|f| matches!(f, CpuidFeature::AVX2 | CpuidFeature::F16C))
}

fn decode_one(bytes: &[u8], ip: u64) -> Instruction {
    let mut dec = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let ins = dec.decode();
    assert!(!ins.is_invalid(), "invalid instruction at {ip:#x}");
    ins
}

fn assert_no_lowering_linear(bytes: &[u8], base: u64) {
    let mut dec = Decoder::with_ip(64, bytes, base, DecoderOptions::NONE);
    while dec.can_decode() {
        let ins = dec.decode();
        assert!(!ins.is_invalid(), "invalid output at {:#x}", ins.ip());
        assert!(
            !needs_lowering(&ins),
            "output still contains {:?} at {:#x}",
            ins.mnemonic(),
            ins.ip()
        );
    }
}

#[test]
fn short_vpaddd_is_forward_fused_with_a_supported_neighbor() {
    let mut a = Asm::new(BASE);
    a.emit(
        Instruction::with3(
            Code::VEX_Vpaddd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymmm256_ymm,
            mem(Register::RCX),
            Register::YMM0,
        )
        .unwrap(),
    )
    .emit(Instruction::with(Code::Retnq));
    let code = a.finish();
    assert_eq!(
        code[..4],
        [0xC5, 0xFD, 0xFE, 0xC1],
        "vpaddd encoding changed"
    );

    let result = translate_code(&code, &TranslateOptions::new(BASE)).unwrap();
    assert_eq!(result.stats.unsupported, 1);
    assert_eq!(result.stats.in_place, 0);
    assert_eq!(result.stats.trampolines, 1);
    assert_eq!(result.stats.fused_forward, 1);
    assert_eq!(result.stats.fused_backward, 0);
    assert!(result.stats.slab_bytes > 0);
    assert_eq!(result.slab_offset, 16);

    // The original vpaddd has become a near jump to the first trampoline.
    let patch = decode_one(&result.bytes, BASE);
    assert_eq!(patch.code(), Code::Jmp_rel32_64);
    assert_eq!(patch.near_branch_target(), result.slab_address());
    assert!(result.bytes[5..8].iter().all(|&b| b == 0x90));
    assert_eq!(result.bytes[8], 0xC3, "ret must stay at offset 8");

    assert_no_lowering_linear(&result.bytes, BASE);
}

#[test]
fn vpand_uses_an_in_place_avx1_replacement() {
    let mut a = Asm::new(BASE);
    a.emit(
        Instruction::with3(
            Code::VEX_Vpand_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymmm256_ymm,
            mem(Register::RCX),
            Register::YMM0,
        )
        .unwrap(),
    )
    .emit(Instruction::with(Code::Retnq));
    let code = a.finish();

    let result = translate_code(&code, &TranslateOptions::new(BASE)).unwrap();
    assert_eq!(result.stats.unsupported, 1);
    assert_eq!(result.stats.in_place, 1);
    assert_eq!(result.stats.trampolines, 0);
    assert_eq!(result.stats.slab_bytes, 0);
    assert_eq!(result.bytes.len(), result.slab_offset);

    let first = decode_one(&result.bytes, BASE);
    assert_eq!(first.code(), Code::VEX_Vandps_ymm_ymm_ymmm256);
    assert_eq!(first.len(), 4);
    assert_no_lowering_linear(&result.bytes, BASE);
}

#[test]
fn short_instruction_before_ret_reclaims_in_place_neighbor_backward() {
    let mut a = Asm::new(BASE);
    a.emit(
        Instruction::with3(
            Code::VEX_Vpand_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(
        Instruction::with3(
            Code::VEX_Vpaddd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(Instruction::with(Code::Retnq));
    let code = a.finish();

    let result = translate_code(&code, &TranslateOptions::new(BASE)).unwrap();
    assert_eq!(result.stats.unsupported, 2);
    assert_eq!(result.stats.in_place, 0);
    assert_eq!(result.stats.trampolines, 1);
    assert_eq!(result.stats.fused_forward, 0);
    assert_eq!(result.stats.fused_backward, 1);
    assert_eq!(result.bytes[0], 0xE9);
    assert!(result.bytes[5..8].iter().all(|&b| b == 0x90));
    assert_eq!(result.bytes[8], 0xC3, "ret must stay at offset 8");
    let jmp = decode_one(&result.bytes, BASE);
    assert_eq!(jmp.near_branch_target(), result.slab_address());
    assert_no_lowering_linear(&result.bytes, BASE);
}

#[test]
fn a_branch_target_starts_a_forward_fused_window() {
    let mut a = Asm::new(BASE);
    let target = BASE + 6;
    a.emit(Instruction::with_branch(Code::Jmp_rel32_64, target).unwrap())
        .emit(Instruction::with(Code::Retnq))
        .emit(
            Instruction::with3(
                Code::VEX_Vpaddd_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM1,
            )
            .unwrap(),
        )
        .emit(
            Instruction::with2(
                Code::VEX_Vmovups_ymmm256_ymm,
                mem(Register::RCX),
                Register::YMM0,
            )
            .unwrap(),
        )
        .emit(Instruction::with(Code::Retnq));
    let code = a.finish();
    assert_eq!(code[..5], [0xE9, 0x01, 0x00, 0x00, 0x00]);

    let result = translate_code(&code, &TranslateOptions::new(BASE)).unwrap();
    assert_eq!(result.stats.trampolines, 1);
    assert_eq!(result.stats.fused_forward, 1);
    assert_eq!(result.stats.fused_backward, 0);

    // The jump still lands on base+6, which is now the trampoline entry jump.
    let first = decode_one(&result.bytes, BASE);
    assert_eq!(first.near_branch_target(), target);
    let at_target = decode_one(&result.bytes[6..], target);
    assert_eq!(at_target.code(), Code::Jmp_rel32_64);
    assert_eq!(at_target.near_branch_target(), result.slab_address());
    assert_no_lowering_linear(&result.bytes, BASE);
}

#[test]
fn rip_relative_neighbor_is_relocated_to_the_same_absolute_target() {
    let data_offset = 64usize;
    let data_ip = BASE + data_offset as u64;

    let mut a = Asm::new(BASE);
    a.emit(
        Instruction::with3(
            Code::VEX_Vpaddd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(
        Instruction::with2(
            Code::Mov_r32_rm32,
            Register::EAX,
            MemoryOperand::new(
                Register::RIP,
                Register::None,
                1,
                data_ip as i64,
                4,
                false,
                Register::None,
            ),
        )
        .unwrap(),
    )
    .emit(Instruction::with(Code::Retnq));
    let mut code = a.finish();
    assert!(code.len() < data_offset);
    code.resize(data_offset, 0x90);
    code.extend_from_slice(&0x1234_5678u32.to_le_bytes());

    let result = translate_code(&code, &TranslateOptions::new(BASE)).unwrap();
    assert_eq!(result.stats.trampolines, 1);
    assert_eq!(result.stats.fused_forward, 1);
    assert_eq!(
        &result.bytes[data_offset..data_offset + 4],
        &0x1234_5678u32.to_le_bytes()
    );

    // Follow the trampoline and find the relocated RIP-relative load.
    let mut cur = result.slab_address();
    let mut dec = Decoder::with_ip(
        64,
        &result.bytes[result.slab_offset..],
        cur,
        DecoderOptions::NONE,
    );
    let mut found = false;
    loop {
        let ins = dec.decode();
        assert!(!ins.is_invalid());
        if ins.code() == Code::Mov_r32_rm32 {
            assert_eq!(ins.ip_rel_memory_address(), data_ip);
            found = true;
        }
        if ins.code() == Code::Jmp_rel32_64 {
            assert_eq!(ins.near_branch_target(), BASE + 10);
            break;
        }
        cur = ins.next_ip();
        assert!(cur < result.slab_address() + 512);
    }
    assert!(found, "relocated RIP-relative load was not emitted");
}

#[test]
fn audit_classifies_in_place_trampoline_and_f16c() {
    let mut a = Asm::new(BASE);
    a.emit(
        Instruction::with3(
            Code::VEX_Vpand_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(
        Instruction::with3(
            Code::VEX_Vpaddd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(
        Instruction::with2(
            Code::VEX_Vcvtph2ps_ymm_xmmm128,
            Register::YMM0,
            mem(Register::RCX),
        )
        .unwrap(),
    )
    .emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymmm256_ymm,
            mem(Register::RDX),
            Register::YMM0,
        )
        .unwrap(),
    )
    .emit(Instruction::with(Code::Retnq));
    let code = a.finish();

    let audit = audit_code(&code, BASE).unwrap();
    assert_eq!(audit.unsupported, 3);
    assert_eq!(audit.lowerable, 3);
    assert_eq!(audit.unlowerable, 0);
    assert_eq!(audit.entries.len(), 3);
    assert_eq!(audit.entries[0].mnemonic, "vpand");
    assert!(audit.entries[0].in_place);
    assert_eq!(audit.entries[1].mnemonic, "vpaddd");
    assert!(!audit.entries[1].in_place);
    assert_eq!(audit.entries[2].mnemonic, "vcvtph2ps");
    assert!(!audit.entries[2].in_place);
    assert!(audit
        .entries
        .iter()
        .all(|e| e.lowerable && e.reason.is_none()));
}

#[test]
fn single_instruction_translation_and_passthrough() {
    let lowered = translate_instruction(&[0xC5, 0xFD, 0xFE, 0xC1], 0x1000, 0x2000).unwrap();
    assert!(lowered.lowered);
    assert_eq!(lowered.mnemonic, "vpaddd");
    assert_eq!(lowered.original, [0xC5, 0xFD, 0xFE, 0xC1]);
    assert!(!lowered.bytes.is_empty());
    assert_no_lowering_linear(&lowered.bytes, 0x2000);

    let in_place = translate_instruction(&[0xC5, 0xFD, 0xDB, 0xC1], 0x1000, 0x2000).unwrap();
    assert!(in_place.lowered);
    assert_eq!(in_place.bytes.len(), 4);
    assert_eq!(
        decode_one(&in_place.bytes, 0x2000).code(),
        Code::VEX_Vandps_ymm_ymm_ymmm256
    );

    let f16c = translate_instruction(&[0xC4, 0xE2, 0x7D, 0x13, 0x01], 0x1000, 0x2000).unwrap();
    assert!(f16c.lowered);
    assert_eq!(f16c.mnemonic, "vcvtph2ps");
    assert_no_lowering_linear(&f16c.bytes, 0x2000);

    let passthrough = translate_instruction(&[0x83, 0xC0, 0x01], 0x1000, 0x2000).unwrap();
    assert!(!passthrough.lowered);
    assert_eq!(passthrough.bytes, [0x83, 0xC0, 0x01]);

    assert_eq!(
        translate_instruction(&[], 0x1000, 0x2000),
        Err(TranslateError::InvalidInstruction {
            ip: 0x1000,
            offset: 0
        })
    );
}

#[test]
fn a_lone_short_instruction_before_ret_is_reported_as_unplaceable() {
    let mut a = Asm::new(BASE);
    a.emit(
        Instruction::with3(
            Code::VEX_Vpaddd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    )
    .emit(Instruction::with(Code::Retnq));
    let code = a.finish();
    let err = translate_code(&code, &TranslateOptions::new(BASE)).unwrap_err();
    let message = err.to_string();
    match err {
        TranslateError::Unplaceable {
            ip, mnemonic, len, ..
        } => {
            assert_eq!(ip, BASE);
            assert_eq!(mnemonic, "vpaddd");
            assert_eq!(len, 4);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(message.contains("shorter than 5 bytes"));
}

#[test]
fn empty_code_is_returned_empty() {
    let result = translate_code(&[], &TranslateOptions::new(BASE)).unwrap();
    assert!(result.bytes.is_empty());
    assert_eq!(result.slab_offset, 0);
    assert_eq!(result.stats, Default::default());
}
