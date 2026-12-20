//! Native execution tests for translated code.
//!
//! These run on x86-64 Linux and Windows. The JIT pages are writable and
//! executable. The host CPU may itself support AVX2/F16C; we still check that
//! the translated image contains no AVX2/F16C instructions and that its
//! results match scalar reference code.

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use avx2_f16c_translator::{translate_code, TranslateOptions};
use iced_x86::{
    Code, CpuidFeature, Decoder, DecoderOptions, Encoder, Instruction, MemoryOperand, Register,
};
use std::ptr;

#[cfg(target_os = "linux")]
mod os {
    use core::ffi::c_void;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    pub fn alloc(size: usize) -> *mut u8 {
        let p = unsafe { mmap(core::ptr::null_mut(), size, 7, 0x22, -1, 0) };
        assert!(p as isize != -1 && !p.is_null(), "mmap failed");
        p as *mut u8
    }

    pub fn free(p: *mut u8, size: usize) {
        let rc = unsafe { munmap(p as *mut c_void, size) };
        assert_eq!(rc, 0, "munmap failed");
    }

    pub fn flush_code(_p: *mut u8, _size: usize) {}
}

#[cfg(target_os = "windows")]
mod os {
    use core::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(
            addr: *mut c_void,
            size: usize,
            alloc_type: u32,
            protect: u32,
        ) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn FlushInstructionCache(
            process: *mut c_void,
            base_address: *const c_void,
            size: usize,
        ) -> i32;
    }

    pub fn alloc(size: usize) -> *mut u8 {
        let p = unsafe { VirtualAlloc(core::ptr::null_mut(), size, 0x3000, 0x40) };
        assert!(!p.is_null(), "VirtualAlloc failed");
        p as *mut u8
    }

    pub fn free(p: *mut u8, _size: usize) {
        let rc = unsafe { VirtualFree(p as *mut c_void, 0, 0x8000) };
        assert_ne!(rc, 0, "VirtualFree failed");
    }

    pub fn flush_code(p: *mut u8, size: usize) {
        let ok = unsafe { FlushInstructionCache(GetCurrentProcess(), p as *const c_void, size) };
        assert_ne!(ok, 0, "FlushInstructionCache failed");
    }
}

#[cfg(target_os = "windows")]
const ARG: Register = Register::RCX;
#[cfg(target_os = "linux")]
const ARG: Register = Register::RDI;

const PAGE_SIZE: usize = 64 * 1024;

struct ExecMem {
    ptr: *mut u8,
    base: u64,
}

impl ExecMem {
    fn new() -> Self {
        let ptr = os::alloc(PAGE_SIZE);
        Self {
            ptr,
            base: ptr as u64,
        }
    }

    fn base(&self) -> u64 {
        self.base
    }

    fn install(&self, bytes: &[u8]) {
        assert!(bytes.len() <= PAGE_SIZE, "translated image is too large");
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len());
        }
        os::flush_code(self.ptr, bytes.len());
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        os::free(self.ptr, PAGE_SIZE);
    }
}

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

    fn raw(&mut self, bytes: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(bytes);
        self.rip += bytes.len() as u64;
        self
    }

    fn nop(&mut self) -> &mut Self {
        self.raw(&[0x90])
    }
}

fn mem(base: Register, disp: i64) -> MemoryOperand {
    // A disp8 of zero is always a valid encoding, including for RBP/R13 bases.
    let displ_size = if i8::try_from(disp).is_ok() { 1 } else { 8 };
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

fn assert_no_lowering(bytes: &[u8], base: u64) {
    let mut dec = Decoder::with_ip(64, bytes, base, DecoderOptions::NONE);
    while dec.can_decode() {
        let ins = dec.decode();
        assert!(!ins.is_invalid(), "invalid output at {:#x}", ins.ip());
        let bad = ins
            .cpuid_features()
            .iter()
            .any(|f| matches!(f, CpuidFeature::AVX2 | CpuidFeature::F16C));
        assert!(
            !bad,
            "translated image still has {:?} at {:#x}",
            ins.mnemonic(),
            ins.ip()
        );
    }
}

fn run_jit<R>(
    mem: &ExecMem,
    orig: &[u8],
    call: impl FnOnce(u64) -> R,
) -> (R, avx2_f16c_translator::Translation) {
    let result = translate_code(orig, &TranslateOptions::new(mem.base())).unwrap();
    assert_no_lowering(&result.bytes, mem.base());
    mem.install(&result.bytes);
    let out = call(mem.base());
    (out, result)
}

#[repr(C)]
struct CoreArgs {
    a: *const u32,
    b: *const u32,
    neg: *const i32,
    neg_all: *const u32,
    out_add: *mut u32,
    out_abs: *mut i32,
    out_avg: *mut u8,
    bytes4: *const i8,
    out_ext: *mut i64,
    out_movmsk: *mut u32,
    out_perm: *mut u32,
    perm_idx: *const u32,
    var_cnt: *const u32,
    out_var: *mut u32,
    out_var2: *mut u32,
    out_and: *mut u32,
    out_shl: *mut u32,
    out_permd: *mut u32,
    shift_cnt: *const u64,
}

#[test]
fn jit_avx2_integer_permute_and_varshift_ops() {
    let a = [10u32, 20, 30, 40, 50, 60, 70, 80];
    let b = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let neg = [-1i32, 2, -3, 4, -5, 6, -7, i32::MIN];
    let neg_all = [u32::MAX; 8];
    let perm_idx = [7u32, 6, 5, 4, 3, 2, 1, 0];
    let var_cnt = [1u32, 2, 3, 4, 31, 32, 0, 100];
    let bytes4 = [-1i8, 2, -128, 127];
    let mut out_add = [0u32; 8];
    let mut out_abs = [0i32; 8];
    let mut out_avg = [0u8; 32];
    let mut out_ext = [0i64; 4];
    let mut out_movmsk = 0u32;
    let mut out_perm = [0u32; 8];
    let mut out_var = [0u32; 8];
    let mut out_var2 = [0u32; 8];
    let mut out_and = [0u32; 8];
    let mut out_shl = [0u32; 8];
    let mut out_permd = [0u32; 8];
    let shift_cnt = [2u64, 99];

    let mut args = CoreArgs {
        a: a.as_ptr(),
        b: b.as_ptr(),
        neg: neg.as_ptr(),
        neg_all: neg_all.as_ptr(),
        out_add: out_add.as_mut_ptr(),
        out_abs: out_abs.as_mut_ptr(),
        out_avg: out_avg.as_mut_ptr(),
        bytes4: bytes4.as_ptr(),
        out_ext: out_ext.as_mut_ptr(),
        out_movmsk: &mut out_movmsk,
        out_perm: out_perm.as_mut_ptr(),
        perm_idx: perm_idx.as_ptr(),
        var_cnt: var_cnt.as_ptr(),
        out_var: out_var.as_mut_ptr(),
        out_var2: out_var2.as_mut_ptr(),
        out_and: out_and.as_mut_ptr(),
        out_shl: out_shl.as_mut_ptr(),
        out_permd: out_permd.as_mut_ptr(),
        shift_cnt: shift_cnt.as_ptr(),
    };

    let exec_mem = ExecMem::new();
    let mut asm = Asm::new(exec_mem.base());

    let ld = |asm: &mut Asm, reg: Register, off: i64| {
        asm.emit(Instruction::with2(Code::Mov_r64_rm64, reg, mem(ARG, off)).unwrap());
    };
    let load_ymm = |asm: &mut Asm, reg: Register, ptr: Register| {
        asm.emit(Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, reg, mem(ptr, 0)).unwrap());
    };
    let store_ymm = |asm: &mut Asm, ptr: Register, reg: Register| {
        asm.emit(Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, mem(ptr, 0), reg).unwrap());
    };

    // ymm0 = a, ymm1 = b, then a short 4-byte vpaddd followed by a load.
    ld(&mut asm, Register::R8, 0);
    ld(&mut asm, Register::R9, 8);
    load_ymm(&mut asm, Register::YMM0, Register::R8);
    load_ymm(&mut asm, Register::YMM1, Register::R9);
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpaddd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 32);
    store_ymm(&mut asm, Register::R10, Register::YMM0);

    // vpabsd on mixed-sign values.
    ld(&mut asm, Register::R8, 16);
    load_ymm(&mut asm, Register::YMM1, Register::R8);
    asm.emit(
        Instruction::with2(Code::VEX_Vpabsd_ymm_ymmm256, Register::YMM2, Register::YMM1).unwrap(),
    );
    ld(&mut asm, Register::R10, 40);
    store_ymm(&mut asm, Register::R10, Register::YMM2);

    // vpavgb on a and b viewed as bytes.
    ld(&mut asm, Register::R8, 0);
    load_ymm(&mut asm, Register::YMM0, Register::R8);
    ld(&mut asm, Register::R9, 8);
    load_ymm(&mut asm, Register::YMM1, Register::R9);
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpavgb_ymm_ymm_ymmm256,
            Register::YMM2,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 48);
    store_ymm(&mut asm, Register::R10, Register::YMM2);

    // vpand uses an in-place vandps lowering.
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpand_ymm_ymm_ymmm256,
            Register::YMM2,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 120);
    store_ymm(&mut asm, Register::R10, Register::YMM2);

    // Sign-extend four bytes to four qwords, then extract the byte sign mask.
    ld(&mut asm, Register::R8, 56);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vpmovsxbq_ymm_xmmm32,
            Register::YMM0,
            mem(Register::R8, 0),
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 64);
    store_ymm(&mut asm, Register::R10, Register::YMM0);
    asm.emit(
        Instruction::with2(Code::VEX_Vpmovmskb_r32_ymm, Register::R10D, Register::YMM0).unwrap(),
    );
    ld(&mut asm, Register::R8, 72);
    asm.emit(Instruction::with2(Code::Mov_rm32_r32, mem(Register::R8, 0), Register::R10D).unwrap());

    // vpermq qwords by immediate 0x1E, then vpermd by vector index.
    ld(&mut asm, Register::R8, 0);
    ld(&mut asm, Register::R10, 80);
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpermq_ymm_ymmm256_imm8,
            Register::YMM0,
            mem(Register::R8, 0),
            0x1Eu32,
        )
        .unwrap(),
    );
    store_ymm(&mut asm, Register::R10, Register::YMM0);

    ld(&mut asm, Register::R8, 88);
    load_ymm(&mut asm, Register::YMM3, Register::R8);
    ld(&mut asm, Register::R9, 0);
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpermd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM3,
            mem(Register::R9, 0),
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 136);
    store_ymm(&mut asm, Register::R10, Register::YMM0);

    // Variable shifts: vpsllvd, vpsravd, and vpslld with an XMM count.
    ld(&mut asm, Register::R8, 96);
    load_ymm(&mut asm, Register::YMM4, Register::R8);
    ld(&mut asm, Register::R9, 8);
    load_ymm(&mut asm, Register::YMM0, Register::R9);
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpsllvd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM4,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 104);
    store_ymm(&mut asm, Register::R10, Register::YMM0);

    ld(&mut asm, Register::R9, 24);
    load_ymm(&mut asm, Register::YMM0, Register::R9);
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpsravd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM4,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 112);
    store_ymm(&mut asm, Register::R10, Register::YMM0);

    ld(&mut asm, Register::R9, 8);
    load_ymm(&mut asm, Register::YMM0, Register::R9);
    ld(&mut asm, Register::R9, 144);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_xmm_xmmm128,
            Register::XMM5,
            mem(Register::R9, 0),
        )
        .unwrap(),
    );
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpslld_ymm_ymm_xmmm128,
            Register::YMM0,
            Register::YMM0,
            Register::XMM5,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 128);
    store_ymm(&mut asm, Register::R10, Register::YMM0);

    asm.emit(Instruction::with(Code::VEX_Vzeroupper));
    asm.emit(Instruction::with(Code::Retnq));

    let (_, result) = run_jit(&exec_mem, &asm.buf, |entry| unsafe {
        let f: extern "C" fn(*mut CoreArgs) = std::mem::transmute(entry);
        f(&mut args);
    });

    assert_eq!(out_add, [11, 22, 33, 44, 55, 66, 77, 88]);
    assert_eq!(out_abs, [1, 2, 3, 4, 5, 6, 7, i32::MIN]);
    let expected_avg: [u8; 32] = a
        .iter()
        .zip(b.iter())
        .flat_map(|(&x, &y)| {
            let xb = x.to_le_bytes();
            let yb = y.to_le_bytes();
            core::array::from_fn::<u8, 4, _>(|i| {
                ((u16::from(xb[i]) + u16::from(yb[i]) + 1) / 2) as u8
            })
        })
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert_eq!(out_avg, expected_avg);
    assert_eq!(out_and, [0, 0, 2, 0, 0, 4, 6, 0]);
    assert_eq!(out_ext, [-1, 2, -128, 127]);
    assert_eq!(out_movmsk, 0x00FF_00FF);
    assert_eq!(out_perm, [50, 60, 70, 80, 30, 40, 10, 20]);
    assert_eq!(out_permd, [80, 70, 60, 50, 40, 30, 20, 10]);
    assert_eq!(out_var, [1 << 1, 2 << 2, 3 << 3, 4 << 4, 5 << 31, 0, 7, 0]);
    assert_eq!(out_var2, [u32::MAX; 8]);
    assert_eq!(out_shl, [4, 8, 12, 16, 20, 24, 28, 32]);
    assert!(
        result.stats.fused_forward >= 1,
        "expected a forward-fused trampoline"
    );
    assert!(
        result.stats.in_place >= 1,
        "expected the vpand in-place lowering"
    );
}

#[repr(C)]
struct BackArgs {
    a: *const u32,
    b: *const u32,
    out: *mut u32,
}

#[test]
fn jit_short_avx2_before_branch_uses_backward_fusion() {
    let a = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let b = [10u32, 20, 30, 40, 50, 60, 70, 80];
    let mut out = [0u32; 8];
    let mut args = BackArgs {
        a: a.as_ptr(),
        b: b.as_ptr(),
        out: out.as_mut_ptr(),
    };

    let exec_mem = ExecMem::new();
    let mut asm = Asm::new(exec_mem.base());

    asm.emit(Instruction::with2(Code::Mov_r64_rm64, Register::R8, mem(ARG, 0)).unwrap());
    asm.emit(Instruction::with2(Code::Mov_r64_rm64, Register::R9, mem(ARG, 8)).unwrap());
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymm_ymmm256,
            Register::YMM1,
            mem(Register::R9, 0),
        )
        .unwrap(),
    );
    // This supported 5-byte load becomes the start of the backward-fused window.
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymm_ymmm256,
            Register::YMM0,
            mem(Register::R8, 0),
        )
        .unwrap(),
    );
    asm.emit(
        Instruction::with3(
            Code::VEX_Vpaddd_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM1,
        )
        .unwrap(),
    );
    // A branch cannot be part of a fused window, so the planner must fuse
    // backward with the load above.
    let label_ip = asm.rip + 5 + 2;
    asm.emit(Instruction::with_branch(Code::Jmp_rel32_64, label_ip).unwrap());
    asm.nop().nop();
    assert_eq!(asm.rip, label_ip);

    asm.emit(Instruction::with2(Code::Mov_r64_rm64, Register::R10, mem(ARG, 16)).unwrap());
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymmm256_ymm,
            mem(Register::R10, 0),
            Register::YMM0,
        )
        .unwrap(),
    );
    asm.emit(Instruction::with(Code::VEX_Vzeroupper));
    asm.emit(Instruction::with(Code::Retnq));

    let (_, result) = run_jit(&exec_mem, &asm.buf, |entry| unsafe {
        let f: extern "C" fn(*mut BackArgs) = std::mem::transmute(entry);
        f(&mut args);
    });

    assert_eq!(out, [11, 22, 33, 44, 55, 66, 77, 88]);
    assert_eq!(result.stats.fused_backward, 1);
    assert_eq!(result.stats.trampolines, 1);
}

// ---------------------------------------------------------------------------
// F16C reference conversion (bit-exact, same algorithm as the translator)
// ---------------------------------------------------------------------------

fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0x1f {
        if man == 0 {
            return sign | 0x7f80_0000;
        }
        return sign | 0x7fc0_0000 | (man << 13);
    }
    if exp == 0 {
        if man == 0 {
            return sign;
        }
        let p = 31 - man.leading_zeros();
        let frac = (man << (23 - p)) & 0x007f_ffff;
        return sign | ((p + 103) << 23) | frac;
    }
    sign | ((exp + 112) << 23) | (man << 13)
}

fn bump(negative: bool, lsb: u64, rem: u64, halfway: u64, rm: u8) -> bool {
    match rm {
        0 => rem > halfway || (rem == halfway && lsb == 1),
        1 => negative && rem != 0,
        2 => !negative && rem != 0,
        _ => false,
    }
}

fn tiny(sign: u16, rm: u8) -> u16 {
    let negative = sign != 0;
    match rm {
        1 if negative => sign | 1,
        2 if !negative => 1,
        _ => sign,
    }
}

fn overflow(sign: u16, rm: u8) -> u16 {
    let negative = sign != 0;
    match rm {
        0 => sign | 0x7c00,
        1 => {
            if negative {
                sign | 0x7c00
            } else {
                0x7bff
            }
        }
        2 => {
            if negative {
                sign | 0x7bff
            } else {
                0x7c00
            }
        }
        _ => sign | 0x7bff,
    }
}

fn f32_to_f16_bits(f: u32, rm: u8) -> u16 {
    let sign = ((f >> 16) & 0x8000) as u16;
    let negative = sign != 0;
    let exp = ((f >> 23) & 0xff) as i32;
    let man = f & 0x007f_ffff;
    if exp == 0xff {
        if man == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((man >> 13) as u16);
    }
    if exp == 0 {
        if man == 0 {
            return sign;
        }
        return tiny(sign, rm);
    }
    let e = exp - 112;
    if e >= 0x1f {
        return overflow(sign, rm);
    }
    if e >= 1 {
        let mut h = ((e as u32) << 10) | (man >> 13);
        let rem = (man & 0x1fff) as u64;
        if bump(negative, (h & 1) as u64, rem, 0x1000, rm) {
            h += 1;
        }
        return sign | h as u16;
    }
    let shift = 14 - e;
    if shift >= 40 {
        return tiny(sign, rm);
    }
    let sig = (man | 0x0080_0000) as u64;
    let mut q = sig >> shift;
    let rem = sig & ((1u64 << shift) - 1);
    if bump(negative, q & 1, rem, 1u64 << (shift - 1), rm) {
        q += 1;
    }
    sign | q as u16
}

#[repr(C)]
struct F16Args {
    half_in: *const u16,
    out_ps_ymm: *mut u32,
    out_ps_xmm: *mut u32,
    out_ps_reg: *mut u32,
    float_in: *const u32,
    out_ph_modes: [*mut u16; 4],
    out_ph_xmm: *mut u16,
    out_ph_reg: *mut u16,
}

fn build_f16c_code(base: u64) -> Vec<u8> {
    let mut asm = Asm::new(base);
    let ld = |asm: &mut Asm, reg: Register, off: i64| {
        asm.emit(Instruction::with2(Code::Mov_r64_rm64, reg, mem(ARG, off)).unwrap());
    };

    ld(&mut asm, Register::R8, 0);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vcvtph2ps_ymm_xmmm128,
            Register::YMM0,
            mem(Register::R8, 0),
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 8);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymmm256_ymm,
            mem(Register::R10, 0),
            Register::YMM0,
        )
        .unwrap(),
    );

    asm.emit(
        Instruction::with2(
            Code::VEX_Vcvtph2ps_xmm_xmmm64,
            Register::XMM1,
            mem(Register::R8, 0),
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 16);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_xmmm128_xmm,
            mem(Register::R10, 0),
            Register::XMM1,
        )
        .unwrap(),
    );

    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_xmm_xmmm128,
            Register::XMM2,
            mem(Register::R8, 0),
        )
        .unwrap(),
    );
    asm.emit(
        Instruction::with2(
            Code::VEX_Vcvtph2ps_ymm_xmmm128,
            Register::YMM2,
            Register::XMM2,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 24);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymmm256_ymm,
            mem(Register::R10, 0),
            Register::YMM2,
        )
        .unwrap(),
    );

    ld(&mut asm, Register::R9, 32);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_ymm_ymmm256,
            Register::YMM0,
            mem(Register::R9, 0),
        )
        .unwrap(),
    );

    for (mode, _) in [0u32, 1, 2, 3].iter().enumerate() {
        ld(&mut asm, Register::R10, 40 + 8 * mode as i64);
        asm.emit(
            Instruction::with3(
                Code::VEX_Vcvtps2ph_xmmm128_ymm_imm8,
                mem(Register::R10, 0),
                Register::YMM0,
                mode as u32,
            )
            .unwrap(),
        );
    }

    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_xmm_xmmm128,
            Register::XMM1,
            mem(Register::R9, 0),
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 72);
    asm.emit(
        Instruction::with3(
            Code::VEX_Vcvtps2ph_xmmm64_xmm_imm8,
            mem(Register::R10, 0),
            Register::XMM1,
            0u32,
        )
        .unwrap(),
    );

    asm.emit(
        Instruction::with3(
            Code::VEX_Vcvtps2ph_xmmm128_ymm_imm8,
            Register::XMM3,
            Register::YMM0,
            0u32,
        )
        .unwrap(),
    );
    ld(&mut asm, Register::R10, 80);
    asm.emit(
        Instruction::with2(
            Code::VEX_Vmovups_xmmm128_xmm,
            mem(Register::R10, 0),
            Register::XMM3,
        )
        .unwrap(),
    );

    asm.emit(Instruction::with(Code::VEX_Vzeroupper));
    asm.emit(Instruction::with(Code::Retnq));
    asm.buf
}

#[test]
fn jit_f16c_compare_each_input_set() {
    let half_in: [u16; 16] = [
        0x3c00, 0xbc00, 0x0000, 0x8000, 0x7bff, 0x0001, 0x0400, 0x7c00, 0xfc00, 0x7e00, 0x7c01,
        0x03ff, 0x3555, 0xc000, 0x7bfe, 0x8001,
    ];
    let float_sets: [[u32; 8]; 4] = [
        [
            1.0f32.to_bits(),
            (-2.0f32).to_bits(),
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            65504.0f32.to_bits(),
            65520.0f32.to_bits(),
            (-65520.0f32).to_bits(),
            2.0f32.powi(-24).to_bits(),
        ],
        [
            0x3f80_1000,
            0x3f80_3000,
            0xbf80_1000,
            0x3300_0000,
            0x3300_0001,
            0x8000_0000 | 0x3300_0000,
            0x7fc0_0000,
            0x7f80_0001,
        ],
        [
            0x477f_f000,
            0xc77f_f000,
            0x3880_0000,
            0x387f_f000,
            0x3380_0000,
            0x337f_f000,
            0x4049_0fd0,
            0xc049_0fd0,
        ],
        [
            0x0000_0001,
            0x007f_ffff,
            0x0080_0000,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fa0_0000,
        ],
    ];

    let mut out_ps_ymm = [0u32; 8];
    let mut out_ps_xmm = [0u32; 4];
    let mut out_ps_reg = [0u32; 8];
    let mut out_ph_modes = [[0u16; 8]; 4];
    let mut out_ph_xmm = [0u16; 4];
    let mut out_ph_reg = [0u16; 8];
    let mut float_in = [0u32; 8];

    let exec = ExecMem::new();
    let code = build_f16c_code(exec.base());
    let result = translate_code(&code, &TranslateOptions::new(exec.base())).unwrap();
    assert_eq!(result.stats.unsupported, 9);
    assert_no_lowering(&result.bytes, exec.base());
    exec.install(&result.bytes);

    let mut args = F16Args {
        half_in: half_in.as_ptr(),
        out_ps_ymm: out_ps_ymm.as_mut_ptr(),
        out_ps_xmm: out_ps_xmm.as_mut_ptr(),
        out_ps_reg: out_ps_reg.as_mut_ptr(),
        float_in: float_in.as_ptr(),
        out_ph_modes: [
            out_ph_modes[0].as_mut_ptr(),
            out_ph_modes[1].as_mut_ptr(),
            out_ph_modes[2].as_mut_ptr(),
            out_ph_modes[3].as_mut_ptr(),
        ],
        out_ph_xmm: out_ph_xmm.as_mut_ptr(),
        out_ph_reg: out_ph_reg.as_mut_ptr(),
    };

    for input in &float_sets {
        float_in = *input;
        args.float_in = float_in.as_ptr();
        out_ps_ymm.fill(0xDEAD_BEEF);
        out_ps_xmm.fill(0xDEAD_BEEF);
        out_ps_reg.fill(0xDEAD_BEEF);
        for mode in 0..4 {
            out_ph_modes[mode].fill(0xDEAD);
        }
        out_ph_xmm.fill(0xDEAD);
        out_ph_reg.fill(0xDEAD);

        unsafe {
            let f: extern "C" fn(*mut F16Args) = std::mem::transmute(exec.base());
            f(&mut args);
        }

        let expected_ymm: [u32; 8] = core::array::from_fn(|i| f16_to_f32_bits(half_in[i]));
        let expected_xmm: [u32; 4] = core::array::from_fn(|i| f16_to_f32_bits(half_in[i]));
        assert_eq!(out_ps_ymm, expected_ymm, "vcvtph2ps ymm");
        assert_eq!(out_ps_xmm, expected_xmm, "vcvtph2ps xmm");
        assert_eq!(out_ps_reg, expected_ymm, "vcvtph2ps ymm from xmm register");

        for mode in 0..4u8 {
            let expected: [u16; 8] = core::array::from_fn(|i| f32_to_f16_bits(float_in[i], mode));
            assert_eq!(
                out_ph_modes[mode as usize], expected,
                "vcvtps2ph mode {mode}"
            );
        }
        let expected_xmm_ph: [u16; 4] = core::array::from_fn(|i| f32_to_f16_bits(float_in[i], 0));
        assert_eq!(out_ph_xmm, expected_xmm_ph, "vcvtps2ph xmm source");
        // With a YMM source and an XMM destination, VCVTPS2PH writes all 8
        // half values into the 128-bit destination register.
        let expected_reg: [u16; 8] = core::array::from_fn(|i| f32_to_f16_bits(float_in[i], 0));
        assert_eq!(out_ph_reg, expected_reg, "vcvtps2ph register destination");
    }
}

// ---------------------------------------------------------------------------
// Gather
// ---------------------------------------------------------------------------

#[repr(C)]
struct GatherArgs {
    base: *const u8,
    idx: *const u8,
    mask: *const u8,
    out: *mut u8,
    out_mask: *mut u8,
}

struct GatherForm {
    name: &'static str,
    code: Code,
    elem: usize,
    index: usize,
    index_ymm: bool,
    dst_ymm: bool,
}

fn gather_forms() -> Vec<GatherForm> {
    vec![
        GatherForm {
            name: "vgatherdps xmm",
            code: Code::VEX_Vgatherdps_xmm_vm32x_xmm,
            elem: 4,
            index: 4,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vgatherdps ymm",
            code: Code::VEX_Vgatherdps_ymm_vm32y_ymm,
            elem: 4,
            index: 4,
            index_ymm: true,
            dst_ymm: true,
        },
        GatherForm {
            name: "vgatherdpd xmm",
            code: Code::VEX_Vgatherdpd_xmm_vm32x_xmm,
            elem: 8,
            index: 4,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vgatherdpd ymm",
            code: Code::VEX_Vgatherdpd_ymm_vm32x_ymm,
            elem: 8,
            index: 4,
            index_ymm: false,
            dst_ymm: true,
        },
        GatherForm {
            name: "vgatherqps xmm/xmm",
            code: Code::VEX_Vgatherqps_xmm_vm64x_xmm,
            elem: 4,
            index: 8,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vgatherqps xmm/ymm",
            code: Code::VEX_Vgatherqps_xmm_vm64y_xmm,
            elem: 4,
            index: 8,
            index_ymm: true,
            dst_ymm: false,
        },
        GatherForm {
            name: "vgatherqpd xmm",
            code: Code::VEX_Vgatherqpd_xmm_vm64x_xmm,
            elem: 8,
            index: 8,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vgatherqpd ymm",
            code: Code::VEX_Vgatherqpd_ymm_vm64y_ymm,
            elem: 8,
            index: 8,
            index_ymm: true,
            dst_ymm: true,
        },
        GatherForm {
            name: "vpgatherdd xmm",
            code: Code::VEX_Vpgatherdd_xmm_vm32x_xmm,
            elem: 4,
            index: 4,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vpgatherdd ymm",
            code: Code::VEX_Vpgatherdd_ymm_vm32y_ymm,
            elem: 4,
            index: 4,
            index_ymm: true,
            dst_ymm: true,
        },
        GatherForm {
            name: "vpgatherdq xmm",
            code: Code::VEX_Vpgatherdq_xmm_vm32x_xmm,
            elem: 8,
            index: 4,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vpgatherdq ymm",
            code: Code::VEX_Vpgatherdq_ymm_vm32x_ymm,
            elem: 8,
            index: 4,
            index_ymm: false,
            dst_ymm: true,
        },
        GatherForm {
            name: "vpgatherqd xmm/xmm",
            code: Code::VEX_Vpgatherqd_xmm_vm64x_xmm,
            elem: 4,
            index: 8,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vpgatherqd xmm/ymm",
            code: Code::VEX_Vpgatherqd_xmm_vm64y_xmm,
            elem: 4,
            index: 8,
            index_ymm: true,
            dst_ymm: false,
        },
        GatherForm {
            name: "vpgatherqq xmm",
            code: Code::VEX_Vpgatherqq_xmm_vm64x_xmm,
            elem: 8,
            index: 8,
            index_ymm: false,
            dst_ymm: false,
        },
        GatherForm {
            name: "vpgatherqq ymm",
            code: Code::VEX_Vpgatherqq_ymm_vm64y_ymm,
            elem: 8,
            index: 8,
            index_ymm: true,
            dst_ymm: true,
        },
    ]
}

fn build_gather_code(base: u64, form: &GatherForm, scale: u32, disp: i32) -> Vec<u8> {
    let dst = if form.dst_ymm {
        Register::YMM0
    } else {
        Register::XMM0
    };
    let idx = if form.index_ymm {
        Register::YMM1
    } else {
        Register::XMM1
    };
    let mask = if form.dst_ymm {
        Register::YMM2
    } else {
        Register::XMM2
    };
    let mem_disp = if disp == 0 {
        0
    } else if i8::try_from(disp).is_ok() {
        1
    } else {
        4
    };
    let vsib = MemoryOperand::new(
        Register::R8,
        idx,
        scale,
        i64::from(disp),
        mem_disp,
        false,
        Register::None,
    );

    let mut asm = Asm::new(base);
    let ld = |asm: &mut Asm, reg: Register, off: i64| {
        asm.emit(Instruction::with2(Code::Mov_r64_rm64, reg, mem(ARG, off)).unwrap());
    };

    ld(&mut asm, Register::R8, 0);
    ld(&mut asm, Register::R9, 8);
    ld(&mut asm, Register::R10, 16);

    if form.index_ymm {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_ymm_ymmm256,
                Register::YMM1,
                mem(Register::R9, 0),
            )
            .unwrap(),
        );
    } else {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_xmm_xmmm128,
                Register::XMM1,
                mem(Register::R9, 0),
            )
            .unwrap(),
        );
    }
    if form.dst_ymm {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_ymm_ymmm256,
                Register::YMM2,
                mem(Register::R10, 0),
            )
            .unwrap(),
        );
    } else {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_xmm_xmmm128,
                Register::XMM2,
                mem(Register::R10, 0),
            )
            .unwrap(),
        );
    }

    asm.emit(Instruction::with3(form.code, dst, vsib, mask).unwrap());

    ld(&mut asm, Register::R10, 24);
    if form.dst_ymm {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_ymmm256_ymm,
                mem(Register::R10, 0),
                Register::YMM0,
            )
            .unwrap(),
        );
    } else {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_xmmm128_xmm,
                mem(Register::R10, 0),
                Register::XMM0,
            )
            .unwrap(),
        );
    }

    ld(&mut asm, Register::R10, 32);
    if form.dst_ymm {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_ymmm256_ymm,
                mem(Register::R10, 0),
                Register::YMM2,
            )
            .unwrap(),
        );
    } else {
        asm.emit(
            Instruction::with2(
                Code::VEX_Vmovups_xmmm128_xmm,
                mem(Register::R10, 0),
                Register::XMM2,
            )
            .unwrap(),
        );
    }

    asm.emit(Instruction::with(Code::VEX_Vzeroupper));
    asm.emit(Instruction::with(Code::Retnq));
    asm.buf
}

fn gather_case(form: &GatherForm, scale: u32, disp: i32) {
    let base_offset = 128usize;
    let data_len = 512usize;
    let mut data = vec![0xEEu8; data_len];

    let dst_width = if form.dst_ymm { 32 } else { 16 };
    let mask_width = dst_width;
    let index_width = if form.index_ymm { 32 } else { 16 };
    let dst_lanes = dst_width / form.elem;
    let index_lanes = index_width / form.index;
    let active_lanes = dst_lanes.min(index_lanes);

    // Signed indices exercise sign extension. Scale is chosen so all accesses
    // stay inside the data buffer.
    let signed_indices: [i64; 8] = [-2, 0, 3, 1, -1, 2, 0, 4];
    let idx_bytes = index_width;
    let mut idx_buf = vec![0u8; idx_bytes];
    for lane in 0..index_lanes {
        let value = signed_indices[lane % signed_indices.len()];
        let effective = base_offset as i64 + value * i64::from(scale) + i64::from(disp);
        assert!(
            effective >= 0 && (effective as usize) + form.elem <= data_len,
            "{} lane {lane}: effective offset {effective} out of range",
            form.name
        );
        let value_bytes = if form.index == 4 {
            (value as i32).to_le_bytes().to_vec()
        } else {
            value.to_le_bytes().to_vec()
        };
        idx_buf[lane * form.index..(lane + 1) * form.index].copy_from_slice(&value_bytes);
    }

    let selected = [true, false, true, true, false, true, false, true];
    let mut mask_buf = vec![0u8; mask_width];
    for lane in 0..active_lanes {
        let sign_set = selected[lane % selected.len()];
        if form.elem == 4 {
            let bits: u32 = if sign_set { 0x8000_0000 } else { 0 };
            mask_buf[lane * 4..(lane + 1) * 4].copy_from_slice(&bits.to_le_bytes());
        } else {
            let bits: u64 = if sign_set { 0x8000_0000_0000_0000 } else { 0 };
            mask_buf[lane * 8..(lane + 1) * 8].copy_from_slice(&bits.to_le_bytes());
        }
    }

    // Populate data values at every effective address used by any index. With
    // scales smaller than the element size these writes can overlap; the
    // expected values below are read back from the final bytes.
    for &value in &signed_indices {
        let effective = (base_offset as i64 + value * i64::from(scale) + i64::from(disp)) as usize;
        if form.elem == 4 {
            let stored = 0xABC0_0000u32.wrapping_add(effective as u32);
            data[effective..effective + 4].copy_from_slice(&stored.to_le_bytes());
        } else {
            let stored = 0xABC0_0000_0000_0000u64.wrapping_add(effective as u64);
            data[effective..effective + 8].copy_from_slice(&stored.to_le_bytes());
        }
    }

    let mut out = vec![0xAAu8; 32];
    let mut out_mask = vec![0xAAu8; 32];
    let mut args = GatherArgs {
        base: unsafe { data.as_ptr().add(base_offset) },
        idx: idx_buf.as_ptr(),
        mask: mask_buf.as_ptr(),
        out: out.as_mut_ptr(),
        out_mask: out_mask.as_mut_ptr(),
    };

    let exec_mem = ExecMem::new();
    let code = build_gather_code(exec_mem.base(), form, scale, disp);
    let result = translate_code(&code, &TranslateOptions::new(exec_mem.base())).unwrap();
    assert_no_lowering(&result.bytes, exec_mem.base());
    assert_eq!(result.stats.unsupported, 1, "{}", form.name);
    exec_mem.install(&result.bytes);

    unsafe {
        let f: extern "C" fn(*mut GatherArgs) = std::mem::transmute(exec_mem.base());
        f(&mut args);
    }

    let mut expected = vec![0u8; dst_width];
    for lane in 0..active_lanes {
        let value = signed_indices[lane % signed_indices.len()];
        let effective = (base_offset as i64 + value * i64::from(scale) + i64::from(disp)) as usize;
        if selected[lane % selected.len()] {
            expected[lane * form.elem..(lane + 1) * form.elem]
                .copy_from_slice(&data[effective..effective + form.elem]);
        }
    }
    assert_eq!(
        &out[..dst_width],
        &expected[..],
        "{} scale={scale} disp={disp}: wrong loaded lanes",
        form.name
    );
    assert!(
        out_mask[..mask_width].iter().all(|&b| b == 0),
        "{} scale={scale} disp={disp}: mask register was not cleared",
        form.name
    );
}

#[test]
fn jit_all_gather_forms() {
    for form in gather_forms() {
        let scale = form.elem as u32;
        gather_case(&form, scale, 0);
    }
}

#[test]
fn jit_gather_scales_and_displacement() {
    let forms = gather_forms();
    // vpgatherdd ymm: dword indices, test scale 1, 2, and a nonzero displacement.
    let dd = forms.iter().find(|f| f.name == "vpgatherdd ymm").unwrap();
    gather_case(dd, 1, 0);
    gather_case(dd, 2, 0);
    gather_case(dd, 4, -8);
    gather_case(dd, 4, 16);
    // qword indices with scale 8 and negative displacement.
    let qq = forms.iter().find(|f| f.name == "vpgatherqq ymm").unwrap();
    gather_case(qq, 8, -8);
}
