//! # Universal AVX2 + F16C Translator
//!
//! This crate lowers AVX2 and F16C instructions in flat x86-64 code to
//! AVX1/SSE/GPR code that runs on pre-Haswell CPUs such as Sandy Bridge and
//! Ivy Bridge. It works on raw code buffers, so it is not tied to Windows PE
//! files, a loader, or a particular operating system.
//!
//! ```no_run
//! use avx2_f16c_translator::{translate_code, TranslateOptions};
//!
//! # fn demo(code: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
//! let options = TranslateOptions::new(0x1000_0000);
//! let result = translate_code(code, &options)?;
//! // Map `result.bytes` at 0x1000_0000 and call the original entry point.
//! println!("{} in-place, {} trampolines", result.stats.in_place, result.stats.trampolines);
//! # Ok(())
//! # }
//! ```
//!
//! See [`translate_code`] for the memory layout rules, [`translate_instruction`]
//! for one instruction at a time, and [`audit_code`] to list what would change.

mod emit;
mod translator;

pub use translator::{
    audit_code, translate_code, translate_instruction, Audit, AuditEntry, InstructionTranslation,
    TranslateError, TranslateOptions, TranslateStats, Translation,
};
