//! Flat-buffer planner and public API.
//!
//! # Memory model
//!
//! [`translate_code`] does not know where the caller will put the code. It
//! takes the virtual address (`base_address`) at which the original buffer
//! will run, and returns a single image that must be placed at that same
//! address. The original bytes stay at their original offsets, so internal
//! branches and RIP-relative references keep working. Lowerings that do not
//! fit in place are appended at `slab_offset` and reached with `jmp rel32`.

use crate::emit;
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction};
use std::collections::{BTreeMap, HashSet};
use std::fmt;

const MIN_PATCH_LEN: usize = 5;
/// Keep the appended slab inside rel32 range of every patch site.
const MAX_CODE_LEN: usize = 0x7000_0000;

/// Options for [`translate_code`].
#[derive(Clone, Debug)]
pub struct TranslateOptions {
    /// Virtual address where the returned image will be mapped and executed.
    pub base_address: u64,
    /// Extra addresses that must never become the middle of a fused patch
    /// (for example function entries known from symbols). `base_address` is
    /// always protected.
    pub entry_points: Vec<u64>,
}

impl TranslateOptions {
    pub fn new(base_address: u64) -> Self {
        Self {
            base_address,
            entry_points: Vec::new(),
        }
    }

    pub fn with_entry_points(mut self, entry_points: impl IntoIterator<Item = u64>) -> Self {
        self.entry_points.extend(entry_points);
        self
    }
}

impl Default for TranslateOptions {
    fn default() -> Self {
        Self::new(0x1000_0000)
    }
}

/// Counters for one [`translate_code`] call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TranslateStats {
    /// Number of AVX2 or F16C instructions found in the input.
    pub unsupported: usize,
    /// Instructions replaced by an equivalent AVX1 instruction at the same address.
    pub in_place: usize,
    /// Trampolines appended to the image.
    pub trampolines: usize,
    /// Trampolines whose patch window extends past the instruction that needed lowering.
    pub fused_forward: usize,
    /// Trampolines whose patch window starts before the instruction that needed lowering.
    pub fused_backward: usize,
    /// Bytes appended after the 16-byte-aligned end of the original code.
    pub slab_bytes: usize,
}

/// Result of translating a flat code buffer.
#[derive(Clone, Debug)]
pub struct Translation {
    /// Complete relocated image. Map it at `base_address`; entry points keep
    /// their original addresses.
    pub bytes: Vec<u8>,
    /// Offset in `bytes` where appended trampolines start.
    pub slab_offset: usize,
    /// Address where `bytes` must be mapped.
    pub base_address: u64,
    pub stats: TranslateStats,
}

impl Translation {
    /// Address of the first appended trampoline byte.
    pub fn slab_address(&self) -> u64 {
        self.base_address + self.slab_offset as u64
    }
}

/// One AVX2/F16C instruction found by [`audit_code`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditEntry {
    pub offset: usize,
    pub ip: u64,
    pub len: usize,
    pub mnemonic: String,
    /// True when an exact AVX1 replacement fits in the original bytes.
    pub in_place: bool,
    /// True when a lowering exists (in place or through a trampoline).
    pub lowerable: bool,
    /// Why no lowering exists, when `lowerable` is false.
    pub reason: Option<String>,
}

/// Result of scanning a flat code buffer for AVX2/F16C instructions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Audit {
    pub entries: Vec<AuditEntry>,
    pub unsupported: usize,
    pub lowerable: usize,
    pub unlowerable: usize,
}

/// Result of lowering a single instruction with [`translate_instruction`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionTranslation {
    pub input_ip: u64,
    pub output_ip: u64,
    pub mnemonic: String,
    /// First instruction from the input (trailing input bytes are ignored).
    pub original: Vec<u8>,
    /// Replacement instruction sequence to place at `output_ip`.
    pub bytes: Vec<u8>,
    /// False when the input instruction needs no lowering and is returned as-is.
    pub lowered: bool,
}

/// Errors returned by this crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranslateError {
    AddressOverflow {
        base: u64,
        size: usize,
    },
    InvalidInstruction {
        ip: u64,
        offset: usize,
    },
    Unlowerable {
        ip: u64,
        mnemonic: String,
        len: usize,
        reason: String,
    },
    Unplaceable {
        ip: u64,
        mnemonic: String,
        len: usize,
        reason: String,
    },
    Emit {
        ip: u64,
        message: String,
    },
    Verify {
        ip: u64,
        message: String,
    },
}

impl fmt::Display for TranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AddressOverflow { base, size } => write!(
                f,
                "image of {size} bytes at base {base:#x} does not fit in a 64-bit address space"
            ),
            Self::InvalidInstruction { ip, offset } => {
                write!(f, "invalid instruction at {ip:#x} (offset {offset:#x})")
            }
            Self::Unlowerable {
                ip,
                mnemonic,
                len,
                reason,
            } => write!(
                f,
                "cannot lower {mnemonic} at {ip:#x} ({len} bytes): {reason}"
            ),
            Self::Unplaceable {
                ip,
                mnemonic,
                len,
                reason,
            } => write!(
                f,
                "cannot place a patch for {mnemonic} at {ip:#x} ({len} bytes): {reason}"
            ),
            Self::Emit { ip, message } => write!(f, "encoding failed near {ip:#x}: {message}"),
            Self::Verify { ip, message } => {
                write!(f, "verification failed near {ip:#x}: {message}")
            }
        }
    }
}

impl std::error::Error for TranslateError {}

fn mnemonic_name(ins: &Instruction) -> String {
    format!("{:?}", ins.mnemonic()).to_ascii_lowercase()
}

fn decode_all(code: &[u8], base: u64) -> Vec<Instruction> {
    let mut decoder = Decoder::with_ip(64, code, base, DecoderOptions::NONE);
    let mut insns = Vec::with_capacity(code.len() / 4 + 1);
    while decoder.can_decode() {
        insns.push(decoder.decode());
    }
    insns
}

fn unlowerable_reason(ins: &Instruction) -> String {
    if ins.is_vsib() {
        "this VSIB addressing form is not lowered (it needs a 64-bit base, a standard segment, and a valid gather opcode)".to_string()
    } else if !matches!(
        ins.segment_prefix(),
        iced_x86::Register::None
            | iced_x86::Register::DS
            | iced_x86::Register::SS
            | iced_x86::Register::CS
            | iced_x86::Register::ES
    ) {
        "FS/GS segment override is not supported by the lowering".to_string()
    } else {
        "no lowering is implemented for this instruction".to_string()
    }
}

fn encode_jmp_rel32(from: u64, to: u64) -> Option<[u8; MIN_PATCH_LEN]> {
    let rel = to as i128 - (from as i128 + MIN_PATCH_LEN as i128);
    let rel32 = i32::try_from(rel).ok()?;
    let mut out = [0xE9u8, 0, 0, 0, 0];
    out[1..].copy_from_slice(&rel32.to_le_bytes());
    Some(out)
}

/// Decode an emitted stream and make sure it is valid and needs no lowering.
fn verify_stream(buf: &[u8], ip: u64) -> Result<(), TranslateError> {
    let mut decoder = Decoder::with_ip(64, buf, ip, DecoderOptions::NONE);
    while decoder.can_decode() {
        let ins = decoder.decode();
        if ins.is_invalid() {
            return Err(TranslateError::Verify {
                ip: ins.ip(),
                message: "decoder rejected emitted bytes".to_string(),
            });
        }
        if emit::needs_lowering(&ins) {
            return Err(TranslateError::Verify {
                ip: ins.ip(),
                message: format!("emitted {:?} still requires AVX2 or F16C", ins.mnemonic()),
            });
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Free,
    InPlace,
    Trampoline,
}

enum Plan {
    InPlace {
        bytes: Vec<u8>,
    },
    Trampoline {
        origin: usize,
        start: usize,
        end: usize,
        patch_len: usize,
        tramp_ip: u64,
    },
}

/// Translate a flat x86-64 code buffer.
///
/// Every AVX2 and F16C instruction that has a lowering is rewritten. AVX1,
/// SSE and legacy instructions are copied unchanged. The returned image must
/// be mapped at `options.base_address`; entry points keep their addresses.
///
/// The region containing the original code must be writable before execution
/// starts, because in-place sites and 5-byte `jmp rel32` patches are written
/// into the returned image by this function (on a copy, not on `code`).
///
/// # Errors
///
/// Returns [`TranslateError::Unlowerable`] when an AVX2/F16C instruction has
/// no lowering, and [`TranslateError::Unplaceable`] when a short instruction
/// cannot be fused with a safe neighbor because of branch targets, control
/// flow, or the end of the buffer.
pub fn translate_code(
    code: &[u8],
    options: &TranslateOptions,
) -> Result<Translation, TranslateError> {
    if code.is_empty() {
        return Ok(Translation {
            bytes: Vec::new(),
            slab_offset: 0,
            base_address: options.base_address,
            stats: TranslateStats::default(),
        });
    }
    if code.len() > MAX_CODE_LEN {
        return Err(TranslateError::AddressOverflow {
            base: options.base_address,
            size: code.len(),
        });
    }
    if options
        .base_address
        .checked_add(code.len() as u64)
        .is_none()
    {
        return Err(TranslateError::AddressOverflow {
            base: options.base_address,
            size: code.len(),
        });
    }

    let base = options.base_address;
    let insns = decode_all(code, base);
    let mut branch_targets: HashSet<u64> = options.entry_points.iter().copied().collect();
    branch_targets.insert(base);
    for ins in &insns {
        if !ins.is_invalid() {
            let target = ins.near_branch_target();
            if target != 0 {
                branch_targets.insert(target);
            }
        }
    }

    let slab_offset = (code.len() + 15) & !15;
    let mut out = vec![0x90u8; slab_offset];
    out[..code.len()].copy_from_slice(code);

    let mut state = vec![State::Free; insns.len()];
    let mut plans: BTreeMap<usize, Plan> = BTreeMap::new();
    let mut i = 0usize;

    while i < insns.len() {
        let ins = &insns[i];
        if ins.is_invalid() || !emit::needs_lowering(ins) || state[i] != State::Free {
            i += 1;
            continue;
        }

        if !emit::can_lower(ins) {
            return Err(TranslateError::Unlowerable {
                ip: ins.ip(),
                mnemonic: mnemonic_name(ins),
                len: ins.len(),
                reason: unlowerable_reason(ins),
            });
        }

        // 1. Exact same-length AVX1 replacement at the original address.
        if let Some(bytes) = emit::encode_in_place(ins) {
            state[i] = State::InPlace;
            plans.insert(i, Plan::InPlace { bytes });
            i += 1;
            continue;
        }

        // 2. An instruction of five bytes or more can hold a near jump itself.
        if ins.len() as usize >= MIN_PATCH_LEN {
            let (plan, bytes) = build_trampoline_at(&insns, i, i, i, base, out.len())?;
            out.extend_from_slice(&bytes);
            plans.insert(i, plan);
            state[i] = State::Trampoline;
            i += 1;
            continue;
        }

        // 3. A short instruction needs a patch window of at least five bytes.
        //    Try forward first (keeps the patch at the instruction itself).
        let mut chosen: Option<(usize, usize)> = None;
        if let Some(end) = find_forward_window(&insns, &state, &branch_targets, i) {
            chosen = Some((i, end));
        } else if let Some(start) = find_backward_window(&insns, &state, &branch_targets, i) {
            chosen = Some((start, i));
        }

        let Some((start, end)) = chosen else {
            return Err(TranslateError::Unplaceable {
                ip: ins.ip(),
                mnemonic: mnemonic_name(ins),
                len: ins.len(),
                reason: "the instruction is shorter than 5 bytes and no safe adjacent instructions can be fused with it".to_string(),
            });
        };

        // Reclaim any in-place lowering inside the window; it is emitted as
        // part of the trampoline instead.
        for j in start..=end {
            if state[j] == State::InPlace {
                state[j] = State::Free;
                plans.remove(&j);
            }
        }

        let (plan, bytes) = build_trampoline_at(&insns, start, end, i, base, out.len())?;
        out.extend_from_slice(&bytes);
        plans.insert(start, plan);
        for item in &mut state[start..=end] {
            *item = State::Trampoline;
        }
        i = end + 1;
    }

    // Apply patches to the copy of the original code.
    for (&start, plan) in &plans {
        match plan {
            Plan::InPlace { bytes } => {
                let off = (insns[start].ip() - base) as usize;
                out[off..off + bytes.len()].copy_from_slice(bytes);
            }
            Plan::Trampoline {
                patch_len,
                tramp_ip,
                ..
            } => {
                let patch_ip = insns[start].ip();
                let off = (patch_ip - base) as usize;
                let jmp =
                    encode_jmp_rel32(patch_ip, *tramp_ip).ok_or_else(|| TranslateError::Emit {
                        ip: patch_ip,
                        message: format!("trampoline at {tramp_ip:#x} is out of rel32 range"),
                    })?;
                out[off..off + MIN_PATCH_LEN].copy_from_slice(&jmp);
                for byte in &mut out[off + MIN_PATCH_LEN..off + *patch_len] {
                    *byte = 0x90;
                }
            }
        }
    }

    let mut stats = TranslateStats {
        slab_bytes: out.len() - slab_offset,
        ..TranslateStats::default()
    };
    for ins in &insns {
        if !ins.is_invalid() && emit::needs_lowering(ins) {
            stats.unsupported += 1;
        }
    }
    for item in &state {
        if *item == State::InPlace {
            stats.in_place += 1;
        }
    }
    for plan in plans.values() {
        if let Plan::Trampoline {
            origin, start, end, ..
        } = plan
        {
            stats.trampolines += 1;
            if start < origin {
                stats.fused_backward += 1;
            } else if end > origin {
                stats.fused_forward += 1;
            }
        }
    }

    Ok(Translation {
        bytes: out,
        slab_offset,
        base_address: base,
        stats,
    })
}

fn find_forward_window(
    insns: &[Instruction],
    state: &[State],
    branch_targets: &HashSet<u64>,
    start: usize,
) -> Option<usize> {
    let mut end = start;
    let mut total = insns[start].len() as usize;
    while total < MIN_PATCH_LEN {
        let next = end + 1;
        if next >= insns.len() || state[next] != State::Free {
            return None;
        }
        let ins = &insns[next];
        if ins.is_invalid() || branch_targets.contains(&ins.ip()) {
            return None;
        }
        if emit::needs_lowering(ins) {
            if !emit::can_lower(ins) {
                return None;
            }
        } else if ins.flow_control() != FlowControl::Next {
            return None;
        }
        if insns[end].next_ip() != ins.ip() {
            return None;
        }
        total += ins.len() as usize;
        end = next;
    }
    Some(end)
}

fn find_backward_window(
    insns: &[Instruction],
    state: &[State],
    branch_targets: &HashSet<u64>,
    origin: usize,
) -> Option<usize> {
    let mut start = origin;
    let mut total = insns[origin].len() as usize;

    while start > 0 {
        // Once prepended, the old start is inside the window; a branch into
        // the middle of a fused patch would break.
        if branch_targets.contains(&insns[start].ip()) {
            return None;
        }
        let prev = start - 1;
        if state[prev] == State::Trampoline {
            return None;
        }
        let ins = &insns[prev];
        if ins.is_invalid() {
            return None;
        }
        if emit::needs_lowering(ins) {
            if !emit::can_lower(ins) {
                return None;
            }
        } else if ins.flow_control() != FlowControl::Next {
            return None;
        }
        if ins.next_ip() != insns[start].ip() {
            return None;
        }
        start = prev;
        total += ins.len() as usize;
        if total >= MIN_PATCH_LEN {
            return Some(start);
        }
    }
    None
}

fn build_trampoline_at(
    insns: &[Instruction],
    start: usize,
    end: usize,
    origin: usize,
    base: u64,
    out_len: usize,
) -> Result<(Plan, Vec<u8>), TranslateError> {
    let slab_ip = base
        .checked_add(out_len as u64)
        .ok_or(TranslateError::AddressOverflow {
            base,
            size: out_len,
        })?;
    let mut bytes = Vec::new();
    let mut cur = slab_ip;

    for ins in &insns[start..=end] {
        let result = if emit::needs_lowering(ins) {
            emit::emit_translation(&mut bytes, &mut cur, ins)
        } else {
            emit::emit_relocated(&mut bytes, &mut cur, ins)
        };
        result.map_err(|e| TranslateError::Emit {
            ip: ins.ip(),
            message: e.to_string(),
        })?;
    }

    let resume_ip = insns[end].next_ip();
    let back = encode_jmp_rel32(cur, resume_ip).ok_or_else(|| TranslateError::Emit {
        ip: cur,
        message: format!("cannot jump back to {resume_ip:#x} with rel32"),
    })?;
    bytes.extend_from_slice(&back);

    verify_stream(&bytes, slab_ip)?;

    let patch_len = (insns[end].next_ip() - insns[start].ip()) as usize;
    Ok((
        Plan::Trampoline {
            origin,
            start,
            end,
            patch_len,
            tramp_ip: slab_ip,
        },
        bytes,
    ))
}

/// Translate one AVX2/F16C instruction.
///
/// `input_ip` is the address of `bytes[..]` in the original code (needed for
/// RIP-relative memory operands). `output_ip` is where the replacement will
/// be placed. If the instruction needs no lowering, `original` bytes are
/// returned unchanged with `lowered == false`.
pub fn translate_instruction(
    bytes: &[u8],
    input_ip: u64,
    output_ip: u64,
) -> Result<InstructionTranslation, TranslateError> {
    if bytes.is_empty() {
        return Err(TranslateError::InvalidInstruction {
            ip: input_ip,
            offset: 0,
        });
    }
    let mut decoder = Decoder::with_ip(64, bytes, input_ip, DecoderOptions::NONE);
    let ins = decoder.decode();
    if ins.is_invalid() || ins.len() == 0 || ins.len() > bytes.len() {
        return Err(TranslateError::InvalidInstruction {
            ip: input_ip,
            offset: 0,
        });
    }
    let original = bytes[..ins.len() as usize].to_vec();
    let mnemonic = mnemonic_name(&ins);

    if !emit::needs_lowering(&ins) {
        return Ok(InstructionTranslation {
            input_ip,
            output_ip,
            mnemonic,
            bytes: original.clone(),
            original,
            lowered: false,
        });
    }
    if !emit::can_lower(&ins) {
        return Err(TranslateError::Unlowerable {
            ip: ins.ip(),
            mnemonic,
            len: ins.len(),
            reason: unlowerable_reason(&ins),
        });
    }

    let mut out = Vec::new();
    let mut cur = output_ip;
    emit::emit_translation(&mut out, &mut cur, &ins).map_err(|e| TranslateError::Emit {
        ip: ins.ip(),
        message: e.to_string(),
    })?;
    verify_stream(&out, output_ip)?;

    Ok(InstructionTranslation {
        input_ip,
        output_ip,
        mnemonic,
        original,
        bytes: out,
        lowered: true,
    })
}

/// List AVX2/F16C instructions in a flat code buffer without rewriting it.
pub fn audit_code(code: &[u8], base_address: u64) -> Result<Audit, TranslateError> {
    if code.len() > MAX_CODE_LEN {
        return Err(TranslateError::AddressOverflow {
            base: base_address,
            size: code.len(),
        });
    }
    if base_address.checked_add(code.len() as u64).is_none() {
        return Err(TranslateError::AddressOverflow {
            base: base_address,
            size: code.len(),
        });
    }
    let insns = decode_all(code, base_address);
    let mut audit = Audit::default();
    for ins in insns {
        if ins.is_invalid() || !emit::needs_lowering(&ins) {
            continue;
        }
        let in_place = emit::encode_in_place(&ins).is_some();
        let lowerable = emit::can_lower(&ins);
        let reason = if lowerable {
            None
        } else {
            Some(unlowerable_reason(&ins))
        };
        audit.unsupported += 1;
        if lowerable {
            audit.lowerable += 1;
        } else {
            audit.unlowerable += 1;
        }
        audit.entries.push(AuditEntry {
            offset: (ins.ip() - base_address) as usize,
            ip: ins.ip(),
            len: ins.len(),
            mnemonic: mnemonic_name(&ins),
            in_place,
            lowerable,
            reason,
        });
    }
    Ok(audit)
}
