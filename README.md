# Universal AVX2 + F16C Translator

Static x86-64 translator that lowers **AVX2** and **F16C** instructions to AVX1, SSE and general-purpose code for pre-Haswell CPUs such as Intel Sandy Bridge and Ivy Bridge.

It works on raw code buffers. It does not depend on Windows PE files, a game loader, or the host operating system.

- **Complete dispatch coverage:** all 176 encoded AVX2/F16C forms (140 unique mnemonics) known to `iced-x86` 1.22.
- **In-place replacements:** instructions with an exact AVX1 equivalent keep their address and size (for example `vpand -> vandps`, `vpxor -> vxorps`, `vinserti128 -> vinsertf128`).
- **Trampolines:** longer lowerings are appended to the image and reached with a 5-byte `jmp rel32`.
- **Short-instruction fusion:** 4-byte AVX2 instructions are combined with a safe neighbor so the patch has room for a jump.
- **F16C:** `vcvtph2ps` and `vcvtps2ph` are lowered to integer/AVX1 code with all four rounding modes, including the MXCSR-selected mode.
- **AVX2 gathers:** all 16 `vgather*` / `vpgather*` forms use a scalar lane-by-lane fallback that preserves GPRs and RFLAGS and clears the mask register.
- **No AVX2/F16C left behind:** emitted bytes are decoded and checked before being returned.

## Target baseline

The translated code needs **AVX1 and SSE4.1** (Sandy Bridge or newer) and does **not** need AVX2 or F16C.

Only AVX2 and F16C are lowered. Other extensions such as FMA3, BMI1/BMI2, LZCNT/TZCNT and MOVBE are copied unchanged. Use the AURA or Kapemero rewriters if you also need those instructions lowered.

## Quick start

```bash
cargo build --release
./target/release/avx2f16c --help
```

### CLI

```text
avx2f16c translate <input.bin> -o <output.bin> [options]
avx2f16c insn <hex-bytes> [options]
avx2f16c audit <input.bin> [options]
```

Examples:

```bash
# Lower one instruction (vpaddd ymm0, ymm0, ymm1)
avx2f16c insn "c5 fd fe c1"

# Audit a code blob and list every AVX2/F16C instruction
avx2f16c audit code.bin --base 0x140001000

# Translate a flat code blob; the result is a complete image
avx2f16c translate code.bin -o code.lowered.bin --base 0x140001000 --json
```

`translate` prints the number of in-place rewrites and trampolines. The output file is a complete image to map at `--base`. The original bytes stay at their original offsets, and trampolines follow at a 16-byte-aligned `slab_offset`. Map the file writable while loading, then make it read/execute before calling it.

`--entry <addr>` can be repeated to protect extra entry points from becoming the middle of a fused patch. `base_address` is always protected.

### Library

```rust
use avx2_f16c_translator::{translate_code, TranslateOptions};

fn lower(code: &[u8]) -> Result<Vec<u8>, avx2_f16c_translator::TranslateError> {
    let options = TranslateOptions::new(0x1000_0000);
    let image = translate_code(code, &options)?;
    println!(
        "{} in place, {} trampolines, {} slab bytes",
        image.stats.in_place, image.stats.trampolines, image.stats.slab_bytes
    );
    Ok(image.bytes)
}
```

The crate also exposes:

- `translate_instruction(bytes, input_ip, output_ip)` for one instruction at a time.
- `audit_code(code, base_address)` to list AVX2/F16C instructions and whether they are lowerable.
- `Translation::slab_address()` to get the address of the first trampoline.

## Memory model

`translate_code` takes the virtual address (`base_address`) where the original buffer will run. The returned image must be placed at that same address.

- Original bytes remain at their original offsets, so direct internal branches and RIP-relative references to data in the image keep working.
- A patched instruction becomes `jmp rel32` to a trampoline. The trampoline lowers the original instruction (and any fused neighbors), then jumps back.
- If a short instruction cannot be patched forward, the planner tries to include a preceding safe instruction. If neither direction works, it returns `TranslateError::Unplaceable` instead of emitting a trap.
- Direct branch targets inside the buffer are detected during linear decoding and are never placed inside a fused patch. Computed jumps into the middle of an original instruction sequence cannot be detected statically; translate at function granularity or mark entry points when needed.

## Supported forms and limits

- Input is 64-bit x86-64 code. 32-bit mode is not supported.
- At least 5 bytes of patch space are needed per lowered site. A short (<5 byte) AVX2 instruction must be next to instructions that can be moved into its trampoline (no control flow in the middle and no branch target). Otherwise translation fails with `Unplaceable`; nothing is silently left untranslated.
- Gather forms require a 64-bit base register (or no base) and a normal data segment. Gathers with a 32-bit base or FS/GS override return `Unlowerable`.
- Gather lowering reports a fault on the selected load itself. If a custom fault handler resumes after a gather fault, completed lanes are in the scratch frame, not in the destination register as on hardware.
- F16C conversions expand to about 1.4 KB of scalar code per trampoline. This is correct but slower than hardware F16C.
- AVX2 gathers run one lane at a time and are correct but slower than hardware gathers.
- The translator rewrites code bytes only. It does not change CPUID leaves, feature detection, or operating-system settings.

## Tests

```bash
cargo test
```

- `src/emit.rs` unit test checks that every AVX2/F16C form in the `iced-x86` tables has a lowering path.
- `tests/translation.rs` runs on every architecture. It checks in-place rewrites, forward/backward fusion, branch-target protection, RIP-relative relocation, audit output, single-instruction translation and error cases.
- `tests/jit.rs` runs on x86-64 Linux and Windows. It maps translated code, executes it, and compares results with reference code for AVX2 integer/permute/variable-shift operations, F16C conversions in all rounding modes, and all 16 gather forms with several scales and displacements. Every emitted image is decoded and checked to contain no AVX2/F16C instructions first.

JIT tests prove result correctness on an x86-64 host. They do not replace testing on real Sandy Bridge / Ivy Bridge hardware.

## GitHub Actions

`.github/workflows/ci.yml` builds and tests on:

- Ubuntu x86-64
- Windows x86-64
- macOS arm64

Each job builds the release binary, runs `cargo test --locked`, and uploads the binary as a workflow artifact.

## Credits and license

GPL-3.0-or-later. See [LICENSE](LICENSE).

The lowering sequences for AVX2 broadcasts, integer/permute operations, 256-bit variable shifts, F16C and in-place AVX1 replacements are adapted from the AURA project's `ivy_bridge_rewriter.rs` (GPL-3.0-or-later). This standalone crate trims that work to AVX2/F16C, adds the missing AVX2 integer operations and scalar gather lowering, and replaces the PE/loader-specific planner with a flat-buffer planner.

Instruction decoding and encoding use [`iced-x86`](https://github.com/icedland/iced) (MIT).
