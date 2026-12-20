//! Command-line front end for the Universal AVX2 + F16C Translator.

use avx2_f16c_translator::{audit_code, translate_code, translate_instruction, TranslateOptions};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_BASE: u64 = 0x1000_0000;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Usage(message)) => {
            eprintln!("error: {message}\n");
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Err(CliError::Runtime(message)) => {
            eprintln!("error: {message}");
            ExitCode::from(1)
        }
    }
}

enum CliError {
    Usage(String),
    Runtime(String),
}

impl From<String> for CliError {
    fn from(value: String) -> Self {
        Self::Runtime(value)
    }
}

const USAGE: &str = "\
avx2f16c - lower AVX2 and F16C x86-64 code to AVX1/SSE code

USAGE:
  avx2f16c translate <input.bin> -o <output.bin> [options]
  avx2f16c insn <hex-bytes> [options]
  avx2f16c audit <input.bin> [options]
  avx2f16c --help | --version

OPTIONS:
  -o, --output <path>   Output file for `translate` (required)
      --base <addr>     Virtual address of the image (default 0x10000000)
      --entry <addr>    Extra protected entry point; may be repeated
      --in-ip <addr>    Address of the input bytes for `insn` (default 0x10000000)
      --out-ip <addr>   Address of the lowered bytes for `insn` (default: same as --in-ip)
      --json            Print machine-readable JSON
  -h, --help            Show this help
  -V, --version         Show the version

ADDRESSES:
  Decimal or 0x-prefixed hexadecimal.

NOTES:
  `translate` returns a complete image. Map it at --base and call the original
  entry points. The result contains the original bytes at their original
  offsets, plus trampolines appended at a 16-byte-aligned offset.
";

fn run() -> Result<(), CliError> {
    let mut args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return Err(CliError::Usage("missing command".to_string()));
    }
    let command = args.remove(0);
    match command.as_str() {
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        "-V" | "--version" => {
            println!("avx2f16c {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "translate" => cmd_translate(args),
        "insn" => cmd_insn(args),
        "audit" => cmd_audit(args),
        other => Err(CliError::Usage(format!("unknown command `{other}`"))),
    }
}

fn parse_addr(text: &str) -> Result<u64, CliError> {
    let cleaned = text.replace('_', "");
    let result = if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
    } else {
        cleaned.parse::<u64>()
    };
    result.map_err(|_| CliError::Usage(format!("invalid address `{text}` (use decimal or 0x hex)")))
}

fn parse_hex(text: &str) -> Result<Vec<u8>, CliError> {
    let mut digits = String::new();
    for token in text.split(|c: char| c.is_whitespace() || c == ',' || c == ':' || c == '_') {
        if token.is_empty() {
            continue;
        }
        let token = token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
            .unwrap_or(token);
        digits.push_str(token);
    }
    if digits.is_empty() {
        return Err(CliError::Usage("empty hex byte string".to_string()));
    }
    if digits.len() % 2 != 0 {
        return Err(CliError::Usage(
            "hex byte string must have an even number of digits".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    for pair in digits.as_bytes().chunks_exact(2) {
        let pair =
            std::str::from_utf8(pair).map_err(|_| CliError::Usage("invalid hex".to_string()))?;
        let byte = u8::from_str_radix(pair, 16)
            .map_err(|_| CliError::Usage(format!("invalid hex byte `{pair}`")))?;
        out.push(byte);
    }
    Ok(out)
}

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn next_value(args: &[String], index: &mut usize, flag: &str) -> Result<String, CliError> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))
}

fn cmd_translate(args: Vec<String>) -> Result<(), CliError> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut base = DEFAULT_BASE;
    let mut entry_points = Vec::new();
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_value(&args, &mut i, "--output")?))
            }
            "--base" => base = parse_addr(&next_value(&args, &mut i, "--base")?)?,
            "--entry" => entry_points.push(parse_addr(&next_value(&args, &mut i, "--entry")?)?),
            "--json" => json = true,
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            value if value.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown option `{value}`")));
            }
            value => {
                if input.is_some() {
                    return Err(CliError::Usage(format!("unexpected argument `{value}`")));
                }
                input = Some(PathBuf::from(value));
            }
        }
        i += 1;
    }

    let input =
        input.ok_or_else(|| CliError::Usage("`translate` needs an input file".to_string()))?;
    let output =
        output.ok_or_else(|| CliError::Usage("`translate` needs -o <output.bin>".to_string()))?;
    let code = fs::read(&input).map_err(|e| format!("cannot read {}: {e}", input.display()))?;

    let options = TranslateOptions {
        base_address: base,
        entry_points,
    };
    let result = translate_code(&code, &options).map_err(|e| e.to_string())?;
    fs::write(&output, &result.bytes)
        .map_err(|e| format!("cannot write {}: {e}", output.display()))?;

    let s = &result.stats;
    if json {
        println!(
            "{{\"image_bytes\":{},\"slab_offset\":{},\"slab_bytes\":{},\"base_address\":\"{:#x}\",\"slab_address\":\"{:#x}\",\"unsupported\":{},\"in_place\":{},\"trampolines\":{},\"fused_forward\":{},\"fused_backward\":{}}}",
            result.bytes.len(),
            result.slab_offset,
            s.slab_bytes,
            result.base_address,
            result.slab_address(),
            s.unsupported,
            s.in_place,
            s.trampolines,
            s.fused_forward,
            s.fused_backward
        );
    } else {
        println!(
            "lowered {} AVX2/F16C instruction(s): {} in place, {} trampoline(s) ({} fused forward, {} fused backward)",
            s.unsupported, s.in_place, s.trampolines, s.fused_forward, s.fused_backward
        );
        println!(
            "image: {} bytes, {} slab byte(s) at {:#x}; map at {:#x}",
            result.bytes.len(),
            s.slab_bytes,
            result.slab_address(),
            result.base_address
        );
        println!("wrote {}", output.display());
    }
    Ok(())
}

fn cmd_audit(args: Vec<String>) -> Result<(), CliError> {
    let mut input: Option<PathBuf> = None;
    let mut base = DEFAULT_BASE;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => base = parse_addr(&next_value(&args, &mut i, "--base")?)?,
            "--json" => json = true,
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            value if value.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown option `{value}`")));
            }
            value => {
                if input.is_some() {
                    return Err(CliError::Usage(format!("unexpected argument `{value}`")));
                }
                input = Some(PathBuf::from(value));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| CliError::Usage("`audit` needs an input file".to_string()))?;
    let code = fs::read(&input).map_err(|e| format!("cannot read {}: {e}", input.display()))?;
    let report = audit_code(&code, base).map_err(|e| e.to_string())?;

    if json {
        let entries: Vec<String> = report
            .entries
            .iter()
            .map(|e| {
                let mode = if e.in_place {
                    "in-place"
                } else if e.lowerable {
                    "trampoline"
                } else {
                    "unlowerable"
                };
                let reason = e
                    .reason
                    .as_deref()
                    .map(|r| format!(",\"reason\":\"{}\"", r.replace('"', "\\\"")))
                    .unwrap_or_default();
                format!(
                    "{{\"ip\":\"{:#x}\",\"offset\":{},\"len\":{},\"mnemonic\":\"{}\",\"mode\":\"{}\",\"lowerable\":{}{reason}}}",
                    e.ip, e.offset, e.len, e.mnemonic, mode, e.lowerable
                )
            })
            .collect();
        println!(
            "{{\"unsupported\":{},\"lowerable\":{},\"unlowerable\":{},\"entries\":[{}]}}",
            report.unsupported,
            report.lowerable,
            report.unlowerable,
            entries.join(",")
        );
    } else {
        for e in &report.entries {
            let mode = if e.in_place {
                "in-place".to_string()
            } else if e.lowerable {
                "trampoline".to_string()
            } else {
                format!(
                    "unlowerable ({})",
                    e.reason.as_deref().unwrap_or("no lowering")
                )
            };
            println!(
                "{:#018x}  +{:#06x}  {:<5} {:<14} {}",
                e.ip, e.offset, e.len, e.mnemonic, mode
            );
        }
        println!(
            "{} AVX2/F16C instruction(s): {} lowerable, {} unlowerable",
            report.unsupported, report.lowerable, report.unlowerable
        );
    }
    Ok(())
}

fn cmd_insn(args: Vec<String>) -> Result<(), CliError> {
    let mut hex: Option<String> = None;
    let mut input_ip = DEFAULT_BASE;
    let mut output_ip: Option<u64> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in-ip" => input_ip = parse_addr(&next_value(&args, &mut i, "--in-ip")?)?,
            "--out-ip" => output_ip = Some(parse_addr(&next_value(&args, &mut i, "--out-ip")?)?),
            "--json" => json = true,
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            value if value.starts_with("--") => {
                return Err(CliError::Usage(format!("unknown option `{value}`")));
            }
            value => {
                if hex.is_some() {
                    return Err(CliError::Usage(format!("unexpected argument `{value}`")));
                }
                hex = Some(value.to_string());
            }
        }
        i += 1;
    }

    let hex = hex.ok_or_else(|| CliError::Usage("`insn` needs a hex byte string".to_string()))?;
    let bytes = parse_hex(&hex)?;
    let output_ip = output_ip.unwrap_or(input_ip);
    let result = translate_instruction(&bytes, input_ip, output_ip).map_err(|e| e.to_string())?;

    if json {
        println!(
            "{{\"mnemonic\":\"{}\",\"input_ip\":\"{:#x}\",\"output_ip\":\"{:#x}\",\"lowered\":{},\"original\":\"{}\",\"bytes\":\"{}\"}}",
            result.mnemonic,
            result.input_ip,
            result.output_ip,
            result.lowered,
            to_hex(&result.original),
            to_hex(&result.bytes)
        );
    } else {
        let status = if result.lowered {
            "lowered"
        } else {
            "unchanged (not AVX2/F16C)"
        };
        println!("{}: {}", result.mnemonic, status);
        println!(
            "  in : {}  ({} byte(s) at {:#x})",
            to_hex(&result.original),
            result.original.len(),
            result.input_ip
        );
        println!(
            "  out: {}  ({} byte(s) at {:#x})",
            to_hex(&result.bytes),
            result.bytes.len(),
            result.output_ip
        );
    }
    Ok(())
}
