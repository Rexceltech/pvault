# Contributing to `pvault`

Thank you for your interest in contributing to `pvault`!

## Development Prerequisites

- **Rust**: `1.99+` (Edition 2024) with `rustfmt` and `clippy` components (`rustup component add rustfmt clippy`).
- **CPU / Linker**: Linux `x86_64` defaults to `x86-64-v3` (`AVX2`/`BMI1`/`BMI2`) + `AES`/`PCLMULQDQ` in `.cargo/config.toml`; Linux `aarch64` uses the portable ARMv8 baseline (`+neon,+crc,+sha2`). To build on older x86-64 CPUs without AVX2, set `RUSTFLAGS="-C target-cpu=x86-64"`. Optional faster Linux linking is available via `RUSTFLAGS="-C link-arg=-fuse-ld=mold"` when `mold` is installed.

## Verification Checklist

Before opening a pull request, please run the same checks enforced by CI:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p pvault-mcp --features schema --all-targets -- -D warnings
cargo test --workspace
cargo test -p pvault-mcp --features schema
```

## Code Standards

- **Zero `unsafe` Code**: The workspace enforces `unsafe_code = "deny"`.
- **Strict Lints & Error Handling**: Production code avoids `unwrap()` / `expect()` and maintains clean `clippy::all`, `clippy::pedantic`, and `clippy::perf` builds (`-D warnings`).
- **Zero-Copy & Memory Hygiene**: Preserve 64-byte alignment (`bytemuck::Pod` / `Zeroable`) for `mmap`-backed `.pvault`, `.p3d`, `.pdom`, and `.pvtax` sections, and avoid copying multi-gigabyte `mmap` slices into anonymous heap buffers.
- **Commercial-Clean Data**: Any test fixtures or embedded reference tables must come from open, commercial-permissive sources (`CC0-1.0`, `CC-BY-4.0`, `MIT`, `BSD`, `Apache-2.0`) and be attributed in [`NOTICE.md`](NOTICE.md).

## Licensing & Contributor License Agreement (CLA)

`pvault` is dual-licensed under **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`; see [`LICENSE`](LICENSE))** and RexCelTech commercial licenses (contact `support@rexceltech.com` for commercial licensing inquiries).

To allow RexCelTech to continue offering both open-source (`AGPL-3.0-or-later`) and commercial licenses, all external contributions are governed by the inbound **Contributor License Agreement** in [`CLA.md`](CLA.md). You retain copyright to your contributions and grant RexCelTech a license to distribute them under both open-source and commercial terms. Submitting a pull request confirms that you have read and agree to [`CLA.md`](CLA.md).
