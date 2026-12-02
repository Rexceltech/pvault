//! Hardware- & Cgroup-Aware Rayon Compute Pool Initialization (`pvault_storage::runtime`).
//!
//! Ported from `radar`'s compute pool sizing philosophy:
//! - Counts distinct physical CPU cores (`(physical id, core id)` pairs in `/proc/cpuinfo`) so
//!   L1/L2 cache-intensive rANS, bit-parallel Shift-Or, and Smith-Waterman loops do not thrash
//!   SMT/HyperThreading sibling execution units.
//! - Caps the physical core count by `std::thread::available_parallelism()` so Kubernetes /
//!   container cgroup CPU quotas and `sched_getaffinity` masks are strictly respected.
//! - Honors `PVAULT_THREADS` and `RAYON_NUM_THREADS` environment variables as well as explicit
//!   CLI `--threads` overrides.

use std::collections::HashSet;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::OnceLock;

static INITIALIZED_THREADS: OnceLock<usize> = OnceLock::new();

/// BSD `sysexits.h` `EX_CONFIG` exit code (`78`) emitted when the host CPU lacks required SIMD instructions.
pub const EX_CONFIG_EXIT_CODE: i32 = 78;

/// Target CPU instruction-set verification policy enforced before Rayon or `mmap` initialization (`INV-DISTROLESS-PID1-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HostCpuIsaPolicy {
    /// Requires `avx2`, `bmi1`, and `bmi2` in `/proc/cpuinfo` `flags`.
    X86_64V3 = 0,
    /// Requires baseline `ARMv8` `asimd`, `crc32`, and `sha2` in `/proc/cpuinfo` `Features`.
    Aarch64Asimd = 1,
    /// Requires portable `ARMv8.2+` (`neoverse-n1`) `asimd`, `crc32`, `sha2`, `atomics`, `asimddp`, and `aes` in `/proc/cpuinfo` `Features`.
    Aarch64NeoverseN1 = 2,
    /// Requires `ARMv9.0-A` (`neoverse-v2` / AWS Graviton4 `r8g`) `asimd`, `crc32`, `sha2`, `atomics`, `asimddp`, `aes`, `sve`, `sve2`, `i8mm`, and `bf16` in `/proc/cpuinfo` `Features`.
    Aarch64NeoverseV2 = 3,
    /// Other architectures or non-Linux targets.
    Unchecked = 4,
}

const _: () = assert!(core::mem::size_of::<Option<HostCpuIsaPolicy>>() == 1);

impl HostCpuIsaPolicy {
    /// Returns the compile-time target ISA verification policy coupled to the active target CPU flags.
    #[must_use]
    pub const fn current_target() -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            Self::X86_64V3
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            Self::Unchecked
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "sve2"))]
        {
            Self::Aarch64NeoverseV2
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "dotprod",
            not(target_feature = "sve2")
        ))]
        {
            Self::Aarch64NeoverseN1
        }
        #[cfg(all(
            target_arch = "aarch64",
            not(target_feature = "dotprod"),
            not(target_feature = "sve2")
        ))]
        {
            Self::Aarch64Asimd
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Unchecked
        }
    }
}

/// Validates `/proc/cpuinfo` content against `policy`.
///
/// Foreign-architecture or virtualized `/proc/cpuinfo` content that lacks the target architecture's
/// feature line (`flags` on `x86_64`, `Features` on `aarch64`) is treated as unchecked (`Ok(())`).
///
/// # Errors
/// Returns an actionable diagnostic string if a required CPU feature token is missing.
pub fn verify_cpuinfo_text(
    policy: HostCpuIsaPolicy,
    cpuinfo: &str,
    source_path: &str,
    binary_name: &str,
) -> Result<(), String> {
    let (label, required_flags, isa_name): (&str, &[&str], &str) = match policy {
        HostCpuIsaPolicy::X86_64V3 => ("flags", &["avx2", "bmi1", "bmi2"], "x86-64-v3 SIMD"),
        HostCpuIsaPolicy::Aarch64Asimd => (
            "Features",
            &["asimd", "crc32", "sha2"],
            "ARMv8+ NEON/CRC32/SHA2",
        ),
        HostCpuIsaPolicy::Aarch64NeoverseN1 => (
            "Features",
            &["asimd", "crc32", "sha2", "atomics", "asimddp", "aes"],
            "ARMv8.2+ Neoverse-N1 (NEON/CRC32/SHA2/LSE/DotProd/AES)",
        ),
        HostCpuIsaPolicy::Aarch64NeoverseV2 => (
            "Features",
            &[
                "asimd", "crc32", "sha2", "atomics", "asimddp", "aes", "sve", "sve2", "i8mm",
                "bf16",
            ],
            "ARMv9.0-A Neoverse-V2 / AWS Graviton4 (SVE2/I8MM/BF16)",
        ),
        HostCpuIsaPolicy::Unchecked => return Ok(()),
    };

    let Some(feature_rhs) = cpuinfo.lines().find_map(|line| {
        let (lhs, rhs) = line.split_once(':')?;
        (lhs.trim() == label).then_some(rhs)
    }) else {
        return Ok(());
    };

    for &required in required_flags {
        if !feature_rhs.split_whitespace().any(|tok| tok == required) {
            return Err(format!(
                "[{binary_name}] ERROR: {binary_name} requires {isa_name} ({required} missing in {source_path})."
            ));
        }
    }
    Ok(())
}

/// Verifies host CPU instruction-set features against [`HostCpuIsaPolicy::current_target()`],
/// exiting with [`EX_CONFIG_EXIT_CODE`] (`78`) if `/proc/cpuinfo` (`PVAULT_CPUINFO_PATH`) reports
/// a missing required SIMD instruction set.
pub fn verify_host_cpu_features(binary_name: &str) {
    let cpuinfo_path =
        std::env::var("PVAULT_CPUINFO_PATH").unwrap_or_else(|_| "/proc/cpuinfo".to_owned());
    let Ok(cpuinfo) = std::fs::read_to_string(&cpuinfo_path) else {
        return;
    };
    if let Err(msg) = verify_cpuinfo_text(
        HostCpuIsaPolicy::current_target(),
        &cpuinfo,
        &cpuinfo_path,
        binary_name,
    ) {
        eprintln!("{msg}");
        std::process::exit(EX_CONFIG_EXIT_CODE);
    }
}

/// Execution topology for the global Rayon compute pool (`INV-DOMAIN-ADT-NICHE-0`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RayonPoolMode {
    /// Dedicated background Rayon worker threads (`>= 1`).
    DedicatedWorkers(NonZeroUsize),
    /// Single-thread inline execution on the calling thread (`threads == 1` with `PVAULT_RAYON_USE_CURRENT_THREAD=1`),
    /// used by Callgrind `--toggle-collect="*Bencher*iter*"` so all `par_iter()` instructions execute in the caller's thread scope.
    CurrentThreadCallingScope,
}

impl RayonPoolMode {
    /// Resolves the [`RayonPoolMode`] from `override_threads` and environment configuration.
    #[must_use]
    pub fn resolve(override_threads: Option<usize>) -> Self {
        let threads = resolve_compute_threads(override_threads).max(1);
        let use_current = std::env::var("PVAULT_RAYON_USE_CURRENT_THREAD")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if threads == 1 && use_current {
            Self::CurrentThreadCallingScope
        } else {
            let nz = NonZeroUsize::new(threads).unwrap_or(NonZeroUsize::MIN);
            Self::DedicatedWorkers(nz)
        }
    }

    /// Returns the effective logical thread count (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn thread_count(self) -> usize {
        match self {
            Self::DedicatedWorkers(n) => n.get(),
            Self::CurrentThreadCallingScope => 1,
        }
    }
}

/// Niche-optimized target open file descriptor ceiling (`size_of::<Option<FdLimitCeiling>>() == 8`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FdLimitCeiling(pub NonZeroU64);

const _: () = {
    assert!(core::mem::size_of::<FdLimitCeiling>() == 8);
    assert!(core::mem::size_of::<Option<FdLimitCeiling>>() == 8);
};

impl FdLimitCeiling {
    /// Default target open file descriptor ceiling (`65,536`).
    pub const DEFAULT: Self = match NonZeroU64::new(65_536) {
        Some(v) => Self(v),
        None => unreachable!(),
    };

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl Default for FdLimitCeiling {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Outcome of raising the process soft `RLIMIT_NOFILE` open file descriptor ceiling.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FdLimitStatus {
    Elevated {
        previous_soft: u64,
        active_soft: u64,
        hard_ceiling: u64,
    },
    Unchanged {
        active_soft: u64,
        hard_ceiling: u64,
    },
}

/// Raises the process soft `RLIMIT_NOFILE` limit up to `min(target.get(), hard_ceiling)`.
#[cfg(target_os = "linux")]
#[must_use]
pub fn raise_fd_soft_limit(target: FdLimitCeiling) -> FdLimitStatus {
    let rlim = rustix::process::getrlimit(rustix::process::Resource::Nofile);
    let prev_soft = rlim.current.unwrap_or(u64::MAX);
    let hard = rlim.maximum.unwrap_or(u64::MAX);
    let desired = target.get().min(hard);
    if desired > prev_soft {
        let new_rlim = rustix::process::Rlimit {
            current: Some(desired),
            maximum: rlim.maximum,
        };
        if rustix::process::setrlimit(rustix::process::Resource::Nofile, new_rlim).is_ok() {
            return FdLimitStatus::Elevated {
                previous_soft: prev_soft,
                active_soft: desired,
                hard_ceiling: hard,
            };
        }
    }
    FdLimitStatus::Unchanged {
        active_soft: prev_soft,
        hard_ceiling: hard,
    }
}

#[cfg(not(target_os = "linux"))]
pub fn raise_fd_soft_limit(_target: FdLimitCeiling) -> FdLimitStatus {
    FdLimitStatus::Unchanged {
        active_soft: 0,
        hard_ceiling: 0,
    }
}

/// Counts distinct physical CPU cores reported by Linux `/proc/cpuinfo` as unique
/// `(physical id, core id)` pairs. Returns `None` if `/proc/cpuinfo` is unavailable
/// or does not report topology IDs.
#[must_use]
pub fn physical_core_count() -> Option<usize> {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut cores: HashSet<(String, String)> = HashSet::new();
    let mut package: Option<&str> = None;
    let mut core: Option<&str> = None;
    for line in cpuinfo.lines() {
        let Some((key, value)) = line.split_once(':') else {
            package = None;
            core = None;
            continue;
        };
        match key.trim() {
            "physical id" => package = Some(value.trim()),
            "core id" => core = Some(value.trim()),
            _ => continue,
        }
        if let (Some(pkg), Some(c)) = (package, core) {
            cores.insert((pkg.to_owned(), c.to_owned()));
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// Resolves the optimal number of Rayon compute threads for the current host/container:
/// 1. Explicit `override_threads` (if `Some(> 0)`),
/// 2. `PVAULT_THREADS` environment variable,
/// 3. `RAYON_NUM_THREADS` environment variable,
/// 4. `PvaultResourceConfig::global().ingest.compute_threads` (`pvault.toml` or hardware default).
#[must_use]
pub fn resolve_compute_threads(override_threads: Option<usize>) -> usize {
    if let Some(n) = override_threads.filter(|&n| n > 0) {
        return n;
    }
    for env_key in ["PVAULT_THREADS", "RAYON_NUM_THREADS"] {
        if let Some(n) = std::env::var(env_key)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
        {
            return n;
        }
    }
    crate::config::PvaultResourceConfig::global()
        .ingest
        .compute_threads
        .get()
        .get()
}

/// Initializes the global Rayon thread pool once using [`resolve_compute_threads`] and elevates
/// the soft `RLIMIT_NOFILE` ceiling.
/// Subsequent calls return the already-configured thread count.
pub fn init_rayon_pool(override_threads: Option<usize>) -> usize {
    *INITIALIZED_THREADS.get_or_init(|| {
        let _ = raise_fd_soft_limit(FdLimitCeiling::DEFAULT);
        let mode = RayonPoolMode::resolve(override_threads);
        let threads = mode.thread_count();
        let mut builder = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|idx| format!("pvault-compute-{idx}"));
        if mode == RayonPoolMode::CurrentThreadCallingScope {
            builder = builder.use_current_thread();
        }
        let _ = builder.build_global();
        threads
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verify_cpuinfo_text_x86_64_and_aarch64_graviton() {
        let valid_x86 = "processor\t: 0\nflags\t\t: fpu sse4_2 popcnt avx avx2 bmi1 bmi2\n";
        assert!(
            verify_cpuinfo_text(
                HostCpuIsaPolicy::X86_64V3,
                valid_x86,
                "/proc/cpuinfo",
                "pvault"
            )
            .is_ok()
        );

        let missing_bmi2 = "processor\t: 0\nflags\t\t: fpu sse4_2 popcnt avx avx2 bmi1\n";
        let err = verify_cpuinfo_text(
            HostCpuIsaPolicy::X86_64V3,
            missing_bmi2,
            "/proc/cpuinfo",
            "pvault",
        )
        .unwrap_err();
        assert!(err.contains("bmi2 missing"), "got: {err}");
        assert!(err.contains("[pvault] ERROR:"), "got: {err}");

        let valid_graviton = "processor\t: 0\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp\n";
        assert!(
            verify_cpuinfo_text(
                HostCpuIsaPolicy::Aarch64Asimd,
                valid_graviton,
                "/proc/cpuinfo",
                "pvault-server"
            )
            .is_ok()
        );

        let missing_sha2 = "processor\t: 0\nFeatures\t: fp asimd crc32\n";
        let err_arm = verify_cpuinfo_text(
            HostCpuIsaPolicy::Aarch64Asimd,
            missing_sha2,
            "/proc/cpuinfo",
            "pvault-server",
        )
        .unwrap_err();
        assert!(err_arm.contains("sha2 missing"), "got: {err_arm}");

        let valid_n1 = "processor\t: 0\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimddp\n";
        assert!(
            verify_cpuinfo_text(
                HostCpuIsaPolicy::Aarch64NeoverseN1,
                valid_n1,
                "/proc/cpuinfo",
                "pvault"
            )
            .is_ok()
        );

        let missing_dotprod = "processor\t: 0\nFeatures\t: fp asimd aes sha2 crc32 atomics\n";
        let err_n1 = verify_cpuinfo_text(
            HostCpuIsaPolicy::Aarch64NeoverseN1,
            missing_dotprod,
            "/proc/cpuinfo",
            "pvault",
        )
        .unwrap_err();
        assert!(err_n1.contains("asimddp missing"), "got: {err_n1}");

        let valid_graviton4 = "processor\t: 0\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics asimddp sve sve2 i8mm bf16\n";
        assert!(
            verify_cpuinfo_text(
                HostCpuIsaPolicy::Aarch64NeoverseV2,
                valid_graviton4,
                "/proc/cpuinfo",
                "pvault-server"
            )
            .is_ok()
        );

        let graviton3_no_sve2 = "processor\t: 0\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics asimddp sve i8mm bf16\n";
        let err_v2 = verify_cpuinfo_text(
            HostCpuIsaPolicy::Aarch64NeoverseV2,
            graviton3_no_sve2,
            "/proc/cpuinfo",
            "pvault-server",
        )
        .unwrap_err();
        assert!(err_v2.contains("sve2 missing"), "got: {err_v2}");

        // Foreign-architecture `/proc/cpuinfo` without target label is ignored cleanly.
        assert!(
            verify_cpuinfo_text(
                HostCpuIsaPolicy::X86_64V3,
                valid_graviton,
                "/proc/cpuinfo",
                "pvault"
            )
            .is_ok()
        );

        // `Unchecked` permits any host CPU (used on non-AVX2 custom x86-64 builds and non-Linux).
        assert!(
            verify_cpuinfo_text(
                HostCpuIsaPolicy::Unchecked,
                missing_bmi2,
                "/proc/cpuinfo",
                "pvault"
            )
            .is_ok()
        );
    }

    #[test]
    fn test_current_target_policy_couples_x86_avx2_compile_feature() {
        let policy = HostCpuIsaPolicy::current_target();
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        assert_eq!(policy, HostCpuIsaPolicy::X86_64V3);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        assert_eq!(policy, HostCpuIsaPolicy::Unchecked);
        #[cfg(not(target_arch = "x86_64"))]
        let _ = policy;
    }
}
