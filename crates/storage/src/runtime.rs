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
