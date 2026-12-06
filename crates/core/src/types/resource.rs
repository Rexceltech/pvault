//! Domain-Driven Resource Governance & Niche-Optimized Budget Types.
//!
//! Enforces strict zero-cost domain types for byte budgets, item count ceilings, thread counts,
//! configuration provenance tags, and dual-trigger batching across ingest, query, and server caches.

use core::fmt;
use core::num::{NonZeroU64, NonZeroUsize};
use core::str::FromStr;
use serde::{Deserialize, Serialize};

/// Strictly positive byte budget or memory ceiling (`1..=u64::MAX`).
///
/// Uses [`NonZeroU64`] so `Option<ByteBudget>` occupies exactly 8 bytes via niche optimization.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ByteBudget(pub NonZeroU64);

const _: () = {
    assert!(core::mem::size_of::<ByteBudget>() == 8);
    assert!(core::mem::size_of::<Option<ByteBudget>>() == 8);
};

impl ByteBudget {
    /// Creates a `ByteBudget` from a raw byte count, panicking at compile/init time if `bytes == 0`.
    #[inline]
    #[must_use]
    pub const fn new_const(bytes: u64) -> Self {
        match NonZeroU64::new(bytes) {
            Some(v) => Self(v),
            None => panic!("ByteBudget must be non-zero"),
        }
    }

    /// Creates a `ByteBudget` from a raw byte count, returning `None` if `bytes == 0`.
    #[inline]
    #[must_use]
    pub const fn new(bytes: u64) -> Option<Self> {
        match NonZeroU64::new(bytes) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Creates a `ByteBudget` from a binary kibibyte count (`kib * 1024`).
    #[inline]
    #[must_use]
    pub const fn from_kib(kib: u64) -> Self {
        Self::new_const(kib.saturating_mul(1024))
    }

    /// Creates a `ByteBudget` from a binary mebibyte count (`mib * 1024 * 1024`).
    #[inline]
    #[must_use]
    pub const fn from_mib(mib: u64) -> Self {
        Self::new_const(mib.saturating_mul(1024 * 1024))
    }

    /// Creates a `ByteBudget` from a binary gibibyte count (`gib * 1024 * 1024 * 1024`).
    #[inline]
    #[must_use]
    pub const fn from_gib(gib: u64) -> Self {
        Self::new_const(gib.saturating_mul(1024 * 1024 * 1024))
    }

    /// Returns the raw byte ceiling as `u64`.
    #[inline]
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0.get()
    }

    /// Returns the byte ceiling saturated to `usize`.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Explicit usize::MAX saturation check precedes cast"
    )]
    pub const fn as_usize(self) -> usize {
        if self.0.get() > usize::MAX as u64 {
            usize::MAX
        } else {
            self.0.get() as usize
        }
    }

    /// Clamps the byte budget into `[min_budget, max_budget]`.
    #[inline]
    #[must_use]
    pub const fn clamp_budget(self, min_budget: Self, max_budget: Self) -> Self {
        let v = self.0.get();
        let clamped = if v < min_budget.0.get() {
            min_budget.0.get()
        } else if v > max_budget.0.get() {
            max_budget.0.get()
        } else {
            v
        };
        Self::new_const(clamped)
    }

    /// Formats the byte budget into a compact human-readable binary string (e.g. `"64.00 MiB"`).
    #[must_use]
    pub fn to_human_string(self) -> String {
        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;
        const TIB: u64 = 1024 * 1024 * 1024 * 1024;
        let b = self.0.get();
        if b >= TIB && b.is_multiple_of(TIB) {
            format!("{}TiB", b / TIB)
        } else if b >= GIB && b.is_multiple_of(GIB) {
            format!("{}GiB", b / GIB)
        } else if b >= MIB && b.is_multiple_of(MIB) {
            format!("{}MiB", b / MIB)
        } else if b >= KIB && b.is_multiple_of(KIB) {
            format!("{}KiB", b / KIB)
        } else if b >= GIB {
            format!("{:.2}GiB", b as f64 / GIB as f64)
        } else if b >= MIB {
            format!("{:.2}MiB", b as f64 / MIB as f64)
        } else if b >= KIB {
            format!("{:.2}KiB", b as f64 / KIB as f64)
        } else {
            format!("{b}B")
        }
    }
}

impl fmt::Display for ByteBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_human_string())
    }
}

/// Error returned when parsing a human-readable resource value (`ByteBudget`, `ItemCountCeiling`, `ThreadCount`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceParseError {
    pub input: String,
    pub reason: &'static str,
}

impl fmt::Display for ResourceParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid resource value {:?}: {}",
            self.input, self.reason
        )
    }
}

impl std::error::Error for ResourceParseError {}

impl FromStr for ByteBudget {
    type Err = ResourceParseError;

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Explicit range, sign, and finiteness checks guard fractional byte conversion"
    )]
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "empty byte budget string",
            });
        }
        // Strip underscores used as visual separators (e.g. "67_108_864" or "64_MiB").
        let clean: String = trimmed.chars().filter(|&c| c != '_').collect();
        let split_idx = clean
            .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '+' && c != '-')
            .unwrap_or(clean.len());
        let (num_part, unit_part) = clean.split_at(split_idx);
        let num_str = num_part.trim();
        let unit_str = unit_part.trim().to_ascii_uppercase();

        if num_str.is_empty() || num_str.starts_with('-') {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "byte budget must be a positive number",
            });
        }

        let multiplier: u64 = match unit_str.as_str() {
            "" | "B" | "BYTE" | "BYTES" => 1,
            "K" | "KB" | "KIB" => 1024,
            "M" | "MB" | "MIB" => 1024 * 1024,
            "G" | "GB" | "GIB" => 1024 * 1024 * 1024,
            "T" | "TB" | "TIB" => 1024 * 1024 * 1024 * 1024,
            _ => {
                return Err(ResourceParseError {
                    input: raw.to_owned(),
                    reason: "unknown byte unit suffix (expected B, KiB/KB, MiB/MB, GiB/GB, or TiB/TB)",
                });
            }
        };

        let bytes: u64 = if num_str.contains('.') {
            let val: f64 = num_str.parse().map_err(|_| ResourceParseError {
                input: raw.to_owned(),
                reason: "invalid floating-point number in byte budget",
            })?;
            if !val.is_finite() || val <= 0.0 {
                return Err(ResourceParseError {
                    input: raw.to_owned(),
                    reason: "byte budget must be finite and > 0",
                });
            }
            let scaled = val * (multiplier as f64);
            if scaled > u64::MAX as f64 || scaled < 1.0 {
                return Err(ResourceParseError {
                    input: raw.to_owned(),
                    reason: "byte budget out of u64 range",
                });
            }
            scaled.round() as u64
        } else {
            let val: u64 = num_str.parse().map_err(|_| ResourceParseError {
                input: raw.to_owned(),
                reason: "invalid integer in byte budget",
            })?;
            val.checked_mul(multiplier)
                .ok_or_else(|| ResourceParseError {
                    input: raw.to_owned(),
                    reason: "byte budget overflowed u64",
                })?
        };

        Self::new(bytes).ok_or_else(|| ResourceParseError {
            input: raw.to_owned(),
            reason: "byte budget must be greater than zero",
        })
    }
}

/// Strictly positive item count cap (`1..=usize::MAX`).
///
/// Used for cluster counts, sequence counts, page batch limits, ticket limits, and handle store limits.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ItemCountCeiling(pub NonZeroUsize);

const _: () = {
    assert!(core::mem::size_of::<ItemCountCeiling>() == core::mem::size_of::<usize>());
    assert!(core::mem::size_of::<Option<ItemCountCeiling>>() == core::mem::size_of::<usize>());
};

impl ItemCountCeiling {
    #[inline]
    #[must_use]
    pub const fn new_const(count: usize) -> Self {
        match NonZeroUsize::new(count) {
            Some(v) => Self(v),
            None => panic!("ItemCountCeiling must be non-zero"),
        }
    }

    #[inline]
    #[must_use]
    pub const fn new(count: usize) -> Option<Self> {
        match NonZeroUsize::new(count) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub const fn clamp_items(self, min_items: Self, max_items: Self) -> Self {
        let v = self.0.get();
        let clamped = if v < min_items.0.get() {
            min_items.0.get()
        } else if v > max_items.0.get() {
            max_items.0.get()
        } else {
            v
        };
        Self::new_const(clamped)
    }
}

impl fmt::Display for ItemCountCeiling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.get())
    }
}

impl FromStr for ItemCountCeiling {
    type Err = ResourceParseError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let clean: String = raw.trim().chars().filter(|&c| c != '_').collect();
        let parsed: usize = clean.parse().map_err(|_| ResourceParseError {
            input: raw.to_owned(),
            reason: "expected positive integer item count",
        })?;
        Self::new(parsed).ok_or_else(|| ResourceParseError {
            input: raw.to_owned(),
            reason: "item count ceiling must be greater than zero",
        })
    }
}

/// Strictly positive worker thread count (`1..=1024`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ThreadCount(pub NonZeroUsize);

const _: () = {
    assert!(core::mem::size_of::<ThreadCount>() == core::mem::size_of::<usize>());
    assert!(core::mem::size_of::<Option<ThreadCount>>() == core::mem::size_of::<usize>());
};

impl ThreadCount {
    #[inline]
    #[must_use]
    pub const fn new_const(threads: usize) -> Self {
        match NonZeroUsize::new(threads) {
            Some(v) => Self(v),
            None => panic!("ThreadCount must be non-zero"),
        }
    }

    #[inline]
    #[must_use]
    pub const fn new(threads: usize) -> Option<Self> {
        match NonZeroUsize::new(threads) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub const fn clamp_threads(self, min_threads: Self, max_threads: Self) -> Self {
        let v = self.0.get();
        let clamped = if v < min_threads.0.get() {
            min_threads.0.get()
        } else if v > max_threads.0.get() {
            max_threads.0.get()
        } else {
            v
        };
        Self::new_const(clamped)
    }
}

impl fmt::Display for ThreadCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.get())
    }
}

impl FromStr for ThreadCount {
    type Err = ResourceParseError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let clean: String = raw.trim().chars().filter(|&c| c != '_').collect();
        let parsed: usize = clean.parse().map_err(|_| ResourceParseError {
            input: raw.to_owned(),
            reason: "expected positive integer thread count",
        })?;
        Self::new(parsed).ok_or_else(|| ResourceParseError {
            input: raw.to_owned(),
            reason: "thread count must be greater than zero",
        })
    }
}

/// Closed configuration provenance tag with non-zero discriminants (`1..=4`).
///
/// Ordered strictly by precedence: `HardwareDefault < ConfigFile < EnvVar < CliFlag`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigSource {
    /// Derived automatically from cgroup v2 / host CPU & RAM physics formulas.
    HardwareDefault = 1,
    /// Loaded from `pvault.toml`.
    ConfigFile = 2,
    /// Overridden via `PVAULT_*` or `RAYON_NUM_THREADS` environment variable.
    EnvVar = 3,
    /// Explicitly specified via command-line flag.
    CliFlag = 4,
}

const _: () = {
    assert!(core::mem::size_of::<ConfigSource>() == 1);
    assert!(core::mem::size_of::<Option<ConfigSource>>() == 1);
};

impl ConfigSource {
    /// Returns the short canonical label (`"default"`, `"file"`, `"env"`, `"cli"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardwareDefault => "default",
            Self::ConfigFile => "file",
            Self::EnvVar => "env",
            Self::CliFlag => "cli",
        }
    }
}

impl fmt::Display for ConfigSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pairs a strongly-typed configuration value `T` with its resolution provenance [`ConfigSource`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourcedValue<T> {
    pub value: T,
    pub source: ConfigSource,
}

impl<T> SourcedValue<T> {
    /// Constructs a new `SourcedValue` at `HardwareDefault` provenance.
    #[inline]
    #[must_use]
    pub const fn hardware_default(value: T) -> Self {
        Self {
            value,
            source: ConfigSource::HardwareDefault,
        }
    }

    /// Constructs a new `SourcedValue` with an explicit provenance source.
    #[inline]
    #[must_use]
    pub const fn new(value: T, source: ConfigSource) -> Self {
        Self { value, source }
    }

    /// Returns a reference to the active value.
    #[inline]
    #[must_use]
    pub const fn as_ref(&self) -> &T {
        &self.value
    }

    /// Applies an override if `new_source >= self.source`.
    #[inline]
    pub fn apply_override(&mut self, new_value: T, new_source: ConfigSource) {
        if new_source >= self.source {
            self.value = new_value;
            self.source = new_source;
        }
    }
}

impl<T: Copy> SourcedValue<T> {
    /// Returns the active value by copy.
    #[inline]
    #[must_use]
    pub const fn get(self) -> T {
        self.value
    }
}

/// Hard architectural ceiling on the number of `.pvault` datasets in a federated group (`1..=16`).
pub const MAX_FEDERATED_VAULTS: usize = 16;

fn validate_ascii_catalog_token(raw: &str) -> Result<&str, ResourceParseError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ResourceParseError {
            input: raw.to_owned(),
            reason: "vault identifier must not be empty",
        });
    }
    if trimmed.len() > 128 {
        return Err(ResourceParseError {
            input: raw.to_owned(),
            reason: "vault identifier exceeds 128 bytes",
        });
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
        return Err(ResourceParseError {
            input: raw.to_owned(),
            reason: "vault identifier must not contain path separators or '..'",
        });
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_graphic() && !matches!(b, b',' | b';' | b'=' | b'+' | b'"' | b'\''))
    {
        return Err(ResourceParseError {
            input: raw.to_owned(),
            reason: "vault identifier must contain only printable ASCII characters without delimiters (',', ';', '=', '+')",
        });
    }
    Ok(trimmed)
}

/// Validated non-empty `.pvault` dataset filename or canonical stem (`1..=128` ASCII bytes, no path separators).
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct VaultIdentifier(String);

impl<'de> Deserialize<'de> for VaultIdentifier {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::new(&raw).map_err(serde::de::Error::custom)
    }
}

impl VaultIdentifier {
    /// Validates and constructs a [`VaultIdentifier`] from a raw string slice.
    ///
    /// # Errors
    /// Returns [`ResourceParseError`] if `raw` is empty, exceeds 128 bytes, contains non-ASCII or
    /// control characters, path separators (`/`, `\`), or `..`.
    pub fn new(raw: &str) -> Result<Self, ResourceParseError> {
        Ok(Self(validate_ascii_catalog_token(raw)?.to_owned()))
    }

    /// Returns the identifier as a `&str`.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns the built-in `"default.pvault"` fallback identifier.
    #[inline]
    #[must_use]
    pub fn default_fallback() -> Self {
        Self("default.pvault".to_owned())
    }
}

impl core::borrow::Borrow<str> for VaultIdentifier {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for VaultIdentifier {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VaultIdentifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for VaultIdentifier {
    type Err = ResourceParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

/// Validated non-empty named vault group key (`1..=128` ASCII bytes, no path separators),
/// statically distinct from [`VaultIdentifier`] so vault stems and group names cannot be confused
/// in `VaultCatalog` map keys.
#[repr(transparent)]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct VaultGroupName(String);

impl<'de> Deserialize<'de> for VaultGroupName {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::new(&raw).map_err(serde::de::Error::custom)
    }
}

impl VaultGroupName {
    /// Validates and constructs a [`VaultGroupName`] from a raw string slice.
    ///
    /// # Errors
    /// Returns [`ResourceParseError`] if `raw` is empty, exceeds 128 bytes, contains non-ASCII or
    /// control characters, path separators (`/`, `\`), or `..`.
    pub fn new(raw: &str) -> Result<Self, ResourceParseError> {
        Ok(Self(validate_ascii_catalog_token(raw)?.to_owned()))
    }

    /// Returns the group name as a `&str`.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl core::borrow::Borrow<str> for VaultGroupName {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for VaultGroupName {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VaultGroupName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for VaultGroupName {
    type Err = ResourceParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl From<VaultIdentifier> for VaultGroupName {
    #[inline]
    fn from(id: VaultIdentifier) -> Self {
        Self(id.0)
    }
}

/// Target specification for a configured vault group (`*` / `all` wildcard vs explicit `.pvault` member list).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VaultGroupTarget {
    /// Expands dynamically at server startup to all loaded `.pvault` datasets (`1..=16`).
    AllLoaded,
    /// Expands to an ordered, deduplicated list of explicit `.pvault` member filenames (`1..=16`).
    ExplicitMembers(Vec<VaultIdentifier>),
}

/// Named vault grouping parsed from `[server] vault_groups` or `PVAULT_VAULT_GROUPS`
/// (e.g. `"colabfold=uniref30_2302.pvault+colabfold_envdb_202108.pvault,all=*"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultGroupSpec {
    pub name: VaultIdentifier,
    pub target: VaultGroupTarget,
}

impl VaultGroupSpec {
    /// Returns the built-in `"all=*"` group specification (`VaultGroupTarget::AllLoaded`).
    #[must_use]
    pub fn default_all() -> Self {
        Self {
            name: VaultIdentifier("all".to_owned()),
            target: VaultGroupTarget::AllLoaded,
        }
    }

    /// Parses a single `<group_name>=<member1>+<member2>` or `<group_name>=*` specification.
    ///
    /// # Errors
    /// Returns [`ResourceParseError`] if syntax is malformed or member count exceeds [`MAX_FEDERATED_VAULTS`].
    pub fn parse_one(raw: &str) -> Result<Self, ResourceParseError> {
        let trimmed = raw.trim();
        let Some((raw_name, raw_rhs)) = trimmed.split_once('=') else {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "vault group specification must have format `<group_name>=<member1>+<member2>` or `<group_name>=*`",
            });
        };
        let name = VaultIdentifier::new(raw_name)?;
        let rhs = raw_rhs.trim();
        if rhs.is_empty() {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "vault group target after '=' must not be empty",
            });
        }
        if rhs == "*" || rhs.eq_ignore_ascii_case("all") {
            return Ok(Self {
                name,
                target: VaultGroupTarget::AllLoaded,
            });
        }
        let mut members = Vec::new();
        for token in rhs.split(['+', ',']) {
            let member = VaultIdentifier::new(token)?;
            if !members.contains(&member) {
                members.push(member);
            }
        }
        if members.is_empty() {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "vault group must specify at least one member `.pvault`",
            });
        }
        if members.len() > MAX_FEDERATED_VAULTS {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "vault group exceeds maximum of 16 member vaults",
            });
        }
        Ok(Self {
            name,
            target: VaultGroupTarget::ExplicitMembers(members),
        })
    }

    /// Parses a comma-separated list of vault group specifications:
    /// `"colabfold=uniref30_2302.pvault+colabfold_envdb_202108.pvault,all=*"`.
    ///
    /// # Errors
    /// Returns [`ResourceParseError`] if the list is empty, exceeds [`MAX_FEDERATED_VAULTS`] groups,
    /// or any entry is malformed.
    pub fn parse_list(raw: &str) -> Result<Vec<Self>, ResourceParseError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "vault_groups specification must not be empty",
            });
        }
        let mut specs: Vec<Self> = Vec::new();
        let group_delim = if trimmed.contains(';') { ';' } else { ',' };
        for entry in trimmed.split(group_delim) {
            let entry_trimmed = entry.trim();
            if entry_trimmed.is_empty() {
                return Err(ResourceParseError {
                    input: raw.to_owned(),
                    reason: "vault_groups contains an empty comma-separated entry",
                });
            }
            let spec = Self::parse_one(entry_trimmed)?;
            if let Some(existing) = specs.iter_mut().find(|s| s.name == spec.name) {
                *existing = spec;
            } else {
                specs.push(spec);
            }
        }
        if specs.len() > MAX_FEDERATED_VAULTS {
            return Err(ResourceParseError {
                input: raw.to_owned(),
                reason: "vault_groups exceeds maximum of 16 configured groups",
            });
        }
        Ok(specs)
    }
}

/// Cohesive dual-trigger batching policy (`(ByteBudget, ItemCountCeiling)`).
///
/// Triggers a flush as soon as **either** the accumulated payload bytes reach `max_bytes`
/// **or** the accumulated item count reaches `max_items`, while always guaranteeing forward
/// progress (`current_items > 0`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualBatchTrigger {
    pub max_bytes: ByteBudget,
    pub max_items: ItemCountCeiling,
}

const _: () = {
    assert!(core::mem::size_of::<DualBatchTrigger>() == 16);
    assert!(core::mem::size_of::<Option<DualBatchTrigger>>() == 16);
};

impl DualBatchTrigger {
    #[inline]
    #[must_use]
    pub const fn new(max_bytes: ByteBudget, max_items: ItemCountCeiling) -> Self {
        Self {
            max_bytes,
            max_items,
        }
    }

    /// Returns `true` if a non-empty batch (`current_items > 0`) has reached either its byte
    /// budget (`current_bytes >= max_bytes`) or its item ceiling (`current_items >= max_items`).
    #[inline]
    #[must_use]
    pub const fn should_flush(self, current_bytes: u64, current_items: usize) -> bool {
        current_items > 0
            && (current_bytes >= self.max_bytes.as_u64() || current_items >= self.max_items.get())
    }

    /// Returns `true` if adding an incoming item of `incoming_bytes` to a non-empty batch would
    /// exceed `max_bytes` or if `current_items >= max_items`.
    #[inline]
    #[must_use]
    pub const fn should_flush_before_adding(
        self,
        current_bytes: u64,
        current_items: usize,
        incoming_bytes: u64,
    ) -> bool {
        current_items > 0
            && (current_bytes.saturating_add(incoming_bytes) >= self.max_bytes.as_u64()
                || current_items >= self.max_items.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_budget_parsing_and_formatting_roundtrip() {
        assert_eq!(
            "64MiB".parse::<ByteBudget>().unwrap().as_u64(),
            64 * 1024 * 1024
        );
        assert_eq!(
            "64MB".parse::<ByteBudget>().unwrap().as_u64(),
            64 * 1024 * 1024
        );
        assert_eq!(
            "2GiB".parse::<ByteBudget>().unwrap().as_u64(),
            2 * 1024 * 1024 * 1024
        );
        assert_eq!(
            "1.5GiB".parse::<ByteBudget>().unwrap().as_u64(),
            1536 * 1024 * 1024
        );
        assert_eq!(
            "512_KiB".parse::<ByteBudget>().unwrap().as_u64(),
            512 * 1024
        );
        assert_eq!("1048576".parse::<ByteBudget>().unwrap().as_u64(), 1_048_576);
        assert_eq!(ByteBudget::from_mib(64).to_string(), "64MiB");
        assert!("0MiB".parse::<ByteBudget>().is_err());
        assert!("-5MiB".parse::<ByteBudget>().is_err());
        assert!("64XiB".parse::<ByteBudget>().is_err());
    }

    #[test]
    fn config_source_precedence_monotonicity() {
        let mut val = SourcedValue::hardware_default(ByteBudget::from_mib(32));
        assert_eq!(val.source, ConfigSource::HardwareDefault);
        val.apply_override(ByteBudget::from_mib(64), ConfigSource::ConfigFile);
        assert_eq!(val.get(), ByteBudget::from_mib(64));
        assert_eq!(val.source, ConfigSource::ConfigFile);
        // Lower-precedence override must not overwrite higher-precedence value.
        val.apply_override(ByteBudget::from_mib(16), ConfigSource::HardwareDefault);
        assert_eq!(val.get(), ByteBudget::from_mib(64));
        assert_eq!(val.source, ConfigSource::ConfigFile);
        // EnvVar > ConfigFile.
        val.apply_override(ByteBudget::from_mib(128), ConfigSource::EnvVar);
        assert_eq!(val.get(), ByteBudget::from_mib(128));
        assert_eq!(val.source, ConfigSource::EnvVar);
        // CliFlag > EnvVar.
        val.apply_override(ByteBudget::from_mib(256), ConfigSource::CliFlag);
        assert_eq!(val.get(), ByteBudget::from_mib(256));
        assert_eq!(val.source, ConfigSource::CliFlag);
    }

    #[test]
    fn dual_batch_trigger_forward_progress_and_bounds() {
        let trigger = DualBatchTrigger::new(
            ByteBudget::from_mib(64),
            ItemCountCeiling::new_const(16_384),
        );
        // Empty batch never flushes even if incoming bytes are huge.
        assert!(!trigger.should_flush(0, 0));
        assert!(!trigger.should_flush_before_adding(0, 0, 128 * 1024 * 1024));
        // Flushes when byte budget reached.
        assert!(trigger.should_flush(64 * 1024 * 1024, 10));
        // Flushes when item ceiling reached.
        assert!(trigger.should_flush(1024, 16_384));
    }

    #[test]
    fn vault_group_name_and_identifier_validation_and_borrow() {
        let vid = VaultIdentifier::new("sprot2503").expect("valid vault id");
        let gname = VaultGroupName::new("all_curated").expect("valid group name");
        let from_vid = VaultGroupName::from(vid.clone());
        assert_eq!(from_vid.as_str(), "sprot2503");
        assert_eq!(gname.as_str(), "all_curated");
        assert_eq!(gname.to_string(), "all_curated");

        let mut map = std::collections::HashMap::new();
        map.insert(gname.clone(), vec![vid]);
        assert!(map.contains_key("all_curated"));

        for bad in [
            "",
            "   ",
            "bad space",
            "bad/slash",
            "bad\\back",
            "bad..dots",
            "bad,comma",
            "bad=eq",
        ] {
            assert!(VaultGroupName::new(bad).is_err(), "must reject `{bad}`");
            let json_bad = serde_json::to_string(bad).expect("json str");
            assert!(
                serde_json::from_str::<VaultGroupName>(&json_bad).is_err(),
                "serde must reject `{bad}`"
            );
            assert!(
                serde_json::from_str::<VaultIdentifier>(&json_bad).is_err(),
                "VaultIdentifier serde must reject `{bad}`"
            );
        }
    }
}
