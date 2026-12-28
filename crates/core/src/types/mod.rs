//! Domain-Driven Type System & Niche Optimization Rules (`pvault_core::types`).
//!
//! Enforces strict domain types across all crates. Raw primitive slices (`&[u8]`, `u32`, `u16`)
//! are forbidden in public function signatures outside low-level bitstream I/O and Pod disk boundary structs.

pub mod accession;
pub mod alphabet;
pub mod coords;
pub mod ids;
pub mod provenance;
pub mod raw_p3d;
pub mod raw_pvault;
pub mod resource;
pub mod windows;

pub use accession::*;
pub use alphabet::*;
pub use coords::*;
pub use ids::*;
pub use provenance::*;
pub use raw_p3d::*;
pub use raw_pvault::*;
pub use resource::*;
pub use windows::*;

/// Closed 1-byte estimator basis discriminator clarifying how an effective alignment depth (`Neff`)
/// was computed (`size_of::<Option<NeffBasisKind>>() == 1`, `INV-NEFF-BASIS-TRANSPARENCY-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NeffBasisKind {
    /// Horvitz–Thompson cluster-level Ekeberg 80%-ID `Neff` estimate (`inspect_cluster` / `cluster_neff`).
    HorvitzThompsonCluster = 1,
    /// Raw un-rescaled sample Ekeberg 80%-ID `Neff` of the `<= 2,048`-row MSA pool fed to `PVVEP08`
    /// or sampled for cross-cluster/contrast analysis (`msa_neff`).
    RawSampleEkebergPool = 2,
}

impl NeffBasisKind {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HorvitzThompsonCluster => "horvitz_thompson_cluster",
            Self::RawSampleEkebergPool => "raw_sample_ekeberg_pool",
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<NeffBasisKind>() == 1);
    assert!(core::mem::size_of::<Option<NeffBasisKind>>() == 1);
};
