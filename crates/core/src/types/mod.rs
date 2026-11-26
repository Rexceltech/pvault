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
