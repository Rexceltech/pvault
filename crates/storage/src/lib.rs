//! `pvault-storage`: Dual-Mode Storage Engine (`.pvault` / `.p3d`), Stockholm Ingestion Types,
//! `RoaringBitmap` Metadata Index, and Zero-Copy Reader Accessors.

pub mod backend;
pub use backend::ScopedSequentialGuard;
pub mod config;
pub mod format;
pub mod metadata;
pub mod pdom;
pub use metadata::MonotonicRunBitmap;
pub mod p3d;
pub mod reader;
pub use reader::{RangeAClusterScanStrategy, discover_sibling_domain_vaults};
pub mod runtime;
pub use runtime::RayonPoolMode;
pub mod spool;
pub mod syncmer_index;
pub mod taxonomy;
pub mod writer;
