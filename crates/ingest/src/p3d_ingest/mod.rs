//! Streaming Tar/Directory/File 3D Structure Ingestion Pipeline (`pvault_ingest::p3d_ingest`).

mod archive_decompress;
mod chain_assembly;
mod merge;
mod sifts;

#[cfg(test)]
mod tests;

pub use archive_decompress::{DirectoryStructureScan, scan_directory_structure_files};
pub use chain_assembly::{
    P3dIngestErrorPolicy, P3dIngestOptions, P3dIngestReport, ingest_3d_path, ingest_3d_paths,
};
pub use merge::merge_p3d_vaults;
