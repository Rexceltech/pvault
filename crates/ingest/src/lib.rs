//! `pvault-ingest`: Streaming Corpus Ingestion Engine (Stockholm, `.a3m`, `.a3m.tar.gz`,
//! `MMseqs2` `ffindex`/`ffdata`, `FASTA + cluster.tsv`, 4-File `ColabFold` Quartets,
//! PDB/mmCIF 3D Structure Ingestion, and 3Di Codebook Training).

pub mod a3m_ingest;
pub mod p3d_ingest;
pub use pvault_3d::pdb_ingest;
pub mod stockholm;
pub(crate) mod tar_header;
pub mod train_3di;

pub use a3m_ingest::*;
pub use p3d_ingest::*;
pub use pdb_ingest::*;
pub use stockholm::*;
pub use train_3di::*;
