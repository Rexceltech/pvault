//! `pvault-ingest`: Streaming Corpus Ingestion Engine (Stockholm, `.a3m`, `.a3m.tar.gz`,
//! `MMseqs2` `ffindex`/`ffdata`, `FASTA + cluster.tsv`, and 4-File `ColabFold` Quartets).

pub mod a3m_ingest;
pub use a3m_ingest::*;
pub use pvault_storage::stockholm;
