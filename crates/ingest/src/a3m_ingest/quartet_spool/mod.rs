//! 128-Bucket Sequential Spool & 4-File `ColabFold` Quartet Execution Engine
//! (`pvault_ingest::a3m_ingest::quartet_spool`).

mod disk_spool;
mod pipeline;
mod router;

#[cfg(test)]
mod tests;

pub use pipeline::{
    parse_colabfold_tsv_quartet, parse_colabfold_tsv_quartet_into_writer,
    parse_colabfold_tsv_quartet_into_writer_with_limits, parse_colabfold_tsv_quartet_with_limits,
};
pub use router::{ClusterBucketId, MidBucketRouter, MidBucketSlot};
