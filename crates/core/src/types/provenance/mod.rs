//! Structured Dataset Provenance, License Guardrails, & Multi-File Input Lineage Digests
//! (`pvault_core::types::provenance`).
//!
//! Enforces:
//! - `Sha256Digest` and `BiologicalContentDigest` are distinct 32-byte types with a `NonZeroU64`
//!   leading-lane niche (`size_of::<Option<Sha256Digest>>() == 32`).
//! - `LicenseKind` (`#[repr(u8)]`, non-zero discriminants `1..=255`) has a 1-byte `Option` niche
//!   (`size_of::<Option<LicenseKind>>() == 1`), and `LicensePolicy<'a>` ties legal obligations
//!   (e.g. mandatory `citation` and `modification_notice` for `CC-BY-4.0`) to enum variants at compile time.
//! - `InputLineageTopology<'a>` models single-stream, paired-file, 3/4-file `ColabFold` TSV quartet,
//!   and multi-shard structure directory ingests as a closed sum type.
//! - `RawProvenanceBlock` is a fixed `1,024`-byte (`16` cache lines) `#[repr(C)]` `Pod + Zeroable`
//!   descriptor stored at offset `31,744..32,768` (`HEADER_PAGE_BYTES - 1024`) of Section 0 in both
//!   `.pvault` and `.p3d` containers, protected by `block_crc32c` and decoded zero-copy via `ProvenanceView<'a>`.

pub mod digest;
pub mod policy;
pub mod wire;

pub use digest::*;
pub use policy::*;
pub use wire::*;

/// 8-byte magic signature identifying a stamped `RawProvenanceBlock` in Section 0 (`31,744..32,768`).
pub const PROVENANCE_MAGIC: [u8; 8] = *b"PVPROV01";
/// Current `RawProvenanceBlock` wire version (`1`).
pub const PROVENANCE_VERSION: u8 = 1;
/// Exact byte size of `RawProvenanceBlock` (`1,024` bytes = `16` CPU cache lines).
pub const PROVENANCE_BLOCK_BYTES: usize = 1024;
/// Byte offset of `RawProvenanceBlock` inside the `32,768`-byte Section 0 header page (`31,744`).
pub const PROVENANCE_BLOCK_OFFSET: usize = 32 * 1024 - PROVENANCE_BLOCK_BYTES;
/// Maximum inline input artifact slots stored in `RawProvenanceBlock` (`5`).
pub const MAX_PROVENANCE_ARTIFACTS: usize = 5;
/// Inline UTF-8 string table capacity inside `RawProvenanceBlock` (`648` bytes).
pub const PROVENANCE_STRING_ARENA_BYTES: usize = 648;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::Sha256Hasher;
    use crate::types::{Residue, SeqHash64, TaxId};

    #[test]
    fn raw_provenance_block_roundtrips_colabfold_quartet_zero_copy() {
        let mut prov = DatasetProvenance::from_preset(ProvenancePreset::UniRef30, "2023_02");
        prov.ingested_at_unix_secs = 1_729_660_000;
        let seq_sha = Sha256Hasher::digest(b"seq_tsv_payload");
        let hdr_sha = Sha256Hasher::digest(b"hdr_tsv_payload");
        let aln_sha = Sha256Hasher::digest(b"aln_tsv_payload");
        let tar_sha = Sha256Hasher::digest(b"uniref30_2302.tar.gz");

        let topo = OwnedInputLineageTopology::ColabFoldQuartet {
            seq_tsv: OwnedInputArtifact::new("uniref30_2302_seq.tsv.gz", 12_345_678, Some(seq_sha)),
            header_tsv: OwnedInputArtifact::new("uniref30_2302_h.tsv.gz", 4_567_890, Some(hdr_sha)),
            aln_tsv: OwnedInputArtifact::new("uniref30_2302_aln.tsv.gz", 23_456_789, Some(aln_sha)),
            cluster_tsv: None,
            parent_tarball: Some(OwnedInputArtifact::new(
                "uniref30_2302.tar.gz",
                49_000_000_000,
                Some(tar_sha),
            )),
        };
        prov.merkle_root_sha256 = topo.compute_merkle_root();
        prov.topology = Some(topo);

        let mut acc = BiologicalContentAccumulator::new();
        acc.record_sequence(
            SeqHash64::compute(&[Residue::A, Residue::C, Residue::D]),
            TaxId::new(9606),
            "UniRef100_P12345",
            3,
        );
        prov.biological_content_digest = acc.finalize();

        let raw = RawProvenanceBlock::encode(&prov).unwrap();
        let view = ProvenanceView::parse_and_validate(&raw).unwrap().unwrap();
        assert_eq!(view.preset, ProvenancePreset::UniRef30);
        assert_eq!(view.release_version, "2023_02");
        assert_eq!(view.license_policy.spdx_id(), "CC-BY-4.0");
        assert_eq!(view.to_owned_provenance(), prov);
    }

    #[test]
    fn biological_content_accumulator_is_order_independent() {
        let h1 = SeqHash64::compute(&[Residue::M, Residue::A]);
        let h2 = SeqHash64::compute(&[Residue::W, Residue::F, Residue::Y]);

        let mut a = BiologicalContentAccumulator::new();
        a.record_sequence(h1, TaxId::new(9606), "P00001", 2);
        a.record_sequence(h2, TaxId::new(562), "P00002", 3);

        let mut b = BiologicalContentAccumulator::new();
        b.record_sequence(h2, TaxId::new(562), "P00002", 3);
        b.record_sequence(h1, TaxId::new(9606), "P00001", 2);

        assert_eq!(a.finalize(), b.finalize());
    }

    #[test]
    fn corrupted_provenance_block_fails_crc32c_validation() {
        let prov = DatasetProvenance::from_preset(ProvenancePreset::PfamA, "39.0");
        let mut raw = RawProvenanceBlock::encode(&prov).unwrap();
        raw.string_arena[0] ^= 0xFF;
        assert!(ProvenanceView::parse_and_validate(&raw).is_err());
    }

    #[test]
    fn infer_from_filename_recognizes_2025_and_2026_releases() {
        assert_eq!(
            ProvenancePreset::infer_from_filename("pfam_a.pvault"),
            Some((ProvenancePreset::PfamA, "39.0"))
        );
        assert_eq!(
            ProvenancePreset::infer_from_filename("uniref30_2601.pvault"),
            Some((ProvenancePreset::UniRef30, "2026_01"))
        );
        assert_eq!(
            ProvenancePreset::infer_from_filename("sprot2503.pvault"),
            Some((ProvenancePreset::UniProtSwissProt, "2025_03"))
        );
        assert_eq!(
            ProvenancePreset::infer_from_filename("mini_swissprot2503"),
            Some((ProvenancePreset::UniProtSwissProt, "2025_03"))
        );
        assert_eq!(
            ProvenancePreset::infer_from_filename("pdb100_230517.pvault"),
            Some((ProvenancePreset::WwPdb, "230517"))
        );
        assert_eq!(
            ProvenancePreset::infer_from_filename("wwpdb.p3d"),
            Some((ProvenancePreset::WwPdb, "current"))
        );
    }
}
