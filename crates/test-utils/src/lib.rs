//! Shared deterministic corpus generators and test fixtures for `pvault`
//! single-binary integration suites.

pub mod proptest_strategies;

use pvault_core::blosum::decode_sub_rank;
use pvault_core::types::{Residue, SubRank, TopologyMode, VaultEntityKind};
pub use pvault_ingest::stockholm::{IngestCluster, IngestMember, parse_stockholm_stream};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::fmt::Write as _;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;

/// Generates a deterministic multi-family Stockholm `.seed` stream with known centroid and
/// member sequences, inline insertions, deletions, taxonomy annotations, and family accessions.
#[must_use]
pub fn generate_stockholm_corpus(
    num_families: usize,
    members_per_family: usize,
    centroid_len: usize,
) -> (String, Vec<Vec<Vec<Residue>>>) {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u32 = || -> u32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng & 0xFFFF_FFFF) as u32
    };

    let canonical_aas = &Residue::ALL[0..20];
    let mut stockholm = String::from("# STOCKHOLM 1.0\n");
    let mut expected_families = Vec::with_capacity(num_families);

    for f in 0..num_families {
        let fam_ac = format!("PF{:05}.1", f + 1);
        let fam_id = format!("FAM_{f:04}");
        let _ = writeln!(stockholm, "#=GF ID   {fam_id}");
        let _ = writeln!(stockholm, "#=GF AC   {fam_ac}");

        let ins_col_a = centroid_len / 2;
        let ins_col_b = ins_col_a + 1;
        let aln_width = centroid_len + 2;

        let mut centroid_seq = Vec::with_capacity(centroid_len);
        let mut centroid_aln = Vec::with_capacity(aln_width);
        for col in 0..aln_width {
            if col == ins_col_a || col == ins_col_b {
                centroid_aln.push(b'.');
            } else {
                let aa = canonical_aas[(next_u32() as usize) % 20];
                centroid_seq.push(aa);
                centroid_aln.push(aa.to_ascii_upper());
            }
        }
        if f == 0 && centroid_seq.len() >= 8 {
            let motif = [
                Residue::L,
                Residue::A,
                Residue::A,
                Residue::G,
                Residue::A,
                Residue::S,
            ];
            for (k, &m_aa) in motif.iter().enumerate() {
                centroid_seq[k] = m_aa;
                centroid_aln[k] = m_aa.to_ascii_upper();
            }
        }

        let mut fam_seqs = Vec::with_capacity(members_per_family);
        fam_seqs.push(centroid_seq.clone());

        let c_name = format!("SEQ_{f:04}_0000/1-{}", centroid_seq.len());
        let c_tax = if f % 2 == 0 { 9606 } else { 562 };
        let _ = writeln!(stockholm, "#=GS {c_name} DE Centroid family {f} OX={c_tax}");

        let mut aligned_rows = Vec::with_capacity(members_per_family);
        let centroid_aln_str = String::from_utf8(centroid_aln).unwrap_or_default();
        aligned_rows.push((c_name, centroid_aln_str));

        for m in 1..members_per_family {
            let mut m_seq = Vec::with_capacity(centroid_len + 2);
            let mut m_aln = Vec::with_capacity(aln_width);
            let mut c_idx = 0usize;

            for col in 0..aln_width {
                if col == ins_col_a || col == ins_col_b {
                    if (next_u32() % 100) < 15 {
                        let ins_aa = canonical_aas[(next_u32() as usize) % 20];
                        m_seq.push(ins_aa);
                        m_aln.push(ins_aa.to_ascii_lower());
                    } else {
                        m_aln.push(b'.');
                    }
                } else {
                    let ref_aa = centroid_seq[c_idx];
                    c_idx += 1;
                    let roll = next_u32() % 100;
                    if roll < 80 || (f == 0 && c_idx <= 6) {
                        m_seq.push(ref_aa);
                        m_aln.push(ref_aa.to_ascii_upper());
                    } else if roll < 94 {
                        let rank = SubRank::from_u8((next_u32() % 4) as u8).unwrap_or(SubRank::R0);
                        let mut_aa = decode_sub_rank(ref_aa, rank);
                        m_seq.push(mut_aa);
                        m_aln.push(mut_aa.to_ascii_upper());
                    } else {
                        m_aln.push(b'-');
                    }
                }
            }

            let m_name = format!("SEQ_{f:04}_{m:04}/1-{}", m_seq.len());
            let tax = if m % 3 == 0 { 9606 } else { 83333 };
            let _ = writeln!(stockholm, "#=GS {m_name} DE Homolog {m} TaxID={tax}");
            let m_aln_str = String::from_utf8(m_aln).unwrap_or_default();
            aligned_rows.push((m_name, m_aln_str));
            fam_seqs.push(m_seq);
        }

        for (name, aln_str) in aligned_rows {
            let _ = writeln!(stockholm, "{name:<24} {aln_str}");
        }
        stockholm.push_str("//\n");
        expected_families.push(fam_seqs);
    }

    (stockholm, expected_families)
}

/// Builds a compact 5-sequence test `.pvault` container in `std::env::temp_dir().join(dir_name)`
/// and returns `(temp_dir_path, Arc<VaultReader<LocalMmapStorage>>)`.
pub fn create_small_test_vault(
    dir_name: &str,
) -> anyhow::Result<(PathBuf, Arc<VaultReader<LocalMmapStorage>>)> {
    let temp_dir = std::env::temp_dir().join(dir_name);
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir)?;

    let stockholm = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID TestFam1\n",
        "#=GF AC PF00001.1\n",
        "#=GS P12345.1/1-12 OS Homo sapiens (OX=9606)\n",
        "#=GS Q9Y263.1/1-12 OS Homo sapiens (OX=9606)\n",
        "#=GS A0A001.1/1-12 OS Mus musculus (OX=10090)\n",
        "#=GS A0A002.1/1-12 OS Rattus norvegicus (OX=10116)\n",
        "#=GS A0A003.1/1-12 OS Danio rerio (OX=7955)\n",
        "P12345.1/1-12 MKVLWALLVTGA\n",
        "Q9Y263.1/1-12 MKVLWALLVTGS\n",
        "A0A001.1/1-12 MKVLWSLLVTGA\n",
        "A0A002.1/1-12 MKVLWALLVTGA\n",
        "A0A003.1/1-12 MKVLWALLVTGA\n",
        "//\n"
    );
    let mut writer =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c))?;

    let vault_path = temp_dir.join("test_web.pvault");
    writer.finish(&vault_path)?;
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    Ok((temp_dir, reader))
}
