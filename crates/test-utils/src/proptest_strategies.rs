//! Shared `proptest` generators and multi-cluster fixture builders (`RM-122`).
//!
//! Strictly compiled for `[dev-dependencies]` test harnesses.

use proptest::prelude::*;
use pvault_core::types::{Residue, SequenceTermini, TopologyMode, VaultEntityKind};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

/// Standard 20 canonical amino acids used by sequence generators.
pub const CANONICAL_AAS: &[Residue] = &[
    Residue::A,
    Residue::C,
    Residue::D,
    Residue::E,
    Residue::F,
    Residue::G,
    Residue::H,
    Residue::I,
    Residue::K,
    Residue::L,
    Residue::M,
    Residue::N,
    Residue::P,
    Residue::Q,
    Residue::R,
    Residue::S,
    Residue::T,
    Residue::V,
    Residue::W,
    Residue::Y,
];

/// Compositional N/C-terminal tag and crop edit specification for Construct Audit tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstructEditSpec {
    /// N-terminal tag prepended (`+L_N`).
    pub n_tag: Vec<Residue>,
    /// C-terminal tag appended (`+L_C`).
    pub c_tag: Vec<Residue>,
    /// Number of WT N-terminal residues cropped (`-C_N`).
    pub n_crop: usize,
    /// Number of WT C-terminal residues cropped (`-C_C`).
    pub c_crop: usize,
}

/// Generates a random canonical amino-acid sequence in `[min_len, max_len]`.
pub fn arb_canonical_aa_seq(min_len: usize, max_len: usize) -> impl Strategy<Value = Vec<Residue>> {
    proptest::collection::vec(proptest::sample::select(CANONICAL_AAS), min_len..=max_len)
}

/// Generates a random uppercase ASCII canonical amino-acid string in `[min_len, max_len]`.
pub fn arb_canonical_aa_string(min_len: usize, max_len: usize) -> impl Strategy<Value = String> {
    arb_canonical_aa_seq(min_len, max_len).prop_map(|seq| {
        seq.into_iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect::<String>()
    })
}

/// Generates a [`ConstructEditSpec`] for a sequence of length `wt_len`, oversampling the
/// equal-length `n_tag.len() == n_crop` cancellation boundary (`RM-122`).
pub fn arb_construct_edit_spec(wt_len: usize) -> impl Strategy<Value = ConstructEditSpec> {
    let max_crop = wt_len.saturating_sub(4).min(24);
    let equal_len_strategy = (0..=max_crop, arb_canonical_aa_seq(0, 16), 0..=max_crop)
        .prop_flat_map(|(k, c_tag, c_crop)| {
            arb_canonical_aa_seq(k, k).prop_map(move |n_tag| ConstructEditSpec {
                n_tag,
                c_tag: c_tag.clone(),
                n_crop: k,
                c_crop,
            })
        });
    let general_strategy = (
        arb_canonical_aa_seq(0, 20),
        arb_canonical_aa_seq(0, 20),
        0..=max_crop,
        0..=max_crop,
    )
        .prop_map(|(n_tag, c_tag, n_crop, c_crop)| ConstructEditSpec {
            n_tag,
            c_tag,
            n_crop,
            c_crop,
        });
    prop_oneof![1 => equal_len_strategy, 2 => general_strategy]
}

/// Generates boundary-biased `u16` values mixing explicit extremes with uniform sampling.
pub fn arb_biased_u16(min: u16, max: u16) -> impl Strategy<Value = u16> {
    let mid = min.saturating_add(max.saturating_sub(min) / 2);
    prop_oneof![
        1 => Just(min),
        1 => Just(max),
        1 => Just(mid),
        3 => min..=max,
    ]
}

/// Generates boundary-biased finite `f32` values over `[min, max]`.
pub fn arb_biased_finite_f32(min: f32, max: f32) -> impl Strategy<Value = f32> {
    let mid = f32::midpoint(min, max);
    prop_oneof![
        1 => Just(min),
        1 => Just(max),
        1 => Just(0.0_f32.clamp(min, max)),
        1 => Just(mid),
        4 => (0u16..=1000u16).prop_map(move |step| min + (max - min) * (f32::from(step) / 1000.0)),
    ]
}

/// Generates all 4 [`SequenceTermini`] states uniformly (`NONE`, `INTACT_N`, `INTACT_C`, `BOTH_INTACT`).
pub fn arb_sequence_termini() -> impl Strategy<Value = SequenceTermini> {
    prop_oneof![
        Just(SequenceTermini::NONE),
        Just(SequenceTermini::INTACT_N),
        Just(SequenceTermini::INTACT_C),
        Just(SequenceTermini::BOTH_INTACT),
    ]
}

/// Generates adversarial arbitrary UTF-8 strings biased toward multi-byte Unicode (`€`, `α`, `β`,
/// `é`, emoji), DSL syntax punctuation, quotes, wildcards, and NUL bytes for no-panic parser and
/// evaluator fuzzing (`INV-DSL-UTF8-SAFE-3`).
pub fn arb_adversarial_utf8_string(max_chars: usize) -> impl Strategy<Value = String> {
    let special_chars = proptest::sample::select(&[
        '€', 'α', 'β', 'é', '🧬', '\0', '\'', '"', '\\', '%', '*', '-', '(', ')', '[', ']', '{',
        '}', '^', '$', '.', '#', ':', '~', '!', '=', '<', '>', ',', ';', ' ', '\t', '\n', '0', '9',
        'A', 'C', 'e', 'x',
    ]);
    let mixed_char = prop_oneof![
        3 => special_chars,
        2 => any::<char>(),
    ];
    proptest::collection::vec(mixed_char, 0..=max_chars)
        .prop_map(|chars| chars.into_iter().collect())
}

/// Builds a rich multi-cluster `.pvault` fixture on disk (`Monolithic` topology) with varied
/// clusters, member counts, taxonomy IDs, sequence lengths, cysteine counts, and biophysical
/// compositions (hydrophobic, hydrophilic, acidic, basic, aromatic, and Cys-rich sequences).
pub fn build_multi_cluster_dsl_test_vault(
    dir: &Path,
    name: &str,
) -> anyhow::Result<Arc<VaultReader<LocalMmapStorage>>> {
    build_multi_cluster_dsl_test_vault_with_clusters(dir, name, 6)
}

/// Builds a multi-cluster `.pvault` fixture on disk with `num_clusters` clusters.
///
/// For `num_clusters <= 6`, generates `3..=7` members per cluster (preserving the compact
/// 30-sequence default fixture). For larger counts (`> 6`), alternates 3-member clusters and
/// singletons (`1.4` seqs/cluster avg) while streaming Stockholm batches of 1,000 clusters so
/// `66,000+`-cluster / `90,000+`-sequence scale fixtures build quickly with minimal RAM overhead.
pub fn build_multi_cluster_dsl_test_vault_with_clusters(
    dir: &Path,
    name: &str,
    num_clusters: usize,
) -> anyhow::Result<Arc<VaultReader<LocalMmapStorage>>> {
    let motifs: &[(&str, u32, &str)] = &[
        ("HYDRO_LONG", 9606, "IVLFMVWAILLVVMFWAIILLVVMFWAIILLVVMF"),
        ("HYDRO_SHORT", 9606, "IVLFMVWAILV"),
        ("ACIDIC_PEP", 10090, "DEDEDEDEAAAAEDEDEDEDE"),
        ("BASIC_PEP", 10090, "KRKRKRKRAAAAKRKRKRKRKRK"),
        ("CYS_RICH", 7955, "CCCCCCCCAAACCACCACCACC"),
        ("AROMATIC_W", 7955, "WWWWFFFFYYYYAAAAWWWWFFFF"),
        ("NEUTRAL_MIX", 562, "ACDEFGHIKLMNPQRSTVWYACDEFG"),
        ("REPEAT_ALA", 562, "AAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
        ("PROLINE_KINK", 3702, "PPPPGGGGPPPPSSSSPPPPTTTTPPPP"),
        ("CHARGED_MIX", 3702, "KKKDDDEEEERRRHHHKKKDDDEEE"),
    ];

    let vault_path = dir.join(format!("{name}.pvault"));
    let mut writer =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    let mut stockholm = String::with_capacity(64 * 1024);
    let termini_states = [
        SequenceTermini::BOTH_INTACT,
        SequenceTermini::INTACT_N,
        SequenceTermini::INTACT_C,
        SequenceTermini::NONE,
    ];
    let mut cluster_ord = 0usize;

    for batch_start in (0..num_clusters).step_by(1_000) {
        stockholm.clear();
        let batch_end = (batch_start + 1_000).min(num_clusters);
        for c_idx in batch_start..batch_end {
            let member_count = if num_clusters <= 6 {
                3 + (c_idx % 5)
            } else if c_idx % 5 == 0 {
                3
            } else {
                1
            };
            let base_len = motifs[(c_idx * 2) % motifs.len()].2.len();
            let _ = writeln!(stockholm, "# STOCKHOLM 1.0");
            let _ = writeln!(stockholm, "#=GF ID PropFam_{c_idx:05}");
            let _ = writeln!(stockholm, "#=GF AC PF{:05}.1", 100 + (c_idx % 90_000));
            let mut seq_lines = Vec::with_capacity(member_count);
            for m_idx in 0..member_count {
                let (tag, tax_id, raw_seq) = motifs[(c_idx * 3 + m_idx) % motifs.len()];
                // Pad or slice slightly while keeping exact alignment width equal to centroid.
                let mut row = String::with_capacity(base_len);
                for (pos, ch) in raw_seq.chars().cycle().take(base_len).enumerate() {
                    if m_idx > 0 && pos == (m_idx % base_len) {
                        row.push('-');
                    } else {
                        row.push(ch);
                    }
                }
                let seq_name = format!("P{c_idx:05}M{m_idx:02}_{tag}/1-{base_len}");
                let _ = writeln!(
                    stockholm,
                    "#=GS {seq_name} DE Test {tag} cluster {c_idx} OX={tax_id} TaxID={tax_id}"
                );
                seq_lines.push(format!("{seq_name} {row}"));
            }
            for line in seq_lines {
                let _ = writeln!(stockholm, "{line}");
            }
            let _ = writeln!(stockholm, "//");
        }
        parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |mut c| {
            let cur_c = cluster_ord;
            cluster_ord += 1;
            for (m_idx, member) in c.members.iter_mut().enumerate() {
                member.termini = termini_states[(cur_c * 3 + m_idx) % termini_states.len()];
                member.pre_biophys = None;
            }
            writer.add_cluster(c)
        })?;
    }
    writer.finish(&vault_path)?;
    Ok(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &vault_path,
    )?)?))
}
