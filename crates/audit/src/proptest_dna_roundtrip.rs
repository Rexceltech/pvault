//! Suite 5 (Tier 2): DNA Reverse-Translation Exact Round-Trip & Synthesis-Hazard Honesty
//! (`INV-PROPTEST-AUDIT-6SUITES-3`).
//!
//! Exercises `pvault_core::dna::optimize_coding_dna` + `translate_frame1` and full
//! `pvault_audit` `emit_dna = true` across random AA sequences (`1..=220` aa, including
//! low-complexity synthesis traps `Q*30`, `P*25`, `G*25`, `W*15`, `M*20`), all 5 expression
//! hosts, and restriction-enzyme avoidance sets:
//! 1. Exact round-trip: `translate(optimized_dna) == input_aa + "*"` (`len == 3*(L+1)`),
//!    zero internal stop codons.
//! 2. Every `DnaEditSpanDto` lies strictly in `1..=length_bp` with `start_bp1 <= end_bp1`.
//! 3. End-to-end audit `DNA_SYNTHESIS_HAZARD_UNRESOLVED` honesty (`!after_qc.synthesis_ready`
//!    <=> hazard warning emitted) and strict `1..=expressed_len` issue spans.

use crate::{AuditConflictCode, ConstructAuditQuery, DnaEmitMode, VaultAuditExt};
use proptest::prelude::*;
use pvault_core::biophysics::ExpressionHost;
use pvault_core::dna::{
    DnaCodonHost, DnaOptimizeConfig, DnaOptimizeInput, DnaTranslTable, optimize_coding_dna,
    resolve_avoid_enzymes, translate_triplet,
};
use pvault_core::types::{Residue, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::{Arc, OnceLock};

struct SharedDnaVault {
    _dir: tempfile::TempDir,
    svc: VaultService<LocalMmapStorage>,
}

static SHARED_DNA_VAULT: OnceLock<SharedDnaVault> = OnceLock::new();

fn shared_dna_svc() -> &'static VaultService<LocalMmapStorage> {
    &SHARED_DNA_VAULT
        .get_or_init(|| {
            let dir = tempfile::tempdir().expect("tempdir");
            let sto = "# STOCKHOLM 1.0\n#=GF ID DNA_PROPTEST\n#=GF AC PF90099\n\
                       D1/1-20 MKTAYIAKQRQISFVKSHFS\n//\n";
            let mut writer = VaultWriter::new(TopologyMode::Monolithic);
            parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
                .expect("parse sto");
            let vault_path = dir.path().join("proptest_dna.pvault");
            writer.finish(&vault_path).expect("finish vault");
            let reader = Arc::new(
                VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                    .expect("open reader"),
            );
            SharedDnaVault {
                _dir: dir,
                svc: VaultService::new(reader),
            }
        })
        .svc
}

fn codon_host_from_u8(v: u8) -> DnaCodonHost {
    match v % 6 {
        0 => DnaCodonHost::EColiK12,
        1 => DnaCodonHost::Hek293,
        2 => DnaCodonHost::Cho,
        3 => DnaCodonHost::Sf9,
        4 => DnaCodonHost::SCerevisiae,
        _ => DnaCodonHost::PPastoris,
    }
}

fn expr_host_from_u8(v: u8) -> Option<ExpressionHost> {
    match v % 5 {
        0 => None,
        1 => Some(ExpressionHost::EColi),
        2 => Some(ExpressionHost::Mammalian),
        3 => Some(ExpressionHost::Insect),
        _ => Some(ExpressionHost::Yeast),
    }
}

/// Strictly translates a stop-terminated coding DNA string in Frame +1 using Standard Table 1,
/// returning `Err` if any codon is invalid, an internal stop occurs, or the terminal codon is not
/// a stop codon.
fn translate_coding_dna_exact(dna: &str) -> Result<Vec<Residue>, String> {
    let bytes = dna.as_bytes();
    if bytes.len() < 3 || !bytes.len().is_multiple_of(3) {
        return Err(format!(
            "DNA length {} is not a positive multiple of 3",
            bytes.len()
        ));
    }
    let n_codons = bytes.len() / 3;
    let mut out = Vec::with_capacity(n_codons - 1);
    for c_idx in 0..n_codons {
        let trip = [bytes[c_idx * 3], bytes[c_idx * 3 + 1], bytes[c_idx * 3 + 2]];
        let aa_opt = translate_triplet(DnaTranslTable::Standard1, trip, c_idx == 0);
        if c_idx + 1 == n_codons {
            if aa_opt.is_some() {
                return Err(format!(
                    "terminal codon '{}' was not a stop codon",
                    std::str::from_utf8(&trip).unwrap_or("???")
                ));
            }
        } else {
            let Some(aa) = aa_opt else {
                return Err(format!(
                    "unexpected premature internal stop codon '{}' at codon {}",
                    std::str::from_utf8(&trip).unwrap_or("???"),
                    c_idx + 1
                ));
            };
            out.push(aa);
        }
    }
    Ok(out)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn prop_dna_optimize_exact_roundtrip_across_all_hosts_and_traps(
        seq_len in 1usize..=180,
        seq_seed in any::<u64>(),
        trap_kind in 0u8..8,
        host_raw in 0u8..6,
        use_extra_enzymes in any::<bool>(),
    ) {
        let mut s = seq_seed.wrapping_add(0xBF58_476D_1CE4_E5B9);
        let mut protein: Vec<Residue> = match trap_kind {
            0 => vec![Residue::Q; 30], // Poly-Q homopolymer trap
            1 => vec![Residue::P; 25], // Poly-P extreme high-GC trap (CC*)
            2 => vec![Residue::G; 25], // Poly-G extreme high-GC trap (GG*)
            3 => vec![Residue::W; 15], // Non-degenerate TGG repeat trap
            4 => vec![Residue::M; 20], // Non-degenerate ATG repeat trap
            _ => (0..seq_len)
                .map(|_| {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    Residue::ALL[((s >> 32) as usize) % 20]
                })
                .collect(),
        };
        if trap_kind <= 4 {
            // Prepend Met1 on realistic trap constructs
            protein[0] = Residue::M;
        }

        let host = codon_host_from_u8(host_raw);
        let avoid_list: &[String] = if use_extra_enzymes {
            &[
                "BsaI".to_owned(),
                "BsmBI".to_owned(),
                "EcoRI".to_owned(),
                "BamHI".to_owned(),
            ]
        } else {
            &[]
        };
        let avoid_enzymes = resolve_avoid_enzymes(Some(avoid_list)).expect("resolve enzymes");
        let res = optimize_coding_dna(&DnaOptimizeInput {
            protein_residues: &protein,
            original_cds_dna: None,
            wt_protein_residues: None,
            config: DnaOptimizeConfig {
                host,
                avoid_enzymes,
                include_stop_codon: true,
                ..DnaOptimizeConfig::default()
            },
        })
        .expect("optimize_coding_dna");

        let expected_bp = (protein.len() + 1) * 3;
        prop_assert_eq!(res.length_bp, expected_bp);
        let dna = res.optimized_dna.as_deref().expect("optimized_dna present");
        prop_assert_eq!(dna.len(), expected_bp);

        // 1. Exact reverse-translation round-trip with zero internal stops
        let translated = translate_coding_dna_exact(dna).expect("exact frame+1 translation");
        prop_assert_eq!(
            &translated,
            &protein,
            "optimized DNA did not translate bit-identically back to input AA"
        );

        // 2. Every DnaEditSpanDto codon_pos1 must lie strictly inside 1..=protein.len()
        for edit in &res.edits {
            prop_assert!(
                edit.codon_pos1 >= 1 && usize::from(edit.codon_pos1) <= protein.len(),
                "edit codon_pos1 {} out of 1..={}",
                edit.codon_pos1,
                protein.len()
            );
        }
    }

    #[test]
    fn prop_audit_emit_dna_hazard_honesty_and_span_bounds(
        seq_len in 20usize..=120,
        seq_seed in any::<u64>(),
        inject_trap in 0u8..5,
        host_raw in 0u8..5,
    ) {
        let svc = shared_dna_svc();
        let mut s = seq_seed.wrapping_add(0x94D0_49BB_1331_11EB);
        let protein: Vec<Residue> = match inject_trap {
            0 => {
                let mut v = vec![Residue::P; 28];
                v[0] = Residue::M;
                v
            }
            1 => {
                let mut v = vec![Residue::G; 28];
                v[0] = Residue::M;
                v
            }
            2 => {
                let mut v = vec![Residue::W; 20];
                v[0] = Residue::M;
                v
            }
            _ => (0..seq_len)
                .map(|i| {
                    if i == 0 {
                        Residue::M
                    } else {
                        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        Residue::ALL[((s >> 32) as usize) % 20]
                    }
                })
                .collect(),
        };
        let seq_str: String = protein.iter().map(|r| r.to_char()).collect();
        let mut q = ConstructAuditQuery::new(&seq_str);
        q.host = expr_host_from_u8(host_raw);
        q.emit_dna = DnaEmitMode::from_bool(true);
        let report = svc.audit_construct(&q).expect("audit with emit_dna");

        let dna_sec = report.dna.as_ref().expect("dna section emitted");
        if q.host.is_none() {
            prop_assert!(dna_sec.chains[0].optimization.is_none());
            prop_assert!(
                report
                    .skipped
                    .iter()
                    .any(|s| s.code == crate::AuditSkippedCode::DnaOptimizationSkipped),
                "emit_dna=true with host=None must abstain via DnaOptimizationSkipped in skipped[]"
            );
            return Ok(());
        }
        let opt = dna_sec.chains[0]
            .optimization
            .as_ref()
            .expect("dna optimization present");
        let dna = opt.optimized_dna.as_deref().expect("dna string");
        let translated = translate_coding_dna_exact(dna).expect("audit dna round-trip");
        prop_assert_eq!(translated, protein);

        // Honesty invariant (`INV-W9-DNA-FINALIZER-10`, `INV-W12-UNANCHORED-AND-VEP-HONESTY-6`):
        // any active DNA_* OR biological construct conflict forces !after_qc.synthesis_ready.
        let has_any_conflict = !report.conflicts.is_empty();
        let has_bio_conflict = report.conflicts.iter().any(|c| {
            !matches!(
                c.code,
                AuditConflictCode::DnaSynthesisHazardUnresolved
                    | AuditConflictCode::DnaMissingStartCodon
            )
        });
        prop_assert_eq!(
            has_any_conflict,
            !opt.after_qc.synthesis_ready,
            "any active conflict (DNA_* or biological) must exactly mirror !after_qc.synthesis_ready"
        );
        if has_bio_conflict {
            prop_assert!(
                report.has_observation_code(
                    crate::diagnostics::AuditObservationCode::DnaBiologicalConflictCaveat
                ),
                "biological conflict on emit_dna=true must emit DNA_BIOLOGICAL_CONFLICT_CAVEAT"
            );
        }
        for c in &report.conflicts {
            for &sp in &c.spans {
                prop_assert!(
                    sp.start_1based() >= 1
                        && sp.start_1based() <= sp.end_1based()
                        && usize::from(sp.end_1based()) <= seq_str.len(),
                    "conflict {:?} span {:?} out of 1..={}",
                    c.code,
                    sp,
                    seq_str.len()
                );
            }
        }
        for o in &report.observations {
            for &sp in &o.spans {
                prop_assert!(
                    sp.start_1based() >= 1
                        && sp.start_1based() <= sp.end_1based()
                        && usize::from(sp.end_1based()) <= seq_str.len(),
                    "observation {:?} span {:?} out of 1..={}",
                    o.code,
                    sp,
                    seq_str.len()
                );
            }
        }
    }
}
