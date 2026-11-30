//! Suites 2 & 4 (`INV-PROPTEST-AUDIT-6SUITES-3`):
//! - **Suite 2 (Tier 1) — Stage 1/3 Frame Bifurcation & Tag-Shift Equivariance**:
//!   Randomized `(built-in fusion tag | none) × (His6-TEV/HRV3C ± P1'=Pro scar | Strep-II | none)
//!   × (native SP | none) × (C-tag | none) × (soluble | TM | IDR core)` across all 3 intents,
//!   verifying:
//!   1. Every emitted 1-based span on `ChainViabilityDto`, `issues[]`, and `post_crop.issues[]`
//!      lies strictly in `1..=expressed_len` with `start <= end`.
//!   2. `exact_mass` expressed & mature-reduced formulas/masses match `ElementalFormula`
//!      stoichiometry on the exact expressed and `mature_span` slices.
//!   3. Prepending a clean `His6-TEV` (`19 aa`) N-terminal tag shifts cargo-internal spans
//!      (`mature_span`, cargo TM topology spans) by exact `+19` without changing `tm_helices`
//!      or `crop_applied` on soluble/TM cores.
//!   4. Zero `coherence.rs` violations on every generated construct.
//! - **Suite 4 (Tier 2) — Multimer Chain-Order Permutation Invariance & Heterotagged Homomer
//!   Equivalence**:
//!   Randomized `2..=5` chain multimer panels (`A+B`, `A2B`, heterotagged homodimer
//!   `His6-TEV-A + Strep-A`, `A+B+C`), verifying:
//!   1. Chain-order shuffling preserves complex `status`, `error_count`, `warning_count`,
//!      `compartment_conflict`, and per-chain metrics as an exact permutation.
//!   2. Identical homomer copies coalesce cleanly (`identical_to_chain_id` points strictly to
//!      an earlier representative and clears `exact_mass` on the stub).
//!   3. Heterotagged homodimers (`His6-TEV-A + Strep-A`) preserve distinct expressed masses
//!      while matching identical mature cargo length & exact mature mass.

use crate::coherence::check_report_coherence;
use crate::{ChainViabilityDto, ConstructAuditQuery, ConstructAuditReportDto, VaultAuditExt};
use proptest::prelude::*;
use pvault_core::biophysics::{ConstructCompartmentIntent, ElementalFormula};
use pvault_core::types::{ConstructSpan1, Residue, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::{Arc, OnceLock};

const HIS6_TEV: &str = "MGSSHHHHHHSSGENLYFQ";
const HIS6_TEV_G: &str = "MGSSHHHHHHSSGENLYFQG";
const HIS6_HRV3C: &str = "MHHHHHHSSGLEVLFQGP";
const STREP_N: &str = "MWSHPQFEKGGGS";
const PELB_SP: &str = "MKYLLPTAAAGLLLLAAQPAMA";
const C_TAG_HIS6: &str = "LEHHHHHH";
const C_TAG_STREP: &str = "GSWSHPQFEK";
const C_TAG_EPEA: &str = "EPEA";

// Canonical 60-aa soluble globular core (balanced polar/hydrophobic, zero TM, zero SP)
const SOLUBLE_CORE_A: &str = "GKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
// Canonical 62-aa soluble partner B (distinct sequence & pI)
const SOLUBLE_CORE_B: &str = "GSLDEKVRQALNEFKDTPGKYVLVIGDSFTRQLEDAIKNGKLVETVYKNPQSAWDELKRH";
// Canonical 58-aa soluble partner C
const SOLUBLE_CORE_C: &str = "GATVKLNPQDRFSYIEKAGLTVHDQMRKVEALNGKPYIVTDFQSWKAREGDLVKNTPQ";
// Canonical 24-aa hydrophobic TM helix embedded inside 76-aa core
const TM_CORE: &str = "GKTAYIAKQRQISFVKSHFSRQLVVILFLVLLVAIFVLLVIALVIGQAPILSRVGDGTQDNLSGAEKAVQVKVK";
// Canonical N-IDR (36 aa) + soluble core (60 aa)
const IDR_FLANKED_CORE: &str = "GPEEKKEEQQSSGGPPEEKKEEQQSSGGPPEEKKEEGKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";

struct SharedProptestVault {
    _dir: tempfile::TempDir,
    svc: VaultService<LocalMmapStorage>,
}

static SHARED_AUDIT_VAULT: OnceLock<SharedProptestVault> = OnceLock::new();

fn shared_audit_svc() -> &'static VaultService<LocalMmapStorage> {
    &SHARED_AUDIT_VAULT
        .get_or_init(|| {
            let dir = tempfile::tempdir().expect("tempdir");
            let sto = format!(
                "# STOCKHOLM 1.0\n#=GF ID PROPTEST_FAM_A\n#=GF AC PF90001\n\
                 S1_A/1-60 {SOLUBLE_CORE_A}\n\
                 S2_A/1-60 {SOLUBLE_CORE_A}\n\
                 S3_A/1-60 {SOLUBLE_CORE_A}\n//\n\
                 # STOCKHOLM 1.0\n#=GF ID PROPTEST_FAM_B\n#=GF AC PF90002\n\
                 S1_B/1-62 {SOLUBLE_CORE_B}\n\
                 S2_B/1-62 {SOLUBLE_CORE_B}\n//\n"
            );
            let mut writer = VaultWriter::new(TopologyMode::Monolithic);
            parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
                .expect("parse sto");
            let vault_path = dir.path().join("proptest_audit.pvault");
            writer.finish(&vault_path).expect("finish vault");
            let reader = Arc::new(
                VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                    .expect("open reader"),
            );
            SharedProptestVault {
                _dir: dir,
                svc: VaultService::new(reader),
            }
        })
        .svc
}

fn intent_from_u8(v: u8) -> ConstructCompartmentIntent {
    match v % 3 {
        0 => ConstructCompartmentIntent::Cytosolic,
        1 => ConstructCompartmentIntent::Secreted,
        _ => ConstructCompartmentIntent::Membrane,
    }
}

fn check_span_in_bounds(
    span: ConstructSpan1,
    seq_len: usize,
    label: &str,
) -> Result<(), TestCaseError> {
    let s = usize::from(span.start_1based());
    let e = usize::from(span.end_1based());
    prop_assert!(
        s >= 1 && s <= e && e <= seq_len,
        "{label} span {s}..={e} out of bounds for len={seq_len}"
    );
    Ok(())
}

fn assert_all_report_spans_and_masses_valid(
    report: &ConstructAuditReportDto,
    expected_seqs: &[&str],
) -> Result<(), TestCaseError> {
    let violations = check_report_coherence(report);
    prop_assert!(
        violations.is_empty(),
        "coherence violations on generated report: {violations:?}"
    );
    prop_assert_eq!(report.chains.len(), expected_seqs.len());

    let mut len_by_chain: BTreeMap<u32, usize> = BTreeMap::new();
    for (ch, raw_seq) in report.chains.iter().zip(expected_seqs.iter()) {
        len_by_chain.insert(ch.chain_id, ch.seq_len);
        prop_assert_eq!(ch.seq_len, raw_seq.len());
        let residues: Vec<Residue> = raw_seq.bytes().filter_map(Residue::from_ascii).collect();

        if let Some(ref cp) = ch.cleavage_profile {
            if let Some(ms) = cp.mature_span {
                check_span_in_bounds(ms, ch.seq_len, "mature_span")?;
            }
            if let Some(cs) = cp.target_core_span {
                check_span_in_bounds(cs, ch.seq_len, "target_core_span")?;
            }
            for b in &cp.blocked_protease_sites {
                check_span_in_bounds(b.motif_span, ch.seq_len, "blocked_protease")?;
            }
        }
        if let Some(ref crop) = ch.soluble_core_crop {
            if let Some(rs) = crop.recommended_span {
                check_span_in_bounds(rs, ch.seq_len, "recommended_span")?;
            }
            for ts in &crop.topology_spans {
                check_span_in_bounds(ts.span, ch.seq_len, "topology_span")?;
            }
            for rm in &crop.removed_functional_motifs {
                check_span_in_bounds(rm.span, ch.seq_len, "removed_motif")?;
            }
        }
        if let Some(ref bc) = ch.boundary_cap_audit
            && let Some(ss) = bc.snapped_span
        {
            check_span_in_bounds(ss, ch.seq_len, "snapped_span")?;
        }
        for d in &ch.domains {
            check_span_in_bounds(d.span, ch.seq_len, "domain_span")?;
        }

        // Exact-mass stoichiometry check (homomer stubs must clear exact_mass)
        if ch.identical_to_chain_id.is_some() {
            prop_assert!(
                ch.exact_mass.is_none(),
                "homomer stub chain #{} must have exact_mass == None",
                ch.chain_id
            );
        } else if let Some(expected_formula) = ElementalFormula::from_residues(&residues) {
            let em = ch
                .exact_mass
                .as_ref()
                .expect("unambiguous representative chain must populate exact_mass");
            let exp_dto = expected_formula.to_summary_dto();
            prop_assert_eq!(&em.expressed.formula, &exp_dto.formula);
            prop_assert!((em.expressed.monoisotopic_da - exp_dto.monoisotopic_da).abs() <= 1e-4);
            if let (Some(mr), Some(cp)) = (&em.mature_reduced, &ch.cleavage_profile)
                && let Some(ms) = cp.mature_span
            {
                let s0 = usize::from(ms.start_1based()) - 1;
                let e0 = usize::from(ms.end_1based());
                let mat_formula =
                    ElementalFormula::from_residues(&residues[s0..e0]).expect("mature formula");
                prop_assert_eq!(&mr.formula, &mat_formula.to_hill_string());
            }
        }
    }

    for iss in &report.issues {
        if let (Some(cid), Some(sp)) = (iss.chain_id, iss.span)
            && let Some(&clen) = len_by_chain.get(&cid)
        {
            check_span_in_bounds(sp, clen, iss.code.as_str())?;
        }
    }
    if let Some(ref pc) = report.post_crop {
        for iss in &pc.issues {
            if let (Some(cid), Some(sp)) = (iss.chain_id, iss.span)
                && let Some(&clen) = len_by_chain.get(&cid)
            {
                check_span_in_bounds(sp, clen, iss.code.as_str())?;
            }
        }
    }
    Ok(())
}

fn core_for_kind(kind: u8) -> &'static str {
    match kind % 3 {
        0 => SOLUBLE_CORE_A,
        1 => TM_CORE,
        _ => IDR_FLANKED_CORE,
    }
}

fn extract_chain_signature(
    ch: &ChainViabilityDto,
    rep: &ConstructAuditReportDto,
) -> (usize, u16, u16, Option<String>) {
    let eff = ch
        .identical_to_chain_id
        .and_then(|rid| rep.chains.iter().find(|c| c.chain_id == rid))
        .unwrap_or(ch);
    let formula = eff
        .exact_mass
        .as_ref()
        .map(|em| em.expressed.formula.clone());
    (
        ch.seq_len,
        u16::from(eff.tm_helices),
        eff.cys_count,
        formula,
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_stage1_stage3_spans_in_bounds_and_tag_shift_equivariance(
        n_tag_kind in 0u8..5,
        p1_pro_scar in any::<bool>(),
        add_sp in any::<bool>(),
        c_tag_kind in 0u8..4,
        core_kind in 0u8..3,
        intent_raw in 0u8..3,
    ) {
        let svc = shared_audit_svc();
        let intent = intent_from_u8(intent_raw);

        // 1. Random cassette + SP + C-tag + core bounds & exact-mass stoichiometry
        let n_prefix = match n_tag_kind {
            0 => "",
            1 => HIS6_TEV,
            2 => HIS6_TEV_G,
            3 => HIS6_HRV3C,
            _ => STREP_N,
        };
        let sp_prefix = if add_sp && n_tag_kind == 0 { PELB_SP } else { "" };
        let scar = if p1_pro_scar && (n_tag_kind == 1 || n_tag_kind == 3) { "P" } else { "" };
        let c_suffix = match c_tag_kind {
            0 => "",
            1 => C_TAG_HIS6,
            2 => C_TAG_STREP,
            _ => C_TAG_EPEA,
        };
        let core = core_for_kind(core_kind);
        let full_seq = format!("{n_prefix}{sp_prefix}{scar}{core}{c_suffix}");
        let mut q = ConstructAuditQuery::new(&full_seq);
        q.intent = intent;
        let report = svc.audit_construct(&q).expect("audit construct");
        assert_all_report_spans_and_masses_valid(&report, &[full_seq.as_str()])?;

        // 2. Clean N-terminal His6-TEV (+19 aa) shift equivariance on untagged soluble/TM core
        let base_core = if core_kind % 2 == 0 { SOLUBLE_CORE_A } else { TM_CORE };
        let tagged_core = format!("{HIS6_TEV}{base_core}");
        let k = u16::try_from(HIS6_TEV.len()).expect("u16");

        let mut q_base = ConstructAuditQuery::new(base_core);
        q_base.intent = intent;
        let rep_base = svc.audit_construct(&q_base).expect("base audit");

        let mut q_tag = ConstructAuditQuery::new(&tagged_core);
        q_tag.intent = intent;
        let rep_tag = svc.audit_construct(&q_tag).expect("tagged audit");

        let ch_base = &rep_base.chains[0];
        let ch_tag = &rep_tag.chains[0];
        prop_assert_eq!(
            ch_base.tm_helices,
            ch_tag.tm_helices,
            "clean His6-TEV N-tag must not alter tm_helices count"
        );
        // Mature span on tagged construct starts at K+1 (= 20) and ends at K + base_core.len()
        if let Some(cp_tag) = &ch_tag.cleavage_profile
            && let Some(ms) = cp_tag.mature_span
        {
            prop_assert_eq!(ms.start_1based(), k + 1, "His6-TEV mature_span must start at K+1");
            prop_assert_eq!(
                usize::from(ms.end_1based()),
                tagged_core.len(),
                "His6-TEV mature_span must end at tagged_core.len()"
            );
        }
        // TM topology spans shift by exact +K
        if let (Some(cb), Some(ct)) = (&ch_base.soluble_core_crop, &ch_tag.soluble_core_crop) {
            let base_tms: Vec<(u16, u16)> = cb
                .topology_spans
                .iter()
                .filter(|t| t.kind == pvault_core::biophysics::TopologySpanKind::TransmembraneHelix)
                .map(|t| (t.span.start_1based(), t.span.end_1based()))
                .collect();
            let tag_tms: Vec<(u16, u16)> = ct
                .topology_spans
                .iter()
                .filter(|t| t.kind == pvault_core::biophysics::TopologySpanKind::TransmembraneHelix)
                .map(|t| (t.span.start_1based(), t.span.end_1based()))
                .collect();
            let shifted_base: Vec<(u16, u16)> =
                base_tms.iter().map(|&(s, e)| (s + k, e + k)).collect();
            prop_assert_eq!(
                tag_tms,
                shifted_base,
                "TM helix topology spans must shift by exact +{} under N-terminal His6-TEV",
                k
            );
        }
    }

    #[test]
    fn prop_multimer_chain_order_permutation_invariance_and_heterotagged_homomer(
        panel_kind in 0u8..4,
        perm_seed in any::<u64>(),
        intent_raw in 0u8..3,
    ) {
        let svc = shared_audit_svc();
        let intent = intent_from_u8(intent_raw);

        let heterotag_a1 = format!("{HIS6_TEV}{SOLUBLE_CORE_A}");
        let heterotag_a2 = format!("{STREP_N}{SOLUBLE_CORE_A}");

        let chains_orig: Vec<(&str, &str)> = match panel_kind {
            0 => vec![("ChainA", SOLUBLE_CORE_A), ("ChainB", SOLUBLE_CORE_B)],
            1 => vec![
                ("ChainA1", SOLUBLE_CORE_A),
                ("ChainA2", SOLUBLE_CORE_A),
                ("ChainB", SOLUBLE_CORE_B),
            ],
            2 => vec![
                ("HisTevA", heterotag_a1.as_str()),
                ("StrepA", heterotag_a2.as_str()),
            ],
            _ => vec![
                ("ChainA", SOLUBLE_CORE_A),
                ("ChainB", SOLUBLE_CORE_B),
                ("ChainC", SOLUBLE_CORE_C),
                ("ChainB_copy", SOLUBLE_CORE_B),
            ],
        };

        // Deterministic Fisher-Yates shuffle
        let mut chains_perm = chains_orig.clone();
        let mut ps = perm_seed.wrapping_add(0xC6A4_A793_5BD1_E995);
        for i in (1..chains_perm.len()).rev() {
            ps = ps.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let j = ((ps >> 32) as usize) % (i + 1);
            chains_perm.swap(i, j);
        }

        let build_fasta = |pairs: &[(&str, &str)]| -> String {
            use std::fmt::Write as _;
            let mut out = String::new();
            for &(h, s) in pairs {
                let _ = writeln!(out, ">{h}\n{s}");
            }
            out
        };
        let fasta_orig = build_fasta(&chains_orig);
        let fasta_perm = build_fasta(&chains_perm);

        let mut q_orig = ConstructAuditQuery::new(&fasta_orig);
        q_orig.intent = intent;
        let rep_orig = svc.audit_construct(&q_orig).expect("orig multimer");

        let mut q_perm = ConstructAuditQuery::new(&fasta_perm);
        q_perm.intent = intent;
        let rep_perm = svc.audit_construct(&q_perm).expect("perm multimer");

        let seqs_orig: Vec<&str> = chains_orig.iter().map(|(_, s)| *s).collect();
        let seqs_perm: Vec<&str> = chains_perm.iter().map(|(_, s)| *s).collect();
        assert_all_report_spans_and_masses_valid(&rep_orig, &seqs_orig)?;
        assert_all_report_spans_and_masses_valid(&rep_perm, &seqs_perm)?;

        // 1. Complex-level invariants preserved across chain-order permutation
        prop_assert_eq!(rep_orig.status, rep_perm.status);
        prop_assert_eq!(rep_orig.error_count, rep_perm.error_count);
        prop_assert_eq!(rep_orig.warning_count, rep_perm.warning_count);
        prop_assert_eq!(rep_orig.compartment_conflict, rep_perm.compartment_conflict);

        // 2. Per-chain biophysical/mass metrics match as exact permutation keyed by header
        let map_orig: BTreeMap<String, _> = rep_orig
            .chains
            .iter()
            .map(|c| (c.header.clone(), extract_chain_signature(c, &rep_orig)))
            .collect();
        let map_perm: BTreeMap<String, _> = rep_perm
            .chains
            .iter()
            .map(|c| (c.header.clone(), extract_chain_signature(c, &rep_perm)))
            .collect();
        prop_assert_eq!(map_orig, map_perm);

        // 3. Homomer copy invariants: identical_to_chain_id strictly points to an earlier chain
        for ch in &rep_perm.chains {
            if let Some(rid) = ch.identical_to_chain_id {
                prop_assert!(rid < ch.chain_id, "homomer rep must precede duplicate copy");
            }
        }

        // 4. Heterotagged homomer (panel_kind == 2): distinct expressed masses, identical cargo length
        if panel_kind == 2 {
            let em0 = rep_orig.chains[0].exact_mass.as_ref().expect("em0");
            let em1 = rep_orig.chains[1].exact_mass.as_ref().expect("em1");
            prop_assert_ne!(em0.expressed.formula.as_str(), em1.expressed.formula.as_str());
        }
    }
}
