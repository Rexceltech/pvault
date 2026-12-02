//! Metamorphic & coordinate-space property tests for `pvault_query::service::audit` (`RM-122` Wave 2).

use super::*;
use proptest::prelude::*;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, ConstructPreFlightStatus, ExpressionHost,
};
use pvault_core::types::{Residue, TopologyMode};
use pvault_query::reader::{ClusterSelector, VaultReader};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::{Arc, OnceLock};

const WT_CORE_SEQ: &str =
    "MAKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQELG";

struct AuditOracleFixture {
    _tmp: tempfile::TempDir,
    service: VaultService<LocalMmapStorage>,
    wt_seq: String,
}

static AUDIT_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn fixture() -> &'static AuditOracleFixture {
    AUDIT_FIXTURE.get_or_init(|| {
        let base = WT_CORE_SEQ.as_bytes();
        let alt_aas = *b"VLISTNQKREDF";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID MetaAuditFam\n#=GF AC PF09998.1\n");
        for row in 0..16usize {
            let mut s = base.to_vec();
            // Polymorphic N-terminal columns 1..11; columns 12..84 are 100% conserved.
            for col in 1..11usize {
                if (row + col) % 3 == 1 {
                    s[col] = alt_aas[(row + col) % alt_aas.len()];
                }
            }
            let seq_str = String::from_utf8(s).expect("valid ascii aa");
            let _ = writeln!(sto, "META_{row:02}/1-{} {seq_str}", base.len());
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest metamorphic audit stockholm");
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("meta_audit.pvault");
        writer.finish(&vault_path).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                .expect("open reader"),
        );
        AuditOracleFixture {
            _tmp: tmp,
            service: VaultService::new(reader),
            wt_seq: WT_CORE_SEQ.to_owned(),
        }
    })
}

const N_TAG_POOL: &[&str] = &[
    "",
    "GSSG",
    "MHHHHHHSSG",
    "MHHHHHHGGGGS",
    "MSYYHHHHHHDYDIPTT",
    "MDYKDHDGDYKDHDIDYKDDDDKGGSM",
];

const C_TAG_POOL: &[&str] = &["", "LEHHHHHH", "GGGSGGGS", "SAWSHPQFEKGGGSGGGSGGSAWSHPQFEK"];

fn alt_residue_for(ch: u8) -> u8 {
    // Proline has strictly negative BLOSUM62 against every non-P amino acid (and P->W is -4),
    // ensuring the metamorphic probe always introduces a radical substitution rather than a
    // BLOSUM62 > 0 conservative change (e.g. S->A) that legitimately abstains on shallow clades.
    if ch == b'P' { b'W' } else { b'P' }
}

proptest! {
    #[test]
    fn proptest_construct_audit_coordinate_shift_and_equal_length_tag_crop(
        equal_len_mode in any::<bool>(),
        crop_n in 0usize..=10,
        crop_c in 0usize..=10,
        n_tag_idx in 0usize..N_TAG_POOL.len(),
        c_tag_idx in 0usize..C_TAG_POOL.len(),
        // Interior conserved 0-based WT index in [20..=62] (always survives crop_n/crop_c <= 10)
        mut_wt_idx0 in 20usize..=62,
    ) {
        let f = fixture();
        let wt = f.wt_seq.as_bytes();
        let wt_len = wt.len();

        let n_tag = if equal_len_mode {
            // Equal-length L_N == C_N synthetic neutral tag (A/G/S repeat) to stress anti-cancellation
            "GS".repeat(crop_n / 2) + if crop_n % 2 == 1 { "M" } else { "" }
        } else {
            N_TAG_POOL[n_tag_idx].to_owned()
        };
        let c_tag = C_TAG_POOL[c_tag_idx];
        let l_n = n_tag.len();

        // Build mutated surviving core [crop_n .. wt_len - crop_c]
        let mut core = wt[crop_n..wt_len - crop_c].to_vec();
        let rel_mut = mut_wt_idx0 - crop_n;
        core[rel_mut] = alt_residue_for(core[rel_mut]);

        let construct = format!(
            ">meta_construct\n{n_tag}{}{c_tag}",
            String::from_utf8(core).expect("ascii")
        );
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&construct))
            .expect("audit_construct succeeds");
        let coherence_violations = check_report_coherence(&rep);
        prop_assert!(
            coherence_violations.is_empty(),
            "cross-diagnostic coherence violations: {:?}",
            coherence_violations
        );
        prop_assert_eq!(rep.chains.len(), 1);
        let chain = &rep.chains[0];

        // 1. Anchoring must resolve to cluster 0 even when L_N == C_N
        prop_assert_eq!(
            chain.cluster_id,
            Some(0),
            "construct failed to anchor to cluster 0: n_tag={:?}, crop_n={}, crop_c={}",
            n_tag,
            crop_n,
            crop_c
        );

        // 2. Interior substitution coordinate shift law: pos' == pos + L_N - C_N
        let wt_pos_1based = u16::try_from(mut_wt_idx0 + 1).expect("fits u16");
        let expected_qpos_1based = u16::try_from(mut_wt_idx0 + 1 + l_n - crop_n).expect("fits u16");
        let mut_violation = chain
            .violations
            .iter()
            .find(|v| v.centroid_col_1based.get() == wt_pos_1based);
        prop_assert!(
            mut_violation.is_some(),
            "expected violation at wt_col_1based={}, got violations={:?}",
            wt_pos_1based,
            chain.violations
        );
        let v = mut_violation.expect("checked is_some");
        prop_assert_eq!(v.defect_kind, ConstructDefectKind::Substituted);
        prop_assert_eq!(
            v.query_pos_1based.map(pvault_core::types::Pos1::get),
            Some(expected_qpos_1based),
            "coordinate shift mismatch for L_N={}, C_N={}, wt_pos={}",
            l_n,
            crop_n,
            wt_pos_1based
        );

        // 3. Cropped terminal columns with no adjacent replacement tag must be Deleted with query_pos_1based == None
        for del_v in &chain.violations {
            let col1 = usize::from(del_v.centroid_col_1based.get());
            if (l_n == 0 && col1 <= crop_n) || (c_tag.is_empty() && col1 > wt_len - crop_c) {
                prop_assert_eq!(del_v.defect_kind, ConstructDefectKind::Deleted);
                prop_assert_eq!(del_v.query_pos_1based, None);
            }
        }
    }

    #[test]
    fn proptest_construct_audit_cleavage_maturation_equivalence(
        protease_kind in 0u8..3,
        p1_prime in prop_oneof![Just('G'), Just('S'), Just('A'), Just('Q'), Just('M')],
        c_tag_idx in 0usize..C_TAG_POOL.len(),
    ) {
        let f = fixture();
        let (site, has_explicit_p1p) = match protease_kind {
            0 => ("MHHHHHHSSGENLYFQ", false), // TEV: cuts after Q; next char is P1'
            1 => ("MHHHHHHSSGLEVLFQGP", true), // HRV3C: cuts between Q and G (GP is P1'P2')
            _ => ("MHHHHHHSSGLVPRGS", true),   // Thrombin: cuts between R and G (GS is P1'P2')
        };
        let c_tag = C_TAG_POOL[c_tag_idx];
        let mut core_body = f.wt_seq.clone();
        if !has_explicit_p1p {
            core_body.insert(0, p1_prime);
        }
        let construct = format!(">cleavable\n{site}{core_body}{c_tag}");
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&construct))
            .expect("cleavable construct audit");
        let coherence_violations = check_report_coherence(&rep);
        prop_assert!(
            coherence_violations.is_empty(),
            "cleavable construct coherence violations: {:?}",
            coherence_violations
        );
        prop_assert_eq!(rep.chains.len(), 1);
        let cp = rep.chains[0].cleavage_profile.as_ref().expect("cp");
        prop_assert!(
            cp.has_any_protease_site(),
            "expected protease site detection for {}",
            site
        );

        let m_span = cp.mature_span.expect("non-empty mature_span");
        let m_start = usize::from(m_span.start_1based());
        let m_end = usize::from(m_span.end_1based());
        prop_assert!(m_start >= 1 && m_end >= m_start && m_end <= construct.len());
        let mature_slice = &construct.split('\n').nth(1).expect("seq line")[m_start - 1..m_end];
        let mature_res: Vec<Residue> = mature_slice.bytes().filter_map(Residue::from_ascii).collect();
        let direct_bio = BiophysicsSummaryDto::from_polypeptide(
            pvault_core::types::PolypeptideSlice::full_length(&mature_res),
        );

        prop_assert_eq!(usize::from(cp.mature_len), mature_res.len());
        prop_assert!((cp.mature_mw_da - direct_bio.mw_da).abs() < 1e-2);
        prop_assert!((cp.mature_pi - direct_bio.pi).abs() < 1e-3);
        prop_assert!((cp.mature_charge_ph74 - direct_bio.net_charge_ph74).abs() < 1e-3);
        prop_assert_eq!(
            cp.neo_n_terminus,
            mature_slice.chars().next().expect("non-empty mature")
        );

        // Direct evaluation of the cleaved mature sequence must yield identical mature biophysics.
        let mature_fasta = format!(">mature_only\n{mature_slice}");
        let rep_mature = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&mature_fasta))
            .expect("mature construct audit");
        let cp_mature = rep_mature.chains[0].cleavage_profile.as_ref().expect("cp");
        prop_assert!((cp.mature_mw_da - cp_mature.mature_mw_da).abs() < 1e-2);
        prop_assert!((cp.mature_pi - cp_mature.mature_pi).abs() < 1e-3);
        prop_assert!((cp.mature_charge_ph74 - cp_mature.mature_charge_ph74).abs() < 1e-3);
        prop_assert_eq!(cp.mature_a280_molar, cp_mature.mature_a280_molar);
    }

    #[test]
    fn proptest_construct_audit_recognized_tags_never_emit_in_tag_liabilities(
        n_tag_idx in 0usize..N_TAG_POOL.len(),
        c_tag_idx in 0usize..C_TAG_POOL.len(),
    ) {
        let f = fixture();
        let rep_wt = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">wt\n{}", f.wt_seq)))
            .expect("wt audit succeeds");
        let wt_nglyc_positions: Vec<u16> = rep_wt.chains[0]
            .putative_nglyc_positions
            .iter()
            .map(|p| p.get())
            .collect();

        let n_tag = N_TAG_POOL[n_tag_idx];
        let c_tag = C_TAG_POOL[c_tag_idx];
        let l_n = u16::try_from(n_tag.len()).expect("fits u16");
        let construct = format!(">tagged_liab\n{n_tag}{}{c_tag}", f.wt_seq);
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&construct))
            .expect("tagged audit succeeds");
        let coherence_violations = check_report_coherence(&rep);
        prop_assert!(
            coherence_violations.is_empty(),
            "tagged construct coherence violations: {:?}",
            coherence_violations
        );
        prop_assert_ne!(rep.status, ConstructPreFlightStatus::Error);
        let ch = &rep.chains[0];
        let core_span = ch
            .cleavage_profile.as_ref().expect("cp")
            .target_core_span
            .expect("target_core_span");
        let core_start = core_span.start_1based();
        let core_end = core_span.end_1based();
        for pos in &ch.putative_nglyc_positions {
            prop_assert!(
                pos.get() >= core_start && pos.get() <= core_end,
                "N-glyc position {:?} fell outside target core [{}..={}] for n_tag={:?}, c_tag={:?}",
                pos,
                core_start,
                core_end,
                n_tag,
                c_tag
            );
        }
        let shifted_nglyc_positions: Vec<u16> = ch
            .putative_nglyc_positions
            .iter()
            .map(|p| p.get())
            .collect();
        let expected_shifted: Vec<u16> = wt_nglyc_positions.iter().map(|&p| p + l_n).collect();
        prop_assert_eq!(shifted_nglyc_positions, expected_shifted);
    }

    #[test]
    fn proptest_construct_audit_closed_loop_variant_and_crop_idempotence(
        n_append_idx in 0u8..5,
        c_append_idx in 0u8..4,
        intent_idx in 0u8..2,
    ) {
        let f = fixture();
        let n_append = match n_append_idx {
            0 => "",
            1 => "MKWVTFISLLFLFSSAYS",
            2 => "MGGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGS",
            3 => "MHHHHHHSSGENLYFQG",
            _ => "MDEKRTGSLKALLVVILLLVVVILLLVVVILLLKKDEK",
        };
        let c_append = match c_append_idx {
            0 => "",
            1 => "GGGGSGGGGSGGGGSGGGGSGGGGSGGGGSGGGGS",
            2 => "LEHHHHHH",
            _ => "GSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGS",
        };
        let intent = if intent_idx == 0 {
            pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic
        } else {
            pvault_core::biophysics::ConstructCompartmentIntent::Secreted
        };
        let fasta = format!(">query\n{n_append}{}{c_append}", f.wt_seq);
        let checked = verify_closed_loop_for_fasta(&f.service, &fasta, intent)
            .expect("closed-loop verification passed");
        // Keep compiler happy when no crop/variant was emitted on clean bare constructs.
        let _ = checked;
    }
}

fn is_closed_loop_regression_code(code: AuditIssueCode) -> bool {
    matches!(
        code,
        AuditIssueCode::TruncatedGlobularDomain
            | AuditIssueCode::TerminalBoundaryCap
            | AuditIssueCode::UltraconservedViolation
            | AuditIssueCode::IsoelectricCrashPh74
    )
}

fn collect_chain_baseline_warning_codes(
    report: &ConstructAuditReportDto,
    chain_id: u32,
) -> std::collections::BTreeSet<AuditIssueCode> {
    let mut codes = std::collections::BTreeSet::new();
    for issue in &report.issues {
        if matches!(
            issue.severity,
            AuditIssueSeverity::Warning | AuditIssueSeverity::Error
        ) && issue.affects_chain(chain_id)
        {
            codes.insert(issue.code);
        }
    }
    if let Some(ref post_crop) = report.post_crop {
        for issue in &post_crop.issues {
            if matches!(
                issue.severity,
                AuditIssueSeverity::Warning | AuditIssueSeverity::Error
            ) && issue.affects_chain(chain_id)
            {
                codes.insert(issue.code);
            }
        }
    }
    codes
}

fn verify_closed_loop_for_fasta(
    service: &VaultService<LocalMmapStorage>,
    fasta: &str,
    intent: pvault_core::biophysics::ConstructCompartmentIntent,
) -> Result<usize, String> {
    let mut q = ConstructAuditQuery::new(fasta).with_detail(AuditDetailLevel::Full);
    q.intent = intent;
    q.include_rescue = true;
    let rep = service
        .audit_construct(&q)
        .map_err(|e| format!("Pass 1 audit failed: {e:#}"))?;
    let p1_violations = check_report_coherence(&rep);
    if !p1_violations.is_empty() {
        return Err(format!("Pass 1 coherence violations: {p1_violations:?}"));
    }

    let mut checked_variants = 0usize;
    for chain in &rep.chains {
        if chain.identical_to_chain_id.is_some() {
            continue;
        }
        let baseline_codes = collect_chain_baseline_warning_codes(&rep, chain.chain_id);
        for variant in &chain.recommended_variants {
            let Some(var_seq) = variant.sequence.as_deref() else {
                continue;
            };
            checked_variants += 1;
            let re_fasta = format!(">query\n{var_seq}");
            let mut re_q = ConstructAuditQuery::new(&re_fasta).with_detail(AuditDetailLevel::Full);
            re_q.intent = intent;
            let re_rep = service
                .audit_construct(&re_q)
                .map_err(|e| format!("Pass 2 audit failed for '{}': {e:#}", variant.variant_id))?;
            let p2_violations = check_report_coherence(&re_rep);
            if !p2_violations.is_empty() {
                return Err(format!(
                    "Pass 2 coherence violations for '{}': {p2_violations:?}",
                    variant.variant_id
                ));
            }
            if variant.variant_id == "wt_cropped_core"
                && re_rep.chains.first().is_some_and(|c| {
                    c.soluble_core_crop
                        .as_ref()
                        .is_some_and(|crop| crop.crop_applied)
                })
            {
                return Err(format!(
                    "wt_cropped_core re-audit violated crop fixed-point idempotence: {:?}",
                    re_rep.chains[0].soluble_core_crop
                ));
            }
            for issue in &re_rep.issues {
                if matches!(
                    issue.severity,
                    AuditIssueSeverity::Warning | AuditIssueSeverity::Error
                ) && is_closed_loop_regression_code(issue.code)
                    && !baseline_codes.contains(&issue.code)
                {
                    return Err(format!(
                        "Pass 2 variant '{}' introduced unpredicted {} ({}): {}",
                        variant.variant_id,
                        issue.code.as_str(),
                        issue.severity.as_str(),
                        issue.message
                    ));
                }
            }
        }
    }
    Ok(checked_variants)
}

#[test]
fn test_closed_loop_wt_cropped_core_non_vacuous_idempotence() {
    let f = fixture();
    // Prepend canonical albumin signal peptide under Cytosolic intent to force wt_cropped_core.
    let fasta = format!(">query\nMKWVTFISLLFLFSSAYS{}", f.wt_seq);
    let checked = verify_closed_loop_for_fasta(
        &f.service,
        &fasta,
        pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic,
    )
    .expect("closed-loop wt_cropped_core verification must pass");
    assert!(
        checked >= 1,
        "expected >= 1 synthesized wt_cropped_core variant re-audited (non-vacuous check)"
    );
}

// ---------------------------------------------------------------------------
// RM-171 / Stage-Hardening Structured Archetype-Backed Property Suites
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
enum ProteinArchetype {
    SolubleGlobular,
    SecretedSpDisulfide,
    MultiPass7TmWithPfamGap,
    AllIdr,
    SeveredCoreFragment,
    Homopolymer,
    TaggedBeforeSp,
}

const ALL_ARCHETYPES: [ProteinArchetype; 7] = [
    ProteinArchetype::SolubleGlobular,
    ProteinArchetype::SecretedSpDisulfide,
    ProteinArchetype::MultiPass7TmWithPfamGap,
    ProteinArchetype::AllIdr,
    ProteinArchetype::SeveredCoreFragment,
    ProteinArchetype::Homopolymer,
    ProteinArchetype::TaggedBeforeSp,
];

const ALL_INTENTS: [ConstructCompartmentIntent; 3] = [
    ConstructCompartmentIntent::Cytosolic,
    ConstructCompartmentIntent::Secreted,
    ConstructCompartmentIntent::Membrane,
];

const ALL_HOSTS: [ExpressionHost; 5] = [
    ExpressionHost::Auto,
    ExpressionHost::EColi,
    ExpressionHost::Yeast,
    ExpressionHost::Insect,
    ExpressionHost::Mammalian,
];

fn archetype_sequence(arch: ProteinArchetype) -> String {
    match arch {
        ProteinArchetype::SolubleGlobular => WT_CORE_SEQ.to_owned(),
        ProteinArchetype::SecretedSpDisulfide => {
            // Classic hydrophobic SP + globular core with paired Cys residues
            format!("MKWVTFISLLFLFSSAYSCAKTA{}CEQELG", &WT_CORE_SEQ[4..68])
        }
        ProteinArchetype::MultiPass7TmWithPfamGap => {
            // 7 hydrophobic transmembrane helices separated by short polar loops
            let tm = "LILVLLIVVLFLLAVVLIILVV";
            let mut s = String::from("MNGTEGPNFYVPFSNKTGVVRSPFEAPQYYLAEPWQF");
            for i in 0..7usize {
                s.push_str(tm);
                if i == 0 {
                    s.push_str("GGGGSGK");
                } else {
                    s.push_str("KDRKTEQ");
                }
            }
            s.push_str("CTVSKTETSQVAPA");
            s
        }
        ProteinArchetype::AllIdr => {
            // 100% charged/proline/serine intrinsically disordered sequence
            "MDEKPQSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSE"
                .to_owned()
        }
        ProteinArchetype::SeveredCoreFragment => WT_CORE_SEQ[35..].to_owned(),
        ProteinArchetype::Homopolymer => "Q".repeat(60),
        ProteinArchetype::TaggedBeforeSp => {
            format!("MHHHHHHSSGMKWVTFISLLFLFSSAYS{}", &WT_CORE_SEQ[4..])
        }
    }
}

fn check_archetype_report_invariants(
    arch: ProteinArchetype,
    intent: ConstructCompartmentIntent,
    emit_dna: bool,
    seq: &str,
    rep: &ConstructAuditReportDto,
) -> Result<(), String> {
    let violations = check_report_coherence(rep);
    if !violations.is_empty() {
        return Err(format!(
            "coherence violations for {arch:?}/{intent:?}: {violations:?}"
        ));
    }

    let has_misordered_tag = rep
        .issues
        .iter()
        .any(|i| i.code == AuditIssueCode::MisorderedTagBeforeSignalPeptide);
    let has_retained_tag_pass = rep.checks.chain_passed.iter().any(|cp| {
        cp.codes
            .contains(&AuditPassCode::RetainedAffinityTagDetected)
    });
    if has_misordered_tag && has_retained_tag_pass {
        return Err("RetainedAffinityTagDetected must be suppressed when MisorderedTagBeforeSignalPeptide fires".to_owned());
    }

    if matches!(arch, ProteinArchetype::Homopolymer) {
        let has_vacuous_pass = rep.checks.chain_passed.iter().any(|cp| {
            cp.codes
                .contains(&AuditPassCode::CytosolicSolubleTopologyPass)
                || cp.codes.contains(&AuditPassCode::PdbNovelTargetPass)
        });
        if has_vacuous_pass {
            return Err(
                "Homopolymer must not emit CytosolicSolubleTopologyPass or PdbNovelTargetPass"
                    .to_owned(),
            );
        }
    }

    if matches!(arch, ProteinArchetype::MultiPass7TmWithPfamGap) {
        if let Some(crop) = rep
            .chains
            .first()
            .and_then(|ch| ch.soluble_core_crop.as_ref())
        {
            for issue in rep
                .issues
                .iter()
                .filter(|i| i.code == AuditIssueCode::InterDomainLinkerLiability)
            {
                if let Some(span) = issue.span {
                    for tm in crop.topology_spans.iter().filter(|s| {
                        s.kind == pvault_core::biophysics::TopologySpanKind::TransmembraneHelix
                    }) {
                        if span.start_1based() <= tm.span.end_1based()
                            && tm.span.start_1based() <= span.end_1based()
                        {
                            return Err(format!(
                                "InterDomainLinkerLiability {span:?} overlapped TM helix {:?}",
                                tm.span
                            ));
                        }
                    }
                }
            }
        }
        if matches!(
            intent,
            ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted
        ) && rep
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::SolubleCoreCropAvailable)
        {
            return Err(format!(
                "MultiPass7Tm must abstain from SolubleCoreCropAvailable under {intent:?}"
            ));
        }
    }

    if emit_dna
        && let Some(opt) = rep
            .dna
            .as_ref()
            .and_then(|dna| dna.chains.first())
            .and_then(|c| c.optimization.as_ref())
            .and_then(|o| o.optimized_dna.as_deref())
    {
        let translated = pvault_core::dna::translate_frame1(
            opt.as_bytes(),
            pvault_core::dna::DnaTranslTable::Standard1,
        )
        .ok_or_else(|| "DNA translate_frame1 returned None".to_owned())?;
        let aa_str: String = translated.residues.iter().map(|r| r.to_char()).collect();
        if aa_str != seq {
            return Err(format!(
                "emit_dna roundtrip mismatch: translated len={} vs seq len={}",
                aa_str.len(),
                seq.len()
            ));
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Suite 1: 7 structured archetypes × 3 intents × 5 hosts × {rescue, epistasis, emit_dna}.
    #[test]
    fn prop_archetype_intent_host_invariants(
        arch_idx in 0usize..ALL_ARCHETYPES.len(),
        intent_idx in 0usize..ALL_INTENTS.len(),
        host_idx in 0usize..ALL_HOSTS.len(),
        include_rescue in any::<bool>(),
        include_epistasis in any::<bool>(),
        emit_dna in any::<bool>(),
    ) {
        let f = fixture();
        let arch = ALL_ARCHETYPES[arch_idx];
        let intent = ALL_INTENTS[intent_idx];
        let host = ALL_HOSTS[host_idx];
        let seq = archetype_sequence(arch);
        let mut q = ConstructAuditQuery::new(&seq);
        q.intent = intent;
        q.host = host;
        q.include_rescue = include_rescue;
        q.include_epistasis = include_epistasis;
        q.emit_dna = DnaEmitMode::from_bool(emit_dna);
        let rep = f.service.audit_construct(&q).expect("archetype audit succeeds");
        if let Err(msg) = check_archetype_report_invariants(arch, intent, emit_dna, &seq, &rep) {
            prop_assert!(false, "{msg}");
        }
    }
}

static DIVERSE_FITNESS_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn diverse_fitness_fixture() -> &'static AuditOracleFixture {
    DIVERSE_FITNESS_FIXTURE.get_or_init(|| {
        let base = WT_CORE_SEQ.as_bytes();
        let alt_aas = *b"VLISTNQKREDFYWHACM";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DiverseFitFam\n#=GF AC PF09997.1\n");
        // Emit WT + 23 diverse homologs (< 75% pairwise identity) so effective Neff >> 1.5
        // while keeping interior test positions 15..=65 strongly conserved.
        let _ = writeln!(sto, "DIV_WT/1-{} {WT_CORE_SEQ}", base.len());
        for row in 1..24usize {
            let mut s = base.to_vec();
            for col in 0..base.len() {
                if !(14..66).contains(&col) {
                    s[col] = alt_aas[(row * 7 + col * 3) % alt_aas.len()];
                }
            }
            let seq_str = String::from_utf8(s).expect("valid ascii aa");
            let _ = writeln!(sto, "DIV_{row:02}/1-{} {seq_str}", base.len());
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest diverse fitness stockholm");
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("diverse_fit.pvault");
        writer.finish(&vault_path).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                .expect("open reader"),
        );
        AuditOracleFixture {
            _tmp: tmp,
            service: VaultService::new(reader),
            wt_seq: WT_CORE_SEQ.to_owned(),
        }
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Suite 2: Single-construct vs parent+mutations vs construct_seqs vs Mode-2 batch parity,
    /// covering interior MSA substitutions, totally uncovered overhang substitutions, internal
    /// deletions, and internal insertions.
    #[test]
    fn prop_single_batch_mpnn_mutation_parity(
        mut_pos1 in 15usize..=65,
        del_len in 1usize..=4,
        ins_len in 1usize..=3,
    ) {
        let f = diverse_fitness_fixture();
        // Append a 6-aa unaligned tail beyond the 84-aa MSA centroid so pos 88 is strictly uncovered
        // while keeping >= 93% centroid coverage for single-construct parent anchoring.
        let parent_seq = format!("{}GGGGGG", f.wt_seq);
        let wt_bytes = parent_seq.as_bytes();
        let wt_aa = wt_bytes[mut_pos1 - 1];
        let alt_aa = alt_residue_for(wt_aa);
        let mut_token = format!("{}{mut_pos1}{}", wt_aa as char, alt_aa as char);

        let mut single_mut_bytes = wt_bytes.to_vec();
        single_mut_bytes[mut_pos1 - 1] = alt_aa;
        let single_mut_seq = String::from_utf8(single_mut_bytes).expect("ascii");

        // 1. Single-construct anchored evaluation
        let mut q_single = ConstructAuditQuery::new(&single_mut_seq);
        q_single.parent = Some(&parent_seq);
        q_single.include_epistasis = true;
        let rep_single = f.service.audit_construct(&q_single).expect("single anchored");
        prop_assert!(check_report_coherence(&rep_single).is_empty());

        // 2. Mode 1 via parent + mutations (interior sub + uncovered overhang sub + internal del + internal ins)
        let overhang_pos1 = f.wt_seq.len() + 4;
        let del_end1 = mut_pos1 + del_len - 1;
        let ins_str = "A".repeat(ins_len);
        let muts_vec = vec![
            format!("sub_in={mut_token}"),
            format!("sub_out=G{overhang_pos1}P"),
            format!("ins_out=ins{overhang_pos1}GGG"),
            format!("del_in=del{mut_pos1}-{del_end1}"),
            format!("ins_in=ins{mut_pos1}{ins_str}"),
        ];
        let mut q_muts = ConstructAuditQuery::new("");
        q_muts.parent = Some(&parent_seq);
        q_muts.mutations = Some(&muts_vec);
        q_muts.include_epistasis = true;
        let rep_muts = f.service.audit_construct(&q_muts).expect("parent+mutations");
        prop_assert!(check_report_coherence(&rep_muts).is_empty());
        prop_assert!(rep_muts.batch_leaderboard_meta.is_some());
        let lb_muts = rep_muts.batch_leaderboard.as_ref().expect("batch_leaderboard");

        // 3. Mode 1 via parent + construct_seqs for exact parity on sub_in
        let seqs_vec = vec![format!("sub_in:{single_mut_seq}")];
        let mut q_seqs = ConstructAuditQuery::new("");
        q_seqs.parent = Some(&parent_seq);
        q_seqs.batch_construct_seqs = Some(&seqs_vec);
        q_seqs.include_epistasis = true;
        let rep_seqs = f.service.audit_construct(&q_seqs).expect("parent+construct_seqs");
        prop_assert!(check_report_coherence(&rep_seqs).is_empty());
        let lb_seqs = rep_seqs.batch_leaderboard.as_ref().expect("seqs leaderboard");

        let row_sub_in = lb_muts.iter().find(|r| r.construct_label == "sub_in").expect("sub_in");
        let row_sub_out = lb_muts.iter().find(|r| r.construct_label == "sub_out").expect("sub_out");
        let row_ins_out = lb_muts.iter().find(|r| r.construct_label == "ins_out").expect("ins_out");
        let row_del_in = lb_muts.iter().find(|r| r.construct_label == "del_in").expect("del_in");
        let row_ins_in = lb_muts.iter().find(|r| r.construct_label == "ins_in").expect("ins_in");

        // Non-synonymous changes never report mutated_sites == 0 or "WT"
        for row in [row_sub_in, row_sub_out, row_ins_out, row_del_in, row_ins_in] {
            prop_assert!(row.mutated_sites >= 1, "row {} had mutated_sites=0", row.construct_label);
            prop_assert_ne!(row.top_defect.as_deref(), Some("WT"));
            if let Some(site) = &row.site {
                prop_assert!(site.len() <= 128, "site exceeded 128 B: {site}");
            }
        }

        // Unaligned multi-residue overhang insertion yields UnscoredOutsideCoverage cleanly
        prop_assert_eq!(row_ins_out.status, pvault_core::epistasis::BatchVariantStatus::UnscoredOutsideCoverage);
        prop_assert!(row_ins_out.composite_score.is_none());
        prop_assert_eq!(row_ins_out.mutated_sites, 3);
        prop_assert!(!row_ins_out.unscored_positions.is_empty());

        // Single-construct vs mutations vs construct_seqs parity within 1e-4
        let single_score = rep_single.chains[0]
            .construct_fitness
            .as_ref()
            .expect("single construct_fitness")
            .delta_e_total;
        let muts_score = row_sub_in.composite_score.expect("sub_in scored");
        let seqs_score = lb_seqs[0].composite_score.expect("seqs scored");
        prop_assert!((single_score - muts_score).abs() < 1e-4, "single={single_score} vs muts={muts_score}");
        prop_assert!((muts_score - seqs_score).abs() < 1e-4, "muts={muts_score} vs seqs={seqs_score}");

        // Totally uncovered overhang mutation yields UnscoredOutsideCoverage with None score
        prop_assert_eq!(row_sub_out.status, pvault_core::epistasis::BatchVariantStatus::UnscoredOutsideCoverage);
        prop_assert!(row_sub_out.composite_score.is_none());
        prop_assert!(row_sub_out.site.is_none());
        prop_assert_eq!(
            row_sub_out
                .unscored_positions
                .iter()
                .map(|p| p.get())
                .collect::<Vec<_>>(),
            vec![u16::try_from(overhang_pos1).expect("u16")]
        );

        // Internal deletions never emit N-term/C-term clipping notation
        if let Some(defect) = &row_del_in.top_defect {
            prop_assert!(!defect.starts_with("DEL N-term<") && !defect.starts_with("DEL C-term>"), "bad del defect: {defect}");
        }

        // 4. Mode 2 unanchored divergent_ortholog must omit `site` on every row
        let mode2_seqs = vec![format!("c1:{parent_seq}"), format!("c2:{single_mut_seq}")];
        let mut q_mode2 = ConstructAuditQuery::new("");
        q_mode2.batch_construct_seqs = Some(&mode2_seqs);
        q_mode2.include_epistasis = true;
        let rep_mode2 = f.service.audit_construct(&q_mode2).expect("mode2");
        prop_assert!(check_report_coherence(&rep_mode2).is_empty());
        for row in rep_mode2.batch_leaderboard.as_deref().unwrap_or(&[]) {
            prop_assert!(row.site.is_none(), "Mode 2 must omit site: {:?}", row.site);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Suite 3: Mode conflicts, combined Batch+DMS exact column accounting, and PVEP v7 round-trips.
    #[test]
    fn prop_mode_conflicts_routing_and_roundtrips(
        win_start in 1usize..=72,
        win_len in 4usize..=16,
        frob_val in prop::option::of(0.01f32..5.0f32),
    ) {
        let f = fixture();
        let parent_seq = format!("{}GGGGGGGG", f.wt_seq);
        let win_end = (win_start + win_len - 1).min(parent_seq.len());

        // 1. Conflicting modes must return Err
        let one_mut = vec!["A2P".to_owned()];
        let one_seq = vec![f.wt_seq.clone()];
        let mut conflict_seq_parent_mut = ConstructAuditQuery::new(&f.wt_seq);
        conflict_seq_parent_mut.parent = Some(&f.wt_seq);
        conflict_seq_parent_mut.mutations = Some(&one_mut);
        prop_assert!(f.service.audit_construct(&conflict_seq_parent_mut).is_err());

        let mut conflict_mut_and_seqs = ConstructAuditQuery::new("");
        conflict_mut_and_seqs.parent = Some(&f.wt_seq);
        conflict_mut_and_seqs.mutations = Some(&one_mut);
        conflict_mut_and_seqs.batch_construct_seqs = Some(&one_seq);
        prop_assert!(f.service.audit_construct(&conflict_mut_and_seqs).is_err());

        let accession_in_seq = ConstructAuditQuery::new("P42212");
        prop_assert!(f.service.audit_construct(&accession_in_seq).is_err());

        // 2. Combined Batch + DMS in single pass with exact DMS column accounting
        let combo_muts = vec!["v1=K3P".to_owned()];
        let mut q_combo = ConstructAuditQuery::new("");
        q_combo.parent = Some(&parent_seq);
        q_combo.mutations = Some(&combo_muts);
        q_combo.dms_span = Some(
            pvault_core::types::ConstructSpan1::from_raw_1based(
                u16::try_from(win_start).expect("u16"),
                u16::try_from(win_end).expect("u16"),
            )
            .expect("valid span"),
        );
        q_combo.include_epistasis = true;
        let rep_combo = f.service.audit_construct(&q_combo).expect("combined batch+dms");
        prop_assert!(check_report_coherence(&rep_combo).is_empty());
        prop_assert!(rep_combo.batch_leaderboard_meta.is_some());
        prop_assert!(rep_combo.batch_leaderboard.is_some());
        if let Some(dms) = &rep_combo.dms_window {
            prop_assert_eq!(
                dms.mutable_columns_count + dms.locked_columns_count,
                dms.window_cols
            );
            prop_assert_eq!(
                usize::from(dms.window_cols) + dms.unaligned_positions.len(),
                win_end - win_start + 1
            );
            prop_assert_eq!(
                dms.locked_positions.len(),
                usize::from(dms.locked_columns_count)
            );
            prop_assert!(dms.locked_positions.windows(2).all(|w| w[0] < w[1]));
            prop_assert!(dms.unaligned_positions.windows(2).all(|w| w[0] < w[1]));
        }

        // 3. PVEP v7 round-trip preserves potts_frob_apc, enforces monotonic top_couplings with
        // zero noise rows, and fails closed on legacy v6 or ±Inf coupling values.
        let mut table = f
            .service
            .build_hoisted_epistasis_table(
                ClusterSelector::ById(pvault_core::types::ClusterId::new(0).expect("cid 0")),
                None,
                16,
                64,
            )
            .expect("build hoisted epistasis table");
        table
            .epistasis_report
            .top_couplings
            .push(pvault_core::epistasis::ColumnEpistasisCoupling {
                col_i: pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
                    pvault_core::types::CentroidCol0::new(0).expect("c0"),
                ),
                col_j: pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
                    pvault_core::types::CentroidCol0::new(2).expect("c2"),
                ),
                raw_mi_bits: 0.42,
                mi_apc_bits: 0.31,
                distance_angstroms: Some(5.5),
                potts_frob_apc: frob_val,
            });
        let mut bytes = pvault_core::epistasis::encode_epistasis_table_binary(&table);
        let decoded = pvault_core::epistasis::decode_epistasis_table_binary(&bytes)
            .expect("decode pvep v7");
        let last = decoded
            .epistasis_report
            .top_couplings
            .last()
            .expect("coupling present");
        match (frob_val, last.potts_frob_apc) {
            (Some(a), Some(b)) => prop_assert!((a - b).abs() < 1e-6),
            (None, None) => {}
            other => prop_assert!(false, "potts_frob_apc mismatch: {other:?}"),
        }
        // Verify zero degenerate (raw_mi_bits < 1e-4 && mi_apc_bits == 0.0) noise rows in real hoisted report
        let real_table = f
            .service
            .build_hoisted_epistasis_table(
                ClusterSelector::ById(pvault_core::types::ClusterId::new(0).expect("cid 0")),
                None,
                16,
                64,
            )
            .expect("real hoisted table");
        for c in &real_table.epistasis_report.top_couplings {
            prop_assert!(
                !(c.raw_mi_bits < 1e-4 && c.mi_apc_bits == 0.0),
                "degenerate zero-signal coupling leaked: {c:?}"
            );
        }
        for pair in real_table.epistasis_report.top_couplings.windows(2) {
            let k0 = pair[0].potts_frob_apc.unwrap_or(pair[0].mi_apc_bits);
            let k1 = pair[1].potts_frob_apc.unwrap_or(pair[1].mi_apc_bits);
            prop_assert!(k0 >= k1 - 1e-6, "non-monotonic top_couplings: {k0} < {k1}");
        }
        // Mutating wire version byte from 7 -> 6 must fail closed
        bytes[4] = 6;
        prop_assert!(pvault_core::epistasis::decode_epistasis_table_binary(&bytes).is_err());

        // Injecting +Inf potts_frob_apc must fail closed on decode
        if let Some(last_mut) = table.epistasis_report.top_couplings.last_mut() {
            last_mut.potts_frob_apc = Some(f32::INFINITY);
        }
        let inf_bytes = pvault_core::epistasis::encode_epistasis_table_binary(&table);
        prop_assert!(pvault_core::epistasis::decode_epistasis_table_binary(&inf_bytes).is_err());
    }
}

#[test]
fn regression_targeted_secreted_anchor_dna_hint_and_surface_neutrality() {
    let f = fixture();
    // 1. Untranslated DNA input mentions translate_dna=true and has zero CLI/MCP flag leaks
    let dna_like = "ATGGCGAAAACCGCGTATATTGCGAAACAGCGCCAGATTAGCTTTGTGAAAAGCCATTTTAGCCGC";
    let rep_dna = f
        .service
        .audit_construct(&ConstructAuditQuery::new(dna_like))
        .expect("dna-like input audits");
    let nuc_issue = rep_dna
        .issues
        .iter()
        .find(|i| i.code == AuditIssueCode::NucleotideLikeSequence)
        .expect("NUCLEOTIDE_LIKE_SEQUENCE emitted");
    let rem = nuc_issue.remediation.as_deref().unwrap_or("");
    assert!(
        rem.contains("translate_dna=true"),
        "expected translate_dna=true hint in remediation: {rem}"
    );
    for forbidden in [
        "--parent",
        "--cluster-id",
        "--family",
        "pvault_lookup_accession",
        "audit_construct",
    ] {
        assert!(
            !rem.contains(forbidden) && !nuc_issue.message.contains(forbidden),
            "surface-specific token '{forbidden}' leaked into shared diagnostic"
        );
    }

    // 2. Q*60 homopolymer emits LOW_COMPLEXITY_HOMOPOLYMER + POLY_GLN_AMYLOID_RISK with zero vacuous passes
    let q60 = "Q".repeat(60);
    let mut q_hom = ConstructAuditQuery::new(&q60);
    q_hom.emit_dna = DnaEmitMode::from_bool(true);
    let rep_hom = f.service.audit_construct(&q_hom).expect("q60 audit");
    assert!(check_report_coherence(&rep_hom).is_empty());
    assert!(
        rep_hom
            .issues
            .iter()
            .any(|i| i.code == AuditIssueCode::LowComplexityHomopolymer)
    );
    assert!(!rep_hom.checks.chain_passed.iter().any(|cp| {
        cp.codes
            .contains(&AuditPassCode::CytosolicSolubleTopologyPass)
            || cp.codes.contains(&AuditPassCode::PdbNovelTargetPass)
    }));
}

fn write_dirty_crystal_p3d(
    dir: &std::path::Path,
    wt_bytes: &[u8],
    n_crystal_muts: usize,
    seed: u8,
) -> Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let mut crystal_bytes = wt_bytes.to_vec();
    for m in 0..n_crystal_muts {
        let pos = 8 + ((m * 9 + usize::from(seed) * 3) % (wt_bytes.len() - 16));
        crystal_bytes[pos] = alt_residue_for(crystal_bytes[pos]);
    }
    let crystal_res: Vec<Residue> = crystal_bytes
        .iter()
        .copied()
        .filter_map(Residue::from_ascii)
        .collect();
    let pi = std::f32::consts::PI;
    let angles = vec![(-57.0_f32.to_radians(), -47.0_f32.to_radians(), pi); crystal_res.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&crystal_res, &angles);
    let mut frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&crystal_res, &atoms, None)
            .expect("valid crystal frame");
    frame.quality_q = vec![92; crystal_res.len()];
    let len_u16 = u16::try_from(crystal_res.len()).expect("len u16");
    let mut p3d_w = StructureVaultWriter::new();
    p3d_w
        .add_chain(P3dChainInput {
            accession: "4YWP_A".to_owned(),
            secondary_accession: Some("4YWP_A".to_owned()),
            description: "Engineered mutant crystal".to_owned(),
            tax_id: TaxId::new(9606),
            residues: crystal_res,
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(1.5),
            source: StructureSource::WwPdb,
            col0_quality_q: 92,
            col1_worst_quality_q: 92,
            states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add crystal chain");
    let p3d_path = dir.join("dirty_crystal.p3d");
    p3d_w.finish(&p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d"),
    )
}

fn load_tiny_test_mpnn_models(dir: &std::path::Path) -> Arc<pvault_query::service::MpnnModelSet> {
    let mpnn_dir = dir.join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir mpnn");
    let cfg = pvault_3d::mpnn::MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: pvault_3d::mpnn::MPNN_VOCAB_SIZE,
    };
    let lens = pvault_3d::mpnn::format::canonical_tensor_lengths(cfg);
    let owned: Vec<Vec<f32>> = lens.iter().map(|&n| vec![0.01_f32; n]).collect();
    let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
    let buf = pvault_3d::mpnn::serialize_mpnn_weights(
        cfg,
        pvault_3d::mpnn::MpnnModelKind::ProteinMpnn,
        &refs,
        "MIT License (test)",
    )
    .expect("serialize pvmpnn");
    std::fs::write(
        mpnn_dir.join(pvault_query::service::PROTEIN_MPNN_WEIGHTS_FILENAME),
        buf.as_bytes(),
    )
    .expect("write mpnn weights");
    Arc::new(
        pvault_query::service::MpnnModelSet::discover_from_dir_strict(&mpnn_dir)
            .expect("load mpnn"),
    )
}

fn build_dirty_crystal_fixture(
    n_crystal_muts: usize,
    seed: u8,
) -> (tempfile::TempDir, VaultService<LocalMmapStorage>, String) {
    let wt_bytes = WT_CORE_SEQ.as_bytes();
    let alt_aas = *b"DEKRNQSTVLIYFW";
    // Build a homologous centroid at ~80% identity (< 90% parent-fitness threshold) to WT_CORE_SEQ.
    let mut cent = wt_bytes.to_vec();
    for k in 0..17usize {
        let pos = (k * 5 + usize::from(seed)) % wt_bytes.len();
        let mut alt = alt_aas[(k + usize::from(seed)) % alt_aas.len()];
        if alt == cent[pos] {
            alt = if cent[pos] == b'A' { b'G' } else { b'A' };
        }
        cent[pos] = alt;
    }
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DirtyCrystalFam\n#=GF AC PF09997.1\n");
    for row in 0..16usize {
        let mut s = cent.clone();
        for col in 0..8usize {
            let p = (row * 7 + col * 9) % wt_bytes.len();
            s[p] = alt_aas[(row + col) % alt_aas.len()];
        }
        let seq_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "ORTH_{row:02}/1-{} {seq_str}", wt_bytes.len());
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("ingest dirty crystal stockholm");
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("dirty_crystal.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );

    let p3d = write_dirty_crystal_p3d(tmp.path(), wt_bytes, n_crystal_muts, seed);
    let models = load_tiny_test_mpnn_models(tmp.path());
    let svc = VaultService::new(reader)
        .with_structure_vault(p3d)
        .with_mpnn_models(models);
    svc.prewarm_p3d_join_index();
    (tmp, svc, WT_CORE_SEQ.to_owned())
}

/// Orthogonal non-ELK globular cluster fixture (zero `E`/`L`/`K`/`S`/`G`) so synthetic `DENOVO_3H`
/// heptad coiled-coils never share local SW motif hits when testing unrelated explicit cluster pins.
static NON_ELK_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn non_elk_fixture() -> &'static AuditOracleFixture {
    NON_ELK_FIXTURE.get_or_init(|| {
        const NON_ELK_CORE: &str =
            "MACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFH";
        let base = NON_ELK_CORE.as_bytes();
        let alt_aas = *b"ACDFHIMNPQRTVWY";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID NonElkFam\n#=GF AC PF09996.1\n");
        for row in 0..16usize {
            let mut s = base.to_vec();
            for col in 1..12usize {
                if (row + col) % 3 == 1 {
                    s[col] = alt_aas[(row + col) % alt_aas.len()];
                }
            }
            let seq_str = String::from_utf8(s).expect("valid ascii aa");
            let _ = writeln!(sto, "NONELK_{row:02}/1-{} {seq_str}", base.len());
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest non-elk stockholm");
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("non_elk.pvault");
        writer.finish(&vault_path).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                .expect("open reader"),
        );
        AuditOracleFixture {
            _tmp: tmp,
            service: VaultService::new(reader),
            wt_seq: NON_ELK_CORE.to_owned(),
        }
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn proptest_p0_1_dirty_crystal_explicit_cluster_wt_never_destabilizing(
        n_crystal_muts in 1usize..=7,
        seed in 0u8..8,
    ) {
        let (_tmp, svc, wt_seq) = build_dirty_crystal_fixture(n_crystal_muts, seed);
        let mut q = ConstructAuditQuery::new(&wt_seq);
        q.cluster_selector = Some(ClusterSelector::ById(pvault_core::types::ClusterId::ZERO));
        q.include_epistasis = true;
        let rep = svc.audit_construct(&q).expect("dirty crystal explicit cluster audit");
        let coh = check_report_coherence(&rep);
        prop_assert!(coh.is_empty(), "coherence violations: {coh:?}");
        prop_assert!(
            !rep.issues
                .iter()
                .any(|i| i.code == AuditIssueCode::EvolutionaryFitnessDestabilizing),
            "WT with explicit cluster + mutant .p3d crystal must NEVER emit EVOLUTIONARY_FITNESS_DESTABILIZING: {:?}",
            rep.issues
        );
        prop_assert!(
            !rep.issues
                .iter()
                .any(|i| i.message.contains("Parent-anchored")),
            "WT without explicit parent must NEVER format as Parent-anchored: {:?}",
            rep.issues
        );
    }

    #[test]
    fn proptest_p0_3_and_p2_2_orphan_coiled_coil_dms_never_fabricates(
        repeat_count in 3usize..=5,
        span_start in 1u16..=20,
        span_len in 5u16..=20,
        explicit_pin in any::<bool>(),
    ) {
        let f = non_elk_fixture();
        // Synthetic de novo coiled-coil heptad bundle (DENOVO_3H family) unrelated to fixture cluster.
        let mut seq = String::from("MGS");
        for _ in 0..repeat_count {
            seq.push_str("EEELEKLLKKLEELLEKLLKKGSG");
        }
        let seq_u16 = u16::try_from(seq.len()).expect("fits u16");
        let end = (span_start + span_len - 1).min(seq_u16);
        let mut q = ConstructAuditQuery::new(&seq);
        q.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(span_start, end);
        if explicit_pin {
            q.cluster_selector = Some(ClusterSelector::ById(pvault_core::types::ClusterId::ZERO));
        }
        let rep = f.service.audit_construct(&q).expect("orphan coiled-coil dms audit");
        let coh = check_report_coherence(&rep);
        prop_assert!(coh.is_empty(), "coherence violations: {coh:?}");
        prop_assert!(rep.dms_window.is_none(), "orphan/unaligned construct must never fabricate dms_window");
        prop_assert!(rep.chains[0].epistasis_gating_mode.is_none());
        prop_assert_ne!(
            rep.status,
            ConstructPreFlightStatus::NoIssuesFound,
            "explicit dms_span on unscorable orphan/pinned-mismatch must never return NoIssuesFound"
        );
        if explicit_pin {
            prop_assert!(
                rep.issues
                    .iter()
                    .any(|i| i.code == AuditIssueCode::ClusterHomologyMismatch
                        && i.severity == AuditIssueSeverity::Warning)
            );
            prop_assert!(
                !rep.issues
                    .iter()
                    .any(|i| i.code == AuditIssueCode::OrphanUnverifiedNovelFold)
            );
            prop_assert!(
                rep.checks
                    .skipped
                    .iter()
                    .any(|s| s.code == AuditSkippedCode::DmsSkipped)
            );
        } else {
            prop_assert!(
                rep.issues
                    .iter()
                    .any(|i| i.code == AuditIssueCode::OrphanUnverifiedNovelFold)
            );
            prop_assert!(
                rep.issues
                    .iter()
                    .any(|i| i.code == AuditIssueCode::DmsWindowUnaligned
                        && i.severity == AuditIssueSeverity::Warning)
            );
        }
    }
}

/// Dirty realistic fixture for Proptest #2b (`P0-2`, `INV-1`): UniRef30-like cluster whose centroid
/// (`UniRef100_G8ZF31`) has 0 `.pdom` rows, first sibling (`A0A1234567`) has a partial-fragment
/// `.pdom` row (`76 aa < p10 105`), and second sibling (`P69905`) has a full-length `.pdom` row
/// (`132 aa >= p50 111`).
static DIRTY_PDOM_SIBLING_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn dirty_pdom_sibling_fixture() -> &'static AuditOracleFixture {
    DIRTY_PDOM_SIBLING_FIXTURE.get_or_init(|| {
        const HBA_WT: &str = concat!(
            "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPN",
            "ALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
        );
        let tmp = tempfile::tempdir().expect("tempdir");
        // Primary cluster: centroid UniRef100_G8ZF31 (0 pdom rows), partial sibling A0A1234567,
        // full-length sibling P69905.
        let primary_sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID GlobinClust\n\
             UniRef100_G8ZF31 {HBA_WT}\n\
             UniRef100_A0A1234567 {HBA_WT}\n\
             UniRef100_P69905 {HBA_WT}\n//\n"
        );
        let primary_path = tmp.path().join("primary_hba.pvault");
        let mut pw = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
            pvault_core::types::DatasetProvenance::from_preset(
                pvault_core::types::ProvenancePreset::UniRef30,
                "2026_01",
            ),
        );
        parse_stockholm_stream(Cursor::new(primary_sto.as_bytes()), |c| pw.add_cluster(c))
            .expect("parse primary");
        pw.finish(&primary_path).expect("finish primary");
        let primary_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&primary_path).expect("open primary"))
                .expect("primary reader"),
        );

        // Companion Pfam .pdom vault: 10 full-length 132-aa Globin rows (setting p10=132, p50=132)
        // plus partial-fragment sibling A0A1234567/27-102 (76 aa) and full P69905/6-137 (132 aa).
        let mut pfam_sto = String::from("# STOCKHOLM 1.0\n#=GF ID Globin\n#=GF AC PF00042.27\n");
        let full_slice = &HBA_WT[5..137];
        let part_aligned = format!("{}{}{}", "-".repeat(21), &HBA_WT[26..102], "-".repeat(35));
        let _ = writeln!(pfam_sto, "A0A1234567.1/27-102 {part_aligned}");
        let _ = writeln!(pfam_sto, "P69905.2/6-137 {full_slice}");
        for idx in 0..10usize {
            let _ = writeln!(pfam_sto, "Q9GLB{idx}.1/6-137 {full_slice}");
        }
        pfam_sto.push_str("//\n");
        let pfam_path = tmp.path().join("pfam_hba.pvault");
        let mut dw = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(pvault_core::types::VaultEntityKind::DomainSlice)
            .with_provenance(pvault_core::types::DatasetProvenance::from_preset(
                pvault_core::types::ProvenancePreset::PfamA,
                "37.0",
            ));
        parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| dw.add_cluster(c))
            .expect("parse pfam");
        dw.finish(&pfam_path).expect("finish pfam");
        let pfam_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pfam_path).expect("open pfam"))
                .expect("pfam reader"),
        );
        assert!(pfam_reader.domain_sidecar().is_some());

        AuditOracleFixture {
            _tmp: tmp,
            service: VaultService::new(primary_reader).with_domain_vault(pfam_reader),
            wt_seq: HBA_WT.to_owned(),
        }
    })
}

struct Ki02ProptestFixture {
    _tmp: tempfile::TempDir,
    svc_with_pvtax: [VaultService<LocalMmapStorage>; 5],
    svc_without_pvtax: [VaultService<LocalMmapStorage>; 5],
}

static KI02_FIXTURE: OnceLock<Ki02ProptestFixture> = OnceLock::new();

const KI02_PROP_CORE: &str = concat!(
    "APPRLICDSRVLERYLLEAKEAEDVTTGCAAEHCSLDEQITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQA",
    "LLVQSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGE"
);
const KI02_NATIVE_SP: &str = "MALWMRLLPLLALLALWGPDPAAA";
const KI02_PELB: &str = "MKYLLPTAAAGLLLLAAQPAMA";
const KI02_OMPA: &str = "MKKTAIAIAVALAGFATVAQA";
const KI02_IGK: &str = "METDTLLLWVLLLWVPGSTG";

fn ki02_fixture() -> &'static Ki02ProptestFixture {
    KI02_FIXTURE.get_or_init(|| {
        use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};

        let tmp = tempfile::tempdir().expect("tempdir");
        let taxdump = tmp.path().join("taxdump");
        std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
        let nodes = "\
1\t|\t1\t|\tno rank\t|\n\
131567\t|\t1\t|\tno rank\t|\n\
2\t|\t131567\t|\tsuperkingdom\t|\n\
562\t|\t2\t|\tspecies\t|\n\
2759\t|\t131567\t|\tsuperkingdom\t|\n\
33208\t|\t2759\t|\tkingdom\t|\n\
9606\t|\t33208\t|\tspecies\t|\n\
4751\t|\t2759\t|\tkingdom\t|\n\
4932\t|\t4751\t|\tspecies\t|\n\
10239\t|\t1\t|\tsuperkingdom\t|\n\
2697049\t|\t10239\t|\tspecies\t|\n";
        let names = "\
1\t|\troot\t|\t\t|\tscientific name\t|\n\
131567\t|\tcellular organisms\t|\t\t|\tscientific name\t|\n\
2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
33208\t|\tMetazoa\t|\t\t|\tscientific name\t|\n\
9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
4751\t|\tFungi\t|\t\t|\tscientific name\t|\n\
4932\t|\tSaccharomyces cerevisiae\t|\t\t|\tscientific name\t|\n\
10239\t|\tViruses\t|\t\t|\tscientific name\t|\n\
2697049\t|\tSARS-CoV-2\t|\t\t|\tscientific name\t|\n";
        std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes.dmp");
        std::fs::write(taxdump.join("names.dmp"), names).expect("names.dmp");
        let pvtax_path = tmp.path().join("tax.pvtax");
        TaxPvtaxBuilder::build_to_file(
            &TaxonomyInputSource::detect(&taxdump).expect("detect"),
            &pvtax_path,
            "2026_12",
        )
        .expect("pvtax");
        let pvtax = Arc::new(
            TaxPvtaxView::open(
                &pvtax_path,
                pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
            )
            .expect("open pvtax"),
        );

        let no_tax_dir = tmp.path().join("no_pvtax");
        std::fs::create_dir_all(&no_tax_dir).expect("mkdir no_pvtax");

        // 5 taxonomic slots: Metazoa(9606), Fungi(4932), Bacteria(562), Virus(2697049), Unknown(0)
        let tax_ids: [u32; 5] = [9606, 4932, 562, 2_697_049, 0];
        let build_slot = |idx: usize, with_tax: bool| -> VaultService<LocalMmapStorage> {
            let tid = tax_ids[idx];
            let tax_tag = if tid > 0 {
                format!(" TaxID={tid}")
            } else {
                String::new()
            };
            let sto = format!(
                "# STOCKHOLM 1.0\n#=GF ID KI02_{idx}\n#=GS REF_{idx} DE Ref{tax_tag}\nREF_{idx} M{KI02_PROP_CORE}\n//\n"
            );
            let base_dir = if with_tax { tmp.path() } else { &no_tax_dir };
            let path = base_dir.join(format!("ki02_{idx}.pvault"));
            let mut w = VaultWriter::new(TopologyMode::Monolithic)
                .with_entity_kind(pvault_core::types::VaultEntityKind::FullLengthProtein);
            parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
                for m in &mut c.members {
                    m.termini = pvault_core::types::SequenceTermini::BOTH_INTACT;
                }
                w.add_cluster(c)
            })
            .expect("parse");
            w.finish(&path).expect("finish");
            let mut reader =
                VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("open");
            if with_tax {
                reader.set_taxonomy(Arc::clone(&pvtax));
            } else {
                reader = reader.without_taxonomy();
                assert!(reader.metadata().taxonomy().is_none());
            }
            VaultService::new(Arc::new(reader))
        };

        Ki02ProptestFixture {
            svc_with_pvtax: std::array::from_fn(|i| build_slot(i, true)),
            svc_without_pvtax: std::array::from_fn(|i| build_slot(i, false)),
            _tmp: tmp,
        }
    })
}

fn conservative_sub(ch: u8) -> u8 {
    match ch {
        b'V' => b'I',
        b'I' | b'L' => b'V',
        b'D' => b'E',
        b'E' => b'D',
        b'K' => b'R',
        b'R' => b'K',
        b'S' => b'T',
        b'T' => b'S',
        b'A' => b'G',
        b'F' => b'Y',
        b'Y' => b'F',
        b'N' => b'Q',
        b'Q' => b'N',
        _ => b'A',
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Proptest #2b (`P0-2`, `INV-1`): Dirty realistic fixture with 0-pdom centroid + partial
    /// fragment sibling + full-length sibling proves `WT + 1 conservative point mutation` NEVER
    /// flips `TRUNCATED_GLOBULAR_DOMAIN` `false -> true`.
    #[test]
    fn proptest_p0_2_dirty_pdom_sibling_conservative_point_mut_never_truncates(
        mut_pos0 in 1usize..136,
    ) {
        let f = dirty_pdom_sibling_fixture();
        let mut seq_bytes = f.wt_seq.as_bytes().to_vec();
        seq_bytes[mut_pos0] = conservative_sub(seq_bytes[mut_pos0]);
        let mut_seq = String::from_utf8(seq_bytes).expect("ascii");

        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">hba_mut\n{mut_seq}")))
            .expect("audit hba mut");
        let coh = check_report_coherence(&rep);
        prop_assert!(coh.is_empty(), "coherence violations: {coh:?}");
        prop_assert!(
            !rep.issues
                .iter()
                .any(|i| i.code == AuditIssueCode::TruncatedGlobularDomain),
            "WT + 1 conservative mut at pos0={mut_pos0} must NEVER flip TRUNCATED_GLOBULAR_DOMAIN: {:?}",
            rep.issues
        );
        prop_assert!(
            rep.chains[0]
                .domains
                .iter()
                .any(|d| d.label.contains("PF00042") && d.span.len() >= 105),
            "full-length PF00042 sibling must win over partial fragment: {:?}",
            rep.chains[0].domains
        );
    }

    /// Proptest #7 (`P2-1`, `INV-4`): Domainless 0-3D periodic synthetic tandem repeats (`(GGGGS)n`,
    /// `(GS)n`, `(EAAAK)n`, and random `2..=6 aa` units) always emit `Warning: LOW_COMPLEXITY_HOMOPOLYMER`
    /// with `protein_sol_score == None` and `0` coherence violations, while non-periodic globular
    /// controls never false-positive.
    #[test]
    fn proptest_p2_1_domainless_periodic_repeats_warn_without_globular_fp(
        mode in 0u8..4,
        reps in 6usize..=16,
        unit_len in 2usize..=6,
        seed in 0u8..32,
    ) {
        let f = non_elk_fixture();
        let unit: String = match mode {
            0 => "GGGGS".to_owned(),
            1 => "GS".to_owned(),
            2 => "EAAAK".to_owned(),
            _ => {
                // Random 2..=6 aa repeat from distinct non-homopolymer alphabet (excluding C/Q/W/Y/F)
                const ALPHA: &[u8] = b"GSAELKVT";
                let mut u = String::with_capacity(unit_len);
                for k in 0..unit_len {
                    let ch = ALPHA[(usize::from(seed) + k * 3) % ALPHA.len()] as char;
                    u.push(ch);
                }
                u
            }
        };
        let min_reps = 24usize.div_ceil(unit.len()).max(reps);
        let seq = format!("M{}", unit.repeat(min_reps));
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">syn_rep\n{seq}")))
            .expect("audit periodic repeat");
        let coh = check_report_coherence(&rep);
        prop_assert!(coh.is_empty(), "coherence violations: {coh:?}");
        prop_assert_ne!(
            rep.status,
            ConstructPreFlightStatus::NoIssuesFound,
            "domainless periodic repeat '{}'x{} must not return NoIssuesFound",
            unit,
            min_reps
        );
        prop_assert!(
            rep.issues.iter().any(|i| {
                i.code == AuditIssueCode::LowComplexityHomopolymer
                    && i.severity == AuditIssueSeverity::Warning
            }),
            "expected Warning LOW_COMPLEXITY_HOMOPOLYMER for '{unit}'x{min_reps}, got {:?}",
            rep.issues
        );
        prop_assert!(
            rep.chains[0].protein_sol_score.is_none(),
            "domainless periodic repeat must abstain from Protein-Sol"
        );
        prop_assert!(
            rep.checks
                .skipped
                .iter()
                .any(|s| s.code == AuditSkippedCode::CytosolicExpressionSolubilitySkipped),
            "expected CytosolicExpressionSolubilitySkipped for '{unit}'x{min_reps}"
        );

        // Non-periodic globular control must NEVER false-positive LOW_COMPLEXITY_HOMOPOLYMER
        let glob_rep = fixture()
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">wt\n{}", fixture().wt_seq)))
            .expect("globular control");
        prop_assert!(
            !glob_rep
                .issues
                .iter()
                .any(|i| i.code == AuditIssueCode::LowComplexityHomopolymer),
            "globular control must never emit LOW_COMPLEXITY_HOMOPOLYMER"
        );
    }
}

fn ki02_core_with_sequons(sequon_count: u8) -> String {
    let mut bytes = KI02_PROP_CORE.as_bytes().to_vec();
    // Inject 0..=3 well-separated N-{P}-[ST]-{P} sequons at safe interior coordinates
    if sequon_count >= 1 {
        bytes[38] = b'N';
        bytes[39] = b'I';
        bytes[40] = b'T';
        bytes[41] = b'V';
    }
    if sequon_count >= 2 {
        bytes[83] = b'N';
        bytes[84] = b'S';
        bytes[85] = b'T';
        bytes[86] = b'Q';
    }
    if sequon_count >= 3 {
        bytes[120] = b'N';
        bytes[121] = b'A';
        bytes[122] = b'T';
        bytes[123] = b'A';
    }
    String::from_utf8(bytes).expect("ascii")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn proptest_audit_ki02_cross_kingdom_host_biology_invariants(
        taxon_idx in 0usize..5,
        with_pvtax in any::<bool>(),
        sequon_count in 0u8..=3,
        leader_idx in 0u8..=4,
        host_idx in 0usize..5,
        intent_idx in 0usize..3,
    ) {
        const HOSTS: [ExpressionHost; 5] = [
            ExpressionHost::Auto,
            ExpressionHost::EColi,
            ExpressionHost::Mammalian,
            ExpressionHost::Insect,
            ExpressionHost::Yeast,
        ];
        const INTENTS: [ConstructCompartmentIntent; 3] = [
            ConstructCompartmentIntent::Cytosolic,
            ConstructCompartmentIntent::Secreted,
            ConstructCompartmentIntent::Membrane,
        ];

        let f = ki02_fixture();
        let svc = if with_pvtax {
            &f.svc_with_pvtax[taxon_idx]
        } else {
            &f.svc_without_pvtax[taxon_idx]
        };
        let host = HOSTS[host_idx];
        let intent = INTENTS[intent_idx];
        let core = ki02_core_with_sequons(sequon_count);
        let seq = match leader_idx {
            0 => format!("M{core}"),
            1 => format!("{KI02_PELB}{core}"),
            2 => format!("{KI02_OMPA}{core}"),
            3 => format!("{KI02_NATIVE_SP}{core}"),
            _ => format!("{KI02_IGK}{core}"),
        };
        let fasta = format!(">query\n{seq}\n");
        let mut q = ConstructAuditQuery::new(&fasta);
        q.host = host;
        q.intent = intent;
        let rep = svc.audit_construct(&q).expect("ki02 audit");
        let coh = check_report_coherence(&rep);
        prop_assert!(coh.is_empty(), "coherence violations: {coh:?}");

        let incompat_count = rep
            .issues
            .iter()
            .filter(|i| {
                i.code == AuditIssueCode::HostExpressionIncompatibility
                    && i.severity == AuditIssueSeverity::Warning
            })
            .count();
        // Single-diagnostic totality: never emit duplicate HOST_EXPRESSION_INCOMPATIBILITY
        prop_assert!(
            incompat_count <= 1,
            "duplicate HOST_EXPRESSION_INCOMPATIBILITY ({incompat_count})"
        );
        // host == Auto and intent == Cytosolic MUST remain completely silent
        if host == ExpressionHost::Auto || intent == ConstructCompartmentIntent::Cytosolic {
            prop_assert_eq!(incompat_count, 0);
        }

        // Exact expected firing across both Wave 1B canonical leaders and Wave 3A AUDIT-KI-02
        let canonical_mismatch = intent != ConstructCompartmentIntent::Cytosolic
            && host != ExpressionHost::Auto
            && match leader_idx {
                1 | 2 => host != ExpressionHost::EColi,
                4 => host != ExpressionHost::Mammalian,
                _ => false,
            };
        let is_authoritative_euk = with_pvtax && matches!(taxon_idx, 0 | 1);
        let ki02_trigger = host == ExpressionHost::EColi
            && intent == ConstructCompartmentIntent::Secreted
            && is_authoritative_euk
            && (leader_idx == 3 || sequon_count >= 2);
        let expect_warn = canonical_mismatch || ki02_trigger;
        prop_assert_eq!(
            incompat_count == 1,
            expect_warn,
            "taxon_idx={} with_pvtax={} sequons={} leader={} host={:?} intent={:?}",
            taxon_idx,
            with_pvtax,
            sequon_count,
            leader_idx,
            host,
            intent
        );
    }
}
