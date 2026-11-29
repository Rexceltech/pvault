//! Unit & integration tests for Wave 2 PR 4 (`RW-12`, `RW-14`, `RW-20`):
//! - `INV-PR4-FITNESS-SCOPE-1`: Domain-scoped `construct_fitness` ΔE, glocal parity, internal-gap
//!   chimera abstention, decoupled `scored_span ⊆ mature_span`, exact-frame unscored mutations,
//!   bifurcated rebasing, and non-inflating `for_cropped_span`.
//! - `INV-PR4-TIEBAND-STAB-2`: Tenant-isolated bounded shallow-cluster near-exact stabilization.
//! - `INV-PR4-DOMAIN-ATTR-3` & `INV-PR4-DOMAIN-ARCH-SSOT-4`: Cross-domain `DomainAttributionDto`
//!   stamping and diagnostic prose surfacing.
//! - `INV-PR4-COHERENCE-5`: Pure zero-I/O coherence Rules 23 & 24.

use crate::chain_eval::frames::{CargoToExpressedFrame, ExpressedPolypeptide};
use crate::chain_eval::{
    CladeEvalOutcome, FitnessEvalOutcome, FitnessScopeCandidate, ReferenceAnchor,
    aligned_intervals_from_cols, collect_unscored_out_of_domain_positions,
    compute_aligned_span_and_unaudited_segments, compute_mature_scored_span_and_count,
    resolve_fitness_scope,
};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::diagnostics::surface_and_evolution::format_top_violation_detail;
use crate::dto::{
    ConstructAuditQuery, ConstructColumnViolationDto, ConstructDefectKind, DomainAttributionDto,
};
use crate::{AuditSvc, ConstructAuditReportDto};
use pvault_core::biophysics::{
    BuiltInFusionTagHit, BuiltInFusionTagKind, CleavageEvalOptions, ConstructCompartmentIntent,
    ExpressionHost, FusionTagTerminus, evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::epistasis::{
    ConstructFitnessSummary, FitnessScope, GLOCAL_MIN_DOMAIN_LEN, MutationalEffectClass,
};
use pvault_core::types::{
    CentroidCol0, CentroidCol1, ClusterId, ConstructPos1, ConstructSpan1, Residue, TopologyMode,
};
use pvault_query::reader::{VaultReader, ViolationSeverityTier};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use roaring::RoaringBitmap;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid residue"))
        .collect()
}

fn cpos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("nonzero pos")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid span")
}

/// 66-aa well-folded hydrophobic/amphipathic globular core sequence (non-IDR, non-TM, non-SP).
const GLOBULAR_CORE_A: &str = "EKTAYIAKQHVALKQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKAL";
/// Second distinct 66-aa globular core sequence (different composition/syncmers from A).
const GLOBULAR_CORE_B: &str = "DPRWNFYHTCVMKLQAEIRSDYGNPTWLFKQVHEMRACIDNYKTPVWSFQELRHGADCKMNPQVYI";
/// 55-aa low-complexity glycine/serine/proline/glutamine IDR tail (`is_flank_idr_or_sp_tm_overhang`).
const IDR_TAIL_55: &str = "GSGSGSQGPGSGSQGPGSGSGSQGPGSGSQGPGSGSGSQGPGSGSQGPGSGSGSQ";

fn build_vault_from_stockholm(sto: &str, name: &str) -> VaultService<LocalMmapStorage> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(name);
    let mut w = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| w.add_cluster(c)).expect("parse sto");
    w.finish(&path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&path).expect("open mmap")).expect("open reader"),
    );
    VaultService::new(reader)
}

#[test]
fn rw12_resolve_fitness_scope_enforces_glocal_floor_unaudited_and_multidomain_guards() {
    // 1. WholeCargo >= 75.0%
    let whole = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct: 75.0,
        mature_aligned_cols: 40,
        scored_span: Some(cspan(1, 40)),
        unaudited_segments: &[],
        has_well_covered_annotated_domain: false,
        excluded_globular_domain: true,
        has_sub_glocal_fitness_window: true,
    });
    assert_eq!(whole, Some(FitnessScope::WholeCargo));

    // 2. DomainScoped >= 50.0% with >= 50 aa aligned & empty unaudited
    let dom_50 = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct: 60.84,
        mature_aligned_cols: usize::from(GLOCAL_MIN_DOMAIN_LEN),
        scored_span: Some(cspan(51, 100)),
        unaudited_segments: &[],
        has_well_covered_annotated_domain: false,
        excluded_globular_domain: false,
        has_sub_glocal_fitness_window: false,
    });
    assert_eq!(
        dom_50,
        Some(FitnessScope::DomainScoped {
            scored_span: cspan(51, 100),
            cargo_coverage_pct: 60.8,
        })
    );

    // 3. Sub-50 aa (49 aa) strictly abstains (`GLOCAL_MIN_DOMAIN_LEN` parity)
    let sub_glocal = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct: 62.0,
        mature_aligned_cols: 49,
        scored_span: Some(cspan(20, 68)),
        unaudited_segments: &[],
        has_well_covered_annotated_domain: true,
        excluded_globular_domain: false,
        has_sub_glocal_fitness_window: false,
    });
    assert_eq!(sub_glocal, None);

    // 4. Annotated `.pdom` pathway admits 40.0..50.0% ONLY when well-covered
    let unannotated_44 = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct: 44.4,
        mature_aligned_cols: 60,
        scored_span: Some(cspan(1, 60)),
        unaudited_segments: &[],
        has_well_covered_annotated_domain: false,
        excluded_globular_domain: false,
        has_sub_glocal_fitness_window: false,
    });
    assert_eq!(unannotated_44, None);

    let annotated_44 = resolve_fitness_scope(&FitnessScopeCandidate {
        aligned_cov_pct: 44.4,
        mature_aligned_cols: 60,
        scored_span: Some(cspan(1, 60)),
        unaudited_segments: &[],
        has_well_covered_annotated_domain: true,
        excluded_globular_domain: false,
        has_sub_glocal_fitness_window: false,
    });
    assert_eq!(
        annotated_44,
        Some(FitnessScope::DomainScoped {
            scored_span: cspan(1, 60),
            cargo_coverage_pct: 44.4,
        })
    );

    // 5. Non-empty unaudited_segments, excluded globular domain, or sub-glocal window fail closed
    assert_eq!(
        resolve_fitness_scope(&FitnessScopeCandidate {
            aligned_cov_pct: 60.0,
            mature_aligned_cols: 60,
            scored_span: Some(cspan(61, 120)),
            unaudited_segments: &[cspan(1, 60)],
            has_well_covered_annotated_domain: true,
            excluded_globular_domain: false,
            has_sub_glocal_fitness_window: false,
        }),
        None
    );
    assert_eq!(
        resolve_fitness_scope(&FitnessScopeCandidate {
            aligned_cov_pct: 55.0,
            mature_aligned_cols: 60,
            scored_span: Some(cspan(1, 60)),
            unaudited_segments: &[],
            has_well_covered_annotated_domain: true,
            excluded_globular_domain: true,
            has_sub_glocal_fitness_window: false,
        }),
        None
    );
    assert_eq!(
        resolve_fitness_scope(&FitnessScopeCandidate {
            aligned_cov_pct: 55.0,
            mature_aligned_cols: 60,
            scored_span: Some(cspan(1, 120)),
            unaudited_segments: &[],
            has_well_covered_annotated_domain: true,
            excluded_globular_domain: false,
            has_sub_glocal_fitness_window: true,
        }),
        None
    );
}

#[test]
fn rw12_internal_gap_chimera_splits_covered_intervals_while_tolerating_short_loop_and_idr() {
    // 3-domain chimera: [66-aa Core A] + [66-aa unaligned globular Core B] + [66-aa Core A]
    let chimera_seq = parse_res(&format!(
        "{GLOBULAR_CORE_A}{GLOBULAR_CORE_B}{GLOBULAR_CORE_A}"
    ));
    let mut cols: Vec<Option<CentroidCol0>> = Vec::with_capacity(chimera_seq.len());
    for i in 0..66 {
        cols.push(Some(
            CentroidCol0::new(u16::try_from(i).expect("u16")).expect("col0"),
        ));
    }
    cols.extend(std::iter::repeat_n(None, 66));
    for i in 0..66 {
        cols.push(Some(
            CentroidCol0::new(u16::try_from(66 + i).expect("u16")).expect("col0"),
        ));
    }
    let intervals = aligned_intervals_from_cols(Some(&cols), 0, 45);
    assert_eq!(intervals, vec![(0, 66), (132, 198)]);
    let (aligned_span, unaudited) =
        compute_aligned_span_and_unaudited_segments(&chimera_seq, Some((0, 198)), &intervals);
    assert_eq!(aligned_span, Some(cspan(1, 198)));
    assert_eq!(
        unaudited,
        vec![cspan(67, 132)],
        "66-aa internal unaligned globular insertion must populate unaudited_segments"
    );

    // Equivalent construct with 55-aa internal IDR linker filters out IDR -> empty unaudited!
    let idr_linked = parse_res(&format!("{GLOBULAR_CORE_A}{IDR_TAIL_55}{GLOBULAR_CORE_A}"));
    let mut idr_cols: Vec<Option<CentroidCol0>> = Vec::with_capacity(idr_linked.len());
    for i in 0..66 {
        idr_cols.push(Some(
            CentroidCol0::new(u16::try_from(i).expect("u16")).expect("col0"),
        ));
    }
    idr_cols.extend(std::iter::repeat_n(None, 55));
    for i in 0..66 {
        idr_cols.push(Some(
            CentroidCol0::new(u16::try_from(66 + i).expect("u16")).expect("col0"),
        ));
    }
    let idr_intervals = aligned_intervals_from_cols(Some(&idr_cols), 0, 45);
    let (_, idr_unaudited) = compute_aligned_span_and_unaudited_segments(
        &idr_linked,
        Some((0, idr_linked.len())),
        &idr_intervals,
    );
    assert!(
        idr_unaudited.is_empty(),
        "55-aa internal IDR linker must not populate unaudited_segments: {idr_unaudited:?}"
    );

    // Short internal unaligned loop (44 aa < 45 aa) is NOT split into unaudited_segments
    let loop44 = &GLOBULAR_CORE_B[..44];
    let short_loop = parse_res(&format!("{GLOBULAR_CORE_A}{loop44}{GLOBULAR_CORE_A}"));
    let mut short_cols: Vec<Option<CentroidCol0>> = Vec::with_capacity(short_loop.len());
    for i in 0..66 {
        short_cols.push(Some(
            CentroidCol0::new(u16::try_from(i).expect("u16")).expect("col0"),
        ));
    }
    short_cols.extend(std::iter::repeat_n(None, 44));
    for i in 0..66 {
        short_cols.push(Some(
            CentroidCol0::new(u16::try_from(66 + i).expect("u16")).expect("col0"),
        ));
    }
    let short_intervals = aligned_intervals_from_cols(Some(&short_cols), 0, 45);
    assert_eq!(short_intervals, vec![(0, short_loop.len())]);
}

#[test]
fn rw12_secreted_precursor_scored_span_decoupled_from_sp_and_crop_non_inflating() {
    // Secreted precursor: 21-aa SP (1..=21) + 65-aa mature domain (22..=86) + 55-aa C-IDR (87..=141)
    // Precursor centroid aligns SP + domain (1..=86); mature_bounds = (21, 141).
    let mut cols: Vec<Option<CentroidCol0>> = Vec::with_capacity(141);
    for i in 0..86 {
        cols.push(Some(
            CentroidCol0::new(u16::try_from(i).expect("u16")).expect("col0"),
        ));
    }
    cols.extend(std::iter::repeat_n(None, 55));

    let (mat_cols, scored_span) = compute_mature_scored_span_and_count(Some(&cols), 0, (21, 141));
    assert_eq!(mat_cols, 65);
    assert_eq!(
        scored_span,
        Some(cspan(22, 86)),
        "scored_span must exclude cleaved SP (1..=21) so scored_span ⊆ mature_span"
    );

    // Stripping SP + C-IDR via `for_cropped_span(22..=86)` yields zero double-subtraction and
    // promotes cleanly to WholeCargo (65/65 = 100.0%).
    let summary = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_total: -2.5,
        effect_class: Some(MutationalEffectClass::Destabilizing),
        fitness_scope: Some(FitnessScope::DomainScoped {
            scored_span: cspan(22, 86),
            cargo_coverage_pct: 54.2,
        }),
        unscored_out_of_domain_positions: vec![cpos(120)],
        ..ConstructFitnessSummary::default()
    };
    let scored = FitnessEvalOutcome::scored_with_aligned_cols(
        summary.clone(),
        ReferenceAnchor::ExplicitClusterCentroid { centroid_acc: None },
        65,
    );
    let cropped_clean = scored.for_cropped_span(cspan(22, 86));
    let cropped_sum = cropped_clean
        .scored()
        .expect("SP-stripped crop must remain scored without SP double-subtraction");
    assert_eq!(cropped_sum.fitness_scope, Some(FitnessScope::WholeCargo));
    assert!(
        cropped_sum.unscored_out_of_domain_positions.is_empty(),
        "excised pos 120 must be dropped from cropped unscored positions"
    );

    // If an unscored position survives inside `rec_span`, keep `DomainScoped` (never drop it)
    let cropped_with_unscored = scored.for_cropped_span(cspan(22, 125));
    let kept = cropped_with_unscored
        .scored()
        .expect("wider crop remains scored");
    assert_eq!(
        kept.unscored_out_of_domain_positions,
        vec![cpos(120)],
        "in-crop unscored pos 120 must be retained"
    );
    assert!(matches!(
        kept.fitness_scope,
        Some(FitnessScope::DomainScoped {
            scored_span,
            ..
        }) if scored_span == cspan(22, 86)
    ));

    // Empty intersection and sub-50 aa intersection fail closed to NotApplicable
    assert_eq!(
        scored.for_cropped_span(cspan(90, 141)),
        FitnessEvalOutcome::NotApplicable
    );
    assert_eq!(
        scored.for_cropped_span(cspan(22, 65)),
        FitnessEvalOutcome::NotApplicable
    );
}

#[test]
fn rw12_small_tag_mat_s0_offset_and_bifurcated_fusion_rebasing() {
    // Construct with small N-terminal His6-TEV tag (16 aa): mat_s0 = 16, mature = 17..=137
    let parent_mature = format!("{IDR_TAIL_55}{GLOBULAR_CORE_A}");
    let mut mut_mature_bytes = parent_mature.as_bytes().to_vec();
    mut_mature_bytes[4] = b'W'; // 0-based mature idx 4 -> eval pos1 = 16 + 4 + 1 = 21
    let mut_mature_str = String::from_utf8(mut_mature_bytes).expect("utf8");
    let full_tagged = parse_res(&format!("MGHHHHHHENLYFQGS{mut_mature_str}"));
    let parent_res = parse_res(&parent_mature);

    let expressed = ExpressedPolypeptide::new(pvault_core::types::PolypeptideSlice::full_length(
        &full_tagged,
    ));
    let cp = evaluate_cleavage_and_mature_profile_with_options(
        expressed.as_slice(),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions::default(),
    );
    let target_core =
        crate::chain_eval::frames::TargetCoreView::from_cleavage_profile(expressed, &cp)
            .expect("target core view after His6-TEV");
    let mat_s0 = usize::from(target_core.target_core_span().start_1based() - 1);
    assert!(mat_s0 >= 14, "expected small N-tag offset, got {mat_s0}");
    let prefix_len = "MGHHHHHHENLYFQGS".len();
    let scored_start1 = u16::try_from(prefix_len + 55 + 1).expect("u16");
    let scored_end1 = u16::try_from(prefix_len + 55 + 66).expect("u16");
    let scored_span = cspan(scored_start1, scored_end1);
    let unscored = collect_unscored_out_of_domain_positions(target_core, &parent_res, scored_span);
    // `mut_mature_bytes[4]` sits at 0-based `prefix_len + 4` -> 1-based `prefix_len + 5 == 21`
    let expected_pos1 = u16::try_from(prefix_len + 5).expect("u16");
    assert_eq!(
        unscored,
        vec![cpos(expected_pos1)],
        "out-of-domain mutation must include mat_s0 offset and stay strictly outside scored_span"
    );

    // Bifurcated built-in fusion rebasing (`frame.offset0 = 100`)
    let fusion_hit = BuiltInFusionTagHit {
        kind: BuiltInFusionTagKind::Sumo,
        tag_label: "SUMO",
        protease_label: "Ulp1",
        terminus: FusionTagTerminus::NTerm,
        tag_span_1based: cspan(1, 100),
        scissile_cut_0based: 100,
        motif_recognition_end_0based: 100,
        cargo_span_1based: cspan(101, 221),
        identity_pct: 99,
    };
    let frame = CargoToExpressedFrame::from_fusion(Some(fusion_hit), 221);
    let mut stage2 = crate::chain_eval::ChainHomologyStage2 {
        clade_outcome: CladeEvalOutcome::Audited {
            violations: Vec::new(),
            cluster_homologs: 20,
            aligned_homologs: 20,
            neff: 12.0,
            aligned_pct_id: 99.0,
            aligned_span: Some(cspan(56, 121)),
            unaudited_segments: Vec::new(),
        },
        fitness_outcome: FitnessEvalOutcome::scored_with_aligned_cols(
            ConstructFitnessSummary {
                fitness_scope: Some(FitnessScope::DomainScoped {
                    scored_span: cspan(56, 121),
                    cargo_coverage_pct: 54.5,
                }),
                unscored_out_of_domain_positions: vec![cpos(5)],
                ..ConstructFitnessSummary::default()
            },
            ReferenceAnchor::ExplicitClusterCentroid { centroid_acc: None },
            66,
        ),
        ..Default::default()
    };
    let mut stage3 = crate::chain_eval::ChainStructureStage3::default();
    frame.rebase_stage2_and_stage3(&mut stage2, &mut stage3);
    let rebased = stage2.fitness_outcome.scored().expect("rebased fitness");
    assert_eq!(
        rebased.fitness_scope,
        Some(FitnessScope::DomainScoped {
            scored_span: cspan(156, 221),
            cargo_coverage_pct: 54.5,
        })
    );
    assert_eq!(rebased.unscored_out_of_domain_positions, vec![cpos(105)]);
}

fn build_rw14_shallow_vs_deep_fixture() -> (String, String, VaultService<LocalMmapStorage>) {
    // Deep cluster (20 members) has divergent centroid + reviewed exact WT member `UniRef100_P04637`.
    // Shallow cluster (3 members) has a centroid 2 aa away from the 1-aa mutant, so SW scores the
    // shallow cluster higher than the deep cluster's divergent centroid.
    let wt_full = format!("{IDR_TAIL_55}{GLOBULAR_CORE_A}");
    let mut mut_bytes = wt_full.as_bytes().to_vec();
    mut_bytes[65] = b'P';
    let mut_full = String::from_utf8(mut_bytes).expect("utf8");

    let mut shallow_cent = wt_full.as_bytes().to_vec();
    shallow_cent[65] = b'P';
    shallow_cent[70] = b'D';
    shallow_cent[75] = b'K';
    let shallow_cent_str = String::from_utf8(shallow_cent).expect("utf8");

    let mut deep_cent = GLOBULAR_CORE_A.as_bytes().to_vec();
    for &idx in &[1usize, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44] {
        deep_cent[idx] = if deep_cent[idx] == b'A' { b'G' } else { b'A' };
    }
    let deep_cent_str = String::from_utf8(deep_cent).expect("utf8");

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID ShallowFam\n");
    let _ = writeln!(sto, "UniRef100_A0A1234567 {shallow_cent_str}");
    for i in 1..3 {
        let mut mem = shallow_cent_str.as_bytes().to_vec();
        mem[80 + i] = b'Q';
        let _ = writeln!(
            sto,
            "UniRef100_SHAL{i} {}",
            String::from_utf8(mem).expect("utf8")
        );
    }
    let gap55 = "-".repeat(IDR_TAIL_55.len());
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID DeepP53Fam\n");
    let _ = writeln!(sto, "UniRef100_A0A9999999 {gap55}{deep_cent_str}");
    let _ = writeln!(sto, "UniRef100_P04637 {wt_full}");
    for i in 2..20 {
        let mut mem = deep_cent_str.as_bytes().to_vec();
        mem[i % 60] = b'T';
        let _ = writeln!(
            sto,
            "UniRef100_DEEP{i:02} {gap55}{}",
            String::from_utf8(mem).expect("utf8")
        );
    }
    sto.push_str("//\n");

    let svc = build_vault_from_stockholm(&sto, "rw14_stab.pvault");
    (wt_full, mut_full, svc)
}

#[test]
fn rw14_shallow_cluster_near_exact_stabilization_and_tenant_isolation() {
    let (wt_full, mut_full, svc) = build_rw14_shallow_vs_deep_fixture();
    let audit = AuditSvc(&svc);

    let wt_fasta = format!(">P53_WT\n{wt_full}\n");
    let mut_fasta = format!(">P53_MUT\n{mut_full}\n");

    let mut wt_q = ConstructAuditQuery::new(&wt_fasta);
    wt_q.intent = ConstructCompartmentIntent::Cytosolic;
    wt_q.host = ExpressionHost::Auto;
    wt_q.vault_name = Some("uniref30_2601");
    let wt_rep = audit.audit_construct(&wt_q).expect("wt audit");

    let mut mut_q = ConstructAuditQuery::new(&mut_fasta);
    mut_q.intent = ConstructCompartmentIntent::Cytosolic;
    mut_q.host = ExpressionHost::Auto;
    mut_q.vault_name = Some("uniref30_2601");
    let mut_rep = audit.audit_construct(&mut_q).expect("mut audit");

    assert_eq!(
        wt_rep.chains[0].cluster_id, mut_rep.chains[0].cluster_id,
        "RW-14: 1-aa mutant must stabilize onto the exact same deep cluster as WT"
    );
    assert_eq!(
        wt_rep.chains[0].family_name.as_deref(),
        Some("DeepP53Fam"),
        "expected DeepP53Fam, got {:?}",
        wt_rep.chains[0].family_name
    );

    // Also verify RW-12 on the IDR-flanked WT (~54.5% cov, >= 50 aa aligned, empty unaudited):
    // WT gets DomainScoped NearlyNeutral (ΔE = 0.0, 0% WT FPR)!
    let wt_fit = wt_rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("RW-12: IDR-flanked WT with ~54.5% cov must receive DomainScoped fitness");
    assert!(matches!(
        wt_fit.fitness_scope,
        Some(FitnessScope::DomainScoped { .. })
    ));
    assert_eq!(
        wt_fit.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(wt_fit.delta_e_total, 0.0);
    assert!(wt_fit.unscored_out_of_domain_positions.is_empty());
    assert!(
        check_report_coherence(&wt_rep).is_empty(),
        "coherence failed on WT DomainScoped: {:?}",
        check_report_coherence(&wt_rep)
    );

    // Tenant isolation: include EVERY sequence in the vault EXCEPT `UniRef100_P04637` so
    // `DeepP53Fam` still matches via its centroid, while the excluded near-exact member is hidden.
    let mut tenant_bm = RoaringBitmap::new();
    let mut excluded_found = false;
    for raw_sid in 0u32..64u32 {
        let Some(sid) = pvault_core::types::SeqId::new(raw_sid) else {
            continue;
        };
        let Ok(acc) = svc.reader().metadata().get_accession(sid) else {
            continue;
        };
        if acc == "UniRef100_P04637" {
            excluded_found = true;
        } else {
            tenant_bm.insert(raw_sid);
        }
    }
    assert!(
        excluded_found,
        "expected UniRef100_P04637 in synthetic vault"
    );
    let mut iso_q = ConstructAuditQuery::new(&mut_fasta);
    iso_q.intent = ConstructCompartmentIntent::Cytosolic;
    iso_q.host = ExpressionHost::Auto;
    iso_q.vault_name = Some("uniref30_2601");
    iso_q.candidate_seqs = Some(&tenant_bm);
    let isolated_rep = audit
        .audit_construct(&iso_q)
        .expect("tenant isolated audit");
    assert_eq!(
        isolated_rep.chains[0].family_name.as_deref(),
        Some("ShallowFam"),
        "INV-PSSM-TENANT-FILTER-ISOLATION-6: excluded UniRef100_P04637 must NEVER promote DeepP53Fam"
    );
}

#[test]
fn rw20_multidomain_secondary_violation_stamps_domain_attribution_and_surfaces_prose() {
    // Construct: [66-aa Core A (PF_DOM1, primary)] + [66-aa Core B with 1 ultraconserved mutation (PF_DOM2)]
    // Make PF_DOM1 substantially longer (96 aa) so it decisively wins primary cluster_id, and
    // mutate position 10 in PF_DOM2 (construct pos 106) where all 18 clade members conserve 'C'.
    let dom1 = format!("{GLOBULAR_CORE_A}ELKAQIRWDVHYTFNMPESLKQAVWDIRHT");
    let dom2 = GLOBULAR_CORE_B;
    let mut query_dom2 = dom2.as_bytes().to_vec();
    query_dom2[9] = b'W'; // C10 -> W in DOM2 (query pos = 96 + 10 = 106)
    let expected_sec_pos = u16::try_from(dom1.len() + 10).expect("u16");
    let query_seq = format!("{dom1}{}", String::from_utf8(query_dom2).expect("utf8"));

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID PF_DOM1\n");
    let _ = writeln!(sto, "DOM1_00 {dom1}");
    for i in 1..18 {
        let mut m = dom1.as_bytes().to_vec();
        m[(i * 3) % 60] = b'Q';
        let _ = writeln!(sto, "DOM1_{i:02} {}", String::from_utf8(m).expect("utf8"));
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID PF_DOM2\n");
    let _ = writeln!(sto, "DOM2_00 {dom2}");
    for i in 1..18 {
        let mut m = dom2.as_bytes().to_vec();
        let pos = 20 + (i % 40); // leave index 9 strictly invariant across all 18 rows!
        m[pos] = b'S';
        let _ = writeln!(sto, "DOM2_{i:02} {}", String::from_utf8(m).expect("utf8"));
    }
    sto.push_str("//\n");

    let svc = build_vault_from_stockholm(&sto, "rw20_attr.pvault");
    let fasta = format!(">MULTI_2DOM\n{query_seq}\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.intent = ConstructCompartmentIntent::Cytosolic;
    q.host = ExpressionHost::Auto;
    q.vault_name = Some("pfam_a");
    let rep = AuditSvc(&svc)
        .audit_construct(&q)
        .expect("multidomain audit");

    let ch = &rep.chains[0];
    assert_eq!(ch.family_name.as_deref(), Some("PF_DOM1"));
    let sec_viol = ch
        .violations
        .iter()
        .find(|v| v.query_pos_1based == Some(cpos(expected_sec_pos)))
        .expect("expected secondary-domain violation at pos 106");
    let attr = sec_viol
        .domain_attribution
        .as_ref()
        .expect("RW-20: non-primary domain violation must stamp domain_attribution");
    assert_eq!(attr.label, "PF_DOM2");
    assert_ne!(Some(attr.cluster_id.get()), ch.cluster_id);

    let detail = format_top_violation_detail(sec_viol, 1);
    assert!(
        detail.contains(", domain PF_DOM2"),
        "expected ', domain PF_DOM2' in violation prose: {detail}"
    );
    let any_diag_mentions_dom2 = rep
        .issues
        .iter()
        .any(|d| d.message.contains(", domain PF_DOM2"));
    assert!(
        any_diag_mentions_dom2,
        "expected audit issue prose to surface ', domain PF_DOM2': {:?}",
        rep.issues
    );
    assert!(
        check_report_coherence(&rep).is_empty(),
        "coherence failed on RW-20 report: {:?}",
        check_report_coherence(&rep)
    );
}

#[test]
fn rw20_coherence_rules_23_and_24_detect_every_invalid_scope_and_attribution() {
    let mut chain = crate::diagnostics::test_stub_chain(1, "P53", 393);
    chain.cluster_id = Some(41304);
    let mut rep = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Cytosolic,
        host: ExpressionHost::Auto,
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    };

    // Valid DomainScoped + valid non-primary attribution -> 0 violations
    rep.chains[0].construct_fitness = Some(ConstructFitnessSummary {
        mutated_positions: 3,
        delta_e_indep: -2.4,
        delta_e_total: -2.4,
        effect_class: Some(pvault_core::epistasis::MutationalEffectClass::Destabilizing),
        fitness_scope: Some(FitnessScope::DomainScoped {
            scored_span: cspan(94, 292),
            cargo_coverage_pct: 60.8,
        }),
        unscored_out_of_domain_positions: vec![cpos(36), cpos(350)],
        ..ConstructFitnessSummary::default()
    });
    rep.chains[0].violations.push(ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(2).expect("c1"),
        conserved_residue: "L".to_owned(),
        shannon_entropy_bits: 0.41,
        clade_occupancy: 0.95,
        in_cofactor_contact: false,
        defect_kind: ConstructDefectKind::Substituted,
        query_pos_1based: Some(cpos(36)),
        actual_residue: Some("P".to_owned()),
        severity_tier: ViolationSeverityTier::CladeDivergenceInfo,
        domain_attribution: Some(DomainAttributionDto {
            cluster_id: ClusterId::new(99999).expect("cid"),
            label: "PF18521".to_owned(),
        }),
    });
    assert!(check_report_coherence(&rep).is_empty());

    // Rule 23a: unscored position overlaps scored_span
    rep.chains[0]
        .construct_fitness
        .as_mut()
        .expect("fit")
        .unscored_out_of_domain_positions = vec![cpos(175)];
    assert!(
        check_report_coherence(&rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::FitnessScopeInvalid)
    );

    // Rule 23b: coverage > 100.0 / non-finite / scored_span > seq_len
    rep.chains[0].construct_fitness = Some(ConstructFitnessSummary {
        fitness_scope: Some(FitnessScope::DomainScoped {
            scored_span: cspan(94, 500),
            cargo_coverage_pct: f32::NAN,
        }),
        unscored_out_of_domain_positions: Vec::new(),
        ..ConstructFitnessSummary::default()
    });
    let r23b = check_report_coherence(&rep);
    assert!(
        r23b.iter()
            .filter(|v| v.kind == CoherenceViolationKind::FitnessScopeInvalid)
            .count()
            >= 2
    );

    // Rule 23c: WholeCargo with non-empty unscored positions
    rep.chains[0].construct_fitness = Some(ConstructFitnessSummary {
        fitness_scope: Some(FitnessScope::WholeCargo),
        unscored_out_of_domain_positions: vec![cpos(10)],
        ..ConstructFitnessSummary::default()
    });
    assert!(
        check_report_coherence(&rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::FitnessScopeInvalid)
    );

    // Clear fitness, test Rule 24 violations: empty label, primary cluster_id match, out-of-bounds pos
    rep.chains[0].construct_fitness = None;
    rep.chains[0].violations[0].domain_attribution = Some(DomainAttributionDto {
        cluster_id: ClusterId::new(41304).expect("cid"),
        label: "   ".to_owned(),
    });
    rep.chains[0].violations[0].query_pos_1based = Some(cpos(500));
    let r24 = check_report_coherence(&rep);
    assert_eq!(
        r24.iter()
            .filter(|v| v.kind == CoherenceViolationKind::ViolationDomainAttributionInvalid)
            .count(),
        3,
        "expected all 3 Rule 24 defects (empty label, primary cid match, query_pos > seq_len): {r24:?}"
    );
}
