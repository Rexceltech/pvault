//! Fast unit-level `proptest` suites directly exercising `pvault-core::epistasis` frame alignment,
//! initiator-`Met1` cassette symmetry, partial MSA coverage abstention, `NaN` fail-closed guards,
//! and `<= 128 B` `RM-171` `site` formatting (`INV-AUDIT-STAGE-SSOT-3`, `INV-BATCH-3AXIS-SITE-CTX-1`).

use super::indel_3d::{Indel3dAtomSite, Indel3dContext, IndelSsClass};
use super::site_context::{
    BatchVariantStatus, ConstructMutationEvent, MAX_SITE_CTX_BYTES, MAX_SITE_CTX_SITES,
    PerResidue3dSiteTrack, Residue3dSiteEntry, ResidueBurialClass, ResidueDsspClass, Site1dFlags,
    SmallAsciiTag, format_bounded_site_context,
};
use super::site_reliability::{MsaFusionContext, OptionalUnitQ8, SiteFusionReliability};
use super::{
    ApcMiInitMode, BatchEvalOptions, BatchParentPolicy, BatchRankingMode, ColumnEpistasisReport,
    ConstructBatchRankEntry, EpistasisCoordinateFrame, HoistedClusterEpistasisTable,
    HoistedEpistasisBuildInput, NON_GAP_BITMASK_SLOT, SampledRowBitmask,
    extract_construct_residues_clean,
};
use crate::types::{ClusterId, ConstructPos1};
use proptest::prelude::*;
use std::sync::OnceLock;

const HIS6_TEV_TAG: &str = "MGSSHHHHHHSSGENLYFQS";
const HIS6_HRV3C_TAG: &str = "MHHHHHHSSGLEVLFQGP";
const SINGLE_MET_CORE: &str = "MTKVLVAGFLIVSTALGQPNRACDEFGHIKLMNPQRSTVWYAKDEGHIKLNPQRSTVWYA";
const DOUBLE_MET_CORE: &str = "MMKVLVAGFLIVSTALGQPNRACDEFGHIKLMNPQRSTVWYAKDEGHIKLNPQRSTVWYA";
const N_OVERHANG_SRC: &str = "PPPPPP";
const C_OVERHANG_SRC: &str = "QQQQQQ";

static SINGLE_MET_TABLE: OnceLock<HoistedClusterEpistasisTable> = OnceLock::new();
static DOUBLE_MET_TABLE: OnceLock<HoistedClusterEpistasisTable> = OnceLock::new();

fn build_epistasis_fixture_table(centroid_str: &str) -> HoistedClusterEpistasisTable {
    let centroid = extract_construct_residues_clean(centroid_str);
    let cid = ClusterId::new(41).expect("nonzero cluster id");
    let mut masks = vec![[SampledRowBitmask::default(); 21]; centroid.len()];
    for r in 0..128 {
        for (c, &aa) in centroid.iter().enumerate() {
            masks[c][aa.as_usize()].set(r);
            masks[c][NON_GAP_BITMASK_SLOT].set(r);
        }
    }
    let mut dms = vec![[-1.25_f32; 20]; centroid.len()];
    for (c, &aa) in centroid.iter().enumerate() {
        if aa.as_usize() < 20 {
            dms[c][aa.as_usize()] = 0.0;
        }
    }
    let report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 128,
        active_columns: 0,
        coordinate_frame: EpistasisCoordinateFrame::Centroid,
        top_couplings: Vec::new(),
    };
    HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.clone(),
        sampled_rows: 128,
        effective_neff: 64.0,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: vec![false; centroid.len()],
        dominant_residues: centroid,
        epistasis_report: report,
        apc_init: ApcMiInitMode::ComputeIfDeep,
    })
}

fn fixture_table(double_met: bool) -> &'static HoistedClusterEpistasisTable {
    if double_met {
        DOUBLE_MET_TABLE.get_or_init(|| build_epistasis_fixture_table(DOUBLE_MET_CORE))
    } else {
        SINGLE_MET_TABLE.get_or_init(|| build_epistasis_fixture_table(SINGLE_MET_CORE))
    }
}

fn alt_char(ch: u8) -> char {
    match ch {
        b'A' => 'V',
        b'P' => 'S',
        b'Q' => 'E',
        _ => 'A',
    }
}

fn mutate_at(seq: &str, idx0: usize) -> String {
    let mut bytes = seq.as_bytes().to_vec();
    bytes[idx0] = alt_char(bytes[idx0]) as u8;
    String::from_utf8(bytes).expect("valid ascii")
}

fn make_dense_site_track(len: usize) -> PerResidue3dSiteTrack {
    let mut flags = Site1dFlags::EMPTY;
    flags.set(Site1dFlags::DISULFIDE);
    flags.set(Site1dFlags::TM);
    let entry = Residue3dSiteEntry {
        burial: Some(ResidueBurialClass::Core),
        dssp: Some(ResidueDsspClass::Helix),
        cofactor_ccd: SmallAsciiTag::from_ascii_str("HEME1234"),
        cofactor_prefix: crate::epistasis::SiteLigandPrefix::Cofactor,
        interface_partner: SmallAsciiTag::from_ascii_str("PARTNERB"),
        interface_dist_tenths: 42,
        disulfide_partner_pos1: None,
        flags,
    };
    PerResidue3dSiteTrack {
        entries: vec![entry; len],
    }
}

fn make_indel_3d_sites(len: usize) -> Vec<Indel3dAtomSite> {
    (0..len)
        .map(|i| Indel3dAtomSite {
            ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
            chain_seg_id: 0,
            reliability: SiteFusionReliability::NEUTRAL,
            ss_class: IndelSsClass::CoilLoop,
            struct3d_info_unit: OptionalUnitQ8::NONE,
        })
        .collect()
}

fn assert_entry_universal_invariants(
    row: &ConstructBatchRankEntry,
    mode: BatchRankingMode,
    ctx_label: &str,
) -> Result<(), TestCaseError> {
    prop_assert!(
        row.unscored_positions.windows(2).all(|w| w[0] < w[1]),
        "{ctx_label}: unscored_positions not strictly sorted/deduped: {:?}",
        row.unscored_positions
    );
    if let Some(site) = &row.site {
        prop_assert!(
            site.len() <= MAX_SITE_CTX_BYTES && site.is_ascii(),
            "{ctx_label}: site invalid or > {MAX_SITE_CTX_BYTES} B ({}): {site}",
            site.len()
        );
    }
    match row.status {
        BatchVariantStatus::Scored => {
            let cs = row.composite_score;
            prop_assert!(
                cs.is_some_and(f32::is_finite),
                "{ctx_label}: Scored row missing/non-finite composite_score: {row:?}"
            );
            for v in [row.msa_delta_e, row.delta_e_epistatic, row.struct3d_delta_e]
                .into_iter()
                .flatten()
            {
                prop_assert!(v.is_finite(), "{ctx_label}: non-finite axis in {row:?}");
            }
            if mode == BatchRankingMode::ParentAnchored {
                prop_assert!(
                    row.effect_class.is_some(),
                    "{ctx_label}: ParentAnchored Scored row missing effect_class: {row:?}"
                );
            }
            if row.mutated_sites > 0 {
                prop_assert!(
                    row.unscored_positions.len() < usize::from(row.mutated_sites),
                    "{ctx_label}: Scored non-WT row has all mutations unscored: {row:?}"
                );
                prop_assert_ne!(
                    row.primary_edit.as_deref(),
                    Some("WT"),
                    "{}: non-WT row reported primary_edit=WT: {:?}",
                    ctx_label,
                    row
                );
            } else if mode == BatchRankingMode::ParentAnchored {
                prop_assert!(
                    cs.expect("checked").abs() < 1e-5,
                    "{ctx_label}: WT row had non-zero composite_score: {row:?}"
                );
                prop_assert!(
                    row.primary_edit.is_none(),
                    "{ctx_label}: WT row emitted non-None primary_edit: {row:?}"
                );
                prop_assert!(
                    row.unscored_positions.is_empty(),
                    "{ctx_label}: WT row had unscored_positions: {row:?}"
                );
                prop_assert!(
                    row.site.is_none(),
                    "{ctx_label}: WT row emitted site: {row:?}"
                );
            }
        }
        BatchVariantStatus::UnscoredOutsideCoverage => {
            prop_assert!(row.composite_score.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.msa_delta_e.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.delta_e_epistatic.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.struct3d_delta_e.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.effect_class.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.primary_edit.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.site.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(
                row.mutated_sites > 0
                    && !row.unscored_positions.is_empty()
                    && row.unscored_positions.len() <= usize::from(row.mutated_sites),
                "{ctx_label}: invalid unscored accounting: {row:?}"
            );
        }
        BatchVariantStatus::Outlier(_) => {
            prop_assert!(row.composite_score.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.msa_delta_e.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.delta_e_epistatic.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.struct3d_delta_e.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.effect_class.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.primary_edit.is_none(), "{ctx_label}: {row:?}");
            prop_assert!(row.site.is_none(), "{ctx_label}: {row:?}");
        }
    }
    Ok(())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ParentTagMode {
    Untagged,
    TagBeforeIntactMet1,
    TagReplacingMet1,
    PreCleavedCol1,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CandTagMode {
    Untagged,
    TagBeforeIntactMet1,
    TagReplacingMet1,
    AltTagReplacingMet1,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MsaEditKind {
    Identity,
    InteriorSub,
    UncoveredOverhangSub,
    InteriorDel,
    OverhangDel,
    InteriorIns,
    OverhangIns,
    NTermIns,
    CTermIns,
    SubPlusOverhangDel,
    ManySubs,
}

fn build_msa_parent_and_cargo(
    core: &str,
    n_oh: usize,
    c_oh: usize,
    tag_mode: ParentTagMode,
) -> (String, usize, bool) {
    let base_cargo = format!(
        "{}{core}{}",
        &N_OVERHANG_SRC[..n_oh],
        &C_OVERHANG_SRC[..c_oh]
    );
    match tag_mode {
        ParentTagMode::TagBeforeIntactMet1 if n_oh == 0 => (
            format!("{HIS6_TEV_TAG}{base_cargo}"),
            HIS6_TEV_TAG.len(),
            false,
        ),
        ParentTagMode::TagReplacingMet1 if n_oh == 0 => (
            format!("{HIS6_TEV_TAG}{}", &base_cargo[1..]),
            HIS6_TEV_TAG.len(),
            true,
        ),
        ParentTagMode::PreCleavedCol1 if n_oh == 0 => (base_cargo[1..].to_owned(), 0, true),
        _ => (base_cargo, n_oh, false),
    }
}

fn apply_cand_tag(base_cargo: &str, n_oh: usize, cand_tag: CandTagMode) -> String {
    match cand_tag {
        CandTagMode::TagBeforeIntactMet1 if n_oh == 0 => format!("{HIS6_TEV_TAG}{base_cargo}"),
        CandTagMode::TagReplacingMet1 if n_oh == 0 => {
            format!("{HIS6_TEV_TAG}{}", &base_cargo[1..])
        }
        CandTagMode::AltTagReplacingMet1 if n_oh == 0 => {
            format!("{HIS6_HRV3C_TAG}{}", &base_cargo[1..])
        }
        _ => base_cargo.to_owned(),
    }
}

fn build_msa_candidate(
    core: &str,
    n_oh: usize,
    c_oh: usize,
    cand_tag: CandTagMode,
    edit: MsaEditKind,
    sub_off: usize,
) -> String {
    let base = format!(
        "{}{core}{}",
        &N_OVERHANG_SRC[..n_oh],
        &C_OVERHANG_SRC[..c_oh]
    );
    let core_mid = n_oh + 12 + (sub_off % 24);
    let edited_cargo = match edit {
        MsaEditKind::Identity => base,
        MsaEditKind::InteriorSub => mutate_at(&base, core_mid),
        MsaEditKind::UncoveredOverhangSub => {
            if c_oh >= 5 {
                mutate_at(&base, base.len() - 2)
            } else {
                mutate_at(&base, core_mid)
            }
        }
        MsaEditKind::InteriorDel => format!("{}{}", &base[..core_mid], &base[core_mid + 2..]),
        MsaEditKind::OverhangDel => {
            if c_oh >= 5 {
                base[..base.len() - 2].to_owned()
            } else {
                format!("{}{}", &base[..core_mid], &base[core_mid + 1..])
            }
        }
        MsaEditKind::InteriorIns => format!("{}GG{}", &base[..core_mid], &base[core_mid..]),
        MsaEditKind::OverhangIns => {
            if c_oh >= 5 {
                let split = base.len() - 2;
                format!("{}GGG{}", &base[..split], &base[split..])
            } else {
                format!("{}GG{}", &base[..core_mid], &base[core_mid..])
            }
        }
        MsaEditKind::NTermIns => format!("GG{base}"),
        MsaEditKind::CTermIns => format!("{base}GG"),
        MsaEditKind::SubPlusOverhangDel => {
            let subbed = mutate_at(&base, core_mid);
            if c_oh >= 5 {
                subbed[..subbed.len() - 2].to_owned()
            } else {
                subbed
            }
        }
        MsaEditKind::ManySubs => {
            let mut s = base;
            for k in 0..7usize {
                s = mutate_at(&s, n_oh + 8 + k * 6);
            }
            s
        }
    };
    if matches!(edit, MsaEditKind::NTermIns) {
        edited_cargo
    } else {
        apply_cand_tag(&edited_cargo, n_oh, cand_tag)
    }
}

#[derive(Copy, Clone, Debug)]
struct MsaCase {
    double_met: bool,
    n_oh: usize,
    c_oh: usize,
    parent_tag: ParentTagMode,
    cand_tag: CandTagMode,
    with_indel_3d: bool,
    edit: MsaEditKind,
    sub_off: usize,
}

fn assert_msa_regime_invariants(
    case: MsaCase,
    row: &ConstructBatchRankEntry,
) -> Result<(), TestCaseError> {
    if case.edit == MsaEditKind::Identity {
        prop_assert_eq!(
            row.status,
            BatchVariantStatus::Scored,
            "WT: {:?} -> {:?}",
            case,
            row
        );
        prop_assert_eq!(
            row.mutated_sites,
            0,
            "WT mutated_sites: {:?} -> {:?}",
            case,
            row
        );
        prop_assert_eq!(
            row.primary_edit.as_deref(),
            None,
            "WT primary_edit must be None: {:?} -> {:?}",
            case,
            row
        );
    }
    if case.c_oh >= 5
        && matches!(
            case.edit,
            MsaEditKind::UncoveredOverhangSub | MsaEditKind::OverhangDel | MsaEditKind::OverhangIns
        )
    {
        prop_assert_eq!(
            row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "uncovered overhang edit must abstain: {:?} -> {:?}",
            case,
            row
        );
    }
    if matches!(case.edit, MsaEditKind::NTermIns | MsaEditKind::CTermIns) {
        prop_assert_eq!(
            row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "terminal insertion must abstain: {:?} -> {:?}",
            case,
            row
        );
    }
    if case.c_oh >= 5 && case.edit == MsaEditKind::SubPlusOverhangDel {
        prop_assert_eq!(
            row.status,
            BatchVariantStatus::Scored,
            "hybrid must score: {:?}",
            row
        );
        prop_assert!(
            !row.unscored_positions.is_empty(),
            "hybrid must report unmodeled overhang del positions: {row:?}"
        );
    }
    Ok(())
}

fn check_msa_case(case: MsaCase) -> Result<(), TestCaseError> {
    let table = fixture_table(case.double_met);
    let core = if case.double_met {
        DOUBLE_MET_CORE
    } else {
        SINGLE_MET_CORE
    };
    let c_len = core.len();
    let (parent_str, _, _) =
        build_msa_parent_and_cargo(core, case.n_oh, case.c_oh, case.parent_tag);
    let parent_res = extract_construct_residues_clean(&parent_str);
    let cand_str = build_msa_candidate(
        core,
        case.n_oh,
        case.c_oh,
        case.cand_tag,
        case.edit,
        case.sub_off,
    );

    let col_to_atom: Vec<Option<usize>> = (0..c_len).map(Some).collect();
    let indel_sites = make_indel_3d_sites(c_len);
    let indel_3d_context = case.with_indel_3d.then_some(Indel3dContext {
        sites: &indel_sites,
        col_to_atom: &col_to_atom,
        msa_context: MsaFusionContext::new_sanitized(64.0, 0.9),
    });
    let site_track = make_dense_site_track(parent_res.len());

    let res = table
        .evaluate_construct_batch_with_options(
            &[format!("cand:{cand_str}")],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_res),
                indel_3d_context,
                site_track: Some(&site_track),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch eval succeeds");
    let row = &res.entries[0];
    assert_entry_universal_invariants(row, res.meta.ranking_mode, &format!("{case:?}"))?;
    assert_msa_regime_invariants(case, row)
}

fn arb_parent_tag() -> impl Strategy<Value = ParentTagMode> {
    prop_oneof![
        Just(ParentTagMode::Untagged),
        Just(ParentTagMode::TagBeforeIntactMet1),
        Just(ParentTagMode::TagReplacingMet1),
        Just(ParentTagMode::PreCleavedCol1),
    ]
}

fn arb_cand_tag() -> impl Strategy<Value = CandTagMode> {
    prop_oneof![
        Just(CandTagMode::Untagged),
        Just(CandTagMode::TagBeforeIntactMet1),
        Just(CandTagMode::TagReplacingMet1),
        Just(CandTagMode::AltTagReplacingMet1),
    ]
}

fn arb_msa_edit() -> impl Strategy<Value = MsaEditKind> {
    prop_oneof![
        Just(MsaEditKind::Identity),
        Just(MsaEditKind::InteriorSub),
        Just(MsaEditKind::UncoveredOverhangSub),
        Just(MsaEditKind::InteriorDel),
        Just(MsaEditKind::OverhangDel),
        Just(MsaEditKind::InteriorIns),
        Just(MsaEditKind::OverhangIns),
        Just(MsaEditKind::NTermIns),
        Just(MsaEditKind::CTermIns),
        Just(MsaEditKind::SubPlusOverhangDel),
        Just(MsaEditKind::ManySubs),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Fuzzes analytical MSA `ParentAnchored` batch evaluation across N-terminal expression
    /// cassettes (intact Met1 vs replaced Met1 vs pre-cleaved cargo), single/double-Met N-termini,
    /// unaligned overhangs, `indel_3d_context` toggles, and all sub/del/ins mutation classes.
    #[test]
    fn prop_parent_anchored_tag_overhang_indel_invariants(
        double_met in any::<bool>(),
        n_oh in prop_oneof![Just(0usize), 1usize..=6],
        c_oh in prop_oneof![Just(0usize), 5usize..=6],
        parent_tag in arb_parent_tag(),
        cand_tag in arb_cand_tag(),
        with_indel_3d in any::<bool>(),
        edit in arb_msa_edit(),
        sub_off in 0usize..24,
    ) {
        check_msa_case(MsaCase {
            double_met,
            n_oh,
            c_oh,
            parent_tag,
            cand_tag,
            with_indel_3d,
            edit,
            sub_off,
        })?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Fuzzes `format_bounded_site_context` with dense 8-byte CCD/partner tags and 1..=12 mixed
    /// Sub/DelSpan/InsJunction events to prove the hard `MAX_SITE_CTX_BYTES = 128` ceiling and
    /// `;+<rem>` overflow suffix hold unconditionally.
    #[test]
    fn prop_site_context_strict_128b_bound_and_overflow(
        event_specs in prop::collection::vec((0u8..3, 1u16..=70, 1u16..=8), 1..=12),
    ) {
        let track = make_dense_site_track(80);
        let events: Vec<ConstructMutationEvent> = event_specs
            .into_iter()
            .map(|(kind, pos1, span)| match kind {
                0 => ConstructMutationEvent::Sub {
                    pos1: ConstructPos1::new(pos1).expect("nonzero"),
                },
                1 => ConstructMutationEvent::DelSpan {
                    start1: pos1,
                    end1: (pos1 + span).min(80),
                },
                _ => ConstructMutationEvent::InsJunction {
                    after_pos1: pos1,
                    inserted_len: span,
                },
            })
            .collect();
        if let Some(site) = format_bounded_site_context(&track, &events) {
            prop_assert!(
                site.len() <= MAX_SITE_CTX_BYTES,
                "site len {} > {MAX_SITE_CTX_BYTES}: {site}",
                site.len()
            );
            prop_assert!(site.is_ascii(), "non-ASCII site: {site}");
            prop_assert!(!site.ends_with(';'), "trailing semicolon in site: {site}");
            let unique_events = events.len();
            if unique_events > MAX_SITE_CTX_SITES && site.matches(';').count() >= MAX_SITE_CTX_SITES
            {
                prop_assert!(
                    site.contains(";+"),
                    "expected ';+<rem>' overflow suffix for {unique_events} events: {site}"
                );
            }
        }
    }
}
