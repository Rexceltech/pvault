//! Fast unit-level `proptest` suites directly exercising `pvault-core::epistasis` frame alignment,
//! initiator-`Met1` cassette symmetry, partial MSA/3D coverage abstention, `Mpnn3dOnly` unmodeled
//! indels (`indel_3d_sites = None | Some`), `NaN` fail-closed guards, and `<= 128 B` `RM-171`
//! `site` formatting (`INV-AUDIT-STAGE-SSOT-3`, `INV-BATCH-3AXIS-SITE-CTX-1`).

use super::indel_3d::{Indel3dAtomSite, Indel3dContext, IndelSsClass};
use super::mpnn_ensemble::{
    BatchMpnnContext, EpistasisSiteSafetyContext, Mpnn3dOnlyOptions, MpnnEnsembleScale,
    MsaFusionContext, OptionalUnitQ8, SiteFusionReliability,
    evaluate_mpnn_3d_only_batch_with_3d_options, evaluate_mpnn_3d_only_construct_with_options,
};
use super::site_context::{
    BatchVariantStatus, ConstructMutationEvent, MAX_SITE_CTX_BYTES, MAX_SITE_CTX_SITES,
    PerResidue3dSiteTrack, Residue3dSiteEntry, ResidueBurialClass, ResidueDsspClass, Site1dFlags,
    SmallAsciiTag, format_bounded_site_context,
};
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
            mpnn_info_unit: OptionalUnitQ8::NONE,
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
            for v in [row.msa_delta_e, row.delta_e_epistatic, row.mpnn_3d_delta_e]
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
            prop_assert!(row.mpnn_3d_delta_e.is_none(), "{ctx_label}: {row:?}");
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
            prop_assert!(row.mpnn_3d_delta_e.is_none(), "{ctx_label}: {row:?}");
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
enum MpnnAttachMode {
    None,
    PartialOverhang3d,
    PartialWithNanAtCore,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MsaEditKind {
    Identity,
    InteriorSub,
    UncoveredOverhangSub,
    Overhang3dOnlySub,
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
        MsaEditKind::Overhang3dOnlySub => {
            if c_oh >= 5 {
                mutate_at(&base, n_oh + core.len())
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
    mpnn_mode: MpnnAttachMode,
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
    if case.c_oh >= 5
        && case.edit == MsaEditKind::Overhang3dOnlySub
        && case.mpnn_mode != MpnnAttachMode::None
    {
        prop_assert_eq!(
            row.status,
            BatchVariantStatus::Scored,
            "3D-only overhang sub must score: {:?} -> {:?}",
            case,
            row
        );
        prop_assert!(
            row.msa_delta_e.is_none(),
            "3D-only overhang has no MSA delta: {row:?}"
        );
        prop_assert!(
            row.mpnn_3d_delta_e.is_some(),
            "3D-only overhang needs MPNN delta: {row:?}"
        );
    }
    if case.c_oh >= 5
        && case.edit == MsaEditKind::SubPlusOverhangDel
        && case.mpnn_mode != MpnnAttachMode::PartialWithNanAtCore
    {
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
    let (parent_str, core_start_in_parent, parent_dropped_m) =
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

    let total_atoms = c_len + 2;
    let mut ref_to_mpnn_atom = vec![None; parent_res.len()];
    let msa_cols_in_parent = if parent_dropped_m { c_len - 1 } else { c_len };
    for i in 0..msa_cols_in_parent {
        let r = core_start_in_parent + i;
        if r < ref_to_mpnn_atom.len() {
            ref_to_mpnn_atom[r] = Some(if parent_dropped_m { i + 1 } else { i });
        }
    }
    if case.c_oh >= 5 {
        for oh in 0..2usize {
            let r = core_start_in_parent + msa_cols_in_parent + oh;
            if r < ref_to_mpnn_atom.len() {
                ref_to_mpnn_atom[r] = Some(c_len + oh);
            }
        }
    }
    let mut mpnn_ddg = vec![[-1.5_f32; 20]; total_atoms];
    for (i, &aa) in table.centroid_residues.iter().enumerate() {
        if aa.as_usize() < 20 {
            mpnn_ddg[i][aa.as_usize()] = 0.0;
        }
    }
    if case.mpnn_mode == MpnnAttachMode::PartialWithNanAtCore {
        let nan_col = 12 + (case.sub_off % 24);
        mpnn_ddg[nan_col] = [f32::NAN; 20];
    }
    let mpnn_context = (case.mpnn_mode != MpnnAttachMode::None).then_some(BatchMpnnContext {
        col_to_mpnn_atom: &col_to_atom,
        ref_to_mpnn_atom: Some(&ref_to_mpnn_atom),
        ddg_log_odds: &mpnn_ddg,
        scale: MpnnEnsembleScale {
            sigma_msa: 1.0,
            sigma_mpnn: 1.0,
            alpha: 1.0,
            shared_pairs: 100,
            mapped_positions: c_len,
            total_aligned_positions: c_len,
            msa_context: MsaFusionContext::new_sanitized(64.0, 1.0),
            gemme_w_epi: 0.0,
        },
        atom_reliability: None,
        model_label: Some("proptest_mpnn"),
        site_safety: EpistasisSiteSafetyContext::default(),
    });
    let site_track = make_dense_site_track(parent_res.len());

    let res = table
        .evaluate_construct_batch_with_options(
            &[format!("cand:{cand_str}")],
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_res),
                mpnn_context,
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MpnnDdgMode {
    ZeroNeutral,
    Destabilizing,
    NanAtCenter,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MpnnEditKind {
    Identity,
    ModeledSub,
    UnmodeledSub,
    UnmodeledNTermDel,
    UnmodeledLoopDel,
    UnmodeledOverhangIns,
    ModeledInternalIns,
    TerminalIns,
    HybridUnmodeledDelPlusNeutralSub,
    ManySubs,
}

#[derive(Copy, Clone, Debug)]
struct Mpnn3dCase {
    double_met: bool,
    n_unmodeled: usize,
    c_unmodeled: usize,
    loop_hole_len: usize,
    cand_tag: CandTagMode,
    with_indel_3d_sites: bool,
    ddg_mode: MpnnDdgMode,
    edit: MpnnEditKind,
}

fn build_mpnn_edited_cargo(base: &str, case: Mpnn3dCase, modeled_sub_r: usize) -> String {
    let n = base.len();
    let loop_start = 20usize;
    let loop_end = loop_start + case.loop_hole_len;
    match case.edit {
        MpnnEditKind::Identity => base.to_owned(),
        MpnnEditKind::ModeledSub => mutate_at(base, modeled_sub_r),
        MpnnEditKind::UnmodeledSub => {
            if case.c_unmodeled >= 3 {
                mutate_at(base, n - 2)
            } else {
                mutate_at(base, modeled_sub_r)
            }
        }
        MpnnEditKind::UnmodeledNTermDel => {
            if case.n_unmodeled >= 3 {
                base[3..].to_owned()
            } else {
                mutate_at(base, modeled_sub_r)
            }
        }
        MpnnEditKind::UnmodeledLoopDel => {
            if case.loop_hole_len >= 2 {
                format!("{}{}", &base[..loop_start], &base[loop_end..])
            } else {
                mutate_at(base, modeled_sub_r)
            }
        }
        MpnnEditKind::UnmodeledOverhangIns => {
            if case.c_unmodeled >= 5 {
                let split = n - 2;
                format!("{}GGG{}", &base[..split], &base[split..])
            } else {
                mutate_at(base, modeled_sub_r)
            }
        }
        MpnnEditKind::ModeledInternalIns => format!("{}GG{}", &base[..14], &base[14..]),
        MpnnEditKind::TerminalIns => format!("{base}GGG"),
        MpnnEditKind::HybridUnmodeledDelPlusNeutralSub => {
            if case.n_unmodeled >= 3 {
                mutate_at(&base[3..], modeled_sub_r - 3)
            } else {
                mutate_at(base, modeled_sub_r)
            }
        }
        MpnnEditKind::ManySubs => {
            let mut s = base.to_owned();
            for r in [8usize, 10, 12, 14, 16, 18, 28, 30] {
                s = mutate_at(&s, r);
            }
            s
        }
    }
}

fn assert_mpnn_regime_invariants(
    case: Mpnn3dCase,
    cand_row: &ConstructBatchRankEntry,
    edited_cargo: &str,
    ref_res: &[crate::types::Residue],
    ref_to_atom: &[Option<usize>],
    ddg: &[[f32; 20]],
    opts: Mpnn3dOnlyOptions<'_>,
) -> Result<(), TestCaseError> {
    if case.edit == MpnnEditKind::Identity {
        prop_assert_eq!(
            cand_row.status,
            BatchVariantStatus::Scored,
            "{:?} -> {:?}",
            case,
            cand_row
        );
        prop_assert_eq!(cand_row.mutated_sites, 0, "{:?} -> {:?}", case, cand_row);
        prop_assert_eq!(
            cand_row.primary_edit.as_deref(),
            None,
            "{:?} -> {:?}",
            case,
            cand_row
        );
    }
    let pure_unmodeled_del = (case.edit == MpnnEditKind::UnmodeledNTermDel
        && case.n_unmodeled >= 3)
        || (case.edit == MpnnEditKind::UnmodeledLoopDel && case.loop_hole_len >= 2);
    if pure_unmodeled_del {
        prop_assert_eq!(
            cand_row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "pure unmodeled del must abstain: {:?} -> {:?}",
            case,
            cand_row
        );
        let single_res = extract_construct_residues_clean(edited_cargo);
        let single = evaluate_mpnn_3d_only_construct_with_options(
            &single_res,
            ref_res,
            ref_to_atom,
            ddg,
            opts,
            None,
        );
        prop_assert!(
            single.summary.delta_e_total.abs() < 1e-5,
            "single-construct unmodeled del leaked penalty: {:?}",
            single.summary
        );
    }
    if case.edit == MpnnEditKind::UnmodeledOverhangIns && case.c_unmodeled >= 5 {
        prop_assert_eq!(
            cand_row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "unmodeled overhang ins must abstain: {:?} -> {:?}",
            case,
            cand_row
        );
    }
    if case.edit == MpnnEditKind::TerminalIns {
        prop_assert_eq!(
            cand_row.status,
            BatchVariantStatus::UnscoredOutsideCoverage,
            "terminal ins must abstain: {:?} -> {:?}",
            case,
            cand_row
        );
    }
    if case.edit == MpnnEditKind::HybridUnmodeledDelPlusNeutralSub
        && case.n_unmodeled >= 3
        && case.ddg_mode == MpnnDdgMode::ZeroNeutral
    {
        prop_assert_eq!(
            cand_row.status,
            BatchVariantStatus::Scored,
            "{:?}",
            cand_row
        );
        let expected_score = if cand_row.breaks_3d_disulfide {
            super::types::apply_3d_disulfide_break_penalty(0.0)
        } else {
            0.0
        };
        prop_assert!(
            (cand_row.composite_score.expect("score") - expected_score).abs() < 1e-5,
            "unmodeled del leaked into hybrid score (expected {expected_score}): {case:?} -> {cand_row:?}"
        );
        prop_assert!(
            !cand_row
                .primary_edit
                .as_deref()
                .unwrap_or("")
                .starts_with("del"),
            "hybrid primary_edit blamed unscored del: {case:?} -> {cand_row:?}"
        );
        prop_assert_eq!(cand_row.unscored_positions.len(), 3, "{:?}", cand_row);
    }
    Ok(())
}

fn check_mpnn_3d_case(case: Mpnn3dCase) -> Result<(), TestCaseError> {
    let base = if case.double_met {
        &DOUBLE_MET_CORE[..44]
    } else {
        &SINGLE_MET_CORE[..44]
    };
    let ref_res = extract_construct_residues_clean(base);
    let n = ref_res.len();
    let loop_start = 20usize;
    let loop_end = loop_start + case.loop_hole_len;

    let mut ref_to_atom: Vec<Option<usize>> = vec![None; n];
    let mut atom_idx = 0usize;
    for (r, slot) in ref_to_atom.iter_mut().enumerate() {
        let in_n = r < case.n_unmodeled;
        let in_c = r >= n.saturating_sub(case.c_unmodeled);
        let in_loop = r >= loop_start && r < loop_end;
        if !in_n && !in_c && !in_loop {
            *slot = Some(atom_idx);
            atom_idx += 1;
        }
    }

    let modeled_sub_r = 12usize;
    let modeled_sub_atom = ref_to_atom[modeled_sub_r].expect("pos 12 always modeled");
    let fill_ddg = match case.ddg_mode {
        MpnnDdgMode::ZeroNeutral => 0.0_f32,
        MpnnDdgMode::Destabilizing | MpnnDdgMode::NanAtCenter => -1.8_f32,
    };
    let mut ddg = vec![[fill_ddg; 20]; atom_idx];
    for (r, &a_opt) in ref_to_atom.iter().enumerate() {
        if let Some(a) = a_opt
            && ref_res[r].as_usize() < 20
        {
            ddg[a][ref_res[r].as_usize()] = 0.0;
        }
    }
    if case.ddg_mode == MpnnDdgMode::NanAtCenter {
        ddg[modeled_sub_atom] = [f32::NAN; 20];
    }

    let indel_sites = make_indel_3d_sites(atom_idx);
    let site_track = make_dense_site_track(n);
    let opts = Mpnn3dOnlyOptions {
        indel_3d_sites: case.with_indel_3d_sites.then_some(indel_sites.as_slice()),
        site_track: Some(&site_track),
        ..Mpnn3dOnlyOptions::default()
    };

    let edited_cargo = build_mpnn_edited_cargo(base, case, modeled_sub_r);
    let cand_str = if matches!(
        case.edit,
        MpnnEditKind::UnmodeledNTermDel | MpnnEditKind::HybridUnmodeledDelPlusNeutralSub
    ) {
        edited_cargo.clone()
    } else {
        apply_cand_tag(&edited_cargo, 0, case.cand_tag)
    };

    let batch = vec![format!("wt:{base}"), format!("cand:{cand_str}")];
    let res =
        evaluate_mpnn_3d_only_batch_with_3d_options(&ref_res, &ref_to_atom, &ddg, &batch, opts)
            .expect("mpnn 3d batch succeeds");
    for row in &res.entries {
        assert_entry_universal_invariants(row, res.meta.ranking_mode, &format!("{case:?}"))?;
    }
    for pair in res.entries.windows(2) {
        if let (Some(hi), Some(lo)) = (pair[0].composite_score, pair[1].composite_score) {
            prop_assert!(
                hi >= lo,
                "mpnn 3d leaderboard monotonicity violated: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
    }
    let cand_row = res
        .entries
        .iter()
        .find(|e| e.construct_label == "cand")
        .expect("cand row");
    assert_mpnn_regime_invariants(
        case,
        cand_row,
        &edited_cargo,
        &ref_res,
        &ref_to_atom,
        &ddg,
        opts,
    )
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

fn arb_mpnn_attach() -> impl Strategy<Value = MpnnAttachMode> {
    prop_oneof![
        Just(MpnnAttachMode::None),
        Just(MpnnAttachMode::PartialOverhang3d),
        Just(MpnnAttachMode::PartialWithNanAtCore),
    ]
}

fn arb_msa_edit() -> impl Strategy<Value = MsaEditKind> {
    prop_oneof![
        Just(MsaEditKind::Identity),
        Just(MsaEditKind::InteriorSub),
        Just(MsaEditKind::UncoveredOverhangSub),
        Just(MsaEditKind::Overhang3dOnlySub),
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

fn arb_mpnn_ddg_mode() -> impl Strategy<Value = MpnnDdgMode> {
    prop_oneof![
        Just(MpnnDdgMode::ZeroNeutral),
        Just(MpnnDdgMode::Destabilizing),
        Just(MpnnDdgMode::NanAtCenter),
    ]
}

fn arb_mpnn_edit() -> impl Strategy<Value = MpnnEditKind> {
    prop_oneof![
        Just(MpnnEditKind::Identity),
        Just(MpnnEditKind::ModeledSub),
        Just(MpnnEditKind::UnmodeledSub),
        Just(MpnnEditKind::UnmodeledNTermDel),
        Just(MpnnEditKind::UnmodeledLoopDel),
        Just(MpnnEditKind::UnmodeledOverhangIns),
        Just(MpnnEditKind::ModeledInternalIns),
        Just(MpnnEditKind::TerminalIns),
        Just(MpnnEditKind::HybridUnmodeledDelPlusNeutralSub),
        Just(MpnnEditKind::ManySubs),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Fuzzes MSA / MSA+MPNN `ParentAnchored` batch evaluation across N-terminal expression
    /// cassettes (intact Met1 vs replaced Met1 vs pre-cleaved cargo), single/double-Met N-termini,
    /// unaligned overhangs, `indel_3d_context` toggles, partial 3D MPNN coverage + `NaN` injection,
    /// and all sub/del/ins mutation classes.
    #[test]
    fn prop_parent_anchored_tag_overhang_indel_invariants(
        double_met in any::<bool>(),
        n_oh in prop_oneof![Just(0usize), 1usize..=6],
        c_oh in prop_oneof![Just(0usize), 5usize..=6],
        parent_tag in arb_parent_tag(),
        cand_tag in arb_cand_tag(),
        with_indel_3d in any::<bool>(),
        mpnn_mode in arb_mpnn_attach(),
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
            mpnn_mode,
            edit,
            sub_off,
        })?;
    }

    /// Fuzzes orphan `Mpnn3dOnly` batch + single-construct scoring across partial 3D atom masks
    /// (N-/C-terminal unmodeled tails + internal unmodeled loop holes), N-terminal cassettes,
    /// `indel_3d_sites = None | Some`, `ZeroNeutral | Destabilizing | NanAtCenter`, and indels.
    #[test]
    fn prop_mpnn_3d_only_partial_coverage_indel_invariants(
        double_met in any::<bool>(),
        n_unmodeled in prop_oneof![Just(0usize), 3usize..=6],
        c_unmodeled in prop_oneof![Just(0usize), 5usize..=6],
        loop_hole_len in prop_oneof![Just(0usize), 2usize..=4],
        cand_tag in arb_cand_tag(),
        with_indel_3d_sites in any::<bool>(),
        ddg_mode in arb_mpnn_ddg_mode(),
        edit in arb_mpnn_edit(),
    ) {
        check_mpnn_3d_case(Mpnn3dCase {
            double_met,
            n_unmodeled,
            c_unmodeled,
            loop_hole_len,
            cand_tag,
            with_indel_3d_sites,
            ddg_mode,
            edit,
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
