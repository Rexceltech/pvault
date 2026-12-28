//! Template-Side Excised/Mutated Metal-Coordinating & Catalytic Active-Site Detector
//! (`pvault_audit::chain_eval::excised_active_site`).
//!
//! Enforces `EXCISED_METAL_OR_CATALYTIC_SITE` (Section 4 Item 1, `INV-CMM-1`, `INV-SCI-EXTERNAL-ORACLE-1`):
//! - **Template-Atom DOMAK Domain Scoping**: partitions the matched experimental `.p3d` template's
//!   own globular atoms (`pvault_3d::domak::partition_template_atom_domains`). On single-domain
//!   templates (`domain_count <= 1`), any aligned construct (`>= 1` mapped atom) scopes to that
//!   domain (preserving short globular stubs such as `19-aa CA2 stub` and `CA2 1..98`). On
//!   multi-domain templates (`domain_count >= 2`), domain `d` is scoped iff `aligned_in_d >= 20`
//!   (`MIN_COMPLETENESS_RETAINED_ATOMS`) OR the construct maps `>= 1` residue directly onto the
//!   candidate site's donor/motif atoms (preventing `1..=19 aa` inter-domain linker-bleed false
//!   positives on intact standalone domains).
//! - **Source A (`BioLiP2` `PV3DCOF2` Metal Sites via `INV-CMM-1`)**: delegates both template site
//!   admission (`template_verdict.is_accepted()`) and construct loss detection
//!   (`!construct_verdict.is_accepted()`) directly to `pvault_3d::evaluate_holo_metal_coordination`
//!   over spatially connected `d_{Cβ} <= 10.50 Å` components of template-side vetted biological
//!   metals (`MetalClass::from_code`, `pct_id_1d >= 85%`).
//! - **Source B (3D-Corroborated DOMAK-Scoped Catalytic Motif Excision)**: fires on curated
//!   `MotifCategory::Catalytic` and official PROSITE `"active site"` motifs via the shared
//!   `is_catalytic_or_prosite_active_site_motif` SSOT (`INV-W15B-ACTIVE-SITE-EXCISION-SSOT-1`)
//!   corroborated on the experimental template (`pct_id_1d >= 90%`) when truncation/deletion
//!   completely excises the motif span (`0` mapped atoms) OR partially excises it (`0 < retained
//!   < total`) and abolishes the motif on the construct inside a scoped DOMAK globular domain.

use super::holo_propagate::{
    COMPACT_METAL_SHELL_CB_MAX_SQ, MetalValenceDecision, ModifiedAcidicDirectMetalInput,
    RebasedLigandContactEntry, SameAccessionCofactorCensus, SiteSugarGateCtx, SiteSugarSpatialCtx,
    SugarChainPresence, build_rebased_glycan_tree_sites, build_template_primary_census,
    classify_metal_valence, compute_alkaline_mean_ca_neighbors_10a,
    elect_query_aligned_ref_accession, has_compact_2donor_shell, has_compact_3donor_shell,
    is_atom_in_ref_acc, is_crystallographic_buffer_sugar, is_excluded_site_sugar_3d,
    is_metal_coassist_organic_cofactor, is_soft_ch_or_sec_donor, is_thiolate_or_selenolate,
    passes_chain_local_contact_dist, rebased_chain_ligand_entries,
    resolve_chain_glycan_core_presence, resolve_credited_modified_acidic_atoms,
    sites_spatially_colocalized,
};
use crate::projection::AtomConstructProjection;
use crate::structural_model::DomainResidueMap;
use pvault_3d::domak::{
    Domak3dInput, DomakDsspProvider, MIN_COMPLETENESS_RETAINED_ATOMS, TemplateDomakAtomDomains,
    partition_template_atom_domains,
};
use pvault_3d::math::dist_sq;
use pvault_core::types::{
    CofactorCode, ConstructSpan1, PolypeptideSlice, RawLigandChemistryDesc, Residue,
    SecondaryStructure, StructureSource,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::StructureVaultReader;

/// Minimum experimental template 1D identity (`>= 85%`) for Source A holo metal-site loss checks.
const MIN_EXCISED_METAL_TEMPLATE_ID_PCT: u8 = 85;
/// Minimum experimental template 1D identity (`>= 90%`) for Source B catalytic motif excision checks.
const MIN_EXCISED_CATALYTIC_MOTIF_TEMPLATE_ID_PCT: u8 = 90;

/// Closed 1-byte source provenance for [`ExcisedActiveSiteEntry`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExcisedActiveSiteKind {
    HoloMetalSite = 1,
    CatalyticMotif = 2,
    /// Excised or axial-ligand-ablated organic prosthetic cofactor (heme/porphyrin, FAD/FMN,
    /// PLP, MGD, etc.) (`INV-W12-EXCISION-PROSTHETIC-DONORS-2`).
    HoloProstheticCofactor = 3,
    /// Mutated or truncated direct contact residue of a primary-template catalytic nucleotide/
    /// substrate (`GTP`, `GDP`, `DGP`, `ATP`, `ADP`, `IMP`, `NAD`, `SAM`, `COA`, etc.) or
    /// nucleotide-co-assisted catalytic `MG` (`INV-C6`; emits `LIGAND_CONTACT_DISRUPTED` observation).
    CatalyticLigandContact = 4,
}

const _: () = assert!(core::mem::size_of::<ExcisedActiveSiteKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExcisedActiveSiteKind>>() == 1);

impl ExcisedActiveSiteKind {
    #[inline]
    #[must_use]
    pub(crate) const fn is_hard_excision_conflict(self) -> bool {
        matches!(
            self,
            Self::HoloMetalSite | Self::CatalyticMotif | Self::HoloProstheticCofactor
        )
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_ligand_contact_disruption(self) -> bool {
        matches!(self, Self::CatalyticLigandContact)
    }
}

/// Structured active-site excision/substitution record driving `EXCISED_METAL_OR_CATALYTIC_SITE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExcisedActiveSiteEntry {
    pub(crate) kind: ExcisedActiveSiteKind,
    pub(crate) template_accession: String,
    pub(crate) site_label: String,
    pub(crate) retained_donors: u16,
    pub(crate) total_donors: u16,
    pub(crate) spans: Vec<ConstructSpan1>,
}

impl ExcisedActiveSiteEntry {
    /// Shifts construct-frame spans forward by `offset0` clamped to `max_len` during bifurcated
    /// `CargoToExpressedFrame` rebasing.
    pub(crate) fn rebase_spans(&mut self, offset0: usize, max_len: usize) {
        self.spans.retain_mut(|sp| {
            let s1 = u16::try_from(
                usize::from(sp.start_1based())
                    .saturating_add(offset0)
                    .min(max_len),
            )
            .ok();
            let e1 = u16::try_from(
                usize::from(sp.end_1based())
                    .saturating_add(offset0)
                    .min(max_len),
            )
            .ok();
            if let (Some(s1), Some(e1)) = (s1, e1)
                && let Some(shifted) = ConstructSpan1::from_raw_1based(s1, e1)
            {
                *sp = shifted;
                true
            } else {
                false
            }
        });
    }
}

struct DomakSiteScope {
    part: TemplateDomakAtomDomains,
    aligned_per_dom: Vec<usize>,
    total_aligned: usize,
}

impl DomakSiteScope {
    fn build(p3d: &PrecomputedCluster3d, proj: &AtomConstructProjection) -> Self {
        let active = p3d.active_3d_residues();
        let dssp = || p3d.dssp().states.as_slice();
        let domak_input = Domak3dInput {
            atoms: &p3d.atoms0,
            residues: (active.len() == p3d.atoms0.len()).then_some(active),
            quality: p3d.quality_track(),
            gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
            atom_to_construct: &proj.atom_to_construct,
            construct_len: proj.construct_to_atom.len(),
            construct_residues: None,
        };
        let part = partition_template_atom_domains(&domak_input, DomakDsspProvider::Lazy(&dssp));
        let dom_count = usize::from(part.domain_count.max(1));
        let mut aligned_per_dom = vec![0usize; dom_count];
        let mut total_aligned = 0usize;
        for (a_idx, slot) in proj
            .atom_to_construct
            .iter()
            .take(p3d.atoms0.len())
            .enumerate()
        {
            if slot.is_some() {
                total_aligned += 1;
                if let Some(d) = part.atom_domain.get(a_idx).copied().flatten()
                    && let Some(cnt) = aligned_per_dom.get_mut(usize::from(d))
                {
                    *cnt += 1;
                }
            }
        }
        Self {
            part,
            aligned_per_dom,
            total_aligned,
        }
    }

    fn is_site_scoped(&self, site_atoms: &[u16], proj: &AtomConstructProjection) -> bool {
        if self.total_aligned == 0 || site_atoms.is_empty() {
            return false;
        }
        if self.part.domain_count <= 1 {
            return true;
        }
        for &raw_a in site_atoms {
            let a_idx = usize::from(raw_a);
            if proj.atom_to_construct_usize(a_idx).is_some() {
                return true;
            }
            if let Some(d) = self.part.atom_domain.get(a_idx).copied().flatten()
                && self
                    .aligned_per_dom
                    .get(usize::from(d))
                    .copied()
                    .is_some_and(|cnt| cnt >= MIN_COMPLETENESS_RETAINED_ATOMS)
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` iff at least one atom in `site_atoms` belongs to a DOMAK globular domain
    /// with sufficient construct alignment (`domain_count <= 1` or `aligned_per_dom[d] >= 20`).
    /// Used by Source-B partial catalytic-motif excision so `1..=19 aa` inter-domain linker bleed
    /// cannot falsely scope an adjacent unaligned domain (`INV-W15B-ACTIVE-SITE-EXCISION-SSOT-1`).
    fn is_catalytic_domain_scoped(&self, site_atoms: &[u16]) -> bool {
        if self.total_aligned == 0 || site_atoms.is_empty() {
            return false;
        }
        if self.part.domain_count <= 1 {
            return true;
        }
        site_atoms.iter().any(|&raw_a| {
            self.part
                .atom_domain
                .get(usize::from(raw_a))
                .copied()
                .flatten()
                .and_then(|d| self.aligned_per_dom.get(usize::from(d)).copied())
                .is_some_and(|cnt| cnt >= MIN_COMPLETENESS_RETAINED_ATOMS)
        })
    }
}

/// Splits template atom indices into spatial connected components under template $C_\beta$ distance
/// `d^2 <= max_cb_sq`.
fn split_cb_spatial_components(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    raw_atoms: &[u16],
    max_cb_sq: f32,
) -> Vec<Vec<u16>> {
    let valid: Vec<u16> = raw_atoms
        .iter()
        .copied()
        .filter(|&a| {
            atoms0
                .get(usize::from(a))
                .is_some_and(|at| pvault_3d::math::is_finite_xyz(at.cb))
        })
        .collect();
    let n = valid.len();
    let mut visited = vec![false; n];
    let mut components = Vec::new();
    let mut queue = Vec::new();
    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        queue.clear();
        queue.push(i);
        let mut comp = Vec::new();
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let a_cur = valid[cur];
            comp.push(a_cur);
            let cb_cur = atoms0[usize::from(a_cur)].cb;
            for j in 0..n {
                if visited[j] {
                    continue;
                }
                let sq = dist_sq(cb_cur, atoms0[usize::from(valid[j])].cb);
                if sq.is_finite() && sq <= max_cb_sq {
                    visited[j] = true;
                    queue.push(j);
                }
            }
        }
        comp.sort_unstable();
        comp.dedup();
        components.push(comp);
    }
    components
}

struct MetalSiteComponentEval<'a> {
    p3d: &'a PrecomputedCluster3d,
    template_res: &'a [Residue],
    template_sg_mask: &'a [bool],
    proj: &'a AtomConstructProjection,
    win_slice: &'a [Residue],
    residue_map: Option<&'a DomainResidueMap>,
}

#[derive(Default)]
struct ComponentDonorIndices {
    trans: Vec<usize>,
    fes: Vec<usize>,
    cys: Vec<usize>,
    mn: Vec<usize>,
    alk: Vec<usize>,
}

#[derive(Copy, Clone)]
struct ComponentAtom {
    atom_idx: usize,
    template_res: Residue,
    is_disulfide_cys: bool,
    is_credited_modified_acidic: bool,
}

fn tally_template_cmm_donors(
    tpl_ms: &mut pvault_3d::MetalShellGeometrySummary,
    qry_ms: &mut pvault_3d::MetalShellGeometrySummary,
    atom: ComponentAtom,
    tpl_idx: &mut ComponentDonorIndices,
) {
    use pvault_3d::MetalClass;
    let t_res = atom.template_res;
    let is_ss = atom.is_disulfide_cys;
    let is_mod = atom.is_credited_modified_acidic;
    let a_idx = atom.atom_idx;
    if (MetalClass::TransitionThiolateImidazole.accepts_donor(t_res) && !is_ss) || is_mod {
        tpl_ms.template_transition_donors = tpl_ms.template_transition_donors.saturating_add(1);
        tpl_ms.query_transition_donors = tpl_ms.query_transition_donors.saturating_add(1);
        qry_ms.template_transition_donors = qry_ms.template_transition_donors.saturating_add(1);
        tpl_idx.trans.push(a_idx);
    }
    if MetalClass::IronSulfurCluster.accepts_donor(t_res) && !is_ss {
        tpl_ms.template_fes_donors = tpl_ms.template_fes_donors.saturating_add(1);
        tpl_ms.query_fes_donors = tpl_ms.query_fes_donors.saturating_add(1);
        qry_ms.template_fes_donors = qry_ms.template_fes_donors.saturating_add(1);
        tpl_idx.fes.push(a_idx);
    }
    if is_thiolate_or_selenolate(t_res) && !is_ss {
        tpl_ms.template_cys_donors = tpl_ms.template_cys_donors.saturating_add(1);
        tpl_ms.query_cys_donors = tpl_ms.query_cys_donors.saturating_add(1);
        qry_ms.template_cys_donors = qry_ms.template_cys_donors.saturating_add(1);
        tpl_idx.cys.push(a_idx);
    }
    if is_soft_ch_or_sec_donor(t_res) && !is_ss {
        tpl_ms.template_soft_ch_donors = tpl_ms.template_soft_ch_donors.saturating_add(1);
        tpl_ms.query_soft_ch_donors = tpl_ms.query_soft_ch_donors.saturating_add(1);
        qry_ms.template_soft_ch_donors = qry_ms.template_soft_ch_donors.saturating_add(1);
    }
    if MetalClass::AlkalineEarthHard.accepts_donor(t_res) || is_mod {
        tpl_ms.template_alkaline_donors = tpl_ms.template_alkaline_donors.saturating_add(1);
        tpl_ms.query_alkaline_donors = tpl_ms.query_alkaline_donors.saturating_add(1);
        qry_ms.template_alkaline_donors = qry_ms.template_alkaline_donors.saturating_add(1);
        tpl_idx.alk.push(a_idx);
    }
    if matches!(t_res, Residue::D | Residue::E) || is_mod {
        tpl_ms.template_acidic_de_donors = tpl_ms.template_acidic_de_donors.saturating_add(1);
        tpl_ms.query_acidic_de_donors = tpl_ms.query_acidic_de_donors.saturating_add(1);
        qry_ms.template_acidic_de_donors = qry_ms.template_acidic_de_donors.saturating_add(1);
    }
    if MetalClass::ManganeseRedox.accepts_donor(t_res) || is_mod {
        tpl_ms.template_mn_donors = tpl_ms.template_mn_donors.saturating_add(1);
        tpl_ms.query_mn_donors = tpl_ms.query_mn_donors.saturating_add(1);
        qry_ms.template_mn_donors = qry_ms.template_mn_donors.saturating_add(1);
        tpl_idx.mn.push(a_idx);
    }
    if matches!(t_res, Residue::H | Residue::D | Residue::E) || is_mod {
        tpl_ms.template_mn_strong_donors = tpl_ms.template_mn_strong_donors.saturating_add(1);
        tpl_ms.query_mn_strong_donors = tpl_ms.query_mn_strong_donors.saturating_add(1);
        qry_ms.template_mn_strong_donors = qry_ms.template_mn_strong_donors.saturating_add(1);
    }
}

fn tally_query_cmm_donors(
    qry_ms: &mut pvault_3d::MetalShellGeometrySummary,
    atom: ComponentAtom,
    q_res: Residue,
    qry_idx: &mut ComponentDonorIndices,
) {
    use pvault_3d::MetalClass;
    let t_res = atom.template_res;
    let is_ss = atom.is_disulfide_cys;
    let is_mod = atom.is_credited_modified_acidic;
    let a_idx = atom.atom_idx;
    let std_trans_ok = MetalClass::TransitionThiolateImidazole.accepts_donor(t_res)
        && !is_ss
        && MetalClass::TransitionThiolateImidazole.accepts_donor(q_res);
    let mod_trans_ok =
        is_mod && !MetalClass::TransitionThiolateImidazole.accepts_donor(t_res) && q_res == t_res;
    if std_trans_ok || mod_trans_ok {
        qry_ms.query_transition_donors = qry_ms.query_transition_donors.saturating_add(1);
        qry_idx.trans.push(a_idx);
    }
    if MetalClass::IronSulfurCluster.accepts_donor(t_res)
        && !is_ss
        && MetalClass::IronSulfurCluster.accepts_donor(q_res)
    {
        qry_ms.query_fes_donors = qry_ms.query_fes_donors.saturating_add(1);
        qry_idx.fes.push(a_idx);
    }
    if is_thiolate_or_selenolate(t_res) && !is_ss && is_thiolate_or_selenolate(q_res) {
        qry_ms.query_cys_donors = qry_ms.query_cys_donors.saturating_add(1);
        qry_idx.cys.push(a_idx);
    }
    if is_soft_ch_or_sec_donor(t_res) && !is_ss && is_soft_ch_or_sec_donor(q_res) {
        qry_ms.query_soft_ch_donors = qry_ms.query_soft_ch_donors.saturating_add(1);
    }
    let std_alk_ok = MetalClass::AlkalineEarthHard.accepts_donor(t_res)
        && MetalClass::AlkalineEarthHard.accepts_donor(q_res);
    let mod_alk_ok =
        is_mod && !MetalClass::AlkalineEarthHard.accepts_donor(t_res) && q_res == t_res;
    if std_alk_ok || mod_alk_ok {
        qry_ms.query_alkaline_donors = qry_ms.query_alkaline_donors.saturating_add(1);
        qry_idx.alk.push(a_idx);
    }
    if (matches!(t_res, Residue::D | Residue::E) && matches!(q_res, Residue::D | Residue::E))
        || (is_mod && q_res == t_res)
    {
        qry_ms.query_acidic_de_donors = qry_ms.query_acidic_de_donors.saturating_add(1);
    }
    let std_mn_ok = MetalClass::ManganeseRedox.accepts_donor(t_res)
        && MetalClass::ManganeseRedox.accepts_donor(q_res);
    let mod_mn_ok = is_mod && !MetalClass::ManganeseRedox.accepts_donor(t_res) && q_res == t_res;
    if std_mn_ok || mod_mn_ok {
        qry_ms.query_mn_donors = qry_ms.query_mn_donors.saturating_add(1);
        qry_idx.mn.push(a_idx);
    }
    if (matches!(t_res, Residue::H | Residue::D | Residue::E)
        && matches!(q_res, Residue::H | Residue::D | Residue::E))
        || (is_mod && q_res == t_res)
    {
        qry_ms.query_mn_strong_donors = qry_ms.query_mn_strong_donors.saturating_add(1);
    }
}

#[inline]
fn accepts_donor_for_metal(mc: pvault_3d::MetalClass, res: Residue, is_ss: bool) -> bool {
    use pvault_3d::MetalClass;
    match mc {
        MetalClass::TransitionThiolateImidazole
        | MetalClass::CopperMonoOrDivalent
        | MetalClass::IronSulfurCluster => mc.accepts_donor(res) && !is_ss,
        MetalClass::ManganeseRedox | MetalClass::AlkalineEarthHard => mc.accepts_donor(res),
    }
}

/// Returns `true` iff `res` is a canonical sidechain metal-coordinating donor (`H`, `C`, `U`, `D`,
/// `E`), excluding backbone-only or weak polar contacts (`G`, `A`, `S`, `T`, `N`, `Q`, etc.)
/// (`INV-W10-7`, `INV-PDB-MODIFIED-DONOR-1`).
#[inline]
const fn is_canonical_sidechain_metal_donor(res: Residue) -> bool {
    matches!(
        res,
        Residue::H | Residue::C | Residue::U | Residue::D | Residue::E
    )
}

/// Evaluates whether a `verified_3d` `BioLiP2` holo metal site component suffered active-site loss
/// (`INV-W10-7`): triggers when full CMM coordination fails (`!qry_verdict.is_accepted()`) OR when
/// any canonical sidechain metal donor (`{H, C, D, E}`) is lost (excised or mutated to a non-donor)
/// on a `<= 4`-donor site (e.g., `CA2 H94A` leaving 3/4 donors), while never firing on WT or
/// conservative donor-to-donor swaps (`H <-> C`, `D <-> E`).
#[inline]
pub(crate) const fn is_holo_metal_site_ablated(
    qry_accepted: bool,
    total_donors: u16,
    retained_donors: u16,
    canonical_sidechain_donor_ablated: bool,
) -> bool {
    !qry_accepted
        || (total_donors <= 4
            && canonical_sidechain_donor_ablated
            && retained_donors < total_donors)
}

struct ComponentCmmStats {
    tpl_ms: pvault_3d::MetalShellGeometrySummary,
    qry_ms: pvault_3d::MetalShellGeometrySummary,
    any_donor_changed: bool,
    canonical_sidechain_donor_ablated: bool,
    retained_donors: u16,
    total_donors: u16,
    soft_ch_atoms: Vec<usize>,
    carboxylate_atoms: Vec<usize>,
    soft_ch_retained: u16,
    soft_ch_ablated: bool,
    spans: Vec<ConstructSpan1>,
}

fn finalize_component_cmm_shells(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    mc: pvault_3d::MetalClass,
    tpl_idx: &ComponentDonorIndices,
    qry_idx: &ComponentDonorIndices,
    tpl_ms: &mut pvault_3d::MetalShellGeometrySummary,
    qry_ms: &mut pvault_3d::MetalShellGeometrySummary,
) {
    tpl_ms.compact_shells = pvault_3d::CompactShellFlags::EMPTY
        .with_transition(has_compact_3donor_shell(atoms0, &tpl_idx.trans))
        .with_iron_sulfur(has_compact_3donor_shell(atoms0, &tpl_idx.fes))
        .with_linear_2cys(has_compact_2donor_shell(atoms0, &tpl_idx.cys))
        .with_manganese(has_compact_3donor_shell(atoms0, &tpl_idx.mn))
        .with_alkaline_earth(has_compact_3donor_shell(atoms0, &tpl_idx.alk));
    qry_ms.compact_shells = pvault_3d::CompactShellFlags::EMPTY
        .with_transition(has_compact_3donor_shell(atoms0, &qry_idx.trans))
        .with_iron_sulfur(has_compact_3donor_shell(atoms0, &qry_idx.fes))
        .with_linear_2cys(has_compact_2donor_shell(atoms0, &qry_idx.cys))
        .with_manganese(has_compact_3donor_shell(atoms0, &qry_idx.mn))
        .with_alkaline_earth(has_compact_3donor_shell(atoms0, &qry_idx.alk));
    if mc == pvault_3d::MetalClass::AlkalineEarthHard {
        tpl_ms.alkaline_mean_ca_neighbors_10a =
            compute_alkaline_mean_ca_neighbors_10a(atoms0, &tpl_idx.alk, None);
        qry_ms.alkaline_mean_ca_neighbors_10a =
            compute_alkaline_mean_ca_neighbors_10a(atoms0, &qry_idx.alk, None);
    }
}

fn wire_component_alkaline_carbonyl_donors(
    ctx: &MetalSiteComponentEval<'_>,
    tpl_non_alk: &[usize],
    tpl_idx: &mut ComponentDonorIndices,
    qry_idx: &mut ComponentDonorIndices,
    tpl_ms: &mut pvault_3d::MetalShellGeometrySummary,
    qry_ms: &mut pvault_3d::MetalShellGeometrySummary,
) -> (u16, u16, bool) {
    let mut tpl_carb = Vec::new();
    let tpl_carb_n = pvault_3d::hse::collect_convergent_backbone_carbonyl_donors(
        &ctx.p3d.atoms0,
        tpl_non_alk,
        &tpl_idx.alk,
        &mut tpl_carb,
    );
    let mut any_excised = false;
    let qry_carb_cands: Vec<usize> = tpl_carb
        .iter()
        .copied()
        .filter(|&a_idx| {
            let mapped = ctx.proj.atom_to_construct_usize(a_idx).is_some();
            if !mapped {
                any_excised = true;
            }
            mapped
        })
        .collect();
    let mut qry_carb = Vec::new();
    let qry_carb_n = pvault_3d::hse::collect_convergent_backbone_carbonyl_donors(
        &ctx.p3d.atoms0,
        &qry_carb_cands,
        &qry_idx.alk,
        &mut qry_carb,
    );
    tpl_ms.template_backbone_carbonyl_donors = tpl_carb_n;
    tpl_ms.query_backbone_carbonyl_donors = tpl_carb_n;
    qry_ms.template_backbone_carbonyl_donors = tpl_carb_n;
    qry_ms.query_backbone_carbonyl_donors = qry_carb_n;
    tpl_idx.alk.extend_from_slice(&tpl_carb);
    qry_idx.alk.extend_from_slice(&qry_carb);
    (tpl_carb_n, qry_carb_n, any_excised)
}

fn record_component_atom_against_query(
    ctx: &MetalSiteComponentEval<'_>,
    mc: pvault_3d::MetalClass,
    atom: ComponentAtom,
    stats: &mut ComponentCmmStats,
    qry_idx: &mut ComponentDonorIndices,
) {
    let is_donor = accepts_donor_for_metal(mc, atom.template_res, atom.is_disulfide_cys)
        || atom.is_credited_modified_acidic;
    let is_canonical_donor = atom.is_credited_modified_acidic
        || (is_donor && is_canonical_sidechain_metal_donor(atom.template_res));
    let is_soft_ch = is_soft_ch_or_sec_donor(atom.template_res) && !atom.is_disulfide_cys;
    if let Some(local_q) = ctx.proj.atom_to_construct_usize(atom.atom_idx)
        && let Some(&q_res) = ctx.win_slice.get(local_q)
    {
        if is_donor {
            if q_res != atom.template_res {
                stats.any_donor_changed = true;
                let construct_q = ctx
                    .residue_map
                    .and_then(|m| m.local_to_construct0(local_q))
                    .unwrap_or(local_q);
                if let Ok(p1) = u16::try_from(construct_q.saturating_add(1))
                    && let Some(sp) = ConstructSpan1::from_raw_1based(p1, p1)
                {
                    stats.spans.push(sp);
                }
            }
            let retained = if atom.is_credited_modified_acidic {
                q_res == atom.template_res
            } else {
                accepts_donor_for_metal(mc, q_res, false)
            };
            if retained {
                stats.retained_donors = stats.retained_donors.saturating_add(1);
            } else if is_canonical_donor {
                stats.canonical_sidechain_donor_ablated = true;
            }
        }
        if is_soft_ch {
            if is_soft_ch_or_sec_donor(q_res) {
                stats.soft_ch_retained = stats.soft_ch_retained.saturating_add(1);
            } else {
                stats.soft_ch_ablated = true;
            }
        }
        tally_query_cmm_donors(&mut stats.qry_ms, atom, q_res, qry_idx);
    } else {
        if is_donor {
            stats.any_donor_changed = true;
            if is_canonical_donor {
                stats.canonical_sidechain_donor_ablated = true;
            }
        }
        if is_soft_ch {
            stats.soft_ch_ablated = true;
        }
    }
}

fn build_cmm_summaries_for_component(
    comp: &[u16],
    mc: pvault_3d::MetalClass,
    ctx: &MetalSiteComponentEval<'_>,
    credited_modified_acidic: &[usize],
) -> ComponentCmmStats {
    let mut stats = ComponentCmmStats {
        tpl_ms: pvault_3d::MetalShellGeometrySummary::default(),
        qry_ms: pvault_3d::MetalShellGeometrySummary::default(),
        any_donor_changed: false,
        canonical_sidechain_donor_ablated: false,
        retained_donors: 0,
        total_donors: 0,
        soft_ch_atoms: Vec::new(),
        carboxylate_atoms: Vec::new(),
        soft_ch_retained: 0,
        soft_ch_ablated: false,
        spans: Vec::new(),
    };
    let mut tpl_idx = ComponentDonorIndices::default();
    let mut qry_idx = ComponentDonorIndices::default();
    let mut tpl_non_alk: Vec<usize> = Vec::new();

    for &raw_a in comp {
        let a_idx = usize::from(raw_a);
        let Some(&t_res) = ctx.template_res.get(a_idx) else {
            continue;
        };
        let is_ss =
            t_res == Residue::C && ctx.template_sg_mask.get(a_idx).copied().unwrap_or(false);
        let is_credited_modified_acidic = credited_modified_acidic.binary_search(&a_idx).is_ok();
        let atom = ComponentAtom {
            atom_idx: a_idx,
            template_res: t_res,
            is_disulfide_cys: is_ss,
            is_credited_modified_acidic,
        };
        let is_donor = accepts_donor_for_metal(mc, t_res, is_ss) || is_credited_modified_acidic;
        let is_soft_ch = is_soft_ch_or_sec_donor(t_res) && !is_ss;
        if is_soft_ch {
            stats.soft_ch_atoms.push(a_idx);
        } else if matches!(t_res, Residue::D | Residue::E) {
            stats.carboxylate_atoms.push(a_idx);
        }
        tally_template_cmm_donors(&mut stats.tpl_ms, &mut stats.qry_ms, atom, &mut tpl_idx);
        if mc == pvault_3d::MetalClass::AlkalineEarthHard
            && !pvault_3d::MetalClass::AlkalineEarthHard.accepts_donor(t_res)
            && !is_credited_modified_acidic
        {
            tpl_non_alk.push(a_idx);
        }
        if is_donor {
            stats.total_donors = stats.total_donors.saturating_add(1);
        }
        record_component_atom_against_query(ctx, mc, atom, &mut stats, &mut qry_idx);
    }

    if mc == pvault_3d::MetalClass::AlkalineEarthHard {
        let (tpl_carb_n, qry_carb_n, carb_excised) = wire_component_alkaline_carbonyl_donors(
            ctx,
            &tpl_non_alk,
            &mut tpl_idx,
            &mut qry_idx,
            &mut stats.tpl_ms,
            &mut stats.qry_ms,
        );
        stats.any_donor_changed |= carb_excised;
        stats.total_donors = stats.total_donors.saturating_add(tpl_carb_n);
        stats.retained_donors = stats.retained_donors.saturating_add(qry_carb_n);
    }

    finalize_component_cmm_shells(
        &ctx.p3d.atoms0,
        mc,
        &tpl_idx,
        &qry_idx,
        &mut stats.tpl_ms,
        &mut stats.qry_ms,
    );
    stats
}

struct TemplateLigandBuckets<'a> {
    metals: Vec<RebasedLigandContactEntry<'a>>,
    organics: Vec<Vec<u16>>,
    prosthetics: Vec<RebasedLigandContactEntry<'a>>,
    catalytic_substrates: Vec<RebasedLigandContactEntry<'a>>,
    catalytic_mg: Vec<RebasedLigandContactEntry<'a>>,
}

/// Filters `raw_atoms` to the query-aligned reference accession on chimeric fusion templates
/// (`ref_segments`), matching `holo_propagate.rs` SSOT (`INV-C6`).
fn filter_contacts_to_target_acc(
    p3d: &PrecomputedCluster3d,
    target_acc: Option<&[u8; 16]>,
    raw_atoms: &[u16],
) -> Option<Vec<u16>> {
    let Some(acc) = target_acc else {
        return Some(raw_atoms.to_vec());
    };
    if raw_atoms.is_empty() {
        return None;
    }
    let segs = &p3d.resolved_3d.ref_segments;
    let atoms_len = p3d.atoms0.len();
    let in_seg: Vec<u16> = raw_atoms
        .iter()
        .copied()
        .filter(|&a| is_atom_in_ref_acc(segs, acc, usize::from(a), atoms_len))
        .collect();
    if in_seg.is_empty() || in_seg.len().saturating_mul(2) < raw_atoms.len() {
        None
    } else {
        Some(in_seg)
    }
}

fn push_metal_ligand_bucket<'a>(
    p3d: &'a PrecomputedCluster3d,
    target_acc: Option<&[u8; 16]>,
    lig: &RebasedLigandContactEntry<'a>,
    buckets: &mut TemplateLigandBuckets<'a>,
) {
    let dm_in_acc = target_acc.is_none_or(|acc| {
        lig.direct_metal_contact_positions.iter().all(|&a| {
            is_atom_in_ref_acc(
                &p3d.resolved_3d.ref_segments,
                acc,
                usize::from(a),
                p3d.atoms0.len(),
            )
        })
    });
    let dm_complete = lig.direct_metal_atoms_complete && dm_in_acc;
    if lig.code.as_str() == "MG"
        && let Some(scoped_atoms) =
            filter_contacts_to_target_acc(p3d, target_acc, &lig.contact_positions)
    {
        buckets.catalytic_mg.push(RebasedLigandContactEntry {
            code: lig.code,
            chemistry: lig.chemistry,
            contact_positions: std::borrow::Cow::Owned(scoped_atoms),
            direct_metal_contact_positions: lig.direct_metal_contact_positions.clone(),
            direct_metal_atoms_complete: dm_complete,
        });
    }
    let mut metal_entry = lig.clone();
    metal_entry.direct_metal_atoms_complete = dm_complete;
    buckets.metals.push(metal_entry);
}

fn collect_template_ligand_buckets<'a, S: VaultStorage>(
    p3d_reader: Option<&'a StructureVaultReader<S>>,
    p3d: &'a PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    template_res: &[Residue],
) -> TemplateLigandBuckets<'a> {
    use pvault_core::types::CofactorClass;

    let mut buckets = TemplateLigandBuckets {
        metals: Vec::new(),
        organics: Vec::new(),
        prosthetics: Vec::new(),
        catalytic_substrates: Vec::new(),
        catalytic_mg: Vec::new(),
    };
    let raw_entries = rebased_chain_ligand_entries(p3d_reader, p3d);
    if raw_entries.is_empty() {
        return buckets;
    }
    let target_acc = (!p3d.resolved_3d.ref_segments.is_empty())
        .then(|| {
            elect_query_aligned_ref_accession(&p3d.resolved_3d.ref_segments, proj, p3d.atoms0.len())
        })
        .flatten();
    let canon_gaps = pvault_core::types::canonicalize_polymer_gap_runs(
        p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
        p3d.atoms0.len(),
    );
    let glycan_core_sites =
        build_rebased_glycan_tree_sites(p3d, template_res, &canon_gaps, &raw_entries);
    let glycan_core_presence = p3d_reader.zip(p3d.p3d_chain_id()).map_or_else(
        || {
            if raw_entries
                .iter()
                .any(|e| super::holo_propagate::is_glycan_core_marker(e.code))
            {
                SugarChainPresence::HasGlycanCore
            } else {
                SugarChainPresence::NoGlycanCore
            }
        },
        |(reader, cid)| {
            resolve_chain_glycan_core_presence(
                &reader.index_view().soa_3d(),
                cid.get() as usize,
                target_acc.as_ref(),
            )
        },
    );
    for lig in &raw_entries {
        if !passes_chain_local_contact_dist(lig.chemistry) || lig.contact_positions.is_empty() {
            continue;
        }
        if is_metal_coassist_organic_cofactor(lig.code) {
            buckets.organics.push(lig.contact_positions.to_vec());
        }
        if pvault_3d::MetalClass::from_code(lig.code).is_some() {
            push_metal_ligand_bucket(p3d, target_acc.as_ref(), lig, &mut buckets);
        } else if lig.code.is_polyatomic_prosthetic_cofactor() {
            buckets.prosthetics.push(lig.clone());
        } else if matches!(
            lig.code.classify_cofactor(),
            Some(
                CofactorClass::FoldingEssentialLigand | CofactorClass::ReversibleCatalyticSubstrate
            )
        ) && !is_crystallographic_buffer_sugar(lig.code)
            && !is_excluded_site_sugar_3d(&SiteSugarGateCtx {
                code: lig.code,
                chemistry: lig.chemistry,
                contact_atoms: lig.contact_positions.as_ref(),
                glycan_core_presence,
                spatial: Some(SiteSugarSpatialCtx {
                    atoms0: &p3d.atoms0,
                    template_residues: template_res,
                    canon_gaps: &canon_gaps,
                    glycan_core_sites: &glycan_core_sites,
                    ca_blocks: None,
                }),
            })
            && let Some(scoped_atoms) =
                filter_contacts_to_target_acc(p3d, target_acc.as_ref(), &lig.contact_positions)
            && scoped_atoms.len() >= 2
        {
            buckets
                .catalytic_substrates
                .push(RebasedLigandContactEntry {
                    code: lig.code,
                    chemistry: lig.chemistry,
                    contact_positions: std::borrow::Cow::Owned(scoped_atoms),
                    direct_metal_contact_positions: std::borrow::Cow::Borrowed(&[]),
                    direct_metal_atoms_complete: false,
                });
        }
    }
    buckets
}

struct LazyActiveSiteResources<'a, S: VaultStorage> {
    p3d_reader: Option<&'a StructureVaultReader<S>>,
    p3d: &'a PrecomputedCluster3d,
    template_res: &'a [Residue],
    proj: &'a AtomConstructProjection,
    explicit_parent: Option<&'a [Residue]>,
    scope: std::cell::OnceCell<DomakSiteScope>,
    sg_mask: std::cell::OnceCell<Vec<bool>>,
    census: std::cell::OnceCell<Option<SameAccessionCofactorCensus>>,
    parent_proj: std::cell::OnceCell<Option<AtomConstructProjection>>,
}

impl<'a, S: VaultStorage> LazyActiveSiteResources<'a, S> {
    fn new(
        p3d_reader: Option<&'a StructureVaultReader<S>>,
        p3d: &'a PrecomputedCluster3d,
        template_res: &'a [Residue],
        proj: &'a AtomConstructProjection,
        explicit_parent: Option<&'a [Residue]>,
    ) -> Self {
        Self {
            p3d_reader,
            p3d,
            template_res,
            proj,
            explicit_parent,
            scope: std::cell::OnceCell::new(),
            sg_mask: std::cell::OnceCell::new(),
            census: std::cell::OnceCell::new(),
            parent_proj: std::cell::OnceCell::new(),
        }
    }

    fn qualified_parent_proj(&self) -> Option<(&AtomConstructProjection, &[Residue])> {
        let parent = self.explicit_parent?;
        let opt = self.parent_proj.get_or_init(|| {
            if parent.is_empty() {
                return None;
            }
            let p_proj = AtomConstructProjection::build(self.p3d, parent);
            let p_cov = p_proj.projected_identity_and_coverage(self.template_res, parent, 0);
            (p_cov.aligned_pairs > 0 && p_cov.pct_id_1d >= MIN_EXCISED_METAL_TEMPLATE_ID_PCT)
                .then_some(p_proj)
        });
        opt.as_ref().map(|p| (p, parent))
    }

    fn scope(&self) -> &DomakSiteScope {
        self.scope
            .get_or_init(|| DomakSiteScope::build(self.p3d, self.proj))
    }

    fn sg_mask(&self) -> &[bool] {
        self.sg_mask.get_or_init(|| {
            let chi_frame =
                crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(self.p3d);
            pvault_3d::hse::detect_covalent_sg_disulfide_cys_mask(
                &pvault_3d::HseSapInput {
                    residues: Some(self.template_res),
                    polymer_gap_runs: &self.p3d.resolved_3d.ensemble.state0.gap_runs,
                    chi_frame,
                    authoritative_disulfide_pairs: &self.p3d.resolved_3d.disulfide_pairs,
                    authoritative_interchain_disulfide_positions: &self
                        .p3d
                        .resolved_3d
                        .interchain_disulfide_positions,
                    ..pvault_3d::HseSapInput::new(&self.p3d.atoms0)
                },
                None,
            )
        })
    }

    fn census(&self) -> Option<&SameAccessionCofactorCensus> {
        self.census
            .get_or_init(|| {
                self.p3d_reader
                    .and_then(|r| build_template_primary_census(r, self.p3d, self.proj))
            })
            .as_ref()
    }
}

/// $O(k)$ cheap pre-check returning `true` iff at least one contact atom in `raw_contacts` is
/// unmapped (excised) or substituted relative to `template_res`. Avoids DOMAK, DSSP, SG-disulfide,
/// and 1,000-crystal sibling census overhead on intact WT constructs.
fn any_raw_contact_changed(
    raw_contacts: &[u16],
    proj: &AtomConstructProjection,
    template_res: &[Residue],
    win_slice: &[Residue],
) -> bool {
    raw_contacts.iter().any(|&raw_a| {
        let a_idx = usize::from(raw_a);
        let Some(&t_res) = template_res.get(a_idx) else {
            return false;
        };
        match proj.atom_to_construct_usize(a_idx) {
            None => true,
            Some(q0) => win_slice.get(q0).copied() != Some(t_res),
        }
    })
}

/// Narrowed `(retained_donors, total_donors, canonical_sidechain_donor_ablated)` for a
/// transition-metal component when 3D sidechain geometry (`INV-W12-EXCISION-PROSTHETIC-DONORS-2`)
/// proves every `{D, E}` in the component is a second-shell residue (`> 2.80 Å` from every valid
/// `{C, H}` coordination center); fails closed to full `{C, H, D, E}` counts otherwise.
fn resolve_reported_metal_donor_counts<S: VaultStorage>(
    res: &LazyActiveSiteResources<'_, S>,
    mc: pvault_3d::MetalClass,
    chem: RawLigandChemistryDesc,
    component_count: usize,
    stats: &ComponentCmmStats,
) -> (u16, u16, bool) {
    let full = (
        stats.retained_donors,
        stats.total_donors,
        stats.canonical_sidechain_donor_ablated,
    );
    if !matches!(
        mc,
        pvault_3d::MetalClass::TransitionThiolateImidazole
            | pvault_3d::MetalClass::CopperMonoOrDivalent
    ) || !chem.is_coord_valence_verified()
        || component_count != 1
        || stats.soft_ch_atoms.len() < 3
        || stats.carboxylate_atoms.is_empty()
    {
        return full;
    }
    let chem_donor_count = usize::from(chem.cys_donors) + usize::from(chem.his_asp_glu_donors);
    if chem_donor_count != stats.soft_ch_atoms.len() {
        return full;
    }
    let Some(chi_frame) =
        crate::structural_model::Domain3dModality::trusted_chi_frame_for_template(res.p3d)
    else {
        return full;
    };
    if pvault_3d::verify_soft_ch_first_shell_excludes_carboxylates(
        &res.p3d.atoms0,
        res.template_res,
        chi_frame,
        &stats.soft_ch_atoms,
        &stats.carboxylate_atoms,
    ) {
        let soft_total = u16::try_from(stats.soft_ch_atoms.len()).unwrap_or(u16::MAX);
        (stats.soft_ch_retained, soft_total, stats.soft_ch_ablated)
    } else {
        full
    }
}

fn detect_source_a_excised_metals<S: VaultStorage>(
    res: &LazyActiveSiteResources<'_, S>,
    buckets: &TemplateLigandBuckets<'_>,
    win_slice: &[Residue],
    residue_map: Option<&DomainResidueMap>,
    template_accession: &str,
    out: &mut Vec<ExcisedActiveSiteEntry>,
) {
    if buckets.metals.is_empty() {
        return;
    }
    let has_non_inhibitor_organic = !buckets.organics.is_empty();
    for lig in &buckets.metals {
        let Some(mc) = pvault_3d::MetalClass::from_code(lig.code) else {
            continue;
        };
        if classify_metal_valence(lig.code, lig.chemistry, has_non_inhibitor_organic)
            == MetalValenceDecision::RejectedCrystalSalt
        {
            continue;
        }
        if !any_raw_contact_changed(
            &lig.contact_positions,
            res.proj,
            res.template_res,
            win_slice,
        ) {
            continue;
        }
        if res
            .census()
            .is_some_and(|c| !c.passes_primary_consensus(lig.code))
        {
            continue;
        }
        let scope = res.scope();
        let eval_ctx = MetalSiteComponentEval {
            p3d: res.p3d,
            template_res: res.template_res,
            template_sg_mask: res.sg_mask(),
            proj: res.proj,
            win_slice,
            residue_map,
        };
        let components = split_cb_spatial_components(
            &res.p3d.atoms0,
            &lig.contact_positions,
            COMPACT_METAL_SHELL_CB_MAX_SQ,
        );
        let component_count = components.len();
        let credited_modified =
            resolve_credited_modified_acidic_atoms(&ModifiedAcidicDirectMetalInput {
                code: lig.code,
                chemistry: lig.chemistry,
                direct_metal_atoms: lig.direct_metal_contact_positions.as_ref(),
                direct_metal_atoms_complete: lig.direct_metal_atoms_complete,
                template_residues: res.template_res,
            });
        for comp in &components {
            if !scope.is_site_scoped(comp, res.proj) {
                continue;
            }
            let co_assisted = buckets
                .organics
                .iter()
                .any(|org| sites_spatially_colocalized(&res.p3d.atoms0, comp, org));
            let support = if co_assisted {
                pvault_3d::ClusterOrganicSupport::CoLocalizedValidatedOrganic
            } else {
                pvault_3d::ClusterOrganicSupport::Absent
            };
            let stats = build_cmm_summaries_for_component(comp, mc, &eval_ctx, &credited_modified);
            if !stats.any_donor_changed {
                continue;
            }
            let tpl_verdict =
                pvault_3d::evaluate_holo_metal_coordination(mc, &stats.tpl_ms, support);
            if !tpl_verdict.is_accepted() {
                continue;
            }
            let qry_verdict =
                pvault_3d::evaluate_holo_metal_coordination(mc, &stats.qry_ms, support);
            let (retained_donors, total_donors, canonical_ablated) =
                resolve_reported_metal_donor_counts(
                    res,
                    mc,
                    lig.chemistry,
                    component_count,
                    &stats,
                );
            if is_holo_metal_site_ablated(
                qry_verdict.is_accepted(),
                total_donors,
                retained_donors,
                canonical_ablated,
            ) {
                out.push(ExcisedActiveSiteEntry {
                    kind: ExcisedActiveSiteKind::HoloMetalSite,
                    template_accession: template_accession.to_owned(),
                    site_label: lig.code.as_str().to_owned(),
                    retained_donors,
                    total_donors,
                    spans: stats.spans,
                });
            }
        }
    }
}

/// Minimum template pocket contact count required before Source A2 flags an excised polyatomic
/// organic prosthetic cofactor (`INV-W12-EXCISION-PROSTHETIC-DONORS-2`).
const MIN_PROSTHETIC_POCKET_CONTACTS: usize = 4;
/// Maximum $C_\beta$–$C_\beta$ distance squared (`18.0^2 Å^2`) for grouping contacts of one
/// polyatomic organic prosthetic cofactor (`HEM`, `FAD`, `PLP`, `MGD`, etc.) into a single pocket
/// component without fragmenting across the cofactor ring system.
const PROSTHETIC_POCKET_CB_MAX_SQ: f32 = 18.0 * 18.0;

fn evaluate_prosthetic_component(
    comp: &[u16],
    code: CofactorCode,
    ctx: &MetalSiteComponentEval<'_>,
) -> Option<(u16, u16, Vec<ConstructSpan1>)> {
    let is_heme = code.is_porphyrin_heme();
    let mut total_contacts = 0usize;
    let mut mapped_contacts = 0usize;
    let mut retained_contacts = 0usize;
    let mut template_heme_axials = 0usize;
    let mut query_heme_axials = 0usize;
    let mut spans = Vec::new();

    for &raw_a in comp {
        let a_idx = usize::from(raw_a);
        let Some(&t_res) = ctx.template_res.get(a_idx) else {
            continue;
        };
        total_contacts += 1;
        let is_ss =
            t_res == Residue::C && ctx.template_sg_mask.get(a_idx).copied().unwrap_or(false);
        let is_heme_axial =
            is_heme && pvault_3d::MetalLigandClass::PorphyrinHeme.accepts_donor(t_res) && !is_ss;
        if is_heme_axial {
            template_heme_axials += 1;
        }
        if let Some(local_q) = ctx.proj.atom_to_construct_usize(a_idx)
            && let Some(&q_res) = ctx.win_slice.get(local_q)
        {
            mapped_contacts += 1;
            let axial_preserved =
                !is_heme_axial || pvault_3d::MetalLigandClass::PorphyrinHeme.accepts_donor(q_res);
            if is_heme_axial && axial_preserved {
                query_heme_axials += 1;
            }
            if axial_preserved {
                retained_contacts += 1;
            } else {
                let construct_q = ctx
                    .residue_map
                    .and_then(|m| m.local_to_construct0(local_q))
                    .unwrap_or(local_q);
                if let Ok(p1) = u16::try_from(construct_q.saturating_add(1))
                    && let Some(sp) = ConstructSpan1::from_raw_1based(p1, p1)
                {
                    spans.push(sp);
                }
            }
        }
    }
    if total_contacts < MIN_PROSTHETIC_POCKET_CONTACTS {
        return None;
    }
    let lost_contacts = total_contacts.saturating_sub(mapped_contacts);
    // Strictly mutually exclusive with `holo_propagate::SiteResidueStats::{passes_heme, passes_organic}`:
    // - Heme/porphyrin fires iff ALL axial ligands were lost/mutated OR >50% of pocket contacts
    //   were excised (`lost_contacts * 2 > total_contacts`).
    // - Non-heme polyatomic prosthetics (FAD/FMN/PLP/MGD/etc.) fire iff >50% of pocket contacts
    //   were excised (`lost_contacts * 2 > total_contacts`).
    let excised = if is_heme {
        (template_heme_axials >= 1 && query_heme_axials == 0)
            || lost_contacts.saturating_mul(2) > total_contacts
    } else {
        lost_contacts.saturating_mul(2) > total_contacts
    };
    excised.then(|| {
        (
            u16::try_from(retained_contacts).unwrap_or(u16::MAX),
            u16::try_from(total_contacts).unwrap_or(u16::MAX),
            spans,
        )
    })
}

fn detect_source_a2_excised_prosthetics<S: VaultStorage>(
    res: &LazyActiveSiteResources<'_, S>,
    buckets: &TemplateLigandBuckets<'_>,
    win_slice: &[Residue],
    residue_map: Option<&DomainResidueMap>,
    template_accession: &str,
    out: &mut Vec<ExcisedActiveSiteEntry>,
) {
    if buckets.prosthetics.is_empty() {
        return;
    }
    for lig in &buckets.prosthetics {
        if lig.contact_positions.len() < MIN_PROSTHETIC_POCKET_CONTACTS {
            continue;
        }
        if !any_raw_contact_changed(
            &lig.contact_positions,
            res.proj,
            res.template_res,
            win_slice,
        ) {
            continue;
        }
        if res
            .census()
            .is_some_and(|c| !c.passes_primary_consensus(lig.code))
        {
            continue;
        }
        let scope = res.scope();
        let eval_ctx = MetalSiteComponentEval {
            p3d: res.p3d,
            template_res: res.template_res,
            template_sg_mask: res.sg_mask(),
            proj: res.proj,
            win_slice,
            residue_map,
        };
        for comp in split_cb_spatial_components(
            &res.p3d.atoms0,
            &lig.contact_positions,
            PROSTHETIC_POCKET_CB_MAX_SQ,
        ) {
            if !scope.is_site_scoped(&comp, res.proj) {
                continue;
            }
            if let Some((retained_donors, total_donors, spans)) =
                evaluate_prosthetic_component(&comp, lig.code, &eval_ctx)
            {
                out.push(ExcisedActiveSiteEntry {
                    kind: ExcisedActiveSiteKind::HoloProstheticCofactor,
                    template_accession: template_accession.to_owned(),
                    site_label: lig.code.as_str().to_owned(),
                    retained_donors,
                    total_donors,
                    spans,
                });
            }
        }
    }
}

/// Minimum mean `10 Å` `Cα` neighbor count corroborating a folded 3D catalytic pocket when a
/// catalytic loop motif lacks direct α-helix/β-sheet DSSP assignment (rejects extended solvent-
/// exposed `(G4S)n` linkers whose `mean_ca_10a <= 6`).
const MIN_CATALYTIC_POCKET_CA_NEIGHBORS_10A: f32 = 12.0;

fn is_3d_folded_catalytic_motif(p3d: &PrecomputedCluster3d, motif_atoms: &[u16]) -> bool {
    let motif_indices: Vec<usize> = motif_atoms.iter().map(|&a| usize::from(a)).collect();
    if compute_alkaline_mean_ca_neighbors_10a(&p3d.atoms0, &motif_indices, None)
        >= MIN_CATALYTIC_POCKET_CA_NEIGHBORS_10A
    {
        return true;
    }
    let dssp_states = &p3d.dssp().states;
    motif_atoms.iter().any(|&a| {
        matches!(
            dssp_states.get(usize::from(a)).copied(),
            Some(SecondaryStructure::Helix | SecondaryStructure::Sheet)
        )
    })
}

fn construct_retains_overlapping_catalytic_motif(
    construct_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    motif_id: &str,
    motif_atoms: &[u16],
    proj: &AtomConstructProjection,
) -> bool {
    let mut mapped_min_pos1 = u16::MAX;
    let mut mapped_max_pos1 = 0u16;
    for &a in motif_atoms {
        if let Some(q0) = proj.atom_to_construct_usize(usize::from(a))
            && let Ok(pos1) = u16::try_from(q0.saturating_add(1))
        {
            mapped_min_pos1 = mapped_min_pos1.min(pos1);
            mapped_max_pos1 = mapped_max_pos1.max(pos1);
        }
    }
    if mapped_max_pos1 == 0 || mapped_min_pos1 > mapped_max_pos1 {
        return false;
    }
    let Some(mapped_span) = ConstructSpan1::from_raw_1based(mapped_min_pos1, mapped_max_pos1)
    else {
        return false;
    };
    construct_motifs.iter().any(|cm| {
        cm.id == motif_id
            && super::diagnostics_view::is_catalytic_or_prosite_active_site_motif(cm)
            && cm.spans.iter().any(|sp| sp.overlaps(mapped_span))
    })
}

fn detect_source_b_excised_catalytic_motifs<S: VaultStorage>(
    res: &LazyActiveSiteResources<'_, S>,
    win_slice: &[Residue],
    template_accession: &str,
    out: &mut Vec<ExcisedActiveSiteEntry>,
) {
    let slice = PolypeptideSlice::full_length(res.template_res);
    let hits = pvault_query::prosite::scan_sequence_motifs(slice, None, false);
    let mut construct_motifs_cache: Option<Vec<pvault_query::prosite::MatchedCatalogMotifDto>> =
        None;
    for hit in hits {
        if !super::diagnostics_view::is_catalytic_or_prosite_active_site_motif(&hit) {
            continue;
        }
        for span in &hit.spans {
            let s0 = usize::from(span.start_1based().saturating_sub(1));
            let e0 = usize::from(span.end_1based()).min(res.p3d.atoms0.len());
            if s0 >= e0 {
                continue;
            }
            let motif_atoms: Vec<u16> = (s0..e0).filter_map(|a| u16::try_from(a).ok()).collect();
            let retained_count = motif_atoms
                .iter()
                .filter(|&&a| res.proj.atom_to_construct_usize(usize::from(a)).is_some())
                .count();
            if retained_count >= motif_atoms.len() {
                continue;
            }
            let scope = res.scope();
            let all_in_globular_domain = motif_atoms.iter().all(|&a| {
                scope
                    .part
                    .atom_domain
                    .get(usize::from(a))
                    .copied()
                    .flatten()
                    .is_some()
            });
            let domain_scoped = if retained_count == 0 {
                scope.is_site_scoped(&motif_atoms, res.proj)
            } else {
                scope.is_catalytic_domain_scoped(&motif_atoms)
            };
            if !all_in_globular_domain
                || !domain_scoped
                || !is_3d_folded_catalytic_motif(res.p3d, &motif_atoms)
            {
                continue;
            }
            if retained_count > 0 {
                let construct_motifs = construct_motifs_cache.get_or_insert_with(|| {
                    pvault_query::prosite::scan_sequence_motifs(
                        PolypeptideSlice::full_length(win_slice),
                        None,
                        false,
                    )
                });
                if construct_retains_overlapping_catalytic_motif(
                    construct_motifs,
                    &hit.id,
                    &motif_atoms,
                    res.proj,
                ) {
                    continue;
                }
            }
            let motif_len = u16::try_from(motif_atoms.len()).unwrap_or(u16::MAX);
            let retained_u16 = u16::try_from(retained_count).unwrap_or(u16::MAX);
            out.push(ExcisedActiveSiteEntry {
                kind: ExcisedActiveSiteKind::CatalyticMotif,
                template_accession: template_accession.to_owned(),
                site_label: format!("{} ({})", hit.name, hit.id),
                retained_donors: retained_u16,
                total_donors: motif_len,
                spans: Vec::new(),
            });
        }
    }
}

/// Evaluates Rule A (exact `INV-C3` pocket-conservation negation) and Rule B (explicit
/// parent-anchored single-construct user mutation/deletion in template atom coordinates) over a
/// single DOMAK-scoped catalytic substrate pocket component (`INV-C6`).
fn evaluate_catalytic_substrate_component<S: VaultStorage>(
    comp: &[u16],
    res: &LazyActiveSiteResources<'_, S>,
    win_slice: &[Residue],
    residue_map: Option<&DomainResidueMap>,
) -> Option<(u16, u16, Vec<ConstructSpan1>)> {
    let mut total_contacts = 0usize;
    let mut mapped_contacts = 0usize;
    let mut exact_matches = 0usize;
    let mut parent_mutated = false;
    let mut spans = Vec::new();
    let parent_ctx = res.qualified_parent_proj();

    for &raw_a in comp {
        let a_idx = usize::from(raw_a);
        let Some(&t_res) = res.template_res.get(a_idx) else {
            continue;
        };
        total_contacts += 1;
        let query_opt = res
            .proj
            .atom_to_construct_usize(a_idx)
            .and_then(|q0| win_slice.get(q0).copied().map(|r| (q0, r)));
        if let Some((local_q, q_res)) = query_opt {
            mapped_contacts += 1;
            if q_res == t_res {
                exact_matches += 1;
            } else {
                let cq = residue_map
                    .and_then(|m| m.local_to_construct0(local_q))
                    .unwrap_or(local_q);
                if let Ok(p1) = u16::try_from(cq.saturating_add(1))
                    && let Some(sp) = ConstructSpan1::from_raw_1based(p1, p1)
                {
                    spans.push(sp);
                }
            }
        }
        if let Some((p_proj, parent)) = parent_ctx
            && let Some(p_res) = p_proj
                .atom_to_construct_usize(a_idx)
                .and_then(|pq| parent.get(pq).copied())
        {
            match query_opt {
                None => parent_mutated = true,
                Some((_, q_res)) if q_res != p_res => parent_mutated = true,
                _ => {}
            }
        }
    }
    if total_contacts < 2 {
        return None;
    }
    // Rule A (universal monotone pocket-conservation negation matching `INV-C3`):
    let rule_a_broken = mapped_contacts < 2
        || mapped_contacts.saturating_mul(2) < total_contacts
        || exact_matches.saturating_mul(10) < mapped_contacts.saturating_mul(7);
    (rule_a_broken || parent_mutated).then(|| {
        (
            u16::try_from(exact_matches).unwrap_or(u16::MAX),
            u16::try_from(total_contacts).unwrap_or(u16::MAX),
            spans,
        )
    })
}

/// Evaluates Rule A (`INV-C3` co-assisted `MG` donor-conservation negation, including backbone-only
/// P-loop `MG` parity) and Rule B (explicit parent-anchored user mutation/deletion) over a single
/// DOMAK-scoped catalytic `MG` component (`INV-C6`).
fn evaluate_catalytic_mg_component<S: VaultStorage>(
    comp: &[u16],
    lig: &RebasedLigandContactEntry<'_>,
    res: &LazyActiveSiteResources<'_, S>,
    win_slice: &[Residue],
    residue_map: Option<&DomainResidueMap>,
) -> Option<(u16, u16, Vec<ConstructSpan1>)> {
    let chem = lig.chemistry;
    let eval_ctx = MetalSiteComponentEval {
        p3d: res.p3d,
        template_res: res.template_res,
        template_sg_mask: res.sg_mask(),
        proj: res.proj,
        win_slice,
        residue_map,
    };
    let credited_modified_acidic =
        resolve_credited_modified_acidic_atoms(&ModifiedAcidicDirectMetalInput {
            code: lig.code,
            chemistry: chem,
            direct_metal_atoms: lig.direct_metal_contact_positions.as_ref(),
            direct_metal_atoms_complete: lig.direct_metal_atoms_complete,
            template_residues: res.template_res,
        });
    let stats = build_cmm_summaries_for_component(
        comp,
        pvault_3d::MetalClass::AlkalineEarthHard,
        &eval_ctx,
        &credited_modified_acidic,
    );
    let tpl_alk = stats
        .tpl_ms
        .template_alkaline_donors
        .saturating_add(stats.tpl_ms.template_backbone_carbonyl_donors);
    let qry_alk = stats
        .qry_ms
        .query_alkaline_donors
        .saturating_add(stats.qry_ms.query_backbone_carbonyl_donors);
    let mut total_contacts = 0usize;
    let mut exact_matches = 0usize;
    let mut parent_mutated = false;
    let mut spans = stats.spans;
    let parent_ctx = res.qualified_parent_proj();

    for &raw_a in comp {
        let a_idx = usize::from(raw_a);
        let Some(&t_res) = res.template_res.get(a_idx) else {
            continue;
        };
        total_contacts += 1;
        let query_opt = res
            .proj
            .atom_to_construct_usize(a_idx)
            .and_then(|q0| win_slice.get(q0).copied().map(|r| (q0, r)));
        if let Some((local_q, q_res)) = query_opt {
            if q_res == t_res {
                exact_matches += 1;
            } else {
                let cq = residue_map
                    .and_then(|m| m.local_to_construct0(local_q))
                    .unwrap_or(local_q);
                if let Ok(p1) = u16::try_from(cq.saturating_add(1))
                    && let Some(sp) = ConstructSpan1::from_raw_1based(p1, p1)
                    && !spans.contains(&sp)
                {
                    spans.push(sp);
                }
            }
        }
        if let Some((p_proj, parent)) = parent_ctx
            && let Some(p_res) = p_proj
                .atom_to_construct_usize(a_idx)
                .and_then(|pq| parent.get(pq).copied())
        {
            match query_opt {
                None => parent_mutated = true,
                Some((_, q_res)) if q_res != p_res => parent_mutated = true,
                _ => {}
            }
        }
    }
    let template_has_alkaline_or_carbonyl = tpl_alk >= 1;
    let template_is_backbone_only_ploop = stats.tpl_ms.template_alkaline_donors == 0
        && chem.has_backbone_donor()
        && chem.donor_atom_count >= 1;
    if !template_has_alkaline_or_carbonyl && !template_is_backbone_only_ploop {
        return None;
    }
    let rule_a_broken = if template_has_alkaline_or_carbonyl {
        qry_alk == 0
    } else {
        exact_matches == 0
    };
    (rule_a_broken || parent_mutated).then(|| {
        (
            u16::try_from(exact_matches).unwrap_or(u16::MAX),
            u16::try_from(total_contacts).unwrap_or(u16::MAX),
            spans,
        )
    })
}

/// Template-side chimera-scoped, DOMAK-scoped, consensus-gated `LIGAND_CONTACT_DISRUPTED`
/// detector for primary-template catalytic nucleotides/substrates and co-localized `MG` (`INV-C6`).
fn detect_source_c_catalytic_ligand_disruptions<S: VaultStorage>(
    res: &LazyActiveSiteResources<'_, S>,
    buckets: &TemplateLigandBuckets<'_>,
    win_slice: &[Residue],
    residue_map: Option<&DomainResidueMap>,
    template_accession: &str,
    out: &mut Vec<ExcisedActiveSiteEntry>,
) {
    let already_hard_excised = |code_str: &str, entries: &[ExcisedActiveSiteEntry]| {
        entries.iter().any(|e| {
            matches!(
                e.kind,
                ExcisedActiveSiteKind::HoloMetalSite
                    | ExcisedActiveSiteKind::HoloProstheticCofactor
            ) && e.site_label.eq_ignore_ascii_case(code_str)
        })
    };

    for lig in &buckets.catalytic_substrates {
        if already_hard_excised(lig.code.as_str(), out)
            || !any_raw_contact_changed(
                &lig.contact_positions,
                res.proj,
                res.template_res,
                win_slice,
            )
            || res
                .census()
                .is_some_and(|c| !c.passes_primary_substrate_consensus(lig.code))
        {
            continue;
        }
        let scope = res.scope();
        for comp in split_cb_spatial_components(
            &res.p3d.atoms0,
            &lig.contact_positions,
            PROSTHETIC_POCKET_CB_MAX_SQ,
        ) {
            if !scope.is_site_scoped(&comp, res.proj) {
                continue;
            }
            if let Some((retained_donors, total_donors, spans)) =
                evaluate_catalytic_substrate_component(&comp, res, win_slice, residue_map)
            {
                out.push(ExcisedActiveSiteEntry {
                    kind: ExcisedActiveSiteKind::CatalyticLigandContact,
                    template_accession: template_accession.to_owned(),
                    site_label: lig.code.as_str().to_owned(),
                    retained_donors,
                    total_donors,
                    spans,
                });
            }
        }
    }

    if buckets.catalytic_mg.is_empty() || buckets.catalytic_substrates.is_empty() {
        return;
    }
    let census = res.census();
    for lig in &buckets.catalytic_mg {
        if already_hard_excised(lig.code.as_str(), out)
            || classify_metal_valence(lig.code, lig.chemistry, true)
                == MetalValenceDecision::RejectedCrystalSalt
            || !any_raw_contact_changed(
                &lig.contact_positions,
                res.proj,
                res.template_res,
                win_slice,
            )
            || census.is_some_and(|c| !c.passes_primary_substrate_consensus(lig.code))
        {
            continue;
        }
        let scope = res.scope();
        for comp in split_cb_spatial_components(
            &res.p3d.atoms0,
            &lig.contact_positions,
            COMPACT_METAL_SHELL_CB_MAX_SQ,
        ) {
            if !scope.is_site_scoped(&comp, res.proj) {
                continue;
            }
            let co_assisted = buckets.catalytic_substrates.iter().any(|sub| {
                is_metal_coassist_organic_cofactor(sub.code)
                    && census.is_none_or(|c| c.passes_primary_substrate_consensus(sub.code))
                    && sites_spatially_colocalized(&res.p3d.atoms0, &comp, &sub.contact_positions)
            });
            if !co_assisted {
                continue;
            }
            if let Some((retained_donors, total_donors, spans)) =
                evaluate_catalytic_mg_component(&comp, lig, res, win_slice, residue_map)
            {
                out.push(ExcisedActiveSiteEntry {
                    kind: ExcisedActiveSiteKind::CatalyticLigandContact,
                    template_accession: template_accession.to_owned(),
                    site_label: lig.code.as_str().to_owned(),
                    retained_donors,
                    total_donors,
                    spans,
                });
            }
        }
    }
}

/// Detects template-side excised/mutated bio-metal coordination sites (Source A, `pct_id >= 85%`),
/// Convenience wrapper for tests invoking [`detect_excised_metal_or_catalytic_sites_with_parent`]
/// without an explicit parent sequence.
#[cfg(test)]
#[must_use]
pub(crate) fn detect_excised_metal_or_catalytic_sites<S: VaultStorage>(
    p3d_reader: Option<&StructureVaultReader<S>>,
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    win_slice: &[Residue],
    residue_map: Option<&DomainResidueMap>,
) -> Vec<ExcisedActiveSiteEntry> {
    detect_excised_metal_or_catalytic_sites_with_parent(
        p3d_reader,
        p3d,
        proj,
        win_slice,
        residue_map,
        None,
    )
}

/// Explicit-parent-aware entry point for [`detect_excised_metal_or_catalytic_sites`] enabling
/// `INV-C6` Rule B single-contact mutation detection strictly in template atom coordinates.
#[must_use]
pub(crate) fn detect_excised_metal_or_catalytic_sites_with_parent<S: VaultStorage>(
    p3d_reader: Option<&StructureVaultReader<S>>,
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    win_slice: &[Residue],
    residue_map: Option<&DomainResidueMap>,
    explicit_parent: Option<&[Residue]>,
) -> Vec<ExcisedActiveSiteEntry> {
    if !p3d
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental)
        || p3d.atoms0.is_empty()
        || win_slice.is_empty()
    {
        return Vec::new();
    }
    let active = p3d.active_3d_residues();
    let template_res = &active[..p3d.atoms0.len().min(active.len())];
    let cov = proj.projected_identity_and_coverage(template_res, win_slice, 0);
    if cov.aligned_pairs == 0 || cov.pct_id_1d < MIN_EXCISED_METAL_TEMPLATE_ID_PCT {
        return Vec::new();
    }
    // Zero-overhead O(1) WT fast-path: an intact 100%-ID alignment covering every template atom
    // has zero excised or mutated template residues (`0.0000` WT FPR by monotonicity).
    if cov.aligned_pairs >= template_res.len() && cov.pct_id_1d == 100 {
        return Vec::new();
    }
    let template_accession = p3d
        .resolved_3d
        .primary_accession
        .as_deref()
        .unwrap_or("PDB");
    let lazy_res =
        LazyActiveSiteResources::new(p3d_reader, p3d, template_res, proj, explicit_parent);
    let buckets = collect_template_ligand_buckets(p3d_reader, p3d, proj, template_res);
    let mut out = Vec::new();
    detect_source_a_excised_metals(
        &lazy_res,
        &buckets,
        win_slice,
        residue_map,
        template_accession,
        &mut out,
    );
    detect_source_a2_excised_prosthetics(
        &lazy_res,
        &buckets,
        win_slice,
        residue_map,
        template_accession,
        &mut out,
    );
    detect_source_c_catalytic_ligand_disruptions(
        &lazy_res,
        &buckets,
        win_slice,
        residue_map,
        template_accession,
        &mut out,
    );
    // Source B only fires when a catalytic motif has >= 1 unmapped template atom, impossible when
    // every template residue is aligned (`aligned_pairs >= template_res.len()`).
    if cov.pct_id_1d >= MIN_EXCISED_CATALYTIC_MOTIF_TEMPLATE_ID_PCT
        && cov.aligned_pairs < template_res.len()
    {
        detect_source_b_excised_catalytic_motifs(
            &lazy_res,
            win_slice,
            template_accession,
            &mut out,
        );
    }
    out
}
