//! Shared synthetic sequence, 3D backbone geometry, Stockholm MSA, `.p3d` chain,
//! ligand/assembly metadata, and `.pvault`/`.p3d` builder fixtures for `pvault` unit
//! and integration tests.

use core::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use anyhow::Context as _;
use pvault_3d::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq, synthesize_ideal_backbone,
};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK, CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
    CHAIN_ASM_FLAG_IN_ASSEMBLY1, CanonicalSpan0, CofactorCode, ExperimentalResolution,
    P3dLigandContactInput, RawAssemblyOp, RawChainAssemblyMeta, RawLigandChemistryDesc, Residue,
    StructureSource, TaxId, TopologyMode,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;

/// Parses an ASCII amino acid sequence string into canonical [`Residue`] values,
/// skipping any non-residue bytes.
#[must_use]
pub fn parse_res(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

/// Applies 0-based ASCII byte substitutions to `base`, ignoring out-of-range indices.
#[must_use]
pub fn mutate_ascii(base: &str, subs: &[(usize, u8)]) -> String {
    let mut bytes = base.as_bytes().to_vec();
    for &(idx0, aa) in subs {
        if let Some(slot) = bytes.get_mut(idx0) {
            *slot = aa;
        }
    }
    String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

/// Constructs a synthetic backbone residue anchored around a target Cβ coordinate.
#[must_use]
pub const fn place_atom_with_cb(cb: [f32; 3]) -> BackboneResidueAtoms {
    BackboneResidueAtoms {
        n: [cb[0] - 1.2, cb[1] - 1.0, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.2, cb[1] - 1.0, cb[2]],
        o: [cb[0] + 1.6, cb[1] - 0.2, cb[2]],
        cb,
    }
}

/// Constructs a synthetic backbone residue centered at Cα `ca` with Cβ shifted along Y.
#[must_use]
pub const fn make_backbone_atom_at_ca(ca: [f32; 3], cb_y_offset: f32) -> BackboneResidueAtoms {
    BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1], ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1], ca[2]],
        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
        cb: [ca[0], ca[1] + cb_y_offset, ca[2]],
    }
}

/// Rigidly translates every backbone atom in `atoms` by `dx`.
#[must_use]
pub fn shift_atoms(atoms: &[BackboneResidueAtoms], dx: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    atoms
        .iter()
        .map(|a| BackboneResidueAtoms {
            n: [a.n[0] + dx[0], a.n[1] + dx[1], a.n[2] + dx[2]],
            ca: [a.ca[0] + dx[0], a.ca[1] + dx[1], a.ca[2] + dx[2]],
            c: [a.c[0] + dx[0], a.c[1] + dx[1], a.c[2] + dx[2]],
            o: [a.o[0] + dx[0], a.o[1] + dx[1], a.o[2] + dx[2]],
            cb: [a.cb[0] + dx[0], a.cb[1] + dx[1], a.cb[2] + dx[2]],
        })
        .collect()
}

/// Returns a cached 3-residue antiparallel alpha-hairpin turn torsion triple `(phi, psi, omega)`
/// producing compact globular packing (`|i - j| >= 12` Cα contacts `<= 8 Å`, Flory
/// `R_g/N^(1/3) < 2.8 Å`) with valid continuous peptide bonds and lossless `AnchoredTorsionFrame`
/// `NeRF` roundtrip.
#[must_use]
pub fn compact_alpha_hairpin_turn() -> [(f32, f32, f32); 3] {
    static TURN: OnceLock<[(f32, f32, f32); 3]> = OnceLock::new();
    *TURN.get_or_init(|| {
        let probe_res = vec![Residue::A; 53];
        let base = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), PI);
        let grid = [-120.0_f32, -90.0, -60.0, 0.0, 60.0, 90.0, 120.0];
        let mut best_turn = [base; 3];
        let mut best_contacts = 0usize;
        for &phi1 in &grid {
            for &psi1 in &grid {
                for &phi2 in &grid {
                    for &psi2 in &grid {
                        let mut angles = vec![base; probe_res.len()];
                        angles[25] = (phi1.to_radians(), psi1.to_radians(), PI);
                        angles[26] = (phi2.to_radians(), psi2.to_radians(), PI);
                        angles[27] = (phi1.to_radians(), (-psi2).to_radians(), PI);
                        let cand = synthesize_ideal_backbone(&probe_res, &angles);
                        let mut min_d2 = f32::INFINITY;
                        let mut contacts = 0usize;
                        for i in 2..24 {
                            for j in 29..51 {
                                let d2 = dist_sq(cand[i].ca, cand[j].ca);
                                min_d2 = min_d2.min(d2);
                                if d2 <= 64.0 {
                                    contacts += 1;
                                }
                            }
                        }
                        if min_d2 >= 14.0 && contacts > best_contacts {
                            best_contacts = contacts;
                            best_turn = [angles[25], angles[26], angles[27]];
                            if best_contacts >= 28 {
                                return best_turn;
                            }
                        }
                    }
                }
            }
        }
        best_turn
    })
}

/// Populates `angles[start..end]` (clamped to `angles.len()`) with an alternating multi-helix
/// globular torsion schedule folded by 3-residue antiparallel hairpin turns.
pub fn fill_compact_globular_span(angles: &mut [(f32, f32, f32)], start: usize, end: usize) {
    let end = end.min(angles.len());
    if end <= start {
        return;
    }
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), PI);
    angles[start..end].fill(helix);
    let span_len = end - start;
    if span_len < 30 {
        return;
    }
    let turn = compact_alpha_hairpin_turn();
    let stride = if span_len < 50 { span_len / 2 } else { 22 };
    let mut pos = start + stride;
    while pos + 8 < end {
        angles[pos] = turn[0];
        angles[pos + 1] = turn[1];
        angles[pos + 2] = turn[2];
        pos += stride + 3;
    }
}

/// Builds a physically continuous, compact multi-helix globular torsion schedule for `len`
/// residues (alternating ~20-aa alpha-helices folded by 3-residue antiparallel hairpin turns).
#[must_use]
pub fn compact_globular_torsion_angles(len: usize) -> Vec<(f32, f32, f32)> {
    let mut angles = vec![(0.0, 0.0, PI); len];
    fill_compact_globular_span(&mut angles, 0, len);
    angles
}

/// Synthesizes a compact globular multi-helix backbone inside `[core_start0..core_end0_excl)`
/// with extended random-coil tails outside the core so terminal IDRs remain solvent-exposed.
#[must_use]
pub fn synthesize_compact_core_with_extended_tails(
    residues: &[Residue],
    core_start0: usize,
    core_end0_excl: usize,
) -> Vec<BackboneResidueAtoms> {
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), PI);
    let n = residues.len();
    let s0 = core_start0.min(n);
    let e0 = core_end0_excl.min(n).max(s0);
    let mut angles = vec![ext; n];
    fill_compact_globular_span(&mut angles, s0, e0);
    synthesize_ideal_backbone(residues, &angles)
}

/// Synthesizes a compact globular multi-helix backbone with genuine `|i - j| >= 12` `< 8 Å`
/// tertiary contacts so `GlobularFoldAuthority` classifies synthetic folded domains cleanly.
#[must_use]
pub fn synthesize_compact_globular_backbone(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let angles = compact_globular_torsion_angles(residues.len());
    synthesize_ideal_backbone(residues, &angles)
}

/// Synthesizes an alpha-helical local-frame backbone translated onto a compact cylindrical locus.
#[must_use]
pub fn synthesize_cylindrical_globular_backbone(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), PI); residues.len()];
    let mut atoms = synthesize_ideal_backbone(residues, &angles);
    for (idx, a) in atoms.iter_mut().enumerate() {
        let t = idx as f32;
        let radius = 10.5 + 3.0 * (t * 0.17).sin();
        let angle = t * 0.41;
        let z = (t * 0.27).cos() * 8.5;
        let ca = [radius * angle.cos(), radius * angle.sin(), z];
        let delta = [ca[0] - a.ca[0], ca[1] - a.ca[1], ca[2] - a.ca[2]];
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += delta[0];
            p[1] += delta[1];
            p[2] += delta[2];
        }
    }
    atoms
}

/// Packing topology for [`build_dense_globular_lobe`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GlobularLobeLayout {
    /// 4x4 serpentine layers (`3.8 / 4.4 / 4.6 Å` spacing) placed via [`place_atom_with_cb`].
    SerpentineGrid4x4,
    /// 5x5 folded Greek-key / barrel core with abundant cross-half Cα `<= 8 Å` contacts for
    /// DOMAK bisection tests.
    FoldedGreekKey5x5,
}

/// Builds a dense globular lobe of `n` synthetic residues anchored at `origin`.
#[must_use]
pub fn build_dense_globular_lobe(
    n: usize,
    origin: [f32; 3],
    layout: GlobularLobeLayout,
) -> Vec<BackboneResidueAtoms> {
    match layout {
        GlobularLobeLayout::SerpentineGrid4x4 => {
            let side = 4usize;
            (0..n)
                .map(|i| {
                    let (layer, rem) = (i / (side * side), i % (side * side));
                    let (row, col) = (rem / side, rem % side);
                    let x_idx = if row.is_multiple_of(2) {
                        col
                    } else {
                        side - 1 - col
                    };
                    place_atom_with_cb([
                        origin[0] + (x_idx as f32) * 3.8,
                        origin[1] + (row as f32) * 4.4,
                        origin[2] + (layer as f32) * 4.6,
                    ])
                })
                .collect()
        }
        GlobularLobeLayout::FoldedGreekKey5x5 => {
            let side = 5usize;
            let mut atoms = Vec::with_capacity(n);
            for i in 0..n {
                let raw_layer = i / (side * side);
                let layer = if raw_layer >= 3 {
                    5usize.saturating_sub(raw_layer)
                } else {
                    raw_layer
                };
                let rem = i % (side * side);
                let row = rem / side;
                let col = rem % side;
                let x_idx = if row.is_multiple_of(2) {
                    col
                } else {
                    side - 1 - col
                };
                let half_shift = if raw_layer >= 3 { 2.0 } else { 0.0 };
                let ca = [
                    origin[0] + (x_idx as f32) * 3.8 + half_shift,
                    origin[1] + (row as f32) * 4.0 + half_shift,
                    origin[2] + (layer as f32) * 4.2,
                ];
                atoms.push(BackboneResidueAtoms {
                    n: [ca[0] - 1.2, ca[1] + 0.8, ca[2]],
                    ca,
                    c: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
                    o: [ca[0] + 1.8, ca[1] + 1.6, ca[2]],
                    cb: [ca[0], ca[1] - 1.4, ca[2] + 0.5],
                });
            }
            atoms
        }
    }
}

/// Synthetic 3D backbone geometry selection for [`TestP3dChainSpec`].
#[derive(Clone, Debug)]
pub enum TestBackboneGeometry {
    /// Ideal alpha-helix (`-57° / -47° / 180°`).
    IdealHelix,
    /// Multi-helix globular fold via [`synthesize_compact_globular_backbone`].
    CompactGlobular,
    /// Compact cylindrical locus via [`synthesize_cylindrical_globular_backbone`].
    CylindricalGlobular,
    /// Compact globular core inside `[core_start0..core_end0_excl)` with extended coil tails.
    CoreWithExtendedTails {
        core_start0: usize,
        core_end0_excl: usize,
    },
    /// Caller-supplied explicit backbone atom coordinates.
    CustomAtoms(Vec<BackboneResidueAtoms>),
}

/// Fluent builder for synthetic [`P3dChainInput`] test chains.
#[derive(Clone, Debug)]
pub struct TestP3dChainSpec {
    accession: String,
    secondary_accession: Option<String>,
    description: String,
    tax_id: u32,
    residues: Vec<Residue>,
    span: Option<CanonicalSpan0>,
    resolution: Option<ExperimentalResolution>,
    source: StructureSource,
    geometry: TestBackboneGeometry,
    quality_q: u8,
    worst_quality_q: Option<u8>,
    quality_vec: Option<Vec<u8>>,
    bound_cofactors: Vec<CofactorCode>,
    cofactor_contact_positions: Vec<u16>,
}

impl TestP3dChainSpec {
    /// Starts an experimental `WwPdb` (`1.8 Å`, `q = 20`, `CompactGlobular`) chain spec from an
    /// ASCII sequence string.
    #[must_use]
    pub fn new(accession: &str, seq: &str) -> Self {
        Self::from_residues(accession, parse_res(seq))
    }

    /// Starts an experimental `WwPdb` chain spec from pre-parsed [`Residue`] values.
    #[must_use]
    pub fn from_residues(accession: &str, residues: Vec<Residue>) -> Self {
        Self {
            accession: accession.to_owned(),
            secondary_accession: None,
            description: format!("Synthetic {accession}"),
            tax_id: 9606,
            residues,
            span: None,
            resolution: ExperimentalResolution::from_angstroms(1.8),
            source: StructureSource::WwPdb,
            geometry: TestBackboneGeometry::CompactGlobular,
            quality_q: 20,
            worst_quality_q: None,
            quality_vec: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    /// Starts an `AfdbSwissProt` (`resolution = None`, `q = 88`, `CompactGlobular`) chain spec.
    #[must_use]
    pub fn afdb(accession: &str, seq: &str) -> Self {
        Self {
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            quality_q: 88,
            ..Self::new(accession, seq)
        }
    }

    #[must_use]
    pub fn secondary(mut self, acc: &str) -> Self {
        self.secondary_accession = Some(acc.to_owned());
        self
    }

    #[must_use]
    pub fn secondary_opt(mut self, acc: Option<&str>) -> Self {
        self.secondary_accession = acc.map(str::to_owned);
        self
    }

    #[must_use]
    pub fn description(mut self, desc: &str) -> Self {
        desc.clone_into(&mut self.description);
        self
    }

    #[must_use]
    pub const fn tax_id(mut self, id: u32) -> Self {
        self.tax_id = id;
        self
    }

    #[must_use]
    pub fn resolution(mut self, angstroms: f32) -> Self {
        self.resolution = ExperimentalResolution::from_angstroms(angstroms);
        self
    }

    #[must_use]
    pub fn resolution_hundredths(mut self, hundredths: Option<u16>) -> Self {
        self.resolution = hundredths.and_then(ExperimentalResolution::from_hundredths);
        self
    }

    #[must_use]
    pub const fn no_resolution(mut self) -> Self {
        self.resolution = None;
        self
    }

    #[must_use]
    pub const fn source(mut self, src: StructureSource) -> Self {
        self.source = src;
        self
    }

    #[must_use]
    pub fn geometry(mut self, geom: TestBackboneGeometry) -> Self {
        self.geometry = geom;
        self
    }

    #[must_use]
    pub const fn quality(mut self, q: u8) -> Self {
        self.quality_q = q;
        self
    }

    #[must_use]
    pub const fn worst_quality(mut self, worst_q: u8) -> Self {
        self.worst_quality_q = Some(worst_q);
        self
    }

    #[must_use]
    pub fn quality_vec(mut self, qv: Vec<u8>) -> Self {
        self.quality_vec = Some(qv);
        self
    }

    #[must_use]
    pub fn span(mut self, start0: u16, len: u16) -> Self {
        self.span = CanonicalSpan0::from_raw(start0, len);
        self
    }

    #[must_use]
    pub fn cofactors(mut self, cofactors: Vec<CofactorCode>, contacts: Vec<u16>) -> Self {
        self.bound_cofactors = cofactors;
        self.cofactor_contact_positions = contacts;
        self
    }

    /// Synthesizes backbone atoms, torsion frame, and 3Di tokens into a [`P3dChainInput`].
    pub fn try_build(self) -> anyhow::Result<P3dChainInput> {
        let atoms = match self.geometry {
            TestBackboneGeometry::IdealHelix => {
                let angles =
                    vec![(-57.0_f32.to_radians(), -47.0_f32.to_radians(), PI); self.residues.len()];
                synthesize_ideal_backbone(&self.residues, &angles)
            }
            TestBackboneGeometry::CompactGlobular => {
                synthesize_compact_globular_backbone(&self.residues)
            }
            TestBackboneGeometry::CylindricalGlobular => {
                synthesize_cylindrical_globular_backbone(&self.residues)
            }
            TestBackboneGeometry::CoreWithExtendedTails {
                core_start0,
                core_end0_excl,
            } => synthesize_compact_core_with_extended_tails(
                &self.residues,
                core_start0,
                core_end0_excl,
            ),
            TestBackboneGeometry::CustomAtoms(a) => a,
        };
        let mut frame = AnchoredTorsionFrame::from_cartesian(&self.residues, &atoms, None)
            .context("valid cartesian frame for synthetic p3d chain")?;
        let qv = self
            .quality_vec
            .unwrap_or_else(|| vec![self.quality_q; self.residues.len()]);
        let worst_q = self
            .worst_quality_q
            .unwrap_or_else(|| qv.iter().copied().min().unwrap_or(self.quality_q));
        frame.quality_q = qv;
        let len_u16 = u16::try_from(self.residues.len())
            .context("synthetic chain length exceeds u16::MAX")?;
        let span = match self.span {
            Some(s) => s,
            None => CanonicalSpan0::from_raw(0, len_u16)
                .context("synthetic chain must contain at least one residue")?,
        };
        Ok(P3dChainInput {
            accession: self.accession,
            secondary_accession: self.secondary_accession,
            description: self.description,
            tax_id: TaxId::new(self.tax_id),
            residues: self.residues,
            span,
            resolution: self.resolution,
            source: self.source,
            col0_quality_q: self.quality_q,
            col1_worst_quality_q: worst_q,
            states_3di: extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: self.bound_cofactors,
            cofactor_contact_positions: self.cofactor_contact_positions,
        })
    }
}

/// Substitution collision policy when the selected alternate residue equals the centroid residue.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StockholmCollisionMode {
    /// Leave the position unchanged when the candidate matches the centroid residue.
    SkipIfSame,
    /// Advance to the next index in `alts` when the candidate matches the centroid residue.
    AdvanceNext,
}

/// Deterministic modular substitution schedule for [`StockholmClusterSpec`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StockholmMutationSchedule {
    pub col_mult: usize,
    pub row_mult: usize,
    pub stride_mod: usize,
    pub alt_col_mult: usize,
    pub alt_row_mult: usize,
    pub collision_mode: StockholmCollisionMode,
}

/// Specification for synthesizing a deterministic single-family Stockholm 1.0 cluster.
#[derive(Clone, Debug)]
pub struct StockholmClusterSpec<'a> {
    pub fam_id: &'a str,
    pub gf_ac: Option<&'a str>,
    pub centroid_acc: &'a str,
    pub centroid_seq: &'a str,
    pub protected_cols0: &'a [usize],
    pub rows: usize,
    pub member_prefix: &'a str,
    pub member_id_width: usize,
    pub preserve_cys: bool,
    pub alts: &'a [u8],
    pub schedule: StockholmMutationSchedule,
}

const fn sched(
    col_mult: usize,
    row_mult: usize,
    stride_mod: usize,
    alt_col_mult: usize,
    alt_row_mult: usize,
    collision_mode: StockholmCollisionMode,
) -> StockholmMutationSchedule {
    StockholmMutationSchedule {
        col_mult,
        row_mult,
        stride_mod,
        alt_col_mult,
        alt_row_mult,
        collision_mode,
    }
}

impl<'a> StockholmClusterSpec<'a> {
    /// Preset matching integration `build_deep_stockholm_cluster` (20 homologs, stride 17).
    #[must_use]
    pub const fn deep_default(
        fam_id: &'a str,
        centroid_acc: &'a str,
        centroid_seq: &'a str,
        protected_cols0: &'a [usize],
    ) -> Self {
        Self {
            fam_id,
            gf_ac: None,
            centroid_acc,
            centroid_seq,
            protected_cols0,
            rows: 20,
            member_prefix: "HOM",
            member_id_width: 2,
            preserve_cys: false,
            alts: b"DEKRNQSTAVIL",
            schedule: sched(1, 7, 17, 1, 1, StockholmCollisionMode::SkipIfSame),
        }
    }

    /// Preset matching integration `build_deep_stockholm_cluster_cys_preserved` (18 homologs,
    /// stride 21, preserving all cysteine columns).
    #[must_use]
    pub const fn deep_cys_preserved(
        fam_id: &'a str,
        centroid_acc: &'a str,
        centroid_seq: &'a str,
        protected_cols0: &'a [usize],
    ) -> Self {
        let mut s = Self::deep_default(fam_id, centroid_acc, centroid_seq, protected_cols0);
        s.rows = 18;
        s.preserve_cys = true;
        s.schedule.stride_mod = 21;
        s
    }

    /// Preset matching unit `make_deep_cluster_sto` (24 homologs, stride 4, preserving Cys).
    #[must_use]
    pub const fn deep_audit_fixtures(
        fam_id: &'a str,
        centroid_acc: &'a str,
        centroid_seq: &'a str,
        protected_cols0: &'a [usize],
    ) -> Self {
        let mut s = Self::deep_default(fam_id, centroid_acc, centroid_seq, protected_cols0);
        s.rows = 24;
        s.preserve_cys = true;
        s.alts = b"ASTNQDEKRV";
        s.schedule = sched(1, 3, 4, 1, 1, StockholmCollisionMode::SkipIfSame);
        s
    }

    /// Preset matching `build_deep_polymorphic_stockholm_cluster` (14 homologs, stride 3,
    /// advancing alternate index on collision).
    #[must_use]
    pub const fn deep_polymorphic(
        fam_id: &'a str,
        centroid_acc: &'a str,
        centroid_seq: &'a str,
        protected_cols0: &'a [usize],
    ) -> Self {
        let mut s = Self::deep_default(fam_id, centroid_acc, centroid_seq, protected_cols0);
        s.rows = 14;
        s.schedule = sched(1, 1, 3, 1, 5, StockholmCollisionMode::AdvanceNext);
        s
    }

    /// Preset matching `build_diverse_stockholm_cluster` (20 `DIV` homologs, 18-AA alphabet).
    #[must_use]
    pub const fn diverse(
        fam_id: &'a str,
        centroid_acc: &'a str,
        centroid_seq: &'a str,
        protected_cols0: &'a [usize],
    ) -> Self {
        let mut s = Self::deep_default(fam_id, centroid_acc, centroid_seq, protected_cols0);
        s.member_prefix = "DIV";
        s.alts = b"DEKRNQSTAVILGPFYHW";
        s.schedule = sched(5, 3, 3, 7, 11, StockholmCollisionMode::SkipIfSame);
        s
    }

    /// Preset matching `evolution_dms_batch` `PF97100.1` cluster builder with configurable row count.
    #[must_use]
    pub const fn deep_pf97100(
        fam_id: &'a str,
        centroid_acc: &'a str,
        centroid_seq: &'a str,
        protected_cols0: &'a [usize],
        rows: usize,
    ) -> Self {
        let mut s = Self::deep_default(fam_id, centroid_acc, centroid_seq, protected_cols0);
        s.gf_ac = Some("PF97100.1");
        s.rows = rows;
        s.member_id_width = 3;
        s.alts = b"DEKRNQSTAVILMFY";
        s.schedule = sched(1, 7, 3, 3, 4, StockholmCollisionMode::SkipIfSame);
        s
    }

    /// Materializes the deterministic Stockholm 1.0 text block.
    #[must_use]
    pub fn build(&self) -> String {
        let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {}\n", self.fam_id);
        if let Some(ac) = self.gf_ac {
            let _ = writeln!(sto, "#=GF AC {ac}");
        }
        let _ = writeln!(sto, "{} {}", self.centroid_acc, self.centroid_seq);
        let base = self.centroid_seq.as_bytes();
        let stride = self.schedule.stride_mod.max(1);
        for row in 1..=self.rows {
            let mut s = base.to_vec();
            if !self.alts.is_empty() {
                for (col, slot) in s.iter_mut().enumerate() {
                    if (self.preserve_cys && *slot == b'C') || self.protected_cols0.contains(&col) {
                        continue;
                    }
                    let gate = col * self.schedule.col_mult + row * self.schedule.row_mult;
                    if gate.is_multiple_of(stride) {
                        let idx = (col * self.schedule.alt_col_mult
                            + row * self.schedule.alt_row_mult)
                            % self.alts.len();
                        let cand = self.alts[idx];
                        match self.schedule.collision_mode {
                            StockholmCollisionMode::SkipIfSame => {
                                if cand != *slot {
                                    *slot = cand;
                                }
                            }
                            StockholmCollisionMode::AdvanceNext => {
                                *slot = if cand == *slot {
                                    self.alts[(idx + 1) % self.alts.len()]
                                } else {
                                    cand
                                };
                            }
                        }
                    }
                }
            }
            let seq_str = String::from_utf8(s)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
            let _ = writeln!(
                sto,
                "{}_{}_{row:0width$} {seq_str}",
                self.fam_id,
                self.member_prefix,
                width = self.member_id_width,
            );
        }
        sto.push_str("//\n");
        sto
    }
}

/// Parameters for constructing a synthetic [`P3dLigandContactInput`].
#[derive(Clone, Debug)]
pub struct LigandContactSpec {
    pub code: CofactorCode,
    pub donor_atom_count: u8,
    pub cys_donors: u8,
    pub his_asp_glu_donors: u8,
    pub min_dist_tenth_a: u8,
    pub flags: u16,
    pub contact_positions: Vec<u16>,
}

/// Constructs a [`P3dLigandContactInput`] from a [`LigandContactSpec`].
#[must_use]
pub fn make_lig_contact(spec: LigandContactSpec) -> P3dLigandContactInput {
    let direct_metal_contact_positions = if spec.code.is_non_porphyrin_metal_or_cluster() {
        spec.contact_positions.clone()
    } else {
        Vec::new()
    };
    P3dLigandContactInput {
        code: spec.code,
        chemistry: RawLigandChemistryDesc {
            donor_atom_count: spec.donor_atom_count,
            cys_donors: spec.cys_donors,
            his_asp_glu_donors: spec.his_asp_glu_donors,
            min_dist_tenth_a: spec.min_dist_tenth_a,
            flags: spec.flags,
            reserved: 0,
        },
        contact_positions: spec.contact_positions,
        direct_metal_contact_positions,
    }
}

/// Builds a [`RawChainAssemblyMeta`] record marking a chain as present in biological assembly 1.
#[must_use]
pub const fn make_assembly_meta(
    assembly1_homomer_copies: u16,
    assembly1_total_chains: u16,
) -> RawChainAssemblyMeta {
    RawChainAssemblyMeta {
        assembly1_homomer_copies,
        assembly1_total_chains,
        flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1,
        reserved: [0; 3],
    }
}

/// Builds an identity-rotation translational [`RawAssemblyOp`] with explicit `flags`.
#[must_use]
pub fn make_biomt_op(
    source_chain_id: u32,
    mate_label: &str,
    trans: [f32; 3],
    flags: u8,
) -> RawAssemblyOp {
    RawAssemblyOp {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans,
        source_chain_id,
        mate_chain_label: RawAssemblyOp::encode_mate_chain_label(mate_label),
        flags,
        assembly_id: 1,
        reserved: [0; 6],
    }
}

/// Builds a default assembly-1 BIOMT translational [`RawAssemblyOp`] (`BIOMT_ASSEMBLY1 | RMSD_OK`).
#[must_use]
pub fn make_default_biomt_op(
    source_chain_id: u32,
    mate_label: &str,
    trans: [f32; 3],
) -> RawAssemblyOp {
    make_biomt_op(
        source_chain_id,
        mate_label,
        trans,
        ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
    )
}

/// Writes a monolithic `.pvault` file from Stockholm text under `dir/<name>.pvault` and opens it
/// via zero-copy `LocalMmapStorage`.
pub fn write_stockholm_pvault(
    dir: &Path,
    name: &str,
    sto: &str,
) -> anyhow::Result<Arc<VaultReader<LocalMmapStorage>>> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    if !sto.is_empty() {
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    }
    let vault_path = dir.join(format!("{name}.pvault"));
    writer.finish(&vault_path)?;
    Ok(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &vault_path,
    )?)?))
}

/// Writes a `.p3d` structure vault under `dir/<name>.p3d` and opens it via zero-copy
/// `LocalP3dMmapStorage`.
pub fn write_p3d_vault(
    dir: &Path,
    name: &str,
    chains: Vec<P3dChainInput>,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    write_p3d_vault_with_ligands(
        dir,
        name,
        chains.into_iter().map(|ch| (ch, Vec::new())).collect(),
    )
}

/// Writes a `.p3d` structure vault with optional per-chain `PV3DCOF2` ligand contacts under
/// `dir/<name>.p3d` and opens it via zero-copy `LocalP3dMmapStorage`.
pub fn write_p3d_vault_with_ligands(
    dir: &Path,
    name: &str,
    chains: Vec<(P3dChainInput, Vec<P3dLigandContactInput>)>,
) -> anyhow::Result<Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
    let p3d_path = dir.join(format!("{name}.p3d"));
    let mut writer = StructureVaultWriter::new();
    for (ch, ligs) in chains {
        if ligs.is_empty() {
            writer.add_chain(ch)?;
        } else {
            writer.add_chain_with_ligand_contacts(ch, ligs)?;
        }
    }
    writer.finish(&p3d_path)?;
    Ok(Arc::new(StructureVaultReader::open(
        LocalP3dMmapStorage::open(&p3d_path)?,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hairpin_turn_and_compact_globular_backbone_roundtrip_with_contacts() {
        let seq = parse_res(&"AEKLVGSD".repeat(8));
        assert_eq!(seq.len(), 64);
        let atoms = synthesize_compact_globular_backbone(&seq);
        assert_eq!(atoms.len(), 64);
        assert!(atoms.iter().all(|a| a.ca.iter().all(|v| v.is_finite())));
        let mut long_range_contacts = 0usize;
        for i in 0..atoms.len() {
            for j in (i + 12)..atoms.len() {
                if dist_sq(atoms[i].ca, atoms[j].ca) <= 64.0 {
                    long_range_contacts += 1;
                }
            }
        }
        assert!(
            long_range_contacts >= 28,
            "expected >= 28 long-range Ca contacts, got {long_range_contacts}"
        );
        let frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None)
            .expect("lossless NeRF roundtrip");
        assert_eq!(frame.torsions.len(), 64);
    }

    #[test]
    fn p3d_spec_and_vault_writers_roundtrip_and_reject_empty_seq() {
        assert!(TestP3dChainSpec::new("EMPTY", "").try_build().is_err());

        let tmp = tempfile::tempdir().expect("tempdir");
        let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let sto = StockholmClusterSpec::deep_default("FAM1", "P00001", seq, &[0, 5]).build();
        assert!(sto.contains("P00001 "));
        assert!(sto.contains("FAM1_HOM_20 "));
        let vr = write_stockholm_pvault(tmp.path(), "unit", &sto).expect("write pvault");
        assert_eq!(vr.metadata().num_seqs(), 21);

        let wwpdb = TestP3dChainSpec::new("1ABC_A", seq)
            .secondary("P00001")
            .try_build()
            .expect("wwpdb chain");
        let afdb = TestP3dChainSpec::afdb("AF-P00001-F1", seq)
            .geometry(TestBackboneGeometry::CylindricalGlobular)
            .try_build()
            .expect("afdb chain");
        let p3d = write_p3d_vault(tmp.path(), "unit", vec![wwpdb, afdb]).expect("write p3d");
        assert_eq!(p3d.index_view().header().num_chains, 2);
    }

    #[test]
    fn globular_lobe_layouts_and_stockholm_preservation_behave_deterministically() {
        assert!(
            build_dense_globular_lobe(0, [0.0; 3], GlobularLobeLayout::SerpentineGrid4x4)
                .is_empty()
        );
        assert_eq!(
            build_dense_globular_lobe(40, [1.0, 2.0, 3.0], GlobularLobeLayout::FoldedGreekKey5x5)
                .len(),
            40
        );

        let seq = "ACDEFGHIKLMNPQRSTVWYACDE";
        let sto = StockholmClusterSpec::deep_cys_preserved("CYSFAM", "P1", seq, &[3]).build();
        for line in sto.lines().filter(|l| l.starts_with("CYSFAM_HOM_")) {
            let member_seq = line
                .split_whitespace()
                .nth(1)
                .expect("member seq")
                .as_bytes();
            assert_eq!(member_seq[1], b'C', "cysteine must be preserved");
            assert_eq!(member_seq[3], b'E', "protected col 3 must be preserved");
        }
        assert_eq!(mutate_ascii("ABCDE", &[(1, b'Z'), (99, b'X')]), "AZCDE");
    }
}
