//! `.p3d` Binary Layout, Zero-Copy Pinned Index View & Cross-Table Join ADTs (`pvault_storage::p3d::format`).

mod selectors;
mod view;

pub use selectors::{
    AccessionDomainQuery, AfdbModelSelector, CertifiedChainJoinWindow, ChainHomologyMatchInput,
    ChainLookupQuery, MAX_EXPRESSION_TAG_TRIM_AA, P3dCanonicalSpan, P3dChainSelector, P3dJoinFlags,
    certify_homologous_chain_window, certify_homologous_chain_window_with_segments,
    find_best_p3d_in_dir, has_structure_file_extension, resolve_companion_p3d_path,
};
pub use view::{MAX_FAST_OPEN_FULL_VALIDATE_CHAINS, P3dPinnedIndexView};

use pvault_3d::SpatialConservationSummaryDto;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::export::ExportTempFactorTrack;
use pvault_3d::hse::PerResidue3dQuality;
use pvault_3d::metrics::FoldSimilarityClass;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_3d::pdb_ingest::{quantize_chain_quality, recompute_quality_scalars_from_slice};
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::types::{
    Canonical, CanonicalPos1, CanonicalSpan0, CanonicalSpan1, CofactorCode, ConformationStateRole,
    ConstructSpan1, ExperimentalResolution, LicenseKind, ModelAtomSpan1, P3dChainId,
    P3dSectionKind, PROVENANCE_BLOCK_OFFSET, PolymerGapRun, RawDisulfidePair, RawRefSeqSegment,
    RawSectionDescriptor, Residue, SeqHash64, SequenceTermini, SidecarHeader, State3Di,
    StructureReleaseDate, StructureSource, TaxId, UNANNOTATED_PLDDT_SENTINEL,
    canonicalize_polymer_gap_runs, dequantize_experimental_bfactor_half,
    elect_primary_ref_accession_flags, polymer_sep_slice,
};
pub use pvault_core::types::{
    ChainLigandEntriesIter, LigandContactEntry, P3dLigandContactInput, RawLigandChemistryDesc,
    RawP3dColumnStats,
};
use serde::{Deserialize, Serialize};

/// Stored 3D conformational ensemble for a sequence (`State 0` reference frame + `States 1..M` sparse deltas).
#[derive(Clone, Debug)]
pub struct StoredEnsemble3D {
    pub state0: AnchoredTorsionFrame,
    pub variant_deltas: Vec<ConformationDelta>,
}

impl StoredEnsemble3D {
    /// Materializes the [`AnchoredTorsionFrame`] for 0-based `state_idx` (`0` = `state0`, `1..=M` = `variant_deltas[state_idx - 1]`).
    pub fn materialize_frame(&self, state_idx: u16) -> anyhow::Result<AnchoredTorsionFrame> {
        if state_idx == 0 {
            return Ok(self.state0.clone());
        }
        let delta_idx = (state_idx as usize) - 1;
        let delta = self.variant_deltas.get(delta_idx).ok_or_else(|| {
            anyhow::anyhow!(
                "Conformation state {} out of range (0..={})",
                state_idx,
                self.variant_deltas.len()
            )
        })?;
        delta.apply(&self.state0)
    }
}

/// Validated 1-based canonical residue coordinate pair (`>= 1`) for local `NeRF` 3D contact/distance measurement (`INV-GEOM-PAIRS-1BASED-1`, `INV-GEOM-COORD-PROJECTION-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidueContactQuery {
    pub r1: CanonicalPos1,
    pub r2: CanonicalPos1,
}

impl ResidueContactQuery {
    #[inline]
    #[must_use]
    pub const fn new(r1: CanonicalPos1, r2: CanonicalPos1) -> Self {
        Self { r1, r2 }
    }

    /// Constructs a validated `1-based` canonical residue contact query (`r1 >= 1 && r2 >= 1`).
    #[inline]
    #[must_use]
    pub const fn from_1based(r1: u16, r2: u16) -> Option<Self> {
        match (CanonicalPos1::new(r1), CanonicalPos1::new(r2)) {
            (Some(p1), Some(p2)) => Some(Self { r1: p1, r2: p2 }),
            _ => None,
        }
    }
}

/// Authoritative 1-based coordinate frame of a [`Geometry3dReportDto`] (`Option<GeometryCoordinateFrame>`
/// is 1 byte via niche optimization; `INV-G3-GEOM-FRAME-TOTALITY`).
///
/// Defaults fail-safe to `Chain1Based` so unmapped experimental PDB chains (including those with
/// missing N-terminal density) and standalone/de-novo structures never falsely claim canonical
/// `UniProt` numbering.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GeometryCoordinateFrame {
    /// Chain-local 1-based residue numbering (unmapped experimental PDB chains, de-novo/custom
    /// backbones, or standalone coordinate frames without canonical `UniProt` mapping).
    #[default]
    #[serde(rename = "chain_1based")]
    Chain1Based = 1,
    /// Canonical `UniProt` 1-based numbering (AFDB models, SIFTS/`PV3DREF1`-mapped PDB chains,
    /// or canonical full-length/domain `UniProt` `.pvault` records).
    #[serde(rename = "canonical_uniprot")]
    CanonicalUniprot = 2,
}

const _: () = assert!(core::mem::size_of::<Option<GeometryCoordinateFrame>>() == 1);

impl GeometryCoordinateFrame {
    /// Canonical wire string representation (`"canonical_uniprot"` or `"chain_1based"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chain1Based => "chain_1based",
            Self::CanonicalUniprot => "canonical_uniprot",
        }
    }
}

/// Local `NeRF` segment distance measurement for a single `1-based` residue pair (`r1, r2`),
/// either intra-chain or cross-chain when `partner` resolves to a single chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResidueContactMeasurementDto {
    pub r1: CanonicalPos1,
    pub r2: CanonicalPos1,
    /// Uppercase 1-letter IUPAC amino acid code at `r1` in the evaluated structure (`INV-G3-GEOM-FRAME-TOTALITY`).
    pub r1_aa: char,
    /// Uppercase 1-letter IUPAC amino acid code at `r2` in the evaluated structure (`INV-G3-GEOM-FRAME-TOTALITY`).
    pub r2_aa: char,
    /// Compact deterministic per-residue 3D site context at `r1` (e.g. `"core,E,pLDDT=96"`,
    /// `"surf,H,B=18.5"`, `"bnd,C"` from exact burial class, Kabsch–Sander DSSP Q3, and quality track).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r1_site: Option<String>,
    /// Compact deterministic per-residue 3D site context at `r2` (same canonical format as `r1_site`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r2_site: Option<String>,
    pub anchor_blocks_decoded: [usize; 2],
    pub ca_ca_angstroms: f32,
    pub cb_cb_angstroms: f32,
    pub contact_8a: bool,
    /// Partner chain label when this pair was measured across chains (`partner` resolved to a single chain).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_chain: Option<String>,
    /// Minimum pairwise distance across canonical modeled heavy atoms (Å, zero Dunbrack synthesis).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_heavy_atom_dist_a: Option<f32>,
    /// Closest heavy atom name on residue `r1` (IUPAC `cif_name`, e.g., `"NE2"`, `"SG"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_atom: Option<String>,
    /// Closest heavy atom name on residue `r2` (IUPAC `cif_name`, e.g., `"OD1"`, `"SG"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_atom: Option<String>,
    /// Katz & Kossiakoff (1986) 5-dihedral disulfide strain energy when BOTH residues are `Cys`
    /// with authentically modeled `chi_1` (`SG`) within covalent `[0.50, 3.50] Å` (`INV-GEOM-DISULFIDE-DSE-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disulfide_dse: Option<pvault_3d::DisulfideStrainEnergyDto>,
}

/// Conformational hinge comparison between State 0 and State 1 ($O(1)$ scalars only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConformationComparisonDto {
    pub compared_states: [usize; 2],
    pub active_hinge_residues: usize,
    pub backbone_rmsd_angstroms: f32,
    #[serde(default)]
    pub superposed_rmsd_angstroms: f32,
    #[serde(default)]
    pub tm_score: f32,
    #[serde(default)]
    pub fold_similarity_class: FoldSimilarityClass,
    #[serde(default)]
    pub global_lddt: f32,
    #[serde(default)]
    pub min_residue_lddt: f32,
}

/// Typed coordinate-projection and selector validation error for 3D geometry evaluation
/// (`INV-GEOM-COORD-PROJECTION-1`).
///
/// Propagates without masking through `VaultService` and short-circuits multi-vault `ByAccession`
/// loops on MCP and REST (`HTTP 400 BadRequest`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeometryCoordError {
    /// Requested 1-based canonical residue position falls outside `[span_start_1based..=span_end_1based]`.
    OutOfCanonicalSpan {
        requested_1based: u16,
        span_start_1based: u16,
        span_end_1based: u16,
    },
    /// Requested 1-based canonical residue position lies inside an unmodeled missing-density
    /// `PolymerGapRun` `[gap_start_1based..=gap_end_1based]`.
    UnmodeledPolymerGap {
        requested_1based: u16,
        gap_start_1based: u16,
        gap_end_1based: u16,
    },
    /// Requested 1-based canonical residue position maps ambiguously to multiple overlapping
    /// segments in a chimeric or tandem-repeat chain (`INV-PV3DREF1-COORD-SAFETY-4`).
    AmbiguousCanonicalPos { requested_1based: u16 },
    /// Requested 1-based residue pair contains an invalid `0` coordinate.
    InvalidPairBounds { r1_1based: u16, r2_1based: u16 },
    /// Invalid or empty `.p3d` chain selector syntax.
    InvalidSelectorSyntax(String),
    /// Invalid inter-chain heavy-atom `interface_cutoff_a` (must be finite in `0.5..=12.0 Å`).
    InvalidInterfaceCutoff(String),
    /// Requested partner chain does not share a compatible biological-assembly, crystallographic
    /// ASU, or staged-complex coordinate frame with the query target.
    IncompatiblePartnerFrame {
        target: String,
        partner: String,
        reason: String,
    },
    /// Homomeric self-partner requested without a non-self Biological Assembly 1 symmetry mate.
    NoPartnerSymmetryMate { target: String, partner: String },
    /// Requested partner chain could not be found in the target entry or staged complex.
    PartnerChainNotFound {
        target: String,
        partner: String,
        available_hint: String,
    },
}

impl core::fmt::Display for GeometryCoordError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfCanonicalSpan {
                requested_1based,
                span_start_1based,
                span_end_1based,
            } => write!(
                f,
                "1-based canonical residue {requested_1based} is outside modeled canonical span {span_start_1based}..={span_end_1based}"
            ),
            Self::UnmodeledPolymerGap {
                requested_1based,
                gap_start_1based,
                gap_end_1based,
            } => write!(
                f,
                "1-based canonical residue {requested_1based} lies inside unmodeled polymer gap {gap_start_1based}..={gap_end_1based}"
            ),
            Self::AmbiguousCanonicalPos { requested_1based } => write!(
                f,
                "1-based canonical residue {requested_1based} maps ambiguously to multiple modeled segments in a chimeric or tandem-repeat chain"
            ),
            Self::InvalidPairBounds {
                r1_1based,
                r2_1based,
            } => write!(
                f,
                "Invalid 1-based residue pair ({r1_1based}, {r2_1based}): positions must be >= 1"
            ),
            Self::InvalidSelectorSyntax(sel) => {
                write!(f, "Invalid or empty .p3d chain selector '{sel}'")
            }
            Self::InvalidInterfaceCutoff(raw) => write!(
                f,
                "Invalid interface_cutoff_a '{raw}'; expected a finite distance in 0.5..=12.0 A"
            ),
            Self::IncompatiblePartnerFrame {
                target,
                partner,
                reason,
            } => write!(
                f,
                "Partner '{partner}' does not share a compatible 3D coordinate frame with '{target}': {reason}"
            ),
            Self::NoPartnerSymmetryMate { target, partner } => write!(
                f,
                "No non-self Biological Assembly 1 symmetry mate found for homomeric partner '{partner}' of '{target}'"
            ),
            Self::PartnerChainNotFound {
                target,
                partner,
                available_hint,
            } => {
                if available_hint.is_empty() {
                    write!(
                        f,
                        "Partner chain '{partner}' not found for target structure '{target}'"
                    )
                } else {
                    write!(
                        f,
                        "Partner chain '{partner}' not found for target structure '{target}' ({available_hint})"
                    )
                }
            }
        }
    }
}

impl std::error::Error for GeometryCoordError {}

/// Complete 3D geometry & conformational flexibility report returned by `VaultService::measure_3d_geometry`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Geometry3dReportDto {
    pub seq_id: u32,
    pub accession: String,
    /// Full canonical sequence length when known (falling back to `modeled_len` when unannotated;
    /// always `>= modeled_len`, `INV-GEOM-SEQ-LEN-PARITY-1`).
    pub seq_len: usize,
    /// Exact number of modeled 3D backbone residues in the evaluated structure (`<= seq_len`,
    /// `INV-GEOM-SEQ-LEN-PARITY-1`).
    #[serde(default)]
    pub modeled_len: usize,
    #[serde(default)]
    pub coordinate_frame: GeometryCoordinateFrame,
    #[serde(default)]
    pub canonical_span: Option<CanonicalSpan1>,
    pub anchor_stride: usize,
    pub pair_distances: Vec<ResidueContactMeasurementDto>,
    pub state3di_prefix_32: String,
    pub conformation_comparison: Option<ConformationComparisonDto>,
    #[serde(default)]
    pub spatial_conservation: Option<SpatialConservationSummaryDto<Canonical>>,
    #[serde(default)]
    pub bound_cofactors: Vec<String>,
    /// `1-based` canonical residue positions (`origin_0based + polymer_offset_0based(canon_gap_runs, atom_idx0) + 1`)
    /// on the resolved 3D chain within `<= 4.5 Å` of any bound cofactor (`INV-GEOM-COORD-PROJECTION-1`).
    #[serde(default)]
    pub cofactor_contact_positions: Vec<CanonicalPos1>,
    /// Explicit constellation query outcome (`None` when not queried; `Some(true)` on `>= 1` ranked match;
    /// `Some(false)` on `0` matches, guaranteeing `constellation_matches: []` is never silently elided).
    #[serde(default)]
    pub constellation_matched: Option<bool>,
    #[serde(default)]
    pub constellation_matches: Vec<pvault_3d::ConstellationConstraintMatchDto<Canonical>>,
    /// Up to 2 runner-up distinct ranked constellation assignments (`INV-3D-CONSTELLATION-RANKED-SINGLE-1`).
    #[serde(default)]
    pub constellation_alternatives: Vec<Vec<pvault_3d::ConstellationConstraintMatchDto<Canonical>>>,
    /// Canonicalized polymer chain-break & missing-density runs (`1 <= atom_idx < seq_len`,
    /// omitted when empty) mapping `ModelAtomIdx0` indices onto polymer offsets (`INV-3D-4SURFACE-PARITY-7`).
    #[serde(default)]
    pub polymer_gap_runs: Vec<PolymerGapRun>,
    /// Compact 1-based canonical unresolved residue intervals (`[start_1based, end_1based]` / `missing_len`)
    /// derived from `polymer_gap_runs` (omitted when empty).
    #[serde(default)]
    pub unresolved_spans: Vec<pvault_3d::UnresolvedPolymerSpanDto>,
    /// Resolved partner selector (`"*"` or partner accession/chain label) when inter-chain geometry was queried.
    #[serde(default)]
    pub partner_accession: Option<String>,
    /// Heavy-atom contact cutoff (Å, `0.5..=12.0`) used for inter-chain contact scanning.
    #[serde(default)]
    pub interface_cutoff_a: Option<f32>,
    /// Exact modeled heavy-atom inter-chain contacts sorted by `(min_heavy_atom_dist_a, partner_chain, r_self_1based, r_partner_1based)`.
    #[serde(default)]
    pub interchain_contacts: Vec<pvault_3d::InterchainHeavyAtomContactDto>,
    /// Total inter-chain contacts detected prior to inline MCP truncation (`Some(0)` when partner scanned with 0 contacts).
    #[serde(default)]
    pub total_interchain_contacts: Option<usize>,
    /// `true` when `interchain_contacts` was truncated inline to stay within the MCP `< 16,384 B` ceiling (`INV-5.1`).
    #[serde(default)]
    pub interchain_contacts_truncated: bool,
    /// Paged `pvault://artifact/r_*` URI containing the complete lossless inter-chain contact table when spilled on MCP.
    #[serde(default)]
    pub interchain_contacts_artifact_uri: Option<String>,
}

impl Geometry3dReportDto {
    /// Applies ranked single-target constellation evaluation results (`INV-3D-CONSTELLATION-RANKED-SINGLE-1`).
    pub fn set_constellation_evaluation(
        &mut self,
        ranked: Vec<Vec<pvault_3d::ConstellationConstraintMatchDto<Canonical>>>,
    ) {
        let mut iter = ranked.into_iter();
        if let Some(primary) = iter.next() {
            self.constellation_matched = Some(true);
            self.constellation_matches = primary;
            self.constellation_alternatives = iter.collect();
        } else {
            self.constellation_matched = Some(false);
            self.constellation_matches.clear();
            self.constellation_alternatives.clear();
        }
    }
}

impl Serialize for Geometry3dReportDto {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Geometry3dReportWire<'a> {
            seq_id: u32,
            accession: &'a str,
            seq_len: usize,
            modeled_len: usize,
            coordinate_frame: GeometryCoordinateFrame,
            #[serde(skip_serializing_if = "Option::is_none")]
            canonical_span: Option<CanonicalSpan1>,
            anchor_stride: usize,
            pair_distances: &'a [ResidueContactMeasurementDto],
            state3di_prefix_32: &'a str,
            conformation_comparison: &'a Option<ConformationComparisonDto>,
            #[serde(skip_serializing_if = "Option::is_none")]
            spatial_conservation: &'a Option<SpatialConservationSummaryDto<Canonical>>,
            #[serde(skip_serializing_if = "slice_is_empty")]
            bound_cofactors: &'a [String],
            #[serde(skip_serializing_if = "slice_is_empty")]
            cofactor_contact_positions: &'a [CanonicalPos1],
            #[serde(skip_serializing_if = "Option::is_none")]
            constellation_matched: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            constellation_matches:
                Option<&'a [pvault_3d::ConstellationConstraintMatchDto<Canonical>]>,
            #[serde(skip_serializing_if = "slice_is_empty")]
            constellation_alternatives:
                &'a [Vec<pvault_3d::ConstellationConstraintMatchDto<Canonical>>],
            #[serde(skip_serializing_if = "slice_is_empty")]
            polymer_gap_runs: &'a [PolymerGapRun],
            #[serde(skip_serializing_if = "slice_is_empty")]
            unresolved_spans: &'a [pvault_3d::UnresolvedPolymerSpanDto],
            #[serde(skip_serializing_if = "Option::is_none")]
            partner_accession: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            interface_cutoff_a: Option<f32>,
            #[serde(skip_serializing_if = "slice_is_empty")]
            interchain_contacts: &'a [pvault_3d::InterchainHeavyAtomContactDto],
            #[serde(skip_serializing_if = "Option::is_none")]
            total_interchain_contacts: Option<usize>,
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            interchain_contacts_truncated: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            interchain_contacts_artifact_uri: Option<&'a str>,
        }

        const fn slice_is_empty<T>(s: &&[T]) -> bool {
            s.is_empty()
        }

        let show_matches =
            self.constellation_matched.is_some() || !self.constellation_matches.is_empty();
        Geometry3dReportWire {
            seq_id: self.seq_id,
            accession: &self.accession,
            seq_len: self.seq_len,
            modeled_len: if self.modeled_len == 0 {
                self.seq_len
            } else {
                self.modeled_len
            },
            coordinate_frame: self.coordinate_frame,
            canonical_span: self.canonical_span,
            anchor_stride: self.anchor_stride,
            pair_distances: &self.pair_distances,
            state3di_prefix_32: &self.state3di_prefix_32,
            conformation_comparison: &self.conformation_comparison,
            spatial_conservation: &self.spatial_conservation,
            bound_cofactors: &self.bound_cofactors,
            cofactor_contact_positions: &self.cofactor_contact_positions,
            constellation_matched: self.constellation_matched,
            constellation_matches: show_matches.then_some(self.constellation_matches.as_slice()),
            constellation_alternatives: &self.constellation_alternatives,
            polymer_gap_runs: &self.polymer_gap_runs,
            unresolved_spans: &self.unresolved_spans,
            partner_accession: self.partner_accession.as_deref(),
            interface_cutoff_a: self.interface_cutoff_a,
            interchain_contacts: &self.interchain_contacts,
            total_interchain_contacts: self.total_interchain_contacts,
            interchain_contacts_truncated: self.interchain_contacts_truncated,
            interchain_contacts_artifact_uri: self.interchain_contacts_artifact_uri.as_deref(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for Geometry3dReportDto {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("Geometry3dReportDto")
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("pvault_storage::p3d::Geometry3dReportDto")
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        // Mirrors `Geometry3dReportWire` exactly (custom `Serialize` skips empty vecs & None options).
        let coord_frame = generator.subschema_for::<GeometryCoordinateFrame>();
        let span1 = generator.subschema_for::<Option<CanonicalSpan1>>();
        let pair_item = generator.subschema_for::<ResidueContactMeasurementDto>();
        let conf_cmp = generator.subschema_for::<Option<ConformationComparisonDto>>();
        let spatial = generator.subschema_for::<Option<SpatialConservationSummaryDto<Canonical>>>();
        let pos1 = generator.subschema_for::<CanonicalPos1>();
        let const_match =
            generator.subschema_for::<pvault_3d::ConstellationConstraintMatchDto<Canonical>>();
        let gap_run = generator.subschema_for::<PolymerGapRun>();
        let unresolved_span = generator.subschema_for::<pvault_3d::UnresolvedPolymerSpanDto>();
        let interchain_contact =
            generator.subschema_for::<pvault_3d::InterchainHeavyAtomContactDto>();
        schemars::json_schema!({
            "type": "object",
            "required": [
                "seq_id",
                "accession",
                "seq_len",
                "modeled_len",
                "coordinate_frame",
                "anchor_stride",
                "pair_distances",
                "state3di_prefix_32"
            ],
            "properties": {
                "seq_id": { "type": "integer", "minimum": 0 },
                "accession": { "type": "string" },
                "seq_len": { "type": "integer", "minimum": 0 },
                "modeled_len": { "type": "integer", "minimum": 0 },
                "coordinate_frame": coord_frame,
                "canonical_span": span1,
                "anchor_stride": { "type": "integer", "minimum": 0 },
                "pair_distances": { "type": "array", "items": pair_item },
                "state3di_prefix_32": { "type": "string" },
                "conformation_comparison": conf_cmp,
                "spatial_conservation": spatial,
                "bound_cofactors": { "type": "array", "items": { "type": "string" } },
                "cofactor_contact_positions": { "type": "array", "items": pos1 },
                "constellation_matched": { "type": ["boolean", "null"] },
                "constellation_matches": { "type": "array", "items": const_match },
                "constellation_alternatives": {
                    "type": "array",
                    "items": { "type": "array", "items": const_match }
                },
                "polymer_gap_runs": { "type": "array", "items": gap_run },
                "unresolved_spans": { "type": "array", "items": unresolved_span },
                "partner_accession": { "type": ["string", "null"] },
                "interface_cutoff_a": { "type": ["number", "null"] },
                "interchain_contacts": { "type": "array", "items": interchain_contact },
                "total_interchain_contacts": { "type": ["integer", "null"], "minimum": 0 },
                "interchain_contacts_truncated": { "type": "boolean" },
                "interchain_contacts_artifact_uri": { "type": ["string", "null"] }
            }
        })
    }
}

/// 8-byte magic signature identifying a `.p3d` v2.0 (`PVAULT32`) Columnar 3D Structural Sidecar (`INV-P3-SOA-3D`).
pub const P3D_MAGIC: [u8; 8] = *b"PVAULT32";

/// Current `.p3d` binary format version (`7`: `PV3DSOA4` 128-byte 64-bit `SoA` sub-arena offsets +
/// `PV3DSSB1` authoritative mmCIF `_struct_conn` / PDB `SSBOND` sub-arena + `PV3DCOF2`
/// `direct_metal_contact_positions` + 64-byte `PV3DGAP1` + `PV3DASM2` + `PV3DREF1`).
pub const P3D_VERSION: u8 = 7;

/// Byte offset inside Section 0 (`32 KiB`) where `RawP3dHeader` starts immediately after the 64-byte `SidecarHeader`.
pub const P3D_HEADER_OFFSET: usize = core::mem::size_of::<SidecarHeader>();

/// Flag bit 0 in `RawP3dHeader::flags` indicating 5-bit packed `Residue` sequences are available via the companion `core.p1d`.
pub const P3D_FLAG_HAS_PACKED_RESIDUES: u64 = 1 << 0;

/// Section 0 Fixed Header for a `.p3d` Structural Vault (`stored at offset 64 in a 32 KiB 4096B-aligned section`).
///
/// Preserves the exact byte offsets of `section_descriptors[0..6]` (`40..184`) and
/// `global_rans_cdfs` (`184..16696`), appending `syncmer_3di_descriptor` at offset `16696..16720`
/// (`INV-P3D-3DI-SYNCMER-SHORTLIST-1`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dHeader {
    pub magic: [u8; 8],
    pub version: u8,
    pub pad: [u8; 7],
    pub flags: u64,
    pub num_chains: u64,
    pub num_conformations: u64,
    pub section_descriptors: [RawSectionDescriptor; P3dSectionKind::PRIMARY_DESCRIPTOR_COUNT],
    pub global_rans_cdfs: FrozenStaticCdfTables,
    pub syncmer_3di_descriptor: RawSectionDescriptor,
}

const _: () =
    assert!(P3D_HEADER_OFFSET + core::mem::size_of::<RawP3dHeader>() <= PROVENANCE_BLOCK_OFFSET);

impl RawP3dHeader {
    /// Byte length of legacy `6`-section `RawP3dHeader` without `syncmer_3di_descriptor`.
    pub const LEGACY_BYTE_LEN: usize =
        core::mem::size_of::<Self>() - core::mem::size_of::<RawSectionDescriptor>();

    #[inline]
    #[must_use]
    pub const fn descriptor(&self, kind: P3dSectionKind) -> &RawSectionDescriptor {
        match kind {
            P3dSectionKind::Syncmer3DiIndex => &self.syncmer_3di_descriptor,
            _ => &self.section_descriptors[kind.as_usize()],
        }
    }

    #[inline]
    pub const fn descriptor_mut(&mut self, kind: P3dSectionKind) -> &mut RawSectionDescriptor {
        match kind {
            P3dSectionKind::Syncmer3DiIndex => &mut self.syncmer_3di_descriptor,
            _ => &mut self.section_descriptors[kind.as_usize()],
        }
    }
}

/// 64-byte Tail Footer appended at the end of a `.p3d` file.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dFooter {
    pub magic: [u8; 8],
    pub index_total_bytes: u64,
    pub num_chains: u64,
    pub num_conformations: u64,
    pub header_crc32c: u32,
    pub footer_crc32c: u32,
    pub reserved: [u8; 24],
}

const _: () = assert!(core::mem::size_of::<RawP3dFooter>() == 64);

/// Byte prefix length of [`RawP3dFooter`] covered by `footer_crc32c` (`offset_of!(RawP3dFooter, footer_crc32c)`).
pub const RAW_P3D_FOOTER_CRC_BYTES: usize = core::mem::offset_of!(RawP3dFooter, footer_crc32c);
const _: () = assert!(RAW_P3D_FOOTER_CRC_BYTES == 36);

/// Computes the Section 0 Header CRC32C for a `RawP3dHeader` with `section_descriptors[0].crc32c` zeroed.
///
/// Honors `section_descriptors[0].byte_len` when set to `LEGACY_BYTE_LEN` (`16,688` bytes) for
/// backwards compatibility with pre-existing `6`-section `.p3d` vaults.
#[must_use]
pub fn compute_p3d_header_crc32c(header: &RawP3dHeader) -> u32 {
    let mut copy = *header;
    let recorded_len = usize::try_from(copy.descriptor(P3dSectionKind::Header).byte_len).ok();
    copy.descriptor_mut(P3dSectionKind::Header).crc32c = 0;
    let raw_bytes = bytemuck::bytes_of(&copy);
    let active_len = if recorded_len == Some(RawP3dHeader::LEGACY_BYTE_LEN) {
        RawP3dHeader::LEGACY_BYTE_LEN
    } else {
        raw_bytes.len()
    };
    crc32c::crc32c(&raw_bytes[..active_len])
}

/// Closed sum type specifying how a 1D sequence queries the orthogonal `.p3d` Structural Vault.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CrossTableJoinKey<'a> {
    /// Content-addressed 64-bit sequence hash match (`O(log N)` binary search over `ChainJoinDir`).
    BySeqHash(SeqHash64),
    /// Content-addressed 64-bit sequence hash match restricted to an overlapping `CanonicalSpan0`.
    BySeqHashAndSpan {
        hash: SeqHash64,
        span: CanonicalSpan0,
    },
    /// Front-coded accession lookup (`O(log(N/128))`) via `.p3d` Section 4 (`ChainMetadataArena`).
    ByAccession(&'a str),
}

/// Closed sum type identifying where `VaultService` resolved a 3D conformational ensemble
/// (`INV-AUTHENTIC-3D-ONLY`, `INV-INLINE-3D-NO-P3D-ALIAS-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EnsembleResolutionSource {
    /// Cross-table join against an orthogonal `.p3d` Structural Vault (`chain_id`).
    LinkedStructureVault { chain_id: P3dChainId },
    /// In-memory parsed `.pdb`/`.cif` structure (inline upload, local workspace file, or `@s_xxxx`
    /// staged handle) with no backing `.p3d` archive chain ID (`INV-INLINE-3D-NO-P3D-ALIAS-2`).
    InlineStructure,
}

const _: () = assert!(core::mem::size_of::<EnsembleResolutionSource>() == 4);

/// Closed filter for `.p3d` structural template origin (`INV-CF-EXP-TEMPLATES-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum P3dSourceFilter {
    /// Include all `.p3d` conformations (`WwPdb`, `AfdbSwissProt`, `AfdbProteome`, etc.).
    #[default]
    AllSources = 0,
    /// Restrict strictly to experimental structural biology entries (`StructureSource::WwPdb`).
    ExperimentalOnly = 1,
}

impl P3dSourceFilter {
    #[inline]
    #[must_use]
    pub const fn accepts(self, src: Option<StructureSource>) -> bool {
        match self {
            Self::AllSources => true,
            Self::ExperimentalOnly => match src {
                Some(s) => s.is_experimental(),
                None => false,
            },
        }
    }
}

/// Variant conformation state (`States 1..M`) attached to a `P3dChainInput`.
#[derive(Clone, Debug)]
pub struct P3dVariantInput {
    pub delta: ConformationDelta,
    pub condition_dict_id: u16,
    pub source: StructureSource,
    /// Modality-tagged scalar quality matching Section 4 Column `0` (`0..=100` predicted `mean_plddt`,
    /// `255` unannotated predicted, `0` unannotated/NMR experimental, `1..=255` positive `0.5 Å²` `mean_bfactor_h`).
    pub mean_quality_q: u8,
}

/// Complete domain input record for adding a 3D structural chain to [`StructureVaultWriter`].
#[derive(Clone, Debug)]
pub struct P3dChainInput {
    pub accession: String,
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub residues: Vec<Residue>,
    pub span: CanonicalSpan0,
    pub resolution: Option<ExperimentalResolution>,
    pub source: StructureSource,
    /// Modality-tagged Section 4 Column `0` scalar (`mean_plddt_q` in `0..=100` or `255` for predicted;
    /// `mean_bfactor_h` in `0..=255` for experimental).
    pub col0_quality_q: u8,
    /// Modality-tagged Section 4 Column `1` worst-case scalar (`min_plddt_q` in `0..=100` or `255` for predicted;
    /// `max_bfactor_h` in `0..=255` for experimental).
    pub col1_worst_quality_q: u8,
    pub states_3di: Vec<State3Di>,
    pub state0_frame: AnchoredTorsionFrame,
    pub variants: Vec<P3dVariantInput>,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
}

impl P3dChainInput {
    /// Computes the canonical `SeqHash64` for this chain's ungapped `residues`.
    #[inline]
    #[must_use]
    pub fn seq_hash(&self) -> SeqHash64 {
        SeqHash64::compute(&self.residues)
    }
}

/// Decoded metadata and conformational ensemble resolved from a `.p3d` chain (`INV-P3D-PER-RESIDUE-CONFIDENCE`).
#[derive(Clone, Debug)]
pub struct ResolvedP3dChain {
    pub chain_id: P3dChainId,
    pub accession: String,
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub seq_hash: SeqHash64,
    pub span: CanonicalSpan0,
    pub full_chain_len: u16,
    /// Crystallized construct `SEQRES` full polymer length persisted on `State 0`
    /// `RawConformationEntry::reserved[3..5]` (`0` when unannotated, legacy `.p3d`, or predicted).
    pub seqres_full_len: u16,
    /// Crystallized construct N-terminal unmodeled `SEQRES` overhang (`0` when unannotated or sliced).
    pub seqres_n_lead: u16,
    /// Derived crystallized construct C-terminal unmodeled `SEQRES` overhang
    /// (`seqres_full_len - (seqres_n_lead + polymer_span_len)`, `0` when unannotated or sliced).
    pub seqres_c_tail: u16,
    /// Biological N/C-terminus intactness resolved from `companion_p1d` (`INV-TERMINUS-PROVENANCE-1`).
    pub termini: SequenceTermini,
    /// Annotated predicted chain `mean_plddt` (`0..=100`); `None` for experimental and coordinate-only (`255`) chains.
    pub mean_plddt: Option<u8>,
    /// Annotated experimental chain `mean_b_factor` ($\text{\AA}^2$); `None` for predicted and Solution NMR (`0`) chains.
    pub mean_b_factor: Option<f32>,
    pub col0_quality_q: u8,
    pub col1_worst_quality_q: u8,
    pub resolution: Option<ExperimentalResolution>,
    /// Authentic initial public release date persisted in Section 4 (`PV3DSOA3`, `None` when unknown).
    pub release_date: Option<StructureReleaseDate>,
    pub source: StructureSource,
    pub license: LicenseKind,
    pub residues: Vec<Residue>,
    pub state_roles: Vec<ConformationStateRole>,
    pub states_3di: Vec<State3Di>,
    pub ensemble: StoredEnsemble3D,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
    /// Per-ligand contact & heavy-atom donor chemistry entries loaded from Section 4 `PV3DCOF2`
    /// (empty on apo chains).
    pub ligand_contacts: Vec<P3dLigandContactInput>,
    /// Authoritative intra-chain covalent disulfide pairs loaded from Section 4 `PV3DSSB1`
    /// (`ModelAtomIdx0`, `res_i < res_j`; empty on AFDB and disulfide-free chains).
    pub disulfide_pairs: Vec<RawDisulfidePair>,
    /// Authoritative inter-chain (including symmetry-mate homodimer) disulfide Cys positions
    /// loaded from Section 4 `PV3DSSB1` (`ModelAtomIdx0`; empty on AFDB and disulfide-free chains).
    pub interchain_disulfide_positions: Vec<u16>,
    /// Optional piecewise-affine `PV3DREF1` canonical reference segments for chimeric chains
    /// (empty for the ~99.5% of single-monotonic-reference chains).
    pub ref_segments: Vec<RawRefSeqSegment>,
}

fn clip_ref_segments_to_range(
    ref_segments: &[RawRefSeqSegment],
    pre_gaps: &[PolymerGapRun],
    range: &core::ops::Range<usize>,
) -> Option<Vec<RawRefSeqSegment>> {
    let mut clipped = Vec::new();
    for seg in ref_segments {
        let seg_s = usize::from(seg.chain_atom_start);
        let seg_e = usize::from(seg.chain_atom_end);
        let ov_s = seg_s.max(range.start);
        let ov_e = seg_e.min(range.end);
        if ov_s >= ov_e {
            continue;
        }
        let delta_start = u16::try_from(polymer_sep_slice(pre_gaps, seg_s, ov_s)).ok()?;
        let new_ref_start = seg.ref_start_1based.checked_add(delta_start)?;
        let span_poly = u16::try_from(polymer_sep_slice(pre_gaps, ov_s, ov_e - 1)).ok()?;
        let new_ref_end = new_ref_start.checked_add(span_poly)?;
        clipped.push(RawRefSeqSegment {
            ref_accession: seg.ref_accession,
            chain_atom_start: u16::try_from(ov_s - range.start).ok()?,
            chain_atom_end: u16::try_from(ov_e - range.start).ok()?,
            ref_start_1based: new_ref_start,
            ref_end_1based: new_ref_end,
            flags: 0,
            reserved: [0; 7],
        });
    }
    elect_primary_ref_accession_flags(&mut clipped);
    Some(clipped)
}

impl ResolvedP3dChain {
    /// Slices this resolved chain to a 0-based sub-range `range`, preserving `full_chain_len`
    /// and recomputing modality-pure domain scalars (`mean_plddt` / `mean_b_factor`) from the
    /// sliced `state0.quality_q` sub-range when present so cropped disordered tails never
    /// contaminate sub-domain summaries (`INV-P3D-PER-RESIDUE-CONFIDENCE`).
    pub fn slice_to_range(&mut self, range: core::ops::Range<usize>) -> bool {
        let full_len = self.span.len();
        if range.start >= range.end || range.end > full_len || self.residues.len() != full_len {
            return false;
        }
        let slice_len = range.end - range.start;

        let Ok((sliced_residues, sliced_state0)) = self
            .ensemble
            .state0
            .slice_domain(&self.residues, range.clone())
        else {
            return false;
        };
        let Ok(len_u16) = u16::try_from(slice_len) else {
            return false;
        };
        let (new_span, clipped_ref_segments) = if self.ref_segments.is_empty() {
            let start_offset_u32 = self.ensemble.state0.polymer_offset_0based(range.start);
            let Ok(start_offset_u16) = u16::try_from(start_offset_u32) else {
                return false;
            };
            let Some(start_pos) = self.span.start().get().checked_add(start_offset_u16) else {
                return false;
            };
            let Some(span) = CanonicalSpan0::from_raw(start_pos, len_u16) else {
                return false;
            };
            (span, None)
        } else {
            let pre_gaps = canonicalize_polymer_gap_runs(&self.ensemble.state0.gap_runs, full_len);
            let Some(clipped) =
                clip_ref_segments_to_range(&self.ref_segments, pre_gaps.as_ref(), &range)
            else {
                return false;
            };
            let span_start0 = if clipped.len() == 1
                && clipped[0].chain_atom_start == 0
                && usize::from(clipped[0].chain_atom_end) == slice_len
            {
                clipped[0].ref_start_1based.saturating_sub(1)
            } else {
                0
            };
            let Some(span) = CanonicalSpan0::from_raw(span_start0, len_u16) else {
                return false;
            };
            (span, Some(clipped))
        };
        self.termini = self
            .termini
            .slice_subrange(range.start, range.end, full_len);
        if range.start > 0 {
            self.seqres_n_lead = 0;
        }
        if range.end < full_len {
            self.seqres_c_tail = 0;
        }
        if range.start > 0 || range.end < full_len {
            self.seqres_full_len = 0;
        }
        self.span = new_span;
        if let Some(clipped) = clipped_ref_segments {
            self.ref_segments = clipped;
        }
        self.residues = sliced_residues;
        if self.states_3di.len() >= range.end {
            self.states_3di = self.states_3di[range.clone()].to_vec();
        }
        self.rebase_slice_contacts_and_disulfides(range.start, range.end);
        self.ensemble.state0 = sliced_state0;
        self.recompute_sliced_quality();
        self.ensemble.variant_deltas.clear();
        self.state_roles.truncate(1);
        if let Some(first_role) = self.state_roles.first_mut() {
            *first_role = ConformationStateRole::ReferenceState0 {
                residue_len: new_span.len_nonzero(),
            };
        }
        true
    }

    fn rebase_slice_contacts_and_disulfides(&mut self, range_start: usize, range_end: usize) {
        let start_u16 = u16::try_from(range_start).unwrap_or(0);
        let end_u16 = u16::try_from(range_end).unwrap_or(0);
        let rebase_vec = |vals: &[u16]| -> Vec<u16> {
            vals.iter()
                .copied()
                .filter(|&pos| pos >= start_u16 && pos < end_u16)
                .map(|pos| pos - start_u16)
                .collect()
        };
        self.cofactor_contact_positions = rebase_vec(&self.cofactor_contact_positions);
        if !self.ligand_contacts.is_empty() {
            self.ligand_contacts.retain_mut(|lig| {
                let originally_empty = lig.contact_positions.is_empty();
                lig.contact_positions = rebase_vec(&lig.contact_positions);
                lig.direct_metal_contact_positions =
                    rebase_vec(&lig.direct_metal_contact_positions);
                originally_empty || !lig.contact_positions.is_empty()
            });
            self.bound_cofactors
                .retain(|code| self.ligand_contacts.iter().any(|lig| lig.code == *code));
        }
        self.disulfide_pairs = self
            .disulfide_pairs
            .iter()
            .copied()
            .filter(|p| p.res_i >= start_u16 && p.res_j < end_u16)
            .map(|p| RawDisulfidePair {
                res_i: p.res_i - start_u16,
                res_j: p.res_j - start_u16,
            })
            .collect();
        self.interchain_disulfide_positions = rebase_vec(&self.interchain_disulfide_positions);
    }

    fn recompute_sliced_quality(&mut self) {
        if self.ensemble.state0.quality_q.is_empty() {
            return;
        }
        let is_exp = self.source.is_experimental();
        let (dom_plddt, dom_bfactor) =
            recompute_quality_scalars_from_slice(&self.ensemble.state0.quality_q, is_exp);
        self.mean_plddt = dom_plddt;
        self.mean_b_factor = dom_bfactor;
        if is_exp {
            let raw_b: Vec<f32> = self
                .ensemble
                .state0
                .quality_q
                .iter()
                .map(|&q| dequantize_experimental_bfactor_half(q).unwrap_or(0.0))
                .collect();
            let qq = quantize_chain_quality(&raw_b, None, true);
            self.col0_quality_q = qq.col0_mean_q;
            self.col1_worst_quality_q = qq.col1_worst_q;
        } else {
            self.col0_quality_q = dom_plddt.unwrap_or(UNANNOTATED_PLDDT_SENTINEL);
            self.col1_worst_quality_q = self
                .ensemble
                .state0
                .quality_q
                .iter()
                .copied()
                .filter(|&q| q <= 100)
                .min()
                .unwrap_or(UNANNOTATED_PLDDT_SENTINEL);
        }
    }

    /// Rebases `self.span` onto `origin_0based` (preserving `self.span.len()`) and clears any
    /// multi-segment `PV3DREF1` mapping so single-segment linear slices report tag-free canonical
    /// coordinates (`INV-GEOM-COORD-PROJECTION-1`).
    #[inline]
    pub fn set_canonical_origin_0based(&mut self, origin_0based: u16) -> bool {
        let Some(new_span) = CanonicalSpan0::from_raw(origin_0based, self.span.len_u16()) else {
            return false;
        };
        self.span = new_span;
        self.ref_segments.clear();
        true
    }

    /// Returns the authentic per-residue `pLDDT` array (`0..=100`) strictly for predicted chains
    /// with persisted `State 0` `quality_q` (`None` for experimental and unannotated chains).
    #[must_use]
    pub fn per_residue_plddt(&self) -> Option<Vec<u8>> {
        if !self.source.is_experimental() && !self.ensemble.state0.quality_q.is_empty() {
            Some(self.ensemble.state0.quality_q.clone())
        } else {
            None
        }
    }

    /// Returns the authentic per-residue Debye-Waller $B$-factor array ($\text{\AA}^2$, with `0.0`
    /// at unrefined `q_i == 0` positions) strictly for experimental chains with persisted `quality_q`
    /// (`None` for predicted and Solution NMR elided chains).
    #[must_use]
    pub fn per_residue_b_factor(&self) -> Option<Vec<f32>> {
        if self.source.is_experimental() && !self.ensemble.state0.quality_q.is_empty() {
            Some(
                self.ensemble
                    .state0
                    .quality_q
                    .iter()
                    .map(|&q| dequantize_experimental_bfactor_half(q).unwrap_or(0.0))
                    .collect(),
            )
        } else {
            None
        }
    }

    /// Borrows the modality-pure [`PerResidue3dQuality`] view over `self.ensemble.state0.quality_q`.
    #[inline]
    #[must_use]
    pub fn quality_track(&self) -> PerResidue3dQuality<'_> {
        PerResidue3dQuality::from_quality_q(
            self.source.is_experimental(),
            &self.ensemble.state0.quality_q,
        )
    }

    /// Builds an [`ExportTempFactorTrack`] for `.pdb` / `.cif` export over `frame`.
    #[inline]
    #[must_use]
    pub fn export_temp_factors<'a>(
        &'a self,
        frame: &'a AnchoredTorsionFrame,
    ) -> ExportTempFactorTrack<'a> {
        ExportTempFactorTrack::from_frame_and_scalars(
            frame,
            self.source.is_experimental(),
            self.mean_plddt,
            self.mean_b_factor,
        )
    }
}

/// Maximum number of linked sibling `.p3d` chains materialized per resolved 3D scene (`INV-P3D-LINKED-CHAINS-BOUNDED`).
pub const MAX_LINKED_P3D_CHAINS: usize = 32;

/// Closed coverage-tier discriminator ranking candidate `.p3d` chains relative to a target or
/// reference protein length (`INV-P3D-COVERAGE-TIER-PRIORITY`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChainCoverageTier {
    /// Covers `>= 80%` of the target/reference sequence length (`span_len * 5 >= ref_len * 4`),
    /// or no reference length is specified.
    FullOrNearFull = 0,
    /// Covers `[33.3%, 80%)` of the target/reference sequence length (`span_len * 3 >= ref_len`)
    /// and has at least `40` residues when `ref_len >= 80` (representing a folded structural domain).
    FoldedDomain = 1,
    /// Short peptide co-crystal or low-coverage fragment (`< 33.3%` or `< 40` residues when `ref_len >= 80`).
    PeptideFragment = 2,
}

impl ChainCoverageTier {
    /// Classifies `span_len` against an optional reference protein/domain length `ref_len`.
    #[inline]
    #[must_use]
    pub const fn from_lengths(span_len: u16, ref_len: Option<u16>) -> Self {
        match ref_len {
            Some(tl) if tl > 0 => {
                let s = span_len as u32;
                let t = tl as u32;
                if s * 5 >= t * 4 {
                    Self::FullOrNearFull
                } else if s * 3 >= t && (s >= 40 || t < 80) {
                    Self::FoldedDomain
                } else {
                    Self::PeptideFragment
                }
            }
            _ => Self::FullOrNearFull,
        }
    }
}

/// 5-level effective structural accuracy tier decoupling atomic geometry quality from experimental
/// vs. predicted origin (`INV-3D-TEMPLATE-TIER-RANK-1`, `INV-P3D-COVERAGE-TIER-PRIORITY`):
/// `HighResExperimental (<= 2.50 Å) < MediumResExperimental (2.51..3.20 Å) < HighConfidencePredicted (pLDDT >= 70) < UsableSidechainLowResOrNmrExperimental (3.21..3.50 Å / NMR) < UnresolvedSidechainLowResExperimental (> 3.50 Å) < LowConfidencePredicted (pLDDT < 70)`.
///
/// Strictly runtime-only ranking enum (never persisted on disk in `.p3d`; `re_ingest_required = false`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StructuralAccuracyTier {
    /// High-resolution experimental X-ray / Cryo-EM (`0 < resolution <= 2.50 Å`).
    HighResExperimental = 0,
    /// Medium-resolution experimental X-ray / Cryo-EM (`2.50 < resolution <= 3.20 Å`).
    MediumResExperimental = 1,
    /// High-confidence predicted model (AFDB / `AlphaFold` / Boltz / `ESMFold`, `mean_plddt >= 70`).
    HighConfidencePredicted = 2,
    /// Experimental structure with usable sidechain authority (`3.20 < resolution <= 3.50 Å` or
    /// NMR / unannotated `res == 0`, e.g., `1XQ8_A`; Pintilie et al. 2020).
    UsableSidechainLowResOrNmrExperimental = 3,
    /// Low-resolution experimental cryo-EM / X-ray (`> 3.50 Å`, e.g., `6KN8_P`, `7UTL_a`) where
    /// sidechain rotamers are unresolved (`SidechainAuthority::AbstainLowRes`).
    UnresolvedSidechainLowResExperimental = 4,
    /// Low-confidence or unannotated predicted model (`mean_plddt < 70`).
    LowConfidencePredicted = 5,
}

const _: () = assert!(core::mem::size_of::<StructuralAccuracyTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<StructuralAccuracyTier>>() == 1);

impl StructuralAccuracyTier {
    /// Maximum experimental resolution (`2.50 Å = 250` hundredths) qualifying for [`Self::HighResExperimental`].
    pub const HIGH_RES_MAX_HUNDREDTHS: u16 = 250;
    /// Maximum experimental resolution (`3.20 Å = 320` hundredths) qualifying for [`Self::MediumResExperimental`].
    pub const MEDIUM_RES_MAX_HUNDREDTHS: u16 = 320;
    /// Maximum experimental resolution (`3.50 Å = 350` hundredths) retaining atomic sidechain authority
    /// (`Pintilie et al. 2020`, `INV-W9-TEMPLATE-RANK-ISOLATION-6`).
    pub const USABLE_SIDECHAIN_MAX_HUNDREDTHS: u16 = 350;
    /// Minimum predicted `mean_plddt` (`70`) qualifying for [`Self::HighConfidencePredicted`].
    pub const HIGH_CONF_PLDDT_MIN: u8 = 70;

    /// Classifies modality, quantized resolution hundredths (`0` = unannotated/NMR), and optional
    /// predicted `mean_plddt` (`0..=100`) into `(StructuralAccuracyTier, resolution_hundredths_key)`.
    #[inline]
    #[must_use]
    pub const fn from_modality_quality(
        is_experimental: bool,
        res_hundredths: u16,
        mean_plddt: Option<u8>,
    ) -> (Self, u16) {
        if is_experimental {
            if res_hundredths > 0 && res_hundredths <= Self::HIGH_RES_MAX_HUNDREDTHS {
                (Self::HighResExperimental, res_hundredths)
            } else if res_hundredths > Self::HIGH_RES_MAX_HUNDREDTHS
                && res_hundredths <= Self::MEDIUM_RES_MAX_HUNDREDTHS
            {
                (Self::MediumResExperimental, res_hundredths)
            } else if res_hundredths > Self::MEDIUM_RES_MAX_HUNDREDTHS
                && res_hundredths <= Self::USABLE_SIDECHAIN_MAX_HUNDREDTHS
            {
                (Self::UsableSidechainLowResOrNmrExperimental, res_hundredths)
            } else if res_hundredths > Self::USABLE_SIDECHAIN_MAX_HUNDREDTHS {
                (Self::UnresolvedSidechainLowResExperimental, res_hundredths)
            } else {
                (Self::UsableSidechainLowResOrNmrExperimental, u16::MAX)
            }
        } else {
            match mean_plddt {
                Some(p) if p >= Self::HIGH_CONF_PLDDT_MIN && p <= 100 => {
                    (Self::HighConfidencePredicted, u16::MAX)
                }
                _ => (Self::LowConfidencePredicted, u16::MAX),
            }
        }
    }

    /// Returns `true` iff this tier corresponds to an experimental structure (X-ray / Cryo-EM / NMR).
    #[inline]
    #[must_use]
    pub const fn is_experimental(self) -> bool {
        matches!(
            self,
            Self::HighResExperimental
                | Self::MediumResExperimental
                | Self::UsableSidechainLowResOrNmrExperimental
                | Self::UnresolvedSidechainLowResExperimental
        )
    }
}

/// Deterministic, zero-copy lexicographic priority key for `.p3d` candidate ranking (`INV-P3D-COVERAGE-TIER-PRIORITY`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChainPriorityRankKey {
    /// Coverage tier relative to the target/reference sequence length (`FullOrNearFull < FoldedDomain < PeptideFragment`).
    pub coverage_tier: ChainCoverageTier,
    /// Structural accuracy tier (`HighRes <= 2.50 Å < MediumRes <= 3.20 Å < AFDB pLDDT >= 70 < LowRes/NMR < LowConf AFDB`).
    pub accuracy_tier: StructuralAccuracyTier,
    /// Source priority (`WwPdb (0) < AfdbSwissProt (1) < AfdbProteome (2) < ...`).
    pub source_rank: u8,
    /// `0` when `span_len == ref_len`, `1` otherwise.
    pub exact_len_mismatch: u8,
    /// Primary quality key (`resolution_hundredths` when non-zero or `u16::MAX` for experimental;
    /// `100 - mean_plddt` when `mean_plddt <= 100` or `u16::MAX` for predicted).
    pub quality_key: u16,
    /// Modality-pure secondary quality tie-breaker (`1..=254` lowest positive `mean_bfactor_h` or `255` when `0`
    /// for experimental; `100 - min_plddt_q` or `255` when unannotated for predicted).
    pub secondary_quality_penalty: u8,
    /// Longest span length preferred within the same tier and quality.
    pub neg_span_len: std::cmp::Reverse<u16>,
    /// Deterministic 0-based `P3dChainId` tie-breaker.
    pub chain_id: u32,
}

/// Serializable search hit returned by [`super::StructureVaultReader::search_chains`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "LinkedP3dChainDto")
)]
pub struct P3dChainSearchHitDto {
    pub chain_id: u32,
    pub accession: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<u32>,
    pub span_len: u16,
    pub conf_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_plddt: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_b_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_angstroms: Option<f32>,
    pub source: String,
    #[serde(default)]
    pub license: String,
}

/// Closed sum type specifying how a structural `State3Di` search queries a `.p3d` vault.
#[derive(Copy, Clone, Debug)]
pub enum P3dStructuralQueryInput<'a> {
    /// Resolves query `residues`, `states_3di`, and `State 0` `AnchoredTorsionFrame` from a `.p3d` chain selector.
    ByChainSelector(P3dChainSelector<'a>),
    /// Explicit 1D amino acid sequence + `State3Di` structural sequence + optional 3D reference frame.
    BySequenceAnd3Di {
        residues: &'a [Residue],
        states_3di: &'a [State3Di],
        query_frame: Option<&'a AnchoredTorsionFrame>,
    },
    /// 1D amino acid sequence (resolves `states_3di` + `query_frame` via `BySeqHash` in `.p3d` when present,
    /// or synthesizes an ideal structural profile / runs joint search).
    BySequenceOnly { residues: &'a [Residue] },
}

/// Serializable structural homolog search hit returned by [`super::StructureVaultReader::search_3di_homologs`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct P3dStructuralSearchHitDto {
    pub chain_id: u32,
    pub accession: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<u32>,
    pub span_len: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_plddt: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_b_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_angstroms: Option<f32>,
    pub source: String,
    #[serde(default)]
    pub license: String,
    pub alignment_score: i32,
    pub bit_score: f32,
    pub e_value: f64,
    pub pct_id_1d: u8,
    pub pct_id_3di: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub query_span: ConstructSpan1,
    pub target_span: ModelAtomSpan1,
    #[serde(skip)]
    pub aln_len: u32,
    #[serde(skip)]
    pub matches_1d: u16,
    #[serde(skip)]
    pub mismatches_1d: u16,
    #[serde(skip)]
    pub gap_opens: u16,
    pub cigar: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tm_score: Option<f32>,
    /// Query-length-normalized Zhang & Skolnick (2004) Kabsch TM-score (`L_norm = L_query`;
    /// `INV-G7-TM-SCORE-QUERY-FIDELITY`), paired with target-normalized `tm_score` (`L_norm = L_target`)
    /// so multi-domain hits remain immediately interpretable alongside query-normalized `lddt`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tm_score_query: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superposed_rmsd_angstroms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lddt: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_similarity_class: Option<FoldSimilarityClass>,
    /// Posterior same-fold probability $P(F = 1 \mid \text{TM}) \in [0, 1]$ anchored at the
    /// Xu & Zhang (2010) $\text{TM}_0 = 0.50$ phase transition (`INV-3DI-RECALL-FOLD-PROB-3`);
    /// strictly `None` whenever `tm_score` is `None` (`sequence_1d_fallback` / unverified hits).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_probability: Option<f32>,
}

/// Cohesive domain result returned by [`crate::service::VaultService::resolve_sequence_ensemble_3d`]
/// (replacing raw positional tuples).
#[derive(Clone, Debug)]
pub struct ResolvedSequenceEnsemble3D {
    pub source: EnsembleResolutionSource,
    pub structure_source: Option<StructureSource>,
    pub license: Option<LicenseKind>,
    pub chain_residues: Vec<Residue>,
    pub ensemble: StoredEnsemble3D,
    pub states_3di: Option<Vec<State3Di>>,
    pub span: Option<CanonicalSpan0>,
    pub full_chain_len: Option<u16>,
    /// Authoritative biological terminus intactness propagated from `ResolvedP3dChain::termini`
    /// (`.p3d.p1d` `PVSOA21` / `resolve_p3d_chain_termini`, strictly rejecting AFDB multi-window
    /// tiles and Swiss-Prot fragments; `INV-P1-3-TERMINUS-RELATION`).
    pub termini: SequenceTermini,
    /// Optional piecewise-affine `PV3DREF1` canonical reference segments (`Vec::new()`, `0 B` heap
    /// allocation on linear chains; `INV-P1-1-HOLO-PRECISION`, `INV-P1-3-TERMINUS-RELATION`).
    pub ref_segments: Vec<RawRefSeqSegment>,
    /// Crystallized construct N-terminal unmodeled `SEQRES` overhang (`0` when unannotated / predicted / sub-sliced).
    pub seqres_n_lead: u16,
    /// Crystallized construct C-terminal unmodeled `SEQRES` overhang (`0` when unannotated / predicted / sub-sliced).
    pub seqres_c_tail: u16,
    pub mean_plddt: Option<u8>,
    pub mean_b_factor: Option<f32>,
    pub resolution_angstroms: Option<f32>,
    pub primary_accession: Option<String>,
    pub secondary_accession: Option<String>,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
    /// Per-ligand contact & direct-metal coordination entries propagated from `.p3d` `PV3DCOF2`
    /// or inline parsed `.cif`/`.pdb` uploads (`INV-COF2-DIRECT-METAL-1`).
    pub ligand_contacts: Vec<P3dLigandContactInput>,
    /// Authoritative intra-chain covalent disulfide pairs propagated from `.p3d` `PV3DSSB1`
    /// or inline parsed `.cif`/`.pdb` uploads (`INV-P3D-MMCIF-SSBOND-1`).
    pub disulfide_pairs: Vec<RawDisulfidePair>,
    /// Authoritative inter-chain (including symmetry-mate homodimer) disulfide Cys positions
    /// propagated from `.p3d` `PV3DSSB1` or inline parsed `.cif`/`.pdb` uploads (`INV-P3D-MMCIF-SSBOND-1`).
    pub interchain_disulfide_positions: Vec<u16>,
}

#[cfg(test)]
mod tests;
