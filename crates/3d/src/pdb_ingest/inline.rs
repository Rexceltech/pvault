//! Bounded Multi-Chain Inline `.pdb`/`.cif` Parsing, Modality-Pure Provenance Classification,
//! and `@s_<16-hex>[#<chain>]` Staged Structure Reference Parsing (`pvault_3d::pdb_ingest::inline`).

use super::{
    MAX_3DI_QUERY_RESIDUES, MAX_INLINE_STRUCTURE_BYTES, ParsedConformationModel,
    ParsedStructureChain, StructureInputFormat, parse_structure_bytes,
};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use crate::state3di::extract_3di_sequence_with_gaps;
use pvault_core::types::{
    CofactorCode, P3dLigandContactInput, RawDisulfidePair, RawRefSeqSegment, Residue, State3Di,
    StructureSource, decode_modality_scalar_quality,
};

/// Hard upper bound (`64`) on valid polypeptide chains accepted in a single inline or staged
/// `.pdb`/`.cif` upload to prevent micro-chain memory and DTO amplification
/// (`INV-STAGED-STRUCT-TENANT-BOUND-4`).
pub const MAX_INLINE_STRUCTURE_CHAINS: usize = 64;

/// Maximum byte length of an explicit chain identifier suffix (`#<chain>`).
pub const MAX_CHAIN_SELECTOR_LEN: usize = 16;

/// Exact byte length of a canonical staged structure handle (`"@s_"` + 16 lowercase hex chars).
pub const STAGED_STRUCTURE_HANDLE_LEN: usize = 19;

/// Validated borrowed reference parsed from `@s_<16-lowercase-hex>[#<chain>]`
/// (`INV-PARENT-ZERO-FALLTHROUGH-1`, `INV-STAGED-STRUCT-TENANT-BOUND-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct StagedStructureRef<'a> {
    /// Exact 19-byte canonical handle (`@s_<16-lowercase-hex>`).
    pub handle: &'a str,
    /// Optional validated chain selector (`1..=16` ASCII `[A-Za-z0-9_-]`).
    pub chain: Option<&'a str>,
}

/// Returns `true` iff `raw` starts with the staged structure handle prefix `"@s_"` (case-insensitive).
#[inline]
#[must_use]
pub fn looks_like_staged_structure_handle(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.len() >= 3
        && trimmed.as_bytes()[0] == b'@'
        && (trimmed.as_bytes()[1] == b's' || trimmed.as_bytes()[1] == b'S')
        && trimmed.as_bytes()[2] == b'_'
}

/// Returns `true` iff `chain` is a syntactically valid chain selector (`1..=16` ASCII
/// alphanumeric, `_`, or `-` bytes).
#[inline]
#[must_use]
pub fn is_valid_chain_selector(chain: &str) -> bool {
    !chain.is_empty()
        && chain.len() <= MAX_CHAIN_SELECTOR_LEN
        && chain
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Parses a validated `@s_<16-lowercase-hex>[#<chain>]` token. Returns `Err` if the token is
/// malformed (never silently falling through to accession lookup).
pub fn parse_staged_structure_ref(raw: &str) -> anyhow::Result<StagedStructureRef<'_>> {
    let trimmed = raw.trim();
    let (handle, chain) = split_structure_chain_suffix(trimmed);
    let Some(hex) = handle.strip_prefix("@s_") else {
        anyhow::bail!(
            "Invalid staged structure handle '{trimmed}'; expected '@s_<16-lowercase-hex>' (with optional '#<chain>')"
        );
    };
    if hex.len() != 16 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        anyhow::bail!(
            "Invalid staged structure handle '{trimmed}'; expected '@s_<16-lowercase-hex>' (with optional '#<chain>')"
        );
    }
    if let Some(ch) = chain
        && !is_valid_chain_selector(ch)
    {
        anyhow::bail!(
            "Invalid chain selector '#{ch}' on staged structure handle '{handle}'; expected 1..={MAX_CHAIN_SELECTOR_LEN} ASCII [A-Za-z0-9_-] characters"
        );
    }
    Ok(StagedStructureRef { handle, chain })
}

/// Splits an optional trailing `#<chain>` selector from a single-line path or `@s_xxxx` handle.
///
/// Multi-line inputs and FASTA headers (`>`) are returned untouched as `(raw, None)`.
#[must_use]
pub fn split_structure_chain_suffix(raw: &str) -> (&str, Option<&str>) {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('>')
        || trimmed.contains('\n')
        || trimmed.contains('\r')
    {
        return (trimmed, None);
    }
    let Some((prefix, suffix)) = trimmed.rsplit_once('#') else {
        return (trimmed, None);
    };
    if prefix.is_empty() || suffix.is_empty() {
        return (trimmed, None);
    }
    // Only split `#<chain>` when suffix is a valid chain selector token.
    if !is_valid_chain_selector(suffix) {
        return (trimmed, None);
    }
    (prefix, Some(suffix))
}

/// Closed 1-byte modality provenance decision for an inline `.pdb`/`.cif` upload
/// (`INV-INLINE-3D-MODALITY-PURE-7`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InlineProvenanceKind {
    /// Explicit experimental structure (`WwPdb`, `ExperimentalHalfBFactor` when B-factors > 0).
    Experimental,
    /// Explicit calibrated pLDDT prediction (`is_experimental() == false`, `PredictedPlddt`).
    CalibratedPredicted(StructureSource),
    /// Unmarked custom, `RFdiffusion`, Rosetta, binary-mask, or coordinate-only structure
    /// (`StructureSource::Custom`, `PerResidue3dQuality::Unannotated`).
    UnannotatedCustom,
}

#[derive(Default)]
struct InlineHeaderSignals {
    predicted: Option<StructureSource>,
    alphafold_db_hint: bool,
    experimental: bool,
    uncalibrated_design: bool,
}

fn contains_ascii_ci(haystack: &str, needle_upper: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle_upper.as_bytes();
    if nb.is_empty() || hb.len() < nb.len() {
        return false;
    }
    hb.windows(nb.len()).any(|w| {
        w.iter()
            .zip(nb.iter())
            .all(|(a, b)| a.to_ascii_uppercase() == *b)
    })
}

fn is_canonical_4char_pdb_code(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() == 4 && matches!(b[0], b'1'..=b'9') && b[1..].iter().all(u8::is_ascii_alphanumeric)
}

fn scan_header_signals(raw_text: &str, format: StructureInputFormat) -> InlineHeaderSignals {
    let mut sig = InlineHeaderSignals::default();
    let mut scanned_bytes = 0usize;
    let mut scanned_lines = 0usize;
    for line in raw_text.lines() {
        scanned_lines += 1;
        scanned_bytes = scanned_bytes.saturating_add(line.len() + 1);
        if scanned_lines > 4_096 || scanned_bytes > 262_144 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if format == StructureInputFormat::LegacyPdb
            && (trimmed.starts_with("ATOM  ") || trimmed.starts_with("HETATM"))
        {
            break;
        }
        if format == StructureInputFormat::Mmcif
            && (trimmed.starts_with("ATOM ") || trimmed.starts_with("HETATM "))
        {
            break;
        }
        inspect_header_line(trimmed, line, format, &mut sig);
    }
    sig
}

fn inspect_header_line(
    trimmed: &str,
    raw_line: &str,
    format: StructureInputFormat,
    sig: &mut InlineHeaderSignals,
) {
    // 1. Calibrated pLDDT predictor markers
    if contains_ascii_ci(trimmed, "ALPHAFOLD 3") || contains_ascii_ci(trimmed, "ALPHAFOLD3") {
        sig.predicted = Some(StructureSource::AlphaFold3);
    } else if contains_ascii_ci(trimmed, "ALPHAFOLDDB")
        || contains_ascii_ci(trimmed, "AFDB")
        || contains_ascii_ci(trimmed, "ALPHAFOLD MONOMER")
    {
        sig.alphafold_db_hint = true;
        sig.predicted.get_or_insert(StructureSource::Custom);
    } else if contains_ascii_ci(trimmed, "ALPHAFOLD") || contains_ascii_ci(trimmed, "COLABFOLD") {
        sig.predicted.get_or_insert(StructureSource::Custom);
    } else if contains_ascii_ci(trimmed, "BOLTZ") || contains_ascii_ci(trimmed, "OPENFOLD") {
        sig.predicted.get_or_insert(StructureSource::BoltzOpenFold);
    } else if contains_ascii_ci(trimmed, "ESMFOLD") {
        sig.predicted.get_or_insert(StructureSource::EsmFold);
    } else if contains_ascii_ci(trimmed, "CHAI-1")
        || contains_ascii_ci(trimmed, "CHAI1")
        || contains_ascii_ci(trimmed, "CHAI DISCOVERY")
        || contains_ascii_ci(trimmed, "PLDDT")
        || trimmed.starts_with("_ma_qa_metric")
        || trimmed.starts_with("_ma_model_list")
    {
        sig.predicted.get_or_insert(StructureSource::Custom);
    }

    // 2. Non-calibrated generative/design tools (RFdiffusion / Rosetta / generic theoretical)
    if contains_ascii_ci(trimmed, "RFDIFFUSION")
        || contains_ascii_ci(trimmed, "ROSETTA")
        || contains_ascii_ci(trimmed, "THEORETICAL MODEL")
    {
        sig.uncalibrated_design = true;
    }

    // 3. Explicit experimental provenance
    match format {
        StructureInputFormat::LegacyPdb => {
            if trimmed.starts_with("EXPDTA") {
                if !contains_ascii_ci(trimmed, "THEORETICAL")
                    && !contains_ascii_ci(trimmed, "PREDICTED")
                {
                    sig.experimental = true;
                }
            } else if trimmed.starts_with("REMARK")
                && contains_ascii_ci(trimmed, "RESOLUTION.")
                && !contains_ascii_ci(trimmed, "NOT APPLICABLE")
            {
                sig.experimental = true;
            } else if raw_line.starts_with("HEADER")
                && let Some(id_col) = raw_line.get(62..66).map(str::trim)
                && is_canonical_4char_pdb_code(id_col)
            {
                sig.experimental = true;
            }
        }
        StructureInputFormat::Mmcif => {
            if let Some(rest) = trimmed.strip_prefix("_exptl.method") {
                if !contains_ascii_ci(rest, "THEORETICAL") && !contains_ascii_ci(rest, "PREDICTED")
                {
                    sig.experimental = true;
                }
            } else if trimmed.starts_with("_refine.ls_d_res_high")
                || trimmed.starts_with("_em_3d_reconstruction.resolution")
            {
                sig.experimental = true;
            } else if let Some(rest) = trimmed.strip_prefix("_entry.id") {
                let tok = rest.trim().trim_matches(['\'', '"']);
                if is_canonical_4char_pdb_code(tok) {
                    sig.experimental = true;
                }
            }
        }
    }
}

/// Returns `true` iff `raw_b_factors` is a continuous fractional `[0.0, 1.0]` confidence track
/// (`all finite values in [0.0, 1.0]` and `>= 3` distinct values strictly inside `(0.0, 1.0)`),
/// strictly rejecting constant dummy tracks and binary `{0.0, 1.0}` `RFdiffusion` motif masks
/// (`INV-INLINE-3D-MODALITY-PURE-7`).
fn is_continuous_fractional_confidence_track(raw_b_factors: &[f32]) -> bool {
    if raw_b_factors.len() < 3 {
        return false;
    }
    let mut distinct_interior = [0u16; 3];
    let mut interior_count = 0usize;
    for &b in raw_b_factors {
        if !b.is_finite() || !(0.0..=1.0).contains(&b) {
            return false;
        }
        if b > 1e-4 && b < (1.0 - 1e-4) {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "b is strictly in (1e-4, 1.0 - 1e-4), so (b * 10_000.0).round() fits in 1..=9999 < u16::MAX"
            )]
            let bucket = (b * 10_000.0).round() as u16;
            if !distinct_interior[..interior_count].contains(&bucket)
                && interior_count < distinct_interior.len()
            {
                distinct_interior[interior_count] = bucket;
                interior_count += 1;
            }
        }
    }
    interior_count >= 3
}

fn resolve_inline_predicted_source(
    signals: &InlineHeaderSignals,
    chain: &ParsedStructureChain,
) -> StructureSource {
    if signals.predicted == Some(StructureSource::Custom)
        && signals.alphafold_db_hint
        && let Some(uniprot_acc) =
            pvault_core::types::extract_canonical_uniprot_stem(&chain.primary_accession)
    {
        return super::entity_meta::classify_afdb_structure_source(
            Some(uniprot_acc),
            chain.secondary_entry_code.as_deref(),
        );
    }
    signals.predicted.unwrap_or(StructureSource::Custom)
}

fn classify_inline_chain_provenance(
    signals: &InlineHeaderSignals,
    chain: &ParsedStructureChain,
    model: &ParsedConformationModel,
) -> InlineProvenanceKind {
    if chain.source != StructureSource::WwPdb {
        return InlineProvenanceKind::CalibratedPredicted(chain.source);
    }
    if model.global_plddt_override.is_some() {
        return InlineProvenanceKind::CalibratedPredicted(resolve_inline_predicted_source(
            signals, chain,
        ));
    }
    if signals.predicted.is_some() {
        return InlineProvenanceKind::CalibratedPredicted(resolve_inline_predicted_source(
            signals, chain,
        ));
    }
    if signals.uncalibrated_design {
        return InlineProvenanceKind::UnannotatedCustom;
    }
    if chain.resolution.is_some() || signals.experimental {
        return InlineProvenanceKind::Experimental;
    }
    if is_continuous_fractional_confidence_track(&model.raw_b_factors) {
        return InlineProvenanceKind::CalibratedPredicted(StructureSource::Custom);
    }
    InlineProvenanceKind::UnannotatedCustom
}

fn validate_finite_backbone_atoms(
    chain_label: &str,
    atoms: &[BackboneResidueAtoms],
) -> anyhow::Result<()> {
    for (idx, res) in atoms.iter().enumerate() {
        for coord in [res.n, res.ca, res.c] {
            if !coord.iter().all(|v| v.is_finite()) {
                anyhow::bail!(
                    "Inline 3D structure chain '{chain_label}' contains non-finite backbone coordinates at residue {}",
                    idx + 1
                );
            }
        }
    }
    Ok(())
}

/// Complete compact domain record for one valid polypeptide chain parsed from an inline or staged
/// `.pdb`/`.cif` structure (`INV-INLINE-3D-MODALITY-PURE-7`).
#[derive(Clone, Debug)]
pub struct ParsedInlineChain {
    pub accession: String,
    pub chain_label: String,
    pub source: StructureSource,
    pub provenance: InlineProvenanceKind,
    pub residues: Vec<Residue>,
    pub atoms: Vec<BackboneResidueAtoms>,
    pub states_3di: Vec<State3Di>,
    pub frame: AnchoredTorsionFrame,
    pub mean_plddt: Option<u8>,
    pub mean_b_factor: Option<f32>,
    pub resolution_angstroms: Option<f32>,
    pub full_chain_len: u32,
    pub seqres_n_lead: u16,
    pub seqres_c_tail: u16,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
    pub ligand_contacts: Vec<P3dLigandContactInput>,
    pub ref_segments: Vec<RawRefSeqSegment>,
    pub disulfide_pairs: Vec<RawDisulfidePair>,
    pub interchain_disulfide_positions: Vec<u16>,
}

/// Multi-chain result produced by [`parse_inline_structure_chains`].
#[derive(Clone, Debug)]
pub struct ParsedInlineStructure {
    pub format: StructureInputFormat,
    pub chains: Vec<ParsedInlineChain>,
}

impl ParsedInlineStructure {
    /// Returns a formatted comma-separated list of available chain IDs for error diagnostics.
    #[must_use]
    pub fn available_chain_labels(&self) -> String {
        self.chains
            .iter()
            .map(|c| c.chain_label.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Resolves a single chain by optional `chain_id` (exact case-sensitive match first, then
    /// unambiguous case-insensitive match), failing closed listing available chains when missing.
    pub fn select_chain(&self, chain_id: Option<&str>) -> anyhow::Result<&ParsedInlineChain> {
        let Some(req) = chain_id.map(str::trim).filter(|s| !s.is_empty()) else {
            return self.chains.first().ok_or_else(|| {
                anyhow::anyhow!("Inline 3D structure contains no valid polypeptide chains")
            });
        };
        if let Some(exact) = self.chains.iter().find(|c| c.chain_label == req) {
            return Ok(exact);
        }
        let mut ci_matches = self
            .chains
            .iter()
            .filter(|c| c.chain_label.eq_ignore_ascii_case(req));
        if let Some(first) = ci_matches.next()
            && ci_matches.next().is_none()
        {
            return Ok(first);
        }
        anyhow::bail!(
            "Chain '{}' not found in structure (available chains: [{}])",
            req,
            self.available_chain_labels()
        )
    }
}

fn build_parsed_inline_chain(
    mut chain: ParsedStructureChain,
    signals: &InlineHeaderSignals,
) -> anyhow::Result<ParsedInlineChain> {
    let model = chain.models.swap_remove(0);
    if model.residues.len() > MAX_3DI_QUERY_RESIDUES {
        anyhow::bail!(
            "Inline 3D structure chain '{}' has {} residues, exceeding MAX_3DI_QUERY_RESIDUES ({})",
            chain.chain_label,
            model.residues.len(),
            MAX_3DI_QUERY_RESIDUES
        );
    }
    validate_finite_backbone_atoms(&chain.chain_label, &model.atoms)?;

    let provenance = classify_inline_chain_provenance(signals, &chain, &model);
    let (effective_source, frame, mean_plddt, mean_b_factor) = match provenance {
        InlineProvenanceKind::Experimental => {
            let (frame, q) = model.to_anchored_torsion_frame_for_source(StructureSource::WwPdb)?;
            let (plddt, bf) = decode_modality_scalar_quality(StructureSource::WwPdb, q.col0_mean_q);
            (StructureSource::WwPdb, frame, plddt, bf)
        }
        InlineProvenanceKind::CalibratedPredicted(pred_src) => {
            let (frame, q) = model.to_anchored_torsion_frame_for_source(pred_src)?;
            let (plddt, bf) = decode_modality_scalar_quality(pred_src, q.col0_mean_q);
            (pred_src, frame, plddt, bf)
        }
        InlineProvenanceKind::UnannotatedCustom => {
            let frame = model.to_anchored_torsion_frame()?;
            (StructureSource::Custom, frame, None, None)
        }
    };

    let states_3di = extract_3di_sequence_with_gaps(&model.atoms, &model.gap_runs);
    let resolution_angstroms = if effective_source.is_experimental() {
        chain.resolution.map(|r| f32::from(r.0.get()) / 100.0)
    } else {
        None
    };
    let internal_gaps: usize = model
        .gap_runs
        .iter()
        .map(|g| usize::from(g.missing_residues))
        .sum();
    let modeled_plus_gaps = model.atoms.len().saturating_add(internal_gaps);
    let seqres_c_tail = if usize::from(chain.seqres_full_len)
        > modeled_plus_gaps.saturating_add(usize::from(chain.seqres_n_lead))
    {
        u16::try_from(
            usize::from(chain.seqres_full_len)
                - modeled_plus_gaps
                - usize::from(chain.seqres_n_lead),
        )
        .unwrap_or(u16::MAX)
    } else {
        0
    };

    Ok(ParsedInlineChain {
        accession: chain.primary_accession,
        chain_label: chain.chain_label,
        source: effective_source,
        provenance,
        residues: model.residues,
        atoms: model.atoms,
        states_3di,
        frame,
        mean_plddt,
        mean_b_factor,
        resolution_angstroms,
        full_chain_len: chain.full_chain_len,
        seqres_n_lead: chain.seqres_n_lead,
        seqres_c_tail,
        bound_cofactors: chain.bound_cofactors,
        cofactor_contact_positions: chain.cofactor_contact_positions,
        ligand_contacts: chain.ligand_contacts,
        ref_segments: chain.ref_segments,
        disulfide_pairs: chain.disulfide_pairs,
        interchain_disulfide_positions: chain.interchain_disulfide_positions,
    })
}

/// Parses all valid polypeptide chains from an in-memory `.pdb` or `.cif` coordinate string,
/// enforcing `MAX_INLINE_STRUCTURE_BYTES` (`4 MiB`), `MAX_INLINE_STRUCTURE_CHAINS` (`64`),
/// `MAX_3DI_QUERY_RESIDUES` (`4,096`), finite backbone coordinates, and modality-pure quality
/// provenance (`INV-INLINE-3D-MODALITY-PURE-7`).
pub fn parse_inline_structure_chains(
    raw_text: &str,
    file_name_hint: Option<&str>,
) -> anyhow::Result<ParsedInlineStructure> {
    if raw_text.len() > MAX_INLINE_STRUCTURE_BYTES {
        anyhow::bail!(
            "Inline 3D structure payload ({} bytes) exceeds MAX_INLINE_STRUCTURE_BYTES ({} bytes / 4 MiB)",
            raw_text.len(),
            MAX_INLINE_STRUCTURE_BYTES
        );
    }
    let format = StructureInputFormat::detect(file_name_hint, raw_text.as_bytes());
    let signals = scan_header_signals(raw_text, format);
    let parsed_raw = parse_structure_bytes(raw_text.as_bytes(), file_name_hint)?;
    let valid_raw: Vec<ParsedStructureChain> = parsed_raw
        .into_iter()
        .filter(|c| !c.models.is_empty())
        .collect();
    if valid_raw.is_empty() {
        anyhow::bail!(
            "Inline 3D structure contains no valid polypeptide chains with >= 2 complete (N, CA, C) backbone residues"
        );
    }
    if valid_raw.len() > MAX_INLINE_STRUCTURE_CHAINS {
        anyhow::bail!(
            "Inline 3D structure contains {} polypeptide chains, exceeding MAX_INLINE_STRUCTURE_CHAINS ({})",
            valid_raw.len(),
            MAX_INLINE_STRUCTURE_CHAINS
        );
    }

    let mut out = Vec::with_capacity(valid_raw.len());
    for chain in valid_raw {
        out.push(build_parsed_inline_chain(chain, &signals)?);
    }

    Ok(ParsedInlineStructure {
        format,
        chains: out,
    })
}

/// Parses an in-memory `.pdb` or `.cif` coordinate string and encodes either the explicitly
/// requested `chain_id` (failing closed listing available chains if absent) or the first valid
/// polypeptide chain (`RM-45`, `INV-INLINE-3DI-QUERY-ENCODE`, `INV-INLINE-3D-MODALITY-PURE-7`).
pub fn encode_inline_structure_query_for_chain(
    raw_text: &str,
    chain_id: Option<&str>,
) -> anyhow::Result<super::InlineStructureQuery> {
    let parsed = parse_inline_structure_chains(raw_text, None)?;
    let chain = parsed.select_chain(chain_id)?;
    Ok(super::InlineStructureQuery {
        accession: chain.accession.clone(),
        chain_label: chain.chain_label.clone(),
        source: chain.source,
        residues: chain.residues.clone(),
        atoms: chain.atoms.clone(),
        states_3di: chain.states_3di.clone(),
        frame: chain.frame.clone(),
        mean_plddt: chain.mean_plddt,
        mean_b_factor: chain.mean_b_factor,
    })
}

#[cfg(test)]
#[allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Unit test assertions"
)]
mod tests {
    use super::*;
    use crate::nerf::synthesize_ideal_backbone;
    use pvault_core::types::Residue;
    use std::fmt::Write as _;

    fn three_letter_code(r: Residue) -> &'static str {
        match r.to_ascii_upper() {
            b'A' => "ALA",
            b'C' => "CYS",
            b'D' => "ASP",
            b'E' => "GLU",
            b'F' => "PHE",
            b'G' => "GLY",
            b'H' => "HIS",
            b'I' => "ILE",
            b'K' => "LYS",
            b'L' => "LEU",
            b'M' => "MET",
            b'N' => "ASN",
            b'P' => "PRO",
            b'Q' => "GLN",
            b'R' => "ARG",
            b'S' => "SER",
            b'T' => "THR",
            b'V' => "VAL",
            b'W' => "TRP",
            b'Y' => "TYR",
            _ => "UNK",
        }
    }

    fn render_synthetic_pdb(header: &str, chains: &[(char, &str, Vec<f32>)]) -> String {
        let mut out = String::from(header);
        let mut serial = 1usize;
        for (chain_id, seq_str, b_factors) in chains {
            let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
            let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
            let atoms = synthesize_ideal_backbone(&residues, &angles);
            for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
                let res_name = three_letter_code(*res);
                let res_seq = idx + 1;
                let bf = b_factors.get(idx).copied().unwrap_or(0.0);
                for (aname, elem, xyz) in [
                    (" N  ", "N", bb.n),
                    (" CA ", "C", bb.ca),
                    (" C  ", "C", bb.c),
                    (" O  ", "O", bb.o),
                ] {
                    let _ = writeln!(
                        out,
                        "ATOM  {serial:5} {aname} {res_name} {chain_id}{res_seq:4}    {:8.3}{:8.3}{:8.3}  1.00{:6.2}           {elem}",
                        xyz[0], xyz[1], xyz[2], bf
                    );
                    serial += 1;
                }
            }
            let _ = writeln!(out, "TER");
        }
        out.push_str("END\n");
        out
    }

    fn render_synthetic_cif(chain_a: &str, chain_b: &str) -> String {
        let mut out = String::from(
            "data_denovo\n\
             _struct.title 'De novo heterodimer'\n\
             loop_\n\
             _atom_site.group_PDB\n\
             _atom_site.id\n\
             _atom_site.type_symbol\n\
             _atom_site.label_atom_id\n\
             _atom_site.label_comp_id\n\
             _atom_site.label_asym_id\n\
             _atom_site.label_seq_id\n\
             _atom_site.Cartn_x\n\
             _atom_site.Cartn_y\n\
             _atom_site.Cartn_z\n\
             _atom_site.occupancy\n\
             _atom_site.B_iso_or_equiv\n\
             _atom_site.auth_asym_id\n\
             _atom_site.pdbx_PDB_model_num\n",
        );
        let mut serial = 1usize;
        for (cid, seq_str) in [('A', chain_a), ('B', chain_b)] {
            let residues: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
            let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
            let atoms = synthesize_ideal_backbone(&residues, &angles);
            for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
                let res_name = three_letter_code(*res);
                let res_seq = idx + 1;
                for (aname, elem, xyz) in [
                    ("N", "N", bb.n),
                    ("CA", "C", bb.ca),
                    ("C", "C", bb.c),
                    ("O", "O", bb.o),
                ] {
                    let _ = writeln!(
                        out,
                        "ATOM {serial} {elem} {aname} {res_name} {cid} {res_seq} {:.3} {:.3} {:.3} 1.00 91.50 {cid} 1",
                        xyz[0], xyz[1], xyz[2]
                    );
                    serial += 1;
                }
            }
        }
        out
    }

    #[test]
    fn staged_ref_and_chain_suffix_parsing_is_strict() {
        assert!(looks_like_staged_structure_handle("@s_0123456789abcdef"));
        assert!(looks_like_staged_structure_handle("@s_0123456789abcdef#B"));
        // Malformed `@s_*` tokens are still classified as staged-handle syntax so they fail closed
        // (never falling through to accession lookup), while `parse_staged_structure_ref` rejects them.
        assert!(looks_like_staged_structure_handle("@s_0123456789ABCDEF"));
        assert!(looks_like_staged_structure_handle("@s_short"));
        assert!(parse_staged_structure_ref("@s_0123456789ABCDEF").is_err());
        assert!(parse_staged_structure_ref("@s_short").is_err());
        assert!(!looks_like_staged_structure_handle("@h_0123456789abcdef"));

        let r = parse_staged_structure_ref("@s_0123456789abcdef#A1").expect("valid ref");
        assert_eq!(r.handle, "@s_0123456789abcdef");
        assert_eq!(r.chain, Some("A1"));

        assert_eq!(
            split_structure_chain_suffix("design.pdb#B"),
            ("design.pdb", Some("B"))
        );
        assert_eq!(
            split_structure_chain_suffix("design.pdb#bad chain"),
            ("design.pdb#bad chain", None)
        );
    }

    #[test]
    fn multi_chain_pdb_and_cif_parse_and_select_chain() {
        let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAP";
        let seq_b = "GSVLKKLDEAAKTVAEELKKAGVEVKVDG";
        let pdb = render_synthetic_pdb(
            "REMARK   1 ALPHAFOLD V2 PREDICTION\n",
            &[
                ('A', seq_a, vec![92.0; seq_a.len()]),
                ('B', seq_b, vec![86.0; seq_b.len()]),
            ],
        );
        let parsed = parse_inline_structure_chains(&pdb, Some("dimer.pdb")).expect("parse pdb");
        assert_eq!(parsed.format, StructureInputFormat::LegacyPdb);
        assert_eq!(parsed.chains.len(), 2);
        assert_eq!(
            parsed
                .select_chain(Some("B"))
                .expect("chain B")
                .residues
                .len(),
            seq_b.len()
        );
        assert!(parsed.select_chain(Some("Z")).is_err());

        let cif = render_synthetic_cif(seq_a, seq_b);
        let parsed_cif = parse_inline_structure_chains(&cif, Some("dimer.cif")).expect("parse cif");
        assert_eq!(parsed_cif.format, StructureInputFormat::Mmcif);
        assert_eq!(parsed_cif.chains.len(), 2);
        assert_eq!(
            parsed_cif
                .select_chain(Some("A"))
                .expect("cif chain A")
                .residues
                .len(),
            seq_a.len()
        );
    }

    #[test]
    fn modality_pure_provenance_separates_predicted_experimental_and_unannotated() {
        let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAP";

        // 1a. Generic uploaded AlphaFold2/ColabFold model (no AFDB accession) -> Custom + PredictedPlddt
        let af_pdb = render_synthetic_pdb(
            "TITLE     ALPHAFOLD MONOMER PREDICTION\n",
            &[('A', seq, vec![91.0; seq.len()])],
        );
        let af = parse_inline_structure_chains(&af_pdb, Some("af_model.pdb")).expect("af");
        assert_eq!(af.chains[0].source, StructureSource::Custom);
        assert_eq!(
            af.chains[0].provenance,
            InlineProvenanceKind::CalibratedPredicted(StructureSource::Custom)
        );
        assert_eq!(af.chains[0].mean_plddt, Some(91));
        assert_eq!(af.chains[0].mean_b_factor, None);

        // 1b. Staged AFDB Swiss-Prot model -> AfdbSwissProt + PredictedPlddt
        let af_sp = parse_inline_structure_chains(&af_pdb, Some("AF-P0A6F5-F1-model_v4.pdb"))
            .expect("af_sp");
        assert_eq!(af_sp.chains[0].source, StructureSource::AfdbSwissProt);
        assert_eq!(af_sp.chains[0].mean_plddt, Some(91));

        // 1c. Staged AFDB TrEMBL 10-char model -> AfdbProteome (never mislabeled afdb_swissprot)
        let af_tr = parse_inline_structure_chains(&af_pdb, Some("AF-A0A1H8T0G2-F1-model_v4.pdb"))
            .expect("af_tr");
        assert_eq!(af_tr.chains[0].source, StructureSource::AfdbProteome);
        assert_eq!(af_tr.chains[0].mean_plddt, Some(91));

        // 1d. Staged AFDB TrEMBL 6-char entry with `<acc>_<species>` db_code -> AfdbProteome
        let af_tr6_cif = "data_AF-Q12345-F1\n\
             _entry.id AF-Q12345-F1\n\
             _database_2.database_id AlphaFoldDB\n\
             _ma_target_ref_db_details.db_accession Q12345\n\
             _ma_target_ref_db_details.db_code Q12345_9CAUD\n\
             loop_\n\
             _atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n\
             _atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n\
             _atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n\
             _atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n\
             ATOM 1 N N MET A 1 0.000 0.000 0.000 92.00 1\n\
             ATOM 2 C CA MET A 1 1.458 0.000 0.000 92.00 1\n\
             ATOM 3 C C MET A 1 2.009 1.420 0.000 92.00 1\n\
             ATOM 4 O O MET A 1 1.251 2.390 0.000 92.00 1\n\
             ATOM 5 N N ALA A 2 3.320 1.540 0.000 93.00 1\n\
             ATOM 6 C CA ALA A 2 3.970 2.840 0.000 93.00 1\n\
             ATOM 7 C C ALA A 2 5.480 2.750 0.000 93.00 1\n\
             ATOM 8 O O ALA A 2 6.050 1.660 0.000 93.00 1\n\
             ATOM 9 N N SER A 3 6.100 3.920 0.000 94.00 1\n\
             ATOM 10 C CA SER A 3 7.550 4.020 0.000 94.00 1\n\
             ATOM 11 C C SER A 3 8.100 5.440 0.000 94.00 1\n\
             ATOM 12 O O SER A 3 7.350 6.410 0.000 94.00 1\n";
        let af_tr6 = parse_inline_structure_chains(af_tr6_cif, Some("AF-Q12345-F1-model_v4.cif"))
            .expect("af_tr6");
        assert_eq!(af_tr6.chains[0].source, StructureSource::AfdbProteome);
        assert_eq!(af_tr6.chains[0].mean_plddt, Some(93));

        // 2. ESMFold explicit provenance -> EsmAtlas + PredictedPlddt
        let esm_pdb = render_synthetic_pdb(
            "TITLE     ESMFOLD DESIGN\n",
            &[('A', seq, vec![0.87; seq.len()])],
        );
        let esm = parse_inline_structure_chains(&esm_pdb, Some("esmfold.pdb")).expect("esm");
        assert_eq!(esm.chains[0].source, StructureSource::EsmFold);
        assert!(esm.chains[0].mean_plddt.is_some());
        assert_eq!(esm.chains[0].mean_b_factor, None);

        // 3. Continuous interior fractional [0, 1] B-factors -> Custom + PredictedPlddt
        let frac_bf: Vec<f32> = (0..seq.len())
            .map(|i| 0.72 + ((i % 5) as f32) * 0.04)
            .collect();
        let frac_pdb = render_synthetic_pdb("", &[('A', seq, frac_bf)]);
        let frac = parse_inline_structure_chains(&frac_pdb, None).expect("frac");
        assert_eq!(frac.chains[0].source, StructureSource::Custom);
        assert!(frac.chains[0].mean_plddt.is_some());
        assert_eq!(frac.chains[0].mean_b_factor, None);

        // 4. RFdiffusion {0.0, 1.0} binary mask -> UnannotatedCustom (no fake pLDDT or B-factor)
        let rfd_bf: Vec<f32> = (0..seq.len())
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let rfd_pdb = render_synthetic_pdb("", &[('A', seq, rfd_bf)]);
        let rfd =
            parse_inline_structure_chains(&rfd_pdb, Some("rfdiffusion_out.pdb")).expect("rfd");
        assert_eq!(rfd.chains[0].source, StructureSource::Custom);
        assert_eq!(
            rfd.chains[0].provenance,
            InlineProvenanceKind::UnannotatedCustom
        );
        assert_eq!(rfd.chains[0].mean_plddt, None);
        assert_eq!(rfd.chains[0].mean_b_factor, None);

        // 5. Rosetta dummy uniform 20.0 B-factor -> UnannotatedCustom
        let rosetta_pdb = render_synthetic_pdb("", &[('A', seq, vec![20.0; seq.len()])]);
        let rosetta =
            parse_inline_structure_chains(&rosetta_pdb, Some("rosetta.pdb")).expect("ros");
        assert_eq!(rosetta.chains[0].source, StructureSource::Custom);
        assert_eq!(rosetta.chains[0].mean_plddt, None);
        assert_eq!(rosetta.chains[0].mean_b_factor, None);

        // 6. Experimental X-ray -> WwPdb + ExperimentalHalfBFactor + resolution
        let xray_pdb = render_synthetic_pdb(
            "EXPDTA    X-RAY DIFFRACTION\nREMARK   2 RESOLUTION.    1.85 ANGSTROMS.\n",
            &[('A', seq, vec![18.5; seq.len()])],
        );
        let xray = parse_inline_structure_chains(&xray_pdb, Some("1ubq.pdb")).expect("xray");
        assert_eq!(xray.chains[0].source, StructureSource::WwPdb);
        assert_eq!(xray.chains[0].mean_plddt, None);
        assert!(xray.chains[0].mean_b_factor.is_some());
        assert_eq!(xray.chains[0].resolution_angstroms, Some(1.85));
    }

    #[test]
    fn enforces_max_inline_structure_chains_cap() {
        let mut cif = String::from(
            "data_many\nloop_\n\
             _atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n\
             _atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n\
             _atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n\
             _atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n",
        );
        let seq = "MKTAYIAKQRQISFV";
        let residues: Vec<Residue> = seq.bytes().filter_map(Residue::from_ascii).collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let mut serial = 1usize;
        for chain_idx in 0..=MAX_INLINE_STRUCTURE_CHAINS {
            let cid = format!("C{chain_idx:02}");
            for (idx, (res, bb)) in residues.iter().zip(atoms.iter()).enumerate() {
                let res_name = three_letter_code(*res);
                let res_seq = idx + 1;
                for (aname, elem, xyz) in [
                    ("N", "N", bb.n),
                    ("CA", "C", bb.ca),
                    ("C", "C", bb.c),
                    ("O", "O", bb.o),
                ] {
                    let _ = writeln!(
                        cif,
                        "ATOM {serial} {elem} {aname} {res_name} {cid} {res_seq} {:.3} {:.3} {:.3} 1.00 0.00 {cid} 1",
                        xyz[0], xyz[1], xyz[2]
                    );
                    serial += 1;
                }
            }
        }
        let err = parse_inline_structure_chains(&cif, Some("too_many.cif")).unwrap_err();
        assert!(
            err.to_string().contains("MAX_INLINE_STRUCTURE_CHAINS"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn header_line_with_multibyte_utf8_at_col62_does_not_panic() {
        // Place multi-byte UTF-8 characters so byte offset 62 lands inside a code point ('β' is 2 bytes, 'Å' is 2 bytes).
        let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQLR";
        let header = format!(
            "HEADER    {}βββÅÅÅééé\n",
            "X".repeat(51) // "HEADER    " (10) + 51 'X' = 61 bytes; next char 'β' spans bytes 61..63 -> byte 62 is non-boundary!
        );
        assert!(header.len() >= 66);
        assert!(!header.is_char_boundary(62));
        let pdb = render_synthetic_pdb(&header, &[('A', seq, vec![0.0; seq.len()])]);
        let parsed = parse_inline_structure_chains(&pdb, Some("utf8_hdr.pdb")).expect("no panic");
        assert_eq!(parsed.chains.len(), 1);
        assert_eq!(parsed.chains[0].chain_label, "A");
    }
}
