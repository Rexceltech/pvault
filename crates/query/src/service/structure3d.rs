//! 3D Structural Resolution & Local `NeRF` Geometry Evaluation (`pvault_query::service::structure3d`).

use super::VaultService;
use super::dto::{
    Geometry3dQuery, Geometry3dReportDto, MAX_CONTACT_PAIRS, ResidueContactQuery, StoredEnsemble3D,
};
use crate::backend::VaultStorage;
use crate::p3d::{
    ChainLookupQuery, EnsembleResolutionSource, P3dChainSelector, P3dStructuralQueryInput,
    P3dStructuralSearchHitDto, ResolvedSequenceEnsemble3D,
};
use crate::reader::VaultLookupExt;
use core::num::NonZeroU32;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::pdb_ingest::{PdbExportSpec, format_pdb_with_provenance};
use pvault_core::types::{MemberPos, Residue, SeqHash64, SeqId};
pub use pvault_storage::p3d::evaluate_3d_geometry_report;
use std::f32::consts::PI;

impl<S: VaultStorage> VaultService<S> {
    /// Synthesizes a deterministic 2-state 3D conformational ensemble (`State 0` ideal alpha-helical
    /// reference frame + `State 1` hinge-perturbed sparse delta) for sequences without experimental 3D frames.
    pub fn synthesize_default_ensemble(
        seq_residues: &[Residue],
        hinge_amplitude_rad: f32,
    ) -> anyhow::Result<StoredEnsemble3D> {
        let len = seq_residues.len();
        let angles0: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                (
                    -60.0 * PI / 180.0 + (i as f32) * 0.002,
                    -45.0 * PI / 180.0,
                    PI,
                )
            })
            .collect();
        let atoms0 = synthesize_ideal_backbone(seq_residues, &angles0);
        let frame0 = AnchoredTorsionFrame::from_cartesian(seq_residues, &atoms0, None)?;

        let mut angles1 = angles0;
        let hinge_start = len / 3;
        let hinge_end = (hinge_start + 8).min(len);
        for a in &mut angles1[hinge_start..hinge_end] {
            a.0 += hinge_amplitude_rad;
            a.1 -= hinge_amplitude_rad * (5.0 / 6.0);
        }
        let atoms1 = synthesize_ideal_backbone(seq_residues, &angles1);
        let frame1 = AnchoredTorsionFrame::from_cartesian(seq_residues, &atoms1, None)?;
        let delta1 = ConformationDelta::extract(&frame0, &frame1, 0)?;

        Ok(StoredEnsemble3D {
            state0: frame0,
            variant_deltas: vec![delta1],
        })
    }

    /// Resolves the 3D conformational ensemble and optional precomputed `3Di` state sequence for
    /// `seq_id` following the deterministic 2-tier `EnsembleResolutionSource` hierarchy:
    /// 1. `LinkedStructureVault { chain_id }` (`.p3d` lookup by `SeqHash64`, then by `Accession`)
    /// 2. `SynthesizedIdealHelix`
    pub fn resolve_sequence_ensemble_3d(
        &self,
        seq_id: SeqId,
        seq_residues: &[Residue],
        hinge_amplitude_rad: f32,
    ) -> anyhow::Result<ResolvedSequenceEnsemble3D> {
        if let Some(ref p3d) = self.structure_vault {
            let seq_hash = SeqHash64::compute(seq_residues);
            let acc = self.reader.metadata().get_accession(seq_id).ok();
            if let Some(resolved) = p3d.resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash,
                accession: acc.as_deref(),
                target_residues: seq_residues,
            })? {
                return Ok(ResolvedSequenceEnsemble3D {
                    source: EnsembleResolutionSource::LinkedStructureVault {
                        chain_id: resolved.chain_id,
                    },
                    ensemble: resolved.ensemble,
                    states_3di: Some(resolved.states_3di),
                    span: Some(resolved.span),
                    full_chain_len: Some(resolved.full_chain_len),
                    mean_plddt: Some(resolved.mean_plddt),
                    primary_accession: Some(resolved.accession),
                    secondary_accession: resolved.secondary_accession,
                });
            }
        }

        let synth = Self::synthesize_default_ensemble(seq_residues, hinge_amplitude_rad)?;
        Ok(ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::SynthesizedIdealHelix,
            ensemble: synth,
            states_3di: None,
            span: None,
            full_chain_len: None,
            mean_plddt: None,
            primary_accession: None,
            secondary_accession: None,
        })
    }

    /// Evaluates local anchored `NeRF` 3D residue pair distances ($C_\alpha$ / $C_\beta$), structural `3Di`
    /// state prefixes, and conformational hinge RMSD.
    pub fn measure_3d_geometry(
        &self,
        query: &Geometry3dQuery,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let seq_residues = self.reader.decode_sequence(query.seq_id)?;
        let resolved_3d = self.resolve_sequence_ensemble_3d(
            query.seq_id,
            &seq_residues,
            query.hinge_amplitude_rad,
        )?;
        let accession = self
            .reader
            .metadata()
            .get_accession(query.seq_id)
            .unwrap_or_else(|_| format!("seq_{}", query.seq_id.get()));

        evaluate_3d_geometry_report(
            query.seq_id.get(),
            accession,
            &seq_residues,
            &resolved_3d.ensemble,
            resolved_3d.states_3di.as_deref(),
            &query.contact_pairs,
        )
    }

    /// Reconstructs and exports an explicit atomistic `PDB` string (`N, CA, C, O, CB` + `REMARK 800`
    /// provenance) for `seq_id` and `state_idx`.
    pub fn export_sequence_pdb(&self, seq_id: SeqId, state_idx: u16) -> anyhow::Result<String> {
        let seq_residues = self.reader.decode_sequence(seq_id)?;
        let (accession, description) = self
            .reader
            .metadata()
            .get_header(seq_id)
            .unwrap_or_else(|_| (format!("seq_{}", seq_id.get()), String::new()));
        let resolved_3d = self.resolve_sequence_ensemble_3d(
            seq_id,
            &seq_residues,
            super::DEFAULT_HINGE_AMPLITUDE_RAD,
        )?;
        let frame = resolved_3d.ensemble.materialize_frame(state_idx)?;
        let prov = if let Some(ref p3d) = self.structure_vault {
            p3d.provenance()
        } else {
            self.reader.provenance()
        };
        let span_start_1based = resolved_3d.span.map_or(1, |s| s.start.0.saturating_add(1));
        let mean_plddt = resolved_3d.mean_plddt.unwrap_or(90);
        format_pdb_with_provenance(&PdbExportSpec {
            accession: &accession,
            description: &description,
            residues: &seq_residues,
            frame: &frame,
            span_start_1based,
            mean_plddt,
            provenance: Some(&prov),
        })
    }

    /// Evaluates 3D geometry by accession or domain slice (`"Q14118"`, `"DAG1_HUMAN/493-596"`),
    /// resolving against `.pvault` first or directly against the attached `.p3d` vault.
    pub fn measure_3d_by_accession(
        &self,
        accession: &str,
        contact_pairs: Vec<ResidueContactQuery>,
        hinge_amplitude_rad: f32,
    ) -> anyhow::Result<Geometry3dReportDto> {
        let trimmed = accession.trim();
        // If there is an exact `.pvault` accession match (e.g. `DAG1_HUMAN/493-596`), use `measure_3d_geometry`.
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed) {
            let query = Geometry3dQuery::new(seq_id, contact_pairs, hinge_amplitude_rad);
            return self.measure_3d_geometry(&query);
        }
        // Otherwise, if a `.p3d` vault is attached and has this chain/slice (e.g. full-length `Q14118` or `DAG1_HUMAN`), evaluate on `.p3d`.
        if let Some(ref p3d) = self.structure_vault
            && let Ok(report) =
                p3d.measure_chain_geometry(trimmed, &contact_pairs, hinge_amplitude_rad)
        {
            return Ok(report);
        }
        // Fallback to `.pvault` stem lookup
        let recs = self
            .reader
            .lookup_sequences(crate::reader::LookupQuery::ExactAccession(trimmed))?;
        if let Some(first) = recs.first() {
            let query = Geometry3dQuery::new(first.seq_id, contact_pairs, hinge_amplitude_rad);
            return self.measure_3d_geometry(&query);
        }
        anyhow::bail!("No sequence or .p3d chain found matching accession '{trimmed}'")
    }

    /// Exports an explicit atomistic `PDB` string by accession or domain slice.
    pub fn export_pdb_by_accession(
        &self,
        accession: &str,
        state_idx: u16,
    ) -> anyhow::Result<String> {
        let trimmed = accession.trim();
        if let Some(seq_id) = self.reader.metadata().lookup_accession(trimmed) {
            return self.export_sequence_pdb(seq_id, state_idx);
        }
        if let Some(ref p3d) = self.structure_vault
            && let Ok(pdb) = p3d.export_chain_pdb(trimmed, state_idx)
        {
            return Ok(pdb);
        }
        let recs = self
            .reader
            .lookup_sequences(crate::reader::LookupQuery::ExactAccession(trimmed))?;
        if let Some(first) = recs.first() {
            return self.export_sequence_pdb(first.seq_id, state_idx);
        }
        anyhow::bail!("No sequence or .p3d chain found matching accession '{trimmed}'")
    }

    /// Parses a comma-separated list of `r1:r2` 0-based residue contact pairs (e.g. `"2:10,5:32"`).
    pub fn parse_residue_contact_pairs(raw: &str) -> anyhow::Result<Vec<ResidueContactQuery>> {
        let mut pairs = Vec::new();
        for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let Some((lhs, rhs)) = token.split_once(':') else {
                anyhow::bail!("Invalid residue contact pair '{token}'; expected 'r1:r2'");
            };
            let r1: u16 = lhs
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid r1 residue index in '{token}'"))?;
            let r2: u16 = rhs
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid r2 residue index in '{token}'"))?;
            pairs.push(ResidueContactQuery::new(MemberPos(r1), MemberPos(r2)));
            if pairs.len() >= MAX_CONTACT_PAIRS {
                break;
            }
        }
        Ok(pairs)
    }

    /// Executes structural `State3Di` homology search against the attached `.p3d` vault.
    pub fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        p3d.search_3di_homologs(input, min_pct_id_3di, limit)
    }

    /// Resolves a flexible query string (`.p3d` chain selector, `.pvault` accession, or raw 1D amino acid sequence)
    /// and executes structural `State3Di` homology search against the attached `.p3d` vault.
    pub fn search_3di_by_query_str(
        &self,
        query: &str,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        // 1. Try direct .p3d chain selector (e.g., "P0A6F5", "DAG1_HUMAN/493-596", "chain_0")
        if let Some(sel) = P3dChainSelector::parse(trimmed)
            && p3d.resolve_and_load_chain_by_p3d_selector(sel).is_ok()
        {
            return p3d.search_3di_homologs(
                P3dStructuralQueryInput::ByChainSelector(sel),
                min_pct_id_3di,
                limit,
            );
        }

        // 2. Try .pvault sequence accession (e.g., "CH60_ECOLI/19-524")
        if let Some(seq_id) = self
            .reader
            .metadata()
            .lookup_accession(trimmed)
            .or_else(|| {
                self.reader
                    .lookup_sequences(crate::reader::LookupQuery::ExactAccession(trimmed))
                    .ok()
                    .and_then(|v| v.first().map(|r| r.seq_id))
            })
        {
            let residues = self.reader.decode_sequence(seq_id)?;
            let resolved_3d = self.resolve_sequence_ensemble_3d(
                seq_id,
                &residues,
                super::DEFAULT_HINGE_AMPLITUDE_RAD,
            )?;
            if let Some(states_3di) = resolved_3d.states_3di {
                return p3d.search_3di_homologs(
                    P3dStructuralQueryInput::BySequenceAnd3Di {
                        residues: &residues,
                        states_3di: &states_3di,
                        query_frame: Some(&resolved_3d.ensemble.state0),
                    },
                    min_pct_id_3di,
                    limit,
                );
            }
            return p3d.search_3di_homologs(
                P3dStructuralQueryInput::BySequenceOnly {
                    residues: &residues,
                },
                min_pct_id_3di,
                limit,
            );
        }

        // 3. Parse as raw 1D amino acid sequence string
        let residues: Vec<Residue> = trimmed.bytes().filter_map(Residue::from_ascii).collect();
        if residues.is_empty() {
            anyhow::bail!(
                "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contained no valid amino acid residues"
            );
        }
        p3d.search_3di_homologs(
            P3dStructuralQueryInput::BySequenceOnly {
                residues: &residues,
            },
            min_pct_id_3di,
            limit,
        )
    }
}
