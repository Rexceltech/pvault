//! Canonical `SELECT` Column Projection Serializers (`pvault_query::service::projection`,
//! `INV-QUERY-STMT-GRAMMAR-2`).
//!
//! Shared across CLI, MCP, and REST via zero-allocation `serde::Serialize` wrappers
//! (`ProjectedVaultRecord`, `ProjectedStructureChain`) so explicit `SELECT col1, col2, ...`
//! clauses emit strictly the requested columns with consistent canonical field names across all
//! 4 surfaces without requiring `serde_json` inside `pvault-query`.

use crate::dsl::{FilteredClusterRecordDto, FilteredSeqRecordDto, SelectColumn};
use crate::service::QueryStructureChainDto;
use pvault_core::biophysics::BiophysicsSummaryDto;
use serde::Serialize;
use serde::ser::SerializeMap;

/// Parses a slice of canonical `SELECT` column names into validated [`SelectColumn`] variants.
pub fn parse_select_columns(names: &[String]) -> anyhow::Result<Vec<SelectColumn>> {
    let mut out = Vec::with_capacity(names.len());
    for raw in names {
        let Some(col) = SelectColumn::parse_str(raw) else {
            anyhow::bail!("Unknown SELECT column '{raw}'");
        };
        out.push(col);
    }
    Ok(out)
}

#[inline]
fn cap_optional_sequence(
    seq: Option<&str>,
    max_seq_chars: Option<usize>,
) -> (Option<String>, Option<usize>) {
    let Some(s) = seq else {
        return (None, None);
    };
    match max_seq_chars {
        Some(max_chars) if s.len() > max_chars => {
            let mut end = max_chars;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            let shown = &s[..end];
            (
                Some(format!("{shown}...(+{} aa)", s.len() - end)),
                Some(s.len()),
            )
        }
        _ => (Some(s.to_owned()), None),
    }
}

fn serialize_biophys_entry<M: SerializeMap>(
    map: &mut M,
    bio: &BiophysicsSummaryDto,
    col: SelectColumn,
) -> Result<bool, M::Error> {
    let key = col.as_str();
    match col {
        SelectColumn::Biophysics => map.serialize_entry(key, bio)?,
        SelectColumn::Pi => map.serialize_entry(key, &bio.pi)?,
        SelectColumn::Charge => map.serialize_entry(key, &bio.net_charge_ph74)?,
        SelectColumn::Gravy => map.serialize_entry(key, &bio.gravy)?,
        SelectColumn::Cys => map.serialize_entry(key, &bio.cys_count)?,
        SelectColumn::CysPct => map.serialize_entry(key, &bio.cys_pct)?,
        SelectColumn::AromaticPct => map.serialize_entry(key, &bio.aromatic_pct)?,
        SelectColumn::TrpTyr => map.serialize_entry(key, &bio.trp_tyr_count)?,
        SelectColumn::SeqEntropy => map.serialize_entry(key, &bio.seq_entropy)?,
        SelectColumn::Mw => map.serialize_entry(key, &bio.mw_da)?,
        SelectColumn::AliphaticIndex => map.serialize_entry(key, &bio.aliphatic_index)?,
        SelectColumn::Pro => map.serialize_entry(key, &bio.pro_count)?,
        SelectColumn::ProPct => map.serialize_entry(key, &bio.pro_pct)?,
        SelectColumn::A280 => map.serialize_entry(key, &bio.a280_01pct)?,
        SelectColumn::Fcr => map.serialize_entry(key, &bio.fcr)?,
        SelectColumn::MaxHydro19 => map.serialize_entry(key, &bio.max_hydro_19)?,
        SelectColumn::TmHelices => map.serialize_entry(key, &bio.tm_helices)?,
        SelectColumn::HasSignalPeptide => map.serialize_entry(key, &bio.has_signal_peptide)?,
        SelectColumn::CoiledCoils => map.serialize_entry(key, &bio.coiled_coils)?,
        SelectColumn::LongestIdr => map.serialize_entry(key, &bio.longest_idr)?,
        _ => return Ok(false),
    }
    Ok(true)
}

/// Zero-allocation `serde::Serialize` view of a [`FilteredSeqRecordDto`] containing strictly `cols`.
#[derive(Copy, Clone, Debug)]
pub struct ProjectedVaultRecord<'a> {
    pub record: &'a FilteredSeqRecordDto,
    pub cols: &'a [SelectColumn],
    pub sequence: Option<&'a str>,
    pub max_seq_chars: Option<usize>,
}

impl Serialize for ProjectedVaultRecord<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        let rec = self.record;
        for &col in self.cols {
            if serialize_biophys_entry(&mut map, &rec.biophysics, col)? {
                continue;
            }
            let key = col.as_str();
            match col {
                SelectColumn::Accession => map.serialize_entry(key, &rec.accession)?,
                SelectColumn::Description => map.serialize_entry(key, &rec.description)?,
                SelectColumn::TaxId => map.serialize_entry(key, &rec.tax_id)?,
                SelectColumn::Len => map.serialize_entry(key, &rec.seq_len)?,
                SelectColumn::CanonicalSpan => map.serialize_entry(key, &rec.canonical_span)?,
                SelectColumn::Sequence => {
                    let (capped, truncated_full_len) =
                        cap_optional_sequence(self.sequence, self.max_seq_chars);
                    map.serialize_entry(key, &capped)?;
                    if let Some(full_len) = truncated_full_len {
                        map.serialize_entry("sequence_truncated", &true)?;
                        map.serialize_entry("full_length", &full_len)?;
                    }
                }
                SelectColumn::Vault => map.serialize_entry(key, &rec.vault)?,
                SelectColumn::SeqId => map.serialize_entry(key, &rec.seq_id)?,
                SelectColumn::ClusterId => map.serialize_entry(key, &rec.cluster_id)?,
                SelectColumn::ClusterSize => map.serialize_entry(key, &rec.cluster_size)?,
                SelectColumn::IsCentroid => map.serialize_entry(key, &rec.is_centroid)?,
                SelectColumn::FamilyId => map.serialize_entry(key, &rec.family_id)?,
                SelectColumn::Family => map.serialize_entry(key, &rec.family_name)?,
                SelectColumn::PctId => map.serialize_entry(key, &rec.pct_id_to_centroid)?,
                SelectColumn::Cov => map.serialize_entry(key, &rec.cov_to_centroid)?,
                SelectColumn::Has3d => map.serialize_entry(key, &rec.has_3d)?,
                SelectColumn::HasIntactNTerm => {
                    map.serialize_entry(key, &rec.termini.has_intact_n_term)?;
                }
                SelectColumn::HasIntactCTerm => {
                    map.serialize_entry(key, &rec.termini.has_intact_c_term)?;
                }
                _ => map.serialize_entry(key, &None::<()>)?,
            }
        }
        map.end()
    }
}

/// Zero-allocation `serde::Serialize` view of a [`QueryStructureChainDto`] containing strictly `cols`.
#[derive(Copy, Clone, Debug)]
pub struct ProjectedStructureChain<'a> {
    pub chain: &'a QueryStructureChainDto,
    pub cols: &'a [SelectColumn],
    pub sequence: Option<&'a str>,
    pub max_seq_chars: Option<usize>,
}

impl Serialize for ProjectedStructureChain<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        let ch = self.chain;
        for &col in self.cols {
            if let Some(bio) = ch.biophysics.as_ref()
                && serialize_biophys_entry(&mut map, bio, col)?
            {
                continue;
            }
            let key = col.as_str();
            match col {
                SelectColumn::Accession => map.serialize_entry(key, &ch.accession)?,
                SelectColumn::Description => map.serialize_entry(key, &ch.description)?,
                SelectColumn::TaxId => map.serialize_entry(key, &ch.tax_id)?,
                SelectColumn::Len => map.serialize_entry(key, &ch.span_len)?,
                SelectColumn::CanonicalSpan => map.serialize_entry(key, &ch.canonical_span)?,
                SelectColumn::Sequence => {
                    let (capped, truncated_full_len) =
                        cap_optional_sequence(self.sequence, self.max_seq_chars);
                    map.serialize_entry(key, &capped)?;
                    if let Some(full_len) = truncated_full_len {
                        map.serialize_entry("sequence_truncated", &true)?;
                        map.serialize_entry("full_length", &full_len)?;
                    }
                }
                SelectColumn::ChainId => map.serialize_entry(key, &ch.chain_id)?,
                SelectColumn::SecondaryAccession => {
                    map.serialize_entry(key, &ch.secondary_accession)?;
                }
                SelectColumn::Conformations => map.serialize_entry(key, &ch.conf_count)?,
                SelectColumn::HingeResidues => map.serialize_entry(key, &ch.hinge_residues)?,
                SelectColumn::HingeRmsd => map.serialize_entry(key, &ch.hinge_rmsd)?,
                SelectColumn::Plddt => map.serialize_entry(key, &ch.mean_plddt)?,
                SelectColumn::MinPlddt => map.serialize_entry(key, &ch.min_plddt)?,
                SelectColumn::BFactor => map.serialize_entry(key, &ch.mean_b_factor)?,
                SelectColumn::MaxBFactor => map.serialize_entry(key, &ch.max_b_factor)?,
                SelectColumn::Resolution => {
                    let rounded = ch
                        .resolution_angstroms
                        .filter(|v| v.is_finite())
                        .map(crate::service::round_resolution_angstroms_2dp);
                    map.serialize_entry(key, &rounded)?;
                }
                SelectColumn::HelixPct => map.serialize_entry(key, &ch.helix_pct)?,
                SelectColumn::SheetPct => map.serialize_entry(key, &ch.sheet_pct)?,
                SelectColumn::CoilPct => map.serialize_entry(key, &ch.coil_pct)?,
                SelectColumn::Source => map.serialize_entry(key, &ch.source)?,
                SelectColumn::License => map.serialize_entry(key, &ch.license)?,
                SelectColumn::Cofactor => map.serialize_entry(key, &ch.cofactors)?,
                _ => map.serialize_entry(key, &None::<()>)?,
            }
        }
        map.end()
    }
}

/// Builds a `Vec<ProjectedVaultRecord>` slice view ready for direct `serde_json` serialization.
#[must_use]
pub fn project_vault_records<'a>(
    records: &'a [FilteredSeqRecordDto],
    cols: &'a [SelectColumn],
    sequences: Option<&'a [String]>,
    max_seq_chars: Option<usize>,
) -> Vec<ProjectedVaultRecord<'a>> {
    records
        .iter()
        .enumerate()
        .map(|(i, record)| ProjectedVaultRecord {
            record,
            cols,
            sequence: sequences.and_then(|s| s.get(i)).map(String::as_str),
            max_seq_chars,
        })
        .collect()
}

/// Builds a `Vec<ProjectedStructureChain>` slice view ready for direct `serde_json` serialization.
#[must_use]
pub fn project_structure_chains<'a>(
    chains: &'a [QueryStructureChainDto],
    cols: &'a [SelectColumn],
    sequences: Option<&'a [String]>,
    max_seq_chars: Option<usize>,
) -> Vec<ProjectedStructureChain<'a>> {
    chains
        .iter()
        .enumerate()
        .map(|(i, chain)| ProjectedStructureChain {
            chain,
            cols,
            sequence: sequences.and_then(|s| s.get(i)).map(String::as_str),
            max_seq_chars,
        })
        .collect()
}

fn sanitize_tsv_cell(raw: &str) -> String {
    raw.replace(['\t', '\r', '\n'], " ")
}

fn format_biophys_tsv_cell(bio: &BiophysicsSummaryDto, col: SelectColumn) -> Option<String> {
    match col {
        SelectColumn::Biophysics => Some(format!(
            "pi={:.2};charge={:.2};gravy={:.3};mw={:.1};cys={};idr={}",
            bio.pi, bio.net_charge_ph74, bio.gravy, bio.mw_da, bio.cys_count, bio.longest_idr
        )),
        SelectColumn::Pi => Some(format!("{:.2}", bio.pi)),
        SelectColumn::Charge => Some(format!("{:.2}", bio.net_charge_ph74)),
        SelectColumn::Gravy => Some(format!("{:.3}", bio.gravy)),
        SelectColumn::Cys => Some(bio.cys_count.to_string()),
        SelectColumn::CysPct => Some(format!("{:.2}", bio.cys_pct)),
        SelectColumn::AromaticPct => Some(format!("{:.2}", bio.aromatic_pct)),
        SelectColumn::TrpTyr => Some(bio.trp_tyr_count.to_string()),
        SelectColumn::SeqEntropy => Some(format!("{:.3}", bio.seq_entropy)),
        SelectColumn::Mw => Some(format!("{:.1}", bio.mw_da)),
        SelectColumn::AliphaticIndex => Some(format!("{:.2}", bio.aliphatic_index)),
        SelectColumn::Pro => Some(bio.pro_count.to_string()),
        SelectColumn::ProPct => Some(format!("{:.2}", bio.pro_pct)),
        SelectColumn::A280 => Some(format!("{:.3}", bio.a280_01pct)),
        SelectColumn::Fcr => Some(format!("{:.3}", bio.fcr)),
        SelectColumn::MaxHydro19 => Some(format!("{:.2}", bio.max_hydro_19)),
        SelectColumn::TmHelices => Some(bio.tm_helices.to_string()),
        SelectColumn::HasSignalPeptide => Some(bio.has_signal_peptide.to_string()),
        SelectColumn::CoiledCoils => Some(bio.coiled_coils.to_string()),
        SelectColumn::LongestIdr => Some(bio.longest_idr.to_string()),
        _ => None,
    }
}

/// Formats a single [`FilteredSeqRecordDto`] cell for projected TSV output.
#[must_use]
pub fn format_projected_vault_tsv_cell(
    rec: &FilteredSeqRecordDto,
    col: SelectColumn,
    sequence: Option<&str>,
) -> String {
    if let Some(s) = format_biophys_tsv_cell(&rec.biophysics, col) {
        return s;
    }
    match col {
        SelectColumn::Accession => sanitize_tsv_cell(&rec.accession),
        SelectColumn::Description => sanitize_tsv_cell(&rec.description),
        SelectColumn::TaxId => rec.tax_id.map_or_else(String::new, |t| t.to_string()),
        SelectColumn::Len => rec.seq_len.to_string(),
        SelectColumn::CanonicalSpan => rec.canonical_span.map_or_else(String::new, |s| {
            format!("{}-{}", s.start_1based(), s.end_1based())
        }),
        SelectColumn::Sequence => sequence.unwrap_or("").to_owned(),
        SelectColumn::Vault => rec
            .vault
            .as_deref()
            .map_or_else(String::new, sanitize_tsv_cell),
        SelectColumn::SeqId => rec.seq_id.to_string(),
        SelectColumn::ClusterId => rec.cluster_id.to_string(),
        SelectColumn::ClusterSize => rec.cluster_size.to_string(),
        SelectColumn::IsCentroid => rec.is_centroid.to_string(),
        SelectColumn::FamilyId => rec.family_id.map_or_else(String::new, |f| f.to_string()),
        SelectColumn::Family => rec
            .family_name
            .as_deref()
            .map_or_else(String::new, sanitize_tsv_cell),
        SelectColumn::PctId => rec.pct_id_to_centroid.to_string(),
        SelectColumn::Cov => rec.cov_to_centroid.to_string(),
        SelectColumn::Has3d => rec.has_3d.to_string(),
        SelectColumn::HasIntactNTerm => rec.termini.has_intact_n_term.to_string(),
        SelectColumn::HasIntactCTerm => rec.termini.has_intact_c_term.to_string(),
        _ => String::new(),
    }
}

/// Formats a single [`QueryStructureChainDto`] cell for projected TSV output.
#[must_use]
pub fn format_projected_structure_tsv_cell(
    chain: &QueryStructureChainDto,
    col: SelectColumn,
    sequence: Option<&str>,
) -> String {
    if let Some(bio) = chain.biophysics.as_ref()
        && let Some(s) = format_biophys_tsv_cell(bio, col)
    {
        return s;
    }
    match col {
        SelectColumn::Accession => sanitize_tsv_cell(&chain.accession),
        SelectColumn::Description => sanitize_tsv_cell(&chain.description),
        SelectColumn::TaxId => chain.tax_id.map_or_else(String::new, |t| t.to_string()),
        SelectColumn::Len => chain.span_len.to_string(),
        SelectColumn::CanonicalSpan => chain.canonical_span.map_or_else(String::new, |s| {
            format!("{}-{}", s.start_1based(), s.end_1based())
        }),
        SelectColumn::Sequence => sequence.unwrap_or("").to_owned(),
        SelectColumn::ChainId => chain.chain_id.to_string(),
        SelectColumn::SecondaryAccession => chain
            .secondary_accession
            .as_deref()
            .map_or_else(String::new, sanitize_tsv_cell),
        SelectColumn::Conformations => chain.conf_count.to_string(),
        SelectColumn::HingeResidues => chain
            .hinge_residues
            .map_or_else(String::new, |v| v.to_string()),
        SelectColumn::HingeRmsd => chain
            .hinge_rmsd
            .map_or_else(String::new, |v| format!("{v:.3}")),
        SelectColumn::Plddt => chain.mean_plddt.map_or_else(String::new, |v| v.to_string()),
        SelectColumn::MinPlddt => chain.min_plddt.map_or_else(String::new, |v| v.to_string()),
        SelectColumn::BFactor => chain
            .mean_b_factor
            .map_or_else(String::new, |v| format!("{v:.2}")),
        SelectColumn::MaxBFactor => chain
            .max_b_factor
            .map_or_else(String::new, |v| format!("{v:.2}")),
        SelectColumn::Resolution => chain
            .resolution_angstroms
            .map_or_else(String::new, |v| format!("{v:.2}")),
        SelectColumn::HelixPct => chain
            .helix_pct
            .map_or_else(String::new, |v| format!("{v:.1}")),
        SelectColumn::SheetPct => chain
            .sheet_pct
            .map_or_else(String::new, |v| format!("{v:.1}")),
        SelectColumn::CoilPct => chain
            .coil_pct
            .map_or_else(String::new, |v| format!("{v:.1}")),
        SelectColumn::Source => sanitize_tsv_cell(&chain.source),
        SelectColumn::License => sanitize_tsv_cell(&chain.license),
        SelectColumn::Cofactor => chain.cofactors.join(","),
        _ => String::new(),
    }
}

/// Zero-allocation `serde::Serialize` view of a [`FilteredClusterRecordDto`] containing strictly `cols`.
#[derive(Copy, Clone, Debug)]
pub struct ProjectedClusterRecord<'a> {
    pub record: &'a FilteredClusterRecordDto,
    pub cols: &'a [SelectColumn],
}

impl Serialize for ProjectedClusterRecord<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.cols.len()))?;
        let rec = self.record;
        for &col in self.cols {
            let key = col.as_str();
            match col {
                SelectColumn::Vault => map.serialize_entry(key, &rec.vault)?,
                SelectColumn::ClusterId => map.serialize_entry(key, &rec.cluster_id)?,
                SelectColumn::FamilyId => map.serialize_entry(key, &rec.family_id)?,
                SelectColumn::Family => map.serialize_entry(key, &rec.family_name)?,
                SelectColumn::CentroidSeqId => map.serialize_entry(key, &rec.centroid_seq_id)?,
                SelectColumn::CentroidAccession => {
                    map.serialize_entry(key, &rec.centroid_accession)?;
                }
                SelectColumn::CentroidDescription => {
                    map.serialize_entry(key, &rec.centroid_description)?;
                }
                SelectColumn::CentroidLen => map.serialize_entry(key, &rec.centroid_len)?,
                SelectColumn::MemberCount => map.serialize_entry(key, &rec.member_count)?,
                SelectColumn::MatchedMemberCount => {
                    map.serialize_entry(key, &rec.matched_member_count)?;
                }
                SelectColumn::Has3d => map.serialize_entry(key, &rec.has_3d)?,
                _ => map.serialize_entry(key, &None::<()>)?,
            }
        }
        map.end()
    }
}

/// Builds a `Vec<ProjectedClusterRecord>` slice view ready for direct `serde_json` serialization.
#[must_use]
pub fn project_cluster_records<'a>(
    records: &'a [FilteredClusterRecordDto],
    cols: &'a [SelectColumn],
) -> Vec<ProjectedClusterRecord<'a>> {
    records
        .iter()
        .map(|record| ProjectedClusterRecord { record, cols })
        .collect()
}

/// Formats a single [`FilteredClusterRecordDto`] cell for projected TSV output.
#[must_use]
pub fn format_projected_cluster_tsv_cell(
    rec: &FilteredClusterRecordDto,
    col: SelectColumn,
) -> String {
    match col {
        SelectColumn::Vault => rec
            .vault
            .as_deref()
            .map_or_else(String::new, sanitize_tsv_cell),
        SelectColumn::ClusterId => rec.cluster_id.to_string(),
        SelectColumn::FamilyId => rec.family_id.map_or_else(String::new, |f| f.to_string()),
        SelectColumn::Family => rec
            .family_name
            .as_deref()
            .map_or_else(String::new, sanitize_tsv_cell),
        SelectColumn::CentroidSeqId => rec.centroid_seq_id.to_string(),
        SelectColumn::CentroidAccession => sanitize_tsv_cell(&rec.centroid_accession),
        SelectColumn::CentroidDescription => sanitize_tsv_cell(&rec.centroid_description),
        SelectColumn::CentroidLen => rec.centroid_len.to_string(),
        SelectColumn::MemberCount => rec.member_count.to_string(),
        SelectColumn::MatchedMemberCount => rec.matched_member_count.to_string(),
        SelectColumn::Has3d => rec.has_3d.to_string(),
        _ => String::new(),
    }
}
