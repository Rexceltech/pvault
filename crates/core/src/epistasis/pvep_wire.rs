//! Descending-Alignment `PVEP` Binary Wire Format Codec (`INV-WIRE-PVEP-SPARSE-1`).

use super::contacts_csr::{EpistasisGatingMode, HoistedColumn3dContacts};
use super::evaluator::{
    ApcBackgroundState, ColumnEpistasisCoupling, ColumnEpistasisReport, EpistasisCoordinateFrame,
    HoistedClusterEpistasisTable,
};
use super::indel_hmm::{ColumnInsertionCounts, hoist_column_indel_profiles};
use super::msa_mi::{SampledRowBitmask, compute_apc_marginals_and_coupled_pairs_from_bitmasks};
use super::{
    EpistaticFitnessModel, MAX_EPISTASIS_SAMPLED_ROWS, MIN_EPISTASIS_PAIRWISE_NEFF,
    PVEP_FLAG_HAS_EPISTATIC_DMS, PVEP_HEADER_BYTES, PVEP_INS_COUNTS_SLOT,
    SAMPLED_ROW_BITMASK_WORDS, WIRE_MAGIC_EPISTASIS, WIRE_VERSION_EPISTASIS,
};
use crate::types::{CentroidCol0, ClusterId, Residue};

#[derive(Copy, Clone)]
struct PvepEncodeHeaderFields {
    sampled_rows: u16,
    words_per_mask: u16,
    nnz_masks: u32,
    n_contacts: u32,
    mean_apc_mi: f32,
    cutoff_angstroms: f32,
    flags: u8,
}

struct PvepEncodeSections<'a> {
    sparse_words: &'a [u64],
    sparse_cols: &'a [u16],
    sparse_slots: &'a [u8],
    has_epistatic_dms: bool,
    col_apc_marginal: &'a [f32],
    contact_offsets: &'a [u32],
    contact_neighbors: &'a [u16],
}

impl HoistedClusterEpistasisTable {
    /// Encodes this [`HoistedClusterEpistasisTable`] into the compact, descending-alignment `PVEP`
    /// binary wire format (`INV-WIRE-PVEP-SPARSE-1`).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Cluster column count L <= 65535, nnz_masks <= L*22, and top_couplings fit in u16/u32"
    )]
    pub fn encode_wire_bytes(&self) -> Vec<u8> {
        let c_len = self.centroid_residues.len();
        let sampled_rows = self.sampled_rows.min(MAX_EPISTASIS_SAMPLED_ROWS as u16);
        let words_per_mask =
            (usize::from(sampled_rows).div_ceil(64)).min(SAMPLED_ROW_BITMASK_WORDS);
        let (sparse_cols, sparse_slots, sparse_words) =
            self.collect_sparse_bitmask_entries(c_len, words_per_mask);

        let fallback_apc = if self.gating_mode == EpistasisGatingMode::ApcBackgroundCorrected
            && self.effective_neff >= MIN_EPISTASIS_PAIRWISE_NEFF
            && matches!(self.apc_background, ApcBackgroundState::Uncomputed)
        {
            Some(compute_apc_marginals_and_coupled_pairs_from_bitmasks(
                &self.col_residue_masks,
            ))
        } else {
            None
        };
        let (col_apc_marginal, mean_apc_mi, apc_csr): (
            &[f32],
            f32,
            Option<&HoistedColumn3dContacts>,
        ) = if let Some((ref marg, mean, ref csr)) = fallback_apc {
            (marg.as_slice(), mean, csr.as_ref())
        } else {
            (
                self.col_apc_marginal(),
                self.mean_apc_mi(),
                self.apc_coupled_pairs(),
            )
        };

        let nnz_masks = sparse_cols.len() as u32;
        let active_csr = match self.gating_mode {
            EpistasisGatingMode::Contact3dGated => self.contacts_3d.as_ref(),
            EpistasisGatingMode::ApcBackgroundCorrected => apc_csr,
        };
        let (contact_offsets, contact_neighbors, cutoff_angstroms) = match active_csr {
            Some(csr) if csr.offsets.len() == c_len + 1 => (
                csr.offsets.as_slice(),
                csr.neighbors.as_slice(),
                csr.cutoff_angstroms,
            ),
            _ => (&[][..], &[][..], 0.0f32),
        };
        let n_contacts = contact_neighbors.len() as u32;
        let couplings = &self.epistasis_report.top_couplings;
        let n_couplings = couplings.len() as u16;
        let has_epistatic_dms = c_len > 0 && self.dms_delta_e_epistatic.len() == c_len;
        let flags = if has_epistatic_dms {
            PVEP_FLAG_HAS_EPISTATIC_DMS
        } else {
            0
        };
        let epi_bytes = if has_epistatic_dms { c_len * 20 * 4 } else { 0 };

        let total_bytes = PVEP_HEADER_BYTES
            + sparse_words.len() * 8
            + c_len * 20 * 4
            + epi_bytes
            + c_len * 4
            + (c_len + 1) * 4
            + usize::from(n_couplings) * 12
            + sparse_cols.len() * 2
            + contact_neighbors.len() * 2
            + usize::from(n_couplings) * 4
            + sparse_slots.len()
            + c_len * 3;

        let mut out = Vec::with_capacity(total_bytes);
        self.write_pvep_header(
            &mut out,
            PvepEncodeHeaderFields {
                sampled_rows,
                words_per_mask: words_per_mask as u16,
                nnz_masks,
                n_contacts,
                mean_apc_mi,
                cutoff_angstroms,
                flags,
            },
        );
        self.write_pvep_aligned_sections(
            &mut out,
            &PvepEncodeSections {
                sparse_words: &sparse_words,
                sparse_cols: &sparse_cols,
                sparse_slots: &sparse_slots,
                has_epistatic_dms,
                col_apc_marginal,
                contact_offsets,
                contact_neighbors,
            },
        );
        out
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "col_idx < 65535 and slot <= 21 fit in u16/u8"
    )]
    fn collect_sparse_bitmask_entries(
        &self,
        c_len: usize,
        words_per_mask: usize,
    ) -> (Vec<u16>, Vec<u8>, Vec<u64>) {
        let mut sparse_cols = Vec::new();
        let mut sparse_slots = Vec::new();
        let mut sparse_words = Vec::new();
        if words_per_mask > 0 {
            for (col_idx, masks) in self.col_residue_masks.iter().enumerate().take(c_len) {
                for (slot, mask) in masks.iter().enumerate() {
                    let active_slice = &mask.0[..words_per_mask];
                    if active_slice.iter().any(|&w| w != 0) {
                        sparse_cols.push(col_idx as u16);
                        sparse_slots.push(slot as u8);
                        sparse_words.extend_from_slice(active_slice);
                    }
                }
                if let Some(&ins) = self.col_ins_counts.get(col_idx)
                    && ins.ins_open_rows > 0
                {
                    let packed =
                        u64::from(ins.ins_open_rows) | (u64::from(ins.ins_total_residues) << 32);
                    sparse_cols.push(col_idx as u16);
                    sparse_slots.push(PVEP_INS_COUNTS_SLOT);
                    sparse_words.push(packed);
                    sparse_words.resize(sparse_words.len() + words_per_mask - 1, 0u64);
                }
            }
        }
        (sparse_cols, sparse_slots, sparse_words)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "c_len <= 65535 and top_couplings.len() <= 65535 fit in u16"
    )]
    fn write_pvep_header(&self, out: &mut Vec<u8>, hdr: PvepEncodeHeaderFields) {
        let c_len = self.centroid_residues.len() as u16;
        let n_couplings = self.epistasis_report.top_couplings.len() as u16;
        out.extend_from_slice(&WIRE_MAGIC_EPISTASIS);
        out.push(WIRE_VERSION_EPISTASIS);
        out.push(self.gating_mode as u8);
        out.extend_from_slice(&hdr.sampled_rows.to_le_bytes());
        out.extend_from_slice(&self.cluster_id.get().to_le_bytes());
        out.extend_from_slice(&c_len.to_le_bytes());
        out.extend_from_slice(&hdr.words_per_mask.to_le_bytes());
        out.extend_from_slice(&hdr.nnz_masks.to_le_bytes());
        out.extend_from_slice(&hdr.n_contacts.to_le_bytes());
        out.extend_from_slice(&n_couplings.to_le_bytes());
        out.extend_from_slice(&self.epistasis_report.active_columns.to_le_bytes());
        out.extend_from_slice(&self.epistasis_report.evaluated_seqs.to_le_bytes());
        out.extend_from_slice(&hdr.mean_apc_mi.to_le_bytes());
        out.extend_from_slice(&hdr.cutoff_angstroms.to_le_bytes());
        let neff_clean = if self.effective_neff.is_finite() && self.effective_neff >= 0.0 {
            self.effective_neff
        } else {
            0.0
        };
        out.extend_from_slice(&neff_clean.to_le_bytes());
        out.push(self.fitness_model as u8);
        out.push(hdr.flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        debug_assert_eq!(out.len(), PVEP_HEADER_BYTES);
    }

    fn write_pvep_aligned_sections(&self, out: &mut Vec<u8>, sections: &PvepEncodeSections<'_>) {
        let c_len = self.centroid_residues.len();
        let couplings = &self.epistasis_report.top_couplings;

        for &w in sections.sparse_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for col in 0..c_len {
            let row = self.dms_delta_e.get(col).copied().unwrap_or([0.0; 20]);
            for v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        if sections.has_epistatic_dms {
            for col in 0..c_len {
                let row = self
                    .dms_delta_e_epistatic
                    .get(col)
                    .copied()
                    .unwrap_or([0.0; 20]);
                for v in row {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        for col in 0..c_len {
            let m = sections.col_apc_marginal.get(col).copied().unwrap_or(0.0);
            out.extend_from_slice(&m.to_le_bytes());
        }
        if sections.contact_offsets.len() == c_len + 1 {
            for &off in sections.contact_offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }
        } else {
            for _ in 0..=c_len {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        for c in couplings {
            out.extend_from_slice(&c.raw_mi_bits.to_le_bytes());
            out.extend_from_slice(&c.mi_apc_bits.to_le_bytes());
            out.extend_from_slice(&c.distance_angstroms.unwrap_or(f32::NAN).to_le_bytes());
        }
        for &col_idx in sections.sparse_cols {
            out.extend_from_slice(&col_idx.to_le_bytes());
        }
        for &nbr in sections.contact_neighbors {
            out.extend_from_slice(&nbr.to_le_bytes());
        }
        for c in couplings {
            out.extend_from_slice(&c.col_i.raw().to_le_bytes());
            out.extend_from_slice(&c.col_j.raw().to_le_bytes());
        }
        out.extend_from_slice(sections.sparse_slots);
        for &r in &self.centroid_residues {
            out.push(r.as_u8());
        }
        for col in 0..c_len {
            let dom = self
                .dominant_residues
                .get(col)
                .copied()
                .unwrap_or(self.centroid_residues[col]);
            out.push(dom.as_u8());
        }
        for col in 0..c_len {
            let uc = self.ultraconserved_flags.get(col).copied().unwrap_or(false);
            out.push(u8::from(uc));
        }
    }

    /// Decodes a [`HoistedClusterEpistasisTable`] from `PVEP` binary wire bytes (`INV-WIRE-PVEP-SPARSE-1`).
    pub fn decode_wire_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let hdr = parse_pvep_header(bytes)?;
        let mut cursor = PVEP_HEADER_BYTES;
        let sparse_words_start = cursor;
        cursor += hdr.nnz_masks * hdr.words_per_mask * 8;

        let DecodedPvepF32Sections {
            dms_delta_e,
            dms_delta_e_epistatic,
            col_apc_marginal,
            contact_offsets,
        } = decode_pvep_f32_and_offsets(bytes, hdr.c_len, hdr.has_epistatic_dms, &mut cursor)?;
        let couplings_f32_start = cursor;
        cursor += hdr.n_couplings * 12;
        let sparse_cols_start = cursor;
        cursor += hdr.nnz_masks * 2;

        let mut contact_neighbors = Vec::with_capacity(hdr.n_contacts);
        for _ in 0..hdr.n_contacts {
            contact_neighbors.push(read_u16_le(bytes, cursor));
            cursor += 2;
        }
        let couplings_cols_start = cursor;
        cursor += hdr.n_couplings * 4;
        let sparse_slots_start = cursor;
        cursor += hdr.nnz_masks;

        let (centroid_residues, dominant_residues, ultraconserved_flags) =
            decode_pvep_residue_flags(bytes, hdr.c_len, cursor);

        let (col_residue_masks, col_ins_counts) = decode_pvep_sparse_masks(
            bytes,
            &hdr,
            sparse_words_start,
            sparse_cols_start,
            sparse_slots_start,
        )?;
        let top_couplings = decode_pvep_couplings(
            bytes,
            hdr.n_couplings,
            couplings_f32_start,
            couplings_cols_start,
        )?;
        let csr_table = HoistedColumn3dContacts {
            offsets: contact_offsets,
            neighbors: contact_neighbors,
            cutoff_angstroms: hdr.cutoff_angstroms,
        };
        csr_table.validate(hdr.c_len)?;
        let (contacts_3d, apc_background) = match hdr.gating_mode {
            EpistasisGatingMode::Contact3dGated => {
                (Some(csr_table), ApcBackgroundState::Uncomputed)
            }
            EpistasisGatingMode::ApcBackgroundCorrected => {
                let apc_state = if hdr.effective_neff >= MIN_EPISTASIS_PAIRWISE_NEFF {
                    ApcBackgroundState::Computed {
                        col_apc_marginal,
                        mean_apc_mi: hdr.mean_apc_mi,
                        apc_coupled_pairs: (hdr.n_contacts > 0).then_some(csr_table),
                    }
                } else {
                    ApcBackgroundState::Uncomputed
                };
                (None, apc_state)
            }
        };

        let col_indel_profile = hoist_column_indel_profiles(
            &centroid_residues,
            &col_residue_masks,
            &col_ins_counts,
            hdr.sampled_rows,
            hdr.effective_neff,
        );

        Ok(Self {
            cluster_id: hdr.cluster_id,
            centroid_residues,
            sampled_rows: hdr.sampled_rows,
            effective_neff: hdr.effective_neff,
            col_residue_masks,
            col_ins_counts,
            col_indel_profile,
            fitness_model: hdr.fitness_model,
            dms_delta_e,
            dms_delta_e_epistatic,
            ultraconserved_flags,
            dominant_residues,
            epistasis_report: ColumnEpistasisReport {
                cluster_id: hdr.cluster_id,
                evaluated_seqs: hdr.evaluated_seqs,
                active_columns: hdr.active_columns,
                coordinate_frame: EpistasisCoordinateFrame::Centroid,
                top_couplings,
            },
            gating_mode: hdr.gating_mode,
            contacts_3d,
            apc_background,
            apc_coupled_mi_bits: super::evaluator::ApcEdgeMiCache(None),
        })
    }
}

struct ParsedPvepHeader {
    gating_mode: EpistasisGatingMode,
    fitness_model: EpistaticFitnessModel,
    has_epistatic_dms: bool,
    sampled_rows: u16,
    cluster_id: ClusterId,
    c_len: usize,
    words_per_mask: usize,
    nnz_masks: usize,
    n_contacts: usize,
    n_couplings: usize,
    active_columns: u16,
    evaluated_seqs: u32,
    mean_apc_mi: f32,
    cutoff_angstroms: f32,
    effective_neff: f32,
}

fn validate_pvep_fitness_model_state(
    fitness_model: EpistaticFitnessModel,
    has_epistatic_dms: bool,
    c_len: usize,
) -> anyhow::Result<()> {
    if c_len == 0 && has_epistatic_dms {
        anyhow::bail!("PVEP has_epistatic_dms flag cannot be set when c_len == 0");
    }
    match fitness_model {
        EpistaticFitnessModel::IndependentDirichlet if has_epistatic_dms => {
            anyhow::bail!("PVEP IndependentDirichlet forbids has_epistatic_dms flag");
        }
        EpistaticFitnessModel::GemmeTraceAndMinDist if c_len < 2 || !has_epistatic_dms => {
            anyhow::bail!(
                "PVEP GemmeTraceAndMinDist requires c_len >= 2 and has_epistatic_dms flag (got c_len={c_len}, has_epistatic_dms={has_epistatic_dms})"
            );
        }
        EpistaticFitnessModel::IndependentDirichlet
        | EpistaticFitnessModel::GemmeTraceAndMinDist
        | EpistaticFitnessModel::PottsDirectCoupling
        | EpistaticFitnessModel::GemmePlusPottsEnsemble => Ok(()),
    }
}

fn compute_pvep_expected_bytes(hdr: &ParsedPvepHeader) -> anyhow::Result<usize> {
    let dms_section_bytes = hdr
        .c_len
        .checked_mul(20)
        .and_then(|c| c.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("PVEP dms_delta_e byte size overflow"))?;
    let epi_section_bytes = if hdr.has_epistatic_dms {
        dms_section_bytes
    } else {
        0
    };
    PVEP_HEADER_BYTES
        .checked_add(
            hdr.nnz_masks
                .checked_mul(hdr.words_per_mask)
                .and_then(|v| v.checked_mul(8))
                .ok_or_else(|| anyhow::anyhow!("PVEP sparse_words byte size overflow"))?,
        )
        .and_then(|v| v.checked_add(dms_section_bytes))
        .and_then(|v| v.checked_add(epi_section_bytes))
        .and_then(|v| hdr.c_len.checked_mul(4).and_then(|c| v.checked_add(c)))
        .and_then(|v| {
            hdr.c_len
                .checked_add(1)
                .and_then(|c| c.checked_mul(4))
                .and_then(|c| v.checked_add(c))
        })
        .and_then(|v| {
            hdr.n_couplings
                .checked_mul(12)
                .and_then(|c| v.checked_add(c))
        })
        .and_then(|v| hdr.nnz_masks.checked_mul(2).and_then(|c| v.checked_add(c)))
        .and_then(|v| hdr.n_contacts.checked_mul(2).and_then(|c| v.checked_add(c)))
        .and_then(|v| {
            hdr.n_couplings
                .checked_mul(4)
                .and_then(|c| v.checked_add(c))
        })
        .and_then(|v| v.checked_add(hdr.nnz_masks))
        .and_then(|v| hdr.c_len.checked_mul(3).and_then(|c| v.checked_add(c)))
        .ok_or_else(|| anyhow::anyhow!("PVEP payload section sizes overflow usize"))
}

fn parse_pvep_header(bytes: &[u8]) -> anyhow::Result<ParsedPvepHeader> {
    if bytes.len() < PVEP_HEADER_BYTES {
        anyhow::bail!(
            "PVEP payload truncated: {} bytes < {PVEP_HEADER_BYTES}-byte header",
            bytes.len()
        );
    }
    if bytes[0..4] != WIRE_MAGIC_EPISTASIS {
        anyhow::bail!("Invalid PVEP wire magic (expected b\"PVEP\")");
    }
    let version = bytes[4];
    if version != WIRE_VERSION_EPISTASIS {
        anyhow::bail!(
            "Unsupported PVEP wire version {version} (expected {WIRE_VERSION_EPISTASIS})"
        );
    }
    let gating_mode = EpistasisGatingMode::from_u8(bytes[5])
        .ok_or_else(|| anyhow::anyhow!("Invalid PVEP gating_mode discriminant {}", bytes[5]))?;
    let sampled_rows = read_u16_le(bytes, 6);
    if usize::from(sampled_rows) > MAX_EPISTASIS_SAMPLED_ROWS {
        anyhow::bail!(
            "PVEP sampled_rows {sampled_rows} exceeds maximum {MAX_EPISTASIS_SAMPLED_ROWS}"
        );
    }
    let cluster_id = ClusterId::new(read_u32_le(bytes, 8))
        .ok_or_else(|| anyhow::anyhow!("PVEP cluster_id must be non-zero"))?;
    let c_len = usize::from(read_u16_le(bytes, 12));
    let words_per_mask = usize::from(read_u16_le(bytes, 14));
    if words_per_mask > SAMPLED_ROW_BITMASK_WORDS {
        anyhow::bail!("PVEP words_per_mask {words_per_mask} exceeds {SAMPLED_ROW_BITMASK_WORDS}");
    }
    let mean_apc_mi = read_f32_le(bytes, 32);
    let cutoff_angstroms = read_f32_le(bytes, 36);
    let effective_neff = read_f32_le(bytes, 40);
    if !mean_apc_mi.is_finite()
        || !cutoff_angstroms.is_finite()
        || cutoff_angstroms < 0.0
        || !effective_neff.is_finite()
        || effective_neff < 0.0
    {
        anyhow::bail!("PVEP header scalars must be finite and non-negative where applicable");
    }
    let fitness_model = EpistaticFitnessModel::from_u8(bytes[44])
        .ok_or_else(|| anyhow::anyhow!("Invalid PVEP fitness_model discriminant {}", bytes[44]))?;
    let flags = bytes[45];
    if flags & !PVEP_FLAG_HAS_EPISTATIC_DMS != 0 {
        anyhow::bail!("Unsupported PVEP header flags 0x{flags:02x}");
    }
    let reserved = read_u16_le(bytes, 46);
    if reserved != 0 {
        anyhow::bail!("PVEP reserved header pad must be 0, got {reserved}");
    }
    let has_epistatic_dms = (flags & PVEP_FLAG_HAS_EPISTATIC_DMS) != 0;
    validate_pvep_fitness_model_state(fitness_model, has_epistatic_dms, c_len)?;

    let hdr = ParsedPvepHeader {
        gating_mode,
        fitness_model,
        has_epistatic_dms,
        sampled_rows,
        cluster_id,
        c_len,
        words_per_mask,
        nnz_masks: read_u32_le(bytes, 16) as usize,
        n_contacts: read_u32_le(bytes, 20) as usize,
        n_couplings: usize::from(read_u16_le(bytes, 24)),
        active_columns: read_u16_le(bytes, 26),
        evaluated_seqs: read_u32_le(bytes, 28),
        mean_apc_mi,
        cutoff_angstroms,
        effective_neff,
    };
    let expected_bytes = compute_pvep_expected_bytes(&hdr)?;
    if bytes.len() != expected_bytes {
        anyhow::bail!(
            "PVEP payload size mismatch: got {} bytes, expected {expected_bytes} bytes",
            bytes.len()
        );
    }
    Ok(hdr)
}

struct DecodedPvepF32Sections {
    dms_delta_e: Vec<[f32; 20]>,
    dms_delta_e_epistatic: Vec<[f32; 20]>,
    col_apc_marginal: Vec<f32>,
    contact_offsets: Vec<u32>,
}

fn decode_pvep_f32_and_offsets(
    bytes: &[u8],
    c_len: usize,
    has_epistatic_dms: bool,
    cursor: &mut usize,
) -> anyhow::Result<DecodedPvepF32Sections> {
    let mut dms_delta_e = vec![[0.0f32; 20]; c_len];
    for (col_idx, row) in dms_delta_e.iter_mut().enumerate() {
        for (aa_idx, slot) in row.iter_mut().enumerate() {
            let v = read_f32_le(bytes, *cursor);
            if !v.is_finite() {
                anyhow::bail!("PVEP non-finite dms_delta_e at ({col_idx}, {aa_idx})");
            }
            *slot = v;
            *cursor += 4;
        }
    }
    let dms_delta_e_epistatic = if has_epistatic_dms {
        let mut epi = vec![[0.0f32; 20]; c_len];
        for (col_idx, (epi_row, total_row)) in epi.iter_mut().zip(dms_delta_e.iter()).enumerate() {
            for (aa_idx, (epi_slot, &total_val)) in
                epi_row.iter_mut().zip(total_row.iter()).enumerate()
            {
                let v = read_f32_le(bytes, *cursor);
                if !v.is_finite() {
                    anyhow::bail!("PVEP non-finite dms_delta_e_epistatic at ({col_idx}, {aa_idx})");
                }
                if !(total_val - v).is_finite() {
                    anyhow::bail!(
                        "PVEP dms_delta_e - dms_delta_e_epistatic overflow at ({col_idx}, {aa_idx})"
                    );
                }
                *epi_slot = v;
                *cursor += 4;
            }
        }
        epi
    } else {
        Vec::new()
    };
    let mut col_apc_marginal = Vec::with_capacity(c_len);
    for _ in 0..c_len {
        col_apc_marginal.push(read_f32_le(bytes, *cursor));
        *cursor += 4;
    }
    let mut contact_offsets = Vec::with_capacity(c_len + 1);
    for _ in 0..=c_len {
        contact_offsets.push(read_u32_le(bytes, *cursor));
        *cursor += 4;
    }
    Ok(DecodedPvepF32Sections {
        dms_delta_e,
        dms_delta_e_epistatic,
        col_apc_marginal,
        contact_offsets,
    })
}

fn decode_pvep_residue_flags(
    bytes: &[u8],
    c_len: usize,
    start: usize,
) -> (Vec<Residue>, Vec<Residue>, Vec<bool>) {
    let centroid_residues: Vec<Residue> = bytes[start..start + c_len]
        .iter()
        .map(|&b| Residue::from_u8(b).unwrap_or(Residue::X))
        .collect();
    let dom_start = start + c_len;
    let dominant_residues: Vec<Residue> = bytes[dom_start..dom_start + c_len]
        .iter()
        .map(|&b| Residue::from_u8(b).unwrap_or(Residue::X))
        .collect();
    let uc_start = dom_start + c_len;
    let ultraconserved_flags: Vec<bool> = bytes[uc_start..uc_start + c_len]
        .iter()
        .map(|&b| b != 0)
        .collect();
    (centroid_residues, dominant_residues, ultraconserved_flags)
}

fn decode_pvep_ins_counts_entry(
    bytes: &[u8],
    hdr: &ParsedPvepHeader,
    col_idx: usize,
    word_base: usize,
    col_ins_counts: &mut Vec<ColumnInsertionCounts>,
) -> anyhow::Result<()> {
    if hdr.words_per_mask == 0 {
        anyhow::bail!("PVEP insertion-counts slot 21 requires words_per_mask >= 1");
    }
    if col_ins_counts.is_empty() {
        col_ins_counts.resize(hdr.c_len, ColumnInsertionCounts::default());
    }
    if col_ins_counts[col_idx].ins_open_rows != 0 {
        anyhow::bail!("PVEP duplicate insertion-counts slot 21 for column {col_idx}");
    }
    let word0_bytes = read_u64_le(bytes, word_base).to_le_bytes();
    if word0_bytes[2] != 0 || word0_bytes[3] != 0 {
        anyhow::bail!("PVEP insertion-counts slot 21 reserved bits 16..32 must be 0");
    }
    let ins_open_rows = u16::from_le_bytes([word0_bytes[0], word0_bytes[1]]);
    let ins_total_residues = u32::from_le_bytes([
        word0_bytes[4],
        word0_bytes[5],
        word0_bytes[6],
        word0_bytes[7],
    ]);
    if ins_open_rows == 0 || ins_open_rows > hdr.sampled_rows {
        anyhow::bail!(
            "PVEP insertion-counts ins_open_rows {ins_open_rows} out of bounds (1..={})",
            hdr.sampled_rows
        );
    }
    if ins_total_residues < u32::from(ins_open_rows) {
        anyhow::bail!(
            "PVEP insertion-counts ins_total_residues {ins_total_residues} < ins_open_rows {ins_open_rows}"
        );
    }
    for w_idx in 1..hdr.words_per_mask {
        if read_u64_le(bytes, word_base + w_idx * 8) != 0 {
            anyhow::bail!("PVEP insertion-counts slot 21 trailing word {w_idx} must be 0");
        }
    }
    col_ins_counts[col_idx] = ColumnInsertionCounts {
        ins_open_rows,
        ins_total_residues,
    };
    Ok(())
}

fn decode_pvep_sparse_masks(
    bytes: &[u8],
    hdr: &ParsedPvepHeader,
    sparse_words_start: usize,
    sparse_cols_start: usize,
    sparse_slots_start: usize,
) -> anyhow::Result<(Vec<[SampledRowBitmask; 21]>, Vec<ColumnInsertionCounts>)> {
    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; hdr.c_len];
    let mut col_ins_counts: Vec<ColumnInsertionCounts> = Vec::new();
    for idx in 0..hdr.nnz_masks {
        let col_idx = usize::from(read_u16_le(bytes, sparse_cols_start + idx * 2));
        let slot_u8 = bytes[sparse_slots_start + idx];
        if col_idx >= hdr.c_len {
            anyhow::bail!("PVEP sparse bitmask coordinate ({col_idx}, {slot_u8}) out of bounds");
        }
        let word_base = sparse_words_start + idx * hdr.words_per_mask * 8;
        if slot_u8 == PVEP_INS_COUNTS_SLOT {
            decode_pvep_ins_counts_entry(bytes, hdr, col_idx, word_base, &mut col_ins_counts)?;
            continue;
        }
        let slot = usize::from(slot_u8);
        if slot >= 21 {
            anyhow::bail!("PVEP sparse bitmask coordinate ({col_idx}, {slot}) out of bounds");
        }
        let mask = &mut col_residue_masks[col_idx][slot];
        for w_idx in 0..hdr.words_per_mask {
            mask.0[w_idx] = read_u64_le(bytes, word_base + w_idx * 8);
        }
    }
    Ok((col_residue_masks, col_ins_counts))
}

fn decode_pvep_couplings(
    bytes: &[u8],
    n_couplings: usize,
    couplings_f32_start: usize,
    couplings_cols_start: usize,
) -> anyhow::Result<Vec<ColumnEpistasisCoupling>> {
    let mut top_couplings = Vec::with_capacity(n_couplings);
    for k in 0..n_couplings {
        let f_base = couplings_f32_start + k * 12;
        let c_base = couplings_cols_start + k * 4;
        let raw_mi_bits = read_f32_le(bytes, f_base);
        let mi_apc_bits = read_f32_le(bytes, f_base + 4);
        let dist = read_f32_le(bytes, f_base + 8);
        let raw_i = read_u16_le(bytes, c_base);
        let raw_j = read_u16_le(bytes, c_base + 2);
        let col_i =
            super::EpistasisColIndex::from_centroid_col0(CentroidCol0::new(raw_i).ok_or_else(
                || anyhow::anyhow!("PVEP coupling col_i {raw_i} exceeds Pos0::MAX_RAW"),
            )?);
        let col_j =
            super::EpistasisColIndex::from_centroid_col0(CentroidCol0::new(raw_j).ok_or_else(
                || anyhow::anyhow!("PVEP coupling col_j {raw_j} exceeds Pos0::MAX_RAW"),
            )?);
        top_couplings.push(ColumnEpistasisCoupling {
            col_i,
            col_j,
            raw_mi_bits,
            mi_apc_bits,
            distance_angstroms: dist.is_finite().then_some(dist),
        });
    }
    Ok(top_couplings)
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    let mut b = [0u8; 2];
    b.copy_from_slice(&bytes[offset..offset + 2]);
    u16::from_le_bytes(b)
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(b)
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(b)
}

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[offset..offset + 4]);
    f32::from_le_bytes(b)
}

/// Encodes a [`HoistedClusterEpistasisTable`] into a `PVEP` v2 binary wire frame (`INV-WIRE-PVEP-SPARSE-1`).
#[inline]
#[must_use]
pub fn encode_epistasis_table_binary(table: &HoistedClusterEpistasisTable) -> Vec<u8> {
    table.encode_wire_bytes()
}

/// Decodes a [`HoistedClusterEpistasisTable`] from a `PVEP` v2 binary wire frame (`INV-WIRE-PVEP-SPARSE-1`).
#[inline]
pub fn decode_epistasis_table_binary(bytes: &[u8]) -> anyhow::Result<HoistedClusterEpistasisTable> {
    HoistedClusterEpistasisTable::decode_wire_bytes(bytes)
}
