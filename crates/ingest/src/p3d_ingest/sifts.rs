//! EBI SIFTS `(PDB_ID, CHAIN)` Cross-Reference Enrichment (`pvault_ingest::p3d_ingest::sifts`).

use super::P3dIngestOptions;
use crate::pdb_ingest::{CompressionWrapping, SeqIdOrigin};
use core::num::NonZeroU16;
use pvault_core::types::{CanonicalSpan0, TaxId};
use pvault_storage::p3d::writer::PreparedP3dChain;
use std::fs;
use std::io::BufRead;
use std::path::Path;

#[derive(Copy, Clone, Debug)]
pub(super) struct SiftsChainProvenance {
    pub(super) first_modeled_polymer_seq: Option<i32>,
    pub(super) seq_origin: SeqIdOrigin,
    pub(super) has_explicit_db_align: bool,
}

#[derive(Clone, Debug)]
struct SiftsChainUniprotEntry {
    uniprot_accession: Box<str>,
    span_start_1based: Option<NonZeroU16>,
    res_beg: Option<i32>,
    pdb_beg: Option<i32>,
}

#[derive(Clone, Debug)]
struct SiftsChainTaxEntry {
    tax_id: TaxId,
    scientific_name: Box<str>,
}

/// Compact EBI SIFTS `(PDB_ID, CHAIN)` cross-reference lookup table (`INV-INGEST-OVER-STARTUP`).
#[derive(Default)]
pub(super) struct SiftsCrossRefTable {
    uniprot_by_chain: std::collections::HashMap<u64, SiftsChainUniprotEntry>,
    taxonomy_by_chain: std::collections::HashMap<u64, SiftsChainTaxEntry>,
}

impl SiftsCrossRefTable {
    #[inline]
    fn pack_pdb_chain_key(pdb_id: &str, chain_id: &str) -> Option<u64> {
        let pdb_bytes = pdb_id.trim().as_bytes();
        let chain_bytes = chain_id.trim().as_bytes();
        if pdb_bytes.len() != 4 || chain_bytes.is_empty() || chain_bytes.len() > 4 {
            return None;
        }
        let mut buf = [0u8; 8];
        for (i, &b) in pdb_bytes.iter().enumerate() {
            buf[i] = b.to_ascii_uppercase();
        }
        for (i, &b) in chain_bytes.iter().enumerate() {
            buf[4 + i] = b;
        }
        Some(u64::from_le_bytes(buf))
    }

    #[inline]
    fn pack_accession_key(accession: &str) -> Option<u64> {
        let (pdb_part, chain_part) = accession.split_once('_')?;
        Self::pack_pdb_chain_key(pdb_part, chain_part)
    }

    fn open_tsv_reader(path: &Path) -> anyhow::Result<Box<dyn BufRead>> {
        let file = fs::File::open(path)
            .map_err(|e| anyhow::anyhow!("Failed to open SIFTS TSV '{}': {e}", path.display()))?;
        let mut reader = std::io::BufReader::with_capacity(64 * 1024, file);
        let peek = reader.fill_buf()?;
        let hint = path.file_name().and_then(|s| s.to_str());
        if CompressionWrapping::detect(hint, peek) == CompressionWrapping::Gzip {
            Ok(Box::new(std::io::BufReader::with_capacity(
                64 * 1024,
                flate2::bufread::MultiGzDecoder::new(reader),
            )))
        } else {
            Ok(Box::new(reader))
        }
    }

    pub(super) fn load_from_options(options: &P3dIngestOptions) -> anyhow::Result<Self> {
        let mut table = Self::default();
        if let Some(ref unp_path) = options.sifts_uniprot_tsv {
            table.load_uniprot_tsv(unp_path)?;
        }
        if let Some(ref tax_path) = options.sifts_taxonomy_tsv {
            table.load_taxonomy_tsv(tax_path)?;
        }
        Ok(table)
    }

    fn load_uniprot_tsv(&mut self, path: &Path) -> anyhow::Result<()> {
        let mut reader = Self::open_tsv_reader(path)?;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let mut cols = trimmed.split('\t');
                if let (Some(pdb_col), Some(chain_col), Some(sp_col)) =
                    (cols.next(), cols.next(), cols.next())
                    && !pdb_col.eq_ignore_ascii_case("PDB")
                    && let Some(key) = Self::pack_pdb_chain_key(pdb_col, chain_col)
                {
                    let sp_trimmed = sp_col.trim();
                    if !sp_trimmed.is_empty() && sp_trimmed != "?" && sp_trimmed != "." {
                        // Standard 9-column SIFTS: col3 = RES_BEG, col5 = PDB_BEG, col7 = SP_BEG;
                        // 4-column simplified TSV: col3 = SP_BEG (cols 4..8 absent).
                        let c3 = cols.next();
                        let _c4 = cols.next();
                        let c5 = cols.next();
                        let _c6 = cols.next();
                        let c7 = cols.next();
                        let (sp_beg_raw, res_beg, pdb_beg) = if let Some(sp7) = c7 {
                            (
                                sp7,
                                c3.and_then(|s| s.trim().parse::<i32>().ok()),
                                c5.and_then(|s| s.trim().parse::<i32>().ok()),
                            )
                        } else {
                            (c3.unwrap_or(""), None, None)
                        };
                        let sp_beg = sp_beg_raw
                            .trim()
                            .parse::<u16>()
                            .ok()
                            .and_then(NonZeroU16::new);
                        self.uniprot_by_chain
                            .entry(key)
                            .and_modify(|existing| {
                                if existing.uniprot_accession.as_ref() == sp_trimmed
                                    && let Some(new_beg) = sp_beg
                                    && existing.span_start_1based.is_none_or(|prev| new_beg < prev)
                                {
                                    existing.span_start_1based = Some(new_beg);
                                    existing.res_beg = res_beg;
                                    existing.pdb_beg = pdb_beg;
                                }
                            })
                            .or_insert_with(|| SiftsChainUniprotEntry {
                                uniprot_accession: sp_trimmed.into(),
                                span_start_1based: sp_beg,
                                res_beg,
                                pdb_beg,
                            });
                    }
                }
            }
            line.clear();
        }
        Ok(())
    }

    fn load_taxonomy_tsv(&mut self, path: &Path) -> anyhow::Result<()> {
        let mut reader = Self::open_tsv_reader(path)?;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let mut cols = trimmed.split('\t');
                if let (Some(pdb_col), Some(chain_col), Some(tax_col)) =
                    (cols.next(), cols.next(), cols.next())
                    && !pdb_col.eq_ignore_ascii_case("PDB")
                    && let Some(key) = Self::pack_pdb_chain_key(pdb_col, chain_col)
                    && let Some(tax_id) = tax_col.trim().parse::<u32>().ok().and_then(TaxId::new)
                {
                    let sci_name = cols.next().map_or("", str::trim);
                    self.taxonomy_by_chain
                        .entry(key)
                        .or_insert_with(|| SiftsChainTaxEntry {
                            tax_id,
                            scientific_name: sci_name.into(),
                        });
                }
            }
            line.clear();
        }
        Ok(())
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.uniprot_by_chain.is_empty() && self.taxonomy_by_chain.is_empty()
    }

    #[inline]
    pub(super) fn enrich_prepared_chain(
        &self,
        chain: &mut PreparedP3dChain,
        prov: Option<SiftsChainProvenance>,
    ) {
        if self.is_empty() {
            return;
        }
        let Some(key) = Self::pack_accession_key(&chain.accession) else {
            return;
        };
        if let Some(unp) = self.uniprot_by_chain.get(&key) {
            if chain
                .secondary_accession
                .as_deref()
                .is_none_or(str::is_empty)
            {
                chain.secondary_accession = Some(unp.uniprot_accession.to_string());
            }
            let allow_span_override = chain.ref_segments.is_empty()
                && prov.map_or_else(
                    || chain.span.start().get() == 0,
                    |p| !p.has_explicit_db_align,
                );
            if allow_span_override && let Some(sp_beg) = unp.span_start_1based {
                let delta_lead = prov
                    .and_then(|p| {
                        let first_mod = p.first_modeled_polymer_seq?;
                        let sifts_beg = match p.seq_origin {
                            SeqIdOrigin::LabelPolySeq => unp.res_beg,
                            SeqIdOrigin::AuthorResSeq => unp.pdb_beg.or(unp.res_beg),
                        }?;
                        (first_mod >= sifts_beg)
                            .then(|| u16::try_from(first_mod - sifts_beg).ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                let sp_start_0based = sp_beg.get().saturating_sub(1).saturating_add(delta_lead);
                if let Some(updated_span) =
                    CanonicalSpan0::from_raw(sp_start_0based, chain.span.len_u16())
                {
                    chain.span = updated_span;
                }
            }
        }
        if let Some(tax) = self.taxonomy_by_chain.get(&key) {
            if chain.tax_id.is_none() {
                chain.tax_id = Some(tax.tax_id);
            }
            if !tax.scientific_name.is_empty() && !chain.description.contains("OS=") {
                use core::fmt::Write as _;
                let _ = write!(chain.description, " [OS={}]", tax.scientific_name);
            }
        }
    }
}
