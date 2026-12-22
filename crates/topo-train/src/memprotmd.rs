//! Commercial-Clean `MemProtMD` (`CC-BY-4.0`) Bilayer Span Parser, Whole-Chain Validator,
//! Deterministic Multi-PDB Selector, and Eukaryotic `AlphaTM` Experimental Covalent `NAG`
//! Orientation Anchor Synthesizer (`INV-DATA-LICENSE-ALLOWLIST-1`, `INV-TOPO-V4-MEMPROTMD-AND-NAG-1`).

use crate::crf_labels::{SortingPrefixSpec, Span1Based};
use crate::types::{CoarseTaxonomy, CommercialSpdxLicense, TopoProteinClass};
use crate::uniprot_tsv::{
    FtEvidenceTier, ParsedTopoDomFt, ParsedTransitFt, TopoDomSide, TransitKind, TransmemKind,
    normalize_accession_stem,
};
use anyhow::{Context, Result, bail, ensure};
use pvault_core::types::Residue;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Minimum modeled precursor residue count permitting admission when modeled coverage `< 50%`.
pub const MIN_MEMPROTMD_MODELED_AA: usize = 100;

/// Verified commercial-clean `MemProtMD` (`CC-BY-4.0`) membrane-spanning PDB chain mapped onto
/// canonical `UniProt` precursor coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct MemProtMdRecord {
    pub accession: String,
    pub tax_id: u32,
    pub pdb_id: String,
    pub chain_id: String,
    pub resolution_angstrom: f32,
    pub tm_class: TransmemKind,
    /// Contiguous PDB-modeled residue segments mapped onto 1-based canonical precursor coordinates.
    pub modeled_intervals: Vec<Span1Based>,
    /// Strictly monotonic, non-overlapping 1-based TM/OMP spans (`len >= 1`).
    pub spans: Vec<Span1Based>,
    /// Per-span bilayer traversal directions (`+1` or `-1`; strictly alternating, `len == spans.len()`).
    pub span_directions: Vec<i8>,
    pub spdx_license: CommercialSpdxLicense,
    /// Optional canonical precursor amino acid sequence (`SeqHash64`-checked against vault sequences).
    pub inline_sequence: Option<String>,
}

impl MemProtMdRecord {
    /// Total number of PDB-modeled precursor residues across [`Self::modeled_intervals`].
    #[must_use]
    pub fn modeled_coverage_aa(&self) -> usize {
        self.modeled_intervals
            .iter()
            .map(|iv| usize::from(iv.end_1based.saturating_sub(iv.start_1based)) + 1)
            .sum()
    }

    /// Earliest 1-based modeled precursor residue (`u16::MAX` if empty).
    #[must_use]
    pub fn earliest_modeled_1based(&self) -> u16 {
        self.modeled_intervals
            .iter()
            .map(|iv| iv.start_1based)
            .min()
            .unwrap_or(u16::MAX)
    }
}

/// Experimental covalent `NAG` N-glycosylation (`N-X-S/T`) Outside/Lumenal orientation anchor
/// extracted from `CC0-1.0` wwPDB mmCIF structures (`INV-DATA-LICENSE-ALLOWLIST-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NagOrientationAnchor {
    pub accession: String,
    pub pdb_id: String,
    pub chain_id: String,
    pub pos_1based: u16,
    pub spdx_license: CommercialSpdxLicense,
}

/// Validated whole-chain `MemProtMD` observability mask and coordinates ready for CRF masking.
#[derive(Clone, Debug)]
pub struct ValidatedMemProtMdChain {
    pub slab_observed: Vec<bool>,
    pub earliest_modeled_1based: u16,
}

/// Streams a commercial-clean `MemProtMD` TSV (`INV-DATA-LICENSE-ALLOWLIST-1`), failing closed on
/// any non-allowlisted SPDX license, empty spans, direction count mismatch, or malformed span range.
pub fn parse_memprotmd_tsv(path: &Path) -> Result<Vec<MemProtMdRecord>> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open MemProtMD TSV {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut header = String::new();
    if reader.read_line(&mut header)? == 0 {
        bail!("MemProtMD TSV {} is empty", path.display());
    }
    let col_map = header_column_map(&header);
    for req in [
        "accession",
        "pdb_id",
        "chain_id",
        "tm_class",
        "spans",
        "span_directions",
        "modeled_intervals",
        "spdx_license",
    ] {
        ensure!(
            col_map.contains_key(req),
            "MemProtMD TSV {} missing required column '{req}'",
            path.display()
        );
    }

    let mut out = Vec::new();
    let mut line = String::new();
    let mut line_no = 1usize;
    while reader.read_line(&mut line)? > 0 {
        line_no += 1;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            line.clear();
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let rec = parse_memprotmd_row(&cols, &col_map, path, line_no)?;
        out.push(rec);
        line.clear();
    }
    Ok(out)
}

fn parse_memprotmd_row(
    cols: &[&str],
    col_map: &HashMap<String, usize>,
    path: &Path,
    line_no: usize,
) -> Result<MemProtMdRecord> {
    let spdx_raw = col_str(cols, col_map, "spdx_license");
    let Some(spdx_license) = CommercialSpdxLicense::parse_allowlisted(spdx_raw) else {
        bail!(
            "INV-DATA-LICENSE-ALLOWLIST-1 VIOLATION in {}:{line_no}: forbidden or unknown SPDX license '{spdx_raw}' (only CC-BY-4.0 and CC0-1.0 allowed)",
            path.display()
        );
    };
    let acc = normalize_accession_stem(col_str(cols, col_map, "accession"));
    ensure!(
        !acc.is_empty(),
        "MemProtMD TSV {}:{line_no} has empty accession",
        path.display()
    );
    let tax_id = col_str(cols, col_map, "tax_id").parse::<u32>().unwrap_or(0);
    let pdb_id = col_str(cols, col_map, "pdb_id").to_ascii_lowercase();
    let chain_id = col_str(cols, col_map, "chain_id").to_owned();
    let resolution_angstrom = col_str(cols, col_map, "resolution")
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(99.0);
    let tm_class = match col_str(cols, col_map, "tm_class")
        .to_ascii_lowercase()
        .as_str()
    {
        "alpha" | "alphatm" | "alpha_tm" | "helical" => TransmemKind::AlphaHelical,
        "beta" | "betaomp" | "beta_omp" | "beta_strand" => TransmemKind::BetaStranded,
        other => bail!(
            "MemProtMD TSV {}:{line_no} has invalid tm_class '{other}'",
            path.display()
        ),
    };
    let spans = parse_span_list(col_str(cols, col_map, "spans"))
        .with_context(|| format!("Invalid spans in {}:{line_no}", path.display()))?;
    ensure!(
        !spans.is_empty(),
        "INV-TOPO-V4-MEMPROTMD-AND-NAG-1 VIOLATION in {}:{line_no}: MemProtMD record '{acc}' has 0 TM spans",
        path.display()
    );
    let span_directions = parse_direction_list(col_str(cols, col_map, "span_directions"))
        .with_context(|| format!("Invalid span_directions in {}:{line_no}", path.display()))?;
    ensure!(
        span_directions.len() == spans.len(),
        "INV-TOPO-V4-MEMPROTMD-AND-NAG-1 VIOLATION in {}:{line_no}: span_directions len {} != spans len {}",
        path.display(),
        span_directions.len(),
        spans.len()
    );
    let modeled_intervals = parse_span_list(col_str(cols, col_map, "modeled_intervals"))
        .with_context(|| format!("Invalid modeled_intervals in {}:{line_no}", path.display()))?;
    ensure!(
        !modeled_intervals.is_empty(),
        "MemProtMD TSV {}:{line_no}: record '{acc}' has empty modeled_intervals",
        path.display()
    );
    let seq_raw = col_str(cols, col_map, "sequence");
    let inline_sequence = (!seq_raw.is_empty()).then(|| seq_raw.to_owned());

    Ok(MemProtMdRecord {
        accession: acc,
        tax_id,
        pdb_id,
        chain_id,
        resolution_angstrom,
        tm_class,
        modeled_intervals,
        spans,
        span_directions,
        spdx_license,
        inline_sequence,
    })
}

/// Streams a commercial-clean `CC0-1.0` wwPDB `NAG` orientation anchor TSV, failing closed on any
/// non-allowlisted SPDX license (`INV-DATA-LICENSE-ALLOWLIST-1`).
pub fn parse_nag_anchors_tsv(path: &Path) -> Result<HashMap<String, Vec<NagOrientationAnchor>>> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open NAG anchors TSV {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut header = String::new();
    if reader.read_line(&mut header)? == 0 {
        bail!("NAG anchors TSV {} is empty", path.display());
    }
    let col_map = header_column_map(&header);
    for req in [
        "accession",
        "pdb_id",
        "chain_id",
        "pos_1based",
        "spdx_license",
    ] {
        ensure!(
            col_map.contains_key(req),
            "NAG anchors TSV {} missing required column '{req}'",
            path.display()
        );
    }

    let mut by_acc: HashMap<String, Vec<NagOrientationAnchor>> = HashMap::new();
    let mut line = String::new();
    let mut line_no = 1usize;
    while reader.read_line(&mut line)? > 0 {
        line_no += 1;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            line.clear();
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let spdx_raw = col_str(&cols, &col_map, "spdx_license");
        let Some(spdx_license) = CommercialSpdxLicense::parse_allowlisted(spdx_raw) else {
            bail!(
                "INV-DATA-LICENSE-ALLOWLIST-1 VIOLATION in {}:{line_no}: forbidden or unknown SPDX license '{spdx_raw}'",
                path.display()
            );
        };
        let acc = normalize_accession_stem(col_str(&cols, &col_map, "accession"));
        let pos_1based = col_str(&cols, &col_map, "pos_1based")
            .parse::<u16>()
            .with_context(|| format!("Invalid pos_1based in {}:{line_no}", path.display()))?;
        ensure!(
            !acc.is_empty() && pos_1based > 0,
            "NAG anchors TSV {}:{line_no} has empty accession or zero pos_1based",
            path.display()
        );
        let anchor = NagOrientationAnchor {
            accession: acc.clone(),
            pdb_id: col_str(&cols, &col_map, "pdb_id").to_ascii_lowercase(),
            chain_id: col_str(&cols, &col_map, "chain_id").to_owned(),
            pos_1based,
            spdx_license,
        };
        by_acc.entry(acc).or_default().push(anchor);
        line.clear();
    }
    for anchors in by_acc.values_mut() {
        anchors.sort_unstable_by(|a, b| {
            a.pos_1based
                .cmp(&b.pos_1based)
                .then_with(|| a.pdb_id.cmp(&b.pdb_id))
                .then_with(|| a.chain_id.cmp(&b.chain_id))
        });
        anchors.dedup_by(|a, b| a.pos_1based == b.pos_1based);
    }
    Ok(by_acc)
}

/// Deterministically selects one canonical [`MemProtMdRecord`] per accession stem ordered by
/// `(modeled_coverage_aa DESC, resolution_angstrom ASC, pdb_id ASC, chain_id ASC)`
/// (`INV-TOPO-V4-MEMPROTMD-AND-NAG-1`, permutation-invariant).
#[must_use]
pub fn select_best_memprotmd_by_accession(
    records: Vec<MemProtMdRecord>,
) -> HashMap<String, MemProtMdRecord> {
    let mut best: HashMap<String, MemProtMdRecord> = HashMap::new();
    for rec in records {
        match best.get(&rec.accession) {
            Some(existing) if !memprotmd_ranks_better(&rec, existing) => {}
            _ => {
                best.insert(rec.accession.clone(), rec);
            }
        }
    }
    best
}

fn memprotmd_ranks_better(cand: &MemProtMdRecord, existing: &MemProtMdRecord) -> bool {
    let c_cov = cand.modeled_coverage_aa();
    let e_cov = existing.modeled_coverage_aa();
    if c_cov != e_cov {
        return c_cov > e_cov;
    }
    let c_res = cand.resolution_angstrom.to_bits();
    let e_res = existing.resolution_angstrom.to_bits();
    if c_res != e_res {
        return cand.resolution_angstrom < existing.resolution_angstrom;
    }
    (cand.pdb_id.as_str(), cand.chain_id.as_str())
        < (existing.pdb_id.as_str(), existing.chain_id.as_str())
}

/// Validates whole-chain `MemProtMD` invariants against a decoded precursor of length `seq_len`:
/// 1. Non-empty `spans`, `span_directions.len() == spans.len()`.
/// 2. Strict alternation of `span_directions` (`+1, -1, +1, ...` or `-1, +1, -1, ...`).
/// 3. Strictly monotonic, non-overlapping spans with `1 <= start <= end <= seq_len` (no clipping).
/// 4. Strict `1 <= start <= end <= seq_len` on all `modeled_intervals`, covering 100% of TM spans,
///    and satisfying `modeled_count * 2 >= seq_len || modeled_count >= MIN_MEMPROTMD_MODELED_AA`.
#[must_use]
pub fn validate_memprotmd_whole_chain(
    rec: &MemProtMdRecord,
    seq_len: usize,
) -> Option<ValidatedMemProtMdChain> {
    if seq_len == 0 || rec.spans.is_empty() || rec.span_directions.len() != rec.spans.len() {
        return None;
    }
    // Strict direction alternation (+1, -1, +1, ... or -1, +1, -1, ...).
    for (idx, &dir) in rec.span_directions.iter().enumerate() {
        if dir != 1 && dir != -1 {
            return None;
        }
        if idx > 0 && dir == rec.span_directions[idx - 1] {
            return None;
        }
    }
    // Strict bounds & monotonic non-overlap on TM spans (no silent clipping).
    let mut prev_end = 0u16;
    for sp in &rec.spans {
        if sp.start_1based == 0
            || sp.end_1based < sp.start_1based
            || usize::from(sp.end_1based) > seq_len
            || sp.start_1based <= prev_end
        {
            return None;
        }
        prev_end = sp.end_1based;
    }
    // Build PDB observability mask with strict bounds (no silent clipping).
    let mut slab_observed = vec![false; seq_len];
    let mut earliest = u16::MAX;
    for iv in &rec.modeled_intervals {
        if iv.start_1based == 0
            || iv.end_1based < iv.start_1based
            || usize::from(iv.end_1based) > seq_len
        {
            return None;
        }
        earliest = earliest.min(iv.start_1based);
        let s0 = usize::from(iv.start_1based - 1);
        let e0 = usize::from(iv.end_1based);
        slab_observed[s0..e0].fill(true);
    }
    // All TM spans must be covered by modeled residues.
    for sp in &rec.spans {
        let s0 = usize::from(sp.start_1based - 1);
        let e0 = usize::from(sp.end_1based);
        if !slab_observed[s0..e0].iter().all(|&obs| obs) {
            return None;
        }
    }
    let modeled_count = slab_observed.iter().filter(|&&b| b).count();
    if modeled_count.saturating_mul(2) < seq_len && modeled_count < MIN_MEMPROTMD_MODELED_AA {
        return None;
    }
    Some(ValidatedMemProtMdChain {
        slab_observed,
        earliest_modeled_1based: earliest,
    })
}

/// Returns `true` iff `pos_1based` is a canonical N-glycosylation sequon `N-X-[S|T]` (`X != P`)
/// on `seq`.
#[inline]
#[must_use]
pub fn is_canonical_nglyc_sequon(seq: &[Residue], pos_1based: u16) -> bool {
    let idx = usize::from(pos_1based.saturating_sub(1));
    if pos_1based == 0 || idx + 2 >= seq.len() {
        return false;
    }
    seq[idx] == Residue::N
        && seq[idx + 1] != Residue::P
        && matches!(seq[idx + 2], Residue::S | Residue::T)
}

/// Context for synthesizing Anti-SP-safe eukaryotic `AlphaTM` `NAG` orientation anchors.
#[derive(Copy, Clone, Debug)]
pub struct NagOrientationContext<'a> {
    pub seq: &'a [Residue],
    pub coarse_tax: CoarseTaxonomy,
    pub primary_class: TopoProteinClass,
    pub parsed_transits: &'a [ParsedTransitFt],
    pub verified_sorting: Option<SortingPrefixSpec>,
    pub has_rule_only_sorting: bool,
    pub tm_spans: &'a [Span1Based],
    pub slab_observed: &'a [bool],
    pub earliest_modeled_1based: u16,
    pub anchors: &'a [NagOrientationAnchor],
}

/// Synthesizes full modeled-loop [`ParsedTopoDomFt`] orientation spans from verified covalent
/// `NAG` (`N-X-S/T`) anchors on eukaryotic non-organellar `AlphaTM` `MemProtMD` chains lacking
/// `FT TOPO_DOM` (`INV-TOPO-V4-MEMPROTMD-AND-NAG-1`).
///
/// Returns an empty `Vec` on non-eukaryotic chains, `BetaOmp`, any chain with a parsed `Mtp`/`Ctp`
/// /`DualMitoChloro` `FT TRANSIT` annotation, zero valid anchors, or conflicting anchor parities.
#[must_use]
pub fn synthesize_nag_oriented_topo_doms(ctx: &NagOrientationContext<'_>) -> Vec<ParsedTopoDomFt> {
    if ctx.coarse_tax != CoarseTaxonomy::Euk
        || ctx.primary_class != TopoProteinClass::AlphaTm
        || ctx.tm_spans.is_empty()
        || ctx.anchors.is_empty()
    {
        return Vec::new();
    }
    let has_organellar_transit = ctx.parsed_transits.iter().any(|t| {
        matches!(
            t.kind,
            TransitKind::Mtp | TransitKind::Ctp | TransitKind::DualMitoChloro
        )
    });
    if has_organellar_transit {
        return Vec::new();
    }

    let Some((loop0_is_outside, min_loop0_nag_1based)) = resolve_nag_loop0_parity(ctx) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    let seq_len = ctx.seq.len();
    let k = ctx.tm_spans.len();
    let first_tm_start = ctx.tm_spans[0].start_1based;

    // Loop 0 (strictly Anti-SP-Poisoning safe):
    if let Some(loop0_start) = compute_safe_loop0_start(ctx, first_tm_start, min_loop0_nag_1based) {
        let side = if loop0_is_outside {
            TopoDomSide::Outside
        } else {
            TopoDomSide::Inside
        };
        push_observed_loop_segments(
            &mut out,
            loop0_start,
            first_tm_start - 1,
            side,
            ctx.slab_observed,
        );
    }

    // Loops 1..=K (strictly downstream of TM1, flipping parity across every alternating TM span):
    for loop_idx in 1..=k {
        let start_1 = ctx.tm_spans[loop_idx - 1].end_1based.saturating_add(1);
        let end_1 = if loop_idx < k {
            ctx.tm_spans[loop_idx].start_1based.saturating_sub(1)
        } else {
            u16::try_from(seq_len).unwrap_or(u16::MAX)
        };
        if start_1 > end_1 {
            continue;
        }
        let is_outside = if loop_idx % 2 == 0 {
            loop0_is_outside
        } else {
            !loop0_is_outside
        };
        let side = if is_outside {
            TopoDomSide::Outside
        } else {
            TopoDomSide::Inside
        };
        push_observed_loop_segments(&mut out, start_1, end_1, side, ctx.slab_observed);
    }

    out
}

fn resolve_nag_loop0_parity(ctx: &NagOrientationContext<'_>) -> Option<(bool, Option<u16>)> {
    let mut agreed_loop0_outside: Option<bool> = None;
    let mut min_loop0_nag: Option<u16> = None;

    for anchor in ctx.anchors {
        let p = anchor.pos_1based;
        if usize::from(p) > ctx.seq.len() || !is_canonical_nglyc_sequon(ctx.seq, p) {
            continue;
        }
        let p0 = usize::from(p - 1);
        if !ctx.slab_observed.get(p0).copied().unwrap_or(false) {
            continue;
        }
        let Some(loop_idx) = locate_loop_index_outside_tm(p, ctx.tm_spans) else {
            continue;
        };
        // Anchor is strictly Outside, so loop 0 is Outside iff `loop_idx` is even.
        let implies_loop0_outside = loop_idx.is_multiple_of(2);
        if let Some(prev) = agreed_loop0_outside {
            if prev != implies_loop0_outside {
                return None; // Parity conflict -> fall back cleanly to unoriented TM wildcards.
            }
        } else {
            agreed_loop0_outside = Some(implies_loop0_outside);
        }
        if loop_idx == 0 {
            min_loop0_nag = Some(min_loop0_nag.map_or(p, |cur| cur.min(p)));
        }
    }

    agreed_loop0_outside.map(|o| (o, min_loop0_nag))
}

fn compute_safe_loop0_start(
    ctx: &NagOrientationContext<'_>,
    first_tm_start: u16,
    min_loop0_nag_1based: Option<u16>,
) -> Option<u16> {
    if first_tm_start <= 2 {
        return None;
    }
    if let Some(sort) = ctx.verified_sorting {
        let cleave_end = sort.exact_end_1based?;
        let start = cleave_end.saturating_add(1);
        return (start < first_tm_start).then_some(start);
    }
    if ctx.has_rule_only_sorting || ctx.earliest_modeled_1based > 1 {
        return None;
    }
    let nag_p = min_loop0_nag_1based?;
    let safe_start = nag_p.max(2);
    (safe_start < first_tm_start).then_some(safe_start)
}

fn locate_loop_index_outside_tm(pos_1based: u16, tm_spans: &[Span1Based]) -> Option<usize> {
    let mut loop_idx = 0usize;
    for sp in tm_spans {
        if pos_1based < sp.start_1based {
            return Some(loop_idx);
        }
        if pos_1based <= sp.end_1based {
            return None; // Inside a TM span
        }
        loop_idx += 1;
    }
    Some(loop_idx)
}

fn push_observed_loop_segments(
    out: &mut Vec<ParsedTopoDomFt>,
    start_1based: u16,
    end_1based: u16,
    side: TopoDomSide,
    slab_observed: &[bool],
) {
    let mut cur_start: Option<u16> = None;
    for p1 in start_1based..=end_1based {
        let obs = slab_observed
            .get(usize::from(p1.saturating_sub(1)))
            .copied()
            .unwrap_or(false);
        if obs {
            if cur_start.is_none() {
                cur_start = Some(p1);
            }
        } else if let Some(s) = cur_start.take() {
            out.push(ParsedTopoDomFt {
                start_1based: s,
                end_1based: p1 - 1,
                side,
                evidence: FtEvidenceTier::Gold269,
            });
        }
    }
    if let Some(s) = cur_start {
        out.push(ParsedTopoDomFt {
            start_1based: s,
            end_1based,
            side,
            evidence: FtEvidenceTier::Gold269,
        });
    }
}

fn parse_span_list(raw: &str) -> Result<Vec<Span1Based>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split(';') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let Some((s_str, e_str)) = t.split_once("..").or_else(|| t.split_once('-')) else {
            bail!("Malformed span token '{t}' (expected 'start..end' or 'start-end')");
        };
        let s = s_str.trim().parse::<u16>()?;
        let e = e_str.trim().parse::<u16>()?;
        ensure!(
            s > 0 && e >= s,
            "Invalid 1-based span '{t}' (requires 1 <= start <= end)"
        );
        out.push(Span1Based {
            start_1based: s,
            end_1based: e,
        });
    }
    Ok(out)
}

fn parse_direction_list(raw: &str) -> Result<Vec<i8>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split(';') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let d = t.parse::<i8>()?;
        ensure!(
            d == 1 || d == -1,
            "Invalid span direction '{t}' (expected +1 or -1)"
        );
        out.push(d);
    }
    Ok(out)
}

fn header_column_map(header_line: &str) -> HashMap<String, usize> {
    header_line
        .split('\t')
        .enumerate()
        .map(|(idx, col)| (col.trim().to_ascii_lowercase(), idx))
        .collect()
}

fn col_str<'a>(cols: &[&'a str], map: &HashMap<String, usize>, name: &str) -> &'a str {
    map.get(name)
        .and_then(|&idx| cols.get(idx))
        .copied()
        .unwrap_or("")
        .trim()
}
