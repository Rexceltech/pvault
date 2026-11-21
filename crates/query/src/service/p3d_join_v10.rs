//! `.p3djoin` v10 Builders: Inverted `ClusterId -> PDB` CSR, Cluster-Level `Swiss-Prot`
//! Compartment Consensus (`>= 80%`), and `DomainSlice` Kabsch–Sander DSSP SSOT Parity
//! (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`, `INV-P3D-INGEST-KABSCH-SANDER-DSSP-1`).

use super::colabfold::split_colabfold_template_and_chain;
use super::{
    ClusterCompartmentConsensus, P3dClusterCompartmentMap, P3dClusterPdbIndex, P3dJoinEntry,
    RawClusterCompartmentEntry, RawClusterPdbEntry, VaultService,
};
use core::cmp::Reverse;
use core::num::NonZeroU32;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_core::types::{
    ClusterId, P3dChainId, RawChainAssemblyMeta, RawP3dChainEntry, SecondaryStructure, SeqId,
    SoaStructure3dView, StructureSource, SubcellularLocation, SubcellularLocationSet,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::metadata::{
    MetadataIndex, SortedStemJoinCursor, SpeciesNamespacePresence, UniProtPipePrefixPresence,
};
use pvault_storage::p3d::{
    LocalP3dMmapStorage, StructureVaultReader, quantize_secondary_structure_pcts,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

const COMPARTMENT_PROBES_PER_SWEEP_TASK: usize = 16_384;
const COMPARTMENT_SCAN_LIMIT: NonZeroU32 = match NonZeroU32::new(512) {
    Some(v) => v,
    None => unreachable!(),
};

/// Canonical macro-compartment bitmasks (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
const EXTRA_LOC_MASK: u16 = SubcellularLocation::Secreted.bit_mask()
    | SubcellularLocation::Extracellular.bit_mask()
    | SubcellularLocation::Periplasm.bit_mask();

const MEMBRANE_LOC_MASK: u16 = SubcellularLocation::CellMembrane.bit_mask()
    | SubcellularLocation::EndoplasmicReticulum.bit_mask()
    | SubcellularLocation::Golgi.bit_mask()
    | SubcellularLocation::Vacuole.bit_mask();

const INTRA_LOC_MASK: u16 = SubcellularLocation::Cytoplasm.bit_mask()
    | SubcellularLocation::Nucleus.bit_mask()
    | SubcellularLocation::Mitochondrion.bit_mask()
    | SubcellularLocation::Chloroplast.bit_mask()
    | SubcellularLocation::Peroxisome.bit_mask();

/// Classifies a curated [`SubcellularLocationSet`] into a pure macro-compartment.
///
/// Returns `None` when empty or dual-localized across more than one macro-compartment
/// (preserving dual-localized entries in the cluster denominator while withholding votes).
#[inline]
#[must_use]
pub(super) const fn classify_pure_macro_compartment(
    locs: SubcellularLocationSet,
) -> Option<ClusterCompartmentConsensus> {
    let bits = locs.bits();
    let has_extra = (bits & EXTRA_LOC_MASK) != 0;
    let has_mem = (bits & MEMBRANE_LOC_MASK) != 0;
    let has_intra = (bits & INTRA_LOC_MASK) != 0;
    match (has_extra, has_mem, has_intra) {
        (true, false, false) => Some(ClusterCompartmentConsensus::ExtracellularSecreted),
        (false, true, false) => Some(ClusterCompartmentConsensus::Membrane),
        (false, false, true) => Some(ClusterCompartmentConsensus::Intracellular),
        _ => None,
    }
}

/// Extracts an uppercase 4-character ASCII alphanumeric PDB identifier from an experimental `.p3d`
/// accession (e.g. `"1HHB_A"` -> `*b"1HHB"`), rejecting predicted/non-4-char identifiers.
#[must_use]
fn parse_experimental_pdb_id_4(acc: &str, chain_id: u32) -> Option<[u8; 4]> {
    if acc.is_empty()
        || acc
            .get(..3)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("AF-"))
    {
        return None;
    }
    let (stem, _) = split_colabfold_template_and_chain(acc, chain_id);
    let bytes = stem.as_bytes();
    if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some([
        bytes[0].to_ascii_uppercase(),
        bytes[1].to_ascii_uppercase(),
        bytes[2].to_ascii_uppercase(),
        bytes[3].to_ascii_uppercase(),
    ])
}

/// Computes parent-chain Kabsch–Sander DSSP states when `soa_3d` carries upgraded Kabsch–Sander
/// percentages that diverge from `frame`'s dihedral-encoded `torsions` (`INV-P3D-INGEST-KABSCH-SANDER-DSSP-1`).
///
/// Returns `None` when `frame.secondary_structure_pcts()` already matches `soa_3d`, preserving the
/// zero-reconstruction fast path for already-canonical `.p3d` vaults.
pub(super) fn resolve_parent_kabsch_sander_dssp_states(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    soa_3d: &SoaStructure3dView<'_>,
    chain_id: P3dChainId,
    frame: &AnchoredTorsionFrame,
) -> Option<Vec<SecondaryStructure>> {
    let c_idx = chain_id.get() as usize;
    let soa_pcts = (
        soa_3d.helix_pct_q(c_idx),
        soa_3d.sheet_pct_q(c_idx),
        soa_3d.coil_pct_q(c_idx),
    );
    if soa_pcts.0 > 200 || soa_pcts.1 > 200 || soa_pcts.2 > 200 {
        return None;
    }
    let frame_pcts = quantize_secondary_structure_pcts(frame.secondary_structure_pcts());
    if frame_pcts == soa_pcts {
        return None;
    }
    let residues = p3d.unpack_chain_residues(chain_id).ok()?;
    if residues.len() != frame.torsions.len() {
        return None;
    }
    let atoms = frame.reconstruct_full(&residues).ok()?;
    if atoms.len() != residues.len() {
        return None;
    }
    let dssp = compute_dssp_secondary_structure_with_gaps(&atoms, Some(&residues), &frame.gap_runs);
    (dssp.states.len() == residues.len()).then_some(dssp.states)
}

#[derive(Copy, Clone)]
pub(super) struct ClusterCompartmentBuildConfig {
    pub(super) probe_uniref: bool,
    pub(super) pipe_presence: UniProtPipePrefixPresence,
    pub(super) probe_bare_stems: bool,
    pub(super) exclusively_uniref100: bool,
}

#[derive(Copy, Clone, Debug)]
struct ClusterPdbCandidate {
    cluster_id: u32,
    pdb_id: [u8; 4],
    inv_in_assembly1: Reverse<bool>,
    inv_span_len: Reverse<u16>,
    resolution_nulls_last: u16,
    chain_id: u32,
}

impl ClusterPdbCandidate {
    #[inline]
    const fn sort_key(self) -> (u32, [u8; 4], Reverse<bool>, Reverse<u16>, u16, u32) {
        (
            self.cluster_id,
            self.pdb_id,
            self.inv_in_assembly1,
            self.inv_span_len,
            self.resolution_nulls_last,
            self.chain_id,
        )
    }
}

#[derive(Copy, Clone, Debug)]
struct SprotCompSpan {
    acc_start: u32,
    acc_len: u16,
    locs_bits: u16,
    is_entry_name: bool,
}

struct SprotCompartmentCorpus {
    arena: String,
    spans: Vec<SprotCompSpan>,
}

impl SprotCompartmentCorpus {
    fn push(&mut self, token: &str, locs_bits: u16, is_entry_name: bool) {
        if token.is_empty() || locs_bits == 0 {
            return;
        }
        if let Ok(acc_len) = u16::try_from(token.len())
            && let Ok(acc_start) = u32::try_from(self.arena.len())
        {
            self.arena.push_str(token);
            self.spans.push(SprotCompSpan {
                acc_start,
                acc_len,
                locs_bits,
                is_entry_name,
            });
        }
    }

    #[inline]
    fn acc_str(&self, span: SprotCompSpan) -> &str {
        let start = span.acc_start as usize;
        let end = start + usize::from(span.acc_len);
        &self.arena[start..end]
    }

    /// Sorts `spans` lexicographically by accession string so bucket-sorted `SortedStemJoinCursor`
    /// probes are strictly monotonic within every target bucket (even though `uniprot_sprot.dat`
    /// is ordered by `ID` entry name rather than `AC`), merging duplicate token bitmasks in place.
    fn sort_and_merge(&mut self) {
        let Self { arena, spans } = self;
        let arena_ref = arena.as_str();
        spans.par_sort_unstable_by(|a, b| {
            let sa =
                &arena_ref[a.acc_start as usize..(a.acc_start as usize) + usize::from(a.acc_len)];
            let sb =
                &arena_ref[b.acc_start as usize..(b.acc_start as usize) + usize::from(b.acc_len)];
            sa.cmp(sb)
                .then_with(|| a.is_entry_name.cmp(&b.is_entry_name))
        });
        let mut write = 0usize;
        for read in 0..spans.len() {
            let cur = spans[read];
            if write > 0 {
                let prev = &mut spans[write - 1];
                let sp = &arena_ref[prev.acc_start as usize
                    ..(prev.acc_start as usize) + usize::from(prev.acc_len)];
                let sc = &arena_ref
                    [cur.acc_start as usize..(cur.acc_start as usize) + usize::from(cur.acc_len)];
                if sp == sc && prev.is_entry_name == cur.is_entry_name {
                    prev.locs_bits |= cur.locs_bits;
                    continue;
                }
            }
            spans[write] = cur;
            write += 1;
        }
        spans.truncate(write);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SprotFileFingerprint {
    path: PathBuf,
    byte_len: u64,
    mtime_nanos: u128,
}

struct CachedSprotCorpus {
    fingerprint: SprotFileFingerprint,
    corpus: Arc<SprotCompartmentCorpus>,
}

static SPROT_COMPARTMENT_CACHE: OnceLock<Mutex<Option<CachedSprotCorpus>>> = OnceLock::new();

fn discover_uniprot_sprot_reference_path(vault_path: &Path) -> Option<PathBuf> {
    let dir = vault_path.parent()?;
    let candidates = [
        dir.join(".reference").join("uniprot_sprot.dat.gz"),
        dir.join(".reference").join("uniprot_sprot.dat"),
        dir.join("uniprot_sprot.dat.gz"),
        dir.join("uniprot_sprot.dat"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn sprot_file_fingerprint(path: &Path) -> Option<SprotFileFingerprint> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some(SprotFileFingerprint {
        path: path.to_path_buf(),
        byte_len: meta.len(),
        mtime_nanos,
    })
}

fn load_cached_sprot_compartment_corpus(path: &Path) -> Option<Arc<SprotCompartmentCorpus>> {
    let fp = sprot_file_fingerprint(path)?;
    let cache = SPROT_COMPARTMENT_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock()
        && let Some(cached) = guard.as_ref()
        && cached.fingerprint == fp
    {
        return Some(Arc::clone(&cached.corpus));
    }
    let parsed = Arc::new(parse_sprot_compartment_file(path)?);
    if let Ok(mut guard) = cache.lock() {
        *guard = Some(CachedSprotCorpus {
            fingerprint: fp,
            corpus: Arc::clone(&parsed),
        });
    }
    Some(parsed)
}

fn parse_sprot_compartment_file(path: &Path) -> Option<SprotCompartmentCorpus> {
    let file = File::open(path).ok()?;
    let is_gz = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    if is_gz {
        let decoder = flate2::read::MultiGzDecoder::new(file);
        parse_sprot_compartment_reader(BufReader::with_capacity(256 * 1024, decoder))
    } else {
        parse_sprot_compartment_reader(BufReader::with_capacity(256 * 1024, file))
    }
}

/// Parses `ID`, `AC`, and multi-line `CC -!- SUBCELLULAR LOCATION:` records (honoring the exact
/// `Note=` cutoff state machine from `SprotEntryBuilder::feed_cc_line`).
fn parse_sprot_compartment_reader<R: BufRead>(mut reader: R) -> Option<SprotCompartmentCorpus> {
    let mut corpus = SprotCompartmentCorpus {
        arena: String::with_capacity(8 * 1024 * 1024),
        spans: Vec::with_capacity(600_000),
    };
    let mut line_buf = Vec::with_capacity(256);
    let mut entry_name = String::with_capacity(32);
    let mut accessions: Vec<String> = Vec::with_capacity(8);
    let mut locations = SubcellularLocationSet::EMPTY;
    let mut in_subcellular_location = false;

    loop {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf).ok()?;
        if n == 0 {
            break;
        }
        let line = core::str::from_utf8(&line_buf)
            .ok()
            .unwrap_or("")
            .trim_end_matches(['\r', '\n']);
        if line == "//" {
            if !locations.is_empty() {
                let bits = locations.bits();
                for acc in &accessions {
                    corpus.push(acc, bits, false);
                }
                if !entry_name.is_empty() {
                    corpus.push(&entry_name, bits, true);
                }
            }
            entry_name.clear();
            accessions.clear();
            locations = SubcellularLocationSet::EMPTY;
            in_subcellular_location = false;
            continue;
        }
        if line.len() < 5 {
            in_subcellular_location = false;
            continue;
        }
        let (tag, body) = (&line.as_bytes()[..5], &line[5..]);
        match tag {
            b"ID   " => {
                in_subcellular_location = false;
                if let Some(tok) = body.split_ascii_whitespace().next() {
                    entry_name.clear();
                    entry_name.push_str(tok);
                }
            }
            b"AC   " => {
                in_subcellular_location = false;
                for raw_tok in body.split(';') {
                    let tok = raw_tok.trim();
                    if !tok.is_empty() {
                        accessions.push(tok.to_owned());
                    }
                }
            }
            b"CC   " => {
                let cc_trimmed = body.trim_start();
                if let Some(topic_rest) = cc_trimmed.strip_prefix("-!- ") {
                    if let Some(loc_rest) = topic_rest.strip_prefix("SUBCELLULAR LOCATION:") {
                        in_subcellular_location = !loc_rest.contains("Note=");
                        locations.add_from_uniprot_cc_line(loc_rest);
                    } else {
                        in_subcellular_location = false;
                    }
                } else if in_subcellular_location {
                    locations.add_from_uniprot_cc_line(cc_trimmed);
                    if cc_trimmed.contains("Note=") {
                        in_subcellular_location = false;
                    }
                }
            }
            _ => {
                in_subcellular_location = false;
            }
        }
    }
    if !locations.is_empty() {
        let bits = locations.bits();
        for acc in &accessions {
            corpus.push(acc, bits, false);
        }
        if !entry_name.is_empty() {
            corpus.push(&entry_name, bits, true);
        }
    }
    corpus.sort_and_merge();
    Some(corpus)
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CompProbeRole {
    UniRef100 = 1,
    SpPipe = 2,
    TrPipe = 3,
    Bare = 4,
}

#[derive(Copy, Clone, Debug)]
struct CompBucketProbe {
    target_bucket_idx: u32,
    span_idx: u32,
    role: CompProbeRole,
}

struct CompSweepCursors<'a> {
    uniref_cursor: Option<SortedStemJoinCursor<'a>>,
    sp_cursor: Option<SortedStemJoinCursor<'a>>,
    tr_cursor: Option<SortedStemJoinCursor<'a>>,
    bare_cursor: Option<SortedStemJoinCursor<'a>>,
    probe_buf: String,
}

impl<'a> CompSweepCursors<'a> {
    fn new(meta: &'a MetadataIndex, cfg: ClusterCompartmentBuildConfig, probe_bare: bool) -> Self {
        Self {
            uniref_cursor: cfg.probe_uniref.then(|| SortedStemJoinCursor::new(meta)),
            sp_cursor: (!cfg.exclusively_uniref100 && cfg.pipe_presence.has_sp_pipe)
                .then(|| SortedStemJoinCursor::new(meta)),
            tr_cursor: (!cfg.exclusively_uniref100 && cfg.pipe_presence.has_tr_pipe)
                .then(|| SortedStemJoinCursor::new(meta)),
            bare_cursor: probe_bare.then(|| SortedStemJoinCursor::new(meta)),
            probe_buf: String::with_capacity(48),
        }
    }
}

fn collect_compartment_bucket_probes(
    meta: &MetadataIndex,
    corpus: &SprotCompartmentCorpus,
    cfg: ClusterCompartmentBuildConfig,
    probe_bare: bool,
) -> Vec<CompBucketProbe> {
    const SPANS_PER_TASK: usize = 8_192;
    let skip_entry_names = matches!(
        meta.species_namespace_presence(),
        SpeciesNamespacePresence::Absent
    ) && meta.num_seqs() > 256;

    corpus
        .spans
        .par_chunks(SPANS_PER_TASK)
        .enumerate()
        .flat_map_iter(|(chunk_idx, chunk)| {
            let base = chunk_idx * SPANS_PER_TASK;
            let mut local = Vec::with_capacity(chunk.len());
            let mut buf = String::with_capacity(48);
            for (offset, &span) in chunk.iter().enumerate() {
                let Ok(span_idx) = u32::try_from(base + offset) else {
                    continue;
                };
                let acc = corpus.acc_str(span);
                if cfg.exclusively_uniref100 {
                    if span.is_entry_name {
                        continue;
                    }
                    buf.clear();
                    buf.push_str("UniRef100_");
                    buf.push_str(acc);
                    let b = u32::try_from(meta.find_candidate_bucket_by_stem(&buf)).unwrap_or(0);
                    local.push(CompBucketProbe {
                        target_bucket_idx: b,
                        span_idx,
                        role: CompProbeRole::UniRef100,
                    });
                    continue;
                }
                if !span.is_entry_name && cfg.probe_uniref {
                    buf.clear();
                    buf.push_str("UniRef100_");
                    buf.push_str(acc);
                    let b = u32::try_from(meta.find_candidate_bucket_by_stem(&buf)).unwrap_or(0);
                    local.push(CompBucketProbe {
                        target_bucket_idx: b,
                        span_idx,
                        role: CompProbeRole::UniRef100,
                    });
                }
                if !span.is_entry_name && cfg.pipe_presence.has_sp_pipe {
                    buf.clear();
                    buf.push_str("sp|");
                    buf.push_str(acc);
                    let b = u32::try_from(meta.find_candidate_bucket_by_stem(&buf)).unwrap_or(0);
                    local.push(CompBucketProbe {
                        target_bucket_idx: b,
                        span_idx,
                        role: CompProbeRole::SpPipe,
                    });
                }
                if !span.is_entry_name && cfg.pipe_presence.has_tr_pipe {
                    buf.clear();
                    buf.push_str("tr|");
                    buf.push_str(acc);
                    let b = u32::try_from(meta.find_candidate_bucket_by_stem(&buf)).unwrap_or(0);
                    local.push(CompBucketProbe {
                        target_bucket_idx: b,
                        span_idx,
                        role: CompProbeRole::TrPipe,
                    });
                }
                if probe_bare && !(span.is_entry_name && skip_entry_names) {
                    let b = u32::try_from(meta.find_candidate_bucket_by_stem(acc)).unwrap_or(0);
                    local.push(CompBucketProbe {
                        target_bucket_idx: b,
                        span_idx,
                        role: CompProbeRole::Bare,
                    });
                }
            }
            local
        })
        .collect()
}

fn execute_compartment_probe(
    probe: CompBucketProbe,
    corpus: &SprotCompartmentCorpus,
    cursors: &mut CompSweepCursors<'_>,
    out: &mut Vec<(u32, u16)>,
) {
    let Some(&span) = corpus.spans.get(probe.span_idx as usize) else {
        return;
    };
    let acc = corpus.acc_str(span);
    match probe.role {
        CompProbeRole::UniRef100 => {
            if let Some(uc) = cursors.uniref_cursor.as_mut() {
                cursors.probe_buf.clear();
                cursors.probe_buf.push_str("UniRef100_");
                cursors.probe_buf.push_str(acc);
                let target = cursors.probe_buf.as_str();
                uc.scan_stem_matches(target, COMPARTMENT_SCAN_LIMIT, |stem_entry| {
                    let pa = stem_entry.to_domain_query();
                    if pa.stem_without_range == acc {
                        out.push((stem_entry.seq_id.get(), span.locs_bits));
                    }
                });
            }
        }
        CompProbeRole::SpPipe => {
            if let Some(spc) = cursors.sp_cursor.as_mut() {
                cursors.probe_buf.clear();
                cursors.probe_buf.push_str("sp|");
                cursors.probe_buf.push_str(acc);
                let target = cursors.probe_buf.as_str();
                spc.scan_stem_matches(target, COMPARTMENT_SCAN_LIMIT, |stem_entry| {
                    let pa = stem_entry.to_domain_query();
                    if pa.stem_without_range == acc || pa.bare_accession == acc {
                        out.push((stem_entry.seq_id.get(), span.locs_bits));
                    }
                });
            }
        }
        CompProbeRole::TrPipe => {
            if let Some(trc) = cursors.tr_cursor.as_mut() {
                cursors.probe_buf.clear();
                cursors.probe_buf.push_str("tr|");
                cursors.probe_buf.push_str(acc);
                let target = cursors.probe_buf.as_str();
                trc.scan_stem_matches(target, COMPARTMENT_SCAN_LIMIT, |stem_entry| {
                    let pa = stem_entry.to_domain_query();
                    if pa.stem_without_range == acc || pa.bare_accession == acc {
                        out.push((stem_entry.seq_id.get(), span.locs_bits));
                    }
                });
            }
        }
        CompProbeRole::Bare => {
            if let Some(bc) = cursors.bare_cursor.as_mut() {
                bc.scan_stem_matches(acc, COMPARTMENT_SCAN_LIMIT, |stem_entry| {
                    let pa = stem_entry.to_domain_query();
                    if pa.stem_without_range == acc || pa.bare_accession == acc {
                        out.push((stem_entry.seq_id.get(), span.locs_bits));
                    }
                });
            }
        }
    }
}

fn aggregate_cluster_compartments(
    mut seq_locs: Vec<(u32, u16)>,
    cluster_for_seq: impl Fn(SeqId) -> Option<ClusterId>,
) -> Option<P3dClusterCompartmentMap> {
    if seq_locs.is_empty() {
        return None;
    }
    if seq_locs.len() > 8_192 {
        seq_locs.par_sort_unstable_by_key(|&(sid, _)| sid);
    } else {
        seq_locs.sort_unstable_by_key(|&(sid, _)| sid);
    }

    let mut cluster_votes: Vec<(u32, Option<ClusterCompartmentConsensus>)> =
        Vec::with_capacity(seq_locs.len());
    let mut i = 0usize;
    while i < seq_locs.len() {
        let raw_sid = seq_locs[i].0;
        let mut bits = seq_locs[i].1;
        i += 1;
        while i < seq_locs.len() && seq_locs[i].0 == raw_sid {
            bits |= seq_locs[i].1;
            i += 1;
        }
        if bits == 0 {
            continue;
        }
        if let Some(sid) = SeqId::new(raw_sid)
            && let Some(cid) = cluster_for_seq(sid)
        {
            let pure = classify_pure_macro_compartment(SubcellularLocationSet::from_raw(bits));
            cluster_votes.push((cid.get(), pure));
        }
    }
    if cluster_votes.is_empty() {
        return None;
    }
    if cluster_votes.len() > 8_192 {
        cluster_votes.par_sort_unstable_by_key(|&(cid, _)| cid);
    } else {
        cluster_votes.sort_unstable_by_key(|&(cid, _)| cid);
    }

    let mut entries = Vec::new();
    let mut j = 0usize;
    while j < cluster_votes.len() {
        let cid_raw = cluster_votes[j].0;
        let mut n_annotated = 0u32;
        let mut n_extra = 0u32;
        let mut n_mem = 0u32;
        let mut n_intra = 0u32;
        while j < cluster_votes.len() && cluster_votes[j].0 == cid_raw {
            n_annotated = n_annotated.saturating_add(1);
            match cluster_votes[j].1 {
                Some(ClusterCompartmentConsensus::ExtracellularSecreted) => {
                    n_extra = n_extra.saturating_add(1);
                }
                Some(ClusterCompartmentConsensus::Membrane) => {
                    n_mem = n_mem.saturating_add(1);
                }
                Some(ClusterCompartmentConsensus::Intracellular) => {
                    n_intra = n_intra.saturating_add(1);
                }
                None => {}
            }
            j += 1;
        }
        if n_annotated == 0 {
            continue;
        }
        let Some(cid) = ClusterId::new(cid_raw) else {
            continue;
        };
        let (winner_comp, n_winner) = if n_extra >= n_mem && n_extra >= n_intra {
            (ClusterCompartmentConsensus::ExtracellularSecreted, n_extra)
        } else if n_mem >= n_intra {
            (ClusterCompartmentConsensus::Membrane, n_mem)
        } else {
            (ClusterCompartmentConsensus::Intracellular, n_intra)
        };
        if u64::from(n_winner) * 5 >= u64::from(n_annotated) * 4 {
            let pct_u64 = (u64::from(n_winner) * 100) / u64::from(n_annotated);
            let agreement_pct = u8::try_from(pct_u64).unwrap_or(100).clamp(80, 100);
            let annotated_count =
                u16::try_from(n_annotated.min(u32::from(u16::MAX))).unwrap_or(u16::MAX);
            entries.push(RawClusterCompartmentEntry::new(
                cid,
                winner_comp,
                agreement_pct,
                annotated_count,
            ));
        }
    }
    P3dClusterCompartmentMap::from_boxed(entries.into_boxed_slice())
}

impl<S: VaultStorage> VaultService<S> {
    /// Builds the sparse inverted `ClusterId -> &[RawClusterPdbEntry]` CSR for `.p3djoin` v10
    /// (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
    pub(super) fn build_cluster_pdb_index(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        chains: &[RawP3dChainEntry],
        soa_3d: &SoaStructure3dView<'_>,
        matched_pairs: &[P3dJoinEntry],
    ) -> Option<P3dClusterPdbIndex> {
        if matched_pairs.is_empty() {
            return None;
        }
        let mut exp_chain_ids: Vec<u32> = matched_pairs
            .iter()
            .filter_map(|e| {
                let c_idx = e.chain_id.get() as usize;
                soa_3d
                    .source(c_idx)
                    .is_some_and(StructureSource::is_experimental)
                    .then_some(e.chain_id.get())
            })
            .collect();
        if exp_chain_ids.is_empty() {
            return None;
        }
        if exp_chain_ids.len() > 8_192 {
            exp_chain_ids.par_sort_unstable();
        } else {
            exp_chain_ids.sort_unstable();
        }
        exp_chain_ids.dedup();

        let p3d_meta = p3d.metadata();
        let mut chain_pdb_ids: Vec<(u32, [u8; 4])> = Vec::with_capacity(exp_chain_ids.len());
        for raw_cid in exp_chain_ids {
            if let Some(sid) = SeqId::new(raw_cid)
                && let Ok(acc) = p3d_meta.get_accession(sid)
                && let Some(pdb_id) = parse_experimental_pdb_id_4(&acc, raw_cid)
            {
                chain_pdb_ids.push((raw_cid, pdb_id));
            }
        }
        if chain_pdb_ids.is_empty() {
            return None;
        }

        let view = self.reader.index_view();
        let mut cands: Vec<ClusterPdbCandidate> = Vec::with_capacity(matched_pairs.len() / 2);
        for entry in matched_pairs {
            let raw_cid = entry.chain_id.get();
            let Ok(pos) = chain_pdb_ids.binary_search_by_key(&raw_cid, |&(cid, _)| cid) else {
                continue;
            };
            let pdb_id = chain_pdb_ids[pos].1;
            let Some(pv_sid) = SeqId::new(entry.pvault_seq_id) else {
                continue;
            };
            let Some(cid) = view.cluster_id_for_seq(pv_sid) else {
                continue;
            };
            let c_idx = raw_cid as usize;
            let in_assembly1 = soa_3d
                .chain_assembly_meta(c_idx)
                .is_some_and(RawChainAssemblyMeta::in_assembly1);
            let span_len = chains.get(c_idx).map_or(0, |c| c.span_len);
            let resolution_nulls_last = soa_3d.resolution(c_idx).map_or(
                u16::MAX,
                pvault_core::types::ExperimentalResolution::hundredths,
            );
            cands.push(ClusterPdbCandidate {
                cluster_id: cid.get(),
                pdb_id,
                inv_in_assembly1: Reverse(in_assembly1),
                inv_span_len: Reverse(span_len),
                resolution_nulls_last,
                chain_id: raw_cid,
            });
        }
        if cands.is_empty() {
            return None;
        }
        if cands.len() > 8_192 {
            cands.par_sort_unstable_by_key(|c| c.sort_key());
        } else {
            cands.sort_unstable_by_key(|c| c.sort_key());
        }
        cands.dedup_by(|a, b| a.cluster_id == b.cluster_id && a.pdb_id == b.pdb_id);

        let mut cluster_ids = Vec::new();
        let mut offsets = vec![0u32];
        let mut entries = Vec::with_capacity(cands.len());
        let mut i = 0usize;
        while i < cands.len() {
            let cid = cands[i].cluster_id;
            cluster_ids.push(cid);
            while i < cands.len() && cands[i].cluster_id == cid {
                if let Some(chain_id) = P3dChainId::new(cands[i].chain_id) {
                    entries.push(RawClusterPdbEntry::new(cands[i].pdb_id, chain_id));
                }
                i += 1;
            }
            let off_u32 = u32::try_from(entries.len()).ok()?;
            offsets.push(off_u32);
        }
        P3dClusterPdbIndex::from_boxed(
            cluster_ids.into_boxed_slice(),
            offsets.into_boxed_slice(),
            entries.into_boxed_slice(),
        )
    }

    /// Builds the sparse `ClusterId -> ClusterCompartmentConsensus` (`>= 80%` curated `Swiss-Prot`
    /// agreement) table for `.p3djoin` v10 (`INV-P3DJOIN-V10-QUATERNARY-COMPARTMENT-1`).
    pub(super) fn build_cluster_compartment_consensus(
        &self,
        cfg: ClusterCompartmentBuildConfig,
    ) -> Option<P3dClusterCompartmentMap> {
        let pvault_meta = self.reader.metadata();
        let view = self.reader.index_view();

        let has_native_bitmaps = SubcellularLocation::ALL
            .iter()
            .any(|&loc| !pvault_meta.bitmap_for_location(loc).is_empty());
        if has_native_bitmaps {
            let mut seq_locs: Vec<(u32, u16)> = Vec::new();
            for loc in SubcellularLocation::ALL {
                let bm = pvault_meta.bitmap_for_location(loc);
                if bm.is_empty() {
                    continue;
                }
                let bit = loc.bit_mask();
                seq_locs.reserve(usize::try_from(bm.len()).unwrap_or(0));
                for raw_sid in bm {
                    seq_locs.push((raw_sid, bit));
                }
            }
            return aggregate_cluster_compartments(seq_locs, |sid| view.cluster_id_for_seq(sid));
        }

        let vault_path = self.reader.storage().local_index_path()?;
        let sprot_path = discover_uniprot_sprot_reference_path(vault_path)?;
        let corpus = load_cached_sprot_compartment_corpus(&sprot_path)?;
        if corpus.spans.is_empty() {
            return None;
        }
        let probe_bare =
            cfg.probe_bare_stems || (!cfg.exclusively_uniref100 && pvault_meta.num_seqs() <= 256);
        let mut probes = collect_compartment_bucket_probes(pvault_meta, &corpus, cfg, probe_bare);
        if probes.is_empty() {
            return None;
        }
        probes.par_sort_unstable_by_key(|p| (p.target_bucket_idx, p.role, p.span_idx));
        let seq_locs: Vec<(u32, u16)> = probes
            .par_chunks(COMPARTMENT_PROBES_PER_SWEEP_TASK)
            .flat_map_iter(|chunk| {
                let mut cursors = CompSweepCursors::new(pvault_meta, cfg, probe_bare);
                let mut local = Vec::new();
                for &probe in chunk {
                    execute_compartment_probe(probe, &corpus, &mut cursors, &mut local);
                }
                local
            })
            .collect();
        aggregate_cluster_compartments(seq_locs, |sid| view.cluster_id_for_seq(sid))
    }
}
