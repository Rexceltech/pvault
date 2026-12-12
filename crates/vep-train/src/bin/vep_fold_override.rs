//! Read-only generator for external zero-shard-rebuild fold overrides (`PVVSHD_FOLD_OVERRIDE_V2`,
//! `INV-W1-FOLD-BALANCE-1`, `INV-W1-FOLD-OVERRIDE-1`).
//!
//! Reads ONLY the header and Section 0 (`records`) of every `.pvvshd` shard listed in
//! `<shards_dir>/manifest.json` without mutating any shard file, runs the canonical Rust
//! [`pvault_vep_train::folds::assign_unseen_fold_cv`] algorithm, verifies exact zero cross-fold
//! leakage via [`pvault_vep_train::folds::CrossFoldLeakageVerifier`] and strict `20% ± 2%` fold
//! balance, and atomically writes `fold_override_v2.json`.

#![deny(unsafe_code)]

use anyhow::{Context, Result, bail, ensure};
use bytemuck::Zeroable;
use pvault_core::sha256::Sha256Hasher;
use pvault_vep_train::folds::{
    CrossFoldLeakageReport, CrossFoldLeakageVerifier, FoldAssignmentOutcome, FoldCandidateKey,
    HubCapSummary, assign_unseen_fold_cv,
};
use pvault_vep_train::types::{
    CanonicalClusterKey, FoldSplitPolicy, PVVSHD_RECORD_BYTES, RawVepRecord, RawVepShardHeader,
    RawVepShardHeaderV2, RawVepShardHeaderV3, RawVepShardHeaderV4, UNMAPPED_CLUSTER_ID,
    VepCorpusStratum, VepShardFormatVersion,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const FOLD_OVERRIDE_SCHEMA_VERSION: &str = "PVVSHD_FOLD_OVERRIDE_V2";

#[derive(Deserialize)]
struct MinimalManifest {
    shards: Vec<MinimalShardEntry>,
}

#[derive(Deserialize)]
struct MinimalShardEntry {
    filename: String,
    shard_index: u32,
    num_records: u32,
}

#[derive(Serialize)]
struct ShardFoldOverrideEntry {
    shard_index: u32,
    filename: String,
    num_records: usize,
    seq_hash64_sha256: String,
    fold_ids: Vec<u8>,
}

#[derive(Serialize)]
struct FoldOverrideV2File {
    schema_version: &'static str,
    num_folds: usize,
    total_records: usize,
    num_shards: usize,
    source_manifest_sha256: String,
    policy: FoldSplitPolicy,
    hub_cap: HubCapSummary,
    cross_fold_leakage: CrossFoldLeakageReport,
    fold_counts: Vec<usize>,
    fold_stratum_counts: BTreeMap<String, BTreeMap<String, usize>>,
    shards: Vec<ShardFoldOverrideEntry>,
}

struct ShardMetaHeader {
    num_records: usize,
    record_bytes: usize,
    records_offset: u64,
    records_byte_len: u64,
}

struct RawHeaderFields {
    version: u32,
    num_records: u32,
    record_bytes: u32,
    sec0_offset: u64,
    sec0_len: u64,
    stored_crc: u32,
    computed_crc: u32,
}

fn read_raw_header_fields(
    file: &mut File,
    format: VepShardFormatVersion,
) -> Result<RawHeaderFields> {
    macro_rules! read_hdr {
        ($ty:ty) => {{
            let mut hdr = <$ty>::zeroed();
            file.read_exact(bytemuck::bytes_of_mut(&mut hdr))?;
            RawHeaderFields {
                version: hdr.version,
                num_records: hdr.num_records,
                record_bytes: hdr.record_bytes,
                sec0_offset: hdr.sections[0].offset,
                sec0_len: hdr.sections[0].byte_len,
                stored_crc: hdr.header_crc32c,
                computed_crc: hdr.compute_header_crc32c(),
            }
        }};
    }
    Ok(match format {
        VepShardFormatVersion::V1 => read_hdr!(RawVepShardHeader),
        VepShardFormatVersion::V2 => read_hdr!(RawVepShardHeaderV2),
        VepShardFormatVersion::V3 => read_hdr!(RawVepShardHeaderV3),
        VepShardFormatVersion::V4 => read_hdr!(RawVepShardHeaderV4),
    })
}

fn read_shard_section0_meta(file: &mut File, path: &Path) -> Result<ShardMetaHeader> {
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)
        .with_context(|| format!("Failed to read magic from {}", path.display()))?;
    let Some(format) = VepShardFormatVersion::from_magic(&magic) else {
        bail!(
            "Unrecognized PVVSHD magic {:?} in {}",
            magic,
            path.display()
        );
    };
    file.seek(SeekFrom::Start(0))?;
    let hdr = read_raw_header_fields(file, format)?;

    ensure!(
        hdr.version == format.version_u32(),
        "Shard {} version {} != expected {}",
        path.display(),
        hdr.version,
        format.version_u32()
    );
    ensure!(
        hdr.stored_crc == hdr.computed_crc,
        "Shard {} header CRC-32C mismatch: stored={:#x}, computed={:#x}",
        path.display(),
        hdr.stored_crc,
        hdr.computed_crc
    );
    let rec_bytes = usize::try_from(hdr.record_bytes).context("record_bytes overflow")?;
    ensure!(
        rec_bytes == format.record_bytes() && rec_bytes >= PVVSHD_RECORD_BYTES,
        "Shard {} unexpected record_bytes={rec_bytes}",
        path.display()
    );
    let n_rec = usize::try_from(hdr.num_records).context("num_records overflow")?;
    let expected_len = u64::try_from(
        n_rec
            .checked_mul(rec_bytes)
            .context("records len overflow")?,
    )
    .context("records byte_len overflow")?;
    ensure!(
        hdr.sec0_len == expected_len,
        "Shard {} section 0 byte_len={} != expected {expected_len}",
        path.display(),
        hdr.sec0_len
    );

    Ok(ShardMetaHeader {
        num_records: n_rec,
        record_bytes: rec_bytes,
        records_offset: hdr.sec0_offset,
        records_byte_len: hdr.sec0_len,
    })
}

fn read_shard_base_records(path: &Path) -> Result<(Vec<RawVepRecord>, String)> {
    let mut file =
        File::open(path).with_context(|| format!("Failed to open shard {}", path.display()))?;
    let meta = read_shard_section0_meta(&mut file, path)?;
    file.seek(SeekFrom::Start(meta.records_offset))?;

    let sec0_len = usize::try_from(meta.records_byte_len).context("section 0 exceeds usize")?;
    let mut raw_buf = vec![0u8; sec0_len];
    file.read_exact(&mut raw_buf)
        .with_context(|| format!("Failed to read section 0 of {}", path.display()))?;

    let mut records = Vec::with_capacity(meta.num_records);
    let mut hash_bytes = Vec::with_capacity(meta.num_records.saturating_mul(8));
    for r_idx in 0..meta.num_records {
        let start = r_idx * meta.record_bytes;
        let base_slice = &raw_buf[start..start + PVVSHD_RECORD_BYTES];
        let mut base = RawVepRecord::zeroed();
        bytemuck::bytes_of_mut(&mut base).copy_from_slice(base_slice);
        hash_bytes.extend_from_slice(&base.seq_hash64.to_le_bytes());
        records.push(base);
    }
    let seq_hash64_sha256 = Sha256Hasher::digest(&hash_bytes).to_hex();
    Ok((records, seq_hash64_sha256))
}

struct ShardSliceMeta {
    shard_index: u32,
    filename: String,
    start_record: usize,
    num_records: usize,
    seq_hash64_sha256: String,
}

struct LoadedCorpus {
    source_manifest_sha256: String,
    all_records: Vec<RawVepRecord>,
    candidates: Vec<FoldCandidateKey>,
    shard_slices: Vec<ShardSliceMeta>,
}

fn load_corpus_records(shards_dir: &Path) -> Result<LoadedCorpus> {
    let manifest_path = shards_dir.join("manifest.json");
    let manifest_bytes = fs::read(&manifest_path)
        .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
    let source_manifest_sha256 = Sha256Hasher::digest(&manifest_bytes).to_hex();
    let manifest: MinimalManifest = serde_json::from_slice(&manifest_bytes)
        .with_context(|| format!("Failed to parse {}", manifest_path.display()))?;
    ensure!(
        !manifest.shards.is_empty(),
        "manifest.json contains 0 shards"
    );

    let mut all_records: Vec<RawVepRecord> = Vec::new();
    let mut candidates: Vec<FoldCandidateKey> = Vec::new();
    let mut shard_slices: Vec<ShardSliceMeta> = Vec::with_capacity(manifest.shards.len());

    for (expected_idx, entry) in manifest.shards.iter().enumerate() {
        let shard_path = shards_dir.join(&entry.filename);
        let (recs, seq_hash_sha) = read_shard_base_records(&shard_path)?;
        let expected_n =
            usize::try_from(entry.num_records).context("manifest num_records overflow")?;
        ensure!(
            recs.len() == expected_n,
            "Shard {} record count {} != manifest {}",
            entry.filename,
            recs.len(),
            expected_n
        );
        let start = candidates.len();
        for rec in &recs {
            let u30 = (rec.u30_cid != UNMAPPED_CLUSTER_ID).then_some(rec.u30_cid);
            let sprot = (rec.sprot_cid != UNMAPPED_CLUSTER_ID).then_some(rec.sprot_cid);
            let stratum = VepCorpusStratum::from_u8(rec.stratum).with_context(|| {
                format!(
                    "Invalid stratum {} in shard {}",
                    rec.stratum, entry.filename
                )
            })?;
            candidates.push(FoldCandidateKey {
                cluster_key: CanonicalClusterKey::resolve(u30, sprot, rec.seq_hash64),
                u30_cid: u30,
                sprot_cid: sprot,
                seq_hash64: rec.seq_hash64,
                cath_h_key: rec.cath_h_key,
                pfam_fam_id: rec.pfam_fam_id,
                pfam_clan_id: rec.pfam_clan_id,
                stratum,
            });
        }
        all_records.extend(recs);
        let idx_u32 = u32::try_from(expected_idx).unwrap_or(entry.shard_index);
        shard_slices.push(ShardSliceMeta {
            shard_index: idx_u32,
            filename: entry.filename.clone(),
            start_record: start,
            num_records: expected_n,
            seq_hash64_sha256: seq_hash_sha,
        });
    }

    ensure!(!candidates.is_empty(), "Corpus has 0 records");
    Ok(LoadedCorpus {
        source_manifest_sha256,
        all_records,
        candidates,
        shard_slices,
    })
}

struct FoldVerificationSummary {
    leakage: CrossFoldLeakageReport,
    fold_counts: Vec<usize>,
    fold_stratum_counts: BTreeMap<String, BTreeMap<String, usize>>,
}

fn verify_and_summarize_folds(
    corpus: &LoadedCorpus,
    outcome: &FoldAssignmentOutcome,
    policy: FoldSplitPolicy,
    balance_tol_pct: f64,
) -> Result<FoldVerificationSummary> {
    let mut verifier = CrossFoldLeakageVerifier::new(&outcome.hub_cap);
    let mut fold_counts = vec![0usize; policy.num_folds];
    let mut fold_stratum_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for f in 0..policy.num_folds {
        let mut sm = BTreeMap::new();
        sm.insert("pdb100".to_owned(), 0);
        sm.insert("afdb_swissprot".to_owned(), 0);
        sm.insert("msa_only".to_owned(), 0);
        fold_stratum_counts.insert(f.to_string(), sm);
    }

    for (idx, (rec, &new_fold)) in corpus.all_records.iter().zip(&outcome.fold_ids).enumerate() {
        let f_usize = usize::from(new_fold);
        ensure!(
            f_usize < policy.num_folds,
            "Invalid fold_id {new_fold} at global record {idx}"
        );
        fold_counts[f_usize] += 1;
        let stratum_name = corpus.candidates[idx].stratum.as_str();
        if let Some(m) = fold_stratum_counts.get_mut(&f_usize.to_string())
            && let Some(c) = m.get_mut(stratum_name)
        {
            *c += 1;
        }
        let mut updated = *rec;
        updated.fold_id = new_fold;
        verifier.observe_record(&updated);
    }

    let leakage = verifier.finish();
    ensure!(
        leakage.is_zero_leakage(),
        "Cross-fold leakage verification FAILED: {leakage:?}"
    );
    ensure!(
        outcome.hub_cap.oversized_tier1_components > 0
            || outcome.hub_cap.max_component_size <= outcome.hub_cap.hub_cluster_threshold,
        "Tier-2/3 component cap violated: max_component_size={} > cap={} with oversized_tier1_components=0",
        outcome.hub_cap.max_component_size,
        outcome.hub_cap.hub_cluster_threshold
    );

    let total_records = corpus.candidates.len();
    let target_pct = 100.0 / (policy.num_folds as f64);
    for (f, &cnt) in fold_counts.iter().enumerate() {
        let pct = 100.0 * (cnt as f64) / (total_records as f64);
        ensure!(
            (pct - target_pct).abs() <= balance_tol_pct,
            "Fold {f} balance gate FAILED: {cnt}/{total_records} ({pct:.2}%) outside {target_pct:.2}% ± {balance_tol_pct:.2}%"
        );
    }
    Ok(FoldVerificationSummary {
        leakage,
        fold_counts,
        fold_stratum_counts,
    })
}

fn parse_args() -> Result<(PathBuf, PathBuf, FoldSplitPolicy, f64)> {
    let mut args = env::args().skip(1);
    let mut shards_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut policy = FoldSplitPolicy::default();
    let mut balance_tol_pct = 2.0_f64;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--shards-dir" => {
                shards_dir = Some(PathBuf::from(
                    args.next().context("--shards-dir requires a path")?,
                ));
            }
            "--out" => {
                out_path = Some(PathBuf::from(args.next().context("--out requires a path")?));
            }
            "--num-folds" => {
                policy.num_folds = args
                    .next()
                    .context("--num-folds requires an integer")?
                    .parse()
                    .context("invalid --num-folds")?;
            }
            "--max-hub-pct" => {
                policy.max_hub_pct = args
                    .next()
                    .context("--max-hub-pct requires an integer")?
                    .parse()
                    .context("invalid --max-hub-pct")?;
            }
            "--min-hub-floor" => {
                policy.min_hub_cluster_floor = args
                    .next()
                    .context("--min-hub-floor requires an integer")?
                    .parse()
                    .context("invalid --min-hub-floor")?;
            }
            "--balance-tol-pct" => {
                balance_tol_pct = args
                    .next()
                    .context("--balance-tol-pct requires a float")?
                    .parse()
                    .context("invalid --balance-tol-pct")?;
            }
            other => bail!("Unrecognized argument: {other}"),
        }
    }

    let shards_dir = shards_dir.context("Missing required --shards-dir <dir>")?;
    let out_path = out_path.context("Missing required --out <path>")?;
    Ok((shards_dir, out_path, policy, balance_tol_pct))
}

fn atomic_write_json(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("fold_override"),
        std::process::id()
    );
    let tmp_path = parent.join(tmp_name);
    {
        let mut f = File::create(&tmp_path)
            .with_context(|| format!("Failed to create temp file {}", tmp_path.display()))?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "Failed to atomically rename {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let (shards_dir, out_path, policy, balance_tol_pct) = parse_args()?;
    ensure!(
        policy.num_folds >= 2 && policy.num_folds <= 16,
        "num_folds must be in 2..=16"
    );

    let corpus = load_corpus_records(&shards_dir)?;
    let outcome = assign_unseen_fold_cv(&corpus.candidates, policy);
    let verified = verify_and_summarize_folds(&corpus, &outcome, policy, balance_tol_pct)?;

    let mut shard_entries = Vec::with_capacity(corpus.shard_slices.len());
    for slice in corpus.shard_slices {
        let end = slice.start_record + slice.num_records;
        shard_entries.push(ShardFoldOverrideEntry {
            shard_index: slice.shard_index,
            filename: slice.filename,
            num_records: slice.num_records,
            seq_hash64_sha256: slice.seq_hash64_sha256,
            fold_ids: outcome.fold_ids[slice.start_record..end].to_vec(),
        });
    }

    let payload = FoldOverrideV2File {
        schema_version: FOLD_OVERRIDE_SCHEMA_VERSION,
        num_folds: policy.num_folds,
        total_records: corpus.candidates.len(),
        num_shards: shard_entries.len(),
        source_manifest_sha256: corpus.source_manifest_sha256,
        policy,
        hub_cap: outcome.hub_cap,
        cross_fold_leakage: verified.leakage,
        fold_counts: verified.fold_counts,
        fold_stratum_counts: verified.fold_stratum_counts,
        shards: shard_entries,
    };

    let json_bytes = serde_json::to_vec(&payload)?;
    let out_sha256 = Sha256Hasher::digest(&json_bytes).to_hex();
    atomic_write_json(&out_path, &json_bytes)?;

    let elapsed = t0.elapsed().as_secs_f64();
    let summary = serde_json::json!({
        "out_path": out_path.display().to_string(),
        "out_sha256": out_sha256,
        "elapsed_secs": (elapsed * 1000.0).round() / 1000.0,
        "total_records": payload.total_records,
        "num_shards": payload.num_shards,
        "fold_counts": payload.fold_counts,
        "fold_stratum_counts": payload.fold_stratum_counts,
        "max_component_size": payload.hub_cap.max_component_size,
        "hub_cluster_threshold": payload.hub_cap.hub_cluster_threshold,
        "num_connected_components": payload.hub_cap.num_connected_components,
        "oversized_tier1_components": payload.hub_cap.oversized_tier1_components,
        "hub_capped_counts": {
            "pfam_clans": payload.hub_cap.hub_capped_pfam_clans.len(),
            "pfam_fams": payload.hub_cap.hub_capped_pfam_fams.len(),
            "cath_h_keys": payload.hub_cap.hub_capped_cath_h_keys.len(),
        },
        "bridge_capped_counts": {
            "pfam_fams": payload.hub_cap.bridge_capped_pfam_fams.len(),
            "cath_h_keys": payload.hub_cap.bridge_capped_cath_h_keys.len(),
            "pfam_clans": payload.hub_cap.bridge_capped_pfam_clans.len(),
        },
        "cross_fold_leakage": payload.cross_fold_leakage,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
