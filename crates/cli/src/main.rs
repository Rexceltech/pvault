//! CLI entry point for `pvault` (Zero-Copy Referential Proteome & 3D Structure Engine).

mod commands;
mod commands_search;

use clap::{Args, Parser, Subcommand, ValueEnum};
use commands::{
    cmd_asr, cmd_audit, cmd_export_pdb, cmd_filter, cmd_ingest, cmd_ingest_3d, cmd_ingest_taxonomy,
    cmd_inspect, cmd_lookup, cmd_merge_3d, cmd_msa, cmd_refresh_pdom, cmd_train_3di,
};
use commands_search::{cmd_colabfold, cmd_measure_3d, cmd_search, cmd_serve_mcp};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{ByteBudget, ClusterId, Percentage, StructureSource, ThreadCount};
use pvault_ingest::a3m_ingest::IngestFormat;
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::reader::{ClusterSelector, MsaHeaderFormat};
use pvault_storage::config::{CliResourceOverrides, PvaultResourceConfig};
use pvault_storage::metadata::HeaderPageCodec;
use pvault_storage::runtime::{init_rayon_pool, verify_host_cpu_features};
use std::num::NonZeroU32;
use std::path::PathBuf;

#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

/// Closed output serialization format (`Option<CliOutputFormat>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum CliOutputFormat {
    #[default]
    Json = 1,
    Tsv = 2,
    #[value(name = "m8", alias = "blast-m8")]
    BlastM8 = 3,
    Fasta = 4,
    A3m = 5,
}

const _: () = assert!(core::mem::size_of::<Option<CliOutputFormat>>() == 1);

#[derive(Copy, Clone, Debug, Default, ValueEnum)]
pub(crate) enum CliHeaderCodec {
    None,
    #[default]
    Lz4,
    Zstd,
}

impl From<CliHeaderCodec> for HeaderPageCodec {
    fn from(c: CliHeaderCodec) -> Self {
        match c {
            CliHeaderCodec::None => Self::None,
            CliHeaderCodec::Lz4 => Self::Lz4,
            CliHeaderCodec::Zstd => Self::Zstd,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, ValueEnum)]
pub(crate) enum CliIngestFormat {
    #[default]
    Auto,
    Stockholm,
    A3m,
    A3mTar,
    Ffindex,
    FastaTsv,
    ColabfoldTsv,
}

impl From<CliIngestFormat> for IngestFormat {
    fn from(f: CliIngestFormat) -> Self {
        match f {
            CliIngestFormat::Auto => Self::Auto,
            CliIngestFormat::Stockholm => Self::Stockholm,
            CliIngestFormat::A3m => Self::A3m,
            CliIngestFormat::A3mTar => Self::A3mTar,
            CliIngestFormat::Ffindex => Self::Ffindex,
            CliIngestFormat::FastaTsv => Self::FastaTsv,
            CliIngestFormat::ColabfoldTsv => Self::ColabFoldTsv,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, ValueEnum)]
pub(crate) enum CliLookupFormat {
    #[default]
    Fasta,
    Json,
    Tsv,
}

#[derive(Copy, Clone, Debug, Default, ValueEnum)]
pub(crate) enum CliMsaHeaderFormat {
    #[default]
    SeqId,
    Accession,
}

impl From<CliMsaHeaderFormat> for MsaHeaderFormat {
    fn from(f: CliMsaHeaderFormat) -> Self {
        match f {
            CliMsaHeaderFormat::SeqId => Self::OrdinalSeqId,
            CliMsaHeaderFormat::Accession => Self::Accession,
        }
    }
}

#[derive(Args, Debug)]
#[group(required = true, multiple = false)]
pub(crate) struct CliLookupTarget {
    /// Exact accession string (e.g. `A0A075B6P5_HUMAN/12-145`)
    #[arg(short, long)]
    pub(crate) accession: Option<String>,
    /// Accession prefix to scan (e.g. `A0A075B6P5`)
    #[arg(short, long)]
    pub(crate) prefix: Option<String>,
    /// Unsliced `UniProt` accession stem (`A0A075B6P5_HUMAN` or `A0A075B6P5`) matching all domain slices
    #[arg(long)]
    pub(crate) stem: Option<String>,
    /// Ordinal 0-based `SeqId`
    #[arg(short, long)]
    pub(crate) seq_id: Option<u32>,
    /// Exact ungapped amino acid sequence lookup via 64-bit `SeqHash64`
    #[arg(long)]
    pub(crate) seq_exact: Option<String>,
    /// Reconstruct N-to-C 1D multi-domain architecture for a `UniProt` stem
    #[arg(long)]
    pub(crate) domains: Option<String>,
}

#[derive(Args, Debug)]
#[group(required = true, multiple = false)]
pub(crate) struct CliClusterTarget {
    /// 0-based Cluster ID (`0..total_clusters`)
    #[arg(short, long)]
    pub(crate) cluster_id: Option<u32>,
    /// Pfam family accession (`PF00001` or versioned `PF00001.25`)
    #[arg(short, long)]
    pub(crate) family: Option<String>,
}

impl CliClusterTarget {
    pub(crate) fn to_selector(&self) -> anyhow::Result<ClusterSelector<'_>> {
        if let Some(raw_cid) = self.cluster_id {
            let cid = ClusterId::new(raw_cid)
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id {raw_cid}"))?;
            Ok(ClusterSelector::ById(cid))
        } else if let Some(ref fam) = self.family {
            Ok(ClusterSelector::ByFamily(fam))
        } else {
            anyhow::bail!("One of --cluster-id or --family is required")
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum CliSearchMode<'a> {
    PrositeMotif(&'a str),
    HomologQuery {
        query_seq: &'a str,
        min_pct_id: Percentage,
    },
    Structural3Di {
        query: &'a str,
        min_pct_id: Percentage,
        min_pct_id_3di: Percentage,
    },
}

#[derive(Args, Debug)]
#[group(required = true, multiple = false)]
pub(crate) struct CliSearchTarget {
    /// PROSITE or ELM (`SLiM`) motif pattern (e.g. `[AC]-x-V-x(4)-{ED}`, `[RK].[^P][ST]P`, `^M.{0,1}[ST]`, `KDEL$`)
    #[arg(short, long, visible_alias = "elm")]
    pub(crate) pattern: Option<String>,
    /// Query amino acid sequence for two-stage `QueryKmerScorer` + 64-bit SWAR DP homolog search
    #[arg(short, long)]
    pub(crate) seq: Option<String>,
    /// Query `.p3d` chain selector, `.pvault` accession, sequence, or local `.pdb`/`.cif` file path for `State3Di` 3D structural search
    #[arg(long = "chain-3d", visible_alias = "3di")]
    pub(crate) chain_3d: Option<String>,
}

impl CliSearchTarget {
    pub(crate) fn resolve(
        &self,
        min_id: Option<u8>,
        min_pct_id_3di: u8,
    ) -> anyhow::Result<CliSearchMode<'_>> {
        if let Some(ref pattern) = self.pattern {
            Ok(CliSearchMode::PrositeMotif(pattern))
        } else if let Some(ref query_seq) = self.seq {
            let min_pct_id = Percentage::new(min_id.unwrap_or(20))
                .ok_or_else(|| anyhow::anyhow!("--min-id must be in 0..=100"))?;
            Ok(CliSearchMode::HomologQuery {
                query_seq,
                min_pct_id,
            })
        } else if let Some(ref query_3di) = self.chain_3d {
            let min_pct_id = Percentage::new(min_id.unwrap_or(0))
                .ok_or_else(|| anyhow::anyhow!("--min-id / --min-pct-id must be in 0..=100"))?;
            let min_pct_id_3di = Percentage::new(min_pct_id_3di).ok_or_else(|| {
                anyhow::anyhow!("--min-pct-id-3di / --min-3di-id must be in 0..=100")
            })?;
            Ok(CliSearchMode::Structural3Di {
                query: query_3di,
                min_pct_id,
                min_pct_id_3di,
            })
        } else {
            anyhow::bail!("Specify --pattern, --seq, or --chain-3d")
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum InspectScope<'a> {
    VaultOverview,
    SingleCluster(ClusterSelector<'a>),
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliPassMode {
    #[value(
        name = "fast",
        alias = "single",
        alias = "single-pass",
        alias = "single_pass"
    )]
    Fast = 1,
    #[value(
        name = "adaptive",
        alias = "two-pass-adaptive",
        alias = "two_pass_adaptive"
    )]
    Adaptive = 2,
    #[value(name = "two_pass", alias = "two-pass", alias = "forced")]
    TwoPass = 3,
    #[value(name = "three_pass", alias = "three-pass", alias = "iterative")]
    ThreePass = 4,
}

const _: () = assert!(core::mem::size_of::<Option<CliPassMode>>() == 1);

impl From<CliPassMode> for HomologSearchPassMode {
    fn from(m: CliPassMode) -> Self {
        match m {
            CliPassMode::Fast => Self::SinglePassFast,
            CliPassMode::Adaptive => Self::TwoPassAdaptive,
            CliPassMode::TwoPass => Self::TwoPassForced,
            CliPassMode::ThreePass => Self::ThreePassIterative,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, ValueEnum)]
pub(crate) enum CliColabFoldMode {
    #[default]
    All,
    Unpaired,
    Paired,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliPairingStrategy {
    #[default]
    #[value(name = "greedy", alias = "best", alias = "best-identity")]
    Greedy,
    #[value(name = "operon", alias = "operon-proximity")]
    Operon,
}

impl From<CliPairingStrategy> for ParalogPairingStrategy {
    fn from(s: CliPairingStrategy) -> Self {
        match s {
            CliPairingStrategy::Greedy => Self::BestIdentity,
            CliPairingStrategy::Operon => Self::OperonProximity {
                max_rank_delta: NonZeroU32::new(50).unwrap_or(NonZeroU32::MIN),
            },
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliCompartmentIntent {
    #[default]
    #[value(name = "cytosolic", alias = "cytoplasm", alias = "intracellular")]
    Cytosolic,
    #[value(name = "secreted", alias = "extracellular", alias = "periplasmic")]
    Secreted,
    #[value(name = "membrane", alias = "transmembrane")]
    Membrane,
}

impl From<CliCompartmentIntent> for ConstructCompartmentIntent {
    fn from(c: CliCompartmentIntent) -> Self {
        match c {
            CliCompartmentIntent::Cytosolic => Self::Cytosolic,
            CliCompartmentIntent::Secreted => Self::Secreted,
            CliCompartmentIntent::Membrane => Self::Membrane,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "pvault",
    version,
    about = "Zero-Copy Referential Proteome & 3D Structure Engine (v1.1 Dual-Storage Edition)"
)]
struct Cli {
    /// Override number of Rayon compute threads (defaults to physical core count capped by cgroup/affinity)
    #[arg(long, global = true)]
    threads: Option<usize>,
    /// Optional path to `pvault.toml` resource configuration file (`CLI > ENV > pvault.toml > Cgroup/Hardware Default`)
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Override `VaultWriter` + format parser cluster encode batch byte budget (e.g. `64MiB`, `128MiB`)
    #[arg(long, global = true)]
    encode_batch_bytes: Option<String>,
    /// Optional companion `.p3d` 3D Structure & Conformation Vault path (auto-discovered at `<stem>.p3d` when omitted)
    #[arg(long, global = true)]
    p3d: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

/// Reusable CLI provenance options shared between `ingest` and `stamp-provenance`.
#[derive(Args, Debug, Default, Clone)]
pub(crate) struct ProvenanceCliOpts {
    /// Upstream dataset preset (`pfam-a`, `uniref30`, `uniprot-swissprot`, `colabfold-envdb`, `wwpdb`, `afdb-v4`, or `custom`)
    #[arg(long)]
    pub(crate) source_preset: Option<String>,
    /// Upstream dataset release version (e.g. `37.0`, `2023_02`, `2021_08`, `v4`)
    #[arg(long)]
    pub(crate) release: Option<String>,
    /// Upstream dataset source URL override
    #[arg(long)]
    pub(crate) source_url: Option<String>,
    /// License policy override (`cc0-1.0`, `cc-by-4.0`, `apache-2.0`, `mit`, `proprietary`, or `non-commercial`)
    #[arg(long)]
    pub(crate) license: Option<String>,
    /// Academic citation string override for `CC-BY-4.0` datasets
    #[arg(long)]
    pub(crate) citation: Option<String>,
}

/// Reusable CLI `UniProt` reference join options shared across `ingest`, `ingest-3d`, and `merge-3d`.
#[derive(Args, Debug, Default, Clone)]
pub(crate) struct ReferenceJoinCliOpts {
    /// Optional override path to `UniProt` `speclist.txt` (auto-discovered in `<output_dir>/.reference/speclist.txt` when omitted)
    #[arg(long)]
    pub(crate) speclist: Option<PathBuf>,
    /// Optional override path to `UniProt` `uniprot_sprot.dat[.gz]` (auto-discovered in `<output_dir>/.reference/uniprot_sprot.dat.gz` when omitted)
    #[arg(long, visible_alias = "uniprot-sprot-dat")]
    pub(crate) uniprot_dat: Option<PathBuf>,
    /// Disable automatic `UniProt` reference table (`speclist.txt` + `uniprot_sprot.dat.gz`) joint enrichment
    #[arg(long)]
    pub(crate) no_reference_join: bool,
}

#[derive(Args, Debug)]
pub(crate) struct IngestArgs {
    /// Input file path(s) (`.sto`/`.seed.gz`, `.a3m`/`.a3m.gz`, `.a3m.tar.gz`/`.tgz`, `.ffdata`/`.ffindex`, `.fasta`/`.fa`, or `*_db.tsv`; defaults from `--source-preset` when omitted)
    #[arg(short, long, value_delimiter = ',')]
    pub(crate) input: Vec<PathBuf>,
    /// Output `.pvault` file path (defaults from `--source-preset` when omitted)
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
    /// Input format (`auto`, `stockholm`, `a3m`, `a3m-tar`, `ffindex`, `fasta-tsv`, or `colabfold-tsv`)
    #[arg(long, value_enum, default_value_t = CliIngestFormat::Auto)]
    pub(crate) format: CliIngestFormat,
    /// Optional 2-column `<rep_acc>\t<member_acc>` TSV file for unaligned `FASTA + cluster.tsv` ingestion
    #[arg(long)]
    pub(crate) clusters_tsv: Option<PathBuf>,
    /// Optional explicit `.ffindex` path when `--input` is an `MMseqs2` `.ffdata` file
    #[arg(long)]
    pub(crate) ffindex: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) reference: ReferenceJoinCliOpts,
    /// Compression codec for Section 4 description pages (`none`, `lz4`, or `zstd`)
    #[arg(long, value_enum, default_value_t = CliHeaderCodec::Lz4)]
    pub(crate) header_codec: CliHeaderCodec,
    /// Reclaim source input file disk blocks (`64 MiB` `FALLOC_FL_PUNCH_HOLE`) and truncate at EOF as streams complete
    #[arg(long)]
    pub(crate) evict_source: bool,
    #[command(flatten)]
    pub(crate) provenance: ProvenanceCliOpts,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliStructureSource {
    #[default]
    Auto,
    #[value(
        name = "pdb",
        alias = "wwpdb",
        alias = "pdb100",
        alias = "experimental"
    )]
    Pdb,
    #[value(
        name = "afdb-swissprot",
        alias = "afdb_swissprot",
        alias = "afdb",
        alias = "alphafold"
    )]
    AfdbSwissProt,
    #[value(name = "afdb-proteome", alias = "afdb_proteome")]
    AfdbProteome,
    #[value(name = "scope40", alias = "scope")]
    Scope40,
    #[value(name = "esmatlas", alias = "esmfold")]
    Esmatlas,
    #[value(name = "boltz", alias = "boltz1", alias = "boltz2")]
    Boltz,
    #[value(name = "af3", alias = "alphafold3")]
    Af3,
    #[value(name = "custom")]
    Custom,
}

impl CliStructureSource {
    pub(crate) const fn to_source_override(self) -> Option<StructureSource> {
        match self {
            Self::Auto => None,
            Self::Pdb => Some(StructureSource::WwPdb),
            Self::AfdbSwissProt => Some(StructureSource::AfdbSwissProt),
            Self::AfdbProteome => Some(StructureSource::AfdbProteome),
            Self::Scope40 => Some(StructureSource::Scope40),
            Self::Esmatlas => Some(StructureSource::EsmFold),
            Self::Boltz => Some(StructureSource::BoltzOpenFold),
            Self::Af3 => Some(StructureSource::AlphaFold3),
            Self::Custom => Some(StructureSource::Custom),
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct Ingest3dArgs {
    /// Input structure path(s) (`.cif`/`.mmcif`/`.pdb`/`.gz`, directory of structures, or `.tar`/`.tar.gz` archive; comma-separated or repeated)
    #[arg(short, long, value_delimiter = ',', num_args = 1.., required = true)]
    pub(crate) input: Vec<PathBuf>,
    /// Output `.p3d` 3D Structure & Conformation Vault file path
    #[arg(short, long)]
    pub(crate) output: PathBuf,
    /// Structure source override (`auto`, `pdb`, `afdb-swissprot`, `afdb-proteome`, `scope40`, `esmatlas`, `boltz`, `af3`, or `custom`)
    #[arg(long, value_enum, default_value_t = CliStructureSource::Auto)]
    pub(crate) source: CliStructureSource,
    /// Optional single-character chain ID filter (e.g. `A`)
    #[arg(long)]
    pub(crate) chain: Option<char>,
    /// Optional EBI SIFTS `pdb_chain_uniprot.tsv[.gz]` path to backfill missing per-chain `UniProt` accessions and 1-based domain starts
    #[arg(long)]
    pub(crate) sifts: Option<PathBuf>,
    /// Optional EBI SIFTS `pdb_chain_taxonomy.tsv[.gz]` path to backfill missing per-chain NCBI `TaxId` and scientific names
    #[arg(long)]
    pub(crate) sifts_taxonomy: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) reference: ReferenceJoinCliOpts,
    #[command(flatten)]
    pub(crate) provenance: ProvenanceCliOpts,
    /// Emit structured JSON summary
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct Merge3dArgs {
    /// Input `.p3d` vault path(s) to merge (accepts comma-separated paths or repeated `--input`; required unless `--refresh-p3djoin` is set)
    #[arg(short, long = "input", visible_alias = "inputs", value_delimiter = ',', num_args = 1.., required_unless_present = "refresh_p3djoin")]
    pub(crate) input: Vec<PathBuf>,
    /// Output unified `.p3d` 3D Structure & Conformation Vault file path (or existing `.p3d` path when `--refresh-p3djoin` is set)
    #[arg(short, long)]
    pub(crate) output: PathBuf,
    /// Refresh companion `<vault>.p3djoin` v6 sidecars against an existing `--output <structures.p3d>` without modifying the `.p3d` archive
    #[arg(long, conflicts_with = "input")]
    pub(crate) refresh_p3djoin: bool,
    /// Optional `.pvault` file path(s) to refresh when `--refresh-p3djoin` is set (defaults to all sibling `.pvault` archives in `<output_dir>`)
    #[arg(long, value_delimiter = ',')]
    pub(crate) vault: Vec<PathBuf>,
    /// Optional structure source to exclude from the first input vault during zero-redecode merge (`pdb`, `afdb-swissprot`, `afdb-proteome`, `scope40`, `esmatlas`, `boltz`, `af3`, or `custom`)
    #[arg(long, value_enum)]
    pub(crate) exclude_source: Option<CliStructureSource>,
    /// Optional EBI SIFTS `pdb_chain_uniprot.tsv[.gz]` path to backfill missing per-chain `UniProt` accessions and 1-based domain starts
    #[arg(long)]
    pub(crate) sifts: Option<PathBuf>,
    /// Optional EBI SIFTS `pdb_chain_taxonomy.tsv[.gz]` path to backfill missing per-chain NCBI `TaxId` and scientific names
    #[arg(long)]
    pub(crate) sifts_taxonomy: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) reference: ReferenceJoinCliOpts,
    /// Emit structured JSON summary
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
#[group(required = true, multiple = false)]
pub(crate) struct CliExportPdbTarget {
    /// Ordinal 0-based `SeqId`
    #[arg(short, long)]
    pub(crate) seq_id: Option<u32>,
    /// Accession or domain slice (e.g. `P0A6F5`, `CH60_ECOLI`, or `CH60_ECOLI/19-524`)
    #[arg(short, long)]
    pub(crate) accession: Option<String>,
}

#[derive(Args, Debug)]
pub(crate) struct ExportPdbArgs {
    /// Path to the `.p3d` or `.pvault` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    #[command(flatten)]
    pub(crate) target: CliExportPdbTarget,
    /// 0-based conformational state index (`0..conformation_count`)
    #[arg(long, default_value_t = 0)]
    pub(crate) state: u16,
    /// Output `.pdb` file path (or `-` for stdout)
    #[arg(short, long)]
    pub(crate) output: PathBuf,
}

#[derive(Args, Debug)]
pub(crate) struct InspectArgs {
    /// Path to the `.pvault` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    /// Optional cluster ID (`0..total_clusters`)
    #[arg(short, long, conflicts_with = "family")]
    pub(crate) cluster_id: Option<u32>,
    /// Optional Pfam family accession (`PF00001` or `PF00001.25`)
    #[arg(short, long, conflicts_with = "cluster_id")]
    pub(crate) family: Option<String>,
    /// Include 1D co-evolutionary epistasis (`MI` & `MI_APC`) top couplings
    #[arg(long)]
    pub(crate) epistasis: bool,
    /// Evaluate zero-shot epistatic mutational fitness (`Delta E`) for a candidate construct sequence
    #[arg(long)]
    pub(crate) construct_seq: Option<String>,
    /// Evaluate a batch of up to 128 candidate constructs from a FASTA file against the hoisted epistasis table (`RM-43`)
    #[arg(long)]
    pub(crate) batch_fasta: Option<PathBuf>,
    /// Perform windowed in-silico saturation mutagenesis (`START..END`, 1-based inclusive: construct residues when `--construct-seq` is given, else centroid columns; width <= 64, `RM-43`)
    #[arg(long)]
    pub(crate) dms_window: Option<String>,
    /// Emit structured JSON instead of formatted text for vault overview
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct AuditArgs {
    /// Path to the `.pvault` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    /// Optional 0-based Cluster ID (`0..total_clusters`; auto-discovered when `--construct-seq` or `--fasta` is provided)
    #[arg(short, long, conflicts_with = "family")]
    pub(crate) cluster_id: Option<u32>,
    /// Optional Pfam family accession (`PF00001` or versioned `PF00001.25`)
    #[arg(short, long, conflicts_with = "cluster_id")]
    pub(crate) family: Option<String>,
    /// Optional candidate construct sequence or inline FASTA (`>chainA\nACDEF...`)
    #[arg(long)]
    pub(crate) construct_seq: Option<String>,
    /// Optional multi-chain FASTA file path or inline FASTA string for construct audit
    #[arg(long)]
    pub(crate) fasta: Option<String>,
    /// Expression compartment intent (`cytosolic`, `secreted`, or `membrane`)
    #[arg(long, value_enum, ignore_case = true, default_value_t = CliCompartmentIntent::Cytosolic)]
    pub(crate) intent: CliCompartmentIntent,
    /// Taxonomic paralog pairing strategy for multi-chain constructs (`greedy` or `operon`)
    #[arg(long, value_enum, ignore_case = true, default_value_t = CliPairingStrategy::Greedy)]
    pub(crate) pairing: CliPairingStrategy,
    /// Optional FASTA file of up to 128 candidate constructs for hoisted leaderboard ranking (`RM-43`)
    #[arg(long)]
    pub(crate) batch_fasta: Option<PathBuf>,
    /// Optional 1-based inclusive span `START..END` (construct residues when `--construct-seq`/`--fasta` is given, else centroid columns; width <= 64) for windowed saturation mutagenesis (`RM-43`)
    #[arg(long)]
    pub(crate) dms_window: Option<String>,
    /// Maximum information-content-sorted active alignment columns for APC epistasis (`2..=64`, default `48`)
    #[arg(long, default_value_t = pvault_query::service::DEFAULT_MAX_ACTIVE_COLS)]
    pub(crate) max_active_cols: usize,
    /// Top-K coupled pairs or DMS mutants to report (`1..=64`, default `16`)
    #[arg(long, default_value_t = 16)]
    pub(crate) top_k: usize,
    /// Include sequence-mutating construct rescue variants (`E16` PROSS/SolubleMPNN, `E18` `SERp`, `Cys`-scrub)
    #[arg(long, visible_alias = "rescue")]
    pub(crate) include_rescue: bool,
    /// Optional output path to write the full JSON construct audit & DMS landscape report
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
    /// Emit structured JSON output
    #[arg(long)]
    pub(crate) json: bool,
}

impl InspectArgs {
    pub(crate) fn resolve_scope(&self) -> anyhow::Result<InspectScope<'_>> {
        match (self.cluster_id, self.family.as_deref()) {
            (Some(raw), None) => {
                let cid =
                    ClusterId::new(raw).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
                Ok(InspectScope::SingleCluster(ClusterSelector::ById(cid)))
            }
            (None, Some(fam)) => Ok(InspectScope::SingleCluster(ClusterSelector::ByFamily(fam))),
            (None, None) => Ok(InspectScope::VaultOverview),
            (Some(_), Some(_)) => {
                anyhow::bail!("Specify either --cluster-id or --family, not both")
            }
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct LookupArgs {
    /// Path(s) to `.pvault` file(s) (accepts comma-separated paths or repeated `--vault`)
    #[arg(short, long, value_delimiter = ',', required = true)]
    pub(crate) vault: Vec<PathBuf>,
    #[command(flatten)]
    pub(crate) target: CliLookupTarget,
    /// Maximum number of sequences returned for `--prefix` / `--stem` scans
    #[arg(short, long, default_value = "25")]
    pub(crate) limit: NonZeroU32,
    /// Output format (`fasta`, `json`, or `tsv`)
    #[arg(long, value_enum, default_value_t = CliLookupFormat::Fasta)]
    pub(crate) format: CliLookupFormat,
}

#[derive(Args, Debug)]
pub(crate) struct FilterArgs {
    /// Path(s) to `.pvault` file(s) (accepts comma-separated paths or repeated `--vault`)
    #[arg(short, long, value_delimiter = ',', required = true)]
    pub(crate) vault: Vec<PathBuf>,
    /// SQL-style 4-tier filter expression (e.g. `"tax_id = 9606 AND description ~= 'kinase' AND arch = 'SH2~SH3~Pkinase' AND len IN 150..350 AND gravy < 0 AND n_term_gravy(24) >= 1.2 AND c_term_charge <= -2.0 AND plddt >= 85"`)
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Optional sort order or multi-column sort chain (e.g. `"plddt_desc,len_asc"` or `"gravy ASC, len ASC"`)
    #[arg(long)]
    pub(crate) sort: Option<String>,
    /// 0-based pagination offset into matched sequences (`RoaringBitmap::select(rank)`)
    #[arg(long, default_value_t = 0)]
    pub(crate) offset: u64,
    /// Maximum records returned per page (`1..=500` in JSON mode, or sample limit for FASTA/TSV unless `--all` is set)
    #[arg(short, long, default_value_t = 50)]
    pub(crate) limit: u32,
    /// Stream all matching records without truncation (for `--format fasta`, `tsv`, or `json`)
    #[arg(long)]
    pub(crate) all: bool,
    /// Output format (`json`, `tsv`, `m8`, `fasta`, `a3m`)
    #[arg(long, value_enum, default_value_t = CliOutputFormat::Json)]
    pub(crate) format: CliOutputFormat,
    /// Print the optimizer and physical execution plan (`EXPLAIN`) as JSON without scanning
    #[arg(long)]
    pub(crate) explain: bool,
}

#[derive(Args, Debug)]
pub(crate) struct AsrArgs {
    /// Path to the `.pvault` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    #[command(flatten)]
    pub(crate) target: CliClusterTarget,
    /// Optional internal or leaf `TreeNodeId` (defaults to the root node)
    #[arg(long)]
    pub(crate) node: Option<u16>,
    /// Substitution rate model (`blosum62` or `jukes-cantor`)
    #[arg(long, default_value = "blosum62")]
    pub(crate) model: String,
    /// Phylogenetic tree algorithm (`nj` or `upgma`)
    #[arg(long, default_value = "nj")]
    pub(crate) algorithm: String,
    /// Maximum leaves sampled for phylogeny (`2..=256`)
    #[arg(long, default_value_t = 64)]
    pub(crate) max_leaves: u16,
    /// Emit structured JSON output instead of FASTA + summary
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct MsaArgs {
    /// Path to the `.pvault` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    #[command(flatten)]
    pub(crate) target: CliClusterTarget,
    /// Output `.a3m` file path
    #[arg(short, long)]
    pub(crate) output: PathBuf,
    /// Optional query sequence to project transitively onto the cluster (`Delta(Q -> C_k) o Delta(C_k -> S_i)`)
    #[arg(short, long)]
    pub(crate) query: Option<String>,
    /// Minimum % identity to cluster centroid (`0..=100`)
    #[arg(long, default_value_t = 0)]
    pub(crate) min_pct_id: u8,
    /// Minimum % coverage of cluster centroid (`0..=100`)
    #[arg(long, default_value_t = 0)]
    pub(crate) min_cov: u8,
    /// Optional SQL-style 4-tier `WHERE` expression to filter cluster members
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Optional reference column window `START..END` (0-based, end-exclusive) or `START:LEN`
    #[arg(long)]
    pub(crate) cols: Option<String>,
    /// Maximum number of member sequences to export
    #[arg(long)]
    pub(crate) max_seqs: Option<NonZeroU32>,
    /// Sequence header format (`seq-id` or `accession`)
    #[arg(long, value_enum, default_value_t = CliMsaHeaderFormat::SeqId)]
    pub(crate) headers: CliMsaHeaderFormat,
    /// Diversity-maximizing (`hhfilter:90:128`) or sub-clade (`afcluster:4:0`) MSA subsampling
    #[arg(long)]
    pub(crate) subsample: Option<String>,
    /// Specificity-Determining Position (SDP) active-site column rules (e.g. `"189D, 216G, !226A"` or `"5=D, 8=[KR], 12=!P"`)
    #[arg(long)]
    pub(crate) sdp: Option<String>,
}

#[derive(Args, Copy, Clone, Debug)]
pub(crate) struct SearchScoringArgs {
    /// Disable local sliding-window (`W=20`) amino acid compositional bias correction
    #[arg(long)]
    pub(crate) no_comp_bias: bool,
    /// Use entropy-weighted structural core scoring from 2-bit `EntropyBin` profiles
    #[arg(long)]
    pub(crate) entropy_weighted: bool,
    /// Enable two-pass profile-guided (PSSM) remote homolog expansion
    #[arg(long)]
    pub(crate) two_pass: bool,
}

#[derive(Args, Debug)]
pub(crate) struct SearchArgs {
    /// Path(s) to `.pvault` or `.p3d` file(s) (accepts comma-separated paths or repeated `--vault`)
    #[arg(short, long, value_delimiter = ',', required = true)]
    pub(crate) vault: Vec<PathBuf>,
    #[command(flatten)]
    pub(crate) target: CliSearchTarget,
    /// Minimum 1D % identity to query (`0..=100`; defaults to `20` for `--seq` and `0` for `--chain-3d`)
    #[arg(long, visible_alias = "min-pct-id")]
    pub(crate) min_id: Option<u8>,
    /// Minimum `State3Di` structural alphabet % identity (`0..=100`, default `0`) for `--chain-3d`
    #[arg(long, visible_alias = "min-3di-id", default_value_t = 0)]
    pub(crate) min_pct_id_3di: u8,
    /// Minimum % query coverage (`0..=100`)
    #[arg(long, default_value_t = 0)]
    pub(crate) min_cov: u8,
    /// Maximum Karlin-Altschul E-value cutoff
    #[arg(long, visible_alias = "max-e-value")]
    pub(crate) max_eval: Option<f64>,
    #[command(flatten)]
    pub(crate) scoring: SearchScoringArgs,
    /// Deep member-verified PROSITE motif scan across cluster members
    #[arg(long)]
    pub(crate) deep_members: bool,
    /// Optional SQL-style 4-tier `WHERE` pre-filter expression (e.g. `"tax_id = 9606 AND family = 'PF00001' AND description ~= 'kinase'"`)
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Minimum predicted `pLDDT` cutoff for `--chain-3d` structural search (`0` = modality-neutral no-op; `1..=100` = predicted models only)
    #[arg(long)]
    pub(crate) min_plddt: Option<u8>,
    /// Maximum experimental mean crystallographic/cryo-EM `B`-factor cutoff in `Å²` (`0.5..=127.5`, experimental chains only) for `--chain-3d`
    #[arg(long)]
    pub(crate) max_b_factor: Option<f32>,
    /// Collapse redundant `--chain-3d` hits sharing the same canonical protein stem across PDB + AFDB
    #[arg(long)]
    pub(crate) dedup_by_protein: bool,
    /// Maximum sample sequences or homologous clusters returned (`1..=256`)
    #[arg(short, long, default_value = "25")]
    pub(crate) limit: NonZeroU32,
    /// Output format (`json`, `tsv`, `m8`, `fasta`, `a3m`)
    #[arg(long, value_enum)]
    pub(crate) format: Option<CliOutputFormat>,
    /// Emit structured JSON output
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct Measure3dArgs {
    /// Path to the `.pvault` or standalone `.p3d` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    /// Ordinal 0-based `SeqId` (optional when `--constellation` is used in batch mode)
    #[arg(short, long, conflicts_with = "accession")]
    pub(crate) seq_id: Option<u32>,
    /// Accession or domain slice (e.g. `P0A6F5`, `CH60_ECOLI`, or `CH60_ECOLI/19-524`)
    #[arg(short, long, conflicts_with = "seq_id")]
    pub(crate) accession: Option<String>,
    /// Comma-separated 1-based residue contact pairs `r1:r2` (e.g. `2:10,5:32`)
    #[arg(short, long, default_value = "")]
    pub(crate) pairs: String,
    /// 3D geometric constellation / catalytic triad specification (e.g. `"S-H:2.5..5.5, H-D:2.5..5.0"` or `"195S-57H:2.5..5.5"`)
    #[arg(long, visible_alias = "triad")]
    pub(crate) constellation: Option<String>,
    /// Optional SQL-style 4-tier `WHERE` pre-filter expression for batch `--constellation` evaluation
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Maximum matched chains to display in batch `--constellation` mode
    #[arg(short, long, default_value_t = 25)]
    pub(crate) limit: usize,
    /// Emit structured JSON output
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct ColabfoldArgs {
    /// Path(s) to `.pvault` file(s) (accepts comma-separated paths or primary + `--env-vault`)
    #[arg(short, long, value_delimiter = ',', required = true)]
    pub(crate) vault: Vec<PathBuf>,
    /// Optional auxiliary environmental `.pvault` database (e.g. `colabfold_envdb_202108.pvault`)
    #[arg(long)]
    pub(crate) env_vault: Option<PathBuf>,
    /// Input FASTA file path or inline FASTA string (`>chainA\nACDEF...`)
    #[arg(short, long)]
    pub(crate) fasta: String,
    /// Output `.tar.gz` archive path (or `.a3m` file path)
    #[arg(short, long)]
    pub(crate) output: PathBuf,
    /// Search & pairing mode (`all`, `unpaired`, or `paired`)
    #[arg(long, value_enum, default_value_t = CliColabFoldMode::All)]
    pub(crate) mode: CliColabFoldMode,
    /// Maximum sequences per synthesized MSA
    #[arg(long, default_value = "10000")]
    pub(crate) max_seqs: NonZeroU32,
    /// Taxonomic paralog pairing strategy (`greedy` [alias: `best`] or `operon`)
    #[arg(long, value_enum, ignore_case = true, default_value_t = CliPairingStrategy::Greedy)]
    pub(crate) pairing: CliPairingStrategy,
    /// Optional MSA subsampling mode (`top`, `hhfilter:90:128`, `afcluster:4:0`)
    #[arg(long)]
    pub(crate) subsample: Option<String>,
    /// Homolog search pass mode (`fast`, `adaptive`, `two_pass`, or `three_pass`; defaults to `two_pass`)
    #[arg(long, value_enum, conflicts_with = "two_pass")]
    pub(crate) pass_mode: Option<CliPassMode>,
    /// Force unconditional two-pass profile-guided (PSSM) homolog expansion
    #[arg(long, conflicts_with = "pass_mode")]
    pub(crate) two_pass: bool,
}

impl ColabfoldArgs {
    pub(crate) fn resolve_pass_mode(&self) -> HomologSearchPassMode {
        match (self.pass_mode, self.two_pass) {
            (Some(mode), _) => mode.into(),
            (None, true | false) => HomologSearchPassMode::TwoPassForced,
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct ServeMcpArgs {
    /// Path to the `.pvault` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
}

#[derive(Args, Debug)]
pub(crate) struct Train3diArgs {
    /// Training `.p3d` structure vault path (e.g. `afdb_swissprot.p3d`)
    #[arg(long)]
    pub(crate) p3d: PathBuf,
    /// Path(s) to Pfam `.pvault` file(s) (accepts comma-separated paths or repeated `--vault`)
    #[arg(short, long, value_delimiter = ',', required = true)]
    pub(crate) vault: Vec<PathBuf>,
    /// Optional `Pfam-A.clans.tsv.gz` path for cross-family clan homology pairing
    #[arg(long)]
    pub(crate) clans_tsv: Option<PathBuf>,
    /// Optional held-out `SCOPe40` `.p3d` vault path for sensitivity benchmarking
    #[arg(long)]
    pub(crate) scope40_p3d: Option<PathBuf>,
    /// Minimum chain mean `pLDDT` (`0..=100`) for training structure selection
    #[arg(long, default_value_t = 80)]
    pub(crate) min_plddt: u8,
    /// Maximum stratified homologous domain pairs to sample
    #[arg(long, default_value_t = 25_000)]
    pub(crate) max_domain_pairs: usize,
    /// Number of parallel deterministic RNG seeds (`1..=32`) for 4D VQ-VAE training
    #[arg(long, default_value_t = 12)]
    pub(crate) seeds: usize,
    /// Maximum `SCOPe40` queries to evaluate (`1..=15177`)
    #[arg(long, default_value_t = 2048)]
    pub(crate) scope40_queries: usize,
    /// Optional path to `crates/3d/src/state3di_weights.rs` to atomically write trained weights
    #[arg(long)]
    pub(crate) write_weights: Option<PathBuf>,
    /// Optional path to `crates/core/src/blosum.rs` to atomically update `FOLDSEEK_3DI_SCORES`
    #[arg(long)]
    pub(crate) write_blosum: Option<PathBuf>,
    /// Emit structured JSON summary
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct IngestTaxonomyArgs {
    /// Input NCBI taxdump directory (`nodes.dmp` + `names.dmp` [+ `merged.dmp`]) or `MMseqs2` binary `*_taxonomy` file (optional when `--refresh-vaults` is set)
    #[arg(short, long, required_unless_present = "refresh_vaults")]
    pub(crate) input: Option<PathBuf>,
    /// Output `.pvtax` file path (e.g. `data/tax.pvtax`)
    #[arg(short, long)]
    pub(crate) output: PathBuf,
    /// Optional explicit `.pvault` path(s) to pre-index Section 5 superkingdom bitmaps for (defaults to auto-discovering `*.pvault` in `--output` directory)
    #[arg(short, long, value_delimiter = ',')]
    pub(crate) vault: Vec<PathBuf>,
    /// Refresh only Section 5 (`VaultSuperkingdomBitmaps`) of an existing `.pvtax` file while preserving Sections 1–4 (`DfsRank` tree) byte-for-byte
    #[arg(long)]
    pub(crate) refresh_vaults: bool,
    /// Upstream NCBI Taxonomy release version (e.g. `2026_01`)
    #[arg(long, default_value = "2026_01")]
    pub(crate) release: String,
    /// Emit structured JSON summary
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct RefreshPdomArgs {
    /// Path to the `.pvault` file (`--vault <path>`)
    #[arg(short, long, conflicts_with = "positional_vault")]
    pub(crate) vault: Option<PathBuf>,
    /// Positional path to the `.pvault` file
    #[arg(value_name = "VAULT", required_unless_present = "vault")]
    pub(crate) positional_vault: Option<PathBuf>,
    #[command(flatten)]
    pub(crate) reference: ReferenceJoinCliOpts,
    /// Optional output `.pdom` file path (defaults to `<vault_stem>.pdom` in-place atomic upgrade)
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
    /// Emit structured JSON summary
    #[arg(long)]
    pub(crate) json: bool,
}

impl RefreshPdomArgs {
    pub(crate) fn vault_path(&self) -> anyhow::Result<&std::path::Path> {
        self.vault
            .as_deref()
            .or(self.positional_vault.as_deref())
            .ok_or_else(|| anyhow::anyhow!("Specify a .pvault path via <VAULT> or --vault"))
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Ingest Stockholm (`.sto`/`.gz`), `.a3m` / `.a3m.tar.gz`, `MMseqs2` `ffindex`/`ffdata`, `FASTA + --clusters-tsv`, or `ColabFold` `.tsv` into a `.pvault` database
    Ingest(IngestArgs),
    /// Atomically upgrade or rebuild a companion `<vault>.pdom` (`PVDOM21`) normalized domain-locus CSR sidecar without re-ingesting `.pvault`/`.pvpack`
    #[command(name = "refresh-pdom", visible_alias = "refresh_pdom")]
    RefreshPdom(RefreshPdomArgs),
    /// Ingest NCBI Taxonomy (`nodes.dmp` + `names.dmp` or `MMseqs2` binary `*_taxonomy`) into a zero-copy `tax.pvtax` side-table
    #[command(name = "ingest-taxonomy", visible_alias = "ingest_taxonomy")]
    IngestTaxonomy(IngestTaxonomyArgs),
    /// Ingest PDB (`.pdb`/`.gz`), `ModelCIF`/`mmCIF` (`.cif`/`.gz`), directories, or `AlphaFold` `.tar` archives into a `.p3d` 3D Structure Vault
    #[command(name = "ingest-3d", visible_alias = "ingest3d")]
    Ingest3d(Ingest3dArgs),
    /// Zero-redecode merge of multiple `.p3d` structure vaults into a single unified `.p3d` vault
    #[command(name = "merge-3d", visible_alias = "merge3d")]
    Merge3d(Merge3dArgs),
    /// Reconstruct and export an explicit atomistic `PDB` file (`N, CA, C, O, CB` + `REMARK 800` provenance) from a `.p3d` or `.pvault`
    #[command(name = "export-pdb", visible_alias = "export_pdb")]
    ExportPdb(ExportPdbArgs),
    /// Inspect a `.pvault` database or a specific cluster / Pfam family (with optional epistasis & construct fitness)
    #[command(visible_alias = "info")]
    Inspect(InspectArgs),
    /// Unified pre-flight construct & wet-lab developability audit (`RM-105`), hoisted batch leaderboard (`--batch-fasta`), and windowed in-silico DMS (`--dms-window`)
    Audit(AuditArgs),
    /// Sub-millisecond sequence, stem, exact sequence hash, or 1D domain architecture retrieval
    Lookup(LookupArgs),
    /// Filter sequences by taxonomy, species mnemonic, family, length, or `.p3d` 3D structural quality
    Filter(FilterArgs),
    /// Reconstruct ancestral sequences (`ASR`) at any phylogenetic node via Felsenstein pruning + Fitch indel parsimony
    Asr(AsrArgs),
    /// Materialize a cluster's `.a3m` Multiple Sequence Alignment (with optional subsampling, SDP rules, or query projection)
    #[command(visible_alias = "export-a3m")]
    Msa(MsaArgs),
    /// Scan the `.pvault` database with a bit-parallel PROSITE motif (`--pattern`) or statistical SWAR DP homolog search (`--seq`)
    Search(SearchArgs),
    /// Evaluate local anchored `NeRF` 3D residue pair distances ($C_\alpha / C_\beta$), `3Di` states, Kabsch TM-score, and Cα lDDT
    #[command(name = "measure-3d", visible_alias = "measure3d")]
    Measure3d(Measure3dArgs),
    /// Synthesize a `ColabFold`-compatible `.tar.gz` archive (`uniref.a3m`, `pair.a3m`, `pdb70.m8`) for monomer or multimer FASTA queries
    Colabfold(ColabfoldArgs),
    /// Start the JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio
    ServeMcp(ServeMcpArgs),
    /// Train the 18-feature chiral 4D VQ-VAE `State3Di-v2` structural alphabet encoder and log-odds substitution matrix
    #[command(name = "train-3di", visible_alias = "train3di")]
    Train3di(Train3diArgs),
}

fn main() -> anyhow::Result<()> {
    verify_host_cpu_features("pvault");
    let cli = Cli::parse();
    let cli_threads = match cli.threads {
        Some(n) => Some(
            ThreadCount::new(n)
                .ok_or_else(|| anyhow::anyhow!("--threads must be greater than zero"))?,
        ),
        None => None,
    };
    let cli_encode_bytes = match cli.encode_batch_bytes.as_deref() {
        Some(raw) => Some(raw.parse::<ByteBudget>()?),
        None => None,
    };
    let overrides = CliResourceOverrides {
        config_path: cli.config.clone(),
        compute_threads: cli_threads,
        writer_encode_batch_bytes: cli_encode_bytes,
    };
    let resource_cfg = PvaultResourceConfig::init_global(&overrides)?;
    let compute_threads = init_rayon_pool(Some(resource_cfg.ingest.compute_threads.get().get()));
    let explicit_p3d = cli.p3d.as_deref();

    match cli.command {
        Commands::Ingest(ref args) => cmd_ingest(args, explicit_p3d, compute_threads),
        Commands::RefreshPdom(ref args) => cmd_refresh_pdom(args),
        Commands::IngestTaxonomy(ref args) => cmd_ingest_taxonomy(args),
        Commands::Ingest3d(ref args) => cmd_ingest_3d(args, compute_threads),
        Commands::Merge3d(ref args) => cmd_merge_3d(args, compute_threads),
        Commands::ExportPdb(ref args) => cmd_export_pdb(args, explicit_p3d, args.state),
        Commands::Inspect(ref args) => cmd_inspect(args, explicit_p3d),
        Commands::Audit(ref args) => cmd_audit(args, explicit_p3d),
        Commands::Lookup(ref args) => cmd_lookup(args, explicit_p3d),
        Commands::Filter(ref args) => cmd_filter(args, explicit_p3d),
        Commands::Asr(ref args) => cmd_asr(args, explicit_p3d),
        Commands::Msa(ref args) => cmd_msa(args, explicit_p3d),
        Commands::Search(ref args) => cmd_search(args, explicit_p3d),
        Commands::Measure3d(ref args) => cmd_measure_3d(args, explicit_p3d),
        Commands::Colabfold(ref args) => cmd_colabfold(args, explicit_p3d),
        Commands::ServeMcp(ref args) => cmd_serve_mcp(args, explicit_p3d),
        Commands::Train3di(ref args) => cmd_train_3di(args),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_subcommands_and_output_format_niche() {
        assert_eq!(core::mem::size_of::<Option<CliOutputFormat>>(), 1);
        let cli = Cli::try_parse_from([
            "pvault",
            "search",
            "--vault",
            "test.pvault",
            "--seq",
            "ACDEFGHIKLMNPQRSTVWY",
            "--min-id",
            "30",
            "--min-cov",
            "50",
            "--max-eval",
            "1e-5",
            "--entropy-weighted",
            "--format",
            "m8",
        ])
        .unwrap();
        assert!(matches!(cli.command, Commands::Search(_)));

        let cli_asr = Cli::try_parse_from([
            "pvault",
            "asr",
            "--vault",
            "test.pvault",
            "--cluster-id",
            "0",
            "--model",
            "blosum62",
        ])
        .unwrap();
        assert!(matches!(cli_asr.command, Commands::Asr(_)));

        let cli_filter = Cli::try_parse_from([
            "pvault",
            "filter",
            "--vault",
            "test.pvault",
            "--where",
            "species ~= 'HUMAN' AND tax_id != 562 AND plddt >= 80",
            "--offset",
            "0",
            "--limit",
            "50",
            "--format",
            "tsv",
        ])
        .unwrap();
        assert!(matches!(cli_filter.command, Commands::Filter(_)));

        let cli_ingest_3d = Cli::try_parse_from([
            "pvault",
            "ingest-3d",
            "--input",
            "UP000000625_83333_ECOLI_v4.tar",
            "--output",
            "afdb_ecoli.p3d",
            "--source",
            "afdb",
        ])
        .unwrap();
        assert!(matches!(cli_ingest_3d.command, Commands::Ingest3d(_)));

        let cli_export_pdb = Cli::try_parse_from([
            "pvault",
            "export-pdb",
            "--vault",
            "afdb_ecoli.p3d",
            "--accession",
            "CH60_ECOLI/19-524",
            "--state",
            "0",
            "--output",
            "/tmp/out.pdb",
        ])
        .unwrap();
        assert!(matches!(cli_export_pdb.command, Commands::ExportPdb(_)));

        let cli_audit = Cli::try_parse_from([
            "pvault",
            "audit",
            "--vault",
            "test.pvault",
            "--cluster-id",
            "0",
            "--intent",
            "secreted",
            "--batch-fasta",
            "candidates.fasta",
            "--dms-window",
            "1..32",
            "--max-active-cols",
            "24",
            "--json",
        ])
        .unwrap();
        match cli_audit.command {
            Commands::Audit(ref a) => assert_eq!(a.max_active_cols, 24),
            ref other => panic!("expected Audit subcommand, got {other:?}"),
        }
    }

    #[test]
    fn test_cli_measure_3d_and_pairing_aliases() {
        for subcmd in ["measure-3d", "measure3d"] {
            let cli_m3d = Cli::try_parse_from([
                "pvault",
                subcmd,
                "--vault",
                "afdb_ecoli.p3d",
                "--seq-id",
                "0",
                "--pairs",
                "2:10,5:32",
            ]);
            assert!(matches!(
                cli_m3d.map(|c| c.command),
                Ok(Commands::Measure3d(_))
            ));
        }

        for pairing in ["greedy", "best", "GREEDY", "BEST"] {
            let cli_cf = Cli::try_parse_from([
                "pvault",
                "colabfold",
                "--vault",
                "test.pvault",
                "--fasta",
                r">101\nACDEFGHIKLMNPQRSTVWY",
                "--output",
                "/tmp/out.a3m",
                "--pairing",
                pairing,
            ]);
            match cli_cf.map(|c| c.command) {
                Ok(Commands::Colabfold(args)) => {
                    assert_eq!(args.pairing, CliPairingStrategy::Greedy);
                }
                other => panic!("expected Colabfold subcommand, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_all_cli_subcommands_documented_in_oss_docs() {
        use clap::CommandFactory;
        let cli_guide = include_str!("../../../docs/cli-guide.md");
        let ingestion_guide = include_str!("../../../docs/ingestion.md");
        let cmd = Cli::command();
        let mut count = 0usize;
        for sub in cmd.get_subcommands() {
            let name = sub.get_name();
            if name == "help" {
                continue;
            }
            count += 1;
            let in_cli = cli_guide.contains(name);
            let in_ingest = ingestion_guide.contains(name);
            assert!(
                in_cli || in_ingest,
                "CLI subcommand '{name}' is missing from both pvault/docs/cli-guide.md and pvault/docs/ingestion.md (INV-DOC-SURFACE-SYNC-5)"
            );
        }
        assert_eq!(count, 17, "Expected 17 canonical pvault CLI subcommands");

        for flag in ["--include-rescue", "--rescue"] {
            let parsed = Cli::try_parse_from([
                "pvault",
                "audit",
                "--vault",
                "test.pvault",
                "--construct-seq",
                "MKTIILSYL",
                flag,
            ]);
            match parsed.map(|c| c.command) {
                Ok(Commands::Audit(args)) => assert!(args.include_rescue),
                other => panic!("expected Audit subcommand for {flag}, got {other:?}"),
            }
        }

        let refresh_parsed = Cli::try_parse_from([
            "pvault",
            "merge-3d",
            "--output",
            "data/structures.p3d",
            "--refresh-p3djoin",
            "--vault",
            "data/sprot2503.pvault,data/pfam_a.pvault",
        ]);
        match refresh_parsed.map(|c| c.command) {
            Ok(Commands::Merge3d(args)) => {
                assert!(args.refresh_p3djoin);
                assert!(args.input.is_empty());
                assert_eq!(args.vault.len(), 2);
            }
            other => panic!("expected Merge3d --refresh-p3djoin, got {other:?}"),
        }
    }

    #[test]
    fn test_cli_filter_metric_sort_all_window_guard_and_seq_id_desc_stream() -> anyhow::Result<()> {
        use pvault_core::types::TopologyMode;
        use pvault_ingest::stockholm::parse_stockholm_stream;
        use pvault_storage::writer::VaultWriter;
        use std::io::Cursor;

        let tmp = tempfile::tempdir()?;
        let vault_path = tmp.path().join("cli_filter_guard.pvault");
        let sto = concat!(
            "# STOCKHOLM 1.0\n#=GF ID CliFam\n#=GF AC PF97001.1\n",
            "C_SEQ0/1-12 ACDEFGHIKLMN\n",
            "C_SEQ1/1-12 ACDEFGHIKLMF\n",
            "//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
        writer.finish(&vault_path)?;

        // 1. `--sort gravy_desc --all` must fail fast with MAX_SORT_WINDOW error
        let metric_all_args = FilterArgs {
            vault: vec![vault_path.clone()],
            where_clause: Some("len >= 10".to_owned()),
            sort: Some("gravy_desc".to_owned()),
            offset: 0,
            limit: 50,
            all: true,
            explain: false,
            format: CliOutputFormat::Fasta,
        };
        let err = cmd_filter(&metric_all_args, None)
            .expect_err("metric sort with --all must fail MAX_SORT_WINDOW check");
        assert!(err.to_string().contains("MAX_SORT_WINDOW"));

        // 2. `--sort seq_id_desc --all` succeeds (unbounded ordinal reverse streaming)
        let ordinal_all_args = FilterArgs {
            sort: Some("seq_id_desc".to_owned()),
            ..metric_all_args
        };
        cmd_filter(&ordinal_all_args, None)?;

        Ok(())
    }

    #[test]
    fn test_cli_refresh_pdom_and_search_3di_mode_aware_flags() -> anyhow::Result<()> {
        let pdom_cli = Cli::try_parse_from([
            "pvault",
            "refresh-pdom",
            "data/pfam_a.pvault",
            "--output",
            "/tmp/pfam_a.dom.pdom",
            "--no-reference-join",
            "--json",
        ])?;
        match pdom_cli.command {
            Commands::RefreshPdom(args) => {
                assert_eq!(args.vault_path()?, PathBuf::from("data/pfam_a.pvault"));
                assert_eq!(args.output, Some(PathBuf::from("/tmp/pfam_a.dom.pdom")));
                assert!(args.reference.no_reference_join);
                assert!(args.json);
            }
            other => panic!("expected RefreshPdom, got {other:?}"),
        }

        // `--chain-3d` defaults `min_pct_id` to 0 while `--seq` defaults `min_pct_id` to 20!
        let search_3di_default = Cli::try_parse_from([
            "pvault",
            "search",
            "--vault",
            "structures.p3d",
            "--chain-3d",
            "AF-P00533-F1",
            "--min-pct-id-3di",
            "35",
            "--max-e-value",
            "1e-3",
            "--dedup-by-protein",
        ])?;
        match search_3di_default.command {
            Commands::Search(args) => {
                assert_eq!(args.min_id, None);
                assert_eq!(args.min_pct_id_3di, 35);
                assert!(args.dedup_by_protein);
                match args.target.resolve(args.min_id, args.min_pct_id_3di)? {
                    CliSearchMode::Structural3Di {
                        min_pct_id,
                        min_pct_id_3di,
                        ..
                    } => {
                        assert_eq!(min_pct_id.get(), 0);
                        assert_eq!(min_pct_id_3di.get(), 35);
                    }
                    other => panic!("expected Structural3Di, got {other:?}"),
                }
            }
            other => panic!("expected Search, got {other:?}"),
        }

        let search_seq_default = Cli::try_parse_from([
            "pvault",
            "search",
            "--vault",
            "test.pvault",
            "--seq",
            "ACDEFGHIKLMNPQRSTVWY",
        ])?;
        match search_seq_default.command {
            Commands::Search(args) => {
                match args.target.resolve(args.min_id, args.min_pct_id_3di)? {
                    CliSearchMode::HomologQuery { min_pct_id, .. } => {
                        assert_eq!(min_pct_id.get(), 20);
                    }
                    other => panic!("expected HomologQuery, got {other:?}"),
                }
            }
            other => panic!("expected Search, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn test_cli_colabfold_pass_mode_and_two_pass_flags() -> anyhow::Result<()> {
        // `pvault colabfold`: defaults to TwoPassForced, honors --pass-mode & --two-pass, rejects conflicts
        assert_eq!(core::mem::size_of::<Option<CliPassMode>>(), 1);
        let cf_default = Cli::try_parse_from([
            "pvault",
            "colabfold",
            "--vault",
            "test.pvault",
            "--fasta",
            ">q\nACDEF",
            "--output",
            "/tmp/out.tar.gz",
        ])?;
        match cf_default.command {
            Commands::Colabfold(args) => {
                assert_eq!(
                    args.resolve_pass_mode(),
                    HomologSearchPassMode::TwoPassForced
                );
            }
            other => panic!("expected Colabfold, got {other:?}"),
        }
        for (flag_val, expected) in [
            ("fast", HomologSearchPassMode::SinglePassFast),
            ("adaptive", HomologSearchPassMode::TwoPassAdaptive),
            ("two_pass", HomologSearchPassMode::TwoPassForced),
            ("three_pass", HomologSearchPassMode::ThreePassIterative),
        ] {
            let parsed = Cli::try_parse_from([
                "pvault",
                "colabfold",
                "--vault",
                "test.pvault",
                "--fasta",
                ">q\nACDEF",
                "--output",
                "/tmp/out.tar.gz",
                "--pass-mode",
                flag_val,
            ])?;
            match parsed.command {
                Commands::Colabfold(args) => assert_eq!(args.resolve_pass_mode(), expected),
                other => panic!("expected Colabfold, got {other:?}"),
            }
        }
        let cf_two_pass = Cli::try_parse_from([
            "pvault",
            "colabfold",
            "--vault",
            "test.pvault",
            "--fasta",
            ">q\nACDEF",
            "--output",
            "/tmp/out.tar.gz",
            "--two-pass",
        ])?;
        match cf_two_pass.command {
            Commands::Colabfold(args) => {
                assert!(args.two_pass);
                assert_eq!(
                    args.resolve_pass_mode(),
                    HomologSearchPassMode::TwoPassForced
                );
            }
            other => panic!("expected Colabfold, got {other:?}"),
        }
        assert!(
            Cli::try_parse_from([
                "pvault",
                "colabfold",
                "--vault",
                "test.pvault",
                "--fasta",
                ">q\nACDEF",
                "--output",
                "/tmp/out.tar.gz",
                "--pass-mode",
                "fast",
                "--two-pass",
            ])
            .is_err(),
            "--pass-mode and --two-pass must conflict cleanly via clap"
        );
        Ok(())
    }
}
