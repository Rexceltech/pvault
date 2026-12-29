//! CLI entry point for `pvault` (Zero-Copy Referential Proteome & 3D Structure Engine).

mod commands;
mod commands_search;

use clap::{Args, Parser, Subcommand, ValueEnum};
use commands::{
    cmd_asr, cmd_audit, cmd_contrast, cmd_converge, cmd_export_pdb, cmd_extract_gemme34_sidecar,
    cmd_extract_topo_train, cmd_extract_vep_targets, cmd_extract_vep_train, cmd_ingest,
    cmd_ingest_3d, cmd_ingest_taxonomy, cmd_inspect, cmd_lookup, cmd_merge_3d, cmd_ms, cmd_msa,
    cmd_optimize_construct, cmd_query, cmd_refresh_pdom, cmd_score_dms, cmd_score_variants,
    cmd_topo, cmd_train_3di,
};
use commands_search::{cmd_colabfold, cmd_measure_3d, cmd_search, cmd_serve_mcp};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{ByteBudget, ClusterId, Percentage, StructureSource, ThreadCount};
use pvault_ingest::a3m_ingest::IngestFormat;
use pvault_query::colabfold::{DEFAULT_OPERON_MAX_RANK_DELTA, ParalogPairingStrategy};
use pvault_query::reader::{ClusterSelector, MsaHeaderFormat};
use pvault_storage::config::{CliResourceOverrides, PvaultResourceConfig};
use pvault_storage::metadata::HeaderPageCodec;
use pvault_storage::runtime::{init_rayon_pool, verify_host_cpu_features};
use std::num::NonZeroU32;
use std::path::PathBuf;

#[cfg(not(target_env = "msvc"))]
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

#[derive(Copy, Clone, Debug, ValueEnum)]
pub(crate) enum CliLookupEnrichment {
    /// $O(1)$ Section 6 quantized biophysics, zero PROSITE motif scan
    Fast,
    /// Exact 19-metric biophysics reusing Section 6 topology, zero PROSITE motif scan
    Exact,
    /// Exact 19-metric biophysics plus reverse PROSITE catalog motif scan
    Motifs,
}

impl From<CliLookupEnrichment> for pvault_query::service::LookupEnrichment {
    fn from(e: CliLookupEnrichment) -> Self {
        match e {
            CliLookupEnrichment::Fast => Self::FastSoa,
            CliLookupEnrichment::Exact => Self::ExactBiophysics,
            CliLookupEnrichment::Motifs => Self::WithMotifs,
        }
    }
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
#[group(required = false, multiple = false)]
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
        if let Some(ref query_seq) = self.seq {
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
            anyhow::bail!(
                "Specify --seq or --chain-3d (for PROSITE/ELM motif queries, use `pvault query \"FROM <vault> WHERE motif = '...'\"`)"
            )
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum InspectScope<'a> {
    VaultOverview,
    SingleCluster(ClusterSelector<'a>),
    CrossClusterQuery(&'a str),
    UnionClusters(&'a str),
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
                max_rank_delta: DEFAULT_OPERON_MAX_RANK_DELTA,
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

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliExpressionHost {
    #[value(name = "e_coli")]
    EColi,
    #[value(name = "mammalian")]
    Mammalian,
    #[value(name = "insect")]
    Insect,
    #[value(name = "yeast")]
    Yeast,
}

impl From<CliExpressionHost> for pvault_core::biophysics::ExpressionHost {
    fn from(h: CliExpressionHost) -> Self {
        match h {
            CliExpressionHost::EColi => Self::EColi,
            CliExpressionHost::Mammalian => Self::Mammalian,
            CliExpressionHost::Insect => Self::Insect,
            CliExpressionHost::Yeast => Self::Yeast,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliDnaInputMode {
    #[default]
    #[value(name = "off")]
    Off,
    #[value(name = "longest_orf")]
    LongestOrf,
    #[value(name = "frame1")]
    Frame1,
}

impl From<CliDnaInputMode> for pvault_core::dna::DnaInputMode {
    fn from(m: CliDnaInputMode) -> Self {
        match m {
            CliDnaInputMode::Off => Self::Off,
            CliDnaInputMode::LongestOrf => Self::LongestOrf,
            CliDnaInputMode::Frame1 => Self::Frame1,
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
    /// Optional `PVVEP08` neural multimodal VEP model file (`.pvvep`; auto-discovered via `PVAULT_VEP_MODEL` or `<vault_dir>/models/pvvep08_v82_poe_c2_fold1.pvvep` when omitted)
    #[arg(long = "vep-model", global = true)]
    vep_model: Option<PathBuf>,
    /// Optional `PVTOPO05` neural topology, trafficking & subcellular localization model file (`.pvtopo`; auto-discovered via `PVAULT_TOPO_MODEL` or `<vault_dir>/models/pvtopo05_5fold.pvtopo` when omitted)
    #[arg(long = "topo-model", global = true)]
    topo_model: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

/// Global companion vault and neural model path overrides forwarded to CLI subcommands.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct CliModelOverrides<'a> {
    pub(crate) p3d: Option<&'a std::path::Path>,
    pub(crate) vep_model: Option<&'a std::path::Path>,
    pub(crate) topo_model: Option<&'a std::path::Path>,
}

/// Reusable CLI provenance options shared between `ingest` and `stamp-provenance`.
#[derive(Args, Debug, Default, Clone)]
pub(crate) struct ProvenanceCliOpts {
    /// Upstream dataset preset (`pfam-a`, `uniref30`, `uniprot-swissprot`, `colabfold-envdb`, `wwpdb`, `afdb-v4`, `afdb-v6`, or `custom`)
    #[arg(long)]
    pub(crate) source_preset: Option<String>,
    /// Upstream dataset release version (e.g. `39.0`, `2023_02`, `2021_08`, `v6`)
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
    /// Structure source override (`auto`, `pdb`, `afdb-swissprot`, `afdb-proteome`, `esmatlas`, `boltz`, `af3`, or `custom`)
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
    /// Recompute `State3DiArena` (Section 3) and `Syncmer3DiIndex` (Section 6) from reconstructed `State 0` `NeRF` backbones without raw mmCIF re-ingest
    #[arg(long)]
    pub(crate) recompute_3di: bool,
    /// Optional structure source to exclude from the first input vault during zero-redecode merge (`pdb`, `afdb-swissprot`, `afdb-proteome`, `esmatlas`, `boltz`, `af3`, or `custom`)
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
    #[arg(short, long, conflicts_with_all = ["family", "query"])]
    pub(crate) cluster_id: Option<u32>,
    /// Optional Pfam family accession (`PF00001` or `PF00001.25`)
    #[arg(short, long, conflicts_with_all = ["cluster_id", "query"])]
    pub(crate) family: Option<String>,
    /// Optional query sequence for cross-cluster query-anchored inspection & LG+Γ4 phylogeny
    #[arg(short, long, conflicts_with_all = ["cluster_id", "family"])]
    pub(crate) query: Option<String>,
    /// Optional SQL-style 4-tier `WHERE` expression to scope cross-cluster `--query` or multi-cluster union inspection
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Optional explicit anchor `cluster_id` or family name for multi-cluster union `--where` inspection
    #[arg(long, conflicts_with_all = ["cluster_id", "family", "query"])]
    pub(crate) anchor: Option<String>,
    /// Pairwise evolutionary distance metric (`kimura`, `pdist`, or `lg_gamma4_ml`; defaults to `lg_gamma4_ml` on `--query`)
    #[arg(long)]
    pub(crate) metric: Option<String>,
    /// Phylogenetic tree algorithm (`nj`, `upgma`, or `ml_nni`)
    #[arg(long)]
    pub(crate) algorithm: Option<String>,
    /// Optional outgroup leaf accession, taxon/clade, or `WHERE` expression for fail-closed monophyletic rooting
    #[arg(long)]
    pub(crate) outgroup: Option<String>,
    /// Emit numeric `aBayes` support values instead of `N<id>` internal labels in Newick output (for FigTree/iTOL)
    #[arg(long)]
    pub(crate) newick_support: bool,
    /// Maximum leaves sampled for cross-cluster `--query` phylogeny (`2..=256`, default `64`)
    #[arg(long, default_value_t = 64)]
    pub(crate) max_leaves: u16,
    /// Include 1D co-evolutionary epistasis (`MI` & `MI_APC`) top couplings
    #[arg(long)]
    pub(crate) epistasis: bool,
    /// Evaluate zero-shot epistatic mutational fitness (`Delta E`) for a candidate construct sequence
    #[arg(long)]
    pub(crate) construct_seq: Option<String>,
    /// Evaluate a batch of up to 128 candidate constructs from a FASTA file against the hoisted epistasis table
    #[arg(long)]
    pub(crate) batch_fasta: Option<PathBuf>,
    /// Perform windowed in-silico saturation mutagenesis (`START..END`, 1-based inclusive: construct residues when `--construct-seq` is given, else centroid columns; width <= 64)
    #[arg(long)]
    pub(crate) dms_window: Option<String>,
    /// Emit structured JSON instead of formatted text for vault overview
    #[arg(long)]
    pub(crate) json: bool,
}

/// Wire detail verbosity tier for `pvault audit`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum CliAuditDetail {
    Summary,
    #[default]
    Standard,
    Full,
}

impl From<CliAuditDetail> for pvault_audit::AuditDetailLevel {
    fn from(val: CliAuditDetail) -> Self {
        match val {
            CliAuditDetail::Summary => Self::Summary,
            CliAuditDetail::Standard => Self::Standard,
            CliAuditDetail::Full => Self::Full,
        }
    }
}

#[derive(Args, Debug, Default)]
pub(crate) struct AuditOutputArgs {
    /// Optional output path to write the full JSON construct audit & DMS landscape report
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
    /// Emit structured JSON output
    #[arg(long)]
    pub(crate) json: bool,
    /// Show per-issue Bayesian glass-box evidence terms under probabilistic diagnostics
    #[arg(long)]
    pub(crate) verbose: bool,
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
    /// Optional polymorphic wild-type or de novo reference parent (vault accession, `.p3d` chain accession, local `.pdb`/`.cif` file path with optional `#<chain>`, inline `.pdb`/`.cif`, FASTA, or raw AA sequence)
    #[arg(long, value_name = "ACCESSION_PATH_OR_SEQ")]
    pub(crate) parent: Option<String>,
    /// Optional chain selector when `--parent` is a multi-chain `.pdb`/`.cif` structure
    #[arg(long, value_name = "CHAIN")]
    pub(crate) parent_chain: Option<String>,
    /// Optional candidate construct sequence or inline FASTA (`>chainA\nACDEF...`)
    #[arg(long, allow_hyphen_values = true)]
    pub(crate) construct_seq: Option<String>,
    /// Optional multi-chain FASTA file path or inline FASTA string for construct audit
    #[arg(long)]
    pub(crate) fasta: Option<String>,
    /// Expression compartment intent (`cytosolic`, `secreted`, or `membrane`)
    #[arg(long, value_enum, ignore_case = true, default_value_t = CliCompartmentIntent::Cytosolic)]
    pub(crate) intent: CliCompartmentIntent,
    /// Optional target expression host (`e_coli`, `mammalian`, `insect`, or `yeast`; omitted skips host compatibility & codon optimization)
    #[arg(long, value_enum, ignore_case = true)]
    pub(crate) host: Option<CliExpressionHost>,
    /// Taxonomic paralog pairing strategy for multi-chain constructs (`greedy` [alias: `best`] or `operon`)
    #[arg(long, value_enum, ignore_case = true, default_value_t = CliPairingStrategy::Greedy)]
    pub(crate) pairing: CliPairingStrategy,
    /// Optional FASTA file of up to 128 candidate constructs for hoisted leaderboard ranking
    #[arg(long, conflicts_with_all = ["mutations", "mutations_file"])]
    pub(crate) batch_fasta: Option<PathBuf>,
    /// Optional parent-relative mutation specs (`1..=128`, e.g. `V01=S100R,V02=A42V:K89E,V03=del54-56`; mutually exclusive with `--batch-fasta`)
    #[arg(long, value_delimiter = ',', conflicts_with = "batch_fasta")]
    pub(crate) mutations: Option<Vec<String>>,
    /// Optional newline-delimited file of parent-relative mutation specs (`1..=128`, `#` comments ignored; mutually exclusive with `--batch-fasta`)
    #[arg(long, conflicts_with = "batch_fasta")]
    pub(crate) mutations_file: Option<PathBuf>,
    /// Optional 1-based inclusive span `START..END` (construct residues when `--construct-seq`/`--fasta` is given, else centroid columns; width <= 64) for windowed saturation mutagenesis
    #[arg(long)]
    pub(crate) dms_window: Option<String>,
    /// Baseline 1D APC-MI active-column budget (`2..=64`, default `48`); deep-MSA (`Neff >= 64`) Potts direct-coupling expands `active_columns` up to `256` across both `apc_background_corrected` and `contact3d_gated` modes (with `contact3d_gated` filtering reported pairs to 3D Cα–Cα <= 12.0 Å contacts)
    #[arg(long)]
    pub(crate) max_active_cols: Option<usize>,
    /// Top-K coupled pairs or DMS mutants to report (`1..=64`, default `16`)
    #[arg(long, default_value_t = pvault_audit::ConstructAuditDefaults::TOP_K)]
    pub(crate) top_k: usize,
    /// Opt-in co-evolutionary APC epistasis & 3D/MSA fitness scoring (default `false` for sequence audits, `true` for cluster-only lookups; accepts `--include-epistasis[=true|false]`)
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub(crate) include_epistasis: Option<bool>,
    /// Detail verbosity tier (`summary`, `standard`, or `full`; default `standard`)
    #[arg(long, value_enum, ignore_case = true, default_value_t = CliAuditDetail::Standard)]
    pub(crate) detail: CliAuditDetail,
    /// Include 17-point pH 5.5..=9.5 titration curves (`charge_curve_ph55_95`, default `false` unless `--detail full`; accepts `--include-curves[=true|false]`)
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub(crate) include_curves: Option<bool>,
    /// Coding DNA/RNA input translation policy (`off`, `longest_orf`, or `frame1`; default `off`)
    #[arg(long, value_enum, ignore_case = true, default_value_t = CliDnaInputMode::Off)]
    pub(crate) dna_input_mode: CliDnaInputMode,
    /// Opt-in synthesis-ready synonymous codon optimization, gene-synthesis QC, glass-box edits, and PCR primers
    #[arg(long)]
    pub(crate) emit_dna: bool,
    /// Optional comma-separated restriction enzymes or 4..=12 bp ACGT motifs to avoid when `--emit-dna` is enabled (defaults to BsaI,BsmBI,BbsI,SapI,EcoRI,NdeI,XhoI,BamHI,HindIII)
    #[arg(long, value_delimiter = ',')]
    pub(crate) avoid_enzymes: Option<Vec<String>>,
    /// Optional output path to write a Benchling/`SnapGene`-compatible `GenBank` (`.gb`) file atomically (implies `--emit-dna`)
    #[arg(long)]
    pub(crate) emit_dna_gb: Option<PathBuf>,
    /// Optional output path to write a gene-synthesis order-ready `.csv` file atomically (implies `--emit-dna`)
    #[arg(long)]
    pub(crate) emit_dna_csv: Option<PathBuf>,
    /// Optional observed intact mass in Daltons for opt-in `E30` proteoform matching (`0 B` overhead when omitted)
    #[arg(long = "observed-mass")]
    pub(crate) observed_mass: Option<f64>,
    /// Optional analytical protease for opt-in `E31` LC-MS digest & blind-spot audit (`trypsin`, `lys_c`, `chymotrypsin`, `glu_c`, `asp_n`, `arg_c`, `cn_br`)
    #[arg(long)]
    pub(crate) digest: Option<String>,
    /// Explicitly disable fail-closed `PVVEP08` neural VEP model loading (env: `PVAULT_ALLOW_NO_VEP=1`)
    #[arg(long)]
    pub(crate) allow_no_vep: bool,
    /// Explicitly disable fail-closed `PVTOPO05` neural topology model loading (env: `PVAULT_ALLOW_NO_TOPO=1`)
    #[arg(long)]
    pub(crate) allow_no_topo: bool,
    #[command(flatten)]
    pub(crate) output_opts: AuditOutputArgs,
}

impl InspectArgs {
    pub(crate) fn resolve_scope(&self) -> anyhow::Result<InspectScope<'_>> {
        match (
            self.cluster_id,
            self.family.as_deref(),
            self.query.as_deref(),
        ) {
            (Some(raw), None, None) => {
                let cid =
                    ClusterId::new(raw).ok_or_else(|| anyhow::anyhow!("Invalid cluster_id"))?;
                Ok(InspectScope::SingleCluster(ClusterSelector::ById(cid)))
            }
            (None, Some(fam), None) => {
                Ok(InspectScope::SingleCluster(ClusterSelector::ByFamily(fam)))
            }
            (None, None, Some(q)) => Ok(InspectScope::CrossClusterQuery(q)),
            (None, None, None) => {
                if let Some(w) = self
                    .where_clause
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Ok(InspectScope::UnionClusters(w))
                } else if self.anchor.is_some() {
                    anyhow::bail!(
                        "--anchor requires --where '<EXPR>' for multi-cluster union inspection"
                    );
                } else {
                    Ok(InspectScope::VaultOverview)
                }
            }
            _ => anyhow::bail!("Specify at most one of --cluster-id, --family, or --query"),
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
    /// Lookup enrichment level (`fast`, `exact`, or `motifs`; defaults to `fast` for FASTA/TSV and `exact` for JSON)
    #[arg(long, value_enum, ignore_case = true)]
    pub(crate) enrichment: Option<CliLookupEnrichment>,
}

#[derive(Args, Debug)]
pub(crate) struct QueryArgs {
    /// Declarative query statement (`FROM <vault|structures> [UNION <v2>] [WHERE ...] [GROUP BY cluster] [ORDER BY ...] [LIMIT N] [OFFSET M] [PRECISION QUANTIZED|EXACT] [SELECT ...]`)
    pub(crate) statement: String,
    /// Path(s) to `.pvault` file(s) mapped by filename stem (accepts comma-separated paths or repeated `--vault`)
    #[arg(short, long, value_delimiter = ',')]
    pub(crate) vault: Vec<PathBuf>,
    /// Optional directory to auto-discover `.pvault` and `structures.p3d` datasets
    #[arg(short = 'd', long = "data-dir")]
    pub(crate) data_dir: Option<PathBuf>,
    /// Output format (`json`, `tsv`, `fasta`)
    #[arg(long, value_enum, default_value_t = CliOutputFormat::Json)]
    pub(crate) format: CliOutputFormat,
    /// Stream all matching records without truncation (for `--format json`, `tsv`, or `fasta`; incompatible with explicit `LIMIT`)
    #[arg(long)]
    pub(crate) all: bool,
    /// Include `length_bucket_histogram`, `top_tax_ids`, and `top_superkingdoms` in JSON output
    #[arg(long)]
    pub(crate) histograms: bool,
    /// Print the zero-scan `EXPLAIN` query plan JSON without scanning
    #[arg(long)]
    pub(crate) explain: bool,
    /// Optional output file path (writes atomically via `.tmp_<filename>.<pid>` + `rename`; stdout if omitted)
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub(crate) struct AsrArgs {
    /// Path to the `.pvault` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    #[command(flatten)]
    pub(crate) target: CliClusterTarget,
    /// Optional query sequence for cross-cluster query-anchored phylogeny & LG+Γ4 ASR
    #[arg(short, long)]
    pub(crate) query: Option<String>,
    /// Optional SQL-style 4-tier `WHERE` expression to scope members (or define a multi-cluster union when `--cluster-id`/`--family`/`--query` are omitted)
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Optional explicit anchor `cluster_id` or family name for multi-cluster union `--where` ASR/phylogeny
    #[arg(long)]
    pub(crate) anchor: Option<String>,
    /// Optional internal or leaf `TreeNodeId` (defaults to the root node)
    #[arg(long)]
    pub(crate) node: Option<u16>,
    /// Substitution rate model (`lg`, `wag`, or `jukes-cantor`)
    #[arg(long, default_value = "lg")]
    pub(crate) model: String,
    /// Phylogenetic tree algorithm (`nj`, `upgma`, or `ml_nni`)
    #[arg(long, default_value = "nj")]
    pub(crate) algorithm: String,
    /// Optional outgroup leaf accession, taxon/clade, or `WHERE` expression for fail-closed monophyletic rooting
    #[arg(long)]
    pub(crate) outgroup: Option<String>,
    /// Pairwise evolutionary distance metric (`kimura`, `pdist`, or `lg_gamma4_ml`; defaults to `kimura` for single-cluster and `lg_gamma4_ml` for `--query`)
    #[arg(long)]
    pub(crate) metric: Option<String>,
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
    /// Optional SQL-style 4-tier `WHERE` expression to filter cluster members (or define a multi-cluster union when `--cluster-id`/`--family`/`--query` are omitted)
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Optional explicit anchor `cluster_id` or family name for multi-cluster union `--where` MSA export
    #[arg(long)]
    pub(crate) anchor: Option<String>,
    /// Optional reference column window `START..END` (0-based, end-exclusive) or `START:LEN`
    #[arg(long)]
    pub(crate) cols: Option<String>,
    /// Maximum total sequences to export (including >query / centroid anchor row)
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
    /// Minimum query-frame % sequence identity (`0..=100`; requires `--query`)
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub(crate) min_query_pct_id: Option<u8>,
    /// Minimum query-frame % coverage (`0..=100`; requires `--query`)
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub(crate) min_query_cov: Option<u8>,
}

#[derive(Args, Copy, Clone, Debug)]
pub(crate) struct SearchScoringArgs {
    /// Disable local sliding-window (`W=20`) amino acid compositional bias correction
    #[arg(long)]
    pub(crate) no_comp_bias: bool,
    /// Homolog search pass mode (`fast`, `adaptive`, `two_pass`, or `three_pass`; defaults to `two_pass`)
    #[arg(long, value_enum, conflicts_with_all = ["two_pass", "single_pass"])]
    pub(crate) pass_mode: Option<CliPassMode>,
    /// Enable two-pass profile-guided (PSSM) remote homolog expansion (default)
    #[arg(long, conflicts_with_all = ["pass_mode", "single_pass"])]
    pub(crate) two_pass: bool,
    /// Restrict search to fast Pass-1 Syncmer + BLOSUM62 SW without Pass-2 PSSM expansion
    #[arg(long, conflicts_with_all = ["pass_mode", "two_pass"])]
    pub(crate) single_pass: bool,
}

impl SearchScoringArgs {
    pub(crate) fn resolve_pass_mode(self) -> HomologSearchPassMode {
        if let Some(pm) = self.pass_mode {
            pm.into()
        } else if self.single_pass {
            HomologSearchPassMode::SinglePassFast
        } else {
            HomologSearchPassMode::TwoPassForced
        }
    }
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
    /// Maximum Karlin-Altschul E-value cutoff (defaults to Foldseek `E <= 10.0 || (E <= 100.0 && TM >= 0.50)` for `--chain-3d`; pass an explicit value to override strictly)
    #[arg(long, visible_alias = "max-e-value")]
    pub(crate) max_eval: Option<f64>,
    #[command(flatten)]
    pub(crate) scoring: SearchScoringArgs,
    /// Optional SQL-style 4-tier `WHERE` pre-filter expression (e.g. `"tax_id = 9606 AND plddt >= 80 AND b_factor <= 30.0"`)
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Collapse redundant `--chain-3d` hits per `(protein, modality)` keeping at most 1 best experimental PDB and 1 best predicted model per canonical protein
    #[arg(long)]
    pub(crate) dedup_by_protein: bool,
    /// Optional chain selector when `--chain-3d` is a multi-chain `.pdb`/`.cif` file or inline structure
    #[arg(long, value_name = "CHAIN")]
    pub(crate) chain: Option<String>,
    /// Maximum homologous clusters or 3Di chains returned (`1..=256`)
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
#[group(required = true, multiple = false)]
pub(crate) struct CliMeasure3dTarget {
    /// Ordinal 0-based `SeqId`
    #[arg(short, long)]
    pub(crate) seq_id: Option<u32>,
    /// Accession or domain slice (e.g. `P0A6F5`, `CH60_ECOLI`, or `CH60_ECOLI/19-524`)
    #[arg(short, long)]
    pub(crate) accession: Option<String>,
}

#[derive(Args, Debug)]
pub(crate) struct Measure3dArgs {
    /// Path to the `.pvault` or standalone `.p3d` file
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    #[command(flatten)]
    pub(crate) target: CliMeasure3dTarget,
    /// Comma-separated 1-based residue contact pairs `r1:r2` (e.g. `2:10,5:32`)
    #[arg(short, long, default_value = "")]
    pub(crate) pairs: String,
    /// Single-structure 3D geometric constellation / catalytic triad evaluation (e.g. `"S-H:2.5..5.5, H-D:2.5..5.0"`; for vault-wide screening use `pvault query "FROM ... WHERE triad = '...'"`)
    #[arg(long, visible_alias = "triad")]
    pub(crate) constellation: Option<String>,
    /// Partner chain for inter-chain heavy-atom contact scanning (e.g. `"B"`, `"5GAF_i"`, or `"*"` for all `BioAssembly` 1 partners)
    #[arg(long)]
    pub(crate) partner: Option<String>,
    /// Inter-chain heavy-atom contact cutoff in Angstroms (`0.5..=12.0`, default `4.5`)
    #[arg(long = "interface-cutoff", visible_alias = "interface-cutoff-a")]
    pub(crate) interface_cutoff_a: Option<f32>,
    /// Emit structured JSON output
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct ColabfoldArgs {
    /// Path(s) to `.pvault` file(s) (accepts comma-separated paths or primary + `--env-vault`)
    #[arg(short, long, value_delimiter = ',', required = true)]
    pub(crate) vault: Vec<PathBuf>,
    /// Optional auxiliary environmental `.pvault` database (e.g. `colabfold_envdb_2023.pvault`)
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
    #[arg(long, default_value = "32768")]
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
    /// Explicitly disable fail-closed `PVVEP08` neural VEP model loading (env: `PVAULT_ALLOW_NO_VEP=1`)
    #[arg(long)]
    pub(crate) allow_no_vep: bool,
    /// Explicitly disable fail-closed `PVTOPO05` neural topology model loading (env: `PVAULT_ALLOW_NO_TOPO=1`)
    #[arg(long)]
    pub(crate) allow_no_topo: bool,
}

#[derive(Args, Debug)]
pub(crate) struct Train3diArgs {
    /// Training `.p3d` structure vault path (e.g. `structures.p3d`)
    #[arg(long)]
    pub(crate) p3d: PathBuf,
    /// Optional path(s) to Pfam `.pvault` file(s) (accepts comma-separated paths or repeated `--vault`)
    #[arg(short, long, value_delimiter = ',')]
    pub(crate) vault: Vec<PathBuf>,
    /// Optional `Pfam-A.clans.tsv.gz` path for cross-family clan homology pairing
    #[arg(long)]
    pub(crate) clans_tsv: Option<PathBuf>,
    /// Optional CATH v4.3.0 `cath-domain-list-v4_3_0.txt` path for remote cross-S35 H-superfamily training & held-out CATH validation
    #[arg(long)]
    pub(crate) cath_list: Option<PathBuf>,
    /// Optional CATH v4.3.0 `cath-domain-boundaries-seqreschopping-v4_3_0.txt` path (required when `--cath-list` is set)
    #[arg(long)]
    pub(crate) cath_boundaries: Option<PathBuf>,
    /// Percentage (`0..=50`, default `10`) of multi-S35 CATH H-superfamilies reserved for held-out validation
    #[arg(long, default_value_t = 10)]
    pub(crate) cath_val_pct: u8,
    /// Minimum chain mean `pLDDT` (`0..=100`) for predicted training structure selection
    #[arg(long, default_value_t = 80)]
    pub(crate) min_plddt: u8,
    /// Maximum stratified homologous domain pairs to sample
    #[arg(long, default_value_t = 40_000)]
    pub(crate) max_domain_pairs: usize,
    /// Number of parallel deterministic RNG seeds (`1..=32`) for VQ-VAE training
    #[arg(long, default_value_t = 12)]
    pub(crate) seeds: usize,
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

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliDmsMode {
    #[value(name = "standalone")]
    Standalone,
    #[value(name = "vault")]
    Vault,
}

impl From<CliDmsMode> for pvault_query::dms_scoring::DmsScoringMode {
    fn from(m: CliDmsMode) -> Self {
        match m {
            CliDmsMode::Standalone => Self::Standalone,
            CliDmsMode::Vault => Self::Vault,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliDmsTrack {
    #[value(name = "dms-subs", alias = "dms_subs")]
    DmsSubs,
    #[value(name = "dms-indels", alias = "dms_indels")]
    DmsIndels,
    #[value(name = "clinical-subs", alias = "clinical_subs")]
    ClinicalSubs,
    #[value(name = "clinical-indels", alias = "clinical_indels")]
    ClinicalIndels,
}

impl From<CliDmsTrack> for pvault_query::dms_scoring::DmsTrackKind {
    fn from(t: CliDmsTrack) -> Self {
        match t {
            CliDmsTrack::DmsSubs => Self::DmsSubstitutions,
            CliDmsTrack::DmsIndels => Self::DmsIndels,
            CliDmsTrack::ClinicalSubs => Self::ClinicalSubstitutions,
            CliDmsTrack::ClinicalIndels => Self::ClinicalIndels,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliPdbSourcePolicy {
    #[default]
    #[value(name = "auto")]
    Auto,
    #[value(name = "predicted")]
    Predicted,
    #[value(name = "experimental")]
    Experimental,
}

impl From<CliPdbSourcePolicy> for pvault_query::dms_scoring::PdbSourcePolicy {
    fn from(p: CliPdbSourcePolicy) -> Self {
        match p {
            CliPdbSourcePolicy::Auto => Self::Auto,
            CliPdbSourcePolicy::Predicted => Self::Predicted,
            CliPdbSourcePolicy::Experimental => Self::Experimental,
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct ScoreDmsArgs {
    /// Evaluation mode (`standalone` = external `.a2m` + `.pdb`, `vault` = live `.pvault` + `.p3d`)
    #[arg(long, value_enum)]
    pub(crate) mode: CliDmsMode,
    /// Benchmark track (`dms-subs`, `dms-indels`, `clinical-subs`, or `clinical-indels`)
    #[arg(long, value_enum)]
    pub(crate) track: CliDmsTrack,
    /// Path to the `ProteinGym` reference manifest CSV (`DMS_substitutions.csv`, etc.)
    #[arg(long)]
    pub(crate) reference: PathBuf,
    /// Directory containing per-assay input CSV files
    #[arg(long)]
    pub(crate) assays_dir: PathBuf,
    /// Output directory where `<DMS_id>.csv` score files will be written
    #[arg(long)]
    pub(crate) out_dir: PathBuf,
    /// Directory containing `.a2m` / `.a3m` MSA files (required for `--mode standalone`)
    #[arg(long)]
    pub(crate) msa_dir: Option<PathBuf>,
    /// Optional directory containing standalone `.pdb` / `.cif` files (for `--mode standalone`)
    #[arg(long)]
    pub(crate) pdb_dir: Option<PathBuf>,
    /// B-factor interpretation policy for standalone `.pdb` files (`auto`, `predicted`, `experimental`)
    #[arg(long, value_enum, default_value_t = CliPdbSourcePolicy::Auto)]
    pub(crate) pdb_source: CliPdbSourcePolicy,
    /// Primary `.pvault` path (e.g. `uniref30_2601.pvault`, for `--mode vault`)
    #[arg(long)]
    pub(crate) vault: Option<PathBuf>,
    /// Optional secondary reviewed `.pvault` fallback (e.g. `sprot2503.pvault`)
    #[arg(long)]
    pub(crate) sprot_vault: Option<PathBuf>,
    /// Optional domain-family `.pvault` fallback (e.g. `pfam_a.pvault`)
    #[arg(long)]
    pub(crate) pfam_vault: Option<PathBuf>,
    /// Optional auxiliary environmental `.pvault` for shallow-MSA federation
    #[arg(long)]
    pub(crate) env_vault: Option<PathBuf>,
    /// Optional `.p3d` structure vault override (for `--mode vault` only; forbidden in `--mode standalone`)
    #[arg(long = "p3d-vault")]
    pub(crate) p3d_override: Option<PathBuf>,
    /// Force `MSA_ONLY` regime when `PVVEP08` is active (opens zero 3D structure files)
    #[arg(long = "msa-only")]
    pub(crate) msa_only: bool,
    /// Force `STRUCT_3D_ONLY` regime when `PVVEP08` is active (opens zero MSA vaults or `.a2m` files)
    #[arg(long = "3d-only", default_value_t = false)]
    pub(crate) struct_3d_only: bool,
    /// Output column name for the model score
    #[arg(long, default_value = "pvault_score")]
    pub(crate) score_column: String,
    /// Optional maximum number of assays to score (for smoke testing)
    #[arg(long)]
    pub(crate) limit: Option<usize>,
    /// Optional single `DMS_id` filter
    #[arg(long)]
    pub(crate) dms_id: Option<String>,
    /// Emit structured JSON summary
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliTopoMsaMode {
    #[value(name = "primary-cluster")]
    PrimaryCluster,
    #[default]
    #[value(name = "pooled-pass1")]
    PooledPass1,
}

impl From<CliTopoMsaMode> for pvault_topo_train::types::MsaExtractMode {
    fn from(m: CliTopoMsaMode) -> Self {
        match m {
            CliTopoMsaMode::PrimaryCluster => Self::PrimaryCluster,
            CliTopoMsaMode::PooledPass1 => Self::PooledPass1,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliTopoShardFormat {
    /// Legacy `PVTSHD01` binary shard (`version = 1`, `6` 3D feature channels)
    #[value(name = "v1")]
    V1,
    /// Legacy `PVTSHD02` binary shard (`version = 2`, `10` 3D feature channels with 3D membrane-slab geometry)
    #[value(name = "v2")]
    V2,
    /// Legacy `PVTSHD03` (`RM-194` v4) binary shard (`version = 3`, `6` non-slab 3D channels, `lineage_tax6`, `state_3di_plus1`)
    #[value(name = "v3")]
    V3,
    /// Current `PVTSHD04` (`RM-197` v5) binary shard (`version = 4`, `6` non-slab 3D channels, `loc10_mask`, `mem_assoc4_mask`, `v5_supervision_flags`)
    #[default]
    #[value(name = "v4")]
    V4,
}

impl From<CliTopoShardFormat> for pvault_topo_train::types::PvtshdFormatVersion {
    fn from(f: CliTopoShardFormat) -> Self {
        match f {
            CliTopoShardFormat::V1 => Self::V1,
            CliTopoShardFormat::V2 => Self::V2,
            CliTopoShardFormat::V3 => Self::V3,
            CliTopoShardFormat::V4 => Self::V4,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliTopoEvidencePolicy {
    /// Strict `RM-194` v4: admits ONLY `ECO:0000269`, `ECO:0000305`, `GoldMemProtMd`, and reviewed `SilverLipoboxMotif`/`SilverTatSprot`
    #[default]
    #[value(name = "strict-v4")]
    StrictV4,
    /// Legacy v1/v2 admission (permits `ECO:0000250` / unannotated `SilverNonRule`)
    #[value(name = "legacy-v2")]
    LegacyV2,
}

impl From<CliTopoEvidencePolicy> for pvault_topo_train::types::EvidenceAdmissionPolicy {
    fn from(p: CliTopoEvidencePolicy) -> Self {
        match p {
            CliTopoEvidencePolicy::StrictV4 => Self::StrictV4,
            CliTopoEvidencePolicy::LegacyV2 => Self::LegacyV2,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliTopoSilverSlabPolicy {
    /// Strictly disabled for BOTH `AFDB` and `PDB100` (`0` `SilverSlab3d` records)
    #[default]
    #[value(name = "disabled")]
    Disabled,
    /// Legacy `V1`/`V2` `RM-177` 3D membrane-slab supervision
    #[value(name = "enabled-legacy")]
    EnabledLegacy,
    /// Commercial-clean `RM-197` v5 policy: `0` AFDB slabs; admits `CC0-1.0` experimental `PDB100` `BetaOMP` barrels only
    #[value(name = "pdb-beta-omp-only")]
    PdbBetaOmpOnly,
}

impl From<CliTopoSilverSlabPolicy> for pvault_topo_train::types::SilverSlabPolicy {
    fn from(p: CliTopoSilverSlabPolicy) -> Self {
        match p {
            CliTopoSilverSlabPolicy::Disabled => Self::Disabled,
            CliTopoSilverSlabPolicy::EnabledLegacy => Self::EnabledLegacy,
            CliTopoSilverSlabPolicy::PdbBetaOmpOnly => Self::PdbBetaOmpOnly,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliTopoCvMode {
    /// Exact symmetric non-SEG pairwise `<30%`-ID SW + cluster/hash connected-component CV (`PVTSHD03` default)
    #[default]
    #[value(name = "pairwise-sw")]
    PairwiseSw,
    /// Legacy cluster/hash-only connected-component CV (skips pairwise SW edges)
    #[value(name = "cluster-only")]
    ClusterOnly,
}

#[derive(Args, Debug)]
pub(crate) struct ExtractTopoTrainArgs {
    /// Primary `<30%`-ID `UniRef30` `.pvault` path (for cluster grouping & MSA profile extraction)
    #[arg(long)]
    pub(crate) u30_vault: PathBuf,
    /// Reviewed Swiss-Prot `.pvault` path (for exact precursor sequences & fallback clustering)
    #[arg(long)]
    pub(crate) sprot_vault: PathBuf,
    /// Structural `.p3d` vault path (for full-length AFDB 3D features & `State3Di-v2` targets)
    #[arg(long)]
    pub(crate) p3d: PathBuf,
    /// NCBI Taxonomy `.pvtax` side-table path (for 6-bucket `LineageTax6` & superkingdom resolution)
    #[arg(long)]
    pub(crate) tax: PathBuf,
    /// `UniProtKB` sorting & transmembrane metadata TSV (`Entry`, `Signal peptide`, `Transmembrane`, etc.)
    #[arg(long)]
    pub(crate) sorting_tm_tsv: PathBuf,
    /// Repeatable supplemental `UniProtKB` sorting/TM/outer-membrane TSV(s) merged after `--sorting-tm-tsv`
    #[arg(long)]
    pub(crate) supplement_sorting_tsv: Vec<PathBuf>,
    /// Swiss-Prot `PE=1` soluble negatives TSV (`Entry`, `Subcellular location [CC]`, `Keywords`)
    #[arg(long)]
    pub(crate) soluble_pe1_tsv: PathBuf,
    /// Repeatable supplemental `PE=1` soluble hard-negative globular TSV(s)
    #[arg(long)]
    pub(crate) extra_soluble_tsv: Vec<PathBuf>,
    /// Repeatable commercial-clean `MemProtMD` (`CC-BY-4.0`) bilayer span TSV(s)
    #[arg(long)]
    pub(crate) memprotmd_tsv: Vec<PathBuf>,
    /// Repeatable commercial-clean `CC0-1.0` wwPDB covalent `NAG` orientation anchor TSV(s)
    #[arg(long)]
    pub(crate) nag_anchors_tsv: Vec<PathBuf>,
    /// Repeatable commercial-clean `CC-BY-4.0` `UniProtKB ECO:0000269` `LOC10` + `MemAssoc4` TSV(s)
    #[arg(long)]
    pub(crate) loc10_tsv: Vec<PathBuf>,
    /// Optional `Pfam-A` `.pvault` path (with `PVDOM23` `.pdom` sidecar) for cytosolic solenoid hard-negative mining
    #[arg(long)]
    pub(crate) pfam_vault: Option<PathBuf>,
    /// Optional `Pfam-A.clans.tsv.gz` path supplementing solenoid Pfam clan matching
    #[arg(long)]
    pub(crate) pfam_clans: Option<PathBuf>,
    /// Repeatable `UniProt` TSV file(s) whose accessions, sequences, and `<30%`-ID clusters are strictly quarantined
    #[arg(long)]
    pub(crate) exclude_tsv: Vec<PathBuf>,
    /// Repeatable FASTA / 3-line FASTA file(s) whose accessions, sequences, and `<30%`-ID clusters are strictly quarantined
    #[arg(long)]
    pub(crate) exclude_fasta: Vec<PathBuf>,
    /// Output directory where 64B-aligned `PVTSHD04` (or legacy `PVTSHD01`..=`PVTSHD03`) binary shards and `manifest.json` are written atomically
    #[arg(long)]
    pub(crate) out_dir: PathBuf,
    /// Optional Markdown output path for the quarantined 3-bias 3D membrane-slab sanity audit report
    #[arg(long)]
    pub(crate) bias_audit_report: Option<PathBuf>,
    /// MSA extraction mode (`pooled-pass1` = primary cluster when Neff>=100 else `Pass1Only` syncmer pooling; `primary-cluster` = cluster-only)
    #[arg(long, value_enum, default_value_t = CliTopoMsaMode::PooledPass1)]
    pub(crate) msa_mode: CliTopoMsaMode,
    /// Binary shard format version (`v4` = `PVTSHD04` 6-ch + `LOC10`/`MemAssoc4` [default]; `v3` = `PVTSHD03`; `v2` = `PVTSHD02`; `v1` = `PVTSHD01`)
    #[arg(long, value_enum, default_value_t = CliTopoShardFormat::V4)]
    pub(crate) shard_format: CliTopoShardFormat,
    /// Evidence admission policy (`strict-v4` = `ECO:269/305` + `MemProtMD` + reviewed motifs [default]; `legacy-v2`)
    #[arg(long, value_enum, default_value_t = CliTopoEvidencePolicy::StrictV4)]
    pub(crate) evidence_policy: CliTopoEvidencePolicy,
    /// `RM-177` 3D membrane-slab supervision policy (`disabled` [default]; `enabled-legacy`)
    #[arg(long, value_enum, default_value_t = CliTopoSilverSlabPolicy::Disabled)]
    pub(crate) silver_slab_policy: CliTopoSilverSlabPolicy,
    /// 5-fold CV partitioning mode (`pairwise-sw` = exact pairwise `<30%`-ID SW + cluster/hash [default]; `cluster-only`)
    #[arg(long, value_enum, default_value_t = CliTopoCvMode::PairwiseSw)]
    pub(crate) cv_mode: CliTopoCvMode,
    /// Scan commercial-clean `AFDB` + `wwPDB` chains in `--p3d` not covered by TSVs for `BetaOmp` `SilverSlab3d` examples (requires `--silver-slab-policy enabled-legacy`)
    #[arg(long)]
    pub(crate) scan_p3d_beta_omp: bool,
    /// Minimum precursor sequence length (`>= 1`, default `20`)
    #[arg(long, default_value_t = 20)]
    pub(crate) min_seq_len: u16,
    /// Maximum precursor sequence length (`<= 4096`, default `4096`)
    #[arg(long, default_value_t = 4_096)]
    pub(crate) max_seq_len: u16,
    /// Maximum uncompressed size in MiB per flushed `PVTSHD` shard (default `256`)
    #[arg(long, default_value_t = 256)]
    pub(crate) max_shard_mb: u64,
    /// Minimum dimensionless 3D membrane-slab orientation score to admit an `AlphaTM` `SilverSlab3d` label (default `12.0`)
    #[arg(long, default_value_t = 12.0)]
    pub(crate) min_alpha_slab_score: f32,
    /// Minimum dimensionless 3D membrane-slab orientation score to admit a `BetaOMP` `SilverSlab3d` label (default `18.0`)
    #[arg(long, default_value_t = 18.0)]
    pub(crate) min_beta_slab_score: f32,
    /// Minimum mean AFDB `pLDDT` (`0..=100`) to admit an `AFDB` `SilverSlab3d` label (default `70`)
    #[arg(long, default_value_t = 70)]
    pub(crate) min_afdb_slab_plddt: u8,
    /// Emit structured JSON manifest summary to stdout
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum VepShardFormatArg {
    /// Legacy 22-section `PVVSHD01` binary shard format (default)
    #[default]
    V1,
    /// Multimodal 33-section `PVVSHD02` binary shard format
    V2,
    /// Multimodal 35-section `PVVSHD03` binary shard format (`+2` WT-free LOO GEMME `f16` sections)
    V3,
    /// Multimodal 44-section `PVVSHD04` binary shard format (`EvoTowerV4` 5-shell + Boltzmann-LOO + TKF91 + `GaussDCA` + GNM + Phys-ddG)
    V4,
}

impl From<VepShardFormatArg> for pvault_vep_train::types::VepShardFormatVersion {
    fn from(arg: VepShardFormatArg) -> Self {
        match arg {
            VepShardFormatArg::V1 => Self::V1,
            VepShardFormatArg::V2 => Self::V2,
            VepShardFormatArg::V3 => Self::V3,
            VepShardFormatArg::V4 => Self::V4,
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct ExtractVepTrainArgs {
    /// Structural `.p3d` vault path (`pdb100` + `afdb_swissprot` coordinates, `BioAssembly` 1, `BioLiP2`)
    #[arg(long)]
    pub(crate) p3d: PathBuf,
    /// Primary `<30%`-ID `UniRef30` `.pvault` path (clustering, MSA shells, coevolution, MSA-only stratum)
    #[arg(long)]
    pub(crate) u30_vault: PathBuf,
    /// Reviewed Swiss-Prot `.pvault` path (fallback clustering & sequence decoding)
    #[arg(long)]
    pub(crate) sprot_vault: PathBuf,
    /// NCBI Taxonomy `.pvtax` side-table path (clade-balanced targets & cross-kingdom conservation)
    #[arg(long)]
    pub(crate) tax: PathBuf,
    /// Optional `Pfam-A` `.pvault` path (1:N Pfam domain CV grouping & low-Neff MSA fallback)
    #[arg(long)]
    pub(crate) pfam_vault: Option<PathBuf>,
    /// Optional companion `pfam_a.pdom` domain architecture sidecar path (verified against `--pfam-vault`)
    #[arg(long)]
    pub(crate) pfam_pdom: Option<PathBuf>,
    /// Optional 5-column `Pfam-A.clans.tsv.gz` path mapping `PFxxxxx -> CLxxxx` clans for CV closure
    #[arg(long)]
    pub(crate) pfam_clans: Option<PathBuf>,
    /// Optional `CATH v4.3.0` directory (`cath-domain-list-v4_3_0.txt` + `cath-domain-boundaries-seqreschopping-v4_3_0.txt`)
    #[arg(long)]
    pub(crate) cath_dir: Option<PathBuf>,
    /// Optional `uniprot_sprot.dat.gz` path for reviewed `FT ACT_SITE` / `FT BINDING` auxiliary masks
    #[arg(long)]
    pub(crate) sprot_dat: Option<PathBuf>,
    /// Optional `PVTOPO01` v2 binary weights file for 13-state orientation posterior targets
    #[arg(long)]
    pub(crate) pvtopo_weights: Option<PathBuf>,
    /// Output directory where generation-scoped 64B-aligned `PVVSHD01` shards and `manifest.json` are committed atomically
    #[arg(long)]
    pub(crate) out_dir: PathBuf,
    /// Target `pdb100` experimental cluster count (default `25000`)
    #[arg(long, default_value_t = 25_000)]
    pub(crate) target_pdb_clusters: usize,
    /// Target non-overlapping `afdb_swissprot` cluster count (default `68000`)
    #[arg(long, default_value_t = 68_000)]
    pub(crate) target_afdb_clusters: usize,
    /// Target viral/disordered/long `msa_only` cluster count (default `22000`)
    #[arg(long, default_value_t = 22_000)]
    pub(crate) target_msa_only_clusters: usize,
    /// Optional total cluster limit proportionally scaling all 3 strata (e.g. `--limit 1000` for smoke tests)
    #[arg(long)]
    pub(crate) limit: Option<usize>,
    /// Minimum sequence length (`32..=2048`, default `32`)
    #[arg(long, default_value_t = 32)]
    pub(crate) min_seq_len: u16,
    /// Maximum sequence length (`32..=2048`, default `2048`)
    #[arg(long, default_value_t = 2_048)]
    pub(crate) max_seq_len: u16,
    /// Maximum experimental PDB resolution in hundredths of an Angstrom (default `350` = `3.50 A`)
    #[arg(long, default_value_t = 350)]
    pub(crate) max_pdb_res_hundredths: u16,
    /// Minimum AFDB mean pLDDT (`0..=100`, default `70`)
    #[arg(long, default_value_t = 70)]
    pub(crate) min_afdb_plddt: u8,
    /// Maximum percentage of corpus clusters linked by a single Pfam clan/family or CATH H-superfamily before hub-capping (default `2`)
    #[arg(long, default_value_t = 2)]
    pub(crate) max_hub_pct: usize,
    /// Maximum uncompressed size in MiB per flushed `PVVSHD01` shard (default `512`)
    #[arg(long, default_value_t = 512)]
    pub(crate) max_shard_mb: u64,
    /// Worker thread count for bounded Rayon feature extraction waves (default `6`)
    #[arg(long, default_value_t = 6)]
    pub(crate) threads: usize,
    /// Binary shard wire format (`v1` = `PVVSHD01`, `v2` = `PVVSHD02`, `v3` = `PVVSHD03`, `v4` = `PVVSHD04`; default `v1`)
    #[arg(long, alias = "shard-format", value_enum, default_value_t = VepShardFormatArg::V1)]
    pub(crate) format: VepShardFormatArg,
    /// Emit structured JSON manifest summary to stdout
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct ExtractVepTargetsArgs {
    /// Tab-separated targets list (`accession\tseq\tp3d_hint\tuniprot_ac\ttax_id`)
    #[arg(long)]
    pub(crate) targets_tsv: PathBuf,
    /// Structural `.p3d` vault path (`structures.p3d`)
    #[arg(long)]
    pub(crate) p3d: PathBuf,
    /// Primary `UniRef30` `.pvault` path (MSA shells, coevolution, deep targets)
    #[arg(long)]
    pub(crate) u30_vault: PathBuf,
    /// Reviewed Swiss-Prot `.pvault` path (provenance cluster lookup)
    #[arg(long)]
    pub(crate) sprot_vault: PathBuf,
    /// NCBI Taxonomy `.pvtax` side-table path
    #[arg(long)]
    pub(crate) tax: PathBuf,
    /// Optional `Pfam-A` `.pvault` path (low-Neff MSA fallback)
    #[arg(long)]
    pub(crate) pfam_vault: Option<PathBuf>,
    /// Output directory where 64B-aligned `PVVSHD01` shards, `manifest.json`, and `targets_report.json` are committed
    #[arg(long)]
    pub(crate) out_dir: PathBuf,
    /// Maximum uncompressed size in MiB per flushed `PVVSHD01` shard (default `512`)
    #[arg(long, default_value_t = 512)]
    pub(crate) max_shard_mb: u64,
    /// Worker thread count for parallel feature extraction (default `6`)
    #[arg(long, default_value_t = 6)]
    pub(crate) threads: usize,
    /// Binary shard wire format (`v1` = `PVVSHD01`, `v2` = `PVVSHD02`, `v3` = `PVVSHD03`, `v4` = `PVVSHD04`; default `v1`)
    #[arg(long, alias = "shard-format", value_enum, default_value_t = VepShardFormatArg::V1)]
    pub(crate) format: VepShardFormatArg,
    /// Emit structured JSON resolution report to stdout
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args, Debug)]
pub(crate) struct ExtractGemme34SidecarArgs {
    /// Directory containing parent `PVVSHD04` `*.pvvshd` shards
    #[arg(long)]
    pub(crate) shards_dir: PathBuf,
    /// Output directory where `<shard_stem>.gemme34` (`PVG34S01`) sidecars are written atomically
    #[arg(long)]
    pub(crate) out_dir: PathBuf,
    /// Primary `UniRef30` `.pvault` path (`data/uniref30_2601.pvault`)
    #[arg(long, alias = "u30-vault")]
    pub(crate) uniref30_vault: PathBuf,
    /// Optional explicit `UniRef30` `.p3djoin` path (defaults to `<uniref30-vault>.p3djoin`)
    #[arg(long, alias = "u30-p3djoin")]
    pub(crate) uniref30_p3djoin: Option<PathBuf>,
    /// `Pfam-A` `.pvault` path (`data/pfam_a.pvault`)
    #[arg(long)]
    pub(crate) pfam_vault: PathBuf,
    /// Optional explicit `Pfam-A` `.p3djoin` path (defaults to `<pfam-vault>.p3djoin`)
    #[arg(long)]
    pub(crate) pfam_p3djoin: Option<PathBuf>,
    /// Optional explicit `Pfam-A` `.pdom` domain architecture sidecar path (verified against `--pfam-vault`)
    #[arg(long)]
    pub(crate) pfam_pdom: Option<PathBuf>,
    /// Structural `.p3d` vault path (`data/structures.p3d`)
    #[arg(long)]
    pub(crate) p3d_vault: PathBuf,
    /// Optional repeatable shard filename filter (e.g., `--shard shard_000.pvvshd`)
    #[arg(long = "shard")]
    pub(crate) shard_filter: Vec<String>,
    /// Optional targets TSV (`accession\tseq\tp3d_hint\tuniprot_ac\ttax_id`) for `extract-vep-targets` shards
    #[arg(long)]
    pub(crate) targets_tsv: Option<PathBuf>,
    /// Additionally assert bit-exact `recon_ind34_f16 == shard_sec34_f16` (for post-Wave-C shards)
    #[arg(long)]
    pub(crate) verify_against_shard_sec34: bool,
    /// Skip shards whose `<out-dir>/<shard_stem>.gemme34` already exists and passes CRC-32C validation
    #[arg(long)]
    pub(crate) skip_existing: bool,
    /// Worker thread count for parallel per-record reconstruction (default `8`)
    #[arg(long, default_value_t = 8)]
    pub(crate) threads: usize,
    /// Emit structured JSON verification report to stdout
    #[arg(long)]
    pub(crate) json: bool,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliScoreVariantsFormat {
    #[default]
    Table = 1,
    Json = 2,
    Csv = 3,
}

#[derive(Args, Debug)]
#[group(required = true, multiple = false)]
pub(crate) struct CliScoreVariantsTarget {
    /// Vault or `.p3d` target protein accession (e.g. `P04637` or `1QYS_A`)
    #[arg(long)]
    pub(crate) accession: Option<String>,
    /// Raw target amino-acid sequence
    #[arg(long)]
    pub(crate) seq: Option<String>,
    /// Path to a single-record target FASTA file
    #[arg(long)]
    pub(crate) fasta: Option<PathBuf>,
    /// Path to a local `.pdb` or `.cif` target 3D structure file
    #[arg(long)]
    pub(crate) pdb: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub(crate) struct ScoreVariantsArgs {
    #[command(flatten)]
    pub(crate) target: CliScoreVariantsTarget,
    /// Optional chain selector when `--pdb` points to a multi-chain structure
    #[arg(long)]
    pub(crate) pdb_chain: Option<String>,
    /// Variant list path (`.csv`, `.tsv`, `.json`, HGVS-annotated `.vcf`, or newline text) or inline comma/semicolon-separated specs (`A45V,A45V:K112E,del54-56,ins54_GG,Q150*`)
    #[arg(long)]
    pub(crate) variants: String,
    /// Optional primary `.pvault` database path for MSA homolog retrieval
    #[arg(long)]
    pub(crate) vault: Option<PathBuf>,
    /// Optional structural `.p3d` vault path
    #[arg(long)]
    pub(crate) p3d: Option<PathBuf>,
    /// Optional explicit `PVVEP08` neural model weights path
    #[arg(long)]
    pub(crate) vep_model: Option<PathBuf>,
    /// Output format (`table`, `json`, or `csv`; default `table`)
    #[arg(long, value_enum, default_value_t = CliScoreVariantsFormat::Table)]
    pub(crate) format: CliScoreVariantsFormat,
    /// Optional compartment intent (`cytosolic`, `secreted`, `membrane`, `nuclear`)
    #[arg(long, value_enum, default_value_t = CliCompartmentIntent::Cytosolic)]
    pub(crate) intent: CliCompartmentIntent,
    /// Optional expression host (`e-coli`, `mammalian`, `insect`, `yeast`)
    #[arg(long, value_enum)]
    pub(crate) host: Option<CliExpressionHost>,
    /// Optional file path to write formatted output instead of stdout
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliOptimizeFormat {
    #[default]
    Table = 1,
    Json = 2,
    Fasta = 3,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliOptimizeStrategy {
    #[value(name = "beam")]
    Beam = 1,
    #[value(name = "mcmc")]
    Mcmc = 2,
    #[default]
    #[value(name = "beam-then-mcmc", alias = "beam_then_mcmc")]
    BeamThenMcmc = 3,
}

impl From<CliOptimizeStrategy> for pvault_audit::vep_optimize::OptimizeStrategyKind {
    fn from(s: CliOptimizeStrategy) -> Self {
        match s {
            CliOptimizeStrategy::Beam => Self::Beam,
            CliOptimizeStrategy::Mcmc => Self::Mcmc,
            CliOptimizeStrategy::BeamThenMcmc => Self::BeamThenMcmc,
        }
    }
}

#[derive(Args, Debug, Default)]
pub(crate) struct CliOptimizeLockFlags {
    /// Lock catalytic, cofactor/metal, disulfide, oligomer interface, and apo-metal sites (default ON)
    #[arg(long, overrides_with = "no_auto_lock_functional")]
    pub(crate) auto_lock_functional: bool,
    /// Disable automatic functional site locking (epistemic and 3D-safety locks remain enforced)
    #[arg(long, overrides_with = "auto_lock_functional")]
    pub(crate) no_auto_lock_functional: bool,
}

#[derive(Args, Debug)]
pub(crate) struct OptimizeConstructArgs {
    #[command(flatten)]
    pub(crate) target: CliScoreVariantsTarget,
    /// Optional chain selector when `--pdb` points to a multi-chain structure
    #[arg(long)]
    pub(crate) pdb_chain: Option<String>,
    /// Optional primary `.pvault` database path for MSA homolog retrieval
    #[arg(long)]
    pub(crate) vault: Option<PathBuf>,
    /// Optional structural `.p3d` vault path
    #[arg(long)]
    pub(crate) p3d: Option<PathBuf>,
    /// Optional explicit `PVVEP08` neural model weights path
    #[arg(long)]
    pub(crate) vep_model: Option<PathBuf>,
    /// Minimum mutation count per proposed construct (default `1`)
    #[arg(long, default_value_t = pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_MIN_MUTATIONS)]
    pub(crate) min_muts: u16,
    /// Maximum mutation count per proposed construct (default `3`, ceiling `12`)
    #[arg(long, default_value_t = pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_MAX_MUTATIONS)]
    pub(crate) max_muts: u16,
    #[command(flatten)]
    pub(crate) lock_flags: CliOptimizeLockFlags,
    /// Optional 1-based positions/spans to lock (e.g. `"42,67-70"`)
    #[arg(long)]
    pub(crate) lock_sites: Option<String>,
    /// Optional per-site allowed amino-acid rules (e.g. `"42=V,I,L;67-70=A,S"`)
    #[arg(long)]
    pub(crate) allowed_aas: Option<String>,
    /// Potts optimization strategy (`beam`, `mcmc`, or `beam-then-mcmc`; default `beam-then-mcmc`)
    #[arg(long, value_enum, default_value_t = CliOptimizeStrategy::BeamThenMcmc)]
    pub(crate) strategy: CliOptimizeStrategy,
    /// Maximum diverse top-ranked constructs to return (`1..=50`, default `10`)
    #[arg(long, default_value_t = pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_TOP_K)]
    pub(crate) top_k: usize,
    /// Minimum pairwise Hamming distance between returned constructs (default `1`)
    #[arg(long, default_value_t = pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_MIN_HAMMING)]
    pub(crate) min_hamming: u16,
    /// Deterministic PRNG seed for MCMC annealing (default `42`)
    #[arg(long, default_value_t = pvault_audit::vep_optimize::DEFAULT_OPTIMIZE_SEED)]
    pub(crate) seed: u64,
    /// Skip fast 1D/3D biophysical developability cross-checks on proposed constructs
    #[arg(long)]
    pub(crate) no_developability: bool,
    /// Strictly reject candidates introducing free Cys, `discordant_msa_3d` edits, or physiological pI `6.9..=7.9` shifts
    #[arg(long)]
    pub(crate) enforce_developability_constraints: bool,
    /// Compartment intent (`cytosolic`, `secreted`, or `membrane`; default `cytosolic`)
    #[arg(long, value_enum, default_value_t = CliCompartmentIntent::Cytosolic)]
    pub(crate) intent: CliCompartmentIntent,
    /// Optional expression host (`e_coli`, `mammalian`, `insect`, `yeast`)
    #[arg(long, value_enum)]
    pub(crate) host: Option<CliExpressionHost>,
    /// Output format (`table`, `json`, or `fasta`; default `table`)
    #[arg(long, value_enum, default_value_t = CliOptimizeFormat::Table)]
    pub(crate) format: CliOptimizeFormat,
    /// Optional file path to write formatted output instead of stdout
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Ingest Stockholm (`.sto`/`.gz`), `.a3m` / `.a3m.tar.gz`, `MMseqs2` `ffindex`/`ffdata`, `FASTA + --clusters-tsv`, or `ColabFold` `.tsv` into a `.pvault` database
    Ingest(IngestArgs),
    /// Atomically upgrade or rebuild a companion `<vault>.pdom` (`PVDOM23`) normalized domain-locus CSR & `[p10, p50]` family length sidecar without re-ingesting `.pvault`/`.pvpack`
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
    /// Unified pre-flight construct & wet-lab developability audit, hoisted batch leaderboard (`--batch-fasta`), and windowed in-silico DMS (`--dms-window`)
    Audit(AuditArgs),
    /// Sub-millisecond sequence, stem, exact sequence hash, or 1D domain architecture retrieval
    Lookup(LookupArgs),
    /// Execute a declarative `FROM <vault|structures> [UNION ...] [WHERE ...] [GROUP BY cluster] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION ...] [SELECT ...]` query
    Query(QueryArgs),
    /// Reconstruct ancestral sequences (`ASR`) at any phylogenetic node via Felsenstein pruning + Fitch indel parsimony
    Asr(AsrArgs),
    /// Discover specificity-determining positions (`SDPs`) contrasting two clades (`--where-a` vs `--where-b`) with Ekeberg-reweighted JSD, $N_{\text{eff}}$-calibrated G-test + BH FDR, and optional 3D spatial/cofactor proximity
    Contrast(ContrastArgs),
    /// Scan phylogenetic convergent substitutions (`CSUBST` CTMC `O_C/E_C`) and two-clade `DIVERGE v4` site rate shifts over `LG+Γ4+F` ML-NNI trees (`E63`)
    Converge(ConvergeArgs),
    /// Materialize a cluster's `.a3m` Multiple Sequence Alignment (with optional subsampling, SDP rules, or query projection)
    #[command(visible_alias = "export-a3m")]
    Msa(MsaArgs),
    /// Search `.pvault` / `.p3d` vaults via statistical SWAR DP sequence homology (`--seq`) or `State3Di-v2` 3D structural homology (`--chain-3d`)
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
    /// Extract zero-leakage, 64B-aligned `PVTSHD01` tri-modal (1D + MSA + full-length AFDB 3D) topology training shards and optional 3D membrane-slab bias audit
    #[command(name = "extract-topo-train", visible_alias = "extract_topo_train")]
    ExtractTopoTrain(ExtractTopoTrainArgs),
    /// Extract commercial-clean unsupervised 64B-aligned `PVVSHD01` multimodal VEP training shards with 5-fold unseen-fold transitive CV
    #[command(name = "extract-vep-train", visible_alias = "extract_vep_train")]
    ExtractVepTrain(ExtractVepTrainArgs),
    /// Extract a 64B-aligned `PVVSHD01` multimodal shard for an explicit list of target proteins (`--targets-tsv`)
    #[command(name = "extract-vep-targets", visible_alias = "extract_vep_targets")]
    ExtractVepTargets(ExtractVepTargetsArgs),
    /// Generate fail-closed bit-exact pure-`LW-I-7` `#34` (`PVG34S01`) companion sidecars for `PVVSHD04` shards
    #[command(
        name = "extract-gemme34-sidecar",
        visible_alias = "extract_gemme34_sidecar"
    )]
    ExtractGemme34Sidecar(ExtractGemme34SidecarArgs),
    /// Score `ProteinGym`-compatible DMS or clinical substitution/indel manifests in standalone (`.a2m`/`.pdb`) or live vault mode
    #[command(name = "score-dms", visible_alias = "score_dms")]
    ScoreDms(ScoreDmsArgs),
    /// Score missense, multi-mutant, indel, and truncation variants (including `L > 2048` giant chains) via `PVVEP08`
    #[command(name = "score-variants", visible_alias = "score_variants")]
    ScoreVariants(ScoreVariantsArgs),
    /// Propose epistatically optimal multi-mutant constructs under `PVVEP08` Potts + Hopfield couplings with functional site locking and developability cross-checks
    #[command(name = "optimize-construct", visible_alias = "optimize_construct")]
    OptimizeConstruct(OptimizeConstructArgs),
    /// Offline `E30`/`E31` exact intact-mass proteoform matcher, ESI `m/z` ladder, Native-MS holo stoichiometry, multi-protease digest, blind-spot audit & variant peptide diff
    Ms(MsArgs),
    /// Standalone 4-in-1 `PVTOPO05` signal/transit peptide, transmembrane α-TM/β-OMP topology & 10-compartment subcellular localization predictor (vault-free 1D or automatic 1D+MSA / 1D+MSA+3D)
    Topo(TopoArgs),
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
    let model_overrides = CliModelOverrides {
        p3d: explicit_p3d,
        vep_model: cli.vep_model.as_deref(),
        topo_model: cli.topo_model.as_deref(),
    };

    match cli.command {
        Commands::Ingest(ref args) => cmd_ingest(args, explicit_p3d, compute_threads),
        Commands::RefreshPdom(ref args) => cmd_refresh_pdom(args),
        Commands::IngestTaxonomy(ref args) => cmd_ingest_taxonomy(args),
        Commands::Ingest3d(ref args) => cmd_ingest_3d(args, compute_threads),
        Commands::Merge3d(ref args) => cmd_merge_3d(args, compute_threads),
        Commands::ExportPdb(ref args) => cmd_export_pdb(args, explicit_p3d, args.state),
        Commands::Inspect(ref args) => cmd_inspect(args, model_overrides),
        Commands::Audit(ref args) => cmd_audit(args, model_overrides),
        Commands::Lookup(ref args) => cmd_lookup(args, explicit_p3d),
        Commands::Query(ref args) => cmd_query(args, explicit_p3d),
        Commands::Asr(ref args) => cmd_asr(args, explicit_p3d),
        Commands::Contrast(ref args) => cmd_contrast(args, explicit_p3d),
        Commands::Converge(ref args) => cmd_converge(args, explicit_p3d),
        Commands::Msa(ref args) => cmd_msa(args, explicit_p3d),
        Commands::Search(ref args) => cmd_search(args, explicit_p3d),
        Commands::Measure3d(ref args) => cmd_measure_3d(args, explicit_p3d),
        Commands::Colabfold(ref args) => cmd_colabfold(args, explicit_p3d),
        Commands::ServeMcp(ref args) => cmd_serve_mcp(args, model_overrides),
        Commands::Train3di(ref args) => cmd_train_3di(args),
        Commands::ExtractTopoTrain(ref args) => cmd_extract_topo_train(args),
        Commands::ExtractVepTrain(ref args) => cmd_extract_vep_train(args),
        Commands::ExtractVepTargets(ref args) => cmd_extract_vep_targets(args),
        Commands::ExtractGemme34Sidecar(ref args) => cmd_extract_gemme34_sidecar(args),
        Commands::ScoreDms(ref args) => cmd_score_dms(args, model_overrides),
        Commands::ScoreVariants(ref args) => cmd_score_variants(args, model_overrides),
        Commands::OptimizeConstruct(ref args) => cmd_optimize_construct(args, model_overrides),
        Commands::Ms(ref args) => cmd_ms(args),
        Commands::Topo(ref args) => cmd_topo(args, model_overrides),
    }
}

/// Closed output format for `pvault topo` (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliTopoFormat {
    #[default]
    Tsv = 1,
    #[value(name = "3line", alias = "three-line")]
    ThreeLine = 2,
    Json = 3,
}

const _: () = assert!(core::mem::size_of::<Option<CliTopoFormat>>() == 1);

/// Closed inference modality selector for `pvault topo` (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliTopoMode {
    #[default]
    Auto = 1,
    #[value(name = "1d", alias = "seq1d")]
    Seq1d = 2,
    Msa = 3,
    Trimodal = 4,
}

const _: () = assert!(core::mem::size_of::<Option<CliTopoMode>>() == 1);

/// Closed lineage override selector for `pvault topo` (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliTopoLineage {
    #[default]
    Auto = 1,
    Unknown = 2,
    #[value(name = "euk", alias = "euk_non_plastid", alias = "euk-non-plastid")]
    Euk = 3,
    #[value(name = "plant", alias = "euk_plastid", alias = "euk-plastid")]
    Plant = 4,
    #[value(
        name = "gram_neg",
        alias = "gram-neg",
        alias = "bac_gram_neg",
        alias = "bac-gram-neg"
    )]
    GramNeg = 5,
    #[value(
        name = "gram_pos",
        alias = "gram-pos",
        alias = "bac_gram_pos",
        alias = "bac-gram-pos"
    )]
    GramPos = 6,
    #[value(name = "archaea", alias = "arc")]
    Archaea = 7,
}

const _: () = assert!(core::mem::size_of::<Option<CliTopoLineage>>() == 1);

/// CLI arguments for standalone `pvault topo` (`RM-199`, `E62` Part 1).
#[derive(Args, Debug)]
pub(crate) struct TopoArgs {
    /// Positional FASTA file path (or `-` for stdin; alternative to `--fasta` / `--seq`)
    pub(crate) input: Option<PathBuf>,
    /// Path to a FASTA file (or `-` for stdin; alternative to positional `<INPUT>` / `--seq`)
    #[arg(long)]
    pub(crate) fasta: Option<PathBuf>,
    /// Inline amino-acid sequence or single-record FASTA (alternative to positional `<INPUT>` / `--fasta`)
    #[arg(long)]
    pub(crate) seq: Option<String>,
    /// Optional primary `.pvault` sequence database for `1D+MSA` / `1D+MSA+3D` inference
    #[arg(long)]
    pub(crate) vault: Option<PathBuf>,
    /// Optional companion `tax.pvtax` taxonomy archive for FASTA `OX=`/`TaxID=` and homolog lineage resolution
    #[arg(long)]
    pub(crate) tax: Option<PathBuf>,
    /// Modality selection (`auto`, `1d`, `msa`, `trimodal`; default `auto`)
    #[arg(long, value_enum, default_value_t = CliTopoMode::Auto)]
    pub(crate) mode: CliTopoMode,
    /// Biological lineage (`auto`, `unknown`, `euk`, `plant`, `gram_neg`, `gram_pos`, `archaea`; default `auto`)
    #[arg(long, value_enum, default_value_t = CliTopoLineage::Auto)]
    pub(crate) lineage: CliTopoLineage,
    /// Output format (`tsv`, `3line`, or `json`; default `tsv`)
    #[arg(long, value_enum, default_value_t = CliTopoFormat::Tsv)]
    pub(crate) format: CliTopoFormat,
    /// Emit JSON output (shorthand for `--format json`)
    #[arg(long, conflicts_with = "format")]
    pub(crate) json: bool,
    /// Optional file path to write output atomically instead of stdout
    #[arg(short, long)]
    pub(crate) output: Option<PathBuf>,
}

/// CLI arguments for offline `pvault ms` (`E30` + `E31` LC-MS proteoform & proteolytic digest analysis).
#[derive(Args, Debug)]
pub(crate) struct MsArgs {
    /// Unambiguous IUPAC amino-acid sequence (or single-record FASTA; alternative to `--fasta` / stdin)
    #[arg(long)]
    pub(crate) seq: Option<String>,
    /// Path to a single-record FASTA file (alternative to `--seq` / stdin)
    #[arg(long)]
    pub(crate) fasta: Option<PathBuf>,
    /// Observed intact mass in Daltons for inverse proteoform matching (`E30`)
    #[arg(long = "observed-mass")]
    pub(crate) observed_mass: Option<f64>,
    /// Mass calculation basis (`average` or `monoisotopic`; default `average`)
    #[arg(long = "mass-basis", default_value = "average")]
    pub(crate) mass_basis: String,
    /// Absolute matching tolerance in Daltons (`0 < tol <= 1000`; mutually exclusive with `--tolerance-ppm`)
    #[arg(long = "tolerance-da")]
    pub(crate) tolerance_da: Option<f64>,
    /// Relative matching tolerance in ppm (`0 < ppm <= 50000`; mutually exclusive with `--tolerance-da`)
    #[arg(long = "tolerance-ppm")]
    pub(crate) tolerance_ppm: Option<f64>,
    /// Maximum oxidized disulfide bonds (`<= cys_count / 2`; defaults to `cys_count / 2`)
    #[arg(long = "max-disulfides")]
    pub(crate) max_disulfides: Option<u16>,
    /// Explicit N-terminal His-tag override for Geoghegan (1999) gluconoylation (`true`/`false`; auto-detected when omitted)
    #[arg(long = "his-tag")]
    pub(crate) his_tag: Option<bool>,
    /// Oligomer stoichiometry (`1..=12`, default `1`) for Native-MS holo complex table
    #[arg(long)]
    pub(crate) oligomer: Option<u8>,
    /// Bound cofactors per monomer (`ZN`, `MG`, `CA`, `FES`, `SF4`, `HEM`, `NAD`, `FAD`, `FMN`, `ATP`, `GDP`; optional `:N` count)
    #[arg(long, value_delimiter = ',')]
    pub(crate) cofactors: Vec<String>,
    /// Analytical protease for `E31` digest, blind-spot audit & variant diff (`trypsin`, `lys_c`, `chymotrypsin`, `glu_c`, `asp_n`, `arg_c`, `cn_br`)
    #[arg(long)]
    pub(crate) digest: Option<String>,
    /// Missed cleavages (`0..=2`, default `0`)
    #[arg(long = "missed-cleavages", default_value_t = 0)]
    pub(crate) missed_cleavages: u8,
    /// Disable Cys carbamidomethylation (`+57.0215 Da` CAM is enabled by default)
    #[arg(long = "no-cam")]
    pub(crate) no_cam: bool,
    /// Minimum detectable bottom-up LC-MS peptide length in aa (default `5`)
    #[arg(long = "detectable-min", default_value_t = 5)]
    pub(crate) detectable_min: u16,
    /// Maximum detectable bottom-up LC-MS peptide length in aa (default `40`)
    #[arg(long = "detectable-max", default_value_t = 40)]
    pub(crate) detectable_max: u16,
    /// Comma-separated 1-based target residue positions to audit for LC-MS blind spots
    #[arg(long, value_delimiter = ',')]
    pub(crate) sites: Vec<u16>,
    /// Comma-separated variant specs (`V1=S100R`, `V2=A42V:K89E`, `V3=del54-56`, or `label:SEQUENCE`) for diagnostic peptide diff
    #[arg(long, value_delimiter = ',')]
    pub(crate) mutations: Vec<String>,
    /// Output format (`text` or `json`; default `text`)
    #[arg(long, default_value = "text")]
    pub(crate) format: String,
}

/// Closed output format for `pvault contrast` (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum CliContrastFormat {
    #[default]
    Text = 1,
    Tsv = 2,
    Json = 3,
}

const _: () = assert!(core::mem::size_of::<Option<CliContrastFormat>>() == 1);

/// CLI arguments for two-group contrastive SDP discovery (`pvault contrast`, Wave 2 + E64).
#[derive(Args, Debug)]
pub(crate) struct ContrastArgs {
    /// Path to a `.pvault` sequence database
    #[arg(long)]
    pub(crate) vault: PathBuf,
    /// Optional target cluster ID, Pfam family name, or `"union"` (omit for multi-cluster union contrast across `--where-a` and `--where-b`)
    #[arg(long)]
    pub(crate) target: Option<String>,
    /// Optional explicit anchor `cluster_id` or family name for multi-cluster union contrast
    #[arg(long)]
    pub(crate) anchor: Option<String>,
    /// `WHERE` predicate selecting Group A sequences
    #[arg(long = "where-a")]
    pub(crate) where_a: String,
    /// `WHERE` predicate selecting Group B sequences
    #[arg(long = "where-b")]
    pub(crate) where_b: String,
    /// Maximum ranked SDP columns returned (`1..=256`, default `20`)
    #[arg(long = "top-k", default_value_t = 20)]
    pub(crate) top_k: usize,
    /// Minimum Ekeberg-weighted non-gap occupancy in BOTH groups (`0.0..=1.0`, default `0.50`)
    #[arg(long = "min-occupancy", default_value_t = 0.50)]
    pub(crate) min_occupancy: f32,
    /// Output format (`text`, `tsv`, or `json`; default `text`)
    #[arg(long, value_enum, default_value_t = CliContrastFormat::Text)]
    pub(crate) format: CliContrastFormat,
}

#[derive(Args, Debug)]
pub(crate) struct ConvergeArgs {
    /// Path to a `.pvault` sequence database
    #[arg(short, long)]
    pub(crate) vault: PathBuf,
    /// Optional target cluster ID, Pfam family name, or `"union"` (omit for multi-cluster union convergence)
    #[arg(short, long)]
    pub(crate) target: Option<String>,
    /// Optional query sequence for provenance-backed cross-cluster convergence
    #[arg(short, long)]
    pub(crate) query: Option<String>,
    /// Optional SQL-style 4-tier `WHERE` filter expression
    #[arg(short = 'w', long = "where")]
    pub(crate) where_clause: Option<String>,
    /// Optional explicit anchor `cluster_id` or family name for multi-cluster union convergence
    #[arg(long)]
    pub(crate) anchor: Option<String>,
    /// Optional outgroup leaf accession, taxon/clade, or `WHERE` expression for fail-closed monophyletic rooting
    #[arg(long)]
    pub(crate) outgroup: Option<String>,
    /// Optional foreground clade selector (accession, taxon/clade, or `WHERE` expression)
    #[arg(long)]
    pub(crate) foreground: Option<String>,
    /// Optional background clade selector (accession, taxon/clade, or `WHERE` expression)
    #[arg(long)]
    pub(crate) background: Option<String>,
    /// Phylogenetic tree algorithm (`ml_nni` default, `nj`, or `upgma`)
    #[arg(long, default_value = "ml_nni")]
    pub(crate) algorithm: String,
    /// Pairwise evolutionary distance metric (`lg_gamma4_ml` default, `kimura`, or `pdist`)
    #[arg(long)]
    pub(crate) metric: Option<String>,
    /// Maximum leaves sampled (`2..=128`, default `64`)
    #[arg(long, default_value_t = 64)]
    pub(crate) max_leaves: u16,
    /// Maximum ranked sites and branch pairs returned (`1..=256`, default `20`)
    #[arg(long = "top-k", default_value_t = 20)]
    pub(crate) top_k: usize,
    /// Emit numeric `aBayes` support values instead of `N<id>` internal labels in output Newick
    #[arg(long)]
    pub(crate) newick_support: bool,
    /// Output format (`text`, `tsv`, or `json`; default `text`)
    #[arg(long, value_enum, default_value_t = CliContrastFormat::Text)]
    pub(crate) format: CliContrastFormat,
}

#[cfg(test)]
mod tests;
