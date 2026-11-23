//! License Guardrails, Input Lineage Topologies, Canonical Presets & Domain Provenance
//! (`pvault_core::types::provenance::policy`).

use super::{BiologicalContentDigest, Sha256Digest};
use crate::sha256::Sha256Hasher;
use core::num::{NonZeroU32, NonZeroU64};
use serde::{Deserialize, Serialize};

// ============================================================================
// 1. License Kind Niche & Closed LicensePolicy Sum Type
// ============================================================================

/// SPDX-aligned dataset license classification with non-zero discriminants (`1..=255`)
/// so `size_of::<Option<LicenseKind>>() == 1`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LicenseKind {
    /// Public Domain Dedication (`CC0-1.0`, e.g. wwPDB, Pfam-A / `InterPro`).
    Cc0PublicDomain = 1,
    /// Creative Commons Attribution 4.0 (`CC-BY-4.0`, e.g. UniProtKB/UniRef, `AlphaFold` DB, `MGnify`).
    CcBy4Attribution = 2,
    /// Permissive Open Source (`MIT` or `Apache-2.0`, e.g. Boltz-1 / `OpenFold` predictions).
    PermissiveOpenSource = 3,
    /// Customer-owned private vault in commercial `SaaS`.
    ProprietaryCustomer = 4,
    /// Creative Commons Attribution-ShareAlike 4.0 (`CC-BY-SA-4.0`).
    CcBySa4ShareAlike = 5,
    /// Non-Commercial Restricted (`CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0`, e.g. `AlphaFold` 3 outputs).
    NonCommercialRestricted = 255,
}

const _: () = assert!(core::mem::size_of::<Option<LicenseKind>>() == 1);

impl LicenseKind {
    /// All canonical [`LicenseKind`] variants in ascending discriminant order.
    pub const ALL: [Self; 6] = [
        Self::Cc0PublicDomain,
        Self::CcBy4Attribution,
        Self::PermissiveOpenSource,
        Self::ProprietaryCustomer,
        Self::CcBySa4ShareAlike,
        Self::NonCommercialRestricted,
    ];

    #[inline]
    #[must_use]
    pub const fn from_raw(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::Cc0PublicDomain),
            2 => Some(Self::CcBy4Attribution),
            3 => Some(Self::PermissiveOpenSource),
            4 => Some(Self::ProprietaryCustomer),
            5 => Some(Self::CcBySa4ShareAlike),
            255 => Some(Self::NonCommercialRestricted),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn default_spdx_id(self) -> &'static str {
        match self {
            Self::Cc0PublicDomain => "CC0-1.0",
            Self::CcBy4Attribution => "CC-BY-4.0",
            Self::PermissiveOpenSource => "Apache-2.0 OR MIT",
            Self::ProprietaryCustomer => "LicenseRef-Proprietary-Customer",
            Self::CcBySa4ShareAlike => "CC-BY-SA-4.0",
            Self::NonCommercialRestricted => "CC-BY-NC-SA-4.0",
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_license_url(self) -> &'static str {
        match self {
            Self::Cc0PublicDomain => "https://creativecommons.org/publicdomain/zero/1.0/",
            Self::CcBy4Attribution => "https://creativecommons.org/licenses/by/4.0/",
            Self::PermissiveOpenSource => "https://opensource.org/licenses/Apache-2.0",
            Self::ProprietaryCustomer => "",
            Self::CcBySa4ShareAlike => "https://creativecommons.org/licenses/by-sa/4.0/",
            Self::NonCommercialRestricted => "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        }
    }
}

/// Closed borrowed sum type where legal obligations are enforced by the enum variant.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LicensePolicy<'a> {
    /// `CC0-1.0` Public Domain Dedication (no attribution legally required).
    PublicDomainCc0 { license_url: &'a str },
    /// `CC-BY-4.0` Attribution (`citation` and `modification_notice` mandatory).
    AttributionCcBy4 {
        license_url: &'a str,
        citation: &'a str,
        modification_notice: &'a str,
    },
    /// Permissive open-source (`MIT` / `Apache-2.0`).
    PermissiveOpenSource {
        spdx_id: &'a str,
        license_url: &'a str,
    },
    /// Customer-owned or private vault.
    ProprietaryCustomer { tenant_scope: &'a str },
    /// `CC-BY-SA-4.0` Attribution-ShareAlike (`citation` and `modification_notice` mandatory).
    ShareAlikeCcBySa4 {
        license_url: &'a str,
        citation: &'a str,
        modification_notice: &'a str,
    },
    /// Non-commercial restricted dataset (`CC-BY-NC-4.0` / `CC-BY-NC-SA-4.0`, e.g. `AlphaFold` 3 outputs).
    NonCommercialRestricted {
        spdx_id: &'a str,
        restriction_reason: &'a str,
    },
}

impl<'a> LicensePolicy<'a> {
    #[inline]
    #[must_use]
    pub const fn kind(self) -> LicenseKind {
        match self {
            Self::PublicDomainCc0 { .. } => LicenseKind::Cc0PublicDomain,
            Self::AttributionCcBy4 { .. } => LicenseKind::CcBy4Attribution,
            Self::PermissiveOpenSource { .. } => LicenseKind::PermissiveOpenSource,
            Self::ProprietaryCustomer { .. } => LicenseKind::ProprietaryCustomer,
            Self::ShareAlikeCcBySa4 { .. } => LicenseKind::CcBySa4ShareAlike,
            Self::NonCommercialRestricted { .. } => LicenseKind::NonCommercialRestricted,
        }
    }

    #[inline]
    #[must_use]
    pub const fn spdx_id(self) -> &'a str {
        match self {
            Self::PublicDomainCc0 { .. } => "CC0-1.0",
            Self::AttributionCcBy4 { .. } => "CC-BY-4.0",
            Self::ShareAlikeCcBySa4 { .. } => "CC-BY-SA-4.0",
            Self::PermissiveOpenSource { spdx_id, .. }
            | Self::NonCommercialRestricted { spdx_id, .. } => {
                if spdx_id.is_empty() {
                    self.kind().default_spdx_id()
                } else {
                    spdx_id
                }
            }
            Self::ProprietaryCustomer { .. } => "LicenseRef-Proprietary-Customer",
        }
    }

    #[inline]
    #[must_use]
    pub const fn license_url(self) -> &'a str {
        match self {
            Self::PublicDomainCc0 { license_url }
            | Self::AttributionCcBy4 { license_url, .. }
            | Self::PermissiveOpenSource { license_url, .. }
            | Self::ShareAlikeCcBySa4 { license_url, .. } => license_url,
            Self::ProprietaryCustomer { .. } => "",
            Self::NonCommercialRestricted { .. } => {
                "https://creativecommons.org/licenses/by-nc-sa/4.0/"
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn citation(self) -> &'a str {
        match self {
            Self::AttributionCcBy4 { citation, .. } | Self::ShareAlikeCcBySa4 { citation, .. } => {
                citation
            }
            _ => "",
        }
    }

    #[inline]
    #[must_use]
    pub const fn modification_notice(self) -> &'a str {
        match self {
            Self::AttributionCcBy4 {
                modification_notice,
                ..
            }
            | Self::ShareAlikeCcBySa4 {
                modification_notice,
                ..
            } => modification_notice,
            Self::NonCommercialRestricted {
                restriction_reason, ..
            } => restriction_reason,
            _ => "",
        }
    }

    #[must_use]
    pub fn to_owned_policy(self) -> OwnedLicensePolicy {
        match self {
            Self::PublicDomainCc0 { license_url } => OwnedLicensePolicy::PublicDomainCc0 {
                license_url: license_url.to_owned(),
            },
            Self::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice,
            } => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: license_url.to_owned(),
                citation: citation.to_owned(),
                modification_notice: modification_notice.to_owned(),
            },
            Self::PermissiveOpenSource {
                spdx_id,
                license_url,
            } => OwnedLicensePolicy::PermissiveOpenSource {
                spdx_id: spdx_id.to_owned(),
                license_url: license_url.to_owned(),
            },
            Self::ProprietaryCustomer { tenant_scope } => OwnedLicensePolicy::ProprietaryCustomer {
                tenant_scope: tenant_scope.to_owned(),
            },
            Self::ShareAlikeCcBySa4 {
                license_url,
                citation,
                modification_notice,
            } => OwnedLicensePolicy::ShareAlikeCcBySa4 {
                license_url: license_url.to_owned(),
                citation: citation.to_owned(),
                modification_notice: modification_notice.to_owned(),
            },
            Self::NonCommercialRestricted {
                spdx_id,
                restriction_reason,
            } => OwnedLicensePolicy::NonCommercialRestricted {
                spdx_id: spdx_id.to_owned(),
                restriction_reason: restriction_reason.to_owned(),
            },
        }
    }
}

/// Owned counterpart of [`LicensePolicy`] for builders, CLI configuration, and JSON serialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "LicensePolicyDto")
)]
#[serde(tag = "policy_kind", rename_all = "snake_case")]
pub enum OwnedLicensePolicy {
    PublicDomainCc0 {
        license_url: String,
    },
    AttributionCcBy4 {
        license_url: String,
        citation: String,
        modification_notice: String,
    },
    PermissiveOpenSource {
        spdx_id: String,
        license_url: String,
    },
    ProprietaryCustomer {
        tenant_scope: String,
    },
    ShareAlikeCcBySa4 {
        license_url: String,
        citation: String,
        modification_notice: String,
    },
    NonCommercialRestricted {
        spdx_id: String,
        restriction_reason: String,
    },
}

impl OwnedLicensePolicy {
    #[inline]
    #[must_use]
    pub fn as_borrowed(&self) -> LicensePolicy<'_> {
        match self {
            Self::PublicDomainCc0 { license_url } => LicensePolicy::PublicDomainCc0 { license_url },
            Self::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice,
            } => LicensePolicy::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice,
            },
            Self::PermissiveOpenSource {
                spdx_id,
                license_url,
            } => LicensePolicy::PermissiveOpenSource {
                spdx_id,
                license_url,
            },
            Self::ProprietaryCustomer { tenant_scope } => {
                LicensePolicy::ProprietaryCustomer { tenant_scope }
            }
            Self::ShareAlikeCcBySa4 {
                license_url,
                citation,
                modification_notice,
            } => LicensePolicy::ShareAlikeCcBySa4 {
                license_url,
                citation,
                modification_notice,
            },
            Self::NonCommercialRestricted {
                spdx_id,
                restriction_reason,
            } => LicensePolicy::NonCommercialRestricted {
                spdx_id,
                restriction_reason,
            },
        }
    }
}

// ============================================================================
// 2. Multi-File Input Lineage Topology Sum Type
// ============================================================================

/// Distinguishes 2-file paired ingestion formats (`Fasta + cluster.tsv` vs `MMseqs2 .ffdata + .ffindex`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PairedInputKind {
    FastaAndClusterTsv = 1,
    FfdataAndFfindex = 2,
}

/// Borrowed descriptor for a single input file artifact (`byte_len` is `NonZeroU64`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InputArtifact<'a> {
    pub file_name: &'a str,
    pub byte_len: NonZeroU64,
    pub sha256: Option<Sha256Digest>,
}

/// Owned counterpart of [`InputArtifact`] for builders and serialization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct OwnedInputArtifact {
    pub file_name: String,
    pub byte_len: NonZeroU64,
    pub sha256: Option<Sha256Digest>,
}

impl OwnedInputArtifact {
    #[must_use]
    pub fn new(file_name: impl Into<String>, byte_len: u64, sha256: Option<Sha256Digest>) -> Self {
        let nz = NonZeroU64::new(byte_len.max(1)).unwrap_or(NonZeroU64::MIN);
        Self {
            file_name: file_name.into(),
            byte_len: nz,
            sha256,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_borrowed(&self) -> InputArtifact<'_> {
        InputArtifact {
            file_name: &self.file_name,
            byte_len: self.byte_len,
            sha256: self.sha256,
        }
    }
}

/// Closed borrowed sum type modeling how raw input files fed the vault ingestion pipeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InputLineageTopology<'a> {
    /// Single monolithic input stream (`.sto[.gz]`, `.a3m[.gz]`, `.a3m.tar.gz`, single `.tsv[.gz]`).
    SingleStream(InputArtifact<'a>),
    /// Two-file paired input (`Fasta + cluster.tsv`, or `MMseqs2` `.ffdata + .ffindex`).
    PairedFiles {
        kind: PairedInputKind,
        primary: InputArtifact<'a>,
        companion: InputArtifact<'a>,
    },
    /// Multi-file `ColabFold` TSV quartet (`uniref30_2302`, `colabfold_envdb_202108`).
    ColabFoldQuartet {
        seq_tsv: InputArtifact<'a>,
        header_tsv: InputArtifact<'a>,
        aln_tsv: InputArtifact<'a>,
        cluster_tsv: Option<InputArtifact<'a>>,
        parent_tarball: Option<InputArtifact<'a>>,
    },
    /// Directory or multi-tarball collection of 3D structures (`pdb100`, `afdb_rep`).
    StructureShards {
        file_count: NonZeroU32,
        total_bytes: NonZeroU64,
        merkle_root: Option<Sha256Digest>,
    },
}

/// Owned counterpart of [`InputLineageTopology`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "topology_kind", rename_all = "snake_case")]
pub enum OwnedInputLineageTopology {
    SingleStream(OwnedInputArtifact),
    PairedFiles {
        kind: PairedInputKind,
        primary: OwnedInputArtifact,
        companion: OwnedInputArtifact,
    },
    ColabFoldQuartet {
        seq_tsv: OwnedInputArtifact,
        header_tsv: OwnedInputArtifact,
        aln_tsv: OwnedInputArtifact,
        cluster_tsv: Option<OwnedInputArtifact>,
        parent_tarball: Option<OwnedInputArtifact>,
    },
    StructureShards {
        file_count: NonZeroU32,
        total_bytes: NonZeroU64,
        merkle_root: Option<Sha256Digest>,
    },
}

impl OwnedInputLineageTopology {
    #[must_use]
    pub fn as_borrowed(&self) -> InputLineageTopology<'_> {
        match self {
            Self::SingleStream(a) => InputLineageTopology::SingleStream(a.as_borrowed()),
            Self::PairedFiles {
                kind,
                primary,
                companion,
            } => InputLineageTopology::PairedFiles {
                kind: *kind,
                primary: primary.as_borrowed(),
                companion: companion.as_borrowed(),
            },
            Self::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => InputLineageTopology::ColabFoldQuartet {
                seq_tsv: seq_tsv.as_borrowed(),
                header_tsv: header_tsv.as_borrowed(),
                aln_tsv: aln_tsv.as_borrowed(),
                cluster_tsv: cluster_tsv.as_ref().map(OwnedInputArtifact::as_borrowed),
                parent_tarball: parent_tarball.as_ref().map(OwnedInputArtifact::as_borrowed),
            },
            Self::StructureShards {
                file_count,
                total_bytes,
                merkle_root,
            } => InputLineageTopology::StructureShards {
                file_count: *file_count,
                total_bytes: *total_bytes,
                merkle_root: *merkle_root,
            },
        }
    }

    #[must_use]
    pub fn file_count(&self) -> u32 {
        match self {
            Self::SingleStream(_) => 1,
            Self::PairedFiles { .. } => 2,
            Self::ColabFoldQuartet {
                cluster_tsv,
                parent_tarball,
                ..
            } => 3 + u32::from(cluster_tsv.is_some()) + u32::from(parent_tarball.is_some()),
            Self::StructureShards { file_count, .. } => file_count.get(),
        }
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::SingleStream(a) => a.byte_len.get(),
            Self::PairedFiles {
                primary, companion, ..
            } => primary
                .byte_len
                .get()
                .saturating_add(companion.byte_len.get()),
            Self::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => seq_tsv
                .byte_len
                .get()
                .saturating_add(header_tsv.byte_len.get())
                .saturating_add(aln_tsv.byte_len.get())
                .saturating_add(cluster_tsv.as_ref().map_or(0, |a| a.byte_len.get()))
                .saturating_add(parent_tarball.as_ref().map_or(0, |a| a.byte_len.get())),
            Self::StructureShards { total_bytes, .. } => total_bytes.get(),
        }
    }

    #[must_use]
    pub fn artifacts(&self) -> Vec<OwnedInputArtifact> {
        match self {
            Self::SingleStream(a) => vec![a.clone()],
            Self::PairedFiles {
                primary, companion, ..
            } => vec![primary.clone(), companion.clone()],
            Self::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => {
                let mut out = vec![seq_tsv.clone(), header_tsv.clone(), aln_tsv.clone()];
                if let Some(c) = cluster_tsv {
                    out.push(c.clone());
                }
                if let Some(p) = parent_tarball {
                    out.push(p.clone());
                }
                out
            }
            Self::StructureShards { .. } => Vec::new(),
        }
    }

    /// Computes a deterministic SHA-256 Merkle root across all artifacts in the topology.
    #[must_use]
    pub fn compute_merkle_root(&self) -> Option<Sha256Digest> {
        match self {
            Self::SingleStream(a) => a.sha256,
            Self::StructureShards { merkle_root, .. } => *merkle_root,
            Self::PairedFiles { .. } | Self::ColabFoldQuartet { .. } => {
                let list = self.artifacts();
                if list.iter().all(|a| a.sha256.is_none()) {
                    return None;
                }
                let mut hasher = Sha256Hasher::new();
                for art in &list {
                    hasher.update(art.file_name.as_bytes());
                    hasher.update(&art.byte_len.get().to_le_bytes());
                    if let Some(d) = art.sha256 {
                        hasher.update(&d.to_bytes());
                    } else {
                        hasher.update(&[0u8; 32]);
                    }
                }
                Some(hasher.finalize())
            }
        }
    }
}

// ============================================================================
// 3. Canonical Provenance Presets & Provenance Origin
// ============================================================================

/// Canonical upstream dataset presets with pre-populated URLs, licenses, and academic citations.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProvenancePreset {
    PfamA = 1,
    UniRef30 = 2,
    UniProtSwissProt = 3,
    ColabFoldEnvDb = 4,
    WwPdb = 5,
    AlphaFoldDbV4 = 6,
    UnifiedStructures3d = 7,
    NcbiTaxonomy = 8,
    AlphaFoldDbV6 = 9,
    Custom = 254,
}

impl ProvenancePreset {
    #[inline]
    #[must_use]
    pub const fn from_raw(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::PfamA),
            2 => Some(Self::UniRef30),
            3 => Some(Self::UniProtSwissProt),
            4 => Some(Self::ColabFoldEnvDb),
            5 => Some(Self::WwPdb),
            6 => Some(Self::AlphaFoldDbV4),
            7 => Some(Self::UnifiedStructures3d),
            8 => Some(Self::NcbiTaxonomy),
            9 => Some(Self::AlphaFoldDbV6),
            254 => Some(Self::Custom),
            _ => None,
        }
    }

    #[must_use]
    pub fn parse_cli(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pfam" | "pfam-a" | "pfam_a" => Some(Self::PfamA),
            "uniref30" | "uniref" => Some(Self::UniRef30),
            "sprot" | "sprot2503" | "swissprot" | "uniprot-swissprot" | "uniprot" => {
                Some(Self::UniProtSwissProt)
            }
            "colabfold-envdb" | "colabfold_envdb" | "envdb" | "mgnify" => {
                Some(Self::ColabFoldEnvDb)
            }
            "pdb" | "wwpdb" | "pdb100" | "pdb70" | "pdb-cc0" => Some(Self::WwPdb),
            "afdb-v4" => Some(Self::AlphaFoldDbV4),
            "afdb" | "afdb-v6" | "alphafold" | "afdb-cc-by-4.0" => Some(Self::AlphaFoldDbV6),
            "structures" | "unified-3d" | "unified_3d" | "structures-3d" => {
                Some(Self::UnifiedStructures3d)
            }
            "taxonomy" | "ncbi-taxonomy" | "ncbi_taxonomy" | "pvtax" | "taxdump" => {
                Some(Self::NcbiTaxonomy)
            }
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }

    /// Infers a `(ProvenancePreset, default_release_version)` from a vault filename or path stem.
    #[must_use]
    pub fn infer_from_filename(file_name: &str) -> Option<(Self, &'static str)> {
        let lower = file_name.to_ascii_lowercase();
        if lower.contains("pvtax") || lower.contains("taxonomy") || lower.contains("taxdump") {
            Some((Self::NcbiTaxonomy, "2026_01"))
        } else if lower.contains("pfam") {
            Some((Self::PfamA, "39.0"))
        } else if lower.contains("uniref30_2601") {
            Some((Self::UniRef30, "2026_01"))
        } else if lower.contains("uniref30_2302") {
            Some((Self::UniRef30, "2023_02"))
        } else if lower.contains("uniref") {
            Some((Self::UniRef30, "latest"))
        } else if (lower.contains("sprot2503") || lower.contains("swissprot2503"))
            && !lower.contains("afdb")
        {
            Some((Self::UniProtSwissProt, "2025_03"))
        } else if (lower.contains("swissprot") || lower.contains("sprot"))
            && !lower.contains("afdb")
        {
            Some((Self::UniProtSwissProt, "latest"))
        } else if lower.contains("colabfold_envdb_2023") || lower.contains("envdb_2023") {
            Some((Self::ColabFoldEnvDb, "2023"))
        } else if lower.contains("colabfold_envdb_202108") || lower.contains("envdb") {
            Some((Self::ColabFoldEnvDb, "2021_08"))
        } else if lower.contains("afdb")
            || lower.contains("alphafold")
            || lower.contains("up000")
            || lower.contains("ecoli")
        {
            if lower.contains("v4") {
                Some((Self::AlphaFoldDbV4, "v4"))
            } else {
                Some((Self::AlphaFoldDbV6, "v6"))
            }
        } else if lower.contains("pdb100_230517") {
            Some((Self::WwPdb, "230517"))
        } else if lower.contains("pdb100") || lower.contains("pdb70") {
            Some((Self::WwPdb, "pdb100"))
        } else if lower.contains("wwpdb") || lower.starts_with("pdb") {
            Some((Self::WwPdb, "current"))
        } else if lower.contains("structures") || lower.contains("unified") {
            Some((Self::UnifiedStructures3d, "unified"))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_source_name(self) -> &'static str {
        match self {
            Self::PfamA => "Pfam-A / InterPro (EMBL-EBI)",
            Self::UniRef30 => "ColabFold UniRef30 (UniProt Reference Clusters / MMseqs2)",
            Self::UniProtSwissProt => "UniProtKB/Swiss-Prot",
            Self::ColabFoldEnvDb => "ColabFold EnvDB (BFD / MGnify / SMAG / MetaEuk)",
            Self::WwPdb => "Worldwide Protein Data Bank (wwPDB)",
            Self::AlphaFoldDbV4 | Self::AlphaFoldDbV6 => {
                "AlphaFold Protein Structure Database (EMBL-EBI / Google DeepMind)"
            }
            Self::UnifiedStructures3d => "Unified 3D Structure Vault (wwPDB / AlphaFold DB)",
            Self::NcbiTaxonomy => "NCBI Taxonomy (National Center for Biotechnology Information)",
            Self::Custom => "Custom Biological Vault",
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_source_url(self) -> &'static str {
        match self {
            Self::PfamA => "https://www.ebi.ac.uk/interpro/",
            Self::UniRef30 | Self::ColabFoldEnvDb => "https://colabfold.mmseqs.com/",
            Self::UniProtSwissProt => "https://www.uniprot.org/",
            Self::WwPdb => "https://www.wwpdb.org/",
            Self::AlphaFoldDbV4 | Self::AlphaFoldDbV6 | Self::UnifiedStructures3d => {
                "https://alphafold.ebi.ac.uk/"
            }
            Self::NcbiTaxonomy => "https://www.ncbi.nlm.nih.gov/taxonomy",
            Self::Custom => "",
        }
    }

    #[inline]
    #[must_use]
    pub const fn default_citation(self) -> &'static str {
        match self {
            Self::PfamA => "Mistry et al. (2021) Nucleic Acids Res. 49(D1):D412-D419",
            Self::UniRef30 => {
                "The UniProt Consortium (2023) Nucleic Acids Res. 51(D1):D523-D531; Mirdita et al. (2022) Nature Methods 19:679-682"
            }
            Self::UniProtSwissProt => {
                "The UniProt Consortium (2023) Nucleic Acids Res. 51(D1):D523-D531"
            }
            Self::ColabFoldEnvDb => {
                "Mirdita et al. (2022) Nature Methods 19:679-682; Mitchell et al. (2020) NAR"
            }
            Self::WwPdb => "wwPDB Consortium (2019) Nucleic Acids Res. 47(D1):D520-D528",
            Self::AlphaFoldDbV4 | Self::AlphaFoldDbV6 | Self::UnifiedStructures3d => {
                "Jumper et al. (2021) Nature 596:583-589; Varadi et al. (2024) NAR 52:D368-D375; wwPDB Consortium (2019) NAR 47:D520-D528"
            }
            Self::NcbiTaxonomy => {
                "Schoch CL et al. NCBI Taxonomy: a comprehensive update on curation, resources and tools. Database (Oxford). 2020;2020:baaa062."
            }
            Self::Custom => "",
        }
    }

    #[must_use]
    pub fn default_license_policy(self) -> OwnedLicensePolicy {
        match self {
            Self::PfamA | Self::WwPdb => OwnedLicensePolicy::PublicDomainCc0 {
                license_url: "https://creativecommons.org/publicdomain/zero/1.0/".to_owned(),
            },
            Self::NcbiTaxonomy => OwnedLicensePolicy::PublicDomainCc0 {
                license_url: "https://www.ncbi.nlm.nih.gov/home/about/policies/".to_owned(),
            },
            Self::UniRef30 => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                citation: "The UniProt Consortium (2023) Nucleic Acids Res. 51(D1):D523-D531; Mirdita et al. (2022) Nature Methods 19:679-682"
                    .to_owned(),
                modification_notice:
                    "Sequences clustered and rANS-delta encoded into .pvault format by pvault."
                        .to_owned(),
            },
            Self::UniProtSwissProt => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                citation: "The UniProt Consortium (2023) Nucleic Acids Res. 51(D1):D523-D531"
                    .to_owned(),
                modification_notice:
                    "Sequences clustered and rANS-delta encoded into .pvault format by pvault."
                        .to_owned(),
            },
            Self::ColabFoldEnvDb => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                citation: "Mirdita et al. (2022) Nature Methods 19:679-682; Mitchell et al. (2020) NAR"
                    .to_owned(),
                modification_notice:
                    "Metagenomic clusters indexed and rANS-delta encoded into .pvault format by pvault."
                        .to_owned(),
            },
            Self::AlphaFoldDbV4 | Self::AlphaFoldDbV6 | Self::UnifiedStructures3d => {
                OwnedLicensePolicy::AttributionCcBy4 {
                    license_url: "https://creativecommons.org/licenses/by/4.0/".to_owned(),
                    citation:
                        "Jumper et al. (2021) Nature 596:583-589; Varadi et al. (2024) NAR 52:D368-D375; wwPDB Consortium (2019) NAR 47:D520-D528"
                            .to_owned(),
                    modification_notice:
                        "3D coordinates quantized into .p3d NeRF torsion format (<=0.10 A RMSD) and State3Di alphabet by pvault."
                            .to_owned(),
                }
            }
            Self::Custom => OwnedLicensePolicy::ProprietaryCustomer {
                tenant_scope: "local".to_owned(),
            },
        }
    }
}

/// Identifies that a vault's provenance was read from an embedded Section 0 `RawProvenanceBlock`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceOrigin {
    /// Verified `RawProvenanceBlock` (`magic == *b"PVPROV01"`) embedded in Section 0 at ingest.
    #[default]
    EmbeddedSection0,
}

impl ProvenanceOrigin {
    #[inline]
    #[must_use]
    pub const fn to_raw_tag(self) -> u8 {
        match self {
            Self::EmbeddedSection0 => 1,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_raw_tag(tag: u8) -> Option<Self> {
        match tag {
            0..=2 => Some(Self::EmbeddedSection0),
            _ => None,
        }
    }
}

/// Constituent 3D structural dataset provenance summary aggregated from `.p3d` Section 4 (`SoaStructure3dArena`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct StructureSourceSummaryDto {
    pub source_id: String,
    pub source_name: String,
    pub source_version: String,
    pub source_url: String,
    pub spdx_license: String,
    pub license_kind: LicenseKind,
    pub attribution_text: String,
    pub chain_count: u64,
    pub is_experimental: bool,
}

impl StructureSourceSummaryDto {
    /// Constructs a canonical constituent 3D source summary from a [`crate::types::StructureSource`],
    /// [`LicenseKind`], and total chain count.
    #[must_use]
    pub fn from_source(
        source: crate::types::StructureSource,
        license_kind: LicenseKind,
        chain_count: u64,
    ) -> Self {
        Self {
            source_id: source.as_str().to_owned(),
            source_name: source.default_source_name().to_owned(),
            source_version: source.default_release_version().to_owned(),
            source_url: source.default_source_url().to_owned(),
            spdx_license: license_kind.default_spdx_id().to_owned(),
            license_kind,
            attribution_text: source.default_citation().to_owned(),
            chain_count,
            is_experimental: source.is_experimental(),
        }
    }
}

/// Complete owned dataset provenance descriptor for `.pvault` and `.p3d` containers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "DatasetProvenanceDto")
)]
pub struct DatasetProvenance {
    pub origin: ProvenanceOrigin,
    pub preset: ProvenancePreset,
    pub source_name: String,
    pub release_version: String,
    pub source_url: String,
    pub license_policy: OwnedLicensePolicy,
    pub ingested_at_unix_secs: u64,
    pub topology: Option<OwnedInputLineageTopology>,
    /// Auxiliary reference artifacts joined during ingestion (`uniprot_sprot.dat.gz`, `speclist.txt`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reference_artifacts: Vec<OwnedInputArtifact>,
    pub merkle_root_sha256: Option<Sha256Digest>,
    pub biological_content_digest: Option<BiologicalContentDigest>,
}

impl Default for DatasetProvenance {
    fn default() -> Self {
        Self::from_preset(ProvenancePreset::Custom, "1.0")
    }
}

impl DatasetProvenance {
    /// Builds a `DatasetProvenance` from a canonical [`ProvenancePreset`] and release tag.
    #[must_use]
    pub fn from_preset(preset: ProvenancePreset, release_version: impl Into<String>) -> Self {
        Self {
            origin: ProvenanceOrigin::EmbeddedSection0,
            preset,
            source_name: preset.default_source_name().to_owned(),
            release_version: release_version.into(),
            source_url: preset.default_source_url().to_owned(),
            license_policy: preset.default_license_policy(),
            ingested_at_unix_secs: 0,
            topology: None,
            reference_artifacts: Vec::new(),
            merkle_root_sha256: None,
            biological_content_digest: None,
        }
    }

    /// Computes the combined SHA-256 Merkle root over `self.topology` and `self.reference_artifacts`.
    #[must_use]
    pub fn compute_combined_merkle_root(&self) -> Option<Sha256Digest> {
        if self.reference_artifacts.is_empty() {
            return self
                .topology
                .as_ref()
                .and_then(OwnedInputLineageTopology::compute_merkle_root);
        }
        let mut all_artifacts = self
            .topology
            .as_ref()
            .map_or_else(Vec::new, OwnedInputLineageTopology::artifacts);
        all_artifacts.extend(self.reference_artifacts.iter().cloned());
        if all_artifacts.iter().all(|a| a.sha256.is_none()) {
            return None;
        }
        let mut hasher = Sha256Hasher::new();
        for art in &all_artifacts {
            hasher.update(art.file_name.as_bytes());
            hasher.update(&art.byte_len.get().to_le_bytes());
            if let Some(d) = art.sha256 {
                hasher.update(&d.to_bytes());
            } else {
                hasher.update(&[0u8; 32]);
            }
        }
        Some(hasher.finalize())
    }

    /// Synthesizes a per-chain [`DatasetProvenance`] reflecting a resolved 3D chain's
    /// [`crate::types::StructureSource`] and [`LicenseKind`] (inheriting digests and timestamps
    /// from `container_prov` when provided).
    #[must_use]
    pub fn from_structure_source(
        source: crate::types::StructureSource,
        license: LicenseKind,
        container_prov: Option<&Self>,
    ) -> Self {
        let preset = match source {
            crate::types::StructureSource::WwPdb => ProvenancePreset::WwPdb,
            crate::types::StructureSource::AfdbSwissProt
            | crate::types::StructureSource::AfdbProteome => {
                if container_prov.is_some_and(|p| p.preset == ProvenancePreset::AlphaFoldDbV4) {
                    ProvenancePreset::AlphaFoldDbV4
                } else {
                    ProvenancePreset::AlphaFoldDbV6
                }
            }
            _ => ProvenancePreset::Custom,
        };
        let notice = "3D coordinates quantized into .p3d NeRF torsion format (<=0.10 A RMSD) and State3Di alphabet by pvault.";
        let license_policy = match license {
            LicenseKind::Cc0PublicDomain => OwnedLicensePolicy::PublicDomainCc0 {
                license_url: license.default_license_url().to_owned(),
            },
            LicenseKind::CcBy4Attribution => OwnedLicensePolicy::AttributionCcBy4 {
                license_url: license.default_license_url().to_owned(),
                citation: source.default_citation().to_owned(),
                modification_notice: notice.to_owned(),
            },
            LicenseKind::PermissiveOpenSource => OwnedLicensePolicy::PermissiveOpenSource {
                spdx_id: license.default_spdx_id().to_owned(),
                license_url: license.default_license_url().to_owned(),
            },
            LicenseKind::ProprietaryCustomer => OwnedLicensePolicy::ProprietaryCustomer {
                tenant_scope: "local".to_owned(),
            },
            LicenseKind::CcBySa4ShareAlike => OwnedLicensePolicy::ShareAlikeCcBySa4 {
                license_url: license.default_license_url().to_owned(),
                citation: source.default_citation().to_owned(),
                modification_notice: notice.to_owned(),
            },
            LicenseKind::NonCommercialRestricted => OwnedLicensePolicy::NonCommercialRestricted {
                spdx_id: license.default_spdx_id().to_owned(),
                restriction_reason: notice.to_owned(),
            },
        };
        Self {
            origin: container_prov.map_or(ProvenanceOrigin::EmbeddedSection0, |p| p.origin),
            preset,
            source_name: source.default_source_name().to_owned(),
            release_version: container_prov
                .map_or_else(|| source.as_str().to_owned(), |p| p.release_version.clone()),
            source_url: source.default_source_url().to_owned(),
            license_policy,
            ingested_at_unix_secs: container_prov.map_or(0, |p| p.ingested_at_unix_secs),
            topology: container_prov.and_then(|p| p.topology.clone()),
            reference_artifacts: container_prov
                .map_or_else(Vec::new, |p| p.reference_artifacts.clone()),
            merkle_root_sha256: container_prov.and_then(|p| p.merkle_root_sha256),
            biological_content_digest: container_prov.and_then(|p| p.biological_content_digest),
        }
    }

    /// Formats a single-line `# pvault-provenance: ...` header comment for `.a3m` / `.fasta` exports.
    #[must_use]
    pub fn format_export_comment_line(&self) -> String {
        let pol = self.license_policy.as_borrowed();
        let bio_hex = self
            .biological_content_digest
            .map_or_else(|| "unstamped".to_owned(), BiologicalContentDigest::to_hex);
        if pol.citation().is_empty() {
            format!(
                "# pvault-provenance: source=\"{}\" release=\"{}\" url=\"{}\" license=\"{}\" ({}) bio_sha256={}",
                self.source_name,
                self.release_version,
                self.source_url,
                pol.spdx_id(),
                pol.license_url(),
                bio_hex
            )
        } else {
            format!(
                "# pvault-provenance: source=\"{}\" release=\"{}\" url=\"{}\" license=\"{}\" ({}) citation=\"{}\" notice=\"{}\" bio_sha256={}",
                self.source_name,
                self.release_version,
                self.source_url,
                pol.spdx_id(),
                pol.license_url(),
                pol.citation(),
                pol.modification_notice(),
                bio_hex
            )
        }
    }
}
