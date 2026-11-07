//! Section 0 Fixed `1,024`-Byte `RawProvenanceBlock` & Zero-Copy `ProvenanceView<'a>`
//! (`pvault_core::types::provenance::wire`).

use super::{
    BiologicalContentDigest, DatasetProvenance, InputArtifact, InputLineageTopology, LicenseKind,
    LicensePolicy, MAX_PROVENANCE_ARTIFACTS, OwnedInputArtifact, OwnedInputLineageTopology,
    PROVENANCE_BLOCK_BYTES, PROVENANCE_MAGIC, PROVENANCE_STRING_ARENA_BYTES, PROVENANCE_VERSION,
    PairedInputKind, ProvenanceOrigin, ProvenancePreset, Sha256Digest,
};
use core::num::{NonZeroU32, NonZeroU64};

/// 4-byte inline string span `(offset, len)` indexing `RawProvenanceBlock::string_arena`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawStringSpan {
    pub offset: u16,
    pub len: u16,
}

/// 48-byte fixed POD descriptor for one input file artifact inside `RawProvenanceBlock`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawArtifactSlot {
    pub byte_len: u64,
    pub sha256: [u8; 32],
    pub name_offset: u16,
    pub name_len: u16,
    pub role_tag: u8,
    pub pad: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<RawArtifactSlot>() == 48);

/// Fixed `1,024`-byte (`16` cache lines) provenance descriptor stored at offset `31,744..32,768`
/// of Section 0 in both `.pvault` and `.p3d` containers.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawProvenanceBlock {
    pub magic: [u8; 8],
    pub version: u8,
    pub preset_tag: u8,
    pub license_kind: u8,
    pub topology_tag: u8,
    pub block_crc32c: u32,
    pub ingested_at_unix_secs: u64,
    pub input_file_count: u32,
    pub artifact_slot_count: u8,
    pub origin_tag: u8,
    pub header_pad: [u8; 2],
    pub input_total_bytes: u64,
    pub merkle_root_sha256: [u8; 32],
    pub biological_content_digest: [u8; 32],
    pub source_name_span: RawStringSpan,
    pub release_version_span: RawStringSpan,
    pub source_url_span: RawStringSpan,
    pub license_url_span: RawStringSpan,
    pub spdx_or_scope_span: RawStringSpan,
    pub citation_span: RawStringSpan,
    pub modification_or_reason_span: RawStringSpan,
    pub spans_pad: u32,
    pub artifacts: [RawArtifactSlot; MAX_PROVENANCE_ARTIFACTS],
    pub string_arena: [u8; PROVENANCE_STRING_ARENA_BYTES],
}

const _: () = {
    assert!(core::mem::size_of::<RawProvenanceBlock>() == PROVENANCE_BLOCK_BYTES);
    assert!(core::mem::align_of::<RawProvenanceBlock>() <= 64);
};

impl Default for RawProvenanceBlock {
    fn default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RawTopologyTag {
    SingleStream = 1,
    PairedFastaClusterTsv = 2,
    PairedFfdataFfindex = 3,
    ColabFoldQuartet = 4,
    StructureShards = 5,
}

fn alloc_arena_str(
    s: &str,
    arena: &mut [u8; PROVENANCE_STRING_ARENA_BYTES],
    cursor: &mut usize,
) -> RawStringSpan {
    let bytes = s.as_bytes();
    let avail = PROVENANCE_STRING_ARENA_BYTES.saturating_sub(*cursor);
    let mut take = bytes.len().min(avail);
    while take > 0 && std::str::from_utf8(&bytes[..take]).is_err() {
        take -= 1;
    }
    if take == 0 {
        return RawStringSpan { offset: 0, len: 0 };
    }
    let start = *cursor;
    arena[start..start + take].copy_from_slice(&bytes[..take]);
    *cursor += take;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "PROVENANCE_STRING_ARENA_BYTES is 648 (<= u16::MAX)"
    )]
    RawStringSpan {
        offset: start as u16,
        len: take as u16,
    }
}

fn push_artifact_slot(
    block: &mut RawProvenanceBlock,
    cursor: &mut usize,
    idx: usize,
    role: u8,
    art: &OwnedInputArtifact,
) {
    if idx >= MAX_PROVENANCE_ARTIFACTS {
        return;
    }
    let span = alloc_arena_str(&art.file_name, &mut block.string_arena, cursor);
    block.artifacts[idx] = RawArtifactSlot {
        byte_len: art.byte_len.get(),
        sha256: art.sha256.map_or([0u8; 32], Sha256Digest::to_bytes),
        name_offset: span.offset,
        name_len: span.len,
        role_tag: role,
        pad: [0; 3],
    };
}

impl RawProvenanceBlock {
    /// Returns `true` if the Section 0 provenance region is all-zero (`Unstamped`).
    #[inline]
    #[must_use]
    pub fn is_unstamped(&self) -> bool {
        self.magic == [0u8; 8]
    }

    /// Computes the hardware CRC32C of `self` with `block_crc32c` zeroed.
    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let mut copy = *self;
        copy.block_crc32c = 0;
        crc32c::crc32c(bytemuck::bytes_of(&copy))
    }

    fn encode_topology(&mut self, topo: &OwnedInputLineageTopology, cursor: &mut usize) {
        self.input_file_count = topo.file_count();
        self.input_total_bytes = topo.total_bytes();
        match topo {
            OwnedInputLineageTopology::SingleStream(a) => {
                self.topology_tag = RawTopologyTag::SingleStream as u8;
                self.artifact_slot_count = 1;
                push_artifact_slot(self, cursor, 0, 1, a);
            }
            OwnedInputLineageTopology::PairedFiles {
                kind,
                primary,
                companion,
            } => {
                self.topology_tag = match kind {
                    PairedInputKind::FastaAndClusterTsv => {
                        RawTopologyTag::PairedFastaClusterTsv as u8
                    }
                    PairedInputKind::FfdataAndFfindex => RawTopologyTag::PairedFfdataFfindex as u8,
                };
                self.artifact_slot_count = 2;
                push_artifact_slot(self, cursor, 0, 1, primary);
                push_artifact_slot(self, cursor, 1, 2, companion);
            }
            OwnedInputLineageTopology::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => {
                self.topology_tag = RawTopologyTag::ColabFoldQuartet as u8;
                push_artifact_slot(self, cursor, 0, 1, seq_tsv);
                push_artifact_slot(self, cursor, 1, 2, header_tsv);
                push_artifact_slot(self, cursor, 2, 3, aln_tsv);
                let mut count = 3u8;
                if let Some(c) = cluster_tsv {
                    push_artifact_slot(self, cursor, usize::from(count), 4, c);
                    count += 1;
                }
                if let Some(p) = parent_tarball {
                    push_artifact_slot(self, cursor, usize::from(count), 5, p);
                    count += 1;
                }
                self.artifact_slot_count = count;
            }
            OwnedInputLineageTopology::StructureShards { .. } => {
                self.topology_tag = RawTopologyTag::StructureShards as u8;
                self.artifact_slot_count = 0;
            }
        }
    }

    /// Encodes a domain [`DatasetProvenance`] into a self-checksummed `1,024`-byte `RawProvenanceBlock`.
    pub fn encode(prov: &DatasetProvenance) -> anyhow::Result<Self> {
        let pol = prov.license_policy.as_borrowed();
        let mut block = Self {
            magic: PROVENANCE_MAGIC,
            version: PROVENANCE_VERSION,
            preset_tag: prov.preset as u8,
            license_kind: pol.kind() as u8,
            ingested_at_unix_secs: prov.ingested_at_unix_secs,
            origin_tag: prov.origin.to_raw_tag(),
            ..Self::default()
        };

        let mut cursor = 0usize;
        block.source_name_span =
            alloc_arena_str(&prov.source_name, &mut block.string_arena, &mut cursor);
        block.release_version_span =
            alloc_arena_str(&prov.release_version, &mut block.string_arena, &mut cursor);
        block.source_url_span =
            alloc_arena_str(&prov.source_url, &mut block.string_arena, &mut cursor);
        block.license_url_span =
            alloc_arena_str(pol.license_url(), &mut block.string_arena, &mut cursor);

        let spdx_or_scope = match pol {
            LicensePolicy::ProprietaryCustomer { tenant_scope } => tenant_scope,
            _ => pol.spdx_id(),
        };
        block.spdx_or_scope_span =
            alloc_arena_str(spdx_or_scope, &mut block.string_arena, &mut cursor);
        block.citation_span = alloc_arena_str(pol.citation(), &mut block.string_arena, &mut cursor);
        block.modification_or_reason_span = alloc_arena_str(
            pol.modification_notice(),
            &mut block.string_arena,
            &mut cursor,
        );

        let merkle = prov
            .merkle_root_sha256
            .or_else(|| prov.compute_combined_merkle_root());
        if let Some(m) = merkle {
            block.merkle_root_sha256 = m.to_bytes();
        }
        if let Some(ref topo) = prov.topology {
            block.encode_topology(topo, &mut cursor);
        }
        for ref_art in &prov.reference_artifacts {
            let slot_idx = usize::from(block.artifact_slot_count);
            if slot_idx >= MAX_PROVENANCE_ARTIFACTS {
                break;
            }
            push_artifact_slot(&mut block, &mut cursor, slot_idx, 6, ref_art);
            block.artifact_slot_count += 1;
            block.input_file_count = block.input_file_count.saturating_add(1);
            block.input_total_bytes = block
                .input_total_bytes
                .saturating_add(ref_art.byte_len.get());
        }
        if let Some(bio) = prov.biological_content_digest {
            block.biological_content_digest = bio.to_bytes();
        }

        block.block_crc32c = block.compute_crc32c();
        Ok(block)
    }
}

/// Zero-copy borrowed view over a validated Section 0 [`RawProvenanceBlock`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ProvenanceView<'a> {
    pub origin: ProvenanceOrigin,
    pub preset: ProvenancePreset,
    pub source_name: &'a str,
    pub release_version: &'a str,
    pub source_url: &'a str,
    pub license_policy: LicensePolicy<'a>,
    pub ingested_at_unix_secs: u64,
    pub topology: Option<InputLineageTopology<'a>>,
    pub reference_artifacts: [Option<InputArtifact<'a>>; 2],
    pub merkle_root_sha256: Option<Sha256Digest>,
    pub biological_content_digest: Option<BiologicalContentDigest>,
}

impl<'a> ProvenanceView<'a> {
    fn slice_span(arena: &'a [u8], span: RawStringSpan, field: &str) -> anyhow::Result<&'a str> {
        let start = usize::from(span.offset);
        let end = start
            .checked_add(usize::from(span.len))
            .ok_or_else(|| anyhow::anyhow!("Provenance string span overflow in {field}"))?;
        let bytes = arena.get(start..end).ok_or_else(|| {
            anyhow::anyhow!("Provenance string span out of bounds in {field} ({start}..{end})")
        })?;
        std::str::from_utf8(bytes)
            .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in provenance {field}: {e}"))
    }

    fn decode_artifact(
        arena: &'a [u8],
        slot: &RawArtifactSlot,
    ) -> anyhow::Result<InputArtifact<'a>> {
        let file_name = Self::slice_span(
            arena,
            RawStringSpan {
                offset: slot.name_offset,
                len: slot.name_len,
            },
            "artifact.file_name",
        )?;
        let byte_len = NonZeroU64::new(slot.byte_len.max(1)).unwrap_or(NonZeroU64::MIN);
        let sha256 = Sha256Digest::from_raw_bytes(slot.sha256);
        Ok(InputArtifact {
            file_name,
            byte_len,
            sha256,
        })
    }

    fn decode_topology(
        block: &'a RawProvenanceBlock,
        merkle_root_sha256: Option<Sha256Digest>,
    ) -> anyhow::Result<Option<InputLineageTopology<'a>>> {
        let arena = &block.string_arena[..];
        match block.topology_tag {
            0 => Ok(None),
            1 => Ok(Some(InputLineageTopology::SingleStream(
                Self::decode_artifact(arena, &block.artifacts[0])?,
            ))),
            2 | 3 => {
                let kind = if block.topology_tag == 2 {
                    PairedInputKind::FastaAndClusterTsv
                } else {
                    PairedInputKind::FfdataAndFfindex
                };
                Ok(Some(InputLineageTopology::PairedFiles {
                    kind,
                    primary: Self::decode_artifact(arena, &block.artifacts[0])?,
                    companion: Self::decode_artifact(arena, &block.artifacts[1])?,
                }))
            }
            4 => {
                let seq_tsv = Self::decode_artifact(arena, &block.artifacts[0])?;
                let header_tsv = Self::decode_artifact(arena, &block.artifacts[1])?;
                let aln_tsv = Self::decode_artifact(arena, &block.artifacts[2])?;
                let mut cluster_tsv = None;
                let mut parent_tarball = None;
                let slot_cnt = usize::from(block.artifact_slot_count).min(MAX_PROVENANCE_ARTIFACTS);
                for slot in &block.artifacts[3..slot_cnt] {
                    if slot.role_tag == 4 {
                        cluster_tsv = Some(Self::decode_artifact(arena, slot)?);
                    } else if slot.role_tag == 5 {
                        parent_tarball = Some(Self::decode_artifact(arena, slot)?);
                    }
                }
                Ok(Some(InputLineageTopology::ColabFoldQuartet {
                    seq_tsv,
                    header_tsv,
                    aln_tsv,
                    cluster_tsv,
                    parent_tarball,
                }))
            }
            5 => {
                let file_count =
                    NonZeroU32::new(block.input_file_count.max(1)).unwrap_or(NonZeroU32::MIN);
                let total_bytes =
                    NonZeroU64::new(block.input_total_bytes.max(1)).unwrap_or(NonZeroU64::MIN);
                Ok(Some(InputLineageTopology::StructureShards {
                    file_count,
                    total_bytes,
                    merkle_root: merkle_root_sha256,
                }))
            }
            other => anyhow::bail!("Invalid InputLineageTopology tag {other}"),
        }
    }

    /// Validates magic, version, CRC32C, and UTF-8 string spans on a Section 0 `RawProvenanceBlock`.
    /// Returns `Ok(None)` when the block is unstamped (`magic == [0u8; 8]`).
    pub fn parse_and_validate(block: &'a RawProvenanceBlock) -> anyhow::Result<Option<Self>> {
        if block.is_unstamped() {
            return Ok(None);
        }
        if block.magic != PROVENANCE_MAGIC {
            anyhow::bail!(
                "Invalid Section 0 RawProvenanceBlock magic: expected {:?}, got {:?}",
                PROVENANCE_MAGIC,
                block.magic
            );
        }
        if block.version != PROVENANCE_VERSION {
            anyhow::bail!(
                "Unsupported Section 0 RawProvenanceBlock version: {}",
                block.version
            );
        }
        let expected_crc = block.compute_crc32c();
        if block.block_crc32c != expected_crc {
            anyhow::bail!(
                "Section 0 RawProvenanceBlock CRC32C mismatch: expected 0x{expected_crc:08x}, got 0x{:08x}",
                block.block_crc32c
            );
        }

        let origin = ProvenanceOrigin::from_raw_tag(block.origin_tag)
            .ok_or_else(|| anyhow::anyhow!("Invalid ProvenanceOrigin tag {}", block.origin_tag))?;
        let preset = ProvenancePreset::from_raw(block.preset_tag)
            .ok_or_else(|| anyhow::anyhow!("Invalid ProvenancePreset tag {}", block.preset_tag))?;
        let license_kind = LicenseKind::from_raw(block.license_kind).ok_or_else(|| {
            anyhow::anyhow!("Invalid LicenseKind discriminant {}", block.license_kind)
        })?;

        let arena = &block.string_arena[..];
        let source_name = Self::slice_span(arena, block.source_name_span, "source_name")?;
        let release_version =
            Self::slice_span(arena, block.release_version_span, "release_version")?;
        let source_url = Self::slice_span(arena, block.source_url_span, "source_url")?;
        let license_url = Self::slice_span(arena, block.license_url_span, "license_url")?;
        let spdx_or_scope = Self::slice_span(arena, block.spdx_or_scope_span, "spdx_or_scope")?;
        let citation = Self::slice_span(arena, block.citation_span, "citation")?;
        let modification_or_reason = Self::slice_span(
            arena,
            block.modification_or_reason_span,
            "modification_or_reason",
        )?;

        let license_policy = match license_kind {
            LicenseKind::Cc0PublicDomain => LicensePolicy::PublicDomainCc0 { license_url },
            LicenseKind::CcBy4Attribution => LicensePolicy::AttributionCcBy4 {
                license_url,
                citation,
                modification_notice: modification_or_reason,
            },
            LicenseKind::PermissiveOpenSource => LicensePolicy::PermissiveOpenSource {
                spdx_id: spdx_or_scope,
                license_url,
            },
            LicenseKind::ProprietaryCustomer => LicensePolicy::ProprietaryCustomer {
                tenant_scope: spdx_or_scope,
            },
            LicenseKind::CcBySa4ShareAlike => LicensePolicy::ShareAlikeCcBySa4 {
                license_url,
                citation,
                modification_notice: modification_or_reason,
            },
            LicenseKind::NonCommercialRestricted => LicensePolicy::NonCommercialRestricted {
                spdx_id: spdx_or_scope,
                restriction_reason: modification_or_reason,
            },
        };

        let merkle_root_sha256 = Sha256Digest::from_raw_bytes(block.merkle_root_sha256);
        let biological_content_digest =
            BiologicalContentDigest::from_raw_bytes(block.biological_content_digest);
        let topology = Self::decode_topology(block, merkle_root_sha256)?;
        let mut reference_artifacts = [None, None];
        let mut ref_idx = 0usize;
        let slot_cnt = usize::from(block.artifact_slot_count).min(MAX_PROVENANCE_ARTIFACTS);
        for slot in &block.artifacts[..slot_cnt] {
            if slot.role_tag == 6 && ref_idx < reference_artifacts.len() {
                reference_artifacts[ref_idx] = Some(Self::decode_artifact(arena, slot)?);
                ref_idx += 1;
            }
        }

        Ok(Some(Self {
            origin,
            preset,
            source_name,
            release_version,
            source_url,
            license_policy,
            ingested_at_unix_secs: block.ingested_at_unix_secs,
            topology,
            reference_artifacts,
            merkle_root_sha256,
            biological_content_digest,
        }))
    }

    /// Converts this borrowed zero-copy view into an owned [`DatasetProvenance`].
    #[must_use]
    pub fn to_owned_provenance(self) -> DatasetProvenance {
        let to_owned_art = |a: InputArtifact<'a>| OwnedInputArtifact {
            file_name: a.file_name.to_owned(),
            byte_len: a.byte_len,
            sha256: a.sha256,
        };
        let topology = self.topology.map(|t| match t {
            InputLineageTopology::SingleStream(a) => {
                OwnedInputLineageTopology::SingleStream(to_owned_art(a))
            }
            InputLineageTopology::PairedFiles {
                kind,
                primary,
                companion,
            } => OwnedInputLineageTopology::PairedFiles {
                kind,
                primary: to_owned_art(primary),
                companion: to_owned_art(companion),
            },
            InputLineageTopology::ColabFoldQuartet {
                seq_tsv,
                header_tsv,
                aln_tsv,
                cluster_tsv,
                parent_tarball,
            } => OwnedInputLineageTopology::ColabFoldQuartet {
                seq_tsv: to_owned_art(seq_tsv),
                header_tsv: to_owned_art(header_tsv),
                aln_tsv: to_owned_art(aln_tsv),
                cluster_tsv: cluster_tsv.map(to_owned_art),
                parent_tarball: parent_tarball.map(to_owned_art),
            },
            InputLineageTopology::StructureShards {
                file_count,
                total_bytes,
                merkle_root,
            } => OwnedInputLineageTopology::StructureShards {
                file_count,
                total_bytes,
                merkle_root,
            },
        });
        let reference_artifacts: Vec<OwnedInputArtifact> = self
            .reference_artifacts
            .into_iter()
            .flatten()
            .map(to_owned_art)
            .collect();

        DatasetProvenance {
            origin: self.origin,
            preset: self.preset,
            source_name: self.source_name.to_owned(),
            release_version: self.release_version.to_owned(),
            source_url: self.source_url.to_owned(),
            license_policy: self.license_policy.to_owned_policy(),
            ingested_at_unix_secs: self.ingested_at_unix_secs,
            topology,
            reference_artifacts,
            merkle_root_sha256: self.merkle_root_sha256,
            biological_content_digest: self.biological_content_digest,
        }
    }
}
