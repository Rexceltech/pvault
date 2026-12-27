//! Section 4 Authoritative Disulfide Bond Sub-Arena (`PV3DSSB1`, `RM-190`, `INV-P3D-MMCIF-SSBOND-1`).
//!
//! Persists authoritative experimental disulfide covalent bonds parsed from mmCIF `_struct_conn`
//! (`conn_type_id == "disulf"`) and legacy PDB `SSBOND` records as a sparse, 64-byte-aligned
//! zero-copy CSR sub-arena (`0 B` overhead on AFDB and disulfide-free PDB chains; omitted
//! completely when zero chains carry authoritative disulfides).

use crate::wire::align_up_64_checked as align_up_64;

/// 8-byte magic identifier for the Section 4 Authoritative Disulfide Sub-Arena (`"PV3DSSB1"`,
/// `.p3d` v7, `INV-P3D-MMCIF-SSBOND-1`).
pub const PV3D_DISULFIDE_MAGIC: [u8; 8] = *b"PV3DSSB1";

/// Closed 1-byte disulfide record provenance discriminator (`size_of == 1`, `Option == 1`,
/// `INV-P3D-MMCIF-SSBOND-1`).
///
/// Strictly separates experimental structures parsed with authoritative mmCIF `_struct_conn` /
/// PDB `SSBOND` extraction (even when 0 disulfide bonds exist on that chain) from predicted or
/// geometry-only templates without authoritative disulfide records.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DisulfideRecordAuthority {
    /// Predicted model (AFDB / `ESMFold` / Boltz / `AlphaFold3` / Custom) or sequence/geometry-only
    /// fixture without authoritative experimental `SSBOND` provenance.
    #[default]
    GeometryFallbackOnly = 1,
    /// Experimental PDB / mmCIF structure where `_struct_conn` / `SSBOND` records were parsed
    /// (including experimental chains with 0 observed disulfides).
    AuthoritativeStructure = 2,
}

const _: () = assert!(core::mem::size_of::<DisulfideRecordAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideRecordAuthority>>() == 1);

impl DisulfideRecordAuthority {
    /// Derives [`Self`] from experimental structure provenance in `.p3d` v7 / inline parsing.
    #[inline]
    #[must_use]
    pub const fn from_is_experimental(is_experimental: bool) -> Self {
        if is_experimental {
            Self::AuthoritativeStructure
        } else {
            Self::GeometryFallbackOnly
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_authoritative(self) -> bool {
        matches!(self, Self::AuthoritativeStructure)
    }
}

/// Compact 4-byte authoritative intra-chain covalent disulfide bond pair (`ModelAtomIdx0`,
/// canonical invariant `res_i < res_j < chain.span_len`, `INV-P3D-MMCIF-SSBOND-1`).
#[repr(C, align(4))]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct RawDisulfidePair {
    /// Lower 0-based `ModelAtomIdx0` residue index (`res_i < res_j`).
    pub res_i: u16,
    /// Higher 0-based `ModelAtomIdx0` residue index (`res_j > res_i`).
    pub res_j: u16,
}

const _: () = assert!(core::mem::size_of::<RawDisulfidePair>() == 4);
const _: () = assert!(core::mem::align_of::<RawDisulfidePair>() == 4);
const _: () = assert!(core::mem::offset_of!(RawDisulfidePair, res_i) == 0);
const _: () = assert!(core::mem::offset_of!(RawDisulfidePair, res_j) == 2);

impl RawDisulfidePair {
    /// Constructs a canonical ordered disulfide pair (`res_i < res_j`), returning `None` if `a == b`.
    #[inline]
    #[must_use]
    pub const fn try_new(a: u16, b: u16) -> Option<Self> {
        if a == b {
            None
        } else if a < b {
            Some(Self { res_i: a, res_j: b })
        } else {
            Some(Self { res_i: b, res_j: a })
        }
    }
}

/// 64-byte cache-line-aligned header at `disulfide_arena_offset` inside `.p3d` v7 Section 4
/// (`ChainMetadataArena`, `PV3DSSB1`, `INV-P3D-MMCIF-SSBOND-1`).
///
/// Followed immediately by 5 strictly 64-byte-aligned contiguous flat 1D CSR arrays with
/// zero-filled inter-array and tail padding (`expected_disulfide_sub_arena_layout`):
/// 1. `disulfide_chain_ids: [u32; num_disulfide_chains]` (strictly ascending `P3dChainId < num_chains`)
/// 2. `intra_pair_offsets: [u32; num_disulfide_chains + 1]` (monotonic CSR offsets into `intra_pairs`)
/// 3. `inter_pos_offsets: [u32; num_disulfide_chains + 1]` (monotonic CSR offsets into `inter_positions`)
/// 4. `intra_pairs: [RawDisulfidePair; total_intra_pairs]` (per-chain strictly ascending, `res_i < res_j`)
/// 5. `inter_positions: [u16; total_inter_positions]` (per-chain strictly ascending `ModelAtomIdx0`)
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawDisulfideSubArenaHeader {
    pub magic: [u8; 8],
    pub num_disulfide_chains: u32,
    pub total_intra_pairs: u32,
    pub total_inter_positions: u32,
    pub flags: u32,
    pub padded_byte_len: u64,
    pub reserved: [u64; 4],
}

const _: () = assert!(core::mem::size_of::<RawDisulfideSubArenaHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawDisulfideSubArenaHeader>() == 64);
const _: () = assert!(core::mem::offset_of!(RawDisulfideSubArenaHeader, magic) == 0);
const _: () = assert!(core::mem::offset_of!(RawDisulfideSubArenaHeader, num_disulfide_chains) == 8);
const _: () = assert!(core::mem::offset_of!(RawDisulfideSubArenaHeader, total_intra_pairs) == 12);
const _: () =
    assert!(core::mem::offset_of!(RawDisulfideSubArenaHeader, total_inter_positions) == 16);
const _: () = assert!(core::mem::offset_of!(RawDisulfideSubArenaHeader, flags) == 20);
const _: () = assert!(core::mem::offset_of!(RawDisulfideSubArenaHeader, padded_byte_len) == 24);
const _: () = assert!(core::mem::offset_of!(RawDisulfideSubArenaHeader, reserved) == 32);

/// Exact 64-byte-aligned `(start, end)` byte extents for all 5 contiguous arrays inside `PV3DSSB1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisulfideSubArenaLayout {
    pub chain_ids: (usize, usize),
    pub intra_pair_offsets: (usize, usize),
    pub inter_pos_offsets: (usize, usize),
    pub intra_pairs: (usize, usize),
    pub inter_positions: (usize, usize),
    pub padded_byte_len: usize,
}

#[inline]
const fn next_aligned64_extent(
    prev_end: usize,
    count: usize,
    elem_size: usize,
) -> Option<(usize, usize)> {
    let Some(start) = align_up_64(prev_end) else {
        return None;
    };
    let Some(bytes) = count.checked_mul(elem_size) else {
        return None;
    };
    let Some(end) = start.checked_add(bytes) else {
        return None;
    };
    Some((start, end))
}

/// Computes exact 64-byte-aligned array extents for a `PV3DSSB1` sub-arena (`None` on overflow).
#[inline]
#[must_use]
pub const fn expected_disulfide_sub_arena_layout(
    hdr: &RawDisulfideSubArenaHeader,
) -> Option<DisulfideSubArenaLayout> {
    let num_chains = hdr.num_disulfide_chains as usize;
    let total_intra = hdr.total_intra_pairs as usize;
    let total_inter = hdr.total_inter_positions as usize;
    let Some(num_chains_p1) = num_chains.checked_add(1) else {
        return None;
    };
    let Some(chain_ids) = next_aligned64_extent(
        core::mem::size_of::<RawDisulfideSubArenaHeader>(),
        num_chains,
        core::mem::size_of::<u32>(),
    ) else {
        return None;
    };
    let Some(intra_pair_offsets) =
        next_aligned64_extent(chain_ids.1, num_chains_p1, core::mem::size_of::<u32>())
    else {
        return None;
    };
    let Some(inter_pos_offsets) = next_aligned64_extent(
        intra_pair_offsets.1,
        num_chains_p1,
        core::mem::size_of::<u32>(),
    ) else {
        return None;
    };
    let Some(intra_pairs) = next_aligned64_extent(
        inter_pos_offsets.1,
        total_intra,
        core::mem::size_of::<RawDisulfidePair>(),
    ) else {
        return None;
    };
    let Some(inter_positions) =
        next_aligned64_extent(intra_pairs.1, total_inter, core::mem::size_of::<u16>())
    else {
        return None;
    };
    let Some(padded_byte_len) = align_up_64(inter_positions.1) else {
        return None;
    };
    Some(DisulfideSubArenaLayout {
        chain_ids,
        intra_pair_offsets,
        inter_pos_offsets,
        intra_pairs,
        inter_positions,
        padded_byte_len,
    })
}

/// Zero-copy view over the Section 4 Authoritative Disulfide Sub-Arena (`PV3DSSB1`, `INV-P3D-MMCIF-SSBOND-1`).
#[derive(Copy, Clone, Debug, Default)]
pub struct DisulfideSubArenaView<'a> {
    pub(super) present: bool,
    pub(super) chain_ids: &'a [u32],
    intra_pair_offsets: &'a [u32],
    inter_pos_offsets: &'a [u32],
    intra_pairs: &'a [RawDisulfidePair],
    inter_positions: &'a [u16],
}

impl<'a> DisulfideSubArenaView<'a> {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            present: false,
            chain_ids: &[],
            intra_pair_offsets: &[],
            inter_pos_offsets: &[],
            intra_pairs: &[],
            inter_positions: &[],
        }
    }

    fn cast_aligned_extent<T: bytemuck::Pod>(
        sub_bytes: &'a [u8],
        extent: (usize, usize),
    ) -> Option<&'a [T]> {
        let bytes = sub_bytes.get(extent.0..extent.1)?;
        if bytes.is_empty() {
            Some(&[])
        } else {
            bytemuck::try_cast_slice(bytes).ok()
        }
    }

    fn all_alignment_padding_zero(sub_bytes: &[u8], layout: &DisulfideSubArenaLayout) -> bool {
        let gaps = [
            (layout.chain_ids.1, layout.intra_pair_offsets.0),
            (layout.intra_pair_offsets.1, layout.inter_pos_offsets.0),
            (layout.inter_pos_offsets.1, layout.intra_pairs.0),
            (layout.intra_pairs.1, layout.inter_positions.0),
            (layout.inter_positions.1, layout.padded_byte_len),
        ];
        gaps.into_iter().all(|(s, e)| {
            sub_bytes
                .get(s..e)
                .is_some_and(|sl| sl.iter().all(|&b| b == 0))
        })
    }

    fn slice_sub_arena(
        sub_bytes: &'a [u8],
    ) -> Option<(
        Self,
        &'a RawDisulfideSubArenaHeader,
        DisulfideSubArenaLayout,
    )> {
        let hdr_size = core::mem::size_of::<RawDisulfideSubArenaHeader>();
        let hdr: &RawDisulfideSubArenaHeader =
            bytemuck::try_from_bytes(sub_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_DISULFIDE_MAGIC || hdr.flags != 0 || hdr.reserved != [0; 4] {
            return None;
        }
        let layout = expected_disulfide_sub_arena_layout(hdr)?;
        let padded_len = usize::try_from(hdr.padded_byte_len).ok()?;
        if padded_len != layout.padded_byte_len
            || !padded_len.is_multiple_of(64)
            || sub_bytes.len() != padded_len
        {
            return None;
        }
        let chain_ids = Self::cast_aligned_extent::<u32>(sub_bytes, layout.chain_ids)?;
        let intra_pair_offsets =
            Self::cast_aligned_extent::<u32>(sub_bytes, layout.intra_pair_offsets)?;
        let inter_pos_offsets =
            Self::cast_aligned_extent::<u32>(sub_bytes, layout.inter_pos_offsets)?;
        let intra_pairs =
            Self::cast_aligned_extent::<RawDisulfidePair>(sub_bytes, layout.intra_pairs)?;
        let inter_positions = Self::cast_aligned_extent::<u16>(sub_bytes, layout.inter_positions)?;
        if intra_pair_offsets.first().copied() != Some(0)
            || intra_pair_offsets.last().copied() != Some(hdr.total_intra_pairs)
            || inter_pos_offsets.first().copied() != Some(0)
            || inter_pos_offsets.last().copied() != Some(hdr.total_inter_positions)
        {
            return None;
        }
        Some((
            Self {
                present: true,
                chain_ids,
                intra_pair_offsets,
                inter_pos_offsets,
                intra_pairs,
                inter_positions,
            },
            hdr,
            layout,
        ))
    }

    /// Zero-copy $O(1)$ slice constructor over a pre-validated `PV3DSSB1` sub-arena.
    #[inline]
    #[must_use]
    pub fn from_validated_sub_slice(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        let (view, _, _) = Self::slice_sub_arena(sub_bytes)?;
        if view
            .chain_ids
            .last()
            .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
        {
            return None;
        }
        Some(view)
    }

    /// Full open-time fail-closed validator over a `PV3DSSB1` sub-arena (`INV-P3D-MMCIF-SSBOND-1`).
    #[must_use]
    pub fn from_sub_slice(sub_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        let (view, hdr, layout) = Self::slice_sub_arena(sub_bytes)?;
        if view.chain_ids.is_empty()
            || !view.chain_ids.windows(2).all(|w| w[0] < w[1])
            || view
                .chain_ids
                .last()
                .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
            || !view.intra_pair_offsets.windows(2).all(|w| w[0] <= w[1])
            || !view.inter_pos_offsets.windows(2).all(|w| w[0] <= w[1])
            || !Self::all_alignment_padding_zero(sub_bytes, &layout)
        {
            return None;
        }
        let n = hdr.num_disulfide_chains as usize;
        for k in 0..n {
            let is = view.intra_pair_offsets[k] as usize;
            let ie = view.intra_pair_offsets[k + 1] as usize;
            let xs = view.inter_pos_offsets[k] as usize;
            let xe = view.inter_pos_offsets[k + 1] as usize;
            if is == ie && xs == xe {
                return None;
            }
            let intra = view.intra_pairs.get(is..ie)?;
            if intra.iter().any(|p| p.res_i >= p.res_j) || !intra.windows(2).all(|w| w[0] < w[1]) {
                return None;
            }
            let inter = view.inter_positions.get(xs..xe)?;
            if !inter.windows(2).all(|w| w[0] < w[1]) {
                return None;
            }
        }
        Some(view)
    }

    #[inline]
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.present
    }

    #[inline]
    #[must_use]
    pub const fn num_disulfide_chains(&self) -> u64 {
        self.chain_ids.len() as u64
    }

    #[inline]
    #[must_use]
    pub const fn total_intra_pairs(&self) -> u64 {
        self.intra_pairs.len() as u64
    }

    #[inline]
    #[must_use]
    pub const fn total_inter_positions(&self) -> u64 {
        self.inter_positions.len() as u64
    }

    #[inline]
    #[must_use]
    pub const fn chain_ids(&self) -> &'a [u32] {
        self.chain_ids
    }

    /// Zero-allocation $O(\log N_{\text{ss}})$ lookup returning `(intra_pairs, inter_positions)`
    /// for `chain_idx` (`(&[], &[])` for disulfide-free chains).
    #[inline]
    #[must_use]
    pub fn chain_disulfides(&self, chain_idx: usize) -> (&'a [RawDisulfidePair], &'a [u16]) {
        if !self.present {
            return (&[], &[]);
        }
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return (&[], &[]);
        };
        let Ok(pos) = self.chain_ids.binary_search(&chain_u32) else {
            return (&[], &[]);
        };
        let is = self.intra_pair_offsets[pos] as usize;
        let ie = self.intra_pair_offsets[pos + 1] as usize;
        let xs = self.inter_pos_offsets[pos] as usize;
        let xe = self.inter_pos_offsets[pos + 1] as usize;
        (
            self.intra_pairs.get(is..ie).unwrap_or(&[]),
            self.inter_positions.get(xs..xe).unwrap_or(&[]),
        )
    }

    #[inline]
    #[must_use]
    pub fn chain_intra_pairs(&self, chain_idx: usize) -> &'a [RawDisulfidePair] {
        self.chain_disulfides(chain_idx).0
    }

    #[inline]
    #[must_use]
    pub fn chain_inter_positions(&self, chain_idx: usize) -> &'a [u16] {
        self.chain_disulfides(chain_idx).1
    }
}
