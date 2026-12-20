//! Shared Zero-Copy 64-Byte-Aligned BLIS Tensor Views, Cursors, and Dual-Tower Member Parsers
//! (`pvault_core::biophysics::pvvep::format_v2`).
//!
//! Provides the shared zero-copy BLIS `[N/16, K, 16]` + `[N%16, K]` linear views, 64-byte-aligned
//! owned buffer ([`AlignedPvvepBuf`]), tensor cursor, and `Struct3dTowerV4` / `EvoTowerV6` member
//! views consumed exclusively by the `PVVEP08` wire format ([`super::pvvep08_format`]) and tower
//! kernels ([`super::kernel_v2`], [`super::pvvep08_kernel`]).

use super::pvvep08_format::{Pvvep08WeightsProof, Pvvep08WeightsView, validate_pvvep08_bytes};
use super::types::{
    NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4, PVVEP_ALIGN, PVVEP_MAX_DIM,
    PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN, PVVEP07_EVO_CTMC_NUM_GAMMA_RATES,
    PVVEP07_EVO_SKIP_GATE_IN_DIM, PVVEP07_NUM_INDEL_HMM_CHANNELS, PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS,
    PvvepError,
};
use crate::simd::blis_gemm::PackedWeights;
use core::num::NonZeroU8;

#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedBlock64([u8; PVVEP_ALIGN]);

const _: () = assert!(core::mem::size_of::<AlignedBlock64>() == PVVEP_ALIGN);
const _: () = assert!(core::mem::align_of::<AlignedBlock64>() == PVVEP_ALIGN);

/// Safe 64-byte-aligned owned byte buffer for loading `PVVEP08` weights from arbitrary byte
/// streams or `wasm32` `Uint8Array`s without `unsafe`.
#[derive(Clone, Debug)]
pub struct AlignedPvvepBuf {
    blocks: Vec<AlignedBlock64>,
    len: usize,
}

impl AlignedPvvepBuf {
    /// Allocates a zero-initialized 64-byte-aligned buffer of exact logical length `len`.
    #[must_use]
    pub fn zeroed(len: usize) -> Self {
        let num_blocks = len.div_ceil(PVVEP_ALIGN);
        let blocks = vec![AlignedBlock64([0u8; PVVEP_ALIGN]); num_blocks];
        Self { blocks, len }
    }

    /// Copies `bytes` into a guaranteed 64-byte-aligned allocation.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        let num_blocks = bytes.len().div_ceil(PVVEP_ALIGN);
        let mut blocks = vec![AlignedBlock64([0u8; PVVEP_ALIGN]); num_blocks];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        dst[..bytes.len()].copy_from_slice(bytes);
        Self {
            blocks,
            len: bytes.len(),
        }
    }

    /// Borrows the exact byte slice (64-byte aligned when non-empty).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let all: &[u8] = bytemuck::cast_slice(&self.blocks);
        &all[..self.len]
    }

    /// Mutably borrows the exact byte slice (useful for negative corruption tests).
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let all: &mut [u8] = bytemuck::cast_slice_mut(&mut self.blocks);
        &mut all[..self.len]
    }

    /// Runs full fail-closed `PVVEP08` validation and returns a reusable [`Pvvep08WeightsProof`].
    pub fn validate(&self) -> Result<Pvvep08WeightsProof, PvvepError> {
        validate_pvvep08_bytes(self.as_bytes())
    }

    /// Validates and borrows a zero-copy [`Pvvep08WeightsView`] over this buffer.
    pub fn as_view(&self) -> Result<Pvvep08WeightsView<'_>, PvvepError> {
        Pvvep08WeightsView::from_bytes(self.as_bytes())
    }
}

/// Zero-copy pre-packed BLIS `[out_dim / 16][in_dim][16]` + trailing row-major
/// `[out_dim % 16][in_dim]` linear projection weights with optional bias.
#[derive(Copy, Clone, Debug)]
pub struct PvvepLinearView<'a> {
    pub panels: &'a [[f32; 16]],
    pub tail: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl<'a> PvvepLinearView<'a> {
    /// Zero-copy full-matrix [`PackedWeights`] view.
    #[inline]
    #[must_use]
    pub const fn as_packed(&self) -> PackedWeights<'a> {
        PackedWeights {
            panels: self.panels,
            tail: self.tail,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            full_in_dim: self.in_dim,
            col_offset: 0,
        }
    }

    /// Zero-copy column-slice [`PackedWeights`] view over `[col_offset..col_offset + in_dim)`.
    #[inline]
    #[must_use]
    pub const fn as_packed_col_block(&self, col_offset: usize, in_dim: usize) -> PackedWeights<'a> {
        PackedWeights {
            panels: self.panels,
            tail: self.tail,
            out_dim: self.out_dim,
            in_dim,
            full_in_dim: self.in_dim,
            col_offset,
        }
    }
}

/// Zero-copy `LayerNorm` affine scale and shift parameters.
#[derive(Copy, Clone, Debug)]
pub struct PvvepLayerNormView<'a> {
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

/// Zero-copy weights for one `EdgeGatedMpnnLayer` + `MaskedGlobalContextGate` + FFN + edge update.
#[derive(Copy, Clone, Debug)]
pub struct PvvepLayerView<'a> {
    pub norm_node: PvvepLayerNormView<'a>,
    pub norm_edge: PvvepLayerNormView<'a>,
    pub w1_self: PvvepLinearView<'a>,
    pub w1_nbr: PvvepLinearView<'a>,
    pub w1_edge: PvvepLinearView<'a>,
    pub w2: PvvepLinearView<'a>,
    pub w3: PvvepLinearView<'a>,
    pub w_gate: PvvepLinearView<'a>,
    pub global_ctx_fc1: PvvepLinearView<'a>,
    pub global_ctx_ln: PvvepLayerNormView<'a>,
    pub global_ctx_fc2: PvvepLinearView<'a>,
    pub norm_ffn: PvvepLayerNormView<'a>,
    pub ffn1: PvvepLinearView<'a>,
    pub ffn2: PvvepLinearView<'a>,
    pub norm_edge_node: PvvepLayerNormView<'a>,
    pub e1_self: PvvepLinearView<'a>,
    pub e1_nbr: PvvepLinearView<'a>,
    pub e1_edge: PvvepLinearView<'a>,
    pub e2: PvvepLinearView<'a>,
}

#[inline]
pub(super) const fn align64_u64(n: u64) -> Option<u64> {
    let rem = n % (PVVEP_ALIGN as u64);
    if rem == 0 {
        Some(n)
    } else {
        n.checked_add((PVVEP_ALIGN as u64) - rem)
    }
}

#[inline]
pub(super) const fn align64_usize(n: usize) -> Option<usize> {
    let rem = n % PVVEP_ALIGN;
    if rem == 0 {
        Some(n)
    } else {
        n.checked_add(PVVEP_ALIGN - rem)
    }
}

#[inline]
pub(super) fn check_64b_ptr_alignment(bytes: &[u8]) -> Result<(), PvvepError> {
    let addr = bytes.as_ptr() as usize;
    if !addr.is_multiple_of(PVVEP_ALIGN) {
        return Err(PvvepError::UnalignedBuffer {
            addr,
            required_align: PVVEP_ALIGN,
        });
    }
    Ok(())
}

pub(super) fn check_blis_dim(val: u32, label: &'static str) -> Result<usize, PvvepError> {
    let v = usize::try_from(val).map_err(|_| PvvepError::InvalidDimensions(label))?;
    if !(16..=PVVEP_MAX_DIM).contains(&v) || !v.is_multiple_of(16) {
        return Err(PvvepError::InvalidDimensions(label));
    }
    Ok(v)
}

pub(super) fn check_u32_range(
    val: u32,
    lo: usize,
    hi: usize,
    label: &'static str,
) -> Result<usize, PvvepError> {
    let v = usize::try_from(val).map_err(|_| PvvepError::InvalidDimensions(label))?;
    if !(lo..=hi).contains(&v) {
        return Err(PvvepError::InvalidDimensions(label));
    }
    Ok(v)
}

pub(super) fn check_blis_5(
    dims: [u32; 5],
    label: &'static str,
) -> Result<(usize, usize, usize, usize, usize), PvvepError> {
    Ok((
        check_blis_dim(dims[0], label)?,
        check_blis_dim(dims[1], label)?,
        check_blis_dim(dims[2], label)?,
        check_blis_dim(dims[3], label)?,
        check_blis_dim(dims[4], label)?,
    ))
}

/// Cursor walking 64-byte-aligned `f32` tensor slabs inside one `PVVEP08` tower member.
pub(super) struct MemberTensorCursor<'a> {
    bytes: &'a [u8],
    cursor: usize,
    member_idx: usize,
    tensor_idx: usize,
    verify: bool,
}

impl<'a> MemberTensorCursor<'a> {
    pub(super) const fn new(bytes: &'a [u8], member_idx: usize, verify: bool) -> Self {
        Self {
            bytes,
            cursor: 0,
            member_idx,
            tensor_idx: 0,
            verify,
        }
    }

    pub(super) const fn cursor(&self) -> usize {
        self.cursor
    }

    pub(super) const fn bytes_len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn next_f32(&mut self, numel: usize) -> Result<&'a [f32], PvvepError> {
        let raw_bytes = numel
            .checked_mul(4)
            .ok_or(PvvepError::InvalidDimensions("tensor bytes overflow"))?;
        let padded = align64_usize(raw_bytes)
            .ok_or(PvvepError::InvalidDimensions("tensor align64 overflow"))?;
        let end_raw = self
            .cursor
            .checked_add(raw_bytes)
            .ok_or(PvvepError::InvalidDimensions("tensor end overflow"))?;
        let end_pad = self
            .cursor
            .checked_add(padded)
            .ok_or(PvvepError::InvalidDimensions("tensor pad end overflow"))?;
        let raw_slice = self
            .bytes
            .get(self.cursor..end_raw)
            .ok_or(PvvepError::InvalidDimensions("tensor truncated"))?;
        let floats: &'a [f32] =
            bytemuck::try_cast_slice(raw_slice).map_err(|_| PvvepError::UnalignedBuffer {
                addr: raw_slice.as_ptr() as usize,
                required_align: 4,
            })?;
        if self.verify {
            for (elem_idx, &v) in floats.iter().enumerate() {
                if !v.is_finite() {
                    return Err(PvvepError::NonFiniteWeight {
                        member_idx: self.member_idx,
                        tensor_idx: self.tensor_idx,
                        elem_idx,
                    });
                }
            }
            let pad_slice = self
                .bytes
                .get(end_raw..end_pad)
                .ok_or(PvvepError::InvalidDimensions("tensor pad truncated"))?;
            if pad_slice.iter().any(|&b| b != 0) {
                return Err(PvvepError::NonZeroTailPadding {
                    member_idx: self.member_idx,
                    tensor_idx: self.tensor_idx,
                });
            }
        }
        self.cursor = end_pad;
        self.tensor_idx += 1;
        Ok(floats)
    }

    pub(super) fn next_linear(
        &mut self,
        out_dim: usize,
        in_dim: usize,
        has_bias: bool,
    ) -> Result<PvvepLinearView<'a>, PvvepError> {
        let count = out_dim
            .checked_mul(in_dim)
            .ok_or(PvvepError::InvalidDimensions("linear numel overflow"))?;
        let raw_w = self.next_f32(count)?;
        let n_full = (out_dim / 16) * 16;
        let panel_floats = n_full * in_dim;
        let (panel_raw, tail) = raw_w.split_at(panel_floats);
        let panels: &'a [[f32; 16]] = bytemuck::cast_slice(panel_raw);
        let bias = if has_bias {
            Some(self.next_f32(out_dim)?)
        } else {
            None
        };
        Ok(PvvepLinearView {
            panels,
            tail,
            bias,
            out_dim,
            in_dim,
        })
    }

    pub(super) fn next_ln(&mut self, width: usize) -> Result<PvvepLayerNormView<'a>, PvvepError> {
        let weight = self.next_f32(width)?;
        let bias = self.next_f32(width)?;
        Ok(PvvepLayerNormView { weight, bias })
    }

    pub(super) fn next_mpnn_layer(
        &mut self,
        d: usize,
        m: usize,
        ffn: usize,
        gb: usize,
    ) -> Result<PvvepLayerView<'a>, PvvepError> {
        Ok(PvvepLayerView {
            norm_node: self.next_ln(d)?,
            norm_edge: self.next_ln(d)?,
            w1_self: self.next_linear(m, d, true)?,
            w1_nbr: self.next_linear(m, d, false)?,
            w1_edge: self.next_linear(m, d, false)?,
            w2: self.next_linear(m, m, true)?,
            w3: self.next_linear(d, m, true)?,
            w_gate: self.next_linear(d, m, true)?,
            global_ctx_fc1: self.next_linear(gb, d * 2, true)?,
            global_ctx_ln: self.next_ln(gb)?,
            global_ctx_fc2: self.next_linear(d * 2, gb, true)?,
            norm_ffn: self.next_ln(d)?,
            ffn1: self.next_linear(ffn, d, true)?,
            ffn2: self.next_linear(d, ffn, true)?,
            norm_edge_node: self.next_ln(d)?,
            e1_self: self.next_linear(m, d, true)?,
            e1_nbr: self.next_linear(m, d, false)?,
            e1_edge: self.next_linear(m, d, false)?,
            e2: self.next_linear(d, m, true)?,
        })
    }
}

/// Validated `Struct3dTowerV4` hyperparameters extracted from [`super::pvvep08_format::RawPvvep08Header`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07Struct3dConfig {
    pub num_members: usize,
    pub hidden_dim: usize,
    pub msg_dim: usize,
    pub ffn_dim: usize,
    pub j_head_hidden: usize,
    pub global_ctx_bottleneck: usize,
    pub num_layers: usize,
    pub k_neighbors: usize,
    pub partner_k_neighbors: usize,
    pub max_partner_nodes: usize,
    pub node_in_dim: usize,
    pub edge_in_dim: usize,
    pub num_rbf: usize,
    pub max_rel_pos: usize,
    pub ln_eps: f32,
    pub rbf_d_min: f32,
    pub rbf_d_max: f32,
    pub partner_cutoff_angstrom: f32,
    pub payload_offset: usize,
    pub member_stride_bytes: usize,
}

impl Pvvep07Struct3dConfig {
    /// Total per-query edge slots (`k_neighbors + partner_k_neighbors`).
    #[inline]
    #[must_use]
    pub const fn total_k_neighbors(&self) -> usize {
        self.k_neighbors + self.partner_k_neighbors
    }
}

/// Shared non-Hopfield `EvoTowerV6` runtime/parser hyperparameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct EvoConfigCore {
    pub hidden_dim: usize,
    pub msg_dim: usize,
    pub ffn_dim: usize,
    pub j_head_hidden: usize,
    pub global_ctx_bottleneck: usize,
    pub num_layers: usize,
    pub node_in_dim: usize,
    pub edge_in_dim: usize,
    pub max_rel_pos: usize,
    pub j_low_rank: NonZeroU8,
    pub pssm_skip_hidden: usize,
    pub pssm_skip_eps: f32,
    pub pssm_skip_max_scale: f32,
    pub clade_skip_hidden: usize,
    pub clade_skip_max_scale: f32,
    pub boltz_skip_hidden: usize,
    pub boltz_skip_max_scale: f32,
    pub gauss_dca_skip: Option<Pvvep07GaussDcaSkipConfig>,
    pub ctmc_k: f32,
    pub ln_eps: f32,
}

/// Validated Arm B `GaussDCA` pairwise skip hyperparameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07GaussDcaSkipConfig {
    pub hidden: usize,
    pub max_scale: f32,
}

/// Zero-copy read-only view of one `Struct3dTowerV4` core member inside `PVVEP08`.
#[derive(Clone, Debug)]
pub struct Pvvep07Struct3dMemberView<'a> {
    pub node_proj: PvvepLinearView<'a>,
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub layers: Vec<PvvepLayerView<'a>>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub head_j2: PvvepLinearView<'a>,
    pub head_indel_hmm: PvvepLinearView<'a>,
    /// Frozen non-negative 3D buried backbone H-bond residual weights `[w_hb_del, w_hb_ins]`.
    pub indel_hb_weights: &'a [f32],
    pub head_ins_aa: PvvepLinearView<'a>,
}

/// Zero-copy view of `EvoTowerV6` low-rank reciprocal bilinear local Potts coupling head.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07LowRankCouplingView<'a> {
    pub rank: NonZeroU8,
    /// Double-centered AA factor matrix `[20, r]` (`20 * r` `f32`).
    pub u_dc: &'a [f32],
    /// `[r*(r+1)/2, j_head_hidden]` symmetric upper-triangle projection (with bias).
    pub head_c_sym: PvvepLinearView<'a>,
    /// `[r*(r-1)/2, j_head_hidden]` skew-symmetric strict upper-triangle projection (no bias).
    pub head_c_anti: Option<PvvepLinearView<'a>>,
}

/// Zero-copy view of `EvoTowerV6` Global Rank-`r_phy` Hopfield/RBM Potts mode.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07HopfieldHeadView<'a> {
    pub rank: NonZeroU8,
    /// `[20 * r_phy, hidden_dim]` per-site Hopfield factor projection (with bias).
    pub head_hopfield: PvvepLinearView<'a>,
    /// Post-softplus positive mode weights `[r_phy]`.
    pub hopfield_gamma: &'a [f32],
}

/// Zero-copy view of `EvoTowerV6` Discrete-$\Gamma_4$ Heterotachy Reversible CTMC skip.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07HeteroCtmcSkipView<'a> {
    /// Raw `[5]` softmax logits over the 5 phylogenetic identity shells.
    pub pssm_shell_logits: &'a [f32],
    /// `[pssm_skip_hidden, 10]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[1, pssm_skip_hidden]` gate MLP output layer.
    pub gate_fc2: PvvepLinearView<'a>,
    /// Row-major orthogonal eigenvectors `V [20, 20]` (`400` `f32`).
    pub ctmc_v: &'a [f32],
    /// Non-positive eigenvalues `lambda [20]` (`20` `f32`).
    pub ctmc_lambda: &'a [f32],
    /// Stationary distribution `pi [20]` (`20` `f32`).
    pub ctmc_pi: &'a [f32],
    /// Unit-mean Yang (1994) 4-category discrete Gamma rates `[4]` (`f32`).
    pub ctmc_gamma_rates: &'a [f32],
    /// Heterotachy time-scale vector `[tau_0, tau_jsd, tau_dh]` (`3` `f32`).
    pub ctmc_tau: &'a [f32],
}

/// Zero-copy view of `EvoTowerV6` signed 10-dim gated clade-jump/depth skip.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07CladeSkipView<'a> {
    /// `[clade_skip_hidden, 10]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[2, clade_skip_hidden]` gate MLP output layer (`[g_jump, g_depth]`).
    pub gate_fc2: PvvepLinearView<'a>,
}

/// Zero-copy view of `EvoTowerV6` non-negative 10-dim gated `Boltzmann-LOO (β=4,16) + E_ind` skip.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07BoltzSkipView<'a> {
    /// `[boltz_skip_hidden, 10]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[3, boltz_skip_hidden]` gate MLP output layer (`[g_b4, g_b16, g_eind]`).
    pub gate_fc2: PvvepLinearView<'a>,
}

/// Closed ADT for optional Arm B gated `GaussDCA` pairwise skip.
#[derive(Copy, Clone, Debug)]
pub enum Pvvep07GaussDcaSkipView<'a> {
    /// Arm A: no `GaussDCA` pairwise residual skip weights stored.
    Absent,
    /// Arm B: 10-dim site-gated James–Stein shrunk analytical `J_Gauss` residual skip.
    Enabled {
        /// `[gauss_dca_skip_hidden, 10]` gate MLP input layer.
        gate_fc1: PvvepLinearView<'a>,
        /// `[1, gauss_dca_skip_hidden]` gate MLP output layer.
        gate_fc2: PvvepLinearView<'a>,
    },
}

/// Borrowed non-Hopfield `EvoTowerV6` member view passed into shared kernel helpers.
#[derive(Copy, Clone, Debug)]
pub(super) struct EvoMemberCoreRef<'a> {
    pub node_proj: PvvepLinearView<'a>,
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub coupling_head: Pvvep07LowRankCouplingView<'a>,
    pub hetero_ctmc_skip: Pvvep07HeteroCtmcSkipView<'a>,
    pub clade_skip: Pvvep07CladeSkipView<'a>,
    pub boltz_skip: Pvvep07BoltzSkipView<'a>,
    pub gauss_dca_skip: Pvvep07GaussDcaSkipView<'a>,
}

/// Parsed `EvoTowerV6` member view with optional Global Hopfield head.
#[derive(Clone, Debug)]
pub(super) struct ParsedEvoMember<'a> {
    pub node_proj: PvvepLinearView<'a>,
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub layers: Vec<PvvepLayerView<'a>>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub coupling_head: Pvvep07LowRankCouplingView<'a>,
    pub hopfield_head: Option<Pvvep07HopfieldHeadView<'a>>,
    pub head_indel_hmm: PvvepLinearView<'a>,
    pub head_ins_aa: PvvepLinearView<'a>,
    pub hetero_ctmc_skip: Pvvep07HeteroCtmcSkipView<'a>,
    pub clade_skip: Pvvep07CladeSkipView<'a>,
    pub boltz_skip: Pvvep07BoltzSkipView<'a>,
    pub gauss_dca_skip: Pvvep07GaussDcaSkipView<'a>,
}

pub(super) fn add_tensor_bytes(acc: u64, numel: u64) -> Result<u64, PvvepError> {
    let raw = numel
        .checked_mul(4)
        .ok_or(PvvepError::InvalidDimensions("tensor bytes overflow"))?;
    let aligned = align64_u64(raw).ok_or(PvvepError::InvalidDimensions("align64 overflow"))?;
    acc.checked_add(aligned)
        .ok_or(PvvepError::InvalidDimensions("member stride overflow"))
}

pub(super) fn add_linear_bytes(
    acc: u64,
    out_d: u64,
    in_d: u64,
    has_bias: bool,
) -> Result<u64, PvvepError> {
    let w = out_d
        .checked_mul(in_d)
        .ok_or(PvvepError::InvalidDimensions("linear weight overflow"))?;
    let acc = add_tensor_bytes(acc, w)?;
    if has_bias {
        add_tensor_bytes(acc, out_d)
    } else {
        Ok(acc)
    }
}

fn add_ln_bytes(acc: u64, width: u64) -> Result<u64, PvvepError> {
    let acc = add_tensor_bytes(acc, width)?;
    add_tensor_bytes(acc, width)
}

#[derive(Copy, Clone)]
pub(super) struct BackboneDimsU64 {
    pub d: u64,
    pub m: u64,
    pub ffn: u64,
    pub jh: u64,
    pub gb: u64,
    pub num_layers: u32,
    pub node_in: u64,
    pub edge_in: u64,
}

pub(super) fn compute_mpnn_backbone_bytes_u64(dims: BackboneDimsU64) -> Result<u64, PvvepError> {
    let mut total = 0u64;
    total = add_linear_bytes(total, dims.d, dims.node_in, true)?;
    total = add_ln_bytes(total, dims.d)?;
    total = add_linear_bytes(total, dims.d, dims.edge_in, true)?;
    total = add_ln_bytes(total, dims.d)?;

    let two_d = dims
        .d
        .checked_mul(2)
        .ok_or(PvvepError::InvalidDimensions("2*d overflow"))?;
    for _ in 0..dims.num_layers {
        total = add_ln_bytes(total, dims.d)?;
        total = add_ln_bytes(total, dims.d)?;
        total = add_linear_bytes(total, dims.m, dims.d, true)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.m, dims.m, true)?;
        total = add_linear_bytes(total, dims.d, dims.m, true)?;
        total = add_linear_bytes(total, dims.d, dims.m, true)?;
        total = add_linear_bytes(total, dims.gb, two_d, true)?;
        total = add_ln_bytes(total, dims.gb)?;
        total = add_linear_bytes(total, two_d, dims.gb, true)?;
        total = add_ln_bytes(total, dims.d)?;
        total = add_linear_bytes(total, dims.ffn, dims.d, true)?;
        total = add_linear_bytes(total, dims.d, dims.ffn, true)?;
        total = add_ln_bytes(total, dims.d)?;
        total = add_linear_bytes(total, dims.m, dims.d, true)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.d, dims.m, true)?;
    }

    total = add_ln_bytes(total, dims.d)?;
    total = add_ln_bytes(total, dims.d)?;
    total = add_linear_bytes(total, NUM_AA_CHANNELS as u64, dims.d, true)?;
    total = add_linear_bytes(total, dims.jh, dims.d, true)?;
    Ok(total)
}

pub(super) fn parse_s3d_member_from_cursor<'a>(
    cur: &mut MemberTensorCursor<'a>,
    verify: bool,
    cfg: Pvvep07Struct3dConfig,
) -> Result<Pvvep07Struct3dMemberView<'a>, PvvepError> {
    let d = cfg.hidden_dim;
    let m = cfg.msg_dim;
    let ffn = cfg.ffn_dim;
    let jh = cfg.j_head_hidden;
    let gb = cfg.global_ctx_bottleneck;

    let node_proj = cur.next_linear(d, cfg.node_in_dim, true)?;
    let node_ln = cur.next_ln(d)?;
    let edge_proj = cur.next_linear(d, cfg.edge_in_dim, true)?;
    let edge_ln = cur.next_ln(d)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for _ in 0..cfg.num_layers {
        layers.push(cur.next_mpnn_layer(d, m, ffn, gb)?);
    }

    let out_node_ln = cur.next_ln(d)?;
    let out_edge_ln = cur.next_ln(d)?;
    let head_h = cur.next_linear(NUM_AA_CHANNELS, d, true)?;
    let head_j1 = cur.next_linear(jh, d, true)?;
    let head_j2 = cur.next_linear(NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, true)?;
    let head_indel_hmm = cur.next_linear(PVVEP07_NUM_INDEL_HMM_CHANNELS, d, true)?;
    let indel_hb_weights = cur.next_f32(PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS)?;
    if verify
        && indel_hb_weights
            .iter()
            .any(|&v| !v.is_finite() || v < 0.0_f32)
    {
        return Err(PvvepError::InvalidDimensions(
            "s3d indel_hb_weights must be finite >= 0",
        ));
    }
    let head_ins_aa = cur.next_linear(NUM_AA_CHANNELS, d, true)?;

    Ok(Pvvep07Struct3dMemberView {
        node_proj,
        node_ln,
        edge_proj,
        edge_ln,
        layers,
        out_node_ln,
        out_edge_ln,
        head_h,
        head_j1,
        head_j2,
        head_indel_hmm,
        indel_hb_weights,
        head_ins_aa,
    })
}

struct ParsedEvoV4Skips<'a> {
    hetero_ctmc: Pvvep07HeteroCtmcSkipView<'a>,
    clade: Pvvep07CladeSkipView<'a>,
    boltz: Pvvep07BoltzSkipView<'a>,
    gauss_dca: Pvvep07GaussDcaSkipView<'a>,
}

fn parse_evo_v4_skip_heads<'a>(
    cur: &mut MemberTensorCursor<'a>,
    cfg: EvoConfigCore,
    boltz_out_dim: usize,
    verify: bool,
) -> Result<ParsedEvoV4Skips<'a>, PvvepError> {
    let pssm_shell_logits = cur.next_f32(NUM_PHYLO_SHELLS_V4)?;
    let pssm_fc1 = cur.next_linear(cfg.pssm_skip_hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?;
    let pssm_fc2 = cur.next_linear(1, cfg.pssm_skip_hidden, true)?;
    let ctmc_v = cur.next_f32(NUM_AA_CHANNELS * NUM_AA_CHANNELS)?;
    let ctmc_lambda = cur.next_f32(NUM_AA_CHANNELS)?;
    let ctmc_pi = cur.next_f32(NUM_AA_CHANNELS)?;
    let ctmc_gamma_rates = cur.next_f32(PVVEP07_EVO_CTMC_NUM_GAMMA_RATES)?;
    let ctmc_tau = cur.next_f32(3)?;
    if verify {
        if ctmc_pi.iter().any(|&v| v <= 0.0) {
            return Err(PvvepError::InvalidDimensions(
                "ctmc_pi stationary distribution must be strictly positive",
            ));
        }
        if ctmc_lambda.iter().any(|&v| v > 1.0e-5) {
            return Err(PvvepError::InvalidDimensions(
                "ctmc_lambda eigenvalues must be non-positive (<= 1e-5)",
            ));
        }
        if ctmc_gamma_rates.iter().any(|&v| v <= 0.0) {
            return Err(PvvepError::InvalidDimensions(
                "ctmc_gamma_rates must be strictly positive",
            ));
        }
    }
    let hetero_ctmc = Pvvep07HeteroCtmcSkipView {
        pssm_shell_logits,
        gate_fc1: pssm_fc1,
        gate_fc2: pssm_fc2,
        ctmc_v,
        ctmc_lambda,
        ctmc_pi,
        ctmc_gamma_rates,
        ctmc_tau,
    };

    let clade = Pvvep07CladeSkipView {
        gate_fc1: cur.next_linear(cfg.clade_skip_hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?,
        gate_fc2: cur.next_linear(2, cfg.clade_skip_hidden, true)?,
    };
    let boltz = Pvvep07BoltzSkipView {
        gate_fc1: cur.next_linear(cfg.boltz_skip_hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?,
        gate_fc2: cur.next_linear(boltz_out_dim, cfg.boltz_skip_hidden, true)?,
    };
    let gauss_dca = if let Some(gdca_cfg) = cfg.gauss_dca_skip {
        let gate_fc1 = cur.next_linear(gdca_cfg.hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?;
        let gate_fc2 = cur.next_linear(1, gdca_cfg.hidden, true)?;
        Pvvep07GaussDcaSkipView::Enabled { gate_fc1, gate_fc2 }
    } else {
        Pvvep07GaussDcaSkipView::Absent
    };
    Ok(ParsedEvoV4Skips {
        hetero_ctmc,
        clade,
        boltz,
        gauss_dca,
    })
}

pub(super) fn parse_evo_member_core(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: EvoConfigCore,
    hopfield_rank: Option<NonZeroU8>,
    boltz_out_dim: usize,
) -> Result<ParsedEvoMember<'_>, PvvepError> {
    let mut cur = MemberTensorCursor::new(bytes, member_idx, verify);
    let d = cfg.hidden_dim;
    let m = cfg.msg_dim;
    let ffn = cfg.ffn_dim;
    let jh = cfg.j_head_hidden;
    let gb = cfg.global_ctx_bottleneck;

    let node_proj = cur.next_linear(d, cfg.node_in_dim, true)?;
    let node_ln = cur.next_ln(d)?;
    let edge_proj = cur.next_linear(d, cfg.edge_in_dim, true)?;
    let edge_ln = cur.next_ln(d)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for _ in 0..cfg.num_layers {
        layers.push(cur.next_mpnn_layer(d, m, ffn, gb)?);
    }

    let out_node_ln = cur.next_ln(d)?;
    let out_edge_ln = cur.next_ln(d)?;
    let head_h = cur.next_linear(NUM_AA_CHANNELS, d, true)?;
    let head_j1 = cur.next_linear(jh, d, true)?;

    let r = usize::from(cfg.j_low_rank.get());
    let sym_r = r * (r + 1) / 2;
    let anti_r = r * (r - 1) / 2;
    let u_dc = cur.next_f32(NUM_AA_CHANNELS * r)?;
    let head_c_sym = cur.next_linear(sym_r, jh, true)?;
    let head_c_anti = if anti_r > 0 {
        Some(cur.next_linear(anti_r, jh, false)?)
    } else {
        None
    };
    let coupling_head = Pvvep07LowRankCouplingView {
        rank: cfg.j_low_rank,
        u_dc,
        head_c_sym,
        head_c_anti,
    };

    let hopfield_head = if let Some(rank_nz) = hopfield_rank {
        let r_phy = usize::from(rank_nz.get());
        let head_hopfield = cur.next_linear(NUM_AA_CHANNELS * r_phy, d, true)?;
        let hopfield_gamma = cur.next_f32(r_phy)?;
        if verify && hopfield_gamma.iter().any(|&v| v < 0.0) {
            return Err(PvvepError::InvalidDimensions(
                "hopfield_gamma scales must be non-negative",
            ));
        }
        Some(Pvvep07HopfieldHeadView {
            rank: rank_nz,
            head_hopfield,
            hopfield_gamma,
        })
    } else {
        None
    };

    let head_indel_hmm = cur.next_linear(PVVEP07_NUM_INDEL_HMM_CHANNELS, d, true)?;
    let head_ins_aa = cur.next_linear(NUM_AA_CHANNELS, d, true)?;
    let skips = parse_evo_v4_skip_heads(&mut cur, cfg, boltz_out_dim, verify)?;

    if cur.cursor() != cur.bytes_len() {
        return Err(PvvepError::InvalidDimensions("evo member cursor != stride"));
    }

    Ok(ParsedEvoMember {
        node_proj,
        node_ln,
        edge_proj,
        edge_ln,
        layers,
        out_node_ln,
        out_edge_ln,
        head_h,
        head_j1,
        coupling_head,
        hopfield_head,
        head_indel_hmm,
        head_ins_aa,
        hetero_ctmc_skip: skips.hetero_ctmc,
        clade_skip: skips.clade,
        boltz_skip: skips.boltz,
        gauss_dca_skip: skips.gauss_dca,
    })
}

pub(super) struct SyntheticRng(pub(super) u64);

impl SyntheticRng {
    pub(super) fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit uniform mantissa (z >> 40) fits losslessly in IEEE-754 f32"
        )]
        let u = ((z >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    pub(super) fn push_f32_slab(buf: &mut Vec<u8>, vals: &[f32]) {
        buf.extend_from_slice(bytemuck::cast_slice(vals));
        let rem = buf.len() % PVVEP_ALIGN;
        if rem != 0 {
            buf.resize(buf.len() + (PVVEP_ALIGN - rem), 0u8);
        }
    }

    pub(super) fn push_lin(
        &mut self,
        buf: &mut Vec<u8>,
        out_d: usize,
        in_d: usize,
        has_bias: bool,
    ) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "Synthetic test layer widths (<= 4096) fit losslessly in f32"
        )]
        let scale = 0.05 / (in_d as f32).sqrt();
        let w: Vec<f32> = (0..out_d * in_d).map(|_| self.next_f32(scale)).collect();
        Self::push_f32_slab(buf, &w);
        if has_bias {
            let b: Vec<f32> = (0..out_d).map(|_| self.next_f32(0.02)).collect();
            Self::push_f32_slab(buf, &b);
        }
    }

    pub(super) fn push_ln(&mut self, buf: &mut Vec<u8>, width: usize) {
        let w = vec![1.0_f32; width];
        let b: Vec<f32> = (0..width).map(|_| self.next_f32(0.01)).collect();
        Self::push_f32_slab(buf, &w);
        Self::push_f32_slab(buf, &b);
    }

    pub(super) fn push_mpnn_layer(
        &mut self,
        payload: &mut Vec<u8>,
        hidden_dim: usize,
        msg_dim: usize,
        ffn_dim: usize,
        gb: usize,
    ) {
        self.push_ln(payload, hidden_dim);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, msg_dim, hidden_dim, true);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, msg_dim, msg_dim, true);
        self.push_lin(payload, hidden_dim, msg_dim, true);
        self.push_lin(payload, hidden_dim, msg_dim, true);
        self.push_lin(payload, gb, hidden_dim * 2, true);
        self.push_ln(payload, gb);
        self.push_lin(payload, hidden_dim * 2, gb, true);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, ffn_dim, hidden_dim, true);
        self.push_lin(payload, hidden_dim, ffn_dim, true);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, msg_dim, hidden_dim, true);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, hidden_dim, msg_dim, true);
    }
}

pub(super) fn push_synthetic_mpnn_backbone(
    rng: &mut SyntheticRng,
    payload: &mut Vec<u8>,
    d: usize,
    num_layers: usize,
    node_in_dim: usize,
    edge_in_dim: usize,
) {
    let m = d * 2;
    let ffn = d * 4;
    let jh = d * 2;
    let gb = 16usize;
    rng.push_lin(payload, d, node_in_dim, true);
    rng.push_ln(payload, d);
    rng.push_lin(payload, d, edge_in_dim, true);
    rng.push_ln(payload, d);
    for _ in 0..num_layers {
        rng.push_mpnn_layer(payload, d, m, ffn, gb);
    }
    rng.push_ln(payload, d);
    rng.push_ln(payload, d);
    rng.push_lin(payload, NUM_AA_CHANNELS, d, true);
    rng.push_lin(payload, jh, d, true);
}

pub(super) fn push_synthetic_hetero_ctmc(rng: &mut SyntheticRng, payload: &mut Vec<u8>) {
    let logits: Vec<f32> = (0..NUM_PHYLO_SHELLS_V4)
        .map(|_| rng.next_f32(0.15))
        .collect();
    SyntheticRng::push_f32_slab(payload, &logits);
    rng.push_lin(
        payload,
        PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN,
        PVVEP07_EVO_SKIP_GATE_IN_DIM,
        true,
    );
    rng.push_lin(payload, 1, PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN, true);

    // Exact reversible orthogonal Householder basis H mapping e_19 -> [1/sqrt(20); 20]
    let inv_sqrt_20 = (NUM_AA_CHANNELS as f64).sqrt().recip();
    let mut w = [-inv_sqrt_20; NUM_AA_CHANNELS];
    w[NUM_AA_CHANNELS - 1] += 1.0_f64;
    let w_norm_sq: f64 = w.iter().map(|v| v * v).sum();
    let mut v_mat = Vec::with_capacity(NUM_AA_CHANNELS * NUM_AA_CHANNELS);
    for r in 0..NUM_AA_CHANNELS {
        for c in 0..NUM_AA_CHANNELS {
            let eye = if r == c { 1.0_f64 } else { 0.0_f64 };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Orthogonal eigenvector entries in [-1, 1] intentionally stored as f32"
            )]
            let val = (eye - 2.0_f64 * w[r] * w[c] / w_norm_sq) as f32;
            v_mat.push(val);
        }
    }
    let mut lambda = Vec::with_capacity(NUM_AA_CHANNELS);
    for k in 0..(NUM_AA_CHANNELS - 1) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "k in 0..19 fits losslessly in f32"
        )]
        let lam = -2.0_f32 + 0.1_f32 * (k as f32);
        lambda.push(lam);
    }
    lambda.push(0.0_f32);
    let pi = vec![1.0_f32 / (NUM_AA_CHANNELS as f32); NUM_AA_CHANNELS];
    let gamma_rates = [0.25_f32, 0.75, 1.25, 1.75];
    let tau = [0.5_f32, 0.15, -0.1];
    SyntheticRng::push_f32_slab(payload, &v_mat);
    SyntheticRng::push_f32_slab(payload, &lambda);
    SyntheticRng::push_f32_slab(payload, &pi);
    SyntheticRng::push_f32_slab(payload, &gamma_rates);
    SyntheticRng::push_f32_slab(payload, &tau);
}
