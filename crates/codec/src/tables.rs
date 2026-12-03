//! Frozen Static Cumulative Distribution Function (CDF) Tables (`pvault_codec::tables`).
//!
//! Stored once globally in `.pvault` Section 0 Header (`<= 32 KB`, pinned in L1/L2 CPU cache)
//! and referenced implicitly via static biological contexts during per-record decoding.

use crate::rans::{RansDecodeLut, RansModel};
use pvault_core::delta::{CompactDeltaOp, CompactDeltaOpKind, DeltaOpArena};
use pvault_core::types::{DeltaOp, EntropyBin, RawSeqEntry, Residue, SequenceDelta};
use std::sync::OnceLock;

/// Operation tag indices (`0..4`).
pub const OP_MATCH: usize = 0;
pub const OP_SUB: usize = 1;
pub const OP_INS: usize = 2;
pub const OP_DEL: usize = 3;

/// Complete set of context-conditioned 12-bit rANS probability models stored in Section 0 Header.
/// Total size: `16,512` bytes (`< 32 KB`, fits comfortably in L1 data cache).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrozenStaticCdfTables {
    /// 1st-order Markov model for operation tags (`Match, Sub, Ins, Del`),
    /// conditioned on `prev_op: 0..4` and `id_bucket: 0..4` (`<60%, 60-79%, 80-94%, >=95%`).
    pub cdf_op_transition: [[RansModel<4>; 4]; 4],

    /// Encodes run lengths `1..=63` directly via rANS (symbols `0..=62`);
    /// symbol `63` indicates a byte-varint overflow suffix for runs `>= 64`.
    pub cdf_run_len: [[RansModel<64>; 4]; 4],

    /// 2D context model conditioning BLOSUM62 substitution rank (`0..=24`) on both the
    /// reference amino acid in the centroid (`0..26`) and the 2-bit quantized Shannon entropy
    /// of that centroid column (`0..4`).
    pub cdf_sub_rank: [[RansModel<25>; 4]; 26],

    /// 1st-order dipeptide Markov table for inserted loop residues (`prev_aa: 0..26`, `aa: 0..26`).
    pub cdf_ins_aa: [RansModel<26>; 26],

    /// Context model for 3D angular deltas conditioned on secondary structure (`Helix, Sheet, Loop, Turn`).
    pub cdf_torsion_delta: [RansModel<64>; 4],
}

const _: () = assert!(core::mem::size_of::<FrozenStaticCdfTables>() <= 32 * 1024);

/// Two-pass corpus trainer that accumulates empirical symbol transitions across aligned protein
/// clusters and normalizes them (with Laplace smoothing so zero-count transitions have `freq >= 1`)
/// into `FrozenStaticCdfTables`.
pub struct CorpusTrainer {
    pub op_transition: [[[u64; 4]; 4]; 4],
    pub run_len: [[[u64; 64]; 4]; 4],
    pub sub_rank: Vec<[[u64; 25]; 4]>,
    pub ins_aa: [[u64; 26]; 26],
    pub torsion_delta: [[u64; 64]; 4],
}

impl Default for CorpusTrainer {
    fn default() -> Self {
        Self::new()
    }
}

impl CorpusTrainer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            op_transition: [[[0; 4]; 4]; 4],
            run_len: [[[0; 64]; 4]; 4],
            sub_rank: vec![[[0; 25]; 4]; 26],
            ins_aa: [[0; 26]; 26],
            torsion_delta: [[0; 64]; 4],
        }
    }

    /// Accumulates empirical transition counts from a single member sequence's `SequenceDelta`.
    pub fn observe_delta(
        &mut self,
        centroid: &[Residue],
        col_entropy_bins: &[EntropyBin],
        pct_id_to_centroid: u8,
        delta: &SequenceDelta,
    ) {
        let id_bucket = RawSeqEntry::pct_id_to_bucket(pct_id_to_centroid);
        let mut prev_op = OP_MATCH;
        let mut c_pos = usize::from(delta.start_pos);

        for op in &delta.ops {
            let (op_tag, run) = match op {
                DeltaOp::Match { len } => (OP_MATCH, len.get() as usize),
                DeltaOp::Substitute { ranks } => (OP_SUB, ranks.len()),
                DeltaOp::Insert { residues } => (OP_INS, residues.len()),
                DeltaOp::Delete { len } => (OP_DEL, len.get() as usize),
            };

            self.op_transition[prev_op][id_bucket][op_tag] += 1;
            let len_sym = (run.saturating_sub(1)).min(63);
            self.run_len[op_tag][id_bucket][len_sym] += 1;

            match op {
                DeltaOp::Match { len } | DeltaOp::Delete { len } => {
                    c_pos += len.get() as usize;
                }
                DeltaOp::Substitute { ranks } => {
                    for &rank in ranks {
                        if let Some(&ref_aa) = centroid.get(c_pos) {
                            let ent_bin = col_entropy_bins
                                .get(c_pos)
                                .copied()
                                .unwrap_or(EntropyBin::Conserved)
                                .as_usize();
                            self.sub_rank[ref_aa.as_usize()][ent_bin][rank.as_usize()] += 1;
                        }
                        c_pos += 1;
                    }
                }
                DeltaOp::Insert { residues } => {
                    let mut prev_aa = if c_pos > 0 {
                        centroid.get(c_pos - 1).copied().unwrap_or(Residue::A)
                    } else {
                        centroid.first().copied().unwrap_or(Residue::A)
                    };
                    for &res in residues {
                        self.ins_aa[prev_aa.as_usize()][res.as_usize()] += 1;
                        prev_aa = res;
                    }
                }
            }

            prev_op = op_tag;
        }
    }

    /// Accumulates empirical transition counts from a slice of [`CompactDeltaOp`]s backed by `arena`.
    pub fn observe_compact_delta_ops(
        &mut self,
        centroid: &[Residue],
        col_entropy_bins: &[EntropyBin],
        pct_id_to_centroid: u8,
        ops: &[CompactDeltaOp],
        arena: &DeltaOpArena,
    ) {
        let id_bucket = RawSeqEntry::pct_id_to_bucket(pct_id_to_centroid);
        for op in ops {
            let op_tag = op.kind.as_usize();
            let prev_op = op.prev_op.as_usize();
            let run = usize::from(op.run_len.get());
            let mut c_pos = usize::from(op.c_pos);

            self.op_transition[prev_op][id_bucket][op_tag] += 1;
            let len_sym = (run.saturating_sub(1)).min(63);
            self.run_len[op_tag][id_bucket][len_sym] += 1;

            if op.kind == CompactDeltaOpKind::Substitute {
                let pay_start = op.payload_offset as usize;
                let ranks = &arena.sub_ranks[pay_start..pay_start + run];
                for &rank in ranks {
                    if let Some(&ref_aa) = centroid.get(c_pos) {
                        let ent_bin = col_entropy_bins
                            .get(c_pos)
                            .copied()
                            .unwrap_or(EntropyBin::Conserved)
                            .as_usize();
                        self.sub_rank[ref_aa.as_usize()][ent_bin][rank.as_usize()] += 1;
                    }
                    c_pos += 1;
                }
            } else if op.kind == CompactDeltaOpKind::Insert {
                let pay_start = op.payload_offset as usize;
                let residues = &arena.ins_residues[pay_start..pay_start + run];
                let mut prev_aa = if c_pos > 0 {
                    centroid.get(c_pos - 1).copied().unwrap_or(Residue::A)
                } else {
                    centroid.first().copied().unwrap_or(Residue::A)
                };
                for &res in residues {
                    self.ins_aa[prev_aa.as_usize()][res.as_usize()] += 1;
                    prev_aa = res;
                }
            }
        }
    }

    /// Finalizes the accumulated counts into a normalized `FrozenStaticCdfTables` instance.
    #[must_use]
    pub fn build(&self) -> FrozenStaticCdfTables {
        let mut cdf_op_transition = [[RansModel::<4>::from_counts(&[1; 4]); 4]; 4];
        for (prev, row) in cdf_op_transition.iter_mut().enumerate() {
            for (b, cell) in row.iter_mut().enumerate() {
                *cell = RansModel::from_counts(&self.op_transition[prev][b]);
            }
        }

        let mut cdf_run_len = [[RansModel::<64>::from_counts(&[1; 64]); 4]; 4];
        for (op, row) in cdf_run_len.iter_mut().enumerate() {
            for (b, cell) in row.iter_mut().enumerate() {
                *cell = RansModel::from_counts(&self.run_len[op][b]);
            }
        }

        let mut cdf_sub_rank = [[RansModel::<25>::from_counts(&[1; 25]); 4]; 26];
        for (aa, row) in cdf_sub_rank.iter_mut().enumerate() {
            for (e, cell) in row.iter_mut().enumerate() {
                *cell = RansModel::from_counts(&self.sub_rank[aa][e]);
            }
        }

        let mut cdf_ins_aa = [RansModel::<26>::from_counts(&[1; 26]); 26];
        for (prev_aa, cell) in cdf_ins_aa.iter_mut().enumerate() {
            *cell = RansModel::from_counts(&self.ins_aa[prev_aa]);
        }

        let mut cdf_torsion_delta = [RansModel::<64>::from_counts(&[1; 64]); 4];
        for (ss, cell) in cdf_torsion_delta.iter_mut().enumerate() {
            *cell = RansModel::from_counts(&self.torsion_delta[ss]);
        }

        FrozenStaticCdfTables {
            cdf_op_transition,
            cdf_run_len,
            cdf_sub_rank,
            cdf_ins_aa,
            cdf_torsion_delta,
        }
    }

    /// Initializes a `CorpusTrainer` pre-seeded with the normalized frequency weights from
    /// [`FrozenStaticCdfTables::default_biological_ref`] scaled by `weight_scale` (`>= 1`).
    #[must_use]
    pub fn from_default_biological_priors(weight_scale: u32) -> Self {
        let scale = u64::from(weight_scale.max(1));
        let mut trainer = Self::default();
        let default_tables = FrozenStaticCdfTables::default_biological_ref();
        for prev in 0..4 {
            for b in 0..4 {
                for op in 0..4 {
                    trainer.op_transition[prev][b][op] =
                        u64::from(default_tables.cdf_op_transition[prev][b].freq[op]) * scale;
                }
            }
        }
        for op in 0..4 {
            for b in 0..4 {
                for s in 0..64 {
                    trainer.run_len[op][b][s] =
                        u64::from(default_tables.cdf_run_len[op][b].freq[s]) * scale;
                }
            }
        }
        for aa in 0..26 {
            for e in 0..4 {
                for r in 0..25 {
                    trainer.sub_rank[aa][e][r] =
                        u64::from(default_tables.cdf_sub_rank[aa][e].freq[r]) * scale;
                }
            }
        }
        for prev_aa in 0..26 {
            for aa in 0..26 {
                trainer.ins_aa[prev_aa][aa] =
                    u64::from(default_tables.cdf_ins_aa[prev_aa].freq[aa]) * scale;
            }
        }
        for ss in 0..4 {
            for bin in 0..64 {
                trainer.torsion_delta[ss][bin] =
                    u64::from(default_tables.cdf_torsion_delta[ss].freq[bin]) * scale;
            }
        }
        trainer
    }
}

impl FrozenStaticCdfTables {
    /// Returns a biologically calibrated default static CDF table reflecting realistic
    /// homologous protein family priors:
    /// - Match vs Substitute/Insert/Delete transitions conditioned on `id_bucket` (`<60%, 60-79%, 80-94%, >=95%`),
    /// - Exponentially decaying run-length distributions for substitutions/indels and long match runs,
    /// - Strongly peaked BLOSUM62 rank 0..5 probabilities conditioned on column entropy bin `0..4`,
    /// - Natural Swiss-Prot amino acid background frequencies for loop insertions,
    /// - Peaked zig-zag folded torsion delta distribution around 0 degrees.
    #[must_use]
    pub fn default_biological() -> Self {
        let mut trainer = CorpusTrainer::new();

        // 1. Calibrate op_transition[prev_op][id_bucket][next_op]
        // Note: Consecutive identical ops (e.g., Match -> Match) are merged by extract_delta,
        // so `prev_op == next_op` only occurs at the very first op (`prev_op = OP_MATCH`, `next_op = OP_MATCH`).
        for id_bucket in 0..4 {
            let (match_w, sub_w, ins_w, del_w) = match id_bucket {
                0 => (450, 420, 65, 65), // <60% identity
                1 => (620, 300, 40, 40), // 60-79% identity
                2 => (780, 180, 20, 20), // 80-94% identity
                _ => (900, 85, 8, 7),    // >=95% identity
            };
            // From initial state (prev_op = OP_MATCH): either first op is Match, or after Match comes Sub/Ins/Del
            trainer.op_transition[OP_MATCH][id_bucket] = [80, sub_w, ins_w, del_w];
            // After Sub/Ins/Del, returning to Match is overwhelmingly most likely
            trainer.op_transition[OP_SUB][id_bucket] = [match_w, 1, ins_w / 2 + 1, del_w / 2 + 1];
            trainer.op_transition[OP_INS][id_bucket] = [match_w, sub_w / 3 + 1, 1, del_w / 4 + 1];
            trainer.op_transition[OP_DEL][id_bucket] = [match_w, sub_w / 3 + 1, ins_w / 4 + 1, 1];
        }

        // 2. Calibrate run_len[op][id_bucket][len_sym]
        for id_bucket in 0..4 {
            for s in 0..64 {
                let len = (s + 1) as u64;
                // Match runs can be anywhere from 1 to 64+, longer in higher id_bucket
                let match_weight = match id_bucket {
                    0 => 1200 / (len + 2),
                    1 => 1200 / (len + 4),
                    2 => 1200 / (len + 8),
                    _ => 1200 / (len + 16),
                };
                trainer.run_len[OP_MATCH][id_bucket][s] = match_weight.max(2);

                // Substitution runs are predominantly 1..=5 residues
                let sub_weight = if len == 1 {
                    2400
                } else if len == 2 {
                    600
                } else if len <= 6 {
                    250 / (len * len)
                } else {
                    1
                };
                trainer.run_len[OP_SUB][id_bucket][s] = sub_weight.max(1);

                // Insertion and deletion runs follow power-law gap length distribution
                let indel_weight = 1600 / (len * len);
                trainer.run_len[OP_INS][id_bucket][s] = indel_weight.max(1);
                trainer.run_len[OP_DEL][id_bucket][s] = indel_weight.max(1);
            }
            // Boost overflow symbol 63 for long match runs in high-identity clusters
            trainer.run_len[OP_MATCH][id_bucket][63] = (20 * (id_bucket as u64 + 1)).max(10);
        }

        // 3. Calibrate sub_rank[ref_aa][entropy_bin][rank]
        // Rank 0..19 are canonical substitutions ordered by BLOSUM62 score; 20..24 are ambiguous codes.
        for aa_slot in &mut trainer.sub_rank {
            for (ent_bin, bin_slot) in aa_slot.iter_mut().enumerate() {
                for (r, rank_slot) in bin_slot.iter_mut().enumerate() {
                    let w = if r >= 20 {
                        1
                    } else {
                        // Lower column entropy -> much sharper concentration on conservative ranks 0..3
                        let decay = match ent_bin {
                            0 => (r as u64 + 1).pow(3),
                            1 => (r as u64 + 1).pow(2) * 2,
                            2 => (r as u64 + 2).pow(2),
                            _ => (r as u64 + 3) * 4,
                        };
                        (4000 / decay).max(2)
                    };
                    *rank_slot = w;
                }
            }
        }

        // 4. Calibrate ins_aa[prev_aa][aa] (canonical 0..20 frequent, extended 20..26 rare)
        // Approximate natural amino acid background weights (L, A, G, V, E, S, I, K, D, T, R, P, N, F, Q, Y, M, H, C, W)
        let bg_weights: [u64; 26] = [
            82, 14, 54, 67, 39, 71, 23, 59, 58, 96, // A, C, D, E, F, G, H, I, K, L
            24, 41, 47, 39, 55, 66, 53, 68, 11, 29, // M, N, P, Q, R, S, T, V, W, Y
            1, 1, 1, 1, 1, 2, // B, Z, J, U, O, X
        ];
        trainer.ins_aa.fill(bg_weights);

        // 5. Calibrate torsion_delta[ss][folded_bin]
        for (ss, ss_slot) in trainer.torsion_delta.iter_mut().enumerate() {
            for (bin, bin_slot) in ss_slot.iter_mut().enumerate() {
                let b = bin as u64;
                let w = match ss {
                    0 | 1 => 3000 / ((b + 1).pow(2)), // Helix / Sheet: tight thermal fluctuations
                    _ => 2000 / (b + 2),              // Loop / Turn: broader angular variance
                };
                *bin_slot = w.max(1);
            }
        }

        trainer.build()
    }

    /// Precomputes direct $O(1)$ 12-bit (`4096`-entry) slot-to-symbol lookup tables
    /// for all 166 sequence-delta rANS context models (`680 KiB` total, fits in L2 cache).
    #[must_use]
    pub fn build_decode_luts(&self) -> Box<StaticDecodeLutTables> {
        StaticDecodeLutTables::from_cdf_tables(self)
    }

    /// Returns a process-wide cached reference to `default_biological()`.
    #[must_use]
    pub fn default_biological_ref() -> &'static Self {
        static DEFAULT_TABLES: OnceLock<FrozenStaticCdfTables> = OnceLock::new();
        DEFAULT_TABLES.get_or_init(Self::default_biological)
    }

    /// Returns the process-wide cached `StaticDecodeLutTables` for `default_biological()`.
    #[must_use]
    pub fn default_decode_luts() -> &'static StaticDecodeLutTables {
        static DEFAULT_LUTS: OnceLock<Box<StaticDecodeLutTables>> = OnceLock::new();
        DEFAULT_LUTS.get_or_init(|| Self::default_biological_ref().build_decode_luts())
    }
}

/// Precomputed $O(1)$ 12-bit (`4096`-entry) decode slot lookup tables for all
/// context-conditioned rANS models in `FrozenStaticCdfTables`.
///
/// Total footprint: `(16 + 16 + 104 + 26 + 4) * 4096 B = 680 KiB` (fits in L2 cache).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticDecodeLutTables {
    pub lut_op_transition: Box<[[RansDecodeLut; 4]]>,
    pub lut_run_len: Box<[[RansDecodeLut; 4]]>,
    pub lut_sub_rank: Box<[[RansDecodeLut; 4]]>,
    pub lut_ins_aa: Box<[RansDecodeLut]>,
    pub lut_torsion_delta: Box<[RansDecodeLut]>,
}

impl StaticDecodeLutTables {
    /// Materializes direct 4,096-entry slot-to-symbol lookup tables on the heap for every
    /// probability distribution in `tables`.
    #[must_use]
    pub fn from_cdf_tables(tables: &FrozenStaticCdfTables) -> Box<Self> {
        let lut_op_transition: Box<[[RansDecodeLut; 4]]> = (0..4)
            .map(|prev| {
                core::array::from_fn(|b| {
                    RansDecodeLut::from_model(&tables.cdf_op_transition[prev][b])
                })
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let lut_run_len: Box<[[RansDecodeLut; 4]]> = (0..4)
            .map(|op| {
                core::array::from_fn(|b| RansDecodeLut::from_model(&tables.cdf_run_len[op][b]))
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let lut_sub_rank: Box<[[RansDecodeLut; 4]]> = (0..26)
            .map(|aa| {
                core::array::from_fn(|e| RansDecodeLut::from_model(&tables.cdf_sub_rank[aa][e]))
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let lut_ins_aa: Box<[RansDecodeLut]> = (0..26)
            .map(|prev_aa| RansDecodeLut::from_model(&tables.cdf_ins_aa[prev_aa]))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let lut_torsion_delta: Box<[RansDecodeLut]> = (0..4)
            .map(|ss| RansDecodeLut::from_model(&tables.cdf_torsion_delta[ss]))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Box::new(Self {
            lut_op_transition,
            lut_run_len,
            lut_sub_rank,
            lut_ins_aa,
            lut_torsion_delta,
        })
    }
}
