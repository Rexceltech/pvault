//! Published `CoCoPUTs` Host Codon-Usage Tables (Alexaki et al. 2019, *J. Mol. Biol.*) &
//! Sharp & Li (1987) Codon Adaptation Index (`CAI`) Evaluator (`pvault_core::dna::codon_tables`).
//!
//! All 6 host frequency and relative-adaptiveness tables are packed in `.rodata` (`1,536 B` total)
//! with compile-time verification that every sense codon has strictly positive weight `w_i > 0`
//! (`INV-DNA-CODON-OPT-1`, `INV-DNA-SCI-FIDELITY-4`).

use super::transl_tables::{
    AA_SYNONYM_COUNT, AA_SYNONYMOUS_CODONS, CODON_IDX_ATG, CODON_IDX_TAA, CODON_IDX_TGA,
    CODON_IDX_TGG, CODON_STOP_BYTE, DnaTranslTable, TRANSL_TABLE_1, canonical_aa_index_const,
    encode_codon, is_stop_codon,
};
use crate::biophysics::EffectiveExpressionHost;
use crate::types::Residue;
use serde::{Deserialize, Serialize};

/// Rare-codon relative adaptiveness threshold (`w_i < 0.20`, i.e. `w_q10000 < 2000`).
pub const RARE_CODON_WEIGHT_Q10000: u16 = 2_000;

/// Closed 1-byte expression host codon-usage table selector (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DnaCodonHost {
    /// *Escherichia coli* str. K-12 substr. MG1655 (NCBI `TaxID` 511145, prokaryotic).
    #[default]
    EColiK12 = 1,
    /// *Homo sapiens* / HEK293 (NCBI `TaxID` 9606, eukaryotic mammalian).
    Hek293 = 2,
    /// *Cricetulus griseus* / CHO (NCBI `TaxID` 10029, eukaryotic mammalian).
    Cho = 3,
    /// *Spodoptera frugiperda* / Sf9 (NCBI `TaxID` 7108, eukaryotic insect).
    Sf9 = 4,
    /// *Saccharomyces cerevisiae* S288C (NCBI `TaxID` 559292, eukaryotic yeast).
    SCerevisiae = 5,
    /// *Komagataella phaffii* / *Pichia pastoris* GS115 (NCBI `TaxID` 644223, eukaryotic yeast).
    PPastoris = 6,
}

const _: () = assert!(core::mem::size_of::<DnaCodonHost>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DnaCodonHost>>() == 1);

impl DnaCodonHost {
    /// All 6 supported `CoCoPUTs` expression hosts in canonical order.
    pub const ALL: [Self; 6] = [
        Self::EColiK12,
        Self::Hek293,
        Self::Cho,
        Self::Sf9,
        Self::SCerevisiae,
        Self::PPastoris,
    ];

    /// Zero-based table index (`0..6`) into [`COCOPUTS_FREQ_Q10`] and [`COCOPUTS_WEIGHTS_Q10000`].
    #[inline]
    #[must_use]
    pub const fn table_idx(self) -> usize {
        (self as usize) - 1
    }

    /// Canonical lowercase `snake_case` wire token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EColiK12 => "e_coli_k12",
            Self::Hek293 => "hek293",
            Self::Cho => "cho",
            Self::Sf9 => "sf9",
            Self::SCerevisiae => "s_cerevisiae",
            Self::PPastoris => "p_pastoris",
        }
    }

    /// Human-readable display label for GenBank/CSV/UI annotations.
    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::EColiK12 => "E. coli K-12",
            Self::Hek293 => "HEK293 (Human)",
            Self::Cho => "CHO (Hamster)",
            Self::Sf9 => "Sf9 (Insect)",
            Self::SCerevisiae => "S. cerevisiae",
            Self::PPastoris => "P. pastoris",
        }
    }

    /// Returns `true` iff this host is prokaryotic (*E. coli*).
    #[inline]
    #[must_use]
    pub const fn is_prokaryotic(self) -> bool {
        matches!(self, Self::EColiK12)
    }

    /// Default NCBI translation table for this codon host.
    #[inline]
    #[must_use]
    pub const fn default_transl_table(self) -> DnaTranslTable {
        if self.is_prokaryotic() {
            DnaTranslTable::Bacterial11
        } else {
            DnaTranslTable::Standard1
        }
    }

    /// Preferred termination codon (`TAA` for *E. coli*/insect/yeast; `TGA` for mammalian HEK293/CHO).
    #[inline]
    #[must_use]
    pub const fn preferred_stop_codon(self) -> u8 {
        match self {
            Self::Hek293 | Self::Cho => CODON_IDX_TGA,
            Self::EColiK12 | Self::Sf9 | Self::SCerevisiae | Self::PPastoris => CODON_IDX_TAA,
        }
    }

    /// Target coding GC percentage band `(min_pct, ideal_pct, max_pct)` compatible with Twist/IDT
    /// synthesis (`25..=65%`) and native host mRNA composition.
    #[inline]
    #[must_use]
    pub const fn target_gc_band(self) -> (f32, f32, f32) {
        match self {
            Self::EColiK12 => (45.0, 51.0, 58.0),
            Self::Hek293 => (46.0, 54.0, 60.0),
            Self::Cho => (46.0, 53.0, 60.0),
            Self::Sf9 => (42.0, 49.0, 56.0),
            Self::SCerevisiae => (36.0, 42.0, 50.0),
            Self::PPastoris => (38.0, 44.0, 52.0),
        }
    }

    /// Maps an audit [`EffectiveExpressionHost`] onto its canonical default `CoCoPUTs` host table.
    #[inline]
    #[must_use]
    pub const fn from_effective_host(host: EffectiveExpressionHost) -> Self {
        match host {
            EffectiveExpressionHost::EColi => Self::EColiK12,
            EffectiveExpressionHost::Mammalian | EffectiveExpressionHost::Unspecified => {
                Self::Hek293
            }
            EffectiveExpressionHost::Insect => Self::Sf9,
            EffectiveExpressionHost::Yeast => Self::SCerevisiae,
        }
    }

    /// Strict parser accepting canonical wire tokens and common host aliases (`e_coli`, `mammalian`,
    /// `insect`, `yeast`, `human`, `pichia`).
    #[must_use]
    pub fn from_str_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "e_coli_k12" | "e_coli" | "ecoli" | "ecoli_k12" => Some(Self::EColiK12),
            "hek293" | "human" | "mammalian" | "h_sapiens" => Some(Self::Hek293),
            "cho" | "hamster" | "c_griseus" => Some(Self::Cho),
            "sf9" | "insect" | "s_frugiperda" => Some(Self::Sf9),
            "s_cerevisiae" | "yeast" | "scerevisiae" => Some(Self::SCerevisiae),
            "p_pastoris" | "pichia" | "k_phaffii" | "ppastoris" => Some(Self::PPastoris),
            _ => None,
        }
    }

    /// Relative adaptiveness `w_i * 10_000` (`1..=10_000` for sense codons, `0` for stops).
    #[inline]
    #[must_use]
    pub const fn weight_q10000(self, codon_idx: u8) -> u16 {
        if codon_idx >= 64 {
            return 0;
        }
        COCOPUTS_WEIGHTS_Q10000[self.table_idx()][codon_idx as usize]
    }

    /// Relative adaptiveness `w_i` in `(0.0, 1.0]` for sense codons (`0.0` for stops).
    #[inline]
    #[must_use]
    pub fn weight(self, codon_idx: u8) -> f64 {
        f64::from(self.weight_q10000(codon_idx)) * 1e-4
    }

    /// Returns `true` iff `codon_idx` is a rare sense codon (`w_i < 0.20`) in this host.
    #[inline]
    #[must_use]
    pub const fn is_rare_codon(self, codon_idx: u8) -> bool {
        if codon_idx >= 64 || is_stop_codon(codon_idx) {
            return false;
        }
        self.weight_q10000(codon_idx) < RARE_CODON_WEIGHT_Q10000
    }

    /// Returns the #1 highest-weight synonymous 6-bit codon index for canonical `res`.
    #[inline]
    #[must_use]
    pub const fn top_codon_for_residue(self, res: Residue) -> Option<u8> {
        let aa_idx = res.as_u8() as usize;
        if aa_idx >= 20 {
            return None;
        }
        Some(TOP_CODON_BY_HOST_AA[self.table_idx()][aa_idx])
    }
}

/// Published `CoCoPUTs` (Alexaki et al. 2019, *J. Mol. Biol.* 431:2434–2441) codon usage frequencies
/// per 1,000 codons scaled by `10` (`768 B` `.rodata`), ordered in NCBI TCAG order (`TTT..GGG`).
///
/// Hosts:
/// 0. `EColiK12` (*E. coli* K-12 MG1655, `TaxID` 511145)
/// 1. `Hek293` (*Homo sapiens*, `TaxID` 9606)
/// 2. `Cho` (*Cricetulus griseus*, `TaxID` 10029)
/// 3. `Sf9` (*Spodoptera frugiperda*, `TaxID` 7108)
/// 4. `SCerevisiae` (*Saccharomyces cerevisiae* S288C, `TaxID` 559292)
/// 5. `PPastoris` (*Komagataella phaffii* / *Pichia pastoris*, `TaxID` 644223)
pub const COCOPUTS_FREQ_Q10: [[u16; 64]; 6] = [
    // 0: E. coli K-12 MG1655 (CoCoPUTs TaxID 511145)
    [
        224, 166, 139, 137, // TTT TTC TTA TTG
        85, 86, 72, 89, // TCT TCC TCA TCG
        162, 122, 20, 2, // TAT TAC TAA TAG
        52, 65, 9, 152, // TGT TGC TGA TGG
        110, 111, 39, 526, // CTT CTC CTA CTG
        70, 55, 84, 232, // CCT CCC CCA CCG
        129, 97, 153, 288, // CAT CAC CAA CAG
        209, 220, 36, 54, // CGT CGC CGA CGG
        303, 251, 44, 278, // ATT ATC ATA ATG
        90, 234, 71, 144, // ACT ACC ACA ACG
        177, 217, 336, 103, // AAT AAC AAA AAG
        88, 161, 21, 12, // AGT AGC AGA AGG
        183, 153, 109, 263, // GTT GTC GTA GTG
        153, 255, 202, 336, // GCT GCC GCA GCG
        322, 191, 395, 178, // GAT GAC GAA GAG
        248, 296, 80, 111, // GGT GGC GGA GGG
    ],
    // 1: Homo sapiens / HEK293 (CoCoPUTs TaxID 9606)
    [
        176, 203, 77, 129, // TTT TTC TTA TTG
        152, 177, 122, 44, // TCT TCC TCA TCG
        122, 153, 10, 8, // TAT TAC TAA TAG
        106, 126, 16, 132, // TGT TGC TGA TGG
        132, 196, 72, 396, // CTT CTC CTA CTG
        175, 198, 169, 69, // CCT CCC CCA CCG
        109, 151, 123, 342, // CAT CAC CAA CAG
        45, 104, 62, 114, // CGT CGC CGA CGG
        160, 208, 75, 220, // ATT ATC ATA ATG
        131, 189, 151, 61, // ACT ACC ACA ACG
        170, 191, 244, 319, // AAT AAC AAA AAG
        121, 195, 122, 120, // AGT AGC AGA AGG
        110, 145, 71, 281, // GTT GTC GTA GTG
        184, 277, 158, 74, // GCT GCC GCA GCG
        218, 251, 290, 396, // GAT GAC GAA GAG
        108, 222, 165, 165, // GGT GGC GGA GGG
    ],
    // 2: Cricetulus griseus / CHO (CoCoPUTs TaxID 10029)
    [
        192, 206, 65, 136, // TTT TTC TTA TTG
        158, 176, 112, 41, // TCT TCC TCA TCG
        126, 160, 8, 6, // TAT TAC TAA TAG
        104, 122, 15, 128, // TGT TGC TGA TGG
        132, 196, 71, 405, // CTT CTC CTA CTG
        179, 193, 168, 60, // CCT CCC CCA CCG
        104, 149, 115, 345, // CAT CAC CAA CAG
        52, 99, 66, 113, // CGT CGC CGA CGG
        169, 226, 69, 228, // ATT ATC ATA ATG
        136, 196, 153, 56, // ACT ACC ACA ACG
        170, 199, 241, 346, // AAT AAC AAA AAG
        122, 188, 116, 115, // AGT AGC AGA AGG
        113, 153, 74, 294, // GTT GTC GTA GTG
        201, 267, 162, 65, // GCT GCC GCA GCG
        228, 262, 283, 408, // GAT GAC GAA GAG
        118, 223, 168, 157, // GGT GGC GGA GGG
    ],
    // 3: Spodoptera frugiperda / Sf9 (CoCoPUTs TaxID 7108)
    [
        164, 228, 92, 156, // TTT TTC TTA TTG
        122, 156, 114, 78, // TCT TCC TCA TCG
        138, 186, 14, 7, // TAT TAC TAA TAG
        94, 128, 11, 124, // TGT TGC TGA TGG
        136, 172, 94, 268, // CTT CTC CTA CTG
        142, 162, 152, 86, // CCT CCC CCA CCG
        108, 146, 164, 224, // CAT CAC CAA CAG
        126, 148, 72, 66, // CGT CGC CGA CGG
        206, 254, 108, 242, // ATT ATC ATA ATG
        146, 186, 152, 84, // ACT ACC ACA ACG
        196, 248, 274, 342, // AAT AAC AAA AAG
        112, 148, 134, 86, // AGT AGC AGA AGG
        166, 178, 112, 224, // GTT GTC GTA GTG
        214, 248, 168, 96, // GCT GCC GCA GCG
        274, 248, 326, 318, // GAT GAC GAA GAG
        192, 214, 176, 84, // GGT GGC GGA GGG
    ],
    // 4: Saccharomyces cerevisiae S288C (CoCoPUTs TaxID 559292)
    [
        261, 184, 262, 272, // TTT TTC TTA TTG
        235, 142, 187, 86, // TCT TCC TCA TCG
        188, 148, 11, 5, // TAT TAC TAA TAG
        81, 48, 7, 104, // TGT TGC TGA TGG
        123, 54, 134, 105, // CTT CTC CTA CTG
        135, 68, 183, 53, // CCT CCC CCA CCG
        136, 78, 273, 121, // CAT CAC CAA CAG
        64, 26, 30, 17, // CGT CGC CGA CGG
        301, 172, 178, 209, // ATT ATC ATA ATG
        203, 127, 178, 80, // ACT ACC ACA ACG
        357, 248, 419, 308, // AAT AAC AAA AAG
        142, 98, 213, 92, // AGT AGC AGA AGG
        221, 118, 118, 108, // GTT GTC GTA GTG
        212, 126, 162, 62, // GCT GCC GCA GCG
        376, 202, 456, 192, // GAT GAC GAA GAG
        239, 98, 109, 60, // GGT GGC GGA GGG
    ],
    // 5: Komagataella phaffii / Pichia pastoris (CoCoPUTs TaxID 644223)
    [
        241, 206, 156, 315, // TTT TTC TTA TTG
        244, 165, 152, 74, // TCT TCC TCA TCG
        160, 181, 11, 7, // TAT TAC TAA TAG
        77, 44, 8, 103, // TGT TGC TGA TGG
        159, 76, 107, 149, // CTT CTC CTA CTG
        158, 68, 189, 39, // CCT CCC CCA CCG
        118, 91, 254, 163, // CAT CAC CAA CAG
        69, 22, 42, 19, // CGT CGC CGA CGG
        311, 194, 111, 187, // ATT ATC ATA ATG
        224, 145, 138, 60, // ACT ACC ACA ACG
        251, 249, 299, 338, // AAT AAC AAA AAG
        125, 76, 201, 66, // AGT AGC AGA AGG
        269, 149, 99, 123, // GTT GTC GTA GTG
        289, 166, 151, 39, // GCT GCC GCA GCG
        357, 259, 374, 290, // GAT GAC GAA GAG
        255, 81, 191, 58, // GGT GGC GGA GGG
    ],
];

/// Sharp & Li (1987) relative adaptiveness weights `w_i = round(10_000 * f_i / max_syn_f)`
/// derived at compile time directly from [`COCOPUTS_FREQ_Q10`] (`768 B` `.rodata`).
pub const COCOPUTS_WEIGHTS_Q10000: [[u16; 64]; 6] = {
    let mut weights = [[0u16; 64]; 6];
    let mut h = 0usize;
    while h < 6 {
        let mut aa = 0usize;
        while aa < 20 {
            let n = AA_SYNONYM_COUNT[aa] as usize;
            let mut max_f = 0u32;
            let mut k = 0usize;
            while k < n {
                let c = AA_SYNONYMOUS_CODONS[aa][k] as usize;
                let f = COCOPUTS_FREQ_Q10[h][c] as u32;
                if f > max_f {
                    max_f = f;
                }
                k += 1;
            }
            let mut k2 = 0usize;
            while k2 < n {
                let c = AA_SYNONYMOUS_CODONS[aa][k2] as usize;
                let f = COCOPUTS_FREQ_Q10[h][c] as u32;
                let w = ((f * 10_000) + (max_f / 2)) / max_f;
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "w is explicitly bounded <= 10_000 which fits losslessly in u16"
                )]
                let clamped = if w > 10_000 { 10_000 } else { w as u16 };
                weights[h][c] = clamped;
                k2 += 1;
            }
            aa += 1;
        }
        h += 1;
    }
    weights
};

/// Precomputed top-scoring synonymous 6-bit codon per `(host, canonical_aa)` (`120 B` `.rodata`).
pub const TOP_CODON_BY_HOST_AA: [[u8; 20]; 6] = {
    let mut top = [[0u8; 20]; 6];
    let mut h = 0usize;
    while h < 6 {
        let mut aa = 0usize;
        while aa < 20 {
            let n = AA_SYNONYM_COUNT[aa] as usize;
            let mut best_c = AA_SYNONYMOUS_CODONS[aa][0];
            let mut best_f = COCOPUTS_FREQ_Q10[h][best_c as usize];
            let mut k = 1usize;
            while k < n {
                let c = AA_SYNONYMOUS_CODONS[aa][k];
                let f = COCOPUTS_FREQ_Q10[h][c as usize];
                if f > best_f {
                    best_f = f;
                    best_c = c;
                }
                k += 1;
            }
            top[h][aa] = best_c;
            aa += 1;
        }
        h += 1;
    }
    top
};

// Compile-time invariants (`INV-DNA-SCI-FIDELITY-4`):
// 1. Every one of the 61 sense codons has strictly positive weight `w_q10000 > 0` across all 6 hosts
//    so `ln(w_k)` is unconditionally finite.
// 2. Every canonical amino acid has at least one codon with `w_q10000 == 10_000`.
const _: () = {
    let mut h = 0usize;
    while h < 6 {
        let mut c = 0usize;
        while c < 64 {
            if TRANSL_TABLE_1[c] == CODON_STOP_BYTE {
                assert!(COCOPUTS_WEIGHTS_Q10000[h][c] == 0);
            } else {
                assert!(COCOPUTS_WEIGHTS_Q10000[h][c] > 0);
                assert!(COCOPUTS_WEIGHTS_Q10000[h][c] <= 10_000);
            }
            c += 1;
        }
        let mut aa = 0usize;
        while aa < 20 {
            let best_c = TOP_CODON_BY_HOST_AA[h][aa] as usize;
            assert!(COCOPUTS_WEIGHTS_Q10000[h][best_c] == 10_000);
            assert!(canonical_aa_index_const(TRANSL_TABLE_1[best_c]) == aa);
            aa += 1;
        }
        h += 1;
    }
};

/// Evaluates canonical Sharp & Li (1987) Codon Adaptation Index (`CAI`) over a slice of 6-bit
/// TCAG codon indices (`0..64`) for `host`.
///
/// Strictly excludes single-codon non-degenerate residues (`Met` = `ATG`, `Trp` = `TGG`), stop
/// codons, and codon position 1 whenever `first_codon_is_initiator_met` is `true` (eliminating
/// Val/Leu bias when `Bacterial11` initiates at `GTG`/`TTG` -> `Met1`; `INV-DNA-SCI-FIDELITY-4`).
/// Returns `1.0` when zero degenerate codons exist (`L_deg == 0`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Degenerate codon count is bounded by MAX_SEQ_LEN (65,535) and fits exactly in f64"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "CAI is mathematically bounded in (0.0, 1.0] and converts losslessly to f32"
)]
pub fn compute_cai_from_codons(
    codons: &[u8],
    host: DnaCodonHost,
    first_codon_is_initiator_met: bool,
) -> f32 {
    let mut sum_ln = 0.0f64;
    let mut deg_count = 0usize;
    for (idx, &c) in codons.iter().enumerate() {
        if c >= 64 || is_stop_codon(c) {
            continue;
        }
        if c == CODON_IDX_ATG || c == CODON_IDX_TGG {
            continue;
        }
        if idx == 0 && first_codon_is_initiator_met {
            continue;
        }
        let w = host.weight(c);
        if w > 0.0 {
            sum_ln += w.ln();
            deg_count += 1;
        }
    }
    if deg_count == 0 {
        return 1.0;
    }
    (sum_ln / (deg_count as f64)).exp().clamp(0.0, 1.0) as f32
}

/// Evaluates Sharp & Li (1987) `CAI` directly on an ASCII coding DNA string (`3 * k` bp).
#[must_use]
pub fn compute_cai_dna_str(dna: &str, host: DnaCodonHost, transl_table: DnaTranslTable) -> f32 {
    let bytes = dna.as_bytes();
    let n_codons = bytes.len() / 3;
    let mut codons = Vec::with_capacity(n_codons);
    for i in 0..n_codons {
        if let Some(c) = encode_codon(bytes[i * 3], bytes[i * 3 + 1], bytes[i * 3 + 2]) {
            codons.push(c);
        } else {
            // Keep reading-frame indices aligned so `codons[0]` strictly tracks codon 0.
            codons.push(0xFFu8);
        }
    }
    let first_is_met = codons
        .first()
        .is_some_and(|&c| c < 64 && transl_table.is_start_codon(c));
    compute_cai_from_codons(&codons, host, first_is_met)
}
