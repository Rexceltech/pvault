//! Generated static `.rodata` emission and length-transition lookup tables for the
//! first-principles Nielsen & Krogh (1998) 3-state (`n`/`h`/`c` + Sec/SPI `(-3,-1)`
//! cleavage + competing TM1 signal-anchor) SignalP-HMM (`INV-S1A-ZERO-HEAP-HMM-1`,
//! `INV-S1A-ZERO-LEAKAGE-LUT-2`).
//!
//! ## Provenance & Zero-Leakage Guarantee
//! * Emission ratios derived from published peer-reviewed biophysical parameters
//!   (Nielsen & Krogh 1998, von Heijne 1985/1986, Hessa et al. 2007) and column-normalized
//!   against cluster-deduplicated Swiss-Prot (`CC-BY-4.0`) background frequencies strictly
//!   disjoint from all 5 external oracle suites + 16 stress-test canaries
//!   (`37852` excluded accessions, `7` excluded species/taxids,
//!   `67913` retained 1-rep/cluster background sequences,
//!   `188427` excluded oracle/canary entries, `0` leaks;
//!   `uniprot_sprot.fasta.gz` SHA-256: `ee99d69f61547d4730fb5e3f71fa574447fbf51f7e841704a3b0f18b98321ac5`).
//! * Reproducible generator: `scripts/generate-signalp-hmm-and-bayesian-luts.py`.

/// Proteome prior probability of cytosolic / globular background branch (`BG`).
pub(super) const SIGNALP_PRIOR_BG: f64 = 0.82;
/// Proteome prior probability of cleavable Sec/SPI signal peptide branch (`SP`).
pub(super) const SIGNALP_PRIOR_SP: f64 = 0.12;
/// Proteome prior probability of uncleaved N-terminal TM1 signal-anchor branch (`TM1`).
pub(super) const SIGNALP_PRIOR_TM1: f64 = 0.06;

/// Leak-free, cluster-deduplicated Swiss-Prot canonical 20-AA background frequencies
/// used to verify exact column normalization (`sum_{a=0..20} BG[a] * emit[a] == 1.0`).
#[cfg(test)]
pub(crate) const SIGNALP_BG_FREQ_20: [f64; 20] = [
    0.073_343_28,
    0.016_810_24,
    0.054_137_99,
    0.064_047_03,
    0.040_768_99,
    0.065_323_13,
    0.022_962_34,
    0.056_287_21,
    0.058_073_8,
    0.094_135_98,
    0.023_366_3,
    0.047_120_49,
    0.049_323_42,
    0.039_545_68,
    0.052_391_04,
    0.079_867_73,
    0.055_090_36,
    0.064_523_73,
    0.012_070_01,
    0.030_811_25,
];

/// Column-normalized `n`-region emission likelihood ratios (indexed by `code & 0x1F`).
pub(super) const SIGNALP_EMIT_N_32: [f32; 32] = [
    1.025_141, 0.683_428, 0.536_979, 0.536_979, 0.732_244, 0.927_509, 1.073_958, 0.732_244,
    1.806_202, 0.781_06, 2.050_283, 0.927_509, 1.025_141, 1.025_141, 1.708_569, 1.220_406,
    1.171_59, 0.781_06, 0.781_06, 0.683_428, 0.732_244, 0.781_06, 0.756_652, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized `h`-region hydrophobic core emission likelihood ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_H_32: [f32; 32] = [
    1.664_093, 1.711_639, 0.023_773, 0.023_773, 2.187_094, 0.618_092, 0.076_073, 2.139_549,
    0.028_527, 3.233_096, 1.806_73, 0.076_073, 0.266_255, 0.076_073, 0.038_036, 0.475_455,
    0.523_001, 2.044_458, 1.426_366, 0.285_273, 0.049_923, 0.049_923, 2.686_322, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized `c`-region pre-motif polar/turn emission likelihood ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_C_PRE_32: [f32; 32] = [
    1.405_53, 1.066_264, 0.726_998, 0.823_931, 0.678_531, 1.453_996, 0.969_331, 0.436_199,
    0.387_732, 0.630_065, 0.533_132, 0.969_331, 1.793_262, 1.211_663, 0.726_998, 1.696_329,
    1.357_063, 0.969_331, 1.017_797, 0.581_598, 0.848_164, 1.017_797, 0.533_132, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized SPase-I cleavage-site emission likelihood ratios for positions
/// `[-3, -2, -1, +1, +2]` (von Heijne 1986 Tables 2 & 3 Euk/Pro mixture).
pub(super) const SIGNALP_EMIT_CLEAVE_5X32: [[f32; 32]; 5] = [
    // Position -3
    [
        4.209_135, 3.694_256, 0.019_614, 0.019_614, 0.019_614, 0.373_029, 0.019_614, 1.231_674,
        0.019_614, 0.675_479, 0.019_614, 0.019_614, 0.019_614, 0.019_614, 0.019_614, 2.125_749,
        1.875_449, 2.930_793, 0.019_614, 0.019_614, 0.019_614, 0.019_614, 0.953_577, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    // Position -2
    [
        0.560_053, 0.666_342, 0.576_077, 0.741_549, 2.142_602, 0.733_305, 2.112_052, 0.666_342,
        0.384_411, 1.401_378, 1.055_902, 1.343_632, 0.211_199, 2.110_453, 1.491_498, 1.310_218,
        0.771_02, 0.347_371, 2.894_796, 0.943_237, 0.959_855, 1.426_001, 1.033_86, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    // Position -1
    [
        6.850_567, 1.955_325, 0.020_889, 0.020_889, 0.020_889, 3.345_355, 0.020_889, 0.020_889,
        0.020_889, 0.091_078, 0.020_889, 0.020_889, 0.397_274, 0.484_538, 0.020_889, 1.893_152,
        0.664_858, 0.020_889, 0.020_889, 0.020_889, 0.020_889, 0.252_713, 0.055_984, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    // Position +1
    [
        1.873_943, 1.565_143, 1.097_984, 1.431_899, 1.0588, 0.762_874, 1.231_032, 0.950_932,
        1.041_356, 0.578_395, 0.319_294, 0.561_865, 0.005_039, 2.577_804, 1.504_159, 1.160_557,
        0.325_964, 0.758_438, 1.318_651, 0.160_636, 0.829_924, 2.004_851, 0.764_664, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    // Position +2
    [
        0.520_699, 0.565_085, 1.621_265, 1.671_781, 0.624_091, 0.511_694, 0.511_694, 0.937_742,
        0.689_302, 0.338_66, 0.863_577, 1.200_278, 2.958_172, 1.489_379, 1.026_333, 0.761_372,
        0.970_634, 1.252_673, 0.009_139, 1.026_333, 1.410_772, 1.580_58, 0.638_201, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
];

/// Column-normalized TM1 signal-anchor N-tail emission likelihood ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_N_32: [f32; 32] = [
    0.942_241, 0.843_058, 1.091_016, 1.091_016, 0.892_65, 1.041_425, 1.041_425, 0.843_058,
    1.140_608, 0.843_058, 1.1902, 1.041_425, 1.091_016, 1.041_425, 1.140_608, 1.041_425, 1.041_425,
    0.843_058, 0.892_65, 0.942_241, 1.066_221, 1.066_221, 0.843_058, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
];

/// Column-normalized TM1 signal-anchor helix core emission ratios (Hessa 2007 z=0).
pub(super) const SIGNALP_EMIT_SA_H_CORE_32: [f32; 32] = [
    1.111_651, 1.641_248, 0.005_316, 0.017_142, 2.234_234, 0.399_764, 0.0469, 3.519_94, 0.016_327,
    3.245_519, 1.563_232, 0.047_668, 0.035_589, 0.028_818, 0.020_163, 0.339_861, 0.571_359,
    2.198_257, 0.816_609, 0.440_662, 0.026_492, 0.022_98, 3.382_729, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
];

/// Column-normalized TM1 signal-anchor interfacial aromatic-belt emission ratios (Hessa 2007 z=9 A).
pub(super) const SIGNALP_EMIT_SA_H_BELT_32: [f32; 32] = [
    1.054_474, 1.165_374, 0.244_887, 0.181_417, 1.921_377, 0.534_214, 0.226_059, 1.670_365,
    0.324_017, 2.442_549, 1.165_374, 0.212_895, 0.305_148, 0.244_887, 0.880_771, 0.437_378,
    0.916_716, 1.165_374, 4.233_57, 3.152_601, 0.228_891, 0.213_152, 2.056_457, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized TM1 C-terminal positive-inside stop-transfer flank emission ratios (Nielsen & Krogh 1998).
pub(super) const SIGNALP_EMIT_SA_C_32: [f32; 32] = [
    0.811_524, 0.668_314, 0.716_051, 0.716_051, 0.811_524, 1.145_681, 1.384_365, 0.716_051,
    1.861_732, 0.763_788, 0.811_524, 0.954_734, 1.002_471, 1.002_471, 1.813_995, 1.145_681,
    1.097_945, 0.716_051, 0.859_261, 0.906_998, 0.835_393, 0.859_261, 0.739_919, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Discrete hazard probabilities for exiting `n`-region after length `1..=24`.
pub(super) const SIGNALP_N_EXIT_PROB: [f64; 24] = [
    0.058_118_99,
    0.079_930_39,
    0.105_778_99,
    0.135_033_1,
    0.166_843_95,
    0.200_255_34,
    0.234_295_01,
    0.268_050_05,
    0.298_804_95,
    0.325_856_63,
    0.347_075_43,
    0.359_725_5,
    0.360_706_35,
    0.347_731_59,
    0.321_746_01,
    0.289_078_86,
    0.259_970_96,
    0.243_342_66,
    0.243_418_77,
    0.261_616_7,
    0.301_443_39,
    0.375_953_46,
    0.530_594_18,
    1.0,
];

/// Discrete hazard probabilities for exiting `h`-region after length `1..=16` (`0.0` for `< 7`).
pub(super) const SIGNALP_H_EXIT_PROB: [f64; 16] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.049_850_62,
    0.088_051_21,
    0.139_758_02,
    0.202_825_81,
    0.273_963_28,
    0.350_438_17,
    0.432_139_32,
    0.525_738_91,
    0.660_535_27,
    1.0,
];

/// Entry probabilities into `c_pre` length `0..=9` (`0` = direct to `-3`; total `c` length `3..=12`).
pub(super) const SIGNALP_C_PRE_ENTRY_PROB: [f64; 10] = [
    0.103_926_98,
    0.157_104_58,
    0.193_160_85,
    0.193_160_85,
    0.157_104_58,
    0.103_926_98,
    0.055_916_18,
    0.024_469_01,
    0.008_708_94,
    0.002_521_06,
];

/// Probability of TM1 signal-anchor starting directly at residue 1 (`sa_n` length 0).
pub(super) const SIGNALP_SA_N_DIRECT_PROB: f64 = 0.035_115_5;

/// Discrete hazard probabilities for exiting `sa_n` N-tail into TM1 after length `1..=40`.
pub(super) const SIGNALP_SA_N_EXIT_PROB: [f64; 40] = [
    0.035_505_83,
    0.035_936_41,
    0.036_409_09,
    0.036_926_06,
    0.037_489_83,
    0.038_103_32,
    0.038_769_87,
    0.039_493_32,
    0.040_278_04,
    0.041_129_08,
    0.042_052_2,
    0.043_054_02,
    0.044_142_17,
    0.045_325_49,
    0.046_614_2,
    0.048_020_23,
    0.049_557_54,
    0.051_242_55,
    0.053_094_74,
    0.055_137_33,
    0.057_398_23,
    0.059_911_25,
    0.062_717_78,
    0.065_868_97,
    0.069_428_8,
    0.073_478_37,
    0.078_121_95,
    0.083_495_96,
    0.089_782_34,
    0.097_229_2,
    0.106_183_95,
    0.117_148_46,
    0.130_875_56,
    0.148_548_31,
    0.172_138_56,
    0.205_195_67,
    0.254_818_42,
    0.337_570_77,
    0.503_144_65,
    1.0,
];

/// Discrete hazard probabilities for exiting TM1 `sa_core` into 3-aa C-belt after length `1..=19` (`0.0` for `< 9`; total TM1 length `15..=25`).
pub(super) const SIGNALP_SA_CORE_EXIT_PROB: [f64; 19] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.040_170_1,
    0.064_947_24,
    0.097_760_88,
    0.138_315_99,
    0.185_841_07,
    0.239_683_59,
    0.300_218_99,
    0.370_560_09,
    0.461_185_29,
    0.608_128_71,
    1.0,
];
