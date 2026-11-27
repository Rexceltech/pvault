//! Generated static `.rodata` emission and length-transition lookup tables for the
//! Nielsen & Krogh (1998) 3-state (`n`/`h`/`c` + Sec/SPI `(-3..-1, +1..+2)` cleavage +
//! mature flank + competing TM1 signal-anchor) SignalP-HMM (`INV-S1A-ZERO-HEAP-HMM-1`,
//! `INV-S1A-ZERO-LEAKAGE-LUT-2`).
//!
//! ## Provenance & 4-Layer Zero-Leakage Guarantee
//! * Parameters fitted via deterministic labeled Baum-Welch / EM (Nielsen & Krogh 1998)
//!   with Gaussian-smoothed duration M-step on reviewed UniProtKB/Swiss-Prot (`CC-BY-4.0`,
//!   `uniprot_sprot.dat.gz` SHA-256: `c87208822a56e8ae0d6bf5072c287b35e42a8b9f25e8bd771389abc5b7a29c38`) strictly disjoint across all 4
//!   anti-leakage layers (`44152` excluded accessions,
//!   `28295` Pass-1-closed excluded family stems,
//!   `7` excluded species, `42272`
//!   unique oracle N-term 70-aa prefixes checked for `< 3` shared 5-mers, `< 2` shared
//!   6-mers, and `< 30%` N-term 70-aa identity; full proteome SP=`2360` (non-toxin EM=`1966`),
//!   TM1=`1979` (hydrophobic helical EM=`1281`),
//!   BG=`14317`; verified `0` leaks).
//! * Reproducible generator: `scripts/fit-signalp-hmm-em.py`.

/// Unbiased empirical leak-free Eukaryota proteome prior probability of cytosolic background (`BG`).
pub(super) const SIGNALP_PRIOR_BG: f64 = 0.672_277_23;
/// Unbiased empirical leak-free Eukaryota proteome prior probability of cleavable Sec/SPI SP (`SP`).
pub(super) const SIGNALP_PRIOR_SP: f64 = 0.206_600_66;
/// Unbiased empirical leak-free Eukaryota proteome prior probability of uncleaved TM1 anchor (`TM1`).
pub(super) const SIGNALP_PRIOR_TM1: f64 = 0.121_122_11;
/// Empirical EM mixture prior of Type-II `N_in -> C_out` orientation within TM1 (`N_out = 1 - N_in`).
pub(super) const SIGNALP_TM1_PRIOR_N_IN: f64 = 0.699_439_61;

/// Exact inverse truncated-support SP mass `1.0 / P(L_n + L_h + L_c_pre + 3 >= 15)`
/// (`reachable_mass = 0.97976789`) guaranteeing `E_BG[Z_SP] == 1.0` at `lim = 70`.
pub(super) const SIGNALP_SP_INV_REACHABLE_MASS: f64 = 1.020_649_9;

/// Leak-free, deduplicated Swiss-Prot cytosolic `BG` canonical 20-AA frequencies (`t >= 1`)
/// used to verify exact column normalization (`sum_{a=0..20} BG[a] * emit[a] == 1.0`).
#[cfg(test)]
pub(crate) const SIGNALP_BG_FREQ_20: [f64; 20] = [
    0.068_940_84,
    0.016_665_05,
    0.059_068_14,
    0.068_447_86,
    0.041_669_2,
    0.057_763_32,
    0.024_575_96,
    0.062_288_18,
    0.064_726_75,
    0.089_485_93,
    0.018_540_79,
    0.049_170_14,
    0.047_076_76,
    0.039_353_12,
    0.056_011_08,
    0.074_058_89,
    0.055_406_75,
    0.062_705_24,
    0.011_332_39,
    0.032_713_62,
];

/// Column-normalized EM-fitted `n`-region emission likelihood ratios (`t >= 1`, `code & 0x1F`).
pub(super) const SIGNALP_EMIT_N_32: [f32; 32] = [
    0.798_657, 0.743_539, 0.227_208, 0.302_095, 1.357_232, 0.628_04, 1.057_46, 0.971_463,
    2.134_294, 1.095_747, 1.605_507, 1.0946, 0.684_631, 0.779_434, 1.612_582, 1.306_564, 1.170_102,
    0.680_691, 1.146_695, 0.881_361, 0.660_904, 0.540_764, 1.033_605, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted `h`-region hydrophobic core emission likelihood ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_H_32: [f32; 32] = [
    1.448_859, 2.508_304, 0.018_111, 0.020_371, 3.055_758, 0.522_237, 0.253_589, 2.085_546,
    0.057_531, 2.672_648, 1.567_216, 0.096_816, 0.234_436, 0.168_124, 0.063_529, 0.879_904,
    0.951_895, 1.855_147, 1.060_399, 0.551_687, 0.057_464, 0.094_247, 2.379_097, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted `c`-region pre-motif polar/turn emission likelihood ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_C_PRE_32: [f32; 32] = [
    0.887_629, 1.316_963, 0.299_984, 0.296_075, 1.230_985, 1.301_641, 1.260_396, 0.870_877,
    0.360_749, 1.082_057, 1.369_164, 0.977_481, 1.467_655, 1.163_734, 0.380_383, 1.940_447,
    1.459_048, 1.206_069, 0.946_854, 0.808_358, 0.638_732, 0.729_905, 0.976_467, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized Dirichlet-smoothed Sec/SPI cleavage-site emission likelihood ratios
/// for positions `[-3, -2, -1, +1, +2]` (Nielsen & Krogh 1998; `P1' != Pro` cap `<= 0.005`).
pub(super) const SIGNALP_EMIT_CLEAVE_5X32: [[f32; 32]; 5] = [
    // Position -3
    [
        3.583_091, 3.202_547, 0.026_824, 0.038_134, 0.122_96, 0.801_521, 0.145_748, 1.232_833,
        0.040_268, 0.421_212, 0.247_671, 0.228_367, 0.065_778, 0.065_577, 0.073_592, 1.819_224,
        1.697_634, 4.198_614, 0.090_694, 0.140_81, 0.127_595, 0.051_855, 0.827_023, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    // Position -2
    [
        0.701_216, 1.007_212, 0.577_38, 0.980_932, 1.671_646, 0.291_309, 2.109_958, 0.580_215,
        0.519_142, 1.272_961, 1.892_035, 1.613_139, 0.054_985, 1.615_025, 0.699_557, 1.743_752,
        1.018_987, 0.681_708, 1.346_178, 1.476_621, 1.095_259, 1.297_979, 0.926_588, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    // Position -1
    [
        8.254_335, 3.287_484, 0.004, 0.004, 0.004, 2.757_717, 0.004, 0.004, 0.004, 0.004, 0.004,
        0.004, 0.004, 0.004, 0.004, 2.363_419, 0.577_635, 0.114_238, 0.004, 0.004, 0.004, 0.004,
        0.004, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    // Position +1
    [
        1.772_312, 0.825_371, 1.206_972, 1.138_35, 0.892_399, 0.688_084, 1.160_418, 0.679_016,
        0.842_134, 0.740_188, 1.0164, 0.766_766, 0.005, 3.142_851, 0.836_755, 1.162_107, 0.956_069,
        0.601_477, 0.764_297, 1.027_547, 0.986_869, 2.140_601, 0.709_602, 1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ],
    // Position +2
    [
        0.546_713, 1.007_724, 1.481_388, 1.122_551, 0.647_648, 0.661_109, 0.849_16, 0.825_366,
        0.833_581, 0.552_094, 0.521_997, 1.407_172, 2.517_216, 0.944_077, 0.708_989, 1.353_353,
        1.340_65, 0.909_067, 0.808_524, 0.778_045, 1.444_28, 1.033_314, 0.688_73, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ],
];

/// Column-normalized mature soluble post-cleavage flank (`+3..=+8`) emission likelihood ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_M_POST_32: [f32; 32] = [
    0.815_584, 1.692_785, 1.137_879, 0.964_872, 0.885_187, 0.999_449, 0.986_577, 0.910_664,
    0.800_583, 0.792_337, 0.805_06, 1.189_312, 1.393_131, 1.061_916, 0.745_089, 1.160_444,
    1.289_332, 0.970_751, 0.763_435, 1.0572, 1.163_595, 1.013_394, 0.8515, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted TM1 Type-II `N_in` cytosolic N-tail emission ratios (`t >= 1`, `code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_N_IN_32: [f32; 32] = [
    0.679_14, 0.709_623, 0.716_171, 0.901_845, 1.243_686, 0.777_132, 0.833_988, 0.982_515,
    1.480_322, 1.009_976, 1.153_87, 1.240_142, 0.920_101, 0.994_711, 1.260_477, 1.189_89,
    0.926_319, 0.756_831, 1.346_779, 1.073_547, 0.978_157, 0.948_278, 0.996_246, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted TM1 Type-I `N_out` lumenal/extracellular N-tail emission ratios (`t >= 1`, `code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_N_OUT_32: [f32; 32] = [
    1.234_256, 0.858_789, 0.967_092, 0.895_236, 1.091_275, 1.001_481, 0.969_601, 0.736_358,
    0.491_372, 0.928_256, 1.062_548, 0.794_823, 1.473_274, 0.978_276, 0.874_797, 1.398_185,
    1.329_786, 0.974_115, 1.421_286, 0.741_514, 0.880_957, 0.936_756, 0.832_307, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted TM1 N-terminal 3-aa interfacial belt emission ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_H_BELT_N_32: [f32; 32] = [
    0.925_672, 0.239_762, 0.074_055, 0.061_051, 2.1304, 0.727_22, 0.650_186, 2.392_291, 0.629_164,
    1.965_312, 1.069_655, 0.334_423, 0.599_904, 0.427_09, 0.900_772, 0.676_673, 0.999_291,
    1.185_092, 4.439_843, 1.509_752, 0.204_239, 0.244_07, 2.178_801, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted TM1 transmembrane hydrophobic core emission ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_H_CORE_32: [f32; 32] = [
    1.438_964, 1.606_552, 0.050_516, 0.071_303, 2.623_295, 1.129_763, 0.164_438, 2.508_347,
    0.038_687, 2.012_733, 1.599_604, 0.212_841, 0.364_623, 0.151_029, 0.066_724, 0.807_672,
    0.968_721, 1.950_689, 1.482_703, 0.889_939, 0.131_679, 0.111_166, 2.260_54, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted TM1 C-terminal 3-aa interfacial belt emission ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_H_BELT_C_32: [f32; 32] = [
    1.083_611, 0.747_082, 0.123_25, 0.174_673, 2.890_076, 0.813_469, 0.482_873, 1.732_57, 0.342_24,
    1.750_362, 1.702_706, 0.541_957, 0.519_232, 0.342_669, 0.522_885, 0.885_611, 0.887_479,
    1.153_721, 2.588_21, 2.621_348, 0.332_603, 0.258_671, 1.741_466, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted TM1 Type-II `C_out` lumenal/extracellular 10-aa flank emission ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_C_OUT_32: [f32; 32] = [
    0.643_872, 0.508_142, 0.737_191, 0.640_269, 1.439_792, 0.811_483, 1.014_231, 1.125_325,
    1.119_267, 0.982_279, 0.953_175, 1.368_614, 1.135_158, 1.103_01, 0.797_752, 1.258_42,
    1.116_835, 0.946_089, 1.372_324, 1.255_954, 1.052_902, 0.871_639, 1.053_802, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
];

/// Column-normalized EM-fitted TM1 Type-I `C_in` cytosolic positive-inside 10-aa flank emission ratios (`code & 0x1F`).
pub(super) const SIGNALP_EMIT_SA_C_IN_32: [f32; 32] = [
    0.944_673, 0.802_168, 0.511_412, 0.535_639, 1.012_415, 1.021_914, 1.128_477, 1.034_903,
    1.284_02, 1.285_77, 1.118_335, 0.723_322, 1.035_124, 0.707_867, 1.787_852, 0.883_79, 0.970_641,
    0.976_563, 1.817_135, 0.885_434, 0.617_367, 0.621_753, 1.160_337, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0,
];

/// Discrete hazard probabilities for exiting `n`-region after length `1..=24`.
pub(super) const SIGNALP_N_EXIT_PROB: [f64; 24] = [
    0.051_340_51,
    0.084_235_84,
    0.129_374,
    0.178_261_01,
    0.224_643_89,
    0.257_321_08,
    0.265_374_84,
    0.253_237_12,
    0.233_168_84,
    0.214_126_14,
    0.197_424_88,
    0.176_208_66,
    0.160_425_69,
    0.165_155_46,
    0.180_74,
    0.186_393_19,
    0.174_949_83,
    0.155_181_48,
    0.140_174_42,
    0.134_692_11,
    0.139_471_42,
    0.190_452_18,
    0.390_600_62,
    1.0,
];

/// Discrete hazard probabilities for exiting `h`-region after length `1..=14` (`0.0` for `< 6`).
pub(super) const SIGNALP_H_EXIT_PROB: [f64; 14] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.024_373_53,
    0.040_335_5,
    0.072_832_92,
    0.123_014_17,
    0.187_981_5,
    0.265_651_34,
    0.361_644_08,
    0.520_931_17,
    1.0,
];

/// Entry probabilities into `c_pre` length `0..=9` (`0` = direct to `-3`; total `c` length `3..=12`).
pub(super) const SIGNALP_C_PRE_ENTRY_PROB: [f64; 10] = [
    0.152_370_15,
    0.182_982_57,
    0.210_829_12,
    0.180_089_68,
    0.119_531_25,
    0.070_093_49,
    0.038_329,
    0.021_173_97,
    0.013_563_06,
    0.011_037_71,
];

/// Probability of TM1 `N_in` signal-anchor starting directly at residue 1 (`sa_n_in` length 0).
pub(super) const SIGNALP_SA_N_IN_DIRECT_PROB: f64 = 0.021_891_13;
/// Probability of TM1 `N_out` helix starting directly at residue 1 (`sa_n_out` length 0).
pub(super) const SIGNALP_SA_N_OUT_DIRECT_PROB: f64 = 0.029_871_9;

/// Discrete hazard probabilities for exiting TM1 `N_in` N-tail into TM1 after length `1..=50`.
pub(super) const SIGNALP_SA_N_IN_EXIT_PROB: [f64; 50] = [
    0.024_810_58,
    0.028_513_64,
    0.032_801_91,
    0.037_233_4,
    0.041_297_07,
    0.044_676_7,
    0.047_380_6,
    0.049_610_51,
    0.051_486_58,
    0.052_932_83,
    0.053_843_7,
    0.054_274_11,
    0.054_417_16,
    0.054_477_55,
    0.054_612_89,
    0.054_907_46,
    0.055_310_73,
    0.055_602_39,
    0.055_484_16,
    0.054_797_79,
    0.053_692_72,
    0.052_554_24,
    0.051_788_98,
    0.051_727_28,
    0.052_653_41,
    0.054_767_15,
    0.058_033,
    0.062_063_96,
    0.066_157_97,
    0.069_469_75,
    0.071_257_95,
    0.071_207_16,
    0.069_717_39,
    0.067_837_66,
    0.066_755_63,
    0.067_280_21,
    0.069_667_41,
    0.073_633_69,
    0.078_430_22,
    0.083_175_02,
    0.087_473_11,
    0.091_932_18,
    0.098_194_68,
    0.108_627_28,
    0.126_339_61,
    0.156_117_51,
    0.206_479_28,
    0.295_192_67,
    0.473_507_69,
    1.0,
];

/// Discrete hazard probabilities for exiting TM1 `N_out` N-tail into TM1 after length `1..=50`.
pub(super) const SIGNALP_SA_N_OUT_EXIT_PROB: [f64; 50] = [
    0.031_975_65,
    0.034_084_23,
    0.035_806_29,
    0.036_823_53,
    0.037_129_06,
    0.036_998_09,
    0.036_709_76,
    0.036_329_42,
    0.035_743_16,
    0.034_872_88,
    0.033_840_08,
    0.032_937_39,
    0.032_506_93,
    0.032_857_88,
    0.034_206_6,
    0.036_603_93,
    0.039_891_65,
    0.043_729_56,
    0.047_696_31,
    0.051_367_4,
    0.054_199_62,
    0.055_361_34,
    0.054_034_69,
    0.050_243_85,
    0.045_296_54,
    0.041_099_95,
    0.038_971_99,
    0.039_117_95,
    0.041_021_59,
    0.044_116_81,
    0.048_086_96,
    0.052_626_43,
    0.057_086_58,
    0.060_587_9,
    0.062_649_15,
    0.063_766_98,
    0.065_342_11,
    0.068_923_53,
    0.075_454_58,
    0.085_187_74,
    0.098_012_69,
    0.113_468_4,
    0.130_516_2,
    0.148_016_74,
    0.166_533_57,
    0.190_903_56,
    0.232_327_22,
    0.311_868_27,
    0.482_286_62,
    1.0,
];

/// Discrete hazard probabilities for exiting TM1 `sa_core` into 3-aa C-belt after length `1..=21` (`0.0` for `< 9`; total TM1 length `15..=27`).
pub(super) const SIGNALP_SA_CORE_EXIT_PROB: [f64; 21] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.013_503_5,
    0.023_413_93,
    0.042_238_78,
    0.073_407_41,
    0.117_940_12,
    0.174_071_22,
    0.237_733_31,
    0.303_795_6,
    0.368_116_76,
    0.429_344_52,
    0.495_784_46,
    0.611_726_37,
    1.0,
];
