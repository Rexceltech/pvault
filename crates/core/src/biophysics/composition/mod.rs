//! Amino acid composition, hydropathy window, instability index, terminal biophysics,
//! construct topology ring-state predictors, and soluble folded-core cropping.

mod aa_composition;
mod soluble_crop;
mod terminal;
mod topology;
mod topology_luts;
mod topology_spans;

#[cfg(test)]
mod tests;

pub use self::aa_composition::*;
pub use self::soluble_crop::*;
pub use self::terminal::*;
pub use self::topology::*;
pub use self::topology_luts::{
    HESSA_TM_COOP_THRESHOLD_MCAL, HESSA_TM_INIT_THRESHOLD_MCAL, HESSA_TM_MAX_LEN, HESSA_TM_MIN_LEN,
};
pub use self::topology_spans::*;

pub(crate) use self::topology::{SEG20_LOW_COMPLEXITY_THRESHOLD_Q10, for_each_seg20_window};
pub(crate) use self::topology_luts::{
    HESSA_C0, HESSA_COS_100, HESSA_DG_MCAL, HESSA_LEN_CORR_MCAL, HESSA_SIN_100,
    VON_HEIJNE_EUK_PSSM, VON_HEIJNE_PRO_PSSM,
};
