//! Amino acid composition, hydropathy window, instability index, terminal biophysics,
//! construct topology ring-state predictors, and soluble folded-core cropping.

mod aa_composition;
mod soluble_crop;
mod terminal;
mod topology;
mod topology_spans;

#[cfg(test)]
mod tests;

pub use self::aa_composition::*;
pub use self::soluble_crop::*;
pub use self::terminal::*;
pub use self::topology::*;
pub use self::topology_spans::*;

pub(super) use self::topology::{count_tm_helices_19_from_slice, longest_idr_seg20_from_slice};
