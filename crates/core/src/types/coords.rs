//! Canonical Six-Domain Coordinate Vocabulary, Niche-Optimized Spans, Insertion Junctions,
//! and Certified Cross-Frame Projection Witnesses (`pvault_core::types::coords`).
//!
//! Enforces compile-time separation across the six protein coordinate frames:
//! 1. [`Canonical`] — Reference biological gene-product numbering (`UniProt` / `RefSeq` isoform).
//! 2. [`Construct`] — Synthesized or expressed polypeptide chain numbering (including tags/linkers/crops).
//! 3. [`ModelAtom`] — Dense resolved 3D structural residue slot in `.p3d` / conformation records.
//! 4. [`CentroidCol`] — Cluster reference match-state column (`0..M` / `1..=M`).
//! 5. [`Member`] — Raw unaligned cluster member residue index (`0..L_mem` / `1..=L_mem`).
//! 6. [`QueryCol`] — Candidate query match column in projected `.a3m` / search alignments.
//!
//! Hardware & layout guarantees (`INV-COORD-NICHE-2B`):
//! - [`Pos0<S>`] wraps `NonMaxU16` (`0..65,535`, `u16::MAX` niche) -> `size_of::<Option<Pos0<S>>>() == 2`.
//! - [`Pos1<S>`] wraps `NonZeroU16` (`1..=65,535`, `0` niche) -> `size_of::<Option<Pos1<S>>>() == 2`.
//! - [`Span0<S>`] and [`Span1<S>`] occupy `4` bytes in both bare and `Option<T>` layouts.

use crate::blosum::BLOSUM62_SCORES;
use crate::search::align_dp::align_query_to_centroid;
use crate::types::alphabet::Residue;
use crate::types::raw_pvault::SequenceTermini;
use crate::types::windows::DeltaOp;
use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::num::NonZeroU16;
use core::ops::Range;
use nonmax::NonMaxU16;
use serde::{Deserialize, Serialize};

/// Domain 1: Canonical biological reference sequence coordinate frame (`UniProt` / `RefSeq`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Canonical;

/// Domain 2: Physical synthesized or expressed construct polypeptide coordinate frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Construct;

/// Domain 3: Dense resolved 3D atom/residue frame inside `.p3d` or conformational buffers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelAtom;

/// Domain 4: Cluster reference / centroid match-state column coordinate frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CentroidCol;

/// Domain 5: Raw unaligned member sequence residue coordinate frame.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Member;

/// Domain 6: Candidate query match-column coordinate frame in `.a3m` / search projections.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueryCol;

/// Domain 7: Post-fusion / cassette-normalized biological cargo coordinate frame (`1..=L_cargo`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cargo;

/// Domain 8: Recommended / cloneable cropped construct variant coordinate frame (`1..=L_crop`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cropped;

/// Generates `Copy`, `Clone`, `PartialEq`, `Eq`, `PartialOrd`, `Ord`, and `Hash` for phantom-typed
/// coordinate and span value wrappers without requiring trait bounds on the phantom frame tag `S`.
macro_rules! impl_phantom_value_traits {
    ($ty:ident < $param:ident > ; $first:tt $(, $rest:tt)* $(,)?) => {
        impl<$param> Copy for $ty<$param> {}

        impl<$param> Clone for $ty<$param> {
            #[inline]
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<$param> PartialEq for $ty<$param> {
            #[inline]
            fn eq(&self, other: &Self) -> bool {
                self.$first == other.$first $(&& self.$rest == other.$rest)*
            }
        }

        impl<$param> Eq for $ty<$param> {}

        impl<$param> PartialOrd for $ty<$param> {
            #[inline]
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        impl<$param> Ord for $ty<$param> {
            #[inline]
            fn cmp(&self, other: &Self) -> Ordering {
                self.$first.cmp(&other.$first) $(.then_with(|| self.$rest.cmp(&other.$rest)))*
            }
        }

        impl<$param> Hash for $ty<$param> {
            #[inline]
            fn hash<H: Hasher>(&self, state: &mut H) {
                self.$first.hash(state);
                $(self.$rest.hash(state);)*
            }
        }
    };
}

/// Zero-cost `0-based` coordinate in space `S` (`0..=65,534`, `u16::MAX` reserved as compiler niche).
#[repr(transparent)]
pub struct Pos0<S>(NonMaxU16, PhantomData<fn() -> S>);

impl_phantom_value_traits!(Pos0<S>; 0);

impl<S> fmt::Debug for Pos0<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Pos0").field(&self.0.get()).finish()
    }
}

impl<S> fmt::Display for Pos0<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.get(), f)
    }
}

impl<S> Serialize for Pos0<S> {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de, S> Deserialize<'de> for Pos0<S> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u16::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("0-based Pos0 exceeds 65534"))
    }
}

impl<S> Pos0<S> {
    /// Origin index `0` in coordinate space `S`.
    pub const ZERO: Self = Self(NonMaxU16::ZERO, PhantomData);

    /// Maximum representable `0-based` coordinate (`65,534`, pairing 1:1 with `Pos1::MAX == 65,535`).
    pub const MAX_RAW: u16 = u16::MAX - 1;

    /// Constructs a `0-based` coordinate if `raw < u16::MAX` (`0..=65,534`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u16) -> Option<Self> {
        match NonMaxU16::new(raw) {
            Some(v) => Some(Self(v, PhantomData)),
            None => None,
        }
    }

    /// Checked conversion from `usize` into `Pos0<S>` (`0..=65,534`).
    #[inline]
    #[must_use]
    pub fn try_from_usize(idx: usize) -> Option<Self> {
        u16::try_from(idx).ok().and_then(Self::new)
    }

    /// Raw `0-based` `u16` index (`0..=65,534`).
    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    /// Raw `0-based` index widened losslessly to `usize` for slice indexing.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0.get() as usize
    }

    /// Total, overflow-free bijection from `0-based` (`0..=65,534`) to `1-based` (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn to_1based(self) -> Pos1<S> {
        // `self.0.get() <= u16::MAX - 1`, so `+ 1` is strictly in `1..=u16::MAX` (`NonZeroU16`).
        let raw1 = self.0.get() + 1;
        match NonZeroU16::new(raw1) {
            Some(nz) => Pos1(nz, PhantomData),
            None => unreachable!(),
        }
    }

    /// Checked forward offset within the same coordinate frame `S`.
    #[inline]
    #[must_use]
    pub const fn checked_add(self, delta: u16) -> Option<Self> {
        match self.0.get().checked_add(delta) {
            Some(sum) => Self::new(sum),
            None => None,
        }
    }
}

/// Zero-cost `1-based` coordinate in space `S` (`1..=65,535`, `0` reserved as compiler niche).
#[repr(transparent)]
pub struct Pos1<S>(NonZeroU16, PhantomData<fn() -> S>);

impl_phantom_value_traits!(Pos1<S>; 0);

impl<S> fmt::Debug for Pos1<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Pos1").field(&self.0.get()).finish()
    }
}

impl<S> fmt::Display for Pos1<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.get(), f)
    }
}

impl<S> Serialize for Pos1<S> {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de, S> Deserialize<'de> for Pos1<S> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u16::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("1-based Pos1 must be >= 1"))
    }
}

impl<S> Pos1<S> {
    /// First `1-based` residue position (`1`) in coordinate space `S`.
    pub const ONE: Self = Self(NonZeroU16::MIN, PhantomData);

    /// Constructs a `1-based` coordinate if `raw >= 1` (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u16) -> Option<Self> {
        match NonZeroU16::new(raw) {
            Some(nz) => Some(Self(nz, PhantomData)),
            None => None,
        }
    }

    /// Wraps an already-validated `NonZeroU16` as a `1-based` coordinate in space `S`.
    #[inline]
    #[must_use]
    pub const fn from_nonzero(nz: NonZeroU16) -> Self {
        Self(nz, PhantomData)
    }

    /// Checked conversion from `1-based` `usize` (`1..=65,535`).
    #[inline]
    #[must_use]
    pub fn try_from_usize(pos1: usize) -> Option<Self> {
        u16::try_from(pos1).ok().and_then(Self::new)
    }

    /// Raw `1-based` `u16` coordinate (`1..=65,535`). Never apply `+ 1` to this value.
    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    /// Underlying `NonZeroU16` witness.
    #[inline]
    #[must_use]
    pub const fn as_nonzero(self) -> NonZeroU16 {
        self.0
    }

    /// Total, underflow-free bijection from `1-based` (`1..=65,535`) to `0-based` (`0..=65,534`).
    #[inline]
    #[must_use]
    pub const fn to_0based(self) -> Pos0<S> {
        // `self.0.get() >= 1`, so `- 1` is strictly in `0..=65,534` (`< u16::MAX`).
        let raw0 = self.0.get() - 1;
        match NonMaxU16::new(raw0) {
            Some(nm) => Pos0(nm, PhantomData),
            None => unreachable!(),
        }
    }
}

/// Canonical domain-specific `0-based` and `1-based` coordinate aliases.
pub type CanonicalPos0 = Pos0<Canonical>;
pub type CanonicalPos1 = Pos1<Canonical>;
pub type ConstructPos0 = Pos0<Construct>;
pub type ConstructPos1 = Pos1<Construct>;
pub type ModelAtomIdx0 = Pos0<ModelAtom>;
pub type ModelAtomPos1 = Pos1<ModelAtom>;
pub type CentroidCol0 = Pos0<CentroidCol>;
pub type CentroidCol1 = Pos1<CentroidCol>;
pub type MemberPos0 = Pos0<Member>;
pub type MemberPos1 = Pos1<Member>;
pub type QueryCol0 = Pos0<QueryCol>;
pub type QueryCol1 = Pos1<QueryCol>;
pub type CroppedPos0 = Pos0<Cropped>;

/// Canonical domain-specific `0-based` half-open span aliases (`[start, start + len)`, `4 B`).
pub type CanonicalSpan0 = Span0<Canonical>;
pub type ConstructSpan0 = Span0<Construct>;
pub type ModelAtomSpan0 = Span0<ModelAtom>;
pub type CentroidColSpan0 = Span0<CentroidCol>;
pub type MemberSpan0 = Span0<Member>;
pub type QueryColSpan0 = Span0<QueryCol>;

/// Canonical domain-specific `1-based` closed span aliases (`[start, end]`, `4 B`).
pub type CanonicalSpan1 = Span1<Canonical>;
pub type ConstructSpan1 = Span1<Construct>;
pub type ModelAtomSpan1 = Span1<ModelAtom>;
pub type CentroidColSpan1 = Span1<CentroidCol>;
pub type MemberSpan1 = Span1<Member>;

/// Zero-cost borrowed per-residue boolean mask tagged with coordinate frame `F` (`INV-SEAM-2`).
pub struct FrameMaskRef<'a, F> {
    bits: &'a [bool],
    _frame: PhantomData<fn() -> F>,
}

impl<F> Copy for FrameMaskRef<'_, F> {}

impl<F> Clone for FrameMaskRef<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Default for FrameMaskRef<'_, F> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<F> PartialEq for FrameMaskRef<'_, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl<F> Eq for FrameMaskRef<'_, F> {}

impl<F> fmt::Debug for FrameMaskRef<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameMaskRef")
            .field("len", &self.bits.len())
            .field("set_count", &self.count_ones())
            .finish()
    }
}

impl<'a, F> FrameMaskRef<'a, F> {
    /// Empty borrowed mask in frame `F`.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            bits: &[],
            _frame: PhantomData,
        }
    }

    /// Wraps a raw boolean slice known to be indexed in coordinate frame `F`.
    #[inline]
    #[must_use]
    pub const fn new(bits: &'a [bool]) -> Self {
        Self {
            bits,
            _frame: PhantomData,
        }
    }

    /// Length of the mask in residues.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.bits.len()
    }

    /// Returns `true` iff the mask has zero length.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bits.is_empty()
    }

    /// Reads the flag at `0-based` frame coordinate `pos`, returning `false` when out of bounds.
    #[inline]
    #[must_use]
    pub fn get(self, pos: Pos0<F>) -> bool {
        self.bits.get(pos.as_usize()).copied().unwrap_or(false)
    }

    /// Reads the flag at `1-based` frame coordinate `pos`, returning `false` when out of bounds.
    #[inline]
    #[must_use]
    pub fn get1(self, pos: Pos1<F>) -> bool {
        self.get(pos.to_0based())
    }

    /// Returns the number of `true` flags in this mask.
    #[inline]
    #[must_use]
    pub fn count_ones(self) -> usize {
        self.bits.iter().filter(|&&b| b).count()
    }

    /// Exposes the underlying raw boolean slice at FFI / low-level kernel boundaries.
    #[inline]
    #[must_use]
    pub const fn as_bool_slice(self) -> &'a [bool] {
        self.bits
    }
}

/// Zero-cost owned per-residue boolean mask tagged with coordinate frame `F` (`INV-SEAM-2`).
pub struct FrameMask<F> {
    bits: Vec<bool>,
    _frame: PhantomData<fn() -> F>,
}

impl<F> Clone for FrameMask<F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            bits: self.bits.clone(),
            _frame: PhantomData,
        }
    }
}

impl<F> Default for FrameMask<F> {
    #[inline]
    fn default() -> Self {
        Self {
            bits: Vec::new(),
            _frame: PhantomData,
        }
    }
}

impl<F> PartialEq for FrameMask<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl<F> Eq for FrameMask<F> {}

impl<F> fmt::Debug for FrameMask<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameMask")
            .field("len", &self.bits.len())
            .field("set_count", &self.as_ref().count_ones())
            .finish()
    }
}

impl<F> FrameMask<F> {
    /// Allocates an all-`false` mask of `len` residues in frame `F`.
    #[inline]
    #[must_use]
    pub fn falses(len: usize) -> Self {
        Self {
            bits: vec![false; len],
            _frame: PhantomData,
        }
    }

    /// Wraps an owned `Vec<bool>` known to be indexed in coordinate frame `F`.
    #[inline]
    #[must_use]
    pub const fn from_vec(bits: Vec<bool>) -> Self {
        Self {
            bits,
            _frame: PhantomData,
        }
    }

    /// Borrows this mask as a `Copy` [`FrameMaskRef<'_, F>`].
    #[inline]
    #[must_use]
    pub fn as_ref(&self) -> FrameMaskRef<'_, F> {
        FrameMaskRef::new(&self.bits)
    }

    /// Length of the mask in residues.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.bits.len()
    }

    /// Returns `true` iff the mask has zero length.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bits.is_empty()
    }

    /// Reads the flag at `0-based` frame coordinate `pos`, returning `false` when out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, pos: Pos0<F>) -> bool {
        self.as_ref().get(pos)
    }

    /// Reads the flag at `1-based` frame coordinate `pos`, returning `false` when out of bounds.
    #[inline]
    #[must_use]
    pub fn get1(&self, pos: Pos1<F>) -> bool {
        self.as_ref().get1(pos)
    }

    /// Sets the flag at `0-based` frame coordinate `pos` if in bounds.
    #[inline]
    pub fn set(&mut self, pos: Pos0<F>, val: bool) {
        if let Some(slot) = self.bits.get_mut(pos.as_usize()) {
            *slot = val;
        }
    }

    /// Sets the flag at `1-based` frame coordinate `pos` if in bounds.
    #[inline]
    pub fn set1(&mut self, pos: Pos1<F>, val: bool) {
        self.set(pos.to_0based(), val);
    }

    /// Bitwise OR-assigns `other` into `self` across the overlapping prefix in frame `F`.
    #[inline]
    pub fn union_assign(&mut self, other: FrameMaskRef<'_, F>) {
        for (dst, &src) in self.bits.iter_mut().zip(other.bits.iter()) {
            *dst |= src;
        }
    }

    /// Exposes the underlying raw boolean slice at FFI / low-level kernel boundaries.
    #[inline]
    #[must_use]
    pub fn as_bool_slice(&self) -> &[bool] {
        &self.bits
    }

    /// Exposes a mutable raw boolean slice at low-level kernel boundaries.
    #[inline]
    #[must_use]
    pub fn as_bool_mut_slice(&mut self) -> &mut [bool] {
        &mut self.bits
    }

    /// Consumes `self` and returns the inner `Vec<bool>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<bool> {
        self.bits
    }
}

/// Zero-allocation polypeptide sequence slice paired with explicit biological N/C-terminus
/// intactness provenance (`INV-POLYPEPTIDE-SLICE-TOTALITY-1`).
///
/// Required by every 1D scorer whose biological output depends on whether residue `0` or
/// `len - 1` is the native translated chain terminus (e.g. von Heijne signal-peptide gating,
/// construct topology / mature IDR, soluble core cropping, and terminal-anchored PROSITE motifs).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PolypeptideSlice<'a> {
    residues: &'a [Residue],
    termini: SequenceTermini,
}

impl<'a> PolypeptideSlice<'a> {
    /// Wraps a full-length native polypeptide (`SequenceTermini::BOTH_INTACT`).
    #[inline]
    #[must_use]
    pub const fn full_length(residues: &'a [Residue]) -> Self {
        Self {
            residues,
            termini: SequenceTermini::BOTH_INTACT,
        }
    }

    /// Wraps an excised domain, fragment, or synthetic sub-slice (`SequenceTermini::NONE`).
    #[inline]
    #[must_use]
    pub const fn cropped(residues: &'a [Residue]) -> Self {
        Self {
            residues,
            termini: SequenceTermini::NONE,
        }
    }

    /// Wraps `residues` with explicit [`SequenceTermini`] provenance flags.
    #[inline]
    #[must_use]
    pub const fn with_termini(residues: &'a [Residue], termini: SequenceTermini) -> Self {
        Self { residues, termini }
    }

    /// Underlying canonical residue slice.
    #[inline]
    #[must_use]
    pub const fn residues(&self) -> &'a [Residue] {
        self.residues
    }

    /// Biological N/C-terminus intactness bitmask.
    #[inline]
    #[must_use]
    pub const fn termini(&self) -> SequenceTermini {
        self.termini
    }

    /// Number of residues in this polypeptide slice.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.residues.len()
    }

    /// Returns `true` iff `residues` is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.residues.is_empty()
    }

    /// Sub-slices `self` to `range`, preserving `intact_n_term` iff `range.start == 0` and
    /// `intact_c_term` iff `range.end == self.residues.len()`.
    #[inline]
    #[must_use]
    pub fn subslice(&self, range: Range<usize>) -> Option<Self> {
        let orig_len = self.residues.len();
        let sub = self.residues.get(range.clone())?;
        Some(Self {
            residues: sub,
            termini: self
                .termini
                .slice_subrange(range.start, range.end, orig_len),
        })
    }
}

/// Validated non-empty half-open `0-based` interval `[start, start + len)` in coordinate space `S`
/// (`size_of::<Option<Span0<S>>>() == 4`).
pub struct Span0<S> {
    start: Pos0<S>,
    len: NonZeroU16,
}

impl_phantom_value_traits!(Span0<S>; start, len);

impl<S> fmt::Debug for Span0<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Span0")
            .field("start", &self.start.get())
            .field("len", &self.len.get())
            .field("end_exclusive", &self.end_exclusive())
            .finish()
    }
}

impl<S> Serialize for Span0<S> {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        use serde::ser::SerializeStruct as _;
        let mut st = serializer.serialize_struct("Span0", 2)?;
        st.serialize_field("start", &self.start.get())?;
        st.serialize_field("len", &self.len.get())?;
        st.end()
    }
}

impl<'de, S> Deserialize<'de> for Span0<S> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawSpan0 {
            start: u16,
            len: u16,
        }
        let raw = RawSpan0::deserialize(deserializer)?;
        Self::from_raw(raw.start, raw.len).ok_or_else(|| {
            serde::de::Error::custom(
                "Span0 requires start < 65535, len >= 1, and start + len <= 65535",
            )
        })
    }
}

impl<S> Span0<S> {
    /// Constructs a validated non-empty half-open interval `[start, start + len)` iff
    /// `start + len <= u16::MAX` (so every element fits in `Pos0<S>` `0..=65,534`).
    #[inline]
    #[must_use]
    pub const fn try_new(start: Pos0<S>, len: NonZeroU16) -> Option<Self> {
        let end = (start.get() as u32) + (len.get() as u32);
        if end <= (u16::MAX as u32) {
            Some(Self { start, len })
        } else {
            None
        }
    }

    /// Constructs a validated `Span0<S>` from raw `(start, len)` `u16` values iff
    /// `start < u16::MAX`, `len >= 1`, and `start + len <= u16::MAX`.
    #[inline]
    #[must_use]
    pub const fn from_raw(start: u16, len: u16) -> Option<Self> {
        let Some(pos) = Pos0::new(start) else {
            return None;
        };
        let Some(nz) = NonZeroU16::new(len) else {
            return None;
        };
        Self::try_new(pos, nz)
    }

    /// Constructs a validated non-empty `Span0<S>` from half-open `0-based` `usize` bounds
    /// `[start, end)` iff `start < end <= u16::MAX`.
    #[inline]
    #[must_use]
    pub const fn from_half_open_usize(start: usize, end: usize) -> Option<Self> {
        if start >= end || end > (u16::MAX as usize) {
            return None;
        }
        let len = end - start;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Validated start < end <= u16::MAX and 1 <= len <= u16::MAX above"
        )]
        Self::from_raw(start as u16, len as u16)
    }

    /// Inclusive start coordinate (`0-based`).
    #[inline]
    #[must_use]
    pub const fn start(self) -> Pos0<S> {
        self.start
    }

    /// Inclusive `0-based` start coordinate as `usize`.
    #[inline]
    #[must_use]
    pub const fn start_usize(self) -> usize {
        self.start.as_usize()
    }

    /// Exclusive `0-based` end coordinate as `usize`.
    #[inline]
    #[must_use]
    pub const fn end_usize(self) -> usize {
        self.end_exclusive() as usize
    }

    /// Non-zero interval length.
    #[inline]
    #[must_use]
    pub const fn len_nonzero(self) -> NonZeroU16 {
        self.len
    }

    /// Raw `u16` interval length (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn len_u16(self) -> u16 {
        self.len.get()
    }

    /// `usize` interval length (`>= 1`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::len_without_is_empty,
        reason = "Span0<S> wraps NonZeroU16 and is guaranteed non-empty by construction"
    )]
    pub const fn len(self) -> usize {
        self.len.get() as usize
    }

    /// Exclusive `0-based` end bound (`start + len <= 65,535`).
    #[inline]
    #[must_use]
    pub const fn end_exclusive(self) -> u16 {
        // Validated `start + len <= u16::MAX` in `try_new`.
        self.start.get() + self.len.get()
    }

    /// Inclusive `1-based` start coordinate (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn start_1based(self) -> u16 {
        self.start.get() + 1
    }

    /// Inclusive `1-based` end coordinate (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn end_1based(self) -> u16 {
        self.end_exclusive()
    }

    /// Slice-ready `usize` range `start..end_exclusive`.
    #[inline]
    #[must_use]
    pub const fn as_usize_range(self) -> core::ops::Range<usize> {
        self.start.as_usize()..(self.end_exclusive() as usize)
    }

    /// Clamps `[start, start + len)` to `[0, max_len)` as a `Range<usize>`.
    #[inline]
    #[must_use]
    pub fn clamp_to_len(self, max_len: usize) -> core::ops::Range<usize> {
        let s = self.start.as_usize().min(max_len);
        let e = (self.end_exclusive() as usize).min(max_len);
        s..e
    }

    /// Returns `true` iff `pos` lies inside `[start, end_exclusive)`.
    #[inline]
    #[must_use]
    pub const fn contains(self, pos: Pos0<S>) -> bool {
        pos.get() >= self.start.get() && pos.get() < self.end_exclusive()
    }

    /// Returns `true` iff `[self.start, self.end_exclusive())` and `[other.start, other.end_exclusive())`
    /// share at least one element.
    #[inline]
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.start.get() < other.end_exclusive() && other.start.get() < self.end_exclusive()
    }

    /// Lossless bijection to closed `1-based` [`Span1<S>`] `[start + 1, start + len]`.
    #[inline]
    #[must_use]
    pub const fn to_span1(self) -> Span1<S> {
        let s1 = self.start.to_1based();
        let e1_raw = self.end_exclusive();
        let Some(e1) = Pos1::new(e1_raw) else {
            unreachable!();
        };
        Span1 { start: s1, end: e1 }
    }
}

/// Validated non-empty closed `1-based` interval `[start, end]` (`1 <= start <= end <= 65,535`)
/// in coordinate space `S` (`size_of::<Option<Span1<S>>>() == 4`).
pub struct Span1<S> {
    start: Pos1<S>,
    end: Pos1<S>,
}

impl_phantom_value_traits!(Span1<S>; start, end);

impl<S> fmt::Debug for Span1<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Span1")
            .field("start", &self.start.get())
            .field("end", &self.end.get())
            .finish()
    }
}

impl<S> Serialize for Span1<S> {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        use serde::ser::SerializeStruct as _;
        let mut st = serializer.serialize_struct("Span1", 2)?;
        st.serialize_field("start", &self.start.get())?;
        st.serialize_field("end", &self.end.get())?;
        st.end()
    }
}

impl<'de, S> Deserialize<'de> for Span1<S> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawSpan1 {
            start: u16,
            end: u16,
        }
        let raw = RawSpan1::deserialize(deserializer)?;
        Self::from_raw_1based(raw.start, raw.end)
            .ok_or_else(|| serde::de::Error::custom("Span1 requires 1 <= start <= end <= 65535"))
    }
}

impl<S> From<Span0<S>> for Span1<S> {
    #[inline]
    fn from(span0: Span0<S>) -> Self {
        span0.to_span1()
    }
}

impl<S> From<Span1<S>> for Span0<S> {
    #[inline]
    fn from(span1: Span1<S>) -> Self {
        span1.to_span0()
    }
}

impl<S> Span1<S> {
    /// Constructs a single-residue closed `1-based` interval `[pos, pos]`.
    #[inline]
    #[must_use]
    pub const fn singleton(pos: Pos1<S>) -> Self {
        Self {
            start: pos,
            end: pos,
        }
    }

    /// Constructs the N-terminal closed `1-based` prefix interval `[1, end]`.
    #[inline]
    #[must_use]
    pub const fn prefix_to(end: Pos1<S>) -> Self {
        let Some(one) = Pos1::new(1) else {
            unreachable!();
        };
        Self { start: one, end }
    }

    /// Constructs a closed `1-based` interval `[start, end]` iff `start <= end`.
    #[inline]
    #[must_use]
    pub const fn try_new(start: Pos1<S>, end: Pos1<S>) -> Option<Self> {
        if start.get() <= end.get() {
            Some(Self { start, end })
        } else {
            None
        }
    }

    /// Constructs a closed `1-based` interval from raw `u16` endpoints iff `1 <= start <= end`.
    #[inline]
    #[must_use]
    pub const fn from_raw_1based(start: u16, end: u16) -> Option<Self> {
        match (Pos1::new(start), Pos1::new(end)) {
            (Some(s), Some(e)) => Self::try_new(s, e),
            _ => None,
        }
    }

    /// Inclusive `1-based` start coordinate (`Pos1<S>`).
    #[inline]
    #[must_use]
    pub const fn start(self) -> Pos1<S> {
        self.start
    }

    /// Inclusive `1-based` end coordinate (`Pos1<S>`).
    #[inline]
    #[must_use]
    pub const fn end(self) -> Pos1<S> {
        self.end
    }

    /// Raw `u16` inclusive `1-based` start coordinate (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn start_1based(&self) -> u16 {
        self.start.get()
    }

    /// Raw `u16` inclusive `1-based` end coordinate (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn end_1based(&self) -> u16 {
        self.end.get()
    }

    /// Exact inclusive residue count `end - start + 1` (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn len_nonzero(self) -> NonZeroU16 {
        // `1 <= start <= end <= u16::MAX` => `end - start` is in `0..=65,534`,
        // so `(end - start) + 1` is strictly in `1..=65,535` without overflow.
        let count = (self.end.get() - self.start.get()) + 1;
        match NonZeroU16::new(count) {
            Some(nz) => nz,
            None => unreachable!(),
        }
    }

    /// Raw `u16` residue count `end - start + 1` (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn len_u16(&self) -> u16 {
        self.len_nonzero().get()
    }

    /// Residue count as `usize` (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len_nonzero().get() as usize
    }

    /// Always returns `false` because [`Span1`] is non-empty by construction (`len >= 1`).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns `true` iff `pos` lies inside `[start, end]`.
    #[inline]
    #[must_use]
    pub const fn contains(self, pos: Pos1<S>) -> bool {
        pos.get() >= self.start.get() && pos.get() <= self.end.get()
    }

    /// Returns `true` iff `self` and `other` share at least one residue (`overlap_len_u16 >= 1`).
    #[inline]
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.start.get() <= other.end.get() && self.end.get() >= other.start.get()
    }

    /// Lossless bijection to half-open `0-based` [`Span0<S>`] `[start - 1, end)`.
    #[inline]
    #[must_use]
    pub const fn to_span0(self) -> Span0<S> {
        Span0 {
            start: self.start.to_0based(),
            len: self.len_nonzero(),
        }
    }

    /// Total conversion to half-open `0-based` [`Span0<S>`] (always `Some` since `1 <= start <= end <= 65,535`).
    #[inline]
    #[must_use]
    pub const fn try_to_span0(self) -> Option<Span0<S>> {
        Some(self.to_span0())
    }

    /// Shifts both `start` and `end` forward by `delta` (`0-based` sub-window offset),
    /// returning `None` if `end + delta` would overflow `u16::MAX`.
    #[inline]
    #[must_use]
    pub const fn checked_shift(self, delta: u16) -> Option<Self> {
        let Some(s) = self.start.get().checked_add(delta) else {
            return None;
        };
        let Some(e) = self.end.get().checked_add(delta) else {
            return None;
        };
        Self::from_raw_1based(s, e)
    }

    /// Returns the number of overlapping `1-based` residues shared between `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn overlap_len_u16(self, other: Self) -> u16 {
        let lo = if self.start.get() > other.start.get() {
            self.start.get()
        } else {
            other.start.get()
        };
        let hi = if self.end.get() < other.end.get() {
            self.end.get()
        } else {
            other.end.get()
        };
        if hi >= lo { (hi - lo) + 1 } else { 0 }
    }

    /// Returns `true` iff `self` and `other` share at least `min_overlap` residues.
    #[inline]
    #[must_use]
    pub const fn overlaps_min_residues(self, other: Self, min_overlap: u16) -> bool {
        let ov = self.overlap_len_u16(other);
        ov > 0 && ov >= min_overlap
    }

    /// Returns `true` iff the overlap between `self` and `other` covers at least `min_pct`
    /// (`0..=100`) of the shorter span (`overlap * 100 >= min(len_a, len_b) * min_pct`).
    #[inline]
    #[must_use]
    pub const fn overlaps_shorter_pct(self, other: Self, min_pct: u8) -> bool {
        let ov = self.overlap_len_u16(other) as u32;
        let len_a = self.len_u16() as u32;
        let len_b = other.len_u16() as u32;
        let shorter = if len_a < len_b { len_a } else { len_b };
        ov * 100 >= shorter * (min_pct as u32)
    }

    /// Returns the closed `1-based` intersection `[max(start), min(end)]` of `self` and `other`,
    /// or `None` when the spans are disjoint.
    #[inline]
    #[must_use]
    pub const fn intersect(self, other: Self) -> Option<Self> {
        let lo = if self.start.get() > other.start.get() {
            self.start.get()
        } else {
            other.start.get()
        };
        let hi = if self.end.get() < other.end.get() {
            self.end.get()
        } else {
            other.end.get()
        };
        Self::from_raw_1based(lo, hi)
    }

    /// Returns the bounding hull `[min(start), max(end)]` of two optional spans, propagating
    /// whichever operand is `Some` when the other is `None`.
    #[inline]
    #[must_use]
    pub const fn union_opt(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (Some(x), Some(y)) => {
                let lo = if x.start.get() < y.start.get() {
                    x.start.get()
                } else {
                    y.start.get()
                };
                let hi = if x.end.get() > y.end.get() {
                    x.end.get()
                } else {
                    y.end.get()
                };
                Self::from_raw_1based(lo, hi)
            }
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        }
    }

    /// Clamps `self` to `[1, max_len]`, returning `None` when `max_len == 0` or `self.start > max_len`.
    #[inline]
    #[must_use]
    pub const fn clamp_to_len(self, max_len: u16) -> Option<Self> {
        if max_len == 0 || self.start.get() > max_len {
            return None;
        }
        let hi = if self.end.get() < max_len {
            self.end.get()
        } else {
            max_len
        };
        Self::from_raw_1based(self.start.get(), hi)
    }
}

/// Inter-column insertion junction in match-column space `S` (`INV-TRANSITIVE-A3M-I0-1`).
///
/// Explicitly separates leading `I_0` insertions anchored *before* column `0` from insertions
/// anchored *after* an already-emitted match column `col`, making the `q_pos > win_start`
/// off-by-one drop at `win_start == 0` unrepresentable.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum InsertJunction<S> {
    /// Leading `I_0` insertion state preceding match column `0`.
    LeadingBeforeZero,
    /// Inter-column or trailing `I_{col + 1}` insertion state immediately following match column `col`.
    After(Pos0<S>),
}

impl<S> InsertJunction<S> {
    /// Constructs the insertion junction corresponding to `emitted_match_cols` match columns
    /// already emitted (`0 -> LeadingBeforeZero`, `k >= 1 -> After(Pos0(k - 1))`).
    #[inline]
    #[must_use]
    pub fn from_emitted_match_cols(emitted_match_cols: usize) -> Option<Self> {
        if emitted_match_cols == 0 {
            Some(Self::LeadingBeforeZero)
        } else {
            Pos0::try_from_usize(emitted_match_cols - 1).map(Self::After)
        }
    }

    /// Returns `true` iff inline insertion bytes at this junction belong inside the half-open
    /// match-column slice `[win_start, win_end)`.
    ///
    /// - `LeadingBeforeZero` (`I_0`) belongs in the window iff `win_start == 0 && win_end > 0`
    ///   (or an empty-query `0..0` window at origin `win_start == 0`).
    /// - `After(col)` (`I_{col + 1}`) belongs in `[win_start, win_end)` iff its preceding match
    ///   column `col` lies inside `[win_start, win_end)`, i.e. `(col + 1) > win_start && (col + 1) <= win_end`.
    #[inline]
    #[must_use]
    pub const fn in_half_open_window(self, win_start: usize, win_end: usize) -> bool {
        match self {
            Self::LeadingBeforeZero => win_start == 0,
            Self::After(col) => {
                let next_col = col.as_usize() + 1;
                next_col > win_start && next_col <= win_end
            }
        }
    }
}

/// Private backing representation of [`FrameProjection<Src, Dst>`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum FrameProjectionRepr<Src, Dst> {
    /// Byte-for-byte identical residue sequences (`src == dst`, `0` mismatches).
    ExactIdentity { len: u16 },
    /// Equal-length canonical `AA_20` sequences (`src != dst`) whose `1:1` ungapped diagonal
    /// is proven strictly optimal across the entire semi-global Gotoh search space.
    UngappedSubstitutions { len: u16 },
    /// Explicit bidirectional partial bijection across aligned columns (handles overhangs, crops, indels, and IUPAC codes).
    Aligned {
        src_to_dst: Box<[Option<Pos0<Dst>>]>,
        dst_to_src: Box<[Option<Pos0<Src>>]>,
        aligned_pairs: u16,
    },
}

/// Certified bidirectional coordinate-frame projection between `Src` and `Dst` (`INV-COORD-WITNESS-PROJ-1`).
///
/// Replaces all unverified `seq_a.len() == seq_b.len()` coordinate identity proxies across
/// 1D/3D/MSA boundaries while keeping identical and point-mutated constructs `O(L)` and zero-heap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameProjection<Src, Dst> {
    repr: FrameProjectionRepr<Src, Dst>,
}

const GAP_OPEN_CERT: i32 = -11;
const GAP_EXTEND_CERT: i32 = -1;
const NEG_INF_CERT: i32 = -1_000_000_000;
const TIER1_D2_LIMIT_EXCLUSIVE: i32 = 32;
const TIER2_D2_LIMIT_INCLUSIVE: i32 = 64;
const MAX_TIER2_BAND_K: usize = 5;
const MAX_TIER2_BAND_SLOTS: usize = 2 * MAX_TIER2_BAND_K + 1;
const MIN_UNIQUE_SUBSTRING_FASTPATH_LEN: usize = 12;

// Compile-time algebraic proof of the canonical AA_20 BLOSUM62 self-score floor (`B[a,a] >= 4`)
// and pairwise deficit non-negativity (`B[a,a] + B[b,b] - 2*B[a,b] >= 0`) required by the Tier-1
// (`O(k)` endpoint self-score drop) and Tier-2 (`8u` band radius) diagonal optimality certificates.
const _: () = {
    let mut a = 0usize;
    while a < 20 {
        let b_aa = BLOSUM62_SCORES[a][a] as i32;
        assert!(b_aa >= 4);
        let mut b = 0usize;
        while b < 20 {
            let b_bb = BLOSUM62_SCORES[b][b] as i32;
            let b_ab = BLOSUM62_SCORES[a][b] as i32;
            assert!(b_aa + b_bb - 2 * b_ab >= 0);
            b += 1;
        }
        a += 1;
    }
};

impl<Src, Dst> FrameProjection<Src, Dst> {
    /// Builds a certified bidirectional coordinate projection between `src` and `dst`.
    ///
    /// - **`ExactIdentity`**: `src == dst` (`0` mismatches, zero heap allocations).
    /// - **`UngappedSubstitutions`**: `src.len() == dst.len() >= 1`, `src != dst`, all residues in
    ///   canonical `AA_20` (`0..20`), and certified `1:1` diagonal optimality via the transpose-symmetric
    ///   Tier-1 (`D_2 < 32`) / Tier-2 (`32 <= D_2 <= 64` stack-banded Gotoh) proof (zero heap allocations).
    /// - **`Aligned`**: Unique verbatim canonical substring fast path (`len >= 12`) or full semi-global
    ///   BLOSUM62 Gotoh `align_query_to_centroid` traceback.
    #[must_use]
    pub fn build(src: &[Residue], dst: &[Residue]) -> Self {
        if src.is_empty() || dst.is_empty() {
            if src.is_empty() && dst.is_empty() {
                return Self {
                    repr: FrameProjectionRepr::ExactIdentity { len: 0 },
                };
            }
            return Self {
                repr: FrameProjectionRepr::Aligned {
                    src_to_dst: vec![None; src.len()].into_boxed_slice(),
                    dst_to_src: vec![None; dst.len()].into_boxed_slice(),
                    aligned_pairs: 0,
                },
            };
        }

        if src.len() == dst.len() {
            if let Some(repr) = try_build_equal_len_projection(src, dst) {
                return Self { repr };
            }
        } else if src.iter().copied().all(Residue::is_canonical)
            && dst.iter().copied().all(Residue::is_canonical)
            && let Some(repr) = try_build_unique_canonical_substring(src, dst)
        {
            return Self { repr };
        }

        Self {
            repr: build_via_gotoh_alignment(src, dst),
        }
    }

    /// Returns `true` **only** when `src` and `dst` are byte-for-byte identical (`0` substitutions,
    /// `0` indels, `0` overhangs).
    ///
    /// Returns **`false`** on `UngappedSubstitutions`, forcing downstream callers (e.g., `Cys`
    /// disulfide/free-thiol pairing, wild-type identity checks, and epistatic site scoring) to
    /// re-validate mutated residue identities.
    #[inline]
    #[must_use]
    pub const fn is_exact_sequence_identity(&self) -> bool {
        matches!(self.repr, FrameProjectionRepr::ExactIdentity { .. })
    }

    /// Returns `true` when `src` and `dst` map `1:1` at identical `0..len` indices (`ExactIdentity`
    /// or certified `UngappedSubstitutions`).
    #[inline]
    #[must_use]
    pub const fn is_one_to_one(&self) -> bool {
        matches!(
            self.repr,
            FrameProjectionRepr::ExactIdentity { .. }
                | FrameProjectionRepr::UngappedSubstitutions { .. }
        )
    }

    /// Number of bidirectionally aligned `(Src, Dst)` residue pairs.
    #[inline]
    #[must_use]
    pub const fn aligned_pair_count(&self) -> usize {
        match self.repr {
            FrameProjectionRepr::ExactIdentity { len }
            | FrameProjectionRepr::UngappedSubstitutions { len } => len as usize,
            FrameProjectionRepr::Aligned { aligned_pairs, .. } => aligned_pairs as usize,
        }
    }

    /// Projects a `0-based` coordinate from `Src` into `Dst` (`None` if unaligned / in overhang or deletion).
    #[inline]
    #[must_use]
    pub fn project_0based(&self, src_idx: Pos0<Src>) -> Option<Pos0<Dst>> {
        match &self.repr {
            FrameProjectionRepr::ExactIdentity { len }
            | FrameProjectionRepr::UngappedSubstitutions { len } => (src_idx.get() < *len)
                .then(|| Pos0::new(src_idx.get()))
                .flatten(),
            FrameProjectionRepr::Aligned { src_to_dst, .. } => {
                src_to_dst.get(src_idx.as_usize()).copied().flatten()
            }
        }
    }

    /// Projects a `0-based` coordinate from `Dst` back into `Src` (`None` if unaligned / in overhang or insertion).
    #[inline]
    #[must_use]
    pub fn project_back_0based(&self, dst_idx: Pos0<Dst>) -> Option<Pos0<Src>> {
        match &self.repr {
            FrameProjectionRepr::ExactIdentity { len }
            | FrameProjectionRepr::UngappedSubstitutions { len } => (dst_idx.get() < *len)
                .then(|| Pos0::new(dst_idx.get()))
                .flatten(),
            FrameProjectionRepr::Aligned { dst_to_src, .. } => {
                dst_to_src.get(dst_idx.as_usize()).copied().flatten()
            }
        }
    }

    /// Convenience helper projecting a raw `0-based` `usize` index from `Src` into `Pos0<Dst>`.
    #[inline]
    #[must_use]
    pub fn project_raw_0based(&self, src_idx: usize) -> Option<Pos0<Dst>> {
        Pos0::try_from_usize(src_idx).and_then(|p| self.project_0based(p))
    }

    /// Convenience helper projecting a raw `0-based` `usize` index from `Dst` back into `Pos0<Src>`.
    #[inline]
    #[must_use]
    pub fn project_back_raw_0based(&self, dst_idx: usize) -> Option<Pos0<Src>> {
        Pos0::try_from_usize(dst_idx).and_then(|p| self.project_back_0based(p))
    }

    /// Projects a `1-based` coordinate from `Src` into `Dst`.
    #[inline]
    #[must_use]
    pub fn project_1based(&self, src_pos: Pos1<Src>) -> Option<Pos1<Dst>> {
        self.project_0based(src_pos.to_0based())
            .map(Pos0::to_1based)
    }

    /// Projects a `1-based` coordinate from `Dst` back into `Src`.
    #[inline]
    #[must_use]
    pub fn project_back_1based(&self, dst_pos: Pos1<Dst>) -> Option<Pos1<Src>> {
        self.project_back_0based(dst_pos.to_0based())
            .map(Pos0::to_1based)
    }

    /// Returns the exact inverse projection `FrameProjection<Dst, Src>`.
    #[must_use]
    pub fn invert(&self) -> FrameProjection<Dst, Src> {
        let repr = match &self.repr {
            FrameProjectionRepr::ExactIdentity { len } => {
                FrameProjectionRepr::ExactIdentity { len: *len }
            }
            FrameProjectionRepr::UngappedSubstitutions { len } => {
                FrameProjectionRepr::UngappedSubstitutions { len: *len }
            }
            FrameProjectionRepr::Aligned {
                src_to_dst,
                dst_to_src,
                aligned_pairs,
            } => FrameProjectionRepr::Aligned {
                src_to_dst: dst_to_src.clone(),
                dst_to_src: src_to_dst.clone(),
                aligned_pairs: *aligned_pairs,
            },
        };
        FrameProjection { repr }
    }
}

/// Shared pre-Gotoh fast-path classification used by both [`FrameProjection::build`] and
/// zero-allocation batch evaluation (`INV-BATCH-EVAL-FASTPATH-2`), guaranteeing 100% parity
/// on `ExactIdentity` (including `Residue::X`-containing centroids), `UngappedSubstitutions`,
/// and unique canonical verbatim substrings.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PreGotohProjectionKind {
    /// Byte-for-byte identical residue sequences (`src == dst`, `len <= u16::MAX`).
    ExactIdentity,
    /// Equal-length canonical `AA_20` sequences whose `1:1` diagonal is proven strictly optimal.
    UngappedSubstitutions,
    /// Unique verbatim canonical substring (`len >= 12`) embedded at `(src_start, dst_start)`.
    UniqueSubstring {
        src_start: usize,
        dst_start: usize,
        len: usize,
    },
}

/// Classifies `(src, dst)` through [`FrameProjection::build`]'s exact pre-Gotoh fast-path cascade
/// without allocating heap projection tables (`INV-BATCH-EVAL-FASTPATH-2`).
#[must_use]
pub(crate) fn classify_pre_gotoh_projection(
    src: &[Residue],
    dst: &[Residue],
) -> Option<PreGotohProjectionKind> {
    if src.is_empty() || dst.is_empty() {
        return (src.is_empty() && dst.is_empty()).then_some(PreGotohProjectionKind::ExactIdentity);
    }
    if src.len() == dst.len() {
        let len = u16::try_from(src.len()).ok()?;
        if len > Pos0::<Construct>::MAX_RAW.saturating_add(1) {
            return None;
        }
        if src == dst {
            return Some(PreGotohProjectionKind::ExactIdentity);
        }
        return check_equal_len_ungapped_substitutions(src, dst)
            .then_some(PreGotohProjectionKind::UngappedSubstitutions);
    }
    let max_pos_len = usize::from(Pos0::<Construct>::MAX_RAW).saturating_add(1);
    let min_len = src.len().min(dst.len());
    if min_len < MIN_UNIQUE_SUBSTRING_FASTPATH_LEN
        || src.len() > max_pos_len
        || dst.len() > max_pos_len
    {
        return None;
    }
    if !src.iter().copied().all(Residue::is_canonical)
        || !dst.iter().copied().all(Residue::is_canonical)
    {
        return None;
    }
    if src.len() < dst.len() {
        let offset = find_unique_subslice(dst, src)?;
        Some(PreGotohProjectionKind::UniqueSubstring {
            src_start: 0,
            dst_start: offset,
            len: src.len(),
        })
    } else {
        let offset = find_unique_subslice(src, dst)?;
        Some(PreGotohProjectionKind::UniqueSubstring {
            src_start: offset,
            dst_start: 0,
            len: dst.len(),
        })
    }
}

/// Single-pass `O(L)` equal-length ungapped diagonal optimality check (`src.len() == dst.len() >= 1`, `src != dst`).
fn check_equal_len_ungapped_substitutions(src: &[Residue], dst: &[Residue]) -> bool {
    let mut d2_deficit: i32 = 0;
    for (&s_aa, &d_aa) in src.iter().zip(dst.iter()) {
        if s_aa == d_aa {
            if !s_aa.is_canonical() {
                return false;
            }
        } else {
            if !s_aa.is_canonical() || !d_aa.is_canonical() {
                return false;
            }
            let s_idx = s_aa.as_usize();
            let d_idx = d_aa.as_usize();
            let b_ss = i32::from(BLOSUM62_SCORES[s_idx][s_idx]);
            let b_dd = i32::from(BLOSUM62_SCORES[d_idx][d_idx]);
            let b_sd = i32::from(BLOSUM62_SCORES[s_idx][d_idx]);
            d2_deficit += b_ss + b_dd - 2 * b_sd;
            if d2_deficit > TIER2_D2_LIMIT_INCLUSIVE {
                return false;
            }
        }
    }
    certify_ungapped_diagonal_from_deficit(src, dst, d2_deficit)
}

/// Single-pass `O(L)` equal-length projection classifier (`ExactIdentity` or certified `UngappedSubstitutions`).
///
/// Precondition: `src.len() == dst.len() >= 1`.
fn try_build_equal_len_projection<Src, Dst>(
    src: &[Residue],
    dst: &[Residue],
) -> Option<FrameProjectionRepr<Src, Dst>> {
    let Ok(len) = u16::try_from(src.len()) else {
        return None;
    };
    if len > Pos0::<Src>::MAX_RAW.saturating_add(1) {
        return None;
    }
    if src == dst {
        return Some(FrameProjectionRepr::ExactIdentity { len });
    }
    check_equal_len_ungapped_substitutions(src, dst)
        .then_some(FrameProjectionRepr::UngappedSubstitutions { len })
}

/// Certifies in `O(1)`/`O(L)` (Tier-1, `D_2 < 32`) or `O(K * L)` stack-banded Gotoh (Tier-2, `32 <= D_2 <= 64`)
/// that the `1:1` ungapped diagonal strictly beats every non-diagonal alignment in the semi-global
/// BLOSUM62 Gotoh search space, with 100% `src <-> dst` transpose symmetry.
///
/// Preconditions enforced by caller: `src.len() == dst.len() >= 1`, `src != dst`, all residues
/// in `src` and `dst` satisfy [`Residue::is_canonical`], and `0 <= d2_deficit <= TIER2_D2_LIMIT_INCLUSIVE`.
fn certify_ungapped_diagonal_from_deficit(
    src: &[Residue],
    dst: &[Residue],
    d2_deficit: i32,
) -> bool {
    let len = src.len();
    // Phase 1 (all 0 <= D_2 <= 64): certify every gapless terminal-overhang shift
    // |k| in 1..=min(D_2 / 8, L - 1) using the exact O(k) endpoint self-score drop bound.
    let k_max = usize::try_from(d2_deficit.max(0) / 8)
        .unwrap_or(0)
        .min(len.saturating_sub(1));
    let mut s_diag_cached: Option<i32> = None;
    for k in 1..=k_max {
        // Since 2*B[a,b] <= B[a,a] + B[b,b] for all canonical a,b,
        // 2*shift_pos(k) <= T - dropped_pos(k) and 2*S_diag = T - D_2.
        // Whenever dropped_pos(k) > D_2, shift_pos(k) < S_diag holds strictly in O(k) time.
        let mut dropped_pos: i32 = 0;
        let mut dropped_neg: i32 = 0;
        for offset in 0..k {
            let d_head = dst[offset].as_usize();
            let s_tail = src[len - k + offset].as_usize();
            dropped_pos +=
                i32::from(BLOSUM62_SCORES[d_head][d_head] + BLOSUM62_SCORES[s_tail][s_tail]);

            let s_head = src[offset].as_usize();
            let d_tail = dst[len - k + offset].as_usize();
            dropped_neg +=
                i32::from(BLOSUM62_SCORES[s_head][s_head] + BLOSUM62_SCORES[d_tail][d_tail]);
        }
        let check_pos = dropped_pos <= d2_deficit;
        let check_neg = dropped_neg <= d2_deficit;
        if check_pos || check_neg {
            let s_diag = *s_diag_cached.get_or_insert_with(|| {
                src.iter()
                    .zip(dst.iter())
                    .map(|(&s, &d)| i32::from(BLOSUM62_SCORES[s.as_usize()][d.as_usize()]))
                    .sum()
            });
            if check_pos && s_diag <= gapless_shift_score(&src[..len - k], &dst[k..]) {
                return false;
            }
            if check_neg && s_diag <= gapless_shift_score(&src[k..], &dst[..len - k]) {
                return false;
            }
        }
    }

    if d2_deficit < TIER1_D2_LIMIT_EXCLUSIVE {
        // Any path with r >= 1 paid internal gaps satisfies 4*(2u) - 2G >= 24 + 8*1 = 32 > D_2.
        return true;
    }

    // Phase 2 (`32 <= D_2 <= 64`): all gapless shifts (r = 0) are already certified above.
    // Any path with r >= 1 paid internal gaps (total length G_len >= r) visiting diagonal |c - q| = K
    // satisfies G_len >= (K - |delta_start|) + (K - |delta_end|) => 4|delta_start| + 4|delta_end| + 4*G_len >= 8*K,
    // so 4*(2u) - 2G = 22*r + 6*G_len + 4|delta_start| + 4|delta_end| >= 22 + 2 + 8*K = 24 + 8*K.
    // Thus no path with r >= 1 paid internal gaps can beat S_diag while visiting |c - q| > (D_2 - 24) / 8 in 1..=5.
    let gapped_band_k = usize::try_from((d2_deficit - 24) / 8)
        .unwrap_or(MAX_TIER2_BAND_K)
        .clamp(1, MAX_TIER2_BAND_K);
    certify_banded_gotoh_strictly_diagonal(src, dst, gapped_band_k)
}

#[inline]
fn gapless_shift_score(lhs: &[Residue], rhs: &[Residue]) -> i32 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&l, &r)| i32::from(BLOSUM62_SCORES[l.as_usize()][r.as_usize()]))
        .sum()
}

/// Evaluates the exact semi-global Gotoh recurrence restricted to `|c - q| <= band_k` (`band_k <= 5`)
/// on stack-allocated `[i32; 11]` buffers, returning `true` iff the pure `1:1` diagonal score
/// strictly exceeds the maximum score of every non-diagonal path in the band.
fn certify_banded_gotoh_strictly_diagonal(src: &[Residue], dst: &[Residue], band_k: usize) -> bool {
    let len = src.len();
    let max_slot = 2 * band_k;
    let mut h_band = [NEG_INF_CERT; MAX_TIER2_BAND_SLOTS];
    let mut f_band = [NEG_INF_CERT; MAX_TIER2_BAND_SLOTS];

    let init_c_end = band_k.min(len);
    for c in 0..=init_c_end {
        h_band[c + band_k] = if c == len { NEG_INF_CERT } else { 0 };
    }

    let mut diag_pure: i32 = 0;
    let mut diag_alt: i32 = NEG_INF_CERT;
    let gap_first = GAP_OPEN_CERT + GAP_EXTEND_CERT;

    for q in 1..=len {
        let is_last_q = q == len;
        let scores_q = &BLOSUM62_SCORES[src[q - 1].as_usize()];
        let (e_open, e_ext) = if is_last_q {
            (0, 0)
        } else {
            (gap_first, GAP_EXTEND_CERT)
        };

        let c_start = q.saturating_sub(band_k);
        let c_end = (q + band_k).min(len);
        let mut next_h = [NEG_INF_CERT; MAX_TIER2_BAND_SLOTS];
        let mut next_f = [NEG_INF_CERT; MAX_TIER2_BAND_SLOTS];

        if c_start == 0 {
            next_h[band_k - q] = if is_last_q { NEG_INF_CERT } else { 0 };
        }

        let c_first = c_start.max(1);
        let mut e_val = NEG_INF_CERT;
        let mut h_left = if c_start == 0 {
            next_h[band_k - q]
        } else {
            NEG_INF_CERT
        };

        for c in c_first..=c_end {
            let slot = c + band_k - q;
            let sub_score = i32::from(scores_q[dst[c - 1].as_usize()]);

            let (h_up, f_up) = if slot < max_slot {
                (h_band[slot + 1], f_band[slot + 1])
            } else {
                (NEG_INF_CERT, NEG_INF_CERT)
            };
            let (f_open_c, f_ext_c) = if c == len {
                (0, 0)
            } else {
                (gap_first, GAP_EXTEND_CERT)
            };
            let f_curr = (f_up + f_ext_c).max(h_up + f_open_c);
            let e_curr = (e_val + e_ext).max(h_left + e_open);
            e_val = e_curr;
            let best_gap = f_curr.max(e_curr);

            let h_curr = if c == q {
                let next_pure = diag_pure + sub_score;
                let alt_from_diag = if diag_alt <= NEG_INF_CERT / 2 {
                    NEG_INF_CERT
                } else {
                    diag_alt + sub_score
                };
                let next_alt = alt_from_diag.max(best_gap);
                diag_pure = next_pure;
                diag_alt = next_alt;
                next_pure.max(next_alt)
            } else {
                let h_diag = h_band[slot];
                let diag = if h_diag <= NEG_INF_CERT / 2 {
                    NEG_INF_CERT
                } else {
                    h_diag + sub_score
                };
                diag.max(best_gap)
            };

            next_f[slot] = f_curr;
            next_h[slot] = h_curr;
            h_left = h_curr;
        }

        h_band = next_h;
        f_band = next_f;
    }

    diag_pure > diag_alt
}

/// Fast `O(L_long * L_short)` unique verbatim substring detector for canonical `AA_20` sequences
/// when the shorter sequence has length `>= 12` (e.g., N/C-tagged or N/C-cropped constructs).
///
/// Because every residue in both slices is canonical `AA_20` (`B(a, b) < B(a, a)` for `a != b`),
/// an exact ungapped match of all `L_short` residues with zero paid terminal overhangs achieves the
/// theoretical global upper bound `sum_{i=0..L_short-1} B(short[i], short[i])`, and uniqueness of
/// the substring occurrence guarantees a unique optimal alignment with 100% transpose symmetry.
fn try_build_unique_canonical_substring<Src, Dst>(
    src: &[Residue],
    dst: &[Residue],
) -> Option<FrameProjectionRepr<Src, Dst>> {
    let min_len = src.len().min(dst.len());
    if min_len < MIN_UNIQUE_SUBSTRING_FASTPATH_LEN {
        return None;
    }
    let aligned_pairs = u16::try_from(min_len).ok()?;

    if src.len() < dst.len() {
        let offset = find_unique_subslice(dst, src)?;
        let mut src_to_dst = Vec::with_capacity(src.len());
        let mut dst_to_src = vec![None; dst.len()];
        for s_idx in 0..src.len() {
            let d_idx = offset + s_idx;
            let s_pos = Pos0::try_from_usize(s_idx)?;
            let d_pos = Pos0::try_from_usize(d_idx)?;
            src_to_dst.push(Some(d_pos));
            dst_to_src[d_idx] = Some(s_pos);
        }
        Some(FrameProjectionRepr::Aligned {
            src_to_dst: src_to_dst.into_boxed_slice(),
            dst_to_src: dst_to_src.into_boxed_slice(),
            aligned_pairs,
        })
    } else {
        let offset = find_unique_subslice(src, dst)?;
        let mut src_to_dst = vec![None; src.len()];
        let mut dst_to_src = Vec::with_capacity(dst.len());
        for d_idx in 0..dst.len() {
            let s_idx = offset + d_idx;
            let s_pos = Pos0::try_from_usize(s_idx)?;
            let d_pos = Pos0::try_from_usize(d_idx)?;
            src_to_dst[s_idx] = Some(d_pos);
            dst_to_src.push(Some(s_pos));
        }
        Some(FrameProjectionRepr::Aligned {
            src_to_dst: src_to_dst.into_boxed_slice(),
            dst_to_src: dst_to_src.into_boxed_slice(),
            aligned_pairs,
        })
    }
}

fn find_unique_subslice(haystack: &[Residue], needle: &[Residue]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let mut found: Option<usize> = None;
    for (idx, window) in haystack.windows(needle.len()).enumerate() {
        if window == needle {
            if found.is_some() {
                return None;
            }
            found = Some(idx);
        }
    }
    found
}

fn build_via_gotoh_alignment<Src, Dst>(
    src: &[Residue],
    dst: &[Residue],
) -> FrameProjectionRepr<Src, Dst> {
    let aln = align_query_to_centroid(src, dst);
    let mut src_to_dst = vec![None; src.len()];
    let mut dst_to_src = vec![None; dst.len()];
    let mut s_pos = usize::from(aln.query_to_centroid.start_pos);
    let mut d_pos = 0usize;
    let mut aligned_pairs = 0u16;

    for op in &aln.query_to_centroid.ops {
        match op {
            DeltaOp::Match { len } => {
                let run = usize::from(len.get());
                for _ in 0..run {
                    if let (Some(sp), Some(dp)) =
                        (Pos0::try_from_usize(s_pos), Pos0::try_from_usize(d_pos))
                        && s_pos < src_to_dst.len()
                        && d_pos < dst_to_src.len()
                    {
                        src_to_dst[s_pos] = Some(dp);
                        dst_to_src[d_pos] = Some(sp);
                        aligned_pairs = aligned_pairs.saturating_add(1);
                    }
                    s_pos = s_pos.saturating_add(1);
                    d_pos = d_pos.saturating_add(1);
                }
            }
            DeltaOp::Substitute { ranks } => {
                for _ in 0..ranks.len() {
                    if let (Some(sp), Some(dp)) =
                        (Pos0::try_from_usize(s_pos), Pos0::try_from_usize(d_pos))
                        && s_pos < src_to_dst.len()
                        && d_pos < dst_to_src.len()
                    {
                        src_to_dst[s_pos] = Some(dp);
                        dst_to_src[d_pos] = Some(sp);
                        aligned_pairs = aligned_pairs.saturating_add(1);
                    }
                    s_pos = s_pos.saturating_add(1);
                    d_pos = d_pos.saturating_add(1);
                }
            }
            DeltaOp::Insert { residues } => {
                d_pos = d_pos.saturating_add(residues.len());
            }
            DeltaOp::Delete { len } => {
                s_pos = s_pos.saturating_add(usize::from(len.get()));
            }
        }
    }

    FrameProjectionRepr::Aligned {
        src_to_dst: src_to_dst.into_boxed_slice(),
        dst_to_src: dst_to_src.into_boxed_slice(),
        aligned_pairs,
    }
}

/// 1-based inclusive `[start_1based..=end_1based]` span of a member sequence's centroid-aligned core
/// (`INV-PVPACK-OVERHANG-1`).
///
/// Computed in $O(1)$ from `MemberFrameView` (`start_1based = n_prefix_len + 1`,
/// `end_1based = seq_len - c_suffix_len`) or `1..=seq_len` for centroids, singletons, and `.p3d` chains.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AlignedCoreSpan {
    pub start_1based: u16,
    pub end_1based: u16,
}

impl AlignedCoreSpan {
    /// Constructs a validated 1-based inclusive [`AlignedCoreSpan`] (`1 <= start_1based <= end_1based`).
    #[inline]
    #[must_use]
    pub const fn new(start_1based: u16, end_1based: u16) -> Option<Self> {
        if start_1based >= 1 && start_1based <= end_1based {
            Some(Self {
                start_1based,
                end_1based,
            })
        } else {
            None
        }
    }

    /// Constructs the full-length `[1..=seq_len]` span for a centroid, singleton, or uncropped sequence.
    #[inline]
    #[must_use]
    pub const fn full_length(seq_len: u16) -> Self {
        Self {
            start_1based: if seq_len == 0 { 0 } else { 1 },
            end_1based: seq_len,
        }
    }

    /// Returns the number of residues inside this aligned core span.
    #[inline]
    #[must_use]
    pub const fn core_len(self) -> u16 {
        if self.start_1based == 0 || self.end_1based < self.start_1based {
            0
        } else {
            self.end_1based - self.start_1based + 1
        }
    }

    /// Converts a non-empty aligned core span (`1 <= start_1based <= end_1based`) into a
    /// validated [`MemberSpan1`], returning `None` on empty/all-gap `(0, 0)` spans.
    #[inline]
    #[must_use]
    pub const fn as_member_span1(self) -> Option<MemberSpan1> {
        MemberSpan1::from_raw_1based(self.start_1based, self.end_1based)
    }
}

/// Flexible `1-based` construct mutagenesis window input accepting either canonical
/// `{ "start": u16, "end": u16 }` (`Span1`) or legacy 2-element `[start, end]` arrays across
/// MCP, REST, and WASM boundaries while serializing strictly as `{ "start": u16, "end": u16 }`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MutagenesisSpanInput(pub ConstructSpan1);

impl MutagenesisSpanInput {
    /// Unwraps the validated [`ConstructSpan1`].
    #[inline]
    #[must_use]
    pub const fn span(self) -> ConstructSpan1 {
        self.0
    }
}

impl From<ConstructSpan1> for MutagenesisSpanInput {
    #[inline]
    fn from(span: ConstructSpan1) -> Self {
        Self(span)
    }
}

impl From<MutagenesisSpanInput> for ConstructSpan1 {
    #[inline]
    fn from(input: MutagenesisSpanInput) -> Self {
        input.0
    }
}

impl Serialize for MutagenesisSpanInput {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for MutagenesisSpanInput {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum RawInput {
            Object { start: u16, end: u16 },
            Pair([u16; 2]),
        }
        let (start, end) = match RawInput::deserialize(deserializer).map_err(|_| {
            serde::de::Error::custom(
                "scan_mutagenesis_span must be {\"start\": u16, \"end\": u16} or [start, end] with 1 <= start <= end <= 65535",
            )
        })? {
            RawInput::Object { start, end } | RawInput::Pair([start, end]) => (start, end),
        };
        if start == 0 || end == 0 {
            return Err(serde::de::Error::custom(format!(
                "Invalid scan_mutagenesis_span: coordinates must be >= 1 (got start={start}, end={end})"
            )));
        }
        if start > end {
            return Err(serde::de::Error::custom(format!(
                "Invalid scan_mutagenesis_span: start ({start}) must be <= end ({end})"
            )));
        }
        ConstructSpan1::from_raw_1based(start, end)
            .map(Self)
            .ok_or_else(|| {
                serde::de::Error::custom(format!(
                    "Invalid scan_mutagenesis_span: start ({start}) must be <= end ({end})"
                ))
            })
    }
}

/// Exact 1-based member residue span `(member_start_1based, emitted_non_gap_len)` emitted during
/// a single `.a3m` projection pass (`INV-A3M-SPAN-BIJECTION-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EmittedRowSpan {
    /// 1-based member coordinate of the first emitted non-gap residue (`1` when `emitted_non_gap_len == 0`
    /// or when projection starts at the biological N-terminus).
    pub member_start_1based: u16,
    /// Exact count of non-gap uppercase/lowercase amino-acid residues emitted into the `.a3m` row.
    pub emitted_non_gap_len: u16,
}

impl EmittedRowSpan {
    /// Empty `.a3m` row projection (`0` emitted non-gap residues, e.g. all-gap column window).
    pub const EMPTY: Self = Self {
        member_start_1based: 1,
        emitted_non_gap_len: 0,
    };

    /// Full-sequence `[1..=seq_len]` `.a3m` row projection (e.g. centroid or direct-PSSM rescue).
    #[inline]
    #[must_use]
    pub const fn full_length(seq_len: u16) -> Self {
        Self {
            member_start_1based: 1,
            emitted_non_gap_len: seq_len,
        }
    }

    /// Returns the inclusive 1-based end coordinate (`member_start_1based + emitted_non_gap_len - 1`)
    /// when `emitted_non_gap_len > 0`.
    #[inline]
    #[must_use]
    pub const fn member_end_1based_inclusive(self) -> Option<u16> {
        if self.emitted_non_gap_len == 0 || self.member_start_1based == 0 {
            None
        } else {
            self.member_start_1based
                .checked_add(self.emitted_non_gap_len - 1)
        }
    }

    /// Rebases `self` after stripping `leading_clipped` N-terminal and `trailing_clipped`
    /// C-terminal target overhang residues (`INV-COLABFOLD-EXPANDALN-1`).
    #[inline]
    #[must_use]
    pub const fn rebase_clipped(self, leading_clipped: u16, trailing_clipped: u16) -> Self {
        let total_clipped = leading_clipped.saturating_add(trailing_clipped);
        if self.emitted_non_gap_len <= total_clipped {
            Self::EMPTY
        } else {
            Self {
                member_start_1based: self.member_start_1based.saturating_add(leading_clipped),
                emitted_non_gap_len: self.emitted_non_gap_len - total_clipped,
            }
        }
    }
}

// Compile-time hardware niche assertions (`INV-COORD-NICHE-2B`).
const _: () = {
    assert!(core::mem::size_of::<Option<MutagenesisSpanInput>>() == 4);
    assert!(core::mem::size_of::<CanonicalPos0>() == 2);
    assert!(core::mem::size_of::<Option<CanonicalPos0>>() == 2);
    assert!(core::mem::size_of::<CanonicalPos1>() == 2);
    assert!(core::mem::size_of::<Option<CanonicalPos1>>() == 2);
    assert!(core::mem::size_of::<ConstructPos0>() == 2);
    assert!(core::mem::size_of::<Option<ConstructPos0>>() == 2);
    assert!(core::mem::size_of::<ConstructPos1>() == 2);
    assert!(core::mem::size_of::<Option<ConstructPos1>>() == 2);
    assert!(core::mem::size_of::<ModelAtomIdx0>() == 2);
    assert!(core::mem::size_of::<Option<ModelAtomIdx0>>() == 2);
    assert!(core::mem::size_of::<ModelAtomPos1>() == 2);
    assert!(core::mem::size_of::<Option<ModelAtomPos1>>() == 2);
    assert!(core::mem::size_of::<CentroidCol0>() == 2);
    assert!(core::mem::size_of::<Option<CentroidCol0>>() == 2);
    assert!(core::mem::size_of::<CentroidCol1>() == 2);
    assert!(core::mem::size_of::<Option<CentroidCol1>>() == 2);
    assert!(core::mem::size_of::<MemberPos0>() == 2);
    assert!(core::mem::size_of::<Option<MemberPos0>>() == 2);
    assert!(core::mem::size_of::<MemberPos1>() == 2);
    assert!(core::mem::size_of::<Option<MemberPos1>>() == 2);
    assert!(core::mem::size_of::<QueryCol0>() == 2);
    assert!(core::mem::size_of::<Option<QueryCol0>>() == 2);
    assert!(core::mem::size_of::<QueryCol1>() == 2);
    assert!(core::mem::size_of::<Option<QueryCol1>>() == 2);

    assert!(core::mem::size_of::<CanonicalSpan0>() == 4);
    assert!(core::mem::size_of::<Option<CanonicalSpan0>>() == 4);
    assert!(core::mem::size_of::<ConstructSpan0>() == 4);
    assert!(core::mem::size_of::<Option<ConstructSpan0>>() == 4);
    assert!(core::mem::size_of::<ModelAtomSpan0>() == 4);
    assert!(core::mem::size_of::<Option<ModelAtomSpan0>>() == 4);
    assert!(core::mem::size_of::<CentroidColSpan0>() == 4);
    assert!(core::mem::size_of::<Option<CentroidColSpan0>>() == 4);
    assert!(core::mem::size_of::<MemberSpan0>() == 4);
    assert!(core::mem::size_of::<Option<MemberSpan0>>() == 4);
    assert!(core::mem::size_of::<QueryColSpan0>() == 4);
    assert!(core::mem::size_of::<Option<QueryColSpan0>>() == 4);
    assert!(core::mem::size_of::<Span1<Construct>>() == 4);
    assert!(core::mem::size_of::<Option<Span1<Construct>>>() == 4);
    assert!(core::mem::size_of::<InsertJunction<QueryCol>>() == 2);
    assert!(core::mem::size_of::<Option<InsertJunction<QueryCol>>>() == 4);
};

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    use crate::test_helpers::parse_seq;

    #[test]
    fn mutagenesis_span_input_deser_errors_distinguish_inverted_zero_and_shape() {
        let valid_pair: MutagenesisSpanInput =
            serde_json::from_str("[10, 25]").expect("valid pair span");
        assert_eq!(valid_pair.span().start_1based(), 10);
        assert_eq!(valid_pair.span().end_1based(), 25);

        let valid_obj: MutagenesisSpanInput =
            serde_json::from_str(r#"{"start": 10, "end": 25}"#).expect("valid obj span");
        assert_eq!(valid_obj, valid_pair);

        for raw in ["[120, 90]", r#"{"start": 120, "end": 90}"#] {
            let err = serde_json::from_str::<MutagenesisSpanInput>(raw)
                .expect_err("inverted span must fail")
                .to_string();
            assert_eq!(
                err,
                "Invalid scan_mutagenesis_span: start (120) must be <= end (90)"
            );
        }

        for raw in ["[0, 8]", r#"{"start": 0, "end": 8}"#, "[5, 0]"] {
            let err = serde_json::from_str::<MutagenesisSpanInput>(raw)
                .expect_err("zero coordinate must fail")
                .to_string();
            assert!(
                err.contains("coordinates must be >= 1"),
                "expected 1-based coordinate error, got: {err}"
            );
        }

        let shape_err = serde_json::from_str::<MutagenesisSpanInput>(r#""1..8""#)
            .expect_err("string shape must fail")
            .to_string();
        assert!(
            shape_err.contains("scan_mutagenesis_span must be"),
            "expected shape error, got: {shape_err}"
        );
    }

    #[test]
    fn pos0_pos1_span_bijection_and_bounds() {
        let p0 = ConstructPos0::new(0).expect("0 valid");
        assert_eq!(p0.to_1based().get(), 1);
        assert_eq!(p0.to_1based().to_0based(), p0);

        let max0 = ConstructPos0::new(u16::MAX - 1).expect("65534 valid");
        assert_eq!(max0.to_1based().get(), u16::MAX);
        assert_eq!(max0.to_1based().to_0based(), max0);
        assert!(ConstructPos0::new(u16::MAX).is_none());
        assert!(ConstructPos1::new(0).is_none());

        let sp1 = Span1::<Construct>::from_raw_1based(1, u16::MAX).expect("max span1");
        assert_eq!(sp1.len_nonzero().get(), u16::MAX);
        assert_eq!(sp1.start_1based(), 1);
        assert_eq!(sp1.end_1based(), u16::MAX);
        assert_eq!(sp1.len_u16(), u16::MAX);
        assert_eq!(sp1.len(), usize::from(u16::MAX));
        assert!(!sp1.is_empty());
        assert_eq!(sp1.to_span0().to_span1(), sp1);
        assert_eq!(sp1.try_to_span0().map(Span0::to_span1), Some(sp1));
        assert!(Span1::<Construct>::from_raw_1based(10, 9).is_none());

        let c_span1 = CanonicalSpan1::from_raw_1based(21, 100).expect("valid canonical span1");
        let c_json = serde_json::to_string(&c_span1).expect("serialize span1");
        assert_eq!(c_json, r#"{"start":21,"end":100}"#);
        let c_rt: CanonicalSpan1 = serde_json::from_str(&c_json).expect("deserialize span1");
        assert_eq!(c_rt, c_span1);
        assert!(serde_json::from_str::<CanonicalSpan1>(r#"{"start":0,"end":10}"#).is_err());
        assert!(serde_json::from_str::<CanonicalSpan1>(r#"{"start":12,"end":10}"#).is_err());

        let poly_res = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let full_poly = PolypeptideSlice::full_length(&poly_res);
        assert_eq!(full_poly.termini(), SequenceTermini::BOTH_INTACT);
        assert_eq!(full_poly.len(), 20);
        assert!(!full_poly.is_empty());
        assert_eq!(
            full_poly.subslice(0..20).map(|s| s.termini()),
            Some(SequenceTermini::BOTH_INTACT)
        );
        assert_eq!(
            full_poly.subslice(0..10).map(|s| s.termini()),
            Some(SequenceTermini::INTACT_N)
        );
        assert_eq!(
            full_poly.subslice(10..20).map(|s| s.termini()),
            Some(SequenceTermini::INTACT_C)
        );
        assert_eq!(
            full_poly.subslice(5..15).map(|s| s.termini()),
            Some(SequenceTermini::NONE)
        );
        assert!(full_poly.subslice(15..25).is_none());
        let cropped_poly = PolypeptideSlice::cropped(&poly_res);
        assert_eq!(
            cropped_poly.subslice(0..20).map(|s| s.termini()),
            Some(SequenceTermini::NONE)
        );

        let full_65535 = CanonicalSpan0::from_raw(0, u16::MAX).expect("0..65535 valid");
        assert_eq!(full_65535.end_exclusive(), u16::MAX);
        assert_eq!(full_65535.start_1based(), 1);
        assert_eq!(full_65535.end_1based(), u16::MAX);
        assert_eq!(full_65535.clamp_to_len(40), 0..40);

        let tail_1 = CanonicalSpan0::from_raw(u16::MAX - 1, 1).expect("65534..65535 valid");
        assert!(full_65535.overlaps(tail_1));
        assert!(full_65535 < tail_1);
        assert!(CanonicalSpan0::from_raw(0, 0).is_none());
        assert!(CanonicalSpan0::from_raw(u16::MAX, 1).is_none());
        assert!(CanonicalSpan0::from_raw(1, u16::MAX).is_none());

        let json = serde_json::to_string(&CanonicalSpan0::from_raw(20, 80).expect("valid"))
            .expect("serialize span0");
        assert_eq!(json, r#"{"start":20,"len":80}"#);
        let roundtrip: CanonicalSpan0 = serde_json::from_str(&json).expect("deserialize span0");
        assert_eq!(roundtrip, CanonicalSpan0::from_raw(20, 80).expect("valid"));
        assert!(serde_json::from_str::<CanonicalSpan0>(r#"{"start":0,"len":0}"#).is_err());
        assert!(serde_json::from_str::<CanonicalSpan0>(r#"{"start":65535,"len":1}"#).is_err());
        assert!(serde_json::from_str::<CanonicalSpan0>(r#"{"start":10,"len":65530}"#).is_err());
    }

    #[test]
    fn insert_junction_preserves_leading_i0_only_at_window_zero() {
        let i0 = InsertJunction::<QueryCol>::LeadingBeforeZero;
        assert!(i0.in_half_open_window(0, 80));
        assert!(!i0.in_half_open_window(1, 80));

        let after0 = InsertJunction::<QueryCol>::After(QueryCol0::ZERO);
        assert!(after0.in_half_open_window(0, 1));
        assert!(!after0.in_half_open_window(1, 2));
        assert!(!after0.in_half_open_window(0, 0));
    }

    #[test]
    fn frame_projection_trace_a_equal_length_crop_plus_tag_rejects_identity() {
        // Trace A: 20-aa N-crop + 180-aa shared core + 20-aa C-tag (L_src == L_dst == 200).
        let n_leader = parse_seq("MKVLVAGFLIVSTALGQPNR");
        let core_motif = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        let mut core = Vec::with_capacity(180);
        for _ in 0..9 {
            core.extend_from_slice(&core_motif);
        }
        let c_tag = parse_seq("ENLYFQGSGSGSHHHHHHHH");

        let mut canonical_200 = Vec::with_capacity(200);
        canonical_200.extend_from_slice(&n_leader);
        canonical_200.extend_from_slice(&core);

        let mut construct_200 = Vec::with_capacity(200);
        construct_200.extend_from_slice(&core);
        construct_200.extend_from_slice(&c_tag);
        assert_eq!(canonical_200.len(), 200);
        assert_eq!(construct_200.len(), 200);

        let proj = FrameProjection::<Construct, CentroidCol>::build(&construct_200, &canonical_200);
        assert!(!proj.is_exact_sequence_identity());
        assert!(!proj.is_one_to_one());
        assert_eq!(proj.aligned_pair_count(), 180);

        // Construct[0..180] maps to Centroid[20..200]; Construct[180..200] (C-tag) maps to None.
        for idx in 0..180usize {
            assert_eq!(
                proj.project_raw_0based(idx).map(Pos0::as_usize),
                Some(idx + 20)
            );
        }
        for idx in 180..200usize {
            assert_eq!(proj.project_raw_0based(idx), None);
        }
    }

    #[test]
    fn frame_projection_trace_b_single_point_mutant_is_one_to_one_not_exact_identity() {
        let mut wt = Vec::with_capacity(150);
        let motif = parse_seq("ACDEFGHIKLMNPQRSTVWY");
        while wt.len() < 150 {
            wt.extend_from_slice(&motif);
        }
        wt.truncate(150);
        wt[41] = Residue::C;
        let mut mut_c42s = wt.clone();
        mut_c42s[41] = Residue::S;

        let proj = FrameProjection::<ModelAtom, Construct>::build(&wt, &mut_c42s);
        assert!(proj.is_one_to_one());
        assert!(!proj.is_exact_sequence_identity());
        assert_eq!(proj.project_raw_0based(41).map(Pos0::as_usize), Some(41));
        assert_eq!(proj.invert().is_one_to_one(), proj.is_one_to_one());
    }

    #[test]
    fn frame_projection_rejects_compensating_indels_overhang_traps_and_extended_iupac() {
        // Non-contiguous internal compensating indel trap: GWSSWSSWSA vs WSSWSSWSAG
        let s1 = parse_seq("GWSSWSSWSA");
        let d1 = parse_seq("WSSWSSWSAG");
        let p1 = FrameProjection::<Construct, CentroidCol>::build(&s1, &d1);
        let p1_rev = FrameProjection::<CentroidCol, Construct>::build(&d1, &s1);
        assert!(!p1.is_one_to_one());
        assert!(!p1_rev.is_one_to_one());
        assert_eq!(p1.project_raw_0based(1).map(Pos0::as_usize), Some(0));

        // Terminal free-overhang + internal gap counterexample: MWLIAGFV... vs WGLIAGFV...
        let s2 = parse_seq("MWLIAGFVKRTPSNQYHDEC");
        let d2 = parse_seq("WGLIAGFVKRTPSNQYHDEC");
        let p2 = FrameProjection::<Construct, CentroidCol>::build(&s2, &d2);
        let p2_rev = FrameProjection::<CentroidCol, Construct>::build(&d2, &s2);
        let gotoh_2 = build_via_gotoh_alignment::<Construct, CentroidCol>(&s2, &d2);
        assert_eq!(p2.is_one_to_one(), p2_rev.is_one_to_one());
        for i in 0..s2.len() {
            let expected = match &gotoh_2 {
                FrameProjectionRepr::Aligned { src_to_dst, .. } => src_to_dst[i],
                _ => unreachable!(),
            };
            assert_eq!(p2.project_raw_0based(i), expected);
        }

        // Extended IUPAC codes (J, X, B) must never enter UngappedSubstitutions or substring fast path.
        for (a, b) in [
            ("JJIIIIJILIV", "IIIIJILIVJJ"),
            ("XXXXXXXXXXXX", "XXXXXXXXXXXA"),
            ("BBBBBBBBBBBB", "DDDDDDDDDDDD"),
        ] {
            let sa = parse_seq(a);
            let db = parse_seq(b);
            let proj = FrameProjection::<Construct, CentroidCol>::build(&sa, &db);
            assert!(!proj.is_one_to_one());
            let expected = build_via_gotoh_alignment::<Construct, CentroidCol>(&sa, &db);
            assert_eq!(proj.repr, expected);
        }

        // > u16::MAX haystack must return None from classify_pre_gotoh_projection (no u16 wrap).
        let needle = parse_seq("ACDEFGHIKLMNPQRS");
        let mut huge_haystack = vec![Residue::W; usize::from(u16::MAX) + 1];
        let tail_start = huge_haystack.len() - needle.len();
        huge_haystack[tail_start..].copy_from_slice(&needle);
        assert_eq!(
            classify_pre_gotoh_projection(&needle, &huge_haystack),
            None,
            "UniqueSubstring must reject haystacks > Pos0::MAX_RAW + 1"
        );
        assert_eq!(
            classify_pre_gotoh_projection(&huge_haystack, &needle),
            None,
            "UniqueSubstring must reject query haystacks > Pos0::MAX_RAW + 1"
        );
    }

    #[test]
    fn frame_projection_tier1_tier2_boundary_stress_against_full_gotoh() {
        // Exercises 1,024 adversarial equal-length canonical pairs spanning D_2 in 0..=72
        // (1..=4 harsh substitutions, shifted repeats, and terminal overhang + internal gap traps).
        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            rng_state
        };

        for case_idx in 0..1024usize {
            let len = 6 + (case_idx % 25);
            let mut s = Vec::with_capacity(len);
            for _ in 0..len {
                let aa_idx = usize::try_from(next_u64() % 20).expect("aa < 20");
                s.push(Residue::ALL[aa_idx]);
            }
            let mut d = if case_idx % 4 == 0 {
                // Adversarial shifted-with-internal-gap candidate!
                let split = 1 + (case_idx % (len - 2));
                let mut shifted = Vec::with_capacity(len);
                shifted.extend_from_slice(&s[1..=split]);
                let ins_aa = Residue::ALL[usize::try_from(next_u64() % 20).expect("aa < 20")];
                shifted.push(ins_aa);
                shifted.extend_from_slice(&s[split + 1..]);
                shifted
            } else {
                let mut mutated = s.clone();
                let mut_count = 1 + (case_idx % 4);
                for _ in 0..mut_count {
                    let pos = usize::try_from(next_u64()).expect("usize") % len;
                    let aa = Residue::ALL[usize::try_from(next_u64() % 20).expect("aa < 20")];
                    mutated[pos] = aa;
                }
                mutated
            };
            d.truncate(len);

            let p_sd = FrameProjection::<Construct, CentroidCol>::build(&s, &d);
            let p_ds = FrameProjection::<CentroidCol, Construct>::build(&d, &s);
            assert_eq!(p_sd.is_one_to_one(), p_ds.is_one_to_one());
            assert_eq!(
                p_sd.is_exact_sequence_identity(),
                p_ds.is_exact_sequence_identity()
            );

            let gotoh = build_via_gotoh_alignment::<Construct, CentroidCol>(&s, &d);
            if p_sd.is_one_to_one()
                && let FrameProjectionRepr::Aligned {
                    src_to_dst,
                    dst_to_src,
                    aligned_pairs,
                } = gotoh
            {
                assert_eq!(usize::from(aligned_pairs), len);
                for idx in 0..len {
                    assert_eq!(src_to_dst[idx].map(Pos0::as_usize), Some(idx));
                    assert_eq!(dst_to_src[idx].map(Pos0::as_usize), Some(idx));
                }
            }
        }
    }

    proptest! {
        #[test]
        fn prop_frame_projection_matches_gotoh_and_is_transpose_symmetric_on_ungapped(
            s_idxs in proptest::collection::vec(0usize..26, 0..32),
            d_idxs in proptest::collection::vec(0usize..26, 0..32),
        ) {
            let s: Vec<Residue> = s_idxs.into_iter().map(|i| Residue::ALL[i]).collect();
            let d: Vec<Residue> = d_idxs.into_iter().map(|i| Residue::ALL[i]).collect();

            let p_sd = FrameProjection::<Construct, CentroidCol>::build(&s, &d);
            let p_ds = FrameProjection::<CentroidCol, Construct>::build(&d, &s);

            // Transpose symmetry on ExactIdentity and UngappedSubstitutions!
            prop_assert_eq!(p_sd.is_exact_sequence_identity(), p_ds.is_exact_sequence_identity());
            prop_assert_eq!(p_sd.is_one_to_one(), p_ds.is_one_to_one());

            // Whenever p_sd certifies 1:1 (ExactIdentity or UngappedSubstitutions), full Gotoh
            // must also produce the exact 1:1 diagonal bijection!
            if !s.is_empty() && p_sd.is_one_to_one() {
                let gotoh = build_via_gotoh_alignment::<Construct, CentroidCol>(&s, &d);
                if let FrameProjectionRepr::Aligned { src_to_dst, dst_to_src, aligned_pairs } = gotoh {
                    prop_assert_eq!(usize::from(aligned_pairs), s.len());
                    for idx in 0..s.len() {
                        prop_assert_eq!(src_to_dst[idx].map(Pos0::as_usize), Some(idx));
                        prop_assert_eq!(dst_to_src[idx].map(Pos0::as_usize), Some(idx));
                    }
                }
            }

            // Internal bijection consistency on every projection:
            for idx in 0..s.len() {
                if let Some(d_pos) = p_sd.project_raw_0based(idx) {
                    prop_assert_eq!(p_sd.project_back_0based(d_pos).map(Pos0::as_usize), Some(idx));
                }
            }
        }
    }

    #[test]
    fn span1_intersect_union_opt_and_clamp_to_len() {
        let a = ConstructSpan1::from_raw_1based(10, 30).expect("a");
        let b = ConstructSpan1::from_raw_1based(20, 45).expect("b");
        let c = ConstructSpan1::from_raw_1based(31, 50).expect("c");

        assert_eq!(a.intersect(b), ConstructSpan1::from_raw_1based(20, 30));
        assert_eq!(b.intersect(a), ConstructSpan1::from_raw_1based(20, 30));
        assert_eq!(a.intersect(c), None);

        assert_eq!(ConstructSpan1::union_opt(None, None), None);
        assert_eq!(ConstructSpan1::union_opt(Some(a), None), Some(a));
        assert_eq!(ConstructSpan1::union_opt(None, Some(b)), Some(b));
        assert_eq!(
            ConstructSpan1::union_opt(Some(a), Some(c)),
            ConstructSpan1::from_raw_1based(10, 50)
        );

        assert_eq!(a.clamp_to_len(0), None);
        assert_eq!(a.clamp_to_len(9), None);
        assert_eq!(a.clamp_to_len(10), ConstructSpan1::from_raw_1based(10, 10));
        assert_eq!(a.clamp_to_len(25), ConstructSpan1::from_raw_1based(10, 25));
        assert_eq!(a.clamp_to_len(100), Some(a));
    }

    #[test]
    fn phantom_value_traits_do_not_require_marker_bounds() {
        use std::collections::HashSet;

        struct UnDerivedMarker;

        let p0_a = Pos0::<UnDerivedMarker>::new(3).expect("p0_a");
        let p0_b = Pos0::<UnDerivedMarker>::new(5).expect("p0_b");
        assert!(p0_a < p0_b);
        assert_eq!(p0_a, p0_a);

        let p1_a = Pos1::<UnDerivedMarker>::new(4).expect("p1_a");
        let p1_b = Pos1::<UnDerivedMarker>::new(6).expect("p1_b");
        assert!(p1_a < p1_b);

        let s0_a = Span0::<UnDerivedMarker>::from_raw(2, 3).expect("s0_a");
        let s0_b = Span0::<UnDerivedMarker>::from_raw(2, 5).expect("s0_b");
        let s0_c = Span0::<UnDerivedMarker>::from_raw(3, 1).expect("s0_c");
        assert!(s0_a < s0_b && s0_b < s0_c);

        let s1_a = Span1::<UnDerivedMarker>::from_raw_1based(2, 4).expect("s1_a");
        let s1_b = Span1::<UnDerivedMarker>::from_raw_1based(2, 6).expect("s1_b");
        let s1_c = Span1::<UnDerivedMarker>::from_raw_1based(3, 3).expect("s1_c");
        assert!(s1_a < s1_b && s1_b < s1_c);

        let mut set0 = HashSet::new();
        set0.insert(s0_a);
        assert!(set0.contains(&s0_a));
        let mut set1 = HashSet::new();
        set1.insert(s1_a);
        assert!(set1.contains(&s1_a));
    }

    #[test]
    fn span0_from_half_open_usize_bounds_and_roundtrip() {
        let sp = ConstructSpan0::from_half_open_usize(5, 25).expect("valid half-open span");
        assert_eq!(sp.start_usize(), 5);
        assert_eq!(sp.end_usize(), 25);
        assert_eq!(
            sp.to_span1(),
            ConstructSpan1::from_raw_1based(6, 25).expect("span1")
        );

        assert_eq!(ConstructSpan0::from_half_open_usize(10, 10), None);
        assert_eq!(ConstructSpan0::from_half_open_usize(12, 10), None);
        assert_eq!(
            ConstructSpan0::from_half_open_usize(
                usize::from(u16::MAX) + 1,
                usize::from(u16::MAX) + 5
            ),
            None
        );
        assert_eq!(
            ConstructSpan0::from_half_open_usize(0, usize::from(u16::MAX) + 1),
            None
        );
        let max_sp = ConstructSpan0::from_half_open_usize(0, usize::from(u16::MAX))
            .expect("full u16::MAX span");
        assert_eq!(max_sp.start_usize(), 0);
        assert_eq!(max_sp.end_usize(), usize::from(u16::MAX));
    }
}
