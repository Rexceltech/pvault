//! `.p3d` Chain Selectors, AFDB Model Parsers, Canonical Span Projection & Homology Window Certification
//! (`pvault_storage::p3d::format::selectors`).

use core::num::NonZeroU16;
use pvault_core::types::{
    CanonicalSpan0, P3dChainId, PolymerGapRun, RawRefSeqSegment, Residue, SeqHash64,
    canonicalize_polymer_gap_runs, polymer_offset_0based_slice, translate_canonical_1based_exact,
    translate_canonical_1based_modeled_subspan,
};

/// Closed selector for resolving a `.p3d` chain at REST/CLI/service boundaries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum P3dChainSelector<'a> {
    ByChainId(P3dChainId),
    ByAccession(&'a str),
}

const _: () = assert!(core::mem::size_of::<P3dChainSelector<'_>>() == 16);

impl<'a> P3dChainSelector<'a> {
    /// Parses a borrowed `.p3d` chain selector (`"chain_0"`, `"0"`, `"Q14118"`, `"DAG1_HUMAN/493-596"`).
    #[must_use]
    pub fn parse(raw: &'a str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 128 {
            return None;
        }
        let num_str = trimmed
            .strip_prefix("chain_")
            .or_else(|| trimmed.strip_prefix("CHAIN_"))
            .unwrap_or(trimmed);
        if num_str.bytes().all(|b| b.is_ascii_digit()) {
            let raw_id = num_str.parse::<u32>().ok()?;
            let cid = P3dChainId::new(raw_id)?;
            Some(Self::ByChainId(cid))
        } else {
            Some(Self::ByAccession(trimmed))
        }
    }

    /// Returns the raw selector string representation for accession/slice resolution.
    #[inline]
    #[must_use]
    pub const fn as_accession_str(self) -> Option<&'a str> {
        match self {
            Self::ByChainId(_) => None,
            Self::ByAccession(s) => Some(s),
        }
    }
}

/// Returns `true` if `s` ends with a PDB/mmCIF coordinate file extension (`.pdb`, `.cif`,
/// `.mmcif`, `.ent`, or `.gz` wrapping one of them, case-insensitive).
#[must_use]
pub fn has_structure_file_extension(s: &str) -> bool {
    let p = std::path::Path::new(s);
    let Some(ext) = p.extension().and_then(std::ffi::OsStr::to_str) else {
        return false;
    };
    if ext.eq_ignore_ascii_case("pdb")
        || ext.eq_ignore_ascii_case("cif")
        || ext.eq_ignore_ascii_case("mmcif")
        || ext.eq_ignore_ascii_case("ent")
    {
        return true;
    }
    ext.eq_ignore_ascii_case("gz")
        && p.file_stem()
            .and_then(|st| std::path::Path::new(st).extension())
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|se| {
                se.eq_ignore_ascii_case("pdb")
                    || se.eq_ignore_ascii_case("cif")
                    || se.eq_ignore_ascii_case("mmcif")
                    || se.eq_ignore_ascii_case("ent")
            })
}

fn write_u16_decimal_stack(buf: &mut [u8], mut n: u16) -> Option<usize> {
    let mut tmp = [0u8; 5];
    let mut len = 0usize;
    if n == 0 {
        tmp[0] = b'0';
        len = 1;
    } else {
        while n > 0 {
            tmp[len] = b'0' + u8::try_from(n % 10).unwrap_or(0);
            n /= 10;
            len += 1;
        }
    }
    if len > buf.len() {
        return None;
    }
    for i in 0..len {
        buf[i] = tmp[len - 1 - i];
    }
    Some(len)
}

/// Validates `<BASE_ACC>[-<ISOFORM_POS_INT>]` where `<ISOFORM_POS_INT>` is `1..=4` ASCII digits
/// with no leading zero (`1..=9999`) and total length `<= 24`.
#[inline]
fn is_valid_afdb_ac_with_optional_isoform(ac: &str, require_canonical_uniprot_base: bool) -> bool {
    if ac.is_empty() || ac.len() > 24 {
        return false;
    }
    let (base, iso_opt) = match ac.split_once('-') {
        Some((lhs, rhs)) => (lhs, Some(rhs)),
        None => (ac, None),
    };
    if require_canonical_uniprot_base {
        if !crate::pdom::is_canonical_uniprot_accession(base) {
            return false;
        }
    } else if base.is_empty() || !base.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    if let Some(iso) = iso_opt
        && (!(1..=4).contains(&iso.len())
            || iso.starts_with('0')
            || !iso.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    true
}

/// Zero-allocation stack-only decomposition of an `AlphaFold` DB model selector
/// (`AF-<AC>[-<ISOFORM>]-F<digits>[-model_v<digits>][/s1-e1]`, `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AfdbModelSelector<'a> {
    pub ac: &'a str,
    pub fragment_num: u16,
    pub domain_range_1based: Option<(NonZeroU16, NonZeroU16)>,
}

impl<'a> AfdbModelSelector<'a> {
    /// Parses `AF-<AC>-F<digits>[-model_v<digits>][/s1-e1]` in $O(|\text{raw}|)$ without regexes
    /// or heap allocation, leaving coordinate file paths (`.pdb`, `.cif`, `.mmcif`, `.ent`, `\\`,
    /// multi-slash paths) untouched (`None`).
    #[must_use]
    pub fn parse(raw: &'a str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.len() < 6
            || trimmed.len() > 128
            || trimmed.contains('\\')
            || has_structure_file_extension(trimmed)
        {
            return None;
        }
        let (stem, domain_range_1based) = match trimmed.rsplit_once('/') {
            Some((prefix, range_str)) => {
                if prefix.contains('/') {
                    return None;
                }
                let (s_str, e_str) = range_str.split_once('-')?;
                let s = s_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                let e = e_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                if s > e {
                    return None;
                }
                (prefix, Some((s, e)))
            }
            None => (trimmed, None),
        };
        let (has_af_prefix, after_af) =
            if stem.len() >= 6 && stem.as_bytes()[..3].eq_ignore_ascii_case(b"AF-") {
                (true, &stem[3..])
            } else {
                (false, stem)
            };
        let without_model = match after_af.rsplit_once('-') {
            Some((lhs, rhs))
                if rhs.len() > 7
                    && rhs.as_bytes()[..7].eq_ignore_ascii_case(b"model_v")
                    && rhs.as_bytes()[7..].iter().all(u8::is_ascii_digit) =>
            {
                lhs
            }
            _ => after_af,
        };
        let (ac, frag_part) = without_model.rsplit_once('-')?;
        if !is_valid_afdb_ac_with_optional_isoform(ac, !has_af_prefix) {
            return None;
        }
        if frag_part.len() < 2
            || !matches!(frag_part.as_bytes()[0], b'F' | b'f')
            || !frag_part.as_bytes()[1..].iter().all(u8::is_ascii_digit)
        {
            return None;
        }
        let fragment_num = frag_part[1..].parse::<u16>().ok()?;
        if fragment_num == 0 {
            return None;
        }
        Some(Self {
            ac,
            fragment_num,
            domain_range_1based,
        })
    }

    /// Formats uppercase `"AF-<AC>-F<N>"` into a caller-supplied 32-byte stack buffer.
    #[inline]
    pub fn format_literal_afdb_key(self, buf: &mut [u8; 32]) -> Option<&str> {
        let needed_prefix = 3usize.checked_add(self.ac.len())?.checked_add(2)?;
        if needed_prefix >= buf.len() {
            return None;
        }
        buf[0] = b'A';
        buf[1] = b'F';
        buf[2] = b'-';
        for (dst, src) in buf[3..3 + self.ac.len()].iter_mut().zip(self.ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        buf[3 + self.ac.len()] = b'-';
        buf[4 + self.ac.len()] = b'F';
        let digits_len = write_u16_decimal_stack(&mut buf[needed_prefix..], self.fragment_num)?;
        core::str::from_utf8(&buf[..needed_prefix + digits_len]).ok()
    }

    /// Formats uppercase `"<AC>-F<N>"` into a caller-supplied 32-byte stack buffer for any `N >= 1`.
    #[inline]
    pub fn format_bare_afdb_key(self, buf: &mut [u8; 32]) -> Option<&str> {
        let needed_prefix = self.ac.len().checked_add(2)?;
        if needed_prefix >= buf.len() {
            return None;
        }
        for (dst, src) in buf[..self.ac.len()].iter_mut().zip(self.ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        buf[self.ac.len()] = b'-';
        buf[self.ac.len() + 1] = b'F';
        let digits_len = write_u16_decimal_stack(&mut buf[needed_prefix..], self.fragment_num)?;
        core::str::from_utf8(&buf[..needed_prefix + digits_len]).ok()
    }

    /// Formats uppercase `"<AC>-F<N>"` into a caller-supplied 32-byte stack buffer when `N >= 2`.
    #[inline]
    pub fn format_tile_key(self, buf: &mut [u8; 32]) -> Option<&str> {
        if self.fragment_num < 2 {
            return None;
        }
        self.format_bare_afdb_key(buf)
    }

    /// Formats uppercase `"<AC>"` into a caller-supplied 32-byte stack buffer when `N == 1`.
    #[inline]
    pub fn format_canonical_ac(self, buf: &mut [u8; 32]) -> Option<&str> {
        if self.fragment_num != 1 || self.ac.len() > buf.len() {
            return None;
        }
        for (dst, src) in buf[..self.ac.len()].iter_mut().zip(self.ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        core::str::from_utf8(&buf[..self.ac.len()]).ok()
    }
}

/// Canonical 0-based coverage span of a `.p3d` chain (`[span_start_0based .. span_start_0based + span_len)`),
/// providing checked translation of 1-based inclusive canonical domains `[s1..=e1]` into chain-local
/// `0`-based `Range<usize>` slices (`INV-P3D-SUBCHAIN-SPAN-START-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P3dCanonicalSpan {
    pub span_start_0based: u16,
    pub span_len: NonZeroU16,
}

impl P3dCanonicalSpan {
    /// Constructs a [`P3dCanonicalSpan`] from raw `RawP3dChainEntry` `(span_start, span_len)` fields.
    #[inline]
    #[must_use]
    pub const fn from_raw(span_start_0based: u16, span_len: u16) -> Option<Self> {
        match NonZeroU16::new(span_len) {
            Some(len) => Some(Self {
                span_start_0based,
                span_len: len,
            }),
            None => None,
        }
    }

    /// Translates a 1-based inclusive canonical domain `[s1..=e1]` into a chain-local `0`-based
    /// half-open range `local_s0..local_e0` within `0..usize::from(self.span_len.get())`, returning
    /// `None` if `e1 < s1`, `s1 - 1 < span_start_0based`, or `local_e0 > span_len`.
    #[inline]
    #[must_use]
    pub fn translate_1based_inclusive(
        self,
        s1: NonZeroU16,
        e1: NonZeroU16,
    ) -> Option<core::ops::Range<usize>> {
        self.translate_1based_inclusive_with_gaps(&[], s1, e1)
    }

    /// Translates a 1-based inclusive canonical domain `[s1..=e1]` into an exact chain-local `0`-based
    /// half-open `ModelAtomIdx0` range `local_s0..local_e0` honoring internal `gap_runs`
    /// (`INV-P3D-GAP-RUN-BIJECTION-4`), returning `None` if `s1` or `e1` falls inside an unmodeled loop.
    #[inline]
    #[must_use]
    pub fn translate_1based_inclusive_with_gaps(
        self,
        gap_runs: &[PolymerGapRun],
        s1: NonZeroU16,
        e1: NonZeroU16,
    ) -> Option<core::ops::Range<usize>> {
        translate_canonical_1based_exact(
            self.span_start_0based,
            usize::from(self.span_len.get()),
            gap_runs,
            usize::from(s1.get()),
            usize::from(e1.get()),
        )
    }

    /// Translates a 1-based inclusive canonical domain `[s1..=e1]` into the modeled `ModelAtomIdx0`
    /// sub-range intersecting `[s1..=e1]` (`INV-P3D-GAP-RUN-BIJECTION-4`), even when `s1` or `e1`
    /// straddles an internal missing-density loop.
    #[inline]
    #[must_use]
    pub fn translate_1based_modeled_subspan_with_gaps(
        self,
        gap_runs: &[PolymerGapRun],
        s1: NonZeroU16,
        e1: NonZeroU16,
    ) -> Option<core::ops::Range<usize>> {
        translate_canonical_1based_modeled_subspan(
            self.span_start_0based,
            usize::from(self.span_len.get()),
            gap_runs,
            usize::from(s1.get()),
            usize::from(e1.get()),
        )
    }
}

impl From<CanonicalSpan0> for P3dCanonicalSpan {
    #[inline]
    fn from(span: CanonicalSpan0) -> Self {
        Self {
            span_start_0based: span.start().get(),
            span_len: span.len_nonzero(),
        }
    }
}

/// Cohesive query parameter struct for cross-vault `.pvault` $\rightarrow$ `.p3d` chain resolution.
#[derive(Copy, Clone, Debug)]
pub struct ChainLookupQuery<'a> {
    pub seq_hash: SeqHash64,
    pub accession: Option<&'a str>,
    pub target_residues: &'a [Residue],
}

/// Maximum N- or C-terminal cloning/expression tag length (`64 aa`, covering His6, TEV, Thrombin,
/// Strep-II, Flag, Myc, and short leader fusions) trimmed when certifying `.pvault <-> .p3d`
/// chain homology (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
pub const MAX_EXPRESSION_TAG_TRIM_AA: usize = 64;

/// Compact 16-bit provenance bitmask describing a certified `.pvault <-> .p3d` join window
/// (`P3DJOIN2` v8, `INV-P3DJOIN-BIJECTIVE-WINDOW-8`, `INV-P1-EQUIV`).
///
/// - Bit `0` (`EXACT_1D_EQUIV`): `seq_start_0based == 0`, `chain_atom_len == target_seq.len()`,
///   zero internal gaps, and 100% modeled residue identity (mutually exclusive with bits `1..=3`).
/// - Bit `1` (`HAS_INTERNAL_GAPS`): window contains at least one internal `PolymerGapRun`.
/// - Bit `2` (`NEAR_EXACT_MUTANT`): modeled residue identity `< 100%` (`>= 95%` experimental mutant).
/// - Bit `3` (`PARTIAL_SEQ_SUBSPAN`): `seq_start_0based > 0` or modeled polymer span `< target_seq.len()`.
/// - Bits `4..=15`: reserved (`0`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct P3dJoinFlags(pub u16);

impl P3dJoinFlags {
    pub const NONE: Self = Self(0);
    pub const EXACT_1D_EQUIV: Self = Self(1 << 0);
    pub const HAS_INTERNAL_GAPS: Self = Self(1 << 1);
    pub const NEAR_EXACT_MUTANT: Self = Self(1 << 2);
    pub const PARTIAL_SEQ_SUBSPAN: Self = Self(1 << 3);
    pub const VALID_MASK: u16 = 0x000F;

    #[inline]
    #[must_use]
    pub const fn from_raw_checked(raw: u16, seq_start_0based: u16) -> Option<Self> {
        if (raw & !Self::VALID_MASK) != 0 {
            return None;
        }
        let is_exact = (raw & Self::EXACT_1D_EQUIV.0) != 0;
        let has_non_exact_bits = (raw & (Self::VALID_MASK & !Self::EXACT_1D_EQUIV.0)) != 0;
        if is_exact && (has_non_exact_bits || seq_start_0based != 0) {
            return None;
        }
        Some(Self(raw))
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_exact_1d_equiv(self) -> bool {
        (self.0 & Self::EXACT_1D_EQUIV.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_internal_gaps(self) -> bool {
        (self.0 & Self::HAS_INTERNAL_GAPS.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_near_exact_mutant(self) -> bool {
        (self.0 & Self::NEAR_EXACT_MUTANT.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_partial_seq_subspan(self) -> bool {
        (self.0 & Self::PARTIAL_SEQ_SUBSPAN.0) != 0
    }
}

/// Certified homologous window mapping a `.pvault` 1D sequence (`target_seq`) onto a `.p3d` 3D chain
/// (`chain_residues`) after stripping N/C expression tags and stepping across internal `PolymerGapRun`s
/// (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`, `INV-P1-EQUIV`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CertifiedChainJoinWindow {
    /// 0-based start offset within `target_seq` (`0..target_seq.len()`).
    pub seq_start_0based: u16,
    /// 0-based start atom index within `chain_residues` (`0..chain_residues.len()`).
    pub chain_start_0based: u16,
    /// Number of modeled chain atoms in the certified window (`> 0`).
    pub chain_atom_len: u16,
    /// Validated `P3dJoinFlags` bitmask describing 1D equivalence, internal gaps, mutants, and subspan coverage.
    pub flags: P3dJoinFlags,
}

impl CertifiedChainJoinWindow {
    /// Computes the tag-free canonical `0-based` origin on the parent protein (`explicit_domain_start_0based + seq_start_0based`).
    #[inline]
    #[must_use]
    pub const fn canonical_origin_0based(self, explicit_domain_start_0based: u16) -> u16 {
        explicit_domain_start_0based.saturating_add(self.seq_start_0based)
    }
}

/// Cohesive domain input for [`certify_homologous_chain_window`].
#[derive(Copy, Clone, Debug)]
pub struct ChainHomologyMatchInput<'a> {
    pub target_seq: &'a [Residue],
    pub explicit_domain_1based: Option<(NonZeroU16, NonZeroU16)>,
    pub chain_residues: &'a [Residue],
    pub chain_span_start_0based: u16,
    pub chain_gap_runs: &'a [PolymerGapRun],
    pub is_experimental: bool,
}

fn collect_candidate_homology_diagonals(
    input: &ChainHomologyMatchInput<'_>,
    poly_offsets: &[i64],
    out_diags: &mut Vec<i64>,
) {
    let target_len = input.target_seq.len();
    let full_len = input.chain_residues.len();
    out_diags.clear();
    let mut push_diag = |d: i64| {
        if !out_diags.contains(&d) {
            out_diags.push(d);
        }
    };

    push_diag(0);
    for &off in poly_offsets
        .iter()
        .take(MAX_EXPRESSION_TAG_TRIM_AA.min(full_len.saturating_sub(1)) + 1)
        .skip(1)
    {
        push_diag(-off);
    }
    if let Some((s1, e1)) = input.explicit_domain_1based
        && let Some(cs) = P3dCanonicalSpan::from_raw(
            input.chain_span_start_0based,
            u16::try_from(full_len).unwrap_or(u16::MAX),
        )
    {
        if let Some(r) = cs.translate_1based_inclusive_with_gaps(input.chain_gap_runs, s1, e1)
            && r.start < full_len
        {
            push_diag(-poly_offsets[r.start]);
        }
        if let Some(r) = cs.translate_1based_modeled_subspan_with_gaps(input.chain_gap_runs, s1, e1)
            && r.start < full_len
        {
            let first_poly = i64::from(input.chain_span_start_0based) + poly_offsets[r.start];
            let dom_s0 = i64::from(s1.get() - 1);
            push_diag((first_poly - dom_s0).max(0) - poly_offsets[r.start]);
        }
    }

    let seed_k = full_len.min(target_len).min(6);
    if seed_k == 0 {
        return;
    }
    let stride = if seed_k >= 6 { 6 } else { 1 };
    let mut k = 0usize;
    while k + seed_k <= full_len {
        let gap_free = (poly_offsets[k + seed_k - 1] - poly_offsets[k])
            == i64::try_from(seed_k - 1).unwrap_or(0);
        if gap_free {
            let needle = &input.chain_residues[k..k + seed_k];
            for (t, win) in input.target_seq.windows(seed_k).enumerate() {
                if win == needle {
                    let d = i64::try_from(t).unwrap_or(0) - poly_offsets[k];
                    push_diag(d);
                }
            }
        }
        k += stride;
    }
}

fn resolve_diagonal_atom_bounds(
    input: &ChainHomologyMatchInput<'_>,
    poly_offsets: &[i64],
    diag: i64,
    min_atoms: usize,
) -> Option<(usize, usize)> {
    let full_len = input.chain_residues.len();
    let target_len_i64 = i64::try_from(input.target_seq.len()).ok()?;
    let k_min = (0..full_len).find(|&k| diag + poly_offsets[k] >= 0)?;
    let k_max = (k_min..full_len)
        .rfind(|&k| diag + poly_offsets[k] < target_len_i64)
        .map(|k| k + 1)?;
    let untrimmed_len = k_max.saturating_sub(k_min);
    if untrimmed_len < min_atoms {
        return None;
    }

    // If `[k_min..k_max)` is an untagged canonical-origin alignment (`k_min == 0 && diag == 0`,
    // covering full-length `target_seq` and zero-tag-shift `ACC/s1-e1` domains such as `M1W` in
    // `UBC_HUMAN/1-76`) that already satisfies the identity threshold, preserve terminal mutations.
    let zero_tag_origin = input
        .explicit_domain_1based
        .is_none_or(|(s1, _)| input.chain_span_start_0based == s1.get() - 1);
    if k_min == 0 && diag == 0 && untrimmed_len == input.target_seq.len() && zero_tag_origin {
        let mut raw_matches = 0usize;
        for (off, &aa) in input.chain_residues[k_min..k_max].iter().enumerate() {
            let t = usize::try_from(diag + poly_offsets[k_min + off]).ok()?;
            if aa == input.target_seq[t] {
                raw_matches += 1;
            }
        }
        let raw_passes = if input.is_experimental {
            raw_matches * 20 >= untrimmed_len * 19
        } else {
            raw_matches == untrimmed_len
        };
        if raw_passes {
            return Some((k_min, k_max));
        }
    }
    let mut c_start = k_min;
    while c_start < k_max && c_start < MAX_EXPRESSION_TAG_TRIM_AA {
        let t = usize::try_from(diag + poly_offsets[c_start]).ok()?;
        if input.chain_residues[c_start] == input.target_seq[t] {
            break;
        }
        c_start += 1;
    }
    let mut c_end = k_max;
    while c_end > c_start && full_len.saturating_sub(c_end) < MAX_EXPRESSION_TAG_TRIM_AA {
        let t = usize::try_from(diag + poly_offsets[c_end - 1]).ok()?;
        if input.chain_residues[c_end - 1] == input.target_seq[t] {
            break;
        }
        c_end -= 1;
    }
    (c_end.saturating_sub(c_start) >= min_atoms).then_some((c_start, c_end))
}

fn evaluate_homology_diagonal(
    input: &ChainHomologyMatchInput<'_>,
    poly_offsets: &[i64],
    canon_gaps: &[PolymerGapRun],
    diag: i64,
) -> Option<(CertifiedChainJoinWindow, usize, i64)> {
    let target_len = input.target_seq.len();
    let full_len = input.chain_residues.len();
    let target_len_i64 = i64::try_from(target_len).ok()?;
    let min_atoms = target_len.min(full_len).min(20);
    let (c_start, c_end) = resolve_diagonal_atom_bounds(input, poly_offsets, diag, min_atoms)?;
    let atom_len = c_end - c_start;

    let seq_start_i64 = diag + poly_offsets[c_start];
    let seq_last_i64 = diag + poly_offsets[c_end - 1];
    if seq_start_i64 < 0 || seq_last_i64 >= target_len_i64 {
        return None;
    }
    let seq_start = usize::try_from(seq_start_i64).ok()?;
    let poly_end = usize::try_from(seq_last_i64 + 1).ok()?;

    if input.explicit_domain_1based.is_some() {
        if !(seq_start == 0 && poly_end == target_len) {
            return None;
        }
    } else {
        let is_chain_in_seq = c_start <= MAX_EXPRESSION_TAG_TRIM_AA
            && full_len.saturating_sub(c_end) <= MAX_EXPRESSION_TAG_TRIM_AA;
        if !(is_chain_in_seq || (seq_start == 0 && poly_end == target_len)) {
            return None;
        }
    }

    let mut matches = 0usize;
    for (k, &chain_aa) in input.chain_residues[c_start..c_end].iter().enumerate() {
        let t = usize::try_from(diag + poly_offsets[c_start + k]).ok()?;
        if chain_aa == input.target_seq[t] {
            matches += 1;
        }
    }
    let passes_identity = if input.is_experimental {
        matches * 20 >= atom_len * 19
    } else {
        matches == atom_len
    };
    if !passes_identity {
        return None;
    }

    let coord_drift = if let Some((s1, _)) = input.explicit_domain_1based {
        let expected_canon0 = i64::from(s1.get() - 1) + seq_start_i64;
        let stored_canon0 = i64::from(input.chain_span_start_0based) + poly_offsets[c_start];
        let diff = stored_canon0 - expected_canon0;
        let max_tag_shift = i64::try_from(c_start.min(MAX_EXPRESSION_TAG_TRIM_AA)).unwrap_or(0);
        let valid_shift = (0 <= diff && diff <= max_tag_shift)
            || (input.chain_span_start_0based == 0 && c_start <= MAX_EXPRESSION_TAG_TRIM_AA);
        if !valid_shift {
            return None;
        }
        diff.abs()
    } else {
        let stored_canon0 = i64::from(input.chain_span_start_0based) + poly_offsets[c_start];
        (stored_canon0 - seq_start_i64).abs()
    };

    let has_internal_gaps = canon_gaps
        .iter()
        .any(|g| usize::from(g.atom_idx) > c_start && usize::from(g.atom_idx) < c_end);
    let is_near_exact_mutant = matches < atom_len;
    let is_partial_seq_subspan = seq_start > 0 || poly_end < target_len || atom_len < target_len;
    let raw_flags = if !has_internal_gaps
        && !is_near_exact_mutant
        && !is_partial_seq_subspan
        && seq_start == 0
        && atom_len == target_len
    {
        P3dJoinFlags::EXACT_1D_EQUIV.0
    } else {
        let mut bits = 0u16;
        if has_internal_gaps {
            bits |= P3dJoinFlags::HAS_INTERNAL_GAPS.0;
        }
        if is_near_exact_mutant {
            bits |= P3dJoinFlags::NEAR_EXACT_MUTANT.0;
        }
        if is_partial_seq_subspan {
            bits |= P3dJoinFlags::PARTIAL_SEQ_SUBSPAN.0;
        }
        bits
    };

    let win = CertifiedChainJoinWindow {
        seq_start_0based: u16::try_from(seq_start).ok()?,
        chain_start_0based: u16::try_from(c_start).ok()?,
        chain_atom_len: u16::try_from(atom_len).ok()?,
        flags: P3dJoinFlags(raw_flags),
    };
    Some((win, matches, coord_drift))
}

fn is_better_certified_candidate(
    cand: (CertifiedChainJoinWindow, usize, i64),
    prev: (CertifiedChainJoinWindow, usize, i64),
    has_explicit_domain: bool,
) -> bool {
    let cand_full = !cand.0.flags.is_partial_seq_subspan();
    let prev_full = !prev.0.flags.is_partial_seq_subspan();
    if has_explicit_domain {
        (
            cand_full,
            core::cmp::Reverse(cand.2),
            cand.1,
            core::cmp::Reverse(cand.0.chain_start_0based),
        ) > (
            prev_full,
            core::cmp::Reverse(prev.2),
            prev.1,
            core::cmp::Reverse(prev.0.chain_start_0based),
        )
    } else {
        (
            cand_full,
            cand.1,
            core::cmp::Reverse(cand.2),
            core::cmp::Reverse(cand.0.chain_start_0based),
        ) > (
            prev_full,
            prev.1,
            core::cmp::Reverse(prev.2),
            core::cmp::Reverse(prev.0.chain_start_0based),
        )
    }
}

fn certify_homologous_chain_window_scored(
    input: ChainHomologyMatchInput<'_>,
) -> Option<(CertifiedChainJoinWindow, usize, i64)> {
    let target_len = input.target_seq.len();
    let full_len = input.chain_residues.len();
    if target_len == 0 || full_len == 0 {
        return None;
    }
    let canon_gaps = canonicalize_polymer_gap_runs(input.chain_gap_runs, full_len);
    let poly_offsets: Vec<i64> = (0..full_len)
        .map(|k| {
            i64::try_from(polymer_offset_0based_slice(canon_gaps.as_ref(), k)).unwrap_or(i64::MAX)
        })
        .collect();

    // Fast path: untagged full-length exact 1D match with zero gaps (`span_start == 0` AFDB/SProt common case).
    if input.explicit_domain_1based.is_none()
        && full_len == target_len
        && canon_gaps.is_empty()
        && input.chain_residues == input.target_seq
    {
        return Some((
            CertifiedChainJoinWindow {
                seq_start_0based: 0,
                chain_start_0based: 0,
                chain_atom_len: u16::try_from(full_len).ok()?,
                flags: P3dJoinFlags::EXACT_1D_EQUIV,
            },
            full_len,
            0,
        ));
    }

    let mut diags = Vec::with_capacity(32);
    collect_candidate_homology_diagonals(&input, &poly_offsets, &mut diags);

    let mut best: Option<(CertifiedChainJoinWindow, usize, i64)> = None;
    for diag in diags {
        if let Some(cand) =
            evaluate_homology_diagonal(&input, &poly_offsets, canon_gaps.as_ref(), diag)
            && best.is_none_or(|prev| {
                is_better_certified_candidate(cand, prev, input.explicit_domain_1based.is_some())
            })
        {
            best = Some(cand);
        }
    }
    best
}

/// Certifies a gap-stepped, N/C-expression-tag-trimmed (`0..=64 aa`) homologous alignment window
/// between `input.target_seq` and `input.chain_residues` (`100%` identity for predicted chains,
/// `>= 95%` identity for experimental chains over `>= min(20, min(target_len, chain_len))` modeled
/// residues), returning `None` on non-homologous secondary-accession collisions (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
#[must_use]
pub fn certify_homologous_chain_window(
    input: ChainHomologyMatchInput<'_>,
) -> Option<CertifiedChainJoinWindow> {
    certify_homologous_chain_window_scored(input).map(|(w, _, _)| w)
}

/// Segment-aware sibling of [`certify_homologous_chain_window`]: on chimeric `PV3DREF1` chains,
/// certifies each candidate segment matching `target_bare_acc` (or all segments when none matches
/// `target_bare_acc`, e.g. entry-code or hash-only lookup) in its local segment frame so fused
/// foreign insertions (e.g. T4L inside `2RH1_A`) do not violate `MAX_EXPRESSION_TAG_TRIM_AA`.
#[must_use]
pub fn certify_homologous_chain_window_with_segments(
    input: ChainHomologyMatchInput<'_>,
    ref_segments: &[RawRefSeqSegment],
    target_bare_acc: Option<&str>,
) -> Option<CertifiedChainJoinWindow> {
    if ref_segments.is_empty() {
        return certify_homologous_chain_window(input);
    }
    let full_len = input.chain_residues.len();
    if input.target_seq.is_empty() || full_len == 0 {
        return None;
    }
    let canon_gaps = canonicalize_polymer_gap_runs(input.chain_gap_runs, full_len);
    let target_key = target_bare_acc
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(RawRefSeqSegment::encode_ref_accession);
    let filter_by_key =
        target_key.is_some_and(|k| ref_segments.iter().any(|seg| seg.ref_accession == k));

    let mut local_gaps = Vec::new();
    let mut best: Option<(CertifiedChainJoinWindow, usize, i64)> = None;
    for seg in ref_segments {
        if filter_by_key && Some(seg.ref_accession) != target_key {
            continue;
        }
        let seg_start = usize::from(seg.chain_atom_start);
        let seg_end = usize::from(seg.chain_atom_end);
        if seg_start >= seg_end || seg_end > full_len {
            continue;
        }
        local_gaps.clear();
        for g in canon_gaps.as_ref() {
            let a = usize::from(g.atom_idx);
            if a > seg_start
                && a < seg_end
                && let Ok(rel) = u16::try_from(a - seg_start)
            {
                local_gaps.push(PolymerGapRun::new(rel, g.missing_residues));
            }
        }
        let seg_input = ChainHomologyMatchInput {
            target_seq: input.target_seq,
            explicit_domain_1based: input.explicit_domain_1based,
            chain_residues: &input.chain_residues[seg_start..seg_end],
            chain_span_start_0based: seg.ref_start_1based.saturating_sub(1),
            chain_gap_runs: &local_gaps,
            is_experimental: input.is_experimental,
        };
        if let Some((mut win, matches, drift)) = certify_homologous_chain_window_scored(seg_input)
            && let Some(rebased_start) = seg.chain_atom_start.checked_add(win.chain_start_0based)
        {
            win.chain_start_0based = rebased_start;
            let cand = (win, matches, drift);
            if best.is_none_or(|prev| {
                is_better_certified_candidate(cand, prev, input.explicit_domain_1based.is_some())
            }) {
                best = Some(cand);
            }
        }
    }
    best.map(|(w, _, _)| w)
}

/// Zero-allocation borrowed decomposition of a `.pvault` sequence accession (e.g. `"UniRef100_P0A6F5"`,
/// `"P0A6F5_ECOLI/19-524"`, `"CH60_ECOLI/19-524"`, `"P31946.3/5-240"`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AccessionDomainQuery<'a> {
    pub raw_query: &'a str,
    /// Accession with `/start-end` domain range and `UniRef*_` prefix stripped (e.g. `"CH60_ECOLI"` or `"P0A6F5_ECOLI"`).
    pub stem_without_range: &'a str,
    /// Bare primary accession stem with species suffix `_ECOLI` and `.version` stripped (e.g. `"P0A6F5"` or `"CH60"`).
    pub bare_accession: &'a str,
    /// Optional 1-based inclusive Pfam domain range `(start_1based, end_1based)` parsed from `/start-end`.
    pub domain_range_1based: Option<(NonZeroU16, NonZeroU16)>,
}

impl<'a> AccessionDomainQuery<'a> {
    /// Strips `UniRef*_` or `sp|`/`tr|` prefixes, `.version`, and `_SPECIES` suffixes from a
    /// range-stripped accession slice in $O(|\text{acc}|)$ with zero heap allocation, returning
    /// `(stem_without_range, bare_accession)`.
    #[inline]
    #[must_use]
    pub fn parse_stem_without_range(before_slash: &'a str) -> (&'a str, &'a str) {
        if let Some(after_db) = before_slash
            .strip_prefix("sp|")
            .or_else(|| before_slash.strip_prefix("tr|"))
        {
            if let Some((acc_part, entry_part)) = after_db.split_once('|') {
                let acc_no_ver = acc_part.split_once('.').map_or(acc_part, |(s, _)| s);
                let bare_accession = acc_no_ver.split_once('_').map_or(acc_no_ver, |(b, _)| b);
                let entry_no_ver = entry_part.split_once('.').map_or(entry_part, |(s, _)| s);
                let stem_without_range = if entry_no_ver.is_empty() {
                    bare_accession
                } else {
                    entry_no_ver
                };
                return (stem_without_range, bare_accession);
            }
            let no_version = after_db.split_once('.').map_or(after_db, |(s, _)| s);
            let bare_accession = no_version.split_once('_').map_or(no_version, |(b, _)| b);
            return (no_version, bare_accession);
        }

        let uniref_stripped = before_slash
            .strip_prefix("UniRef100_")
            .or_else(|| before_slash.strip_prefix("UniRef90_"))
            .or_else(|| before_slash.strip_prefix("UniRef50_"))
            .unwrap_or(before_slash);

        let no_version = uniref_stripped
            .split_once('.')
            .map_or(uniref_stripped, |(stem, _ver)| stem);

        let bare_accession = no_version
            .split_once('_')
            .map_or(no_version, |(bare, _species)| bare);

        (no_version, bare_accession)
    }

    /// Decomposes a `.pvault` sequence accession in $O(|\text{acc}|)$ with zero heap allocation.
    #[must_use]
    pub fn parse(raw: &'a str) -> Self {
        let trimmed = raw.trim();
        let (before_slash, domain_range_1based) = match trimmed.rsplit_once('/') {
            Some((prefix, range_str)) => {
                let parsed_range = range_str.split_once('-').and_then(|(s_str, e_str)| {
                    let s = s_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                    let e = e_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                    (s <= e).then_some((s, e))
                });
                if parsed_range.is_some() {
                    (prefix, parsed_range)
                } else {
                    (trimmed, None)
                }
            }
            None => (trimmed, None),
        };

        let (stem_without_range, bare_accession) = Self::parse_stem_without_range(before_slash);

        Self {
            raw_query: trimmed,
            stem_without_range,
            bare_accession,
            domain_range_1based,
        }
    }

    /// Returns the 4 ordered candidate accession probes (`raw_query`, `stem_without_range`,
    /// `bare_accession`, and `stem_without_range` stripped of any `_SPECIES` suffix) for `.p3d` joins.
    #[inline]
    #[must_use]
    pub fn join_probes(&self) -> [&'a str; 4] {
        let stem_bare = self
            .stem_without_range
            .split_once('_')
            .map_or(self.stem_without_range, |(b, _)| b);
        [
            self.raw_query,
            self.stem_without_range,
            self.bare_accession,
            stem_bare,
        ]
    }
}

/// Resolves the best `.p3d` structure vault inside `dir` following `INV-P3D-DISCOVERY-CANONICAL`:
/// 1. `<dir>/structures.p3d` (canonical unified 3D structure vault)
/// 2. `<dir>/<preferred_stem>.p3d` (exact companion stem match)
/// 3. Largest `.p3d` file in `<dir>` (tie-broken lexicographically by filename)
#[must_use]
pub fn find_best_p3d_in_dir(
    dir: &std::path::Path,
    preferred_stem: Option<&std::ffi::OsStr>,
) -> Option<std::path::PathBuf> {
    let canonical = dir.join("structures.p3d");
    if canonical.is_file() {
        return Some(canonical);
    }
    if let Some(stem) = preferred_stem.filter(|s| !s.is_empty()) {
        let mut file_name = std::ffi::OsString::from(stem);
        file_name.push(".p3d");
        let companion = dir.join(file_name);
        if companion.is_file() {
            return Some(companion);
        }
    }
    let entries = std::fs::read_dir(dir).ok()?;
    let mut best: Option<(u64, std::ffi::OsString, std::path::PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
            && let Ok(meta) = entry.metadata()
        {
            let len = meta.len();
            let fname = entry.file_name();
            let replace = match &best {
                None => true,
                Some((best_len, best_name, _)) => {
                    len > *best_len || (len == *best_len && fname < *best_name)
                }
            };
            if replace {
                best = Some((len, fname, path));
            }
        }
    }
    best.map(|(_, _, p)| p)
}

/// Resolves the companion `.p3d` path for `vault_path` and optional `explicit_p3d` (`INV-P3D-DISCOVERY-CANONICAL`).
#[must_use]
pub fn resolve_companion_p3d_path(
    vault_path: &std::path::Path,
    explicit_p3d: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    let preferred_stem = if vault_path.is_dir() {
        None
    } else {
        vault_path.file_stem()
    };
    if let Some(exp) = explicit_p3d {
        if exp.is_dir() {
            return find_best_p3d_in_dir(exp, preferred_stem);
        }
        return exp.is_file().then(|| exp.to_path_buf());
    }
    if vault_path.is_dir() {
        return find_best_p3d_in_dir(vault_path, None);
    }
    let parent = vault_path.parent()?;
    let parent_dir = if parent.as_os_str().is_empty() {
        std::path::Path::new(".")
    } else {
        parent
    };
    find_best_p3d_in_dir(parent_dir, preferred_stem)
}
