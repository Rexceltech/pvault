//! Canonical Sequence Accession Provenance & Cluster Depth Tier ADTs
//! (`pvault_core::types::accession`).
//!
//! Single source of truth consumed across `pvault-query` (audit homolog tie-band stabilization)
//! and `pvault-audit` (cluster parent-band lookup and shallow-cluster near-exact stabilization;
//! `INV-PR4-TIEBAND-STAB-2`).

/// Closed 1-byte reference accession provenance tier ranking reviewed Swiss-Prot accessions ahead
/// of `TrEMBL` and `UPI` `UniParc` entries (`P0-7`, `INV-PR4-TIEBAND-STAB-2`).
///
/// Discriminants are non-zero (`1..=3`) so `Option<ReferenceAccessionTier>` occupies `1 byte`,
/// ordered with lower discriminant = higher curation priority (`ReviewedSwissProt < TrEmbl < UniParcUpi`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReferenceAccessionTier {
    ReviewedSwissProt = 1,
    TrEmbl = 2,
    UniParcUpi = 3,
}

const _: () = assert!(core::mem::size_of::<ReferenceAccessionTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ReferenceAccessionTier>>() == 1);

impl ReferenceAccessionTier {
    /// Classifies a vault sequence accession string (`sp|...`, `tr|...`, `UniRef100_...`, or bare
    /// UniProt/UniParc accession) into its canonical provenance tier with zero heap allocations.
    #[inline]
    #[must_use]
    pub fn classify(accession: Option<&str>) -> Self {
        let Some(raw) = accession.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::UniParcUpi;
        };
        let bare = strip_uniref_page_prefix_opt(raw).unwrap_or(raw);
        if bare.starts_with("UPI") {
            return Self::UniParcUpi;
        }
        if raw.starts_with("sp|") {
            return Self::ReviewedSwissProt;
        }
        if raw.starts_with("tr|") {
            return Self::TrEmbl;
        }
        // Canonical 6-char Swiss-Prot primary accession pattern (`[OPQ][0-9][A-Z0-9]{3}[0-9]` or
        // `[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]`, e.g. `P00720`, `P0A910`, `Q9Y261`) ranks ahead of
        // 10-char TrEMBL `A0A...` entries.
        let bytes = bare.as_bytes();
        let is_6char_sprot = bytes.len() == 6
            && bytes[0].is_ascii_uppercase()
            && bytes[1].is_ascii_digit()
            && bytes[5].is_ascii_digit()
            && (matches!(bytes[0], b'O' | b'P' | b'Q')
                || (bytes[2].is_ascii_uppercase()
                    && bytes[3..5].iter().all(u8::is_ascii_alphanumeric)));
        if is_6char_sprot {
            Self::ReviewedSwissProt
        } else {
            Self::TrEmbl
        }
    }

    /// Classifies a canonical `UniProtKB` accession stem (handling `sp|`, `tr|`, `UniRef*_`,
    /// `AF-<AC>-F<N>`, `.version`, `_<SPECIES>`, and `/start-end` wrappers) into its provenance
    /// tier: classic 6-char Swiss-Prot -> `ReviewedSwissProt`, canonical 10-char `UniProtKB` ->
    /// `TrEmbl`, and `UniParc` (`UPI...`) or non-UniProt stems -> `UniParcUpi`.
    #[inline]
    #[must_use]
    pub fn classify_uniprot_stem(stem: &str) -> Self {
        match extract_canonical_uniprot_stem(stem) {
            Some(ac) if ac.len() == 6 => Self::ReviewedSwissProt,
            Some(_) => Self::TrEmbl,
            None => Self::UniParcUpi,
        }
    }

    /// Returns `true` iff `self` represents a reviewed Swiss-Prot accession tier.
    #[inline]
    #[must_use]
    pub const fn is_reviewed_swissprot(self) -> bool {
        matches!(self, Self::ReviewedSwissProt)
    }

    /// Returns `true` iff `self` represents a canonical `UniProtKB` accession (`ReviewedSwissProt`
    /// or `TrEmbl`), excluding `UniParc` (`UPI...`) and unannotated non-UniProt stems.
    #[inline]
    #[must_use]
    pub const fn is_canonical_uniprot(self) -> bool {
        !matches!(self, Self::UniParcUpi)
    }

    /// Returns the higher-curation tier (`ReviewedSwissProt` > `TrEmbl` > `UniParcUpi`),
    /// corresponding to the smaller `#[repr(u8)]` discriminant.
    #[inline]
    #[must_use]
    pub const fn better(self, other: Self) -> Self {
        if (self as u8) <= (other as u8) {
            self
        } else {
            other
        }
    }
}

#[inline]
const fn is_upper_alnum(b: u8) -> bool {
    b.is_ascii_uppercase() || b.is_ascii_digit()
}

#[inline]
const fn is_non_opq_upper(b: u8) -> bool {
    b.is_ascii_uppercase() && !matches!(b, b'O' | b'P' | b'Q')
}

/// Returns `true` iff `s` matches the official 6-character `UniProtKB` accession syntax
/// (`[OPQ][0-9][A-Z0-9]{3}[0-9]` or `[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]`).
#[inline]
#[must_use]
pub const fn is_classic_6char_uniprot_accession(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 6 {
        return false;
    }
    let opq_form = matches!(b[0], b'O' | b'P' | b'Q')
        && b[1].is_ascii_digit()
        && is_upper_alnum(b[2])
        && is_upper_alnum(b[3])
        && is_upper_alnum(b[4])
        && b[5].is_ascii_digit();
    let alpha_form = is_non_opq_upper(b[0])
        && b[1].is_ascii_digit()
        && b[2].is_ascii_uppercase()
        && is_upper_alnum(b[3])
        && is_upper_alnum(b[4])
        && b[5].is_ascii_digit();
    opq_form || alpha_form
}

/// Returns `true` iff `s` matches the official 6- or 10-character `UniProtKB` accession syntax
/// (`[OPQ][0-9][A-Z0-9]{3}[0-9]` or `[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}`).
#[inline]
#[must_use]
pub const fn is_canonical_uniprot_accession(s: &str) -> bool {
    let b = s.as_bytes();
    match b.len() {
        6 => is_classic_6char_uniprot_accession(s),
        10 => {
            is_non_opq_upper(b[0])
                && b[1].is_ascii_digit()
                && b[2].is_ascii_uppercase()
                && is_upper_alnum(b[3])
                && is_upper_alnum(b[4])
                && b[5].is_ascii_digit()
                && b[6].is_ascii_uppercase()
                && is_upper_alnum(b[7])
                && is_upper_alnum(b[8])
                && b[9].is_ascii_digit()
        }
        _ => false,
    }
}

/// Strips a canonical `PVAULT30`/`PVAULT31` `HeaderPage` `UniRef` prefix (`UniRef100_`,
/// `UniRef90_`, or `UniRef50_`) without trimming whitespace, returning `None` if absent.
///
/// Matches `PagePrefixKind` and `REP_ID_STRIPPED_SENTINEL_BYTE` (`0x03`) byte-for-byte
/// (`INV-DESC-COMPONENT-ISOLATED-ZERO-COPY`, `INV-LANE1-ZERO-OND-LAYOUT-DRIFT-1`).
#[inline]
#[must_use]
pub fn strip_uniref_page_prefix_opt(raw: &str) -> Option<&str> {
    raw.strip_prefix("UniRef100_")
        .or_else(|| raw.strip_prefix("UniRef90_"))
        .or_else(|| raw.strip_prefix("UniRef50_"))
}

/// Strips an optional `UniRef100_`, `UniRef90_`, `UniRef50_`, or `UniRef30_` cluster prefix
/// without trimming whitespace, returning `raw` unchanged if none is present.
#[inline]
#[must_use]
pub fn strip_uniref_prefix(raw: &str) -> &str {
    strip_uniref_page_prefix_opt(raw)
        .or_else(|| raw.strip_prefix("UniRef30_"))
        .unwrap_or(raw)
}

#[inline]
fn strip_afdb_tile_suffix(s: &str) -> Option<&str> {
    let (prefix, frag) = s.rsplit_once("-F")?;
    if frag.is_empty() || !frag.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    is_canonical_uniprot_accession(prefix).then_some(prefix)
}

#[inline]
fn extract_afdb_ac_slice(raw: &str) -> Option<&str> {
    let stem = raw.split('/').next().unwrap_or(raw);
    let after_af = if stem.len() >= 6 && stem.as_bytes()[..3].eq_ignore_ascii_case(b"AF-") {
        &stem[3..]
    } else {
        return None;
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
    let (ac, frag) = without_model.rsplit_once('-')?;
    let fb = frag.as_bytes();
    if fb.len() >= 2 && fb[0].eq_ignore_ascii_case(&b'F') && fb[1..].iter().all(u8::is_ascii_digit)
    {
        Some(ac)
    } else {
        None
    }
}

/// Extracts a canonical 6- or 10-character `UniProtKB` accession stem from `raw` with zero heap
/// allocations, stripping `UniRef{30,50,90,100}_`, `AF-<AC>-F<N>[-model_v<V>]`, `sp|`/`tr|`,
/// `/start-end`, `.version`, `_<SPECIES>`, and `-F<N>` tile wrappers. Returns `None` for
/// `UniParc` (`UPI...`), PDB/Pfam IDs, or non-`UniProtKB` accessions.
#[inline]
#[must_use]
pub fn extract_canonical_uniprot_stem(raw: &str) -> Option<&str> {
    let cleaned = strip_uniref_prefix(raw.trim());
    if let Some(af_ac) = extract_afdb_ac_slice(cleaned)
        && is_canonical_uniprot_accession(af_ac)
    {
        return Some(af_ac);
    }
    let without_range = cleaned.split('/').next().unwrap_or(cleaned);
    let core_tok = if let Some(rest) = without_range
        .strip_prefix("sp|")
        .or_else(|| without_range.strip_prefix("tr|"))
        .or_else(|| without_range.strip_prefix("SP|"))
        .or_else(|| without_range.strip_prefix("TR|"))
    {
        rest.split('|').next().unwrap_or(rest)
    } else {
        without_range
    };
    let no_ver = core_tok.split('.').next().unwrap_or(core_tok);
    if is_canonical_uniprot_accession(no_ver) {
        return Some(no_ver);
    }
    if let Some((prefix, species)) = no_ver.split_once('_')
        && !species.is_empty()
        && is_canonical_uniprot_accession(prefix)
    {
        return Some(prefix);
    }
    strip_afdb_tile_suffix(no_ver)
}

/// Zero-allocation stack-resident canonical uppercase 6- or 10-character `UniProtKB` base
/// accession (isoform `-\d+` stripped, ASCII-uppercased; `12 B`, `Copy`).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalBaseAc {
    buf: [u8; 10],
    len: u8,
}

const _: () = assert!(core::mem::size_of::<CanonicalBaseAc>() <= 12);

impl CanonicalBaseAc {
    /// Returns the normalized uppercase canonical `UniProtKB` base accession string slice.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        let slice = &self.buf[..usize::from(self.len)];
        core::str::from_utf8(slice).unwrap_or("")
    }
}

impl core::fmt::Debug for CanonicalBaseAc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("CanonicalBaseAc")
            .field(&self.as_str())
            .finish()
    }
}

impl core::fmt::Display for CanonicalBaseAc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[inline]
fn try_build_canonical_base_ac(candidate: &str) -> Option<CanonicalBaseAc> {
    let bytes = candidate.as_bytes();
    if bytes.len() != 6 && bytes.len() != 10 {
        return None;
    }
    let mut buf = [0u8; 10];
    for (dst, &src) in buf.iter_mut().zip(bytes.iter()) {
        if !src.is_ascii() {
            return None;
        }
        *dst = src.to_ascii_uppercase();
    }
    let upper = core::str::from_utf8(&buf[..bytes.len()]).ok()?;
    if !is_canonical_uniprot_accession(upper) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Validated bytes.len() is 6 or 10 <= u8::MAX"
    )]
    Some(CanonicalBaseAc {
        buf,
        len: bytes.len() as u8,
    })
}

#[inline]
fn strip_uniprot_isoform_or_tile_suffix(tok: &str) -> &str {
    if let Some((base, suffix)) = tok.split_once('-')
        && !base.is_empty()
        && !suffix.is_empty()
    {
        let sb = suffix.as_bytes();
        let is_isoform = sb.iter().all(u8::is_ascii_digit);
        let is_af_tile =
            sb.len() >= 2 && matches!(sb[0], b'F' | b'f') && sb[1..].iter().all(u8::is_ascii_digit);
        if is_isoform || is_af_tile {
            return base;
        }
    }
    tok
}

/// Extracts a case-normalized, isoform-stripped (`-\d+`) canonical 6- or 10-character `UniProtKB`
/// base accession from `raw` with zero heap allocations (`INV-W1-NO-CHIMERA-ALIAS-2`).
///
/// Handles `UniRef{30,50,90,100}_`, `AF-<AC>-F<N>[-model_v<V>]`, `sp|`/`tr|` (case-insensitive),
/// `/start-end`, `.version`, `_<SPECIES>`, `-F<N>` tile suffixes, `-\d+` isoform suffixes (e.g.,
/// `"P00918-2"` -> `"P00918"`), and lowercase inputs (`"p0aa25"` -> `"P0AA25"`). Returns `None`
/// for `UniParc` (`UPI...`), PDB chain IDs, Pfam IDs, or `UniProt` entry mnemonics (`"CAH2_HUMAN"`).
#[must_use]
pub fn extract_canonical_uniprot_base_ac_norm(raw: &str) -> Option<CanonicalBaseAc> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.is_ascii() {
        return None;
    }
    let cleaned = if trimmed.len() > 7
        && trimmed.as_bytes()[..6].eq_ignore_ascii_case(b"uniref")
        && let Some(idx) = trimmed.find('_')
    {
        &trimmed[idx + 1..]
    } else {
        trimmed
    };
    let without_range = cleaned.split('/').next().unwrap_or(cleaned);
    if without_range.len() > 3 && without_range.as_bytes()[..3].eq_ignore_ascii_case(b"af-") {
        let rest = &without_range[3..];
        let af_ac = rest.split('-').next().unwrap_or(rest);
        if let Some(ac) = try_build_canonical_base_ac(af_ac) {
            return Some(ac);
        }
    }
    let core_tok = if without_range.len() > 3
        && (without_range.as_bytes()[..3].eq_ignore_ascii_case(b"sp|")
            || without_range.as_bytes()[..3].eq_ignore_ascii_case(b"tr|"))
    {
        let rest = &without_range[3..];
        rest.split('|').next().unwrap_or(rest)
    } else {
        without_range
    };
    let no_ver = core_tok.split('.').next().unwrap_or(core_tok);
    let no_iso = strip_uniprot_isoform_or_tile_suffix(no_ver);
    if let Some(ac) = try_build_canonical_base_ac(no_iso) {
        return Some(ac);
    }
    if let Some((prefix, species)) = no_ver.split_once('_')
        && !species.is_empty()
    {
        let pfx_no_iso = strip_uniprot_isoform_or_tile_suffix(prefix);
        if let Some(ac) = try_build_canonical_base_ac(pfx_no_iso) {
            return Some(ac);
        }
    }
    None
}

/// Detects an explicit `UniProtKB` isoform suffix (`<canonical-6-or-10-char-AC>-<digits>`) on
/// `raw` (including `UniRef*_`, `sp|...|`, `tr|...|`, and `/start-end` wrappers) with zero heap
/// allocations, returning the normalized canonical base accession.
///
/// Rejects bare non-isoform accessions (`"P04637"`), `AlphaFold` tiles (`"AF-P04637-F1"`),
/// hyphenated gene symbols (`"IL-6"`, `"HLA-A"`), PDB chain IDs (`"1QYS_A"`), and Pfam IDs.
#[must_use]
pub fn extract_explicit_uniprot_isoform_base(raw: &str) -> Option<CanonicalBaseAc> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.is_ascii() {
        return None;
    }
    let cleaned = if trimmed.len() > 7
        && trimmed.as_bytes()[..6].eq_ignore_ascii_case(b"uniref")
        && let Some(idx) = trimmed.find('_')
    {
        &trimmed[idx + 1..]
    } else {
        trimmed
    };
    let without_range = cleaned.split('/').next().unwrap_or(cleaned);
    if without_range.len() > 3 && without_range.as_bytes()[..3].eq_ignore_ascii_case(b"af-") {
        return None;
    }
    let core_tok = if without_range.len() > 3
        && (without_range.as_bytes()[..3].eq_ignore_ascii_case(b"sp|")
            || without_range.as_bytes()[..3].eq_ignore_ascii_case(b"tr|"))
    {
        let rest = &without_range[3..];
        rest.split('|').next().unwrap_or(rest)
    } else {
        without_range
    };
    let no_ver = core_tok.split('.').next().unwrap_or(core_tok);
    let (base, suffix) = no_ver.split_once('-')?;
    if base.is_empty() || suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    try_build_canonical_base_ac(base)
}

/// Normalizes an accession probe string by stripping trailing `/range` coordinates and `AF-` /
/// `sp|` / `tr|` wrapper prefixes while preserving non-UniProt stems (such as PDB chain IDs).
#[inline]
#[must_use]
pub fn normalize_accession_probe(raw: &str) -> Option<&str> {
    let base = raw.trim().split('/').next()?.trim();
    if base.is_empty() {
        return None;
    }
    if let Some(rest) = base
        .strip_prefix("AF-")
        .or_else(|| base.strip_prefix("af-"))
    {
        let core = rest.split('-').next().unwrap_or(rest).trim();
        if !core.is_empty() {
            return Some(core);
        }
    }
    for pfx in ["sp|", "tr|", "SP|", "TR|"] {
        if let Some(rest) = base.strip_prefix(pfx) {
            let core = rest.split('|').next().unwrap_or(rest).trim();
            if !core.is_empty() {
                return Some(core);
            }
        }
    }
    Some(base)
}

/// Canonical 4-character ASCII alphanumeric PDB stem parser returning uppercase bytes.
#[inline]
#[must_use]
pub fn parse_pdb_id_4_upper(raw: &str) -> Option<[u8; 4]> {
    let bytes = raw.as_bytes();
    if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some([
        bytes[0].to_ascii_uppercase(),
        bytes[1].to_ascii_uppercase(),
        bytes[2].to_ascii_uppercase(),
        bytes[3].to_ascii_uppercase(),
    ])
}

/// Returns `true` iff `tok` matches a 4-character PDB ID with optional `_<chain>` or `.<chain>` suffix.
#[inline]
#[must_use]
pub fn is_pdb_id_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.len() < 4 || !bytes[0].is_ascii_digit() {
        return false;
    }
    if !bytes[1..4].iter().all(u8::is_ascii_alphanumeric)
        || !bytes[1..4].iter().any(u8::is_ascii_alphabetic)
    {
        return false;
    }
    if bytes.len() == 4 {
        return true;
    }
    if matches!(bytes[4], b'_' | b'.') {
        let suffix = &bytes[5..];
        return (1..=4).contains(&suffix.len()) && suffix.iter().all(u8::is_ascii_alphanumeric);
    }
    false
}

/// Returns `true` iff `tok` matches a Pfam family accession (`PF\d{5}(.\d+)?`).
#[inline]
#[must_use]
pub fn is_pfam_id_token(tok: &str) -> bool {
    let base = tok.split('.').next().unwrap_or(tok);
    let b = base.as_bytes();
    b.len() == 7
        && b[0].eq_ignore_ascii_case(&b'P')
        && b[1].eq_ignore_ascii_case(&b'F')
        && b[2..7].iter().all(u8::is_ascii_digit)
}

/// Returns `true` iff `tok` matches an Ensembl gene/transcript/protein identifier (`ENS...[GTP]\d{11}`).
#[inline]
#[must_use]
pub fn is_ensembl_id_token(tok: &str) -> bool {
    let base = match tok.split_once('.') {
        Some((lhs, ver)) => {
            if ver.is_empty() || !ver.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            lhs
        }
        None => tok,
    };
    let b = base.as_bytes();
    if !(15..=21).contains(&b.len()) || !b[..3].eq_ignore_ascii_case(b"ENS") {
        return false;
    }
    let digits_start = b.len() - 11;
    let kind_byte = b[digits_start - 1].to_ascii_uppercase();
    matches!(kind_byte, b'G' | b'T' | b'P')
        && b[3..digits_start - 1].iter().all(u8::is_ascii_alphabetic)
        && b[digits_start..].iter().all(u8::is_ascii_digit)
}

/// Returns `true` iff `tok` matches a `UniParc` accession (`UPI0[0-9A-Fa-f]{6,}`).
#[inline]
#[must_use]
pub fn is_uniparc_id_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() >= 10
        && b[..4].eq_ignore_ascii_case(b"UPI0")
        && b[4..].iter().all(u8::is_ascii_hexdigit)
}

/// Returns `true` iff `tok` matches an `AlphaFold` DB identifier (`AF-<AC>-F<digits>...`).
#[inline]
#[must_use]
pub fn is_afdb_id_token(tok: &str) -> bool {
    let Some(after_af) = tok
        .get(3..)
        .filter(|_| tok.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("AF-")))
    else {
        return false;
    };
    let Some((acc, rest)) = after_af.split_once('-') else {
        return false;
    };
    if !(6..=16).contains(&acc.len())
        || !acc.bytes().all(|b| b.is_ascii_alphanumeric())
        || !acc.bytes().any(|b| b.is_ascii_digit())
    {
        return false;
    }
    let frag = rest.split_once('-').map_or(rest, |(f, _)| f);
    let fb = frag.as_bytes();
    fb.len() >= 2 && fb[0].eq_ignore_ascii_case(&b'F') && fb[1..].iter().all(u8::is_ascii_digit)
}

/// Returns `true` iff `tok` matches a `UniRef` cluster identifier (`UniRef..._...`).
#[inline]
#[must_use]
pub fn is_uniref_id_token(tok: &str) -> bool {
    tok.get(..6)
        .is_some_and(|p| p.eq_ignore_ascii_case("uniref"))
        && tok.contains('_')
}

/// Returns `true` iff `tok` is a pipe-delimited database FASTA header token (`sp|...`, `pdb|...`, etc.).
#[inline]
#[must_use]
pub fn is_pipe_db_header_token(tok: &str) -> bool {
    let Some((prefix, rest)) = tok.split_once('|') else {
        return false;
    };
    !rest.is_empty()
        && (prefix.eq_ignore_ascii_case("sp")
            || prefix.eq_ignore_ascii_case("tr")
            || prefix.eq_ignore_ascii_case("pdb")
            || prefix.eq_ignore_ascii_case("ref")
            || prefix.eq_ignore_ascii_case("gb")
            || prefix.eq_ignore_ascii_case("emb")
            || prefix.eq_ignore_ascii_case("dbj")
            || rest.contains('|'))
}

/// Returns `true` iff `tok` is a compact underscore-joined identifier (`<alnum>_<alnum/._->`, `<= 48 B`).
#[inline]
#[must_use]
pub fn is_underscore_identifier_token(tok: &str) -> bool {
    if tok.len() > 48 {
        return false;
    }
    let Some((lhs, rhs)) = tok.split_once('_') else {
        return false;
    };
    !lhs.is_empty()
        && !rhs.is_empty()
        && lhs.bytes().all(|b| b.is_ascii_alphanumeric())
        && rhs
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Returns `true` iff a single-line trimmed input looks like a pasted database accession token
/// rather than a polypeptide or nucleotide sequence.
#[inline]
#[must_use]
pub fn is_pasted_accession_input(trimmed: &str) -> bool {
    let mut words = trimmed.split_whitespace();
    let Some(first) = words.next() else {
        return false;
    };
    let is_single_token = words.next().is_none();
    if is_pipe_db_header_token(first)
        || is_uniref_id_token(first)
        || is_uniparc_id_token(first)
        || is_afdb_id_token(first)
    {
        return true;
    }
    if !is_single_token {
        return false;
    }
    let bare = first.trim_end_matches([',', ';']);
    is_canonical_uniprot_accession(bare)
        || is_pdb_id_token(bare)
        || is_pfam_id_token(bare)
        || is_ensembl_id_token(bare)
        || is_underscore_identifier_token(bare)
}

/// Closed 1-byte discrete clade-depth tier ordered monotonically (`Singleton < Shallow2To4 <
/// Moderate5To15 < Deep16Plus`) so tie-band stabilization always ranks deep evolutionary clades
/// strictly ahead of shallow or singleton clusters (`INV-PR4-TIEBAND-STAB-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClusterDepthTier {
    Singleton = 1,
    Shallow2To4 = 2,
    Moderate5To15 = 3,
    Deep16Plus = 4,
}

const _: () = assert!(core::mem::size_of::<ClusterDepthTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ClusterDepthTier>>() == 1);

impl ClusterDepthTier {
    /// Classifies a cluster `member_count` into its discrete depth tier.
    #[inline]
    #[must_use]
    pub const fn from_member_count(member_count: u32) -> Self {
        if member_count >= 16 {
            Self::Deep16Plus
        } else if member_count >= 5 {
            Self::Moderate5To15
        } else if member_count >= 2 {
            Self::Shallow2To4
        } else {
            Self::Singleton
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_accession_tier_classifies_sprot_trembl_and_uniparc() {
        assert_eq!(
            ReferenceAccessionTier::classify(Some("sp|P04637|P53_HUMAN")),
            ReferenceAccessionTier::ReviewedSwissProt
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_P04637")),
            ReferenceAccessionTier::ReviewedSwissProt
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_Q9Y261")),
            ReferenceAccessionTier::ReviewedSwissProt
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("tr|A0A2I2Y7Z8|P53_GORGO")),
            ReferenceAccessionTier::TrEmbl
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_A0A2I2Y7Z8")),
            ReferenceAccessionTier::TrEmbl
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_UPI0038D25B32")),
            ReferenceAccessionTier::UniParcUpi
        );
        assert_eq!(
            ReferenceAccessionTier::classify(None),
            ReferenceAccessionTier::UniParcUpi
        );
        assert!(ReferenceAccessionTier::ReviewedSwissProt < ReferenceAccessionTier::TrEmbl);
        assert!(ReferenceAccessionTier::TrEmbl < ReferenceAccessionTier::UniParcUpi);
    }

    #[test]
    fn cluster_depth_tier_is_monotonic() {
        assert_eq!(
            ClusterDepthTier::from_member_count(0),
            ClusterDepthTier::Singleton
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(1),
            ClusterDepthTier::Singleton
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(4),
            ClusterDepthTier::Shallow2To4
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(15),
            ClusterDepthTier::Moderate5To15
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(16),
            ClusterDepthTier::Deep16Plus
        );
        assert!(ClusterDepthTier::Singleton < ClusterDepthTier::Shallow2To4);
        assert!(ClusterDepthTier::Shallow2To4 < ClusterDepthTier::Moderate5To15);
        assert!(ClusterDepthTier::Moderate5To15 < ClusterDepthTier::Deep16Plus);
    }

    #[test]
    fn canonical_uniprot_stem_and_accession_classifiers_cover_wrappers_and_reject_non_uniprot() {
        assert_eq!(
            extract_canonical_uniprot_stem("UniRef100_P01857"),
            Some("P01857")
        );
        assert_eq!(
            extract_canonical_uniprot_stem("UniRef30_A0A0B4J1X5"),
            Some("A0A0B4J1X5")
        );
        assert_eq!(
            extract_canonical_uniprot_stem("AF-P04637-F1-model_v4/1-200"),
            Some("P04637")
        );
        assert_eq!(
            extract_canonical_uniprot_stem("sp|P00533|EGFR_HUMAN"),
            Some("P00533")
        );
        assert_eq!(
            extract_canonical_uniprot_stem("P00533_HUMAN/712-979"),
            Some("P00533")
        );
        assert_eq!(extract_canonical_uniprot_stem("P04637-F1"), Some("P04637"));
        assert_eq!(
            extract_canonical_uniprot_stem("UniRef100_UPI0001234567"),
            None
        );
        assert_eq!(extract_canonical_uniprot_stem("1N8Z_A"), None);
        assert_eq!(extract_canonical_uniprot_stem("PF00069"), None);

        assert_eq!(
            ReferenceAccessionTier::classify_uniprot_stem("P04637"),
            ReferenceAccessionTier::ReviewedSwissProt
        );
        assert_eq!(
            ReferenceAccessionTier::classify_uniprot_stem("A0A0B4J1X5"),
            ReferenceAccessionTier::TrEmbl
        );
        assert_eq!(
            ReferenceAccessionTier::classify_uniprot_stem("1N8Z_A"),
            ReferenceAccessionTier::UniParcUpi
        );
        assert!(ReferenceAccessionTier::ReviewedSwissProt.is_canonical_uniprot());
        assert!(ReferenceAccessionTier::TrEmbl.is_canonical_uniprot());
        assert!(!ReferenceAccessionTier::UniParcUpi.is_canonical_uniprot());
        assert_eq!(
            ReferenceAccessionTier::UniParcUpi.better(ReferenceAccessionTier::TrEmbl),
            ReferenceAccessionTier::TrEmbl
        );
        assert_eq!(
            ReferenceAccessionTier::TrEmbl.better(ReferenceAccessionTier::ReviewedSwissProt),
            ReferenceAccessionTier::ReviewedSwissProt
        );

        assert_eq!(normalize_accession_probe("AF-P00918-F1"), Some("P00918"));
        assert_eq!(
            normalize_accession_probe("sp|P00918|CAH2_HUMAN/1-260"),
            Some("P00918")
        );
        assert_eq!(normalize_accession_probe("1n8z_A/1-200"), Some("1n8z_A"));
        assert_eq!(normalize_accession_probe("   "), None);

        assert_eq!(parse_pdb_id_4_upper("1n8z"), Some(*b"1N8Z"));
        assert_eq!(parse_pdb_id_4_upper("1N8Z_A"), None);
        assert!(is_pasted_accession_input("P42212"));
        assert!(is_pasted_accession_input("1BZ1_A"));
        assert!(is_pasted_accession_input("PF00069.25"));
        assert!(is_pasted_accession_input("ENSP00000269305.4"));
        assert!(is_pasted_accession_input("AF-P04637-F1-model_v4"));
        assert!(is_pasted_accession_input("sp|P00918|CAH2_HUMAN"));
        assert!(!is_pasted_accession_input("ACDEFGHIKLMNPQRSTVWY"));

        assert_eq!(
            strip_uniref_page_prefix_opt("UniRef100_P00533"),
            Some("P00533")
        );
        assert_eq!(
            strip_uniref_page_prefix_opt("UniRef90_P00533"),
            Some("P00533")
        );
        assert_eq!(
            strip_uniref_page_prefix_opt("UniRef50_P00533"),
            Some("P00533")
        );
        // On-disk HeaderPage 0x03 sentinel domain strictly excludes UniRef30_.
        assert_eq!(strip_uniref_page_prefix_opt("UniRef30_P00533"), None);
        assert_eq!(strip_uniref_page_prefix_opt(" UniRef100_P00533"), None);
        assert_eq!(strip_uniref_prefix("UniRef30_P00533"), "P00533");
        assert_eq!(strip_uniref_prefix("UniRef100_P00533"), "P00533");
        assert_eq!(strip_uniref_prefix("P00533"), "P00533");
    }

    #[test]
    fn canonical_uniprot_base_ac_norm_handles_lowercase_and_isoforms() {
        let norm =
            |s: &str| extract_canonical_uniprot_base_ac_norm(s).map(|ac| ac.as_str().to_owned());
        assert_eq!(norm("p0aa25").as_deref(), Some("P0AA25"));
        assert_eq!(norm("P00918-2").as_deref(), Some("P00918"));
        assert_eq!(
            norm("sp|p00918-2|CAH2_HUMAN/11-259").as_deref(),
            Some("P00918")
        );
        assert_eq!(norm("uniref100_p0aa25-1").as_deref(), Some("P0AA25"));
        assert_eq!(norm("af-p04637-f1-model_v4").as_deref(), Some("P04637"));
        assert_eq!(norm("a0a0b4j1x5-3").as_deref(), Some("A0A0B4J1X5"));
        assert_eq!(norm("P0AA25_ECOLI/1-109").as_deref(), Some("P0AA25"));
        assert_eq!(norm("CAH2_HUMAN"), None);
        assert_eq!(norm("6LUR_D"), None);
        assert_eq!(norm("PF00069"), None);
        assert_eq!(norm("UniRef100_UPI0001234567"), None);
    }

    #[test]
    fn explicit_uniprot_isoform_base_accepts_isoforms_and_rejects_non_isoforms() {
        let iso =
            |s: &str| extract_explicit_uniprot_isoform_base(s).map(|ac| ac.as_str().to_owned());
        assert_eq!(iso("P04637-2").as_deref(), Some("P04637"));
        assert_eq!(iso("p04637-1").as_deref(), Some("P04637"));
        assert_eq!(iso("sp|P04637-2|P53_HUMAN").as_deref(), Some("P04637"));
        assert_eq!(
            iso("tr|A0A024RBG1-3|A0A024RBG1_HUMAN").as_deref(),
            Some("A0A024RBG1")
        );
        assert_eq!(iso("A0A024RBG1-3").as_deref(), Some("A0A024RBG1"));
        assert_eq!(iso("UniRef100_P04637-2").as_deref(), Some("P04637"));
        assert_eq!(
            iso("sp|P00918-2|CAH2_HUMAN/11-259").as_deref(),
            Some("P00918")
        );
        for non_iso in [
            "P04637",
            "A0A024RBG1",
            "AF-P04637-F1",
            "AF-P04637-2-model_v4",
            "IL-6",
            "HLA-A",
            "TNF-1",
            "1QYS_A",
            "PF00069",
            "P04637-F1",
            "P04637-2a",
            "P04637-",
            "UniRef100_P04637",
        ] {
            assert_eq!(
                iso(non_iso),
                None,
                "'{non_iso}' must NOT be classified as explicit UniProt isoform"
            );
        }
    }
}
