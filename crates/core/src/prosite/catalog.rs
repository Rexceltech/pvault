//! Zero-Allocation `.rodata` Named Motif Catalog (`@<motif>`, `INV-NAMED-MOTIF-CATALOG`).
//!
//! Provides $O(1)$ / $O(\log N)$ lookup and substring/fuzzy search across:
//! - [`CURATED_MOTIFS`]: `92` curated biological, construct-liability, protease-cleavage,
//!   trafficking, `SLiM`, and 3Di structural motifs across 7 domain categories.
//! - [`PROSITE_MOTIFS`]: all `1,304` `<= 64`-position official `ExPASy` `prosite.dat` `TYPE=PATTERN`
//!   motifs, addressable by `@PSxxxxx` accession or `@<PROSITE_ID>`.

use super::PrositePattern;
use super::catalog_data::{CURATED_MOTIFS, PROSITE_BY_ID_INDEX, PROSITE_MOTIFS};
use crate::biophysics::AaComposition;
use crate::types::{Residue, State3Di};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::sync::LazyLock;

/// 1-based inclusive motif match interval `(start_pos, end_pos)` for JSON/MCP serialization.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MotifSpanDto {
    pub start_pos: u16,
    pub end_pos: u16,
}

/// Closed biological/engineering category for [`CuratedMotifEntry`] and [`NamedMotifDto`] (`INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotifCategory {
    Catalytic = 1,
    CofactorMetal = 2,
    ConstructLiability = 3,
    ProteaseCleavage = 4,
    Trafficking = 5,
    DegronSlim = 6,
    Structural3Di = 7,
    PrositeOfficial = 8,
}

const _: () = assert!(core::mem::size_of::<Option<MotifCategory>>() == 1);

impl MotifCategory {
    pub const ALL_CURATED: [Self; 7] = [
        Self::Catalytic,
        Self::CofactorMetal,
        Self::ConstructLiability,
        Self::ProteaseCleavage,
        Self::Trafficking,
        Self::DegronSlim,
        Self::Structural3Di,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Catalytic => "catalytic",
            Self::CofactorMetal => "cofactor_metal",
            Self::ConstructLiability => "construct_liability",
            Self::ProteaseCleavage => "protease_cleavage",
            Self::Trafficking => "trafficking",
            Self::DegronSlim => "degron_slim",
            Self::Structural3Di => "structural_3di",
            Self::PrositeOfficial => "prosite_official",
        }
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Catalytic => "Catalytic & Active Sites",
            Self::CofactorMetal => "Cofactor, Heme & Metal Binding",
            Self::ConstructLiability => "Construct & PTM Liabilities",
            Self::ProteaseCleavage => "Protease Cleavage & Affinity Tags",
            Self::Trafficking => "Subcellular Trafficking & Sorting",
            Self::DegronSlim => "Degrons & Signaling SLiMs",
            Self::Structural3Di => "3Di Structural Motifs",
            Self::PrositeOfficial => "ExPASy PROSITE Official",
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_3di(self) -> bool {
        matches!(self, Self::Structural3Di)
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("all") {
            return None;
        }
        match s.to_ascii_lowercase().as_str() {
            "catalytic" | "active_site" | "enzyme" => Some(Self::Catalytic),
            "cofactor_metal" | "cofactor" | "metal" | "heme" => Some(Self::CofactorMetal),
            "construct_liability" | "liability" | "construct" | "ptm" => {
                Some(Self::ConstructLiability)
            }
            "protease_cleavage" | "protease" | "cleavage" | "tag" | "tags" => {
                Some(Self::ProteaseCleavage)
            }
            "trafficking" | "sorting" | "localization" => Some(Self::Trafficking),
            "degron_slim" | "degron" | "slim" | "signaling" => Some(Self::DegronSlim),
            "structural_3di" | "3di" | "structural" => Some(Self::Structural3Di),
            "prosite_official" | "prosite" | "expasy" => Some(Self::PrositeOfficial),
            _ => None,
        }
    }
}

/// Source tier within the embedded Named Motif Catalog (`INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotifCatalogSource {
    Curated = 1,
    Prosite = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MotifCatalogSource>>() == 1);

impl MotifCatalogSource {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Curated => "curated",
            Self::Prosite => "prosite",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "curated" | "short" | "alias" => Some(Self::Curated),
            "prosite" | "expasy" | "official" => Some(Self::Prosite),
            _ => None,
        }
    }
}

/// Static `.rodata` entry for a curated biological/engineering motif alias (`@walker_a`, `@tev_protease`, etc.).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CuratedMotifEntry {
    pub id: &'static str,
    pub category: MotifCategory,
    pub name: &'static str,
    pub pattern: &'static str,
    pub prosite_accession: Option<&'static str>,
    pub description: &'static str,
}

/// Static `.rodata` entry for an official `ExPASy` `prosite.dat` `TYPE=PATTERN` motif (`@PS00028`, `@ZINC_FINGER_C2H2_1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PrositeCatalogEntry {
    pub accession: &'static str,
    pub id: &'static str,
    pub name: &'static str,
    pub pattern: &'static str,
}

/// Resolved named motif returned by [`resolve_named_motif`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ResolvedNamedMotif {
    pub handle_id: &'static str,
    pub secondary_id: Option<&'static str>,
    pub name: &'static str,
    pub pattern: &'static str,
    pub category: MotifCategory,
    pub source: MotifCatalogSource,
    pub description: &'static str,
}

impl ResolvedNamedMotif {
    #[inline]
    #[must_use]
    pub fn to_dto(self) -> NamedMotifDto {
        let where_field = if self.category.is_3di() {
            "motif_3di"
        } else {
            "motif"
        };
        NamedMotifDto {
            handle: format!("@{}", self.handle_id),
            id: self.handle_id,
            secondary_id: self.secondary_id,
            name: self.name,
            pattern: self.pattern,
            category: self.category,
            category_label: self.category.label(),
            source: self.source,
            description: self.description,
            where_snippet: format!("{where_field} = '@{}'", self.handle_id),
        }
    }
}

/// Wire DTO for a single catalog motif entry returned over REST or MCP resources.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NamedMotifDto {
    pub handle: String,
    pub id: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_id: Option<&'static str>,
    pub name: &'static str,
    pub pattern: &'static str,
    pub category: MotifCategory,
    pub category_label: &'static str,
    pub source: MotifCatalogSource,
    pub description: &'static str,
    pub where_snippet: String,
}

/// Paginated response for `GET /api/v1/catalog/motifs` and `search_motif_catalog`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MotifCatalogPageDto {
    pub total_matches: usize,
    pub total_curated: usize,
    pub total_prosite: usize,
    pub offset: usize,
    pub limit: usize,
    pub motifs: Vec<NamedMotifDto>,
}

#[inline]
fn cmp_ascii_case_insensitive(a: &str, b: &str) -> Ordering {
    for (ba, bb) in a.bytes().zip(b.bytes()) {
        match ba.to_ascii_uppercase().cmp(&bb.to_ascii_uppercase()) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    a.len().cmp(&b.len())
}

#[inline]
fn contains_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    let h_bytes = haystack.as_bytes();
    let n_bytes = needle_lower.as_bytes();
    if n_bytes.len() > h_bytes.len() {
        return false;
    }
    h_bytes.windows(n_bytes.len()).any(|win| {
        win.iter()
            .zip(n_bytes)
            .all(|(h, n)| h.to_ascii_lowercase() == *n)
    })
}

/// Resolves a named motif handle (e.g. `"@walker_a"`, `"walker_a"`, `"@PS00028"`, `"@ZINC_FINGER_C2H2_1"`,
/// or `"@prosite:PS00028"`) against [`CURATED_MOTIFS`] and [`PROSITE_MOTIFS`].
pub fn resolve_named_motif(raw: &str) -> anyhow::Result<ResolvedNamedMotif> {
    let trimmed = raw.trim().trim_matches('\'').trim_matches('"').trim();
    let without_at = trimmed.strip_prefix('@').unwrap_or(trimmed).trim();
    let key = without_at
        .strip_prefix("prosite:")
        .or_else(|| without_at.strip_prefix("PROSITE:"))
        .or_else(|| without_at.strip_prefix("motif:"))
        .or_else(|| without_at.strip_prefix("MOTIF:"))
        .unwrap_or(without_at)
        .trim();

    if key.is_empty() {
        anyhow::bail!(
            "Empty named motif reference '@' (expected e.g. '@walker_a', '@n_glycosylation', or '@PS00028')"
        );
    }

    // 1. Check curated short aliases first
    for entry in &CURATED_MOTIFS {
        if entry.id.eq_ignore_ascii_case(key) {
            return Ok(ResolvedNamedMotif {
                handle_id: entry.id,
                secondary_id: entry.prosite_accession,
                name: entry.name,
                pattern: entry.pattern,
                category: entry.category,
                source: MotifCatalogSource::Curated,
                description: entry.description,
            });
        }
    }

    // 2. O(log N) binary search in PROSITE_MOTIFS by accession (PSxxxxx)
    if let Ok(idx) =
        PROSITE_MOTIFS.binary_search_by(|e| cmp_ascii_case_insensitive(e.accession, key))
    {
        let entry = &PROSITE_MOTIFS[idx];
        return Ok(ResolvedNamedMotif {
            handle_id: entry.accession,
            secondary_id: Some(entry.id),
            name: entry.name,
            pattern: entry.pattern,
            category: MotifCategory::PrositeOfficial,
            source: MotifCatalogSource::Prosite,
            description: entry.name,
        });
    }

    // 3. O(log N) binary search in PROSITE_BY_ID_INDEX by official PROSITE ID (e.g. ASN_GLYCOSYLATION)
    if let Ok(pos) = PROSITE_BY_ID_INDEX.binary_search_by(|&idx| {
        let entry = &PROSITE_MOTIFS[usize::from(idx)];
        cmp_ascii_case_insensitive(entry.id, key)
    }) {
        let entry = &PROSITE_MOTIFS[usize::from(PROSITE_BY_ID_INDEX[pos])];
        return Ok(ResolvedNamedMotif {
            handle_id: entry.id,
            secondary_id: Some(entry.accession),
            name: entry.name,
            pattern: entry.pattern,
            category: MotifCategory::PrositeOfficial,
            source: MotifCatalogSource::Prosite,
            description: entry.name,
        });
    }

    let suggestions = suggest_named_motifs(key, 5);
    if suggestions.is_empty() {
        anyhow::bail!(
            "Unknown named motif '@{key}'. Examples: '@walker_a', '@n_glycosylation', '@zinc_finger_c2h2', '@tev_protease', '@PS00028'"
        );
    }
    let joined = suggestions.join(", ");
    anyhow::bail!("Unknown named motif '@{key}'; did you mean {joined}?")
}

/// Returns up to `max_suggestions` `@<handle>` candidates matching `query` by substring or token overlap.
#[must_use]
pub fn suggest_named_motifs(query: &str, max_suggestions: usize) -> Vec<String> {
    let q_lower = query.trim().trim_start_matches('@').to_ascii_lowercase();
    if q_lower.is_empty() || max_suggestions == 0 {
        return Vec::new();
    }
    let tokens: Vec<&str> = q_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2)
        .collect();

    let mut scored: Vec<(i32, String)> = Vec::new();

    for entry in &CURATED_MOTIFS {
        let mut score = 0i32;
        if contains_ascii_case_insensitive(entry.id, &q_lower) {
            score += 100;
        }
        if contains_ascii_case_insensitive(entry.name, &q_lower) {
            score += 60;
        }
        for tok in &tokens {
            if contains_ascii_case_insensitive(entry.id, tok) {
                score += 35;
            } else if contains_ascii_case_insensitive(entry.name, tok)
                || contains_ascii_case_insensitive(entry.description, tok)
            {
                score += 15;
            }
        }
        let dist = bounded_edit_distance(entry.id.as_bytes(), q_lower.as_bytes(), 3);
        if dist <= 3 {
            score += (4 - i32::from(dist)) * 30;
        }
        if score > 0 {
            scored.push((score, format!("@{}", entry.id)));
        }
    }

    for entry in &PROSITE_MOTIFS {
        let mut score = 0i32;
        if contains_ascii_case_insensitive(entry.accession, &q_lower)
            || contains_ascii_case_insensitive(entry.id, &q_lower)
        {
            score += 80;
        }
        for tok in &tokens {
            if contains_ascii_case_insensitive(entry.id, tok) {
                score += 25;
            } else if contains_ascii_case_insensitive(entry.name, tok) {
                score += 10;
            }
        }
        if score > 0 {
            scored.push((score, format!("@{} (@{})", entry.accession, entry.id)));
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_suggestions);
    scored.into_iter().map(|(_, s)| s).collect()
}

fn bounded_edit_distance(a: &[u8], b: &[u8], max_dist: u8) -> u8 {
    if a.len().abs_diff(b.len()) > usize::from(max_dist) {
        return max_dist.saturating_add(1);
    }
    if a.is_empty() {
        return u8::try_from(b.len()).unwrap_or(u8::MAX);
    }
    if b.is_empty() {
        return u8::try_from(a.len()).unwrap_or(u8::MAX);
    }
    let mut prev: Vec<u8> = (0..=b.len())
        .map(|i| u8::try_from(i).unwrap_or(u8::MAX))
        .collect();
    let mut curr = vec![0u8; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = u8::try_from(i + 1).unwrap_or(u8::MAX);
        let mut row_min = curr[0];
        let ca_up = ca.to_ascii_uppercase();
        for (j, &cb) in b.iter().enumerate() {
            let cost = u8::from(ca_up != cb.to_ascii_uppercase());
            let del = prev[j + 1].saturating_add(1);
            let ins = curr[j].saturating_add(1);
            let sub = prev[j].saturating_add(cost);
            let v = del.min(ins).min(sub);
            curr[j + 1] = v;
            row_min = row_min.min(v);
        }
        if row_min > max_dist {
            return max_dist.saturating_add(1);
        }
        core::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Searches the embedded Named Motif Catalog (`CURATED_MOTIFS` + `PROSITE_MOTIFS`) with optional
/// substring query, category filter, source filter, and pagination (`offset`, `limit`).
#[must_use]
pub fn search_motif_catalog(
    query: Option<&str>,
    category: Option<MotifCategory>,
    source: Option<MotifCatalogSource>,
    offset: usize,
    limit: usize,
) -> MotifCatalogPageDto {
    let clamped_limit = limit.clamp(1, 500);
    let q_lower = query
        .map(str::trim)
        .map(|s| s.trim_start_matches('@').to_ascii_lowercase())
        .unwrap_or_default();

    let include_curated = matches!(source, None | Some(MotifCatalogSource::Curated))
        && category != Some(MotifCategory::PrositeOfficial);
    let include_prosite = matches!(source, None | Some(MotifCatalogSource::Prosite))
        && matches!(category, None | Some(MotifCategory::PrositeOfficial));

    let mut matched: Vec<ResolvedNamedMotif> = Vec::new();

    if include_curated {
        for entry in &CURATED_MOTIFS {
            if let Some(cat) = category
                && entry.category != cat
            {
                continue;
            }
            if !q_lower.is_empty()
                && !contains_ascii_case_insensitive(entry.id, &q_lower)
                && !contains_ascii_case_insensitive(entry.name, &q_lower)
                && !contains_ascii_case_insensitive(entry.pattern, &q_lower)
                && !contains_ascii_case_insensitive(entry.description, &q_lower)
                && !entry
                    .prosite_accession
                    .is_some_and(|ac| contains_ascii_case_insensitive(ac, &q_lower))
            {
                continue;
            }
            matched.push(ResolvedNamedMotif {
                handle_id: entry.id,
                secondary_id: entry.prosite_accession,
                name: entry.name,
                pattern: entry.pattern,
                category: entry.category,
                source: MotifCatalogSource::Curated,
                description: entry.description,
            });
        }
    }

    if include_prosite {
        for entry in &PROSITE_MOTIFS {
            if !q_lower.is_empty()
                && !contains_ascii_case_insensitive(entry.accession, &q_lower)
                && !contains_ascii_case_insensitive(entry.id, &q_lower)
                && !contains_ascii_case_insensitive(entry.name, &q_lower)
                && !contains_ascii_case_insensitive(entry.pattern, &q_lower)
            {
                continue;
            }
            matched.push(ResolvedNamedMotif {
                handle_id: entry.accession,
                secondary_id: Some(entry.id),
                name: entry.name,
                pattern: entry.pattern,
                category: MotifCategory::PrositeOfficial,
                source: MotifCatalogSource::Prosite,
                description: entry.name,
            });
        }
    }

    let total_matches = matched.len();
    let motifs = matched
        .into_iter()
        .skip(offset)
        .take(clamped_limit)
        .map(ResolvedNamedMotif::to_dto)
        .collect();

    MotifCatalogPageDto {
        total_matches,
        total_curated: CURATED_MOTIFS.len(),
        total_prosite: PROSITE_MOTIFS.len(),
        offset,
        limit: clamped_limit,
        motifs,
    }
}

/// Maximum number of 1-based `[start_pos, end_pos]` spans retained per matched motif in [`MatchedCatalogMotifDto`].
pub const MAX_SPANS_PER_MATCHED_MOTIF: usize = 32;

/// Serializable DTO for a single catalog motif matched on a query protein sequence (`INV-MOTIF-SCAN-LAZYLOCK`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchedCatalogMotifDto {
    pub handle: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_id: Option<String>,
    pub name: String,
    pub pattern: String,
    pub category: MotifCategory,
    pub category_label: String,
    pub source: MotifCatalogSource,
    pub description: String,
    #[serde(default)]
    pub is_3di: bool,
    #[serde(default)]
    pub high_frequency: bool,
    #[serde(default)]
    pub spans: Vec<MotifSpanDto>,
}

struct CompiledCatalogMotif {
    meta: ResolvedNamedMotif,
    compiled: PrositePattern,
    high_frequency: bool,
}

/// Classifies short, unspecific PTM or low-information motifs (matching `ScanProsite` `SKIP_FREQUENT`).
#[must_use]
pub fn is_high_frequency_catalog_motif(
    handle_id: &str,
    secondary_id: Option<&str>,
    category: MotifCategory,
    compiled: &PrositePattern,
) -> bool {
    const FREQUENT_PROSITE_ACCESSIONS: &[&str] = &[
        "PS00001", // ASN_GLYCOSYLATION
        "PS00004", // CAMP_PHOSPHO_SITE
        "PS00005", // PKC_PHOSPHO_SITE
        "PS00006", // CK2_PHOSPHO_SITE
        "PS00007", // TYR_PHOSPHO_SITE_1
        "PS00008", // MYRISTYL
        "PS00009", // AMIDATION
        "PS00013", // PROKAR_LIPOPROTEIN
        "PS00016", // RGD
        "PS00017", // ATP_GTP_A (short P-loop when unanchored is kept non-frequent in curated, check below)
    ];
    const FREQUENT_CURATED_HANDLES: &[&str] = &[
        "n_glycosylation",
        "deamidation_ng",
        "isomerization_dg",
        "oxidation_met_trp",
        "dibasic_proteolysis",
        "cdk_consensus",
        "pka_consensus",
        "sumo_psi_kx_e",
        "sh3_pxxp_class1",
        "d_box_degron",
        "ken_box_degron",
    ];

    if category.is_3di() {
        return false;
    }
    if FREQUENT_CURATED_HANDLES
        .iter()
        .any(|h| h.eq_ignore_ascii_case(handle_id))
    {
        return true;
    }
    if handle_id != "walker_a"
        && (FREQUENT_PROSITE_ACCESSIONS
            .iter()
            .any(|ac| ac.eq_ignore_ascii_case(handle_id))
            || secondary_id.is_some_and(|sec| {
                FREQUENT_PROSITE_ACCESSIONS
                    .iter()
                    .any(|ac| ac.eq_ignore_ascii_case(sec))
            }))
    {
        return true;
    }
    if matches!(category, MotifCategory::ConstructLiability) && compiled.min_len() <= 4 {
        return true;
    }
    matches!(category, MotifCategory::PrositeOfficial)
        && !compiled.anchors().is_anchored()
        && compiled.min_len() <= 4
}

static COMPILED_CATALOG_MOTIFS: LazyLock<Vec<CompiledCatalogMotif>> = LazyLock::new(|| {
    let mut list = Vec::with_capacity(CURATED_MOTIFS.len() + PROSITE_MOTIFS.len());
    for entry in &CURATED_MOTIFS {
        let meta = ResolvedNamedMotif {
            handle_id: entry.id,
            secondary_id: entry.prosite_accession,
            name: entry.name,
            pattern: entry.pattern,
            category: entry.category,
            source: MotifCatalogSource::Curated,
            description: entry.description,
        };
        let compiled_res = if entry.category.is_3di() {
            PrositePattern::compile_3di(entry.pattern)
        } else {
            PrositePattern::compile(entry.pattern)
        };
        if let Ok(compiled) = compiled_res {
            let high_frequency = is_high_frequency_catalog_motif(
                meta.handle_id,
                meta.secondary_id,
                meta.category,
                &compiled,
            );
            list.push(CompiledCatalogMotif {
                meta,
                compiled,
                high_frequency,
            });
        }
    }

    for entry in &PROSITE_MOTIFS {
        // Skip official PROSITE entries already represented by a curated alias with the same accession
        if CURATED_MOTIFS
            .iter()
            .any(|c| c.prosite_accession == Some(entry.accession))
        {
            continue;
        }
        let meta = ResolvedNamedMotif {
            handle_id: entry.accession,
            secondary_id: Some(entry.id),
            name: entry.name,
            pattern: entry.pattern,
            category: MotifCategory::PrositeOfficial,
            source: MotifCatalogSource::Prosite,
            description: entry.name,
        };
        if let Ok(compiled) = PrositePattern::compile(entry.pattern) {
            let high_frequency = is_high_frequency_catalog_motif(
                meta.handle_id,
                meta.secondary_id,
                meta.category,
                &compiled,
            );
            list.push(CompiledCatalogMotif {
                meta,
                compiled,
                high_frequency,
            });
        }
    }
    list
});

/// Scans an unpacked amino acid sequence (`residues`) and optional Foldseek `State3Di` structural
/// sequence (`states_3di`) against the entire pre-compiled `1,396`-entry motif catalog in `< 150 µs`
/// using $O(L)$ [`AaComposition`] lower-bound pre-screening (`INV-MOTIF-SCAN-LAZYLOCK`).
#[must_use]
pub fn scan_sequence_motifs(
    residues: &[Residue],
    states_3di: Option<&[State3Di]>,
    include_frequent: bool,
) -> Vec<MatchedCatalogMotifDto> {
    if residues.is_empty() && states_3di.is_none_or(<[State3Di]>::is_empty) {
        return Vec::new();
    }
    let comp = AaComposition::from_residues(residues);
    let mut hits = Vec::new();

    for item in COMPILED_CATALOG_MOTIFS.iter() {
        if !include_frequent && item.high_frequency {
            continue;
        }
        let is_3di = item.meta.category.is_3di();
        let raw_spans = if is_3di {
            let Some(s3d) = states_3di else {
                continue;
            };
            if s3d.len() < item.compiled.min_len() {
                continue;
            }
            item.compiled.find_all_spans_3di(s3d)
        } else {
            if residues.len() < item.compiled.min_len()
                || !item.compiled.composition_bounds().is_satisfied_by(&comp)
            {
                continue;
            }
            item.compiled.find_all_spans(residues)
        };
        if raw_spans.is_empty() {
            continue;
        }
        let spans: Vec<MotifSpanDto> = raw_spans
            .into_iter()
            .take(MAX_SPANS_PER_MATCHED_MOTIF)
            .map(|s| MotifSpanDto {
                start_pos: s.start_pos.get(),
                end_pos: s.end_pos.get(),
            })
            .collect();
        hits.push(MatchedCatalogMotifDto {
            handle: format!("@{}", item.meta.handle_id),
            id: item.meta.handle_id.to_owned(),
            secondary_id: item.meta.secondary_id.map(str::to_owned),
            name: item.meta.name.to_owned(),
            pattern: item.meta.pattern.to_owned(),
            category: item.meta.category,
            category_label: item.meta.category.label().to_owned(),
            source: item.meta.source,
            description: item.meta.description.to_owned(),
            is_3di,
            high_frequency: item.high_frequency,
            spans,
        });
    }

    hits.sort_by(|a, b| {
        a.high_frequency
            .cmp(&b.high_frequency)
            .then_with(|| (a.source as u8).cmp(&(b.source as u8)))
            .then_with(|| {
                let a_start = a.spans.first().map_or(u16::MAX, |s| s.start_pos);
                let b_start = b.spans.first().map_or(u16::MAX, |s| s.start_pos);
                a_start.cmp(&b_start)
            })
            .then_with(|| a.id.cmp(&b.id))
    });
    hits
}

/// Curated multi-knuckle ($\ge 4$-ligand) structural metal-chelation motif match with partitioned
/// N-knuckle and C-knuckle 1-based `{Cys, His}` coordinating positions (`INV-WAVE4-CORE-ANCHOR-UNION-1`,
/// `INV-WAVE4-APO-METAL-CYS-MASK-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralMetalMotifSpan {
    pub motif_id: &'static str,
    pub start_pos: u16,
    pub end_pos: u16,
    pub n_knuckle_ligands: Vec<u16>,
    pub c_knuckle_ligands: Vec<u16>,
}

impl StructuralMetalMotifSpan {
    /// Iterates all 1-based `{Cys, His}` coordinating positions across both knuckles in ascending order.
    pub fn all_ligands(&self) -> impl Iterator<Item = u16> + '_ {
        self.n_knuckle_ligands
            .iter()
            .copied()
            .chain(self.c_knuckle_ligands.iter().copied())
    }
}

const MULTI_KNUCKLE_STRUCTURAL_METAL_IDS: [&str; 10] = [
    "gata_zinc_finger",
    "zinc_finger_c2h2",
    "ring_finger_c3hc4",
    "phd_zinc_finger",
    "nuclear_receptor_c4",
    "radical_sam_cxxxcyyc",
    "fe2s2_ferredoxin",
    "fe4s4_ferredoxin",
    "rieske_2fe2s",
    "rubredoxin_fe_c4",
];

fn collect_cys_his_in_1based_range(
    residues: &[Residue],
    start_1based: u16,
    end_1based: u16,
) -> Vec<u16> {
    if start_1based == 0 || end_1based < start_1based {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4);
    for pos in start_1based..=end_1based {
        let idx = usize::from(pos - 1);
        if residues
            .get(idx)
            .is_some_and(|&r| matches!(r, Residue::C | Residue::H))
        {
            out.push(pos);
        }
    }
    out
}

/// Scans `residues` against the 10 curated structural metal-coordination motifs (`>= 3` ligands for
/// Radical-SAM `CxxxCxxC`, `>= 4` ligands for multi-knuckle zinc/iron-sulfur cages) using an $O(1)$
/// [`AaComposition`] pre-gate (`cys >= 2 && cys + his >= 3`), partitioning each matched span into
/// N-knuckle and C-knuckle `{Cys, His}` ligand sets while excluding 2-Cys redox/hook/prosthetic motifs.
#[must_use]
pub fn extract_curated_structural_metal_clusters(
    residues: &[Residue],
) -> Vec<StructuralMetalMotifSpan> {
    if residues.len() < 8 {
        return Vec::new();
    }
    let comp = AaComposition::from_residues(residues);
    let counts = comp.canonical_counts();
    let cys = counts[Residue::C.as_usize()];
    let his = counts[Residue::H.as_usize()];
    if cys < 2 || cys.saturating_add(his) < 3 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for item in COMPILED_CATALOG_MOTIFS.iter().take(CURATED_MOTIFS.len()) {
        let id = item.meta.handle_id;
        if !MULTI_KNUCKLE_STRUCTURAL_METAL_IDS.contains(&id) {
            continue;
        }
        if residues.len() < item.compiled.min_len()
            || !item.compiled.composition_bounds().is_satisfied_by(&comp)
        {
            continue;
        }
        let min_ligands = if id == "radical_sam_cxxxcyyc" { 3 } else { 4 };
        for span in item.compiled.find_all_spans(residues) {
            let s = span.start_pos.get();
            let e = span.end_pos.get();
            let span_len = e.saturating_sub(s).saturating_add(1);
            let (n_knuckle_ligands, c_knuckle_ligands) = if span_len >= 13 {
                let n_end = s.saturating_add(5).min(e);
                let c_start = match id {
                    "phd_zinc_finger" => e.saturating_sub(14).max(n_end.saturating_add(1)),
                    "zinc_finger_c2h2" => e.saturating_sub(6).max(n_end.saturating_add(1)),
                    _ => e.saturating_sub(5).max(n_end.saturating_add(1)),
                };
                (
                    collect_cys_his_in_1based_range(residues, s, n_end),
                    collect_cys_his_in_1based_range(residues, c_start, e),
                )
            } else {
                let all = collect_cys_his_in_1based_range(residues, s, e);
                if all.len() >= 4 {
                    (all[..2].to_vec(), all[2..].to_vec())
                } else if id == "radical_sam_cxxxcyyc" && all.len() >= 3 {
                    (all[..1].to_vec(), all[1..].to_vec())
                } else {
                    (Vec::new(), Vec::new())
                }
            };
            if !n_knuckle_ligands.is_empty()
                && !c_knuckle_ligands.is_empty()
                && n_knuckle_ligands.len() + c_knuckle_ligands.len() >= min_ligands
            {
                out.push(StructuralMetalMotifSpan {
                    motif_id: id,
                    start_pos: s,
                    end_pos: e,
                    n_knuckle_ligands,
                    c_knuckle_ligands,
                });
            }
        }
    }
    if cys >= 3 && his >= 1 {
        append_nifq_mofes_clusters(residues, &mut out);
    }
    out
}

/// Detects the canonical `PF08892` `NifQ` `[Mo-3Fe-4S]` cluster-binding motif
/// (`C-[DE]-x-[DE]-x-H-x(3,5)-C-x(13,24)-C` with $\ge 2$ molybdate-coordinating basic `R/K`
/// residues in the C-terminal loop; Hernandez et al., *PNAS* 2008) without altering the
/// fixed 92-entry `CURATED_MOTIFS` table (`INV-NAMED-MOTIF-CATALOG`).
fn append_nifq_mofes_clusters(residues: &[Residue], out: &mut Vec<StructuralMetalMotifSpan>) {
    let n = residues.len();
    if n < 24 {
        return;
    }
    for i in 0..n.saturating_sub(23) {
        if residues[i] != Residue::C
            || !matches!(residues[i + 1], Residue::D | Residue::E)
            || !matches!(residues[i + 3], Residue::D | Residue::E)
            || residues[i + 5] != Residue::H
        {
            continue;
        }
        let c2_hi = (i + 11).min(n.saturating_sub(15));
        let Some(c2) = ((i + 9)..=c2_hi).find(|&k| residues[k] == Residue::C) else {
            continue;
        };
        let c3_lo = c2 + 14;
        let c3_hi = (c2 + 25).min(n - 1);
        if c3_lo > c3_hi {
            continue;
        }
        let Some(c3) = (c3_lo..=c3_hi).find(|&k| {
            residues[k] == Residue::C
                && residues[(c2 + 1)..k]
                    .iter()
                    .filter(|&&r| matches!(r, Residue::R | Residue::K))
                    .count()
                    >= 2
        }) else {
            continue;
        };
        let (Ok(s_1b), Ok(h_1b), Ok(c2_1b), Ok(e_1b)) = (
            u16::try_from(i + 1),
            u16::try_from(i + 6),
            u16::try_from(c2 + 1),
            u16::try_from(c3 + 1),
        ) else {
            continue;
        };
        out.push(StructuralMetalMotifSpan {
            motif_id: "nifq_mofes",
            start_pos: s_1b,
            end_pos: e_1b,
            n_knuckle_ligands: vec![s_1b, h_1b, c2_1b],
            c_knuckle_ligands: vec![e_1b],
        });
    }
}

/// Marks 0-based active-site and metal-coordinating positions on a wild-type reference/centroid sequence
/// (`mask.len() >= residues.len()`) matched by tightly constrained tokens (`popcnt <= 2`) of curated
/// [`MotifCategory::Catalytic`] and [`MotifCategory::CofactorMetal`] signatures (`INV-WAVE4-CLADE-LOG-ODDS-TOLERANCE-3`).
pub fn mark_catalytic_and_cofactor_conserved_residues(residues: &[Residue], mask: &mut [bool]) {
    if residues.is_empty() || mask.len() < residues.len() {
        return;
    }
    let comp = AaComposition::from_residues(residues);
    for item in COMPILED_CATALOG_MOTIFS.iter().take(CURATED_MOTIFS.len()) {
        if !matches!(
            item.meta.category,
            MotifCategory::Catalytic | MotifCategory::CofactorMetal
        ) || item.meta.handle_id == "his_metal_hx3h"
        {
            continue;
        }
        if residues.len() < item.compiled.min_len()
            || !item.compiled.composition_bounds().is_satisfied_by(&comp)
        {
            continue;
        }
        for span in item.compiled.find_all_spans(residues) {
            item.compiled.mark_constrained_match_positions(
                residues,
                span.start_pos.get(),
                span.end_pos.get(),
                2,
                mask,
            );
        }
    }
}
