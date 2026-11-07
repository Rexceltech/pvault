//! Zero-Allocation `.rodata` Named Motif Catalog (`@<motif>`, `INV-NAMED-MOTIF-CATALOG`).
//!
//! Provides $O(1)$ / $O(\log N)$ lookup and substring/fuzzy search across:
//! - [`CURATED_MOTIFS`]: `92` curated biological, construct-liability, protease-cleavage,
//!   trafficking, `SLiM`, and 3Di structural motifs across 7 domain categories.
//! - [`PROSITE_MOTIFS`]: all `1,304` `<= 64`-position official `ExPASy` `prosite.dat` `TYPE=PATTERN`
//!   motifs, addressable by `@PSxxxxx` accession or `@<PROSITE_ID>`.

use super::catalog_data::{CURATED_MOTIFS, PROSITE_BY_ID_INDEX, PROSITE_MOTIFS};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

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
