//! Declarative `QueryStatement` Frontend Grammar (`FROM ... [UNION ...] [WHERE ...] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION ...] [SELECT ...]`).

use crate::dsl::ast::{
    FilterBiophysicsMode, FilterDescriptionPolicy, FilterExpr, FilterFloatPrecision,
    FilterRecordProjection, FilterSortChain, FilterSortOrder, MAX_SORT_CHAIN_KEYS,
};

use super::lexer::{SpannedToken, Token, tokenize};
use super::parse_expr_from_cursor;

/// Target universe of a [`QueryStatement`] `FROM` clause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryFromTarget {
    /// `.p3d` structural chain universe (`FROM structures` or `FROM p3d`).
    Structures,
    /// One or more `.pvault` sequence vaults (`FROM sprot`, `FROM sprot UNION pfam_a`, `FROM all`).
    Vaults(Vec<String>),
}

/// Closed 54-variant projectable `SELECT` column ADT (`Option<SelectColumn>` is 1 byte via niche
/// optimization, `INV-QUERY-STMT-GRAMMAR-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SelectColumn {
    // Shared vault + structure columns
    Accession = 1,
    Description = 2,
    TaxId = 3,
    Len = 4,
    CanonicalSpan = 5,
    Sequence = 6,
    Biophysics = 7,
    // 19 1D biophysical scalars (shared across vault & structure records)
    Pi = 8,
    Charge = 9,
    Gravy = 10,
    Cys = 11,
    CysPct = 12,
    AromaticPct = 13,
    TrpTyr = 14,
    SeqEntropy = 15,
    Mw = 16,
    AliphaticIndex = 17,
    Pro = 18,
    ProPct = 19,
    A280 = 20,
    Fcr = 21,
    MaxHydro19 = 22,
    TmHelices = 23,
    HasSignalPeptide = 24,
    CoiledCoils = 25,
    LongestIdr = 26,
    // Vault-only identity & cluster columns
    Vault = 27,
    SeqId = 28,
    ClusterId = 29,
    ClusterSize = 30,
    IsCentroid = 31,
    FamilyId = 32,
    Family = 33,
    PctId = 34,
    Cov = 35,
    Has3d = 36,
    HasIntactNTerm = 37,
    HasIntactCTerm = 38,
    // Structure-chain-only (.p3d) columns
    ChainId = 39,
    SecondaryAccession = 40,
    Conformations = 41,
    Plddt = 42,
    MinPlddt = 43,
    BFactor = 44,
    MaxBFactor = 45,
    Resolution = 46,
    HelixPct = 47,
    SheetPct = 48,
    CoilPct = 49,
    Source = 50,
    License = 51,
    Cofactor = 52,
    HingeResidues = 53,
    HingeRmsd = 54,
}

const _: () = assert!(core::mem::size_of::<Option<SelectColumn>>() == 1);

impl SelectColumn {
    /// Parses a case-insensitive canonical `SELECT` column name or DTO field name.
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "accession" => Some(Self::Accession),
            "description" | "header" => Some(Self::Description),
            "tax_id" => Some(Self::TaxId),
            "len" | "seq_len" | "span_len" => Some(Self::Len),
            "canonical_span" => Some(Self::CanonicalSpan),
            "sequence" | "seq" => Some(Self::Sequence),
            "biophysics" => Some(Self::Biophysics),
            "pi" => Some(Self::Pi),
            "charge" | "net_charge_ph74" => Some(Self::Charge),
            "gravy" => Some(Self::Gravy),
            "cys" | "cys_count" => Some(Self::Cys),
            "cys_pct" => Some(Self::CysPct),
            "aromatic_pct" => Some(Self::AromaticPct),
            "trp_tyr" | "trp_tyr_count" => Some(Self::TrpTyr),
            "seq_entropy" => Some(Self::SeqEntropy),
            "mw" | "mw_da" => Some(Self::Mw),
            "aliphatic_index" => Some(Self::AliphaticIndex),
            "pro" | "pro_count" => Some(Self::Pro),
            "pro_pct" => Some(Self::ProPct),
            "a280" => Some(Self::A280),
            "fcr" => Some(Self::Fcr),
            "max_hydro_19" => Some(Self::MaxHydro19),
            "tm_helices" => Some(Self::TmHelices),
            "has_signal_peptide" => Some(Self::HasSignalPeptide),
            "coiled_coils" => Some(Self::CoiledCoils),
            "longest_idr" => Some(Self::LongestIdr),
            "vault" => Some(Self::Vault),
            "seq_id" => Some(Self::SeqId),
            "cluster_id" => Some(Self::ClusterId),
            "cluster_size" => Some(Self::ClusterSize),
            "is_centroid" => Some(Self::IsCentroid),
            "family_id" => Some(Self::FamilyId),
            "family" | "family_name" => Some(Self::Family),
            "pct_id" | "pct_id_to_centroid" => Some(Self::PctId),
            "cov" | "cov_to_centroid" => Some(Self::Cov),
            "has_3d" => Some(Self::Has3d),
            "has_intact_n_term" => Some(Self::HasIntactNTerm),
            "has_intact_c_term" => Some(Self::HasIntactCTerm),
            "chain_id" => Some(Self::ChainId),
            "secondary_accession" => Some(Self::SecondaryAccession),
            "conformations" | "conf_count" => Some(Self::Conformations),
            "plddt" | "mean_plddt" => Some(Self::Plddt),
            "min_plddt" => Some(Self::MinPlddt),
            "b_factor" | "mean_b_factor" => Some(Self::BFactor),
            "max_b_factor" => Some(Self::MaxBFactor),
            "resolution" | "resolution_angstroms" => Some(Self::Resolution),
            "helix_pct" => Some(Self::HelixPct),
            "sheet_pct" => Some(Self::SheetPct),
            "coil_pct" => Some(Self::CoilPct),
            "source" => Some(Self::Source),
            "license" => Some(Self::License),
            "cofactor" | "cofactors" => Some(Self::Cofactor),
            "hinge_residues" => Some(Self::HingeResidues),
            "hinge_rmsd" => Some(Self::HingeRmsd),
            _ => None,
        }
    }

    /// Returns the canonical output key string for projected JSON/TSV rows.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accession => "accession",
            Self::Description => "description",
            Self::TaxId => "tax_id",
            Self::Len => "len",
            Self::CanonicalSpan => "canonical_span",
            Self::Sequence => "sequence",
            Self::Biophysics => "biophysics",
            Self::Pi => "pi",
            Self::Charge => "charge",
            Self::Gravy => "gravy",
            Self::Cys => "cys",
            Self::CysPct => "cys_pct",
            Self::AromaticPct => "aromatic_pct",
            Self::TrpTyr => "trp_tyr",
            Self::SeqEntropy => "seq_entropy",
            Self::Mw => "mw",
            Self::AliphaticIndex => "aliphatic_index",
            Self::Pro => "pro",
            Self::ProPct => "pro_pct",
            Self::A280 => "a280",
            Self::Fcr => "fcr",
            Self::MaxHydro19 => "max_hydro_19",
            Self::TmHelices => "tm_helices",
            Self::HasSignalPeptide => "has_signal_peptide",
            Self::CoiledCoils => "coiled_coils",
            Self::LongestIdr => "longest_idr",
            Self::Vault => "vault",
            Self::SeqId => "seq_id",
            Self::ClusterId => "cluster_id",
            Self::ClusterSize => "cluster_size",
            Self::IsCentroid => "is_centroid",
            Self::FamilyId => "family_id",
            Self::Family => "family",
            Self::PctId => "pct_id",
            Self::Cov => "cov",
            Self::Has3d => "has_3d",
            Self::HasIntactNTerm => "has_intact_n_term",
            Self::HasIntactCTerm => "has_intact_c_term",
            Self::ChainId => "chain_id",
            Self::SecondaryAccession => "secondary_accession",
            Self::Conformations => "conformations",
            Self::Plddt => "plddt",
            Self::MinPlddt => "min_plddt",
            Self::BFactor => "b_factor",
            Self::MaxBFactor => "max_b_factor",
            Self::Resolution => "resolution",
            Self::HelixPct => "helix_pct",
            Self::SheetPct => "sheet_pct",
            Self::CoilPct => "coil_pct",
            Self::Source => "source",
            Self::License => "license",
            Self::Cofactor => "cofactor",
            Self::HingeResidues => "hinge_residues",
            Self::HingeRmsd => "hinge_rmsd",
        }
    }

    /// Returns `true` iff this column is valid for `target`.
    #[inline]
    #[must_use]
    pub const fn is_supported_for(self, target: &QueryFromTarget) -> bool {
        match target {
            QueryFromTarget::Vaults(_) => !matches!(
                self,
                Self::ChainId
                    | Self::SecondaryAccession
                    | Self::Conformations
                    | Self::Plddt
                    | Self::MinPlddt
                    | Self::BFactor
                    | Self::MaxBFactor
                    | Self::Resolution
                    | Self::HelixPct
                    | Self::SheetPct
                    | Self::CoilPct
                    | Self::Source
                    | Self::License
                    | Self::Cofactor
                    | Self::HingeResidues
                    | Self::HingeRmsd
            ),
            QueryFromTarget::Structures => !matches!(
                self,
                Self::Vault
                    | Self::SeqId
                    | Self::ClusterId
                    | Self::ClusterSize
                    | Self::IsCentroid
                    | Self::FamilyId
                    | Self::Family
                    | Self::PctId
                    | Self::Cov
                    | Self::Has3d
                    | Self::HasIntactNTerm
                    | Self::HasIntactCTerm
            ),
        }
    }

    /// Returns `true` iff projecting this column requires hydrating `BiophysicsSummaryDto`.
    #[inline]
    #[must_use]
    pub const fn requires_biophysics(self) -> bool {
        matches!(
            self,
            Self::Biophysics
                | Self::Pi
                | Self::Charge
                | Self::Gravy
                | Self::Cys
                | Self::CysPct
                | Self::AromaticPct
                | Self::TrpTyr
                | Self::SeqEntropy
                | Self::Mw
                | Self::AliphaticIndex
                | Self::Pro
                | Self::ProPct
                | Self::A280
                | Self::Fcr
                | Self::MaxHydro19
                | Self::TmHelices
                | Self::HasSignalPeptide
                | Self::CoiledCoils
                | Self::LongestIdr
        )
    }

    /// Returns `true` iff projecting this column requires `.pvpack` / `.p3d` header description hydration.
    #[inline]
    #[must_use]
    pub const fn requires_description(self) -> bool {
        matches!(self, Self::Description)
    }

    /// Returns `true` iff projecting this column requires residue sequence hydration.
    #[inline]
    #[must_use]
    pub const fn is_sequence(self) -> bool {
        matches!(self, Self::Sequence)
    }
}

/// Column selection specification of a [`QueryStatement`] `SELECT` clause.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum QuerySelectSpec {
    /// Wildcard or omitted `SELECT`: return standard full record projection.
    #[default]
    All,
    /// Explicit validated column projection list (`SELECT accession, len, gravy`).
    Columns(Vec<SelectColumn>),
}

impl QuerySelectSpec {
    /// Returns the canonical wire column names when an explicit `SELECT` column list was specified.
    #[must_use]
    pub fn column_names(&self) -> Option<Vec<String>> {
        match self {
            Self::All => None,
            Self::Columns(cols) => Some(cols.iter().map(|c| c.as_str().to_owned()).collect()),
        }
    }

    /// Returns `true` iff any selected column requires `BiophysicsSummaryDto` hydration.
    #[must_use]
    pub fn needs_biophysics(&self) -> bool {
        match self {
            Self::All => true,
            Self::Columns(cols) => cols.iter().copied().any(SelectColumn::requires_biophysics),
        }
    }

    /// Returns `true` iff any selected column requires `description` hydration.
    #[must_use]
    pub fn needs_description(&self) -> bool {
        match self {
            Self::All => true,
            Self::Columns(cols) => cols.iter().copied().any(SelectColumn::requires_description),
        }
    }

    /// Returns `true` iff `sequence` was explicitly selected.
    #[must_use]
    pub fn needs_sequence(&self) -> bool {
        match self {
            Self::All => false,
            Self::Columns(cols) => cols.iter().copied().any(SelectColumn::is_sequence),
        }
    }

    /// Returns `true` iff `hinge_residues` was explicitly selected (`QuerySelectSpec::All` leaves
    /// hinge hydration demand-gated to avoid cold `.p3d.pack` reads).
    #[must_use]
    pub fn needs_hinge_residues(&self) -> bool {
        match self {
            Self::All => false,
            Self::Columns(cols) => cols.contains(&SelectColumn::HingeResidues),
        }
    }

    /// Returns `true` iff `hinge_rmsd` was explicitly selected (`QuerySelectSpec::All` leaves
    /// cold `.p3d.pack` rANS + `NeRF` hinge reconstruction demand-gated).
    #[must_use]
    pub fn needs_hinge_rmsd(&self) -> bool {
        match self {
            Self::All => false,
            Self::Columns(cols) => cols.contains(&SelectColumn::HingeRmsd),
        }
    }
}

/// Parsed declarative query statement lowered cleanly to [`FilterExpr`], [`FilterSortChain`],
/// pagination bounds, [`FilterFloatPrecision`], and [`FilterRecordProjection`].
#[derive(Clone, Debug, PartialEq)]
pub struct QueryStatement {
    pub from: QueryFromTarget,
    pub where_expr: FilterExpr,
    pub order_by: Option<FilterSortChain>,
    pub limit: Option<u16>,
    pub offset: Option<u64>,
    pub float_precision: Option<FilterFloatPrecision>,
    pub select: QuerySelectSpec,
    pub projection: FilterRecordProjection,
}

impl QueryStatement {
    /// Parses a declarative query statement:
    /// `FROM <target> [UNION <target> ...] [WHERE <filter_expr>] [ORDER BY <sort_chain>] [LIMIT <u16>] [OFFSET <u64>] [PRECISION <QUANTIZED|EXACT>] [SELECT <field_list>]`
    /// (also accepting leading `SELECT <field_list> FROM ...` and optional trailing `;`).
    pub fn parse(input: &str) -> anyhow::Result<Self> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Empty query statement (expected 'FROM <target> ...')");
        }
        let tokens = tokenize(trimmed)?;
        let mut cursor = StmtCursor::new(&tokens);

        let mut select_opt: Option<(QuerySelectSpec, usize)> = None;
        if let Some(sel_off) = cursor.consume_kw("SELECT") {
            select_opt = Some((cursor.parse_select_clause()?, sel_off));
        }

        let Some(from_off) = cursor.consume_kw("FROM") else {
            let found = cursor
                .peek()
                .map_or_else(|| "end of input".to_owned(), |t| format!("{:?}", t.tok));
            anyhow::bail!("Expected 'FROM <target>' clause in query statement, found {found}");
        };
        let from = cursor.parse_from_clause(from_off)?;

        let mut clauses = ParsedClauses {
            select: select_opt,
            ..ParsedClauses::default()
        };
        cursor.parse_trailing_clauses(&mut clauses)?;

        let select = clauses
            .select
            .map_or(QuerySelectSpec::All, |(spec, _)| spec);
        validate_select_for_target(&select, &from)?;
        let projection = lower_select_to_projection(&select);
        Ok(Self {
            from,
            where_expr: clauses.where_expr.unwrap_or(FilterExpr::All),
            order_by: clauses.order_by,
            limit: clauses.limit,
            offset: clauses.offset,
            float_precision: clauses.precision,
            select,
            projection,
        })
    }
}

#[derive(Default)]
struct ParsedClauses {
    where_expr: Option<FilterExpr>,
    order_by: Option<FilterSortChain>,
    limit: Option<u16>,
    offset: Option<u64>,
    precision: Option<FilterFloatPrecision>,
    select: Option<(QuerySelectSpec, usize)>,
}

struct StmtCursor<'a> {
    tokens: &'a [SpannedToken<'a>],
    idx: usize,
}

impl<'a> StmtCursor<'a> {
    const fn new(tokens: &'a [SpannedToken<'a>]) -> Self {
        Self { tokens, idx: 0 }
    }

    #[inline]
    fn peek(&self) -> Option<&'a SpannedToken<'a>> {
        self.tokens.get(self.idx)
    }

    #[inline]
    fn next(&mut self) -> Option<&'a SpannedToken<'a>> {
        let tok = self.tokens.get(self.idx)?;
        self.idx += 1;
        Some(tok)
    }

    fn peek_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(SpannedToken { tok: Token::Ident(s), .. }) if s.eq_ignore_ascii_case(kw))
    }

    fn consume_kw(&mut self, kw: &str) -> Option<usize> {
        if self.peek_kw(kw) {
            self.next().map(|t| t.offset)
        } else {
            None
        }
    }

    fn is_clause_boundary_at(&self, idx: usize) -> bool {
        let Some(sp) = self.tokens.get(idx) else {
            return true;
        };
        match &sp.tok {
            Token::Semicolon => true,
            Token::Ident(s)
                if s.eq_ignore_ascii_case("FROM")
                    || s.eq_ignore_ascii_case("WHERE")
                    || s.eq_ignore_ascii_case("LIMIT")
                    || s.eq_ignore_ascii_case("OFFSET")
                    || s.eq_ignore_ascii_case("PRECISION")
                    || s.eq_ignore_ascii_case("SELECT") =>
            {
                true
            }
            Token::Ident(s) if s.eq_ignore_ascii_case("ORDER") => matches!(
                self.tokens.get(idx + 1).map(|t| &t.tok),
                Some(Token::Ident(by)) if by.eq_ignore_ascii_case("BY")
            ),
            _ => false,
        }
    }

    fn parse_trailing_clauses(&mut self, out: &mut ParsedClauses) -> anyhow::Result<()> {
        while let Some(sp) = self.peek() {
            let sp_offset = sp.offset;
            if matches!(sp.tok, Token::Semicolon) {
                self.next();
                if let Some(rem) = self.peek() {
                    anyhow::bail!(
                        "Unexpected trailing token {:?} after ';' at byte offset {}",
                        rem.tok,
                        rem.offset
                    );
                }
                break;
            }
            if self.consume_kw("WHERE").is_some() {
                if out.where_expr.is_some() {
                    anyhow::bail!("Duplicate 'WHERE' clause at byte offset {sp_offset}");
                }
                out.where_expr = Some(self.parse_where_clause()?);
            } else if self.consume_kw("ORDER").is_some() {
                if out.order_by.is_some() {
                    anyhow::bail!("Duplicate 'ORDER BY' clause at byte offset {sp_offset}");
                }
                if self.consume_kw("BY").is_none() {
                    anyhow::bail!("Expected 'BY' after 'ORDER' at byte offset {sp_offset}");
                }
                out.order_by = Some(self.parse_order_by_clause(sp_offset)?);
            } else if self.consume_kw("LIMIT").is_some() {
                if out.limit.is_some() {
                    anyhow::bail!("Duplicate 'LIMIT' clause at byte offset {sp_offset}");
                }
                out.limit = Some(self.parse_limit_clause(sp_offset)?);
            } else if self.consume_kw("OFFSET").is_some() {
                if out.offset.is_some() {
                    anyhow::bail!("Duplicate 'OFFSET' clause at byte offset {sp_offset}");
                }
                out.offset = Some(self.parse_offset_clause(sp_offset)?);
            } else if self.consume_kw("PRECISION").is_some() {
                if out.precision.is_some() {
                    anyhow::bail!("Duplicate 'PRECISION' clause at byte offset {sp_offset}");
                }
                out.precision = Some(self.parse_precision_clause(sp_offset)?);
            } else if self.consume_kw("SELECT").is_some() {
                if out.select.is_some() {
                    anyhow::bail!("Duplicate 'SELECT' clause at byte offset {sp_offset}");
                }
                out.select = Some((self.parse_select_clause()?, sp_offset));
            } else {
                anyhow::bail!(
                    "Unexpected token {:?} at byte offset {sp_offset} in query statement (expected WHERE, ORDER BY, LIMIT, OFFSET, PRECISION, or SELECT)",
                    sp.tok,
                );
            }
        }
        Ok(())
    }

    fn parse_target_name(&mut self, ctx_offset: usize) -> anyhow::Result<String> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!("Expected vault or 'structures' target after byte offset {ctx_offset}")
        })?;
        let raw = match &sp.tok {
            Token::Ident(s) => *s,
            Token::Quoted(s) => s.as_ref(),
            other => anyhow::bail!(
                "Expected vault or 'structures' target name at byte offset {}, found {other:?}",
                sp.offset
            ),
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!(
                "Empty target name in FROM clause at byte offset {}",
                sp.offset
            );
        }
        Ok(trimmed.to_owned())
    }

    fn parse_from_clause(&mut self, from_off: usize) -> anyhow::Result<QueryFromTarget> {
        let first = self.parse_target_name(from_off)?;
        let is_structures = is_structures_target(&first);
        let mut targets = vec![first];

        loop {
            if let Some(SpannedToken {
                tok: Token::Comma,
                offset,
            }) = self.peek()
            {
                anyhow::bail!(
                    "Comma-separated FROM joins (',') at byte offset {offset} are not supported; use 'FROM a UNION b' to combine vaults, 'chain(...)' to join .p3d structures, or 'clusters_of(...)' for cluster-level joins"
                );
            }
            let Some(union_off) = self.consume_kw("UNION") else {
                break;
            };
            let next_target = self.parse_target_name(union_off)?;
            let next_is_structures = is_structures_target(&next_target);
            if is_structures != next_is_structures {
                anyhow::bail!(
                    "Cannot UNION '.p3d' structures with '.pvault' targets at byte offset {union_off}; query 'FROM structures WHERE protein(...)' or 'FROM <vault> WHERE chain(...)'"
                );
            }
            if !targets
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&next_target))
            {
                targets.push(next_target);
            }
        }

        if is_structures {
            Ok(QueryFromTarget::Structures)
        } else {
            Ok(QueryFromTarget::Vaults(targets))
        }
    }

    fn parse_where_clause(&mut self) -> anyhow::Result<FilterExpr> {
        if self.is_clause_boundary_at(self.idx) {
            anyhow::bail!("Empty 'WHERE' clause in query statement");
        }
        parse_expr_from_cursor(self.tokens, &mut self.idx)
    }

    fn parse_precision_clause(&mut self, prec_off: usize) -> anyhow::Result<FilterFloatPrecision> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected 'QUANTIZED' or 'EXACT' after 'PRECISION' at byte offset {prec_off}"
            )
        })?;
        let raw = match &sp.tok {
            Token::Ident(s) => *s,
            Token::Quoted(s) => s.as_ref(),
            other => anyhow::bail!(
                "Expected 'QUANTIZED' or 'EXACT' for PRECISION at byte offset {}, found {other:?}",
                sp.offset
            ),
        };
        FilterFloatPrecision::parse_str(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid PRECISION value '{raw}' at byte offset {} (expected 'QUANTIZED' or 'EXACT')",
                sp.offset
            )
        })
    }

    fn parse_order_by_clause(&mut self, order_off: usize) -> anyhow::Result<FilterSortChain> {
        let mut keys = Vec::with_capacity(MAX_SORT_CHAIN_KEYS);
        loop {
            if keys.len() >= MAX_SORT_CHAIN_KEYS {
                anyhow::bail!(
                    "ORDER BY clause exceeds maximum of {MAX_SORT_CHAIN_KEYS} sort keys near byte offset {order_off}"
                );
            }
            let sp = self.next().ok_or_else(|| {
                anyhow::anyhow!("Expected sort key after 'ORDER BY' at byte offset {order_off}")
            })?;
            let Token::Ident(field_tok) = sp.tok else {
                anyhow::bail!(
                    "Expected sort column identifier in ORDER BY at byte offset {}, found {:?}",
                    sp.offset,
                    sp.tok
                );
            };
            let dir_opt = if self.consume_kw("ASC").is_some() {
                Some("asc")
            } else if self.consume_kw("DESC").is_some() {
                Some("desc")
            } else {
                None
            };
            let order = resolve_order_by_key(field_tok, dir_opt, sp.offset)?;
            if keys
                .iter()
                .any(|k: &FilterSortOrder| k.metric_family_id() == order.metric_family_id())
            {
                anyhow::bail!(
                    "Duplicate sort metric family '{}' in ORDER BY at byte offset {}",
                    order.as_str(),
                    sp.offset
                );
            }
            keys.push(order);

            if matches!(self.peek().map(|t| &t.tok), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        let wire: String = keys
            .iter()
            .map(|k| k.as_str())
            .collect::<Vec<_>>()
            .join(",");
        FilterSortChain::parse_str(&wire)
            .ok_or_else(|| anyhow::anyhow!("Failed to assemble ORDER BY sort chain '{wire}'"))
    }

    fn parse_limit_clause(&mut self, limit_off: usize) -> anyhow::Result<u16> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected non-negative integer after 'LIMIT' at byte offset {limit_off}"
            )
        })?;
        let Token::Number(raw) = sp.tok else {
            anyhow::bail!(
                "Expected unsigned integer for LIMIT at byte offset {}, found {:?}",
                sp.offset,
                sp.tok
            );
        };
        raw.parse::<u16>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid LIMIT value '{raw}' at byte offset {} (expected integer 0..=65535)",
                sp.offset
            )
        })
    }

    fn parse_offset_clause(&mut self, offset_off: usize) -> anyhow::Result<u64> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Expected non-negative integer after 'OFFSET' at byte offset {offset_off}"
            )
        })?;
        let Token::Number(raw) = sp.tok else {
            anyhow::bail!(
                "Expected unsigned integer for OFFSET at byte offset {}, found {:?}",
                sp.offset,
                sp.tok
            );
        };
        raw.parse::<u64>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid OFFSET value '{raw}' at byte offset {} (expected non-negative 64-bit integer)",
                sp.offset
            )
        })
    }

    fn parse_select_clause(&mut self) -> anyhow::Result<QuerySelectSpec> {
        if let Some(SpannedToken {
            tok: Token::Ident("*"),
            ..
        }) = self.peek()
        {
            self.next();
            return Ok(QuerySelectSpec::All);
        }
        let mut cols = Vec::new();
        loop {
            let sp = self
                .next()
                .ok_or_else(|| anyhow::anyhow!("Expected column name or '*' in SELECT clause"))?;
            let Token::Ident(raw) = sp.tok else {
                anyhow::bail!(
                    "Expected column identifier in SELECT clause at byte offset {}, found {:?}",
                    sp.offset,
                    sp.tok
                );
            };
            let Some(col) = SelectColumn::parse_str(raw) else {
                anyhow::bail!(
                    "Unknown or non-projectable SELECT column '{raw}' at byte offset {} (expected a record/biophysics/structure column such as 'accession', 'description', 'len', 'gravy', 'plddt', 'vault', 'canonical_span', 'sequence', or 'biophysics')",
                    sp.offset
                );
            };
            if !cols.contains(&col) {
                cols.push(col);
            }
            if matches!(self.peek().map(|t| &t.tok), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        if cols.is_empty() {
            anyhow::bail!("Empty SELECT column list");
        }
        Ok(QuerySelectSpec::Columns(cols))
    }
}

fn validate_select_for_target(
    select: &QuerySelectSpec,
    target: &QueryFromTarget,
) -> anyhow::Result<()> {
    let QuerySelectSpec::Columns(cols) = select else {
        return Ok(());
    };
    let target_label = match target {
        QueryFromTarget::Structures => "FROM structures",
        QueryFromTarget::Vaults(_) => "FROM <vault>",
    };
    for &col in cols {
        if !col.is_supported_for(target) {
            anyhow::bail!(
                "SELECT column '{}' is not available for {target_label} queries",
                col.as_str()
            );
        }
    }
    Ok(())
}

#[inline]
fn is_structures_target(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("structures")
        || raw.eq_ignore_ascii_case("p3d")
        || raw.eq_ignore_ascii_case("structures.p3d")
}

fn resolve_order_by_key(
    field_tok: &str,
    dir_opt: Option<&str>,
    offset: usize,
) -> anyhow::Result<FilterSortOrder> {
    if let Some(dir) = dir_opt {
        let combined = format!("{}_{dir}", field_tok.to_ascii_lowercase());
        return FilterSortOrder::parse_str(&combined).ok_or_else(|| {
            anyhow::anyhow!(
                "Unsupported ORDER BY sort key '{field_tok} {}' at byte offset {offset}",
                dir.to_ascii_uppercase()
            )
        });
    }
    if let Some(order) = FilterSortOrder::parse_str(field_tok) {
        return Ok(order);
    }
    let lower = field_tok.to_ascii_lowercase();
    if let Some(order) = FilterSortOrder::parse_str(&format!("{lower}_asc"))
        .or_else(|| FilterSortOrder::parse_str(&format!("{lower}_desc")))
    {
        return Ok(order);
    }
    anyhow::bail!("Unknown ORDER BY sort key '{field_tok}' at byte offset {offset}")
}

fn lower_select_to_projection(select: &QuerySelectSpec) -> FilterRecordProjection {
    match select {
        QuerySelectSpec::All => FilterRecordProjection::FULL,
        QuerySelectSpec::Columns(_) => FilterRecordProjection::new(
            if select.needs_description() {
                FilterDescriptionPolicy::IncludeDescription
            } else {
                FilterDescriptionPolicy::SkipDescription
            },
            // Decoupled from `SELECT sequence` (`INV-DSL-FLOAT-PRECISION-1`): sequence hydration
            // runs independently via `QuerySelectSpec::needs_sequence()` so `Quantized` mode
            // preserves 100% `WHERE`/`ORDER BY`/DTO parity whether or not `sequence` is selected.
            FilterBiophysicsMode::SoaQuantizedFast,
        ),
    }
}
