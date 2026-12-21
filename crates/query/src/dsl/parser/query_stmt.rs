//! Declarative `QueryStatement` Frontend Grammar (`FROM ... [UNION ...] [WHERE ...] [GROUP BY cluster] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [PRECISION ...] [SELECT ...]`).

use crate::dsl::ast::{
    FilterBiophysicsMode, FilterClusterSortOrder, FilterDescriptionPolicy, FilterExpr,
    FilterFloatPrecision, FilterRecordProjection, FilterSortChain, FilterSortOrder,
    MAX_SORT_CHAIN_KEYS,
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

/// Niche-optimized grouping clause for [`QueryStatement`] (`Option<QueryGroupBy>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QueryGroupBy {
    /// Group matched sequences by cluster (`GROUP BY cluster`).
    Cluster = 1,
}

const _: () = assert!(core::mem::size_of::<Option<QueryGroupBy>>() == 1);

/// Illegal-state-unrepresentable `ORDER BY` payload partitioned by `GROUP BY` mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QueryOrderBy {
    /// Ungrouped sequence/structure sort chain (valid exclusively when `group_by.is_none()`).
    Sequences(FilterSortChain),
    /// Cluster-grouped single-key sort order (valid exclusively when `group_by == Some(QueryGroupBy::Cluster)`).
    Clusters(FilterClusterSortOrder),
}

impl QueryOrderBy {
    /// Returns the sequence [`FilterSortChain`] when ungrouped.
    #[inline]
    #[must_use]
    pub const fn as_sequence_sort_chain(self) -> Option<FilterSortChain> {
        match self {
            Self::Sequences(chain) => Some(chain),
            Self::Clusters(_) => None,
        }
    }

    /// Returns the [`FilterClusterSortOrder`] when grouped by cluster.
    #[inline]
    #[must_use]
    pub const fn as_cluster_sort(self) -> Option<FilterClusterSortOrder> {
        match self {
            Self::Clusters(sort) => Some(sort),
            Self::Sequences(_) => None,
        }
    }

    /// Formats the active sort specification as its canonical wire string.
    #[inline]
    #[must_use]
    pub fn format_wire(self) -> String {
        match self {
            Self::Sequences(chain) => chain.format_wire(),
            Self::Clusters(sort) => sort.as_str().to_owned(),
        }
    }
}

/// Closed 60-variant projectable `SELECT` column ADT (`Option<SelectColumn>` is 1 byte via niche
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
    // Cluster-aggregate-only (`GROUP BY cluster`) columns
    CentroidSeqId = 55,
    CentroidAccession = 56,
    CentroidDescription = 57,
    CentroidLen = 58,
    MemberCount = 59,
    MatchedMemberCount = 60,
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
            "a280_01pct" => Some(Self::A280),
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
            "centroid_seq_id" => Some(Self::CentroidSeqId),
            "centroid_accession" => Some(Self::CentroidAccession),
            "centroid_description" => Some(Self::CentroidDescription),
            "centroid_len" => Some(Self::CentroidLen),
            "member_count" | "members" => Some(Self::MemberCount),
            "matched_member_count" | "matched_members" => Some(Self::MatchedMemberCount),
            _ => None,
        }
    }

    /// Maps projection columns shared with `WHERE` predicates to their canonical
    /// [`crate::dsl::ast::CanonicalFilterField`] (`None` for projection-only columns).
    #[inline]
    #[must_use]
    pub const fn canonical_filter_field(self) -> Option<crate::dsl::ast::CanonicalFilterField> {
        use crate::dsl::ast::CanonicalFilterField as F;
        Some(match self {
            Self::Accession => F::Accession,
            Self::Description => F::Description,
            Self::TaxId => F::TaxId,
            Self::Len => F::Len,
            Self::Pi => F::Pi,
            Self::Charge => F::Charge,
            Self::Gravy => F::Gravy,
            Self::Cys => F::Cys,
            Self::CysPct => F::CysPct,
            Self::AromaticPct => F::AromaticPct,
            Self::TrpTyr => F::TrpTyr,
            Self::SeqEntropy => F::SeqEntropy,
            Self::Mw => F::Mw,
            Self::AliphaticIndex => F::AliphaticIndex,
            Self::Pro => F::Pro,
            Self::ProPct => F::ProPct,
            Self::A280 => F::A280,
            Self::Fcr => F::Fcr,
            Self::MaxHydro19 => F::MaxHydro19,
            Self::TmHelices => F::TmHelices,
            Self::HasSignalPeptide => F::HasSignalPeptide,
            Self::CoiledCoils => F::CoiledCoils,
            Self::LongestIdr => F::LongestIdr,
            Self::SeqId => F::SeqId,
            Self::ClusterId => F::ClusterId,
            Self::ClusterSize => F::ClusterSize,
            Self::IsCentroid => F::IsCentroid,
            Self::FamilyId => F::FamilyId,
            Self::Family => F::Family,
            Self::PctId => F::PctId,
            Self::Cov => F::Cov,
            Self::Has3d => F::Has3d,
            Self::HasIntactNTerm => F::HasIntactNTerm,
            Self::HasIntactCTerm => F::HasIntactCTerm,
            Self::Conformations => F::Conformations,
            Self::Plddt => F::Plddt,
            Self::MinPlddt => F::MinPlddt,
            Self::BFactor => F::BFactor,
            Self::MaxBFactor => F::MaxBFactor,
            Self::Resolution => F::Resolution,
            Self::HelixPct => F::HelixPct,
            Self::SheetPct => F::SheetPct,
            Self::CoilPct => F::CoilPct,
            Self::Source => F::Source,
            Self::License => F::License,
            Self::Cofactor => F::Cofactor,
            Self::HingeResidues => F::HingeResidues,
            Self::HingeRmsd => F::HingeRmsd,
            Self::CentroidLen => F::CentroidLen,
            Self::CanonicalSpan
            | Self::Sequence
            | Self::Biophysics
            | Self::Vault
            | Self::ChainId
            | Self::SecondaryAccession
            | Self::CentroidSeqId
            | Self::CentroidAccession
            | Self::CentroidDescription
            | Self::MemberCount
            | Self::MatchedMemberCount => return None,
        })
    }

    /// Returns the canonical output key string for projected JSON/TSV rows.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        if let Some(field) = self.canonical_filter_field() {
            return field.as_str();
        }
        match self {
            Self::CanonicalSpan => "canonical_span",
            Self::Sequence => "sequence",
            Self::Biophysics => "biophysics",
            Self::Vault => "vault",
            Self::ChainId => "chain_id",
            Self::SecondaryAccession => "secondary_accession",
            Self::CentroidSeqId => "centroid_seq_id",
            Self::CentroidAccession => "centroid_accession",
            Self::CentroidDescription => "centroid_description",
            Self::MemberCount => "member_count",
            Self::MatchedMemberCount => "matched_member_count",
            _ => panic!("all other variants map through canonical_filter_field()"),
        }
    }

    /// Returns `true` iff this column is valid for `GROUP BY cluster` queries.
    #[inline]
    #[must_use]
    pub const fn is_supported_for_clusters(self) -> bool {
        matches!(
            self,
            Self::Vault
                | Self::ClusterId
                | Self::FamilyId
                | Self::Family
                | Self::CentroidSeqId
                | Self::CentroidAccession
                | Self::CentroidDescription
                | Self::CentroidLen
                | Self::MemberCount
                | Self::MatchedMemberCount
                | Self::Has3d
        )
    }

    /// Returns `true` iff this column is valid for an ungrouped `target`.
    #[inline]
    #[must_use]
    pub const fn is_supported_for(self, target: &QueryFromTarget) -> bool {
        if matches!(
            self,
            Self::CentroidSeqId
                | Self::CentroidAccession
                | Self::CentroidDescription
                | Self::CentroidLen
                | Self::MemberCount
                | Self::MatchedMemberCount
        ) {
            return false;
        }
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
        matches!(self, Self::Description | Self::CentroidDescription)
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

/// Parsed declarative query statement lowered cleanly to [`FilterExpr`], [`QueryGroupBy`],
/// [`QueryOrderBy`], pagination bounds, [`FilterFloatPrecision`], and [`FilterRecordProjection`].
#[derive(Clone, Debug, PartialEq)]
pub struct QueryStatement {
    pub from: QueryFromTarget,
    pub where_expr: FilterExpr,
    pub group_by: Option<QueryGroupBy>,
    pub order_by: Option<QueryOrderBy>,
    pub limit: Option<u16>,
    pub offset: Option<u64>,
    pub float_precision: Option<FilterFloatPrecision>,
    pub select: QuerySelectSpec,
    pub projection: FilterRecordProjection,
}

impl QueryStatement {
    /// Returns `true` iff this statement groups matched sequences by cluster (`GROUP BY cluster`).
    #[inline]
    #[must_use]
    pub const fn is_grouped_by_cluster(&self) -> bool {
        matches!(self.group_by, Some(QueryGroupBy::Cluster))
    }

    /// Returns the effective ungrouped [`FilterSortChain`] (`SeqIdAsc` when omitted).
    #[inline]
    #[must_use]
    pub fn sequence_sort_chain(&self) -> FilterSortChain {
        self.order_by
            .and_then(QueryOrderBy::as_sequence_sort_chain)
            .unwrap_or_default()
    }

    /// Returns the effective [`FilterClusterSortOrder`] (`ClusterIdAsc` when omitted).
    #[inline]
    #[must_use]
    pub fn cluster_sort_order(&self) -> FilterClusterSortOrder {
        self.order_by
            .and_then(QueryOrderBy::as_cluster_sort)
            .unwrap_or(FilterClusterSortOrder::ClusterIdAsc)
    }

    /// Returns `true` iff the statement uses an ordinal sort suitable for unbounded monotonic
    /// streaming (`SeqIdAsc`/`SeqIdDesc` ungrouped, or `ClusterIdAsc`/`ClusterIdDesc` under `GROUP BY cluster`).
    #[inline]
    #[must_use]
    pub fn is_ordinal_sort(&self) -> bool {
        if self.is_grouped_by_cluster() {
            self.cluster_sort_order().is_ordinal()
        } else {
            let chain = self.sequence_sort_chain();
            chain.len() <= 1
                && matches!(
                    chain.primary(),
                    FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc
                )
        }
    }

    /// Parses a declarative query statement:
    /// `FROM <target> [UNION <target> ...] [WHERE <filter_expr>] [GROUP BY cluster] [ORDER BY <sort_spec>] [LIMIT <u16>] [OFFSET <u64>] [PRECISION <QUANTIZED|EXACT>] [SELECT <field_list>]`
    /// (also accepting leading `SELECT <field_list> FROM ...` and optional trailing `;`).
    pub fn parse(input: &str) -> anyhow::Result<Self> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Empty query statement (expected 'FROM <target> ...')");
        }
        let tokens = tokenize(trimmed)?;
        let mut cursor = StmtCursor::new(&tokens);

        let mut select_opt: Option<(RawSelectSpec<'_>, usize)> = None;
        if let Some(sel_off) = cursor.consume_kw("SELECT") {
            select_opt = Some((cursor.parse_raw_select_clause()?, sel_off));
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

        if matches!(clauses.group_by, Some(QueryGroupBy::Cluster))
            && matches!(from, QueryFromTarget::Structures)
        {
            anyhow::bail!(
                "GROUP BY cluster is only supported on .pvault targets, not FROM structures; use 'FROM <vault> WHERE has_3d = true GROUP BY cluster'"
            );
        }

        let order_by = match clauses.raw_order_by {
            Some((raw_items, order_off)) => Some(resolve_raw_order_by_clause(
                &raw_items,
                order_off,
                &from,
                clauses.group_by,
            )?),
            None => None,
        };

        let select = resolve_select_for_target(clauses.select, &from, clauses.group_by)?;
        let projection = lower_select_to_projection(&select);
        Ok(Self {
            from,
            where_expr: clauses.where_expr.unwrap_or(FilterExpr::All),
            group_by: clauses.group_by,
            order_by,
            limit: clauses.limit,
            offset: clauses.offset,
            float_precision: clauses.precision,
            select,
            projection,
        })
    }
}

#[derive(Copy, Clone, Debug)]
struct RawOrderByItem<'a> {
    field: &'a str,
    dir: Option<&'static str>,
    offset: usize,
}

#[derive(Copy, Clone, Debug)]
struct RawSelectItem<'a> {
    raw: &'a str,
    offset: usize,
}

#[derive(Clone, Debug)]
enum RawSelectSpec<'a> {
    All,
    Columns(Vec<RawSelectItem<'a>>),
}

#[derive(Default)]
struct ParsedClauses<'a> {
    where_expr: Option<FilterExpr>,
    group_by: Option<QueryGroupBy>,
    raw_order_by: Option<(Vec<RawOrderByItem<'a>>, usize)>,
    limit: Option<u16>,
    offset: Option<u64>,
    precision: Option<FilterFloatPrecision>,
    select: Option<(RawSelectSpec<'a>, usize)>,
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
            Token::Ident(s)
                if s.eq_ignore_ascii_case("ORDER") || s.eq_ignore_ascii_case("GROUP") =>
            {
                matches!(
                    self.tokens.get(idx + 1).map(|t| &t.tok),
                    Some(Token::Ident(by)) if by.eq_ignore_ascii_case("BY")
                )
            }
            _ => false,
        }
    }

    fn parse_trailing_clauses(&mut self, out: &mut ParsedClauses<'a>) -> anyhow::Result<()> {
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
            } else if self.consume_kw("GROUP").is_some() {
                if out.group_by.is_some() {
                    anyhow::bail!("Duplicate 'GROUP BY' clause at byte offset {sp_offset}");
                }
                if self.consume_kw("BY").is_none() {
                    anyhow::bail!("Expected 'BY' after 'GROUP' at byte offset {sp_offset}");
                }
                out.group_by = Some(self.parse_group_by_clause(sp_offset)?);
            } else if self.consume_kw("ORDER").is_some() {
                if out.raw_order_by.is_some() {
                    anyhow::bail!("Duplicate 'ORDER BY' clause at byte offset {sp_offset}");
                }
                if self.consume_kw("BY").is_none() {
                    anyhow::bail!("Expected 'BY' after 'ORDER' at byte offset {sp_offset}");
                }
                out.raw_order_by = Some((self.parse_raw_order_by_clause(sp_offset)?, sp_offset));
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
                out.select = Some((self.parse_raw_select_clause()?, sp_offset));
            } else {
                anyhow::bail!(
                    "Unexpected token {:?} at byte offset {sp_offset} in query statement (expected WHERE, GROUP BY, ORDER BY, LIMIT, OFFSET, PRECISION, or SELECT)",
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
            Token::Ident(s) => {
                if is_reserved_vault_keyword(s) {
                    anyhow::bail!(
                        "Reserved keyword '{s}' at byte offset {} cannot be used as an unquoted vault name in FROM clause (quote it as '\"{s}\"' if targeting a literal vault with that name)",
                        sp.offset
                    );
                }
                *s
            }
            Token::Quoted(q) => q.as_str(),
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
            Token::Quoted(q) => q.as_str(),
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

    fn parse_group_by_clause(&mut self, group_off: usize) -> anyhow::Result<QueryGroupBy> {
        let sp = self.next().ok_or_else(|| {
            anyhow::anyhow!("Expected 'cluster' after 'GROUP BY' at byte offset {group_off}")
        })?;
        let Token::Ident(raw) = sp.tok else {
            anyhow::bail!(
                "Unsupported GROUP BY target {:?} at byte offset {}; only 'GROUP BY cluster' is supported",
                sp.tok,
                sp.offset
            );
        };
        if raw.eq_ignore_ascii_case("cluster") || raw.eq_ignore_ascii_case("clusters") {
            Ok(QueryGroupBy::Cluster)
        } else {
            anyhow::bail!(
                "Unsupported GROUP BY target '{raw}' at byte offset {}; only 'GROUP BY cluster' is supported",
                sp.offset
            )
        }
    }

    fn parse_raw_order_by_clause(
        &mut self,
        order_off: usize,
    ) -> anyhow::Result<Vec<RawOrderByItem<'a>>> {
        let mut items = Vec::with_capacity(MAX_SORT_CHAIN_KEYS);
        loop {
            if items.len() >= MAX_SORT_CHAIN_KEYS {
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
            items.push(RawOrderByItem {
                field: field_tok,
                dir: dir_opt,
                offset: sp.offset,
            });
            if matches!(self.peek().map(|t| &t.tok), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        Ok(items)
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
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            anyhow::bail!(
                "Invalid LIMIT value '{raw}' at byte offset {} (expected unsigned integer 0..=65535 without sign prefix)",
                sp.offset
            );
        }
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
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            anyhow::bail!(
                "Invalid OFFSET value '{raw}' at byte offset {} (expected non-negative 64-bit integer without sign prefix)",
                sp.offset
            );
        }
        raw.parse::<u64>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid OFFSET value '{raw}' at byte offset {} (expected non-negative 64-bit integer)",
                sp.offset
            )
        })
    }

    fn parse_raw_select_clause(&mut self) -> anyhow::Result<RawSelectSpec<'a>> {
        if let Some(SpannedToken {
            tok: Token::Ident("*"),
            ..
        }) = self.peek()
        {
            self.next();
            return Ok(RawSelectSpec::All);
        }
        let mut items = Vec::new();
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
            items.push(RawSelectItem {
                raw,
                offset: sp.offset,
            });
            if matches!(self.peek().map(|t| &t.tok), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        if items.is_empty() {
            anyhow::bail!("Empty SELECT column list");
        }
        Ok(RawSelectSpec::Columns(items))
    }
}

const VALID_SELECT_CLUSTER_COLS: &str = "vault, cluster_id, family_id, family, centroid_seq_id, centroid_accession, centroid_description, centroid_len, member_count, matched_member_count, has_3d";
const VALID_SELECT_VAULT_COLS: &str = "accession, description, tax_id, len, canonical_span, sequence, biophysics, vault, seq_id, cluster_id, cluster_size, is_centroid, family_id, family, pct_id, cov, has_3d, has_intact_n_term, has_intact_c_term, and 1D biophysics scalars (pi, charge, gravy, cys, cys_pct, aromatic_pct, trp_tyr, seq_entropy, mw, aliphatic_index, pro, pro_pct, a280_01pct, fcr, max_hydro_19, tm_helices, has_signal_peptide, coiled_coils, longest_idr)";
const VALID_SELECT_STRUCTURE_COLS: &str = "chain_id, accession, secondary_accession, description, tax_id, len, canonical_span, sequence, biophysics, conformations, plddt, min_plddt, b_factor, max_b_factor, resolution, helix_pct, sheet_pct, coil_pct, source, license, cofactor, hinge_residues, hinge_rmsd, and 1D biophysics scalars";

#[inline]
fn filter_only_select_hint(raw: &str) -> &'static str {
    if raw.eq_ignore_ascii_case("gene") {
        " ('gene' is filter-only in WHERE; use SELECT description to inspect GN=... tags)"
    } else if raw.eq_ignore_ascii_case("ec")
        || raw.eq_ignore_ascii_case("location")
        || raw.eq_ignore_ascii_case("arch")
        || raw.eq_ignore_ascii_case("species")
        || raw.eq_ignore_ascii_case("clade")
        || raw.eq_ignore_ascii_case("pe")
        || raw.eq_ignore_ascii_case("reviewed")
        || raw.eq_ignore_ascii_case("tier")
        || raw.eq_ignore_ascii_case("chain_count")
        || raw.eq_ignore_ascii_case("motif")
        || raw.eq_ignore_ascii_case("motif_3di")
        || raw.eq_ignore_ascii_case("triad")
    {
        " (filter-only WHERE field, not stored as a projectable SELECT column)"
    } else {
        ""
    }
}

fn select_target_label_and_valid_cols(
    target: &QueryFromTarget,
    group_by: Option<QueryGroupBy>,
) -> (&'static str, &'static str) {
    if matches!(group_by, Some(QueryGroupBy::Cluster)) {
        ("GROUP BY cluster", VALID_SELECT_CLUSTER_COLS)
    } else {
        match target {
            QueryFromTarget::Structures => ("FROM structures", VALID_SELECT_STRUCTURE_COLS),
            QueryFromTarget::Vaults(_) => ("FROM <vault>", VALID_SELECT_VAULT_COLS),
        }
    }
}

fn resolve_select_for_target(
    raw_select: Option<(RawSelectSpec<'_>, usize)>,
    target: &QueryFromTarget,
    group_by: Option<QueryGroupBy>,
) -> anyhow::Result<QuerySelectSpec> {
    let Some((RawSelectSpec::Columns(items), _)) = raw_select else {
        return Ok(QuerySelectSpec::All);
    };
    let (target_label, valid_cols) = select_target_label_and_valid_cols(target, group_by);
    let mut cols = Vec::with_capacity(items.len());
    for item in items {
        let Some(col) = SelectColumn::parse_str(item.raw) else {
            let hint = filter_only_select_hint(item.raw);
            anyhow::bail!(
                "Unknown or non-projectable SELECT column '{}' at byte offset {} for {target_label} queries{hint}. Valid SELECT columns: {valid_cols}",
                item.raw,
                item.offset
            );
        };
        let supported = if matches!(group_by, Some(QueryGroupBy::Cluster)) {
            col.is_supported_for_clusters()
        } else {
            col.is_supported_for(target)
        };
        if !supported {
            anyhow::bail!(
                "SELECT column '{}' at byte offset {} is not available for {target_label} queries. Valid SELECT columns: {valid_cols}",
                col.as_str(),
                item.offset
            );
        }
        if !cols.contains(&col) {
            cols.push(col);
        }
    }
    Ok(QuerySelectSpec::Columns(cols))
}

#[inline]
fn is_reserved_vault_keyword(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("FROM")
        || raw.eq_ignore_ascii_case("UNION")
        || raw.eq_ignore_ascii_case("WHERE")
        || raw.eq_ignore_ascii_case("GROUP")
        || raw.eq_ignore_ascii_case("BY")
        || raw.eq_ignore_ascii_case("ORDER")
        || raw.eq_ignore_ascii_case("LIMIT")
        || raw.eq_ignore_ascii_case("OFFSET")
        || raw.eq_ignore_ascii_case("SELECT")
        || raw.eq_ignore_ascii_case("PRECISION")
        || raw.eq_ignore_ascii_case("AND")
        || raw.eq_ignore_ascii_case("OR")
        || raw.eq_ignore_ascii_case("NOT")
}

#[inline]
fn is_structures_target(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("structures")
        || raw.eq_ignore_ascii_case("p3d")
        || raw.eq_ignore_ascii_case("structures.p3d")
}

const VALID_CLUSTER_SORTS_HINT: &str = "cluster_id_asc, cluster_id_desc, matched_members_desc, matched_members_asc, members_desc, members_asc, centroid_len_desc, centroid_len_asc";
const VALID_STRUCTURE_SORTS_HINT: &str = "plddt_desc/asc, resolution_asc/desc, hinge_rmsd_desc/asc, helix_pct_desc/asc, sheet_pct_desc/asc, len_asc/desc, or 1D biophysical sort keys (gravy, pi, charge, mw, etc.)";

fn resolve_raw_order_by_clause(
    items: &[RawOrderByItem<'_>],
    order_off: usize,
    from: &QueryFromTarget,
    group_by: Option<QueryGroupBy>,
) -> anyhow::Result<QueryOrderBy> {
    if matches!(group_by, Some(QueryGroupBy::Cluster)) {
        if items.len() > 1 {
            anyhow::bail!(
                "GROUP BY cluster supports only a single ORDER BY key near byte offset {order_off} (valid keys: {VALID_CLUSTER_SORTS_HINT})"
            );
        }
        let item = items.first().ok_or_else(|| {
            anyhow::anyhow!("Expected cluster sort key after 'ORDER BY' at byte offset {order_off}")
        })?;
        return resolve_cluster_order_by_key(item.field, item.dir, item.offset)
            .map(QueryOrderBy::Clusters);
    }

    let mut keys = Vec::with_capacity(items.len());
    for item in items {
        let order = resolve_order_by_key(item.field, item.dir, item.offset)?;
        if matches!(from, QueryFromTarget::Structures) && !order.is_supported_for_structures() {
            anyhow::bail!(
                "ORDER BY sort key '{}' at byte offset {} is only available on .pvault targets, not FROM structures (valid structure sort keys: {VALID_STRUCTURE_SORTS_HINT})",
                order.as_str(),
                item.offset
            );
        }
        if keys
            .iter()
            .any(|k: &FilterSortOrder| k.metric_family_id() == order.metric_family_id())
        {
            anyhow::bail!(
                "Duplicate sort metric family '{}' in ORDER BY at byte offset {}",
                order.as_str(),
                item.offset
            );
        }
        keys.push(order);
    }
    let wire: String = keys
        .iter()
        .map(|k| k.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let chain = FilterSortChain::parse_str(&wire)
        .ok_or_else(|| anyhow::anyhow!("Failed to assemble ORDER BY sort chain '{wire}'"))?;
    Ok(QueryOrderBy::Sequences(chain))
}

fn parse_sql_cluster_order_by_key(key: &str) -> Option<FilterClusterSortOrder> {
    if let Some(canonical) = FilterClusterSortOrder::parse_str(key) {
        return Some(canonical);
    }
    match key {
        "matched_member_count_desc" | "matched_desc" => {
            Some(FilterClusterSortOrder::MatchedMembersDesc)
        }
        "matched_member_count_asc" | "matched_asc" => {
            Some(FilterClusterSortOrder::MatchedMembersAsc)
        }
        "cluster_size_desc" | "member_count_desc" => Some(FilterClusterSortOrder::MembersDesc),
        "cluster_size_asc" | "member_count_asc" => Some(FilterClusterSortOrder::MembersAsc),
        "len_desc" | "seq_len_desc" | "length_desc" => {
            Some(FilterClusterSortOrder::CentroidLenDesc)
        }
        "len_asc" | "seq_len_asc" | "length_asc" => Some(FilterClusterSortOrder::CentroidLenAsc),
        _ => None,
    }
}

fn resolve_cluster_order_by_key(
    field_tok: &str,
    dir_opt: Option<&str>,
    offset: usize,
) -> anyhow::Result<FilterClusterSortOrder> {
    let lower = field_tok.to_ascii_lowercase();
    let parsed = if matches!(
        lower.as_str(),
        "" | "default" | "id" | "id_asc" | "id_desc" | "seq_id" | "seq_id_asc" | "seq_id_desc"
    ) {
        None
    } else if let Some(dir) = dir_opt {
        parse_sql_cluster_order_by_key(&format!("{lower}_{dir}"))
    } else {
        parse_sql_cluster_order_by_key(&lower)
            .or_else(|| parse_sql_cluster_order_by_key(&format!("{lower}_asc")))
    };
    parsed.ok_or_else(|| {
        let shown = dir_opt.map_or_else(
            || field_tok.to_owned(),
            |d| format!("{field_tok} {}", d.to_ascii_uppercase()),
        );
        anyhow::anyhow!(
            "Unsupported GROUP BY cluster ORDER BY sort key '{shown}' at byte offset {offset} (valid keys: {VALID_CLUSTER_SORTS_HINT})"
        )
    })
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

#[cfg(test)]
mod ssot_parity_tests {
    use super::SelectColumn;
    use crate::dsl::ast::{
        CanonicalFilterField, CompOp, FieldPredicate, NumericPredicate, PredicatePolarity,
    };

    #[test]
    fn canonical_filter_field_metric_bijections_match_field_predicate_roundtrip() {
        let mut biophys_count = 0usize;
        let mut s3d_count = 0usize;
        for &field in CanonicalFilterField::ALL {
            if let Some(metric) = field.biophysics_metric() {
                biophys_count += 1;
                let pred = FieldPredicate::Biophysics1d {
                    metric,
                    pred: NumericPredicate::compare(CompOp::Ge, 0.0),
                };
                assert_eq!(pred.canonical_field(), field);
            }
            if let Some(metric) = field.structure_3d_metric() {
                s3d_count += 1;
                let pred = FieldPredicate::Structure3d {
                    metric,
                    pred: NumericPredicate::compare(CompOp::Ge, 1.0),
                };
                assert_eq!(pred.canonical_field(), field);
            }
        }
        assert_eq!(biophys_count, 15);
        assert_eq!(s3d_count, 11);
        assert!(
            CanonicalFilterField::TmHelices
                .biophysics_metric()
                .is_none()
        );
        assert!(
            CanonicalFilterField::LongestIdr
                .biophysics_metric()
                .is_none()
        );
        let _ = PredicatePolarity::Positive;
    }

    #[test]
    fn select_column_canonical_filter_field_matches_as_str_and_parse_str() {
        for &field in CanonicalFilterField::ALL {
            if let Some(col) = SelectColumn::parse_str(field.as_str()) {
                assert_eq!(col.canonical_filter_field(), Some(field));
                assert_eq!(col.as_str(), field.as_str());
            }
        }
    }
}
