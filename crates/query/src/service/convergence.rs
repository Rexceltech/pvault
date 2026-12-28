//! Unified Phylogenetic Outgroup Resolution & CTMC Convergence / `DIVERGE v4` Rate-Shift
//! Service Orchestration (`pvault_query::service::convergence`, `E63`).
//!
//! Consolidates single-cluster, provenance-backed cross-cluster, and `E64` multi-cluster union
//! convergence scanning across CLI, REST, MCP, and Python SDK behind fail-closed set-algebra,
//! quota-preserving leaf sampling, and explicit outgroup monophyly enforcement.

use crate::reader::{
    CONVERGENCE_MAX_LEAVES, CladeSamplingQuotas, ClusterSelector, ConvergenceReportDto,
    ConvergenceScanConfig, DEFAULT_CONVERGENCE_TOP_K, EvolutionaryDistanceMetric, LookupQuery,
    MAX_CONVERGENCE_TOP_K, NewickInternalLabelMode, OwnedOutgroupSpec, PhylogeneticTree,
    TreeAlgorithm, TreeBuildQuery, TreeLeafLimit, TreeNodeKind, VaultLookupExt, VaultTreeExt,
    scan_tree_convergence_and_rate_shifts,
};
use crate::service::cross_cluster::{CrossClusterInspectOptions, CrossClusterQueryContext};
use crate::service::cross_cluster_3di::CrossClusterUnionAnchorSpec;
use crate::service::{MetadataFilterSpec, VaultService};
use pvault_core::types::ClusterId;
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// JSON request DTO for `POST /api/v1/cluster/{id|union}/converge` (`E63`, `OpenAPI` 3.1.0).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ClusterConvergeRequestDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    #[serde(rename = "where", default, skip_serializing_if = "Option::is_none")]
    pub where_clause: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_cluster: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outgroup: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algorithm: Option<TreeAlgorithm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<EvolutionaryDistanceMetric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_leaves: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newick_labels: Option<NewickInternalLabelMode>,
}

/// Cohesive domain specification for single-cluster or union convergence scanning.
#[derive(Clone, Debug)]
pub struct ConvergenceRunOptions<'a> {
    pub algorithm: TreeAlgorithm,
    pub metric: EvolutionaryDistanceMetric,
    pub max_leaves: TreeLeafLimit,
    pub top_k: usize,
    pub newick_label_mode: NewickInternalLabelMode,
    pub outgroup: Option<&'a OwnedOutgroupSpec>,
    pub foreground_bm: Option<&'a RoaringBitmap>,
    pub background_bm: Option<&'a RoaringBitmap>,
    pub foreground_label: Option<&'a str>,
    pub background_label: Option<&'a str>,
}

impl Default for ConvergenceRunOptions<'_> {
    fn default() -> Self {
        Self {
            algorithm: TreeAlgorithm::MlNni,
            metric: EvolutionaryDistanceMetric::LgGamma4Ml,
            max_leaves: TreeLeafLimit::new_clamped(64),
            top_k: DEFAULT_CONVERGENCE_TOP_K,
            newick_label_mode: NewickInternalLabelMode::NodeId,
            outgroup: None,
            foreground_bm: None,
            background_bm: None,
            foreground_label: None,
            background_label: None,
        }
    }
}

/// Resolves a user-supplied outgroup or clade selector string (`accession`, `WHERE` expression,
/// numeric `tax_id`, or taxon/clade name) into a matched `RoaringBitmap` of vault `SeqId`s,
/// optionally scoped to a single cluster's `seq_id_range`.
pub fn resolve_clade_or_outgroup_bitmap<S: VaultStorage>(
    svc: &VaultService<S>,
    raw_selector: &str,
    scope_cluster: Option<ClusterId>,
) -> anyhow::Result<RoaringBitmap> {
    let trimmed = raw_selector.trim();
    anyhow::ensure!(
        !trimmed.is_empty(),
        "Clade/outgroup selector cannot be empty"
    );

    let mut bm = RoaringBitmap::new();
    let reader = svc.reader();

    // 1. Try exact accession lookup first (fast O(log N) hash/stem index).
    if let Ok(hits) = reader.lookup_sequences(LookupQuery::ExactAccession(trimmed)) {
        for hit in hits {
            bm.insert(hit.seq_id.get());
        }
    }

    // 2. If no exact accession hit, try explicit WHERE expression or numeric tax_id / clade name.
    if bm.is_empty() {
        let candidate_where = if trimmed.contains('=')
            || trimmed.contains('<')
            || trimmed.contains('>')
            || trimmed.contains(' ')
        {
            trimmed.to_owned()
        } else if trimmed.chars().all(|c| c.is_ascii_digit()) {
            format!("tax_id = {trimmed}")
        } else {
            let escaped = trimmed.replace('\'', "''");
            format!("clade = '{escaped}'")
        };
        if let Ok(spec) = MetadataFilterSpec::parse_where(Some(&candidate_where))
            && let Ok(Some(resolved)) = svc.resolve_candidate_bitmap(&spec)
        {
            bm = resolved;
        }
    }

    if let Some(cid) = scope_cluster {
        let meta = reader
            .index_view()
            .cluster_meta(cid)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cid.get()))?;
        let scoped: RoaringBitmap = bm.range(meta.seq_id_range()).collect();
        if scoped.is_empty() {
            if !bm.is_empty() {
                anyhow::bail!(
                    "Selector '{trimmed}' matched {} sequence(s) in the vault, but 0 inside cluster {} (use a multi-cluster union target such as /api/v1/cluster/union/converge or an @h_xxxx handle to combine distinct clusters)",
                    bm.len(),
                    cid.get()
                );
            }
            anyhow::bail!(
                "Selector '{trimmed}' matched 0 sequences in cluster {} (provide a valid accession, tax_id, clade name, or WHERE expression)",
                cid.get()
            );
        }
        return Ok(scoped);
    }

    if bm.is_empty() {
        anyhow::bail!(
            "Selector '{trimmed}' matched 0 sequences in the vault (provide a valid accession, tax_id, clade name, or WHERE expression)"
        );
    }
    Ok(bm)
}

/// Resolves an optional outgroup string into an [`OwnedOutgroupSpec`] scoped to `scope_cluster`
/// (or full vault when `scope_cluster` is `None`).
pub fn resolve_outgroup_spec<S: VaultStorage>(
    svc: &VaultService<S>,
    raw_outgroup: Option<&str>,
    scope_cluster: Option<ClusterId>,
) -> anyhow::Result<Option<OwnedOutgroupSpec>> {
    let Some(trimmed) = raw_outgroup.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let bm = resolve_clade_or_outgroup_bitmap(svc, trimmed, scope_cluster)?;
    Ok(Some(OwnedOutgroupSpec::from_bitmap(trimmed, bm)))
}

/// Maps a `SeqId` bitmap onto a leaf-index mask (`0..tree.sampled_leaf_count`).
#[must_use]
pub fn bitmap_to_tree_leaf_mask(tree: &PhylogeneticTree, bm: &RoaringBitmap) -> Vec<bool> {
    let leaf_count = tree.sampled_leaf_count as usize;
    let mut mask = vec![false; leaf_count];
    for (i, slot) in mask.iter_mut().enumerate().take(leaf_count) {
        if let TreeNodeKind::Leaf(ref m) = tree.nodes[i].kind
            && let Some(sid) = m.seq_id
            && bm.contains(sid.get())
        {
            *slot = true;
        }
    }
    mask
}

/// Validates and executes [`scan_tree_convergence_and_rate_shifts`] on an already-constructed tree.
pub fn evaluate_convergence_on_tree(
    tree: &PhylogeneticTree,
    opts: &ConvergenceRunOptions<'_>,
) -> anyhow::Result<ConvergenceReportDto> {
    let fg_mask = opts
        .foreground_bm
        .map(|bm| bitmap_to_tree_leaf_mask(tree, bm));
    let bg_mask = opts
        .background_bm
        .map(|bm| bitmap_to_tree_leaf_mask(tree, bm));
    scan_tree_convergence_and_rate_shifts(
        tree,
        &ConvergenceScanConfig {
            foreground_leaves: fg_mask.as_deref(),
            background_leaves: bg_mask.as_deref(),
            foreground_label: opts.foreground_label,
            background_label: opts.background_label,
            top_k: opts.top_k.clamp(1, MAX_CONVERGENCE_TOP_K),
        },
    )
}

impl<S: VaultStorage> VaultService<S> {
    /// Runs phylogenetic tree inference + streaming CTMC convergence & `DIVERGE v4` rate-shift
    /// scanning on a single `.pvault` cluster with deterministic set-algebra and quota-preserving
    /// leaf sampling (`INV-E63-CTMC-CONVERGENCE-CALIBRATED-5`).
    pub fn scan_single_cluster_convergence(
        &self,
        selector: ClusterSelector<'_>,
        where_bm: Option<&RoaringBitmap>,
        opts: &ConvergenceRunOptions<'_>,
    ) -> anyhow::Result<ConvergenceReportDto> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        validate_convergence_leaf_cap(opts.max_leaves)?;
        validate_disjoint_clades(opts.foreground_bm, opts.background_bm)?;

        // Compose active ingroup pool:
        // (a) where_bm | fg | bg if where_bm present
        // (b) fg | bg if both fg & bg present without where
        // (c) full cluster otherwise (filtered_seqs = None)
        let mut composed_bm = match (where_bm, opts.foreground_bm, opts.background_bm) {
            (Some(w), fg, bg) => {
                let mut combined = w.clone();
                if let Some(f) = fg {
                    combined |= f;
                }
                if let Some(b) = bg {
                    combined |= b;
                }
                Some(combined)
            }
            (None, Some(f), Some(b)) => Some(f | b),
            _ => None,
        };
        if let (Some(combined), Some(og_bm)) = (
            composed_bm.as_mut(),
            opts.outgroup.and_then(|o| o.matched_seq_ids.as_ref()),
        ) {
            *combined |= og_bm;
        }

        let mut tree_query = TreeBuildQuery::new(cluster_id);
        tree_query.filtered_seqs = composed_bm.as_ref();
        tree_query.algorithm = opts.algorithm;
        tree_query.metric = opts.metric;
        tree_query.max_leaves = opts.max_leaves;
        tree_query.outgroup = opts.outgroup.map(OwnedOutgroupSpec::as_borrowed);
        tree_query.sampling_quotas = CladeSamplingQuotas {
            outgroup: opts.outgroup.and_then(|o| o.matched_seq_ids.as_ref()),
            foreground: opts.foreground_bm,
            background: opts.background_bm,
        };
        tree_query.newick_label_mode = opts.newick_label_mode;

        let tree = self.reader.compute_cluster_phylogeny(&tree_query)?;
        evaluate_convergence_on_tree(&tree, opts)
    }

    /// Runs phylogenetic tree inference + streaming CTMC convergence & `DIVERGE v4` rate-shift
    /// scanning across an `E64` provenance-free multi-cluster union bitmap (strictly failing closed
    /// when no narrowing selector is supplied).
    pub fn scan_union_convergence(
        &self,
        where_bm: Option<&RoaringBitmap>,
        explicit_anchor: Option<ClusterId>,
        opts: &ConvergenceRunOptions<'_>,
    ) -> anyhow::Result<ConvergenceReportDto> {
        validate_convergence_leaf_cap(opts.max_leaves)?;
        validate_disjoint_clades(opts.foreground_bm, opts.background_bm)?;

        let mut candidate_seqs = RoaringBitmap::new();
        let mut has_narrowing = false;
        if let Some(w) = where_bm {
            candidate_seqs |= w;
            has_narrowing = true;
        }
        if let Some(f) = opts.foreground_bm {
            candidate_seqs |= f;
            has_narrowing = true;
        }
        if let Some(b) = opts.background_bm {
            candidate_seqs |= b;
            has_narrowing = true;
        }
        anyhow::ensure!(
            has_narrowing,
            "Multi-cluster union convergence requires at least one narrowing selector (where, foreground, or background)"
        );
        if let Some(og_bm) = opts.outgroup.and_then(|o| o.matched_seq_ids.as_ref()) {
            candidate_seqs |= og_bm;
        }
        anyhow::ensure!(
            !candidate_seqs.is_empty(),
            "Union convergence selectors matched 0 sequences"
        );

        let inspect_opts = CrossClusterInspectOptions {
            top_k_cols: 8,
            algorithm: opts.algorithm,
            metric: opts.metric,
            max_leaves: opts.max_leaves,
            outgroup: opts.outgroup.map(OwnedOutgroupSpec::as_borrowed),
            sampling_quotas: CladeSamplingQuotas {
                outgroup: opts.outgroup.and_then(|o| o.matched_seq_ids.as_ref()),
                foreground: opts.foreground_bm,
                background: opts.background_bm,
            },
            newick_label_mode: opts.newick_label_mode,
            ..CrossClusterInspectOptions::default()
        };
        let outcome = self.inspect_union_clusters(
            &CrossClusterUnionAnchorSpec {
                candidate_seqs: &candidate_seqs,
                explicit_anchor,
            },
            &inspect_opts,
        )?;
        evaluate_convergence_on_tree(&outcome.tree, opts)
    }

    /// Runs phylogenetic tree inference + streaming CTMC convergence & `DIVERGE v4` rate-shift
    /// scanning over a provenance-backed query-anchored cross-cluster context.
    pub fn scan_cross_cluster_convergence(
        &self,
        ctx: &CrossClusterQueryContext<'_>,
        opts: &ConvergenceRunOptions<'_>,
    ) -> anyhow::Result<ConvergenceReportDto> {
        validate_convergence_leaf_cap(opts.max_leaves)?;
        validate_disjoint_clades(opts.foreground_bm, opts.background_bm)?;
        let inspect_opts = CrossClusterInspectOptions {
            top_k_cols: 8,
            algorithm: opts.algorithm,
            metric: opts.metric,
            max_leaves: opts.max_leaves,
            outgroup: opts.outgroup.map(OwnedOutgroupSpec::as_borrowed),
            sampling_quotas: CladeSamplingQuotas {
                outgroup: opts.outgroup.and_then(|o| o.matched_seq_ids.as_ref()),
                foreground: opts.foreground_bm,
                background: opts.background_bm,
            },
            newick_label_mode: opts.newick_label_mode,
            ..CrossClusterInspectOptions::default()
        };
        let outcome = self.inspect_cross_cluster_query(ctx, &inspect_opts)?;
        evaluate_convergence_on_tree(&outcome.tree, opts)
    }
}

fn validate_convergence_leaf_cap(max_leaves: TreeLeafLimit) -> anyhow::Result<()> {
    anyhow::ensure!(
        max_leaves.get() <= CONVERGENCE_MAX_LEAVES,
        "Convergence scan requires max_leaves <= {CONVERGENCE_MAX_LEAVES} (got {}); pass max_leaves <= {CONVERGENCE_MAX_LEAVES}",
        max_leaves.get()
    );
    Ok(())
}

fn validate_disjoint_clades(
    fg: Option<&RoaringBitmap>,
    bg: Option<&RoaringBitmap>,
) -> anyhow::Result<()> {
    if let (Some(f), Some(b)) = (fg, bg) {
        let overlap = f & b;
        if !overlap.is_empty() {
            anyhow::bail!(
                "foreground and background selectors overlap on {} sequence(s); clades must be disjoint",
                overlap.len()
            );
        }
    }
    Ok(())
}

/// Formats a [`ConvergenceReportDto`] as concise human-readable text for CLI `pvault converge --format text`.
#[must_use]
pub fn format_convergence_text(report: &ConvergenceReportDto) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Convergence & Rate-Shift Report (cluster={} basis={} algo={} leaves={} outgroup_rooted={} alpha={:.3} +F={})",
        report.cluster_id,
        report.alignment_basis.as_str(),
        report.algorithm.as_str(),
        report.sampled_leaf_count,
        report.outgroup_rooted,
        report.gamma_alpha,
        report.empirical_freqs_used,
    );
    if let Some(ll) = report.log_likelihood {
        let _ = writeln!(out, "  Log-Likelihood (LG+Γ4+F): {ll:.4}");
    }
    if let Some(fb) = report.ml_nni_fallback_reason {
        let _ = writeln!(out, "  ML-NNI Fallback: {}", fb.as_str());
    }
    let _ = writeln!(
        out,
        "  CTMC Convergence (CSUBST): eligible_pairs={} tested_sites={} O_C={:.4} E_C={:.4} omega_C_AA={:.3}",
        report.eligible_branch_pair_count,
        report.tested_site_count,
        report.total_observed_convergence,
        report.total_expected_convergence,
        report.global_omega_c_aa,
    );
    if !report.top_convergent_sites.is_empty() {
        let _ = writeln!(out, "\nTop Convergent Sites:");
        let _ = writeln!(
            out,
            "  {:>6}  {:>8}  {:>8}  {:>8}  {:>10}  {:>10}  Transitions",
            "Col", "O_C", "E_C", "omega_C", "p_value", "q_value"
        );
        for s in &report.top_convergent_sites {
            let trans: Vec<String> = s
                .top_transitions
                .iter()
                .map(|t| format!("{}->{}({:.2})", t.anc_aa, t.der_aa, t.posterior_weight))
                .collect();
            let _ = writeln!(
                out,
                "  {:>6}  {:>8.3}  {:>8.3}  {:>8.2}  {:>10.3e}  {:>10.3e}  {}",
                s.col_1based,
                s.observed_convergence,
                s.expected_convergence,
                s.omega_c_aa,
                s.p_value,
                s.q_value,
                if trans.is_empty() {
                    "-".to_owned()
                } else {
                    trans.join(", ")
                },
            );
        }
    }
    let rs = &report.rate_shift;
    let _ = writeln!(
        out,
        "\nSite Rate Shifts (DIVERGE v4): status={} clades=[{} ({}) vs {} ({})] theta_I={} lrt_p={} tested={} sig(Q>=0.8)={}",
        rs.status.as_str(),
        rs.clade_a_label,
        rs.clade_a_leaf_count,
        rs.clade_b_label,
        rs.clade_b_leaf_count,
        rs.theta_i_mle
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3}")),
        rs.theta_i_p_value
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3e}")),
        rs.tested_site_count,
        rs.significant_site_count,
    );
    if !rs.top_rate_shift_sites.is_empty() {
        let _ = writeln!(
            out,
            "  {:>6}  {:>7}  {:>7}  {:>7}  {:>8}  {:>6}  {:>7}",
            "Col", "Q_k", "RateA", "RateB", "log2A/B", "AA_A/B", "TypeII"
        );
        for r in &rs.top_rate_shift_sites {
            let _ = writeln!(
                out,
                "  {:>6}  {:>7.3}  {:>7.2}  {:>7.2}  {:>8.2}  {:>2}/{:<2}    {:.2}{}",
                r.col_1based,
                r.type1_posterior_q,
                r.clade_a_rate,
                r.clade_b_rate,
                r.log2_rate_ratio,
                r.clade_a_modal_aa.unwrap_or('-'),
                r.clade_b_modal_aa.unwrap_or('-'),
                r.type2_posterior,
                if r.is_type2_radical_shift { "*" } else { "" },
            );
        }
    }
    out
}

/// Formats top convergent sites of a [`ConvergenceReportDto`] as TSV for CLI `pvault converge --format tsv`.
#[must_use]
pub fn format_convergence_tsv(report: &ConvergenceReportDto) -> String {
    let mut out = String::from(
        "col_1based\tobserved_convergence\texpected_convergence\tnull_variance\tomega_c_aa\tp_value\tq_value\tconcordant_o_c\tdiscordant_o_c\ttop_transitions\n",
    );
    for s in &report.top_convergent_sites {
        let trans: Vec<String> = s
            .top_transitions
            .iter()
            .map(|t| format!("{}->{}({:.3})", t.anc_aa, t.der_aa, t.posterior_weight))
            .collect();
        let _ = writeln!(
            out,
            "{}\t{:.6}\t{:.6}\t{:.6}\t{:.4}\t{:.6e}\t{:.6e}\t{:.6}\t{:.6}\t{}",
            s.col_1based,
            s.observed_convergence,
            s.expected_convergence,
            s.null_variance,
            s.omega_c_aa,
            s.p_value,
            s.q_value,
            s.concordant_o_c,
            s.discordant_o_c,
            trans.join(","),
        );
    }
    out
}
