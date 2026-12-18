# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` `PVVSHD04` mmap reader, fold-override, graph, and pure-NumPy feature builders."""

from __future__ import annotations

from .evo_features import (
    EvoV6FeatureConfig,
    EvoV6SampleRecord,
    apply_boltz_wt_gamma0_numpy,
    build_evo_v6_sample_for_cfg,
    build_evo_v6_sample_numpy,
    build_synthetic_evo_v6_sample,
)
from .evo_graph import (
    build_evo_v6_gauss_dca_edge_features_numpy,
    build_evo_v6_graph_numpy,
    compute_blosum62_pca4_bilinear_batch_numpy,
    compute_blosum62_pca4_bilinear_single_numpy,
    compute_evo_v6_edge_features_numpy,
    compute_gauss_dca_j_edge_stats_batch_numpy,
    compute_gauss_dca_j_edge_stats_single_numpy,
)
from .fold_override import (
    FOLD_OVERRIDE_SCHEMA_VERSION,
    FoldOverrideMap,
    ShardFoldOverride,
    compute_seq_hash64_sha256,
    load_fold_override,
    validate_fold_override_sha256_match,
)
from .graph import (
    apply_symmetric_3d_edge_dropout_numpy,
    build_struct3d_knn_graph_numpy,
    compute_local_seq_candidates,
    compute_query_to_partner_knn,
    compute_reciprocal_edge_slots,
    compute_struct3d_geom_numpy,
    dihedral_sin_cos_numpy,
    make_sample_rng,
    merge_candidate_lists,
)
from .shards import ApcMiCsrView, PvvshdCorpus, PvvshdSampleView, PvvshdShard, ShardCorpus
from .struct3d_features import (
    ModalityDropoutConfig,
    StratumWeightsConfig,
    Struct3dSampleRecord,
    UnsupervisedTargets,
    build_struct3d_v4_sample_numpy,
    build_synthetic_struct3d_v4_sample,
    extract_unsupervised_targets,
)

__all__ = [
    "FOLD_OVERRIDE_SCHEMA_VERSION",
    "ApcMiCsrView",
    "EvoV6FeatureConfig",
    "EvoV6SampleRecord",
    "FoldOverrideMap",
    "ModalityDropoutConfig",
    "PvvshdCorpus",
    "PvvshdSampleView",
    "PvvshdShard",
    "ShardCorpus",
    "ShardFoldOverride",
    "StratumWeightsConfig",
    "Struct3dSampleRecord",
    "UnsupervisedTargets",
    "apply_boltz_wt_gamma0_numpy",
    "apply_symmetric_3d_edge_dropout_numpy",
    "build_evo_v6_gauss_dca_edge_features_numpy",
    "build_evo_v6_graph_numpy",
    "build_evo_v6_sample_for_cfg",
    "build_evo_v6_sample_numpy",
    "build_struct3d_knn_graph_numpy",
    "build_struct3d_v4_sample_numpy",
    "build_synthetic_evo_v6_sample",
    "build_synthetic_struct3d_v4_sample",
    "compute_blosum62_pca4_bilinear_batch_numpy",
    "compute_blosum62_pca4_bilinear_single_numpy",
    "compute_evo_v6_edge_features_numpy",
    "compute_gauss_dca_j_edge_stats_batch_numpy",
    "compute_gauss_dca_j_edge_stats_single_numpy",
    "compute_local_seq_candidates",
    "compute_query_to_partner_knn",
    "compute_reciprocal_edge_slots",
    "compute_seq_hash64_sha256",
    "compute_struct3d_geom_numpy",
    "dihedral_sin_cos_numpy",
    "extract_unsupervised_targets",
    "load_fold_override",
    "make_sample_rng",
    "merge_candidate_lists",
    "validate_fold_override_sha256_match",
]
