//! 4-Tier SQL-Style Filter Mini-DSL (`WHERE`) & Biophysical Query Engine (`pvault_query::dsl`).

pub mod ast;
pub mod eval;
pub mod explain;
pub mod optimizer;
pub mod parser;
pub mod presets;

pub use ast::{
    ArchPattern, ArchStep, ArchTarget, CanonicalFilterField, CompOp, ConformationFilter,
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DEFAULT_ARCH_MIN_LINKER_GAP, DEFAULT_FILTER_PAGE_LIMIT, DiscreteBounds, DistanceConstraintSpec,
    EvalCostTier, FieldPredicate, FilterBiophysicsMode, FilterClusterSortOrder,
    FilterDescriptionPolicy, FilterExpr, FilterHistogramPolicy, FilterPageRequest,
    FilterRecordProjection, FilterSortChain, FilterSortOrder, FilteredClusterRecordDto,
    FilteredSeqRecordDto, MAX_3D_CONSTELLATION_CANDIDATES, MAX_ARCH_STEPS,
    MAX_CONSTELLATION_CONSTRAINTS, MAX_EXACT_MOTIF_CANDIDATES, MAX_EXACT_MOTIF_DELTA_CANDIDATES,
    MAX_EXPORT_ROWS, MAX_EXPR_DEPTH, MAX_EXPR_NODES, MAX_FILTER_PAGE_LIMIT, MAX_SORT_CHAIN_KEYS,
    MAX_SORT_WINDOW, MAX_WHERE_LEN, MetadataFilterReport, MetadataFilterSpec,
    MetadataFilterSummaryDto, NumericPredicate, PredEvalRoute, PredicatePolarity,
    ResidueAtomAnchor, StringMatchPredicate, Structure3dMetric, TaxonCountDto,
    TerminalWindowPredicate, TerminalWindowPredicateP3dExt, TerminiFlagsDto,
};
pub use eval::ClusterCountSource;
pub(crate) use explain::build_explain_plan;
pub use explain::{
    ExplainBiophysPredDto, ExplainClusterBoundsStatus, ExplainFusedAndDto, ExplainOrBranchDto,
    ExplainP3dSchedule, ExplainPass12Mode, ExplainPassesDto, ExplainRoleFilter, ExplainSortPlanDto,
    ExplainTier0ExprDto, ExplainTier0SubCost, ExplainTopLevelStrategy, QueryExplainPlanDto,
    format_filter_expr,
};
pub use optimizer::{OptimizedFilterPlan, optimize_filter_expr};
pub use presets::{
    QueryPresetCategory, QueryPresetDto, QueryPresetEntry, SCIENTIFIC_QUERY_PLAYBOOK,
    resolve_query_preset, search_query_presets, suggest_query_presets,
};

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::BiophysicsMetric;

    #[test]
    fn test_dsl_parser_tiers_and_operators() {
        let expr = FilterExpr::parse(
            "tax_id = 9606 AND len IN 150..350 AND gravy < 0.0 AND plddt >= 85 AND NOT clusters_of(@h_0001)",
        )
        .expect("valid WHERE expression");

        assert_eq!(expr.max_cost_tier(), EvalCostTier::Tier3ABiophysics1D);
        let FilterExpr::And(children) = expr else {
            panic!("expected And");
        };
        assert_eq!(children.len(), 5);
        assert_eq!(children[0].max_cost_tier(), EvalCostTier::Tier0IndexBitmap);
        assert_eq!(children[1].max_cost_tier(), EvalCostTier::Tier2SeqDir);
        assert_eq!(
            children[2].max_cost_tier(),
            EvalCostTier::Tier3ABiophysics1D
        );
        assert_eq!(children[3].max_cost_tier(), EvalCostTier::Tier3BStructure3D);
        assert_eq!(children[4].max_cost_tier(), EvalCostTier::Tier0IndexBitmap);
    }

    #[test]
    fn test_dsl_parser_all_canonical_fields() {
        assert!(!CanonicalFilterField::ALL.is_empty());
        for &field in CanonicalFilterField::ALL {
            assert_eq!(CanonicalFilterField::parse_str(field.as_str()), Some(field));
            assert_eq!(
                CanonicalFilterField::parse_str(&field.as_str().to_ascii_uppercase()),
                Some(field)
            );
        }

        let queries = [
            "tax_id IN (9606, 10090)",
            "clade = 40674",
            "species ~= 'HUMAN'",
            "family = 'PF00001'",
            "family_id = 12",
            "cluster_id = 0",
            "seq_id IN 0..100",
            "accession ^= 'P00533'",
            "gene = 'TPS11'",
            "ec = '2.4.1.15'",
            "ec ^= '2.4.'",
            "ec = 2.4.1.15",
            "ec = 2.4.*",
            "location = 'Cytoplasm'",
            "location IN ('Secreted', 'Cell membrane')",
            "description ~= 'tyrosine kinase'",
            "description ^= 'Epidermal growth'",
            "description IN ('ATP-dependent DNA helicase RecQ')",
            "pe <= 2",
            "reviewed = true",
            "has_3d = true",
            "tier = 'seed'",
            "arch = 'PF00017~PF00018~PF00069'",
            "arch = 'SH2->SH3->Pkinase'",
            "arch = 'SH2~*~Pkinase'",
            "arch = 'PF00400{2,4}'",
            "arch = 'SH2-[5..30]->SH3~Pkinase'",
            "arch IN ('PF00069', 'PF07714')",
            "arch NOT IN ('PF00069', 'PF07714')",
            "cluster_size >= 10",
            "centroid_len BETWEEN 100 AND 400",
            "conserved_pct >= 25.0",
            "len <= 500",
            "pct_id >= 50",
            "cov >= 80",
            "is_centroid = true",
            "pi IN 5.5..8.5",
            "pi = 5.5..7.5",
            "pi != 5.5..7.5",
            "pi 5.5..7.5",
            "ABS(pI - 7.4) <= 0.3",
            "ABS(gravy - -0.5) <= 0.2",
            "ABS(len - 300) <= 50",
            "cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
            "charge > -10.0",
            "gravy < 0.2",
            "cys == 0",
            "cys_pct <= 2.5",
            "aromatic_pct >= 5.0",
            "trp_tyr >= 2",
            "seq_entropy >= 3.5",
            "mw = 15000..45000",
            "mw <= 50000",
            "mw >= 10000",
            "aliphatic_index >= 80.0",
            "aliphatic_index = 70.0..110.0",
            "pro <= 15",
            "pro_pct >= 8.0",
            "pro_pct <= 12.5",
            "a280 >= 1.0",
            "fcr <= 25.0",
            "max_hydro_19 >= 1.6",
            "tm_helices = 0",
            "tm_helices >= 2",
            "has_signal_peptide = false",
            "coiled_coils = 0",
            "coiled_coils >= 1",
            "longest_idr <= 30",
            "longest_idr >= 50",
            "motif = 'C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H'",
            "motif != 'N-x-[ST]'",
            "motif CONTAINS '[AC]-x-V-x(4)-{ED}'",
            "motif ~= 'A-C-D-E'",
        ];
        for q in queries {
            FilterExpr::parse(q).unwrap_or_else(|e| panic!("Failed to parse '{q}': {e}"));
        }
    }

    #[test]
    fn test_dsl_parser_3d_and_terminal_predicates() {
        let queries = [
            "n_term_gravy >= 1.2",
            "c_term_gravy <= -0.5",
            "n_term_charge(16) >= 2.0",
            "c_term_charge(20) BETWEEN -5.0 AND -1.0",
            "n_term_gravy(8) > 0.5 AND c_term_charge(64) < 0.0",
            "plddt >= 80",
            "min_plddt >= 70",
            "b_factor <= 25.0",
            "max_b_factor <= 45.0",
            "ABS(b_factor - 20.0) <= 5.0",
            "ABS(max_b_factor - 35.0) <= 10.0",
            "resolution <= 2.2",
            "source IN ('pdb', 'afdb')",
            "license = 'cc_by'",
            "cofactor = 'ZN'",
            "conformations >= 2",
            "helix_pct >= 30.0 AND sheet_pct <= 40.0 AND coil_pct < 60.0",
            "motif_3di = 'A-C-D-x(2,4)-[EF]'",
            "motif_3di != 'A-A-A-A'",
            "motif_3di CONTAINS 'D-P-x(2)-T'",
            "hinge_residues >= 5",
            "hinge_residues = 3..25",
            "hinge_rmsd >= 2.5",
            "hinge_rmsd = 1.5..8.0",
            "triad = 'S-H:2.5..5.5, H-D:2.5..5.0'",
        ];
        for q in queries {
            FilterExpr::parse(q).unwrap_or_else(|e| panic!("Failed to parse '{q}': {e}"));
        }
    }

    #[test]
    fn test_dsl_parser_rejects_removed_legacy_aliases() {
        #[rustfmt::skip]
        let removed_aliases = [
            "taxid = 9606", "taxon = 9606", "clade_id = 40674", "lineage = 'Mammalia'",
            "organism = 'HUMAN'", "pfam = 'PF00001'", "cluster = 0", "seq = 0",
            "acc = 'P00533'", "id = 'P00533'", "gene_name = 'TPS11'", "gn = 'TPS11'",
            "desc = 'kinase'", "header = 'kinase'", "protein_existence = 1",
            "swissprot = true", "is_reviewed = true", "has3d = true",
            "pfam_tier = 'Domain'", "domain_arch = 'SH2~SH3'",
            "member_count >= 10", "members >= 10", "conservation_pct >= 50",
            "seq_len <= 300", "length <= 300", "pct_id_to_centroid >= 50",
            "identity >= 50", "cov_to_centroid >= 80", "coverage >= 80", "centroid = true",
            "isoelectric_point <= 7.0", "net_charge < 0", "charge_ph74 < 0",
            "hydropathy < 0", "cysteines = 0", "cys_count = 0", "cysteine_pct <= 2.0",
            "aromaticity >= 5.0", "wy_count >= 2", "entropy >= 3.0",
            "composition_entropy >= 3.0", "mol_weight <= 50000", "da <= 50000",
            "aliphatic >= 80", "ai >= 80", "prolines <= 10", "pro_count <= 10",
            "uv280 >= 1.0", "ext_coeff_280 >= 1.0", "charged_fraction <= 25",
            "charged_pct <= 25", "tm_hydropathy >= 1.6", "max_hydro >= 1.6",
            "hydro_window_19 >= 1.6", "prosite = 'C-x-C'", "pattern = 'C-x-C'",
            "elm = 'C-x-C'", "slim = 'C-x-C'", "nterm_gravy >= 1.0", "cterm_gravy <= 0.0",
            "nterm_charge >= 1.0", "n_term_net_charge >= 1.0", "cterm_charge <= -1.0",
            "c_term_net_charge <= -1.0", "mean_plddt >= 80", "bfactor <= 25.0",
            "mean_b_factor <= 25.0", "res <= 2.0", "structure_source = 'pdb'",
            "license_3d = 'cc_by'", "structure_license = 'cc_by'", "cofactors = 'ZN'",
            "ligand = 'ZN'", "het = 'ZN'", "conf_count >= 2", "num_conformations >= 2",
            "helix >= 30", "sheet >= 20", "strand_pct >= 20", "coil <= 50", "loop_pct <= 50",
            "3di = 'A-C-D'", "state_3di = 'A-C-D'", "struct_motif = 'A-C-D'",
            "hinge_count >= 3", "conf_rmsd >= 1.5", "constellation = 'H-D-S:3.0..11.0'",
            "catalytic_triad = 'H-D-S:3.0..11.0'", "signal_peptide = true", "sp = true",
            "coiled_coil = 0", "idr <= 30", "disorder <= 30",
        ];
        for legacy in removed_aliases {
            assert!(
                FilterExpr::parse(legacy).is_err(),
                "Expected legacy alias query '{legacy}' to be rejected"
            );
        }
    }

    #[test]
    fn test_dsl_parser_bounds_and_errors() {
        assert!(FilterExpr::parse("").unwrap().is_all());
        assert!(FilterExpr::parse("   ").unwrap().is_all());

        let too_long = "a".repeat(MAX_WHERE_LEN + 1);
        assert!(FilterExpr::parse(&too_long).is_err());

        let deep = format!(
            "{}tax_id = 9606{}",
            "(".repeat(MAX_EXPR_DEPTH + 2),
            ")".repeat(MAX_EXPR_DEPTH + 2)
        );
        assert!(FilterExpr::parse(&deep).is_err());

        assert!(FilterExpr::parse("unknown_field = 1").is_err());
        assert!(FilterExpr::parse("len IN 300..100").is_err());
        assert!(FilterExpr::parse("source = 'invalid_src'").is_err());
        assert!(FilterExpr::parse("plddt > 120").is_err());
        assert!(FilterExpr::parse("b_factor = 0.0").is_err());
        assert!(FilterExpr::parse("b_factor > 128.0").is_err());
        assert!(FilterExpr::parse("max_b_factor < 0.2").is_err());
        assert!(FilterExpr::parse("motif >= 'C-x-C'").is_err());
        assert!(FilterExpr::parse("motif = 10..20").is_err());
        assert!(FilterExpr::parse("motif_3di = 'U-V-W'").is_err());
        assert!(FilterExpr::parse("hinge_residues = -1").is_err());
        assert!(FilterExpr::parse("hinge_rmsd = -0.5").is_err());
        assert!(FilterExpr::parse("n_term_gravy(7) >= 1.0").is_err());
        assert!(FilterExpr::parse("c_term_charge(65) <= -1.0").is_err());
        assert!(FilterExpr::parse("n_term_gravy() >= 1.0").is_err());
    }

    #[test]
    fn test_biophysics_and_motif_predicates() {
        let expr = FilterExpr::parse(
            "pi >= 6.0 AND cys = 0 AND mw <= 50000 AND aliphatic_index >= 80.0 AND motif != 'N-x-[ST]' AND motif_3di = 'A-C-D' AND hinge_residues >= 2 AND hinge_rmsd >= 1.5",
        )
        .unwrap();
        let FilterExpr::And(items) = expr else {
            panic!("expected And");
        };
        assert_eq!(items.len(), 8);
        assert!(matches!(
            items[0],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::IsoelectricPoint,
                ..
            })
        ));
        assert!(matches!(
            items[1],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::CysCount,
                ..
            })
        ));
        assert!(matches!(
            items[2],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::MolecularWeightDa,
                ..
            })
        ));
        assert!(matches!(
            items[3],
            FilterExpr::Pred(FieldPredicate::Biophysics1d {
                metric: BiophysicsMetric::AliphaticIndex,
                ..
            })
        ));
        assert!(matches!(
            items[4],
            FilterExpr::Pred(FieldPredicate::PrositeMotif {
                polarity: PredicatePolarity::Negated,
                ..
            })
        ));
        assert!(matches!(
            items[5],
            FilterExpr::Pred(FieldPredicate::Structure3diMotif {
                polarity: PredicatePolarity::Positive,
                ..
            })
        ));
        assert!(matches!(
            items[6],
            FilterExpr::Pred(FieldPredicate::Structure3d {
                metric: Structure3dMetric::HingeResidues,
                ..
            })
        ));
        assert!(matches!(
            items[7],
            FilterExpr::Pred(FieldPredicate::Structure3d {
                metric: Structure3dMetric::HingeRmsd,
                ..
            })
        ));
    }

    fn write_joint_uniprot_fixture_vault(vault_path: &std::path::Path) {
        use pvault_core::types::{
            DatasetProvenance, EntropyBin, OwnedInputArtifact, ProvenancePreset, Residue,
            Sha256Digest, TopologyMode,
        };
        use pvault_storage::metadata::{UniProtReferenceTable, set_global_uniprot_reference};
        use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
        use std::num::NonZeroU64;
        use std::sync::Arc;

        let speclist = b"ARATH E  3702: N=Arabidopsis thaliana\nHUMAN E  9606: N=Homo sapiens\n";
        let sprot_dat = b"ID   TPS11_ARATH             Reviewed;         862 AA.\nAC   Q9ZV48; O80732;\nDE            EC=2.4.1.15;\nGN   Name=TPS11;\nOX   NCBI_TaxID=3702;\nCC   -!- SUBCELLULAR LOCATION: Cytoplasm. Nucleus.\nPE   2: Evidence at transcript level;\n//\nID   NOTC1_HUMAN             Reviewed;        2555 AA.\nAC   P46531;\nGN   Name=NOTCH1;\nOX   NCBI_TaxID=9606;\nCC   -!- SUBCELLULAR LOCATION: Cell membrane; Single-pass type I membrane protein.\nCC   -!- SUBCELLULAR LOCATION: [Notch 1 intracellular domain]: Nucleus.\nPE   1: Evidence at protein level;\n//\n";
        let mut ref_table = UniProtReferenceTable::new();
        ref_table.parse_speclist_reader(&mut &speclist[..]).unwrap();
        ref_table
            .parse_sprot_dat_reader(&mut &sprot_dat[..])
            .unwrap();
        set_global_uniprot_reference(Some(Arc::new(ref_table)));

        let mut prov =
            DatasetProvenance::from_preset(ProvenancePreset::UniProtSwissProt, "2025_03");
        prov.reference_artifacts.push(OwnedInputArtifact {
            file_name: "uniprot_sprot.dat.gz".to_owned(),
            byte_len: NonZeroU64::new(sprot_dat.len() as u64).unwrap(),
            sha256: Some(Sha256Digest::from_bytes_lossless_non_zero([0x42; 32])),
        });
        prov.merkle_root_sha256 = prov.compute_combined_merkle_root();

        let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_provenance(prov);
        for (fam_acc, fam_name, mem_acc, ascii) in [
            ("TPS11_ARATH", "", "TPS11_ARATH", "ACDEFGHIKLMNPQRSTVWY"),
            (
                "PF00008",
                "EGF",
                "P46531_HUMAN/19-56",
                "MNPQRSTVWYACDEFGHIKL",
            ),
        ] {
            let seq: Vec<Residue> = ascii.bytes().filter_map(Residue::from_ascii).collect();
            let slen = u16::try_from(seq.len()).unwrap();
            let member = IngestMember::centroid(mem_acc.to_owned(), "desc".to_owned(), None, slen);
            let cluster = IngestCluster {
                family_accession: fam_acc.to_owned(),
                family_id_name: fam_name.to_owned(),
                col_entropy_bins: vec![EntropyBin::Conserved; seq.len()],
                centroid: seq,
                members: vec![member],
            };
            writer.add_cluster(cluster).unwrap();
        }
        writer.finish(vault_path).unwrap();
        set_global_uniprot_reference(None);
    }

    #[test]
    fn test_joint_uniprot_ingest_ec_location_and_provenance_end_to_end() {
        use crate::dsl::eval::DslEval;
        use crate::dsl::eval::context::ReaderOnlyDslEnv;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use std::sync::Arc;

        let tmp = tempfile::tempdir().unwrap();
        let vault_path = tmp.path().join("joint_test.pvault");
        write_joint_uniprot_fixture_vault(&vault_path);

        let reader =
            Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
        let env = ReaderOnlyDslEnv(Arc::clone(&reader));
        let svc = DslEval::new(&env);
        let meta = reader.metadata();
        for (sid, expected_acc, probes) in [
            (0u32, "sp|Q9ZV48|TPS11_ARATH", ["Q9ZV48", "TPS11_ARATH"]),
            (
                1u32,
                "sp|P46531|NOTC1_HUMAN/19-56",
                ["P46531", "NOTC1_HUMAN"],
            ),
        ] {
            assert_eq!(
                meta.get_accession(pvault_core::types::SeqId::new(sid).unwrap())
                    .unwrap(),
                expected_acc
            );
            for probe in probes {
                let hits = meta.lookup_accession_stem(probe, std::num::NonZeroU32::MIN);
                assert_eq!(hits.first().map(|(s, _)| s.get()), Some(sid));
            }
        }
        for (q, expected_sids) in [
            ("ec = '2.4.1.15'", &[0u32][..]),
            ("ec = 2.4.1.15", &[0]),
            ("ec ^= '2.4.'", &[0]),
            ("ec = 2.4.*", &[0]),
            ("ec = '2.4.1.-'", &[0]),
            ("location = 'Cytoplasm'", &[0]),
            ("location = 'Cell membrane'", &[1]),
            ("location = 'Nucleus'", &[0, 1]),
            ("location IN ('Cytoplasm', 'Cell membrane')", &[0, 1]),
            ("gene = 'TPS11'", &[0]),
            ("gene = 'NOTCH1'", &[1]),
            ("tax_id = 3702 AND pe = 2 AND reviewed = true", &[0]),
            ("tax_id = 9606 AND pe = 1 AND reviewed = true", &[1]),
        ] {
            let expr = FilterExpr::parse(q).unwrap();
            let actual: Vec<u32> = svc.evaluate_filter_expr(&expr).unwrap().iter().collect();
            assert_eq!(actual, expected_sids, "mismatch for query '{q}'");
        }
        assert_eq!(
            reader.provenance().reference_artifacts[0].file_name,
            "uniprot_sprot.dat.gz"
        );
        assert!(reader.provenance().merkle_root_sha256.is_some());
    }

    #[test]
    fn test_scientific_query_playbook_presets_and_named_motifs_in_where() {
        assert_eq!(SCIENTIFIC_QUERY_PLAYBOOK.len(), 30);
        for preset in &SCIENTIFIC_QUERY_PLAYBOOK {
            let standalone = format!("@preset:{}", preset.id);
            let parsed = FilterExpr::parse(&standalone).unwrap_or_else(|e| {
                panic!(
                    "Preset @preset:{} ('{}') failed to parse: {e}",
                    preset.id, preset.where_expr
                )
            });
            assert_ne!(parsed, FilterExpr::All);

            let composed = format!("@preset:{} AND tax_id = 9606", preset.id);
            let parsed_comp = FilterExpr::parse(&composed).unwrap_or_else(|e| {
                panic!("Composed preset @preset:{} failed to parse: {e}", preset.id)
            });
            assert!(matches!(parsed_comp, FilterExpr::And(_)));
        }

        // Quoted and unquoted @motif handles produce identical AST predicates
        let q1 = FilterExpr::parse("motif = '@walker_a' AND motif != '@n_glycosylation'").unwrap();
        let q2 = FilterExpr::parse("motif = @walker_a AND motif != @n_glycosylation").unwrap();
        assert_eq!(q1, q2);

        // Unknown @preset returns helpful suggestion
        let err = FilterExpr::parse("@preset:cytosolic_cys")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("@preset:cytosolic_cys_free"),
            "unexpected error: {err}"
        );
    }

    fn build_worst_case_invariants_test_env(
        tmp: &tempfile::TempDir,
    ) -> crate::dsl::eval::context::ReaderOnlyDslEnv<pvault_storage::backend::LocalMmapStorage>
    {
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::fmt::Write as _;
        use std::io::Cursor;
        use std::sync::Arc;

        let mut sto = String::new();
        for c_idx in 0..8u32 {
            let _ = writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID Fam{}", c_idx + 1);
            let _ = writeln!(sto, "#=GF AC PF0000{}.1", c_idx + 1);
            for m_idx in 0..4u32 {
                let start = c_idx * 30 + 1;
                let end = start + 19;
                let tax_id = if m_idx == 0 { 9606 } else { 562 };
                let role = if c_idx % 2 == 0 {
                    "tyrosine kinase catalytic domain"
                } else {
                    "regulatory adaptor domain"
                };
                let _ = writeln!(
                    sto,
                    "#=GS P{m_idx:05}_HUMAN/{start}-{end} DE {role} Tax=Org TaxID={tax_id}"
                );
            }
            for m_idx in 0..4u32 {
                let start = c_idx * 30 + 1;
                let end = start + 19;
                let seq = match (c_idx % 2 == 0, m_idx) {
                    (true, 0) => "ACDEFGHIKLMNPQRSTVWY",
                    (true, 1) => "ACDEFGHIKLMNPQRSTVWF",
                    (true, 2) => "ACDEFGHIKLMNPQRSTVWA",
                    (true, _) => "ACDEFGHIKLMNPQRSTVWG",
                    (false, 0) => "LLLLLLLLLLIIIIIIIIII",
                    (false, 1) => "LLLLLLLLLLIIIIIIIIIV",
                    (false, 2) => "LLLLLLLLLLIIIIIIIIIA",
                    (false, _) => "LLLLLLLLLLIIIIIIIIIF",
                };
                let _ = writeln!(sto, "P{m_idx:05}_HUMAN/{start}-{end} {seq}");
            }
            let _ = writeln!(sto, "//");
        }

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
        let vault_path = tmp.path().join("worst_case_invariants.pvault");
        writer.finish(&vault_path).unwrap();
        let reader =
            Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
        crate::dsl::eval::context::ReaderOnlyDslEnv(reader)
    }

    #[test]
    fn test_dsl_worst_case_invariants_pushdown_sort_and_arch_dp() {
        use crate::dsl::eval::DslEval;

        let tmp = tempfile::tempdir().unwrap();
        let env = build_worst_case_invariants_test_env(&tmp);
        let svc = DslEval::new(&env);

        // 1. INV-DSL-CLUSTERS-OF-PUSHDOWN & INV-DSL-NOT-CANDIDATE-PUSHDOWN
        let q_pos = FilterExpr::parse(
            "tax_id = 9606 AND clusters_of(description ~= 'kinase' AND gravy < 0.5)",
        )
        .unwrap();
        let bm_pos = svc.evaluate_filter_expr(&q_pos).unwrap();
        let bm_tax = svc
            .evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606").unwrap())
            .unwrap();
        let bm_cl = svc
            .evaluate_filter_expr(
                &FilterExpr::parse("clusters_of(description ~= 'kinase' AND gravy < 0.5)").unwrap(),
            )
            .unwrap();
        assert_eq!(bm_pos, &bm_tax & &bm_cl);

        let q_neg = FilterExpr::parse(
            "tax_id = 9606 AND NOT clusters_of(description ~= 'adaptor' AND len >= 10)",
        )
        .unwrap();
        let bm_neg = svc.evaluate_filter_expr(&q_neg).unwrap();
        let bm_cl_neg = svc
            .evaluate_filter_expr(
                &FilterExpr::parse("NOT clusters_of(description ~= 'adaptor' AND len >= 10)")
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(bm_neg, &bm_tax & &bm_cl_neg);

        let q_not_compound =
            FilterExpr::parse("NOT (description ~= 'adaptor' AND gravy > -5.0) AND tax_id = 9606")
                .unwrap();
        let bm_not_compound = svc.evaluate_filter_expr(&q_not_compound).unwrap();
        let bm_inner = svc
            .evaluate_filter_expr(
                &FilterExpr::parse("description ~= 'adaptor' AND gravy > -5.0").unwrap(),
            )
            .unwrap();
        assert_eq!(bm_not_compound, &bm_tax - &bm_inner);

        // 2. INV-SORT-DOMAIN-SATURATION
        let spec_sort = MetadataFilterSpec::parse_where(Some("gravy > -2.0 AND len >= 10"))
            .unwrap()
            .with_page(
                FilterPageRequest::new_interactive(0, Some(10))
                    .with_sort(FilterSortOrder::GravyAsc),
            );
        let rep_sort = svc
            .build_filter_report_from_bitmap(
                svc.evaluate_filter_expr(&spec_sort.expr).unwrap(),
                spec_sort.page,
            )
            .unwrap();
        let ids_unbounded = svc
            .select_sorted_page_raw_ids(&rep_sort.bitmap, spec_sort.page)
            .unwrap();
        let ids_bounded = svc
            .select_sorted_page_raw_ids_with_expr(
                &rep_sort.bitmap,
                spec_sort.page,
                Some(&spec_sort.expr),
            )
            .unwrap();
        assert_eq!(ids_bounded, ids_unbounded);

        // 3. INV-ARCH-DP-LINEAR & INV-ARCH-FALLBACK-ANCHOR
        let q_arch_repeat =
            FilterExpr::parse("arch = 'PF00001~*{0,8}~*{0,8}~*{0,8}~PF00008'").unwrap();
        let bm_arch_repeat = svc.evaluate_filter_expr(&q_arch_repeat).unwrap();
        assert_eq!(bm_arch_repeat.len(), 32);

        let q_arch_wildcard = FilterExpr::parse("arch = 'PF00001~*'").unwrap();
        let bm_arch_wildcard = svc.evaluate_filter_expr(&q_arch_wildcard).unwrap();
        assert!(!bm_arch_wildcard.is_empty());
    }

    #[test]
    fn test_tm_helices_short_hydrophobic_sequences_and_multi_predicate_bounds() {
        use crate::dsl::optimizer::optimize_filter_expr;
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;
        use std::sync::Arc;

        let sto = "\
# STOCKHOLM 1.0
#=GF ID ShortHydro
#=GF AC PF90001.1
SHORT_HYDRO_1/1-12 IIIIIIIIIIII
SHORT_HYDRO_2/1-12 IIIIIIIIIIIV
//
# STOCKHOLM 1.0
#=GF ID Soluble20
#=GF AC PF90002.1
SOL_1/1-20 ACDEFGHIKLMNPQRSTVWY
SOL_2/1-20 ACDEFGHIKLMNPQRSTVWF
//
# STOCKHOLM 1.0
#=GF ID SingleTm20
#=GF AC PF90003.1
TM1_1/1-20 LLLLLLLLLLIIIIIIIIII
TM1_2/1-20 LLLLLLLLLLIIIIIIIIIV
//
# STOCKHOLM 1.0
#=GF ID DoubleTm42
#=GF AC PF90004.1
TM2_1/1-42 LLLLLLLLLLIIIIIIIIIIKKLLLLLLLLLLIIIIIIIIII
TM2_2/1-42 LLLLLLLLLLIIIIIIIIIVKKLLLLLLLLLLIIIIIIIIIV
//
";
        let tmp = tempfile::tempdir().unwrap();
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
        let vault_path = tmp.path().join("tm_helices_edge_cases.pvault");
        writer.finish(&vault_path).unwrap();
        let reader =
            Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
        let env = crate::dsl::eval::context::ReaderOnlyDslEnv(reader);
        let svc = crate::dsl::eval::DslEval::new(&env);

        let eval = |q: &str| -> Vec<u32> {
            let parsed = FilterExpr::parse(q).unwrap();
            let opt = optimize_filter_expr(&parsed);
            svc.evaluate_filter_expr(&opt.expr)
                .unwrap()
                .iter()
                .collect()
        };

        // Seq IDs: 0,1 = ShortHydro (len 12, max_hydro_19 = 4.5, tm_helices = 0)
        //          2,3 = Soluble20  (len 20, max_hydro_19 < 1.6, tm_helices = 0)
        //          4,5 = SingleTm20 (len 20, max_hydro_19 >= 1.6, tm_helices = 1)
        //          6,7 = DoubleTm42 (len 42, max_hydro_19 >= 1.6, tm_helices = 2)
        assert_eq!(eval("tm_helices = 0"), vec![0, 1, 2, 3]);
        assert_eq!(eval("NOT (tm_helices >= 1)"), vec![0, 1, 2, 3]);
        assert_eq!(eval("tm_helices >= 1"), vec![4, 5, 6, 7]);
        assert_eq!(
            eval("tm_helices >= 1 AND motif = 'I-I-I'"),
            vec![4, 5, 6, 7]
        );
        assert_eq!(eval("is_centroid = true AND tm_helices >= 1"), vec![4, 6]);
        assert_eq!(eval("tm_helices >= 1 AND len != 100"), vec![4, 5, 6, 7]);
        assert_eq!(eval("tm_helices = 1"), vec![4, 5]);
        assert_eq!(eval("tm_helices >= 2"), vec![6, 7]);
        assert_eq!(
            eval("len < 19 AND tm_helices = 0 AND max_hydro_19 >= 2.0"),
            vec![0, 1]
        );

        // Under mature-chain TM scanning (`RM-112`), `tm_helices = 0 AND max_hydro_19 >= 2.0` is
        // satisfiable when a signal peptide (`len >= 35`, `has_signal_peptide = true`) accounts for
        // the hydrophobic window, but contradictory when `has_signal_peptide = false` or `len < 35`.
        let opt_secreted_possible = optimize_filter_expr(
            &FilterExpr::parse("len >= 19 AND tm_helices = 0 AND max_hydro_19 >= 2.0").unwrap(),
        );
        assert!(!opt_secreted_possible.short_circuited_empty);

        let opt_contra_no_sp = optimize_filter_expr(
            &FilterExpr::parse(
                "len >= 19 AND has_signal_peptide = false AND tm_helices = 0 AND max_hydro_19 >= 2.0",
            )
            .unwrap(),
        );
        assert!(opt_contra_no_sp.short_circuited_empty);

        let opt_contra_short_len = optimize_filter_expr(
            &FilterExpr::parse("len BETWEEN 19 AND 34 AND tm_helices = 0 AND max_hydro_19 >= 2.0")
                .unwrap(),
        );
        assert!(opt_contra_short_len.short_circuited_empty);

        let opt_contra_multi =
            optimize_filter_expr(&FilterExpr::parse("tm_helices = 1 AND tm_helices = 2").unwrap());
        assert!(opt_contra_multi.short_circuited_empty);
    }

    #[test]
    fn test_wave2_or_complement_clusters_of_and_not_ordering() {
        use crate::dsl::eval::fused::plan::is_complement_tier0_expr;

        let tmp = tempfile::tempdir().unwrap();
        let env = build_worst_case_invariants_test_env(&tmp);
        let svc = crate::dsl::eval::DslEval::new(&env);

        // 1. INV-DSL-OR-COMPLEMENT-THRESHOLD: tiny first OR branch followed by Tier-2/3 second branch
        let q_or_motif = FilterExpr::parse(
            "accession = 'P00000_HUMAN/1-20' OR (is_centroid = true AND motif = 'A-C-D')",
        )
        .unwrap();
        let bm_or_motif = svc.evaluate_filter_expr(&q_or_motif).unwrap();
        let bm_lhs = svc
            .evaluate_filter_expr(&FilterExpr::parse("accession = 'P00000_HUMAN/1-20'").unwrap())
            .unwrap();
        let bm_rhs = svc
            .evaluate_filter_expr(
                &FilterExpr::parse("is_centroid = true AND motif = 'A-C-D'").unwrap(),
            )
            .unwrap();
        assert_eq!(bm_or_motif, &bm_lhs | &bm_rhs);

        let q_or_1d =
            FilterExpr::parse("accession = 'P00000_HUMAN/1-20' OR (len >= 20 AND cys >= 1)")
                .unwrap();
        let bm_or_1d = svc.evaluate_filter_expr(&q_or_1d).unwrap();
        let bm_rhs_1d = svc
            .evaluate_filter_expr(&FilterExpr::parse("len >= 20 AND cys >= 1").unwrap())
            .unwrap();
        assert_eq!(bm_or_1d, &bm_lhs | &bm_rhs_1d);

        // 2. INV-DSL-CLUSTERS-OF-PUSHDOWN: Tier-0 inner seed (`accession = ...`) skips outer pre-expansion
        let q_cl_tier0 =
            FilterExpr::parse("tax_id = 562 AND clusters_of(accession = 'P00000_HUMAN/1-20')")
                .unwrap();
        let bm_cl_tier0 = svc.evaluate_filter_expr(&q_cl_tier0).unwrap();
        let bm_tax562 = svc
            .evaluate_filter_expr(&FilterExpr::parse("tax_id = 562").unwrap())
            .unwrap();
        let bm_cl_only = svc
            .evaluate_filter_expr(
                &FilterExpr::parse("clusters_of(accession = 'P00000_HUMAN/1-20')").unwrap(),
            )
            .unwrap();
        assert_eq!(bm_cl_tier0, &bm_tax562 & &bm_cl_only);

        // 3. INV-DSL-NOT-CANDIDATE-PUSHDOWN: negated leaf predicates classify as complement expressions
        for neg_q in [
            "reviewed = false",
            "has_3d = false",
            "family != 'PF00001'",
            "tax_id != 9606",
            "seq_id != 0",
            "cluster_id != 0",
        ] {
            let expr = FilterExpr::parse(neg_q).unwrap();
            assert!(
                is_complement_tier0_expr(&expr),
                "expected '{neg_q}' to be classified as complement expression"
            );
        }
        for pos_q in [
            "reviewed = true",
            "has_3d = true",
            "family = 'PF00001'",
            "tax_id = 9606",
            "seq_id = 0",
            "cluster_id = 0",
        ] {
            let expr = FilterExpr::parse(pos_q).unwrap();
            assert!(
                !is_complement_tier0_expr(&expr),
                "expected '{pos_q}' NOT to be classified as complement expression"
            );
        }
        let q_rev_false =
            FilterExpr::parse("reviewed = false AND tax_id = 9606 AND cys >= 1").unwrap();
        let bm_rev_false = svc.evaluate_filter_expr(&q_rev_false).unwrap();
        let bm_pos_only = svc
            .evaluate_filter_expr(&FilterExpr::parse("tax_id = 9606 AND cys >= 1").unwrap())
            .unwrap();
        assert_eq!(bm_rev_false, bm_pos_only);
    }

    #[test]
    fn test_wave2_identity_cluster_centroid_family_predicates() {
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::metadata::FamilyMappingMode;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::fmt::Write as _;
        use std::io::Cursor;
        use std::sync::Arc;

        // INV-DSL-IDENTITY-FAMILY-INDEX: IdentityClusterCentroid mode (`family_accession == centroid_acc`)
        let tmp = tempfile::tempdir().unwrap();
        let mut id_sto = String::new();
        for c_idx in 0..6u32 {
            let acc = format!("UniRef100_P{c_idx:05}");
            let mem = format!("MEM_{c_idx:05}/1-20");
            let _ = writeln!(
                id_sto,
                "# STOCKHOLM 1.0\n#=GF ID {acc}\n#=GF AC {acc}\n{acc} ACDEFGHIKLMNPQRSTVWY\n{mem} ACDEFGHIKLMNPQRSTVWF\n//"
            );
        }
        let mut id_writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(id_sto.as_bytes()), |c| id_writer.add_cluster(c))
            .unwrap();
        let id_path = tmp.path().join("identity_family.pvault");
        id_writer.finish(&id_path).unwrap();
        let id_reader =
            Arc::new(VaultReader::open(LocalMmapStorage::open(&id_path).unwrap()).unwrap());
        assert_eq!(
            id_reader.metadata().family_mapping_mode(),
            FamilyMappingMode::IdentityClusterCentroid
        );
        let id_env = crate::dsl::eval::context::ReaderOnlyDslEnv(id_reader);
        let id_svc = crate::dsl::eval::DslEval::new(&id_env);

        let eval_id = |q: &str| -> Vec<u32> {
            id_svc
                .evaluate_filter_expr(&FilterExpr::parse(q).unwrap())
                .unwrap()
                .iter()
                .collect()
        };
        assert_eq!(eval_id("family_id = 2"), vec![4, 5]);
        assert_eq!(eval_id("family_id IN (1, 3, 5)"), vec![2, 3, 6, 7, 10, 11]);
        assert_eq!(eval_id("family_id <= 2"), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(eval_id("family_id >= 4"), vec![8, 9, 10, 11]);
        assert_eq!(eval_id("family_id >= 999"), Vec::<u32>::new());
        assert_eq!(eval_id("family_id BETWEEN 2 AND 4"), vec![4, 5, 6, 7, 8, 9]);
        assert_eq!(eval_id("family_id NOT BETWEEN 1 AND 4"), vec![0, 1, 10, 11]);
        assert_eq!(
            eval_id("family_id != 1 AND family_id <= 3"),
            vec![0, 1, 4, 5, 6, 7]
        );
        assert_eq!(eval_id("family ^= 'UniRef100_P00003'"), vec![6, 7]);
        assert_eq!(eval_id("family ~= 'P00004'"), vec![8, 9]);
    }

    #[test]
    fn test_rm112_construct_topology_columns_sort_and_sentinel_fallback() {
        use crate::dsl::optimizer::optimize_filter_expr;
        use pvault_core::types::TopologyMode;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;
        use pvault_test_utils::parse_stockholm_stream;
        use std::io::Cursor;
        use std::sync::Arc;

        // Seq 0: Secreted protein with signal peptide ("MKK" + 14*'L' + "AQA" + 30*"ACDEFGHIKLMNPQRSTVWY") -> has_sp = true, tm = 0
        let sp_seq = format!(
            "MKK{}AQA{}",
            "L".repeat(14),
            "ACDEFGHIKLMNPQRSTVWY".repeat(2)
        );
        // Seq 1: Coiled-coil GCN4-like 42-aa heptad repeat -> cc >= 1, tm = 0, has_sp = false
        let cc_seq = "LEQKVEELLSKNYHLENEVARLKKLVGERLEQKVEELLSKNY";
        // Seq 2: Long IDR (260 'S' residues -> longest_idr = 260, saturating u8 sentinel 255 in SoA)
        let idr260_seq = "S".repeat(260);
        // Seq 3: Moderate IDR (40 'G' residues + 20 canonical -> longest_idr = 40)
        let idr40_seq = format!("{}ACDEFGHIKLMNPQRSTVWY", "G".repeat(40));

        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID Topo0\n#=GF AC PF91001.1\nSECRETED_1/1-{} {sp_seq}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID Topo1\n#=GF AC PF91002.1\nCOILED_1/1-{} {cc_seq}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID Topo2\n#=GF AC PF91003.1\nIDR260_1/1-260 {idr260_seq}\n//\n\
             # STOCKHOLM 1.0\n#=GF ID Topo3\n#=GF AC PF91004.1\nIDR40_1/1-60 {idr40_seq}\n//\n",
            sp_seq.len(),
            cc_seq.len(),
        );

        let tmp = tempfile::tempdir().unwrap();
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
        let vault_path = tmp.path().join("rm112_topology.pvault");
        writer.finish(&vault_path).unwrap();
        let reader =
            Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
        let env = crate::dsl::eval::context::ReaderOnlyDslEnv(reader);
        let svc = crate::dsl::eval::DslEval::new(&env);

        let eval = |q: &str| -> Vec<u32> {
            let parsed = FilterExpr::parse(q).unwrap();
            let opt = optimize_filter_expr(&parsed);
            svc.evaluate_filter_expr(&opt.expr)
                .unwrap()
                .iter()
                .collect()
        };

        assert_eq!(eval("has_signal_peptide = true"), vec![0]);
        assert_eq!(
            eval("has_signal_peptide = true AND tm_helices = 0"),
            vec![0]
        );
        assert_eq!(eval("coiled_coils >= 1"), vec![1]);
        assert_eq!(eval("longest_idr >= 30"), vec![2, 3]);
        // Sentinel-splitting query (> 254): Seq 2 has longest_idr = 260 (SoA sentinel 255 -> exact Pass 3A unpack)
        assert_eq!(eval("longest_idr >= 258"), vec![2]);
        assert_eq!(eval("longest_idr >= 265"), Vec::<u32>::new());

        // Verify sorting by longest_idr_desc, tm_helices_desc, coiled_coils_desc
        let spec_idr = MetadataFilterSpec::parse_where(Some("len >= 1"))
            .unwrap()
            .with_page(
                FilterPageRequest::new_interactive(0, Some(10))
                    .with_sort(FilterSortOrder::LongestIdrDesc),
            );
        let rep_idr = svc
            .build_filter_report_from_bitmap(
                svc.evaluate_filter_expr(&spec_idr.expr).unwrap(),
                spec_idr.page,
            )
            .unwrap();
        assert_eq!(rep_idr.summary.records[0].seq_id, 2);
        assert_eq!(rep_idr.summary.records[0].biophysics.longest_idr, 255);
        assert!(
            rep_idr
                .summary
                .records
                .iter()
                .any(|r| r.seq_id == 0 && r.biophysics.has_signal_peptide)
        );
        assert!(
            rep_idr
                .summary
                .records
                .iter()
                .any(|r| r.seq_id == 1 && r.biophysics.coiled_coils >= 1)
        );

        let spec_cc = MetadataFilterSpec::parse_where(Some("len >= 1"))
            .unwrap()
            .with_page(
                FilterPageRequest::new_interactive(0, Some(10))
                    .with_sort(FilterSortOrder::CoiledCoilsDesc),
            );
        let rep_cc = svc
            .build_filter_report_from_bitmap(
                svc.evaluate_filter_expr(&spec_cc.expr).unwrap(),
                spec_cc.page,
            )
            .unwrap();
        assert_eq!(rep_cc.summary.records[0].seq_id, 1);
    }
}
