use super::super::chain_eval::{AuditSuiteRequest, OneDDiagnosticsContext, VaultDepthClass};
use super::super::diagnostics::{AuditedSlice, emit_slice_diagnostics};
use super::super::*;
use super::{TestDiagCode, TestDiagnosticItem, flatten_check_emissions};
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{CanonicalSpan0, ClusterId, ConstructPos1, Residue};
use pvault_query::colabfold::{
    ColabFoldEnvMode, ColabFoldFilterMode, ColabFoldSearchMode, ColabFoldTemplateMode,
    MultimerPairCoverage, ParalogPairingStrategy,
};
use pvault_query::reader::MsaSubsamplingMode;
use pvault_query::service::colabfold::ColabFoldSynthesisOptions;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
pub(crate) use pvault_test_utils::parse_res;
pub(super) use pvault_test_utils::{
    GlobularLobeLayout, LigandContactSpec, StockholmClusterSpec, TestBackboneGeometry,
    TestP3dChainSpec, build_dense_globular_lobe, compact_alpha_hairpin_turn, make_assembly_meta,
    make_biomt_op, make_default_biomt_op, make_lig_contact, mutate_ascii, place_atom_with_cb,
    shift_atoms, synthesize_compact_core_with_extended_tails, synthesize_compact_globular_backbone,
    write_p3d_vault, write_p3d_vault_with_ligands, write_stockholm_pvault,
};
use std::sync::Arc;

pub(super) trait TestP3dChainSpecExt {
    fn build(self) -> pvault_storage::p3d::P3dChainInput;
}

impl TestP3dChainSpecExt for TestP3dChainSpec {
    fn build(self) -> pvault_storage::p3d::P3dChainInput {
        self.try_build().expect("valid synthetic p3d chain")
    }
}

pub(crate) fn test_stub_chain(chain_id: u32, header: &str, seq_len: usize) -> ChainViabilityDto {
    ChainViabilityDto::new_stub(
        chain_id,
        None,
        header.to_owned(),
        seq_len,
        EvidenceCoverageDto::default(),
    )
}

pub(super) fn synthesize_colabfold_with_viability<S: pvault_storage::backend::VaultStorage>(
    svc: &pvault_query::service::VaultService<S>,
    fasta_q: &str,
    mode: ColabFoldSearchMode,
    max_seqs: core::num::NonZeroU32,
    pairing_strategy: ParalogPairingStrategy,
) -> anyhow::Result<AuditedColabFoldBundle> {
    let env_mode = if svc.env_vaults().is_empty() || mode == ColabFoldSearchMode::PairedOnly {
        ColabFoldEnvMode::PrimaryOnly
    } else {
        ColabFoldEnvMode::IncludeEnvDb
    };
    svc.synthesize_colabfold_with_viability_options(
        fasta_q,
        ColabFoldSynthesisOptions {
            mode,
            env_mode,
            template_mode: ColabFoldTemplateMode::M8AndCif,
            max_seqs,
            pairing_strategy,
            pair_coverage: MultimerPairCoverage::default(),
            filter_mode: ColabFoldFilterMode::default(),
            subsampling: MsaSubsamplingMode::default(),
            pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
            template_seed_policy: pvault_query::TemplateSeedPolicy::AllowProjected3DiSeed,
        },
    )
}

pub(super) fn cpos(v: u16) -> ConstructPos1 {
    ConstructPos1::new(v).expect("valid 1-based construct pos")
}

pub(super) fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid 1-based construct span")
}

pub(super) fn make_minimal_chain_dto(residues: &[Residue]) -> ChainViabilityDto {
    let poly = pvault_core::types::PolypeptideSlice::full_length(residues);
    let bio = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(poly);
    let cleavage_profile = pvault_core::biophysics::evaluate_cleavage_and_mature_profile(
        poly,
        ConstructCompartmentIntent::Cytosolic,
    );
    let buffer_audit = pvault_core::biophysics::evaluate_isoelectric_buffer_audit(residues);
    let soluble_core_crop = pvault_core::biophysics::compute_soluble_core_crop(poly);
    let mut ch = ChainViabilityDto::new_stub(
        1,
        None,
        "TEST_CHAIN".to_owned(),
        residues.len(),
        EvidenceCoverageDto::default(),
    );
    ch.cluster_neff = Some(0.0);
    ch.has_signal_peptide = bio.has_signal_peptide;
    ch.signal_peptide_cleavage_pos = soluble_core_crop.signal_peptide_cleavage_pos;
    ch.tm_helices = bio.tm_helices;
    ch.coiled_coils = bio.coiled_coils;
    ch.max_hydro_19 = Some(bio.max_hydro_19);
    ch.gravy = Some(bio.gravy);
    ch.cys_count = bio.cys_count;
    ch.aliphatic_index = Some(bio.aliphatic_index);
    ch.cleavage_profile = Some(cleavage_profile);
    ch.buffer_audit = buffer_audit;
    ch
}

pub(super) fn build_test_chain_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
) -> Vec<TestDiagnosticItem> {
    build_test_chain_diagnostics_with_motifs(chain, intent, &[])
}

pub(super) fn derive_test_biology_class(
    chain: &ChainViabilityDto,
) -> crate::chain_eval::ChainBiologyClass {
    let compartment_flags = crate::chain_eval::biology::CompartmentHintFlags::from_hint_strings(
        &chain.compartment_hints,
    );
    crate::chain_eval::ChainBiologyClass {
        topology: crate::chain_eval::ChainTopologyClass::classify(
            &crate::chain_eval::biology::ChainTopologyClassifyInput {
                tm_helices: chain.tm_helices,
                coiled_coils: chain.coiled_coils,
                residues: &[],
                has_omp_beta_barrel_pdom: false,
                has_omp_beta_barrel_3d: false,
                compartment_flags,
            },
        ),
        signal_peptide: crate::chain_eval::ResolvedSignalPeptide::from_cleavage_pos(
            chain
                .has_signal_peptide
                .then_some(chain.signal_peptide_cleavage_pos)
                .flatten(),
        ),
        ig_class: if chain
            .domains
            .iter()
            .any(|d| crate::linkers_orthologs::is_ig_pfam_family_name(&d.label))
        {
            crate::chain_eval::IgBiologyClass::OtherIgDomain
        } else {
            crate::chain_eval::IgBiologyClass::None
        },
        compartment_flags,
        complexity: crate::chain_eval::SequenceComplexityClass::Normal,
        authoritative_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
        taxonomic_kingdom: crate::chain_eval::TaxonomicKingdom::Unknown,
    }
}

pub(super) fn build_test_chain_diagnostics_with_motifs(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    liability_motifs: &[super::super::chain_eval::StructuredLiabilityMotif],
) -> Vec<TestDiagnosticItem> {
    build_test_chain_diagnostics_with_motifs_and_host(chain, intent, None, liability_motifs)
}

fn derive_test_clade_and_fitness(
    chain: &ChainViabilityDto,
) -> (
    crate::chain_eval::CladeEvalOutcome,
    crate::chain_eval::FitnessEvalOutcome,
) {
    let neff = chain.msa_neff.or(chain.cluster_neff).unwrap_or(0.0);
    if chain.homolog_count >= 2 && neff > 1.5 {
        (
            crate::chain_eval::CladeEvalOutcome::Audited {
                cluster_homologs: chain.homolog_count,
                neff,
                aligned_pct_id: 95.0,
                aligned_span: None,
                unaudited_segments: Vec::new(),
                tradeoff_signal: crate::chain_eval::TradeoffConservationSignal::None,
            },
            chain.construct_fitness.clone().map_or(
                crate::chain_eval::FitnessEvalOutcome::NotApplicable,
                crate::chain_eval::FitnessEvalOutcome::scored_from_summary,
            ),
        )
    } else if chain.homolog_count > 0 {
        (
            crate::chain_eval::CladeEvalOutcome::ShallowClade {
                cluster_homologs: chain.homolog_count,
                neff,
                aligned_pct_id: 95.0,
                reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
            },
            crate::chain_eval::FitnessEvalOutcome::AbstainedShallowClade {
                neff,
                aligned_pct_id: 95.0,
                reason: crate::chain_eval::ShallowCladeReason::SingletonOrLowNeff,
            },
        )
    } else {
        (
            crate::chain_eval::CladeEvalOutcome::NoCluster,
            crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        )
    }
}

pub(super) fn build_test_chain_diagnostics_with_motifs_and_host(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    host: impl Into<Option<pvault_core::biophysics::ExpressionHost>>,
    liability_motifs: &[super::super::chain_eval::StructuredLiabilityMotif],
) -> Vec<TestDiagnosticItem> {
    let host = host.into();
    let (clade_outcome, fitness_outcome) = derive_test_clade_and_fitness(chain);
    let surface_cys_eval = crate::chain_eval::SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        intent,
        &chain.cofactors,
    );
    let policy = crate::AuditPolicyContext::new(intent, host, false);
    let biology = derive_test_biology_class(chain);
    let coord_map = crate::fasta_input::RawToExpressedCoordMap::identity(chain.seq_len);
    flatten_check_emissions(
        &emit_slice_diagnostics(&AuditedSlice {
            chain,
            vault_depth: VaultDepthClass::CuratedReference,
            chain_kind: crate::chain_eval::EvaluatedChainKind::FullProtein,
            policy,
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
            buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
            mature_charge_input: None,
            disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
            suite: AuditSuiteRequest::default(),
            biology,
            one_d_ctx: OneDDiagnosticsContext::default(),
            tm_spans: &[],
            liability_motifs,
            selenocysteine_positions: &[],
            pyrrolysine_positions: &[],
            coord_map: &coord_map,
            parent_domain_slice_span: None,
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            clade_outcome: &clade_outcome,
            fitness_outcome: &fitness_outcome,
            surface_cys_eval: &surface_cys_eval,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            severed_pfam_domain_label: None,
            membrane_zero_tm_policy:
                crate::chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
            vep_skip: crate::diagnostics::VepAuditSkipState::ActiveOrNotApplicable,
            topo_skip: crate::diagnostics::TopoAuditSkipState::ActiveOrNotApplicable,
            pvtopo_leader_evidence: crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
            has_resolved_3d_template: false,
            effective_vep_len: 0,
            vep_model_label: None,
            nmr_afdb_idp_summary: None,
            c_term_kdel_motif: None,
            excised_active_sites: &[],
        })
        .into_emissions(),
        std::slice::from_ref(chain),
    )
}

/// Test-only helper constructing a [`ChainEvaluatedSummary`] from a synthetic [`ChainViabilityDto`]
/// for Stage-4 multimer pairing & cofactor unit tests (`INV-W4-3`).
pub(super) fn summary_from_test_chain(chain: &ChainViabilityDto) -> crate::ChainEvaluatedSummary {
    let biology = derive_test_biology_class(chain);
    let cleavage_mechanism = chain
        .cleavage_profile
        .as_ref()
        .map_or(pvault_core::biophysics::CleavageMechanism::None, |cp| {
            cp.n_cleavage_mechanism
        });
    let (primary_template_source, primary_template_accession) =
        chain.surface_audit.as_ref().map_or_else(
            || (None, chain.primary_template.clone()),
            |s| (s.template_source, s.template_accession.clone()),
        );
    crate::ChainEvaluatedSummary {
        chain_id: chain.chain_id,
        identical_to_chain_id: chain.identical_to_chain_id,
        seq_len: chain.seq_len,
        has_homologous_cluster: chain.cluster_id.is_some(),
        biology,
        cleavage_mechanism,
        primary_template_source,
        primary_template_accession,
        primary_template_p3d_chain_id: None,
        severe_globular_truncation: crate::SevereGlobularTruncationSummary::None,
        has_excised_active_site_or_disulfide: false,
        novelty_reconcile: crate::ChainNoveltyReconcileState::default(),
        truncated_pfam_label: None,
        composite_pdb_domain_count: 0,
        composite_pdb_coverage_pct: 0,
        compartment_hints: chain.compartment_hints.clone(),
        oxidizing_3d_disulfides:
            crate::chain_eval::outcomes::ResolvedDisulfideState::oxidizing_3d_disulfides_from_surface(
                chain.surface_audit.as_ref(),
            ),
        disulfide_redox: crate::chain_eval::outcomes::ResolvedDisulfideState::from_surface(
            chain.surface_audit.as_ref(),
        )
        .disulfide_redox_authority(chain.cys_count),
        cofactors: chain.cofactors.clone(),
        buffer_audit: chain.buffer_audit,
        buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
        covalent_charge_input: None,
        membrane_zero_tm_policy: crate::chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
        topology_predictor_source: pvault_core::biophysics::NtermEvidenceSource::SignalpHmm,
        interchain_disulfide_cys_count: chain
            .surface_audit
            .as_ref()
            .map_or(0, |s| s.interchain_disulfide_cysteines_count),
        template_caveats: Vec::new(),
        cofactor_audit_state: crate::diagnostics::multimer::ChainCofactorAuditState::default(),
    }
}

pub(crate) fn build_synthetic_precomputed_3d(
    chain_residues: &[Residue],
    atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    span: Option<CanonicalSpan0>,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let mut frame0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(chain_residues, &atoms0, None)
            .expect("valid cartesian frame");
    frame0.quality_q = vec![88u8; chain_residues.len()];
    let states_3di = Some(pvault_3d::state3di::extract_3di_sequence(&atoms0));
    pvault_query::service::discovery::PrecomputedCluster3d::new(
        chain_residues.to_vec(),
        pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("valid P3dChainId"),
            },
            structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
            license: None,
            chain_residues: chain_residues.to_vec(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di,
            span,
            full_chain_len: u16::try_from(chain_residues.len()).ok(),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(88),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("AF-Q14118-F1".to_owned()),
            secondary_accession: Some("Q14118".to_owned()),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
            ligand_contacts: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        },
        atoms0,
    )
}

pub(super) fn dag1_human_residues() -> Vec<Residue> {
    const DAG1_HUMAN: &str = concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEA",
        "VPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTLEGL",
        "PLDTDKGVHYISVSATRLGANGSHIPQTSSVFSIEVYPEDHSELQSVRTASPDPGEVVSS",
        "ACAADEPVTVLTVILDADLTKMTPKQRIDLLHRMRSFSEVELHNMKLVPVVNNRLFDMSA",
        "FMAGPGNAKKVVENGALLSWKLGCSLNQNSVPDIHGVEAPAREGAMSAQLGYPVVGWHIA",
        "NKKPPLPKRVRRQIHATPTPVTAIGPPTTAIQEPPSRIVPTPTSPAIAPPTETMAPPVRD",
        "PVPGKPTVTIRTRGAIIQTPTLGPIQPTRVSEAGTTVPGQIRPTMTIPGYVEPTAVATPP",
        "TTTTKKPRVSTPKPATPSTDSTTTTTRRPTKKPRTPRPVPRVTTKVSITRLETASPPTRI",
        "RTTTSGVPRGGEPNQRPELKNHIDRVDAWVGTYFEVKIPSDTFYDHEDTTTDKLKLTLKL",
        "REQQLVGEKSWVQFNSNSQLMYGLPDSSHVGKHEYFMHATDKGGLSAVDAFEIHVHRRPQ",
        "GDRAPARFKAKFVGDPALVLNDIHKKIALVKKLAFAFGDRNCSTITLQNITRGSIVVEWT",
        "NNTLPLEPCPKEQIAGLSRRIAEDDGKPRPAFSNALEPDFKATSITVTGSGSCRHLQFIP",
        "VVPPRRVPSEAPPTEVPDRDPEKSSEDDVYLHTVIPAVVVAAILLIAGIIAMICYRKKRK",
        "GKLTLEDQATFIKKGVPIIFADELDDSKPPPSSSMPLILQEEKAPLPPPEYPNQSVPETT",
        "PLNQDTMGEYTPLRDEDPNAPPYQPPPPFTAPMEGKGSRPKNMTPYRSPPPYVPP"
    );
    DAG1_HUMAN.bytes().filter_map(Residue::from_ascii).collect()
}

pub(super) fn build_polymorphic_audit_test_service() -> (
    tempfile::TempDir,
    VaultService<LocalMmapStorage>,
    Vec<String>,
) {
    use std::fmt::Write as _;

    let base = b"ACDEFGHIKLMNPQRSTVWYACDE";
    let alt_aas = *b"VLISTNQKREDF";
    let mut seqs = Vec::with_capacity(16);
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID PolyAuditFam\n#=GF AC PF09999.1\n");
    for row in 0..16usize {
        let mut s = base.to_vec();
        // Make columns 0..12 polymorphic across members while keeping >= 50% identity for Syncmer/SW homolog hits
        for col in 0..12usize {
            if (row + col) % 3 == 1 {
                s[col] = alt_aas[(row + col) % alt_aas.len()];
            }
        }
        let seq_str = String::from_utf8(s).expect("ascii aa");
        let _ = writeln!(sto, "POLY_{row:02}/1-24 {seq_str}");
        seqs.push(seq_str);
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let reader = write_stockholm_pvault(tmp.path(), "poly_audit", &sto).expect("write vault");
    (tmp, VaultService::new(reader), seqs)
}

pub(super) fn build_wave6_p3d_vault_chain(
    accession: &str,
    seq_str: &str,
    core_range_1based: std::ops::RangeInclusive<usize>,
    span_0based: (u16, u16),
) -> (Vec<Residue>, pvault_storage::p3d::P3dChainInput) {
    let full_res = parse_res(seq_str);
    let s0 = usize::from(span_0based.0);
    let e0 = s0 + usize::from(span_0based.1);
    let modeled_res = full_res[s0..e0].to_vec();
    let core_s0 = core_range_1based
        .start()
        .saturating_sub(1)
        .saturating_sub(s0);
    let core_e0 = core_range_1based.end().saturating_sub(s0);
    let q = (0..modeled_res.len())
        .map(|atom_idx| {
            let construct_pos_1b = s0 + atom_idx + 1;
            if core_range_1based.contains(&construct_pos_1b) {
                88u8
            } else {
                32u8
            }
        })
        .collect();
    let input = TestP3dChainSpec::from_residues(accession, modeled_res)
        .secondary(accession)
        .description(accession)
        .tax_id(3702)
        .span(span_0based.0, span_0based.1)
        .no_resolution()
        .source(pvault_core::types::StructureSource::AfdbSwissProt)
        .geometry(TestBackboneGeometry::CoreWithExtendedTails {
            core_start0: core_s0,
            core_end0_excl: core_e0,
        })
        .quality(88)
        .worst_quality(32)
        .quality_vec(q)
        .build();
    (full_res, input)
}

pub(super) fn scan_and_partition_chain_motifs(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    has_signal_peptide: bool,
    tm_helices: u8,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
    pre_resolved_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
) -> super::super::chain_eval::PartitionedChainMotifs {
    let full_slice = pvault_core::types::PolypeptideSlice::full_length(residues);
    let spine_core = super::super::surface_and_rescue::PrecomputedChainSpineCore::build(
        full_slice,
        pre_resolved_3d,
    );
    let matched_motifs = super::super::chain_eval::scan_sequence_motifs_with_projected_3di(
        full_slice,
        pre_resolved_3d,
        spine_core.projection.as_ref(),
    );
    let atoms0_slice = pre_resolved_3d.map(|p3d| p3d.atoms0.as_slice());
    let cp = pvault_core::biophysics::evaluate_cleavage_and_mature_profile(full_slice, intent);
    let sp_cleavage_pos =
        pvault_core::biophysics::compute_soluble_core_crop(full_slice).signal_peptide_cleavage_pos;
    let ctx = super::super::chain_eval::ContextualMotifContext {
        construct_slice: full_slice,
        intent,
        has_signal_peptide,
        sp_cleavage_pos,
        tm_helices,
        target_core_bounds: cp.target_core_span,
        mature_span: cp.mature_span,
        topology_spans,
        atoms0: atoms0_slice,
        gap_runs: pre_resolved_3d.map_or(&[], |p3d| {
            p3d.resolved_3d.ensemble.state0.gap_runs.as_slice()
        }),
        projection: spine_core.projection.as_ref(),
        refuted_3d_metal_spans: &spine_core.refuted_3d_metal_spans,
        ..super::super::chain_eval::ContextualMotifContext::default()
    };
    let mut out = super::super::chain_eval::partition_chain_motifs(&matched_motifs, &ctx);
    if let Some(p3d) = pre_resolved_3d {
        for &cf in &p3d.resolved_3d.bound_cofactors {
            if let Some(ann) =
                super::super::chain_eval::holo_propagate::annotation_from_verified_3d_code(cf)
                && !out.cofactors.iter().any(|c| c.label == ann.label)
            {
                out.cofactors.push(ann);
            }
        }
    }
    out
}

// =============================================================================
// Unified Test Fixtures, Builders & Canonical Protein Sequences (PR 5A)
// =============================================================================

pub(super) const CANONICAL_EGFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);
pub(super) const CANONICAL_T4L: &str = concat!(
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILR",
    "NAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDA",
    "YKNL"
);
pub(super) const CANONICAL_MBP: &str = concat!(
    "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEIT",
    "PDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPL",
    "IAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKV",
    "NYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAAT",
    "MENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTRITK"
);
pub(super) const CANONICAL_GST: &str = concat!(
    "MSPILGYWKIKGLVQPTRLLLEYLEEKYEEHLYERDEGDKWRNKKFELGLEFPNLPYYIDGDVKLTQSMAIIRYIADKHN",
    "MLGGCPKERAEISMLEGAVLDIRYGVSRIAYSKDFETLKVDFLSKLPEMLKMFEDRLCHKTYLNGDHVTHPDFMLYDALD",
    "VVLYMDPMCLDAFPKLVCFKKRIEAIPQIDKYLKSSKYIAWPLQGWQATFGGGDHPPK"
);
pub(super) const CANONICAL_SUMO: &str = concat!(
    "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPED",
    "LDMEDNDIIEAHREQIGG"
);
pub(super) const SYUA_HUMAN_WT: &str = concat!(
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQK",
    "TVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
);
pub(super) const P04002_ANTIFREEZE: &str =
    "MALSLFTVGQLIFLFWTMRITEASPDPAAKAAPAAAAAPAAAAPAAAAPAAAATAAAATAAAATAAAATAAAATAAAKAA";
pub(super) const CANONICAL_CAH2_260: &str = concat!(
    "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLK",
    "GGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVV",
    "DVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELM",
    "VDNWRPAQPLKNRQIKASFK"
);
pub(super) const INS_HUMAN_110: &str = concat!(
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPL",
    "ALEGSLQKRGIVEQCCTSICSLYQLENYCN"
);
pub(super) const KRAS_188: &str = concat!(
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLC",
    "VFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLV",
    "REIRKHKEKMSKDGKKKKKKSKTKCVIM"
);
pub(super) const TRASTUZUMAB_VH: &str = concat!(
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAY",
    "LQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
);
pub(super) const TRASTUZUMAB_VL: &str = concat!(
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQP",
    "EDFATYYCQQHYTTPPTFGQGTKVEIK"
);
pub(super) const CAMELID_VHH: &str = concat!(
    "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVY",
    "LQMNSLKPEDTAVYYCAADRGSYYSDYWGQGTQVTVSS"
);

pub(super) fn nz16(v: u16) -> core::num::NonZeroU16 {
    core::num::NonZeroU16::new(v).expect("non-zero u16")
}

pub(super) fn mk_domain_span(
    start: u16,
    end: u16,
    source: ConstructDomainSource,
    label: &str,
) -> ConstructDomainSpanDto {
    ConstructDomainSpanDto {
        span: cspan(start, end),
        source,
        label: label.to_owned(),
    }
}

pub(super) fn mk_pfam_domain_span(label: &str, start: u16, end: u16) -> ConstructDomainSpanDto {
    mk_domain_span(start, end, ConstructDomainSource::PfamPdom, label)
}

pub(super) fn topo_span(
    kind: pvault_core::biophysics::TopologySpanKind,
    s: u16,
    e: u16,
    peak_score: f32,
) -> pvault_core::biophysics::TopologySpanDto {
    pvault_core::biophysics::TopologySpanDto {
        kind,
        span: cspan(s, e),
        peak_score,
        provenance: None,
        heptad_stutters: None,
    }
}

pub(super) fn make_minimal_report(chains: Vec<ChainViabilityDto>) -> ConstructAuditReportDto {
    let evidence_coverage =
        EvidenceCoverageDto::rollup_min(chains.iter().map(|c| c.evidence_coverage));
    ConstructAuditReportDto {
        vault: None,
        evidence_coverage,
        detected_conflicts: 0,
        observation_count: 0,
        skipped_count: 0,
        intent: ConstructCompartmentIntent::Cytosolic,
        host: None,
        novelty_status: ConstructNoveltyStatus::None,
        paired_species_count: 0,
        operon_pair_count: 0,
        compartment_conflict: false,
        compartment_summary: String::new(),
        complex_buffer_audit: None,
        covalent_complex_components: Vec::new(),
        cofactors: Vec::new(),
        shared_pdb_assemblies: Vec::new(),
        conflicts: Vec::new(),
        observations: Vec::new(),
        skipped: Vec::new(),
        chains,
        batch_leaderboard_meta: None,
        batch_leaderboard: None,
        dms_window: None,
        dna: None,
        ..ConstructAuditReportDto::default()
    }
}

pub(super) fn write_tiny_pvvep07_model(
    dir: &std::path::Path,
) -> Arc<pvault_query::service::MappedPvvepModel> {
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("mkdir models");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        fusion_indel_phys3d_alpha: 1.0,
        ..SyntheticPvvep08Spec::default()
    });
    let path = models_dir.join(pvault_query::service::CANONICAL_VEP_MODEL_FILENAME);
    std::fs::write(&path, buf.as_bytes()).expect("write synthetic pvvep08");
    Arc::new(pvault_query::service::MappedPvvepModel::open(&path).expect("open synthetic pvvep08"))
}

pub(crate) fn write_tiny_pvtopo01_model(
    dir: &std::path::Path,
) -> Arc<pvault_query::service::MappedPvTopoModel> {
    use pvault_core::biophysics::pvtopo::build_synthetic_pvtopo05_buf;
    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("mkdir models");
    let buf =
        build_synthetic_pvtopo05_buf(1, 32, 1, &[1], [1.0; 4]).expect("build synthetic pvtopo05");
    let path = models_dir.join(pvault_query::service::CANONICAL_TOPO_MODEL_FILENAME);
    std::fs::write(&path, buf.as_bytes()).expect("write synthetic pvtopo05");
    Arc::new(
        pvault_query::service::MappedPvTopoModel::open(&path).expect("open synthetic pvtopo05"),
    )
}

pub(super) fn make_deep_cluster_sto(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    StockholmClusterSpec::deep_audit_fixtures(fam_id, centroid_acc, centroid_seq, protected_cols0)
        .build()
}

pub(crate) struct TestVaultHandle {
    pub(super) _tmp: tempfile::TempDir,
    pub(crate) service: VaultService<LocalMmapStorage>,
}

impl std::ops::Deref for TestVaultHandle {
    type Target = VaultService<LocalMmapStorage>;

    fn deref(&self) -> &Self::Target {
        &self.service
    }
}

pub(crate) struct TestVaultBuilder {
    sto_chunks: Vec<String>,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
    pub(super) prewarm_p3d_join: bool,
    attach_minimal_tax: bool,
}

impl TestVaultBuilder {
    pub(crate) fn new() -> Self {
        Self {
            sto_chunks: Vec::new(),
            p3d_chains: Vec::new(),
            prewarm_p3d_join: true,
            attach_minimal_tax: false,
        }
    }

    pub(super) fn with_minimal_tax(mut self) -> Self {
        self.attach_minimal_tax = true;
        self
    }

    pub(super) fn stockholm(mut self, sto: impl Into<String>) -> Self {
        self.sto_chunks.push(sto.into());
        self
    }

    pub(crate) fn single_seq_cluster(mut self, fam_id: &str, acc: &str, seq: &str) -> Self {
        self.sto_chunks.push(format!(
            "# STOCKHOLM 1.0\n#=GF ID {fam_id}\n{acc} {seq}\n//\n"
        ));
        self
    }

    pub(super) fn cluster_with_members(mut self, fam_id: &str, members: &[(&str, &str)]) -> Self {
        use std::fmt::Write as _;
        let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
        for &(acc, seq) in members {
            let _ = writeln!(sto, "{acc} {seq}");
        }
        sto.push_str("//\n");
        self.sto_chunks.push(sto);
        self
    }

    pub(super) fn deep_cluster(
        mut self,
        fam_id: &str,
        centroid_acc: &str,
        centroid_seq: &str,
        protected_cols0: &[usize],
    ) -> Self {
        self.sto_chunks.push(make_deep_cluster_sto(
            fam_id,
            centroid_acc,
            centroid_seq,
            protected_cols0,
        ));
        self
    }

    pub(super) fn p3d_chain(mut self, chain: pvault_storage::p3d::P3dChainInput) -> Self {
        self.p3d_chains.push(chain);
        self
    }

    pub(super) fn p3d_chains(
        mut self,
        chains: impl IntoIterator<Item = pvault_storage::p3d::P3dChainInput>,
    ) -> Self {
        self.p3d_chains.extend(chains);
        self
    }

    pub(crate) fn build(self) -> TestVaultHandle {
        let tmp = tempfile::tempdir().expect("tempdir");
        let sto = self.sto_chunks.concat();
        let mut reader = write_stockholm_pvault(tmp.path(), "test", &sto).expect("write vault");
        if self.attach_minimal_tax {
            let taxdump = tmp.path().join("taxdump");
            std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
            std::fs::write(
                taxdump.join("nodes.dmp"),
                "1\t|\t1\t|\tno rank\t|\n2\t|\t1\t|\tsuperkingdom\t|\n562\t|\t2\t|\tspecies\t|\n2759\t|\t1\t|\tsuperkingdom\t|\n9606\t|\t2759\t|\tspecies\t|\n",
            )
            .expect("nodes.dmp");
            std::fs::write(
                taxdump.join("names.dmp"),
                "1\t|\troot\t|\t\t|\tscientific name\t|\n2\t|\tBacteria\t|\t\t|\tscientific name\t|\n562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
            )
            .expect("names.dmp");
            let tax_path = tmp.path().join("tax.pvtax");
            pvault_storage::taxonomy::TaxPvtaxBuilder::build_to_file(
                &pvault_storage::taxonomy::TaxonomyInputSource::detect(&taxdump).expect("detect"),
                &tax_path,
                "2026_12",
            )
            .expect("build pvtax");
            let pvtax = std::sync::Arc::new(
                pvault_storage::taxonomy::TaxPvtaxView::open(
                    &tax_path,
                    pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
                )
                .expect("open pvtax"),
            );
            std::sync::Arc::get_mut(&mut reader)
                .expect("unique reader")
                .set_taxonomy(pvtax);
        }
        let service = if self.p3d_chains.is_empty() {
            VaultService::new(reader)
        } else {
            let p3d = write_p3d_vault(tmp.path(), "test", self.p3d_chains).expect("write p3d");
            let svc = VaultService::new(reader).with_structure_vault(p3d);
            if self.prewarm_p3d_join {
                svc.prewarm_p3d_join_index();
            }
            svc
        };
        TestVaultHandle { _tmp: tmp, service }
    }
}

pub(super) fn has_code(diags: &[TestDiagnosticItem], code: impl Into<TestDiagCode>) -> bool {
    let code = code.into();
    diags.iter().any(|d| d.code == code)
}

pub(super) fn find_code(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
) -> Option<&TestDiagnosticItem> {
    let code = code.into();
    diags.iter().find(|d| d.code == code)
}

pub(super) fn assert_has_code(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
    ctx: &str,
) {
    let code = code.into();
    assert!(
        has_code(diags, code),
        "{ctx}: expected diagnostic {} in {:?}",
        code.as_str(),
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

pub(super) fn assert_no_code(
    diags: &[TestDiagnosticItem],
    code: impl Into<TestDiagCode>,
    ctx: &str,
) {
    let code = code.into();
    assert!(
        !has_code(diags, code),
        "{ctx}: unexpected diagnostic {} in {:?}",
        code.as_str(),
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

fn assert_coherent_ledger_and_caveats(rep: &ConstructAuditReportDto, ctx: &str) {
    match rep.audit_scope {
        crate::audit_ledger::AuditScope::SingleConstructFull => {
            assert_eq!(
                rep.chains.len(),
                1,
                "{ctx}: SingleConstructFull requires chains.len() == 1, got {}",
                rep.chains.len()
            );
        }
        crate::audit_ledger::AuditScope::MultimerConstructFull => {
            assert!(
                rep.chains.len() >= 2,
                "{ctx}: MultimerConstructFull requires chains.len() >= 2, got {}",
                rep.chains.len()
            );
        }
        _ => {}
    }
    assert_eq!(
        rep.audit_checks.quaternary_and_assembly.is_some(),
        rep.chains.len() >= 2,
        "{ctx}: quaternary_and_assembly presence must match chains.len() >= 2 (chains={})",
        rep.chains.len()
    );
    for modality in crate::audit_ledger::AuditCheckModality::ALL {
        let Some(status) = rep.audit_checks.get(modality) else {
            let has_skip = rep
                .skipped
                .iter()
                .any(|s| crate::audit_ledger::skipped_ledger_modality(s.code) == modality);
            assert!(
                !has_skip,
                "{ctx}: absent modality {modality:?} must not have skipped[] witness: {:?}",
                rep.skipped
            );
            continue;
        };
        let has_skip = rep
            .skipped
            .iter()
            .any(|s| crate::audit_ledger::skipped_ledger_modality(s.code) == modality);
        if matches!(
            status,
            crate::audit_ledger::AuditCheckStatus::Partial
                | crate::audit_ledger::AuditCheckStatus::NotEvaluated
        ) {
            assert!(
                has_skip,
                "{ctx}: modality {modality:?} is {status:?} without matching skipped[] witness: {:?}",
                rep.skipped
            );
        }
        if has_skip {
            assert!(
                matches!(
                    status,
                    crate::audit_ledger::AuditCheckStatus::Conflict
                        | crate::audit_ledger::AuditCheckStatus::Partial
                        | crate::audit_ledger::AuditCheckStatus::NotEvaluated
                ),
                "{ctx}: modality {modality:?} has skipped[] witness but ledger status is {status:?}"
            );
        }
    }
    let has_surface_skip = rep
        .skipped
        .iter()
        .any(|s| s.code == crate::AuditSkippedCode::Surface3dSkipped);
    let caveat_skip = rep
        .skipped
        .iter()
        .find(|s| s.code == crate::AuditSkippedCode::TemplateCaveatSkipped);
    if let Some(skip) = caveat_skip {
        assert!(
            !rep.template_caveats.is_empty(),
            "{ctx}: TEMPLATE_CAVEAT_SKIPPED emitted with empty root template_caveats[]"
        );
        let expected_joined = rep
            .template_caveats
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let expected_reason = format!(
            "3D surface/disulfide evaluation is partial due to construct template caveat(s): {expected_joined}."
        );
        assert_eq!(
            skip.reason, expected_reason,
            "{ctx}: TEMPLATE_CAVEAT_SKIPPED diverged from root template_caveats[]"
        );
    } else if !rep.template_caveats.is_empty() && !has_surface_skip {
        panic!(
            "{ctx}: non-empty template_caveats {:?} without Surface3dSkipped or TEMPLATE_CAVEAT_SKIPPED",
            rep.template_caveats
        );
    }
}

pub(crate) fn assert_coherent(rep: &ConstructAuditReportDto, ctx: &str) {
    assert_eq!(
        rep.detected_conflicts,
        rep.conflicts.len(),
        "{ctx}: detected_conflicts mismatch"
    );
    assert_eq!(
        rep.observation_count,
        rep.observations.len(),
        "{ctx}: observation_count mismatch"
    );
    assert_eq!(
        rep.skipped_count,
        rep.skipped.len(),
        "{ctx}: skipped_count mismatch"
    );
    let exp_partial = rep.audit_checks.partial_checks();
    let exp_not_eval = rep.audit_checks.not_evaluated_checks();
    assert_eq!(
        rep.partial_checks, exp_partial,
        "{ctx}: partial_checks mismatch"
    );
    assert_eq!(
        rep.not_evaluated_checks, exp_not_eval,
        "{ctx}: not_evaluated_checks mismatch"
    );
    assert!(
        rep.skipped_count >= rep.partial_checks.saturating_add(rep.not_evaluated_checks),
        "{ctx}: skipped_count ({}) must be >= partial_checks ({}) + not_evaluated_checks ({})",
        rep.skipped_count,
        rep.partial_checks,
        rep.not_evaluated_checks
    );
    assert_coherent_ledger_and_caveats(rep, ctx);
    // A8 #1: single-chain monomers must never emit MULTIMER_PAIRING_SKIPPED.
    if rep.chains.len() == 1 {
        assert!(
            !rep.skipped
                .iter()
                .any(|s| s.code == crate::AuditSkippedCode::MultimerPairingSkipped),
            "{ctx}: single-chain monomer must not emit MULTIMER_PAIRING_SKIPPED: {:?}",
            rep.skipped
        );
    }
    // A1: EXCISED_METAL_OR_CATALYTIC_SITE forbids complex-level or same-chain COFACTOR_CHECK_SKIPPED.
    for conflict in rep
        .conflicts
        .iter()
        .filter(|c| c.code == crate::AuditConflictCode::ExcisedMetalOrCatalyticSite)
    {
        assert!(
            !rep.skipped.iter().any(|s| {
                s.code == crate::AuditSkippedCode::CofactorCheckSkipped
                    && (s.chain_id.is_none() || s.chain_id == conflict.chain_id)
            }),
            "{ctx}: EXCISED_METAL_OR_CATALYTIC_SITE (chain {:?}) contradicts COFACTOR_CHECK_SKIPPED: {:?}",
            conflict.chain_id,
            rep.skipped
        );
    }
    // A8 #4: partial 3D coverage must surface disulfides_and_surface_3d in {Partial, Conflict}.
    if rep.evidence_coverage.structure_3d == crate::dto::Structure3dCoverageTier::Partial {
        assert!(
            matches!(
                rep.audit_checks.disulfides_and_surface_3d,
                crate::audit_ledger::AuditCheckStatus::Partial
                    | crate::audit_ledger::AuditCheckStatus::Conflict
            ),
            "{ctx}: evidence_coverage.structure_3d == Partial requires disulfides_and_surface_3d in {{Partial, Conflict}}, got {:?}",
            rep.audit_checks.disulfides_and_surface_3d
        );
    }
    assert_cofactor_tier_invariants(&rep.cofactors, &format!("{ctx} report.cofactors"));
    assert_coherent_chains_and_dna(rep, ctx);
    assert_coherent_finding_spans(rep, ctx);
}

fn assert_cofactor_tier_invariants(cofs: &[crate::dto::CofactorAnnotationDto], scope: &str) {
    for c in cofs {
        if c.cofactor_class == pvault_core::types::CofactorClass::SmallMoleculeLigandOrInhibitor {
            assert!(
                c.tier == crate::dto::CofactorEvidenceTier::SmallMoleculeOrInhibitor
                    && c.verified_3d
                    && c.provenance == crate::dto::CofactorProvenance::PdbHolo
                    && c.in_primary_template,
                "{scope}: SmallMoleculeLigandOrInhibitor '{}' has invalid tier/provenance: {:?}",
                c.label,
                c.tier
            );
        }
        if c.tier == crate::dto::CofactorEvidenceTier::LowOccupancyOrUnvettedMetal {
            assert!(
                c.verified_3d
                    && c.provenance == crate::dto::CofactorProvenance::PdbHolo
                    && c.in_primary_template,
                "{scope}: LowOccupancyOrUnvettedMetal '{}' must be verified_3d PdbHolo in_primary_template",
                c.label
            );
        }
    }
}

fn assert_coherent_chains_and_dna(rep: &ConstructAuditReportDto, ctx: &str) {
    for ch in &rep.chains {
        if rep.intent == pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic {
            assert!(
                ch.nglyc_sequon_spans.is_empty(),
                "{ctx}: Cytosolic chain #{} must omit nglyc_sequon_spans, got {:?}",
                ch.chain_id,
                ch.nglyc_sequon_spans
            );
        }
        assert_cofactor_tier_invariants(&ch.cofactors, &format!("{ctx} chain #{}", ch.chain_id));
        if let Some(ref surf) = ch.surface_audit {
            // Disjoint unmodeled_3d_spans vs modeled 3D cysteines (INV-W9-CYS-DISJOINT-5).
            for sp in &ch.unmodeled_3d_spans {
                let s1 = sp.start_1based();
                let e1 = sp.end_1based();
                for p in &surf.disulfide_pairs {
                    assert!(
                        !(s1..=e1).contains(&p.res_i_1based.get())
                            && !(s1..=e1).contains(&p.res_j_1based.get()),
                        "{ctx}: disulfide pair {p:?} overlaps unmodeled_3d_span {sp:?}"
                    );
                }
                for fc in &surf.exposed_free_cysteines {
                    assert!(
                        !(s1..=e1).contains(&fc.residue_1based.get()),
                        "{ctx}: exposed free cys {fc:?} overlaps unmodeled_3d_span {sp:?}"
                    );
                }
                for mc in &surf.metal_coordinated_residues {
                    assert!(
                        !(s1..=e1).contains(&mc.get()),
                        "{ctx}: metal residue {mc:?} overlaps unmodeled_3d_span {sp:?}"
                    );
                }
            }
            if surf.mature_cys_count > 0 {
                let accounted = surf
                    .disulfide_pairs_total_count
                    .saturating_mul(2)
                    .saturating_add(surf.interchain_disulfide_cysteines_count)
                    .saturating_add(surf.metal_coordinated_cysteines_count)
                    .saturating_add(surf.exposed_free_cysteines_total_count)
                    .saturating_add(surf.buried_free_cysteines_count)
                    .saturating_add(surf.abstained_free_cysteines_count)
                    .saturating_add(surf.unmodeled_mature_cys_count);
                assert_eq!(
                    accounted, surf.mature_cys_count,
                    "{ctx}: chain #{} 7-bucket cysteine conservation violated: accounted={accounted} != mature_cys_count={}",
                    ch.chain_id, surf.mature_cys_count
                );
            }
            if ch.evidence_coverage.structure_3d == crate::dto::Structure3dCoverageTier::Full
                && let Some(t_cov) = surf.template_target_coverage_pct
            {
                assert!(
                    t_cov >= 80 && surf.template_coverage_pct.unwrap_or(0) >= 80,
                    "{ctx}: chain #{} structure_3d=Full requires bidirectional >=80% cov (q={:?}, t={t_cov})",
                    ch.chain_id,
                    surf.template_coverage_pct
                );
            }
        }
    }
    // DNA finalizer consistency (`INV-W9-DNA-FINALIZER-10`, `INV-W12-UNANCHORED-AND-VEP-HONESTY-6`).
    if let Some(ref dna) = rep.dna {
        for ch_dna in &dna.chains {
            if let Some(ref opt) = ch_dna.optimization {
                let rep_id = rep.representative_chain_id(ch_dna.chain_id);
                let has_any_conflict = rep.conflicts.iter().any(|c| {
                    c.affects_chain(ch_dna.chain_id)
                        || c.affects_chain(rep_id)
                        || (c.chain_id.is_none() && c.chain_ids.is_empty())
                });
                if has_any_conflict {
                    assert!(
                        !opt.after_qc.synthesis_ready,
                        "{ctx}: chain #{} has active conflict(s) but synthesis_ready=true",
                        ch_dna.chain_id
                    );
                }
            }
        }
    }
}

fn assert_coherent_finding_spans(rep: &ConstructAuditReportDto, ctx: &str) {
    let check_spans = |cid: Option<u32>, spans: &[ConstructSpan1], code_str: &str| {
        assert!(
            spans.len() <= MAX_FINDING_SPANS,
            "{ctx}: finding {code_str} exceeded MAX_FINDING_SPANS"
        );
        if let Some(cid) = cid
            && let Some(ch) = rep.chains.iter().find(|c| c.chain_id == cid)
        {
            for &sp in spans {
                assert!(
                    usize::from(sp.end_1based()) <= ch.seq_len,
                    "{ctx}: finding {code_str} span {sp:?} exceeds chain #{cid} len {}",
                    ch.seq_len
                );
            }
        }
    };
    for c in &rep.conflicts {
        check_spans(c.chain_id, &c.spans, c.code.as_str());
    }
    for o in &rep.observations {
        check_spans(o.chain_id, &o.spans, o.code.as_str());
    }
}

pub(crate) fn make_pdb_hit(chain_id: u32, acc: &str, len: u16) -> P3dStructuralSearchHitDto {
    let l = len.max(1);
    P3dStructuralSearchHitDto {
        chain_id,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        description: "desc".to_owned(),
        tax_id: None,
        span_len: l,
        mean_plddt: None,
        mean_b_factor: Some(18.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 500,
        bit_score: 240.0,
        e_value: 1e-40,
        pct_id_1d: 100,
        pct_id_3di: 95,
        cov_query: 100,
        cov_target: 100,
        query_span: cspan(1, l),
        target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, l).expect("span"),
        aln_len: u32::from(l),
        matches_1d: l,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{l}M"),
        tm_score: Some(0.95),
        tm_score_query: None,
        superposed_rmsd_angstroms: Some(0.5),
        lddt: Some(0.95),
        fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::SameGlobalFold),
        fold_probability: Some(0.99),
    }
}

pub(super) fn default_stub_chain(header: &str, seq_len: usize) -> ChainViabilityDto {
    ChainViabilityDto::new_stub(
        1,
        None,
        header.to_owned(),
        seq_len,
        EvidenceCoverageDto::default(),
    )
}

pub(super) fn default_surface_audit() -> ChainSurfaceAuditDto {
    ChainSurfaceAuditDto {
        folded_surface_residues_count: 60,
        ..ChainSurfaceAuditDto::default()
    }
}

pub(super) fn open_sto_vault(sto: &str) -> TestVaultHandle {
    TestVaultBuilder::new().stockholm(sto).build()
}

pub(super) fn open_sto_p3d_vault_unwarmed(
    sto: &str,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
) -> TestVaultHandle {
    let mut b = TestVaultBuilder::new()
        .stockholm(sto)
        .p3d_chains(p3d_chains);
    b.prewarm_p3d_join = false;
    b.build()
}

pub(super) fn assert_has_conflict(
    rep: &ConstructAuditReportDto,
    code: AuditConflictCode,
    ctx: &str,
) {
    assert!(
        rep.conflicts.iter().any(|c| c.code == code),
        "{ctx}: expected conflict {} in {:?}",
        code.as_str(),
        rep.conflicts
            .iter()
            .map(|c| c.code.as_str())
            .collect::<Vec<_>>()
    );
}

pub(super) fn assert_no_conflict(
    rep: &ConstructAuditReportDto,
    code: AuditConflictCode,
    ctx: &str,
) {
    assert!(
        !rep.conflicts.iter().any(|c| c.code == code),
        "{ctx}: unexpected conflict {} in {:?}",
        code.as_str(),
        rep.conflicts
            .iter()
            .map(|c| c.code.as_str())
            .collect::<Vec<_>>()
    );
}

pub(super) fn assert_has_observation(
    rep: &ConstructAuditReportDto,
    code: AuditObservationCode,
    ctx: &str,
) {
    assert!(
        rep.observations.iter().any(|o| o.code == code),
        "{ctx}: expected observation {} in {:?}",
        code.as_str(),
        rep.observations
            .iter()
            .map(|o| o.code.as_str())
            .collect::<Vec<_>>()
    );
}

pub(super) fn assert_no_observation(
    rep: &ConstructAuditReportDto,
    code: AuditObservationCode,
    ctx: &str,
) {
    assert!(
        !rep.observations.iter().any(|o| o.code == code),
        "{ctx}: unexpected observation {} in {:?}",
        code.as_str(),
        rep.observations
            .iter()
            .map(|o| o.code.as_str())
            .collect::<Vec<_>>()
    );
}

pub(super) fn has_code_str(diags: &[TestDiagnosticItem], code: &str) -> bool {
    diags.iter().any(|d| d.code.as_str() == code)
}

pub(super) fn assert_has_code_str(diags: &[TestDiagnosticItem], code: &str, ctx: &str) {
    assert!(
        has_code_str(diags, code),
        "{ctx}: expected diagnostic {code} in {:?}",
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

pub(super) fn assert_no_code_str(diags: &[TestDiagnosticItem], code: &str, ctx: &str) {
    assert!(
        !has_code_str(diags, code),
        "{ctx}: unexpected diagnostic {code} in {:?}",
        diags.iter().map(|d| d.code.as_str()).collect::<Vec<_>>()
    );
}

pub(super) fn audit_fasta(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
) -> ConstructAuditReportDto {
    svc.audit_construct(&ConstructAuditQuery::new(fasta))
        .expect("audit_construct")
}

pub(super) fn audit_with_intent(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    intent: ConstructCompartmentIntent,
) -> ConstructAuditReportDto {
    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = intent;
    svc.audit_construct(&q).expect("audit_construct")
}

pub(super) fn default_transitive_hit(
    cluster_id: u32,
    len: u16,
) -> pvault_query::reader::TransitiveClusterHit {
    let l = len.max(1);
    pvault_query::reader::TransitiveClusterHit {
        cluster_id: ClusterId::new(cluster_id).expect("cid"),
        centroid_seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
        centroid_len: l,
        member_count: 10,
        alignment_score: 500,
        bit_score: 200.0,
        e_value: 1e-30,
        aln_len: u32::from(l),
        matches_1d: l,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{l}M"),
        cov_query: 100,
        cov_target: 100,
        pct_id_aligned: 100,
        pct_id_to_query: 100,
        core_pct_id: 100,
        query_span: cspan(1, l),
        centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(1, l).expect("cspan"),
        query_to_centroid: pvault_core::types::SequenceDelta {
            start_pos: 0,
            ops: vec![pvault_core::types::DeltaOp::Match { len: nz16(l) }],
        },
    }
}

pub(super) fn build_service_in_dir(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
    prewarm: bool,
) -> VaultService<LocalMmapStorage> {
    let reader = write_stockholm_pvault(dir, "test", sto).expect("write vault");
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d = write_p3d_vault(dir, "test", p3d_chains).expect("write p3d");
    let svc = VaultService::new(reader).with_structure_vault(p3d);
    if prewarm {
        svc.prewarm_p3d_join_index();
    }
    svc
}

pub(super) fn default_motif_ctx(
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
) -> super::super::chain_eval::ContextualMotifContext<'_> {
    super::super::chain_eval::ContextualMotifContext {
        construct_slice,
        intent,
        ..super::super::chain_eval::ContextualMotifContext::default()
    }
}

pub(super) struct TestDiagFixtureSpec<'a> {
    pub(super) chain: &'a ChainViabilityDto,
    pub(super) vault_name: Option<&'a str>,
    pub(super) chain_kind: crate::chain_eval::EvaluatedChainKind,
    pub(super) intent: ConstructCompartmentIntent,
    pub(super) host: Option<pvault_core::biophysics::ExpressionHost>,
    pub(super) stoichiometry: crate::chain_eval::ComplexStoichiometryKind,
    pub(super) suite: AuditSuiteRequest,
    pub(super) biology: Option<crate::chain_eval::ChainBiologyClass>,
    pub(super) one_d_ctx: OneDDiagnosticsContext,
    pub(super) buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask,
    pub(super) tm_spans: Vec<ConstructSpan1>,
    pub(super) liability_motifs: &'a [super::super::chain_eval::StructuredLiabilityMotif],
    pub(super) selenocysteine_positions: &'a [ConstructPos1],
    pub(super) pyrrolysine_positions: &'a [ConstructPos1],
    pub(super) bayesian_evidence: crate::chain_eval::ChainBayesianEvidence,
    pub(super) clade_outcome: Option<crate::chain_eval::CladeEvalOutcome>,
    pub(super) fitness_outcome: Option<crate::chain_eval::FitnessEvalOutcome>,
    pub(super) surface_cys_eval: Option<crate::chain_eval::SurfaceCysEval>,
    pub(super) pvtopo_leader_evidence: crate::diagnostics::PvTopoLeaderEvidence,
}

impl<'a> TestDiagFixtureSpec<'a> {
    pub(super) fn new(chain: &'a ChainViabilityDto) -> Self {
        Self {
            chain,
            vault_name: None,
            chain_kind: crate::chain_eval::EvaluatedChainKind::FullProtein,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: None,
            stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
            suite: AuditSuiteRequest::default(),
            biology: None,
            one_d_ctx: OneDDiagnosticsContext::default(),
            buffer_ionizable_ambiguous: pvault_core::biophysics::IonizableAmbiguousMask::EMPTY,
            tm_spans: Vec::new(),
            liability_motifs: &[],
            selenocysteine_positions: &[],
            pyrrolysine_positions: &[],
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            clade_outcome: None,
            fitness_outcome: None,
            surface_cys_eval: None,
            pvtopo_leader_evidence: crate::diagnostics::PvTopoLeaderEvidence::Unavailable,
        }
    }

    pub(super) fn intent(mut self, intent: ConstructCompartmentIntent) -> Self {
        self.intent = intent;
        self
    }

    pub(super) fn host(
        mut self,
        host: impl Into<Option<pvault_core::biophysics::ExpressionHost>>,
    ) -> Self {
        self.host = host.into();
        self
    }

    pub(super) fn pyrrolysine(mut self, pos: &'a [ConstructPos1]) -> Self {
        self.pyrrolysine_positions = pos;
        self
    }

    pub(super) fn vault_name(mut self, name: Option<&'a str>) -> Self {
        self.vault_name = name;
        self
    }

    pub(super) fn chain_kind(mut self, kind: crate::chain_eval::EvaluatedChainKind) -> Self {
        self.chain_kind = kind;
        self
    }

    pub(super) fn stoichiometry(
        mut self,
        stoich: crate::chain_eval::ComplexStoichiometryKind,
    ) -> Self {
        self.stoichiometry = stoich;
        self
    }

    pub(super) fn biology(mut self, bio: crate::chain_eval::ChainBiologyClass) -> Self {
        self.biology = Some(bio);
        self
    }

    pub(super) fn clade(mut self, c: crate::chain_eval::CladeEvalOutcome) -> Self {
        self.clade_outcome = Some(c);
        self
    }

    pub(super) fn fitness(mut self, f: crate::chain_eval::FitnessEvalOutcome) -> Self {
        self.fitness_outcome = Some(f);
        self
    }

    pub(super) fn surface_cys(mut self, sc: crate::chain_eval::SurfaceCysEval) -> Self {
        self.surface_cys_eval = Some(sc);
        self
    }

    pub(super) fn pvtopo_leader(mut self, ev: crate::diagnostics::PvTopoLeaderEvidence) -> Self {
        self.pvtopo_leader_evidence = ev;
        self
    }

    pub(super) fn emit_raw(self) -> Vec<crate::diagnostics::CheckEmission> {
        let (def_clade, def_fit) = derive_test_clade_and_fitness(self.chain);
        let clade = self.clade_outcome.unwrap_or(def_clade);
        let fitness = self.fitness_outcome.unwrap_or(def_fit);
        let surface_cys = self.surface_cys_eval.unwrap_or_else(|| {
            crate::chain_eval::SurfaceCysEval::from_surface_audit(
                self.chain.surface_audit.as_ref(),
                self.intent,
                &self.chain.cofactors,
            )
        });
        let policy = crate::AuditPolicyContext::new(self.intent, self.host, false);
        let biology = self
            .biology
            .unwrap_or_else(|| derive_test_biology_class(self.chain));
        let coord_map = crate::fasta_input::RawToExpressedCoordMap::identity(self.chain.seq_len);
        emit_slice_diagnostics(&AuditedSlice {
            chain: self.chain,
            vault_depth: VaultDepthClass::classify_name(self.vault_name).unwrap_or_default(),
            chain_kind: self.chain_kind,
            policy,
            stoichiometry: self.stoichiometry,
            buffer_ionizable_ambiguous: self.buffer_ionizable_ambiguous,
            mature_charge_input: None,
            disulfide_redox: crate::chain_eval::outcomes::DisulfideRedoxAuthority::No3dSurface,
            suite: self.suite,
            biology,
            one_d_ctx: self.one_d_ctx,
            tm_spans: &self.tm_spans,
            liability_motifs: self.liability_motifs,
            selenocysteine_positions: self.selenocysteine_positions,
            pyrrolysine_positions: self.pyrrolysine_positions,
            coord_map: &coord_map,
            parent_domain_slice_span: None,
            bayesian_evidence: self.bayesian_evidence,
            clade_outcome: &clade,
            fitness_outcome: &fitness,
            surface_cys_eval: &surface_cys,
            domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
            severed_pfam_domain_label: None,
            membrane_zero_tm_policy:
                crate::chain_eval::MembraneZeroTmPolicy::ConflictSwitchToCytosolic,
            vep_skip: crate::diagnostics::VepAuditSkipState::ActiveOrNotApplicable,
            topo_skip: crate::diagnostics::TopoAuditSkipState::ActiveOrNotApplicable,
            pvtopo_leader_evidence: self.pvtopo_leader_evidence,
            has_resolved_3d_template: false,
            effective_vep_len: 0,
            vep_model_label: None,
            nmr_afdb_idp_summary: None,
            c_term_kdel_motif: None,
            excised_active_sites: &[],
        })
        .into_emissions()
    }

    pub(super) fn emit(self) -> Vec<TestDiagnosticItem> {
        let chain = self.chain;
        let raw = self.emit_raw();
        flatten_check_emissions(&raw, std::slice::from_ref(chain))
    }
}

// ============================================================================
// Relocated 3D Surface Unit-Test Harnesses (from `surface_and_rescue.rs`)
// ============================================================================

pub(crate) fn clone_p3d_for_test(
    p: &pvault_query::service::discovery::PrecomputedCluster3d,
) -> std::sync::Arc<pvault_query::service::discovery::PrecomputedCluster3d> {
    std::sync::Arc::new(pvault_query::service::discovery::PrecomputedCluster3d::new(
        p.rep_residues.clone(),
        p.resolved_3d.clone(),
        p.atoms0.clone(),
    ))
}

#[derive(Default)]
pub(crate) struct Chain3dSurfaceAndContacts {
    pub(crate) surface_audit: Option<crate::dto::ChainSurfaceAuditDto>,
    pub(crate) domain_completeness: crate::chain_eval::DomainCompleteness,
    pub(crate) construct_topo_mask: pvault_core::types::FrameMask<pvault_core::types::Construct>,
}

fn build_test_surface_eval_masks(
    construct_slice: pvault_core::types::PolypeptideSlice<'_>,
    spine_core: &crate::surface_and_rescue::PrecomputedChainSpineCore,
) -> crate::surface_and_rescue::SurfaceTopologyMasks {
    let seq_len = construct_slice.residues().len();
    let active_crop = &spine_core.soluble_core_crop;
    let has_sp = active_crop.signal_peptide_cleavage_pos.is_some();
    crate::surface_and_rescue::build_surface_topology_masks_for_bounds(
        &active_crop.topology_spans,
        active_crop.signal_peptide_cleavage_pos,
        seq_len,
        crate::chain_eval::SurfaceEvalBounds::from_has_signal_peptide(has_sp),
    )
}

impl<S: pvault_storage::backend::VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn compute_chain_3d_surface_and_contacts(
        precomputed_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        intent: ConstructCompartmentIntent,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        let Some(p3d_ctx) = precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let spine_core = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
            construct_slice,
            Some(p3d_ctx),
        );
        Self::compute_chain_3d_surface_and_contacts_with_spine(
            Some(p3d_ctx),
            construct_slice,
            intent,
            &spine_core,
            quaternary_interface_mask,
        )
    }

    pub(crate) fn compute_chain_3d_surface_and_contacts_with_spine(
        precomputed_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        _intent: ConstructCompartmentIntent,
        spine_core: &crate::surface_and_rescue::PrecomputedChainSpineCore,
        quaternary_interface_mask: &[bool],
    ) -> Chain3dSurfaceAndContacts {
        use crate::chain_eval::{DomainCompleteness, PrecomputedChainSpine};
        use crate::projection::AtomConstructProjection;
        use crate::structural_model::{
            AdmittedDomainTemplate, DomainResidueMap, DomainTopologySpan,
        };
        use crate::surface_and_rescue::{
            Domain3dEvalAccumulators, PdomBoundsPresence, UnifiedWindowEvalShared,
            evaluate_single_admitted_domain,
        };
        use pvault_core::types::FrameMask;
        use std::sync::Arc;

        let Some(p3d_ctx) = precomputed_3d else {
            return Chain3dSurfaceAndContacts::default();
        };
        let construct_residues = construct_slice.residues();
        let seq_len = construct_residues.len();
        let proj = spine_core
            .projection
            .clone()
            .unwrap_or_else(|| AtomConstructProjection::build(p3d_ctx, construct_residues));
        if !proj.has_sufficient_surface_3d_coverage(p3d_ctx, construct_residues) {
            return Chain3dSurfaceAndContacts::default();
        }
        let Some(topology) = DomainTopologySpan::from_segments_0based(&[(0, seq_len)], seq_len)
        else {
            return Chain3dSurfaceAndContacts::default();
        };
        let topo_masks = build_test_surface_eval_masks(construct_slice, spine_core);
        let p3d_arc = clone_p3d_for_test(p3d_ctx);
        let mut spine = PrecomputedChainSpine::empty_short_circuit(seq_len);
        spine.pre_resolved_3d = Some(Arc::clone(&p3d_arc));
        spine.core = spine_core.clone();
        spine.quaternary_interface_mask = FrameMask::from_vec(quaternary_interface_mask.to_vec());
        let shared = UnifiedWindowEvalShared {
            construct_residues,
            spine: &spine,
            full_excised_mask: &topo_masks.excised,
            full_membrane_tm_mask: &topo_masks.membrane_tm,
            labeled_domains: &[],
            pdom_bounds: PdomBoundsPresence::Absent,
            pdom_missing_vs_canon_aa: None,
            is_composite_windows: false,
            is_parent_anchored: false,
            explicit_parent_residues: None,
        };
        let modality = crate::structural_model::Domain3dModality::classify(&p3d_arc, false);
        let dom = AdmittedDomainTemplate {
            topology,
            residue_map: DomainResidueMap::identity(seq_len),
            p3d: p3d_arc,
            modality,
            proj,
            holo: None,
            provenance_segments: Vec::new(),
            evo: None,
            surface_eligible: true,
            from_primary_spine: true,
        };
        let mut acc = Domain3dEvalAccumulators::for_spine(
            &spine,
            false,
            seq_len,
            DomainCompleteness::NotApplicable,
        );
        let no_reader: Option<&pvault_storage::p3d::StructureVaultReader<LocalMmapStorage>> = None;
        let step = evaluate_single_admitted_domain(no_reader, dom, &shared, &mut acc);
        let surface_audit = std::mem::take(&mut acc.surf_acc)
            .finalize_with_single_meta(step.single_meta.as_ref().map(|(a, c)| (a.as_ref(), *c)));
        let combined_topo: Vec<bool> = topo_masks
            .excised
            .iter()
            .zip(&topo_masks.membrane_tm)
            .map(|(&e, &m)| e || m)
            .collect();
        Chain3dSurfaceAndContacts {
            surface_audit: Some(surface_audit),
            domain_completeness: acc.domain_completeness,
            construct_topo_mask: FrameMask::from_vec(combined_topo),
        }
    }
}

pub(crate) fn make_surface_audit(
    disulfides: u16,
    metal_cys: u16,
) -> crate::dto::ChainSurfaceAuditDto {
    crate::dto::ChainSurfaceAuditDto {
        folded_surface_residues_count: 100,
        disulfide_pairs_total_count: disulfides,
        metal_coordinated_cysteines_count: metal_cys,
        ..crate::dto::ChainSurfaceAuditDto::default()
    }
}

// ============================================================================
// Test-Only Convenience Builders & Migrated Shim Helpers (`Lane 9`)
// ============================================================================

impl crate::dto::ChainViabilityDto {
    #[must_use]
    pub(crate) fn cp(&self) -> &crate::dto::CleavageMatureProfileDto {
        self.cleavage_profile
            .as_ref()
            .expect("cleavage_profile present on valid chain")
    }

    #[must_use]
    pub(crate) fn buf(&self) -> &pvault_core::biophysics::IsoelectricBufferAuditDto {
        self.buffer_audit
            .as_ref()
            .expect("buffer_audit present on valid chain")
    }
}

impl crate::dto::AuditPolicyContext {
    #[inline]
    #[must_use]
    pub(crate) const fn for_intent(intent: ConstructCompartmentIntent) -> Self {
        Self::new(intent, None, false)
    }
}

impl crate::chain_eval::frames::PreparedChainState {
    #[must_use]
    pub(crate) fn from_raw_short_peptide(chain: pvault_query::colabfold::ParsedFastaChain) -> Self {
        Self::ShortPeptide1d(Box::new(
            crate::chain_eval::frames::ValidPreparedChain::from_raw(chain),
        ))
    }

    #[must_use]
    pub(crate) fn short_circuited(
        chain: pvault_query::colabfold::ParsedFastaChain,
        reason: crate::chain_eval::ShortCircuitReason,
    ) -> Self {
        Self::ShortCircuited {
            expressed_chain: chain,
            reason,
        }
    }
}

impl crate::chain_eval::frames::TargetCoreView<'_> {
    #[inline]
    #[must_use]
    pub(crate) fn target_core_span(self) -> pvault_core::types::ConstructSpan1 {
        let (s0, e0) = self.bounds_0based();
        pvault_core::types::ConstructSpan1::from_raw_1based(
            u16::try_from(s0.saturating_add(1)).expect("s1 u16"),
            u16::try_from(e0).expect("e1 u16"),
        )
        .expect("non-empty target core span")
    }
}

impl crate::chain_eval::StructuredLiabilityMotif {
    pub(crate) fn from_parts(
        handle_tag: &str,
        name: &str,
        span: Option<pvault_core::types::ConstructSpan1>,
    ) -> Self {
        Self::from_parts_with_hits(handle_tag, name, span, usize::from(span.is_some()))
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_free_dithiol_cx2c(&self) -> bool {
        self.display.starts_with("@free_dithiol_cx2c")
    }
}

impl Default for crate::chain_eval::ContextualMotifContext<'_> {
    fn default() -> Self {
        Self {
            construct_slice: pvault_core::types::PolypeptideSlice::full_length(&[]),
            intent: ConstructCompartmentIntent::Cytosolic,
            effective_host: pvault_core::biophysics::EffectiveExpressionHost::Mammalian,
            has_signal_peptide: false,
            sp_cleavage_pos: None,
            tm_helices: 0,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
            target_core_bounds: None,
            mature_span: None,
            topology_spans: &[],
            atoms0: None,
            gap_runs: &[],
            projection: None,
            refuted_3d_metal_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            exp_pdb_authority: crate::chain_eval::ExpPdbCoverageAuthority::None,
            pdom_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
            exp_pdb_cofactor_census:
                crate::chain_eval::holo_propagate::ExpPdbCofactorCensusSummary::default(),
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[],
            pdom_znf_spans: &[],
            pdom_fad_oxidoreductase_spans: &[],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
            has_kinase_domain_pdom: false,
            ig_class: crate::chain_eval::IgBiologyClass::None,
            domains: &[],
        }
    }
}

impl Default for crate::chain_eval::ResolvedClusterAnchor {
    fn default() -> Self {
        Self::UnmatchedOrphan {
            annotations: crate::linkers_orthologs::ChainVaultAnnotations::default(),
            clade_outcome: crate::chain_eval::CladeEvalOutcome::NoCluster,
        }
    }
}

impl crate::chain_eval::FitnessEvalOutcome {
    #[inline]
    #[must_use]
    pub(crate) fn scored_from_summary_with_anchor(
        summary: pvault_core::epistasis::ConstructFitnessSummary,
        reference: crate::chain_eval::ReferenceAnchor,
    ) -> Self {
        let fallback_cols = match summary.fitness_scope {
            Some(pvault_core::epistasis::FitnessScope::DomainScoped { scored_span, .. }) => {
                scored_span.len_u16()
            }
            _ => 0,
        };
        Self::scored_with_aligned_cols(summary, reference, fallback_cols)
    }

    #[inline]
    #[must_use]
    pub(crate) fn scored_from_summary(
        summary: pvault_core::epistasis::ConstructFitnessSummary,
    ) -> Self {
        let reference =
            if summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly) {
                crate::chain_eval::ReferenceAnchor::ExplicitParent {
                    label: summary
                        .reference_accession
                        .clone()
                        .unwrap_or_else(|| "parent".to_owned()),
                }
            } else {
                crate::chain_eval::ReferenceAnchor::ExplicitClusterCentroid {
                    centroid_acc: summary.reference_accession.clone(),
                }
            };
        Self::scored_from_summary_with_anchor(summary, reference)
    }
}

impl crate::chain_eval::SurfaceCysEval {
    #[must_use]
    pub(crate) fn from_surface_audit_with_coverage(
        surf: Option<&crate::dto::ChainSurfaceAuditDto>,
        intent: ConstructCompartmentIntent,
        cofactors: &[crate::dto::CofactorAnnotationDto],
        interchain_disulfide_coverage: crate::chain_eval::InterchainDisulfideCoverage,
    ) -> Self {
        Self::from_surface_audit_with_context(
            surf,
            &crate::chain_eval::SurfaceCysEvalContext {
                intent,
                interchain_disulfide_coverage,
                sidechain_guard: crate::structural_model::SidechainGuardState::AllTrusted,
                excised_disulfide_partners: &[],
                ambiguous_cryoem_disulfide_cys_count: 0,
                authoritative_exposed_free_cysteines: &[],
                authoritative_exposed_free_cysteines_total_count: 0,
                redox_scope: &{
                    let resolved =
                        crate::cys_partition::RedoxCxxcPolicy::resolve(&[], cofactors, &[], &[]);
                    let policy = if resolved == crate::cys_partition::RedoxCxxcPolicy::NonRedoxFold
                        && surf.is_some_and(|s| s.catalytic_cxxc_pairs_count > 0)
                    {
                        crate::cys_partition::RedoxCxxcPolicy::RedoxFoldAnnotated
                    } else {
                        resolved
                    };
                    crate::cys_partition::RedoxCxxcScope::chain_wide(policy)
                },
            },
        )
    }

    #[must_use]
    pub(crate) fn from_surface_audit(
        surf: Option<&crate::dto::ChainSurfaceAuditDto>,
        intent: ConstructCompartmentIntent,
        cofactors: &[crate::dto::CofactorAnnotationDto],
    ) -> Self {
        Self::from_surface_audit_with_coverage(
            surf,
            intent,
            cofactors,
            crate::chain_eval::InterchainDisulfideCoverage::MonomerNotApplicable,
        )
    }
}

impl crate::surface_and_rescue::PrecomputedChainSpineCore {
    pub(crate) fn build(
        construct_slice: pvault_core::types::PolypeptideSlice<'_>,
        pre_resolved_3d: Option<&pvault_query::service::discovery::PrecomputedCluster3d>,
    ) -> Self {
        let direct_holo = pre_resolved_3d.map(|p3d_ctx| {
            validate_holo_chain_cofactors(p3d_ctx, construct_slice.residues(), false)
        });
        Self::build_with_spec(crate::surface_and_rescue::SpineCoreBuildSpec {
            construct_slice,
            pre_resolved_3d,
            afdb_disorder_track: None,
            sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
            direct_fes_cys_construct_indices: &[],
            vetted_primary_metal_atom_contacts: direct_holo.as_ref().map_or(
                crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContacts::empty(),
                |h| h.vetted_primary_metal_atom_contacts.as_ref(),
            ),
            direct_primary_verified_cofactors: direct_holo
                .as_ref()
                .map_or(&[][..], |h| h.direct_primary_verified_cofactors.as_slice()),
        })
    }
}

impl crate::surface_and_rescue::CompositeSurfaceAccumulator {
    pub(crate) fn finalize(self) -> crate::dto::ChainSurfaceAuditDto {
        self.finalize_with_single_meta(None)
    }
}

impl crate::linkers_orthologs::PdomFamilySummary {
    #[must_use]
    pub(crate) fn from_ig_counts(
        has_ig_domain: bool,
        has_non_ig_domain: bool,
        v_set_count: u8,
        c1_set_count: u8,
    ) -> Self {
        let mut s = Self::default();
        for _ in 0..v_set_count {
            s.record_family_name("V-set");
        }
        for _ in 0..c1_set_count {
            s.record_family_name("C1-set");
        }
        if has_ig_domain && v_set_count == 0 && c1_set_count == 0 {
            s.record_family_name("Ig");
        }
        if has_non_ig_domain {
            s.record_family_name("Pkinase");
        }
        s
    }
}

impl<F: Copy> crate::projection::AtomConstructProjection<F> {
    #[must_use]
    pub(crate) fn identity(len: usize) -> Self {
        Self::from_offset(len, len, 0, 0, len)
    }
}

impl crate::sibling_assembly::SequenceEquivalencePartition {
    #[must_use]
    pub(crate) fn from_parsed_chains(chains: &[pvault_query::colabfold::ParsedFastaChain]) -> Self {
        let keys: Vec<&[Residue]> = chains.iter().map(|c| c.residues.as_slice()).collect();
        Self::from_key_slices(&keys)
    }
}

impl crate::structural_model::DomainTopologySpan {
    #[inline]
    #[must_use]
    pub(crate) fn is_discontinuous(&self) -> bool {
        matches!(self, Self::Discontinuous(_))
    }

    #[inline]
    #[must_use]
    pub(crate) fn envelope(&self) -> pvault_core::types::ConstructSpan1 {
        match self {
            Self::Contiguous(sp) => *sp,
            Self::Discontinuous(segs) => {
                let first = segs[0];
                let last = segs[segs.len() - 1];
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    first.start_1based(),
                    last.end_1based(),
                )
                .unwrap_or(first)
            }
        }
    }
}

impl crate::structural_model::DomainResidueMap {
    #[inline]
    #[must_use]
    pub(crate) fn is_contiguous(&self) -> bool {
        self.segments().len() <= 1
    }
}

impl<'a> crate::chain_eval::Tm3dChainEvalCache<'a> {
    pub(crate) fn build(
        residues: &[Residue],
        tm_spans: &'a [pvault_core::biophysics::TopologySpanDto],
        spine: &'a crate::chain_eval::PrecomputedChainSpine,
    ) -> Self {
        Self::build_owned(residues, tm_spans.to_vec(), spine)
    }
}

impl<S: pvault_storage::backend::VaultStorage> crate::AuditSvc<'_, S> {
    pub(crate) fn evaluate_stage5_pdb_novelty(
        parsed_chains: &[pvault_query::colabfold::ParsedFastaChain],
        per_chain_hits: &pvault_query::service::colabfold::ChainStructuralHitCsr,
        p3d_opt: Option<
            &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
        >,
    ) -> crate::multimer::PdbNoveltyEvaluation {
        let total_submitted_chains = parsed_chains.len().max(per_chain_hits.num_chains());
        let tax_opt = p3d_opt.and_then(|p| p.metadata().taxonomy().map(Arc::as_ref));
        Self::evaluate_stage5_pdb_novelty_with_chain_ids(
            parsed_chains,
            per_chain_hits,
            p3d_opt,
            tax_opt,
            None,
            total_submitted_chains,
        )
    }

    pub(crate) fn evaluate_optional_batch_and_dms(
        self,
        residues: crate::chain_eval::BatchDmsResidues<'_>,
        hoisted: Option<&pvault_core::epistasis::HoistedClusterEpistasisTable>,
        primary_chain: Option<&ChainViabilityDto>,
        query: &ConstructAuditQuery<'_>,
        vault_depth: VaultDepthClass,
        vep: crate::chain_eval::BatchDmsVepInput<'_>,
    ) -> anyhow::Result<crate::chain_eval::BatchAndDmsEvalOutcome> {
        self.evaluate_optional_batch_and_dms_with_cofactor_locks(
            residues,
            hoisted,
            primary_chain,
            query,
            vault_depth,
            vep,
        )
    }
}

pub(crate) fn validate_holo_chain_cofactors(
    holo_ctx: &pvault_query::service::discovery::PrecomputedCluster3d,
    construct_residues: &[Residue],
    _is_propagated_template: bool,
) -> crate::chain_eval::holo_propagate::ValidatedHoloCofactorResult {
    crate::chain_eval::holo_propagate::validate_direct_template_cofactors(
        holo_ctx,
        None,
        construct_residues,
        crate::chain_eval::holo_propagate::SecretoryRedoxContext::ReducingIntracellular,
        false,
    )
}

pub(crate) fn corroborate_tm_spans_with_3d(
    residues: &[Residue],
    crop: &pvault_core::biophysics::SolubleCoreCropDto,
    has_signal_peptide: bool,
    primary: Option<crate::chain_eval::spine::Tm3dTemplateTrack<'_>>,
    afdb_fallback: Option<crate::chain_eval::spine::Tm3dTemplateTrack<'_>>,
) -> crate::chain_eval::spine::Tm3dCorroborationOutcome {
    let slabs = crate::chain_eval::spine::DualTrackMembraneSlabs3d::build(
        primary.map(|t| (t, None)),
        afdb_fallback.map(|t| (t, None)),
        pvault_core::SignalPeptideOverride::Predicted,
    );
    crate::chain_eval::spine::corroborate_tm_spans_with_cached_slabs(
        residues,
        crop,
        has_signal_peptide,
        &slabs,
        primary,
        afdb_fallback,
    )
}

pub(crate) fn collect_unscored_out_of_domain_positions(
    mature: crate::chain_eval::frames::TargetCoreView<'_>,
    parent_residues: &[Residue],
    scored_span: pvault_core::types::ConstructSpan1,
) -> Vec<ConstructPos1> {
    crate::chain_eval::partition_parent_mutations_by_scored_span(
        mature.residues(),
        mature.bounds_0based().0,
        parent_residues,
        scored_span,
        crate::chain_eval::InitiatorMet1Exemption::None,
    )
    .unscored_positions
}

pub(crate) fn compute_aligned_span_and_unaudited_segments(
    residues: &[Residue],
    mature_bounds: Option<(usize, usize)>,
    covered_intervals: &[(usize, usize)],
) -> (
    Option<pvault_core::types::ConstructSpan1>,
    Vec<pvault_core::types::ConstructSpan1>,
) {
    crate::chain_eval::compute_aligned_span_and_unaudited_segments_with_topology(
        residues,
        mature_bounds,
        covered_intervals,
        None,
    )
}

pub(crate) fn compute_domain_cover_windows(
    cover: &[&pvault_query::reader::TransitiveClusterHit],
    seq_len: usize,
) -> Vec<(usize, usize)> {
    crate::chain_eval::compute_domain_cover_topologies(cover, seq_len)
        .into_iter()
        .map(|(topo, map)| {
            if let Some(first) = map.segments().first()
                && let Some(last) = map.segments().last()
            {
                (first.construct_start0, last.construct_end0())
            } else {
                let env = topo.envelope();
                let s0 = usize::from(env.start_1based().saturating_sub(1)).min(seq_len);
                let e0 = usize::from(env.end_1based()).min(seq_len).max(s0);
                (s0, e0)
            }
        })
        .collect()
}

pub(crate) fn is_authoritative_ig_domain_chain(
    pdom_has_ig_domain: bool,
    domains: &[crate::dto::ConstructDomainSpanDto],
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    residues: &[Residue],
) -> bool {
    crate::linkers_orthologs::classify_ig_biology_class(
        &crate::linkers_orthologs::IgClassifyInput {
            pdom_summary: crate::linkers_orthologs::PdomFamilySummary::from_ig_counts(
                pdom_has_ig_domain,
                false,
                0,
                0,
            ),
            domains,
            matched_motifs,
            residues,
            annotation_cues: &[],
        },
    )
    .is_antibody_ig_v()
}

pub(crate) fn is_authoritative_ig_domain_chain_with_cues(
    pdom_has_ig_domain: bool,
    domains: &[crate::dto::ConstructDomainSpanDto],
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    residues: &[Residue],
    annotation_cues: &[Option<&str>],
) -> bool {
    crate::linkers_orthologs::classify_ig_biology_class(
        &crate::linkers_orthologs::IgClassifyInput {
            pdom_summary: crate::linkers_orthologs::PdomFamilySummary::from_ig_counts(
                pdom_has_ig_domain,
                false,
                0,
                0,
            ),
            domains,
            matched_motifs,
            residues,
            annotation_cues,
        },
    )
    .is_antibody_ig_v()
}

pub(crate) fn has_multimer_compartment_conflict(chains: &[ChainViabilityDto]) -> bool {
    let mut has_intracellular = false;
    let mut has_extracellular = false;
    for chain in chains {
        match crate::multimer::classify_chain_conflict_compartment(chain) {
            crate::multimer::ChainConflictCompartment::PureIntracellular => {
                has_intracellular = true;
            }
            crate::multimer::ChainConflictCompartment::PureExtracellular => {
                has_extracellular = true;
            }
            crate::multimer::ChainConflictCompartment::Abstain => {}
        }
    }
    has_intracellular && has_extracellular
}

pub(crate) const fn classify_disulfide_pair(
    res_i_1based: u16,
    res_j_1based: u16,
) -> crate::chain_eval::outcomes::DisulfideClass {
    crate::chain_eval::outcomes::classify_disulfide_pair_with_context(
        res_i_1based,
        res_j_1based,
        crate::chain_eval::outcomes::DisulfideRedoxContext::Standard,
    )
}
