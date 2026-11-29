use super::super::diagnostics::{AuditedSlice, SliceKind, emit_slice_diagnostics};
use super::super::surface_and_rescue::build_single_sequence_clade_and_hoisted;
use super::super::*;
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, ClusterId, ConstructPos1, ConstructSpan1, Residue, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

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
    let len_u16 = u16::try_from(residues.len()).unwrap_or(u16::MAX).max(1);
    ChainViabilityDto {
        chain_id: 1,
        identical_to_chain_id: None,
        header: "TEST_CHAIN".to_owned(),
        seq_len: residues.len(),
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        primary_template: None,
        neff: Some(0.0),
        homolog_count: 0,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_provenance: bio.signal_peptide_provenance,
        signal_peptide_cleavage_pos: soluble_core_crop.signal_peptide_cleavage_pos,
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: soluble_core_crop.max_idr_span_len(),
        max_hydro_19: Some(bio.max_hydro_19),
        gravy: Some(bio.gravy),
        cys_count: bio.cys_count,
        aliphatic_index: Some(bio.aliphatic_index),
        net_charge_ph74: Some(cleavage_profile.expressed_charge_ph74),
        protein_sol_score: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: Some(cleavage_profile),
        buffer_audit: Some(buffer_audit),
        cropped_buffer_audit: None,
        boundary_cap_audit: Some(pvault_core::biophysics::evaluate_terminal_boundary_caps(
            poly, 1, len_u16,
        )),
        soluble_core_crop: Some(soluble_core_crop),
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

pub(super) fn build_test_chain_diagnostics(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    build_test_chain_diagnostics_with_motifs(
        chain,
        intent,
        include_rescue,
        &[],
        nglyc_spans,
        quaternary_interface_mask,
    )
}

pub(super) fn derive_test_biology_class(
    chain: &ChainViabilityDto,
) -> crate::chain_eval::ChainBiologyClass {
    crate::chain_eval::ChainBiologyClass {
        topology: crate::chain_eval::ChainTopologyClass::classify(
            &crate::chain_eval::biology::ChainTopologyClassifyInput {
                tm_helices: chain.tm_helices,
                coiled_coils: chain.coiled_coils,
                residues: &[],
                has_omp_beta_barrel_pdom: false,
                compartment_hints: &chain.compartment_hints,
            },
        ),
        signal_peptide: crate::chain_eval::ResolvedSignalPeptide::from_raw_flags(
            chain.has_signal_peptide,
            chain.signal_peptide_cleavage_pos,
            chain.signal_peptide_provenance,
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
    }
}

pub(super) fn build_test_chain_diagnostics_with_motifs(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    liability_motifs: &[super::super::chain_eval::StructuredLiabilityMotif],
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    build_test_chain_diagnostics_with_motifs_and_host(
        chain,
        intent,
        pvault_core::biophysics::ExpressionHost::Auto,
        include_rescue,
        liability_motifs,
        nglyc_spans,
        quaternary_interface_mask,
    )
}

fn derive_test_clade_and_fitness(
    chain: &ChainViabilityDto,
) -> (
    crate::chain_eval::CladeEvalOutcome,
    crate::chain_eval::FitnessEvalOutcome,
) {
    let neff = chain.neff.unwrap_or(0.0);
    if chain.homolog_count >= 2 && neff > 1.5 {
        (
            crate::chain_eval::CladeEvalOutcome::Audited {
                cluster_homologs: chain.homolog_count,
                aligned_homologs: chain.homolog_count,
                neff,
                aligned_pct_id: 95.0,
                aligned_span: None,
                unaudited_segments: Vec::new(),
                violations: chain.violations.clone(),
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
                aligned_homologs: chain.homolog_count,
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
    host: pvault_core::biophysics::ExpressionHost,
    include_rescue: bool,
    liability_motifs: &[super::super::chain_eval::StructuredLiabilityMotif],
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    let (clade_outcome, fitness_outcome) = derive_test_clade_and_fitness(chain);
    let (pross_outcome, serp_outcome) = if !include_rescue {
        (
            crate::chain_eval::RescueTrackOutcome::NotRequested,
            crate::chain_eval::RescueTrackOutcome::NotRequested,
        )
    } else if chain.surface_audit.is_none() {
        (
            crate::chain_eval::RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
            ),
            crate::chain_eval::RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
            ),
        )
    } else if let Some(ref rescue) = chain.construct_rescue {
        (
            crate::chain_eval::RescueTrackOutcome::from_proposals(
                rescue.pross_rescue_mutations.clone(),
            ),
            crate::chain_eval::RescueTrackOutcome::from_proposals(rescue.serp_patches.clone()),
        )
    } else {
        (
            crate::chain_eval::RescueTrackOutcome::NoneNeeded,
            crate::chain_eval::RescueTrackOutcome::NoneNeeded,
        )
    };
    let surface_cys_eval = crate::chain_eval::SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        intent,
        &chain.cofactors,
    );
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    let crop_decision =
        crate::crop_3d::resolve_intent_crop_decision(chain.crop(), intent, None, None);
    let nglyc_sites: Vec<crate::chain_eval::ClassifiedNglycSite> = nglyc_spans
        .iter()
        .map(|&span| crate::chain_eval::ClassifiedNglycSite::high_occupancy_lumenal(span))
        .collect();
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        slice_kind: SliceKind::FullConstruct,
        vault_name: None,
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(intent, host, include_rescue, false),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: crate::diagnostics::OrthologComplexContext::MonomerOrHomomer,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        biology: derive_test_biology_class(chain),
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
        post_sp_cys_count: chain.cys_count,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        liability_motifs,
        nglyc_sites: &nglyc_sites,
        selenocysteine_positions: &[],
        pyrrolysine_positions: &[],
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::new(quaternary_interface_mask),
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        clade_outcome: &clade_outcome,
        fitness_outcome: &fitness_outcome,
        pross_outcome: &pross_outcome,
        serp_outcome: &serp_outcome,
        surface_cys_eval: &surface_cys_eval,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &linker_eval,
        crop_decision: &crop_decision,
    })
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
    let covalent_heteromer =
        crate::diagnostics::complex_buffer::CovalentHeteromerEvidence::from_stage_data(
            chain.seq_len,
            chain.cys_count,
            &chain.domains,
            chain.family_name.as_deref(),
            biology,
            chain.surface_audit.as_ref(),
            &crate::chain_eval::RescueTrackOutcome::NotRequested,
        );
    crate::ChainEvaluatedSummary {
        chain_id: chain.chain_id,
        header: chain.header.clone(),
        identical_to_chain_id: chain.identical_to_chain_id,
        biology,
        cleavage_mechanism,
        primary_template_source,
        primary_template_accession,
        buffer_audit: chain.buffer_audit,
        cropped_buffer_audit: chain.cropped_buffer_audit,
        covalent_heteromer,
        compartment_hints: chain.compartment_hints.clone(),
        oxidizing_3d_disulfides: crate::multimer::count_oxidizing_3d_disulfides(
            chain.surface_audit.as_ref(),
        ),
        cofactors: chain.cofactors.clone(),
    }
}

pub(super) fn build_synthetic_precomputed_3d(
    chain_residues: &[Residue],
    atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
    span: Option<CanonicalSpan0>,
) -> pvault_query::service::discovery::PrecomputedCluster3d {
    let mut frame0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(chain_residues, &atoms0, None)
            .expect("valid cartesian frame");
    frame0.quality_q = vec![88u8; chain_residues.len()];
    let states_3di = Some(pvault_3d::state3di::extract_3di_sequence(&atoms0));
    pvault_query::service::discovery::PrecomputedCluster3d {
        rep_residues: chain_residues.to_vec(),
        resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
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
        },
        atoms0,
    }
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

pub(super) fn make_unconserved_cys_clade(
    seq: &[Residue],
) -> (
    pvault_query::reader::CladeConservationProfile,
    Vec<Option<CentroidCol0>>,
) {
    let columns: Vec<pvault_query::reader::ColumnConservationStats> = seq
        .iter()
        .enumerate()
        .map(|(idx, &r)| {
            let mut counts = [1u32; Residue::COUNT];
            counts[Residue::C.as_usize()] = 1;
            let total: u32 = counts.iter().sum();
            pvault_query::reader::ColumnConservationStats::from_counts(
                CentroidCol0::try_from_usize(idx).expect("col"),
                &counts,
                total,
                r,
            )
        })
        .collect();
    let clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: ClusterId::ZERO,
        matched_seq_count: 20,
        total_cluster_seqs: 20,
        neff: 18.0,
        neff_per_sqrt_len: 3.0,
        foldability_tier: pvault_query::reader::FoldabilityTier::ModerateConfidence,
        centroid_residues: seq.to_vec(),
        columns,
    };
    let aligned_cols: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    (clade, aligned_cols)
}

pub(super) struct PartialDomainRescueFixture {
    pub(super) dag1: Vec<Residue>,
    pub(super) partial_seq: Vec<Residue>,
    pub(super) partial_p3d: pvault_query::service::discovery::PrecomputedCluster3d,
    pub(super) full_clade: pvault_query::reader::CladeConservationProfile,
    pub(super) full_hoisted: pvault_core::epistasis::HoistedClusterEpistasisTable,
}

pub(super) fn build_partial_domain_rescue_fixture() -> PartialDomainRescueFixture {
    let dag1 = dag1_human_residues();
    // 500 / 895 = 55.9% coverage: strictly partial (< 90% pI_3D threshold, non-zero offset 29)
    // while exceeding the 50% surface 3D coverage floor (`INV-AUDIT-3D-SURFACE-COVERAGE-FLOOR-1`).
    let partial_seq = dag1[29..529].to_vec();
    let pi = std::f32::consts::PI;
    let helix_angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); partial_seq.len()];
    let partial_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&partial_seq, &helix_angles);
    let mut partial_p3d = build_synthetic_precomputed_3d(
        &partial_seq,
        partial_atoms,
        CanonicalSpan0::from_raw(0, 500),
    );
    partial_p3d.rep_residues.clone_from(&dag1);
    let (_, mut full_hoisted) = build_single_sequence_clade_and_hoisted(&dag1);
    full_hoisted.sampled_rows = 24;
    let cid = ClusterId::new(1).expect("valid cid");
    let full_clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 30,
        total_cluster_seqs: 30,
        neff: 25.0,
        neff_per_sqrt_len: 1.5,
        foldability_tier: pvault_query::reader::FoldabilityTier::InsufficientShallow,
        centroid_residues: dag1.clone(),
        columns: dag1
            .iter()
            .enumerate()
            .map(|(idx, &r)| {
                let mut counts = [0u32; Residue::COUNT];
                counts[r.as_usize()] = 12;
                counts[Residue::E.as_usize()] += 18;
                pvault_query::reader::ColumnConservationStats::from_counts(
                    CentroidCol0::try_from_usize(idx).expect("col"),
                    &counts,
                    30,
                    r,
                )
            })
            .collect(),
    };
    PartialDomainRescueFixture {
        dag1,
        partial_seq,
        partial_p3d,
        full_clade,
        full_hoisted,
    }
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

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("ingest polymorphic stockholm");
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("poly_audit.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    (tmp, VaultService::new(reader), seqs)
}

pub(super) fn place_atom_with_cb(cb: [f32; 3]) -> pvault_3d::nerf::BackboneResidueAtoms {
    pvault_3d::nerf::BackboneResidueAtoms {
        n: [cb[0] - 1.2, cb[1] - 1.0, cb[2]],
        ca: [cb[0], cb[1] - 1.5, cb[2]],
        c: [cb[0] + 1.2, cb[1] - 1.0, cb[2]],
        o: [cb[0] + 1.6, cb[1] - 0.2, cb[2]],
        cb,
    }
}

/// Returns a cached 3-residue antiparallel alpha-hairpin turn torsion triple `(phi, psi, omega)`
/// producing compact globular packing (`|i - j| >= 12` Cα contacts `<= 8 Å`, Flory `R_g/N^(1/3) < 2.8 Å`)
/// with valid continuous peptide bonds and lossless `AnchoredTorsionFrame` `NeRF` roundtrip.
pub(super) fn compact_alpha_hairpin_turn() -> [(f32, f32, f32); 3] {
    use pvault_3d::nerf::{dist_sq, synthesize_ideal_backbone};
    use std::sync::OnceLock;

    static TURN: OnceLock<[(f32, f32, f32); 3]> = OnceLock::new();
    *TURN.get_or_init(|| {
        let pi = std::f32::consts::PI;
        let probe_res = vec![Residue::A; 53];
        let base = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), pi);
        let grid = [-120.0_f32, -90.0, -60.0, 0.0, 60.0, 90.0, 120.0];
        let mut best_turn = [base; 3];
        let mut best_contacts = 0usize;
        for &phi1 in &grid {
            for &psi1 in &grid {
                for &phi2 in &grid {
                    for &psi2 in &grid {
                        let mut angles = vec![base; probe_res.len()];
                        angles[25] = (phi1.to_radians(), psi1.to_radians(), pi);
                        angles[26] = (phi2.to_radians(), psi2.to_radians(), pi);
                        angles[27] = (phi1.to_radians(), (-psi2).to_radians(), pi);
                        let cand = synthesize_ideal_backbone(&probe_res, &angles);
                        let mut min_d2 = f32::INFINITY;
                        let mut contacts = 0usize;
                        for i in 2..24 {
                            for j in 29..51 {
                                let d2 = dist_sq(cand[i].ca, cand[j].ca);
                                min_d2 = min_d2.min(d2);
                                if d2 <= 64.0 {
                                    contacts += 1;
                                }
                            }
                        }
                        if min_d2 >= 14.0 && contacts > best_contacts {
                            best_contacts = contacts;
                            best_turn = [angles[25], angles[26], angles[27]];
                            if best_contacts >= 28 {
                                return best_turn;
                            }
                        }
                    }
                }
            }
        }
        best_turn
    })
}

/// Builds a physically continuous, compact multi-helix globular torsion schedule for `len` residues
/// (alternating ~20-aa alpha-helices folded by 3-residue antiparallel hairpin turns).
pub(super) fn compact_globular_torsion_angles(len: usize) -> Vec<(f32, f32, f32)> {
    let pi = std::f32::consts::PI;
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
    let mut angles = vec![helix; len];
    if len < 30 {
        return angles;
    }
    let turn = compact_alpha_hairpin_turn();
    // Place an antiparallel 3-residue hairpin turn every ~22 residues (or midpoint for 30..48 aa)
    let stride = if len < 50 { len / 2 } else { 22 };
    let mut pos = stride;
    while pos + 8 < len {
        angles[pos] = turn[0];
        angles[pos + 1] = turn[1];
        angles[pos + 2] = turn[2];
        pos += stride + 3;
    }
    angles
}

/// Synthesizes a compact globular multi-helix backbone inside `[core_start0..core_end0_excl)` with
/// extended random-coil tails outside the core so terminal IDRs remain physically solvent-exposed
/// without artificial long-range contacts back into the folded domain.
pub(super) fn synthesize_compact_core_with_extended_tails(
    residues: &[Residue],
    core_start0: usize,
    core_end0_excl: usize,
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), pi);
    let n = residues.len();
    let s0 = core_start0.min(n);
    let e0 = core_end0_excl.min(n).max(s0);
    let mut angles = vec![ext; n];
    let core_angles = compact_globular_torsion_angles(e0 - s0);
    angles[s0..e0].copy_from_slice(&core_angles);
    pvault_3d::nerf::synthesize_ideal_backbone(residues, &angles)
}

/// Synthesizes a compact globular multi-helix backbone with genuine `|i - j| >= 12` `< 8 Å`
/// tertiary contacts so `GlobularFoldAuthority` classifies synthetic folded domains cleanly.
pub(super) fn synthesize_compact_globular_backbone(
    residues: &[Residue],
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let angles = compact_globular_torsion_angles(residues.len());
    pvault_3d::nerf::synthesize_ideal_backbone(residues, &angles)
}

pub(super) fn build_wave6_p3d_vault_chain(
    accession: &str,
    seq_str: &str,
    core_range_1based: std::ops::RangeInclusive<usize>,
    span_0based: (u16, u16),
) -> (Vec<Residue>, pvault_storage::p3d::P3dChainInput) {
    use pvault_3d::nerf::AnchoredTorsionFrame;
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{StructureSource, TaxId};

    let full_res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    let s0 = usize::from(span_0based.0);
    let e0 = s0 + usize::from(span_0based.1);
    let modeled_res = full_res[s0..e0].to_vec();
    let core_s0 = core_range_1based
        .start()
        .saturating_sub(1)
        .saturating_sub(s0);
    let core_e0 = core_range_1based.end().saturating_sub(s0);
    let atoms0 = synthesize_compact_core_with_extended_tails(&modeled_res, core_s0, core_e0);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(&modeled_res, &atoms0, None).expect("frame0");
    frame0.quality_q = (0..modeled_res.len())
        .map(|atom_idx| {
            let construct_pos_1b = s0 + atom_idx + 1;
            if core_range_1based.contains(&construct_pos_1b) {
                88u8
            } else {
                32u8
            }
        })
        .collect();
    let states_3di = extract_3di_sequence(&atoms0);
    let input = pvault_storage::p3d::P3dChainInput {
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: accession.to_owned(),
        tax_id: TaxId::new(3702),
        residues: modeled_res,
        span: CanonicalSpan0::from_raw(span_0based.0, span_0based.1).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 88,
        col1_worst_quality_q: 32,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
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
    let states_3di_slice = pre_resolved_3d
        .and_then(|p3d| p3d.resolved_3d.states_3di.as_deref())
        .filter(|s| pre_resolved_3d.is_some_and(|p3d| s.len() == p3d.atoms0.len()));
    let cp = pvault_core::biophysics::evaluate_cleavage_and_mature_profile(full_slice, intent);
    let sp_cleavage_pos = spine_core.soluble_core_crop.signal_peptide_cleavage_pos;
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
        states_3di: states_3di_slice,
        refuted_3d_metal_spans: &spine_core.refuted_3d_metal_spans,
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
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

pub(super) fn evaluate_mature_buffer_and_boundary_caps(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    non_titratable_cys_masked: u16,
) -> (
    pvault_core::biophysics::CleavageMatureProfileDto,
    pvault_core::biophysics::IsoelectricBufferAuditDto,
    pvault_core::biophysics::TerminalBoundaryCapAuditDto,
    pvault_core::biophysics::SolubleCoreCropDto,
) {
    let full_slice = pvault_core::types::PolypeptideSlice::full_length(residues);
    let soluble_core_crop = pvault_core::biophysics::compute_soluble_core_crop(full_slice);
    let (cleavage_profile, buffer_audit, boundary_cap_audit) =
        super::super::chain_eval::evaluate_mature_buffer_and_boundary_caps_with_crop(
            full_slice,
            intent,
            non_titratable_cys_masked,
            &soluble_core_crop,
            None,
        );
    (
        cleavage_profile,
        buffer_audit,
        boundary_cap_audit,
        soluble_core_crop,
    )
}
