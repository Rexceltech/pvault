//! Wave 1B Unit & Integration Tests: `UniRef30` `.pdom` Sibling & Secondary-Centroid Fallback,
//! Authoritative Ig-V/C1 Ortholog-Swap Veto, 3D-DSSP-Anchored Linker Tightening (`PolymerGapRun`
//! `Δloop` + N↔C Symmetry), Monomer PDB Novelty Floor & Short-Peptide Guards, and Diagnostic
//! Hygiene (`INV-1B-1` .. `INV-1B-5`).

use super::super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, CladeEvalOutcome, LinkerEvalOutcome,
    RescueTrackOutcome, ResolvedSignalPeptide, SurfaceCysEval,
};
use super::super::diagnostics::{AuditedSlice, OrthologComplexContext, emit_slice_diagnostics};
use super::super::dto::{
    ChainSurfaceAuditDto, ConstructDomainSource, ConstructDomainSpanDto, ConstructNoveltyStatus,
};
use super::super::linkers_orthologs::{
    evaluate_3d_anchored_inter_domain_linkers, extract_canonical_uniprot_stem,
    has_imgt_v_domain_framework_triad, is_authoritative_ig_domain_chain, is_ig_pfam_family_name,
    is_native_cytoplasmic_nterm_aligned, is_pure_cytoplasm_compartment_hint, is_uniparc_accession,
};
use super::super::multimer::passes_monomer_pdb_novelty_floor;
use super::super::*;
use super::fixtures::*;
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    MembraneNTermTopology, SignalPeptideProvenance,
};
use pvault_core::prosite::{MotifCatalogSource, MotifCategory};
use pvault_core::types::{
    ConstructPos1, ConstructSpan1, EntropyBin, ModelAtomSpan1, PolymerGapRun, Residue,
    SequenceDelta, SequenceTermini, TopologyMode, VaultEntityKind,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_query::colabfold::ParsedFastaChain;
use pvault_query::prosite::MatchedCatalogMotifDto;
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_query::service::{ConstructRescueReportDto, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use roaring::RoaringBitmap;
use std::io::Cursor;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect()
}

fn mk_mono_hit(
    accession: &str,
    pct_id_1d: u8,
    cov_query: u8,
    aln_len: u32,
    tm_score: f32,
) -> P3dStructuralSearchHitDto {
    let end_u16 = u16::try_from(aln_len.clamp(1, u32::from(u16::MAX))).expect("end");
    P3dStructuralSearchHitDto {
        chain_id: 1,
        accession: accession.to_owned(),
        secondary_accession: Some(accession.to_owned()),
        description: "Test experimental PDB".to_owned(),
        tax_id: None,
        span_len: end_u16,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 200,
        bit_score: 100.0,
        e_value: 1e-10,
        pct_id_1d,
        pct_id_3di: pct_id_1d,
        cov_query,
        cov_target: cov_query,
        query_span: ConstructSpan1::from_raw_1based(1, end_u16).expect("qspan"),
        target_span: ModelAtomSpan1::from_raw_1based(1, end_u16).expect("tspan"),
        aln_len,
        matches_1d: u16::try_from((aln_len * u32::from(pct_id_1d)) / 100).unwrap_or(0),
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{aln_len}M"),
        tm_score,
        superposed_rmsd_angstroms: Some(1.5),
        lddt: Some(0.75),
        fold_similarity_class: "same_fold".to_owned(),
    }
}

fn build_ideal_alpha_helix_segment(
    len: usize,
    origin: [f32; 3],
    axis: [f32; 3],
) -> Vec<BackboneResidueAtoms> {
    // Ideal right-handed alpha-helix geometry (rise = 1.50 Å/res, radius = 2.30 Å, 100 deg/res)
    // so Kabsch-Sander DSSP reliably classifies residues as `SecondaryStructure::Helix`.
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ax = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let up = if ax[2].abs() < 0.9 {
        [0.0f32, 0.0, 1.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let u_raw = [
        ax[1] * up[2] - ax[2] * up[1],
        ax[2] * up[0] - ax[0] * up[2],
        ax[0] * up[1] - ax[1] * up[0],
    ];
    let u_norm = (u_raw[0] * u_raw[0] + u_raw[1] * u_raw[1] + u_raw[2] * u_raw[2]).sqrt();
    let basis_u = [u_raw[0] / u_norm, u_raw[1] / u_norm, u_raw[2] / u_norm];
    let basis_v = [
        ax[1] * basis_u[2] - ax[2] * basis_u[1],
        ax[2] * basis_u[0] - ax[0] * basis_u[2],
        ax[0] * basis_u[1] - ax[1] * basis_u[0],
    ];
    let radius = 2.30_f32;
    let rise = 1.50_f32;
    let step_rad = 100.0_f32.to_radians();
    (0..len)
        .map(|idx| {
            #[expect(clippy::cast_precision_loss, reason = "synthetic helix len < 256")]
            let step = idx as f32;
            let theta = step * step_rad;
            let (sin_t, cos_t) = theta.sin_cos();
            let ca = [
                origin[0]
                    + ax[0] * (step * rise)
                    + radius * (cos_t * basis_u[0] + sin_t * basis_v[0]),
                origin[1]
                    + ax[1] * (step * rise)
                    + radius * (cos_t * basis_u[1] + sin_t * basis_v[1]),
                origin[2]
                    + ax[2] * (step * rise)
                    + radius * (cos_t * basis_u[2] + sin_t * basis_v[2]),
            ];
            let prev_theta = (step - 0.35) * step_rad;
            let (ps, pc) = prev_theta.sin_cos();
            let n_atom = [
                origin[0]
                    + ax[0] * ((step - 0.35) * rise)
                    + radius * (pc * basis_u[0] + ps * basis_v[0]),
                origin[1]
                    + ax[1] * ((step - 0.35) * rise)
                    + radius * (pc * basis_u[1] + ps * basis_v[1]),
                origin[2]
                    + ax[2] * ((step - 0.35) * rise)
                    + radius * (pc * basis_u[2] + ps * basis_v[2]),
            ];
            let next_theta = (step + 0.35) * step_rad;
            let (ns, nc) = next_theta.sin_cos();
            let c_atom = [
                origin[0]
                    + ax[0] * ((step + 0.35) * rise)
                    + radius * (nc * basis_u[0] + ns * basis_v[0]),
                origin[1]
                    + ax[1] * ((step + 0.35) * rise)
                    + radius * (nc * basis_u[1] + ns * basis_v[1]),
                origin[2]
                    + ax[2] * ((step + 0.35) * rise)
                    + radius * (nc * basis_u[2] + ns * basis_v[2]),
            ];
            let o_atom = [
                c_atom[0] + ax[0] * 1.23,
                c_atom[1] + ax[1] * 1.23,
                c_atom[2] + ax[2] * 1.23,
            ];
            let cb = [
                ca[0] + 1.52 * (cos_t * basis_u[0] + sin_t * basis_v[0]),
                ca[1] + 1.52 * (cos_t * basis_u[1] + sin_t * basis_v[1]),
                ca[2] + 1.52 * (cos_t * basis_u[2] + sin_t * basis_v[2]),
            ];
            BackboneResidueAtoms {
                n: n_atom,
                ca,
                c: c_atom,
                o: o_atom,
                cb,
            }
        })
        .collect()
}

fn build_extended_coil_segment(
    len: usize,
    start: [f32; 3],
    step: [f32; 3],
) -> Vec<BackboneResidueAtoms> {
    (0..len)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "synthetic coil len < 128")]
            let t = i as f32;
            let ca = [
                start[0] + t * step[0],
                start[1] + t * step[1],
                start[2] + t * step[2],
            ];
            BackboneResidueAtoms {
                n: [ca[0] - 1.2, ca[1] + 0.5, ca[2]],
                ca,
                c: [ca[0] + 1.2, ca[1] - 0.5, ca[2]],
                o: [ca[0] + 1.2, ca[1] - 1.7, ca[2]],
                cb: [ca[0], ca[1], ca[2] + 1.5],
            }
        })
        .collect()
}

fn run_wave1b_chain_diags(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    biology: ChainBiologyClass,
    post_sp_cys_count: u16,
    include_rescue: bool,
) -> Vec<ConstructDiagnosticItemDto> {
    let clade_outcome = CladeEvalOutcome::NoCluster;
    let (pross_outcome, serp_outcome) = if !include_rescue {
        (
            RescueTrackOutcome::NotRequested,
            RescueTrackOutcome::NotRequested,
        )
    } else if chain.surface_audit.is_none() {
        (
            RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
            ),
            RescueTrackOutcome::Skipped(
                crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
            ),
        )
    } else if let Some(ref r) = chain.construct_rescue {
        (
            RescueTrackOutcome::from_proposals(r.pross_rescue_mutations.clone()),
            RescueTrackOutcome::from_proposals(r.serp_patches.clone()),
        )
    } else {
        (
            RescueTrackOutcome::NoneNeeded,
            RescueTrackOutcome::NoneNeeded,
        )
    };
    let surface_cys_eval =
        SurfaceCysEval::from_surface_audit(chain.surface_audit.as_ref(), intent, &chain.cofactors);
    let linker_eval = LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_name: None,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            intent,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology,
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count,
        clade_outcome: &clade_outcome,
        fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
        pross_outcome: &pross_outcome,
        serp_outcome: &serp_outcome,
        surface_cys_eval: &surface_cys_eval,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &linker_eval,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    })
}

const REQ1_TWO_DOMAIN_SEQ: &str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQGGGGSGGGGSDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHYLAGKD";

fn build_req1_domain_vault(
    dir: &std::path::Path,
) -> anyhow::Result<Arc<VaultReader<LocalMmapStorage>>> {
    let seq = parse_res(REQ1_TWO_DOMAIN_SEQ);
    let dom_path = dir.join("pfam_dom.pvault");
    let mut dw = VaultWriter::new(TopologyMode::Monolithic);
    dw.add_cluster(IngestCluster {
        family_accession: "PF00001".to_owned(),
        family_id_name: "DomA".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; 45],
        centroid: seq[0..45].to_vec(),
        members: vec![
            IngestMember::centroid("P11111/1-45".to_owned(), "DomA".to_owned(), None, 45),
            IngestMember::aligned_member(
                "P22222/1-45".to_owned(),
                "DomA".to_owned(),
                None,
                45,
                100,
                100,
                SequenceDelta {
                    start_pos: 0,
                    ops: Vec::new(),
                },
            ),
        ],
    })?;
    dw.add_cluster(IngestCluster {
        family_accession: "PF00002".to_owned(),
        family_id_name: "DomB".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; 46],
        centroid: seq[54..100].to_vec(),
        members: vec![
            IngestMember::centroid("P11111/55-100".to_owned(), "DomB".to_owned(), None, 46),
            IngestMember::aligned_member(
                "P22222/55-100".to_owned(),
                "DomB".to_owned(),
                None,
                46,
                100,
                100,
                SequenceDelta {
                    start_pos: 0,
                    ops: Vec::new(),
                },
            ),
        ],
    })?;
    dw.finish(&dom_path)?;
    Ok(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &dom_path,
    )?)?))
}

#[test]
fn wave1b_req1_pdom_uniref30_sibling_fallback() -> anyhow::Result<()> {
    assert_eq!(
        extract_canonical_uniprot_stem("UniRef100_P01857"),
        Some("P01857")
    );
    assert_eq!(
        extract_canonical_uniprot_stem("UniRef30_A0A0B4J1X5"),
        Some("A0A0B4J1X5")
    );
    assert_eq!(
        extract_canonical_uniprot_stem("UniRef100_UPI0001234567"),
        None
    );
    assert!(is_uniparc_accession("UniRef100_UPI0001234567"));
    assert!(!is_uniparc_accession("UniRef100_P01857"));

    let tmp = tempfile::tempdir()?;
    let seq = parse_res(REQ1_TWO_DOMAIN_SEQ);
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let dom_reader = build_req1_domain_vault(tmp.path())?;

    // UniRef30-like cluster where centroid + first 45 siblings are `UPI...` (past old 32-member
    // window!), followed by canonical UniProtKB Tier-2 sibling `UniRef100_P11111` at 60% id / 90% cov!
    let v1_path = tmp.path().join("uniref_sib.pvault");
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    let mut members1 = vec![IngestMember::centroid(
        "UniRef100_UPI0000000001".to_owned(),
        "UniParc centroid".to_owned(),
        None,
        len_u16,
    )];
    for k in 2..=46u32 {
        members1.push(IngestMember::aligned_member(
            format!("UniRef100_UPI000000{k:04}"),
            "UniParc sibling".to_owned(),
            None,
            len_u16,
            95,
            95,
            SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        ));
    }
    members1.push(IngestMember::aligned_member(
        "UniRef100_P11111".to_owned(),
        "Canonical UniProtKB Tier-2 sibling".to_owned(),
        None,
        len_u16,
        60,
        90,
        SequenceDelta {
            start_pos: 0,
            ops: Vec::new(),
        },
    ));
    w1.add_cluster(IngestCluster {
        family_accession: "UR00001".to_owned(),
        family_id_name: "UpiCluster".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq.len()],
        centroid: seq,
        members: members1,
    })?;
    w1.finish(&v1_path)?;
    let r1 = Arc::new(VaultReader::open(LocalMmapStorage::open(&v1_path)?)?);
    let svc1 = VaultService::new(r1).with_domain_vaults(vec![dom_reader]);
    let rep1 = svc1.audit_construct(&ConstructAuditQuery::new(&format!(
        ">Q1\n{REQ1_TWO_DOMAIN_SEQ}"
    )))?;
    assert_eq!(
        rep1.chains[0].domains.len(),
        2,
        "Tier-2 canonical UniProtKB sibling past 45 UPI siblings must rescue both .pdom domains: {:?}",
        rep1.chains[0].domains
    );
    assert_eq!(
        rep1.chains[0].domains[0].source,
        ConstructDomainSource::PfamPdom
    );
    Ok(())
}

#[test]
fn wave1b_req1_pdom_secondary_uniprot_centroid_fallback() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let seq = parse_res(REQ1_TWO_DOMAIN_SEQ);
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let dom_reader = build_req1_domain_vault(tmp.path())?;

    // Primary cluster has ONLY `UPI...` accessions, while secondary homologous cluster
    // `cluster_hits[1]` has canonical centroid `UniRef100_P22222` at cov_query >= 80!
    let mut seq_mut = seq.clone();
    seq_mut[10] = Residue::A;
    seq_mut[11] = Residue::A;
    let v2_path = tmp.path().join("uniref_sec.pvault");
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    w2.add_cluster(IngestCluster {
        family_accession: "UR00010".to_owned(),
        family_id_name: "OnlyUpiCluster".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq.len()],
        centroid: seq,
        members: vec![IngestMember::centroid(
            "UniRef100_UPI0009990001".to_owned(),
            "Only UPI".to_owned(),
            None,
            len_u16,
        )],
    })?;
    w2.add_cluster(IngestCluster {
        family_accession: "UR00011".to_owned(),
        family_id_name: "SecUniProtCluster".to_owned(),
        col_entropy_bins: vec![EntropyBin::Low; seq_mut.len()],
        centroid: seq_mut,
        members: vec![IngestMember::centroid(
            "UniRef100_P22222".to_owned(),
            "Secondary UniProt centroid".to_owned(),
            None,
            len_u16,
        )],
    })?;
    w2.finish(&v2_path)?;
    let r2 = Arc::new(VaultReader::open(LocalMmapStorage::open(&v2_path)?)?);
    let svc2 = VaultService::new(r2).with_domain_vaults(vec![dom_reader]);
    let rep2 = svc2.audit_construct(&ConstructAuditQuery::new(&format!(
        ">Q2\n{REQ1_TWO_DOMAIN_SEQ}"
    )))?;
    assert_eq!(
        rep2.chains[0].domains.len(),
        2,
        "Secondary canonical UniProtKB centroid in cluster_hits[1..4] must rescue .pdom domains when primary centroid is UPI: {:?}",
        rep2.chains[0].domains
    );
    Ok(())
}

#[test]
fn wave1b_req2_authoritative_ig_veto_unit_predicates() {
    // 1. Pfam .pdom accession + short-ID recognition
    for tok in [
        "PF07686",
        "PF07686.24",
        "PF07686 (V-set)",
        "V-set",
        "PF07654",
        "C1-set",
        "PF00047",
        "ig",
    ] {
        assert!(
            is_ig_pfam_family_name(tok),
            "expected Ig Pfam match for {tok}"
        );
    }
    for non_ig in ["PF00106", "FabI", "adh_short", "PF00959 (Phage_lysozyme)"] {
        assert!(
            !is_ig_pfam_family_name(non_ig),
            "unexpected Ig Pfam match for {non_ig}"
        );
    }

    // 2. Lefranc (2003) IMGT V-domain triad on Trastuzumab VH (`WVRQ`), VL (`WYQQ`),
    //    human IGKV2 (`WYLQ`), and human IGKV4-1 (17 intervening CDR1 residues -> `w - c1 = 18`)!
    let trastuzumab_vh = parse_res(
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
    );
    let trastuzumab_vl = parse_res(
        "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
    );
    let human_igkv2_wylq = parse_res(
        "DIVMTQSPLSLPVTPGEPASISCRSSQSLLHSNGYNYLDWYLQKPGQSPQLLIYLGSNRASGVPDRFSGSGSGTDFTLKISRVEAEDVGVYYCMQALQTPWTFGQGTKVEIK",
    );
    let human_igkv4_long_cdr1 = parse_res(
        "DIVMTQSPDSLAVSLGERATINCKSSQSVLYSSNNKNYLAWYQQKPGQPPKLLIYWASTRESGVPDRFSGSGSGTDFTLTISSLQAEDVAVYYCQQYYSTPLTFGGGTKVEIK",
    );
    assert!(has_imgt_v_domain_framework_triad(&trastuzumab_vh));
    assert!(has_imgt_v_domain_framework_triad(&trastuzumab_vl));
    assert!(has_imgt_v_domain_framework_triad(&human_igkv2_wylq));
    assert!(has_imgt_v_domain_framework_triad(&human_igkv4_long_cdr1));

    // 3. PROSITE PS00290 (`IG_MHC`) and pre-DOMAK `.pdom` flag preserve veto even after DOMAK overwrite
    let dummy_seq = parse_res(&"A".repeat(80));
    let domak_domains = vec![
        ConstructDomainSpanDto {
            span: ConstructSpan1::from_raw_1based(1, 35).expect("s1"),
            source: ConstructDomainSource::Domak3d,
            label: "Domain 1".to_owned(),
        },
        ConstructDomainSpanDto {
            span: ConstructSpan1::from_raw_1based(45, 80).expect("s2"),
            source: ConstructDomainSource::Domak3d,
            label: "Domain 2".to_owned(),
        },
    ];
    assert!(is_authoritative_ig_domain_chain(
        true,
        &domak_domains,
        &[],
        &dummy_seq
    ));
    let ps00290_motif = vec![MatchedCatalogMotifDto {
        handle: "@PS00290".to_owned(),
        id: "PS00290".to_owned(),
        secondary_id: Some("IG_MHC".to_owned()),
        name: "Immunoglobulins and MHC".to_owned(),
        pattern: "[FY]-{L}-C-{PGAD}-[VA]-{LC}-H".to_owned(),
        category: MotifCategory::PrositeOfficial,
        category_label: "PROSITE".to_owned(),
        source: MotifCatalogSource::Prosite,
        description: "Immunoglobulins and MHC signature".to_owned(),
        is_3di: false,
        high_frequency: false,
        spans: vec![ConstructSpan1::from_raw_1based(10, 16).expect("10..=16")],
    }];
    assert!(is_authoritative_ig_domain_chain(
        false,
        &domak_domains,
        &ps00290_motif,
        &dummy_seq
    ));
}

#[test]
fn wave1b_req2_end_to_end_ig_veto_preserves_fabi_orthologs() -> anyhow::Result<()> {
    // Trastuzumab VH suppresses backup orthologs, while a globular enzyme even with `"FabI"` in
    // its header/description keeps SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE!
    let trastuzumab_vh = parse_res(
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
    );
    let fabi_wt = "MKTAYICKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEEAVQVKVKCLPDGQFEVVHS";
    let fabi_better = fabi_wt.replace('C', "S");
    let vh_wt_str: String = trastuzumab_vh.iter().map(|r| r.to_char()).collect();
    let vh_better = "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYDSRWGGDGFYAMDYWGQGTLVTVSS";
    let tmp = tempfile::tempdir()?;
    let v_path = tmp.path().join("ig_vs_fabi.pvault");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID VhCluster\n\
         #=GS P01857 DE Centroid\n\
         #=GS P01858 DE Alt\n\
         P01857 {vh_wt_str}\n\
         P01858 {vh_better}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FabICluster\n\
         #=GS FABI_ECOLI DE Enoyl-[acyl-carrier-protein] reductase FabI\n\
         #=GS FABI_SALTY DE Enoyl-[acyl-carrier-protein] reductase FabI\n\
         FABI_ECOLI {fabi_wt}\n\
         FABI_SALTY {fabi_better}\n//\n"
    );
    let mut w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        w.add_cluster(c)
    })?;
    w.finish(&v_path)?;

    let svc = VaultService::new(Arc::new(VaultReader::open(LocalMmapStorage::open(
        &v_path,
    )?)?));
    let vh_fasta = format!(">VH\n{vh_wt_str}");
    let mut q_vh = ConstructAuditQuery::new(&vh_fasta);
    q_vh.include_rescue = true;
    let rep_vh = svc.audit_construct(&q_vh)?;
    assert!(
        rep_vh.chains[0].backup_orthologs.is_empty(),
        "IMGT V-domain triad must veto backup ortholog collection on VH: {:?}",
        rep_vh.chains[0].backup_orthologs
    );
    assert!(
        !rep_vh
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE"),
        "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE must be suppressed on VH"
    );

    let fabi_fasta = format!(">FabI_enzyme\n{fabi_wt}");
    let mut q_fabi = ConstructAuditQuery::new(&fabi_fasta);
    q_fabi.include_rescue = true;
    let rep_fabi = svc.audit_construct(&q_fabi)?;
    assert!(
        !rep_fabi.chains[0].backup_orthologs.is_empty(),
        "Non-Ig FabI enzyme must preserve backup ortholog rescue"
    );
    assert!(
        rep_fabi
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE"),
        "Non-Ig FabI enzyme must preserve SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE"
    );
    Ok(())
}

/// Builds a 24-aa packed antiparallel 2-helix hairpin domain (12 aa helix-1 along `+x`,
/// 12 aa helix-2 folded back along `-x` at `y = 5.5 Å`) so both terminal SSEs make genuine
/// non-local tertiary $C_\alpha$ contacts (`<= 8.0 Å`, `|i - j| >= 5`) with the domain core.
fn build_packed_hairpin_domain_24(origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let mut atoms = build_ideal_alpha_helix_segment(12, origin, [1.0, 0.0, 0.0]);
    atoms.extend(build_ideal_alpha_helix_segment(
        12,
        [origin[0] + 16.5, origin[1] + 5.5, origin[2]],
        [-1.0, 0.0, 0.0],
    ));
    atoms
}

#[test]
fn wave1b_req3_3d_dssp_linker_tightening_polymer_gap_delta_loop_and_symmetry() {
    // 1. Two 24-aa packed antiparallel 2-helix domains whose Kabsch-Sander DSSP `Helix` termini
    //    leave an exact 2-aa unstructured `GS` gap (pos 24..=25: Domain A C-cap `G` + Domain B
    //    N-cap `S`) inside wide Pfam margins (`1..=14`, `35..=48`, 20-aa raw gap), stretched across
    //    `>= 7.0 Å` -> tightened to `24..=25`, classified `"flexible_gs"`, and flagged strained!
    let seq_2aa = parse_res(&format!("{}GS{}", "A".repeat(23), "A".repeat(23)));
    let mut atoms_2aa = build_packed_hairpin_domain_24([0.0, 0.0, 0.0]);
    atoms_2aa.extend(build_packed_hairpin_domain_24([40.0, 0.0, 0.0]));
    let p3d_2aa = build_synthetic_precomputed_3d(&seq_2aa, atoms_2aa, None);
    let proj_2aa = crate::projection::AtomConstructProjection::build(&p3d_2aa, &seq_2aa);
    let wide_spans = [
        ConstructSpan1::from_raw_1based(1, 14).expect("d1"),
        ConstructSpan1::from_raw_1based(35, 48).expect("d2"),
    ];
    let linkers_2aa = evaluate_3d_anchored_inter_domain_linkers(
        &seq_2aa,
        &wide_spans,
        Some((&p3d_2aa, &proj_2aa)),
        ConstructCompartmentIntent::Secreted,
    );
    assert_eq!(
        linkers_2aa.len(),
        1,
        "expected 1 tightened linker: {linkers_2aa:?}"
    );
    assert_eq!(linkers_2aa[0].sequence, "GS");
    assert_eq!(
        linkers_2aa[0].linker_class,
        pvault_core::biophysics::LinkerClass::FlexibleGs
    );
    assert!(
        linkers_2aa[0].is_geometrically_strained,
        "2-aa GS linker stretched across >7 Å must be flagged as geometrically strained: {:?}",
        linkers_2aa[0]
    );

    // Unstrained 2-aa `GS` linker (`d_ee < 3.50 * 2 = 7.0 Å`): place Domain B origin directly
    // adjacent to Domain A's C-term helix-2 end (`[0, 5.5, 0]`) at 4.0 Å separation
    let mut atoms_relaxed = build_packed_hairpin_domain_24([0.0, 0.0, 0.0]);
    atoms_relaxed.extend(build_packed_hairpin_domain_24([0.0, 11.5, 4.0]));
    // Re-check distance between anchor_a (idx 22) and anchor_b (idx 25) is < 7.0 Å
    let ca_a = atoms_relaxed[22].ca;
    atoms_relaxed[25].ca = [ca_a[0] + 4.5, ca_a[1], ca_a[2]];
    let p3d_rel = build_synthetic_precomputed_3d(&seq_2aa, atoms_relaxed, None);
    let proj_rel = crate::projection::AtomConstructProjection::build(&p3d_rel, &seq_2aa);
    let linkers_rel = evaluate_3d_anchored_inter_domain_linkers(
        &seq_2aa,
        &wide_spans,
        Some((&p3d_rel, &proj_rel)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(linkers_rel.len(), 1);
    assert_eq!(
        linkers_rel[0].linker_class,
        pvault_core::biophysics::LinkerClass::FlexibleGs
    );
    assert!(!linkers_rel[0].is_geometrically_strained);

    // 2. 4-aa `GGGS` linker (inside pvault-core's 4..=60 natural_interdomain band!) must upgrade
    //    in-place with ZERO duplicates and flag geometric strain when stretched (`>= 14.0 Å`)!
    let seq_4aa = parse_res(&format!("{}GGGS{}", "A".repeat(23), "A".repeat(23)));
    let mut atoms_4aa = build_packed_hairpin_domain_24([0.0, 0.0, 0.0]);
    atoms_4aa.extend(build_extended_coil_segment(
        2,
        [20.0, 5.5, 0.0],
        [8.0, 0.0, 0.0],
    ));
    atoms_4aa.extend(build_packed_hairpin_domain_24([50.0, 0.0, 0.0]));
    let p3d_4aa = build_synthetic_precomputed_3d(&seq_4aa, atoms_4aa, None);
    let proj_4aa = crate::projection::AtomConstructProjection::build(&p3d_4aa, &seq_4aa);
    let wide_4aa = [
        ConstructSpan1::from_raw_1based(1, 14).expect("d1"),
        ConstructSpan1::from_raw_1based(37, 50).expect("d2"),
    ];
    let linkers_4aa = evaluate_3d_anchored_inter_domain_linkers(
        &seq_4aa,
        &wide_4aa,
        Some((&p3d_4aa, &proj_4aa)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        linkers_4aa.len(),
        1,
        "4-aa GGGS upgrade must replace natural_interdomain in-place with 0 duplicates: {linkers_4aa:?}"
    );
    assert_eq!(linkers_4aa[0].sequence, "GGGS");
    assert_eq!(
        linkers_4aa[0].linker_class,
        pvault_core::biophysics::LinkerClass::FlexibleGs
    );
    assert!(linkers_4aa[0].is_geometrically_strained);
}

#[test]
fn wave1b_req3_natural_interdomain_connector_remains_unstrained() {
    // Natural multi-domain connector (`KVDKQ`, non-GS, no Δloop) remains unstrained (`INV-AUDIT-COMMERCIAL-SUITE`)
    let seq_nat = parse_res(&format!("{}KVDKQ{}", "A".repeat(24), "A".repeat(24)));
    let mut atoms_nat = build_ideal_alpha_helix_segment(24, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_nat.extend(build_extended_coil_segment(
        5,
        [40.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
    ));
    atoms_nat.extend(build_ideal_alpha_helix_segment(
        24,
        [70.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let p3d_nat = build_synthetic_precomputed_3d(&seq_nat, atoms_nat, None);
    let proj_nat = crate::projection::AtomConstructProjection::build(&p3d_nat, &seq_nat);
    let wide_nat = [
        ConstructSpan1::from_raw_1based(1, 20).expect("d1"),
        ConstructSpan1::from_raw_1based(34, 53).expect("d2"),
    ];
    let linkers_nat = evaluate_3d_anchored_inter_domain_linkers(
        &seq_nat,
        &wide_nat,
        Some((&p3d_nat, &proj_nat)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(linkers_nat.len(), 1);
    assert_eq!(
        linkers_nat[0].linker_class,
        pvault_core::biophysics::LinkerClass::NaturalInterdomain
    );
    assert!(
        !linkers_nat[0].is_geometrically_strained,
        "Natural inter-domain connector must NEVER trigger geometric strain"
    );
}

#[test]
fn wave1b_req3_polymer_gap_delta_loop_and_non_monotone() {
    // Experimental PDB template with missing-density `PolymerGapRun` across a `Δloop` deletion
    // (adjacent modeled atoms `atom_b - atom_a - 1 == 0`, missing_residues = 15 >= 8 + 3) +
    // hydrophobic 8-aa `Δloop` linker (`VLVLGSLV`, GRAVY > 0.50) -> 0 duplicates, preserves
    // `hydrophobic_collapse_risk`, and detects geometric strain!
    let seq_dloop = parse_res(&format!("{}VLVLGSLV{}", "A".repeat(24), "A".repeat(24)));
    let mut atoms_dloop = build_ideal_alpha_helix_segment(24, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_dloop.extend(build_ideal_alpha_helix_segment(
        24,
        [75.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let mut p3d_dloop =
        build_synthetic_precomputed_3d(&parse_res(&"A".repeat(48)), atoms_dloop, None);
    p3d_dloop.resolved_3d.ensemble.state0.gap_runs = vec![PolymerGapRun::new(24, 15)];
    let mut c2a = vec![None; seq_dloop.len()];
    let mut a2c = vec![None; 48];
    for i in 0..24u16 {
        c2a[usize::from(i)] = pvault_core::types::ModelAtomIdx0::new(i);
        a2c[usize::from(i)] = pvault_core::types::ConstructPos0::new(i);
    }
    for i in 0..24u16 {
        c2a[usize::from(32 + i)] = pvault_core::types::ModelAtomIdx0::new(24 + i);
        a2c[usize::from(24 + i)] = pvault_core::types::ConstructPos0::new(32 + i);
    }
    let proj_dloop = crate::projection::AtomConstructProjection {
        atom_to_construct: a2c,
        construct_to_atom: c2a,
        is_identity: false,
    };
    let spans_dloop = [
        ConstructSpan1::from_raw_1based(1, 24).expect("d1"),
        ConstructSpan1::from_raw_1based(33, 56).expect("d2"),
    ];
    let linkers_dloop = evaluate_3d_anchored_inter_domain_linkers(
        &seq_dloop,
        &spans_dloop,
        Some((&p3d_dloop, &proj_dloop)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        linkers_dloop.len(),
        1,
        "Hydrophobic Δloop gap must upgrade in-place with 0 duplicates: {linkers_dloop:?}"
    );
    assert_eq!(
        linkers_dloop[0].linker_class,
        pvault_core::biophysics::LinkerClass::HydrophobicCollapseRisk
    );
    assert!(
        linkers_dloop[0].is_geometrically_strained,
        "PolymerGapRun missing-density Δloop must detect geometric strain"
    );

    // 5. Non-monotone projection (`atom_b <= atom_a`) and NaN anchor coords abstain safely without panic
    let mut proj_rev = proj_dloop.clone();
    proj_rev.construct_to_atom[23] = pvault_core::types::ModelAtomIdx0::new(40);
    proj_rev.construct_to_atom[32] = pvault_core::types::ModelAtomIdx0::new(10);
    let linkers_rev = evaluate_3d_anchored_inter_domain_linkers(
        &seq_dloop,
        &spans_dloop,
        Some((&p3d_dloop, &proj_rev)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        linkers_rev.iter().all(|l| !l.is_geometrically_strained),
        "Non-monotone atom_b <= atom_a must not underflow or falsely trigger Δloop strain"
    );
}

#[test]
fn wave1b_req3_nan_anchors_and_solvent_exposed_eaaak_symmetry() {
    let seq_2aa = parse_res(&format!("{}GS{}", "A".repeat(24), "A".repeat(24)));
    let wide_spans = [
        ConstructSpan1::from_raw_1based(1, 18).expect("d1"),
        ConstructSpan1::from_raw_1based(33, 50).expect("d2"),
    ];
    let mut atoms_nan = build_ideal_alpha_helix_segment(24, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_nan.extend(build_extended_coil_segment(
        2,
        [40.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ));
    atoms_nan.extend(build_ideal_alpha_helix_segment(
        24,
        [70.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let p3d_ref = build_synthetic_precomputed_3d(&seq_2aa, atoms_nan.clone(), None);
    let proj_2aa = crate::projection::AtomConstructProjection::build(&p3d_ref, &seq_2aa);
    atoms_nan[23].ca[0] = f32::NAN;
    let p3d_nan = build_synthetic_precomputed_3d(&seq_2aa, atoms_nan, None);
    let linkers_nan = evaluate_3d_anchored_inter_domain_linkers(
        &seq_2aa,
        &wide_spans,
        Some((&p3d_nan, &proj_2aa)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(linkers_nan.iter().all(|l| !l.is_geometrically_strained));

    // Solvent-exposed helical `(EAAAK)2` linker flush with Domain A helix (helix-to-coil asymmetric
    // termini) AND full-gap bridging SSE both remain Unassigned (never swallowed into Domain A/B)!
    let seq_eaaak = parse_res(&format!("{}EAAAKEAAAK{}", "A".repeat(20), "A".repeat(20)));
    let atoms_eaaak = build_ideal_alpha_helix_segment(50, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let p3d_eaaak = build_synthetic_precomputed_3d(&seq_eaaak, atoms_eaaak, None);
    let proj_eaaak = crate::projection::AtomConstructProjection::build(&p3d_eaaak, &seq_eaaak);
    let spans_eaaak = [
        ConstructSpan1::from_raw_1based(1, 20).expect("d1"),
        ConstructSpan1::from_raw_1based(31, 50).expect("d2"),
    ];
    let linkers_eaaak = evaluate_3d_anchored_inter_domain_linkers(
        &seq_eaaak,
        &spans_eaaak,
        Some((&p3d_eaaak, &proj_eaaak)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        linkers_eaaak.iter().any(|l| {
            l.linker_class == pvault_core::biophysics::LinkerClass::RigidHelicalEaaak
                && l.sequence.contains("EAAAK")
        }),
        "Full-gap bridging EAAAK helical linker must stay Unassigned and detected: {linkers_eaaak:?}"
    );

    // Non-bridging flush helix-to-coil asymmetric solvent-exposed EAAAK (20 helix + 10 EAAAK helix +
    // 2 coil + 20 helix): EAAAK must NOT be absorbed into Domain A despite flush helix continuity!
    let seq_asym = parse_res(&format!("{}EAAAKEAAAKGG{}", "A".repeat(20), "A".repeat(20)));
    let mut atoms_asym = build_ideal_alpha_helix_segment(30, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    atoms_asym.extend(build_extended_coil_segment(
        2,
        [46.0, 0.0, 0.0],
        [3.8, 0.0, 0.0],
    ));
    atoms_asym.extend(build_ideal_alpha_helix_segment(
        20,
        [54.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ));
    let p3d_asym = build_synthetic_precomputed_3d(&seq_asym, atoms_asym, None);
    let proj_asym = crate::projection::AtomConstructProjection::build(&p3d_asym, &seq_asym);
    let spans_asym = [
        ConstructSpan1::from_raw_1based(1, 20).expect("d1"),
        ConstructSpan1::from_raw_1based(33, 52).expect("d2"),
    ];
    let linkers_asym = evaluate_3d_anchored_inter_domain_linkers(
        &seq_asym,
        &spans_asym,
        Some((&p3d_asym, &proj_asym)),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        linkers_asym.iter().any(|l| {
            l.linker_class == pvault_core::biophysics::LinkerClass::RigidHelicalEaaak
                && l.sequence.contains("EAAAKEAAAK")
        }),
        "Asymmetric flush solvent-exposed EAAAK helix must remain Unassigned: {linkers_asym:?}"
    );
}

fn run_wave1b_default_diags(
    ch: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
    rescue_none_needed: bool,
) -> Vec<ConstructDiagnosticItemDto> {
    run_wave1b_chain_diags(
        ch,
        intent,
        derive_test_biology_class(ch),
        post_sp_cys_count,
        rescue_none_needed,
    )
}

#[test]
fn wave1b_req4_monomer_pdb_novelty_floor_and_short_peptide_guards() {
    // 1. Random low-TM hits (2J9U TM=0.343, 4V7R TM=0.351, NaN TM) are rejected -> NovelMonomer
    let bad_alphabet = mk_mono_hit("2J9U_A", 37, 37, 10, 0.343);
    let bad_denovo = mk_mono_hit("4V7R_A", 20, 40, 40, 0.351);
    let bad_nan = mk_mono_hit("9NAN_A", 25, 60, 50, f32::NAN);
    assert!(!passes_monomer_pdb_novelty_floor(&bad_alphabet));
    assert!(!passes_monomer_pdb_novelty_floor(&bad_denovo));
    assert!(!passes_monomer_pdb_novelty_floor(&bad_nan));

    let mut csr_bad = ChainStructuralHitCsr::with_chain_capacity(1);
    csr_bad.push_chain_hits(vec![bad_alphabet, bad_denovo, bad_nan]);
    let eval_bad = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &csr_bad, None);
    assert_eq!(
        eval_bad.novelty_status,
        ConstructNoveltyStatus::NovelMonomer
    );
    assert!(eval_bad.shared_pdb_assemblies.is_empty());

    // 2. Xu & Zhang (2010) branch: TM >= 0.50 && aln_len >= 30 -> HomologComplexKnown
    let good_tm = mk_mono_hit("1ABC_A", 22, 65, 35, 0.55);
    assert!(passes_monomer_pdb_novelty_floor(&good_tm));
    let mut csr_tm = ChainStructuralHitCsr::with_chain_capacity(1);
    csr_tm.push_chain_hits(vec![good_tm]);
    let eval_tm = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &csr_tm, None);
    assert_eq!(
        eval_tm.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );

    // 3. Rost (1999) high-identity short-alignment branch (knottins/defensins/insulin): aln >= 20 && pct_id >= 50
    let good_knottin = mk_mono_hit("1INS_A", 58, 70, 24, 0.42);
    assert!(passes_monomer_pdb_novelty_floor(&good_knottin));
    let mut csr_short = ChainStructuralHitCsr::with_chain_capacity(1);
    csr_short.push_chain_hits(vec![good_knottin]);
    let eval_short =
        AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &csr_short, None);
    assert_eq!(
        eval_short.novelty_status,
        ConstructNoveltyStatus::HomologComplexKnown
    );

    // 4. AlreadySolved preserved even on short solved peptides (pct_id >= 85 && cov >= 80)
    let solved_short = mk_mono_hit("2SOL_A", 92, 90, 16, 0.40);
    assert!(passes_monomer_pdb_novelty_floor(&solved_short));
    let mut csr_sol = ChainStructuralHitCsr::with_chain_capacity(1);
    csr_sol.push_chain_hits(vec![solved_short]);
    let eval_sol = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &csr_sol, None);
    assert_eq!(
        eval_sol.novelty_status,
        ConstructNoveltyStatus::AlreadySolved
    );

    // 5. All-ShortPeptide1dOnly chains emit PDB_NOVELTY_SKIPPED + novelty_status == None (never PDB_NOVEL_TARGET_PASS)
    let short_chain = vec![ParsedFastaChain {
        chain_id: 1,
        header: "pep1".to_owned(),
        raw_header: "pep1".to_owned(),
        residues: vec![Residue::M],
        termini: SequenceTermini::default(),
    }];
    let mut csr_empty = ChainStructuralHitCsr::with_chain_capacity(1);
    csr_empty.push_chain_hits(Vec::new());
    let eval_skip = AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty_for_valid_chains(
        &short_chain,
        &csr_empty,
        None,
        &[ChainAuditExecutionMode::ShortPeptide1dOnly],
    );
    assert_eq!(eval_skip.novelty_status, ConstructNoveltyStatus::None);
    assert!(
        eval_skip
            .monomer_assembly_diagnostics
            .iter()
            .any(|d| d.code.as_str() == "PDB_NOVELTY_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped),
        "All-ShortPeptide1dOnly must emit PDB_NOVELTY_SKIPPED: {:?}",
        eval_skip.monomer_assembly_diagnostics
    );

    // 6. Ultra-short seq_len < 6 skips TERMINAL_BOUNDARY_CAP_PASS with TERMINAL_BOUNDARY_CAP_SKIPPED
    for len in [1usize, 5] {
        let ch = make_minimal_chain_dto(&vec![Residue::M; len]);
        let diags = run_wave1b_default_diags(
            &ch,
            ConstructCompartmentIntent::Cytosolic,
            ch.cys_count,
            false,
        );
        assert!(
            diags.iter().any(
                |d| d.code == AuditDiagnosticCode::TerminalBoundaryCapSkipped
                    && d.severity == ConstructDiagnosticSeverity::Skipped
            ),
            "seq_len={len}: {diags:?}"
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.code == AuditDiagnosticCode::TerminalBoundaryCapPass)
        );
    }
    let ch6 = make_minimal_chain_dto(&parse_res("MGGGGG"));
    let diags6 = run_wave1b_default_diags(
        &ch6,
        ConstructCompartmentIntent::Cytosolic,
        ch6.cys_count,
        false,
    );
    assert!(
        !diags6
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::TerminalBoundaryCapSkipped)
    );
}

#[test]
fn wave1b_req5_gpx1_sp_guard_and_where_filter_empty() -> anyhow::Result<()> {
    // 5a. GPX1 native N-term SP guard: suppresses Predicted SP under Cytosolic + pure cytoplasm +
    //     aligned native N-term (1..=30), while retaining warning on exogenous SP fusion, Curated SP,
    //     or mixed cytoplasm+secreted hints!
    assert!(is_pure_cytoplasm_compartment_hint(
        &["Cytoplasm".to_owned()]
    ));
    assert!(!is_pure_cytoplasm_compartment_hint(&[
        "Cytoplasm".to_owned(),
        "Secreted".to_owned()
    ]));
    let gpx1_native = parse_res(
        "MCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVR",
    );
    let gpx1_exog_sp = parse_res(
        "MRSLLILVLCFLPLAALGMCAARLAAAAAAAQSVYAFSARPLAGGEPVSLGSLRGKVLLIENVASLUGTTVRDYTQMNELQRRLGPRGLVVLGFPCNQFGHQENAKNEEILNSLKYVR",
    );
    assert!(is_native_cytoplasmic_nterm_aligned(
        &gpx1_native,
        &gpx1_native
    ));
    assert!(
        !is_native_cytoplasmic_nterm_aligned(&gpx1_exog_sp, &gpx1_native),
        "Exogenous SP fused onto cytosolic protein must fail native N-term alignment check"
    );

    let mut ch_gpx = make_minimal_chain_dto(&gpx1_native);
    ch_gpx.has_signal_peptide = false;
    ch_gpx.signal_peptide_provenance = None;
    ch_gpx.signal_peptide_cleavage_pos = None;
    ch_gpx.compartment_hints = vec!["Cytoplasm".to_owned()];

    let mut bio_suppressed = derive_test_biology_class(&ch_gpx);
    bio_suppressed.signal_peptide = ResolvedSignalPeptide::SuppressedCytoplasmic {
        raw_cleavage_pos: ConstructPos1::new(20).expect("20"),
    };
    let d_native = run_wave1b_chain_diags(
        &ch_gpx,
        ConstructCompartmentIntent::Cytosolic,
        bio_suppressed,
        ch_gpx.cys_count,
        false,
    );
    assert!(
        !d_native
            .iter()
            .any(|d| d.code.as_str() == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"),
        "Native cytoplasmic GPX1 must suppress SIGNAL_PEPTIDE_IN_CYTOSOLIC: {d_native:?}"
    );

    ch_gpx.has_signal_peptide = true;
    ch_gpx.signal_peptide_provenance = Some(SignalPeptideProvenance::Predicted);
    ch_gpx.signal_peptide_cleavage_pos = ConstructPos1::new(20);
    let d_exog = run_wave1b_chain_diags(
        &ch_gpx,
        ConstructCompartmentIntent::Cytosolic,
        derive_test_biology_class(&ch_gpx),
        ch_gpx.cys_count,
        false,
    );
    assert!(
        d_exog
            .iter()
            .any(|d| d.code.as_str() == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"),
        "Unverified/exogenous N-term must RETAIN SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );

    ch_gpx.signal_peptide_provenance = Some(SignalPeptideProvenance::Curated);
    assert!(
        run_wave1b_chain_diags(
            &ch_gpx,
            ConstructCompartmentIntent::Cytosolic,
            derive_test_biology_class(&ch_gpx),
            ch_gpx.cys_count,
            false,
        )
        .iter()
        .any(|d| d.code.as_str() == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"),
        "Curated SP must NEVER be suppressed by the Predicted GPX1 guard"
    );

    // Zero-match WHERE / candidate_seqs filter emits WHERE_FILTER_EMPTY Warning
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let empty_bm = RoaringBitmap::new();
    let mut q_empty = ConstructAuditQuery::new(
        ">Q\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS",
    );
    q_empty.candidate_seqs = Some(&empty_bm);
    let rep_empty = svc.audit_construct(&q_empty)?;
    assert!(
        rep_empty.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "WHERE_FILTER_EMPTY"
                && d.severity == ConstructDiagnosticSeverity::Warning
                && d.category == ConstructDiagnosticCategory::EvolutionaryEpistasis
        }),
        "Empty candidate_seqs WHERE filter must emit WHERE_FILTER_EMPTY Warning: {:?}",
        rep_empty.all_diagnostics()
    );
    assert!(
        !rep_empty
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "CLADE_CONSERVATION_SKIPPED"),
        "Empty WHERE filter must not masquerade as orphan CLADE_CONSERVATION_SKIPPED"
    );
    Ok(())
}

#[test]
fn wave1b_req5_unmodeled_cys_handshake_parity_and_rescue_none_needed() {
    // 5b. Unmodeled-Cys parity under Secreted (exact handshake-lemma conservation):
    let base_seq = parse_res(&"A".repeat(40));
    let mut ch_cys = make_minimal_chain_dto(&base_seq);

    // Case i: 2 modeled disulfide pairs (4 Cys) + 1 unmodeled Cys (`post_sp = 5`) -> Warning, no PASS
    ch_cys.surface_audit = Some(ChainSurfaceAuditDto {
        disulfide_pairs_total_count: 2,
        ..ChainSurfaceAuditDto::default()
    });
    let d_odd = run_wave1b_default_diags(&ch_cys, ConstructCompartmentIntent::Secreted, 5, false);
    assert!(
        d_odd
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"
                && d.severity == ConstructDiagnosticSeverity::Warning)
    );
    assert!(
        !d_odd
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_AND_CYS_PASS")
    );

    // Case ii: Odd interchain Cys (1) + even unmodeled disulfide pair (2, `post_sp = 3`) -> PASS!
    ch_cys.surface_audit = Some(ChainSurfaceAuditDto {
        interchain_disulfide_cysteines_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    let d_fab_even =
        run_wave1b_default_diags(&ch_cys, ConstructCompartmentIntent::Secreted, 3, false);
    assert!(
        !d_fab_even
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"),
        "Even unmodeled Cys (2) with 1 interchain SS must NOT falsely warn: {d_fab_even:?}"
    );
    assert!(
        d_fab_even
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_AND_CYS_PASS")
    );

    // Case iii: Odd interchain Cys (1) + odd unmodeled tail Cys (1, `post_sp = 2`) -> Warning!
    let d_fab_odd =
        run_wave1b_default_diags(&ch_cys, ConstructCompartmentIntent::Secreted, 2, false);
    assert!(
        d_fab_odd
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"
                && d.severity == ConstructDiagnosticSeverity::Warning),
        "1 interchain SS + 1 unmodeled tail Cys must warn: {d_fab_odd:?}"
    );
    assert!(
        !d_fab_odd
            .iter()
            .any(|d| d.code.as_str() == "SURFACE_3D_AND_CYS_PASS")
    );

    // Case iv: Split disulfide across missing-density loop (`post_sp = 6`: 2 modeled pairs [4] +
    //          1 modeled exposed_free + 1 unmodeled -> unpaired_or_unmodeled = 2 even) ->
    //          EXPOSED_FREE_CYSTEINE_3D fires, NO false ODD_CYSTEINE_COUNT_SECRETED!
    ch_cys.surface_audit = Some(ChainSurfaceAuditDto {
        disulfide_pairs_total_count: 2,
        exposed_free_cysteines: vec![pvault_3d::ExposedFreeCysDto {
            residue_1based: ConstructPos1::new(10).expect("10"),
            hse_up: 5,
            coord_8a: 8,
        }],
        exposed_free_cysteines_total_count: 1,
        ..ChainSurfaceAuditDto::default()
    });
    let d_split = run_wave1b_default_diags(&ch_cys, ConstructCompartmentIntent::Secreted, 6, false);
    assert!(
        d_split
            .iter()
            .any(|d| d.code.as_str() == "EXPOSED_FREE_CYSTEINE_3D")
    );
    assert!(
        !d_split
            .iter()
            .any(|d| d.code.as_str() == "ODD_CYSTEINE_COUNT_SECRETED"),
        "Split disulfide with even total unpaired+unmodeled (2) must NOT emit ODD_CYSTEINE_COUNT_SECRETED: {d_split:?}"
    );

    // 5c. Empty construct_rescue explanation -> PROSS_SERP_RESCUE_NONE_NEEDED
    let mut ch_resc = make_minimal_chain_dto(&base_seq);
    ch_resc.surface_audit = Some(ChainSurfaceAuditDto::default());
    ch_resc.construct_rescue = Some(ConstructRescueReportDto {
        pross_rescue_mutations: Vec::new(),
        serp_patches: Vec::new(),
        pross_rescue_source: None,
        rescue_note: None,
    });
    let d_resc = run_wave1b_default_diags(
        &ch_resc,
        ConstructCompartmentIntent::Cytosolic,
        ch_resc.cys_count,
        true,
    );
    assert!(
        d_resc
            .iter()
            .any(|d| d.code.as_str() == "PROSS_SERP_RESCUE_NONE_NEEDED"
                && d.severity == ConstructDiagnosticSeverity::Pass),
        "Empty construct_rescue with no abstentions must emit PROSS_SERP_RESCUE_NONE_NEEDED: {d_resc:?}"
    );
}
