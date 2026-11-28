//! Regression tests for PR 1 (`pr1-3d-template-authority`):
//! - Req 1 (`INV-PR1-TEMPLATE-AUTHORITY-1`): Stage 2→3 single 3D template authority for multimer
//!   co-complexes and exact monomers, explicit `--cluster-id`/header-pin precedence, and AFDB
//!   disorder-track preservation.
//! - Req 2 (`INV-PR1-NOVELTY-COV-FLOOR-2`): Non-zero query coverage floor (`cov_query >= 1`) in
//!   monomer and multimer Stage-5 PDB novelty (`SYN-1`).
//! - Req 3 (`INV-PR1-STRUCTURAL-MODEL-SSOT-3`): Unified `ChainStructuralModel` ownership, N-/C-term
//!   bifurcated rebasing, and `PrimaryChainMpnnHandoff` handoff.
//! - Req 4 (`INV-PR1-NGLYC-STERIC-RECONCILE-4`): 3D-sterically-filtered `@n_glycosylation`
//!   reconciliation, bounded `SecretedNglycStericallyFiltered` (`Info`) diagnostic, 1D fallback, and
//!   mutual exclusion with `SecretedNglycSkipped` / `EColi` / `Cytosolic` / `AmbiguousAbstain`.
//! - Req 5 (`INV-PR1-COHERENCE-FIREWALL-5`): Stage-5 Coherence Rules 20, 27
//!   (`SolvedPdbTemplateDrift`), and 28 (`NglycMotifStericContradiction`).

use super::super::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, ChainTopologyClass, ContextualMotifContext,
    NglycStericFilterReason, ResolvedSignalPeptide, StericallyFilteredNglycSite,
    partition_chain_motifs, partition_chain_motifs_with_posteriors,
};
use super::super::coherence::{CoherenceViolationKind, check_report_coherence};
use super::super::diagnostics::{
    AuditSuiteRequestFlags, ChainDiagnosticsInput, ChainSupplementalDiagInputs,
    OneDDiagnosticsContext, OrthologComplexContext, build_single_chain_diagnostics_with_extras,
};
use super::super::multimer::passes_monomer_pdb_novelty_floor;
use super::super::structural_model::ChainStructuralModel;
use super::super::*;
use super::fixtures::{make_minimal_chain_dto, synthesize_compact_globular_backbone};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{
    BayesianDecisionTier, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, DetectedTerminalTagDto,
    EvidenceTrail, ExpressionHost, LoopSidednessPosterior, MembraneNTermTopology,
    Nglyc3dDisulfideProximity, Nglyc3dLocalFold, TagTerminus, TerminalTagKind, TopologySpanDto,
    TopologySpanKind,
};
use pvault_core::types::{
    CanonicalSpan0, Construct, ConstructPos1, ConstructSpan1, ExperimentalResolution, FrameMask,
    FrameMaskRef, ModelAtomSpan1, PolypeptideSlice, Residue, StructureSource, TaxId, TopologyMode,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_query::service::colabfold::ChainStructuralHitCsr;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, P3dStructuralSearchHitDto, StructureVaultReader,
    StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use std::io::Cursor;
use std::sync::Arc;

const VHH_BASE_110: &str = concat!(
    "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYY",
    "ADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADKGRYWGQGTQV"
);
const FAB_H_105: &str = concat!(
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY",
    "ADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFC"
);
const FAB_L_105: &str = concat!(
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPS",
    "RFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVC"
);

fn parse_res(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

fn cpos(p: u16) -> ConstructPos1 {
    ConstructPos1::new(p).expect("non-zero pos")
}

fn cspan(s: u16, e: u16) -> ConstructSpan1 {
    ConstructSpan1::from_raw_1based(s, e).expect("valid span")
}

fn build_deep_stockholm(fam_id: &str, centroid_acc: &str, centroid_seq: &str) -> String {
    use std::fmt::Write as _;
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVIL";
    let base = centroid_seq.as_bytes();
    for row in 1..=14usize {
        let mut s = base.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if *slot == b'C' {
                continue;
            }
            if (col + row * 7) % 19 == 0 {
                let cand = alts[(col + row) % alts.len()];
                if cand != *slot {
                    *slot = cand;
                }
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "{fam_id}_HOM_{row:02} {s_str}");
    }
    sto.push_str("//\n");
    sto
}

fn make_p3d_chain_from_atoms(
    primary_accession: &str,
    secondary_accession: Option<&str>,
    seq: &str,
    source: StructureSource,
    resolution_a: Option<f32>,
    atoms: &[BackboneResidueAtoms],
    extra_anchors: &[u16],
) -> P3dChainInput {
    let residues = parse_res(seq);
    assert_eq!(residues.len(), atoms.len());
    let mut frame0 = AnchoredTorsionFrame::from_cartesian_with_gaps_and_anchors(
        &residues,
        atoms,
        None,
        &[],
        extra_anchors,
    )
    .expect("from_cartesian");
    frame0.quality_q = vec![88u8; atoms.len()];
    let states_3di = extract_3di_sequence(atoms);
    let len_u16 = u16::try_from(atoms.len()).expect("len u16");
    P3dChainInput {
        accession: primary_accession.to_owned(),
        secondary_accession: secondary_accession.map(str::to_owned),
        description: primary_accession.to_owned(),
        tax_id: TaxId::new(9606),
        residues,
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: resolution_a.and_then(ExperimentalResolution::from_angstroms),
        source,
        col0_quality_q: 88,
        col1_worst_quality_q: 88,
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn build_service_with_sto_and_p3d(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("pr1.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    let p3d_path = dir.join("pr1.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_writer.add_chain(ch).expect("add p3d chain");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d"),
    );
    VaultService::new(reader).with_structure_vault(p3d)
}

fn mk_hit(
    chain_id: u32,
    acc: &str,
    pct_id_1d: u8,
    cov_query: u8,
    aln_len: u32,
    tm_score: f32,
) -> P3dStructuralSearchHitDto {
    let end1 = u16::try_from(aln_len.clamp(1, u32::from(u16::MAX))).unwrap_or(100);
    P3dStructuralSearchHitDto {
        chain_id,
        accession: acc.to_owned(),
        secondary_accession: None,
        description: acc.to_owned(),
        tax_id: Some(9606),
        span_len: end1,
        mean_plddt: Some(88),
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: "CC0-1.0".to_owned(),
        alignment_score: 500,
        bit_score: 250.0,
        e_value: 1e-30,
        pct_id_1d,
        pct_id_3di: 80,
        cov_query,
        cov_target: cov_query,
        query_span: cspan(1, end1),
        target_span: ModelAtomSpan1::from_raw_1based(1, end1).expect("target span"),
        aln_len,
        matches_1d: end1,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{end1}M"),
        tm_score,
        superposed_rmsd_angstroms: Some(1.0),
        lddt: Some(0.95),
        fold_similarity_class: "same_fold".to_owned(),
    }
}

/// Constructs an L-amino-acid backbone triad centered at `ca`. When `flip_y` is `true`, applies a
/// proper 180-degree `SO(3)` rotation around the Z axis (`x' = -x, y' = -y, z' = +z`) so `CB`
/// keeps identical `z` while facing `-y` directly toward an unflipped partner whose `CB` faces
/// `+y`, yielding canonical disulfide geometry (`CA-CA ~ 5.0 Å`, `CB-CB ~ 3.5 Å`) after `NeRF`
/// round-trip.
fn place_residue_at(ca: [f32; 3], flip_y: bool) -> BackboneResidueAtoms {
    let s = if flip_y { -1.0_f32 } else { 1.0_f32 };
    BackboneResidueAtoms {
        n: [ca[0] - 1.2 * s, ca[1] - 0.8 * s, ca[2]],
        ca,
        c: [ca[0] + 1.2 * s, ca[1] - 0.8 * s, ca[2]],
        o: [ca[0] + 1.4 * s, ca[1] - 2.0 * s, ca[2] - 0.1],
        cb: [ca[0], ca[1] + 0.88 * s, ca[2] + 1.25],
    }
}

fn make_cys_pair_atoms(
    seq: &str,
    c1_idx0: usize,
    c2_idx0: usize,
    close: bool,
) -> Vec<BackboneResidueAtoms> {
    let residues = parse_res(seq);
    let mut atoms = synthesize_compact_globular_backbone(&residues);
    if close {
        atoms[c1_idx0] = place_residue_at([0.0, 0.0, 0.0], false);
        atoms[c2_idx0] = place_residue_at([0.0, 5.2, 0.0], true);
    } else {
        atoms[c1_idx0] = place_residue_at([-35.0, 0.0, 0.0], false);
        atoms[c2_idx0] = place_residue_at([35.0, 0.0, 0.0], true);
    }
    atoms
}

fn make_buried_nglyc_atoms(residues: &[Residue], asn_idx0: usize) -> Vec<BackboneResidueAtoms> {
    let mut atoms = synthesize_compact_globular_backbone(residues);
    atoms[asn_idx0] = place_residue_at([0.0, 0.0, 0.0], false);
    let u = pvault_3d::hse::compute_outward_sidechain_unit_vector(&atoms, asn_idx0);
    // Pack 16 neighbors into the upper hemisphere within <= 7 Å so HSE-up >= 16 (> 12).
    let mut packed = 0usize;
    for (idx, slot) in atoms.iter_mut().enumerate() {
        if idx == asn_idx0 || packed >= 16 {
            continue;
        }
        let step = (packed % 4) as f32;
        let layer = (packed / 4) as f32;
        let d = 3.5 + 0.6 * layer;
        let lat = (step - 1.5) * 0.8;
        let ca = [u[0] * d + lat, u[1] * d + 0.5 * layer, u[2] * d - lat * 0.5];
        *slot = place_residue_at(ca, false);
        packed += 1;
    }
    atoms
}

fn make_nglyc_motif_ctx<'a>(
    residues: &'a [Residue],
    atoms: Option<&'a [BackboneResidueAtoms]>,
) -> ContextualMotifContext<'a> {
    ContextualMotifContext {
        construct_slice: PolypeptideSlice::full_length(residues),
        intent: ConstructCompartmentIntent::Secreted,
        has_signal_peptide: false,
        sp_cleavage_pos: None,
        tm_helices: 0,
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        target_core_bounds: None,
        mature_span: None,
        topology_spans: &[],
        atoms0: atoms,
        gap_runs: &[],
        projection: None,
        states_3di: None,
        refuted_3d_metal_spans: &[],
        verified_3d_hx3h_spans: &[],
        metal_coordinated_residues: &[],
        disulfide_bonded_residues: &[],
        redox_occupied_cys_1based: &[],
        has_full_cov_exp_pdb: false,
        verified_3d_cofactors: &[],
        pdom_sea_spans: &[],
        pdom_cofactors: &[],
        has_cytochrome_c_pdom: false,
    }
}

fn make_nglyc_seq_100() -> Vec<Residue> {
    let mut seq = vec![Residue::A; 100];
    for (i, slot) in seq.iter_mut().enumerate() {
        *slot = match i % 5 {
            0 => Residue::G,
            1 => Residue::L,
            2 => Residue::V,
            3 => Residue::K,
            _ => Residue::E,
        };
    }
    seq[40] = Residue::N;
    seq[41] = Residue::D;
    seq[42] = Residue::S;
    seq[43] = Residue::A;
    seq
}

fn minimal_chain_with_len(chain_id: u32, header: &str, seq_len: usize) -> ChainViabilityDto {
    let dummy = vec![Residue::A; seq_len.clamp(4, 16)];
    let mut ch = make_minimal_chain_dto(&dummy);
    ch.chain_id = chain_id;
    ch.header = header.to_owned();
    ch.seq_len = seq_len;
    ch.has_signal_peptide = false;
    ch.signal_peptide_cleavage_pos = None;
    ch.cleavage_profile = None;
    ch.soluble_core_crop = None;
    ch.buffer_audit = Some(pvault_core::biophysics::IsoelectricBufferAuditDto {
        in_precipitation_zone: false,
        active_pi: 5.5,
        net_charge_ph74: -4.0,
        ..pvault_core::biophysics::IsoelectricBufferAuditDto::default()
    });
    ch
}

fn make_solved_drift_report(
    chain: ChainViabilityDto,
    solved_pdb: &str,
    map_cov: u8,
) -> ConstructAuditReportDto {
    ConstructAuditReportDto {
        novelty_status: ConstructNoveltyStatus::AlreadySolved,
        shared_pdb_assemblies: vec![SharedPdbAssemblyDto {
            pdb_id: solved_pdb.to_owned(),
            subunit_mappings: vec![PdbSubunitMappingDto {
                query_chain_id: chain.chain_id,
                pdb_chain: "L".to_owned(),
                template_accession: format!("{solved_pdb}_L"),
                pct_id_1d: 100,
                cov_query: map_cov,
                tm_score: 0.96,
            }],
            max_pct_id_1d: 100,
            max_cov_query: map_cov,
            max_tm_score: 0.96,
        }],
        chains: vec![chain],
        ..ConstructAuditReportDto::default()
    }
}

fn run_core_audit(
    svc: &VaultService<LocalMmapStorage>,
    fasta: &str,
    intent: ConstructCompartmentIntent,
    per_chain_hits: &ChainStructuralHitCsr,
    cluster_pin: ClusterPin,
) -> ConstructAuditReportDto {
    let parsed = parse_audit_chains_tolerant(fasta);
    let mut q = ConstructAuditQuery::new(fasta);
    q.intent = intent;
    let modes = vec![ChainAuditExecutionMode::FullProtein; parsed.chains.len()];
    let prepared = crate::AuditSvc(svc)
        .prepare_chains_for_audit(&parsed.chains, &modes, cluster_pin, None)
        .expect("prepare");
    let cargo_chains: Vec<_> = prepared.iter().map(|p| p.cargo_chain.clone()).collect();
    let search = crate::AuditSvc(svc)
        .search_audit_chain_clusters(&cargo_chains, &[], cluster_pin, None, q.pass_mode, None)
        .expect("search");
    crate::AuditSvc(svc)
        .build_construct_audit_report_core(crate::AuditCoreRequest {
            prepared: &prepared,
            extra_input_issues: &[],
            primary_clusters: &search.clusters,
            exact_member_anchors: &search.exact_member_anchors,
            primary_bundles: &[],
            per_chain_hits,
            paired_msa: None,
            precomputed_paired: None,
            query: &q,
            cluster_pin,
            seeded_unique_member_sid: None,
            resolved_parents: &[],
            seeded_from_parent: false,
        })
        .expect("audit core")
}

fn build_fab_multimer_fixture(
    dir: &std::path::Path,
) -> (VaultService<LocalMmapStorage>, ChainStructuralHitCsr) {
    let sto = format!(
        "{}{}",
        build_deep_stockholm("FAB_H_FAM", "FAB_H", FAB_H_105),
        build_deep_stockholm("FAB_L_FAM", "FAB_L", FAB_L_105),
    );
    let lc_trunc = &FAB_L_105[..104]; // drops terminal C105 -> odd Cys if selected!
    let mut atoms_5dk3_h = synthesize_compact_globular_backbone(&parse_res(FAB_H_105));
    let mut atoms_5dk3_l = synthesize_compact_globular_backbone(&parse_res(FAB_L_105));
    for atom in &mut atoms_5dk3_l {
        for p in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            p[1] += 5.0;
        }
    }
    atoms_5dk3_h[104] = place_residue_at([0.0, 0.0, 0.0], false);
    atoms_5dk3_l[104] = place_residue_at([0.0, 5.2, 0.0], true);
    let atoms_6k0y_b = synthesize_compact_globular_backbone(&parse_res(lc_trunc));

    let svc = build_service_with_sto_and_p3d(
        dir,
        &sto,
        vec![
            make_p3d_chain_from_atoms(
                "6K0Y_B",
                Some("FAB_L"),
                lc_trunc,
                StructureSource::WwPdb,
                Some(1.2),
                &atoms_6k0y_b,
                &[],
            ),
            make_p3d_chain_from_atoms(
                "5DK3_H",
                Some("FAB_H"),
                FAB_H_105,
                StructureSource::WwPdb,
                Some(2.5),
                &atoms_5dk3_h,
                &[104],
            ),
            make_p3d_chain_from_atoms(
                "5DK3_L",
                Some("FAB_L"),
                FAB_L_105,
                StructureSource::WwPdb,
                Some(2.5),
                &atoms_5dk3_l,
                &[104],
            ),
        ],
    );
    let p3d = svc.structure_vault().expect("p3d");
    let cid_6k0y = p3d
        .resolve_primary_chain_id_for_selector("6K0Y_B")
        .expect("6K0Y_B")
        .get();
    let cid_5dk3_h = p3d
        .resolve_primary_chain_id_for_selector("5DK3_H")
        .expect("5DK3_H")
        .get();
    let cid_5dk3_l = p3d
        .resolve_primary_chain_id_for_selector("5DK3_L")
        .expect("5DK3_L")
        .get();

    let mut hits = ChainStructuralHitCsr::with_chain_capacity(2);
    hits.push_chain_hits(vec![mk_hit(cid_5dk3_h, "5DK3_H", 100, 100, 105, 0.96)]);
    // Seed 6K0Y_B ahead of 5DK3_L so only Stage-5 AlreadySolved authority reconciles Chain 2.
    hits.push_chain_hits(vec![
        mk_hit(cid_6k0y, "6K0Y_B", 100, 99, 104, 0.96),
        mk_hit(cid_5dk3_l, "5DK3_L", 100, 100, 105, 0.96),
    ]);
    (svc, hits)
}

fn build_vhh_monomer_fixture(
    dir: &std::path::Path,
) -> (VaultService<LocalMmapStorage>, ChainStructuralHitCsr) {
    let sto = build_deep_stockholm("VHH_FAM", "VHH_Q", VHH_BASE_110);
    let cys_positions: Vec<usize> = VHH_BASE_110
        .bytes()
        .enumerate()
        .filter_map(|(i, b)| (b == b'C').then_some(i))
        .collect();
    assert_eq!(cys_positions.len(), 2, "VHH_BASE_110 has 2 canonical Cys");
    let cys_anchors = [
        u16::try_from(cys_positions[0]).expect("u16"),
        u16::try_from(cys_positions[1]).expect("u16"),
    ];
    // 6Y0E_B has 2 non-Cys substitutions (98% ID, still in Phase A's Exact >=95% tier so 1.2 Å
    // beats 2.2 Å in Phase A, while Stage-5 PDB novelty ranks 100%-ID 3K1K_A #1 as AlreadySolved).
    let mut seq_6y0e = VHH_BASE_110.as_bytes().to_vec();
    seq_6y0e[5] = b'D';
    seq_6y0e[6] = b'N';
    let seq_6y0e_str = String::from_utf8(seq_6y0e).expect("ascii");
    let atoms_6y0e = make_cys_pair_atoms(&seq_6y0e_str, cys_positions[0], cys_positions[1], false);
    let atoms_3k1k = make_cys_pair_atoms(VHH_BASE_110, cys_positions[0], cys_positions[1], true);

    let svc = build_service_with_sto_and_p3d(
        dir,
        &sto,
        vec![
            make_p3d_chain_from_atoms(
                "6Y0E_B",
                Some("VHH_Q"),
                &seq_6y0e_str,
                StructureSource::WwPdb,
                Some(1.2),
                &atoms_6y0e,
                &cys_anchors,
            ),
            make_p3d_chain_from_atoms(
                "3K1K_A",
                Some("VHH_Q"),
                VHH_BASE_110,
                StructureSource::WwPdb,
                Some(2.2),
                &atoms_3k1k,
                &cys_anchors,
            ),
        ],
    );
    let p3d = svc.structure_vault().expect("p3d");
    let cid_3k1k = p3d
        .resolve_primary_chain_id_for_selector("3K1K_A")
        .expect("3K1K_A")
        .get();
    let mut hits = ChainStructuralHitCsr::with_chain_capacity(1);
    hits.push_chain_hits(vec![mk_hit(cid_3k1k, "3K1K_A", 100, 100, 110, 0.98)]);
    (svc, hits)
}

#[test]
fn pr1_req1_multimer_already_solved_promotes_cocomplex_template_and_interchain_disulfide() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, hits) = build_fab_multimer_fixture(tmp.path());
    let fasta = format!(">FAB_H\n{FAB_H_105}\n>FAB_L\n{FAB_L_105}\n");
    let rep = run_core_audit(
        &svc,
        &fasta,
        ConstructCompartmentIntent::Secreted,
        &hits,
        ClusterPin::None,
    );

    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    assert_eq!(
        rep.shared_pdb_assemblies.first().map(|a| a.pdb_id.as_str()),
        Some("5DK3")
    );
    let lc_surf = rep.chains[1]
        .surface_audit
        .as_ref()
        .expect("LC surface audit");
    assert_eq!(
        lc_surf.template_accession.as_deref(),
        Some("5DK3_L"),
        "Phase C must promote AlreadySolved co-complex 5DK3_L over truncated 6K0Y_B"
    );
    assert!(
        lc_surf.interchain_disulfide_cysteines_count >= 1,
        "Promoted 5DK3_L must detect the inter-chain disulfide Cys105"
    );
    assert!(
        !rep.has_issue_code(AuditDiagnosticCode::OddCysteineCountSecreted),
        "False ODD_CYSTEINE_COUNT_SECRETED must not fire once 5DK3_L is promoted"
    );
    assert!(
        check_report_coherence(&rep).is_empty(),
        "Reconciled multimer report must have zero coherence violations: {:?}",
        check_report_coherence(&rep)
    );
}

#[test]
fn pr1_req1_monomer_already_solved_promotes_exact_template_and_preserves_pins() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, hits) = build_vhh_monomer_fixture(tmp.path());
    let fasta = format!(">VHH_Q\n{VHH_BASE_110}\n");
    let rep = run_core_audit(
        &svc,
        &fasta,
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::None,
    );

    assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
    let surf = rep.chains[0]
        .surface_audit
        .as_ref()
        .expect("VHH surface audit");
    assert_eq!(
        surf.template_accession.as_deref(),
        Some("3K1K_A"),
        "Phase C must promote AlreadySolved monomer 3K1K_A over 6Y0E_B"
    );
    assert!(
        surf.disulfide_pairs_total_count >= 1,
        "3K1K_A must detect canonical IgV disulfide"
    );
    assert!(
        rep.has_issue_code(AuditDiagnosticCode::DisulfideInCytosolic),
        "DISULFIDE_IN_CYTOSOLIC must fire on promoted 3K1K_A under Cytosolic intent"
    );
    assert!(
        check_report_coherence(&rep).is_empty(),
        "Reconciled monomer report must pass coherence: {:?}",
        check_report_coherence(&rep)
    );

    // Explicit header pin (>6Y0E_B) MUST be preserved and never overridden.
    let pinned_fasta = format!(">6Y0E_B\n{VHH_BASE_110}\n");
    let rep_pinned = run_core_audit(
        &svc,
        &pinned_fasta,
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::None,
    );
    assert_eq!(
        rep_pinned.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("6Y0E_B"),
        "Explicit FASTA header pin (>6Y0E_B) must take precedence"
    );
    assert!(check_report_coherence(&rep_pinned).is_empty());

    // Explicit `--cluster-id` also preserves cluster-forced template authority cleanly.
    let forced_cid =
        pvault_core::types::ClusterId::new(rep.chains[0].cluster_id.expect("cluster_id"))
            .expect("valid ClusterId");
    let rep_forced = run_core_audit(
        &svc,
        &fasta,
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::UserExplicit(forced_cid),
    );
    assert_eq!(
        rep_forced.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        Some("6Y0E_B"),
        "Explicit --cluster-id must preserve Phase A cluster-forced template authority"
    );
    assert!(
        check_report_coherence_for_pin(&rep_forced, ClusterPin::UserExplicit(forced_cid))
            .is_empty(),
        "UserExplicit --cluster-id must satisfy check_report_coherence_for_pin"
    );

    // AutoSeededForSuite MUST NOT block solved-PDB template reconciliation (`COH-SOLVED-PDB-DRIFT-1`).
    let rep_suite = run_core_audit(
        &svc,
        &fasta,
        ConstructCompartmentIntent::Cytosolic,
        &hits,
        ClusterPin::AutoSeededForSuite(forced_cid),
    );
    assert_eq!(
        rep_suite.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        rep.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_accession.as_deref()),
        "AutoSeededForSuite must promote solved WT PDB identically to unpinned evaluation"
    );
    assert!(check_report_coherence(&rep_suite).is_empty());
}

#[test]
fn pr1_req2_zero_cov_query_rejected_in_monomer_and_multimer_novelty() {
    let zero_cov_tm = mk_hit(1, "1ABC_A", 35, 0, 50, 0.65);
    let zero_cov_short = mk_hit(2, "2DEF_A", 80, 0, 30, 0.42);
    assert!(!passes_monomer_pdb_novelty_floor(&zero_cov_tm));
    assert!(!passes_monomer_pdb_novelty_floor(&zero_cov_short));

    let mut mono_csr = ChainStructuralHitCsr::with_chain_capacity(1);
    mono_csr.push_chain_hits(vec![zero_cov_tm, zero_cov_short]);
    let mono_eval =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &mono_csr, None);
    assert_eq!(
        mono_eval.novelty_status,
        ConstructNoveltyStatus::NovelMonomer
    );
    assert!(mono_eval.shared_pdb_assemblies.is_empty());

    let mut multi_csr = ChainStructuralHitCsr::with_chain_capacity(2);
    multi_csr.push_chain_hits(vec![mk_hit(1, "1ABC_A", 95, 0, 40, 0.72)]);
    multi_csr.push_chain_hits(vec![mk_hit(2, "1ABC_B", 95, 0, 40, 0.72)]);
    let multi_eval =
        crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(&[], &multi_csr, None);
    assert_eq!(
        multi_eval.novelty_status,
        ConstructNoveltyStatus::NovelComplex
    );
    assert!(multi_eval.shared_pdb_assemblies.is_empty());

    let valid_1pct = mk_hit(3, "3GHI_A", 40, 1, 50, 0.58);
    assert!(passes_monomer_pdb_novelty_floor(&valid_1pct));
}

#[test]
fn pr1_req3_structural_model_cterm_and_nterm_rebase_and_primary_template() {
    let mut pocket = vec![false; 80];
    pocket[10] = true;
    pocket[42] = true;
    let mut model = ChainStructuralModel {
        cofactor_pocket_mask: FrameMask::<Construct>::from_vec(pocket),
        disulfide_bonded_cys_1based: vec![cpos(15), cpos(55)],
        redox_occupied_cys_1based: vec![cpos(15), cpos(55)],
        ..ChainStructuralModel::default()
    };

    // C-terminal fusion bifurcation (`offset0 == 0`, `expressed_len > cargo_len`).
    model.rebase_construct_positions(0, 180);
    assert_eq!(model.cofactor_pocket_mask.as_bool_slice().len(), 180);
    assert!(model.cofactor_pocket_mask.as_bool_slice()[10]);
    assert!(model.cofactor_pocket_mask.as_bool_slice()[42]);
    assert!(!model.cofactor_pocket_mask.as_bool_slice()[150]);
    assert_eq!(model.redox_occupied_cys_1based, vec![cpos(15), cpos(55)]);

    // N-terminal fusion bifurcation (`offset0 == 25`).
    model.rebase_construct_positions(25, 205);
    assert_eq!(model.cofactor_pocket_mask.as_bool_slice().len(), 205);
    assert!(!model.cofactor_pocket_mask.as_bool_slice()[10]);
    assert!(model.cofactor_pocket_mask.as_bool_slice()[35]);
    assert!(model.cofactor_pocket_mask.as_bool_slice()[67]);
    assert_eq!(model.redox_occupied_cys_1based, vec![cpos(40), cpos(80)]);
    assert!(model.primary_template().is_none());
}

#[test]
fn pr1_req4_nglyc_partition_strips_only_3d_buried_and_preserves_1d_and_abstain() {
    let seq = make_nglyc_seq_100();
    let buried_atoms = make_buried_nglyc_atoms(&seq, 40);

    // 1. Deep 3D burial strips @n_glycosylation and records StericallyFilteredNglycSite.
    let part_3d = partition_chain_motifs(&[], &make_nglyc_motif_ctx(&seq, Some(&buried_atoms)));
    assert!(part_3d.nglyc_sites.is_empty());
    assert!(
        !part_3d
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("@n_glycosylation"))
    );
    assert_eq!(part_3d.sterically_filtered_nglyc_sites.len(), 1);
    assert_eq!(
        part_3d.sterically_filtered_nglyc_sites[0].span,
        cspan(41, 44)
    );
    assert_eq!(
        part_3d.sterically_filtered_nglyc_sites[0].reason,
        NglycStericFilterReason::Deep3dBurial
    );

    // 2. Mixed multi-sequon (1 buried [41..=44], 1 exposed [86..=89]): only buried stripped.
    let mut seq_mixed = seq.clone();
    seq_mixed[85] = Residue::N;
    seq_mixed[86] = Residue::A;
    seq_mixed[87] = Residue::T;
    seq_mixed[88] = Residue::A;
    let mut mixed_atoms = make_buried_nglyc_atoms(&seq_mixed, 40);
    mixed_atoms[85] = place_residue_at([40.0, 40.0, 40.0], false);
    let part_mixed =
        partition_chain_motifs(&[], &make_nglyc_motif_ctx(&seq_mixed, Some(&mixed_atoms)));
    assert_eq!(part_mixed.nglyc_sites.len(), 1);
    assert_eq!(part_mixed.nglyc_sites[0].span, cspan(86, 89));
    assert_eq!(part_mixed.sterically_filtered_nglyc_sites.len(), 1);
    let nglyc_liab: Vec<_> = part_mixed
        .liability_motifs
        .iter()
        .filter(|m| m.display.contains("@n_glycosylation"))
        .collect();
    assert_eq!(nglyc_liab.len(), 1);
    assert_eq!(nglyc_liab[0].span, Some(cspan(86, 89)));

    // 3. 1D-only fallback retains @n_glycosylation.
    let part_1d = partition_chain_motifs(&[], &make_nglyc_motif_ctx(&seq, None));
    assert_eq!(part_1d.nglyc_sites.len(), 1);
    assert!(part_1d.sterically_filtered_nglyc_sites.is_empty());
    assert!(
        part_1d
            .liability_motifs
            .iter()
            .any(|m| m.display.contains("@n_glycosylation"))
    );

    // 4. AmbiguousAbstain loop sidedness must NEVER record StericallyFilteredNglycSite.
    let ambig_loop = vec![LoopSidednessPosterior {
        p_lumenal: 0.5,
        log_odds: 0.0,
        tier: BayesianDecisionTier::AmbiguousAbstain,
        evidence_terms: EvidenceTrail::default(),
    }];
    let tm_topo = vec![TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: cspan(70, 90),
        peak_score: 1.5,
        provenance: None,
        oligomer_state: None,
        heptad_stutters: None,
    }];
    let mut tm_ctx = make_nglyc_motif_ctx(&seq, Some(&buried_atoms));
    tm_ctx.intent = ConstructCompartmentIntent::Membrane;
    tm_ctx.tm_helices = 1;
    tm_ctx.topology_spans = &tm_topo;
    let part_ambig = partition_chain_motifs_with_posteriors(&[], &tm_ctx, &ambig_loop);
    assert!(part_ambig.sterically_filtered_nglyc_sites.is_empty());
}

#[test]
fn pr1_req4_sterically_filtered_nglyc_info_diagnostic_bounds_and_host_gates() {
    let chain = minimal_chain_with_len(1, "VHH_SEC", 100);
    let biology = ChainBiologyClass {
        topology: ChainTopologyClass::Globular,
        signal_peptide: ResolvedSignalPeptide::None,
        ig_class: crate::chain_eval::IgBiologyClass::Vhh,
    };
    let many_filtered: Vec<StericallyFilteredNglycSite> = (0u16..10)
        .map(|k| StericallyFilteredNglycSite {
            span: cspan(10 + k * 6, 13 + k * 6),
            hse_up: 14,
            local_fold: Nglyc3dLocalFold::SecondaryStructureCore,
            disulfide_proximity: Nglyc3dDisulfideProximity::None,
            reason: NglycStericFilterReason::Deep3dBurial,
        })
        .collect();

    let run_diags = |intent: ConstructCompartmentIntent, host: ExpressionHost| {
        let mut q = ConstructAuditQuery::new(">VHH_SEC\nMAAAA");
        q.intent = intent;
        q.host = host;
        build_single_chain_diagnostics_with_extras(
            &ChainDiagnosticsInput {
                chain: &chain,
                vault_name: None,
                execution_mode: ChainAuditExecutionMode::FullProtein,
                policy: q.policy(),
                stoichiometry: super::super::chain_eval::ComplexStoichiometryKind::Monomer,
                ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
                biology,
                liability_motifs: &[],
                nglyc_sites: &[],
                selenocysteine_positions: &[],
                raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
                quaternary_interface_mask: FrameMaskRef::empty(),
                post_sp_cys_count: 0,
                clade_outcome: &super::super::chain_eval::CladeEvalOutcome::default(),
                fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
                pross_outcome: &super::super::chain_eval::RescueTrackOutcome::default(),
                serp_outcome: &super::super::chain_eval::RescueTrackOutcome::default(),
                surface_cys_eval: &super::super::chain_eval::SurfaceCysEval::Skipped,
                domain_completeness: super::super::chain_eval::DomainCompleteness::NotApplicable,
                linker_eval: &super::super::chain_eval::LinkerEvalOutcome::default(),
                crop_decision: &super::super::chain_eval::CropDecision::NotNeeded,
                one_d_ctx: OneDDiagnosticsContext::default(),
                is_cropped_slice: false,
                raw_has_native_leading_sp: false,
                suite_flags: AuditSuiteRequestFlags::default(),
            },
            &ChainSupplementalDiagInputs {
                pyrrolysine_positions: &[],
                sterically_filtered_nglyc_sites: &many_filtered,
                bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            },
        )
    };

    let euk_diags = run_diags(
        ConstructCompartmentIntent::Secreted,
        ExpressionHost::Mammalian,
    );
    let info_diag = euk_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::SecretedNglycStericallyFiltered)
        .expect("must emit SecretedNglycStericallyFiltered under Mammalian Secreted");
    assert_eq!(info_diag.severity, ConstructDiagnosticSeverity::Info);
    assert_eq!(
        info_diag.category,
        ConstructDiagnosticCategory::ChemicalLiability
    );
    assert_eq!(info_diag.span, Some(cspan(10, 13)));
    assert!(info_diag.message.contains("(+4 more)"));
    assert!(info_diag.message.len() < 1024);

    let ecoli_diags = run_diags(ConstructCompartmentIntent::Secreted, ExpressionHost::EColi);
    assert!(
        !ecoli_diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::SecretedNglycStericallyFiltered)
    );
    let cyto_diags = run_diags(
        ConstructCompartmentIntent::Cytosolic,
        ExpressionHost::Mammalian,
    );
    assert!(
        !cyto_diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::SecretedNglycStericallyFiltered)
    );
}

#[test]
fn pr1_req5_coherence_rule27_drift_detection_across_sp_and_fusions() {
    // 1. Plain drift: AlreadySolved 5DK3 vs surface_audit 6K0Y_B -> FIRES Rule 27.
    let mut drift_ch = minimal_chain_with_len(1, "PEMBRO_LC", 214);
    drift_ch.surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("6K0Y_B".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(99),
        ..ChainSurfaceAuditDto::default()
    });
    assert!(
        check_report_coherence(&make_solved_drift_report(drift_ch, "5DK3", 99))
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::SolvedPdbTemplateDrift)
    );

    // 2. Intact-SP secreted precursor (20 aa SP + 120 aa mature = 140 aa, surf=85, map=85): FIRES.
    let mut sp_drift = minimal_chain_with_len(1, "SEC_VHH", 140);
    sp_drift.has_signal_peptide = true;
    sp_drift.signal_peptide_cleavage_pos = Some(cpos(20));
    sp_drift.cleavage_profile = Some(CleavageMatureProfileDto {
        mature_span: Some(cspan(21, 140)),
        target_core_span: Some(cspan(21, 140)),
        detected_tags: vec![DetectedTerminalTagDto {
            kind: TerminalTagKind::SignalPeptide,
            terminus: TagTerminus::NTerm,
            span: cspan(1, 20),
        }],
        ..CleavageMatureProfileDto::default()
    });
    sp_drift.surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("6Y0E_B".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(85),
        ..ChainSurfaceAuditDto::default()
    });
    assert!(
        check_report_coherence(&make_solved_drift_report(sp_drift, "3K1K", 85))
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::SolvedPdbTemplateDrift)
    );

    // 3. Bifurcated MBP-TEV-Cargo (380 aa MBP+TEV + 200 aa cargo = 580 aa, surf=85, map=85): FIRES.
    let mut mbp_drift = minimal_chain_with_len(1, "MBP_CARGO", 580);
    mbp_drift.cleavage_profile = Some(CleavageMatureProfileDto {
        mature_span: Some(cspan(381, 580)),
        target_core_span: Some(cspan(381, 580)),
        detected_tags: vec![DetectedTerminalTagDto {
            kind: TerminalTagKind::Mbp,
            terminus: TagTerminus::NTerm,
            span: cspan(1, 368),
        }],
        ..CleavageMatureProfileDto::default()
    });
    mbp_drift.surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("6Y0E_B".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(85),
        ..ChainSurfaceAuditDto::default()
    });
    assert!(
        check_report_coherence(&make_solved_drift_report(mbp_drift, "3K1K", 85))
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::SolvedPdbTemplateDrift)
    );
}

#[test]
fn pr1_req5_coherence_rule27_valid_exemptions() {
    let mut ch = minimal_chain_with_len(1, "PEMBRO_LC", 214);
    ch.surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("5DK3_L".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(99),
        ..ChainSurfaceAuditDto::default()
    });
    assert!(check_report_coherence(&make_solved_drift_report(ch.clone(), "5DK3", 99)).is_empty());

    ch.surface_audit.as_mut().expect("surf").template_accession = Some("6K0Y_B".to_owned());
    ch.header = "6K0Y_B".to_owned();
    assert!(check_report_coherence(&make_solved_drift_report(ch.clone(), "5DK3", 99)).is_empty());

    ch.header = "chain_42".to_owned();
    assert!(check_report_coherence(&make_solved_drift_report(ch.clone(), "5DK3", 99)).is_empty());

    ch.header = "PEMBRO_LC".to_owned();
    ch.surface_audit.as_mut().expect("surf").template_source = Some(StructureSource::AfdbSwissProt);
    assert!(check_report_coherence(&make_solved_drift_report(ch, "5DK3", 99)).is_empty());

    let mut cov_deficit = minimal_chain_with_len(1, "HIS_CARGO", 220);
    cov_deficit.cleavage_profile = Some(CleavageMatureProfileDto {
        mature_span: Some(cspan(21, 220)),
        target_core_span: Some(cspan(21, 220)),
        ..CleavageMatureProfileDto::default()
    });
    cov_deficit.surface_audit = Some(ChainSurfaceAuditDto {
        template_accession: Some("6K0Y_B".to_owned()),
        template_source: Some(StructureSource::WwPdb),
        template_coverage_pct: Some(87), // 87 * 220 / 200 = 95% cargo coverage
        ..ChainSurfaceAuditDto::default()
    });
    assert!(check_report_coherence(&make_solved_drift_report(cov_deficit, "5DK3", 80)).is_empty());
}

#[test]
fn pr1_req5_coherence_rule28_and_rule20_ecoli_nglyc() {
    let mut bad_ch = minimal_chain_with_len(1, "VHH", 120);
    bad_ch.liability_motifs =
        vec!["@n_glycosylation (N-linked glycosylation [71..=74])".to_owned()];
    bad_ch.putative_nglyc_positions = Vec::new();
    let mut rep = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        chains: vec![bad_ch],
        ..ConstructAuditReportDto::default()
    };
    rep.checks.chain_passed.push(ChainPassedChecksDto {
        chain_id: 1,
        codes: vec![AuditDiagnosticCode::SecretedNglycPass],
    });
    assert!(
        check_report_coherence(&rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::NglycMotifStericContradiction)
    );

    rep.chains[0].liability_motifs.clear();
    assert!(check_report_coherence(&rep).is_empty());

    let ecoli_leak = ConstructAuditReportDto {
        intent: ConstructCompartmentIntent::Secreted,
        host: ExpressionHost::EColi,
        chains: vec![minimal_chain_with_len(1, "VHH", 120)],
        issues: vec![AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            Some(cspan(71, 74)),
            AuditDiagnosticCode::SecretedNglycStericallyFiltered,
            "1 1D N-linked glycosylation sequon cleared".to_owned(),
        )],
        ..ConstructAuditReportDto::default()
    };
    assert!(
        check_report_coherence(&ecoli_leak)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::EcoliSecretedEukaryoticNglyc)
    );
}

fn build_asymmetric_homomer_fixture(
    dir: &std::path::Path,
) -> (VaultService<LocalMmapStorage>, ChainStructuralHitCsr) {
    let sto = build_deep_stockholm("HOM_FAM", "HOM_Q", FAB_L_105);
    let seq_6k0y = {
        let mut b = FAB_L_105.as_bytes()[..101].to_vec();
        b[3] = b'A';
        b[4] = b'E';
        String::from_utf8(b).expect("ascii")
    };
    let seq_5dk3_a = &FAB_L_105[..80]; // 76% cov
    let atoms_6k0y = synthesize_compact_globular_backbone(&parse_res(&seq_6k0y));
    let atoms_5dk3_a = synthesize_compact_globular_backbone(&parse_res(seq_5dk3_a));
    let mut atoms_5dk3_b = synthesize_compact_globular_backbone(&parse_res(FAB_L_105));
    for atom in &mut atoms_5dk3_b {
        for p in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            p[1] += 5.0;
        }
    }
    let svc = build_service_with_sto_and_p3d(
        dir,
        &sto,
        vec![
            make_p3d_chain_from_atoms(
                "6K0Y_A",
                Some("HOM_Q"),
                &seq_6k0y,
                StructureSource::WwPdb,
                Some(1.2),
                &atoms_6k0y,
                &[],
            ),
            make_p3d_chain_from_atoms(
                "5DK3_A",
                Some("HOM_Q"),
                seq_5dk3_a,
                StructureSource::WwPdb,
                Some(2.5),
                &atoms_5dk3_a,
                &[],
            ),
            make_p3d_chain_from_atoms(
                "5DK3_B",
                Some("HOM_Q"),
                FAB_L_105,
                StructureSource::WwPdb,
                Some(2.5),
                &atoms_5dk3_b,
                &[],
            ),
        ],
    );
    let p3d = svc.structure_vault().expect("p3d");
    let cid_5dk3_a = p3d
        .resolve_primary_chain_id_for_selector("5DK3_A")
        .expect("5DK3_A")
        .get();
    let cid_5dk3_b = p3d
        .resolve_primary_chain_id_for_selector("5DK3_B")
        .expect("5DK3_B")
        .get();

    let mut hits = ChainStructuralHitCsr::with_chain_capacity(2);
    let per_chain = vec![
        mk_hit(cid_5dk3_a, "5DK3_A", 100, 76, 80, 0.90),
        mk_hit(cid_5dk3_b, "5DK3_B", 100, 100, 105, 0.96),
    ];
    hits.push_chain_hits(per_chain.clone());
    hits.push_chain_hits(per_chain);
    (svc, hits)
}

#[test]
fn pr1_req1_homomer_asymmetric_asu_promotes_complete_copy_and_is_permutation_invariant() {
    // Homodimer where ASU chain 5DK3_A is truncated (76% cov, failing 76 + 10 < 96 vs Phase A's
    // 1.2 Å 6K0Y_A at 96% cov), while ASU chain 5DK3_B is complete (100% cov).
    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, hits) = build_asymmetric_homomer_fixture(tmp.path());

    for fasta in [
        format!(">HOM_1\n{FAB_L_105}\n>HOM_2\n{FAB_L_105}\n"),
        format!(">HOM_2\n{FAB_L_105}\n>HOM_1\n{FAB_L_105}\n"),
    ] {
        let rep = run_core_audit(
            &svc,
            &fasta,
            ConstructCompartmentIntent::Secreted,
            &hits,
            ClusterPin::None,
        );
        assert_eq!(rep.novelty_status, ConstructNoveltyStatus::AlreadySolved);
        assert_eq!(
            rep.chains[0]
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_accession.as_deref()),
            Some("5DK3_B"),
            "Homomer representative must promote complete ASU copy 5DK3_B over truncated 5DK3_A / 6K0Y_A"
        );
        assert_eq!(rep.chains[1].identical_to_chain_id, Some(1));
        assert!(
            check_report_coherence(&rep).is_empty(),
            "Coherence must pass with zero violations: {:?}",
            check_report_coherence(&rep)
        );
    }
}

#[test]
fn pr1_req1_same_cargo_differently_tagged_copies_share_solved_target_permutation_invariantly() {
    // Differently-tagged copies of the same cargo (`[His6-TEV-FAB_L, FAB_L]` and reversed) cannot
    // clone each other's spines because `eval_chain.residues` differ; class-level pooling must
    // promote complete `5DK3_B` on BOTH chains identically regardless of FASTA chain order.
    let tmp = tempfile::tempdir().expect("tempdir");
    let (svc, hits) = build_asymmetric_homomer_fixture(tmp.path());
    let tagged_l = format!("MGSSHHHHHHSSGENLYFQG{FAB_L_105}");

    for (label, fasta) in [
        (
            "tagged_first",
            format!(">HIS_L\n{tagged_l}\n>BARE_L\n{FAB_L_105}\n"),
        ),
        (
            "bare_first",
            format!(">BARE_L\n{FAB_L_105}\n>HIS_L\n{tagged_l}\n"),
        ),
    ] {
        let rep = run_core_audit(
            &svc,
            &fasta,
            ConstructCompartmentIntent::Secreted,
            &hits,
            ClusterPin::None,
        );
        assert_eq!(
            rep.novelty_status,
            ConstructNoveltyStatus::AlreadySolved,
            "{label}"
        );
        for (idx, ch) in rep.chains.iter().enumerate() {
            assert_eq!(
                ch.surface_audit
                    .as_ref()
                    .and_then(|s| s.template_accession.as_deref()),
                Some("5DK3_B"),
                "{label} chain #{idx} must promote complete ASU copy 5DK3_B across tag frames"
            );
        }
        assert!(
            check_report_coherence(&rep).is_empty(),
            "{label} must have zero coherence violations: {:?}",
            check_report_coherence(&rep)
        );
    }
}
