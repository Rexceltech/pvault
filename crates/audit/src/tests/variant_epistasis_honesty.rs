//! Phase 3 (`audit-variant-epistasis`) audit-layer tests covering:
//! - `Gap 2.5` (`INV-4`): `ClusterEvolutionaryProvenance` classification, viral/unannotated
//!   protection (`INV-GEMME-VIRAL-ACTIVATION-10`), `is_empty_where` precedence, and Stage-2
//!   pre-hoisting short-circuit to `Mpnn3dOnly`.
//! - `Gap 2.2` (`INV-5`): Runtime experimental `[STG]YG` 3-aa chromophore PTM gap detection
//!   (`Site1dFlags::COVALENT_PTM_CHROMOPHORE`) vs predicted AFDB / non-GFP negatives, plus
//!   `MultiDomainFitnessAccumulator::push_with_msa` preserving `DiscordantMsa3d`.
//! - `Gap 2.1` + `Bug 1.6` + `Bug 1.7`: End-to-end `AuditSvc::audit_construct` wiring
//!   `include_epistasis` into `batch_leaderboard` (`PairwiseCoupled` vs `AdditiveSingleSite`),
//!   preserving explicit deletion edits, and reporting `delta_e_epistatic <= 0.0` on deletions.

use super::fixtures::{TestP3dChainSpec, TestP3dChainSpecExt, parse_res, write_p3d_vault};
use crate::chain_eval::MultiDomainFitnessAccumulator;
use crate::chain_eval::biology::ClusterEvolutionaryProvenance;
use crate::linkers_orthologs::LabeledDomainSpan;
use crate::projection::AtomConstructProjection;
use crate::structural_model::{DomainResidueMap, DomainTopologySpan, ProjectedDomain3d};
use crate::surface_and_rescue::apply_covalent_ptm_chromophore_gap_flags;
use crate::{ConstructAuditQuery, VaultAuditExt};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::epistasis::{
    BatchMultiMutantMode, ConstructFitnessSummary, FitnessSource, MutationalEffectClass,
    PerResidue3dSiteTrack, Site1dFlags,
};
use pvault_core::types::{
    CanonicalSpan0, ClusterId, ConstructPos0, ConstructSpan1, ModelAtomIdx0, P3dChainId, Residue,
    SequenceTermini, StructureSource, TopologyMode, VaultEntityKind,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::IntegrityPolicy;
use pvault_storage::p3d::{EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D};
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

const MINIMAL_PVTAX_ROWS: &[(u32, u32, &str, &str)] = &[
    (1, 1, "no rank", "root"),
    (131_567, 1, "clade", "cellular organisms"),
    (10239, 1, "superkingdom", "Viruses"),
    (2_697_049, 10239, "species", "SARS-CoV-2"),
    (2, 131_567, "domain", "Bacteria"),
    (562, 2, "species", "Escherichia coli"),
    (1423, 2, "species", "Bacillus subtilis"),
    (2759, 131_567, "domain", "Eukaryota"),
    (9606, 2759, "species", "Homo sapiens"),
    (10090, 2759, "species", "Mus musculus"),
    (28384, 1, "no rank", "other sequences"),
    (81077, 28384, "no rank", "artificial sequences"),
    (32630, 81077, "species", "synthetic construct"),
    (29278, 28384, "species", "Cloning vector pUC19"),
    (32644, 1, "species", "unidentified"),
];

fn build_minimal_pvtax(dir: &Path) -> Arc<TaxPvtaxView> {
    let (mut nodes, mut names) = (String::new(), String::new());
    for &(tid, parent, rank, name) in MINIMAL_PVTAX_ROWS {
        let _ = writeln!(nodes, "{tid}\t|\t{parent}\t|\t{rank}\t|");
        let _ = writeln!(names, "{tid}\t|\t{name}\t|\t\t|\tscientific name\t|");
    }
    let taxdump = dir.join("taxdump_ve");
    std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes.dmp");
    std::fs::write(taxdump.join("names.dmp"), names).expect("names.dmp");
    let tax_path = dir.join("tax_ve.pvtax");
    TaxPvtaxBuilder::build_to_file(
        &TaxonomyInputSource::detect(&taxdump).expect("detect"),
        &tax_path,
        "2026_12",
    )
    .expect("build pvtax");
    Arc::new(TaxPvtaxView::open(&tax_path, IntegrityPolicy::VerifyAllCrc32c).expect("open pvtax"))
}

fn open_sto_vault(
    dir: &Path,
    name: &str,
    sto: &str,
    pvtax: Option<Arc<TaxPvtaxView>>,
) -> Arc<VaultReader<LocalMmapStorage>> {
    let path = dir.join(format!("{name}.pvault"));
    let mut w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            m.termini = SequenceTermini::BOTH_INTACT;
        }
        w.add_cluster(c)
    })
    .expect("parse sto");
    w.finish(&path).expect("finish vault");
    let mut reader =
        VaultReader::open(LocalMmapStorage::open(&path).expect("mmap")).expect("reader");
    if let Some(tax) = pvtax {
        reader.set_taxonomy(tax);
    }
    Arc::new(reader)
}

fn append_tax_cluster(sto: &mut String, fam: &str, rows: &[(String, u32, String)]) {
    let _ = writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID {fam}");
    for (acc, tid, _) in rows {
        if *tid > 0 {
            let _ = writeln!(sto, "#=GS {acc} DE Member {acc} TaxID={tid}");
        } else {
            let _ = writeln!(sto, "#=GS {acc} DE Unannotated {acc}");
        }
    }
    for (acc, _, seq) in rows {
        let _ = writeln!(sto, "{acc} {seq}");
    }
    sto.push_str("//\n");
}

fn make_diverse_variant(base: &str, seed: usize) -> String {
    const POOL: [u8; 16] = *b"ADEFGHIKLMNPQRSV";
    let mut bytes = base.as_bytes().to_vec();
    let len = bytes.len();
    for k in 0..8usize {
        let pos = (seed * 7 + k * 5 + 3) % (len - 6) + 3;
        bytes[pos] = POOL[(seed + k * 3) % POOL.len()];
    }
    String::from_utf8(bytes).expect("ascii")
}

fn make_synthetic_domain_for_ptm(
    residues: &[Residue],
    source: StructureSource,
    gap_start0: usize,
) -> ProjectedDomain3d {
    let angles = vec![(-1.0_f32, -0.8_f32, std::f32::consts::PI); residues.len()];
    let atoms0: Vec<BackboneResidueAtoms> = synthesize_ideal_backbone(residues, &angles);
    let mut frame0 =
        AnchoredTorsionFrame::from_cartesian(residues, &atoms0, None).expect("build torsion frame");
    frame0.quality_q = vec![85u8; residues.len()];
    let states_3di = extract_3di_sequence(&atoms0);
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::LinkedStructureVault {
            chain_id: P3dChainId::new(0).expect("cid"),
        },
        structure_source: Some(source),
        license: None,
        chain_residues: residues.to_vec(),
        ensemble: StoredEnsemble3D {
            state0: frame0,
            variant_deltas: Vec::new(),
        },
        states_3di: Some(states_3di),
        span: CanonicalSpan0::from_raw(0, len_u16),
        full_chain_len: Some(len_u16),
        termini: SequenceTermini::BOTH_INTACT,
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: source.is_experimental().then_some(18.0),
        resolution_angstroms: source.is_experimental().then_some(1.9),
        primary_accession: Some("1EMA_A".to_owned()),
        secondary_accession: None,
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    };
    let template = Arc::new(PrecomputedCluster3d::new(
        residues.to_vec(),
        resolved_3d,
        atoms0,
    ));
    let mut construct_to_atom = Vec::with_capacity(residues.len());
    let mut atom_to_construct = vec![None; residues.len()];
    for (idx, slot) in atom_to_construct.iter_mut().enumerate() {
        if idx >= gap_start0 && idx < gap_start0 + 3 {
            construct_to_atom.push(None);
        } else {
            let idx_u16 = u16::try_from(idx).expect("idx u16");
            construct_to_atom.push(ModelAtomIdx0::new(idx_u16));
            *slot = ConstructPos0::new(idx_u16);
        }
    }
    ProjectedDomain3d {
        topology: DomainTopologySpan::Contiguous(
            ConstructSpan1::from_raw_1based(1, len_u16).expect("span"),
        ),
        residue_map: DomainResidueMap::contiguous(0, residues.len()),
        modality: crate::structural_model::Domain3dModality::classify(&template, false),
        sibling_apo_corroboration: crate::chain_eval::holo_propagate::SiblingApoCorroboration::None,
        template: Arc::clone(&template),
        projection: AtomConstructProjection {
            construct_to_atom,
            atom_to_construct,
            is_identity: false,
            template_gap_runs: Vec::new(),
        },
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::default(),
        vetted_metal_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryMetalAtomContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        direct_fes_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: Vec::new(),
    }
}

fn build_top7_synthetic_rows(top7_seq: &str) -> Vec<(String, u32, String)> {
    let mut syn_rows = vec![("TOP7_WT".to_owned(), 32630u32, top7_seq.to_owned())];
    for i in 1..=12usize {
        let tid = match i % 3 {
            0 => 32630,
            1 => 32644,
            _ => 29278,
        };
        syn_rows.push((format!("TOP7_S{i}"), tid, make_diverse_variant(top7_seq, i)));
    }
    syn_rows
}

fn build_uniform_tax_rows(
    prefix: &str,
    tid: u32,
    base: &str,
    n: usize,
    seed_off: usize,
) -> Vec<(String, u32, String)> {
    let mut rows = vec![(format!("{prefix}_0"), tid, base.to_owned())];
    for i in 1..=n {
        rows.push((
            format!("{prefix}_{i}"),
            tid,
            make_diverse_variant(base, i + seed_off),
        ));
    }
    rows
}

#[test]
fn gap_2_5_synthetic_cluster_provenance_and_stage2_short_circuit() {
    const TOP7_LIKE: &str = "MDIQVQVNIDDNGKNFDYTYTVTTESELQKVLNELMDYIKKQGAKRVRISITARTKKEAEKFAAILIKVFAELGYNDINVTFDGDTVTVEGQLE";
    const VIRAL_SEQ: &str = "MGFVAAILKSVLPQETRNFDYTYTVTTESELQKVLNELMDYIKKQGAKRVRISITARTKKEAEKFAAILIKVFAELGYNDINVTFDGDTVTVEG";
    const PFAM_SEQ: &str = "MKAELIQVNIDDNGKNFDYTYTVTTESELQKVLNELMDYIKKQGAKRVRISITARTKKEAEKFAAILIKVFAELGYNDINVTFDGDTVTVEGAA";
    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_minimal_pvtax(tmp.path());

    let mut sto = String::new();
    let syn_rows = build_top7_synthetic_rows(TOP7_LIKE);
    append_tax_cluster(&mut sto, "Top7Synth", &syn_rows);
    append_tax_cluster(
        &mut sto,
        "ViralClade",
        &build_uniform_tax_rows("VIR", 2_697_049, VIRAL_SEQ, 8, 20),
    );
    append_tax_cluster(
        &mut sto,
        "PfamUnannot",
        &build_uniform_tax_rows("PF", 0, PFAM_SEQ, 8, 40),
    );

    let reader = open_sto_vault(tmp.path(), "gap25_prov", &sto, Some(Arc::clone(&pvtax)));
    let meta = reader.metadata();
    let view = reader.index_view();

    let c0 = ClusterId::new(0).expect("cid 0");
    let c1 = ClusterId::new(1).expect("cid 1");
    let c2 = ClusterId::new(2).expect("cid 2");
    assert_eq!(
        ClusterEvolutionaryProvenance::classify_cluster(
            meta,
            Some(pvtax.as_ref()),
            view.cluster_seq_id_range(c0),
        ),
        ClusterEvolutionaryProvenance::SyntheticOrEngineered,
        "pure 32630/32644/29278 cluster must classify as SyntheticOrEngineered"
    );
    assert_eq!(
        ClusterEvolutionaryProvenance::classify_cluster(
            meta,
            Some(pvtax.as_ref()),
            view.cluster_seq_id_range(c1),
        ),
        ClusterEvolutionaryProvenance::NaturalOrUnannotated,
        "viral clade must NEVER classify as SyntheticOrEngineered (INV-GEMME-VIRAL-ACTIVATION-10)"
    );
    assert_eq!(
        ClusterEvolutionaryProvenance::classify_cluster(
            meta,
            Some(pvtax.as_ref()),
            view.cluster_seq_id_range(c2),
        ),
        ClusterEvolutionaryProvenance::NaturalOrUnannotated,
        "unannotated taxonomy-free Pfam cluster must stay NaturalOrUnannotated"
    );

    // End-to-end Stage 2 short-circuit on synthetic cluster with linked 3D template.
    let chain = TestP3dChainSpec::new("TOP7_WT", TOP7_LIKE)
        .source(StructureSource::WwPdb)
        .build();
    let p3d = write_p3d_vault(tmp.path(), "top7", vec![chain]).expect("p3d");

    let mut syn_only_sto = String::new();
    append_tax_cluster(&mut syn_only_sto, "Top7SynthOnly", &syn_rows);
    let syn_reader = open_sto_vault(tmp.path(), "gap25_syn_only", &syn_only_sto, Some(pvtax));
    let svc = VaultService::new(syn_reader).with_structure_vault(p3d);

    let fasta = format!(">TOP7_WT\n{TOP7_LIKE}\n");
    let mut_specs = vec!["D2A".to_owned()];
    let mut query = ConstructAuditQuery::new(&fasta);
    query.mutations = Some(&mut_specs);
    let report = svc.audit_construct(&query).expect("audit_construct");
    let ch = &report.chains[0];
    assert!(
        ch.construct_fitness
            .as_ref()
            .is_none_or(|f| f.fitness_source == Some(FitnessSource::Pvvep3dOnly)),
        "synthetic cluster must abstain from evolutionary MSA scoring (got {:?})",
        ch.construct_fitness
    );
    if let Some(ref meta) = report.batch_leaderboard_meta {
        assert_eq!(
            meta.fitness_source,
            FitnessSource::Pvvep3dOnly,
            "synthetic cluster batch_leaderboard_meta must route cleanly to Pvvep3dOnly"
        );
    }

    // Precedence check: impossible WHERE filter (empty RoaringBitmap) must fail closed
    // (never fall back to Mpnn3dOnly).
    let empty_where = roaring::RoaringBitmap::new();
    let mut empty_where_query = ConstructAuditQuery::new(&fasta);
    empty_where_query.candidate_seqs = Some(&empty_where);
    let ew_report = svc
        .audit_construct(&empty_where_query)
        .expect("empty where audit");
    assert!(
        ew_report.chains[0].construct_fitness.is_none(),
        "empty WHERE filter must fail closed with construct_fitness == None"
    );
}

#[test]
fn gap_2_2_gfp_experimental_chromophore_ptm_gap_and_multidomain_discordant_ssot() {
    // 40-aa GFP-like sequence carrying conserved `SYG` triad at 0-based positions 15..18.
    let gfp_seq = parse_res("MSKGEELFTGVVPILSYGLVQCFSRYPDHMKQHDFFKSAM");
    let non_gfp_seq = parse_res("MSKGEELFTGVVPILAAALVQCFSRYPDHMKQHDFFKSAM");
    let gfp_label = vec![LabeledDomainSpan {
        span: ConstructSpan1::from_raw_1based(1, 40).expect("span"),
        family_name: Some("PF01353.24".to_owned()),
        canonical_len_bounds: None,
    }];
    let other_label = vec![LabeledDomainSpan {
        span: ConstructSpan1::from_raw_1based(1, 40).expect("span"),
        family_name: Some("PF00001.20".to_owned()),
        canonical_len_bounds: None,
    }];

    // (1) Experimental PDB + PF01353 + exact 3-aa interior `SYG` gap -> MUST set flag on 15..18.
    let exp_dom = make_synthetic_domain_for_ptm(&gfp_seq, StructureSource::WwPdb, 15);
    let mut exp_track = PerResidue3dSiteTrack::empty(gfp_seq.len());
    apply_covalent_ptm_chromophore_gap_flags(&exp_dom, &gfp_seq, None, &gfp_label, &mut exp_track);
    for (offset, entry) in exp_track.entries[15..18].iter().enumerate() {
        let pos = 15 + offset;
        assert!(
            entry.flags.contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE),
            "position {pos} in experimental PF01353 SYG gap must carry COVALENT_PTM_CHROMOPHORE"
        );
    }
    assert!(
        !exp_track.entries[14]
            .flags
            .contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE)
            && !exp_track.entries[18]
                .flags
                .contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE),
        "flanking modeled residues must NOT carry COVALENT_PTM_CHROMOPHORE"
    );

    // (2) Predicted AlphaFold template with same gap -> MUST NOT set flag.
    let afdb_dom = make_synthetic_domain_for_ptm(&gfp_seq, StructureSource::AlphaFold3, 15);
    let mut afdb_track = PerResidue3dSiteTrack::empty(gfp_seq.len());
    apply_covalent_ptm_chromophore_gap_flags(
        &afdb_dom,
        &gfp_seq,
        None,
        &gfp_label,
        &mut afdb_track,
    );
    assert!(
        afdb_track
            .entries
            .iter()
            .all(|e| !e.flags.contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE)),
        "predicted AFDB/AF3 models must never trigger experimental chromophore PTM gap flag"
    );

    // (3) Non-GFP family + non-beta-barrel short template or non-[STG]YG triad -> MUST NOT set flag.
    let mut non_fam_track = PerResidue3dSiteTrack::empty(gfp_seq.len());
    apply_covalent_ptm_chromophore_gap_flags(
        &exp_dom,
        &gfp_seq,
        None,
        &other_label,
        &mut non_fam_track,
    );
    assert!(
        non_fam_track
            .entries
            .iter()
            .all(|e| !e.flags.contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE)),
        "non-PF01353 short non-beta-barrel template must not trigger chromophore PTM gap flag"
    );
    let mut non_motif_track = PerResidue3dSiteTrack::empty(non_gfp_seq.len());
    apply_covalent_ptm_chromophore_gap_flags(
        &exp_dom,
        &non_gfp_seq,
        None,
        &gfp_label,
        &mut non_motif_track,
    );
    assert!(
        non_motif_track
            .entries
            .iter()
            .all(|e| !e.flags.contains(Site1dFlags::COVALENT_PTM_CHROMOPHORE)),
        "non-[STG]YG 3-aa gap must not trigger chromophore PTM gap flag"
    );
}

#[test]
fn gap_2_2_multidomain_fitness_accumulator_preserves_discordant_msa_3d() {
    // (4) MultiDomainFitnessAccumulator::push_with_msa must preserve DiscordantMsa3d (N239Y-like).
    let mut acc = MultiDomainFitnessAccumulator::default();
    let n239y_win = ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: -2.0,
        effect_class: Some(MutationalEffectClass::DiscordantMsa3d),
        struct3d_delta_e: Some(-5.5),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        ..ConstructFitnessSummary::default()
    };
    let wt_win = ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        struct3d_delta_e: Some(0.0),
        fitness_source: Some(FitnessSource::PvvepDual3dEvo),
        ..ConstructFitnessSummary::default()
    };
    acc.push_with_msa(
        &n239y_win,
        Some(0.0),
        Some(0.0),
        pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
    );
    acc.push_with_msa(
        &wt_win,
        Some(0.0),
        Some(0.0),
        pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
    );
    assert_eq!(
        acc.summary.effect_class,
        Some(MutationalEffectClass::DiscordantMsa3d),
        "MultiDomainFitnessAccumulator must preserve DiscordantMsa3d when unblended MSA is neutral"
    );
}

#[test]
fn gap_2_1_audit_include_epistasis_wires_potts_into_batch_leaderboard() {
    // Construct a coupled high-Neff cluster (140 diverse natural sequences so Neff >= 64)
    // where positions 10 & 20 co-vary strictly as (A,V) vs (K,E).
    const BASE: &str =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE";
    const BG: [u8; 18] = *b"ADEFGHIKLMNPQRSTVY";
    let mut rows: Vec<(String, u32, String)> = Vec::with_capacity(141);
    let mut wt_bytes = BASE.as_bytes().to_vec();
    wt_bytes[9] = b'A';
    wt_bytes[19] = b'V';
    let wt = String::from_utf8(wt_bytes).expect("ascii");
    rows.push(("NAT_WT".to_owned(), 562, wt.clone()));

    for i in 0..140usize {
        let mut b = wt.as_bytes().to_vec();
        // Deterministic pseudo-random background mutations across ~34 non-coupled positions
        // so pairwise sequence identity stays < 70% and effective Neff >= 64.
        let mut h = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xD1B5_4A32_D192_ED03);
        for (p, byte) in b.iter_mut().enumerate() {
            if p == 0 || p == 9 || p == 19 {
                continue;
            }
            h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            if (h >> 56) < 105 {
                let aa_idx = usize::try_from((h >> 32) % (BG.len() as u64)).expect("idx");
                *byte = BG[aa_idx];
            }
        }
        (b[9], b[19]) = if i % 2 == 0 {
            (b'A', b'V')
        } else {
            (b'K', b'E')
        };
        let tid = if i % 2 == 0 { 562 } else { 1423 };
        rows.push((
            format!("NAT_{i:03}"),
            tid,
            String::from_utf8(b).expect("ascii"),
        ));
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_minimal_pvtax(tmp.path());
    let mut sto = String::new();
    append_tax_cluster(&mut sto, "CoupledFam", &rows);
    let reader = open_sto_vault(tmp.path(), "gap21_coupled", &sto, Some(pvtax));
    let svc = VaultService::new(reader);

    let fasta = format!(">NAT_WT\n{wt}\n");
    let mut_specs: Vec<String> = vec![
        "M1=A10K".to_owned(),
        "M2=V20E".to_owned(),
        "DBL=A10K+V20E".to_owned(),
        "DEL=del40-55".to_owned(),
    ];

    let mut q_off = ConstructAuditQuery::new(&fasta);
    q_off.mutations = Some(&mut_specs);
    q_off.include_epistasis = false;
    let rep_off = svc.audit_construct(&q_off).expect("audit off");
    assert_eq!(
        rep_off
            .batch_leaderboard_meta
            .as_ref()
            .and_then(|m| m.multi_mutant_mode),
        Some(BatchMultiMutantMode::AdditiveSingleSite),
        "include_epistasis=false must keep AdditiveSingleSite"
    );

    let mut q_on = ConstructAuditQuery::new(&fasta);
    q_on.mutations = Some(&mut_specs);
    q_on.include_epistasis = true;
    let rep_on = svc.audit_construct(&q_on).expect("audit on");
    assert_eq!(
        rep_on
            .batch_leaderboard_meta
            .as_ref()
            .and_then(|m| m.multi_mutant_mode),
        Some(BatchMultiMutantMode::PairwiseCoupled),
        "include_epistasis=true with Neff >= 64 must emit PairwiseCoupled (neff={:?})",
        rep_on.chains[0].neff
    );

    let lb_off = rep_off.batch_leaderboard.as_ref().expect("lb_off");
    let lb_on = rep_on.batch_leaderboard.as_ref().expect("lb_on");
    let dbl_off = lb_off
        .iter()
        .find(|e| e.construct_label == "DBL")
        .expect("dbl_off present");
    let dbl_on = lb_on
        .iter()
        .find(|e| e.construct_label == "DBL")
        .expect("dbl_on present");
    let epi_off = dbl_off.delta_e_epistatic.expect("epi_off");
    let epi_on = dbl_on.delta_e_epistatic.expect("epi_on");
    assert!(
        (epi_on - epi_off).abs() > 1e-4,
        "Potts coupling must alter multi-mutant delta_e_epistatic (on={epi_on}, off={epi_off})"
    );

    let del_on = lb_on
        .iter()
        .find(|e| e.construct_label == "DEL")
        .expect("DEL present");
    assert_eq!(del_on.mutated_sites, 16);
    assert!(
        del_on.delta_e_epistatic.unwrap_or(0.0) <= 1e-4,
        "explicit deletion must not receive phantom positive delta_e_epistatic (got {:?})",
        del_on.delta_e_epistatic
    );
}
