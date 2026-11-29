use super::super::chain_eval::ContextualMotifContext;
use super::super::diagnostics::{AuditedSlice, emit_slice_diagnostics};
use super::super::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use super::super::*;
use super::dag1_and_surface::build_test_dag1_chain_dto;
use super::fixtures::*;
use crate::surface_and_rescue::evaluate_standalone_3d_rescue_without_cluster;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    compute_soluble_core_crop,
};
use pvault_core::types::{CentroidCol0, ClusterId, ModelAtomSpan1, Pos1, Residue};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dStructuralSearchHitDto;

fn make_wave3_metal_atom(
    zn: [f32; 3],
    dir_raw: [f32; 3],
    r_cb: f32,
    cos_u: f32,
) -> pvault_3d::nerf::BackboneResidueAtoms {
    let len_d =
        (dir_raw[0] * dir_raw[0] + dir_raw[1] * dir_raw[1] + dir_raw[2] * dir_raw[2]).sqrt();
    let d_out = [dir_raw[0] / len_d, dir_raw[1] / len_d, dir_raw[2] / len_d];
    let d_to_zn = [-d_out[0], -d_out[1], -d_out[2]];
    let cb = [
        zn[0] + r_cb * d_out[0],
        zn[1] + r_cb * d_out[1],
        zn[2] + r_cb * d_out[2],
    ];
    let seed = if d_to_zn[0].abs() < 0.8 {
        [1.0_f32, 0.0, 0.0]
    } else {
        [0.0_f32, 1.0, 0.0]
    };
    let p_raw = pvault_3d::nerf::cross(d_to_zn, seed);
    let p_len = (p_raw[0] * p_raw[0] + p_raw[1] * p_raw[1] + p_raw[2] * p_raw[2]).sqrt();
    let perp = [p_raw[0] / p_len, p_raw[1] / p_len, p_raw[2] / p_len];
    let sin_u = (1.0 - cos_u * cos_u).max(0.0).sqrt();
    let u_cb = [
        cos_u * d_to_zn[0] + sin_u * perp[0],
        cos_u * d_to_zn[1] + sin_u * perp[1],
        cos_u * d_to_zn[2] + sin_u * perp[2],
    ];
    let ca = [
        cb[0] - 1.521 * u_cb[0],
        cb[1] - 1.521 * u_cb[1],
        cb[2] - 1.521 * u_cb[2],
    ];
    pvault_3d::nerf::BackboneResidueAtoms {
        n: [ca[0] - 1.2, ca[1] + 0.7, ca[2]],
        ca,
        c: [ca[0] + 1.2, ca[1] + 0.8, ca[2]],
        o: [ca[0] + 2.0, ca[1] + 1.2, ca[2]],
        cb,
    }
}

#[test]
fn wave3_metal_serde_crop_recount_and_c2h2_pross_serp_protection() {
    let zn = [0.0_f32, 0.0, 0.0];
    let dirs = [
        [1.0_f32, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    // Zif268-like C2-H2 construct (36 aa): Cys at 5, 8 (1-based 6, 9); distal NE2 His at 21, 25 (1-based 22, 26)
    let mut seq = vec![Residue::K; 36];
    seq[5] = Residue::C;
    seq[8] = Residue::C;
    seq[21] = Residue::H;
    seq[25] = Residue::H;
    let mut atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx <= 36")]
            let x = (i as f32) * 18.0 + 100.0;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    atoms[5] = make_wave3_metal_atom(zn, dirs[0], 3.40, 0.45);
    atoms[8] = make_wave3_metal_atom(zn, dirs[1], 3.40, 0.45);
    atoms[21] = make_wave3_metal_atom(zn, dirs[2], 5.55, 0.55);
    atoms[25] = make_wave3_metal_atom(zn, dirs[3], 5.55, 0.55);

    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let surf_full = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d),
        pvault_core::types::PolypeptideSlice::full_length(&seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let sa = surf_full.surface_audit.as_ref().expect("surface audit");
    assert_eq!(sa.metal_coordinated_cysteines_count, 2);
    assert_eq!(
        sa.metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![6, 9, 22, 26]
    );
    assert!(sa.exposed_free_cysteines.is_empty());

    // Crop construct to aa 12..=36 (retaining only His22/His26, excising Cys6/Cys9):
    // projected metal_coordinated_cysteines_count MUST recount mapped Cys -> 0 (while protecting mapped His!)
    let cropped = seq[11..].to_vec();
    let proj_crop = AtomConstructProjection::<pvault_core::types::Construct>::build(&p3d, &cropped);
    let (_, raw_sum) = pvault_3d::compute_spatial_conservation_hse_sap_in::<
        pvault_core::types::ModelAtom,
    >(&pvault_3d::HseSapInput {
        residues: Some(&seq),
        ..pvault_3d::HseSapInput::new(&p3d.atoms0)
    });
    let cropped_sa = proj_crop.project_surface_summary(raw_sum, &cropped);
    assert_eq!(cropped_sa.metal_coordinated_cysteines_count, 0);
    assert_eq!(
        cropped_sa
            .metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![11, 15]
    );

    // Verify PROSS & SERp protect BOTH coordinating Cys (6, 9) and coordinating His (22, 26)
    let rescue_orphan = evaluate_standalone_3d_rescue_without_cluster(
        &seq,
        ConstructCompartmentIntent::Cytosolic,
        Some(&p3d),
        &surf_full,
        &[],
        &[],
    );
    for m in &rescue_orphan.pross_rescue_mutations {
        assert!(
            ![6u16, 9, 22, 26].contains(&m.position_1based.get()),
            "PROSS mutated coordinating Cys/His: {m:?}"
        );
    }
    for p in &rescue_orphan.serp_patches {
        for pos in p.span.start_1based()..=p.span.end_1based() {
            assert!(
                ![6u16, 9, 22, 26].contains(&pos),
                "SERp mutated coordinating Cys/His at {pos}: {p:?}"
            );
        }
    }
}

#[test]
fn wave3_contextual_motifs_sea_ploop_nglyc_and_deamidation_warn_code() {
    let parse = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    let kin10 = parse(concat!(
        "MDGSGTGSRSGVESILPNYKLGRTLGIGSFGRVKIAEHALTGHKVAIKILNRRKIKNMEM",
        "EEKVRREIKILRLFMHPHIIRLYEVIETPTDIYLVMEYVNSGELFDYIVEKGRLQEDEAR",
        "NFFQQIISGVEYCHRNMVVHRDLKPENLLLDSKCNVKIADFGLSNIMRDGHFLKTSCGSP",
        "NYAAPEVISGKLYAGPEVDVWSCGVILYALLCGTLPFDDENIPNLFKKIKGGIYTLPSHL",
        "SPGARDLIPRMLVVDPMKRVTIPEIRQHPWFQAHLPRYLAVPPPDTVQQAKKIDEEILQE",
        "VINMGFDRNHLIESLRNRTQNDGTVTYYLILDNRFRASSGYLGAEFQETMEGTPRMHPAE",
        "SVASPVSHRLPGLMEYQGVGLRSQYPVERKWALGLQSRAHPREIMTEVLKALQDLNVCWK",
        "KIGHYNMKCRWVPNSSADGMLSNSMHDNNYFGDESSIIENEAAVKSPNVVKFEIQLYKTR",
        "DDKYLLDLQRVQGPQFLFLDLCAAFLAQLRVL"
    ));
    let flz1 = parse(concat!(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
        "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
        "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
    ));

    let kin10_crop =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&kin10));
    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Secreted,
    ] {
        let m = scan_and_partition_chain_motifs(
            &kin10,
            intent,
            false,
            0,
            &kin10_crop.topology_spans,
            None,
        );
        assert!(
            !m.liability_motifs
                .iter()
                .any(|s| s.display.contains("sea_autoproteolysis")),
            "KIN10 P-loop GSFG must never trigger @sea_autoproteolysis: {:?}",
            m.liability_motifs
        );
        assert_eq!(m.nglyc_sites.len(), 2);
    }

    let flz1_crop =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&flz1));
    let flz1_m = scan_and_partition_chain_motifs(
        &flz1,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &flz1_crop.topology_spans,
        None,
    );
    assert_eq!(flz1_m.nglyc_sites.len(), 3);
    let flz1_nglyc_spans: Vec<ConstructSpan1> = flz1_m.nglyc_sites.iter().map(|s| s.span).collect();
    let mut flz1_dto = build_test_dag1_chain_dto(&flz1);
    flz1_dto.has_signal_peptide = false;
    flz1_dto.tm_helices = 0;
    flz1_dto.soluble_core_crop = Some(flz1_crop);
    let flz1_diags_cyto = build_test_chain_diagnostics(
        &flz1_dto,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &flz1_nglyc_spans,
        &[],
    );
    let nglyc_skip = flz1_diags_cyto
        .iter()
        .find(|d| d.code.as_str() == "SECRETED_NGLYC_SKIPPED")
        .expect("SECRETED_NGLYC_SKIPPED");
    assert!(
        nglyc_skip
            .message
            .contains("(3 N-X-[S/T] motif(s) inactive)")
    );
    let flz1_diags_sec = build_test_chain_diagnostics(
        &flz1_dto,
        ConstructCompartmentIntent::Secreted,
        true,
        &flz1_nglyc_spans,
        &[],
    );
    assert!(
        flz1_diags_sec
            .iter()
            .any(|d| d.code.as_str() == "SECRETED_N_GLYCOSYLATION"
                && d.severity == ConstructDiagnosticSeverity::Info)
    );
}

#[test]
fn wave3_hx3h_bare_helix_vs_third_ligand_3d_gate() {
    let bare_hx3h: Vec<Residue> = "AAAHQKHHAAAAAAAA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let pi = std::f32::consts::PI;
    let bare_atoms = pvault_3d::nerf::synthesize_ideal_backbone(
        &bare_hx3h,
        &vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); bare_hx3h.len()],
    );
    let bare_p3d = build_synthetic_precomputed_3d(&bare_hx3h, bare_atoms.clone(), None);
    let bare_m = scan_and_partition_chain_motifs(
        &bare_hx3h,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        Some(&bare_p3d),
    );
    assert!(
        !bare_m.cofactors.iter().any(|h| h.label.contains("metal")),
        "Bare helical H-x(3)-H without 3rd ligand must be suppressed: {:?}",
        bare_m.cofactors
    );
    let mut site_hx3h = bare_hx3h;
    site_hx3h[14] = Residue::E;
    let mut site_atoms = bare_atoms;
    let mid_cb = [
        f32::midpoint(site_atoms[3].cb[0], site_atoms[7].cb[0]),
        f32::midpoint(site_atoms[3].cb[1], site_atoms[7].cb[1]),
        f32::midpoint(site_atoms[3].cb[2], site_atoms[7].cb[2]),
    ];
    let axis = [
        site_atoms[7].cb[0] - site_atoms[3].cb[0],
        site_atoms[7].cb[1] - site_atoms[3].cb[1],
        site_atoms[7].cb[2] - site_atoms[3].cb[2],
    ];
    // Construct an unit normal strictly perpendicular to the H4..H8 C_beta chord so
    // d(Cb_15, mid) = 4.5 A and d(Cb_15, Cb_H) = sqrt(4.5^2 + (|axis|/2)^2) > 5.0 A >= 3.20 A.
    let raw_perp = [-axis[1], axis[0], 0.0];
    let perp_norm = (raw_perp[0] * raw_perp[0] + raw_perp[1] * raw_perp[1]).sqrt();
    let perp = if perp_norm > 1e-4 {
        [raw_perp[0] / perp_norm, raw_perp[1] / perp_norm, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    site_atoms[14].cb = [
        mid_cb[0] + 4.5 * perp[0],
        mid_cb[1] + 4.5 * perp[1],
        mid_cb[2] + 4.5 * perp[2],
    ];
    site_atoms[14].ca = [
        mid_cb[0] + 6.0 * perp[0],
        mid_cb[1] + 6.0 * perp[1],
        mid_cb[2] + 6.0 * perp[2],
    ];
    let site_p3d = build_synthetic_precomputed_3d(&site_hx3h, site_atoms, None);
    let site_m = scan_and_partition_chain_motifs(
        &site_hx3h,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        Some(&site_p3d),
    );
    assert!(
        site_m.cofactors.is_empty(),
        "Retired his_metal_hx3h must NOT emit automatic cofactor annotations (rely on 3D holo/apo donor-shell or Pfam): {:?}",
        site_m.cofactors
    );
    let spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(&site_hx3h),
        Some(&site_p3d),
    );
    assert_eq!(
        spine.verified_3d_hx3h_spans,
        vec![[4, 8]],
        "3D spine anchor corroboration for 3-ligand H-x(3)-H + Glu15 remains intact"
    );
}

#[test]
fn wave3_cys_scrubbed_enforces_conservation_hse6_interface_and_cap4() {
    // 8 exposed Cys on a 30-aa construct:
    // - pos 2 (idx 1): conserved in MSA (Cys freq = 0.80) -> MUST NOT mutate
    // - pos 5 (idx 4): hse_up = 9 (> 6) -> MUST NOT mutate
    // - pos 8 (idx 7): in quaternary_interface_mask -> MUST NOT mutate
    // - pos 11, 14, 17, 20, 23 (5 hyper-exposed unconserved Cys, hse_up = 1..=5, Cys freq = 0.05) -> cap at 4!
    let mut seq = vec![Residue::A; 30];
    let cys_positions_1b = [2u16, 5, 8, 11, 14, 17, 20, 23];
    for &p in &cys_positions_1b {
        seq[usize::from(p - 1)] = Residue::C;
    }
    let cid = ClusterId::new(1).expect("cid");
    let columns: Vec<pvault_query::reader::ColumnConservationStats> = seq
        .iter()
        .enumerate()
        .map(|(idx, &r)| {
            let mut counts = [1u32; Residue::COUNT]; // high entropy > 4 bits
            if idx == 1 {
                counts = [0u32; Residue::COUNT];
                counts[Residue::C.as_usize()] = 16;
                counts[Residue::S.as_usize()] = 4; // Cys freq = 0.80 >= 0.50
            } else {
                counts[Residue::C.as_usize()] = 1; // Cys freq = 1/20 = 0.05 < 0.50
            }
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
        cluster_id: cid,
        matched_seq_count: 20,
        total_cluster_seqs: 20,
        neff: 18.0,
        neff_per_sqrt_len: 3.0,
        foldability_tier: pvault_query::reader::FoldabilityTier::ModerateConfidence,
        centroid_residues: seq.clone(),
        columns,
    };
    let aligned_cols: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    let mut iface_mask = vec![false; seq.len()];
    iface_mask[7] = true; // pos 8 protected by quaternary interface
    let exposed: Vec<pvault_3d::ExposedFreeCysDto> = [
        (2u16, 2u8),
        (5, 9),
        (8, 1),
        (11, 5),
        (14, 2),
        (17, 1),
        (20, 4),
        (23, 3),
    ]
    .into_iter()
    .map(|(residue_1based, hse_up)| pvault_3d::ExposedFreeCysDto {
        residue_1based: cpos(residue_1based),
        hse_up,
        coord_8a: 2,
    })
    .collect();
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: exposed,
        ..ChainSurfaceAuditDto::default()
    };
    let crop = compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&seq));
    let panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "TPS11_LIKE",
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::new(&iface_mask),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,

        crop_decision: &crate::CropDecision::NotNeeded,
    });
    let cys_var = panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed variant");
    assert_eq!(cys_var.mutation_count, 4);
    assert_eq!(
        cys_var
            .mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["C14S", "C17S", "C20S", "C23S"],
        "Expected top-4 lowest-HSE unconserved non-interface Cys (17:1, 14:2, 23:3, 20:4) sorted in sequence order"
    );
}

#[test]
fn wave5_info_tier_rollup_and_opt_in_rescue_default() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    let q_default = ConstructAuditQuery::new(&seqs[0]);
    assert!(
        !q_default.include_rescue,
        "ConstructAuditQuery::new must default include_rescue to false"
    );

    // Mutate N-terminus to initiator Met1 and conserved column 20 ('Y' -> 'A') WITHOUT explicit cluster_selector (unanchored wild-type FASTA)
    let mut divergent = seqs[0].clone().into_bytes();
    divergent[0] = b'M';
    divergent[19] = b'A';
    let fasta = format!(
        ">unanchored_ortholog [COFACTOR=Zn(2+)]\n{}",
        String::from_utf8(divergent).expect("ascii")
    );
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit unanchored");
    assert_eq!(rep.error_count, 0);
    assert_eq!(rep.warning_count, 0);
    assert!(
        rep.info_count >= 2,
        "expected Info items, got diagnostics: {:?}",
        rep.all_diagnostics()
    );
    assert_eq!(rep.status, ConstructPreFlightStatus::Pass);
    assert_eq!(rep.chains[0].status, ConstructPreFlightStatus::Pass);
    assert!(
        rep.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "CONSERVED_CLADE_DIVERGENCE_INFO"
                && d.severity == ConstructDiagnosticSeverity::Info
                && d.message.contains("Query A20 != consensus")
        }),
        "expected CONSERVED_CLADE_DIVERGENCE_INFO with explicit Query coord, got: {:?}",
        rep.all_diagnostics()
    );
    assert!(rep.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "COFACTOR_SUPPLEMENTATION_HINT"
            && d.severity == ConstructDiagnosticSeverity::Info
    }));
}

#[test]
fn wave5_unanchored_internal_conserved_deletion_caps_at_warning_and_never_emits_error() {
    let (_tmp, svc, seqs) = build_polymorphic_audit_test_service();
    // Delete 4 contiguous ultraconserved residues inside columns 14..18 while leaving flanks intact
    let deleted_internal = format!("{}{}", &seqs[0][..14], &seqs[0][18..]);
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&deleted_internal))
        .expect("audit internal deletion");
    assert!(
        !rep.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "ULTRACONSERVED_VIOLATION"
                && d.severity == ConstructDiagnosticSeverity::Error
        }),
        "INV-COF-SSOT-UNANCHORED-2: unanchored query must never emit ULTRACONSERVED_VIOLATION Error: {:?}",
        rep.all_diagnostics()
    );
    assert!(
        rep.all_diagnostics().iter().any(|d| {
            matches!(
                d.code.as_str(),
                "CONSERVED_COLUMN_VIOLATION" | "CONSERVED_CLADE_DIVERGENCE_INFO"
            )
        }),
        "Unanchored internal conserved deletion must still emit a conservation diagnostic (Warning on deep high-id clades, Info on shallow Neff<10 clades): {:?}",
        rep.all_diagnostics()
    );

    // Explicitly anchoring the exact same internal deletion preserves ULTRACONSERVED_VIOLATION Error.
    let mut anchored_q = ConstructAuditQuery::new(&deleted_internal);
    anchored_q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
        pvault_core::types::ClusterId::ZERO,
    ));
    let anchored_rep = svc
        .audit_construct(&anchored_q)
        .expect("audit anchored internal deletion");
    assert!(
        anchored_rep.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "ULTRACONSERVED_VIOLATION"
                && d.severity == ConstructDiagnosticSeverity::Error
        }),
        "Anchored internal conserved deletion must still emit ULTRACONSERVED_VIOLATION Error: {:?}",
        anchored_rep.all_diagnostics()
    );
}

#[test]
fn wave5_compartment_proteases_1d_hx3h_pruning_and_radical_sam_fes() {
    let parse = |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
    // Cytosolic bacterial Radical SAM enzyme with RDKR (furin), GTS (bare 3-mer), HVGKH (1D Hx3H), and CNIQCNYC (Radical SAM)
    let nifb_like = parse("MAKRDKRLGTSAAAHVGKHAAACNIQCNYCAAAKL");
    let m_cyto = scan_and_partition_chain_motifs(
        &nifb_like,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        None,
    );
    assert!(
        !m_cyto
            .liability_motifs
            .iter()
            .any(|s| s.display.contains("sea_autoproteolysis")),
        "Cytosolic enzyme must suppress bare 3-mer GTS SEA false positives: {:?}",
        m_cyto.liability_motifs
    );
    assert!(
        !m_cyto
            .cofactors
            .iter()
            .any(|h| h.label.contains("His") || h.label.contains("H-x(3)-H")),
        "1D sequence-only HxxxH must be pruned without 3D 3-ligand corroboration: {:?}",
        m_cyto.cofactors
    );
    // INV-D1-COFACTOR-SEA-5: degenerate 1D Radical SAM regex is retained in the Query DSL catalog
    // (`scan_sequence_motifs`) but excluded from automatic construct-audit cofactor emission without
    // authoritative UniProt CC / 3D holo-ligand corroboration.
    let raw_catalog = pvault_query::prosite::scan_sequence_motifs(
        pvault_core::types::PolypeptideSlice::full_length(&nifb_like),
        None,
        false,
    );
    assert!(
        raw_catalog.iter().any(|m| m.id == "radical_sam_cxxxcyyc"),
        "Radical SAM CxxxCxxC must remain available in Query DSL catalog: {raw_catalog:?}"
    );
    assert!(
        !m_cyto
            .cofactors
            .iter()
            .any(|h| h.label.to_ascii_lowercase().contains("radical sam")),
        "INV-D1-COFACTOR-SEA-5: uncorroborated 1D radical_sam_cxxxcyyc must not auto-emit audit cofactor: {:?}",
        m_cyto.cofactors
    );
}

#[test]
fn wave5_bipartite_monomer_template_rejection_and_colysis_ph_conflict() {
    let mk_hit = |acc: &str, cid: u32| P3dStructuralSearchHitDto {
        chain_id: cid,
        accession: acc.to_owned(),
        secondary_accession: Some(acc.to_owned()),
        description: "template".to_owned(),
        tax_id: None,
        span_len: 300,
        mean_plddt: None,
        mean_b_factor: Some(20.0),
        resolution_angstroms: Some(2.0),
        source: "wwpdb".to_owned(),
        license: String::new(),
        alignment_score: 600,
        bit_score: 280.0,
        e_value: 1e-50,
        pct_id_1d: 48,
        pct_id_3di: 55,
        cov_query: 85,
        cov_target: 85,
        query_span: cspan(1, 280),
        target_span: ModelAtomSpan1::from_raw_1based(1, 280).expect("1..=280"),
        aln_len: 280,
        matches_1d: 134,
        mismatches_1d: 146,
        gap_opens: 0,
        cigar: "280M".to_owned(),
        tm_score: 0.82,
        superposed_rmsd_angstroms: Some(1.8),
        lddt: Some(0.80),
        fold_similarity_class: "same_fold".to_owned(),
    };
    let parsed_ab = parse_audit_chains_tolerant(
        ">chain_A\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n>chain_B\nMHHHHHHKRDEDKRDEDKRDEDKRDEDHHHHHH\n",
    );
    // Both distinct paralogs hit ONLY monomer chain 3ZF8_A -> must NOT masquerade as a co-complex!
    let mut csr_mono =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_mono.push_chain_hits(vec![mk_hit("3ZF8_A", 0)]);
    csr_mono.push_chain_hits(vec![mk_hit("3ZF8_A", 0)]);
    let nov_mono = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &parsed_ab.chains,
        &csr_mono,
        None,
    );
    assert!(
        nov_mono.shared_pdb_assemblies.is_empty(),
        "Monomer 3ZF8_A hit by distinct paralogs must be rejected: {:?}",
        nov_mono.shared_pdb_assemblies
    );
    assert!(
        nov_mono
            .paralog_competition_diagnostics
            .iter()
            .any(|d| d.code.as_str() == "PARALOGOUS_SUBUNIT_COMPETITION"),
        "Distinct paralogs competing for single 3ZF8_A copy must emit PARALOGOUS_SUBUNIT_COMPETITION"
    );
    // Distinct chains 3PDI_A + 3PDI_B -> genuine bipartite co-complex!
    let mut csr_hetero =
        pvault_query::service::colabfold::ChainStructuralHitCsr::with_chain_capacity(2);
    csr_hetero.push_chain_hits(vec![mk_hit("3PDI_A", 0)]);
    csr_hetero.push_chain_hits(vec![mk_hit("3PDI_B", 1)]);
    let nov_hetero = crate::AuditSvc::<LocalMmapStorage>::evaluate_stage5_pdb_novelty(
        &parsed_ab.chains,
        &csr_hetero,
        None,
    );
    assert_eq!(nov_hetero.shared_pdb_assemblies.len(), 1);
    assert_eq!(nov_hetero.shared_pdb_assemblies[0].pdb_id, "3PDI");
}

#[test]
fn wave5_colysis_ph_demotes_chain_isoelectric_crash_with_typed_cross_ref() {
    // Co-lysis pH evaluation on multi-chain audit demotes per-chain ISOELECTRIC_CRASH_PH74 to Info
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let fasta_ph = concat!(
        ">acidic_subunit\nMDDDDDDDDEEEEEEEEACFGILMNPQSTVWY\n",
        ">neutral_pi_subunit\nMKKKKRRRRDDDDEEEEHHHHHHCFGILMNPQSTVW\n"
    );
    let rep_ph = svc
        .audit_construct(&ConstructAuditQuery::new(fasta_ph))
        .expect("audit pH pair");
    assert!(
        rep_ph.all_diagnostics().iter().all(|d| {
            !(d.code.as_str() == "ISOELECTRIC_CRASH_PH74"
                && d.severity == ConstructDiagnosticSeverity::Warning)
        }),
        "Multimer co-lysis evaluation must demote per-chain ISOELECTRIC_CRASH_PH74 Warning to Info: {:?}",
        rep_ph.all_diagnostics()
    );
    let demoted_info: Vec<_> = rep_ph
        .all_diagnostics()
        .into_iter()
        .filter(|d| d.code.as_str() == "ISOELECTRIC_CRASH_PH74")
        .collect();
    assert!(!demoted_info.is_empty(), "expected demoted Info row");
    let complex_buf_code = rep_ph
        .all_diagnostics()
        .iter()
        .find_map(|d| {
            d.code
                .as_str()
                .starts_with("COMPLEX_BUFFER_PH_")
                .then_some(d.code.as_str())
        })
        .expect("expected complex buffer pH diagnostic");
    for d in demoted_info {
        assert_eq!(d.severity, ConstructDiagnosticSeverity::Info);
        assert!(
            d.remediation.as_deref().is_some_and(|r| {
                r.contains("Superseded by complex co-lysis pH directive:")
                    && r.contains(&format!("see {complex_buf_code}"))
            }),
            "{d:?}"
        );
    }
}

#[test]
fn wave5_nifq_mofes_hint_and_conserved_cys_local_knuckle_promotion() {
    let nifq_seq: Vec<Residue> = concat!(
        "METQGHIRTTCTSWSRSATNGRLTRPASIVQSMDLEPPLNCEVDFDRYVLTGVLLHAFEK",
        "GAARSMTARRSKGFSATELDDALCPSTPLSQAFAMPNLQTAESSVEEEDLLGLLLAHTRP",
        "DNAMSAFFAAIIAGTAMSHDHLWLAVGLYDWSELSHLLGAHVPTLAAGNTNSMRWKKYLY",
        "RKLCEADGHISMGCTKLPTAHGAPDLLRTRRRRKTCKKPVGERSPSLLPVNGRRERFGTY",
        "KEERQ"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    let nifq_motifs = scan_and_partition_chain_motifs(
        &nifq_seq,
        ConstructCompartmentIntent::Cytosolic,
        false,
        0,
        &[],
        None,
    );
    assert!(
        nifq_motifs
            .cofactors
            .iter()
            .any(|h| h.label.contains("NifQ [Mo-3Fe-4S]")),
        "NifQ sequence must emit O2-labile [Mo-3Fe-4S] cofactor hint: {:?}",
        nifq_motifs.cofactors
    );
}

#[test]
fn wave5_contact_3d_gating_enforces_seq_sep_and_falls_back_when_zero_couplings_pass() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let (_, mut hoisted) = svc
        .build_hoisted_epistasis_table_with_clade_and_given_3d(ClusterId::ZERO, None, 12, 8, None)
        .expect("build ungated hoisted table");

    // Place col 0 at origin, col 2 at 5.5 Å (violates |0 - 2| < 3), col 5 at 6.0 Å (valid 3D contact),
    // and col 10 at 30.0 Å (non-contacting).
    let mut ca_coords = vec![None; hoisted.centroid_residues.len()];
    ca_coords[0] = Some([0.0, 0.0, 0.0]);
    ca_coords[2] = Some([5.5, 0.0, 0.0]);
    ca_coords[5] = Some([6.0, 0.0, 0.0]);
    ca_coords[10] = Some([30.0, 0.0, 0.0]);

    // Case 1: Only local (0, 2) and distant (0, 10) couplings -> 0 pass 3D contact gate -> must preserve APC fallback!
    let mk_pair = |i: u16, j: u16, d: f32| pvault_core::epistasis::ColumnEpistasisCoupling {
        col_i: pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
            CentroidCol0::new(i).expect("col_i"),
        ),
        col_j: pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
            CentroidCol0::new(j).expect("col_j"),
        ),
        raw_mi_bits: 0.45,
        mi_apc_bits: 0.32,
        distance_angstroms: Some(d),
    };
    hoisted.epistasis_report.top_couplings = vec![mk_pair(0, 2, 5.5), mk_pair(0, 10, 30.0)];
    let mut fallback_hoisted = hoisted.clone();
    VaultService::<LocalMmapStorage>::apply_3d_contact_gating_or_fallback(
        &mut fallback_hoisted,
        &ca_coords,
    );
    assert_eq!(
        fallback_hoisted.gating_mode,
        pvault_core::epistasis::EpistasisGatingMode::ApcBackgroundCorrected,
        "Zero passing 3D couplings must fall back to ApcBackgroundCorrected instead of wiping top_couplings"
    );
    assert_eq!(fallback_hoisted.epistasis_report.top_couplings.len(), 2);
    assert!(fallback_hoisted.contacts_3d.is_none());

    // Case 2: Adding valid spatial contact (0, 5) engages Contact3dGated and filters out |0 - 2| < 3 and 30 Å pairs!
    hoisted
        .epistasis_report
        .top_couplings
        .push(mk_pair(0, 5, 6.0));
    VaultService::<LocalMmapStorage>::apply_3d_contact_gating_or_fallback(&mut hoisted, &ca_coords);
    assert_eq!(
        hoisted.gating_mode,
        pvault_core::epistasis::EpistasisGatingMode::Contact3dGated
    );
    assert_eq!(hoisted.epistasis_report.top_couplings.len(), 1);
    assert_eq!(hoisted.epistasis_report.top_couplings[0].col_i.raw(), 0);
    assert_eq!(hoisted.epistasis_report.top_couplings[0].col_j.raw(), 5);
}

#[test]
fn test_wave6_flz13_apo_3d_tetrahedral_valence_4_and_rieske_disulfide() {
    let flz13: Vec<Residue> = concat!(
        "MILERFEIEIDRVCSGLTIRIRSYVKYGSNTFKRSLVRSDGHSVGIELKLSSSNRGSVNSVDRTLLFPSSPSSSLTFPPP",
        "FDRICACSLNLPPLSPPSSSSVPKSLSRSTSMKSASALAPTVASSEETKKPEAPAPAPVVVESKPKVVESKSSCCLCDEV",
        "GKVPEESGVILVFCSAECRGPSAGDDDCDSRSRLSAGLGSFGSGSFGRGNSAGVFVF"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    let mut flz_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..flz13.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 222")]
            let x = (i as f32) * 3.8;
            place_atom_with_cb([x, 0.0, 25.0])
        })
        .collect();
    // Place apo-relaxed regular tetrahedron (edge ~ 8.0 Å <= 11.5 Å) on Cys154, Cys157, Cys174, Cys178,
    // while vicinal Cys155 points outward into solvent!
    flz_atoms[153] = place_atom_with_cb([0.0, 0.0, 0.0]);
    flz_atoms[154] = place_atom_with_cb([-6.5, -6.5, -4.0]);
    flz_atoms[156] = place_atom_with_cb([8.0, 0.0, 0.0]);
    flz_atoms[173] = place_atom_with_cb([4.0, 6.93, 0.0]);
    flz_atoms[177] = place_atom_with_cb([4.0, 2.31, 6.53]);

    let flz_p3d = build_synthetic_precomputed_3d(&flz13, flz_atoms, None);
    let surf_ctx = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&flz_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&flz13),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let surf = surf_ctx.surface_audit.expect("FLZ13 3D surface");
    assert_eq!(surf.metal_coordinated_cysteines_count, 4);
    assert_eq!(
        surf.metal_coordinated_residues
            .iter()
            .copied()
            .map(Pos1::get)
            .collect::<Vec<_>>(),
        vec![154, 157, 174, 178]
    );
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 155),
        "Supernumerary Cys155 adjacent to Zn2+ site must remain flagged as exposed free Cys: {:?}",
        surf.exposed_free_cysteines
    );

    // Rieske [2Fe-2S] (`CTHLGC...CPCHGS`): metal ligands at [5, 7, 24, 27] leave disulfide Cys10-Cys26 unmasked!
    let rieske: Vec<Residue> = b"AAVPCTHLGCVVPLAGEEDGGVVCPCHGSAA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let mut r_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..rieske.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 32")]
            let x = (i as f32) * 3.8;
            place_atom_with_cb([x, 0.0, 20.0])
        })
        .collect();
    r_atoms[4] = place_atom_with_cb([0.0, 0.0, 0.0]); // Cys5
    r_atoms[6] = place_atom_with_cb([3.8, 0.0, 0.0]); // His7
    r_atoms[23] = place_atom_with_cb([1.9, 3.3, 0.0]); // Cys24
    r_atoms[26] = place_atom_with_cb([1.9, 1.1, 3.1]); // His27
    r_atoms[9] = place_atom_with_cb([12.0, 0.0, 0.0]); // Cys10 disulfide
    r_atoms[25] = place_atom_with_cb([12.0, 3.9, 0.0]); // Cys26 disulfide (d_CB = 3.9 Å, |26-10| = 16 >= 5)
    let r_p3d = build_synthetic_precomputed_3d(&rieske, r_atoms, None);
    let r_surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&r_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&rieske),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("Rieske 3D surface");
    assert_eq!(r_surf.disulfide_pairs.len(), 1);
    assert_eq!(r_surf.disulfide_pairs[0].res_i_1based.get(), 10);
    assert_eq!(r_surf.disulfide_pairs[0].res_j_1based.get(), 26);
}

#[test]
fn test_wave6_construct_fitness_abstains_below_90pct_centroid_identity() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let centroid = svc
        .reader()
        .unpack_centroid_profile(ClusterId::ZERO)
        .expect("centroid")
        .residues;

    // 1. Anchored point mutant and His6-TEV tagged point mutant (>= 90% aligned identity) retain
    //    construct_fitness, while an unanchored non-destabilizing ortholog retires centroid-delta ΔE.
    let mut point_mut = centroid.clone();
    point_mut[0] = if point_mut[0] == Residue::A {
        Residue::V
    } else {
        Residue::A
    };
    let pm_fasta: String = std::iter::once(">pm\n".to_owned())
        .chain(point_mut.iter().map(|r| r.to_char().to_string()))
        .collect();
    let unanchored_pm_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&pm_fasta))
        .expect("audit unanchored point mutant");
    assert!(
        unanchored_pm_rep.chains[0].construct_fitness.is_none(),
        "Unanchored non-exact benign mutant must abstain from raw centroid-delta ΔE"
    );
    let mut pm_q = ConstructAuditQuery::new(&pm_fasta);
    pm_q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    let pm_rep = svc.audit_construct(&pm_q).expect("audit point mutant");
    assert!(pm_rep.chains[0].construct_fitness.is_some());

    let tagged_fasta: String = std::iter::once(">tagged_pm\nMGSSHHHHHHSSENLYFQG".to_owned())
        .chain(point_mut.iter().map(|r| r.to_char().to_string()))
        .collect();
    let mut tagged_q = ConstructAuditQuery::new(&tagged_fasta);
    tagged_q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    let tagged_rep = svc
        .audit_construct(&tagged_q)
        .expect("audit tagged point mutant");
    assert!(tagged_rep.chains[0].construct_fitness.is_some());

    // 2. Divergent natural homolog (~80% distributed identity across the aligned domain) abstains even when anchored!
    let mut div_homolog = centroid.clone();
    for (idx, r) in div_homolog.iter_mut().enumerate() {
        if idx % 5 == 2 {
            *r = if *r == Residue::A {
                Residue::S
            } else {
                Residue::A
            };
        }
    }
    let div_fasta: String = std::iter::once(">ortholog\n".to_owned())
        .chain(div_homolog.iter().map(|r| r.to_char().to_string()))
        .collect();
    let mut div_q = ConstructAuditQuery::new(&div_fasta);
    div_q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    let div_rep = svc
        .audit_construct(&div_q)
        .expect("audit divergent ortholog");
    assert!(
        div_rep.chains[0].homolog_count > 0,
        "80%-identity homolog must match cluster"
    );
    assert!(
        div_rep.chains[0].construct_fitness.is_none(),
        "Divergent ortholog (< 90% centroid identity) must abstain on construct_fitness: {:?}",
        div_rep.chains[0].construct_fitness
    );
    assert!(
        div_rep
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped),
        "Must emit EPISTASIS_FITNESS_SKIPPED: {:?}",
        div_rep.all_diagnostics()
    );
}

fn build_test_multimer_cytosolic_diags(
    chain: &ChainViabilityDto,
) -> Vec<ConstructDiagnosticItemDto> {
    let clade_outcome = crate::chain_eval::CladeEvalOutcome::NoCluster;
    let pross_outcome = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::ProssRescueAbstention::NoLinked3d,
    );
    let serp_outcome = crate::chain_eval::RescueTrackOutcome::Skipped(
        crate::surface_and_rescue::SerpRescueAbstention::NoLinked3d,
    );
    let surface_cys_eval = crate::chain_eval::SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Cytosolic,
        &chain.cofactors,
    );
    let linker_eval = crate::chain_eval::LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_name: None,
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Heteromer,
        ortholog_ctx: crate::diagnostics::OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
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
        raw_membrane_n_term_topology:
            pvault_core::biophysics::MembraneNTermTopology::CytosolicInside,
        selenocysteine_positions: &[],
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
    })
}

#[test]
fn wave5_monomer_and_multimer_1d_ph74_crash_parity_and_retired_pi3d_code() {
    // Chain 0: 4 K + 4 D + 11 H (interleaved to avoid DDDDK enterokinase cleavage) -> 1D BjellqvistPi-v2 pI ~ 7.20 right inside 7.40 ± 0.50 (in_precipitation_zone = true).
    let fasta = ">sub_1d_crash\nMDKDKDKDKHHHHHHHHHHHGGSSAAGGSSAA\n>sub_acidic\nMDDDDDDDDEEEEEEEEACFGILMNPQSTVWY\n";
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(fasta).with_include_curves(true))
        .expect("audit 2-chain fixture");
    assert_eq!(rep.chains.len(), 2);
    assert!(
        rep.chains[0].buf().in_precipitation_zone,
        "Expected 1D Bjellqvist pI in pH 7.4 crash zone, got pI={}",
        rep.chains[0].buf().active_pi
    );

    let mono_diags = build_test_chain_diagnostics(
        &rep.chains[0],
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &[],
    );
    assert!(
        mono_diags
            .iter()
            .any(|d| d.code.as_str() == "ISOELECTRIC_CRASH_PH74"
                && d.severity == ConstructDiagnosticSeverity::Warning),
        "Monomer with 1D pI near 7.4 must emit ISOELECTRIC_CRASH_PH74 Warning: {mono_diags:?}"
    );
    assert!(
        !mono_diags
            .iter()
            .any(|d| d.code.as_str() == "ISOELECTRIC_3D_SHIFT_CRASH"),
        "Retired ISOELECTRIC_3D_SHIFT_CRASH must never be emitted: {mono_diags:?}"
    );
    assert!(
        !mono_diags
            .iter()
            .any(|d| d.code.as_str() == "BUFFER_SOLUBILITY_PH74_PASS"),
        "Must never emit BUFFER_SOLUBILITY_PH74_PASS when in_precipitation_zone is true: {mono_diags:?}"
    );

    let mut multi_diags = build_test_multimer_cytosolic_diags(&rep.chains[0]);
    multi_diags.extend(build_test_multimer_cytosolic_diags(&rep.chains[1]));
    let mut multi_post_diags = Vec::new();
    let multi_summaries: Vec<_> = rep
        .chains
        .iter()
        .map(super::fixtures::summary_from_test_chain)
        .collect();
    crate::diagnostics::complex_buffer::evaluate_complex_colysis_ph_diagnostics(
        &multi_summaries,
        crate::chain_eval::ComplexStoichiometryKind::Heteromer,
        &mut multi_diags,
        &mut multi_post_diags,
    );
    assert!(
        multi_diags
            .iter()
            .any(|d| d.code.as_str() == "COMPLEX_BUFFER_PH_CONFLICT"
                && d.severity == ConstructDiagnosticSeverity::Warning),
        "Multimer must emit COMPLEX_BUFFER_PH_CONFLICT: {multi_diags:?}"
    );
    assert!(
        multi_diags
            .iter()
            .any(|d| d.code.as_str() == "ISOELECTRIC_CRASH_PH74"
                && d.severity == ConstructDiagnosticSeverity::Info),
        "Multimer must demote ISOELECTRIC_CRASH_PH74 to Info: {multi_diags:?}"
    );
    assert!(
        !multi_diags
            .iter()
            .any(|d| d.code.as_str() == "ISOELECTRIC_3D_SHIFT_CRASH")
    );
}

#[test]
fn wave5_cropped_construct_hx3h_masks_excised_third_ligand_and_finds_retained() {
    let tpl_str = b"MKVHAALHKQFNPWYRSTVGDEKLNAMTVEQRW";
    let tpl_seq: Vec<Residue> = tpl_str
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let angles = vec![
        (
            (-57.0_f32).to_radians(),
            (-47.0_f32).to_radians(),
            core::f32::consts::PI,
        );
        tpl_seq.len()
    ];
    let mut atoms = pvault_3d::nerf::synthesize_ideal_backbone(&tpl_seq, &angles);
    let mid = [
        f32::midpoint(atoms[3].cb[0], atoms[7].cb[0]),
        f32::midpoint(atoms[3].cb[1], atoms[7].cb[1]),
        f32::midpoint(atoms[3].cb[2], atoms[7].cb[2]),
    ];
    for (idx, target_cb) in [
        (21usize, [mid[0] + 4.2, mid[1], mid[2]]),
        (29usize, [mid[0], mid[1] + 5.4, mid[2]]),
    ] {
        let a = &mut atoms[idx];
        let shift = [
            target_cb[0] - a.cb[0],
            target_cb[1] - a.cb[1],
            target_cb[2] - a.cb[2],
        ];
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += shift[0];
            p[1] += shift[1];
            p[2] += shift[2];
        }
    }
    let p3d = build_synthetic_precomputed_3d(&tpl_seq, atoms, None);

    let full_spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(&tpl_seq),
        Some(&p3d),
    );
    assert_eq!(full_spine.verified_3d_hx3h_spans, vec![[4, 8]]);

    // C-terminal crop (1..=16) excises both E22 and E30: broken 2-His dyad must NOT verify
    let cropped = &tpl_seq[..16];
    let cropped_spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::with_termini(
            cropped,
            pvault_core::types::SequenceTermini::INTACT_N,
        ),
        Some(&p3d),
    );
    assert!(
        cropped_spine.verified_3d_hx3h_spans.is_empty(),
        "Excised 3rd ligands must not corroborate cropped 2-His dyad"
    );

    // Internal deletion excising D21..K23 (indices 20..23) drops closer E22 while retaining E30
    let mut del_loop = tpl_seq[..20].to_vec();
    del_loop.extend_from_slice(&tpl_seq[23..]);
    let del_spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(&del_loop),
        Some(&p3d),
    );
    assert_eq!(
        del_spine.verified_3d_hx3h_spans,
        vec![[4, 8]],
        "Retained E30 must corroborate H4..H8 when closer E22 was excised"
    );
}

#[test]
fn wave5_distant_curated_metal_clusters_preserve_intervening_internal_idr_linker() {
    let mut seq = Vec::with_capacity(132);
    let n_dom = b"MKVLIFWCAACIVCYKQFNPWYRSTVGD";
    let linker = b"GSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSGS";
    let c_dom = b"MKVLIFWCAACIVCYKQFNPWYRSTVGDEKLN";
    for &b in n_dom.iter().chain(linker.iter()).chain(c_dom.iter()) {
        seq.push(Residue::from_ascii(b).expect("aa"));
    }
    let spine = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(&seq),
        None,
    );
    assert!(
        spine.soluble_core_crop.max_idr_span_len_q() >= 50,
        "Baseline 60-aa GS linker must register as LowComplexityIdr"
    );
    assert!(
        !spine.soluble_core_crop.crop_applied,
        "1D IDR abstention contract must never trim 1D LowComplexityIdr regions without 3D coordinates"
    );
}

fn assert_short_metal_3d_corroborated_vs_rod(
    seq: &[Residue],
    compact_placements: &[(usize, [f32; 3])],
    motif_id: &str,
    expected_ligands: usize,
) {
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use std::f32::consts::PI;

    let mut compact: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 64")]
            let x = (i as f32) * 3.8;
            place_atom_with_cb([x, 0.0, 25.0])
        })
        .collect();
    for &(idx, cb) in compact_placements {
        compact[idx] = place_atom_with_cb(cb);
    }
    let p3d_ok = build_synthetic_precomputed_3d(seq, compact, None);
    let surf_ok = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_ok),
        pvault_core::types::PolypeptideSlice::full_length(seq),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("compact metal surface");
    assert_eq!(surf_ok.metal_coordinated_residues.len(), expected_ligands);

    let rod_angles = vec![(-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI); seq.len()];
    let p3d_rod =
        build_synthetic_precomputed_3d(seq, synthesize_ideal_backbone(seq, &rod_angles), None);
    let spine_rod = crate::surface_and_rescue::PrecomputedChainSpineCore::build(
        pvault_core::types::PolypeptideSlice::full_length(seq),
        Some(&p3d_rod),
    );
    assert!(
        spine_rod
            .refuted_3d_metal_spans
            .iter()
            .any(|&(id, _)| id == motif_id),
        "Unfolded linear rod {motif_id} (< 14 aa) must be refuted: {:?}",
        spine_rod.refuted_3d_metal_spans
    );
    let surf_rod =
        crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts_with_spine(
            Some(&p3d_rod),
            pvault_core::types::PolypeptideSlice::full_length(seq),
            ConstructCompartmentIntent::Cytosolic,
            &spine_rod,
            &[],
        )
        .surface_audit
        .expect("rod metal surface");
    assert!(surf_rod.metal_coordinated_residues.is_empty());
}

#[test]
fn batch5b_short_metal_spans_enforce_3d_geometry_and_reject_unfolded_rods() {
    let parse =
        |s: &[u8]| -> Vec<Residue> { s.iter().filter_map(|&b| Residue::from_ascii(b)).collect() };
    // 1. fe4s4_ferredoxin (`C-x(2)-C-x(2)-C-x(3)-C`, span_len = 11 < 14; padded to >= 30 aa)
    assert_short_metal_3d_corroborated_vs_rod(
        &parse(b"AAKLCSECISCSKVCAAKLAAKLAAGGAAGK"),
        &[
            (4, [0.0, 0.0, 0.0]),
            (7, [7.0, 0.0, 0.0]),
            (10, [3.5, 6.06, 0.0]),
            (14, [3.5, 2.02, 5.72]),
        ],
        "fe4s4_ferredoxin",
        4,
    );
    // 2. radical_sam_cxxxcyyc (`C-x(3)-C-x(2)-C`, span_len = 8 < 14; padded to >= 30 aa)
    assert_short_metal_3d_corroborated_vs_rod(
        &parse(b"AAKLCNIQCNYCAAKLAAKLAAGGAAGKAAKL"),
        &[
            (4, [0.0, 0.0, 0.0]),
            (8, [6.5, 0.0, 0.0]),
            (11, [3.25, 5.6, 0.0]),
        ],
        "radical_sam_cxxxcyyc",
        3,
    );
    // 3. ring_finger_c3hc4 (`C-x-H-x-[LIVMFY]-C-x(2)-C-[LIVMYA]`, span_len = 10 < 14; padded to >= 30 aa)
    assert_short_metal_3d_corroborated_vs_rod(
        &parse(b"AAKLCKHVLCKACAAKLAAKLAAGGAAGKAAK"),
        &[
            (4, [0.0, 0.0, 0.0]),
            (6, [5.5, 0.0, 0.0]),
            (9, [11.0, 4.0, 0.0]),
            (12, [15.0, 1.0, 0.0]),
        ],
        "ring_finger_c3hc4",
        4,
    );
}

#[test]
fn batch5b_orphan_construct_abstains_from_pross_without_synthetic_3di_priors() {
    let seq: Vec<Residue> = b"ALVWFILVWYALVWFILVWYALVWFILVWY"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 40")]
            let x = (i as f32) * 18.0;
            place_atom_with_cb([x, 0.0, 0.0])
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let (single_clade, single_hoisted) =
        crate::surface_and_rescue::build_single_sequence_clade_and_hoisted(&seq);

    let orphan_priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &seq,
        construct_residues: &seq,
        residue_map: None,
        clade_profile: &single_clade,
        hoisted: &single_hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: None,
        quaternary_interface_mask: None,
        cofactor_pocket_mask: None,
        construct_topology_exclude_mask: None,
        atom_topology_exclude_mask: None,
        metal_coordinated_construct_positions: None,
    });
    assert!(
        orphan_priors
            .iter()
            .all(|p| !p.has_msa_coverage && p.aa_log2_odds.iter().all(|&v| !v.is_finite())),
        "Orphan construct (Neff < 20) must abstain cleanly without synthetic State3Di-v2 priors: {:?}",
        orphan_priors.first()
    );

    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Membrane,
    ] {
        let surf = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
            Some(&p3d),
            pvault_core::types::PolypeptideSlice::full_length(&seq),
            intent,
            &[],
        );
        let rescue = evaluate_standalone_3d_rescue_without_cluster(
            &seq,
            intent,
            Some(&p3d),
            &surf,
            &[],
            &[],
        );
        assert!(
            rescue.pross_rescue_mutations.is_empty(),
            "Orphan construct ({intent:?}) must not propose synthetic PROSS mutations: {:?}",
            rescue.pross_rescue_mutations
        );
    }
}

#[test]
fn batch5b_orphan_and_singleton_cys_scrub_requires_clade_mutability() {
    let mut seq = vec![Residue::A; 24];
    seq[4] = Residue::C;
    seq[10] = Residue::C;
    let crop = compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&seq));
    let surf = ChainSurfaceAuditDto {
        exposed_free_cysteines: vec![
            pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(5),
                hse_up: 1,
                coord_8a: 1,
            },
            pvault_3d::ExposedFreeCysDto {
                residue_1based: cpos(11),
                hse_up: 2,
                coord_8a: 1,
            },
        ],
        ..ChainSurfaceAuditDto::default()
    };

    // 1. Singleton clade (non_gap_count == 1) must NOT scrub Cys
    let (singleton_clade, _) =
        crate::surface_and_rescue::build_single_sequence_clade_and_hoisted(&seq);
    let aligned_all: Vec<Option<CentroidCol0>> =
        (0..seq.len()).map(CentroidCol0::try_from_usize).collect();
    let singleton_panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "SINGLETON",
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&singleton_clade),
        aligned_query_cols: Some(&aligned_all),
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,

        crop_decision: &crate::CropDecision::NotNeeded,
    });
    assert!(
        !singleton_panel
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed"),
        "Singleton clade (non_gap_count < 2) must omit cys_scrubbed"
    );

    // 2. Multi-seq clade with pos 5 unaligned (None) and pos 11 aligned & unconserved -> only C11S
    let (clade, mut partial_cols) = make_unconserved_cys_clade(&seq);
    partial_cols[4] = None;
    let partial_panel = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "UNALIGNED_POS5",
        raw_residues: &seq,
        raw_termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
        intent: ConstructCompartmentIntent::Cytosolic,
        soluble_core_crop: &crop,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&partial_cols),
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        cofactor_pocket_mask: pvault_core::types::FrameMaskRef::empty(),
        include_mutagenic_rescue: true,
        raw_non_titratable_cys_masked: 0,
        cropped_non_titratable_cys_masked: 0,
        authoritative_baseline_verdict: None,
        cleaved_mature_span: None,

        crop_decision: &crate::CropDecision::NotNeeded,
    });
    let cys_var = partial_panel
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("aligned unconserved C11 must scrub");
    assert_eq!(
        cys_var
            .mutations_applied
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        vec!["C11S".to_owned()]
    );
}

#[test]
fn batch5b_structured_liability_motif_crop_and_protease_span() {
    let seq: Vec<Residue> = b"MAKRQKRAAAGSIIVAAAAAA"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let poly = pvault_core::types::PolypeptideSlice::full_length(&seq);
    let motifs = super::super::chain_eval::partition_chain_motifs(
        &pvault_query::prosite::scan_sequence_motifs(poly, None, false),
        &ContextualMotifContext {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Secreted,
            has_signal_peptide: false,
            sp_cleavage_pos: None,
            tm_helices: 0,
            target_core_bounds: Some(cspan(1, 21)),
            mature_span: Some(cspan(1, 21)),
            topology_spans: &[],
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            metal_coordinated_residues: &[],
            disulfide_bonded_residues: &[],
            redox_occupied_cys_1based: &[],
            has_full_cov_exp_pdb: false,
            verified_3d_cofactors: &[],
            pdom_sea_spans: &[cspan(1, 21)],
            pdom_cofactors: &[],
            has_cytochrome_c_pdom: false,
            raw_membrane_n_term_topology:
                pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        },
    );
    assert!(
        motifs
            .liability_motifs
            .iter()
            .any(|m| m.is_actionable_endogenous_protease() && m.span == Some(cspan(11, 15))),
        "SEA motif span must be carried structurally: {:?}",
        motifs.liability_motifs
    );
    let filtered = super::super::chain_eval::filter_liability_motifs_to_bounds(
        &motifs.liability_motifs,
        Some(cspan(1, 10)),
    );
    assert!(
        filtered
            .iter()
            .all(|m| m.span.is_none_or(|sp| sp.end_1based() <= 10)),
        "Cropped bounds 1..=10 must exclude SEA motif at 11..=15: {filtered:?}"
    );
}

#[test]
fn rca4_cluster_id_clade_scope_respects_90pct_fitness_gate_and_preserves_dms_batch() {
    use crate::ConstructAuditQuery;
    use pvault_core::types::TopologyMode;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    // 60-aa centroid + 15 mildly varied cluster members so APC epistasis runs cleanly.
    let centroid = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID RasClade\n#=GF AC PF00071.1\n");
    let _ = writeln!(sto, "sp|P01119|RAS1_PHYPO {centroid}");
    let alt_aas = *b"AVILSTNQ";
    for idx in 1..=15usize {
        let mut s = centroid.as_bytes().to_vec();
        // ~75% pairwise identity across members so effective clade depth Neff > 1.5 (non-singleton clade)
        for k in 0..14usize {
            let pos = (idx * 5 + k * 4) % 58;
            if pos != 11 {
                s[pos] = alt_aas[(idx + k) % alt_aas.len()];
            }
        }
        let seq_s = String::from_utf8(s).expect("utf8");
        let _ = writeln!(sto, "MEM_{idx:02} {seq_s}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let pv_path = tmp.path().join("rca4_clade.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("parse");
    vw.finish(&pv_path).expect("finish");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader);

    // 1. Divergent ortholog (~70% identity -> 18 mutations out of 60) with explicit cluster_id:
    //    MUST abstain from construct_fitness (< 90%), emit EPISTASIS_FITNESS_SKIPPED citing
    //    RAS1_PHYPO, while STILL computing dms_window and batch_leaderboard!
    let mut ortho_bytes = centroid.as_bytes().to_vec();
    for pos in (0..60).step_by(3) {
        if pos < 54 {
            ortho_bytes[pos] = if ortho_bytes[pos] == b'A' { b'W' } else { b'A' };
        }
    }
    let ortho_seq = String::from_utf8(ortho_bytes).expect("utf8");
    let mut batch_mut = ortho_seq.as_bytes().to_vec();
    batch_mut[11] = b'D';
    let batch_seqs = vec![String::from_utf8(batch_mut).expect("utf8")];
    let mut q_div = ConstructAuditQuery::new(&ortho_seq);
    q_div.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    q_div.include_epistasis = true;
    q_div.dms_span = Some(cspan(10, 14));
    q_div.batch_construct_seqs = Some(&batch_seqs);

    let rep_div = svc.audit_construct(&q_div).expect("divergent audit");
    assert!(
        rep_div.chains[0].construct_fitness.is_none(),
        "Explicit cluster_id with < 90% ortholog must abstain from construct_fitness: {:?}",
        rep_div.chains[0].construct_fitness
    );
    let skip_diag = rep_div
        .all_diagnostics()
        .into_iter()
        .find(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED")
        .expect("must emit EPISTASIS_FITNESS_SKIPPED");
    assert!(
        skip_diag.message.contains("RAS1_PHYPO") && skip_diag.message.contains("90.0%"),
        "EPISTASIS_FITNESS_SKIPPED must name centroid accession and 90.0% floor: {}",
        skip_diag.message
    );
    assert!(
        rep_div.dms_window.is_some(),
        "dms_window must still succeed when construct_fitness abstains"
    );
    assert!(
        rep_div
            .batch_leaderboard
            .as_ref()
            .is_some_and(|b| !b.is_empty()),
        "batch_leaderboard must still succeed when construct_fitness abstains"
    );

    // 2. Point mutant (>= 90% identity -> 1 mutation out of 60) with explicit cluster_id:
    //    MUST populate construct_fitness with explicit reference_accession and reference_pct_id.
    let mut near_bytes = centroid.as_bytes().to_vec();
    near_bytes[11] = b'D';
    let near_seq = String::from_utf8(near_bytes).expect("utf8");
    let mut q_near = ConstructAuditQuery::new(&near_seq);
    q_near.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    q_near.include_epistasis = true;
    let rep_near = svc.audit_construct(&q_near).expect("near mutant audit");
    let fit = rep_near.chains[0]
        .construct_fitness
        .as_ref()
        .expect(">= 90% mutant must compute construct_fitness");
    assert_eq!(
        fit.reference_accession.as_deref(),
        Some("sp|P01119|RAS1_PHYPO")
    );
    assert!(
        fit.reference_pct_id >= 95.0,
        "expected >= 95% reference_pct_id, got {}",
        fit.reference_pct_id
    );
}

#[test]
fn test_wave_a1_furin_secreted_only_and_selenocysteine() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();

    // 1. Furin R-x-[RK]-R-{P}: warns strictly under Secreted intent; silent under Cytosolic & Membrane;
    //    P1' = P never triggers even under Secreted.
    let furin_ok = ">furin_pos\nMDEKTAYIAKQRQISFVKSHFSRQRAKRSLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    let furin_pro = ">furin_pro\nMDEKTAYIAKQRQISFVKSHFSRQRAKRPLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Membrane,
    ] {
        let mut q = ConstructAuditQuery::new(furin_ok);
        q.intent = intent;
        let rep = svc.audit_construct(&q).expect("audit furin non-secreted");
        assert!(
            !rep.all_diagnostics()
                .iter()
                .any(|d| d.code.as_str() == "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE"),
            "Furin must not emit warning under {intent:?}: {:?}",
            rep.all_diagnostics()
        );
    }
    let mut q_sec = ConstructAuditQuery::new(furin_ok);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc.audit_construct(&q_sec).expect("audit furin secreted");
    assert!(
        !rep_sec
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE"),
        "Retired @furin_dibasic must never emit ENDOGENOUS_PROTEASE_CLEAVAGE_SITE under Secreted intent: {:?}",
        rep_sec.all_diagnostics()
    );
    let mut q_pro = ConstructAuditQuery::new(furin_pro);
    q_pro.intent = ConstructCompartmentIntent::Secreted;
    let rep_pro = svc.audit_construct(&q_pro).expect("audit furin P1'=P");
    assert!(
        !rep_pro
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE"),
        "Furin with P1'=P must not warn under Secreted intent"
    );

    // 2. Selenocysteine (U): emits SELENOCYSTEINE_UGA_STOP_RISK (Warning) when >= 1 U present
    let seleno_seq = ">seleno_chain\nMDEKTAYIAKQRQISFVKSHFSUQRLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    let rep_u = svc
        .audit_construct(&ConstructAuditQuery::new(seleno_seq))
        .expect("audit selenoprotein");
    assert!(
        rep_u.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "SELENOCYSTEINE_UGA_STOP_RISK"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Expected SELENOCYSTEINE_UGA_STOP_RISK warning: {:?}",
        rep_u.all_diagnostics()
    );
    let rep_no_u = svc
        .audit_construct(&ConstructAuditQuery::new(furin_ok))
        .expect("audit non-seleno");
    assert!(
        !rep_no_u
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "SELENOCYSTEINE_UGA_STOP_RISK")
    );
}

#[test]
fn test_wave_a1_ndegron_compartment_and_neo_nterm_gating() {
    let (_tmp, svc, _) = build_polymorphic_audit_test_service();
    let furin_ok = ">furin_pos\nMDEKTAYIAKQRQISFVKSHFSRQRAKRSLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    let mut q_sec = ConstructAuditQuery::new(furin_ok);
    q_sec.intent = ConstructCompartmentIntent::Secreted;
    let rep_sec = svc.audit_construct(&q_sec).expect("audit secreted");

    // (a) Secreted intent -> N_DEGRON_SKIPPED (zero N_DEGRON_HALF_LIFE_RISK warning)
    assert!(
        rep_sec.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "N_DEGRON_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped
        }),
        "Secreted intent must emit N_DEGRON_SKIPPED: {:?}",
        rep_sec.all_diagnostics()
    );
    assert!(
        !rep_sec
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK")
    );
    // (b) Membrane intent with Type-III N_out topology -> N_DEGRON_SKIPPED
    let mem_nout = ">mem_nout\nMDDDDEEEEALLLLIIIIVVVVLLLLIIIIVVVAAAKKKRRRRRDEKTAYIAKQRQISFVK";
    let mut q_mem = ConstructAuditQuery::new(mem_nout);
    q_mem.intent = ConstructCompartmentIntent::Membrane;
    let rep_mem = svc.audit_construct(&q_mem).expect("audit membrane N_out");
    assert!(
        rep_mem.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "N_DEGRON_SKIPPED"
                && d.severity == ConstructDiagnosticSeverity::Skipped
        }),
        "Lumenal N_out Membrane construct must emit N_DEGRON_SKIPPED: {:?}",
        rep_mem.all_diagnostics()
    );
    // (c) Intact native Met1-Arg (Cytosolic, no cleavage) -> NEVER Warning (Info or Pass only)
    let native_mr = ">native_mr\nMRDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLSGAEK";
    let rep_mr = svc
        .audit_construct(&ConstructAuditQuery::new(native_mr))
        .expect("audit intact Met1-Arg");
    assert!(
        !rep_mr.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Intact Met1 construct must not emit N_DEGRON_HALF_LIFE_RISK Warning: {:?}",
        rep_mr.all_diagnostics()
    );
    // (d) Post-cleavage neo-N-terminus (His6-TEV-Phe/Asp exposing primary/secondary Arg/N-end) -> Warning!
    let cleaved_phe =
        ">cleaved_phe\nMGSSHHHHHHSSGENLYFQFDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS";
    let rep_phe = svc
        .audit_construct(&ConstructAuditQuery::new(cleaved_phe))
        .expect("audit cleaved neo-N-term Phe");
    assert!(rep_phe.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK"
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));
    let cleaved_asp =
        ">cleaved_asp\nMGSSHHHHHHSSGENLYFQDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS";
    let mut q_asp_euk = ConstructAuditQuery::new(cleaved_asp);
    q_asp_euk.host = pvault_core::biophysics::ExpressionHost::Mammalian;
    let rep_asp = svc.audit_construct(&q_asp_euk).expect("audit Asp Mam");
    assert!(rep_asp.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK"
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));
    let rep_asp_ec = svc
        .audit_construct(&ConstructAuditQuery::new(cleaved_asp))
        .expect("audit Asp E. coli");
    assert!(
        !rep_asp_ec
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK")
    );
    // (e) Post-cleavage tertiary Asn (N) under Mammalian -> Info (never Warning)
    let cleaved_asn =
        ">cleaved_asn\nMGSSHHHHHHSSGENLYFQNDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS";
    let mut q_asn_euk = ConstructAuditQuery::new(cleaved_asn);
    q_asn_euk.host = pvault_core::biophysics::ExpressionHost::Mammalian;
    let rep_asn = svc.audit_construct(&q_asn_euk).expect("audit Asn Mam");
    assert!(rep_asn.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK"
            && d.severity == ConstructDiagnosticSeverity::Info
    }));
    assert!(!rep_asn.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK"
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));
    // (f) Post-cleavage Pro (P via WELQ↓P; TEV disallows P1'=P) -> Info (never Warning)
    let cleaved_pro =
        ">cleaved_pro\nMGSSHHHHHHSSGWELQPDEKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDQLS";
    let rep_pro = svc
        .audit_construct(&ConstructAuditQuery::new(cleaved_pro))
        .expect("audit cleaved neo-N-term Pro");
    assert!(!rep_pro.all_diagnostics().iter().any(|d| {
        d.code.as_str() == "N_DEGRON_HALF_LIFE_RISK"
            && d.severity == ConstructDiagnosticSeverity::Warning
    }));
}

pub(super) fn build_deep_clade_w12_test_service(
    centroid_col11_aa: u8,
) -> (tempfile::TempDir, VaultService<LocalMmapStorage>, Vec<u8>) {
    use pvault_core::types::TopologyMode;
    use pvault_ingest::parse_stockholm_stream;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    let base = b"ACDEFGHIKLMWPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    assert_eq!(base.len(), 60);
    assert_eq!(base[11], b'W');
    let mut centroid = base.to_vec();
    centroid[11] = centroid_col11_aa;
    let alt_aas = *b"AILMVSTNQEDKR";
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DeepCladeA1\n#=GF AC PF99001.1\n");
    let _ = writeln!(
        sto,
        "MEM_000/1-60 {}",
        std::str::from_utf8(&centroid).unwrap()
    );
    for row in 1..200usize {
        let mut s = base.to_vec();
        let mut_pct = 20 + (row % 50);
        for (col, slot) in s.iter_mut().enumerate().take(60) {
            if col == 11 {
                continue;
            }
            let h = row
                .wrapping_mul(37)
                .wrapping_add(col.wrapping_mul(17))
                .wrapping_add((row ^ col).wrapping_mul(13));
            if h % 100 < mut_pct {
                *slot = alt_aas[(h / 7) % alt_aas.len()];
            }
        }
        let seq_s = String::from_utf8(s).expect("utf8");
        let _ = writeln!(sto, "MEM_{row:03}/1-60 {seq_s}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("wave_a1_unanchored.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&vault_path).expect("finish");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    (tmp, VaultService::new(reader), base.to_vec())
}

#[test]
fn test_wave_a1_unanchored_single_query_delta_e_scoping_and_impossible_site_parity() {
    let (_tmp, svc, base) = build_deep_clade_w12_test_service(b'W');

    // 1. Unanchored WT-like query with 2 benign mutations at variable sites -> MUST NOT classify Destabilizing!
    let mut wt_var = base.clone();
    wt_var[0] = b'V';
    wt_var[1] = b'L';
    let wt_fasta = format!(">wt_var\n{}", std::str::from_utf8(&wt_var).unwrap());
    let mut q_wt = ConstructAuditQuery::new(&wt_fasta);
    q_wt.include_epistasis = true;
    let rep_wt = svc.audit_construct(&q_wt).expect("unanchored wt");
    if let Some(fit) = &rep_wt.chains[0].construct_fitness {
        assert_eq!(
            fit.effect_class, None,
            "Unanchored WT query without impossible site must omit effect_class (None): {fit:?}"
        );
    }

    // 2. Unanchored single-query with conserved W12 -> D (H_i <= 1.0, occ >= 0.80, neff >= 50, Δh_i <= -5 nats):
    //    MUST trigger site-level impossibility -> Destabilizing!
    let mut imp = base;
    imp[11] = b'D';
    let imp_fasta = format!(">imp_w12d\n{}", std::str::from_utf8(&imp).unwrap());
    let mut q_imp = ConstructAuditQuery::new(&imp_fasta);
    q_imp.include_epistasis = true;
    let rep_imp = svc.audit_construct(&q_imp).expect("unanchored impossible");
    let fit_imp = rep_imp.chains[0]
        .construct_fitness
        .as_ref()
        .expect("construct_fitness");
    assert_eq!(
        fit_imp.effect_class,
        Some(pvault_core::epistasis::MutationalEffectClass::Destabilizing),
        "Unanchored query violating W12->D with H<=1, occ>=0.8, Neff>=50, Δh<=-5 must classify Destabilizing: {fit_imp:?}"
    );
    assert!(
        rep_imp.chains[0]
            .violations
            .iter()
            .any(|v| v.query_pos_1based.map(Pos1::get) == Some(12)),
        "violations must agree 1-to-1 on W12->D: {:?}",
        rep_imp.chains[0].violations
    );
}

#[test]
fn test_wave_a1_unanchored_impossible_site_promotes_x_centroid_neutral_delta_e() {
    // Centroid has non-canonical 'X' at col 11 while clade is 100% W:
    // `evaluate_construct_residues` skips 'X' (total_delta_e == 0.0 -> NearlyNeutral),
    // yet site-level impossibility on W12->D must STILL promote effect_class to Destabilizing!
    let (_tmp, svc_x, mut imp) = build_deep_clade_w12_test_service(b'X');
    imp[11] = b'D';
    let imp_fasta = format!(">imp_w12d\n{}", std::str::from_utf8(&imp).unwrap());
    let mut q_imp = ConstructAuditQuery::new(&imp_fasta);
    q_imp.include_epistasis = true;
    let rep_imp_x = svc_x
        .audit_construct(&q_imp)
        .expect("unanchored impossible with X centroid");
    let fit_imp_x = rep_imp_x.chains[0]
        .construct_fitness
        .as_ref()
        .expect("construct_fitness_x");
    assert_eq!(
        fit_imp_x.effect_class,
        Some(pvault_core::epistasis::MutationalEffectClass::Destabilizing),
        "Unanchored impossible site must promote effect_class to Destabilizing even when centroid[col]==X yields total_delta_e==0: {fit_imp_x:?}"
    );
}
