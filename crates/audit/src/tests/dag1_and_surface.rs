use super::super::chain_eval::{ContextualMotifContext, partition_chain_motifs};
use super::super::projection::{
    AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use super::super::variants::synthesize_chain_variant_panel;
use super::super::*;
use super::fixtures::*;
use crate::surface_and_rescue::{
    RescueEval3dContext, evaluate_standalone_3d_rescue_without_cluster,
};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, ConstructPreFlightStatus,
    compute_soluble_core_crop, evaluate_cleavage_and_mature_profile,
    evaluate_isoelectric_buffer_audit, evaluate_terminal_boundary_caps,
};
use pvault_core::types::{CanonicalSpan0, ClusterId, ConstructSpan1, Residue};
use pvault_storage::backend::LocalMmapStorage;

fn build_test_dag1_chain_dto_with_motifs(
    dag1: &[Residue],
) -> (
    ChainViabilityDto,
    Vec<super::super::chain_eval::StructuredLiabilityMotif>,
) {
    let poly = pvault_core::types::PolypeptideSlice::full_length(dag1);
    let mut bio = BiophysicsSummaryDto::from_polypeptide(poly);
    let soluble_core_crop = compute_soluble_core_crop(poly);
    bio.longest_idr = soluble_core_crop.max_idr_span_len_q();
    let dag1_motifs = partition_chain_motifs(
        &pvault_query::prosite::scan_sequence_motifs(poly, None, false),
        &ContextualMotifContext {
            construct_slice: poly,
            intent: ConstructCompartmentIntent::Cytosolic,
            has_signal_peptide: bio.has_signal_peptide,
            sp_cleavage_pos: soluble_core_crop.signal_peptide_cleavage_pos,
            tm_helices: bio.tm_helices,
            target_core_bounds: ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(dag1.len()).unwrap_or(u16::MAX),
            ),
            mature_span: ConstructSpan1::from_raw_1based(
                1,
                u16::try_from(dag1.len()).unwrap_or(u16::MAX),
            ),
            topology_spans: &soluble_core_crop.topology_spans,
            atoms0: None,
            gap_runs: &[],
            projection: None,
            states_3di: None,
            refuted_3d_metal_spans: &[],
            verified_3d_hx3h_spans: &[],
        },
    );
    let motif_strings: Vec<String> = dag1_motifs
        .liability_motifs
        .iter()
        .map(|m| m.display.clone())
        .collect();
    let mut dto = ChainViabilityDto {
        chain_id: 1,
        identical_to_chain_id: None,
        header: "DAG1_HUMAN".to_owned(),
        seq_len: dag1.len(),
        matched_accession: Some("Q14118".to_owned()),
        matched_seq_id: Some(1),
        cluster_id: Some(1),
        family_name: None,
        neff: 64.0,
        homolog_count: 120,
        has_signal_peptide: bio.has_signal_peptide,
        signal_peptide_cleavage_pos: soluble_core_crop.signal_peptide_cleavage_pos,
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: bio.max_hydro_19,
        gravy: bio.gravy,
        cys_count: bio.cys_count,
        aliphatic_index: bio.aliphatic_index,
        net_charge_ph74: bio.net_charge_ph74,
        status: ConstructPreFlightStatus::Error,
        liability_motifs: motif_strings,
        compartment_hints: Vec::new(),
        cofactor_hints: Vec::new(),
        backup_orthologs: Vec::new(),
        cleavage_profile: evaluate_cleavage_and_mature_profile(
            poly,
            ConstructCompartmentIntent::Cytosolic,
        ),
        buffer_audit: {
            let mut b = evaluate_isoelectric_buffer_audit(dag1);
            b.attach_3d_pi(Some(7.61));
            b
        },
        cropped_buffer_audit: None,
        chemical_liabilities: Vec::new(),
        boundary_cap_audit: evaluate_terminal_boundary_caps(poly, 1, 895),
        soluble_core_crop,
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: Some(build_test_dag1_surface_audit()),
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    };
    dto.recommended_variants = synthesize_chain_variant_panel(dag1, &dto);
    (dto, dag1_motifs.liability_motifs)
}

pub(super) fn build_test_dag1_chain_dto(dag1: &[Residue]) -> ChainViabilityDto {
    build_test_dag1_chain_dto_with_motifs(dag1).0
}

fn build_test_dag1_surface_audit() -> ChainSurfaceAuditDto {
    ChainSurfaceAuditDto {
        max_sap_8a: 0.92,
        surface_aggregation_patches: Vec::new(),
        disulfide_pairs: vec![
            pvault_3d::DisulfideCysPairDto {
                res_i_1based: cpos(182),
                res_j_1based: cpos(264),
                cb_distance_a: 5.19,
                ca_distance_a: 5.58,
            },
            pvault_3d::DisulfideCysPairDto {
                res_i_1based: cpos(669),
                res_j_1based: cpos(713),
                cb_distance_a: 5.18,
                ca_distance_a: 5.61,
            },
        ],
        exposed_free_cysteines: Vec::new(),
        buried_free_cysteines_count: 1,
        metal_coordinated_cysteines_count: 0,
        metal_coordinated_residues: Vec::new(),
        electrostatic_patches: Vec::new(),
        dipole_moment_debye: 280.0,
        dipole_per_100aa: 56.0,
        high_viscosity_dipole_risk: false,
        isoelectric_point_3d: Some(7.61),
        protected_interface_residues_count: 52,
        ..ChainSurfaceAuditDto::default()
    }
}

#[test]
fn wave1_dag1_human_diagnostics_and_cropped_variant() {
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
    let dag1: Vec<Residue> = DAG1_HUMAN.bytes().filter_map(Residue::from_ascii).collect();
    let (dag1_dto, dag1_motifs) = build_test_dag1_chain_dto_with_motifs(&dag1);
    let wt_crop_var = dag1_dto
        .recommended_variants
        .iter()
        .find(|v| v.variant_id == "wt_cropped_core")
        .expect("wt_cropped_core variant present");
    assert_eq!(wt_crop_var.crop_span, cspan(30, 746));
    assert_eq!(wt_crop_var.sequence.len(), 717);

    let diags = build_test_chain_diagnostics_with_motifs(
        &dag1_dto,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &dag1_motifs,
        &[],
        &[],
    );
    let tm_diag = diags
        .iter()
        .find(|d| d.code == "TM_IN_CYTOSOLIC")
        .expect("TM_IN_CYTOSOLIC present");
    assert_eq!(tm_diag.action_payload.as_deref(), Some("30:746"));
    assert!(
        diags
            .iter()
            .any(|d| d.code == "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE")
    );
    assert!(diags.iter().any(|d| d.code == "DISULFIDE_IN_CYTOSOLIC"));
    assert!(diags.iter().any(|d| d.code == "LONG_DISORDERED_SEGMENT"));
    assert!(
        diags
            .iter()
            .any(|d| d.code == "TERMINAL_BOUNDARY_CAP_SKIPPED")
    );
    let buf_diag = diags
        .iter()
        .find(|d| d.code == "ISOELECTRIC_3D_SHIFT_CRASH")
        .expect("ISOELECTRIC_3D_SHIFT_CRASH present when pi_3d=7.61");
    assert!(
        buf_diag.message.contains("folded pI_3D to 7.61 (1D pI = "),
        "unexpected buf_diag message: {}",
        buf_diag.message
    );
    assert!(dag1_dto.buffer_audit.active_pi > 8.0);
    assert_eq!(dag1_dto.buffer_audit.isoelectric_point_3d, Some(7.61));
}

fn synthesize_dag1_two_domain_bundle_atoms(
    dag1: &[Residue],
) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); dag1.len()];
    let mut atoms0 = pvault_3d::nerf::synthesize_ideal_backbone(dag1, &angles);
    // Pack Domain 1 (0..313) and Domain 2 (485..718) into compact 25-aa helix bundles (~30 A diameter)
    // separated by 400 A across the mucin stalk (313..485), plus cytosolic tail at +600 A.
    for (idx, atom) in atoms0.iter_mut().enumerate() {
        let base_ca = atom.ca;
        let target = if idx < 313 {
            let seg = idx / 25;
            let rem = if seg % 2 == 0 {
                idx % 25
            } else {
                24 - (idx % 25)
            };
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 313")]
            [
                ((seg * 7) % 4) as f32 * 4.0,
                ((seg * 5) % 3) as f32 * 4.0,
                rem as f32 * 0.5,
            ]
        } else if idx < 485 {
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 485")]
            [40.0 + (idx - 313) as f32 * 2.2, 0.0, 0.0]
        } else if idx < 718 {
            let d_idx = idx - 485;
            let seg = d_idx / 25;
            let rem = if seg % 2 == 0 {
                d_idx % 25
            } else {
                24 - (d_idx % 25)
            };
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 233")]
            [
                450.0 + ((seg * 7) % 3) as f32 * 4.0,
                ((seg * 5) % 3) as f32 * 4.0,
                rem as f32 * 0.5,
            ]
        } else {
            #[expect(clippy::cast_precision_loss, reason = "small test indices <= 895")]
            [600.0 + (idx - 718) as f32 * 1.5, 0.0, 0.0]
        };
        let shift = [
            target[0] - base_ca[0],
            target[1] - base_ca[1],
            target[2] - base_ca[2],
        ];
        for pt in [
            &mut atom.n,
            &mut atom.ca,
            &mut atom.c,
            &mut atom.o,
            &mut atom.cb,
        ] {
            pt[0] += shift[0];
            pt[1] += shift[1];
            pt[2] += shift[2];
        }
    }
    atoms0
}

#[test]
fn wave2_dag1_human_3d_compartment_isolation_and_mucin_dipole() {
    let dag1 = dag1_human_residues();
    let atoms0 = synthesize_dag1_two_domain_bundle_atoms(&dag1);
    let mut p3d_ctx = build_synthetic_precomputed_3d(&dag1, atoms0, None);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q[313..485].fill(35);
    p3d_ctx.resolved_3d.ensemble.state0.quality_q[718..].fill(35);

    let mut iface_mask = vec![false; dag1.len()];
    compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&dag1))
        .mark_canonical_coiled_coil_heptad_mask(&dag1, &mut iface_mask);
    assert!(!iface_mask.iter().any(|&b| b));

    let surf_ctx = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_ctx),
        pvault_core::types::PolypeptideSlice::full_length(&dag1),
        ConstructCompartmentIntent::Cytosolic,
        &iface_mask,
    );
    let surf = surf_ctx.surface_audit.as_ref().expect("3D surface audit");
    assert_eq!(surf.protected_interface_residues_count, 0);
    assert!(
        surf.dipole_per_100aa < 200.0 && !surf.high_viscosity_dipole_risk,
        "Per-domain dipole must split across mucin stalk 314..485: got {} D/100aa",
        surf.dipole_per_100aa
    );
    assert!(
        surf.surface_aggregation_patches
            .iter()
            .all(|p| p.residue_1based.get() >= 30 && p.residue_1based.get() <= 718)
    );
    assert!(
        surf.electrostatic_patches
            .iter()
            .all(|p| p.residue_1based.get() >= 30 && p.residue_1based.get() <= 718)
    );
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .all(|c| c.residue_1based.get() >= 30 && c.residue_1based.get() <= 718)
    );
    assert!(
        surf.disulfide_pairs
            .iter()
            .all(|d| d.res_i_1based.get() <= 718 && d.res_j_1based.get() <= 718)
    );

    let rescue = evaluate_standalone_3d_rescue_without_cluster(
        &dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(&p3d_ctx),
        &surf_ctx,
        &iface_mask,
    );
    assert!(
        rescue
            .pross_rescue_mutations
            .iter()
            .all(|m| m.position_1based.get() >= 30 && m.position_1based.get() <= 718)
    );
    assert!(
        rescue
            .serp_patches
            .iter()
            .all(|p| p.span.start_1based() >= 30 && p.span.end_1based() <= 718)
    );
}

#[test]
fn wave2_dag1_human_unified_snap_and_offending_diagnostic_spans() {
    let dag1 = dag1_human_residues();
    let iface_mask = vec![false; dag1.len()];
    let (cleavage, buffer, cap, crop) = evaluate_mature_buffer_and_boundary_caps(
        &dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(7.61),
    );
    let mut dag1_dto = build_test_dag1_chain_dto(&dag1);
    dag1_dto.cleavage_profile = cleavage;
    dag1_dto.buffer_audit = buffer;
    dag1_dto.boundary_cap_audit = cap;
    dag1_dto.soluble_core_crop = crop;
    dag1_dto.recommended_variants = synthesize_chain_variant_panel(&dag1, &dag1_dto);

    let diags = build_test_chain_diagnostics(
        &dag1_dto,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &iface_mask,
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code == "CROP_DISRUPTS_OLIGOMER_INTERFACE"),
        "Monomeric DAG1_HUMAN must never emit CROP_DISRUPTS_OLIGOMER_INTERFACE"
    );
    let cap_diag = diags
        .iter()
        .find(|d| d.code == "TERMINAL_BOUNDARY_CAP_SKIPPED")
        .expect(
            "TERMINAL_BOUNDARY_CAP_SKIPPED present when soluble_core_crop.crop_applied == true",
        );
    assert_eq!(cap_diag.span, Some(cspan(30, 746)));
    assert!(
        cap_diag.message.contains("30..=746") && !cap_diag.message.contains("887"),
        "superseded boundary note must match soluble ectodomain crop 30..=746: {}",
        cap_diag.message
    );
    let tm_diag = diags
        .iter()
        .find(|d| d.code == "TM_IN_CYTOSOLIC")
        .expect("TM_IN_CYTOSOLIC present");
    assert_eq!(tm_diag.span, Some(cspan(747, 777)));
    assert_eq!(tm_diag.action_payload.as_deref(), Some("30:746"));
    let idr_diag = diags
        .iter()
        .find(|d| d.code == "LONG_DISORDERED_SEGMENT")
        .expect("LONG_DISORDERED_SEGMENT present");
    assert_ne!(idr_diag.span, Some(cspan(30, 746)));
    let sp_diag = diags
        .iter()
        .find(|d| d.code == "SIGNAL_PEPTIDE_IN_CYTOSOLIC")
        .expect("SIGNAL_PEPTIDE_IN_CYTOSOLIC present");
    assert_eq!(sp_diag.span, Some(cspan(1, 29)));
    assert!(
        sp_diag
            .remediation
            .as_deref()
            .is_some_and(|r| r.contains("30..=746"))
    );
}

#[test]
fn wave2_bidirectional_projection_partial_template_and_cys_scrubbed() {
    let mut dag1_with_cys = dag1_human_residues();
    // Place an unpaired solvent-exposed Cys at full-length position 39 (cropped construct pos 10)
    dag1_with_cys[38] = Residue::C;
    let cropped_689 = dag1_with_cys[29..718].to_vec();
    assert_eq!(cropped_689.len(), 689);
    assert_eq!(cropped_689[9], Residue::C);

    // Space atoms 20 A apart so pos 39 (index 38) has HSE_up = 0 (exposed free thiol)
    let spaced_atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..dag1_with_cys.len())
        .map(|idx| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "test index <= 895 fits exactly in f32"
            )]
            let x = (idx as f32) * 20.0;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.0, 0.0, 0.0],
                ca: [x, 0.0, 0.0],
                c: [x + 1.0, 0.0, 0.0],
                o: [x + 1.5, 1.0, 0.0],
                cb: [x, 1.5, 0.0],
            }
        })
        .collect();
    let full_p3d = build_synthetic_precomputed_3d(&dag1_with_cys, spaced_atoms.clone(), None);
    let surf_ctx = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&full_p3d),
        pvault_core::types::PolypeptideSlice::cropped(&cropped_689),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let surf = surf_ctx.surface_audit.expect("projected 3D surface");
    assert!(
        surf.exposed_free_cysteines
            .iter()
            .any(|c| c.residue_1based.get() == 10),
        "Full-length atom pos 39 must project to construct pos 10: {:?}",
        surf.exposed_free_cysteines
    );
    let crop_dto =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::cropped(&cropped_689));
    let no_clade_variants = synthesize_variant_panel_from_components(
        "DAG1_30_718",
        &cropped_689,
        &crop_dto,
        Some(&surf),
        None,
    );
    assert!(
        !no_clade_variants
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed"),
        "Orphan construct without clade mutability evidence must omit cys_scrubbed"
    );

    let (clade, aligned_cols) = make_unconserved_cys_clade(&cropped_689);
    let variants = synthesize_variant_panel_with_context(&VariantSynthesisContext {
        header: "DAG1_30_718",
        raw_residues: &cropped_689,
        raw_termini: pvault_core::types::PolypeptideSlice::cropped(&cropped_689).termini(),
        soluble_core_crop: &crop_dto,
        surface_audit: Some(&surf),
        construct_rescue: None,
        clade_profile: Some(&clade),
        aligned_query_cols: Some(&aligned_cols),
        quaternary_interface_mask: &[],
        include_mutagenic_rescue: true,
    });
    let cys_var = variants
        .iter()
        .find(|v| v.variant_id == "cys_scrubbed")
        .expect("cys_scrubbed variant");
    assert_eq!(cys_var.sequence.len(), 689);
    assert_eq!(cys_var.sequence.as_bytes()[9], b'S');

    // 500 / 895 = 55.9% coverage: passes >= 50% surface floor while staying below 90% pI_3D floor.
    let partial_seq = dag1_with_cys[29..529].to_vec();
    let partial_atoms = spaced_atoms[29..529].to_vec();
    let partial_span = CanonicalSpan0::from_raw(29, 500);
    let partial_p3d = build_synthetic_precomputed_3d(&partial_seq, partial_atoms, partial_span);
    let partial_surf = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&partial_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&dag1_with_cys),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .expect("partial 3D surface");
    assert_eq!(partial_surf.isoelectric_point_3d, None);
}

#[test]
fn wave2_zero_perturbation_pi_3d_matches_1d_across_intents_and_partial_90pct() {
    let make_spaced = |n: usize| -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
        (0..n)
            .map(|idx| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "test index <= 128 fits exactly in f32"
                )]
                let x = (idx as f32) * 20.0;
                pvault_3d::nerf::BackboneResidueAtoms {
                    n: [x - 1.0, 0.0, 0.0],
                    ca: [x, 0.0, 0.0],
                    c: [x + 1.0, 0.0, 0.0],
                    o: [x + 1.5, 1.0, 0.0],
                    cb: [x, 1.5, 0.0],
                }
            })
            .collect()
    };
    let core_str = "GSHWPKAVAGKGAHGAYGKGHAYGVAGKGAHGAYGKA";
    // 1. Cytosolic + His6-TEV tag
    let his_tev: Vec<Residue> = format!("MHHHHHHSSGVDLGTENLYFQS{core_str}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let p3d_his = build_synthetic_precomputed_3d(&his_tev, make_spaced(his_tev.len()), None);
    let pi3d_his = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_his),
        pvault_core::types::PolypeptideSlice::full_length(&his_tev),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .and_then(|s| s.isoelectric_point_3d);
    let (_, buf_his, _, _) = evaluate_mature_buffer_and_boundary_caps(
        &his_tev,
        ConstructCompartmentIntent::Cytosolic,
        pi3d_his,
    );
    assert_eq!(buf_his.isoelectric_point_3d, Some(buf_his.active_pi));

    // 2 & 3. Secreted and Membrane with cleavable 29-aa SP
    let sp_seq: Vec<Residue> = format!("MRMSVGLSLLLPLSGRTFLLLLSVVMAQS{core_str}")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let p3d_sp = build_synthetic_precomputed_3d(&sp_seq, make_spaced(sp_seq.len()), None);
    for intent in [
        ConstructCompartmentIntent::Secreted,
        ConstructCompartmentIntent::Membrane,
    ] {
        let pi3d = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
            Some(&p3d_sp),
            pvault_core::types::PolypeptideSlice::full_length(&sp_seq),
            intent,
            &[],
        )
        .surface_audit
        .and_then(|s| s.isoelectric_point_3d);
        let (_, buf, _, _) = evaluate_mature_buffer_and_boundary_caps(&sp_seq, intent, pi3d);
        assert_eq!(buf.isoelectric_point_3d, Some(buf.active_pi));
    }

    // 4. 90% modeled .p3d template (36/40 mature residues modeled + 4 charged unmodeled tail residues)
    let full_40: Vec<Residue> = format!("{core_str}DED")
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert_eq!(full_40.len(), 40);
    let modeled_36 = full_40[..36].to_vec();
    let span_36 = CanonicalSpan0::from_raw(0, 36);
    let p3d_90 = build_synthetic_precomputed_3d(&modeled_36, make_spaced(36), span_36);
    let pi3d_90 = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&p3d_90),
        pvault_core::types::PolypeptideSlice::full_length(&full_40),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    )
    .surface_audit
    .and_then(|s| s.isoelectric_point_3d);
    let (_, buf_90, _, _) = evaluate_mature_buffer_and_boundary_caps(
        &full_40,
        ConstructCompartmentIntent::Cytosolic,
        pi3d_90,
    );
    assert_eq!(buf_90.isoelectric_point_3d, Some(buf_90.active_pi));
}

#[test]
fn wave2_oligomer_interface_wording_and_offending_span_cases() {
    // Case A: Non-coiled-coil construct with 3 real inter-chain 3D contacts at excised residues 791..=795
    // plus 4 TM-region contacts at 755..=758 (which must be exempted under Cytosolic intent!)
    let mut dag1 = dag1_human_residues();
    let mut dto_3d_contact = build_test_dag1_chain_dto(&dag1);
    let mut mask_3d_only = vec![false; dag1.len()];
    mask_3d_only[754] = true; // TM pos 755 (exempt)
    mask_3d_only[755] = true; // TM pos 756 (exempt)
    mask_3d_only[756] = true; // TM pos 757 (exempt)
    mask_3d_only[757] = true; // TM pos 758 (exempt)
    mask_3d_only[790] = true; // excised C-tail pos 791
    mask_3d_only[792] = true; // excised C-tail pos 793
    mask_3d_only[794] = true; // excised C-tail pos 795
    let diags_3d = build_test_chain_diagnostics(
        &dto_3d_contact,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &mask_3d_only,
    );
    let olig_3d = diags_3d
        .iter()
        .find(|d| d.code == "CROP_DISRUPTS_OLIGOMER_INTERFACE")
        .expect("real non-TM 3D contact in excised tail triggers warning");
    assert_eq!(olig_3d.span, Some(cspan(791, 795)));
    assert!(
        olig_3d
            .message
            .contains("removes 3 protected inter-chain oligomerization interface residues")
    );
    assert!(!olig_3d.message.contains("coiled-coil heptad core"));

    // Case B: Canonical GCN4 coiled-coil in excised region cites "coiled-coil heptad core"
    let gcn4_tail: Vec<Residue> =
        "MKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNYHLENEVARLKKLVGER"
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
    dag1.splice(820..884, gcn4_tail);
    let dag1_poly = pvault_core::types::PolypeptideSlice::full_length(&dag1);
    dto_3d_contact.coiled_coils = BiophysicsSummaryDto::from_polypeptide(dag1_poly).coiled_coils;
    dto_3d_contact.soluble_core_crop = compute_soluble_core_crop(dag1_poly);
    dto_3d_contact.soluble_core_crop.recommended_span = Some(cspan(30, 718));
    dto_3d_contact.soluble_core_crop.crop_applied = true;
    let mut gcn4_mask = vec![false; dag1.len()];
    dto_3d_contact
        .soluble_core_crop
        .mark_canonical_coiled_coil_heptad_mask(&dag1, &mut gcn4_mask);
    let diags_cc = build_test_chain_diagnostics(
        &dto_3d_contact,
        ConstructCompartmentIntent::Cytosolic,
        true,
        &[],
        &gcn4_mask,
    );
    let olig_cc = diags_cc
        .iter()
        .find(|d| d.code == "CROP_DISRUPTS_OLIGOMER_INTERFACE")
        .expect("excised GCN4 coiled coil triggers warning");
    assert!(olig_cc.message.contains("coiled-coil heptad core"));
    let sp = olig_cc.span.expect("offending span");
    assert!(
        sp.start_1based() >= 805 && sp.end_1based() <= 895 && sp != cspan(30, 718),
        "unexpected excised GCN4 span: {sp:?}"
    );
}

#[test]
fn wave2_partial_p3d_chain_local_span_full_construct_rescue_parity() {
    let fx = build_partial_domain_rescue_fixture();
    let surf_full = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&fx.dag1),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let priors_full = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &fx.partial_seq,
        construct_residues: &fx.dag1,
        clade_profile: &fx.full_clade,
        hoisted: &fx.full_hoisted,
        resolved_3d: &fx.partial_p3d.resolved_3d,
        projection: surf_full.projection.as_ref(),
        quaternary_interface_mask: None,
        construct_topology_exclude_mask: Some(&surf_full.construct_topo_mask),
        atom_topology_exclude_mask: Some(&surf_full.atom_topo_mask),
        metal_coordinated_construct_positions: surf_full
            .surface_audit
            .as_ref()
            .map(|s| s.metal_coordinated_residues.as_slice()),
        intent: ConstructCompartmentIntent::Cytosolic,
    });
    for (atom_idx, prior) in priors_full.iter().enumerate() {
        assert_eq!(
            prior.construct_pos.map(|p| usize::from(p.get())),
            Some(30 + atom_idx)
        );
        assert_eq!(prior.wt_residue, fx.dag1[29 + atom_idx]);
    }
    let pross_full = pvault_3d::propose_pross_surface_rescue(
        surf_full.cached_active_hse.as_deref().expect("cached hse"),
        &priors_full,
    );
    assert!(!pross_full.is_empty());
    for m in &pross_full {
        assert!((30..=529).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            fx.dag1[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
    let rescue_orphan = evaluate_standalone_3d_rescue_without_cluster(
        &fx.dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(&fx.partial_p3d),
        &surf_full,
        &[],
    );
    for p in &rescue_orphan.serp_patches {
        assert!(
            (30..=529).contains(&p.span.start_1based())
                && (30..=529).contains(&p.span.end_1based())
        );
    }
    for m in &rescue_orphan.pross_rescue_mutations {
        assert!((30..=529).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            fx.dag1[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
}

#[test]
fn wave2_partial_p3d_chain_local_span_cropped_construct_rescue_parity() {
    let fx = build_partial_domain_rescue_fixture();
    let cropped_689 = fx.dag1[29..718].to_vec();
    let surf_crop = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        pvault_core::types::PolypeptideSlice::cropped(&cropped_689),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let priors_crop = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &fx.partial_seq,
        construct_residues: &cropped_689,
        clade_profile: &fx.full_clade,
        hoisted: &fx.full_hoisted,
        resolved_3d: &fx.partial_p3d.resolved_3d,
        projection: surf_crop.projection.as_ref(),
        quaternary_interface_mask: None,
        construct_topology_exclude_mask: Some(&surf_crop.construct_topo_mask),
        atom_topology_exclude_mask: Some(&surf_crop.atom_topo_mask),
        metal_coordinated_construct_positions: surf_crop
            .surface_audit
            .as_ref()
            .map(|s| s.metal_coordinated_residues.as_slice()),
        intent: ConstructCompartmentIntent::Cytosolic,
    });
    for (atom_idx, prior) in priors_crop.iter().enumerate().take(391).skip(2) {
        assert_eq!(
            prior.construct_pos.map(|p| usize::from(p.get())),
            Some(1 + atom_idx)
        );
        assert_eq!(prior.wt_residue, cropped_689[atom_idx]);
    }
    let pross_crop = pvault_3d::propose_pross_surface_rescue(
        surf_crop.cached_active_hse.as_deref().expect("cached hse"),
        &priors_crop,
    );
    assert!(!pross_crop.is_empty());
    for m in &pross_crop {
        assert!((1..=500).contains(&m.position_1based.get()));
        assert_eq!(
            m.wt_aa,
            cropped_689[usize::from(m.position_1based.get()) - 1].to_char()
        );
    }
}

#[test]
fn rm120_experimental_crystal_serp_mobility_parity_between_audit_and_overview() {
    let mut fx = build_partial_domain_rescue_fixture();
    for (off, aa) in [Residue::K, Residue::E, Residue::Q, Residue::K]
        .into_iter()
        .enumerate()
    {
        fx.partial_seq[12 + off] = aa;
        fx.dag1[29 + 12 + off] = aa;
        fx.full_hoisted.centroid_residues[29 + 12 + off] = aa;
    }
    let pi = std::f32::consts::PI;
    let mut angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); fx.partial_seq.len()];
    for ang in &mut angles[10..20] {
        *ang = (1.1, 0.4, pi);
    }
    let loop_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&fx.partial_seq, &angles);
    fx.partial_p3d = build_synthetic_precomputed_3d(
        &fx.partial_seq,
        loop_atoms,
        CanonicalSpan0::from_raw(0, 500),
    );
    fx.partial_p3d.rep_residues.clone_from(&fx.dag1);
    fx.partial_p3d.resolved_3d.structure_source = Some(pvault_core::types::StructureSource::WwPdb);
    fx.partial_p3d.resolved_3d.mean_plddt = None;
    fx.partial_p3d.resolved_3d.mean_b_factor = Some(22.5);
    fx.partial_p3d.resolved_3d.resolution_angstroms = Some(1.85);
    let len = fx.partial_seq.len();
    let mut quality_q = vec![36u8; len];
    for q in &mut quality_q[10..20] {
        *q = 110;
    }
    fx.partial_p3d.resolved_3d.ensemble.state0.quality_q = quality_q;

    let dag1_slice = pvault_core::types::PolypeptideSlice::full_length(&fx.dag1);
    let surf_cached = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        dag1_slice,
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let z_vec = pvault_3d::compute_experimental_bfactor_z_scores(
        &fx.partial_p3d.resolved_3d.ensemble.state0.quality_q,
        len,
    );
    assert!(
        z_vec.iter().any(|&z| z > 1.5),
        "Experimental crystal loop must carry positive Carugo-Argos B'-factor z-score"
    );
    let orphan_audit = evaluate_standalone_3d_rescue_without_cluster(
        &fx.dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(&fx.partial_p3d),
        &surf_cached,
        &[],
    );
    assert!(!orphan_audit.serp_patches.is_empty());

    let via_cached = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::evaluate_construct_rescue_report_with_3d(
        dag1_slice,
        &fx.full_clade,
        &fx.full_hoisted,
        &RescueEval3dContext {
            precomputed_3d: Some(&fx.partial_p3d),
            cached_active_hse: surf_cached.cached_active_hse.as_deref(),
            projection: surf_cached.projection.as_ref(),
            quaternary_interface_mask: None,
            construct_topology_exclude_mask: Some(&surf_cached.construct_topo_mask),
            atom_topology_exclude_mask: Some(&surf_cached.atom_topo_mask),
            metal_coordinated_construct_positions: None,
            intent: ConstructCompartmentIntent::Cytosolic,
        },
        (8, 8),
    );
    let via_uncached = crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::evaluate_construct_rescue_report_with_3d(
        dag1_slice,
        &fx.full_clade,
        &fx.full_hoisted,
        &RescueEval3dContext {
            precomputed_3d: Some(&fx.partial_p3d),
            cached_active_hse: None,
            projection: None,
            quaternary_interface_mask: None,
            construct_topology_exclude_mask: None,
            atom_topology_exclude_mask: None,
            metal_coordinated_construct_positions: None,
            intent: ConstructCompartmentIntent::Cytosolic,
        },
        (8, 8),
    );
    assert_eq!(via_cached.serp_patches, via_uncached.serp_patches);
    assert_eq!(
        via_cached.pross_rescue_mutations,
        via_uncached.pross_rescue_mutations
    );
}

#[test]
fn wave5_globular_tm_refutation_preserves_full_3d_surface() {
    let seq: Vec<Residue> = concat!(
        "MKWQEYHNRDFTPKLSQACVGIMNPWYFHDERKSTQACVGIMNPWYFHDERK",
        "GAVAGAAVGAAVGAAVGAA",
        "MKWQEYHNRDFTPKLSQACVGIMNP"
    )
    .bytes()
    .filter_map(Residue::from_ascii)
    .collect();
    assert_eq!(seq.len(), 96);
    let raw_crop =
        compute_soluble_core_crop(pvault_core::types::PolypeptideSlice::full_length(&seq));
    assert!(
        raw_crop.has_any_transmembrane_span() && raw_crop.crop_applied,
        "Raw 1D crop must trigger false-positive internal TM crop before 3D burial refutation: {raw_crop:?}"
    );

    let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..seq.len())
        .map(|idx| {
            #[expect(clippy::cast_precision_loss, reason = "test idx < 96")]
            let x = ((idx % 4) as f32) * 4.2;
            #[expect(clippy::cast_precision_loss, reason = "test idx < 96")]
            let y = (((idx / 4) % 4) as f32) * 4.2;
            #[expect(clippy::cast_precision_loss, reason = "test idx < 96")]
            let z = ((idx / 16) as f32) * 4.2;
            pvault_3d::nerf::BackboneResidueAtoms {
                n: [x - 1.1, y, z],
                ca: [x, y, z],
                c: [x + 1.1, y, z],
                o: [x + 1.6, y + 0.9, z],
                cb: [x, y + 1.5, z],
            }
        })
        .collect();
    let p3d = build_synthetic_precomputed_3d(&seq, atoms, None);
    let seq_slice = pvault_core::types::PolypeptideSlice::full_length(&seq);
    let spine_core =
        crate::surface_and_rescue::PrecomputedChainSpineCore::build(seq_slice, Some(&p3d));
    assert!(
        spine_core.tm_refuted && !spine_core.soluble_core_crop.has_any_transmembrane_span(),
        "Globular 3D core burial must refute single internal 1D TM span inside spine_core: {:?}",
        spine_core.soluble_core_crop
    );
    let surf_ctx =
        crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts_with_spine(
            Some(&p3d),
            seq_slice,
            ConstructCompartmentIntent::Cytosolic,
            &spine_core,
            &[],
        );
    assert!(
        surf_ctx.construct_topo_mask.iter().all(|&b| !b),
        "Refuted globular TM span must NOT half-mask 3D surface topology_exclude_mask"
    );
}

fn build_idr_refutation_pvault(
    tmp: &tempfile::TempDir,
    tm_ecto: &str,
) -> std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>
{
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Cah2Rigid\n#=GF AC PF00194.1\nsp|P00918|CAH2_HUMAN {tm_ecto}\n//\n",
    );
    let pv_path = tmp.path().join("idr_refute.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("parse");
    vw.finish(&pv_path).expect("finish pvault");
    Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("reader"))
}

fn build_single_cah2_p3d(
    p3d_path: &std::path::Path,
    residues: &[Residue],
    atoms: &[pvault_3d::nerf::BackboneResidueAtoms],
    frame: pvault_3d::nerf::AnchoredTorsionFrame,
    col0_q: u8,
    col1_q: u8,
) -> std::sync::Arc<
    pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
> {
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::sync::Arc;

    let mut pw = StructureVaultWriter::new();
    pw.add_chain(P3dChainInput {
        accession: "AF-P00918-F1".to_owned(),
        secondary_accession: Some("CAH2_HUMAN".to_owned()),
        description: "CAH2 model".to_owned(),
        tax_id: TaxId::new(9606),
        residues: residues.to_vec(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col1_q,
        states_3di: extract_3di_sequence(atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add chain");
    pw.finish(p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(p3d_path).expect("mmap"))
            .expect("open p3d"),
    )
}

#[test]
fn test_3d_modeled_idr_refutation_cah2_membrane_cluster_parity_and_disordered_slim_control() {
    use crate::{Cluster3dConstructEvalRequest, ConstructAuditQuery};
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use std::f32::consts::PI;
    use std::sync::Arc;

    let tm_ecto = concat!(
        "MVILLLLLLLLLLLLLLLLLV",
        "GGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSSGGGGSSSSAAGGSSSS",
        "ACDEFGHIKLMNPQRSTVWY"
    );
    let residues: Vec<Residue> = tm_ecto.bytes().filter_map(Residue::from_ascii).collect();
    let bio_1d = BiophysicsSummaryDto::from_polypeptide(
        pvault_core::types::PolypeptideSlice::full_length(&residues),
    );
    assert!(bio_1d.longest_idr >= 50);

    let tmp = tempfile::tempdir().expect("tempdir");
    let pv_reader = build_idr_refutation_pvault(&tmp, tm_ecto);

    let helix_angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); residues.len()];
    let rigid_atoms = synthesize_ideal_backbone(&residues, &helix_angles);
    let mut rigid_frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &rigid_atoms, None).expect("frame");
    rigid_frame.quality_q = vec![97u8; residues.len()];
    let p3d_rigid = build_single_cah2_p3d(
        &tmp.path().join("rigid.p3d"),
        &residues,
        &rigid_atoms,
        rigid_frame,
        97,
        95,
    );
    let svc_rigid = VaultService::new(Arc::clone(&pv_reader)).with_structure_vault(p3d_rigid);

    for intent in [
        ConstructCompartmentIntent::Cytosolic,
        ConstructCompartmentIntent::Membrane,
    ] {
        let mut q = ConstructAuditQuery::new(tm_ecto);
        q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
            ClusterId::new(0).unwrap(),
        ));
        q.intent = intent;
        let rep = svc_rigid.audit_construct(&q).expect("rigid audit");
        assert_eq!(rep.chains[0].longest_idr, 0);
        assert!(
            !rep.diagnostics
                .iter()
                .any(|d| d.code == "LONG_DISORDERED_SEGMENT")
        );
        let cluster_eval =
            svc_rigid.evaluate_cluster_3d_surface_and_rescue(&Cluster3dConstructEvalRequest {
                cluster_id: ClusterId::new(0).unwrap(),
                construct_residues: &residues,
                intent,
                rescue_spec: None,
            });
        assert!(
            !cluster_eval
                .soluble_core_crop
                .topology_spans
                .iter()
                .any(|s| s.kind == pvault_core::TopologySpanKind::LowComplexityIdr)
        );
    }

    let mut dis_angles = helix_angles;
    for slot in &mut dis_angles[21..85] {
        *slot = (-120.0 * PI / 180.0, 140.0 * PI / 180.0, PI);
    }
    let dis_atoms = synthesize_ideal_backbone(&residues, &dis_angles);
    let mut dis_q = vec![92u8; residues.len()];
    dis_q[21..85].fill(38);
    let mut dis_frame =
        AnchoredTorsionFrame::from_cartesian(&residues, &dis_atoms, None).expect("dis frame");
    dis_frame.quality_q = dis_q;
    let p3d_dis = build_single_cah2_p3d(
        &tmp.path().join("disordered.p3d"),
        &residues,
        &dis_atoms,
        dis_frame,
        60,
        38,
    );
    let svc_dis = VaultService::new(pv_reader).with_structure_vault(p3d_dis);
    let mut q_dis = ConstructAuditQuery::new(tm_ecto);
    q_dis.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
        ClusterId::new(0).unwrap(),
    ));
    q_dis.intent = ConstructCompartmentIntent::Membrane;
    let rep_dis = svc_dis.audit_construct(&q_dis).expect("disordered audit");
    assert!(rep_dis.chains[0].longest_idr >= 45);
    assert!(
        rep_dis
            .diagnostics
            .iter()
            .any(|d| d.code == "LONG_DISORDERED_SEGMENT")
    );
}

fn build_domain_slice_centroid_test_vault(
    sp_mimic_dom: &str,
    anchored_motif_dom: &str,
) -> (
    tempfile::TempDir,
    std::sync::Arc<pvault_storage::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>>,
) {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID SpMimicDom\n",
            "#=GF AC PF90001.1\n",
            "P00533.2/201-250 {sp_mimic_dom}\n",
            "//\n",
            "# STOCKHOLM 1.0\n",
            "#=GF ID AnchoredMotifDom\n",
            "#=GF AC PF90002.1\n",
            "P00534.1/101-150 {anchored_motif_dom}\n",
            "//\n",
        ),
        sp_mimic_dom = sp_mimic_dom,
        anchored_motif_dom = anchored_motif_dom,
    );
    let tmp = tempfile::tempdir().expect("tempdir");
    let pv_path = tmp.path().join("pfam_dom_slice.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("parse sto");
    vw.finish(&pv_path).expect("finish pvault");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    (tmp, reader)
}

#[test]
fn test_domain_slice_centroid_audit_suppresses_false_signal_peptide_and_n_anchored_motifs() {
    use crate::{Cluster3dConstructEvalRequest, ConstructAuditQuery};
    use pvault_core::types::SequenceTermini;
    use std::sync::Arc;

    let sp_mimic_dom = "MKKLLLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNN";
    let anchored_motif_dom = "QGAEDDDDDKKKKKEEEEERRRRRQQQQQNNNNNACDEFGHIKLMNPSTK";
    let (_tmp, reader) = build_domain_slice_centroid_test_vault(sp_mimic_dom, anchored_motif_dom);

    assert_eq!(
        reader.cluster_centroid_termini(ClusterId::ZERO),
        SequenceTermini::NONE
    );
    assert_eq!(
        reader.cluster_centroid_termini(ClusterId::new(1).unwrap()),
        SequenceTermini::NONE
    );

    let svc = VaultService::new(Arc::clone(&reader));

    let mut q_dom0 = ConstructAuditQuery::new("");
    q_dom0.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    q_dom0.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_dom0 = svc.audit_construct(&q_dom0).expect("audit domain 0");
    let c0 = &rep_dom0.chains[0];
    assert!(!c0.has_signal_peptide);
    assert_eq!(c0.signal_peptide_cleavage_pos, None);
    assert_eq!(c0.soluble_core_crop.signal_peptide_cleavage_pos, None);
    assert!(
        !rep_dom0.diagnostics.iter().any(|d| {
            d.code == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"
                || d.message.contains("uncleaved hydrophobic signal peptide")
        }),
        "DomainSlice centroid must not fire false N-terminal signal-peptide alerts: {:?}",
        rep_dom0.diagnostics
    );

    let sp_res: Vec<Residue> = sp_mimic_dom
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let cluster_eval = svc.evaluate_cluster_3d_surface_and_rescue(&Cluster3dConstructEvalRequest {
        cluster_id: ClusterId::ZERO,
        construct_residues: &sp_res,
        intent: ConstructCompartmentIntent::Cytosolic,
        rescue_spec: None,
    });
    assert_eq!(
        cluster_eval.soluble_core_crop.signal_peptide_cleavage_pos,
        None
    );

    let rep_raw0 = svc
        .audit_construct(&ConstructAuditQuery::new(sp_mimic_dom))
        .expect("audit raw FASTA");
    assert!(rep_raw0.chains[0].has_signal_peptide);
    assert_eq!(
        rep_raw0.chains[0].signal_peptide_cleavage_pos,
        Some(cpos(20))
    );

    let mut q_dom1 = ConstructAuditQuery::new("");
    q_dom1.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
        ClusterId::new(1).unwrap(),
    ));
    q_dom1.intent = ConstructCompartmentIntent::Secreted;
    let rep_dom1 = svc.audit_construct(&q_dom1).expect("audit domain 1");
    assert!(
        !rep_dom1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@n_term_pyro_gln") || m.starts_with("@c_term_lys_clipping")),
        "DomainSlice centroid must not match N/C-anchored motifs: {:?}",
        rep_dom1.chains[0].liability_motifs
    );

    let mut q_raw1 = ConstructAuditQuery::new(anchored_motif_dom);
    q_raw1.intent = ConstructCompartmentIntent::Secreted;
    let rep_raw1 = svc.audit_construct(&q_raw1).expect("audit raw 1");
    assert!(
        rep_raw1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@n_term_pyro_gln"))
    );
    assert!(
        rep_raw1.chains[0]
            .liability_motifs
            .iter()
            .any(|m| m.starts_with("@c_term_lys_clipping"))
    );
}

fn build_rca1a_102_chain_p3d(
    p3d_path: &std::path::Path,
    wt_res: &[Residue],
) -> std::sync::Arc<
    pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };
    use std::f32::consts::PI;
    use std::sync::Arc;

    let mut pw = StructureVaultWriter::new();
    let wt_angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); wt_res.len()];
    let wt_atoms = synthesize_ideal_backbone(wt_res, &wt_angles);
    let mut wt_frame =
        AnchoredTorsionFrame::from_cartesian(wt_res, &wt_atoms, None).expect("wt frame");
    wt_frame.quality_q = vec![95u8; wt_res.len()];
    pw.add_chain(P3dChainInput {
        accession: "AF-P01116-F1".to_owned(),
        secondary_accession: Some("RASK_HUMAN".to_owned()),
        description: "KRAS WT".to_owned(),
        tax_id: TaxId::new(9606),
        residues: wt_res.to_vec(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(wt_res.len()).unwrap()).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 95,
        col1_worst_quality_q: 92,
        states_3di: extract_3di_sequence(&wt_atoms),
        state0_frame: wt_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add chain 0");

    let filler_res: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let filler_angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); filler_res.len()];
    let filler_atoms = synthesize_ideal_backbone(&filler_res, &filler_angles);
    let filler_frame =
        AnchoredTorsionFrame::from_cartesian(&filler_res, &filler_atoms, None).expect("filler");
    let filler_3di = extract_3di_sequence(&filler_atoms);
    for idx in 1..=100u32 {
        pw.add_chain(P3dChainInput {
            accession: format!("FILLER_{idx:03}"),
            secondary_accession: None,
            description: "Filler".to_owned(),
            tax_id: TaxId::new(9606),
            residues: filler_res.clone(),
            span: CanonicalSpan0::from_raw(0, u16::try_from(filler_res.len()).unwrap()).unwrap(),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 80,
            col1_worst_quality_q: 75,
            states_3di: filler_3di.clone(),
            state0_frame: filler_frame.clone(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add filler");
    }

    let bad101_res: Vec<Residue> = "GGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGGSSSSGGGG"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let bad101_angles = vec![(-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI); bad101_res.len()];
    let bad101_atoms = synthesize_ideal_backbone(&bad101_res, &bad101_angles);
    let mut bad101_frame =
        AnchoredTorsionFrame::from_cartesian(&bad101_res, &bad101_atoms, None).expect("bad101");
    bad101_frame.quality_q = vec![30u8; bad101_res.len()];
    pw.add_chain(P3dChainInput {
        accession: "UNRELATED_101".to_owned(),
        secondary_accession: None,
        description: "Unrelated chain at ChainId(101)".to_owned(),
        tax_id: TaxId::new(9606),
        residues: bad101_res.clone(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(bad101_res.len()).unwrap()).unwrap(),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 30,
        col1_worst_quality_q: 25,
        states_3di: extract_3di_sequence(&bad101_atoms),
        state0_frame: bad101_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add chain 101");
    pw.finish(p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(p3d_path).expect("mmap p3d"))
            .expect("open p3d"),
    )
}

#[test]
fn rca1a_raw_numeric_header_101_and_homology_guard() {
    use crate::ConstructAuditQuery;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::sync::Arc;

    let wt_str = concat!(
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG",
        "QEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDL"
    );
    let mut mut_bytes = wt_str.as_bytes().to_vec();
    mut_bytes[11] = b'D';
    let mut_str = String::from_utf8(mut_bytes).expect("utf8");
    let wt_res: Vec<Residue> = wt_str.bytes().filter_map(Residue::from_ascii).collect();

    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID RasFamily\n#=GF AC PF00071.1\nsp|P01116|RASK_HUMAN {wt_str}\n//\n"
    );
    let pv_path = tmp.path().join("ras_rca1a.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("parse");
    vw.finish(&pv_path).expect("finish pvault");
    let pv_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    let p3d_reader = build_rca1a_102_chain_p3d(&tmp.path().join("ras_rca1a.p3d"), &wt_res);

    let svc = VaultService::new(pv_reader).with_structure_vault(p3d_reader);
    let ctrl_fasta = format!(">RASK_HUMAN\n{mut_str}");
    let mut q_ctrl = ConstructAuditQuery::new(&ctrl_fasta);
    q_ctrl.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    let rep_ctrl = svc.audit_construct(&q_ctrl).expect("control audit");
    let ctrl_surf = rep_ctrl.chains[0]
        .surface_audit
        .as_ref()
        .expect("control must have 3D surface");

    for (label, fasta) in [
        ("raw_header_101", mut_str.clone()),
        ("chain_101_header", format!(">chain_101\n{mut_str}")),
        ("unrelated_acc_header", format!(">UNRELATED_101\n{mut_str}")),
    ] {
        let mut q = ConstructAuditQuery::new(&fasta);
        q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
        let rep = svc.audit_construct(&q).expect("audit");
        let surf = rep.chains[0]
            .surface_audit
            .as_ref()
            .unwrap_or_else(|| panic!("{label} must resolve homologous cluster 3D template"));
        assert_eq!(surf.isoelectric_point_3d, ctrl_surf.isoelectric_point_3d);
        assert_eq!(rep.chains[0].longest_idr, 0);
        assert!(
            !rep.diagnostics
                .iter()
                .any(|d| d.code == "SURFACE_3D_SKIPPED")
        );
    }
}

#[test]
fn rca1a_surface_3d_coverage_floor_and_rescue_abstention() {
    use crate::ConstructAuditQuery;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_core::types::CanonicalSpan0;
    use pvault_storage::backend::LocalMmapStorage;
    use std::f32::consts::PI;

    let dag1 = dag1_human_residues();
    let short_partial = dag1[29..422].to_vec();
    let short_angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); short_partial.len()];
    let short_atoms = synthesize_ideal_backbone(&short_partial, &short_angles);
    let partial_p3d = build_synthetic_precomputed_3d(
        &short_partial,
        short_atoms,
        CanonicalSpan0::from_raw(29, 393),
    );
    let low_cov_ctx = crate::AuditSvc::<LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
        Some(&partial_p3d),
        pvault_core::types::PolypeptideSlice::full_length(&dag1),
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    assert!(low_cov_ctx.surface_audit.is_none());
    let mut low_cov_dto = build_test_dag1_chain_dto(&dag1);
    low_cov_dto.surface_audit = None;
    let low_cov_diags = build_test_chain_diagnostics(
        &low_cov_dto,
        ConstructCompartmentIntent::Cytosolic,
        false,
        &[],
        &[],
    );
    assert!(low_cov_diags.iter().any(|d| d.code == "SURFACE_3D_SKIPPED"));
    assert!(
        !low_cov_diags
            .iter()
            .any(|d| d.code == "SURFACE_3D_AND_CYS_PASS")
    );
    let low_cov_rescue = evaluate_standalone_3d_rescue_without_cluster(
        &dag1,
        ConstructCompartmentIntent::Cytosolic,
        Some(&partial_p3d),
        &low_cov_ctx,
        &[],
    );
    assert!(low_cov_rescue.serp_patches.is_empty());
    assert!(low_cov_rescue.pross_rescue_mutations.is_empty());

    let tmp = tempfile::tempdir().expect("tempdir");
    let tiny_str = "ACDEFGHIKLMNPQRSTVWYACDEF";
    let tiny_res: Vec<Residue> = tiny_str.bytes().filter_map(Residue::from_ascii).collect();
    let tiny_angles = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); tiny_res.len()];
    let tiny_atoms = synthesize_ideal_backbone(&tiny_res, &tiny_angles);
    let tiny_frame =
        AnchoredTorsionFrame::from_cartesian(&tiny_res, &tiny_atoms, None).expect("tiny frame");
    let tiny_p3d = build_single_cah2_p3d(
        &tmp.path().join("tiny.p3d"),
        &tiny_res,
        &tiny_atoms,
        tiny_frame,
        95,
        95,
    );
    let tiny_pv = build_idr_refutation_pvault(&tmp, tiny_str);
    let tiny_svc = VaultService::new(tiny_pv).with_structure_vault(tiny_p3d);
    let mut q_tiny = ConstructAuditQuery::new(tiny_str);
    q_tiny.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(ClusterId::ZERO));
    q_tiny.include_rescue = true;
    let rep_tiny = tiny_svc.audit_construct(&q_tiny).expect("tiny audit");
    assert!(rep_tiny.chains[0].surface_audit.is_none());
    assert!(
        rep_tiny
            .diagnostics
            .iter()
            .any(|d| d.code == "SURFACE_3D_SKIPPED")
    );
    assert!(
        !rep_tiny
            .diagnostics
            .iter()
            .any(|d| d.code == "SURFACE_3D_AND_CYS_PASS")
    );
    assert!(
        rep_tiny
            .diagnostics
            .iter()
            .any(|d| d.code == "PROSS_RESCUE_SKIPPED")
    );
}
