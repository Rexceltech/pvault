//! Unit tests for `pvault_core::biophysics::developability`.

use super::super::compute_soluble_core_crop;
use super::*;
use crate::types::{PolypeptideSlice, Residue};

use crate::test_helpers::parse_seq_lossy as parse_seq;

fn full(seq: &[Residue]) -> PolypeptideSlice<'_> {
    PolypeptideSlice::full_length(seq)
}

#[test]
fn test_cleavage_mature_profile_his_tev_and_pyroglutamate() {
    // Kapust et al. (2002): ENLYFQ|Q cleaves efficiently and exposes neo-N-terminal Gln (pyroglutamate risk)
    let seq = parse_seq("MHHHHHHSSGENLYFQQACDEFGHIKLMNPQRSTVWY");
    let prof =
        evaluate_cleavage_and_mature_profile(full(&seq), ConstructCompartmentIntent::Cytosolic);
    assert!(
        prof.detected_tags
            .iter()
            .any(|t| t.kind == super::super::TerminalTagKind::HisTag)
    );
    assert_eq!(prof.n_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(prof.c_protease_site, None);
    assert_eq!(prof.cleavage_pos.map(ConstructPos1::get), Some(16));
    assert_eq!(prof.mature_span.map(|s| s.start_1based()), Some(17));
    assert_eq!(prof.target_core_span.map(|s| s.start_1based()), Some(17));
    assert_eq!(prof.neo_n_terminus, 'Q');
    assert!(prof.nt_pyroglutamate_risk);

    // ENLYFQ|P (P1' = Pro) is sterically blocked and must NOT cleave
    let seq_pro = parse_seq("MHHHHHHSSGENLYFQPACDEFGHIKLMNPQRSTVWY");
    let prof_pro =
        evaluate_cleavage_and_mature_profile(full(&seq_pro), ConstructCompartmentIntent::Cytosolic);
    assert!(
        prof_pro
            .detected_tags
            .iter()
            .any(|t| t.kind == super::super::TerminalTagKind::HisTag)
    );
    assert!(!prof_pro.has_any_protease_site());
    assert_eq!(prof_pro.cleavage_pos, None);
    assert_eq!(prof_pro.blocked_protease_sites.len(), 1);
    assert_eq!(prof_pro.blocked_protease_sites[0].p1_prime, Residue::P);
    assert_eq!(prof_pro.mature_span.map(|s| s.start_1based()), Some(1));
    assert!(!prof_pro.nt_pyroglutamate_risk);

    // Canonical TEV P1' = Gly: M-HHHHHH-SSG-ENLYFQ|G-QACDEFGIKLMNPQRSTVWY
    let seq_tev = parse_seq("MHHHHHHSSGENLYFQGQACDEFGIKLMNPQRSTVWY");
    let prof_tev =
        evaluate_cleavage_and_mature_profile(full(&seq_tev), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(prof_tev.n_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(prof_tev.neo_n_terminus, 'G');
    assert_eq!(prof_tev.mature_span.map(|s| s.start_1based()), Some(17));
    assert_eq!(
        prof_tev.target_core_span.map(|s| s.start_1based()),
        Some(18)
    );
    assert!(prof_tev.mature_len < prof_tev.expressed_len);
    assert!(
        prof_tev.mature_mw_da.expect("mature mw") < prof_tev.expressed_mw_da.expect("expressed mw")
    );
    assert!(
        (prof_tev.mature_pi.expect("mature pi") - prof_tev.expressed_pi.expect("expressed pi"))
            .abs()
            > 0.05
    );
}

#[test]
fn test_isoelectric_buffer_crash_curve_monotonicity() {
    let seq = parse_seq("MGSNGGNHGSNSGKDGSPNGKRED");
    let buf = evaluate_isoelectric_buffer_audit(&seq).expect("canonical seq");
    assert!(buf.charge_mes_ph60 > buf.net_charge_ph74);
    assert!(buf.charge_epps_ph85 < buf.net_charge_ph74);
}

#[test]
fn test_coiled_coil_heptad_core_mask_and_inter_domain_linker_audit() {
    // Canonical 21-aa coiled-coil heptad repeat: I (a) E K L (d) E E K (3x)
    let cc_seq = parse_seq("IEKLEEKIEKLEEKIEKLEEK");
    let mut mask = vec![false; cc_seq.len()];
    mark_coiled_coil_heptad_core_mask(&cc_seq, &mut mask);
    assert!(mask[0], "Heptad a position (I1) must be masked");
    assert!(mask[3], "Heptad d position (L4) must be masked");
    assert!(!mask[1], "Heptad b position (E2) must not be masked");

    // Globular amphipathic helix (myoglobin-like) and monomeric SAH must NOT be false-masked
    let glob_seq =
        parse_seq("VLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASEDLKKHGVTVLTALGAILKK");
    let mut glob_mask = vec![false; glob_seq.len()];
    mark_coiled_coil_heptad_core_mask(&glob_seq, &mut glob_mask);
    assert!(
        !glob_mask.iter().any(|&b| b),
        "Globular myoglobin helices must not be false-masked by Lupas (1996) MTIDK"
    );

    // Multi-domain construct with a 10-aa synthetic GGGGS + Furin R-A-K-R-S linker strained over 36 A
    let linker_seq = parse_seq("ACDEFGHIKLGGGGSRAKRSACDEFGHIKL");
    let mut coords = vec![[0.0f32, 0.0, 0.0]; linker_seq.len()];
    // L = 10 linker residues spans L + 1 = 11 peptide bonds -> max trans-peptide contour = 41.80 A.
    for c in &mut coords[20..] {
        c[0] = 42.5;
    }
    let spans = [
        ConstructSpan1::from_raw_1based(1, 10).unwrap(),
        ConstructSpan1::from_raw_1based(21, 30).unwrap(),
    ];
    let linkers_sec = audit_inter_domain_linkers(
        &linker_seq,
        &spans,
        Some(&coords),
        ConstructCompartmentIntent::Secreted,
    );
    assert_eq!(linkers_sec.len(), 1);
    assert!(
        linkers_sec[0].protease_liability.is_some(),
        "Furin R-A-K-R-S in synthetic linker must warn under Secreted intent"
    );
    assert!(
        linkers_sec[0].is_geometrically_strained,
        "Synthetic linker with d_ee = 42.5 A > (10 + 1) * 3.80 A = 41.8 A must flag geometric strain"
    );
    assert!(linkers_sec[0].end_to_end_distance_a.unwrap_or(0.0) >= 42.4);

    let linkers_cyt = audit_inter_domain_linkers(
        &linker_seq,
        &spans,
        Some(&coords),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(linkers_cyt.len(), 1);
    assert!(
        linkers_cyt[0].protease_liability.is_none(),
        "Furin must NOT warn under Cytosolic intent"
    );

    // Natural inter-domain linker (even with large anchor distance or KR/RR/Furin) must NEVER flag strain or protease
    let nat_seq = parse_seq("ACDEFGHIKLTVSRAKRSAQACDEFGHIKL");
    let nat_linkers = audit_inter_domain_linkers(
        &nat_seq,
        &spans,
        Some(&coords),
        ConstructCompartmentIntent::Secreted,
    );
    assert_eq!(nat_linkers.len(), 1);
    assert_eq!(nat_linkers[0].linker_class, LinkerClass::NaturalInterdomain);
    assert!(
        !nat_linkers[0].is_geometrically_strained,
        "natural_interdomain linker must NEVER flag geometric strain"
    );
    assert!(
        nat_linkers[0].protease_liability.is_none(),
        "natural_interdomain linker must NEVER flag linker protease liability"
    );
}

#[test]
fn test_terminal_boundary_cap_hydrophobic_overhang() {
    // INV-CAP-RETIRE-1D-HYDRO-1: 1D 2-residue bulky-hydrophobic termini no longer emit false
    // TERMINAL_BOUNDARY_CAP defects, while C-terminal poly-Pro overhangs still fire and snap.
    let hydro_only = parse_seq("LLGSAKRDEQSTNGHIKLMNPQVV");
    let hydro_audit = evaluate_terminal_boundary_caps(
        full(&hydro_only),
        1,
        u16::try_from(hydro_only.len()).unwrap(),
    );
    assert!(!hydro_audit.hydrophobic_overhang);
    assert!(!hydro_audit.has_cap_defect());

    let poly_pro = parse_seq("MGSAKRDEQSTNGHIKLMNPQPPPPPP");
    let pro_len = u16::try_from(poly_pro.len()).unwrap();
    let pro_audit = evaluate_terminal_boundary_caps(full(&poly_pro), 1, pro_len);
    assert!(!pro_audit.cuts_structured_element);
    assert!(pro_audit.disordered_proline_overhang);
    assert!(pro_audit.has_cap_defect());
    let snapped = pro_audit.snapped_span.expect("snapped_span");
    assert_eq!(snapped.start_1based(), 1);
    assert!(snapped.end_1based() < pro_len);
}

#[test]
fn test_dag1_human_soluble_core_crop_top_idp25_and_3d_protected_deamidation() {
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
    let dag1 = parse_seq(DAG1_HUMAN);
    assert_eq!(dag1.len(), 895);

    // Column 15 .pvault SoA RawSeqBiophys longest_idr (SEG20) remains unchanged at 23 aa
    let raw_soa = crate::types::RawSeqBiophys::from_polypeptide(full(&dag1));
    assert_eq!(raw_soa.longest_idr, 23);

    // SolubleCoreCropDto partitions around the Hessa (2007) internal TM helix (754..776)
    // while abstaining on 1D IDR trimming (`28..=753`, de novo SP cleavage at VMA|QS pos 27)
    let crop = compute_soluble_core_crop(full(&dag1));
    assert_eq!(
        crop.signal_peptide_cleavage_pos.map(ConstructPos1::get),
        Some(27)
    );
    assert_eq!(
        crop.recommended_span,
        ConstructSpan1::from_raw_1based(28, 753)
    );
    assert!(!crop.contains_transmembrane_helix());
    assert!(
        crop.max_idr_span_len() >= 150,
        "TOP-IDP25 must detect the >=150 aa high-entropy mucin stalk IDR: got {}",
        crop.max_idr_span_len()
    );

    let (surf_mask, dipole_mask) = crop.build_surface_and_dipole_exclusion_masks(dag1.len());
    assert!(surf_mask[0] && surf_mask[26], "Signal peptide 1..27 masked");
    assert!(!surf_mask[27], "Mature ectodomain res 28 unmasked");
    assert!(
        surf_mask[757] && surf_mask[769],
        "TM helix Ile758 and Cys770 masked"
    );
    assert!(
        dipole_mask[776],
        "Stop-transfer basic anchor Lys777 masked in dipole_exclude_mask"
    );

    // Terminal boundary cap audit flags uncleaved SP (1..27) and C-terminal PPPYVPP proline overhang
    let cap = evaluate_terminal_boundary_caps(full(&dag1), 1, 895);
    assert!(cap.hydrophobic_overhang);
    assert!(!cap.cuts_structured_element);
    assert!(cap.disordered_proline_overhang);
    let cap_snapped = cap.snapped_span.expect("snapped_span");
    assert_eq!(cap_snapped.start_1based(), 28);
    assert!(cap_snapped.end_1based() < 895);
}

#[test]
fn test_wave2_canonical_coiled_coil_mask_and_tm_exempt() {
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
    let dag1 = parse_seq(DAG1_HUMAN);
    let bio = crate::biophysics::BiophysicsSummaryDto::from_polypeptide(full(&dag1));
    assert_eq!(bio.coiled_coils, 0);

    let crop = compute_soluble_core_crop(full(&dag1));
    let mut dag1_cc_mask = vec![false; dag1.len()];
    crop.mark_canonical_coiled_coil_heptad_mask(&dag1, &mut dag1_cc_mask);
    assert!(
        !dag1_cc_mask.iter().any(|&b| b),
        "coiled_coils == 0 must set zero 1D heptad mask bits (including cytosolic 776..796)"
    );
    assert!(!crop.has_excised_coiled_coil_span(dag1.len()));
    assert_eq!(
        crop.primary_tm_span(),
        ConstructSpan1::from_raw_1based(754, 776)
    );
    let idr_span = crop.longest_idr_span().expect("mucin stalk IDR span");
    assert_ne!(idr_span, ConstructSpan1::from_raw_1based(30, 718).unwrap());
    assert!(idr_span.start_1based() >= 295 && idr_span.end_1based() <= 530);

    // Soluble compartment masks exclude 1..=27 and 754..=895 (including Lys793, Ile799, Cys770)
    let (comp_surf, comp_dip) = crop.build_compartment_surface_and_dipole_masks(
        dag1.len(),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(comp_surf[0] && comp_surf[26] && !comp_surf[27] && !comp_surf[752]);
    assert!(comp_surf[753] && comp_surf[769] && comp_surf[792] && comp_surf[798] && comp_surf[894]);
    assert!(
        comp_dip[350],
        "Mucin stalk linker masked in dipole_exclude_mask"
    );

    // Soluble-intent TM +- 5 aa and SP exemption vs Membrane preservation
    assert!(crop.is_soluble_tm_or_leader_exempt(15, ConstructCompartmentIntent::Cytosolic));
    assert!(crop.is_soluble_tm_or_leader_exempt(776, ConstructCompartmentIntent::Cytosolic));
    assert!(!crop.is_soluble_tm_or_leader_exempt(776, ConstructCompartmentIntent::Membrane));

    // Canonical GCN4 leucine zipper coiled-coil positive preservation (>= 28 aa)
    let gcn4 = parse_seq("MKQLEDKVEELLSKNYHLENEVARLKKLVGERMKQLEDKVEELLSKNYHLENEVARLKKLVGER");
    let mut gcn4_crop = compute_soluble_core_crop(full(&gcn4));
    let mut gcn4_mask = vec![false; gcn4.len()];
    gcn4_crop.mark_canonical_coiled_coil_heptad_mask(&gcn4, &mut gcn4_mask);
    assert!(gcn4_mask.iter().filter(|&&b| b).count() >= 8);
    let gcn4_end = gcn4_crop.recommended_span.unwrap().end_1based();
    gcn4_crop.recommended_span = ConstructSpan1::from_raw_1based(20, gcn4_end);
    gcn4_crop.crop_applied = true;
    assert!(gcn4_crop.has_excised_coiled_coil_span(gcn4.len()));
}

#[test]
fn test_wave2_boundary_cap_retarget_unsnappable_and_membrane_sp_cleavage() {
    let seq = parse_seq("MGSAKRDEQSTNGHIKLMNPQPPPPPP");
    let seq_len_u16 = u16::try_from(seq.len()).unwrap();
    let mut cap = evaluate_terminal_boundary_caps(full(&seq), 1, seq_len_u16);
    assert!(cap.has_cap_defect());
    cap.retarget_snap_bounds(4, 18);
    assert_eq!(cap.snapped_span, ConstructSpan1::from_raw_1based(4, 18));
    assert!(
        cap.boundary_note
            .as_deref()
            .is_some_and(|n| n.contains("aa 4..=18")),
        "retarget_snap_bounds must synchronize boundary_note: {:?}",
        cap.boundary_note
    );
    assert!(cap.has_actionable_snap(1, seq_len_u16));

    // Unsnappable terminal overhang (all-proline 12-aa peptide at MIN_MATURE_CORE_LEN floor)
    let unsnappable = parse_seq("PPPPPPPPPPPP");
    let unsnap_len = u16::try_from(unsnappable.len()).unwrap();
    let unsnap_cap = evaluate_terminal_boundary_caps(full(&unsnappable), 1, unsnap_len);
    assert!(unsnap_cap.has_cap_defect());
    assert!(!unsnap_cap.has_actionable_snap(1, unsnap_len));
    let off = unsnap_cap
        .offending_span(1, unsnap_len)
        .expect("offending span on unsnappable peptide");
    assert!(usize::from(off.end_1based()) <= unsnappable.len());

    // Signal peptide cleavage occurs under both Secreted and Membrane intents
    let sp_protein = parse_seq(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEAVPTVVGIPDGTAVVGRSFR",
    );
    let sec_prof = evaluate_cleavage_and_mature_profile(
        full(&sp_protein),
        ConstructCompartmentIntent::Secreted,
    );
    let mem_prof = evaluate_cleavage_and_mature_profile(
        full(&sp_protein),
        ConstructCompartmentIntent::Membrane,
    );
    let cyt_prof = evaluate_cleavage_and_mature_profile(
        full(&sp_protein),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(sec_prof.mature_span.map(|s| s.start_1based()), Some(28));
    assert_eq!(mem_prof.mature_span.map(|s| s.start_1based()), Some(28));
    assert_eq!(cyt_prof.mature_span.map(|s| s.start_1based()), Some(1));

    // Cropped fragment lacking intact N-terminus must NOT run signal peptide cleavage!
    let cropped_sec_prof = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::cropped(&sp_protein),
        ConstructCompartmentIntent::Secreted,
    );
    assert_eq!(
        cropped_sec_prof.mature_span.map(|s| s.start_1based()),
        Some(1)
    );
    assert_eq!(cropped_sec_prof.cleavage_pos, None);
}

#[test]
fn test_wave5_tm_charged_guard_metalloclusters_and_complex_ph() {
    use crate::biophysics::{TopologySpanKind, compute_soluble_core_crop};

    // Uncropped Met1 full-length sequence ending in native hydrophobic dyad (-ALVV) passes cap check,
    // whereas an internal C-terminal crop cutting through a 4-residue structured run (`A,L,V,V`) flags
    // `cuts_structured_element`.
    let wt_full = parse_seq("MGSAKRDEQSTNGHIKLMNPQALVV");
    let wt_len = u16::try_from(wt_full.len()).unwrap();
    let wt_cap = evaluate_terminal_boundary_caps(full(&wt_full), 1, wt_len);
    assert!(
        !wt_cap.has_cap_defect(),
        "native Met1 full-length C-terminus must not false-warn"
    );
    let cropped_cap = evaluate_terminal_boundary_caps(full(&wt_full), 1, wt_len - 1);
    assert!(
        cropped_cap.cuts_structured_element && cropped_cap.has_cap_defect(),
        "interior structured-run C-terminal cut must warn"
    );

    // Buried Rossmann/lumenal beta-strands with >= 2 interior charged residues must not fire TM
    let nife_strand = parse_seq("MKGAAIFVYATCVPAMIGDDIVAVKQR");
    let nife_crop = compute_soluble_core_crop(full(&nife_strand));
    assert!(
        !nife_crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::TransmembraneHelix),
        "NifE buried DD Rossmann beta-strand must not fire TM"
    );
    let cis3_strand = parse_seq("MQSALPSIILKIDFFKYLILLVHGGVYK");
    let cis3_crop = compute_soluble_core_crop(full(&cis3_strand));
    assert!(
        !cis3_crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::TransmembraneHelix),
        "P47124 buried K,D,K lumenal strand must not fire TM"
    );
    // Genuine Type-II Golgi TM anchor retains TM span
    let mnn9_tm = parse_seq("MSLSLVNPWVNIFLPVLAIFLIYIIFFQRDQSLLK");
    let mnn9_crop = compute_soluble_core_crop(full(&mnn9_tm));
    assert!(
        mnn9_crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::TransmembraneHelix),
        "Genuine MNN9 Type-II TM helix must be retained"
    );

    // Radical-SAM CxxxCxxC and non-Pro 4Fe-4S CxxCxxCxxxC extract as structural metal clusters
    let nifb_seq = parse_seq("MAGVCNIQCNYCTGKLAACVGCAGCTGRCPV");
    let clusters = crate::prosite::extract_curated_structural_metal_clusters(&nifb_seq);
    assert!(
        clusters
            .iter()
            .any(|c| c.motif_id == "radical_sam_cxxxcyyc")
    );
    assert!(clusters.iter().any(|c| c.motif_id == "fe4s4_ferredoxin"));

    // NifQ [Mo-3Fe-4S] C-terminal cluster (C184..C194..C216) extracts and protects C216 from C-terminal IDR crop
    let nifq_seq = parse_seq(concat!(
        "METQGHIRTTCTSWSRSATNGRLTRPASIVQSMDLEPPLNCEVDFDRYVLTGVLLHAFEK",
        "GAARSMTARRSKGFSATELDDALCPSTPLSQAFAMPNLQTAESSVEEEDLLGLLLAHTRP",
        "DNAMSAFFAAIIAGTAMSHDHLWLAVGLYDWSELSHLLGAHVPTLAAGNTNSMRWKKYLY",
        "RKLCEADGHISMGCTKLPTAHGAPDLLRTRRRRKTCKKPVGERSPSLLPVNGRRERFGTY",
        "KEERQ"
    ));
    let nifq_clusters = crate::prosite::extract_curated_structural_metal_clusters(&nifq_seq);
    assert!(
        nifq_clusters
            .iter()
            .any(|c| c.motif_id == "nifq_mofes" && c.start_pos == 184 && c.end_pos == 216),
        "NifQ PF08892 [Mo-3Fe-4S] cluster (184..=216) must be extracted: {nifq_clusters:?}"
    );
    let nifq_crop = compute_soluble_core_crop(full(&nifq_seq));
    let nifq_rec = nifq_crop.recommended_span.expect("recommended_span");
    assert!(
        nifq_rec.end_1based() >= 216,
        "Soluble core crop must preserve NifQ C216 ligand (got {}..={})",
        nifq_rec.start_1based(),
        nifq_rec.end_1based()
    );
}

#[test]
fn test_wave5_complex_colysis_ph_window() {
    // Complex-wide co-lysis band evaluation: crashing neutral subunit + basic subunit
    // opens a deterministic acidic Good's alkanesulfonate shift window.
    let sub_crash74 = ComplexSubunitPiInput::from_buffer_audit(
        1,
        evaluate_isoelectric_buffer_audit(&parse_seq("MKKKKDDDDHHHHHHHGGSSTTAALL"))
            .expect("canonical"),
    );
    let sub_basic = ComplexSubunitPiInput::from_buffer_audit(
        2,
        evaluate_isoelectric_buffer_audit(&parse_seq("MKKKKRRRRGGSSTTAALLDD")).expect("canonical"),
    );
    match evaluate_complex_colysis_bands(&[sub_crash74, sub_basic]) {
        ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow {
            window,
            crashed_ph74_chain_ids,
            ..
        } => {
            assert!(
                (600..=850).contains(&window.optimal_ph_x100) && window.min_margin_x100 > 50,
                "expected valid Good's safe shift window, got {window:?}"
            );
            assert!(window.ph_max_x100 - window.ph_min_x100 >= MIN_COMPLEX_SAFE_WINDOW_WIDTH_X100);
            assert!(matches!(
                window.recommended_buffer,
                "MES" | "MOPS" | "HEPES" | "EPPS"
            ));
            assert_eq!(crashed_ph74_chain_ids, vec![1]);
        }
        other => panic!("expected ShiftRequiredJointSafeWindow, got {other:?}"),
    }
    // Neutral low-charge peptide whose pI is well outside [6.90, 7.90] no longer triggers
    // the retired unnormalized |Z| < 1.50 heuristic.
    let sub_neutral_low_z = ComplexSubunitPiInput::from_buffer_audit(
        1,
        evaluate_isoelectric_buffer_audit(&parse_seq("MGGSSTTAALLGGSSTTAALL")).expect("canonical"),
    );
    assert_eq!(
        sub_neutral_low_z.buffer_audit.in_precipitation_zone,
        is_in_ph74_isoelectric_zone(sub_neutral_low_z.buffer_audit.active_pi)
    );
}

#[test]
fn test_wave5_complex_colysis_ph74_exclusion_and_deadband_pair() {
    // Case C: Subunit with pI = 7.30 (crashes at pH 7.40) paired with a high-pI basic subunit
    // opens a safe shift window outside [6.80, 7.80] and never contains pH 7.40.
    let mut audit_crash74 =
        evaluate_isoelectric_buffer_audit(&parse_seq("MHHHHHHHHHHKKKKKKKKDDDDDDDDDDGGSSTT"))
            .expect("canonical");
    audit_crash74.active_pi = 7.30;
    audit_crash74.refresh_precipitation_and_escape_buffers();
    let sub_crash74 = ComplexSubunitPiInput::from_buffer_audit(1, audit_crash74);

    let mut audit_basic =
        evaluate_isoelectric_buffer_audit(&parse_seq("MKKKKKKKKKKKKRRRRRRRRRRDDDDGGSSTT"))
            .expect("canonical");
    audit_basic.active_pi = 9.05;
    audit_basic.refresh_precipitation_and_escape_buffers();
    let sub_basic = ComplexSubunitPiInput::from_buffer_audit(2, audit_basic);

    assert!(sub_crash74.buffer_audit.crashes_1d_at_ph74());
    match evaluate_complex_colysis_bands(&[sub_crash74, sub_basic]) {
        ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow { window, .. } => {
            assert!(
                !(window.ph_min_x100 <= 740 && 740 <= window.ph_max_x100),
                "Shift window {window:?} must never contain pH 7.40"
            );
            assert!(
                (window.optimal_ph_x100 - 730).abs() > ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100,
                "optimal_ph {} must clear pi=7.30 by > 0.50",
                window.optimal_ph_x100
            );
            assert!(matches!(window.recommended_buffer, "MES" | "MOPS" | "EPPS"));
        }
        other => panic!("expected ShiftRequiredJointSafeWindow outside 7.30/7.40, got {other:?}"),
    }

    // Case D: Deadband boundary pair (pI = 6.95 and pI = 7.85, |pI - 7.40| = 0.45 <= 0.50)
    // opens a safe acidic MES window in 6.00..=6.44 (width 44 >= 20) and never includes [6.45, 8.35].
    let mut audit_695 =
        evaluate_isoelectric_buffer_audit(&parse_seq("MHHHHHHHHKKKKKKKKDDDDDDDDDDDDEEEE"))
            .expect("canonical");
    audit_695.active_pi = 6.95;
    audit_695.refresh_precipitation_and_escape_buffers();
    let mut audit_785 =
        evaluate_isoelectric_buffer_audit(&parse_seq("MHHHHHHHHKKKKKKKKKKKKDDDDDDDDEEEE"))
            .expect("canonical");
    audit_785.active_pi = 7.85;
    audit_785.refresh_precipitation_and_escape_buffers();
    let sub_695 = ComplexSubunitPiInput::from_buffer_audit(1, audit_695);
    let sub_785 = ComplexSubunitPiInput::from_buffer_audit(2, audit_785);
    assert!(sub_695.buffer_audit.crashes_1d_at_ph74() && sub_785.buffer_audit.crashes_1d_at_ph74());
    match evaluate_complex_colysis_bands(&[sub_695, sub_785]) {
        ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow { window, .. } => {
            assert_eq!(window.ph_min_x100, 600);
            assert_eq!(window.ph_max_x100, 644);
            assert_eq!(window.optimal_ph_x100, 622);
            assert_eq!(window.recommended_buffer, "MES");
        }
        other => {
            panic!("expected ShiftRequiredJointSafeWindow outside [6.45, 8.35], got {other:?}")
        }
    }
}

#[test]
fn test_wave5_no_joint_safe_window_excludes_ph74_and_matches_buffer_dto_parity() {
    let base_audit = evaluate_isoelectric_buffer_audit(&parse_seq(
        "MHHHHHHHHHHHHHHHHHHHHHHHHKKKKKKKKDDDDDDDDGGSSTT",
    ))
    .expect("canonical");
    let dense_subunits: Vec<ComplexSubunitPiInput> = [5.60f32, 6.20, 6.80, 7.40, 8.00, 8.60]
        .into_iter()
        .enumerate()
        .map(|(chain_index, pi_1d)| {
            let mut aud = base_audit;
            aud.active_pi = pi_1d;
            aud.refresh_precipitation_and_escape_buffers();
            ComplexSubunitPiInput::from_buffer_audit(
                u32::try_from(chain_index + 1).expect("chain id"),
                aud,
            )
        })
        .collect();
    assert!(matches!(
        evaluate_complex_colysis_bands(&dense_subunits),
        ComplexColysisBandEvaluation::NoJointSafeWindow {
            widest_gap_x100: 0,
            has_non_finite_pi: false,
            ..
        }
    ));
}

#[test]
fn test_step1_retained_tags_preserve_mature_mass_pi_and_a280_while_isolating_target_core() {
    let domain = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAK";
    // Retained C-terminal Strep-tag II (Trp adds +5500 M^-1 cm^-1 to physical mature A280)
    let strep_c = parse_seq(&format!("{domain}SAWSHPQFEK"));
    let prof_strep =
        evaluate_cleavage_and_mature_profile(full(&strep_c), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(
        prof_strep
            .detected_tags
            .iter()
            .map(|t| t.display_string())
            .collect::<Vec<_>>(),
        vec!["C-term Strep-tag II"]
    );
    assert!(!prof_strep.has_any_protease_site());
    assert_eq!(prof_strep.cleavage_pos, None);
    assert_eq!(prof_strep.c_cleavage_pos, None);
    assert_eq!(
        prof_strep.mature_span,
        ConstructSpan1::from_raw_1based(1, prof_strep.expressed_len)
    );
    assert_eq!(
        prof_strep.mature_a280_molar,
        prof_strep.expressed_a280_molar
    );
    assert_eq!(
        prof_strep.target_core_span,
        ConstructSpan1::from_raw_1based(1, u16::try_from(domain.len()).unwrap())
    );

    // Twin-Strep, 3xFLAG (not Enterokinase), AviTag, SpyTag003, and extreme C-tag (EPEA vs EPEAG)
    let twin = parse_seq(&format!("MSAWSHPQFEKGGGSGGGSGGSAWSHPQFEKGGS{domain}"));
    let prof_twin =
        evaluate_cleavage_and_mature_profile(full(&twin), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(
        prof_twin
            .detected_tags
            .iter()
            .map(|t| t.display_string())
            .collect::<Vec<_>>(),
        vec!["N-term Twin-Strep"]
    );
    assert!(!prof_twin.has_any_protease_site());
    assert_eq!(
        prof_twin.target_core_span.map(|s| s.start_1based()),
        Some(35)
    );

    let flag3x = parse_seq(&format!("MDYKDHDGDYKDHDIDYKDDDDK{domain}"));
    let prof_f3 =
        evaluate_cleavage_and_mature_profile(full(&flag3x), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(
        prof_f3
            .detected_tags
            .iter()
            .map(|t| t.display_string())
            .collect::<Vec<_>>(),
        vec!["N-term 3xFLAG"]
    );
    assert!(!prof_f3.has_any_protease_site());
    assert_eq!(prof_f3.mature_span.map(|s| s.start_1based()), Some(1));
    assert_eq!(prof_f3.target_core_span.map(|s| s.start_1based()), Some(24));

    let avi_spy_ctag = parse_seq(&format!(
        "MGLNDIFEAQKIEWHEGGS{domain}GGSRGVPHIVMVDAYKRYKGGSEPEA"
    ));
    let prof_multi = evaluate_cleavage_and_mature_profile(
        full(&avi_spy_ctag),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        prof_multi
            .detected_tags
            .iter()
            .map(|t| t.display_string())
            .collect::<Vec<_>>(),
        vec!["N-term AviTag", "C-term SpyTag", "C-term C-tag"]
    );

    let blocked_ctag = parse_seq(&format!("{domain}EPEAG"));
    let prof_blocked = evaluate_cleavage_and_mature_profile(
        full(&blocked_ctag),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(prof_blocked.detected_tags.is_empty());
}

#[test]
fn test_step1_c_terminal_protease_and_sortase_scars_and_specificity_guards() {
    let domain = "GSHWPKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    // Target - GGS - ENLYFQ|G - HHHHHH: mature retains -GGSENLYFQ scar, target_core strips full C-cassette
    let c_tev = parse_seq(&format!("{domain}GGSENLYFQGHHHHHH"));
    let prof_ctev =
        evaluate_cleavage_and_mature_profile(full(&c_tev), ConstructCompartmentIntent::Cytosolic);
    let ctev_tag_labels: Vec<String> = prof_ctev
        .detected_tags
        .iter()
        .copied()
        .map(DetectedTerminalTagDto::display_string)
        .collect();
    assert_eq!(ctev_tag_labels, vec!["C-term His-tag"]);
    assert_eq!(prof_ctev.n_protease_site, None);
    assert_eq!(prof_ctev.c_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
    assert_eq!(
        prof_ctev.display_protease_sites().as_deref(),
        Some("C-term TEV (ENLYFQ↓X)")
    );
    assert_eq!(prof_ctev.cleavage_pos, None);
    let ctev_mature_end = prof_ctev.mature_span.unwrap().end_1based();
    assert_eq!(usize::from(ctev_mature_end), domain.len() + 9);
    assert_eq!(
        prof_ctev.c_cleavage_pos.map(ConstructPos1::get),
        Some(ctev_mature_end)
    );
    assert_eq!(
        usize::from(prof_ctev.target_core_span.unwrap().end_1based()),
        domain.len()
    );

    // Sortase A LPET|G cleaves, whereas diproline LPPTG is sterically blocked
    let sortase_ok = parse_seq(&format!("{domain}GGSLPETGGHHHHHH"));
    let prof_srt = evaluate_cleavage_and_mature_profile(
        full(&sortase_ok),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        (
            prof_srt.n_protease_site.as_deref(),
            prof_srt.c_protease_site.as_deref()
        ),
        (None, Some("Sortase A (LPXT↓G)"))
    );
    assert_eq!(
        prof_srt.display_protease_sites().as_deref(),
        Some("C-term Sortase A (LPXT↓G)")
    );
    assert_eq!(
        usize::from(prof_srt.mature_span.unwrap().end_1based()),
        domain.len() + 7
    );
    assert_eq!(
        usize::from(prof_srt.target_core_span.unwrap().end_1based()),
        domain.len()
    );

    let sortase_pro = parse_seq(&format!("{domain}GGSLPPTGGHHHHHH"));
    let prof_srt_pro = evaluate_cleavage_and_mature_profile(
        full(&sortase_pro),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(!prof_srt_pro.has_any_protease_site());
}

#[test]
fn test_step1_n_terminal_protease_specificity_and_internal_negative_controls() {
    let domain = "GSHWPKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    // WELQut, Factor Xa, Enterokinase with N-tag vs internal globular negative control; G/S-initial domain invariance
    let welq = parse_seq(&format!("MHHHHHHSSGWELQ{domain}"));
    let prof_welq =
        evaluate_cleavage_and_mature_profile(full(&welq), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(
        prof_welq.n_protease_site.as_deref(),
        Some("WELQut (WELQ↓X)")
    );
    assert_eq!(prof_welq.neo_n_terminus, 'G');
    assert_eq!(prof_welq.target_core_span.unwrap().start_1based(), 15);

    let ek = parse_seq(&format!("MHHHHHHSSGDDDDK{domain}"));
    let prof_ek =
        evaluate_cleavage_and_mature_profile(full(&ek), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(
        prof_ek.n_protease_site.as_deref(),
        Some("Enterokinase (DDDDK↓X)")
    );
    assert_eq!(prof_ek.target_core_span.unwrap().start_1based(), 16);

    // Polylinker MHHHHHHSSGVDLGTENLYFQS followed by G/S-initial domain GSHWPK... must keep GSHWPK in target_core
    let polylinker_gs = parse_seq(&format!("MHHHHHHSSGVDLGTENLYFQS{domain}"));
    let prof_poly = evaluate_cleavage_and_mature_profile(
        full(&polylinker_gs),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(prof_poly.mature_span.unwrap().start_1based(), 22);
    assert_eq!(prof_poly.target_core_span.unwrap().start_1based(), 23);

    // N-terminal 6-mer Thrombin (LVPR↓GS) after T7-tag leader or un-tagged MK leader
    let t7_thrombin = parse_seq(&format!("MASMTGGQQMGRGSLVPRGS{domain}"));
    let prof_t7_thr = evaluate_cleavage_and_mature_profile(
        full(&t7_thrombin),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        prof_t7_thr.n_protease_site.as_deref(),
        Some("Thrombin (LVPR↓GS)")
    );
    assert_eq!(prof_t7_thr.cleavage_pos.map(ConstructPos1::get), Some(18));
    assert_eq!(prof_t7_thr.mature_span.map(|s| s.start_1based()), Some(19));

    let mk_thrombin = parse_seq(&format!("MKLVPRGS{domain}"));
    let prof_mk_thr = evaluate_cleavage_and_mature_profile(
        full(&mk_thrombin),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        prof_mk_thr.n_protease_site.as_deref(),
        Some("Thrombin (LVPR↓GS)")
    );
    assert_eq!(prof_mk_thr.cleavage_pos.map(ConstructPos1::get), Some(6));
    assert_eq!(prof_mk_thr.mature_span.map(|s| s.start_1based()), Some(7));

    // Internal WELQ / IEGR / LPETG inside untagged globular sequence must NOT false-fire
    let untagged_internal =
        parse_seq("MKTAYIAKQRQISFVKSHFSRQLEWELQIEGRLPETGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALP");
    let prof_internal = evaluate_cleavage_and_mature_profile(
        full(&untagged_internal),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(prof_internal.detected_tags.is_empty());
    assert!(!prof_internal.has_any_protease_site());
}

#[test]
fn test_step1_cassette_crop_anchor_alignment_and_boundary_cap_invariance() {
    // Clean globular core with N-terminal C2H2 metal cluster (2 Cys + 2 His)
    let zn_domain = "MKCPICGKSFKQSNLKVHQRTHGGEKPYKCNECGKAFSQKSNLTEHQRIHTGEKPYECNECGKAFSQKSNL";
    // 52-aa leader: MHHHHHH-SS-SAWSHPQFEKGGGSGGGSGGSAWSHPQFEK-GGGGS-ENLYFQS (1+6+2+30+5+7+1 = 52 aa)
    let leader52 = "MHHHHHHSSSAWSHPQFEKGGGSGGGSGGSAWSHPQFEKGGGGSENLYFQS";
    assert_eq!(leader52.len(), 51);
    let tagged_zn = parse_seq(&format!("{leader52}G{zn_domain}"));
    let crop = compute_soluble_core_crop(full(&tagged_zn));
    assert!(
        !crop.crop_applied,
        "Clean folded core behind 52-aa His-TwinStrep-GGGGS-TEV leader must not be cropped: {crop:?}"
    );
    assert_eq!(
        crop.recommended_span,
        ConstructSpan1::from_raw_1based(1, u16::try_from(tagged_zn.len()).unwrap())
    );

    // Post-SP 3xFLAG-GGGS-HRV3C leader: SP (1..=16) trimmed, post-SP 3xFLAG-HRV3C preserved at aa 17..
    let post_sp = parse_seq(&format!(
        "MKTIIALSYIFCLVFADYKDHDGDYKDHDIDYKDDDDKGGGSLEVLFQGP{zn_domain}"
    ));
    let crop_post_sp = compute_soluble_core_crop(full(&post_sp));
    assert_eq!(
        crop_post_sp
            .signal_peptide_cleavage_pos
            .map(ConstructPos1::get),
        Some(16)
    );
    assert_eq!(
        crop_post_sp.recommended_span.map(|s| s.start_1based()),
        Some(17)
    );
    let prof_sec =
        evaluate_cleavage_and_mature_profile(full(&post_sp), ConstructCompartmentIntent::Secreted);
    assert_eq!(
        prof_sec.n_protease_site.as_deref(),
        Some("HRV-3C (LEVLFQ↓GP)")
    );
    assert_eq!(
        prof_sec
            .detected_tags
            .iter()
            .map(|t| t.display_string())
            .collect::<Vec<_>>(),
        vec!["Signal peptide (1..16)", "N-term 3xFLAG"]
    );

    // Masked signal peptide behind cytosolic His6-TEV leader (1..=17) -> SP span at [18, 33]
    let masked_sp = parse_seq(&format!("MHHHHHHSSGENLYFQGMKTIIALSYIFCLVFADDE{zn_domain}"));
    let crop_masked = compute_soluble_core_crop(full(&masked_sp));
    assert_eq!(
        crop_masked
            .signal_peptide_cleavage_pos
            .map(ConstructPos1::get),
        Some(33)
    );
    assert_eq!(
        crop_masked.recommended_span.map(|s| s.start_1based()),
        Some(34)
    );
    assert!(crop_masked.topology_spans.iter().any(|s| {
        s.kind == crate::biophysics::TopologySpanKind::SignalPeptide
            && s.span == ConstructSpan1::from_raw_1based(18, 33).unwrap()
    }));

    // Boundary cap tag-invariance: C-tagged clean domain keeps undamaged N/C caps and preserves tag on opposite defect
    let clean_dom = parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK");
    let c_his_dom =
        parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKLEHHHHHH");
    let prof_clean = evaluate_cleavage_and_mature_profile(
        full(&clean_dom),
        ConstructCompartmentIntent::Cytosolic,
    );
    let prof_chis = evaluate_cleavage_and_mature_profile(
        full(&c_his_dom),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        evaluate_target_core_boundary_caps(&TerminalCapEvalRequest::new(
            full(&clean_dom),
            &prof_clean,
        ))
        .defect_locus,
        evaluate_target_core_boundary_caps(&TerminalCapEvalRequest::new(
            full(&c_his_dom),
            &prof_chis,
        ))
        .defect_locus
    );
}

#[test]
fn test_step1_unpartitionable_multipass_tm_with_sp_and_tags_resets_crop() {
    // Unpartitionable multi-pass TM + SP + tag (no >= 40 aa soluble domain) must reset to 1..=seq_len with crop_applied == false
    let multipass_tm_body =
        "KDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDKLLLLLLLLLLLLLLLLLLLLLKDDK";
    let sp_tm_chis = parse_seq(&format!("MKTIIALSYIFCLVFA{multipass_tm_body}LEHHHHHH"));
    let crop_sp_tm_chis = compute_soluble_core_crop(full(&sp_tm_chis));
    assert!(
        !crop_sp_tm_chis.crop_applied,
        "Unpartitionable SP + MultiPassTM + C-His6 must not falsely report crop_applied: {crop_sp_tm_chis:?}"
    );
    assert_eq!(
        crop_sp_tm_chis.recommended_span,
        ConstructSpan1::from_raw_1based(1, u16::try_from(sp_tm_chis.len()).unwrap())
    );

    let sp_nhis_tm = parse_seq(&format!("MKTIIALSYIFCLVFAHHHHHHSSG{multipass_tm_body}"));
    let crop_sp_nhis_tm = compute_soluble_core_crop(full(&sp_nhis_tm));
    assert!(
        !crop_sp_nhis_tm.crop_applied,
        "Unpartitionable SP + N-His6 + MultiPassTM must not falsely report crop_applied: {crop_sp_nhis_tm:?}"
    );
    assert_eq!(
        crop_sp_nhis_tm.recommended_span,
        ConstructSpan1::from_raw_1based(1, u16::try_from(sp_nhis_tm.len()).unwrap())
    );
}

#[test]
fn test_reference_boundary_caps_preserve_tag_invariance_and_detect_biological_truncation() {
    let ref_wt =
        parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALALVISRGK");
    // Full-length wild-type + LEHHHHHH C-tag: must NOT flag synthetic LE scar
    let wt_c_his =
        parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALALVISRGKLEHHHHHH");
    let prof_wt_chis = evaluate_cleavage_and_mature_profile(
        full(&wt_c_his),
        ConstructCompartmentIntent::Cytosolic,
    );
    let cap_wt_chis = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(full(&wt_c_his), &prof_wt_chis).with_reference(Some(&ref_wt)),
    );
    assert!(
        !cap_wt_chis.cuts_structured_element,
        "Full-length WT + LEHHHHHH must remain tag-invariant: {cap_wt_chis:?}"
    );

    // Mid-helix C-truncated construct (...KVKALA) + LEHHHHHH against ref_wt (...KVKALALVISRGK):
    // Ends with [A, L, A] followed by wild-type [L] in ref_wt -> cuts_structured_element!
    let trunc_c_his =
        parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALALEHHHHHH");
    let prof_trunc = evaluate_cleavage_and_mature_profile(
        full(&trunc_c_his),
        ConstructCompartmentIntent::Cytosolic,
    );
    let cap_trunc = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(full(&trunc_c_his), &prof_trunc).with_reference(Some(&ref_wt)),
    );
    assert!(cap_trunc.cuts_structured_element);
}

#[test]
fn test_audit_inter_domain_linkers_with_optional_ca_handles_unmodeled_tag_overhang() {
    // 8-aa N-tag (None in ca_coords) + Domain 1 (12 aa) + 5-aa GGGGS linker + Domain 2 (12 aa)
    let seq = parse_seq("MHHHHHHGACDEFGHIKLMNGGGGSACDEFGHIKLMN");
    let spans = [
        ConstructSpan1::from_raw_1based(9, 20).unwrap(),
        ConstructSpan1::from_raw_1based(26, 37).unwrap(),
    ];
    let mut opt_ca: Vec<Option<[f32; 3]>> = vec![None; seq.len()];
    // Unmodeled N-tag [0..8] stays None; Domain 1 end anchor [19] = (0,0,0), Domain 2 start anchor [25] = (25,0,0)
    for slot in &mut opt_ca[8..20] {
        *slot = Some([0.0, 0.0, 0.0]);
    }
    for slot in &mut opt_ca[25..37] {
        *slot = Some([25.0, 0.0, 0.0]);
    }
    let linkers = audit_inter_domain_linkers_with_optional_ca(
        &seq,
        &spans,
        Some(&opt_ca),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(linkers.len(), 1);
    assert_eq!(
        linkers[0].span,
        ConstructSpan1::from_raw_1based(21, 25).unwrap()
    );
    assert_eq!(linkers[0].end_to_end_distance_a, Some(25.0));
    assert!(linkers[0].is_geometrically_strained);
}

#[test]
fn test_reduced_isoelectric_buffer_audit_titration_curve_monotonicity() {
    let znf = parse_seq("MKKKRRRCCGGCCGGKKRRAAVVLLDD");
    let reduced = evaluate_isoelectric_buffer_audit(&znf).expect("canonical");
    let curve = reduced.charge_curve_ph55_95.expect("reduced curve");
    assert!(curve[0] > curve[16], "charge curve must decrease with pH");
    assert!(!reduced.is_empty_slice());

    let many_cys = parse_seq(&format!("M{}KKKK", "CG".repeat(20)));
    let many_audit = evaluate_isoelectric_buffer_audit(&many_cys).expect("canonical");
    assert!(!many_audit.is_empty_slice());
}

#[test]
fn test_wave_a1_linker_origin_strain_threshold_furin_and_cap_rebase() {
    // 1. Natural interdomain linker (even hydrophobic gravy > 0.50, stretched d_ee = 60 Å, and RAKRS motif)
    //    MUST NOT set is_geometrically_strained or protease_liability!
    let nat_seq = parse_seq("ACDEFGHIKLMNIIIIVVVVRAKRSACDEFGHIKLMN");
    let nat_spans = [
        ConstructSpan1::from_raw_1based(1, 12).unwrap(),
        ConstructSpan1::from_raw_1based(26, 37).unwrap(),
    ];
    let mut nat_ca: Vec<Option<[f32; 3]>> = vec![Some([0.0, 0.0, 0.0]); nat_seq.len()];
    nat_ca[25] = Some([60.0, 0.0, 0.0]);
    let nat_linkers = audit_inter_domain_linkers_with_optional_ca(
        &nat_seq,
        &nat_spans,
        Some(&nat_ca),
        ConstructCompartmentIntent::Secreted,
    );
    assert_eq!(nat_linkers.len(), 1);
    assert!(!nat_linkers[0].is_geometrically_strained);
    assert!(nat_linkers[0].protease_liability.is_none());

    // 2. Synthetic (GGGGS) linker (L = 5): 6 virtual Ca-Ca steps -> L_c = 3.80 * (5 + 1) = 22.80 Å.
    //    Zhou (2001) WLC fractional extension threshold 0.75 * L_c = 17.10 Å:
    //    17.0 Å (< 17.10) -> unstrained; 17.10 Å (d/L_c = 0.75) -> strained!
    let syn_seq = parse_seq("ACDEFGHIKLMNGGGGSACDEFGHIKLMN");
    let syn_spans = [
        ConstructSpan1::from_raw_1based(1, 12).unwrap(),
        ConstructSpan1::from_raw_1based(18, 29).unwrap(),
    ];
    let mut ca_ok: Vec<Option<[f32; 3]>> = vec![Some([0.0, 0.0, 0.0]); syn_seq.len()];
    ca_ok[17] = Some([17.0, 0.0, 0.0]);
    let l_ok = audit_inter_domain_linkers_with_optional_ca(
        &syn_seq,
        &syn_spans,
        Some(&ca_ok),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(l_ok[0].linker_class, LinkerClass::FlexibleGs);
    assert!(!l_ok[0].is_geometrically_strained);

    ca_ok[17] = Some([17.1, 0.0, 0.0]);
    let l_strained = audit_inter_domain_linkers_with_optional_ca(
        &syn_seq,
        &syn_spans,
        Some(&ca_ok),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(l_strained[0].is_geometrically_strained);

    // 3. Synthetic linker protease check: Furin R-x-[RK]-R-{P} strictly under Secreted intent; P1' = P excluded!
    let syn_furin = parse_seq("ACDEFGHIKLMNGGGGSRAKRSGGGGSACDEFGHIKLMN");
    let furin_spans = [
        ConstructSpan1::from_raw_1based(1, 12).unwrap(),
        ConstructSpan1::from_raw_1based(28, 39).unwrap(),
    ];
    let f_cyto = audit_inter_domain_linkers_with_optional_ca(
        &syn_furin,
        &furin_spans,
        None,
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(f_cyto[0].protease_liability.is_none());
    let f_mem = audit_inter_domain_linkers_with_optional_ca(
        &syn_furin,
        &furin_spans,
        None,
        ConstructCompartmentIntent::Membrane,
    );
    assert!(f_mem[0].protease_liability.is_none());
    let f_sec = audit_inter_domain_linkers_with_optional_ca(
        &syn_furin,
        &furin_spans,
        None,
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        f_sec[0]
            .protease_liability
            .as_deref()
            .is_some_and(|s| s.contains("Furin"))
    );

    let syn_furin_pro = parse_seq("ACDEFGHIKLMNGGGGSRAKRPGOGGSACDEFGHIKLMN");
    let f_pro = audit_inter_domain_linkers_with_optional_ca(
        &syn_furin_pro,
        &furin_spans,
        None,
        ConstructCompartmentIntent::Secreted,
    );
    assert!(
        f_pro[0].protease_liability.is_none(),
        "P1' = P must exclude Furin cleavage on synthetic linkers"
    );
}

#[test]
fn test_wave_a1_terminal_cap_rebase_by_offset() {
    let overhang_seq = parse_seq("MGSAKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRPPPPPP");
    let mut cap = evaluate_terminal_boundary_caps(
        full(&overhang_seq),
        1,
        u16::try_from(overhang_seq.len()).unwrap(),
    );
    assert!(cap.has_cap_defect());
    let orig_snap = cap.snapped_span.expect("snapped_span");
    let orig_offend = cap.offending_span(1, u16::try_from(overhang_seq.len()).unwrap());
    let unchanged = cap.clone();
    cap.rebase_by_offset(0);
    assert_eq!(cap, unchanged);
    cap.rebase_by_offset(20);
    let shifted_snap = cap.snapped_span.expect("shifted snapped_span");
    assert_eq!(shifted_snap.start_1based(), orig_snap.start_1based() + 20);
    assert_eq!(shifted_snap.end_1based(), orig_snap.end_1based() + 20);
    let shifted_offend = cap
        .offending_span(21, u16::try_from(overhang_seq.len()).unwrap() + 20)
        .expect("shifted offending span");
    if let Some(oo) = orig_offend {
        assert_eq!(shifted_offend.start_1based(), oo.start_1based() + 20);
        assert_eq!(shifted_offend.end_1based(), oo.end_1based() + 20);
    }
    assert!(
        cap.boundary_note
            .as_deref()
            .is_some_and(|n| n.contains(&format!(
                "{}..={}",
                shifted_snap.start_1based(),
                shifted_snap.end_1based()
            ))),
        "rebased boundary_note must reflect shifted coordinates: {:?}",
        cap.boundary_note
    );
}

#[test]
fn d3_5_and_d3_6_large_fusion_tag_cleavage_for_cropped_slice_and_ctag_wt_guard() {
    use super::{
        CleavageEvalOptions, ExtremeCTagPolicy, LargeFusionCleavageStatus, LargeFusionTagHit,
    };

    // 1. D3.6: SuppressExactWildType suppresses native extreme C-terminal EPEA (alpha-synuclein),
    //    while Detect still fires on engineered GFP-EPEA.
    let snca_like = parse_seq(
        "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA",
    );
    let prof_detect = evaluate_cleavage_and_mature_profile_with_options(
        full(&snca_like),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions {
            c_tag_policy: ExtremeCTagPolicy::Detect,
            ..CleavageEvalOptions::default()
        },
    );
    assert!(
        prof_detect
            .detected_tags
            .iter()
            .any(|t| t.terminus == super::super::TagTerminus::CTerm
                && t.kind == super::super::TerminalTagKind::CTag),
        "Default Detect policy must detect C-term C-tag on engineered EPEA construct: {:?}",
        prof_detect.detected_tags
    );
    let prof_wt = evaluate_cleavage_and_mature_profile_with_options(
        full(&snca_like),
        ConstructCompartmentIntent::Cytosolic,
        CleavageEvalOptions {
            c_tag_policy: ExtremeCTagPolicy::SuppressExactWildType,
            ..CleavageEvalOptions::default()
        },
    );
    assert!(
        !prof_wt
            .detected_tags
            .iter()
            .any(|t| t.terminus == super::super::TagTerminus::CTerm
                && t.kind == super::super::TerminalTagKind::CTag),
        "SuppressExactWildType must suppress native EPEA C-tag: {:?}",
        prof_wt.detected_tags
    );

    // 2. D3.5 + for_cropped_slice: large fusion tag cleavage advances mature_span/target_core_span,
    //    and for_cropped_slice preserves SuppressExactWildType iff crop retains native C-terminus.
    let fusion_seq = parse_seq(
        "MGSSHHHHHHSSGLVPRGSHMSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGGMNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL",
    );
    let opts = CleavageEvalOptions {
        sp_override: crate::biophysics::SignalPeptideOverride::Predicted,
        c_tag_policy: ExtremeCTagPolicy::SuppressExactWildType,
        large_n_fusion_tag: Some(LargeFusionTagHit {
            kind: super::super::TerminalTagKind::Sumo,
            tag_span: ConstructSpan1::from_raw_1based(1, 118).unwrap(),
            protease_label: "Ulp1/SENP1 (SUMO GG↓X)",
            scissile_cut: 118,
            motif_recognition_end: 118,
            cleavage_status: LargeFusionCleavageStatus::Cleavable,
        }),
        ..CleavageEvalOptions::default()
    };
    let prof_sumo = evaluate_cleavage_and_mature_profile_with_options(
        full(&fusion_seq),
        ConstructCompartmentIntent::Cytosolic,
        opts,
    );
    assert!(
        prof_sumo
            .detected_tags
            .iter()
            .any(|t| t.terminus == super::super::TagTerminus::NTerm
                && t.kind == super::super::TerminalTagKind::Sumo)
    );
    assert_eq!(
        prof_sumo.n_protease_site.as_deref(),
        Some("Ulp1/SENP1 (SUMO GG↓X)")
    );
    assert_eq!(prof_sumo.cleavage_pos.map(ConstructPos1::get), Some(118));
    assert_eq!(prof_sumo.mature_span.map(|s| s.start_1based()), Some(119));

    // Cropping N-tail while retaining native C-terminus preserves SuppressExactWildType & rebases cut
    let c_keep = opts.for_cropped_slice(10, fusion_seq.len(), fusion_seq.len());
    assert_eq!(
        c_keep.c_tag_policy,
        ExtremeCTagPolicy::SuppressExactWildType
    );
    assert_eq!(c_keep.large_n_fusion_tag.map(|h| h.scissile_cut), Some(108));

    // Cropping past scissile cut AND trimming C-terminus clears both large tag and WT C-tag suppression
    let c_drop = opts.for_cropped_slice(120, fusion_seq.len() - 5, fusion_seq.len());
    assert_eq!(c_drop.c_tag_policy, ExtremeCTagPolicy::Detect);
    assert!(c_drop.large_n_fusion_tag.is_none());
}

#[test]
fn signal_peptide_snap_boundary_raw_and_his6_before_sp_ins() {
    // Human preproinsulin (P01308, 110 aa: 24-aa SP 1..=24 + 86-aa proinsulin 25..=110)
    const INS_HUMAN: &str = "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN";
    let ins_raw = parse_seq(INS_HUMAN);
    assert_eq!(ins_raw.len(), 110);

    // 1. Raw SP snaps cleanly past cleavage boundary (1..=24 -> 25..=110)
    let prof_raw =
        evaluate_cleavage_and_mature_profile(full(&ins_raw), ConstructCompartmentIntent::Cytosolic);
    let cap_raw =
        evaluate_target_core_boundary_caps(&TerminalCapEvalRequest::new(full(&ins_raw), &prof_raw));
    assert!(cap_raw.hydrophobic_overhang);
    assert_eq!(
        cap_raw.snapped_span,
        ConstructSpan1::from_raw_1based(25, 110)
    );

    // 2. His6_before_SP_INS: 13-aa N-term His-tag (1..=13) + INS (14..=123, SP 14..=37)
    let his6_before_sp_ins = parse_seq(&format!("MGSSHHHHHHSSG{INS_HUMAN}"));
    assert_eq!(his6_before_sp_ins.len(), 123);
    let prof_his_ins = evaluate_cleavage_and_mature_profile(
        full(&his6_before_sp_ins),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        prof_his_ins.target_core_span,
        ConstructSpan1::from_raw_1based(14, 123)
    );

    // 2a. Without reference: snaps strictly past SP (38..=123, never 15..=123)
    let cap_no_ref = evaluate_target_core_boundary_caps(&TerminalCapEvalRequest::new(
        full(&his6_before_sp_ins),
        &prof_his_ins,
    ));
    assert_eq!(
        cap_no_ref.snapped_span,
        ConstructSpan1::from_raw_1based(38, 123)
    );
    assert!(
        cap_no_ref
            .boundary_note
            .as_deref()
            .is_some_and(|n| n.contains("38..=123")),
        "boundary_note must agree with snapped_span 38..=123: {:?}",
        cap_no_ref.boundary_note
    );

    // 2b. With N-terminally extended reference centroid (triggering n_cuts_ref on MALW...):
    //     MUST preserve uncleaved_sp_end snap at 38..=123 instead of regressing to 15..=123!
    let extended_ref = parse_seq(&format!("AAAA{INS_HUMAN}"));
    let cap_with_ref = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(full(&his6_before_sp_ins), &prof_his_ins)
            .with_reference(Some(&extended_ref)),
    );
    assert_eq!(
        cap_with_ref.snapped_span,
        ConstructSpan1::from_raw_1based(38, 123),
        "reference truncation refinement must preserve SP snap 38..=123 (never 15..=123): {cap_with_ref:?}"
    );
    assert!(
        cap_with_ref
            .boundary_note
            .as_deref()
            .is_some_and(|n| n.contains("38..=123")),
        "retargeted boundary_note must report 38..=123: {:?}",
        cap_with_ref.boundary_note
    );

    // 2c. Curated full-construct cleavage_end = Some(37) rebases by core_s0=13 -> 38..=123
    let cap_curated_37 = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(full(&his6_before_sp_ins), &prof_his_ins).with_sp_override(
            crate::biophysics::SignalPeptideOverride::curated_with_end(true, 37),
        ),
    );
    assert_eq!(
        cap_curated_37.snapped_span,
        ConstructSpan1::from_raw_1based(38, 123)
    );

    // 3. Curated { has_signal_peptide: true, cleavage_end: None } under Secreted intent
    //    already strips the native SP (1..=24); core_slice (25..=110) must NOT hallucinate
    //    a phantom second signal peptide!
    let curated_unlocalized = crate::biophysics::SignalPeptideOverride::Curated {
        has_signal_peptide: true,
        cleavage_end: None,
    };
    let prof_sec = evaluate_cleavage_and_mature_profile_with_sp(
        full(&ins_raw),
        ConstructCompartmentIntent::Secreted,
        curated_unlocalized,
    );
    assert_eq!(
        prof_sec.mature_span,
        ConstructSpan1::from_raw_1based(25, 110)
    );
    let cap_sec = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(full(&ins_raw), &prof_sec)
            .with_sp_override(curated_unlocalized),
    );
    assert!(
        cap_sec
            .boundary_note
            .as_deref()
            .is_none_or(|n| !n.contains("signal peptide")),
        "already-cleaved secreted mature chain must not hallucinate a second phantom SP: {cap_sec:?}"
    );
}

#[test]
fn wave3b_dssp_3d_terminal_cuts_preserve_sp_suppress_half_fold_snap_and_rebase() {
    use crate::types::SecondaryStructure;
    const INS_HUMAN: &str = "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN";

    // 1. Severed half-barrel with bulky hydrophobic termini (VV...VV) has zero retired 1D
    //    hydrophobic_overhang defects; 3D DSSP severed-fold evidence (inward_loop_snap_1based = None)
    //    reports cuts_structured_element with non-actionable outward-extension guidance.
    let seq = parse_seq("VVTSGDKQNSTGDKQNSTGDKQNSTGDKQNSTGDKQNSTGDKQNVV");
    let prof =
        evaluate_cleavage_and_mature_profile(full(&seq), ConstructCompartmentIntent::Cytosolic);
    let mut cap =
        evaluate_target_core_boundary_caps(&TerminalCapEvalRequest::new(full(&seq), &prof));
    assert!(!cap.hydrophobic_overhang);
    assert!(!cap.has_cap_defect());
    cap.apply_dssp_3d_terminal_cuts(DsspTerminalCutEvidence {
        n_cut: Some(DsspTerminusCut {
            element: SecondaryStructure::Sheet,
            construct_pos_1based: 1,
            inward_loop_snap_1based: None,
        }),
        c_cut: Some(DsspTerminusCut {
            element: SecondaryStructure::Sheet,
            construct_pos_1based: 46,
            inward_loop_snap_1based: None,
        }),
        eval_start_1based: 1,
        eval_end_1based: 46,
        full_seq_len: 46,
    });
    assert!(cap.cuts_structured_element);
    assert_eq!(cap.snapped_span, ConstructSpan1::from_raw_1based(1, 46));
    assert!(!cap.has_actionable_snap(1, 46));
    let note = cap.boundary_note.as_deref().expect("DSSP boundary note");
    assert!(note.contains("β-strand"), "expected β-strand in {note}");
    assert!(note.contains("aa 1") && note.contains("aa 46"));
    assert!(note.contains("extend construct boundaries outward"));

    // 2. Rebase by offset shifts both snapped_span and DSSP boundary_note coordinates atomically.
    let mut single_cut = TerminalBoundaryCapAuditDto::default();
    single_cut.apply_dssp_3d_terminal_cuts(DsspTerminalCutEvidence {
        n_cut: None,
        c_cut: Some(DsspTerminusCut {
            element: SecondaryStructure::Helix,
            construct_pos_1based: 40,
            inward_loop_snap_1based: Some(37),
        }),
        eval_start_1based: 1,
        eval_end_1based: 40,
        full_seq_len: 40,
    });
    assert!(single_cut.has_actionable_snap(1, 40));
    assert_eq!(
        single_cut.snapped_span,
        ConstructSpan1::from_raw_1based(1, 37)
    );
    single_cut.rebase_by_offset(10);
    assert_eq!(
        single_cut.snapped_span,
        ConstructSpan1::from_raw_1based(11, 47)
    );
    let rebased_note = single_cut.boundary_note.as_deref().expect("rebased note");
    assert!(
        rebased_note.contains("α-helix")
            && rebased_note.contains("aa 50")
            && rebased_note.contains("11..=47"),
        "rebased note must remain unified with snapped_span: {rebased_note}"
    );

    // 3. Uncleaved N-terminal signal peptide + C-terminal DSSP cut preserves SP snap at 25.
    let ins_raw = parse_seq(INS_HUMAN);
    let ins_prof =
        evaluate_cleavage_and_mature_profile(full(&ins_raw), ConstructCompartmentIntent::Cytosolic);
    let mut ins_cap =
        evaluate_target_core_boundary_caps(&TerminalCapEvalRequest::new(full(&ins_raw), &ins_prof));
    assert_eq!(
        ins_cap.snapped_span,
        ConstructSpan1::from_raw_1based(25, 110)
    );
    ins_cap.apply_dssp_3d_terminal_cuts(DsspTerminalCutEvidence {
        n_cut: None,
        c_cut: Some(DsspTerminusCut {
            element: SecondaryStructure::Helix,
            construct_pos_1based: 110,
            inward_loop_snap_1based: None,
        }),
        eval_start_1based: 1,
        eval_end_1based: 110,
        full_seq_len: 110,
    });
    assert!(ins_cap.cuts_structured_element);
    assert_eq!(
        ins_cap.snapped_span,
        ConstructSpan1::from_raw_1based(25, 110)
    );
    assert!(
        ins_cap
            .boundary_note
            .as_deref()
            .is_some_and(|n| n.contains("signal peptide")
                && n.contains("α-helix")
                && n.contains("25..=110")),
        "SP + C-term DSSP note mismatch: {:?}",
        ins_cap.boundary_note
    );
}

#[test]
fn wave1b_predicted_sp_clamp_and_terminal_caps_rebasing() {
    use crate::types::ConstructPos1;
    use core::num::NonZeroU16;
    const INS_HUMAN: &str = "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN";
    let ins_raw = parse_seq(INS_HUMAN);

    // 1. Clamped predicted SP (max 18):
    //    - under Secreted intent, signal peptidase cleaves at aa 18 -> mature_span 19..=110;
    //    - under Cytosolic intent, cleavage_pos is None (uncleaved), while terminal_caps snaps 19..=110.
    let clamped_policy = PredictedSpClampPolicy::MaxCleavageEnd(NonZeroU16::new(18).expect("18"));
    let opts_clamped = CleavageEvalOptions {
        predicted_sp_clamp: clamped_policy,
        ..CleavageEvalOptions::default()
    };
    let prof_clamped_sec = evaluate_cleavage_and_mature_profile_with_options(
        full(&ins_raw),
        ConstructCompartmentIntent::Secreted,
        opts_clamped,
    );
    assert_eq!(prof_clamped_sec.cleavage_pos, ConstructPos1::new(18));
    assert_eq!(
        prof_clamped_sec.mature_span,
        ConstructSpan1::from_raw_1based(19, 110)
    );
    let prof_clamped_cyto = evaluate_cleavage_and_mature_profile_with_options(
        full(&ins_raw),
        ConstructCompartmentIntent::Cytosolic,
        opts_clamped,
    );
    assert_eq!(prof_clamped_cyto.cleavage_pos, None);
    let cap_clamped = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(full(&ins_raw), &prof_clamped_cyto)
            .with_sp_clamp(clamped_policy),
    );
    assert_eq!(
        cap_clamped.snapped_span,
        ConstructSpan1::from_raw_1based(19, 110),
        "Clamped SP must propagate through terminal_caps.rs without re-expanding to raw aa 24: {cap_clamped:?}"
    );

    // 2. Retracted predicted SP suppresses cleavage & boundary cap SP snap entirely
    let opts_retracted = CleavageEvalOptions {
        predicted_sp_clamp: PredictedSpClampPolicy::Retracted,
        ..CleavageEvalOptions::default()
    };
    let prof_retracted = evaluate_cleavage_and_mature_profile_with_options(
        full(&ins_raw),
        ConstructCompartmentIntent::Cytosolic,
        opts_retracted,
    );
    assert_eq!(prof_retracted.cleavage_pos, None);
    let cap_retracted = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(full(&ins_raw), &prof_retracted)
            .with_sp_clamp(PredictedSpClampPolicy::Retracted),
    );
    assert!(
        cap_retracted
            .boundary_note
            .as_deref()
            .is_none_or(|n| !n.contains("signal peptide")),
        "Retracted SP must not re-fire in terminal_caps.rs: {cap_retracted:?}"
    );

    // 3. Rebase_for_core_start with N-term fusion tag shifts MaxCleavageEnd accurately and retracts below 15 aa
    let wider_policy = PredictedSpClampPolicy::MaxCleavageEnd(NonZeroU16::new(30).expect("30"));
    assert_eq!(
        wider_policy.rebase_for_core_start(10, false),
        PredictedSpClampPolicy::MaxCleavageEnd(NonZeroU16::new(20).expect("20"))
    );
    assert_eq!(
        clamped_policy.rebase_for_core_start(10, false),
        PredictedSpClampPolicy::Retracted
    );
    assert_eq!(
        clamped_policy.rebase_for_core_start(10, true),
        PredictedSpClampPolicy::Retracted
    );
}

#[test]
fn wave3b_canonical_buffer_ssot_hba_hbb_and_cah2_consistency() {
    // 1. HBA + HBB cytosolic heteromer: neither subunit is in [6.90, 7.90] -> AllSafeAtPh74.
    let hba = parse_seq(
        "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
    );
    let hbb = parse_seq(
        "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH",
    );
    let hba_buf = evaluate_isoelectric_buffer_audit(&hba).expect("hba");
    let hbb_buf = evaluate_isoelectric_buffer_audit(&hbb).expect("hbb");
    assert!(!hba_buf.in_precipitation_zone);
    assert!(!hbb_buf.in_precipitation_zone);
    let subunits = [
        ComplexSubunitPiInput::from_buffer_audit(1, hba_buf),
        ComplexSubunitPiInput::from_buffer_audit(2, hbb_buf),
    ];
    assert!(matches!(
        evaluate_complex_colysis_bands(&subunits),
        ComplexColysisBandEvaluation::AllSafeAtPh74 {
            subunit_count: 2,
            ..
        }
    ));

    // 2. Human CAH2 (pI = 6.87, Z(7.40) = -1.49): outside [6.90, 7.90] -> Safe.
    let cah2 = parse_seq(
        "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELMVDNWRPAQPLKNRQIKASFK",
    );
    let cah2_buf = evaluate_isoelectric_buffer_audit(&cah2).expect("cah2");
    assert!(!cah2_buf.in_precipitation_zone);
    assert!(!cah2_buf.crashes_1d_at_ph74());
    assert_eq!(cah2_buf.buffer_zone_verdict(), BufferZoneVerdict::Safe);
}

proptest::proptest! {
    #[test]
    fn proptest_complex_colysis_bands_permutation_invariant_and_non_contradictory(
        pis_x100 in proptest::collection::vec(400i32..=1100i32, 2..=8)
    ) {
        let mut fwd: Vec<ComplexSubunitPiInput> = pis_x100
            .iter()
            .enumerate()
            .map(|(idx, &pi_x100)| {
                let mut dto = IsoelectricBufferAuditDto {
                    active_pi: (pi_x100 as f32) / 100.0,
                    net_charge_ph74: -1.0,
                    charge_mes_ph60: 2.0,
                    charge_epps_ph85: -4.0,
                    charge_curve_ph55_95: Some([1.0; 17]),
                    ..IsoelectricBufferAuditDto::default()
                };
                dto.refresh_precipitation_and_escape_buffers();
                ComplexSubunitPiInput::from_buffer_audit(
                    u32::try_from(idx + 1).expect("chain id"),
                    dto,
                )
            })
            .collect();
        let res_fwd = evaluate_complex_colysis_bands(&fwd);
        fwd.reverse();
        let res_rev = evaluate_complex_colysis_bands(&fwd);
        proptest::prop_assert_eq!(&res_fwd, &res_rev);

        let any_ph74_crash = pis_x100
            .iter()
            .any(|&p| (PH74_X100 - p).abs() <= ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100);
        match res_fwd {
            ComplexColysisBandEvaluation::AllSafeAtPh74 { .. } => {
                proptest::prop_assert!(!any_ph74_crash);
            }
            ComplexColysisBandEvaluation::ShiftRequiredJointSafeWindow { window, crashed_ph74_chain_ids, .. } => {
                proptest::prop_assert!(any_ph74_crash && !crashed_ph74_chain_ids.is_empty());
                proptest::prop_assert!(window.ph_max_x100 - window.ph_min_x100 >= MIN_COMPLEX_SAFE_WINDOW_WIDTH_X100);
                proptest::prop_assert!(window.min_margin_x100 > ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100);
                for &p in &pis_x100 {
                    proptest::prop_assert!((window.optimal_ph_x100 - p).abs() > ISOELECTRIC_PROXIMITY_HALF_WIDTH_X100);
                }
            }
            ComplexColysisBandEvaluation::NoJointSafeWindow { widest_gap_x100, crashed_ph74_chain_ids, .. } => {
                proptest::prop_assert!(any_ph74_crash && !crashed_ph74_chain_ids.is_empty());
                proptest::prop_assert!(widest_gap_x100 < MIN_COMPLEX_SAFE_WINDOW_WIDTH_X100);
            }
            ComplexColysisBandEvaluation::NotApplicable => {
                proptest::prop_assert!(false, "2..=8 non-empty subunits must be applicable");
            }
        }
    }
}

#[test]
fn wave4b_seg_applicability_gate_poly_gln_and_uninitiated_q_pyroglutamate() {
    // 1. Wootton-Federhen (1993) SEG applicability gate for Protein-Sol:
    //    Extreme homopolymers (A*200, C*80, Q*200) abstain via SkippedLowComplexity (H < 0.50 bits).
    for (label, seq_str) in [
        ("A200", "A".repeat(200)),
        ("C80", "C".repeat(80)),
        ("Q200", "Q".repeat(200)),
    ] {
        let res = parse_seq(&seq_str);
        assert!(
            is_extreme_low_complexity_homopolymer(&res),
            "{label} must trigger SEG low-complexity homopolymer guard"
        );
        match evaluate_protein_sol_with_seg_gate(&res) {
            ProteinSolEvalOutcome::SkippedLowComplexity {
                shannon_entropy_bits,
            } => {
                assert!(
                    shannon_entropy_bits < SEG_APPLICABILITY_MIN_ENTROPY_BITS,
                    "{label} entropy {shannon_entropy_bits} must be < {SEG_APPLICABILITY_MIN_ENTROPY_BITS}"
                );
            }
            other => panic!("{label} expected SkippedLowComplexity, got {other:?}"),
        }
    }

    // 2. X*40 (non-canonical residues): canonical count < 21 -> SkippedTooShort (not SkippedLowComplexity).
    let x40 = parse_seq(&"X".repeat(40));
    assert!(!is_extreme_low_complexity_homopolymer(&x40));
    assert_eq!(
        evaluate_protein_sol_with_seg_gate(&x40),
        ProteinSolEvalOutcome::SkippedTooShort { canonical_len: 0 }
    );

    // 3. Natural globular proteins (P61626 lysozyme-like, Ubiquitin-like) score normally.
    let ubq =
        parse_seq("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG");
    assert!(!is_extreme_low_complexity_homopolymer(&ubq));
    match evaluate_protein_sol_with_seg_gate(&ubq) {
        ProteinSolEvalOutcome::Scored(score) => {
            assert!(
                (0.0..=1.0).contains(&score),
                "Ubiquitin Protein-Sol score out of range: {score}"
            );
        }
        other => panic!("Ubiquitin expected Scored, got {other:?}"),
    }

    // 4. Poly-glutamine amyloid tract threshold (Perutz et al. 1994: >= 36 contiguous Q).
    let q35 = parse_seq(&"Q".repeat(35));
    let q36 = parse_seq(&"Q".repeat(36));
    let flanked_q38 = parse_seq(&format!("MKKK{}GGG", "Q".repeat(38)));
    assert_eq!(find_longest_poly_gln_tract(&q35), None);
    assert_eq!(
        find_longest_poly_gln_tract(&q36),
        ConstructSpan1::from_raw_1based(1, 36)
    );
    assert_eq!(
        find_longest_poly_gln_tract(&flanked_q38),
        ConstructSpan1::from_raw_1based(5, 42)
    );

    // 5. Uninitiated intact-N-terminus ^Q sets nt_pyroglutamate_risk == true,
    //    whereas Met1-initiated MQ... and cropped DomainSlice ^Q stay false.
    let q200 = parse_seq(&"Q".repeat(200));
    let prof_q200 =
        evaluate_cleavage_and_mature_profile(full(&q200), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(prof_q200.neo_n_terminus, 'Q');
    assert!(
        prof_q200.nt_pyroglutamate_risk,
        "Uninitiated full-length ^Q construct must set nt_pyroglutamate_risk == true"
    );

    let mq_seq = parse_seq("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQ");
    let prof_mq =
        evaluate_cleavage_and_mature_profile(full(&mq_seq), ConstructCompartmentIntent::Cytosolic);
    assert!(
        !prof_mq.nt_pyroglutamate_risk,
        "Met1-initiated MQ... must not flag N-terminal pyroglutamate without cleavage"
    );

    let cropped_q = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::cropped(&q200),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        !cropped_q.nt_pyroglutamate_risk,
        "Cropped DomainSlice lacking intact N-terminus must not flag nt_pyroglutamate_risk"
    );
}

#[test]
fn test_s3b_furin_junction_p1_prime_and_physical_l_plus_1_linker_contour() {
    // 1. Furin R-x-[RK]-R at the exact C-terminal boundary of a synthetic linker must inspect
    //    flanking domain P1' in full_residues (`Duckert et al. 2004`): P1' != Pro triggers,
    //    P1' == Pro is suppressed, and C-terminal None is suppressed.
    let seq_ok = parse_seq("ACDEFGHIKLGGGGSRAKRSAQDEFGHIKL");
    let spans = [
        ConstructSpan1::from_raw_1based(1, 10).unwrap(),
        ConstructSpan1::from_raw_1based(20, 30).unwrap(),
    ];
    // Linker is aa 11..=19 ("GGGGSRAKR"), flanking domain-2 N-term aa 20 is 'S' (P1' != Pro).
    let linkers_ok =
        audit_inter_domain_linkers(&seq_ok, &spans, None, ConstructCompartmentIntent::Secreted);
    assert_eq!(linkers_ok.len(), 1);
    assert!(
        linkers_ok[0].protease_liability.is_some(),
        "Junction-terminal Furin R-A-K-R|S (P1'=S) must warn under Secreted intent: {:?}",
        linkers_ok[0]
    );

    // Same linker ending in R-A-K-R followed by domain-2 P1' = Pro ('P') -> must NOT warn.
    let seq_pro = parse_seq("ACDEFGHIKLGGGGSRAKRPAQDEFGHIKL");
    let linkers_pro =
        audit_inter_domain_linkers(&seq_pro, &spans, None, ConstructCompartmentIntent::Secreted);
    assert_eq!(linkers_pro.len(), 1);
    assert!(
        linkers_pro[0].protease_liability.is_none(),
        "Junction-terminal Furin R-A-K-R|P (P1'=Pro) must be suppressed: {:?}",
        linkers_pro[0]
    );

    // 2. Zhou (2001) WLC fractional extension (d / L_c >= 0.75) over trans-peptide contour length:
    //    L = 10 linker residues -> 11 peptide bonds -> L_c = 41.80 Å -> 0.75 * L_c = 31.35 Å.
    //    0.50 * L_c = 20.90 Å (relaxed) and 31.30 Å (< 31.35 Å) -> unstrained;
    //    0.75 * L_c = 31.35 Å (boundary) and 0.90 * L_c = 37.62 Å -> strained.
    let mut coords_ok = vec![[0.0f32, 0.0, 0.0]; 30];
    let mut coords_relaxed = vec![[0.0f32, 0.0, 0.0]; 30];
    let mut coords_boundary = vec![[0.0f32, 0.0, 0.0]; 30];
    let mut coords_strained = vec![[0.0f32, 0.0, 0.0]; 30];
    for c in &mut coords_relaxed[20..] {
        c[0] = 20.90;
    }
    for c in &mut coords_ok[20..] {
        c[0] = 31.30;
    }
    for c in &mut coords_boundary[20..] {
        c[0] = 31.35;
    }
    for c in &mut coords_strained[20..] {
        c[0] = 37.62;
    }
    let l10_seq = parse_seq("ACDEFGHIKLGGGGSGGGGSACDEFGHIKL");
    let l10_spans = [
        ConstructSpan1::from_raw_1based(1, 10).unwrap(),
        ConstructSpan1::from_raw_1based(21, 30).unwrap(),
    ];
    let relaxed = audit_inter_domain_linkers(
        &l10_seq,
        &l10_spans,
        Some(&coords_relaxed),
        ConstructCompartmentIntent::Cytosolic,
    );
    let unstrained = audit_inter_domain_linkers(
        &l10_seq,
        &l10_spans,
        Some(&coords_ok),
        ConstructCompartmentIntent::Cytosolic,
    );
    let boundary = audit_inter_domain_linkers(
        &l10_seq,
        &l10_spans,
        Some(&coords_boundary),
        ConstructCompartmentIntent::Cytosolic,
    );
    let strained = audit_inter_domain_linkers(
        &l10_seq,
        &l10_spans,
        Some(&coords_strained),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        !relaxed[0].is_geometrically_strained,
        "L=10 linker at d/L_c = 0.50 (20.90 A) must NOT flag strain"
    );
    assert!(
        !unstrained[0].is_geometrically_strained,
        "L=10 linker at 31.30 A < 0.75 * 41.80 = 31.35 A must NOT flag strain"
    );
    assert!(
        boundary[0].is_geometrically_strained,
        "L=10 linker at d/L_c = 0.75 (31.35 A) MUST flag strain"
    );
    assert!(
        strained[0].is_geometrically_strained,
        "L=10 linker at d/L_c = 0.90 (37.62 A) MUST flag strain"
    );

    // Natural inter-domain linker at d/L_c = 0.90 remains exempt from engineered strain warning
    let nat_l10_seq = parse_seq("ACDEFGHIKLTVQNDPEKLAACDEFGHIKL");
    let nat_l10 = audit_inter_domain_linkers(
        &nat_l10_seq,
        &l10_spans,
        Some(&coords_strained),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        !nat_l10[0].is_geometrically_strained,
        "NaturalInterdomain linker must stay exempt even at d/L_c = 0.90"
    );
    assert_eq!(nat_l10[0].end_to_end_distance_a, Some(37.62));
}

#[test]
fn test_s1a_blocked_hrv3c_levlfq_pro_and_sp_tag_protease_layering() {
    let lysozyme = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL";

    // 1. Blocked HRV-3C (`LEVLFQ|P`, missing Gly before Pro, Cordingley et al. 1990) must NOT cleave
    //    and must surface in `blocked_protease_sites` with `p1_prime == Pro`.
    let blocked_3c = parse_seq(&format!("MGSSHHHHHHSSGLEVLFQP{lysozyme}"));
    let prof_blk = evaluate_cleavage_and_mature_profile(
        full(&blocked_3c),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(!prof_blk.has_any_protease_site());
    assert_eq!(prof_blk.cleavage_pos, None);
    assert_eq!(prof_blk.blocked_protease_sites.len(), 1);
    assert_eq!(
        prof_blk.blocked_protease_sites[0].label,
        "HRV-3C (LEVLFQ↓GP)"
    );
    assert_eq!(prof_blk.blocked_protease_sites[0].p1_prime, Residue::P);
    assert_eq!(
        prof_blk.blocked_protease_sites[0].motif_span,
        ConstructSpan1::from_raw_1based(14, 19).unwrap()
    );

    // 2. `SignalPeptide -> AffinityTag -> Protease -> Target` (IgK-His6-TEV-Lysozyme, both
    //    direct 1-aa `D` spacer and 8-aa `pSecTag2`-like polylinker): cleaving at TEV MUST
    //    preserve BOTH `SignalPeptide` and `HisTag` non-overlapping in `detected_tags`.
    for (label, spacer) in [("short_D_spacer", "D"), ("polylinker_8aa", "DAAQPARR")] {
        let construct_str = format!("METDTLLLWVLLLWVPGSTG{spacer}HHHHHHSSGENLYFQG{lysozyme}");
        let construct = parse_seq(&construct_str);
        let prof = evaluate_cleavage_and_mature_profile_with_sp(
            full(&construct),
            ConstructCompartmentIntent::Secreted,
            crate::biophysics::SignalPeptideOverride::curated_with_end(true, 20),
        );
        let kinds: Vec<(TagTerminus, TerminalTagKind)> = prof
            .detected_tags
            .iter()
            .map(|t| (t.terminus, t.kind))
            .collect();
        assert_eq!(
            kinds,
            vec![
                (TagTerminus::NTerm, TerminalTagKind::SignalPeptide),
                (TagTerminus::NTerm, TerminalTagKind::HisTag),
            ],
            "{label}: SP -> His6 -> TEV -> Target must preserve both SignalPeptide and HisTag: {:?}",
            prof.detected_tags
        );
        assert!(
            prof.detected_tags[0].span.end_1based() < prof.detected_tags[1].span.start_1based(),
            "{label}: SignalPeptide and HisTag spans must not overlap: {:?}",
            prof.detected_tags
        );
        assert_eq!(prof.n_protease_site.as_deref(), Some("TEV (ENLYFQ↓X)"));
        assert_eq!(prof.c_protease_site, None);
        let expected_tev_cut = 20 + spacer.len() + 6 + 3 + 6;
        assert_eq!(
            prof.cleavage_pos.map(ConstructPos1::get),
            Some(u16::try_from(expected_tev_cut).unwrap())
        );
        assert_eq!(
            prof.mature_span.map(|s| s.start_1based()),
            Some(u16::try_from(expected_tev_cut + 1).unwrap())
        );
        assert_eq!(
            prof.target_core_span.map(|s| s.start_1based()),
            Some(u16::try_from(expected_tev_cut + 2).unwrap())
        );
    }
}

#[test]
fn rw6_cterm_protease_requires_downstream_tag_except_sortase_and_preserves_builtin_fusions() {
    use crate::biophysics::{
        BuiltInFusionTagKind, FusionTagTerminus, ProteaseSiteStatus, detect_builtin_fusion_tag,
        scan_terminal_engineering_cassettes,
    };

    // 1. His6-TEV-GFP with internal ENLYFQS 8 aa before native GFP C-term GMDELYK (NO C-tag):
    //    MUST NOT promote internal ENLYFQS to a C-term TEV cleavage cassette (`RW-6`).
    let gfp_with_internal_tev = concat!(
        "MGSSHHHHHHSSGENLYFQS",
        "VSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
        "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
        "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAG",
        "ENLYFQS",
        "GMDELYK"
    );
    let seq_internal = parse_seq(gfp_with_internal_tev);
    let scan_internal = scan_terminal_engineering_cassettes(&seq_internal, None);
    assert_eq!(
        scan_internal.c_protease,
        ProteaseSiteStatus::None,
        "Internal ENLYFQS near untagged C-terminus must NOT classify as C-term TEV: {scan_internal:?}"
    );
    let prof_internal = evaluate_cleavage_and_mature_profile(
        full(&seq_internal),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(prof_internal.c_cleavage_pos, None);
    assert_eq!(
        prof_internal.n_protease_site.as_deref(),
        Some("TEV (ENLYFQ↓X)")
    );
    assert_eq!(prof_internal.c_protease_site, None);
    assert_eq!(
        prof_internal.mature_span.map(|s| s.end_1based()),
        Some(u16::try_from(seq_internal.len()).unwrap())
    );

    // 2. Negative blocked C-protease (`ENLYFQP` 8 aa before untagged C-term) must NOT classify
    //    as blocked C-term TEV, whereas with a downstream `HHHHHH` C-tag it MUST classify as Blocked.
    let gfp_blocked_no_tag = gfp_with_internal_tev.replace("ENLYFQSGMDELYK", "ENLYFQPGMDELYK");
    let scan_blk_no_tag =
        scan_terminal_engineering_cassettes(&parse_seq(&gfp_blocked_no_tag), None);
    assert_eq!(scan_blk_no_tag.c_protease, ProteaseSiteStatus::None);

    let gfp_blocked_with_tag = format!("{gfp_blocked_no_tag}HHHHHH");
    let scan_blk_with_tag =
        scan_terminal_engineering_cassettes(&parse_seq(&gfp_blocked_with_tag), None);
    assert!(
        scan_blk_with_tag.c_protease.is_blocked(),
        "Blocked ENLYFQP followed by C-term His6 MUST still classify as blocked C-term TEV: {scan_blk_with_tag:?}"
    );

    // 3. Tagless C-term Sortase A (`LPETG`) remains valid without a downstream C-tag.
    let sortase_seq = parse_seq(concat!(
        "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
        "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
        "LPETGGG"
    ));
    let prof_srt = evaluate_cleavage_and_mature_profile(
        full(&sortase_seq),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        prof_srt
            .c_protease_site
            .as_deref()
            .is_some_and(|s| s.contains("Sortase A")),
        "Tagless C-term Sortase A must remain detected: {prof_srt:?}"
    );
    assert_eq!(prof_srt.n_protease_site, None);
    assert!(prof_srt.c_cleavage_pos.is_some());

    // 4. Large C-term built-in fusions (`Cargo-TEV-MBP`, `Cargo-TEV-GST`) continue to detect C-term TEV.
    let cargo = "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL";
    let gst = concat!(
        "MSPILGYWKIKGLVQPTRLLLEYLEEKYEEHLYERDEGDKWRNKKFELGLEFPNLPYYIDGDVKLTQSMAIIRYIADKHN",
        "MLGGCPKERAEISMLEGAVLDIRYGVSRIAYSKDFETLKVDFLSKLPEMLKMFEDRLCHKTYLNGDHVTHPDFMLYDALD",
        "VVLYMDPMCLDAFPKLVCFKKRIEAIPQIDKYLKSSKYIAWPLQGWQATFGGGDHPPK"
    );
    let mbp = concat!(
        "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEIT",
        "PDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPL",
        "IAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKV",
        "NYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAAT",
        "MENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTRITK"
    );
    for (expected_kind, partner) in [
        (BuiltInFusionTagKind::Gst, gst),
        (BuiltInFusionTagKind::Mbp, mbp),
    ] {
        let fusion = parse_seq(&format!("{cargo}ENLYFQS{partner}"));
        let hit = detect_builtin_fusion_tag(
            full(&fusion),
            crate::biophysics::SignalPeptideOverride::Predicted,
        )
        .expect("large C-term fusion must detect");
        assert_eq!(hit.terminus, FusionTagTerminus::CTerm);
        assert_eq!(hit.kind, expected_kind);
        assert_eq!(hit.protease_label, "TEV (ENLYFQ↓X)");
    }
}

#[test]
fn rw8_attached_solubility_enhancer_ssot_covers_all_nine_enhancers_and_excludes_others() {
    let enhancers = [
        (TerminalTagKind::Mbp, "MBP"),
        (TerminalTagKind::Sumo, "SUMO"),
        (TerminalTagKind::Gst, "GST"),
        (TerminalTagKind::TrxA, "TrxA"),
        (TerminalTagKind::NusA, "NusA"),
        (TerminalTagKind::Gb1, "GB1"),
        (TerminalTagKind::Zz, "ZZ"),
        (TerminalTagKind::DsbA, "DsbA"),
        (TerminalTagKind::DsbC, "DsbC"),
    ];
    for (kind, expected_label) in enhancers {
        assert!(kind.is_solubility_enhancer());
        let profile = CleavageMatureProfileDto {
            detected_tags: vec![DetectedTerminalTagDto {
                kind,
                terminus: TagTerminus::NTerm,
                span: ConstructSpan1::from_raw_1based(1, 50).unwrap(),
            }],
            ..CleavageMatureProfileDto::default()
        };
        assert_eq!(profile.attached_solubility_enhancer(), Some(expected_label));
    }
    let non_enhancers = [
        TerminalTagKind::HisTag,
        TerminalTagKind::StrepTagIi,
        TerminalTagKind::Flag,
        TerminalTagKind::SignalPeptide,
        TerminalTagKind::HaloTag,
        TerminalTagKind::Snap,
        TerminalTagKind::SpyCatcher,
        TerminalTagKind::AviTag,
        TerminalTagKind::CTag,
    ];
    for kind in non_enhancers {
        assert!(!kind.is_solubility_enhancer());
        let profile = CleavageMatureProfileDto {
            detected_tags: vec![DetectedTerminalTagDto {
                kind,
                terminus: TagTerminus::NTerm,
                span: ConstructSpan1::from_raw_1based(1, 10).unwrap(),
            }],
            ..CleavageMatureProfileDto::default()
        };
        assert_eq!(profile.attached_solubility_enhancer(), None);
    }
    assert_eq!(
        CleavageMatureProfileDto::default().attached_solubility_enhancer(),
        None
    );
}

#[test]
fn rm144_expression_host_niche_parse_and_resolution_matrix() {
    use ConstructCompartmentIntent::{Cytosolic, Membrane, Secreted};
    use EffectiveExpressionHost as Eff;
    use ExpressionHost as Host;

    assert_eq!(std::mem::size_of::<ExpressionHost>(), 1);
    assert_eq!(std::mem::size_of::<Option<ExpressionHost>>(), 1);
    assert_eq!(std::mem::size_of::<EffectiveExpressionHost>(), 1);
    assert_eq!(std::mem::size_of::<Option<EffectiveExpressionHost>>(), 1);

    assert_eq!(ExpressionHost::parse_strict(None), Ok(None));
    assert_eq!(ExpressionHost::parse_strict(Some("  ")), Ok(None));
    for (raw, expected) in [
        (" e_coli ", ExpressionHost::EColi),
        ("mammalian", ExpressionHost::Mammalian),
        ("insect", ExpressionHost::Insect),
        ("yeast", ExpressionHost::Yeast),
    ] {
        assert_eq!(ExpressionHost::parse_strict(Some(raw)), Ok(Some(expected)));
        assert_eq!(expected.as_str(), raw.trim().to_ascii_lowercase());
    }
    for bad in [
        "auto",
        "AUTO",
        "ecoli",
        "e-coli",
        "cho",
        "sf9",
        "periplasmic",
        "yeast_pichia",
    ] {
        assert!(
            ExpressionHost::parse_strict(Some(bad)).is_err(),
            "invalid host token {bad:?} must fail closed"
        );
    }

    // Verify complete Option<ExpressionHost> x ConstructCompartmentIntent resolution matrix
    for host in [
        None,
        Some(Host::EColi),
        Some(Host::Mammalian),
        Some(Host::Insect),
        Some(Host::Yeast),
    ] {
        for intent in [Cytosolic, Secreted, Membrane] {
            let eff = Host::resolve_effective_opt(host);
            let expected = match host {
                None => Eff::Unspecified,
                Some(Host::EColi) => Eff::EColi,
                Some(Host::Mammalian) => Eff::Mammalian,
                Some(Host::Insect) => Eff::Insect,
                Some(Host::Yeast) => Eff::Yeast,
            };
            assert_eq!(eff, expected, "resolve_effective_opt({host:?})");
            assert_eq!(
                eff.runs_ecoli_protein_sol(intent),
                intent == Cytosolic && eff == Eff::EColi
            );
            assert_eq!(eff.has_eukaryotic_er_ost(), eff.is_eukaryotic());
        }
    }
}

#[test]
fn rm144_ndegron_host_conditioned_helpers() {
    use super::super::n_degron::{NDegronAuditDto, NDegronPathway, evaluate_n_degron_audit};

    // Pro/N-degron (GID4) is eukaryotic-only -> EColi treats as stable, Mammalian treats as risk.
    let pro_seq = parse_seq("PAAAAAAAAAAAAAAA");
    let nd_pro: NDegronAuditDto = evaluate_n_degron_audit(&pro_seq);
    assert_eq!(
        nd_pro.eukaryotic_direct.pathway,
        NDegronPathway::EukGid4Proline
    );
    assert!(!nd_pro.is_direct_destabilizing_for_host(EffectiveExpressionHost::EColi));
    assert!(nd_pro.is_direct_destabilizing_for_host(EffectiveExpressionHost::Mammalian));
    assert_eq!(
        nd_pro.compact_summary_token_for_host(EffectiveExpressionHost::EColi),
        "P:stable"
    );
    assert_eq!(
        nd_pro.compact_summary_token_for_host(EffectiveExpressionHost::Mammalian),
        "P:destabilizing"
    );
    assert_eq!(
        nd_pro.compact_summary_token_for_host(EffectiveExpressionHost::Unspecified),
        "P:destabilizing_euk"
    );

    // Arg/N-degron secondary Asp is eukaryotic ATE1-only; Phe is conserved ClpS + UBR.
    let asp_seq = parse_seq("DAAAAAAAAAAAAAAA");
    let nd_asp = evaluate_n_degron_audit(&asp_seq);
    assert!(!nd_asp.is_direct_destabilizing_for_host(EffectiveExpressionHost::EColi));
    assert!(nd_asp.is_direct_destabilizing_for_host(EffectiveExpressionHost::Yeast));
    assert_eq!(
        nd_asp.compact_summary_token_for_host(EffectiveExpressionHost::EColi),
        "D:stable"
    );

    let phe_seq = parse_seq("FAAAAAAAAAAAAAAA");
    let nd_phe = evaluate_n_degron_audit(&phe_seq);
    assert!(nd_phe.is_direct_destabilizing_for_host(EffectiveExpressionHost::EColi));
    assert!(nd_phe.is_direct_destabilizing_for_host(EffectiveExpressionHost::Mammalian));
    let rem_ecoli = nd_phe
        .format_cleaved_neo_nterm_remediation_for_host(Some("TEV"), EffectiveExpressionHost::EColi);
    assert!(rem_ecoli.contains("ClpS") && !rem_ecoli.contains("GID4"));
    let rem_mam = nd_phe.format_cleaved_neo_nterm_remediation_for_host(
        Some("TEV"),
        EffectiveExpressionHost::Mammalian,
    );
    assert!(
        rem_mam.contains("Arg/N-end rule")
            && rem_mam.contains("in vitro")
            && !rem_mam.contains("ClpS")
    );
    let uninit_ecoli =
        nd_phe.format_uninitiated_risk_message_for_host(EffectiveExpressionHost::EColi);
    assert!(uninit_ecoli.contains("E. coli") && !uninit_ecoli.contains("Eukaryotic"));
    let non_cleaved_mam =
        nd_pro.format_non_cleaved_remediation_for_host(EffectiveExpressionHost::Mammalian);
    assert!(non_cleaved_mam.is_some_and(|s| s.contains("GID4")
        && !s.contains("ENLYFQ|SA")
        && !s.contains("ENLYFQ|GS")
        && !s.contains("ClpS")));
}

#[test]
fn pr2_rw1_blocked_sumo_ggp_and_downstream_superseding() {
    use super::{CleavageMechanism, EngineeredProteaseKind};

    const SMT3: &str = "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";
    const KRAS_CORE: &str = "TEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK";
    const UBQ_P: &str =
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGP";

    // 1. Built-in His6-SUMO-P-KRAS (no .pdom, large_n_fusion_tag=None) -> blocked SUMO GG|P
    let sumo_p_seq = parse_seq(&format!("MHHHHHHSSG{SMT3}P{KRAS_CORE}"));
    let prof_blocked = evaluate_cleavage_and_mature_profile(
        full(&sumo_p_seq),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(prof_blocked.cleavage_pos, None);
    assert_eq!(prof_blocked.mature_span.map(|s| s.start_1based()), Some(1));
    assert!(
        prof_blocked
            .detected_tags
            .iter()
            .any(|t| t.kind == super::super::TerminalTagKind::Sumo)
    );
    let blk = prof_blocked
        .blocked_protease_sites
        .iter()
        .find(|b| b.label.contains("Ulp1"))
        .expect("Blocked SUMO GG|P must emit Ulp1 BlockedProteaseSiteDto");
    assert_eq!(blk.p1_prime, Residue::P);
    let expected_p1_pos = u16::try_from(10 + SMT3.len() + 1).expect("fits u16");
    assert_eq!(blk.motif_span.end_1based() + 1, expected_p1_pos);
    assert_eq!(
        prof_blocked.n_cleavage_mechanism,
        CleavageMechanism::EngineeredTagProtease {
            protease: EngineeredProteaseKind::Ulp1Sumo,
            p1_prime_blocked: true,
        }
    );

    // 2. Divergent SUMO ortholog (3-aa C-terminal shift before EQIGG|P) within ±4 window still caught
    let smt3_div = format!("{}AAAEQIGG", &SMT3[..SMT3.len() - 5]);
    let div_seq = parse_seq(&format!("MHHHHHHSSG{smt3_div}P{KRAS_CORE}"));
    let prof_div =
        evaluate_cleavage_and_mature_profile(full(&div_seq), ConstructCompartmentIntent::Cytosolic);
    assert!(
        prof_div
            .blocked_protease_sites
            .iter()
            .any(|b| b.label.contains("Ulp1") && b.p1_prime == Residue::P)
    );

    // 3. Standalone His6-SUMO-P-TEV-KRAS (large_n_fusion_tag=None) must NOT emit false-positive
    //    blocked SUMO site because downstream TEV supersedes it.
    let sumo_p_tev_seq = parse_seq(&format!("MHHHHHHSSG{SMT3}PGGGGSENLYFQG{KRAS_CORE}"));
    let prof_superseded = evaluate_cleavage_and_mature_profile(
        full(&sumo_p_tev_seq),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(
        prof_superseded
            .blocked_protease_sites
            .iter()
            .all(|b| !b.label.contains("Ulp1"))
    );

    // 4. Native polyubiquitin LRLRGG|P must NOT trigger false-positive SUMO block
    let ubq_seq = parse_seq(&format!("{UBQ_P}{KRAS_CORE}"));
    let prof_ubq =
        evaluate_cleavage_and_mature_profile(full(&ubq_seq), ConstructCompartmentIntent::Cytosolic);
    assert!(prof_ubq.blocked_protease_sites.is_empty());
}

#[test]
fn pr2_rw8_cleavage_mechanism_sp1_blocked_tev_and_crop_rebase() {
    use super::{
        CleavageEvalOptions, CleavageMechanism, EngineeredProteaseKind, LargeFusionCleavageStatus,
        LargeFusionTagHit,
    };

    const KRAS_CORE: &str = "TEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK";

    // 1. Uninitiated Q-starting construct with blocked TEV -> p1_prime_blocked=true, cleavage_pos=None
    let q_blocked_tev = parse_seq(&format!("QHHHHHHGGSENLYFQP{KRAS_CORE}"));
    let prof_q_blk = evaluate_cleavage_and_mature_profile(
        full(&q_blocked_tev),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(prof_q_blk.cleavage_pos, None);
    assert!(prof_q_blk.nt_pyroglutamate_risk);
    assert_eq!(
        prof_q_blk.n_cleavage_mechanism,
        CleavageMechanism::EngineeredTagProtease {
            protease: EngineeredProteaseKind::Tev,
            p1_prime_blocked: true,
        }
    );

    // 2. Secreted native Signal Peptidase I -> EndogenousSignalPeptidase
    let ins_raw = parse_seq(
        "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN",
    );
    let prof_sp =
        evaluate_cleavage_and_mature_profile(full(&ins_raw), ConstructCompartmentIntent::Secreted);
    assert_eq!(
        prof_sp.n_cleavage_mechanism,
        CleavageMechanism::EndogenousSignalPeptidase
    );

    // 3. for_cropped_slice rebases and drops BlockedProtease accurately (including P2'=Pro bounds)
    let blk_opts = CleavageEvalOptions {
        large_n_fusion_tag: Some(LargeFusionTagHit {
            kind: super::super::TerminalTagKind::Sumo,
            tag_span: ConstructSpan1::from_raw_1based(11, 108).unwrap(),
            protease_label: "Ulp1 (SUMO GG↓X)",
            scissile_cut: 108,
            motif_recognition_end: 109,
            cleavage_status: LargeFusionCleavageStatus::BlockedProtease {
                motif_span: ConstructSpan1::from_raw_1based(105, 108).unwrap(),
                p1_prime: Residue::P,
            },
        }),
        ..CleavageEvalOptions::default()
    };
    let kept = blk_opts.for_cropped_slice(10, 260, 260);
    assert_eq!(
        kept.large_n_fusion_tag.map(|h| h.cleavage_status),
        Some(LargeFusionCleavageStatus::BlockedProtease {
            motif_span: ConstructSpan1::from_raw_1based(95, 98).unwrap(),
            p1_prime: Residue::P,
        })
    );
    let dropped = blk_opts.for_cropped_slice(108, 260, 260);
    assert!(dropped.large_n_fusion_tag.is_none());

    // Non-canonical HRV-3C LEVLFQ|AP (P1'=A at 0-based 224, P2'=P at 0-based 225, recognition_end=226):
    // a C-terminal crop cutting between A and P (crop_e0 = 225) must drop the Blocked status.
    let hrv_ap_opts = CleavageEvalOptions {
        large_n_fusion_tag: Some(LargeFusionTagHit {
            kind: super::super::TerminalTagKind::Gst,
            tag_span: ConstructSpan1::from_raw_1based(1, 218).unwrap(),
            protease_label: "HRV-3C (LEVLFQ↓GP)",
            scissile_cut: 224,
            motif_recognition_end: 226,
            cleavage_status: LargeFusionCleavageStatus::BlockedProtease {
                motif_span: ConstructSpan1::from_raw_1based(219, 224).unwrap(),
                p1_prime: Residue::A,
            },
        }),
        ..CleavageEvalOptions::default()
    };
    assert!(
        hrv_ap_opts
            .for_cropped_slice(0, 225, 300)
            .large_n_fusion_tag
            .is_none(),
        "C-terminal crop excising P2'=Pro on LEVLFQ|AP must drop BlockedProtease"
    );
    assert_eq!(
        hrv_ap_opts
            .for_cropped_slice(0, 226, 300)
            .large_n_fusion_tag
            .map(|h| h.cleavage_status),
        Some(LargeFusionCleavageStatus::BlockedProtease {
            motif_span: ConstructSpan1::from_raw_1based(219, 224).unwrap(),
            p1_prime: Residue::A,
        })
    );
}

#[test]
fn cleavage_mature_profile_emits_reduced_a280_only_when_proven_disulfides_differ() {
    // Without 3D disulfide proof (proven_disulfide_pairs == 0), Secreted intent MUST stay reduced
    // (zero DefaultByIntent guessing; INV-W1-REDOX-SSOT-1).
    let cys_rich = parse_seq("MAWYGCKLMDCPQRSTVWY");
    let comp_cys = AaComposition::from_residues(&cys_rich);
    let red = compute_molar_extinction_280_with_disulfides(
        &comp_cys,
        ConstructCompartmentIntent::Cytosolic,
        1,
    );
    let ox_unproven = compute_molar_extinction_280_with_disulfides(
        &comp_cys,
        ConstructCompartmentIntent::Secreted,
        0,
    );
    let ox_proven = compute_molar_extinction_280_with_disulfides(
        &comp_cys,
        ConstructCompartmentIntent::Secreted,
        1,
    );
    assert_eq!(ox_unproven, red);
    assert_eq!(
        compute_optional_reduced_molar_extinction_280_with_disulfides(
            &comp_cys,
            ConstructCompartmentIntent::Secreted,
            0,
        ),
        None
    );
    assert_eq!(
        compute_optional_reduced_molar_extinction_280_with_disulfides(
            &comp_cys,
            ConstructCompartmentIntent::Secreted,
            1,
        ),
        Some(red)
    );
    assert_eq!(ox_proven - red, 125);
    // Cytosolic intent always reports reduced A280 regardless of proven_disulfide_pairs -> None.
    assert_eq!(
        compute_optional_reduced_molar_extinction_280_with_disulfides(
            &comp_cys,
            ConstructCompartmentIntent::Cytosolic,
            1,
        ),
        None
    );
    // Single-Cys secreted cargo clamps proven pairs to floor(1/2) == 0 -> None.
    let one_cys = parse_seq("MAWYGCKLMDPQRSTVWY");
    let comp_one = AaComposition::from_residues(&one_cys);
    assert_eq!(
        compute_optional_reduced_molar_extinction_280_with_disulfides(
            &comp_one,
            ConstructCompartmentIntent::Secreted,
            1,
        ),
        None
    );
}

#[test]
fn cleavage_mature_profile_mw_and_a280_are_strictly_reduced_across_intents() {
    // Mature BPTI (58 aa, 6 Cys): under INV-W15A-REDUCED-TIER1-PHYSICS-1, Tier-1 cleavage
    // profile MW, A280, pI, and charge are strictly reduced across all intents.
    let bpti = parse_seq("RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA");
    let bpti_comp = AaComposition::from_residues(&bpti);
    let reduced_mw = round_2dp(bpti_comp.molecular_weight_da());
    let reduced_a280 = bpti_comp.extinction_coeff_280_reduced();

    let prof_cyto =
        evaluate_cleavage_and_mature_profile(full(&bpti), ConstructCompartmentIntent::Cytosolic);
    let prof_sec =
        evaluate_cleavage_and_mature_profile(full(&bpti), ConstructCompartmentIntent::Secreted);
    let prof_mem =
        evaluate_cleavage_and_mature_profile(full(&bpti), ConstructCompartmentIntent::Membrane);

    for prof in [&prof_cyto, &prof_sec, &prof_mem] {
        assert_eq!(prof.expressed_mw_da, Some(reduced_mw));
        assert_eq!(prof.mature_mw_da, Some(reduced_mw));
        assert_eq!(prof.expressed_a280_molar, reduced_a280);
        assert_eq!(prof.mature_a280_molar, reduced_a280);
        assert_eq!(
            prof.mature_pi.expect("mature pi").to_bits(),
            prof_cyto.mature_pi.expect("cyto mature pi").to_bits()
        );
        assert_eq!(
            prof.mature_charge_ph74.expect("mature z74").to_bits(),
            prof_cyto
                .mature_charge_ph74
                .expect("cyto mature z74")
                .to_bits()
        );
    }

    // RCA-10b: cleavage_profile pI/charge fail closed on B/Z/X/O, while cleaved tag-only X
    // abstains on expressed_{pi,charge_ph74} and stays exact on canonical mature_{pi,charge_ph74}.
    let tag_x_canonical_cargo = parse_seq("MGSSHHHHHHXENLYFQGMQIFVKTLTGKTITLEVEPSDTIENVKAKIQD");
    let prof_tag_x = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::full_length(&tag_x_canonical_cargo),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert!(prof_tag_x.expressed_pi.is_none());
    assert!(prof_tag_x.expressed_charge_ph74.is_none());
    assert!(prof_tag_x.mature_pi.is_some());
    assert!(prof_tag_x.mature_charge_ph74.is_some());
    let mature_span = prof_tag_x.mature_span.expect("cleaved mature span");
    let mature_res = &tag_x_canonical_cargo
        [usize::from(mature_span.start_1based() - 1)..usize::from(mature_span.end_1based())];
    let mature_buf = evaluate_isoelectric_buffer_audit(mature_res).expect("canonical mature");
    assert_eq!(
        prof_tag_x.mature_pi.expect("mature pi").to_bits(),
        mature_buf.active_pi.to_bits()
    );
    assert_eq!(
        prof_tag_x.mature_charge_ph74.expect("mature z74").to_bits(),
        mature_buf.net_charge_ph74.to_bits()
    );

    for amb in ['B', 'Z', 'X', 'O'] {
        let amb_seq = parse_seq(&format!("MQIFVKTLTG{amb}TITLEVEPSDTIENVKAKIQD"));
        let prof_amb = evaluate_cleavage_and_mature_profile(
            PolypeptideSlice::full_length(&amb_seq),
            ConstructCompartmentIntent::Cytosolic,
        );
        assert!(prof_amb.expressed_pi.is_none(), "amb {amb} expressed_pi");
        assert!(
            prof_amb.expressed_charge_ph74.is_none(),
            "amb {amb} expressed_charge_ph74"
        );
        assert!(prof_amb.mature_pi.is_none(), "amb {amb} mature_pi");
        assert!(
            prof_amb.mature_charge_ph74.is_none(),
            "amb {amb} mature_charge_ph74"
        );
    }

    let exact_mass = crate::biophysics::compute_construct_exact_mass_profile(
        crate::biophysics::ConstructExactMassInput {
            expressed_residues: &bpti,
            mature_residues: None,
            has_n_cleavage: false,
            map_outcome: None,
            nt_pyroglutamate_risk: false,
        },
    )
    .expect("exact mass profile");
    let exp_mw = prof_sec.expressed_mw_da.expect("expressed mw");
    let mat_mw = prof_sec.mature_mw_da.expect("mature mw");
    assert!(
        (f64::from(exp_mw) - exact_mass.expressed.average_da).abs() <= 0.01,
        "expressed_mw_da ({exp_mw}) must match exact_mass.expressed.average_da ({}) within 0.01 Da",
        exact_mass.expressed.average_da
    );
    assert_eq!(exp_mw.to_bits(), mat_mw.to_bits());
}

#[test]
fn wave5b_mass_honesty_abstains_on_ambiguous_bzjx_and_keeps_sec_pyl() {
    for amb in ['B', 'Z', 'J', 'X'] {
        let raw = format!("MACDEFGHIKLMN{amb}PQRSTVWY");
        let seq = parse_seq(&raw);
        let prof =
            evaluate_cleavage_and_mature_profile(full(&seq), ConstructCompartmentIntent::Cytosolic);
        assert_eq!(
            prof.expressed_mw_da, None,
            "ambiguous '{amb}' must abstain on expressed_mw_da"
        );
        assert_eq!(
            prof.mature_mw_da, None,
            "ambiguous '{amb}' must abstain on mature_mw_da"
        );
        let wire = serde_json::to_value(&prof).expect("serialize cleavage profile");
        assert!(wire.get("expressed_mw_da").is_none());
        assert!(wire.get("mature_mw_da").is_none());
    }

    // Cleaved N-terminal tag containing 'X' leaves unambiguous mature core with Some(mature_mw_da).
    let tag_x = parse_seq("MHHHHHHXGENLYFQGQACDEFGIKLMNPQRSTVWY");
    let prof_tag_x =
        evaluate_cleavage_and_mature_profile(full(&tag_x), ConstructCompartmentIntent::Cytosolic);
    assert_eq!(prof_tag_x.expressed_mw_da, None);
    assert!(
        prof_tag_x.mature_mw_da.is_some(),
        "cleaved unambiguous mature core must still compute finite mature_mw_da"
    );

    // Selenocysteine (U) and Pyrrolysine (O) retain finite exact average MW.
    let sec_pyl = parse_seq("MACDEFGHIKLMNUPQRSTVWOY");
    let prof_uo =
        evaluate_cleavage_and_mature_profile(full(&sec_pyl), ConstructCompartmentIntent::Cytosolic);
    assert!(prof_uo.expressed_mw_da.is_some_and(f32::is_finite));
    assert!(prof_uo.mature_mw_da.is_some_and(f32::is_finite));
}

#[test]
fn crit6_masked_covalent_complex_pi_bit_exact_monomer_and_coprime_stoichiometry_permutation_invariance()
 {
    // 1. 0.0 ULP bit-identity between AaComposition::masked_ph74_pi_and_charge and
    //    evaluate_covalent_complex_masked_pi_and_charge_ph74 across Trastuzumab LC, Human
    //    Lysozyme, and BPTI (including k > cys_count clamping).
    const TRASTUZUMAB_LC: &str = "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC";
    const HUMAN_LYSOZYME: &str = "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV";
    const BPTI: &str = "RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA";

    for seq_str in [TRASTUZUMAB_LC, HUMAN_LYSOZYME, BPTI] {
        let res = parse_seq(seq_str);
        let comp = AaComposition::from_residues(&res);
        let ci = CovalentChainChargeInput::from_mature_residues(&res).expect("valid charge input");
        for k in 0..=comp.cys_count().saturating_add(2) {
            let (pi_a, z_a) = comp.masked_ph74_pi_and_charge(k);
            let (pi_b, z_b) =
                evaluate_covalent_complex_masked_pi_and_charge_ph74(&[ci], u32::from(k))
                    .expect("single-chain masked result");
            assert_eq!(pi_a.to_bits(), pi_b.to_bits(), "pI ULP mismatch for k={k}");
            assert_eq!(z_a.to_bits(), z_b.to_bits(), "Z74 ULP mismatch for k={k}");
        }
    }

    // Trastuzumab LC reduced pI lies inside [6.90, 7.90], while masking its 2 verified
    // intra-chain disulfides (4 Cys) shifts pI strictly outside [6.90, 7.90].
    let lc_res = parse_seq(TRASTUZUMAB_LC);
    let lc_comp = AaComposition::from_residues(&lc_res);
    let (lc_red_pi, _) = lc_comp.masked_ph74_pi_and_charge(0);
    let (lc_ox_pi, _) = lc_comp.masked_ph74_pi_and_charge(4);
    assert!(
        is_in_ph74_isoelectric_zone(lc_red_pi),
        "Trastuzumab LC reduced pI ({lc_red_pi}) must lie in [6.90, 7.90]"
    );
    assert!(
        !is_in_ph74_isoelectric_zone(lc_ox_pi) && lc_ox_pi > lc_red_pi,
        "Trastuzumab LC oxidized pI ({lc_ox_pi}) must exit [6.90, 7.90] above reduced pI ({lc_red_pi})"
    );

    // 2. Coprime stoichiometry exactness & 0.0 ULP permutation invariance on A2B (w=[2,1],
    //    total_cys=3 -> mask 2 -> 1 free Cys) and A2B3 (w=[2,3], total_cys=5 -> mask 4 -> 1 free Cys).
    let seq_a = parse_seq("MAAAAACDDDDDKKKKKHHHHH");
    let seq_b = parse_seq("GAAAAACEEEEEKKKKKRRRRR");
    let ci_a = CovalentChainChargeInput::from_mature_residues(&seq_a).expect("ci_a");
    let ci_b = CovalentChainChargeInput::from_mature_residues(&seq_b).expect("ci_b");
    assert_eq!((ci_a.free_cys_count, ci_b.free_cys_count), (1, 1));

    // A2B: mask 2 -> exact 1 free Cys remaining, bit-identical across [A2, B1], [B1, A2], and [A, A, B].
    let a2b_ab = evaluate_covalent_complex_masked_pi_and_charge_ph74(
        &[ci_a.with_copy_weight(2), ci_b.with_copy_weight(1)],
        2,
    )
    .expect("A2B [A,B]");
    let a2b_ba = evaluate_covalent_complex_masked_pi_and_charge_ph74(
        &[ci_b.with_copy_weight(1), ci_a.with_copy_weight(2)],
        2,
    )
    .expect("A2B [B,A]");
    let a2b_flat =
        evaluate_covalent_complex_masked_pi_and_charge_ph74(&[ci_a, ci_a, ci_b], 2).expect("flat");
    assert_eq!(a2b_ab.0.to_bits(), a2b_ba.0.to_bits());
    assert_eq!(a2b_ab.1.to_bits(), a2b_ba.1.to_bits());
    assert_eq!(a2b_ab.0.to_bits(), a2b_flat.0.to_bits());
    assert_eq!(a2b_ab.1.to_bits(), a2b_flat.1.to_bits());

    // A2B3: total_cys = 5, mask 4 -> exact 1 free Cys remaining (impossible via per-chain masking
    // before copy_weight multiplication!).
    let a2b3_ab = evaluate_covalent_complex_masked_pi_and_charge_ph74(
        &[ci_a.with_copy_weight(2), ci_b.with_copy_weight(3)],
        4,
    )
    .expect("A2B3 [A,B]");
    let a2b3_ba = evaluate_covalent_complex_masked_pi_and_charge_ph74(
        &[ci_b.with_copy_weight(3), ci_a.with_copy_weight(2)],
        4,
    )
    .expect("A2B3 [B,A]");
    let a2b3_flat =
        evaluate_covalent_complex_masked_pi_and_charge_ph74(&[ci_a, ci_a, ci_b, ci_b, ci_b], 4)
            .expect("A2B3 flat");
    assert_eq!(a2b3_ab.0.to_bits(), a2b3_ba.0.to_bits());
    assert_eq!(a2b3_ab.1.to_bits(), a2b3_ba.1.to_bits());
    assert_eq!(a2b3_ab.0.to_bits(), a2b3_flat.0.to_bits());
    assert_eq!(a2b3_ab.1.to_bits(), a2b3_flat.1.to_bits());

    // 3. Empty and zero-weight inputs return None (fail-safe).
    assert_eq!(
        evaluate_covalent_complex_masked_pi_and_charge_ph74(&[], 0),
        None
    );
    assert_eq!(
        evaluate_covalent_complex_masked_pi_and_charge_ph74(&[ci_a.with_copy_weight(0)], 1),
        None
    );
}
