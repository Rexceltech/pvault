use super::super::*;
use super::fixtures::{build_wave6_p3d_vault_chain, cspan};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    evaluate_isoelectric_buffer_audit,
};
use pvault_core::types::{ConstructPos1, Residue, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

/// *E. coli* mature `MalE` / MBP (`P0AEX9` aa 27..396, 370 aa).
const CANONICAL_MBP: &str = concat!(
    "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEIT",
    "PDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPL",
    "IAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKV",
    "NYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAAT",
    "MENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTRITK"
);

/// *S. cerevisiae* Smt3 / SUMO (`Q12306` aa 1..98, 98 aa).
const CANONICAL_SUMO: &str = "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG";

/// Canonical `eGFP` (239 aa).
const CANONICAL_EGFP: &str = concat!(
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
    "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
    "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
);

/// Canonical T4 lysozyme target cargo (164 aa).
const CANONICAL_T4L: &str = concat!(
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILR",
    "NAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDA",
    "YKNL"
);

/// Synthetic unrelated C-terminal demethylase tail attached to `UPI0023674191` MBP plasmid.
const UNIPARC_DEMETHYLASE_TAIL: &str = concat!(
    "MRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMNRTVKLDQPHWFYCASMN",
    "PQWERTYASDFGHKLMNPQWERTYASDFGHKLMNPQWERTYASDFGHKLMNPQWERTYASDFGHKLMNP",
    "LKHGFDSAYTREWQPLKHGFDSAYTREWQPLKHGFDSAYTREWQPLKHGFDSAYTREWQP"
);

/// Canonical secretory signal peptide (`hIL-2` leader, 20 aa).
const SECRETORY_SP_20: &str = "MYRMQLLSCIALSLALVTNS";

fn build_service_with_stockholm_and_p3d(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<pvault_storage::p3d::P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join("wave2a.pvault");
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("wave2a.p3d");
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

fn mutate_ascii_seq(base: &str, muts: &[(usize, u8)]) -> String {
    let mut bytes = base.as_bytes().to_vec();
    for &(pos0, aa) in muts {
        bytes[pos0] = aa;
    }
    String::from_utf8(bytes).expect("ascii")
}

fn build_deep_polymorphic_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    use std::fmt::Write as _;
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVIL";
    let base_bytes = centroid_seq.as_bytes();
    for row in 1..=14usize {
        let mut s = base_bytes.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if protected_cols0.contains(&col) {
                continue;
            }
            if (col + row) % 3 == 0 {
                let idx = (col + row * 5) % alts.len();
                let cand = if alts[idx] == *slot {
                    alts[(idx + 1) % alts.len()]
                } else {
                    alts[idx]
                };
                *slot = cand;
            }
        }
        let s_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "{fam_id}_HOM_{row:02} {s_str}");
    }
    sto.push_str("//\n");
    sto
}

fn parse_mutation_token_1based(tok: &str) -> Option<(u8, u16, u8)> {
    let bytes = tok.trim().as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    let pos1 = tok.trim()[1..bytes.len() - 1].parse::<u16>().ok()?;
    Some((bytes[0], pos1, bytes[bytes.len() - 1]))
}

fn assert_translated_rescue_surface_and_variants(
    ch: &ChainViabilityDto,
    expressed_str: &str,
    prefix: &str,
    cargo_offset0: u16,
) {
    let expressed_bytes = expressed_str.as_bytes();
    let surf = ch.surface_audit.as_ref().expect("GFP 3D surface audit");
    assert!(
        !surf.exposed_free_cysteines.is_empty(),
        "GFP cargo must report exposed free Cys in 3D"
    );
    for cys in &surf.exposed_free_cysteines {
        let pos1 = cys.residue_1based.get();
        assert!(
            pos1 > cargo_offset0,
            "Exposed free Cys {pos1} must be shifted past cleaved MBP tag ({cargo_offset0})"
        );
        assert_eq!(
            expressed_bytes[usize::from(pos1 - 1)],
            b'C',
            "Translated Cys position {pos1} must index 'C' in expressed construct"
        );
    }
    if let Some(rescue) = ch.construct_rescue.as_ref() {
        for m in &rescue.pross_rescue_mutations {
            let pos1 = m.position_1based.get();
            assert!(
                pos1 > cargo_offset0,
                "PROSS mutation {pos1} must never land inside cleaved MBP tag"
            );
            assert_eq!(
                expressed_bytes[usize::from(pos1 - 1)],
                u8::try_from(m.wt_aa).expect("ascii"),
                "Translated PROSS wt_aa must match expressed sequence at {pos1}"
            );
        }
        for patch in &rescue.serp_patches {
            assert!(
                patch.span.start_1based() > cargo_offset0,
                "SERp patch span {:?} must be shifted past cleaved MBP tag",
                patch.span
            );
            for tok in &patch.suggested_substitutions {
                let (wt, pos1, _) = parse_mutation_token_1based(tok).expect("valid mut token");
                assert!(pos1 > cargo_offset0);
                assert_eq!(expressed_bytes[usize::from(pos1 - 1)], wt);
            }
        }
    }
    for var in &ch.recommended_variants {
        if matches!(
            var.variant_id.as_str(),
            "cys_scrubbed" | "pross_conservative" | "serp_crystallography"
        ) {
            assert_eq!(var.sequence.len(), expressed_str.len());
            assert_eq!(
                &var.sequence.as_bytes()[..prefix.len()],
                prefix.as_bytes(),
                "Variant '{}' must NEVER mutate any residue inside cleaved MBP tag",
                var.variant_id
            );
            for m in &var.mutations_applied {
                let pos1 = m.expressed_pos.get();
                let wt = m.wt.to_ascii_upper();
                let tgt = m.alt.to_ascii_upper();
                assert!(pos1 > cargo_offset0);
                assert_eq!(expressed_bytes[usize::from(pos1 - 1)], wt);
                assert_eq!(var.sequence.as_bytes()[usize::from(pos1 - 1)], tgt);
            }
        }
    }
}

#[test]
fn wave2a_his6_mbp_tev_gfp_bifurcates_without_pdom_and_translates_all_coords() {
    let tmp = tempfile::tempdir().expect("tempdir");

    let gfp_wt = mutate_ascii_seq(
        CANONICAL_EGFP,
        &[
            (119, b'N'),
            (120, b'L'),
            (121, b'T'),
            (140, b'K'),
            (141, b'E'),
            (142, b'E'),
            (143, b'K'),
            (144, b'E'),
        ],
    );
    let gfp_query = mutate_ascii_seq(&gfp_wt, &[(29, b'W')]);

    // Polluting UniParc MBP-demethylase synthetic plasmid (NO `.pdom` sidecar attached!).
    let mbp_plasmid = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG{UNIPARC_DEMETHYLASE_TAIL}");
    let mbp_plasmid_2 = mutate_ascii_seq(&mbp_plasmid, &[(40, b'V'), (80, b'I')]);
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID UPI0023674191_MBP_Plasmid\nUPI0023674191 {mbp_plasmid}\nUPI0023674192 {mbp_plasmid_2}\n//\n"
    );
    sto.push_str(&build_deep_polymorphic_stockholm_cluster(
        "GFP_Family",
        "P42212",
        &gfp_wt,
        &[29],
    ));

    let gfp_len_u16 = u16::try_from(gfp_wt.len()).expect("len");
    let (_, p3d_gfp) =
        build_wave6_p3d_vault_chain("P42212", &gfp_wt, 1..=gfp_wt.len(), (0, gfp_len_u16));
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, vec![p3d_gfp]);

    let prefix = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG");
    let expressed_str = format!("{prefix}{gfp_query}");
    let cargo_offset0 = u16::try_from(prefix.len()).expect("offset");

    let mut query = ConstructAuditQuery::new(&expressed_str);
    query.intent = ConstructCompartmentIntent::Cytosolic;
    query.include_rescue = true;
    let report = svc.audit_construct(&query).expect("audit His6-MBP-TEV-GFP");
    let ch = &report.chains[0];

    assert_eq!(ch.seq_len, expressed_str.len());
    assert!(
        ch.cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
            && ch
                .cleavage_profile
                .detected_tags
                .iter()
                .any(|t| t.display_string() == "N-term MBP"),
        "Must detect N-term His-tag + N-term MBP without .pdom: {:?}",
        ch.cleavage_profile.detected_tags
    );
    assert_eq!(
        ch.cleavage_profile.protease_site.as_deref(),
        Some("TEV (ENLYFQ↓X)")
    );
    assert!(
        ch.cleavage_profile.expressed_mw_da > 65_000.0
            && ch.cleavage_profile.mature_mw_da < 30_000.0
    );
    assert_eq!(ch.matched_accession.as_deref(), Some("P42212"));
    assert_eq!(ch.family_name.as_deref(), Some("GFP_Family"));
    assert!(
        ch.construct_fitness.is_none(),
        "Unanchored non-exact GFP mutant abstains from raw centroid-delta ΔE unless explicitly anchored"
    );

    let expected_viol_pos = cargo_offset0 + 30;
    assert!(
        ch.violations
            .iter()
            .any(|v| v.query_pos_1based.map(ConstructPos1::get) == Some(expected_viol_pos)),
        "Cargo violation at pos 30 must translate to expressed pos {expected_viol_pos}: {:?}",
        ch.violations
    );
    let wt_aa_30 = gfp_wt.as_bytes()[29] as char;
    assert!(
        ch.template_mutations.iter().any(|m| {
            m.pos_1based.get() == expected_viol_pos
                && m.hgvs_short == format!("{wt_aa_30}{expected_viol_pos}W")
        }),
        "Template mutation must translate to {wt_aa_30}{expected_viol_pos}W: {:?}",
        ch.template_mutations
    );

    assert_translated_rescue_surface_and_variants(ch, &expressed_str, &prefix, cargo_offset0);

    let expected_nglyc_pos = cargo_offset0 + 120;
    assert!(
        ch.putative_nglyc_positions
            .iter()
            .any(|p| p.get() == expected_nglyc_pos),
        "Cargo N-glyc sequon at cargo pos 120 must be retained and translated to {expected_nglyc_pos}: {:?}",
        ch.putative_nglyc_positions
    );
}

#[test]
fn wave2a_his6_sumo_ulp1_and_c_term_target_tev_mbp_bifurcate_cleanly() {
    let tmp = tempfile::tempdir().expect("tempdir");

    let t4l_query = mutate_ascii_seq(CANONICAL_T4L, &[(25, b'W')]);
    let mbp_only_sto =
        format!("# STOCKHOLM 1.0\n#=GF ID MBP_Trap\nMBP_TRAP_01 {CANONICAL_MBP}\n//\n");
    let mut sto = mbp_only_sto;
    sto.push_str(&build_deep_polymorphic_stockholm_cluster(
        "T4L_Family",
        "P00720",
        CANONICAL_T4L,
        &[25],
    ));
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    // (a) N-terminal His6-SUMO-Ulp1-T4L
    let sumo_prefix = format!("MGSSHHHHHHSSG{CANONICAL_SUMO}");
    let sumo_expressed = format!("{sumo_prefix}{t4l_query}");
    let sumo_offset0 = u16::try_from(sumo_prefix.len()).expect("offset");
    let sumo_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&sumo_expressed))
        .expect("audit His6-SUMO-T4L");
    let sumo_ch = &sumo_rep.chains[0];
    assert_eq!(sumo_ch.matched_accession.as_deref(), Some("P00720"));
    assert!(
        sumo_ch
            .cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
            && sumo_ch
                .cleavage_profile
                .detected_tags
                .iter()
                .any(|t| t.display_string() == "N-term SUMO")
    );
    assert_eq!(
        sumo_ch.cleavage_profile.protease_site.as_deref(),
        Some("Ulp1 (SUMO GG↓X)")
    );
    let expected_sumo_viol = sumo_offset0 + 26;
    assert!(
        sumo_ch
            .violations
            .iter()
            .any(|v| v.query_pos_1based.map(ConstructPos1::get) == Some(expected_sumo_viol)),
        "SUMO cargo violation must translate to expressed pos {expected_sumo_viol}: {:?}",
        sumo_ch.violations
    );

    // (b) C-terminal Target-TEV-MBP (`cargo_offset0 == 0`)
    let cterm_expressed = format!("{t4l_query}GGGGSENLYFQG{CANONICAL_MBP}");
    let cterm_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&cterm_expressed))
        .expect("audit Target-TEV-MBP");
    let cterm_ch = &cterm_rep.chains[0];
    let cp = &cterm_ch.cleavage_profile;
    assert_eq!(cterm_ch.matched_accession.as_deref(), Some("P00720"));
    assert!(
        cp.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP"),
        "C-term fusion must report C-term MBP: {:?}",
        cp.detected_tags
    );
    assert_eq!(cp.protease_site.as_deref(), Some("C-term TEV (ENLYFQ↓X)"));
    let expected_c_cut = u16::try_from(t4l_query.len() + "GGGGSENLYFQ".len()).expect("cut");
    assert_eq!(
        cp.c_cleavage_pos.map(ConstructPos1::get),
        Some(expected_c_cut)
    );
    assert_eq!(
        cp.mature_span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, expected_c_cut))
    );
    assert_eq!(
        cp.target_core_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((
            1,
            u16::try_from(t4l_query.len() + "GGGGS".len()).expect("core")
        ))
    );
    assert!(
        cp.expressed_mw_da > 55_000.0 && cp.mature_mw_da < 25_000.0,
        "C-term fusion mature MW ({}) must reflect cleaved T4L, not T4L-MBP ({})",
        cp.mature_mw_da,
        cp.expressed_mw_da
    );
    // Verify buffer_audit ran on post-cleavage mature cargo (`INV-PI-BINARY-CYS-MASK-1` parity)
    let mature_res: Vec<Residue> = cterm_expressed[..usize::from(expected_c_cut)]
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let expected_buf = evaluate_isoelectric_buffer_audit(&mature_res);
    assert_eq!(cp.mature_pi, expected_buf.active_pi);
    assert_eq!(cterm_ch.buffer_audit.active_pi, cp.mature_pi);
    // Verify cargo_offset0 == 0 preserves cargo pos 26 unshifted
    assert!(
        cterm_ch
            .violations
            .iter()
            .any(|v| v.query_pos_1based.map(ConstructPos1::get) == Some(26)),
        "C-term cargo violation must stay at expressed pos 26: {:?}",
        cterm_ch.violations
    );
}

#[test]
fn wave2a_non_fusion_controls_are_never_falsely_stripped() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID MBP_Native\nP0AEX9 {CANONICAL_MBP}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID GFP_Native\nP42212 {CANONICAL_EGFP}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID T4L_Native\nP00720 {CANONICAL_T4L}\n//\n"
    );
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    // 1. Native standalone MBP (no downstream cargo)
    let mbp_rep = svc
        .audit_construct(&ConstructAuditQuery::new(CANONICAL_MBP))
        .expect("audit standalone MBP");
    assert_eq!(
        mbp_rep.chains[0].matched_accession.as_deref(),
        Some("P0AEX9")
    );
    assert!(
        !mbp_rep.chains[0]
            .cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string().contains("MBP")),
        "Standalone native MBP must NOT be flagged as fusion tag"
    );

    // 2. Uncleaved MBP-linker-GFP (no protease site)
    let uncleaved = format!("{CANONICAL_MBP}GGGGSGGGGS{CANONICAL_EGFP}");
    let unc_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&uncleaved))
        .expect("audit uncleaved MBP-GFP");
    assert!(
        !unc_rep.chains[0]
            .cleavage_profile
            .detected_tags
            .iter()
            .any(|t| t.display_string().contains("MBP")),
        "Uncleaved MBP-linker-GFP without protease site must NOT be stripped"
    );

    // 3. Fluorescent reporter fusion eGFP-TEV-T4L (eGFP strictly excluded from fusion panel)
    let egfp_tev_t4l = format!("{CANONICAL_EGFP}GGGGSENLYFQG{CANONICAL_T4L}");
    let gfp_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&egfp_tev_t4l))
        .expect("audit eGFP-TEV-T4L");
    assert_eq!(
        gfp_rep.chains[0].matched_accession.as_deref(),
        Some("P42212"),
        "eGFP-TEV-T4L must NOT strip fluorescent reporter eGFP"
    );
    assert!(gfp_rep.chains[0].cleavage_profile.protease_site.is_none());
}

#[test]
fn wave2a_exogenous_sp_guards_and_windowed_dms_expressed_frame_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut sto =
        build_deep_polymorphic_stockholm_cluster("GFP_Cyto", "P42212", CANONICAL_EGFP, &[29]);
    sto = sto.replacen(
        "#=GF ID GFP_Cyto\n",
        "#=GF ID GFP_Cyto\n#=GS P42212 DE GFP [SUBCELL=cytoplasm]\n",
        1,
    );
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    // 1. Cassette-masked tag-before-SP on fusion (`His6-Thrombin-SP-MBP-TEV-GFP`, Secreted intent)
    let his_sp_mbp_gfp =
        format!("MGSSHHHHHHSSGLVPRGS{SECRETORY_SP_20}{CANONICAL_MBP}GGGGSENLYFQG{CANONICAL_EGFP}");
    let mut sec_q = ConstructAuditQuery::new(&his_sp_mbp_gfp);
    sec_q.intent = ConstructCompartmentIntent::Secreted;
    let sec_rep = svc
        .audit_construct(&sec_q)
        .expect("audit His6-SP-MBP-TEV-GFP");
    assert!(
        sec_rep.chains[0].has_signal_peptide
            && sec_rep.chains[0].signal_peptide_cleavage_pos.is_some(),
        "Cassette-masked expressed SP must promote has_signal_peptide & cleavage_pos"
    );
    assert!(
        sec_rep
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE"),
        "His6-SP-MBP-TEV-GFP under Secreted intent must emit MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE: {:?}",
        sec_rep
            .diagnostics
            .iter()
            .map(|d| &d.code)
            .collect::<Vec<_>>()
    );

    // 2. Exogenous SP on cytosolic fusion (`SP-MBP-TEV-GFP`, Cytosolic intent) must emit
    // SIGNAL_PEPTIDE_IN_CYTOSOLIC without contradictory CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS
    let sp_mbp_gfp = format!("{SECRETORY_SP_20}{CANONICAL_MBP}GGGGSENLYFQG{CANONICAL_EGFP}");
    let cyto_rep = svc
        .audit_construct(&ConstructAuditQuery::new(&sp_mbp_gfp))
        .expect("audit SP-MBP-TEV-GFP");
    assert!(cyto_rep.chains[0].has_signal_peptide);
    assert!(
        cyto_rep
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "SIGNAL_PEPTIDE_IN_CYTOSOLIC"),
        "SP-MBP-TEV-GFP under Cytosolic intent must emit SIGNAL_PEPTIDE_IN_CYTOSOLIC"
    );
    assert!(
        !cyto_rep
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS"),
        "SP-MBP-TEV-GFP must NOT simultaneously emit CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS"
    );

    // 3. Windowed DMS on N-term fusion preserves expressed 1-based construct frame (`INV-DMS-FRAME-PARITY-1`)
    let prefix = format!("MGSSHHHHHHSSG{CANONICAL_MBP}GGGGSENLYFQG");
    let full_fusion = format!("{prefix}{CANONICAL_EGFP}");
    let offset0 = u16::try_from(prefix.len()).expect("offset");
    let mut dms_q = ConstructAuditQuery::new(&full_fusion);
    dms_q.dms_span = Some(cspan(offset0 + 10, offset0 + 25));
    let dms_rep = svc.audit_construct(&dms_q).expect("audit fusion with DMS");
    let dms = dms_rep
        .dms_window
        .as_ref()
        .expect("expressed-frame DMS inside cargo must succeed");
    assert!(dms.evaluated_single_mutants > 0);
    for m in &dms.top_single_mutants {
        let pos = m.construct_pos.expect("construct_pos").get();
        assert!(
            (offset0 + 10..=offset0 + 25).contains(&pos),
            "DMS construct_pos {pos} must live in expressed span {}..={}",
            offset0 + 10,
            offset0 + 25
        );
    }
}

#[test]
fn wave2a_nucleotide_like_short_circuit_has_clean_defaults_and_zero_nul_bytes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sto = format!("# STOCKHOLM 1.0\n#=GF ID GFP_Fam\nP42212 {CANONICAL_EGFP}\n//\n");
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    let dna_62 = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGATGGCCATTGTAATGGGCCGCTG";
    assert_eq!(dna_62.len(), 62);
    let fasta = format!(">cds_62\n{dna_62}");
    let report = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit nucleotide input");
    assert_eq!(report.chains.len(), 1);
    let ch = &report.chains[0];
    assert_eq!(ch.seq_len, 62);
    assert_eq!(ch.status, ConstructPreFlightStatus::Error);
    assert_eq!(
        ch.cleavage_profile.mature_n_degron.recommendation,
        "Skipped: sequence appears to be untranslated nucleotides."
    );
    assert!(ch.cleavage_profile.expressed_pi.abs() < f32::EPSILON);
    assert!(ch.cleavage_profile.mature_pi.abs() < f32::EPSILON);
    assert!(ch.buffer_audit.active_pi.abs() < f32::EPSILON);
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.code.as_str() == "NUCLEOTIDE_LIKE_SEQUENCE"
                && d.severity == ConstructDiagnosticSeverity::Error)
    );

    let nd = &ch.cleavage_profile.mature_n_degron;
    for ch_val in [
        ch.cleavage_profile.neo_n_terminus,
        nd.first_residue,
        nd.penultimate_residue,
        nd.ecoli_direct.exposed_n_terminus,
        nd.eukaryotic_direct.exposed_n_terminus,
        nd.ecoli_post_sumo_flush.exposed_n_terminus,
        nd.eukaryotic_post_sumo_flush.exposed_n_terminus,
    ] {
        assert_ne!(ch_val, '\0', "Short-circuit char fields must never be NUL");
        assert_eq!(ch_val, '-');
    }
    let debug_repr = format!("{report:?}");
    assert!(
        !debug_repr.contains("\\u{0}") && !debug_repr.contains('\0'),
        "Short-circuit report must contain zero NUL characters"
    );
    assert!(
        !debug_repr.contains("Empty construct sequence."),
        "Short-circuit report must not emit misleading empty-sequence prose"
    );
}

#[test]
fn wave2a_short_cargo_c_term_fusions_recover_cleavage_from_n_cassette_collision() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 40-aa and 35-aa miniprotein cargos whose C-junction TEV ends strictly inside the 64-aa
    // N-terminal cassette scan window (`TERMINAL_CASSETTE_SCAN_WINDOW == 64`).
    let cargo_40 = &CANONICAL_T4L[..40];
    let cargo_35 = &CANONICAL_T4L[..35];
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID MiniCargo\nMINI_01 {cargo_40}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID MBP_Trap\nMBP_TRAP {CANONICAL_MBP}\n//\n"
    );
    let svc = build_service_with_stockholm_and_p3d(tmp.path(), &sto, Vec::new());

    // 1. Target(40 aa)-TEV-MBP (TEV ends at pos 47 <= 64)
    let short_plain = format!("{cargo_40}ENLYFQG{CANONICAL_MBP}");
    let rep1 = svc
        .audit_construct(&ConstructAuditQuery::new(&short_plain))
        .expect("audit Target(40)-TEV-MBP");
    let ch1 = &rep1.chains[0];
    let cp1 = &ch1.cleavage_profile;
    assert_eq!(ch1.matched_accession.as_deref(), Some("MINI_01"));
    assert!(
        cp1.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP"),
        "Target(40)-TEV-MBP must report C-term MBP: {:?}",
        cp1.detected_tags
    );
    assert_eq!(cp1.cleavage_pos, None);
    assert_eq!(cp1.c_cleavage_pos.map(ConstructPos1::get), Some(46));
    assert_eq!(cp1.protease_site.as_deref(), Some("C-term TEV (ENLYFQ↓X)"));
    assert_eq!(
        cp1.mature_span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 46))
    );
    assert_eq!(
        cp1.target_core_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 40))
    );
    assert!(cp1.mature_mw_da < 10_000.0 && cp1.expressed_mw_da > 45_000.0);
    assert_eq!(ch1.buffer_audit.active_pi, cp1.mature_pi);

    // 2. His6(10)-Target(35 aa)-TEV-MBP (TEV ends at pos 52 <= 64)
    let short_his = format!("MGSSHHHHHH{cargo_35}ENLYFQG{CANONICAL_MBP}");
    let rep2 = svc
        .audit_construct(&ConstructAuditQuery::new(&short_his))
        .expect("audit His6-Target(35)-TEV-MBP");
    let ch2 = &rep2.chains[0];
    let cp2 = &ch2.cleavage_profile;
    assert!(
        cp2.detected_tags
            .iter()
            .any(|t| t.display_string() == "N-term His-tag")
            && cp2
                .detected_tags
                .iter()
                .any(|t| t.display_string() == "C-term MBP"),
        "His6-Target(35)-TEV-MBP must retain both N-term His-tag and C-term MBP: {:?}",
        cp2.detected_tags
    );
    assert_eq!(cp2.cleavage_pos, None);
    assert_eq!(cp2.c_cleavage_pos.map(ConstructPos1::get), Some(51));
    assert_eq!(cp2.protease_site.as_deref(), Some("C-term TEV (ENLYFQ↓X)"));
    assert_eq!(
        cp2.mature_span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 51))
    );
    assert!(cp2.mature_mw_da < 10_000.0);
    assert_eq!(ch2.buffer_audit.active_pi, cp2.mature_pi);

    // 3. His6-3C-Target(35 aa)-TEV-MBP (genuine upstream HRV-3C + C-junction TEV both <= 64!)
    let short_dual = format!("MGSSHHHHHHLEVLFQGP{cargo_35}ENLYFQG{CANONICAL_MBP}");
    let rep3 = svc
        .audit_construct(&ConstructAuditQuery::new(&short_dual))
        .expect("audit His6-3C-Target(35)-TEV-MBP");
    let ch3 = &rep3.chains[0];
    let cp3 = &ch3.cleavage_profile;
    assert_eq!(cp3.cleavage_pos.map(ConstructPos1::get), Some(16));
    assert_eq!(cp3.c_cleavage_pos.map(ConstructPos1::get), Some(59));
    assert_eq!(
        cp3.protease_site.as_deref(),
        Some("HRV-3C (LEVLFQ↓GP) + C-term TEV (ENLYFQ↓X)")
    );
    assert!(
        cp3.detected_tags
            .iter()
            .any(|t| t.display_string() == "C-term MBP")
    );
    assert_eq!(
        cp3.mature_span.map(|s| (s.start_1based(), s.end_1based())),
        Some((17, 59))
    );
    assert!(cp3.mature_mw_da < 10_000.0);
    assert_eq!(ch3.buffer_audit.active_pi, cp3.mature_pi);
}
