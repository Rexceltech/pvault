//! Inter-tool relational property & consistency tests across the MCP JSON wire boundary.
//!
//! Guards the cross-layer invariants surfaced by external scientific audits (`B1`–`B8`, `E2`–`E5`):
//! 1. `lookup_accession` <-> `query` <-> `measure_3d_geometry`: canonical `seq_len` / `modeled_len`
//!    and 1-based coordinate-frame parity (`INV-GEOM-SEQ-LEN-PARITY-1`).
//! 2. `measure_3d_geometry` <-> `evaluate_construct`: holo/apo non-contradiction
//!    (`INV-W16-COFACTOR-SKIP-HOLO-HONESTY-1`) and modified-residue metal donor parity
//!    (`INV-PDB-MODIFIED-DONOR-1`, `INV-CMM-1`) end-to-end from mmCIF through `.p3d`.
//! 3. `lookup_accession` <-> `query` <-> `inspect_cluster` <-> `search_homologs`:
//!    exact `(family_id, family_name)` totality (`INV-FAMILY-NAME-EXPLICIT-ONLY-1`).
//! 4. `lookup_accession(vault="all")`: lossless federated inline sequence deduplication
//!    (`INV-MCP-LOOKUP-SEQ-DEDUP-1`).
//! 5. `inspect_cluster` <-> `query`: `top_superkingdoms`/`top_clades` counts match `WHERE clade=`
//!    exact bitmaps (`INV-CLUSTER-TAX-DOMINANCE-1`) and `centroid_is_fragment` agrees with termini.
//! 6. `lookup_accession` <-> `query(WHERE motif=...)`: suppressed degenerate `SLiMs` never emit
//!    unprompted, eukaryotic trafficking motifs are taxon-gated (`INV-G4-SLIM-TAXON-GATE`), and
//!    every unprompted motif is reproducible via `WHERE motif='@...'`.
//! 7. `inspect_cluster` <-> `evaluate_construct` <-> `optimize_construct` <-> `guides`:
//!    `cluster_neff` / `msa_neff` agreement (`INV-AUDIT-NEFF-SINGLE-BASIS-1`), retired `neff`,
//!    and `ScoreThresholdsNatsDto` parity (`INV-VEP-THRESHOLDS-SSOT-1`, `INV-MCP-GUIDES-MARKDOWN-1`).

use proptest::prelude::*;
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::pdb_ingest::parse_structure_bytes;
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
use pvault_core::delta::{AlignedCol, extract_delta};
use pvault_core::epistasis::{MutationalEffectClass, ScoreThresholdsNatsDto};
use pvault_core::prosite::catalog::{
    EUKARYOTIC_TRAFFICKING_SLIM_HANDLES, LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS,
};
use pvault_core::types::{
    CanonicalSpan0, EntropyBin, ExperimentalResolution, Residue, SequenceDelta, SequenceTermini,
    StructureSource, TaxId, TopologyMode, VaultEntityKind,
};
use pvault_mcp::McpServer;
use pvault_mcp::protocol::JsonRpcRequest;
use pvault_query::service::{MappedPvvepModel, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::IntegrityPolicy;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use serde_json::{Value, json};
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VaultFamilyMode {
    ExplicitPfam,
    IdentityCentroid,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CentroidTerminiMode {
    Intact,
    Fragment,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum P3dTagMode {
    Native,
    NTermTag,
}

#[derive(Clone, Debug)]
struct MultiToolScenario {
    family_mode: VaultFamilyMode,
    centroid_termini: CentroidTerminiMode,
    plant_members: usize,
    ecoli_dups: usize,
    inject_motifs: bool,
    p3d_n_trim: usize,
    p3d_c_trim: usize,
    p3d_tag: P3dTagMode,
}

impl MultiToolScenario {
    const fn is_explicit_family(&self) -> bool {
        matches!(self.family_mode, VaultFamilyMode::ExplicitPfam)
    }

    const fn centroid_is_fragment(&self) -> bool {
        matches!(self.centroid_termini, CentroidTerminiMode::Fragment)
    }

    const fn p3d_has_n_tag(&self) -> bool {
        matches!(self.p3d_tag, P3dTagMode::NTermTag)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Cofactor3dScenario {
    RubiscoKcxMgCap,
    PhosphoSepMg,
    HoloInhibitorAndUnvettedMetalWithApoSibling,
    TrueApoCrystal,
}

fn build_multi_kingdom_pvtax(dir: &Path) -> anyhow::Result<Arc<TaxPvtaxView>> {
    let taxdump_dir = dir.join("taxdump");
    std::fs::create_dir_all(&taxdump_dir)?;
    std::fs::write(
        taxdump_dir.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n\
         33090\t|\t2759\t|\tkingdom\t|\n\
         3562\t|\t33090\t|\tspecies\t|\n\
         3563\t|\t33090\t|\tspecies\t|\n\
         3564\t|\t33090\t|\tspecies\t|\n\
         2\t|\t1\t|\tdomain\t|\n\
         1224\t|\t2\t|\tphylum\t|\n\
         562\t|\t1224\t|\tspecies\t|\n",
    )?;
    std::fs::write(
        taxdump_dir.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         33090\t|\tViridiplantae\t|\t\t|\tscientific name\t|\n\
         3562\t|\tPlantA\t|\t\t|\tscientific name\t|\n\
         3563\t|\tPlantB\t|\t\t|\tscientific name\t|\n\
         3564\t|\tPlantC\t|\t\t|\tscientific name\t|\n\
         2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         1224\t|\tPseudomonadota\t|\t\t|\tscientific name\t|\n\
         562\t|\tEcoliDup\t|\t\t|\tscientific name\t|\n",
    )?;
    let pvtax_path = dir.join("tax.pvtax");
    let tax_src = TaxonomyInputSource::detect(&taxdump_dir)?;
    TaxPvtaxBuilder::build_to_file(&tax_src, &pvtax_path, "2026_03")?;
    Ok(Arc::new(TaxPvtaxView::open(
        &pvtax_path,
        IntegrityPolicy::VerifyAllCrc32c,
    )?))
}

fn residues_from_str(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

fn encode_aligned_delta(centroid: &[Residue], member: &[Residue]) -> SequenceDelta {
    extract_delta(
        centroid
            .iter()
            .copied()
            .zip(member.iter().copied())
            .map(|(ref_aa, target_aa)| AlignedCol::MatchOrSub { ref_aa, target_aa }),
    )
}

fn build_ingest_cluster_for_scenario(
    seq: &str,
    sc: &MultiToolScenario,
    family_acc: &str,
    family_id: &str,
) -> IngestCluster {
    let centroid = residues_from_str(seq);
    let seq_len = u16::try_from(centroid.len()).expect("len fits u16");
    let centroid_acc = if sc.is_explicit_family() {
        "sp|P00875|RBL_SPIOL".to_owned()
    } else {
        family_acc.to_owned()
    };
    let centroid_desc = if sc.centroid_is_fragment() {
        "Ribulose bisphosphate carboxylase (Fragment) OX=3562".to_owned()
    } else {
        "Ribulose bisphosphate carboxylase OX=3562".to_owned()
    };
    let centroid_termini = if sc.centroid_is_fragment() {
        SequenceTermini::NONE
    } else {
        SequenceTermini::BOTH_INTACT
    };

    let mut members = Vec::with_capacity(sc.plant_members + sc.ecoli_dups);
    members.push(
        IngestMember::centroid(centroid_acc, centroid_desc, TaxId::new(3562), seq_len)
            .with_termini(centroid_termini),
    );

    let plant_taxa = [3562u32, 3563, 3564];
    for idx in 1..sc.plant_members {
        let tax = plant_taxa[idx % plant_taxa.len()];
        let delta = encode_aligned_delta(&centroid, &centroid);
        members.push(IngestMember::aligned_member(
            format!("sp|P0087{idx}|RBL_PL{idx}"),
            format!("Plant homolog {idx} OX={tax}"),
            TaxId::new(tax),
            seq_len,
            100,
            100,
            delta,
        ));
    }
    for idx in 0..sc.ecoli_dups {
        let delta = encode_aligned_delta(&centroid, &centroid);
        members.push(IngestMember::aligned_member(
            format!("tr|B000{idx}|ECOLI_{idx}"),
            format!("Bacterial homolog {idx} OX=562"),
            TaxId::new(562),
            seq_len,
            100,
            100,
            delta,
        ));
    }

    IngestCluster {
        family_accession: family_acc.to_owned(),
        family_id_name: family_id.to_owned(),
        col_entropy_bins: vec![EntropyBin::from_u2(0); centroid.len()],
        centroid,
        members,
    }
}

fn build_scenario_p3d(
    dir: &Path,
    canonical_seq: &str,
    canonical_acc: &str,
    sc: &MultiToolScenario,
) -> anyhow::Result<(Arc<StructureVaultReader<LocalP3dMmapStorage>>, usize)> {
    let slice_end = canonical_seq.len() - sc.p3d_c_trim;
    let core_slice = &canonical_seq[sc.p3d_n_trim..slice_end];
    let modeled_len = core_slice.len();
    let chain_str = if sc.p3d_has_n_tag() {
        format!("GGGGG{core_slice}")
    } else {
        core_slice.to_owned()
    };
    let chain_res = residues_from_str(&chain_str);
    let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); chain_res.len()];
    let atoms = synthesize_ideal_backbone(&chain_res, &ang);
    let frame = AnchoredTorsionFrame::from_cartesian(&chain_res, &atoms, None)?;
    let span = if sc.p3d_has_n_tag() {
        CanonicalSpan0::from_raw(0, u16::try_from(chain_res.len())?).unwrap()
    } else {
        CanonicalSpan0::from_raw(
            u16::try_from(sc.p3d_n_trim)?,
            u16::try_from(chain_res.len())?,
        )
        .unwrap()
    };

    let p3d_path = dir.join("scenario.p3d");
    let mut pw = StructureVaultWriter::new();
    pw.add_chain(P3dChainInput {
        accession: "8RUC_A".to_owned(),
        secondary_accession: Some(canonical_acc.to_owned()),
        description: "Synthetic scenario crystal".to_owned(),
        tax_id: TaxId::new(3562),
        residues: chain_res.clone(),
        span,
        resolution: ExperimentalResolution::from_hundredths(180),
        source: StructureSource::WwPdb,
        col0_quality_q: 36,
        col1_worst_quality_q: 48,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })?;
    pw.finish(&p3d_path)?;
    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    Ok((p3d, modeled_len))
}

fn build_multi_tool_server(
    dir: &Path,
    sc: &MultiToolScenario,
) -> anyhow::Result<(McpServer<LocalMmapStorage>, String, String, usize)> {
    // 60-aa base sequence; when inject_motifs=true, embeds:
    // - @his_metal_hx3h (HAAAH, degenerate -> suppressed on lookup)
    // - @tyr_sorting_yxxphi (YETL, degenerate -> suppressed on lookup)
    // - @nes_crm1 (LDTDILAAFRV, degenerate -> suppressed on lookup)
    // - @kdel (C-terminal KDEL, eukaryotic trafficking -> taxon-gated)
    let seq = if sc.inject_motifs {
        "MKTAYIAKQRQISFVHAAAHYETLLDTDILAAFRVGVGDGTQDNLSGAEKAVQVKKKDEL".to_owned()
    } else {
        "MKTAYIAKQRQISFVKSAFSRQLEARAGLIEVQAPILSRVGDGTQANASGAEKAVQVKVK".to_owned()
    };
    let pvtax = build_multi_kingdom_pvtax(dir)?;

    let (fam_acc, fam_id, entity_kind, lookup_acc) = if sc.is_explicit_family() {
        (
            "PF00016.1",
            "RuBisCO_large",
            VaultEntityKind::DomainSlice,
            "P00875",
        )
    } else {
        (
            "sp|P00875|RBL_SPIOL",
            "sp|P00875|RBL_SPIOL",
            VaultEntityKind::FullLengthProtein,
            "P00875",
        )
    };

    let primary_path = dir.join("primary.pvault");
    let mut w1 = VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(entity_kind);
    w1.add_cluster(build_ingest_cluster_for_scenario(&seq, sc, fam_acc, fam_id))?;
    w1.finish(&primary_path)?;

    let secondary_path = dir.join("secondary.pvault");
    let mut w2 = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    let mut secondary_cluster =
        build_ingest_cluster_for_scenario(&seq, sc, "UniRef100_P00875", "UniRef100_P00875");
    "UniRef100_P00875".clone_into(&mut secondary_cluster.members[0].accession);
    w2.add_cluster(secondary_cluster)?;
    w2.finish(&secondary_path)?;

    let (p3d, expected_modeled_len) = build_scenario_p3d(dir, &seq, lookup_acc, sc)?;

    let r1 = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&primary_path)?)?
            .with_taxonomy(Arc::clone(&pvtax)),
    );
    let r2 =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&secondary_path)?)?.with_taxonomy(pvtax));
    let svc1 = VaultService::new(Arc::clone(&r1)).with_structure_vault(Arc::clone(&p3d));
    let svc2 = VaultService::new(Arc::clone(&r2)).with_structure_vault(Arc::clone(&p3d));
    let server = McpServer::with_shared(r1)
        .with_default_vault_name("primary")
        .with_structure_vault(p3d)
        .with_named_vault("primary", svc1)
        .with_named_vault("secondary", svc2);

    Ok((server, seq, lookup_acc.to_owned(), expected_modeled_len))
}

fn json_opt_str(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn json_opt_u64(v: &Value, key: &str) -> Option<u64> {
    v.get(key).and_then(Value::as_u64)
}

fn assert_family_totality_across_four_tools(
    server: &mut McpServer<LocalMmapStorage>,
    lookup_acc: &str,
    seq: &str,
    is_explicit_family: bool,
) -> anyhow::Result<Value> {
    let lk = server.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "primary", "query": lookup_acc }),
    )?;
    let lk_match = &lk["matches"][0];

    let q = server.call_tool(
        "pvault_query",
        &json!({
            "query": format!(
                "FROM primary WHERE accession = '{}' LIMIT 5",
                lk_match["accession"].as_str().unwrap()
            )
        }),
    )?;
    let q_rec = &q["records"][0];

    let insp = server.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "primary", "target": 0 }),
    )?;

    let search = server.call_tool(
        "pvault_search_homologs",
        &json!({ "vault": "primary", "query": seq, "limit": 5 }),
    )?;
    let hit0 = &search["top_hits"][0];

    let expected_name = is_explicit_family.then(|| "PF00016.1".to_owned());
    let expected_id = is_explicit_family.then_some(0u64);

    for (tool, obj, check_id) in [
        ("lookup_accession", lk_match, false),
        ("pvault_query", q_rec, false),
        ("inspect_cluster", &insp, true),
        ("search_homologs", hit0, false),
    ] {
        assert_eq!(
            json_opt_str(obj, "family_name"),
            expected_name,
            "{tool}: family_name mismatch for is_explicit_family={is_explicit_family}"
        );
        if check_id {
            assert_eq!(
                json_opt_u64(obj, "family_id"),
                expected_id,
                "{tool}: family_id mismatch for is_explicit_family={is_explicit_family}"
            );
        }
    }

    assert_eq!(
        lk_match["seq_len"].as_u64(),
        q_rec["seq_len"].as_u64(),
        "lookup_accession and pvault_query must agree on seq_len"
    );
    Ok(insp)
}

fn assert_taxonomy_and_fragment_consistency(
    server: &mut McpServer<LocalMmapStorage>,
    insp: &Value,
    sc: &MultiToolScenario,
) -> anyhow::Result<()> {
    let member_count = insp["member_count"].as_u64().expect("member_count");
    assert_eq!(
        member_count,
        u64::try_from(sc.plant_members + sc.ecoli_dups).unwrap()
    );

    let supers = insp["top_superkingdoms"]
        .as_array()
        .expect("top_superkingdoms");
    let super_sum: u64 = supers.iter().filter_map(|e| e["count"].as_u64()).sum();
    assert!(
        super_sum <= member_count,
        "sum(top_superkingdoms.count)={super_sum} must not exceed member_count={member_count}"
    );
    assert_eq!(
        super_sum, member_count,
        "all synthetic members have valid tax_ids"
    );

    for entry in supers
        .iter()
        .chain(insp["top_clades"].as_array().into_iter().flatten())
    {
        let label = entry["taxon_label"].as_str().expect("clade taxon_label");
        let name = label.rsplit_once(" (").map_or(label, |(n, _)| n);
        let expected_cnt = entry["count"].as_u64().expect("clade count");
        let q_clade = server.call_tool(
            "pvault_query",
            &json!({
                "query": format!("FROM primary WHERE clade = '{name}' LIMIT 1")
            }),
        )?;
        assert_eq!(
            q_clade["matched_seq_count"].as_u64(),
            Some(expected_cnt),
            "inspect_cluster clade count for '{name}' must match pvault_query WHERE clade='{name}'"
        );
    }

    let expected_frag = !sc.is_explicit_family() && sc.centroid_is_fragment();
    let actual_frag = insp
        .get("centroid_is_fragment")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    assert_eq!(
        actual_frag, expected_frag,
        "centroid_is_fragment mismatch (family_mode={:?}, centroid_termini={:?})",
        sc.family_mode, sc.centroid_termini
    );

    if !sc.is_explicit_family() {
        let q_frag = server.call_tool(
            "pvault_query",
            &json!({
                "query": "FROM primary WHERE has_intact_n_term = false OR has_intact_c_term = false LIMIT 5"
            }),
        )?;
        let frag_cnt = q_frag["matched_seq_count"].as_u64().unwrap_or(0);
        assert_eq!(
            frag_cnt > 0,
            sc.centroid_is_fragment(),
            "centroid_is_fragment must agree with pvault_query termini flags on FullLengthProtein vaults"
        );
    }
    Ok(())
}

fn assert_federated_dedup_and_motif_consistency(
    server: &mut McpServer<LocalMmapStorage>,
    lookup_acc: &str,
    seq: &str,
    sc: &MultiToolScenario,
) -> anyhow::Result<()> {
    // 1. Federated lookup sequence dedup (E2)
    let fed = server.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "all", "query": lookup_acc }),
    )?;
    let matches = fed["matches"].as_array().expect("federated matches");
    assert!(
        matches.len() >= 2,
        "expected hits from primary and secondary vaults"
    );
    let seq0 = matches[0]["sequence"]
        .as_str()
        .expect("first match inline sequence");
    assert_eq!(seq0, seq);
    let ref_idx = matches[1]["sequence_same_as_match"]
        .as_u64()
        .expect("duplicate vault match must emit sequence_same_as_match");
    assert_eq!(ref_idx, 0);
    assert!(matches[1].get("sequence").is_none());

    // 2. Unprompted motif honesty & discoverability (B3 + B4)
    let euk_lk = server.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "primary", "query": lookup_acc }),
    )?;
    let euk_motifs: Vec<&str> = euk_lk["matches"][0]["matched_motifs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["handle"].as_str().or_else(|| m.as_str()))
        .map(|h| h.trim_start_matches('@'))
        .collect();
    for handle in &euk_motifs {
        assert!(
            !LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS.contains(handle),
            "suppressed degenerate motif @{handle} leaked into lookup_accession"
        );
        let q_m = server.call_tool(
            "pvault_query",
            &json!({
                "query": format!("FROM primary WHERE motif = '@{handle}' LIMIT 5")
            }),
        )?;
        assert!(
            q_m["matched_seq_count"].as_u64().unwrap_or(0) >= 1,
            "every motif @{handle} surfaced by lookup_accession must match WHERE motif='@{handle}'"
        );
    }

    let bac_lk = server.call_tool(
        "pvault_lookup_accession",
        &json!({ "vault": "primary", "query": "tr|B0000|ECOLI_0" }),
    )?;
    let bac_motifs: Vec<&str> = bac_lk["matches"][0]["matched_motifs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["handle"].as_str().or_else(|| m.as_str()))
        .map(|h| h.trim_start_matches('@'))
        .collect();
    for handle in &bac_motifs {
        assert!(
            !LOOKUP_SUPPRESSED_DEGENERATE_MOTIFS.contains(handle),
            "suppressed degenerate motif @{handle} leaked on Bacteria member"
        );
        assert!(
            !EUKARYOTIC_TRAFFICKING_SLIM_HANDLES.contains(handle),
            "eukaryotic trafficking motif @{handle} must not emit on Bacteria (tax_id=562)"
        );
    }
    if sc.inject_motifs {
        if !sc.is_explicit_family() && !sc.centroid_is_fragment() {
            assert!(
                euk_motifs.contains(&"kdel"),
                "intact Eukaryota FullLengthProtein with C-terminal KDEL must surface @kdel, got {euk_motifs:?}"
            );
        }
        assert!(
            !bac_motifs.contains(&"kdel"),
            "Bacteria member with C-terminal KDEL must suppress @kdel, got {bac_motifs:?}"
        );
    }
    Ok(())
}

fn assert_geometry_3d_parity(
    server: &mut McpServer<LocalMmapStorage>,
    lookup_acc: &str,
    seq: &str,
    sc: &MultiToolScenario,
    expected_modeled_len: usize,
) -> anyhow::Result<()> {
    // 3D geometry seq_len / modeled_len / canonical coordinate & amino-acid identity parity (B5):
    // Calling vault="all" exercises full-length-first routing even when `primary` is a DomainSlice
    // vault; on FullLengthProtein vaults, `vault="primary"` must agree identically.
    let r1 = sc.p3d_n_trim + 2;
    let r2 = sc.p3d_n_trim + expected_modeled_len.saturating_sub(2).max(3);
    let geom_vault = if sc.is_explicit_family() {
        "all"
    } else {
        "primary"
    };
    let geom = server.call_tool(
        "pvault_measure_3d_geometry",
        &json!({
            "vault": geom_vault,
            "accession": lookup_acc,
            "residue_pairs": [[r1, r2]]
        }),
    )?;
    let geom_seq_len = geom["seq_len"].as_u64().expect("geom seq_len");
    let geom_modeled_len = geom["modeled_len"].as_u64().expect("geom modeled_len");
    assert!(
        geom_modeled_len <= geom_seq_len,
        "measure_3d_geometry must always satisfy modeled_len ({geom_modeled_len}) <= seq_len ({geom_seq_len})"
    );
    assert_eq!(
        geom_seq_len,
        u64::try_from(seq.len()).unwrap(),
        "measure_3d_geometry.seq_len must match full canonical lookup_accession.seq_len"
    );
    assert_eq!(
        geom_modeled_len,
        u64::try_from(expected_modeled_len).unwrap(),
        "measure_3d_geometry.modeled_len must equal modeled backbone residue count"
    );
    let span_start = geom["canonical_span"]["start"]
        .as_u64()
        .expect("span start");
    let span_end = geom["canonical_span"]["end"].as_u64().expect("span end");
    assert_eq!(
        span_end - span_start + 1,
        geom_modeled_len,
        "ungapped canonical_span width must equal modeled_len"
    );
    let pair0 = &geom["pair_distances"][0];
    assert_eq!(pair0["r1"].as_u64(), Some(u64::try_from(r1).unwrap()));
    assert_eq!(pair0["r2"].as_u64(), Some(u64::try_from(r2).unwrap()));
    let seq_bytes = seq.as_bytes();
    assert_eq!(
        pair0["r1_aa"].as_str(),
        Some(std::str::from_utf8(&seq_bytes[r1 - 1..r1]).unwrap()),
        "measure_3d_geometry r1_aa must match canonical lookup sequence at position {r1}"
    );
    assert_eq!(
        pair0["r2_aa"].as_str(),
        Some(std::str::from_utf8(&seq_bytes[r2 - 1..r2]).unwrap()),
        "measure_3d_geometry r2_aa must match canonical lookup sequence at position {r2}"
    );
    assert!(
        pair0["ca_ca_angstroms"]
            .as_f64()
            .is_some_and(f64::is_finite),
        "canonical pair distance ca_ca_angstroms must be finite"
    );
    Ok(())
}

fn strategy_multi_tool_scenario() -> impl Strategy<Value = MultiToolScenario> {
    (
        prop_oneof![
            Just(VaultFamilyMode::ExplicitPfam),
            Just(VaultFamilyMode::IdentityCentroid)
        ],
        prop_oneof![
            Just(CentroidTerminiMode::Intact),
            Just(CentroidTerminiMode::Fragment)
        ],
        1usize..=5,
        1usize..=4,
        any::<bool>(),
        0usize..=6,
        0usize..=5,
        prop_oneof![Just(P3dTagMode::Native), Just(P3dTagMode::NTermTag)],
    )
        .prop_map(
            |(
                family_mode,
                centroid_termini,
                plant_members,
                ecoli_dups,
                inject_motifs,
                p3d_n_trim,
                p3d_c_trim,
                p3d_tag,
            )| MultiToolScenario {
                family_mode,
                centroid_termini,
                plant_members,
                ecoli_dups,
                inject_motifs,
                p3d_n_trim,
                p3d_c_trim,
                p3d_tag,
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 24,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn prop_inter_tool_family_taxonomy_termini_motif_and_geometry_consistency(
        sc in strategy_multi_tool_scenario()
    ) {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (mut server, seq, lookup_acc, expected_modeled_len) =
            build_multi_tool_server(tmp.path(), &sc).expect("build_multi_tool_server");

        let insp = assert_family_totality_across_four_tools(
            &mut server,
            &lookup_acc,
            &seq,
            sc.is_explicit_family(),
        )
        .expect("family totality");

        assert_taxonomy_and_fragment_consistency(&mut server, &insp, &sc)
            .expect("taxonomy & fragment consistency");

        assert_federated_dedup_and_motif_consistency(&mut server, &lookup_acc, &seq, &sc)
            .expect("federated dedup & motif consistency");

        assert_geometry_3d_parity(&mut server, &lookup_acc, &seq, &sc, expected_modeled_len)
            .expect("geometry 3d parity");
    }
}

// =================================================================================================
// Property Test 2: mmCIF -> .p3d -> measure_3d_geometry <-> evaluate_construct (B1 + B2 parity)
// =================================================================================================

fn aa_to_three_letter(aa: u8) -> &'static str {
    match aa {
        b'C' => "CYS",
        b'D' => "ASP",
        b'E' => "GLU",
        b'F' => "PHE",
        b'G' => "GLY",
        b'H' => "HIS",
        b'I' => "ILE",
        b'K' => "LYS",
        b'L' => "LEU",
        b'M' => "MET",
        b'N' => "ASN",
        b'P' => "PRO",
        b'Q' => "GLN",
        b'R' => "ARG",
        b'S' => "SER",
        b'T' => "THR",
        b'V' => "VAL",
        b'W' => "TRP",
        b'Y' => "TYR",
        _ => "ALA",
    }
}

fn write_backbone_atom_lines(
    cif: &mut String,
    atom_id: &mut usize,
    group: &str,
    comp: &str,
    seq_id: usize,
    bb: &BackboneResidueAtoms,
) {
    for (elem, name, xyz) in [
        ("N", "N", bb.n),
        ("C", "CA", bb.ca),
        ("C", "C", bb.c),
        ("O", "O", bb.o),
        ("C", "CB", bb.cb),
    ] {
        *atom_id += 1;
        let _ = writeln!(
            cif,
            "{group} {atom_id} {elem} {name} . {comp} A {seq_id} ? {:.3} {:.3} {:.3} 16.00 1",
            xyz[0], xyz[1], xyz[2]
        );
    }
}

struct SyntheticMmcifSpec<'a> {
    entry_id: &'a str,
    resolution_a: &'a str,
    seq: &'a str,
    n_offset: usize,
    donor_idx0: usize,
    asp_idx0: usize,
    glu_idx0: usize,
    scenario: Cofactor3dScenario,
}

/// Returns `(mid, unit_perp, mg_xyz)` placing `MG` 5.8 Å radially off the helix centerline
/// so zero backbone atoms clash while modified/acidic sidechains coordinate cleanly at ~2.0 Å.
fn compute_radial_metal_frame(
    atoms: &[BackboneResidueAtoms],
    donor_idx0: usize,
    asp_idx0: usize,
    glu_idx0: usize,
) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let ca_m = atoms[donor_idx0].ca;
    let ca_d = atoms[asp_idx0].ca;
    let ca_e = atoms[glu_idx0].ca;
    let mid = [
        (ca_m[0] + ca_d[0] + ca_e[0]) / 3.0,
        (ca_m[1] + ca_d[1] + ca_e[1]) / 3.0,
        (ca_m[2] + ca_d[2] + ca_e[2]) / 3.0,
    ];
    let axis = [
        atoms[glu_idx0 + 4].ca[0] - atoms[donor_idx0.saturating_sub(4)].ca[0],
        atoms[glu_idx0 + 4].ca[1] - atoms[donor_idx0.saturating_sub(4)].ca[1],
        atoms[glu_idx0 + 4].ca[2] - atoms[donor_idx0.saturating_sub(4)].ca[2],
    ];
    let axis_len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let up = if axis[0].abs() < 0.9 * axis_len {
        [1.0f32, 0.0, 0.0]
    } else {
        [0.0f32, 1.0, 0.0]
    };
    let perp = [
        axis[1] * up[2] - axis[2] * up[1],
        axis[2] * up[0] - axis[0] * up[2],
        axis[0] * up[1] - axis[1] * up[0],
    ];
    let perp_len = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2])
        .sqrt()
        .max(1e-3);
    let unit_perp = [perp[0] / perp_len, perp[1] / perp_len, perp[2] / perp_len];
    let mg_xyz = [
        mid[0] + 5.8 * unit_perp[0],
        mid[1] + 5.8 * unit_perp[1],
        mid[2] + 5.8 * unit_perp[2],
    ];
    (mid, unit_perp, mg_xyz)
}

fn write_scenario_sidechain_donors(
    cif: &mut String,
    atom_id: &mut usize,
    spec: &SyntheticMmcifSpec<'_>,
    idx: usize,
    mg_xyz: [f32; 3],
) {
    let seq_id = idx + 1;
    match spec.scenario {
        Cofactor3dScenario::RubiscoKcxMgCap if idx == spec.donor_idx0 => {
            for (name, dx) in [("OQ1", -1.95f32), ("OQ2", -2.15f32)] {
                *atom_id += 1;
                let _ = writeln!(
                    cif,
                    "HETATM {atom_id} O {name} . KCX A {seq_id} ? {:.3} {:.3} {:.3} 15.00 1",
                    mg_xyz[0] + dx,
                    mg_xyz[1],
                    mg_xyz[2]
                );
            }
        }
        Cofactor3dScenario::PhosphoSepMg if idx == spec.donor_idx0 => {
            for (name, dx) in [("O1P", -1.95f32), ("O2P", -2.20f32)] {
                *atom_id += 1;
                let _ = writeln!(
                    cif,
                    "HETATM {atom_id} O {name} . SEP A {seq_id} ? {:.3} {:.3} {:.3} 15.00 1",
                    mg_xyz[0] + dx,
                    mg_xyz[1],
                    mg_xyz[2]
                );
            }
        }
        Cofactor3dScenario::RubiscoKcxMgCap | Cofactor3dScenario::PhosphoSepMg
            if idx == spec.asp_idx0 =>
        {
            *atom_id += 1;
            let _ = writeln!(
                cif,
                "ATOM {atom_id} O OD1 . ASP A {seq_id} ? {:.3} {:.3} {:.3} 15.00 1",
                mg_xyz[0] + 1.95,
                mg_xyz[1],
                mg_xyz[2]
            );
        }
        Cofactor3dScenario::RubiscoKcxMgCap | Cofactor3dScenario::PhosphoSepMg
            if idx == spec.glu_idx0 =>
        {
            *atom_id += 1;
            let _ = writeln!(
                cif,
                "ATOM {atom_id} O OE1 . GLU A {seq_id} ? {:.3} {:.3} {:.3} 15.00 1",
                mg_xyz[0],
                mg_xyz[1] + 1.95,
                mg_xyz[2]
            );
        }
        Cofactor3dScenario::HoloInhibitorAndUnvettedMetalWithApoSibling if idx == spec.asp_idx0 => {
            *atom_id += 1;
            let _ = writeln!(
                cif,
                "ATOM {atom_id} O OD1 . ASP A {seq_id} ? {:.3} {:.3} {:.3} 15.00 1",
                mg_xyz[0] + 2.05,
                mg_xyz[1],
                mg_xyz[2]
            );
        }
        _ => {}
    }
}

fn write_scenario_ligands(
    cif: &mut String,
    atom_id: &mut usize,
    scenario: Cofactor3dScenario,
    mid: [f32; 3],
    unit_perp: [f32; 3],
    mg_xyz: [f32; 3],
) {
    match scenario {
        Cofactor3dScenario::RubiscoKcxMgCap
        | Cofactor3dScenario::HoloInhibitorAndUnvettedMetalWithApoSibling => {
            *atom_id += 1;
            let _ = writeln!(
                cif,
                "HETATM {atom_id} MG MG . MG B . ? {:.3} {:.3} {:.3} 14.00 1",
                mg_xyz[0], mg_xyz[1], mg_xyz[2]
            );
            let cap_center = [
                mid[0] + 3.4 * unit_perp[0],
                mid[1] + 3.4 * unit_perp[1],
                mid[2] + 3.4 * unit_perp[2],
            ];
            for k in 0..8usize {
                *atom_id += 1;
                let off = (k as f32) * 0.45;
                let _ = writeln!(
                    cif,
                    "HETATM {atom_id} C C{} . CAP C . ? {:.3} {:.3} {:.3} 16.00 1",
                    k + 1,
                    cap_center[0] + off * 0.25,
                    cap_center[1] + off * 0.15,
                    cap_center[2] + off * 0.10
                );
            }
        }
        Cofactor3dScenario::PhosphoSepMg => {
            *atom_id += 1;
            let _ = writeln!(
                cif,
                "HETATM {atom_id} MG MG . MG B . ? {:.3} {:.3} {:.3} 14.00 1",
                mg_xyz[0], mg_xyz[1], mg_xyz[2]
            );
        }
        Cofactor3dScenario::TrueApoCrystal => {}
    }
}

fn build_synthetic_mmcif_for_cofactor_scenario(spec: &SyntheticMmcifSpec<'_>) -> String {
    let res = residues_from_str(spec.seq);
    let ang = vec![(-58.0 * PI / 180.0, -47.0 * PI / 180.0, PI); res.len()];
    let atoms = synthesize_ideal_backbone(&res, &ang);
    let (mid, unit_perp, mg_xyz) =
        compute_radial_metal_frame(&atoms, spec.donor_idx0, spec.asp_idx0, spec.glu_idx0);

    let align_begin = spec.n_offset + 1;
    let mut cif = format!(
        "data_{entry}\n\
         _entry.id {entry}\n\
         _refine.ls_d_res_high {res_a}\n\
         _struct_ref.db_name UNP\n\
         _struct_ref.db_code RBL_SYNTH\n\
         _struct_ref.pdbx_db_accession P90875\n\
         _struct_ref_seq.pdbx_strand_id A\n\
         _struct_ref_seq.seq_align_beg 1\n\
         _struct_ref_seq.seq_align_end {}\n\
         _struct_ref_seq.db_align_beg {align_begin}\n\
         _struct_ref_seq.db_align_end {}\n\
         loop_\n\
         _atom_site.group_PDB\n\
         _atom_site.id\n\
         _atom_site.type_symbol\n\
         _atom_site.label_atom_id\n\
         _atom_site.label_alt_id\n\
         _atom_site.label_comp_id\n\
         _atom_site.label_asym_id\n\
         _atom_site.label_seq_id\n\
         _atom_site.pdbx_PDB_ins_code\n\
         _atom_site.Cartn_x\n\
         _atom_site.Cartn_y\n\
         _atom_site.Cartn_z\n\
         _atom_site.B_iso_or_equiv\n\
         _atom_site.pdbx_PDB_model_num\n",
        res.len(),
        spec.n_offset + res.len(),
        entry = spec.entry_id,
        res_a = spec.resolution_a,
    );

    let mut atom_id = 0usize;
    let seq_bytes = spec.seq.as_bytes();
    for (idx, bb) in atoms.iter().enumerate() {
        let (group, comp) = if idx == spec.donor_idx0 {
            match spec.scenario {
                Cofactor3dScenario::RubiscoKcxMgCap => ("HETATM", "KCX"),
                Cofactor3dScenario::PhosphoSepMg => ("HETATM", "SEP"),
                Cofactor3dScenario::HoloInhibitorAndUnvettedMetalWithApoSibling
                | Cofactor3dScenario::TrueApoCrystal => {
                    ("ATOM", aa_to_three_letter(seq_bytes[idx]))
                }
            }
        } else {
            ("ATOM", aa_to_three_letter(seq_bytes[idx]))
        };
        write_backbone_atom_lines(&mut cif, &mut atom_id, group, comp, idx + 1, bb);
        write_scenario_sidechain_donors(&mut cif, &mut atom_id, spec, idx, mg_xyz);
    }

    write_scenario_ligands(
        &mut cif,
        &mut atom_id,
        spec.scenario,
        mid,
        unit_perp,
        mg_xyz,
    );
    cif
}

fn write_parsed_mmcif_into_p3d(
    pw: &mut StructureVaultWriter,
    cif_text: &str,
    filename: &str,
    canonical_acc: &str,
    n_offset: usize,
) -> anyhow::Result<()> {
    let parsed = parse_structure_bytes(cif_text.as_bytes(), Some(filename))?;
    let chain = parsed
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("expected 1 parsed chain from {filename}"))?;
    let model = chain
        .models
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("expected model 1 in {filename}"))?;
    let (frame, q) = model.to_anchored_torsion_frame_for_source(chain.source)?;
    let span = CanonicalSpan0::from_raw(
        u16::try_from(n_offset)?,
        u16::try_from(model.residues.len())?,
    )
    .unwrap();
    pw.add_chain_with_ligand_contacts(
        P3dChainInput {
            accession: chain.primary_accession,
            secondary_accession: Some(canonical_acc.to_owned()),
            description: "Synthetic metalloenzyme crystal".to_owned(),
            tax_id: TaxId::new(3562),
            residues: model.residues,
            span,
            resolution: chain.resolution,
            source: StructureSource::WwPdb,
            col0_quality_q: q.col0_mean_q,
            col1_worst_quality_q: q.col1_worst_q,
            states_3di: extract_3di_sequence(&model.atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: chain.bound_cofactors,
            cofactor_contact_positions: chain.cofactor_contact_positions,
        },
        chain.ligand_contacts,
    )?;
    Ok(())
}

fn build_cofactor_server(
    dir: &Path,
    scenario: Cofactor3dScenario,
    n_offset: usize,
) -> anyhow::Result<(McpServer<LocalMmapStorage>, String, usize, char)> {
    let donor_aa = match scenario {
        Cofactor3dScenario::PhosphoSepMg => 'S',
        _ => 'K',
    };
    let n_prefix: String = "MKTAYIAKQR"[..n_offset].to_owned();
    // 52-aa modeled core with donor at local idx 18 (1-based 19), D at idx 20, E at idx 21
    let core_seq = format!("QISFVKSHFSRQLEERLG{donor_aa}IDEQAPILSRVGDGTQDNLSGAEKAVQVKVKAVQ");
    let full_seq = format!("{n_prefix}{core_seq}");
    let donor_idx0 = 18usize;
    let asp_idx0 = 20usize;
    let glu_idx0 = 21usize;
    let donor_canonical_pos1 = n_offset + donor_idx0 + 1;

    let p3d_path = dir.join("cofactor_3d.p3d");
    let mut pw = StructureVaultWriter::new();
    let primary_cif = build_synthetic_mmcif_for_cofactor_scenario(&SyntheticMmcifSpec {
        entry_id: "8RUC",
        resolution_a: "1.60",
        seq: &core_seq,
        n_offset,
        donor_idx0,
        asp_idx0,
        glu_idx0,
        scenario,
    });
    write_parsed_mmcif_into_p3d(&mut pw, &primary_cif, "8RUC.cif", "P90875", n_offset)?;

    if scenario == Cofactor3dScenario::HoloInhibitorAndUnvettedMetalWithApoSibling {
        let apo_cif = build_synthetic_mmcif_for_cofactor_scenario(&SyntheticMmcifSpec {
            entry_id: "8APO",
            resolution_a: "1.90",
            seq: &core_seq,
            n_offset,
            donor_idx0,
            asp_idx0,
            glu_idx0,
            scenario: Cofactor3dScenario::TrueApoCrystal,
        });
        write_parsed_mmcif_into_p3d(&mut pw, &apo_cif, "8APO.cif", "P90875", n_offset)?;
    }
    pw.finish(&p3d_path)?;

    let vault_path = dir.join("cofactor_seq.pvault");
    let full_res = residues_from_str(&full_seq);
    let full_len = u16::try_from(full_res.len())?;
    let mut vw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    vw.add_cluster(IngestCluster {
        family_accession: "sp|P90875|RBL_SYNTH".to_owned(),
        family_id_name: "sp|P90875|RBL_SYNTH".to_owned(),
        col_entropy_bins: vec![EntropyBin::from_u2(0); full_res.len()],
        centroid: full_res,
        members: vec![IngestMember::centroid(
            "sp|P90875|RBL_SYNTH".to_owned(),
            "Synthetic Rubisco OX=3562".to_owned(),
            TaxId::new(3562),
            full_len,
        )],
    })?;
    vw.finish(&vault_path)?;

    let p3d = Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(
        &p3d_path,
    )?)?);
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let svc = VaultService::new(Arc::clone(&reader)).with_structure_vault(Arc::clone(&p3d));
    let server = McpServer::with_shared(reader)
        .with_default_vault_name("sprot")
        .with_structure_vault(p3d)
        .with_named_vault("sprot", svc);

    Ok((server, full_seq, donor_canonical_pos1, donor_aa))
}

fn strategy_cofactor_scenario() -> impl Strategy<Value = (Cofactor3dScenario, usize)> {
    (
        prop_oneof![
            Just(Cofactor3dScenario::RubiscoKcxMgCap),
            Just(Cofactor3dScenario::PhosphoSepMg),
            Just(Cofactor3dScenario::HoloInhibitorAndUnvettedMetalWithApoSibling),
            Just(Cofactor3dScenario::TrueApoCrystal),
        ],
        0usize..=8,
    )
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 16,
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn prop_inter_tool_3d_cofactor_holo_apo_and_modified_residue_consistency(
        (scenario, n_offset) in strategy_cofactor_scenario()
    ) {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (mut server, full_seq, donor_pos1, donor_aa) =
            build_cofactor_server(tmp.path(), scenario, n_offset).expect("build_cofactor_server");

        let geom = server
            .call_tool(
                "pvault_measure_3d_geometry",
                &json!({ "vault": "sprot", "accession": "8RUC_A" }),
            )
            .expect("measure_3d_geometry");
        let contact_pos: Vec<u64> = geom["cofactor_contact_positions"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .collect();

        let eval = server
            .call_tool(
                "pvault_evaluate_construct",
                &json!({ "vault": "sprot", "sequence": full_seq }),
            )
            .expect("evaluate_construct");

        let chain0 = &eval["chains"][0];
        let has_pdb_holo_cofactor = chain0["cofactors"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|c| c["provenance"].as_str() == Some("pdb_holo"));
        let skipped_cofactor_reason = eval["skipped"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|s| s["code"].as_str() == Some("COFACTOR_CHECK_SKIPPED"))
            .and_then(|s| s["reason"].as_str());

        // Invariant B1: NEVER assert "apo crystal template" when pdb_holo cofactors exist!
        if has_pdb_holo_cofactor && let Some(reason) = skipped_cofactor_reason {
            let lower = reason.to_ascii_lowercase();
            prop_assert!(
                !lower.contains("apo crystal template") && !lower.contains("apo template"),
                "B1 contradiction: pdb_holo cofactor surfaced alongside apo skip reason: {reason}"
            );
        }

        // Invariant B5: measure_3d_geometry.seq_len agrees with evaluate_construct.chains[0].seq_len
        prop_assert_eq!(
            geom["seq_len"].as_u64(),
            chain0["seq_len"].as_u64(),
            "measure_3d_geometry and evaluate_construct must agree on canonical seq_len"
        );

        match scenario {
            Cofactor3dScenario::RubiscoKcxMgCap | Cofactor3dScenario::PhosphoSepMg => {
                // Invariant B2: modified donor + D + E all appear in measure_3d_geometry contacts
                let donor_u64 = u64::try_from(donor_pos1).unwrap();
                prop_assert!(
                    contact_pos.contains(&donor_u64),
                    "measure_3d_geometry must capture modified donor at canonical pos {donor_pos1}, got {contact_pos:?}"
                );
                prop_assert!(
                    contact_pos.contains(&(donor_u64 + 2)) && contact_pos.contains(&(donor_u64 + 3)),
                    "measure_3d_geometry must capture D/E ligands alongside modified donor, got {contact_pos:?}"
                );
                // evaluate_construct must vet MG as pdb_holo with zero COFACTOR_CHECK_SKIPPED
                let vetted_mg = chain0["cofactors"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|c| {
                        c["label"].as_str() == Some("MG")
                            && c["provenance"].as_str() == Some("pdb_holo")
                            && c["verified_3d"].as_bool() == Some(true)
                    });
                prop_assert!(vetted_mg, "MG coordinated by modified donor + D + E must be vetted: {chain0}");
                prop_assert!(
                    skipped_cofactor_reason.is_none(),
                    "vetted MG site must not emit COFACTOR_CHECK_SKIPPED: {skipped_cofactor_reason:?}"
                );

                // Mutating the modified donor (K->A or S->A) must flag active-site disruption!
                let mut mutant_bytes = full_seq.as_bytes().to_vec();
                prop_assert_eq!(mutant_bytes[donor_pos1 - 1] as char, donor_aa);
                mutant_bytes[donor_pos1 - 1] = b'A';
                let mutant_seq = String::from_utf8(mutant_bytes).unwrap();
                let mut_eval = server
                    .call_tool(
                        "pvault_evaluate_construct",
                        &json!({ "vault": "sprot", "sequence": mutant_seq }),
                    )
                    .expect("evaluate_construct mutant");
                let mut_still_vetted_mg = mut_eval["chains"][0]["cofactors"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|c| {
                        c["label"].as_str() == Some("MG")
                            && c["tier"].as_str() == Some("prosthetic_or_vetted_metal")
                    });
                prop_assert!(
                    !mut_still_vetted_mg,
                    "mutating modified donor {donor_aa}{donor_pos1}A must drop MG prosthetic_or_vetted_metal vetting: {}",
                    mut_eval["chains"][0]["cofactors"]
                );
                let has_metal_conflict = mut_eval["conflicts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|c| {
                        matches!(
                            c["code"].as_str(),
                            Some("EXCISED_METAL_OR_CATALYTIC_SITE" | "LIGAND_CONTACT_DISRUPTED")
                        )
                    });
                prop_assert!(
                    has_metal_conflict,
                    "mutating modified donor {donor_aa}{donor_pos1}A must emit EXCISED_METAL_OR_CATALYTIC_SITE or LIGAND_CONTACT_DISRUPTED: {}",
                    mut_eval["conflicts"]
                );
            }
            Cofactor3dScenario::HoloInhibitorAndUnvettedMetalWithApoSibling => {
                prop_assert!(has_pdb_holo_cofactor, "CAP/unvetted MG must surface as pdb_holo");
                let reason = skipped_cofactor_reason
                    .expect("unvetted/inhibitor-only holo template must emit COFACTOR_CHECK_SKIPPED");
                prop_assert!(
                    !reason.to_ascii_lowercase().contains("apo"),
                    "holo inhibitor/unvetted template must not blame an apo crystal: {reason}"
                );
                prop_assert_eq!(
                    eval["audit_checks"]["cofactors_and_metals"].as_str(),
                    Some("partial"),
                    "experimental holo template must map cofactors_and_metals ledger to partial"
                );
            }
            Cofactor3dScenario::TrueApoCrystal => {
                prop_assert!(!has_pdb_holo_cofactor, "true apo crystal must have zero pdb_holo cofactors");
                let reason = skipped_cofactor_reason
                    .expect("true apo crystal with no 1D motif must emit COFACTOR_CHECK_SKIPPED");
                prop_assert!(
                    reason.to_ascii_lowercase().contains("apo"),
                    "true apo crystal skip reason should mention apo: {reason}"
                );
            }
        }
    }
}

// =================================================================================================
// Test 3: inspect_cluster <-> evaluate_construct <-> optimize_construct <-> guides (E3 + E4 + E5)
// =================================================================================================

fn build_neff_vep_parity_server(
    dir: &Path,
    wt_seq: &str,
) -> anyhow::Result<McpServer<LocalMmapStorage>> {
    let wt_res = residues_from_str(wt_seq);
    let seq_len = u16::try_from(wt_res.len())?;
    let alt_aa = [
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::G,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::S,
        Residue::T,
        Residue::V,
        Residue::W,
        Residue::Y,
        Residue::A,
        Residue::C,
    ];

    let mut members = Vec::with_capacity(24);
    members.push(IngestMember::centroid(
        "WT_ENZYME".to_owned(),
        "Synthetic enzyme OX=9606".to_owned(),
        TaxId::new(9606),
        seq_len,
    ));
    for row in 1..24usize {
        let mut m_res = wt_res.clone();
        for step in 0..16usize {
            let pos = (row * 7 + step * 3) % m_res.len();
            if pos != 0 && pos != 10 {
                m_res[pos] = alt_aa[(pos + row * 5 + step) % alt_aa.len()];
            }
        }
        let delta = encode_aligned_delta(&wt_res, &m_res);
        members.push(IngestMember::aligned_member(
            format!("HOM_{row:02}"),
            format!("Homolog {row} OX=9606"),
            TaxId::new(9606),
            seq_len,
            73,
            100,
            delta,
        ));
    }

    let vault_path = dir.join("neff_parity.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    vw.add_cluster(IngestCluster {
        family_accession: "PF99888.1".to_owned(),
        family_id_name: "SynthEnz".to_owned(),
        col_entropy_bins: vec![EntropyBin::from_u2(0); wt_res.len()],
        centroid: wt_res,
        members,
    })?;
    vw.finish(&vault_path)?;

    let vep_path = dir.join("synthetic.pvvep");
    let vep_bytes = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec::default());
    std::fs::write(&vep_path, vep_bytes.as_bytes())?;
    let vep = Arc::new(MappedPvvepModel::open(&vep_path)?);

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path)?)?);
    let svc = VaultService::new(Arc::clone(&reader)).with_vep_model(Arc::clone(&vep));
    Ok(McpServer::with_shared(reader)
        .with_default_vault_name("pfam")
        .with_vep_model(vep)
        .with_named_vault("pfam", svc))
}

fn assert_thresholds_and_scientific_accuracy_guide_parity(
    server: &mut McpServer<LocalMmapStorage>,
    eval_batch: &Value,
) -> anyhow::Result<()> {
    let thr = &eval_batch["batch_leaderboard_meta"]["score_thresholds_nats"];
    let canonical = ScoreThresholdsNatsDto::canonical();
    assert!(
        (thr["deleterious_composite_nats"].as_f64().unwrap()
            - f64::from(canonical.deleterious_composite_nats))
        .abs()
            < 1e-4
    );
    assert!(
        (thr["destabilizing_3d_nats"].as_f64().unwrap()
            - f64::from(MutationalEffectClass::DELETERIOUS_STRUCT3D_NATS))
        .abs()
            < 1e-4
    );
    assert!(
        (thr["favored_consensus_nats"].as_f64().unwrap()
            - f64::from(MutationalEffectClass::FAVORED_CONSENSUS_MIN_NATS))
        .abs()
            < 1e-4
    );

    let guide_raw = server.handle_jsonrpc(JsonRpcRequest {
        jsonrpc: "2.0".to_owned(),
        id: json!(42),
        method: "resources/read".to_owned(),
        params: json!({ "uri": "pvault://guides/scientific-accuracy" }),
    })?;
    let guide_val: Value = serde_json::from_str(&guide_raw)?;
    let content0 = &guide_val["result"]["contents"][0];
    assert_eq!(content0["mimeType"].as_str(), Some("text/markdown"));
    let guide_text = content0["text"].as_str().expect("markdown guide text");
    assert!(
        guide_text.contains("-0.693")
            && guide_text.contains("-1.0")
            && guide_text.contains("+0.50")
            && guide_text.contains("cluster_neff")
            && guide_text.contains("msa_neff"),
        "scientific-accuracy guide must stay synchronized with ScoreThresholdsNatsDto and Neff basis names"
    );
    Ok(())
}

#[test]
fn test_inter_tool_neff_thresholds_and_optimize_audit_consistency() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let wt_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let mut server = build_neff_vep_parity_server(tmp.path(), wt_seq)?;

    let insp = server.call_tool(
        "pvault_inspect_cluster",
        &json!({ "vault": "pfam", "target": 0 }),
    )?;
    let insp_cluster_neff = insp["cluster_neff"]
        .as_f64()
        .expect("inspect_cluster must emit cluster_neff");

    let eval_batch = server.call_tool(
        "pvault_evaluate_construct",
        &json!({
            "vault": "pfam",
            "parent": wt_seq,
            "mutations": ["T3A", "R10A"],
            "cluster": 0
        }),
    )?;
    let chain0 = &eval_batch["chains"][0];
    assert!(
        chain0.get("neff").is_none(),
        "retired ambiguous ChainViabilityDto.neff must remain absent (INV-AUDIT-NEFF-SINGLE-BASIS-1)"
    );
    let eval_cluster_neff = chain0["cluster_neff"]
        .as_f64()
        .expect("evaluate_construct must emit cluster_neff");
    let eval_msa_neff = chain0["msa_neff"]
        .as_f64()
        .expect("evaluate_construct must emit msa_neff");

    let opt = server.call_tool(
        "pvault_optimize_construct",
        &json!({
            "vault": "pfam",
            "target": wt_seq,
            "budget": "1-2",
            "top_k": 3
        }),
    )?;
    let opt_cluster_neff = opt["cluster_neff"]
        .as_f64()
        .expect("optimize_construct must emit cluster_neff");
    let opt_msa_neff = opt["msa_neff"]
        .as_f64()
        .expect("optimize_construct must emit msa_neff");

    assert!(
        (insp_cluster_neff - eval_cluster_neff).abs() <= 0.02,
        "inspect_cluster ({insp_cluster_neff}) vs evaluate_construct ({eval_cluster_neff}) cluster_neff drift"
    );
    assert!(
        (eval_cluster_neff - opt_cluster_neff).abs() <= 0.02,
        "evaluate_construct ({eval_cluster_neff}) vs optimize_construct ({opt_cluster_neff}) cluster_neff drift"
    );
    assert!(
        (eval_msa_neff - opt_msa_neff).abs() <= 0.02,
        "evaluate_construct ({eval_msa_neff}) vs optimize_construct ({opt_msa_neff}) msa_neff drift"
    );
    if let Some(meta_msa_neff) = eval_batch["batch_leaderboard_meta"]["msa_neff"].as_f64() {
        assert!(
            (eval_msa_neff - meta_msa_neff).abs() <= 0.02,
            "chains[0].msa_neff ({eval_msa_neff}) must match batch_leaderboard_meta.msa_neff ({meta_msa_neff})"
        );
    }

    assert_thresholds_and_scientific_accuracy_guide_parity(&mut server, &eval_batch)?;
    Ok(())
}
