//! Stage A2 Reference-Oracle & Coordinate Bijection Integration Suite (`full_length_termini_oracle`).
//!
//! Anchored against biological ground truth for:
//! 1. **E. coli `OtsA` (`P31677`, `474 aa`, `PF00982` at `17–453`)** — verifying full-length vs
//!    `DomainSlice` biophysics, `ExactResidueDecode`, dual-state `ExactBiophysSignature` lookup on
//!    exact unannotated `17–453` (`437 aa`) and `1–474` sequences, `.p3djoin` Stage-1 anchoring,
//!    and `.a3m` coordinate bijection.
//! 2. **Human EGFR (`P00533`, `1,210 aa`, signal peptide `1–24`, TM helix `646–668`, PDB kinase
//!    sub-chain `672–998`)** — verifying mature-chain von Heijne excision iff `has_intact_n_term`,
//!    direct `.p3d` lookup (`1M17_A`), `UnanchoredSubfragment` `.p3djoin` handling, De Morgan laws,
//!    and `has_3d = true` / `is_centroid = true` subset monotonicity.
//! 3. **`DeepClusterMembers` overhang motif recall**, `backup_orthologs` intact full-chain gating,
//!    `ViewportMsaRow` + `PVM2` `BinaryRowHeader` `aligned_span` parity, and universal `.a3m`
//!    header-to-residue bijection (`end - start + 1 == count_non_gap_residues(row)`) across full
//!    core, column-sliced, `OrdinalSeqIdWithSpan`, `ColabFold` monomer PSSM rescue, and multimer `pair.a3m`.

use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_3d::wire::{
    WIRE_MAGIC_TILE, WireConstructViolation, WireViewportRow, WireViewportTile,
    decode_viewport_tile_binary, encode_viewport_tile_binary,
};
use pvault_core::biophysics::BiophysicsSummaryDto;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CanonicalSpan0, CentroidColSpan0, ClusterId, ExperimentalResolution, Percentage, QueryColSpan0,
    Residue, RowWindow, SequenceTermini, StructureSource, TaxId, TopologyMode, VaultEntityKind,
};
use pvault_ingest::a3m_ingest::build_cluster_from_a3m_bytes;
use pvault_query::colabfold::{
    ChainQuery, DEFAULT_MAX_CLUSTERS, MultiClusterMsaQuery, PairedMsaQuery, ParalogPairingStrategy,
    VaultColabFoldExt,
};
use pvault_query::dsl::{
    FilterBiophysicsMode, FilterExpr, FilterPageRequest, FilterRecordProjection,
};
use pvault_query::reader::{
    ClusterSelector, LookupQuery, MsaExportQuery, MsaHeaderFormat, MsaProjectionMode,
    PrositeScanMode, VaultExportExt, VaultViewportExt, ViewportQuery,
};
use pvault_query::service::{
    AlignedSpanDto, ConstructAuditQuery, ConstructCompartmentIntent, MetadataFilterSpec,
    VaultService,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::metadata::{UniProtReferenceTable, resolve_sequence_termini};
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, VaultWriter};
use pvault_test_utils::parse_stockholm_stream;
use roaring::RoaringBitmap;
use std::f32::consts::PI;
use std::io::Cursor;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

fn aa_vec(raw: &str) -> Vec<Residue> {
    raw.bytes().filter_map(Residue::from_ascii).collect()
}

/// Synthesizes deterministic `474 aa` E. coli `OtsA` (`P31677`) where `17..=453` (`0-based` `16..453`,
/// `437 aa`) starts with a hydrophobic stretch that mimics a signal peptide h-region if evaluated
/// at position 0 without `!termini.has_intact_n_term()` gating!
fn synthesize_otsa_p31677_474aa() -> String {
    let mut s = String::with_capacity(474);
    // 1..=16 (16 aa): hydrophilic N-leader (prevents SP detection on full-length 1..=474!)
    s.push_str("MSRLVVVSNRIAPPDE");
    // 17..=453 (437 aa): PF00982 Glycos_transf_20 core starting with MK + 12-aa h-region + AQA cleavage motif!
    s.push_str("MKKLVVLLAVLLVLAFSGSAQAGGLAVGILGALKAAGGLWFGWSGETGNEDQPLKKVKKG");
    while s.len() < 453 {
        s.push_str("ITIGNIWQAYGQALQTSDENGIATPEGWQPGDKVIVPPAKTAQAANARVESG");
    }
    s.truncate(453);
    // 454..=474 (21 aa): C-terminal tail ending with RKDEL
    s.push_str("EKLASQLTPEQAAQLARKDEL");
    assert_eq!(s.len(), 474);
    s
}

/// Synthesizes deterministic `1,210 aa` Human EGFR (`P00533`) with:
/// - `1..=24` (`24 aa`): canonical cleavable signal peptide (`MRPSGTAGAALLALLAALCPASRA`)
/// - `25..=645`: extracellular ectodomain
/// - `646..=668` (`23 aa`): single-pass transmembrane helix (`IATGMVGALLLLLVVALGIGLFM`)
/// - `672..=998` (`327 aa`): cytoplasmic tyrosine kinase domain (`1M17_A`)
/// - `999..=1210` (`212 aa`): C-terminal autophosphorylation tail
fn synthesize_egfr_p00533_1210aa() -> String {
    let mut s = String::with_capacity(1210);
    s.push_str("MRPSGTAGAALLALLAALCPASRA"); // 1..=24 (SP)
    while s.len() < 645 {
        s.push_str("LEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQE");
    }
    s.truncate(645);
    s.push_str("IATGMVGALLLLLVVALGIGLFMRRR"); // 646..=671 (TM 646..=668 + juxtamembrane RRR)
    assert_eq!(s.len(), 671);
    while s.len() < 998 {
        s.push_str("HIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLW");
    }
    s.truncate(998);
    while s.len() < 1210 {
        s.push_str("DDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLNTV");
    }
    s.truncate(1210);
    assert_eq!(s.len(), 1210);
    s
}

struct P3dTestChainSpec<'a> {
    acc: &'a str,
    sec_acc: Option<&'a str>,
    desc: &'a str,
    tax: u32,
    seq_str: &'a str,
    span_start_0based: u16,
    source: StructureSource,
}

fn add_p3d_chain_from_spec(
    writer: &mut StructureVaultWriter,
    spec: &P3dTestChainSpec<'_>,
) -> anyhow::Result<()> {
    let residues = aa_vec(spec.seq_str);
    let angles: Vec<(f32, f32, f32)> = (0..residues.len())
        .map(|i| {
            (
                -60.0 * PI / 180.0 + (i as f32) * 0.0005,
                -45.0 * PI / 180.0,
                PI,
            )
        })
        .collect();
    let atoms = synthesize_ideal_backbone(&residues, &angles);
    let frame0 = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None)?;
    let states_3di = extract_3di_sequence(&frame0.reconstruct_full(&residues)?);
    let span = CanonicalSpan0::from_raw(spec.span_start_0based, u16::try_from(residues.len())?)
        .ok_or_else(|| anyhow::anyhow!("invalid span"))?;
    writer.add_chain(P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec_acc.map(str::to_owned),
        description: spec.desc.to_owned(),
        tax_id: TaxId::new(spec.tax),
        residues,
        span,
        resolution: ExperimentalResolution::from_hundredths(190),
        source: spec.source,
        col0_quality_q: if spec.source.is_experimental() {
            38
        } else {
            93
        },
        col1_worst_quality_q: if spec.source.is_experimental() {
            46
        } else {
            85
        },
        states_3di,
        state0_frame: frame0,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
}

fn build_uniprot_ref_table() -> UniProtReferenceTable {
    let dat = b"\
ID   OTSA_ECOLI              Reviewed;         474 AA.\n\
AC   P31677;\n\
DE   RecName: Full=Trehalose-6-phosphate synthase;\n\
OX   NCBI_TaxID=83333;\n\
PE   1: Evidence at protein level;\n\
//\n\
ID   EGFR_HUMAN              Reviewed;        1210 AA.\n\
AC   P00533;\n\
DE   RecName: Full=Epidermal growth factor receptor;\n\
OX   NCBI_TaxID=9606;\n\
PE   1: Evidence at protein level;\n\
//\n";
    let mut table = UniProtReferenceTable::new();
    table.parse_sprot_dat_reader(&dat[..]).unwrap();
    table
}

fn build_otsa_egfr_full_length_vault(
    dir: &Path,
    otsa: &str,
    egfr: &str,
) -> Arc<VaultReader<LocalMmapStorage>> {
    let otsa_core = &otsa[16..453]; // 437 aa core
    let otsa_a3m = format!(
        ">Q8CORE_ECOLI Core TPS homolog TaxID=83333\n{otsa_core}\n\
         >sp|P31677|OTSA_ECOLI Trehalose-6-phosphate synthase OS=Escherichia coli OX=83333\n{otsa_core}\n\
         >tr|Q9FRAG|FRAG_ECOLI Trehalose synthase (Fragment) OX=83333\n{otsa_core}\n"
    );
    let mut cl_otsa = build_cluster_from_a3m_bytes(otsa_a3m.as_bytes(), "CLU_OTSA")
        .unwrap()
        .unwrap();
    cl_otsa.members[0].termini = SequenceTermini::BOTH_INTACT;
    cl_otsa.members[1].termini = SequenceTermini::BOTH_INTACT;
    cl_otsa.members[1].n_prefix = aa_vec(&otsa[..16]);
    cl_otsa.members[1].c_suffix = aa_vec(&otsa[453..]);
    cl_otsa.members[1].seq_len = u16::try_from(otsa.len()).unwrap();
    cl_otsa.members[2].termini = SequenceTermini::NONE;

    let egfr_a3m = format!(
        ">sp|P00533|EGFR_HUMAN Epidermal growth factor receptor OS=Homo sapiens OX=9606 GN=EGFR\n{egfr}\n"
    );
    let cl_egfr = build_cluster_from_a3m_bytes(egfr_a3m.as_bytes(), "CLU_EGFR")
        .unwrap()
        .unwrap();

    let pv_path = dir.join("sprot_full.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    writer.add_cluster(cl_otsa).unwrap();
    writer.add_cluster(cl_egfr).unwrap();
    writer.finish(&pv_path).unwrap();
    Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).unwrap()).unwrap())
}

fn build_otsa_egfr_domain_slice_vault(
    dir: &Path,
    otsa: &str,
    egfr: &str,
    ref_table: &UniProtReferenceTable,
) -> Arc<VaultReader<LocalMmapStorage>> {
    let otsa_17_453 = &otsa[16..453]; // 437 aa (NONE)
    let egfr_1_165 = &egfr[0..165]; // 165 aa (INTACT_N)
    let egfr_672_998 = &egfr[671..998]; // 327 aa (NONE)
    let egfr_999_1210 = &egfr[998..1210]; // 212 aa (INTACT_C via UniProtReferenceTable 1210 AA!)
    let sto = format!(
        "# STOCKHOLM 1.0\n\
         #=GF ID Glycos_transf_20\n\
         #=GF AC PF00982.25\n\
         #=GS P31677.1/17-453 DE Trehalose-6-phosphate synthase OX=83333\n\
         P31677.1/17-453 {otsa_17_453}\n\
         //\n\
         #=GF ID Recep_L_domain\n\
         #=GF AC PF01030.28\n\
         #=GS P00533.1/1-165 DE EGFR L1 domain OX=9606\n\
         P00533.1/1-165 {egfr_1_165}\n\
         //\n\
         #=GF ID Pkinase_Tyr\n\
         #=GF AC PF07714.21\n\
         #=GS P00533.1/672-998 DE EGFR kinase domain OX=9606\n\
         P00533.1/672-998 {egfr_672_998}\n\
         //\n\
         #=GF ID EGFR_C_tail\n\
         #=GF AC PF99999.1\n\
         #=GS P00533.1/999-1210 DE EGFR C-tail OX=9606\n\
         P00533.1/999-1210 {egfr_999_1210}\n\
         //\n"
    );
    let pv_path = dir.join("pfam_slice.pvault");
    let mut writer =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut cl| {
        for m in &mut cl.members {
            m.termini = resolve_sequence_termini(
                VaultEntityKind::DomainSlice,
                &m.accession,
                &m.description,
                Some(ref_table),
            );
        }
        writer.add_cluster(cl)
    })
    .unwrap();
    writer.finish(&pv_path).unwrap();
    Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).unwrap()).unwrap())
}

fn build_companion_structures_p3d(
    dir: &Path,
    otsa: &str,
    egfr: &str,
    ref_table: &UniProtReferenceTable,
) -> Arc<StructureVaultReader<LocalP3dMmapStorage>> {
    let p3d_path = dir.join("structures.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    add_p3d_chain_from_spec(
        &mut p3d_writer,
        &P3dTestChainSpec {
            acc: "AF-P31677-F1",
            sec_acc: Some("P31677"),
            desc: "AlphaFold OtsA full chain",
            tax: 83333,
            seq_str: otsa,
            span_start_0based: 0,
            source: StructureSource::AfdbSwissProt,
        },
    )
    .unwrap();
    add_p3d_chain_from_spec(
        &mut p3d_writer,
        &P3dTestChainSpec {
            acc: "AF-P00533-F1",
            sec_acc: Some("P00533"),
            desc: "AlphaFold EGFR full chain",
            tax: 9606,
            seq_str: egfr,
            span_start_0based: 0,
            source: StructureSource::AfdbSwissProt,
        },
    )
    .unwrap();
    // Experimental PDB sub-chain 1M17_A covering 672..=998 (0-based start 671, len 327)
    add_p3d_chain_from_spec(
        &mut p3d_writer,
        &P3dTestChainSpec {
            acc: "1M17_A",
            sec_acc: Some("P00533"),
            desc: "Crystal structure of EGFR kinase domain",
            tax: 9606,
            seq_str: &egfr[671..998],
            span_start_0based: 671,
            source: StructureSource::WwPdb,
        },
    )
    .unwrap();
    // Unmapped PDB crystal sub-chain 2GS6_A (no secondary UniProt accession -> exercises direct load_p3d_chain_lookup_dto)
    add_p3d_chain_from_spec(
        &mut p3d_writer,
        &P3dTestChainSpec {
            acc: "2GS6_A",
            sec_acc: None,
            desc: "Crystal structure of active EGFR kinase domain",
            tax: 9606,
            seq_str: &egfr[671..998],
            span_start_0based: 671,
            source: StructureSource::WwPdb,
        },
    )
    .unwrap();
    p3d_writer.resolve_staged_chain_termini(Some(ref_table));
    p3d_writer.finish(&p3d_path).unwrap();
    Arc::new(StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap())
}

fn assert_a3m_row_span_bijection(header: &str, a3m_ascii: &[u8], full_seq_len: Option<u16>) {
    let non_gap_count = a3m_ascii
        .iter()
        .filter(|&&b| b != b'-' && b != b'.')
        .count();
    let first_tok = header.split_whitespace().next().unwrap_or(header);
    if let Some(slash_idx) = first_tok.rfind('/') {
        let span_part = &first_tok[slash_idx + 1..];
        if let Some((s_str, e_str)) = span_part.split_once('-')
            && !s_str.is_empty()
            && !e_str.is_empty()
            && s_str.bytes().all(|b| b.is_ascii_digit())
            && e_str.bytes().all(|b| b.is_ascii_digit())
        {
            let s: usize = s_str.parse().unwrap();
            let e: usize = e_str.parse().unwrap();
            assert!(
                s >= 1 && s <= e,
                "invalid 1-based span in header '{header}'"
            );
            assert_eq!(
                e - s + 1,
                non_gap_count,
                "INV-A3M-SPAN-BIJECTION-1 violated for header '{header}' vs non_gap_count={non_gap_count}"
            );
            return;
        }
    }
    if let Some(seq_len) = full_seq_len
        && non_gap_count > 0
    {
        assert_eq!(
            non_gap_count,
            usize::from(seq_len),
            "un-ranged header '{header}' must emit full seq_len={seq_len} non-gap residues, got {non_gap_count}"
        );
    }
}

#[test]
fn test_otsa_p31677_and_egfr_p00533_biophysics_lookup_and_p3d_join_oracle() {
    let tmp = tempfile::tempdir().unwrap();
    let otsa = synthesize_otsa_p31677_474aa();
    let egfr = synthesize_egfr_p00533_1210aa();
    let ref_table = build_uniprot_ref_table();

    let full_reader = build_otsa_egfr_full_length_vault(tmp.path(), &otsa, &egfr);
    let slice_reader = build_otsa_egfr_domain_slice_vault(tmp.path(), &otsa, &egfr, &ref_table);
    let p3d_reader = build_companion_structures_p3d(tmp.path(), &otsa, &egfr, &ref_table);

    let full_svc =
        VaultService::new(Arc::clone(&full_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    let slice_svc =
        VaultService::new(Arc::clone(&slice_reader)).with_structure_vault(Arc::clone(&p3d_reader));
    full_svc.rebuild_and_save_p3d_join_sidecar().unwrap();
    slice_svc.rebuild_and_save_p3d_join_sidecar().unwrap();

    // 1. VaultOverviewDto & ClusterInspectionDto carrier parity
    assert_eq!(
        full_svc.vault_overview().entity_kind,
        VaultEntityKind::FullLengthProtein
    );
    assert_eq!(
        slice_svc.vault_overview().entity_kind,
        VaultEntityKind::DomainSlice
    );
    let c0_inspect = full_svc
        .inspect_cluster(ClusterSelector::ById(ClusterId::ZERO), 4)
        .unwrap();
    assert_eq!(c0_inspect.entity_kind, VaultEntityKind::FullLengthProtein);
    assert_eq!(c0_inspect.member_count, 3);
    assert_eq!(c0_inspect.intact_n_term_count, 2);
    assert_eq!(c0_inspect.intact_c_term_count, 2);

    // 2. OtsA P31677: full-length (474 aa, BOTH_INTACT, aligned_span = 17..=453) vs DomainSlice 17-453 (NONE)
    let otsa_full_dto = full_svc
        .lookup(LookupQuery::ExactAccession("sp|P31677|OTSA_ECOLI"))
        .unwrap();
    assert_eq!(otsa_full_dto.len(), 1);
    let otsa_rec = &otsa_full_dto[0];
    assert_eq!(otsa_rec.seq_len, 474);
    assert_eq!(otsa_rec.sequence, otsa);
    assert!(otsa_rec.has_intact_n_term());
    assert!(otsa_rec.has_intact_c_term());
    assert_eq!(
        otsa_rec.aligned_span,
        Some(AlignedSpanDto {
            start: 17,
            end: 453
        })
    );
    assert!(!otsa_rec.biophysics.has_signal_peptide);

    // DomainSlice P31677.1/17-453 starts with MKKLVVLLAVLLVLAFSGSAQA, which would falsely trigger
    // von Heijne SP cleavage if evaluated with INTACT_N — verify Termini::NONE suppresses SP cleavage!
    assert!(
        BiophysicsSummaryDto::from_polypeptide(pvault_core::types::PolypeptideSlice::with_termini(
            &aa_vec(&otsa[16..453]),
            SequenceTermini::BOTH_INTACT,
        ))
        .has_signal_peptide,
        "sanity check: un-gated 17-453 slice starts with synthetic SP mimic"
    );
    let otsa_slice_dto = slice_svc
        .lookup(LookupQuery::ExactAccession("P31677.1/17-453"))
        .unwrap();
    assert_eq!(otsa_slice_dto.len(), 1);
    assert!(!otsa_slice_dto[0].has_intact_n_term());
    assert!(!otsa_slice_dto[0].has_intact_c_term());
    assert!(!otsa_slice_dto[0].biophysics.has_signal_peptide);
    assert_eq!(
        otsa_slice_dto[0].aligned_span,
        Some(AlignedSpanDto { start: 1, end: 437 })
    );

    // 3. Dual-state ExactBiophysSignature & .p3d lookup + WHERE algebra parity
    verify_otsa_egfr_exact_hash_and_p3d_lookup(&full_svc, &slice_svc, &otsa, &egfr);
    verify_otsa_egfr_where_laws_and_p3d_anchoring(&full_svc, &slice_svc);
}

fn verify_otsa_egfr_exact_hash_and_p3d_lookup(
    full_svc: &VaultService<LocalMmapStorage>,
    slice_svc: &VaultService<LocalMmapStorage>,
    otsa: &str,
    egfr: &str,
) {
    let slice_res = aa_vec(&otsa[16..453]);
    let by_hash_full_vault = full_svc
        .lookup(LookupQuery::BySequenceHash {
            residues: &slice_res,
            limit: NonZeroU32::new(8).unwrap(),
        })
        .unwrap();
    assert_eq!(
        by_hash_full_vault.len(),
        2,
        "must match BOTH intact centroid Q8CORE_ECOLI and fragment tr|Q9FRAG|FRAG_ECOLI without false negatives"
    );
    let by_hash_slice_vault = slice_svc
        .lookup(LookupQuery::BySequenceHash {
            residues: &slice_res,
            limit: NonZeroU32::new(8).unwrap(),
        })
        .unwrap();
    assert_eq!(by_hash_slice_vault.len(), 1);
    assert_eq!(by_hash_slice_vault[0].accession, "P31677.1/17-453");

    let egfr_res = aa_vec(egfr);
    let egfr_by_hash = full_svc
        .lookup(LookupQuery::BySequenceHash {
            residues: &egfr_res,
            limit: NonZeroU32::new(4).unwrap(),
        })
        .unwrap();
    assert_eq!(egfr_by_hash.len(), 1);
    assert_eq!(egfr_by_hash[0].accession, "sp|P00533|EGFR_HUMAN");
    assert!(egfr_by_hash[0].biophysics.has_signal_peptide);
    assert!(egfr_by_hash[0].biophysics.tm_helices >= 1);

    let bridged_pdb = slice_svc
        .lookup(LookupQuery::ExactAccession("1M17_A"))
        .unwrap();
    assert_eq!(bridged_pdb.len(), 3);
    let pdb_lookup = slice_svc
        .lookup(LookupQuery::ExactAccession("2GS6_A"))
        .unwrap();
    assert_eq!(pdb_lookup.len(), 1);
    let slice_kin = slice_svc
        .lookup(LookupQuery::ExactAccession("P00533.1/672-998"))
        .unwrap();
    assert!(!pdb_lookup[0].has_intact_n_term());
    assert!(!pdb_lookup[0].has_intact_c_term());
    assert_eq!(
        pdb_lookup[0].aligned_span,
        Some(AlignedSpanDto { start: 1, end: 327 })
    );
    assert_eq!(pdb_lookup[0].biophysics, slice_kin[0].biophysics);

    let l1_dto = &slice_svc
        .lookup(LookupQuery::ExactAccession("P00533.1/1-165"))
        .unwrap()[0];
    assert!(l1_dto.has_intact_n_term() && !l1_dto.has_intact_c_term());
    assert!(l1_dto.biophysics.has_signal_peptide);
    let ctail_dto = &slice_svc
        .lookup(LookupQuery::ExactAccession("P00533.1/999-1210"))
        .unwrap()[0];
    assert!(!ctail_dto.has_intact_n_term() && ctail_dto.has_intact_c_term());
}

fn verify_otsa_egfr_where_laws_and_p3d_anchoring(
    full_svc: &VaultService<LocalMmapStorage>,
    slice_svc: &VaultService<LocalMmapStorage>,
) {
    // Full-length P31677 (SeqId 1) and P00533 (SeqId 3) must both have has_3d = true, and
    // P00533 must preserve has_signal_peptide = true AND tm_helices >= 1 even when joined to 3D
    // (1M17_A sub-chain is UnanchoredSubfragment, while AF-P00533-F1 is VerifiedAnchored at 0..1210!)
    let sp_tm_3d = full_svc
        .filter_metadata(
            &MetadataFilterSpec::parse_where(Some(
                "has_signal_peptide = true AND tm_helices >= 1 AND has_3d = true",
            ))
            .unwrap(),
        )
        .unwrap();
    assert!(sp_tm_3d.contains(3));
    assert_eq!(sp_tm_3d.len(), 1);

    // On slice_svc, P31677.1/17-453 (SeqId 0) starts with MKK... and is joined to AF-P31677-F1 via SubChainWindow:
    // neither `motif = '^M-K-K'`, `n_term_gravy(16) > 0.0`, nor `has_signal_peptide = true` may match SeqId 0!
    for pred in [
        "motif = '^M-K-K'",
        "n_term_gravy(16) > 0.0",
        "has_signal_peptide = true",
        "motif = 'K-D-E-L$'",
    ] {
        let a = slice_svc
            .filter_metadata(&MetadataFilterSpec::parse_where(Some(pred)).unwrap())
            .unwrap();
        assert!(
            !a.contains(0),
            "DomainSlice P31677.1/17-453 must not match '{pred}'"
        );
        let a_3d = slice_svc
            .filter_metadata(
                &MetadataFilterSpec::parse_where(Some(&format!("({pred}) AND has_3d = true")))
                    .unwrap(),
            )
            .unwrap();
        assert!(a_3d.is_subset(&a));
        let union = slice_svc
            .filter_metadata(
                &MetadataFilterSpec::parse_where(Some(&format!("({pred}) OR NOT ({pred})")))
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            union.len(),
            4,
            "De Morgan A OR NOT A == U failed for {pred}"
        );
    }

    // Verify ExactResidueDecode page matches lookup biophysics 1:1 on slice_svc
    let page = slice_svc
        .filter_metadata_with_summary(&MetadataFilterSpec::new(FilterExpr::All).with_page(
            FilterPageRequest {
                offset: 0,
                limit: 10,
                projection: FilterRecordProjection {
                    biophysics: FilterBiophysicsMode::ExactResidueDecode,
                    ..FilterRecordProjection::FULL
                },
                ..FilterPageRequest::default()
            },
        ))
        .unwrap();
    assert_eq!(page.summary.records.len(), 4);
    assert!(!page.summary.records[0].biophysics.has_signal_peptide);
    assert!(page.summary.records[1].biophysics.has_signal_peptide);
}

fn build_overhang_test_cluster() -> IngestCluster {
    let core_seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"; // 40 aa
    let mut core_m1 = core_seq.as_bytes().to_vec();
    core_m1[5] = b'A';
    let core_m1_str = std::str::from_utf8(&core_m1).unwrap();
    let a3m = format!(
        ">P70000_CENT Centroid without overhang TaxID=9606\n{core_seq}\n\
         >P70001_INTACT Intact full-length ortholog TaxID=10090\nmggs{core_m1_str}\n\
         >P70002_FRAG Truncated ortholog (Fragment) TaxID=7955\nmggs{core_m1_str}kdel\n\
         >P70003_CTAIL ER-retained ortholog TaxID=83333\n{core_m1_str}kdel\n"
    );
    let mut cl = build_cluster_from_a3m_bytes(a3m.as_bytes(), "PF88888.1")
        .unwrap()
        .unwrap();
    cl.members[0].termini = SequenceTermini::BOTH_INTACT;
    cl.members[1].termini = SequenceTermini::BOTH_INTACT;
    cl.members[2].termini = SequenceTermini::NONE;
    cl.members[3].termini = SequenceTermini::BOTH_INTACT;
    cl
}

#[test]
fn test_deep_cluster_members_overhang_motif_recall_and_backup_ortholog_integrity() {
    let tmp = tempfile::tempdir().unwrap();
    let cl = build_overhang_test_cluster();

    let full_path = tmp.path().join("overhang_full.pvault");
    let mut w_full = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    w_full.add_cluster(cl.clone()).unwrap();
    w_full.finish(&full_path).unwrap();

    let slice_path = tmp.path().join("overhang_slice.pvault");
    let mut w_slice =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    w_slice.add_cluster(cl).unwrap();
    w_slice.finish(&slice_path).unwrap();

    let full_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&full_path).unwrap()).unwrap(),
    ));
    let slice_svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&slice_path).unwrap()).unwrap(),
    ));

    // CentroidFast sees 0 hits because centroid P70000_CENT lacks MGGS and KDEL
    let fast_n = full_svc
        .search_prosite_with_mode(
            "^M-G-G-S",
            &MetadataFilterSpec::default(),
            NonZeroU32::new(10).unwrap(),
            PrositeScanMode::CentroidFast,
        )
        .unwrap();
    assert_eq!(fast_n.dto.matched_seq_count, 0);

    // DeepClusterMembers recalls P70001_INTACT (SeqId 1) via PVPACK11 n_prefix and rejects P70002_FRAG (SeqId 2)!
    let deep_n = full_svc
        .search_prosite_with_mode(
            "^M-G-G-S",
            &MetadataFilterSpec::default(),
            NonZeroU32::new(10).unwrap(),
            PrositeScanMode::DeepClusterMembers,
        )
        .unwrap();
    assert_eq!(deep_n.matched_bitmap, RoaringBitmap::from_iter([1u32]));
    assert_eq!(deep_n.dto.sample_hits.len(), 1);
    assert_eq!(deep_n.dto.sample_hits[0].accession, "P70001_INTACT");
    assert_eq!(deep_n.dto.sample_hits[0].motif_spans[0].start_pos, 1);
    assert_eq!(deep_n.dto.sample_hits[0].motif_spans[0].end_pos, 4);

    // DeepClusterMembers recalls P70003_CTAIL (SeqId 3) via PVPACK11 c_suffix and rejects P70002_FRAG (SeqId 2)!
    let deep_c = full_svc
        .search_prosite_with_mode(
            "K-D-E-L$",
            &MetadataFilterSpec::default(),
            NonZeroU32::new(10).unwrap(),
            PrositeScanMode::DeepClusterMembers,
        )
        .unwrap();
    assert_eq!(deep_c.matched_bitmap, RoaringBitmap::from_iter([3u32]));
    assert_eq!(deep_c.dto.sample_hits[0].motif_spans[0].start_pos, 41);
    assert_eq!(deep_c.dto.sample_hits[0].motif_spans[0].end_pos, 44);

    // Unanchored G-G-S inside n_prefix matches BOTH SeqId 1 and SeqId 2!
    let deep_unanchored = full_svc
        .search_prosite_with_mode(
            "G-G-S",
            &MetadataFilterSpec::default(),
            NonZeroU32::new(10).unwrap(),
            PrositeScanMode::DeepClusterMembers,
        )
        .unwrap();
    assert_eq!(
        deep_unanchored.matched_bitmap,
        RoaringBitmap::from_iter([1u32, 2u32])
    );

    verify_backup_ortholog_integrity(&full_svc, &slice_svc);
}

fn verify_backup_ortholog_integrity(
    full_svc: &VaultService<LocalMmapStorage>,
    slice_svc: &VaultService<LocalMmapStorage>,
) {
    let cys_query = "CCDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVCC";
    let audit_slice = slice_svc
        .audit_construct(&ConstructAuditQuery {
            fasta_or_seq: cys_query,
            vault_name: Some("slice"),
            cluster_selector: Some(ClusterSelector::ById(ClusterId::ZERO)),
            candidate_seqs: None,
            intent: ConstructCompartmentIntent::Cytosolic,
            pairing_strategy: ParalogPairingStrategy::BestIdentity,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            max_active_cols: 16,
            top_k: 8,
            dms_top_k: None,
            include_epistasis: false,
            include_rescue: false,
            batch_construct_seqs: None,
            dms_span_1idx: None,
        })
        .unwrap();
    assert!(
        audit_slice.chains[0].backup_orthologs.is_empty(),
        "DomainSlice vaults must never emit truncated slices as expressible backup_orthologs"
    );

    let audit_full = full_svc
        .audit_construct(&ConstructAuditQuery {
            fasta_or_seq: cys_query,
            vault_name: Some("full"),
            cluster_selector: Some(ClusterSelector::ById(ClusterId::ZERO)),
            candidate_seqs: None,
            intent: ConstructCompartmentIntent::Cytosolic,
            pairing_strategy: ParalogPairingStrategy::BestIdentity,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            max_active_cols: 16,
            top_k: 8,
            dms_top_k: None,
            include_epistasis: false,
            include_rescue: false,
            batch_construct_seqs: None,
            dms_span_1idx: None,
        })
        .unwrap();
    assert!(!audit_full.chains[0].backup_orthologs.is_empty());
    for orth in &audit_full.chains[0].backup_orthologs {
        assert_ne!(
            orth.accession, "P70002_FRAG",
            "non-intact fragment must never be suggested as a backup ortholog"
        );
    }
}

#[test]
fn test_universal_a3m_span_bijection_across_export_viewport_multimer_and_pssm_rescue() {
    let tmp = tempfile::tempdir().unwrap();
    let c_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"; // 30 aa
    let dom2 = "MNPQRSTVWYACDEFGHIKLMNPQRSTVWY"; // 30 aa
    let c_b = "WVYTSRQPNMLKIHGFEDCAWVYTSRQPNM"; // 30 aa
    let c_a_res = aa_vec(c_a);
    let c_b_res = aa_vec(c_b);

    let a3m_a = format!(
        ">sp|P60000|CHA_HUMAN Chain A centroid OX=9606\n{c_a}\n\
         >sp|P60001|CHA_MOUSE Chain A overhang homolog OX=10090\n{c_a}\n\
         >P60002.1/10-39 Pre-sliced homolog OX=7955\n{c_a}\n\
         >sp|P60003|CHA_RESCUE Two-domain rescue member OX=83333\nACDEFGHIKLMN------------------\n"
    );
    let mut cl_a = build_cluster_from_a3m_bytes(a3m_a.as_bytes(), "PF60001.1")
        .unwrap()
        .unwrap();
    cl_a.members[1].n_prefix = aa_vec("MGGSHHHH");
    cl_a.members[1].c_suffix = aa_vec("GSGSGSGSKDEL");
    cl_a.members[1].seq_len = 50;
    cl_a.members[2].termini = SequenceTermini::NONE;
    cl_a.members[3].c_suffix = aa_vec(dom2);
    cl_a.members[3].seq_len = 42;

    let a3m_b = format!(
        ">sp|P61000|CHB_HUMAN Chain B centroid OX=9606\n{c_b}\n\
         >sp|P61001|CHB_MOUSE Chain B overhang homolog OX=10090\n{c_b}\n"
    );
    let mut cl_b = build_cluster_from_a3m_bytes(a3m_b.as_bytes(), "PF60002.1")
        .unwrap()
        .unwrap();
    cl_b.members[1].n_prefix = aa_vec("AAAA");
    cl_b.members[1].c_suffix = aa_vec("GGGGGG");
    cl_b.members[1].seq_len = 40;

    let pv_path = tmp.path().join("bijection.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    writer.add_cluster(cl_a).unwrap();
    writer.add_cluster(cl_b).unwrap();
    writer.finish(&pv_path).unwrap();
    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).unwrap()).unwrap());

    verify_export_and_viewport_bijection(&reader, &c_a_res);
    verify_colabfold_rescue_and_multimer_bijection(&reader, c_a, dom2, &c_b_res);
}

fn verify_export_and_viewport_bijection(
    reader: &VaultReader<LocalMmapStorage>,
    c_a_res: &[Residue],
) {
    let seq_lens = [30u16, 50, 30, 42];
    for fmt in [
        MsaHeaderFormat::Accession,
        MsaHeaderFormat::AccessionOnly,
        MsaHeaderFormat::OrdinalSeqIdWithSpan { centroid_len: 30 },
    ] {
        // Full core export
        let full_rows = reader
            .export_cluster_a3m(&MsaExportQuery {
                cluster_id: ClusterId::ZERO,
                mode: MsaProjectionMode::CentroidAnchored { cols: None },
                header_format: fmt,
                ..MsaExportQuery::default()
            })
            .unwrap();
        assert_eq!(full_rows.len(), 4);
        if fmt == MsaHeaderFormat::AccessionOnly {
            assert_eq!(full_rows[0].header, "sp|P60000|CHA_HUMAN");
            assert_eq!(full_rows[1].header, "sp|P60001|CHA_MOUSE/9-38");
            assert_eq!(full_rows[2].header, "P60002.1/10-39");
            assert_eq!(full_rows[3].header, "sp|P60003|CHA_RESCUE/1-12");
        }
        for (idx, r) in full_rows.iter().enumerate() {
            let len_chk = (!matches!(fmt, MsaHeaderFormat::OrdinalSeqIdWithSpan { .. }))
                .then_some(seq_lens[idx]);
            assert_a3m_row_span_bijection(&r.header, &r.a3m_ascii, len_chk);
        }

        // Column-sliced export (cols 5..20 -> 15 columns)
        let win = CentroidColSpan0::from_raw(5, 15).unwrap();
        let sliced_rows = reader
            .export_cluster_a3m(&MsaExportQuery {
                cluster_id: ClusterId::ZERO,
                mode: MsaProjectionMode::CentroidAnchored { cols: Some(win) },
                header_format: fmt,
                ..MsaExportQuery::default()
            })
            .unwrap();
        if fmt == MsaHeaderFormat::AccessionOnly {
            assert_eq!(sliced_rows[0].header, "sp|P60000|CHA_HUMAN/6-20");
            assert_eq!(sliced_rows[1].header, "sp|P60001|CHA_MOUSE/14-28");
            // Rebased upstream /10-39 + rel 6..=20 -> /15-29!
            assert_eq!(sliced_rows[2].header, "P60002.1/15-29");
            assert_eq!(sliced_rows[3].header, "sp|P60003|CHA_RESCUE/6-12");
        }
        for (idx, r) in sliced_rows.iter().enumerate() {
            let len_chk = (!matches!(fmt, MsaHeaderFormat::OrdinalSeqIdWithSpan { .. }))
                .then_some(seq_lens[idx]);
            assert_a3m_row_span_bijection(&r.header, &r.a3m_ascii, len_chk);
        }

        // QueryProjected sliced export
        let q_win = QueryColSpan0::from_raw(2, 18).unwrap();
        let proj_rows = reader
            .export_cluster_a3m(&MsaExportQuery {
                cluster_id: ClusterId::ZERO,
                mode: MsaProjectionMode::QueryProjected {
                    query: c_a_res,
                    cols: Some(q_win),
                },
                header_format: fmt,
                ..MsaExportQuery::default()
            })
            .unwrap();
        for r in proj_rows.iter().skip(1) {
            let sid_idx = r.seq_id.unwrap().get() as usize;
            let len_chk = (!matches!(fmt, MsaHeaderFormat::OrdinalSeqIdWithSpan { .. }))
                .then_some(seq_lens[sid_idx]);
            assert_a3m_row_span_bijection(&r.header, &r.a3m_ascii, len_chk);
        }
    }

    verify_viewport_pvm2_tile_roundtrip(reader);
}

fn verify_viewport_pvm2_tile_roundtrip(reader: &VaultReader<LocalMmapStorage>) {
    let tile = reader
        .reconstruct_cluster_viewport(&ViewportQuery {
            cluster_id: ClusterId::ZERO,
            filtered_seqs: None,
            rows: RowWindow {
                offset: 0,
                limit: std::num::NonZeroU16::new(10).unwrap(),
            },
            cols: None,
            pinned_query: None,
            clade_profile: None,
        })
        .unwrap();
    assert_eq!(
        tile.member_rows[0].aligned_span,
        AlignedSpanDto { start: 1, end: 30 }
    );
    assert_eq!(
        tile.member_rows[1].aligned_span,
        AlignedSpanDto { start: 9, end: 38 }
    );
    let wire_tile = WireViewportTile {
        cluster_id: tile.cluster_id,
        total_matched_seqs: tile.total_matched_seqs,
        rows: tile.rows,
        cols: tile.cols,
        pinned_query_a3m: None,
        construct_violations: Vec::<WireConstructViolation>::new(),
        member_rows: tile
            .member_rows
            .iter()
            .map(|r| WireViewportRow {
                seq_id: r.seq_id,
                accession: r.accession.clone(),
                tax_id: r.tax_id,
                pct_id_to_centroid: r.pct_id_to_centroid,
                cov_to_centroid: r.cov_to_centroid,
                seq_len: r.seq_len,
                align_start_1based: r.aligned_span.start,
                align_end_1based: r.aligned_span.end,
                a3m_slice: r.a3m_slice.clone(),
            })
            .collect(),
    };
    let encoded = encode_viewport_tile_binary(&wire_tile);
    assert_eq!(&encoded[0..4], &WIRE_MAGIC_TILE);
    let decoded = decode_viewport_tile_binary(&encoded).unwrap();
    assert_eq!(decoded.member_rows[1].align_start_1based, 9);
    assert_eq!(decoded.member_rows[1].align_end_1based, 38);
}

fn verify_colabfold_rescue_and_multimer_bijection(
    reader: &VaultReader<LocalMmapStorage>,
    c_a: &str,
    dom2: &str,
    c_b_res: &[Residue],
) {
    // 1. Two-domain monomer query: [c_a[0..12] + dom2] (42 aa) matches Cluster 0 centroid (pct_id=100 on 12 aa / 40% cov)
    // and rescues sp|P60003|CHA_RESCUE (42 aa == exact query!) to 100% full-length alignment via rescue_member_with_direct_pssm!
    let two_dom_q = format!("{}{dom2}", &c_a[..12]);
    let two_dom_res = aa_vec(&two_dom_q);
    let mut msa_q = MultiClusterMsaQuery::new("101", &two_dom_res);
    msa_q.min_centroid_pct_id = Percentage::ZERO;
    msa_q.header_format = MsaHeaderFormat::AccessionOnly;
    let bundle = reader.synthesize_query_msa(&msa_q).unwrap();
    assert!(!bundle.member_slab.is_empty());
    let mut saw_rescued = false;
    for (span, hdr, seq) in bundle.member_slab.iter_rows() {
        let sid = span.seq_id.unwrap();
        let seq_len = reader.seq_entry(sid).unwrap().seq_len;
        assert_a3m_row_span_bijection(hdr, seq, Some(seq_len));
        if hdr == "sp|P60003|CHA_RESCUE" {
            saw_rescued = true;
        }
    }
    assert!(
        saw_rescued,
        "direct-PSSM rescued full-length member must emit un-ranged header matching all 42 residues"
    );

    // 2. Hetero-multimer paired MSA across Chain A (30 aa) + Chain B (30 aa) on shared TaxID=10090 & 9606
    let c_a_res = aa_vec(c_a);
    let chains = [
        ChainQuery {
            chain_id: 101,
            header: "101",
            residues: &c_a_res,
        },
        ChainQuery {
            chain_id: 102,
            header: "102",
            residues: c_b_res,
        },
    ];
    let paired = reader
        .synthesize_paired_msa(&PairedMsaQuery {
            chains: &chains,
            min_centroid_pct_id: Percentage::new(20).unwrap(),
            max_clusters_per_chain: DEFAULT_MAX_CLUSTERS,
            max_paired_rows: NonZeroU32::new(64).unwrap(),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::AccessionOnly,
            pass_mode: HomologSearchPassMode::TwoPassForced,
        })
        .unwrap();
    assert!(paired.slab.len() >= 2);
    let mouse_idx = paired
        .slab
        .rows
        .iter()
        .position(|r| r.tax_id == TaxId::new(10090).unwrap())
        .expect("paired mouse row");
    assert_eq!(
        paired.slab.row_header(mouse_idx),
        "sp|P60001|CHA_MOUSE/9-38\tsp|P61001|CHB_MOUSE/5-34\tTaxID=10090"
    );
    let non_gap_total = paired
        .slab
        .row_seq(mouse_idx)
        .iter()
        .filter(|&&b| b != b'-' && b != b'.')
        .count();
    assert_eq!(non_gap_total, (38 - 9 + 1) + (34 - 5 + 1));
}
