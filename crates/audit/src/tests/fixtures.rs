use super::super::diagnostics::{ChainDiagnosticsInput, build_single_chain_diagnostics};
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

pub(super) fn build_test_chain_diagnostics_with_motifs(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    include_rescue: bool,
    liability_motifs: &[super::super::chain_eval::StructuredLiabilityMotif],
    nglyc_spans: &[ConstructSpan1],
    quaternary_interface_mask: &[bool],
) -> Vec<ConstructDiagnosticItemDto> {
    build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain,
        intent,
        is_multimer: false,
        include_rescue,
        liability_motifs,
        nglyc_spans,
        quaternary_interface_mask,
        post_sp_cys_count: chain.cys_count,
        fitness_abstained_pct_id: None,
        crop_abstention_reason: None,
        is_cropped_slice: false,
    })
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
    let partial_seq = dag1[29..422].to_vec();
    let pi = std::f32::consts::PI;
    let helix_angles = vec![(-57.0 * pi / 180.0, -47.0 * pi / 180.0, pi); partial_seq.len()];
    let partial_atoms = pvault_3d::nerf::synthesize_ideal_backbone(&partial_seq, &helix_angles);
    let mut partial_p3d = build_synthetic_precomputed_3d(
        &partial_seq,
        partial_atoms,
        CanonicalSpan0::from_raw(0, 393),
    );
    partial_p3d.rep_residues.clone_from(&dag1);
    let (_, full_hoisted) = build_single_sequence_clade_and_hoisted(&dag1);
    let cid = ClusterId::new(1).expect("valid cid");
    let full_clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 20,
        total_cluster_seqs: 20,
        neff: 15.0,
        neff_per_sqrt_len: 1.5,
        foldability_tier: pvault_query::reader::FoldabilityTier::InsufficientShallow,
        centroid_residues: dag1.clone(),
        columns: dag1
            .iter()
            .enumerate()
            .map(|(idx, &r)| {
                let mut counts = [0u32; Residue::COUNT];
                counts[r.as_usize()] = 8;
                counts[Residue::E.as_usize()] += 12;
                pvault_query::reader::ColumnConservationStats::from_counts(
                    CentroidCol0::try_from_usize(idx).expect("col"),
                    &counts,
                    20,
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

pub(super) fn build_wave6_p3d_vault_chain(
    accession: &str,
    seq_str: &str,
    core_range_1based: std::ops::RangeInclusive<usize>,
    span_0based: (u16, u16),
) -> (Vec<Residue>, pvault_storage::p3d::P3dChainInput) {
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{StructureSource, TaxId};

    let full_res: Vec<Residue> = seq_str.bytes().filter_map(Residue::from_ascii).collect();
    let s0 = usize::from(span_0based.0);
    let e0 = s0 + usize::from(span_0based.1);
    let modeled_res = full_res[s0..e0].to_vec();
    let pi = std::f32::consts::PI;
    let angles = vec![(-60.0 * pi / 180.0, -45.0 * pi / 180.0, pi); modeled_res.len()];
    let atoms0 = synthesize_ideal_backbone(&modeled_res, &angles);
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
