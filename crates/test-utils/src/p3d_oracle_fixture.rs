//! Deterministic multi-conformer `.p3d` + `FullLengthProtein` + `DomainSlice` `.p3djoin` v9
//! oracle fixture builder (`RM-122` Wave 3 / Pillar 2).

use core::f32::consts::PI;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    CanonicalSpan0, CofactorCode, EntropyBin, ExperimentalResolution, PfamTier, Residue,
    SecondaryStructure, StructureSource, TaxId, TopologyMode, VaultEntityKind,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, P3dVariantInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

/// Combined multi-conformer `.p3d` + `FullLengthProtein` + `DomainSlice` oracle fixture.
pub struct MultiConformerP3dCorpus {
    pub p3d_reader: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    pub full_length_reader: Arc<VaultReader<LocalMmapStorage>>,
    pub domain_slice_reader: Arc<VaultReader<LocalMmapStorage>>,
}

struct ChainSpec<'a> {
    acc: &'a str,
    secondary: &'a str,
    desc: &'a str,
    tax: u32,
    seq: &'a str,
    span_start0: u16,
    source: StructureSource,
    resolution_hundredths: Option<u16>,
    col0_q: u8,
    col1_q: u8,
    per_res_q: Vec<u8>,
    ss_mode: ChainSsMode,
    hinge_rad: Option<f32>,
    cofactors: &'a [&'a str],
}

#[derive(Copy, Clone)]
enum ChainSsMode {
    MostlyHelix,
    MostlySheet,
    BetaSliceInHelixParent {
        slice_start: usize,
        slice_end: usize,
    },
}

struct FixtureSeqs {
    giant: String,
    parent_120: String,
    seq_80: String,
    seq_90: String,
}

fn parse_aa(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

impl<'a> ChainSpec<'a> {
    fn afdb(acc: &'a str, secondary: &'a str, tax: u32, seq: &'a str, q: (u8, u8)) -> Self {
        Self {
            acc,
            secondary,
            desc: acc,
            tax,
            seq,
            span_start0: 0,
            source: StructureSource::AfdbSwissProt,
            resolution_hundredths: None,
            col0_q: q.0,
            col1_q: q.1,
            per_res_q: vec![q.0; seq.len()],
            ss_mode: ChainSsMode::MostlyHelix,
            hinge_rad: None,
            cofactors: &[],
        }
    }

    fn pdb(
        acc: &'a str,
        secondary: &'a str,
        tax: u32,
        seq: &'a str,
        res_h: Option<u16>,
        q: (u8, u8),
    ) -> Self {
        Self {
            acc,
            secondary,
            desc: acc,
            tax,
            seq,
            span_start0: 0,
            source: StructureSource::WwPdb,
            resolution_hundredths: res_h,
            col0_q: q.0,
            col1_q: q.1,
            per_res_q: if q.0 == 0 {
                Vec::new()
            } else {
                vec![q.0; seq.len()]
            },
            ss_mode: ChainSsMode::MostlyHelix,
            hinge_rad: None,
            cofactors: &[],
        }
    }

    fn with_span(mut self, span_start0: u16) -> Self {
        self.span_start0 = span_start0;
        self
    }

    fn with_ss(mut self, ss_mode: ChainSsMode) -> Self {
        self.ss_mode = ss_mode;
        self
    }

    fn with_per_res_q(mut self, per_res_q: Vec<u8>) -> Self {
        self.per_res_q = per_res_q;
        self
    }

    fn with_hinge(mut self, rad: f32) -> Self {
        self.hinge_rad = Some(rad);
        self
    }

    fn with_cofactors(mut self, cofactors: &'a [&'a str]) -> Self {
        self.cofactors = cofactors;
        self
    }
}

fn ss_at(mode: ChainSsMode, idx: usize) -> SecondaryStructure {
    match mode {
        ChainSsMode::MostlyHelix => {
            if idx.is_multiple_of(5) {
                SecondaryStructure::Loop
            } else {
                SecondaryStructure::Helix
            }
        }
        ChainSsMode::MostlySheet => {
            if idx.is_multiple_of(4) {
                SecondaryStructure::Loop
            } else {
                SecondaryStructure::Sheet
            }
        }
        ChainSsMode::BetaSliceInHelixParent {
            slice_start,
            slice_end,
        } => {
            if (slice_start..slice_end).contains(&idx) {
                SecondaryStructure::Sheet
            } else {
                SecondaryStructure::Helix
            }
        }
    }
}

fn build_hinge_variants(
    residues: &[Residue],
    angles0: &[(f32, f32, f32)],
    frame0: &AnchoredTorsionFrame,
    spec: &ChainSpec<'_>,
) -> anyhow::Result<Vec<P3dVariantInput>> {
    let Some(amp) = spec.hinge_rad else {
        return Ok(Vec::new());
    };
    let mut angles1 = angles0.to_vec();
    let h_start = residues.len() / 3;
    let h_end = (h_start + 10).min(residues.len());
    for a in &mut angles1[h_start..h_end] {
        a.0 += amp;
        a.1 -= amp * 0.8;
    }
    let atoms1 = synthesize_ideal_backbone(residues, &angles1);
    let frame1 = AnchoredTorsionFrame::from_cartesian(residues, &atoms1, None)?;
    Ok(vec![P3dVariantInput {
        delta: ConformationDelta::extract(frame0, &frame1, 0)?,
        condition_dict_id: 0,
        source: spec.source,
        mean_quality_q: spec.col0_q,
    }])
}

fn build_chain_input(spec: &ChainSpec<'_>) -> anyhow::Result<P3dChainInput> {
    let residues = parse_aa(spec.seq);
    let (phi_deg, psi_deg) = match spec.ss_mode {
        ChainSsMode::MostlySheet => (-135.0_f32, 135.0_f32),
        ChainSsMode::MostlyHelix | ChainSsMode::BetaSliceInHelixParent { .. } => (-58.0, -47.0),
    };
    let angles0: Vec<(f32, f32, f32)> = (0..residues.len())
        .map(|i| {
            (
                phi_deg * PI / 180.0 + (i as f32) * 0.001,
                psi_deg * PI / 180.0,
                PI,
            )
        })
        .collect();
    let atoms0 = synthesize_ideal_backbone(&residues, &angles0);
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None)?;
    for (i, t) in frame0.torsions.iter_mut().enumerate() {
        t.packed_meta = t
            .packed_meta
            .with_secondary_structure(ss_at(spec.ss_mode, i));
    }
    if !spec.per_res_q.is_empty() {
        frame0 = frame0.with_quality_q(spec.per_res_q.clone())?;
    }
    let variants = build_hinge_variants(&residues, &angles0, &frame0, spec)?;
    let bound_cofactors: Vec<CofactorCode> = spec
        .cofactors
        .iter()
        .filter_map(|code| CofactorCode::from_hetatm_comp_id(code))
        .collect();
    let contact_positions = if bound_cofactors.is_empty() {
        Vec::new()
    } else {
        vec![3, 7]
    };
    let span = CanonicalSpan0::from_raw(spec.span_start0, u16::try_from(residues.len())?)
        .ok_or_else(|| anyhow::anyhow!("invalid CanonicalSpan0 for {}", spec.acc))?;
    Ok(P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: Some(spec.secondary.to_owned()),
        description: spec.desc.to_owned(),
        tax_id: TaxId::new(spec.tax),
        residues,
        span,
        resolution: spec
            .resolution_hundredths
            .and_then(ExperimentalResolution::from_hundredths),
        source: spec.source,
        col0_quality_q: spec.col0_q,
        col1_worst_quality_q: spec.col1_q,
        states_3di: extract_3di_sequence(&atoms0),
        state0_frame: frame0,
        variants,
        bound_cofactors,
        cofactor_contact_positions: contact_positions,
    })
}

fn build_fixture_sequences() -> FixtureSeqs {
    let mut giant = String::with_capacity(1_120);
    giant.push_str("MKTCCSHDACKCKGGS");
    while giant.len() < 1_116 {
        giant.push_str("ACDEFGHIKLMNPQRSTVWY");
    }
    giant.truncate(1_116);
    giant.push_str("KDEL");
    FixtureSeqs {
        giant,
        parent_120: "MKTCSHDACKCKACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGKL".to_owned(),
        seq_80: "MKTCCSHDACKCKACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDKDEL".to_owned(),
        seq_90: "MKTACDEFGHIKLMNPQRSTVWYCKCKSHDAAACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQKDEL".to_owned(),
    }
}

fn add_giant_and_slice_chains(
    pw: &mut StructureVaultWriter,
    seqs: &FixtureSeqs,
) -> anyhow::Result<()> {
    let mut pred_q_120 = vec![95u8; 120];
    for (i, q) in pred_q_120[40..86].iter_mut().enumerate() {
        *q = if i == 0 { 58 } else { 70 };
    }
    let mut exp_q_120 = vec![24u8; 120];
    for (i, q) in exp_q_120[40..86].iter_mut().enumerate() {
        *q = if i == 0 { 120 } else { 96 };
    }
    let beta_in_helix = ChainSsMode::BetaSliceInHelixParent {
        slice_start: 40,
        slice_end: 86,
    };
    let specs = [
        ChainSpec::afdb("AF-P10000-F1", "P10000", 9606, &seqs.giant, (94, 82)),
        ChainSpec::pdb(
            "1EXP_A",
            "P10000",
            9606,
            &seqs.giant[0..220],
            Some(160),
            (36, 48),
        )
        .with_hinge(0.30)
        .with_cofactors(&["ZN"]),
        ChainSpec::pdb(
            "2EXP_B",
            "P10000",
            9606,
            &seqs.giant[300..610],
            Some(290),
            (88, 116),
        )
        .with_span(300)
        .with_ss(ChainSsMode::MostlySheet),
        ChainSpec::afdb("AF-P10001-F1", "P10001", 9606, &seqs.parent_120, (85, 58))
            .with_per_res_q(pred_q_120)
            .with_ss(beta_in_helix),
        ChainSpec::pdb(
            "3PDB_A",
            "P10001",
            9606,
            &seqs.parent_120,
            Some(185),
            (44, 64),
        )
        .with_hinge(0.18)
        .with_cofactors(&["MG"]),
        ChainSpec::pdb(
            "4PDB_A",
            "P10002",
            10090,
            &seqs.parent_120,
            Some(140),
            (52, 120),
        )
        .with_per_res_q(exp_q_120)
        .with_ss(beta_in_helix)
        .with_cofactors(&["ZN"]),
        ChainSpec::pdb(
            "5PDB_B",
            "P10002",
            10090,
            &seqs.parent_120,
            Some(320),
            (104, 136),
        )
        .with_ss(ChainSsMode::MostlySheet)
        .with_hinge(0.45),
    ];
    for spec in &specs {
        pw.add_chain(build_chain_input(spec)?)?;
    }
    Ok(())
}

fn add_nmr_quad_and_orphan_chains(
    pw: &mut StructureVaultWriter,
    seqs: &FixtureSeqs,
) -> anyhow::Result<()> {
    let beta_in_helix = ChainSsMode::BetaSliceInHelixParent {
        slice_start: 40,
        slice_end: 86,
    };
    let specs = [
        ChainSpec::pdb("6NMR_A", "P10003", 562, &seqs.parent_120, None, (0, 0))
            .with_ss(beta_in_helix),
        ChainSpec::afdb("AF-P10004-F1", "P10004", 9606, &seqs.seq_80, (76, 62)),
        ChainSpec::afdb("AF-P10005-F1", "P10005", 7955, &seqs.seq_90, (89, 74)),
        ChainSpec::pdb("7PDB_A", "P10005", 7955, &seqs.seq_90, Some(175), (38, 50))
            .with_cofactors(&["FE"]),
        ChainSpec::pdb("7PDB_B", "P10005", 7955, &seqs.seq_90, Some(230), (60, 72))
            .with_ss(ChainSsMode::MostlySheet)
            .with_cofactors(&["CA"]),
        ChainSpec::pdb("7PDB_C", "P10005", 7955, &seqs.seq_90, Some(265), (70, 84)),
        ChainSpec::afdb(
            "9ORP_A",
            "Q9ORPHAN",
            9606,
            "MWWYFFHHQQNNDDKKRRVVLLIIPPGGSSAASTTTMWWYFFHHQQNNDDKKRRVVLLII",
            (91, 84),
        )
        .with_cofactors(&["ZN"]),
    ];
    for spec in &specs {
        pw.add_chain(build_chain_input(spec)?)?;
    }
    Ok(())
}

fn write_full_length_pvault(path: &Path, seqs: &FixtureSeqs) -> anyhow::Result<()> {
    let seq_60 = &seqs.seq_80[0..60];
    let seq_140 = format!("{}ACDEFGHIKLMNPQRSTVWY", seqs.parent_120);
    let giant_no3d = format!("MKT{}", &seqs.giant[3..1_050]);
    let mut flw = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    let fl_rows: &[(&str, &str, &str, Option<u32>, &str)] = &[
        (
            "PF70000.1",
            "sp|P10000|GNT_HUMAN",
            "Giant multi-chain protein OS=Homo sapiens OX=9606 GN=GNT1 PE=1",
            Some(9606),
            &seqs.giant,
        ),
        (
            "PF70001.1",
            "sp|P10001|MIX_HUMAN",
            "Mixed AFDB+PDB protein OS=Homo sapiens OX=9606 GN=MIX1 PE=1",
            Some(9606),
            &seqs.parent_120,
        ),
        (
            "PF70002.1",
            "sp|P10002|EXP_MOUSE",
            "Experimental-only PDB protein OS=Mus musculus OX=10090 GN=EXP2 PE=1",
            Some(10090),
            &seqs.parent_120,
        ),
        (
            "PF70003.1",
            "tr|P10003|NMR_ECOLI",
            "NMR-only protein OS=Escherichia coli OX=562 GN=NMR3 PE=2",
            Some(562),
            &seqs.parent_120,
        ),
        (
            "PF70004.1",
            "sp|P10004|AF1_HUMAN",
            "Single AFDB protein OS=Homo sapiens OX=9606 GN=AF1 PE=1",
            Some(9606),
            &seqs.seq_80,
        ),
        (
            "PF70005.1",
            "sp|P10005|QUAD_DANRE",
            "Four-chain protein OS=Danio rerio OX=7955 GN=QUAD5 PE=1",
            Some(7955),
            &seqs.seq_90,
        ),
        (
            "PF70006.1",
            "tr|P10006|NO3D_HUMAN",
            "Zero-3D protein A OS=Homo sapiens OX=9606 GN=NO3DA PE=3",
            Some(9606),
            seq_60,
        ),
        (
            "PF70007.1",
            "tr|P10007|NO3D_MOUSE",
            "Zero-3D protein B OS=Mus musculus OX=10090 GN=NO3DB PE=4",
            Some(10090),
            &seq_140,
        ),
        (
            "PF70008.1",
            "tr|P10008|NO3D_NULL",
            "Zero-3D long unannotated protein",
            None,
            &giant_no3d,
        ),
    ];
    for (idx, &(fac, acc, desc, tax, seq)) in fl_rows.iter().enumerate() {
        let residues = parse_aa(seq);
        let slen = u16::try_from(residues.len())?;
        flw.add_cluster(IngestCluster {
            family_accession: fac.to_owned(),
            family_id_name: format!("FlFam{idx}"),
            col_entropy_bins: vec![EntropyBin::Conserved; residues.len()],
            centroid: residues,
            members: vec![IngestMember::centroid(
                acc.to_owned(),
                desc.to_owned(),
                tax.and_then(TaxId::new),
                slen,
            )],
        })?;
    }
    flw.finish(path)
}

fn write_domain_slice_pvault(path: &Path, seqs: &FixtureSeqs) -> anyhow::Result<()> {
    let beta_sub = &seqs.parent_120[40..86];
    let seq_60 = &seqs.seq_80[0..60];
    let slice_sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID BetaPred\n#=GF AC PF81001.1\nP10001/41-86 {beta_sub}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID BetaExp\n#=GF AC PF81002.1\nP10002/41-86 {beta_sub}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID BetaNmr\n#=GF AC PF81003.1\nP10003/41-86 {beta_sub}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID FullParent\n#=GF AC PF81004.1\nP10001/1-120 {parent_120}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID SingleAf\n#=GF AC PF81005.1\nP10004/1-80 {seq_80}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID Zero3dSlice\n#=GF AC PF81006.1\nP10006/1-60 {seq_60}\n//\n"
        ),
        beta_sub = beta_sub,
        parent_120 = seqs.parent_120,
        seq_80 = seqs.seq_80,
        seq_60 = seq_60,
    );
    let mut slw =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(slice_sto.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        slw.add_cluster_with_tiers(c, &tiers)
    })?;
    slw.finish(path)
}

/// Builds the deterministic multi-conformer `.p3d` + `FullLengthProtein` + `DomainSlice`
/// fixtures inside `dir` (caller builds/attaches `.p3djoin` v9 via `VaultService`).
pub fn build_multi_conformer_p3d_corpus(dir: &Path) -> anyhow::Result<MultiConformerP3dCorpus> {
    let seqs = build_fixture_sequences();
    let p3d_path = dir.join("multi_conf_oracle.p3d");
    let mut pw = StructureVaultWriter::new();
    add_giant_and_slice_chains(&mut pw, &seqs)?;
    add_nmr_quad_and_orphan_chains(&mut pw, &seqs)?;
    pw.finish(&p3d_path)?;

    let fl_path = dir.join("multi_conf_fl.pvault");
    write_full_length_pvault(&fl_path, &seqs)?;

    let slice_path = dir.join("multi_conf_slice.pvault");
    write_domain_slice_pvault(&slice_path, &seqs)?;

    Ok(MultiConformerP3dCorpus {
        p3d_reader: Arc::new(StructureVaultReader::open_path(&p3d_path)?),
        full_length_reader: Arc::new(VaultReader::open(LocalMmapStorage::open(&fl_path)?)?),
        domain_slice_reader: Arc::new(VaultReader::open(LocalMmapStorage::open(&slice_path)?)?),
    })
}
