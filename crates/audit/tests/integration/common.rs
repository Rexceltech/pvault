//! Shared synthetic fixture builders and assertion helpers for `pvault-audit` integration tests.

use pvault_3d::math::dist_sq;
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_audit::{ConstructAuditReportDto, check_report_coherence};
use pvault_core::types::{
    CanonicalSpan0, CofactorCode, ExperimentalResolution, Residue, StructureSource, TaxId,
    TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub(crate) fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

pub(crate) fn mutate_ascii(base: &str, subs: &[(usize, u8)]) -> String {
    let mut bytes = base.as_bytes().to_vec();
    for &(idx0, aa) in subs {
        bytes[idx0] = aa;
    }
    String::from_utf8(bytes).expect("ascii")
}

pub(crate) fn assert_coherent(label: &str, rep: &ConstructAuditReportDto) {
    let violations = check_report_coherence(rep);
    assert!(
        violations.is_empty(),
        "{label}: coherence violations: {violations:?}"
    );
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Small dihedral grid integers (-120..=140) are exact in f32"
)]
pub(crate) fn compact_alpha_hairpin_turn() -> [(f32, f32, f32); 3] {
    static TURN: OnceLock<[(f32, f32, f32); 3]> = OnceLock::new();
    *TURN.get_or_init(|| {
        let pi = std::f32::consts::PI;
        let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
        let dummy = vec![Residue::A; 54];
        let mut best_contacts = 0usize;
        let mut best_turn = [
            (-90.0_f32.to_radians(), 120.0_f32.to_radians(), pi),
            (60.0_f32.to_radians(), 30.0_f32.to_radians(), pi),
            (-100.0_f32.to_radians(), 130.0_f32.to_radians(), pi),
        ];
        for phi1 in [-120_i32, -80, 60] {
            for psi1 in [-30_i32, 90, 140] {
                for phi2 in [-100_i32, 60, 90] {
                    for psi2 in [-30_i32, 30, 120] {
                        let mut angles = vec![helix; 54];
                        angles[25] = ((phi1 as f32).to_radians(), (psi1 as f32).to_radians(), pi);
                        angles[26] = ((phi2 as f32).to_radians(), (psi2 as f32).to_radians(), pi);
                        angles[27] = (-90.0_f32.to_radians(), 135.0_f32.to_radians(), pi);
                        let atoms = synthesize_ideal_backbone(&dummy, &angles);
                        let mut contacts = 0usize;
                        let mut min_d2 = f32::MAX;
                        for i in 0..24 {
                            for j in 30..54 {
                                let d2 = dist_sq(atoms[i].ca, atoms[j].ca);
                                min_d2 = min_d2.min(d2);
                                if d2 <= 64.0 {
                                    contacts += 1;
                                }
                            }
                        }
                        if min_d2 >= 14.0 && contacts > best_contacts {
                            best_contacts = contacts;
                            best_turn = [angles[25], angles[26], angles[27]];
                            if best_contacts >= 28 {
                                return best_turn;
                            }
                        }
                    }
                }
            }
        }
        best_turn
    })
}

pub(crate) fn compact_globular_angles(len: usize) -> Vec<(f32, f32, f32)> {
    let pi = std::f32::consts::PI;
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi);
    let mut angles = vec![helix; len];
    if len < 30 {
        return angles;
    }
    let turn = compact_alpha_hairpin_turn();
    let stride = if len < 50 { len / 2 } else { 22 };
    let mut pos = stride;
    while pos + 8 < len {
        angles[pos] = turn[0];
        angles[pos + 1] = turn[1];
        angles[pos + 2] = turn[2];
        pos += stride + 3;
    }
    angles
}

pub(crate) fn synthesize_globular_backbone(residues: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let angles = compact_globular_angles(residues.len());
    synthesize_ideal_backbone(residues, &angles)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Synthetic test chain length is well below 2^24"
)]
pub(crate) fn synthesize_compact_globular_backbone(
    residues: &[Residue],
) -> Vec<BackboneResidueAtoms> {
    let pi = std::f32::consts::PI;
    let angles = vec![(-58.0_f32.to_radians(), -47.0_f32.to_radians(), pi); residues.len()];
    let mut atoms = synthesize_ideal_backbone(residues, &angles);
    for (idx, a) in atoms.iter_mut().enumerate() {
        let t = idx as f32;
        let radius = 10.5 + 3.0 * (t * 0.17).sin();
        let angle = t * 0.41;
        let z = (t * 0.27).cos() * 8.5;
        let ca = [radius * angle.cos(), radius * angle.sin(), z];
        let delta = [ca[0] - a.ca[0], ca[1] - a.ca[1], ca[2] - a.ca[2]];
        for p in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
            p[0] += delta[0];
            p[1] += delta[1];
            p[2] += delta[2];
        }
    }
    atoms
}

fn build_stockholm_cluster_impl(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
    rows: usize,
    stride_mod: usize,
    preserve_cys: bool,
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n");
    let _ = writeln!(sto, "{centroid_acc} {centroid_seq}");
    let alts = b"DEKRNQSTAVIL";
    let base = centroid_seq.as_bytes();
    for row in 1..=rows {
        let mut s = base.to_vec();
        for (col, slot) in s.iter_mut().enumerate() {
            if (preserve_cys && *slot == b'C') || protected_cols0.contains(&col) {
                continue;
            }
            if (col + row * 7) % stride_mod == 0 {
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

pub(crate) fn build_deep_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    build_stockholm_cluster_impl(
        fam_id,
        centroid_acc,
        centroid_seq,
        protected_cols0,
        20,
        17,
        false,
    )
}

pub(crate) fn build_deep_stockholm_cluster_cys_preserved(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    build_stockholm_cluster_impl(
        fam_id,
        centroid_acc,
        centroid_seq,
        protected_cols0,
        18,
        21,
        true,
    )
}

pub(crate) struct ExperimentalP3dChainSpec<'a> {
    pub(crate) accession: &'a str,
    pub(crate) secondary_accession: Option<&'a str>,
    pub(crate) seq: &'a str,
    pub(crate) atoms: &'a [BackboneResidueAtoms],
    pub(crate) resolution_a: f32,
    pub(crate) cofactors: Vec<CofactorCode>,
    pub(crate) cofactor_contacts: Vec<u16>,
}

pub(crate) fn make_experimental_chain_from_atoms(
    spec: ExperimentalP3dChainSpec<'_>,
) -> P3dChainInput {
    let residues = parse_res(spec.seq);
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(&residues, spec.atoms, None).expect("valid frame");
    frame.quality_q = vec![20u8; residues.len()];
    let len_u16 = u16::try_from(residues.len()).expect("len u16");
    P3dChainInput {
        accession: spec.accession.to_owned(),
        secondary_accession: spec.secondary_accession.map(str::to_owned),
        description: format!("Experimental {}", spec.accession),
        tax_id: TaxId::new(9606),
        residues,
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(spec.resolution_a),
        source: StructureSource::WwPdb,
        col0_quality_q: 20,
        col1_worst_quality_q: 20,
        states_3di: extract_3di_sequence(spec.atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: spec.cofactors,
        cofactor_contact_positions: spec.cofactor_contacts,
    }
}

pub(crate) fn make_experimental_p3d_chain(
    accession: &str,
    secondary_accession: Option<&str>,
    seq: &str,
    resolution_a: f32,
) -> P3dChainInput {
    let residues = parse_res(seq);
    let atoms = synthesize_compact_globular_backbone(&residues);
    make_experimental_chain_from_atoms(ExperimentalP3dChainSpec {
        accession,
        secondary_accession,
        seq,
        atoms: &atoms,
        resolution_a,
        cofactors: Vec::new(),
        cofactor_contacts: Vec::new(),
    })
}

pub(crate) fn build_sto_vault_service(
    dir: &Path,
    name: &str,
    sto: &str,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse stockholm");
    let vault_path = dir.join(format!("{name}.pvault"));
    writer.finish(&vault_path).expect("finish pv");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );
    VaultService::new(reader)
}

pub(crate) fn build_sto_p3d_service(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let svc = build_sto_vault_service(dir, "canary", sto);
    if p3d_chains.is_empty() {
        return svc;
    }
    let p3d_path = dir.join("canary.p3d");
    let mut p3d_writer = StructureVaultWriter::new();
    for ch in p3d_chains {
        p3d_writer.add_chain(ch).expect("add p3d chain");
    }
    p3d_writer.finish(&p3d_path).expect("finish p3d");
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d"),
    );
    let svc = svc.with_structure_vault(p3d);
    svc.prewarm_p3d_join_index();
    svc
}
