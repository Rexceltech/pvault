//! Wave 5 Public Model-Organism Construct Audit Golden Corpus (`E. coli OtsA` Homodimer &
//! `Neorhizobium galegae` `nifABDENQ` Nitrogenase Metalloenzyme Operon).

use pvault_audit::{ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::{ConstructCompartmentIntent, ConstructPreFlightStatus};
use pvault_core::types::TopologyMode;
use pvault_query::reader::VaultReader;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const ECOLI_OTSA_FASTA: &str = include_str!("../fixtures/audit_corpus/ecoli_otsa_homodimer.fasta");
const NEOGA_NIF_FASTA: &str =
    include_str!("../fixtures/audit_corpus/neorhizobium_galegae_nif_abdenq.fasta");

fn parse_fasta_entries(raw: &str) -> Vec<(String, String)> {
    let mut entries = Vec::new();
    let mut cur_hdr = String::new();
    let mut cur_seq = String::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(hdr) = trimmed.strip_prefix('>') {
            if !cur_hdr.is_empty() {
                entries.push((std::mem::take(&mut cur_hdr), std::mem::take(&mut cur_seq)));
            }
            hdr.clone_into(&mut cur_hdr);
        } else {
            cur_seq.push_str(trimmed);
        }
    }
    if !cur_hdr.is_empty() {
        entries.push((cur_hdr, cur_seq));
    }
    entries
}

/// Mutates up to 2 non-Cys, non-His, non-Gly/Pro aliphatic positions (`A <-> S`, `V <-> I`) so
/// the clade consensus differs slightly from the wild-type query while keeping all Cys/His intact.
fn synthesize_clade_ortholog(wt_seq: &str) -> String {
    let mut out = String::with_capacity(wt_seq.len());
    let mut edits = 0usize;
    for (idx, b) in wt_seq.bytes().enumerate() {
        let ch = if edits < 2 && idx > 25 && idx + 25 < wt_seq.len() {
            match b {
                b'V' => {
                    edits += 1;
                    'I'
                }
                b'A' if edits == 1 => {
                    edits += 1;
                    'S'
                }
                _ => char::from(b),
            }
        } else {
            char::from(b)
        };
        out.push(ch);
    }
    out
}

fn build_public_corpus_reader(dir: &Path) -> Arc<VaultReader<LocalMmapStorage>> {
    let vault_path = dir.join("public_audit_corpus.pvault");
    let mut sto = String::new();
    let otsa_entries = parse_fasta_entries(ECOLI_OTSA_FASTA);
    let nif_entries = parse_fasta_entries(NEOGA_NIF_FASTA);

    let mut families: Vec<(&str, &str, &str)> = vec![("OTSA_Fam", "PF00982.1", &otsa_entries[0].1)];
    let nif_names = [
        ("NifA_Fam", "PF00158.1"),
        ("NifB_Fam", "PF04055.1"),
        ("NifD_Fam", "PF00148.1"),
        ("NifN_Fam", "PF00148.2"),
        ("NifE_Fam", "PF00148.3"),
        ("NifQ_Fam", "PF09362.1"),
    ];
    for ((fam_id, pfam_ac), (_, seq)) in nif_names.iter().zip(nif_entries.iter()) {
        families.push((fam_id, pfam_ac, seq.as_str()));
    }

    for (f_idx, (fam_id, pfam_ac, wt_seq)) in families.into_iter().enumerate() {
        let ortho = synthesize_clade_ortholog(wt_seq);
        let len = ortho.len();
        let _ = writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID {fam_id}\n#=GF AC {pfam_ac}");
        for m in 0..6u32 {
            let tid = 100_000 + u32::try_from(f_idx).unwrap_or(0) * 10 + m;
            let _ = writeln!(
                sto,
                "#=GS {fam_id}_{m}/1-{len} DE {fam_id} homolog TaxID={tid}"
            );
        }
        for m in 0..6u32 {
            let _ = writeln!(sto, "{fam_id}_{m}/1-{len} {ortho}");
        }
        sto.push_str("//\n");
    }

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse public corpus stockholm");
    writer
        .finish(&vault_path)
        .expect("finish public corpus vault");
    Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open vault"))
            .expect("read vault"),
    )
}

#[test]
fn wave5_public_otsa_and_neoga_nif_abdenq_golden_guardrails() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = VaultService::new(build_public_corpus_reader(dir.path()));

    // 1. E. coli OtsA homodimer: zero Errors and zero false-positive topology/isoelectric/cleavage
    //    warnings; the sole Warning is CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW (Protein-Sol ~0.11 < 0.35),
    //    corroborated by Niwa et al. (2009) eSol experimental cell-free solubility = 30%.
    let mut q_otsa = ConstructAuditQuery::new(ECOLI_OTSA_FASTA);
    q_otsa.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_otsa = svc.audit_construct(&q_otsa).expect("audit OtsA");
    assert_eq!(rep_otsa.chains.len(), 2);
    assert_eq!(rep_otsa.error_count, 0, "{:?}", rep_otsa.issues);
    assert!(
        rep_otsa.chains[0]
            .protein_sol_score
            .is_some_and(|s| s > 0.05 && s < 0.35),
        "Expected OtsA Protein-Sol < 0.35 (eSol 30%), got {:?}",
        rep_otsa.chains[0].protein_sol_score
    );
    let otsa_warnings: Vec<&str> = rep_otsa
        .issues
        .iter()
        .filter(|d| d.severity == pvault_audit::AuditIssueSeverity::Warning)
        .map(|d| d.code.as_str())
        .collect();
    assert_eq!(
        otsa_warnings,
        vec!["CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW"],
        "OtsA must emit only the experimentally corroborated Protein-Sol Warning: {:?}",
        rep_otsa.issues
    );
    assert_eq!(rep_otsa.chains[1].identical_to_chain_id, Some(1));
    assert!(
        !rep_otsa
            .issues
            .iter()
            .any(|d| d.code.as_str() == "DUPLICATE_CHAIN_SEQUENCE"),
        "DUPLICATE_CHAIN_SEQUENCE must remain retired on OtsA homodimer"
    );
    assert!(rep_otsa.chains.iter().all(|c| c.construct_rescue.is_none()));

    // 2. N. galegae nifABDENQ 6-chain nitrogenase metalloenzyme operon
    let mut q_nif = ConstructAuditQuery::new(NEOGA_NIF_FASTA);
    q_nif.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_nif = svc.audit_construct(&q_nif).expect("audit NEOGA nifABDENQ");
    assert_eq!(rep_nif.chains.len(), 6);
    assert_eq!(
        rep_nif.error_count, 0,
        "Zero false-positive Errors on wild-type nifABDENQ: {:?}",
        rep_nif.issues
    );
    // NifE (chain index 4) buried Rossmann DD beta-strand (`AAIFVYATCVPAMIGDDIV`) must NOT fire TM
    assert_eq!(rep_nif.chains[4].tm_helices, 0);
    assert!(
        !rep_nif
            .issues
            .iter()
            .any(|d| d.code.as_str() == "TM_IN_CYTOSOLIC"
                || d.code.as_str() == "ULTRACONSERVED_VIOLATION"
                || d.code.as_str() == "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE"),
        "Unexpected false-positive rule on cytosolic nifABDENQ: {:?}",
        rep_nif.issues
    );
    // Complex-level O2-labile Fe-S warning + per-chain cofactors on NifB (PF04055 Radical SAM,
    // INV-D2-PFAM-COFACTOR-2) and NifQ ([Mo-3Fe-4S]).
    assert!(
        rep_nif.issues.iter().any(|d| {
            d.code.as_str() == "FE_S_CLUSTER_O2_LABILE_WARN"
                && d.severity == pvault_audit::AuditIssueSeverity::Warning
                && d.message.contains("NifQ [Mo-3Fe-4S]")
        }),
        "Complex must emit FE_S_CLUSTER_O2_LABILE_WARN citing NifQ: {:?}",
        rep_nif.issues
    );
    assert!(
        rep_nif.chains[1]
            .cofactors
            .iter()
            .any(|h| h.label.contains("4Fe-4S")),
        "INV-D2-PFAM-COFACTOR-2: Pfam PF04055 NifB_Fam must emit 4Fe-4S cluster cofactor: {:?}",
        rep_nif.chains[1].cofactors
    );
    assert!(
        rep_nif.chains[5]
            .cofactors
            .iter()
            .any(|h| h.label.contains("NifQ")),
        "NifQ cofactors must never be Apo: {:?}",
        rep_nif.chains[5].cofactors
    );
    // NifQ C-terminal Mo-Fe-S Cys motif must never be excised by soluble_core_crop
    assert!(
        rep_nif.chains[5]
            .soluble_core_crop
            .as_ref()
            .expect("crop")
            .recommended_span
            .is_some_and(|s| s.end_1based() >= 165),
        "NifQ C-terminal Cys cluster must remain protected: {:?}",
        rep_nif.chains[5].soluble_core_crop
    );
    // Fe-S nitrogenase chains must NEVER be told to switch_intent to oxidizing Secreted pathway
    for d in &rep_nif.issues {
        assert_ne!(
            d.action_kind.as_deref(),
            Some("switch_intent"),
            "Fe-S nitrogenase chain must not propose switch_intent to Secreted: {d:?}"
        );
    }
}

#[test]
fn wave5_public_corpus_optional_production_vault_regression() {
    if std::env::var_os("PVAULT_RUN_CORPUS_TESTS").is_none() {
        return;
    }
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data");
    let sprot_path = data_dir.join("sprot2503.pvault");
    let p3d_path = data_dir.join("structures.p3d");
    if !sprot_path.is_file() || !p3d_path.is_file() {
        return;
    }
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&sprot_path).expect("mmap sprot")).expect("sprot"),
    );
    let p3d = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap p3d"))
            .expect("p3d"),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d);

    let rep_otsa = svc
        .audit_construct(&ConstructAuditQuery::new(ECOLI_OTSA_FASTA))
        .expect("prod OtsA");
    assert_eq!(rep_otsa.status, ConstructPreFlightStatus::NoIssuesFound);
    assert_eq!(rep_otsa.error_count, 0);
    assert_eq!(rep_otsa.warning_count, 0);

    let rep_nif = svc
        .audit_construct(&ConstructAuditQuery::new(NEOGA_NIF_FASTA))
        .expect("prod NEOGA");
    assert_eq!(rep_nif.error_count, 0);
    assert!(
        rep_nif.warning_count <= 3,
        "Expected <= 3 warnings on NEOGA, got {}",
        rep_nif.warning_count
    );
}
