//! Metamorphic & coordinate-space property tests for `pvault_query::service::audit` (`RM-122` Wave 2).

use super::*;
use proptest::prelude::*;
use pvault_core::biophysics::{BiophysicsSummaryDto, ConstructPreFlightStatus};
use pvault_core::types::{Residue, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::{Arc, OnceLock};

const WT_CORE_SEQ: &str =
    "MAKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQELG";

struct AuditOracleFixture {
    _tmp: tempfile::TempDir,
    service: VaultService<LocalMmapStorage>,
    wt_seq: String,
}

static AUDIT_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn fixture() -> &'static AuditOracleFixture {
    AUDIT_FIXTURE.get_or_init(|| {
        let base = WT_CORE_SEQ.as_bytes();
        let alt_aas = *b"VLISTNQKREDF";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID MetaAuditFam\n#=GF AC PF09998.1\n");
        for row in 0..16usize {
            let mut s = base.to_vec();
            // Polymorphic N-terminal columns 1..11; columns 12..84 are 100% conserved.
            for col in 1..11usize {
                if (row + col) % 3 == 1 {
                    s[col] = alt_aas[(row + col) % alt_aas.len()];
                }
            }
            let seq_str = String::from_utf8(s).expect("valid ascii aa");
            let _ = writeln!(sto, "META_{row:02}/1-{} {seq_str}", base.len());
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest metamorphic audit stockholm");
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("meta_audit.pvault");
        writer.finish(&vault_path).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                .expect("open reader"),
        );
        AuditOracleFixture {
            _tmp: tmp,
            service: VaultService::new(reader),
            wt_seq: WT_CORE_SEQ.to_owned(),
        }
    })
}

const N_TAG_POOL: &[&str] = &[
    "",
    "GSSG",
    "MHHHHHHSSG",
    "MHHHHHHGGGGS",
    "MSYYHHHHHHDYDIPTT",
    "MDYKDHDGDYKDHDIDYKDDDDKGGSM",
];

const C_TAG_POOL: &[&str] = &["", "LEHHHHHH", "GGGSGGGS", "SAWSHPQFEKGGGSGGGSGGSAWSHPQFEK"];

fn alt_residue_for(ch: u8) -> u8 {
    if ch == b'A' { b'W' } else { b'A' }
}

proptest! {
    #[test]
    fn proptest_construct_audit_coordinate_shift_and_equal_length_tag_crop(
        equal_len_mode in any::<bool>(),
        crop_n in 0usize..=10,
        crop_c in 0usize..=10,
        n_tag_idx in 0usize..N_TAG_POOL.len(),
        c_tag_idx in 0usize..C_TAG_POOL.len(),
        // Interior conserved 0-based WT index in [20..=62] (always survives crop_n/crop_c <= 10)
        mut_wt_idx0 in 20usize..=62,
    ) {
        let f = fixture();
        let wt = f.wt_seq.as_bytes();
        let wt_len = wt.len();

        let n_tag = if equal_len_mode {
            // Equal-length L_N == C_N synthetic neutral tag (A/G/S repeat) to stress anti-cancellation
            "GS".repeat(crop_n / 2) + if crop_n % 2 == 1 { "M" } else { "" }
        } else {
            N_TAG_POOL[n_tag_idx].to_owned()
        };
        let c_tag = C_TAG_POOL[c_tag_idx];
        let l_n = n_tag.len();

        // Build mutated surviving core [crop_n .. wt_len - crop_c]
        let mut core = wt[crop_n..wt_len - crop_c].to_vec();
        let rel_mut = mut_wt_idx0 - crop_n;
        core[rel_mut] = alt_residue_for(core[rel_mut]);

        let construct = format!(
            ">meta_construct\n{n_tag}{}{c_tag}",
            String::from_utf8(core).expect("ascii")
        );
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&construct))
            .expect("audit_construct succeeds");
        let coherence_violations = check_report_coherence(&rep);
        prop_assert!(
            coherence_violations.is_empty(),
            "cross-diagnostic coherence violations: {:?}",
            coherence_violations
        );
        prop_assert_eq!(rep.chains.len(), 1);
        let chain = &rep.chains[0];

        // 1. Anchoring must resolve to cluster 0 even when L_N == C_N
        prop_assert_eq!(
            chain.cluster_id,
            Some(0),
            "construct failed to anchor to cluster 0: n_tag={:?}, crop_n={}, crop_c={}",
            n_tag,
            crop_n,
            crop_c
        );

        // 2. Interior substitution coordinate shift law: pos' == pos + L_N - C_N
        let wt_pos_1based = u16::try_from(mut_wt_idx0 + 1).expect("fits u16");
        let expected_qpos_1based = u16::try_from(mut_wt_idx0 + 1 + l_n - crop_n).expect("fits u16");
        let mut_violation = chain
            .violations
            .iter()
            .find(|v| v.centroid_col_1based.get() == wt_pos_1based);
        prop_assert!(
            mut_violation.is_some(),
            "expected violation at wt_col_1based={}, got violations={:?}",
            wt_pos_1based,
            chain.violations
        );
        let v = mut_violation.expect("checked is_some");
        prop_assert_eq!(v.defect_kind, ConstructDefectKind::Substituted);
        prop_assert_eq!(
            v.query_pos_1based.map(pvault_core::types::Pos1::get),
            Some(expected_qpos_1based),
            "coordinate shift mismatch for L_N={}, C_N={}, wt_pos={}",
            l_n,
            crop_n,
            wt_pos_1based
        );

        // 3. Cropped terminal columns with no adjacent replacement tag must be Deleted with query_pos_1based == None
        for del_v in &chain.violations {
            let col1 = usize::from(del_v.centroid_col_1based.get());
            if (l_n == 0 && col1 <= crop_n) || (c_tag.is_empty() && col1 > wt_len - crop_c) {
                prop_assert_eq!(del_v.defect_kind, ConstructDefectKind::Deleted);
                prop_assert_eq!(del_v.query_pos_1based, None);
            }
        }
    }

    #[test]
    fn proptest_construct_audit_cleavage_maturation_equivalence(
        protease_kind in 0u8..3,
        p1_prime in prop_oneof![Just('G'), Just('S'), Just('A'), Just('Q'), Just('M')],
        c_tag_idx in 0usize..C_TAG_POOL.len(),
    ) {
        let f = fixture();
        let (site, has_explicit_p1p) = match protease_kind {
            0 => ("MHHHHHHSSGENLYFQ", false), // TEV: cuts after Q; next char is P1'
            1 => ("MHHHHHHSSGLEVLFQGP", true), // HRV3C: cuts between Q and G (GP is P1'P2')
            _ => ("MHHHHHHSSGLVPRGS", true),   // Thrombin: cuts between R and G (GS is P1'P2')
        };
        let c_tag = C_TAG_POOL[c_tag_idx];
        let mut core_body = f.wt_seq.clone();
        if !has_explicit_p1p {
            core_body.insert(0, p1_prime);
        }
        let construct = format!(">cleavable\n{site}{core_body}{c_tag}");
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&construct))
            .expect("cleavable construct audit");
        let coherence_violations = check_report_coherence(&rep);
        prop_assert!(
            coherence_violations.is_empty(),
            "cleavable construct coherence violations: {:?}",
            coherence_violations
        );
        prop_assert_eq!(rep.chains.len(), 1);
        let cp = rep.chains[0].cleavage_profile.as_ref().expect("cp");
        prop_assert!(
            cp.protease_site.is_some(),
            "expected protease site detection for {}",
            site
        );

        let m_span = cp.mature_span.expect("non-empty mature_span");
        let m_start = usize::from(m_span.start_1based());
        let m_end = usize::from(m_span.end_1based());
        prop_assert!(m_start >= 1 && m_end >= m_start && m_end <= construct.len());
        let mature_slice = &construct.split('\n').nth(1).expect("seq line")[m_start - 1..m_end];
        let mature_res: Vec<Residue> = mature_slice.bytes().filter_map(Residue::from_ascii).collect();
        let direct_bio = BiophysicsSummaryDto::from_polypeptide(
            pvault_core::types::PolypeptideSlice::full_length(&mature_res),
        );

        prop_assert_eq!(usize::from(cp.mature_len), mature_res.len());
        prop_assert!((cp.mature_mw_da - direct_bio.mw_da).abs() < 1e-2);
        prop_assert!((cp.mature_pi - direct_bio.pi).abs() < 1e-3);
        prop_assert!((cp.mature_charge_ph74 - direct_bio.net_charge_ph74).abs() < 1e-3);
        prop_assert_eq!(
            cp.neo_n_terminus,
            mature_slice.chars().next().expect("non-empty mature")
        );

        // Direct evaluation of the cleaved mature sequence must yield identical mature biophysics.
        let mature_fasta = format!(">mature_only\n{mature_slice}");
        let rep_mature = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&mature_fasta))
            .expect("mature construct audit");
        let cp_mature = rep_mature.chains[0].cleavage_profile.as_ref().expect("cp");
        prop_assert!((cp.mature_mw_da - cp_mature.mature_mw_da).abs() < 1e-2);
        prop_assert!((cp.mature_pi - cp_mature.mature_pi).abs() < 1e-3);
        prop_assert!((cp.mature_charge_ph74 - cp_mature.mature_charge_ph74).abs() < 1e-3);
        prop_assert_eq!(cp.mature_a280_molar, cp_mature.mature_a280_molar);
    }

    #[test]
    fn proptest_construct_audit_recognized_tags_never_emit_in_tag_liabilities(
        n_tag_idx in 0usize..N_TAG_POOL.len(),
        c_tag_idx in 0usize..C_TAG_POOL.len(),
    ) {
        let f = fixture();
        let rep_wt = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">wt\n{}", f.wt_seq)))
            .expect("wt audit succeeds");
        let wt_nglyc_positions: Vec<u16> = rep_wt.chains[0]
            .putative_nglyc_positions
            .iter()
            .map(|p| p.get())
            .collect();

        let n_tag = N_TAG_POOL[n_tag_idx];
        let c_tag = C_TAG_POOL[c_tag_idx];
        let l_n = u16::try_from(n_tag.len()).expect("fits u16");
        let construct = format!(">tagged_liab\n{n_tag}{}{c_tag}", f.wt_seq);
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&construct))
            .expect("tagged audit succeeds");
        let coherence_violations = check_report_coherence(&rep);
        prop_assert!(
            coherence_violations.is_empty(),
            "tagged construct coherence violations: {:?}",
            coherence_violations
        );
        prop_assert_ne!(rep.status, ConstructPreFlightStatus::Error);
        let ch = &rep.chains[0];
        let core_span = ch
            .cleavage_profile.as_ref().expect("cp")
            .target_core_span
            .expect("target_core_span");
        let core_start = core_span.start_1based();
        let core_end = core_span.end_1based();
        for pos in &ch.putative_nglyc_positions {
            prop_assert!(
                pos.get() >= core_start && pos.get() <= core_end,
                "N-glyc position {:?} fell outside target core [{}..={}] for n_tag={:?}, c_tag={:?}",
                pos,
                core_start,
                core_end,
                n_tag,
                c_tag
            );
        }
        let shifted_nglyc_positions: Vec<u16> = ch
            .putative_nglyc_positions
            .iter()
            .map(|p| p.get())
            .collect();
        let expected_shifted: Vec<u16> = wt_nglyc_positions.iter().map(|&p| p + l_n).collect();
        prop_assert_eq!(shifted_nglyc_positions, expected_shifted);
    }
}
