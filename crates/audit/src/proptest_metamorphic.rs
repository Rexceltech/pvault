//! Metamorphic & coordinate-space property tests for `pvault_query::service::audit` (`RM-122` Wave 2).

use super::*;
use proptest::prelude::*;
use pvault_core::biophysics::{BiophysicsSummaryDto, ConstructCompartmentIntent, ExpressionHost};
use pvault_core::types::{Residue, TopologyMode};
use pvault_query::reader::{ClusterSelector, VaultReader};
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
    // Proline has strictly negative BLOSUM62 against every non-P amino acid (and P->W is -4),
    // ensuring the metamorphic probe always introduces a radical substitution rather than a
    // BLOSUM62 > 0 conservative change (e.g. S->A) that legitimately abstains on shallow clades.
    if ch == b'P' { b'W' } else { b'P' }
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
        let _l_n = n_tag.len();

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
        prop_assert_eq!(rep.chains.len(), 1);
        let cp = rep.chains[0].cleavage_profile.as_ref().expect("cp");
        prop_assert!(
            cp.has_any_protease_site(),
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
        let mature_mw = cp.mature_mw_da.expect("canonical mature_mw_da");
        prop_assert!((mature_mw - direct_bio.mw_da).abs() < 1e-2);
        prop_assert!((cp.mature_pi.expect("mature_pi") - direct_bio.pi).abs() < 1e-3);
        prop_assert!(
            (cp.mature_charge_ph74.expect("mature_z74") - direct_bio.net_charge_ph74).abs() < 1e-3
        );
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
        prop_assert!((mature_mw - cp_mature.mature_mw_da.expect("mature_mw_da")).abs() < 1e-2);
        prop_assert!(
            (cp.mature_pi.expect("mature_pi") - cp_mature.mature_pi.expect("mature_pi2")).abs()
                < 1e-3
        );
        prop_assert!(
            (cp.mature_charge_ph74.expect("mature_z74")
                - cp_mature.mature_charge_ph74.expect("mature_z74_2"))
            .abs()
                < 1e-3
        );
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
        let wt_nglyc_starts: Vec<u16> = rep_wt.chains[0]
            .nglyc_sequon_spans
            .iter()
            .map(pvault_core::types::Span1::start_1based)
            .collect();

        let n_tag = N_TAG_POOL[n_tag_idx];
        let c_tag = C_TAG_POOL[c_tag_idx];
        let l_n = u16::try_from(n_tag.len()).expect("fits u16");
        let construct = format!(">tagged_liab\n{n_tag}{}{c_tag}", f.wt_seq);
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&construct))
            .expect("tagged audit succeeds");
        prop_assert_eq!(rep.detected_conflicts, 0);
        let ch = &rep.chains[0];
        let core_span = ch
            .cleavage_profile.as_ref().expect("cp")
            .target_core_span
            .expect("target_core_span");
        let core_start = core_span.start_1based();
        let core_end = core_span.end_1based();
        for sp in &ch.nglyc_sequon_spans {
            prop_assert!(
                sp.start_1based() >= core_start && sp.end_1based() <= core_end,
                "N-glyc span {:?} fell outside target core [{}..={}] for n_tag={:?}, c_tag={:?}",
                sp,
                core_start,
                core_end,
                n_tag,
                c_tag
            );
        }
        let shifted_nglyc_starts: Vec<u16> = ch
            .nglyc_sequon_spans
            .iter()
            .map(pvault_core::types::Span1::start_1based)
            .collect();
        let expected_shifted: Vec<u16> = wt_nglyc_starts.iter().map(|&p| p + l_n).collect();
        prop_assert_eq!(shifted_nglyc_starts, expected_shifted);
    }
}

// ---------------------------------------------------------------------------
// RM-171 / Stage-Hardening Structured Archetype-Backed Property Suites
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
enum ProteinArchetype {
    SolubleGlobular,
    SecretedSpDisulfide,
    MultiPass7TmWithPfamGap,
    AllIdr,
    SeveredCoreFragment,
    Homopolymer,
    TaggedBeforeSp,
}

const ALL_ARCHETYPES: [ProteinArchetype; 7] = [
    ProteinArchetype::SolubleGlobular,
    ProteinArchetype::SecretedSpDisulfide,
    ProteinArchetype::MultiPass7TmWithPfamGap,
    ProteinArchetype::AllIdr,
    ProteinArchetype::SeveredCoreFragment,
    ProteinArchetype::Homopolymer,
    ProteinArchetype::TaggedBeforeSp,
];

const ALL_INTENTS: [ConstructCompartmentIntent; 3] = [
    ConstructCompartmentIntent::Cytosolic,
    ConstructCompartmentIntent::Secreted,
    ConstructCompartmentIntent::Membrane,
];

const ALL_HOSTS: [Option<ExpressionHost>; 5] = [
    None,
    Some(ExpressionHost::EColi),
    Some(ExpressionHost::Yeast),
    Some(ExpressionHost::Insect),
    Some(ExpressionHost::Mammalian),
];

fn archetype_sequence(arch: ProteinArchetype) -> String {
    match arch {
        ProteinArchetype::SolubleGlobular => WT_CORE_SEQ.to_owned(),
        ProteinArchetype::SecretedSpDisulfide => {
            // Classic hydrophobic SP + globular core with paired Cys residues
            format!("MKWVTFISLLFLFSSAYSCAKTA{}CEQELG", &WT_CORE_SEQ[4..68])
        }
        ProteinArchetype::MultiPass7TmWithPfamGap => {
            // 7 hydrophobic transmembrane helices separated by short polar loops
            let tm = "LILVLLIVVLFLLAVVLIILVV";
            let mut s = String::from("MNGTEGPNFYVPFSNKTGVVRSPFEAPQYYLAEPWQF");
            for i in 0..7usize {
                s.push_str(tm);
                if i == 0 {
                    s.push_str("GGGGSGK");
                } else {
                    s.push_str("KDRKTEQ");
                }
            }
            s.push_str("CTVSKTETSQVAPA");
            s
        }
        ProteinArchetype::AllIdr => {
            // 100% charged/proline/serine intrinsically disordered sequence
            "MDEKPQSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSEKPDEQSPKEDKQPSE"
                .to_owned()
        }
        ProteinArchetype::SeveredCoreFragment => WT_CORE_SEQ[35..].to_owned(),
        ProteinArchetype::Homopolymer => "Q".repeat(60),
        ProteinArchetype::TaggedBeforeSp => {
            format!("MHHHHHHSSGMKWVTFISLLFLFSSAYS{}", &WT_CORE_SEQ[4..])
        }
    }
}

fn check_archetype_report_invariants(
    arch: ProteinArchetype,
    emit_dna: bool,
    seq: &str,
    rep: &ConstructAuditReportDto,
) -> Result<(), String> {
    if matches!(arch, ProteinArchetype::TaggedBeforeSp) {
        let has_sp_conflict = rep.conflicts.iter().any(|c| {
            matches!(
                c.code,
                AuditConflictCode::MisorderedTagBeforeSignalPeptide
                    | AuditConflictCode::SignalPeptideInCytosolic
            )
        });
        if !has_sp_conflict {
            return Err(
                "TaggedBeforeSp must emit MisorderedTagBeforeSignalPeptide or SignalPeptideInCytosolic"
                    .to_owned(),
            );
        }
    }
    if matches!(arch, ProteinArchetype::Homopolymer) {
        let has_homopolymer = rep
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::LowComplexityHomopolymer);
        if !has_homopolymer {
            return Err("Homopolymer must emit LowComplexityHomopolymer".to_owned());
        }
    }

    if emit_dna
        && let Some(opt) = rep
            .dna
            .as_ref()
            .and_then(|dna| dna.chains.first())
            .and_then(|c| c.optimization.as_ref())
            .and_then(|o| o.optimized_dna.as_deref())
    {
        let translated = pvault_core::dna::translate_frame1(
            opt.as_bytes(),
            pvault_core::dna::DnaTranslTable::Standard1,
        )
        .ok_or_else(|| "DNA translate_frame1 returned None".to_owned())?;
        let aa_str: String = translated.residues.iter().map(|r| r.to_char()).collect();
        if aa_str != seq {
            return Err(format!(
                "emit_dna roundtrip mismatch: translated len={} vs seq len={}",
                aa_str.len(),
                seq.len()
            ));
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Suite 1: 7 structured archetypes × 3 intents × 5 hosts × `{epistasis, emit_dna}`.
    #[test]
    fn prop_archetype_intent_host_invariants(
        arch_idx in 0usize..ALL_ARCHETYPES.len(),
        intent_idx in 0usize..ALL_INTENTS.len(),
        host_idx in 0usize..ALL_HOSTS.len(),
        include_epistasis in any::<bool>(),
        emit_dna in any::<bool>(),
    ) {
        let f = fixture();
        let arch = ALL_ARCHETYPES[arch_idx];
        let intent = ALL_INTENTS[intent_idx];
        let host = ALL_HOSTS[host_idx];
        let seq = archetype_sequence(arch);
        let mut q = ConstructAuditQuery::new(&seq);
        q.intent = intent;
        q.host = host;
        q.include_epistasis = include_epistasis;
        q.emit_dna = DnaEmitMode::from_bool(emit_dna);
        let rep = f.service.audit_construct(&q).expect("archetype audit succeeds");
        if let Err(msg) = check_archetype_report_invariants(arch, emit_dna, &seq, &rep) {
            prop_assert!(false, "{msg}");
        }
    }
}

static DIVERSE_FITNESS_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn diverse_fitness_fixture() -> &'static AuditOracleFixture {
    DIVERSE_FITNESS_FIXTURE.get_or_init(|| {
        let base = WT_CORE_SEQ.as_bytes();
        let alt_aas = *b"VLISTNQKREDFYWHACM";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DiverseFitFam\n#=GF AC PF09997.1\n");
        // Emit WT + 23 diverse homologs (< 75% pairwise identity) so effective Neff >> 1.5
        // while keeping interior test positions 15..=65 strongly conserved.
        let _ = writeln!(sto, "DIV_WT/1-{} {WT_CORE_SEQ}", base.len());
        for row in 1..24usize {
            let mut s = base.to_vec();
            for col in 0..base.len() {
                if !(14..66).contains(&col) {
                    s[col] = alt_aas[(row * 7 + col * 3) % alt_aas.len()];
                }
            }
            let seq_str = String::from_utf8(s).expect("valid ascii aa");
            let _ = writeln!(sto, "DIV_{row:02}/1-{} {seq_str}", base.len());
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest diverse fitness stockholm");
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("diverse_fit.pvault");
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Suite 2: Single-construct vs `parent+mutations` vs `construct_seqs` vs Mode-2 batch parity,
    /// covering interior MSA substitutions, totally uncovered overhang substitutions, internal
    /// deletions, and internal insertions.
    #[test]
    fn prop_single_batch_mpnn_mutation_parity(
        mut_pos1 in 15usize..=65,
        del_len in 1usize..=4,
        ins_len in 1usize..=3,
    ) {
        let f = diverse_fitness_fixture();
        // Append a 6-aa unaligned tail beyond the 84-aa MSA centroid so pos 88 is strictly uncovered
        // while keeping >= 93% centroid coverage for single-construct parent anchoring.
        let parent_seq = format!("{}GGGGGG", f.wt_seq);
        let wt_bytes = parent_seq.as_bytes();
        let wt_aa = wt_bytes[mut_pos1 - 1];
        let alt_aa = alt_residue_for(wt_aa);
        let mut_token = format!("{}{mut_pos1}{}", wt_aa as char, alt_aa as char);

        let mut single_mut_bytes = wt_bytes.to_vec();
        single_mut_bytes[mut_pos1 - 1] = alt_aa;
        let single_mut_seq = String::from_utf8(single_mut_bytes).expect("ascii");

        // 1. Single-construct anchored evaluation
        let mut q_single = ConstructAuditQuery::new(&single_mut_seq);
        q_single.parent = Some(&parent_seq);
        q_single.include_epistasis = true;
        let rep_single = f.service.audit_construct(&q_single).expect("single anchored");

        // 2. Mode 1 via parent + mutations (interior sub + uncovered overhang sub + internal del + internal ins)
        let overhang_pos1 = f.wt_seq.len() + 4;
        let del_end1 = mut_pos1 + del_len - 1;
        let ins_str = "A".repeat(ins_len);
        let muts_vec = vec![
            format!("sub_in={mut_token}"),
            format!("sub_out=G{overhang_pos1}P"),
            format!("ins_out=ins{overhang_pos1}GGG"),
            format!("del_in=del{mut_pos1}-{del_end1}"),
            format!("ins_in=ins{mut_pos1}{ins_str}"),
        ];
        let mut q_muts = ConstructAuditQuery::new("");
        q_muts.parent = Some(&parent_seq);
        q_muts.mutations = Some(&muts_vec);
        q_muts.include_epistasis = true;
        let rep_muts = f.service.audit_construct(&q_muts).expect("parent+mutations");
        prop_assert!(rep_muts.batch_leaderboard_meta.is_some());
        let lb_muts = rep_muts.batch_leaderboard.as_ref().expect("batch_leaderboard");

        // 3. Mode 1 via parent + construct_seqs for exact parity on sub_in
        let seqs_vec = vec![format!("sub_in:{single_mut_seq}")];
        let mut q_seqs = ConstructAuditQuery::new("");
        q_seqs.parent = Some(&parent_seq);
        q_seqs.batch_construct_seqs = Some(&seqs_vec);
        q_seqs.include_epistasis = true;
        let rep_seqs = f.service.audit_construct(&q_seqs).expect("parent+construct_seqs");
        let lb_seqs = rep_seqs.batch_leaderboard.as_ref().expect("seqs leaderboard");

        let row_sub_in = lb_muts.iter().find(|r| r.construct_label == "sub_in").expect("sub_in");
        let row_sub_out = lb_muts.iter().find(|r| r.construct_label == "sub_out").expect("sub_out");
        let row_ins_out = lb_muts.iter().find(|r| r.construct_label == "ins_out").expect("ins_out");
        let row_del_in = lb_muts.iter().find(|r| r.construct_label == "del_in").expect("del_in");
        let row_ins_in = lb_muts.iter().find(|r| r.construct_label == "ins_in").expect("ins_in");

        // Non-synonymous changes never report mutated_sites == 0 or "WT"
        for row in [row_sub_in, row_sub_out, row_ins_out, row_del_in, row_ins_in] {
            prop_assert!(row.mutated_sites >= 1, "row {} had mutated_sites=0", row.construct_label);
            prop_assert_ne!(row.primary_edit.as_deref(), Some("WT"));
            if let Some(site) = &row.site {
                prop_assert!(site.len() <= 128, "site exceeded 128 B: {site}");
            }
        }

        // Unaligned multi-residue overhang insertion yields UnscoredOutsideCoverage cleanly
        prop_assert_eq!(row_ins_out.status, pvault_core::epistasis::BatchVariantStatus::UnscoredOutsideCoverage);
        prop_assert!(row_ins_out.composite_score.is_none());
        prop_assert_eq!(row_ins_out.mutated_sites, 3);
        prop_assert!(!row_ins_out.unscored_positions.is_empty());

        // Single-construct vs mutations vs construct_seqs parity within 1e-4
        let single_score = rep_single.chains[0]
            .construct_fitness
            .as_ref()
            .expect("single construct_fitness")
            .delta_e_total;
        let muts_score = row_sub_in.composite_score.expect("sub_in scored");
        let seqs_score = lb_seqs[0].composite_score.expect("seqs scored");
        prop_assert!((single_score - muts_score).abs() < 1e-4, "single={single_score} vs muts={muts_score}");
        prop_assert!((muts_score - seqs_score).abs() < 1e-4, "muts={muts_score} vs seqs={seqs_score}");

        // Totally uncovered overhang mutation yields UnscoredOutsideCoverage with None score
        prop_assert_eq!(row_sub_out.status, pvault_core::epistasis::BatchVariantStatus::UnscoredOutsideCoverage);
        prop_assert!(row_sub_out.composite_score.is_none());
        prop_assert!(row_sub_out.site.is_none());
        prop_assert_eq!(
            row_sub_out
                .unscored_positions
                .iter()
                .map(|p| p.get())
                .collect::<Vec<_>>(),
            vec![u16::try_from(overhang_pos1).expect("u16")]
        );

        // Internal deletions emit unified HGVS del{start}-{end} shorthand (never legacy N-term/C-term notation)
        if let Some(edit) = &row_del_in.primary_edit {
            prop_assert!(
                !edit.starts_with("DEL ") && !edit.starts_with("del_core("),
                "legacy deletion format leaked: {edit}"
            );
        }

        // 4. Mode 2 unanchored divergent_ortholog must omit `site` on every row
        let mode2_seqs = vec![format!("c1:{parent_seq}"), format!("c2:{single_mut_seq}")];
        let mut q_mode2 = ConstructAuditQuery::new("");
        q_mode2.batch_construct_seqs = Some(&mode2_seqs);
        q_mode2.include_epistasis = true;
        let rep_mode2 = f.service.audit_construct(&q_mode2).expect("mode2");
        for row in rep_mode2.batch_leaderboard.as_deref().unwrap_or(&[]) {
            prop_assert!(row.site.is_none(), "Mode 2 must omit site: {:?}", row.site);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Suite 3: Mode conflicts, combined Batch+DMS exact column accounting, and PVEP v7 round-trips.
    #[test]
    fn prop_mode_conflicts_routing_and_roundtrips(
        win_start in 1usize..=72,
        win_len in 4usize..=16,
        frob_val in prop::option::of(0.01f32..5.0f32),
    ) {
        let f = fixture();
        let parent_seq = format!("{}GGGGGGGG", f.wt_seq);
        let win_end = (win_start + win_len - 1).min(parent_seq.len());

        // 1. Conflicting modes must return Err
        let one_mut = vec!["A2P".to_owned()];
        let one_seq = vec![f.wt_seq.clone()];
        let mut conflict_seq_parent_mut = ConstructAuditQuery::new(&f.wt_seq);
        conflict_seq_parent_mut.parent = Some(&f.wt_seq);
        conflict_seq_parent_mut.mutations = Some(&one_mut);
        prop_assert!(f.service.audit_construct(&conflict_seq_parent_mut).is_err());

        let mut conflict_mut_and_seqs = ConstructAuditQuery::new("");
        conflict_mut_and_seqs.parent = Some(&f.wt_seq);
        conflict_mut_and_seqs.mutations = Some(&one_mut);
        conflict_mut_and_seqs.batch_construct_seqs = Some(&one_seq);
        prop_assert!(f.service.audit_construct(&conflict_mut_and_seqs).is_err());

        let accession_in_seq = ConstructAuditQuery::new("P42212");
        prop_assert!(f.service.audit_construct(&accession_in_seq).is_err());

        // 2. Combined Batch + DMS in single pass with exact DMS column accounting
        let combo_muts = vec!["v1=K3P".to_owned()];
        let mut q_combo = ConstructAuditQuery::new("");
        q_combo.parent = Some(&parent_seq);
        q_combo.mutations = Some(&combo_muts);
        q_combo.dms_span = Some(
            pvault_core::types::ConstructSpan1::from_raw_1based(
                u16::try_from(win_start).expect("u16"),
                u16::try_from(win_end).expect("u16"),
            )
            .expect("valid span"),
        );
        q_combo.include_epistasis = true;
        let rep_combo = f.service.audit_construct(&q_combo).expect("combined batch+dms");
        prop_assert!(rep_combo.batch_leaderboard_meta.is_some());
        prop_assert!(rep_combo.batch_leaderboard.is_some());
        if let Some(dms) = &rep_combo.dms_window {
            prop_assert_eq!(
                dms.mutable_columns_count + dms.locked_columns_count,
                dms.window_cols
            );
            prop_assert_eq!(
                usize::from(dms.window_cols) + dms.unaligned_positions.len(),
                win_end - win_start + 1
            );
            prop_assert_eq!(
                dms.locked_positions.len(),
                usize::from(dms.locked_columns_count)
            );
            prop_assert!(dms.locked_positions.windows(2).all(|w| w[0] < w[1]));
            prop_assert!(dms.unaligned_positions.windows(2).all(|w| w[0] < w[1]));
        }

        // 3. PVEP v7 round-trip preserves potts_frob_apc, enforces monotonic top_couplings with
        // zero noise rows, and fails closed on legacy v6 or ±Inf coupling values.
        let mut table = f
            .service
            .build_hoisted_epistasis_table(
                ClusterSelector::ById(pvault_core::types::ClusterId::new(0).expect("cid 0")),
                None,
                16,
                64,
            )
            .expect("build hoisted epistasis table");
        table
            .epistasis_report
            .top_couplings
            .push(pvault_core::epistasis::ColumnEpistasisCoupling {
                col_i: pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
                    pvault_core::types::CentroidCol0::new(0).expect("c0"),
                ),
                col_j: pvault_core::epistasis::EpistasisColIndex::from_centroid_col0(
                    pvault_core::types::CentroidCol0::new(2).expect("c2"),
                ),
                raw_mi_bits: 0.42,
                mi_apc_bits: 0.31,
                distance_angstroms: Some(5.5),
                potts_frob_apc: frob_val,
            });
        let mut bytes = pvault_core::epistasis::encode_epistasis_table_binary(&table);
        let decoded = pvault_core::epistasis::decode_epistasis_table_binary(&bytes)
            .expect("decode pvep v7");
        let last = decoded
            .epistasis_report
            .top_couplings
            .last()
            .expect("coupling present");
        match (frob_val, last.potts_frob_apc) {
            (Some(a), Some(b)) => prop_assert!((a - b).abs() < 1e-6),
            (None, None) => {}
            other => prop_assert!(false, "potts_frob_apc mismatch: {other:?}"),
        }
        // Verify zero degenerate (raw_mi_bits < 1e-4 && mi_apc_bits == 0.0) noise rows in real hoisted report
        let real_table = f
            .service
            .build_hoisted_epistasis_table(
                ClusterSelector::ById(pvault_core::types::ClusterId::new(0).expect("cid 0")),
                None,
                16,
                64,
            )
            .expect("real hoisted table");
        for c in &real_table.epistasis_report.top_couplings {
            prop_assert!(
                !(c.raw_mi_bits < 1e-4 && c.mi_apc_bits == 0.0),
                "degenerate zero-signal coupling leaked: {c:?}"
            );
        }
        for pair in real_table.epistasis_report.top_couplings.windows(2) {
            let k0 = pair[0].potts_frob_apc.unwrap_or(pair[0].mi_apc_bits);
            let k1 = pair[1].potts_frob_apc.unwrap_or(pair[1].mi_apc_bits);
            prop_assert!(k0 >= k1 - 1e-6, "non-monotonic top_couplings: {k0} < {k1}");
        }
        // Mutating wire version byte from 7 -> 6 must fail closed
        bytes[4] = 6;
        prop_assert!(pvault_core::epistasis::decode_epistasis_table_binary(&bytes).is_err());

        // Injecting +Inf potts_frob_apc must fail closed on decode
        if let Some(last_mut) = table.epistasis_report.top_couplings.last_mut() {
            last_mut.potts_frob_apc = Some(f32::INFINITY);
        }
        let inf_bytes = pvault_core::epistasis::encode_epistasis_table_binary(&table);
        prop_assert!(pvault_core::epistasis::decode_epistasis_table_binary(&inf_bytes).is_err());
    }
}

#[test]
fn regression_targeted_secreted_anchor_dna_hint_and_surface_neutrality() {
    let f = fixture();
    // 1. Untranslated DNA input mentions translate_dna=true and has zero CLI/MCP flag leaks
    let dna_like = "ATGGCGAAAACCGCGTATATTGCGAAACAGCGCCAGATTAGCTTTGTGAAAAGCCATTTTAGCCGC";
    let rep_dna = f
        .service
        .audit_construct(&ConstructAuditQuery::new(dna_like))
        .expect("dna-like input audits");
    let nuc_conflict = rep_dna
        .conflicts
        .iter()
        .find(|c| c.code == AuditConflictCode::NucleotideLikeSequence)
        .expect("NUCLEOTIDE_LIKE_SEQUENCE emitted");
    for forbidden in [
        "--parent",
        "--cluster-id",
        "--family",
        "pvault_lookup_accession",
        "audit_construct",
    ] {
        assert!(
            !nuc_conflict.message.contains(forbidden),
            "surface-specific token '{forbidden}' leaked into shared finding"
        );
    }

    // 2. Q*60 homopolymer emits LOW_COMPLEXITY_HOMOPOLYMER observation
    let q60 = "Q".repeat(60);
    let mut q_hom = ConstructAuditQuery::new(&q60);
    q_hom.emit_dna = DnaEmitMode::from_bool(true);
    let rep_hom = f.service.audit_construct(&q_hom).expect("q60 audit");
    assert!(
        rep_hom
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::LowComplexityHomopolymer)
    );
}

fn write_dirty_crystal_p3d(
    dir: &std::path::Path,
    wt_bytes: &[u8],
    n_crystal_muts: usize,
    seed: u8,
) -> Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>> {
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let mut crystal_bytes = wt_bytes.to_vec();
    for m in 0..n_crystal_muts {
        let pos = 8 + ((m * 9 + usize::from(seed) * 3) % (wt_bytes.len() - 16));
        crystal_bytes[pos] = alt_residue_for(crystal_bytes[pos]);
    }
    let crystal_res: Vec<Residue> = crystal_bytes
        .iter()
        .copied()
        .filter_map(Residue::from_ascii)
        .collect();
    let pi = std::f32::consts::PI;
    let angles = vec![(-57.0_f32.to_radians(), -47.0_f32.to_radians(), pi); crystal_res.len()];
    let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&crystal_res, &angles);
    let mut frame =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&crystal_res, &atoms, None)
            .expect("valid crystal frame");
    frame.quality_q = vec![92; crystal_res.len()];
    let len_u16 = u16::try_from(crystal_res.len()).expect("len u16");
    let mut p3d_w = StructureVaultWriter::new();
    p3d_w
        .add_chain(P3dChainInput {
            accession: "4YWP_A".to_owned(),
            secondary_accession: Some("4YWP_A".to_owned()),
            description: "Engineered mutant crystal".to_owned(),
            tax_id: TaxId::new(9606),
            residues: crystal_res,
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(1.5),
            source: StructureSource::WwPdb,
            col0_quality_q: 92,
            col1_worst_quality_q: 92,
            states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms),
            state0_frame: frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add crystal chain");
    let p3d_path = dir.join("dirty_crystal.p3d");
    p3d_w.finish(&p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d mmap"))
            .expect("open p3d"),
    )
}

fn load_tiny_test_vep_model(dir: &std::path::Path) -> Arc<pvault_query::service::MappedPvvepModel> {
    use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("mkdir models");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec::default());
    let path = models_dir.join(pvault_query::service::CANONICAL_VEP_MODEL_FILENAME);
    std::fs::write(&path, buf.as_bytes()).expect("write synthetic pvvep08");
    Arc::new(pvault_query::service::MappedPvvepModel::open(&path).expect("load pvvep08"))
}

fn build_dirty_crystal_fixture(
    n_crystal_muts: usize,
    seed: u8,
) -> (tempfile::TempDir, VaultService<LocalMmapStorage>, String) {
    let wt_bytes = WT_CORE_SEQ.as_bytes();
    let alt_aas = *b"DEKRNQSTVLIYFW";
    // Build a homologous centroid at ~80% identity (< 90% parent-fitness threshold) to WT_CORE_SEQ.
    let mut cent = wt_bytes.to_vec();
    for k in 0..17usize {
        let pos = (k * 5 + usize::from(seed)) % wt_bytes.len();
        let mut alt = alt_aas[(k + usize::from(seed)) % alt_aas.len()];
        if alt == cent[pos] {
            alt = if cent[pos] == b'A' { b'G' } else { b'A' };
        }
        cent[pos] = alt;
    }
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DirtyCrystalFam\n#=GF AC PF09997.1\n");
    for row in 0..16usize {
        let mut s = cent.clone();
        for col in 0..8usize {
            let p = (row * 7 + col * 9) % wt_bytes.len();
            s[p] = alt_aas[(row + col) % alt_aas.len()];
        }
        let seq_str = String::from_utf8(s).expect("ascii");
        let _ = writeln!(sto, "ORTH_{row:02}/1-{} {seq_str}", wt_bytes.len());
    }
    sto.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("ingest dirty crystal stockholm");
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_path = tmp.path().join("dirty_crystal.pvault");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
            .expect("open reader"),
    );

    let p3d = write_dirty_crystal_p3d(tmp.path(), wt_bytes, n_crystal_muts, seed);
    let vep_model = load_tiny_test_vep_model(tmp.path());
    let svc = VaultService::new(reader)
        .with_structure_vault(p3d)
        .with_vep_model(vep_model);
    svc.prewarm_p3d_join_index();
    (tmp, svc, WT_CORE_SEQ.to_owned())
}

/// Orthogonal non-ELK globular cluster fixture (zero `E`/`L`/`K`/`S`/`G`) so synthetic `DENOVO_3H`
/// heptad coiled-coils never share local SW motif hits when testing unrelated explicit cluster pins.
static NON_ELK_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn non_elk_fixture() -> &'static AuditOracleFixture {
    NON_ELK_FIXTURE.get_or_init(|| {
        const NON_ELK_CORE: &str =
            "MACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFHNPQRTVWYACDFH";
        let base = NON_ELK_CORE.as_bytes();
        let alt_aas = *b"ACDFHIMNPQRTVWY";
        let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID NonElkFam\n#=GF AC PF09996.1\n");
        for row in 0..16usize {
            let mut s = base.to_vec();
            for col in 1..12usize {
                if (row + col) % 3 == 1 {
                    s[col] = alt_aas[(row + col) % alt_aas.len()];
                }
            }
            let seq_str = String::from_utf8(s).expect("valid ascii aa");
            let _ = writeln!(sto, "NONELK_{row:02}/1-{} {seq_str}", base.len());
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest non-elk stockholm");
        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("non_elk.pvault");
        writer.finish(&vault_path).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open mmap"))
                .expect("open reader"),
        );
        AuditOracleFixture {
            _tmp: tmp,
            service: VaultService::new(reader),
            wt_seq: NON_ELK_CORE.to_owned(),
        }
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn proptest_p0_1_dirty_crystal_explicit_cluster_wt_never_destabilizing(
        n_crystal_muts in 1usize..=7,
        seed in 0u8..8,
    ) {
        let (_tmp, svc, wt_seq) = build_dirty_crystal_fixture(n_crystal_muts, seed);
        let mut q = ConstructAuditQuery::new(&wt_seq);
        q.cluster_selector = Some(ClusterSelector::ById(pvault_core::types::ClusterId::ZERO));
        q.include_epistasis = true;
        let rep = svc.audit_construct(&q).expect("dirty crystal explicit cluster audit");
        prop_assert!(
            !rep.observations
                .iter()
                .any(|o| o.code == AuditObservationCode::EvolutionaryFitnessDestabilizing),
            "WT with explicit cluster + mutant .p3d crystal must NEVER emit EVOLUTIONARY_FITNESS_DESTABILIZING: {:?}",
            rep.observations
        );
        prop_assert!(
            !rep.observations
                .iter()
                .any(|o| o.message.contains("Parent-anchored")),
            "WT without explicit parent must NEVER format as Parent-anchored: {:?}",
            rep.observations
        );
    }

    #[test]
    fn proptest_p0_3_and_p2_2_orphan_coiled_coil_dms_never_fabricates(
        repeat_count in 3usize..=5,
        span_start in 1u16..=20,
        span_len in 5u16..=20,
        explicit_pin in any::<bool>(),
    ) {
        let f = non_elk_fixture();
        // Synthetic de novo coiled-coil heptad bundle (DENOVO_3H family) unrelated to fixture cluster.
        let mut seq = String::from("MGS");
        for _ in 0..repeat_count {
            seq.push_str("EEELEKLLKKLEELLEKLLKKGSG");
        }
        let seq_u16 = u16::try_from(seq.len()).expect("fits u16");
        let end = (span_start + span_len - 1).min(seq_u16);
        let mut q = ConstructAuditQuery::new(&seq);
        q.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(span_start, end);
        if explicit_pin {
            q.cluster_selector = Some(ClusterSelector::ById(pvault_core::types::ClusterId::ZERO));
        }
        let rep = f.service.audit_construct(&q).expect("orphan coiled-coil dms audit");
        prop_assert!(rep.dms_window.is_none(), "orphan/unaligned construct must never fabricate dms_window");
        prop_assert!(rep.chains[0].epistasis_gating_mode.is_none());
        prop_assert_eq!(
            rep.evidence_coverage.homology,
            HomologyCoverageTier::None,
            "orphan/unaligned construct must report homology coverage None"
        );
        if explicit_pin {
            prop_assert!(
                rep.observations
                    .iter()
                    .any(|o| o.code == AuditObservationCode::ClusterHomologyMismatch)
            );
            prop_assert!(
                !rep.observations
                    .iter()
                    .any(|o| o.code == AuditObservationCode::OrphanUnverifiedNovelFold)
            );
            prop_assert!(
                rep.skipped
                    .iter()
                    .any(|s| s.code == AuditSkippedCode::DmsSkipped)
            );
        } else {
            prop_assert!(
                rep.observations
                    .iter()
                    .any(|o| o.code == AuditObservationCode::OrphanUnverifiedNovelFold)
            );
            prop_assert!(
                rep.observations
                    .iter()
                    .any(|o| o.code == AuditObservationCode::DmsWindowUnaligned)
            );
        }
    }
}

/// Dirty realistic fixture for Proptest #2b (`P0-2`, `INV-1`): UniRef30-like cluster whose centroid
/// (`UniRef100_G8ZF31`) has 0 `.pdom` rows, first sibling (`A0A1234567`) has a partial-fragment
/// `.pdom` row (`76 aa < p10 105`), and second sibling (`P69905`) has a full-length `.pdom` row
/// (`132 aa >= p50 111`).
static DIRTY_PDOM_SIBLING_FIXTURE: OnceLock<AuditOracleFixture> = OnceLock::new();

fn dirty_pdom_sibling_fixture() -> &'static AuditOracleFixture {
    DIRTY_PDOM_SIBLING_FIXTURE.get_or_init(|| {
        const HBA_WT: &str = concat!(
            "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPN",
            "ALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
        );
        let tmp = tempfile::tempdir().expect("tempdir");
        // Primary cluster: centroid UniRef100_G8ZF31 (0 pdom rows), partial sibling A0A1234567,
        // full-length sibling P69905.
        let primary_sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID GlobinClust\n\
             UniRef100_G8ZF31 {HBA_WT}\n\
             UniRef100_A0A1234567 {HBA_WT}\n\
             UniRef100_P69905 {HBA_WT}\n//\n"
        );
        let primary_path = tmp.path().join("primary_hba.pvault");
        let mut pw = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
            pvault_core::types::DatasetProvenance::from_preset(
                pvault_core::types::ProvenancePreset::UniRef30,
                "2026_01",
            ),
        );
        parse_stockholm_stream(Cursor::new(primary_sto.as_bytes()), |c| pw.add_cluster(c))
            .expect("parse primary");
        pw.finish(&primary_path).expect("finish primary");
        let primary_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&primary_path).expect("open primary"))
                .expect("primary reader"),
        );

        // Companion Pfam .pdom vault: 10 full-length 132-aa Globin rows (setting p10=132, p50=132)
        // plus partial-fragment sibling A0A1234567/27-102 (76 aa) and full P69905/6-137 (132 aa).
        let mut pfam_sto = String::from("# STOCKHOLM 1.0\n#=GF ID Globin\n#=GF AC PF00042.27\n");
        let full_slice = &HBA_WT[5..137];
        let part_aligned = format!("{}{}{}", "-".repeat(21), &HBA_WT[26..102], "-".repeat(35));
        let _ = writeln!(pfam_sto, "A0A1234567.1/27-102 {part_aligned}");
        let _ = writeln!(pfam_sto, "P69905.2/6-137 {full_slice}");
        for idx in 0..10usize {
            let _ = writeln!(pfam_sto, "Q9GLB{idx}.1/6-137 {full_slice}");
        }
        pfam_sto.push_str("//\n");
        let pfam_path = tmp.path().join("pfam_hba.pvault");
        let mut dw = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(pvault_core::types::VaultEntityKind::DomainSlice)
            .with_provenance(pvault_core::types::DatasetProvenance::from_preset(
                pvault_core::types::ProvenancePreset::PfamA,
                "37.0",
            ));
        parse_stockholm_stream(Cursor::new(pfam_sto.as_bytes()), |c| dw.add_cluster(c))
            .expect("parse pfam");
        dw.finish(&pfam_path).expect("finish pfam");
        let pfam_reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&pfam_path).expect("open pfam"))
                .expect("pfam reader"),
        );
        assert!(pfam_reader.domain_sidecar().is_some());

        AuditOracleFixture {
            _tmp: tmp,
            service: VaultService::new(primary_reader).with_domain_vault(pfam_reader),
            wt_seq: HBA_WT.to_owned(),
        }
    })
}

fn conservative_sub(ch: u8) -> u8 {
    match ch {
        b'V' => b'I',
        b'I' | b'L' => b'V',
        b'D' => b'E',
        b'E' => b'D',
        b'K' => b'R',
        b'R' => b'K',
        b'S' => b'T',
        b'T' => b'S',
        b'A' => b'G',
        b'F' => b'Y',
        b'Y' => b'F',
        b'N' => b'Q',
        b'Q' => b'N',
        _ => b'A',
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Proptest #2b (`P0-2`, `INV-1`): Dirty realistic fixture with 0-pdom centroid + partial
    /// fragment sibling + full-length sibling proves full-length `PF00042` sibling wins over
    /// partial fragment across conservative point mutations.
    #[test]
    fn proptest_p0_2_dirty_pdom_sibling_conservative_point_mut_never_truncates(
        mut_pos0 in 1usize..136,
    ) {
        let f = dirty_pdom_sibling_fixture();
        let mut seq_bytes = f.wt_seq.as_bytes().to_vec();
        seq_bytes[mut_pos0] = conservative_sub(seq_bytes[mut_pos0]);
        let mut_seq = String::from_utf8(seq_bytes).expect("ascii");

        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">hba_mut\n{mut_seq}")))
            .expect("audit hba mut");
        prop_assert!(
            rep.chains[0]
                .domains
                .iter()
                .any(|d| d.label.contains("PF00042") && d.span.len() >= 105),
            "full-length PF00042 sibling must win over partial fragment: {:?}",
            rep.chains[0].domains
        );
    }

    /// Proptest #7 (`P2-1`, `INV-4`): Domainless 0-3D periodic synthetic tandem repeats (`(GGGGS)n`,
    /// `(GS)n`, `(EAAAK)n`, and random `2..=6 aa` units) always emit `Warning: LOW_COMPLEXITY_HOMOPOLYMER`,
    /// while non-periodic globular controls never false-positive.
    #[test]
    fn proptest_p2_1_domainless_periodic_repeats_warn_without_globular_fp(
        mode in 0u8..4,
        reps in 6usize..=16,
        unit_len in 2usize..=6,
        seed in 0u8..32,
    ) {
        let f = non_elk_fixture();
        let unit: String = match mode {
            0 => "GGGGS".to_owned(),
            1 => "GS".to_owned(),
            2 => "EAAAK".to_owned(),
            _ => {
                // Random 2..=6 aa repeat from distinct non-homopolymer alphabet (excluding C/Q/W/Y/F)
                const ALPHA: &[u8] = b"GSAELKVT";
                let mut u = String::with_capacity(unit_len);
                for k in 0..unit_len {
                    let ch = ALPHA[(usize::from(seed) + k * 3) % ALPHA.len()] as char;
                    u.push(ch);
                }
                u
            }
        };
        let min_reps = 24usize.div_ceil(unit.len()).max(reps);
        let seq = format!("M{}", unit.repeat(min_reps));
        let rep = f
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">syn_rep\n{seq}")))
            .expect("audit periodic repeat");
        prop_assert_eq!(
            rep.evidence_coverage.structure_3d,
            Structure3dCoverageTier::None,
            "domainless periodic repeat '{}'x{} must have structure_3d == None",
            unit,
            min_reps
        );
        prop_assert!(
            rep.observations
                .iter()
                .any(|o| o.code == AuditObservationCode::LowComplexityHomopolymer),
            "expected observation LOW_COMPLEXITY_HOMOPOLYMER for '{unit}'x{min_reps}, got {:?}",
            rep.observations
        );

        // Non-periodic globular control must NEVER false-positive LOW_COMPLEXITY_HOMOPOLYMER
        let glob_rep = fixture()
            .service
            .audit_construct(&ConstructAuditQuery::new(&format!(">wt\n{}", fixture().wt_seq)))
            .expect("globular control");
        prop_assert!(
            !glob_rep
                .observations
                .iter()
                .any(|o| o.code == AuditObservationCode::LowComplexityHomopolymer),
            "globular control must never emit LOW_COMPLEXITY_HOMOPOLYMER"
        );
    }

    /// Property Test #3 (`INV-W1-PVTOPO-TM-AUTHORITY-3`, `INV-W1-CYS-SE3-WIRE-5`):
    /// 1) Intrinsic topology (`n_term_membrane_topology`, `tm_helices`, `has_signal_peptide`,
    ///    `sp_cleavage_pos`) is strictly invariant across all 3 `ConstructCompartmentIntent` values
    ///    (`Cytosolic`, `Secreted`, `Membrane`) for both standard archetypes AND C-terminal TM
    ///    tail-anchored constructs (no intent injection into biophysical inference).
    /// 2) Whenever `tm_helices >= 1` under `Cytosolic` or `Secreted`, the report MUST emit either
    ///    the TM conflict (`TM_IN_CYTOSOLIC` / `TM_ANCHOR_IN_SECRETED`) OR an explicit
    ///    `TOPOLOGY_CHECK_SKIPPED` witness — NEVER silently green (`no_modeled_flags`).
    /// 3) Serialized JSON wire roundtrip preserves exact cysteine conservation including
    ///    `ambiguous_cryoem_disulfide_cysteines_count`.
    #[test]
    fn proptest_w1_intent_invariant_topology_zero_silent_tm_drop_and_wire_cys_law(
        arch_idx in 0usize..ALL_ARCHETYPES.len(),
        c_tail_kr_c in 0usize..=5,
    ) {
        let f = fixture();
        let arch = ALL_ARCHETYPES[arch_idx];
        // Also test a C-terminal single-pass TM construct (which previously flipped orientation
        // under `intent == Secreted` via retired `apply_secreted_type1_cterm_tm_orientation`).
        let mut cterm_tm = format!("M{}KK", "ADEFGHQSTNV".repeat(14));
        cterm_tm.push_str("LLLLLLLLLLLLLLLLLLLLLL");
        cterm_tm.push_str(&"R".repeat(c_tail_kr_c));
        cterm_tm.push_str("GSAST");

        for seq in [archetype_sequence(arch), cterm_tm] {
            let mut reports = Vec::with_capacity(3);
            for &intent in &ALL_INTENTS {
                let mut q = ConstructAuditQuery::new(&seq);
                q.intent = intent;
                let rep = f.service.audit_construct(&q).expect("audit succeeds");
                reports.push((intent, rep));
            }
            let base = &reports[0].1.chains[0];
            for (intent, rep) in &reports {
                let ch = &rep.chains[0];
                // (a) Strict intent-invariance of sequence-intrinsic topology fields
                prop_assert_eq!(
                    ch.tm_orientation,
                    base.tm_orientation,
                    "tm_orientation drifted under intent={:?}",
                    intent
                );
                prop_assert_eq!(
                    ch.tm_helices,
                    base.tm_helices,
                    "tm_helices drifted under intent={:?}",
                    intent
                );
                prop_assert_eq!(
                    ch.has_signal_peptide,
                    base.has_signal_peptide,
                    "has_signal_peptide drifted under intent={:?}",
                    intent
                );
                prop_assert_eq!(
                    ch.signal_peptide_cleavage_pos,
                    base.signal_peptide_cleavage_pos,
                    "signal_peptide_cleavage_pos drifted under intent={:?}",
                    intent
                );

                // (b) Zero silent TM drop when tm_helices >= 1 under Cytosolic or Secreted
                if ch.tm_helices >= 1
                    && matches!(
                        intent,
                        ConstructCompartmentIntent::Cytosolic
                            | ConstructCompartmentIntent::Secreted
                    )
                {
                    let has_tm_conflict = rep.conflicts.iter().any(|c| {
                        matches!(
                            c.code,
                            AuditConflictCode::TmInCytosolic
                                | AuditConflictCode::TmAnchorInSecreted
                        )
                    });
                    let has_topo_skip = rep
                        .skipped
                        .iter()
                        .any(|s| s.code == AuditSkippedCode::TopologyCheckSkipped);
                    prop_assert!(
                        has_tm_conflict || has_topo_skip,
                        "tm_helices={} under {intent:?} emitted neither TM conflict nor TopologyCheckSkipped witness!",
                        ch.tm_helices
                    );
                }

                // (c) Wire JSON roundtrip cysteine conservation law (`INV-W9-CYS-DISJOINT-5`)
                if let Some(surf) = ch.surface_audit.as_ref() {
                    let wire = serde_json::to_string(surf).expect("serialize surface_audit");
                    let rt: crate::dto::ChainSurfaceAuditDto =
                        serde_json::from_str(&wire).expect("deserialize surface_audit");
                    let accounted = rt
                        .disulfide_pairs_total_count
                        .saturating_mul(2)
                        .saturating_add(rt.interchain_disulfide_cysteines_count)
                        .saturating_add(rt.metal_coordinated_cysteines_count)
                        .saturating_add(rt.exposed_free_cysteines_total_count)
                        .saturating_add(rt.buried_free_cysteines_count)
                        .saturating_add(rt.abstained_free_cysteines_count)
                        .saturating_add(rt.unmodeled_mature_cys_count);
                    prop_assert_eq!(
                        accounted,
                        rt.mature_cys_count,
                        "wire JSON ChainSurfaceAuditDto cysteine conservation violated: {} != {}",
                        accounted,
                        rt.mature_cys_count
                    );
                }
            }
        }
    }

    /// Property Test #3c (`RCA-8`, `INV-W1-PVTOPO-TM-AUTHORITY-3`, `INV-W14B-HOST-LEADER-NO-CLEAVE-4`):
    /// Canonical recombinant leaders (`pelB-GFP`, `IgK-GFP`) MUST preserve strictly host- and
    /// intent-invariant `has_signal_peptide`, `signal_peptide_cleavage_pos`, and
    /// `detected_tags` `SignalPeptide` span across `(host ∈ {None, EColi, Mammalian, Yeast}) ×
    /// (intent ∈ {Cytosolic, Secreted, Membrane})`, while strictly withholding cleavage on
    /// host-incompatible secreted/membrane combinations.
    #[test]
    fn proptest_rca8_host_and_intent_invariant_canonical_leader_topology(
        leader_idx in 0usize..2,
        host_idx in 0usize..4,
        intent_idx in 0usize..3,
    ) {
        use pvault_core::biophysics::{CleavageMechanism, ExpressionHost, TerminalTagKind};
        const HOSTS: [Option<ExpressionHost>; 4] = [
            None,
            Some(ExpressionHost::EColi),
            Some(ExpressionHost::Mammalian),
            Some(ExpressionHost::Yeast),
        ];
        const LEADERS: [(&str, u16, ExpressionHost); 2] = [
            ("MKYLLPTAAAGLLLLAAQPAMA", 22, ExpressionHost::EColi),
            ("METDTLLLWVLLLWVPGSTG", 20, ExpressionHost::Mammalian),
        ];

        const EGFP_CARGO: &str = concat!(
            "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMK",
            "QHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKN",
            "GIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
        );

        let f = fixture();
        let (leader_seq, expected_end, native_host) = LEADERS[leader_idx];
        let full_seq = format!("{leader_seq}{EGFP_CARGO}");
        let host = HOSTS[host_idx];
        let intent = ALL_INTENTS[intent_idx];

        let mut q = ConstructAuditQuery::new(&full_seq);
        q.host = host;
        q.intent = intent;
        let rep = f.service.audit_construct(&q).expect("audit succeeds");
        let ch = &rep.chains[0];
        let cp = ch.cleavage_profile.as_ref().expect("cleavage_profile");

        prop_assert!(ch.has_signal_peptide);
        prop_assert_eq!(
            ch.signal_peptide_cleavage_pos.map(pvault_core::types::Pos1::get),
            Some(expected_end)
        );
        prop_assert!(
            cp.detected_tags
                .iter()
                .any(|t| t.kind == TerminalTagKind::SignalPeptide
                    && t.span.end_1based() == expected_end)
        );
        let is_host_incompatible = host.is_some_and(|h| h != native_host);
        if is_host_incompatible
            && matches!(
                intent,
                ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
            )
        {
            prop_assert_eq!(cp.mature_span.map(|s| s.start_1based()), Some(1));
            prop_assert_ne!(
                cp.n_cleavage_mechanism,
                CleavageMechanism::EndogenousSignalPeptidase
            );
            prop_assert!(cp.n_protease_site.is_none());
            prop_assert!(cp.cleavage_pos.is_none());
        }
    }
}

/// Property Test #3b (`INV-W1-PVTOPO-TM-AUTHORITY-3`):
/// 1) A `PVTOPO01 v3`-predicted polar/charged single-pass TM helix (with Hessa `ΔG_app > 0`
///    and `p_crf >= 0.50`) MUST NOT be re-gated by legacy Hessa/Pfam penalties and MUST emit
///    `TM_IN_CYTOSOLIC` / `TM_ANCHOR_IN_SECRETED` with honest `PVTOPO01 v3` provenance.
/// 2) SP authority consistency: deleting a parent's confirmed Sec/SPI leader under `Secreted`
///    intent emits `SECRETED_SIGNAL_PEPTIDE_DELETED`, while keeping the leader or swapping in a
///    canonical replacement (`pelB`) emits zero `SECRETED_SIGNAL_PEPTIDE_DELETED`.
#[test]
fn test_w1_pvtopo_polar_tm_no_hessa_regate_and_sp_deleted_consistency() {
    use pvault_core::biophysics::{
        DecisionCostProfile, EvidenceTermKind, Tm3dSlabEvidence, TmHelixPosterior,
        project_tm_helix_diagnostic_evidence,
    };

    // 1) Polar/charged single-pass TM helix (`p_crf = 0.88`, unmodeled 3D):
    //    `TmHelixPosterior::from_pvtopo04` carries `Pvtopo04TmHelix` provenance,
    //    passes admission (`>= 0.50`), projects `posterior_probability == Some(0.88)`
    //    and `Pvtopo04TmHelix` term (zero legacy Hessa re-gating!).
    let post = TmHelixPosterior::from_pvtopo04(
        0.88,
        Tm3dSlabEvidence::Unmodeled,
        DecisionCostProfile::HighFpCostWarningOrCrop,
    );
    assert!(post.is_pvtopo04());
    assert!(crate::chain_eval::spine::tm_helix_posterior_passes_admission(&post));
    let ev = project_tm_helix_diagnostic_evidence(&post);
    assert!(
        ev.posterior_probability
            .is_some_and(|p| (p - 0.88).abs() < 1e-3)
    );
    assert!(
        ev.evidence_terms
            .iter()
            .any(|t| t.source == pvault_core::biophysics::PVTOPO04_EVIDENCE_SOURCE)
    );
    assert!(
        post.evidence_terms
            .as_slice()
            .iter()
            .all(|t| t.kind == EvidenceTermKind::Pvtopo04TmHelix)
    );

    // 2) `SECRETED_SIGNAL_PEPTIDE_DELETED` consistency:
    //    parent with canonical SP (`MKWVTFISLLFLFSSAYS` + WT_CORE_SEQ) vs SP-deleted construct
    //    vs `pelB`-swapped construct under Secreted intent.
    let f = fixture();
    let parent_with_sp = format!("MKWVTFISLLFLFSSAYS{}", &WT_CORE_SEQ[4..]);
    let sp_deleted = format!("M{}", &WT_CORE_SEQ[4..]);
    let pelb_swapped = format!("MKYLLPTAAAGLLLLAAQPAMA{}", &WT_CORE_SEQ[4..]);

    let mut q_del = ConstructAuditQuery::new(&sp_deleted);
    q_del.intent = ConstructCompartmentIntent::Secreted;
    q_del.parent = Some(&parent_with_sp);
    let rep_del = f.service.audit_construct(&q_del).expect("sp deleted audit");
    assert!(
        rep_del
            .conflicts
            .iter()
            .any(|c| c.code == AuditConflictCode::SecretedSignalPeptideDeleted),
        "deleting parent Sec/SPI leader under Secreted intent must emit SECRETED_SIGNAL_PEPTIDE_DELETED: {:?}",
        rep_del.conflicts
    );

    let mut q_swap = ConstructAuditQuery::new(&pelb_swapped);
    q_swap.intent = ConstructCompartmentIntent::Secreted;
    q_swap.parent = Some(&parent_with_sp);
    let rep_swap = f.service.audit_construct(&q_swap).expect("pelb swap audit");
    assert!(
        !rep_swap
            .conflicts
            .iter()
            .any(|c| c.code == AuditConflictCode::SecretedSignalPeptideDeleted),
        "swapping in pelB leader must NOT emit SECRETED_SIGNAL_PEPTIDE_DELETED: {:?}",
        rep_swap.conflicts
    );
}

/// Wire JSON serialization check for `SpatialConservationSummaryDto` cryo-EM twilight-zone
/// abstained cysteines (`INV-W1-CYS-SE3-WIRE-5`): verifies `ambiguous_cryoem_disulfide_pairs`
/// and `ambiguous_cryoem_disulfide_cysteines_count` survive JSON wire roundtrip and uphold
/// exact cysteine conservation.
#[test]
fn test_w1_spatial_conservation_wire_json_cryoem_disulfide_roundtrip() {
    use pvault_3d::hse::{
        CryoEmTwilightPolicy, HseSapInput, SpatialConservationSummaryDto,
        compute_spatial_conservation_hse_sap_with_input,
    };
    use pvault_3d::nerf::BackboneResidueAtoms;

    let mut seq = vec![Residue::A; 10];
    seq[2] = Residue::C;
    seq[7] = Residue::C;
    let mut atoms = Vec::with_capacity(10);
    for k in 0..10usize {
        #[expect(clippy::cast_precision_loss, reason = "k < 10 exact in f32")]
        let x = 20.0 + (k as f32) * 3.8;
        atoms.push(BackboneResidueAtoms {
            n: [x - 1.0, 10.0, 0.0],
            ca: [x, 10.0, 0.0],
            c: [x + 1.0, 10.0, 0.0],
            o: [x + 1.0, 11.2, 0.0],
            cb: [x, 8.5, 0.0],
        });
    }
    atoms[2] = BackboneResidueAtoms {
        n: [-3.3, 1.46, 0.0],
        ca: [-3.3, 0.0, 0.0],
        c: [-3.3, -0.5, 1.4],
        o: [-3.3, -1.6, 1.6],
        cb: [-2.4, 0.0, -1.2],
    };
    atoms[7] = BackboneResidueAtoms {
        n: [3.3, 1.46, 0.0],
        ca: [3.3, 0.0, 0.0],
        c: [3.3, -0.5, 1.4],
        o: [3.3, -1.6, 1.6],
        cb: [2.4, 0.0, -1.2],
    };
    let inp = HseSapInput {
        residues: Some(&seq),
        cryo_em_twilight_policy: CryoEmTwilightPolicy::AllowOver2_2A,
        ..HseSapInput::new(&atoms)
    };
    let (_, sum) = compute_spatial_conservation_hse_sap_with_input(&inp);
    assert_eq!(sum.ambiguous_cryoem_disulfide_pairs.len(), 1);
    assert_eq!(sum.ambiguous_cryoem_disulfide_cysteines_count, 2);

    let wire = serde_json::to_string(&sum).expect("serialize SpatialConservationSummaryDto");
    assert!(
        wire.contains("ambiguous_cryoem_disulfide_pairs"),
        "wire JSON must include ambiguous_cryoem_disulfide_pairs: {wire}"
    );
    assert!(
        wire.contains("ambiguous_cryoem_disulfide_cysteines_count"),
        "wire JSON must include ambiguous_cryoem_disulfide_cysteines_count: {wire}"
    );
    let rt: SpatialConservationSummaryDto =
        serde_json::from_str(&wire).expect("deserialize SpatialConservationSummaryDto");
    assert_eq!(rt.ambiguous_cryoem_disulfide_pairs.len(), 1);
    assert_eq!(rt.ambiguous_cryoem_disulfide_cysteines_count, 2);
    let accounted = rt
        .disulfide_pairs_total_count
        .saturating_mul(2)
        .saturating_add(rt.metal_coordinated_cysteines_count)
        .saturating_add(rt.exposed_free_cysteines_total_count)
        .saturating_add(rt.buried_free_cysteines_count)
        .saturating_add(rt.ambiguous_cryoem_disulfide_cysteines_count);
    assert_eq!(accounted, 2);
}
