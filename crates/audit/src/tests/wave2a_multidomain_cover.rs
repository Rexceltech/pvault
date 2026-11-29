//! Wave 2 Lane A tests: Iterative Greedy Non-Overlapping Multi-Domain Cover (`Chvátal 1979`;
//! `Finn et al. 2011`), Bounded Pass-2 Uncovered-Segment Enrichment (`INV-W2A-COVER-INTERVALS-1`,
//! `INV-W2A-PASS2-BOUNDED-2`), and Uniform Domain-Frame Dual-Track Composite 3D & Holo Parity
//! (`INV-W2A-COMPOSITE-3D-DUALTRACK-3`).

use super::super::chain_eval::PrecomputedChainSpine;
use super::super::surface_and_rescue::PrecomputedChainSpineCore;
use super::super::surface_and_rescue::{UnifiedDomain3dEvalInput, UnifiedDomain3dOutcome};
use super::super::*;
use super::fixtures::{cspan, place_atom_with_cb, synthesize_compact_globular_backbone};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, ConstructDiagnosticSeverity,
    compute_soluble_core_crop,
};
use pvault_core::types::{
    CanonicalSpan0, CentroidColSpan1, ClusterId, CofactorCode, ExperimentalResolution,
    PolypeptideSlice, Residue, SeqId, SequenceDelta, StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

type AuditMmapSvc<'a> = crate::AuditSvc<'a, LocalMmapStorage>;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn make_hit(
    cid: u32,
    q_start: u16,
    q_end: u16,
    score: i32,
    bit_score: f32,
) -> TransitiveClusterHit {
    let span_len = q_end.saturating_sub(q_start).saturating_add(1);
    TransitiveClusterHit {
        cluster_id: ClusterId::new(cid).expect("valid cid"),
        centroid_seq_id: SeqId::new(cid).expect("valid sid"),
        alignment_score: score,
        bit_score,
        e_value: 1.0e-20,
        pct_id_to_query: 90,
        pct_id_aligned: 95,
        core_pct_id: 95,
        cov_query: 90,
        cov_target: 95,
        query_span: cspan(q_start, q_end),
        centroid_span: CentroidColSpan1::from_raw_1based(1, span_len).expect("centroid span"),
        centroid_len: span_len,
        member_count: 4,
        aln_len: u32::from(span_len),
        matches_1d: span_len,
        mismatches_1d: 0,
        gap_opens: 0,
        cigar: format!("{span_len}="),
        query_to_centroid: SequenceDelta {
            start_pos: q_start.saturating_sub(1),
            ops: Vec::new(),
        },
    }
}

struct SynthP3dChain<'a> {
    acc: &'a str,
    sec: Option<&'a str>,
    residues: &'a [Residue],
    span_start: u16,
    atoms: &'a [BackboneResidueAtoms],
    source: StructureSource,
    resolution: Option<f32>,
    quality_q: Vec<u8>,
    bound_cofactors: Vec<CofactorCode>,
    cofactor_contacts: Vec<u16>,
}

fn build_p3d_chain(spec: SynthP3dChain<'_>) -> P3dChainInput {
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(spec.residues, spec.atoms, None).expect("frame");
    let (col0_q, col1_q) = if spec.quality_q.is_empty() {
        (0u8, 0u8)
    } else {
        let sum: u32 = spec.quality_q.iter().map(|&q| u32::from(q)).sum();
        let mean =
            u8::try_from(sum / u32::try_from(spec.quality_q.len()).expect("len")).unwrap_or(0);
        let ext = if spec.source.is_experimental() {
            spec.quality_q.iter().copied().max().unwrap_or(0)
        } else {
            spec.quality_q.iter().copied().min().unwrap_or(0)
        };
        (mean, ext)
    };
    frame.quality_q = spec.quality_q;
    P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec.map(str::to_owned),
        description: format!("Synthetic {}", spec.acc),
        tax_id: TaxId::new(9606),
        residues: spec.residues.to_vec(),
        span: CanonicalSpan0::from_raw(
            spec.span_start,
            u16::try_from(spec.residues.len()).expect("len"),
        )
        .expect("span"),
        resolution: spec
            .resolution
            .and_then(ExperimentalResolution::from_angstroms),
        source: spec.source,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col1_q,
        states_3di: extract_3di_sequence(spec.atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: spec.bound_cofactors,
        cofactor_contact_positions: spec.cofactor_contacts,
    }
}

fn build_stockholm_service(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let pv_path = dir.join("wave2a_cover.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("wave2a_cover.p3d");
    let mut pw = StructureVaultWriter::new();
    for ch in p3d_chains {
        pw.add_chain(ch).expect("add chain");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
            .expect("p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

/// Deterministic pseudo-random diverse amino acid sequence (zero accidental Cys/His metal clusters
/// or protease/SP motifs) generated from a fixed LCG seed.
fn synth_domain_seq(seed: u64, len: usize, alphabet: &[u8]) -> String {
    let mut x = seed;
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let idx = usize::try_from((x >> 33) % (alphabet.len() as u64)).expect("idx");
        out.push(char::from(alphabet[idx]));
    }
    out
}

fn mutate_positions(base: &str, positions: &[usize], alt: char) -> String {
    let mut chars: Vec<char> = base.chars().collect();
    for &p in positions {
        if let Some(slot) = chars.get_mut(p) {
            *slot = if *slot == alt { 'A' } else { alt };
        }
    }
    chars.into_iter().collect()
}

/// Places a compact 3-His catalytic `ZN` coordination shell (`d_CB <= 6.0 Å`) at indices
/// `(i0, i1, i2)` in a globular backbone so `validate_holo_chain_cofactors` validates `ZN`.
fn place_compact_3his_zn_pocket(
    atoms: &mut [BackboneResidueAtoms],
    i0: usize,
    i1: usize,
    i2: usize,
) {
    atoms[i0] = place_atom_with_cb([2.0, 0.0, 0.0]);
    atoms[i1] = place_atom_with_cb([-2.0, 2.5, 0.0]);
    atoms[i2] = place_atom_with_cb([0.0, -2.5, 2.0]);
}

#[test]
fn wave2a_find_uncovered_domain_segments_edge_cases_and_determinism() {
    // 1. Empty cover / zero-length / zero-max guards
    assert_eq!(
        AuditMmapSvc::find_uncovered_domain_segments(&[], 200, 45, 2),
        vec![(0, 200)]
    );
    assert!(AuditMmapSvc::find_uncovered_domain_segments(&[], 44, 45, 2).is_empty());
    assert!(AuditMmapSvc::find_uncovered_domain_segments(&[], 0, 45, 2).is_empty());
    assert!(AuditMmapSvc::find_uncovered_domain_segments(&[], 200, 45, 0).is_empty());

    // 2. Full cover & near-full monomer cover (zero-alloc fast path)
    let full = make_hit(0, 1, 238, 900, 350.0);
    assert!(AuditMmapSvc::find_uncovered_domain_segments(&[&full], 238, 45, 2).is_empty());
    let near_full = make_hit(0, 44, 200, 800, 300.0);
    assert!(AuditMmapSvc::find_uncovered_domain_segments(&[&near_full], 244, 45, 2).is_empty());

    // 3. C-terminal gap (GFP 1..=238 inside 513-aa GFP-(GGGGS)3-CAH2)
    assert_eq!(
        AuditMmapSvc::find_uncovered_domain_segments(&[&full], 513, 45, 2),
        vec![(238, 513)]
    );

    // 4. N-terminal and C-terminal gaps sorted descending by length, tie-breaking left-to-right
    let mid_asym = make_hit(0, 61, 160, 500, 200.0); // left 0..60 (60), right 160..250 (90)
    assert_eq!(
        AuditMmapSvc::find_uncovered_domain_segments(&[&mid_asym], 250, 45, 2),
        vec![(160, 250), (0, 60)]
    );
    let mid_tie = make_hit(0, 61, 160, 500, 200.0); // left 0..60 (60), right 160..220 (60)
    assert_eq!(
        AuditMmapSvc::find_uncovered_domain_segments(&[&mid_tie], 220, 45, 2),
        vec![(0, 60), (160, 220)]
    );

    // 5. > 2 gaps capped longest-first with left-to-right tie-break + interior gap + <45 skipped
    let h1 = make_hit(0, 51, 100, 300, 120.0); // gap0: 0..50 (50)
    let h2 = make_hit(1, 145, 200, 300, 120.0); // gap1: 100..144 (44 < 45 -> skipped!)
    let h3 = make_hit(2, 281, 330, 300, 120.0); // gap2: 200..280 (80), gap3: 330..380 (50)
    assert_eq!(
        AuditMmapSvc::find_uncovered_domain_segments(&[&h1, &h2, &h3], 380, 45, 2),
        vec![(200, 280), (0, 50)]
    );

    // 6. Overlapping/touching intervals merged cleanly & clamped to seq_len
    let ov_a = make_hit(0, 10, 100, 400, 150.0);
    let ov_b = make_hit(1, 95, 210, 350, 130.0);
    let clamped = make_hit(2, 260, 600, 300, 110.0);
    assert_eq!(
        AuditMmapSvc::find_uncovered_domain_segments(&[&ov_a, &ov_b, &clamped], 300, 45, 2),
        vec![(210, 259)]
    );

    // 7. Monomer fast path via pass1_cover_indices_and_uncovered_segments
    assert!(
        AuditMmapSvc::pass1_cover_indices_and_uncovered_segments(std::slice::from_ref(&full), 238)
            .is_none()
    );
    assert!(
        AuditMmapSvc::pass1_cover_indices_and_uncovered_segments(std::slice::from_ref(&full), 99)
            .is_none()
    );
}

#[test]
fn wave2a_pass2_e_value_rescaling_preserves_calibrated_bitscore_and_superseding_merge() {
    // 1. Query-length-only E-value rescaling preserves calibrated bit_score (1D-12 PSSM parity)
    // and scales E-value monotonically with full_len >= seg_len.
    let mut pssm_hit = make_hit(7, 1, 120, 9999, 62.5); // unscaled PSSM alignment_score != bit_score
    pssm_hit.e_value =
        rescale_pass2_e_value_for_full_query_len(62.5, 160, 120, 50_000_000, 100_000);
    let seg_ev = pssm_hit.e_value;
    let rebased = rebase_and_gate_pass2_hit(pssm_hit, 240, 500, (50_000_000, 100_000))
        .expect("qualified Pass-2 hit must pass");
    assert_eq!(rebased.query_span, cspan(241, 360));
    assert_eq!(rebased.query_to_centroid.start_pos, 240);
    assert!(
        (rebased.bit_score - 62.5).abs() < 1.0e-6,
        "calibrated bit_score must be preserved verbatim (got {})",
        rebased.bit_score
    );
    assert!(
        rebased.e_value >= seg_ev && rebased.e_value <= 1.0e-3,
        "full-length E-value ({}) must be >= segment E-value ({seg_ev}) and <= 1e-3",
        rebased.e_value
    );
    assert_eq!(rebased.cov_query, 24); // 120 * 100 / 500

    // Overflow & out-of-bounds fail closed cleanly.
    let oob_hit = make_hit(8, 1, 120, 400, 120.0);
    assert!(rebase_and_gate_pass2_hit(oob_hit, 400, 500, (50_000_000, 100_000)).is_none());
    let low_bit = make_hit(9, 1, 60, 40, 22.0);
    assert!(rebase_and_gate_pass2_hit(low_bit, 100, 300, (50_000_000, 100_000)).is_none());
    let short_aln = make_hit(10, 1, 25, 200, 80.0);
    assert!(rebase_and_gate_pass2_hit(short_aln, 100, 300, (50_000_000, 100_000)).is_none());

    // 2. Superseding merge pins matched[0], places Pass-2 leaders ahead of redundant Pass-1 hits,
    // and evicts dead boundary-bleeding Pass-1 hit from the same cluster.
    let mut matched = vec![
        make_hit(1, 1, 238, 1200, 460.0),  // cover leader (DomainA)
        make_hit(2, 220, 480, 180, 65.0), // dead boundary-bleeding Pass-1 hit for DomainB (overlaps 19 aa)
        make_hit(10, 1, 235, 1100, 420.0), // redundant DomainA homolog
    ];
    let clean_dom_b = make_hit(2, 254, 513, 1050, 410.0);
    merge_pass2_domain_hits(&mut matched, &[0], vec![clean_dom_b]);
    assert_eq!(matched[0].cluster_id, ClusterId::new(1).expect("cid1"));
    assert_eq!(matched[1].cluster_id, ClusterId::new(2).expect("cid2"));
    assert_eq!(matched[1].query_span, cspan(254, 513));
    assert_eq!(
        matched
            .iter()
            .filter(|h| h.cluster_id == ClusterId::new(2).expect("cid2"))
            .count(),
        1,
        "dead boundary-bleeding Pass-1 hit for cluster 2 must be evicted by superseding Pass-2 hit"
    );
    assert_eq!(matched[2].cluster_id, ClusterId::new(10).expect("cid10"));
}

struct Top32ChimeraFixture {
    _tmp: tempfile::TempDir,
    svc: VaultService<LocalMmapStorage>,
    dom_a: String,
    dom_b: String,
}

fn build_top32_saturation_chimera_fixture() -> Top32ChimeraFixture {
    const SAFE_AA: &[u8] = b"ADEFGIKLMNPQRTVWY";
    let dom_a = synth_domain_seq(0x000A_11CE_0001, 130, SAFE_AA);
    let mut dom_b_chars: Vec<char> = synth_domain_seq(0xB0B0_0002, 120, SAFE_AA)
        .chars()
        .collect();
    dom_b_chars[30] = 'H';
    dom_b_chars[50] = 'H';
    dom_b_chars[70] = 'H';
    let dom_b: String = dom_b_chars.into_iter().collect();

    let mut sto = String::new();
    for k in 0..40usize {
        let s0 = if k == 0 {
            dom_a.clone()
        } else {
            mutate_positions(&dom_a, &[k % 120], 'A')
        };
        let s1 = mutate_positions(&s0, &[(k + 7) % 120, (k + 19) % 120], 'V');
        let acc0 = format!("P10{:03}_HUMAN/1-130", k + 1);
        let acc1 = format!("P10{:03}_MOUSE/1-130", k + 1);
        let _ = writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID DomA_{k}\n#=GF AC PF92001.1\n{acc0} {s0}\n{acc1} {s1}\n//"
        );
    }
    let dom_b_sib = mutate_positions(&dom_b, &[10, 20, 85], 'L');
    let _ = writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID DomB_CAH2\n#=GF AC PF92002.1\nP20001_HUMAN/1-120 {dom_b}\nP20001_MOUSE/1-120 {dom_b_sib}\n//"
    );

    let dom_a_res = parse_res(&dom_a);
    let dom_b_res = parse_res(&dom_b);
    let dom_a_atoms = synthesize_compact_globular_backbone(&dom_a_res);
    let mut dom_b_holo_atoms = synthesize_compact_globular_backbone(&dom_b_res);
    place_compact_3his_zn_pocket(&mut dom_b_holo_atoms, 30, 50, 70);
    let dom_b_afdb_atoms = synthesize_compact_globular_backbone(&dom_b_res);

    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let p3d_chains = vec![
        build_p3d_chain(SynthP3dChain {
            acc: "1DMA_A",
            sec: Some("P10001"),
            residues: &dom_a_res,
            span_start: 0,
            atoms: &dom_a_atoms,
            source: StructureSource::WwPdb,
            resolution: Some(1.6),
            quality_q: vec![20u8; dom_a_res.len()],
            bound_cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        }),
        build_p3d_chain(SynthP3dChain {
            acc: "AF-P20001-F1",
            sec: Some("P20001"),
            residues: &dom_b_res,
            span_start: 0,
            atoms: &dom_b_afdb_atoms,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            quality_q: vec![92u8; dom_b_res.len()],
            bound_cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        }),
        build_p3d_chain(SynthP3dChain {
            acc: "2CAH_A",
            sec: Some("P20001"),
            residues: &dom_b_res,
            span_start: 0,
            atoms: &dom_b_holo_atoms,
            source: StructureSource::WwPdb,
            resolution: Some(1.4),
            quality_q: vec![18u8; dom_b_res.len()],
            bound_cofactors: vec![zn],
            cofactor_contacts: vec![30, 50, 70],
        }),
    ];

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_stockholm_service(tmp.path(), &sto, p3d_chains);
    Top32ChimeraFixture {
        _tmp: tmp,
        svc,
        dom_a,
        dom_b,
    }
}

#[test]
fn wave2a_chimera_top32_saturation_pass2_discovers_domain_b_composite_3d_zn_and_linker() {
    let fx = build_top32_saturation_chimera_fixture();
    let linker = "GGGGSGGGGSGGGGS";

    // 1. Chimera DomainA-(GGGGS)3-DomainB
    let chimera_fasta = format!(">chimera_domA_domB\n{}{linker}{}", fx.dom_a, fx.dom_b);
    let rep = fx
        .svc
        .audit_construct(&ConstructAuditQuery::new(&chimera_fasta))
        .expect("chimera audit");
    let ch = &rep.chains[0];
    let surf = ch
        .surface_audit
        .as_ref()
        .expect("composite surface_audit must be populated");
    assert_eq!(
        surf.projected_domains.len(),
        2,
        "composite 3D must project both DomainA and Pass-2 DomainB: {:?}",
        surf.projected_domains
    );
    assert_eq!(surf.projected_domains[0].template_accession, "1DMA_A");
    assert_eq!(surf.projected_domains[1].template_accession, "2CAH_A");
    assert!(
        rep.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "MULTIDOMAIN_COMPOSITE_3D_PROJECTION"
                && d.severity == ConstructDiagnosticSeverity::Info
        }),
        "expected MULTIDOMAIN_COMPOSITE_3D_PROJECTION diagnostic: {:?}",
        rep.all_diagnostics()
    );
    assert!(
        ch.cofactors
            .iter()
            .any(|c| c.provenance == CofactorProvenance::PdbHolo
                && c.label.eq_ignore_ascii_case("ZN")
                && c.verified_3d),
        "DomainB catalytic ZN holo cofactor must be discovered and merged: {:?}",
        ch.cofactors
    );
    assert_eq!(
        ch.domains.len(),
        2,
        "both Pfam domains must be resolved across Pass-1 + Pass-2 cover: {:?}",
        ch.domains
    );
    assert!(
        ch.inter_domain_linkers
            .iter()
            .any(|lnk| lnk.sequence.contains("GGGGS")),
        "inter-domain (GGGGS)3 linker must be detected between DomainA and DomainB: {:?}",
        ch.inter_domain_linkers
    );

    // 2. Covered monomer fast path: DomainA alone has 0 projected_domains (single-template path)
    let mono_fasta = format!(">monomer_domA\n{}", fx.dom_a);
    let mono_rep = fx
        .svc
        .audit_construct(&ConstructAuditQuery::new(&mono_fasta))
        .expect("monomer audit");
    assert!(
        mono_rep.chains[0]
            .surface_audit
            .as_ref()
            .is_some_and(|s| s.projected_domains.is_empty()),
        "covered monomer must stay on single-template path"
    );

    // 3. False-positive guard: DomainA + 60-aa unalignable `(GGGGS)12` low-complexity tail
    let tail_60 = "GGGGS".repeat(12);
    let tail_fasta = format!(">monomer_plus_60aa_tail\n{}{tail_60}", fx.dom_a);
    let tail_rep = fx
        .svc
        .audit_construct(&ConstructAuditQuery::new(&tail_fasta))
        .expect("monomer + tail audit");
    assert!(
        tail_rep.chains[0]
            .surface_audit
            .as_ref()
            .is_none_or(|s| s.projected_domains.is_empty()),
        "60-aa disordered GS tail must NOT trigger spurious Pass-2 domain or composite 3D: {:?}",
        tail_rep.chains[0].surface_audit
    );
    assert!(
        tail_rep.chains[0].domains.len() <= 1,
        "60-aa unalignable tail must produce <= 1 domain: {:?}",
        tail_rep.chains[0].domains
    );
}

struct AsymmetricDualTrackFixture {
    _tmp: tempfile::TempDir,
    svc: VaultService<LocalMmapStorage>,
    dom_a: String,
    dom_b: String,
    zn: CofactorCode,
    stu: CofactorCode,
}

fn build_asymmetric_p3d_chains(
    dom_a_res: &[Residue],
    dom_b_res: &[Residue],
    zn: CofactorCode,
    stu: CofactorCode,
) -> Vec<P3dChainInput> {
    let dom_a_155 = &dom_a_res[..155];
    let mut atoms_a_low = synthesize_compact_globular_backbone(dom_a_155);
    atoms_a_low[5] = place_atom_with_cb([25.0, 0.0, 0.0]);
    atoms_a_low[6] = place_atom_with_cb([27.0, 1.0, 0.0]);
    atoms_a_low[7] = place_atom_with_cb([26.0, -1.0, 1.0]);

    let dom_a_135 = &dom_a_res[..135];
    let mut atoms_a_hi = synthesize_compact_globular_backbone(dom_a_135);
    place_compact_3his_zn_pocket(&mut atoms_a_hi, 30, 50, 70);
    let atoms_a_afdb = synthesize_compact_globular_backbone(dom_a_res);

    let atoms_b_exp = synthesize_compact_globular_backbone(dom_b_res);
    let pi = std::f32::consts::PI;
    let ext_angles = vec![(-135.0 * pi / 180.0, 135.0 * pi / 180.0, pi); dom_b_res.len()];
    let atoms_b_ext = synthesize_ideal_backbone(dom_b_res, &ext_angles);

    vec![
        build_p3d_chain(SynthP3dChain {
            acc: "AF-P30001-F1",
            sec: Some("P30001"),
            residues: dom_a_res,
            span_start: 0,
            atoms: &atoms_a_afdb,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            quality_q: vec![90u8; dom_a_res.len()],
            bound_cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        }),
        build_p3d_chain(SynthP3dChain {
            acc: "3LOW_A",
            sec: Some("P30001"),
            residues: dom_a_155,
            span_start: 0,
            atoms: &atoms_a_low,
            source: StructureSource::WwPdb,
            resolution: Some(3.2),
            quality_q: vec![45u8; dom_a_155.len()],
            bound_cofactors: vec![stu],
            cofactor_contacts: vec![5, 6, 7],
        }),
        build_p3d_chain(SynthP3dChain {
            acc: "1HZN_A",
            sec: Some("P30001"),
            residues: dom_a_135,
            span_start: 0,
            atoms: &atoms_a_hi,
            source: StructureSource::WwPdb,
            resolution: Some(1.4),
            quality_q: vec![16u8; dom_a_135.len()],
            bound_cofactors: vec![zn],
            cofactor_contacts: vec![30, 50, 70],
        }),
        build_p3d_chain(SynthP3dChain {
            acc: "AF-P30002-F1",
            sec: Some("P30002"),
            residues: dom_b_res,
            span_start: 0,
            atoms: &atoms_b_ext,
            source: StructureSource::AfdbSwissProt,
            resolution: None,
            quality_q: vec![40u8; dom_b_res.len()],
            bound_cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        }),
        build_p3d_chain(SynthP3dChain {
            acc: "2FIB_A",
            sec: Some("P30002"),
            residues: dom_b_res,
            span_start: 0,
            atoms: &atoms_b_exp,
            source: StructureSource::WwPdb,
            resolution: Some(1.6),
            quality_q: vec![18u8; dom_b_res.len()],
            bound_cofactors: Vec::new(),
            cofactor_contacts: Vec::new(),
        }),
    ]
}

fn build_asymmetric_dual_track_fixture() -> AsymmetricDualTrackFixture {
    const SAFE_AA: &[u8] = b"ADEFGIKLMNPQRTVWY";
    let mut dom_a_chars: Vec<char> = synth_domain_seq(0xCAFE_1001, 160, SAFE_AA)
        .chars()
        .collect();
    dom_a_chars[30] = 'H';
    dom_a_chars[50] = 'H';
    dom_a_chars[70] = 'H';
    let dom_a: String = dom_a_chars.into_iter().collect();

    let mut dom_b_chars: Vec<char> = synth_domain_seq(0xDEAD_2002, 120, SAFE_AA)
        .chars()
        .collect();
    for pos in [20, 21, 22, 60, 61, 62] {
        dom_b_chars[pos] = 'K';
    }
    let dom_b: String = dom_b_chars.into_iter().collect();

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomA\nP30001_HUMAN/1-160 {dom_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DomB\nP30002_HUMAN/1-120 {dom_b}\n//\n"
    );
    let dom_a_res = parse_res(&dom_a);
    let dom_b_res = parse_res(&dom_b);
    let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
    let stu = CofactorCode::from_ascii_trimmed("STU").expect("STU");
    let p3d_chains = build_asymmetric_p3d_chains(&dom_a_res, &dom_b_res, zn, stu);

    let tmp = tempfile::tempdir().expect("tempdir");
    let svc = build_stockholm_service(tmp.path(), &sto, p3d_chains);
    AsymmetricDualTrackFixture {
        _tmp: tmp,
        svc,
        dom_a,
        dom_b,
        zn,
        stu,
    }
}

fn eval_composite_with_poisoned_spine(
    svc: &VaultService<LocalMmapStorage>,
    seq: &[Residue],
    cover: &[&TransitiveClusterHit],
    superseded_p3d: &Arc<pvault_query::service::discovery::PrecomputedCluster3d>,
    stu: CofactorCode,
) -> UnifiedDomain3dOutcome {
    let mut poisoned_mask = vec![false; seq.len()];
    poisoned_mask[5] = true;
    poisoned_mask[6] = true;
    poisoned_mask[7] = true;
    let spine = PrecomputedChainSpine {
        matched_motifs: Vec::new(),
        pre_resolved_3d: Some(Arc::clone(superseded_p3d)),
        core: PrecomputedChainSpineCore::empty_short_circuit(),
        quaternary_interface_mask: pvault_core::types::FrameMask::falses(seq.len()),
        interchain_3d_mask: pvault_core::types::FrameMask::falses(0),
        interchain_disulfide_mask: pvault_core::types::FrameMask::falses(seq.len()),
        cofactor_pocket_mask: pvault_core::types::FrameMask::from_vec(poisoned_mask),
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        vetted_primary_atom_contacts:
            crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf::empty(),
        direct_primary_verified_cofactors: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        verified_3d_cofactors: vec![stu],
        verified_3d_cofactor_spans: Vec::new(),
        has_shared_3d_co_complex: false,
    };
    let construct_slice = PolypeptideSlice::full_length(seq);
    let crop = compute_soluble_core_crop(construct_slice);
    let cargo_cleavage_profile =
        pvault_core::biophysics::evaluate_cleavage_and_mature_profile_with_options(
            construct_slice,
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
    let topos = crate::chain_eval::compute_domain_cover_topologies(cover, seq.len());
    let segments: Vec<crate::chain_eval::DomainCoverSegment<'_>> = cover
        .iter()
        .zip(topos)
        .enumerate()
        .map(
            |(idx, (&hit, (topology, residue_map)))| crate::chain_eval::DomainCoverSegment {
                hit,
                topology,
                residue_map,
                is_primary: idx == 0,
                label: format!("dom_{idx}"),
            },
        )
        .collect();
    let audit_svc = crate::AuditSvc(svc);
    let stage2 = crate::chain_eval::ChainHomologyStage2::default();
    let admitted = audit_svc
        .try_admit_composite_3d_domains(
            seq,
            &segments,
            &spine,
            &stage2,
            crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
                false,
            ),
        )
        .expect("admitted composite 3D domains");
    let resolved_3d_mask = crate::structural_model::ChainStructuralModel::compute_resolved_3d_mask(
        &admitted,
        seq.len(),
    );
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    audit_svc.evaluate_chain_domains_surface_and_rescue(
        admitted,
        &UnifiedDomain3dEvalInput {
            construct_slice,
            intent: ConstructCompartmentIntent::Cytosolic,
            include_rescue: true,
            vault_name: None,
            rescue_caps: (8, 4),
            spine: &spine,
            cargo_cleavage_profile: &cargo_cleavage_profile,
            cleavage_opts: CleavageEvalOptions::default(),
            active_crop: &crop,
            has_signal_peptide: false,
            antibody_ig_v: false,
            topology_class: crate::chain_eval::ChainTopologyClass::Globular,
            labeled_domains: &[],
            resolved_3d_mask,
            single_track_fold_authority: None,
        },
        &mut mpnn_cache,
    )
}

#[test]
fn wave2a_composite_3d_domain_frame_dual_track_and_permutation_invariance() {
    let fx = build_asymmetric_dual_track_fixture();
    let linker = "GGGGSGGGGSGGGGS";
    let ab_res = parse_res(&format!("{}{linker}{}", fx.dom_a, fx.dom_b));
    let ba_res = parse_res(&format!("{}{linker}{}", fx.dom_b, fx.dom_a));
    assert_eq!(ab_res.len(), 295);
    assert_eq!(ba_res.len(), 295);

    let superseded_p3d = Arc::new(
        fx.svc
            .load_canonical_p3d_chain_as_precomputed("3LOW_A")
            .expect("3LOW_A"),
    );

    let hit_a_ab = make_hit(0, 1, 160, 800, 310.0);
    let hit_b_ab = make_hit(1, 176, 295, 600, 240.0);
    let out_ab = eval_composite_with_poisoned_spine(
        &fx.svc,
        &ab_res,
        &[&hit_a_ab, &hit_b_ab],
        &superseded_p3d,
        fx.stu,
    );

    let hit_b_ba = make_hit(1, 1, 120, 600, 240.0);
    let hit_a_ba = make_hit(0, 136, 295, 800, 310.0);
    let out_ba = eval_composite_with_poisoned_spine(
        &fx.svc,
        &ba_res,
        &[&hit_b_ba, &hit_a_ba],
        &superseded_p3d,
        fx.stu,
    );

    // 1. Exact permutation invariance of selected domain templates: DomainA promotes 1.4 A `1HZN_A`
    // (NOT 3.2 A `3LOW_A`) and DomainB promotes `2FIB_A` in BOTH orientations!
    let sa_ab = out_ab
        .structural_model
        .surface_audit
        .as_ref()
        .expect("ab surface audit");
    let sa_ba = out_ba
        .structural_model
        .surface_audit
        .as_ref()
        .expect("ba surface audit");
    assert_eq!(sa_ab.projected_domains.len(), 2);
    assert_eq!(sa_ab.projected_domains[0].template_accession, "1HZN_A");
    assert_eq!(sa_ab.projected_domains[1].template_accession, "2FIB_A");
    assert_eq!(sa_ba.projected_domains.len(), 2);
    assert_eq!(sa_ba.projected_domains[0].template_accession, "2FIB_A");
    assert_eq!(sa_ba.projected_domains[1].template_accession, "1HZN_A");

    // 2. Zero superseded spine leakage (`STU` absent, `ZN` present & canonically identical across
    // orientations; poisoned pocket positions 5..=7 cleared in both orientations).
    assert_eq!(out_ab.structural_model.verified_3d_cofactors, vec![fx.zn]);
    assert_eq!(out_ba.structural_model.verified_3d_cofactors, vec![fx.zn]);
    assert!(
        !out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[5]
            && !out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[6]
            && !out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[7]
    );
    assert!(
        !out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[5]
            && !out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[6]
            && !out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[7]
    );
    assert!(
        out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[30]
            && out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[50]
            && out_ab.structural_model.cofactor_pocket_mask.as_bool_slice()[70],
        "A-linker-B ZN pocket must map to DomainA 30/50/70"
    );
    assert!(
        out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[135 + 30]
            && out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[135 + 50]
            && out_ba.structural_model.cofactor_pocket_mask.as_bool_slice()[135 + 70],
        "B-linker-A ZN pocket must shift exactly by +135 to 165/185/205"
    );

    // 3. DomainB's parallel AFDB `NonGlobularExtended` fold authority suppresses SERp proposals
    // inside DomainB's span even when DomainB is window k == 0 (< 50% of chimera) in B-linker-A!
    let patches = out_ba.serp_outcome.proposals();
    assert!(
        patches.iter().all(|p| p.span.start_1based() > 120),
        "DomainB (1..=120) carries AFDB NonGlobularExtended authority and must emit 0 SERp patches: {patches:?}"
    );
}
