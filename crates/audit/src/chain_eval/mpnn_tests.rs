use super::*;
use pvault_3d::compute_spatial_conservation_and_hse;
use pvault_3d::mpnn::{
    MPNN_VOCAB_SIZE, MpnnConfig, canonical_tensor_lengths_for_kind, serialize_mpnn_weights,
};

fn build_buried_core_atom_mask(p3d: &PrecomputedCluster3d) -> Vec<bool> {
    let atoms0 = &p3d.atoms0;
    let active_res = p3d.active_3d_residues();
    if atoms0.is_empty() || active_res.len() != atoms0.len() {
        return Vec::new();
    }
    let dssp = p3d.dssp();
    let (hotspots, _) = compute_spatial_conservation_and_hse(atoms0, None);
    let quality = p3d.quality_track();
    let exp_z = quality.exp_bfactor_z_scores(atoms0.len());
    (0..atoms0.len())
        .map(|a_idx| {
            dssp.is_core(a_idx)
                && quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
                && hotspots
                    .get(a_idx)
                    .is_some_and(|h| h.hse_up > SURFACE_LIABILITY_HSE_UP_MAX)
        })
        .collect()
}
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_core::types::{CanonicalSpan0, P3dChainId, SequenceTermini, StructureSource};
use pvault_query::service::{PROTEIN_MPNN_WEIGHTS_FILENAME, SOLUBLE_MPNN_WEIGHTS_FILENAME};
use pvault_storage::p3d::{EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D};
use std::f32::consts::PI;

fn parse_seq(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn write_tiny_deterministic_pvmpnn(path: &std::path::Path, kind: MpnnModelKind, seed: u64) {
    let cfg = MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 2,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    let lens = canonical_tensor_lengths_for_kind(cfg, kind);
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15;
    let owned: Vec<Vec<f32>> = lens
        .iter()
        .map(|&n| {
            (0..n)
                .map(|_| {
                    st = mix_splitmix64(st.wrapping_add(1));
                    let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
                    (u - 0.5) * 0.2
                })
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
    let buf = serialize_mpnn_weights(cfg, kind, &refs, "MIT License (test)").expect("serialize");
    std::fs::write(path, buf.as_bytes()).expect("write pvmpnn");
}

fn load_tiny_models(dir: &std::path::Path) -> MpnnModelSet {
    use pvault_query::service::{
        MEMBRANE_MPNN_WEIGHTS_FILENAME, PROTEIN_MPNN_002_WEIGHTS_FILENAME,
    };
    write_tiny_deterministic_pvmpnn(
        &dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
        11,
    );
    write_tiny_deterministic_pvmpnn(
        &dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
        73,
    );
    write_tiny_deterministic_pvmpnn(
        &dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::SolubleMpnn,
        29,
    );
    write_tiny_deterministic_pvmpnn(
        &dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::MembraneMpnn,
        91,
    );
    MpnnModelSet::discover_from_dir_strict(dir).expect("discover 4-model bundle")
}

fn translate_atom(a: BackboneResidueAtoms, shift: [f32; 3]) -> BackboneResidueAtoms {
    let add = |p: [f32; 3]| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
    BackboneResidueAtoms {
        n: add(a.n),
        ca: add(a.ca),
        c: add(a.c),
        o: add(a.o),
        cb: add(a.cb),
    }
}

fn make_p3d_from_atoms(
    seq: &[Residue],
    atoms: Vec<BackboneResidueAtoms>,
    gap_runs: Vec<PolymerGapRun>,
    source: StructureSource,
    quality_q: Vec<u8>,
) -> PrecomputedCluster3d {
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).unwrap_or_else(|_| {
        let deg = PI / 180.0;
        let ideal =
            synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()]);
        AnchoredTorsionFrame::from_cartesian(seq, &ideal, None).expect("fallback frame")
    });
    frame0.gap_runs = gap_runs;
    frame0.quality_q = quality_q;
    PrecomputedCluster3d::new(
        seq.to_vec(),
        ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(source),
            license: None,
            chain_residues: seq.to_vec(),
            ensemble: StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")),
            full_chain_len: u16::try_from(seq.len()).ok(),
            termini: SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(90),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("TEST_P3D".to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms,
    )
}

fn make_helix_atoms(seq: &[Residue]) -> Vec<BackboneResidueAtoms> {
    let deg = PI / 180.0;
    synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()])
}

fn assert_tied_ddg_bitwise_eq(a: &MpnnTiedDdgOutput, b: &MpnnTiedDdgOutput) {
    assert_eq!(a.wt_tokens, b.wt_tokens);
    assert_eq!(a.log_probs.len(), b.log_probs.len());
    assert_eq!(a.ddg_log_odds.len(), b.ddg_log_odds.len());
    for (i, (la, lb)) in a.log_probs.iter().zip(&b.log_probs).enumerate() {
        for c in 0..MPNN_VOCAB_SIZE {
            assert_eq!(
                la[c].to_bits(),
                lb[c].to_bits(),
                "log_probs bitwise mismatch at pos={i} tok={c}: {} vs {}",
                la[c],
                lb[c]
            );
        }
    }
    for (i, (da, db)) in a.ddg_log_odds.iter().zip(&b.ddg_log_odds).enumerate() {
        for c in 0..20 {
            assert_eq!(
                da[c].to_bits(),
                db[c].to_bits(),
                "ddg_log_odds bitwise mismatch at pos={i} aa={c}: {} vs {}",
                da[c],
                db[c]
            );
        }
    }
}

#[test]
fn backbone_identity_hits_across_distinct_wrappers_and_reuses_encoded_for_new_seq() {
    let tmp = tempfile::tempdir().expect("tmp");
    let models = load_tiny_models(tmp.path());
    let weights = models.protein_mpnn().expect("protein");

    let seq1 = parse_seq("MKTAYIAKQRQISFVK");
    let mut seq2 = seq1.clone();
    seq2[4] = Residue::W;
    let atoms = make_helix_atoms(&seq1);

    let p3d_a = make_p3d_from_atoms(
        &seq1,
        atoms.clone(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq1.len()],
    );
    let p3d_b = make_p3d_from_atoms(
        &seq1,
        atoms,
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq1.len()],
    );
    assert_ne!(std::ptr::from_ref(&p3d_a), std::ptr::from_ref(&p3d_b));

    let mut cache = ChainMpnnCache::default();
    let out_a = cache
        .get_or_eval_tied_ddg(weights, &p3d_a, &seq1)
        .expect("first eval");
    let enc_ptr = Arc::clone(&cache.protein.entries[0].encoded);

    let out_b = cache
        .get_or_eval_tied_ddg(weights, &p3d_b, &seq1)
        .expect("second wrapper hit");
    assert!(
        Arc::ptr_eq(&out_a, &out_b),
        "distinct wrappers with identical backbone must hit cached Arc<MpnnTiedDdgOutput>"
    );
    assert_eq!(cache.protein.entries.len(), 1);

    let out_seq2 = cache
        .get_or_eval_tied_ddg(weights, &p3d_b, &seq2)
        .expect("same backbone new seq");
    assert!(
        Arc::ptr_eq(&enc_ptr, &cache.protein.entries[0].encoded),
        "same backbone + new conditioning sequence must reuse encoded Arc"
    );
    assert_eq!(cache.protein.entries.len(), 1);
    assert_eq!(cache.protein.entries[0].ddg_by_seq.len(), 2);

    let mut cold_cache = ChainMpnnCache::default();
    let cold_seq2 = cold_cache
        .get_or_eval_tied_ddg(weights, &p3d_b, &seq2)
        .expect("cold eval");
    assert_tied_ddg_bitwise_eq(&out_seq2, &cold_seq2);
}

#[test]
fn pre_lookup_validation_fails_closed_on_oob_gap_or_nan_even_when_warm() {
    let tmp = tempfile::tempdir().expect("tmp");
    let models = load_tiny_models(tmp.path());
    let weights = models.protein_mpnn().expect("protein");

    let seq = parse_seq("MKTAYIAKQRQISFVK");
    let atoms = make_helix_atoms(&seq);
    let valid_p3d = make_p3d_from_atoms(
        &seq,
        atoms.clone(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );
    let mut cache = ChainMpnnCache::default();
    assert!(
        cache
            .get_or_eval_tied_ddg(weights, &valid_p3d, &seq)
            .is_some()
    );

    let oob_zero_p3d = make_p3d_from_atoms(
        &seq,
        atoms.clone(),
        vec![PolymerGapRun::new(0, 2)],
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );
    assert!(
        cache
            .get_or_eval_tied_ddg(weights, &oob_zero_p3d, &seq)
            .is_none(),
        "atom_idx == 0 must fail closed even when clean backbone is warm"
    );

    let oob_end_p3d = make_p3d_from_atoms(
        &seq,
        atoms.clone(),
        vec![PolymerGapRun::new(
            u16::try_from(seq.len()).expect("u16"),
            1,
        )],
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );
    assert!(
        cache
            .get_or_eval_tied_ddg(weights, &oob_end_p3d, &seq)
            .is_none(),
        "atom_idx >= len must fail closed even when clean backbone is warm"
    );

    let mut nan_atoms = atoms;
    nan_atoms[3].ca[1] = f32::NAN;
    let nan_p3d = make_p3d_from_atoms(
        &seq,
        nan_atoms,
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );
    assert!(
        cache
            .get_or_eval_tied_ddg(weights, &nan_p3d, &seq)
            .is_none(),
        "non-finite coordinates must fail closed before cache lookup"
    );
}

#[test]
fn reliability_and_indel_geom_keys_isolate_cb_quality_and_active_residues() {
    let seq_a = parse_seq("AAAAAAAAAAAAAAAAAAAA");
    let mut seq_pro = seq_a.clone();
    seq_pro[8] = Residue::P;
    seq_pro[9] = Residue::P;
    let atoms_a = make_helix_atoms(&seq_a);
    let mut atoms_cb_flipped = atoms_a.clone();
    for a in &mut atoms_cb_flipped {
        a.cb = [
            2.0 * a.ca[0] - a.cb[0],
            2.0 * a.ca[1] - a.cb[1],
            2.0 * a.ca[2] - a.cb[2],
        ];
    }

    let p3d_base = make_p3d_from_atoms(
        &seq_a,
        atoms_a.clone(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![95; seq_a.len()],
    );
    let p3d_pro = make_p3d_from_atoms(
        &seq_pro,
        atoms_a.clone(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![95; seq_a.len()],
    );
    let p3d_cb = make_p3d_from_atoms(
        &seq_a,
        atoms_cb_flipped,
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![95; seq_a.len()],
    );
    let p3d_low_q = make_p3d_from_atoms(
        &seq_a,
        atoms_a.clone(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![40; seq_a.len()],
    );
    let p3d_exp = make_p3d_from_atoms(
        &seq_a,
        atoms_a,
        Vec::new(),
        StructureSource::WwPdb,
        vec![40; seq_a.len()],
    );

    assert_ne!(
        IndelGeomCacheKey::from_p3d(&p3d_base),
        IndelGeomCacheKey::from_p3d(&p3d_pro)
    );
    assert_ne!(
        AtomReliabilityCacheKey::from_p3d(&p3d_base, false),
        AtomReliabilityCacheKey::from_p3d(&p3d_cb, false)
    );
    assert_ne!(
        AtomReliabilityCacheKey::from_p3d(&p3d_base, false),
        AtomReliabilityCacheKey::from_p3d(&p3d_low_q, false)
    );
    assert_ne!(
        AtomReliabilityCacheKey::from_p3d(&p3d_low_q, false),
        AtomReliabilityCacheKey::from_p3d(&p3d_exp, false)
    );

    let mut cache = ChainMpnnCache::default();
    let rel_base = cache.base_atom_reliability(&p3d_base).to_vec();
    let rel_low_q = cache.base_atom_reliability(&p3d_low_q).to_vec();
    assert_ne!(
        rel_base[10].confidence, rel_low_q[10].confidence,
        "quality_track change must invalidate base_atom_reliability"
    );
}

#[test]
fn isolated_crops_match_cold_cache_bitwise_and_respect_subtree_alignment() {
    let tmp = tempfile::tempdir().expect("tmp");
    let models = load_tiny_models(tmp.path());
    let weights = models.protein_mpnn().expect("protein");

    // Build 3 spatially isolated segments (> 100 Å apart):
    // [0..3] N-tail at x = -200, [3..11] core (len=8) at origin, [11..16] C-tail at x = +200.
    let n_seq = parse_seq("AAA");
    let core_seq = parse_seq("MKTAYIAK");
    let c_seq = parse_seq("GGGGG");
    let mut full_seq = Vec::new();
    full_seq.extend_from_slice(&n_seq);
    full_seq.extend_from_slice(&core_seq);
    full_seq.extend_from_slice(&c_seq);

    let n_atoms: Vec<_> = make_helix_atoms(&n_seq)
        .into_iter()
        .map(|a| translate_atom(a, [-200.0, 0.0, 0.0]))
        .collect();
    let core_atoms = make_helix_atoms(&core_seq);
    let c_atoms: Vec<_> = make_helix_atoms(&c_seq)
        .into_iter()
        .map(|a| translate_atom(a, [200.0, 0.0, 0.0]))
        .collect();

    // Case A: Subtree-aligned C-terminal crop (`s == 0`, core at 0..8, excised tail at 8..13).
    let mut c_crop_full_seq = core_seq.clone();
    c_crop_full_seq.extend_from_slice(&c_seq);
    let mut c_crop_full_atoms = core_atoms.clone();
    c_crop_full_atoms.extend_from_slice(&c_atoms);
    let p3d_full_c = make_p3d_from_atoms(
        &c_crop_full_seq,
        c_crop_full_atoms,
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; c_crop_full_seq.len()],
    );
    let p3d_core = make_p3d_from_atoms(
        &core_seq,
        core_atoms.clone(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; core_seq.len()],
    );

    let mut warm_c = ChainMpnnCache::default();
    assert!(
        warm_c
            .get_or_eval_tied_ddg(weights, &p3d_full_c, &c_crop_full_seq)
            .is_some()
    );
    assert_eq!(warm_c.protein.entries.len(), 1);
    let warm_c_core = warm_c
        .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
        .expect("DirectTiedDdgSlice");
    assert_eq!(
        warm_c.protein.entries.len(),
        1,
        "DirectTiedDdgSlice must NOT allocate a second cached encoded backbone"
    );
    let mut cold = ChainMpnnCache::default();
    let cold_core = cold
        .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
        .expect("cold core");
    assert_tied_ddg_bitwise_eq(&warm_c_core, &cold_core);

    // Case B: Unaligned N+C crop (`s = 3`, core at 3..11; `3 & 7 != 0`) -> SlicedEncodedBackbone.
    let mut full_atoms = n_atoms;
    full_atoms.extend_from_slice(&core_atoms);
    full_atoms.extend_from_slice(&c_atoms);
    let p3d_full_nc = make_p3d_from_atoms(
        &full_seq,
        full_atoms,
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; full_seq.len()],
    );
    let mut warm_nc = ChainMpnnCache::default();
    assert!(
        warm_nc
            .get_or_eval_tied_ddg(weights, &p3d_full_nc, &full_seq)
            .is_some()
    );
    let warm_nc_core = warm_nc
        .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
        .expect("SlicedEncodedBackbone");
    assert_eq!(
        warm_nc.protein.entries.len(),
        2,
        "unaligned isolated crop caches sliced encoded entry for O(1) subsequent hits"
    );
    assert_tied_ddg_bitwise_eq(&warm_nc_core, &cold_core);

    let warm_nc_core_repeat = warm_nc
        .get_or_eval_tied_ddg(weights, &p3d_core, &core_seq)
        .expect("exact hit on cached sliced entry");
    assert!(Arc::ptr_eq(&warm_nc_core, &warm_nc_core_repeat));
}

#[test]
fn crop_isolation_rejects_covalent_cb_only_and_non_finite_contacts() {
    let seq = parse_seq("MKTAYIAKQRQISFVK");
    let atoms = make_helix_atoms(&seq);
    // Contiguous helix cut has covalent d(Ca, Ca) ~= 3.8 Å <= 15.0 Å -> must reject.
    assert!(!is_cropped_slice_3d_isolated(&atoms, 0, 8));

    // Construct a 2-residue pair where d(Ca, Ca) = 16.0 Å (> 15.0 Å) but their Dauparas
    // virtual C_beta vectors point toward each other so d(Cb_virt, Cb_virt) <= 15.0 Å!
    let base_atom = atoms[0];
    let base_cb = dauparas_virtual_cb(&base_atom);
    let dir = [
        base_cb[0] - base_atom.ca[0],
        base_cb[1] - base_atom.ca[1],
        base_cb[2] - base_atom.ca[2],
    ];
    let dir_norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let u = [dir[0] / dir_norm, dir[1] / dir_norm, dir[2] / dir_norm];
    // Reflect `base_atom` through the midpoint M = ca + 8.0 * u so the mirror residue's
    // virtual C_beta points back toward `base_atom` (wait: reflection flips handedness of
    // cross(b, c), so rotate 180 deg around an axis perpendicular to u instead!).
    let perp = if u[0].abs() < 0.9 {
        let p = [0.0, -u[2], u[1]];
        let n = (p[1] * p[1] + p[2] * p[2]).sqrt();
        [0.0, p[1] / n, p[2] / n]
    } else {
        let p = [-u[2], 0.0, u[0]];
        let n = (p[0] * p[0] + p[2] * p[2]).sqrt();
        [p[0] / n, 0.0, p[2] / n]
    };
    let rot180_around_perp = |p: [f32; 3]| -> [f32; 3] {
        let rel = [
            p[0] - base_atom.ca[0],
            p[1] - base_atom.ca[1],
            p[2] - base_atom.ca[2],
        ];
        let dot = rel[0] * perp[0] + rel[1] * perp[1] + rel[2] * perp[2];
        // R_180(v) = 2*(v.a)*a - v, then shift by 16.0 * u.
        [
            base_atom.ca[0] + (2.0 * dot * perp[0] - rel[0]) + 16.0 * u[0],
            base_atom.ca[1] + (2.0 * dot * perp[1] - rel[1]) + 16.0 * u[1],
            base_atom.ca[2] + (2.0 * dot * perp[2] - rel[2]) + 16.0 * u[2],
        ]
    };
    let facing_atom = BackboneResidueAtoms {
        n: rot180_around_perp(base_atom.n),
        ca: rot180_around_perp(base_atom.ca),
        c: rot180_around_perp(base_atom.c),
        o: rot180_around_perp(base_atom.o),
        cb: rot180_around_perp(base_atom.cb),
    };
    let ca_d = dist_sq(base_atom.ca, facing_atom.ca).sqrt();
    let cb_d = dist_sq(
        dauparas_virtual_cb(&base_atom),
        dauparas_virtual_cb(&facing_atom),
    )
    .sqrt();
    assert!(ca_d > 15.5, "expected d(Ca, Ca) > 15.5 Å, got {ca_d}");
    assert!(
        cb_d < 14.5,
        "expected d(Cb_virt, Cb_virt) < 14.5 Å, got {cb_d}"
    );
    assert!(
        !is_cropped_slice_3d_isolated(&[base_atom, facing_atom], 0, 1),
        "dual-AABB guard must reject d(Cb_virt, Cb_virt) <= 15.0 Å even when d(Ca, Ca) > 15.0 Å"
    );

    // Huge finite coordinates that overflow `cross(b, c)` in `dauparas_virtual_cb` -> fail closed.
    let huge_atom = BackboneResidueAtoms {
        n: [1.0e20, 0.0, 0.0],
        ca: [0.0, 0.0, 0.0],
        c: [0.0, 1.0e20, 0.0],
        o: [0.0, 1.0e20, 1.0],
        cb: [0.0, 0.0, 0.0],
    };
    let far_normal = translate_atom(base_atom, [500.0, 0.0, 0.0]);
    assert!(
        !is_cropped_slice_3d_isolated(&[huge_atom, far_normal], 0, 1),
        "overflowed core virtual Cb must fail closed"
    );
    assert!(
        !is_cropped_slice_3d_isolated(&[far_normal, huge_atom], 0, 1),
        "overflowed excised virtual Cb must fail closed"
    );
}

#[test]
fn combined_he_budget_and_pre_allocation_eviction_preserve_protected_source() {
    let tmp = tempfile::tempdir().expect("tmp");
    let models = load_tiny_models(tmp.path());
    let p_weights = models.protein_mpnn().expect("protein");
    let s_weights = models.soluble_mpnn().expect("soluble");

    let seq_a = parse_seq("MKTAYIAKQRQI");
    let seq_b = parse_seq("ACDEFGHIKLMN");
    let seq_c = parse_seq("PQRSTVWYACDE");
    let p3d_a = make_p3d_from_atoms(
        &seq_a,
        make_helix_atoms(&seq_a),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq_a.len()],
    );
    let p3d_b = make_p3d_from_atoms(
        &seq_b,
        make_helix_atoms(&seq_b)
            .into_iter()
            .map(|a| translate_atom(a, [50.0, 0.0, 0.0]))
            .collect(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq_b.len()],
    );
    let p3d_c = make_p3d_from_atoms(
        &seq_c,
        make_helix_atoms(&seq_c)
            .into_iter()
            .map(|a| translate_atom(a, [100.0, 0.0, 0.0]))
            .collect(),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq_c.len()],
    );

    let mut cache = ChainMpnnCache::default();
    assert!(
        cache
            .get_or_eval_tied_ddg(p_weights, &p3d_a, &seq_a)
            .is_some()
    );
    assert!(
        cache
            .get_or_eval_tied_ddg(p_weights, &p3d_b, &seq_b)
            .is_some()
    );
    assert!(
        cache
            .get_or_eval_tied_ddg(s_weights, &p3d_a, &seq_a)
            .is_some()
    );
    assert_eq!(cache.protein.entries.len(), MAX_CACHED_BACKBONE_SLOTS);
    assert_eq!(cache.soluble.entries.len(), 1);

    // Inserting a 3rd distinct backbone into `protein` pre-evicts oldest (`seq_a`) so len stays <= 2.
    assert!(
        cache
            .get_or_eval_tied_ddg(p_weights, &p3d_c, &seq_c)
            .is_some()
    );
    assert_eq!(cache.protein.entries.len(), MAX_CACHED_BACKBONE_SLOTS);
    assert!(cache.combined_he_floats() <= MAX_COMBINED_CACHED_HE_FLOATS);

    // Requesting an incoming allocation that fills the combined budget while protecting index 1
    // in `protein` MUST evict index 0 (shifting protected 1 -> 0) and sibling `soluble[0]`.
    let protected_enc = Arc::clone(&cache.protein.entries[1].encoded);
    let prot_he = protected_enc.h_e().len();
    let incoming_budget_test = MAX_COMBINED_CACHED_HE_FLOATS - prot_he;
    let updated_idx = cache
        .evict_before_backbone_alloc_slot(
            MpnnCacheSlot::from_model_kind(MpnnModelKind::ProteinMpnn),
            incoming_budget_test,
            Some(1),
        )
        .expect("protected index preserved");
    assert_eq!(updated_idx, 0);
    assert_eq!(cache.protein.entries.len(), 1);
    assert_eq!(cache.soluble.entries.len(), 0);
    assert!(Arc::ptr_eq(
        &protected_enc,
        &cache.protein.entries[updated_idx].encoded
    ));
    assert!(cache.combined_he_floats() + incoming_budget_test <= MAX_COMBINED_CACHED_HE_FLOATS);
}

#[test]
fn multinoise_two_checkpoint_cache_cold_vs_warm_and_three_slot_budget() {
    use pvault_query::service::{
        MEMBRANE_MPNN_WEIGHTS_FILENAME, PROTEIN_MPNN_002_WEIGHTS_FILENAME,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
        11,
    );
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
        73,
    );
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::SolubleMpnn,
        29,
    );
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::MembraneMpnn,
        91,
    );
    let models = MpnnModelSet::discover_from_dir_strict(tmp.path()).expect("4-model set");
    assert_eq!(models.protein_mpnn_checkpoint_count(), 2);

    let seq_a = parse_seq("ACDEFGHIKLMNPQRSTVWY");
    let mut seq_b = seq_a.clone();
    seq_b[4] = Residue::W;
    let p3d = make_p3d_from_atoms(
        &seq_a,
        make_helix_atoms(&seq_a),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq_a.len()],
    );

    let mut warm = ChainMpnnCache::default();
    let warm_a = warm
        .eval_protein_mpnn(Some(&models), &p3d, &seq_a, None)
        .expect("warm a");
    assert_eq!(
        warm_a.provenance,
        MpnnConditioningProvenance::MONOMERIC_AQUEOUS
    );
    assert_eq!(warm.protein.entries.len(), 1);
    assert_eq!(warm.protein_002.entries.len(), 1);

    // Second conditioning sequence reuses both encoded backbones without re-encoding.
    let enc_020_ptr = Arc::clone(&warm.protein.entries[0].encoded);
    let enc_002_ptr = Arc::clone(&warm.protein_002.entries[0].encoded);
    let warm_b = warm
        .eval_protein_mpnn(Some(&models), &p3d, &seq_b, None)
        .expect("warm b");
    assert!(Arc::ptr_eq(&enc_020_ptr, &warm.protein.entries[0].encoded));
    assert!(Arc::ptr_eq(
        &enc_002_ptr,
        &warm.protein_002.entries[0].encoded
    ));

    // Exact 0.0 ULP parity against a brand-new cold cache on seq_b.
    let mut cold = ChainMpnnCache::default();
    let cold_b = cold
        .eval_protein_mpnn(Some(&models), &p3d, &seq_b, None)
        .expect("cold b");
    for i in 0..seq_b.len() {
        for a in 0..20 {
            assert_eq!(
                warm_b.ddg.ddg_log_odds[i][a].to_bits(),
                cold_b.ddg.ddg_log_odds[i][a].to_bits()
            );
        }
    }
    // Verify 2-checkpoint output differs from 1-checkpoint v_48_020 alone.
    let single_a = warm
        .get_or_eval_tied_ddg(models.protein_mpnn().expect("w020"), &p3d, &seq_a)
        .expect("single");
    assert!(
        warm_a
            .ddg
            .ddg_log_odds
            .iter()
            .zip(&single_a.ddg_log_odds)
            .any(|(r1, r2)| (r1[0] - r2[0]).abs() > 1e-6)
    );
}

#[test]
fn atom_reliability_cache_key_distinguishes_p3d_chain_id() {
    let seq = parse_seq("ACDEFGHIKLMNPQRSTVWY");
    let atoms = make_helix_atoms(&seq);
    let mut p3d_1 = make_p3d_from_atoms(
        &seq,
        atoms.clone(),
        Vec::new(),
        StructureSource::WwPdb,
        vec![36; seq.len()],
    );
    let mut p3d_2 = make_p3d_from_atoms(
        &seq,
        atoms,
        Vec::new(),
        StructureSource::WwPdb,
        vec![36; seq.len()],
    );
    p3d_1.resolved_3d.source = EnsembleResolutionSource::LinkedStructureVault {
        chain_id: P3dChainId::new(10).expect("cid 10"),
    };
    p3d_2.resolved_3d.source = EnsembleResolutionSource::LinkedStructureVault {
        chain_id: P3dChainId::new(11).expect("cid 11"),
    };

    assert_eq!(
        AtomReliabilityCacheKey::from_p3d(&p3d_1, false),
        AtomReliabilityCacheKey::from_p3d(&p3d_2, false)
    );
    assert_ne!(
        AtomReliabilityCacheKey::from_p3d(&p3d_1, true),
        AtomReliabilityCacheKey::from_p3d(&p3d_2, true)
    );
}

#[test]
fn membrane_mpnn_cache_label_isolation_four_slot_budget_and_routing() {
    use pvault_query::service::MEMBRANE_MPNN_WEIGHTS_FILENAME;

    let tmp = tempfile::tempdir().expect("tempdir");
    let mem_path = tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME);
    write_tiny_deterministic_pvmpnn(&mem_path, MpnnModelKind::MembraneMpnn, 91);
    let mem_w = MappedMpnnWeights::open_path(&mem_path, Some(MpnnModelKind::MembraneMpnn))
        .expect("open mem");
    let mem_only = MpnnModelSet::with_multi_noise(None, None, None, Some(mem_w)).expect("mem-only");

    let seq = parse_seq("ACDEFGHIKLMNPQRSTVWY");
    let p3d = make_p3d_from_atoms(
        &seq,
        make_helix_atoms(&seq),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );
    let labels_a = vec![MembraneResidueLabel::Buried; seq.len()];
    let mut labels_b = vec![MembraneResidueLabel::Soluble; seq.len()];
    labels_b[10] = MembraneResidueLabel::Buried;

    let mut cache = ChainMpnnCache::default();
    // Standalone membrane_mpnn-only abstains on soluble (None labels) and routes TM labels.
    assert!(
        cache
            .eval_protein_mpnn(Some(&mem_only), &p3d, &seq, None)
            .is_none()
    );
    let eval_a = cache
        .eval_protein_mpnn(Some(&mem_only), &p3d, &seq, Some(&labels_a))
        .expect("mem eval a");
    assert_eq!(
        eval_a.provenance.membrane_prior,
        MpnnMembranePriorMode::MembraneConditioned
    );
    assert_eq!(cache.membrane.entries.len(), 1);

    // Identical backbone with different membrane_labels MUST NOT poison/hit labels_a cache.
    let enc_a_ptr = Arc::clone(&cache.membrane.entries[0].encoded);
    let eval_b = cache
        .eval_protein_mpnn(Some(&mem_only), &p3d, &seq, Some(&labels_b))
        .expect("mem eval b");
    assert_eq!(cache.membrane.entries.len(), 2);
    assert!(!Arc::ptr_eq(&enc_a_ptr, &cache.membrane.entries[1].encoded));
    assert!(
        eval_a
            .ddg
            .ddg_log_odds
            .iter()
            .zip(&eval_b.ddg.ddg_log_odds)
            .any(|(ra, rb)| (ra[0] - rb[0]).abs() > 1e-6)
    );

    // Unified 4-slot budget eviction: evicting for Protein020 evicts sibling Membrane entries.
    let budget_fill = MAX_COMBINED_CACHED_HE_FLOATS;
    cache.evict_before_backbone_alloc_slot(
        MpnnCacheSlot::from_model_kind(MpnnModelKind::ProteinMpnn),
        budget_fill,
        None,
    );
    assert_eq!(cache.membrane.entries.len(), 0);
    assert_eq!(cache.combined_he_floats(), 0);
}

#[test]
fn prepare_shared_membrane_features_uses_labeled_membrane_identity() {
    use pvault_query::service::{
        MEMBRANE_MPNN_WEIGHTS_FILENAME, PROTEIN_MPNN_002_WEIGHTS_FILENAME,
        PROTEIN_MPNN_WEIGHTS_FILENAME,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
        11,
    );
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
        22,
    );
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::SolubleMpnn,
        29,
    );
    write_tiny_deterministic_pvmpnn(
        &tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::MembraneMpnn,
        33,
    );
    let set = MpnnModelSet::discover_from_dir_strict(tmp.path()).expect("4-model set");
    let w_mem = set.membrane_mpnn().expect("membrane");
    let w020 = set.protein_mpnn().expect("protein020");

    let seq = parse_seq("ACDEFGHIKLMNPQRSTVWY");
    let p3d = make_p3d_from_atoms(
        &seq,
        make_helix_atoms(&seq),
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );
    let mut labels = vec![MembraneResidueLabel::Soluble; seq.len()];
    labels[8..14].fill(MembraneResidueLabel::Buried);

    let labeled_slice = EvalBackboneSlice::single_chain(&p3d, &seq, Some(&labels));
    let mem_key = PreparedSliceKey::prepare(labeled_slice).expect("mem key");
    let prot_key = mem_key.without_membrane_labels();
    assert_ne!(
        mem_key.identity, prot_key.identity,
        "membrane-labeled and aqueous PreparedSliceKey identities must be disjoint"
    );
    let mut cache = ChainMpnnCache::default();
    // Cold cache: all 3 slots miss -> builds shared PreparedBackboneFeatures once.
    assert!(
        cache
            .prepare_shared_membrane_and_protein_features(&set, w_mem, w020, &mem_key, &prot_key)
            .expect("cold ok")
            .is_some()
    );
    // Populate all 3 slots via eval_protein_mpnn.
    assert!(
        cache
            .eval_protein_mpnn(Some(&set), &p3d, &seq, Some(&labels))
            .is_some()
    );
    // All 3 slots warm -> 0 misses -> skips PreparedBackboneFeatures.
    assert!(
        cache
            .prepare_shared_membrane_and_protein_features(&set, w_mem, w020, &mem_key, &prot_key)
            .expect("warm ok")
            .is_none()
    );
    // Evict ONLY Protein002 while Membrane + Protein020 stay warm -> 1 miss -> skips shared prep.
    cache.protein_002.entries.clear();
    assert!(
        cache
            .prepare_shared_membrane_and_protein_features(&set, w_mem, w020, &mem_key, &prot_key)
            .expect("single-miss ok")
            .is_none()
    );
    // Evict Protein020 too (2 misses: Protein020 + Protein002; Membrane still warm) -> builds prep.
    cache.protein.entries.clear();
    assert!(
        cache
            .prepare_shared_membrane_and_protein_features(&set, w_mem, w020, &mem_key, &prot_key)
            .expect("two-miss ok")
            .is_some()
    );
}

#[test]
fn multichain_cache_isolates_monomer_vs_complex_and_declines_isolated_crop_reuse() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = load_tiny_models(tmp.path());
    let w020 = models.protein_mpnn().expect("w020");

    let t_seq = parse_seq("ACDEFGHIKLMN");
    let p_seq = parse_seq("PQRSTVWYACDE");
    let t_atoms = make_helix_atoms(&t_seq);
    let p_atoms: Vec<BackboneResidueAtoms> = make_helix_atoms(&p_seq)
        .into_iter()
        .map(|a| translate_atom(a, [0.0, 6.0, 0.0]))
        .collect();
    let mut c_atoms = t_atoms.clone();
    c_atoms.extend_from_slice(&p_atoms);
    let mut c_seq = t_seq.clone();
    c_seq.extend_from_slice(&p_seq);
    let mut c_chain_ids = vec![0u16; t_seq.len()];
    c_chain_ids.resize(c_seq.len(), 1u16);

    let mut cache = ChainMpnnCache::default();
    let mono_slice = EvalBackboneSlice {
        atoms: &t_atoms,
        raw_gaps: &[],
        chain_ids: None,
        target_len: t_atoms.len(),
        conditioning_residues: &t_seq,
        membrane_labels: None,
    };
    let complex_slice = EvalBackboneSlice {
        atoms: &c_atoms,
        raw_gaps: &[],
        chain_ids: Some(&c_chain_ids),
        target_len: t_atoms.len(),
        conditioning_residues: &c_seq,
        membrane_labels: None,
    };

    let mono_key = PreparedSliceKey::prepare(mono_slice).expect("mono key");
    let complex_key = PreparedSliceKey::prepare(complex_slice).expect("complex key");
    let out_mono = cache
        .get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
            slot: MpnnCacheSlot::Protein020,
            weights: w020,
            key: &mono_key,
            prepared: None,
        })
        .expect("mono eval");
    let out_complex = cache
        .get_or_eval_tied_ddg_in_slot(&SlotDdgQuery {
            slot: MpnnCacheSlot::Protein020,
            weights: w020,
            key: &complex_key,
            prepared: None,
        })
        .expect("complex eval");
    assert_eq!(out_mono.ddg_log_odds.len(), t_atoms.len());
    assert_eq!(out_complex.ddg_log_odds.len(), t_atoms.len());
    assert_eq!(cache.protein.entries.len(), 2);
    // Same target atoms with vs without partner context must produce distinct scores and cache entries.
    assert!(
        out_mono
            .ddg_log_odds
            .iter()
            .zip(&out_complex.ddg_log_odds)
            .any(|(a, b)| (a[0] - b[0]).abs() > 1e-6)
    );
    // Multi-chain entries MUST NOT match find_isolated_crop_plan for a single-chain sub-slice.
    let mut complex_only_cache = ModelBackboneCache::default();
    complex_only_cache
        .entries
        .push(cache.protein.entries.remove(1));
    assert!(
        complex_only_cache
            .find_isolated_crop_plan(mono_slice, &[])
            .is_none()
    );
}

#[test]
fn tier1_cofactor_blind_atom_mask_respects_mixed_cofactor_shell_gate_and_experimental_holo_mode() {
    use pvault_core::types::{CofactorCode, Residue, StructureSource};

    let make_atom = |x: f32, y: f32, z: f32| pvault_3d::nerf::BackboneResidueAtoms {
        n: [x - 1.2, y, z],
        ca: [x, y, z],
        c: [x + 1.2, y, z],
        o: [x + 1.2, y + 1.2, z],
        cb: [x, y - 1.4, z],
    };
    let make_p3d = |atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms>,
                    seq: &[Residue],
                    bound_cofactors: &[CofactorCode],
                    contacts: &[u16],
                    source: StructureSource| {
        let mut ctx = crate::tests::fixtures::build_synthetic_precomputed_3d(seq, atoms0, None);
        ctx.resolved_3d.structure_source = Some(source);
        ctx.resolved_3d.bound_cofactors = bound_cofactors.to_vec();
        ctx.resolved_3d.cofactor_contact_positions = contacts.to_vec();
        ctx
    };

    // Case A: Mixed `NAD + ZN` experimental holo template (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    // Atoms 0..4 form a compact 4-ligand tetrahedral ZN shell (C, C, H, H within ~4.5 A),
    // while atoms 8 and 9 are a distant NAD organic pocket (`H` and `D` 40 A away).
    let atoms_a = vec![
        make_atom(0.0, 0.0, 0.0),  // 0: C (ZN shell)
        make_atom(3.8, 0.0, 0.0),  // 1: C (ZN shell)
        make_atom(1.9, 3.3, 0.0),  // 2: H (ZN shell)
        make_atom(1.9, 1.1, 3.1),  // 3: H (ZN shell)
        make_atom(15.0, 0.0, 0.0), // 4: A
        make_atom(18.5, 0.0, 0.0), // 5: A
        make_atom(22.0, 0.0, 0.0), // 6: A
        make_atom(25.5, 0.0, 0.0), // 7: A
        make_atom(40.0, 0.0, 0.0), // 8: H (distant NAD pocket contact)
        make_atom(44.0, 0.0, 0.0), // 9: D (distant NAD pocket contact)
    ];
    let seq_a = [
        Residue::C,
        Residue::C,
        Residue::H,
        Residue::H,
        Residue::A,
        Residue::A,
        Residue::A,
        Residue::A,
        Residue::H,
        Residue::D,
    ];
    let p3d_mixed = make_p3d(
        atoms_a,
        &seq_a,
        &[
            CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
            CofactorCode::from_ascii_trimmed("NAD").expect("NAD"),
        ],
        &[0, 1, 2, 3, 8, 9],
        StructureSource::WwPdb,
    );
    let mask_mixed = compute_cofactor_blind_atom_mask(
        &p3d_mixed,
        None::<&StructureVaultReader<LocalP3dMmapStorage>>,
    );
    assert!(
        mask_mixed[0] && mask_mixed[1] && mask_mixed[2] && mask_mixed[3],
        "Compact ZN shell atoms 0..4 must be marked cofactor-blind: {mask_mixed:?}"
    );
    assert!(
        !mask_mixed[8] && !mask_mixed[9],
        "Distant NAD organic-pocket contacts (atoms 8, 9) must NOT be falsely marked as metal ligands: {mask_mixed:?}"
    );

    // Case B: Experimental `HEM` holo PDB with a speculative 3-ligand non-heme apo clique
    // (`H, H, D` at 30 A away from HEM) MUST disable speculative apo trilateration
    // (`INV-S3B-COFACTOR-STEREOCHEM-2`).
    let atoms_b = vec![
        make_atom(0.0, 0.0, 0.0),  // 0: A
        make_atom(3.8, 0.0, 0.0),  // 1: C (HEM axial ligand)
        make_atom(12.0, 0.0, 0.0), // 2: A
        make_atom(30.0, 0.0, 0.0), // 3: H (speculative apo clique)
        make_atom(33.5, 0.0, 0.0), // 4: H (speculative apo clique)
        make_atom(31.7, 3.0, 0.0), // 5: D (speculative apo clique)
    ];
    let seq_b = [
        Residue::A,
        Residue::C,
        Residue::A,
        Residue::H,
        Residue::H,
        Residue::D,
    ];
    let p3d_hem = make_p3d(
        atoms_b,
        &seq_b,
        &[CofactorCode::from_ascii_trimmed("HEM").expect("HEM")],
        &[1],
        StructureSource::WwPdb,
    );
    let mask_hem = compute_cofactor_blind_atom_mask(
        &p3d_hem,
        None::<&StructureVaultReader<LocalP3dMmapStorage>>,
    );
    assert!(
        mask_hem[1],
        "HEM axial Cys1 must remain marked cofactor-blind: {mask_hem:?}"
    );
    assert!(
        !mask_hem[3] && !mask_hem[4] && !mask_hem[5],
        "Experimental HEM holo crystal must NOT run speculative apo trilateration on atoms 3..=5: {mask_hem:?}"
    );
}

#[test]
fn cached_buried_core_atom_mask_exact_bijection_across_quality_modalities() {
    let seq = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL");
    // Compact 3-helix bundle so inner residues achieve HSE-up > 12 and DSSP Helix core.
    let mut atoms = make_helix_atoms(&seq);
    let base_len = seq.len();
    for (idx, atom) in atoms.iter_mut().enumerate() {
        if (18..34).contains(&idx) {
            *atom = translate_atom(*atom, [0.0, 5.5, -24.0]);
        } else if idx >= 34 {
            *atom = translate_atom(*atom, [5.5, 2.5, -48.0]);
        }
    }
    let mut plddt = vec![92u8; base_len];
    plddt[5] = 69; // below 70 -> excluded
    plddt[6] = 70; // exact boundary -> included if core+buried
    plddt[7] = u8::MAX; // unannotated sentinel -> included in is_globular_structured_at
    let p3d_afdb = make_p3d_from_atoms(
        &seq,
        atoms.clone(),
        Vec::new(),
        StructureSource::AlphaFold3,
        plddt,
    );
    let mut b_half = vec![40u8; base_len];
    b_half[10] = 240; // extreme mobile crystallographic outlier (B = 120 A^2, z > 3.5)
    let p3d_exp = make_p3d_from_atoms(
        &seq,
        atoms.clone(),
        Vec::new(),
        StructureSource::WwPdb,
        b_half,
    );
    let p3d_unann =
        make_p3d_from_atoms(&seq, atoms, Vec::new(), StructureSource::WwPdb, Vec::new());

    let mut cache = ChainMpnnCache::default();
    for (label, p3d) in [
        ("afdb", &p3d_afdb),
        ("exp_bfactor", &p3d_exp),
        ("unannotated", &p3d_unann),
    ] {
        let expected = build_buried_core_atom_mask(p3d);
        let actual = cache.buried_core_atom_mask(p3d);
        assert_eq!(
            actual, expected,
            "buried_core_atom_mask mismatch for modality {label}"
        );
    }
}

#[test]
fn bug1_1_mutant_backbone_guard_zeroes_mismatched_site_without_poisoning_calibration() {
    let dir = tempfile::tempdir().expect("tempdir");
    let models = load_tiny_models(dir.path());
    // WT reference has `C` at 0-based index 10; mutant template carries `A` at index 10 (mirroring
    // lysozyme `1HNL_A` `A95` vs WT `C95`).
    let wt_ref = parse_seq("ACDEFGHIKLCNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut mut_tpl = wt_ref.clone();
    mut_tpl[10] = Residue::A;
    let atoms = make_helix_atoms(&mut_tpl);
    let p3d = make_p3d_from_atoms(
        &mut_tpl,
        atoms,
        Vec::new(),
        StructureSource::WwPdb,
        vec![40u8; mut_tpl.len()],
    );
    let mut cache = ChainMpnnCache::default();
    let cond = prepare_conditioned_ref_context(
        &p3d,
        &wt_ref,
        None,
        Some(&models),
        ConditionedMpnnMode::Required,
        &mut cache,
    )
    .expect("conditioned ref context");
    assert_eq!(cond.mutant_backbone_atom_mask.len(), mut_tpl.len());
    assert!(
        cond.mutant_backbone_atom_mask[10],
        "mutant backbone site 10 (template A vs ref C) must be flagged untrusted"
    );
    assert!(
        cond.mutant_backbone_atom_mask
            .iter()
            .enumerate()
            .all(|(i, &m)| m == (i == 10)),
        "only mismatched site 10 should be masked"
    );

    // Scoring guard zeroes mismatched atom row 10 while leaving raw calibration log-odds unzeroed.
    let (guarded_mask, guarded_ddg) = apply_mutant_backbone_guard_for_scoring(
        vec![false; mut_tpl.len()],
        &cond.mutant_backbone_atom_mask,
        cond.ddg_out.as_ref().expect("ddg_out"),
    );
    assert!(guarded_mask[10] && !guarded_mask[5]);
    assert!(
        guarded_ddg.ddg_log_odds[10].iter().all(|&v| v == 0.0),
        "mutant-backbone site 10 scoring row must be zeroed to prevent false stabilizing C->S"
    );
    assert!(
        guarded_ddg.ddg_log_odds[5].iter().any(|&v| v != 0.0),
        "WT-matched site 5 must preserve non-zero MPNN log-odds"
    );
    // Scoring `C11S` on guarded output returns strictly `0.0` finite delta-E.
    let s_idx = usize::from(Residue::S as u8);
    assert_eq!(guarded_ddg.ddg_log_odds[10][s_idx], 0.0);
    // Raw unzeroed `cond.ddg_out` retains full finite distribution for scale calibration.
    assert!(
        cond.ddg_out
            .as_ref()
            .expect("ddg_out")
            .ddg_log_odds
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()))
    );
}

fn build_gap2_4_p3d_fixture(
    dir: &std::path::Path,
    seq_str: &str,
    atoms: &[BackboneResidueAtoms],
) -> Arc<StructureVaultReader<LocalP3dMmapStorage>> {
    use pvault_core::types::{CofactorCode, RawLigandChemistryDesc};
    use pvault_storage::p3d::P3dLigandContactInput;
    use pvault_test_utils::{TestBackboneGeometry, TestP3dChainSpec, write_p3d_vault_with_ligands};

    let (zn, b22, cu, ca) = (
        CofactorCode::from_ascii_const(b"ZN"),
        CofactorCode::from_ascii_const(b"B22"),
        CofactorCode::from_ascii_const(b"CU"),
        CofactorCode::from_ascii_const(b"CA"),
    );
    let zn_chem = RawLigandChemistryDesc {
        donor_atom_count: 3,
        his_asp_glu_donors: 3,
        min_dist_tenth_a: 21,
        ..RawLigandChemistryDesc::default()
    };
    let cu_salt_chem = RawLigandChemistryDesc {
        donor_atom_count: 1,
        his_asp_glu_donors: 1,
        min_dist_tenth_a: 22,
        ..RawLigandChemistryDesc::default()
    };
    let chain_2fou = TestP3dChainSpec::new("2FOU_A", seq_str)
        .resolution(1.10)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms.to_vec()))
        .cofactors(vec![b22, cu, ca, zn], vec![0, 1, 2, 6, 7, 8])
        .try_build()
        .expect("2FOU_A spec");
    let ligs_2fou = vec![
        P3dLigandContactInput {
            code: b22,
            chemistry: RawLigandChemistryDesc::default(),
            contact_positions: vec![0, 1, 2],
        },
        P3dLigandContactInput {
            code: cu,
            chemistry: cu_salt_chem,
            contact_positions: vec![0, 1],
        },
        P3dLigandContactInput {
            code: ca,
            chemistry: zn_chem,
            contact_positions: vec![1, 2],
        },
        P3dLigandContactInput {
            code: zn,
            chemistry: zn_chem,
            contact_positions: vec![6, 7, 8],
        },
    ];
    let chain_2alt = TestP3dChainSpec::new("2ALT_A", seq_str)
        .resolution(1.10)
        .geometry(TestBackboneGeometry::CustomAtoms(atoms.to_vec()))
        .cofactors(vec![zn], vec![0, 1, 2])
        .try_build()
        .expect("2ALT_A spec");
    let ligs_2alt = vec![P3dLigandContactInput {
        code: zn,
        chemistry: zn_chem,
        contact_positions: vec![0, 1, 2],
    }];
    write_p3d_vault_with_ligands(
        dir,
        "gap2_4_test",
        vec![(chain_2fou, ligs_2fou), (chain_2alt, ligs_2alt)],
    )
    .expect("write p3d")
}

#[test]
fn gap2_4_cofactor_blind_atom_mask_isolates_pv3dcof2_zn_from_b22_and_keys_cache_by_chain_id() {
    use pvault_core::types::CofactorCode;

    let dir = tempfile::tempdir().expect("tempdir");
    let seq_str = "HHDAACHHHAA";
    let seq = parse_seq(seq_str);
    let mut atoms = make_helix_atoms(&seq);
    // Cluster 0..=2 (His0/His1/Asp2) tightly together, separated from catalytic Zn triad 6..=8.
    atoms[0] = translate_atom(atoms[0], [0.0, 0.0, 0.0]);
    atoms[1] = translate_atom(atoms[0], [3.5, 0.0, 0.0]);
    atoms[2] = translate_atom(atoms[0], [1.7, 2.8, 0.0]);
    atoms[6] = translate_atom(atoms[0], [30.0, 0.0, 0.0]);
    atoms[7] = translate_atom(atoms[0], [33.5, 0.0, 0.0]);
    atoms[8] = translate_atom(atoms[0], [31.7, 2.8, 0.0]);

    let (zn, b22, cu, ca) = (
        CofactorCode::from_ascii_const(b"ZN"),
        CofactorCode::from_ascii_const(b"B22"),
        CofactorCode::from_ascii_const(b"CU"),
        CofactorCode::from_ascii_const(b"CA"),
    );
    let reader = build_gap2_4_p3d_fixture(dir.path(), seq_str, &atoms);

    let seq_len_u16 = u16::try_from(seq.len()).expect("len");
    let cid_2fou = reader.resolve_matching_chain_ids_for_accession("2FOU_A", seq_len_u16)[0];
    let cid_2alt = reader.resolve_matching_chain_ids_for_accession("2ALT_A", seq_len_u16)[0];
    let mk_p3d = |cid: P3dChainId, cofs: Vec<CofactorCode>, flat: Vec<u16>| {
        let mut p3d = make_p3d_from_atoms(
            &seq,
            atoms.clone(),
            Vec::new(),
            StructureSource::WwPdb,
            vec![30u8; seq.len()],
        );
        p3d.resolved_3d.source = EnsembleResolutionSource::LinkedStructureVault { chain_id: cid };
        p3d.resolved_3d.bound_cofactors = cofs;
        p3d.resolved_3d.cofactor_contact_positions = flat;
        p3d
    };
    let p3d_2fou = mk_p3d(cid_2fou, vec![b22, cu, ca, zn], vec![0, 1, 2, 6, 7, 8]);
    let p3d_2alt = mk_p3d(cid_2alt, vec![zn], vec![0, 1, 2]);

    // Verify both PV3DCOF2 metal-only isolation AND cache differentiation across identical backbones.
    let mut cache =
        ChainMpnnCache::with_p3d_and_policy(Some(reader), None, AssemblyPartnerFilter::default());
    let mask_2fou = cache.cofactor_blind_atom_mask(&p3d_2fou);
    let mask_2alt = cache.cofactor_blind_atom_mask(&p3d_2alt);
    assert!(
        mask_2fou[6] && mask_2fou[7] && mask_2fou[8],
        "2FOU_A catalytic ZN triad (6..=8) must be cofactor-blind: {mask_2fou:?}"
    );
    assert!(
        !mask_2fou[0] && !mask_2fou[1] && !mask_2fou[2],
        "2FOU_A B22-contacting N-term His0/His1 must NOT be tagged metal/cofactor-blind: {mask_2fou:?}"
    );
    assert!(
        mask_2alt[0] && mask_2alt[1] && mask_2alt[2] && !mask_2alt[6],
        "2ALT_A must bypass 2FOU_A cache entry by chain_id tag: {mask_2alt:?}"
    );
}

#[test]
fn phase2b_exact_wt_mpnn_entry1_and_entry3_zero_gnn_fast_path_parity() {
    use pvault_core::epistasis::{
        ApcMiInitMode, ColumnEpistasisReport, ConstructFitnessSummary, EpistasisCoordinateFrame,
        FitnessSource, HoistedClusterEpistasisTable, HoistedEpistasisBuildInput,
        MutationalEffectClass, SampledRowBitmask,
    };
    use pvault_core::types::ClusterId;

    let tmp = tempfile::tempdir().expect("tempdir");
    let models = load_tiny_models(tmp.path());
    let seq = parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV");
    let atoms = make_helix_atoms(&seq);
    let p3d = make_p3d_from_atoms(
        &seq,
        atoms,
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );

    // Build a synthetic non-degenerate MSA table (`sigma_msa >= 1e-6`, `count >= 20`).
    let mut dms_delta_e = Vec::with_capacity(seq.len());
    for (col_idx, &wt) in seq.iter().enumerate() {
        let mut row = [0.0f32; 20];
        for (aa_idx, &aa) in Residue::ALL[..20].iter().enumerate() {
            if aa != wt {
                row[aa_idx] = -0.5 - (((col_idx + aa_idx) % 7) as f32) * 0.35;
            }
        }
        dms_delta_e.push(row);
    }
    let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: seq.clone(),
        sampled_rows: 120,
        effective_neff: 80.0,
        col_residue_masks: vec![[SampledRowBitmask::default(); 21]; seq.len()],
        dms_delta_e,
        ultraconserved_flags: vec![false; seq.len()],
        dominant_residues: seq.clone(),
        epistasis_report: ColumnEpistasisReport {
            cluster_id: ClusterId::ZERO,
            evaluated_seqs: 120,
            active_columns: 0,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: Vec::new(),
        },
        apc_init: ApcMiInitMode::ComputeIfDeep,
    });
    let wt_msa = ConstructFitnessSummary {
        mutated_positions: 0,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession: Some("TEST_WT".to_owned()),
        reference_pct_id: 100.0,
        mpnn_3d_delta_e: None,
        fitness_source: Some(FitnessSource::MsaOnly),
        fitness_scope: None,
        unscored_out_of_domain_positions: Vec::new(),
    };

    // Entry 1: Exact-WT (`query == ref`) promotes to `MsaPlusMpnn3d` with `mpnn_3d_delta_e = 0.0`
    // while performing ZERO GNN evaluations (`combined_he_floats() == 0`).
    let mut fast_cache = ChainMpnnCache::default();
    let fast_out = try_apply_msa_plus_mpnn_single_fitness(
        &MsaPlusMpnnSingleInput {
            table: &table,
            msa_summary: &wt_msa,
            query_residues: &seq,
            ref_residues: &seq,
            p3d: &p3d,
            mpnn_models: &models,
        },
        &mut fast_cache,
    )
    .expect("exact-WT fast path must admit valid 3D + MSA");
    assert_eq!(fast_out.fitness_source, Some(FitnessSource::MsaPlusMpnn3d));
    assert_eq!(fast_out.mpnn_3d_delta_e, Some(0.0));
    assert_eq!(
        fast_cache.combined_he_floats(),
        0,
        "Entry 1 exact-WT fast path must NOT run the ProteinMPNN GNN"
    );
}

#[test]
fn phase2b_exact_wt_mpnn_entry3a_zero_gnn_fast_path() {
    use pvault_core::epistasis::MutationalEffectClass;

    let tmp = tempfile::tempdir().expect("tempdir");
    let models = load_tiny_models(tmp.path());
    let seq = parse_seq("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV");
    let atoms = make_helix_atoms(&seq);
    let p3d = make_p3d_from_atoms(
        &seq,
        atoms,
        Vec::new(),
        StructureSource::AlphaFold3,
        vec![92; seq.len()],
    );

    // Entry 3a: Exact-WT unanchored `Mpnn3dOnly` returns `Scored(NearlyNeutral)` with 0 GNN runs.
    let mut cache_3a = ChainMpnnCache::default();
    let wt_3d = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &seq,
            mature_start_offset0: 0,
            p3d: &p3d,
            mpnn_models: &models,
            explicit_parent: None,
        },
        &mut cache_3a,
    )
    .expect("exact-WT Mpnn3dOnly outcome");
    assert!(wt_3d.scored().is_some());
    assert_eq!(
        wt_3d.scored().and_then(|s| s.effect_class),
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(
        cache_3a.combined_he_floats(),
        0,
        "Entry 3a exact-WT Mpnn3dOnly must NOT run the ProteinMPNN GNN"
    );

    // Entry 3a: Unanchored 1-aa mutant ortholog returns `AbstainedUnanchoredOrtholog` with 0 GNN runs.
    let mut mut_seq = seq.clone();
    mut_seq[10] = Residue::W;
    let mut cache_orth = ChainMpnnCache::default();
    let orth_3d = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &mut_seq,
            mature_start_offset0: 0,
            p3d: &p3d,
            mpnn_models: &models,
            explicit_parent: None,
        },
        &mut cache_orth,
    )
    .expect("unanchored mutant ortholog outcome");
    assert!(matches!(
        orth_3d,
        FitnessEvalOutcome::AbstainedUnanchoredOrtholog { .. }
    ));
    assert_eq!(
        cache_orth.combined_he_floats(),
        0,
        "Entry 3a unanchored mutated ortholog must NOT run the ProteinMPNN GNN"
    );
}
