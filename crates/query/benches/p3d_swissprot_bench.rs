#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "Criterion benchmark harness uses expect on local afdb_swissprot.p3d structure vault data"
)]

mod common;

use criterion::{Criterion, criterion_group, criterion_main};
use pvault_3d::nerf::{
    AnchoredTorsionFrame, BackboneResidueAtoms, QuantizedResidueTorsion, dist_sq,
};
use pvault_3d::picking::{SpatialContactRadius, find_spatial_contacts_angstroms};
use pvault_3d::ribbon::{
    RibbonColorMode, build_cartoon_ribbon_mesh_with_target,
    recolor_ribbon_mesh_with_target_in_place,
};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::types::{
    ModelAtomIdx0, P3dChainId, Residue, SecondaryStructure, SeqHash64, SeqId,
};
use pvault_query::service::{ResidueContactQuery, StoredEnsemble3D};
use pvault_storage::p3d::{ChainLookupQuery, CrossTableJoinKey, P3dChainSelector};
use std::hint::black_box;
use std::sync::OnceLock;

struct P53Fixture {
    cid: P3dChainId,
    residues: Vec<Residue>,
    hash: SeqHash64,
    ensemble: StoredEnsemble3D,
    atoms: Vec<BackboneResidueAtoms>,
    ss: Vec<SecondaryStructure>,
    violated: Vec<ModelAtomIdx0>,
    target_ascii: Vec<u8>,
    dbd_residues: Vec<Residue>,
    dbd_hash: SeqHash64,
}

fn p53_fixture() -> &'static P53Fixture {
    static FIXTURE: OnceLock<P53Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let p3d_arc = common::swissprot_p3d_reader();
        let chains = p3d_arc.resolve_join(CrossTableJoinKey::ByAccession("P04637"));
        let (cid, residues) = chains
            .into_iter()
            .filter_map(|c| {
                let res = p3d_arc.unpack_chain_residues(c).ok()?;
                (res.len() >= 288).then_some((c, res))
            })
            .max_by_key(|(_, res)| res.len())
            .expect("full-length P04637 chain_id in afdb_swissprot.p3d / structures.p3d");
        let hash = SeqHash64::compute(&residues);
        let resolved = p3d_arc.load_chain(cid).expect("load_chain");
        let ensemble = resolved.ensemble;
        let atoms = ensemble
            .state0
            .reconstruct_full(&residues)
            .expect("reconstruct_full p53");
        let ss: Vec<SecondaryStructure> = ensemble
            .state0
            .torsions
            .iter()
            .map(QuantizedResidueTorsion::secondary_structure)
            .collect();
        let violated = vec![
            ModelAtomIdx0::new(45).expect("valid atom idx"),
            ModelAtomIdx0::new(175).expect("valid atom idx"),
            ModelAtomIdx0::new(248).expect("valid atom idx"),
        ];
        let target_ascii: Vec<u8> = residues.iter().map(|r| r.to_ascii_upper()).collect();
        let dbd_residues = residues[94..288].to_vec();
        let dbd_hash = SeqHash64::compute(&dbd_residues);
        P53Fixture {
            cid,
            residues,
            hash,
            ensemble,
            atoms,
            ss,
            violated,
            target_ascii,
            dbd_residues,
            dbd_hash,
        }
    })
}

struct BenchP3dIndex<'a>(&'a [pvault_core::types::RawP3dChainEntry]);

impl pvault_storage::syncmer_index::SyncmerClusterIndex for BenchP3dIndex<'_> {
    fn num_clusters(&self) -> usize {
        self.0.len()
    }

    fn cluster_centroid_len(&self, cid: pvault_core::types::ClusterId) -> Option<u16> {
        self.0.get(cid.get() as usize).map(|e| e.span_len)
    }

    fn cluster_seq_id_range(&self, cid: pvault_core::types::ClusterId) -> core::ops::Range<u32> {
        let id = cid.get();
        id..id.saturating_add(1)
    }
}

fn bench_p3d_swissprot(c: &mut Criterion) {
    if !common::swissprot_p3d_path().exists() {
        return;
    }

    c.bench_function("p3d_structures_column_stats_persisted_o1", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        b.iter(|| {
            let s3d = p3d_arc.column_stats();
            let s1d = p3d_arc.companion_p1d().column_stats();
            black_box((s3d, s1d))
        });
    });

    c.bench_function("p3d_swissprot_lookup_primary_accession", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        b.iter(|| {
            let hits = p3d_arc.resolve_join(CrossTableJoinKey::ByAccession(black_box("P04637")));
            black_box(hits.len())
        });
    });

    c.bench_function("p3d_swissprot_lookup_secondary_entry_code", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        b.iter(|| {
            let hits = p3d_arc.resolve_join(CrossTableJoinKey::ByAccession(black_box("P53_HUMAN")));
            black_box(hits.len())
        });
    });

    c.bench_function("p3d_swissprot_lookup_seq_hash64", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        let fx = p53_fixture();
        b.iter(|| {
            let hits = p3d_arc.resolve_join(CrossTableJoinKey::BySeqHash(black_box(fx.hash)));
            black_box(hits.len())
        });
    });

    c.bench_function("p3d_swissprot_decode_packed_residues_393aa", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        let fx = p53_fixture();
        b.iter(|| {
            let res = p3d_arc
                .unpack_chain_residues(black_box(fx.cid))
                .expect("unpack_chain_residues");
            black_box(res.len())
        });
    });

    c.bench_function("p3d_swissprot_decode_state3di_393aa", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        let fx = p53_fixture();
        b.iter(|| {
            let s3di = p3d_arc
                .unpack_chain_3di(black_box(fx.cid))
                .expect("unpack_chain_3di");
            black_box(s3di.len())
        });
    });

    c.bench_function("p3d_swissprot_local_nerf_pair_distance", |b| {
        let fx = p53_fixture();
        b.iter(|| {
            let seg1 = fx
                .ensemble
                .state0
                .reconstruct_segment(black_box(&fx.residues), 45..46)
                .expect("seg1");
            let seg2 = fx
                .ensemble
                .state0
                .reconstruct_segment(black_box(&fx.residues), 280..281)
                .expect("seg2");
            let d = dist_sq(seg1[0].ca, seg2[0].ca).sqrt();
            black_box(d)
        });
    });

    c.bench_function("p3d_swissprot_full_nerf_reconstruct_393aa", |b| {
        let fx = p53_fixture();
        b.iter(|| {
            let atoms = fx
                .ensemble
                .state0
                .reconstruct_full(black_box(&fx.residues))
                .expect("reconstruct_full");
            black_box(atoms.len())
        });
    });

    c.bench_function("p3d_swissprot_extract_3di_393aa", |b| {
        let fx = p53_fixture();
        b.iter(|| {
            let s3di = extract_3di_sequence(black_box(&fx.atoms));
            black_box(s3di.len())
        });
    });

    c.bench_function("p3d_swissprot_nerf_from_cartesian_393aa", |b| {
        let fx = p53_fixture();
        b.iter(|| {
            let frame = AnchoredTorsionFrame::from_cartesian(
                black_box(&fx.residues),
                black_box(&fx.atoms),
                None,
            )
            .expect("from_cartesian");
            black_box(frame.len())
        });
    });

    c.bench_function("p3d_swissprot_measure_chain_geometry_393aa", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        let fx = p53_fixture();
        let contact_pairs = [
            ResidueContactQuery::from_1based(46, 281).expect("valid 1-based pair"),
            ResidueContactQuery::from_1based(101, 201).expect("valid 1-based pair"),
        ];
        b.iter(|| {
            let rep = p3d_arc
                .measure_chain_geometry_by_selector(
                    black_box(P3dChainSelector::ByChainId(fx.cid)),
                    black_box(&contact_pairs),
                )
                .expect("measure_chain_geometry_by_selector");
            black_box(rep.pair_distances.len())
        });
    });

    c.bench_function("p3d_swissprot_spatial_contacts_5a_393aa", |b| {
        let fx = p53_fixture();
        let target_atom = ModelAtomIdx0::new(175).expect("valid atom idx");
        b.iter(|| {
            let hits = find_spatial_contacts_angstroms(
                black_box(&fx.atoms),
                black_box(target_atom),
                black_box(SpatialContactRadius::DEFAULT_5A),
            );
            black_box(hits.len())
        });
    });

    c.bench_function("p3d_swissprot_build_ribbon_mesh_393aa", |b| {
        let fx = p53_fixture();
        b.iter(|| {
            let mesh = build_cartoon_ribbon_mesh_with_target(
                black_box(&fx.residues),
                black_box(&fx.atoms),
                black_box(&fx.ss),
                None,
                black_box(&fx.violated),
                Some(black_box(&fx.target_ascii)),
            );
            black_box(mesh.vertices.len())
        });
    });

    c.bench_function("p3d_swissprot_recolor_ribbon_mesh_393aa", |b| {
        let fx = p53_fixture();
        let mut mesh = build_cartoon_ribbon_mesh_with_target(
            &fx.residues,
            &fx.atoms,
            &fx.ss,
            None,
            &fx.violated,
            Some(&fx.target_ascii),
        );
        b.iter(|| {
            recolor_ribbon_mesh_with_target_in_place(
                black_box(&mut mesh),
                black_box(&fx.residues),
                fx.residues.len(),
                black_box(RibbonColorMode::TargetSequenceMatch),
                None,
                black_box(&fx.violated),
                Some(black_box(&fx.target_ascii)),
            );
            black_box(mesh.vertices[0].flags)
        });
    });

    c.bench_function("p3d_swissprot_cross_vault_domain_slice_194aa", |b| {
        let p3d_arc = common::swissprot_p3d_reader();
        let fx = p53_fixture();
        b.iter(|| {
            let resolved = p3d_arc
                .resolve_and_load_matching_chain(ChainLookupQuery {
                    seq_hash: fx.dbd_hash,
                    accession: Some(black_box("P53_HUMAN/95-288")),
                    target_residues: black_box(&fx.dbd_residues),
                })
                .expect("resolve_and_load_matching_chain")
                .expect("matched domain slice");
            black_box(resolved.states_3di.len())
        });
    });

    {
        let p3d_arc = common::swissprot_p3d_reader();
        let fx = p53_fixture();
        if p3d_arc.syncmer_3di_index().is_some() {
            let p53_3di = p3d_arc
                .unpack_chain_3di(fx.cid)
                .expect("unpack p53 states_3di");
            let helical_3di = vec![pvault_core::types::State3Di::S18; 300];
            c.bench_function("p3d_structures_syncmer_3di_stage0_globular_p53", |b| {
                let view = p3d_arc.index_view();
                let syncmer = p3d_arc.syncmer_3di_index().expect("syncmer_3di_index");
                let idx = BenchP3dIndex(view.chains());
                b.iter(|| {
                    let spec = pvault_storage::syncmer_index::State3DiSyncmerQuerySpec::new(
                        black_box(&p53_3di),
                    );
                    let hits = pvault_storage::syncmer_index::query_syncmer_3di_expanded_shortlist(
                        syncmer, &spec, &idx, None,
                    );
                    black_box(hits.as_ref().map_or(0, Vec::len))
                });
            });
            c.bench_function("p3d_structures_syncmer_3di_stage0_helical_low_comp", |b| {
                let view = p3d_arc.index_view();
                let syncmer = p3d_arc.syncmer_3di_index().expect("syncmer_3di_index");
                let idx = BenchP3dIndex(view.chains());
                b.iter(|| {
                    let spec = pvault_storage::syncmer_index::State3DiSyncmerQuerySpec::new(
                        black_box(&helical_3di),
                    );
                    let hits = pvault_storage::syncmer_index::query_syncmer_3di_expanded_shortlist(
                        syncmer, &spec, &idx, None,
                    );
                    black_box(hits.as_ref().map_or(0, Vec::len))
                });
            });
        }
    }

    if common::pfam_seed_vault_path().exists() {
        c.bench_function("p3d_swissprot_export_pdb_domain_with_provenance", |b| {
            let seed_svc = common::pfam_seed_service_with_3d();
            let has_3d_bm = seed_svc
                .evaluate_filter_expr(
                    &pvault_query::dsl::FilterExpr::parse("has_3d = true").expect("parse has_3d"),
                )
                .expect("eval has_3d");
            let ecoli_seq_id = has_3d_bm
                .iter()
                .filter_map(SeqId::new)
                .find(|&sid| seed_svc.export_sequence_pdb(sid, 0).is_ok())
                .expect("at least one 3D sequence in pfam_a");
            b.iter(|| {
                let pdb = seed_svc
                    .export_sequence_pdb(black_box(ecoli_seq_id), 0)
                    .expect("export_sequence_pdb");
                black_box(pdb.len())
            });
        });

        c.bench_function("p3d_swissprot_p3djoin_resolve_p3d_chain_for_seq", |b| {
            let seed_svc = common::pfam_seed_service_with_3d();
            let has_3d_bm = seed_svc
                .evaluate_filter_expr(
                    &pvault_query::dsl::FilterExpr::parse("has_3d = true").expect("parse has_3d"),
                )
                .expect("eval has_3d");
            let target_seq_id = has_3d_bm
                .iter()
                .filter_map(SeqId::new)
                .find(|&sid| seed_svc.resolve_p3d_chain_for_seq(sid).is_some())
                .expect("at least one p3djoin-mapped sequence in pfam_a");
            b.iter(|| {
                let hit = seed_svc.resolve_p3d_chain_for_seq(black_box(target_seq_id));
                black_box(hit)
            });
        });

        c.bench_function("p3d_swissprot_p3djoin_seq_id_for_p3d_chain", |b| {
            let seed_svc = common::pfam_seed_service_with_3d();
            let has_3d_bm = seed_svc
                .evaluate_filter_expr(
                    &pvault_query::dsl::FilterExpr::parse("has_3d = true").expect("parse has_3d"),
                )
                .expect("eval has_3d");
            let target_chain_id = has_3d_bm
                .iter()
                .filter_map(SeqId::new)
                .find_map(|sid| Some(seed_svc.resolve_p3d_chain_for_seq(sid)?.chain_id))
                .expect("at least one p3djoin-mapped chain in pfam_a");
            b.iter(|| {
                let sid = seed_svc.seq_id_for_p3d_chain(black_box(target_chain_id));
                black_box(sid)
            });
        });

        c.bench_function("p3d_swissprot_p3djoin_cluster_has_3d", |b| {
            let seed_svc = common::pfam_seed_service_with_3d();
            let cid = pvault_core::types::ClusterId::new(0).expect("ClusterId 0");
            let _ = seed_svc.cluster_has_3d(cid);
            b.iter(|| {
                let has = seed_svc.cluster_has_3d(black_box(cid));
                black_box(has)
            });
        });

        c.bench_function("p3d_swissprot_resolve_sequence_ensemble_3d", |b| {
            let seed_svc = common::pfam_seed_service_with_3d();
            let has_3d_bm = seed_svc
                .evaluate_filter_expr(
                    &pvault_query::dsl::FilterExpr::parse("has_3d = true").expect("parse has_3d"),
                )
                .expect("eval has_3d");
            let (target_seq_id, target_residues) = has_3d_bm
                .iter()
                .filter_map(SeqId::new)
                .find_map(|sid| {
                    let res = seed_svc.reader().decode_sequence(sid).ok()?;
                    let _ = seed_svc.resolve_sequence_ensemble_3d(sid, &res).ok()?;
                    Some((sid, res))
                })
                .expect("at least one 3D ensemble sequence in pfam_a");
            b.iter(|| {
                let resolved = seed_svc
                    .resolve_sequence_ensemble_3d(
                        black_box(target_seq_id),
                        black_box(&target_residues),
                    )
                    .expect("resolve_sequence_ensemble_3d");
                black_box(resolved.states_3di.as_ref().map_or(0, Vec::len))
            });
        });
    }
}

criterion_group!(benches, bench_p3d_swissprot);
criterion_main!(benches);
