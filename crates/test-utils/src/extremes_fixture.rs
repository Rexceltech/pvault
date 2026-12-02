//! Deterministic biological-extremes `.pvault` corpus, legacy pre-`PVOVF1` stripper,
//! and asymmetric `.pdom` federated pair fixtures for non-circular DSL oracle testing.

use std::io::Cursor;
use std::num::NonZeroU16;
use std::path::Path;
use std::sync::Arc;

use pvault_core::biophysics::{BiophysicsSummaryDto, longest_idr_seg20};
use pvault_core::types::{
    DeltaOp, EntropyBin, PVOVF_BIOPHYS_MAGIC, PfamTier, PolypeptideSlice, Residue, SectionKind,
    SequenceDelta, SequenceTermini, TaxId, TopologyMode, VaultEntityKind,
};
use pvault_ingest::stockholm::parse_stockholm_stream;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::{
    RAW_FOOTER_CRC_BYTES, RawFooter, RawHeader, RawPvpackFooter, RawPvpackHeader,
    compute_header_crc32c, compute_pvpack_footer_crc32c, compute_pvpack_header_crc32c,
    pvpack_companion_path,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

/// Pair of identical biological-extremes `.pvault` readers: one freshly written with `PVOVF1`
/// and one CRC-valid legacy pre-`PVOVF1` copy (`soa.overflow().is_none()`).
pub struct BiologicalExtremesCorpus {
    pub pvovf1_reader: Arc<VaultReader<LocalMmapStorage>>,
    pub legacy_reader: Arc<VaultReader<LocalMmapStorage>>,
}

/// Asymmetric 2-vault fixture where `pfam_reader` carries a `PVDOM23` `.pdom` sidecar and
/// `unannotated_reader` has `domain_sidecar().is_none() && metadata().family_count() == 0`.
pub struct FederatedPdomPairFixture {
    pub pfam_reader: Arc<VaultReader<LocalMmapStorage>>,
    pub unannotated_reader: Arc<VaultReader<LocalMmapStorage>>,
}

/// Strips the trailing `PVOVF1` overflow sub-arena from Section 6 of `src_vault_path` and writes
/// a CRC-valid legacy pre-`PVOVF1` `.pvault` (plus matching `.pvpack` header/footer CRCs) to
/// `dst_vault_path`.
pub fn strip_pvovf1_tail(src_vault_path: &Path, dst_vault_path: &Path) -> anyhow::Result<()> {
    let mut vault_bytes = std::fs::read(src_vault_path)?;
    let hdr_len = core::mem::size_of::<RawHeader>();
    if vault_bytes.len() < hdr_len + 64 {
        anyhow::bail!("source .pvault file is too small to contain header + footer");
    }
    let mut hdr: RawHeader = bytemuck::pod_read_unaligned(&vault_bytes[..hdr_len]);
    let sec6 = hdr.descriptor_mut(SectionKind::BiophysIndex);
    let s6_start = usize::try_from(sec6.offset)?;
    let s6_len = usize::try_from(sec6.byte_len)?;
    let s6_slice = vault_bytes
        .get(s6_start..s6_start + s6_len)
        .ok_or_else(|| anyhow::anyhow!("Section 6 bounds exceed .pvault file size"))?;
    let ovf_rel = (0..s6_len / 64)
        .rev()
        .map(|i| i * 64)
        .find(|&pos| s6_slice.get(pos..pos + 8) == Some(&PVOVF_BIOPHYS_MAGIC))
        .ok_or_else(|| anyhow::anyhow!("PVOVF1 magic not found in Section 6"))?;

    sec6.byte_len = u64::try_from(ovf_rel)?;
    sec6.crc32c = crc32c::crc32c(&s6_slice[..ovf_rel]);
    let new_hdr_crc = compute_header_crc32c(&hdr);
    hdr.descriptor_mut(SectionKind::Header).crc32c = new_hdr_crc;
    vault_bytes[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

    let ftr_start = vault_bytes.len() - 64;
    let mut ftr: RawFooter = bytemuck::pod_read_unaligned(&vault_bytes[ftr_start..]);
    ftr.header_crc32c = new_hdr_crc;
    ftr.footer_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&ftr)[..RAW_FOOTER_CRC_BYTES]);
    vault_bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&ftr));
    std::fs::write(dst_vault_path, &vault_bytes)?;

    let src_pack = pvpack_companion_path(src_vault_path);
    if src_pack.exists() {
        let mut pack_bytes = std::fs::read(&src_pack)?;
        if pack_bytes.len() < 128 {
            anyhow::bail!("source .pvpack file is too small to contain header + footer");
        }
        let mut pack_hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(&pack_bytes[..64]);
        pack_hdr.header_crc32c = new_hdr_crc;
        pack_hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&pack_hdr);
        pack_bytes[..64].copy_from_slice(bytemuck::bytes_of(&pack_hdr));
        let pack_ftr_start = pack_bytes.len() - 64;
        let mut pack_ftr: RawPvpackFooter =
            bytemuck::pod_read_unaligned(&pack_bytes[pack_ftr_start..]);
        pack_ftr.header_crc32c = new_hdr_crc;
        pack_ftr.footer_crc32c = compute_pvpack_footer_crc32c(&pack_ftr);
        pack_bytes[pack_ftr_start..].copy_from_slice(bytemuck::bytes_of(&pack_ftr));
        std::fs::write(pvpack_companion_path(dst_vault_path), &pack_bytes)?;
    }
    Ok(())
}

fn parse_residues(seq: &str) -> Vec<Residue> {
    seq.bytes().filter_map(Residue::from_ascii).collect()
}

struct ExtremeRowSpec {
    fam_ac: String,
    fam_id: String,
    acc: String,
    desc: String,
    tax: Option<u32>,
    termini: SequenceTermini,
    residues: Vec<Residue>,
}

fn push_singleton_cluster(
    writer: &mut VaultWriter,
    spec: ExtremeRowSpec,
) -> anyhow::Result<BiophysicsSummaryDto> {
    let slen = u16::try_from(spec.residues.len())?;
    let dto = BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::with_termini(
        &spec.residues,
        spec.termini,
    ));
    let tax_id = spec.tax.and_then(TaxId::new);
    let mem = IngestMember::centroid(spec.acc, spec.desc, tax_id, slen).with_termini(spec.termini);
    writer.add_cluster(IngestCluster {
        family_accession: spec.fam_ac,
        family_id_name: spec.fam_id,
        col_entropy_bins: vec![EntropyBin::Conserved; spec.residues.len()],
        centroid: spec.residues,
        members: vec![mem],
    })?;
    Ok(dto)
}

fn extreme_spec(
    fam_ac: &str,
    fam_id: &str,
    acc: &str,
    desc: &str,
    tax: Option<u32>,
    residues: Vec<Residue>,
) -> ExtremeRowSpec {
    ExtremeRowSpec {
        fam_ac: fam_ac.to_owned(),
        fam_id: fam_id.to_owned(),
        acc: acc.to_owned(),
        desc: desc.to_owned(),
        tax,
        termini: SequenceTermini::BOTH_INTACT,
        residues,
    }
}

fn build_core_extreme_specs() -> Vec<ExtremeRowSpec> {
    let giant_13k = parse_residues(&"ACDEFGHIKLMNPQRSTVWY".repeat(650));
    let mut multi_ovf = Vec::with_capacity(4_800);
    for _ in 0..400 {
        multi_ovf.extend_from_slice(&[
            Residue::C,
            Residue::P,
            Residue::W,
            Residue::K,
            Residue::R,
            Residue::A,
            Residue::T,
            Residue::Q,
            Residue::N,
            Residue::V,
            Residue::G,
            Residue::S,
        ]);
    }
    let mut acidic_ext = Vec::with_capacity(380);
    acidic_ext.extend(std::iter::repeat_n(Residue::D, 180));
    acidic_ext.extend(std::iter::repeat_n(Residue::A, 200));
    let mut basic_ext = Vec::with_capacity(360);
    basic_ext.extend(std::iter::repeat_n(Residue::K, 150));
    basic_ext.extend(std::iter::repeat_n(Residue::A, 210));
    let idr_600 = parse_residues(&"GSQN".repeat(160));

    let mut specs = vec![
        extreme_spec(
            "PF91001.1",
            "GiantTitin",
            "sp|Q8WZ42|TTN_HUMAN",
            "Titin giant muscle protein OS=Homo sapiens OX=9606 GN=TTN PE=1 SL=Cytoplasm",
            Some(9606),
            giant_13k,
        ),
        extreme_spec(
            "PF91002.1",
            "MultiOvf",
            "sp|P91002|OVF_HUMAN",
            "Multi-overflow kinase EC=2.7.11.1 OS=Homo sapiens OX=9606 GN=OVF1 PE=1 SL=Nucleus",
            Some(9606),
            multi_ovf,
        ),
        extreme_spec(
            "PF91003.1",
            "AcidicExt",
            "sp|P91003|ACID_MOUSE",
            "Acidic tail OS=Mus musculus OX=10090 GN=ACID1 PE=2 SL=Cytoplasm",
            Some(10090),
            acidic_ext,
        ),
        extreme_spec(
            "PF91004.1",
            "BasicExt",
            "sp|P91004|BASE_MOUSE",
            "Basic nuclear factor OS=Mus musculus OX=10090 GN=BASE1 PE=1 SL=Nucleus",
            Some(10090),
            basic_ext,
        ),
        extreme_spec(
            "PF91005.1",
            "IdrGiant",
            "sp|P91005|IDR_HUMAN",
            "Long disordered linker OS=Homo sapiens OX=9606 GN=IDR600 PE=1 SL=Nucleus",
            Some(9606),
            idr_600,
        ),
    ];
    specs.extend(build_topology_and_proline_extreme_specs());
    specs
}

fn build_topology_and_proline_extreme_specs() -> Vec<ExtremeRowSpec> {
    let tm_22 = parse_residues(&format!("{}{}", "L".repeat(22), "DDDDKKKK").repeat(22));
    let tm_70 = parse_residues(&format!("{}{}", "L".repeat(22), "DDDDKKKK").repeat(70));
    let cc_unit = format!("{}PPPPGGGGPPPPGGGG", "LEEKLEK".repeat(4));
    let cc_12 = parse_residues(&cc_unit.repeat(12));
    let cc_70 = parse_residues(&cc_unit.repeat(70));
    let mut high_a280 = Vec::with_capacity(120);
    high_a280.extend(std::iter::repeat_n(Residue::W, 40));
    high_a280.extend(std::iter::repeat_n(Residue::A, 80));
    let mut fmn2_like = Vec::with_capacity(1_722);
    for _ in 0..310 {
        fmn2_like.extend_from_slice(&[Residue::P, Residue::A, Residue::G, Residue::S, Residue::T]);
    }
    fmn2_like.extend(std::iter::repeat_n(Residue::A, 172));

    vec![
        extreme_spec(
            "PF91006.1",
            "TmTwenty",
            "sp|P91006|TM22_HUMAN",
            "Multi-pass channel EC=2.7.1.21 OS=Homo sapiens OX=9606 GN=TM22 PE=1 SL=Cell membrane",
            Some(9606),
            tm_22,
        ),
        extreme_spec(
            "PF91007.1",
            "TmSeventy",
            "sp|P91007|TM70_DANRE",
            "Hyper-transmembrane array OS=Danio rerio OX=7955 GN=TM70 PE=2 SL=Cell membrane",
            Some(7955),
            tm_70,
        ),
        extreme_spec(
            "PF91008.1",
            "CcTwelve",
            "sp|P91008|CC12_HUMAN",
            "Coiled-coil scaffold OS=Homo sapiens OX=9606 GN=CC12 PE=1 SL=Cytoplasm",
            Some(9606),
            cc_12,
        ),
        extreme_spec(
            "PF91009.1",
            "CcSeventy",
            "sp|P91009|CC70_MOUSE",
            "Giant coiled-coil rod OS=Mus musculus OX=10090 GN=CC70 PE=3 SL=Cytoplasm",
            Some(10090),
            cc_70,
        ),
        extreme_spec(
            "PF91010.1",
            "HighA280",
            "sp|P91010|TRP_ECOLI",
            "Tryptophan-rich enzyme EC=1.1.1.1 OS=Escherichia coli OX=562 GN=TRP40 PE=1 SL=Periplasm",
            Some(562),
            high_a280,
        ),
        extreme_spec(
            "PF91011.1",
            "ForminPro",
            "sp|Q9NZ56|FMN2_HUMAN",
            "Formin-2 proline-rich FH1 OS=Homo sapiens OX=9606 GN=FMN2 PE=1 SL=Cytoplasm",
            Some(9606),
            fmn2_like,
        ),
    ]
}

fn build_hydro_and_utf8_specs() -> Vec<ExtremeRowSpec> {
    // Exact 19-aa Kyte-Doolittle tenths sums 301..=304 flanked by acidic D/E barriers:
    // 14*A(18) + 3*M(19) + 2*G(-4) = 301 -> +1 per A->M swap up to 304.
    let mut specs = Vec::new();
    for (idx, m_cnt) in [3usize, 4, 5, 6].into_iter().enumerate() {
        let a_cnt = 17 - m_cnt;
        let tenths = 301 + idx;
        let core = format!(
            "DDDDDD{}{}{}EEEEEE",
            "A".repeat(a_cnt),
            "M".repeat(m_cnt),
            "GG"
        );
        specs.push(ExtremeRowSpec {
            fam_ac: format!("PF9102{idx}.1"),
            fam_id: format!("HydroT{tenths}"),
            acc: format!("sp|P9102{idx}|HYD{tenths}_HUMAN"),
            desc: format!("Hydropathy tenths {tenths} OS=Homo sapiens OX=9606 GN=HYD{tenths} PE=1"),
            tax: Some(9606),
            termini: SequenceTermini::BOTH_INTACT,
            residues: parse_residues(&core),
        });
    }
    // `("VXX") * 20` X-interspersed hydrophobic stretch verifying Hessa vs KD19 independence
    specs.push(ExtremeRowSpec {
        fam_ac: "PF91024.1".to_owned(),
        fam_id: "HydroVxx".to_owned(),
        acc: "tr|P91024|VXX_ECOLI".to_owned(),
        desc: "X-interspersed Val stretch OS=Escherichia coli OX=562 GN=VXX1 PE=4".to_owned(),
        tax: Some(562),
        termini: SequenceTermini::BOTH_INTACT,
        residues: parse_residues(&"VXX".repeat(20)),
    });
    // Unannotated NULL tax_id + PE=0 rows
    specs.push(ExtremeRowSpec {
        fam_ac: "PF91025.1".to_owned(),
        fam_id: "NullTaxPe0".to_owned(),
        acc: "tr|P91025|UNANN_NULL".to_owned(),
        desc: "Unannotated peptide with no tax or PE".to_owned(),
        tax: None,
        termini: SequenceTermini::NONE,
        residues: parse_residues("ACDEFGHIKLMNPQRSTVWYCKCKKDEL"),
    });
    specs.push(ExtremeRowSpec {
        fam_ac: "PF91026.1".to_owned(),
        fam_id: "NullTaxPe0B".to_owned(),
        acc: "tr|P91026|UNANN_NULL2".to_owned(),
        desc: "Second unannotated orphan peptide".to_owned(),
        tax: None,
        termini: SequenceTermini::INTACT_N,
        residues: parse_residues("MKTGGSACDEFGHIKLMNPQRSTVWY"),
    });
    // Multi-byte UTF-8 metadata rows (`€`, `α`, `β`, `é`) in gene/species/ec/description/family.
    // Use dedicated tax_ids (`999_901`, `999_902`) so `tax_organism_names` indexes their UTF-8 `OS=`.
    specs.push(ExtremeRowSpec {
        fam_ac: "PF91027_α€βé.1".to_owned(),
        fam_id: "Fam_α€βé".to_owned(),
        acc: "sp|P91027|UTF8_HUMAN".to_owned(),
        desc: "Enzyme α-subunit € β-fold é EC=2.7.€ OS=Homo α-sapiens éβ OX=999901 GN=αKIN€ PE=1"
            .to_owned(),
        tax: Some(999_901),
        termini: SequenceTermini::BOTH_INTACT,
        residues: parse_residues("MKTACDEFGHIKLMNPQRSTVWYCKCKACDEFGHIKDEL"),
    });
    specs.push(ExtremeRowSpec {
        fam_ac: "PF91028_βé€.1".to_owned(),
        fam_id: "Fam_βé€".to_owned(),
        acc: "tr|P91028|UTF8_ARATH".to_owned(),
        desc: "Plant β-protease € é α-chain EC=3.4.21.1 OS=Arabidopsis β-thaliana OX=999902 GN=βPROé PE=2"
            .to_owned(),
        tax: Some(999_902),
        termini: SequenceTermini::BOTH_INTACT,
        residues: parse_residues("MKTGGGGCCDDDEEEKKKRRRWWWYYYFFFPPPAAAKDEL"),
    });
    // Exact near-boundary MwDa rows straddling 655_350 Da (approx 5_900 aa and 6_100 aa)
    let mw_below = parse_residues(&"ACDEFGHIKLMNPQRSTVWY".repeat(280)); // ~615 kDa (< 655_350)
    let mw_above = parse_residues(&"ACDEFGHIKLMNPQRSTVWY".repeat(310)); // ~680 kDa (> 655_350)
    specs.push(ExtremeRowSpec {
        fam_ac: "PF91029.1".to_owned(),
        fam_id: "MwBelow655k".to_owned(),
        acc: "sp|P91029|MWLO_HUMAN".to_owned(),
        desc: "Just below 655kDa threshold OS=Homo sapiens OX=9606 GN=MWLO PE=1".to_owned(),
        tax: Some(9606),
        termini: SequenceTermini::BOTH_INTACT,
        residues: mw_below,
    });
    specs.push(ExtremeRowSpec {
        fam_ac: "PF91030.1".to_owned(),
        fam_id: "MwAbove655k".to_owned(),
        acc: "sp|P91030|MWHI_HUMAN".to_owned(),
        desc: "Just above 655kDa threshold OS=Homo sapiens OX=9606 GN=MWHI PE=1".to_owned(),
        tax: Some(9606),
        termini: SequenceTermini::BOTH_INTACT,
        residues: mw_above,
    });
    specs
}

fn push_centroid_len_mismatch_clusters(writer: &mut VaultWriter) -> anyhow::Result<()> {
    // Cluster where centroid_len = 240 (>= 200) and aligned members have seq_len = 160 & 180 (< 190).
    let cent_240 = parse_residues(&"ACDEFGHIKLMNPQRSTVWY".repeat(12));
    let mem_c = IngestMember::centroid(
        "sp|P91040|CLEN_HUMAN".to_owned(),
        "Long centroid EC=2.7.11.1 OS=Homo sapiens OX=9606 GN=CLEN1 PE=1".to_owned(),
        TaxId::new(9606),
        240,
    );
    let d160 = SequenceDelta {
        start_pos: 0,
        ops: vec![DeltaOp::Match {
            len: NonZeroU16::new(160).ok_or_else(|| anyhow::anyhow!("nonzero"))?,
        }],
    };
    let d180 = SequenceDelta {
        start_pos: 0,
        ops: vec![DeltaOp::Match {
            len: NonZeroU16::new(180).ok_or_else(|| anyhow::anyhow!("nonzero"))?,
        }],
    };
    let m1 = IngestMember::aligned_member(
        "tr|P91041|CLEN_MOUSE".to_owned(),
        "Shorter homolog 160 OS=Mus musculus OX=10090 GN=CLEN1 PE=2".to_owned(),
        TaxId::new(10090),
        160,
        92,
        67,
        d160,
    );
    let m2 = IngestMember::aligned_member(
        "tr|P91042|CLEN_RAT".to_owned(),
        "Shorter homolog 180 OS=Rattus norvegicus OX=10116 PE=3".to_owned(),
        TaxId::new(10116),
        180,
        88,
        75,
        d180,
    );
    writer.add_cluster(IngestCluster {
        family_accession: "PF91040.1".to_owned(),
        family_id_name: "CentMismatch".to_owned(),
        col_entropy_bins: vec![EntropyBin::Conserved; 240],
        centroid: cent_240,
        members: vec![mem_c, m1, m2],
    })?;
    Ok(())
}

fn push_diverse_background_clusters(writer: &mut VaultWriter, count: usize) -> anyhow::Result<()> {
    let palettes: &[(&str, &str, u32, &str, &str)] = &[
        (
            "ACDEFGHIKLMNPQRSTVWY",
            "Homo sapiens",
            9606,
            "EC=2.7.11.1",
            "KIN",
        ),
        (
            "IVLFMVWAILVFMVWAILV",
            "Mus musculus",
            10090,
            "EC=1.1.1.1",
            "HYD",
        ),
        (
            "DEDEDEDEAAAAEDEDEDE",
            "Escherichia coli",
            562,
            "EC=3.4.21.1",
            "ACD",
        ),
        (
            "KRKRKRKRAAAAKRKRKRK",
            "Danio rerio",
            7955,
            "EC=2.7.1.21",
            "BAS",
        ),
        (
            "CKCKAAAACCGGPPWWYYFF",
            "Arabidopsis thaliana",
            3702,
            "EC=4.2.1.1",
            "CYS",
        ),
        (
            "PPPPGGGGSSSSPPPPTTTT",
            "Homo sapiens",
            9606,
            "EC=2.7.11.2",
            "PRO",
        ),
    ];
    let termini_cycle = [
        SequenceTermini::BOTH_INTACT,
        SequenceTermini::INTACT_N,
        SequenceTermini::INTACT_C,
        SequenceTermini::NONE,
    ];
    for idx in 0..count {
        let (base, org, tax, ec, gpre) = palettes[idx % palettes.len()];
        let reps = 1 + (idx % 6);
        let mut s = base.repeat(reps);
        if idx % 3 == 0 {
            s.insert_str(0, "MKT");
        }
        if idx % 4 == 0 {
            s.push_str("KDEL");
        }
        let residues = parse_residues(&s);
        let slen = u16::try_from(residues.len())?;
        let reviewed = idx % 2 == 0;
        let pe = 1 + (idx % 5);
        let acc = if reviewed {
            format!("sp|Q9{idx:04}|BG{idx:03}_HUMAN")
        } else {
            format!("tr|A0{idx:04}|BG{idx:03}_ORG")
        };
        let desc = format!("Background {gpre}{idx} {ec} OS={org} OX={tax} GN={gpre}{idx} PE={pe}");
        let tax_opt = if idx % 19 == 0 { None } else { TaxId::new(tax) };
        let mem = IngestMember::centroid(acc, desc, tax_opt, slen)
            .with_termini(termini_cycle[idx % termini_cycle.len()]);
        writer.add_cluster(IngestCluster {
            family_accession: format!("PF92{:03}.1", idx % 24),
            family_id_name: format!("BgFam{:02}", idx % 24),
            col_entropy_bins: vec![EntropyBin::Conserved; residues.len()],
            centroid: residues,
            members: vec![mem],
        })?;
    }
    Ok(())
}

/// Builds the deterministic ~170-sequence biological-extremes `.pvault` corpus and a twin
/// CRC-valid legacy pre-`PVOVF1` vault inside `dir`.
pub fn build_biological_extremes_corpus(dir: &Path) -> anyhow::Result<BiologicalExtremesCorpus> {
    let pvovf1_path = dir.join("bio_extremes_pvovf1.pvault");
    let legacy_path = dir.join("bio_extremes_legacy.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);

    let mut extreme_dtos = Vec::new();
    let mut idr_row_val = 0u16;
    for (idx, spec) in build_core_extreme_specs().into_iter().enumerate() {
        if idx == 4 {
            idr_row_val =
                longest_idr_seg20(PolypeptideSlice::with_termini(&spec.residues, spec.termini));
        }
        let dto = push_singleton_cluster(&mut writer, spec)?;
        extreme_dtos.push(dto);
    }
    verify_core_extremes(&extreme_dtos, idr_row_val)?;

    for spec in build_hydro_and_utf8_specs() {
        let _ = push_singleton_cluster(&mut writer, spec)?;
    }
    push_centroid_len_mismatch_clusters(&mut writer)?;
    push_diverse_background_clusters(&mut writer, 150)?;

    writer.finish(&pvovf1_path)?;
    strip_pvovf1_tail(&pvovf1_path, &legacy_path)?;

    let pvovf1_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pvovf1_path)?)?);
    let legacy_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&legacy_path)?)?);
    if pvovf1_reader
        .index_view()
        .soa_biophys()
        .and_then(|s| s.overflow())
        .is_none()
    {
        anyhow::bail!("biological-extremes PVOVF1 vault must contain an overflow table");
    }
    if legacy_reader
        .index_view()
        .soa_biophys()
        .and_then(|s| s.overflow())
        .is_some()
    {
        anyhow::bail!("legacy biological-extremes vault must have overflow() == None");
    }
    Ok(BiologicalExtremesCorpus {
        pvovf1_reader,
        legacy_reader,
    })
}

fn verify_core_extremes(dtos: &[BiophysicsSummaryDto], max_idr_seen: u16) -> anyhow::Result<()> {
    if dtos.len() < 11 {
        anyhow::bail!("expected 11 core biological-extreme rows");
    }
    if dtos[0].mw_da <= 1_400_000.0 {
        anyhow::bail!("giant protein mw_da={} must exceed 1.4 MDa", dtos[0].mw_da);
    }
    if dtos[1].cys_count < 300 || dtos[1].pro_count < 400 || dtos[1].trp_tyr_count < 300 {
        anyhow::bail!(
            "multi-overflow counters too low: cys={} pro={} trp_tyr={}",
            dtos[1].cys_count,
            dtos[1].pro_count,
            dtos[1].trp_tyr_count
        );
    }
    if dtos[2].net_charge_ph74 > -150.0 || dtos[3].net_charge_ph74 < 120.0 {
        anyhow::bail!(
            "charge extremes not met: acidic={} basic={}",
            dtos[2].net_charge_ph74,
            dtos[3].net_charge_ph74
        );
    }
    if max_idr_seen < 600 {
        anyhow::bail!("expected longest_idr >= 600, got {max_idr_seen}");
    }
    if dtos[5].tm_helices < 20 || dtos[6].tm_helices < 70 {
        anyhow::bail!(
            "TM helix extremes not met: tm20={} tm70={}",
            dtos[5].tm_helices,
            dtos[6].tm_helices
        );
    }
    if dtos[7].coiled_coils < 10 || dtos[8].coiled_coils < 70 {
        anyhow::bail!(
            "coiled-coil extremes not met: cc10={} cc70={}",
            dtos[7].coiled_coils,
            dtos[8].coiled_coils
        );
    }
    if dtos[9].a280_01pct < 8.5 {
        anyhow::bail!("expected a280_01pct >= 8.5, got {}", dtos[9].a280_01pct);
    }
    if dtos[10].pro_count != 310 || !(17.0..=19.0).contains(&dtos[10].pro_pct) {
        anyhow::bail!(
            "FMN2-like proline extreme not met: pro={} pro_pct={}",
            dtos[10].pro_count,
            dtos[10].pro_pct
        );
    }
    Ok(())
}

/// Builds a 2-vault federated test pair where Vault 1 (`pfam_reader`) carries a populated
/// `PVDOM23` `.pdom` sidecar and Vault 2 (`unannotated_reader`) has zero families
/// (`domain_sidecar().is_none() && metadata().family_count() == 0`) so `INV-FED-ARCH-PARTIAL-7`
/// Kleene 3-valued logic is guaranteed active.
pub fn build_federated_pdom_pair(dir: &Path) -> anyhow::Result<FederatedPdomPairFixture> {
    let sto_pfam = concat!(
        "# STOCKHOLM 1.0\n#=GF ID SH2\n#=GF AC PF00017.1\n",
        "#=GS P00519/1-24 DE Abl SH2 OS=Homo sapiens OX=9606\n",
        "#=GS P12931/50-74 DE Src SH2 OS=Homo sapiens OX=9606\n",
        "P00519/1-24  MKTACDEFGHIKLMNPQRSTCKCK\n",
        "P12931/50-74 MKTACDEFGHIKLMNPQRSTVWYA\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID SH3_1\n#=GF AC PF00018.1\n",
        "#=GS P12931/1-24 DE Src SH3 OS=Homo sapiens OX=9606\n",
        "P12931/1-24  MKTGGGGCKCKACDEFGHIKLMNP\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.1\n",
        "#=GS P00519/35-65 DE Abl Kinase OS=Homo sapiens OX=9606\n",
        "#=GS P12931/85-115 DE Src Kinase OS=Mus musculus OX=10090\n",
        "#=GS Q90001/1-30 DE Orphan Kinase OS=Escherichia coli OX=562\n",
        "P00519/35-65  ACDEFGHIKLMNPQRSTVWYACDEFGKDEL\n",
        "P12931/85-115 ACDEFGHIKLMNPQRSTVWYCKCKFGKDEL\n",
        "Q90001/1-30   IVLFMVWAILVFMVWAILVFMVWAILVKDL\n//\n",
        "# STOCKHOLM 1.0\n#=GF ID OtherDom\n#=GF AC PF00999.1\n",
        "#=GS Q90002/1-40 DE Other domain OS=Homo sapiens OX=9606\n",
        "Q90002/1-40   DEDEDEDEAAAAEDEDEDEDEAAAAACDEFGHIKLMNPQR\n//\n"
    );
    let pfam_path = dir.join("fed_pair_pfam.pvault");
    let mut wp =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto_pfam.as_bytes()), |c| {
        let tiers = vec![PfamTier::Seed as u8; c.members.len()];
        wp.add_cluster_with_tiers(c, &tiers)
    })?;
    wp.finish(&pfam_path)?;

    let unann_path = dir.join("fed_pair_unann.pvault");
    let mut wu = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(VaultEntityKind::FullLengthProtein);
    for (acc, tax, seq_str) in [
        ("UNANN_01", 9606u32, "MKTACDEFGHIKLMNPQRSTCKCKKDEL"),
        ("UNANN_02", 10090, "IVLFMVWAILVFMVWAILVFMVWAILV"),
        ("UNANN_03", 562, "DEDEDEDEAAAAEDEDEDEDEAAAA"),
        ("UNANN_04", 9606, "KRKRKRKRAAAAKRKRKRKCKCK"),
    ] {
        let residues = parse_residues(seq_str);
        let slen = u16::try_from(residues.len())?;
        wu.add_cluster(IngestCluster {
            family_accession: String::new(),
            family_id_name: String::new(),
            centroid: residues,
            col_entropy_bins: Vec::new(),
            members: vec![IngestMember::centroid(
                acc.to_owned(),
                format!("Unannotated {acc} OX={tax}"),
                TaxId::new(tax),
                slen,
            )],
        })?;
    }
    wu.finish(&unann_path)?;

    let pfam_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path)?)?);
    let unannotated_reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&unann_path)?)?);
    if pfam_reader.domain_sidecar().is_none() {
        anyhow::bail!("pfam_reader must carry a PVDOM23 .pdom sidecar");
    }
    if unannotated_reader.domain_sidecar().is_some()
        || unannotated_reader.metadata().family_count() != 0
    {
        anyhow::bail!(
            "unannotated_reader must have domain_sidecar() == None and family_count() == 0"
        );
    }
    Ok(FederatedPdomPairFixture {
        pfam_reader,
        unannotated_reader,
    })
}
