//! Wave 4 Surgical & Architectural Polish Regression Suite:
//! 1. `FLZ1` / `FLZ13` Core Anchor Protection (`INV-WAVE4-CORE-ANCHOR-UNION-1`)
//! 2. 3D-Corroborated Apo-Metal Cysteine Masking & Unfolded Negative Control (`INV-WAVE4-APO-METAL-CYS-MASK-2`)
//! 3. Calibrated $\beta = 0.60$ Clade Log-Odds Tolerance & Active-Site Guards (`INV-WAVE4-CLADE-LOG-ODDS-TOLERANCE-3`)
//! 4. Hoisted `PrecomputedChainSpine`, `TERMINAL_BOUNDARY_CAP_PASS` Suppression & `IdrLocusKind` Coherence
//!    (`INV-WAVE4-DIAG-CROP-COHERENCE-5`, `INV-WAVE4-SPINE-DAG-6`).

use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_audit::{ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::{ConstructCompartmentIntent, ConstructPreFlightStatus};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, ClusterId, ConstructDefect, QueryCol0, Residue, StructureSource,
    TaxId, TopologyMode,
};
use pvault_query::reader::{
    CladeConservationProfile, ClusterSelector, ColumnConservationStats, ConstructViolationEvalSpec,
    FoldabilityTier, VaultReader, ViolationSeverityTier, evaluate_construct_domain_violations,
};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

const TPS11_SEQ: &str = concat!(
    "MSPESWKDQLSLVSADDYRIMGRNRIPNAVTKLSGLETDDPNGGAWVTKPKRIVVSNQLP",
    "LRAHRDISSNKWCFEFDNDSLYLQLKDGFPPETEVVYVGSLNADVLPSEQEDVSQFLLEK",
    "FQCVPTFLPSDLLNKYYHGFCKHYLWPIFHYLLPMTQAQGSLFDRSNWRAYTTVNKIFAD",
    "KIFEVLNPDDDYVWIHDYHLMILPTFLRNRFHRIKLGIFLHSPFPSSEIYRTLPVRDEIL",
    "KGFLNCDLVGFHTFDYARHFLSCCSRMLGLDYESKRGYIGLEYFGRTVSIKILPVGIHMG",
    "QIESIKASEKTAEKVKRLRERFKGNIVMLGVDDLDMFKGISLKFWAMGQLLEQNEELRGK",
    "VVLVQITNPARSSGKDVQDVEKQINLIADEINSKFGRPGGYKPIVFINGPVSTLDKVAYY",
    "AISECVVVNAVRDGMNLVPYKYTVTRQGSPALDAALGFGEDDVRKSVIIVSEFIGCSPSL",
    "SGAIRVNPWNIDAVTNAMSSAMTMSDKEKNLRHQKHHKYISSHNVAYWARSYDQDLQRAC",
    "KDHYNKRFWGVGFGLFFKVVALDPNFRRLCGETIVPAYRRSSSRLILLDYDGTMMDQDTL",
    "DKRPSDDLISLLNRLCDDPSNLVFIVSGRGKDPLSKWFDSCPNLGISAEHGYFTRWNSNS",
    "PWETSELPADLSWKKIAKPVMNHYMEATDGSFIEEKESAMVWHHQEADHSFGSWQAKELL",
    "DHLESVLTNEPVVVKRGQHIVEVKPQGVSKGKVVEHLIATMRNTKGKRPDFLLCIGDDRS",
    "DEDMFDSIVKHQDVSSIGLEEVFACTVGQKPSKAKYYLDDTPSVIKMLEWLASASDGSKH",
    "EQQKKQSKFTFQQPMGQCRKKA"
);

const KINB2_SEQ: &str = concat!(
    "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP",
    "LMFAPQVPVLPLQRPDEIHIPNPSWMQSPSSLYEEASNEQGIPTMITWCHGGKEIAVEGS",
    "WDNWKTRSRLQRSGKDFTIMKVLPSGVYEYRFIVDGQWRHAPELPLARDDAGNTFNILDL",
    "QDYVPEDIQSISGFEPPQSPENSYSNLLLGAEDYSKEPPVVPPHLQMTLLNLPAANPDIP",
    "SPLPRPQHVILNHLYMQKGKSGPSVVALGSTHRFLAKYVTVVLYKSLQR"
);

const KINB3_SEQ: &str = concat!(
    "MNSQNPDDHEDTTVVGFEVPVSPVSSYNNVYSSTEDETRDPPAVPPHLQHSLLGNQGSME",
    "LAYAPQNVVLNHLYIENRDAPRSVVALGFSHRFRTKFVTVVIYKPVQRRGSANV"
);

const KIN10_SEQ: &str = concat!(
    "MDGSGTGSRSGVESILPNYKLGRTLGIGSFGRVKIAEHALTGHKVAIKILNRRKIKNMEM",
    "EEKVRREIKILRLFMHPHIIRLYEVIETPTDIYLVMEYVNSGELFDYIVEKGRLQEDEAR",
    "NFFQQIISGVEYCHRNMVVHRDLKPENLLLDSKCNVKIADFGLSNIMRDGHFLKTSCGSP",
    "NYAAPEVISGKLYAGPEVDVWSCGVILYALLCGTLPFDDENIPNLFKKIKGGIYTLPSHL",
    "SPGARDLIPRMLVVDPMKRVTIPEIRQHPWFQAHLPRYLAVPPPDTVQQAKKIDEEILQE",
    "VINMGFDRNHLIESLRNRTQNDGTVTYYLILDNRFRASSGYLGAEFQETMEGTPRMHPAE",
    "SVASPVSHRLPGLMEYQGVGLRSQYPVERKWALGLQSRAHPREIMTEVLKALQDLNVCWK",
    "KIGHYNMKCRWVPNSSADGMLSNSMHDNNYFGDESSIIENEAAVKSPNVVKFEIQLYKTR",
    "DDKYLLDLQRVQGPQFLFLDLCAAFLAQLRVL"
);

const FLZ1_SEQ: &str = concat!(
    "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS",
    "LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD",
    "TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA"
);

const FLZ13_SEQ: &str = concat!(
    "MILSKRPHLMIRKLSEMLVPRSRSAAIKPEEYTASPRSPLDLNFPSPVHSKRFGSGGVGL",
    "GIVAALEETSNGINRHDPVRYSGRFRCPEIDLSDEEYTYVTSPNGPTKVYYNDDGFELSE",
    "NDYRRVHKPMVTVDEPPVIERQSVRGPTEFLSSCCLCKKKLQGKDIYMYKGEMGFCSAEC",
    "RSVQIMNDERQEQCKTQVSRNADVLSSPYAAGQRLSAGVFVF"
);

const DAG1_HUMAN_SEQ: &str = concat!(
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

fn parse_aa(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn build_min_pvtax(dir: &Path) {
    let taxdump = dir.join("taxdump");
    std::fs::create_dir_all(&taxdump).expect("create taxdump");
    let nodes = concat!(
        "1\t|\t1\t|\tno rank\t|\n",
        "2759\t|\t1\t|\tsuperkingdom\t|\n",
        "3700\t|\t2759\t|\tfamily\t|\n",
        "3701\t|\t3700\t|\tgenus\t|\n",
        "3702\t|\t3701\t|\tspecies\t|\n",
        "9606\t|\t2759\t|\tspecies\t|\n",
    );
    let names = concat!(
        "1\t|\troot\t|\t\t|\tscientific name\t|\n",
        "2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n",
        "3700\t|\tBrassicaceae\t|\t\t|\tscientific name\t|\n",
        "3701\t|\tArabidopsis\t|\t\t|\tscientific name\t|\n",
        "3702\t|\tArabidopsis thaliana\t|\t\t|\tscientific name\t|\n",
        "9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
    );
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes");
    std::fs::write(taxdump.join("names.dmp"), names).expect("names");
    let src = TaxonomyInputSource::detect(&taxdump).expect("detect");
    TaxPvtaxBuilder::build_to_file(&src, &dir.join("tax.pvtax"), "2026_03").expect("pvtax");
}

fn compact_hairpin_turn_angles() -> [(f32, f32, f32); 3] {
    use std::sync::OnceLock;
    static TURN: OnceLock<[(f32, f32, f32); 3]> = OnceLock::new();
    *TURN.get_or_init(|| {
        let probe = vec![Residue::A; 53];
        let base = (-60.0_f32.to_radians(), -45.0_f32.to_radians(), PI);
        let grid = [-120.0_f32, -90.0, -60.0, 0.0, 60.0, 90.0, 120.0];
        let mut best_turn = [base; 3];
        let mut best_contacts = 0usize;
        for &phi1 in &grid {
            for &psi1 in &grid {
                for &phi2 in &grid {
                    for &psi2 in &grid {
                        let mut angles = vec![base; probe.len()];
                        angles[25] = (phi1.to_radians(), psi1.to_radians(), PI);
                        angles[26] = (phi2.to_radians(), psi2.to_radians(), PI);
                        angles[27] = (phi1.to_radians(), (-psi2).to_radians(), PI);
                        let cand = synthesize_ideal_backbone(&probe, &angles);
                        let mut min_d2 = f32::INFINITY;
                        let mut contacts = 0usize;
                        for i in 2..24 {
                            for j in 29..51 {
                                let d = dist3(cand[i].ca, cand[j].ca);
                                min_d2 = min_d2.min(d * d);
                                if d <= 8.0 {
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

fn fill_compact_globular_span(angles: &mut [(f32, f32, f32)], start: usize, end: usize) {
    let end = end.min(angles.len());
    if end <= start {
        return;
    }
    let helix = (-58.0_f32.to_radians(), -47.0_f32.to_radians(), PI);
    for a in &mut angles[start..end] {
        *a = helix;
    }
    let span_len = end - start;
    if span_len < 30 {
        return;
    }
    let turn = compact_hairpin_turn_angles();
    let stride = if span_len < 50 { span_len / 2 } else { 22 };
    let mut pos = start + stride;
    while pos + 8 < end {
        angles[pos] = turn[0];
        angles[pos + 1] = turn[1];
        angles[pos + 2] = turn[2];
        pos += stride + 3;
    }
}

fn compact_angles_outside_ext_ranges(
    len: usize,
    ext_ranges: &[(usize, usize)],
) -> Vec<(f32, f32, f32)> {
    let ext = (-135.0_f32.to_radians(), 135.0_f32.to_radians(), PI);
    let mut is_ext = vec![false; len];
    for &(lo, hi) in ext_ranges {
        let s = lo.min(len);
        let e = hi.min(len);
        is_ext[s..e].fill(true);
    }
    let mut angles = vec![ext; len];
    let mut i = 0usize;
    while i < len {
        if is_ext[i] {
            i += 1;
            continue;
        }
        let s = i;
        while i < len && !is_ext[i] {
            i += 1;
        }
        fill_compact_globular_span(&mut angles, s, i);
    }
    angles
}

/// Synthesizes a covalently continuous Engh & Huber backbone whose N-knuckle (`n_knuckle_1based`)
/// and C-knuckle (`c_knuckle_1based`) form an apo-relaxed antiparallel hairpin (`7.0 Å <= min d(Cb, Cb) <= 10.8 Å`)
/// without collapsing into a tight holo (`<= 4.8 Å` centroid) clique, while flanking tails stay solvent-exposed.
fn synthesize_apo_znf_backbone(
    res: &[Residue],
    n_knuckle_1based: &[u16],
    c_knuckle_1based: &[u16],
) -> Vec<BackboneResidueAtoms> {
    let n_lo = usize::from(n_knuckle_1based[0]).saturating_sub(4).min(75);
    let mut base_angles = vec![(-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI); res.len()];
    // Fold an N-terminal globular domain so the unannotated scaffold satisfies GlobularCompact
    // while keeping non-ZnF cysteines (e.g. C87, C194) and the apo-relaxed ZnF knuckle exposed.
    fill_compact_globular_span(&mut base_angles, 0, n_lo);
    let n_mid = usize::from(n_knuckle_1based[n_knuckle_1based.len() - 1]) - 1;
    let c_mid = usize::from(c_knuckle_1based[0]) - 1;
    let turn_center = usize::midpoint(n_mid, c_mid);

    let phi_grid_deg = [-90.0_f32, -60.0, 60.0, 80.0, -120.0];
    let psi_grid_deg = [-30.0_f32, 0.0, 30.0, -120.0, 120.0];
    for &phi1 in &phi_grid_deg {
        for &psi1 in &psi_grid_deg {
            for &phi2 in &phi_grid_deg {
                for &psi2 in &psi_grid_deg {
                    let mut angles = base_angles.clone();
                    angles[turn_center - 1] = (phi1.to_radians(), psi1.to_radians(), PI);
                    angles[turn_center] = (phi2.to_radians(), psi2.to_radians(), PI);
                    angles[turn_center + 1] = (phi1.to_radians(), (-psi2).to_radians(), PI);
                    let cand = synthesize_ideal_backbone(res, &angles);
                    let mut min_cb = f32::INFINITY;
                    for &ni in n_knuckle_1based {
                        for &cj in c_knuckle_1based {
                            let d =
                                dist3(cand[usize::from(ni) - 1].cb, cand[usize::from(cj) - 1].cb);
                            min_cb = min_cb.min(d);
                        }
                    }
                    let holo_spans =
                        pvault_3d::detect_3d_metal_and_disulfide_anchor_spans(&cand, res, None);
                    if (7.2..=10.6).contains(&min_cb) && holo_spans.0.is_empty() {
                        return cand;
                    }
                }
            }
        }
    }
    panic!("failed to synthesize apo-relaxed ZnF hairpin within [7.2, 10.6] Å");
}

fn push_p3d_chain(
    writer: &mut StructureVaultWriter,
    accession: &str,
    secondary: Option<&str>,
    residues: Vec<Residue>,
    atoms0: &[BackboneResidueAtoms],
) {
    let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap();
    let frame0 = AnchoredTorsionFrame::from_cartesian(&residues, atoms0, None).unwrap();
    let states_3di = extract_3di_sequence(atoms0);
    writer
        .add_chain(P3dChainInput {
            accession: accession.to_owned(),
            secondary_accession: secondary.map(str::to_owned),
            description: accession.to_owned(),
            tax_id: TaxId::new(3702),
            residues,
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 88,
            col1_worst_quality_q: 82,
            states_3di,
            state0_frame: frame0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add p3d chain");
}

fn build_wave4_arath_6chain_service(dir: &Path) -> VaultService<LocalMmapStorage> {
    build_min_pvtax(dir);
    let vault_path = dir.join("wave4_arath.pvault");
    let p3d_path = dir.join("structures.p3d");

    // In SnRK1_Beta, set column 276 (which aligns to KINB3's Thr95: `...GFSHRFR[T95]KFV...` vs
    // `...GSTHRFL[A276->S276]KYV...`) to 100% 'S' across 6 orthologs AND mutate KINB3's C-terminal
    // V114->A in the vault row so query KINB3_SEQ exercises `!is_exact_vault_member` with `H_emp = 0.00 bits`!
    let mut kinb2_ser_clade = KINB2_SEQ.as_bytes().to_vec();
    kinb2_ser_clade[275] = b'S';
    let kinb2_ser_str = String::from_utf8(kinb2_ser_clade).unwrap();
    let kinb2_pad = format!("{kinb2_ser_str}......");

    let mut kinb3_homolog = KINB3_SEQ[..113].to_owned();
    kinb3_homolog.push('A');
    // Mutate T95->S in the stored KINB3 homolog as well so the entire SnRK1_Beta clade column is 100% 'S' (`H_emp = 0.00`)!
    let mut kinb3_hom_bytes = kinb3_homolog.into_bytes();
    kinb3_hom_bytes[94] = b'S';
    let kinb3_hom_str = String::from_utf8(kinb3_hom_bytes).unwrap();
    let kinb3_gapped = format!(
        "{}{}----{}{}",
        "-".repeat(177),
        &kinb3_hom_str[..60],
        &kinb3_hom_str[60..108],
        kinb3_hom_str[108..].to_ascii_lowercase()
    );

    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID TPS11_Fam\n#=GF AC PF00982.1\n",
            "#=GS Q9ZV48/1-862 DE TPS11 TaxID=3702\n",
            "Q9ZV48/1-862 {tps11}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID SnRK1_Beta_Clade\n#=GF AC PF04739.1\n",
            "#=GS Q9SCY5/1-289 DE KINB2 TaxID=3702\n",
            "#=GS KINB2_B1/1-289 DE KINB2 orth1 TaxID=3701\n",
            "#=GS KINB2_B2/1-289 DE KINB2 orth2 TaxID=3700\n",
            "#=GS KINB3_HOM/1-114 DE KINB3 Ser95 homolog TaxID=3701\n",
            "Q9SCY5/1-289     {kinb2_pad}\n",
            "KINB2_B1/1-289   {kinb2_pad}\n",
            "KINB2_B2/1-289   {kinb2_pad}\n",
            "KINB3_HOM/1-114  {kinb3_gapped}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID KIN10_Fam\n#=GF AC PF00069.1\n",
            "#=GS Q38997/1-512 DE KIN10 TaxID=3702\n",
            "Q38997/1-512 {kin10}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID FLZ1_Fam\n#=GF AC PF04570.1\n",
            "#=GS Q9FGQ9/1-177 DE FLZ1 TaxID=3702\n",
            "Q9FGQ9/1-177 {flz1}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID FLZ13_Fam\n#=GF AC PF04570.2\n",
            "#=GS Q8GRN0/1-222 DE FLZ13 TaxID=3702\n",
            "Q8GRN0/1-222 {flz13}\n//\n"
        ),
        tps11 = TPS11_SEQ,
        kinb2_pad = kinb2_pad,
        kinb3_gapped = kinb3_gapped,
        kin10 = KIN10_SEQ,
        flz1 = FLZ1_SEQ,
        flz13 = FLZ13_SEQ,
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    let mut p3d_writer = StructureVaultWriter::new();
    for (acc, sec, seq_str) in [
        ("Q9ZV48/1-862", "Q9ZV48", TPS11_SEQ),
        ("Q9SCY5/1-289", "Q9SCY5", &kinb2_ser_str),
        ("Q38997/1-512", "Q38997", KIN10_SEQ),
    ] {
        let res = parse_aa(seq_str);
        let angles = compact_angles_outside_ext_ranges(res.len(), &[]);
        let atoms = synthesize_ideal_backbone(&res, &angles);
        push_p3d_chain(&mut p3d_writer, acc, Some(sec), res, &atoms);
    }

    let flz1_res = parse_aa(FLZ1_SEQ);
    let flz1_atoms = synthesize_apo_znf_backbone(&flz1_res, &[101, 104], &[124, 128]);
    push_p3d_chain(
        &mut p3d_writer,
        "Q9FGQ9/1-177",
        Some("Q9FGQ9"),
        flz1_res,
        &flz1_atoms,
    );

    let flz13_res = parse_aa(FLZ13_SEQ);
    let flz13_atoms = synthesize_apo_znf_backbone(&flz13_res, &[154, 155, 157], &[176, 180]);
    push_p3d_chain(
        &mut p3d_writer,
        "Q8GRN0/1-222",
        Some("Q8GRN0"),
        flz13_res,
        &flz13_atoms,
    );
    p3d_writer.finish(&p3d_path).unwrap();

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap(),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

fn assert_flz1_and_flz13_apo_metal_audit(rep: &pvault_audit::ConstructAuditReportDto) {
    let flz1 = &rep.chains[4];
    let (flz1_cp, flz1_buf, flz1_crop) = (
        flz1.cleavage_profile.as_ref().expect("cp"),
        flz1.buffer_audit.as_ref().expect("buf"),
        flz1.soluble_core_crop.as_ref().expect("crop"),
    );
    // In this uniform high-pLDDT (`quality_q = 100`) synthetic fixture, 1D IDR tail auto-cropping abstains (`1..=177`).
    assert_eq!(
        flz1_crop
            .recommended_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 177)),
        "Uniform high-pLDDT FLZ1 fixture must abstain from 1D IDR tail cropping, got {flz1_crop:?}"
    );
    let flz1_surf = flz1.surface_audit.as_ref().expect("FLZ1 3D surface audit");
    assert_eq!(flz1_surf.metal_coordinated_cysteines_count, 4);
    assert!(flz1_surf.exposed_free_cysteines.is_empty());
    assert_eq!(flz1_buf.non_titratable_cys_masked, 4);
    assert_eq!(flz1_cp.mature_pi.to_bits(), flz1_buf.active_pi.to_bits());
    assert_eq!(
        flz1_cp.mature_charge_ph74.to_bits(),
        flz1_buf.net_charge_ph74.to_bits()
    );
    assert_eq!(
        flz1.net_charge_ph74.expect("net_charge_ph74").to_bits(),
        flz1_cp.expressed_charge_ph74.to_bits()
    );
    assert!(
        flz1.cofactors.iter().any(|c| {
            c.label.contains("GATA")
                && c.provenance == pvault_audit::CofactorProvenance::Geometry3d
                && !c.verified_3d
        }),
        "FLZ1 3D-corroborated C4 ZnF must carry Geometry3d provenance (verified_3d: false), got {:?}",
        flz1.cofactors
    );
    assert!(
        !flz1
            .recommended_variants
            .iter()
            .any(|v| v.variant_id == "cys_scrubbed")
    );
    assert!(
        !rep.issues
            .iter()
            .any(|d| d.chain_id == Some(5) && d.code.as_str() == "EXPOSED_FREE_CYSTEINE_3D")
    );
    assert!(
        !rep.issues.iter().any(|d| d.chain_id == Some(5)
            && d.code.as_str() == "LONG_DISORDERED_SEGMENT"
            && d.severity == pvault_audit::AuditIssueSeverity::Warning),
        "Uniform/unannotated FLZ1 fixture without low-pLDDT 3D confirmation must not emit Warning LONG_DISORDERED_SEGMENT"
    );

    let flz13 = &rep.chains[5];
    let flz13_surf = flz13
        .surface_audit
        .as_ref()
        .expect("FLZ13 3D surface audit");
    assert_eq!(
        flz13_surf.metal_coordinated_cysteines_count, 4,
        "FLZ13 C4 ZnF must enforce tetrahedral valence K = 4 (not 5)"
    );
    let flz13_exp: Vec<u16> = flz13_surf
        .exposed_free_cysteines
        .iter()
        .map(|c| c.residue_1based.get())
        .collect();
    assert_eq!(flz13_exp.len(), 3);
    assert!(flz13_exp.contains(&87) && flz13_exp.contains(&194));
    assert!(
        flz13_exp.contains(&154) || flz13_exp.contains(&155),
        "Supernumerary SSCCLC cysteine must remain exposed as a free thiol: {flz13_exp:?}"
    );
    let flz13_cys_diag = rep
        .issues
        .iter()
        .find(|d| d.chain_id == Some(6) && d.code.as_str() == "EXPOSED_FREE_CYSTEINE_3D")
        .expect("FLZ13 EXPOSED_FREE_CYSTEINE_3D for C87, supernumerary SSCCLC Cys, & C194");
    assert!(
        flz13_cys_diag
            .message
            .contains("3 unpaired solvent-exposed")
    );
    assert!(flz13_cys_diag.message.contains("4 metal-coordinated Cys"));
}

#[test]
fn wave4_arath_6chain_complex_apo_znf_crop_cys_mask_and_kinb3_tolerance() {
    let dir = tempfile::tempdir().unwrap();
    let svc = build_wave4_arath_6chain_service(dir.path());

    let mut fasta = String::new();
    for (hdr, seq) in [
        ("sp|Q9ZV48|TPS11_ARATH OX=3702", TPS11_SEQ),
        ("sp|Q9SCY5|KINB2_ARATH OX=3702", KINB2_SEQ),
        ("sp|Q9ZUU8|KINB3_ARATH OX=3702", KINB3_SEQ),
        ("sp|Q38997|KIN10_ARATH OX=3702", KIN10_SEQ),
        ("sp|Q9FGQ9|FLZ1_ARATH OX=3702", FLZ1_SEQ),
        ("sp|Q8GRN0|FLZ13_ARATH OX=3702", FLZ13_SEQ),
    ] {
        let _ = writeln!(fasta, ">{hdr}\n{seq}");
    }

    let mut query = ConstructAuditQuery::new(&fasta);
    query.intent = ConstructCompartmentIntent::Cytosolic;
    let rep = svc.audit_construct(&query).expect("6-chain audit");

    assert_eq!(
        rep.error_count, 0,
        "Wild-type 6-chain ARATH complex must emit 0 Pre-Flight ERRORs, got issues: {:?}",
        rep.issues
    );
    assert_eq!(rep.status, ConstructPreFlightStatus::Warning);

    // KINB3 (Chain #3, index 2): Thr95 vs invariant 'S' clade column emits 0 ULTRACONSERVED_VIOLATIONs
    let kinb3 = &rep.chains[2];
    assert_ne!(kinb3.status, ConstructPreFlightStatus::Error);
    assert!(
        !rep.issues
            .iter()
            .any(|d| d.chain_id == Some(3) && d.code.as_str() == "ULTRACONSERVED_VIOLATION"),
        "KINB3 Thr95 vs 'S' must never emit ULTRACONSERVED_VIOLATION: {:?}",
        rep.issues
    );

    assert_flz1_and_flz13_apo_metal_audit(&rep);
}

#[test]
fn wave4_distant_unfolded_cxxc_3d_negative_control_rejects_apo_metal_mask() {
    let dir = tempfile::tempdir().unwrap();
    let vault_path = dir.path().join("unfolded_rod.pvault");
    let p3d_path = dir.path().join("structures.p3d");

    // Sequence matches 1D @gata_zinc_finger (`C-x(2)-C-x(19)-C-x(3)-C`), but its 3D `.p3d` structure
    // is a straight extended beta-rod (`(-135°, +135°, 180°)` -> cross-knuckle d(Cb, Cb) > 55 Å >> 11.50 Å)!
    let rod_seq = "AEKLAEKLGSCFLCKKPLGDNRDIYMYRGDTPFCSEECRQEQIERDEAKL";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID RodDecoy\n#=GF AC PF99991.1\n#=GS ROD1/1-50 DE TaxID=3702\nROD1/1-50 {rod_seq}\n//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    let rod_res = parse_aa(rod_seq);
    let ext_angles = vec![(-135.0 * PI / 180.0, 135.0 * PI / 180.0, PI); rod_res.len()];
    let ext_atoms = synthesize_ideal_backbone(&rod_res, &ext_angles);
    assert!(
        dist3(ext_atoms[13].cb, ext_atoms[33].cb) > 40.0,
        "Extended rod cross-knuckle Cb distance must exceed 40 Å"
    );
    let mut p3d_writer = StructureVaultWriter::new();
    push_p3d_chain(
        &mut p3d_writer,
        "ROD1/1-50",
        Some("ROD1"),
        rod_res,
        &ext_atoms,
    );
    p3d_writer.finish(&p3d_path).unwrap();

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap(),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d_reader);

    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&format!(">ROD1\n{rod_seq}\n")))
        .unwrap();
    let surf = rep.chains[0].surface_audit.as_ref().unwrap();
    assert_eq!(
        surf.metal_coordinated_cysteines_count, 0,
        "Unfolded distant CxxC..CxxC rod must NOT receive apo-metal Cys masking"
    );
    assert_eq!(surf.exposed_free_cysteines.len(), 4);
    assert!(
        rep.chains[0].cofactors.is_empty(),
        "3D-refuted unfolded CxxC..CxxC coincidence must suppress GATA cofactor hint, got {:?}",
        rep.chains[0].cofactors
    );

    // Tagged construct (`StrepII-TEV` N-terminal leader -> `atoms0.len() == 50 != residues.len() == 68`):
    // `AtomConstructProjection` maps the construct knuckles into `atoms0` and refutes the unfolded coincidence!
    let tagged_fasta = format!(">ROD1_StrepII_TEV\nMASWSHPQFEKENLYFQG{rod_seq}\n");
    let mut tagged_q = ConstructAuditQuery::new(&tagged_fasta);
    tagged_q.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(0).unwrap()));
    let tagged_rep = svc.audit_construct(&tagged_q).unwrap();
    assert!(
        tagged_rep.chains[0].cofactors.is_empty(),
        "Tagged construct (`atoms0.len() != residues.len()`) must STILL suppress 3D-refuted GATA cofactor hint, got {:?}",
        tagged_rep.chains[0].cofactors
    );
}

#[test]
fn wave4_unmodeled_partial_p3d_template_preserves_unrefuted_znf_anchor_and_cofactor_hint() {
    let dir = tempfile::tempdir().unwrap();
    let vault_path = dir.path().join("flz1_partial.pvault");
    let p3d_path = dir.path().join("structures.p3d");

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FLZ_Partial\n#=GF AC PF04570.1\n#=GS Q9FGQ9/1-177 DE TaxID=3702\nQ9FGQ9/1-177 {FLZ1_SEQ}\n//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    // Partial `.p3d` structure covering only residues 1..=60 (leaving the 101..=128 ZnF unmodeled)
    let partial_res = parse_aa(&FLZ1_SEQ[..60]);
    let angles = vec![(-75.0 * PI / 180.0, 145.0 * PI / 180.0, PI); partial_res.len()];
    let partial_atoms = synthesize_ideal_backbone(&partial_res, &angles);
    let mut p3d_writer = StructureVaultWriter::new();
    push_p3d_chain(
        &mut p3d_writer,
        "Q9FGQ9/1-60",
        Some("Q9FGQ9"),
        partial_res,
        &partial_atoms,
    );
    p3d_writer.finish(&p3d_path).unwrap();

    let pfam_path = dir.path().join("pfam_flz.pvault");
    let mut pfam_w = VaultWriter::new(TopologyMode::Monolithic)
        .with_entity_kind(pvault_core::types::VaultEntityKind::DomainSlice)
        .with_spool_dir(dir.path());
    let flz_dom = parse_aa(&FLZ1_SEQ[94..140]);
    pfam_w
        .add_cluster_with_tiers(
            pvault_storage::writer::IngestCluster {
                family_accession: "PF04570.1".to_owned(),
                family_id_name: "zf-FCS".to_owned(),
                centroid: flz_dom.clone(),
                col_entropy_bins: vec![pvault_core::types::EntropyBin::Conserved; flz_dom.len()],
                members: vec![pvault_storage::writer::IngestMember::centroid(
                    "Q9FGQ9/95-140".to_owned(),
                    "zf-FCS".to_owned(),
                    TaxId::new(3702),
                    u16::try_from(flz_dom.len()).unwrap(),
                )],
            },
            &[1u8],
        )
        .unwrap();
    pfam_w.finish(&pfam_path).unwrap();
    let pfam_reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pfam_path).unwrap()).unwrap());

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap(),
    );
    let svc = VaultService::new(reader)
        .with_structure_vault(p3d_reader)
        .with_domain_vaults(vec![pfam_reader]);

    let fasta = format!(">sp|Q9FGQ9|FLZ1_ARATH\n{FLZ1_SEQ}\n");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(0).unwrap()));
    let rep = svc.audit_construct(&q).unwrap();
    let ch = &rep.chains[0];
    assert!(!ch.soluble_core_crop.as_ref().expect("crop").crop_applied);
    assert_eq!(
        ch.soluble_core_crop
            .as_ref()
            .expect("crop")
            .recommended_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 177)),
        "Partial .p3d template leaving 61..=177 unmodeled must abstain from IDR cropping at 1..=177"
    );
    assert!(
        ch.cofactors
            .iter()
            .any(|h| h.label.contains("GATA") || h.label.contains("Zinc")),
        "Unmodeled ZnF outside partial .p3d template must NOT have its cofactor hint falsely suppressed, got {:?}",
        ch.cofactors
    );
}

fn build_synthetic_clade_profile(
    centroid: &[Residue],
    neff: f32,
    col_override: Option<(usize, &[(Residue, u32)])>,
) -> CladeConservationProfile {
    let columns: Vec<ColumnConservationStats> = centroid
        .iter()
        .enumerate()
        .map(|(c, &dom)| {
            let mut counts = [0u32; Residue::COUNT];
            let mut non_gap = 40u32;
            if let Some((ovr_col, pairs)) = col_override
                && c == ovr_col
            {
                non_gap = 0;
                for &(r, cnt) in pairs {
                    counts[r.as_usize()] = cnt;
                    non_gap += cnt;
                }
            } else {
                counts[dom.as_usize()] = 40;
            }
            ColumnConservationStats::from_counts(
                CentroidCol0::new(u16::try_from(c).unwrap()).unwrap(),
                &counts,
                non_gap,
                dom,
            )
        })
        .collect();
    CladeConservationProfile {
        cluster_id: ClusterId::new(0).unwrap(),
        matched_seq_count: 40,
        total_cluster_seqs: 40,
        neff,
        neff_per_sqrt_len: neff / (centroid.len() as f32).sqrt(),
        foldability_tier: FoldabilityTier::from_neff(neff),
        centroid_residues: centroid.to_vec(),
        columns,
    }
}

#[test]
fn wave4_calibrated_beta060_clade_monotonicity_and_active_site_errors() {
    let kin10_wt = parse_aa(KIN10_SEQ);

    // Mutate non-functional surface Ser10 (`MDGSGTGSR[S10->T10]...`, 0-based index 9) in KIN10:
    let mut kin10_s9t = kin10_wt.clone();
    assert_eq!(kin10_s9t[9], Residue::S);
    kin10_s9t[9] = Residue::T;

    // (a) Shallow clade (`neff = 5.0`, `H_emp = 0.00`, `!is_exact_vault_member`): suppressed (`0` violations)!
    let prof_shallow = build_synthetic_clade_profile(&kin10_wt, 5.0, None);
    let eval_shallow = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
        query: &kin10_s9t,
        centroid: &kin10_wt,
        clade_profile: Some(&prof_shallow),
        contact_positions: &[],
        is_exact_vault_member: false,
        has_explicit_reference_parent: true,
        explicit_parent_residues: None,
        best_parent_member_residues: None,
        reference_3d_residues: None,
    })
    .unwrap();
    assert!(eval_shallow.violations.is_empty());

    // (b) Deep clade (`neff = 40.0`, `H_emp = 0.00`, `!is_exact_vault_member`): emits ConservativeWarning!
    let prof_deep = build_synthetic_clade_profile(&kin10_wt, 40.0, None);
    let eval_deep = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
        query: &kin10_s9t,
        centroid: &kin10_wt,
        clade_profile: Some(&prof_deep),
        contact_positions: &[],
        is_exact_vault_member: false,
        has_explicit_reference_parent: true,
        explicit_parent_residues: None,
        best_parent_member_residues: None,
        reference_3d_residues: None,
    })
    .unwrap();
    assert_eq!(eval_deep.violations.len(), 1);
    assert_eq!(
        eval_deep.violations[0].severity_tier,
        ViolationSeverityTier::ConservativeWarning
    );

    // (c) Non-functional `s <= 0` (`S10 -> P`, `BLOSUM62 = -1`) in `0.15 < H_emp <= 0.25 bits`: ConservativeWarning!
    let mut kin10_s9p = kin10_wt.clone();
    kin10_s9p[9] = Residue::P;
    let prof_mid_ent = build_synthetic_clade_profile(
        &kin10_wt,
        40.0,
        Some((9, &[(Residue::S, 39), (Residue::A, 1)])),
    );
    let eval_mid = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
        query: &kin10_s9p,
        centroid: &kin10_wt,
        clade_profile: Some(&prof_mid_ent),
        contact_positions: &[],
        is_exact_vault_member: false,
        has_explicit_reference_parent: true,
        explicit_parent_residues: None,
        best_parent_member_residues: None,
        reference_3d_residues: None,
    })
    .unwrap();
    assert_eq!(eval_mid.violations.len(), 1);
    assert_eq!(
        eval_mid.violations[0].severity_tier,
        ViolationSeverityTier::ConservativeWarning
    );
}

#[test]
fn wave4_active_site_and_lipase_triad_errors() {
    let kin10_wt = parse_aa(KIN10_SEQ);
    let prof_shallow = build_synthetic_clade_profile(&kin10_wt, 5.0, None);

    // (d) Active-site / cofactor-contact / radical substitutions MUST emit UltraconservedError (`Error`)!
    for (idx, mutant_aa, contacts, label) in [
        (47usize, Residue::R, &[][..], "KIN10 VAIK K48R"),
        (141, Residue::E, &[][..], "KIN10 HRD D142E"),
        (159, Residue::E, &[][..], "KIN10 DFG D160E"),
        (9, Residue::W, &[][..], "Radical S10W"),
        (
            9,
            Residue::T,
            &[pvault_core::types::coords::CentroidCol0::new(9).unwrap()][..],
            "Cofactor-contact S10T",
        ),
    ] {
        let mut mut_q = kin10_wt.clone();
        mut_q[idx] = mutant_aa;
        let eval_err = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
            query: &mut_q,
            centroid: &kin10_wt,
            clade_profile: Some(&prof_shallow),
            contact_positions: contacts,
            is_exact_vault_member: false,
            has_explicit_reference_parent: true,
            explicit_parent_residues: None,
            best_parent_member_residues: None,
            reference_3d_residues: None,
        })
        .unwrap();
        assert_eq!(
            eval_err.violations.len(),
            1,
            "{label} must emit 1 violation"
        );
        assert_eq!(
            eval_err.violations[0].severity_tier,
            ViolationSeverityTier::UltraconservedError
        );
        assert_eq!(
            eval_err.violations[0].defect,
            ConstructDefect::Substituted {
                query_pos: QueryCol0::new(u16::try_from(idx).unwrap()).unwrap(),
                actual: mutant_aa,
            }
        );
    }

    let lipase_wt = parse_aa("AEKLAEKLGSVIVDWLAGHSLGASTVWYAEKLAEKLGS");
    let mut lipase_s_to_t = lipase_wt.clone();
    lipase_s_to_t[19] = Residue::T;
    let prof_lip = build_synthetic_clade_profile(&lipase_wt, 5.0, None);
    let eval_lip = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
        query: &lipase_s_to_t,
        centroid: &lipase_wt,
        clade_profile: Some(&prof_lip),
        contact_positions: &[],
        is_exact_vault_member: false,
        has_explicit_reference_parent: true,
        explicit_parent_residues: None,
        best_parent_member_residues: None,
        reference_3d_residues: None,
    })
    .unwrap();
    assert_eq!(
        eval_lip.violations[0].severity_tier,
        ViolationSeverityTier::UltraconservedError
    );
}

fn build_dag1_human_test_service(dir: &std::path::Path) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join("dag1.pvault");
    let p3d_path = dir.join("structures.p3d");

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DAG1_Fam\n#=GF AC PF01083.1\n#=GS Q14118/1-895 DE DAG1 TaxID=9606\nQ14118/1-895 {DAG1_HUMAN_SEQ}\n//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    // Synthesize DAG1 backbone with authentic beta-dystroglycan Cys669-Cys713 disulfide bridge (`d_CA = 5.5 Å, d_CB = 3.85 Å`)
    let dag1_res = parse_aa(DAG1_HUMAN_SEQ);
    let angles =
        compact_angles_outside_ext_ranges(dag1_res.len(), &[(313, 485), (778, dag1_res.len())]);
    let mut dag1_atoms = synthesize_ideal_backbone(&dag1_res, &angles);
    let c669 = dag1_atoms[668];
    dag1_atoms[712] = BackboneResidueAtoms {
        n: [c669.n[0], c669.n[1] + 5.5, c669.n[2]],
        ca: [c669.ca[0], c669.ca[1] + 5.5, c669.ca[2]],
        c: [c669.c[0], c669.c[1] + 5.5, c669.c[2]],
        o: [c669.o[0], c669.o[1] + 5.5, c669.o[2]],
        cb: [c669.cb[0], c669.cb[1] + 3.85, c669.cb[2]],
    };
    let mut p3d_writer = StructureVaultWriter::new();
    let span = CanonicalSpan0::from_raw(0, u16::try_from(dag1_res.len()).unwrap()).unwrap();
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(&dag1_res, &dag1_atoms, None).unwrap();
    let mut q = vec![92u8; dag1_res.len()];
    q[313..485].fill(35); // AFDB low-pLDDT mucin stalk (3D-confirmed internal IDR)
    q[778..].fill(35); // AFDB low-pLDDT cytosolic tail
    frame0.quality_q = q;
    let states_3di = extract_3di_sequence(&dag1_atoms);
    p3d_writer
        .add_chain(P3dChainInput {
            accession: "Q14118/1-895".to_owned(),
            secondary_accession: Some("Q14118".to_owned()),
            description: "Q14118/1-895".to_owned(),
            tax_id: TaxId::new(9606),
            residues: dag1_res,
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 82,
            col1_worst_quality_q: 35,
            states_3di,
            state0_frame: frame0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add DAG1 p3d chain");
    p3d_writer.finish(&p3d_path).unwrap();

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap(),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

#[test]
fn wave4_dag1_human_crop_and_internal_mucin_idr_remediation_coherence() {
    let dir = tempfile::tempdir().unwrap();
    let svc = build_dag1_human_test_service(dir.path());

    let dag1_fasta = format!(">sp|Q14118|DAG1_HUMAN\n{DAG1_HUMAN_SEQ}\n");
    // Under Cytosolic intent, Type-I DAG1_HUMAN has a disordered cytosolic tail (779..=895)
    // and must abstain cleanly rather than leaking the extracellular ectodomain (28..=753).
    let mut q_cyto = ConstructAuditQuery::new(&dag1_fasta);
    q_cyto.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(0).unwrap()));
    let rep_cyto = svc.audit_construct(&q_cyto).expect("audit DAG1_HUMAN cyto");
    assert!(
        !rep_cyto.chains[0]
            .soluble_core_crop
            .as_ref()
            .expect("crop")
            .crop_applied,
        "Cytosolic intent on Type-I DAG1_HUMAN with disordered tail must not leak ectodomain: {:?}",
        rep_cyto.chains[0].soluble_core_crop
    );
    assert!(
        rep_cyto
            .checks
            .skipped
            .iter()
            .any(|d| d.code.as_str() == "SOLUBLE_CORE_CROP_SKIPPED"),
        "Cytosolic Type-I abstention must emit SOLUBLE_CORE_CROP_SKIPPED: {:?}",
        rep_cyto.checks
    );

    // Under Secreted intent, DAG1_HUMAN retains the 28..=753 soluble ectodomain crop.
    let mut q = ConstructAuditQuery::new(&dag1_fasta);
    q.intent = pvault_core::biophysics::ConstructCompartmentIntent::Secreted;
    q.cluster_selector = Some(ClusterSelector::ById(ClusterId::new(0).unwrap()));
    let rep = svc.audit_construct(&q).expect("audit DAG1_HUMAN secreted");

    let ch = &rep.chains[0];
    assert_eq!(
        ch.soluble_core_crop
            .as_ref()
            .expect("crop")
            .recommended_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((28, 753)),
        "DAG1_HUMAN must retain 28..=753 soluble ectodomain crop protecting Cys669-Cys713 disulfide, got {:?}",
        ch.soluble_core_crop
    );
    assert!(
        !rep.checks
            .has_code(pvault_audit::AuditDiagnosticCode::TerminalBoundaryCapPass),
        "TERMINAL_BOUNDARY_CAP_PASS must be suppressed on MatureRaw when crop_applied == true"
    );
    assert!(
        rep.checks
            .skipped
            .iter()
            .any(|d| d.code.as_str() == "TERMINAL_BOUNDARY_CAP_SKIPPED"),
        "TERMINAL_BOUNDARY_CAP_SKIPPED must be emitted in raw checks.skipped when crop_applied == true"
    );
    let idr_diag = rep
        .issues
        .iter()
        .find(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT")
        .expect("DAG1 mucin LONG_DISORDERED_SEGMENT");
    assert_eq!(idr_diag.severity, pvault_audit::AuditIssueSeverity::Warning);
    assert!(
        idr_diag.action_kind.is_none() && idr_diag.action_payload.is_none(),
        "Internal mucin IDR inside 28..=753 must NOT emit a terminal crop_core button: {idr_diag:?}"
    );
    assert!(
        idr_diag
            .remediation
            .as_deref()
            .unwrap_or("")
            .contains("sits inside soluble core (28..=753)"),
        "Expected RetainedInternalWithinCrop guidance, got: {idr_diag:?}"
    );
}

fn push_afdb_low_plddt_chain(
    p3d_writer: &mut StructureVaultWriter,
    acc: &str,
    sec: &str,
    seq_str: &str,
    low_ranges: &[(usize, usize)],
) {
    let res = parse_aa(seq_str);
    let angles = compact_angles_outside_ext_ranges(res.len(), low_ranges);
    let atoms = synthesize_ideal_backbone(&res, &angles);
    let span = CanonicalSpan0::from_raw(0, u16::try_from(res.len()).unwrap()).unwrap();
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(&res, &atoms, None).unwrap();
    let mut q = vec![90u8; res.len()];
    for &(lo, hi) in low_ranges {
        q[lo..hi].fill(35);
    }
    frame0.quality_q = q;
    let states_3di = extract_3di_sequence(&atoms);
    p3d_writer
        .add_chain(P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: Some(sec.to_owned()),
            description: acc.to_owned(),
            tax_id: TaxId::new(3702),
            residues: res,
            span,
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 84,
            col1_worst_quality_q: 35,
            states_3di,
            state0_frame: frame0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add p3d chain");
}

#[test]
fn req6_arath_cropped_only_companion_diagnostics_for_tps11_and_kinb2_core_liabilities() {
    let dir = tempfile::tempdir().unwrap();
    let vault_path = dir.path().join("arath_cropped_companions.pvault");
    let p3d_path = dir.path().join("structures.p3d");

    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID TPS11_Fam\n#=GF AC PF00982.1\n",
            "#=GS Q9ZV48/1-862 DE TPS11 TaxID=3702\n",
            "Q9ZV48/1-862 {tps11}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID KINB2_Fam\n#=GF AC PF04739.1\n",
            "#=GS Q9SCY5/1-289 DE KINB2 TaxID=3702\n",
            "Q9SCY5/1-289 {kinb2}\n//\n"
        ),
        tps11 = TPS11_SEQ,
        kinb2 = KINB2_SEQ,
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();

    let mut p3d_writer = StructureVaultWriter::new();
    push_afdb_low_plddt_chain(
        &mut p3d_writer,
        "Q9ZV48/1-862",
        "Q9ZV48",
        TPS11_SEQ,
        &[(0, 52), (838, 862)],
    );
    push_afdb_low_plddt_chain(
        &mut p3d_writer,
        "Q9SCY5/1-289",
        "Q9SCY5",
        KINB2_SEQ,
        &[(0, 98)],
    );
    p3d_writer.finish(&p3d_path).unwrap();

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap(),
    );
    let svc = VaultService::new(reader).with_structure_vault(p3d_reader);

    let fasta = format!(">TPS11\n{TPS11_SEQ}\n>KINB2\n{KINB2_SEQ}\n");
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta))
        .expect("audit TPS11 + KINB2");

    assert!(
        rep.chains[0]
            .soluble_core_crop
            .as_ref()
            .expect("crop")
            .crop_applied
    );
    assert!(
        rep.chains[1]
            .soluble_core_crop
            .as_ref()
            .expect("crop")
            .crop_applied
    );
    let post_crop = rep.post_crop.as_ref().expect("post_crop delta");
    assert!(
        post_crop
            .issues
            .iter()
            .any(|d| d.chain_id == Some(1) && d.code.as_str() == "EXPOSED_FREE_CYSTEINE_3D"),
        "TPS11 surviving core Cys must emit post-crop EXPOSED_FREE_CYSTEINE_3D: {post_crop:?}"
    );
    assert!(
        post_crop.issues.iter().any(|d| {
            d.chain_id == Some(2)
                && d.code.as_str() == "EXPOSED_FREE_CYSTEINE_3D"
                && d.message.contains("Cys109")
        }),
        "KINB2 surviving core Cys109 must emit post-crop EXPOSED_FREE_CYSTEINE_3D: {post_crop:?}"
    );
    // 1:1 count invariant on raw normalized issues + checks
    assert_eq!(
        rep.error_count + rep.warning_count + rep.info_count,
        rep.issues.len()
    );
    let passed_total = rep.checks.passed.len()
        + rep
            .checks
            .chain_passed
            .iter()
            .map(|e| e.codes.len())
            .sum::<usize>();
    assert_eq!(rep.pass_count, passed_total);
    assert_eq!(rep.skipped_count, rep.checks.skipped.len());
    for (chain, acc) in [
        (&rep.chains[0], "Q9ZV48/1-862"),
        (&rep.chains[1], "Q9SCY5/1-289"),
    ] {
        let surf = chain.surface_audit.as_ref().expect("surface_audit");
        assert_eq!(surf.template_accession.as_deref(), Some(acc));
        assert_eq!(
            surf.template_source
                .map(pvault_core::types::StructureSource::as_str),
            Some("afdb_swissprot")
        );
    }
}
