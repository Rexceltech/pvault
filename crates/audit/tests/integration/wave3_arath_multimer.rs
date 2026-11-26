//! Wave 3 Integration & Scientific Oracle Suite (`ARATH` 6-Chain Multimer, Domain Envelopes,
//! Ortholog Length/Coverage Bounds, & Live `longest_idr` Subtraction).

use pvault_audit::*;
use pvault_core::biophysics::ConstructCompartmentIntent;
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CanonicalSpan0, ClusterId, CofactorCode, Percentage, Residue, StructureSource, TaxId,
    TopologyMode,
};
use pvault_query::colabfold::{
    ChainQuery, PairedMsaQuery, ParalogPairingStrategy, VaultColabFoldExt,
};
use pvault_query::reader::{MsaHeaderFormat, VaultReader};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::num::{NonZeroU16, NonZeroU32};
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

fn parse_aa(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

/// Builds a `tax.pvtax` side-table where Genus `Arabidopsis` (`3701`) has `> 2,100` child species
/// before `Arabidopsis thaliana` (`3702`), plus `Brassicaceae` (`3700`, `family`), `Brassicales`
/// (`3699`, `order`), `Eukaryota` (`2759`, `superkingdom`), and `Homo sapiens` (`9606`, `species`).
fn build_large_arabidopsis_pvtax(dir: &Path) {
    let taxdump = dir.join("taxdump");
    std::fs::create_dir_all(&taxdump).expect("create taxdump");
    let mut nodes = String::from(
        "1\t|\t1\t|\tno rank\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n\
         3699\t|\t2759\t|\torder\t|\n\
         3700\t|\t3699\t|\tfamily\t|\n\
         3701\t|\t3700\t|\tgenus\t|\n\
         40674\t|\t2759\t|\tclass\t|\n\
         9606\t|\t40674\t|\tspecies\t|\n",
    );
    let mut names = String::from(
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         3699\t|\tBrassicales\t|\t\t|\tscientific name\t|\n\
         3700\t|\tBrassicaceae\t|\t\t|\tscientific name\t|\n\
         3701\t|\tArabidopsis\t|\t\t|\tscientific name\t|\n\
         40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n\
         9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
    );
    // Add 2,100 dummy species under Genus Arabidopsis (3701) so dfs_rank(3702) - dfs_rank(3701) > 2,000!
    for idx in 0..2_100u32 {
        let tid = 50_000 + idx;
        let _ = writeln!(nodes, "{tid}\t|\t3701\t|\tspecies\t|");
        let _ = writeln!(
            names,
            "{tid}\t|\tArabidopsis dummy_{idx:04}\t|\t\t|\tscientific name\t|"
        );
    }
    nodes.push_str("3702\t|\t3701\t|\tspecies\t|\n");
    names.push_str("3702\t|\tArabidopsis thaliana\t|\t\t|\tscientific name\t|\n");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("write nodes.dmp");
    std::fs::write(taxdump.join("names.dmp"), names).expect("write names.dmp");
    let src = TaxonomyInputSource::detect(&taxdump).expect("detect taxdump");
    TaxPvtaxBuilder::build_to_file(&src, &dir.join("tax.pvtax"), "2026_03")
        .expect("build tax.pvtax");
}

fn align_kinb3_to_kinb2_gapped() -> String {
    // Exact 289-column homologous alignment of KINB3 (114 aa) onto KINB2 (289 aa):
    // 177 N-terminal CBM gaps + KINB3[0..60] (aligning DPPAVPPHLQHSLL -> EPPVVPPHLQMTLL at 216..230)
    // + 4 loop gaps + KINB3[60..108] (aligning PQNVVLNHLY..SVVALG..YKPVQR -> 245..289) + 6 lowercase inserts.
    format!(
        "{}{}----{}{}",
        "-".repeat(177),
        &KINB3_SEQ[..60],
        &KINB3_SEQ[60..108],
        KINB3_SEQ[108..].to_ascii_lowercase()
    )
}

fn build_arath_6chain_fasta(kinb3_first: bool) -> String {
    let entries = if kinb3_first {
        [
            (
                "sp|Q9ZUU8|KINB3_ARATH SNF1-related beta-3 OX=3702",
                KINB3_SEQ,
            ),
            ("sp|Q9ZV48|TPS11_ARATH TPS11 OX=3702", TPS11_SEQ),
            ("sp|Q9SCY5|KINB2_ARATH SnRK1 beta-2 OX=3702", KINB2_SEQ),
            ("sp|Q38997|KIN10_ARATH SnRK1 alpha OX=3702", KIN10_SEQ),
            ("sp|Q9FGQ9|FLZ1_ARATH FLZ1 OX=3702", FLZ1_SEQ),
            ("sp|Q8GRN0|FLZ13_ARATH FLZ13 OX=3702", FLZ13_SEQ),
        ]
    } else {
        [
            ("sp|Q9ZV48|TPS11_ARATH TPS11 OX=3702", TPS11_SEQ),
            ("sp|Q9SCY5|KINB2_ARATH SnRK1 beta-2 OX=3702", KINB2_SEQ),
            (
                "sp|Q9ZUU8|KINB3_ARATH SNF1-related beta-3 OX=3702",
                KINB3_SEQ,
            ),
            ("sp|Q38997|KIN10_ARATH SnRK1 alpha OX=3702", KIN10_SEQ),
            ("sp|Q9FGQ9|FLZ1_ARATH FLZ1 OX=3702", FLZ1_SEQ),
            ("sp|Q8GRN0|FLZ13_ARATH FLZ13 OX=3702", FLZ13_SEQ),
        ]
    };
    let mut out = String::new();
    for (hdr, seq) in entries {
        let _ = writeln!(out, ">{hdr}\n{seq}");
    }
    out
}

fn build_arath_6chain_reader(dir: &Path) -> Arc<VaultReader<LocalMmapStorage>> {
    build_large_arabidopsis_pvtax(dir);
    let vault_path = dir.join("uniref90_arath.pvault");
    // Deliberately place KINB2's exact-accession cluster (Q9SCY5, OX=9606 decoy) SEPARATE from the shared
    // SnRK1_Beta family cluster (where KINB2 is OX=3702 and KINB3 UniRef90_Q9ZUU8 is genus LCA TaxId(3701),
    // cov_to_centroid = 37% < 50%, aligned_domain_residues >= 100 >= 35)!
    let kinb2_aln_pad = format!("{KINB2_SEQ}......");
    let kinb3_gapped = align_kinb3_to_kinb2_gapped();
    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID TPS11_Fam\n#=GF AC PF00982.1\n",
            "#=GS Q9ZV48/1-862 DE TPS11 TaxID=3702\n",
            "Q9ZV48/1-862 {tps11}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID KINB2_ExactOnly\n#=GF AC PF99001.1\n",
            "#=GS Q9SCY5/1-289 DE KINB2 decoy TaxID=9606\n",
            "Q9SCY5/1-289 {kinb2}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID SnRK1_Beta_Shared\n#=GF AC PF04739.1\n",
            "#=GS KINB2_C0/1-289 DE Beta2 centroid TaxID=3702\n",
            "#=GS KINB2_C1/1-289 DE Beta2 copy TaxID=3702\n",
            "#=GS KINB2_C2/1-289 DE Beta2 copy2 TaxID=3702\n",
            "#=GS UniRef90_Q9ZUU8/1-114 DE Tax=Arabidopsis TaxID=3701\n",
            "KINB2_C0/1-289 {kinb2_pad}\n",
            "KINB2_C1/1-289 {kinb2_pad}\n",
            "KINB2_C2/1-289 {kinb2_pad}\n",
            "UniRef90_Q9ZUU8/1-114 {kinb3_gapped}\n//\n",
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
        kinb2 = KINB2_SEQ,
        kinb2_pad = kinb2_aln_pad,
        kinb3_gapped = kinb3_gapped,
        kin10 = KIN10_SEQ,
        flz1 = FLZ1_SEQ,
        flz13 = FLZ13_SEQ,
    );

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            if !m.accession.contains("FRAG_") {
                m.termini = pvault_core::types::SequenceTermini::BOTH_INTACT;
            }
        }
        writer.add_cluster(c)
    })
    .expect("parse sto");
    writer.finish(&vault_path).expect("finish vault");
    Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("r"))
}

fn build_arath_6chain_seq_tuples() -> [(u16, &'static str, Vec<Residue>); 6] {
    [
        (
            101,
            "sp|Q9ZV48|TPS11_ARATH TPS11 OX=3702",
            parse_aa(TPS11_SEQ),
        ),
        (
            102,
            "sp|Q9SCY5|KINB2_ARATH SnRK1 beta-2 OX=3702",
            parse_aa(KINB2_SEQ),
        ),
        (
            103,
            "sp|Q9ZUU8|KINB3_ARATH SNF1-related beta-3 OX=3702",
            parse_aa(KINB3_SEQ),
        ),
        (
            104,
            "sp|Q38997|KIN10_ARATH SnRK1 alpha OX=3702",
            parse_aa(KIN10_SEQ),
        ),
        (105, "sp|Q9FGQ9|FLZ1_ARATH FLZ1 OX=3702", parse_aa(FLZ1_SEQ)),
        (
            106,
            "sp|Q8GRN0|FLZ13_ARATH FLZ13 OX=3702",
            parse_aa(FLZ13_SEQ),
        ),
    ]
}

#[test]
fn wave3_arath_6chain_multimer_lca_pairing_parity_and_permutation_invariance() {
    let dir = tempfile::tempdir().expect("tempdir");
    let reader = build_arath_6chain_reader(dir.path());
    assert!(
        reader.metadata().taxonomy().is_some(),
        "companion tax.pvtax must auto-attach"
    );
    let svc = VaultService::new(Arc::clone(&reader));

    let fasta_std = build_arath_6chain_fasta(false);
    let mut q_std = ConstructAuditQuery::new(&fasta_std);
    q_std.intent = ConstructCompartmentIntent::Cytosolic;
    let rep_std = svc.audit_construct(&q_std).expect("audit std");
    assert!(
        rep_std.paired_species_count >= 1,
        "Expected >= 1 paired species across all 6 ARATH chains, got 0: {:?}",
        rep_std.issues
    );
    assert!(
        !rep_std
            .issues
            .iter()
            .any(|d| d.code.as_str() == "MULTIMER_ZERO_PAIRED_SPECIES")
    );
    assert!(
        rep_std
            .checks
            .has_code(pvault_audit::AuditDiagnosticCode::MultimerSpeciesPairing)
    );
    assert!(
        !rep_std
            .issues
            .iter()
            .any(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT"
                && d.severity == pvault_audit::AuditIssueSeverity::Warning)
    );

    let seqs = build_arath_6chain_seq_tuples();
    let cf_chains: Vec<ChainQuery<'_>> = seqs
        .iter()
        .map(|(chain_id, header, residues)| ChainQuery {
            chain_id: *chain_id,
            header,
            residues,
        })
        .collect();
    let paired_msa = reader
        .synthesize_paired_msa(&PairedMsaQuery {
            chains: &cf_chains,
            min_centroid_pct_id: Percentage::new(20).expect("pct"),
            max_clusters_per_chain: NonZeroU16::new(16).expect("nz"),
            max_paired_rows: NonZeroU32::new(256).expect("nz"),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::Accession,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        })
        .expect("synthesize_paired_msa");
    assert_eq!(paired_msa.slab.len(), rep_std.paired_species_count);
    let query_hdrs: Vec<&str> = paired_msa
        .chain_query_rows
        .iter()
        .map(|(h, _)| h.as_str())
        .collect();
    assert_eq!(
        query_hdrs,
        vec![
            "sp|Q9ZV48|TPS11_ARATH",
            "sp|Q9SCY5|KINB2_ARATH",
            "sp|Q9ZUU8|KINB3_ARATH",
            "sp|Q38997|KIN10_ARATH",
            "sp|Q9FGQ9|FLZ1_ARATH",
            "sp|Q8GRN0|FLZ13_ARATH",
        ]
    );

    let fasta_perm = build_arath_6chain_fasta(true);
    let rep_perm = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_perm))
        .expect("audit permuted");
    assert_eq!(rep_perm.paired_species_count, rep_std.paired_species_count);
}

#[test]
fn wave3_broad_lca_rejection_and_partial_subcomplex_diagnostic() {
    let dir = tempfile::tempdir().expect("tempdir");
    build_large_arabidopsis_pvtax(dir.path());
    let vault_path = dir.path().join("broad_lca.pvault");

    // Chain A & B share OX=3702 (Arabidopsis thaliana), while Chain C only has broad superkingdom
    // TaxId(2759) Eukaryota -> must NOT pair across kingdoms, and 3-chain audit must report "up to 2/3 chains"!
    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GF AC PF10001.1\n",
            "#=GS A_ARATH/1-177 DE TaxID=3702\n",
            "A_ARATH/1-177 {flz1}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID FamB\n#=GF AC PF10002.1\n",
            "#=GS B_ARATH/1-222 DE TaxID=3702\n",
            "B_ARATH/1-222 {flz13}\n//\n",
            "# STOCKHOLM 1.0\n#=GF ID FamC\n#=GF AC PF10003.1\n",
            "#=GS C_EUK/1-289 DE Broad clade TaxID=2759\n",
            "C_EUK/1-289 {kinb2}\n//\n"
        ),
        flz1 = FLZ1_SEQ,
        flz13 = FLZ13_SEQ,
        kinb2 = KINB2_SEQ,
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            if !m.accession.contains("FRAG_") {
                m.termini = pvault_core::types::SequenceTermini::BOTH_INTACT;
            }
        }
        writer.add_cluster(c)
    })
    .expect("parse sto");
    writer.finish(&vault_path).expect("finish");

    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("r"));
    let svc = VaultService::new(reader);
    let fasta_3 = format!(
        ">sp|Q9FGQ9|FLZ1_ARATH OX=3702\n{FLZ1_SEQ}\n>sp|Q8GRN0|FLZ13_ARATH OX=3702\n{FLZ13_SEQ}\n>C_SUBUNIT OX=9606\n{KINB2_SEQ}\n"
    );
    let rep = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_3))
        .expect("audit 3-chain");
    assert_eq!(rep.paired_species_count, 0);
    let zero_diag = rep
        .issues
        .iter()
        .find(|d| d.code.as_str() == "MULTIMER_ZERO_PAIRED_SPECIES")
        .expect("MULTIMER_ZERO_PAIRED_SPECIES");
    assert!(
        zero_diag
            .message
            .contains("up to 2/3 chains share a common species"),
        "expected partial-subcomplex note, got: {}",
        zero_diag.message
    );
}

fn build_kinb_envelope_service(dir: &Path) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join("kinb_envelope.pvault");
    let p3d_path = dir.join("structures.p3d");

    // Build SnRK1_Beta cluster with KINB2 (289 aa) centroid + ASC-only beta-3 homologs (with V114A so
    // KINB3_SEQ itself has is_exact_vault_member == false!) + length-mismatched decoys (+43% = 413 aa, -49% = 147 aa)
    // + one genuine 0.85..=1.15 * 289 (280 aa, cov = 97% >= 80%, 0 Cys vs 2 WT Cys) soluble ortholog!
    let orth_good = KINB2_SEQ[..280].replace('C', "S");
    let orth_short_frag = &KINB2_SEQ[142..]; // 147 aa (~51% len -> must be rejected!)
    let extra_124 = "AEKLAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGSAEKLGS";
    let pad_124 = ".".repeat(extra_124.len());
    let mut kinb3_orth_seq = KINB3_SEQ[..113].to_owned();
    kinb3_orth_seq.push('A');
    let kinb3_orth_row = format!(
        "{}{}----{}{}{}",
        "-".repeat(177),
        &kinb3_orth_seq[..60],
        &kinb3_orth_seq[60..108],
        kinb3_orth_seq[108..].to_ascii_lowercase(),
        ".".repeat(extra_124.len() - 6)
    );
    let sto = format!(
        concat!(
            "# STOCKHOLM 1.0\n#=GF ID SnRK1_Beta\n#=GF AC PF04739.1\n",
            "#=GS KINB2_CENT/1-289 DE Centroid TaxID=3702\n",
            "#=GS KINB2_CLONE1/1-289 DE Clone1 TaxID=3702\n",
            "#=GS KINB2_CLONE2/1-289 DE Clone2 TaxID=3702\n",
            "#=GS KINB2_CLONE3/1-289 DE Clone3 TaxID=3702\n",
            "#=GS KINB3_ORTH1/1-114 DE Beta3 homolog1 TaxID=81972\n",
            "#=GS KINB3_ORTH2/1-114 DE Beta3 homolog2 TaxID=3708\n",
            "#=GS ORTH_GOOD_280/1-280 DE Good soluble ortholog TaxID=9606\n",
            "#=GS ORTH_FRAG_147/1-147 DE Short fragment TaxID=10090\n",
            "#=GS ORTH_FUSION_413/1-413 DE Domain fusion TaxID=7955\n",
            "KINB2_CENT/1-289      {kinb2}{pad}\n",
            "KINB2_CLONE1/1-289    {kinb2}{pad}\n",
            "KINB2_CLONE2/1-289    {kinb2}{pad}\n",
            "KINB2_CLONE3/1-289    {kinb2}{pad}\n",
            "KINB3_ORTH1/1-114     {kinb3_orth}\n",
            "KINB3_ORTH2/1-114     {kinb3_orth}\n",
            "ORTH_GOOD_280/1-280   {good}---------{pad}\n",
            "ORTH_FRAG_147/1-147   {gaps142}{frag}{pad}\n",
            "ORTH_FUSION_413/1-413 {kinb2}{extra_low}\n//\n"
        ),
        kinb2 = KINB2_SEQ,
        pad = pad_124,
        kinb3_orth = kinb3_orth_row,
        good = orth_good,
        gaps142 = "-".repeat(142),
        frag = orth_short_frag,
        extra_low = extra_124.to_ascii_lowercase(),
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |mut c| {
        for m in &mut c.members {
            if !m.accession.contains("FRAG_") {
                m.termini = pvault_core::types::SequenceTermini::BOTH_INTACT;
            }
        }
        writer.add_cluster(c)
    })
    .expect("parse sto");
    writer.finish(&vault_path).expect("finish");

    let kinb2_res = parse_aa(KINB2_SEQ);
    let pi = std::f32::consts::PI;
    let angles = vec![(-60.0 * pi / 180.0, -45.0 * pi / 180.0, pi); kinb2_res.len()];
    let atoms0 = pvault_3d::nerf::synthesize_ideal_backbone(&kinb2_res, &angles);
    let frame0 =
        pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&kinb2_res, &atoms0, None).unwrap();
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms0);
    let mut p3d_writer = StructureVaultWriter::new();
    p3d_writer
        .add_chain(P3dChainInput {
            accession: "KINB2_CENT/1-289".to_owned(),
            secondary_accession: Some("Q9SCY5".to_owned()),
            description: "KINB2 template".to_owned(),
            tax_id: TaxId::new(3702),
            residues: kinb2_res,
            span: CanonicalSpan0::from_raw(0, 289).unwrap(),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            states_3di,
            state0_frame: frame0,
            variants: Vec::new(),
            bound_cofactors: vec![CofactorCode::from_ascii_trimmed("BGC").unwrap()],
            cofactor_contact_positions: vec![90, 95, 110],
        })
        .expect("add p3d chain");
    p3d_writer.finish(&p3d_path).expect("finish p3d");

    let reader = Arc::new(VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap());
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).unwrap()).unwrap(),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

#[test]
fn wave3_kinb3_domain_envelope_vs_internal_deletion_and_ortholog_length_bounds() {
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_kinb_envelope_service(dir.path());
    let sel0 = Some(pvault_query::reader::ClusterSelector::ById(
        ClusterId::new(0).unwrap(),
    ));

    // 1. KINB3 (114 aa, naturally lacking CBM cols 0..175 including cofactor contacts [90, 95, 110]):
    // MUST emit ZERO ULTRACONSERVED_VIOLATION / CONSERVED_COLUMN_VIOLATION!
    let fasta_kinb3 = format!(">KINB3\n{KINB3_SEQ}\n");
    let mut q_kinb3 = ConstructAuditQuery::new(&fasta_kinb3);
    q_kinb3.cluster_selector = sel0;
    let rep_kinb3 = svc.audit_construct(&q_kinb3).expect("audit kinb3");
    assert!(
        rep_kinb3.chains[0].violations.is_empty(),
        "KINB3 natural ASC paralog must have 0 violations against KINB2, got: {:?}",
        rep_kinb3.chains[0].violations
    );

    // 2. Internal deletion inside KINB2 (missing aa 140..155) MUST emit ULTRACONSERVED_VIOLATION
    // with valid construct-space query_pos_1based in 1..=query_len!
    let kinb2_int_del = format!("{}{}", &KINB2_SEQ[..139], &KINB2_SEQ[155..]);
    let fasta_del = format!(">KINB2_DEL\n{kinb2_int_del}\n");
    let mut q_del = ConstructAuditQuery::new(&fasta_del);
    q_del.cluster_selector = sel0;
    let rep_del = svc.audit_construct(&q_del).expect("audit del");
    assert!(
        !rep_del.chains[0].violations.is_empty(),
        "Internal 16-aa deletion inside KINB2 must emit ultraconserved violations"
    );
    let del_len = u16::try_from(kinb2_int_del.len()).unwrap();
    for v in &rep_del.chains[0].violations {
        if v.defect_kind == "deleted" {
            let qp = v
                .query_pos_1based
                .expect("attributed junction_query_pos")
                .get();
            assert!(
                (1..=del_len).contains(&qp),
                "invalid deleted query_pos_1based {qp} vs len {del_len}"
            );
        }
    }

    // 3. Short 12-aa N-terminal chop without Met1 (`KINB2[12..]`) MUST emit N-terminal Deleted violations at query_pos_1based == 1
    let fasta_chop = format!(">KINB2_CHOP12\n{}\n", &KINB2_SEQ[12..]);
    let mut q_chop = ConstructAuditQuery::new(&fasta_chop);
    q_chop.cluster_selector = sel0;
    let rep_chop = svc.audit_construct(&q_chop).expect("audit chop12");
    assert!(
        rep_chop.chains[0].violations.iter().any(|v| {
            v.defect_kind == "deleted"
                && v.query_pos_1based.map(pvault_core::types::Pos1::get) == Some(1)
        }),
        "12-aa N-terminal chop without Met1 must flag Deleted at query_pos_1based=1: {:?}",
        rep_chop.chains[0].violations
    );

    // 4. Ortholog rescue bounds on full KINB2: ONLY ORTH_GOOD_280 (280 aa, 97% len/cov) is admitted;
    // +43% ORTH_FUSION_413 and -49% ORTH_FRAG_147 are strictly rejected!
    let fasta_kinb2 = format!(">KINB2\n{KINB2_SEQ}\n");
    let rep_kinb2 = svc
        .audit_construct(&ConstructAuditQuery::new(&fasta_kinb2))
        .expect("audit kinb2");
    let orth_accs: Vec<&str> = rep_kinb2.chains[0]
        .backup_orthologs
        .iter()
        .map(|o| o.accession.as_str())
        .collect();
    assert!(
        orth_accs.iter().any(|a| a.starts_with("ORTH_GOOD_280")),
        "Expected ORTH_GOOD_280 in backup_orthologs, got {orth_accs:?}"
    );
    assert!(
        !orth_accs
            .iter()
            .any(|a| a.contains("FRAG_147") || a.contains("FUSION_413")),
        "Length-mismatched fragment/fusion orthologs must be excluded: {orth_accs:?}"
    );
}

#[test]
fn wave3_live_longest_idr_subtracts_gcn4_tpm1_and_poly_ile_tm() {
    let dir = tempfile::tempdir().expect("tempdir");
    let vault_path = dir.path().join("idr_sub.pvault");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Dummy\n#=GF AC PF99999.1\n#=GS D0/1-177 DE TaxID=3702\nD0/1-177 {FLZ1_SEQ}\n//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&vault_path).unwrap();
    let svc = VaultService::new(Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap(),
    ));

    let gcn4_low_entropy = "IEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKE";
    let tpm1_human = concat!(
        "MDAIKKKMQMLKLDKENALDRAEQAEADKKAAEDRSKQLEDELVSLQKKLKGTEDELDKY",
        "SEALKDAQEKLELAEKKATDAEADVASLNRRIQLVEEELDRAQERLATALQKLEEAEKAA",
        "DESERGMKVIESRAQKDEEKMEIQEIQLKEAKHIAEDADRKYEEVARKLVIIESDLERAE",
        "ERAELSEGKCAELEEEIKTVTNNLKSLEAQAEKYSQKEDRYEEEIKVLSDKLKEAETRAE",
        "FAERSVTKLEKSIDDLEDELYAQKLKYKAISEELDHALNDMTSI"
    );
    let poly_ile_tm = "MKIIIIIIIIIIIIIIIIIIIIIIKRSTVWY";

    for (label, seq) in [
        ("GCN4_SEG20_HEPTAD", gcn4_low_entropy),
        ("TPM1_HUMAN", tpm1_human),
        ("POLY_ILE_TM", poly_ile_tm),
    ] {
        let rep = svc
            .audit_construct(&ConstructAuditQuery::new(&format!(">{label}\n{seq}\n")))
            .expect("audit");
        assert_eq!(
            rep.chains[0].longest_idr, 0,
            "{label} must report longest_idr == 0 on live ChainViabilityDto"
        );
        assert!(
            !rep.issues
                .iter()
                .any(|d| d.code.as_str() == "LONG_DISORDERED_SEGMENT"),
            "{label} must not emit LONG_DISORDERED_SEGMENT"
        );
    }
}

#[test]
fn wave3_exact_vault_member_reports_anchored_substitution_while_suppressing_terminal_deleted() {
    use pvault_core::types::{CentroidCol0, ConstructDefect, QueryCol0};
    use pvault_query::reader::{
        CladeConservationProfile, ColumnConservationStats, ConstructViolationEvalSpec,
        FoldabilityTier, evaluate_construct_domain_violations,
    };

    // 40-aa non-repetitive centroid; query is a 30-aa exact cluster member (missing 10 C-terminal
    // cols 30..40, AND carrying a substitution M -> G at anchored ultraconserved col 10).
    let centroid = parse_aa("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let mut query = centroid[..30].to_vec();
    query[10] = Residue::G;
    let columns: Vec<ColumnConservationStats> = centroid
        .iter()
        .enumerate()
        .map(|(c, &dom)| {
            let mut counts = [0u32; Residue::COUNT];
            counts[dom.as_usize()] = 10;
            ColumnConservationStats::from_counts(
                CentroidCol0::new(u16::try_from(c).unwrap()).unwrap(),
                &counts,
                10,
                dom,
            )
        })
        .collect();
    let prof = CladeConservationProfile {
        cluster_id: ClusterId::new(0).unwrap(),
        matched_seq_count: 10,
        total_cluster_seqs: 10,
        neff: 8.0,
        neff_per_sqrt_len: 1.2,
        foldability_tier: FoldabilityTier::ModerateConfidence,
        centroid_residues: centroid.clone(),
        columns,
    };
    let eval = evaluate_construct_domain_violations(&ConstructViolationEvalSpec {
        query: &query,
        centroid: &centroid,
        clade_profile: Some(&prof),
        contact_positions: &[
            CentroidCol0::new(10).unwrap(),
            CentroidCol0::new(35).unwrap(),
        ],
        is_exact_vault_member: true,
        has_explicit_reference_parent: true,
        explicit_parent_residues: None,
        best_parent_member_residues: None,
        reference_3d_residues: None,
    })
    .expect("eval");

    // Must STILL report ConstructDefect::Substituted at col 10 (query_pos 10 -> G),
    // while suppressing terminal Deleted overhangs on cols 30..40 (including contact col 35)!
    assert_eq!(eval.violations.len(), 1, "got: {:?}", eval.violations);
    assert_eq!(
        eval.violations[0].centroid_col,
        CentroidCol0::new(10).unwrap()
    );
    assert_eq!(
        eval.violations[0].defect,
        ConstructDefect::Substituted {
            query_pos: QueryCol0::new(10).unwrap(),
            actual: Residue::G,
        }
    );
}
