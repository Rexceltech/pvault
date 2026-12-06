//! `HHsearch 1.5` `.hhm`, `.a3m`, `.cs219` Formatters & Sorted `ffindex` Builder
//! (`pvault_query::service::colabfold::hhsearch_db::format`).

use super::profile_math::{
    CANONICAL_AA_COUNT, ComputedHmmProfile, FlatProjectedMsa, TemplateDsspTrack,
    blosum62_null_scores,
};
use core::fmt::Write as _;

/// Maximum sanitized description bytes emitted on the `.hhm` `NAME` header line.
const MAX_HHM_DESCRIPTION_BYTES: usize = 120;

/// Materialized per-template `pdb70` entry bytes (pre-NUL termination).
#[derive(Clone, Debug)]
pub(super) struct SynthesizedPdb70Entry {
    /// Case-preserved `<pdb4_lower>_<chain_label>` ASCII key.
    pub(super) key: String,
    pub(super) a3m_bytes: Vec<u8>,
    pub(super) hhm_bytes: Vec<u8>,
    pub(super) cs219_bytes: Vec<u8>,
}

/// Complete 6-file `pdb70` `HHsearch` database payload bundle ready for `.tar.gz` archiving.
#[derive(Clone, Debug, Default)]
pub(super) struct Pdb70FfindexFiles {
    pub(super) a3m_ffdata: Vec<u8>,
    pub(super) a3m_ffindex: Vec<u8>,
    pub(super) hhm_ffdata: Vec<u8>,
    pub(super) hhm_ffindex: Vec<u8>,
    pub(super) cs219_ffdata: Vec<u8>,
    pub(super) cs219_ffindex: Vec<u8>,
}

impl Pdb70FfindexFiles {
    /// Total uncompressed bytes across all 6 `pdb70_*.ff*` files.
    #[inline]
    #[must_use]
    pub(super) fn total_bytes(&self) -> usize {
        self.a3m_ffdata
            .len()
            .saturating_add(self.a3m_ffindex.len())
            .saturating_add(self.hhm_ffdata.len())
            .saturating_add(self.hhm_ffindex.len())
            .saturating_add(self.cs219_ffdata.len())
            .saturating_add(self.cs219_ffindex.len())
    }
}

/// Sanitizes a `.p3d` chain description for a single-line `.hhm` `NAME` header: replaces ASCII
/// control bytes (`< 0x20`, `0x7F`) with spaces, collapses leading/trailing whitespace, and
/// truncates cleanly on a UTF-8 boundary to `<= MAX_HHM_DESCRIPTION_BYTES`.
#[must_use]
pub(super) fn sanitize_hhm_description(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_HHM_DESCRIPTION_BYTES));
    let mut prev_space = true;
    for ch in raw.chars() {
        let mapped = if ch.is_control() || ch == '\t' {
            ' '
        } else {
            ch
        };
        if mapped == ' ' {
            if prev_space {
                continue;
            }
            prev_space = true;
        } else {
            prev_space = false;
        }
        if out.len() + mapped.len_utf8() > MAX_HHM_DESCRIPTION_BYTES {
            break;
        }
        out.push(mapped);
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

#[inline]
fn write_opt_score(buf: &mut String, score: Option<u32>) {
    match score {
        Some(v) => {
            let _ = write!(buf, "{v}\t");
        }
        None => buf.push_str("*\t"),
    }
}

/// Formats a single template's `pdb70_a3m` record (`>ss_dssp`, `>ss_pred`, `>ss_conf`,
/// `><key>`, followed by projected homolog rows).
#[must_use]
pub(super) fn format_template_a3m(
    key: &str,
    msa: &FlatProjectedMsa,
    dssp: &TemplateDsspTrack,
) -> Vec<u8> {
    let len = msa.seq_len();
    let est =
        (len + 32) * 4 + msa.a3m_headers_buf.len() + msa.a3m_seqs_buf.len() + msa.num_rows * 4;
    let mut out = Vec::with_capacity(est);

    out.extend_from_slice(b">ss_dssp\n");
    out.extend_from_slice(&dssp.dssp);
    out.push(b'\n');
    out.extend_from_slice(b">ss_pred PSIPRED predicted secondary structure\n");
    out.extend_from_slice(&dssp.pred);
    out.push(b'\n');
    out.extend_from_slice(b">ss_conf PSIPRED confidence values\n");
    out.extend_from_slice(&dssp.conf);
    out.push(b'\n');
    out.push(b'>');
    out.extend_from_slice(key.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(&msa.master_seq);
    out.push(b'\n');

    for idx in 0..msa.homolog_count() {
        if let Some((hdr, seq)) = msa.homolog_a3m_row(idx) {
            out.push(b'>');
            out.extend_from_slice(hdr);
            out.push(b'\n');
            out.extend_from_slice(seq);
            out.push(b'\n');
        }
    }
    out
}

/// Formats a single template's spec-compliant `HHsearch 1.5` `.hhm` record.
#[must_use]
pub(super) fn format_template_hhm(
    key: &str,
    description: &str,
    msa: &FlatProjectedMsa,
    dssp: &TemplateDsspTrack,
    profile: &ComputedHmmProfile,
) -> Vec<u8> {
    let len = msa.seq_len();
    let m = msa.num_rows;
    let desc = sanitize_hhm_description(description);
    let mut out = String::with_capacity(512 + len.saturating_mul(160));

    out.push_str("HHsearch 1.5\n");
    if desc.is_empty() {
        let _ = writeln!(out, "NAME  {key}");
    } else {
        let _ = writeln!(out, "NAME  {key} {desc}");
    }
    out.push_str("FAM   \n");
    out.push_str("COM   pvault-hhsearch-db\n");
    out.push_str("DATE  1970-01-01\n");
    let _ = writeln!(
        out,
        "LENG  {len} match states, {len} columns in multiple alignment\n"
    );
    let _ = writeln!(out, "FILT  {m} out of {m} sequences passed filter");
    let _ = writeln!(out, "NEFF  {:.1} ", profile.global_neff);
    out.push_str("SEQ\n");
    out.push_str(">ss_dssp\n");
    out.push_str(core::str::from_utf8(&dssp.dssp).unwrap_or(""));
    out.push('\n');
    out.push_str(">ss_pred PSIPRED predicted secondary structure\n");
    out.push_str(core::str::from_utf8(&dssp.pred).unwrap_or(""));
    out.push('\n');
    out.push_str(">ss_conf PSIPRED confidence values\n");
    out.push_str(core::str::from_utf8(&dssp.conf).unwrap_or(""));
    out.push('\n');
    out.push_str(">Consensus\n");
    out.push_str(core::str::from_utf8(&profile.consensus).unwrap_or(""));
    out.push('\n');
    let _ = writeln!(out, ">{key}");
    out.push_str(core::str::from_utf8(&msa.master_seq).unwrap_or(""));
    out.push_str("\n#\n");

    let null_scores = blosum62_null_scores();
    out.push_str("NULL   ");
    for s in null_scores {
        let _ = write!(out, "{s}\t");
    }
    out.push('\n');
    out.push_str("HMM    A\tC\tD\tE\tF\tG\tH\tI\tK\tL\tM\tN\tP\tQ\tR\tS\tT\tV\tW\tY\t\n");
    out.push_str("       M->M\tM->I\tM->D\tI->M\tI->I\tD->M\tD->D\tNeff\tNeff_I\tNeff_D\n");
    out.push_str("       ");
    for s in profile.start_trans {
        write_opt_score(&mut out, s);
    }
    out.push_str("*\t*\t*\t\n");

    for col in 0..len {
        let k = col + 1;
        let aa_ch = char::from(msa.master_seq[col]);
        let _ = write!(out, "{aa_ch} {k:<4} ");
        let em_start = col * CANONICAL_AA_COUNT;
        for &score in &profile.emissions[em_start..em_start + CANONICAL_AA_COUNT] {
            write_opt_score(&mut out, score);
        }
        let _ = writeln!(out, "{k}");

        let tr = &profile.transitions[col];
        out.push_str("       ");
        for score in tr.trans {
            write_opt_score(&mut out, score);
        }
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t\n",
            tr.neff_m_milli, tr.neff_i_milli, tr.neff_d_milli
        );
    }
    out.push_str("//\n");
    out.into_bytes()
}

fn decimal_digits_len(mut n: usize) -> usize {
    let mut d = 1usize;
    while n >= 10 {
        n /= 10;
        d += 1;
    }
    d
}

/// Sorts `entries` in strict ascending ASCII lexicographical byte order by `key.as_bytes()`,
/// checks the cumulative uncompressed payload budget `max_remaining_bytes` **before** allocating
/// the 6 `ffindex` buffers, and packs `pdb70_{a3m,hhm,cs219}.ff{data,index}` with exact NUL
/// termination (`offset_next == offset + length`).
pub(super) fn build_sorted_ffindex_files(
    entries: &mut [SynthesizedPdb70Entry],
    max_remaining_bytes: usize,
    total_cap_bytes: usize,
) -> anyhow::Result<Pdb70FfindexFiles> {
    entries.sort_unstable_by(|a, b| a.key.as_bytes().cmp(b.key.as_bytes()));

    let mut a3m_data_len = 0usize;
    let mut hhm_data_len = 0usize;
    let mut cs219_data_len = 0usize;
    let mut a3m_idx_len = 0usize;
    let mut hhm_idx_len = 0usize;
    let mut cs219_idx_len = 0usize;

    for e in entries.iter() {
        let key_len = e.key.len();
        let a_len = e.a3m_bytes.len().saturating_add(1);
        let h_len = e.hhm_bytes.len().saturating_add(1);
        let c_len = e.cs219_bytes.len().saturating_add(1);

        // `<key>\t<offset>\t<length>\n` = key_len + digits(offset) + digits(length) + 3
        a3m_idx_len = a3m_idx_len
            .saturating_add(key_len)
            .saturating_add(decimal_digits_len(a3m_data_len))
            .saturating_add(decimal_digits_len(a_len))
            .saturating_add(3);
        hhm_idx_len = hhm_idx_len
            .saturating_add(key_len)
            .saturating_add(decimal_digits_len(hhm_data_len))
            .saturating_add(decimal_digits_len(h_len))
            .saturating_add(3);
        cs219_idx_len = cs219_idx_len
            .saturating_add(key_len)
            .saturating_add(decimal_digits_len(cs219_data_len))
            .saturating_add(decimal_digits_len(c_len))
            .saturating_add(3);

        a3m_data_len = a3m_data_len.saturating_add(a_len);
        hhm_data_len = hhm_data_len.saturating_add(h_len);
        cs219_data_len = cs219_data_len.saturating_add(c_len);
    }

    let total_ff_bytes = a3m_data_len
        .saturating_add(a3m_idx_len)
        .saturating_add(hhm_data_len)
        .saturating_add(hhm_idx_len)
        .saturating_add(cs219_data_len)
        .saturating_add(cs219_idx_len);
    if total_ff_bytes > max_remaining_bytes {
        let combined = total_cap_bytes
            .saturating_sub(max_remaining_bytes)
            .saturating_add(total_ff_bytes);
        anyhow::bail!(
            "ColabFold template batch uncompressed payload ({combined} bytes, including {total_ff_bytes} bytes of pdb70 ffindex profiles) exceeds maximum of {total_cap_bytes} bytes"
        );
    }

    let mut files = Pdb70FfindexFiles {
        a3m_ffdata: Vec::with_capacity(a3m_data_len),
        a3m_ffindex: Vec::with_capacity(a3m_idx_len),
        hhm_ffdata: Vec::with_capacity(hhm_data_len),
        hhm_ffindex: Vec::with_capacity(hhm_idx_len),
        cs219_ffdata: Vec::with_capacity(cs219_data_len),
        cs219_ffindex: Vec::with_capacity(cs219_idx_len),
    };

    for e in entries.iter() {
        append_ffindex_record(
            &mut files.a3m_ffdata,
            &mut files.a3m_ffindex,
            &e.key,
            &e.a3m_bytes,
        );
        append_ffindex_record(
            &mut files.hhm_ffdata,
            &mut files.hhm_ffindex,
            &e.key,
            &e.hhm_bytes,
        );
        append_ffindex_record(
            &mut files.cs219_ffdata,
            &mut files.cs219_ffindex,
            &e.key,
            &e.cs219_bytes,
        );
    }

    Ok(files)
}

#[inline]
fn append_ffindex_record(ffdata: &mut Vec<u8>, ffindex: &mut Vec<u8>, key: &str, payload: &[u8]) {
    let offset = ffdata.len();
    ffdata.extend_from_slice(payload);
    ffdata.push(0u8);
    let length = payload.len().saturating_add(1);
    let line = format!("{key}\t{offset}\t{length}\n");
    ffindex.extend_from_slice(line.as_bytes());
}
