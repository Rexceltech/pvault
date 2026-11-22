use super::arena::{
    FlatGsTable, REUSABLE_ARENA_CLAMP_BYTES, canonical_domain_instance_key,
    format_stockholm_member_accession,
};
use super::framing::{
    FramingConfig, RawStockholmFrameReader, StockholmBlockBuilder, StockholmFrameEvent,
};
use super::*;
use std::io::{BufRead, Cursor, Read};

/// Self-contained legacy sequential Stockholm reference parser used solely for bit-for-bit
/// differential equivalence verification against the pipelined/parallel/SIMD implementation.
mod legacy_reference {
    use super::*;

    #[derive(Clone, Debug, Default)]
    struct LegacyGs {
        description: String,
        tax_id: Option<TaxId>,
        uniprot_ac: Option<String>,
    }

    impl LegacyGs {
        fn into_resolved_header(self, raw_name: &str) -> (String, String, Option<TaxId>) {
            let enriched_acc =
                format_stockholm_member_accession(raw_name, self.uniprot_ac.as_deref());
            let tax = self
                .tax_id
                .filter(|t| t.get() > 0)
                .or_else(|| extract_tax_id(&self.description))
                .or_else(|| extract_uniprot_mnemonic_tax_id(raw_name))
                .or_else(|| extract_uniprot_mnemonic_tax_id(&enriched_acc));
            (enriched_acc, self.description, tax)
        }
    }

    struct LegacyBlock {
        family_ac: String,
        family_id: String,
        gs: HashMap<String, LegacyGs>,
        seq_order: Vec<String>,
        aln_len: usize,
        row_offsets: Vec<u32>,
        col_arena: Vec<u32>,
        res_arena: Vec<Residue>,
    }

    fn parse_gs_uniprot_ac(rest: &str) -> Option<&str> {
        let first_tok = rest.split([';', ' ', '\t']).find(|s| !s.is_empty())?;
        let stem = first_tok.split('.').next().unwrap_or(first_tok).trim();
        pvault_storage::pdom::is_canonical_uniprot_accession(stem).then_some(stem)
    }

    #[derive(Default)]
    struct LegacyBlockAccum {
        family_ac: String,
        family_id: String,
        gs: HashMap<String, LegacyGs>,
        seq_order: Vec<String>,
        aln_len: usize,
        row_offsets: Vec<u32>,
        col_arena: Vec<u32>,
        res_arena: Vec<Residue>,
        interleaved: Option<HashMap<String, Vec<u8>>>,
    }

    impl LegacyBlockAccum {
        fn new() -> Self {
            Self {
                row_offsets: vec![0],
                ..Self::default()
            }
        }

        fn push_gs(&mut self, gs_str: &str) {
            let gs_trimmed = gs_str.trim_start();
            let mut parts = gs_trimmed.split_whitespace();
            if let (Some(seq_name), Some(feat)) = (parts.next(), parts.next()) {
                let after_name = gs_trimmed[seq_name.len()..].trim_start();
                let rest = after_name.get(feat.len()..).unwrap_or("").trim();
                let is_de_os = feat == "DE" || feat == "OS";
                let parsed_ac = (feat == "AC").then(|| parse_gs_uniprot_ac(rest)).flatten();
                let tax = extract_tax_id(rest);
                if !is_de_os && tax.is_none() && parsed_ac.is_none() {
                    return;
                }
                let entry = self.gs.entry(seq_name.to_string()).or_default();
                if is_de_os {
                    if !entry.description.is_empty() {
                        entry.description.push(' ');
                    }
                    entry.description.push_str(rest);
                }
                if let Some(t) = tax {
                    entry.tax_id = Some(t);
                }
                if let Some(ac) = parsed_ac {
                    entry.uniprot_ac = Some(ac.to_owned());
                }
            }
        }

        fn push_seq(&mut self, name: &str, row_bytes: &[u8]) -> anyhow::Result<()> {
            if self.interleaved.is_none()
                && self.seq_order.first().is_some_and(|first| first == name)
            {
                let mut map = HashMap::with_capacity(self.seq_order.len());
                for (idx, seq_name) in self.seq_order.iter().enumerate() {
                    let mut dense = vec![b'-'; self.aln_len];
                    let s = self.row_offsets[idx] as usize;
                    let e = self.row_offsets[idx + 1] as usize;
                    for (&c, &r) in self.col_arena[s..e].iter().zip(&self.res_arena[s..e]) {
                        dense[c as usize] = r.to_ascii_upper();
                    }
                    map.insert(seq_name.clone(), dense);
                }
                self.interleaved = Some(map);
            }
            if let Some(map) = &mut self.interleaved {
                if let Some(existing) = map.get_mut(name) {
                    existing.extend_from_slice(row_bytes);
                } else {
                    self.seq_order.push(name.to_string());
                    map.insert(name.to_string(), row_bytes.to_vec());
                }
            } else {
                if self.seq_order.is_empty() {
                    self.aln_len = row_bytes.len();
                } else if row_bytes.len() != self.aln_len {
                    anyhow::bail!(
                        "Stockholm alignment length mismatch for {name}: {} != {}",
                        row_bytes.len(),
                        self.aln_len
                    );
                }
                self.seq_order.push(name.to_string());
                for (col, &b) in row_bytes.iter().enumerate() {
                    if b != b'-' && b != b'.' {
                        self.col_arena.push(u32::try_from(col)?);
                        self.res_arena
                            .push(Residue::from_ascii(b).unwrap_or(Residue::X));
                    }
                }
                self.row_offsets.push(u32::try_from(self.col_arena.len())?);
            }
            Ok(())
        }

        fn flush_into(&mut self, blocks: &mut Vec<LegacyBlock>) -> anyhow::Result<()> {
            if self.seq_order.is_empty() {
                *self = Self::new();
                return Ok(());
            }
            if let Some(map) = self.interleaved.take() {
                self.row_offsets.clear();
                self.row_offsets.push(0);
                self.col_arena.clear();
                self.res_arena.clear();
                self.aln_len = map.get(&self.seq_order[0]).map_or(0, Vec::len);
                for name in &self.seq_order {
                    let row = map
                        .get(name)
                        .ok_or_else(|| anyhow::anyhow!("Missing interleaved row for {name}"))?;
                    if row.len() != self.aln_len {
                        anyhow::bail!(
                            "Stockholm alignment length mismatch for {name}: {} != {}",
                            row.len(),
                            self.aln_len
                        );
                    }
                    for (col, &b) in row.iter().enumerate() {
                        if b != b'-' && b != b'.' {
                            self.col_arena.push(u32::try_from(col)?);
                            self.res_arena
                                .push(Residue::from_ascii(b).unwrap_or(Residue::X));
                        }
                    }
                    self.row_offsets.push(u32::try_from(self.col_arena.len())?);
                }
            }
            blocks.push(LegacyBlock {
                family_ac: std::mem::take(&mut self.family_ac),
                family_id: std::mem::take(&mut self.family_id),
                gs: std::mem::take(&mut self.gs),
                seq_order: std::mem::take(&mut self.seq_order),
                aln_len: std::mem::replace(&mut self.aln_len, 0),
                row_offsets: std::mem::replace(&mut self.row_offsets, vec![0]),
                col_arena: std::mem::take(&mut self.col_arena),
                res_arena: std::mem::take(&mut self.res_arena),
            });
            Ok(())
        }
    }

    fn parse_blocks(input: &[u8]) -> anyhow::Result<Vec<LegacyBlock>> {
        let mut reader = Cursor::new(input);
        let mut raw_line = Vec::new();
        let mut blocks = Vec::new();
        let mut acc = LegacyBlockAccum::new();

        loop {
            raw_line.clear();
            if reader.read_until(b'\n', &mut raw_line)? == 0 {
                break;
            }
            let line = String::from_utf8_lossy(&raw_line);
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("# STOCKHOLM") {
                continue;
            }
            if trimmed == "//" {
                acc.flush_into(&mut blocks)?;
                continue;
            }
            if let Some(gf) = trimmed.strip_prefix("#=GF ") {
                let gf = gf.trim_start();
                if let Some(id_val) = gf.strip_prefix("ID ") {
                    acc.family_id = id_val.trim().to_string();
                } else if let Some(ac_val) = gf.strip_prefix("AC ") {
                    let raw_ac = ac_val.trim();
                    acc.family_ac = raw_ac.split('.').next().unwrap_or(raw_ac).to_string();
                }
                continue;
            }
            if let Some(gs_str) = trimmed.strip_prefix("#=GS ") {
                acc.push_gs(gs_str);
                continue;
            }
            if trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            if let (Some(name), Some(aln_str)) = (parts.next(), parts.next()) {
                acc.push_seq(name, aln_str.as_bytes())?;
            }
        }

        acc.flush_into(&mut blocks)?;
        Ok(blocks)
    }

    fn block_key(b: &LegacyBlock) -> &str {
        if b.family_ac.is_empty() {
            &b.family_id
        } else {
            &b.family_ac
        }
    }

    fn build_single(block: LegacyBlock) -> anyhow::Result<IngestCluster> {
        let num_seqs = block.seq_order.len();
        let medoid_idx = select_consensus_medoid_index(
            num_seqs,
            block.aln_len,
            &block.row_offsets,
            &block.col_arena,
            &block.res_arena,
        );
        let c_start = block.row_offsets[medoid_idx] as usize;
        let c_end = block.row_offsets[medoid_idx + 1] as usize;
        let c_cols = &block.col_arena[c_start..c_end];
        let centroid: Vec<Residue> = block.res_arena[c_start..c_end].to_vec();
        let centroid_len = centroid.len();
        let mut col_counts = vec![[0u32; Residue::COUNT]; centroid_len];
        for (c_idx, &res) in centroid.iter().enumerate() {
            col_counts[c_idx][res.as_usize()] += 1;
        }
        let mut gs = block.gs;
        let mut members = Vec::with_capacity(num_seqs);
        let c_name = &block.seq_order[medoid_idx];
        let (c_acc, c_desc, c_tax) = gs
            .remove(c_name)
            .unwrap_or_default()
            .into_resolved_header(c_name);
        let c_term = resolve_stockholm_termini(&c_acc, &c_desc);
        members.push(
            IngestMember::centroid(c_acc, c_desc, c_tax, u16::try_from(centroid_len)?)
                .with_termini(c_term),
        );
        for pos in 1..num_seqs {
            let orig_idx = if pos == medoid_idx { 0 } else { pos };
            let s = block.row_offsets[orig_idx] as usize;
            let e = block.row_offsets[orig_idx + 1] as usize;
            let enc = encode_stockholm_member_delta(
                c_cols,
                &centroid,
                &block.col_arena[s..e],
                &block.res_arena[s..e],
                &mut col_counts,
            )?;
            let name = &block.seq_order[orig_idx];
            let (acc, desc, tax) = gs
                .remove(name)
                .unwrap_or_default()
                .into_resolved_header(name);
            let term = resolve_stockholm_termini(&acc, &desc);
            members.push(
                IngestMember::aligned_member(
                    acc,
                    desc,
                    tax,
                    enc.seq_len,
                    enc.pct_id,
                    enc.cov,
                    enc.delta,
                )
                .with_termini(term),
            );
        }
        let col_entropy_bins = compute_column_entropy_bins(centroid_len, &col_counts);
        let fam_ac = if block.family_ac.is_empty() {
            block.family_id.clone()
        } else {
            block.family_ac
        };
        Ok(IngestCluster {
            family_accession: fam_ac,
            family_id_name: block.family_id,
            centroid,
            col_entropy_bins,
            members,
        })
    }

    pub(super) fn parse_single_tier(input: &[u8]) -> anyhow::Result<Vec<IngestCluster>> {
        parse_blocks(input)?.into_iter().map(build_single).collect()
    }

    pub(super) fn parse_single_tier_parallel_build(
        input: &[u8],
    ) -> anyhow::Result<Vec<IngestCluster>> {
        parse_blocks(input)?
            .into_par_iter()
            .with_max_len(1)
            .map(build_single)
            .collect()
    }

    pub(super) fn parse_multi_tier(
        seed: &[u8],
        full: &[u8],
    ) -> anyhow::Result<Vec<(IngestCluster, Vec<u8>)>> {
        let mut seed_map: HashMap<String, LegacyBlock> = HashMap::new();
        let mut seed_order: Vec<String> = Vec::new();
        for b in parse_blocks(seed)? {
            let k = block_key(&b).to_owned();
            if let std::collections::hash_map::Entry::Vacant(v) = seed_map.entry(k.clone()) {
                seed_order.push(k);
                v.insert(b);
            }
        }
        let mut out = Vec::new();
        for b_full in parse_blocks(full)? {
            let b_seed = seed_map.remove(block_key(&b_full));
            out.push(merge_pair(b_seed, Some(b_full))?);
        }
        for k in seed_order {
            if let Some(b_seed) = seed_map.remove(&k) {
                out.push(merge_pair(Some(b_seed), None)?);
            }
        }
        Ok(out)
    }

    struct LegacyMergeState {
        centroid: Vec<Residue>,
        col_counts: Vec<[u32; Residue::COUNT]>,
        members: Vec<IngestMember>,
        tiers: Vec<u8>,
        acc_to_idx: HashMap<String, usize>,
    }

    impl LegacyMergeState {
        fn push_member(
            &mut self,
            tier_bit: u8,
            ref_cols: &[u32],
            raw_name: &str,
            g: LegacyGs,
            m_cols_res: (&[u32], &[Residue]),
            do_index: bool,
        ) -> anyhow::Result<()> {
            let (m_cols, m_res) = m_cols_res;
            if let Some(&idx) = self.acc_to_idx.get(raw_name) {
                self.tiers[idx] |= tier_bit;
                return Ok(());
            }
            let (acc, desc, tax) = g.into_resolved_header(raw_name);
            let ck = canonical_domain_instance_key(&acc);
            if let Some(&idx) = self
                .acc_to_idx
                .get(&acc)
                .or_else(|| self.acc_to_idx.get(&ck))
                .filter(|&&idx| usize::from(self.members[idx].seq_len) == m_res.len())
            {
                self.tiers[idx] |= tier_bit;
                return Ok(());
            }
            let enc = encode_stockholm_member_delta(
                ref_cols,
                &self.centroid,
                m_cols,
                m_res,
                &mut self.col_counts,
            )?;
            let term = resolve_stockholm_termini(&acc, &desc);
            let idx = self.members.len();
            if do_index {
                self.acc_to_idx.entry(raw_name.to_owned()).or_insert(idx);
                if acc != raw_name {
                    self.acc_to_idx.entry(acc.clone()).or_insert(idx);
                }
                self.acc_to_idx.entry(ck).or_insert(idx);
            }
            self.members.push(
                IngestMember::aligned_member(
                    acc,
                    desc,
                    tax,
                    enc.seq_len,
                    enc.pct_id,
                    enc.cov,
                    enc.delta,
                )
                .with_termini(term),
            );
            self.tiers.push(tier_bit);
            Ok(())
        }
    }

    fn map_legacy_centroid_cols(
        sec: &LegacyBlock,
        c_raw: &str,
        c_canon: &str,
        centroid_len: usize,
    ) -> Vec<u32> {
        if let Some(idx) = sec.seq_order.iter().position(|n| n == c_raw)
            && (sec.row_offsets[idx + 1] - sec.row_offsets[idx]) as usize == centroid_len
        {
            let s = sec.row_offsets[idx] as usize;
            let e = sec.row_offsets[idx + 1] as usize;
            return sec.col_arena[s..e].to_vec();
        }
        if let Some(idx) = sec.seq_order.iter().position(|n| {
            let ac = sec.gs.get(n).and_then(|g| g.uniprot_ac.as_deref());
            canonical_domain_instance_key(&format_stockholm_member_accession(n, ac)) == c_canon
        }) && (sec.row_offsets[idx + 1] - sec.row_offsets[idx]) as usize == centroid_len
        {
            let s = sec.row_offsets[idx] as usize;
            let e = sec.row_offsets[idx + 1] as usize;
            return sec.col_arena[s..e].to_vec();
        }
        let mut occ = vec![0u32; sec.aln_len];
        for &c in &sec.col_arena {
            if (c as usize) < occ.len() {
                occ[c as usize] += 1;
            }
        }
        let mut by_occ: Vec<(u32, u32)> = (0..sec.aln_len)
            .filter_map(|c| u32::try_from(c).ok().map(|cu32| (occ[c], cu32)))
            .collect();
        by_occ.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        by_occ.truncate(centroid_len);
        let mut chosen: Vec<u32> = by_occ.into_iter().map(|(_, c)| c).collect();
        chosen.sort_unstable();
        chosen
    }

    fn merge_pair(
        seed: Option<LegacyBlock>,
        full: Option<LegacyBlock>,
    ) -> anyhow::Result<(IngestCluster, Vec<u8>)> {
        let (primary_bit, mut primary, secondary) = match (seed, full) {
            (Some(s), Some(f)) => (PfamTier::Seed.bit(), s, Some(f)),
            (Some(s), None) => (PfamTier::Seed.bit(), s, None),
            (None, Some(f)) => (PfamTier::Full.bit(), f, None),
            (None, None) => anyhow::bail!("empty"),
        };
        let num_primary = primary.seq_order.len();
        let medoid_idx = select_consensus_medoid_index(
            num_primary,
            primary.aln_len,
            &primary.row_offsets,
            &primary.col_arena,
            &primary.res_arena,
        );
        let c_start = primary.row_offsets[medoid_idx] as usize;
        let c_end = primary.row_offsets[medoid_idx + 1] as usize;
        let c_cols = primary.col_arena[c_start..c_end].to_vec();
        let centroid = primary.res_arena[c_start..c_end].to_vec();
        let mut col_counts = vec![[0u32; Residue::COUNT]; centroid.len()];
        for (i, &r) in centroid.iter().enumerate() {
            col_counts[i][r.as_usize()] += 1;
        }
        let mut acc_to_idx: HashMap<String, usize> = HashMap::new();
        let index_primary = secondary.is_some();

        let c_raw = primary.seq_order[medoid_idx].clone();
        let (c_acc, c_desc, c_tax) = primary
            .gs
            .remove(&c_raw)
            .unwrap_or_default()
            .into_resolved_header(&c_raw);
        let c_canon = canonical_domain_instance_key(&c_acc);
        if index_primary {
            acc_to_idx.entry(c_raw.clone()).or_insert(0);
            if c_acc != c_raw {
                acc_to_idx.entry(c_acc.clone()).or_insert(0);
            }
            acc_to_idx.entry(c_canon.clone()).or_insert(0);
        }
        let c_term = resolve_stockholm_termini(&c_acc, &c_desc);
        let mut st = LegacyMergeState {
            members: vec![
                IngestMember::centroid(c_acc, c_desc, c_tax, u16::try_from(centroid.len())?)
                    .with_termini(c_term),
            ],
            tiers: vec![primary_bit],
            centroid,
            col_counts,
            acc_to_idx,
        };

        for pos in 1..num_primary {
            let orig_idx = if pos == medoid_idx { 0 } else { pos };
            let raw_name = primary.seq_order[orig_idx].clone();
            let s = primary.row_offsets[orig_idx] as usize;
            let e = primary.row_offsets[orig_idx + 1] as usize;
            let g = primary.gs.remove(&raw_name).unwrap_or_default();
            st.push_member(
                primary_bit,
                &c_cols,
                &raw_name,
                g,
                (&primary.col_arena[s..e], &primary.res_arena[s..e]),
                index_primary,
            )?;
        }

        if let Some(sec) = secondary {
            merge_secondary_legacy(&mut st, sec, &c_raw, &c_canon)?;
        }

        let col_entropy_bins = compute_column_entropy_bins(st.centroid.len(), &st.col_counts);
        let fam_ac = if primary.family_ac.is_empty() {
            primary.family_id.clone()
        } else {
            primary.family_ac
        };
        Ok((
            IngestCluster {
                family_accession: fam_ac,
                family_id_name: primary.family_id,
                centroid: st.centroid,
                col_entropy_bins,
                members: st.members,
            },
            st.tiers,
        ))
    }

    fn merge_secondary_legacy(
        st: &mut LegacyMergeState,
        mut sec: LegacyBlock,
        c_raw: &str,
        c_canon: &str,
    ) -> anyhow::Result<()> {
        let sec_bit = PfamTier::Full.bit();
        let has_new = sec.seq_order.iter().any(|n| !st.acc_to_idx.contains_key(n));
        if has_new {
            let mapped_c_cols = map_legacy_centroid_cols(&sec, c_raw, c_canon, st.centroid.len());
            for idx in 0..sec.seq_order.len() {
                let raw_name = sec.seq_order[idx].clone();
                let s = sec.row_offsets[idx] as usize;
                let e = sec.row_offsets[idx + 1] as usize;
                let g = sec.gs.remove(&raw_name).unwrap_or_default();
                st.push_member(
                    sec_bit,
                    &mapped_c_cols,
                    &raw_name,
                    g,
                    (&sec.col_arena[s..e], &sec.res_arena[s..e]),
                    false,
                )?;
            }
        } else {
            for n in &sec.seq_order {
                if let Some(&idx) = st.acc_to_idx.get(n) {
                    st.tiers[idx] |= sec_bit;
                }
            }
        }
        Ok(())
    }
}

/// Custom `BufRead` splitting input at exact caller-specified chunk sizes (including 1-byte
/// chunks or boundaries landing immediately after `//` and inside trailing spaces before `\r\n`).
struct ScriptedChunkBufRead<'a> {
    data: &'a [u8],
    pos: usize,
    chunk_sizes: Vec<usize>,
    step: usize,
}

impl<'a> ScriptedChunkBufRead<'a> {
    fn fixed(data: &'a [u8], chunk_size: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk_sizes: vec![chunk_size.max(1)],
            step: 0,
        }
    }

    fn scripted(data: &'a [u8], chunk_sizes: Vec<usize>) -> Self {
        Self {
            data,
            pos: 0,
            chunk_sizes,
            step: 0,
        }
    }
}

impl Read for ScriptedChunkBufRead<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let avail = self.fill_buf()?;
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for ScriptedChunkBufRead<'_> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.pos >= self.data.len() {
            return Ok(&[]);
        }
        let sz = if self.chunk_sizes.len() == 1 {
            self.chunk_sizes[0]
        } else {
            self.chunk_sizes.get(self.step).copied().unwrap_or(1).max(1)
        };
        let end = (self.pos + sz).min(self.data.len());
        Ok(&self.data[self.pos..end])
    }

    fn consume(&mut self, amt: usize) {
        let prev_end = {
            let sz = if self.chunk_sizes.len() == 1 {
                self.chunk_sizes[0]
            } else {
                self.chunk_sizes.get(self.step).copied().unwrap_or(1).max(1)
            };
            (self.pos + sz).min(self.data.len())
        };
        self.pos = (self.pos + amt).min(self.data.len());
        if self.pos >= prev_end && self.chunk_sizes.len() > 1 {
            self.step += 1;
        }
    }
}

fn assert_clusters_bit_identical(actual: &[IngestCluster], expected: &[IngestCluster]) {
    assert_eq!(actual.len(), expected.len(), "cluster count mismatch");
    for (ci, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a.family_accession, e.family_accession, "cluster {ci} ac");
        assert_eq!(a.family_id_name, e.family_id_name, "cluster {ci} id");
        assert_eq!(a.centroid, e.centroid, "cluster {ci} centroid");
        assert_eq!(
            a.col_entropy_bins, e.col_entropy_bins,
            "cluster {ci} entropy"
        );
        assert_eq!(a.members.len(), e.members.len(), "cluster {ci} members len");
        for (mi, (am, em)) in a.members.iter().zip(e.members.iter()).enumerate() {
            assert_eq!(am.accession, em.accession, "cluster {ci} member {mi} acc");
            assert_eq!(
                am.description, em.description,
                "cluster {ci} member {mi} desc"
            );
            assert_eq!(am.tax_id, em.tax_id, "cluster {ci} member {mi} tax");
            assert_eq!(am.seq_len, em.seq_len, "cluster {ci} member {mi} len");
            assert_eq!(
                am.pct_id_to_centroid, em.pct_id_to_centroid,
                "cluster {ci} member {mi} pct_id"
            );
            assert_eq!(
                am.cov_to_centroid, em.cov_to_centroid,
                "cluster {ci} member {mi} cov"
            );
            assert_eq!(am.termini, em.termini, "cluster {ci} member {mi} termini");
            assert_eq!(
                am.delta_from_centroid, em.delta_from_centroid,
                "cluster {ci} member {mi} delta"
            );
        }
    }
}

#[test]
fn test_detect_pfam_tier_from_path_seed_full_and_rejects_retired_rp() {
    assert_eq!(
        detect_pfam_tier_from_path(Path::new("/data/Pfam-A.seed.gz")),
        Some(PfamTier::Seed)
    );
    assert_eq!(
        detect_pfam_tier_from_path(Path::new("/data/Pfam-A.full.gz")),
        Some(PfamTier::Full)
    );
    assert_eq!(
        detect_pfam_tier_from_path(Path::new("/data/Pfam-A.rp15.gz")),
        None
    );
    assert_eq!(
        detect_pfam_tier_from_path(Path::new("/data/Pfam-A.rp35.gz")),
        None
    );
}

#[test]
fn test_multi_tier_spooled_stockholm_preserves_mnemonic_tax_ids_and_dedups_seed_full()
-> anyhow::Result<()> {
    let seed_sto = "\
# STOCKHOLM 1.0
#=GF ID 7tm_1
#=GF AC PF00001.24
#=GS OPRD_MOUSE/66-318 DE P32300.1
#=GS OPRM_HUMAN/70-322 DE P35372.2
OPRD_MOUSE/66-318 ACDEFGHIKLMNPQRSTVWY
OPRM_HUMAN/70-322 ACDEFGHIKLMNPQRSTVWY
//
# STOCKHOLM 1.0
#=GF ID SeedOnlyFam
#=GF AC PF09999.1
P99999_HUMAN/1-20 ACDEFGHIKLMNPQRSTVWY
//
";
    let full_sto = "\
# STOCKHOLM 1.0
#=GF ID FullOnlyFam
#=GF AC PF08888.1
Q88888/1-20 ACDEFGHIKLMNPQRSTVWY
//
# STOCKHOLM 1.0
#=GF ID 7tm_1
#=GF AC PF00001.24
#=GS OPRD_MOUSE/66-318 DE P32300.1
#=GS Q9BXC0_HUMAN/42-298 DE Q9BXC0.1
OPRD_MOUSE/66-318 ACDEFGHIKLMNPQRSTVWY
Q9BXC0_HUMAN/42-298 ACDEFGHIKLMNPQRSTVWY
A0A3P6HNI8.1/186-212 ACDEFGHIKLMNPQRSTVWY
//
";
    let mut clusters = Vec::new();
    let count = parse_pfam_multi_tier_stockholm(
        Cursor::new(seed_sto.as_bytes()),
        Some(Cursor::new(full_sto.as_bytes())),
        |cluster, tiers| {
            clusters.push((cluster, tiers));
            Ok(())
        },
    )?;
    assert_eq!(count, 3);
    let fam1 = clusters
        .iter()
        .find(|(c, _)| c.family_accession == "PF00001")
        .expect("PF00001");
    let by_acc: HashMap<&str, (Option<TaxId>, u8)> = fam1
        .0
        .members
        .iter()
        .zip(&fam1.1)
        .map(|(m, &t)| (m.accession.as_str(), (m.tax_id, t)))
        .collect();
    assert_eq!(
        by_acc.get("OPRD_MOUSE/66-318"),
        Some(&(
            TaxId::new(10090),
            PfamTier::Seed.bit() | PfamTier::Full.bit()
        ))
    );
    assert_eq!(
        by_acc.get("OPRM_HUMAN/70-322"),
        Some(&(TaxId::new(9606), PfamTier::Seed.bit()))
    );
    assert_eq!(
        by_acc.get("Q9BXC0_HUMAN/42-298"),
        Some(&(TaxId::new(9606), PfamTier::Full.bit()))
    );
    assert_eq!(
        by_acc.get("A0A3P6HNI8.1/186-212"),
        Some(&(None, PfamTier::Full.bit()))
    );
    let full_only = clusters
        .iter()
        .find(|(c, _)| c.family_accession == "PF08888")
        .expect("PF08888");
    assert_eq!(full_only.1, vec![PfamTier::Full.bit()]);
    let seed_only = clusters
        .iter()
        .find(|(c, _)| c.family_accession == "PF09999")
        .expect("PF09999");
    assert_eq!(seed_only.1, vec![PfamTier::Seed.bit()]);
    Ok(())
}

#[test]
fn test_stockholm_gs_ac_enriches_trembl_and_unifies_cross_tier_protein_stems() -> anyhow::Result<()>
{
    let seed_sto = "\
# STOCKHOLM 1.0
#=GF ID Recep_L_domain
#=GF AC PF01030.25
#=GS EGFR_HUMAN/57-76 AC P00533.4
#=GS A0A023GPK8_9BACT/12-31 AC A0A023GPK8.1
EGFR_HUMAN/57-76       ACDEFGHIKLMNPQRSTVWY
A0A023GPK8_9BACT/12-31 ACDEFGHIKLMNPQRSTVWY
//
";
    let full_sto = "\
# STOCKHOLM 1.0
#=GF ID Recep_L_domain
#=GF AC PF01030.25
P00533.4/57-76     ACDEFGHIKLMNPQRSTVWY
A0A023GPK8.1/12-32 ACDEFGHIKLMNPQRSTVWY
//
";
    let mut clusters = Vec::new();
    parse_pfam_multi_tier_stockholm(
        Cursor::new(seed_sto.as_bytes()),
        Some(Cursor::new(full_sto.as_bytes())),
        |cluster, tiers| {
            clusters.push((cluster, tiers));
            Ok(())
        },
    )?;
    assert_eq!(clusters.len(), 1);
    let (cluster, tiers) = &clusters[0];
    assert_eq!(cluster.members.len(), 3);
    assert_eq!(tiers[0], PfamTier::Seed.bit() | PfamTier::Full.bit());
    assert!(
        cluster.members[0]
            .accession
            .contains("P00533|EGFR_HUMAN/57-76")
    );
    assert_eq!(
        cluster.members[1].accession,
        "tr|A0A023GPK8|A0A023GPK8_9BACT/12-31"
    );
    assert_eq!(
        pvault_storage::pdom::extract_uniprot_protein_stem(&cluster.members[1].accession),
        pvault_storage::pdom::extract_uniprot_protein_stem(&cluster.members[2].accession),
    );
    Ok(())
}

#[test]
fn test_stockholm_wide_alignment_exceeding_u16_max_columns() -> anyhow::Result<()> {
    let pad_left = ".".repeat(66_000);
    let pad_right = ".".repeat(4_000);
    let row_a = format!("{pad_left}ACDEFGHIKL{pad_right}");
    let row_b = format!("{pad_left}ACDEFGHIKM{pad_right}");
    let seed_sto =
        format!("# STOCKHOLM 1.0\n#=GF ID WideFam\n#=GF AC PF77777.1\nP10001/1-10 {row_a}\n//\n");
    let full_sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID WideFam\n#=GF AC PF77777.1\nP10001/1-10 {row_a}\nP10002/1-10 {row_b}\n//\n"
    );
    let mut clusters = Vec::new();
    let n = parse_pfam_multi_tier_stockholm(
        Cursor::new(seed_sto.as_bytes()),
        Some(Cursor::new(full_sto.as_bytes())),
        |c, t| {
            clusters.push((c, t));
            Ok(())
        },
    )?;
    assert_eq!(n, 1);
    assert_eq!(clusters[0].0.members.len(), 2);
    assert_eq!(
        clusters[0].1,
        vec![
            PfamTier::Seed.bit() | PfamTier::Full.bit(),
            PfamTier::Full.bit()
        ]
    );
    Ok(())
}

fn build_differential_single_tier_corpus() -> Vec<u8> {
    let mut corpus: Vec<u8> = Vec::new();
    // 1. Empty block, comment lines, URL with embedded "//", CRLF, non-UTF8 in #=GS DE and seq name,
    //    non-consecutive DE + OS + empty DE trailing-space parity, ignored DR line, and trailing spaces on "//  \r\n".
    corpus.extend_from_slice(b"# STOCKHOLM 1.0\r\n# empty block\r\n//\r\n");
    corpus.extend_from_slice(b"# STOCKHOLM 1.0\r\n#=GF ID Edge_Fam\r\n#=GF AC PF00100.7\r\n");
    corpus.extend_from_slice(b"#=GF CC Ref http://pfam.xfam.org/family/PF00100 // keep\r\n");
    corpus.extend_from_slice(b"//not_a_terminator_line\r\n");
    corpus.extend_from_slice(b"#=GS S1_HUMAN/1-10 AC P12345.2\r\n");
    corpus.extend_from_slice(b"#=GS S1_HUMAN/1-10 DE Alpha ");
    corpus.extend_from_slice(&[0xFF, 0xFE]);
    corpus.extend_from_slice(b" beta\r\n");
    corpus.extend_from_slice(b"#=GS S2_MOUSE/1-10 DE FirstDesc\r\n");
    corpus.extend_from_slice(b"#=GS S1_HUMAN/1-10 OS Homo sapiens OX=9606\r\n");
    corpus.extend_from_slice(b"#=GS S1_HUMAN/1-10 DE\r\n");
    corpus.extend_from_slice(b"#=GS S1_HUMAN/1-10 DR PDB; 1ABC A; 1-10;\r\n");
    // Non-UTF8 sequence name matching its #=GS entry
    corpus.extend_from_slice(b"#=GS BAD");
    corpus.extend_from_slice(&[0x80]);
    corpus.extend_from_slice(b"SEQ/1-10 DE NonUtf8Name OX=562\r\n");
    corpus.extend_from_slice(b"S1_HUMAN/1-10   ....ACDE--FGHI..KL..\r\n");
    corpus.extend_from_slice(b"S2_MOUSE/1-10   ....ACDE--FGHI..KM.. extra_tok\r\n");
    corpus.extend_from_slice(b"BAD");
    corpus.extend_from_slice(&[0x80]);
    corpus.extend_from_slice(b"SEQ/1-10   ....ACDF--FGHI..KL..\r\n");
    corpus.extend_from_slice(b"  //   \r\n");

    // 2. Interleaved Stockholm where final stanza is SHORTER than earlier stanzas!
    corpus
        .extend_from_slice(b"# STOCKHOLM 1.0\n#=GF ID Interleaved_ShortTail\n#=GF AC PF00200.1\n");
    for s in 0..8 {
        corpus.extend_from_slice(format!("#=GS ISEQ_{s}/1-24 DE Interleaved {s}\n").as_bytes());
    }
    for stanza in 0..3 {
        let width = if stanza < 2 { 40 } else { 15 };
        for s in 0..8 {
            let mut row = vec![b'.'; width];
            row[0] = b'A' + u8::try_from((s + stanza) % 20).expect("fits u8");
            row[width - 1] = b'V';
            corpus.extend_from_slice(format!("ISEQ_{s}/1-24 ").as_bytes());
            corpus.extend_from_slice(&row);
            corpus.push(b'\n');
        }
    }
    corpus.extend_from_slice(b"//\n");

    // 3. Multi-family corpus with cross-slice empty #=GS DE and high-gap rows (for forced-giant test).
    for fam in 0..12 {
        corpus.extend_from_slice(
            format!(
                "# STOCKHOLM 1.0\n#=GF ID Multi_{fam}\n#=GF AC PF{:05}.3\n",
                300 + fam
            )
            .as_bytes(),
        );
        corpus.extend_from_slice(b"#=GS M0_HUMAN/1-12 DE Initial\n");
        for seq in 0..24 {
            corpus.extend_from_slice(
                format!("#=GS M{seq}_HUMAN/1-12 AC Q{:05}.1\n", fam * 100 + seq).as_bytes(),
            );
        }
        // Empty DE appearing far later (in a later parallel sub-slice under forced-giant mode!)
        corpus.extend_from_slice(b"#=GS M0_HUMAN/1-12 DE\n");
        for seq in 0..24 {
            let mut row = vec![b'.'; 96];
            for k in (0..96).step_by(8) {
                row[k] = b'-';
            }
            for r in 0..12 {
                row[r * 7 + 1] = b"ACDEFGHIKLMN"[(r + seq + fam) % 12];
            }
            corpus.extend_from_slice(format!("M{seq}_HUMAN/1-12 ").as_bytes());
            corpus.extend_from_slice(&row);
            corpus.push(b'\n');
        }
        // Omit final "//" on the very last family to test EOF flush parity.
        if fam + 1 < 12 {
            corpus.extend_from_slice(b"//\n");
        }
    }
    corpus
}

#[test]
fn test_differential_equivalence_single_tier_edge_cases_chunk_splits_and_forced_giant()
-> anyhow::Result<()> {
    let corpus = build_differential_single_tier_corpus();
    let expected = legacy_reference::parse_single_tier(&corpus)?;

    // Mode A: Standard production config
    let mut actual_std = Vec::new();
    parse_stockholm_stream(Cursor::new(&corpus), |c| {
        actual_std.push(c);
        Ok(())
    })?;
    assert_clusters_bit_identical(&actual_std, &expected);

    // Mode B: 1-byte chunked BufRead (splits EVERY `//`, space, `\r`, `\n` across fill_buf calls!)
    let mut actual_1b = Vec::new();
    parse_stockholm_stream(ScriptedChunkBufRead::fixed(&corpus, 1), |c| {
        actual_1b.push(c);
        Ok(())
    })?;
    assert_clusters_bit_identical(&actual_1b, &expected);

    // Mode C: Explicit adversarial chunk split landing immediately after `//` and inside trailing spaces before `\r\n`
    let term_idx = corpus
        .windows(7)
        .position(|w| w == b"  //   ")
        .expect("find terminator");
    let splits = vec![
        term_idx + 4, // ends immediately after `  //`
        2,            // two trailing spaces
        1,            // third trailing space
        1,            // `\r`
        1,            // `\n`
        4096,
    ];
    let mut actual_scripted = Vec::new();
    parse_stockholm_stream(ScriptedChunkBufRead::scripted(&corpus, splits), |c| {
        actual_scripted.push(c);
        Ok(())
    })?;
    assert_clusters_bit_identical(&actual_scripted, &expected);

    // Mode D: Forced-giant chunk-parallel config (forces giant chunk splitting + parallel sub-slices
    //         on BOTH normal families AND the interleaved shorter-final-stanza family inside Chunk 0!)
    let giant_cfg = FramingConfig {
        max_frame: 512,
        giant_chunk: 640,
        min_giant_parallel: 64,
    };
    let mut actual_giant = Vec::new();
    parse_stockholm_stream_with_config(Cursor::new(&corpus), giant_cfg, |c| {
        actual_giant.push(c);
        Ok(())
    })?;
    assert_clusters_bit_identical(&actual_giant, &expected);

    // Mode E: Forced-giant with Chunk 0 large enough to contain ALL interleaved stanzas (shorter final stanza mid-slice in Chunk 0!)
    let chunk0_interleaved_cfg = FramingConfig {
        max_frame: 256,
        giant_chunk: 16 * 1024,
        min_giant_parallel: 64,
    };
    let mut actual_giant_c0 = Vec::new();
    parse_stockholm_stream_with_config(Cursor::new(&corpus), chunk0_interleaved_cfg, |c| {
        actual_giant_c0.push(c);
        Ok(())
    })?;
    assert_clusters_bit_identical(&actual_giant_c0, &expected);

    Ok(())
}

#[test]
fn test_differential_equivalence_multi_tier_out_of_order_and_forced_giant() -> anyhow::Result<()> {
    let seed = "\
# STOCKHOLM 1.0
#=GF ID FamA
#=GF AC PF01001.5
#=GS P11111_HUMAN/1-10 AC P11111.1
#=GS P11111_HUMAN/1-10 DE Seed kinase
#=GS P22222_MOUSE/1-10 DE Mouse kinase OX=10090
P11111_HUMAN/1-10 ..ACDE--FGHI..KL..
P22222_MOUSE/1-10 ..ACDE--FGHM..KL..
//
# STOCKHOLM 1.0
#=GF ID SeedOnly
#=GF AC PF09001.1
S90001_YEAST/1-10 ACDEFGHIKL
//
# STOCKHOLM 1.0
#=GF ID FamB
#=GF AC PF01002.2
#=GS Q33333_ECOLI/1-10 AC Q33333.1
Q33333_ECOLI/1-10 ---ACDEFGHIKL---
//
";
    let full = "\
# STOCKHOLM 1.0
#=GF ID FullOnly
#=GF AC PF08001.1
F80001/1-10 ....ACDEFGHIKL....
//
# STOCKHOLM 1.0
#=GF ID FamB
#=GF AC PF01002.2
Q33333.1/1-10 ......---ACDEFGHIKL---......
Q44444_ARATH/1-10 ..---ACDEFGHIKM---..........
//
# STOCKHOLM 1.0
#=GF ID FamA
#=GF AC PF01001.5
#=GS P11111_HUMAN/1-10 AC P11111.1
#=GS P33333_DANRE/1-10 DE Danio kinase OX=7955
P11111_HUMAN/1-10 ....ACDE----FGHI....KL....
P33333_DANRE/1-10 ....ACDF----FGHI....KL....
//
";
    let expected = legacy_reference::parse_multi_tier(seed.as_bytes(), full.as_bytes())?;
    let expected_clusters: Vec<IngestCluster> = expected.iter().map(|(c, _)| c.clone()).collect();
    let expected_tiers: Vec<Vec<u8>> = expected.iter().map(|(_, t)| t.clone()).collect();

    for cfg in [
        FramingConfig::default(),
        FramingConfig {
            max_frame: 96,
            giant_chunk: 128,
            min_giant_parallel: 32,
        },
    ] {
        let mut actual_clusters = Vec::new();
        let mut actual_tiers = Vec::new();
        parse_pfam_multi_tier_stockholm_with_config(
            Cursor::new(seed.as_bytes()),
            Some(Cursor::new(full.as_bytes())),
            None,
            cfg,
            |c, t| {
                actual_clusters.push(c);
                actual_tiers.push(t);
                Ok(())
            },
        )?;
        assert_clusters_bit_identical(&actual_clusters, &expected_clusters);
        assert_eq!(actual_tiers, expected_tiers);
    }
    Ok(())
}

#[test]
fn test_malformed_alignment_length_mismatch_reports_first_offending_sequence() {
    use std::fmt::Write as _;
    let mut bad = String::from("# STOCKHOLM 1.0\n#=GF ID BadFam\n#=GF AC PF99999.1\n");
    for i in 0..10 {
        let _ = writeln!(bad, "GOOD_{i:02} ........ACDEFGHIKL........");
    }
    bad.push_str("FIRST_BAD ........ACDEF\n");
    for i in 10..20 {
        let _ = writeln!(bad, "GOOD_{i:02} ........ACDEFGHIKL........");
    }
    bad.push_str("SECOND_BAD ....AC\n//\n");

    let err_std = parse_stockholm_stream(Cursor::new(bad.as_bytes()), |_| Ok(()))
        .expect_err("must reject mismatched row length");
    assert!(
        err_std.to_string().contains("FIRST_BAD"),
        "expected FIRST_BAD, got: {err_std}"
    );

    let giant_cfg = FramingConfig {
        max_frame: 128,
        giant_chunk: 4096,
        min_giant_parallel: 64,
    };
    let err_giant =
        parse_stockholm_stream_with_config(Cursor::new(bad.as_bytes()), giant_cfg, |_| Ok(()))
            .expect_err("giant chunk path must reject mismatched row length");
    assert!(
        err_giant.to_string().contains("FIRST_BAD"),
        "giant chunk path must report deterministic FIRST_BAD, got: {err_giant}"
    );
}

#[test]
fn test_flat_gs_table_and_builder_capacity_clamping() -> anyhow::Result<()> {
    let mut gs = FlatGsTable::new();
    for i in 0..200 {
        gs.parse_gs_line_bytes(format!("SEQ_{i:04}/1-20 AC P{i:05}.1").as_bytes())?;
        gs.parse_gs_line_bytes(format!("SEQ_{i:04}/1-20 DE Part1_{i}").as_bytes())?;
    }
    // Non-adjacent OS + empty DE appended later to test multi-chunk linking and trailing space.
    gs.parse_gs_line_bytes(b"SEQ_0007/1-20 OS Organism OX=9606")?;
    gs.parse_gs_line_bytes(b"SEQ_0007/1-20 DE")?;
    let (acc, desc, tax) = gs.resolve_header("SEQ_0007/1-20");
    assert_eq!(acc, "tr|P00007|SEQ_0007/1-20");
    assert_eq!(desc, "Part1_7 Organism OX=9606 ");
    assert_eq!(tax, TaxId::new(9606));

    // Verify oversized builder arenas clamp cleanly back within REUSABLE_ARENA_CLAMP_BYTES.
    let mut builder = StockholmBlockBuilder::new();
    builder.col_arena.reserve(4 * 1024 * 1024); // 16 MiB > 8 MiB clamp
    builder.clear_and_clamp();
    assert!(
        builder.col_arena.capacity() * core::mem::size_of::<u32>() <= REUSABLE_ARENA_CLAMP_BYTES
    );
    Ok(())
}

#[test]
fn test_frame_reader_bounds_buffer_on_large_contiguous_cursor() -> anyhow::Result<()> {
    use std::fmt::Write as _;
    // Build a ~24 KiB contiguous single-family corpus (much larger than max_frame + giant_chunk)
    // followed by a small second family without a trailing `//`, backed by `Cursor<&[u8]>` so
    // `fill_buf()` always exposes the entire remaining slice.
    let mut corpus = String::from("# STOCKHOLM 1.0\n#=GF AC PF99991.1\n#=GF ID Giant_Bounded\n");
    for i in 0..320 {
        let _ = writeln!(
            corpus,
            "SEQ_{i:04}/1-40   ACDEFGHIKLMNPQRSTVWY....ACDEFGHIKLMNPQRSTVWY"
        );
    }
    corpus.push_str("//\n# STOCKHOLM 1.0\n#=GF AC PF99992.1\n#=GF ID Tail_No_Term\n");
    for i in 0..64 {
        let _ = writeln!(corpus, "TAIL_{i:03}/1-20   ACDEFGHIKLMNPQRSTVWY");
    }

    let cfg = FramingConfig {
        max_frame: 1_024,
        giant_chunk: 512,
        min_giant_parallel: 256,
    };
    let bound = cfg.max_frame + cfg.giant_chunk;
    let mut reader = RawStockholmFrameReader::new(Cursor::new(corpus.as_bytes()), cfg);
    let mut slab = Vec::new();
    let mut giant_chunks = 0usize;
    let mut complete_frames = 0usize;
    while let Some(ev) = reader.next_event(&mut slab)? {
        assert!(
            reader.buffered_len() <= bound,
            "RawStockholmFrameReader buffered {} bytes > bound {} on contiguous Cursor",
            reader.buffered_len(),
            bound
        );
        match ev {
            StockholmFrameEvent::GiantBlockChunk { .. } => giant_chunks += 1,
            StockholmFrameEvent::CompleteFrameSpan { .. } => complete_frames += 1,
        }
    }
    assert!(
        giant_chunks >= 20,
        "expected multi-refill giant chunking, got only {giant_chunks} chunks"
    );
    assert_eq!(
        complete_frames, 0,
        "tail block > max_frame also chunks cleanly"
    );

    // Verify full parse produces bit-identical output to legacy reference.
    let expected = legacy_reference::parse_single_tier_parallel_build(corpus.as_bytes())?;
    let mut actual = Vec::new();
    parse_stockholm_stream_with_config(Cursor::new(corpus.as_bytes()), cfg, |c| {
        actual.push(c);
        Ok(())
    })?;
    assert_clusters_bit_identical(&actual, &expected);
    Ok(())
}

#[test]
#[ignore = "Real-corpus Pfam-A.seed.gz parse throughput & VmHWM measurement"]
fn bench_real_pfam_seed_gz_parse_rss() -> anyhow::Result<()> {
    let path = Path::new("/build/data/Pfam-A.seed.gz");
    if !path.is_file() {
        anyhow::bail!("Missing {}", path.display());
    }
    let gz_bytes = std::fs::metadata(path)?.len();
    let t0 = std::time::Instant::now();
    let reader = crate::a3m_ingest::open_buffered_stream(path)?;
    let mut total_members = 0usize;
    let clusters = parse_stockholm_stream(reader, |cluster| {
        total_members += cluster.members.len();
        Ok(())
    })?;
    let elapsed = t0.elapsed();
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let vm_hwm = status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .unwrap_or("VmHWM: unknown");
    let gz_mib = f64::from(u32::try_from(gz_bytes)?) / (1024.0 * 1024.0);
    let mb_s = gz_mib / elapsed.as_secs_f64();
    println!(
        "PFAM_SEED_GZ_BENCH clusters={clusters} members={total_members} gz_mib={gz_mib:.2} elapsed_s={:.3} throughput_mib_s={mb_s:.2} {vm_hwm}",
        elapsed.as_secs_f64(),
    );
    Ok(())
}

fn build_homologous_90pct_gapped_fixture(
    num_families: usize,
    seqs_per_family: usize,
    aln_cols: usize,
) -> anyhow::Result<Vec<u8>> {
    use std::io::Write as _;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let species = ["HUMAN", "MOUSE", "ECOLI", "YEAST", "ARATH", "DANRE"];
    let mut raw_sto = Vec::with_capacity(num_families * seqs_per_family * (aln_cols + 96));
    let mut row_buf = vec![b'.'; aln_cols];
    let active_residues = aln_cols / 10;
    for fam in 0..num_families {
        writeln!(raw_sto, "# STOCKHOLM 1.0")?;
        writeln!(raw_sto, "#=GF ID Synth_Fam_{fam:04}")?;
        writeln!(raw_sto, "#=GF AC PF{:05}.12", 10_000 + fam)?;
        writeln!(
            raw_sto,
            "#=GF CC See http://pfam.example.org/family/PF{:05}",
            10_000 + fam
        )?;
        for seq in 0..seqs_per_family {
            let sp = species[(fam + seq) % species.len()];
            let tid = 9606 + ((fam + seq) % 256);
            let acc_num = fam * seqs_per_family + seq;
            let name = format!("A0A{acc_num:07X}_{sp}/12-131");
            writeln!(raw_sto, "#=GS {name} AC A0A{acc_num:07X}.1")?;
            writeln!(
                raw_sto,
                "#=GS {name} DE Synthetic domain protein {fam} variant {seq}"
            )?;
            writeln!(raw_sto, "#=GS {name} OS Organism_{tid} OX={tid}")?;
            writeln!(raw_sto, "#=GS {name} DR PDB; 1ABC A; 12-131;")?;
        }
        for seq in 0..seqs_per_family {
            let sp = species[(fam + seq) % species.len()];
            let acc_num = fam * seqs_per_family + seq;
            let name = format!("A0A{acc_num:07X}_{sp}/12-131");
            for (c, slot) in row_buf.iter_mut().enumerate() {
                *slot = if c % 4 == 0 { b'-' } else { b'.' };
            }
            for r in 0..active_residues {
                let col = (r * 9 + 1) % aln_cols;
                let aa_idx = if (r + seq) % 7 == 0 {
                    (fam * 13 + seq * 3 + r * 7) % alphabet.len()
                } else {
                    (fam * 13 + r * 7) % alphabet.len()
                };
                row_buf[col] = alphabet[aa_idx];
            }
            if seq % 8 == 3 {
                row_buf[(seq * 17 + 4) % aln_cols] = b'g';
            }
            write!(raw_sto, "{name:<28} ")?;
            raw_sto.extend_from_slice(&row_buf);
            raw_sto.push(b'\n');
        }
        raw_sto.extend_from_slice(b"//\n");
    }
    Ok(raw_sto)
}

#[test]
#[ignore = "Apples-to-apples legacy vs RM-132 homologous 90%-gapped Stockholm timing"]
fn bench_homologous_90pct_gapped_legacy_vs_new() -> anyhow::Result<()> {
    const ITERS: u32 = 5;
    let raw_sto = build_homologous_90pct_gapped_fixture(64, 256, 1_200)?;

    // Warm up once and verify bit-exact equivalence
    let leg_check = legacy_reference::parse_single_tier_parallel_build(&raw_sto)?;
    let mut new_check = Vec::new();
    parse_stockholm_stream(Cursor::new(&raw_sto), |c| {
        new_check.push(c);
        Ok(())
    })?;
    assert_clusters_bit_identical(&new_check, &leg_check);

    let t_leg = std::time::Instant::now();
    for _ in 0..ITERS {
        let res = legacy_reference::parse_single_tier_parallel_build(&raw_sto)?;
        std::hint::black_box(res.len());
    }
    let leg_ms = t_leg.elapsed().as_secs_f64() * 1000.0 / f64::from(ITERS);

    let t_new = std::time::Instant::now();
    for _ in 0..ITERS {
        let mut cnt = 0usize;
        parse_stockholm_stream(Cursor::new(&raw_sto), |c| {
            cnt += c.members.len();
            Ok(())
        })?;
        std::hint::black_box(cnt);
    }
    let new_ms = t_new.elapsed().as_secs_f64() * 1000.0 / f64::from(ITERS);

    let mib = f64::from(u32::try_from(raw_sto.len())?) / (1024.0 * 1024.0);
    println!(
        "HOMOLOGOUS_90PCT_RAW mib={mib:.2} legacy_ms={leg_ms:.2} ({:.1} MiB/s) new_ms={new_ms:.2} ({:.1} MiB/s) speedup={:.2}x",
        mib / (leg_ms / 1000.0),
        mib / (new_ms / 1000.0),
        leg_ms / new_ms
    );
    Ok(())
}
