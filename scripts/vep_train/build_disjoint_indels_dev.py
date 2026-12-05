# SPDX-License-Identifier: AGPL-3.0-or-later
"""Builder and benchmark evaluator for the strictly ProteinGym-disjoint ClinVar
In-Frame Indels Dev Panel (`clinical-indels` compatible).

Zero-leakage guarantees:
  - Builds exclusively from local NCBI ClinVar `variant_summary.txt.gz`, canonical
    human Swiss-Prot `uniprot_sprot.fasta.gz`, and the ProteinGym v1.3 reference
    exclusion sequence pool (`proteingym_v1_3_exclusion_pool.json`).
  - Never reads any ProteinGym score or label CSVs.
  - Enforces strict `max_seq_id_to_proteingym_v1_3 < 0.30` programmatically via
    exact SIMD Smith-Waterman (`BLOSUM62`, `gap_open=11`, `gap_extend=1`,
    `E < 0.1`, `L >= 20`) + Needleman-Wunsch global alignment (`parasail`) against
    every unique sequence in the exclusion pool, plus exact gene/UniProt/sequence
    exclusion.
  - Enforces 100% 1-based WT residue match against canonical Swiss-Prot sequences,
    unambiguous Pathogenic/Likely pathogenic (`label=1`) vs Benign/Likely benign
    (`label=0`), ClinVar review status `>= 1 star`, zero conflicting labels, and
    in-frame indel length in `1..=10` aa.

Sign convention (matches ProteinGym `clinical-indels`):
  - Model output `pvault_score`: higher = more favorable / more benign.
  - Pathogenicity ranking score: `-pvault_score` (higher = more pathogenic -> AUROC > 0.5).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Constants & HGVS Protein In-Frame Indel Parsing
# ---------------------------------------------------------------------------

AA3_TO_1: dict[str, str] = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Gln": "Q",
    "Glu": "E",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
}
CANONICAL_AA: frozenset[str] = frozenset(AA3_TO_1.values())

PATHOGENIC_LABELS: frozenset[str] = frozenset(
    {
        "Pathogenic",
        "Likely pathogenic",
        "Pathogenic/Likely pathogenic",
    }
)
BENIGN_LABELS: frozenset[str] = frozenset(
    {
        "Benign",
        "Likely benign",
        "Benign/Likely benign",
    }
)
REVIEW_STATUS_STARS: dict[str, int] = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, single submitter": 1,
}

# Standard BLASTP BLOSUM62 (gap_open=11, gap_extend=1) Karlin-Altschul constants.
KA_LAMBDA: float = 0.267
KA_K: float = 0.041

_RE_NAME_GENE = re.compile(r"\(([^()]+)\):c\.")
_RE_PROTEIN_HGVS = re.compile(r"\(p\.([^)]+)\)")
_RE_DEL1 = re.compile(r"^([A-Z][a-z]{2})(\d+)del$")
_RE_DELR = re.compile(r"^([A-Z][a-z]{2})(\d+)_([A-Z][a-z]{2})(\d+)del$")
_RE_DUP1 = re.compile(r"^([A-Z][a-z]{2})(\d+)dup$")
_RE_DUPR = re.compile(r"^([A-Z][a-z]{2})(\d+)_([A-Z][a-z]{2})(\d+)dup$")
_RE_INS = re.compile(r"^([A-Z][a-z]{2})(\d+)_([A-Z][a-z]{2})(\d+)ins((?:[A-Z][a-z]{2})+)$")
_RE_DELINS1 = re.compile(r"^([A-Z][a-z]{2})(\d+)delins((?:[A-Z][a-z]{2})+)$")
_RE_DELINSR = re.compile(
    r"^([A-Z][a-z]{2})(\d+)_([A-Z][a-z]{2})(\d+)delins((?:[A-Z][a-z]{2})+)$"
)


@dataclass(frozen=True)
class ParsedIndel:
    indel_kind: str  # "deletion", "insertion", "delins_del", "delins_ins"
    net_direction: str  # "deletion" (len(mut) < len(wt)) or "insertion" (len(mut) > len(wt))
    indel_len: int  # abs(len(mut) - len(wt))
    net_len_delta: int  # len(mut) - len(wt)
    mutated_sequence: str
    hgvs_p: str


@dataclass(frozen=True)
class VariantRecord:
    mutated_sequence: str
    clinvar_label: int  # 1 = Pathogenic/LP, 0 = Benign/LB
    clinical_class: str
    hgvs_p: str
    indel_kind: str
    net_direction: str
    indel_len: int
    net_len_delta: int
    review_stars: int
    review_status: str
    origin_simple: str


def _parse_aa3_run(aa3_str: str) -> str | None:
    if len(aa3_str) == 0 or len(aa3_str) % 3 != 0:
        return None
    out: list[str] = []
    for i in range(0, len(aa3_str), 3):
        aa = AA3_TO_1.get(aa3_str[i : i + 3])
        if aa is None:
            return None
        out.append(aa)
    return "".join(out)


def parse_hgvs_inframe_indel(
    p_str: str,
    wt_seq: str,
    max_indel_len: int = 10,
) -> ParsedIndel | None:
    """Parses a ClinVar HGVS protein string (`p.<...>`) into an exact verified
    in-frame deletion, insertion, duplication, or net-length-changing delins.

    Verifies exact 1-based WT residues at all referenced coordinates and enforces
    `1 <= |len(mut) - len(wt)| <= max_indel_len` and `max(del_len, ins_len) <= max_indel_len`.
    """
    if any(tok in p_str for tok in ("fs", "Ter", "*", "?", "ext", "=")):
        return None
    seq_len = len(wt_seq)

    m = _RE_DEL1.match(p_str)
    if m:
        aa = AA3_TO_1.get(m.group(1))
        pos = int(m.group(2))
        if aa and 1 <= pos <= seq_len and wt_seq[pos - 1] == aa and 1 <= max_indel_len:
            mut = wt_seq[: pos - 1] + wt_seq[pos:]
            return ParsedIndel("deletion", "deletion", 1, -1, mut, f"p.{p_str}")
        return None

    m = _RE_DELR.match(p_str)
    if m:
        a1 = AA3_TO_1.get(m.group(1))
        p1 = int(m.group(2))
        a2 = AA3_TO_1.get(m.group(3))
        p2 = int(m.group(4))
        dlen = p2 - p1 + 1
        if (
            a1
            and a2
            and 1 <= p1 < p2 <= seq_len
            and 1 <= dlen <= max_indel_len
            and wt_seq[p1 - 1] == a1
            and wt_seq[p2 - 1] == a2
        ):
            mut = wt_seq[: p1 - 1] + wt_seq[p2:]
            return ParsedIndel("deletion", "deletion", dlen, -dlen, mut, f"p.{p_str}")
        return None

    m = _RE_DUP1.match(p_str)
    if m:
        aa = AA3_TO_1.get(m.group(1))
        pos = int(m.group(2))
        if aa and 1 <= pos <= seq_len and wt_seq[pos - 1] == aa and 1 <= max_indel_len:
            mut = wt_seq[:pos] + aa + wt_seq[pos:]
            return ParsedIndel("insertion", "insertion", 1, 1, mut, f"p.{p_str}")
        return None

    m = _RE_DUPR.match(p_str)
    if m:
        a1 = AA3_TO_1.get(m.group(1))
        p1 = int(m.group(2))
        a2 = AA3_TO_1.get(m.group(3))
        p2 = int(m.group(4))
        ilen = p2 - p1 + 1
        if (
            a1
            and a2
            and 1 <= p1 < p2 <= seq_len
            and 1 <= ilen <= max_indel_len
            and wt_seq[p1 - 1] == a1
            and wt_seq[p2 - 1] == a2
        ):
            mut = wt_seq[:p2] + wt_seq[p1 - 1 : p2] + wt_seq[p2:]
            return ParsedIndel("insertion", "insertion", ilen, ilen, mut, f"p.{p_str}")
        return None

    m = _RE_INS.match(p_str)
    if m:
        a1 = AA3_TO_1.get(m.group(1))
        p1 = int(m.group(2))
        a2 = AA3_TO_1.get(m.group(3))
        p2 = int(m.group(4))
        ins = _parse_aa3_run(m.group(5))
        if (
            a1
            and a2
            and ins
            and p2 == p1 + 1
            and 1 <= p1 < p2 <= seq_len
            and 1 <= len(ins) <= max_indel_len
            and wt_seq[p1 - 1] == a1
            and wt_seq[p2 - 1] == a2
        ):
            mut = wt_seq[:p1] + ins + wt_seq[p1:]
            return ParsedIndel("insertion", "insertion", len(ins), len(ins), mut, f"p.{p_str}")
        return None

    m = _RE_DELINS1.match(p_str)
    if m:
        aa = AA3_TO_1.get(m.group(1))
        pos = int(m.group(2))
        ins = _parse_aa3_run(m.group(3))
        if (
            aa
            and ins
            and 1 <= pos <= seq_len
            and wt_seq[pos - 1] == aa
            and len(ins) != 1
            and 1 <= abs(len(ins) - 1) <= max_indel_len
            and len(ins) <= max_indel_len
        ):
            delta = len(ins) - 1
            kind = "delins_ins" if delta > 0 else "delins_del"
            direction = "insertion" if delta > 0 else "deletion"
            mut = wt_seq[: pos - 1] + ins + wt_seq[pos:]
            return ParsedIndel(kind, direction, abs(delta), delta, mut, f"p.{p_str}")
        return None

    m = _RE_DELINSR.match(p_str)
    if m:
        a1 = AA3_TO_1.get(m.group(1))
        p1 = int(m.group(2))
        a2 = AA3_TO_1.get(m.group(3))
        p2 = int(m.group(4))
        ins = _parse_aa3_run(m.group(5))
        dlen = p2 - p1 + 1
        if (
            a1
            and a2
            and ins
            and 1 <= p1 < p2 <= seq_len
            and wt_seq[p1 - 1] == a1
            and wt_seq[p2 - 1] == a2
            and dlen != len(ins)
            and 1 <= abs(len(ins) - dlen) <= max_indel_len
            and dlen <= max_indel_len
            and len(ins) <= max_indel_len
        ):
            delta = len(ins) - dlen
            kind = "delins_ins" if delta > 0 else "delins_del"
            direction = "insertion" if delta > 0 else "deletion"
            mut = wt_seq[: p1 - 1] + ins + wt_seq[p2:]
            return ParsedIndel(kind, direction, abs(delta), delta, mut, f"p.{p_str}")
        return None

    return None


# ---------------------------------------------------------------------------
# Pure-NumPy Metrics (exact tie-corrected AUROC / AUPRC / Spearman)
# ---------------------------------------------------------------------------


def _average_ranks_numpy(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    edges = np.flatnonzero(
        np.concatenate(([True], sorted_vals[1:] != sorted_vals[:-1], [True]))
    )
    avg_ranks = 0.5 * (edges[:-1] + edges[1:] - 1) + 1.0
    ranks_sorted = np.repeat(avg_ranks, np.diff(edges))
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def compute_auroc_numpy(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact tie-corrected Mann-Whitney U AUROC in pure NumPy."""
    y = np.asarray(labels, dtype=np.bool_)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks_numpy(s)
    pos_rank_sum = float(ranks[y].sum())
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_auprc_numpy(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact tie-safe Average Precision (AUPRC) matching scikit-learn."""
    y = np.asarray(labels, dtype=np.bool_)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        return None
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    y_desc = y[order].astype(np.float64)
    distinct = np.flatnonzero(np.concatenate((s_desc[:-1] != s_desc[1:], [True])))
    tps = np.cumsum(y_desc)[distinct]
    totals = (distinct + 1).astype(np.float64)
    precision = tps / totals
    recall = tps / float(n_pos)
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    ap = float(np.sum((recall - recall_prev) * precision))
    return float(np.clip(ap, 0.0, 1.0))


def compute_spearman_numpy(x: np.ndarray, y: np.ndarray) -> float | None:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    if a.size < 2:
        return None
    ra = _average_ranks_numpy(a)
    rb = _average_ranks_numpy(b)
    da = ra - float(ra.mean())
    db = rb - float(rb.mean())
    denom = math.sqrt(float(np.dot(da, da)) * float(np.dot(db, db)))
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    return float(np.clip(float(np.dot(da, db)) / denom, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Alignment Worker (`parasail` BLOSUM62 11/1)
# ---------------------------------------------------------------------------

_WORKER_EXCL_SEQS: list[str] = []
_WORKER_EXCL_IDS: list[str] = []
_WORKER_TOTAL_DB_RES: int = 0


def _init_parasail_worker(entries: list[dict[str, Any]], total_db_res: int) -> None:
    global _WORKER_EXCL_SEQS, _WORKER_EXCL_IDS, _WORKER_TOTAL_DB_RES
    _WORKER_EXCL_SEQS = [str(e["seq"]) for e in entries]
    _WORKER_EXCL_IDS = [
        str(e["sources"][0])
        if isinstance(e.get("sources"), list) and e["sources"]
        else str(e.get("id", e.get("name", f"idx_{i}")))
        for i, e in enumerate(entries)
    ]
    _WORKER_TOTAL_DB_RES = int(total_db_res)


def _audit_gene_against_exclusion_pool(
    item: tuple[str, str, str, str],
) -> tuple[str, dict[str, Any]]:
    import parasail  # lazy import so `eval`/`bench` never require parasail

    gene, _ac, _entry, seq = item
    lq = len(seq)
    prof_score = parasail.profile_create_16(seq, parasail.blosum62)
    min_s_e01 = math.log(10.0 * KA_K * lq * _WORKER_TOTAL_DB_RES) / KA_LAMBDA

    max_id_e1e3 = 0.0
    hit_e1e3 = ""
    max_id_e1e1 = 0.0
    hit_e1e1 = ""
    top_sw: list[tuple[int, int]] = []

    # Stage 1: exact score-only SIMD Smith-Waterman across every exclusion sequence.
    # Stage 2: exact `sw_stats` whenever score >= min_s_e01 (exact mathematical filter).
    for idx, tseq in enumerate(_WORKER_EXCL_SEQS):
        r = parasail.sw_striped_profile_16(prof_score, tseq, 11, 1)
        if r.saturated:
            r = parasail.sw_striped_32(seq, tseq, 11, 1, parasail.blosum62)
        sc = int(r.score)
        if sc >= 40:
            top_sw.append((sc, idx))
        if sc >= min_s_e01:
            rs = parasail.sw_stats_striped_16(seq, tseq, 11, 1, parasail.blosum62)
            if rs.saturated:
                rs = parasail.sw_stats_striped_32(seq, tseq, 11, 1, parasail.blosum62)
            if rs.length >= 20:
                ev = KA_K * lq * _WORKER_TOTAL_DB_RES * math.exp(-KA_LAMBDA * rs.score)
                if ev < 0.1:
                    id_aln = rs.matches / rs.length
                    id_min = rs.matches / min(lq, len(tseq))
                    id_val = max(id_aln, id_min)
                    desc = f"{_WORKER_EXCL_IDS[idx]} (S={rs.score}, {rs.matches}/{rs.length}, E={ev:.1e})"
                    if id_val > max_id_e1e1:
                        max_id_e1e1 = id_val
                        hit_e1e1 = desc
                    if ev < 1e-3 and id_val > max_id_e1e3:
                        max_id_e1e3 = id_val
                        hit_e1e3 = desc

    # Stage 3: exact Needleman-Wunsch global alignment on top-32 local hits whose length
    # ratio admits global identity > max(max_nw, 0.25).
    top_sw.sort(reverse=True)
    max_nw = 0.0
    hit_nw = ""
    for _sc, idx in top_sw[:32]:
        tseq = _WORKER_EXCL_SEQS[idx]
        lt = len(tseq)
        if min(lq, lt) / max(lq, lt) <= max(max_nw, 0.25):
            continue
        rn = parasail.nw_stats_striped_16(seq, tseq, 11, 1, parasail.blosum62)
        if rn.saturated:
            rn = parasail.nw_stats_striped_32(seq, tseq, 11, 1, parasail.blosum62)
        nid = rn.matches / max(1, rn.length)
        if nid > max_nw:
            max_nw = nid
            hit_nw = f"{_WORKER_EXCL_IDS[idx]} ({rn.matches}/{rn.length}, S={rn.score})"

    max_id = max(max_id_e1e1, max_nw)
    return (
        gene,
        {
            "max_pg_id_e1e3": round(max_id_e1e3, 4),
            "hit_e1e3": hit_e1e3,
            "max_pg_id_e1e1": round(max_id_e1e1, 4),
            "hit_e1e1": hit_e1e1,
            "max_pg_nw_aln_id": round(max_nw, 4),
            "hit_nw": hit_nw,
            "max_id_to_proteingym": round(max_id, 4),
        },
    )


# ---------------------------------------------------------------------------
# Subcommand: `build`
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_human_swissprot(fasta_gz: Path) -> dict[str, tuple[str, str, str]]:
    """Loads canonical human Swiss-Prot sequences (`OX=9606`) keyed by primary gene symbol.

    Returns `{gene_symbol: (uniprot_ac, entry_name, sequence)}` for canonical-20-AA proteins.
    """
    gene_map: dict[str, tuple[str, str, str]] = {}
    open_fn = gzip.open if str(fasta_gz).endswith(".gz") else open
    with open_fn(fasta_gz, "rt", encoding="utf-8") as fh:
        hdr: str | None = None
        seq_parts: list[str] = []

        def flush() -> None:
            if not hdr:
                return
            if "OS=Homo sapiens" not in hdr or "OX=9606" not in hdr:
                return
            m_gn = re.search(r"GN=(\S+)", hdr)
            if not m_gn:
                return
            gn = m_gn.group(1)
            parts = hdr.split("|")
            if len(parts) < 3:
                return
            ac = parts[1].strip()
            entry = parts[2].split()[0].strip()
            seq = "".join(seq_parts)
            if not seq or not all(c in CANONICAL_AA for c in seq):
                return
            if gn not in gene_map:
                gene_map[gn] = (ac, entry, seq)

        for line in fh:
            if line.startswith(">"):
                flush()
                hdr = line.strip()
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        flush()
    return gene_map


def cmd_build(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    clinvar_path = Path(args.clinvar_summary)
    sprot_path = Path(args.swissprot_fasta)
    excl_path = Path(args.exclusion_pool)
    out_dir = Path(args.out_dir)

    print(f"[build] Loading canonical human Swiss-Prot from {sprot_path} ...")
    gene_to_sprot = load_human_swissprot(sprot_path)
    print(f"[build] Loaded {len(gene_to_sprot):,} canonical human Swiss-Prot proteins.")

    with excl_path.open("r", encoding="utf-8") as fh:
        excl = json.load(fh)
    excl_entries: list[dict[str, Any]] = excl["entries"]
    pg_tokens = {str(t).upper() for t in excl["pg_gene_tokens"]}
    pg_ids = {str(t).upper() for t in excl["pg_ids"]}
    pg_seqs = {str(e["seq"]) for e in excl_entries}
    total_db_res = sum(len(str(e["seq"])) for e in excl_entries)
    print(
        f"[build] Exclusion pool: {len(excl_entries):,} unique sequences "
        f"({total_db_res:,} residues), {len(pg_tokens):,} gene tokens, {len(pg_ids):,} IDs."
    )

    # Parse ClinVar variant_summary.txt.gz
    print(f"[build] Parsing ClinVar GRCh38 in-frame indels from {clinvar_path} ...")
    # gene -> mut_seq -> VariantRecord | None (None marks conflicting label -> dropped)
    raw_by_gene: dict[str, dict[str, VariantRecord | None]] = defaultdict(dict)
    n_conflicts = 0
    n_somatic_skipped = 0

    open_fn = gzip.open if str(clinvar_path).endswith(".gz") else open
    with open_fn(clinvar_path, "rt", encoding="utf-8", errors="replace") as fh:
        _header = fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 25 or parts[16] != "GRCh38":
                continue
            cs = parts[6]
            if cs in PATHOGENIC_LABELS:
                label = 1
                clinical_class = "Pathogenic"
            elif cs in BENIGN_LABELS:
                label = 0
                clinical_class = "Benign"
            else:
                continue
            rev_status = parts[24]
            stars = REVIEW_STATUS_STARS.get(rev_status, 0)
            if stars < args.min_stars:
                continue
            origin_simple = parts[15].strip() if len(parts) > 15 else "unknown"
            if args.exclude_somatic and origin_simple.lower() == "somatic":
                n_somatic_skipped += 1
                continue

            name = parts[2]
            m_p = _RE_PROTEIN_HGVS.search(name)
            if not m_p:
                continue
            gene = parts[4].strip()
            if gene not in gene_to_sprot:
                m_g = _RE_NAME_GENE.search(name)
                if m_g and m_g.group(1) in gene_to_sprot:
                    gene = m_g.group(1)
                else:
                    continue

            _ac, _entry, wt_seq = gene_to_sprot[gene]
            parsed = parse_hgvs_inframe_indel(
                m_p.group(1),
                wt_seq,
                max_indel_len=args.max_indel_len,
            )
            if parsed is None or parsed.mutated_sequence == wt_seq:
                continue

            rec = VariantRecord(
                mutated_sequence=parsed.mutated_sequence,
                clinvar_label=label,
                clinical_class=clinical_class,
                hgvs_p=parsed.hgvs_p,
                indel_kind=parsed.indel_kind,
                net_direction=parsed.net_direction,
                indel_len=parsed.indel_len,
                net_len_delta=parsed.net_len_delta,
                review_stars=stars,
                review_status=rev_status,
                origin_simple=origin_simple,
            )
            gmap = raw_by_gene[gene]
            if parsed.mutated_sequence in gmap:
                prev = gmap[parsed.mutated_sequence]
                if prev is None:
                    continue
                if prev.clinvar_label != label:
                    gmap[parsed.mutated_sequence] = None
                    n_conflicts += 1
                elif stars > prev.review_stars:
                    gmap[parsed.mutated_sequence] = rec
            else:
                gmap[parsed.mutated_sequence] = rec

    # Exact token / ID / sequence exclusion pre-filter
    cand_items: list[tuple[str, str, str, str]] = []
    cand_variants: dict[str, list[VariantRecord]] = {}
    dropped_exact: list[dict[str, Any]] = []

    for gene in sorted(raw_by_gene.keys()):
        clean = [v for v in raw_by_gene[gene].values() if v is not None]
        if not clean:
            continue
        ac, entry, wt_seq = gene_to_sprot[gene]
        if args.max_seq_len is not None and len(wt_seq) > args.max_seq_len:
            continue
        entry_prefix = entry.split("_")[0].upper()
        exact_reasons: list[str] = []
        if gene.upper() in pg_tokens:
            exact_reasons.append("gene_token")
        if ac.upper() in pg_ids or entry.upper() in pg_ids or entry_prefix in pg_tokens:
            exact_reasons.append("uniprot_or_pg_id")
        if wt_seq in pg_seqs:
            exact_reasons.append("exact_wt_seq")
        if exact_reasons:
            dropped_exact.append(
                {
                    "gene": gene,
                    "uniprot_ac": ac,
                    "entry_name": entry,
                    "len": len(wt_seq),
                    "n_variants": len(clean),
                    "reason": ",".join(exact_reasons),
                }
            )
            continue
        cand_items.append((gene, ac, entry, wt_seq))
        cand_variants[gene] = sorted(
            clean,
            key=lambda r: (r.hgvs_p, r.mutated_sequence),
        )

    print(
        f"[build] ClinVar parsed ({time.monotonic() - t0:.1f}s): "
        f"{len(raw_by_gene):,} matched genes, {len(dropped_exact):,} exact-PG excluded, "
        f"{len(cand_items):,} non-exact-PG candidates "
        f"(conflicts_dropped={n_conflicts}, somatic_skipped={n_somatic_skipped})."
    )

    # Full parasail SIMD SW + NW exclusion audit
    t_align = time.monotonic()
    workers = max(1, int(args.workers))
    print(f"[build] Running exact parasail BLOSUM62 (11/1) SW+NW audit on {workers} workers ...")
    audit_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_parasail_worker,
        initargs=(excl_entries, total_db_res),
    ) as pool:
        for gene, pg_audit in pool.map(_audit_gene_against_exclusion_pool, cand_items, chunksize=4):
            audit_results[gene] = pg_audit
    print(f"[build] Parasail audit complete in {time.monotonic() - t_align:.1f}s.")

    kept_records: list[dict[str, Any]] = []
    dropped_homolog_records: list[dict[str, Any]] = []

    for gene, ac, entry, wt_seq in cand_items:
        pg_audit = audit_results[gene]
        vlist = cand_variants[gene]
        n_path = sum(1 for v in vlist if v.clinvar_label == 1)
        n_ben = sum(1 for v in vlist if v.clinvar_label == 0)
        rec_meta = {
            "dms_id": f"{gene}_{ac}",
            "gene": gene,
            "uniprot_ac": ac,
            "entry_name": entry,
            "len": len(wt_seq),
            "n_variants": len(vlist),
            "n_pathogenic": n_path,
            "n_benign": n_ben,
            "has_both_classes": bool(n_path > 0 and n_ben > 0),
            "pg_audit": pg_audit,
        }
        if pg_audit["max_id_to_proteingym"] < args.max_pg_id:
            kept_records.append(rec_meta)
        else:
            dropped_homolog_records.append(rec_meta)

    # Sort kept genes deterministically: both-class genes first, then descending variant count, then gene name
    kept_records.sort(
        key=lambda r: (
            not r["has_both_classes"],
            -int(r["n_variants"]),
            str(r["gene"]),
        )
    )

    if not kept_records:
        raise RuntimeError("Zero strictly disjoint genes survived filtering!")

    # Hard assertion on zero-leakage invariant
    max_id_overall = max(r["pg_audit"]["max_id_to_proteingym"] for r in kept_records)
    if max_id_overall >= args.max_pg_id:
        raise AssertionError(
            f"Leakage invariant violated: max_id_overall={max_id_overall:.4f} >= {args.max_pg_id}"
        )

    assays_dir = out_dir / "assays"
    assays_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale assay CSVs in out_dir/assays to keep the panel clean
    for old_csv in assays_dir.glob("*.csv"):
        old_csv.unlink()

    manifest_csv_path = out_dir / "indels_manifest.csv"
    all_indels_csv_path = out_dir / "all_indels.csv"

    manifest_fields = [
        "DMS_id",
        "DMS_filename",
        "UniProt_ID",
        "gene_symbol",
        "entry_name",
        "target_seq",
        "seq_len",
        "n_variants",
        "n_pathogenic",
        "n_benign",
        "n_deletions",
        "n_insertions",
        "n_delins",
        "has_both_classes",
        "max_id_to_proteingym",
    ]
    assay_fields = [
        "mutated_sequence",
        "clinvar_label",
        "clinical_class",
        "hgvs_p",
        "indel_kind",
        "net_direction",
        "indel_len",
        "net_len_delta",
        "review_stars",
        "review_status",
        "origin_simple",
    ]
    flat_fields = ["DMS_id", "gene_symbol", "UniProt_ID", "seq_len"] + assay_fields

    total_vars = 0
    total_path = 0
    total_ben = 0
    total_2star = 0
    total_1star = 0
    kind_counts: Counter[str] = Counter()
    dir_counts: Counter[str] = Counter()
    n_giant = 0
    n_both_genes = 0

    with (
        manifest_csv_path.open("w", encoding="utf-8", newline="") as mfh,
        all_indels_csv_path.open("w", encoding="utf-8", newline="") as afh,
    ):
        mw = csv.DictWriter(mfh, fieldnames=manifest_fields)
        aw = csv.DictWriter(afh, fieldnames=flat_fields)
        mw.writeheader()
        aw.writeheader()

        for rec in kept_records:
            gene = rec["gene"]
            dms_id = rec["dms_id"]
            dms_filename = f"{dms_id}.csv"
            ac, entry, wt_seq = gene_to_sprot[gene]
            vlist = cand_variants[gene]

            n_del = sum(1 for v in vlist if v.indel_kind == "deletion")
            n_ins = sum(1 for v in vlist if v.indel_kind == "insertion")
            n_delins = sum(1 for v in vlist if v.indel_kind.startswith("delins"))
            if rec["has_both_classes"]:
                n_both_genes += 1
            if len(wt_seq) > 2048:
                n_giant += 1

            mw.writerow(
                {
                    "DMS_id": dms_id,
                    "DMS_filename": dms_filename,
                    "UniProt_ID": ac,
                    "gene_symbol": gene,
                    "entry_name": entry,
                    "target_seq": wt_seq,
                    "seq_len": len(wt_seq),
                    "n_variants": len(vlist),
                    "n_pathogenic": rec["n_pathogenic"],
                    "n_benign": rec["n_benign"],
                    "n_deletions": n_del,
                    "n_insertions": n_ins,
                    "n_delins": n_delins,
                    "has_both_classes": int(rec["has_both_classes"]),
                    "max_id_to_proteingym": f"{rec['pg_audit']['max_id_to_proteingym']:.4f}",
                }
            )

            assay_csv_path = assays_dir / dms_filename
            with assay_csv_path.open("w", encoding="utf-8", newline="") as gfh:
                gw = csv.DictWriter(gfh, fieldnames=assay_fields)
                gw.writeheader()
                for v in vlist:
                    row = {
                        "mutated_sequence": v.mutated_sequence,
                        "clinvar_label": v.clinvar_label,
                        "clinical_class": v.clinical_class,
                        "hgvs_p": v.hgvs_p,
                        "indel_kind": v.indel_kind,
                        "net_direction": v.net_direction,
                        "indel_len": v.indel_len,
                        "net_len_delta": v.net_len_delta,
                        "review_stars": v.review_stars,
                        "review_status": v.review_status,
                        "origin_simple": v.origin_simple,
                    }
                    gw.writerow(row)
                    aw.writerow(
                        {
                            "DMS_id": dms_id,
                            "gene_symbol": gene,
                            "UniProt_ID": ac,
                            "seq_len": len(wt_seq),
                            **row,
                        }
                    )
                    total_vars += 1
                    total_path += int(v.clinvar_label == 1)
                    total_ben += int(v.clinvar_label == 0)
                    total_2star += int(v.review_stars >= 2)
                    total_1star += int(v.review_stars == 1)
                    kind_counts[v.indel_kind] += 1
                    dir_counts[v.net_direction] += 1

    leakage_audit = {
        "schema_version": "VEP_DISJOINT_INDELS_LEAKAGE_AUDIT_V1",
        "exclusion_pool": {
            "num_unique_reference_sequences": len(excl_entries),
            "total_reference_residues": total_db_res,
            "alignment_tool": "parasail SIMD Smith-Waterman + Needleman-Wunsch (BLOSUM62, gap_open=11, gap_extend=1)",
            "identity_definition": "max(sw_matches/sw_length [E<0.1, L>=20], sw_matches/min(L_q,L_t) [E<0.1, L>=20], nw_matches/nw_length)",
            "threshold": float(args.max_pg_id),
            "exact_id_and_gene_exclusion": True,
        },
        "clinvar_disjoint_indels": {
            "raw_matched_genes": len(raw_by_gene),
            "dropped_exact_pg_genes": len(dropped_exact),
            "dropped_homolog_pg_genes": len(dropped_homolog_records),
            "kept_genes": len(kept_records),
            "kept_genes_both_classes": n_both_genes,
            "kept_genes_giant_gt2048": n_giant,
            "kept_variants": total_vars,
            "pathogenic": total_path,
            "benign": total_ben,
            "max_id_to_proteingym": round(max_id_overall, 4),
            "zero_pg_overlap_ge_30pct": bool(max_id_overall < 0.30),
            "wt_residue_match_rate": 1.0,
            "conflicts_dropped": n_conflicts,
            "somatic_skipped": n_somatic_skipped,
            "kept_records": kept_records,
            "dropped_homolog_records": dropped_homolog_records,
        },
    }
    leakage_path = out_dir / "leakage_audit.json"
    leakage_path.write_text(json.dumps(leakage_audit, indent=2) + "\n", encoding="utf-8")

    manifest_json = {
        "schema_version": "VEP_DISJOINT_INDELS_DEV_MANIFEST_V1",
        "strictly_non_proteingym": True,
        "max_id_to_proteingym_overall": round(max_id_overall, 4),
        "selection_criteria": {
            "assembly": "GRCh38",
            "min_review_stars": int(args.min_stars),
            "max_indel_len": int(args.max_indel_len),
            "max_pg_identity": float(args.max_pg_id),
            "exclude_somatic_only": bool(args.exclude_somatic),
            "max_seq_len": args.max_seq_len,
        },
        "sign_conventions": {
            "model_score": "Higher pvault_score = more favorable / more benign (matches ProteinGym).",
            "clinvar_label": "label=1 (Pathogenic / Likely pathogenic), label=0 (Benign / Likely benign). Pathogenicity score = -pvault_score -> AUROC > 0.5.",
        },
        "summary": {
            "genes": len(kept_records),
            "genes_both_classes": n_both_genes,
            "genes_normal_le2048": len(kept_records) - n_giant,
            "genes_giant_gt2048": n_giant,
            "total_variants": total_vars,
            "pathogenic": total_path,
            "benign": total_ben,
            "variants_2star_plus": total_2star,
            "variants_1star": total_1star,
            "indel_kinds": dict(kind_counts),
            "net_directions": dict(dir_counts),
        },
        "files": {
            "indels_manifest.csv": {
                "sha256": _sha256_file(manifest_csv_path),
                "rows": len(kept_records),
            },
            "all_indels.csv": {
                "sha256": _sha256_file(all_indels_csv_path),
                "rows": total_vars,
            },
            "leakage_audit.json": {
                "sha256": _sha256_file(leakage_path),
            },
        },
    }
    manifest_json_path = out_dir / "manifest.json"
    manifest_json_path.write_text(json.dumps(manifest_json, indent=2) + "\n", encoding="utf-8")

    print(
        f"[build] DONE in {time.monotonic() - t0:.1f}s -> {out_dir}\n"
        f"  Genes: {len(kept_records)} ({n_both_genes} both-class, {n_giant} giant >2048aa)\n"
        f"  Variants: {total_vars} (P={total_path}, B={total_ben}; 2star+={total_2star}, 1star={total_1star})\n"
        f"  Directions: {dict(dir_counts)} | Kinds: {dict(kind_counts)}\n"
        f"  Max ID to ProteinGym v1.3: {max_id_overall:.4f} (< {args.max_pg_id:.2f} PASS)"
    )


# ---------------------------------------------------------------------------
# Subcommand: `eval` / `bench`
# ---------------------------------------------------------------------------


def _load_panel_ground_truth(
    panel_dir: Path,
) -> tuple[list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    manifest_path = panel_dir / "indels_manifest.csv"
    assays_dir = panel_dir / "assays"
    manifest_rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            manifest_rows.append(row)
    assays: dict[str, list[dict[str, str]]] = {}
    for row in manifest_rows:
        dms_id = row["DMS_id"]
        assay_path = assays_dir / row["DMS_filename"]
        with assay_path.open("r", encoding="utf-8") as fh:
            assays[dms_id] = list(csv.DictReader(fh))
    return manifest_rows, assays


def _compute_slice_metrics(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    if not records:
        return {
            "num_genes": 0,
            "num_genes_evaluable_auroc": 0,
            "num_variants": 0,
            "num_pathogenic": 0,
            "num_benign": 0,
            "auroc_pooled": None,
            "auprc_pooled": None,
            "spearman_pooled": None,
            "auroc_per_gene_mean": None,
            "auprc_per_gene_mean": None,
        }
    scores = np.array([-float(r["score"]) for r in records], dtype=np.float64)
    labels = np.array([int(r["label"]) for r in records], dtype=np.int32)
    by_gene: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for r in records:
        by_gene[str(r["dms_id"])].append((-float(r["score"]), int(r["label"])))

    gene_aurocs: list[float] = []
    gene_auprcs: list[float] = []
    for pairs in by_gene.values():
        gs = np.array([p[0] for p in pairs], dtype=np.float64)
        gl = np.array([p[1] for p in pairs], dtype=np.int32)
        auc = compute_auroc_numpy(gs, gl)
        ap = compute_auprc_numpy(gs, gl)
        if auc is not None:
            gene_aurocs.append(auc)
        if ap is not None:
            gene_auprcs.append(ap)

    return {
        "num_genes": len(by_gene),
        "num_genes_evaluable_auroc": len(gene_aurocs),
        "num_variants": len(records),
        "num_pathogenic": int((labels == 1).sum()),
        "num_benign": int((labels == 0).sum()),
        "auroc_pooled": compute_auroc_numpy(scores, labels),
        "auprc_pooled": compute_auprc_numpy(scores, labels),
        "spearman_pooled": compute_spearman_numpy(scores, labels.astype(np.float64)),
        "auroc_per_gene_mean": float(np.mean(gene_aurocs)) if gene_aurocs else None,
        "auprc_per_gene_mean": float(np.mean(gene_auprcs)) if gene_auprcs else None,
    }


def evaluate_score_dir(
    panel_dir: Path,
    scores_dir: Path,
    score_column: str = "pvault_score",
) -> dict[str, Any]:
    """Evaluates `<DMS_id>.csv` outputs in `scores_dir` against the disjoint indels panel."""
    manifest_rows, assays = _load_panel_ground_truth(panel_dir)
    seq_len_by_id = {r["DMS_id"]: int(r["seq_len"]) for r in manifest_rows}

    all_records: list[dict[str, Any]] = []
    missing_files = 0
    missing_variants = 0
    non_finite_scores = 0

    for row in manifest_rows:
        dms_id = row["DMS_id"]
        score_path = scores_dir / f"{dms_id}.csv"
        if not score_path.is_file():
            missing_files += 1
            continue
        score_map: dict[str, float] = {}
        with score_path.open("r", encoding="utf-8") as fh:
            for srow in csv.DictReader(fh):
                mseq = srow["mutated_sequence"]
                val = float(srow[score_column])
                score_map[mseq] = val

        for gt in assays[dms_id]:
            mseq = gt["mutated_sequence"]
            if mseq not in score_map:
                missing_variants += 1
                continue
            sv = score_map[mseq]
            if not math.isfinite(sv):
                non_finite_scores += 1
                continue
            all_records.append(
                {
                    "dms_id": dms_id,
                    "seq_len": seq_len_by_id[dms_id],
                    "label": int(gt["clinvar_label"]),
                    "score": sv,
                    "indel_kind": gt["indel_kind"],
                    "net_direction": gt["net_direction"],
                    "indel_len": int(gt["indel_len"]),
                    "review_stars": int(gt["review_stars"]),
                }
            )

    if missing_files > 0 or missing_variants > 0 or non_finite_scores > 0:
        raise RuntimeError(
            f"Incomplete/invalid score outputs in {scores_dir}: "
            f"missing_files={missing_files}, missing_variants={missing_variants}, "
            f"non_finite_scores={non_finite_scores}"
        )

    return {
        "overall": _compute_slice_metrics(all_records),
        "deletions_net": _compute_slice_metrics(
            [r for r in all_records if r["net_direction"] == "deletion"]
        ),
        "insertions_net": _compute_slice_metrics(
            [r for r in all_records if r["net_direction"] == "insertion"]
        ),
        "pure_deletions": _compute_slice_metrics(
            [r for r in all_records if r["indel_kind"] == "deletion"]
        ),
        "pure_insertions": _compute_slice_metrics(
            [r for r in all_records if r["indel_kind"] == "insertion"]
        ),
        "normal_len_le2048": _compute_slice_metrics(
            [r for r in all_records if r["seq_len"] <= 2048]
        ),
        "giant_len_gt2048": _compute_slice_metrics(
            [r for r in all_records if r["seq_len"] > 2048]
        ),
        "review_2star_plus": _compute_slice_metrics(
            [r for r in all_records if r["review_stars"] >= 2]
        ),
    }


def _parse_model_spec(spec: str) -> dict[str, Any]:
    """Parses a `--model` spec string of the form:
    `name=<label>,regime=<dual|msa_only>[,vep_model=<path>][,extra=<space_sep_cli_args>]`
    """
    out: dict[str, Any] = {}
    for part in spec.split(","):
        if "=" not in part:
            raise ValueError(f"Invalid --model token '{part}' in '{spec}' (expected key=val)")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    if "name" not in out or "regime" not in out:
        raise ValueError(f"--model spec requires 'name' and 'regime': {spec}")
    if out["regime"] not in ("dual", "msa_only"):
        raise ValueError(f"Invalid regime '{out['regime']}' in '{spec}' (expected dual|msa_only)")
    return out


def _fmt_metric(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.4f}"


def cmd_eval(args: argparse.Namespace) -> None:
    panel_dir = Path(args.panel_dir)
    scores_dir = Path(args.scores_dir)
    res = evaluate_score_dir(panel_dir, scores_dir, score_column=args.score_column)
    print(json.dumps(res, indent=2))


def cmd_bench(args: argparse.Namespace) -> None:
    panel_dir = Path(args.panel_dir)
    out_root = Path(args.work_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_json = json.loads((panel_dir / "manifest.json").read_text(encoding="utf-8"))
    ref_csv = panel_dir / "indels_manifest.csv"
    assays_dir = panel_dir / "assays"

    specs = [_parse_model_spec(s) for s in args.model]
    results: dict[str, Any] = {}
    t_total = time.monotonic()

    for spec in specs:
        name = spec["name"]
        regime = spec["regime"]
        vep_model = spec.get("vep_model")
        extra_args = spec.get("extra", "").split() if spec.get("extra") else []
        score_dir = out_root / name
        score_dir.mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [
            str(args.pvault_bin),
            "score-dms",
            "--mode",
            "vault",
            "--track",
            "clinical-indels",
            "--reference",
            str(ref_csv),
            "--assays-dir",
            str(assays_dir),
            "--out-dir",
            str(score_dir),
            "--score-column",
            str(args.score_column),
            "--json",
        ]
        if args.vault:
            cmd.extend(["--vault", str(args.vault)])
        if args.sprot_vault:
            cmd.extend(["--sprot-vault", str(args.sprot_vault)])
        if args.pfam_vault:
            cmd.extend(["--pfam-vault", str(args.pfam_vault)])
        if regime == "dual" and args.p3d_vault:
            cmd.extend(["--p3d-vault", str(args.p3d_vault)])
        if vep_model:
            cmd.extend(["--vep-model", vep_model])
            if regime == "msa_only":
                cmd.append("--msa-only")
        if extra_args:
            cmd.extend(extra_args)

        print(f"[bench] Running {name} (regime={regime}) ...")
        t0 = time.monotonic()
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        elapsed = time.monotonic() - t0
        cli_summary = json.loads(proc.stdout)
        metrics = evaluate_score_dir(panel_dir, score_dir, score_column=args.score_column)
        results[name] = {
            "regime": regime,
            "vep_model": vep_model,
            "extra_args": extra_args,
            "elapsed_secs": round(elapsed, 3),
            "cli_summary": cli_summary,
            "metrics": metrics,
        }
        ov = metrics["overall"]
        dl = metrics["deletions_net"]
        ins = metrics["insertions_net"]
        print(
            f"  -> {name:26s} | AUROC={_fmt_metric(ov['auroc_pooled'])} "
            f"| AUPRC={_fmt_metric(ov['auprc_pooled'])} "
            f"| GeneAUROC={_fmt_metric(ov['auroc_per_gene_mean'])} "
            f"| Del={_fmt_metric(dl['auroc_pooled'])} "
            f"| Ins={_fmt_metric(ins['auroc_pooled'])} "
            f"| 3D={cli_summary.get('assays_with_3d', 0)}/{cli_summary.get('assays_total', 0)} "
            f"| MSA={cli_summary.get('assays_with_msa', 0)}/{cli_summary.get('assays_total', 0)} "
            f"| fb={cli_summary.get('total_fallback_variants', 0)} "
            f"| {elapsed:.2f}s"
        )

    receipt = {
        "schema_version": "PVAULT_DISJOINT_INDELS_DEV_BENCH_V1",
        "panel_dir": str(panel_dir),
        "strictly_non_proteingym": True,
        "max_id_to_proteingym_overall": manifest_json["max_id_to_proteingym_overall"],
        "panel_summary": manifest_json["summary"],
        "sign_convention": manifest_json["sign_conventions"],
        "total_elapsed_secs": round(time.monotonic() - t_total, 3),
        "runs": results,
    }
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[bench] Saved full receipt to {out_json}")

    # Print markdown summary table
    print("\n| Run | Regime | Pooled AUROC | Pooled AUPRC | Per-Gene AUROC | Del AUROC | Ins AUROC | <=2048 AUROC | 3D / MSA | Fallbacks | Wall (s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in results.items():
        m = r["metrics"]
        ov = m["overall"]
        dl = m["deletions_net"]
        ins = m["insertions_net"]
        le = m["normal_len_le2048"]
        cs = r["cli_summary"]
        print(
            f"| {name} | {r['regime']} | {_fmt_metric(ov['auroc_pooled'])} "
            f"| {_fmt_metric(ov['auprc_pooled'])} | {_fmt_metric(ov['auroc_per_gene_mean'])} "
            f"| {_fmt_metric(dl['auroc_pooled'])} | {_fmt_metric(ins['auroc_pooled'])} "
            f"| {_fmt_metric(le['auroc_pooled'])} "
            f"| {cs.get('assays_with_3d', 0)}/{cs.get('assays_with_msa', 0)} "
            f"| {cs.get('total_fallback_variants', 0)} | {r['elapsed_secs']:.2f} |"
        )


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Build and benchmark the strictly ProteinGym-disjoint ClinVar In-Frame Indels Dev Panel."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build strictly <30%-ID disjoint ClinVar indels dev panel.")
    p_build.add_argument("--clinvar-summary", required=True, help="Path to ClinVar variant_summary.txt.gz")
    p_build.add_argument("--swissprot-fasta", required=True, help="Path to uniprot_sprot.fasta.gz")
    p_build.add_argument(
        "--exclusion-pool",
        required=True,
        help="Path to proteingym_v1_3_exclusion_pool.json",
    )
    p_build.add_argument("--out-dir", required=True, help="Output directory for dev panel")
    p_build.add_argument("--min-stars", type=int, default=1, help="Minimum ClinVar review stars (default: 1)")
    p_build.add_argument("--max-indel-len", type=int, default=10, help="Max indel length in aa (default: 10)")
    p_build.add_argument(
        "--max-pg-id",
        type=float,
        default=0.30,
        help="Strict upper bound on sequence identity to ProteinGym v1.3 (default: 0.30)",
    )
    p_build.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Optional maximum WT protein sequence length (default: unlimited)",
    )
    p_build.add_argument(
        "--include-somatic",
        action="store_true",
        help="Include somatic-only ClinVar records (default: exclude somatic-only)",
    )
    p_build.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Worker processes for parasail alignment audit",
    )
    p_build.set_defaults(func=cmd_build)

    p_eval = sub.add_parser("eval", help="Evaluate an already-scored directory against the dev panel.")
    p_eval.add_argument("--panel-dir", required=True, help="Built disjoint indels panel directory")
    p_eval.add_argument("--scores-dir", required=True, help="Directory containing <DMS_id>.csv score files")
    p_eval.add_argument("--score-column", default="pvault_score", help="Score column name")
    p_eval.set_defaults(func=cmd_eval)

    p_bench = sub.add_parser("bench", help="Run pvault score-dms across model specs and evaluate.")
    p_bench.add_argument("--panel-dir", required=True, help="Built disjoint indels panel directory")
    p_bench.add_argument("--pvault-bin", required=True, help="Path to compiled pvault binary")
    p_bench.add_argument("--vault", required=True, help="Primary .pvault path")
    p_bench.add_argument("--sprot-vault", default=None, help="Secondary Swiss-Prot .pvault path")
    p_bench.add_argument("--pfam-vault", default=None, help="Tertiary Pfam .pvault path")
    p_bench.add_argument("--p3d-vault", default=None, help="3D .p3d structure vault path")
    p_bench.add_argument("--work-dir", required=True, help="Scratch directory for score CSV outputs")
    p_bench.add_argument("--out-json", default=None, help="Path to save full benchmark JSON receipt")
    p_bench.add_argument("--score-column", default="pvault_score", help="Score column name")
    p_bench.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec: name=<label>,regime=<dual|msa_only>[,vep_model=<path>][,extra=<args>]",
    )
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    if args.command == "build":
        args.exclude_somatic = not args.include_somatic
    args.func(args)


if __name__ == "__main__":
    _cli()
