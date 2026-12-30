#!/usr/bin/env python3
"""Reproduce PARALLAX open remote-homology benchmarks and five-class null controls.

Two modes are provided:
  --quick              Self-contained (<60 s, offline) verification of frameshift
                       and intron bridging plus all five mandatory null and
                       invariance classes (depth/composition, shuffle/revcomp,
                       repeated-run determinism, role-swap, and structureless scale).
  --all --data-dir DIR Downloads official public open datasets (SCOPe40 2.08,
                       CATH40 S40, Sulfolobus acidocaldarius CDS, and
                       UniProtKB/Swiss-Prot), evaluates PARALLAX (and any
                       installed incumbents: foldseek, diamond, mmseqs, blast+),
                       verifies all five null classes, and writes a JSON summary
                       plus a side-by-side table.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

PUBLIC_URLS: Dict[str, str] = {
    "scope40": (
        "https://scop.berkeley.edu/downloads/scopeseq-2.08/"
        "astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa"
    ),
    "cath40": (
        "https://download.cathdb.info/cath/releases/latest-release/"
        "non-redundant-data-sets/cath-dataset-nonredundant-S40.fa"
    ),
    "sulfolobus_cds": (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/012/285/"
        "GCF_000012285.1_ASM1228v1/"
        "GCF_000012285.1_ASM1228v1_cds_from_genomic.fna.gz"
    ),
    "swissprot": (
        "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
        "knowledgebase/complete/uniprot_sprot.fasta.gz"
    ),
}

INCUMBENT_HINTS: Dict[str, str] = {
    "diamond": "conda install -c bioconda diamond  # or https://github.com/bbuchfink/diamond",
    "mmseqs": "conda install -c bioconda mmseqs2   # or https://github.com/soedinglab/MMseqs2",
    "blastp": "conda install -c bioconda blast     # NCBI BLAST+",
    "blastx": "conda install -c bioconda blast     # NCBI BLAST+",
    "foldseek": "conda install -c bioconda foldseek # https://github.com/steineggerlab/foldseek",
}

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_WEIGHTS = (
    0.0825, 0.0138, 0.0546, 0.0672, 0.0386,
    0.0707, 0.0227, 0.0591, 0.0580, 0.0965,
    0.0241, 0.0406, 0.0474, 0.0393, 0.0553,
    0.0664, 0.0535, 0.0686, 0.0110, 0.0292,
)
CODON_TABLE: Dict[str, str] = {
    "A": "GCT", "C": "TGC", "D": "GAT", "E": "GAA", "F": "TTC",
    "G": "GGT", "H": "CAT", "I": "ATC", "K": "AAA", "L": "CTG",
    "M": "ATG", "N": "AAC", "P": "CCG", "Q": "CAG", "R": "CGT",
    "S": "AGC", "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
}
RC_MAP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(dna: str) -> str:
    return dna.translate(RC_MAP)[::-1]


def _back_translate(aa: str, rng: Optional[random.Random] = None, fs_rate: float = 0.0) -> str:
    bases = list("".join(CODON_TABLE.get(ch, "GCT") for ch in aa.upper()))
    if fs_rate <= 0.0 or rng is None:
        return "".join(bases)
    out: List[str] = []
    for i, b in enumerate(bases):
        if i > 0 and i % 3 == 0 and rng.random() < fs_rate:
            if rng.random() < 0.5:
                out.append(rng.choice("ACGT"))
                out.append(b)
            else:
                continue
        else:
            out.append(b)
    return "".join(out)


def _rand_aa(rng: random.Random, length: int, alphabet: str = AA_ALPHABET, weights: Optional[Sequence[float]] = None) -> str:
    if weights is None:
        return "".join(rng.choices(alphabet, k=length))
    return "".join(rng.choices(alphabet, weights=weights, k=length))


def _write_fasta(path: Path, records: Iterable[Tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for name, seq in records:
            fh.write(f">{name}\n{seq}\n")
            n += 1
    return n


def _iter_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    name: Optional[str] = None
    chunks: List[str] = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            yield name, "".join(chunks)


def _run_parallax(args: Sequence[str]) -> Tuple[float, str]:
    cmd = [sys.executable, "-m", "parallax.cli", *args]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return dt, proc.stderr


def _parse_hits(tsv: Path, evalue_max: float = 1e-3) -> List[Tuple[str, str, float, float]]:
    hits: List[Tuple[str, str, float, float]] = []
    if not tsv.exists():
        return hits
    with tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 12:
                continue
            ev = float(cols[10])
            bs = float(cols[11])
            if ev <= evalue_max:
                hits.append((cols[0], cols[1], ev, bs))
    return hits


def _hit_pairs(tsv: Path, evalue_max: float = 1e-3) -> set[Tuple[str, str]]:
    return {(q, t) for q, t, _, _ in _parse_hits(tsv, evalue_max=evalue_max)}


def _has_cuda_gpu() -> bool:
    try:
        import parallax._cuda_driver as drv  # type: ignore
        return bool(drv.available())
    except Exception:
        pass
    try:
        import torch  # type: ignore
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}", file=sys.stderr)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _superfamily_auc1(
    tsv: Path,
    query_sf: Dict[str, str],
    target_sf: Dict[str, str],
    query_fam: Optional[Dict[str, str]] = None,
    target_fam: Optional[Dict[str, str]] = None,
    disjoint_family: bool = False,
) -> Dict[str, float]:
    per_q: Dict[str, List[Tuple[str, float, float]]] = {q: [] for q in query_sf}
    with tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 12:
                continue
            q, t = cols[0], cols[1]
            if q not in per_q:
                continue
            per_q[q].append((t, float(cols[10]), float(cols[11])))

    sf_counts: Dict[str, int] = {}
    for t, sf in target_sf.items():
        sf_counts[sf] = sf_counts.get(sf, 0) + 1

    aucs: List[float] = []
    decoy_q = 0
    tp_1e3 = fp_1e3 = total_pos = 0
    for q, qsf in query_sf.items():
        qfam = query_fam.get(q) if query_fam else None
        n_pos = 0
        for t, tsf in target_sf.items():
            if t == q or t.startswith("DECOY_"):
                continue
            if tsf != qsf:
                continue
            if disjoint_family and qfam is not None and target_fam and target_fam.get(t) == qfam:
                continue
            n_pos += 1
        if n_pos == 0:
            continue
        total_pos += n_pos
        ranked = sorted(per_q[q], key=lambda x: (x[1], -x[2]))
        seen: set[str] = set()
        hits_before_fp = 0
        hit_decoy = False
        first_fp = False
        for t, ev, _ in ranked:
            if t == q or t in seen:
                continue
            seen.add(t)
            if t.startswith("DECOY_"):
                if ev <= 1e-3:
                    hit_decoy = True
                first_fp = True
                continue
            tsf = target_sf.get(t)
            if tsf is None:
                continue
            if disjoint_family and qfam is not None and target_fam and target_fam.get(t) == qfam:
                continue
            is_pos = (tsf == qsf)
            if is_pos:
                if not first_fp:
                    hits_before_fp += 1
                if ev <= 1e-3:
                    tp_1e3 += 1
            else:
                first_fp = True
                if ev <= 1e-3:
                    fp_1e3 += 1
        aucs.append(hits_before_fp / float(n_pos))
        if hit_decoy:
            decoy_q += 1

    mean_auc1 = sum(aucs) / max(1, len(aucs))
    prec = tp_1e3 / max(1, tp_1e3 + fp_1e3)
    rec = tp_1e3 / max(1, total_pos)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n_queries_scored": len(aucs),
        "superfamily_auc1": round(mean_auc1, 5),
        "f1_at_1e3": round(f1, 5),
        "decoy_queries_at_1e3": decoy_q,
    }


def run_quick(threads: int, out_json: Optional[Path]) -> Dict[str, object]:
    """Run <60 s offline verification: bridging positive controls + all 5 null classes."""
    t_start = time.perf_counter()
    rng = random.Random(202604)
    results: Dict[str, object] = {"mode": "quick", "threads": threads, "checks": {}}

    with tempfile.TemporaryDirectory(prefix="parallax_repro_quick_") as td:
        work = Path(td)

        # 1. Positive controls: frameshift-aware blastx + long-insertion/intron bridging (--fast CPU)
        pos_targets = [(f"prot_{i}", _rand_aa(rng, 220, AA_ALPHABET, AA_WEIGHTS)) for i in range(40)]
        pos_db_faa = work / "pos_targets.faa"
        _write_fasta(pos_db_faa, pos_targets)
        pos_db = work / "pos.pxdb"
        _run_parallax(["makedb", "--fast", "-i", str(pos_db_faa), "-d", str(pos_db), "--threads", str(threads)])

        fs_queries: List[Tuple[str, str]] = []
        intron_queries: List[Tuple[str, str]] = []
        for i in range(12):
            name, aa = pos_targets[i]
            # 3% frameshifted DNA query
            fs_queries.append((f"fs_{name}", _back_translate(aa, rng=rng, fs_rate=0.03)))
            # Multi-exon DNA query with a 180 bp random intron inserted cleanly in the middle
            dna = _back_translate(aa)
            mid = (len(dna) // 6) * 3
            intron = "".join(rng.choices("ACGT", k=180))
            intron_queries.append((f"intron_{name}", dna[:mid] + intron + dna[mid:]))

        fs_fna = work / "fs_queries.fna"
        intron_fna = work / "intron_queries.fna"
        _write_fasta(fs_fna, fs_queries)
        _write_fasta(intron_fna, intron_queries)

        fs_tsv = work / "fs_hits.tsv"
        intron_tsv = work / "intron_hits.tsv"
        _run_parallax(["blastx", "--fast", "-d", str(pos_db), "-q", str(fs_fna), "-o", str(fs_tsv), "-e", "1e-3", "--threads", str(threads)])
        _run_parallax(["blastx", "--fast", "-d", str(pos_db), "-q", str(intron_fna), "-o", str(intron_tsv), "-e", "1e-3", "--threads", str(threads)])

        fs_matched = {q for q, t in _hit_pairs(fs_tsv) if q == f"fs_{t}"}
        intron_matched = {q for q, t in _hit_pairs(intron_tsv) if q == f"intron_{t}"}
        results["checks"]["positive_controls"] = {
            "frameshift_3pct_recall": f"{len(fs_matched)}/{len(fs_queries)}",
            "intron_180bp_recall": f"{len(intron_matched)}/{len(intron_queries)}",
            "passed": len(fs_matched) == len(fs_queries) and len(intron_matched) == len(intron_queries),
        }

        # 2. Mandatory 5-Class Null & Invariance Suite (offline CPU --fast)
        # Class 1: Composition-bias / reversed / IID depth-length nulls (E <= 1e-3)
        null_targets = [(f"t_{i}", _rand_aa(rng, rng.randint(120, 400), AA_ALPHABET, AA_WEIGHTS)) for i in range(1000)]
        null_db_faa = work / "null_1k.faa"
        _write_fasta(null_db_faa, null_targets)
        null_db = work / "null_1k.pxdb"
        _run_parallax(["makedb", "--fast", "-i", str(null_db_faa), "-d", str(null_db), "--threads", str(threads)])

        c1_queries = (
            [(f"iid_{i}", _rand_aa(rng, 200, AA_ALPHABET, AA_WEIGHTS)) for i in range(80)]
            + [(f"lowcomp_{i}", _rand_aa(rng, 200, "AEGLS")) for i in range(40)]
            + [(f"rev_{i}", null_targets[i][1][::-1]) for i in range(80)]
        )
        c1_faa = work / "c1_queries.faa"
        c1_tsv = work / "c1_hits.tsv"
        _write_fasta(c1_faa, c1_queries)
        _run_parallax(["blastp", "--fast", "-d", str(null_db), "-q", str(c1_faa), "-o", str(c1_tsv), "-e", "1e-3", "--threads", str(threads)])
        c1_fp = len(_hit_pairs(c1_tsv, evalue_max=1e-3))

        # Class 2: Target order shuffle & DNA reverse-complement invariance
        shuf_targets = list(pos_targets)
        rng.shuffle(shuf_targets)
        shuf_faa = work / "pos_shuf.faa"
        shuf_db = work / "pos_shuf.pxdb"
        _write_fasta(shuf_faa, shuf_targets)
        _run_parallax(["makedb", "--fast", "-i", str(shuf_faa), "-d", str(shuf_db), "--threads", str(threads)])
        fs_shuf_tsv = work / "fs_shuf.tsv"
        _run_parallax(["blastx", "--fast", "-d", str(shuf_db), "-q", str(fs_fna), "-o", str(fs_shuf_tsv), "-e", "1e-3", "--threads", str(threads)])
        rc_queries = [(q, _revcomp(dna)) for q, dna in fs_queries]
        rc_fna = work / "fs_rc.fna"
        rc_tsv = work / "fs_rc.tsv"
        _write_fasta(rc_fna, rc_queries)
        _run_parallax(["blastx", "--fast", "-d", str(pos_db), "-q", str(rc_fna), "-o", str(rc_tsv), "-e", "1e-3", "--threads", str(threads)])
        sym_shuf = len(_hit_pairs(fs_tsv) ^ _hit_pairs(fs_shuf_tsv))
        sym_rc = len(_hit_pairs(fs_tsv) ^ _hit_pairs(rc_tsv))

        # Class 3: 5-run determinism (0 flip share)
        shas = set()
        for r_idx in range(5):
            rep_tsv = work / f"det_{r_idx}.tsv"
            _run_parallax(["blastx", "--fast", "-d", str(pos_db), "-q", str(fs_fna), "-o", str(rep_tsv), "-e", "1e-3", "--threads", str(threads)])
            shas.add(hashlib.sha256(rep_tsv.read_bytes()).hexdigest())

        # Class 4: Role-swap symmetry (realQ vs revT AND revQ vs realT)
        rev_targets = [(f"rev_{n}", s[::-1]) for n, s in null_targets]
        rev_db_faa = work / "rev_1k.faa"
        rev_db = work / "rev_1k.pxdb"
        _write_fasta(rev_db_faa, rev_targets)
        _run_parallax(["makedb", "--fast", "-i", str(rev_db_faa), "-d", str(rev_db), "--threads", str(threads)])
        real_q_faa = work / "real_q.faa"
        rev_q_faa = work / "rev_q.faa"
        _write_fasta(real_q_faa, null_targets[:80])
        _write_fasta(rev_q_faa, [(f"rq_{i}", null_targets[i][1][::-1]) for i in range(80)])
        rs_a = work / "rs_a.tsv"
        rs_b = work / "rs_b.tsv"
        _run_parallax(["blastp", "--fast", "-d", str(rev_db), "-q", str(real_q_faa), "-o", str(rs_a), "-e", "1e-3", "--threads", str(threads)])
        _run_parallax(["blastp", "--fast", "-d", str(null_db), "-q", str(rev_q_faa), "-o", str(rs_b), "-e", "1e-3", "--threads", str(threads)])
        c4_fp = len(_hit_pairs(rs_a)) + len(_hit_pairs(rs_b))

        # Class 5: Constant-density structureless scale across 3 sizes (500, 2,000, 8,000)
        c5_counts: Dict[str, int] = {}
        iid_q_faa = work / "c5_iid_q.faa"
        _write_fasta(iid_q_faa, [(f"q_{i}", _rand_aa(rng, 220, AA_ALPHABET, AA_WEIGHTS)) for i in range(50)])
        for sz in (500, 2000, 8000):
            s_faa = work / f"s_{sz}.faa"
            s_db = work / f"s_{sz}.pxdb"
            s_tsv = work / f"s_{sz}.tsv"
            _write_fasta(s_faa, [(f"s_{i}", _rand_aa(rng, 220, AA_ALPHABET, AA_WEIGHTS)) for i in range(sz)])
            _run_parallax(["makedb", "--fast", "-i", str(s_faa), "-d", str(s_db), "--threads", str(threads)])
            _run_parallax(["blastp", "--fast", "-d", str(s_db), "-q", str(iid_q_faa), "-o", str(s_tsv), "-e", "1e-3", "--threads", str(threads)])
            c5_counts[str(sz)] = len(_hit_pairs(s_tsv))

        results["checks"]["null_classes"] = {
            "class1_depth_composition_fp": c1_fp,
            "class2_shuffle_symdiff": sym_shuf,
            "class2_revcomp_symdiff": sym_rc,
            "class3_5run_unique_shas": len(shas),
            "class4_role_swap_fp": c4_fp,
            "class5_structureless_scale_fp": c5_counts,
            "passed": (
                c1_fp == 0
                and sym_shuf == 0
                and sym_rc == 0
                and len(shas) == 1
                and c4_fp == 0
                and all(v == 0 for v in c5_counts.values())
            ),
        }

    results["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    results["passed"] = all(bool(v["passed"]) for v in results["checks"].values())
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    _print_summary(results)
    return results


def _run_optional_incumbents(
    task: str,
    query_fasta: Path,
    target_fasta: Path,
    work: Path,
    threads: int,
    is_dna: bool,
) -> Dict[str, object]:
    out: Dict[str, object] = {}
    tools = ["diamond", "mmseqs", "blastx" if is_dna else "blastp"]
    if not is_dna:
        tools.append("foldseek")
    for tool in tools:
        exe = shutil.which(tool)
        if exe is None:
            out[tool] = {"status": "skipped", "install_hint": INCUMBENT_HINTS.get(tool, "")}
            continue
        t0 = time.perf_counter()
        tsv = work / f"{task}_{tool}.tsv"
        if tool == "diamond":
            dmnd_db = work / f"{task}_diamond.dmnd"
            subprocess.run([exe, "makedb", "--in", str(target_fasta), "-d", str(dmnd_db), "--quiet"], check=True)
            subcmd = "blastx" if is_dna else "blastp"
            cmd = [exe, subcmd, "-d", str(dmnd_db), "-q", str(query_fasta), "-o", str(tsv), "--ultra-sensitive", "-e", "10", "-p", str(threads), "--quiet"]
            if is_dna:
                cmd += ["-F", "15"]
            subprocess.run(cmd, check=True)
            out[tool] = {"status": "ok", "wall_seconds": round(time.perf_counter() - t0, 2), "tsv": str(tsv)}
        elif tool in ("blastp", "blastx"):
            mdb = shutil.which("makeblastdb")
            if mdb is None:
                out[tool] = {"status": "skipped", "install_hint": INCUMBENT_HINTS[tool]}
                continue
            bdb = work / f"{task}_blastdb"
            subprocess.run([mdb, "-in", str(target_fasta), "-dbtype", "prot", "-out", str(bdb)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run([exe, "-query", str(query_fasta), "-db", str(bdb), "-out", str(tsv), "-outfmt", "6", "-evalue", "10", "-num_threads", str(threads)], check=True)
            out[tool] = {"status": "ok", "wall_seconds": round(time.perf_counter() - t0, 2), "tsv": str(tsv)}
        else:
            out[tool] = {"status": "available_manual", "binary": exe, "note": f"Run {tool} directly against {query_fasta} and {target_fasta}"}
    return out


def run_all(data_dir: Path, threads: int, use_fast_only: bool, out_json: Optional[Path]) -> Dict[str, object]:
    """Download public open benchmarks (SCOPe40, CATH40, Sulfolobus, Swiss-Prot) and evaluate."""
    t_start = time.perf_counter()
    data_dir.mkdir(parents=True, exist_ok=True)
    quick_res = run_quick(threads=threads, out_json=None)

    use_gpu = (not use_fast_only) and _has_cuda_gpu()
    mode_flags = ["--fast"] if not use_gpu else []
    print(f"\n[reproduce --all] Running PARALLAX in {'GPU default' if use_gpu else 'CPU --fast'} mode (data_dir={data_dir})", file=sys.stderr)

    # Download official public datasets
    scope_fa = _download_file(PUBLIC_URLS["scope40"], data_dir / "scope40_2.08.fa")
    cath_fa = _download_file(PUBLIC_URLS["cath40"], data_dir / "cath40_s40.fa")
    sulfo_fna = _download_file(PUBLIC_URLS["sulfolobus_cds"], data_dir / "sulfolobus_acidocaldarius_cds.fna.gz")

    summary: Dict[str, object] = {
        "mode": "all",
        "parallax_backend": "gpu_default" if use_gpu else "cpu_fast",
        "threads": threads,
        "quick_checks": quick_res["checks"],
        "benchmarks": {},
    }

    work = data_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202604)

    # 1. SCOPe40 2.08 protein benchmark (with reversed-sequence decoys)
    scope_recs: List[Tuple[str, str]] = []
    scope_sf: Dict[str, str] = {}
    scope_fam: Dict[str, str] = {}
    for hdr, seq in _iter_fasta(scope_fa):
        parts = hdr.split()
        if len(parts) < 2:
            continue
        dom = parts[0]
        sccs = parts[1].split(".")
        if len(sccs) < 4:
            continue
        scope_recs.append((dom, seq.upper()))
        scope_sf[dom] = ".".join(sccs[:3])
        scope_fam[dom] = ".".join(sccs[:4])

    scope_with_decoys = scope_recs + [(f"DECOY_{d}", s[::-1]) for d, s in scope_recs]
    scope_db_fa = work / "scope40_targets.faa"
    scope_q_fa = work / "scope40_queries.faa"
    _write_fasta(scope_db_fa, scope_with_decoys)
    _write_fasta(scope_q_fa, scope_recs[:1000])
    scope_pxdb = work / "scope40.pxdb"
    scope_tsv = work / "scope40_parallax.tsv"
    dt_idx, _ = _run_parallax(["makedb", *mode_flags, "-i", str(scope_db_fa), "-d", str(scope_pxdb), "--threads", str(threads)])
    dt_bp, _ = _run_parallax(["blastp", *mode_flags, "-d", str(scope_pxdb), "-q", str(scope_q_fa), "-o", str(scope_tsv), "-e", "10", "--threads", str(threads)])
    q_sub = {d: scope_sf[d] for d, _ in scope_recs[:1000]}
    q_fam_sub = {d: scope_fam[d] for d, _ in scope_recs[:1000]}
    summary["benchmarks"]["scope40_protein"] = {
        "index_seconds": round(dt_idx, 2),
        "search_seconds": round(dt_bp, 2),
        "standard": _superfamily_auc1(scope_tsv, q_sub, scope_sf),
        "family_disjoint": _superfamily_auc1(scope_tsv, q_sub, scope_sf, q_fam_sub, scope_fam, disjoint_family=True),
        "incumbents": _run_optional_incumbents("scope40_protein", scope_q_fa, scope_db_fa, work, threads, is_dna=False),
    }

    # 2. CATH40 S40 protein + 5% frameshift DNA blastx benchmark
    cath_recs: List[Tuple[str, str]] = []
    cath_sf: Dict[str, str] = {}
    for hdr, seq in _iter_fasta(cath_fa):
        tok = hdr.split()[0]
        parts = tok.split("|")
        dom = parts[2].split("/")[0] if len(parts) >= 3 else tok
        cath_recs.append((dom, seq.upper()))
        cath_sf[dom] = dom[:4]

    cath_with_decoys = cath_recs + [(f"DECOY_{d}", s[::-1]) for d, s in cath_recs]
    cath_db_fa = work / "cath40_targets.faa"
    cath_fs_fna = work / "cath40_fs5_queries.fna"
    _write_fasta(cath_db_fa, cath_with_decoys)
    _write_fasta(cath_fs_fna, [(d, _back_translate(s, rng=rng, fs_rate=0.05)) for d, s in cath_recs[:500]])
    cath_pxdb = work / "cath40.pxdb"
    cath_fs_tsv = work / "cath40_fs5_parallax.tsv"
    dt_cidx, _ = _run_parallax(["makedb", *mode_flags, "-i", str(cath_db_fa), "-d", str(cath_pxdb), "--threads", str(threads)])
    dt_cfs, _ = _run_parallax(["blastx", *mode_flags, "-d", str(cath_pxdb), "-q", str(cath_fs_fna), "-o", str(cath_fs_tsv), "-e", "10", "--threads", str(threads)])
    summary["benchmarks"]["cath40_5pct_frameshift_dna"] = {
        "index_seconds": round(dt_cidx, 2),
        "search_seconds": round(dt_cfs, 2),
        "hits_at_1e3": len({q for q, _ in _hit_pairs(cath_fs_tsv, evalue_max=1e-3)}),
        "decoy_queries_at_1e3": len({q for q, t in _hit_pairs(cath_fs_tsv, evalue_max=1e-3) if t.startswith("DECOY_")}),
        "incumbents": _run_optional_incumbents("cath40_fs5", cath_fs_fna, cath_db_fa, work, threads, is_dna=True),
    }

    # 3. Sulfolobus acidocaldarius CDS vs prebuilt UniProtKB/Swiss-Prot
    sp_flag = ["--fast"] if not use_gpu else []
    sp_dir = data_dir / "swissprot_db"
    sp_dir.mkdir(parents=True, exist_ok=True)
    _run_parallax(["download-db", "swissprot", *sp_flag, "--dir", str(sp_dir)])
    pxdb_candidates = sorted(sp_dir.glob("*.pxdb"))
    if pxdb_candidates:
        sulfo_tsv = work / "sulfolobus_vs_swissprot.tsv"
        dt_sulfo, _ = _run_parallax(["blastx", *mode_flags, "-d", str(pxdb_candidates[0]), "-q", str(sulfo_fna), "-o", str(sulfo_tsv), "-e", "1e-3", "--threads", str(threads)])
        q_1e5 = {q for q, _ in _hit_pairs(sulfo_tsv, evalue_max=1e-5)}
        q_1e3 = {q for q, _ in _hit_pairs(sulfo_tsv, evalue_max=1e-3)}
        summary["benchmarks"]["sulfolobus_vs_swissprot"] = {
            "search_seconds": round(dt_sulfo, 2),
            "annotated_cds_at_1e5": len(q_1e5),
            "annotated_cds_at_1e3": len(q_1e3),
        }

    summary["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    summary["passed"] = bool(quick_res["passed"])
    target_json = out_json or (data_dir / "reproduce_summary.json")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _print_summary(summary)
    return summary


def _print_summary(res: Dict[str, object]) -> None:
    print("\n=== PARALLAX Reproducibility Summary ===")
    print(f"Mode: {res.get('mode')} | Wall: {res.get('wall_seconds')} s | Passed: {res.get('passed')}")
    checks = res.get("checks") or res.get("quick_checks") or {}
    if isinstance(checks, dict):
        pos = checks.get("positive_controls", {})
        nc = checks.get("null_classes", {})
        print(f"  Positive controls : 3% frameshift = {pos.get('frameshift_3pct_recall')}, 180 bp intron = {pos.get('intron_180bp_recall')}")
        print(
            f"  5-Class Nulls     : C1(depth/comp)={nc.get('class1_depth_composition_fp')} "
            f"C2(shuf/rc)={nc.get('class2_shuffle_symdiff')}/{nc.get('class2_revcomp_symdiff')} "
            f"C3(5-run SHAs)={nc.get('class3_5run_unique_shas')} "
            f"C4(role-swap)={nc.get('class4_role_swap_fp')} "
            f"C5(scale)={nc.get('class5_structureless_scale_fp')}"
        )
    benches = res.get("benchmarks")
    if isinstance(benches, dict) and benches:
        print("\n| Benchmark | Key Result | Wall (s) |")
        print("|---|---|---:|")
        if "scope40_protein" in benches:
            b = benches["scope40_protein"]
            st = b["standard"]
            dj = b["family_disjoint"]
            print(f"| SCOPe40 protein | Std AUC1={st['superfamily_auc1']:.3f} (dec={st['decoy_queries_at_1e3']}) / Disj AUC1={dj['superfamily_auc1']:.3f} | {b['search_seconds']:.1f} |")
        if "cath40_5pct_frameshift_dna" in benches:
            b = benches["cath40_5pct_frameshift_dna"]
            print(f"| CATH40 5% frameshift DNA | Hits@1e-3={b['hits_at_1e3']} (dec={b['decoy_queries_at_1e3']}) | {b['search_seconds']:.1f} |")
        if "sulfolobus_vs_swissprot" in benches:
            b = benches["sulfolobus_vs_swissprot"]
            print(f"| Sulfolobus CDS vs Swiss-Prot | {b['annotated_cds_at_1e5']} @1e-5 / {b['annotated_cds_at_1e3']} @1e-3 | {b['search_seconds']:.1f} |")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce PARALLAX open benchmarks and 5-class null controls.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick", action="store_true", help="Run self-contained (<60 s) offline positive controls + all 5 null classes.")
    group.add_argument("--all", action="store_true", help="Download public open datasets (SCOPe40, CATH40, Sulfolobus, Swiss-Prot) and run full reproduction.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for downloaded public datasets and outputs (--all).")
    parser.add_argument("--threads", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="CPU worker threads.")
    parser.add_argument("--fast", action="store_true", help="Force CPU --fast mode even when a CUDA GPU is present.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON results.")
    args = parser.parse_args(argv)

    if args.quick:
        res = run_quick(threads=args.threads, out_json=args.out_json)
    else:
        res = run_all(data_dir=args.data_dir, threads=args.threads, use_fast_only=args.fast, out_json=args.out_json)
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())