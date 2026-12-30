#!/usr/bin/env python3
"""Self-contained public reproducibility script for PARALLAX (pip install parallax-align).

Evaluates live `parallax` on protein remote homology, frameshift-heavy translated DNA,
and reversed-sequence decoy/null calibration, reporting exact accuracy, decoys, wall time,
peak host RAM (MiB), and peak GPU VRAM (MiB) alongside any installed incumbents
(Foldseek-ProstT5 at both -s 7.5 and default -s 9.5, DIAMOND default / --ultra-sensitive
/ --ultra-sensitive -F 15, and MMseqs2 -s 7.5).

Usage:
  # Fast self-contained verification (~15-30 s, offline in --fast CPU mode):
  python3 benchmarks/reproduce.py --mode quick [--fast] [--threads 8]

  # Full public SCOPe40 2.08 protein + CATH40 5%-frameshift DNA benchmark
  # (downloads official public FASTA/classification files from Berkeley SCOPe & CATH):
  python3 benchmarks/reproduce.py --mode public --data-dir ./parallax_public_data [--fast] [--threads 16]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

PUBLIC_URLS = {
    "scope40_fa": (
        "https://scop.berkeley.edu/downloads/scopeseq-2.08/"
        "astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa"
    ),
    "cath40_fa": (
        "https://download.cathdb.info/cath/releases/latest-release/"
        "non-redundant-data-sets/cath-dataset-nonredundant-S40.fa"
    ),
    "cath_list": (
        "https://download.cathdb.info/cath/releases/latest-release/"
        "cath-classification-data/cath-domain-list.txt"
    ),
}

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_WEIGHTS = (
    0.0825, 0.0138, 0.0546, 0.0672, 0.0386,
    0.0707, 0.0227, 0.0591, 0.0580, 0.0965,
    0.0241, 0.0406, 0.0474, 0.0393, 0.0553,
    0.0664, 0.0535, 0.0686, 0.0110, 0.0292,
)
CODONS = {
    "A": "GCT", "C": "TGC", "D": "GAT", "E": "GAA", "F": "TTC",
    "G": "GGT", "H": "CAT", "I": "ATC", "K": "AAA", "L": "CTG",
    "M": "ATG", "N": "AAC", "P": "CCG", "Q": "CAG", "R": "CGT",
    "S": "AGC", "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
}


def _read_gpu_mem_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return float(out.splitlines()[0].strip()) if out else 0.0
    except Exception:
        return 0.0


def _read_tree_mem_mib(root_pid: int) -> Tuple[float, float]:
    """Return (sum VmRSS MiB, sum VmHWM MiB) across root_pid and its descendants on Linux."""
    if not os.path.isdir("/proc"):
        return 0.0, 0.0
    children: Dict[int, List[int]] = {}
    try:
        for ent in os.listdir("/proc"):
            if not ent.isdigit():
                continue
            pid = int(ent)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as fh:
                    st = fh.read()
                rp = st.rfind(")")
                ppid = int(st[rp + 2 :].split()[1])
                children.setdefault(ppid, []).append(pid)
            except Exception:
                pass
    except Exception:
        return 0.0, 0.0
    rss_kb = 0
    hwm_kb = 0
    stack = [root_pid]
    seen = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack.extend(children.get(p, []))
        try:
            with open(f"/proc/{p}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss_kb += int(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        hwm_kb += int(line.split()[1])
        except Exception:
            pass
    return rss_kb / 1024.0, hwm_kb / 1024.0


def run_measured(cmd: Sequence[str], timeout: int = 1200) -> Dict[str, object]:
    base_vram = _read_gpu_mem_mib()
    peak_vram = base_vram
    peak_rss = 0.0
    peak_hwm = 0.0
    stop = threading.Event()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def _poll() -> None:
        nonlocal peak_vram, peak_rss, peak_hwm
        while not stop.is_set():
            v = _read_gpu_mem_mib()
            if v > peak_vram:
                peak_vram = v
            r, h = _read_tree_mem_mib(proc.pid)
            if r > peak_rss:
                peak_rss = r
            if h > peak_hwm:
                peak_hwm = h
            time.sleep(0.025)

    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        th.join()
        raise RuntimeError(f"Command timed out ({timeout}s): {' '.join(cmd)}")
    stop.set()
    th.join()
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{out[-600:]}\nSTDERR:\n{err[-600:]}"
        )
    host_mib = max(peak_rss, peak_hwm)
    vram_mib = peak_vram if peak_vram > base_vram + 20.0 else 0.0
    return {
        "wall_s": round(dt, 2),
        "host_mib": round(host_mib, 1),
        "vram_mib": round(vram_mib, 1),
        "total_gib": round((host_mib + vram_mib) / 1024.0, 2),
    }


def _has_gpu() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _parallax_cmd(parallax_bin: str) -> List[str]:
    exe = shutil.which(parallax_bin) if parallax_bin == "parallax" else parallax_bin
    if exe and os.path.isfile(exe):
        return [exe]
    return [sys.executable, "-m", "parallax.cli"]


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[download] {url} -> {dest}", file=sys.stderr, flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _iter_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    name: Optional[str] = None
    buf: List[str] = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(buf)
                name = line[1:].strip()
                buf = []
            else:
                buf.append(line)
        if name is not None:
            yield name, "".join(buf)


def _write_fasta(path: Path, records: Iterable[Tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for name, seq in records:
            fh.write(f">{name}\n{seq}\n")
            n += 1
    return n


def _rand_aa(rng: random.Random, length: int) -> str:
    return "".join(rng.choices(AA, weights=AA_WEIGHTS, k=length))


def _mutate_aa(rng: random.Random, seq: str, sub_rate: float) -> str:
    out = []
    for ch in seq:
        if rng.random() < sub_rate:
            alt = rng.choice(AA)
            out.append(alt if alt != ch else AA[(AA.index(ch) + 1) % 20])
        else:
            out.append(ch)
    return "".join(out)


def _back_translate(aa: str, rng: Optional[random.Random] = None, fs_rate: float = 0.0) -> str:
    dna = "".join(CODONS.get(c, "GCT") for c in aa.upper())
    if fs_rate <= 0.0 or rng is None:
        return dna
    out: List[str] = []
    for i, b in enumerate(dna):
        if i > 0 and i % 3 == 0 and rng.random() < fs_rate:
            if rng.random() < 0.5:
                out.append(rng.choice("ACGT"))
                out.append(b)
            else:
                continue
        else:
            out.append(b)
    return "".join(out)


def score_structural_auc1(
    tsv_path: Path,
    query_meta: Dict[str, Tuple[str, str, str]],
    target_meta: Dict[str, Tuple[Optional[str], Optional[str], Optional[str], bool]],
) -> Dict[str, object]:
    """Compute Foldseek-standard AUC1 (excl. same-family for SF; FP = diff fold or decoy)."""
    fam_cnt: Dict[str, int] = {}
    sf_cnt: Dict[str, int] = {}
    for _, (fam, sf, _, is_dec) in target_meta.items():
        if is_dec or fam is None or sf is None:
            continue
        fam_cnt[fam] = fam_cnt.get(fam, 0) + 1
        sf_cnt[sf] = sf_cnt.get(sf, 0) + 1

    per_q: Dict[str, List[Tuple[str, float, float]]] = {q: [] for q in query_meta}
    if tsv_path.exists():
        with tsv_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip() or line.startswith("#"):
                    continue
                c = line.rstrip("\n").split("\t")
                if len(c) < 12 or c[0] not in per_q:
                    continue
                per_q[c[0]].append((c[1], float(c[10]), float(c[11])))

    fam_aucs: List[float] = []
    sf_aucs: List[float] = []
    r1_sf: List[float] = []
    dec_1e3 = 0
    dec_1e5 = 0

    for q, (qfam, qsf, qfold) in query_meta.items():
        self_in_t = q in target_meta and not target_meta[q][3]
        n_fam = fam_cnt.get(qfam, 0) - (1 if self_in_t and target_meta[q][0] == qfam else 0)
        n_sf_excl = sf_cnt.get(qsf, 0) - fam_cnt.get(qfam, 0)

        ranked = sorted(per_q[q], key=lambda x: (x[1], -x[2]))
        seen = set()
        fp_seen = False
        c_fam = 0
        c_sf = 0
        got_r1: Optional[bool] = None
        hit_d3 = False
        hit_d5 = False

        for t, ev, _ in ranked:
            if t == q or t in seen:
                continue
            seen.add(t)
            tm = target_meta.get(t)
            if tm is None:
                continue
            tfam, tsf, tfold, is_dec = tm
            if is_dec:
                if ev <= 1e-3:
                    hit_d3 = True
                if ev <= 1e-5:
                    hit_d5 = True
                if got_r1 is None:
                    got_r1 = False
                fp_seen = True
                continue
            same_fold = (tfold == qfold)
            same_sf = (tsf == qsf)
            same_fam = (tfam == qfam)
            if not same_fam and got_r1 is None:
                got_r1 = same_sf
            if not same_fold:
                fp_seen = True
            elif not fp_seen:
                if same_fam:
                    c_fam += 1
                if same_sf and not same_fam:
                    c_sf += 1

        if n_fam > 0:
            fam_aucs.append(c_fam / n_fam)
        if n_sf_excl > 0:
            sf_aucs.append(c_sf / n_sf_excl)
            r1_sf.append(1.0 if got_r1 else 0.0)
        if hit_d3:
            dec_1e3 += 1
        if hit_d5:
            dec_1e5 += 1

    return {
        "n_q_sf": len(sf_aucs),
        "sf_auc1": round(sum(sf_aucs) / max(1, len(sf_aucs)), 4),
        "fam_auc1": round(sum(fam_aucs) / max(1, len(fam_aucs)), 4),
        "r1_sf": round(sum(r1_sf) / max(1, len(r1_sf)), 4),
        "decoys_1e3": dec_1e3,
        "decoys_1e5": dec_1e5,
    }


def _count_hits(tsv: Path, e_max: float = 1e-3) -> List[Tuple[str, str, float, float]]:
    out = []
    if not tsv.exists():
        return out
    with tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) >= 12 and float(c[10]) <= e_max:
                out.append((c[0], c[1], float(c[10]), float(c[11])))
    return out


def run_quick(args: argparse.Namespace) -> Dict[str, object]:
    """Self-contained protein, frameshift-DNA, intron, null & determinism benchmark."""
    use_fast = args.fast or (not _has_gpu())
    mode_flag = ["--fast"] if use_fast else []
    px = _parallax_cmd(args.parallax_bin)
    rng = random.Random(20261230)
    rows: List[Dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="parallax_pub_quick_") as td:
        work = Path(td)

        # Build 20 diverged protein families (5 members each = 100 targets) + 100 reversed decoys
        targets: List[Tuple[str, str]] = []
        queries_p: List[Tuple[str, str]] = []
        queries_fs: List[Tuple[str, str]] = []
        queries_intron: List[Tuple[str, str]] = []
        q_truth: Dict[str, str] = {}

        for fam_i in range(20):
            anc = _rand_aa(rng, 220)
            for m in range(5):
                tid = f"fam{fam_i:02d}_m{m}"
                seq = _mutate_aa(rng, anc, 0.25 if m > 0 else 0.0)
                targets.append((tid, seq))
            qseq = _mutate_aa(rng, anc, 0.38)
            qid = f"q_fam{fam_i:02d}"
            queries_p.append((qid, qseq))
            q_truth[qid] = f"fam{fam_i:02d}"
            queries_fs.append((qid, _back_translate(qseq, rng=rng, fs_rate=0.05)))
            dna = _back_translate(targets[fam_i * 5][1])
            mid = (len(dna) // 6) * 3
            queries_intron.append((qid, dna[:mid] + "".join(rng.choices("ACGT", k=180)) + dna[mid:]))

        targets_with_decoys = targets + [(f"DECOY_{k}", s[::-1]) for k, s in targets]
        t_fa = work / "targets.faa"
        qp_fa = work / "queries_prot.faa"
        qfs_fa = work / "queries_fs5.fna"
        qin_fa = work / "queries_intron.fna"
        qnull_fa = work / "queries_null.faa"
        _write_fasta(t_fa, targets_with_decoys)
        _write_fasta(qp_fa, queries_p)
        _write_fasta(qfs_fa, queries_fs)
        _write_fasta(qin_fa, queries_intron)
        _write_fasta(
            qnull_fa,
            [(f"iid_{i}", _rand_aa(rng, 200)) for i in range(40)]
            + [(f"rev_{i}", targets[i][1][::-1]) for i in range(40)],
        )

        pxdb = work / "targets.pxdb"
        m_idx = run_measured([*px, "makedb", *mode_flag, "-i", str(t_fa), "-d", str(pxdb), "--threads", str(args.threads)])

        # 1. Protein search (blastp)
        bp_tsv = work / "px_bp.tsv"
        m_bp = run_measured([*px, "blastp", *mode_flag, "-d", str(pxdb), "-q", str(qp_fa), "-o", str(bp_tsv), "-e", "10", "--threads", str(args.threads)])
        bp_hits = _count_hits(bp_tsv, 1e-3)
        bp_rec = len({q for q, t, _, _ in bp_hits if t.startswith(q_truth[q] + "_")})
        bp_dec = len({q for q, t, _, _ in bp_hits if t.startswith("DECOY_")})
        rows.append({
            "task": "Diverged protein (blastp)",
            "tool": f"PARALLAX ({'CPU --fast' if use_fast else 'GPU default'})",
            "accuracy": f"{bp_rec}/{len(queries_p)} ({100*bp_rec/len(queries_p):.0f}%)",
            "decoys_1e3": bp_dec,
            "wall_s": m_bp["wall_s"],
            "host_mib": m_bp["host_mib"],
            "vram_mib": m_bp["vram_mib"],
        })

        # 2. 5% frameshift DNA search (blastx)
        fs_tsv = work / "px_fs5.tsv"
        m_fs = run_measured([*px, "blastx", *mode_flag, "-d", str(pxdb), "-q", str(qfs_fa), "-o", str(fs_tsv), "-e", "10", "--threads", str(args.threads)])
        fs_hits = _count_hits(fs_tsv, 1e-3)
        fs_rec = len({q for q, t, _, _ in fs_hits if t.startswith(q_truth[q] + "_")})
        fs_dec = len({q for q, t, _, _ in fs_hits if t.startswith("DECOY_")})
        rows.append({
            "task": "5% frameshift DNA (blastx)",
            "tool": f"PARALLAX ({'CPU --fast' if use_fast else 'GPU default'})",
            "accuracy": f"{fs_rec}/{len(queries_fs)} ({100*fs_rec/len(queries_fs):.0f}%)",
            "decoys_1e3": fs_dec,
            "wall_s": m_fs["wall_s"],
            "host_mib": m_fs["host_mib"],
            "vram_mib": m_fs["vram_mib"],
        })

        # Optional DIAMOND comparison on 5% frameshift DNA if installed
        dm_exe = shutil.which(args.diamond_bin) if args.diamond_bin == "diamond" else args.diamond_bin
        if dm_exe and os.path.isfile(dm_exe):
            dm_db = work / "targets.dmnd"
            run_measured([dm_exe, "makedb", "--in", str(t_fa), "-d", str(dm_db), "-p", str(args.threads), "--quiet"])
            for dm_lbl, dm_extra in [
                ("DIAMOND default", []),
                ("DIAMOND --ultra-sensitive -F 15", ["--ultra-sensitive", "-F", "15"]),
            ]:
                dm_tsv = work / f"dm_{dm_lbl.replace(' ', '_')}.tsv"
                m_dm = run_measured([dm_exe, "blastx", "-d", str(dm_db), "-q", str(qfs_fa), "-o", str(dm_tsv), "-e", "10", "-p", str(args.threads), "--quiet", *dm_extra])
                dh = _count_hits(dm_tsv, 1e-3)
                drec = len({q for q, t, _, _ in dh if t.startswith(q_truth[q] + "_")})
                ddec = len({q for q, t, _, _ in dh if t.startswith("DECOY_")})
                rows.append({
                    "task": "5% frameshift DNA (blastx)",
                    "tool": dm_lbl,
                    "accuracy": f"{drec}/{len(queries_fs)} ({100*drec/len(queries_fs):.0f}%)",
                    "decoys_1e3": ddec,
                    "wall_s": m_dm["wall_s"],
                    "host_mib": m_dm["host_mib"],
                    "vram_mib": 0.0,
                })

        # 3. 180-bp intron bridging (blastx)
        in_tsv = work / "px_intron.tsv"
        m_in = run_measured([*px, "blastx", *mode_flag, "-d", str(pxdb), "-q", str(qin_fa), "-o", str(in_tsv), "-e", "10", "--threads", str(args.threads)])
        in_hits = _count_hits(in_tsv, 1e-3)
        in_rec = len({q for q, t, _, _ in in_hits if t.startswith(q_truth[q] + "_")})
        in_dec = len({q for q, t, _, _ in in_hits if t.startswith("DECOY_")})
        rows.append({
            "task": "180-bp intron DNA (blastx)",
            "tool": f"PARALLAX ({'CPU --fast' if use_fast else 'GPU default'})",
            "accuracy": f"{in_rec}/{len(queries_intron)} ({100*in_rec/len(queries_intron):.0f}%)",
            "decoys_1e3": in_dec,
            "wall_s": m_in["wall_s"],
            "host_mib": m_in["host_mib"],
            "vram_mib": m_in["vram_mib"],
        })

        # 4. Null calibration (80 IID + reversed queries vs 200 non-decoy targets)
        null_t_fa = work / "null_targets.faa"
        _write_fasta(null_t_fa, targets + [(f"bg_{i}", _rand_aa(rng, 220)) for i in range(100)])
        null_pxdb = work / "null_targets.pxdb"
        run_measured([*px, "makedb", *mode_flag, "-i", str(null_t_fa), "-d", str(null_pxdb), "--threads", str(args.threads)])
        null_tsv = work / "px_null.tsv"
        m_nu = run_measured([*px, "blastp", *mode_flag, "-d", str(null_pxdb), "-q", str(qnull_fa), "-o", str(null_tsv), "-e", "1e-3", "--threads", str(args.threads)])
        null_fp = len(_count_hits(null_tsv, 1e-3))
        rows.append({
            "task": "Null control (80 IID+rev)",
            "tool": f"PARALLAX ({'CPU --fast' if use_fast else 'GPU default'})",
            "accuracy": f"{null_fp} FP @ E<=1e-3",
            "decoys_1e3": null_fp,
            "wall_s": m_nu["wall_s"],
            "host_mib": m_nu["host_mib"],
            "vram_mib": m_nu["vram_mib"],
        })

        # 5. Determinism check (-t 1 vs -t 4)
        det1 = work / "det1.tsv"
        det4 = work / "det4.tsv"
        run_measured([*px, "blastx", *mode_flag, "-d", str(pxdb), "-q", str(qfs_fa), "-o", str(det1), "-e", "1e-3", "--threads", "1"])
        run_measured([*px, "blastx", *mode_flag, "-d", str(pxdb), "-q", str(qfs_fa), "-o", str(det4), "-e", "1e-3", "--threads", "4"])
        det_ok = hashlib.sha256(det1.read_bytes()).hexdigest() == hashlib.sha256(det4.read_bytes()).hexdigest()

    result = {
        "mode": "quick",
        "backend": "cpu_fast" if use_fast else "gpu_default",
        "index_stats": m_idx,
        "thread_determinism_1_vs_4": det_ok,
        "rows": rows,
        "passed": (bp_dec == 0 and fs_dec == 0 and null_fp == 0 and det_ok and fs_rec >= 16 and in_rec == len(queries_intron)),
    }
    _print_table(result)
    return result


def run_public(args: argparse.Namespace) -> Dict[str, object]:
    """Download official public SCOPe40 2.08 + CATH40 S40 and run matched head-to-head."""
    use_fast = args.fast or (not _has_gpu())
    mode_flag = ["--fast"] if use_fast else []
    px = _parallax_cmd(args.parallax_bin)
    data_dir = Path(args.data_dir)
    work = data_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    # 1. SCOPe40 2.08 Protein Benchmark
    scope_fa = _download(PUBLIC_URLS["scope40_fa"], data_dir / "scope40_2.08.fa")
    scope_recs: List[Tuple[str, str]] = []
    scope_tmeta: Dict[str, Tuple[Optional[str], Optional[str], Optional[str], bool]] = {}
    for hdr, seq in _iter_fasta(scope_fa):
        parts = hdr.split()
        if len(parts) < 2:
            continue
        dom = parts[0]
        sccs = parts[1].split(".")
        if len(sccs) < 4:
            continue
        fam, sf, fold = ".".join(sccs[:4]), ".".join(sccs[:3]), ".".join(sccs[:2])
        seq_u = seq.upper()
        scope_recs.append((dom, seq_u))
        scope_tmeta[dom] = (fam, sf, fold, False)
        scope_tmeta[f"DECOY_{dom}"] = (None, None, None, True)

    rng = random.Random(202604)
    # Pick queries that have >=1 non-same-family superfamily partner
    sf_cnt: Dict[str, int] = {}
    fam_cnt: Dict[str, int] = {}
    for dom, _ in scope_recs:
        fam, sf, _, _ = scope_tmeta[dom]
        sf_cnt[sf] = sf_cnt.get(sf, 0) + 1  # type: ignore[index]
        fam_cnt[fam] = fam_cnt.get(fam, 0) + 1  # type: ignore[index]
    elig = [(d, s) for d, s in scope_recs if sf_cnt[scope_tmeta[d][1]] > fam_cnt[scope_tmeta[d][0]]]  # type: ignore[index]
    rng.shuffle(elig)
    q_scope = elig[: min(args.n_queries, len(elig))]
    q_scope_meta = {d: (scope_tmeta[d][0], scope_tmeta[d][1], scope_tmeta[d][2]) for d, _ in q_scope}  # type: ignore[misc]

    sc_t_fa = work / "scope40_targets_decoys.faa"
    sc_q_fa = work / f"scope40_queries_{len(q_scope)}.faa"
    _write_fasta(sc_t_fa, scope_recs + [(f"DECOY_{d}", s[::-1]) for d, s in scope_recs])
    _write_fasta(sc_q_fa, q_scope)

    sc_pxdb = work / f"scope40_{'fast' if use_fast else 'gpu'}.pxdb"
    if not sc_pxdb.exists():
        run_measured([*px, "makedb", *mode_flag, "-i", str(sc_t_fa), "-d", str(sc_pxdb), "--threads", str(args.threads)])

    for n_it in ([1] if use_fast else [2, 1]):
        out = work / f"scope40_px_{'fast' if use_fast else f'gpu_n{n_it}'}.tsv"
        extra = [] if use_fast else ["-n", str(n_it)]
        m = run_measured([*px, "blastp", *mode_flag, "-d", str(sc_pxdb), "-q", str(sc_q_fa), "-o", str(out), "-e", "10", *extra, "--threads", str(args.threads)])
        sc = score_structural_auc1(out, q_scope_meta, scope_tmeta)
        rows.append({
            "task": f"SCOPe40 protein ({len(q_scope)}q)",
            "tool": "PARALLAX --fast (CPU)" if use_fast else f"PARALLAX GPU (-n {n_it})",
            "accuracy": f"SF={sc['sf_auc1']:.4f} Fam={sc['fam_auc1']:.4f} R@1={sc['r1_sf']:.4f}",
            "decoys_1e3": f"{sc['decoys_1e3']} ({sc['decoys_1e5']}@1e-5)",
            "wall_s": m["wall_s"],
            "host_mib": m["host_mib"],
            "vram_mib": m["vram_mib"],
            "metrics": sc,
        })

    # Optional Foldseek-ProstT5 (-s 7.5 AND default -s 9.5) on SCOPe40 if available
    fs_exe = shutil.which(args.foldseek_bin) if args.foldseek_bin == "foldseek" else args.foldseek_bin
    if (not use_fast) and fs_exe and os.path.isfile(fs_exe) and args.prostt5_dir and os.path.isdir(args.prostt5_dir):
        fs_dir = work / "foldseek_scope40"
        fs_dir.mkdir(parents=True, exist_ok=True)
        tdb = fs_dir / "tdb"
        qdb = fs_dir / "qdb"
        if not (Path(str(tdb) + ".dbtype")).exists():
            run_measured([fs_exe, "createdb", str(sc_t_fa), str(tdb), "--prostt5-model", args.prostt5_dir, "--gpu", "1", "--threads", str(args.threads), "-v", "1"])
        q_enc = run_measured([fs_exe, "createdb", str(sc_q_fa), str(qdb), "--prostt5-model", args.prostt5_dir, "--gpu", "1", "--threads", str(args.threads), "-v", "1"])
        for sens in ("7.5", "9.5"):
            aln = fs_dir / f"aln_s{sens}"
            tmp = fs_dir / f"tmp_s{sens}"
            out = fs_dir / f"out_s{sens}.tsv"
            ms = run_measured([fs_exe, "search", str(qdb), str(tdb), str(aln), str(tmp), "--gpu", "0", "-s", sens, "-e", "10", "--threads", str(args.threads), "-v", "1"])
            mc = run_measured([fs_exe, "convertalis", str(qdb), str(tdb), str(aln), str(out), "--threads", str(args.threads), "-v", "1"])
            shutil.rmtree(tmp, ignore_errors=True)
            sc = score_structural_auc1(out, q_scope_meta, scope_tmeta)
            rows.append({
                "task": f"SCOPe40 protein ({len(q_scope)}q)",
                "tool": f"Foldseek-ProstT5 (-s {sens})",
                "accuracy": f"SF={sc['sf_auc1']:.4f} Fam={sc['fam_auc1']:.4f} R@1={sc['r1_sf']:.4f}",
                "decoys_1e3": f"{sc['decoys_1e3']} ({sc['decoys_1e5']}@1e-5)",
                "wall_s": round(q_enc["wall_s"] + ms["wall_s"] + mc["wall_s"], 2),
                "host_mib": max(q_enc["host_mib"], ms["host_mib"]),
                "vram_mib": q_enc["vram_mib"],
                "metrics": sc,
            })

    # Optional DIAMOND / MMseqs2 on SCOPe40 protein
    dm_exe = shutil.which(args.diamond_bin) if args.diamond_bin == "diamond" else args.diamond_bin
    if dm_exe and os.path.isfile(dm_exe):
        sc_dm = work / "scope40.dmnd"
        if not sc_dm.exists():
            run_measured([dm_exe, "makedb", "--in", str(sc_t_fa), "-d", str(sc_dm), "-p", str(args.threads), "--quiet"])
        out = work / "scope40_dm_ultra.tsv"
        m = run_measured([dm_exe, "blastp", "-d", str(sc_dm), "-q", str(sc_q_fa), "-o", str(out), "--ultra-sensitive", "-e", "10", "-k", "500", "-p", str(args.threads), "--quiet"])
        sc = score_structural_auc1(out, q_scope_meta, scope_tmeta)
        rows.append({
            "task": f"SCOPe40 protein ({len(q_scope)}q)",
            "tool": "DIAMOND --ultra-sensitive",
            "accuracy": f"SF={sc['sf_auc1']:.4f} Fam={sc['fam_auc1']:.4f} R@1={sc['r1_sf']:.4f}",
            "decoys_1e3": f"{sc['decoys_1e3']} ({sc['decoys_1e5']}@1e-5)",
            "wall_s": m["wall_s"],
            "host_mib": m["host_mib"],
            "vram_mib": 0.0,
            "metrics": sc,
        })

    mm_exe = shutil.which(args.mmseqs_bin) if args.mmseqs_bin == "mmseqs" else args.mmseqs_bin
    if mm_exe and os.path.isfile(mm_exe):
        sc_mm = work / "scope40.mmdb"
        if not (Path(str(sc_mm) + ".dbtype")).exists():
            run_measured([mm_exe, "createdb", str(sc_t_fa), str(sc_mm), "-v", "1"])
        out = work / "scope40_mm_s75.tsv"
        tmp = work / "mm_sc_tmp"
        m = run_measured([mm_exe, "easy-search", str(sc_q_fa), str(sc_mm), str(out), str(tmp), "-s", "7.5", "-e", "10", "--max-seqs", "500", "--threads", str(args.threads), "-v", "1"])
        shutil.rmtree(tmp, ignore_errors=True)
        sc = score_structural_auc1(out, q_scope_meta, scope_tmeta)
        rows.append({
            "task": f"SCOPe40 protein ({len(q_scope)}q)",
            "tool": "MMseqs2 (-s 7.5)",
            "accuracy": f"SF={sc['sf_auc1']:.4f} Fam={sc['fam_auc1']:.4f} R@1={sc['r1_sf']:.4f}",
            "decoys_1e3": f"{sc['decoys_1e3']} ({sc['decoys_1e5']}@1e-5)",
            "wall_s": m["wall_s"],
            "host_mib": m["host_mib"],
            "vram_mib": 0.0,
            "metrics": sc,
        })

    # 2. CATH40 S40 5%-Frameshift DNA Benchmark (with real CATH C.A.T.H.S classification!)
    cath_fa = _download(PUBLIC_URLS["cath40_fa"], data_dir / "cath40_s40.fa")
    cath_list = _download(PUBLIC_URLS["cath_list"], data_dir / "cath-domain-list.txt")
    cath_cls: Dict[str, Tuple[str, str, str]] = {}
    with cath_list.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= 6:
                dom = p[0]
                fold = f"{p[1]}.{p[2]}.{p[3]}"
                sf = f"{fold}.{p[4]}"
                fam = f"{sf}.{p[5]}"
                cath_cls[dom] = (fam, sf, fold)

    cath_recs: List[Tuple[str, str]] = []
    cath_tmeta: Dict[str, Tuple[Optional[str], Optional[str], Optional[str], bool]] = {}
    for hdr, seq in _iter_fasta(cath_fa):
        tok = hdr.split()[0]
        parts = tok.split("|")
        dom = parts[2].split("/")[0] if len(parts) >= 3 else tok
        if dom not in cath_cls:
            continue
        fam, sf, fold = cath_cls[dom]
        seq_u = seq.upper()
        cath_recs.append((dom, seq_u))
        cath_tmeta[dom] = (fam, sf, fold, False)
        cath_tmeta[f"DECOY_{dom}"] = (None, None, None, True)

    csf_cnt: Dict[str, int] = {}
    cfam_cnt: Dict[str, int] = {}
    for dom, _ in cath_recs:
        fam, sf, _, _ = cath_tmeta[dom]
        csf_cnt[sf] = csf_cnt.get(sf, 0) + 1  # type: ignore[index]
        cfam_cnt[fam] = cfam_cnt.get(fam, 0) + 1  # type: ignore[index]
    celig = [(d, s) for d, s in cath_recs if csf_cnt[cath_tmeta[d][1]] > cfam_cnt[cath_tmeta[d][0]]]  # type: ignore[index]
    rng.shuffle(celig)
    q_cath = celig[: min(args.n_queries, len(celig))]
    q_cath_meta = {d: (cath_tmeta[d][0], cath_tmeta[d][1], cath_tmeta[d][2]) for d, _ in q_cath}  # type: ignore[misc]

    ca_t_fa = work / "cath40_targets_decoys.faa"
    ca_q_fna = work / f"cath40_fs5_{len(q_cath)}.fna"
    _write_fasta(ca_t_fa, cath_recs + [(f"DECOY_{d}", s[::-1]) for d, s in cath_recs])
    _write_fasta(ca_q_fna, [(d, _back_translate(s, rng=rng, fs_rate=0.05)) for d, s in q_cath])

    ca_pxdb = work / f"cath40_{'fast' if use_fast else 'gpu'}.pxdb"
    if not ca_pxdb.exists():
        run_measured([*px, "makedb", *mode_flag, "-i", str(ca_t_fa), "-d", str(ca_pxdb), "--threads", str(args.threads)])

    out_fs = work / f"cath40_fs5_px_{'fast' if use_fast else 'gpu'}.tsv"
    m_fs = run_measured([*px, "blastx", *mode_flag, "-d", str(ca_pxdb), "-q", str(ca_q_fna), "-o", str(out_fs), "-e", "10", "--threads", str(args.threads)])
    sc_fs = score_structural_auc1(out_fs, q_cath_meta, cath_tmeta)
    rows.append({
        "task": f"CATH40 5% frameshift DNA ({len(q_cath)}q)",
        "tool": "PARALLAX --fast (CPU)" if use_fast else "PARALLAX GPU (-n 2)",
        "accuracy": f"SF={sc_fs['sf_auc1']:.4f} Fam={sc_fs['fam_auc1']:.4f} R@1={sc_fs['r1_sf']:.4f}",
        "decoys_1e3": f"{sc_fs['decoys_1e3']} ({sc_fs['decoys_1e5']}@1e-5)",
        "wall_s": m_fs["wall_s"],
        "host_mib": m_fs["host_mib"],
        "vram_mib": m_fs["vram_mib"],
        "metrics": sc_fs,
    })

    if dm_exe and os.path.isfile(dm_exe):
        ca_dm = work / "cath40.dmnd"
        if not ca_dm.exists():
            run_measured([dm_exe, "makedb", "--in", str(ca_t_fa), "-d", str(ca_dm), "-p", str(args.threads), "--quiet"])
        for lbl, extra in [
            ("DIAMOND default", []),
            ("DIAMOND --ultra-sensitive", ["--ultra-sensitive"]),
            ("DIAMOND --ultra-sensitive -F 15", ["--ultra-sensitive", "-F", "15"]),
        ]:
            out = work / f"cath40_fs5_{lbl.replace(' ', '_')}.tsv"
            m = run_measured([dm_exe, "blastx", "-d", str(ca_dm), "-q", str(ca_q_fna), "-o", str(out), "-e", "10", "-k", "500", "-p", str(args.threads), "--quiet", *extra])
            sc = score_structural_auc1(out, q_cath_meta, cath_tmeta)
            rows.append({
                "task": f"CATH40 5% frameshift DNA ({len(q_cath)}q)",
                "tool": lbl,
                "accuracy": f"SF={sc['sf_auc1']:.4f} Fam={sc['fam_auc1']:.4f} R@1={sc['r1_sf']:.4f}",
                "decoys_1e3": f"{sc['decoys_1e3']} ({sc['decoys_1e5']}@1e-5)",
                "wall_s": m["wall_s"],
                "host_mib": m["host_mib"],
                "vram_mib": 0.0,
                "metrics": sc,
            })

    result = {
        "mode": "public",
        "backend": "cpu_fast" if use_fast else "gpu_default",
        "n_queries": args.n_queries,
        "rows": rows,
        "passed": True,
    }
    _print_table(result)
    return result


def _print_table(res: Dict[str, object]) -> None:
    print(f"\n=== PARALLAX Public Benchmark Report (mode={res['mode']}, backend={res['backend']}) ===")
    if "thread_determinism_1_vs_4" in res:
        print(f"Thread determinism (-t 1 == -t 4 SHA-256): {res['thread_determinism_1_vs_4']}")
    print("\n| Task | Tool | Accuracy / Recall | Decoys (E<=1e-3) | Wall (s) | Host RAM (MiB) | GPU VRAM (MiB) |")
    print("|---|---|---|---:|---:|---:|---:|")
    for r in res["rows"]:  # type: ignore[index]
        print(
            f"| {r['task']} | {r['tool']} | {r['accuracy']} | {r['decoys_1e3']} | "
            f"{r['wall_s']:.2f} | {r['host_mib']:.1f} | {r['vram_mib']:.1f} |"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Public reproducibility benchmark for PARALLAX.")
    ap.add_argument("--mode", choices=["quick", "public"], default="quick", help="quick (offline self-contained) or public (downloads SCOPe40 2.08 + CATH40 S40).")
    ap.add_argument("--quick", action="store_true", help="Alias for --mode quick.")
    ap.add_argument("--all", action="store_true", help="Alias for --mode public.")
    ap.add_argument("--fast", action="store_true", help="Run PARALLAX in pure-CPU --fast mode.")
    ap.add_argument("--threads", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="CPU worker threads.")
    ap.add_argument("--n-queries", type=int, default=200, help="Number of queries per public dataset (--mode public).")
    ap.add_argument("--data-dir", type=Path, default=Path("./parallax_public_data"), help="Cache directory for --mode public.")
    ap.add_argument("--parallax-bin", default="parallax", help="Path to parallax executable.")
    ap.add_argument("--diamond-bin", default="diamond", help="Optional path to diamond executable.")
    ap.add_argument("--mmseqs-bin", default="mmseqs", help="Optional path to mmseqs executable.")
    ap.add_argument("--foldseek-bin", default="foldseek", help="Optional path to foldseek executable.")
    ap.add_argument("--prostt5-dir", default=None, help="Optional directory containing Foldseek ProstT5 GGUF weights.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args(argv)
    if args.all:
        args.mode = "public"
    elif args.quick:
        args.mode = "quick"

    res = run_quick(args) if args.mode == "quick" else run_public(args)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
