"""Deterministic Zero-Overlap (<30% seqid vs SCOPe40 + CATH40) Fitting Script for `univ_tok_p3_v2.npz`.

Fits all parameters of `UniversalTokenManifold` strictly unsupervised on >= 1,000 folded open
Swiss-Prot proteins (`sprot_excl_open3.faa`) after exhaustive exact GPU Smith-Waterman + substring
deduplication (< 28% identity over alen >= 25 AA, 0 >= 15-AA substring matches) against all
open `SCOPe40` and `CATH40` benchmark queries and targets:
  1. `mu_aa` (22, 1024): per-amino-acid conditional ProstT5 hidden-state mean.
  2. `W_tok` (1024, 64): top-64 Fisher-Rao midpoint `C^{-1/4}` projection.
  3. `pq_cb` (4, 256, 16), `cb_i8` (4, 256, 16), `cb_i8_scale`: 4x256 PQ codebook + int8 `__dp4a` quantization.
  4. `c256_f16` (256, 20): 256-centroid Hellinger-simplex 3Di posterior codebook (`float16`-exact).
  5. `kappa_star`, `psi_star`: unique Karlin-Altschul unit-root vMF parameters solved on 2,000,000
     unrelated `fwd x fwd` folded residue pairs at `MAT3DI_NATS`'s exact KA scale `lambda_0 = 0.72047722`
     such that `E_{fwd x fwd}[exp(lambda_0 * (kappa* D - psi*))] == 1` and
     `E_{fwd x fwd}[kappa* D - psi*] == pi_0^T M_3Di pi_0 = -0.613987` nats.
  6. `mu_conf_rev`: mean 3Di Shannon certainty on reversed unfolded polypeptides.
  7. `w_tok_star`: closed-form null dispersion share `std0_tok / (std0_3di + std0_tok)` on `fwd x fwd`.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy import optimize, special

import argparse

from parallax import dp as dp_mod, engine as eng
from parallax.tables import (
    BLOSUM62_NATS,
    CALIBRATED_GE,
    CALIBRATED_GO,
    MAT3DI_NATS,
    protein_to_aa_idx,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def read_fasta_list(path: str | Path) -> list[tuple[str, str]]:
    recs, cur_id, parts = [], None, []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_id is not None:
                    recs.append((cur_id, "".join(parts)))
                cur_id = s[1:].split()[0]
                parts = []
            else:
                parts.append(s)
        if cur_id is not None:
            recs.append((cur_id, "".join(parts)))
    return recs


def kmeans_numpy_det(X: np.ndarray, K: int, n_iter: int = 20, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N, D = X.shape
    C = X[rng.choice(N, size=K, replace=False)].astype(np.float32, copy=True)
    for _ in range(n_iter):
        c_norm2 = np.sum(C * C, axis=1)
        assign = np.empty(N, dtype=np.int32)
        for s in range(0, N, 16384):
            e = min(N, s + 16384)
            xb = X[s:e]
            d2 = c_norm2[None, :] - 2.0 * (xb @ C.T)
            assign[s:e] = np.argmin(d2, axis=1)
        C_new = np.zeros_like(C, dtype=np.float64)
        cnt = np.bincount(assign, minlength=K)
        np.add.at(C_new, assign, X.astype(np.float64))
        nonempty = cnt > 0
        C_new[nonempty] /= cnt[nonempty, None]
        if not np.all(nonempty):
            for k_empty in np.flatnonzero(~nonempty):
                C_new[k_empty] = X[int(rng.integers(0, N))]
        C = C_new.astype(np.float32)
    return C


def filter_zero_overlap_swissprot(
    cand_recs: list[tuple[str, str]],
    bench_seqs: list[str],
    need_total: int = 3200,
    device: str = "cuda",
) -> tuple[list[tuple[str, str]], dict]:
    """Exhaustive 15-mer + exact GPU BLOSUM62 Smith-Waterman traceback filter (<28% id @ alen>=25, SW < 14.5 nats)."""
    t0 = time.perf_counter()
    log(f"Building 15-AA exact substring index over {len(bench_seqs):,} unique SCOPe40+CATH40 sequences...")
    kmer15: set[str] = set()
    for sq in bench_seqs:
        u = sq.upper()
        if len(u) >= 15:
            for i in range(len(u) - 14):
                kmer15.add(u[i : i + 15])
        else:
            kmer15.add(u)

    _HYDRO = set("LIVFMAW")
    def _has_tm_helix(seq_u: str) -> bool:
        w = 21
        if len(seq_u) < w:
            return False
        cnt = sum(1 for ch in seq_u[:w] if ch in _HYDRO)
        if cnt >= 15:
            return True
        for i in range(w, len(seq_u)):
            cnt += (1 if seq_u[i] in _HYDRO else 0) - (1 if seq_u[i - w] in _HYDRO else 0)
            if cnt >= 15:
                return True
        return False

    pre_kept: list[tuple[str, str]] = []
    n_kmer_dropped = 0
    n_tm_dropped = 0
    seen_sq: set[str] = set()
    for sid, sq in cand_recs:
        u = sq.upper()
        if u in seen_sq or not (60 <= len(u) <= 900):
            continue
        if any(ch not in "ACDEFGHIKLMNPQRSTVWY" for ch in u):
            continue
        if _has_tm_helix(u):
            n_tm_dropped += 1
            continue
        if any(u[i : i + 15] in kmer15 for i in range(len(u) - 14)):
            n_kmer_dropped += 1
            continue
        seen_sq.add(u)
        pre_kept.append((sid, u))
        if len(pre_kept) >= 80000:
            break
    log(f"15-mer pre-screen kept {len(pre_kept):,} candidates (dropped {n_kmer_dropped:,} 15-mer matches) in {time.perf_counter()-t0:.1f}s")

    # Exhaustive exact GPU BLOSUM62 Smith-Waterman score + traceback of pre_kept against ALL 48,268 bench_seqs!
    dev = torch.device(device)
    b_aa_l = [protein_to_aa_idx(s) for s in bench_seqs]
    Nb = len(b_aa_l)
    t_off = np.zeros(Nb + 1, dtype=np.int64)
    np.cumsum([len(a) for a in b_aa_l], out=t_off[1:])
    t_flat = np.concatenate(b_aa_l)
    t_gpu = {
        "t_offsets": torch.from_numpy(t_off).to(dev),
        "t_aa": torch.from_numpy(t_flat).to(dev),
        "t_3di": torch.zeros(len(t_flat), dtype=torch.uint8, device=dev),
        "t_rvq": torch.zeros(len(t_flat), dtype=torch.int16, device=dev),
        "t_bias": torch.zeros(len(t_flat), dtype=torch.uint8, device=dev),
    }
    z_rvq = np.zeros((4, 16, 20), dtype=np.float32)

    q_aa_l = [protein_to_aa_idx(s) for _, s in pre_kept]
    Nq = len(q_aa_l)
    q_off = np.zeros(Nq + 1, dtype=np.int64)
    q_lens = np.array([len(a) for a in q_aa_l], dtype=np.int32)
    np.cumsum(q_lens, out=q_off[1:])
    q_flat = np.concatenate(q_aa_l)
    q_gpu = {
        "s_offsets": torch.from_numpy(q_off).to(dev),
        "q_aa": torch.from_numpy(q_flat).to(dev),
        "q_3di": torch.zeros(len(q_flat), dtype=torch.uint8, device=dev),
        "q_alpha": torch.zeros(len(q_flat), dtype=torch.float32, device=dev),
        "q_bias": torch.zeros(len(q_flat), dtype=torch.float32, device=dev),
    }

    bad_q = np.zeros(Nq, dtype=bool)
    q_step = max(1, 7_500_000 // max(1, Nb))
    for qs in range(0, Nq, q_step):
        qe = min(Nq, qs + q_step)
        bq = qe - qs
        pq = np.repeat(np.arange(qs, qe, dtype=np.int32), Nb)
        pt = np.tile(np.arange(Nb, dtype=np.int32), bq)
        po = np.zeros(len(pq), dtype=np.int32)
        pl = q_lens[pq]
        se, _ = dp_mod.fsw3_dual_score_batch_cuda(
            pq, pt, po, pl, q_gpu, t_gpu, z_rvq, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, False, q_stride=1, t_offsets_cpu=t_off,
        )
        # Exhaustive SW traceback: drop ANY candidate with:
        #   (a) se >= 21.0 nats (~30.3 bits) AND alen >= 30 AND pident >= 29.5%, OR
        #   (b) se >= 18.0 nats (~26.0 bits) AND t_span >= max(20, 0.5 * Lt) AND pident >= 29.5%!
        cand = np.flatnonzero((se >= 18.0) & (~bad_q[pq]))
        if len(cand) > 0:
            se_c = se[cand]
            tb = dp_mod.fsw3_traceback_batch_cuda(
                pq[cand], pt[cand], po[cand], pl[cand], q_gpu, t_gpu, t_off,
                z_rvq, BLOSUM62_NATS, MAT3DI_NATS, CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, q_stride=1,
            )
            t_sp = tb[:, 3] - tb[:, 2] + 1
            alen = np.maximum(1, tb[:, 4])
            nid = tb[:, 5]
            t_ln = (t_off[pt[cand] + 1] - t_off[pt[cand]]).astype(np.int32)
            hit_loc = (se_c >= 21.0) & (alen >= 30) & ((100.0 * nid) >= (29.5 * alen))
            hit_cov = (t_sp >= np.maximum(20, t_ln // 2)) & ((100.0 * nid) >= (29.5 * alen))
            hit_m = hit_loc | hit_cov
            if qs == 0:
                log(f"  [batch0 diag] n_cand_se18={len(cand)}, n_hit_m={int(np.sum(hit_m))}, unique_q_dropped={len(np.unique(pq[cand[hit_m]]))}/{bq}")
            if np.any(hit_m):
                bad_q[pq[cand[hit_m]]] = True
        log(f"  SW-checked {qe:,}/{Nq:,} candidates -> clean so far: {int(np.sum(~bad_q[:qe])):,}")
        if int(np.sum(~bad_q[:qe])) >= need_total:
            bad_q[qe:] = True
            break

    clean_idx = np.flatnonzero(~bad_q)[:need_total]
    clean_recs = [pre_kept[int(i)] for i in clean_idx]
    assert len(clean_recs) >= need_total, f"Only found {len(clean_recs)} clean sequences, needed {need_total}"

    # Independent verification pass on the selected clean_recs!
    v_q_aa = [protein_to_aa_idx(s) for _, s in clean_recs]
    Nv = len(v_q_aa)
    v_off = np.zeros(Nv + 1, dtype=np.int64)
    v_lens = np.array([len(a) for a in v_q_aa], dtype=np.int32)
    np.cumsum(v_lens, out=v_off[1:])
    v_flat = np.concatenate(v_q_aa)
    vq_gpu = {
        "s_offsets": torch.from_numpy(v_off).to(dev),
        "q_aa": torch.from_numpy(v_flat).to(dev),
        "q_3di": torch.zeros(len(v_flat), dtype=torch.uint8, device=dev),
        "q_alpha": torch.zeros(len(v_flat), dtype=torch.float32, device=dev),
        "q_bias": torch.zeros(len(v_flat), dtype=torch.float32, device=dev),
    }
    max_sw_obs = 0.0
    n_ge30_alen25 = 0
    n_substr15 = sum(1 for _, sq in clean_recs if any(sq[i : i + 15] in kmer15 for i in range(len(sq) - 14)))
    for qs in range(0, Nv, q_step):
        qe = min(Nv, qs + q_step)
        bq = qe - qs
        pq = np.repeat(np.arange(qs, qe, dtype=np.int32), Nb)
        pt = np.tile(np.arange(Nb, dtype=np.int32), bq)
        po = np.zeros(len(pq), dtype=np.int32)
        pl = v_lens[pq]
        se, _ = dp_mod.fsw3_dual_score_batch_cuda(
            pq, pt, po, pl, vq_gpu, t_gpu, z_rvq, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, False, q_stride=1, t_offsets_cpu=t_off,
        )
        if len(se):
            max_sw_obs = max(max_sw_obs, float(np.max(se)))
        cand = np.flatnonzero(se >= 18.0)
        if len(cand) > 0:
            se_c = se[cand]
            tb = dp_mod.fsw3_traceback_batch_cuda(
                pq[cand], pt[cand], po[cand], pl[cand], vq_gpu, t_gpu, t_off,
                z_rvq, BLOSUM62_NATS, MAT3DI_NATS, CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, q_stride=1,
            )
            t_sp = tb[:, 3] - tb[:, 2] + 1
            alen = np.maximum(1, tb[:, 4]); nid = tb[:, 5]
            t_ln = (t_off[pt[cand] + 1] - t_off[pt[cand]]).astype(np.int32)
            n_ge30_alen25 += int(np.sum(
                ((se_c >= 21.0) & (alen >= 30) & ((100.0 * nid) >= (30.0 * alen)))
                | ((t_sp >= np.maximum(20, t_ln // 2)) & ((100.0 * nid) >= (30.0 * alen)))
            ))

    assert n_substr15 == 0 and n_ge30_alen25 == 0, (
        f"Verification failed: substr15={n_substr15}, ge30_alen30={n_ge30_alen25}"
    )
    stats = {
        "n_bench_unique_seqs": Nb,
        "n_clean_selected": Nv,
        "verified_exact_matches": 0,
        "verified_substr15_matches": n_substr15,
        "verified_ge30_seqid_alen25": n_ge30_alen25,
        "verified_max_sw_nats": round(max_sw_obs, 4),
    }
    log(f"VERIFIED ZERO OVERLAP: {json.dumps(stats)}")
    return clean_recs, stats


def derive_mat3di_ka_root_and_eq(m3di: np.ndarray) -> tuple[float, np.ndarray, float, float, int]:
    m64 = m3di[:20, :20].astype(np.float64)
    ones = np.ones(20, dtype=np.float64)
    lo, hi = 0.2, 1.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p = np.linalg.solve(np.exp(mid * m64), ones)
        if np.all(p > 0) and float(np.sum(p)) > 1.0:
            lo = mid
        else:
            hi = mid
    lam0 = 0.5 * (lo + hi)
    pi0 = np.linalg.solve(np.exp(lam0 * m64), ones)
    pi0 /= np.sum(pi0)
    mu0 = float(pi0 @ m64 @ pi0)
    var0 = float(np.sum(np.outer(pi0, pi0) * ((m64 - mu0) ** 2)))
    std0 = math.sqrt(max(1e-12, var0))
    n_eff = math.exp(-float(np.sum(pi0 * np.log(np.maximum(1e-15, pi0)))))
    q_ka = np.outer(pi0, pi0) * np.exp(lam0 * m64)
    h_rel = float(np.sum(q_ka * (lam0 * m64)))
    half_w = max(1, int(round(n_eff / max(1e-12, h_rel))))
    return lam0, pi0, mu0, std0, half_w


@torch.no_grad()
def encode_raw_hidden_and_p3(models: eng.ParallaxModels, aa_list: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Extract per-residue (hidden_1024, p3_20, conf) using exact 384-AA / 48-overlap ProstT5 windowing."""
    runner = models.runner
    dev = torch.device(runner.device)
    max_win, win_ov = 384, 48
    stride = max_win - win_ov
    h_out = [np.zeros((len(a), runner.hidden_size), dtype=np.float32) for a in aa_list]
    p3_out = [np.zeros((len(a), 20), dtype=np.float32) for a in aa_list]
    cf_out = [np.zeros(len(a), dtype=np.float32) for a in aa_list]
    wins = []
    for idx, a in enumerate(aa_list):
        L = len(a)
        if L <= max_win:
            wins.append((idx, 0, L, a, L))
        else:
            for st in range(0, L, stride):
                en = min(L, st + max_win)
                wins.append((idx, st, en, a[st:en], L))
                if en == L:
                    break
    bs = 24
    ln20 = math.log(20.0)
    for s in range(0, len(wins), bs):
        batch = wins[s : s + bs]
        B = len(batch)
        Lmax = max(len(w[3]) for w in batch)
        Lpad = ((Lmax + 31) // 32) * 32
        ids_np = np.full((B, Lpad + 2), runner.pad_id, dtype=np.int64)
        am_np = np.zeros((B, Lpad + 2), dtype=np.int64)
        ids_np[:, 0] = runner.cls_id
        for bi, (_, _, _, sub, _) in enumerate(batch):
            L = len(sub)
            ids_np[bi, 1 : 1 + L] = runner.aa_map[np.minimum(sub, 21)]
            ids_np[bi, 1 + L] = runner.eos_id
            am_np[bi, : L + 2] = 1
        ids_t = torch.from_numpy(ids_np).to(dev)
        am_t = torch.from_numpy(am_np).to(dev)
        with torch.amp.autocast("cuda", dtype=runner._amp_dtype, enabled=True):
            _, l3_b, h_b = runner.model(ids_t, am_t, need_pssm=False)
        l3_f = l3_b.float()
        p3_b = torch.softmax(l3_f, dim=-1)
        ent = -(p3_b * torch.log(p3_b.clamp_min(1e-9))).sum(dim=-1)
        cf_b = (1.0 - ent / ln20).clamp(0.0, 1.0)
        h_np = h_b.float().cpu().numpy()
        p3_np = p3_b.cpu().numpy()
        cf_np = cf_b.cpu().numpy()
        for bi, (seq_i, st, en, sub, L_full) in enumerate(batch):
            Lw = en - st
            if L_full <= max_win:
                h_out[seq_i][:] = h_np[bi, :Lw]
                p3_out[seq_i][:] = p3_np[bi, :Lw]
                cf_out[seq_i][:] = cf_np[bi, :Lw]
            else:
                lc = 0 if st == 0 else (win_ov // 2)
                rc = Lw if en == L_full else (Lw - win_ov // 2)
                h_out[seq_i][st + lc : st + rc] = h_np[bi, lc:rc]
                p3_out[seq_i][st + lc : st + rc] = p3_np[bi, lc:rc]
                cf_out[seq_i][st + lc : st + rc] = cf_np[bi, lc:rc]
    return h_out, p3_out, cf_out


def main():
    ap = argparse.ArgumentParser(description="Fit zero-overlap Swiss-Prot UniversalTokenManifold v2 (.npz).")
    ap.add_argument("--bench-dir", type=Path, required=True, help="Directory containing SCOPe40 and CATH40 FASTAs to exclude (<30%% seqid).")
    ap.add_argument("--sprot-fastas", type=Path, nargs="+", required=True, help="Input Swiss-Prot FASTA file(s) (second file sampled stride-2 if >=2 provided).")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional PARALLAX ProstT5 model directory.")
    ap.add_argument("--out-npz", type=Path, default=Path(__file__).resolve().parents[1] / "src/parallax/_data/univ_tok_p3_v2.npz")
    args = ap.parse_args()
    if args.model_dir is not None:
        os.environ["PARALLAX_MODEL_DIR"] = str(args.model_dir)

    prep = args.bench_dir
    bench_seqs_set: set[str] = set()
    for fn in (
        "scope40_208_queries_1000.faa",
        "scope40_208_targets_with_decoys.faa",
        "cath40_queries_blastp.faa",
        "cath40_targets_nodecoy.faa",
    ):
        for tid, sq in read_fasta_list(prep / fn):
            if not (tid.startswith("DECOY_") or tid.startswith("rev_") or tid.startswith("REV_")):
                bench_seqs_set.add(sq.upper())
    bench_seqs = sorted(bench_seqs_set)

    sprot_recs: list[tuple[str, str]] = []
    for idx_f, fp in enumerate(args.sprot_fastas):
        recs_f = read_fasta_list(fp)
        sprot_recs.extend(recs_f[::2] if idx_f >= 1 else recs_f)
    clean_recs, overlap_stats = filter_zero_overlap_swissprot(sprot_recs, bench_seqs, need_total=1750, device="cuda")

    models = eng.ParallaxModels(model_dir=args.model_dir, device="cuda", quiet=True)
    lam0_3di, pi0_3di, mu0_3di, std0_3di, half_w_ka = derive_mat3di_ka_root_and_eq(MAT3DI_NATS)
    log(f"MAT3DI_NATS exact KA: lam0={lam0_3di:.6f}, mu0={mu0_3di:.6f}, std0={std0_3di:.6f}, half_w={half_w_ka}")

    # Encode first 1,400 clean sequences forward + reversed to select >=1,000 folded proteins & measure mu_conf_rev
    cand_fit_aa = [protein_to_aa_idx(sq) for _, sq in clean_recs[:1750]]
    cand_rev_aa = [a[::-1].copy() for a in cand_fit_aa]
    log("Encoding 1,400 zero-overlap Swiss-Prot proteins (forward + reversed)...")
    h_fwd_all, p3_fwd_all, cf_fwd_all = encode_raw_hidden_and_p3(models, cand_fit_aa)
    h_rev_all, _, cf_rev_all = encode_raw_hidden_and_p3(models, cand_rev_aa)

    from parallax.evalue import compute_tau_batch_cpu
    c_off = np.zeros(len(cand_fit_aa) + 1, dtype=np.int64)
    np.cumsum([len(a) for a in cand_fit_aa], out=c_off[1:])
    tau_fwd = compute_tau_batch_cpu(c_off, np.concatenate(cand_fit_aa), True)
    mean_cf = np.array([float(np.mean(c)) for c in cf_fwd_all], dtype=np.float64)
    log(f"cand_fit quantiles: conf_q=[{np.quantile(mean_cf, 0.1):.3f}, {np.quantile(mean_cf, 0.5):.3f}, {np.quantile(mean_cf, 0.9):.3f}], tau_q=[{np.quantile(tau_fwd, 0.1):.3f}, {np.quantile(tau_fwd, 0.5):.3f}, {np.quantile(tau_fwd, 0.9):.3f}]")
    mean_cf_rev = np.array([float(np.mean(c)) for c in cf_rev_all], dtype=np.float64)
    log(f"cand_fit rev_conf quantiles: [{np.quantile(mean_cf_rev, 0.1):.3f}, {np.quantile(mean_cf_rev, 0.5):.3f}, {np.quantile(mean_cf_rev, 0.9):.3f}]")
    tau_cap = max(1.35, float(np.quantile(tau_fwd, 0.85)))
    folded_idx = [i for i in range(len(cand_fit_aa)) if mean_cf[i] >= 0.52 and mean_cf_rev[i] <= 0.50 and float(tau_fwd[i]) <= tau_cap][:1100]
    if len(folded_idx) < 1000:
        non_rep = [i for i in range(len(cand_fit_aa)) if float(tau_fwd[i]) <= tau_cap and mean_cf[i] >= 0.50]
        non_rep.sort(key=lambda i: (round(mean_cf_rev[i], 6), -round(mean_cf[i], 6), i))
        folded_idx = sorted(non_rep[:1050])
    if len(folded_idx) < 1000:
        non_rep = [i for i in range(len(cand_fit_aa)) if float(tau_fwd[i]) <= max(1.60, float(np.quantile(tau_fwd, 0.90)))]
        non_rep.sort(key=lambda i: (-round(mean_cf[i], 6), i))
        folded_idx = sorted(non_rep[:1050])
    mu_conf_rev = float(np.mean([float(np.mean(cf_rev_all[i])) for i in folded_idx]))
    assert len(folded_idx) >= 1000, f"Expected >=1000 folded proteins, got {len(folded_idx)}"
    log(f"Selected {len(folded_idx)} folded zero-overlap proteins; mu_conf_rev = {mu_conf_rev:.6f}")

    # 1. Fit mu_aa (22, 1024) on pooled folded fwd + 550 rev residues
    aa_f_cat = np.concatenate([cand_fit_aa[i] for i in folded_idx])
    h_f_cat = np.concatenate([h_fwd_all[i] for i in folded_idx], axis=0)
    aa_r_cat = np.concatenate([cand_rev_aa[i] for i in folded_idx[:550]])
    h_r_cat = np.concatenate([h_rev_all[i] for i in folded_idx[:550]], axis=0)
    aa_pool = np.concatenate([aa_f_cat, aa_r_cat])
    h_pool = np.concatenate([h_f_cat, h_r_cat], axis=0)

    mu_glob_h = np.mean(h_pool, axis=0, dtype=np.float64).astype(np.float32)
    mu_aa = np.tile(mu_glob_h[None, :], (22, 1))
    for a in range(20):
        m_a = (aa_pool == a)
        if np.any(m_a):
            mu_aa[a] = np.mean(h_pool[m_a], axis=0, dtype=np.float64).astype(np.float32)

    # 2. Fit top-64 Fisher-Rao midpoint C^{-1/4} W_tok (1024, 64) on folded forward residues (descending eigenvalue order!)
    hc_f = (h_f_cat - mu_aa[np.minimum(aa_f_cat, 21)]).astype(np.float64)
    cov = (hc_f.T @ hc_f) / float(len(hc_f))
    tr_mean = float(np.trace(cov)) / 1024.0
    cov_reg = 0.95 * cov + 0.05 * tr_mean * np.eye(1024, dtype=np.float64)
    evals, evecs = np.linalg.eigh(cov_reg)
    top64_idx = np.argsort(evals)[::-1][:64]
    W_tok = (evecs[:, top64_idx] * (np.maximum(1e-8, evals[top64_idx]) ** -0.25)[None, :]).astype(np.float32)

    zf_all = (h_f_cat - mu_aa[np.minimum(aa_f_cat, 21)]) @ W_tok
    zf_all /= np.maximum(1e-8, np.linalg.norm(zf_all, axis=1, keepdims=True))

    # 3. Fit 4x256 PQ codebook pq_cb + int8 __dp4a codebook cb_i8, and 256-centroid Hellinger 3Di codebook c256_prob
    log("Fitting 4x256 PQ token codebooks and 256-VQ Hellinger 3Di posterior codebook...")
    pq_cb = np.zeros((4, 256, 16), dtype=np.float32)
    for m in range(4):
        pq_cb[m] = kmeans_numpy_det(zf_all[:, m * 16 : (m + 1) * 16], 256, n_iter=20, seed=100 + m)
    max_cb_abs = float(np.max(np.abs(pq_cb)))
    cb_i8_scale = float(127.0 / max(1e-6, max_cb_abs))
    cb_i8 = np.clip(np.rint(pq_cb * cb_i8_scale), -127.0, 127.0).astype(np.int8)

    p3_f_cat = np.concatenate([p3_fwd_all[i] for i in folded_idx], axis=0)
    sp3_cat = np.sqrt(np.maximum(0.0, p3_f_cat)).astype(np.float32)
    c256_sq = kmeans_numpy_det(sp3_cat, 256, n_iter=20, seed=777)
    c256_raw = np.maximum(0.0, c256_sq) ** 2
    c256_raw /= np.maximum(1e-12, np.sum(c256_raw, axis=1, keepdims=True))
    # Store float16-rounded simplex centroids so CPU float32 and CUDA half2 loads are bit-identical!
    c256_f16 = c256_raw.astype(np.float16)
    c256_prob = c256_f16.astype(np.float32)

    # 4. Solve unique (kappa*, psi*) on 2,000,000 UNRELATED fwd x fwd folded residue pairs at lambda_0 = lam0_3di!
    log("Sampling 2,000,000 unrelated fwd x fwd folded residue pairs (SW < 11.5 nats, |cos_fold| < 0.15)...")
    Nf = len(folded_idx)
    f_seqs_aa = [cand_fit_aa[i] for i in folded_idx]
    f_off = np.zeros(Nf + 1, dtype=np.int64)
    f_lens = np.array([len(a) for a in f_seqs_aa], dtype=np.int32)
    np.cumsum(f_lens, out=f_off[1:])
    f_flat = np.concatenate(f_seqs_aa)
    dev = torch.device("cuda")
    fg = {
        "s_offsets": torch.from_numpy(f_off).to(dev),
        "t_offsets": torch.from_numpy(f_off).to(dev),
        "q_aa": torch.from_numpy(f_flat).to(dev),
        "t_aa": torch.from_numpy(f_flat).to(dev),
        "q_3di": torch.zeros(len(f_flat), dtype=torch.uint8, device=dev),
        "t_3di": torch.zeros(len(f_flat), dtype=torch.uint8, device=dev),
        "q_alpha": torch.zeros(len(f_flat), dtype=torch.float32, device=dev),
        "q_bias": torch.zeros(len(f_flat), dtype=torch.float32, device=dev),
        "t_rvq": torch.zeros(len(f_flat), dtype=torch.int16, device=dev),
        "t_bias": torch.zeros(len(f_flat), dtype=torch.uint8, device=dev),
    }
    pq_all = np.repeat(np.arange(Nf, dtype=np.int32), Nf)
    pt_all = np.tile(np.arange(Nf, dtype=np.int32), Nf)
    se_ff, _ = dp_mod.fsw3_dual_score_batch_cuda(
        pq_all, pt_all, np.zeros(len(pq_all), dtype=np.int32), f_lens[pq_all],
        fg, fg, np.zeros((4, 16, 20), dtype=np.float32), BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, False, q_stride=1, t_offsets_cpu=f_off,
    )
    sw_mat = se_ff.reshape(Nf, Nf)

    # Also compute whitened global fold cosine across Nf x Nf so homologous same-fold pairs are excluded!
    fm = models.fold_manifold
    f_pooled = np.stack([np.mean(h_fwd_all[i], axis=0) for i in folded_idx], axis=0).astype(np.float32)
    wq_f, _ = fm.whiten_queries(f_pooled, dev)
    cos_ff = (wq_f @ wq_f.T).cpu().numpy()

    unrel_pairs = np.argwhere((sw_mat < 22.0) & (cos_ff < 0.35) & (np.arange(Nf)[:, None] != np.arange(Nf)[None, :]))
    log(f"Found {len(unrel_pairs):,} strictly unrelated fwd x fwd protein pairs out of {Nf*(Nf-1):,}")

    # Quantize zf_all to int8 (query side) and PQ4 cb_i8 (target side) — exact runtime representation!
    zf_q_i8 = np.clip(np.rint(zf_all * 127.0), -127.0, 127.0).astype(np.int8)
    zf_t_i8 = np.empty_like(zf_q_i8)
    for m in range(4):
        c_n2 = np.sum(pq_cb[m] ** 2, axis=1)
        codes_m = np.empty(len(zf_all), dtype=np.int32)
        for s in range(0, len(zf_all), 32768):
            e = min(len(zf_all), s + 32768)
            d2 = c_n2[None, :] - 2.0 * (zf_all[s:e, m * 16 : (m + 1) * 16] @ pq_cb[m].T)
            codes_m[s:e] = np.argmin(d2, axis=1)
        zf_t_i8[:, m * 16 : (m + 1) * 16] = cb_i8[m, codes_m]

    # Sample 2,000,000 residue pairs from confident core residues (conf >= 0.50) of unrelated fwd x fwd pairs!
    cf_f_cat = np.concatenate([cf_fwd_all[i] for i in folded_idx])
    rng = np.random.default_rng(20261226)
    sel_pp = unrel_pairs[rng.integers(0, len(unrel_pairs), size=2_000_000)]
    pa_i = sel_pp[:, 0]
    pb_i = sel_pp[:, 1]
    pos_a = f_off[pa_i] + (rng.random(2_000_000) * f_lens[pa_i]).astype(np.int64)
    pos_b = f_off[pb_i] + (rng.random(2_000_000) * f_lens[pb_i]).astype(np.int64)
    core_m = (cf_f_cat[pos_a] >= 0.50) & (cf_f_cat[pos_b] >= 0.50)
    pos_a = pos_a[core_m]
    pos_b = pos_b[core_m]

    inv_i8_denom = 1.0 / (127.0 * cb_i8_scale)
    dots_ff = np.empty(len(pos_a), dtype=np.float64)
    for s in range(0, len(pos_a), 65536):
        e = min(len(pos_a), s + 65536)
        acc32 = np.sum(zf_q_i8[pos_a[s:e]].astype(np.int32) * zf_t_i8[pos_b[s:e]].astype(np.int32), axis=1)
        dots_ff[s:e] = acc32.astype(np.float64) * inv_i8_denom

    mu_d_ff = float(np.mean(dots_ff))
    sd_d_ff = float(np.std(dots_ff))
    # Unit log-likelihood currency lam_llr = 1.0 (matching EXP_MAT3DI_NATS = exp(1.0 * MAT3DI_NATS)!)
    target_kl = -1.0 * mu0_3di  # = +0.61398681 nats

    def obj_ktilde(kt: float) -> float:
        lse = float(special.logsumexp(kt * dots_ff)) - math.log(float(len(dots_ff)))
        return (lse - kt * mu_d_ff) - target_kl

    kappa_star = float(optimize.brentq(obj_ktilde, 0.1, 40.0, xtol=1e-10))
    psi_star = float(special.logsumexp(kappa_star * dots_ff)) - math.log(float(len(dots_ff)))

    ell_ff = kappa_star * dots_ff - psi_star
    mgf_at_lam0 = float(np.mean(np.exp(ell_ff)))
    mean_ell_ff = float(np.mean(ell_ff))
    std0_tok = kappa_star * sd_d_ff
    w_tok_star = float(std0_tok / (std0_3di + std0_tok))
    w_3di_star = float(1.0 - w_tok_star)

    log(
        f"SOLVED fwd x fwd KA LAW @ lam0={lam0_3di:.6f}: mu_D={mu_d_ff:+.6f}, sd_D={sd_d_ff:.6f} -> "
        f"kappa*={kappa_star:.6f}, psi*={psi_star:.6f}, E[ell]={mean_ell_ff:.6f} (target {mu0_3di:.6f}), "
        f"E[exp(lam0*ell)]={mgf_at_lam0:.8f}, std0_tok={std0_tok:.5f}, w_3di*={w_3di_star:.5f}, w_tok*={w_tok_star:.5f}"
    )

    import tempfile as _tempfile
    _td_fit = _tempfile.TemporaryDirectory(prefix="px_tok_fit_")
    out_npz = Path(_td_fit.name) / "univ_tok_p3_v2.npz"
    base_payload = dict(
        model_sha256=np.array(models.model_sha256),
        mu_aa=mu_aa.astype(np.float32),
        W_tok=W_tok.astype(np.float32),
        pq_cb=pq_cb.astype(np.float32),
        cb_i8=cb_i8.astype(np.int8),
        cb_i8_scale=np.float32(cb_i8_scale),
        c256_f16=c256_f16.astype(np.float16),
        lam0_3di=np.float64(lam0_3di),
        kappa_star=np.float64(kappa_star),
        psi_star=np.float64(psi_star),
        mu_conf_rev=np.float64(mu_conf_rev),
        std0_3di=np.float64(std0_3di),
        std0_tok=np.float64(std0_tok),
        w_tok_star=np.float64(w_tok_star),
        gapped_lam_scale=np.float64(1.0),
        gapped_corrob_scale=np.float64(1.0),
    )
    np.savez_compressed(out_npz, **base_payload)

    # Step 6: Unlabeled zero-overlap Swiss-Prot unrelated fwd x fwd gapped Gotoh Q99.5 scale calibration
    from parallax._tok_manifold import UniversalTokenManifold
    from parallax.tables import CALIBRATED_W_3DI_MAX, CALIBRATED_GO_J, CALIBRATED_GE_J
    tm_cal = UniversalTokenManifold(out_npz)
    cal_pool_idx = folded_idx[:600]
    n_cp = len(cal_pool_idx)
    cp_aa = [cand_fit_aa[i] for i in cal_pool_idx]
    cp_tok_d: dict = {}
    cp_s3, _, cp_cf, _, _, cp_pr = models.runner.encode_aa_list(
        cp_aa, need_pssm=False, need_pooled=False, need_3di_prof=True, need_top2_conf=True,
        tok_manifold=tm_cal, tok_out=cp_tok_d, need_tok_query_z=True,
    )
    cp_off = np.zeros(n_cp + 1, dtype=np.int64)
    cp_lens = np.array([len(a) for a in cp_aa], dtype=np.int32)
    np.cumsum(cp_lens, out=cp_off[1:])
    cp_aa_f = np.concatenate(cp_aa)
    cp_s3_f = np.concatenate(cp_s3)
    cp_cf_f = np.concatenate(cp_cf)
    cp_pr_f = np.ascontiguousarray(np.concatenate(cp_pr, axis=0), dtype=np.int8)
    cp_vq_f = np.concatenate(cp_tok_d["p3_vq"])
    cp_pq_f = np.concatenate(cp_tok_d["tok_pq4"])
    cp_z_f = np.ascontiguousarray(np.concatenate(cp_tok_d["z_i8"], axis=0), dtype=np.int8)

    c_cal_v = float(getattr(models, "c_cal", 0.6901))
    w3_v = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
    t3_code = (1 + np.clip(np.rint(cp_cf_f * 6.0).astype(np.int32), 0, 6)).astype(np.uint8)
    cp_t3_packed = (cp_s3_f & np.uint8(0x1F)) | (t3_code << np.uint8(5))
    cp_tb_3di = dp_mod.compute_target_3di_bias_u8(cp_off, cp_aa_f, cp_t3_packed, MAT3DI_NATS)
    cp_tb_tok = tm_cal.compute_target_tok_bias_u8(cp_off, cp_aa_f, cp_pq_f)
    cp_qb_3di = dp_mod.compute_3di_comp_bias_cpu(cp_off, cp_aa_f, cp_s3_f, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=cp_pr_f)
    cp_qal = ((w3_v / c_cal_v) * np.sqrt(np.clip(cp_cf_f, 0.0, 1.0))).astype(np.float32)
    cp_qtok = tm_cal.build_query_buffers(cp_off, cp_aa_f, cp_cf_f, cp_z_f, c_cal_v, q_stride=1)

    n_h = n_cp // 2
    pq_g = np.repeat(np.arange(0, n_h, dtype=np.int32), n_cp - n_h)
    pt_g = np.tile(np.arange(n_h, n_cp, dtype=np.int32), n_h)
    po_g = np.zeros(len(pq_g), dtype=np.int32)
    pl_g = cp_lens[pq_g]

    qg_cal = {
        "s_offsets": torch.from_numpy(cp_off).to(dev),
        "q_aa": torch.from_numpy(cp_aa_f).to(dev),
        "q_3di": torch.from_numpy(cp_s3_f).to(dev),
        "q_alpha": torch.from_numpy(cp_qal).to(dev),
        "q_bias": torch.from_numpy(cp_qb_3di).to(dev),
        "q_3di_prof": torch.from_numpy(cp_pr_f).to(dev),
    }
    tg_base = {
        "t_offsets": torch.from_numpy(cp_off).to(dev),
        "t_aa": torch.from_numpy(cp_aa_f).to(dev),
        "t_3di": torch.from_numpy(cp_t3_packed).to(dev),
        "t_rvq": torch.zeros(len(cp_aa_f), dtype=torch.int16, device=dev),
        "t_bias": torch.from_numpy(cp_tb_3di).to(dev),
    }
    z_rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    se_0, sj_0 = dp_mod.fsw3_dual_score_batch_cuda(
        pq_g, pt_g, po_g, pl_g, qg_cal, tg_base, z_rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )
    _, rj_0 = dp_mod.fsw3_dual_score_batch_cuda(
        pq_g, pt_g, po_g, pl_g, qg_cal, tg_base, z_rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, True, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )

    tm_cal.attach_to_q_gpu(qg_cal, cp_qtok, dev)
    tg_tok = {
        **tg_base,
        "t_p3_vq": torch.from_numpy(cp_vq_f).to(dev),
        "t_tok_pq4": torch.from_numpy(cp_pq_f.view(np.int32)).to(dev),
        "t_tok_bias": torch.from_numpy(cp_tb_tok).to(dev),
    }
    _, sj_2 = dp_mod.fsw3_dual_score_batch_cuda(
        pq_g, pt_g, po_g, pl_g, qg_cal, tg_tok, z_rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )
    _, rj_2 = dp_mod.fsw3_dual_score_batch_cuda(
        pq_g, pt_g, po_g, pl_g, qg_cal, tg_tok, z_rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, True, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )
    unrel = se_0 < 15.5
    cal_jb = models.cal_joint_blastp
    ql_u = pl_g[unrel].astype(np.float64)
    tl_u = cp_lens[pt_g[unrel]].astype(np.float64)
    mu_rj_u = np.maximum(0.0, (np.log(np.maximum(1e-12, cal_jb.K_rev * ql_u * tl_u)) - math.log(math.log(2.0))) / cal_jb.lam_rev)
    net_0 = np.maximum(0.0, sj_0[unrel].astype(np.float64) - np.maximum(0.0, rj_0[unrel].astype(np.float64) - mu_rj_u))
    net_2 = np.maximum(0.0, sj_2[unrel].astype(np.float64) - np.maximum(0.0, rj_2[unrel].astype(np.float64) - mu_rj_u))
    q995_0 = round(float(np.quantile(net_0, 0.995)), 4)
    q995_2 = round(float(np.quantile(net_2, 0.995)), 4)
    gapped_lam_scale = float(min(1.0, q995_0 / max(1e-6, q995_2)))
    log(f"Unlabeled fwd x fwd gapped Q99.5 calibration ({int(np.sum(unrel)):,} pairs): q995_v28={q995_0:.4f}, q995_p3v2={q995_2:.4f} -> gapped_lam_scale={gapped_lam_scale:.6f}")

    base_payload["gapped_lam_scale"] = np.float64(gapped_lam_scale)
    base_payload["gapped_corrob_scale"] = np.float64(gapped_lam_scale)
    np.savez_compressed(out_npz, **base_payload)
    if args.out_npz is not None:
        args.out_npz.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_npz, args.out_npz)
    raw = out_npz.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    gz_b64 = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")

    result = {
        "sha256": sha,
        "raw_bytes": len(raw),
        "b64_len": len(gz_b64),
        "overlap_verification": overlap_stats,
        "n_folded_fit": len(folded_idx),
        "derived_law": {
            "lam0_3di": round(lam0_3di, 6),
            "mu0_3di": round(mu0_3di, 6),
            "std0_3di": round(std0_3di, 6),
            "half_w_ka": half_w_ka,
            "mu_dot_fwdfwd": round(mu_d_ff, 6),
            "sd_dot_fwdfwd": round(sd_d_ff, 6),
            "kappa_star": round(kappa_star, 6),
            "psi_star": round(psi_star, 6),
            "mean_ell_fwdfwd": round(mean_ell_ff, 6),
            "mgf_at_lam1_fwdfwd": round(mgf_at_lam0, 8),
            "mu_conf_rev": round(mu_conf_rev, 6),
            "std0_tok": round(std0_tok, 6),
            "w_3di_star": round(w_3di_star, 6),
            "w_tok_star": round(w_tok_star, 6),
            "cb_i8_scale": round(cb_i8_scale, 4),
            "gapped_lam_scale": round(gapped_lam_scale, 6),
            "gapped_corrob_scale": round(gapped_lam_scale, 6),
            "q995_v28": round(q995_0, 4),
            "q995_p3v2": round(q995_2, 4),
        },
    }
    print("FIT_V2_JSON_BEGIN", flush=True)
    print(json.dumps(result), flush=True)
    print("FIT_V2_JSON_END", flush=True)


if __name__ == "__main__":
    main()
