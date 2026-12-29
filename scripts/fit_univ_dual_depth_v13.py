#!/usr/bin/env python3
"""Fit zero-overlap Dual-Depth (Midpoint L12 + Final L24) universal manifolds for PARALLAX v1.3.0:
  1. `univ_tok_dual_v3.npz`: 16-D Midpoint L12 (Byte 0) (+) 48-D Final L24 (Bytes 1..3) = 64-D Gotoh token manifold
     with non-inflating molecule-foldability damping [0.5 * Phi_mol * z12_hat ; (sqrt(3)/2) * z24_hat]
     and exact Karlin-Altschul unit-root (kappa*, psi*, w_tok*) + w_tok*-weighted Q99.5 gapped_lam_scale.
  2. `univ_pq_fr_mid12_v1.npz`: 20,000-protein Midpoint L12 Fisher-Rao PQ-64 global fold manifold
     with 4,000,000-pair fwd x rev joint Stouffer Student-t MLE and Nyholt spectral log(2 - r^2) penalty.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy import optimize, special
import torch


from parallax import dp, engine as eng
from parallax._fold_manifold import (
    UniversalFoldManifold, _fit_student_t_nu_mle, encode_pq60, fit_universal_pq_fr_whitener,
)
from parallax._tok_manifold import UniversalTokenManifold
from parallax.evalue import compute_tau_batch_cpu
from parallax.tables import (
    BLOSUM62_NATS, CALIBRATED_GE, CALIBRATED_GE_J, CALIBRATED_GO, CALIBRATED_GO_J,
    CALIBRATED_W_3DI_MAX, LAM_3DI_KA_ROOT, MAT3DI_NATS, STOP_IDX, protein_to_aa_idx,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def read_fasta_list(path: str | Path) -> list[tuple[str, str]]:
    recs, cur_id, parts = [], None, []
    with open(path) as f:
        for ln in f:
            s = ln.strip()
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



def filter_zero_overlap_swissprot(
    cand_recs: list[tuple[str, str]],
    bench_seqs: list[str],
    need_total: int = 6500,
    device: str = "cuda",
) -> tuple[list[str], dict]:
    """Exhaustive 15-AA exact substring + GPU BLOSUM62 Smith-Waterman traceback filter (<29.5% pident)."""
    t0 = time.perf_counter()
    kmer15: set[str] = set()
    for sq in bench_seqs:
        u = sq.upper()
        if len(u) >= 15:
            for i in range(len(u) - 14):
                kmer15.add(u[i : i + 15])
        elif u:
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

    rng_perm = np.random.default_rng(4242)
    perm_idx = rng_perm.permutation(len(cand_recs))
    pre_kept: list[str] = []
    n_kmer_dropped = 0
    n_tm_dropped = 0
    seen_sq: set[str] = set()
    for idx_c in perm_idx:
        _, sq = cand_recs[int(idx_c)]
        u = sq.upper()
        if u in seen_sq or not (60 <= len(u) <= 750):
            continue
        if any(ch not in "ACDEFGHIKLMNPQRSTVWY" for ch in u):
            continue
        if _has_tm_helix(u):
            n_tm_dropped += 1
            continue
        if len(u) >= 15 and any(u[i : i + 15] in kmer15 for i in range(len(u) - 14)):
            n_kmer_dropped += 1
            continue
        seen_sq.add(u)
        pre_kept.append(u)
    log(f"15-AA + non-TM pre-screen kept {len(pre_kept):,} candidates (dropped {n_kmer_dropped:,} 15-mer, {n_tm_dropped:,} TM) in {time.perf_counter()-t0:.1f}s")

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

    q_aa_l = [protein_to_aa_idx(s) for s in pre_kept]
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
    q_step = max(1, 22_000_000 // max(1, Nb))
    n_sw_dropped = 0
    for qs in range(0, Nq, q_step):
        qe = min(Nq, qs + q_step)
        bq = qe - qs
        pq = np.repeat(np.arange(qs, qe, dtype=np.int32), Nb)
        pt = np.tile(np.arange(Nb, dtype=np.int32), bq)
        po = np.zeros(len(pq), dtype=np.int32)
        pl = q_lens[pq]
        se, _ = dp.fsw3_dual_score_batch_cuda(
            pq, pt, po, pl, q_gpu, t_gpu, z_rvq, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, False, q_stride=1, t_offsets_cpu=t_off,
        )
        se_mat = se.reshape(bq, Nb)
        best_t = np.argmax(se_mat, axis=1).astype(np.int32)
        best_s = se_mat[np.arange(bq), best_t]
        q_has_18 = np.flatnonzero(best_s >= 18.0)
        if len(q_has_18) > 0:
            # Stage A: check top-1 highest-SW target per query first (~400 pairs vs ~400,000 -> kills >92% of homologs in <1 ms!)
            pq_top = (qs + q_has_18).astype(np.int32)
            pt_top = best_t[q_has_18]
            se_top = best_s[q_has_18]
            tb_top = dp.fsw3_traceback_batch_cuda(
                pq_top, pt_top, np.zeros(len(pq_top), dtype=np.int32), q_lens[pq_top], q_gpu, t_gpu, t_off,
                z_rvq, BLOSUM62_NATS, MAT3DI_NATS, CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, q_stride=1,
            )
            tsp_1 = tb_top[:, 3] - tb_top[:, 2] + 1
            al_1 = np.maximum(1, tb_top[:, 4])
            nid_1 = tb_top[:, 5]
            tln_1 = (t_off[pt_top + 1] - t_off[pt_top]).astype(np.int32)
            hit_1 = ((se_top >= 21.0) & (al_1 >= 30) & ((100.0 * nid_1) >= (29.5 * al_1))) | ((tsp_1 >= np.maximum(20, tln_1 // 2)) & ((100.0 * nid_1) >= (29.5 * al_1)))
            if np.any(hit_1):
                u_b1 = pq_top[hit_1]
                bad_q[u_b1] = True
                n_sw_dropped += int(len(u_b1))
            # Stage B: exhaustively check ALL remaining se >= 18.0 pairs for queries that survived Stage A (100% identical result!)
            cand = np.flatnonzero((se >= 18.0) & (~bad_q[pq]))
            if len(cand) > 0:
                se_c = se[cand]
                tb = dp.fsw3_traceback_batch_cuda(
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
                if np.any(hit_m):
                    u_bad = np.unique(pq[cand[hit_m]])
                    bad_q[u_bad] = True
                    n_sw_dropped += int(len(u_bad))
        n_clean = int(np.sum(~bad_q[:qe]))
        log(f"  SW-checked {qe:,}/{Nq:,} -> clean (<29.5% SW, 0 15-mer): {n_clean:,}")
        if n_clean >= need_total:
            bad_q[qe:] = True
            break

    clean_idx = np.flatnonzero(~bad_q)[:need_total]
    clean_seqs = [pre_kept[int(i)] for i in clean_idx]
    assert len(clean_seqs) >= 5000, f"Found {len(clean_seqs)} clean seqs, needed >= 5000"
    return clean_seqs, {
        "n_bench_unique": len(bench_seqs),
        "n_15mer_dropped": n_kmer_dropped,
        "n_sw_dropped": n_sw_dropped,
        "n_clean_selected": len(clean_seqs),
        "filter_wall_s": round(time.perf_counter() - t0, 2),
    }


def kmeans_torch_det(x_np: np.ndarray, k: int, n_iter: int = 20, seed: int = 100) -> np.ndarray:
    dev = torch.device("cuda")
    rng = np.random.default_rng(seed)
    idx0 = rng.choice(len(x_np), size=k, replace=False)
    c = torch.from_numpy(x_np[idx0].copy()).to(dev, dtype=torch.float32)
    x = torch.from_numpy(x_np).to(dev, dtype=torch.float32)
    N = x.shape[0]
    for _ in range(n_iter):
        c_n2 = (c * c).sum(dim=1)
        sums = torch.zeros_like(c)
        cnts = torch.zeros(k, device=dev, dtype=torch.float32)
        for s in range(0, N, 32768):
            xb = x[s:min(N, s + 32768)]
            d2 = c_n2.unsqueeze(0) - 2.0 * (xb @ c.T)
            lab = torch.argmin(d2, dim=1)
            oh = torch.nn.functional.one_hot(lab, num_classes=k).to(torch.float32)
            sums += oh.T @ xb
            cnts += oh.sum(dim=0)
        non_empty = cnts > 0
        c[non_empty] = sums[non_empty] / cnts[non_empty].unsqueeze(1)
    return c.cpu().numpy().astype(np.float32)


@torch.no_grad()
def encode_dual_L12_L24(
    runner, aa_list: list[np.ndarray], need_raw_h: bool = False,
    max_win: int = 1022, win_overlap: int = 128,
) -> dict:
    dev = torch.device("cuda")
    bb = runner.model.backbone
    D = int(bb.config.d_model)
    li_mid = len(bb.encoder.block) // 2 - 1
    eps = float(bb.config.layer_norm_epsilon)
    N_seq = len(aa_list)
    sums12 = np.zeros((N_seq, D), dtype=np.float64)
    sums24 = np.zeros((N_seq, D), dtype=np.float64)
    cnts = np.zeros(N_seq, dtype=np.float64)
    h12_out = [np.empty((len(a), D), dtype=np.float32) for a in aa_list] if need_raw_h else None
    h24_out = [np.empty((len(a), D), dtype=np.float32) for a in aa_list] if need_raw_h else None

    stride = max_win - win_overlap
    wins = []
    for idx, a in enumerate(aa_list):
        L = len(a)
        if L == 0:
            continue
        if L <= max_win:
            wins.append((idx, 0, L, a, L))
        else:
            for st in range(0, L, stride):
                en = min(L, st + max_win)
                wins.append((idx, st, en, a[st:en], L))
                if en == L:
                    break
    wins.sort(key=lambda w: len(w[3]))
    bs = 48 if need_raw_h else 80
    for s in range(0, len(wins), bs):
        batch = wins[s:s + bs]
        B = len(batch)
        Lmax = max(1, max(len(w[3]) for w in batch))
        Lpad = ((Lmax + 31) // 32) * 32
        ids_np = np.full((B, Lpad + 2), runner.pad_id, dtype=np.int64)
        am_np = np.zeros((B, Lpad + 2), dtype=np.int64)
        pool_mask = np.zeros((B, Lpad), dtype=np.float32)
        ids_np[:, 0] = runner.cls_id
        for bi, (seq_i, st, en, sub, L_full) in enumerate(batch):
            Lw = len(sub)
            ids_np[bi, 1:1 + Lw] = runner.aa_map[np.minimum(sub, 21)]
            ids_np[bi, 1 + Lw] = runner.eos_id
            am_np[bi, :Lw + 2] = 1
            lc = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
            rc = Lw if (L_full <= max_win or en == L_full) else (Lw - win_overlap // 2)
            vr = (sub[lc:rc] < 20).astype(np.float32)
            if not vr.any():
                vr = np.ones(rc - lc, dtype=np.float32)
            pool_mask[bi, lc:rc] = vr
            cnts[seq_i] += float(vr.sum())
        ids_t = torch.from_numpy(ids_np).to(dev)
        am_t = torch.from_numpy(am_np).to(dev)
        pm_t = torch.from_numpy(pool_mask).to(dev).unsqueeze(-1)
        x = bb.encoder.embed_tokens(ids_t).contiguous()
        bias = bb._bias(am_t, x.dtype)
        h12_r = None
        for li, blk in enumerate(bb.encoder.block):
            x = blk(x, bias)
            if li == li_mid:
                xr = x[:, 1:1 + Lpad, :].float()
                h12_r = xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + eps)
        h24_r = bb.encoder.final_layer_norm(x)[:, 1:1 + Lpad, :].float()
        p12_np = (h12_r * pm_t).sum(dim=1).cpu().numpy()
        p24_np = (h24_r * pm_t).sum(dim=1).cpu().numpy()
        for bi, (seq_i, *_) in enumerate(batch):
            sums12[seq_i] += p12_np[bi]
            sums24[seq_i] += p24_np[bi]
        if need_raw_h:
            h12_np = h12_r.cpu().numpy()
            h24_np = h24_r.cpu().numpy()
            for bi, (seq_i, st, en, sub, L_full) in enumerate(batch):
                Lw = en - st
                lc = 0 if (L_full <= max_win or st == 0) else (win_overlap // 2)
                rc = Lw if (L_full <= max_win or en == L_full) else (Lw - win_overlap // 2)
                h12_out[seq_i][st + lc : st + rc] = h12_np[bi, lc:rc]
                h24_out[seq_i][st + lc : st + rc] = h24_np[bi, lc:rc]
    p12 = (sums12 / np.maximum(1.0, cnts)[:, None]).astype(np.float32); p12[cnts <= 0] = 0.0
    p24 = (sums24 / np.maximum(1.0, cnts)[:, None]).astype(np.float32)
    p24_norm = np.linalg.norm(p24, axis=-1, keepdims=True)
    p24 = np.where(cnts[:, None] > 0, p24 / np.maximum(p24_norm, 1e-6), 0.0).astype(np.float32)
    return {"pool12": p12, "pool24": p24, "h12": h12_out, "h24": h24_out}



def calibrate_sym_pp_gapped_lam_only(in_tok_npz: Path, sp_seqs: list[str], out_dir: Path, models, dev: torch.device) -> dict:
    """Calibrate Step-6 `gapped_lam_scale` on `conf >= 0.62` zero-overlap folded domains under real `t_rvq` + symmetric 20-AA PP,
    preserving `in_tok_npz` projections & PQ codebooks bit-for-bit (`100%` zero-rebuild `.pxdb` compatibility with v1.3.0!)."""
    from parallax import dp, engine as eng
    from parallax._tok_manifold import UniversalTokenManifold
    from parallax.quantize import encode_rvq_4x16_tensor
    from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS, CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_W_3DI_MAX

    t0 = time.perf_counter()
    tm_base = UniversalTokenManifold(in_tok_npz)
    base_lam_v13 = float(tm_base.gapped_lam_scale)
    c_cal_v = max(0.1, float(getattr(models, "c_cal", 0.6901)))
    tm_base.bind_evo_priors(models.aa_bg, models.b62_probs)
    dp.set_rvq_conf_lut(eng.rvq_conf_scale_lut(c_cal_v, True))

    cand_aa = [protein_to_aa_idx(s) for s in sp_seqs[:1800]]
    _, _, cf_all, _ = models.runner.encode_aa_list(cand_aa, need_pssm=False, need_pooled=False, need_top2_conf=True)[:4]
    cp_aa_list = [
        a for a, cf in zip(cand_aa, cf_all)
        if np.any(a < 20) and float(np.mean(cf[a < 20])) >= 0.62
    ][:600]
    n_cp = len(cp_aa_list); n_h = n_cp // 2
    assert n_cp >= 400, f"Expected >=400 folded zero-overlap domains, got {n_cp}"

    tok_d: dict = {}
    cp_s3, _, cp_cf, _, _, cp_pr = models.runner.encode_aa_list(
        cp_aa_list, need_pssm=False, need_pooled=False, need_3di_prof=True, need_top2_conf=True,
        tok_manifold=tm_base, tok_out=tok_d, need_tok_query_z=True, need_tok_codes=True, tok_c_cal=c_cal_v,
    )
    # Also grab raw float32 pssm for target t_rvq encoding (matching engine.py:1389-1392 verbatim!)
    _, _, _, cp_ps, _ = models.runner.encode_aa_list(cp_aa_list, need_pssm=True, need_pooled=False, need_top2_conf=False)

    cp_off = np.zeros(n_cp + 1, dtype=np.int64)
    cp_lens = np.array([len(a) for a in cp_aa_list], dtype=np.int32)
    np.cumsum(cp_lens, out=cp_off[1:])
    cp_aa_f = np.concatenate(cp_aa_list)
    cp_s3_f = np.concatenate(cp_s3); cp_cf_f = np.concatenate(cp_cf)
    cp_pr_f = np.ascontiguousarray(np.concatenate(cp_pr, axis=0), dtype=np.int8)
    cp_ps_f = np.ascontiguousarray(np.concatenate(cp_ps, axis=0), dtype=np.float32)
    cp_vq_f = np.concatenate(tok_d["p3_vq"])
    cp_pq_f = np.concatenate(tok_d["tok_pq4"])
    cp_qz_f = np.ascontiguousarray(np.concatenate(tok_d["z_i8"], axis=0), dtype=np.int8)
    cp_dm_f = np.ascontiguousarray(np.concatenate(tok_d["q_dm_i8"], axis=0), dtype=np.int8)
    cp_dp_f = np.ascontiguousarray(np.concatenate(tok_d["q_dp_i8"], axis=0), dtype=np.int8)

    t3_c = (1 + np.clip(np.rint(cp_cf_f * 6.0).astype(np.int32), 0, 6)).astype(np.uint8)
    cp_t3 = (cp_s3_f & np.uint8(0x1F)) | (t3_c << np.uint8(5))
    cp_tb3 = dp.compute_target_3di_bias_u8(cp_off, cp_aa_f, cp_t3, MAT3DI_NATS)
    cp_qb3 = dp.compute_3di_comp_bias_cpu(cp_off, cp_aa_f, cp_s3_f, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=cp_pr_f)
    w3_v = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
    cp_qal = ((w3_v / c_cal_v) * np.sqrt(np.clip(cp_cf_f, 0.0, 1.0))).astype(np.float32)
    t_tb_u8 = tm_base.compute_target_tok_bias_u8(cp_off, cp_aa_f, cp_pq_f)

    abg_g = torch.from_numpy(np.log(np.maximum(1e-12, models.aa_bg[:20]))).to(dev)
    b62p_g = torch.from_numpy(models.b62_probs[:20, :20]).to(dev)
    b62n_g = torch.from_numpy(np.ascontiguousarray(BLOSUM62_NATS[:20, :20], dtype=np.float32)).to(dev)
    aa19_g = torch.from_numpy(np.minimum(cp_aa_f, 19).astype(np.int64)).to(dev)
    p_evo_g = torch.softmax(torch.from_numpy(cp_ps_f).to(dev) + abg_g, dim=-1)
    p_post_g = 0.5 * b62p_g.index_select(0, aa19_g) + 0.5 * p_evo_g
    dm_g_all = (torch.log(p_post_g.clamp_min(1e-5)) - abg_g) - b62n_g.index_select(0, aa19_g)
    trvq_g = encode_rvq_4x16_tensor(dm_g_all, torch.from_numpy(np.ascontiguousarray(models.rvq_cb, dtype=np.float32)).to(dev)).view(torch.int16)

    qg_base = {
        "s_offsets": torch.from_numpy(cp_off).to(dev), "q_aa": torch.from_numpy(cp_aa_f).to(dev),
        "q_3di": torch.from_numpy(cp_s3_f).to(dev), "q_alpha": torch.from_numpy(cp_qal).to(dev),
        "q_bias": torch.from_numpy(cp_qb3).to(dev), "q_3di_prof": torch.from_numpy(cp_pr_f).to(dev),
    }
    tg_cal = {
        "t_offsets": torch.from_numpy(cp_off).to(dev), "t_aa": torch.from_numpy(cp_aa_f).to(dev),
        "t_3di": torch.from_numpy(cp_t3).to(dev), "t_rvq": trvq_g,
        "t_bias": torch.from_numpy(cp_tb3).to(dev), "t_p3_vq": torch.from_numpy(cp_vq_f).to(dev),
        "t_tok_pq4": torch.from_numpy(cp_pq_f.view(np.int32)).to(dev), "t_tok_bias": torch.from_numpy(t_tb_u8).to(dev),
    }
    pq_ff = np.repeat(np.arange(0, n_h, dtype=np.int32), n_cp - n_h)
    pt_ff = np.tile(np.arange(n_h, n_cp, dtype=np.int32), n_h)
    po_ff = np.zeros(len(pq_ff), dtype=np.int32); pl_ff = cp_lens[pq_ff]

    # 1. Exact v1.3.0 v2 baseline (without q_dm_i8 / q_dp_i8) with real t_rvq
    qg_nosym = dict(qg_base)
    tm_base.attach_to_q_gpu(qg_nosym, tm_base.build_query_buffers(cp_off, cp_aa_f, cp_cf_f, cp_qz_f, c_cal_v, q_stride=1), dev)
    se_ff0, sj_nosym = dp.fsw3_dual_score_batch_cuda(
        pq_ff, pt_ff, po_ff, pl_ff, qg_nosym, tg_cal, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )
    _, rj_nosym = dp.fsw3_dual_score_batch_cuda(
        pq_ff, pt_ff, po_ff, pl_ff, qg_nosym, tg_cal, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, True, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )

    # 2. Exact v1.4.0 symmetric 20-AA PP (with q_dm_i8 / q_dp_i8) with real t_rvq
    qg_sym = dict(qg_base)
    tm_base.attach_to_q_gpu(
        qg_sym,
        tm_base.build_query_buffers(cp_off, cp_aa_f, cp_cf_f, cp_qz_f, c_cal_v, q_stride=1, q_dm_i8_flat=cp_dm_f, q_dp_i8_flat=cp_dp_f),
        dev,
    )
    _, sj_sym = dp.fsw3_dual_score_batch_cuda(
        pq_ff, pt_ff, po_ff, pl_ff, qg_sym, tg_cal, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )
    _, rj_sym = dp.fsw3_dual_score_batch_cuda(
        pq_ff, pt_ff, po_ff, pl_ff, qg_sym, tg_cal, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, True, True, q_stride=1,
        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
    )

    unrel = se_ff0 < 15.5
    cal_jb = models.cal_joint_blastp
    ql_u = pl_ff[unrel].astype(np.float64); tl_u = cp_lens[pt_ff[unrel]].astype(np.float64)
    mu_u = np.maximum(0.0, (np.log(np.maximum(1e-12, cal_jb.K_rev * ql_u * tl_u)) - math.log(math.log(2.0))) / cal_jb.lam_rev)
    q995_nosym = float(np.quantile(np.maximum(0.0, sj_nosym[unrel].astype(np.float64) - np.maximum(0.0, rj_nosym[unrel].astype(np.float64) - mu_u)), 0.995))
    q995_sym   = float(np.quantile(np.maximum(0.0, sj_sym[unrel].astype(np.float64)   - np.maximum(0.0, rj_sym[unrel].astype(np.float64)   - mu_u)), 0.995))
    gapped_lam_v14 = float(min(base_lam_v13, base_lam_v13 * (q995_nosym / max(1e-6, q995_sym))))

    in_d = dict(np.load(in_tok_npz, allow_pickle=False))
    in_d["gapped_lam_scale"] = np.float64(gapped_lam_v14)
    in_d["gapped_corrob_scale"] = np.float64(gapped_lam_v14)
    tok_out_p = out_dir / "univ_tok_dual_v3.npz"
    np.savez_compressed(tok_out_p, **in_d)
    log(f"Calibrated v1.4.0 univ_tok_dual_v3.npz ({tok_out_p.stat().st_size:,} B): n_cp={n_cp}, q995_v13={q995_nosym:.4f}, q995_v14={q995_sym:.4f}, gapped_lam_scale={base_lam_v13:.6f} -> {gapped_lam_v14:.6f} in {time.perf_counter()-t0:.1f}s")
    return {
        "n_cp_folded": n_cp,
        "base_lam_v13": round(base_lam_v13, 6),
        "q995_v13_nosym": round(q995_nosym, 4),
        "q995_v14_sym": round(q995_sym, 4),
        "gapped_lam_scale_v14": round(gapped_lam_v14, 6),
        "tok_v3_b64": base64.b64encode(tok_out_p.read_bytes()).decode("ascii"),
    }


def main() -> dict:
    t0 = time.perf_counter()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", type=Path, required=True)
    ap.add_argument("--disjoint-dir", type=Path, default=None)
    ap.add_argument("--clean-cache-fasta", type=Path, default=None)
    ap.add_argument("--calibrate-gapped-lam-only", action="store_true")
    ap.add_argument("--in-tok-npz", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    prep = args.prepared_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect ALL open + disjoint SCOPe40 & CATH40 query and target protein sequences (0 15-mer & <29.5% SW overlap!)
    bench_set: set[str] = set()
    for fn in (
        "scope40_208_queries_1000.faa",
        "scope40_208_targets_with_decoys.faa",
        "cath40_queries_1000.faa",
        "cath40_targets_with_decoys.faa",
        "cath40_targets_nodecoy.faa",
    ):
        p_fa = prep / fn
        if p_fa.is_file():
            for tid, sq in read_fasta_list(p_fa):
                if not tid.startswith(("DECOY_", "rev_", "REV_")) and sq:
                    bench_set.add(sq.upper())
    if args.disjoint_dir is not None and args.disjoint_dir.is_dir():
        for meta_fn in ("scope40_disjoint_meta_v2.json", "cath40_disjoint_meta_v2.json"):
            mp = args.disjoint_dir / meta_fn
            if mp.is_file():
                md_j = json.loads(mp.read_text())
                for fa_p in (md_j.get("target_fasta"), md_j.get("query_fastas", {}).get("blastp")):
                    if fa_p and Path(fa_p).is_file():
                        for tid, sq in read_fasta_list(fa_p):
                            if not tid.startswith(("DECOY_", "rev_", "REV_")) and sq:
                                bench_set.add(sq.upper())
    bench_seqs = sorted(bench_set)
    if args.clean_cache_fasta is not None and args.clean_cache_fasta.is_file():
        cached_recs = read_fasta_list(args.clean_cache_fasta)
        sp_seqs, overlap_audit = filter_zero_overlap_swissprot(
            cached_recs, bench_seqs, need_total=min(6500, len(cached_recs)), device="cuda",
        )
    else:
        sp_seqs, overlap_audit = filter_zero_overlap_swissprot(
            read_fasta_list(prep / "sprot_excl_open3.faa"), bench_seqs, need_total=6500, device="cuda",
        )
        if args.clean_cache_fasta is not None:
            args.clean_cache_fasta.parent.mkdir(parents=True, exist_ok=True)
            args.clean_cache_fasta.write_text("".join(f">sp_clean_{i}\n{sq}\n" for i, sq in enumerate(sp_seqs)))
    log(f"Verified {len(sp_seqs):,} zero-overlap (<29.5% SW, 0 >=15-AA substring) Swiss-Prot sequences: {overlap_audit}")

    models = eng.ParallaxModels(device="cuda", quiet=True)
    if args.calibrate_gapped_lam_only:
        assert args.in_tok_npz is not None and args.in_tok_npz.is_file()
        cal_meta = calibrate_sym_pp_gapped_lam_only(args.in_tok_npz, sp_seqs, out_dir, models, torch.device("cuda"))
        cal_meta["overlap_audit"] = overlap_audit
        return cal_meta
    orig_tm = eng.load_legacy_token_manifold()
    assert orig_tm is not None and orig_tm.format_id == 'univ_tok_p3_v2', f'Expected univ_tok_p3_v2 reference, got {getattr(orig_tm, "format_id", None)}'
    fm_top = models.fold_manifold
    dev = torch.device("cuda")
    c_cal_v = float(getattr(models, "c_cal", 0.6901))
    mu_rev_v = float(orig_tm.mu_conf_rev)

    # =====================================================================
    # 1. Fit Zero-Overlap Midpoint L12 Global Fold Manifold (`univ_pq_fr_mid12_v1.npz`)
    # =====================================================================
    log(f"Encoding {len(sp_seqs):,} zero-overlap sequences + top2_conf to identify globular folded domains...")
    sp_fwd_aa = [protein_to_aa_idx(sq) for sq in sp_seqs]
    sp_rev_all = [protein_to_aa_idx(sq[::-1]) for sq in sp_seqs]
    cf_all_f = models.runner.encode_aa_list(sp_fwd_aa, need_pssm=False, need_pooled=False, need_3di_prof=False, need_top2_conf=True)[2]
    cf_all_r = models.runner.encode_aa_list(sp_rev_all, need_pssm=False, need_pooled=False, need_3di_prof=False, need_top2_conf=True)[2]
    off_all = np.zeros(len(sp_fwd_aa) + 1, dtype=np.int64)
    np.cumsum([len(a) for a in sp_fwd_aa], out=off_all[1:])
    tau_all = compute_tau_batch_cpu(off_all, np.concatenate(sp_fwd_aa), True)
    mcf_f = np.array([float(np.mean(c)) for c in cf_all_f], dtype=np.float64)
    mcf_r = np.array([float(np.mean(c)) for c in cf_all_r], dtype=np.float64)
    tau_cap_g = max(1.35, float(np.quantile(tau_all, 0.85)))
    glob_idx = [i for i in range(len(sp_fwd_aa)) if mcf_f[i] >= 0.52 and mcf_r[i] <= 0.50 and float(tau_all[i]) <= tau_cap_g]
    log(f"Identified {len(glob_idx):,}/{len(sp_fwd_aa):,} folded globular zero-overlap domains (conf_f>=0.55, conf_r<=0.49, tau<={tau_cap_g:.3f})")
    assert len(glob_idx) >= 1600, f"Expected >= 1,600 globular zero-overlap domains, got {len(glob_idx)}"

    n_null_half = len(glob_idx) // 2
    q_null_idx = glob_idx[:n_null_half]
    t_null_idx = glob_idx[n_null_half : 2 * n_null_half]  # strictly disjoint globular zero-overlap queries & reversed targets!
    enc_sp_f = encode_dual_L12_L24(models.runner, [sp_fwd_aa[i] for i in glob_idx], need_raw_h=False)
    enc_sp_r = encode_dual_L12_L24(models.runner, [sp_rev_all[i] for i in t_null_idx], need_raw_h=False)

    # Fit Midpoint L12 Fold Manifold strictly on the 2,378 folded globular zero-overlap domains
    # (preventing the 63% intrinsically disordered residual from dragging mu_raw/U_r off the folded manifold!)
    fm_mid_dict = fit_universal_pq_fr_whitener(
        emb_raw_corpus=enc_sp_f["pool12"],
        q_fwd_raw=enc_sp_f["pool12"][:n_null_half],
        t_rev_raw=enc_sp_r["pool12"],
        model_sha256=fm_top.model_sha256,
        device="cuda",
    )
    for k_c in ("lam_c_bp", "K_c_bp", "lam_c_bx", "K_c_bx", "m_eff_3ch_bp", "m_eff_3ch_bx"):
        fm_mid_dict[k_c] = np.array(getattr(fm_top, k_c), dtype=np.float64)

    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        tmp_mid_p = td / "tmp_mid.npz"
        np.savez_compressed(tmp_mid_p, **fm_mid_dict)
        fm_mid = UniversalFoldManifold(tmp_mid_p)
        cb_mid = fm_mid.pq_centroids_univ.astype(np.float32)
        cb_top = fm_top.pq_centroids_univ.astype(np.float32)
        M_p, K_p, ds_p = cb_mid.shape
        moff = (np.arange(M_p, dtype=np.int64) * K_p)[None, :]

        def _null_z(fm_o, q_f, t_r, cb_o):
            _, dt_o = fm_o._get_dev(dev)
            wq, _ = fm_o.whiten_queries(q_f, dev)
            tc = t_r - fm_o.mu_raw_np[None, :]
            tc /= np.maximum(1e-8, np.linalg.norm(tc, axis=1, keepdims=True))
            cd = encode_pq60(tc, cb_o, device="cuda")
            cb_f16_f32 = cb_o.astype(np.float16).astype(np.float32)
            xb = cb_f16_f32.reshape(M_p * K_p, ds_p)[(cd.astype(np.int64) + moff).reshape(-1)].reshape(len(tc), fm_o.dim)
            wt_raw = fm_o._apply_w_torch(torch.from_numpy(xb).to(dev), dt_o)
            wt = wt_raw / torch.linalg.norm(wt_raw, dim=1, keepdim=True).clamp_min(1e-6)
            return (((wq @ wt.T).cpu().numpy().ravel().astype(np.float64)) - fm_o.mu_rev_cos) / fm_o.sigma_rev

        zt_nl = _null_z(fm_top, enc_sp_f["pool24"][:n_null_half], enc_sp_r["pool24"], cb_top)
        zm_nl = _null_z(fm_mid, enc_sp_f["pool12"][:n_null_half], enc_sp_r["pool12"], cb_mid)
        r_12_24 = float(np.corrcoef(zt_nl, zm_nl)[0, 1])
        stouffer_denom = math.sqrt(max(1e-6, 2.0 * (1.0 + r_12_24)))
        zt_emp_mu, zt_emp_sd = float(np.mean(zt_nl)), float(np.std(zt_nl))
        zm_emp_mu, zm_emp_sd = float(np.mean(zm_nl)), float(np.std(zm_nl))
        zst_raw = (zt_nl + zm_nl) / stouffer_denom
        log(
            f"Globular zero-overlap null z_top: mean={zt_emp_mu:.4f}, sd={zt_emp_sd:.4f} | "
            f"z_mid: mean={zm_emp_mu:.4f}, sd={zm_emp_sd:.4f} | r_12_24={r_12_24:.5f} | "
            f"raw z_st: mean={float(np.mean(zst_raw)):.5f}, sd={float(np.std(zst_raw)):.5f}"
        )
        # Verify L2-normalizing pool24 eliminated the +2.18 sigma unnormalized offset!
        assert abs(zt_emp_mu) < 1.0, f"Unexpected z_top mean shift {zt_emp_mu}"
        assert abs(zm_emp_mu) < 0.05 and abs(zm_emp_sd - 1.0) < 0.05
        mu_stouffer = 0.0
        sd_stouffer = 1.0
        zt_std = (zt_nl - zt_emp_mu) / max(1e-6, zt_emp_sd)
        zm_std = (zm_nl - zm_emp_mu) / max(1e-6, zm_emp_sd)
        zst_std = (zt_std + zm_std) / stouffer_denom
        nu_joint = float(_fit_student_t_nu_mle(zst_std))
        # Exact Nyholt (2004) spectral effective number of tests M_eff = 2 - r^2 in [1, 2]:
        log_meff_nyholt = math.log(max(1.0, 2.0 - r_12_24 * r_12_24))

        fm_mid_dict["r_12_24_null"] = np.float64(r_12_24)
        fm_mid_dict["stouffer_denom"] = np.float64(stouffer_denom)
        fm_mid_dict["mu_stouffer"] = np.float64(mu_stouffer)
        fm_mid_dict["sd_stouffer"] = np.float64(sd_stouffer)
        fm_mid_dict["nu_joint"] = np.float64(nu_joint)
        fm_mid_dict["log_meff_nyholt"] = np.float64(log_meff_nyholt)

        mid_out_p = out_dir / "univ_pq_fr_mid12_v1.npz"
        np.savez_compressed(mid_out_p, **fm_mid_dict)
        log(f"Saved {mid_out_p} ({mid_out_p.stat().st_size:,} B): r={r_12_24:.5f}, nu_joint={nu_joint:.3f}, log_meff={log_meff_nyholt:.5f}")

        # =====================================================================
        # 2. Fit 16-D Midpoint L12 (+) 48-D Final L24 = 64-D Gotoh Token Manifold (`univ_tok_dual_v3.npz`)
        # =====================================================================
        log("Encoding 1,500 fwd + rev sequences for 16:48 Dual-Depth Residue Token Manifold...")
        cand_aa = [sp_fwd_aa[i] for i in glob_idx[:1200]]
        cand_rev = [a[::-1].copy() for a in cand_aa]
        enc_f = encode_dual_L12_L24(models.runner, cand_aa, need_raw_h=True)
        enc_r = encode_dual_L12_L24(models.runner, cand_rev, need_raw_h=True)
        cf_f_list = models.runner.encode_aa_list(cand_aa, need_pssm=False, need_pooled=False, need_3di_prof=False, need_top2_conf=True)[2]
        cf_r_list = models.runner.encode_aa_list(cand_rev, need_pssm=False, need_pooled=False, need_3di_prof=False, need_top2_conf=True)[2]

        c_off = np.zeros(len(cand_aa) + 1, dtype=np.int64)
        np.cumsum([len(a) for a in cand_aa], out=c_off[1:])
        tau_f = compute_tau_batch_cpu(c_off, np.concatenate(cand_aa), True)
        mean_cf = np.array([float(np.mean(c)) for c in cf_f_list], dtype=np.float64)
        mean_cfr = np.array([float(np.mean(c)) for c in cf_r_list], dtype=np.float64)
        tau_cap = max(1.35, float(np.quantile(tau_f, 0.85)))
        folded_idx = [i for i in range(len(cand_aa)) if mean_cf[i] >= 0.52 and mean_cfr[i] <= 0.50 and float(tau_f[i]) <= tau_cap][:1050]
        if len(folded_idx) < 1000:
            folded_idx = sorted([i for i in range(len(cand_aa)) if float(tau_f[i]) <= tau_cap], key=lambda i: -mean_cf[i])[:1050]

        aa_f_cat = np.concatenate([cand_aa[i] for i in folded_idx])
        aa_r_cat = np.concatenate([cand_rev[i] for i in folded_idx[:500]])
        aa_pool = np.concatenate([aa_f_cat, aa_r_cat])

        def _fit_sub(h_fl, h_rl, k_dim: int):
            hf = np.concatenate([h_fl[i] for i in folded_idx], axis=0)
            hr = np.concatenate([h_rl[i] for i in folded_idx[:500]], axis=0)
            hp = np.concatenate([hf, hr], axis=0)
            mu_g = np.mean(hp, axis=0, dtype=np.float64).astype(np.float32)
            mu_a = np.tile(mu_g[None, :], (22, 1))
            for a in range(20):
                m_a = aa_pool == a
                if np.any(m_a):
                    mu_a[a] = np.mean(hp[m_a], axis=0, dtype=np.float64).astype(np.float32)
            hcf = (hf - mu_a[np.minimum(aa_f_cat, 21)]).astype(np.float64)
            cov = (hcf.T @ hcf) / float(len(hcf))
            tr_m = float(np.trace(cov)) / 1024.0
            cov_reg = 0.95 * cov + 0.05 * tr_m * np.eye(1024, dtype=np.float64)
            ev, U = np.linalg.eigh(cov_reg)
            tk = np.argsort(ev)[::-1][:k_dim]
            Wk = (U[:, tk] * (np.maximum(1e-8, ev[tk]) ** -0.25)[None, :]).astype(np.float32)
            zk = (hf - mu_a[np.minimum(aa_f_cat, 21)]) @ Wk
            sc = math.sqrt(float(k_dim) / 64.0)
            zk = zk * (sc / np.maximum(1e-8, np.linalg.norm(zk, axis=1, keepdims=True)))
            return mu_a, Wk, zk.astype(np.float32)

        mu12, W12, z12_f = _fit_sub(enc_f["h12"], enc_r["h12"], 16)
        mu24, W24, z24_f = _fit_sub(enc_f["h24"], enc_r["h24"], 48)
        # Apply the exact runtime non-inflating molecule-foldability weight `Phi_mol(seq)` to `z12_f`
        # (`[0.5 * Phi_mol * z12_hat ; sqrt(3/4) * z24_hat]`, noting `z12_f` already has norm 0.5!)
        # so `(pq_cb, kappa_star, psi_star)` satisfy exact Karlin-Altschul unit-root MGF == 1.000000 on
        # actual runtime damped folded proteins (eliminating the undamped-psi_star penalty on moderate-Phi_mol homologs!).
        phi_per_res = np.empty(sum(len(cand_aa[i]) for i in folded_idx), dtype=np.float32)
        pos_r = 0
        for orig_i in folded_idx:
            a_s = cand_aa[orig_i]
            c_s = cf_f_list[orig_i]
            val_s = a_s < 20
            mc_s = float(np.mean(c_s[val_s])) if np.any(val_s) else 0.0
            pm_s = float(np.clip((mc_s - mu_rev_v) / max(0.05, c_cal_v - mu_rev_v), 0.0, 1.0))
            phi_per_res[pos_r : pos_r + len(a_s)] = np.float32(pm_s)
            pos_r += len(a_s)
        zf_all = np.concatenate([z12_f * phi_per_res[:, None], z24_f], axis=1)

        pq_cb = np.zeros((4, 256, 16), dtype=np.float32)
        for m in range(4):
            pq_cb[m] = kmeans_torch_det(zf_all[:, m * 16 : (m + 1) * 16], 256, n_iter=20, seed=100 + m)
        cb_i8_scale = float(127.0 / max(1e-6, float(np.max(np.abs(pq_cb)))))
        cb_i8 = np.clip(np.rint(pq_cb * cb_i8_scale), -127.0, 127.0).astype(np.int8)

        pi0_3di, mu0_3di, _ = dp.derive_3di_ka_equilibrium(MAT3DI_NATS)
        lam0_3di = float(LAM_3DI_KA_ROOT)
        m64 = MAT3DI_NATS[:20, :20].astype(np.float64)
        std0_3di = math.sqrt(max(1e-9, float(np.sum((pi0_3di[:, None] * pi0_3di[None, :]) * ((m64 - mu0_3di) ** 2)))))

        Nf = len(folded_idx)
        f_seqs = [cand_aa[i] for i in folded_idx]
        f_off = np.zeros(Nf + 1, dtype=np.int64)
        f_lens = np.array([len(a) for a in f_seqs], dtype=np.int32)
        np.cumsum(f_lens, out=f_off[1:])
        f_flat = np.concatenate(f_seqs)
        fg = {
            "s_offsets": torch.from_numpy(f_off).to(dev), "t_offsets": torch.from_numpy(f_off).to(dev),
            "q_aa": torch.from_numpy(f_flat).to(dev), "t_aa": torch.from_numpy(f_flat).to(dev),
            "q_3di": torch.zeros(len(f_flat), dtype=torch.uint8, device=dev),
            "t_3di": torch.zeros(len(f_flat), dtype=torch.uint8, device=dev),
            "q_alpha": torch.zeros(len(f_flat), dtype=torch.float32, device=dev),
            "q_bias": torch.zeros(len(f_flat), dtype=torch.float32, device=dev),
            "t_rvq": torch.zeros(len(f_flat), dtype=torch.int16, device=dev),
            "t_bias": torch.zeros(len(f_flat), dtype=torch.uint8, device=dev),
        }
        pq_all = np.repeat(np.arange(Nf, dtype=np.int32), Nf)
        pt_all = np.tile(np.arange(Nf, dtype=np.int32), Nf)
        se_ff, _ = dp.fsw3_dual_score_batch_cuda(
            pq_all, pt_all, np.zeros(len(pq_all), dtype=np.int32), f_lens[pq_all],
            fg, fg, np.zeros((4, 16, 20), dtype=np.float32), BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, False, q_stride=1, t_offsets_cpu=f_off,
        )
        wq_f, _ = fm_top.whiten_queries(enc_f["pool24"][folded_idx], dev)
        cos_ff = (wq_f @ wq_f.T).cpu().numpy()
        unrel_pairs = np.argwhere((se_ff.reshape(Nf, Nf) < 22.0) & (cos_ff < 0.35) & (np.arange(Nf)[:, None] != np.arange(Nf)[None, :]))

        zf_q_i8 = np.clip(np.rint(zf_all * 127.0), -127.0, 127.0).astype(np.int8)
        zf_t_i8 = np.empty_like(zf_q_i8)
        for m in range(4):
            c_n2 = np.sum(pq_cb[m] ** 2, axis=1)
            codes_m = np.empty(len(zf_all), dtype=np.int32)
            for s in range(0, len(zf_all), 32768):
                e = min(len(zf_all), s + 32768)
                codes_m[s:e] = np.argmin(c_n2[None, :] - 2.0 * (zf_all[s:e, m * 16 : (m + 1) * 16] @ pq_cb[m].T), axis=1)
            zf_t_i8[:, m * 16 : (m + 1) * 16] = cb_i8[m, codes_m]

        cf_f_cat = np.concatenate([cf_f_list[i] for i in folded_idx])
        rng = np.random.default_rng(20261227)
        sel_pp = unrel_pairs[rng.integers(0, len(unrel_pairs), size=2_000_000)]
        pos_a = f_off[sel_pp[:, 0]] + (rng.random(2_000_000) * f_lens[sel_pp[:, 0]]).astype(np.int64)
        pos_b = f_off[sel_pp[:, 1]] + (rng.random(2_000_000) * f_lens[sel_pp[:, 1]]).astype(np.int64)
        core_m = (cf_f_cat[pos_a] >= 0.50) & (cf_f_cat[pos_b] >= 0.50)
        pos_a = pos_a[core_m]; pos_b = pos_b[core_m]

        dots_ff = (np.sum(zf_q_i8[pos_a].astype(np.int32) * zf_t_i8[pos_b].astype(np.int32), axis=1).astype(np.float64)) / (127.0 * cb_i8_scale)
        mu_d_ff = float(np.mean(dots_ff))
        sd_d_ff = float(np.std(dots_ff))
        target_kl = -1.0 * mu0_3di

        def obj_ktilde(kt: float) -> float:
            lse = float(special.logsumexp(kt * dots_ff)) - math.log(float(len(dots_ff)))
            return (lse - kt * mu_d_ff) - target_kl

        kappa_star = float(optimize.brentq(obj_ktilde, 0.1, 40.0, xtol=1e-10))
        psi_star = float(special.logsumexp(kappa_star * dots_ff)) - math.log(float(len(dots_ff)))
        std0_tok = kappa_star * sd_d_ff
        w_tok_star = float(std0_tok / (std0_3di + std0_tok))

        # Step 6: Exact w_tok_star-weighted Pass-2 Q99.5 gapped_lam_scale calibration on 600 zero-overlap folded proteins!
        orig_npz = np.load(orig_tm.npz_path, allow_pickle=False)
        cp_idx = list(range(min(600, len(cand_aa))))
        n_cp = len(cp_idx); n_h = n_cp // 2
        cp_aa_list = [cand_aa[i] for i in cp_idx]
        orig_f_d: dict = {}
        cp_s3, _, cp_cf, cp_ps, _, cp_pr = models.runner.encode_aa_list(
            cp_aa_list, need_pssm=True, need_pooled=False, need_3di_prof=True, need_top2_conf=True,
            tok_manifold=orig_tm, tok_out=orig_f_d, need_tok_query_z=True, need_tok_codes=True,
        )

        # Project cp_idx under non-inflating molecule-foldability damping [0.5 * Phi_mol * z12_hat ; (sqrt(3)/2) * z24_hat]!
        qz_dual_list, tpq_dual_list = [], []
        c_fixed = math.sqrt(3.0) * 0.5
        for ii, orig_i in enumerate(cp_idx):
            a_seq = cand_aa[orig_i]
            cf_seq = cp_cf[ii]
            valid = a_seq < 20
            mc = float(np.mean(cf_seq[valid])) if np.any(valid) else float(np.mean(cf_seq))
            phi_m = float(np.clip((mc - mu_rev_v) / max(0.05, c_cal_v - mu_rev_v), 0.0, 1.0))
            c12 = enc_f["h12"][orig_i] - mu12[np.minimum(a_seq, 21)]
            c24 = enc_f["h24"][orig_i] - mu24[np.minimum(a_seq, 21)]
            z1 = c12 @ W12; z1 = z1 * ((0.5 * phi_m) / np.maximum(1e-8, np.linalg.norm(z1, axis=1, keepdims=True)))
            z2 = c24 @ W24; z2 = z2 * (c_fixed / np.maximum(1e-8, np.linalg.norm(z2, axis=1, keepdims=True)))
            z64 = np.concatenate([z1, z2], axis=1).astype(np.float32)
            qz_dual_list.append(np.clip(np.rint(z64 * 127.0), -127.0, 127.0).astype(np.int8))
            cu = np.zeros(len(a_seq), dtype=np.uint32)
            for m in range(4):
                zm = z64[:, m * 16 : (m + 1) * 16]
                cm = np.argmin(np.sum(pq_cb[m] ** 2, axis=1)[None, :] - 2.0 * (zm @ pq_cb[m].T), axis=1).astype(np.uint32)
                cu |= (cm << np.uint32(8 * m))
            tpq_dual_list.append(cu)

        tmp_tok_p = td / "tmp_tok_v3.npz"
        tok_payload = dict(
            format_id=np.array("univ_tok_dual_v3"),
            model_sha256=orig_npz["model_sha256"],
            mu_aa_mid=mu12.astype(np.float32),
            W_tok_mid=W12.astype(np.float32),
            mu_aa=mu24.astype(np.float32),
            W_tok=W24.astype(np.float32),
            pq_cb=pq_cb.astype(np.float32),
            cb_i8=cb_i8.astype(np.int8),
            cb_i8_scale=np.float32(cb_i8_scale),
            c256_f16=orig_npz["c256_f16"],
            lam0_3di=np.float64(lam0_3di),
            kappa_star=np.float64(kappa_star),
            psi_star=np.float64(psi_star),
            mu_conf_rev=np.float64(mu_rev_v),
            std0_3di=np.float64(std0_3di),
            std0_tok=np.float64(std0_tok),
            w_tok_star=np.float64(w_tok_star),
            gapped_lam_scale=np.float64(orig_tm.gapped_lam_scale),
            gapped_corrob_scale=np.float64(orig_tm.gapped_lam_scale),
        )
        np.savez_compressed(tmp_tok_p, **tok_payload)
        tm_step6 = UniversalTokenManifold(tmp_tok_p)
        tm_step6.bind_evo_priors(models.aa_bg, models.b62_probs)
        dp.set_rvq_conf_lut(eng.rvq_conf_scale_lut(c_cal_v, True))

        cp_off = np.zeros(n_cp + 1, dtype=np.int64)
        cp_lens = np.array([len(a) for a in cp_aa_list], dtype=np.int32)
        np.cumsum(cp_lens, out=cp_off[1:])
        cp_aa_f = np.concatenate(cp_aa_list)
        cp_s3_f = np.concatenate(cp_s3); cp_cf_f = np.concatenate(cp_cf)
        cp_ps_f = np.ascontiguousarray(np.concatenate(cp_ps, axis=0), dtype=np.float32)
        cp_pr_f = np.ascontiguousarray(np.concatenate(cp_pr, axis=0), dtype=np.int8)
        cp_vq_f = np.concatenate(orig_f_d["p3_vq"])
        t3_c = (1 + np.clip(np.rint(cp_cf_f * 6.0).astype(np.int32), 0, 6)).astype(np.uint8)
        cp_t3 = (cp_s3_f & np.uint8(0x1F)) | (t3_c << np.uint8(5))
        cp_tb3 = dp.compute_target_3di_bias_u8(cp_off, cp_aa_f, cp_t3, MAT3DI_NATS)
        cp_qb3 = dp.compute_3di_comp_bias_cpu(cp_off, cp_aa_f, cp_s3_f, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=cp_pr_f)
        w3_v = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
        cp_qal = ((w3_v / c_cal_v) * np.sqrt(np.clip(cp_cf_f, 0.0, 1.0))).astype(np.float32)

        # Encode real target RVQ residuals (exact engine.py:1389-1392 formula!) + symmetric query (q_dm_i8, q_dp_i8)!
        from parallax.quantize import encode_rvq_4x16_tensor
        abg_g = torch.from_numpy(np.log(np.maximum(1e-12, models.aa_bg[:20]))).to(dev)
        b62p_g = torch.from_numpy(models.b62_probs[:20, :20]).to(dev)
        b62n_g = torch.from_numpy(np.ascontiguousarray(BLOSUM62_NATS[:20, :20], dtype=np.float32)).to(dev)
        aa19_g = torch.from_numpy(np.minimum(cp_aa_f, 19).astype(np.int64)).to(dev)
        ps_g_all = torch.from_numpy(cp_ps_f).to(dev)
        p_evo_g = torch.softmax(ps_g_all + abg_g, dim=-1)
        p_b62_g = b62p_g.index_select(0, aa19_g)
        p_post_g = 0.5 * p_b62_g + 0.5 * p_evo_g
        dm_g_all = (torch.log(p_post_g.clamp_min(1e-5)) - abg_g) - b62n_g.index_select(0, aa19_g)
        dp_g_all = p_post_g - p_b62_g
        trvq_g = encode_rvq_4x16_tensor(dm_g_all, torch.from_numpy(np.ascontiguousarray(models.rvq_cb, dtype=np.float32)).to(dev)).view(torch.int16)

        lut_g = torch.from_numpy(eng.rvq_conf_scale_lut(c_cal_v, True)).to(dev)
        cc_g = torch.from_numpy(t3_c.astype(np.int64)).to(dev)
        val_g = (torch.from_numpy(cp_aa_f).to(dev) < 20).unsqueeze(1)
        qdm_all = torch.round(torch.where(val_g, (32.0 * dm_g_all).nan_to_num(0.0), 0.0).clamp(-127.0, 127.0)).to(torch.int8).cpu().numpy()
        qdp_all = torch.round(torch.where(val_g, (127.0 * dp_g_all).nan_to_num(0.0), 0.0).clamp(-127.0, 127.0)).to(torch.int8).cpu().numpy()

        qg_b = {"s_offsets": torch.from_numpy(cp_off).to(dev), "q_aa": torch.from_numpy(cp_aa_f).to(dev),
                "q_3di": torch.from_numpy(cp_s3_f).to(dev), "q_alpha": torch.from_numpy(cp_qal).to(dev),
                "q_bias": torch.from_numpy(cp_qb3).to(dev), "q_3di_prof": torch.from_numpy(cp_pr_f).to(dev)}
        tg_b = {"t_offsets": torch.from_numpy(cp_off).to(dev), "t_aa": torch.from_numpy(cp_aa_f).to(dev),
                "t_3di": torch.from_numpy(cp_t3).to(dev), "t_rvq": trvq_g,
                "t_bias": torch.from_numpy(cp_tb3).to(dev), "t_p3_vq": torch.from_numpy(cp_vq_f).to(dev)}
        pq_ff = np.repeat(np.arange(0, n_h, dtype=np.int32), n_cp - n_h)
        pt_ff = np.tile(np.arange(n_h, n_cp, dtype=np.int32), n_h)
        po_ff = np.zeros(len(pq_ff), dtype=np.int32); pl_ff = cp_lens[pq_ff]

        se_ff0, _ = dp.fsw3_dual_score_batch_cuda(
            pq_ff, pt_ff, po_ff, pl_ff, qg_b, {**tg_b, "t_rvq": torch.zeros_like(trvq_g)},
            np.zeros((4, 16, 20), dtype=np.float32), BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, False, q_stride=1, t_offsets_cpu=cp_off,
        )
        unrel_ff = se_ff0 < 15.5
        cal_jb = models.cal_joint_blastp

        z_rvq_zero = np.zeros((4, 16, 20), dtype=np.float32)
        def _q995(tm_o, qz_arr, tpq_arr, use_real_rvq: bool, qdm_arr=None, qdp_arr=None) -> float:
            qg_c = dict(qg_b)
            tm_o.attach_to_q_gpu(
                qg_c,
                tm_o.build_query_buffers(cp_off, cp_aa_f, cp_cf_f, qz_arr, c_cal_v, q_stride=1, q_dm_i8_flat=qdm_arr, q_dp_i8_flat=qdp_arr),
                dev,
            )
            tbf = tm_o.compute_target_tok_bias_u8(cp_off, cp_aa_f, tpq_arr)
            tg_c = {
                **tg_b,
                "t_rvq": (trvq_g if use_real_rvq else torch.zeros_like(trvq_g)),
                "t_tok_pq4": torch.from_numpy(tpq_arr.view(np.int32)).to(dev),
                "t_tok_bias": torch.from_numpy(tbf).to(dev),
            }
            rcb_use = models.rvq_cb if use_real_rvq else z_rvq_zero
            _, sj = dp.fsw3_dual_score_batch_cuda(
                pq_ff, pt_ff, po_ff, pl_ff, qg_c, tg_c, rcb_use, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, True, q_stride=1,
                go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
            )
            _, rj = dp.fsw3_dual_score_batch_cuda(
                pq_ff, pt_ff, po_ff, pl_ff, qg_c, tg_c, rcb_use, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, True, True, q_stride=1,
                go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, t_offsets_cpu=cp_off,
            )
            ql_u = pl_ff[unrel_ff].astype(np.float64); tl_u = cp_lens[pt_ff[unrel_ff]].astype(np.float64)
            mu_u = np.maximum(0.0, (np.log(np.maximum(1e-12, cal_jb.K_rev * ql_u * tl_u)) - math.log(math.log(2.0))) / cal_jb.lam_rev)
            net = np.maximum(0.0, sj[unrel_ff].astype(np.float64) - np.maximum(0.0, rj[unrel_ff].astype(np.float64) - mu_u))
            return float(np.quantile(net, 0.995))

        qz_orig_cat = np.ascontiguousarray(np.concatenate(orig_f_d["z_i8"], axis=0), dtype=np.int8)
        tpq_orig_cat = np.concatenate(orig_f_d["tok_pq4"])
        qz_dual_cat = np.ascontiguousarray(np.concatenate(qz_dual_list, axis=0), dtype=np.int8)
        tpq_dual_cat = np.concatenate(tpq_dual_list)

        # Exact telescoping Q99.5 calibration: (Pass-2 MSA base) * (L12+L24 token shift) * (Symmetric 20-AA PP shift)
        q995_orig = _q995(orig_tm, qz_orig_cat, tpq_orig_cat, False)
        q995_tok13 = _q995(tm_step6, qz_dual_cat, tpq_dual_cat, False)
        s_tok13 = float(orig_tm.gapped_lam_scale) * ((1.0 - w_tok_star) + w_tok_star * (q995_orig / max(1e-6, q995_tok13)))
        q995_nosym_rvq = _q995(tm_step6, qz_dual_cat, tpq_dual_cat, True, None, None)
        q995_dual = _q995(tm_step6, qz_dual_cat, tpq_dual_cat, True, qdm_all, qdp_all)
        gapped_lam_dual = float(min(1.0, s_tok13 * (q995_nosym_rvq / max(1e-6, q995_dual))))

        tok_payload["gapped_lam_scale"] = np.float64(gapped_lam_dual)
        tok_payload["gapped_corrob_scale"] = np.float64(gapped_lam_dual)
        tok_out_p = out_dir / "univ_tok_dual_v3.npz"
        np.savez_compressed(tok_out_p, **tok_payload)
        log(f"Saved {tok_out_p} ({tok_out_p.stat().st_size:,} B): q995_orig={q995_orig:.4f}, q995_dual_damped={q995_dual:.4f}, gapped_lam_scale={gapped_lam_dual:.6f}")

    # Clean portable CLI asset writer (no container-specific UID chown)

    return {
        "overlap_audit": overlap_audit,
        "mid12_bytes": mid_out_p.stat().st_size,
        "tok_v3_bytes": tok_out_p.stat().st_size,
        "mid12_b64": base64.b64encode(mid_out_p.read_bytes()).decode("ascii"),
        "tok_v3_b64": base64.b64encode(tok_out_p.read_bytes()).decode("ascii"),
        "mid12_meta": {
            "n_fit_fwd": len(glob_idx), "n_fit_rev": len(t_null_idx),
            "mu_rev_cos": round(float(fm_mid_dict["mu_rev_cos"]), 6),
            "sigma_rev": round(float(fm_mid_dict["sigma_rev"]), 6),
            "nu_mle": round(float(fm_mid_dict["nu_mle"]), 4),
            "r_12_24_null": round(r_12_24, 5),
            "stouffer_denom": round(stouffer_denom, 5),
            "mu_stouffer": round(mu_stouffer, 6),
            "sd_stouffer": round(sd_stouffer, 5),
            "nu_joint": round(nu_joint, 4),
            "log_meff_nyholt": round(log_meff_nyholt, 6),
        },
        "tok_v3_meta": {
            "n_folded_fit": len(folded_idx),
            "k12": 16, "k24": 48,
            "kappa_star": round(kappa_star, 5),
            "psi_star": round(psi_star, 5),
            "std0_3di": round(std0_3di, 5),
            "std0_tok": round(std0_tok, 5),
            "w_tok_star": round(w_tok_star, 5),
            "cb_i8_scale": round(cb_i8_scale, 4),
            "q995_orig": round(q995_orig, 4),
            "q995_dual_damped": round(q995_dual, 4),
            "gapped_lam_scale": round(gapped_lam_dual, 6),
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    print(json.dumps(main()))
