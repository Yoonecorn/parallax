"""PARALLAX v0.8 Additional Alignment Modes: blastp, tblastn, and tblastx.

- `blastp` (protein -> protein): native stride-1 protein DP, traceback, and prefilter (3x fewer
  DP/TB cells than stride-3 padding!), dedicated protein-mode EVD calibration `(cal_evo_blastp,
  cal_joint_blastp)`, streaming query chunks, block-sharded mmap DBs, and exact fp32 rescore.
- `tblastn` (protein -> DNA/RNA): multi-copy non-overlapping HSP retention, optional persistent
  `subject_db` index (no per-call temp rebuilds!), NCBI genetic codes, and exact Altschul-Gish
  search-space area (no linear rescale or 1e6 inner cap).
- `tblastx` (DNA/RNA -> DNA/RNA): symmetric bidirectional frameshift & stop-codon bridging across
  both strands with genetic-code support, persistent subject index option, and exact E-values.
"""

from __future__ import annotations
from ._device import backend, driver, fetch as to_host, send as to_device
import json
import math
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

from . import _stream, _compact
import numpy as np

from ._execution import selected_arrays
from ._topk import BlockTopK
from .tables import (
    rvq_conf_scale_lut,
    AA_ALPHABET, AA_BG_PROBS, BLOSUM62_NATS, MAT3DI_NATS,
    CALIBRATED_W_3DI_MAX, CALIBRATED_GO, CALIBRATED_GE, CALIBRATED_GO_J, CALIBRATED_GE_J, CALIBRATED_STOP_PEN,
    STOP_IDX, protein_to_aa_idx,
)
from .prefilter import choose_block_seed_params, prefilter_unified_fast
from .dp import (
    derive_3di_ka_equilibrium, fsw3_dual_score_batch_cpu, fsw3_dual_score_batch_cuda,
    fsw3_traceback_batch_fast, fsw3_traceback_batch_cuda, _CUDA_LIB,
)
from ._fold_manifold import build_blastp_subwindow_spans, harmonic_upper_bound, merge_corroborated_channel
from .evalue import (
    EValueCalibrator,
    edge_corrected_area, pair_edge_corrected_area, TranslatedSubjectSpace,
    compute_evo_prescreen_lam_need, prescreen_evo_mgf_survivors, set_mgf_rvq_conf_lut, solve_yu_altschul_batch_fast, solve_joint_product_mgf_ya_fast, solve_yu_altschul_batch_cuda, solve_joint_product_mgf_ya_cuda, _mgf_root_20x20_exact,
    clamped_exp_evalue,
)
from ._host_arrays import (
    target_names,
    dna_to_2strand_codons, compute_3di_comp_bias_cpu, compute_tau_batch_cpu,
    compute_pair_areas_batch_numba, score_survivors_batch_numba,
)
from .engine import (
    tok_manifold_for_index,
    _apply_multiblock_adaptive_extension, _bind_dp_confidence, _sparse_ext_cap,
    ParallaxIndex,
    _block_prefilter, _get_ban_masks, ParallaxModels, ParallaxBlock, index, search,
    iter_sequence_chunks as iter_sequence_chunks, _sequence_chunks, read_sequences, _open_text_out,
    parse_outfmt, format_hit_line, _block_fingerprint,
    SPARSE_TOP_K, MIN_UNGAPPED_SCORE, DEFAULT_CHUNK_NT,
)


def _assemble_protein_blocks(parts, names, n_queries, maximum):
    """Consume private hit columns in block order, never three full tables."""
    from ._host_arrays import rank_named_hits

    ids = np.repeat(np.asarray([b for b, _ in parts], np.int32), [len(row[0]) for _, row in parts])
    data = [list(row[:6]) for _, row in parts]
    parts.clear()

    def column(i):
        values = np.concatenate([p[i] for p in data])
        for p in data:
            p[i] = None
        return values

    q, t, ev, bits = (column(i) for i in range(4))
    keep = rank_named_hits(q, ids, t, ev, bits, names, n_queries, maximum)
    if keep is None:
        labels = np.array([names[b][r] for b, r in zip(ids.tolist(), t.tolist())], dtype=object)
        order = np.lexsort((labels, -bits, ev, q))
        keep = order[_compact._within(q[order], maximum)]
        del labels, order
    q = q[keep]
    ids = ids[keep]
    t = t[keep]
    ev = ev[keep]
    bits = bits[keep]
    length = column(5)[keep]
    return q, ids, t, ev, bits, column(4)[keep], length, names


def _terminal_rows(ev, limit, rounds):
    with np.errstate(over="ignore"):
        lower = np.minimum(ev, np.minimum(1e300, ev * float(rounds)))
    return ~(lower > limit)


def _terminal_storage(hits, limit, rounds):
    """Drop dead storage after the very last profile reader."""
    if hits is None:
        return None
    keep = _terminal_rows(hits[3], limit, rounds)
    if keep.all():
        return hits
    rows = np.flatnonzero(keep)
    return tuple(x[rows] for x in hits[:7]) + hits[7:]


class _TraceRequests:
    """Keep a compact, exact description of pending protein paths.

    With positive penalties a positive score implies a positive substitution,
    hence a nonempty traceback. Resolve nonpositive rows before filtering;
    resolve seeds before building footprints, and coordinates before testing
    overlap. Single-locus merges use no coordinates. Every intermediate
    round drains its refined source before replacing it.

    A pending record is (query, target, length, negative source/channel).
    A resolved record is (query start, query end, path row, nonnegative
    path block). These first two fields are all that the merge ever reads.
    No score, hit or final output is cached between searches.
    """
    def __init__(self, rvq):
        self.rvq = rvq
        self.sources = {}
        self.blocks = []

    def add(self, pq, pt, length, joint, refined, qg, tg, offsets):
        slot = int(refined)
        self.sources[slot] = qg, tg, offsets
        out = np.empty((len(pq), 4), dtype=np.int32)
        out[:, 0], out[:, 1], out[:, 2] = pq, pt, length
        out[:, 3] = -1 - 2 * slot - joint.astype(np.int32)
        return out

    def mark_resolved(self, table, rows, paths):
        if not len(rows):
            return
        bid = len(self.blocks)
        self.blocks.append(paths)
        table[rows, 0] = paths[:, 0]
        table[rows, 1] = paths[:, 1]
        table[rows, 2] = np.arange(len(rows), dtype=np.int32)
        table[rows, 3] = bid

    def _walk(self, table, rows, tag):
        slot, joint = divmod(-tag-1, 2)
        qg, tg, offsets = self.sources[slot]
        go, ge = (CALIBRATED_GO_J, CALIBRATED_GE_J) if joint else (CALIBRATED_GO, CALIBRATED_GE)
        return fsw3_traceback_batch_cuda(
            table[rows, 0], table[rows, 1], np.zeros(len(rows), dtype=np.int32), table[rows, 2],
            qg, tg, offsets, self.rvq, BLOSUM62_NATS, MAT3DI_NATS, go, ge, 500.0, -500.0, bool(joint),
            q_stride=1,
        )

    def fill(self, table, rows=None, *, check_empty=False):
        if table.shape[1] == 9:
            return
        if rows is None:
            rows = np.flatnonzero(table[:, 3] < 0)
        tag = table[rows, 3]
        valid = np.ones(len(rows), dtype=bool) if check_empty else None
        for key in np.unique(tag[tag < 0]).tolist():
            take = np.flatnonzero(tag == key)
            ix = rows[take]
            tb = self._walk(table, ix, key)
            if check_empty:
                valid[take] = tb[:, 4] > 0
            elif np.any(tb[:, 4] <= 0):
                raise RuntimeError('Missing positive-score traceback')
            table[ix, :2] = tb[:, :2]
            table[ix, 2] = np.arange(len(tb), dtype=np.int32)
            table[ix, 3] = len(self.blocks)
            self.blocks.append(tb)
        return valid

    def expand(self, table):
        if table.shape[1] == 9:
            return table
        out = np.empty((len(table), 9), dtype=np.int32)
        tag = table[:, 3]
        for key in np.unique(tag).tolist():
            rows = np.flatnonzero(tag == key)
            if key < 0:
                out[rows] = self._walk(table, rows, key)
            else:
                out[rows] = self.blocks[key][table[rows, 2]]
        if np.any(out[:, 4] <= 0):
            raise RuntimeError('Missing positive-score traceback')
        return out

    def retire(self, first, current):
        # Do not retain a superseded round's paths across later rounds.
        self.fill(current)
        self.sources.pop(1, None)
        used = np.zeros(len(self.blocks), dtype=bool)
        for table in (first, current):
            if table.shape[1] == 4:
                tags = table[:, 3]
                used[tags[tags >= 0]] = True
        for key in np.flatnonzero(~used):
            self.blocks[key] = None

    def write(self, table, writer):
        """Overlap ordered host writes with the next disjoint traceback tile."""
        from concurrent.futures import ThreadPoolExecutor
        budget = _stream.hardware_bytes(self.sources[0][1]) if 0 in self.sources else 0
        stride = (table.shape[1] + 9) * table.itemsize + np.dtype('i8').itemsize
        size = max(1, budget // stride) if budget else len(table)
        if len(table) <= size:
            return writer(slice(None), self.expand(table))
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = None
            for start in range(0, len(table), size):
                sl = slice(start, start + size)
                tb = self.expand(table[sl])
                if pending is not None and not pending.result():
                    if start == size:
                        return False
                    raise OSError('Could not append tabular output')
                pending = pool.submit(writer, sl, tb)
            if not pending.result():
                raise OSError('Could not append tabular output')
        return True


def _blastp_chunk_against_block(
    q_names, q_aa_lens, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias,
    q_pooled,
    blk: ParallaxBlock, idx: ParallaxIndex, models: ParallaxModels,
    evalue: float, max_target_seqs: int,
    use_joint_channel: bool, use_dense_prefilter: bool,
    use_layer2_comp: bool, use_layer3_rev: bool,
    q_gpu: dict | None, use_gpu: bool, t_accum: dict,
    q_3di_prof: np.ndarray | None = None,
    sub_info: dict | None = None,
    preselected: tuple[np.ndarray, np.ndarray] | None = None,
    prev_survivors: tuple[np.ndarray, np.ndarray] | None = None,
    cached_dense: tuple[np.ndarray, np.ndarray] | None = None,
    dense_out_cache: list | None = None,
    pass2_joint_only: bool = False,
    skip_keys: np.ndarray | None = None,
    requests=None,
    k_prune: int | None = None,
    retain_postings: bool = True,
    q_tok_p3: dict | None = None,
    preselected_tau: np.ndarray | None = None,
    q_fold_aa_lens: np.ndarray | None = None,
    q_fold_conf_override: np.ndarray | None = None,
    q_mid_pooled: np.ndarray | None = None,
    k_cert: int | None = None,
    seed_ev_cert: float = 0.0,
    cert_mult: float = 1.0,
    terminal: tuple[float, int] | None = None,
    copies: np.ndarray | None = None,
):
    Nq = len(q_names)
    win_q_idx = np.nonzero(q_aa_lens >= 3)[0].astype(np.int32)
    W = len(win_q_idx)
    if W == 0 or blk.n_targets == 0:
        return None

    def scored(key, ids):
        physical = len(ids) if copies is None else int(np.dot(np.bincount(ids, minlength=Nq), copies))
        t_accum[key] += physical
        if copies is not None:
            shared = key + '_shared'
            t_accum[shared] = t_accum.get(shared, 0) + physical - len(ids)

    win_q_off = np.zeros(W, dtype=np.int32)
    win_q_len = q_aa_lens[win_q_idx].astype(np.int32)
    dev = models.device
    ha, t_gpu = selected_arrays(blk, dev if use_gpu else None, preselected[1] if preselected is not None else None, models=models)
    set_mgf_rvq_conf_lut(_bind_dp_confidence(models, idx, dev if use_gpu else None))
    use_gpu_blk = use_gpu and (t_gpu is not None) and (q_gpu is not None)

    t1 = time.perf_counter()
    _fm_raw = getattr(models, "fold_manifold", None)
    fm = _fm_raw if (use_joint_channel and use_dense_prefilter and _fm_raw is not None and _fm_raw.supports_block(blk)) else None
    k_init = min(blk.n_targets, SPARSE_TOP_K)
    k_cap = _sparse_ext_cap(blk.n_targets)
    # Native stride-1 protein DP (3x fewer cells than stride-3; exact fp32 rescore above 480 nats!)
    _use_tok_bp = bool(use_joint_channel and getattr(idx, "has_tok_store", False) and q_tok_p3 is not None and "t_p3_vq" in ha)
    _q_tok_bp = q_tok_p3 if _use_tok_bp else None
    _t_tok_bp = ha if _use_tok_bp else None
    _t_tau_bp = blk.get_target_tau() if getattr(idx, "has_tok_store", False) else None
    cpu_arrs = {
        "q_offsets": s_offsets, "q_aa": q_aa_flat, "q_3di": q_3di_flat,
        "q_alpha": q_alpha_joint, "q_bias": q_bias, "q_3di_prof": q_3di_prof,
        **ha,
    }
    def _score_p(pq, pt, po, pl, rev_t: bool, witnesses=None):
        if use_gpu_blk:
            return fsw3_dual_score_batch_cuda(
                pq, pt, po, pl, q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, rev_t, use_joint_channel,
                q_stride=1, cpu_arrays=cpu_arrs, witness=witnesses,
                go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0,
            )
        return fsw3_dual_score_batch_cpu(
            pq, pt, po, pl, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
            ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
            models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
            CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, rev_t, use_joint_channel, q_stride=1,
            q_3di_prof_flat=q_3di_prof, go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0,
            q_tok_p3=_q_tok_bp, t_tok_p3=_t_tok_bp,
        )

    def calibration():
        _tm_c = tok_manifold_for_index(models, idx) if _use_tok_bp else None
        _cj_b = models.cal_joint_blastp
        _cj_eff = (
            EValueCalibrator(_cj_b.lam0 * _tm_c.gapped_lam_scale, _cj_b.K0, _cj_b.fs_pen, _cj_b.h_entropy, _cj_b.lam_rev, _cj_b.K_rev)
            if _tm_c is not None else _cj_b
        )
        if fm is not None:
            lc, kc, bf = fm.corrob_cal(True)
            if _tm_c is not None:
                lc = float(lc) * _tm_c.gapped_corrob_scale
            corroboration = (lc, kc, bf)
        else:
            effective = float(getattr(models, 'm_eff_blastp', 2.0)) if use_joint_channel else 1.0
            corroboration = 0., 0., max(1., min(2., effective))
        return models.cal_evo_blastp, _cj_eff, *corroboration

    # Only the last seed at the initial width decides expansion. Score that
    # boundary first, including seeds omitted from the refinement. Union the
    # extension, dense and sparse hits *before* the full DP batch: no duplicate
    # scores to sort or materialize. Keep all workspaces local to this phase.
    def candidates():
        nonlocal q_tau
        stored_ids = None
        if preselected is not None:
            pair_q, pair_t = preselected
            if skip_keys is not None and len(skip_keys) > 0 and len(pair_q) > 0:
                pk64 = (pair_q.astype(np.uint64) << np.uint64(32)) | pair_t.astype(np.uint64)
                pos_s = np.searchsorted(skip_keys, pk64)
                in_sk = (pos_s < len(skip_keys)) & (skip_keys[np.minimum(pos_s, len(skip_keys) - 1)] == pk64)
                if np.any(in_sk):
                    keep_sk = ~in_sk
                    pair_q = pair_q[keep_sk]; pair_t = pair_t[keep_sk]
            return pair_q, pair_t
        else:
            csr_gpu = blk.get_gpu_csr(dev, models=models, retain=retain_postings) if use_gpu_blk else None

            def _run_pref(wq_i, wq_o, wq_l, top_k, store=False):
                return _block_prefilter(
                    blk, models, (wq_i, wq_o, wq_l),
                    (s_offsets, q_aa_flat, q_3di_flat, q_alpha_pref if use_joint_channel else q_alpha_zero, q_bias),
                    top_k, not pass2_joint_only, use_joint_channel, 1,
                    csr_gpu, q_gpu, t_gpu, host=prefilter_unified_fast, targets=ha, store=store,
                    q_3di_prof=q_3di_prof,
                )

            def statistics():
                tau = compute_tau_batch_cpu(s_offsets, q_aa_flat, True)
                # Single-block profile search will need these read-only target
                # identities. Compute them on the existing statistics worker
                # while the device is walking the independent posting lists.
                if csr_gpu is not None and requests is not None and not pass2_joint_only:
                    from ._iterative import get_block_digests
                    from ._host_arrays import _encode_names_cached
                    get_block_digests(blk)
                    _encode_names_cached(target_names(blk), cache_it=True)
                return tau

            cand_t, stored_ids, q_tau = _stream.prefilter_with_statistics(
                _run_pref, (win_q_idx, win_q_off, win_q_len), k_init, k_cap, dev if csr_gpu is not None else None,
                statistics,
            )
            valid_m = cand_t >= 0
            w_ids, _ = np.nonzero(valid_m)
            pair_q = win_q_idx[w_ids].astype(np.int32)
            pair_t = cand_t[valid_m].astype(np.int32)
            if k_cap > k_init and cand_t.shape[1] >= k_init:
                cal_e, cal_j, _, _, bonf = calibration()
                ext_thr_bp = min(evalue, 1e-3)
                def _bp_sat_mask(w_rows, b_tids):
                    lq = win_q_idx[w_rows].astype(np.int32)
                    lse, lsj = _score_p(lq, b_tids, np.zeros_like(b_tids), q_aa_lens[lq], False)
                    scored('n_dp_pairs', lq)
                    ltau = np.maximum(q_tau[lq], _t_tau_bp[b_tids]) if _t_tau_bp is not None else q_tau[lq]
                    linv = 1.0 / np.sqrt(np.maximum(1.0, ltau))
                    lae = compute_pair_areas_batch_numba(lq, b_tids, q_aa_lens, ha["t_offsets"], float(idx.total_aa), idx.n_targets, cal_e.K0, cal_e.h_entropy, True)
                    lev = clamped_exp_evalue(bonf * cal_e.K0 * lae, (cal_e.lam0 * linv) * lse)
                    if use_joint_channel:
                        laj = compute_pair_areas_batch_numba(lq, b_tids, q_aa_lens, ha["t_offsets"], float(idx.total_aa), idx.n_targets, cal_j.K0, cal_j.h_entropy, True)
                        lev = np.minimum(lev, clamped_exp_evalue(bonf * cal_j.K0 * laj, (cal_j.lam0 * linv) * lsj))
                    return lev <= ext_thr_bp

                sat_w = np.nonzero(cand_t[:, k_init - 1] >= 0)[0]
                if len(sat_w) > 0:
                    need_ext = sat_w[_bp_sat_mask(sat_w, cand_t[sat_w, k_init - 1].astype(np.int32))]
                    if len(need_ext) > 0:
                        if stored_ids is not None:
                            xp = backend(models.device)
                            rows = to_device(need_ext, stored_ids.device, dtype=xp.long)
                            ext_t = to_host(stored_ids.index_select(0, rows))
                        else:
                            ext_t, _ = _run_pref(win_q_idx[need_ext], win_q_off[need_ext], win_q_len[need_ext], k_cap)
                        ext_new = ext_t[:, k_init:]
                        mask = ext_new >= 0
                        pair_q = np.concatenate((pair_q, np.broadcast_to(win_q_idx[need_ext,None], mask.shape)[mask]))
                        pair_t = np.concatenate((pair_t, ext_new[mask]))

            if cached_dense is not None:
                cd_q, cd_t = cached_dense
                if len(cd_q) > 0:
                    pair_q = np.concatenate([pair_q, cd_q])
                    pair_t = np.concatenate([pair_t, cd_t])
            if use_dense_prefilter and use_joint_channel and q_pooled is not None and blk.n_targets > 0:
                dn_q_parts, dn_t_parts = [], []
                wn = np.linalg.norm(q_pooled, axis=1)
                valid_f = wn > 1e-6
                if valid_f.any():
                    vf = np.nonzero(valid_f)[0]
                    k_dense = min(blk.n_targets, 2 * SPARSE_TOP_K)
                    if fm is not None:
                        top_idx = fm.dense_topk_blastp(q_pooled[vf], blk, k_dense, device=dev)
                        _fmm_sb = getattr(models, "fold_manifold_mid", None)
                        _mv_sb = blk.get_mid_view(_fmm_sb) if (_fmm_sb is not None and hasattr(blk, "get_mid_view")) else None
                        if _mv_sb is not None and q_mid_pooled is not None and len(q_mid_pooled) == len(q_pooled):
                            _mid_top = _fmm_sb.dense_topk_blastp(q_mid_pooled[vf], _mv_sb, k_dense, device=dev)
                            top_idx = np.concatenate([top_idx, _mid_top], axis=1)
                    else:
                        q_sub = q_pooled[vf] - blk.t_emb_mean[None, :]
                        q_sub /= np.maximum(1e-8, np.linalg.norm(q_sub, axis=1, keepdims=True))
                        top_idx = blk.dense_topk(q_sub, k_dense, device=dev)
                    k_eff = top_idx.shape[1]
                    if k_eff > 0:
                        d_q = np.repeat(vf.astype(np.int32), k_eff)
                        d_t = top_idx.reshape(-1).astype(np.int32)
                        ok_d = d_t >= 0
                        if np.any(ok_d):
                            dn_q_parts.append(d_q[ok_d]); dn_t_parts.append(d_t[ok_d])
                if fm is not None and sub_info is not None and len(sub_info.get("sub_pooled", ())) > 0:
                    sub_q_arr = sub_info["sub_q_idx"].astype(np.int32)
                    _, inv_q, sw_counts = np.unique(sub_q_arr, return_inverse=True, return_counts=True)
                    k_per_q = np.minimum(
                        blk.n_targets,
                        np.maximum(8, np.minimum(SPARSE_TOP_K, (2 * SPARSE_TOP_K) // np.maximum(1, sw_counts))),
                    )
                    k_per_sub = k_per_q[inv_q]
                    k_sw_max = int(k_per_sub.max()) if len(k_per_sub) else 0
                    if k_sw_max > 0:
                        sw_top = fm.dense_topk_blastp(sub_info["sub_pooled"], blk, k_sw_max, device=dev)
                        k_got = sw_top.shape[1]
                        if k_got > 0:
                            col_idx = np.arange(k_got, dtype=np.int32)[None, :]
                            keep_sw = (sw_top >= 0) & (col_idx < k_per_sub[:, None])
                            if np.any(keep_sw):
                                sw_q = np.broadcast_to(sub_q_arr[:, None], sw_top.shape)[keep_sw]
                                sw_t = sw_top[keep_sw].astype(np.int32)
                                dn_q_parts.append(sw_q); dn_t_parts.append(sw_t)
                if dn_q_parts:
                    dq_all = np.concatenate(dn_q_parts); dt_all = np.concatenate(dn_t_parts)
                    pair_q = np.concatenate([pair_q, dq_all])
                    pair_t = np.concatenate([pair_t, dt_all])
                    if dense_out_cache is not None:
                        dense_out_cache.append((dq_all, dt_all))
            if use_joint_channel and q_3di_prof is not None and len(win_q_idx) > 0 and blk.n_targets > 0:
                _nb_i, _ = _block_prefilter(
                    blk, models, (win_q_idx, win_q_off, win_q_len),
                    (s_offsets, q_aa_flat, q_3di_flat, q_alpha_pref, q_bias),
                    min(blk.n_targets, SPARSE_TOP_K), False, True, 1,
                    csr_gpu, q_gpu, t_gpu, host=prefilter_unified_fast, targets=ha,
                    q_3di_prof=q_3di_prof, nb_only=True,
                )
                _vm_nb = _nb_i >= 0; _wi_nb, _ = np.nonzero(_vm_nb)
                if len(_wi_nb) > 0:
                    pair_q = np.concatenate([pair_q, win_q_idx[_wi_nb].astype(np.int32)])
                    pair_t = np.concatenate([pair_t, _nb_i[_vm_nb].astype(np.int32)])
            if prev_survivors is not None and len(prev_survivors[0]) > 0:
                pair_q = np.concatenate([pair_q, prev_survivors[0]])
                pair_t = np.concatenate([pair_t, prev_survivors[1]])

            if len(pair_q) > 0:
                if use_gpu_blk and len(pair_q) >= 65536:
                    return _stream.unique_pairs(pair_q, pair_t, skip_keys, dev)
                else:
                    ord_d = np.lexsort((pair_t, pair_q))
                    pair_q = pair_q[ord_d]; pair_t = pair_t[ord_d]
                    keep = np.empty(len(pair_q), dtype=bool); keep[0] = True
                    keep[1:] = (pair_q[1:] != pair_q[:-1]) | (pair_t[1:] != pair_t[:-1])
                    pair_q = pair_q[keep]; pair_t = pair_t[keep]
            if skip_keys is not None and len(skip_keys) > 0 and len(pair_q) > 0:
                pk64 = (pair_q.astype(np.uint64) << np.uint64(32)) | pair_t.astype(np.uint64)
                pos_s = np.searchsorted(skip_keys, pk64)
                in_sk = (pos_s < len(skip_keys)) & (skip_keys[np.minimum(pos_s, len(skip_keys) - 1)] == pk64)
                if np.any(in_sk):
                    keep_sk = ~in_sk
                    pair_q = pair_q[keep_sk]; pair_t = pair_t[keep_sk]
            return pair_q, pair_t

    q_tau = preselected_tau
    if preselected is not None and q_tau is None:
        q_tau = compute_tau_batch_cpu(s_offsets, q_aa_flat, True)
    pair_q, pair_t = candidates()
    t_accum["t_prefilter_s"] += time.perf_counter() - t1
    if not len(pair_q):
        return None
    t2 = time.perf_counter()
    pair_off = np.zeros_like(pair_q)
    pair_len = q_aa_lens[pair_q]
    witnesses = (np.empty((len(pair_q),3), np.int32)
                 if use_gpu_blk and _use_tok_bp and requests is None and
                    (q_gpu is None or "q_dm_i8" not in q_gpu) and
                    hasattr(_CUDA_LIB, 'parallax_cuda_score_witness') else None)
    if not use_gpu_blk:
        sc_evo, sc_jnt = _score_p(pair_q, pair_t, pair_off, pair_len, False)
    cal_e, cal_j, lam_c_p, K_c_p, bonf = calibration()
    w3_cur = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))

    def geometry():
        # Only lengths, the database and per-query confidence enter here;
        # no dependency on either alignment score or on a selected pair.
        tau = np.maximum(q_tau[pair_q], _t_tau_bp[pair_t]) if _t_tau_bp is not None else q_tau[pair_q]
        inv = 1.0 / np.sqrt(np.maximum(1.0, tau))
        def area(K, h):
            return compute_pair_areas_batch_numba(
                pair_q, pair_t, q_aa_lens, ha['t_offsets'], float(idx.total_aa), idx.n_targets, K, h, True,
            )
        ae = area(cal_e.K0, cal_e.h_entropy)
        aj = area(cal_j.K0, cal_j.h_entropy) if use_joint_channel else ae
        ac = conf = None
        if fm is not None:
            ac = aj if abs(K_c_p - cal_j.K0) <= 1e-12 * max(1.0, abs(cal_j.K0)) else area(K_c_p, cal_j.h_entropy)
            w = max(1e-6, w3_cur)
            conf = np.array([
                float(np.mean(np.square(q_alpha_pref[a:b] / w))) if b > a else 0.
                for a, b in zip(s_offsets[:-1], s_offsets[1:])
            ], dtype=np.float32)
            if q_fold_conf_override is not None and len(q_fold_conf_override) == Nq:
                conf = np.asarray(q_fold_conf_override, dtype=np.float32)
        return tau, inv, ae, aj, ac, conf

    if use_gpu_blk:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(geometry)
            sc_evo, sc_jnt = _score_p(pair_q, pair_t, pair_off, pair_len, False, witnesses)
            tau_per_pair, inv_sq_tau, p_areas_e, p_areas_j, p_areas_c, q_fconf = future.result()
            del future
    else:
        tau_per_pair, inv_sq_tau, p_areas_e, p_areas_j, p_areas_c, q_fconf = geometry()
    scored('n_dp_pairs', pair_q)
    t_accum['t_align_s'] += time.perf_counter() - t2
    t3 = time.perf_counter()

    def nominal():
        # The cascade only uses comparisons against the supplied E-value;
        # replacing each intermediate by its boolean mask is lossless.
        _LAM_E_UB = 1.0
        _LAM_J_UB = 1.00
        rx = len(pair_q)
        tile = max(1, _stream.hardware_bytes(t_gpu) // (12 * np.dtype('f8').itemsize)) if use_gpu_blk else rx
        need_e = np.full(rx, float(evalue) + 1.0 <= evalue, dtype=bool)
        need_j = np.zeros(rx, dtype=bool)
        need_fold = np.zeros(rx, dtype=bool)
        b_fold = np.zeros(rx, dtype=np.float64)

        def initial(i):
            if not (pass2_joint_only and use_joint_channel):
                need_e[i] = clamped_exp_evalue(
                    bonf * cal_e.K0 * p_areas_e[i], (_LAM_E_UB * cal_e.lam0 * inv_sq_tau[i]) * sc_evo[i],
                ) <= evalue
            if use_joint_channel:
                need_j[i] = clamped_exp_evalue(
                    bonf * cal_j.K0 * p_areas_j[i], (_LAM_J_UB * cal_j.lam0 * inv_sq_tau[i]) * sc_jnt[i],
                ) <= evalue
            if fm is not None:
                x = (_LAM_J_UB * lam_c_p * inv_sq_tau[i]) * sc_jnt[i]
                need_fold[i] = clamped_exp_evalue(
                    bonf * K_c_p * p_areas_c[i], harmonic_upper_bound(x, _bmax_bp),
                ) <= evalue

        _fmm_bp_c = getattr(models, "fold_manifold_mid", None) if (fm is not None and hasattr(blk, "get_mid_view") and blk.get_mid_view(getattr(models, "fold_manifold_mid", None)) is not None) else None
        _bmax_bp = (fm.dual_b_max(_fmm_bp_c) if hasattr(fm, "dual_b_max") else fm.b_max) if fm is not None else 0.0
        _stream.independent_slices(rx, tile, initial)
        if fm is not None:
            ids = np.flatnonzero(need_fold)
            if len(ids):
                _fplen = np.maximum(pair_len[ids], q_fold_aa_lens[pair_q[ids]]).astype(np.int32) if (q_fold_aa_lens is not None and len(q_fold_aa_lens) == Nq) else pair_len[ids]
                if _fmm_bp_c is not None and hasattr(fm, "compute_dual_pair_b_nats_blastp"):
                    b_fold[ids] = fm.compute_dual_pair_b_nats_blastp(
                        pair_q[ids], pair_t[ids], _fplen, ha['t_offsets'], q_pooled, blk,
                        q_mid_pooled_raw=q_mid_pooled, fm_mid=_fmm_bp_c,
                        q_fold_conf=q_fconf, c_cal=models.c_cal, sub_info=sub_info, device=dev,
                    )
                else:
                    b_fold[ids] = fm.compute_pair_b_nats_blastp(
                        pair_q[ids], pair_t[ids], _fplen, ha['t_offsets'], q_pooled, blk,
                        q_fold_conf=q_fconf, c_cal=models.c_cal, sub_info=sub_info, device=dev,
                    )
            del ids

            def update(i):
                x = (_LAM_J_UB * lam_c_p * inv_sq_tau[i]) * sc_jnt[i]
                need_j[i] |= clamped_exp_evalue(
                    bonf * K_c_p * p_areas_c[i], harmonic_upper_bound(x, b_fold[i]),
                ) <= evalue

            _stream.independent_slices(rx, tile, update)

        return np.flatnonzero(need_e | need_j), need_e, need_j, b_fold

    nom_idx, need_e, need_j, b_fold = nominal()

    def calibrate(nom_idx):
        if copies is None:
            t_accum['n_nom_survivors'] += len(nom_idx)
        else:
            scored('n_nom_survivors', pair_q[nom_idx])
        if len(nom_idx) == 0:
            t_accum["t_evalue_s"] += time.perf_counter() - t3
            return None

        n = len(nom_idx)
        if not use_layer2_comp:
            return nom_idx, np.ones(n, np.float32), np.ones(n, np.float32), None

        # The first screen drops a row iff its corrected sequence E-value
        # fails *and* it was not requested by the structural screen. Thus the
        # structural request vector, including order, is independent of it.
        ys = np.full(n, 0.05, np.float32)
        y3 = np.ones(n, np.float32)

        def sequence():
            # Evolutionary MGF ratio is capped at <= 1.0 and evaluated on exact traced
            # aligned HSP columns inside score_group BEFORE wave-2 pruning & rank_hits;
            # ys = 1.0 is the exact conservative lower bound for Layer-2 pruning.
            ys[:] = 1.0

        def structural():
            req = np.flatnonzero(need_j[nom_idx])
            if not len(req):
                return
            rows = nom_idx[req]
            cols = pair_q[rows], pair_t[rows], pair_off[rows], pair_len[rows]
            bg = AA_BG_PROBS.astype(np.float64)
            values = solve_joint_product_mgf_ya_cuda(
                *cols, s_offsets, ha['t_offsets'], q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS,
                MAT3DI_NATS, bg, derive_3di_ka_equilibrium(MAT3DI_NATS)[0], True, w_3di=w3_cur,
            ) if use_gpu_blk else None
            if values is None:
                values = solve_joint_product_mgf_ya_fast(
                    *cols, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
                    ha['t_offsets'], ha['t_aa'], ha['t_3di'], ha['t_bias'],
                    BLOSUM62_NATS, MAT3DI_NATS, bg, derive_3di_ka_equilibrium(MAT3DI_NATS)[0], True,
                    q_3di_prof_flat=q_3di_prof, t_rvq_flat=ha['t_rvq'], rvq_cb=models.rvq_cb, w_3di=w3_cur,
                    target_budget_bytes=_stream.hardware_bytes(t_gpu),
                )
            y3[req] = values

        sequence()
        if use_joint_channel:
            structural()

        # Keep both exact eligibility tests. In particular, the rounded
        # single-precision nominal computation is not a replacement for the
        # double-precision bound used to prune reverse-target alignments.
        lo = np.empty(n, np.float64)
        keep = np.empty(n, dtype=bool)
        tile = max(1, _stream.hardware_bytes(t_gpu) // (12 * np.dtype('f8').itemsize)) if use_gpu_blk else n

        def lower_bound(i):
            r = nom_idx[i]
            inv = inv_sq_tau[r]
            e = clamped_exp_evalue(
                bonf * cal_e.K0 * p_areas_e[r],
                np.float64(cal_e.lam0) * inv * ys[i].astype(np.float64) * sc_evo[r].astype(np.float64),
            )
            keep[i] = e <= evalue
            if use_joint_channel:
                keep[i] |= need_j[r]
                ratio, score = y3[i].astype(np.float64), sc_jnt[r].astype(np.float64)
                j = clamped_exp_evalue(bonf * cal_j.K0 * p_areas_j[r], np.float64(cal_j.lam0) * inv * ratio * score)
                if fm is not None:
                    c = clamped_exp_evalue(
                        bonf * K_c_p * p_areas_c[r],
                        harmonic_upper_bound(np.float64(lam_c_p) * inv * ratio * score, b_fold[r]),
                    )
                    j = np.minimum(j, c)
                e = np.minimum(e, j)
                keep[i] &= e <= evalue
            lo[i] = e

        _stream.independent_slices(n, tile, lower_bound)
        if not np.any(keep):
            t_accum['t_evalue_s'] += time.perf_counter() - t3
            return None
        if np.all(keep):
            return nom_idx, ys, y3, lo
        return nom_idx[keep], ys[keep], y3[keep], lo[keep]

    passed = calibrate(nom_idx)
    del need_e, need_j, inv_sq_tau
    if passed is None:
        return None

    def rank(nom_idx, lam_ya_ratio, lam_3d_ratio, ev_l2_min):
        s_pq = pair_q[nom_idx]
        def _reverse(idx_sub):
            ni_s = nom_idx[idx_sub]
            if use_layer3_rev:
                re_s, rj_s = _score_p(pair_q[ni_s], pair_t[ni_s], pair_off[ni_s], pair_len[ni_s], True)
            else:
                re_s = np.zeros(len(ni_s), dtype=np.float32)
                rj_s = np.zeros(len(ni_s), dtype=np.float32)
            return ni_s, re_s, rj_s

        def _finish_l3(idx_sub, scores):
            ni_s, re_s, rj_s = scores
            ev_s, bt_s, cj_s = score_survivors_batch_numba(
                ni_s, pair_q, pair_t, pair_len, ha["t_offsets"],
                sc_evo, sc_jnt, re_s, rj_s, tau_per_pair,
                lam_ya_ratio[idx_sub], lam_3d_ratio[idx_sub], p_areas_e, p_areas_j,
                cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
                cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
                use_joint_channel, True, bonf,
            )
            if use_joint_channel and fm is not None and p_areas_c is not None:
                ev_s, bt_s, cj_s = merge_corroborated_channel(
                    ev_s, bt_s, cj_s, ni_s, pair_len, ha["t_offsets"], pair_t,
                    sc_jnt, rj_s, tau_per_pair, lam_3d_ratio[idx_sub], b_fold[ni_s], p_areas_c[ni_s],
                    lam_c_p, K_c_p, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, True, edge_corrected_area, scratch_bytes=_stream.hardware_bytes(t_gpu),
                )
            return ev_s, bt_s, cj_s, re_s, rj_s

        traced_evo = _compact.EvoPaths(len(pair_q))

        def _refine_evo_hsp(idx_sub, ev_s, bt_s, cj_s, re_s, rj_s):
            if not use_layer2_comp:
                return ev_s, bt_s, cj_s
            need = np.flatnonzero((~cj_s.astype(bool)) & (ev_s <= evalue))
            if not len(need):
                return ev_s, bt_s, cj_s
            ni_sub = nom_idx[idx_sub]
            ni_h = ni_sub[need]
            if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback_hsp_counts"):
                tb_h, hsp_c = fsw3_traceback_batch_cuda(
                    pair_q[ni_h], pair_t[ni_h], pair_off[ni_h], pair_len[ni_h],
                    q_gpu, t_gpu, ha["t_offsets"], models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, q_stride=1,
                    return_hsp_counts=True,
                )
            else:
                tb_h, hsp_c = fsw3_traceback_batch_fast(
                    pair_q[ni_h], pair_t[ni_h], pair_off[ni_h], pair_len[ni_h],
                    s_offsets, q_aa_flat, q_3di_flat, q_alpha_zero, q_bias,
                    ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, q_stride=1,
                    q_3di_prof_flat=q_3di_prof, return_hsp_counts=True,
                    q_tok_p3=_q_tok_bp, t_tok_p3=_t_tok_bp,
                )
            r_eff = hsp_c
            l3_sub = lam_3d_ratio[idx_sub][need]
            ev_n, bt_n, cj_n = score_survivors_batch_numba(
                ni_h, pair_q, pair_t, pair_len, ha["t_offsets"],
                sc_evo, sc_jnt, re_s[need], rj_s[need], tau_per_pair,
                r_eff, l3_sub, p_areas_e, p_areas_j,
                cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
                cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
                use_joint_channel, True, bonf,
            )
            if use_joint_channel and fm is not None and p_areas_c is not None:
                ev_n, bt_n, cj_n = merge_corroborated_channel(
                    ev_n, bt_n, cj_n, ni_h, pair_len, ha["t_offsets"], pair_t,
                    sc_jnt, rj_s[need], tau_per_pair, l3_sub, b_fold[ni_h], p_areas_c[ni_h],
                    lam_c_p, K_c_p, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, True, edge_corrected_area,
                    scratch_bytes=_stream.hardware_bytes(t_gpu),
                )
            ev_s = ev_s.copy(); bt_s = bt_s.copy(); cj_s = cj_s.copy()
            ev_s[need] = ev_n; bt_s[need] = bt_n; cj_s[need] = cj_n
            traced_evo.insert(ni_h, r_eff, tb_h, cj_n, ev_n, evalue)
            return ev_s, bt_s, cj_s

        # Exact monotone branch-and-bound top-K Layer-3 wave pruning (ev_final >= ev_l2_min always -> 100% bit-exact!).
        # Note: ONLY active on single-block indexes (on multi-block, global top-K merge happens across blocks!).
        _k_l3 = int(k_prune) if (k_prune is not None and k_prune > 0) else 0
        if (
            use_layer3_rev
            and ev_l2_min is not None
            and len(idx.blocks) == 1
            and _k_l3 > 0
            and len(nom_idx) >= _k_l3 + 16384
        ):
            from ._host_arrays import partition_bounds
            parts = partition_bounds(s_pq, ev_l2_min, Nq, _k_l3)
        else:
            parts = None
        # Keep the *global* split above. Even a short query may be ordered
        # by its bounds when a different query is overfull. Split each of
        # the resulting two permutations only on query boundaries, so a
        # query sees the same first wave, cap, tail and order of ties.
        budget = _stream.hardware_bytes(t_gpu) if use_gpu_blk else 0
        # Four matrix coordinates plus two row permutations per pair.
        size = 4 * np.dtype('i4').itemsize + 2 * np.dtype('i8').itemsize
        tile = max(1, budget // size) if budget else len(nom_idx)
        def groups():
            n = len(nom_idx)
            if n <= tile or np.any(s_pq[1:] < s_pq[:-1]):
                yield (slice(None), None) if parts is None else parts
                return
            cuts = np.unique(s_pq[tile::tile])
            if parts is None:
                edges = np.r_[0, np.searchsorted(s_pq, cuts), n]
                for a, b in zip(edges[:-1], edges[1:]):
                    if a < b:
                        yield slice(a, b), None
                return
            first, tail = parts
            f = np.r_[0, np.searchsorted(s_pq[first], cuts), len(first)]
            t = np.r_[0, np.searchsorted(s_pq[tail], cuts), len(tail)]
            for j in range(len(f)-1):
                if f[j] < f[j+1]:
                    yield first[f[j]:f[j+1]], tail[t[j]:t[j+1]]

        def score_group(first, tail, ranked, run_tail=_finish_l3):
            ev, bits, joint, re_f, rj_f = ranked
            ev, bits, joint = _refine_evo_hsp(first, ev, bits, joint, re_f, rj_f)
            if tail is not None and len(tail):
                full = np.bincount(s_pq[first], minlength=Nq) >= _k_l3
                bound = np.zeros(Nq, np.float64)
                np.maximum.at(bound, s_pq[first], ev)
                cap = np.where(full & (bound <= evalue), bound, float(evalue))
                tail = tail[ev_l2_min[tail] <= cap[s_pq[tail]]]
                if len(tail):
                    m_ev, m_bt, m_cj, m_re, m_rj = run_tail(tail, _reverse(tail))
                    m_ev, m_bt, m_cj = _refine_evo_hsp(tail, m_ev, m_bt, m_cj, m_re, m_rj)
                    first = np.concatenate((first, tail))
                    ev = np.concatenate((ev, m_ev))
                    bits = np.concatenate((bits, m_bt))
                    joint = np.concatenate((joint, m_cj))
                    re_f = np.concatenate((re_f, m_re))
                    rj_f = np.concatenate((rj_f, m_rj))
            ids = nom_idx[first]
            pos_arr = np.arange(*first.indices(len(nom_idx)), dtype=np.int64) if isinstance(first, slice) else np.asarray(first, dtype=np.int64)
            # Retain all pairs passing `evalue` prior to post-traceback local-HSP Joint MGF recalibration;
            # `max_target_seqs` truncation runs strictly AFTER `jnt_loc` + symmetric `jnt -> evo` recalibration!
            keep = _compact.rank_hits(ids, np.flatnonzero(ev <= evalue), pair_q,
                                      ev, bits, max(len(ids), 1), 0)
            return ids[keep], ev[keep], bits[keep], joint[keep].astype(bool), pos_arr[keep], re_f[keep], rj_f[keep]

        def pooled():
            if not (use_gpu_blk and use_layer3_rev and len(nom_idx) > tile):
                for first, tail in groups():
                    yield score_group(first, tail, _finish_l3(first, _reverse(first)))
                return
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = None
                run_tail = lambda idx, rev: pool.submit(_finish_l3, idx, rev).result()
                for first, tail in groups():
                    future = pool.submit(_finish_l3, first, _reverse(first))
                    if pending is not None:
                        prev, rest, done = pending
                        yield score_group(prev, rest, done.result(), run_tail)
                    pending = first, tail, future
                if pending is not None:
                    prev, rest, done = pending
                    yield score_group(prev, rest, done.result(), run_tail)

        rows = list(pooled())
        if len(rows) == 1:
            fk, f_ev, f_bits, f_chj, f_pos, f_re, f_rj = rows[0]
        else:
            fk, f_ev, f_bits, f_chj, f_pos, f_re, f_rj = (np.concatenate(x) for x in zip(*rows))
        del rows
        if not len(fk):
            t_accum['t_evalue_s'] += time.perf_counter() - t3
            return None
        fpq = pair_q[fk]; fpt = pair_t[fk]; fpo = pair_off[fk]; fpl = pair_len[fk]
        _ly_init = traced_evo.ratios[fk]
        loc_meta = (
            sc_evo[fk].copy(), sc_jnt[fk].copy(), f_re.copy(), f_rj.copy(), tau_per_pair[fk].copy(),
            _ly_init, lam_3d_ratio[f_pos].copy(), p_areas_e[fk].copy(), p_areas_j[fk].copy(),
            (p_areas_c[fk].copy() if p_areas_c is not None else None),
            (b_fold[fk].copy() if b_fold is not None else None),
        )
        deferred = None
        if requests is not None and use_gpu_blk and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
            deferred = np.where(f_chj, sc_jnt[fk], sc_evo[fk]) > 0
        return fpq, fpt, fpo, fpl, f_ev, f_bits, f_chj, deferred, fk, traced_evo, loc_meta

    ranked = rank(*passed)
    del passed, nom_idx, pair_q, pair_t, pair_len, pair_off, sc_evo, sc_jnt
    del p_areas_e, p_areas_j, p_areas_c, tau_per_pair, b_fold
    if ranked is None:
        return None
    fpq, fpt, fpo, fpl, f_ev, f_bits, f_chj, deferred, accepted, traced_evo, loc_meta = ranked
    _is_def = (deferred is not None)
    if _is_def:
        tb_all = requests.add(fpq, fpt, fpl, f_chj, pass2_joint_only, q_gpu, t_gpu, ha["t_offsets"])
    else:
        tb_all = np.zeros((len(fpq), 9), dtype=np.int32)
    valid = np.ones(len(fpq), dtype=bool)
    _have_cached = np.zeros(len(fpq), dtype=bool)
    c_idx, c_mat = traced_evo.read(accepted, f_chj)
    del traced_evo
    if len(c_idx):
        _have_cached[c_idx] = True
        valid[c_idx] = c_mat[:, 4] > 0
        if _is_def:
            requests.mark_resolved(tb_all, c_idx, c_mat)
        else:
            tb_all[c_idx] = c_mat
    del c_idx, c_mat

    def _trace_rows_bp(row_m: np.ndarray) -> None:
        need_m = row_m & (~_have_cached)
        if not np.any(need_m):
            return
        if _is_def:
            r_ix = np.flatnonzero(need_m)
            valid[r_ix] = requests.fill(tb_all, r_ix, check_empty=True)
        else:
            for is_j in (False, True):
                m = need_m & (f_chj if is_j else (~f_chj))
                if not m.any():
                    continue
                tb_go, tb_ge = (CALIBRATED_GO_J, CALIBRATED_GE_J) if is_j else (CALIBRATED_GO, CALIBRATED_GE)
                if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback"):
                    tb_all[m] = fsw3_traceback_batch_cuda(
                        fpq[m], fpt[m], fpo[m], fpl[m], q_gpu, t_gpu, ha["t_offsets"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        tb_go, tb_ge, 500.0, -500.0, is_j, q_stride=1,
                        witness=witnesses[accepted[m]] if is_j and witnesses is not None else None,
                    )
                else:
                    qa_use = q_alpha_joint if is_j else q_alpha_zero
                    tb_all[m] = fsw3_traceback_batch_fast(
                        fpq[m], fpt[m], fpo[m], fpl[m], s_offsets, q_aa_flat, q_3di_flat, qa_use, q_bias,
                        ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                        tb_go, tb_ge, 500.0, -500.0, q_stride=1,
                        q_3di_prof_flat=q_3di_prof,
                        q_tok_p3=_q_tok_bp, t_tok_p3=_t_tok_bp,
                    )
            valid[need_m] = tb_all[need_m, 4] > 0

    def _recal_rows_bp(row_m: np.ndarray) -> None:
        if not (use_layer2_comp and use_joint_channel) or not np.any(row_m):
            return
        (_sc_e_f, _sc_j_f, _re_f, _rj_f, _tau_f, _ly_f, _l3_f, _ae_f, _aj_f, _ac_f, _bf_f) = loc_meta
        jnt_loc = np.flatnonzero(row_m & f_chj & valid)
        if not len(jnt_loc):
            return
        _tb_jv = requests.expand(tb_all[jnt_loc]) if _is_def else tb_all[jnt_loc]
        _jqo = (fpo[jnt_loc] + np.maximum(0, _tb_jv[:, 0])).astype(np.int32)
        _jql = np.maximum(1, np.minimum(fpl[jnt_loc] - np.maximum(0, _tb_jv[:, 0]), _tb_jv[:, 1] - _tb_jv[:, 0] + 1)).astype(np.int32)
        # FIX-01: clamp (pair_t_off, pair_t_len) strictly inside [0, Lt] (handles Lt == 0 safely!).
        _t_lens_j = np.maximum(0, ha["t_offsets"][fpt[jnt_loc] + 1] - ha["t_offsets"][fpt[jnt_loc]])
        _jto = np.clip(_tb_jv[:, 2].astype(np.int64), 0, _t_lens_j).astype(np.int32)
        _jtl = np.clip(_tb_jv[:, 3].astype(np.int64) - _tb_jv[:, 2].astype(np.int64) + 1, 0, _t_lens_j - _jto.astype(np.int64)).astype(np.int32)
        _bg3_j, _, _hw_j = derive_3di_ka_equilibrium(MAT3DI_NATS)
        _w3_j = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
        _l3_raw_loc = None
        if use_gpu_blk and q_gpu is not None and t_gpu is not None:
            _l3_raw_loc = solve_joint_product_mgf_ya_cuda(
                fpq[jnt_loc], fpt[jnt_loc], _jqo, _jql, s_offsets, ha["t_offsets"],
                q_gpu, t_gpu, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS, models.aa_bg, _bg3_j,
                is_protein=True, w_3di=_w3_j, pair_t_off=_jto, pair_t_len=_jtl,
            )
        if _l3_raw_loc is None:
            _l3_raw_loc = solve_joint_product_mgf_ya_fast(
                fpq[jnt_loc], fpt[jnt_loc], _jqo, _jql,
                s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_bias,
                ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_bias"],
                BLOSUM62_NATS, MAT3DI_NATS, models.aa_bg, _bg3_j,
                is_protein=True, q_3di_prof_flat=q_3di_prof, t_rvq_flat=ha["t_rvq"], rvq_cb=models.rvq_cb,
                w_3di=_w3_j, pair_t_off=_jto, pair_t_len=_jtl,
            )
            from ._execution import _drop
            for _dk in ("t_aa", "t_3di", "t_rvq", "t_bias", "t_p3_vq", "t_tok_pq4", "t_tok_bias"):
                if ha.get(_dk) is not None:
                    _drop(ha[_dk])
        _l_min = np.minimum(_jql, _jtl).astype(np.float64)
        _wt_loc = _l_min / (_l_min + float(_hw_j))
        _l3_shrunk = ((1.0 - _wt_loc) * _l3_f[jnt_loc] + _wt_loc * _l3_raw_loc).astype(np.float32)
        _l3_new = np.minimum(_l3_f[jnt_loc], _l3_shrunk)
        _sub_j = np.arange(len(jnt_loc), dtype=np.int64)
        _ev_jn, _bt_jn, _cj_jn = score_survivors_batch_numba(
            _sub_j, fpq[jnt_loc], fpt[jnt_loc], fpl[jnt_loc], ha["t_offsets"],
            _sc_e_f[jnt_loc], _sc_j_f[jnt_loc], _re_f[jnt_loc], _rj_f[jnt_loc], _tau_f[jnt_loc],
            _ly_f[jnt_loc], _l3_new, _ae_f[jnt_loc], _aj_f[jnt_loc],
            cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
            cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
            use_joint_channel, True, bonf,
        )
        if fm is not None and _ac_f is not None and _bf_f is not None:
            _ev_jn, _bt_jn, _cj_jn = merge_corroborated_channel(
                _ev_jn, _bt_jn, _cj_jn, _sub_j, fpl[jnt_loc], ha["t_offsets"], fpt[jnt_loc],
                _sc_j_f[jnt_loc], _rj_f[jnt_loc], _tau_f[jnt_loc], _l3_new, _bf_f[jnt_loc], _ac_f[jnt_loc],
                lam_c_p, K_c_p, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, True, edge_corrected_area,
                scratch_bytes=_stream.hardware_bytes(t_gpu),
            )
        # FIX-02: Symmetric `jnt_loc -> evo` flip recalibration using v1.3.2's off-diagonal U-statistic Evo MGF!
        _flip_sub = np.flatnonzero((~_cj_jn.astype(bool)) & (_ev_jn <= evalue))
        if len(_flip_sub):
            _rows_fe = jnt_loc[_flip_sub]
            if use_gpu_blk and _CUDA_LIB is not None and hasattr(_CUDA_LIB, "parallax_cuda_fsw3_traceback_hsp_counts"):
                _tb_fe, _reff_fe = fsw3_traceback_batch_cuda(
                    fpq[_rows_fe], fpt[_rows_fe], fpo[_rows_fe], fpl[_rows_fe],
                    q_gpu, t_gpu, ha["t_offsets"], models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, q_stride=1,
                    return_hsp_counts=True,
                )
            else:
                _tb_fe, _reff_fe = fsw3_traceback_batch_fast(
                    fpq[_rows_fe], fpt[_rows_fe], fpo[_rows_fe], fpl[_rows_fe],
                    s_offsets, q_aa_flat, q_3di_flat, q_alpha_zero, q_bias,
                    ha["t_offsets"], ha["t_aa"], ha["t_3di"], ha["t_rvq"], ha["t_bias"],
                    models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                    CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, q_stride=1,
                    q_3di_prof_flat=q_3di_prof, return_hsp_counts=True,
                    q_tok_p3=_q_tok_bp, t_tok_p3=_t_tok_bp,
                )
            _ly_f[_rows_fe] = _reff_fe
            _sub_fe = np.arange(len(_rows_fe), dtype=np.int64)
            _ev_fe, _bt_fe, _cj_fe = score_survivors_batch_numba(
                _sub_fe, fpq[_rows_fe], fpt[_rows_fe], fpl[_rows_fe], ha["t_offsets"],
                _sc_e_f[_rows_fe], _sc_j_f[_rows_fe], _re_f[_rows_fe], _rj_f[_rows_fe], _tau_f[_rows_fe],
                _reff_fe, _l3_new[_flip_sub], _ae_f[_rows_fe], _aj_f[_rows_fe],
                cal_e.lam0, cal_e.K0, cal_e.h_entropy, cal_e.lam_rev, cal_e.K_rev,
                cal_j.lam0, cal_j.K0, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev,
                use_joint_channel, True, bonf,
            )
            if fm is not None and _ac_f is not None and _bf_f is not None:
                _ev_fe, _bt_fe, _cj_fe = merge_corroborated_channel(
                    _ev_fe, _bt_fe, _cj_fe, _sub_fe, fpl[_rows_fe], ha["t_offsets"], fpt[_rows_fe],
                    _sc_j_f[_rows_fe], _rj_f[_rows_fe], _tau_f[_rows_fe], _l3_new[_flip_sub], _bf_f[_rows_fe], _ac_f[_rows_fe],
                    lam_c_p, K_c_p, cal_j.h_entropy, cal_j.lam_rev, cal_j.K_rev, bonf, True, edge_corrected_area,
                    scratch_bytes=_stream.hardware_bytes(t_gpu),
                )
            _ev_jn[_flip_sub] = _ev_fe
            _bt_jn[_flip_sub] = _bt_fe
            _cj_jn[_flip_sub] = _cj_fe
            _still_e = np.flatnonzero((~_cj_fe.astype(bool)) & (_ev_fe <= evalue))
            if len(_still_e):
                _r_e = _rows_fe[_still_e]
                f_chj[_r_e] = False
                if _is_def:
                    requests.mark_resolved(tb_all, _r_e, _tb_fe[_still_e])
                else:
                    tb_all[_r_e] = _tb_fe[_still_e]
                valid[_r_e] &= (_tb_fe[_still_e, 4] > 0)
        f_ev[jnt_loc] = _ev_jn
        f_bits[jnt_loc] = _bt_jn
        valid[jnt_loc] &= (_ev_jn <= evalue)

    _k_cert_eff = min(int(max_target_seqs), int(k_cert)) if (k_cert is not None and k_cert > 0) else int(max_target_seqs)
    init_m = np.zeros(len(fpq), dtype=bool)
    init_m[_compact._within(fpq, _k_cert_eff)] = True
    if seed_ev_cert > 0.0:
        init_m = init_m | (f_ev <= seed_ev_cert)
    if np.all(init_m):
        _trace_rows_bp(init_m)
        _recal_rows_bp(init_m)
    else:
        traced_m = init_m.copy()
        _trace_rows_bp(init_m)
        _recal_rows_bp(init_m)
        _cm = max(1.0, float(cert_mult))
        while not np.all(traced_m):
            from ._host_arrays import trace_rank
            wave_m = trace_rank(fpq, None, f_ev, traced_m, valid, _k_cert_eff, _cm)
            if not wave_m.any():
                break
            _trace_rows_bp(wave_m)
            _recal_rows_bp(wave_m)
            traced_m |= wave_m
        valid &= traced_m

    if not np.all(valid):
        fpq = fpq[valid]; fpt = fpt[valid]; f_ev = f_ev[valid]; f_bits = f_bits[valid]; tb_all = tb_all[valid]
    if len(fpq) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return None
    _idx_fin = np.arange(len(fpq), dtype=np.int64)
    _keep_fin = _compact.rank_hits(_idx_fin, _idx_fin, fpq, f_ev, f_bits, max_target_seqs, 0)
    if terminal is not None and len(_keep_fin):
        _keep_fin = _keep_fin[_terminal_rows(f_ev[_keep_fin], *terminal)]
    if len(_keep_fin) == 0:
        t_accum["t_evalue_s"] += time.perf_counter() - t3
        return None
    fpq = fpq[_keep_fin]; fpt = fpt[_keep_fin]; f_ev = f_ev[_keep_fin]; f_bits = f_bits[_keep_fin]; tb_all = tb_all[_keep_fin]
    f_sl = (ha["t_offsets"][fpt + 1] - ha["t_offsets"][fpt]).astype(np.int32)
    t_accum["t_evalue_s"] += time.perf_counter() - t3
    return (fpq, fpt, f_ev, f_bits, tb_all, f_sl, target_names(blk))


@_stream.query_plan()
def blastp(
    query_fasta: str | Path,
    target_index: str | Path | ParallaxIndex,
    out_tsv: str | Path | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    outfmt: str | list[str] | tuple[str, ...] | None = None,
    chunk_aa: int = DEFAULT_CHUNK_NT // 3,
    use_joint_channel: bool = True,
    use_dense_prefilter: bool = True,
    use_layer2_comp: bool = True,
    use_layer3_rev: bool = True,
    num_iterations: int = 2,
    return_hits: bool = True,
    quiet: bool = False,
    return_stats: bool = False,
):
    """Streaming, block-sharded protein-to-protein PARALLAX blastp using native stride-1 DP/TB."""
    if isinstance(num_iterations, bool) or not isinstance(num_iterations, (int, np.integer)) or int(num_iterations) not in (1, 2):
        raise ValueError(f"num_iterations must be 1 or 2 (got {num_iterations!r})")
    t0 = time.perf_counter()
    own_model = models is None
    if own_model:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    idx = target_index if isinstance(target_index, ParallaxIndex) else ParallaxIndex(target_index, _device=models.device)
    idx.check_model_compatibility(models)
    if (not quiet and use_joint_channel and idx.n_targets > 0
            and not getattr(idx, "has_tok_store", False)
            and getattr(models, "tok_manifold", None) is not None):
        print(
            "[PARALLAX] Note: target index lacks v1.0.0 dual-scale structural tokens (running legacy 3Di scoring); "
            "rebuild with `parallax makedb` for full v1.0.0 remote-homology sensitivity.",
            file=sys.stderr,
        )
    elif (not quiet and use_joint_channel and idx.n_targets > 0
            and getattr(idx, "has_tok_store", False)
            and getattr(models, "fold_manifold_mid", None) is not None
            and not any(getattr(b, "t_pq_mid", None) is not None for b in idx.blocks)):
        print(
            "[PARALLAX] Note: target index lacks v1.3+ dual-depth L12 embeddings (t_pq_mid.npy); "
            "re-download with `parallax download-db swissprot` or rebuild with `parallax makedb` for full v1.4.0 dual-depth sensitivity.",
            file=sys.stderr,
        )
    from ._execution import prepare_inputs, query_span, protein_chunks
    n_files = len(idx.blocks)
    physical = idx
    cols = parse_outfmt(outfmt)

    xp = backend(models.device)
    use_gpu = models.device.startswith("cuda") and xp.cuda.is_available() and (_CUDA_LIB is not None)
    dev = xp.device(models.device if use_gpu else "cpu")
    cal_e, cal_j = models.cal_evo_blastp, models.cal_joint_blastp

    out_fh = None; close_out = False
    if out_tsv is not None:
        out_fh, close_out = _open_text_out(out_tsv)

    keep_lines_in_mem = bool(return_hits) or (out_tsv is None)
    out_lines: list[str] = []
    n_hits_written = 0; n_queries_total = 0
    t_accum = {"t_encode_s": 0.0, "t_prefilter_s": 0.0, "t_align_s": 0.0, "t_evalue_s": 0.0, "n_dp_pairs": 0, "n_nom_survivors": 0}

    try:
        # Drop every rank, pending path and retained query column before
        # encoding the next chunk. In particular the previous output writer
        # must not keep the two hit tables alive across iterations.
        def encode_chunk(recs):
            nonlocal idx
            Nq = len(recs)
            q_names = [nm for nm, _ in recs]
            aa_list = [protein_to_aa_idx(seq) for _, seq in recs]
            q_aa_lens = np.array([len(a) for a in aa_list], dtype=np.int32)

            te0 = time.perf_counter()
            want_pool = bool(use_dense_prefilter and use_joint_channel)
            sub_spans_bp, n_sub_bp, sq_i, sq_0, sq_1 = build_blastp_subwindow_spans(q_aa_lens) if (want_pool and getattr(models, "fold_manifold", None) is not None) else (None, 0, None, None, None)
            t_accum["t_encode_s"] += time.perf_counter() - te0

            _bp_tok_raw: dict = {}
            def encode():
                start = time.perf_counter()
                if use_joint_channel:
                    _rn_bp = models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner
                    _tm_e = tok_manifold_for_index(models, physical) if getattr(physical, "has_tok_store", False) else None
                    _tk_kw = {"tok_manifold": _tm_e, "tok_out": _bp_tok_raw, "need_tok_query_z": True, "need_tok_codes": False} if (_tm_e is not None and _tm_e.supports_runner(_rn_bp)) else {}
                    result = _rn_bp.encode_aa_list(
                        aa_list, need_pssm=False, need_pooled=want_pool, sub_spans=sub_spans_bp,
                        n_sub_out=n_sub_bp, need_3di_prof=True, need_top2_conf=True, **_tk_kw,
                    )
                else:
                    result = (*(models.acquire_runner() if hasattr(models, 'acquire_runner') else models.runner).encode_aa_list(
                        aa_list, need_pssm=False, need_pooled=want_pool, need_top2_conf=False,
                    ), None)
                t_accum["t_encode_s"] += time.perf_counter() - start
                return result

            idx, (s3_t1, _, cf_l, _, pool_ret, prof_l) = prepare_inputs(
                physical, use_gpu, encode,
                device=dev,
                model=models if use_joint_channel else None,
                profiles=int(num_iterations) > 1, dense=use_dense_prefilter,
            )
            te0 = time.perf_counter()
            sub_info_bp = None
            if isinstance(pool_ret, tuple):
                q_pooled, sub_p_arr, _ = pool_ret
                if n_sub_bp > 0 and sub_p_arr is not None and len(sub_p_arr) == n_sub_bp:
                    sub_cf_arr = np.array([
                        float(cf_l[int(sq_i[wi_s])][int(sq_0[wi_s]):int(sq_1[wi_s])].mean()) if int(sq_1[wi_s]) > int(sq_0[wi_s]) else 0.0
                        for wi_s in range(n_sub_bp)
                    ], dtype=np.float32)
                    sub_info_bp = {
                        "sub_pooled": sub_p_arr,
                        "sub_q_idx": sq_i,
                        "sub_lens": (sq_1 - sq_0).astype(np.int32),
                        "sub_conf": sub_cf_arr,
                    }
            else:
                q_pooled = pool_ret
            s_offsets = np.zeros(Nq + 1, dtype=np.int64)
            if Nq > 0:
                np.cumsum(q_aa_lens, out=s_offsets[1:])
            q_aa_flat = np.concatenate(aa_list) if Nq else np.empty(0, dtype=np.uint8)
            q_3di_flat = np.concatenate(s3_t1) if Nq else np.empty(0, dtype=np.uint8)
            q_3di_prof = np.ascontiguousarray(np.concatenate(prof_l, axis=0), dtype=np.int8) if (prof_l is not None and len(q_aa_flat) > 0) else None
            q_conf_flat = np.concatenate(cf_l) if (use_joint_channel and Nq and len(q_aa_flat) > 0) else np.zeros(len(q_aa_flat), dtype=np.float32)
            del aa_list, s3_t1, cf_l, prof_l, pool_ret
            q_mid_pooled = _bp_tok_raw.get("mid_pooled") if want_pool else None
            q_z_i8_bp = _dm_bp = _dp_bp = None
            if "z_i8" in _bp_tok_raw and len(q_aa_flat) > 0:
                q_z_i8_bp = np.ascontiguousarray(np.concatenate(_bp_tok_raw.pop("z_i8"), axis=0), dtype=np.int8)
                _dm_bp = np.ascontiguousarray(np.concatenate(_bp_tok_raw.pop("q_dm_i8"), axis=0), dtype=np.int8) if "q_dm_i8" in _bp_tok_raw else None
                _dp_bp = np.ascontiguousarray(np.concatenate(_bp_tok_raw.pop("q_dp_i8"), axis=0), dtype=np.int8) if "q_dp_i8" in _bp_tok_raw else None
            _bp_tok_raw.clear()
            t_accum["t_encode_s"] += time.perf_counter() - te0
            return (q_names, q_aa_lens, s_offsets, q_aa_flat, q_3di_flat, q_conf_flat,
                    q_3di_prof, q_pooled, sub_info_bp, q_z_i8_bp, q_mid_pooled, _dm_bp, _dp_bp)

        def run_chunk(encoded, exhausted):
            nonlocal n_queries_total, n_hits_written
            names_in = encoded[0]
            n_queries_total += len(names_in)
            inverse = copies = None
            if xp.cuda is driver:
                from ._execution import shared_protein_columns, physical_protein_rows
                from ._iterative import _TEST_EXCLUDE_SELF_SEEDS_FLAG
                encoded, inverse = shared_protein_columns(encoded, _TEST_EXCLUDE_SELF_SEEDS_FLAG)
                if inverse is not None:
                    copies = np.bincount(inverse)
            (q_names, q_aa_lens, s_offsets, q_aa_flat, q_3di_flat, q_conf_flat,
             q_3di_prof, q_pooled, sub_info_bp, q_z_i8_bp, q_mid_pooled, _dm_bp, _dp_bp) = encoded
            del encoded
            Nq = len(q_names)
            t_accum['n_columns'] = t_accum.get('n_columns', 0) + Nq
            te0 = time.perf_counter()
            _w3_bp = float(getattr(models, "w_3di_max", CALIBRATED_W_3DI_MAX))
            _cc_bp = max(0.1, float(getattr(models, "c_cal", 0.6826)))
            q_alpha_joint = (
                (((_w3_bp / _cc_bp) * np.sqrt(np.clip(q_conf_flat, 0.0, 1.0))).astype(np.float32) if getattr(idx, "t_conf_packed", False) else np.full(len(q_aa_flat), _w3_bp, dtype=np.float32))
                if use_joint_channel else np.zeros(len(q_aa_flat), dtype=np.float32)
            )
            q_alpha_pref = (
                (_w3_bp * np.sqrt(np.clip(q_conf_flat, 0.0, 1.0))).astype(np.float32)
                if use_joint_channel else np.zeros(len(q_aa_flat), dtype=np.float32)
            )
            q_alpha_zero = np.zeros_like(q_alpha_joint)
            q_bias = compute_3di_comp_bias_cpu(s_offsets, q_aa_flat, q_3di_flat, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=q_3di_prof)
            _tm_bp = tok_manifold_for_index(models, idx) if (use_joint_channel and getattr(idx, "has_tok_store", False)) else None
            q_tok_bp = None
            if _tm_bp is not None and q_z_i8_bp is not None:
                q_tok_bp = _tm_bp.build_query_buffers(s_offsets, q_aa_flat, q_conf_flat, q_z_i8_bp, _cc_bp, q_stride=1, q_dm_i8_flat=_dm_bp, q_dp_i8_flat=_dp_bp, in_place_z=True)
            del q_z_i8_bp, _dm_bp, _dp_bp
            t_accum["t_encode_s"] += time.perf_counter() - te0

            q_gpu = None
            if use_gpu and len(q_aa_flat) > 0:
                xp.cuda.set_device(dev.index if dev.index is not None else xp.cuda.current_device())
                q_gpu = {
                    "s_offsets": to_device(s_offsets, dev),
                    "q_aa": to_device(q_aa_flat, dev),
                    "q_3di": to_device(q_3di_flat, dev),
                    "q_alpha": to_device(q_alpha_joint, dev),
                    "q_alpha_pref": to_device(q_alpha_pref, dev),
                    "q_bias": to_device(q_bias, dev),
                }
                if q_3di_prof is not None:
                    q_gpu["q_3di_prof"] = to_device(q_3di_prof, dev)
                if _tm_bp is not None and q_tok_bp is not None:
                    _tm_bp.attach_to_q_gpu(q_gpu, q_tok_bp, dev)

            from ._iterative import (
                MAX_PROFILE_SEEDS,
                build_blastp_round_profiles_columnar,
                default_inclusion_evalue,
                get_block_digests,
                seq_digests_for_arrays,
            )

            n_iters = int(num_iterations)
            inc_ev_eff = default_inclusion_evalue(idx.total_aa, idx.n_targets)
            # Strict -e / -k invariance: when n_iters > 1, Pass 1 retains internal candidates at
            # e_work = max(evalue, inc_ev_eff) and k_work = max(max_target_seqs, 500) so seed selection,
            # profiles, floors, and every shared hit's E-value are 100% independent of -e and -k!
            e_work = max(float(evalue), 10.0, float(inc_ev_eff)) if (n_iters > 1 and use_joint_channel and q_3di_prof is not None) else float(evalue)
            k_work = max(int(idx.n_targets), 1)
            multi_block = len(idx.blocks) > 1
            all_nm_full = tuple(target_names(b) for b in idx.blocks)
            dense_cache_p1: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            requests = (_TraceRequests(models.rvq_cb) if use_gpu and not multi_block and n_iters > 1
                        and use_joint_channel and q_3di_prof is not None else None)

            def _exec_bp_pass(
                p_names, p_lens, p_off, p_aa, p_3di, p_al_j, p_al_p, p_al_z, p_bias,
                p_pooled, p_gpu, p_prof, p_sub_info, prev_by_bi=None, dense_by_bi=None, save_dense: bool = False, pass2_joint_only: bool = False, skip_by_bi=None, k_prune: int | None = None, p_tok=None, p_fold_aa_lens=None, p_fold_conf=None, p_mid_pooled=None, terminal=None, p_copies=None,
            ):
                p_parts = []
                if not multi_block:
                    p_prev = prev_by_bi.get(0) if prev_by_bi is not None else None
                    d_out = [] if save_dense else None
                    bh = _blastp_chunk_against_block(
                        p_names, p_lens, p_off, p_aa, p_3di, p_al_j, p_al_p, p_al_z, p_bias,
                        p_pooled, idx.blocks[0], idx, models, e_work, k_work,
                        use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev, p_gpu, use_gpu, t_accum,
                        q_3di_prof=p_prof, sub_info=p_sub_info,
                        prev_survivors=p_prev,
                        cached_dense=(dense_by_bi.get(0) if dense_by_bi is not None else None),
                        dense_out_cache=d_out,
                        pass2_joint_only=pass2_joint_only,
                        skip_keys=(skip_by_bi.get(0) if skip_by_bi is not None else None), requests=requests,
                        k_prune=k_prune,
                        retain_postings=isinstance(target_index, ParallaxIndex) or not exhausted,
                        q_tok_p3=p_tok,
                        q_fold_aa_lens=p_fold_aa_lens,
                        q_fold_conf_override=p_fold_conf,
                        q_mid_pooled=p_mid_pooled,
                        k_cert=int(max_target_seqs),
                        seed_ev_cert=(float(inc_ev_eff) if (n_iters > 1 and save_dense) else 0.0),
                        cert_mult=(float(n_iters) if (n_iters > 1 and save_dense) else 1.0),
                        terminal=terminal, copies=p_copies,
                    )
                    if save_dense and d_out:
                        dense_cache_p1[0] = d_out[0]
                    if bh is not None:
                        p_parts.append((0, bh))
                else:
                    t_mp0 = time.perf_counter()
                    win_q_idx = np.nonzero(p_lens >= 3)[0].astype(np.int32)
                    W_bp = len(win_q_idx)
                    win_q_off = np.zeros(W_bp, dtype=np.int32)
                    win_q_len = p_lens[win_q_idx].astype(np.int32)
                    k_sp_init = min(idx.n_targets, SPARSE_TOP_K)
                    k_sp_g = _sparse_ext_cap(idx.n_targets)
                    k_nb_g = min(idx.n_targets, SPARSE_TOP_K)
                    k_dn_g = min(idx.n_targets, 2 * SPARSE_TOP_K)
                    vf = np.nonzero(np.linalg.norm(p_pooled, axis=1) > 1e-6)[0] if (use_dense_prefilter and use_joint_channel and p_pooled is not None and len(p_pooled) > 0) else np.empty(0, dtype=np.int64)
                    has_sw = bool(dense_by_bi is None and use_dense_prefilter and use_joint_channel and getattr(models, "fold_manifold", None) is not None and p_sub_info is not None and len(p_sub_info.get("sub_pooled", ())) > 0)
                    if has_sw:
                        sub_q_arr = p_sub_info["sub_q_idx"].astype(np.int32)
                        _, inv_q, sw_counts = np.unique(sub_q_arr, return_inverse=True, return_counts=True)
                        k_per_q = np.minimum(idx.n_targets, np.maximum(8, np.minimum(SPARSE_TOP_K, (2 * SPARSE_TOP_K) // np.maximum(1, sw_counts))))
                        k_per_sub = k_per_q[inv_q]
                        k_sw_max = int(k_per_sub.max()) if len(k_per_sub) else 0
                    else:
                        sub_q_arr = None; k_per_sub = None; k_sw_max = 0
                    _sp_g = choose_block_seed_params(idx.total_aa)
                    sparse, dense, dense_mid = BlockTopK(k_sp_g), BlockTopK(k_dn_g), BlockTopK(k_dn_g)
                    subwindows = BlockTopK(k_sw_max)
                    nb_sparse = BlockTopK(k_nb_g)
                    _ban_g = _get_ban_masks(idx, dev if use_gpu else None, models)
                    for blk, t_gpu_b in _stream.staged_blocks(idx, dev if use_gpu else None, models):
                        ugb = use_gpu and (t_gpu_b is not None) and (p_gpu is not None)
                        csr_g_b = blk.get_gpu_csr(dev, seed_params=_sp_g, ban_masks=_ban_g, store=t_gpu_b, models=models, retain=False) if ugb else None
                        if W_bp > 0 and blk.n_targets > 0:
                            ct_b, cs_b = _block_prefilter(
                                blk, models, (win_q_idx, win_q_off, win_q_len),
                                (p_off, p_aa, p_3di, p_al_p if use_joint_channel else p_al_z, p_bias),
                                min(blk.n_targets, k_sp_g), not pass2_joint_only, use_joint_channel, 1,
                                csr_g_b, p_gpu, t_gpu_b, host=prefilter_unified_fast,
                                seed_params=_sp_g, ban_masks=_ban_g, q_3di_prof=p_prof,
                            )
                            sparse.add(blk.block_id, ct_b, cs_b)
                            del ct_b, cs_b
                            if use_joint_channel and p_prof is not None:
                                _nbi_b, _nbs_b = _block_prefilter(
                                    blk, models, (win_q_idx, win_q_off, win_q_len),
                                    (p_off, p_aa, p_3di, p_al_p, p_bias),
                                    min(blk.n_targets, k_nb_g), False, True, 1,
                                    csr_g_b, p_gpu, t_gpu_b, host=prefilter_unified_fast,
                                    seed_params=_sp_g, ban_masks=_ban_g, q_3di_prof=p_prof, nb_only=True,
                                )
                                nb_sparse.add(blk.block_id, _nbi_b, _nbs_b)
                                del _nbi_b, _nbs_b
                        _fm_raw = getattr(models, "fold_manifold", None)
                        fm_b = _fm_raw if (use_joint_channel and use_dense_prefilter and _fm_raw is not None and _fm_raw.supports_block(blk)) else None
                        if len(vf) > 0 and blk.n_targets > 0:
                            if fm_b is not None:
                                di_b, ds_b = fm_b.dense_topk_blastp(p_pooled[vf], blk, min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                                _fmm_mb = getattr(models, "fold_manifold_mid", None)
                                _mv_mb = blk.get_mid_view(_fmm_mb) if (_fmm_mb is not None and hasattr(blk, "get_mid_view")) else None
                                if _mv_mb is not None and p_mid_pooled is not None and len(p_mid_pooled) == len(p_pooled):
                                    mi_b, ms_b = _fmm_mb.dense_topk_blastp(p_mid_pooled[vf], _mv_mb, min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                                    dense_mid.add(blk.block_id, mi_b, ms_b)
                                    del mi_b, ms_b
                            else:
                                q_sub = p_pooled[vf] - blk.t_emb_mean[None, :]
                                q_sub /= np.maximum(1e-8, np.linalg.norm(q_sub, axis=1, keepdims=True))
                                di_b, ds_b = blk.dense_topk(q_sub, min(blk.n_targets, k_dn_g), device=dev, return_scores=True)
                            dense.add(blk.block_id, di_b, ds_b)
                            del di_b, ds_b
                        if has_sw and fm_b is not None and k_sw_max > 0 and blk.n_targets > 0:
                            si_b, ss_b = fm_b.dense_topk_blastp(p_sub_info["sub_pooled"], blk, min(blk.n_targets, k_sw_max), device=dev, return_scores=True)
                            subwindows.add(blk.block_id, si_b, ss_b)
                            del si_b, ss_b
                        blk._clear_buffers()
                        del t_gpu_b, csr_g_b
                    _q_tau_g = compute_tau_batch_cpu(p_off, p_aa, True)
                    g_sp_b, g_sp_t = sparse.result()
                    g_dn_b, g_dn_t = dense.result()
                    g_dnm_b, g_dnm_t = dense_mid.result()
                    g_sw_b, g_sw_t = subwindows.result()
                    g_nb_b, g_nb_t = nb_sparse.result()
                    if g_sp_t.size > 0 and g_sp_t.shape[1] > k_sp_init and np.any(g_sp_t[:, k_sp_init - 1] >= 0):
                        _ce_p, _cj_p = models.cal_evo_blastp, models.cal_joint_blastp
                        _fm_p = getattr(models, "fold_manifold", None)
                        _hfm_p = bool(use_joint_channel and use_dense_prefilter and _fm_p is not None and all(_fm_p.supports_block(_b0) for _b0 in idx.blocks))
                        _bonf_p = _fm_p.corrob_cal(True)[2] if _hfm_p else max(1.0, min(2.0, float(getattr(models, "m_eff_blastp", 2.0)) if use_joint_channel else 1.0))
                        _ext_thr_p = min(e_work, 1e-3)
                        def _eval_sat_bp(sat_w, sat_b, sat_t):
                            _bind_dp_confidence(models, idx, dev if use_gpu else None)
                            out_n = np.zeros(len(sat_w), dtype=bool)
                            for _bi in np.unique(sat_b):
                                _bi_i = int(_bi)
                                if _bi_i < 0: continue
                                _sel = np.nonzero(sat_b == _bi_i)[0]
                                _w_s = sat_w[_sel]; _t_s = sat_t[_sel].astype(np.int32)
                                _q_s = win_q_idx[_w_s].astype(np.int32)
                                _o_s = np.zeros(len(_q_s), dtype=np.int32)
                                _l_s = p_lens[_q_s].astype(np.int32)
                                _blk_s = idx.blocks[_bi_i]
                                _ha_s, _tg_s = selected_arrays(_blk_s, dev if use_gpu else None, _t_s, models=models)
                                if use_gpu and (_tg_s is not None) and (p_gpu is not None):
                                    _se_s, _sj_s = fsw3_dual_score_batch_cuda(
                                        _q_s, _t_s, _o_s, _l_s, p_gpu, _tg_s, models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                                        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, use_joint_channel,
                                        go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0, q_stride=1,
                                    )
                                else:
                                    _se_s, _sj_s = fsw3_dual_score_batch_cpu(
                                        _q_s, _t_s, _o_s, _l_s, p_off, p_aa, p_3di,
                                        p_al_j if use_joint_channel else p_al_z, p_bias,
                                        _ha_s["t_offsets"], _ha_s["t_aa"], _ha_s["t_3di"], _ha_s["t_rvq"], _ha_s["t_bias"],
                                        models.rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
                                        CALIBRATED_GO, CALIBRATED_GE, 500.0, -500.0, False, use_joint_channel,
                                        q_stride=1, q_3di_prof_flat=p_prof, go_j=CALIBRATED_GO_J, ge_j=CALIBRATED_GE_J, fs_j=500.0,
                                        q_tok_p3=(p_tok if getattr(idx, "has_tok_store", False) else None),
                                        t_tok_p3=(_ha_s if getattr(idx, "has_tok_store", False) else None),
                                    )
                                _tau_bp_s = np.maximum(_q_tau_g[_q_s], _blk_s.get_target_tau()[_t_s]) if getattr(idx, "has_tok_store", False) else _q_tau_g[_q_s]
                                _inv_s = 1.0 / np.sqrt(np.maximum(1.0, _tau_bp_s))
                                _ae_s = compute_pair_areas_batch_numba(_q_s, _t_s, p_lens, _ha_s["t_offsets"], float(idx.total_aa), idx.n_targets, _ce_p.K0, _ce_p.h_entropy, True)
                                _ev_s = clamped_exp_evalue(_bonf_p * _ce_p.K0 * _ae_s, (_ce_p.lam0 * _inv_s) * _se_s)
                                if use_joint_channel:
                                    _aj_s = compute_pair_areas_batch_numba(_q_s, _t_s, p_lens, _ha_s["t_offsets"], float(idx.total_aa), idx.n_targets, _cj_p.K0, _cj_p.h_entropy, True)
                                    _tm_sat_p = tok_manifold_for_index(models, idx)
                                    _lj_p = _cj_p.lam0 * (_tm_sat_p.gapped_lam_scale if (getattr(idx, 'has_tok_store', False) and _tm_sat_p is not None) else 1.0)
                                    _ev_s = np.minimum(_ev_s, clamped_exp_evalue(_bonf_p * _cj_p.K0 * _aj_s, (_lj_p * _inv_s) * _sj_s))
                                out_n[_sel] = _ev_s <= _ext_thr_p
                                _blk_s._clear_buffers()
                            return out_n
                        g_sp_b, g_sp_t = _apply_multiblock_adaptive_extension(g_sp_b, g_sp_t, k_sp_init, _eval_sat_bp)
                    t_accum["t_prefilter_s"] += time.perf_counter() - t_mp0
                    for bi, blk in enumerate(idx.blocks):
                        pq_l, pt_l = [], []
                        dn_q_b, dn_t_b = [], []
                        if g_sp_b.size > 0:
                            m_sp = (g_sp_b == bi) & (g_sp_t >= 0)
                            if m_sp.any():
                                wi_s, _ = np.nonzero(m_sp)
                                pq_l.append(win_q_idx[wi_s].astype(np.int32)); pt_l.append(g_sp_t[m_sp].astype(np.int32))
                        if dense_by_bi is not None:
                            cd_b = dense_by_bi.get(bi)
                            if cd_b is not None and len(cd_b[0]) > 0:
                                pq_l.append(cd_b[0]); pt_l.append(cd_b[1])
                        if g_dn_b.size > 0:
                            m_dn = (g_dn_b == bi) & (g_dn_t >= 0)
                            if m_dn.any():
                                wi_d, _ = np.nonzero(m_dn)
                                dq_v = vf[wi_d].astype(np.int32); dt_v = g_dn_t[m_dn].astype(np.int32)
                                pq_l.append(dq_v); pt_l.append(dt_v)
                                if save_dense:
                                    dn_q_b.append(dq_v); dn_t_b.append(dt_v)
                        if g_dnm_b.size > 0:
                            m_dnm = (g_dnm_b == bi) & (g_dnm_t >= 0)
                            if m_dnm.any():
                                wi_dm, _ = np.nonzero(m_dnm)
                                dqm_v = vf[wi_dm].astype(np.int32); dtm_v = g_dnm_t[m_dnm].astype(np.int32)
                                pq_l.append(dqm_v); pt_l.append(dtm_v)
                                if save_dense:
                                    dn_q_b.append(dqm_v); dn_t_b.append(dtm_v)
                        if dense_by_bi is None:
                            if g_sw_b.size > 0:
                                col_idx = np.arange(g_sw_b.shape[1], dtype=np.int32)[None, :]
                                m_sw = (g_sw_b == bi) & (g_sw_t >= 0) & (col_idx < k_per_sub[:, None])
                                if m_sw.any():
                                    wi_w, _ = np.nonzero(m_sw)
                                    sq_v = sub_q_arr[wi_w].astype(np.int32); st_v = g_sw_t[m_sw].astype(np.int32)
                                    pq_l.append(sq_v); pt_l.append(st_v)
                                    if save_dense:
                                        dn_q_b.append(sq_v); dn_t_b.append(st_v)
                            if save_dense and dn_q_b:
                                dense_cache_p1[bi] = (np.concatenate(dn_q_b), np.concatenate(dn_t_b))
                        if g_nb_b.size > 0:
                            m_nb = (g_nb_b == bi) & (g_nb_t >= 0)
                            if m_nb.any():
                                wi_nb, _ = np.nonzero(m_nb)
                                pq_l.append(win_q_idx[wi_nb].astype(np.int32)); pt_l.append(g_nb_t[m_nb].astype(np.int32))
                        if prev_by_bi is not None and bi in prev_by_bi:
                            pq_l.append(prev_by_bi[bi][0])
                            pt_l.append(prev_by_bi[bi][1])
                        if not pq_l:
                            continue
                        pq_b = np.concatenate(pq_l); pt_b = np.concatenate(pt_l)
                        if use_gpu and xp.cuda is driver:
                            pairs = _stream.unique_pairs(pq_b, pt_b, None, dev)
                        else:
                            keep = _stream.unique_rows((pq_b, pt_b), dev if use_gpu else None)
                            pairs = (pq_b[keep], pt_b[keep])
                        del pq_b, pt_b, pq_l, pt_l
                        bh = _blastp_chunk_against_block(
                            p_names, p_lens, p_off, p_aa, p_3di, p_al_j, p_al_p, p_al_z, p_bias,
                            p_pooled, blk, idx, models, e_work, k_work,
                            use_joint_channel, use_dense_prefilter, use_layer2_comp, use_layer3_rev, p_gpu, use_gpu, t_accum,
                            q_3di_prof=p_prof, sub_info=p_sub_info,
                            preselected=pairs, preselected_tau=_q_tau_g,
                            pass2_joint_only=pass2_joint_only,
                            skip_keys=(skip_by_bi.get(bi) if skip_by_bi is not None else None),
                            q_tok_p3=p_tok,
                            q_fold_aa_lens=p_fold_aa_lens,
                            q_fold_conf_override=p_fold_conf,
                            q_mid_pooled=p_mid_pooled,
                            k_cert=int(max_target_seqs),
                            seed_ev_cert=(float(inc_ev_eff) if (n_iters > 1 and save_dense) else 0.0),
                            cert_mult=(float(n_iters) if (n_iters > 1 and save_dense) else 1.0),
                            terminal=terminal, copies=p_copies,
                        )
                        if bh is not None:
                            p_parts.append((bi, bh))
                        del pairs, bh
                        blk.release_transient()
                if not p_parts:
                    return None
                if len(p_parts) == 1:
                    bi0, (fpq_r, fpt_r, fev_r, fbs_r, tb_r, fsl_r, nm0) = p_parts[0]
                    bid_r = np.full(len(fpq_r), bi0, dtype=np.int32)
                    return fpq_r, bid_r, fpt_r, fev_r, fbs_r, tb_r, fsl_r, all_nm_full
                return _assemble_protein_blocks(p_parts, all_nm_full, len(p_names), k_work)

            pass1_res = _exec_bp_pass(
                q_names, q_aa_lens, s_offsets, q_aa_flat, q_3di_flat, q_alpha_joint, q_alpha_pref, q_alpha_zero, q_bias,
                q_pooled, q_gpu, q_3di_prof, sub_info_bp, save_dense=(n_iters > 1),
                k_prune=(int(max_target_seqs) if (n_iters == 1 and not use_layer2_comp) else None),
                p_tok=q_tok_bp,
                p_mid_pooled=q_mid_pooled,
                p_copies=copies,
            )
            sorted_names = False
            if pass1_res is not None:
                fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl, all_names = pass1_res
                if n_iters > 1 and use_joint_channel and q_3di_prof is not None and len(fpq) > 0:
                    blk_digs = [get_block_digests(b) for b in idx.blocks]
                    q_digs_u64 = seq_digests_for_arrays(s_offsets, q_aa_flat)
                    r1_fpq, r1_bid, r1_fpt, r1_ev, r1_bs, r1_tb, r1_sl = (
                        fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl
                    )
                    cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl = (
                        fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl
                    )
                    seed_guar_by_q = [{} for _ in range(Nq)] if n_iters > 2 else None
                    # A working copy is needed only between refinement rounds.
                    q_3di_cur = q_3di_flat.copy() if n_iters > 2 else q_3di_flat
                    q_prof_cur = q_3di_prof.copy() if n_iters > 2 else q_3di_prof
                    q_bias_cur = q_bias.copy() if n_iters > 2 else q_bias
                    prev_seed_sigs = [b"" for _ in range(Nq)] if n_iters > 2 else None
                    active_cand = list(range(Nq))
                    _rvq_lut_it = rvq_conf_scale_lut(getattr(models, "c_cal", None), getattr(idx, "t_conf_packed", False))

                    def _match_bp_locus(tb_row, q_loci):
                        if len(q_loci) == 1:
                            return 0
                        lo_h, hi_h = int(tb_row[0]), int(tb_row[1]) + 1
                        best_li = -1; best_ov = 0
                        for li_m, loc_m in enumerate(q_loci):
                            ov = min(hi_h, int(loc_m["q_hi"])) - max(lo_h, int(loc_m["q_lo"]))
                            if ov > best_ov:
                                best_ov = ov; best_li = li_m
                        return best_li

                    q_gpu_cur = q_gpu
                    q_tok_cur = (
                        {**q_tok_bp, "q_z_i8": q_tok_bp["q_z_i8"].copy(), "q_phi_u8": q_tok_bp["q_phi_u8"].copy(), "q_tok_bias_u8": q_tok_bp["q_tok_bias_u8"].copy(), **({"q_dm_i8": q_tok_bp["q_dm_i8"].copy(), "q_dp_i8": q_tok_bp["q_dp_i8"].copy()} if "q_dm_i8" in q_tok_bp else {}), **({"q_dm_raw_i8": q_tok_bp["q_dm_raw_i8"].copy(), "q_dp_raw_i8": q_tok_bp["q_dp_raw_i8"].copy()} if "q_dm_raw_i8" in q_tok_bp else {})}
                        if (q_tok_bp is not None and n_iters > 2) else q_tok_bp
                    )
                    for _it in range(2, n_iters + 1):
                        prof_round = build_blastp_round_profiles_columnar(
                            active_cand, q_names, cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, all_nm_full,
                            k_work, prev_seed_sigs,
                            s_offsets, q_aa_flat, q_3di_flat, q_3di_prof, q_conf_flat, q_alpha_joint,
                            q_bias_cur, q_prof_cur, q_3di_cur,
                            idx, models, inc_ev_eff, n_iters, _rvq_lut_it, seed_guar_by_q, q_digs_u64,
                            q_gpu=q_gpu_cur, use_gpu=use_gpu, use_dense_prefilter=use_dense_prefilter, requests=requests, q_tok_p3=q_tok_cur, q_tok_orig=q_tok_bp, q_pooled_orig=q_pooled, q_mid_pooled_orig=q_mid_pooled,
                        )
                        if prof_round is None:
                            break
                        ref_q = prof_round["refined_q"]
                        Na = len(ref_q)
                        act_names = [q_names[qi] for qi in ref_q]
                        act_lens = prof_round["act_lens"]
                        act_off = prof_round["act_off"]
                        act_aa = np.concatenate([q_aa_flat[s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q])
                        act_3di = prof_round["act_3di"]
                        act_prof = prof_round["act_prof"]
                        act_al_j = np.concatenate([q_alpha_joint[s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q])
                        act_al_p = np.concatenate([q_alpha_pref[s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q])
                        act_al_z = np.zeros_like(act_al_j)
                        act_bias = compute_3di_comp_bias_cpu(act_off, act_aa, act_3di, MAT3DI_NATS, q_stride=1, q_3di_prof_flat=act_prof)

                        if _it < n_iters:
                            for ai_u, qi_u in enumerate(ref_q):
                                s0_u, s1_u = int(s_offsets[qi_u]), int(s_offsets[qi_u + 1])
                                a0_u, a1_u = int(act_off[ai_u]), int(act_off[ai_u + 1])
                                q_3di_cur[s0_u:s1_u] = act_3di[a0_u:a1_u]
                                q_prof_cur[s0_u:s1_u] = act_prof[a0_u:a1_u]
                                q_bias_cur[s0_u:s1_u] = act_bias[a0_u:a1_u]
                        if _it < n_iters and use_gpu and q_gpu_cur is not None:
                            q_gpu_cur = {
                                **q_gpu_cur,
                                "q_3di": to_device(q_3di_cur, dev),
                                "q_3di_prof": to_device(q_prof_cur, dev),
                                "q_bias": to_device(q_bias_cur, dev),
                            }

                        qi_to_ai_arr = np.full(Nq, -1, dtype=np.int32)
                        for ai_m, qi_m in enumerate(ref_q):
                            qi_to_ai_arr[qi_m] = ai_m
                        act_dense_by_bi: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                        for bi_d, (dq_d, dt_d) in dense_cache_p1.items():
                            ai_mapped = qi_to_ai_arr[dq_d]
                            m_keep = ai_mapped >= 0
                            if np.any(m_keep):
                                act_dense_by_bi[bi_d] = (ai_mapped[m_keep], dt_d[m_keep])

                        if _it == n_iters:
                            dense_cache_p1.clear()
                            seed_guar_by_q = None
                        act_tok_bp = prof_round.get("act_tok")
                        if act_tok_bp is None and _tm_bp is not None and q_tok_bp is not None and len(act_aa) > 0:
                            act_tok_bp = {
                                **q_tok_bp,
                                "q_z_i8": np.concatenate([q_tok_bp["q_z_i8"][s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q], axis=0),
                                "q_phi_u8": np.concatenate([q_tok_bp["q_phi_u8"][s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q], axis=0),
                                "q_tok_bias_u8": np.concatenate([q_tok_bp["q_tok_bias_u8"][s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q], axis=0),
                                **(
                                    {
                                        "q_dm_i8": np.concatenate([q_tok_bp["q_dm_i8"][s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q], axis=0),
                                        "q_dp_i8": np.concatenate([q_tok_bp["q_dp_i8"][s_offsets[qi]:s_offsets[qi + 1]] for qi in ref_q], axis=0),
                                    }
                                    if ("q_dm_i8" in q_tok_bp and "q_dp_i8" in q_tok_bp) else {}
                                ),
                            }
                        if _it < n_iters and act_tok_bp is not None and q_tok_cur is not None:
                            for ai_u, qi_u in enumerate(ref_q):
                                s0_u, s1_u = int(s_offsets[qi_u]), int(s_offsets[qi_u + 1])
                                a0_u, a1_u = int(act_off[ai_u]), int(act_off[ai_u + 1])
                                q_tok_cur["q_z_i8"][s0_u:s1_u] = act_tok_bp["q_z_i8"][a0_u:a1_u]
                                q_tok_cur["q_phi_u8"][s0_u:s1_u] = act_tok_bp["q_phi_u8"][a0_u:a1_u]
                                q_tok_cur["q_tok_bias_u8"][s0_u:s1_u] = act_tok_bp["q_tok_bias_u8"][a0_u:a1_u]
                            if use_gpu and q_gpu_cur is not None and _tm_bp is not None:
                                _tm_bp.attach_to_q_gpu(q_gpu_cur, q_tok_cur, dev)
                        act_pooled = prof_round.get('act_pooled')
                        if act_pooled is None:
                            act_pooled = q_pooled[ref_q] if (q_pooled is not None and len(q_pooled) == Nq) else None
                        act_mid_pooled = prof_round.get('act_mid_pooled')
                        if act_mid_pooled is None:
                            act_mid_pooled = q_mid_pooled[ref_q] if (q_mid_pooled is not None and len(q_mid_pooled) == Nq) else None
                        act_fold_len = prof_round.get('act_fold_aa_len')
                        act_fold_cf = prof_round.get('act_fold_conf')
                        if _it == n_iters and float(evalue) < e_work:
                            same = cur_fpq is r1_fpq
                            pass1_res = _terminal_storage(pass1_res, float(evalue), n_iters)
                            prior = (pass1_res if same else _terminal_storage(
                                (cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl),
                                float(evalue), n_iters,
                            ))
                            del fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl
                            r1_fpq, r1_bid, r1_fpt, r1_ev, r1_bs, r1_tb, r1_sl = pass1_res[:7]
                            cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl = prior[:7]
                            del prior
                        need_ov = (prof_round['loci_by_ai'].counts != 1) if requests is not None else None
                        if requests is not None and np.any(need_ov):
                            by_query = np.zeros(Nq, dtype=bool)
                            by_query[ref_q] = need_ov
                            requests.fill(r1_tb, np.flatnonzero(by_query[r1_fpq]))
                        _shared_dm_dp = (
                            (q_gpu["q_dm_i8"], q_gpu["q_dp_i8"])
                            if (q_gpu is not None and len(ref_q) == Nq and "q_dm_i8" in q_gpu and "q_dp_i8" in q_gpu)
                            else None
                        )
                        if _it == n_iters:
                            if q_gpu is not None:
                                if requests is None:
                                    q_gpu.clear()
                                q_gpu = None
                            del q_3di_flat, q_3di_cur, q_3di_prof, q_prof_cur, q_conf_flat
                            del q_bias, q_bias_cur, q_alpha_joint, q_alpha_pref, q_alpha_zero
                            del q_aa_flat, q_pooled, q_mid_pooled, sub_info_bp, q_tok_bp, q_tok_cur
                            q_gpu_cur = None
                        act_gpu = None
                        if use_gpu and len(act_aa) > 0:
                            act_gpu = {
                                "s_offsets": to_device(act_off, dev),
                                "q_aa": to_device(act_aa, dev),
                                "q_3di": to_device(act_3di, dev),
                                "q_alpha": to_device(act_al_j, dev),
                                "q_alpha_pref": to_device(act_al_p, dev),
                                "q_bias": to_device(act_bias, dev),
                                "q_3di_prof": to_device(act_prof, dev),
                            }
                            if _shared_dm_dp is not None:
                                act_gpu["q_dm_i8"], act_gpu["q_dp_i8"] = _shared_dm_dp
                            if _tm_bp is not None and act_tok_bp is not None:
                                _tm_bp.attach_to_q_gpu(act_gpu, act_tok_bp, dev, reuse_dm_dp=(_shared_dm_dp is not None))
                        del _shared_dm_dp
                        _act_step = prof_round.get("act_step_info")
                        _prev_surv = prof_round["prev_surv_by_bi"]
                        _skip_keys = prof_round.get("skip_keys_by_bi")
                        if _it == n_iters and isinstance(act_tok_bp, dict):
                            act_tok_bp.pop("q_dm_raw_i8", None)
                            act_tok_bp.pop("q_dp_raw_i8", None)
                        pr_res = _exec_bp_pass(
                            act_names, act_lens, act_off, act_aa, act_3di, act_al_j, act_al_p, act_al_z, act_bias,
                            act_pooled, act_gpu, act_prof, _act_step,
                            prev_by_bi=_prev_surv,
                            dense_by_bi=act_dense_by_bi,
                            save_dense=False,
                            pass2_joint_only=True,
                            skip_by_bi=_skip_keys,
                            k_prune=None,
                            p_tok=act_tok_bp,
                            p_fold_aa_lens=act_fold_len,
                            p_fold_conf=act_fold_cf,
                            p_mid_pooled=act_mid_pooled,
                            p_copies=None if copies is None else copies[ref_q],
                            terminal=(float(evalue), n_iters) if _it == n_iters else None,
                        )
                        if requests is not None and pr_res is not None and np.any(need_ov):
                            requests.fill(pr_res[5], np.flatnonzero(need_ov[pr_res[0]]))
                        del act_gpu, act_dense_by_bi, act_aa, act_3di, act_prof, act_tok_bp
                        del act_al_j, act_al_p, act_al_z, act_bias, act_pooled
                        from ._host_arrays import merge_profile_hits_fast
                        final_names = all_names[0] if _it == n_iters and not multi_block else None
                        merged = merge_profile_hits_fast(
                            pass1_res, (cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl),
                            pr_res, qi_to_ai_arr, prof_round, blk_digs, n_iters, e_work, k_work, final_names,
                        )
                        if merged is not None:
                            sorted_names = final_names is not None
                            cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl = merged
                            del pr_res, prof_round, merged
                            if requests is not None and _it < n_iters:
                                requests.retire(r1_tb, cur_tb)
                            active_cand = ref_q
                            continue
                        if requests is not None:
                            requests.fill(r1_tb)
                            requests.fill(cur_tb)
                            if pr_res is not None:
                                requests.fill(pr_res[5])
                            requests.sources.pop(1, None)

                        loci_by_ai = [prof_round["loci_by_ai"].rows(i) for i in range(len(ref_q))]
                        self_dig_by_ai = prof_round["self_dig_by_ai"]
                        n_rd_f = float(n_iters)
                        ref_q_arr = np.array(ref_q, dtype=np.int32)
                        qi_to_ai_m = np.full(Nq, -1, dtype=np.int32)
                        qi_to_ai_m[ref_q_arr] = np.arange(Na, dtype=np.int32)

                        n_loci_ai = np.array([len(ql) for ql in loci_by_ai], dtype=np.int32)
                        gfl0_ai = np.array([float(ql[0]["guarantor_floor"]) for ql in loci_by_ai], dtype=np.float64)
                        all_sdigs_by_ai = [set().union(*(loc["seed_digests"] for loc in ql)) | {sd} for ql, sd in zip(loci_by_ai, self_dig_by_ai)]
                        blk_h0 = [d[0] for d in blk_digs]; blk_h1 = [d[1] for d in blk_digs]

                        # Vectorized O((N+S) log S) seed/self digest check via packed (ai, h0_low32) pre-filter + exact 128-bit verification!
                        s_ai_l, s_h0_l, s_h1_l = [], [], []
                        for ai_s, sset in enumerate(all_sdigs_by_ai):
                            for h0_v, h1_v in sset:
                                s_ai_l.append(ai_s); s_h0_l.append(h0_v); s_h1_l.append(h1_v)
                        s_ai_arr = np.array(s_ai_l, dtype=np.uint64)
                        s_h0_arr = np.array(s_h0_l, dtype=np.uint64)
                        s_h1_arr = np.array(s_h1_l, dtype=np.uint64)
                        s_key64 = (s_ai_arr << np.uint64(40)) ^ (s_h0_arr & np.uint64(0xFFFFFFFFFF))
                        s_ord = np.argsort(s_key64)
                        s_key64_s = s_key64[s_ord]; s_h0_s = s_h0_arr[s_ord]; s_h1_s = s_h1_arr[s_ord]
                        n_sk = len(s_key64_s)

                        def _vec_is_seed_or_self(ai_vec: np.ndarray, bid_vec: np.ndarray, tid_vec: np.ndarray) -> np.ndarray:
                            out_m = np.zeros(len(ai_vec), dtype=bool)
                            if n_sk == 0 or len(ai_vec) == 0:
                                return out_m
                            if len(blk_h0) == 1:
                                h0_v = blk_h0[0][tid_vec]; h1_v = blk_h1[0][tid_vec]
                            else:
                                h0_v = np.empty(len(ai_vec), dtype=np.uint64); h1_v = np.empty(len(ai_vec), dtype=np.uint64)
                                for bi_x in range(len(blk_h0)):
                                    mb = (bid_vec == bi_x)
                                    if np.any(mb):
                                        h0_v[mb] = blk_h0[bi_x][tid_vec[mb]]; h1_v[mb] = blk_h1[bi_x][tid_vec[mb]]
                            q_k64 = (ai_vec.astype(np.uint64) << np.uint64(40)) ^ (h0_v & np.uint64(0xFFFFFFFFFF))
                            pos = np.searchsorted(s_key64_s, q_k64)
                            cand = (pos < n_sk) & (s_key64_s[np.minimum(pos, n_sk - 1)] == q_k64)
                            if np.any(cand):
                                ci_idx = np.nonzero(cand)[0]
                                for r_i in ci_idx.tolist():
                                    if (int(h0_v[r_i]), int(h1_v[r_i])) in all_sdigs_by_ai[int(ai_vec[r_i])]:
                                        out_m[r_i] = True
                            return out_m

                        # Keep converged queries' current-round rows untouched; rebuild ONLY refined queries from r1 + this round!
                        conv_mask = (qi_to_ai_m[cur_fpq] < 0)
                        cv_q = cur_fpq[conv_mask]; cv_b = cur_bid[conv_mask]; cv_t = cur_fpt[conv_mask]
                        cv_e = cur_ev[conv_mask]; cv_s = cur_bs[conv_mask]; cv_tb = cur_tb[conv_mask]; cv_sl = cur_sl[conv_mask]

                        r1_ai = qi_to_ai_m[r1_fpq]
                        r1_ref_idx = np.nonzero(r1_ai >= 0)[0]
                        if len(r1_ref_idx) > 0:
                            r1_keep_ref = np.ones(len(r1_ref_idx), dtype=bool)
                            r1_ev_ref = r1_ev[r1_ref_idx].copy()
                            ref_ai_v = r1_ai[r1_ref_idx]
                            is_ss_r1 = _vec_is_seed_or_self(ref_ai_v, r1_bid[r1_ref_idx], r1_fpt[r1_ref_idx])
                            non_ss_loc = np.nonzero(~is_ss_r1)[0]
                            if len(non_ss_loc) > 0:
                                single_loc = (n_loci_ai[ref_ai_v[non_ss_loc]] == 1)
                                sl_loc = non_ss_loc[single_loc]
                                if len(sl_loc) > 0:
                                    ev1_sl = np.minimum(1e300, r1_ev_ref[sl_loc] * n_rd_f)
                                    ok_sl = ev1_sl <= e_work
                                    r1_ev_ref[sl_loc[ok_sl]] = ev1_sl[ok_sl]
                                    r1_keep_ref[sl_loc[~ok_sl]] = False
                                ml_loc = non_ss_loc[~single_loc]
                                for li_loc in ml_loc.tolist():
                                    ri_1 = int(r1_ref_idx[li_loc])
                                    ai_1 = int(ref_ai_v[li_loc])
                                    if _match_bp_locus(r1_tb[ri_1], loci_by_ai[ai_1]) >= 0:
                                        ev1_a = min(1e300, float(r1_ev_ref[li_loc]) * n_rd_f)
                                        if ev1_a <= e_work:
                                            r1_ev_ref[li_loc] = ev1_a
                                        else:
                                            r1_keep_ref[li_loc] = False
                            rk_idx = r1_ref_idx[r1_keep_ref]
                            if len(cv_q) > 0 and len(rk_idx) > 0:
                                p1_q = np.concatenate([cv_q, r1_fpq[rk_idx]])
                                p1_b = np.concatenate([cv_b, r1_bid[rk_idx]])
                                p1_t = np.concatenate([cv_t, r1_fpt[rk_idx]])
                                p1_e = np.concatenate([cv_e, r1_ev_ref[r1_keep_ref]])
                                p1_s = np.concatenate([cv_s, r1_bs[rk_idx]])
                                p1_tb = np.concatenate([cv_tb, r1_tb[rk_idx]], axis=0)
                                p1_sl = np.concatenate([cv_sl, r1_sl[rk_idx]])
                            elif len(rk_idx) > 0:
                                p1_q = r1_fpq[rk_idx]; p1_b = r1_bid[rk_idx]; p1_t = r1_fpt[rk_idx]
                                p1_e = r1_ev_ref[r1_keep_ref]; p1_s = r1_bs[rk_idx]; p1_tb = r1_tb[rk_idx]; p1_sl = r1_sl[rk_idx]
                            else:
                                p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl = cv_q, cv_b, cv_t, cv_e, cv_s, cv_tb, cv_sl
                        else:
                            p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl = cv_q, cv_b, cv_t, cv_e, cv_s, cv_tb, cv_sl

                        if pr_res is not None and len(pr_res[0]) > 0:
                            n_pq, n_bid, n_pt, n_ev, n_bs, n_tb, n_sl, _ = pr_res
                            is_ss_n = _vec_is_seed_or_self(n_pq, n_bid, n_pt)
                            n_keep = np.zeros(len(n_pq), dtype=bool)
                            n_ev_adj = np.empty(len(n_pq), dtype=np.float64)
                            cand_n = np.nonzero(~is_ss_n)[0]
                            if len(cand_n) > 0:
                                sl_n = (n_loci_ai[n_pq[cand_n]] == 1)
                                sl_i = cand_n[sl_n]
                                if len(sl_i) > 0:
                                    ev_sl = np.maximum(np.minimum(1e300, n_ev[sl_i] * n_rd_f), gfl0_ai[n_pq[sl_i]])
                                    ok_sl = ev_sl <= e_work
                                    n_keep[sl_i[ok_sl]] = True
                                    n_ev_adj[sl_i[ok_sl]] = ev_sl[ok_sl]
                                for ri_n in cand_n[~sl_n].tolist():
                                    ai_n = int(n_pq[ri_n])
                                    li_n = _match_bp_locus(n_tb[ri_n], loci_by_ai[ai_n])
                                    if li_n >= 0:
                                        ev_a = max(min(1e300, float(n_ev[ri_n]) * n_rd_f), float(loci_by_ai[ai_n][li_n]["guarantor_floor"]))
                                        if ev_a <= e_work:
                                            n_keep[ri_n] = True; n_ev_adj[ri_n] = ev_a
                            if np.any(n_keep):
                                c_q = np.concatenate([p1_q, ref_q_arr[n_pq[n_keep]]])
                                c_b = np.concatenate([p1_b, n_bid[n_keep]])
                                c_t = np.concatenate([p1_t, n_pt[n_keep]])
                                c_e = np.concatenate([p1_e, n_ev_adj[n_keep]])
                                c_s = np.concatenate([p1_s, n_bs[n_keep]])
                                c_tb = np.concatenate([p1_tb, n_tb[n_keep]], axis=0)
                                c_sl = np.concatenate([p1_sl, n_sl[n_keep]])
                            else:
                                c_q, c_b, c_t, c_e, c_s, c_tb, c_sl = p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl
                        else:
                            c_q, c_b, c_t, c_e, c_s, c_tb, c_sl = p1_q, p1_b, p1_t, p1_e, p1_s, p1_tb, p1_sl

                        if len(c_q) > 0:
                            ord_ded = np.lexsort((-c_s, c_e, c_t, c_b, c_q))
                            c_q = c_q[ord_ded]; c_b = c_b[ord_ded]; c_t = c_t[ord_ded]
                            c_e = c_e[ord_ded]; c_s = c_s[ord_ded]; c_tb = c_tb[ord_ded]; c_sl = c_sl[ord_ded]
                            k_ded = np.empty(len(c_q), dtype=bool); k_ded[0] = True
                            k_ded[1:] = (c_q[1:] != c_q[:-1]) | (c_b[1:] != c_b[:-1]) | (c_t[1:] != c_t[:-1])
                            c_q = c_q[k_ded]; c_b = c_b[k_ded]; c_t = c_t[k_ded]
                            c_e = c_e[k_ded]; c_s = c_s[k_ded]; c_tb = c_tb[k_ded]; c_sl = c_sl[k_ded]
                            ord_rk = np.lexsort((-c_s, c_e, c_q))
                            keep_k = ord_rk[_compact._within(c_q[ord_rk], k_work)]
                            cur_fpq = c_q[keep_k]; cur_bid = c_b[keep_k]; cur_fpt = c_t[keep_k]
                            cur_ev = c_e[keep_k]; cur_bs = c_s[keep_k]; cur_tb = c_tb[keep_k]; cur_sl = c_sl[keep_k]
                        else:
                            cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl = c_q, c_b, c_t, c_e, c_s, c_tb, c_sl
                        active_cand = ref_q

                    del q_gpu_cur
                    fpq, b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl = (
                        cur_fpq, cur_bid, cur_fpt, cur_ev, cur_bs, cur_tb, cur_sl
                    )

                if len(fpq) > 0:
                    if float(evalue) < e_work:
                        ok_e = f_ev <= float(evalue)
                        fpq = fpq[ok_e]; b_ids_arr = b_ids_arr[ok_e]; fpt = fpt[ok_e]
                        f_ev = f_ev[ok_e]; f_bits = f_bits[ok_e]; tb_all = tb_all[ok_e]; f_sl = f_sl[ok_e]
                    if len(fpq) > 0:
                        # Every pass already returns (query, E, -bits) order.
                        # Exact ties use the target name only at this output cut.
                        tied = ((fpq[1:] == fpq[:-1]) & (f_ev[1:] == f_ev[:-1]) & (f_bits[1:] == f_bits[:-1]))
                        if not sorted_names and np.any(tied):
                            pos = np.flatnonzero(np.r_[False, tied] | np.r_[tied, False])
                            from ._host_arrays import rank_named_hits
                            order = rank_named_hits(fpq[pos], b_ids_arr[pos], fpt[pos], f_ev[pos],
                                                    f_bits[pos], all_names, Nq, len(pos))
                            if order is None:
                                names = np.array([all_names[b][t] for b,t in zip(b_ids_arr[pos].tolist(), fpt[pos].tolist())], dtype=object)
                                order = np.lexsort((names, -f_bits[pos], f_ev[pos], fpq[pos]))
                            perm = pos[order]
                            for column in (b_ids_arr, fpt, f_ev, f_bits, tb_all, f_sl):
                                column[pos] = column[perm]
                        if max_target_seqs < k_work:
                            keep_f = _compact._within(fpq, max_target_seqs)
                            fpq = fpq[keep_f]; b_ids_arr = b_ids_arr[keep_f]; fpt = fpt[keep_f]
                            f_ev = f_ev[keep_f]; f_bits = f_bits[keep_f]; tb_all = tb_all[keep_f]; f_sl = f_sl[keep_f]
                if inverse is not None and len(fpq):
                    fpq, take = physical_protein_rows(fpq, Nq, inverse)
                    b_ids_arr = b_ids_arr[take]
                    fpt = fpt[take]
                    f_ev = f_ev[take]
                    f_bits = f_bits[take]
                    tb_all = tb_all[take]
                    f_sl = f_sl[take]
                    del take
                    q_names = names_in
                    q_aa_lens = q_aa_lens[inverse]
                b_ids = b_ids_arr if multi_block else None

            if pass1_res is not None and len(fpq) > 0:
                n_rows = len(fpq)
                n_hits_written += n_rows
                is_def12 = (tuple(cols) == ("qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend", "sstart", "send", "evalue", "bitscore"))
                _cpp_wrote = False
                _can_cpp_tsv = False
                if is_def12 and (not keep_lines_in_mem) and (out_tsv is not None) and str(out_tsv) != "-" and (not str(out_tsv).endswith(".gz")):
                    if out_fh is None:
                        _can_cpp_tsv = True
                    else:
                        try:
                            _can_cpp_tsv = bool(out_fh.seekable() and stat.S_ISREG(os.fstat(out_fh.fileno()).st_mode))
                        except (OSError, ValueError, AttributeError):
                            _can_cpp_tsv = False
                if _can_cpp_tsv:
                    from ._host_arrays import write_blastp_def12_tsv_fast
                    if out_fh is not None:
                        out_fh.flush()
                    def writer(sl, trace):
                        return write_blastp_def12_tsv_fast(
                            str(out_tsv), True, fpq[sl], b_ids[sl] if b_ids is not None else None,
                            fpt[sl], trace, f_ev[sl], f_bits[sl], q_names, all_names,
                        )
                    _cpp_wrote = (requests.write(tb_all, writer) if requests is not None
                                  else writer(slice(None), tb_all))
                    if _cpp_wrote and out_fh is not None:
                        out_fh.seek(0, 2)
                if _cpp_wrote:
                    return
                if requests is not None:
                    tb_all = requests.expand(tb_all)
                # Fast columnar buffered formatting (zero per-hit dict allocation, 100% byte-identical TSV!)
                q_l = fpq.tolist(); t_l = fpt.tolist(); ev_l = f_ev.tolist(); bs_l = f_bits.tolist()
                tb0 = (tb_all[:, 0] + 1).tolist(); tb1 = (tb_all[:, 1] + 1).tolist()
                tb2 = (tb_all[:, 2] + 1).tolist(); tb3 = (tb_all[:, 3] + 1).tolist()
                tb4 = tb_all[:, 4].tolist(); tb5 = tb_all[:, 5].tolist()
                tb6 = tb_all[:, 6].tolist(); tb7 = tb_all[:, 7].tolist()
                if is_def12:
                    if b_ids is None:
                        sn_arr = all_names[0]
                        lines_blk = [
                            f"{q_names[qi]}\t{sn_arr[ti]}\t{100.0 * nid / al:.2f}\t{al}\t{mm}\t{go}\t{qs}\t{qe}\t{ts}\t{te}\t{ev:.2e}\t{bs:.1f}"
                            for qi, ti, al, nid, mm, go, qs, qe, ts, te, ev, bs
                            in zip(q_l, t_l, tb4, tb5, tb6, tb7, tb0, tb1, tb2, tb3, ev_l, bs_l)
                        ]
                    else:
                        bi_l = b_ids.tolist()
                        lines_blk = [
                            f"{q_names[qi]}\t{all_names[bi][ti]}\t{100.0 * nid / al:.2f}\t{al}\t{mm}\t{go}\t{qs}\t{qe}\t{ts}\t{te}\t{ev:.2e}\t{bs:.1f}"
                            for qi, bi, ti, al, nid, mm, go, qs, qe, ts, te, ev, bs
                            in zip(q_l, bi_l, t_l, tb4, tb5, tb6, tb7, tb0, tb1, tb2, tb3, ev_l, bs_l)
                        ]
                else:
                    ql_l = q_aa_lens[fpq].tolist(); sl_l = f_sl.tolist()
                    bi_l = b_ids.tolist() if b_ids is not None else [0] * n_rows
                    lines_blk = [
                        format_hit_line({
                            "qseqid": q_names[qi], "sseqid": all_names[bi][ti],
                            "pident": 100.0 * nid / al, "length": al, "mismatch": mm, "gapopen": go,
                            "qstart": qs, "qend": qe, "sstart": ts, "send": te,
                            "evalue": ev, "bitscore": bs, "qlen": ql, "slen": sl,
                            "qcovhsp": 100.0 * (qe - qs + 1) / max(1, ql), "frames": "0",
                        }, cols)
                        for qi, bi, ti, al, nid, mm, go, qs, qe, ts, te, ev, bs, ql, sl
                        in zip(q_l, bi_l, t_l, tb4, tb5, tb6, tb7, tb0, tb1, tb2, tb3, ev_l, bs_l, ql_l, sl_l)
                    ]
                if out_fh is not None and lines_blk:
                    out_fh.write("\n".join(lines_blk) + "\n")
                if keep_lines_in_mem:
                    out_lines.extend(lines_blk)

        def release():
            if own_model:
                models.runner = None

        for recs, exhausted in _sequence_chunks(query_fasta, chunk_aa):
            if xp.cuda is driver:
                protein_chunks(recs, exhausted, query_span(dev, chunk_aa, 1), encode_chunk, run_chunk, release)
            else:
                encoded = encode_chunk(recs)
                if exhausted:
                    release()
                run_chunk(encoded, exhausted)
                del encoded
    finally:
        if out_fh is not None and close_out:
            out_fh.close()

    t_tot = time.perf_counter() - t0
    stats = {
        "mode": "blastp", "n_queries": n_queries_total, "n_targets": idx.n_targets,
        "n_query_columns": t_accum.get('n_columns', 0),
        "n_dp_evaluated": t_accum['n_dp_pairs'] - t_accum.get('n_dp_pairs_shared', 0),
        "n_nom_evaluated": t_accum['n_nom_survivors'] - t_accum.get('n_nom_survivors_shared', 0),
        "n_blocks": n_files, "n_dp_pairs": t_accum["n_dp_pairs"],
        "n_nom_survivors": t_accum["n_nom_survivors"], "n_hits": n_hits_written,
        "t_encode_s": round(t_accum["t_encode_s"], 3), "t_prefilter_s": round(t_accum["t_prefilter_s"], 3),
        "t_align_s": round(t_accum["t_align_s"], 3), "t_evalue_s": round(t_accum["t_evalue_s"], 3),
        "t_total_s": round(t_tot, 3), "q_per_s": round(n_queries_total / max(1e-6, t_tot), 2),
    }
    if not quiet:
        print(f"[parallax blastp] {n_queries_total:,}q x {idx.n_targets:,}t -> {n_hits_written:,} hits in {t_tot:.2f}s ({stats['q_per_s']:.1f} q/s)", file=(sys.stderr if str(out_tsv) == "-" else sys.stdout), flush=True)
    if return_stats:
        return out_lines, stats
    return out_lines


_GENOME_TILE_NT = 18_000
_GENOME_TILE_STRIDE_NT = 12_000
_DNA_RC_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def _revcomp_dna(seq: str) -> str:
    return seq.translate(_DNA_RC_TRANS)[::-1]


def _compute_tile_geometry(max_span_nt: int = 0) -> tuple[int, int]:
    """Fixed query-independent chromosome tiling `(18 kb tile, 12 kb stride -> 6 kb = 2,000 AA overlap)`.
    Covers genes up to 2,000 AA uncut inside >= 1 tile while keeping subject tiling 100% invariant
    to which other queries are submitted in the same FASTA batch.
    """
    return _GENOME_TILE_NT, _GENOME_TILE_STRIDE_NT


def _tile_long_nuc_records(
    nuc_recs: list[tuple[str, str]],
    tile_nt: int = _GENOME_TILE_NT,
    stride_nt: int | None = None,
) -> tuple[list[tuple[str, str]], dict[str, tuple[str, int, int, int, bool]], dict[str, int]]:
    """Canonically orient and tile nucleotide records into overlapping tiles for exact strand symmetry.

    Every record is oriented canonically (`canon = rc if rc < seq else seq`) before slicing so a
    contig/chromosome and its reverse complement produce identical tiles, sub-windows, and hits.
    Returns:
      - `tiled`: list of `(tile_id, tile_seq)`
      - `tmeta[tile_id] = (orig_id, left_0b_on_canon, tile_len_nt, orig_len_nt, rc_first)`
      - `orig_nt_for_tile[tile_id] = orig_len_nt`
    """
    if stride_nt is None:
        stride_nt = _GENOME_TILE_STRIDE_NT if int(tile_nt) == _GENOME_TILE_NT else max(3, int(tile_nt) - 3_000)
    tiled: list[tuple[str, str]] = []
    tmeta: dict[str, tuple[str, int, int, int, bool]] = {}
    orig_nt_for_tile: dict[str, int] = {}
    for r_i, (nm, seq) in enumerate(nuc_recs):
        seq_u = seq.upper()
        L_nt = len(seq_u)
        rc_u = _revcomp_dna(seq_u)
        rc_first = rc_u < seq_u
        canon = rc_u if rc_first else seq_u
        if L_nt <= tile_nt:
            tid = nm if nm not in tmeta else f"__pxt{r_i}_0"
            tiled.append((tid, canon))
            tmeta[tid] = (nm, 0, L_nt, L_nt, rc_first)
            orig_nt_for_tile[tid] = L_nt
        else:
            pos = 0
            w_i = 0
            while pos < L_nt:
                end = min(L_nt, pos + tile_nt)
                tlen = end - pos
                if tlen >= 9:
                    tid = f"__pxt{r_i}_{w_i}"
                    tiled.append((tid, canon[pos:end]))
                    tmeta[tid] = (nm, pos, tlen, L_nt, rc_first)
                    orig_nt_for_tile[tid] = L_nt
                    w_i += 1
                if end >= L_nt:
                    break
                pos += stride_nt
    return tiled, tmeta, orig_nt_for_tile


def _map_tile_coords_to_orig(
    c_start_1b: int, c_end_1b: int, left_0b: int, orig_len_nt: int, rc_first: bool,
) -> tuple[int, int]:
    """Map 1-based tile coordinates `(c_start_1b, c_end_1b)` back to original sequence coordinates."""
    p_s = left_0b + int(c_start_1b)
    p_e = left_0b + int(c_end_1b)
    if rc_first:
        return orig_len_nt + 1 - p_s, orig_len_nt + 1 - p_e
    return p_s, p_e


def _is_tile_edge_cut(c_start_1b: int, c_end_1b: int, left_0b: int, tile_len_nt: int, orig_len_nt: int) -> bool:
    """True iff an HSP touches an internal tile cut boundary (excluding the true chromosome ends)."""
    lo = min(int(c_start_1b), int(c_end_1b))
    hi = max(int(c_start_1b), int(c_end_1b))
    touches_left = (left_0b > 0) and (lo <= 3)
    touches_right = (left_0b + tile_len_nt < orig_len_nt) and (hi >= tile_len_nt - 2)
    return bool(touches_left or touches_right)


def _extract_6f_translations(nuc_recs: list[tuple[str, str]], genetic_code: int = 1) -> tuple[list[tuple[str, str]], dict]:
    """Translate nucleotide records into 6 whole reading frames (preserving stop codons '*' -> STOP_IDX=20)."""
    recs_6f = []
    meta = {}
    for nm, seq in nuc_recs:
        L_nt = len(seq)
        _, f_aa, _, r_aa = dna_to_2strand_codons(seq, genetic_code=genetic_code)
        for strand_idx, arr in enumerate((f_aa, r_aa)):
            for ph in range(3):
                fa = arr[ph::3]
                if len(fa) < 3:
                    continue
                aa_str = "".join(AA_ALPHABET[a] if a < 20 else ("*" if a == STOP_IDX else "X") for a in fa)
                fid = f"{nm}__f{strand_idx}_{ph}"
                recs_6f.append((fid, aa_str))
                meta[fid] = (nm, L_nt, strand_idx, ph)
    return recs_6f, meta


def _extract_6f_translations_tiled(
    tiled_recs: list[tuple[str, str]],
    tile_meta: dict[str, tuple[str, int, int, int, bool]],
    genetic_code: int = 1,
) -> tuple[list[tuple[str, str]], dict[str, tuple[str, int, int, int, bool, int, int]]]:
    """Translate canonical tiled nucleotide records into 6 whole reading frames (zero ORF stripping).
    Returns `(recs_6f, meta)` where `meta[fid] = (orig_nm, left_0b, tile_len, orig_len_nt, rc_first, strand, ph)`.
    """
    recs_6f: list[tuple[str, str]] = []
    meta: dict[str, tuple[str, int, int, int, bool, int, int]] = {}
    for r_i, (tid, tseq) in enumerate(tiled_recs):
        orig_nm, left_0b, tlen, orig_L, rc_first = tile_meta[tid]
        _, f_aa, _, r_aa = dna_to_2strand_codons(tseq, genetic_code=genetic_code)
        for strand_idx, arr in enumerate((f_aa, r_aa)):
            for ph in range(3):
                fa = arr[ph::3] if len(arr) > ph else np.empty(0, dtype=np.uint8)
                if len(fa) < 3:
                    continue
                aa_str = "".join(AA_ALPHABET[a] if a < 20 else ("*" if a == STOP_IDX else "X") for a in fa)
                fid = f"{tid}__f{strand_idx}_{ph}" if f"{tid}__f{strand_idx}_{ph}" not in meta else f"__pxf{r_i}_{strand_idx}_{ph}"
                recs_6f.append((fid, aa_str))
                meta[fid] = (orig_nm, left_0b, tlen, orig_L, rc_first, strand_idx, ph)
    return recs_6f, meta


def _frame_aa_to_nuc_coords(aa_s_1b: int, aa_e_1b: int, L_nt: int, strand: int, ph: int) -> tuple[int, int]:
    s0 = ph + 3 * (aa_s_1b - 1)
    e0 = ph + 3 * aa_e_1b - 1
    if strand == 0:
        return s0 + 1, min(L_nt, e0 + 1)
    return L_nt - s0, max(1, L_nt - e0)


def _dedup_nonoverlapping_subject_hsps(hits: list[dict], max_keep: int | None = None) -> list[dict]:
    """Deduplicate duplicate tile-overlap HSPs on `(qseqid, sseqid, strand)` while preserving
    distinct multi-copy paralogous loci along a chromosome. Strongest `(evalue, -bitscore)` hits
    take precedence (with uncut interior copies breaking ties over tile-edge-truncated copies),
    and kept hits are returned in canonical `(evalue, -bitscore, sseqid, s_lo, s_hi, q_lo, q_hi)` order.
    """
    if len(hits) <= 1:
        return hits if max_keep is None else hits[:max_keep]
    hits_ordered = sorted(
        hits,
        key=lambda x: (
            x["evalue"], -x["bitscore"],
            bool(x.get("_tile_cut", False)),
            -(abs(int(x["send"]) - int(x["sstart"])) + 1),
            str(x["sseqid"]),
            min(int(x["sstart"]), int(x["send"])), max(int(x["sstart"]), int(x["send"])),
            min(int(x["qstart"]), int(x["qend"])), max(int(x["qstart"]), int(x["qend"])),
        ),
    )
    by_s: dict[tuple[str, bool], list[tuple[int, int, int]]] = {}
    kept: list[dict] = []
    for h in hits_ordered:
        sid = str(h["sseqid"])
        s_fwd = int(h["sstart"]) <= int(h["send"])
        slo, shi = min(int(h["sstart"]), int(h["send"])), max(int(h["sstart"]), int(h["send"]))
        slen_h = max(1, shi - slo + 1)
        h_cut = bool(h.get("_tile_cut", False))
        h_ev_mass = float(h["bitscore"]) * float(slen_h)
        ivs = by_s.setdefault((sid, s_fwd), [])
        ov_pos: list[int] = []
        blocked = False
        for pos, (a_s, b_s, k_idx) in enumerate(ivs):
            k_len = max(1, b_s - a_s + 1)
            ov_s = max(0, min(shi, b_s) - max(slo, a_s) + 1)
            if ov_s >= 0.5 * min(slen_h, k_len):
                k_hit = kept[k_idx]
                if (
                    not h_cut
                    and bool(k_hit.get("_tile_cut", False))
                    and slen_h > k_len
                    and h_ev_mass >= float(k_hit["bitscore"]) * float(k_len)
                ):
                    ov_pos.append(pos)
                else:
                    blocked = True
                    break
        if blocked:
            continue
        if ov_pos:
            for pos in reversed(ov_pos):
                _, _, k_idx = ivs.pop(pos)
                kept[k_idx] = None
        ivs.append((slo, shi, len(kept)))
        kept.append(h)
    kept = [h for h in kept if h is not None]
    kept.sort(
        key=lambda x: (
            x["evalue"], -x["bitscore"], str(x["sseqid"]),
            min(int(x["sstart"]), int(x["send"])), max(int(x["sstart"]), int(x["send"])),
            min(int(x["qstart"]), int(x["qend"])), max(int(x["qstart"]), int(x["qend"])),
        ),
    )
    return kept if max_keep is None else kept[:max_keep]


def tblastn(
    query_protein_fasta: str | Path,
    subject_nuc_fasta: str | Path,
    out_tsv: str | Path | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    genetic_code: int = 1,
    outfmt: str | list[str] | tuple[str, ...] | None = None,
    return_hits: bool = True,
    quiet: bool = False,
    return_stats: bool = False,
    query_db: str | Path | ParallaxIndex | None = None,
):
    """Protein-query vs nucleotide-subject PARALLAX tblastn: strand-symmetric fixed 18-kb/12-kb
    whole-chromosome tiling (6-kb = 2,000-AA overlap), exact 3-channel Altschul-Gish nucleotide area,
    query-independent retrieval & KA-pi0 MGF background (zero cross-query or multi-block drift for a
    given query encoding; freshly encoded protein batches retain minor bfloat16 encoder padding noise),
    and uncut-copy-preferring multi-copy HSP retention.
    """
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    cols = parse_outfmt(outfmt)

    q_recs = read_sequences(query_protein_fasta)
    s_recs = read_sequences(subject_nuc_fasta)
    if not q_recs or not s_recs:
        if out_tsv is not None:
            fh, cl = _open_text_out(out_tsv)
            if cl:
                fh.close()
        return ([], {"mode": "tblastn", "n_queries": len(q_recs), "n_subjects": len(s_recs), "n_hits": 0, "t_total_s": 0.0}) if return_stats else []

    q_len_map = {nm: len(seq) for nm, seq in q_recs}
    space = TranslatedSubjectSpace(len(seq) for _, seq in s_recs)

    max_q_nt = 3 * max(q_len_map.values())
    tile_nt, stride_nt = _compute_tile_geometry(max_q_nt)
    tiled_s, tile_meta, _ = _tile_long_nuc_records(s_recs, tile_nt=tile_nt, stride_nt=stride_nt)
    s_id_to_rec = {nm: i for i, (nm, _) in enumerate(s_recs)}
    s_tile_to_rec = {tid: s_id_to_rec[tile_meta[tid][0]] for tid, _ in tiled_s}

    def _run_with_qidx(q_idx: ParallaxIndex, s_fasta_use: str | Path):
        inner_max_t = min(max(int(max_target_seqs), int(q_idx.n_targets)), max(int(max_target_seqs) * 8, 4096))
        raw_lines = search(
            s_fasta_use, q_idx, models=models, evalue=float(evalue),
            max_target_seqs=inner_max_t, genetic_code=genetic_code,
            keep_nonoverlapping_hsps=True, num_iterations=1, quiet=True,
            _nuc_area_override=("swapped_tblastn", space, int(max_target_seqs), s_tile_to_rec),
        )
        per_q: dict[str, list[dict]] = {}
        for line in raw_lines:
            c = line.split("\t")
            t_id, q_id = c[0], c[1]
            if t_id not in tile_meta or q_id not in q_len_map:
                continue
            s_id, left_0b, tlen, sl, rc_first = tile_meta[t_id]
            ev_adj = float(c[10])
            if ev_adj <= evalue:
                bits = float(c[11])
                ql = q_len_map[q_id]
                qs_1b, qe_1b = int(c[8]), int(c[9])
                cs_1b, ce_1b = int(c[6]), int(c[7])
                ss_1b, se_1b = _map_tile_coords_to_orig(cs_1b, ce_1b, left_0b, sl, rc_first)
                is_cut = _is_tile_edge_cut(cs_1b, ce_1b, left_0b, tlen, sl)
                per_q.setdefault(q_id, []).append({
                    "qseqid": q_id, "sseqid": s_id,
                    "pident": float(c[2]), "length": int(c[3]), "mismatch": int(c[4]), "gapopen": int(c[5]),
                    "qstart": qs_1b, "qend": qe_1b, "sstart": ss_1b, "send": se_1b,
                    "evalue": ev_adj, "bitscore": bits,
                    "qlen": ql, "slen": sl, "qcovhsp": 100.0 * (abs(qe_1b - qs_1b) + 1) / max(1, ql),
                    "frames": f"1/{'1' if ss_1b <= se_1b else '-1'}",
                    "_tile_cut": is_cut,
                })
        return per_q

    with tempfile.TemporaryDirectory(prefix="parallax_tblastn_") as tmpd:
        tmp_p = Path(tmpd)
        s_use: str | Path = tmp_p / "subject_tiled.fna"
        with open(s_use, "w") as fw:
            for tid, tseq in tiled_s:
                fw.write(f">{tid}\n{tseq}\n")

        if query_db is not None:
            q_idx = query_db if isinstance(query_db, ParallaxIndex) else ParallaxIndex(query_db)
        else:
            q_idx = index(
                query_protein_fasta, tmp_p / "q_idx", models=models, quiet=True,
                emb_center_mean=(models.fold_manifold.mu_raw_np if getattr(models, "fold_manifold", None) is not None else None),
            )
        per_q = _run_with_qidx(q_idx, s_use)

    out_lines: list[str] = []
    for q_id, _ in q_recs:
        hits = _dedup_nonoverlapping_subject_hsps(per_q.get(q_id, []), max_keep=None)
        by_subj: dict[str, list[dict]] = {}
        for h in hits:
            by_subj.setdefault(str(h["sseqid"]), []).append(h)
        if len(by_subj) > int(max_target_seqs):
            keep_sids = {
                sid for sid, _ in sorted(
                    by_subj.items(),
                    key=lambda kv: (kv[1][0]["evalue"], -kv[1][0]["bitscore"], kv[0]),
                )[: int(max_target_seqs)]
            }
            hits = [h for h in hits if str(h["sseqid"]) in keep_sids]
        for h in hits:
            out_lines.append(format_hit_line(h, cols))

    if out_tsv is not None:
        out_fh, close_out = _open_text_out(out_tsv)
        try:
            for ln in out_lines:
                out_fh.write(ln + "\n")
        finally:
            if close_out:
                out_fh.close()

    stats = {"mode": "tblastn", "n_queries": len(q_recs), "n_subjects": len(s_recs), "n_hits": len(out_lines), "t_total_s": round(time.perf_counter() - t0, 3)}
    if not quiet:
        print(f"PARALLAX tblastn: {len(q_recs):,} protein queries -> {len(s_recs):,} nucleotide subjects | {len(out_lines):,} hits in {stats['t_total_s']:.2f}s", file=sys.stderr)
    ret = out_lines if return_hits else []
    return (ret, stats) if return_stats else ret


def tblastx(
    query_nuc_fasta: str | Path,
    subject_nuc_fasta: str | Path,
    out_tsv: str | Path | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    models: ParallaxModels | None = None,
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    genetic_code: int = 1,
    outfmt: str | list[str] | tuple[str, ...] | None = None,
    return_hits: bool = True,
    quiet: bool = False,
    return_stats: bool = False,
    subject_db: str | Path | None = None,
):
    """Symmetric bidirectional translated DNA-vs-DNA PARALLAX tblastx: strand-symmetric
    canonical whole-frame tiling and exact 36-frame-pair 3-channel Altschul-Gish search-space area.
    """
    t0 = time.perf_counter()
    if models is None:
        models = ParallaxModels(model_dir=model_dir, device=device, quiet=quiet)
    cols = parse_outfmt(outfmt)

    q_recs = read_sequences(query_nuc_fasta)
    s_recs = read_sequences(subject_nuc_fasta)
    if not q_recs or not s_recs:
        if out_tsv is not None:
            fh, cl = _open_text_out(out_tsv)
            if cl:
                fh.close()
        return ([], {"mode": "tblastx", "n_hits": 0, "t_total_s": 0.0}) if return_stats else []

    n_subj_nt = sum(len(seq) for _, seq in s_recs)
    n_subj_seqs = max(1, len(s_recs))
    # Charge all 6 subject reading frames (36 frame pairs per query-subject pair, matching pair_edge_corrected_area!).
    n_subj_aa = 2.0 * float(n_subj_nt)
    n_subj_frames = 6 * n_subj_seqs

    q_tile_nt, q_stride_nt = _compute_tile_geometry()
    s_tile_nt, s_stride_nt = _compute_tile_geometry()
    tiled_q, q_tile_meta, orig_nt_for_qtile = _tile_long_nuc_records(q_recs, tile_nt=q_tile_nt, stride_nt=q_stride_nt)
    tiled_s, s_tile_meta, orig_nt_for_stile = _tile_long_nuc_records(s_recs, tile_nt=s_tile_nt, stride_nt=s_stride_nt)

    s6f, s_meta = _extract_6f_translations_tiled(tiled_s, s_tile_meta, genetic_code=genetic_code)
    q6f, q_meta = _extract_6f_translations_tiled(tiled_q, q_tile_meta, genetic_code=genetic_code)
    if not s6f or not q6f:
        if out_tsv is not None:
            fh, cl = _open_text_out(out_tsv)
            if cl:
                fh.close()
        return ([], {"mode": "tblastx", "n_hits": 0, "t_total_s": 0.0}) if return_stats else []

    with tempfile.TemporaryDirectory(prefix="parallax_tblastx_") as tmpd:
        tmp = Path(tmpd)
        sdb_p = Path(subject_db) if subject_db is not None else None
        sdb_meta_p = (sdb_p / "tblastx_meta.json") if sdb_p is not None else None
        sdb_fp = _block_fingerprint(s6f, int(genetic_code), models.model_sha256 + "|tx_tiled_v3") if sdb_p is not None else None
        reuse_sdb = False
        if sdb_p is not None and (sdb_p / "manifest.json").exists() and sdb_meta_p is not None and sdb_meta_p.exists():
            try:
                saved = json.loads(sdb_meta_p.read_text())
                if saved.get("fingerprint") == sdb_fp and saved.get("model_sha256") == models.model_sha256:
                    s_idx = ParallaxIndex(sdb_p)
                    s_idx.check_model_compatibility(models)
                    reuse_sdb = True
            except Exception:
                reuse_sdb = False
        if not reuse_sdb:
            if sdb_meta_p is not None:
                sdb_meta_p.unlink(missing_ok=True)
            s_faa = tmp / "subject_6f.faa"
            with open(s_faa, "w") as fw:
                for fid, seq in s6f:
                    fw.write(f">{fid}\n{seq}\n")
            s_idx_dir = sdb_p if sdb_p is not None else (tmp / "s_idx")
            s_idx = index(
                s_faa, s_idx_dir, models=models, quiet=True,
                emb_center_mean=(models.fold_manifold.mu_raw_np if getattr(models, "fold_manifold", None) is not None else None),
            )
            if sdb_p is not None and sdb_meta_p is not None:
                meta_tmp = sdb_p / "tblastx_meta.json.tmp"
                meta_tmp.write_text(json.dumps({
                    "fingerprint": sdb_fp,
                    "model_sha256": models.model_sha256,
                    "genetic_code": int(genetic_code),
                    "n_subjects": len(s_recs),
                    "n_frames": len(s6f),
                }, indent=2))
                os.replace(meta_tmp, sdb_meta_p)

        q_faa = tmp / "query_6f.faa"
        with open(q_faa, "w") as fw:
            for fid, seq in q6f:
                fw.write(f">{fid}\n{seq}\n")
        q_idx = index(
            q_faa, tmp / "q_idx", models=models, quiet=True,
            emb_center_mean=(models.fold_manifold.mu_raw_np if getattr(models, "fold_manifold", None) is not None else None),
        )

        # Pair areas are indexed by *search* block and local row. The
        # original lengths must follow exactly the same permutation as the
        # six-frame records, in both directions.
        from ._execution import execution_index
        def frame_lengths(db, meta):
            return {b.block_id: np.array([meta[nm][3] for nm in target_names(b)], dtype=np.int32)
                    for b in execution_index(db).blocks}

        s_nt_by_blk = frame_lengths(s_idx, s_meta)
        q_nt_by_blk = frame_lengths(q_idx, q_meta)

        q_fna_use: str | Path = tmp / "query_tiled.fna"
        with open(q_fna_use, "w") as fw:
            for tid, tseq in tiled_q:
                fw.write(f">{tid}\n{tseq}\n")
        s_fna_use: str | Path = tmp / "subject_tiled.fna"
        with open(s_fna_use, "w") as fw:
            for tid, tseq in tiled_s:
                fw.write(f">{tid}\n{tseq}\n")

        s_id_to_rec_tx = {nm: i for i, (nm, _) in enumerate(s_recs)}
        s_tile_to_rec_tx = {tid: s_id_to_rec_tx[s_tile_meta[tid][0]] for tid, _ in tiled_s}
        d1_max_t = min(max(int(max_target_seqs) * 24, 2048), max(int(max_target_seqs) * 24, min(s_idx.n_targets, 4096)))
        d2_max_t = min(max(int(max_target_seqs) * 24, 2048), max(int(max_target_seqs) * 24, min(q_idx.n_targets, 4096)))

        d1_lines = search(
            q_fna_use, s_idx, models=models, evalue=float(evalue),
            max_target_seqs=d1_max_t,
            genetic_code=genetic_code, keep_nonoverlapping_hsps=True, num_iterations=1, quiet=True,
            _nuc_area_override=("tblastx", n_subj_aa, n_subj_frames, orig_nt_for_qtile, s_nt_by_blk, False, int(max_target_seqs)),
        )
        d2_lines = search(
            s_fna_use, q_idx, models=models, evalue=float(evalue),
            max_target_seqs=d2_max_t,
            genetic_code=genetic_code, keep_nonoverlapping_hsps=True, num_iterations=1, quiet=True,
            _nuc_area_override=("tblastx", n_subj_aa, n_subj_frames, orig_nt_for_stile, q_nt_by_blk, True, int(max_target_seqs), s_tile_to_rec_tx),
        )

    per_q: dict[str, dict[str, list[dict]]] = {}
    for line in d1_lines:
        c = line.split("\t")
        qt_id, fid = c[0], c[1]
        if qt_id not in q_tile_meta or fid not in s_meta:
            continue
        q_id, q_left, q_tlen, ql, q_rc = q_tile_meta[qt_id]
        s_id, s_left, s_tlen, L_s_nt, s_rc, strand, ph = s_meta[fid]
        ts_1b, te_1b = _frame_aa_to_nuc_coords(int(c[8]), int(c[9]), s_tlen, strand, ph)
        ss_1b, se_1b = _map_tile_coords_to_orig(ts_1b, te_1b, s_left, L_s_nt, s_rc)
        qc_s, qc_e = int(c[6]), int(c[7])
        qs_1b, qe_1b = _map_tile_coords_to_orig(qc_s, qc_e, q_left, ql, q_rc)
        is_cut = _is_tile_edge_cut(qc_s, qc_e, q_left, q_tlen, ql) or _is_tile_edge_cut(ts_1b, te_1b, s_left, s_tlen, L_s_nt)
        per_q.setdefault(q_id, {}).setdefault(s_id, []).append({
            "qseqid": q_id, "sseqid": s_id,
            "pident": float(c[2]), "length": int(c[3]), "mismatch": int(c[4]), "gapopen": int(c[5]),
            "qstart": qs_1b, "qend": qe_1b, "sstart": ss_1b, "send": se_1b,
            "evalue": float(c[10]), "bitscore": float(c[11]),
            "qlen": ql, "slen": L_s_nt, "qcovhsp": 100.0 * (abs(qe_1b - qs_1b) + 1) / max(1, ql),
            "frames": f"{'1' if qs_1b <= qe_1b else '-1'}/{'1' if ss_1b <= se_1b else '-1'}",
            "_tile_cut": is_cut,
        })

    for line in d2_lines:
        c = line.split("\t")
        st_id, fid = c[0], c[1]
        if st_id not in s_tile_meta or fid not in q_meta:
            continue
        s_id, s_left, s_tlen, sl, s_rc = s_tile_meta[st_id]
        q_id, q_left, q_tlen, L_q_nt, q_rc, strand, ph = q_meta[fid]
        tq_s, tq_e = _frame_aa_to_nuc_coords(int(c[8]), int(c[9]), q_tlen, strand, ph)
        qs_1b, qe_1b = _map_tile_coords_to_orig(tq_s, tq_e, q_left, L_q_nt, q_rc)
        sc_s, sc_e = int(c[6]), int(c[7])
        ss_1b, se_1b = _map_tile_coords_to_orig(sc_s, sc_e, s_left, sl, s_rc)
        ev_adj = float(c[10])
        if ev_adj <= evalue:
            is_cut = _is_tile_edge_cut(tq_s, tq_e, q_left, q_tlen, L_q_nt) or _is_tile_edge_cut(sc_s, sc_e, s_left, s_tlen, sl)
            per_q.setdefault(q_id, {}).setdefault(s_id, []).append({
                "qseqid": q_id, "sseqid": s_id,
                "pident": float(c[2]), "length": int(c[3]), "mismatch": int(c[4]), "gapopen": int(c[5]),
                "qstart": qs_1b, "qend": qe_1b, "sstart": ss_1b, "send": se_1b,
                "evalue": ev_adj, "bitscore": float(c[11]),
                "qlen": L_q_nt, "slen": sl, "qcovhsp": 100.0 * (abs(qe_1b - qs_1b) + 1) / max(1, L_q_nt),
                "frames": f"{'1' if qs_1b <= qe_1b else '-1'}/{'1' if ss_1b <= se_1b else '-1'}",
                "_tile_cut": is_cut,
            })

    out_lines: list[str] = []
    for q_id, _ in q_recs:
        s_map = per_q.get(q_id, {})
        all_q: list[dict] = []
        kept_by_s: dict[str, list[dict]] = {}
        for s_id, h_list in s_map.items():
            h_list.sort(
                key=lambda x: (
                    x["evalue"], -x["bitscore"],
                    bool(x.get("_tile_cut", False)),
                    -(abs(int(x["qend"]) - int(x["qstart"])) + 1),
                    min(x["qstart"], x["qend"]), max(x["qstart"], x["qend"]),
                    min(x["sstart"], x["send"]), max(x["sstart"], x["send"]),
                ),
            )
            kept_iv: list[tuple[int, int, int, int, int]] = []
            s_kept: list[dict | None] = []
            for h in h_list:
                qlo, qhi = min(h["qstart"], h["qend"]), max(h["qstart"], h["qend"])
                slo, shi = min(h["sstart"], h["send"]), max(h["sstart"], h["send"])
                qhl = max(1, qhi - qlo + 1)
                shl = max(1, shi - slo + 1)
                h_cut = bool(h.get("_tile_cut", False))
                ov_pos: list[int] = []
                blocked = False
                for pos, (aq, bq, as_, bs, k_idx) in enumerate(kept_iv):
                    kql = max(1, bq - aq + 1)
                    ksl = max(1, bs - as_ + 1)
                    if (
                        (max(0, min(qhi, bq) - max(qlo, aq) + 1) >= 0.5 * min(qhl, kql))
                        and (max(0, min(shi, bs) - max(slo, as_) + 1) >= 0.5 * min(shl, ksl))
                    ):
                        k_hit = s_kept[k_idx]
                        if (
                            not h_cut
                            and bool(k_hit.get("_tile_cut", False))
                            and (qhl > kql or shl > ksl)
                            and float(h["bitscore"]) * float(qhl) >= float(k_hit["bitscore"]) * float(kql)
                            and float(h["bitscore"]) * float(shl) >= float(k_hit["bitscore"]) * float(ksl)
                        ):
                            ov_pos.append(pos)
                        else:
                            blocked = True
                            break
                if blocked:
                    continue
                if ov_pos:
                    for pos in reversed(ov_pos):
                        _, _, _, _, k_idx = kept_iv.pop(pos)
                        s_kept[k_idx] = None
                kept_iv.append((qlo, qhi, slo, shi, len(s_kept)))
                s_kept.append(h)
            s_clean = [h for h in s_kept if h is not None]
            if s_clean:
                s_clean.sort(key=lambda x: (x["evalue"], -x["bitscore"], min(x["qstart"], x["qend"]), min(x["sstart"], x["send"])))
                kept_by_s[s_id] = s_clean
        keep_sids = {
            sid for sid, _ in sorted(
                kept_by_s.items(),
                key=lambda kv: (kv[1][0]["evalue"], -kv[1][0]["bitscore"], kv[0]),
            )[: int(max_target_seqs)]
        }
        for sid in keep_sids:
            all_q.extend(kept_by_s[sid])
        all_q.sort(key=lambda x: (
            x["evalue"], -x["bitscore"], str(x["sseqid"]),
            min(x["qstart"], x["qend"]), max(x["qstart"], x["qend"]),
            min(x["sstart"], x["send"]), max(x["sstart"], x["send"]),
        ))
        for h in all_q:
            out_lines.append(format_hit_line(h, cols))

    if out_tsv is not None:
        out_fh, close_out = _open_text_out(out_tsv)
        try:
            for ln in out_lines:
                out_fh.write(ln + "\n")
        finally:
            if close_out:
                out_fh.close()

    stats = {"mode": "tblastx", "n_queries": len(q_recs), "n_subjects": len(s_recs), "n_hits": len(out_lines), "t_total_s": round(time.perf_counter() - t0, 3)}
    if not quiet:
        print(f"PARALLAX tblastx: {len(q_recs):,} DNA queries -> {len(s_recs):,} DNA subjects | {len(out_lines):,} hits in {stats['t_total_s']:.2f}s", file=sys.stderr)
    ret = out_lines if return_hits else []
    return (ret, stats) if return_stats else ret
