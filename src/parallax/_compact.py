"""Columnar storage for per-window hits, with stable reference ordering."""
from __future__ import annotations
from typing import NamedTuple
from ._host_arrays import target_names, target_titles
import numpy as np

from .tables import BLOSUM62_NATS, CALIBRATED_GE, CALIBRATED_GE_J, MAT3DI_NATS

# Exact Gotoh positivity theorem (zero tuning constants): in any single positive-score local alignment
# (H > 0) covering t_span target residues, total substitution gain <= t_span * s_max (including BLOSUM62 +
# 4-stage RVQ codebook or 3Di) while query insertions beyond 3 * t_span bases pay >= ge_min per codon
# (frameshifts +4 nt cost fs with 3*fs/ge_min > 1). Thus H > 0 strictly bounds query span:
#   Delta_Q <= (3 + 3 * s_max / ge_min) * t_span + window_span.
_GE_MIN = float(min(CALIBRATED_GE, CALIBRATED_GE_J))
_RVQ_W_MAX_FALLBACK = 5.93  # exact upper bound for the released 4-stage RVQ codebook (W-W = 5.929 nats)


def gotoh_nt_per_target_aa(rvq_cb: np.ndarray | None = None) -> float:
    b62_max = float(np.max(BLOSUM62_NATS[:20, :20]))
    m3di_max = float(np.max(MAT3DI_NATS[:20, :20]))
    if rvq_cb is not None:
        cb = np.asarray(rvq_cb, dtype=np.float64)
        per_aa_rvq = np.sum(np.max(cb[:, :, :20], axis=1), axis=0)
        evo_max = float(np.max(np.max(BLOSUM62_NATS[:20, :20], axis=1) + per_aa_rvq))
    else:
        evo_max = max(b62_max, _RVQ_W_MAX_FALLBACK)
    return 3.0 + 3.0 * (max(evo_max, m3di_max) / _GE_MIN)


_GOTOH_NT_PER_TARGET_AA = gotoh_nt_per_target_aa(None)


def _starts(change):
    return np.r_[np.intp(0), np.flatnonzero(change) + 1]


def _within(query, maximum):
    """Indices within the per-query Python slice [:maximum], including negative ends."""
    if not len(query):
        return np.empty(0, dtype=np.intp)
    starts = _starts(query[1:] != query[:-1])
    size = np.diff(np.r_[starts, len(query)])
    limits = starts + (maximum if maximum >= 0 else size + maximum)
    return np.flatnonzero(np.arange(len(query)) < np.repeat(limits, size))


def rank_hits(survivors, passed, q, ev, bits, maximum, shift):
    """Preserve the reference stable sort on (E, -bits), including exact ties."""
    if len(passed) == 0 or maximum <= 0:
        return np.empty(0, dtype=np.int64)
    from ._host_arrays import rank_hits_topk_fast
    _fast_r = rank_hits_topk_fast(passed, survivors, q, int(shift), ev, bits, int(maximum))
    if _fast_r is not None:
        return _fast_r
    query = q[survivors[passed]] >> shift
    order = np.lexsort((-bits[passed], ev[passed], query))
    return passed[order[_within(query[order], maximum)]]


class Reflections:
    """One chunk, one block, one set of first-round reverse alignments.

    After a profile update the other strand often did not change. We can
    reuse its two scores only after checking every input over the *whole*
    strand and finding exactly the same window in the original encounter
    list. The scores on the two strands are still maximized per window.
    """
    def __init__(self):
        self.rows = None
        self.source = None

    @staticmethod
    def mapping(src, old, old_alpha, old_bias, new, new_alpha, new_bias):
        """Identify identical inputs by physical row, not name or digest.

        The immutable tables and scalar costs belong to the same search.
        Check all dynamic token and symmetric-profile fields by exact bytes.
        """
        src = np.asarray(src, dtype=np.int32)
        aa = np.zeros(2 * len(src), dtype=bool)
        same = np.zeros_like(aa)
        fields = [(old[k], new[k]) for k in ('q_3di', 'q_3di_prof')]
        fields.extend(((old_alpha, new_alpha), (old_bias, new_bias)))
        compatible = True
        for _tk_key in ('_q_tok_p3', 'q_tok'):
            old_t, new_t = old.get(_tk_key), new.get(_tk_key)
            if isinstance(old_t, dict) != isinstance(new_t, dict):
                compatible = False
                break
            if isinstance(old_t, dict):
                for tk in ('q_z_i8', 'q_phi_u8', 'q_tok_bias_u8', 'q_dm_i8', 'q_dp_i8'):
                    if (old_t.get(tk) is None) != (new_t.get(tk) is None):
                        compatible = False
                        break
                    if old_t.get(tk) is not None:
                        fields.append((old_t[tk], new_t[tk]))
                break

        def equal(left, right):
            return (left.dtype == right.dtype and left.shape == right.shape
                    and left.tobytes() == right.tobytes())

        for qi, original in enumerate(src):
            for strand in (0, 1):
                i, j = 2 * int(original) + strand, 2 * qi + strand
                a = slice(*old['s_offsets'][i:i+2]); b = slice(*new['s_offsets'][j:j+2])
                aa[j] = equal(old['q_aa'][a], new['q_aa'][b])
                same[j] = compatible and aa[j] and all(equal(l[a], r[b]) for l, r in fields)
        return src, aa, same

    def refine(self, src, old, old_alpha, old_bias, new, new_alpha, new_bias):
        self.source, _, self.same = self.mapping(src, old, old_alpha, old_bias, new, new_alpha, new_bias)

    @staticmethod
    def _key(query, target):
        return (query.astype(np.uint64) << np.uint64(32)) | target.astype(np.uint64)

    def run(self, evaluate, fields):
        si, ti, off, span = fields
        n = len(si) // 2
        if self.source is None:
            result = evaluate(*fields)
            # Canonical windows are already ordered by query, target and
            # coordinates. Duplicate target keys are harmless: a lookup
            # reuses the first matching window or does a fresh evaluation.
            self.rows = (self._key(si[:n] >> 1, ti[:n]), off, span, result)
            return result
        if self.rows is None or not len(self.rows[0]):
            return evaluate(*fields)
        keys, pos, length, values = self.rows
        current = self._key(self.source[si[:n] >> 1], ti[:n])
        old = np.searchsorted(keys, current).clip(max=len(keys)-1)
        valid = (keys[old] == current) & (pos[old] == off[:n]) & (length[old] == span[:n])
        reuse = np.tile(valid, 2) & self.same[si]
        if not np.any(reuse):
            return evaluate(*fields)
        select = np.concatenate((old, old + len(keys)))[reuse]
        missing = np.flatnonzero(~reuse)
        fresh = evaluate(*(f[missing] for f in fields))
        out = tuple(np.empty(len(si), dtype=a.dtype) for a in values)
        for dst, src, extra in zip(out, values, fresh):
            dst[reuse] = src[select]
            dst[missing] = extra
        return out


class ReflectedBlocks:
    """First-round scores belong to one query chunk and physical block.

    A target's integer key is local to that block. Only the query identity
    proof is common to all blocks. A block first seen after the profile
    changed has no previous scores, even if its keys match a known block.
    """
    def __init__(self):
        self.blocks = {}
        self.collect = True

    def at(self, block):
        if self.collect and block not in self.blocks:
            self.blocks[block] = Reflections()
        return self.blocks.get(block)

    def refine(self, *args):
        self.collect = False
        first = next((b for b in self.blocks.values() if b.rows is not None), None)
        if first is None:
            self.blocks.clear()
            return
        first.refine(*args)
        for b in self.blocks.values():
            b.source, b.same = first.source, first.same


def reverse_scores(si, ti, off, span, strand_sizes, score, force_fp32, joint, previous=None):
    """Each window belongs to one orbit of two reflected strand coordinates."""
    mirrored = strand_sizes[si] - off - span
    query = si >> 1
    canonical = np.where((si & 1) == 0, off, mirrored)
    from ._host_arrays import segment_order
    order = segment_order(query, reflected=(ti, canonical, span))
    if order is None:
        order = np.lexsort((span, canonical, ti, query))
    left, right = order[:-1], order[1:]
    new = ((query[left] != query[right]) | (ti[left] != ti[right]) |
           (canonical[left] != canonical[right]) | (span[left] != span[right]))
    keep = order[_starts(new)]
    group = np.empty(len(order), dtype=np.intp)
    group[order] = np.r_[np.intp(0), np.cumsum(new)]
    strand = query[keep] << 1
    pos, length = canonical[keep], span[keep]
    rev = strand_sizes[strand] - pos - length
    both = np.concatenate((strand, strand + 1))
    twice = np.concatenate((ti[keep], ti[keep]))
    fields = both, twice, np.concatenate((pos, rev)), np.tile(length, 2)
    def evaluate(*f):
        return score(*f, True, force_fp32=force_fp32)
    evo, jnt = evaluate(*fields) if previous is None else previous.run(evaluate, fields)
    n = len(keep)
    def pool(values):
        return np.maximum(values[:n], values[n:])[group]
    return pool(evo), pool(jnt) if joint else np.zeros(len(group), dtype=np.float32)


def target_frontier(si, target, maximum, shift: int = 1):
    """First K distinct targets in the stable window ranking, before traceback.

    Every window of these targets remains eligible, not just its best one.
    If all their heads have positive paths, no omitted target can enter the
    top K. An E-value cut removes a suffix per query, so the same argument
    covers the stricter seed list. Callers replay the tail on a failed proof.
    """
    if maximum <= 0 or len(si) <= maximum:
        return None
    q = si >> shift
    boundaries = _starts(q[1:] != q[:-1])
    if np.diff(np.r_[boundaries, len(q)]).max() <= maximum:
        return None
    keys = (q.astype(np.int64) << 32) | target.astype(np.uint32)
    r = np.argsort(keys, kind='stable')
    st = _starts(keys[r[1:]] != keys[r[:-1]])
    heads = r[st]
    order = np.argsort(heads, kind='stable')
    front = order[_within(q[heads[order]], maximum)]
    if len(heads) == len(front):
        return None
    good = np.zeros(len(heads), bool)
    good[front] = True
    selected = np.empty(len(si), bool)
    selected[r] = np.repeat(good, np.diff(np.r_[st, len(r)]))
    return selected, heads[front]


def shared_span_trace(cache, channel, fields, trace):
    """Only within one block and one query profile. The two independent
    chainings (seed cutoff, output cutoff) can request the same matrix.
    Store its traceback once, regardless of which window won its chain.
    """
    if cache is None:
        return trace(*fields)
    matrix = np.column_stack(fields)
    # Fixed-width integer keys give byte equality, with no digest collisions.
    keys = matrix.view(np.dtype((np.void, matrix.dtype.itemsize * 4))).reshape(-1)
    if channel not in cache:
        tb = trace(*fields)
        order = np.argsort(keys, kind='stable')
        cache[channel] = (keys[order], tb[order])
        return tb
    old, rows = cache.pop(channel)
    if not len(old):
        return trace(*fields)
    index = np.minimum(len(old) - 1, np.searchsorted(old, keys))
    missing = old[index] != keys
    tb = rows[index]
    if np.any(missing):
        tb[missing] = trace(*(x[missing] for x in fields))
    return tb


class TraceReaders:
    """Trace *whole targets* for untruncated, two-round window tables."""
    def __init__(self, blocks, output_limit, seed_limit):
        self.report = output_limit
        self.first = max(output_limit, seed_limit)
        sizes = [b.n_targets for b in blocks]
        names = (s for b in blocks for s in target_names(b))
        keys = np.fromiter(map(hash, names), np.int64, count=sum(sizes))
        order = np.argsort(keys, kind='stable')
        same = keys[order[1:]] == keys[order[:-1]]
        shared = np.zeros(len(keys), dtype=bool)
        shared[order[1:][same]] = True
        shared[order[:-1][same]] = True
        self.serial = dict(zip(map(id, blocks), np.split(shared, np.cumsum(sizes)[:-1])))

    def requested(self, block, si, target, ev, final):
        needed = np.minimum(ev, 1e300) <= (self.report if final else self.first)
        if not final:
            needed |= self.serial[id(block)][target]
        if np.all(needed):
            return needed
        key = ((si.astype(np.int64) >> 1) << 32) | target.astype(np.uint32)
        order = np.argsort(key, kind='stable')
        starts = _starts(key[order[1:]] != key[order[:-1]])
        wanted = np.logical_or.reduceat(needed[order], starts)
        needed[order] = np.repeat(wanted, np.diff(np.r_[starts, len(order)]))
        return needed


class Windows(NamedTuple):
    block: object
    si: np.ndarray
    target: np.ndarray
    off: np.ndarray
    span: np.ndarray
    ev: np.ndarray
    bits: np.ndarray
    joint: np.ndarray
    trace: np.ndarray


class Clusters(NamedTuple):
    winners: np.ndarray
    rank: np.ndarray
    multi: np.ndarray
    start: np.ndarray
    length: np.ndarray


def clusters(h, max_targets, rvq_cb=None):
    from ._host_arrays import cluster_windows
    result = cluster_windows(h, max_targets, gotoh_nt_per_target_aa(rvq_cb))
    if result is not None:
        return Clusters(*result) if len(result[0]) else None
    # Incoming windows are in stable ascending (query, E, -bits) order. A target's
    # first positive-length window sets its rank, including ties at the retention cut.
    valid = np.flatnonzero(h.trace[:, 4] > 0)
    if not len(valid):
        return None
    qi = h.si >> 1
    r = valid[np.lexsort((h.target[valid], qi[valid]))]
    a, b = r[:-1], r[1:]
    st = _starts((qi[a] != qi[b]) | (h.target[a] != h.target[b]))
    first = r[st]
    target_order = np.argsort(first, kind='stable')
    target_order = target_order[_within(qi[first[target_order]], max_targets)]
    if not len(target_order):
        return None
    group = np.full(len(first), -1, dtype=np.intp)
    group[target_order] = np.arange(len(target_order))
    rank = np.repeat(group, np.diff(np.r_[st, len(r)]))
    kept = rank >= 0
    r, rank = r[kept], rank[kept]
    lo = h.off[r].astype(np.int64) + h.trace[r, 0]
    hi = h.off[r].astype(np.int64) + h.trace[r, 1] + 3
    side = h.si[r] & 1
    order = np.lexsort((hi, lo, side, rank))
    r, rank, lo, hi, side = (v[order] for v in (r, rank, lo, hi, side))
    # The adjacency rule is unchanged. Span depends on the start of the *current*
    # chain, so evaluate that part recurrently only within adjacent runs.
    dq = lo[1:] - hi[:-1]
    ds = h.trace[r[1:], 2].astype(np.int64) - h.trace[r[:-1], 3]
    join = ((rank[1:] == rank[:-1]) & (side[1:] == side[:-1]) &
            (hi[1:] > hi[:-1]) & (h.trace[r[1:], 3] >= h.trace[r[:-1], 3]) &
            (((dq <= 360) & (ds >= -60) & (np.abs(dq / 3.0 - ds) <= 120.0)) |
             ((dq < 0) & (ds <= 60))))
    t_lo = h.trace[r, 2].astype(np.int64)
    t_hi = h.trace[r, 3].astype(np.int64)
    nt_per_aa = gotoh_nt_per_target_aa(rvq_cb)
    anchor = previous = -1
    t_min = 0
    for i in np.flatnonzero(join).tolist():
        if previous != i:
            anchor = i
            t_min = int(t_lo[i])
        t_min_next = min(t_min, int(t_lo[i + 1]))
        t_span = max(1, int(t_hi[i + 1]) - t_min_next + 1)
        if hi[i + 1] - lo[anchor] > int(nt_per_aa * t_span) + int(h.span[r[anchor]]):
            join[i] = False
            anchor = i + 1
            t_min = int(t_lo[i + 1])
        else:
            t_min = t_min_next
        previous = i + 1
    starts = _starts(~join)
    size = np.diff(np.r_[starts, len(r)])
    winners = r[starts].copy()
    multi = np.flatnonzero(size > 1)
    if len(multi):
        # On exact ties choose the first coordinate-sorted hit, not the first raw row.
        pos = np.repeat(np.arange(len(size)), size)
        order = np.lexsort((-h.bits[r], h.ev[r], pos))
        winners = r[order[starts]]
    offsets = h.off[r]
    lo_span = np.minimum.reduceat(offsets, starts)[multi]
    hi_span = np.maximum.reduceat(offsets + h.span[r], starts)[multi]
    return Clusters(winners, rank[starts], multi, lo_span, hi_span - lo_span)


def select_hsps(h, c, trace, offset, max_hsps, q_lengths):
    # Ordered by target rank, then initial window E/bit score. Traceback changes
    # coordinates and length, not the score. Stable ties keep strand/cluster order.
    i = c.winners
    from ._host_arrays import segment_order
    order = segment_order(c.rank, hits=h, source=i, path=(trace, offset, max_hsps, q_lengths))
    if order is not None:
        return order
    order = np.lexsort((-h.bits[i], h.ev[i], c.rank))
    ranks = c.rank[order]
    starts = _starts(ranks[1:] != ranks[:-1])
    if max_hsps <= 1:
        return order[starts]
    size = np.diff(np.r_[starts, len(ranks)])
    keep = np.zeros(len(order), dtype=bool)
    keep[starts] = True
    # Use forward coordinates for interval overlap, also on reverse-strand hits.
    end1 = offset.astype(np.int64) + trace[:, 1] + 3
    start1 = offset.astype(np.int64) + trace[:, 0] + 1
    si = h.si[i]
    back = q_lengths[si >> 1].astype(np.int64) + 1
    a = np.where(si & 1, back - start1, start1)
    b = np.where(si & 1, back - end1, end1)
    lo = np.minimum(a, b)[order].tolist()
    hi = np.maximum(a, b)[order].tolist()
    for j in np.flatnonzero(size > 1).tolist():
        st = int(starts[j]); chosen = [(lo[st], hi[st])]
        for k in range(st + 1, st + int(size[j])):
            l, u = lo[k], hi[k]
            n = max(1, u - l + 1)
            if any(max(0, min(u, t) - max(l, s) + 1) >= 0.5 * min(n, max(1, t-s+1)) for s, t in chosen):
                continue
            chosen.append((l, u)); keep[k] = True
            if len(chosen) >= max_hsps:
                break
    return order[keep]


def rows(h, c, trace, offset, selected, qdata):
    # Re-expand only the final output for one query at a time. No rounding or
    # formatting before this step, and the standard line formatter is untouched.
    block = h.block
    i = c.winners[selected]
    ordered = np.lexsort((-h.bits[i], h.ev[i], h.si[i] >> 1))
    i, s = i[ordered], selected[ordered]
    nq = len(qdata['q_names'])
    limits = np.searchsorted(h.si[i] >> 1, np.arange(nq + 1))
    lengths = block.t_offsets
    for qi in range(nq):
        start, end = limits[qi], limits[qi + 1]
        out = []
        if end > start:
            ql = int(qdata['q_nt_lens'][qi]); qname = qdata['q_names'][qi]
            ix, sx = i[start:end], s[start:end]
            ti = h.target[ix]
            slab = (h.si[ix], ti, h.ev[ix], h.bits[ix], h.joint[ix], h.off[ix], h.span[ix],
                    trace[sx], offset[sx], lengths[ti + 1] - lengths[ti])
            t_names_blk = target_names(block)
            t_titles_blk = target_titles(block)
            for si, loc, ev, bits, ch, win_off, win_len, tb, base, sl in zip(*(v.tolist() for v in slab)):
                a, b, t0, t1, alen, n_id, n_mm, n_go, n_fs = tb
                q0, q1 = base + a, base + b + 3
                strand = si & 1
                qs, qe = (ql - q0, ql + 1 - q1) if strand else (q0 + 1, q1)
                qfr = (q0 % 3 + 1) * (1 - 2 * strand)
                stitle = t_titles_blk[loc]
                out.append({'qseqid': qname, 'sseqid': t_names_blk[loc],
                            'pident': 100.0 * n_id / max(1, alen), 'length': alen,
                            'mismatch': n_mm, 'gapopen': n_go, 'qstart': qs, 'qend': qe,
                            'sstart': t0 + 1, 'send': t1 + 1, 'evalue': ev, 'bitscore': bits,
                            'qlen': ql, 'slen': sl,
                            'qcovhsp': min(100.0, 100.0 * (q1 - q0) / max(1, ql)),
                            'scovhsp': min(100.0, 100.0 * (t1 - t0 + 1) / max(1, sl)),
                            'frames': str(qfr), 'qframe': qfr, 'sframe': 0,
                            'stitle': stitle, 'salltitles': stitle,
                            'n_fs': n_fs, 'frameshifts': n_fs,
                            'g_ti': block.global_t_offset + loc, 'block_id': block.block_id, 'loc_ti': loc,
                            'si': si, 'strand': strand, 'ch_j': ch, 'win_off': win_off, 'win_len': win_len,
                            's_qstart': q0, 's_qend': q1})
        yield out

class Chains:
    """One block's HSPs, grouped by original query, including empty groups.

    Columns are target, strand index, window start/length, channel, trace
    offset, and the nine unmodified traceback fields. Keep the full E-value
    and bit score. Expanding a record should not affect the choice of seeds,
    the order of a tie, or the strand used for a later locus match.
    """
    def __init__(self, block, names, lengths, starts, rows, scores):
        self.block, self.names, self.lengths = block, names, lengths
        self.starts, self.rows, self.scores = starts, rows, scores

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        for qi in range(len(self)):
            yield self[qi]

    def _span(self, qi):
        return slice(self.starts[qi], self.starts[qi+1])

    def skip_targets(self, qi, strand, rounds, floor):
        part = self._span(qi)
        r = self.rows[part]
        use = ((r[:, 1] & 1) == strand) & (rounds * self.scores[part, 0] <= floor)
        return r[use, 0]

    def __getitem__(self, qi):
        return self.expand(qi)

    def expand(self, qi, below=None):
        s = self._span(qi)
        rows, scores = self.rows[s], self.scores[s]
        if below is not None:
            keep = scores[:, 0] < below
            rows = rows[keep]; scores = scores[keep]
        block = self.block
        ql, qname = int(self.lengths[qi]), self.names[qi]
        t = rows[:, 0]
        lens = block.t_offsets[t+1] - block.t_offsets[t]
        out = []
        for r, (ev, bits), sl in zip(rows.tolist(), scores.tolist(), lens.tolist()):
            loc, si, win_off, win_len, ch, base, a, b, t0, t1, alen, n_id, n_mm, n_go, n_fs = r
            q0, q1 = base + a, base + b + 3
            strand = si & 1
            qs, qe = (ql - q0, ql + 1 - q1) if strand else (q0 + 1, q1)
            source, row = block.lookup(loc) if isinstance(block, _Subjects) else (block, loc)
            qfr = (q0 % 3 + 1) * (1 - 2 * strand)
            stitle = target_titles(source)[row]
            out.append({'qseqid': qname, 'sseqid': target_names(source)[row],
                        'pident': 100.0 * n_id / max(1, alen), 'length': alen,
                        'mismatch': n_mm, 'gapopen': n_go, 'qstart': qs, 'qend': qe,
                        'sstart': t0 + 1, 'send': t1 + 1, 'evalue': ev, 'bitscore': bits,
                        'qlen': ql, 'slen': sl,
                        'qcovhsp': min(100.0, 100.0 * (q1 - q0) / max(1, ql)),
                        'scovhsp': min(100.0, 100.0 * (t1 - t0 + 1) / max(1, sl)),
                        'frames': str(qfr), 'qframe': qfr, 'sframe': 0,
                        'stitle': stitle, 'salltitles': stitle,
                        'n_fs': n_fs, 'frameshifts': n_fs,
                        'g_ti': source.global_t_offset + row, 'block_id': source.block_id, 'loc_ti': row,
                        'si': si, 'strand': strand, 'ch_j': bool(ch), 'win_off': win_off, 'win_len': win_len,
                        's_qstart': q0, 's_qend': q1})
        return out

    def write_default(self, path, handle, threshold, max_targets=None):
        """Reuse the default TSV writer with forward, zero-based coordinates."""
        import os
        import stat
        from ._host_arrays import write_blastp_def12_tsv_fast
        # Joined tables previously used Python sequence slicing for the
        # subject limit. The native one-block convention treats nonpositive
        # limits as unlimited, so let the original emitter handle these.
        if isinstance(self.block, _Subjects) and max_targets is not None and max_targets <= 0:
            return None
        if path is None or str(path) == '-' or str(path).lower().endswith('.gz'):
            return None
        try:
            if not handle.seekable() or not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
        except (ValueError, AttributeError, OSError):
            return None
        i = np.flatnonzero(self.scores[:, 0] <= threshold)
        if not len(i):
            return 0
        q = np.repeat(np.arange(len(self), dtype=np.int32), np.diff(self.starts))
        e, bits = self.scores.T
        i = i[np.lexsort((-bits[i], e[i], q[i]))]
        # Only tied scores require looking up target names. Keep the previous
        # order for two identically named targets or equivalent HSPs.
        x, y = i[1:], i[:-1]
        tied = (q[x] == q[y]) & (e[x] == e[y]) & (bits[x] == bits[y])
        if np.any(tied):
            ix = np.flatnonzero(np.r_[False, tied] | np.r_[tied, False])
            sub = i[ix]
            names = np.array([target_names(self.block)[t] for t in self.rows[sub, 0].tolist()], dtype=object)
            i[ix] = sub[np.lexsort((names, -bits[sub], e[sub], q[sub]))]
        if max_targets is not None and max_targets > 0:
            qi_s = q[i]
            ti_s = self.rows[i, 0]
            # Preserve all HSPs of the first max_targets distinct targets per query in exact sorted order
            keys = (qi_s.astype(np.uint64) << np.uint64(32)) | ti_s.astype(np.uint64)
            _, first_idx, inv = np.unique(keys, return_index=True, return_inverse=True)
            ord_t = np.argsort(first_idx, kind="stable")
            q_first = qi_s[first_idx[ord_t]]
            keep_t = np.zeros(len(first_idx), dtype=bool)
            keep_t[ord_t[_within(q_first, int(max_targets))]] = True
            i = i[keep_t[inv]]
            if not len(i):
                return 0
            if isinstance(self.block, _Subjects) and np.any(tied):
                # In the grouped emitter a target cut puts all of one
                # target's HSPs together before the last stable sort. With
                # duplicate labels this can change the order of exact ties.
                rank = np.empty_like(ord_t)
                rank[ord_t] = np.arange(len(ord_t))
                trimmed = np.bincount(q_first, minlength=len(self)) > max_targets
                x, y = i[1:], i[:-1]
                tied = (q[x] == q[y]) & (e[x] == e[y]) & (bits[x] == bits[y]) & trimmed[q[x]]
                ix = np.flatnonzero(np.r_[False, tied] | np.r_[tied, False])
                if len(ix):
                    sub = i[ix]
                    targets = rank[inv[keep_t[inv]]][ix]
                    labels = np.array([target_names(self.block)[t] for t in self.rows[sub, 0].tolist()], dtype=object)
                    i[ix] = sub[np.lexsort((targets, labels, -bits[sub], e[sub], q[sub]))]
        r = self.rows[i]
        tb = r[:, 6:].copy()
        rev = r[:, 1] & 1
        base = r[:, 5].astype(np.int64)
        back = np.asarray(self.lengths, dtype=np.int64)[q[i]] - 1
        a, b = base + tb[:, 0], base + tb[:, 1] + 2
        if np.any(a < 0) or np.any(b > back) or back.max() >= np.iinfo(np.int32).max:
            return None
        tb[:, 0] = np.where(rev, back - a, a)
        tb[:, 1] = np.where(rev, back - b, b)
        handle.flush()
        if not write_blastp_def12_tsv_fast(str(path), True, q[i], None, r[:, 0], tb, e[i], bits[i],
                                          self.names, (target_names(self.block),)):
            return None
        handle.seek(0, 2)
        return len(i)


def chains(h, c, trace, offset, selected, block, qdata):
    names = qdata['q_names']
    n = len(selected)
    r = np.empty((n, 15), dtype=np.int32)
    scores = np.empty((n, 2), dtype=np.float64)
    if n:
        i = c.winners[selected]
        from ._host_arrays import segment_order
        order = segment_order(h.si[i] >> 1, hits=h, source=i)
        if order is None:
            order = np.lexsort((-h.bits[i], h.ev[i], h.si[i] >> 1))
        i, s = i[order], selected[order]
        r[:, 0], r[:, 1], r[:, 2] = h.target[i], h.si[i], h.off[i]
        r[:, 3], r[:, 4], r[:, 5] = h.span[i], h.joint[i], offset[s]
        r[:, 6:] = trace[s]
        scores[:, 0], scores[:, 1] = h.ev[i], h.bits[i]
    starts = np.searchsorted(r[:, 1] >> 1, np.arange(len(names) + 1)).astype(np.int64)
    return Chains(block, names, qdata['q_nt_lens'], starts, r, scores)


class JoinedChains:
    """Keep one packed table per disjoint target slice; expand one query at a time.

    A target occurs in exactly one slice. Trimming after the union is therefore
    identical to trimming at every previous slice: later hits cannot improve
    the rank of an earlier target. Ties retain first encounter order.
    """
    def __init__(self, n_queries, maximum):
        self.n_queries = n_queries
        self.maximum = maximum
        self.parts = []

    def __len__(self):
        return self.n_queries

    def add(self, table):
        if len(table) != self.n_queries:
            raise ValueError("Inconsistent query counts across target slices")
        if len(table.rows):
            self.parts.append(table)

    def __iter__(self):
        for q in range(len(self)):
            yield self[q]

    def __getitem__(self, q):
        return self.expand(q)

    def skip_groups(self, qi, strand, rounds, floor):
        # Only skip the grouped iterator where it cannot trim a target.
        if sum(t.starts[qi+1] - t.starts[qi] for t in self.parts) > self.maximum:
            return None
        return [(t.block.block_id, t.skip_targets(qi, strand, rounds, floor)) for t in self.parts]

    def expand(self, q, below=None):
        parts = [t for t in self.parts if t.starts[q] < t.starts[q+1]]
        n = sum(t.starts[q+1] - t.starts[q] for t in parts)
        if n <= self.maximum:
            return [h for table in parts for h in table.expand(q, below)]
        # The limit counts distinct targets, not HSPs. Until that limit is
        # exceeded the untrimmed input retains its original block order.
        hits = [h for table in parts for h in table[q]]
        groups = {}
        for h in hits:
            groups.setdefault(h["g_ti"], []).append(h)
        if len(groups) > self.maximum:
            def rank(group):
                return min((h["evalue"], -h["bitscore"], str(h["sseqid"])) for h in group)
            top = sorted(groups.values(), key=rank)[:self.maximum]
            hits = [h for group in top for h in group]
        if below is not None:
            hits = [h for h in hits if h["evalue"] < below]
        return hits

class _Subjects:
    """Directory for final rows, keyed by (block, local id), never by name.

    Only subjects referenced by one of the incoming tables occupy a slot.
    Both passes use the same slots, including when a name or digest repeats.
    """
    def __init__(self, blocks, ids, ends):
        self.blocks = blocks
        self.ids = ids
        self.block_index = np.searchsorted(ends, ids, side='right')
        self.local = ids - np.r_[0, ends[:-1]][self.block_index]
        self.names = [target_names(blocks[b])[t] for b, t in zip(self.block_index.tolist(), self.local.tolist())]
        self.t_offsets = np.zeros(len(ids) + 1, dtype=np.int64)
        for b, sl, targets in self._groups():
            off = blocks[b].t_offsets
            self.t_offsets[1:][sl] = off[targets+1] - off[targets]
        np.cumsum(self.t_offsets, out=self.t_offsets)

    def lookup(self, row):
        return self.blocks[self.block_index[row]], int(self.local[row])

    def _groups(self):
        keys, first = np.unique(self.block_index, return_index=True)
        for b, i, j in zip(keys, first, np.r_[first[1:], len(self.ids)]):
            yield b, slice(i, j), self.local[i:j]

    def digests(self, source):
        h = np.empty((2, len(self.ids)), dtype=np.uint64)
        for b, sl, targets in self._groups():
            for i in range(2):
                h[i, sl] = source[b][i][targets]
        return h[0], h[1]


def pack_final(tables, blocks):
    """Copy query groups in block encounter order, for the terminal merge.

    Input offsets and post-merge block identities stay unchanged. This is a
    representation change only. A narrower pre-merge target limit needs the
    grouped iterator's trimming, so cannot use a plain concatenation.
    """
    ends = np.cumsum([b.n_targets for b in blocks], dtype=np.int64)
    if (not len(ends) or any(b.global_t_offset != stop-b.n_targets for b, stop in zip(blocks, ends))
            or any(not t.parts or t.maximum < ends[-1] for t in tables)):
        return None
    encoded = []
    for table in tables:
        for part in table.parts:
            t = part.rows[:, 0]
            if len(t) and (t.min() < 0 or t.max() >= part.block.n_targets):
                return None
            encoded.append(t.astype(np.int64) + part.block.global_t_offset)
    ids, slots = np.unique(np.concatenate(encoded), return_inverse=True)
    if not len(ids) or len(ids) > np.iinfo(np.int32).max:
        return None
    subjects = _Subjects(blocks, ids, ends)
    results, src = [], 0
    for table in tables:
        starts = sum((p.starts for p in table.parts), np.zeros(len(table)+1, dtype=np.int64))
        rows = np.empty((starts[-1], 15), dtype=np.int32)
        scores = np.empty((starts[-1], 2), dtype=np.float64)
        cursor = starts[:-1].copy()
        for part in table.parts:
            n = len(part.rows)
            counts = np.diff(part.starts)
            dest = np.arange(n) + np.repeat(cursor - part.starts[:-1], counts)
            rows[dest] = part.rows
            rows[dest, 0] = slots[src:src+n]
            scores[dest] = part.scores
            src += n
            cursor += counts
        first = table.parts[0]
        results.append(Chains(subjects, first.names, first.lengths, starts, rows, scores))
    return results


class EvoPaths:
    """A direct-address column for calibrated evolutionary traces and weights."""
    def __init__(self, count):
        self.ratios = np.ones(count, dtype=np.float32)
        self.paths = np.empty((count, 9), dtype=np.int32)
        self.available = np.zeros(count, dtype=bool)

    def insert(self, ids, ratios, paths, joint, ev, threshold):
        self.ratios[ids] = ratios
        valid = ~joint.astype(bool) & (ev <= threshold)
        self.available[ids[valid]] = True
        self.paths[ids[valid]] = paths[valid]

    def read(self, ids, joint):
        rows = np.flatnonzero(~joint & self.available[ids])
        return rows, self.paths[ids[rows]]


def profile_rows(hits, qi, below, max_seeds, excluded_name):
    """Yield just the fields consumed by the ordered seed sweep.

    Rows from untrimmed target slices already have a fixed encounter order.
    A stricter slice limit needs the distinct-target ordering first; use
    its full expansion rather than treating that limit as a hit count.
    """
    if excluded_name is not None:
        return None
    if type(hits) is JoinedChains:
        if sum(t.starts[qi+1]-t.starts[qi] for t in hits.parts) > hits.maximum:
            return None
        parts = hits.parts
    elif type(hits) is Chains:
        parts = (hits,)
    else:
        return None
    spans = []
    for t in parts:
        if type(t) is not Chains or isinstance(t.block, _Subjects):
            return None
        sl = t._span(qi)
        valid = np.flatnonzero(t.scores[sl, 0] < below) + sl.start
        if len(valid):
            spans.append((t, valid, target_names(t.block)))
    if not spans:
        return (), ()
    sources = np.repeat(np.arange(len(spans)), [len(ix) for _,ix,_ in spans])
    indices = np.concatenate([ix for _,ix,_ in spans])
    strands = np.concatenate([t.rows[ix, 1] & 1 for t,ix,_ in spans])
    scores = np.concatenate([t.scores[ix] for t,ix,_ in spans])

    def ordered(strand):
        rows = np.flatnonzero(strands == strand)
        if len(rows) > max_seeds:
            rows = rows[np.lexsort((-scores[rows,1], scores[rows,0]))]
        for k in rows.tolist():
            t, _, names = spans[sources[k]]
            row = t.rows[indices[k]]
            loc, base = int(row[0]), int(row[5])
            yield {'strand':strand, 'evalue':float(scores[k,0]), 'bitscore':float(scores[k,1]),
                   'sseqid':names[loc], 'block_id':t.block.block_id, 'loc_ti':loc,
                   's_qstart':base+int(row[6]), 's_qend':base+int(row[7])+3,
                   'sstart':int(row[8])+1, 'send':int(row[9])+1}
    return ordered(0), ordered(1)



def frame_digests(active, offsets, letters):
    """Index both strands and three reading frames in a single native call."""
    from ._host_arrays import target_seq_digests_u64
    rows = []
    ends = [0]
    for q in active:
        for strand in (0, 1):
            i = (q << 1) | strand
            seq = letters[offsets[i]:offsets[i+1]]
            for phase in range(3):
                frame = seq[phase::3]
                if len(frame):
                    rows.append(frame)
                    if len(frame) > 1 and frame[-1] == 20:
                        rows.append(frame[:-1])
        ends.append(len(rows))
    if not rows:
        return [set() for _ in active]
    starts = np.r_[0, np.cumsum([len(r) for r in rows], dtype=np.int64)]
    a, b = target_seq_digests_u64(starts, np.concatenate(rows).astype(np.uint8, copy=False))
    return [set(zip(a[i:j].tolist(), b[i:j].tolist())) for i,j in zip(ends, ends[1:])]
