"""Collect independent row identities and global posting frequencies in one transfer."""
from __future__ import annotations
from ._device import backend, fetch as to_host, send as to_device

import ctypes
import numpy as np

from . import _host_arrays, _stream
from .dp import _CUDA_LIB, _get_cuda_l2_sm
from .prefilter import AA_TO_M11, _HAS_CUDA_CSR, choose_block_seed_params


_keys = getattr(_CUDA_LIB, 'parallax_cuda_row_keys', None)
if _keys is not None:
    _keys.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4
    _keys.restype = ctypes.c_int


def _collect(blocks, n, params, device, ranges, capacity):
    wm, nm, w3, n3, max_df = params
    widths = (nm,) * 4 + (n3,) * 2
    xp = backend(device)
    stream = xp.cuda.current_stream().cuda_stream
    budget = _get_cuda_l2_sm(xp.cuda.current_device())[0]
    m11 = to_device(np.ascontiguousarray(AA_TO_M11, np.uint8), device)
    # Each individual count fits int32 because one key can occur at most
    # once per position in that table. The cross-slab sum needs int64.
    totals = [xp.zeros(k, dtype=xp.int64, device=device) for k in widths]
    scratch = xp.empty(max(widths), dtype=xp.int32, device=device)
    writer = np.empty(n, dtype='>u8')
    left, right = (np.empty(n, dtype=np.uint64) for _ in range(2))
    for b in blocks:
        for lo, hi in ranges(b.t_offsets, capacity):
            x, y = int(b.t_offsets[lo]), int(b.t_offsets[hi])
            na, nr = y - x, hi - lo
            if max(na, nr) >= (1 << 31):
                return None
            offs = to_device(b.t_offsets[lo:hi + 1] - x, device)
            aa = _stream.upload(b.t_aa[x:y], device, budget)
            state = _stream.upload(b.t_3di[x:y], device, budget)
            dev_keys = xp.empty((3, nr), dtype=xp.int64, device=device)
            rc = _keys(nr, offs.data_ptr(), aa.data_ptr(), dev_keys.data_ptr(), stream)
            if rc:
                raise RuntimeError(f'CUDA row identification failed with error {rc}')
            bits = min(31, (((1 << 32) - na) // nr).bit_length() - 1)
            pages = xp.empty((nr + (na >> bits), 4), device=device, dtype=xp.int32)
            for k, counter in enumerate(totals):
                freq = scratch[:widths[k]].zero_()
                rc = _CUDA_LIB.parallax_cuda_build_seed_table_paged(
                    nr, offs.data_ptr(), aa.data_ptr(), state.data_ptr(), m11.data_ptr(),
                    k, wm, nm, w3, n3, 1, freq.data_ptr(), 0, 0, pages.data_ptr(), bits, stream)
                if rc:
                    raise RuntimeError(f'CUDA posting count failed with error {rc}')
                counter.add_(freq)
            keys = to_host(dev_keys).view(np.uint64)
            first = int(b.global_t_offset) + lo
            sl = slice(first, first + nr)
            writer[sl] = keys[0].view('>u8')
            left[sl], right[sl] = keys[1:]
            del aa, state, dev_keys, pages, offs
    masks = tuple(to_host(total).astype(np.int64, copy=False) for total in totals)
    return writer, (left, right), masks


def summarize(index, device, ranges, capacity):
    # Host array extension uses different grouping words from the Python
    # fallback. Never substitute its order when the extension is missing.
    if _keys is None or not _HAS_CUDA_CSR or _host_arrays.lib is None:
        return None
    for b in index.blocks:
        if any(not isinstance(a, np.ndarray) or a.dtype != dt or a.ndim != 1 or not a.flags.c_contiguous
               for a, dt in ((b.t_offsets, np.int64), (b.t_aa, np.uint8), (b.t_3di, np.uint8))):
            return None
    params = choose_block_seed_params(index.total_aa)
    xp = backend(device)
    with xp.cuda.device(device):
        try:
            return _collect(index.blocks, index.n_targets, params, device, ranges, capacity)
        except xp.cuda.OutOfMemoryError:
            pass
        xp.cuda.empty_cache()
    return None


def publish(index, digests, masks):
    masks = tuple(np.frombuffer(x.tobytes(), dtype=x.dtype) for x in masks)
    params = choose_block_seed_params(index.total_aa)
    for b in index.blocks:
        b._census = params, masks, b.t_offsets, b.t_aa, b.t_3di
        first = b.global_t_offset
        b._seq_digests_u64 = tuple(a[first:first + b.n_targets] for a in digests)
    if len(index.blocks) > 1:
        index._global_ban_masks = masks
