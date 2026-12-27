"""Universal Dual-Scale Posterior-3Di (256-VQ) & 64-D AA-Orthogonalized Fisher-Rao vMF Contextual Token Manifold (v2).

Zero-LUT compact architecture (`66 B/residue` query overhead, `6 B/residue` target store,
`0 B` global `(L, 256) + (L, 1024)` pre-expanded LUTs on Host or GPU):
  - All projection matrices, codebooks, Karlin-Altschul unit-root vMF parameters, and gapped
    extreme-value scale in `_data/univ_tok_p3_v2.npz` are fitted strictly unsupervised on
    >= 1,000 folded open Swiss-Prot proteins mechanically verified to have zero overlap
    (`< 30%` sequence identity and `0` >= 15-AA substrings) with open `SCOPe40` + `CATH40`.
  - Weight-preserving convex structural blend:
      `w_eff(i, j) = w_tok_star * phi_lin(c_Q(i)) * phi_lin(c_T(j))`
      `s_str(i, j) = (1 - w_eff) * (s_3Di_Bayes - b_3Di) + w_eff * (ell_vMF - b_tok)`
    preserving `100%` of `s_3Di_Bayes` whenever `w_eff == 0` (disordered loops or Pass-2 shadow codons).
  - Symmetric `0.05` nat/step (`0..12.75` nats) `uint8` token self-bias over the derived
    `MAT3DI_NATS` Karlin-Altschul window `half_w = 23` on both queries and targets.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch

from .dp import _TCONF_SQRT_LUT, compute_tok_self_bias_i8_cpu, derive_3di_ka_equilibrium
from .tables import MAT3DI_NATS, PROF_3DI_SCALE

_DEFAULT_NPZ = Path(__file__).resolve().parent / "_data" / "univ_tok_dual_v3.npz"
_LEGACY_V2_NPZ = Path(__file__).resolve().parent / "_data" / "univ_tok_p3_v2.npz"

_EXP_PROF_LUT = np.array(
    [math.exp(float(b if b < 128 else b - 256) / float(PROF_3DI_SCALE)) for b in range(256)],
    dtype=np.float32,
)


class UniversalTokenManifold:
    """Device-cached zero-LUT dual-scale posterior-3Di + 64-D vMF contextual token manifold."""

    def __init__(self, npz_path: str | Path = _DEFAULT_NPZ):
        p = Path(npz_path)
        self.npz_path = p
        d = np.load(p, allow_pickle=False)
        self.format_id = str(d["format_id"].item()) if "format_id" in d.files else "univ_tok_p3_v2"
        self.is_dual_depth = ("mu_aa_mid" in d.files and "W_tok_mid" in d.files)
        self.model_sha256 = str(d["model_sha256"].item()) if "model_sha256" in d.files else ""
        self.mu_aa = np.ascontiguousarray(d["mu_aa"], dtype=np.float32)            # (22, 1024)
        self.W_tok = np.ascontiguousarray(d["W_tok"], dtype=np.float32)            # (1024, 48) or (1024, 64)
        self.mu_aa_mid = np.ascontiguousarray(d["mu_aa_mid"], dtype=np.float32) if self.is_dual_depth else None
        self.W_tok_mid = np.ascontiguousarray(d["W_tok_mid"], dtype=np.float32) if self.is_dual_depth else None
        self.hidden_dim = int(self.W_tok.shape[0])
        self.pq_cb = np.ascontiguousarray(d["pq_cb"], dtype=np.float32)            # (4, 256, 16)
        self.cb_i8 = np.ascontiguousarray(d["cb_i8"], dtype=np.int8)               # (4, 256, 16)
        self.cb_i8_scale = float(d["cb_i8_scale"])
        c256_f16 = np.ascontiguousarray(d["c256_f16"], dtype=np.float16)           # (256, 20)
        self.c256_f32 = np.ascontiguousarray(c256_f16.astype(np.float32))          # (256, 20)
        self.c256_sqrt = np.ascontiguousarray(np.sqrt(np.maximum(0.0, self.c256_f32)), dtype=np.float32)
        self.c256_sq_norm2 = np.ascontiguousarray(np.sum(self.c256_sqrt ** 2, axis=1), dtype=np.float32)
        self.pq_cb_norm2 = np.ascontiguousarray(np.sum(self.pq_cb ** 2, axis=2), dtype=np.float32)  # (4, 256)

        self.kappa_star = float(d["kappa_star"])
        self.psi_star = float(d["psi_star"])
        self.mu_conf_rev = float(d["mu_conf_rev"])
        self.w_tok_star = float(d["w_tok_star"])
        self.w_3di_star = float(1.0 - self.w_tok_star)
        self.gapped_lam_scale = float(d["gapped_lam_scale"]) if "gapped_lam_scale" in d.files else 1.0
        self.gapped_corrob_scale = float(d["gapped_corrob_scale"]) if "gapped_corrob_scale" in d.files else self.gapped_lam_scale

        # Exact float32 scale factors for int8 x int8 dot products:
        # Query z_i8 in [-127, 127] (scale 127.0), Target cb_i8 in [-127, 127] (scale cb_i8_scale)
        self.kappa_over_q_cb = float(np.float32(self.kappa_star / (127.0 * self.cb_i8_scale)))
        self.kappa_over_q_q = float(np.float32(self.kappa_star / (127.0 * 127.0)))
        self.kappa_over_cb_cb = float(np.float32(self.kappa_star / (self.cb_i8_scale * self.cb_i8_scale)))

        _, _, self.half_w_ka = derive_3di_ka_equilibrium(MAT3DI_NATS)
        self.exp_prof_lut = _EXP_PROF_LUT
        self._dev_cache: dict[str, dict[str, torch.Tensor]] = {}

    def supports_runner(self, runner) -> bool:
        return (
            runner is not None
            and int(getattr(runner, "hidden_size", 0)) == self.hidden_dim
            and getattr(runner, "arch", "prostt5_enc") == "prostt5_enc"
        )

    def _dev_tensors(self, dev: torch.device) -> dict[str, torch.Tensor]:
        key = str(dev)
        dt = self._dev_cache.get(key)
        if dt is None:
            dt = {
                "mu_aa": torch.from_numpy(self.mu_aa).to(dev),
                "W_tok": torch.from_numpy(self.W_tok).to(dev),
                **(
                    {
                        "mu_aa_mid": torch.from_numpy(self.mu_aa_mid).to(dev),
                        "W_tok_mid": torch.from_numpy(self.W_tok_mid).to(dev),
                        "W_tok_32": torch.from_numpy(np.ascontiguousarray(self.W_tok[:, :32])).to(dev),
                        "W_tok_16": torch.from_numpy(np.ascontiguousarray(self.W_tok[:, 32:])).to(dev),
                    }
                    if self.is_dual_depth else {}
                ),
                "pq_cb": torch.from_numpy(self.pq_cb).to(dev),
                "pq_cb_n2": torch.from_numpy(self.pq_cb_norm2).to(dev),
                "c256_sq": torch.from_numpy(self.c256_sqrt).to(dev),
                "c256_n2": torch.from_numpy(self.c256_sq_norm2).to(dev),
                "d_cb_i8": torch.from_numpy(self.cb_i8).to(dev).contiguous(),
                "d_c256_f32": torch.from_numpy(self.c256_f32).to(dev).contiguous(),
                "d_exp_prof_lut": torch.from_numpy(self.exp_prof_lut).to(dev).contiguous(),
            }
            self._dev_cache[key] = dt
        return dt

    def phi_t_lut8(self, c_cal: float) -> np.ndarray:
        denom = max(0.05, float(c_cal) - self.mu_conf_rev)
        t_c = _TCONF_SQRT_LUT.astype(np.float64) ** 2
        lut = np.clip((t_c - self.mu_conf_rev) / denom, 0.0, 1.0).astype(np.float32)
        lut[0] = 1.0  # legacy unpacked target flag 0 -> full confidence
        return np.ascontiguousarray(lut, dtype=np.float32)

    def phi_u8_from_conf(self, conf: np.ndarray, c_cal: float, enc_mask: np.ndarray | None = None) -> np.ndarray:
        denom = max(0.05, float(c_cal) - self.mu_conf_rev)
        cf = np.asarray(conf, dtype=np.float32)
        cf = np.where(np.isfinite(cf), cf, np.float32(0.0))
        phi = np.clip((cf - np.float32(self.mu_conf_rev)) / np.float32(denom), 0.0, 1.0)
        if enc_mask is not None:
            phi = np.where(enc_mask > 0, phi, np.float32(0.0))
        return np.clip(np.rint(phi * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)

    @torch.no_grad()
    def project_batch_on_device(
        self,
        h_f: torch.Tensor,         # (B, L, 1024) float32 or bfloat16
        p3_f: torch.Tensor,        # (B, L, 20) float32
        aa_idx_t: torch.Tensor,    # (B, L) long/int in 0..21
        need_query_z_i8: bool = True,
        need_target_codes: bool = True,
        *,
        h_mid_f: torch.Tensor | None = None,
        c_cal: float = 0.6901,
        _scratch=None,
    ):
        """Project ProstT5 hidden states & 3Di posteriors directly on device in-flight.

        Uses fixed-order row-local CUDA assignment (`_assignment.nearest` + `_assignment.project_linear`
        on power-of-two blocks `16`, `32`, `16`) so every persisted token code is 100% invariant to
        batch height, multi-GPU sharding, and block partitioning.
        """
        dev = h_f.device
        dt = self._dev_tensors(dev)
        B, L, D = h_f.shape
        N = B * L
        if N == 0:
            z_u8 = torch.empty((B, L), dtype=torch.uint8, device=dev)
            z_i32 = torch.empty((B, L), dtype=torch.int32, device=dev)
            z_i8 = torch.empty((B, L, 64), dtype=torch.int8, device=dev) if need_query_z_i8 else None
            return (z_u8, z_i32, z_i8) if need_target_codes else (None, None, z_i8)

        aa_cl = aa_idx_t.reshape(N).clamp(0, 21).long()
        if _scratch is None:
            hc = dt["mu_aa"].index_select(0, aa_cl)
        else:
            hc = _scratch.view(N, D)
            torch.index_select(dt["mu_aa"], 0, aa_cl, out=hc)
        torch.sub(h_f.reshape(N, D), hc, out=hc)
        assign = None
        proj_fn = None
        if dev.type == "cuda":
            from .quantize import _cuda_assignment
            assign = _cuda_assignment()
            if assign is not None:
                from . import _assignment
                proj_fn = getattr(_assignment, "project_linear", None)

        if self.is_dual_depth and h_mid_f is not None:
            hc_m = dt["mu_aa_mid"].index_select(0, aa_cl)
            torch.sub(h_mid_f.reshape(N, D), hc_m, out=hc_m)
            z12 = proj_fn(hc_m, dt["W_tok_mid"]) if proj_fn is not None else (hc_m @ dt["W_tok_mid"])
            del hc_m
            z12_u = z12 / torch.linalg.norm(z12, dim=1, keepdim=True).clamp_min(1e-8)
            if proj_fn is not None:
                z24 = torch.cat([proj_fn(hc, dt["W_tok_32"]), proj_fn(hc, dt["W_tok_16"])], dim=1)
            else:
                z24 = hc @ dt["W_tok"]
            z24_u = z24 / torch.linalg.norm(z24, dim=1, keepdim=True).clamp_min(1e-8)
            c_fixed = math.sqrt(0.75)  # exact sqrt(48 / 64): 3 of 4 PQ4 bytes
            s_fixed = 0.5              # exact sqrt(16 / 64): 1 of 4 PQ4 bytes
            z_q = torch.cat([s_fixed * z12_u, c_fixed * z24_u], dim=1)
            z_i8 = torch.round(z_q * 127.0).clamp(-127.0, 127.0).to(torch.int8).view(B, L, 64) if need_query_z_i8 else None
            if not need_target_codes:
                return None, None, z_i8
            # Non-inflating window foldability damping on target PQ4 Byte 0 (100% row-local -> 1b == 4b == --resume!):
            valid_m = (aa_idx_t < 20).to(torch.float32)
            p3_b = p3_f.reshape(B, L, 20).clamp_min(1e-9)
            cf_b = (1.0 + (p3_b * torch.log(p3_b)).sum(dim=-1) / math.log(20.0)).clamp(0.0, 1.0)
            v_cnt = valid_m.sum(dim=1, keepdim=True)
            mc_b = torch.where(v_cnt > 0, (cf_b * valid_m).sum(dim=1, keepdim=True) / v_cnt.clamp_min(1.0), torch.zeros_like(v_cnt))
            phi_b = ((mc_b - float(self.mu_conf_rev)) / max(0.05, float(c_cal) - float(self.mu_conf_rev))).clamp(0.0, 1.0)
            s_row = (s_fixed * phi_b).expand(B, L).reshape(N, 1)
            z = torch.cat([s_row * z12_u, c_fixed * z24_u], dim=1)
        else:
            if self.is_dual_depth:
                # Fallback only if caller omitted h_mid_f: zero L12 byte, fixed sqrt(3)/2 L24 bytes
                z24 = (torch.cat([proj_fn(hc, dt["W_tok_32"]), proj_fn(hc, dt["W_tok_16"])], dim=1)
                       if proj_fn is not None else (hc @ dt["W_tok"]))
                z24_u = z24 / torch.linalg.norm(z24, dim=1, keepdim=True).clamp_min(1e-8)
                z = torch.cat([torch.zeros((N, 16), dtype=z24_u.dtype, device=dev), math.sqrt(0.75) * z24_u], dim=1)
            else:
                z = proj_fn(hc, dt["W_tok"]) if proj_fn is not None else (hc @ dt["W_tok"])
                z = z / torch.linalg.norm(z, dim=1, keepdim=True).clamp_min(1e-8)
            z_i8 = torch.round(z * 127.0).clamp(-127.0, 127.0).to(torch.int8).view(B, L, 64) if need_query_z_i8 else None
            if not need_target_codes:
                return None, None, z_i8

        sp3 = torch.sqrt(p3_f.reshape(N, 20).clamp_min(0.0))
        if assign is not None:
            p3_vq = assign(sp3, dt["c256_sq"].unsqueeze(0), dt["c256_n2"].unsqueeze(0)).reshape(B, L)
            pq_u8 = assign(z, dt["pq_cb"], dt["pq_cb_n2"]).to(torch.int32)
            pq_u32 = (
                pq_u8[:, 0]
                | (pq_u8[:, 1] << 8)
                | (pq_u8[:, 2] << 16)
                | ((pq_u8[:, 3] & 0xFF) << 24)
            ).view(B, L)
        else:
            d2_p3 = dt["c256_n2"].unsqueeze(0) - 2.0 * (sp3 @ dt["c256_sq"].T)
            p3_vq = torch.argmin(d2_p3, dim=1).to(torch.uint8).view(B, L)
            pq_u32 = torch.zeros((N,), dtype=torch.int32, device=dev)
            for m in range(4):
                zm = z[:, m * 16 : (m + 1) * 16]
                cb_m = dt["pq_cb"][m]
                d2_m = dt["pq_cb_n2"][m].unsqueeze(0) - 2.0 * (zm @ cb_m.T)
                cm = torch.argmin(d2_m, dim=1).to(torch.int32)
                if m == 3:
                    pq_u32 = pq_u32 | ((cm & 0xFF) << 24)
                else:
                    pq_u32 = pq_u32 | (cm << (8 * m))
            pq_u32 = pq_u32.view(B, L)

        return p3_vq, pq_u32, z_i8

    def compute_target_tok_bias_u8(
        self,
        t_offsets: np.ndarray,
        t_aa_flat: np.ndarray,
        t_tok_pq4: np.ndarray,
    ) -> np.ndarray:
        return compute_tok_self_bias_i8_cpu(
            t_offsets, t_aa_flat, None, t_tok_pq4, self.cb_i8,
            self.kappa_over_cb_cb, self.half_w_ka, stride=1,
        )

    def build_query_buffers(
        self,
        s_offsets: np.ndarray,
        q_aa_flat: np.ndarray,
        q_conf_flat: np.ndarray,
        q_z_i8_flat: np.ndarray,
        c_cal: float,
        q_stride: int = 1,
        q_enc_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Build compact `66 B/res` query token buffers (`0` pre-expanded LUTs!)."""
        qz = np.ascontiguousarray(q_z_i8_flat, dtype=np.int8)
        if self.is_dual_depth and len(qz) > 0 and qz.shape[1] == 64:
            qz = self._apply_query_mol_fold_damping(s_offsets, q_aa_flat, q_conf_flat, qz, float(c_cal), int(q_stride), q_enc_mask)
        q_phi_u8 = self.phi_u8_from_conf(q_conf_flat, c_cal, enc_mask=q_enc_mask)
        q_tb_u8 = compute_tok_self_bias_i8_cpu(
            s_offsets, q_aa_flat, qz, None, self.cb_i8,
            self.kappa_over_q_q, self.half_w_ka, stride=int(q_stride),
        )
        if q_enc_mask is not None:
            q_tb_u8 = np.where(q_enc_mask > 0, q_tb_u8, np.uint8(0))
        return {
            "q_z_i8": qz,
            "q_phi_u8": q_phi_u8,
            "q_tok_bias_u8": q_tb_u8,
            "cb_i8": self.cb_i8,
            "c256_f32": self.c256_f32,
            "exp_prof_lut": self.exp_prof_lut,
            "phi_t_lut8": self.phi_t_lut8(c_cal),
            "w_tok": float(self.w_tok_star),
            "kappa_over_denom": float(self.kappa_over_q_cb),
            "psi_tok": float(self.psi_star),
        }

    def _apply_query_mol_fold_damping(
        self,
        s_offsets: np.ndarray,
        q_aa_flat: np.ndarray,
        q_conf_flat: np.ndarray,
        qz_in: np.ndarray,
        c_cal: float,
        q_stride: int,
        q_enc_mask: np.ndarray | None,
    ) -> np.ndarray:
        """Enforce non-inflating [0.5 * Phi_mol * z12_hat ; sqrt(3/4) * z24_hat] across Pass 1 and Pass 2.

        Zero empirical window or length constants:
          - `q_stride == 1` (protein): `Phi_mol` from mean finite confidence over sense residues (`aa < 20`).
          - `q_stride == 3` (3-phase DNA strand): `Phi_mol` from peak `self.half_w_ka`-codon sliding-segment
            mean finite confidence strictly within uninterrupted sense runs (`aa < 20`, resetting at stop or
            ambiguous codons so unrelated short ORFs never concatenate), preserving coding foldability on
            50-AA short reads and frameshifted exons with bit-exact `revcomp` symmetry.
        """
        out = np.array(qz_in, dtype=np.int8, copy=True)
        zf = out.astype(np.float32)
        zf = np.where(np.isfinite(zf), zf, np.float32(0.0))
        cf_all = np.asarray(q_conf_flat, dtype=np.float64)
        cf_fin = np.isfinite(cf_all)
        denom = max(0.05, float(c_cal) - float(self.mu_conf_rev))
        c_fixed = math.sqrt(0.75)
        w_seg = max(1, int(self.half_w_ka))
        Ns = len(s_offsets) - 1
        for si in range(Ns):
            s0, s1 = int(s_offsets[si]), int(s_offsets[si + 1])
            if s1 <= s0:
                continue
            if q_stride == 1:
                valid = (q_aa_flat[s0:s1] < 20) & cf_fin[s0:s1]
                if q_enc_mask is not None:
                    valid = valid & (q_enc_mask[s0:s1] > 0)
                mc = float(np.mean(cf_all[s0:s1][valid])) if np.any(valid) else 0.0
            else:
                mc = 0.0
                for ph in range(3):
                    sl_p = slice(s0 + ph, s1, 3)
                    aa_p = q_aa_flat[sl_p]
                    if len(aa_p) == 0:
                        continue
                    valid_p = (aa_p < 20) & cf_fin[sl_p]
                    if q_enc_mask is not None:
                        valid_p = valid_p & (q_enc_mask[sl_p] > 0)
                    if not np.any(valid_p):
                        continue
                    cf_p = cf_all[sl_p]
                    # Evaluate sliding `w_seg` peak mean strictly within uninterrupted sense runs
                    # (`valid_p == True`), resetting at stop/ambiguous codons (`valid_p == False`).
                    pad_v = np.empty(len(valid_p) + 2, dtype=bool)
                    pad_v[0] = False
                    pad_v[1:-1] = valid_p
                    pad_v[-1] = False
                    edges = np.flatnonzero(pad_v[1:] != pad_v[:-1])
                    for r0, r1 in zip(edges[0::2], edges[1::2]):
                        run_len = int(r1 - r0)
                        if run_len <= 0:
                            continue
                        vals_r = cf_p[r0:r1]
                        if run_len <= w_seg:
                            # Short uninterrupted ORFs (< half_w_ka = 23 AA) are weighted by `run_len / w_seg`?
                            # Wait: on a 50-AA 150bp read, `run_len == 50 >= 23` -> full `w_seg`!
                            # What if an entire query is only 15 AA (< 23 AA, total phase length `len(aa_p) < w_seg`)?
                            # Use `w_eff = min(len(aa_p), w_seg)` so genuinely tiny < 23-AA short queries keep full mean,
                            # while a 10-AA random micro-ORF inside a 500-codon non-coding strand divides by `w_seg = 23` (or requires `run_len` vs `w_eff`)!
                            w_eff = min(len(aa_p), w_seg)
                            if run_len <= w_eff:
                                mc_r = float(np.sum(vals_r)) / float(max(1, w_eff))
                            else:
                                mc_r = float(np.mean(vals_r))
                        else:
                            cs_r = np.empty(run_len + 1, dtype=np.float64)
                            cs_r[0] = 0.0
                            np.cumsum(vals_r, out=cs_r[1:])
                            mc_r = float(np.max((cs_r[w_seg:] - cs_r[:-w_seg]) / float(w_seg)))
                        if mc_r > mc:
                            mc = mc_r
            phi_m = float(np.clip((mc - float(self.mu_conf_rev)) / denom, 0.0, 1.0))
            s_w = 0.5 * phi_m
            z12 = zf[s0:s1, :16]
            z24 = zf[s0:s1, 16:]
            n12 = np.linalg.norm(z12, axis=1, keepdims=True)
            n24 = np.linalg.norm(z24, axis=1, keepdims=True)
            has_r = (n12 + n24).squeeze(-1) > 1e-3
            if np.any(has_r):
                z12_u = np.where(n12 > 1e-4, z12 / np.maximum(1e-4, n12), 0.0)
                z24_u = np.where(n24 > 1e-4, z24 / np.maximum(1e-4, n24), 0.0)
                z_new = np.concatenate([s_w * z12_u, c_fixed * z24_u], axis=1)
                z_new = np.where(np.isfinite(z_new), z_new, 0.0)
                out[s0:s1][has_r] = np.clip(np.rint(z_new[has_r] * 127.0), -127.0, 127.0).astype(np.int8)
        return out

    def attach_to_q_gpu(self, q_gpu: dict | None, q_tok: dict | None, dev: torch.device) -> None:
        if q_gpu is None or q_tok is None:
            return
        dt = self._dev_tensors(dev)
        # The alignment workspace owns the device copy. The host reference
        # is already kept in _host_tok, including during model reloading.
        q_gpu["q_z_i8"] = torch.from_numpy(q_tok["q_z_i8"])
        q_gpu["q_phi_u8"] = torch.from_numpy(q_tok["q_phi_u8"]).to(dev, non_blocking=True)
        q_gpu["q_tok_bias_u8"] = torch.from_numpy(q_tok["q_tok_bias_u8"]).to(dev, non_blocking=True)
        q_gpu["_tok_cb_i8"] = dt["d_cb_i8"]
        q_gpu["_tok_c256_f32"] = dt["d_c256_f32"]
        q_gpu["_tok_exp_prof_lut"] = dt["d_exp_prof_lut"]
        q_gpu["_tok_meta"] = {
            "phi_t_lut8": q_tok["phi_t_lut8"],
            "exp_prof_lut": q_tok["exp_prof_lut"],
            "w_tok": float(q_tok["w_tok"]),
            "kappa_over_denom": float(q_tok["kappa_over_denom"]),
            "psi_tok": float(q_tok["psi_tok"]),
        }
        q_gpu["_host_tok"] = q_tok


_CACHED_TOK_MANIFOLD: UniversalTokenManifold | None = None
_TOK_TRIED = False


def load_default_token_manifold() -> UniversalTokenManifold | None:
    global _CACHED_TOK_MANIFOLD, _TOK_TRIED
    if _TOK_TRIED:
        return _CACHED_TOK_MANIFOLD
    _TOK_TRIED = True
    if _DEFAULT_NPZ.is_file():
        try:
            _CACHED_TOK_MANIFOLD = UniversalTokenManifold(_DEFAULT_NPZ)
        except Exception:
            _CACHED_TOK_MANIFOLD = None
    return _CACHED_TOK_MANIFOLD


_CACHED_LEGACY_TOK_MANIFOLD: UniversalTokenManifold | None = None
_LEGACY_TOK_TRIED = False


def load_legacy_token_manifold() -> UniversalTokenManifold | None:
    global _CACHED_LEGACY_TOK_MANIFOLD, _LEGACY_TOK_TRIED
    if _LEGACY_TOK_TRIED:
        return _CACHED_LEGACY_TOK_MANIFOLD
    _LEGACY_TOK_TRIED = True
    if _LEGACY_V2_NPZ.is_file():
        try:
            _CACHED_LEGACY_TOK_MANIFOLD = UniversalTokenManifold(_LEGACY_V2_NPZ)
        except Exception:
            _CACHED_LEGACY_TOK_MANIFOLD = None
    return _CACHED_LEGACY_TOK_MANIFOLD
