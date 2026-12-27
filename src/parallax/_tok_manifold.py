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

_DEFAULT_NPZ = Path(__file__).resolve().parent / "_data" / "univ_tok_p3_v2.npz"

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
        self.model_sha256 = str(d["model_sha256"].item()) if "model_sha256" in d.files else ""
        self.mu_aa = np.ascontiguousarray(d["mu_aa"], dtype=np.float32)            # (22, 1024)
        self.W_tok = np.ascontiguousarray(d["W_tok"], dtype=np.float32)            # (1024, 64)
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
        phi = np.clip((conf.astype(np.float32) - np.float32(self.mu_conf_rev)) / np.float32(denom), 0.0, 1.0)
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
        *, _scratch=None,
    ):
        """Project ProstT5 hidden states & 3Di posteriors directly on device in-flight.

        Uses fixed-order row-local CUDA assignment (`_assignment.nearest` + `_assignment.project_linear`)
        when available so every persisted token code is invariant to batch height and block partitioning.
        Returns `(p3_vq_u8 (B, L), tok_pq4_u32 (B, L), z_i8 (B, L, 64) | None)`.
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
        # index_select produces private FP32 storage. The subtraction
        # promotes BF16 exactly, with no need to materialize a float input.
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
        z = proj_fn(hc, dt["W_tok"]) if proj_fn is not None else (hc @ dt["W_tok"])
        z = z / torch.linalg.norm(z, dim=1, keepdim=True).clamp_min(1e-8)

        # The search side consumes the unquantized-direction byte vector,
        # never the database-only centroid IDs. Keep their construction local
        # to the index builder or a caller asking for both outputs.
        z_i8 = torch.round(z * 127.0).clamp(-127.0, 127.0).to(torch.int8).view(B, L, 64) if need_query_z_i8 else None
        if not need_target_codes:
            return None, None, z_i8

        # 1-byte Hellinger 256-VQ of 3Di posterior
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
