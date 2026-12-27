"""Behavioral, algebraic, multi-block/resume invariance, revcomp symmetry, and legacy-index
compatibility tests for PARALLAX v1.3.0 Dual-Depth (Midpoint L12 + Final L24) Manifold."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from parallax import engine as eng, modes as md
from parallax._fold_manifold import UniversalFoldManifold
from parallax._relative import RelativeEncoder
from parallax._tok_manifold import load_default_token_manifold
from parallax.esm3di import ParallaxProstT5
from parallax.tables import AA_ALPHABET, protein_to_aa_idx


_CODON_FOR_AA = {
    "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
    "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTT",
    "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
    "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
}
_COMP_DNA = str.maketrans("ACGTacgt", "TGCAtgca")


def _revcomp(dna: str) -> str:
    return dna.translate(_COMP_DNA)[::-1]


def test_dual_depth_bundled_manifolds_and_nyholt_spectral_law():
    """Verify bundled v3 Dual-Depth token manifold (16:48) and Midpoint L12 fold manifold mathematical invariants."""
    from parallax._tok_manifold import load_legacy_token_manifold
    tm = load_default_token_manifold()
    tm_leg = load_legacy_token_manifold()
    assert tm is not None and tm_leg is not None
    assert tm.is_dual_depth and tm.format_id == "univ_tok_dual_v3"
    assert not tm_leg.is_dual_depth
    assert tm.W_tok_mid.shape == (1024, 16)
    assert tm.W_tok.shape == (1024, 48)
    assert tm.mu_aa_mid.shape == (22, 1024)
    assert tm.mu_aa.shape == (22, 1024)
    assert math.isclose(tm.w_tok_star + tm.w_3di_star, 1.0, rel_tol=1e-6)
    assert 0.85 <= tm.gapped_lam_scale <= 1.0

    fmm_p = Path(eng.__file__).resolve().parent / "_data" / eng.UNIV_FOLD_MID_FILENAME
    assert fmm_p.is_file()
    fmm = UniversalFoldManifold(fmm_p)
    z_raw = np.load(fmm_p, allow_pickle=False)
    r_null = float(z_raw["r_12_24_null"])
    assert 0.0 < r_null < 1.0
    assert math.isclose(fmm.stouffer_denom, math.sqrt(2.0 * (1.0 + r_null)), rel_tol=1e-6)
    assert math.isclose(fmm.log_meff_nyholt, math.log(2.0 - r_null * r_null), rel_tol=1e-6)
    assert 0.0 <= fmm.log_meff_nyholt <= math.log(2.0)

    fm_top = UniversalFoldManifold(Path(eng.__file__).resolve().parent / "_data" / eng.UNIV_FOLD_FILENAME)
    assert fm_top.dual_b_max(fmm) >= fm_top.b_max


def test_relative_encoder_and_prostt5_single_pass_midpoint_parity():
    """Verify RelativeEncoder (and HF T5EncoderModel when transformers is installed) produces exact unit-RMS midpoint hidden states."""
    import importlib.util
    raw_cfg = {
        "model_type": "t5",
        "vocab_size": 32,
        "d_model": 64,
        "d_kv": 16,
        "d_ff": 128,
        "num_layers": 4,
        "num_heads": 4,
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "dropout_rate": 0.0,
        "layer_norm_epsilon": 1e-6,
        "dense_act_fn": "relu",
        "feed_forward_proj": "relu",
        "is_gated_act": False,
        "is_decoder": False,
        "is_encoder_decoder": False,
        "use_cache": False,
    }
    torch.manual_seed(20261227)
    icfg = SimpleNamespace(**raw_cfg, _attn_implementation="eager")
    rel_bb = RelativeEncoder(icfg).eval()
    for p_w in rel_bb.parameters():
        torch.nn.init.normal_(p_w, std=0.5)

    ids = torch.tensor([[1, 5, 9, 12, 18, 2, 0, 0], [1, 4, 7, 11, 15, 19, 21, 2]], dtype=torch.long)
    am = (ids != 0).long()
    with torch.no_grad():
        out_rel = rel_bb(ids, am, return_midpoint=True)
        assert out_rel.mid_hidden_state is not None
        hm_rel = out_rel.mid_hidden_state[:, 1:-1, :]

        # Reference manual block-by-block roll up to li_mid = 4 // 2 - 1 = 1
        x_ref = rel_bb.encoder.embed_tokens(ids)
        bias_ref = rel_bb._bias(am, x_ref.dtype)
        for li_r in range(2):
            x_ref = rel_bb.encoder.block[li_r](x_ref, bias_ref)
        xf = x_ref[:, 1:-1, :].float()
        hm_ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x_ref.dtype)

        assert torch.allclose(hm_rel[0, :4], hm_ref[0, :4], atol=1e-5)
        assert torch.allclose(hm_rel[1, :6], hm_ref[1, :6], atol=1e-5)
        rms0 = hm_rel[0, :4].pow(2).mean(dim=-1).sqrt()
        assert torch.allclose(rms0, torch.ones_like(rms0), atol=1e-4)
        # Verify 1-block encoder returns finite mid_hidden_state (never None)
        cfg1 = dict(raw_cfg, num_layers=1)
        rel1 = RelativeEncoder(SimpleNamespace(**cfg1, _attn_implementation="eager")).eval()
        for p_w in rel1.parameters():
            torch.nn.init.normal_(p_w, std=0.5)
        out1 = rel1(ids, am, return_midpoint=True)
        assert out1.mid_hidden_state is not None and torch.all(torch.isfinite(out1.mid_hidden_state))

        # Unconditional ParallaxProstT5 midpoint forwarding check (works even without transformers installed!)
        pp_rel = ParallaxProstT5.__new__(ParallaxProstT5)
        torch.nn.Module.__init__(pp_rel)
        pp_rel.backbone = rel_bb
        pp_rel._init_heads(64, "mlp")
        pp_rel.eval()
        _, _, h_pp, hm_pp = pp_rel(ids, am, need_pssm=False, return_midpoint=True)
        assert hm_pp is not None and torch.allclose(hm_pp[0, :4], hm_rel[0, :4], atol=1e-5)

        if importlib.util.find_spec("transformers") is not None:
            hf_mod = ParallaxProstT5(raw_cfg, head_pssm_type="mlp").eval()
            hf_mod.backbone.load_state_dict(rel_bb.state_dict(), strict=True)
            _, _, h_hf, hm_hf = hf_mod(ids, am, need_pssm=False, return_midpoint=True)
            assert hm_hf is not None and hm_hf.shape == h_hf.shape == (2, 6, 64)
            assert torch.allclose(hm_hf[0, :4], hm_rel[0, :4], atol=1e-5)
            assert torch.allclose(hm_hf[1, :6], hm_rel[1, :6], atol=1e-5)


def test_non_inflating_mol_fold_damping_and_revcomp_bit_exactness():
    """Verify unfolded decoys zero Byte 0 (L12) without inflating Bytes 1..3 (L24), and blastx revcomp is bit-exact."""
    tm = load_default_token_manifold()
    rng = np.random.default_rng(77)

    # 1. Protein query: folded (conf = 0.85) vs unfolded decoy (conf = mu_conf_rev - 0.05)
    L = 60
    s_off = np.array([0, L, 2 * L], dtype=np.int64)
    q_aa = rng.integers(0, 20, size=2 * L, dtype=np.uint8)
    z12 = rng.normal(size=(2 * L, 16)).astype(np.float32)
    z12 /= np.linalg.norm(z12, axis=1, keepdims=True)
    z24 = rng.normal(size=(2 * L, 48)).astype(np.float32)
    z24 /= np.linalg.norm(z24, axis=1, keepdims=True)
    z_in = np.clip(np.rint(np.concatenate([0.5 * z12, math.sqrt(0.75) * z24], axis=1) * 127.0), -127, 127).astype(np.int8)

    q_cf = np.concatenate([
        np.full(L, 0.88, dtype=np.float32),
        np.full(L, float(tm.mu_conf_rev) - 0.04, dtype=np.float32),
    ])
    buf = tm.build_query_buffers(s_off, q_aa, q_cf, z_in, c_cal=0.6901, q_stride=1)
    qz_out = buf["q_z_i8"]

    # Unfolded sequence 1 has Byte 0 (dims 0..15) identically zeroed AND dims 16..63 un-inflated (~sqrt(0.75)*127 = 110)!
    assert np.all(qz_out[L:, :16] == 0)
    l24_norms_unfolded = np.linalg.norm(qz_out[L:, 16:].astype(np.float32) / 127.0, axis=1)
    assert np.allclose(l24_norms_unfolded, math.sqrt(0.75), atol=0.03)
    # Folded sequence 0 retains full 0.5 norm on dims 0..15!
    l12_norms_folded = np.linalg.norm(qz_out[:L, :16].astype(np.float32) / 127.0, axis=1)
    assert np.allclose(l12_norms_folded, 0.5, atol=0.03)

    # 2. 5-frameshift coding DNA strand (q_stride = 3): active-triplet max preserves full L12 weight & exact revcomp!
    aa20 = list(AA_ALPHABET[:20])
    pep = "".join(rng.choice(aa20, size=75))
    cds = "".join(_CODON_FOR_AA[ch] for ch in pep)
    # Insert two +1 frameshifts so single frames are fragmented across phases 0, 1, 2
    fs_dna = cds[:75] + "A" + cds[75:150] + "C" + cds[150:]
    rc_dna = _revcomp(fs_dna)

    from parallax.tables import dna_to_2strand_codons
    _, f1, _, r1 = dna_to_2strand_codons(fs_dna)
    _, f2, _, r2 = dna_to_2strand_codons(rc_dna)
    assert np.array_equal(f1, r2) and np.array_equal(r1, f2)

    # Construct synthetic confidence high only along the active reading frame of each segment
    M = len(f1) // 3
    cf_strand = np.full(len(f1), 0.44, dtype=np.float32)
    enc_strand = np.ones(len(f1), dtype=np.uint8)
    for k in range(M):
        active_ph = 0 if k < 25 else (1 if k < 50 else 2)
        if f1[3 * k + active_ph] < 20:
            cf_strand[3 * k + active_ph] = 0.87
    z_s = rng.normal(size=(len(f1), 64)).astype(np.float32)
    z_s[:, :16] /= np.linalg.norm(z_s[:, :16], axis=1, keepdims=True) / 0.5
    z_s[:, 16:] /= np.linalg.norm(z_s[:, 16:], axis=1, keepdims=True) / math.sqrt(0.75)
    z_s_i8 = np.clip(np.rint(z_s * 127.0), -127, 127).astype(np.int8)

    b_fwd = tm.build_query_buffers(np.array([0, len(f1)], dtype=np.int64), f1, cf_strand, z_s_i8, 0.6901, q_stride=3, q_enc_mask=enc_strand)
    b_rc = tm.build_query_buffers(np.array([0, len(r2)], dtype=np.int64), r2, cf_strand, z_s_i8, 0.6901, q_stride=3, q_enc_mask=enc_strand)
    assert np.array_equal(b_fwd["q_z_i8"], b_rc["q_z_i8"])
    assert np.array_equal(b_fwd["q_tok_bias_u8"], b_rc["q_tok_bias_u8"])
    assert float(np.mean(np.linalg.norm(b_fwd["q_z_i8"][:3 * M, :16].astype(np.float32) / 127.0, axis=1))) > 0.45


def test_legacy_vs_dual_depth_index_manifold_dispatch(tmp_path: Path):
    """Verify tok_manifold_for_index dispatches v3 Dual-Depth to v1.3 indexes and legacy v2 to pre-v1.3 indexes."""
    from parallax._tok_manifold import load_legacy_token_manifold
    tm_v3 = load_default_token_manifold()
    tm_v2 = load_legacy_token_manifold()
    mock_models = SimpleNamespace(tok_manifold=tm_v3, tok_manifold_legacy=tm_v2)

    idx_new = SimpleNamespace(has_dual_depth_tok=True)
    idx_old = SimpleNamespace(has_dual_depth_tok=False)

    assert eng.tok_manifold_for_index(mock_models, idx_new) is tm_v3
    assert eng.tok_manifold_for_index(mock_models, idx_old) is tm_v2


def test_dual_depth_stouffer_corroboration_recovers_midpoint_homolog_without_inflating_null():
    """Behavioral test (zero new imports): strong midpoint L12 fold match + moderate L24 match lifts B_fold
    above single-layer L24 while uncorrelated noise stays bounded by Nyholt spectral log(2 - r^2) subtraction."""
    fm_top = UniversalFoldManifold(Path(eng.__file__).resolve().parent / "_data" / eng.UNIV_FOLD_FILENAME)
    fmm_path = Path(eng.__file__).resolve().parent / "_data" / "univ_pq_fr_mid12_v1.npz"
    assert fmm_path.is_file(), "Missing bundled midpoint L12 fold manifold"
    fm_mid = UniversalFoldManifold(fmm_path)

    rng = np.random.default_rng(20261227)
    n_t = 8
    t_off = np.arange(0, (n_t + 1) * 150, 150, dtype=np.int64)

    # Target 0 shares the exact midpoint L12 prototype with Query 0, while having orthogonal L24 codes!
    q_top = (fm_top.mu_raw_np + 0.15 * rng.normal(size=(1, 1024))).astype(np.float32)
    q_mid = (fm_mid.mu_raw_np[None, :] + fm_mid.pq_centroids_univ[:, 0, :].reshape(1, 1024)).astype(np.float32)

    from parallax.quantize import encode_pq60
    t_top_vecs = (fm_top.mu_raw_np[None, :] + 0.25 * rng.normal(size=(n_t, 1024))).astype(np.float32)
    t_mid_vecs = (fm_mid.mu_raw_np[None, :] + 0.25 * rng.normal(size=(n_t, 1024))).astype(np.float32)
    # Plant strong midpoint L12 homology on target 0 (and pure noise on target 1)
    t_mid_vecs[0] = q_mid[0]

    c_top = t_top_vecs - fm_top.mu_raw_np[None, :]
    c_top /= np.maximum(1e-8, np.linalg.norm(c_top, axis=1, keepdims=True))
    tpq_top = encode_pq60(c_top, fm_top.pq_centroids_univ, device="cpu")

    c_mid = t_mid_vecs - fm_mid.mu_raw_np[None, :]
    c_mid /= np.maximum(1e-8, np.linalg.norm(c_mid, axis=1, keepdims=True))
    tpq_mid = encode_pq60(c_mid, fm_mid.pq_centroids_univ, device="cpu")

    mid_view = SimpleNamespace(
        n_targets=n_t, t_pq=tpq_mid, pq_centroids=fm_mid.pq_centroids_univ,
        has_tok_store=True, _fm_cache=None,
        get_target_fold_gate=lambda _cc: np.ones(n_t, dtype=np.float64),
    )
    blk = SimpleNamespace(
        n_targets=n_t, t_pq=tpq_top, t_pq_mid=tpq_mid, pq_centroids=fm_top.pq_centroids_univ,
        has_tok_store=True, _fm_cache=None,
        get_target_fold_gate=lambda _cc: np.ones(n_t, dtype=np.float64),
        get_mid_view=lambda _fmm: mid_view,
    )
    pq = np.array([0, 0], dtype=np.int32)
    pt = np.array([0, 1], dtype=np.int32)
    plen = np.array([150, 150], dtype=np.int32)
    qfc = np.array([0.85], dtype=np.float32)

    b_single = fm_top.compute_pair_b_nats_blastp(pq, pt, plen, t_off, q_top, blk, q_fold_conf=qfc, device="cpu")
    assert hasattr(fm_top, "compute_dual_pair_b_nats_blastp"), "v1.2.0 lacks Dual-Depth Stouffer B_fold"
    b_dual = fm_top.compute_dual_pair_b_nats_blastp(
        pq, pt, plen, t_off, q_top, blk, q_mid_pooled_raw=q_mid, fm_mid=fm_mid, q_fold_conf=qfc, device="cpu",
    )
    assert float(b_dual[0]) > float(b_single[0]) + 3.0
    assert float(b_dual[0]) <= fm_top.dual_b_max(fm_mid) + 1e-6


def test_nonfinite_foldability_all_x_padding_and_orf_stop_reset():
    """Verify -W error NaN/Inf foldability sanitization, all-X target padding invariance, and blastx stop-codon reset."""
    import warnings
    from parallax.quantize import encode_pq60

    tm = load_default_token_manifold()
    fm_top = UniversalFoldManifold(Path(eng.__file__).resolve().parent / "_data" / eng.UNIV_FOLD_FILENAME)
    fm_mid = UniversalFoldManifold(Path(eng.__file__).resolve().parent / "_data" / "univ_pq_fr_mid12_v1.npz")
    rng = np.random.default_rng(20261228)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. All-X target batch-padding invariance (solo width 10 vs padded width 100 -> 0 Byte-0 mismatches!)
        h24_x = torch.randn(1, 100, 1024, dtype=torch.float32)
        h12_x = torch.randn(1, 100, 1024, dtype=torch.float32)
        p3_raw = torch.randn(1, 100, 20, dtype=torch.float32)
        p3_x = torch.softmax(p3_raw, dim=-1)
        p3_x[:, 10:, :] = 1e-6
        p3_x[:, 10:, 0] = 1.0 - 19e-6
        aa_x = torch.full((1, 100), 21, dtype=torch.long)
        _, pq_solo, _ = tm.project_batch_on_device(
            h24_x[:, :10], p3_x[:, :10], aa_x[:, :10], need_query_z_i8=False, need_target_codes=True, h_mid_f=h12_x[:, :10],
        )
        _, pq_pad, _ = tm.project_batch_on_device(
            h24_x, p3_x, aa_x, need_query_z_i8=False, need_target_codes=True, h_mid_f=h12_x,
        )
        assert np.array_equal(pq_solo.numpy()[:, :10], pq_pad.numpy()[:, :10])

        # 2. NaN / +/-Inf foldability sanitization in _tok_manifold & _fold_manifold (never clobbers valid frames or b_top!)
        aa_q = np.array([i % 20 for i in range(30)], dtype=np.uint8)
        cf_q = np.full(30, 0.88, dtype=np.float32)
        cf_q[3] = np.nan
        cf_q[7] = np.inf
        cf_q[11] = -np.inf
        qz_raw = np.clip(np.rint(rng.normal(0.0, 40.0, size=(30, 64))), -127, 127).astype(np.int8)
        qbuf = tm.build_query_buffers(np.array([0, 30], dtype=np.int64), aa_q, cf_q, qz_raw, 0.6901, q_stride=1)
        assert np.all(np.isfinite(qbuf["q_phi_u8"])) and qbuf["q_phi_u8"][3] == 0

        n_t = 4
        t_off = np.arange(0, (n_t + 1) * 120, 120, dtype=np.int64)
        q_top = (fm_top.mu_raw_np[None, :] + fm_top.pq_centroids_univ[:, 0, :].reshape(1, 1024)).astype(np.float32)
        q_mid = (fm_mid.mu_raw_np[None, :] + fm_mid.pq_centroids_univ[:, 0, :].reshape(1, 1024)).astype(np.float32)
        tpq_t = encode_pq60((q_top - fm_top.mu_raw_np) / np.linalg.norm(q_top - fm_top.mu_raw_np), fm_top.pq_centroids_univ.astype(np.float32), device="cpu")
        tpq_m = encode_pq60((q_mid - fm_mid.mu_raw_np) / np.linalg.norm(q_mid - fm_mid.mu_raw_np), fm_mid.pq_centroids_univ.astype(np.float32), device="cpu")
        tpq_t4 = np.repeat(tpq_t, n_t, axis=0)
        tpq_m4 = np.repeat(tpq_m, n_t, axis=0)

        class _Blk:
            n_targets = n_t
            has_tok_store = True
            t_pq = tpq_t4
            t_pq_mid = tpq_m4
            pq_centroids = fm_top.pq_centroids_univ
            _fm_cache = None
            _mid_view = None
            def get_target_fold_gate(self, _cc): return np.ones(n_t, dtype=np.float64)
            def get_mid_view(self, fmm): return eng._MidFoldBlockView(self, fmm.pq_centroids_univ)

        blk = _Blk()
        b_bp = fm_top.compute_dual_pair_b_nats_blastp(
            np.array([0, 1], dtype=np.int32), np.array([0, 1], dtype=np.int32), np.array([120, 120], dtype=np.int32),
            t_off, np.repeat(q_top, 2, axis=0), blk, q_mid_pooled_raw=np.repeat(q_mid, 2, axis=0), fm_mid=fm_mid,
            q_fold_conf=np.array([np.nan, 0.88], dtype=np.float32), c_cal=0.6901, device="cpu",
        )
        assert np.all(np.isfinite(b_bp)) and b_bp[0] == 0.0 and b_bp[1] > 4.0

        win_top = np.repeat(q_top[:, None, :], 3, axis=1)
        win_mid = np.repeat(q_mid[:, None, :], 3, axis=1)
        wfc = np.array([[np.nan, 0.88, -np.inf]], dtype=np.float32)
        b_bx = fm_top.compute_dual_pair_b_nats_blastx(
            np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), np.array([360], dtype=np.int32),
            t_off, win_top, wfc, 0.6901, blk, win_mid_emb_raw=win_mid, fm_mid=fm_mid, device="cpu",
        )
        assert np.all(np.isfinite(b_bx)) and b_bx[0] > 4.0

        # 3. Stop-codon ORF reset on 1,500-nt unfolded DNA (stops every ~15 codons must NOT concatenate across ORFs!)
        n_pos = 1500
        aa_rand = rng.integers(0, 20, size=n_pos, dtype=np.uint8)
        for ph in range(3):
            aa_rand[ph::45] = 20
        cf_rand = np.clip(rng.normal(tm.mu_conf_rev, 0.14, size=n_pos), 0.1, 0.95).astype(np.float32)
        qz_u = np.zeros((n_pos, 64), dtype=np.int8)
        qz_u[:, 0] = 100
        qz_u[:, 16] = 100
        qb_r = tm.build_query_buffers(np.array([0, n_pos], dtype=np.int64), aa_rand, cf_rand, qz_u, 0.6901, q_stride=3)
        assert int(np.max(np.abs(qb_r["q_z_i8"][:, :16]))) <= 12


def test_mixed_block_manifold_consistency_and_execution_index(tmp_path: Path):
    """Verify ParallaxIndex and execution_index enforce uniform tok_manifold_id and transfer t_pq_mid across blocks."""
    import json
    from parallax._execution import execution_index

    def _make_two_block_idx(root: Path, b0_man: str | None, b1_man: str | None, top_man: str | None):
        (root / "blocks").mkdir(parents=True)
        np.save(root / "t_emb_mean.npy", np.zeros(1024, dtype=np.float32))
        np.save(root / "pq_centroids.npy", np.zeros((64, 256, 16), dtype=np.float32))
        for bi, (nm, bm_tok) in enumerate((("tA", b0_man), ("tB", b1_man))):
            bd = root / "blocks" / f"b{bi:04d}"
            bd.mkdir()
            (bd / "names.txt").write_text(f"{nm}\n")
            np.save(bd / "t_offsets.npy", np.array([0, 12], dtype=np.int64))
            for col, dt in (("t_aa", np.uint8), ("t_3di", np.uint8), ("t_bias", np.uint8), ("t_p3_vq", np.uint8), ("t_tok_bias", np.uint8)):
                np.save(bd / f"{col}.npy", np.full(12, bi + 1, dtype=dt))
            np.save(bd / "t_rvq.npy", np.zeros(12, dtype=np.uint16))
            np.save(bd / "t_tok_pq4.npy", np.zeros(12, dtype=np.uint32))
            np.save(bd / "t_tau.npy", np.ones(1, dtype=np.float32))
            np.save(bd / "t_pq.npy", np.full((1, 64), bi + 1, dtype=np.uint8))
            np.save(bd / "t_pq_mid.npy", np.full((1, 64), bi + 11, dtype=np.uint8))
            bm = {"block_id": bi, "n_targets": 1, "total_aa": 12}
            if bm_tok is not None:
                bm["tok_manifold"] = bm_tok
            (bd / "block_meta.json").write_text(json.dumps(bm))
        man = {
            "format_version": 2, "scoring_version": eng.SCORING_VERSION,
            "t_bias_model": eng.T_BIAS_MODEL_ID, "t_conf_packed": True,
            "n_blocks": 2, "total_targets": 2, "total_aa": 24,
        }
        if top_man is not None:
            man["tok_manifold"] = top_man
        (root / "manifest.json").write_text(json.dumps(man))
        return eng.ParallaxIndex(root)

    ix_ok = _make_two_block_idx(tmp_path / "ok_v3", "univ_tok_dual_v3", "univ_tok_dual_v3", "univ_tok_dual_v3")
    ex_ok = execution_index(ix_ok)
    assert ix_ok.has_tok_store and ix_ok.has_dual_depth_tok
    assert ex_ok.has_tok_store and ex_ok.has_dual_depth_tok
    assert len(ex_ok.blocks) == 1 and ex_ok.blocks[0].t_pq_mid is not None and ex_ok.blocks[0].t_pq_mid.shape == (2, 64)
    assert set(ex_ok.blocks[0].t_pq_mid[:, 0].tolist()) == {11, 12}

    for sub, top_m in (("mix_noman", None), ("mix_withman", "univ_tok_dual_v3")):
        ix_m = _make_two_block_idx(tmp_path / sub, "univ_tok_dual_v3", "univ_tok_p3_v2", top_m)
        ex_m = execution_index(ix_m)
        assert not ix_m.has_tok_store and not ix_m.has_dual_depth_tok
        assert not ex_m.has_tok_store and not ex_m.has_dual_depth_tok
        assert ex_m.blocks[0].t_pq_mid is None


def test_index_reuse_marker_retain_and_copy_into_transfers_t_pq_mid(tmp_path: Path):
    """Verify _index_reuse.marker, PreviousBlock.retain, and Transfer.transfer preserve t_pq_mid.npy byte-for-byte."""
    import contextlib, hashlib, json
    from parallax import _index_reuse as ir

    root = tmp_path / "reuse_db"
    bd = root / "blocks" / "b0000"
    bd.mkdir(parents=True)
    np.save(root / "t_emb_mean.npy", np.zeros(1024, dtype=np.float32))
    np.save(root / "pq_centroids.npy", np.zeros((64, 256, 16), dtype=np.float32))

    seq0 = protein_to_aa_idx("ACDEFGHIKLMNPQRSTVWY")
    seq1 = protein_to_aa_idx("MNPQRSTVWYACDEFGHIKL")
    recs = sorted([("s0", seq0), ("s1", seq1)], key=lambda kv: ir._key(memoryview(kv[1])))
    aa_cat = np.concatenate([r[1] for r in recs])
    offs = np.array([0, len(recs[0][1]), len(aa_cat)], dtype=np.int64)
    (bd / "names.txt").write_text("".join(f"{r[0]}\n" for r in recs))
    np.save(bd / "t_offsets.npy", offs)
    np.save(bd / "t_aa.npy", aa_cat)
    np.save(bd / "t_3di.npy", np.arange(len(aa_cat), dtype=np.uint8))
    np.save(bd / "t_rvq.npy", np.arange(len(aa_cat), dtype=np.uint16))
    np.save(bd / "t_bias.npy", np.zeros(len(aa_cat), dtype=np.uint8))
    np.save(bd / "t_pq.npy", np.array([np.full(64, 3, dtype=np.uint8), np.full(64, 7, dtype=np.uint8)]))
    np.save(bd / "t_p3_vq.npy", np.full(len(aa_cat), 5, dtype=np.uint8))
    np.save(bd / "t_tok_pq4.npy", np.full(len(aa_cat), 99, dtype=np.uint32))
    np.save(bd / "t_tok_bias.npy", np.full(len(aa_cat), 2, dtype=np.uint8))
    np.save(bd / "t_tau.npy", np.array([1.1, 1.2], dtype=np.float32))
    expected_mid = np.array([np.arange(64, dtype=np.uint8), np.arange(64, 128, dtype=np.uint8)])
    np.save(bd / "t_pq_mid.npy", expected_mid)
    meta = {"block_id": 0, "n_targets": 2, "total_aa": len(aa_cat)}
    (bd / "block_meta.json").write_text(json.dumps(meta))

    dig_fn = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    m1 = ir.marker(bd, b"key123", dig_fn)
    np.save(bd / "t_pq_mid.npy", expected_mid ^ np.uint8(1))
    m2 = ir.marker(bd, b"key123", dig_fn)
    assert m1 != m2, "marker() must commit t_pq_mid.npy!"
    np.save(bd / "t_pq_mid.npy", expected_mid)

    pb = ir.PreviousBlock(bd, meta)
    with contextlib.ExitStack() as st:
        pb.retain(st)
        assert (pb.folder / "t_pq_mid.npy").is_file()
        tr = ir.Transfer([pb])
        dst_3di = np.zeros(len(aa_cat), dtype=np.uint8)
        dst_rvq = np.zeros(len(aa_cat), dtype=np.uint16)
        dst_tok = (
            np.zeros(len(aa_cat), dtype=np.uint8),
            np.zeros(len(aa_cat), dtype=np.uint32),
            np.zeros(len(aa_cat), dtype=np.uint8),
            np.zeros(2, dtype=np.float32),
            np.zeros((2, 64), dtype=np.uint8),
        )
        tr.transfer([recs[0][1], recs[1][1]], offs, dst_3di, dst_rvq, tok_arrays=dst_tok)
        assert tr.missing == 0 and np.array_equal(dst_tok[4], expected_mid)


def test_iterative_retrieve_seed_columns_and_modes_dual_depth_corroboration():
    """Verify _iterative._retrieve_seed_columns unions L12 barycenters and modes._blastp_chunk_against_block passes q_mid_pooled."""
    from parallax import _iterative as it
    from parallax.evalue import EValueCalibrator
    from parallax.quantize import encode_pq60

    fm_top = UniversalFoldManifold(Path(eng.__file__).resolve().parent / "_data" / eng.UNIV_FOLD_FILENAME)
    fm_mid = UniversalFoldManifold(Path(eng.__file__).resolve().parent / "_data" / "univ_pq_fr_mid12_v1.npz")
    rng = np.random.default_rng(20261229)

    n_t = 6
    t_top_v = (fm_top.mu_raw_np[None, :] + 0.3 * rng.normal(size=(n_t, 1024))).astype(np.float32)
    t_mid_v = (fm_mid.mu_raw_np[None, :] + 0.3 * rng.normal(size=(n_t, 1024))).astype(np.float32)
    v_shared_mid = (fm_mid.mu_raw_np[None, :] + fm_mid.pq_centroids_univ[:, 3, :].reshape(1, 1024)).astype(np.float32)[0]
    t_mid_v[0] = v_shared_mid
    t_mid_v[1] = v_shared_mid
    ct = t_top_v - fm_top.mu_raw_np[None, :]; ct /= np.linalg.norm(ct, axis=1, keepdims=True)
    cm = t_mid_v - fm_mid.mu_raw_np[None, :]; cm /= np.linalg.norm(cm, axis=1, keepdims=True)
    tpq_t = encode_pq60(ct, fm_top.pq_centroids_univ.astype(np.float32), device="cpu")
    tpq_m = encode_pq60(cm, fm_mid.pq_centroids_univ.astype(np.float32), device="cpu")
    seqs_6 = ["ACDEFGHIKLMNPQRSTVWY", "CDEAFGHIKLMNPQRSTVWY", "DEFACGHIKLMNPQRSTVWY",
              "EFGADCHIKLMNPQRSTVWY", "FGHAECDIKLMNPQRSTVWY", "GHIAFCDEKLMNPQRSTVWY"]
    t_aa_all = np.concatenate([protein_to_aa_idx(s) for s in seqs_6])
    t_off_6 = np.arange(0, (n_t + 1) * 20, 20, dtype=np.int64)

    class _B:
        n_targets = n_t
        total_aa = n_t * 20
        has_tok_store = True
        t_offsets = t_off_6
        t_aa = t_aa_all
        t_3di = np.full(n_t * 20, 7 << 5, dtype=np.uint8)
        t_rvq = np.zeros(n_t * 20, dtype=np.uint16)
        t_bias = np.zeros(n_t * 20, dtype=np.uint8)
        t_p3_vq = np.zeros(n_t * 20, dtype=np.uint8)
        t_tok_pq4 = np.zeros(n_t * 20, dtype=np.uint32)
        t_tok_bias = np.zeros(n_t * 20, dtype=np.uint8)
        t_tau = np.ones(n_t, dtype=np.float32)
        t_pq = tpq_t
        t_pq_mid = tpq_m
        pq_centroids = fm_top.pq_centroids_univ
        names = [f"t{i}" for i in range(n_t)]
        _seq_digests_u64 = None
        _fm_cache = None
        _mid_view = None
        _host_contig = None
        _t_fold_gate_cache = None
        def get_target_tau(self): return self.t_tau
        def _target_views(self): return {'t_offsets': self.t_offsets, 't_aa': self.t_aa, 't_3di': self.t_3di, 't_rvq': self.t_rvq, 't_bias': self.t_bias}
        def get_target_fold_gate(self, _c): return np.ones(n_t, dtype=np.float64)
        def get_mid_view(self, fmm): return eng._MidFoldBlockView(self, fmm.pq_centroids_univ)

    blk = _B()
    idx_stub = SimpleNamespace(blocks=[blk], n_targets=n_t, total_aa=n_t * 20, has_tok_store=True, has_dual_depth_tok=True)
    mid_called = []
    orig_get_blk = fm_mid._get_blk
    def _spy_get_blk(b_o, dev_o):
        mid_called.append(True)
        return orig_get_blk(b_o, dev_o)
    fm_mid._get_blk = _spy_get_blk
    try:
        models_stub = SimpleNamespace(
            device="cpu", fold_manifold=fm_top, fold_manifold_mid=fm_mid,
            tok_manifold=load_default_token_manifold(), tok_manifold_legacy=None,
            c_cal=0.6901, rvq_cb=np.zeros((4, 16, 20), dtype=np.float32),
            rvq_conf_lut=np.ones(8, dtype=np.float32),
            cal_evo_blastp=EValueCalibrator(0.31, 0.13, 0.0, 0.4, 0.31, 0.13),
            cal_joint_blastp=EValueCalibrator(0.155, 0.05, 0.0, 0.4, 0.155, 0.05),
        )
        digs = [it.get_block_digests(blk)]
        res_sc = it._retrieve_seed_columns(
            np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32), np.array([1.0], dtype=np.float64),
            idx_stub, models_stub, digs,
        )
        assert res_sc is not None and len(mid_called) >= 1
    finally:
        fm_mid._get_blk = orig_get_blk

    dual_calls = []
    class _SpyFMTop:
        b_max = 4.0
        def supports_block(self, _b): return True
        def dual_b_max(self, _fmm): return 11.5
        def corrob_cal(self, _isp): return (0.155, 0.05, 3.0)
        def compute_dual_pair_b_nats_blastp(self, pq, pt, plen, toff, qp, b_o, q_mid_pooled_raw=None, fm_mid=None, **kw):
            dual_calls.append((q_mid_pooled_raw is not None, fm_mid is not None))
            return np.full(len(pq), 9.0, dtype=np.float64)

    models_m = SimpleNamespace(**{**models_stub.__dict__, "fold_manifold": _SpyFMTop()})
    q_aa = protein_to_aa_idx("ACDEFGHIKLMNPQRSTVWY")
    md._blastp_chunk_against_block(
        ["q0"], np.array([20], dtype=np.int32), np.array([0, 20], dtype=np.int64),
        q_aa, np.zeros(20, dtype=np.uint8), np.full(20, 0.5, dtype=np.float32),
        np.full(20, 0.5, dtype=np.float32), np.zeros(20, dtype=np.float32), np.zeros(20, dtype=np.float32),
        np.ones((1, 1024), dtype=np.float32), blk, idx_stub, models_m,
        evalue=10.0, max_target_seqs=10, use_joint_channel=True, use_dense_prefilter=True,
        use_layer2_comp=False, use_layer3_rev=False, q_gpu=None, use_gpu=False,
        t_accum=__import__("collections").defaultdict(float),
        preselected=(np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)),
        q_mid_pooled=np.full((1, 1024), 2.0, dtype=np.float32),
    )
    assert dual_calls == [(True, True)], f"Expected compute_dual_pair_b_nats_blastp with q_mid_pooled, got {dual_calls}"

