# Prebuilt Reference Databases & Hosting Plan

Building a full ProstT5-24L `.pxdb` index runs the 1.2B-parameter protein language model over every target residue (~18.8 min on a single H100 GPU for UniProtKB/Swiss-Prot's 576,073 proteins / 209.2M residues). Shipping SHA-256-verified prebuilt `.pxdb` archives removes that indexing barrier so both default structural searches and `--fast` CPU searches work immediately after `pip install parallax-align`.

## Live Prebuilt Databases

| Name | Source Release | License | Mode | Compressed Size | SHA-256 | Host |
|---|---|---|---|---:|---|---|
| `swissprot` | UniProtKB/Swiss-Prot 2026_04 (576,073 proteins) | CC BY 4.0 | Dual-Depth ProstT5-24L (`scoring_version=11`, works with default & `--fast`) | 1,800.2 MB (1.68 GiB) | `39d5b784c9ee038a1f55264f31d5aae5c4a9e14af9d27a563501b83beedba98d` | GitHub Releases (`v1.3.0`) |
| `swissprot-fast` | UniProtKB/Swiss-Prot 2026_04 (576,073 proteins) | CC BY 4.0 | Sequence-only `aa_only` (for `--fast`) | 116.9 MB | `43fa959300c4e2920ed29372916118cdada97572d047d92abfb0226f60a35bda` | GitHub Releases (`v0.13.0`) |

Both archives include `LICENSE_UNIPROT.txt` (CC BY 4.0 attribution, source URL, source SHA-256, and modification notice) and are verified byte-exact after round-trip extraction.

## Scaling Beyond GitHub Releases (Planned: Hugging Face Hub)

GitHub Releases caps single assets at 2 GiB, which fits Dual-Depth Swiss-Prot (1.68 GiB) and PDB (~300 MB) cleanly. Larger reference corpora — starting with **UniRef50** (~65M clusters, ~18B AA) — are planned for Hugging Face Hub using the multi-part shard manifest already supported in `src/parallax/_download_db.py` (per-shard SHA-256 verification and resumable HTTP Range downloads). `parallax download-db --list` lists only databases with live, verified download URLs.
