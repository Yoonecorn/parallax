# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
&nbsp; Python 3.10+ · [Release v1.4.3](https://github.com/openevidence/parallax/releases/tag/v1.4.3) · [Changelog](CHANGELOG.md)

**PARALLAX** finds remote evolutionary and structural homologs directly from protein or raw DNA sequences—including short reads and frameshifted long reads—with zero dataset-specific tuning. One default covers `blastp`, `blastx`, `tblastn`, and `tblastx` and writes standard 12-column BLAST tabular (`outfmt 6`) output, alongside a pure-CPU `--fast` mode that requires no GPU or neural runtime.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*Two atoms of iron — 4-minute visual overview ([full 1080p60 MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

---

## Performance at a Glance

![PARALLAX Benchmark Comparison](figures/fig_parallax_benchmarks.png)

- **Deep remote homology across proteins and DNA:** On open structural benchmarks, PARALLAX leads Foldseek-ProstT5 by more than 11 points on protein superfamily accuracy and outperforms sequence aligners by 2.9× to 6.8× on translated DNA, short reads, and frameshifted reads—while cutting reversed-sequence protein decoy hits more than twentyfold (0 and 3 vs. 64 and 86).
- **Strict low-identity generalization:** Across six family-disjoint benchmarks restricted to at most 30% sequence identity, PARALLAX averages 0.544 superfamily AUC1 (0.709 F1) with only two decoy queries across six thousand queries.
- **Real genome annotation:** Searching 2,317 archaeal *Sulfolobus* coding sequences against 558,661 Swiss-Prot proteins finds 1,631 annotated genes at strict significance (+218 over DIAMOND ultra-sensitive frameshift mode) in 2.0 minutes on a single GPU.
- **Pure-CPU option (`--fast`):** Runs entirely in portable C++ with zero GPU or PyTorch import, annotates *Sulfolobus* against Swiss-Prot in seconds under 1 GB of RAM, and bridges long insertions and introns cleanly.
- **Zero tuning knobs and calibrated nulls:** Every statistical parameter is derived analytically from sequence and structural substitution matrices (zero open empirical constants), returning zero false calls across random-sequence controls up to 1.12 million targets.

| Benchmark | PARALLAX (GPU) | PARALLAX `--fast` (CPU) | Strongest Incumbent |
|---|---:|---:|---:|
| SCOPe40 protein (superfamily AUC1 / decoys) | **0.698** / **0** | 0.213 / 0 | Foldseek-ProstT5: 0.583 / 64 |
| CATH40 protein (superfamily AUC1 / decoys) | **0.656** / **3** | 0.233 / 0 | Foldseek-ProstT5: 0.531 / 86 |
| CATH40 full DNA `blastx` (superfamily AUC1) | **0.651** | 0.227 | DIAMOND `--ultra-sensitive -F 15`: 0.225 |
| CATH40 300-bp short reads (superfamily AUC1) | **0.566** | 0.183 | DIAMOND `--ultra-sensitive -F 15`: 0.180 |
| CATH40 5% frameshift DNA (superfamily AUC1) | **0.609** | 0.104 | DIAMOND `--ultra-sensitive -F 15`: 0.090 |
| *Sulfolobus* archaeal CDS vs. Swiss-Prot (genes) | **1,631** | 1,378 | DIAMOND `--ultra-sensitive -F 15`: 1,413 |

---

## Install & Quick Start

Precompiled wheels ship portable multi-core C++ libraries and multi-architecture CUDA kernels on Linux.

```bash
pip install parallax-align

# Download the prebuilt UniProtKB/Swiss-Prot index (works for both GPU and --fast CPU)
parallax download-db swissprot

# Or download the compact sequence-only index for --fast CPU mode
parallax download-db swissprot --fast
```

### Command-Line Usage

```bash
# Default structural search (GPU or CPU)
parallax makedb -i targets.faa -d targets.pxdb
parallax blastp -d targets.pxdb -q proteins.faa -o hits_protein.tsv
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits_dna.tsv.gz
parallax tblastn -q proteins.faa -s contigs.fna -o hits_tblastn.tsv
parallax tblastx -q contigs_a.fna -s contigs_b.fna -o hits_tblastx.tsv

# Fast pure-CPU search (no GPU or PyTorch required; native frameshift alignment)
parallax blastx --fast -d targets.pxdb -q reads.fastq.gz -o hits_fast.tsv --threads 16
parallax blastp --fast -d targets.pxdb -q proteins.faa -o hits_fast_bp.tsv --threads 16
```

### Python API & Single-Cell `.pbx` Input

```python
import parallax
from parallax.fast_cpu import fast_search

db = parallax.download_db("swissprot")

# Full structural search
hits = parallax.search("reads.fna", db, out_tsv="hits.tsv")

# Fast pure-CPU search reusing the same index
fast_search("reads.fna", db, out_tsv="hits_fast.tsv", mode="blastx")

# Select expressed or marker proteins directly from a .pbx atlas (zero extra dependencies)
parallax.select_fasta_from_pbx("dataset.pbx", "proteome.faa", "markers.faa")
```

You can also pass a local `.pbx` file or URL straight to the CLI with `-q dataset.pbx` or `--pbx dataset.pbx` to search expressed or cluster-marker genes without writing intermediate scripts.

---

## How It Works

In default mode, PARALLAX uses a frozen ProstT5 encoder to predict per-residue structural alphabets, confidence scores, and sequence profiles, storing them in compact memory-mapped database blocks. During search, fast structural and sequence prefilters feed a frameshift-aware dynamic programming aligner that scores both amino-acid evolution and structural geometry jointly, refines hits through a second iterative pass over aligned footprints, and calibrates every E-value against sequence composition and reversed-target controls. Passing `--fast` switches to a pure-C++ BLOSUM62 spaced-seed and banded frameshift aligner calibrated with leave-target-out background evidence.

## Tradeoffs & Scope

- **Default GPU mode vs. `--fast` CPU mode:** On Ada/Hopper (`sm_89`/`sm_90`) Linux GPUs, default two-pass structural mode runs natively via `libcuda` with zero PyTorch import, using 2.0–2.8 GiB of GPU memory and finishing 10,000 proteins against 558,661 Swiss-Prot targets in 1.7 minutes and 2,317 *Sulfolobus* coding sequences in 2.0 minutes on a single H100 (falling back automatically to the PyTorch CUDA/CPU backend on older CUDA GPUs and CPU). When CPU-only execution or sub-1 GB RAM matters most, `--fast` finishes the same searches in portable C++ under 1 GB of RAM.
- **Pretrained encoder overlap:** ProstT5 was pretrained on UniRef50 and AlphaFoldDB, the same open structural corpus used by Foldseek-ProstT5.
- **Platform notes:** `--fast` uses OpenMP multi-threading on Linux and runs single-threaded on macOS; DNA windows over 12 kb tile with 3 kb overlap.

## History, Citation & License

- Reproduce open benchmarks & null controls: `python3 benchmarks/reproduce.py --quick` (offline) or `python3 benchmarks/reproduce.py --all --data-dir ./data`
- Full release notes: [CHANGELOG.md](CHANGELOG.md) (archived per-version benchmark tables in [docs/BENCHMARK_HISTORY.md](docs/BENCHMARK_HISTORY.md)).
- Released under the [MIT License](LICENSE).

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {1.4.3},
  url     = {https://github.com/openevidence/parallax},
  note    = {Corresponding author: OpenEvidence}
}
```
