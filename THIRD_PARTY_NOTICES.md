# Third-Party Notices and Attribution

PARALLAX uses the following third-party pretrained model weights and open reference resources.

## ProstT5 (`Rostlab/ProstT5`)

In default structural mode, PARALLAX uses the frozen encoder backbone of **ProstT5** (`Rostlab/ProstT5`) to predict per-residue 3Di structural alphabets and residue representations from amino-acid sequences.

- **Paper:** Heinzinger, M., Weissenow, K., Sanchez, J. G., Henkel, A., Mirdita, M., Steinegger, M., & Rost, B. (2024). Bilingual language model for protein sequence and structure. *NAR Genomics and Bioinformatics*, 6(4), lqae150. https://doi.org/10.1093/nargab/lqae150
- **Source Repository:** https://github.com/mheinzinger/ProstT5
- **Model Weights:** https://huggingface.co/Rostlab/ProstT5
- **License:** MIT License

```text
MIT License

Copyright (c) 2023 Michael Heinzinger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Prebuilt Reference Databases

Optional prebuilt Swiss-Prot indexes downloaded via `parallax download-db swissprot` are derived from **UniProtKB/Swiss-Prot** (UniProt Consortium), distributed under the Creative Commons Attribution 4.0 International License (**CC BY 4.0**, https://creativecommons.org/licenses/by/4.0/). Each archive ships an embedded `LICENSE_UNIPROT.txt` with source URL, release date, and SHA-256 checksum.
