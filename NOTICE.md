# Software & Dataset Licensing Notice (`pvault`)

## 1. Software License (`AGPL-3.0-or-later`)

Copyright (C) 2026 Graham Heffern (`<graham.heffern@rexceltech.com>`).

`pvault` is free software: you can redistribute it and/or modify it under the terms of the **GNU Affero General Public License** as published by the Free Software Foundation, either **version 3 of the License**, or (at your option) any later version (`SPDX-License-Identifier: AGPL-3.0-or-later`).

See [`LICENSE`](LICENSE) for the full text of the GNU Affero General Public License v3.0.

**Commercial Dual Licensing:** Commercial licenses for proprietary or closed-source use without `AGPL-3.0-or-later` copyleft obligations are available from RexCelTech. For commercial licensing inquiries, contact <support@rexceltech.com>.

### 1.1 Official Pre-Trained Model Weights (`CC-BY-NC-4.0` / Commercial Dual License)

Official pre-trained model weight files (`*.pvvep`, `*.pvtopo`, `*.pt`) distributed by RexCelTech are licensed separately from the source code under **Creative Commons Attribution-NonCommercial 4.0 International (`CC-BY-NC-4.0`)** with Commercial Dual Licensing available from RexCelTech — see [`LICENSE-MODEL.md`](LICENSE-MODEL.md). All public biological sequence and structural datasets used to train official models are strictly commercial-permissive (Section 3 below). Weights trained independently by third parties using the open-source training scripts on their own data are owned by the party that trained them.

---

## 2. Third-Party Rust Crate Dependencies

All third-party Rust dependencies linked into `pvault` are licensed under FSF-certified `AGPLv3`-compatible permissive licenses:
- `MIT OR Apache-2.0` (`serde`, `serde_json`, `rayon`, `clap`, `bytemuck`, `roaring`, `memmap2`, `rustix`, `proptest`, `criterion`, `anyhow`, `nonmax`, `tempfile`, `simdutf8`, `parking_lot`, `smallvec`, `getrandom`)
- `Unlicense OR MIT` (`memchr`)
- `MIT` (`bytes`, `lz4_flex`, `zstd`, `tokio`, `schemars`)
- `Apache-2.0` (`object_store`)
- `BSD-2-Clause` / `BSD-3-Clause` (`tikv-jemallocator`, `crc32c`)
- `Zlib` (`flate2` / `zlib-rs`)
- `Unicode-3.0` (Unicode table crates)

---

## 3. Public Biological & Structural Dataset Attributions (Commercial & Open Use)

`.pvault` and `.p3d` archives ingested from public biological databases incorporate data made available under **Creative Commons Zero (`CC0 1.0` Public Domain Dedication)**, **U.S. Public Domain (`17 U.S.C. § 105`)**, or **Creative Commons Attribution 4.0 International (`CC-BY 4.0`)**, all of which permit both open-source and commercial use:

1. **Pfam & InterPro (`EMBL-EBI`) — `CC0 1.0` (Public Domain Dedication):**
   - Paysan-Lafosse, T. et al. *InterPro in 2022.* Nucleic Acids Research (2023).
   - Mistry, J. et al. *Pfam: The protein families database in 2021.* Nucleic Acids Research (2021).
   - License: [Creative Commons Zero v1.0 Universal (`CC0 1.0`)](https://creativecommons.org/publicdomain/zero/1.0/).
2. **UniProtKB (`Swiss-Prot`, `TrEMBL`) & UniRef (`UniRef100`, `UniRef90`, `UniRef50`, `UniRef30`) — `CC-BY 4.0`:**
   - The UniProt Consortium. *UniProt: the Universal Protein Knowledgebase.* Nucleic Acids Research (2023).
   - License: [Creative Commons Attribution 4.0 International (`CC-BY 4.0`)](https://creativecommons.org/licenses/by/4.0/).
3. **Worldwide Protein Data Bank (`wwPDB` — `RCSB PDB`, `PDBe`, `PDBj`) — `CC0 1.0` (Public Domain Dedication):**
   - wwPDB Consortium. *Protein Data Bank: the single global archive for 3D macromolecular structure data.* Nucleic Acids Research (2019).
   - License: [Creative Commons Zero v1.0 Universal (`CC0 1.0`)](https://creativecommons.org/publicdomain/zero/1.0/).
4. **AlphaFold Protein Structure Database (`Google DeepMind` & `EMBL-EBI`) — `CC-BY 4.0`:**
   - Varadi, M. et al. *AlphaFold Protein Structure Database in 2024: providing structure coverage for over 214 million protein sequences.* Nucleic Acids Research (2024).
   - Jumper, J. et al. *Highly accurate protein structure prediction with AlphaFold.* Nature (2021).
   - License: [Creative Commons Attribution 4.0 International (`CC-BY 4.0`)](https://creativecommons.org/licenses/by/4.0/).
5. **ColabFoldDB (`uniref30`, `colabfold_envdb`, `MGnify`, `BFD`, `SMAG`, `MetaEuk`, `TOPAZ`, `MGV`, `GPD`) — `CC-BY 4.0` / `CC0 1.0`:**
   - Mirdita, M. et al. *ColabFold: making protein folding accessible to all.* Nature Methods (2022).
   - Richardson, L. et al. *MGnify: the microbiome sequence data analysis resource in 2023.* Nucleic Acids Research (2023).
   - License: [Creative Commons Attribution 4.0 International (`CC-BY 4.0`)](https://creativecommons.org/licenses/by/4.0/) / `CC0 1.0`.
6. **NCBI Taxonomy & RefSeq (`NIH` / `NLM` / `NCBI`) — Public Domain (`17 U.S.C. § 105` / `CC0 1.0`):**
   - Schoch, C. L. et al. *NCBI Taxonomy: a comprehensive update on curation, resources and tools.* Database (2020).
7. **PROSITE (`SIB Swiss Institute of Bioinformatics`) — `CC-BY 4.0`:**
   - Embedded 1,304-pattern `ExPASy` `prosite.dat` `TYPE=PATTERN` motif catalog in `crates/core/src/prosite/catalog_data.rs`.
   - Sigrist, C. J. A. et al. *New and continuing developments at PROSITE.* Nucleic Acids Research (2013).
   - License: [Creative Commons Attribution 4.0 International (`CC-BY 4.0`)](https://creativecommons.org/licenses/by/4.0/).
8. **BioLiP2 / `kad-ecoli/mmCIF2BioLiP` Non-Biological Artifact Ligand Filter (`BSD-2-Clause`):**
   - Incorporates the 463-code non-biological crystallization/solvent artifact exclusion table in `crates/core/src/types/raw_p3d/biolip2.rs`, derived from `kad-ecoli/mmCIF2BioLiP` (`artifact_list`).
   - Copyright (c) 2022–2024, Chengxin Zhang & Yang Zhang Lab (`kad-ecoli/mmCIF2BioLiP`), licensed under the **BSD 2-Clause License** (`SPDX-License-Identifier: BSD-2-Clause`).
   - Zhang, C., Zhang, X., Freddolino, P. L. & Zhang, Y. *BioLiP2: an updated structure database for biologically relevant ligand–protein interactions.* Nucleic Acids Research 52(D1), D404–D412 (2024).
   - Source: <https://github.com/kad-ecoli/mmCIF2BioLiP> (`BSD-2-Clause`: redistribution and use in source and binary forms, with or without modification, are permitted provided that the above copyright notice, this list of conditions, and the standard BSD 2-Clause disclaimer are retained).
9. **Empirical Bayes Obligate Cofactor & Outer-Membrane β-Barrel Table (`UniProtKB/Swiss-Prot` `CC-BY 4.0` × `Pfam-A` `CC0 1.0`):**
   - Embedded static lookup table in `crates/core/src/types/raw_p3d/pfam_cofactors.rs`, derived reproducibly from reviewed `UniProtKB/Swiss-Prot` (`CC-BY 4.0`) and `Pfam-A` (`CC0 1.0`).
10. **ProteinMPNN & LigandMPNN/MembraneMPNN Architectures, Exporter & Parity Test Fixture (`MIT`):**
   - `crates/3d/src/mpnn` implements a pure-Rust inference engine compatible with checkpoints from `dauparas/ProteinMPNN` (`v_48_020.pt`, `v_48_002.pt`, `soluble_v_48_020.pt`, MIT License) and `dauparas/LigandMPNN` (`per_residue_label_membrane_mpnn_v_48_020.pt`, MIT License); `scripts/export-mpnn-weights.py` converts those official MIT `.pt` checkpoints into `PVMPNN01` sidecars without PyTorch, and `crates/3d/tests/fixtures/mpnn_golden_logits.bin` stores deterministic reference parity test vectors.
   - Dauparas, J. et al. *Robust deep learning-based protein sequence design using ProteinMPNN.* Science 378(6615), 49–56 (2022). Source: <https://github.com/dauparas/ProteinMPNN> (`MIT`).
   - Dauparas, J. et al. *Atomic context-conditioned protein sequence design using LigandMPNN.* Nature Methods 22, 1110–1116 (2025). Source: <https://github.com/dauparas/LigandMPNN> (`MIT`).
