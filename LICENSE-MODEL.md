# `pvault` Official Pre-Trained Model Weights License

Copyright (C) 2026 RexCelTech (`<support@rexceltech.com>`).

## Scope

This document governs **official pre-trained model weight files** (`*.pvtopo`, `*.pvvep`, `*.pt`, and companion exported weight binaries) published and distributed by **RexCelTech** for `pvault`:

- **`pvault-Topo` (`PVTOPO04`, `pvtopo04_*.pvtopo`)**: Commercial-permissive **`CC-BY-4.0`** (Section 1).
- **`pvault-VEP` (`PVVEP*`, `*.pvvep`)**: Non-commercial **`CC-BY-NC-4.0`** with commercial dual licensing available (Sections 2–3).
- **Source Code**: Source code in this repository is licensed separately under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [`LICENSE`](LICENSE).
- **Third-Party Trained Weights**: If you train your own weights from scratch using the open-source training scripts in this repository on your own data, those weights are owned and controlled by you and are **not** subject to this Model Weights License.

---

## 1. Commercial-Permissive License for `PVTOPO04` (`CC-BY-4.0`)

Official pre-trained **`PVTOPO04`** topology and sorting-signal model weights (`pvtopo04_5fold.pvtopo`, `pvtopo04_fold0.pvtopo`, and companion `PVTOPO04` checkpoints) distributed by RexCelTech are trained exclusively on commercial-permissive experimental corpora (`CC-BY-4.0` / `CC0-1.0` Swiss-Prot, MemProtMD, PDB, and AlphaFold DB; zero OPM, PDBTM, TopDB, or DeepTMHMM2 training labels) and are licensed under the **Creative Commons Attribution 4.0 International License (`SPDX-License-Identifier: CC-BY-4.0`)**.

Under `CC-BY-4.0`, you are free to (for **both commercial and non-commercial** purposes):
- **Share** — copy and redistribute the `PVTOPO04` model weights in any medium or format.
- **Adapt** — fine-tune, distill, convert, embed, or build commercial and non-commercial products, APIs, and biotechnology/pharmaceutical R&D pipelines upon the `PVTOPO04` model weights.

Under the following terms:
- **Attribution** — you must give appropriate credit to RexCelTech / `pvault` (see [`CITATION.cff`](CITATION.cff) and [`NOTICE.md`](NOTICE.md)), provide a link to the license, and indicate if changes were made.

Full legal code: <https://creativecommons.org/licenses/by/4.0/legalcode>

---

## 2. Non-Commercial Open License for `PVVEP*` (`CC-BY-NC-4.0`)

Unless you have obtained a separate Commercial License from RexCelTech (Section 3), official pre-trained **`pvault-VEP` (`PVVEP*`, `*.pvvep`)** model weights distributed by RexCelTech are licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (`SPDX-License-Identifier: CC-BY-NC-4.0`)**.

Under `CC-BY-NC-4.0`, you are free to:
- **Share** — copy and redistribute the `PVVEP*` model weights in any medium or format for non-commercial purposes.
- **Adapt** — fine-tune, distill, convert, or build upon the `PVVEP*` model weights for non-commercial purposes (including academic research, public benchmarks such as ProteinGym, and non-commercial scientific evaluation).

Under the following terms:
- **Attribution** — you must give appropriate credit to RexCelTech / `pvault` (see [`CITATION.cff`](CITATION.cff) and [`NOTICE.md`](NOTICE.md)), provide a link to the license, and indicate if changes were made.
- **NonCommercial** — you may **not** use official `PVVEP*` pre-trained model weights (or fine-tuned/distilled derivatives thereof) for commercial purposes, including embedding them in commercial products, paid SaaS/API platforms, proprietary drug discovery/protein engineering pipelines, or internal commercial R&D workflows, without a Commercial License.

Full legal code: <https://creativecommons.org/licenses/by-nc/4.0/legalcode>

---

## 3. Commercial Dual Licensing (`PVVEP*` & Enterprise Support)

All biological sequence and structural corpora used by RexCelTech to train official `pvault` models are strictly commercial-permissive (`CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, `MIT`, `Apache-2.0`; see [`NOTICE.md`](NOTICE.md)).

Organizations wishing to use official `pvault-VEP` (`PVVEP*`) weights or obtain commercial `pvault` source licensing and enterprise support may contact RexCelTech:

- **Contact**: [support@rexceltech.com](mailto:support@rexceltech.com)
- **Hosted Service**: [pvault.rexceltech.com](https://pvault.rexceltech.com)

---

## 4. Disclaimer of Warranty

THE MODEL WEIGHTS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, CLINICAL ACCURACY, AND NONINFRINGEMENT. MODEL PREDICTIONS ARE FOR RESEARCH AND COMPUTATIONAL SCREENING PURPOSES AND ARE NOT INTENDED AS STANDALONE MEDICAL OR DIAGNOSTIC ADVICE.
