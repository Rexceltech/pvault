# `pvault` Official Pre-Trained Model Weights License

Copyright (C) 2026 RexCelTech (`<support@rexceltech.com>`).

## Scope

This document governs **official pre-trained model weight files** (`*.pvvep`, `*.pvtopo`, `*.pt`, and companion exported weight binaries) published and distributed by **RexCelTech** for `pvault`:

- **Official Pre-Trained Weights (`pvault-VEP` / `PVVEP*` incl. `PVVEP08`, `pvault-Topo` / `PVTOPO*` incl. `PVTOPO05`, `*.pvvep`, `*.pvtopo`, `*.pt`)**: Non-commercial **`CC-BY-NC-4.0`** with commercial dual licensing available (Sections 1–2).
- **Source Code**: Source code in this repository is licensed separately under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [`LICENSE`](LICENSE).
- **Third-Party Trained Weights**: If you train your own weights from scratch using the open-source training scripts in this repository on your own data, those weights are owned and controlled by you and are **not** subject to this Model Weights License.

---

## 1. Non-Commercial Open License (`CC-BY-NC-4.0`)

Unless you have obtained a separate Commercial License from RexCelTech (Section 2), all official pre-trained **`pvault-VEP` (`PVVEP*`, `*.pvvep`)** and **`pvault-Topo` (`PVTOPO*`, `*.pvtopo`)** model weights distributed by RexCelTech are licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License (`SPDX-License-Identifier: CC-BY-NC-4.0`)**.

Under `CC-BY-NC-4.0`, you are free to:
- **Share** — copy and redistribute the official pre-trained model weights in any medium or format for non-commercial purposes.
- **Adapt** — fine-tune, distill, convert, or build upon the official pre-trained model weights for non-commercial purposes (including academic research, public benchmarks such as ProteinGym, and non-commercial scientific evaluation).

Under the following terms:
- **Attribution** — you must give appropriate credit to RexCelTech / `pvault` (see [`CITATION.cff`](CITATION.cff) and [`NOTICE.md`](NOTICE.md)), provide a link to the license, and indicate if changes were made.
- **NonCommercial** — you may **not** use official pre-trained model weights (or fine-tuned/distilled derivatives thereof) for commercial purposes, including embedding them in commercial products, paid SaaS/API platforms, proprietary drug discovery/protein engineering pipelines, or internal commercial R&D workflows, without a Commercial License.

Full legal code: <https://creativecommons.org/licenses/by-nc/4.0/legalcode>

---

## 2. Commercial Dual Licensing & Clean-Room Training Provenance

All biological sequence and structural corpora used by RexCelTech to train official `pvault` models (`PVVEP*` and `PVTOPO*`) are strictly commercial-permissive (`CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, `MIT`, `Apache-2.0`; zero OPM, PDBTM, TopDB, or DeepTMHMM2 training labels — see [`NOTICE.md`](NOTICE.md)), enabling clean commercial dual licensing without third-party non-commercial taint.

Organizations wishing to license official `pvault-VEP` (`PVVEP*`) or `pvault-Topo` (`PVTOPO*`) weights for commercial use, or obtain commercial `pvault` source licensing and enterprise support, may contact RexCelTech:

- **Contact**: [support@rexceltech.com](mailto:support@rexceltech.com)
- **Hosted Service**: [pvault.rexceltech.com](https://pvault.rexceltech.com)

---

## 3. Disclaimer of Warranty

THE MODEL WEIGHTS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, CLINICAL ACCURACY, AND NONINFRINGEMENT. MODEL PREDICTIONS ARE FOR RESEARCH AND COMPUTATIONAL SCREENING PURPOSES AND ARE NOT INTENDED AS STANDALONE MEDICAL OR DIAGNOSTIC ADVICE.
