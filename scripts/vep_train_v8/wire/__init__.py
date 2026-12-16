# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` `PVVEP08` wire format, 64B-aligned layout, and pure-NumPy inference.

Does NOT eagerly import `export.py` (which uses PyTorch) so importing `vep_train_v8.wire`
keeps `'torch' not in sys.modules` (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

from typing import Final

from .format import (
    MmapPvvep08Model,
    Pvvep08Header,
    compute_pvvep08_header_crc32c,
    parse_fusion_mode,
)
from .layout import (
    PvvepMemberView,
    TensorSpec,
    align64,
    blis_linear_numpy,
    compute_member_layout,
    pack_linear_blis_packed_weights,
    pack_member_into_payload,
    read_member_view,
    tensor_specs_evo_v6,
    tensor_specs_struct3d_v4,
)
from .numpy_infer import (
    numpy_infer_pvvep08_evo,
    numpy_infer_pvvep08_struct3d,
    quarantine_struct3d_query_edges_numpy,
)

__all__: Final[tuple[str, ...]] = (
    "MmapPvvep08Model",
    "Pvvep08Header",
    "PvvepMemberView",
    "TensorSpec",
    "align64",
    "blis_linear_numpy",
    "compute_member_layout",
    "compute_pvvep08_header_crc32c",
    "numpy_infer_pvvep08_evo",
    "numpy_infer_pvvep08_struct3d",
    "pack_linear_blis_packed_weights",
    "pack_member_into_payload",
    "parse_fusion_mode",
    "quarantine_struct3d_query_edges_numpy",
    "read_member_view",
    "tensor_specs_evo_v6",
    "tensor_specs_struct3d_v4",
)
