# SPDX-License-Identifier: AGPL-3.0-or-later
"""Option-A 48-cell calibration subpackage (package root stays zero-`torch` via `option_a_bins`)."""

from __future__ import annotations

from .option_a_bins import (
    OPTION_A_NUM_CELLS,
    load_option_a_cell_weights,
    option_a_cell_index,
    option_a_cell_labels,
    option_a_neff_bin_index,
    option_a_seq_len_bin_index,
    option_a_stratum_index,
)

__all__ = [
    "OPTION_A_NUM_CELLS",
    "load_option_a_cell_weights",
    "option_a_cell_index",
    "option_a_cell_labels",
    "option_a_neff_bin_index",
    "option_a_seq_len_bin_index",
    "option_a_stratum_index",
]
