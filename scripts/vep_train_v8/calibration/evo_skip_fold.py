# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-`torch` L-BFGS-B solver & canonical wire-folding SSOT for `EvoTowerV6` skip recalibration."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize  # type: ignore[import-untyped]

from ..constants import PVVEP08_MAX_POTTS_TEMP
from ..data.evo_features import EvoV6SampleRecord

EVO_RECALIB_SCHEMA_VERSION: Final[str] = "PVVEP08_EVO_SKIP_RECALIB_V1"
SITE_SKIP_NAMES: Final[tuple[str, ...]] = ("pssm", "clade_jump", "clade_depth", "boltz_b4", "boltz_b16", "boltz_e34")
SKIP_IS_TANH: Final[tuple[bool, ...]] = (False, True, True, False, False, False)
E34_SKIP_IDX: Final[int] = 5
_BOUND_HIT_TOL: Final[float] = 1.0e-4
_CONST_LOGIT_BOUND: Final[float] = 11.5
_BIAS_SHIFT_BOUND: Final[float] = 15.0
_MIN_RATIO: Final[float] = 1.0e-6
_MAX_RATIO: Final[float] = 10.0
_CHUNK_ROWS: Final[int] = 65_536


class RecalibParamMode(StrEnum):
    """Closed unsupervised recalibration parameterization (`1-T` vs bug-fixed `2-T`)."""

    ONE_TEMP_SKIPS = "one_temp_skips"
    TWO_TEMP_SKIPS = "two_temp_skips"


class SkipGateParamMode(StrEnum):
    """Closed skip-gate folding family (exact algebraic bijection to `EvoTowerV6` wire weights)."""

    CONSTANT = "constant"
    BIAS_SHIFTED = "bias_shifted"


class SkipRecalibScope(StrEnum):
    """Closed site-skip scope optimized during unsupervised `EvoTowerV6` recalibration."""

    ALL = "all"
    E34_ONLY = "e34_only"


@dataclass(slots=True)
class ExtractedEvoRecalibBases:
    """WT-conditioned Hop-OFF sufficient-statistic bases cached from one forward pass."""

    h_gnn: NDArray[np.float32]
    c_j_nn: NDArray[np.float32]
    c_j_gdca_learned: NDArray[np.float32]
    c_j_gdca_ungated: NDArray[np.float32]
    u_skips: NDArray[np.float32]
    z_orig: NDArray[np.float32]
    q_targets: NDArray[np.float32]
    w_imp: NDArray[np.float64]
    w_unw: NDArray[np.float64]
    skip_max_scales: tuple[float, ...]
    gdca_max_scale: float
    use_gauss_dca_skip: bool
    num_proteins: int
    num_positions: int
    num_homolog_sites: int
    sampling_diagnostics: dict[str, Any]
    verify_samples: list[EvoV6SampleRecord]


def sigmoid_f64(x: NDArray[np.float64] | float) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))


def skip_gate_val_and_deriv(z: NDArray[np.float64] | float, max_scale: float, is_tanh: bool) -> tuple[NDArray[np.float64] | float, NDArray[np.float64] | float]:
    """Canonical `EvoTowerV6` site-skip gate value and derivative `(g, dg/dz)` for scalar or array logits."""
    if isinstance(z, float):
        if is_tanh:
            tv = math.tanh(z)
            return max_scale * tv, max_scale * (1.0 - tv * tv)
        sv = float(sigmoid_f64(z))
        return max_scale * sv, max_scale * sv * (1.0 - sv)
    if is_tanh:
        tv_a = np.tanh(z)
        return max_scale * tv_a, max_scale * (1.0 - tv_a * tv_a)
    sv_a = sigmoid_f64(z)
    return max_scale * sv_a, max_scale * sv_a * (1.0 - sv_a)


def eval_nll_and_grad(
    theta: NDArray[np.float64],
    bases: ExtractedEvoRecalibBases,
    param_mode: RecalibParamMode,
    gate_mode: SkipGateParamMode,
    skip_scope: SkipRecalibScope = SkipRecalibScope.ALL,
) -> tuple[float, NDArray[np.float64]]:
    is_two = param_mode is RecalibParamMode.TWO_TEMP_SKIPS
    is_const = gate_mode is SkipGateParamMode.CONSTANT
    is_e34_only = skip_scope is SkipRecalibScope.E34_ONLY
    use_gdca = bases.use_gauss_dca_skip
    b_h = math.exp(float(theta[0]))
    if is_two:
        r_jn = math.exp(float(theta[1]))
        off_s = 3 if use_gdca else 2
        if use_gdca:
            if is_const:
                sig_g = float(sigmoid_f64(float(theta[2])))
                c_g = bases.gdca_max_scale * sig_g
                dc_g = bases.gdca_max_scale * sig_g * (1.0 - sig_g)
            else:
                c_g = math.exp(float(theta[2]))
                dc_g = c_g
        else:
            c_g = dc_g = 0.0
    else:
        r_jn, off_s, c_g, dc_g = 1.0, 1, 0.0, 0.0
    active_skips: tuple[int, ...] = (E34_SKIP_IDX,) if is_e34_only else tuple(range(6))
    s_params = theta[off_s : off_s + len(active_skips)]

    n_tot = bases.num_positions
    inv_w = 1.0 / max(float(np.sum(bases.w_imp)), 1.0e-15)
    loss_acc = 0.0
    grad = np.zeros_like(theta, dtype=np.float64)
    jg_src = bases.c_j_gdca_ungated if (is_two and is_const) else bases.c_j_gdca_learned

    for s0 in range(0, n_tot, _CHUNK_ROWS):
        s1 = min(s0 + _CHUNK_ROWS, n_tot)
        h_c = bases.h_gnn[s0:s1].astype(np.float64, copy=False)
        jn_c = bases.c_j_nn[s0:s1].astype(np.float64, copy=False)
        jg_c = jg_src[s0:s1].astype(np.float64, copy=False)
        raw = h_c + (r_jn * jn_c if is_two else jn_c) + (c_g * jg_c if (is_two and use_gdca) else (jg_c if use_gdca else 0.0))

        dg_active: list[tuple[int, int, NDArray[np.float64] | float]] = []
        for k in range(6):
            uk = bases.u_skips[s0:s1, k].astype(np.float64, copy=False)
            mk, is_t = bases.skip_max_scales[k], SKIP_IS_TANH[k]
            if is_e34_only and k != E34_SKIP_IDX:
                gk_f, _ = skip_gate_val_and_deriv(bases.z_orig[s0:s1, k].astype(np.float64, copy=False), mk, is_t)
                assert not isinstance(gk_f, float)
                raw = raw + gk_f[:, None] * uk
                continue
            slot = 0 if is_e34_only else k
            z_in: NDArray[np.float64] | float = (
                float(s_params[slot]) if is_const else (bases.z_orig[s0:s1, k].astype(np.float64, copy=False) + float(s_params[slot]))
            )
            gk, dg = skip_gate_val_and_deriv(z_in, mk, is_t)
            raw = raw + (gk * uk if isinstance(gk, float) else gk[:, None] * uk)
            dg_active.append((slot, k, dg))

        logits = b_h * raw
        l_max = np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits - l_max)
        sum_e = np.sum(exp_l, axis=-1, keepdims=True)
        probs = exp_l / sum_e
        q_c = bases.q_targets[s0:s1].astype(np.float64, copy=False)
        w_c = bases.w_imp[s0:s1]
        nll_i = l_max[:, 0] + np.log(sum_e[:, 0]) - np.sum(q_c * logits, axis=-1)
        loss_acc += float(np.dot(w_c, nll_i)) * inv_w

        diff = (w_c * inv_w)[:, None] * (probs - q_c)
        grad[0] += b_h * float(np.sum(diff * raw))
        if is_two:
            grad[1] += (b_h * r_jn) * float(np.sum(diff * jn_c))
            if use_gdca:
                grad[2] += (b_h * dc_g) * float(np.sum(diff * jg_c))
        for slot, k, dg_k in dg_active:
            uk = bases.u_skips[s0:s1, k].astype(np.float64, copy=False)
            grad[off_s + slot] += b_h * float(np.sum(np.sum(diff * uk, axis=-1) * dg_k))
    return loss_acc, grad


def compute_baseline_frozen_ref(bases: ExtractedEvoRecalibBases) -> dict[str, float]:
    """Computes wire-bounded frozen-gate `1-T` NLL reference on the exact same bases."""
    nll_t1, _ = eval_nll_and_grad(np.zeros(7, dtype=np.float64), bases, RecalibParamMode.ONE_TEMP_SKIPS, SkipGateParamMode.BIAS_SHIFTED)
    b_lo, b_hi = math.log(1.0 / float(PVVEP08_MAX_POTTS_TEMP)), math.log(10.0)

    def _obj_1t(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        v, g = eval_nll_and_grad(
            np.array([float(x[0]), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            bases, RecalibParamMode.ONE_TEMP_SKIPS, SkipGateParamMode.BIAS_SHIFTED,
        )
        return v, np.array([float(g[0])], dtype=np.float64)

    res = minimize(_obj_1t, np.array([math.log(0.42)], dtype=np.float64), method="L-BFGS-B", jac=True, bounds=[(b_lo, b_hi)])
    return {"nll_t1": nll_t1, "t_star_1t": 1.0 / math.exp(float(res.x[0])), "nll_tstar_1t": float(res.fun)}


def solve_single_gate_family(
    bases: ExtractedEvoRecalibBases,
    param_mode: RecalibParamMode,
    gate_mode: SkipGateParamMode,
    skip_scope: SkipRecalibScope = SkipRecalibScope.ALL,
) -> dict[str, Any]:
    is_two = param_mode is RecalibParamMode.TWO_TEMP_SKIPS
    is_const = gate_mode is SkipGateParamMode.CONSTANT
    is_e34_only = skip_scope is SkipRecalibScope.E34_ONLY
    use_gdca = bases.use_gauss_dca_skip
    b_lo, b_hi = math.log(1.0 / float(PVVEP08_MAX_POTTS_TEMP)), math.log(10.0)
    r_lo, r_hi = math.log(_MIN_RATIO), math.log(_MAX_RATIO)
    s_bnd = (-_CONST_LOGIT_BOUND, _CONST_LOGIT_BOUND) if is_const else (-_BIAS_SHIFT_BOUND, _BIAS_SHIFT_BOUND)

    param_names: list[str] = ["b_h"]
    bounds: list[tuple[float, float]] = [(b_lo, b_hi)]
    if is_two:
        param_names.append("r_j_nn")
        bounds.append((r_lo, r_hi))
        if use_gdca:
            param_names.append("gdca")
            bounds.append((-_CONST_LOGIT_BOUND, _CONST_LOGIT_BOUND) if is_const else (r_lo, r_hi))
    active_names: tuple[str, ...] = (SITE_SKIP_NAMES[E34_SKIP_IDX],) if is_e34_only else SITE_SKIP_NAMES
    for name in active_names:
        param_names.append(name)
        bounds.append(s_bnd)

    med_z = np.clip(np.median(bases.z_orig, axis=0), -4.0, 4.0) if bases.num_positions > 0 else np.zeros(6)
    prefix0 = [math.log(0.45)] + ([0.0] + ([0.0] if use_gdca else []) if is_two else [])
    prefix1 = [math.log(0.55)] + ([math.log(0.35)] + ([(-0.4 if is_const else math.log(0.4))] if use_gdca else []) if is_two else [])
    if is_e34_only:
        s0_init = [float(med_z[E34_SKIP_IDX])] if is_const else [0.0]
        s1_init = [0.0] if is_const else [3.5]
    else:
        s0_init = [float(v) for v in med_z] if is_const else [0.0] * 6
        s1_init = ([0.0] * 6) if is_const else [0.0, 0.0, 0.0, 0.0, 2.0, 3.5]
    p0, p1 = prefix0 + s0_init, prefix1 + s1_init

    best_res: Any = None
    for x0 in (np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64)):
        res = minimize(
            eval_nll_and_grad, x0, args=(bases, param_mode, gate_mode, skip_scope),
            method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1.0e-10, "gtol": 1.0e-7, "maxiter": 200},
        )
        if best_res is None or float(res.fun) < float(best_res.fun):
            best_res = res

    x_opt = np.asarray(best_res.x, dtype=np.float64)
    hit_bounds: list[str] = []
    for idx, (pname, (lo, hi)) in enumerate(zip(param_names, bounds, strict=True)):
        xv = float(x_opt[idx])
        if xv <= lo + _BOUND_HIT_TOL:
            hit_bounds.append(f"{pname}:lo")
        elif xv >= hi - _BOUND_HIT_TOL:
            hit_bounds.append(f"{pname}:hi")

    b_h = math.exp(float(x_opt[0]))
    off_s = (3 if use_gdca else 2) if is_two else 1
    r_jn = math.exp(float(x_opt[1])) if is_two else 1.0
    if is_two and use_gdca:
        gdca_val = float(x_opt[2]) if is_const else math.exp(float(x_opt[2]))
        gdca_eff = (bases.gdca_max_scale * float(sigmoid_f64(gdca_val))) if is_const else gdca_val
    else:
        gdca_val, gdca_eff = (0.0 if is_const else 1.0), 1.0

    s_opt_map = {name: float(x_opt[off_s + slot]) for slot, name in enumerate(active_names)}
    gates_eff: dict[str, float] = {}
    for k, name in enumerate(SITE_SKIP_NAMES):
        z_eff: NDArray[np.float64] | float = (
            bases.z_orig[:, k].astype(np.float64, copy=False) if (is_e34_only and k != E34_SKIP_IDX)
            else (s_opt_map[name] if is_const else bases.z_orig[:, k].astype(np.float64, copy=False) + s_opt_map[name])
        )
        g_eff, _ = skip_gate_val_and_deriv(z_eff, bases.skip_max_scales[k], SKIP_IS_TANH[k])
        gates_eff[name] = float(g_eff) if isinstance(g_eff, float) else float(np.median(g_eff))

    sol: dict[str, Any] = {
        "param_mode": param_mode.value, "gate_mode": gate_mode.value, "skip_scope": skip_scope.value,
        "weighted_nll": float(best_res.fun), "converged": bool(best_res.success), "nit": int(best_res.nit),
        "hit_bounds": hit_bounds,
        "b_h": b_h, "t_star_evo": 1.0 / b_h, "r_j_nn": r_jn, "b_j_nn": b_h * r_jn,
        "gdca_param": gdca_val, "gdca_effective_scale": gdca_eff, "b_j_gdca": b_h * gdca_eff,
        "site_skip_params": s_opt_map,
        "site_skip_effective_median": gates_eff,
    }
    if is_e34_only:
        sol["frozen_skips"] = list(SITE_SKIP_NAMES[:E34_SKIP_IDX])
    return sol


def apply_evo_recalib_to_state_dict_and_cfg(
    sd: dict[str, NDArray[np.float32]],
    cfg: dict[str, Any],
    recalib: dict[str, Any],
    *,
    drop_hopfield: bool,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, Any], float]:
    """Canonical SSOT wire-folding transform (`EvoTowerV6` state_dict + config -> folded weights, cfg, `T*_evo`)."""
    if str(recalib.get("schema_version", "")) != EVO_RECALIB_SCHEMA_VERSION:
        raise ValueError(f"Unsupported evo recalib schema_version: {recalib.get('schema_version')!r}")
    if bool(recalib.get("drop_hopfield", False)) and int(cfg.get("hopfield_rank", 0)) > 0 and (not drop_hopfield):
        raise ValueError("Hop-OFF evo recalibration receipt requires --drop-hopfield when hopfield_rank > 0")
    sol = recalib.get("selected_solution")
    if not isinstance(sol, dict):
        raise ValueError("evo recalib receipt missing 'selected_solution'")

    param_mode = RecalibParamMode(str(sol["param_mode"]))
    gate_mode = SkipGateParamMode(str(sol["gate_mode"]))
    skip_scope = SkipRecalibScope(str(recalib.get("skip_scope", SkipRecalibScope.ALL.value)))
    if "skip_scope" in sol and SkipRecalibScope(str(sol["skip_scope"])) is not skip_scope:
        raise ValueError(
            f"Mismatched evo recalib skip_scope: receipt={skip_scope.value!r} vs selected_solution={sol['skip_scope']!r}"
        )
    t_star = float(sol["t_star_evo"])
    if not (math.isfinite(t_star) and 0.0 < t_star <= float(PVVEP08_MAX_POTTS_TEMP)):
        raise ValueError(f"Invalid recalib t_star_evo={t_star!r}")

    out_sd = {k: np.asarray(v, dtype=np.float32).copy() for k, v in sd.items()}
    out_cfg = copy.deepcopy(cfg)
    sp = sol.get("site_skip_params")
    if not isinstance(sp, dict):
        raise ValueError("evo recalib selected_solution missing dict 'site_skip_params'")

    def _fold_gate(prefix: str, ch_idx: int, val: float) -> None:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite skip parameter for {prefix}[{ch_idx}]: {val!r}")
        wk, bk = f"{prefix}.weight", f"{prefix}.bias"
        if gate_mode is SkipGateParamMode.CONSTANT:
            out_sd[wk][ch_idx, :] = np.float32(0.0)
            out_sd[bk][ch_idx] = np.float32(val)
        else:
            out_sd[bk][ch_idx] = np.float32(float(out_sd[bk][ch_idx]) + val)

    if skip_scope is SkipRecalibScope.E34_ONLY:
        if set(sp.keys()) != {"boltz_e34"}:
            raise ValueError(f"e34_only recalib requires site_skip_params keys == {{'boltz_e34'}}, got {sorted(sp.keys())!r}")
        _fold_gate("boltz_gate_fc2", 2, float(sp["boltz_e34"]))
    else:
        missing = [k for k in SITE_SKIP_NAMES if k not in sp]
        if missing:
            raise ValueError(f"all-scope recalib missing site_skip_params keys: {missing!r}")
        for key, (prefix, ch_idx) in (
            ("pssm", ("pssm_gate_fc2", 0)), ("clade_jump", ("clade_gate_fc2", 0)), ("clade_depth", ("clade_gate_fc2", 1)),
            ("boltz_b4", ("boltz_gate_fc2", 0)), ("boltz_b16", ("boltz_gate_fc2", 1)), ("boltz_e34", ("boltz_gate_fc2", 2)),
        ):
            _fold_gate(prefix, ch_idx, float(sp[key]))

    if param_mode is RecalibParamMode.TWO_TEMP_SKIPS:
        r_jn = float(sol["r_j_nn"])
        if not (math.isfinite(r_jn) and r_jn > 0.0):
            raise ValueError(f"Invalid recalib r_j_nn={r_jn!r}")
        out_sd["head_c_sym.weight"] = (out_sd["head_c_sym.weight"] * np.float32(r_jn)).astype(np.float32)
        out_sd["head_c_sym.bias"] = (out_sd["head_c_sym.bias"] * np.float32(r_jn)).astype(np.float32)
        if "head_c_anti.weight" in out_sd:
            out_sd["head_c_anti.weight"] = (out_sd["head_c_anti.weight"] * np.float32(r_jn)).astype(np.float32)

        use_gdca = bool(out_cfg.get("use_gauss_dca_skip", False))
        recalib_uses_gdca = bool(recalib.get("use_gauss_dca_skip", False))
        if recalib_uses_gdca and not use_gdca:
            raise ValueError("Evo recalibration receipt rescales J_gdca but checkpoint has use_gauss_dca_skip=False")
        if use_gdca and recalib_uses_gdca:
            if gate_mode is SkipGateParamMode.CONSTANT:
                u_g = float(sol["gdca_param"])
                if not math.isfinite(u_g):
                    raise ValueError(f"Non-finite gdca_param={u_g!r}")
                out_sd["gauss_dca_gate_fc2.weight"][0, :] = np.float32(0.0)
                out_sd["gauss_dca_gate_fc2.bias"][0] = np.float32(u_g)
            else:
                r_jg = float(sol["gdca_param"])
                new_max = float(np.float32(float(out_cfg["gauss_dca_skip_max_scale"]) * r_jg))
                if not (math.isfinite(new_max) and new_max > 0.0):
                    raise ValueError(f"Invalid folded f32 gauss_dca_skip_max_scale={new_max!r} (r_jg={r_jg!r})")
                out_cfg["gauss_dca_skip_max_scale"] = new_max

    for k, arr in out_sd.items():
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite folded weight tensor {k!r}")
    return out_sd, out_cfg, t_star
