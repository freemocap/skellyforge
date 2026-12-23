"""Dense model-scale evidence and fitted values with prepared anatomical groups."""
from dataclasses import dataclass
from typing import Literal

import numpy as np

from skellyforge.core.math.geometry.numeric_tolerances import MINIMUM_VECTOR_NORM
from skellyforge.core.math.geometry.rotation_quaternion import (
    conjugate_quaternion_array,
    rotate_vector_pairs,
)
from skellyforge.core.skeleton.loading.sided_expansion import unsided_name_of

SegmentScaleMode = Literal["bounded_symmetric", "proportional", "individual"]
VALID_SEGMENT_SCALE_MODES: frozenset[str] = frozenset(("bounded_symmetric", "proportional", "individual"))
BOUNDED_SHRINKAGE_PRIOR_SAMPLES: float = 30.0
BOUNDED_SCALE_DEVIATION: float = 0.15
MIN_AXIS_EXTENT_PROPORTION: float = 0.01
MIN_ANISOTROPIC_SEGMENT_LENGTH: float = 0.05
ANISOTROPIC_MIN_AXIS_RATIO: float = 0.80
ANISOTROPIC_MAX_AXIS_RATIO: float = 1.30
ANISOTROPIC_BOUNDED_MIN_RATIO: float = 0.80
ANISOTROPIC_BOUNDED_MAX_RATIO: float = 1.25


@dataclass(frozen=True, slots=True)
class ScaleTensor:
    """One fit over named segments; arrays retain input scale/spatial units.

    Construction validates borrowed arrays. ScaleGeometry creates owned result
    arrays, so subsequent observations cannot mutate a previously returned fit.
    Support distinguishes observed evidence from model-proportion predictions.
    """
    segment_names: tuple[str, ...]
    fitted_scale: float
    segment_scales: np.ndarray
    segment_lengths: np.ndarray
    measured_support: np.ndarray
    voting_support: np.ndarray
    segment_scales_xyz: np.ndarray | None = None

    def __post_init__(self):
        if (not isinstance(self.segment_names, tuple) or not self.segment_names or len(set(self.segment_names)) != len(self.segment_names)
                or any(not isinstance(name, str) or not name for name in self.segment_names)):
            raise ValueError("Scale segment identities must be unique nonempty names")
        if not np.isfinite(self.fitted_scale) or self.fitted_scale <= 0:
            raise ValueError("Fitted scale must be finite and positive")
        shape = (len(self.segment_names),)
        for values in (self.segment_scales, self.segment_lengths):
            if values.dtype != np.float64 or values.shape != shape or not np.isfinite(values).all():
                raise ValueError("Scale values must be finite float64 on the segment axis")
        if np.any(self.segment_scales <= 0) or np.any(self.segment_lengths < 0):
            raise ValueError("Scales must be positive and lengths nonnegative")
        for support in (self.measured_support, self.voting_support):
            if support.dtype != bool or support.shape != shape:
                raise ValueError("Scale support must be boolean on the segment axis")
        if np.any(self.voting_support & ~self.measured_support):
            raise ValueError("Scale votes require measured evidence")
        if self.segment_scales_xyz is None:
            xyz = np.repeat(self.segment_scales[:, None], 3, axis=1)
            object.__setattr__(self, "segment_scales_xyz", xyz)
        else:
            xyz = self.segment_scales_xyz
            if xyz.dtype != np.float64 or xyz.shape != (*shape, 3) or not np.isfinite(xyz).all() or np.any(xyz <= 0):
                raise ValueError("Segment XYZ scales must be finite positive float64 with shape (segments, 3)")

    def to_fit(self):
        """Adapt existing model-fit consumers at the explicit dictionary boundary."""
        from skellyforge.core.skeleton.pose.model_scale_fitting import ModelScaleFit
        return ModelScaleFit(fitted_scale=self.fitted_scale,
            segment_scales=dict(zip(self.segment_names, self.segment_scales, strict=True)),
            segment_lengths=dict(zip(self.segment_names, self.segment_lengths, strict=True)),
            measured_segment_names=frozenset(name for name, selected in zip(self.segment_names, self.measured_support) if selected),
            voting_segment_names=frozenset(name for name, selected in zip(self.segment_names, self.voting_support) if selected),
            segment_scales_xyz={
                name: tuple(float(v) for v in row)
                for name, row in zip(self.segment_names, self.segment_scales_xyz, strict=True)
            })


def measure_segment_axis_scales(
    *,
    skeleton,
    segment_names: tuple[str, ...],
    origins: np.ndarray,
    orientations: np.ndarray,
    segment_present: np.ndarray,
    landmark_names: tuple[str, ...],
    landmark_positions: np.ndarray,
    landmark_present: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure per-axis local scales `(F, S, 3)` from observed landmarks for multi-axis segments.

    1D segments (whose authored landmarks only span one axis) leave all axes absent so
    they stay strictly isotropic and preserve bone aspect ratios.
    """
    frames, seg_count = segment_present.shape
    axis_scales = np.full((frames, seg_count, 3), np.nan, dtype=np.float64)
    axis_present = np.zeros((frames, seg_count, 3), dtype=bool)
    if frames == 0 or not landmark_names:
        return axis_scales, axis_present

    lm_lookup = {name: idx for idx, name in enumerate(landmark_names)}
    seg_indices: list[int] = []
    lm_indices: list[int] = []
    authored_locals: list[np.ndarray] = []
    multi_axis_segs: set[int] = set()

    for seg_idx, seg_name in enumerate(segment_names):
        seg = skeleton.segments[seg_name]
        if seg.length < MIN_ANISOTROPIC_SEGMENT_LENGTH:
            continue
        owned: list[tuple[int, np.ndarray]] = []
        axis_span = np.zeros(3, dtype=bool)
        for lm_name, lm in seg.landmarks.items():
            lm_idx = lm_lookup.get(lm_name)
            if lm_idx is None:
                continue
            local = lm.local_position.array
            sig = np.abs(local) >= MIN_AXIS_EXTENT_PROPORTION
            if np.any(sig):
                axis_span |= sig
                owned.append((lm_idx, local))
        if int(axis_span.sum()) >= 2:
            multi_axis_segs.add(seg_idx)
            for lm_idx, local in owned:
                seg_indices.append(seg_idx)
                lm_indices.append(lm_idx)
                authored_locals.append(local)

    if not seg_indices:
        return axis_scales, axis_present

    seg_arr = np.asarray(seg_indices, dtype=np.intp)
    lm_arr = np.asarray(lm_indices, dtype=np.intp)
    auth_arr = np.asarray(authored_locals, dtype=np.float64)

    pair_valid = segment_present[:, seg_arr] & landmark_present[:, lm_arr]
    if not np.any(pair_valid):
        return axis_scales, axis_present

    disp = landmark_positions[:, lm_arr] - origins[:, seg_arr]
    safe_q = np.where(segment_present[:, seg_arr, None], orientations[:, seg_arr], np.array([1.0, 0.0, 0.0, 0.0]))
    inv_q = conjugate_quaternion_array(quaternions=safe_q.reshape((-1, 4)))
    safe_disp = np.where(pair_valid[..., None], disp, 0.0).reshape((-1, 3))
    local_obs = rotate_vector_pairs(quaternions=inv_q, vectors=safe_disp).reshape((frames, len(seg_arr), 3))

    for seg_idx in multi_axis_segs:
        cols = np.flatnonzero(seg_arr == seg_idx)
        a_local = auth_arr[cols]
        obs = local_obs[:, cols]
        valid = pair_valid[:, cols]
        for axis in range(3):
            a_col = a_local[:, axis]
            sig = np.abs(a_col) >= MIN_AXIS_EXTENT_PROPORTION
            if not np.any(sig):
                continue
            a_sig = a_col[sig]
            o_sig = obs[:, sig, axis]
            v_sig = valid[:, sig] & np.isfinite(o_sig) & ((a_sig[None, :] * o_sig) > MINIMUM_VECTOR_NORM)
            denom = np.sum(np.where(v_sig, (a_sig * a_sig)[None, :], 0.0), axis=1)
            numer = np.sum(np.where(v_sig, a_sig[None, :] * o_sig, 0.0), axis=1)
            good = denom > MINIMUM_VECTOR_NORM
            if np.any(good):
                est = numer[good] / denom[good]
                ok = np.isfinite(est) & (est > 0.0)
                good_rows = np.flatnonzero(good)[ok]
                axis_scales[good_rows, seg_idx, axis] = est[ok]
                axis_present[good_rows, seg_idx, axis] = True

    return axis_scales, axis_present


class ScaleGeometry:
    """Prepare authored proportions and sided voting groups once, fit dense evidence."""
    def __init__(
        self,
        *,
        skeleton,
        voting_segment_names,
        scale_mode: SegmentScaleMode = "individual",
        anisotropic_scaling: bool = False,
    ):
        if scale_mode not in VALID_SEGMENT_SCALE_MODES:
            raise ValueError(f"Unknown segment scale mode {scale_mode!r}; expected one of {sorted(VALID_SEGMENT_SCALE_MODES)}")
        self.scale_mode: SegmentScaleMode = scale_mode
        self.anisotropic_scaling: bool = bool(anisotropic_scaling)
        self.segment_names = tuple(skeleton.segments)
        indices = {name: index for index, name in enumerate(self.segment_names)}
        if not set(voting_segment_names).issubset(indices):
            raise KeyError("Voting segment identities must belong to the skeleton")
        self.proportions = np.array([segment.length for segment in skeleton.segments.values()], dtype=np.float64)
        self.voting_mask = np.array([name in voting_segment_names for name in self.segment_names], bool)
        groups = {}
        for name in sorted(voting_segment_names):
            groups.setdefault(unsided_name_of(name=name), []).append(indices[name])
        self.group_columns = np.full((len(groups), max(map(len, groups.values()), default=0)), -1, np.int64)
        for row, columns in enumerate(groups.values()):
            self.group_columns[row, :len(columns)] = columns
        sym_groups: dict[str, list[int]] = {}
        for idx, name in enumerate(self.segment_names):
            sym_groups.setdefault(unsided_name_of(name=name), []).append(idx)
        self.symmetry_groups: tuple[tuple[int, ...], ...] = tuple(tuple(cols) for cols in sym_groups.values())

    def fit(
        self,
        *,
        scales: np.ndarray,
        segment_present: np.ndarray,
        axis_scales: np.ndarray | None = None,
        axis_present: np.ndarray | None = None,
    ) -> ScaleTensor:
        from skellyforge.core.skeleton.pose.model_scale_fitting import (
            InsufficientScaleEvidence, SHRINKAGE_PRIOR_SAMPLES, DISPERSION_HALF_TRUST, _weighted_median,
        )
        values, present = np.asarray(scales), np.asarray(segment_present)
        if (values.dtype != np.float64 or values.ndim != 2 or values.shape[1] != len(self.segment_names)
                or present.dtype != bool or present.shape != values.shape):
            raise ValueError("Scale evidence requires float64 values and boolean presence on sample/segment axes")
        if not np.isfinite(values[present]).all() or np.any(values[present] <= 0):
            raise ValueError("Present scale evidence must be finite and positive")
        counts = present.sum(axis=0)
        measured = counts > 0
        voting = measured & self.voting_mask
        if not voting.any():
            raise InsufficientScaleEvidence("no segment entitled to vote has scale evidence")
        columns = np.flatnonzero(measured)
        selected = np.where(present[:, columns], values[:, columns], np.nan)
        medians = np.zeros(len(self.segment_names), np.float64)
        medians[columns] = np.nanmedian(selected, axis=0)
        dispersions = np.zeros_like(medians)
        dispersions[columns] = np.nanmedian(np.abs(selected - medians[columns]), axis=0) / medians[columns]
        lookup = np.maximum(self.group_columns, 0)
        group_present = (self.group_columns >= 0) & measured[lookup]
        active = group_present.any(axis=1)
        lookup, group_present = lookup[active], group_present[active]
        grouped_values = np.nanmedian(np.where(group_present, medians[lookup], np.nan), axis=1)
        grouped_counts = np.sum(np.where(group_present, counts[lookup], 0), axis=1)
        grouped_spreads = np.max(np.where(group_present, dispersions[lookup], -np.inf), axis=1)
        grouped_proportions = np.sum(np.where(group_present, self.proportions[lookup], 0.), axis=1) / group_present.sum(axis=1)
        weights = grouped_proportions**2 * grouped_counts / (1. + grouped_spreads / DISPERSION_HALF_TRUST)
        fitted = _weighted_median(values=grouped_values, weights=weights)
        if self.scale_mode == "proportional":
            fitted_values = np.full(len(self.segment_names), fitted, dtype=np.float64)
        elif self.scale_mode == "bounded_symmetric":
            fitted_values = np.full(len(self.segment_names), fitted, dtype=np.float64)
            low = fitted * (1.0 - BOUNDED_SCALE_DEVIATION)
            high = fitted * (1.0 + BOUNDED_SCALE_DEVIATION)
            for cols in self.symmetry_groups:
                col_arr = np.asarray(cols, dtype=np.intp)
                group_mask = present[:, col_arr]
                group_count = int(group_mask.sum())
                if group_count == 0:
                    continue
                pooled = values[:, col_arr][group_mask]
                group_med = float(np.median(pooled))
                group_disp = float(np.median(np.abs(pooled - group_med))) / group_med
                prior = BOUNDED_SHRINKAGE_PRIOR_SAMPLES * (1.0 + group_disp / DISPERSION_HALF_TRUST)
                share = group_count / (group_count + prior)
                blended = share * group_med + (1.0 - share) * fitted
                fitted_values[col_arr] = float(np.clip(blended, low, high))
        else:
            prior = SHRINKAGE_PRIOR_SAMPLES * (1. + dispersions / DISPERSION_HALF_TRUST)
            share = counts / (counts + prior)
            fitted_values = share * medians + (1. - share) * fitted
        fitted_xyz = np.repeat(fitted_values[:, None], 3, axis=1)
        if (
            self.anisotropic_scaling
            and self.scale_mode != "proportional"
            and axis_scales is not None
            and axis_present is not None
        ):
            a_vals = np.asarray(axis_scales, dtype=np.float64)
            a_pres = np.asarray(axis_present, dtype=bool)
            if a_vals.shape != (*values.shape, 3) or a_pres.shape != a_vals.shape:
                raise ValueError("Axis scales and presence must have shape (frames, segments, 3)")
            for seg_idx in range(len(self.segment_names)):
                s_base = float(fitted_values[seg_idx])
                measured_axes: list[int] = []
                for axis in range(3):
                    mask = a_pres[:, seg_idx, axis]
                    cnt = int(mask.sum())
                    if cnt == 0:
                        continue
                    samples = a_vals[mask, seg_idx, axis]
                    med = float(np.median(samples))
                    if not (np.isfinite(med) and med > 0.0):
                        continue
                    disp = float(np.median(np.abs(samples - med))) / med
                    prior = BOUNDED_SHRINKAGE_PRIOR_SAMPLES * (1.0 + disp / DISPERSION_HALF_TRUST)
                    share = cnt / (cnt + prior)
                    blended = share * med + (1.0 - share) * s_base
                    # Preserve realistic bone aspect ratio and volume.
                    lo = s_base * ANISOTROPIC_MIN_AXIS_RATIO
                    hi = s_base * ANISOTROPIC_MAX_AXIS_RATIO
                    if self.scale_mode == "bounded_symmetric":
                        lo = max(lo, fitted * ANISOTROPIC_BOUNDED_MIN_RATIO)
                        hi = min(hi, fitted * ANISOTROPIC_BOUNDED_MAX_RATIO)
                    fitted_xyz[seg_idx, axis] = float(np.clip(blended, lo, hi))
                    measured_axes.append(axis)
                if len(measured_axes) == 2:
                    missing_axis = next(a for a in range(3) if a not in measured_axes)
                    fitted_xyz[seg_idx, missing_axis] = float(
                        np.sqrt(fitted_xyz[seg_idx, measured_axes[0]] * fitted_xyz[seg_idx, measured_axes[1]])
                    )
        return ScaleTensor(
            self.segment_names,
            fitted,
            fitted_values,
            self.proportions * fitted_values,
            measured,
            voting,
            fitted_xyz,
        )
