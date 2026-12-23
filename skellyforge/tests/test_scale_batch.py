"""Ragged sample counts and absent evidence must survive grouped reductions."""

import pytest
from skellyforge.core.skeleton.pose.model_scale_fitting import (
    _summarize_scale_groups,
    _summarize_scale_samples,
)


def test_grouped_scale_summaries_match_scalar():
    samples = {
        "a": [1.0, 2.0, 3.0],
        "empty": [],
        "b": [3.0, 8.0, 9.0],
        "c": [4.0, 7.0],
        "d": [5.0],
    }
    expected = {
        name: _summarize_scale_samples(segment_name=name, samples=values)
        for name, values in samples.items()
        if values
    }
    actual = _summarize_scale_groups(scale_samples=samples)
    assert actual.keys() == expected.keys()
    for name, reading in actual.items():
        original = expected[name]
        assert (
            reading.segment_name,
            reading.median_scale,
            reading.relative_dispersion,
            reading.sample_count,
        ) == (
            original.segment_name,
            original.median_scale,
            original.relative_dispersion,
            original.sample_count,
        )
    assert _summarize_scale_groups(scale_samples={}) == {}


@pytest.mark.parametrize("samples", [[0.0], [-1.0], [float("nan")]])
def test_bad_scale_summary_still_raises(samples):
    with pytest.raises(ValueError):
        _summarize_scale_groups(scale_samples={"bad": samples})


def test_bounded_symmetric_and_proportional_scale_modes():
    from skellyforge.core.skeleton.skeleton_definition import SkeletonDefinition
    from skellyforge.core.skeleton.pose.model_scale_fitting import fit_model_scale

    skeleton = SkeletonDefinition.from_default_yaml()
    voters = frozenset(("left_upper_arm", "right_upper_arm", "left_upper_leg", "right_upper_leg"))
    samples = {
        "left_upper_leg": [1700.0] * 40,
        "right_upper_leg": [1700.0] * 40,
        "left_upper_arm": [2400.0] * 40,
        "right_upper_arm": [1500.0] * 40,
    }
    prop = fit_model_scale(
        skeleton=skeleton, scale_samples=samples, voting_segment_names=voters, scale_mode="proportional"
    )
    for val in prop.segment_scales.values():
        assert val == pytest.approx(prop.fitted_scale)

    bounded = fit_model_scale(
        skeleton=skeleton, scale_samples=samples, voting_segment_names=voters, scale_mode="bounded_symmetric"
    )
    assert bounded.segment_scales["left_upper_arm"] == pytest.approx(bounded.segment_scales["right_upper_arm"])
    for val in bounded.segment_scales.values():
        assert bounded.fitted_scale * 0.85 - 1e-6 <= val <= bounded.fitted_scale * 1.15 + 1e-6

    indiv = fit_model_scale(
        skeleton=skeleton, scale_samples=samples, voting_segment_names=voters, scale_mode="individual"
    )
    assert indiv.segment_scales["left_upper_arm"] > indiv.segment_scales["right_upper_arm"] + 400.0


def test_anisotropic_axis_scales_measure_torso_width_and_keep_limbs_isotropic():
    import numpy as np
    from skellyforge.core.skeleton.skeleton_definition import SkeletonDefinition
    from skellyforge.core.skeleton.pose.model_scale_fitting import StreamingModelScaleFitter
    from skellyforge.core.skeleton.pose.pose_tensor import PoseTensor, SolutionCode

    skeleton = SkeletonDefinition.from_default_yaml()
    seg_names = tuple(skeleton.segments)
    lm_names = tuple(skeleton.landmarks)
    voters = frozenset(("thoracic", "pelvis", "left_upper_arm"))

    # Synthesize 40 frames of a 1700 mm person whose thoracic X width is 1.22x wider than template.
    stature = 1700.0
    t_idx = seg_names.index("thoracic")
    arm_idx = seg_names.index("left_upper_arm")
    lm_pos = np.zeros((1, len(lm_names), 3), dtype=np.float64)
    lm_pres = np.ones((1, len(lm_names)), dtype=bool)
    for i, name in enumerate(lm_names):
        lm = skeleton.landmarks[name]
        vec = lm.local_position.array.copy() * stature
        if lm.segment == "thoracic":
            vec[0] *= 1.22
        lm_pos[0, i] = vec

    origins = np.zeros((1, len(seg_names), 3), dtype=np.float64)
    orientations = np.zeros((1, len(seg_names), 4), dtype=np.float64)
    orientations[..., 0] = 1.0
    scales = np.full((1, len(seg_names)), stature, dtype=np.float64)
    codes = np.full((1, len(seg_names)), int(SolutionCode.OBSERVATION_FRAME), dtype=np.uint8)
    status = np.ones((1, len(seg_names)), dtype=np.uint8)
    pose = PoseTensor(seg_names, origins, orientations, scales, codes, status)

    fitter = StreamingModelScaleFitter(
        skeleton=skeleton,
        voting_segment_names=voters,
        window_frames=60,
        scale_mode="bounded_symmetric",
        anisotropic_scaling=True,
    )
    for _ in range(40):
        fitter.observe_tensor(poses=pose)
        fitter.observe_axis_scales(
            poses=pose,
            landmark_names=lm_names,
            landmark_positions=lm_pos,
            landmark_present=lm_pres,
        )
    tensor = fitter.current_tensor()
    # Thoracic X widens empirically toward 1.22 * stature while Z stays near stature.
    tx, ty, tz = tensor.segment_scales_xyz[t_idx]
    assert tx > tz * 1.08
    assert tx <= stature * 1.25 + 1e-6
    assert abs(tz - stature) < 1e-6
    # Limbs stay strictly isotropic (never skinny sticks).
    ax, ay, az = tensor.segment_scales_xyz[arm_idx]
    assert ax == pytest.approx(ay)
    assert ay == pytest.approx(az)
