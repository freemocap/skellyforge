# SkellyForge — Agent Guidance

Follow the containing workspace's `AGENTS.md` for Git policy, code comments policy, and continuity/skills.

## Ownership

SkellyForge owns authored skeleton geometry, 3D kinematic reconstruction, and biomechanics. **"Skeleton" is generic**—a `SkeletonDefinition` describes any rigid or articulated named thing (the standard human, a standalone hand, a ChArUco board, an STL rigid body). Read "the human" as a worked example, never as the contract.

- **Standalone boundary:** SkellyForge must **never** import `skellytracker`, `skellycam`, or `freemocap` (including in tests). Detector keypoints and mapping evaluation belong to Tracker; multi-repo integration belongs to Core.
- **Strict internal layering:** `core/math/` (pure algebra) → `core/skeleton/` (typed model, loading, pose, linkage, chain) → `core/biomechanics/` (derived mass, CoM, inertia, XCoM/CoP/CMP). Lower layers never import higher ones.

## Architecture & entry points

- `skellyforge/core/math/`: `geometry/` (`Point`/`Displacement`/`UnitVector`, `RotationQuaternion` wxyz, `Transform`, `PointRingBuffer`, `numeric_tolerances.py`, `orthonormal_basis/`, `coordinate_systems/`) and `kinematics/` (Umeyama similarity `rigid_point_set.py`, `coordinate_frame_ops.py`).
- `skellyforge/core/skeleton/`: `skeleton_definition.py`, `skeleton_pose.py`, `components/`, `loading/` (`$include` → lowercase → `sided` expansion → reference frames), `pose/` (`rest_pose.py`, `hydration.py`, `roll_resolution.py`, `body_scale_fitting.py`), `linkage/` (joints + Euler decompose/compose), `chain/` (FK synthesis, two-bone IK, FABRIK, twist backfill).
- `skellyforge/core/biomechanics/`: de Leva (1996) anthropometry, per-segment/composite CoM & inertia, ground references, derived kinematics.
- `skellyforge/definitions/`: authored YAML definitions (`human_skeleton/`, `coordinate_systems/coordinate_systems.yaml`, `color_palette.yaml`).
- For shared cross-repo vocabulary in the polyrepo, see `../freemocap/current-work-plans/01-data-model/ontology.md`.

## Conventions and invariants

- **Frozen dataclasses & fail loud:** Use frozen dataclasses with `__post_init__` `ValueError` validation (no Pydantic). Never silently repair, skip, or swallow errors; bare `except` and runtime fallbacks are bugs.
- **Sensible defaults ≠ fallbacks:** A *default* resolves once at load when there is one unambiguous answer; a runtime *fallback* on failure is banned. Raise at load when a required declaration is missing.
- **Structure in the model, never in string patterns:** Declare grouping/connections explicitly on the skeleton; never parse names to infer structure. Groups carry semantic tags (e.g. `left`, `aruco_marker`), never hardcoded colors (`definitions/color_palette.yaml` maps tags → colors).
- **Numeric hygiene:** All tolerances come from `numeric_tolerances.py` (no bare `1e-10`). Use keyword-only arguments throughout, including module-level functions. Avoid per-frame allocations on hot paths; build index lookups once at load.
- **Canonical coordinate system (Blender):** Right-handed, `+x` right, `+y` forward, `+z` up, ground plane at `z = 0`, quaternions `wxyz`. Authored `local_position`s are **dimensionless proportions** (`H = 1.0` for the human); `BodyScaleFit` scales them to measured mm. Convert other conventions (VRM/glTF, ROS, ISB, Unreal, Unity) only at I/O boundaries via `CoordinateSystemTransform`.
- **Origin landmark at `[0, 0, 0]`:** Enforced in `RigidBodySegment.__post_init__`.
- **Local → world is a SIMILARITY, not a rigid motion:** Always apply `BodyScaleFit.segment_scales` alongside rotation and translation (unscaled Kabsch or unscaled `origin + R · local_position` silently corrupts positions).
- **Rest-frame self-consistency:** Every fully-specified segment solves to the identity basis from its own rest positions (`test_every_fully_specified_segment_solves_to_its_own_authoring_frame`), and both feet stand on one flat ground plane (`test_both_feet_stand_on_one_flat_ground_plane`).
- **Sided frames:** Negating x-axis declarations on the right side gives both left and right segments local `+x` right, `+y` forward, `+z` up (right-handed on both; `+x` is medial on left, lateral on right).
- **Free roll:** Underspecified segments get roll from `ContinuousRollResolver` (anchored secondary axes → parallel transport → twist backfill), tracked via `SegmentPose.solved_by`.

## Commands & references

```bash
uv run --no-sync poe test
uv run --no-sync python -m skellyforge
```

See [TESTING.md](TESTING.md) and [CITATIONS.md](CITATIONS.md). Verify the existing environment rather than installing dependencies implicitly.
