"""Shared type aliases: the array type beartype can check, and the name-string vocabulary.

The name aliases are `str` at runtime and carry no enforcement. They are here for the
reader: a signature saying `Mapping[LandmarkNameString, Point]` says which of the several
kinds of name it wants, where `Mapping[str, Point]` says only that it is a string. They
live in one file so the vocabulary is enumerable - the ontology's layers are keypoint ->
landmark -> segment -> linkage -> chain -> skeleton, and each layer's name type is below.
"""

from typing import Any

import numpy as np

# Written as an explicit ``np.ndarray[..., np.dtype[...]]`` subscription rather than
# ``numpy.typing.NDArray[np.float64]``: numpy 2.5 made ``NDArray`` a PEP-695 type alias,
# which beartype supports from 0.23.0. With an older beartype, functions annotated with it
# would silently go unchecked, so numpy >= 2.5 needs ``beartype>=0.23`` (pinned to 0.23.1).
# No test would notice the checks going dead: the relevant tests accept either a beartype
# violation or a ValueError.
FloatArray = np.ndarray[Any, np.dtype[np.float64]]

LandmarkNameString = str
"""A landmark's canonical lowercase name, or one of its aliases."""

LandmarkDefinitionString = str
"""The medical prose naming exactly one point on the body."""

RigidBodySegmentName = str
"""A segment's canonical lowercase name, or one of its aliases."""

LinkageNameString = str
"""A linkage's name - two segments joined at a shared landmark."""

ChainNameString = str
"""A kinematic chain's name - a sequence of linkages."""

SkeletonNameString = str
"""A whole skeleton's name."""

BlendshapeName = str
"""One ARKit face blendshape's name. Kept camelCase, unlike every other name here,
because ARKit's are case-sensitive and the face bypasses the lowercasing loader."""
