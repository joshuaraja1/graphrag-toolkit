# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import re

# An allowlist (vs blocking specific separators) closes URL-encoding, Unicode,
# and double-encoding bypasses in one check. IdGenerator ids
# (aws::<hex>:<hex>:<hex>, optional tenant segment) fit.
#
# The colon is allowed because those ids carry it. It leaves one residual risk on
# Windows: ntpath.join reads a single-letter-plus-colon segment as a drive
# reference, so 'd:x' would resolve against that drive rather than the sink
# directory. Reaching it needs a caller-supplied id (generated ids start 'aws'),
# on Windows, with no filename_sanitizer - windows_safe_filename rewrites colons.
_ID_SEGMENT_PATTERN = re.compile(r'[A-Za-z0-9:._-]+')


def validate_id_segment(value:str, name:str) -> None:
    """
    Reject an id that would not stay inside the path or key segment it names.

    Callers join ids onto a prepared directory or a collection prefix, so an id
    holding a separator opens a new segment and a climbing id lands anywhere.
    Every id-to-path sink, new ones included, has to call this before it joins.
    IdRewriter runs the same check on an ``aws:`` id it keeps, but ids can reach a
    sink without passing through IdRewriter, such as documents read back from a
    store.
    """
    if not value or not value.strip():
        raise ValueError(f'{name} must be a non-empty string.')
    if value.strip() in ('.', '..'):
        raise ValueError(f'{name} must not name a directory: {value!r}')
    if not _ID_SEGMENT_PATTERN.fullmatch(value):
        raise ValueError(
            f'{name} contains invalid characters (allowed: alphanumeric, colon, '
            f'period, underscore, hyphen): {value!r}'
        )


def local_id_filename(value: str, *, windows: bool = None) -> str:
    """Name a local file for a validated id without changing its stored id.

    Existing checkpoints on POSIX use the id verbatim, so retain that layout.
    On Windows, escape colons before joining the name to a directory. Percent
    cannot occur in a validated id, making this mapping collision-free for ids
    such as ``a:b`` and ``a_b``. Callers validate the original id first.
    """
    if windows is None:
        windows = os.name == 'nt'
    return value.replace(':', '%3A') if windows else value
