"""Match C3 lesion masks and count binary lesions in a common voxel grid."""

from contextlib import nullcontext
from itertools import product
from pathlib import Path
import re
import zlib

import nibabel as nib
import numpy as np
from pandas import isna
from scipy.ndimage import affine_transform


LESION_NAME = re.compile(r"([0-9]+)_Lesion2MNI1mmNL\.nii(?:\.gz)?", re.IGNORECASE)
CACHE_DTYPE = np.dtype("<u4")
AFFINE_ATOL = 1e-4


def match_masks(assignments, lesion_dirs):
    """Use the first directory with a match for each ID, recording duplicates."""
    matched = assignments[["cluster"]].copy()
    matched.index.name = "id"
    matched["mask_path"] = ""
    matched["status"] = "missing"
    matched["reason"] = "No matching lesion filename in the supplied directories."
    remaining = set(matched.index)
    for folder in lesion_dirs:
        folder = Path(folder).expanduser().absolute()
        candidates = {}
        for path in folder.iterdir():
            match = LESION_NAME.fullmatch(path.name)
            if match is None:
                continue
            subject = match[1].lstrip("0") or "0"
            if subject in remaining and path.is_file():
                candidates.setdefault(subject, []).append(path)

        for subject, paths in candidates.items():
            if len(paths) == 1:
                matched.at[subject, "mask_path"] = str(paths[0])
                matched.at[subject, "status"] = "matched"
                matched.at[subject, "reason"] = ""
            else:
                matched.at[subject, "status"] = "ambiguous"
                names = ", ".join(sorted(path.name for path in paths))
                matched.at[subject, "reason"] = f"Multiple masks in {folder}: {names}"
        remaining.difference_update(candidates)
        if not remaining:
            break
    return matched


def _load_geometry(path):
    image = nib.load(path)
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError("Expected a NIfTI image.")
    if len(image.shape) > 3 and all(size == 1 for size in image.shape[3:]):
        image = nib.squeeze_image(image)
        image.set_filename(path)
    if len(image.shape) != 3 or any(size < 1 for size in image.shape):
        raise ValueError(f"Expected a nonempty 3D mask, got shape {image.shape}.")
    affine = image.affine
    if not np.isfinite(affine).all():
        raise ValueError("The affine contains nonfinite values.")
    sign, log_volume = np.linalg.slogdet(affine[:3, :3])
    if sign == 0 or not np.isfinite(log_volume):
        raise ValueError("The affine is singular.")
    if not (int(image.header["sform_code"]) or int(image.header["qform_code"])):
        raise ValueError("The qform and sform codes are both zero.")
    spatial_unit = image.header.get_xyzt_units()[0]
    if spatial_unit not in {"mm", "unknown"}:
        raise ValueError(f"Expected millimetre coordinates, got {spatial_unit}.")
    return image, float(np.exp(log_volume))


def _foreground(image, threshold):
    if image.get_data_dtype().kind not in "buif":
        raise ValueError("Expected a real-valued scalar lesion mask.")
    data = np.asarray(image.dataobj)
    if data.dtype.kind == "f" and not np.isfinite(data).all():
        raise ValueError("Mask contains nonfinite values.")
    if threshold is None:
        return np.flatnonzero(data != 0)
    return np.flatnonzero(data > threshold)


def _resample_indices(native_indices, image, reference):
    """Nearest-neighbor sampling in world coordinates, only in the lesion bounds."""
    native_coordinates = np.column_stack(np.unravel_index(native_indices, image.shape))
    native_to_reference = np.linalg.solve(reference.affine, image.affine)
    linear = native_to_reference[:3, :3]
    translation = native_to_reference[:3, 3]
    shape = np.asarray(reference.shape)

    # Grid translations and axis flips/permutations can move sparse indices directly.
    rounded = np.rint(linear)
    rounded_magnitude = np.abs(rounded)
    is_permutation = (
        (rounded_magnitude.sum(axis=0) == 1).all()
        and (rounded_magnitude.sum(axis=1) == 1).all()
    )
    maximum_error = np.abs(linear - rounded) @ (np.asarray(image.shape) - 1)
    maximum_error += np.abs(translation - np.rint(translation))
    if is_permutation and (maximum_error <= AFFINE_ATOL).all():
        coordinates = (native_coordinates @ rounded.T + np.rint(translation)).astype(np.int64)
        inside = ((coordinates >= 0) & (coordinates < shape)).all(axis=1)
        return np.ravel_multi_index(coordinates[inside].T, reference.shape), int((~inside).sum())

    reference_coordinates = nib.affines.apply_affine(native_to_reference, native_coordinates)
    inside = ((reference_coordinates >= -0.5) & (reference_coordinates < shape - 0.5)).all(axis=1)
    outside_count = int((~inside).sum())
    native_start = native_coordinates.min(axis=0)
    native_stop = native_coordinates.max(axis=0) + 1
    corners = np.asarray(list(product(*zip(native_start - 0.5, native_stop - 0.5))))
    transformed_corners = nib.affines.apply_affine(native_to_reference, corners)
    start = np.maximum(np.floor(transformed_corners.min(axis=0)), 0)
    stop = np.minimum(np.ceil(transformed_corners.max(axis=0)) + 1, shape)
    if np.any(stop <= start):
        return np.empty(0, dtype=np.intp), outside_count
    start = start.astype(np.intp)
    stop = stop.astype(np.intp)

    native_mask = np.zeros(tuple(native_stop - native_start), dtype=np.uint8)
    native_mask[tuple((native_coordinates - native_start).T)] = 1
    inverse = np.linalg.inv(native_to_reference)
    offset = nib.affines.apply_affine(inverse, start) - native_start
    resampled = affine_transform(
        native_mask, inverse[:3, :3], offset=offset, output_shape=tuple(stop - start),
        order=0, mode="grid-constant", cval=0, prefilter=False,
    )
    return np.ravel_multi_index((np.argwhere(resampled) + start).T, reference.shape), outside_count


def _count_dtype(n_subjects):
    if n_subjects <= np.iinfo(np.uint16).max:
        return np.uint16
    return np.uint32


def accumulate_masks(
    matched, cache_path, *, threshold=None, progress=None, reference_path=None, grid_policy="resample",
):
    """Count lesion masks and optionally store a sparse, C-order voxel index cache.

    Any finite nonzero voxel is foreground unless an explicit threshold is used.
    Input images must already share the physical coordinate space. Their voxel
    grids can differ when grid_policy is "resample".
    Cache offsets and lengths count uint32 elements. When no masks can be
    analysed, counts have zero voxel columns.
    """
    if threshold is not None and (not np.isfinite(threshold) or not 0 <= threshold < 1):
        raise ValueError("The mask threshold must be finite and in [0, 1).")
    if grid_policy not in {"resample", "strict"}:
        raise ValueError("Grid policy must be 'resample' or 'strict'.")
    qc = matched.copy()
    qc["grid_action"] = ""
    qc["native_lesion_voxels"] = -1
    qc["native_lesion_volume_ml"] = np.nan
    qc["outside_reference_voxels"] = -1
    qc["lesion_voxels"] = -1
    qc["lesion_volume_ml"] = np.nan
    qc["cache_offset"] = -1
    qc["cache_length"] = -1
    count_dtype = _count_dtype(len(qc))
    counts = np.zeros((2, 0), dtype=count_dtype)
    reference, reference_voxel_mm3 = (None, None) if reference_path is None else _load_geometry(reference_path)
    offset = 0
    image_errors = (
        nib.filebasedimages.ImageFileError,
        nib.spatialimages.HeaderDataError,
        OSError,
        EOFError,
        ValueError,
        zlib.error,
        np.linalg.LinAlgError,
    )
    cache_context = nullcontext() if cache_path is None else Path(cache_path).open("wb")
    candidates = matched.loc[matched["status"].eq("matched")]
    with cache_context as cache:
        for number, row in enumerate(candidates.itertuples(), start=1):
            if progress is not None and (number == 1 or number % 250 == 0 or number == len(candidates)):
                progress(number, len(candidates))
            try:
                image, voxel_mm3 = _load_geometry(row.mask_path)
                indices = _foreground(image, threshold)
            except image_errors as error:
                qc.at[row.Index, "status"] = "invalid_mask"
                qc.at[row.Index, "reason"] = str(error)
                continue
            native_count = int(indices.size)
            qc.at[row.Index, "native_lesion_voxels"] = native_count
            qc.at[row.Index, "native_lesion_volume_ml"] = native_count * voxel_mm3 / 1000
            if not native_count:
                qc.at[row.Index, "status"] = "empty_mask"
                qc.at[row.Index, "reason"] = "The binarized native mask has no lesion voxels."
                qc.at[row.Index, "lesion_voxels"] = 0
                qc.at[row.Index, "lesion_volume_ml"] = 0.0
                continue
            if reference is None:
                reference = image
                reference_voxel_mm3 = voxel_mm3
            same_grid = image.shape == reference.shape and np.allclose(
                image.affine, reference.affine, rtol=0, atol=AFFINE_ATOL,
            )
            if not same_grid and grid_policy == "strict":
                qc.at[row.Index, "grid_action"] = "rejected"
                qc.at[row.Index, "status"] = "grid_mismatch"
                qc.at[row.Index, "reason"] = f"Shape or affine differs from {reference.get_filename()}."
                continue
            outside_count = 0
            if same_grid:
                qc.at[row.Index, "grid_action"] = "native"
            else:
                try:
                    indices, outside_count = _resample_indices(indices, image, reference)
                except image_errors as error:
                    qc.at[row.Index, "status"] = "invalid_mask"
                    qc.at[row.Index, "reason"] = f"Unable to resample the mask: {error}"
                    continue
                qc.at[row.Index, "grid_action"] = "resampled"
            qc.at[row.Index, "outside_reference_voxels"] = outside_count
            if outside_count:
                qc.at[row.Index, "reason"] = (
                    f"{outside_count}/{native_count} native lesion voxel centers "
                    f"({outside_count / native_count:.1%}) are outside the reference field of view."
                )
            if not indices.size:
                qc.at[row.Index, "status"] = (
                    "outside_reference" if outside_count == native_count else "empty_after_resampling"
                )
                reason = qc.at[row.Index, "reason"]
                qc.at[row.Index, "reason"] = f"{reason} No lesion voxel remains on the reference grid.".strip()
                qc.at[row.Index, "lesion_voxels"] = 0
                qc.at[row.Index, "lesion_volume_ml"] = 0.0
                continue
            if not counts.shape[1]:
                n_voxels = int(np.prod(reference.shape, dtype=np.int64))
                if cache is not None and n_voxels > np.iinfo(CACHE_DTYPE).max + 1:
                    raise ValueError("The reference grid exceeds the sparse cache index limit.")
                counts = np.zeros((2, n_voxels), dtype=count_dtype)
            counts[int(row.cluster) - 1, indices] += 1
            qc.at[row.Index, "status"] = "ok"
            qc.at[row.Index, "lesion_voxels"] = int(indices.size)
            qc.at[row.Index, "lesion_volume_ml"] = indices.size * reference_voxel_mm3 / 1000
            if cache is not None:
                qc.at[row.Index, "cache_offset"] = offset
                qc.at[row.Index, "cache_length"] = int(indices.size)
                indices.astype(CACHE_DTYPE, copy=False).tofile(cache)
                offset += indices.size
    return reference, counts, qc


def stratified_counts(qc_valid, strata, tested_indices, cache_path):
    """Count lesions on the tested voxels in strata coded consecutively from 0."""
    tested = np.asarray(tested_indices)
    if (tested.ndim != 1 or not np.issubdtype(tested.dtype, np.integer)
            or (tested.size and (tested[0] < 0 or np.any(tested[1:] <= tested[:-1])))):
        raise ValueError("Tested voxel indices must be sorted, unique nonnegative integers.")
    if not qc_valid.index.is_unique or not strata.index.is_unique:
        raise ValueError("Subject IDs must be unique in both the mask QC and strata.")
    if qc_valid.empty or not qc_valid["status"].eq("ok").all():
        raise ValueError("The input mask QC must contain usable masks only.")
    codes = strata.reindex(qc_valid.index).to_numpy()
    if isna(codes).any() or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("Each valid subject must have an integer stratum code.")
    unique_codes = np.unique(codes)
    if not np.array_equal(unique_codes, np.arange(len(unique_codes))):
        raise ValueError("Stratum codes must be consecutive and start at zero.")
    counts = np.zeros((len(unique_codes), 2, len(tested)), dtype=_count_dtype(len(qc_valid)))
    ns = np.zeros((len(unique_codes), 2), dtype=np.int64)
    clusters = qc_valid["cluster"].to_numpy() - 1
    np.add.at(ns, (codes, clusters), 1)
    if not tested.size:
        return counts, ns

    cache_path = Path(cache_path)
    element_count, extra_bytes = divmod(cache_path.stat().st_size, CACHE_DTYPE.itemsize)
    offsets = qc_valid["cache_offset"].to_numpy()
    lengths = qc_valid["cache_length"].to_numpy()
    if extra_bytes or np.any((offsets < 0) | (lengths < 1) | (offsets + lengths > element_count)):
        raise ValueError("The voxel index cache does not match the valid mask records.")
    cache = np.memmap(cache_path, dtype=CACHE_DTYPE, mode="r")
    # Bound the dense lookup to 64 MiB and use binary search for larger grids.
    last_index = int(tested[-1])
    lookup = None
    if last_index < 16 * 1024 * 1024:
        lookup = np.full(last_index + 1, -1, dtype=np.int32)
        lookup[tested] = np.arange(len(tested), dtype=np.int32)
    for code, cluster, offset, length in zip(codes, clusters, offsets, lengths):
        lesion_indices = cache[offset:offset + length]
        lesion_indices = lesion_indices[lesion_indices <= last_index]
        if lookup is None:
            positions = np.searchsorted(tested, lesion_indices)
            positions = positions[tested[positions] == lesion_indices]
        else:
            positions = lookup[lesion_indices]
            positions = positions[positions >= 0]
        counts[code, cluster, positions] += 1
    return counts, ns
