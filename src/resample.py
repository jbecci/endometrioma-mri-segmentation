"""Nearest-neighbour resampling of masks in physical space."""

import numpy as np
import SimpleITK as sitk


def load_mask(path):
    """Read a label volume as SimpleITK, forced to an integer type."""
    img = sitk.ReadImage(str(path))
    return sitk.Cast(img, sitk.sitkUInt8) if img.GetPixelID() != sitk.sitkUInt8 else img


def voxel_volume(img):
    s = img.GetSpacing()
    return float(s[0] * s[1] * s[2])


def choose_reference(imgs):
    """Reference grid = the finest one in the group (smallest voxel volume)."""
    return min(sorted(imgs), key=lambda k: (voxel_volume(imgs[k]), k))


def resample_to(img, reference):
    """Nearest-neighbour resample of `img` onto `reference`'s grid."""
    r = sitk.ResampleImageFilter()
    r.SetReferenceImage(reference)
    r.SetInterpolator(sitk.sitkNearestNeighbor)
    r.SetDefaultPixelValue(0)
    r.SetTransform(sitk.Transform())
    return r.Execute(img)


def on_same_grid(a, b):
    """True if two images share size, spacing, origin and direction, i.e. voxel (i,j,k) is the same point."""
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-3)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-2)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4))


def harmonise(imgs):
    """imgs: {rater: sitk.Image} -> ({rater: np.ndarray}, ref_key, ref_image, was_resampled)"""
    ref_key = choose_reference(imgs)
    ref = imgs[ref_key]
    same_grid = all(
        im.GetSize() == ref.GetSize()
        and np.allclose(im.GetSpacing(), ref.GetSpacing(), atol=1e-4)
        and np.allclose(im.GetOrigin(), ref.GetOrigin(), atol=1e-3)
        and np.allclose(im.GetDirection(), ref.GetDirection(), atol=1e-4)
        for im in imgs.values()
    )
    out = {}
    for k, im in imgs.items():
        out[k] = sitk.GetArrayFromImage(im if k == ref_key else resample_to(im, ref))
    return out, ref_key, ref, (not same_grid)


def world_coords(arr_indices, ref):
    """(N,3) array indices in numpy (z,y,x) order -> (N,3) world mm coordinates."""
    if len(arr_indices) == 0:
        return np.zeros((0, 3))
    ijk = arr_indices[:, ::-1].astype(float)
    origin = np.asarray(ref.GetOrigin(), float)
    spacing = np.asarray(ref.GetSpacing(), float)
    direction = np.asarray(ref.GetDirection(), float).reshape(3, 3)
    return origin + (direction @ (ijk * spacing).T).T
