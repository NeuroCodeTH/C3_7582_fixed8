"""Axial montages for C3 lesion prevalence and group differences."""

from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from nibabel.processing import resample_from_to
from nibabel.spaces import vox2out_vox


class DisplayGrid:
    """Use an increasing RAS grid for figures while preserving the analysis grid."""

    def __init__(self, reference):
        self.reference = reference
        current = nib.orientations.io_orientation(reference.affine)
        ras = nib.orientations.axcodes2ornt(('R', 'A', 'S'))
        self.transform = nib.orientations.ornt_transform(current, ras)
        shape = tuple(np.asarray(reference.shape)[np.argsort(self.transform[:, 0])])
        affine = reference.affine @ nib.orientations.inv_ornt_aff(self.transform, reference.shape)
        diagonal = np.diag(np.diag(affine[:3, :3]))
        self.resampled = not np.allclose(affine[:3, :3], diagonal, atol=1e-5, rtol=0)
        if self.resampled:
            shape, affine = vox2out_vox((shape, affine), nib.affines.voxel_sizes(affine))
        self.shape = shape
        self.affine = affine

    def values(self, data):
        if not self.resampled:
            return nib.orientations.apply_orientation(data, self.transform)
        image = nib.Nifti1Image(np.asarray(data, dtype=np.float32), self.reference.affine)
        return np.asarray(resample_from_to(image, (self.shape, self.affine), order=0,
                                           cval=np.nan).dataobj)

    def underlay(self, background):
        if background is None:
            return None
        image = nib.load(str(background)) if isinstance(background, (str, Path)) else background
        if len(image.shape) != 3:
            raise ValueError('The display background must be a 3-D image in C3 MNI space.')
        display = resample_from_to(image, (self.shape, self.affine), order=1, cval=0)
        values = display.get_fdata(dtype=np.float32, caching='unchanged')
        finite_nonzero = values[np.isfinite(values) & (values != 0)]
        if finite_nonzero.size == 0:
            raise ValueError('The display background has no nonzero values on the lesion grid.')
        vmin, vmax = np.percentile(finite_nonzero, [2, 99])
        if vmax <= vmin:
            vmin = min(0, float(vmin))
            vmax = max(float(vmax), vmin + 1)
        return values, Normalize(vmin=vmin, vmax=vmax, clip=True)

    @property
    def extent(self):
        x, y = self.affine[:2, 3]
        dx, dy = np.diag(self.affine)[:2]
        return (x - dx / 2, x + (self.shape[0] - 0.5) * dx,
                y - dy / 2, y + (self.shape[1] - 0.5) * dy)

    @property
    def z_mm(self):
        return self.affine[2, 3] + self.affine[2, 2] * np.arange(self.shape[2])


def select_slices(grid, support, cut_coords):
    if cut_coords is not None:
        coordinates = np.asarray(cut_coords, dtype=float)
        low = grid.z_mm[0] - grid.affine[2, 2] / 2
        high = grid.z_mm[-1] + grid.affine[2, 2] / 2
        if (coordinates.ndim != 1 or not coordinates.size or not np.isfinite(coordinates).all()
                or (coordinates < low).any() or (coordinates > high).any()):
            raise ValueError(f'Axial cut coordinates must be inside the display z range [{low:g}, {high:g}] mm.')
        return np.unique([np.argmin(np.abs(grid.z_mm - position)) for position in coordinates])
    active = np.flatnonzero(support.any(axis=(0, 1)))
    if not active.size:
        active = np.arange(grid.shape[2])
    quantiles = np.linspace(0.1, 0.9, 6) if active.size > 6 else np.linspace(0, 1, active.size)
    return np.unique(active[np.rint(quantiles * (active.size - 1)).astype(int)])


def require_volume(values, shape, label):
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f'{label} has shape {array.shape}. Expected {shape}.')
    return array


def draw_panel(ax, grid, index, support, underlay, data, cmap, norm):
    ax.set_facecolor('#15181c')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if underlay is not None:
        background, background_norm = underlay
        ax.imshow(background[:, :, index].T, origin='lower', extent=grid.extent,
                  cmap='gray', norm=background_norm, interpolation='nearest')
    elif min(grid.shape[:2]) > 1:
        footprint = support[:, :, index].T
        if footprint.any() and not footprint.all():
            ax.contour(footprint, levels=[0.5], colors=['#82909e'], linewidths=[0.55],
                       origin='lower', extent=grid.extent)
    ax.imshow(data, origin='lower', extent=grid.extent, cmap=cmap, norm=norm,
              interpolation='nearest', alpha=0.88 if underlay is not None else 1)
    for position, hemisphere, align in ((0.035, 'L', 'left'), (0.965, 'R', 'right')):
        ax.text(position, 0.035, hemisphere, transform=ax.transAxes, va='bottom',
                ha=align, color='white', fontsize=8,
                bbox={'facecolor': '#15181c', 'edgecolor': 'none', 'pad': 1})


def montage(out_dir, basename, grid, slices, support, underlay, rows, *, title, subtitle,
            cmap_name, limits, colorbar_label, note):
    n_rows = len(rows)
    n_slices = len(slices)
    figure = Figure(figsize=(max(8.2, 2.8 + 1.62 * n_slices), 1.45 + 1.78 * n_rows),
                    facecolor='white')
    FigureCanvasAgg(figure)
    figure.text(0.04, 0.956, title, fontsize=17, fontweight='bold', va='top', color='#202932')
    figure.text(0.04, 0.891, subtitle, fontsize=10, va='top', color='#46515d')
    figure.text(0.04, 0.041, note, fontsize=8.0, va='bottom', color='#46515d')
    panel_grid = figure.add_gridspec(n_rows, n_slices + 2,
                                   width_ratios=[1.05] + [1] * n_slices + [0.11],
                                   left=0.045, right=0.925, bottom=0.13, top=0.80,
                                   wspace=0.075, hspace=0.15)
    cmap = matplotlib.colormaps[cmap_name].copy()
    cmap.set_bad(alpha=0)
    norm = Normalize(*limits)
    for row, (label, values, correction, alpha) in enumerate(rows):
        label_ax = figure.add_subplot(panel_grid[row, 0])
        label_ax.set_axis_off()
        label_ax.text(0, 0.5, label, fontsize=9.5, fontweight='semibold', va='center', color='#202932')
        for col, index in enumerate(slices, start=1):
            ax = figure.add_subplot(panel_grid[row, col])
            data = values[:, :, index].T
            keep = np.isfinite(data)
            if correction is None:
                keep &= data != 0
            else:
                slice_p = correction[:, :, index].T
                keep &= np.isfinite(slice_p) & (slice_p <= alpha)
            draw_panel(ax, grid, index, support, underlay, np.where(keep, data, np.nan), cmap, norm)
            if row == 0:
                ax.set_title(f'z = {grid.z_mm[index]:+g} mm', fontsize=9, pad=5, color='#202932')
    legend_ax = figure.add_subplot(panel_grid[:, -1])
    legend = figure.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=legend_ax)
    legend.set_label(colorbar_label, fontsize=9, labelpad=7)
    legend.ax.tick_params(labelsize=8, length=2.5)
    names = []
    for suffix in ('png', 'pdf'):
        name = f'{basename}.{suffix}'
        figure.savefig(out_dir / name, dpi=300)
        names.append(name)
    figure.clear()
    return names


def difference_rows(grid, result, alpha):
    shape = grid.reference.shape
    difference = require_volume(result['difference_pp'], shape, 'difference_pp')
    rows = [('Unthresholded\neffect', grid.values(difference), None, alpha)]
    for key, label in (('q_bh', 'BH FDR'), ('p_holm', 'Holm FWER')):
        corrected = require_volume(result[key], shape, key)
        positive = np.count_nonzero(np.isfinite(difference) & np.isfinite(corrected)
                                    & (corrected <= alpha))
        rows.append((f'{label} ≤ {alpha:g}\n{positive:,} voxels',
                     rows[0][1], grid.values(corrected), alpha))
    return rows


def plot_group_results(out_dir, reference, prevalence, main, adjusted=None, *, background=None,
                       cut_coords=None, alpha=0.05):
    """Export axial PNG/PDF montages and return their paths relative to out_dir.

    Prevalence contains the Group 1 and Group 2 percentage volumes. Main and optional adjusted
    results contain 3-D difference_pp, q_bh and p_holm arrays aligned with the reference. Effects
    are Group 2 minus Group 1 in percentage points. A background is an optional T1 in the same
    world coordinate system. All resampling in this module is applied only to figure displays.
    """
    if not 0 < alpha < 1:
        raise ValueError('alpha must be between 0 and 1.')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = DisplayGrid(reference)
    group1, group2 = (grid.values(require_volume(data, reference.shape, f'Group {i} prevalence'))
                      for i, data in enumerate(prevalence, start=1))
    support = (group1 > 0) | (group2 > 0)
    slices = select_slices(grid, support, cut_coords)
    underlay = grid.underlay(background)
    space_note = ('Axial coordinates use the supplied MNI-space T1 underlay.' if underlay is not None
                  else 'Gray outline marks observed lesion coverage. Axial coordinates are in MNI space.')
    rows = difference_rows(grid, main, alpha)
    adjusted_rows = difference_rows(grid, adjusted, alpha) if adjusted is not None else None
    main_extent = np.max(np.abs(rows[0][1]), where=np.isfinite(rows[0][1]), initial=0)
    adjusted_extent = (np.max(np.abs(adjusted_rows[0][1]),
                              where=np.isfinite(adjusted_rows[0][1]), initial=0)
                       if adjusted_rows is not None else 0)
    max_effect = float(max(main_extent, adjusted_extent)) or 1.0
    max_prevalence = float(max(np.max(group1, where=np.isfinite(group1), initial=0),
                               np.max(group2, where=np.isfinite(group2), initial=0))) or 1.0

    ns = main.get('ns')
    overlap_rows = [(f'Group {i}' if ns is None else f'Group {i}\nn = {int(ns[i - 1]):,}',
                     data, None, alpha) for i, data in enumerate((group1, group2), start=1)]
    files = montage(out_dir, 'lesion_overlap_groups', grid, slices, support, underlay, overlap_rows,
                    title='Group lesion overlap', subtitle='Percentage of subjects with a lesion at each voxel',
                    cmap_name='magma', limits=(0, max_prevalence), colorbar_label='Lesion prevalence (%)',
                    note=space_note)
    difference_style = {'subtitle': 'Group 2 − Group 1  |  Higher prevalence in blue for Group 1 and red for Group 2',
                        'cmap_name': 'RdBu_r', 'limits': (-max_effect, max_effect),
                        'colorbar_label': 'Difference (percentage points)',
                        'note': f'{space_note}  Corrected voxel totals refer to the full volume.'}
    files.extend(montage(out_dir, 'lesion_group_difference', grid, slices, support, underlay, rows,
                         title='Lesion distribution difference', **difference_style))
    if adjusted_rows is not None:
        files.extend(montage(out_dir, 'lesion_group_difference_volume_adjusted', grid, slices,
                             support, underlay, adjusted_rows,
                             title='Lesion distribution difference adjusted for lesion volume',
                             **difference_style))
    return {'files': files, 'axial_z_mm': grid.z_mm[slices].tolist(),
            'background': str(background) if isinstance(background, (str, Path))
            else ('supplied image' if background is not None else None),
            'display_grid_resampled': grid.resampled}
