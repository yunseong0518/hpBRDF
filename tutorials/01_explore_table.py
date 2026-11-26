"""Tutorial 1: look inside an hpBRDF table.  Needs numpy and matplotlib; reads about 40 MB of the 13 GB file.

    python tutorials/01_explore_table.py "data/v2/inpainted/Red rough plastic.hpbrdf"

Writes ``<material>_explore.png`` with four panels:
  1. the BRDF against wavelength for three pairs of directions,
  2. one slice of the BRDF at 550 nm,
  3. how strongly unpolarized light is polarized by the reflection (same slice),
  4. the 16 elements of the Mueller matrix against wavelength for one pair of directions.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import hpbrdf  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('table', help='a .hpbrdf file')
ap.add_argument('--wavelength', type=float, default=550, help='wavelength of the slices [nm]')
ap.add_argument('--phi-d', type=float, default=90, help='phi_d of the slices [deg]')
ap.add_argument('--out', default=None)
args = ap.parse_args()

# ---- 1. open: nothing is read yet ----
t = hpbrdf.open(args.table)
print(t)
name = os.path.splitext(os.path.basename(args.table))[0]
k = t.band(args.wavelength)
wl = t.wavelengths

# ---- 2. one slab of the table: fixed phi_d, all theta_d, theta_h and wavelengths -> (91, 91, 68, 4, 4), 36 MB ----
i_phi = t.index(args.phi_d, 0, 0)[0]
slab = np.asarray(t.M[i_phi], dtype=np.float64)

# The half/difference angles (Rusinkiewicz): theta_h is the angle between the surface normal and the half vector
# of the two directions, theta_d the angle between the half vector and either direction.
#   theta_h = 0             the surface normal halves the two directions: the mirror configuration
#   2 * theta_d             the angle between light and camera
pairs = [('mirror direction, light 30° off the normal', 30, 0), ('mirror direction, light 60° off the normal', 60, 0), ('away from the highlight', 30, 40)]

brdf = slab[..., 0, 0]                                                  # M00 = the ordinary BRDF [1/sr]
with np.errstate(invalid='ignore', divide='ignore'):
    dop = np.sqrt((slab[..., 1:, 0] ** 2).sum(-1)) / brdf              # unpolarized light in: first column of M
    dop = np.where(brdf > 0, dop, np.nan)

fig = plt.figure(figsize=(15.5, 4.3), constrained_layout=True)
grid = fig.add_gridspec(1, 4, width_ratios=[1.15, 1, 1, 1.35])
ink, muted = '#1c2026', '#5b6370'

# panel 1: spectra
ax = fig.add_subplot(grid[0])
for (label, td, th), colour in zip(pairs, ('#1f6fb5', '#d1602a', '#3b8f5a')):
    j, h = t.index(args.phi_d, td, th)[1:]
    ax.plot(wl, brdf[j, h], color=colour, lw=2, label=label)
ax.axvspan(700, wl[-1], color='#f0f1f3', lw=0)
ax.text(705, 0.97, 'near infrared', transform=ax.get_xaxis_transform(), va='top', fontsize=8.5, color=muted)
ax.set_yscale('log')
ax.set_xlim(wl[0], wl[-1])
ax.set_xlabel('wavelength [nm]')
ax.set_ylabel('BRDF  M00  [1/sr]')
ax.set_title('BRDF at 68 wavelengths', fontsize=11, color=ink)
ax.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.17))
ax.grid(True, color='#e3e6ea', lw=0.6)

# panels 2 and 3: slices over (theta_h, theta_d).  theta_h is denser near 0, so the cells are not equally wide.
edges_h = np.concatenate([[0], (t.theta_h[1:] + t.theta_h[:-1]) / 2, [90]])
edges_d = np.concatenate([[0], (t.theta_d[1:] + t.theta_d[:-1]) / 2, [90]])
cmap = plt.get_cmap('viridis').copy()
cmap.set_bad('#d9dde3')                                                 # grey: no value (below the surface, or not measured)
b = np.where(brdf[..., k] > 0, brdf[..., k], np.nan)
pos = b[np.isfinite(b)]
for cell, values, title, kw in ((grid[1], b, f'BRDF at {wl[k]} nm', dict(norm=LogNorm(np.percentile(pos, 2), np.percentile(pos, 99.8)))),
                                (grid[2], dop[..., k], f'Degree of polarization at {wl[k]} nm', dict(vmin=0, vmax=1))):
    ax = fig.add_subplot(cell)
    pc = ax.pcolormesh(edges_h, edges_d, np.ma.masked_invalid(values), cmap=cmap, rasterized=True, **kw)
    ax.set_facecolor('#d9dde3')
    ax.set_xlabel('half angle  θh  [deg]')
    ax.set_ylabel('difference angle  θd  [deg]')
    ax.set_title(title, fontsize=11, color=ink)
    fig.colorbar(pc, ax=ax, shrink=0.9, pad=0.02)
    for _, td, th in pairs:
        ax.plot(th, td, 'o', ms=5, mfc='none', mec='white', mew=1.2)

# panel 4: the Mueller matrix, divided by M00, against wavelength
label, td, th = pairs[1]
j, h = t.index(args.phi_d, td, th)[1:]
m = slab[j, h] / slab[j, h, :, :1, :1]                                  # (68, 4, 4)
outer = grid[3].subgridspec(2, 1, height_ratios=[0.035, 1], hspace=0.02)
head = fig.add_subplot(outer[0])                                        # carries the title only
head.axis('off')
head.text(0.5, 0.0, 'Mueller matrix / M00 against wavelength [nm]', fontsize=11, color=ink, ha='center', va='bottom')
sub = outer[1].subgridspec(4, 4, wspace=0.0, hspace=0.0)
for r in range(4):
    for c in range(4):
        ax = fig.add_subplot(sub[r, c])
        ax.axhline(0, color='#c9ced6', lw=0.6)
        ax.plot(wl, m[:, r, c], color='#1f6fb5', lw=1.4)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xlim(wl[0], wl[-1])
        ax.tick_params(labelsize=7, length=2)
        ax.set_xticks([500, 700, 900])
        ax.set_yticks([-1, 0, 1])
        if r < 3:
            ax.set_xticklabels([])
        if c > 0:
            ax.set_yticklabels([])
        ax.text(0.06, 0.86, f'M{r}{c}', transform=ax.transAxes, fontsize=7.5, color=muted, va='top')

fig.suptitle(f'{name}   (slices at φd = {t.phi_d[i_phi]:.0f}°;  circles: the three pairs of directions of the first panel)', fontsize=10, color=muted, x=0.01, ha='left')
out = args.out or f'{name}_explore.png'
fig.savefig(out, dpi=140)
print('wrote', out)
