# hpBRDF: Hyperspectral Polarimetric BRDFs of Real-world Materials

**SIGGRAPH Asia 2025** · [Project page](https://yunseong0518.github.io/projects/hpBRDF/) · [Paper](https://dl.acm.org/doi/10.1145/3757377.3763853) · [arXiv](https://arxiv.org/pdf/2509.13779) · [Dataset on Hugging Face](https://huggingface.co/datasets/yunseongmoon/Hyperspectral-Polarimetric-BRDF)

![The 14 materials of the dataset on the material preview ball of Mitsuba 3](docs/matpreview.jpg)

*The 14 materials of the dataset, rendered directly from the measured tables. No reflectance model is fitted.*

hpBRDF is a database of measured reflectance. For each of 14 real-world materials it provides the polarimetric BRDF, a full 4×4 Mueller matrix for every pair of incident and outgoing directions, at 68 wavelengths from 414 to 950 nm. Each material is one file in the format of the `measured_polarized` BSDF of [Mitsuba 3](https://www.mitsuba-renderer.org/).

This repository contains the code to download, read and render the dataset.

| | |
|---|---|
| Materials | 14 isotropic materials: metals, glass, plastics, silicone |
| Spectral sampling | 68 bands, 414–950 nm, 8 nm apart (10 nm FWHM): visible and near infrared |
| Polarization | full 4×4 Mueller matrix: linear and circular components |
| Angular sampling | half/difference angles, 361 × 91 × 91 bins (φd × θd × θh) |
| Format | one `.hpbrdf` file per material (13 GB), layout of the KAIST pBRDF dataset |
| Code | [`hpbrdf.py`](hpbrdf.py) (reader), [`download_hpbrdf.py`](download_hpbrdf.py), [`tutorials/`](tutorials) |

> **Dataset v2 is now released (November 2026).** The tables were rebuilt with a corrected calibration. Use v2 for new work. v1, the tables released with the paper, remains available. See [Versions](#versions).

## Hyperspectral polarimetric BRDF (hpBRDF)

Existing measured BRDF databases resolve either the spectrum or the polarization state. hpBRDF resolves both.

| Database | Spectral sampling | Polarization |
|---|---|---|
| MERL [Matusik et al. 2003], UTIA [Filip and Vávra 2014] | RGB | intensity only |
| RGL [Dupuy and Jakob 2018] | hyperspectral, 360–1000 nm | intensity only |
| KAIST pBRDF [Baek et al. 2020] | 5 bands, 450–650 nm | full Mueller matrix |
| **hpBRDF** | **68 bands, 414–950 nm** | **full Mueller matrix** |

**Polarization depends on wavelength.** The two cannot be measured separately and combined afterwards. Red rough plastic is strongly polarized where it is dark and weakly where it is bright:

![Red rough plastic: all bands together, and eight wavelengths with intensity and angle of linear polarization](docs/spectral_polarization.jpg)

*Red rough plastic under unpolarized light. Top: intensity. Bottom: angle of linear polarization (AoLP) as hue, with the brightness given by the degree of linear polarization (DoLP). The first column combines all bands.*

**Visible and near infrared in one table.** The 36 bands up to 694 nm give the color of a material; the 32 bands from 702 to 950 nm cover the range of silicon sensors beyond the visible. A material can look different in the two ranges:

![The 14 materials, each picture split into its sRGB and its near-infrared rendering](docs/matpreview_vis_nir.jpg)

*Each picture is split along its diagonal: sRGB at the upper left, near infrared (mean of the bands from 702 to 950 nm) at the lower right. Fake gold loses its color in the near infrared and resembles Aluminum and SUJ2.*

**The complete Mueller matrix.** A render with these tables yields the full Stokes vector for any polarization state of the light, including circular polarization:

![Black glass: color picture and the Stokes components s1, s2, s3](docs/stokes.jpg)

*Black glass, rendered with the Stokes integrator of Mitsuba 3. Green is positive, red is negative.*

**Measured data, ready to use.** The tables are measurements, not fits of a model, and the bins that hold a measurement are also published on their own. The tutorials below run with the Mitsuba 3 from `pip`; nothing has to be compiled.

## Getting started

26 GB of free disk space are required: 13 GB for one material and 13 GB for the per-band files of the render tutorial.

**1. Get the code and one material**

```bash
git clone https://github.com/yunseong0518/hpBRDF
cd hpBRDF
pip install mitsuba numpy matplotlib huggingface_hub
python download_hpbrdf.py --material "Red rough plastic"
```

This writes `data/v2/inpainted/Red rough plastic.hpbrdf` (13 GB). `python download_hpbrdf.py --list` shows all materials.

**2. Inspect the table**

```bash
python tutorials/01_explore_table.py "data/v2/inpainted/Red rough plastic.hpbrdf"
```

![Output of the first tutorial](docs/explore.png)

*`Red rough plastic_explore.png`: the BRDF against wavelength, one slice of the BRDF and of the degree of polarization at 550 nm, and the Mueller matrix against wavelength.*

The script reads about 40 MB of the file. Options: `--wavelength` and `--phi-d` choose the slice, `--out` the output file.

**3. Render it**

Download and unpack the material preview scene of the Mitsuba documentation, [matpreview.zip](https://rgl.s3.eu-central-1.amazonaws.com/scenes/matpreview.zip), then:

```bash
python tutorials/02_render_matpreview.py "data/v2/inpainted/Red rough plastic.hpbrdf" --scene matpreview
```

![Output of the second tutorial](docs/tutorial_render.jpg)

*`renders/Red rough plastic_panel.png`: color, near infrared, degree of polarization, angle of polarization.*

The script cuts the table into one file per band (once, next to the `.hpbrdf` file), renders the scene once per band and adds the pictures up. It writes the four pictures, the panel and `renders/Red rough plastic.npz` with the Stokes images of every band.

| Option | Meaning |
|---|---|
| `--step N` | use every N-th band (default 1: all 68) |
| `--spp N` | samples per pixel and band (default 64) |
| `--width`, `--height` | size of the pictures (default 683 × 512) |
| `--variant NAME` | Mitsuba variant (default: the first `*_spectral_polarized` variant that works, GPU first) |
| `--bands DIR` | folder for the per-band files |
| `--out DIR` | folder for the results (default `renders`) |

## Using the code

### Reading a table: `hpbrdf.py`

[`hpbrdf.py`](hpbrdf.py) needs only numpy. It maps the table into memory and loads only what is indexed:

```python
import hpbrdf

t = hpbrdf.open("data/v2/inpainted/Red rough plastic.hpbrdf")   # instant: the 13 GB stay on disk
print(t)                                           # shape, wavelengths, size
k = t.band(550)                                    # index of the band nearest to 550 nm
i, j, h = t.index(phi_d=90, theta_d=60, theta_h=0) # nearest bin, angles in degrees

mueller  = t.M[i, j, h, k]            # 4×4 Mueller matrix [1/sr]
spectrum = t.M[i, j, h, :, 0, 0]      # the BRDF at the 68 wavelengths
slab     = t.M[i]                     # one φd slab: (91, 91, 68, 4, 4), 36 MB
```

`t.wavelengths` holds the 68 wavelengths in nm; `t.phi_d`, `t.theta_d` and `t.theta_h` hold the angle axes in degrees.

| Function | Purpose |
|---|---|
| `hpbrdf.open(path)` | open a `.hpbrdf` or `.pbrdf` file without reading it |
| `hpbrdf.split(path, out_dir=None, wavelengths=None)` | write one `.pbrdf` file per band (191 MB each); returns `{wavelength: path}` |
| `hpbrdf.merge(paths, out_path)` | the inverse of `split` |

From the command line:

```bash
python hpbrdf.py info  "data/v2/inpainted/Red rough plastic.hpbrdf"
python hpbrdf.py split "data/v2/inpainted/Red rough plastic.hpbrdf" --wavelengths 450,550,650
```

### Rendering with Mitsuba 3

The `measured_polarized` BSDF of a stock Mitsuba 3 reads at most five wavelengths from one file. A `.hpbrdf` file holds 68. There are two ways to render it.

**One band at a time, stock Mitsuba.** This is what the tutorial does. Cut the table into one file per band, once:

```python
import mitsuba as mi
import hpbrdf

mi.set_variant("cuda_ad_spectral_polarized")       # or llvm_ad_spectral_polarized

bands = hpbrdf.split("data/v2/inpainted/Red rough plastic.hpbrdf")   # -> "Red rough plastic_bands/550.pbrdf", ...

bsdf = mi.load_dict({
    "type": "measured_polarized",
    "filename": bands[550],
    "wavelength": 550.0,
    "alpha_sample": 0.1,
})
```

Render once per band and add the pictures up; [`tutorials/02_render_matpreview.py`](tutorials/02_render_matpreview.py) shows the steps. One band takes 191 MB of memory.

**All 68 bands in one BSDF, patched Mitsuba.** This needs a one-line change in Mitsuba, see [Building Mitsuba 3 with 68 bands](#building-mitsuba-3-with-68-bands). The table then takes 13 GB of memory.

```python
bsdf = mi.load_dict({"type": "measured_polarized", "filename": "data/v2/inpainted/Red rough plastic.hpbrdf", "alpha_sample": 0.1})
```

As in the `measured_polarized` plugin, `alpha_sample` sets the GGX roughness that is used to importance sample outgoing directions. Any value gives a correct result; the noise level varies. The BSDF is supported in the `*_spectral_polarized` variants only.

Render with the `inpainted` files. The `measured` files contain NaN and are meant for analysis.

### Downloading: `download_hpbrdf.py`

```bash
python download_hpbrdf.py --list
python download_hpbrdf.py --material "Red rough plastic"                      # v2, inpainted (13 GB)
python download_hpbrdf.py --material "Red rough plastic" "Black glass"        # several materials
python download_hpbrdf.py --material "Red rough plastic" --variant measured   # v2, measured bins only
python download_hpbrdf.py --material "Red rough plastic" --version v1         # the 2025 release
python download_hpbrdf.py --all                                               # all 14 materials (182 GB)
```

Files go to `data/v2/inpainted/`, `data/v2/measured/` or `data/v1/`; `--output-dir` changes `data`.

## Data reference

### Materials

| Group | Materials |
|---|---|
| Metals | `Aluminum`, `SUJ2`, `Fake gold` |
| Glass | `Black glass` |
| Smooth dielectrics | `White billiard`, `White smooth plastic` |
| Rough plastics | `White rough plastic`, `Black rough plastic`, `Silver rough plastic`, `Red rough plastic`, `Yellow rough plastic`, `Plum rough plastic` |
| Silicone | `Green silicone`, `Gray silicone` |

### File format

A `.hpbrdf` file is a Mitsuba tensor file with five fields, the layout of the [KAIST pBRDF dataset](https://vclab.kaist.ac.kr/siggraph2020/pbrdfdataset/kaistdataset.html) with a longer wavelength axis.

| Field | Shape | Content |
|---|---|---|
| `M` | (361, 91, 91, 68, 4, 4) float32 | Mueller matrix of the BRDF in 1/sr, without a cosine factor, indexed `[phi_d, theta_d, theta_h, wavelength, row, column]`. `M[..., 0, 0]` is the ordinary BRDF |
| `phi_d` | 361 | −180° to 180° in 1° steps, stored in radians |
| `theta_d` | 91 | 0° to 90° in 1° steps, stored in radians |
| `theta_h` | 91 | 0° to 90°, denser near 0: θh(i) = (i / 90)² · 90°, stored in radians |
| `wvls` | 68 | 414, 422, …, 950 nm, uint16 |

The angles are the half/difference angles of Rusinkiewicz; the materials are treated as isotropic. θh = 0 is the mirror configuration, and 2·θd is the angle between light and camera.

### Measured and inpainted tables

![One slice of a table before and after inpainting](docs/coverage.png)

*White billiard, 550 nm, the slice at φd = 90°. Grey: no value.*

Each material is captured as a sphere under 25 light positions, which determines the part of a table that holds a measurement:

- A measurement exists for θd between about 11° and 73°, that is, for a light between about 22° and 146° from the camera. About 20% of the bins above the surface hold a measurement.
- `inpainted` fills the remaining bins from their neighbours, smooths the result and projects every bin to a physically valid Mueller matrix. Bins beyond the measured range are extrapolated; their values are tied together along the wavelength axis, so that they do not change from band to band more than the measured bins do. This is the variant to render with.
- `measured` holds the measured bins only and NaN everywhere else. Use it to fit a model or to check what a result rests on.
- Bins with the light or the camera below the surface are NaN in both variants.

### Versions

Both versions are in the Hugging Face repository.

| | v1 | v2 |
|---|---|---|
| Released | 2025, with the paper | November 2026 |
| Folder | `v1/` | `v2/inpainted/`, `v2/measured/` |
| Use it for | reproducing the figures of the paper | everything else |

## Building Mitsuba 3 with 68 bands

Only needed to load a whole `.hpbrdf` file as one BSDF. The tutorials run without it.

**1. Get the Mitsuba 3 source code**

```bash
git clone -b stable --recursive https://github.com/mitsuba-renderer/mitsuba3
```

**2. Change the wavelength allocation in `measured_polarized.cpp`**

Add `#include <vector>` near the top of `mitsuba3/src/bsdfs/measured_polarized.cpp` and change the allocation (around line 158):

```diff
- ScalarFloat wavelengths[5];
- for (size_t i = 0; i < 5; ++i) {
+ std::vector<ScalarFloat> wavelengths(wvls.shape[0]);
+ for (size_t i = 0; i < wvls.shape[0]; ++i) {
      wavelengths[i] = ScalarFloat(((uint16_t *) wvls.data)[i]);
  }
```

Or copy the modified file from this repository:

```bash
cp measured_polarized.cpp mitsuba3/src/bsdfs/measured_polarized.cpp
```

**3. Compile**

Follow the [official instructions](https://mitsuba.readthedocs.io/en/stable/src/developer_guide/compiling.html) and enable the `_spectral_polarized` variants in `mitsuba3/build/mitsuba.conf`:

```json
"enabled": [
    "scalar_rgb", "scalar_spectral_polarized", "llvm_ad_spectral_polarized"
],
```

## Citation

If you use the dataset, please cite:

```bibtex
@inproceedings{moon2025hyperspectral,
  title={Hyperspectral Polarimetric BRDFs of Real-world Materials},
  author={Moon, Yunseong and Maeda, Ryota and Shin, Suhyun and Hwang, Inseung and Kim, Youngchan and Kim, Min H and Baek, Seung-Hwan},
  booktitle={Proceedings of the SIGGRAPH Asia 2025 Conference Papers},
  pages={1--11},
  year={2025}
}
```
