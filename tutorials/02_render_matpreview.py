"""Tutorial 2: render Mitsuba's material preview ball with an hpBRDF material.

Runs with the Mitsuba 3 from pip, no custom build:

    pip install mitsuba numpy
    python tutorials/02_render_matpreview.py "data/v2/inpainted/Red rough plastic.hpbrdf" --scene matpreview

``--scene`` is the unpacked material preview scene of the Mitsuba documentation (``matpreview.serialized`` and
``envmap.exr``), https://rgl.s3.eu-central-1.amazonaws.com/scenes/matpreview.zip

Written to ``renders/``:
  <material>_rgb.png     colour picture (bands up to 694 nm)
  <material>_nir.png     near infrared (mean of the bands from 702 nm)
  <material>_dop.png     degree of polarization, black = 0, red = 1
  <material>_aolp.png    angle of linear polarization as hue, brightness = 10 x degree of linear polarization
  <material>_panel.png   the four side by side
  <material>.npz         the Stokes images themselves (see the end of this file)

How it works.  The ``measured_polarized`` BSDF of a stock Mitsuba reads at most five wavelengths from a file, so the
table is first cut into one file per wavelength (``hpbrdf.split``, once, next to the .hpbrdf: 13 GB for all 68
bands).  Then the scene is rendered once per band, with the camera sensitive to that band only, and the pictures are
added up.  ``--step 2`` uses every second band: half the time and disk space, nearly the same picture.
"""
import argparse
import os
import sys
import time

import numpy as np
import mitsuba as mi

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import hpbrdf  # noqa: E402

VISIBLE_MAX = 694          # bands up to here make the colour picture; Mitsuba's film sees nothing beyond 830 nm
NIR_SENSOR = 550.0         # the camera wavelength used for the near-infrared bands (see render_band)


def pick_variant(name):
    """The first spectral + polarized variant that works here: GPU, then CPU."""
    for v in ([name] if name else ['cuda_ad_spectral_polarized', 'llvm_ad_spectral_polarized', 'scalar_spectral_polarized']):
        try:
            mi.set_variant(v)
            mi.load_dict({'type': 'd65'})                       # fails here if the backend is not usable
            return v
        except Exception as exc:                                # noqa: BLE001
            if name:
                raise
            print(f'  variant {v} is not available ({type(exc).__name__})')
    raise RuntimeError('no *_spectral_polarized variant of Mitsuba works on this machine')


def sensor(args, wavelength, width=None, height=None, spp=None):
    """The camera of the scene, sensitive to a 2 nm band around ``wavelength`` only."""
    return {
        'type': 'perspective', 'fov_axis': 'smaller', 'fov': 28.8415,
        'to_world': mi.ScalarTransform4f().look_at(target=[3.04072, -2.85176, 2.80939], origin=[3.69558, -3.46243, 3.25463], up=[-0.317366, 0.312466, 0.895346]),
        'sampler': {'type': 'independent', 'sample_count': spp or args.spp},
        'film': {'type': 'hdrfilm', 'width': width or args.width, 'height': height or args.height, 'pixel_format': 'rgb', 'rfilter': {'type': 'gaussian'}},
        # 'irregular' keeps the band edges out of the compiled kernel, so it is compiled once for all bands
        'srf': {'type': 'irregular', 'wavelengths': f'{wavelength - 1.01}, {wavelength - 1.0}, {wavelength + 1.0}, {wavelength + 1.01}', 'values': '0, 1, 1, 0'},
    }


def scene(args, bsdf, wavelength):
    """The material preview scene (scene.xml of the Mitsuba documentation) with ``bsdf`` on the ball."""
    T = mi.ScalarTransform4f
    mesh = os.path.join(args.scene, 'matpreview.serialized')
    grey = lambda v: {'type': 'rgb', 'value': [v, v, v]}       # noqa: E731
    return {
        'type': 'scene',
        'integrator': {'type': 'stokes', 'nested': {'type': 'path'}},      # 'stokes' adds the Stokes vector to the output
        'sensor': sensor(args, wavelength),
        'light': {'type': 'envmap', 'filename': os.path.join(args.scene, 'envmap.exr'), 'scale': 3.0,
                  'to_world': T([[-0.224951, -0.000001, -0.974370, 0.0], [-0.974370, 0.0, 0.224951, 0.0], [0.0, 1.0, -0.000001, 8.87], [0, 0, 0, 1]]) @ T().rotate([0, 1, 0], -180)},
        'floor': {'type': 'serialized', 'filename': mesh, 'shape_index': 0,
                  'to_world': T([[3.38818, -4.06354, 0, -1.74958], [4.06354, 3.38818, 0, 1.43683], [0, 0, 5.29076, -0.0120714], [0, 0, 0, 1]]) @ T().rotate([0, 0, 1], -4.3),
                  'bsdf': {'type': 'diffuse', 'reflectance': {'type': 'checkerboard', 'color0': grey(0.4), 'color1': grey(0.2), 'to_uv': mi.ScalarTransform3f().scale([8.0, 8.0])}}},
        'inside': {'type': 'serialized', 'filename': mesh, 'shape_index': 1, 'to_world': T([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.0252155], [0, 0, 0, 1]]),
                   'bsdf': {'type': 'diffuse', 'reflectance': grey(0.18)}},
        'ball': {'type': 'serialized', 'filename': mesh, 'shape_index': 2,
                 'to_world': T().translate([0, 0, 0.01]) @ T([[0.614046, 0.614047, 0, -1.78814e-07], [-0.614047, 0.614046, 0, 2.08616e-07], [0, 0, 0.868393, 1.02569], [0, 0, 0, 1]]),
                 'bsdf': bsdf},
    }


_RESPONSE = {}


def film_response(args, wavelength):
    """RGB that the film stores for radiance 1 in the band at ``wavelength`` (the film converts to RGB on its own)."""
    if wavelength not in _RESPONSE:
        probe = mi.load_dict({'type': 'scene', 'integrator': {'type': 'stokes', 'nested': {'type': 'path'}},
                              'sensor': sensor(args, wavelength, 16, 16, 16), 'light': {'type': 'constant', 'radiance': {'type': 'uniform', 'value': 1.0}}})
        _RESPONSE[wavelength] = np.array(mi.render(probe, spp=16))[4:12, 4:12, 3:6].mean((0, 1)).astype(np.float64)
    return _RESPONSE[wavelength]


def render_band(args, file, wavelength, seed):
    """Stokes image (H, W, 4) of one band: s0 (radiance), s1, s2, s3, with respect to the x-axis of the image.

    Bands the film can see: the camera sits at the band, so light and floor are those of that wavelength.
    Longer wavelengths: the camera stays at 550 nm and only the material is taken at its own wavelength."""
    camera = float(wavelength) if wavelength <= VISIBLE_MAX else NIR_SENSOR
    bsdf = {'type': 'measured_polarized', 'filename': file, 'wavelength': float(wavelength), 'alpha_sample': 0.1}
    image = np.array(mi.render(mi.load_dict(scene(args, bsdf, camera)), spp=args.spp, seed=seed)).astype(np.float64)
    k = film_response(args, camera)
    h, w = image.shape[:2]
    stokes = (image[..., 3:15].reshape(h, w, 4, 3) @ k) / (k @ k)          # channels 3..14: s0, s1, s2, s3, each as RGB
    return np.nan_to_num(stokes, nan=0.0, posinf=0.0, neginf=0.0)


def d65(wavelength):
    """Power of the D65 illuminant: Mitsuba multiplies the RGB environment map with it."""
    si = mi.SurfaceInteraction3f()
    si.wavelengths = mi.UnpolarizedSpectrum(float(wavelength))
    return float(np.array(mi.unpolarized_spectrum(mi.load_dict({'type': 'd65'}).eval(si))).reshape(-1)[0])


def srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.round(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)).astype(np.uint8)


def hue(angle, value):
    """Angle 0..pi -> hue (the HSV colours of OpenCV / Polanalyser), brightness ``value``."""
    k = (np.array([5.0, 3.0, 1.0]) + (angle / np.pi * 179 / 180)[..., None] * 6) % 6
    return np.round(255 * value[..., None] * (1 - np.clip(np.minimum(k, 4 - k), 0, 1))).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('table', help='a .hpbrdf file, or a folder with one <wavelength>.pbrdf per band')
    ap.add_argument('--scene', required=True, help='folder with matpreview.serialized and envmap.exr')
    ap.add_argument('--out', default='renders')
    ap.add_argument('--bands', default=None, help='folder for the per-band files (default: next to the .hpbrdf, <name>_bands)')
    ap.add_argument('--step', type=int, default=1, help='use every n-th band (1 = all 68)')
    ap.add_argument('--spp', type=int, default=64, help='samples per pixel and band')
    ap.add_argument('--width', type=int, default=683)
    ap.add_argument('--height', type=int, default=512)
    ap.add_argument('--variant', default=None, help='Mitsuba variant (default: the first *_spectral_polarized one that works)')
    args = ap.parse_args()
    print('Mitsuba', mi.__version__, 'variant', pick_variant(args.variant))

    # ---- 1. one file per band ----
    if os.path.isdir(args.table):
        name = os.path.basename(os.path.normpath(args.table))
        files = {int(os.path.splitext(f)[0]): os.path.join(args.table, f) for f in os.listdir(args.table) if f.endswith('.pbrdf')}
        files = {w: files[w] for w in sorted(files)[::args.step]}
    else:
        name = os.path.splitext(os.path.basename(args.table))[0]
        bands = [int(w) for w in hpbrdf.open(args.table).wavelengths[::args.step]]
        print(f'cutting {len(bands)} bands out of {args.table} (skipped where the files exist)')
        files = hpbrdf.split(args.table, args.bands, wavelengths=bands)
    wavelengths = sorted(files)

    # ---- 2. one render per band ----
    h, w = args.height, args.width
    rgb, rgb_pol, white = np.zeros((h, w, 3)), np.zeros((h, w, 3, 3)), np.zeros(3)
    nir, n_nir = np.zeros((h, w, 4)), 0
    spectral = np.zeros((len(wavelengths), h, w, 4), np.float16)
    t0 = time.perf_counter()
    for i, wavelength in enumerate(wavelengths):
        stokes = render_band(args, files[wavelength], wavelength, seed=1000 + i)
        spectral[i] = np.clip(stokes, -6e4, 6e4)
        if wavelength <= VISIBLE_MAX:
            response = np.array(mi.linear_rgb_rec(float(wavelength))).reshape(-1)[:3].astype(np.float64)   # sRGB of this wavelength
            rgb += stokes[..., :1] * response
            rgb_pol += stokes[..., 1:, None] * response
            white += d65(wavelength) * response
        else:
            nir += stokes / d65(NIR_SENSOR)
            n_nir += 1
        print(f'  {wavelength} nm  ({i + 1}/{len(wavelengths)}, {time.perf_counter() - t0:.0f} s)', flush=True)
    rgb /= white                                                            # a white surface under this light = (1, 1, 1)
    rgb_pol /= white
    nir /= max(n_nir, 1)

    # ---- 3. pictures ----
    luma = np.array([0.2126, 0.7152, 0.0722])
    s0, s = rgb @ luma, rgb_pol @ luma                                      # Stokes vector of the luminance: s0 and (s1, s2, s3)
    with np.errstate(invalid='ignore', divide='ignore'):
        dop = np.where(s0 > 1e-4, np.sqrt((s ** 2).sum(-1)) / s0, 0.0)      # degree of polarization
        dolp = np.where(s0 > 1e-4, np.hypot(s[..., 0], s[..., 1]) / s0, 0.0)
    aolp = np.mod(0.5 * np.arctan2(s[..., 1], s[..., 0]), np.pi)            # angle of linear polarization
    pictures = {
        'rgb': srgb(rgb),
        'nir': np.dstack([srgb(nir[..., 0])] * 3),
        'dop': np.dstack([np.round(255 * np.clip(dop, 0, 1)).astype(np.uint8), np.zeros((h, w, 2), np.uint8)]),
        'aolp': hue(aolp, np.clip(10 * dolp, 0, 1)),
    }
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, name)
    for key, picture in pictures.items():
        mi.Bitmap(np.ascontiguousarray(picture)).write(f'{base}_{key}.png')
    mi.Bitmap(np.ascontiguousarray(np.concatenate([np.concatenate([pictures['rgb'], pictures['nir']], 1), np.concatenate([pictures['dop'], pictures['aolp']], 1)], 0))).write(f'{base}_panel.png')

    # rgb       (H, W, 3)       linear sRGB, white = 1
    # rgb_pol   (H, W, 3, 3)    s1, s2, s3 per colour channel: [..., k - 1, channel]
    # nir       (H, W, 4)       Stokes image, mean of the near-infrared bands
    # spectral  (n, H, W, 4)    Stokes image of every band (radiance; float16)
    np.savez_compressed(f'{base}.npz', rgb=rgb.astype(np.float32), rgb_pol=rgb_pol.astype(np.float32), nir=nir.astype(np.float32),
                        spectral=spectral, wavelengths=np.array(wavelengths))
    print(f'{time.perf_counter() - t0:.0f} s for {len(wavelengths)} bands -> {base}_panel.png')


if __name__ == '__main__':
    main()
