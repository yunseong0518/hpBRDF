"""Read hpBRDF tables without loading them into memory, and cut them into the per-band files a stock Mitsuba 3 loads.

A ``.hpbrdf`` file is a Mitsuba tensor file with five fields:

    M        (361, 91, 91, 68, 4, 4) float32   Mueller matrix of the BRDF [1/sr], no cosine factor,
                                               indexed [phi_d, theta_d, theta_h, wavelength, row, column]
    phi_d    361 values, theta_d 91 values, theta_h 91 values (radians), wvls 68 values (nm)

    import hpbrdf
    t = hpbrdf.open("data/v2/inpainted/Red rough plastic.hpbrdf")    # instant: the 13 GB stay on disk
    k = t.band(550)                                                   # index of the band nearest to 550 nm
    i, j, h = t.index(phi_d=90, theta_d=45, theta_h=0)                # nearest bin, angles in degrees
    mueller = t.M[i, j, h, k]                                         # 4 x 4, read from disk on access
    spectrum = t.M[i, j, h, :, 0, 0]                                  # BRDF at the 68 wavelengths

The ``measured_polarized`` BSDF of a stock Mitsuba 3 reads at most five wavelengths per file.  ``split`` writes one
file per wavelength (``<out>/<wavelength>.pbrdf``, 191 MB each), which Mitsuba loads with ``wavelength`` set:

    python hpbrdf.py info   "Red rough plastic.hpbrdf"
    python hpbrdf.py split  "Red rough plastic.hpbrdf"                          # -> "Red rough plastic_bands/"
    python hpbrdf.py split  "Red rough plastic.hpbrdf" --wavelengths 450,550,650

Needs numpy only.
"""
import argparse
import builtins
import os
import struct
import sys
import time

import numpy as np

__all__ = ['open', 'split', 'merge', 'Table']

_MAGIC = b'tensor_file\0'
_DTYPES = {1: 'u1', 2: 'i1', 3: '<u2', 4: '<i2', 5: '<u4', 6: '<i4', 7: '<u8', 8: '<i8', 9: '<f2', 10: '<f4', 11: '<f8'}
_CODES = {np.dtype(v): k for k, v in _DTYPES.items()}
_ORDER = ('M', 'phi_d', 'theta_d', 'theta_h', 'wvls')


def _read_header(path):
    """-> {name: (offset, dtype, shape)}"""
    with builtins.open(path, 'rb') as f:
        if f.read(12) != _MAGIC:
            raise ValueError(f'{path} is not a Mitsuba tensor file')
        f.read(2)                                                   # version
        fields = {}
        for _ in range(struct.unpack('<I', f.read(4))[0]):
            name = f.read(struct.unpack('<H', f.read(2))[0]).decode('utf8')
            ndim = struct.unpack('<H', f.read(2))[0]
            dtype = np.dtype(_DTYPES[struct.unpack('<B', f.read(1))[0]])
            offset = struct.unpack('<Q', f.read(8))[0]
            fields[name] = (offset, dtype, struct.unpack('<' + 'Q' * ndim, f.read(8 * ndim)))
    return fields


class Table:
    """One table file.  ``M`` is a read-only memory map; the angle axes are given in degrees."""

    def __init__(self, path):
        self.path = str(path)
        self.fields = _read_header(self.path)
        missing = [n for n in _ORDER if n not in self.fields]
        if missing:
            raise ValueError(f'{path}: fields {missing} are missing')
        offset, dtype, shape = self.fields['M']
        self.M = np.memmap(self.path, dtype=dtype, mode='r', offset=offset, shape=shape)
        self.wavelengths = self._small('wvls').astype(np.int64).ravel()
        self.phi_d, self.theta_d, self.theta_h = (np.degrees(self._small(n).astype(np.float64).ravel()) for n in ('phi_d', 'theta_d', 'theta_h'))

    def _small(self, name):
        offset, dtype, shape = self.fields[name]
        with builtins.open(self.path, 'rb') as f:
            f.seek(offset)
            return np.fromfile(f, dtype=dtype, count=int(np.prod(shape))).reshape(shape)

    def band(self, wavelength):
        """Index of the wavelength nearest to ``wavelength`` [nm]."""
        return int(np.argmin(np.abs(self.wavelengths - wavelength)))

    def index(self, phi_d, theta_d, theta_h):
        """Nearest bin for angles in degrees -> (i_phi_d, i_theta_d, i_theta_h)."""
        return tuple(int(np.argmin(np.abs(axis - v))) for axis, v in ((self.phi_d, phi_d), (self.theta_d, theta_d), (self.theta_h, theta_h)))

    def __repr__(self):
        w = self.wavelengths
        span = f'{w[0]} nm' if len(w) == 1 else f'{w[0]}-{w[-1]} nm'
        return f'Table({os.path.basename(self.path)!r}: M {tuple(self.M.shape)} {self.M.dtype}, {len(w)} wavelength(s) {span}, {os.path.getsize(self.path) / 1e9:.2f} GB)'


def open(path):
    """Open a ``.hpbrdf`` / ``.pbrdf`` file.  Nothing is read until ``M`` is indexed."""
    return Table(path)


class _Writer:
    """Tensor file with the five fields, ``M`` first and written front to back in slabs of phi_d."""

    def __init__(self, path, shape_m, small):
        self.path, self.tmp = path, path + '.part'
        arrays = {'M': None, **small}
        shapes = {'M': tuple(shape_m), **{k: v.shape for k, v in small.items()}}
        dtypes = {'M': np.dtype('<f4'), **{k: v.dtype for k, v in small.items()}}
        head = 12 + 2 + 4 + sum(2 + len(n.encode()) + 2 + 1 + 8 + 8 * len(shapes[n]) for n in _ORDER)
        offsets, pos = {}, head
        for n in _ORDER:
            pos = (pos + 7) // 8 * 8
            offsets[n] = pos
            pos += int(np.prod(shapes[n], dtype=np.uint64)) * dtypes[n].itemsize
        self.end_m = offsets['M'] + int(np.prod(shapes['M'], dtype=np.uint64)) * 4
        self.f = builtins.open(self.tmp, 'wb')
        self.f.write(_MAGIC + struct.pack('<BBI', 1, 0, len(_ORDER)))
        for n in _ORDER:
            label = n.encode()
            self.f.write(struct.pack('<H', len(label)) + label + struct.pack('<HBQ', len(shapes[n]), _CODES[dtypes[n]], offsets[n]))
            self.f.write(struct.pack('<' + 'Q' * len(shapes[n]), *shapes[n]))
        self.f.write(b'\0' * (offsets['M'] - self.f.tell()))
        self._tail = [(offsets[n], np.ascontiguousarray(arrays[n])) for n in _ORDER[1:]]

    def write(self, slab):
        self.f.write(np.ascontiguousarray(slab, dtype='<f4').tobytes())

    def close(self):
        if self.f.tell() != self.end_m:
            raise RuntimeError(f'{self.tmp}: wrote {self.f.tell()} bytes of M, expected {self.end_m}')
        for offset, a in self._tail:
            self.f.write(b'\0' * (offset - self.f.tell()))
            self.f.write(a.tobytes())
        self.f.close()
        os.replace(self.tmp, self.path)

    @staticmethod
    def size(shape_m, small):
        """Size in bytes of the file this writer produces (to recognise a finished file)."""
        shapes = {'M': tuple(shape_m), **{k: v.shape for k, v in small.items()}}
        pos = 12 + 2 + 4 + sum(2 + len(n.encode()) + 2 + 1 + 8 + 8 * len(shapes[n]) for n in _ORDER)
        for n in _ORDER:
            item = 4 if n == 'M' else small[n].dtype.itemsize
            pos = (pos + 7) // 8 * 8 + int(np.prod(shapes[n], dtype=np.uint64)) * item
        return pos


def _extract(table, groups, slab=8, progress=True, pause=0.0):
    """One pass over ``table``: ``groups`` maps an output path to the band indices it receives."""
    axes = {n: table._small(n) for n in ('phi_d', 'theta_d', 'theta_h')}
    wvls = table._small('wvls').ravel()
    n_phi = table.M.shape[0]
    writers = {}
    for path, idx in groups.items():
        small = {**axes, 'wvls': np.ascontiguousarray(wvls[idx])}
        shape = table.M.shape[:3] + (len(idx),) + table.M.shape[4:]
        if os.path.isfile(path) and os.path.getsize(path) == _Writer.size(shape, small):
            continue                                                # already there
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        writers[path] = (_Writer(path, shape, small), idx)
    if not writers:
        return 0
    t0 = time.perf_counter()
    for p0 in range(0, n_phi, slab):
        block = np.asarray(table.M[p0:p0 + slab])                   # (slab, theta_d, theta_h, wavelengths, 4, 4)
        for w, idx in writers.values():
            w.write(block[:, :, :, idx])
        if progress:
            done = min(p0 + slab, n_phi)
            print(f'\r  {done / n_phi:5.1%}  {time.perf_counter() - t0:5.0f} s', end='', file=sys.stderr, flush=True)
        if pause:
            time.sleep(pause)
    for w, _ in writers.values():
        w.close()
    if progress:
        print(file=sys.stderr)
    return len(writers)


def _bands(table, wavelengths):
    if wavelengths is None:
        return list(range(len(table.wavelengths)))
    idx = [table.band(w) for w in wavelengths]
    wrong = [w for w, k in zip(wavelengths, idx) if table.wavelengths[k] != w]
    if wrong:
        raise ValueError(f'not in the table: {wrong} nm (it has {table.wavelengths[0]}..{table.wavelengths[-1]} nm in steps of 8)')
    return idx


def split(path, out_dir=None, wavelengths=None, progress=True, pause=0.0):
    """One file per wavelength: ``<out_dir>/<wavelength>.pbrdf``.  Files that exist are kept.

    ``out_dir`` defaults to the file name without extension + ``_bands``.  Returns {wavelength: path}.
    The whole table is read once (13 GB); each output is 191 MB."""
    table = open(path)
    out_dir = out_dir or os.path.splitext(str(path))[0] + '_bands'
    idx = _bands(table, wavelengths)
    files = {int(table.wavelengths[k]): os.path.join(out_dir, f'{int(table.wavelengths[k])}.pbrdf') for k in idx}
    _extract(table, {files[int(table.wavelengths[k])]: [k] for k in idx}, progress=progress, pause=pause)
    return files


def merge(paths, out_path, slab=8, progress=True, pause=0.0):
    """The inverse of ``split``: tables with ascending wavelengths -> one file."""
    tables = [open(p) for p in paths]
    wvls = np.concatenate([t._small('wvls').ravel() for t in tables])
    if not np.all(np.diff(wvls.astype(np.int64)) > 0):
        raise ValueError('wavelengths must ascend')
    first = tables[0]
    for t in tables[1:]:
        if t.M.shape[:3] != first.M.shape[:3] or t.M.shape[4:] != first.M.shape[4:]:
            raise ValueError(f'{t.path}: shape {t.M.shape} does not fit {first.M.shape}')
        for n in ('phi_d', 'theta_d', 'theta_h'):
            if not np.array_equal(t._small(n), first._small(n)):
                raise ValueError(f'{t.path}: axis {n} differs')
    small = {**{n: first._small(n) for n in ('phi_d', 'theta_d', 'theta_h')}, 'wvls': np.ascontiguousarray(wvls)}
    shape = first.M.shape[:3] + (len(wvls),) + first.M.shape[4:]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    w, t0, n_phi = _Writer(str(out_path), shape, small), time.perf_counter(), first.M.shape[0]
    for p0 in range(0, n_phi, slab):
        w.write(np.concatenate([np.asarray(t.M[p0:p0 + slab]) for t in tables], axis=3))
        if progress:
            print(f'\r  {min(p0 + slab, n_phi) / n_phi:5.1%}  {time.perf_counter() - t0:5.0f} s', end='', file=sys.stderr, flush=True)
        if pause:
            time.sleep(pause)
    w.close()
    if progress:
        print(file=sys.stderr)
    return str(out_path)


def _wavelength_list(text):
    """'414-694:8' or '450,550,650' -> list of int"""
    if text is None:
        return None
    if ':' in text:
        span, step = text.split(':')
        lo, hi = span.split('-')
        return list(range(int(lo), int(hi) + 1, int(step)))
    return [int(v) for v in text.split(',')]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('info', help='print what a file holds')
    p.add_argument('file')
    p = sub.add_parser('split', help='one .pbrdf per wavelength')
    p.add_argument('file')
    p.add_argument('-o', '--out', default=None, help='folder (default: <file>_bands)')
    p.add_argument('--wavelengths', default=None, help="'414-694:8' or '450,550,650' (default: all)")
    args = ap.parse_args(argv)
    if args.command == 'info':
        t = open(args.file)
        print(t)
        print('wavelengths [nm]:', ' '.join(str(w) for w in t.wavelengths))
        print(f'phi_d   {len(t.phi_d)} values, {t.phi_d[0]:.0f} .. {t.phi_d[-1]:.0f} deg')
        print(f'theta_d {len(t.theta_d)} values, {t.theta_d[0]:.0f} .. {t.theta_d[-1]:.0f} deg')
        print(f'theta_h {len(t.theta_h)} values, {t.theta_h[0]:.0f} .. {t.theta_h[-1]:.0f} deg (denser near 0)')
    else:
        files = split(args.file, args.out, _wavelength_list(args.wavelengths))
        print(f'{len(files)} files in {os.path.dirname(next(iter(files.values())))}')


if __name__ == '__main__':
    main()
