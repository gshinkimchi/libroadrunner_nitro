"""NamedArray: libroadrunner's numpy array with row and column names."""
# Moved from Tellurium Nitro (tellurium_nitro/roadrunner/extended_roadrunner.py, Apache 2.0).
import numpy as np


class NamedArray(np.ndarray):
    """numpy array with ``rownames`` / ``colnames``, printed as libroadrunner prints its NamedArray.
    ``a['S1']``: the column (or row) of that name."""

    def __new__(cls, a, rownames=(), colnames=()):
        """NamedArray(shape) as libroadrunner (a float array of that shape), or NamedArray(data, rownames,
        colnames)."""
        if isinstance(a, int) or (isinstance(a, tuple) and a and all(isinstance(x, int) for x in a)):
            obj = np.zeros(a).view(cls)
        else:
            obj = np.asarray(a).view(cls)
        obj.rownames, obj.colnames = list(rownames), list(colnames)
        return obj

    def __array_finalize__(self, obj):
        # Names carry over (a copy, a ufunc, a reduction over rows) only where their count still fits the axis;
        # __getitem__ and transpose set them for slices and transposes. (libroadrunner drops them on every
        # derived array.)
        rn, cn = list(getattr(obj, 'rownames', ())), list(getattr(obj, 'colnames', ()))
        fits = self.ndim > 0
        self.rownames = rn if fits and len(rn) == self.shape[0] else []
        self.colnames = cn if fits and len(cn) == self.shape[-1] else []

    def _axis_names(self):
        """Names per axis (1-D: whichever of colnames/rownames is set), None above 2-D."""
        if self.ndim == 2:
            return [self.rownames, self.colnames]
        return [self.colnames or self.rownames] if self.ndim == 1 else None

    def _names_after(self, key):
        """Names per axis of self[key] (slices, integers, one index list or mask), None when unknown."""
        names = self._axis_names()
        k = key if isinstance(key, tuple) else (key,)
        if names is None or len(k) > len(names) or any(x is Ellipsis or x is None for x in k):
            return None
        k = k + (slice(None),) * (len(names) - len(k))
        if sum(not isinstance(x, (int, np.integer, slice)) for x in k) > 1:
            return None  # several index arrays broadcast together
        out = []
        for x, n, size in zip(k, names, self.shape):
            if isinstance(x, (int, np.integer)):
                continue
            if not isinstance(x, slice) and np.ndim(x) != 1:
                return None
            out.append(list(np.asarray(n, dtype=object)[x]) if len(n) == size else [])
        return out

    def transpose(self, *axes):
        out = super(NamedArray, self).transpose(*axes)
        if self.ndim == 2 and axes in ((), (None,), ((1, 0),), (1, 0)):
            out.rownames, out.colnames = list(self.colnames), list(self.rownames)
        elif self.ndim != 1:
            out.rownames, out.colnames = [], []
        return out

    @property
    def T(self):
        return self.transpose()

    __array_priority__ = 1.0  # numpy.concatenate then gives a NamedArray

    def __array_function__(self, func, types, args, kwargs):
        """numpy.concatenate (so vstack, hstack, append) keeps the names: the joined axis has all the arrays' names
        in turn, the other axis the names the arrays share."""
        out = super().__array_function__(func, types, args, kwargs)
        if func is np.concatenate and isinstance(out, NamedArray):
            arrays = [a if isinstance(a, NamedArray) else NamedArray(np.asarray(a)) for a in args[0]]
            axis = kwargs.get('axis', args[1] if len(args) > 1 else 0)
            out.rownames, out.colnames = [], []
            if out.ndim == 2 and axis is not None:
                rows, cols = [a.rownames for a in arrays], [a.colnames for a in arrays]
                joined, shared = (rows, cols) if axis % 2 == 0 else (cols, rows)
                joined = sum(joined, []) if all(joined) else []
                shared = shared[0] if all(n == shared[0] for n in shared) else []
                out.rownames, out.colnames = (joined, list(shared)) if axis % 2 == 0 else (list(shared), joined)
        return out

    # Pickling as libroadrunner's NamedArray: NamedArray(shape) then __setstate__(dict).
    def __getstate__(self):
        a = np.ascontiguousarray(self, dtype=float)
        return {'_pickle_version': 1, 'array': a.tobytes(), 'rownames': list(self.rownames),
                'colnames': list(self.colnames), 'nDims': a.ndim,
                'dim1': a.shape[0] if a.ndim > 0 else 0, 'dim2': a.shape[1] if a.ndim > 1 else 0}

    def __reduce_ex__(self, protocol):
        if self.ndim > 2 or self.dtype != float:  # outside libroadrunner's format: numpy's, plus the names
            f, args, state = np.ndarray.__reduce__(self)
            return f, args, (state, list(self.rownames), list(self.colnames))
        return NamedArray, (tuple(self.shape),), self.__getstate__(), None, None

    def __reduce__(self):
        return self.__reduce_ex__(2)

    def __setstate__(self, state):
        if isinstance(state, dict):
            shape = (state['dim1'], state['dim2'])[:state['nDims']]
            np.ndarray.__setstate__(self, (1, shape, np.dtype(float), False, state['array']))
            self.rownames, self.colnames = list(state['rownames']), list(state['colnames'])
        else:  # pickles from roadrunner_nitro 0.1: (ndarray state, rownames, colnames)
            super(NamedArray, self).__setstate__(state[0])
            self.rownames, self.colnames = state[1], state[2]

    def __getitem__(self, key):
        if isinstance(key, str):
            a = np.asarray(self)
            if key in self.colnames:
                return a[..., self.colnames.index(key)]
            if key in self.rownames:
                return a[self.rownames.index(key)]
            raise KeyError(key)
        out = super(NamedArray, self).__getitem__(key)
        if isinstance(out, NamedArray):
            names = self._names_after(key)
            if names is not None and len(names) == out.ndim == 2:
                out.rownames, out.colnames = names
            elif names is not None and len(names) == out.ndim == 1:
                out.rownames, out.colnames = [], names[0]
            else:
                out.rownames, out.colnames = [], []
        return out

    def __str__(self):
        a = np.asarray(self)
        if a.ndim != 2 or not len(a) or len(self.colnames) != a.shape[1] or \
                (self.rownames and len(self.rownames) != a.shape[0]):
            return str(a)
        cells = [[format(v, 'g') for v in row] for row in a]
        w = [max([len(n)] + [len(r[j]) for r in cells]) + 1 for j, n in enumerate(self.colnames)]
        rn = max([len(n) for n in self.rownames] or [0])
        out = [' ' * rn + '   ' + ','.join(n.rjust(x) for n, x in zip(self.colnames, w))]
        for i, r in enumerate(cells):
            row = ','.join(c.rjust(x) for c, x in zip(r, w))
            lead = self.rownames[i].ljust(rn) if rn else ''
            out.append(lead + (' [[' if i == 0 else '  [') + row + (']]' if i == len(cells) - 1 else '],'))
        return '\n'.join(out) + '\n'

    __repr__ = __str__


def _named(t):
    """(array, row ids, column ids) from roadrunner_nitro.core -> NamedArray."""
    return NamedArray(t[0], t[1], t[2])
