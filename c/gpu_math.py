#!/usr/bin/env python3
"""
gpu_math — OpenGL ES 3.1 compute matmul for Android, the safe wrapper.

The C core (`_gles`) is fast but dumb: it will happily allocate until the
GPU memory pool is exhausted, and Android has ONE shared GPU pool. If you
eat it, SurfaceFlinger (the system compositor) can't allocate, so the UI
stutters, goes black, or the launcher gets killed. This wrapper enforces:

  * a hard byte budget (default 128 MB, GLES_MAX_BYTES overrides it),
  * resident buffers (upload weights once, no per-call traffic),
  * row-chunked dispatch: splits a big matmul into bands and sleeps between
    them so the compositor gets GPU time back instead of freezing,
  * explicit free()/close().

NOT a training engine. There is no autograd, no optimizer, no dtype support
beyond float32. It accelerates a matmul-shaped hot spot; it does not make
`model.backward()` run on the GPU.

    from gpu_math import GLDevice
    dev = GLDevice(max_mb=128)
    dev.put("W", w)                  # resident: uploaded once
    dev.matmul_into(x, "W", "y", m=x.shape[0], k=w.shape[0], n=w.shape[1])
    y = dev.get("y")
    dev.free_all()
"""
import time
import numpy as np
import _gles

MB = 1024 * 1024


class GPUOutOfMemory(RuntimeError):
    pass


class GLDevice:
    def __init__(self, max_mb=128):
        self.max_mb = max_mb
        self._import_budget(max_mb)
        self._names = set()
        self.info = _gles.info()

    @staticmethod
    def _import_budget(mb):
        # C reads GLES_MAX_BYTES on first allocation
        import os
        os.environ.setdefault("GLES_MAX_BYTES", str(int(mb * MB)))

    # ---------- buffer management ----------
    def put(self, name, arr):
        a = self._f32(arr)
        try:
            _gles.buf_set(name, a)
        except MemoryError as e:
            raise GPUOutOfMemory(str(e)) from None
        self._names.add(name)
        return name

    def alloc(self, name, m, n):
        """Create a resident float32 (m,n) output buffer."""
        return self.put(name, np.zeros((m, n), np.float32))

    def get(self, name, shape=None):
        st = _gles.stats()
        if st["used"] == 0:
            raise RuntimeError("no resident buffers")
        if shape is None:
            raise ValueError("shape=(m,n) required")
        out = np.empty(shape, np.float32)
        _gles.buf_get(name, out)
        return out

    def free(self, name):
        _gles.buf_free(name)
        self._names.discard(name)

    def free_all(self):
        _gles.buf_free_all()
        self._names.clear()

    def release(self):
        """Free every buffer and tear down the GL/EGL context."""
        _gles.release()
        self._names.clear()

    close = release

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False

    def stats(self):
        st = _gles.stats()
        st["used_mb"] = st["used"] / MB
        st["budget_mb"] = st["budget"] / MB
        return st

    # ---------- math ----------
    def matmul_into(self, a, b, out_name, m=None, k=None, n=None):
        """Compute a @ b on the GPU, writing into resident buffer `out_name`.

        a and b may be resident buffer *names* (str) or arrays/tensors.
        """
        A = self._resolve(a, "a")
        B = self._resolve(b, "b")
        am, ak = self._shape(A)
        bk, bn = self._shape(B)
        m = am if m is None else m
        k = ak if k is None else k
        n = bn if n is None else n
        if ak != bk:
            raise ValueError(f"{am}x{ak} @ {bk}x{bn}: inner dims differ")
        if out_name not in self._names:
            self.alloc(out_name, m, n)
        try:
            _gles.mm_buf(A, B, out_name, m, k, n)
        except MemoryError as e:
            raise GPUOutOfMemory(str(e)) from None
        except RuntimeError as e:
            raise RuntimeError(str(e)) from None

    def matmul(self, a, b):
        """One-shot: returns a new numpy array. Uploads and reads back."""
        A = self._f32(a)
        B = self._f32(b)
        m, k = A.shape
        k2, n = B.shape
        if k != k2:
            raise ValueError(f"{A.shape} @ {B.shape}")
        out = np.zeros((m, n), np.float32)
        try:
            _gles.mm_into(A, B, out)
        except MemoryError as e:
            raise GPUOutOfMemory(str(e)) from None
        return out

    def matmul_chunked(self, a, b, out=None, rows=128, pause=0.002, progress=None):
        """Split rows of A into bands, dispatch each, sleep(pause) between.

        Use this for anything big: a single long dispatch can starve the
        compositor and freeze the screen. `pause` gives it the GPU back.
        """
        A = self._f32(a)
        B = self._f32(b)
        m, k = A.shape
        k2, n = B.shape
        if k != k2:
            raise ValueError(f"{A.shape} @ {B.shape}")
        out = np.zeros((m, n), np.float32) if out is None else out
        bc = np.ascontiguousarray(B)
        for r0 in range(0, m, rows):
            r1 = min(r0 + rows, m)
            band = np.ascontiguousarray(A[r0:r1])
            tmp = np.zeros((r1 - r0, n), np.float32)
            _gles.mm_into(band, bc, tmp)
            out[r0:r1] = tmp
            if progress:
                progress(r1, m)
            if pause:
                time.sleep(pause)
        return out

    # ---------- helpers ----------
    @staticmethod
    def _f32(x):
        if hasattr(x, "detach"):                 # torch tensor
            x = x.detach().cpu().numpy()
        return np.ascontiguousarray(x, dtype=np.float32)

    def _resolve(self, x, label):
        if isinstance(x, str):
            return x
        self.put(label, x)
        return label

    @staticmethod
    def _shape(x):
        if isinstance(x, str):
            raise ValueError("pass m/k/n explicitly when using resident names")
        return x.shape


def _demo():
    dev = GLDevice(max_mb=128)
    print("GPU:", dev.info)
    rng = np.random.default_rng(0)
    print(f"{'n':>5} {'one-shot':>10} {'resident':>10} {'cpu(mm)':>10}  err")
    for n in (128, 256, 512, 1024):
        a = rng.random((n, n), np.float32)
        b = rng.random((n, n), np.float32)
        # one shot
        t = time.perf_counter(); dev.matmul(a, b); t1 = time.perf_counter() - t
        # resident: upload once, time the dispatch + readback
        dev.free_all()
        dev.put("a", a); dev.put("b", b); dev.alloc("c", n, n)
        _gles.mm_buf("a", "b", "c", n, n, n)         # warm
        out = np.empty((n, n), np.float32); _gles.buf_get("c", out)
        t = time.perf_counter()
        for _ in range(3):
            _gles.mm_buf("a", "b", "c", n, n, n)
            _gles.buf_get("c", out)
        t2 = (time.perf_counter() - t) / 3
        t = time.perf_counter(); ref = a @ b; t3 = time.perf_counter() - t
        print(f"{n:5d} {t1*1e3:9.2f}ms {t2*1e3:9.2f}ms {t3*1e3:9.2f}ms  {np.abs(out-ref).max():.3g}")
        print("      stats:", dev.stats())
    dev.free_all()
    print("after free:", dev.stats())


if __name__ == "__main__":
    _demo()
