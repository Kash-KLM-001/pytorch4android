#!/usr/bin/env python3
"""
OpenGL ES 3.1 compute-shader matrix multiply for Android phones.

Python-only: ctypes -> libEGL + libGLESv2 (both ship with Android 7.0+).
No NDK, no C, no compilation. Data goes in as a numpy array (or a torch
tensor on CPU) and comes back as a numpy array.

Why a separate module? PyTorch has no OpenGL/OpenGL-ES backend. ATen
dispatch keys are CPU / CUDA / Vulkan / ... — there is no `device="gl"`.
Adding one means compiling new kernels into libtorch_cpu.so. This file
gives you *real OpenGL GPU math* alongside torch, not inside it.

Usage:
    from gles_compute import GLCompute
    gpu = GLCompute()                       # creates a surfaceless EGL context
    c = gpu.matmul(a, b)                    # float32 NxN, on the GPU
    print(gpu.info)                         # actual GL_RENDERER string

    # torch tensors in/out:
    t = torch.from_numpy(gpu.matmul(x.numpy(), y.numpy()))

Limitations, stated honestly:
* GLES 3.1+ required for compute shaders. Most Android 7+ phones have
  GLES 3.2, but a few old chips only expose 3.0 -> init will raise.
* Only the ops you write a shader for exist (here: matmul). This is not
  a general torch backend and will not accelerate arbitrary nn.Module.
* One large matmul is usually slower than Vulkan or even tuned ARM CPU
  BLAS. Benchmark your own workload; do not assume GPU == faster.
"""
import ctypes as C
import ctypes.util
import numpy as np

# ---- EGL / GLES constants -------------------------------------------------
EGL_DEFAULT_DISPLAY = 0
EGL_NO_DISPLAY = 0
EGL_NO_CONTEXT = 0
EGL_SURFACE_TYPE = 0x3033
EGL_PBUFFER_BIT = 0x0001
EGL_RENDERABLE_TYPE = 0x3040
EGL_OPENGL_ES3_BIT = 0x00000040
EGL_RED_SIZE, EGL_GREEN_SIZE, EGL_BLUE_SIZE, EGL_ALPHA_SIZE = 0x3024, 0x3023, 0x3022, 0x3021
EGL_CONTEXT_CLIENT_VERSION = 0x3098
EGL_NONE = 0x3038
EGL_WIDTH, EGL_HEIGHT = 0x3056, 0x3057

GL_COMPUTE_SHADER = 0x91B9
GL_VERTEX_SHADER = 0x8B31
GL_FRAGMENT_SHADER = 0x8B30
GL_SHADER_STORAGE_BUFFER = 0x90D2
GL_ARRAY_BUFFER = 0x8894
GL_STATIC_DRAW = 0x88E4
GL_STREAM_DRAW = 0x88E0
GL_READ_ONLY = 0x88B8
GL_WRITE_ONLY = 0x88B9
GL_READ_WRITE = 0x88BA
GL_COMPILE_STATUS = 0x8B81
GL_LINK_STATUS = 0x8B82
GL_INFO_LOG_LENGTH = 0x8B84
GL_SHADER_STORAGE_BARRIER_BIT = 0x00002000
GL_RENDERER = 0x1F01
GL_VENDOR = 0x1F00
GL_VERSION = 0x1F02
GL_MAX_COMPUTE_WORK_GROUP_COUNT = 0x91BE

CSOURCE = r"""#version 310 es
precision highp float;
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
uniform int u_n;
layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float b[]; };
layout(std430, binding = 2) writeonly buffer C { float c[]; };
void main() {
    int row = int(gl_GlobalInvocationID.y);
    int col = int(gl_GlobalInvocationID.x);
    if (row >= u_n || col >= u_n) return;
    float acc = 0.0;
    for (int k = 0; k < u_n; ++k) {
        acc += a[row * u_n + k] * b[k * u_n + col];
    }
    c[row * u_n + col] = acc;
}
"""

# GLES compute dispatch needs only a compute program (no VS/FS).


def _lib(name):
    for p in (name, f"/system/lib64/{name}", f"/vendor/lib64/{name}"):
        try:
            return C.CDLL(p)
        except OSError:
            pass
    raise RuntimeError(f"cannot load {name} (need Android 7+ with GLES)")


class GLCompute:
    def __init__(self, width=64, height=64):
        self.egl = _lib("libEGL.so")
        self.gl = _lib("libGLESv2.so")
        self._bind_egl()
        self._bind_gl()
        self.ctx = self._make_context(width, height)
        self.prog = self._build_program()
        self.u_n = self.gl.glGetUniformLocation(self.prog, b"u_n")
        self.info = self._info()

    # ---------------- EGL plumbing ----------------
    def _bind_egl(self):
        e = self.egl
        e.eglGetDisplay.restype = C.c_void_p
        e.eglGetDisplay.argtypes = [C.c_void_p]
        e.eglInitialize.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int)]
        e.eglInitialize.restype = C.c_int
        e.eglChooseConfig.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_void_p), C.c_int, C.POINTER(C.c_int)]
        e.eglChooseConfig.restype = C.c_int
        e.eglCreatePbufferSurface.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_int)]
        e.eglCreatePbufferSurface.restype = C.c_void_p
        e.eglCreateContext.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_int)]
        e.eglCreateContext.restype = C.c_void_p
        e.eglMakeCurrent.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        e.eglMakeCurrent.restype = C.c_int
        e.eglGetError.restype = C.c_int

    def _bind_gl(self):
        g = self.gl
        g.glCreateShader.argtypes = [C.c_uint]; g.glCreateShader.restype = C.c_uint
        g.glShaderSource.argtypes = [C.c_uint, C.c_int, C.POINTER(C.c_char_p), C.POINTER(C.c_int)]
        g.glCompileShader.argtypes = [C.c_uint]
        g.glGetShaderiv.argtypes = [C.c_uint, C.c_uint, C.POINTER(C.c_int)]
        g.glGetShaderInfoLog.argtypes = [C.c_uint, C.c_int, C.POINTER(C.c_int), C.c_char_p]
        g.glCreateProgram.restype = C.c_uint
        g.glAttachShader.argtypes = [C.c_uint, C.c_uint]
        g.glLinkProgram.argtypes = [C.c_uint]
        g.glGetProgramiv.argtypes = [C.c_uint, C.c_uint, C.POINTER(C.c_int)]
        g.glGetProgramInfoLog.argtypes = [C.c_uint, C.c_int, C.POINTER(C.c_int), C.c_char_p]
        g.glUseProgram.argtypes = [C.c_uint]
        g.glGenBuffers.argtypes = [C.c_int, C.POINTER(C.c_uint)]
        g.glDeleteBuffers.argtypes = [C.c_int, C.POINTER(C.c_uint)]
        g.glBindBuffer.argtypes = [C.c_uint, C.c_uint]
        g.glBindBufferBase.argtypes = [C.c_uint, C.c_uint, C.c_uint]
        g.glBufferData.argtypes = [C.c_uint, C.c_ssize_t, C.c_void_p, C.c_uint]
        # glGetBufferSubData is not exported by some Android GLES drivers;
        # glMapBufferRange is. Support both.
        self._can_sub = hasattr(g, 'glGetBufferSubData')
        if self._can_sub:
            g.glGetBufferSubData.argtypes = [C.c_uint, C.c_ssize_t, C.c_ssize_t, C.c_void_p]
        g.glMapBufferRange.argtypes = [C.c_uint, C.c_ssize_t, C.c_ssize_t, C.c_uint]
        g.glMapBufferRange.restype = C.c_void_p
        g.glUnmapBuffer.argtypes = [C.c_uint]; g.glUnmapBuffer.restype = C.c_ubyte
        g.glDispatchCompute.argtypes = [C.c_uint, C.c_uint, C.c_uint]
        g.glMemoryBarrier.argtypes = [C.c_uint]
        g.glGetUniformLocation.argtypes = [C.c_uint, C.c_char_p]; g.glGetUniformLocation.restype = C.c_int
        g.glUniform1i.argtypes = [C.c_int, C.c_int]
        g.glGetString.argtypes = [C.c_uint]; g.glGetString.restype = C.c_char_p
        g.glGetIntegerv.argtypes = [C.c_uint, C.POINTER(C.c_int)]

    def _make_context(self, w, h):
        e = self.egl
        dpy = e.eglGetDisplay(C.c_void_p(EGL_DEFAULT_DISPLAY))
        if not dpy or dpy == C.c_void_p(EGL_NO_DISPLAY):
            raise RuntimeError("EGL display unavailable")
        major, minor = C.c_int(), C.c_int()
        if not e.eglInitialize(dpy, C.byref(major), C.byref(minor)):
            raise RuntimeError(f"eglInitialize failed: 0x{e.eglGetError():x}")
        cfg = C.c_void_p()
        attrs = (C.c_int * 13)(
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8,
            EGL_ALPHA_SIZE, 8, EGL_NONE)
        n = C.c_int()
        if not e.eglChooseConfig(dpy, attrs, C.byref(cfg), 1, C.byref(n)) or n.value < 1:
            raise RuntimeError("no EGL GLES3 config (need GLES 3.1+)")
        surf_attrs = (C.c_int * 5)(EGL_WIDTH, w, EGL_HEIGHT, h, EGL_NONE)
        surf = e.eglCreatePbufferSurface(dpy, cfg, surf_attrs)
        if not surf:
            raise RuntimeError(f"pbuffer failed: 0x{e.eglGetError():x}")
        ctx_attrs = (C.c_int * 3)(EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE)
        ctx = e.eglCreateContext(dpy, cfg, C.c_void_p(EGL_NO_CONTEXT), ctx_attrs)
        if not ctx:
            raise RuntimeError(f"EGL context failed: 0x{e.eglGetError():x}")
        if not e.eglMakeCurrent(dpy, surf, surf, ctx):
            raise RuntimeError(f"eglMakeCurrent failed: 0x{e.eglGetError():x}")
        self.dpy, self.surf = dpy, surf
        return ctx

    def _shader(self, typ, src):
        g = self.gl
        s = g.glCreateShader(typ)
        b = src.encode()
        p = C.c_char_p(b)
        g.glShaderSource(s, 1, C.byref(p), C.byref(C.c_int(len(b))))
        g.glCompileShader(s)
        ok = C.c_int()
        g.glGetShaderiv(s, GL_COMPILE_STATUS, C.byref(ok))
        if not ok.value:
            buf = C.create_string_buffer(2048); ln = C.c_int()
            g.glGetShaderInfoLog(s, 2048, C.byref(ln), buf)
            raise RuntimeError("GLSL compile: " + buf.value.decode(errors="replace"))
        return s

    def _build_program(self):
        g = self.gl
        cs = self._shader(GL_COMPUTE_SHADER, CSOURCE)
        p = g.glCreateProgram()
        g.glAttachShader(p, cs)
        g.glLinkProgram(p)
        ok = C.c_int()
        g.glGetProgramiv(p, GL_LINK_STATUS, C.byref(ok))
        if not ok.value:
            buf = C.create_string_buffer(2048); ln = C.c_int()
            g.glGetProgramInfoLog(p, 2048, C.byref(ln), buf)
            raise RuntimeError("GLSL link: " + buf.value.decode(errors="replace"))
        g.glUseProgram(p)
        return p

    def _info(self):
        g = self.gl
        def s(x):
            v = g.glGetString(x)
            return v.decode(errors="replace") if v else "?"
        return {"vendor": s(GL_VENDOR), "renderer": s(GL_RENDERER), "version": s(GL_VERSION)}

    # ---------------- public API ----------------
    def matmul(self, a, b):
        """GPU matrix multiply. a,b: float32 (N,N) numpy or torch CPU tensors."""
        if hasattr(a, "detach"):
            a, b = a.detach().cpu().numpy(), b.detach().cpu().numpy()
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = np.ascontiguousarray(b, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(f"bad shapes {a.shape} @ {b.shape}")
        m, n, k = a.shape[0], b.shape[1], a.shape[1]
        out = np.zeros((m, n), dtype=np.float32)
        g = self.gl
        bufs = (C.c_uint * 3)()
        g.glGenBuffers(3, bufs)
        g.glUseProgram(self.prog)
        g.glUniform1i(self.u_n, k)
        for idx, arr, access in ((0, a, GL_READ_ONLY), (1, b, GL_READ_ONLY), (2, out, GL_WRITE_ONLY)):
            g.glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[idx])
            g.glBufferData(GL_SHADER_STORAGE_BUFFER, arr.nbytes, arr.ctypes.data_as(C.c_void_p),
                           GL_STREAM_DRAW if idx < 2 else GL_STATIC_DRAW)
            g.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, idx, bufs[idx])
        g.glDispatchCompute((n + 7) // 8, (m + 7) // 8, 1)
        g.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT)
        g.glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[2])
        if self._can_sub:
            g.glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, out.nbytes, out.ctypes.data_as(C.c_void_p))
        else:
            GL_MAP_READ_BIT = 0x0001
            ptr = g.glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, out.nbytes, GL_MAP_READ_BIT)
            if not ptr:
                raise RuntimeError("glMapBufferRange failed")
            C.memmove(out.ctypes.data_as(C.c_void_p), ptr, out.nbytes)
            g.glUnmapBuffer(GL_SHADER_STORAGE_BUFFER)
        g.glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        g.glDeleteBuffers(3, bufs)
        return out


if __name__ == "__main__":
    import time
    gpu = GLCompute()
    print("GL:", gpu.info)
    for n in (128, 256, 512):
        a = np.random.rand(n, n).astype(np.float32)
        b = np.random.rand(n, n).astype(np.float32)
        t = time.perf_counter(); c = gpu.matmul(a, b); gt = time.perf_counter() - t
        t = time.perf_counter(); ref = a @ b; ct = time.perf_counter() - t
        print(f"n={n:4d}  GLES={gt*1e3:8.2f}ms  CPU={ct*1e3:8.2f}ms  maxerr={np.abs(c-ref).max():.4g}")
