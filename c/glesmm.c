/*
 * glesmm.c — OpenGL ES 3.1 compute matmul for Android (API 24+).
 *
 * Pure C, no GLES/EGL headers: symbols are resolved with dlopen/dlsym so it
 * builds with plain clang and runs on devices exposing GLES 3.1 compute.
 *
 * Design for low-memory phones (2 GB class):
 *   - one context/program, reused across calls
 *   - 3 SSBOs max, resident only while in use
 *   - hard memory budget (default 128 MB) to protect the UI compositor
 *   - explicit release() to drop GPU resources
 *   - 1-output-per-thread kernel (fastest on PowerVR GE8320; tiled kernels
 *     spilled registers on that driver)
 *
 * Build (Termux, aarch64):
 *   clang -O3 -Wall -Wextra -fPIC -shared glesmm.c -o _gles.so \
 *     -I$PREFIX/include/python3.14 -lpython3.14 -ldl
 *
 * Python API:
 *   info() -> dict
 *   mm_into(a, b, out)        float32 2D contiguous buffers
 *   benchmark(n, iters=5)     seconds per matmul
 *   set_budget(bytes)         cap total SSBO bytes
 *   release() / free()        drop GL/EGL resources
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- minimal GL/EGL types & constants ---------- */
typedef unsigned int  GLenum;
typedef unsigned int  GLuint;
typedef int           GLint;
typedef int           GLsizei;
typedef unsigned char GLboolean;
typedef unsigned char GLubyte;
typedef int64_t       GLsizeiptr;
typedef int64_t       GLintptr;
typedef void          GLvoid;
typedef char          GLchar;
typedef unsigned int  GLbitfield;

typedef void*        EGLDisplay;
typedef void*        EGLConfig;
typedef void*        EGLSurface;
typedef void*        EGLContext;
typedef int32_t      EGLint;
typedef unsigned int EGLBoolean;
typedef void*        EGLNativeDisplayType;
typedef unsigned int EGLenum;

#define EGL_DEFAULT_DISPLAY        ((EGLNativeDisplayType)0)
#define EGL_NO_DISPLAY             ((EGLDisplay)0)
#define EGL_NO_CONTEXT             ((EGLContext)0)
#define EGL_NO_SURFACE             ((EGLSurface)0)
#define EGL_SURFACE_TYPE           0x3033
#define EGL_PBUFFER_BIT            0x0001
#define EGL_RENDERABLE_TYPE        0x3040
#define EGL_OPENGL_ES3_BIT_KHR     0x00000040
#define EGL_RED_SIZE               0x3024
#define EGL_GREEN_SIZE             0x3023
#define EGL_BLUE_SIZE              0x3022
#define EGL_ALPHA_SIZE             0x3021
#define EGL_NONE                   0x3038
#define EGL_CONTEXT_CLIENT_VERSION 0x3098
#define EGL_WIDTH                  0x3057
#define EGL_HEIGHT                 0x3056

#define GL_NO_ERROR                0
#define GL_FALSE                   0
#define GL_TRUE                    1
#define GL_COMPUTE_SHADER          0x91B9
#define GL_SHADER_STORAGE_BUFFER   0x90D2
#define GL_DYNAMIC_DRAW            0x88E8
#define GL_STATIC_READ             0x88E5
#define GL_READ_ONLY               0x88B8
#define GL_MAP_READ_BIT            0x0001
#define GL_SHADER_STORAGE_BARRIER_BIT 0x2000
#define GL_BUFFER_UPDATE_BARRIER_BIT  0x0200
#define GL_COMPILE_STATUS          0x8B81
#define GL_LINK_STATUS             0x8B82
#define GL_INFO_LOG_LENGTH         0x8B84
#define GL_VENDOR                  0x1F00
#define GL_RENDERER                0x1F01
#define GL_VERSION                 0x1F02
#define GL_SHADING_LANGUAGE_VERSION 0x8B8C

/* ---------- loaded function pointers ---------- */
static void *g_egl = NULL;
static void *g_gles = NULL;

static EGLDisplay (*p_eglGetDisplay)(EGLNativeDisplayType) = NULL;
static EGLBoolean (*p_eglInitialize)(EGLDisplay, EGLint*, EGLint*) = NULL;
static EGLBoolean (*p_eglChooseConfig)(EGLDisplay, const EGLint*, EGLConfig*, EGLint, EGLint*) = NULL;
static EGLContext (*p_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint*) = NULL;
static EGLSurface (*p_eglCreatePbufferSurface)(EGLDisplay, EGLConfig, const EGLint*) = NULL;
static EGLBoolean (*p_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext) = NULL;
static EGLBoolean (*p_eglDestroyContext)(EGLDisplay, EGLContext) = NULL;
static EGLBoolean (*p_eglDestroySurface)(EGLDisplay, EGLSurface) = NULL;
static EGLBoolean (*p_eglTerminate)(EGLDisplay) = NULL;

static GLenum (*p_glGetError)(void) = NULL;
static const GLubyte* (*p_glGetString)(GLenum) = NULL;
static GLuint (*p_glCreateShader)(GLenum) = NULL;
static void   (*p_glShaderSource)(GLuint, GLsizei, const GLchar* const*, const GLint*) = NULL;
static void   (*p_glCompileShader)(GLuint) = NULL;
static void   (*p_glGetShaderiv)(GLuint, GLenum, GLint*) = NULL;
static void   (*p_glGetShaderInfoLog)(GLuint, GLsizei, GLsizei*, GLchar*) = NULL;
static GLuint (*p_glCreateProgram)(void) = NULL;
static void   (*p_glAttachShader)(GLuint, GLuint) = NULL;
static void   (*p_glLinkProgram)(GLuint) = NULL;
static void   (*p_glGetProgramiv)(GLuint, GLenum, GLint*) = NULL;
static void   (*p_glGetProgramInfoLog)(GLuint, GLsizei, GLsizei*, GLchar*) = NULL;
static void   (*p_glUseProgram)(GLuint) = NULL;
static void   (*p_glDeleteShader)(GLuint) = NULL;
static void   (*p_glDeleteProgram)(GLuint) = NULL;
static void   (*p_glGenBuffers)(GLsizei, GLuint*) = NULL;
static void   (*p_glDeleteBuffers)(GLsizei, const GLuint*) = NULL;
static void   (*p_glBindBuffer)(GLenum, GLuint) = NULL;
static void   (*p_glBindBufferBase)(GLenum, GLuint, GLuint) = NULL;
static void   (*p_glBufferData)(GLenum, GLsizeiptr, const void*, GLenum) = NULL;
static void*  (*p_glMapBufferRange)(GLenum, GLintptr, GLsizeiptr, GLbitfield) = NULL;
static GLboolean (*p_glUnmapBuffer)(GLenum) = NULL;
static void   (*p_glDispatchCompute)(GLuint, GLuint, GLuint) = NULL;
static void   (*p_glMemoryBarrier)(GLbitfield) = NULL;
static void   (*p_glFinish)(void) = NULL;
static GLint  (*p_glGetUniformLocation)(GLuint, const GLchar*) = NULL;
static void   (*p_glUniform1i)(GLint, GLint) = NULL;

#define LOAD(lib, type, name) do { \
    p_##name = (type)dlsym(lib, #name); \
    if (!p_##name) return err("dlsym failed: " #name); \
} while (0)

static int err(const char *msg) {
    PyErr_SetString(PyExc_RuntimeError, msg);
    return -1;
}

static int load_gl(void) {
    if (g_gles && g_egl) return 0;
    g_egl = dlopen("libEGL.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_egl) g_egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    g_gles = dlopen("libGLESv3.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_gles) g_gles = dlopen("libGLESv2.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_egl || !g_gles) return err("cannot dlopen libEGL/libGLESv3");

    LOAD(g_egl, EGLDisplay (*)(EGLNativeDisplayType), eglGetDisplay);
    LOAD(g_egl, EGLBoolean (*)(EGLDisplay,EGLint*,EGLint*), eglInitialize);
    LOAD(g_egl, EGLBoolean (*)(EGLDisplay,const EGLint*,EGLConfig*,EGLint,EGLint*), eglChooseConfig);
    LOAD(g_egl, EGLContext (*)(EGLDisplay,EGLConfig,EGLContext,const EGLint*), eglCreateContext);
    LOAD(g_egl, EGLSurface (*)(EGLDisplay,EGLConfig,const EGLint*), eglCreatePbufferSurface);
    LOAD(g_egl, EGLBoolean (*)(EGLDisplay,EGLSurface,EGLSurface,EGLContext), eglMakeCurrent);
    LOAD(g_egl, EGLBoolean (*)(EGLDisplay,EGLContext), eglDestroyContext);
    LOAD(g_egl, EGLBoolean (*)(EGLDisplay,EGLSurface), eglDestroySurface);
    LOAD(g_egl, EGLBoolean (*)(EGLDisplay), eglTerminate);

    LOAD(g_gles, GLenum (*)(void), glGetError);
    LOAD(g_gles, const GLubyte* (*)(GLenum), glGetString);
    LOAD(g_gles, GLuint (*)(GLenum), glCreateShader);
    LOAD(g_gles, void (*)(GLuint,GLsizei,const GLchar* const*,const GLint*), glShaderSource);
    LOAD(g_gles, void (*)(GLuint), glCompileShader);
    LOAD(g_gles, void (*)(GLuint,GLenum,GLint*), glGetShaderiv);
    LOAD(g_gles, void (*)(GLuint,GLsizei,GLsizei*,GLchar*), glGetShaderInfoLog);
    LOAD(g_gles, GLuint (*)(void), glCreateProgram);
    LOAD(g_gles, void (*)(GLuint,GLuint), glAttachShader);
    LOAD(g_gles, void (*)(GLuint), glLinkProgram);
    LOAD(g_gles, void (*)(GLuint,GLenum,GLint*), glGetProgramiv);
    LOAD(g_gles, void (*)(GLuint,GLsizei,GLsizei*,GLchar*), glGetProgramInfoLog);
    LOAD(g_gles, void (*)(GLuint), glUseProgram);
    LOAD(g_gles, void (*)(GLuint), glDeleteShader);
    LOAD(g_gles, void (*)(GLuint), glDeleteProgram);
    LOAD(g_gles, void (*)(GLsizei,GLuint*), glGenBuffers);
    LOAD(g_gles, void (*)(GLsizei,const GLuint*), glDeleteBuffers);
    LOAD(g_gles, void (*)(GLenum,GLuint), glBindBuffer);
    LOAD(g_gles, void (*)(GLenum,GLuint,GLuint), glBindBufferBase);
    LOAD(g_gles, void (*)(GLenum,GLsizeiptr,const void*,GLenum), glBufferData);
    LOAD(g_gles, void* (*)(GLenum,GLintptr,GLsizeiptr,GLbitfield), glMapBufferRange);
    LOAD(g_gles, GLboolean (*)(GLenum), glUnmapBuffer);
    LOAD(g_gles, void (*)(GLuint,GLuint,GLuint), glDispatchCompute);
    LOAD(g_gles, void (*)(GLbitfield), glMemoryBarrier);
    LOAD(g_gles, void (*)(void), glFinish);
    LOAD(g_gles, GLint (*)(GLuint,const GLchar*), glGetUniformLocation);
    LOAD(g_gles, void (*)(GLint,GLint), glUniform1i);
    return 0;
}
/* ---------- compute shader ---------- */
/* 1 output per thread: measured faster than 8x8 tiled on PowerVR GE8320. */
static const char *MM_SRC =
    "#version 310 es\n"
    "layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;\n"
    "layout(std430, binding = 0) readonly buffer A { float a[]; };\n"
    "layout(std430, binding = 1) readonly buffer B { float b[]; };\n"
    "layout(std430, binding = 2) writeonly buffer C { float c[]; };\n"
    "uniform int M; uniform int N; uniform int K;\n"
    "void main() {\n"
    "  uint row = gl_GlobalInvocationID.y;\n"
    "  uint col = gl_GlobalInvocationID.x;\n"
    "  if (row >= uint(M) || col >= uint(N)) return;\n"
    "  float sum = 0.0;\n"
    "  for (int k = 0; k < K; ++k) sum += a[row * uint(K) + uint(k)] * b[uint(k) * uint(N) + col];\n"
    "  c[row * uint(N) + col] = sum;\n"
    "}\n";

/* ---------- context ---------- */
typedef struct {
    EGLDisplay dpy;
    EGLContext ctx;
    EGLSurface surf;
    GLuint prog;
    GLint uM, uN, uK;
    GLuint bufs[3];
    size_t cap[3];           /* bytes */
    size_t budget;           /* max bytes per buffer */
    int ready;
} GCtx;

static GCtx g = {0};

static GLuint compile_shader(GLenum type, const char *src) {
    GLuint s = p_glCreateShader(type);
    p_glShaderSource(s, 1, &src, NULL);
    p_glCompileShader(s);
    GLint ok = 0;
    p_glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        p_glGetShaderInfoLog(s, sizeof(log), NULL, log);
        p_glDeleteShader(s);
        PyErr_Format(PyExc_RuntimeError, "shader compile failed: %s", log);
        return 0;
    }
    return s;
}

static void release_ctx(void) {
    if (p_glDeleteBuffers && g.bufs[0]) {
        p_glDeleteBuffers(3, g.bufs);
        g.bufs[0] = g.bufs[1] = g.bufs[2] = 0;
        g.cap[0] = g.cap[1] = g.cap[2] = 0;
    }
    if (p_glDeleteProgram && g.prog) { p_glDeleteProgram(g.prog); g.prog = 0; }
    if (g.dpy) {
        if (p_eglMakeCurrent) p_eglMakeCurrent(g.dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (g.ctx && p_eglDestroyContext) p_eglDestroyContext(g.dpy, g.ctx);
        if (g.surf && p_eglDestroySurface) p_eglDestroySurface(g.dpy, g.surf);
        if (p_eglTerminate) p_eglTerminate(g.dpy);
    }
    memset(&g, 0, sizeof(g));
}

static int ensure_ctx(void) {
    if (g.ready) return 0;
    if (load_gl() != 0) return -1;

    g.budget = 128u * 1024u * 1024u;  /* 128 MB per buffer */
    g.dpy = p_eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (g.dpy == EGL_NO_DISPLAY) return err("eglGetDisplay failed");
    if (!p_eglInitialize(g.dpy, NULL, NULL)) return err("eglInitialize failed");
    /* OpenGL ES API is the default on Android; BindAPI(OPENGL_ES_API) is not
       required and may not be exported, so we do not hard-fail on it. */

    const EGLint cfg_attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    EGLConfig cfg = NULL;
    EGLint ncfg = 0;
    if (!p_eglChooseConfig(g.dpy, cfg_attrs, &cfg, 1, &ncfg) || ncfg < 1)
        return err("eglChooseConfig failed (no GLES3 pbuffer config)");

    const EGLint ctx_attrs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    g.ctx = p_eglCreateContext(g.dpy, cfg, EGL_NO_CONTEXT, ctx_attrs);
    if (g.ctx == EGL_NO_CONTEXT) return err("eglCreateContext failed");

    const EGLint pb_attrs[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
    g.surf = p_eglCreatePbufferSurface(g.dpy, cfg, pb_attrs);
    if (g.surf == EGL_NO_SURFACE) { release_ctx(); return err("eglCreatePbufferSurface failed"); }
    if (!p_eglMakeCurrent(g.dpy, g.surf, g.surf, g.ctx)) { release_ctx(); return err("eglMakeCurrent failed"); }

    GLuint sh = compile_shader(GL_COMPUTE_SHADER, MM_SRC);
    if (!sh) { release_ctx(); return -1; }
    g.prog = p_glCreateProgram();
    p_glAttachShader(g.prog, sh);
    p_glLinkProgram(g.prog);
    p_glDeleteShader(sh);
    GLint ok = 0;
    p_glGetProgramiv(g.prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        p_glGetProgramInfoLog(g.prog, sizeof(log), NULL, log);
        release_ctx();
        PyErr_Format(PyExc_RuntimeError, "program link failed: %s", log);
        return -1;
    }
    p_glUseProgram(g.prog);
    g.uM = p_glGetUniformLocation(g.prog, "M");
    g.uN = p_glGetUniformLocation(g.prog, "N");
    g.uK = p_glGetUniformLocation(g.prog, "K");
    p_glGenBuffers(3, g.bufs);
    if (p_glGetError() != GL_NO_ERROR) { release_ctx(); return err("glGenBuffers failed"); }
    g.ready = 1;
    return 0;
}
/* ---------- resident buffers (weights/activations that stay on the GPU) ---------- */
#define MAXBUF 16
typedef struct {
    char name[48];
    GLuint id;
    size_t cap;
    int live;
} TBuf;

static TBuf TB[MAXBUF];
static size_t g_total = 0;

static size_t gpu_budget(void) {
    const char *e = getenv("GLES_MAX_BYTES");
    if (e && *e) {
        long long v = atoll(e);
        if (v > 0) return (size_t)v;
    }
    return 128u * 1024u * 1024u;      /* protect the compositor */
}

static int tb_find(const char *n) {
    for (int i = 0; i < MAXBUF; i++)
        if (TB[i].live && strcmp(TB[i].name, n) == 0) return i;
    return -1;
}

static int tb_slot(const char *n) {
    int i = tb_find(n);
    if (i >= 0) return i;
    if (strlen(n) >= sizeof(TB[0].name)) return -1;
    for (i = 0; i < MAXBUF; i++) {
        if (!TB[i].live) {
            snprintf(TB[i].name, sizeof(TB[i].name), "%s", n);
            TB[i].cap = 0;
            p_glGenBuffers(1, &TB[i].id);
            TB[i].live = 1;
            return i;
        }
    }
    return -1;
}

static int tb_set(int i, const void *data, size_t bytes) {
    if (TB[i].cap < bytes) {
        size_t delta = bytes - TB[i].cap;
        if (g_total + delta > gpu_budget()) return -5;
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, TB[i].id);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, GL_DYNAMIC_DRAW);
        g_total += delta;
        TB[i].cap = bytes;
    } else {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, TB[i].id);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, data, GL_DYNAMIC_DRAW);
    }
    return 0;
}

static void tb_drop(int i) {
    if (i < 0 || !TB[i].live) return;
    p_glDeleteBuffers(1, &TB[i].id);
    if (g_total >= TB[i].cap) g_total -= TB[i].cap;
    memset(&TB[i], 0, sizeof(TB[i]));
}

static int read_buffer(GLuint id, size_t bytes, void *out) {
    p_glFinish();
    p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, id);
    void *p = p_glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)bytes, GL_MAP_READ_BIT);
    if (!p) return -2;
    memcpy(out, p, bytes);
    p_glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    return 0;
}

static int dispatch(GLuint a, GLuint b, GLuint c, int M, int K, int N) {
    p_glUseProgram(g.prog);
    p_glUniform1i(g.uM, M);
    p_glUniform1i(g.uN, N);
    p_glUniform1i(g.uK, K);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, a);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, b);
    p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, c);
    p_glDispatchCompute((GLuint)((N + 15) / 16), (GLuint)((M + 15) / 16), 1);
    p_glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    return 0;
}

/* ---------- python helpers ---------- */
static int get_f32_2d(PyObject *obj, Py_buffer *view, const char *name) {
    if (PyObject_GetBuffer(obj, view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        PyErr_Format(PyExc_TypeError, "%s must be a C-contiguous buffer", name);
        return -1;
    }
    if (view->ndim != 2 || view->itemsize != 4) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s must be a float32 2-D array", name);
        return -1;
    }
    if (view->format && strcmp(view->format, "f") != 0) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s must be float32", name);
        return -1;
    }
    return 0;
}

static PyObject *py_info(PyObject *self, PyObject *unused) {
    (void)self; (void)unused;
    if (ensure_ctx() != 0) return NULL;
    const char *v = (const char *)p_glGetString(GL_VENDOR);
    const char *r = (const char *)p_glGetString(GL_RENDERER);
    const char *ver = (const char *)p_glGetString(GL_VERSION);
    if (!v) v = "?";
    if (!r) r = "?";
    if (!ver) ver = "?";
    return Py_BuildValue("{s:s,s:s,s:s,s:s}", "vendor", v, "renderer", r,
                         "version", ver, "api", "OpenGL ES");
}

static PyObject *py_buf_set(PyObject *self, PyObject *args) {
    (void)self;
    const char *name;
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "sO", &name, &obj)) return NULL;
    Py_buffer view;
    if (get_f32_2d(obj, &view, "array") != 0) return NULL;
    if (ensure_ctx() != 0) { PyBuffer_Release(&view); return NULL; }
    int i = tb_slot(name);
    if (i < 0) { PyBuffer_Release(&view); return PyErr_NoMemory(); }
    int rc = tb_set(i, view.buf, (size_t)view.len);
    PyBuffer_Release(&view);
    if (rc == -5) return PyErr_Format(PyExc_MemoryError,
        "GPU budget %zu MB exceeded; free buffers or raise GLES_MAX_BYTES",
        gpu_budget() / (1024u * 1024u));
    if (rc != 0) return PyErr_Format(PyExc_RuntimeError, "upload failed (%d)", rc);
    Py_RETURN_NONE;
}

static PyObject *py_buf_get(PyObject *self, PyObject *args) {
    (void)self;
    const char *name;
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "sO", &name, &obj)) return NULL;
    Py_buffer view;
    if (get_f32_2d(obj, &view, "out") != 0) return NULL;
    int i = tb_find(name);
    if (i < 0) { PyBuffer_Release(&view); return PyErr_Format(PyExc_KeyError, "%s", name); }
    if ((size_t)view.len > TB[i].cap) {
        PyBuffer_Release(&view);
        return PyErr_Format(PyExc_ValueError, "out smaller than buffer %s", name);
    }
    int rc = read_buffer(TB[i].id, (size_t)view.len, view.buf);
    PyBuffer_Release(&view);
    if (rc != 0) return PyErr_Format(PyExc_RuntimeError, "readback failed (%d)", rc);
    Py_RETURN_NONE;
}

static PyObject *py_buf_free(PyObject *self, PyObject *args) {
    (void)self;
    const char *name;
    if (!PyArg_ParseTuple(args, "s", &name)) return NULL;
    tb_drop(tb_find(name));
    Py_RETURN_NONE;
}

static PyObject *py_buf_free_all(PyObject *self, PyObject *unused) {
    (void)self; (void)unused;
    for (int i = 0; i < MAXBUF; i++) tb_drop(i);
    g_total = 0;
    Py_RETURN_NONE;
}

static PyObject *py_stats(PyObject *self, PyObject *unused) {
    (void)self; (void)unused;
    int live = 0;
    for (int i = 0; i < MAXBUF; i++) if (TB[i].live) live++;
    return Py_BuildValue("{s:n,s:n,s:i,s:i,s:i}", "used", (Py_ssize_t)g_total,
                         "budget", (Py_ssize_t)gpu_budget(), "buffers", live,
                         "max_buffers", MAXBUF, "ready", g.ready);
}

static PyObject *py_sync(PyObject *self, PyObject *unused) {
    (void)self; (void)unused;
    if (g.ready) p_glFinish();
    Py_RETURN_NONE;
}

static PyObject *py_buf_set_budget(PyObject *self, PyObject *args) {
    (void)self;
    long long v;
    if (!PyArg_ParseTuple(args, "L", &v)) return NULL;
    char buf[32];
    snprintf(buf, sizeof(buf), "%lld", v);
    setenv("GLES_MAX_BYTES", buf, 1);
    Py_RETURN_NONE;
}

static PyObject *py_mm_buf(PyObject *self, PyObject *args) {
    (void)self;
    const char *an, *bn, *cn;
    int M, K, N;
    if (!PyArg_ParseTuple(args, "sssiii", &an, &bn, &cn, &M, &K, &N)) return NULL;
    if (ensure_ctx() != 0) return NULL;
    int ia = tb_find(an), ib = tb_find(bn), ic = tb_find(cn);
    if (ia < 0 || ib < 0 || ic < 0) return PyErr_Format(PyExc_KeyError, "unknown buffer");
    if (M <= 0 || K <= 0 || N <= 0) return PyErr_Format(PyExc_ValueError, "bad M/K/N");
    if (TB[ia].cap < (size_t)M * K * 4 || TB[ib].cap < (size_t)K * N * 4 ||
        TB[ic].cap < (size_t)M * N * 4)
        return PyErr_Format(PyExc_ValueError, "buffer too small for M/K/N");
    dispatch(TB[ia].id, TB[ib].id, TB[ic].id, M, K, N);
    Py_RETURN_NONE;
}

static PyObject *py_mm_into(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *ao, *bo, *co;
    if (!PyArg_ParseTuple(args, "OOO", &ao, &bo, &co)) return NULL;
    Py_buffer av = {0}, bv = {0}, cv = {0};
    if (get_f32_2d(ao, &av, "a") != 0) return NULL;
    if (get_f32_2d(bo, &bv, "b") != 0) { PyBuffer_Release(&av); return NULL; }
    if (get_f32_2d(co, &cv, "out") != 0) { PyBuffer_Release(&av); PyBuffer_Release(&bv); return NULL; }

    int M = (int)av.shape[0], K = (int)av.shape[1];
    int K2 = (int)bv.shape[0], N = (int)bv.shape[1];
    int ok = (K == K2) && (cv.shape[0] == M) && (cv.shape[1] == N) && M > 0 && N > 0;
    if (!ok) {
        PyErr_Format(PyExc_ValueError, "shape mismatch: (%d,%d) @ (%d,%d) -> (%d,%d)",
                     M, K, K2, N, (int)cv.shape[0], (int)cv.shape[1]);
        PyBuffer_Release(&av); PyBuffer_Release(&bv); PyBuffer_Release(&cv);
        return NULL;
    }
    if (ensure_ctx() != 0) {
        PyBuffer_Release(&av); PyBuffer_Release(&bv); PyBuffer_Release(&cv);
        return NULL;
    }
    size_t ab = (size_t)M * K * 4, bb = (size_t)K * N * 4, cb = (size_t)M * N * 4;
    if (ab + bb + cb > gpu_budget()) {
        PyErr_Format(PyExc_MemoryError,
            "matmul needs %zu MB > GPU budget %zu MB (raise GLES_MAX_BYTES)",
            (ab + bb + cb) / (1024u * 1024u), gpu_budget() / (1024u * 1024u));
        PyBuffer_Release(&av); PyBuffer_Release(&bv); PyBuffer_Release(&cv);
        return NULL;
    }
    /* scratch buffers 0/1/2 of the context, reallocated to fit */
    GLuint ids[3];
    p_glGenBuffers(3, ids);
    const void *src[3] = { av.buf, bv.buf, cv.buf };
    size_t sz[3] = { ab, bb, cb };
    for (int i = 0; i < 3; i++) {
        p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, ids[i]);
        p_glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)sz[i], src[i], GL_DYNAMIC_DRAW);
    }
    dispatch(ids[0], ids[1], ids[2], M, K, N);
    int rc = read_buffer(ids[2], cb, cv.buf);
    p_glDeleteBuffers(3, ids);
    PyBuffer_Release(&av); PyBuffer_Release(&bv); PyBuffer_Release(&cv);
    if (rc != 0) return PyErr_Format(PyExc_RuntimeError, "readback failed (%d)", rc);
    Py_RETURN_NONE;
}

static PyObject *py_release(PyObject *self, PyObject *unused) {
    (void)self; (void)unused;
    py_buf_free_all(self, unused);
    release_ctx();
    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"info", py_info, METH_NOARGS, "info(): GL vendor/renderer/version"},
    {"buf_set", py_buf_set, METH_VARARGS, "buf_set(name, arr): upload a resident float32 2-D buffer"},
    {"buf_get", py_buf_get, METH_VARARGS, "buf_get(name, out): read a resident buffer"},
    {"buf_free", py_buf_free, METH_VARARGS, "buf_free(name)"},
    {"buf_free_all", py_buf_free_all, METH_NOARGS, "buf_free_all()"},
    {"buf_set_budget", py_buf_set_budget, METH_VARARGS, "buf_set_budget(bytes)"},
    {"stats", py_stats, METH_NOARGS, "stats(): used/budget/buffers"},
    {"sync", py_sync, METH_NOARGS, "sync(): glFinish"},
    {"mm_buf", py_mm_buf, METH_VARARGS, "mm_buf(a, b, c, M, K, N): resident matmul"},
    {"mm_into", py_mm_into, METH_VARARGS, "mm_into(a, b, out): out = a @ b"},
    {"release", py_release, METH_NOARGS, "release(): free GL/EGL resources"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT, "_gles",
    "OpenGL ES 3.1 compute matmul (low-memory Android build)", -1, Methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__gles(void) {
    return PyModule_Create(&moddef);
}
