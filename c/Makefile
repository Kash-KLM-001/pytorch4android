# Native build for the Android GLES compute module.
#
# Targets:
#   make host     -> _gles.so, for the machine you are on (Linux/macOS)
#   make android  -> _gles.cpython-314-aarch64-linux-android.so via the NDK
#
# Android needs libpython3.14.so at link time (the Android linker does not
# resolve CPython symbols from the host process, unlike Linux). Get it from
# the Termux `python` package; ci/fetch_termux_python.sh does that for you.
#
#   ANDROID_NDK_HOME=/path/to/ndk make android PY_PREFIX=/path/to/termux-python
#
# The extension only uses the stable CPython C API (PyModule_Create,
# PyArg_ParseTuple, Py_buffer, Py_BuildValue), so one source file serves both.

CC      ?= cc
PY      ?= python3
PYINC   := $(shell $(PY)-config --includes)
CFLAGS  ?= -O3 -Wall -Wextra -fPIC
LDLIBS  := -ldl

NDK        ?= $(ANDROID_NDK_HOME)
API        ?= 24
TARGET     ?= aarch64-linux-android$(API)
NDK_CC     := $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/$(TARGET)-clang
PY_PREFIX  ?= ci/termux-python
PY_VERSION ?= 3.14
ANDROID_SO := _gles.cpython-314-aarch64-linux-android.so

.PHONY: all host android clean check
all: host

host: _gles.so

_gles.so: glesmm.c
	$(CC) $(CFLAGS) -shared -o $@ $< $(PYINC) $(LDLIBS)

android: $(ANDROID_SO)

$(ANDROID_SO): glesmm.c
	@test -x "$(NDK_CC)" || { echo "NDK clang not found: $(NDK_CC)"; echo "set ANDROID_NDK_HOME"; exit 1; }
	@test -d "$(PY_PREFIX)/include/python$(PY_VERSION)" || { echo "missing python headers under $(PY_PREFIX)"; exit 1; }
	$(NDK_CC) $(CFLAGS) -shared -o $@ $< \
		-I$(PY_PREFIX)/include/python$(PY_VERSION) \
		-L$(PY_PREFIX)/lib -lpython$(PY_VERSION) \
		-Wl,-rpath-link,$(PY_PREFIX)/lib $(LDLIBS)

check: host
	$(PY) -c "import importlib.util as u; s=u.spec_from_file_location('_gles','./_gles.so'); m=u.module_from_spec(s); s.loader.exec_module(m); print(sorted(n for n in dir(m) if not n.startswith('_')))"

clean:
	rm -f _gles.so $(ANDROID_SO)
