"""The tensor library for Python, with nothing but ctypes."""
import array
import ctypes as c
import pathlib
import sys
import threading

NAMES = {"darwin": "libfearless.dylib", "win32": "fearless.dll"}


# ANCHOR: load
def load(folder):
    """Load the library, and say what its functions take."""
    name = NAMES.get(sys.platform, "libfearless.so")
    lib = c.CDLL(str(pathlib.Path(folder) / name))
    lib.fl_version.restype = c.c_uint32
    if lib.fl_version() != 1:
        raise ImportError("this is another version of the library")
    lib.fl_error.restype = c.c_char_p
    floats = c.POINTER(c.c_float)
    lib.fl_matmul.argtypes = [floats] * 3 + [c.c_size_t] * 3
    lib.fl_model_new.argtypes = [c.c_char_p, c.c_size_t] * 2
    lib.fl_model_new.restype = c.c_void_p
    lib.fl_model_free.argtypes = [c.c_void_p]
    lib.fl_write.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t]
    lib.fl_write.restype = c.c_void_p
    lib.fl_text_free.argtypes = [c.c_void_p]
    return lib
# ANCHOR_END: load


# ANCHOR: model
class Model:
    """A language model. The memory belongs to the library."""

    def __init__(self, lib, weights, words):
        self.lib, self.handle = lib, None
        self.lock = threading.Lock()
        self.handle = lib.fl_model_new(
            weights, len(weights), words, len(words))
        if not self.handle:
            raise ValueError(lib.fl_error().decode())

    def write(self, prompt, tokens):
        if "\0" in prompt:  # C would stop reading here
            raise ValueError("a zero byte in the prompt")
        with self.lock:
            if not self.handle:
                raise ValueError("the model is closed")
            text = self.lib.fl_write(
                self.handle, prompt.encode(), tokens)
        if not text:
            raise ValueError(self.lib.fl_error().decode())
        try:
            return c.string_at(text).decode()
        finally:
            self.lib.fl_text_free(text)

    def close(self):
        with self.lock:
            self.lib.fl_model_free(self.handle)
            self.handle = None
    # ANCHOR_END: model

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ANCHOR: matmul
def view(x):
    """The address of an array, for the library"""
    return (c.c_float * len(x)).from_buffer(x)


def matmul(lib, a, b, m, k, n):
    """The product of two arrays from `array.array('f')`."""
    if len(a) != m * k or len(b) != k * n:
        raise ValueError("the sizes do not fit")
    to = array.array("f", bytes(4 * m * n))
    if not lib.fl_matmul(view(a), view(b), view(to), m, k, n):
        raise ValueError(lib.fl_error().decode())
    return to
# ANCHOR_END: matmul
