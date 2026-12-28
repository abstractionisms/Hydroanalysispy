"""Keep the app within the memory of a small server."""

import ctypes
import sys

_M_TRIM_THRESHOLD, _M_ARENA_MAX = -1, -8  # from malloc.h


def return_freed_memory() -> None:
    """
    Make Linux take back memory after large downloads.

    By default each thread keeps its own pool of freed memory. After four gages
    opened for the first time, the app held 1,700 MB; with two pools, 900 MB. Does nothing elsewhere.
    """
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(_M_ARENA_MAX, 2)
        libc.mallopt(_M_TRIM_THRESHOLD, 100_000)
    except (OSError, AttributeError):
        pass  # another C library, such as musl
