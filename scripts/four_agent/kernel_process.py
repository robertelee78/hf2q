"""The kernel's identity of a process: it stays unique when a process number is used again."""
from __future__ import annotations

import errno
from pathlib import Path
import sys

_BSD_PROCESS_INFO = None


class Refusal(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Refusal(message)


def kernel_process(pid: int) -> dict | None:
    """Use kernel lifetime identity, not second-resolution ps dates, for signals."""
    if sys.platform.startswith("linux"):
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        except (FileNotFoundError, ProcessLookupError):
            return None
        return {"ppid": int(fields[1]), "pgid": int(fields[2]), "birth": "linux-ticks:" + fields[19]}
    if sys.platform == "darwin":
        global _BSD_PROCESS_INFO
        if _BSD_PROCESS_INFO is None:
            import ctypes

            class ShortInfo(ctypes.Structure):
                _fields_ = [("pid", ctypes.c_uint32), ("ppid", ctypes.c_uint32),
                            ("pgid", ctypes.c_uint32), ("status", ctypes.c_uint32),
                            ("comm", ctypes.c_char * 16), ("credentials", ctypes.c_uint32 * 8)]

            class UniqueInfo(ctypes.Structure):
                _fields_ = [("uuid", ctypes.c_uint8 * 16), ("uniqueid", ctypes.c_uint64),
                            ("parent_uniqueid", ctypes.c_uint64), ("versions", ctypes.c_int32 * 2),
                            ("reserved", ctypes.c_uint64 * 2)]

            proc_info = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pidinfo
            proc_info.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
            proc_info.restype = ctypes.c_int
            _BSD_PROCESS_INFO = ctypes, ShortInfo, UniqueInfo, proc_info
        ctypes, short_type, unique_type, proc_info = _BSD_PROCESS_INFO

        def inspect(flavor, info):
            ctypes.set_errno(0)
            if proc_info(pid, flavor, 0, ctypes.byref(info), ctypes.sizeof(info)) == ctypes.sizeof(info):
                return True
            error = ctypes.get_errno()
            if error in (errno.ESRCH, errno.ENOENT):
                return False
            raise OSError(error or errno.EIO, f"cannot inspect kernel identity for process {pid}")

        # Unlike full BSD info, these XNU flavors do not require matching the
        # effective UID: our own setuid /bin/ps inspector must remain observable.
        # The lifetime unique ID is not a date or executable UUID. Bracket the
        # lineage read so PID recycling cannot join two different processes.
        unique, info = unique_type(), short_type()
        if not inspect(17, unique):  # PROC_PIDUNIQIDENTIFIERINFO, 56-byte API
            return None
        birth = unique.uniqueid
        if not inspect(13, info) or not inspect(17, unique):  # PROC_PIDT_SHORTBSDINFO
            return None
        require(info.pid == pid and unique.uniqueid == birth,
                f"process identity changed during inspection: {pid}")
        return {"ppid": int(info.ppid), "pgid": int(info.pgid),
                "birth": f"darwin-unique:{birth}"}
    raise Refusal("owned process supervision requires macOS or Linux kernel identity")
