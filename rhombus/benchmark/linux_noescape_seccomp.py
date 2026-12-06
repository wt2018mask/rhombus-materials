"""Fail-closed Linux seccomp guards for a trusted owner-operated MACE pilot.

Job guard: prevent changing session/process-group or creating namespaces;
            model worker subprocesses (in the same group) remain permitted.
Worker guard: adds a prohibition on creating *processes*, while allowing
              CLONE_THREAD for PyTorch/BLAS CPU threads.

These are OS-level restrictions (inherited by descendants, cannot be undone),
NOT operator authentication, not a memory cgroup, and not sandboxing of
arbitrary malicious Python. Target Linux x86_64 only. Nothing changes on import.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
import platform

_PR_SET_NO_NEW_PRIVS = 38
_SCMP_ACT_ALLOW = 0x7FFF0000
_SCMP_ACT_ERRNO = 0x00050000
_SCMP_CMP_MASKED_EQ = 7
_SCMP_FLTATR_CTL_TSYNC = 4
_CLONE_THREAD = 0x00010000
_CLONE_NAMESPACE_FLAGS = (
    0x00020000,  # CLONE_NEWNS
    0x02000000,  # CLONE_NEWCGROUP
    0x04000000,  # CLONE_NEWUTS
    0x08000000,  # CLONE_NEWIPC
    0x10000000,  # CLONE_NEWUSER
    0x20000000,  # CLONE_NEWPID
    0x40000000,  # CLONE_NEWNET
)


class IsolationUnavailable(RuntimeError):
    pass


class _ArgCmp(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


def _errno_rule(number: int) -> int:
    return _SCMP_ACT_ERRNO | number


def apply_process_isolation(role: str) -> None:
    """Must be invoked in the isolated job/worker BEFORE model import/work.

    No fallback to unenforced mode; may raise IsolationUnavailable.
    Do not call from the supervisor or test host process.
    """
    if role not in ("job", "worker"):
        raise IsolationUnavailable("UNKNOWN_ISOLATION_ROLE")
    if os.name != "posix" or platform.system() != "Linux" or platform.machine() != "x86_64":
        raise IsolationUnavailable("UNSUPPORTED_PLATFORM")
    if not os.path.isfile("/proc/self/status"):
        raise IsolationUnavailable("PROC_STATUS_REQUIRED")
    # TSYNC applies rules to already-running threads; fail closed if denied.
    lib_path = ctypes.util.find_library("seccomp")
    if not lib_path:
        raise IsolationUnavailable("LIBSECCOMP_NOT_INSTALLED")
    try:
        lib = ctypes.CDLL(lib_path, use_errno=True)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        lib.seccomp_init.argtypes = [ctypes.c_uint32]
        lib.seccomp_init.restype = ctypes.c_void_p
        lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
        lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
        lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
        lib.seccomp_rule_add.restype = ctypes.c_int
        lib.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
        lib.seccomp_attr_set.restype = ctypes.c_int
        lib.seccomp_load.argtypes = [ctypes.c_void_p]
        lib.seccomp_load.restype = ctypes.c_int
        lib.seccomp_release.argtypes = [ctypes.c_void_p]
        lib.seccomp_release.restype = None
    except (AttributeError, OSError) as exc:
        raise IsolationUnavailable("LIBSECCOMP_SYMBOLS_UNAVAILABLE") from exc

    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise IsolationUnavailable("NO_NEW_PRIVS_FAILED")
    ctx = lib.seccomp_init(_SCMP_ACT_ALLOW)
    if not ctx:
        raise IsolationUnavailable("SECCOMP_INIT_FAILED")
    try:
        if lib.seccomp_attr_set(ctx, _SCMP_FLTATR_CTL_TSYNC, 1) != 0:
            raise IsolationUnavailable("SECCOMP_THREAD_SYNC_UNAVAILABLE")

        def rule(name: str, error: int, *comparisons: _ArgCmp):
            sysno = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if sysno < 0:
                raise IsolationUnavailable(f"SYSCALL_UNRESOLVED_{name}")
            code = lib.seccomp_rule_add(ctx, _errno_rule(error), sysno, len(comparisons), *comparisons)
            if code != 0:
                raise IsolationUnavailable(f"SECCOMP_RULE_FAILED_{name}_{code}")

        # The job must spawn workers, but no descendant can escape its session.
        # Also prevent new PID/user namespace tricks; not required for normal ASE.
        for name in ("setsid", "setpgid", "unshare", "setns"):
            rule(name, errno.EPERM)
        # Kernel cannot inspect clone3 user-space flags in seccomp. ENOSYS
        # induces glibc fallback to clone(2), where flags can be inspected.
        # Apply to JOB as well, so clone3 cannot create namespace-escaping tasks.
        rule("clone3", errno.ENOSYS)
        if role == "job":
            for namespace_bit in _CLONE_NAMESPACE_FLAGS:
                rule("clone", errno.EPERM,
                     _ArgCmp(0, _SCMP_CMP_MASKED_EQ, namespace_bit, namespace_bit))
        # The worker cannot fork processes at all. pthread CLONE_THREAD is
        # permitted, and threads inherit the same filters via TSYNC.
        if role == "worker":
            for name in ("fork", "vfork"):
                rule(name, errno.EPERM)
            rule("clone", errno.EPERM,
                 _ArgCmp(0, _SCMP_CMP_MASKED_EQ, _CLONE_THREAD, 0))

        if lib.seccomp_load(ctx) != 0:
            raise IsolationUnavailable("SECCOMP_LOAD_FAILED")
    finally:
        lib.seccomp_release(ctx)
