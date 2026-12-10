"""Linux fork server for the isolated BIPPA worker."""

import atexit
import builtins
from contextlib import ExitStack, nullcontext
import ctypes
import os
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import sys
from threading import Lock
from time import monotonic
import traceback
from types import FunctionType, SimpleNamespace


def _load_libraries(loaders):
    import native_library

    # These loaders use module-level caches. Reuse their build recipes in
    # private namespaces, including the native loader's build metadata.
    scope = dict(vars(native_library), BUILD_INFO={})
    source = native_library.load_native
    load_native = FunctionType(source.__code__, scope, source.__name__, source.__defaults__)
    load_native.__kwdefaults__ = source.__kwdefaults__
    private_native = SimpleNamespace(**dict(scope, load_native=load_native))

    def private_import(name, *args, **kwargs):
        if name == "native_library":
            return private_native
        return builtins.__import__(name, *args, **kwargs)

    libraries = []
    for loader, cache in loaders:
        namespace = dict(loader.__globals__, __builtins__=dict(vars(builtins), __import__=private_import))
        if "load_native" in namespace:
            namespace["load_native"] = load_native
        FunctionType(loader.__code__, namespace, loader.__name__)()
        libraries.append(namespace[cache])
    return libraries


def _preload():
    import _worker

    class NoCUDA:
        def find_spec(self, name, path=None, target=None):
            if (name.split(".", 1)[0] in {"cupy", "cupyx", "cupy_backends", "cuda"}
                    or name == "numba.cuda"):
                raise ImportError(f"GPU import during fork server setup: {name}")

    guard = NoCUDA()
    sys.meta_path.insert(0, guard)
    try:
        _worker.initialize()
        # The driver files themselves parse arguments and solve on import.
        # Import their CPU-safe dependencies, leaving both drivers to runpy.
        import _dense_upper, dup, dupb, lcot_bench, phase1_cap, solver  # noqa: F401
        import engine_cap, engine_unbounded, otfast, side_fast, simd_p1
        import bound_fixing_cpu, cpu_roots, qform
        import numpy, scipy.linalg, scipy.sparse, scipy.special  # noqa: F401
        from numba import config, types

        loaders = [
            (engine_cap._cpu_kernels, "_LC"), (engine_unbounded._cpu_kernels, "_LC"),
            (cpu_roots.build, "LIB"), (qform._lib, "_LIB"),
            (side_fast._libn, "_LIBN"), (side_fast._lib, "_LIB"),
        ]
        if simd_p1.enabled():
            import gside, simd_gside

            loaders.extend([
                (otfast.lib, "_LIB"), (simd_p1.lib, "_LIB"),
                (gside._lib, "_L"), (simd_gside.lib, "_L"),
            ])
        libraries = _load_libraries(loaders)

        if not config.DISABLE_JIT:
            # Match bound_fixing_cpu.warmup's CPU signatures. Load the
            # Numba cache entries without executing any numerical kernels.
            f = types.float64
            v, m = f[::1], f[:, ::1]
            ptr, idx, code = types.int64[::1], types.int32[::1], types.uint8[:, ::1]
            signatures = {
                "segroot": (ptr, idx, v, v, v, v, v, v, f, v, v, v, f, idx),
                "segsum": (ptr, idx, v, v, v, v, v, f, v),
                "segstat": (ptr, idx, v, v, v, v, v, f, v, v, v, v, v, v),
                "wrong_gap": (m, v, v, v, v, code, f),
                "classify": (m, v, v, f, v, v, v, v, f, f, f, code),
                "fixed_sums": (m, code, v, v, f, v, v),
                "unfix_wrong": (m, v, v, code),
                "wrong_gap_dense": (m, v, v, m, code),
                "classify_dense": (m, v, v, f, v, v, m, f, f, code),
                "fixed_sums_dense": (m, code, m, v, v),
            }
            for name, signature in signatures.items():
                getattr(bound_fixing_cpu, name).compile(signature)
        # A native dependency may start helper threads on some builds.
        if "cupy" in sys.modules or len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("BIPPA fork server requires a single CPU-only thread")
        return _worker, libraries
    finally:
        sys.meta_path.remove(guard)


def _run_child(worker, root, stdout, stderr, gate):
    code = 1
    try:
        # A rejected or unacknowledged request must leave its input directory
        # untouched, even if a child had already been forked.
        start = os.read(gate, 1)
        os.close(gate)
        if start != b"1":
            return
        os.dup2(stdout, 1)
        os.dup2(stderr, 2)
        os.close(stdout)
        os.close(stderr)
        sys.argv[:] = [worker.__file__, root]
        worker.main(Path(root))
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(code)


def _kill(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _serve(control):
    try:
        worker, _libraries = _preload()  # Keep the native handles alive across forks.
        set_parent_signal = ctypes.CDLL(None).prctl
        set_parent_signal.argtypes = (ctypes.c_int,) + (ctypes.c_ulong,) * 4
        parent = os.getpid()
    except Exception as exc:
        message = f"unavailable: {type(exc).__name__}: {exc}".encode(errors="replace")
        control.sendall(message[:4000])
        return

    jobs = {}
    signals, notify = socket.socketpair()
    with selectors.DefaultSelector() as selector, signals, notify:
        notify.setblocking(False)
        signal.set_wakeup_fd(notify.fileno(), warn_on_full_buffer=False)
        signal.signal(signal.SIGCHLD, lambda *_: None)
        selector.register(control, selectors.EVENT_READ)
        selector.register(signals, selectors.EVENT_READ)
        control.sendall(b"ready")

        def receive():
            message, fds, _, _ = socket.recv_fds(control, 65536, 4, socket.MSG_CMSG_CLOEXEC)
            try:
                if not message:
                    return False
                if message == b"debug":
                    with socket.socket(fileno=fds.pop(0)) as channel:
                        try:
                            channel.sendall(f"{parent} {int('cupy' in sys.modules)}".encode())
                        except OSError:
                            pass
                    return True

                channel = socket.socket(fileno=fds.pop(0))
                try:
                    pid = os.fork()
                except OSError:
                    channel.close()
                    return True
                if pid == 0:
                    try:
                        # PR_SET_PDEATHSIG also covers an external SIGKILL.
                        if set_parent_signal(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
                            os._exit(1)
                        signal.set_wakeup_fd(-1)
                        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
                        selector.close()
                        control.close()
                        signals.close()
                        notify.close()
                        for previous in jobs.values():
                            previous.close()
                        channel.close()
                        _run_child(worker, os.fsdecode(message), *fds)
                    finally:
                        os._exit(1)
                jobs[pid] = channel
                selector.register(channel, selectors.EVENT_READ, pid)
                try:
                    channel.sendall(b"accepted")
                except OSError:
                    _kill(pid)
                return True
            finally:
                for fd in fds:
                    os.close(fd)

        def reap():
            signals.recv(65536)
            while jobs:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if pid == 0:
                    break
                channel = jobs.pop(pid)
                if channel.fileno() in selector.get_map():
                    selector.unregister(channel)
                with channel:
                    try:
                        channel.sendall(str(os.waitstatus_to_exitcode(status)).encode())
                    except OSError:
                        pass  # The client may have gone away.

        try:
            while True:
                for key, _ in selector.select():
                    if key.fileobj is control:
                        if not receive():
                            return
                    elif key.fileobj is signals:
                        reap()
                    elif jobs.get(key.data) is key.fileobj:
                        # A cancellation or a disconnected client owns only
                        # this child. Keep its channel open until waitpid.
                        selector.unregister(key.fileobj)
                        _kill(key.data)
        finally:
            signal.set_wakeup_fd(-1)
            for pid in jobs:
                _kill(pid)
            for pid, channel in jobs.items():
                os.waitpid(pid, 0)
                channel.close()


class _Job:
    """The subset of Popen used by the log and timeout loop in api.py."""

    def __init__(self, server, channel, stderr):
        self.server = server
        self.channel = channel
        self.stderr = stderr
        self.returncode = None
        self.cancelled = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.channel.close()
        self.stderr.close()

    def poll(self):
        return self.returncode

    def kill(self):
        self.cancelled = True
        try:
            self.channel.sendall(b"kill")
        except OSError:
            pass

    def wait(self, timeout=None):
        if self.returncode is not None:
            return self.returncode
        self.channel.settimeout(5 if self.cancelled else timeout)
        try:
            reply = self.channel.recv(32)
        except socket.timeout:
            if not self.cancelled:
                raise subprocess.TimeoutExpired(self.server.args, timeout) from None
            # If the server stopped responding, its death signal still kills
            # the solver before the stderr reader is joined.
            self.server.kill()
            self.server.wait()
            reply = b""
        except ConnectionError:
            reply = b""
        if not reply and not self.cancelled:
            # An accepted job may already have emitted live logs.
            # Surface its failure and let the next call replace the server.
            self.returncode = -signal.SIGKILL
            raise RuntimeError("BIPPA fork server lost the worker during the solve")
        self.returncode = int(reply) if reply else -signal.SIGKILL
        return self.returncode


class _Session:
    def __init__(self):
        self.lock = Lock()
        self.server = None
        self.control = None
        self.environment = None
        self.disabled = False
        self.failure = None

    def _start(self, deadline, environment):
        self.control, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
        with peer:
            command = [sys.executable, __file__, str(peer.fileno())]
            self.server = subprocess.Popen(
                command, pass_fds=(peer.fileno(),), stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True,
            )
        self.control.settimeout(max(0, deadline - monotonic()))
        ready = self.control.recv(4096)
        if not ready:
            raise ConnectionError("BIPPA fork server exited during setup")
        if ready != b"ready":
            self.failure = ready.decode(errors="replace")
            return False
        self.environment = environment
        return True

    def close(self):
        if self.control is not None:
            self.control.close()
            self.control = None
        if self.server is not None:
            try:
                self.server.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()
            self.server = None

    def _submit(self, root, stdout, deadline):
        channel, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
        stderr = None
        try:
            with ExitStack() as resources:
                resources.enter_context(peer)
                gate_read, gate_write = os.pipe()
                resources.callback(os.close, gate_read)
                resources.callback(os.close, gate_write)
                error_read, error_write = os.pipe()
                resources.callback(os.close, error_write)
                stderr = os.fdopen(error_read, "r", errors="replace")
                socket.send_fds(self.control, [os.fsencode(root)],
                                [peer.fileno(), stdout, error_write, gate_read])
                # Release the peer so a dropped request reports EOF.
                peer.close()
                channel.settimeout(max(0, deadline - monotonic()))
                if channel.recv(32) != b"accepted":
                    raise ConnectionError("BIPPA fork server exited before accepting the job")
                os.write(gate_write, b"1")
            return _Job(self.server, channel, stderr)
        except BaseException:
            channel.close()
            if stderr is not None:
                stderr.close()
            raise

    def start_job(self, root, stdout, timeout):
        deadline = monotonic() + timeout
        with self.lock:
            if self.disabled:
                return None
            # Imports may read the environment or working directory.
            # Use the fresh path after either changes, including a CUDA mask.
            environment = (os.getcwd(), dict(os.environ))
            if self.server is not None and self.environment != environment:
                return None
            capture = open(os.devnull, "wb") if stdout == subprocess.DEVNULL else nullcontext(stdout)
            with capture as output:
                for _ in range(2):
                    try:
                        if self.server is None and not self._start(deadline, environment):
                            self.close()
                            break
                        self.control.settimeout(max(0, deadline - monotonic()))
                        return self._submit(root, output.fileno(), deadline)
                    except OSError as exc:
                        self.failure = str(exc)
                        self.close()
            self.disabled = True
            return None

    def debug_state(self):
        with self.lock:
            if self.server is None or self.server.poll() is not None:
                return None
            channel, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
            with channel, peer:
                channel.settimeout(5)
                socket.send_fds(self.control, [b"debug"], [peer.fileno()])
                peer.close()
                pid, cupy = channel.recv(256).split()
                return {"pid": int(pid), "cupy_imported": cupy == b"1"}


def start_job(root, stdout, timeout):
    return _session.start_job(root, stdout, timeout)


def _debug_state():
    return _session.debug_state()


def _after_fork():
    # The application may fork independently of the worker server.
    global _session
    if _session.control is not None:
        _session.control.close()
    _session = _Session()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as _control:
        _serve(_control)
else:
    _session = _Session()
    atexit.register(lambda: _session.close())
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork)
