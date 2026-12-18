"""Darwin-only outer ownership, independent of canonical Q5 memory sampling.

Rows and receipts use lifetime_id/parent_lifetime_id, never ps start dates.
The existing orchestrator is the sole ctypes definition of the two XNU ABIs.
"""
import ctypes
import errno
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

SCHEMA = 'hf2q.private.native-owned-lifetime.v1'
MAX_PROCESS_SLOTS = 1_048_576
MAX_COHERENT_PROCESS_ATTEMPTS = 4
MAX_COHERENT_OWNER_ATTEMPTS = 4

# SDK mach/message.h:506-508,522-524: audit_token_t is eight uint32s,
# initialized to INVALID_AUDIT_TOKEN_VALUE, not fabricated audit credentials.
class AuditToken(ctypes.Structure):
    _fields_ = [('val', ctypes.c_uint32 * 8)]


class OwnershipError(RuntimeError):
    pass


class RefreshRequired(OwnershipError):
    """Same recorded lifetime, but the old observation cannot authorize a signal."""
    def __init__(self, message, before, after):
        super().__init__(message)
        self.before = before
        self.after = after


def require(condition, message):
    if not condition:
        raise OwnershipError(message)


class NativeTable:
    def __init__(self, identity_source):
        require(sys.platform == 'darwin', 'native outer requires Darwin')
        self.identity_source = Path(identity_source).resolve(strict=True)
        spec = importlib.util.spec_from_file_location('native_outer_shared_identity', self.identity_source)
        self.shared = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.shared)
        # Initialize and reuse the proven ABI; no duplicate ShortInfo/UniqueInfo.
        require(self.shared.kernel_process(os.getpid()) is not None, 'cannot inspect owner')
        self.ct, self.short_type, self.unique_type, self.proc_info = self.shared._BSD_PROCESS_INFO
        libproc = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
        try:
            self.signal_audittoken = libproc.proc_signal_with_audittoken
        except AttributeError as error:
            raise OwnershipError('Darwin identity-qualified signaling API unavailable') from error
        self.signal_audittoken.argtypes = [ctypes.POINTER(AuditToken), ctypes.c_int]
        self.signal_audittoken.restype = ctypes.c_int
        self.listpids = libproc.proc_listpids
        self.listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        self.listpids.restype = ctypes.c_int
        libc = ctypes.CDLL(None, use_errno=True)
        self.sysctl = libc.sysctlbyname
        self.sysctl.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                               ctypes.c_void_p, ctypes.c_size_t]
        self.sysctl.restype = ctypes.c_int
        maximum = self.maxproc()
        require(0 < maximum < MAX_PROCESS_SLOTS, 'kern.maxproc exceeds bounded enumeration capacity')
        self.capacity = maximum + 1
        self.buffer = (ctypes.c_int * self.capacity)()
        self.observations = 0
        self.exited_during_collection = []

    def maxproc(self):
        value, size = ctypes.c_int(), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        ctypes.set_errno(0)
        if self.sysctl(b'kern.maxproc', ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
            raise OSError(ctypes.get_errno(), 'cannot read kern.maxproc')
        require(size.value == ctypes.sizeof(value), 'invalid kern.maxproc size')
        return value.value

    def inspect(self, pid, flavor, info):
        ctypes.set_errno(0)
        count = self.proc_info(pid, flavor, 0, ctypes.byref(info), ctypes.sizeof(info))
        if count == ctypes.sizeof(info):
            return True
        error = ctypes.get_errno()
        if error in (errno.ESRCH, errno.ENOENT):
            return False
        raise OSError(error or errno.EIO, f'kernel identity read failed pid={pid} flavor={flavor} bytes={count}')

    def process(self, pid, expected_lifetime=None):
        # Never discard an unrecorded ancestry edge across bracket retries.
        # Only already-recorded kernel lifetime ownership permits parent rebinding.
        unique, short = self.unique_type(), self.short_type()
        lifetime, first_parent = None, None
        for _ in range(MAX_COHERENT_PROCESS_ATTEMPTS):
            if not self.inspect(pid, 17, unique):
                return None
            if lifetime is None:
                lifetime, first_parent = unique.uniqueid, unique.parent_uniqueid
            require(unique.uniqueid == lifetime and lifetime > 0,
                    f'PID recycled during collection: {pid}')
            require(expected_lifetime is None or expected_lifetime == f'darwin-unique:{lifetime}',
                    f'PID recycled against recorded lifetime: {pid}')
            require(unique.parent_uniqueid == first_parent or expected_lifetime == f'darwin-unique:{lifetime}',
                    f'unrecorded parent identity changed during collection: {pid}')
            parent = unique.parent_uniqueid
            # proc_info_private.h p_idversion occupies versions[0] in the shared ABI.
            version = int(unique.versions[0]) & 0xffffffff
            if not self.inspect(pid, 13, short):
                return None
            require(short.pid == pid, f'PID recycled during collection: {pid}')
            if not self.inspect(pid, 17, unique):
                return None
            require(unique.uniqueid == lifetime, f'PID recycled during collection: {pid}')
            require(unique.parent_uniqueid == first_parent or expected_lifetime == f'darwin-unique:{lifetime}',
                    f'unrecorded parent identity changed during collection: {pid}')
            if (int(unique.versions[0]) & 0xffffffff) != version or unique.parent_uniqueid != parent:
                continue
            return {'pid': pid, 'ppid': int(short.ppid), 'pgid': int(short.pgid),
                    'lifetime_id': f'darwin-unique:{lifetime}',
                    'pid_version': version,
                    'parent_lifetime_id': f'darwin-unique:{parent}', 'status': int(short.status),
                    'comm': bytes(short.comm).split(b'\0', 1)[0].decode('utf-8', errors='replace'),
                    'effective_uid': int(short.credentials[1]), 'real_uid': int(short.credentials[3])}
        raise OwnershipError(f'process execution did not stabilize during collection: {pid}')

    def signal_process(self, row, sig):
        """Return the kernel's conditional-signal errno; never fall back to kill.

        XNU libsyscall/wrappers/libproc/libproc.c proc_signal_with_audittoken
        returns zero or errno directly. XNU bsd/kern/proc_info.c (tag
        xnu-10002.61.3:3444-3503) consumes only token.val[5] (PID) and [7]
        (p_idversion), holds a proc reference across cansignal/psignal and
        returns ESRCH for a mismatched version. Modern XNU additionally
        reacquires the exact proc identity after MAC policy checks. Unused token
        fields remain the SDK's invalid sentinel, never asserted credentials.
        """
        pid, version = row['pid'], row['pid_version']
        require(type(pid) is int and 0 < pid <= 0x7fffffff, 'invalid audited signal PID')
        require(type(version) is int and 0 <= version <= 0xffffffff, 'invalid kernel PID version')
        token = AuditToken((ctypes.c_uint32 * 8)(*([0xffffffff] * 8)))
        token.val[5], token.val[7] = pid, version
        result = self.signal_audittoken(ctypes.byref(token), int(sig))
        require(result >= 0, 'invalid identity-qualified signal result')
        return result

    def collect(self, known=None):
        # Fixed allocation derived from the kernel limit, not guessed ps output.
        # A changed limit or a full buffer is an error, never a partial table.
        require(self.maxproc() < self.capacity, 'kern.maxproc changed beyond enumeration capacity')
        ctypes.set_errno(0)
        count = self.listpids(1, 0, self.buffer, ctypes.sizeof(self.buffer))  # PROC_ALL_PIDS
        if count <= 0:
            raise OSError(ctypes.get_errno() or errno.EIO, 'native PID enumeration failed')
        require(count % ctypes.sizeof(ctypes.c_int) == 0 and count < ctypes.sizeof(self.buffer),
                'native PID enumeration truncated or malformed')
        ids = [int(self.buffer[i]) for i in range(count // ctypes.sizeof(ctypes.c_int))]
        require(all(pid >= 0 for pid in ids), 'native enumeration returned a negative PID')
        # PID zero is the kernel pseudo-process, not a signalable userspace child.
        ids = [pid for pid in ids if pid != 0]
        require(len(ids) == len(set(ids)), 'native enumeration returned duplicate PIDs')
        rows, exited = {}, []
        for pid in ids:
            identity = None if known is None else known.get(pid)
            row = self.process(pid, expected_lifetime=None if identity is None else identity['lifetime_id'])
            if row is None:
                exited.append(pid)  # Proven ESRCH/ENOENT, not an observation-success row.
            else:
                rows[pid] = row
        self.observations += 1
        self.exited_during_collection = exited
        return rows


class OwnedTree:
    """One gated session root; ownership follows kernel parent lifetime identities.

    Groups are validated in their entirety; signals use kernel-conditional
    PID/version targeting, never kill/killpg. Mixed groups are refused.
    This is not a sandbox: as with the original polling supervisor, descendants
    must remain observable until an ancestry edge is recorded.
    """
    def __init__(self, native):
        self.native = native
        self.child = None
        self.known = {}
        self.root_pgid = None
        self.refused_pgids = set()
        self.events = []
        self.errors = []
        self.metadata_transitions = []

    def spawn(self, argv, cwd, env, stdout, stderr):
        require(self.child is None, 'owned tree is single use')
        reader, writer = os.pipe()
        try:
            self.child = subprocess.Popen(
                [sys.executable, '-E', '-s', '-B', str(Path(__file__).resolve()), '--exec-gate', str(reader), '--', *argv],
                cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True, pass_fds=(reader,))
            os.close(reader)
            reader = -1
            row = self.native.process(self.child.pid)
            require(row is not None and row['ppid'] == os.getpid() and row['pgid'] == self.child.pid,
                    'gated session root identity/parent/PGID unavailable')
            self.root_pgid = row['pgid']
            self.known[row['pid']] = row
            self.observe()
            require(os.write(writer, b'x') == 1, 'failed to release owned exec gate')
        finally:
            if reader != -1:
                os.close(reader)
            os.close(writer)
        return self.child

    def observe(self, *, sample_deadline_ns=None):
        start = len(self.metadata_transitions)
        for attempt in range(MAX_COHERENT_OWNER_ATTEMPTS + 1):
            confirm = attempt == MAX_COHERENT_OWNER_ATTEMPTS
            if confirm:
                # Concurrent tool launches can each invalidate one full census.
                # Only a sampler may confirm a burst of distinct one-time execs.
                if (sample_deadline_ns is None or time.monotonic_ns() >= sample_deadline_ns
                        or not self._distinct_execs(start)):
                    break
            try:
                result = self._observe_once()
            except RefreshRequired as error:
                self.metadata_transitions.append({
                    'reason': str(error), 'before': error.before, 'after': error.after,
                    'observed_ns': time.monotonic_ns()})
                continue
            if confirm:
                require(time.monotonic_ns() < sample_deadline_ns,
                        'owned process confirmation exceeded sample deadline')
                self.metadata_transitions[-1]['confirmed_by_fresh_census'] = True
            return result
        raise OwnershipError('owned process metadata did not stabilize during collection')

    def _distinct_execs(self, start):
        seen = set()
        for transition in self.metadata_transitions[start:]:
            before, after = transition['before'], transition['after']
            if (after is None or before['lifetime_id'] in seen
                    or before['pid_version'] == after['pid_version']
                    or any(before[key] != after[key] for key in
                           ('pid', 'lifetime_id', 'ppid', 'pgid', 'parent_lifetime_id'))):
                return False
            seen.add(before['lifetime_id'])
        return len(seen) == MAX_COHERENT_OWNER_ATTEMPTS

    def _observe_once(self):
        rows = self.native.collect(self.known)
        live = {}
        for pid, identity in self.known.items():
            row = rows.get(pid)
            if row is not None:
                require(row['lifetime_id'] == identity['lifetime_id'], f'owned PID reused: {pid}')
                live[pid] = row
        lifetimes = {r['lifetime_id']: pid for pid, r in self.known.items()}
        changed = True
        while changed:
            changed = False
            for pid, row in rows.items():
                if pid in live or row['parent_lifetime_id'] not in lifetimes:
                    continue
                # p_puniqueid survives reparenting; p_ppid names the CURRENT
                # parent. Only the recorded kernel lifetime edge is authority,
                # never a historical parent's current PID occupant.
                old = self.known.get(pid)
                require(old is None or old['lifetime_id'] == row['lifetime_id'], f'new descendant reuses owned PID: {pid}')
                self.known[pid] = row
                live[pid] = row
                lifetimes[row['lifetime_id']] = pid
                changed = True
        # Retain first-observed ancestry in known. A recorded kernel lifetime
        # remains ours across setsid, exec, or parent exit; stale metadata never
        # authorizes a signal or commits a mixed-group observation.
        for pid, row in live.items():
            current = self.native.process(pid, expected_lifetime=row['lifetime_id'])
            if current is None:
                continue
            require(current['lifetime_id'] == row['lifetime_id'], f'owned PID recycled after collection: {pid}')
            if any(current[key] != row[key] for key in
                   ('ppid', 'pgid', 'parent_lifetime_id', 'pid_version')):
                raise RefreshRequired(f'owned metadata changed during collection: {pid}', row, current)
        groups = {row['pgid'] for row in live.values()}
        if self.root_pgid is not None:
            groups.add(self.root_pgid)
        require(all(pgid > 1 and pgid != os.getpgrp() for pgid in groups), 'unsafe owned PGID')
        for row in rows.values():
            if row['pgid'] in groups and row['pid'] not in live:
                self.refused_pgids.add(row['pgid'])
        return rows, live

    def signal_identity(self, row, sig):
        identity = self.known.get(row['pid'])
        require(identity is not None and identity['lifetime_id'] == row['lifetime_id'],
                f'refusing unowned signal target: {row["pid"]}')
        require(row['pgid'] > 1 and row['pgid'] != os.getpgrp(), 'refusing unsafe signal group')
        current = self.native.process(row['pid'], expected_lifetime=identity['lifetime_id'])
        if current is None:
            self.events.append({'pid': row['pid'], 'lifetime_id': row['lifetime_id'],
                                'signal': sig.name, 'result': 'proved_exited'})
            return False
        require(current['lifetime_id'] == row['lifetime_id'], f'refusing recycled signal target: {row["pid"]}')
        if current['pid_version'] != row['pid_version']:
            raise RefreshRequired(f'refusing changed execution signal target: {row["pid"]}', row, current)
        if any(current[key] != row[key] for key in ('ppid', 'pgid', 'parent_lifetime_id')):
            raise RefreshRequired(f'refusing changed parent/PGID signal target: {row["pid"]}', row, current)
        require(current['pgid'] not in self.refused_pgids, f'refusing mixed group: {current["pgid"]}')
        result = self.native.signal_process(row, sig)
        if result == errno.ESRCH:
            # Kernel refusal never proves exit. Reobserve the same lifetime
            # under the existing cleanup deadline; never signal a stale row.
            after = self.native.process(row['pid'], expected_lifetime=identity['lifetime_id'])
            if after is None:
                self.events.append({'pid': row['pid'], 'lifetime_id': row['lifetime_id'],
                                    'pid_version': row['pid_version'],
                                    'signal': sig.name, 'result': 'proved_exited'})
                return False
            require(after['lifetime_id'] == row['lifetime_id'],
                    f'refusing recycled signal target after kernel refusal: {row["pid"]}')
            raise RefreshRequired(f'kernel refused stale signal observation: {row["pid"]}', row, after)
        if result:
            raise OSError(result, f'identity-qualified signal refused pid={row["pid"]} version={row["pid_version"]}')
        self.events.append({'pid': row['pid'], 'lifetime_id': row['lifetime_id'],
                            'pid_version': row['pid_version'], 'signal': sig.name, 'result': 'sent'})
        return True

    @staticmethod
    def descendant_first(live):
        """Order actual live parent-lifetime edges in linear work before sort."""
        by_lifetime = {row['lifetime_id']: row for row in live.values()}
        depths = {}
        for row in live.values():
            if row['lifetime_id'] in depths:
                continue
            path, visiting = [], set()
            current = row
            while current is not None and current['lifetime_id'] not in depths:
                lifetime = current['lifetime_id']
                require(lifetime not in visiting, 'cycle in owned parent lifetime graph')
                visiting.add(lifetime)
                path.append(lifetime)
                current = by_lifetime.get(current['parent_lifetime_id'])
            depth = depths[current['lifetime_id']] if current is not None else -1
            for lifetime in reversed(path):
                depth += 1
                depths[lifetime] = depth
        return sorted(live.values(), key=lambda row: (-depths[row['lifetime_id']], row['pid']))

    def terminate(self, term_grace=5, kill_grace=5, overall_deadline=None):
        began = time.monotonic()
        term_deadline = began + term_grace
        end = term_deadline + kill_grace
        if overall_deadline is not None:
            end = min(end, overall_deadline)
            term_deadline = min(term_deadline, end)
        term_sent, kill_sent = set(), set()
        empty_ns, remaining = None, None
        while True:
            if self.child is not None:
                self.child.poll()  # Reap only our actual Popen child.
            try:
                rows, live = self.observe()
                groups = {r['pgid'] for r in live.values()} | ({self.root_pgid} if self.root_pgid else set())
                remaining = [r for r in rows.values() if r['pid'] in live or r['pgid'] in groups]
                if not remaining and (self.child is None or self.child.returncode is not None):
                    empty_ns = time.monotonic_ns()
                    break
                for row in self.descendant_first(live):
                    key = (row['pid'], row['lifetime_id'])
                    if row['pgid'] in self.refused_pgids:
                        continue
                    if key not in term_sent:
                        self.signal_identity(row, signal.SIGTERM)
                        term_sent.add(key)
                    elif time.monotonic() >= term_deadline and key not in kill_sent:
                        self.signal_identity(row, signal.SIGKILL)
                        kill_sent.add(key)
            except RefreshRequired as error:
                self.metadata_transitions.append({
                    'reason': str(error), 'before': error.before, 'after': error.after,
                    'observed_ns': time.monotonic_ns()})
                remaining = None
            except BaseException as error:
                self.errors.append(repr(error))
                remaining = None
            if time.monotonic() >= end:
                break
            time.sleep(min(0.05, max(0, end - time.monotonic())))
        reaped = self.child is None or self.child.poll() is not None
        return {'schema': SCHEMA, 'proven': empty_ns is not None and reaped and not self.errors and not self.refused_pgids,
                'remaining': remaining, 'refused_pgids': sorted(self.refused_pgids), 'errors': self.errors,
                'direct_child_reaped': reaped, 'exit_codes': [self.child.returncode] if self.child else [],
                'empty_ns': empty_ns, 'signal_events': self.events,
                'metadata_transitions': self.metadata_transitions,
                'pgids': sorted({r['pgid'] for r in self.known.values()}),
                'native_observations': self.native.observations,
                'last_collection_proved_exits': self.native.exited_during_collection}


def exec_gate():
    require(len(sys.argv) >= 5 and sys.argv[1] == '--exec-gate' and sys.argv[3] == '--', 'invalid exec gate')
    fd = int(sys.argv[2])
    token = os.read(fd, 1)
    os.close(fd)
    require(token == b'x', 'owned exec gate closed without authorization')
    os.execvpe(sys.argv[4], sys.argv[4:], os.environ)


if __name__ == '__main__':
    exec_gate()
