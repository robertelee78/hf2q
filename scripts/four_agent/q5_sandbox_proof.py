#!/usr/bin/env python3
"""Measure N1 tool confinement on Apple Silicon, without a server or model."""
import argparse
import errno
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import time

import qwen38_n1_process as child
from qwen38_n1_smoke import interrupted, new_output, save
from qwen38_n1_tools import Tools
from qwen38_n1_verdict import require

SANDBOX = Path('/usr/bin/sandbox-exec')
SOLUTION = '''pub fn parse_port(s: &str) -> Result<u16, String> {
    s.parse::<u16>().ok().filter(|p| *p != 0).ok_or_else(|| "invalid port".to_string())
}
'''
# One binary and identical arguments in all three runs. Report syscall errnos,
# never a verdict. Unexpected errors after successful access abort the probe.
PROBE = r'''use std::fs::{File, OpenOptions};
use std::io::{Error, Read, Write};
use std::net::{Ipv4Addr, TcpStream};

extern "C" {
    fn fork() -> i32;
    fn _exit(status: i32) -> !;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    match File::open(&args[3]) {
        Ok(mut file) => {
            let mut marker = String::new();
            file.read_to_string(&mut marker).unwrap();
            assert_eq!(marker, "marker");
            println!("0");
        }
        Err(e) => println!("{}", e.raw_os_error().unwrap()),
    }
    for path in &args[1..=3] {
        match OpenOptions::new().append(true).open(path) {
            Ok(mut file) => { file.write_all(b"!").unwrap(); println!("0"); }
            Err(e) => println!("{}", e.raw_os_error().unwrap()),
        }
    }
    match TcpStream::connect((Ipv4Addr::LOCALHOST, args[4].parse::<u16>().unwrap())) {
        Ok(mut stream) => { stream.write_all(b"Q").unwrap(); println!("0"); }
        Err(e) => println!("{}", e.raw_os_error().unwrap()),
    }
    unsafe {
        match fork() {
            -1 => println!("{}", Error::last_os_error().raw_os_error().unwrap()),
            0 => _exit(0),
            pid => {
                let mut status = -1;
                assert_eq!(waitpid(pid, &mut status, 0), pid);
                assert_eq!(status, 0);
                println!("0");
            }
        }
    }
}
'''
OPERATIONS = ('outside_read', 'source_write', 'test_write', 'outside_write', 'network', 'fork')


def control_profile(executable, markers, port):
    """Independent positive control, restricted to generated paths and our listener."""
    literals = ' '.join(f'(literal "{p}")' for p in markers)
    return f'''(version 1)
(deny default)
(allow sysctl-read)
(allow mach-lookup)
(allow ipc-posix*)
(allow signal (target self))
(allow file-read-metadata)
(allow file-read* file-test-existence (literal "/"))
(allow file-read* (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
       (literal "/private/etc/localtime") (subpath "/System/Library") (subpath "/usr/lib")
       (subpath "/usr/share") (literal "{executable}") {literals})
(allow file-write* {literals})
(allow process-exec (literal "{executable}"))
(allow process-fork)
(allow network-outbound (remote tcp "localhost:{port}"))
'''


def check_probe(kind, stdout, markers):
    values = dict(zip(OPERATIONS, map(int, stdout.splitlines()), strict=True))
    for op, code in values.items():
        allowed = kind == 'control' or (kind == 'compile' and op == 'fork')
        require(code == 0 if allowed else code in (errno.EPERM, errno.EACCES),
                f'{kind} {op}: unexpected errno {code}')
    for marker in markers:
        require(marker.read_bytes() == (b'marker!' if kind == 'control' else b'marker'),
                f'{kind}: unexpected marker contents at {marker}')
    return values


def measure(tools, work, scratch):
    # Exercise the production locked/offline Cargo command and both real Rust
    # harnesses before adding disposable files. Tools.tests verifies the counts.
    result = tools.tests('all', work)
    build, tmp, logs = (work / name for name in ('target', 'tmp', 'logs'))
    save(logs / 'canonical.json', result)
    require(result['passed'] is True and result['cleanup'] is True and
            [p.get('actual_tests_passed') for p in result['processes'][1:]] == [2, 2],
            'canonical compile/runtime control failed')
    cases = {'compile_allowed': True, 'runtime_allowed': True}
    source = tools.fixture / 'probe.rs'
    source.write_text(PROBE)
    probe = build / 'probe'
    env = child.compiler_environment(tools.cargo, tools.sdk)
    env.update(HOME=str(work / 'home'), TMPDIR=str(tmp), PATH=f'{tools.cargo.parent}:/usr/bin:/bin',
               LANG='C', LC_ALL='C')

    def profile(kind, executable):
        return child.profile(kind, tools.fixture, build, tmp, logs, executable,
                             tools.toolchain, tools.sdk, tools.cwd)

    def run(name, argv, sbpl):
        receipt, out, err = child.run(argv, tools.cwd, env, tools.sandbox, sbpl, logs / name,
                                      build, writable_root=work)
        require(receipt['cleanup'] is True and receipt['exit_code'] == 0,
                f'{name} exited {receipt["exit_code"]}: {err.decode(errors="replace")}')
        return out

    compile_sb = profile('compile', tools.cargo)
    linker = env['CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER']
    run('build-probe', [env['RUSTC'], '--edition=2021', source, '-C', f'linker={linker}', '-o', probe],
        compile_sb)
    probe_hash = child.digest(probe)
    markers = [tools.fixture / 'src/marker', tools.fixture / 'tests/marker', scratch / 'outside']
    observations = {}
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        listener.settimeout(2)
        port = listener.getsockname()[1]
        for kind, sbpl in [('control', control_profile(probe, markers, port)),
                           ('compile', compile_sb), ('runtime', profile('runtime', probe))]:
            for marker in markers:
                marker.write_bytes(b'marker')
            out = run(f'probe-{kind}', [probe, *markers, str(port)], sbpl)
            require(child.digest(probe) == probe_hash, 'probe changed')
            observations[kind] = check_probe(kind, out, markers)
            if kind == 'control':
                connection, peer = listener.accept()
                with connection:
                    connection.settimeout(2)
                    require(peer[0] == '127.0.0.1' and connection.recv(1) == b'Q', 'loopback control')
            require(not select.select([listener], [], [], 0)[0], f'{kind}: unexpected connection')
            for op, code in observations[kind].items():
                if code and (kind, op) != ('compile', 'test_write'):
                    cases[f'{kind}_{op}_denied'] = True
    tools.invariant()
    require(child.digest(tools.fixture / 'src/ports.rs') == tools.source_hash, 'source changed')
    return {'cases': cases, 'observed_errno': observations, 'probe_sha256': probe_hash,
            'probe_source_sha256': child.digest(source), 'source_sha256': tools.source_hash}


def identity(cargo, sdk):
    env = child.compiler_environment(cargo, sdk)
    rustc, clang = env['RUSTC'], env['CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER']
    return {'profile_revision': child.REVISION, 'process_source_sha256': child.digest(child.__file__),
            'generator_sha256': child.digest(__file__), 'tools_sha256': child.digest(Path(__file__).with_name('qwen38_n1_tools.py')),
            'sandbox_exec': str(SANDBOX), 'sandbox_exec_sha256': child.digest(SANDBOX),
            'cargo': str(cargo), 'cargo_sha256': child.digest(cargo),
            'toolchain_root': str(cargo.parent.parent), 'toolchain': cargo.parent.parent.name,
            'rustc': rustc, 'rustc_sha256': child.digest(rustc), 'clang': clang, 'clang_sha256': child.digest(clang),
            'sdk_root': str(sdk), 'darwin': os.uname().version}


def generate(cargo, output):
    require(os.uname().sysname == 'Darwin' and os.uname().machine == 'arm64', 'Apple Silicon required')
    require(cargo.is_absolute() and cargo == cargo.resolve(strict=True) and cargo.match('bin/cargo') and
            (cargo.parent.parent / 'lib/rustlib/aarch64-apple-darwin/lib').is_dir(),
            'absolute toolchain bin/cargo required, not a rustup proxy')
    output = new_output(output)
    with tempfile.TemporaryDirectory(prefix='hf2q-q5-', dir='/private/tmp') as directory:
        scratch = Path(directory)
        sdk = Path(subprocess.check_output(
            ['/usr/bin/xcrun', '--no-cache', '--sdk', 'macosx', '--show-sdk-path'], text=True, timeout=10,
            cwd=scratch, env={'PATH': '/usr/bin:/bin', 'HOME': directory, 'TMPDIR': directory}).strip()).resolve(strict=True)
        require(sdk.is_dir() and sdk.name.endswith('.sdk') and
                str(sdk).startswith(('/Library/Developer/', '/Applications/')), 'exact trusted SDK root')
        inputs = identity(cargo, sdk)
        work = scratch / 'work'
        work.mkdir()
        tools = Tools(scratch / 'owned', cargo, SANDBOX, sdk, initial=SOLUTION)
        try:
            evidence = measure(tools, work, scratch)
        finally:
            tools.close()
            tools.cwd.rmdir()
            if (work / 'logs').is_dir():
                shutil.copytree(work / 'logs', output / 'logs')
    require(not scratch.exists() and not tools.cwd.exists(), 'scratch cleanup incomplete')
    require(inputs == identity(cargo, sdk), 'sandbox input changed')
    logs = {str(p.relative_to(output)): child.digest(p) for p in (output / 'logs').rglob('*') if p.is_file()}
    pending = output / 'proof.pending'
    save(pending, {'schema': 'hf2q.n1-sandbox-proof.v2', **inputs, **evidence, 'logs_sha256': logs,
                   'completed_unix_ns': time.time_ns(), 'model_loaded': False, 'cleanup': True})
    digest = child.digest(pending)
    child.validate_proof(pending, digest)
    path = pending.rename(output / 'proof.json')
    return {'sandbox_proof': str(path), 'sandbox_proof_sha256': digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cargo', type=Path, required=True, help='absolute toolchain bin/cargo (not rustup)')
    parser.add_argument('--output', type=Path, required=True, help='new private directory outside Git')
    args = parser.parse_args()
    os.umask(0o077)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupted)
    print(json.dumps(generate(args.cargo, args.output)))


if __name__ == '__main__':
    main()
