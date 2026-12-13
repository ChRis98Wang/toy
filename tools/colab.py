#!/usr/bin/env python3
"""Send this checkout to its dedicated Google Colab session."""

import argparse
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from textwrap import indent
import uuid


ROOT = Path(__file__).resolve().parents[1]
SESSION = 't1-foothold'
PROJECT = '/content/t1-foothold'
RUNS = '/content/t1-runs'
PYTHON = '/content/t1-env/bin/python'
SOURCE_DIRS = {'assets', 'qyro_t1', 't1', 'tests', 'tools'}
ROOT_FILES = {'README.md', 'play.sh', 'install.sh', 'LICENSE', 'pyproject.toml', 'requirements.in', 'requirements.txt'}
EXCLUDED = {'.git', '.venv', 'venv', 'env', '__pycache__', 'runs', 'logs', 'dist', 'build',
            'secrets', 'credentials', 'id_rsa', 'id_ed25519', 'mujoco_log.txt'}
EXCLUDED_SUFFIXES = {'.env', '.log', '.pem', '.key', '.p12', '.pfx', '.pt', '.pth', '.pyc', '.npz'}
METADATA = 'T1_ARTIFACT:'


class WorkflowError(Exception):
    pass


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout


def fingerprint(path):
    with open(path, 'rb') as stream:
        return os.fstat(stream.fileno()).st_size, hashlib.file_digest(stream, 'sha256').hexdigest()


def included(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or '..' in path.parts:
        return False
    if name not in ROOT_FILES and path.parts[0] not in SOURCE_DIRS:
        return False
    parts = [part.lower() for part in path.parts]
    return not any(part.startswith('.') or part in EXCLUDED or
                   'credential' in part or 'secret' in part or
                   PurePosixPath(part).suffix in EXCLUDED_SUFFIXES for part in parts)


def sources(head):
    if head:
        entries = git('ls-tree', '-rz', 'HEAD').split(b'\0')
        for entry in sorted(entries, key=lambda raw: raw.partition(b'\t')[2]):
            if not entry:
                continue
            info, raw_path = entry.split(b'\t', 1)
            mode, kind, blob = info.split()
            name = os.fsdecode(raw_path)
            if included(name) and kind == b'blob' and mode in (b'100644', b'100755'):
                yield name, int(mode, 8) & 0o777, git('cat-file', 'blob', blob.decode())
        return

    paths = git('ls-files', '-z', '--cached', '--others', '--exclude-standard').split(b'\0')
    for name in sorted({os.fsdecode(path) for path in paths if path}):
        if not included(name):
            continue
        path = ROOT / name
        try:
            # A tracked directory replaced by a symlink must not expose outside files.
            if path.resolve() != path or not stat.S_ISREG(path.lstat().st_mode):
                continue
            with path.open('rb') as stream:
                yield name, os.fstat(stream.fileno()).st_mode & 0o777, stream.read()
        except FileNotFoundError:
            continue  # Deletions in the worktree are reflected in the snapshot.


def training_xml():
    path = ROOT / 'assets/t1.xml'
    if path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise WorkflowError('Expected a regular local training file at assets/t1.xml')
    return path.read_bytes()


def snapshot_files(head, include_mjcf):
    # One explicit exception for the transient Colab archive. Keep Git untouched.
    if include_mjcf:
        yield 'assets/t1.xml', 0o644, training_xml()
    for entry in sources(head):
        if not include_mjcf or entry[0] != 'assets/t1.xml':
            yield entry


def pack(destination, head=False, *, include_mjcf=False):
    names = []
    with destination.open('wb') as output, gzip.GzipFile(filename='', mode='wb', fileobj=output, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode='w') as archive:
            for name, mode, contents in snapshot_files(head, include_mjcf):
                entry = tarfile.TarInfo(name)
                entry.mode = 0o755 if mode & 0o111 else 0o644
                entry.size = len(contents)
                archive.addfile(entry, io.BytesIO(contents))
                names.append(name)
    if not names:
        raise WorkflowError('No project source files found to package.')
    return names


def cli(command, *args, code=None, capture=False, check=True):
    git_dir = Path(os.fsdecode(git('rev-parse', '--absolute-git-dir').strip()))
    state = git_dir / 'colab'
    state.mkdir(mode=0o700, exist_ok=True)
    return subprocess.run(
        ['colab', '--config', str(state / 'sessions.json'), command, '-s', SESSION, *args],
        cwd=ROOT, input=code, text=True, capture_output=capture, check=check,
    )


def execute(code, *, timeout='30', capture=False):
    return cli('exec', '--timeout', timeout, code=code, capture=capture)


def session_change(command, gpu):
    git_dir = Path(os.fsdecode(git('rev-parse', '--absolute-git-dir').strip()))
    with (git_dir / 'colab-session.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = cli('status', capture=True, check=False)
        if status.returncode == 0:
            if command == 'start':
                raise WorkflowError(f'{SESSION} is already running.\n{status.stdout.strip()}')
            cli('stop')
        elif f"Session '{SESSION}' not found." in status.stderr:
            if command == 'start':
                cli('new', '--gpu', gpu)
            else:
                raise WorkflowError(f'{SESSION} has no active session.')
        else:
            raise WorkflowError((status.stderr or status.stdout).strip() or 'Colab status failed.')


def push(head, *, include_mjcf=False):
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / 'source.tar.gz'
        names = pack(archive, head, include_mjcf=include_mjcf)
        expected = fingerprint(archive)
        remote = f'/content/{SESSION}-source-{uuid.uuid4().hex}.tar.gz'
        cli('upload', str(archive), remote)
        execute(f'''
import hashlib, os, shutil, tarfile, tempfile
from pathlib import Path
archive = Path({remote!r})
project = Path({PROJECT!r})
version = None
activated = False
link = project.with_name(archive.name + '.link')
try:
    with archive.open('rb') as stream:
        actual = os.fstat(stream.fileno()).st_size, hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != {expected!r}:
        raise RuntimeError(f'Source archive checksum mismatch: {{actual}}')
    old = project.readlink() if project.is_symlink() else None
    version = Path(tempfile.mkdtemp(prefix='.t1-source-', dir=project.parent))
    with tarfile.open(archive) as snapshot:
        for member in snapshot:
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                raise ValueError(f'Unexpected archive member: {{member.name}}')
            target = version / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with snapshot.extractfile(member) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output)
            target.chmod(member.mode & 0o777)
    link.symlink_to(version)
    link.replace(project)
    activated = True
    if old and old.parent == project.parent and old.name.startswith('.t1-source-'):
        shutil.rmtree(old, ignore_errors=True)
    print(f'Activated {len(names)} files at {{project}} (sha256 {{actual[1]}})')
finally:
    link.unlink(missing_ok=True)
    archive.unlink(missing_ok=True)
    if version and not activated:
        shutil.rmtree(version, ignore_errors=True)
''')


def remote_command(args):
    return f'''
import subprocess
with subprocess.Popen({args!r}, cwd={PROJECT!r}, stdin=subprocess.DEVNULL,
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace') as process:
    for line in process.stdout:
        print(line, end='', flush=True)
status = process.returncode
if status:
    print(f'Remote command exited with status {{status}}', flush=True)
    raise SystemExit(status if status > 0 else 128 - status)
'''


def run_remote(args):
    execute(remote_command(args), timeout='0')


def artifact_metadata(remote):
    result = execute(f'''
import hashlib, json, os
with open({remote!r}, 'rb') as stream:
    size = os.fstat(stream.fileno()).st_size
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
print({METADATA!r} + json.dumps([size, digest]))
''', capture=True)
    for line in result.stdout.splitlines():
        if line.startswith(METADATA):
            size, digest = json.loads(line[len(METADATA):])
            if isinstance(size, int) and size >= 0 and re.fullmatch('[a-f0-9]{64}', digest):
                return size, digest
    raise WorkflowError(f'Missing size and SHA-256 for {remote}.')


def pull(metrics):
    local = ROOT / 'runs'
    local.mkdir(exist_ok=True)
    files = ['latest.pt', 'metrics.jsonl'] if metrics else ['latest.pt']
    with (local / '.colab-pull.lock').open('a') as lock, tempfile.TemporaryDirectory(dir=local) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        staged = []
        for name in files:
            remote, target = f'{RUNS}/{name}', local / name
            expected = artifact_metadata(remote)
            previous = None
            if target.exists() or target.is_symlink():
                if target.is_symlink() or not target.is_file():
                    raise WorkflowError(f'Cannot replace {target}: expected a regular file.')
                previous = fingerprint(target)
                if previous == expected:
                    print(f'Already verified {target}')
                    continue
            candidate = Path(temp) / name
            cli('download', remote, str(candidate))
            if fingerprint(candidate) != expected:
                raise WorkflowError(f'Download did not match {remote}. Retry after the file is stable.')
            staged.append((candidate, target, expected, previous))
        for candidate, target, (size, digest), previous in staged:
            if previous:
                archived = target.with_name(f'{target.stem}-{previous[1]}{target.suffix}')
                try:
                    archived.hardlink_to(target)
                except FileExistsError:
                    if archived.is_symlink() or not archived.is_file() or fingerprint(archived) != previous:
                        raise WorkflowError(f'Archive destination {archived} contains different data.')
                candidate.replace(target)
                print(f'Archived {archived}')
            else:
                target.hardlink_to(candidate)
            print(f'Verified {target} ({size} bytes, sha256 {digest})')


def forwarded(args):
    return args[1:] if args[:1] == ['--'] else args


def train(args, resume=False):
    args = forwarded(args)
    if any(arg == '--out' or arg.startswith('--out=') for arg in args):
        raise WorkflowError(f'Colab training writes to {RUNS}. Remove the --out override.')
    if not resume:
        run_remote([PYTHON, '-u', '-m', 't1.train', '--out', RUNS, *args])
        return
    if any(arg == '--resume' or arg.startswith('--resume=') for arg in args):
        raise WorkflowError('git colab resume uses the local runs/latest.pt.')
    local = ROOT / 'runs' / 'latest.pt'
    expected = fingerprint(local)
    remote = f'/content/{SESSION}-resume-{uuid.uuid4().hex}.pt'
    cli('upload', str(local), remote)
    command = remote_command([PYTHON, '-u', '-m', 't1.train', '--out', RUNS, '--resume', remote, *args])
    execute(f'''
import hashlib, os
from pathlib import Path
checkpoint = Path({remote!r})
try:
    with checkpoint.open('rb') as stream:
        actual = os.fstat(stream.fileno()).st_size, hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != {expected!r}:
        raise RuntimeError(f'Resume checkpoint checksum mismatch: {{actual}}')
{indent(command, '    ')}
finally:
    checkpoint.unlink(missing_ok=True)
''', timeout='0')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='git colab', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    start = commands.add_parser('start', help='request a dedicated GPU session')
    start.add_argument('--gpu', default='T4')
    commands.add_parser('status', help='show the dedicated session status')
    push_parser = commands.add_parser('push', help='upload and activate a source snapshot')
    push_parser.add_argument('source', nargs='?', choices=['HEAD'], help='use committed files only')
    pack_parser = commands.add_parser('pack', help='inspect a source snapshot locally')
    pack_parser.add_argument('source', nargs='?', choices=['HEAD'], help='use committed files only')
    pack_parser.add_argument('--output', type=Path, help='save a copy of the source archive')
    for sub in (push_parser, pack_parser):
        sub.add_argument('--include-mjcf', action='store_true', help='attach only the local training XML from ignored files')
    commands.add_parser('setup', help='install the remote environment')
    commands.add_parser('train', help='run training with the supplied arguments')
    commands.add_parser('eval', help='evaluate the latest checkpoint')
    commands.add_parser('resume', help='upload runs/latest.pt and resume training')
    pull_parser = commands.add_parser('pull', help='download and verify the latest checkpoint')
    pull_parser.add_argument('--metrics', action='store_true')
    commands.add_parser('stop', help='terminate the dedicated session')
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (['train'], ['resume']):
        train(argv[1:], resume=argv[0] == 'resume')
        return
    if argv[:1] == ['eval']:
        run_remote([PYTHON, '-u', '-m', 't1.play', '--checkpoint', f'{RUNS}/latest.pt', *forwarded(argv[1:])])
        return
    args = parser.parse_args(argv)
    if args.command in {'start', 'stop'}:
        session_change(args.command, getattr(args, 'gpu', None))
    elif args.command == 'status':
        cli('status')
    elif args.command == 'push':
        push(args.source == 'HEAD', include_mjcf=args.include_mjcf)
    elif args.command == 'pack':
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / 'source.tar.gz'
            print('\n'.join(pack(archive, args.source == 'HEAD', include_mjcf=args.include_mjcf)))
            size, digest = fingerprint(archive)
            print(f'{size} bytes, sha256 {digest}')
            if args.output:
                with args.output.open('xb') as output, archive.open('rb') as source:
                    shutil.copyfileobj(source, output)
    elif args.command == 'setup':
        run_remote(['bash', 'tools/setup.sh'])
    elif args.command == 'pull':
        pull(args.metrics)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr.strip(), file=sys.stderr)
        if error.stdout:
            print(error.stdout.strip(), file=sys.stderr)
        sys.exit(error.returncode if error.returncode > 0 else 128 - error.returncode)
    except (OSError, ValueError, WorkflowError) as error:
        print(f'git colab: {error}', file=sys.stderr)
        sys.exit(1)
