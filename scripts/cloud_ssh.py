#!/usr/bin/env python
"""AutoDL SSH tool for repo1: exec command / push file / push directory.

Usage:
  python -I cloud_ssh.py exec "nvidia-smi"
  python -I cloud_ssh.py push <local> <remote>
  python -I cloud_ssh.py pushdir <local_dir> <remote_dir>   (recursive, skips __pycache__)
"""
import json
import os
import sys

import paramiko

# 凭据不进仓库:优先环境变量,其次 scripts/cloud_secrets.json(gitignored)
# 格式: {"default": {...}, "ddcmse": {...}};脚本内 CLOUD_PROFILE 选择实例
_HERE = os.path.dirname(os.path.abspath(__file__))
_SECRETS = {}
_secrets_path = os.path.join(_HERE, "cloud_secrets.json")
if os.path.exists(_secrets_path):
    with open(_secrets_path, encoding="utf-8") as f:
        _SECRETS = json.load(f)
_prof = _SECRETS.get(os.environ.get("CLOUD_PROFILE", "default"), {})

HOST = os.environ.get('CLOUD_HOST', _prof.get('host', ''))
PORT = int(os.environ.get('CLOUD_PORT', _prof.get('port', '0') or 0))
USER = os.environ.get('CLOUD_USER', _prof.get('user', 'root'))
PASSWORD = os.environ.get('CLOUD_PASS', _prof.get('password', ''))
if not (HOST and PORT and PASSWORD):
    raise SystemExit("missing cloud credentials: set env CLOUD_HOST/CLOUD_PORT/CLOUD_PASS "
                     "or create scripts/cloud_secrets.json (gitignored)")
# AutoDL 数据盘(实例内路径);数据已由用户放在 autodl-fs
REMOTE_ROOT = os.environ.get('CLOUD_ROOT', _prof.get('root', '/root/autodl-fs/repo1'))


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PASSWORD,
              timeout=30, banner_timeout=30)
    return c


def run(cmd, timeout=1800):
    c = client()
    try:
        _, out, err = c.exec_command(cmd, timeout=timeout)
        o = out.read().decode('utf-8', errors='replace')
        e = err.read().decode('utf-8', errors='replace')
        rc = out.channel.recv_exit_status()
        return rc, o, e
    finally:
        c.close()


def _mkdirs(sftp, remote_dir):
    """逐级建目录;stat/mkdir 的异常类型在不同 paramiko 版本间不一致,一律宽容处理。"""
    import stat as _stat
    parts = remote_dir.strip('/').split('/')
    cur = ''
    for p in parts:
        cur += '/' + p
        try:
            if _stat.S_ISDIR(sftp.stat(cur).st_mode):
                continue
        except OSError:
            pass
        try:
            sftp.mkdir(cur)
        except OSError:
            pass  # 已存在或竞态;真正建不了会在后续 put 时显式报错


def push(local, remote):
    c = client()
    try:
        sftp = c.open_sftp()
        _mkdirs(sftp, os.path.dirname(remote))
        sftp.put(local, remote)
        sftp.close()
        return 0, f'pushed {local} -> {remote}', ''
    except Exception as ex:
        return 1, '', str(ex)
    finally:
        c.close()


def pushdir(local_dir, remote_dir):
    """递归推送目录(跳过 __pycache__/.git/数据大文件目录)。"""
    n_ok, n_err, errs = 0, 0, []
    c = client()
    try:
        sftp = c.open_sftp()
        _mkdirs(sftp, remote_dir)
        for root, dirs, files in os.walk(local_dir):
            dirs[:] = [d for d in dirs if d not in ('__pycache__', '.git')]
            rel = os.path.relpath(root, local_dir).replace('\\', '/')
            rdir = remote_dir if rel == '.' else f'{remote_dir}/{rel}'
            _mkdirs(sftp, rdir)
            for f in files:
                if f.endswith('.pyc'):
                    continue
                lpath = os.path.join(root, f)
                rpath = f'{rdir}/{f}'
                try:
                    sftp.put(lpath, rpath)
                    n_ok += 1
                except Exception as ex:
                    n_err += 1
                    errs.append(f'{f}: {ex}')
        sftp.close()
        return (0 if n_err == 0 else 1), f'pushed {n_ok} files', '; '.join(errs)
    finally:
        c.close()


if __name__ == '__main__':
    def _safe(s):
        return s.encode('ascii', 'backslashreplace').decode('ascii')

    mode = sys.argv[1]
    if mode == 'exec':
        rc, o, e = run(sys.argv[2])
        print(_safe(o))
        if e.strip():
            print('[stderr]', _safe(e), file=sys.stderr)
        sys.exit(rc)
    elif mode == 'push':
        rc, o, e = push(sys.argv[2], sys.argv[3])
        print(_safe(o or e))
        sys.exit(rc)
    elif mode == 'pushdir':
        rc, o, e = pushdir(sys.argv[2], sys.argv[3])
        print(_safe(o))
        if e:
            print('[errors]', _safe(e), file=sys.stderr)
        sys.exit(rc)
