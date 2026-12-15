#!/usr/bin/env python3
"""NAS I/O and SSH execution bridge for ccf-autoresearch.

Python 3.7+ compatible, zero external dependencies.

Design invariant:
  - When running on a Linux server where `<project_dir>` is directly mounted on
    the local filesystem (and `--server` is not explicitly forced), perform
    direct atomic POSIX file I/O with zero SSH overhead.
  - When running on a local Mac (where NAS is only mounted on remote GPU
    servers), transparently read/write files and run git/hash checks directly on
    the NAS over SSH using `~/.config/remote-gpu-orchestrator/cluster.json`.
  - Never write project data, experiment logs, or literature caches to the Mac.
"""

import hashlib
import json
import os
import posixpath
import shlex
import subprocess
import sys
import tempfile
import uuid
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_SSH_OPTIONS = {
    "BatchMode": "yes",
    "ConnectTimeout": "10",
    "ServerAliveInterval": "30",
    "ControlMaster": "auto",
    "ControlPersist": "300",
    "ControlPath": "/tmp/rgo-%C",
}


def quote_cmd(args: List[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in args)


def resolve_rgo_script(explicit: Optional[str] = None) -> str:
    """Locate remote-gpu-orchestrator's remote_gpu.py script."""
    candidates = []  # type: List[str]
    if explicit:
        candidates.append(os.path.expanduser(explicit))
    env_val = os.environ.get("RGO_SCRIPT_PATH")
    if env_val:
        candidates.append(os.path.expanduser(env_val))
    candidates.extend(
        [
            os.path.expanduser(
                "~/.codex/skills/remote-gpu-orchestrator/scripts/remote_gpu.py"
            ),
            os.path.expanduser(
                "~/.gemini/config/skills/remote-gpu-orchestrator/scripts/remote_gpu.py"
            ),
        ]
    )
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return candidates[0]


def resolve_cluster_config(config_path: Optional[str] = None) -> Optional[str]:
    candidates = []  # type: List[str]
    if config_path:
        candidates.append(os.path.expanduser(config_path))
    env_path = os.environ.get("REMOTE_GPU_CLUSTER_CONFIG")
    if env_path:
        candidates.append(os.path.expanduser(env_path))
    candidates.append(
        os.path.expanduser("~/.config/remote-gpu-orchestrator/cluster.json")
    )
    rgo_script = resolve_rgo_script()
    rgo_dir = os.path.dirname(os.path.dirname(os.path.abspath(rgo_script)))
    candidates.append(os.path.join(rgo_dir, "references", "cluster.json"))

    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def load_cluster_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    path = resolve_cluster_config(config_path)
    if not path:
        raise FileNotFoundError(
            "remote-gpu-orchestrator cluster.json not found. Pass --config or "
            "configure ~/.config/remote-gpu-orchestrator/cluster.json."
        )
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    ssh_opts = dict(DEFAULT_SSH_OPTIONS)
    ssh_opts.update(cfg.get("ssh_options", {}))
    cfg["ssh_options"] = ssh_opts
    cfg["_config_path"] = path
    return cfg


def build_ssh_cmd(
    server: Dict[str, Any], remote_cmd: str, ssh_options: Dict[str, Any]
) -> List[str]:
    cmd = ["ssh"]
    for key, val in ssh_options.items():
        if val is None or val == "":
            continue
        cmd.extend(["-o", "{}={}".format(key, val)])
    if server.get("ssh_port"):
        cmd.extend(["-p", str(server["ssh_port"])])
    host = server.get("ssh_host") or server.get("name")
    cmd.append(str(host))
    cmd.append(remote_cmd)
    return cmd


class NASBridge(object):
    """Unified local-mounted-NAS or SSH-to-NAS file & command interface."""

    def __init__(
        self,
        project_dir: str,
        server: Optional[str] = None,
        config_path: Optional[str] = None,
        force_local: bool = False,
    ) -> None:
        self.project_dir = project_dir.rstrip("/") or "/"
        self.server_name = server
        self.config_path = config_path
        self._cfg = None  # type: Optional[Dict[str, Any]]
        self._selected_server = None  # type: Optional[Dict[str, Any]]

        # Strict macOS invariant: never accidentally write project data onto Mac disk.
        # On macOS (darwin), default to SSH-to-NAS unless `--local` is explicitly passed
        # (e.g., for ephemeral unit tests). On Linux GPU servers, auto-detect mounted NAS.
        if force_local:
            self.is_remote = False
        elif server:
            self.is_remote = True
        elif sys.platform == "darwin":
            self.is_remote = True
        else:
            # Walk up ancestors (depth >= 2, e.g. /mnt/nas or /data/nas) to detect
            # mounted NAS even when nested project subdirectories do not exist yet.
            found_local = False
            cur = self.project_dir
            while cur and cur != "/":
                if os.path.exists(cur):
                    # Require at least 2 path components (avoid matching top-level /home or /mnt alone)
                    parts = [p for p in cur.split("/") if p]
                    if len(parts) >= 2:
                        found_local = True
                    break
                nxt = os.path.dirname(cur)
                if nxt == cur:
                    break
                cur = nxt
            self.is_remote = not found_local

    def _ensure_server(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if self._selected_server is not None and self._cfg is not None:
            return self._selected_server, self._cfg["ssh_options"]

        cfg = load_cluster_config(self.config_path)
        self._cfg = cfg
        servers = cfg.get("servers", [])
        if not servers:
            raise RuntimeError("No servers configured in cluster.json.")

        if self.server_name:
            for srv in servers:
                if srv.get("name") == self.server_name:
                    self._selected_server = srv
                    return srv, cfg["ssh_options"]
            raise ValueError(
                "Server '{}' not found in cluster.json.".format(self.server_name)
            )

        # Auto-pick preferred control server ($CCF_AR_CONTROL_SERVER -> 'codex'-tagged -> highest priority)
        preferred = os.environ.get("CCF_AR_CONTROL_SERVER", "").strip()
        ordered_servers = sorted(
            servers,
            key=lambda s: (
                0 if (preferred and str(s.get("name")) == preferred) else 1,
                0 if "codex" in (s.get("tags") or []) else 1,
                -float(s.get("priority", 0)),
            ),
        )
        errors = []  # type: List[str]
        for srv in ordered_servers:
            cmd = build_ssh_cmd(srv, "echo ok", cfg["ssh_options"])
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                    timeout=12,
                )
                if proc.returncode == 0 and "ok" in proc.stdout:
                    self._selected_server = srv
                    return srv, cfg["ssh_options"]
                errors.append(
                    "{}: rc={} {}".format(
                        srv.get("name"), proc.returncode, proc.stderr.strip()
                    )
                )
            except Exception as exc:
                errors.append("{}: {}".format(srv.get("name"), exc))
        raise RuntimeError(
            "Unable to reach any cluster server over SSH for NAS access: {}".format(
                "; ".join(errors)
            )
        )

    def run_shell(
        self,
        cmd_str: str,
        cwd: Optional[str] = None,
        input_text: Optional[str] = None,
        timeout: int = 60,
    ) -> subprocess.CompletedProcess:
        full_cmd = cmd_str
        if cwd:
            full_cmd = "cd {} && {}".format(shlex.quote(cwd), cmd_str)

        if not self.is_remote:
            return subprocess.run(
                ["bash", "-lc", full_cmd],
                input=input_text,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=timeout,
            )

        srv, ssh_opts = self._ensure_server()
        ssh_cmd = build_ssh_cmd(srv, "bash -lc {}".format(shlex.quote(full_cmd)), ssh_opts)
        return subprocess.run(
            ssh_cmd,
            input=input_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout,
        )

    def join(self, *parts: str) -> str:
        return posixpath.join(self.project_dir, *parts)

    def exists(self, path: str) -> bool:
        if not self.is_remote:
            return os.path.exists(path)
        res = self.run_shell("test -e {}".format(shlex.quote(path)), timeout=20)
        return res.returncode == 0

    def isfile(self, path: str) -> bool:
        if not self.is_remote:
            return os.path.isfile(path)
        res = self.run_shell("test -f {}".format(shlex.quote(path)), timeout=20)
        return res.returncode == 0

    def mkdir_p(self, path: str) -> None:
        if not self.is_remote:
            os.makedirs(path, exist_ok=True)
            return
        res = self.run_shell("mkdir -p {}".format(shlex.quote(path)), timeout=20)
        if res.returncode != 0:
            raise RuntimeError(
                "Remote mkdir failed for {}: {}".format(path, res.stderr.strip())
            )

    def read_text(self, path: str, default: Optional[str] = None) -> str:
        if not self.is_remote:
            if not os.path.isfile(path):
                if default is not None:
                    return default
                raise FileNotFoundError(path)
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read()

        if not self.isfile(path):
            if default is not None:
                return default
            raise FileNotFoundError("Remote NAS file not found: {}".format(path))
        res = self.run_shell("cat {}".format(shlex.quote(path)), timeout=40)
        if res.returncode != 0:
            raise RuntimeError(
                "Remote read failed for {}: {}".format(path, res.stderr.strip())
            )
        return res.stdout

    def write_text_atomic(self, path: str, content: str) -> None:
        parent = posixpath.dirname(path) or "."
        if not self.is_remote:
            os.makedirs(parent, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                prefix=".tmp_", suffix=".part", dir=parent
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(content)
                os.replace(tmp_path, path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise
            return

        tmp_path = posixpath.join(
            parent, ".tmp_{}.part".format(uuid.uuid4().hex[:10])
        )
        remote_cmd = "mkdir -p {parent} && cat > {tmp} && mv -f {tmp} {dst}".format(
            parent=shlex.quote(parent),
            tmp=shlex.quote(tmp_path),
            dst=shlex.quote(path),
        )
        res = self.run_shell(remote_cmd, input_text=content, timeout=45)
        if res.returncode != 0:
            raise RuntimeError(
                "Remote atomic write failed for {}: {}".format(
                    path, res.stderr.strip()
                )
            )

    def append_text(self, path: str, content: str) -> None:
        parent = posixpath.dirname(path) or "."
        if not self.is_remote:
            os.makedirs(parent, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(content)
            return

        remote_cmd = "mkdir -p {parent} && cat >> {dst}".format(
            parent=shlex.quote(parent), dst=shlex.quote(path)
        )
        res = self.run_shell(remote_cmd, input_text=content, timeout=30)
        if res.returncode != 0:
            raise RuntimeError(
                "Remote append failed for {}: {}".format(path, res.stderr.strip())
            )

    def read_json(self, path: str, default: Any = None) -> Any:
        if not self.isfile(path):
            if default is not None:
                return default
            raise FileNotFoundError(path)
        raw = self.read_text(path)
        return json.loads(raw)

    def write_json_atomic(self, path: str, obj: Any) -> None:
        text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
        self.write_text_atomic(path, text)

    def sha256_file(self, path: str) -> str:
        if not self.is_remote:
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
            return h.hexdigest()

        py = (
            "import hashlib,sys;"
            "h=hashlib.sha256();"
            "f=open(sys.argv[1],'rb');"
            "exec('while True:\\n c=f.read(65536)\\n if not c: break\\n h.update(c)');"
            "f.close();print(h.hexdigest())"
        )
        res = self.run_shell(
            "python3 -c {} {}".format(shlex.quote(py), shlex.quote(path)),
            timeout=30,
        )
        if res.returncode != 0:
            raise RuntimeError(
                "Failed to hash remote file {}: {}".format(path, res.stderr.strip())
            )
        return res.stdout.strip().splitlines()[-1].strip()

    def list_dir(self, path: str) -> List[str]:
        if not self.is_remote:
            if not os.path.isdir(path):
                return []
            return sorted(os.listdir(path))
        res = self.run_shell(
            "test -d {p} && ls -1 {p} || true".format(p=shlex.quote(path)),
            timeout=20,
        )
        if res.returncode != 0:
            return []
        return sorted([line.strip() for line in res.stdout.splitlines() if line.strip()])

    def mirror_local_dir_to_nas(self, local_dir: str, nas_dst: str) -> None:
        """Mirror a tiny skill/scripts directory (e.g. ~60 KB) onto NAS so remote Linux Codex can run it directly."""
        local_dir = os.path.abspath(local_dir)
        if not os.path.isdir(local_dir):
            raise FileNotFoundError("Local directory not found: {}".format(local_dir))
        if not self.is_remote:
            if os.path.abspath(nas_dst) == local_dir:
                return
            cmd = "mkdir -p {dst} && cp -R {src}/. {dst}/".format(
                src=shlex.quote(local_dir), dst=shlex.quote(nas_dst)
            )
            res = self.run_shell(cmd, timeout=30)
            if res.returncode != 0:
                raise RuntimeError("Local mirror failed: {}".format(res.stderr.strip()))
            return

        # Stream tar archive over SSH stdin directly onto NAS (zero intermediate files on Mac)
        srv, ssh_opts = self._ensure_server()
        tar_env = dict(os.environ)
        tar_env["COPYFILE_DISABLE"] = "1"
        tar_proc = subprocess.Popen(
            ["tar", "--exclude=__pycache__", "--exclude=*.pyc", "--exclude=.DS_Store", "-cf", "-", "-C", local_dir, "."],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=tar_env,
        )
        remote_cmd = "mkdir -p {dst} && tar -xf - -C {dst}".format(
            dst=shlex.quote(nas_dst)
        )
        ssh_cmd = build_ssh_cmd(srv, "bash -lc {}".format(shlex.quote(remote_cmd)), ssh_opts)
        ssh_proc = subprocess.Popen(
            ssh_cmd,
            stdin=tar_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if tar_proc.stdout is not None:
            tar_proc.stdout.close()
        out_b, err_b = ssh_proc.communicate(timeout=60)
        tar_err_b = tar_proc.stderr.read() if tar_proc.stderr else b""
        tar_rc = tar_proc.wait(timeout=15)
        if tar_rc != 0 or ssh_proc.returncode != 0:
            raise RuntimeError(
                "Failed mirroring {} -> NAS {}: tar_rc={} ssh_rc={} err={} {}".format(
                    local_dir,
                    nas_dst,
                    tar_rc,
                    ssh_proc.returncode,
                    tar_err_b.decode("utf-8", errors="replace").strip(),
                    err_b.decode("utf-8", errors="replace").strip(),
                )
            )
