from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import uuid
from typing import Any

import numpy as np

from wsp.backends.base import StudentBackend


_WRITER_IMAGE = "wsp-studio-writer:local"

_PRELUDE = '''
import json
import os
import numpy as np

_BASE_DIR = "/wsp/weights_base"
_EDITED_DIR = "/wsp/edited"
_INDEX_PATH = "/wsp/weight_index.json"

with open(_INDEX_PATH, "r", encoding="utf-8") as _f:
    _WEIGHT_INDEX = json.load(_f)

def list_weights():
    """Return dict of tensor_name -> metadata (shape, dtype, size, min, max, mean, std)."""
    return _WEIGHT_INDEX

def _safe_file(name: str) -> str:
    if name not in _WEIGHT_INDEX:
        raise KeyError(f"Unknown weight tensor: {name!r}. Call list_weights() to see valid names.")
    return _WEIGHT_INDEX[name]["file"]

def load_weight(name: str, edited: bool = True) -> np.ndarray:
    """Load a weight tensor as a numpy array (reads edited version if present, else base)."""
    fname = _safe_file(name)
    edited_path = os.path.join(_EDITED_DIR, fname)
    base_path = os.path.join(_BASE_DIR, fname)
    path = edited_path if (edited and os.path.exists(edited_path)) else base_path
    return np.load(path).copy()

def save_edit(name: str, arr: np.ndarray) -> str:
    """Save an edited weight tensor to the sandbox edited/ directory."""
    fname = _safe_file(name)
    expected_shape = tuple(_WEIGHT_INDEX[name]["shape"])
    arr = np.asarray(arr)
    if arr.shape != expected_shape:
        raise ValueError(f"Shape mismatch for {name}: expected {expected_shape}, got {arr.shape}")
    os.makedirs(_EDITED_DIR, exist_ok=True)
    out_path = os.path.join(_EDITED_DIR, fname)
    np.save(out_path, arr)
    return f"Saved edit for {name} ({arr.size} entries) -> edited/{fname}"

def reset_edits() -> str:
    """Remove all pending edits and revert to base weights."""
    for f in os.listdir(_EDITED_DIR):
        if f.endswith(".npy"):
            os.remove(os.path.join(_EDITED_DIR, f))
    return "All edits reset to base weights."

def load_act(path: str) -> np.ndarray:
    """Load a captured activation .npy file from the sandbox."""
    return np.load(os.path.join("/wsp/activations", path))

def save_note(text: str) -> None:
    with open("/scratch/notes.md", "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\\n")
'''


class SandboxedKernel:
    """Run writer turns in a Linux container with only run-specific mounts."""

    def __init__(self, backend: StudentBackend, run_dir: str, timeout_sec: int = 60) -> None:
        self.backend = backend
        self.run_dir = os.path.abspath(run_dir)
        self.work_dir = os.path.join(self.run_dir, "work")
        self.base_dir = os.path.join(self.run_dir, "weights_base")
        self.activations_dir = os.path.join(self.run_dir, "activations")
        self.edited_dir = os.path.join(self.run_dir, "edited")
        self.best_dir = os.path.join(self.run_dir, "best")
        self.index_path = os.path.join(self.run_dir, "weight_index.json")
        self.timeout_sec = timeout_sec
        self.weight_index: dict[str, dict[str, Any]] = {}
        self._init_workspace()

    def _init_workspace(self) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        with os.scandir(self.run_dir) as entries:
            if next(entries, None) is not None:
                raise ValueError(f"Run directory is not empty: {self.run_dir}. Choose a fresh directory.")
        try:
            os.mkdir(self.work_dir)
        except FileExistsError as exc:
            raise ValueError(f"Run directory is already in use: {self.run_dir}. Choose a fresh directory.") from exc
        for directory in (self.base_dir, self.activations_dir, self.edited_dir, self.best_dir):
            os.mkdir(directory)

        self.backend.reset_edits()
        for idx, info in enumerate(self.backend.list_tensors()):
            fname = f"w_{idx:04d}.npy"
            arr = self.backend.get_tensor(info.name, edited=False)
            np.save(os.path.join(self.base_dir, fname), arr)
            self.weight_index[info.name] = {
                "file": fname,
                "shape": info.shape,
                "dtype": info.dtype,
                "size": info.size,
                "min": round(info.min, 6),
                "max": round(info.max, 6),
                "mean": round(info.mean, 6),
                "std": round(info.std, 6),
            }

        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self.weight_index, f, indent=2)

    def snapshot_best(self) -> None:
        """Copy current edited/ weights into best/."""
        for f in os.listdir(self.best_dir):
            os.remove(os.path.join(self.best_dir, f))
        for f in os.listdir(self.edited_dir):
            if f.endswith(".npy"):
                shutil.copy2(os.path.join(self.edited_dir, f), os.path.join(self.best_dir, f))

    def restore_best_to_backend(self) -> None:
        """Load best/ snapshot back into the StudentBackend."""
        self.backend.reset_edits()
        for name, meta in self.weight_index.items():
            best_path = os.path.join(self.best_dir, meta["file"])
            if os.path.exists(best_path):
                self.backend.apply_edit(name, np.load(best_path))

    def sync_edited_to_backend(self) -> list[str]:
        """Push all .npy files in edited/ into StudentBackend.edited_model."""
        self.backend.reset_edits()
        applied: list[str] = []
        for name, meta in self.weight_index.items():
            edit_path = os.path.join(self.edited_dir, meta["file"])
            if os.path.exists(edit_path):
                self.backend.apply_edit(name, np.load(edit_path))
                applied.append(name)
        return applied

    def run_python(self, code: str, timeout_sec: float | None = None) -> str:
        """Execute a writer turn and import edits only after a successful exit."""
        # Guardrail: forbid gradient-descent / optimizer training loops
        forbidden = [".backward(", "torch.optim", "SFTTrainer", "Adam(", "SGD("]
        for tok in forbidden:
            if tok in code:
                return f"ERROR: Gradient-based training ({tok}) is forbidden in Weight-Space Programming."

        timeout = self.timeout_sec if timeout_sec is None else min(self.timeout_sec, timeout_sec)
        with tempfile.TemporaryDirectory(dir=self.run_dir) as candidate_dir:
            for meta in self.weight_index.values():
                source = os.path.join(self.edited_dir, meta["file"])
                if os.path.isfile(source):
                    shutil.copyfile(source, os.path.join(candidate_dir, meta["file"]))

            name = "wsp-writer-" + uuid.uuid4().hex
            try:
                proc = self._run_container(name, candidate_dir, code, timeout)
            except FileNotFoundError as exc:
                raise RuntimeError("Docker is required for writer Python turns.") from exc
            except subprocess.TimeoutExpired:
                cleanup = subprocess.run(
                    ["docker", "rm", "--force", name],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if cleanup.returncode and "No such container" not in cleanup.stderr:
                    raise RuntimeError(f"Could not stop the writer container: {cleanup.stderr.strip()}")
                return f"ERROR: Python execution timed out after {timeout:.2f}s."
            if proc.returncode == 125:
                raise RuntimeError(f"Could not start the writer container: {proc.stderr.strip()}")

            applied = []
            if proc.returncode == 0:
                try:
                    self._accept_edits(candidate_dir)
                except (OSError, ValueError) as exc:
                    return f"ERROR: Writer edits were rejected: {exc}"
                applied = self.sync_edited_to_backend()

        out_parts = []
        if proc.stdout.strip():
            out_parts.append(proc.stdout.strip())
        if proc.stderr.strip():
            out_parts.append(f"STDERR:\n{proc.stderr.strip()}")
        if applied:
            out_parts.append(f"[Synced {len(applied)} edited tensor(s) to student: {applied}]")
        if proc.returncode != 0:
            out_parts.append(f"[Exit code: {proc.returncode}]")
        return "\n".join(out_parts) if out_parts else "(no output)"

    def _run_container(
        self, name: str, candidate_dir: str, code: str, timeout_sec: float
    ) -> subprocess.CompletedProcess[str]:
        user = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "65534:65534"
        cmd = [
            "docker", "run", "--rm", "--interactive", "--name", name, "--pull", "never",
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", user,
            "--memory", "4g", "--memory-swap", "4g", "--cpus", "2", "--pids-limit", "64",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--workdir", "/scratch", "--env", "HOME=/scratch", "--env", "OPENBLAS_NUM_THREADS=1",
        ]
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY"):
            cmd.extend(["--env", f"{key}=", "--env", f"{key.lower()}="])
        for source, target, read_only in (
            (self.work_dir, "/scratch", False),
            (self.base_dir, "/wsp/weights_base", True),
            (self.activations_dir, "/wsp/activations", True),
            (self.index_path, "/wsp/weight_index.json", True),
            (candidate_dir, "/wsp/edited", False),
        ):
            cmd.extend(["--mount", f'type=bind,"source={source}",target={target}' + (",readonly" if read_only else "")])
        cmd.extend([_WRITER_IMAGE, "python", "-I", "-"])
        return subprocess.run(
            cmd,
            input=_PRELUDE + "\n\n" + code + "\n",
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )

    def _accept_edits(self, candidate_dir: str) -> None:
        valid_files = set()
        for meta in self.weight_index.values():
            filename = meta["file"]
            path = os.path.join(candidate_dir, filename)
            try:
                info = os.lstat(path)
            except FileNotFoundError:
                continue
            reparse_point = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            if not stat.S_ISREG(info.st_mode) or reparse_point or info.st_nlink != 1:
                raise ValueError(f"{filename} must be a regular file")
            if info.st_size > meta["size"] * 16 + 10_240:
                raise ValueError(f"{filename} is too large for its tensor")
            arr = np.load(path, allow_pickle=False, mmap_mode="r")
            if not isinstance(arr, np.ndarray):
                arr.close()
                raise ValueError(f"{filename} must be a NumPy array")
            if arr.shape != tuple(meta["shape"]) or arr.dtype.kind not in "biufc":
                raise ValueError(f"{filename} has an invalid shape or dtype")
            del arr
            valid_files.add(filename)

        for meta in self.weight_index.values():
            filename = meta["file"]
            destination = os.path.join(self.edited_dir, filename)
            if filename in valid_files:
                os.replace(os.path.join(candidate_dir, filename), destination)
            elif os.path.exists(destination):
                os.remove(destination)
