"""Deterministic source, runtime, invocation, and file-artifact provenance.

The helpers hash the source snapshot itself, not only ``git HEAD``, so a run
launched from a worktree with uncommitted changes is still identified exactly.
Generated outputs are excluded by limiting the snapshot to the declared
source/config roots.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch


PROVENANCE_CONTRACT_VERSION = 1
TENSOR_STATE_CONTRACT_VERSION = 1
EMA_PARAMETER_POLICY = "trainable_ema_frozen_exact_copy_v1"
DEFAULT_SOURCE_ROOTS = ("backbones", "experiments/imitation")
SOURCE_SUFFIXES = (
    ".c",
    ".cc",
    ".cpp",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".json",
    ".py",
    ".sh",
    ".so",
    ".service",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
)
EXCLUDED_SOURCE_PARTS = frozenset({
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
})
RUNTIME_PACKAGES = (
    "diffusers",
    "huggingface-hub",
    "numpy",
    "safetensors",
    "torch",
    "torchvision",
    "transformers",
    "xformers",
)
NUMERICS_ENVIRONMENT_KEYS = (
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "MKL_CBWR",
    "OPENBLAS_NUM_THREADS",
    "CUBLASLT_WORKSPACE_SIZE",
    "PYTORCH_CUDA_ALLOC_CONF",
)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_state_dict_provenance(state_dict) -> dict[str, Any]:
    """Bind the exact dense tensor bytes loaded into a module.

    A package/source revision does not identify mutable model-weight caches.  This
    contract hashes ordered keys, dtypes, shapes, and raw tensor bytes after moving
    them to a portable contiguous CPU representation.  It therefore records what
    was actually initialized, independent of the checkpoint container format or
    cache path.
    """
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("tensor state dict must be a non-empty mapping")

    digest = hashlib.sha256(b"tensor-state-dict-v1\0")
    tensor_count = 0
    numel = 0

    def update_field(value: bytes):
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)

    if not all(isinstance(key, str) for key in state_dict):
        raise ValueError(
            "tensor state dict must contain only string keys and tensors")

    for key in sorted(state_dict):
        value = state_dict[key]
        if not torch.is_tensor(value):
            raise ValueError(
                "tensor state dict must contain only string keys and tensors")
        tensor = value.detach().cpu().contiguous()
        update_field(key.encode("utf-8"))
        update_field(str(tensor.dtype).encode("ascii"))
        update_field(canonical_json(list(tensor.shape)).encode("ascii"))
        # Viewing as bytes supports every dense torch dtype, including bfloat16,
        # without a lossy conversion through NumPy's numerical dtype system.
        # Flatten first because PyTorch cannot reinterpret a scalar (0-D) tensor
        # as a dtype with a different element width.
        update_field(
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C"))
        tensor_count += 1
        numel += tensor.numel()

    return {
        "tensor_state_contract_version": TENSOR_STATE_CONTRACT_VERSION,
        "sha256": digest.hexdigest(),
        "tensor_count": tensor_count,
        "numel": numel,
    }


def file_artifact_provenance(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    """Bind the exact bytes read from a mutable local artifact path."""
    if path is None:
        return {"path": None, "sha256": None, "size_bytes": None}
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"artifact is not a regular file: {resolved}")
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def directory_artifact_provenance(
        root: str | os.PathLike[str]) -> dict[str, Any]:
    """Bind every non-bytecode file in an imported package directory."""
    raw_root = Path(root).expanduser()
    if raw_root.is_symlink():
        raise ValueError(f"artifact tree root is a symlink: {raw_root}")
    resolved = raw_root.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"artifact tree root is not a directory: {resolved}")
    files = []
    for path in resolved.rglob("*"):
        relative = path.relative_to(resolved)
        if "__pycache__" in relative.parts or path.suffix in (".pyc", ".pyo"):
            continue
        if path.is_symlink():
            raise ValueError(f"artifact tree contains a symlink: {path}")
        if path.is_file():
            files.append(path)
    files.sort(key=lambda path: path.relative_to(resolved).as_posix())
    manifest = {
        path.relative_to(resolved).as_posix(): {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in files
    }
    return {
        "root": str(resolved),
        "file_count": len(manifest),
        "tree_sha256": canonical_json_sha256(manifest),
        "files": manifest,
    }


def _source_files(
        repo_root: Path, source_roots: Sequence[str],
        suffixes: Iterable[str],
) -> list[Path]:
    allowed = frozenset(suffixes)
    files: set[Path] = set()
    for relative_root in source_roots:
        root = repo_root / relative_root
        if not root.exists():
            continue
        candidates = (root,) if root.is_file() else root.rglob("*")
        for path in candidates:
            if not path.is_file() or path.suffix not in allowed:
                continue
            relative = path.relative_to(repo_root)
            if EXCLUDED_SOURCE_PARTS.intersection(relative.parts):
                continue
            files.add(path)
    return sorted(files, key=lambda path: path.relative_to(repo_root).as_posix())


def _run_git(repo_root: Path, args: Sequence[str], *, binary: bool = False):
    try:
        result = subprocess.run(
            ["git", *args], cwd=repo_root, check=True, capture_output=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout if binary else result.stdout.decode("utf-8", errors="strict").strip()


def source_worktree_provenance(
        repo_root: str | os.PathLike[str], *,
        source_roots: Sequence[str] = DEFAULT_SOURCE_ROOTS,
        suffixes: Sequence[str] = SOURCE_SUFFIXES,
) -> dict[str, Any]:
    """Hash HEAD, the tracked diff, and every relevant source/config file."""
    root = Path(repo_root).expanduser().resolve(strict=True)
    files = _source_files(root, source_roots, suffixes)
    manifest = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in files
    }
    manifest_digest = canonical_json_sha256(manifest)
    head = _run_git(root, ("rev-parse", "HEAD"))
    git_args = tuple(source_roots)
    tracked_diff = _run_git(
        root, ("diff", "--binary", "--no-ext-diff", "HEAD", "--", *git_args),
        binary=True,
    )
    status = _run_git(
        root, ("status", "--porcelain=v1", "--untracked-files=all", "--", *git_args),
    )
    untracked_text = _run_git(
        root, ("ls-files", "--others", "--exclude-standard", "--", *git_args),
    )
    untracked_paths = [] if not untracked_text else untracked_text.splitlines()
    untracked_manifest = {
        relative: manifest[relative]
        for relative in sorted(untracked_paths)
        if relative in manifest
    }
    tracked_diff_sha = None if tracked_diff is None else hashlib.sha256(
        b"rodrigues-network-git-diff-v1\0" + tracked_diff).hexdigest()
    status_sha = None if status is None else hashlib.sha256(
        ("rodrigues-network-git-status-v1\0" + status).encode("utf-8")
    ).hexdigest()
    return {
        "source_provenance_contract_version": PROVENANCE_CONTRACT_VERSION,
        "repo_root": str(root),
        "git_head": head,
        "git_dirty": bool(status),
        "git_status_sha256": status_sha,
        "tracked_diff_sha256": tracked_diff_sha,
        "source_snapshot_sha256": manifest_digest,
        "source_file_count": len(manifest),
        "source_roots": list(source_roots),
        "source_suffixes": list(suffixes),
        "source_files_sha256": manifest,
        "untracked_source_files_sha256": untracked_manifest,
    }


def environment_distribution_versions() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return physical environment distributions, excluding import-time vendors."""
    distribution_roots = sorted({
        str(Path(sysconfig.get_path(name)).resolve(strict=True))
        for name in ("purelib", "platlib")
    })
    raw_versions: dict[str, set[str]] = defaultdict(set)
    canonical_versions: dict[str, set[str]] = defaultdict(set)
    for distribution in importlib.metadata.distributions(
            path=distribution_roots):
        name = distribution.metadata.get("Name")
        if name:
            raw_name = name.lower()
            canonical_name = re.sub(r"[-_.]+", "-", raw_name)
            version = distribution.version
            raw_versions[raw_name].add(version)
            canonical_versions[canonical_name].add(version)
    def collapse(values: dict[str, set[str]]) -> dict[str, Any]:
        result = {}
        for name, versions in values.items():
            ordered = sorted(versions)
            result[name] = ordered[0] if len(ordered) == 1 else ordered
        return result
    all_packages = collapse(raw_versions)
    canonical_packages = collapse(canonical_versions)
    return all_packages, canonical_packages


def runtime_environment_provenance(
        *, bind_screw_extension: bool = False) -> dict[str, Any]:
    # Scan only the interpreter environment's physical site-packages roots.
    # A model import may install metadata finders for vendored distributions
    # (notably setuptools' older packaging/typing dependencies); an unrestricted
    # ``distributions()`` call would then report different packages before and
    # after DINO/model construction even though the environment did not change.
    all_packages, canonical_packages = environment_distribution_versions()
    packages = {}
    for package in RUNTIME_PACKAGES:
        value = canonical_packages.get(
            re.sub(r"[-_.]+", "-", package.lower()))
        if isinstance(value, list):
            raise ValueError(
                f"runtime package has multiple installed versions: "
                f"{package}={value}")
        packages[package] = value

    nvidia_smi_path = shutil.which("nvidia-smi")
    nvidia_smi = Path(nvidia_smi_path).resolve() if nvidia_smi_path else None
    gpu_query: list[str] = []
    if nvidia_smi is not None:
        try:
            gpu_query = subprocess.run(
                [str(nvidia_smi),
                 "--query-gpu=driver_version,name,uuid,compute_cap",
                 "--format=csv,noheader,nounits"],
                check=True, capture_output=True, text=True, timeout=30,
            ).stdout.splitlines()
        except (subprocess.SubprocessError, OSError):
            gpu_query = []
    environment_prefix = Path(sys.executable).resolve(strict=True).parent.parent
    conda_candidate = os.environ.get("CONDA_EXE") or shutil.which("conda")
    conda_executable = Path(conda_candidate).resolve() if conda_candidate else None
    conda_explicit = None
    if conda_executable is not None and conda_executable.is_file():
        try:
            conda_explicit = subprocess.run(
                [str(conda_executable), "list", "--explicit", "--prefix",
                 str(environment_prefix)],
                check=True, capture_output=True, text=True, timeout=60,
            ).stdout
        except (subprocess.SubprocessError, OSError):
            conda_explicit = None
    torch_c = Path(torch._C.__file__).resolve(strict=True)
    python_executable = Path(sys.executable).resolve(strict=True)
    diffusers_module = importlib.import_module("diffusers")
    diffusers_file = Path(diffusers_module.__file__).expanduser()
    if diffusers_file.is_symlink():
        raise ValueError(f"imported diffusers module is a symlink: {diffusers_file}")
    diffusers_file = diffusers_file.resolve(strict=True)
    relevant_environment = {
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "CUDA_HOME": os.environ.get("CUDA_HOME"),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "SCREW_FAST_MATH": os.environ.get("SCREW_FAST_MATH", "1"),
        "SCREW_FWD_THREADS": os.environ.get("SCREW_FWD_THREADS"),
        "SCREW_BWD_THREADS": os.environ.get("SCREW_BWD_THREADS"),
        "SCREW_TILED_THREADS": os.environ.get("SCREW_TILED_THREADS"),
        "SCREW_TILED_FWD_BB": os.environ.get("SCREW_TILED_FWD_BB"),
        "SCREW_TILED_BWD_BB": os.environ.get("SCREW_TILED_BWD_BB"),
        "SCREW_TILED_SCRATCH_MB": os.environ.get("SCREW_TILED_SCRATCH_MB"),
        "FORCE_CUDA": os.environ.get("FORCE_CUDA"),
            "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST"),
            "TORCH_EXTENSIONS_DIR": os.environ.get("TORCH_EXTENSIONS_DIR"),
            "TORCH_HOME": os.environ.get("TORCH_HOME"),
    }
    relevant_environment.update({
        key: os.environ.get(key) for key in NUMERICS_ENVIRONMENT_KEYS})
    environment = {
        "environment_provenance_contract_version": PROVENANCE_CONTRACT_VERSION,
        "python": sys.version,
        "python_executable": str(python_executable),
        "python_executable_sha256": sha256_file(python_executable),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "all_packages": all_packages,
        "diffusers_source": {
            "module_file": file_artifact_provenance(diffusers_file),
            "package_tree": directory_artifact_provenance(
                diffusers_file.parent),
        },
        "conda_explicit_sha256": (
            hashlib.sha256(conda_explicit.encode("utf-8")).hexdigest()
            if conda_explicit is not None else None),
        "torch_c_artifact": {
            "path": str(torch_c),
            "sha256": sha256_file(torch_c),
            "size_bytes": torch_c.stat().st_size,
        },
        "nvidia_smi": (
            {
                "path": str(nvidia_smi),
                "sha256": sha256_file(nvidia_smi),
                "gpu_query": sorted(gpu_query),
            }
            if nvidia_smi is not None and nvidia_smi.is_file() else None),
        "torch_git_version": torch.version.git_version,
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_devices": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
        "relevant_environment": relevant_environment,
    }
    torch_home_raw = os.environ.get("TORCH_HOME")
    if torch_home_raw:
        torch_home = Path(torch_home_raw).expanduser().resolve()
        hub = torch_home / "hub"
        pinned_dino = hub / (
            "facebookresearch_dinov2_"
            "7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c")
        checkpoint = hub / "checkpoints" / "dinov2_vits14_pretrain.pth"
        roots = (pinned_dino, checkpoint)
        files: list[Path] = []
        missing_roots: list[str] = []
        for root in roots:
            if root.is_symlink():
                raise ValueError(
                    f"pinned DINOv2 hub snapshot is a symlink: {root}")
            if root.is_file():
                files.append(root)
            elif root.is_dir():
                for path in root.rglob("*"):
                    if path.is_symlink():
                        raise ValueError(
                            f"pinned DINOv2 hub snapshot contains a symlink: "
                            f"{path}")
                    if path.is_file():
                        files.append(path)
            else:
                # Absent snapshot (e.g. a first DINOv2 run that has not yet
                # downloaded DINOv2, or a UNet/Rodrigues run that never will):
                # record the absence rather than refusing to train.
                missing_roots.append(str(root))
        hub_manifest = {
            path.relative_to(torch_home).as_posix(): {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(
                files, key=lambda value: value.relative_to(torch_home).as_posix())
        }
        environment["torch_hub"] = {
            "root": str(torch_home),
            "missing_pinned_snapshot_roots": missing_roots or None,
            "file_count": len(hub_manifest),
            "tree_sha256": canonical_json_sha256(hub_manifest),
            "files": hub_manifest,
        }
    else:
        environment["torch_hub"] = None
    if bind_screw_extension:
        # The screw operator falls back to torch's external JIT cache when no
        # in-tree screw_transform._C is installed. Bind the actual shared object
        # loaded into this process; source hashes alone do not identify that cache.
        from backbones.bsp.operators.screw import _get_ext

        extension = _get_ext()
        extension_path = Path(extension.__file__).resolve(strict=True)
        environment["screw_extension"] = {
            "module": extension.__name__,
            "path": str(extension_path),
            "sha256": sha256_file(extension_path),
            "size_bytes": extension_path.stat().st_size,
        }
    else:
        environment["screw_extension"] = None
    environment["environment_sha256"] = canonical_json_sha256(environment)
    return environment


def invocation_provenance(argv: Sequence[str]) -> dict[str, Any]:
    """Record a secret-free CLI invocation (these tools expose no token flags)."""
    values = [str(value) for value in argv]
    return {
        "argv": values,
        "argv_sha256": canonical_json_sha256(values),
    }
