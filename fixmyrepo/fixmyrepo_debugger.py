"""
Autonomous Debug Loop for LigandMPNN - Modal Sandbox Edition.

Uses Claude Agent SDK to automatically fix errors until prediction succeeds.

┌─────────────────────────────────────────────────────────────────────────────┐
│ TWO-LEVEL ERROR HANDLING:                                                    │
│ 1. Runtime errors (code bugs) → Claude fixes code → re-run in same sandbox  │
│ 2. Environment errors (CANNOT_FIX) → Claude fixes THIS file → full rebuild  │
└─────────────────────────────────────────────────────────────────────────────┘

Usage:
    uv run python fixmyrepo_debugger.py \
        --pdb_path inputs/1BC8.pdb \
        --out_folder outputs

Requirements:
    uv add modal claude-agent-sdk
"""

import modal
import asyncio
import argparse
import sys
import subprocess
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, ResultMessage, AssistantMessage, TextBlock


# CONFIGURATION - Auto-generated from repository analysis

APP_NAME = "ligandmpnn-autonomous"
REPO_NAME = "LigandMPNN"

WORKING_DIR = "/root/LigandMPNN"

MAX_RETRIES = 10

# GPU configuration
GPU_REQUIRED = True  # Set to False for CPU-only repos

GPU_TYPE = "T4"


# Timeout configuration (in seconds)
SANDBOX_TIMEOUT_MINUTES = 60  # Default: 60
PREDICTION_TIMEOUT_SECONDS = 1800  # Default: 1800

# Checkpoint configuration
CHECKPOINT_URL = "https://files.ipd.uw.edu/pub/ligandmpnn/{}.pt"
CHECKPOINT_NAMES = [
    "proteinmpnn_v_48_002",
    "proteinmpnn_v_48_010",
    "proteinmpnn_v_48_020",
    "proteinmpnn_v_48_030",
    "ligandmpnn_v_32_005_25",
    "ligandmpnn_v_32_010_25",
    "ligandmpnn_v_32_020_25",
    "ligandmpnn_v_32_030_25",
    "per_residue_label_membrane_mpnn_v_48_020",
    "global_label_membrane_mpnn_v_48_020",
    "solublempnn_v_48_002",
    "solublempnn_v_48_010",
    "solublempnn_v_48_020",
    "solublempnn_v_48_030",
    "ligandmpnn_sc_v_32_002_16"
]  # Valid checkpoint options
DEFAULT_CHECKPOINT = "proteinmpnn_v_48_020"
CHECKPOINT_EXTENSION = ".pt"  # e.g., ".ckpt", ".pt", ".pth", or ""
CHECKPOINT_AUTO_DOWNLOAD = False  # True if framework downloads weights automatically (ColabFold, HuggingFace, etc.)

# File sync configuration
EXCLUDE_PATTERNS = [".git", "__pycache__", "*.pyc", ".venv", "venv", ".pytest_cache"]
SYNC_PATTERNS = ["**/*.py", "*.yaml", "*.toml", "inputs/*.pdb", "inputs/*.json"]

# Optional parameters (set to None if not used by this repo)
HAS_N_SAMPLES = False  # Whether the model accepts n_samples parameter


# SETUP METHOD CONFIGURATION (NEW - handles diverse repo patterns)
# Setup method determines how the environment is built:
#   - docker: Use pre-built Docker image (FASTEST & PREFERRED - use when docker_image is set)
#   - deprecated: Repo is deprecated, error with redirect
#   - external_docs: Setup info at external URL
#   - setup_script: Run setup.sh or install.sh
#   - conda_env_yaml: Use environment.yaml file
#   - conda_requirements: conda create + pip install -r requirements.txt
#   - pip_install: Simple pip install

SETUP_METHOD = "conda_requirements"

# Optional: Command to install repo itself (e.g., "pip install -e .[cuda]")
REPO_INSTALL_CMD = None  # None or "pip install -e ."

# Optional: Command to download checkpoints
CHECKPOINT_DOWNLOAD_CMD = "bash get_model_params.sh ./model_params"  # None or "bash get_model_params.sh ./model_params"

# Optional: Special pip commands with flags (e.g., PyTorch Geometric)
SPECIAL_PIP_COMMANDS = ["pip install triton==2.2.0 --no-build-isolation"]  # [] or ["pip install pyg_lib -f https://..."]

# Conda packages that uv/pip MUST NOT upgrade (prevents ABI conflicts)
# These will be pinned via --constraint when running uv pip install
CONDA_PROTECTED = ["torch", "numpy", "scipy"]  # e.g., ["torch", "numpy", "scipy"]

# ─── Legacy/Fallback Configuration ───
# These are used when SETUP_METHOD is conda_requirements or pip_install


USE_PREBUILT_IMAGE = False
DOCKER_IMAGE = None

# Conda packages (scientific/compiled - need conda for prebuilt binaries)
CONDA_PACKAGES = [
    "python=3.11",
    "pytorch==2.2.1",
    "pytorch-cuda=12.1",
    "numpy==1.23.5",
    "scipy==1.12.0",
    "biopython==1.79"
]

# Pip packages (installed via uv for speed)
PIP_PACKAGES = [
    "ProDy==2.4.1",
    "filelock==3.13.1",
    "fsspec==2024.3.1",
    "Jinja2==3.1.3",
    "MarkupSafe==2.1.5",
    "mpmath==1.3.0",
    "networkx==3.2.1",
    "pyparsing==3.1.1",
    "sympy==1.12",
    "typing_extensions==4.10.0",
    "ml-collections==0.1.1",
    "dm-tree==0.1.8"
]

# Conda channels
CONDA_CHANNELS = "pytorch nvidia conda-forge"


# PREDICTION COMMAND TEMPLATE
# NOTE ON TEMPLATE SYNTAX:
#   - {{PREDICTION_CMD}} is a Jinja2 variable (replaced during template rendering)
#   - The PREDICTION_CMD VALUE contains Python format strings like {protein}, {checkpoint}
#   - These Python format strings are filled at RUNTIME by run_prediction()
#
# Example: If PREDICTION_CMD = "python run.py --input {protein} --ckpt {checkpoint}"
#   - Jinja2 replaces {{PREDICTION_CMD}} with the literal string
#   - At runtime, .format(protein="/path/to/file", checkpoint="/path/to/ckpt") fills values
#
# Checkpoint placeholders available at runtime:
#   - {checkpoint} → Full path (e.g., "/root/weights/v_48_020.pt")
#   - {checkpoint_name} → Just the name/stem (e.g., "v_48_020")
# Use {checkpoint_name} for repos where the script builds the path internally
#
# OUTPUT ENABLE FLAGS:
#   - Some outputs require CLI flags to be enabled (e.g., --save_score 1)
#   - These are collected from OUTPUTS[].enable_flag and appended to the command
#   - Empty enable_flags are skipped (output is always produced)
PREDICTION_CMD = """python run.py --pdb_path {pdb_path} --out_folder {out_folder}"""

# Repository-specific notes for Claude (helps Claude understand repo quirks)
REPO_NOTES = """
LigandMPNN is a protein design tool that generates protein sequences for given structures.
- Checkpoint files are stored in ./model_params/ directory
- The checkpoint download script (get_model_params.sh) downloads all checkpoints at once
- Output directories are created automatically by the tool
- Common outputs: sequences (.fa), backbones (.pdb), packed structures (.pdb), stats (.pt)
"""


# CLI MANIFEST (backup for automated arg parsing)
# This JSON defines the CLI structure. Used as fallback if --help parsing fails.
# Format: Single-line JSON comment for safe parsing with json.loads()
#
# FIXMYREPO_CLI: {"positional_args": [], "flag_args": {"pdb_path": "--pdb_path", "out_folder": "--out_folder"}, "defaults": {"checkpoint": "proteinmpnn_v_48_020", "output": "output"}}
#


# DATA STRUCTURES

@dataclass
class PredictionResult:
    """Result of a prediction run."""
    success: bool
    stdout: str
    stderr: str
    returncode: int


@dataclass
class InputFile:
    """Definition of an input file."""
    name: str
    local_path: Path
    remote_path: str


# MODAL SANDBOX MANAGER

class ModalSandboxManager:
    """
    Manages a long-lived Modal sandbox for iterative debugging.

    Key features:
    - Keeps sandbox alive between prediction attempts (no rebuild per retry)
    - Syncs local code changes into running sandbox
    - Handles checkpoint downloading and caching
    - Supports both pre-built Docker images and from-scratch builds
    """

    def __init__(self):
        self.app = modal.App.lookup(APP_NAME, create_if_missing=True)
        self.local_dir = Path(__file__).parent.parent.resolve()  # Go up from fixmyrepo/ to repo root
        self.sandbox = None
        self.python_cmd = None  # Detected after sandbox creation by _detect_python()
        self._synced_hashes: dict[str, str] = {}
        # For discovery-based output download
        self._last_remote_inputs: Dict[str, str] = {}
        self._last_output_name: str = ""
        self._populate_initial_hashes()  # Pre-populate so sync only uploads edited files
        self._build_image()
        self.volume = modal.Volume.from_name(f"{APP_NAME}-data", create_if_missing=True)
        self.cache_volume = modal.Volume.from_name("fixmyrepo-cache", create_if_missing=True)

    def _populate_initial_hashes(self):
        """Pre-compute hashes of all syncable files so sync only uploads changed files."""
        import hashlib
        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages'}
        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue
                    self._synced_hashes[str(rel_path)] = hashlib.md5(local_path.read_bytes()).hexdigest()

    def _build_image(self):
        """Build the Modal image based on SETUP_METHOD configuration."""

        # ─── CONDA REQUIREMENTS MODE (Default) ───
        # conda create + pip install -r requirements.txt pattern
        print("Building image with micromamba + uv (conda_requirements mode)...")

        conda_pkgs_str = " ".join(CONDA_PACKAGES) if CONDA_PACKAGES else "python>=3.10"
        pip_pkgs_str = " ".join(f'"{p}"' for p in PIP_PACKAGES) if PIP_PACKAGES else ""
        channels = " ".join(f"-c {c}" for c in CONDA_CHANNELS.split()) if CONDA_CHANNELS else "-c conda-forge"
        special_pip_cmds = SPECIAL_PIP_COMMANDS if SPECIAL_PIP_COMMANDS else []

        self.image = (
            modal.Image.debian_slim()
            .apt_install("curl", "ca-certificates", "git", "wget", "bzip2")
            .run_commands(
                # Install micromamba (fast conda alternative)
                "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr bin/micromamba",
                "micromamba shell init -s bash --root-prefix /opt/conda",
                # Install uv for fast pip installs
                "curl -LsSf https://astral.sh/uv/install.sh | sh",
            )
            .env({
                "MAMBA_ROOT_PREFIX": "/opt/conda",
                "PATH": "/opt/conda/envs/ligandmpnn-autonomous/bin:/opt/conda/bin:/root/.local/bin:$PATH",
                # Use conda's libstdc++ to avoid CXXABI version mismatch
                "LD_LIBRARY_PATH": "/opt/conda/envs/ligandmpnn-autonomous/lib:$LD_LIBRARY_PATH",
                # Redirect caches to /mnt/cache volume (mounting to /cache crashes sandbox)
                "HF_HOME": "/mnt/cache/huggingface",
                "TORCH_HOME": "/mnt/cache/torch",
                "XDG_CACHE_HOME": "/mnt/cache",
            })
            .run_commands(
                # Create conda env with scientific packages
                f"micromamba create -n ligandmpnn-autonomous {channels} -y {conda_pkgs_str}",
            )
        )

        # Install pip packages with conda protection
        if pip_pkgs_str:
            if CONDA_PROTECTED:
                # Generate constraints from conda packages to prevent uv from upgrading them
                protected_pattern = "|".join(f"^{p}" for p in CONDA_PROTECTED)
                self.image = self.image.run_commands(
                    f"micromamba list -n ligandmpnn-autonomous | grep -E '{protected_pattern}' | awk '{{print $1\"==\"$2}}' > /tmp/conda_pins.txt",
                    f"uv pip install --python /opt/conda/envs/ligandmpnn-autonomous/bin/python --constraint /tmp/conda_pins.txt {pip_pkgs_str}",
                )
            else:
                self.image = self.image.run_commands(
                    f"uv pip install --python /opt/conda/envs/ligandmpnn-autonomous/bin/python {pip_pkgs_str}",
                )

        # Add special pip commands (e.g., PyTorch Geometric with -f URL)
        # These typically don't need local files (they install from PyPI with special flags)
        for cmd in special_pip_cmds:
            self.image = self.image.run_commands(cmd)

        # Add code directory and repo install command
        # Modal requires add_local_* to be LAST unless using copy=True
        if REPO_INSTALL_CMD:
            # copy=True required because REPO_INSTALL_CMD needs access to local files
            self.image = self.image.add_local_dir(
                str(self.local_dir),
                WORKING_DIR,
                ignore=EXCLUDE_PATTERNS,
                copy=True,
            ).run_commands(
                f"cd {WORKING_DIR} && {REPO_INSTALL_CMD}"
            )
        else:
            # No REPO_INSTALL_CMD, add_local_dir can be last (fast iteration on local changes)
            self.image = self.image.add_local_dir(
                str(self.local_dir),
                WORKING_DIR,
                ignore=EXCLUDE_PATTERNS,
            )

    # PRE-FLIGHT VERIFICATION (Dec 2025)
    # These methods detect the working Python command and verify the environment
    # after sandbox creation. This prevents "executable 'python' not found" errors
    # that fell through the cracks between meta-loop and internal debug loop.

    def _detect_python(self) -> str:
        """
        Detect the working Python executable in the sandbox.

        Tries multiple Python paths common in Docker/conda environments:
        1. python3 (most common)
        2. python (legacy)
        3. /usr/bin/python3 (absolute path)
        4. /opt/conda/bin/python (conda environments)
        5. Dynamically discovered conda/micromamba environments
        6. micromamba run -n <env> python (micromamba envs)

        For pre-built Docker images (e.g., rbgcsail/diffdock), the environment
        name often matches the repo name in lowercase (e.g., "diffdock").

        Stores result in self.python_cmd for use by _exec_python().
        Raises RuntimeError with INFRASTRUCTURE_ERROR prefix if no Python found.
        """
        # Derive likely environment name from repo name (for pre-built images)
        repo_env_name = REPO_NAME.lower().replace("-", "_").replace(" ", "_")

        python_candidates = [
            "python3",
            "python",
            "/usr/bin/python3",
            "/usr/bin/python",
            "/opt/conda/bin/python",
            "/opt/conda/bin/python3",
            f"/opt/conda/envs/{APP_NAME}/bin/python",
            # For pre-built Docker images (e.g., rbgcsail/diffdock has 'diffdock' env)
            f"/opt/conda/envs/{repo_env_name}/bin/python",
            "/root/.local/bin/python3",
            "/root/.local/bin/python",
        ]

        # Dynamically discover conda/micromamba environments
        discovered_envs = []
        try:
            # Try micromamba env list first (parses output for env names)
            p = self.sandbox.exec("bash", "-c", "micromamba env list 2>/dev/null | grep -E '^[a-zA-Z]' | awk '{print $1}'")
            stdout = p.stdout.read().strip()
            p.wait()
            if p.returncode == 0 and stdout:
                discovered_envs = [e.strip() for e in stdout.split('\n') if e.strip()]
        except Exception:
            pass

        if not discovered_envs:
            try:
                # Fallback: list /opt/conda/envs/ directory
                p = self.sandbox.exec("bash", "-c", "ls /opt/conda/envs/ 2>/dev/null")
                stdout = p.stdout.read().strip()
                p.wait()
                if p.returncode == 0 and stdout:
                    discovered_envs = [e.strip() for e in stdout.split('\n') if e.strip()]
            except Exception:
                pass

        # Add discovered environment paths to candidates
        for env_name in discovered_envs:
            path = f"/opt/conda/envs/{env_name}/bin/python"
            if path not in python_candidates:
                python_candidates.append(path)

        print(f"Python detection: trying {len(python_candidates)} candidates...")

        for cmd in python_candidates:
            try:
                p = self.sandbox.exec("bash", "-c", f"{cmd} --version")
                stdout = p.stdout.read().strip()
                p.wait()
                if p.returncode == 0:
                    print(f"Detected Python: {cmd} ({stdout})")
                    self.python_cmd = cmd
                    return cmd
            except Exception:
                continue

        # Try micromamba run for each discovered environment
        envs_to_try = [APP_NAME, repo_env_name] + discovered_envs
        for env_name in envs_to_try:
            try:
                p = self.sandbox.exec(
                    "bash", "-c",
                    f"micromamba run -n {env_name} python --version"
                )
                stdout = p.stdout.read().strip()
                p.wait()
                if p.returncode == 0:
                    cmd = f"micromamba run -n {env_name} python"
                    print(f"Detected Python: {cmd} ({stdout})")
                    self.python_cmd = cmd
                    return cmd
            except Exception:
                continue

        raise RuntimeError(
            f"INFRASTRUCTURE_ERROR: No Python executable found in sandbox. "
            f"Tried: {python_candidates} and micromamba environments {envs_to_try}. "
            f"Check that the Docker image or conda environment has Python installed."
        )

    def _verify_environment(self) -> None:
        """
        Verify the sandbox environment is properly configured.

        Checks:
        1. Python can import basic modules (sys, os)
        2. Working directory exists and is accessible

        Raises RuntimeError with INFRASTRUCTURE_ERROR prefix on failure.
        """
        # Test basic Python functionality
        test_script = "import sys, os; print(f'Python {sys.version_info.major}.{sys.version_info.minor} OK')"
        try:
            p = self._exec_python("-c", test_script)
            p.wait()
            if p.returncode != 0:
                stderr = p.stderr.read()
                raise RuntimeError(
                    f"INFRASTRUCTURE_ERROR: Python environment check failed. "
                    f"stderr: {stderr}"
                )
            result = p.stdout.read().strip()
            print(f"Environment verified: {result}")
        except Exception as e:
            if "INFRASTRUCTURE_ERROR" in str(e):
                raise
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Failed to verify Python environment: {e}"
            )

        # Verify working directory exists
        p = self.sandbox.exec("bash", "-c", f"test -d {WORKING_DIR} && echo OK || echo MISSING")
        p.wait()
        result = p.stdout.read().strip()
        if result != "OK":
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Working directory {WORKING_DIR} does not exist in sandbox."
            )

    def _exec_python(self, *args) -> "modal.sandbox.ContainerProcess":
        """
        Execute Python with detected command.

        Handles both simple commands (python3) and compound commands
        (micromamba run -n env python).

        Args:
            *args: Arguments to pass to Python (e.g., "-c", "print('hello')")

        Returns:
            ContainerProcess from sandbox.exec()
        """
        if not self.python_cmd:
            raise RuntimeError(
                "INFRASTRUCTURE_ERROR: python_cmd not set. Call _detect_python() first."
            )

        # Handle compound commands like "micromamba run -n env python"
        if " " in self.python_cmd:
            # Compound command - use bash -c
            full_cmd = f"{self.python_cmd} {' '.join(args)}"
            return self.sandbox.exec("bash", "-c", full_cmd)
        else:
            # Simple command - direct exec
            return self.sandbox.exec(self.python_cmd, *args)

    def create(self, timeout_minutes: int = None):
        """
        Create sandbox (keeps alive for entire debugging loop).

        The sandbox persists between prediction attempts, allowing:
        - Code changes to be synced without rebuilding
        - Checkpoints to be cached
        - Faster iteration cycles
        """
        timeout_minutes = timeout_minutes or SANDBOX_TIMEOUT_MINUTES

        print(f"Creating Modal Sandbox with {GPU_TYPE} GPU...")

        print("Using from-scratch build with micromamba + uv")

        with modal.enable_output():
            self.sandbox = modal.Sandbox.create(
                image=self.image,
                gpu=GPU_TYPE,
                # NOTE: Volume mounts disabled due to Modal sandbox crash bug (Dec 2025)
                # The sandbox crashes immediately when volumes are mounted to any path
                # Caching disabled until this is resolved - model weights downloaded each run
                # volumes={
                #     "/mnt/data": self.volume,
                #     "/mnt/cache": self.cache_volume,
                # },
                workdir=WORKING_DIR,
                timeout=timeout_minutes * 60,
                app=self.app,
            )
        print("Sandbox created successfully.")

        # ─── PRE-FLIGHT VERIFICATION ───
        # Detect working Python executable and verify environment
        # Raises INFRASTRUCTURE_ERROR if issues found (caught by orchestration3)
        print("Running pre-flight verification...")
        self._detect_python()
        self._verify_environment()
        print("Pre-flight verification passed.")

        return self.sandbox

    def ensure_checkpoint(self, checkpoint_name: str) -> str:
        """
        Download checkpoint if not already cached.

        Checkpoints are stored in a Modal Volume for persistence across runs.
        Supports:
        - CHECKPOINT_AUTO_DOWNLOAD: Framework handles download internally (skip this method)
        - CHECKPOINT_DOWNLOAD_CMD: Script-based download (e.g., "bash get_model_params.sh ./model_params")
        - CHECKPOINT_URL: Direct URL download with wget
        - Various formats (.ckpt, .pt, .pth, or no extension)
        """

        # ─── SCRIPT-BASED CHECKPOINT DOWNLOAD ───
        # Use the repo's own checkpoint download script
        checkpoint_dir = f"{WORKING_DIR}/model_params"  # Common location

        # Check if checkpoints already exist
        p = self.sandbox.exec(
            "bash", "-c",
            f"ls {checkpoint_dir}/*.pt 2>/dev/null || ls {checkpoint_dir}/*.ckpt 2>/dev/null || echo MISSING"
        )
        result = p.stdout.read().strip()

        if "MISSING" in result or not result:
            print(f"Running checkpoint download command: {CHECKPOINT_DOWNLOAD_CMD}")
            p = self.sandbox.exec(
                "bash", "-c",
                f"cd {WORKING_DIR} && {CHECKPOINT_DOWNLOAD_CMD}"
            )
            # Stream output
            for line in p.stdout:
                print(line, end="")
            p.wait()
            if p.returncode != 0:
                stderr = p.stderr.read()
                raise RuntimeError(f"Checkpoint download failed: {stderr}")
            print("Checkpoints downloaded successfully.")
        else:
            print(f"Checkpoints already exist in {checkpoint_dir}")

        # Return the checkpoint directory or specific file path
        # The repo's scripts typically handle the exact path
        return checkpoint_dir

    def _upload_file_chunked(self, local_path: Path, remote_path: str, chunk_size: int = 40000) -> None:
        """
        Upload a file to sandbox using chunked base64 transfer via echo pipe.

        Modal's stdin streaming is broken, so we use echo pipe instead.
        For large files, we chunk and append to handle ARG_MAX limits.

        Args:
            local_path: Path to local file
            remote_path: Destination path in sandbox
            chunk_size: Max bytes per chunk (default 40KB to stay well under 64KB after base64 encoding)
        """
        import base64

        file_bytes = local_path.read_bytes()
        total_size = len(file_bytes)

        if total_size == 0:
            # Empty file - just touch it
            p = self.sandbox.exec("bash", "-c", f"touch {remote_path}", timeout=30)
            p.wait()
            return

        file_content = base64.b64encode(file_bytes).decode('ascii')

        # Use echo pipe instead of stdin streaming (Modal stdin is broken)
        # Chunk if needed to stay under ARG_MAX (~128KB on Linux, but Modal may have lower limits)
        max_chunk_encoded = 50000  # Safe limit for base64 encoded data in command args

        if len(file_content) <= max_chunk_encoded:
            # Small file - single command
            p = self.sandbox.exec("bash", "-c", f"echo -n {file_content} | base64 -d > {remote_path}", timeout=120)
            p.wait()
        else:
            # Large file - chunk and append
            chunks = [file_content[i:i + max_chunk_encoded] for i in range(0, len(file_content), max_chunk_encoded)]
            for idx, chunk in enumerate(chunks):
                if idx == 0:
                    # First chunk - overwrite
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d > {remote_path}", timeout=120)
                else:
                    # Subsequent chunks - append
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d >> {remote_path}", timeout=120)
                p.wait()

    def _upload_directory(self, local_dir: Path, remote_dir: str) -> int:
        """
        Upload an entire directory to sandbox recursively.

        Args:
            local_dir: Path to local directory
            remote_dir: Destination directory path in sandbox

        Returns:
            Number of files uploaded
        """
        import base64

        # Create remote directory
        p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_dir}")
        p.wait()

        uploaded_count = 0
        for local_file in local_dir.rglob("*"):
            if local_file.is_file():
                # Preserve relative path structure
                rel_path = local_file.relative_to(local_dir)
                remote_path = f"{remote_dir}/{rel_path}"

                # Ensure parent directory exists
                remote_parent = str(Path(remote_path).parent)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_parent}")
                p.wait()

                # Upload file
                self._upload_file_chunked(local_file, remote_path)
                uploaded_count += 1

        return uploaded_count

    def upload_inputs(self, **input_files) -> Dict[str, str]:
        """
        Upload input files/directories to the sandbox.

        Args:
            **input_files: Keyword arguments mapping input names to local paths
                          e.g., protein="examples/protein.pdb", msa_dir="examples/msas/"

        Returns:
            Dict mapping input names to remote paths (including output directories)
        """
        remote_paths = {}

        if "pdb_path" in input_files:
            local_path = Path(input_files["pdb_path"])
            remote_path = "/root/input.pdb".format(**input_files)
            input_type = "file"
            is_output = False

            if is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["pdb_path"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["pdb_path"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: pdb_path expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["pdb_path"] = remote_path
            else:
                # FILE INPUT: Upload single file
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["pdb_path"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "out_folder" in input_files:
            local_path = Path(input_files["out_folder"])
            remote_path = "/root/outputs".format(**input_files)
            input_type = "directory"
            is_output = True

            if is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["out_folder"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["out_folder"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: out_folder expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["out_folder"] = remote_path
            else:
                # FILE INPUT: Upload single file
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["out_folder"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        return remote_paths

    def run_prediction(
        self,
        remote_inputs: Dict[str, str],
        checkpoint_path: str,
        output_name: str,
        **extra_args
    ) -> PredictionResult:
        """
        Run prediction command and capture result.

        Args:
            remote_inputs: Dict mapping input names to remote paths
            checkpoint_path: Path to checkpoint file in sandbox
            output_name: Name for output file
            **extra_args: Additional arguments to pass to prediction command

        Returns:
            PredictionResult with success status and captured output
        """
        # ─── STORE FOR DOWNLOAD DISCOVERY ───
        # Save remote_inputs so download_outputs() can find the output directory
        self._last_remote_inputs = remote_inputs
        self._last_output_name = output_name

        # Build command with all placeholders filled
        # Provide BOTH checkpoint (full path) AND checkpoint_name (just the name)
        # so PREDICTION_CMD can use whichever the repo's script expects
        from pathlib import Path
        checkpoint_name = Path(checkpoint_path).stem  # e.g., "v_48_020" from "/path/v_48_020.pt"
        cmd = PREDICTION_CMD.format(
            **remote_inputs,
            checkpoint=checkpoint_path,
            checkpoint_name=checkpoint_name,
            output=output_name,
            **extra_args,
        )

        # Substitute hardcoded 'python' with detected python_cmd
        # This handles cases where the Docker image uses conda/micromamba environments
        import re
        if re.match(r'^python3?\s', cmd):
            # Replace 'python' or 'python3' at start with detected python command
            cmd = re.sub(r'^python3?\s', f'{self.python_cmd} ', cmd)
        elif ' python ' in cmd or ' python3 ' in cmd:
            # Handle 'python -m module' style commands embedded in other commands
            cmd = cmd.replace(' python ', f' {self.python_cmd} ')
            cmd = cmd.replace(' python3 ', f' {self.python_cmd} ')

        print(f"\n{'═'*70}")
        print(f"Running prediction...")
        print(f"Command: {cmd}")
        print(f"{'═'*70}\n")

        p = self.sandbox.exec("bash", "-c", cmd, timeout=PREDICTION_TIMEOUT_SECONDS)

        # Stream stdout in real-time
        stdout_lines = []
        for line in p.stdout:
            print(line, end="")
            stdout_lines.append(line)

        # Capture stderr
        stderr = p.stderr.read()
        if stderr:
            print(f"\nSTDERR:\n{stderr}")

        p.wait()

        return PredictionResult(
            success=(p.returncode == 0),
            stdout="".join(stdout_lines),
            stderr=stderr,
            returncode=p.returncode,
        )

    def download_outputs(self, output_name: str, local_dir: Optional[Path] = None) -> List[Path]:
        """
        Download output files from sandbox using DISCOVERY-BASED approach.

        Instead of relying on hardcoded output patterns (which are fragile),
        this method discovers what files were actually created:

        1. PRIMARY: Find all files in the output directory from remote_inputs
        2. FALLBACK: Search WORKING_DIR for common bioinformatics extensions
        3. VALIDATE: Check against expected extensions (advisory, not required)

        Args:
            output_name: Base name for output file(s) (used for fallback patterns)
            local_dir: Local directory to save to (defaults to current dir)

        Returns:
            List of paths to downloaded files
        """
        local_dir = local_dir or Path.cwd()
        downloaded = []
        import base64

        # ─── DETERMINE OUTPUT DIRECTORY ───
        # Get from stored remote_inputs (set in run_prediction), with fallbacks
        remote_inputs = getattr(self, '_last_remote_inputs', {})

        # Try common output directory keys from remote_inputs
        output_dir = None
        for key in ['out_folder', 'output_dir', 'outdir', 'output', 'results_dir']:
            if key in remote_inputs:
                output_dir = remote_inputs[key]
                break

        # Fallback to standard locations
        if not output_dir:
            output_dir = f"{WORKING_DIR}/outputs"

        print(f"\n{'─'*50}")
        print(f"Discovering outputs in: {output_dir}")
        print(f"{'─'*50}")

        # ─── PRIMARY: DISCOVER ALL FILES IN OUTPUT DIRECTORY ───
        find_cmd = f"find {output_dir} -type f 2>/dev/null | head -500"
        p = self.sandbox.exec("bash", "-c", find_cmd, timeout=60)
        p.wait()
        files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

        # ─── FALLBACK: SEARCH FOR COMMON OUTPUT EXTENSIONS ───
        if not files:
            print(f"  No files in {output_dir}, searching {WORKING_DIR} for outputs...")

            # Common bioinformatics/ML output extensions
            extensions = ["fa", "fasta", "pdb", "sdf", "mol2", "json", "csv", "tsv", "npy", "pt", "pkl"]
            ext_pattern = " -o ".join([f'-name "*.{ext}"' for ext in extensions])
            fallback_cmd = f"find {WORKING_DIR} -type f \( {ext_pattern} \) 2>/dev/null | head -200"

            p = self.sandbox.exec("bash", "-c", fallback_cmd, timeout=60)
            p.wait()
            files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

            # Filter out input files and checkpoints (heuristic)
            files = [f for f in files if not any(x in f.lower() for x in ['input', 'checkpoint', 'weight', 'model_param'])]

        if not files:
            print("  ⚠ Warning: No output files found")
            return downloaded

        print(f"  Found {len(files)} output file(s)")

        # ─── DOWNLOAD ALL DISCOVERED FILES ───
        for remote_file in files:
            try:
                # Compute relative path for local storage (preserve directory structure)
                try:
                    rel_path = Path(remote_file).relative_to(output_dir)
                except ValueError:
                    try:
                        rel_path = Path(remote_file).relative_to(WORKING_DIR)
                    except ValueError:
                        rel_path = Path(remote_file).name

                local_path = local_dir / rel_path
                local_path.parent.mkdir(parents=True, exist_ok=True)

                # Download via base64 encoding
                p = self.sandbox.exec("bash", "-c", f"base64 '{remote_file}'", timeout=120)
                encoded_data = p.stdout.read().strip()
                p.wait()

                if encoded_data and p.returncode == 0:
                    try:
                        data = base64.b64decode(encoded_data)
                        local_path.write_bytes(data)
                        downloaded.append(local_path)
                        # Show relative path for cleaner output
                        print(f"  ✓ {rel_path}")
                    except Exception as decode_err:
                        print(f"  ✗ Failed to decode {rel_path}: {decode_err}")
                else:
                    print(f"  ✗ Failed to read {remote_file}")

            except Exception as e:
                print(f"  ✗ Error downloading {remote_file}: {e}")

        # ─── ADVISORY VALIDATION ───
        # Check if we got expected file types (warn but don't fail)
        expected_extensions = set()
        expected_extensions.add(".fa")
        expected_extensions.add(".pdb")
        expected_extensions.add(".pdb")
        expected_extensions.add(".pt")

        if expected_extensions and downloaded:
            found_extensions = {p.suffix.lower() for p in downloaded}
            missing = expected_extensions - found_extensions - {''}  # Remove empty string
            if missing:
                print(f"\n  ⚠ Advisory: Expected {missing} files but found {found_extensions}")
                print(f"    (This may be normal - tool output format may differ from config)")

        print(f"{'─'*50}")
        print(f"Downloaded {len(downloaded)} file(s) to {local_dir}")

        return downloaded

    def sync_local_changes(self):
        """
        Sync local code changes into the running sandbox.

        Uses hash comparison to only sync files that have actually changed,
        avoiding redundant uploads on each retry iteration.
        Uses echo pipe instead of stdin (Modal stdin is broken).
        """
        import hashlib

        print("Syncing local changes to sandbox...")
        synced_count = 0
        skipped_count = 0

        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages'}

        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue

                    rel_path_str = str(rel_path)
                    try:
                        file_bytes = local_path.read_bytes()
                        file_hash = hashlib.md5(file_bytes).hexdigest()

                        if self._synced_hashes.get(rel_path_str) == file_hash:
                            skipped_count += 1
                            continue

                        remote_path = f"{WORKING_DIR}/{rel_path}"
                        parent = str(Path(remote_path).parent)
                        self.sandbox.exec("bash", "-c", f"mkdir -p {parent}").wait()

                        # Use _upload_file_chunked which uses echo pipe (Modal stdin is broken)
                        self._upload_file_chunked(local_path, remote_path)

                        self._synced_hashes[rel_path_str] = file_hash
                        print(f"  Synced: {rel_path}")
                        synced_count += 1
                    except Exception as e:
                        print(f"  Failed to sync {rel_path}: {e}")

        if synced_count > 0:
            print(f"Synced {synced_count} changed file(s), skipped {skipped_count} unchanged.")

    def terminate(self):
        """Terminate the sandbox and clean up resources."""
        if self.sandbox:
            print("Terminating sandbox...")
            self.sandbox.terminate()
            self.sandbox = None


# CLAUDE AGENT INTEGRATION - THE CORE DEBUGGING LOGIC

async def fix_error_with_claude(
    client: ClaudeSDKClient,
    error_stdout: str,
    error_stderr: str,
    attempt: int,
):
    """
    Send error to Claude Agent and let it fix the code.

    This is the CORE of the autonomous debugging loop:
    1. Claude analyzes the error output
    2. Claude edits local files to fix the issue
    3. Changes are synced to sandbox (handled by caller)
    4. Returns status indicating what to do next

    IMPORTANT: Uses ClaudeSDKClient for session continuity - Claude remembers
    previous fix attempts and won't repeat failed fixes.

    Args:
        client: ClaudeSDKClient instance (maintains conversation history)
        error_stdout: Captured stdout from failed prediction
        error_stderr: Captured stderr from failed prediction
        attempt: Current attempt number

    Returns:
        True - Claude made fixes, should retry in same sandbox
        False - Claude cannot fix (CANNOT_FIX), stop trying
        "NEEDS_REBUILD" - Claude added packages, needs image rebuild
    """

    # ─── CLAUDE FIXING PROMPT ───
    # For first attempt, provide full context. For follow-ups, Claude remembers.
    if attempt == 1:
        prompt = f"""You are debugging {REPO_NAME}. The prediction failed with this error:

STDOUT (last 3000 chars):
{error_stdout[-3000:]}

STDERR (last 2000 chars):
{error_stderr[-2000:] if error_stderr else "None"}

CONTEXT:
- Repository: {REPO_NAME}
- Code runs in REMOTE Modal sandbox (not locally)
- Your file edits get synced automatically to the sandbox
- Working directory in sandbox: {WORKING_DIR}

{REPO_NOTES}

COMMON FIXES:
- FileNotFoundError → fix hardcoded paths in code
- ImportError (relative imports) → fix relative imports, fix paths
- Config errors → edit config files
- Type/attribute errors → fix the code

FOR MISSING PACKAGES (ModuleNotFoundError, ImportError: No module named):
1. Add the package to PIP_PACKAGES list in THIS file (fixmyrepo_debugger.py)
2. Say "NEEDS_REBUILD: added <package> to PIP_PACKAGES"
   This tells the orchestrator to rebuild the sandbox image with the new package.

CRITICAL RULES:
1. Do NOT use 'uv add' or 'pip install' - they don't work in remote sandbox
2. NEVER run 'python', 'uv run python', or verification commands - code runs REMOTELY
3. For missing packages: edit PIP_PACKAGES in THIS file, then say NEEDS_REBUILD
4. After making your fix, immediately say "FIXED" or "NEEDS_REBUILD: reason" and stop

Respond with:
- "FIXED" - if you made code changes that should fix the error
- "NEEDS_REBUILD: <reason>" - if you added packages to PIP_PACKAGES (requires image rebuild)
- "CANNOT_FIX: <reason>" - if this is an environment/image issue you cannot fix"""
    else:
        # Follow-up prompt - Claude remembers previous context
        prompt = f"""The previous fix didn't work. Here's the NEW error (attempt {attempt}/{MAX_RETRIES}):

STDOUT (last 3000 chars):
{error_stdout[-3000:]}

STDERR (last 2000 chars):
{error_stderr[-2000:] if error_stderr else "None"}

Remember: You already tried some fixes. Try a DIFFERENT approach this time.
- If same error → your fix didn't address the root cause
- If new error → progress! But something else is broken now
- If ModuleNotFoundError → add to PIP_PACKAGES in THIS file, say NEEDS_REBUILD

Respond with:
- "FIXED" - code changes made
- "NEEDS_REBUILD: <reason>" - added packages to PIP_PACKAGES
- "CANNOT_FIX: <reason>" - impossible to fix"""

    print(f"\n{'═'*70}")
    print(f"Claude is analyzing error (attempt {attempt}/{MAX_RETRIES})...")
    print(f"{'═'*70}\n")

    fixed = False
    gave_up = False
    needs_rebuild = False

    # Use client.query() for session continuity
    await client.query(prompt)

    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    text = block.text
                    print(text)

                    if "FIXED" in text.upper():
                        fixed = True
                    if "CANNOT_FIX" in text.upper() or "GIVE UP" in text.upper():
                        gave_up = True
                    if "NEEDS_REBUILD" in text.upper():
                        needs_rebuild = True
                        # Print signal for orchestration3 to detect
                        print(f"\nNEEDS_REBUILD: {text}")

        if isinstance(message, ResultMessage):
            if message.is_error:
                print(f"Claude encountered an error: {message.result}")
                gave_up = True

    # NEEDS_REBUILD means exit immediately so orchestration3 can rebuild
    if needs_rebuild:
        return "NEEDS_REBUILD"  # Special signal for main loop

    if gave_up:
        return False  # Cannot fix

    return True  # Should retry


async def fix_fixmyrepo_debugger_itself(
    error_stdout: str,
    error_stderr: str,
    cwd: str
) -> bool:
    """
    Meta-fix: When CANNOT_FIX occurs, try to fix THIS debugger file.

    This handles environment/image issues by modifying:
    - CONDA_PACKAGES / PIP_PACKAGES lists
    - DOCKER_IMAGE version
    - PATH / environment variables
    - Image build commands

    After fixing, the script will be re-run from scratch to rebuild.

    Uses ClaudeSDKClient for a dedicated meta-fix session.

    Args:
        error_stdout: Captured stdout from failed run
        error_stderr: Captured stderr from failed run
        cwd: Working directory for file operations

    Returns:
        True if Claude fixed this file (should rebuild)
        False if impossible to fix
    """

    image_context = """
The sandbox is built FROM SCRATCH with micromamba + uv:
- Can add/modify CONDA_PACKAGES list
- Can add/modify PIP_PACKAGES list
- Can modify CONDA_CHANNELS
- Can fix PATH, LD_LIBRARY_PATH, or environment variables
- Can modify the image build commands"""

    prompt = f"""The Modal sandbox environment failed with an error that CANNOT be fixed at runtime.
This is likely an environment/image issue that requires modifying THIS debugger file.

ERROR OUTPUT:
STDOUT (last 4000 chars):
{error_stdout[-4000:]}

STDERR (last 2000 chars):
{error_stderr[-2000:] if error_stderr else "None"}

FILE TO FIX: fixmyrepo_debugger.py (in current directory)
{image_context}

COMMON ENVIRONMENT FIXES:
- Missing conda package → add to CONDA_PACKAGES list
- Missing pip package → add to PIP_PACKAGES list
- Library version mismatch (CXXABI, GLIBC) → fix LD_LIBRARY_PATH or add libstdcxx-ng
- Docker image outdated → change DOCKER_IMAGE to newer tag
- micromamba command error → fix the run_commands syntax
- Path issues → fix PATH or MAMBA_ROOT_PREFIX env vars

CUDA/GPU BUILD-TIME ISSUES (VERY IMPORTANT):
- Error mentions CUDA_HOME, nvcc, or "NoneType + str" in setup.py → Package needs CUDA SDK at build time
- CUDA SDK is NOT available during image build, only at runtime
- FIX: REMOVE the problematic package from PIP_PACKAGES (e.g., openfold, flash-attn, apex)
- These packages often have optional features - the main tool may work without them
- Look for pip install lines in environment.yml that reference git repos with setup.py requiring CUDA

WHEN TO REMOVE PACKAGES (not just add):
- Package fails to build due to missing system dependencies that can't be added
- Package is optional (e.g., openfold for ESMFold features in DiffDock)
- Package requires proprietary/unavailable compilers

CRITICAL RULES:
1. ONLY edit fixmyrepo_debugger.py
2. Focus on the ModalSandboxManager._build_image() method
3. Look at CONDA_PACKAGES, PIP_PACKAGES, .env(), .run_commands()
4. Say "FIXED_DEBUGGER" when done, or "IMPOSSIBLE" if truly unfixable

After fixing, the script will be re-run from scratch to rebuild the image."""

    # Use ClaudeSDKClient for meta-fix session (separate from main debug session)
    options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit"],  # Only need to read and edit the debugger file
        disallowed_tools=["Bash", "Write", "Task", "WebFetch", "WebSearch"],  # Focused scope
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=10,
    )

    print(f"\n{'═'*70}")
    print("CANNOT_FIX: Claude is attempting to fix fixmyrepo_debugger.py...")
    print(f"{'═'*70}\n")

    fixed = False
    impossible = False

    async with ClaudeSDKClient(options=options) as meta_client:
        await meta_client.query(prompt)

        async for message in meta_client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        text = block.text
                        print(text)

                        if "FIXED_DEBUGGER" in text.upper():
                            fixed = True
                        if "IMPOSSIBLE" in text.upper():
                            impossible = True

            if isinstance(message, ResultMessage):
                if message.is_error:
                    print(f"Claude encountered an error: {message.result}")

    return fixed and not impossible


def sync_packages_to_result1() -> bool:
    """
    Sync any packages added to PIP_PACKAGES back to result1.json.

    When Claude adds packages for NEEDS_REBUILD, this persists them
    to result1.json so future runs don't need to rediscover them.

    Returns:
        True if result1.json was updated, False otherwise
    """
    import re
    import ast

    debugger_path = Path(__file__).resolve()

    # Find result1.json path: workspace is {project_root}/workspaces/{repo}/
    # result1.json is at {project_root}/fixmyrepo/results/orch1/sbloop_result1_{repo}.json
    workspace_dir = debugger_path.parent
    project_root = workspace_dir.parent.parent
    result1_path = project_root / "fixmyrepo" / "results" / "orch1" / f"sbloop_result1_{REPO_NAME}.json"

    if not result1_path.exists():
        print(f"Warning: result1.json not found at {result1_path}")
        return False

    try:
        # Extract current PIP_PACKAGES from this debugger file
        debugger_content = debugger_path.read_text()
        match = re.search(r'^PIP_PACKAGES\s*=\s*(\[.*?\])', debugger_content, re.MULTILINE | re.DOTALL)
        if not match:
            print("Warning: Could not find PIP_PACKAGES in debugger file")
            return False

        # Parse the list (handle multiline)
        pip_packages_str = match.group(1)
        # Clean up for ast.literal_eval
        pip_packages_str = pip_packages_str.replace('\n', '').replace('  ', ' ')
        current_packages = ast.literal_eval(pip_packages_str)

        # Load result1.json
        result1 = json.loads(result1_path.read_text())
        original_packages = result1.get("pip_packages", [])

        # Find new packages
        original_set = set(original_packages)
        new_packages = [p for p in current_packages if p not in original_set]

        if not new_packages:
            return False

        # Add new packages to result1
        result1["pip_packages"] = current_packages
        result1_path.write_text(json.dumps(result1, indent=2))

        print(f"\n{'─'*70}")
        print(f"✓ Synced {len(new_packages)} new package(s) to result1.json:")
        for pkg in new_packages:
            print(f"  + {pkg}")
        print(f"{'─'*70}\n")

        return True

    except Exception as e:
        print(f"Warning: Failed to sync packages to result1.json: {e}")
        return False


def rerun_from_scratch(args_list: List[str]) -> int:
    """
    Re-run fixmyrepo_debugger.py from scratch after fixing it.

    This creates a fresh subprocess that will:
    1. Rebuild the Modal image with fixes
    2. Start the debugging loop again

    Args:
        args_list: Command line arguments to pass to re-run

    Returns:
        Exit code from the subprocess
    """
    print(f"\n{'═'*70}")
    print("RE-RUNNING FROM SCRATCH (rebuilding image)...")
    print(f"{'═'*70}\n")

    cmd = ["uv", "run", "python", __file__] + args_list
    print(f"Running: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode


# MAIN AUTONOMOUS DEBUG LOOP

async def autonomous_debug_loop(
    pdb_path_path: str,
    out_folder_path: str,
    output_name: str = "output",
    checkpoint: str = DEFAULT_CHECKPOINT,
) -> Dict[str, Any]:
    """
    Main autonomous debug loop.

    Flow:
    ┌─────────────────────────────────────────────────────────────────┐
    │  1. Create sandbox (keep alive for all attempts)                │
    │  2. Create Claude client (session continuity for all fixes)     │
    │  3. Upload inputs & ensure checkpoint                           │
    │  4. Run prediction                                              │
    │     ├─ SUCCESS → Download output, return                        │
    │     └─ FAILURE → Send to Claude                                 │
    │         ├─ FIXED → Sync changes, goto 4                         │
    │         └─ CANNOT_FIX → Return for meta-fix                     │
    │  5. Repeat until success or max retries                         │
    └─────────────────────────────────────────────────────────────────┘

    IMPORTANT: Uses ClaudeSDKClient for session continuity. Claude remembers
    all previous fix attempts, making debugging more efficient.

    Returns:
        Dict with:
        - success: bool
        - attempts: int
        - needs_rebuild: bool (if CANNOT_FIX occurred)
        - last_stdout/last_stderr: str (if failed)
    """

    manager = ModalSandboxManager()
    cwd = str(Path(__file__).parent.resolve())

    # Create outputs directory for downloaded results
    outputs_dir = Path(cwd) / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Configure Claude client for the debugging session
    # Session continuity: Claude remembers previous fix attempts
    client_options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit", "Write", "Glob", "Grep", "Bash"],
        disallowed_tools=["Task", "WebFetch", "WebSearch"],  # Focus on local fixes
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=15,
    )

    try:
        # ─── SETUP ───
        manager.create()  # Uses SANDBOX_TIMEOUT_MINUTES from config
        checkpoint_path = manager.ensure_checkpoint(checkpoint)

        print("\nUploading input files...")
        remote_inputs = manager.upload_inputs(
            pdb_path=pdb_path_path,
            out_folder=out_folder_path,
        )

        attempt = 0

        # ─── MAIN LOOP WITH CLAUDE SESSION ───
        # Using ClaudeSDKClient maintains conversation history across fix attempts
        async with ClaudeSDKClient(options=client_options) as claude_client:
            while attempt < MAX_RETRIES:
                attempt += 1

                result = manager.run_prediction(
                    remote_inputs=remote_inputs,
                    checkpoint_path=checkpoint_path,
                    output_name=output_name,
                )

                if result.success:
                    print(f"\n{'═'*70}")
                    print(f"✓ SUCCESS on attempt {attempt}!")
                    print(f"{'═'*70}\n")

                    # Download outputs to fixmyrepo/outputs/ directory
                    downloaded = manager.download_outputs(output_name, local_dir=outputs_dir)
                    return {
                        "success": True,
                        "attempts": attempt,
                        "outputs": [str(p) for p in downloaded],
                    }

                # ─── ERROR: Let Claude fix it ───
                print(f"\n{'═'*70}")
                print(f"✗ FAILED (attempt {attempt}/{MAX_RETRIES})")
                print(f"{'═'*70}")

                if attempt >= MAX_RETRIES:
                    print("Max retries reached.")
                    break

                # Pass the client for session continuity
                fix_result = await fix_error_with_claude(
                    claude_client, result.stdout, result.stderr, attempt
                )

                if fix_result == "NEEDS_REBUILD":
                    print("\n" + "═"*70)
                    print("NEEDS_REBUILD: Claude added packages that require image rebuild.")
                    print("Exiting so orchestration3 can rebuild the sandbox image.")
                    print("═"*70 + "\n")

                    # Return special status to trigger rebuild in orchestration3
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                if not fix_result:
                    print("\n" + "═"*70)
                    print("CANNOT_FIX: Claude cannot fix this error in the runtime sandbox.")
                    print("This is likely an environment/image issue.")
                    print("═"*70 + "\n")

                    # Return special status to trigger meta-fix
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                # ─── SYNC FIXES AND RETRY ───
                print("\nSyncing local changes to sandbox...")
                manager.sync_local_changes()
                print("Re-running prediction with fixes...\n")

        return {"success": False, "attempts": attempt, "needs_rebuild": False}

    finally:
        manager.terminate()


# CLI ENTRY POINT

def main():
    parser = argparse.ArgumentParser(
        description=f"Autonomous debugger for {REPO_NAME}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
    uv run python fixmyrepo_debugger.py \
        --pdb_path inputs/1BC8.pdb \
        --out_folder outputs

Available checkpoints: {', '.join(CHECKPOINT_NAMES)}
        """
    )

    # Input arguments (generated from INPUTS)
    # IMPORTANT: Handle POSITIONAL vs FLAG arguments differently
    # - Positional args (flag == ""): use the NAME, no required= (positional is always required)
    # - Flag args (flag == "--name"): use the FLAG with required= parameter
    # FLAG argument: pdb_path
    parser.add_argument(
        "--pdb_path",
        required=True,
        help="Path to the input PDB structure file"
    )

    # FLAG argument: out_folder
    parser.add_argument(
        "--out_folder",
        required=True,
        help="Output directory for predictions"
    )

    # Output arguments
    parser.add_argument("--output", default="output", help="Output filename")

    # Checkpoint selection
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        choices=CHECKPOINT_NAMES,
        help=f"Model checkpoint (default: {DEFAULT_CHECKPOINT})"
    )

    # Debug loop configuration
    parser.add_argument("--max_retries", type=int, default=10, help="Max fix attempts per run")
    parser.add_argument("--max_rebuilds", type=int, default=3, help="Max image rebuilds for CANNOT_FIX")
    parser.add_argument("--_rebuild_count", type=int, default=0, help=argparse.SUPPRESS)

    args = parser.parse_args()

    global MAX_RETRIES
    MAX_RETRIES = args.max_retries

    # ─── RUN DEBUG LOOP ───
    result = asyncio.run(autonomous_debug_loop(
        pdb_path_path=args.pdb_path,
        out_folder_path=args.out_folder,
        output_name=args.output,
        checkpoint=args.checkpoint,
    ))

    if result["success"]:
        # Sync any packages that were added during debugging to result1.json
        sync_packages_to_result1()

        print(f"\n✓ Completed successfully in {result['attempts']} attempt(s).")
        print(f"Outputs: {', '.join(result.get('outputs', []))}")
        sys.exit(0)

    # ─── HANDLE NEEDS_REBUILD: Rebuild image with new packages ───
    if result.get("needs_rebuild", False):
        rebuild_count = args._rebuild_count

        if rebuild_count >= args.max_rebuilds:
            print(f"\n{'═'*70}")
            print(f"MAX REBUILDS REACHED ({args.max_rebuilds})")
            print("The environment/image issue could not be resolved.")
            print("Manual intervention required.")
            print(f"{'═'*70}\n")
            sys.exit(1)

        print(f"\nAttempting to fix fixmyrepo_debugger.py (rebuild {rebuild_count + 1}/{args.max_rebuilds})...")

        cwd = str(Path(__file__).parent.resolve())
        fixed = asyncio.run(fix_fixmyrepo_debugger_itself(
            result.get("last_stdout", ""),
            result.get("last_stderr", ""),
            cwd
        ))

        if fixed:
            print("\nfixmyrepo_debugger.py was modified. Re-running from scratch...")

            # Build args list for re-run
            # IMPORTANT: Handle POSITIONAL vs FLAG arguments differently
            # - Positional args: just the value (no flag prefix)
            # - Flag args: --flag value pairs
            rerun_args = []

            # First, add positional args IN ORDER (just values, no flags)

            # Then, add flag args (--flag value pairs)
            rerun_args.extend(["--pdb_path", args.pdb_path])
            rerun_args.extend(["--out_folder", args.out_folder])

            # Add standard args
            rerun_args.extend([
                "--output", args.output,
                "--checkpoint", args.checkpoint,
                "--max_retries", str(args.max_retries),
                "--max_rebuilds", str(args.max_rebuilds),
                "--_rebuild_count", str(rebuild_count + 1),
            ])

            exit_code = rerun_from_scratch(rerun_args)
            sys.exit(exit_code)
        else:
            print("\nClaude could not fix fixmyrepo_debugger.py. Manual intervention required.")
            sys.exit(1)

    print(f"\n✗ Failed after {result['attempts']} attempt(s).")
    sys.exit(1)


if __name__ == "__main__":
    main()
