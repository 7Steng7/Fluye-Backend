import os
import subprocess
from functools import lru_cache
from pathlib import Path


def memory_mb() -> dict[str, int] | None:
    """Used and total memory of the GPU, or None when there is no NVIDIA GPU."""
    command = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    used, total = (int(value) for value in out.splitlines()[0].split(","))
    return {"used": used, "total": total}


@lru_cache
def name() -> str | None:
    command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.splitlines()[0].strip()


def load_cuda_libraries() -> None:
    """Makes the CUDA libraries installed with pip visible to CTranslate2 and ONNX Runtime.

    cuBLAS and cuDNN open more libraries on first use, and Windows only finds them through PATH.
    """
    import nvidia
    import onnxruntime

    if os.name == "nt":
        folders = [str(path) for base in nvidia.__path__ for path in Path(base).glob("*/bin")]
        os.environ["PATH"] = os.pathsep.join([*folders, os.environ["PATH"]])
    onnxruntime.preload_dlls()
