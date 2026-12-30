import asyncio
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, status
from fastapi.responses import PlainTextResponse

router = APIRouter(tags=["Metrics"])

# The endpoint is public, so repeated requests share one reading.
_CACHE_SECONDS = 15.0
_NVIDIA_SMI_TIMEOUT_S = 5.0
_NVIDIA_SMI = (
    "/usr/bin/nvidia-smi",
    "--id=0",
    "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
    "--format=csv,noheader,nounits",
)
_MIB = 1024 * 1024
_PROC = Path("/proc")


@dataclass(slots=True)
class _Cache:
    text: str = ""
    expires_at: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


_cache = _Cache()


async def _read_nvidia_smi() -> str:
    process = await asyncio.create_subprocess_exec(
        *_NVIDIA_SMI,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(
            process.communicate(),
            _NVIDIA_SMI_TIMEOUT_S,
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        raise
    return stdout.decode()


async def _gpu_metrics() -> dict[str, float]:
    """The GPU's readings, or nothing when the driver does not answer."""
    try:
        values = [float(value) for value in (await _read_nvidia_smi()).split(",")]
        temperature, utilization, used, total = values
    except OSError, TimeoutError, ValueError:
        return {}
    return {
        "gpu_server_gpu_temperature_celsius": temperature,
        "gpu_server_gpu_utilization_percent": utilization,
        "gpu_server_gpu_memory_used_bytes": used * _MIB,
        "gpu_server_gpu_memory_total_bytes": total * _MIB,
    }


def _host_metrics() -> dict[str, float]:
    """Memory, load and disk of the machine, which a container can see."""
    disk = shutil.disk_usage("/")
    metrics: dict[str, float] = {
        "gpu_server_disk_used_bytes": disk.used,
        "gpu_server_disk_total_bytes": disk.used + disk.free,
    }
    if _PROC.exists():
        memory = dict(
            line.split(":", 1)
            for line in (_PROC / "meminfo").read_text("utf-8").splitlines()
        )
        for key, name in (("MemTotal", "total"), ("MemAvailable", "available")):
            kib = float(memory[key].removesuffix("kB"))
            metrics[f"gpu_server_memory_{name}_bytes"] = kib * 1024
        metrics["gpu_server_load1"] = float(
            (_PROC / "loadavg").read_text("utf-8").split()[0]
        )
        metrics["gpu_server_cpus"] = os.cpu_count() or 1
    return metrics


@router.get(
    "/metrics",
    summary="Server Metrics",
    description="The state of the GPU and its server, in the Prometheus text format.",
    status_code=status.HTTP_200_OK,
    response_description="Prometheus metrics",
    response_class=PlainTextResponse,
    operation_id="gpuApiMetrics",
)
async def metrics() -> PlainTextResponse:
    async with _cache.lock:
        if time.monotonic() >= _cache.expires_at:
            values = {**await _gpu_metrics(), **_host_metrics()}
            _cache.text = "".join(
                f"# TYPE {name} gauge\n{name} {value}\n"
                for name, value in values.items()
            )
            _cache.expires_at = time.monotonic() + _CACHE_SECONDS
        return PlainTextResponse(_cache.text)
