import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import metrics


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(metrics, "_cache", metrics._Cache())
    app = FastAPI()
    app.include_router(metrics.router)
    with TestClient(app) as test_client:
        yield test_client


def test_metrics_report_the_gpu_and_share_one_reading(client, monkeypatch):
    calls = []

    async def read() -> str:
        calls.append(1)
        return "42, 5, 6060, 24576\n"

    monkeypatch.setattr(metrics, "_read_nvidia_smi", read)

    first = client.get("/metrics")
    second = client.get("/metrics")

    lines = first.text.splitlines()
    assert "gpu_server_gpu_temperature_celsius 42.0" in lines
    assert f"gpu_server_gpu_memory_used_bytes {6060 * 1024 * 1024}.0" in lines
    assert any(line.startswith("gpu_server_disk_used_bytes ") for line in lines)
    assert second.text == first.text
    assert len(calls) == 1


@pytest.mark.parametrize("output", ["", "[N/A], 5, 6060, 24576", None])
def test_metrics_leave_out_a_gpu_that_does_not_answer(client, monkeypatch, output):
    async def read() -> str:
        if output is None:
            raise FileNotFoundError
        return output

    monkeypatch.setattr(metrics, "_read_nvidia_smi", read)

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "gpu_server_gpu_" not in response.text
    assert "gpu_server_disk_total_bytes" in response.text


def test_memory_and_load_come_from_proc(client, monkeypatch, tmp_path):
    async def read() -> str:
        return ""

    (tmp_path / "meminfo").write_text(
        "MemTotal:  2048 kB\nMemAvailable:  1024 kB\n", "utf-8"
    )
    (tmp_path / "loadavg").write_text("1.50 1.20 1.00 1/3495 1094\n", "utf-8")
    monkeypatch.setattr(metrics, "_read_nvidia_smi", read)
    monkeypatch.setattr(metrics, "_PROC", tmp_path)

    lines = client.get("/metrics").text.splitlines()

    assert f"gpu_server_memory_total_bytes {2048 * 1024}.0" in lines
    assert f"gpu_server_memory_available_bytes {1024 * 1024}.0" in lines
    assert "gpu_server_load1 1.5" in lines
