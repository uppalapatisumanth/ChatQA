"""
hardware_report.py — System hardware report (STEP 6)

Reports:
  - RAM (total, available)
  - CPU (model, cores, speed)
  - GPU + VRAM (via nvidia-smi if present)
  - Installed Ollama models (via ollama list, without downloading anything)

Usage:
    python scripts/hardware_report.py
"""
import subprocess
import sys
import platform
from pathlib import Path

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


def fmt_bytes(b: int) -> str:
    """Format bytes as GiB or MiB."""
    if b >= 1024 ** 3:
        return f"{b / (1024 ** 3):.2f} GiB"
    elif b >= 1024 ** 2:
        return f"{b / (1024 ** 2):.2f} MiB"
    return f"{b} bytes"


def run_cmd(*args, timeout=10) -> str:
    """Run a shell command and return stdout, or '' on failure."""
    try:
        result = subprocess.run(
            list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        return ""


def get_ram_info() -> dict:
    if HAS_PSUTIL:
        vm = psutil.virtual_memory()
        return {
            "total": fmt_bytes(vm.total),
            "available": fmt_bytes(vm.available),
            "used": fmt_bytes(vm.used),
            "percent_used": f"{vm.percent:.1f}%",
        }
    # Fallback: try wmic on Windows
    out = run_cmd("wmic", "OS", "get", "FreePhysicalMemory,TotalVisibleMemorySize", "/FORMAT:LIST")
    if out:
        lines = {line.split("=")[0].strip(): line.split("=")[1].strip()
                 for line in out.splitlines() if "=" in line}
        total_kb = int(lines.get("TotalVisibleMemorySize", 0))
        free_kb = int(lines.get("FreePhysicalMemory", 0))
        return {
            "total": fmt_bytes(total_kb * 1024),
            "available": fmt_bytes(free_kb * 1024),
        }
    return {"error": "psutil not installed and wmic unavailable"}


def get_cpu_info() -> dict:
    info = {
        "platform": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
    }
    if HAS_PSUTIL:
        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["logical_cores"] = psutil.cpu_count(logical=True)
        freq = psutil.cpu_freq()
        if freq:
            info["freq_max_mhz"] = round(freq.max, 1)
            info["freq_current_mhz"] = round(freq.current, 1)
    else:
        # Fallback: wmic
        out = run_cmd("wmic", "cpu", "get", "Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed", "/FORMAT:LIST")
        if out:
            lines = {line.split("=")[0].strip(): line.split("=")[1].strip()
                     for line in out.splitlines() if "=" in line}
            info["model"] = lines.get("Name", "")
            info["physical_cores"] = lines.get("NumberOfCores", "")
            info["logical_cores"] = lines.get("NumberOfLogicalProcessors", "")
            info["max_clock_speed_mhz"] = lines.get("MaxClockSpeed", "")
    return info


def get_gpu_info() -> dict:
    # Try nvidia-smi
    nvidia_out = run_cmd(
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,memory.used,driver_version",
        "--format=csv,noheader,nounits",
    )
    if nvidia_out:
        gpus = []
        for line in nvidia_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "name": parts[0],
                    "vram_total_MiB": parts[1],
                    "vram_free_MiB": parts[2],
                    "vram_used_MiB": parts[3],
                    "driver_version": parts[4],
                })
        if gpus:
            return {"provider": "nvidia-smi", "gpus": gpus}

    # Try wmic (Windows)
    wmic_out = run_cmd("wmic", "path", "win32_VideoController", "get",
                       "Name,AdapterRAM,DriverVersion", "/FORMAT:LIST")
    if wmic_out:
        lines = {line.split("=")[0].strip(): line.split("=")[1].strip()
                 for line in wmic_out.splitlines() if "=" in line}
        name = lines.get("Name", "")
        ram_bytes = int(lines.get("AdapterRAM", 0) or 0)
        if name:
            return {
                "provider": "wmic",
                "name": name,
                "vram": fmt_bytes(ram_bytes),
                "driver": lines.get("DriverVersion", ""),
            }

    return {"provider": "none", "note": "nvidia-smi not found; no discrete GPU detected"}


def get_ollama_models() -> dict:
    """List installed Ollama models. Does NOT download anything."""
    out = run_cmd("ollama", "list", timeout=10)
    if not out:
        return {"error": "ollama not found or not running"}
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    if len(lines) <= 1:
        return {"models": [], "raw": out}
    # Skip header line
    models = []
    for line in lines[1:]:
        parts = line.split()
        if parts:
            models.append({
                "name": parts[0],
                "id": parts[1] if len(parts) > 1 else "",
                "size": parts[2] if len(parts) > 2 else "",
                "modified": " ".join(parts[3:]) if len(parts) > 3 else "",
            })
    return {"models": models}


def main():
    print("=" * 60)
    print("HARDWARE REPORT")
    print("=" * 60)

    # CPU
    cpu = get_cpu_info()
    print("\n[CPU]")
    for k, v in cpu.items():
        print(f"  {k}: {v}")

    # RAM
    ram = get_ram_info()
    print("\n[RAM]")
    for k, v in ram.items():
        print(f"  {k}: {v}")

    # GPU / VRAM
    gpu = get_gpu_info()
    print("\n[GPU / VRAM]")
    if "gpus" in gpu:
        for g in gpu["gpus"]:
            print(f"  GPU: {g['name']}")
            print(f"    VRAM total:    {g['vram_total_MiB']} MiB")
            print(f"    VRAM used:     {g['vram_used_MiB']} MiB")
            print(f"    VRAM free:     {g['vram_free_MiB']} MiB")
            print(f"    Driver:        {g['driver_version']}")
    else:
        for k, v in gpu.items():
            print(f"  {k}: {v}")

    # Ollama models
    ollama = get_ollama_models()
    print("\n[OLLAMA MODELS]")
    if "models" in ollama:
        if ollama["models"]:
            for m in ollama["models"]:
                print(f"  {m['name']}  (id={m['id']}, size={m['size']})")
        else:
            print("  No models installed")
    else:
        for k, v in ollama.items():
            print(f"  {k}: {v}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
