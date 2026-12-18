"""Records the machine once a second while the live system runs, to line up
with the dialogue traces (data/dialogues/*/trace.json) afterwards.

Each line of the output is one JSON sample: CPU (all and per busiest process),
free RAM, page cache, swap, GPU, Ollama's memory and how often it had to read
pages back from disk (major page faults). Stop with Ctrl+C.

Usage:
    python scripts/monitor_machine.py data/monitor/<name>.jsonl
"""

import json
import sys
import time
from pathlib import Path

import psutil
import pynvml


def major_faults(pid: int) -> int:
    """Pages a process had to read back from disk (field 12 of /proc/<pid>/stat)."""
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[9])


def find(word: str) -> psutil.Process | None:
    for p in psutil.process_iter(["cmdline"]):
        if word in " ".join(p.info["cmdline"] or []):
            return p
    return None


def main() -> None:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    cores = psutil.cpu_count()
    psutil.cpu_percent()
    for p in psutil.process_iter():
        try:
            p.cpu_percent()
        except psutil.Error:
            pass
    with out.open("a") as f:
        while True:
            time.sleep(1)
            mem, swap = psutil.virtual_memory(), psutil.swap_memory()
            busiest = []
            for p in psutil.process_iter(["name"]):
                try:
                    busiest.append((p.cpu_percent() / cores, p.info["name"]))
                except psutil.Error:
                    pass
            busiest.sort(reverse=True)
            sample = {
                "t": time.time(),
                "cpu_total": psutil.cpu_percent(),
                "top": [[name, round(cpu, 1)] for cpu, name in busiest[:4]],
                "ram_available_gb": round(mem.available / 1e9, 2),
                "page_cache_gb": round((mem.cached + mem.buffers) / 1e9, 2),
                "swap_used_gb": round(swap.used / 1e9, 2),
                "gpu_util": pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu,
                "vram_used_gb": round(pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 1e9, 2),
            }
            for key, word in (("ollama", "runner"), ("room", "run_room.py")):
                p = find(word)
                if p:
                    try:
                        sample[f"{key}_rss_gb"] = round(p.memory_info().rss / 1e9, 2)
                        sample[f"{key}_major_faults"] = major_faults(p.pid)
                    except (psutil.Error, OSError):
                        pass
            f.write(json.dumps(sample) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
