"""Device selection shared by pipeline stages."""
import subprocess

def resolve_compute_devices(
    device: str,
    gpu_ids: str | None,
    max_gpus: int,
    min_free_gb: float,
    max_util: float,
) -> list[str]:
    if not 1 <= max_gpus <= 4:
        raise ValueError("max_gpus must be in [1, 4]")
    if device == "cpu":
        return ["cpu"]
    if gpu_ids and gpu_ids != "auto":
        devices = []
        seen = set()
        for part in gpu_ids.split(","):
            if not part.strip():
                continue
            normalized = _normalize_device(part.strip())
            if normalized not in seen:
                devices.append(normalized)
                seen.add(normalized)
        if not devices:
            raise ValueError("--gpu-ids did not contain any usable device id")
        return devices[:max_gpus]
    if gpu_ids == "auto" or device == "auto":
        devices = find_idle_cuda_devices(min_free_gb, max_util)
        if not devices:
            raise RuntimeError(
                "No idle GPU matched the auto-selection thresholds. Use explicit --gpu-ids or adjust thresholds."
            )
        return devices[:max_gpus]
    return [_normalize_device(device)]


def find_idle_cuda_devices(min_free_gb: float, max_util: float) -> list[str]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError):
        return []

    # Free memory/utilization alone can select a GPU between another job's kernels.
    # Exclude every device with a resident compute process; never stop other jobs.
    try:
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                              check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        mapping = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                                 check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        occupied = set(busy.stdout.splitlines())
        excluded = {int(line.split(",")[0]) for line in mapping.stdout.splitlines()
                    if len(line.split(",")) == 2 and line.split(",")[1].strip() in occupied}
    except (OSError, ValueError, subprocess.CalledProcessError):
        return []
    candidates: list[tuple[int, float]] = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        try:
            index = int(fields[0])
            free_gb = float(fields[1]) / 1024.0
            util = float(fields[3])
        except ValueError:
            continue
        if index not in excluded and free_gb >= min_free_gb and util <= max_util:
            candidates.append((index, free_gb))
    candidates.sort(key=lambda item: (-item[1], item[0]))
    return [f"cuda:{index}" for index, _ in candidates]


def _normalize_device(value: str) -> str:
    if value == "cpu":
        return value
    if value == "cuda":
        return "cuda:0"
    if value.startswith("cuda:"):
        return value
    if value.isdigit():
        return f"cuda:{value}"
    raise ValueError(f"Invalid compute device {value!r}")


