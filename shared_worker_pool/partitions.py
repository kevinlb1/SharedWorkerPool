"""Optional overflow for one deadline-aware, non-persistent application."""
from __future__ import annotations

from dataclasses import dataclass
import os
import subprocess

from .runtime import find_command, launcher_log


@dataclass(frozen=True)
class Fallback:
    partition: str
    app: str
    minutes: int
    drain_seconds: int

    def __post_init__(self):
        if not self.partition or not self.app or not 0 < self.drain_seconds < self.minutes * 60:
            raise ValueError("invalid fallback partition, app or retirement window")


@dataclass(frozen=True)
class AllocationCounts:
    live: int
    blocked: int
    short: int
    pending_short: int


def allocation_counts(rows: list[str], primary: str, fallback: str) -> AllocationCounts:
    blocked = short = pending = 0
    for row in rows:
        partition, state, reason = row.split("|", 2)
        if partition == fallback:
            short += 1
            pending += state in {"PENDING", "CONFIGURING"}
        elif partition == primary and state == "PENDING" and reason in {"(Priority)", "(Resources)"}:
            blocked += 1
    return AllocationCounts(len(rows), blocked, short, pending)


def free_slots(inventory: str, primary: str, fallback: str, cpus: int, memory_mb: int) -> tuple[int, int]:
    # Count each physical node once, preferring the primary partition.
    partitions = {primary: {}, fallback: {}}
    for line in inventory.splitlines():
        node, partition, state, cpu_state, memory, allocated = line.split()
        partition = partition.rstrip("*")
        idle = int(cpu_state.split("/")[1])
        slots = idle // cpus
        if memory_mb:
            slots = min(slots, max(0, int(memory) - int(allocated)) // memory_mb)
        partitions[partition][node] = slots if state in {"idle", "mixed"} else 0
    regular, extra = partitions[primary], partitions[fallback]
    if not regular or not extra:
        raise ValueError("incomplete partition inventory")
    return sum(regular.values()), sum(slots for node, slots in extra.items() if node not in regular)


def plan_submissions(config, counts: AllocationCounts, *, normal: int, target: int,
                     app_target: int, queued: int, room: int) -> tuple[int, int]:
    """Split new demand, also covering primary tasks waiting for priority/resources."""
    normal = min(normal, room)
    fallback = config.fallback
    shortage = target - counts.live + counts.blocked
    limit = min(queued, app_target - counts.short, shortage, room)
    if limit <= 0:
        return normal, 0
    try:
        result = subprocess.run(
            [find_command("sinfo") or "sinfo", "-N", "--exact", "-h", "-p",
             f"{config.partition},{fallback.partition}", "-O",
             "NodeList:32,Partition:32,StateLong:20,CPUsState:24,Memory:16,AllocMem:16"],
            check=True, capture_output=True, text=True, timeout=3,
        )
        regular, extra = free_slots(result.stdout, config.partition, fallback.partition,
                                    config.cpus_per_task, config.memory_mb)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        launcher_log(f"fallback inventory unavailable ({type(exc).__name__}), using primary only")
        return normal, 0
    # Give primary slots first use of a tight submission budget. Existing
    # pending primary tasks already compete for those same slots.
    reserve = min(normal, max(0, regular - counts.blocked))
    short = max(0, min(limit, room - reserve, shortage - regular, extra - counts.pending_short))
    return max(0, normal - short), short


def claim_deadline(fallback: Fallback) -> int:
    # The allocation can spend time staging before Python starts. Never grant a
    # fresh walltime budget based on process start, including after a restart.
    try:
        end = int(os.environ.get("SLURM_JOB_END_TIME", "0"))
        start = int(os.environ.get("SLURM_JOB_START_TIME", "0"))
    except ValueError:
        return 0
    if start > 0:
        configured_end = start + fallback.minutes * 60
        end = min(end, configured_end) if end else configured_end
    return max(0, end - fallback.drain_seconds)
