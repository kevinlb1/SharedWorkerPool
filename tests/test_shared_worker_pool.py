from __future__ import annotations

import errno
import json
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from shared_worker_pool import runtime as runtime_module
from shared_worker_pool import pool as pool_module
from shared_worker_pool import (
    AppNeed,
    PoolAppProfile,
    PoolConfig,
    PoolScaleState,
    WarmLeaseLockTimeout,
    WarmLeaseStateError,
    active_persistent_warm_leases,
    app_need_from_status,
    candidate_apps,
    claim_persistent_warm_app,
    desired_pool_submissions,
    dispatch_required_worker_version,
    dispatch_state_has_activity,
    host_load_cpu_basis,
    host_load_is_high,
    heartbeat_persistent_warm_lease,
    pool_worker_config_version,
    pool_worker_should_retire,
    resource_admission,
    release_persistent_warm_lease,
    read_dispatch_state_needs,
    read_dispatch_state_payload,
    write_dispatch_state,
)
from shared_worker_pool.pool import (
    app_worker_command,
    poll_launcher_once,
    refresh_dispatch_state_from_worker,
    run_persistent_app_worker,
)
from shared_worker_pool.runtime import LauncherRequestError
from shared_worker_pool.partitions import Fallback, claim_deadline


def _config(root: Path, apps: tuple[PoolAppProfile, ...]) -> PoolConfig:
    return PoolConfig(
        config_path=root / "pool.json",
        apps=apps,
        launcher_id="test-launcher",
        partition="ada_cpu_long",
        job_name="shared-worker-auto",
        submit_script=root / "submit.sh",
        source_dir=root,
        slurm_user="kevinlb",
        max_jobs=32,
        max_submit_per_cycle=8,
        min_idle_workers=0,
        poll_seconds=10,
        launcher_active_poll_seconds=3,
        launcher_idle_poll_seconds=15,
        launcher_idle_backoff_after_seconds=120,
        worker_poll_seconds=3,
        worker_idle_timeout_seconds=300,
        worker_max_runtime_seconds=0,
        worker_task_timeout_seconds=0,
        dispatch_state_path=root / "dispatch_state.json",
        dispatch_state_ttl_seconds=20,
        output_dir=root / "logs",
        time_limit="12:00:00",
        cpus_per_task=2,
        memory_mb=6000,
        auto_pull=False,
    )


def _synthetic_ready_quarantine(
    lock_path: Path,
    *,
    action: str,
    token: str,
) -> tuple[Path, tuple[int, int]]:
    label = "released" if action == "release" else "stale"
    pending = lock_path.with_name(f".{lock_path.name}.{label}.{token}.pending")
    pending.mkdir()
    metadata = pending.lstat()
    identity = (metadata.st_dev, metadata.st_ino)
    ready = pool_module._ready_warm_lock_quarantine_path(
        lock_path,
        action=action,
        token=token,
    )
    pending.rename(ready)
    return ready, identity


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.app = PoolAppProfile("batch", "https://example.test", self.root / "token", self.root,
                                  "python", "example.worker", "caida")
        self.fallback = Fallback("short", "batch", 180, 1500)
        self.config = replace(_config(self.root, (self.app,)), fallback=self.fallback)
        self.inventory = """a ada_cpu_long mixed 28/4/0/32 96000 84000
a short mixed 28/4/0/32 96000 84000
b short mixed 12/20/0/32 96000 72000
c short drained 0/32/0/32 96000 0"""
        self.status = {"clusterWorkersEnabled": True, "jobs": {"queuedUnclaimed": 8, "runningTotal": 0}}

    def poll(self, rows, *, inventory=None, config=None):
        with (patch.object(pool_module, "fetch_app_status", return_value=self.status),
              patch.object(pool_module, "slurm_job_rows", return_value=rows),
              patch.object(pool_module, "submit_pool_workers", return_value="sent") as submit,
              patch("subprocess.run", return_value=Mock(stdout=self.inventory if inventory is None else inventory))):
            poll_launcher_once(config or self.config)
            return [(args[0].partition, args[0].time_limit, args[1]) for args, _ in submit.call_args_list]

    def test_shared_nodes_count_once_and_short_is_memory_limited(self):
        self.assertEqual(self.poll([]), [("ada_cpu_long", "12:00:00", 4), ("short", "180", 4)])
        self.assertEqual(self.poll([], inventory="broken"), [("ada_cpu_long", "12:00:00", 8)])
        self.assertEqual(self.poll([], config=replace(self.config, max_jobs=3)),
                         [("ada_cpu_long", "12:00:00", 2), ("short", "180", 1)])
        self.assertEqual(self.poll([], inventory=self.inventory.replace("28/4", "0/32").replace("84000", "0")),
                         [("ada_cpu_long", "12:00:00", 8)])

    def test_submission_marks_only_short_tasks(self):
        short = replace(self.config, partition="short", time_limit="180")
        with patch("subprocess.run", return_value=Mock(stdout="ok")) as submit:
            pool_module.submit_pool_workers(short, 2)
            env = submit.call_args.kwargs["env"]
            self.assertEqual(env["SHARED_POOL_FALLBACK_APP"], "batch")
            self.assertEqual(env["TIME_LIMIT"], "180")
            self.assertEqual(env["PARTITION"], "short")
            self.assertEqual(env["JOB_NAME"], self.config.job_name)
            pool_module.submit_pool_workers(self.config, 1)
            self.assertNotIn("SHARED_POOL_FALLBACK_APP", submit.call_args.kwargs["env"])

    def test_pending_long_arrays_allow_bounded_fallback_without_repeating(self):
        rows = ["ada_cpu_long|RUNNING|a"] * 3 + ["ada_cpu_long|PENDING|(Priority)"] * 5
        self.assertEqual(self.poll(rows), [("short", "180", 3)])
        self.assertEqual(self.poll(rows + ["short|PENDING|(Resources)"] * 3), [])
        self.assertEqual(self.poll(rows, config=replace(self.config, max_jobs=8)), [])
        self.assertEqual(self.poll(["ada_cpu_long|PENDING|(Dependency)"] * 8), [])
        self.assertEqual(self.poll(rows, config=replace(self.config, max_submit_per_cycle=1)),
                         [("short", "180", 1)])

    def test_short_allocations_cannot_mask_other_apps_or_bypass_drain(self):
        other = replace(self.app, name="other")
        self.assertEqual(self.poll(["short|RUNNING|b"] * 6, config=replace(self.config, apps=(other,))),
                         [("ada_cpu_long", "12:00:00", 8)])
        self.status["restartDrainActive"] = True
        self.assertEqual(self.poll(["ada_cpu_long|PENDING|(Resources)"]), [])

    def test_deadline_and_app_restriction_survive_multi_prompt_delegate(self):
        needs = [AppNeed("other", 999, 0, 1), AppNeed("batch", 2, 0, 1)]
        config = replace(self.config, apps=(self.app, replace(self.app, name="other")))
        now = [10000]
        def finish(app, **kwargs):
            self.assertEqual(app.name, "batch")
            self.assertEqual(app.env["SHARED_POOL_CLAIM_DEADLINE"], "19300")
            now[0] = 19400
            return 0
        with (patch.dict("os.environ", {"SLURM_JOB_PARTITION": "short", "SLURM_JOB_START_TIME": "10000",
                                        "SLURM_JOB_END_TIME": "20800"}, clear=True),
              patch("time.time", side_effect=lambda: now[0]),
              patch.object(pool_module, "pool_worker_should_retire", return_value=False),
              patch.object(pool_module, "read_dispatch_state_needs", return_value=needs),
              patch.object(pool_module, "claim_persistent_warm_app") as warm,
              patch.object(pool_module, "run_app_worker_once", side_effect=finish) as run):
            self.assertEqual(pool_module.run_pool_worker(config, worker_id="test", scratch_root=self.root), 0)
            run.assert_called_once()
            warm.assert_not_called()

    def test_missing_allocation_times_fail_closed_and_shorter_end_wins(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(claim_deadline(self.fallback), 0)
        with patch.dict("os.environ", {"SLURM_JOB_START_TIME": "5000"}, clear=True):
            self.assertEqual(claim_deadline(self.fallback), 14300)
        with patch.dict("os.environ", {"SLURM_JOB_START_TIME": "5000", "SLURM_JOB_END_TIME": "15000"}):
            self.assertEqual(claim_deadline(self.fallback), 13500)


class SharedWorkerPoolTests(unittest.TestCase):
    def test_caida_scales_from_fresh_worker_admission_capacity(self) -> None:
        app = PoolAppProfile("caida", "https://example.test", Path("token"), Path("."),
                             "python", "app.worker", "caida", worker_capacity=8)
        workers = [
            {"id": f"shared-{i}-caida", "capacity": 2, "activeJobs": 2,
             "lastSeenAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            for i in range(4)
        ]
        status = {"remoteWorkersEnabled": True, "workers": workers,
                  "jobs": {"queuedUnclaimed": 8, "runningTotal": 8}}
        need = app_need_from_status(app, status)
        self.assertEqual(need.target_workers, 8)
        self.assertEqual(pool_module.app_need_from_payload(pool_module.app_need_to_payload(need)), need)
        workers[0]["activeJobs"] = 0
        self.assertEqual(app_need_from_status(app, status).target_workers, 7)

    def test_slurm_count_expands_pending_array_tasks(self) -> None:
        def squeue(command, **kwargs):
            rows = "123_0\n123_1\n123_2\n456\n" if "--array" in command else "123_[0-2]\n456\n"
            return subprocess.CompletedProcess(command, 0, stdout=rows)

        with patch.object(runtime_module, "find_command", return_value="/bin/squeue"), \
                patch.object(runtime_module.subprocess, "run", side_effect=squeue) as run:
            self.assertEqual(runtime_module.live_slurm_job_count("shared-worker", "example"), 4)
        self.assertIn("example", run.call_args.args[0])

    def test_startup_burst_does_not_repeat_while_workers_are_pending(self) -> None:
        needs = [AppNeed(name="caida", queued_units=160, running_units=0, worker_capacity=8)]
        live = 0
        for _ in range(10):
            live += desired_pool_submissions(
                needs, live_slurm_jobs=live, min_idle_workers=0,
                max_jobs=240, max_submit_per_cycle=96,
                app_start_burst_workers=2, app_start_burst_overcommit=4,
            )
        self.assertEqual(live, 20)

    def test_startup_burst_uses_only_missing_unregistered_capacity(self) -> None:
        needs = [
            AppNeed(name="busy", queued_units=0, running_units=16, worker_capacity=8),
            AppNeed(name="new", queued_units=16, running_units=0, worker_capacity=8),
        ]
        for live, expected in [(2, 2), (3, 1), (4, 0)]:
            self.assertEqual(desired_pool_submissions(
                needs, live_slurm_jobs=live, min_idle_workers=0,
                max_jobs=2, max_submit_per_cycle=4,
                app_start_burst_workers=2, app_start_burst_overcommit=4,
            ), expected)

    def test_host_load_threshold_uses_visible_host_cpus(self) -> None:
        self.assertEqual(host_load_cpu_basis(allocated_cpus=2, visible_cpus=32), 32)
        self.assertFalse(
            host_load_is_high(
                24.0,
                allocated_cpus=2,
                visible_cpus=32,
                max_load_per_cpu=3.0,
            )
        )
        self.assertTrue(
            host_load_is_high(
                97.0,
                allocated_cpus=2,
                visible_cpus=32,
                max_load_per_cpu=3.0,
            )
        )

    def test_host_load_threshold_never_shrinks_below_allocation(self) -> None:
        self.assertEqual(host_load_cpu_basis(allocated_cpus=64, visible_cpus=32), 64)
        self.assertFalse(
            host_load_is_high(
                95.0,
                allocated_cpus=64,
                visible_cpus=32,
                max_load_per_cpu=1.5,
            )
        )
        self.assertTrue(
            host_load_is_high(
                96.0,
                allocated_cpus=64,
                visible_cpus=32,
                max_load_per_cpu=1.5,
            )
        )

    def test_resource_admission_preserves_capacity_when_full(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(runtime_module, "free_disk_bytes", return_value=100 * 1024 * 1024 * 1024), \
                patch.object(runtime_module, "meminfo_bytes", return_value={"MemAvailable": 96 * 1024 * 1024 * 1024}), \
                patch.object(runtime_module, "process_forest_resources", return_value={"rssBytes": 1024, "cpuTicks": 0, "processCount": 1}), \
                patch.object(runtime_module, "current_load_average", return_value=(1.0, 1.0, 1.0)):
                admission = resource_admission(
                    scratch_root=root,
                    configured_capacity=2,
                    active_work=2,
                    allocated_cpus=16,
                    allocated_memory_mb=48000,
                    max_load_per_cpu=3.0,
                    min_free_memory_mb=4096.0,
                    memory_reserve_per_work_mb=1024.0,
                    min_free_disk_mb=0.0,
                    work_label="turn",
                )

            self.assertFalse(admission.allowed)
            self.assertEqual(admission.advertised_capacity, 2)
            self.assertIn("configured turn capacity", admission.reason)

    def test_resource_admission_can_advertise_zero_capacity(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(runtime_module, "free_disk_bytes", return_value=100 * 1024 * 1024 * 1024), \
                patch.object(runtime_module, "meminfo_bytes", return_value={"MemAvailable": 128 * 1024 * 1024}), \
                patch.object(runtime_module, "process_forest_resources", return_value={"rssBytes": 0, "cpuTicks": 0, "processCount": 1}), \
                patch.object(runtime_module, "current_load_average", return_value=(0.0, 0.0, 0.0)):
                admission = resource_admission(
                    scratch_root=root,
                    configured_capacity=8,
                    active_work=0,
                    allocated_cpus=16,
                    allocated_memory_mb=48000,
                    max_load_per_cpu=0.0,
                    min_free_memory_mb=4096.0,
                    memory_reserve_per_work_mb=1024.0,
                    min_free_disk_mb=0.0,
                )

            self.assertFalse(admission.allowed)
            self.assertEqual(admission.advertised_capacity, 0)
            self.assertIn("memory headroom", admission.reason)

    def test_resource_admission_uses_visible_host_cpus_for_load(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(runtime_module, "free_disk_bytes", return_value=100 * 1024 * 1024 * 1024), \
                patch.object(runtime_module, "meminfo_bytes", return_value={"MemAvailable": 96 * 1024 * 1024 * 1024}), \
                patch.object(runtime_module, "process_forest_resources", return_value={"rssBytes": 0, "cpuTicks": 0, "processCount": 1}), \
                patch.object(runtime_module, "current_load_average", return_value=(24.0, 24.0, 24.0)), \
                patch.object(runtime_module.os, "cpu_count", return_value=32):
                admission = resource_admission(
                    scratch_root=root,
                    configured_capacity=4,
                    active_work=0,
                    allocated_cpus=2,
                    allocated_memory_mb=6000,
                    max_load_per_cpu=3.0,
                    min_free_memory_mb=4096.0,
                    memory_reserve_per_work_mb=1024.0,
                    min_free_disk_mb=0.0,
                )

            self.assertTrue(admission.allowed)
            self.assertEqual(admission.metrics["allocatedCpus"], 2)
            self.assertEqual(admission.metrics["visibleCpus"], 32)
            self.assertEqual(admission.metrics["hostLoadCpuBasis"], 32)

    def test_sums_app_needs_with_capacity(self) -> None:
        needs = [
            AppNeed(name="caida", queued_units=4, running_units=1, worker_capacity=1),
            AppNeed(name="codingworkspace", queued_units=64, running_units=0, worker_capacity=32),
        ]

        self.assertEqual(
            desired_pool_submissions(
                needs,
                live_slurm_jobs=2,
                min_idle_workers=5,
                max_jobs=400,
                max_submit_per_cycle=100,
            ),
            10,
        )

    def test_warm_request_submits_waiting_worker(self) -> None:
        needs = [
            AppNeed(
                name="codingworkspace",
                queued_units=0,
                running_units=0,
                worker_capacity=4,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            ),
        ]

        self.assertEqual(
            desired_pool_submissions(
                needs,
                live_slurm_jobs=0,
                min_idle_workers=0,
                max_jobs=400,
                max_submit_per_cycle=100,
                now=1000,
            ),
            1,
        )

    def test_warm_request_is_spare_capacity_beyond_running_work(self) -> None:
        needs = [
            AppNeed(
                name="codingworkspace",
                queued_units=0,
                running_units=4,
                worker_capacity=4,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            ),
        ]

        self.assertEqual(
            desired_pool_submissions(
                needs,
                live_slurm_jobs=1,
                min_idle_workers=0,
                max_jobs=400,
                max_submit_per_cycle=100,
                now=1000,
            ),
            1,
        )

    def test_expiring_persistent_child_does_not_hide_capacity_needed_by_other_app(self) -> None:
        needs = [
            AppNeed(name="caida", queued_units=4, running_units=0, worker_capacity=4),
            AppNeed(name="codingworkspace", queued_units=0, running_units=0, worker_capacity=4),
        ]

        self.assertEqual(
            desired_pool_submissions(
                needs,
                live_slurm_jobs=1,
                min_idle_workers=0,
                max_jobs=400,
                max_submit_per_cycle=100,
                persistent_warm_tail_workers=1,
            ),
            1,
        )

    def test_persistent_warm_lease_assigns_exactly_one_worker_and_recovers_stale_owner(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                worker_capacity=4,
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=4,
                warm_requested_workers=1,
                warm_request_expires_at=1005,
            )

            self.assertEqual(
                claim_persistent_warm_app(config, [need], worker_id="worker-a", now=1000),
                app,
            )
            self.assertIsNone(claim_persistent_warm_app(config, [need], worker_id="worker-b", now=1001))
            self.assertEqual(
                [(item["app"], item["worker_id"]) for item in active_persistent_warm_leases(config, now=1001)],
                [("codingworkspace", "worker-a")],
            )
            self.assertTrue(
                heartbeat_persistent_warm_lease(
                    config,
                    app_name=app.name,
                    worker_id="worker-a",
                    now=1010,
                )
            )
            renewed_need = replace(need, warm_request_expires_at=2000)
            self.assertIsNone(claim_persistent_warm_app(config, [renewed_need], worker_id="worker-b", now=1039))
            self.assertEqual(
                claim_persistent_warm_app(config, [renewed_need], worker_id="worker-b", now=1041),
                app,
            )
            release_persistent_warm_lease(
                config,
                app_name=app.name,
                worker_id="worker-b",
                now=1042,
            )
            self.assertEqual(active_persistent_warm_leases(config, now=1042), [])

    def test_concurrent_persistent_warm_claims_select_exactly_one_worker(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )
            barrier = threading.Barrier(12)

            def claim(index: int) -> str | None:
                barrier.wait(timeout=2)
                claimed = claim_persistent_warm_app(
                    config,
                    [need],
                    worker_id=f"worker-{index}",
                    now=1000,
                )
                return claimed.name if claimed else None

            with ThreadPoolExecutor(max_workers=12) as executor:
                results = list(executor.map(claim, range(12)))

            self.assertEqual(results.count(app.name), 1)
            self.assertEqual(len(active_persistent_warm_leases(config, now=1000)), 1)

    def test_persistent_warm_lock_is_nfs_safe_bounded_and_recovers_stale_owner(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = replace(
                _config(root, (app,)),
                warm_lease_lock_timeout_seconds=0.01,
                warm_lease_lock_stale_seconds=30,
            )
            ownership = pool_module._acquire_warm_lease_lock(config)
            with self.assertRaises(WarmLeaseLockTimeout):
                pool_module._acquire_warm_lease_lock(config)
            pool_module._release_warm_lease_lock(ownership)

            # Recovery performs filesystem I/O. Keep the contention timeout
            # assertion above short without making recovery a 10ms speed test.
            config = replace(config, warm_lease_lock_timeout_seconds=0.5)
            lock_path = pool_module.warm_lease_lock_path(config)
            lock_path.mkdir(mode=0o700)
            owner_path = lock_path / "owner.json"
            stale_at = time.time() - 120
            owner_path.write_text(
                json.dumps(
                    {
                        "version": pool_module.WARM_LOCK_OWNER_VERSION,
                        "token": "dead-owner",
                        "created_at": stale_at,
                    }
                ),
                encoding="utf-8",
            )
            owner_path.touch()
            pool_module.os.utime(owner_path, (stale_at, stale_at))
            pool_module.os.utime(lock_path, (stale_at, stale_at))
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=time.time() + 60,
            )
            with patch("shared_worker_pool.pool.fcntl.flock", side_effect=OSError(37, "No locks available")) as flock:
                self.assertEqual(claim_persistent_warm_app(config, [need], worker_id="worker-a"), app)
            flock.assert_not_called()

    def test_old_lock_owner_cannot_release_replacement(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root, ())
            old = pool_module._acquire_warm_lease_lock(config)
            moved = root / "old-lock"
            old.path.rename(moved)
            replacement = pool_module._acquire_warm_lease_lock(config)

            pool_module._release_warm_lease_lock(old)
            self.assertTrue(replacement.path.is_dir())
            self.assertEqual(
                json.loads((replacement.path / "owner.json").read_text(encoding="utf-8"))["token"],
                replacement.token,
            )

            pool_module._release_warm_lease_lock(replacement)
            pool_module._remove_recovered_warm_lock(moved)

    def test_transient_nfs_enotempty_after_release_does_not_fail_claim(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = replace(
                _config(root, (app,)),
                warm_lease_cleanup_timeout_seconds=0.1,
            )
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )
            real_rmdir = pool_module.os.rmdir
            release_attempts = 0

            def transient_enotempty(path: object, *args: object, **kwargs: object) -> None:
                nonlocal release_attempts
                if ".released." in Path(path).name:
                    release_attempts += 1
                    if release_attempts == 1:
                        raise OSError(errno.ENOTEMPTY, "simulated delayed NFS directory entry")
                real_rmdir(path, *args, **kwargs)

            with patch.object(pool_module.os, "rmdir", side_effect=transient_enotempty):
                self.assertEqual(
                    claim_persistent_warm_app(config, [need], worker_id="worker-a", now=1000),
                    app,
                )

            self.assertGreaterEqual(release_attempts, 2)
            self.assertFalse(pool_module.warm_lease_lock_path(config).exists())
            self.assertEqual(list(root.glob(".warm_leases.json.lock.d.released.*")), [])
            state = json.loads((root / "warm_leases.json").read_text(encoding="utf-8"))
            self.assertEqual(state["leases"][0]["worker_id"], "worker-a")

    def test_persistent_nfs_enotempty_does_not_fail_claim_or_heartbeat(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = replace(
                _config(root, (app,)),
                warm_lease_cleanup_timeout_seconds=0.0,
                warm_lease_cleanup_defer_seconds=0.0,
            )
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )
            real_rmdir = pool_module.os.rmdir

            def persistent_enotempty(path: object, *args: object, **kwargs: object) -> None:
                if ".released." in Path(path).name:
                    raise OSError(errno.ENOTEMPTY, "simulated persistent NFS directory entry")
                real_rmdir(path, *args, **kwargs)

            with patch.object(
                pool_module.os,
                "rmdir",
                side_effect=persistent_enotempty,
            ), patch.object(
                pool_module,
                "launcher_log",
                side_effect=BrokenPipeError("simulated unavailable Slurm output stream"),
            ):
                self.assertEqual(
                    claim_persistent_warm_app(config, [need], worker_id="worker-a", now=1000),
                    app,
                )
                self.assertTrue(
                    heartbeat_persistent_warm_lease(
                        config,
                        app_name=app.name,
                        worker_id="worker-a",
                        now=1001,
                    )
                )
                self.assertEqual(
                    [lease["worker_id"] for lease in active_persistent_warm_leases(config, now=1001)],
                    ["worker-a"],
                )

            self.assertFalse(pool_module.warm_lease_lock_path(config).exists())
            quarantines = list(root.glob(".warm_leases.json.lock.d.released.*"))
            self.assertGreaterEqual(len(quarantines), 3)
            state = json.loads((root / "warm_leases.json").read_text(encoding="utf-8"))
            self.assertEqual(state["leases"][0]["heartbeat_at"], 1001)

            pool_module._cleanup_old_warm_lock_quarantines(config)
            self.assertEqual(list(root.glob(".warm_leases.json.lock.d.released.*")), [])

    def test_post_detach_cleanup_and_log_exceptions_do_not_mask_claim(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )

            with patch.object(
                pool_module,
                "_remove_recovered_warm_lock",
                side_effect=RuntimeError("simulated cleanup defect"),
            ), patch.object(
                pool_module,
                "launcher_log",
                side_effect=BrokenPipeError("simulated unavailable Slurm output stream"),
            ):
                self.assertEqual(
                    claim_persistent_warm_app(config, [need], worker_id="worker-a", now=1000),
                    app,
                )

            state = json.loads((root / "warm_leases.json").read_text(encoding="utf-8"))
            self.assertEqual(state["leases"][0]["worker_id"], "worker-a")
            self.assertFalse(pool_module.warm_lease_lock_path(config).exists())

    def test_nfs_silly_rename_and_unknown_entries_are_deferred_safely(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = replace(
                _config(root, ()),
                warm_lease_cleanup_defer_seconds=0.0,
            )
            lock_path = pool_module.warm_lease_lock_path(config)
            nfs_quarantine, identity = _synthetic_ready_quarantine(
                lock_path,
                action="release",
                token="a" * 32,
            )
            nfs_entry = nfs_quarantine / ".nfs12345678"
            nfs_entry.write_text("still open remotely", encoding="utf-8")

            self.assertFalse(
                pool_module._remove_recovered_warm_lock(
                    nfs_quarantine,
                    expected_identity=identity,
                    timeout_seconds=0.0,
                )
            )
            self.assertTrue(nfs_entry.exists())
            nfs_entry.unlink()
            pool_module._cleanup_old_warm_lock_quarantines(config)
            self.assertFalse(nfs_quarantine.exists())

            unknown_quarantine, _identity = _synthetic_ready_quarantine(
                lock_path,
                action="release",
                token="b" * 32,
            )
            unknown = unknown_quarantine / "unexpected"
            unknown.write_text("preserve me", encoding="utf-8")
            pool_module._cleanup_old_warm_lock_quarantines(config)
            self.assertEqual(unknown.read_text(encoding="utf-8"), "preserve me")

            malformed_quarantine = lock_path.with_name(f".{lock_path.name}.released.not-a-uuid")
            malformed_quarantine.mkdir()
            pool_module._cleanup_old_warm_lock_quarantines(config)
            self.assertTrue(malformed_quarantine.is_dir())

            crowded_quarantine, crowded_identity = _synthetic_ready_quarantine(
                lock_path,
                action="release",
                token="d" * 32,
            )
            for index in range(pool_module.WARM_LOCK_QUARANTINE_ENTRY_LIMIT + 1):
                (crowded_quarantine / f".nfs{index:08d}").write_text("busy", encoding="utf-8")
            self.assertFalse(
                pool_module._remove_recovered_warm_lock(
                    crowded_quarantine,
                    expected_identity=crowded_identity,
                    timeout_seconds=0.0,
                )
            )
            self.assertEqual(
                len(list(crowded_quarantine.iterdir())),
                pool_module.WARM_LOCK_QUARANTINE_ENTRY_LIMIT + 1,
            )

    def test_quarantine_cleanup_refuses_observed_replacement_and_symlink(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root, ())
            lock_path = pool_module.warm_lease_lock_path(config)
            quarantine, original_identity = _synthetic_ready_quarantine(
                lock_path,
                action="release",
                token="c" * 32,
            )
            moved = root / "detached-original"
            quarantine.rename(moved)
            quarantine.mkdir()
            replacement_owner = quarantine / "owner.json"
            replacement_owner.write_text("replacement", encoding="utf-8")

            self.assertFalse(
                pool_module._remove_recovered_warm_lock(
                    quarantine,
                    expected_identity=original_identity,
                    timeout_seconds=0.0,
                )
            )
            self.assertEqual(replacement_owner.read_text(encoding="utf-8"), "replacement")

            quarantine.rename(root / "replacement-directory")
            target = root / "symlink-target"
            target.mkdir()
            target_owner = target / "owner.json"
            target_owner.write_text("target", encoding="utf-8")
            quarantine.symlink_to(target, target_is_directory=True)
            self.assertFalse(
                pool_module._remove_recovered_warm_lock(
                    quarantine,
                    expected_identity=original_identity,
                    timeout_seconds=0.0,
                )
            )
            self.assertEqual(target_owner.read_text(encoding="utf-8"), "target")
            pool_module._cleanup_old_warm_lock_quarantines(replace(config, warm_lease_cleanup_defer_seconds=0))
            self.assertEqual(target_owner.read_text(encoding="utf-8"), "target")

    def test_sweeper_cannot_remove_quarantine_before_release_verification(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = replace(
                _config(root, ()),
                warm_lease_cleanup_defer_seconds=0.0,
            )
            ownership = pool_module._acquire_warm_lease_lock(config)
            rename_completed = threading.Event()
            allow_rename_to_return = threading.Event()
            release_errors: list[BaseException] = []
            real_rename = pool_module.os.rename

            def controlled_rename(source: object, destination: object) -> None:
                if Path(source) == ownership.path and threading.current_thread().name == "paused-release":
                    real_rename(source, destination)
                    rename_completed.set()
                    if not allow_rename_to_return.wait(timeout=2):
                        raise TimeoutError("test did not resume release")
                    return
                real_rename(source, destination)

            def release() -> None:
                try:
                    pool_module._release_warm_lease_lock(ownership)
                except BaseException as exc:
                    release_errors.append(exc)

            with patch.object(pool_module.os, "rename", side_effect=controlled_rename):
                thread = threading.Thread(target=release, name="paused-release")
                thread.start()
                try:
                    self.assertTrue(rename_completed.wait(timeout=2))
                    pending = list(root.glob(".warm_leases.json.lock.d.released.*.pending"))
                    self.assertEqual(len(pending), 1)
                    pool_module._cleanup_old_warm_lock_quarantines(config)
                    self.assertTrue(pending[0].is_dir())
                    self.assertTrue((pending[0] / "owner.json").is_file())
                finally:
                    allow_rename_to_return.set()
                    thread.join(timeout=2)

            self.assertFalse(thread.is_alive())
            self.assertEqual(release_errors, [])
            self.assertEqual(list(root.glob(".warm_leases.json.lock.d.released.*")), [])

    def test_stale_recovery_cleanup_enotempty_still_acquires_replacement(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = replace(
                _config(root, ()),
                warm_lease_lock_timeout_seconds=0.5,
                warm_lease_lock_stale_seconds=0.1,
                warm_lease_cleanup_timeout_seconds=0.0,
            )
            old = pool_module._acquire_warm_lease_lock(config)
            owner_path = old.path / "owner.json"
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            stale_at = time.time() - 1
            owner["created_at"] = stale_at
            owner_path.write_text(json.dumps(owner), encoding="utf-8")
            pool_module.os.utime(owner_path, (stale_at, stale_at))
            pool_module.os.utime(old.path, (stale_at, stale_at))
            real_rmdir = pool_module.os.rmdir

            def stale_enotempty(path: object, *args: object, **kwargs: object) -> None:
                if ".stale." in Path(path).name:
                    raise OSError(errno.ENOTEMPTY, "simulated delayed NFS directory entry")
                real_rmdir(path, *args, **kwargs)

            with patch.object(pool_module.os, "rmdir", side_effect=stale_enotempty):
                replacement = pool_module._acquire_warm_lease_lock(config)

            self.assertTrue(replacement.path.is_dir())
            self.assertNotEqual((replacement.device, replacement.inode), (old.device, old.inode))
            pool_module._release_warm_lease_lock(old)
            pool_module._release_warm_lease_lock(replacement)

    def test_sigterm_during_transition_is_delivered_after_lock_detaches(self) -> None:
        for action in ("release", "recover"):
            with self.subTest(action=action), TemporaryDirectory() as tmp:
                config = _config(Path(tmp), ())
                lock_path = pool_module.warm_lease_lock_path(config)
                canonical_at_delivery = []
                original_handler = signal.signal(
                    signal.SIGTERM, lambda *_: canonical_at_delivery.append(lock_path.exists())
                )
                rename = pool_module.os.rename

                def interrupt_detach(source, destination):
                    if source == lock_path:
                        self.assertTrue(list(lock_path.glob("transition.*.json")))
                        signal.raise_signal(signal.SIGTERM)
                    rename(source, destination)

                try:
                    with patch.object(pool_module.os, "rename", side_effect=interrupt_detach):
                        if action == "release":
                            owner = pool_module._acquire_warm_lease_lock(config)
                            pool_module._release_warm_lease_lock(owner)
                        else:
                            lock_path.mkdir()
                            now = time.time() + config.warm_lease_lock_stale_seconds + 1
                            self.assertTrue(pool_module._recover_stale_warm_lock(config, lock_path, now=now))
                finally:
                    signal.signal(signal.SIGTERM, original_handler)
                self.assertEqual(canonical_at_delivery, [False])

    def test_pre_detach_release_failure_remains_strict_and_does_not_mask_callback(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root, ())

            with patch.object(
                pool_module.os,
                "rename",
                side_effect=OSError(errno.EIO, "simulated pre-detach failure"),
            ):
                with self.assertRaisesRegex(WarmLeaseStateError, "cannot release"):
                    pool_module._with_warm_lease_lock(config, lambda: "committed")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root, ())

            def fail_callback() -> None:
                raise RuntimeError("primary callback failure")

            with patch.object(
                pool_module.os,
                "rename",
                side_effect=OSError(errno.EIO, "simulated secondary release failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "primary callback failure") as raised:
                    pool_module._with_warm_lease_lock(config, fail_callback)
            self.assertTrue(
                any("release also failed" in note for note in getattr(raised.exception, "__notes__", []))
            )

    def test_stale_recovery_transition_pins_inode_against_owner_release(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = replace(
                _config(root, ()),
                warm_lease_lock_timeout_seconds=0.5,
                warm_lease_lock_stale_seconds=0.1,
            )
            ownership = pool_module._acquire_warm_lease_lock(config)
            owner_path = ownership.path / "owner.json"
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            stale_at = time.time() - 1
            owner["created_at"] = stale_at
            owner_path.write_text(json.dumps(owner), encoding="utf-8")
            pool_module.os.utime(owner_path, (stale_at, stale_at))
            pool_module.os.utime(ownership.path, (stale_at, stale_at))

            rename_entered = threading.Event()
            allow_rename = threading.Event()
            recovery_errors: list[BaseException] = []
            real_rename = pool_module.os.rename

            def controlled_rename(source: object, destination: object) -> None:
                if Path(source) == ownership.path and threading.current_thread().name == "stale-recovery":
                    rename_entered.set()
                    if not allow_rename.wait(timeout=2):
                        raise TimeoutError("test did not release stale recovery")
                real_rename(source, destination)

            def recover() -> None:
                try:
                    pool_module._recover_stale_warm_lock(config, ownership.path, now=time.time())
                except BaseException as exc:
                    recovery_errors.append(exc)

            with patch.object(pool_module.os, "rename", side_effect=controlled_rename):
                thread = threading.Thread(target=recover, name="stale-recovery")
                thread.start()
                self.assertTrue(rename_entered.wait(timeout=2))
                # Recovery owns the inode-tied transition, so the old owner
                # cannot remove or rename a replacement while releasing.
                pool_module._release_warm_lease_lock(ownership)
                allow_rename.set()
                thread.join(timeout=2)

            self.assertFalse(thread.is_alive())
            self.assertEqual(recovery_errors, [])
            replacement = pool_module._acquire_warm_lease_lock(config)
            self.assertTrue(replacement.path.is_dir())
            pool_module._release_warm_lease_lock(replacement)

    def test_malformed_wrong_version_and_io_lease_state_fail_closed(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )
            state_path = pool_module.warm_lease_state_path(config)
            for contents in (
                "{not-json",
                json.dumps({"version": 999, "updated_at": 1000, "leases": []}),
                json.dumps(
                    {
                        "version": pool_module.WARM_LEASE_STATE_VERSION,
                        "updated_at": 1000,
                        "leases": [{"app": app.name, "worker_id": "worker-a", "heartbeat_at": "bad"}],
                    }
                ),
            ):
                state_path.write_text(contents, encoding="utf-8")
                with self.assertRaises(WarmLeaseStateError):
                    claim_persistent_warm_app(config, [need], worker_id="worker-new", now=1000)
                self.assertEqual(state_path.read_text(encoding="utf-8"), contents)

            state_path.unlink()
            with patch.object(pool_module.os, "open", side_effect=OSError("simulated I/O failure")):
                with self.assertRaises(WarmLeaseStateError):
                    claim_persistent_warm_app(config, [need], worker_id="worker-new", now=1000)

    def test_missing_lease_heartbeat_does_not_exceed_app_limit(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )
            self.assertIsNotNone(claim_persistent_warm_app(config, [need], worker_id="worker-b", now=1000))
            self.assertFalse(
                heartbeat_persistent_warm_lease(
                    config,
                    app_name=app.name,
                    worker_id="worker-a",
                    now=1001,
                )
            )
            self.assertEqual(
                [lease["worker_id"] for lease in active_persistent_warm_leases(config, now=1001)],
                ["worker-b"],
            )

    def test_missing_lease_heartbeat_rejects_worker_owned_by_another_app(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            apps = tuple(
                PoolAppProfile(
                    name=name,
                    control_url=f"https://example.test/{name}",
                    token_file=root / f"{name}-token",
                    source_dir=root,
                    python="python3",
                    worker_module=f"{name}.worker",
                    status_mode="codingworkspace",
                    persistent_warm_workers=1,
                )
                for name in ("app-a", "app-b")
            )
            config = _config(root, apps)
            need = AppNeed(
                name="app-a",
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )
            self.assertIsNotNone(claim_persistent_warm_app(config, [need], worker_id="worker-a", now=1000))
            self.assertFalse(
                heartbeat_persistent_warm_lease(
                    config,
                    app_name="app-b",
                    worker_id="worker-a",
                    now=1001,
                )
            )
            leases = active_persistent_warm_leases(config, now=1001)
            self.assertEqual([(lease["app"], lease["worker_id"]) for lease in leases], [("app-a", "worker-a")])

    def test_persistent_warm_lease_refuses_expired_or_draining_request(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            expired = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=999,
            )
            draining = replace(expired, warm_request_expires_at=2000, restart_drain_active=True)

            self.assertIsNone(claim_persistent_warm_app(config, [expired], worker_id="worker-a", now=1000))
            self.assertIsNone(claim_persistent_warm_app(config, [draining], worker_id="worker-a", now=1000))
            self.assertFalse(config.warm_lease_state_path and config.warm_lease_state_path.exists())

    def test_live_child_reasserts_lease_after_state_file_loss(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            need = AppNeed(
                name=app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )
            self.assertIsNotNone(claim_persistent_warm_app(config, [need], worker_id="worker-a", now=1000))
            (root / "warm_leases.json").unlink()

            self.assertTrue(
                heartbeat_persistent_warm_lease(
                    config,
                    app_name=app.name,
                    worker_id="worker-a",
                    now=1001,
                )
            )
            leases = active_persistent_warm_leases(config, now=1001)
            self.assertEqual([(lease["worker_id"], lease.get("recovered")) for lease in leases], [("worker-a", True)])

    def test_fresh_old_version_lease_blocks_duplicate_until_graceful_child_exit(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                worker_args=("--poll-seconds", "1"),
                persistent_warm_workers=1,
            )
            old_config = _config(root, (old_app,))
            new_config = _config(root, (replace(old_app, worker_args=("--poll-seconds", "2")),))
            need = AppNeed(
                name=old_app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=2000,
            )

            self.assertEqual(
                claim_persistent_warm_app(old_config, [need], worker_id="old-worker", now=1000),
                old_app,
            )
            self.assertNotEqual(pool_worker_config_version(old_config), pool_worker_config_version(new_config))
            self.assertIsNone(
                claim_persistent_warm_app(new_config, [need], worker_id="new-worker", now=1001)
            )
            release_persistent_warm_lease(
                old_config,
                app_name=old_app.name,
                worker_id="old-worker",
                now=1002,
            )
            self.assertIsNotNone(
                claim_persistent_warm_app(new_config, [need], worker_id="new-worker", now=1003)
            )

    def test_persistent_child_command_omits_one_shot_flag(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                worker_args=("--idle-timeout-seconds", "600"),
                persistent_warm_workers=1,
            )

            persistent, _scratch, _env = app_worker_command(
                app,
                pool_worker_id="worker-a",
                scratch_root=root / "scratch",
                once=False,
            )
            one_shot, _scratch, _env = app_worker_command(
                app,
                pool_worker_id="worker-a",
                scratch_root=root / "scratch",
                once=True,
            )

            self.assertNotIn("--once", persistent)
            self.assertIn("--once", one_shot)
            self.assertEqual(persistent[-2:], ["--idle-timeout-seconds", "600"])

    def test_persistent_parent_heartbeats_lease_while_child_runs(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            process = Mock()
            process.wait.side_effect = [subprocess.TimeoutExpired("worker", 5), 0]

            with patch("shared_worker_pool.pool.subprocess.Popen", return_value=process), patch(
                "shared_worker_pool.pool.heartbeat_persistent_warm_lease",
                return_value=True,
            ) as heartbeat, patch("shared_worker_pool.pool.release_persistent_warm_lease") as release:
                code = run_persistent_app_worker(
                    config,
                    app,
                    pool_worker_id="worker-a",
                    scratch_root=root / "scratch",
                )

            self.assertEqual(code, 0)
            heartbeat.assert_called_once_with(config, app_name=app.name, worker_id="worker-a")
            release.assert_called_once_with(config, app_name=app.name, worker_id="worker-a")

    def test_persistent_parent_gracefully_drains_once_after_heartbeat_failures(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = replace(_config(root, (app,)), warm_lease_max_heartbeat_failures=3)
            process = Mock()
            process.wait.side_effect = [
                subprocess.TimeoutExpired("worker", 5),
                subprocess.TimeoutExpired("worker", 5),
                subprocess.TimeoutExpired("worker", 5),
                subprocess.TimeoutExpired("worker", 5),
                0,
            ]

            with patch("shared_worker_pool.pool.subprocess.Popen", return_value=process), patch(
                "shared_worker_pool.pool.heartbeat_persistent_warm_lease",
                side_effect=WarmLeaseStateError("unavailable"),
            ) as heartbeat, patch("shared_worker_pool.pool.release_persistent_warm_lease"):
                code = run_persistent_app_worker(
                    config,
                    app,
                    pool_worker_id="worker-a",
                    scratch_root=root / "scratch",
                )

            self.assertEqual(code, 0)
            self.assertEqual(heartbeat.call_count, 3)
            process.send_signal.assert_called_once_with(signal.SIGUSR1)
            process.terminate.assert_not_called()
            process.kill.assert_not_called()

    def test_persistent_parent_gracefully_drains_immediately_after_lease_loss(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            process = Mock()
            process.wait.side_effect = [subprocess.TimeoutExpired("worker", 5), 0]

            with patch("shared_worker_pool.pool.subprocess.Popen", return_value=process), patch(
                "shared_worker_pool.pool.heartbeat_persistent_warm_lease",
                return_value=False,
            ) as heartbeat, patch("shared_worker_pool.pool.release_persistent_warm_lease"):
                code = run_persistent_app_worker(
                    config,
                    app,
                    pool_worker_id="worker-a",
                    scratch_root=root / "scratch",
                )

            self.assertEqual(code, 0)
            heartbeat.assert_called_once_with(config, app_name=app.name, worker_id="worker-a")
            process.send_signal.assert_called_once_with(signal.SIGUSR1)
            process.terminate.assert_not_called()

    def test_persistent_parent_retries_failed_drain_signal_without_killing_child(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            process = Mock()
            process.wait.side_effect = [
                subprocess.TimeoutExpired("worker", 5),
                subprocess.TimeoutExpired("worker", 5),
                0,
            ]
            process.send_signal.side_effect = [OSError("temporary signal failure"), None]

            with patch("shared_worker_pool.pool.subprocess.Popen", return_value=process), patch(
                "shared_worker_pool.pool.heartbeat_persistent_warm_lease",
                return_value=False,
            ) as heartbeat, patch("shared_worker_pool.pool.release_persistent_warm_lease"):
                code = run_persistent_app_worker(
                    config,
                    app,
                    pool_worker_id="worker-a",
                    scratch_root=root / "scratch",
                )

            self.assertEqual(code, 0)
            self.assertEqual(heartbeat.call_count, 1)
            self.assertEqual(process.send_signal.call_args_list, [unittest.mock.call(signal.SIGUSR1)] * 2)
            process.terminate.assert_not_called()

    def test_persistent_parent_cleans_up_child_on_supervisor_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            config = _config(root, (app,))
            process = Mock()
            process.wait.side_effect = [RuntimeError("supervisor failed"), 0]
            process.poll.return_value = None

            with patch("shared_worker_pool.pool.subprocess.Popen", return_value=process), patch(
                "shared_worker_pool.pool.release_persistent_warm_lease"
            ):
                with self.assertRaisesRegex(RuntimeError, "supervisor failed"):
                    run_persistent_app_worker(
                        config,
                        app,
                        pool_worker_id="worker-a",
                        scratch_root=root / "scratch",
                    )

            process.terminate.assert_called_once_with()

    def test_expired_warm_request_does_not_keep_launcher_in_active_poll_mode(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
            )
            config = _config(root, (app,))
            with patch("shared_worker_pool.pool.time.time", return_value=1000):
                write_dispatch_state(
                    config,
                    needs=[
                        AppNeed(
                            name=app.name,
                            queued_units=0,
                            running_units=0,
                            worker_capacity=1,
                            warm_requested_workers=1,
                            warm_request_expires_at=999,
                        )
                    ],
                    live_slurm_jobs=1,
                    desired_submissions=0,
                    submitted_jobs=0,
                    status="idle",
                )
                self.assertFalse(dispatch_state_has_activity(config))

    def test_expired_warm_request_is_filtered_from_submission_demand(self) -> None:
        need = AppNeed(
            name="codingworkspace",
            queued_units=0,
            running_units=0,
            worker_capacity=1,
            warm_requested_workers=1,
            warm_request_expires_at=999,
        )
        self.assertEqual(
            desired_pool_submissions(
                [need],
                live_slurm_jobs=0,
                min_idle_workers=0,
                max_jobs=32,
                max_submit_per_cycle=8,
                now=1000,
            ),
            0,
        )

    def test_status_requires_finite_positive_warm_seconds(self) -> None:
        app = PoolAppProfile(
            name="codingworkspace",
            control_url="https://example.test/CodingWorkspace",
            token_file=Path("/tmp/token"),
            source_dir=Path("/tmp/cw"),
            python="python3",
            worker_module="codingworkspace.worker",
            status_mode="codingworkspace",
            persistent_warm_workers=1,
        )
        for seconds in (0, -1, float("nan"), float("inf"), "bad"):
            need = app_need_from_status(
                app,
                {
                    "remoteWorkersEnabled": True,
                    "turns": {},
                    "warmPool": {"requestedWorkers": 1, "secondsRemaining": seconds},
                },
            )
            self.assertEqual(need.warm_requested_workers, 0)
            self.assertFalse(need.warm_request_is_active())

    def test_malformed_dispatch_expiry_is_rejected_without_crashing(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
            )
            config = _config(root, (app,))
            write_dispatch_state(
                config,
                needs=[
                    AppNeed(
                        name=app.name,
                        queued_units=0,
                        running_units=0,
                        worker_capacity=1,
                        warm_requested_workers=1,
                        warm_request_expires_at=time.time() + 60,
                    )
                ],
                live_slurm_jobs=0,
                desired_submissions=0,
                submitted_jobs=0,
                status="idle",
            )
            original = json.loads(config.dispatch_state_path.read_text(encoding="utf-8"))
            for expires_at in ("bad", float("nan"), float("inf")):
                payload = dict(original)
                payload["expires_at"] = expires_at
                config.dispatch_state_path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertIsNone(read_dispatch_state_payload(config))

            original["apps"][0]["warm_request_expires_at"] = "bad"
            config.dispatch_state_path.write_text(json.dumps(original), encoding="utf-8")
            needs = read_dispatch_state_needs(config)
            self.assertIsNotNone(needs)
            assert needs is not None
            self.assertFalse(needs[0].warm_request_is_active())
            config.dispatch_state_path.write_bytes(b"\xff\xfe\xfd")
            self.assertIsNone(read_dispatch_state_payload(config))

    def test_launcher_counts_fresh_lease_after_persistent_app_is_removed(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            warm_app = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "cw-token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                persistent_warm_workers=1,
            )
            old_config = _config(root, (warm_app,))
            now = time.time()
            warm_need = AppNeed(
                name=warm_app.name,
                queued_units=0,
                running_units=0,
                worker_capacity=1,
                warm_requested_workers=1,
                warm_request_expires_at=now + 60,
            )
            self.assertIsNotNone(
                claim_persistent_warm_app(old_config, [warm_need], worker_id="old-worker", now=now)
            )

            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            new_config = _config(root, (caida,))
            with patch(
                "shared_worker_pool.pool.fetch_app_status",
                return_value={
                    "clusterWorkersEnabled": True,
                    "jobs": {"queuedUnclaimed": 4, "runningTotal": 0},
                },
            ), patch("shared_worker_pool.pool.live_slurm_job_count", return_value=1):
                count = poll_launcher_once(new_config, dry_run=True)

            self.assertEqual(count, 1)

            with patch(
                "shared_worker_pool.pool.fetch_app_status",
                return_value={
                    "clusterWorkersEnabled": True,
                    "jobs": {"queuedUnclaimed": 0, "runningTotal": 0},
                },
            ), patch("shared_worker_pool.pool.live_slurm_job_count", return_value=0):
                self.assertEqual(poll_launcher_once(new_config, dry_run=True), 0)

    def test_launcher_lease_state_failure_uses_fail_closed_tail_accounting(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            codingworkspace = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "cw-token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                worker_capacity=4,
                persistent_warm_workers=1,
            )
            config = _config(root, (caida, codingworkspace))
            state_path = pool_module.warm_lease_state_path(config)
            state_path.write_text("{malformed", encoding="utf-8")

            def status(app: PoolAppProfile, *, launcher_id: str) -> dict[str, object]:
                if app.name == "caida":
                    return {
                        "clusterWorkersEnabled": True,
                        "jobs": {"queuedUnclaimed": 4, "runningTotal": 0},
                    }
                return {
                    "remoteWorkersEnabled": True,
                    "turns": {"queuedUnclaimed": 0, "runningTotal": 0},
                    "warmPool": {"requestedWorkers": 1, "secondsRemaining": 600},
                }

            with patch("shared_worker_pool.pool.fetch_app_status", side_effect=status), patch(
                "shared_worker_pool.pool.live_slurm_job_count",
                return_value=1,
            ):
                count = poll_launcher_once(config, dry_run=True)

            self.assertEqual(count, 1)
            self.assertEqual(state_path.read_text(encoding="utf-8"), "{malformed")

    def test_reads_generic_app_status_modes(self) -> None:
        caida = PoolAppProfile(
            name="caida",
            control_url="https://example.test/CAIDA-Concierge",
            token_file=Path("/tmp/token"),
            source_dir=Path("/tmp/caida"),
            python="python3",
            worker_module="app.worker",
            status_mode="caida",
            worker_capacity=1,
        )
        codingworkspace = PoolAppProfile(
            name="codingworkspace",
            control_url="https://example.test/CodingWorkspace",
            token_file=Path("/tmp/token"),
            source_dir=Path("/tmp/cw"),
            python="python3",
            worker_module="codingworkspace.worker",
            status_mode="codingworkspace",
            worker_capacity=16,
            persistent_warm_workers=1,
        )

        self.assertEqual(
            app_need_from_status(
                caida,
                {
                    "clusterWorkersEnabled": True,
                    "jobs": {"queuedUnclaimed": 3, "runningTotal": 2},
                },
            ).needed_workers,
            3,
        )
        self.assertEqual(
            app_need_from_status(
                codingworkspace,
                {
                    "remoteWorkersEnabled": True,
                    "turns": {"queuedUnclaimed": 33, "runningRemote": 4},
                    "warmPool": {"requestedWorkers": 1, "secondsRemaining": 600},
                },
            ).needed_workers,
            3,
        )
        with patch("shared_worker_pool.pool.time.time", return_value=1000):
            warm_need = app_need_from_status(
                codingworkspace,
                {
                    "remoteWorkersEnabled": True,
                    "turns": {"queuedUnclaimed": 0, "runningRemote": 0},
                    "warmPool": {"requestedWorkers": 4, "secondsRemaining": 600},
                },
            )
        self.assertEqual(warm_need.target_workers_at(now=1000), 1)
        self.assertEqual(warm_need.warm_requested_workers, 1)
        self.assertEqual(warm_need.warm_request_expires_at, 1600)

    def test_launcher_skips_unavailable_app_and_submits_for_healthy_app(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            codingworkspace = PoolAppProfile(
                name="codingworkspace",
                control_url="https://example.test/CodingWorkspace",
                token_file=root / "cw-token",
                source_dir=root,
                python="python3",
                worker_module="codingworkspace.worker",
                status_mode="codingworkspace",
                worker_capacity=4,
            )
            config = _config(root, (caida, codingworkspace))
            object.__setattr__(config, "adaptive_scaling_enabled", True)
            object.__setattr__(config, "adaptive_start_jobs", 16)
            object.__setattr__(config, "adaptive_start_submit_per_cycle", 8)
            object.__setattr__(config, "adaptive_min_jobs", 4)
            object.__setattr__(config, "adaptive_min_submit_per_cycle", 2)
            scale = PoolScaleState(config)

            def fake_status(app: PoolAppProfile, *, launcher_id: str) -> dict[str, object]:
                if app.name == "codingworkspace":
                    raise LauncherRequestError("coding workspace unavailable", status_code=500)
                return {
                    "clusterWorkersEnabled": True,
                    "jobs": {"queuedUnclaimed": 12, "runningTotal": 0},
                }

            with patch("shared_worker_pool.pool.fetch_app_status", side_effect=fake_status), \
                patch("shared_worker_pool.pool.live_slurm_job_count", return_value=0):
                count = poll_launcher_once(config, dry_run=True, scale=scale)

            self.assertEqual(count, 3)
            self.assertEqual(scale.effective_max_jobs, 16)
            self.assertEqual(scale.effective_max_submit_per_cycle, 8)
            self.assertEqual(scale.last_reason, "healthy 1/3")
            payload = json.loads(config.dispatch_state_path.read_text(encoding="utf-8"))
            apps = {item["name"]: item for item in payload["apps"]}
            self.assertTrue(apps["caida"]["enabled"])
            self.assertEqual(apps["caida"]["queued_units"], 12)
            self.assertFalse(apps["codingworkspace"]["enabled"])

    def test_launcher_preserves_dispatch_state_when_all_apps_unavailable(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            config = _config(root, (caida,))
            write_dispatch_state(
                config,
                needs=[AppNeed(name="caida", queued_units=8, running_units=4, worker_capacity=4)],
                live_slurm_jobs=2,
                desired_submissions=1,
                submitted_jobs=1,
                status="previous",
            )

            with patch(
                "shared_worker_pool.pool.fetch_app_status",
                side_effect=LauncherRequestError("caida unavailable", status_code=503),
            ), patch("shared_worker_pool.pool.live_slurm_job_count", side_effect=AssertionError("unexpected squeue")):
                with self.assertRaises(LauncherRequestError):
                    poll_launcher_once(config, dry_run=True)

            payload = json.loads(config.dispatch_state_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "previous")
            self.assertEqual(payload["apps"][0]["queued_units"], 8)

    def test_worker_refresh_preserves_stale_dispatch_when_all_apps_unavailable(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            config = _config(root, (caida,))
            write_dispatch_state(
                config,
                needs=[AppNeed(name="caida", queued_units=8, running_units=4, worker_capacity=4)],
                live_slurm_jobs=2,
                desired_submissions=1,
                submitted_jobs=1,
                status="previous",
            )
            payload = json.loads(config.dispatch_state_path.read_text(encoding="utf-8"))
            payload["expires_at"] = 0
            config.dispatch_state_path.write_text(json.dumps(payload), encoding="utf-8")

            with patch(
                "shared_worker_pool.pool.fetch_app_status",
                side_effect=LauncherRequestError("caida unavailable", status_code=503),
            ), patch("shared_worker_pool.pool.live_slurm_job_count", side_effect=AssertionError("unexpected squeue")):
                needs = refresh_dispatch_state_from_worker(config, worker_id="worker-a")

            self.assertIsNotNone(needs)
            assert needs is not None
            self.assertEqual(needs[0].queued_units, 8)
            payload = json.loads(config.dispatch_state_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "previous")
            self.assertEqual(payload["apps"][0]["queued_units"], 8)

    def test_adaptive_scaling_ramps_and_backs_off(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            config = _config(root, (caida,))
            object.__setattr__(config, "max_jobs", 160)
            object.__setattr__(config, "max_submit_per_cycle", 64)
            object.__setattr__(config, "adaptive_scaling_enabled", True)
            object.__setattr__(config, "adaptive_start_jobs", 64)
            object.__setattr__(config, "adaptive_start_submit_per_cycle", 32)
            object.__setattr__(config, "adaptive_min_jobs", 32)
            object.__setattr__(config, "adaptive_min_submit_per_cycle", 8)
            object.__setattr__(config, "adaptive_step_jobs", 16)
            object.__setattr__(config, "adaptive_step_submit_per_cycle", 8)
            object.__setattr__(config, "adaptive_recover_cycles", 2)
            object.__setattr__(config, "adaptive_slow_status_seconds", 2.5)
            scale = PoolScaleState(config)

            scale.record_poll(active=True, control_plane_seconds=0.2, timings={"caida": 0.1, "squeue": 0.1})
            scale.record_poll(active=True, control_plane_seconds=0.2, timings={"caida": 0.08, "squeue": 0.12})
            self.assertEqual(scale.effective_max_jobs, 80)
            self.assertEqual(scale.effective_max_submit_per_cycle, 40)

            scale.record_poll(active=True, control_plane_seconds=3.0, timings={"caida": 0.2, "squeue": 2.8})
            self.assertEqual(scale.effective_max_jobs, 40)
            self.assertEqual(scale.effective_max_submit_per_cycle, 20)

    def test_worker_uses_dispatch_state_without_status_polling(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=1,
            )
            config = _config(root, (caida,))
            write_dispatch_state(
                config,
                needs=[AppNeed(name="caida", queued_units=2, running_units=5, worker_capacity=1)],
                live_slurm_jobs=4,
                desired_submissions=0,
                submitted_jobs=0,
                status="idle",
            )

            with patch("shared_worker_pool.pool.fetch_app_status", side_effect=AssertionError("unexpected HTTP status poll")):
                candidates = candidate_apps(config, worker_id="worker-a")

            self.assertEqual([app.name for app, _need in candidates], ["caida"])
            self.assertEqual(candidates[0][1].queued_units, 2)

    def test_worker_retires_when_dispatch_requires_newer_version(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            caida = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            config = _config(root, (caida,))
            write_dispatch_state(
                config,
                needs=[AppNeed(name="caida", queued_units=1, running_units=0, worker_capacity=4)],
                live_slurm_jobs=1,
                desired_submissions=0,
                submitted_jobs=0,
                status="idle",
            )
            payload = json.loads(config.dispatch_state_path.read_text(encoding="utf-8"))
            expected_version = pool_worker_config_version(config)
            self.assertEqual(payload["required_worker_version"], expected_version)
            self.assertEqual(dispatch_required_worker_version(config), expected_version)
            self.assertFalse(pool_worker_should_retire(config))

            payload["required_worker_version"] = "shared-worker-pool-worker-next"
            config.dispatch_state_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(pool_worker_should_retire(config))

    def test_worker_version_changes_with_delegated_capacity(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = PoolAppProfile(
                name="caida",
                control_url="https://example.test/CAIDA-Concierge",
                token_file=root / "caida-token",
                source_dir=root,
                python="python3",
                worker_module="app.worker",
                status_mode="caida",
                worker_capacity=4,
            )
            old_config = _config(root, (app,))
            new_config = _config(root, (replace(app, worker_capacity=8),))

            self.assertNotEqual(
                pool_worker_config_version(old_config),
                pool_worker_config_version(new_config),
            )

            write_dispatch_state(
                new_config,
                needs=[AppNeed(name="caida", queued_units=1, running_units=0, worker_capacity=8)],
                live_slurm_jobs=1,
                desired_submissions=0,
                submitted_jobs=0,
                status="idle",
            )
            self.assertTrue(pool_worker_should_retire(old_config))
            self.assertFalse(pool_worker_should_retire(new_config))


if __name__ == "__main__":
    unittest.main()
