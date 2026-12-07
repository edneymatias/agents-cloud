"""Tests for provider-abstracted availability probing and polite GPU wait loop."""

from __future__ import annotations

import unittest

from engine.cloud_ai import _AllocationCancelled, _allocate_with_wait
from engine.providers.base import DriverError, SessionHandle


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec


class _ProbeDriver:
    """Driver with a dry-run `check_availability` inventory probe (e.g. RunPod/AWS)."""

    def __init__(self, avail_seq: list[bool]) -> None:
        self.avail_seq = list(avail_seq)
        self.provision_calls: list[str] = []

    def check_availability(self, gpu: str) -> bool | None:
        return self.avail_seq.pop(0) if self.avail_seq else False

    def provision(self, gpu: str, recipe_id: str, on_progress=None, should_cancel=None) -> SessionHandle:
        self.provision_calls.append(gpu)
        return SessionHandle(
            provider="runpod",
            session_id=f"rp-{gpu}",
            gpu=gpu,
            recipe_id=recipe_id,
            remote_port=8085,
            local_port=8085,
        )


class _ColabLikeDriver:
    """Driver without dry-run probe (`check_availability` returns None)."""

    def __init__(self, outcomes: list[Exception | str]) -> None:
        self.outcomes = list(outcomes)
        self.provision_calls: list[str] = []

    def check_availability(self, gpu: str) -> bool | None:
        return None

    def provision(self, gpu: str, recipe_id: str, on_progress=None, should_cancel=None) -> SessionHandle:
        self.provision_calls.append(gpu)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SessionHandle(
            provider="colab",
            session_id=outcome,
            gpu=gpu,
            recipe_id=recipe_id,
            remote_port=8085,
            local_port=8085,
        )


class TestCloudWait(unittest.TestCase):
    def test_probe_driver_skips_provision_until_available(self) -> None:
        clock = _FakeClock()
        driver = _ProbeDriver([False, False, True])
        targets = [{"provider": "runpod", "gpu": "L4"}]
        progress: list[str] = []

        session, _, prov, gpu = _allocate_with_wait(
            targets=targets,
            rid="ace-step",
            on_target_switch=lambda *_: None,
            on_progress=lambda _p, _f, d: progress.append(d),
            wait_seconds=600,
            sleep_fn=clock.sleep,
            clock_fn=clock,
            jitter_fn=lambda: 0,
            driver_getter=lambda _: driver,
        )

        self.assertEqual(prov, "runpod")
        self.assertEqual(gpu, "L4")
        self.assertEqual(session.session_id, "rp-L4")
        self.assertEqual(driver.provision_calls, ["L4"])
        self.assertEqual(clock.sleeps, [60, 70])
        self.assertTrue(any("Waiting for GPU" in msg for msg in progress))

    def test_colab_like_driver_retries_rounds_on_503(self) -> None:
        clock = _FakeClock()
        driver = _ColabLikeDriver(
            [
                DriverError("Colab L4 temporarily unavailable (503)", capacity=True),
                DriverError("Colab A100 temporarily unavailable (503)", capacity=True),
                "omarchy-ace-ok",
            ]
        )
        targets = [
            {"provider": "colab", "gpu": "L4"},
            {"provider": "colab", "gpu": "A100"},
        ]

        session, _, prov, gpu = _allocate_with_wait(
            targets=targets,
            rid="ace-step",
            on_target_switch=lambda *_: None,
            on_progress=lambda *_: None,
            wait_seconds=600,
            sleep_fn=clock.sleep,
            clock_fn=clock,
            jitter_fn=lambda: 0,
            driver_getter=lambda _: driver,
        )

        self.assertEqual(prov, "colab")
        self.assertEqual(gpu, "L4")
        self.assertEqual(session.session_id, "omarchy-ace-ok")
        self.assertEqual(driver.provision_calls, ["L4", "A100", "L4"])
        self.assertEqual(clock.sleeps, [60])

    def test_non_capacity_error_fails_fast_without_waiting(self) -> None:
        clock = _FakeClock()
        driver = _ColabLikeDriver([DriverError("Colab session limit reached (412)")])
        targets = [{"provider": "colab", "gpu": "L4"}]

        with self.assertRaises(DriverError) as ctx:
            _allocate_with_wait(
                targets=targets,
                rid="ace-step",
                on_target_switch=lambda *_: None,
                on_progress=lambda *_: None,
                wait_seconds=600,
                sleep_fn=clock.sleep,
                clock_fn=clock,
                jitter_fn=lambda: 0,
                driver_getter=lambda _: driver,
            )

        self.assertIn("412", str(ctx.exception))
        self.assertEqual(clock.sleeps, [])

    def test_uncertain_session_id_is_never_retried_even_if_marked_capacity(self) -> None:
        clock = _FakeClock()
        driver = _ColabLikeDriver(
            [
                DriverError(
                    "Timed out waiting for SSH",
                    capacity=True,
                    uncertain_session_id="pod_billable_99",
                ),
                "should-never-be-called",
            ]
        )
        targets = [
            {"provider": "runpod", "gpu": "A40"},
            {"provider": "runpod", "gpu": "RTX A6000"},
        ]

        with self.assertRaises(DriverError) as ctx:
            _allocate_with_wait(
                targets=targets,
                rid="inkling-2-mini-runpod",
                on_target_switch=lambda *_: None,
                on_progress=lambda *_: None,
                wait_seconds=600,
                sleep_fn=clock.sleep,
                clock_fn=clock,
                jitter_fn=lambda: 0,
                driver_getter=lambda _: driver,
            )

        self.assertEqual(ctx.exception.uncertain_session_id, "pod_billable_99")
        self.assertEqual(driver.provision_calls, ["A40"])
        self.assertEqual(clock.sleeps, [])

    def test_timed_out_or_insufficient_without_capacity_flag_fails_fast(self) -> None:
        for msg in ("Unable to reach RunPod API: timed out", "Insufficient balance"):
            clock = _FakeClock()
            driver = _ColabLikeDriver([DriverError(msg, capacity=False)])
            targets = [
                {"provider": "runpod", "gpu": "A40"},
                {"provider": "runpod", "gpu": "RTX A6000"},
            ]
            with self.assertRaises(DriverError):
                _allocate_with_wait(
                    targets=targets,
                    rid="inkling-2-mini-runpod",
                    on_target_switch=lambda *_: None,
                    on_progress=lambda *_: None,
                    wait_seconds=600,
                    sleep_fn=clock.sleep,
                    clock_fn=clock,
                    jitter_fn=lambda: 0,
                    driver_getter=lambda _: driver,
                )
            self.assertEqual(driver.provision_calls, ["A40"])
            self.assertEqual(clock.sleeps, [])

    def test_cancelled_provision_maps_to_allocation_cancelled_unless_uncertain(self) -> None:
        clock = _FakeClock()
        clean_cancel = _ColabLikeDriver([DriverError("Allocation cancelled.", cancelled=True)])
        with self.assertRaises(_AllocationCancelled):
            _allocate_with_wait(
                targets=[{"provider": "runpod", "gpu": "A40"}],
                rid="inkling-2-mini-runpod",
                on_target_switch=lambda *_: None,
                on_progress=lambda *_: None,
                wait_seconds=600,
                sleep_fn=clock.sleep,
                clock_fn=clock,
                jitter_fn=lambda: 0,
                driver_getter=lambda _: clean_cancel,
            )

        uncertain_cancel = _ColabLikeDriver(
            [DriverError("Allocation cancelled.", cancelled=True, uncertain_session_id="pod_cancel_fail")]
        )
        with self.assertRaises(DriverError) as ctx:
            _allocate_with_wait(
                targets=[{"provider": "runpod", "gpu": "A40"}],
                rid="inkling-2-mini-runpod",
                on_target_switch=lambda *_: None,
                on_progress=lambda *_: None,
                wait_seconds=600,
                sleep_fn=clock.sleep,
                clock_fn=clock,
                jitter_fn=lambda: 0,
                driver_getter=lambda _: uncertain_cancel,
            )
        self.assertEqual(ctx.exception.uncertain_session_id, "pod_cancel_fail")


if __name__ == "__main__":
    unittest.main()
