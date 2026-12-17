from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import coordinator, core, workers  # noqa: E402

WORKERS = [{"host": "pwa-llm"}, {"host": "pwa-hak"}, {"host": "pwa-5090"}]


class SelfWorkerTests(unittest.TestCase):
    def test_matches_hostname(self) -> None:
        with mock.patch.object(workers, "current_host_names", return_value={"pwa-5090", "localhost"}):
            self.assertEqual(workers.self_worker_name(WORKERS), "pwa-5090")

    def test_matches_address_when_hostname_differs(self) -> None:
        resolve = {"pwa-llm": ["192.168.0.10"], "pwa-hak": ["192.168.0.14"], "pwa-5090": ["192.168.0.13"]}
        with mock.patch.object(workers, "current_host_names", return_value={"hsandsma-legion-pro"}), \
             mock.patch.object(workers, "local_addresses", return_value={"192.168.0.14", "192.168.100.42"}), \
             mock.patch.object(workers.socket, "gethostbyname_ex", side_effect=lambda h: (h, [], resolve[h])):
            self.assertEqual(workers.self_worker_name(WORKERS), "pwa-hak")

    def test_unknown_machine_is_an_error(self) -> None:
        with mock.patch.object(workers, "current_host_names", return_value={"elsewhere"}), \
             mock.patch.object(workers, "local_addresses", return_value={"10.0.0.9"}), \
             mock.patch.object(workers.socket, "gethostbyname_ex", side_effect=lambda h: (h, [], ["192.168.0.1"])):
            with self.assertRaises(SystemExit):
                workers.self_worker_name(WORKERS)

    def test_workers_self_is_resolved_for_run(self) -> None:
        from forge_lib import cli

        seen: dict[str, object] = {}

        def dispatch(args: argparse.Namespace, argv: list[str]) -> int:
            seen.update(argv=argv, template_args=args.template_args)
            return 0

        for given, expected in ((["--workers", "self"], ["--workers", "pwa-hak"]),
                                (["--workers=self"], ["--workers=pwa-hak"])):
            argv = ["forge", "run", "train-gpu", "--training", "self", *given]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(cli, "dispatch_to_coordinator", dispatch), \
                    mock.patch.object(workers, "self_worker_name", return_value="pwa-hak"):
                cli.main()
            self.assertEqual(["run", "train-gpu", "--training", "self", *expected], seen["argv"])
            self.assertEqual(["--training", "self", *expected], seen["template_args"])

    def test_spec_replaces_only_self(self) -> None:
        with mock.patch.object(workers, "self_worker_name", return_value="pwa-hak"):
            self.assertEqual(workers.resolve_self_worker_spec("self:0"), "pwa-hak:0")
            self.assertEqual(workers.resolve_self_worker_spec("self:max,pwa-wrk:0"), "pwa-hak:max,pwa-wrk:0")
            self.assertEqual(workers.resolve_self_worker_spec("pwa-wrk:0"), "pwa-wrk:0")
            self.assertEqual(workers.resolve_self_worker_spec("selfish:0"), "selfish:0")

    def test_local_addresses_parses_ip(self) -> None:
        out = "1: lo    inet 127.0.0.1/8 scope host lo\n2: eth0    inet 192.168.0.14/24 brd 192.168.0.255\n"
        result = subprocess.CompletedProcess([], 0, stdout=out, stderr="")
        with mock.patch.object(workers.subprocess, "run", return_value=result):
            self.assertEqual(workers.local_addresses(), {"192.168.0.14"})


class StageSharedHomeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        home = Path(self.home.name)
        (home / "assets/nets").mkdir(parents=True)
        (home / "assets/engines").mkdir(parents=True)
        self.net = home / "assets/nets/enyo-9.9.9.nn"
        self.net.write_bytes(b"net")
        self.engine = home / "assets/engines/enyo_abc"
        self.engine.write_bytes(b"engine")
        self.engine.chmod(0o755)
        # expand_path caches by path and cwd, not by HOME.
        core._expand_path_cache.clear()
        self.addCleanup(core._expand_path_cache.clear)
        patcher = mock.patch.dict(os.environ, {"HOME": self.home.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.args = argparse.Namespace(template="sprt", template_args=[
            "--candidate", "~/assets/engines/enyo_abc", "--candidate-net", "~/assets/nets/enyo-9.9.9.nn",
            "--reference-net=~/assets/nets/missing.nn", "--games", "100"])
        self.calls: list[list[str]] = []

    def run_with(self, remote_sha_for: dict[str, str]) -> None:
        def fake(command, **_kwargs):
            self.calls.append(command)
            text = command[-1]
            if "sha256sum" in text:
                for name, sha in remote_sha_for.items():
                    if name in text:
                        return subprocess.CompletedProcess(command, 0, stdout=f"{sha}  -\n", stderr="")
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        with mock.patch.object(coordinator, "run_process_command_with_retries", side_effect=fake):
            coordinator._stage_shared_home_files(self.args, "pwa-llm")

    def test_finds_shared_home_values(self) -> None:
        self.assertEqual(coordinator._shared_home_values(self.args), [
            "~/assets/engines/enyo_abc", "~/assets/nets/enyo-9.9.9.nn", "~/assets/nets/missing.nn"])

    def test_copies_a_net_missing_on_the_coordinator(self) -> None:
        self.run_with({"enyo_abc": "e" * 64})
        rsyncs = [c for c in self.calls if c[0] == "rsync"]
        self.assertEqual(len(rsyncs), 1)
        self.assertEqual(rsyncs[0][-1], "pwa-llm:assets/nets/enyo-9.9.9.nn")

    def test_identical_net_is_not_copied(self) -> None:
        self.run_with({"enyo_abc": "e" * 64, "enyo-9.9.9.nn": coordinator._sha256(self.net)})
        self.assertFalse([c for c in self.calls if c[0] == "rsync"])

    def test_different_net_is_an_error(self) -> None:
        with self.assertRaises(RuntimeError):
            self.run_with({"enyo_abc": "e" * 64, "enyo-9.9.9.nn": "f" * 64})

    def test_different_engine_is_left_alone(self) -> None:
        self.run_with({"enyo_abc": "0" * 64, "enyo-9.9.9.nn": coordinator._sha256(self.net)})
        self.assertFalse([c for c in self.calls if c[0] == "rsync"])

    def test_engine_missing_on_the_coordinator_is_not_copied(self) -> None:
        self.run_with({"enyo-9.9.9.nn": coordinator._sha256(self.net)})
        self.assertFalse([c for c in self.calls if c[0] == "rsync"])

    def test_non_template_command_stages_nothing(self) -> None:
        self.assertEqual(coordinator._shared_home_values(argparse.Namespace(subcommand="status")), [])


if __name__ == "__main__":
    unittest.main()
