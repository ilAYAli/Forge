from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["FORGE_CONFIG"] = os.path.join(tempfile.mkdtemp(prefix="forge-test-config-"), "config.yml")

from forge_lib import cloud, config, status, workers  # noqa: E402

C7A = {
    "c7a.large": {"vcpus": 2, "cores": 2},
    "c7a.xlarge": {"vcpus": 4, "cores": 4},
    "c7a.4xlarge": {"vcpus": 16, "cores": 16},
    "c7a.16xlarge": {"vcpus": 64, "cores": 64},
    "c7a.48xlarge": {"vcpus": 192, "cores": 192},
}
POOLS = {"aws": cloud.Pool(name="aws")}


class CloudConfigTests(unittest.TestCase):
    def write_workers(self, entries: list[object]) -> Path:
        path = config.config_workers_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema": "forge.workers.v1", "workers": entries}), encoding="utf-8")
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return path

    def test_no_cloud_entry_means_no_pools(self) -> None:
        self.write_workers(["pwa-llm", {"host": "pwa-5090", "profile": "linux"}])
        self.assertEqual(cloud.cloud_pools(), {})

    def test_reads_the_pool_from_workers_json(self) -> None:
        self.write_workers(["pwa-llm", {
            "host": "aws",
            "cloud": {"region": "eu-north-1", "family": "c7a", "market": "spot", "idle_minutes": 5,
                      "engines": ["~/a", "~/b"]},
            "cores": 64,
            "enabled": False,
        }])
        pool = cloud.cloud_pools()["aws"]
        self.assertEqual((pool.region, pool.family, pool.market, pool.idle_minutes), ("eu-north-1", "c7a", "spot", 5))
        self.assertEqual((pool.engines, pool.cores, pool.enabled), (["~/a", "~/b"], 64, False))

    def test_rejects_unknown_market(self) -> None:
        self.write_workers([{"host": "aws", "cloud": {"market": "reserved"}}])
        with self.assertRaises(SystemExit):
            cloud.cloud_pools()

    def test_cloud_entries_are_not_hosts(self) -> None:
        path = self.write_workers(["pwa-llm", {"host": "aws", "cloud": {}, "cores": 64}])
        payload = workers.read_config_workers(path)
        self.assertEqual(payload["workers"], ["pwa-llm"])

    def test_default_workers_bring_enabled_pools_only(self) -> None:
        self.write_workers(["pwa-llm", {"host": "aws", "cloud": {}, "cores": 64, "enabled": False}])
        pools = cloud.cloud_pools()
        self.assertEqual(cloud.cloud_requests(None, pools), [])
        self.assertEqual(cloud.cloud_requests("aws", pools), [("aws", 64)])
        self.assertEqual(cloud.cloud_requests("pwa-llm,aws:16", pools), [("aws", 16)])
        self.write_workers(["pwa-llm", {"host": "aws", "cloud": {}, "cores": 32}])
        self.assertEqual(cloud.cloud_requests(None, cloud.cloud_pools()), [("aws", 32)])

    def test_resolved_workers_file_carries_cloud_requests(self) -> None:
        self.write_workers(["pwa-llm", {"host": "aws", "cloud": {}, "cores": 16, "enabled": False}])
        resolved = cloud.carry_cloud_requests({"schema": "forge.workers.v1", "workers": ["pwa-llm"]}, "pwa-llm,aws:16")
        self.assertEqual(resolved["cloud"], [{"pool": "aws", "cores": 16}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "workers.json"
            path.write_text(json.dumps(resolved))
            self.assertEqual(cloud.cloud_requests(str(path), cloud.cloud_pools()), [("aws", 16)])
            self.assertEqual(workers.read_config_workers(path)["workers"], ["pwa-llm"])
        # Nothing asked for: the payload is unchanged.
        plain = {"schema": "forge.workers.v1", "workers": ["pwa-llm"]}
        self.assertEqual(cloud.carry_cloud_requests(plain, "pwa-llm"), plain)

    def test_status_does_not_list_cloud_pools_as_unassigned_hosts(self) -> None:
        from forge_lib import status

        self.write_workers(["pwa-llm", {"host": "pwa-5090"}, {"host": "aws", "cloud": {}, "cores": 16}])
        hosts = [row.get("host") for row in status.unassigned_worker_rows([])]
        self.assertNotIn("aws", hosts)
        self.assertIn("pwa-5090", hosts)

    def test_cores_max_asks_for_the_whole_quota(self) -> None:
        self.write_workers([{"host": "aws", "cloud": {}, "cores": "max", "enabled": False}])
        pools = cloud.cloud_pools()
        self.assertEqual(pools["aws"].cores, "max")
        self.assertEqual(cloud.parse_cloud_entry("aws", pools), ("aws", None))
        self.assertEqual(cloud.cloud_requests("pwa-llm,aws", pools), [("aws", None)])
        self.assertEqual(cloud.cloud_requests("aws:16", pools), [("aws", 16)])
        self.write_workers([{"host": "aws", "cloud": {}, "cores": "max"}])
        self.assertEqual(cloud.cloud_requests(None, cloud.cloud_pools()), [("aws", None)])

    def test_rejects_invalid_cores(self) -> None:
        self.write_workers([{"host": "aws", "cloud": {}, "cores": "lots"}])
        with self.assertRaises(SystemExit):
            cloud.cloud_pools()

    def test_bare_pool_without_cores_is_an_error(self) -> None:
        with self.assertRaises(SystemExit):
            cloud.parse_cloud_entry("aws", {"aws": cloud.Pool(name="aws")})


class CloudEntryTests(unittest.TestCase):
    def test_parses_cores_and_max(self) -> None:
        self.assertEqual(cloud.parse_cloud_entry("aws:64", POOLS), ("aws", 64))
        self.assertEqual(cloud.parse_cloud_entry("aws:max", POOLS), ("aws", None))
        self.assertEqual(cloud.parse_cloud_entry("aws:0", POOLS), ("aws", 0))

    def test_bare_pool_uses_its_cores(self) -> None:
        self.assertEqual(cloud.parse_cloud_entry("aws", {"aws": cloud.Pool(name="aws", cores=64)}), ("aws", 64))

    def test_percent_shares(self) -> None:
        self.assertEqual(cloud.parse_cloud_entry("aws:0%", POOLS), ("aws", 0))
        self.assertEqual(cloud.parse_cloud_entry("aws:100%", POOLS), ("aws", None))
        with self.assertRaises(SystemExit):
            cloud.parse_cloud_entry("aws:50%", POOLS)

    def test_worker_set_never_limits_a_pool_as_a_host(self) -> None:
        import argparse
        args = argparse.Namespace(worker="aws:lots", run=None, lease_seconds=600)
        with mock.patch.object(workers, "configured_coordinator_runs", return_value=None), \
                mock.patch.object(cloud, "cloud_pools", return_value=POOLS), \
                mock.patch.object(workers, "set_host_limit") as set_host_limit:
            with self.assertRaises(SystemExit):
                workers.cmd_worker_set(args)
        set_host_limit.assert_not_called()

    def test_worker_set_zero_percent_scales_the_pool_down(self) -> None:
        import argparse
        args = argparse.Namespace(worker="aws:0%", run="r", lease_seconds=600)
        with mock.patch.object(workers, "configured_coordinator_runs", return_value=None), \
                mock.patch.object(cloud, "cloud_pools", return_value=POOLS), \
                mock.patch.object(workers, "worker_run_paths", return_value=[("r", Path("m"), Path("w"))]), \
                mock.patch.object(cloud, "spawn_scale") as spawn, \
                mock.patch.object(workers, "set_host_limit") as set_host_limit:
            self.assertEqual(workers.cmd_worker_set(args), 0)
        spawn.assert_called_once_with("aws", 0, "r", None)
        set_host_limit.assert_not_called()

    def test_worker_set_for_limits_the_pools_time(self) -> None:
        import argparse
        args = argparse.Namespace(worker="aws:max", run="r", lease_seconds=600, duration="20m")
        with mock.patch.object(workers, "configured_coordinator_runs", return_value=None), \
                mock.patch.object(cloud, "cloud_pools", return_value=POOLS), \
                mock.patch.object(workers, "worker_run_paths", return_value=[("r", Path("m"), Path("w"))]), \
                mock.patch.object(cloud, "spawn_scale") as spawn:
            self.assertEqual(workers.cmd_worker_set(args), 0)
        spawn.assert_called_once_with("aws", None, "r", 1200.0)

    def test_hosts_and_unknown_pools_are_not_cloud_entries(self) -> None:
        for entry in ("pwa-llm", "pwa-llm:8", "gcp:64", "aws=linux:4"):
            self.assertIsNone(cloud.parse_cloud_entry(entry, POOLS), entry)

    def test_splits_cloud_entries_from_hosts(self) -> None:
        self.assertEqual(
            cloud.split_cloud_entries("pwa-llm:8,aws:64,pwa-5090", POOLS),
            ("pwa-llm:8,pwa-5090", [("aws", 64)]),
        )

    def test_cloud_only_means_default_workers(self) -> None:
        self.assertEqual(cloud.split_cloud_entries("aws:32", POOLS), (None, [("aws", 32)]))

    def test_without_pools_nothing_is_split(self) -> None:
        self.assertEqual(cloud.split_cloud_entries("aws:32", {}), ("aws:32", []))

    def test_workers_arg_drops_cloud_entries(self) -> None:
        with mock.patch.object(cloud, "cloud_pools", return_value=POOLS):
            payload = workers.workers_payload_from_arg("pwa-llm:4,aws:64", default_ok=False)
        self.assertEqual([item["host"] for item in payload["workers"]], ["pwa-llm"])

    def test_workers_arg_with_only_cloud_uses_default_workers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "workers.json"
            path.write_text(json.dumps({"schema": "forge.workers.v1", "workers": ["pwa-llm", "pwa-5090"]}))
            with mock.patch.object(cloud, "cloud_pools", return_value=POOLS), \
                    mock.patch.object(workers, "default_workers_path", return_value=path):
                payload = workers.workers_payload_from_arg("aws:64", default_ok=False)
        self.assertEqual(payload["workers"], ["pwa-llm", "pwa-5090"])


class PlanTests(unittest.TestCase):
    def cores(self, plan: list[str]) -> int:
        return sum(C7A[name]["cores"] for name in plan)

    def test_uses_the_fewest_instances(self) -> None:
        self.assertEqual(cloud.plan_instances(64, C7A), ["c7a.16xlarge"])
        self.assertEqual(cloud.plan_instances(80, C7A), ["c7a.16xlarge", "c7a.4xlarge"])
        self.assertEqual(cloud.plan_instances(256, C7A), ["c7a.48xlarge", "c7a.16xlarge"])

    def test_rounds_up_to_the_smallest_size(self) -> None:
        plan = cloud.plan_instances(5, C7A)
        self.assertEqual(plan, ["c7a.xlarge", "c7a.large"])
        self.assertGreaterEqual(self.cores(plan), 5)

    def test_zero_cores_is_no_instances(self) -> None:
        self.assertEqual(cloud.plan_instances(0, C7A), [])


class UserDataTests(unittest.TestCase):
    def script(self, **overrides: object) -> str:
        pool = cloud.Pool(name="aws", user="petter", **overrides)  # type: ignore[arg-type]
        return cloud.user_data(pool, authkey="tskey-auth-x", public_key="ssh-ed25519 AAAA test")

    def test_is_valid_bash(self) -> None:
        result = subprocess.run(["bash", "-n"], input=self.script(), text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_security_updates_come_from_the_regions_mirror(self) -> None:
        script = self.script(region="eu-north-1")
        command = script[script.index("sed -i "):script.index("apt-get update")]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "ubuntu.sources"
            source.write_text("URIs: http://security.ubuntu.com/ubuntu\nSuites: noble-security\n", encoding="utf-8")
            expression = command.split("'")[1]
            result = subprocess.run(["sed", expression, str(source)], text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout,
                         "URIs: http://eu-north-1.ec2.archive.ubuntu.com/ubuntu\nSuites: noble-security\n")
        self.assertLess(script.index("sed -i "), script.index("apt-get update"))

    def test_has_both_safety_shutdowns(self) -> None:
        script = self.script(max_hours=3, idle_minutes=7)
        self.assertIn('shutdown -h +180 "forge-cloud lifetime reached"', script)
        limited = cloud.user_data(cloud.Pool(name="aws"), authkey="x", public_key="k", lifetime=1200.0)
        self.assertIn("shutdown -h +25 ", limited)
        self.assertIn("-ge 420 ]", script)
        self.assertIn("systemctl enable --now forge-cloud-idle.timer", script)

    def test_idle_check_only_counts_real_processes(self) -> None:
        script = self.script()
        start = script.index("<<'IDLE'\n") + len("<<'IDLE'\n")
        body = script[start:script.index("\nIDLE\n")]
        self.assertIn("ps -u petter", body)
        # The session manager alone is idle; anything else keeps the host up.
        check = "grep -qvE '^(systemd|\\(sd-pam\\))$'"
        self.assertIn(check, body)
        for comm, busy in (("systemd\n(sd-pam)\n", False), ("systemd\npython3\n", True), ("", False)):
            result = subprocess.run(["bash", "-c", check], input=comm,
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode == 0, busy, comm)


class SshConfTests(unittest.TestCase):
    def test_adds_and_removes_hosts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / "forge-cloud.conf"
            with mock.patch.object(cloud, "ssh_conf_path", return_value=conf):
                cloud.set_ssh_host("aws-11111111", "100.1.1.1", "petter")
                cloud.set_ssh_host("aws-22222222", "100.2.2.2", "petter")
                cloud.set_ssh_host("aws-11111111", "100.1.1.9", "petter")
                text = conf.read_text()
                self.assertEqual(text.count("Host aws-11111111"), 1)
                self.assertIn("HostName 100.1.1.9", text)
                cloud.set_ssh_host("aws-11111111", None)
                text = conf.read_text()
            self.assertNotIn("aws-11111111", text)
            self.assertIn("Host aws-22222222", text)


class CostTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.clock = [1_000_000.0]
        for patch in (mock.patch.object(cloud, "cache_dir", return_value=Path(temp.name)),
                      mock.patch.object(cloud.time, "time", side_effect=lambda: self.clock[0])):
            patch.start()
            self.addCleanup(patch.stop)
        self.pool = cloud.Pool(name="aws")
        self.instance = cloud.Instance(id="i-1", name="aws-1", type="c7a.16xlarge", state="pending", run="r",
                                       lifecycle="spot", launched="")

    def record(self, answer) -> None:
        with mock.patch.object(cloud, "aws", side_effect=[answer]):
            cloud.record_cost(self.pool, self.instance, 64, "eu-north-1c")

    def test_cost_grows_until_the_machine_is_terminated(self) -> None:
        self.record({"SpotPriceHistory": [{"SpotPrice": "0.6801"}]})
        self.clock[0] += 1800
        self.assertEqual({"r": "64 spot cores, about $0.68/hour, $0.34 so far, until the run ends"}, cloud.run_cost_texts())
        with mock.patch.object(cloud, "aws"):
            cloud.terminate(self.pool, ["i-1"])
        self.clock[0] += 7200
        self.assertEqual({"r": "about $0.34 in all"}, cloud.run_cost_texts())

    def test_the_page_gets_the_cost_of_running_and_finished_runs(self) -> None:
        from forge_lib import web

        self.record({"SpotPriceHistory": [{"SpotPrice": "0.5"}]})
        self.clock[0] += 1800
        for state in ("current", "done"):
            run = web._compact_web_api_run({"run": "r", "state": state})
            self.assertAlmostEqual(0.25, run["cloud_usd"])
        self.assertNotIn("cloud_usd", web._compact_web_api_run({"run": "other"}))
        page = next(value for value in vars(web).values() if isinstance(value, str) and "function runCostHtml" in value)
        script = page[page.index("    function cloudUntilHtml"):page.index("    // The page is redrawn every few")]
        node = shutil.which("node")
        if node:
            shown = subprocess.run([node, "-e", "const attrEsc=String,esc=String,fmtEta=String;" + script
                                    + "console.log(runCostHtml({cloud_usd:0.35,cloud_cost:'x'})+'|'+runCostHtml({})"
                                    + "+'|'+runCostHtml({cloud_usd:1,cloud_usd_hour:3,cloud_until:0},7200,0)"
                                    + "+'|'+runCostHtml({cloud_usd:1,cloud_usd_hour:3,cloud_until:1800},7200,0))"],
                                   capture_output=True, text=True, check=True).stdout
            self.assertIn("(0.4$)</span>|", shown)
            self.assertIn("(1.0/~7.0$)", shown)
            self.assertIn("(1.0/~2.5$)", shown)

    def test_a_machine_aws_took_back_stops_costing(self) -> None:
        self.record({"SpotPriceHistory": [{"SpotPrice": "0.5"}]})
        [path] = (self.pool.state_dir / "costs").glob("*.json")
        started = cloud.cost_records()[0]["started_epoch"]
        gone = datetime.datetime.fromtimestamp(started + 1800, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        self.clock[0] += 36000
        for state, usd in (("running", 5.0), ("terminated", 0.25)):
            with mock.patch.object(cloud, "aws", return_value=[[path.stem, state, f"Service initiated ({gone} GMT)"]]):
                cloud.settle_costs(self.pool, "r")
            self.assertAlmostEqual(usd, cloud.cost_records()[0]["usd"], places=3)

    def test_the_end_of_the_machines_is_told(self) -> None:
        self.record({"SpotPriceHistory": [{"SpotPrice": "0.5"}]})
        self.assertIn("so far, until the run ends", cloud.run_cost_texts()["r"])
        self.assertEqual({"r": None}, cloud.run_cloud_until())
        cloud.set_deadline(self.pool, [self.instance], self.clock[0] + 3600, log=lambda _m: None)
        self.assertRegex(cloud.run_cost_texts()["r"], r"so far, until \d\d:\d\d$")
        self.assertEqual({"r": self.clock[0] + 3600}, cloud.run_cloud_until())
        cloud.end_costs(self.pool, [self.instance.id])
        self.assertEqual({}, cloud.run_cloud_until())

    def test_a_tunings_speed_is_taken_over_twenty_iterations(self) -> None:
        from forge_lib import status

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "history.jsonl"
        self.assertIsNone(status.recent_iteration_rate(path, 50))
        # One iteration a minute at home, then AWS: ten a minute.
        points = [(600 * 6 - 60 * i, 40 - i) for i in range(40, 0, -1)] + [(3600 + 60 * i, 40 + 10 * i) for i in range(5)]
        path.write_text("".join(json.dumps({"epoch": t, "x": x}) + "\n" for t, x in points))
        with mock.patch.object(status, "epoch", return_value=3840 + 6):
            self.assertAlmostEqual(10 / 60, status.recent_iteration_rate(path, 81), places=2)

    def test_eta_counts_on_home_hosts_alone_after_the_machines_end(self) -> None:
        from forge_lib import status

        self.record({"SpotPriceHistory": [{"SpotPrice": "0.5"}]})
        rows = [{"worker": f"aws-1#{i}"} for i in range(3)] + [{"worker": "pwa-llm#1"}]
        summary = {"run": "r", "active": rows}
        with mock.patch.object(status, "epoch", side_effect=lambda: self.clock[0]):
            self.assertEqual("eta=1h00m", status.cloud_end_eta(summary, "eta=1h00m"))
            cloud.set_deadline(self.pool, [self.instance], self.clock[0] + 1200, log=lambda _m: None)
            # 20 minutes with all four, then the other 40 at a quarter of the speed.
            self.assertEqual("eta=3h00m", status.cloud_end_eta(summary, "eta=1h00m"))
            self.assertEqual("eta=10m00s", status.cloud_end_eta(summary, "eta=10m00s"))

    def test_the_aws_menu_runs_the_worker_set_command(self) -> None:
        from forge_lib import web

        done = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with mock.patch.object(web, "_run_web_cli", return_value=done) as cli:
            for value, command in (("20", ["aws:max", "r-1", "--for", "20m"]), ("done", ["aws:max", "r-1"]),
                                   ("stop", ["aws:0", "r-1"])):
                web._run_aws_command("r-1", value)
                self.assertEqual(["worker", "set", *command], cli.call_args.args[0])
            cli.reset_mock()
            for run, value in (("r-1", "600"), ("r-1", ""), ("", "20"), ("--own", "20")):
                with self.assertRaises(ValueError):
                    web._run_aws_command(run, value)
            cli.assert_not_called()

    def test_the_usual_price_is_that_of_the_latest_full_start(self) -> None:
        def machine(run, start, end, cores, usd):
            return {"run": run, "started_epoch": start, "ended_epoch": end, "cores": cores, "usd_hour": usd}

        records = [machine("old", 0, 100, 128, 1.0), machine("old", 10, 100, 128, 1.5),
                   machine("new", 200, 250, 128, 1.5), machine("new", 201, None, 128, 1.7),
                   machine("new", 260, None, 128, 9.0),  # replaces the one that ended at 250
                   machine("small", 900, None, 64, 0.9), machine("unknown", 950, None, 512, None)]
        with mock.patch.object(cloud, "cost_records", return_value=records):
            self.assertAlmostEqual(10.7, cloud.usual_usd_per_hour())
        with mock.patch.object(cloud, "cost_records", return_value=records[:4] + records[5:]):
            self.assertAlmostEqual(3.2, cloud.usual_usd_per_hour())
        for none in ([], records[6:]):
            with mock.patch.object(cloud, "cost_records", return_value=none):
                self.assertIsNone(cloud.usual_usd_per_hour())

    def test_the_aws_menu_shows_what_each_time_costs(self) -> None:
        from forge_lib import web

        node = shutil.which("node")
        if not node:
            self.skipTest("needs node")
        page = next(value for value in vars(web).values() if isinstance(value, str) and "function awsMenuHtml" in value)
        script = page[page.index("    // toFixed alone rounds"):page.index("    async function awsCmd")]

        def prices(run: str, hour: str) -> list[str]:
            shown = subprocess.run([node, "-e", "const attrEsc=String,esc=String,cloudUntilHtml=String;" + script
                                    + f"awsUsualHour={hour};console.log(awsMenuHtml({run},'r',0))"],
                                   capture_output=True, text=True, check=True).stdout
            return re.findall(r"<span>([^<]+)</span>(?:<span[^>]*>([^<]+)</span>)?", shown)

        self.assertEqual([("10 min", "~0.5$"), ("20 min", "~1.0$"), ("30 min", "~1.5$"), ("40 min", "~2.0$"),
                          ("50 min", "~2.5$"), ("60 min", "~3.0$"), ("until done", "")],
                         prices("{run:'r',kind:'sprt'}", "3"))
        # The run is over before the time is: it costs no more after that.
        self.assertEqual("~1.5$", dict(prices("{run:'r',kind:'sprt',full_eta_s:1800}", "3"))["60 min"])
        self.assertEqual({""}, set(dict(prices("{run:'r',kind:'sprt'}", "null")).values()))
        # While machines run, their own price counts, with what they cost so far.
        running = "{run:'r',kind:'sprt',cloud_until:0,cloud_usd:1,cloud_usd_hour:6,full_eta_s:7200}"
        self.assertEqual("~2.0$", dict(prices(running, "3"))["10 min"])

    def test_another_sites_page_cannot_start_machines(self) -> None:
        import io
        from email.message import Message

        from forge_lib import web

        body = b'{"cmd": "aws", "run": "r", "value": "60"}'
        for content_type, calls in (("text/plain", 0), ("application/json", 1)):
            handler = web._Handler.__new__(web._Handler)
            handler.path, handler.headers, handler.rfile = "/api/cmd", Message(), io.BytesIO(body)
            handler.headers["Content-Type"], handler.headers["Content-Length"] = content_type, str(len(body))
            done = subprocess.CompletedProcess([], 0, stdout="", stderr="")
            with mock.patch.object(web, "_run_aws_command", return_value=done) as command, \
                    mock.patch.object(handler, "_respond") as respond:
                handler.do_POST()
            self.assertEqual(calls, command.call_count)
            self.assertEqual(200 if calls else 400, respond.call_args.args[0])

    def test_recent_cost_leaves_out_machines_older_than_four_weeks(self) -> None:
        self.assertIsNone(cloud.recent_cost())
        self.record({"SpotPriceHistory": [{"SpotPrice": "0.5"}]})
        self.clock[0] += 3600
        self.assertAlmostEqual(0.5, cloud.recent_cost()["usd"])
        self.assertEqual([("r", 0.5)], [(row["run"], round(row["usd"], 3)) for row in cloud.recent_cost()["runs"]])
        self.clock[0] += 29 * 86400
        self.assertIsNone(cloud.recent_cost())

    def test_the_bill_replaces_the_estimate_and_is_asked_for_once_a_day(self) -> None:
        self.clock[0] = 1_798_600_000.0  # 2026-12-30
        def day(start, usage, credit):
            return {"TimePeriod": {"Start": start}, "Groups": [
                {"Keys": [name], "Metrics": {"UnblendedCost": {"Amount": str(usd)}}}
                for name, usd in (("Usage", usage), ("Credit", credit))]}
        answer = {"ResultsByTime": [day("2026-12-15", 16.88, -16.88), day("2026-12-16", 7.0, -5.0), day("2026-12-30", 0, 0)]}
        with mock.patch.object(cloud, "aws", return_value=answer) as aws:
            cloud.refresh_bill(self.pool)
            cloud.refresh_bill(self.pool)
        aws.assert_called_once()
        self.record({"SpotPriceHistory": [{"SpotPrice": "0.5"}]})
        self.clock[0] += 3600
        cost = cloud.recent_cost()
        self.assertAlmostEqual(24.38, cost["usd"])
        self.assertAlmostEqual(2.0, cost["paid"])
        self.assertEqual(["r", "", ""], [row["run"] for row in cost["runs"]])

    def test_an_unknown_price_is_said_and_stops_nothing(self) -> None:
        self.record(cloud.CloudError("denied"))
        self.assertEqual({"r": "64 spot cores, price unknown, until the run ends"}, cloud.run_cost_texts())


class ScaleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool = cloud.Pool(name="aws")
        patches = [
            mock.patch.object(cloud, "instance_types", return_value=C7A),
            mock.patch.object(cloud, "run_lock", return_value=mock.MagicMock()),
            mock.patch.object(cloud, "terminate"),
            mock.patch.object(cloud, "drain"),
            mock.patch.object(cloud, "set_ssh_host"),
            mock.patch.object(cloud, "bring_up", return_value=True),
            mock.patch.object(cloud, "check_tailnet"),
            mock.patch.object(cloud, "check_engines"),
            mock.patch.object(cloud, "check_ssh_capacity"),
            mock.patch.object(cloud, "ssh"),
            mock.patch.object(cloud, "cache_dir", return_value=Path(self.enterContext(tempfile.TemporaryDirectory()))),
        ]
        self.mocks = [patch.start() for patch in patches]
        for patch in patches:
            self.addCleanup(patch.stop)
        self.terminate, self.drain = self.mocks[2], self.mocks[3]

    def instance(self, suffix: str, instance_type: str, launched: str) -> cloud.Instance:
        return cloud.Instance(id=f"i-0000{suffix}", name=f"aws-0000{suffix}", type=instance_type, state="running",
                              run="r", lifecycle="on-demand", launched=launched)

    def test_scales_up_within_the_quota(self) -> None:
        launched = [self.instance("aaaa", "c7a.16xlarge", "t1")]
        with mock.patch.object(cloud, "list_instances", return_value=[]), \
                mock.patch.object(cloud, "free_vcpus", return_value=100), \
                mock.patch.object(cloud, "launch", return_value=launched) as launch:
            self.assertEqual(cloud.scale(self.pool, "r", 128, log=lambda _m: None), 0)
        # 128 asked, quota leaves 100: 64 + 16 + 16 + 4.
        plan = [name for call in launch.call_args_list for name in call.args[1]]
        self.assertEqual(100, sum(C7A[name]["cores"] for name in plan))
        self.assertEqual(plan[0], "c7a.16xlarge")

    def test_max_never_adds_to_running_machines(self) -> None:
        running = self.instance("aaaa", "c7a.16xlarge", "t1")
        for lifetime in (None, 300.0, 3600.0):
            with self.subTest(lifetime=lifetime), \
                    mock.patch.object(cloud, "list_instances", return_value=[running]), \
                    mock.patch.object(cloud, "free_vcpus", return_value=192), \
                    mock.patch.object(cloud, "expire") as expire, \
                    mock.patch.object(cloud, "launch") as launch:
                self.assertEqual(0, cloud.scale(self.pool, "r", None, log=lambda _m: None, lifetime=lifetime))
                launch.assert_not_called()
                self.assertEqual(lifetime is not None, expire.called)
        self.terminate.assert_not_called()

    def lose(self, suffix: str, reason: str = "Server.SpotInstanceTermination") -> tuple[cloud.Instance, object]:
        """A machine with a cost record, and AWS's answer when asked about it."""
        gone = self.instance(suffix, "c7a.16xlarge", "t0")
        path = cloud.cost_path(self.pool, gone.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": gone.name, "run": "r", "cores": 64, "started_epoch": 0, "usd_hour": 1}))
        return gone, lambda _pool, *args: [[gone.id, "terminated", reason]] if "StateReason.Code" in args[-1] else []

    def test_a_machine_aws_took_back_is_replaced_once(self) -> None:
        gone, answer = self.lose("dead")
        left, new = self.instance("aaaa", "c7a.16xlarge", "t1"), self.instance("bbbb", "c7a.16xlarge", "t2")
        with mock.patch.object(cloud, "aws", side_effect=answer), \
                mock.patch.object(cloud, "list_instances", return_value=[left]), \
                mock.patch.object(cloud, "free_vcpus", return_value=192), \
                mock.patch.object(cloud, "run_dir_for_name", return_value=Path("/nonexistent")), \
                mock.patch.object(cloud, "expire") as expire, \
                mock.patch.object(cloud, "launch", return_value=[new]) as launch:
            lost = cloud.lost_instances(self.pool, "r")
            self.assertEqual([gone.id], list(lost))
            cloud.set_deadline(self.pool, [gone, left], cloud.time.time() + 1200, log=lambda _m: None)
            self.assertTrue(cloud.replace_lost(self.pool, "r", lost, log=lambda _m: None))
            self.assertEqual({}, cloud.lost_instances(self.pool, "r"))
        self.assertEqual(["c7a.16xlarge"], launch.call_args.args[1])  # not the free quota
        self.assertAlmostEqual(cloud.machine_deadline(left.id), cloud.machine_deadline(new.id), delta=5)
        self.assertEqual([new], expire.call_args.args[2])

    def test_a_replacement_aws_refuses_is_tried_again(self) -> None:
        _gone, answer = self.lose("dead")
        with mock.patch.object(cloud, "aws", side_effect=answer), \
                mock.patch.object(cloud, "list_instances", return_value=[]), \
                mock.patch.object(cloud, "free_vcpus", return_value=192), \
                mock.patch.object(cloud, "run_dir_for_name", return_value=Path("/nonexistent")), \
                mock.patch.object(cloud, "launch", side_effect=cloud.CloudError("InsufficientInstanceCapacity")):
            lost = cloud.lost_instances(self.pool, "r")
            self.assertFalse(cloud.replace_lost(self.pool, "r", lost, log=lambda _m: None))
            self.assertEqual(list(lost), list(cloud.lost_instances(self.pool, "r")))

    def test_only_machines_aws_took_back_are_replaced(self) -> None:
        for reason in ("Client.UserInitiatedShutdown", "Client.InstanceInitiatedShutdown"):
            _gone, answer = self.lose("dead", reason)
            with mock.patch.object(cloud, "aws", side_effect=answer):
                self.assertEqual({}, cloud.lost_instances(self.pool, "r"))
        # aws:0 right after AWS took one: it stays gone.
        _gone, answer = self.lose("dead")
        with mock.patch.object(cloud, "aws", side_effect=answer), \
                mock.patch.object(cloud, "list_instances", return_value=[]):
            cloud.scale(self.pool, "r", 0, log=lambda _m: None)
            self.assertEqual({}, cloud.lost_instances(self.pool, "r"))

    def test_a_machine_with_little_time_left_is_not_replaced(self) -> None:
        gone, answer = self.lose("dead")
        cloud.set_deadline(self.pool, [gone], cloud.time.time() + 120, log=lambda _m: None)
        with mock.patch.object(cloud, "aws", side_effect=answer), \
                mock.patch.object(cloud, "run_dir_for_name", return_value=Path("/nonexistent")), \
                mock.patch.object(cloud, "launch") as launch:
            self.assertTrue(cloud.replace_lost(self.pool, "r", cloud.lost_instances(self.pool, "r"), log=lambda _m: None))
            self.assertEqual({}, cloud.lost_instances(self.pool, "r"))
        launch.assert_not_called()

    def test_without_for_machines_stay_until_the_run_ends(self) -> None:
        running = self.instance("aaaa", "c7a.16xlarge", "t1")
        clock, live = [1000.0], [True]

        def sleep(seconds: float) -> None:
            clock[0] += seconds
            if clock[0] == 1060:  # a second terminal, during the first command's wait
                cloud.scale(self.pool, "r", None, log=lambda _m: None)
            if clock[0] > 50000:
                live[0] = False

        with mock.patch.object(cloud, "list_instances", return_value=[running]), \
                mock.patch.object(cloud, "free_vcpus", return_value=192), \
                mock.patch.object(cloud, "launch") as launch, \
                mock.patch.object(cloud, "run_is_live", side_effect=lambda _run: live[0]), \
                mock.patch.object(cloud.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(cloud.time, "sleep", side_effect=sleep):
            cloud.scale(self.pool, "r", None, log=lambda _m: None, lifetime=1200.0)
        launch.assert_not_called()
        self.assertGreater(clock[0], 50000)
        self.terminate.assert_not_called()  # release_run does it
        self.assertIsNone(cloud.machine_deadline(running.id))
        self.assertIn(f"shutdown -h +{self.pool.max_hours * 60}", self.mocks[9].call_args.args[1])

    def test_for_ends_machines_that_were_started_without_it(self) -> None:
        running = [self.instance("aaaa", "c7a.16xlarge", "t1"), self.instance("bbbb", "c7a.16xlarge", "t2")]
        clock = [1000.0]

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        with mock.patch.object(cloud, "list_instances", return_value=running), \
                mock.patch.object(cloud, "wants_home_build", return_value=True), \
                mock.patch.object(cloud, "build_at_home", side_effect=cloud.CloudError("no build")), \
                mock.patch.object(cloud, "free_vcpus", return_value=128), \
                mock.patch.object(cloud, "launch") as launch, \
                mock.patch.object(cloud.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(cloud.time, "sleep", side_effect=sleep):
            cloud.scale(self.pool, "r", None, log=lambda _m: None, lifetime=600.0)
        launch.assert_not_called()
        self.assertEqual(1600.0, clock[0])
        self.terminate.assert_called_once_with(self.pool, [item.id for item in running])

    def test_the_same_command_again_gives_more_time_and_no_more_machines(self) -> None:
        running = self.instance("aaaa", "c7a.16xlarge", "t1")
        clock, again = [1000.0], []

        def sleep(seconds: float) -> None:
            clock[0] += seconds
            if clock[0] >= 1600 and not again:
                # A second terminal, ten minutes into the first command's wait.
                again.append(clock[0])
                with mock.patch.object(cloud, "expire"):
                    cloud.scale(self.pool, "r", None, log=lambda _m: None, lifetime=1200.0)

        with mock.patch.object(cloud, "list_instances", return_value=[running]),                 mock.patch.object(cloud, "free_vcpus", return_value=192),                 mock.patch.object(cloud, "launch") as launch,                 mock.patch.object(cloud.time, "time", side_effect=lambda: clock[0]),                 mock.patch.object(cloud.time, "sleep", side_effect=sleep):
            cloud.scale(self.pool, "r", None, log=lambda _m: None, lifetime=1200.0)
        launch.assert_not_called()
        self.assertEqual(again[0] + 1200, clock[0])
        self.terminate.assert_called_once_with(self.pool, [running.id])
        # Its own shutdown moves along, with the grace on top.
        self.assertIn("shutdown -h +25", self.mocks[9].call_args.args[1])

    def quota_errors(self, count: int, *, live: bool = True) -> tuple[int, object]:
        error = cloud.CloudError("An error occurred (MaxSpotInstanceCountExceeded) when calling the RunInstances "
                                 "operation: Max spot instance count exceeded")
        started = [self.instance("aaaa", "c7a.16xlarge", "t")]
        with mock.patch.object(cloud, "list_instances", return_value=[]), \
                mock.patch.object(cloud, "free_vcpus", return_value=64), \
                mock.patch.object(cloud, "clear_problems"), mock.patch.object(cloud, "set_problem") as problem, \
                mock.patch.object(cloud, "run_is_live", return_value=live), \
                mock.patch.object(cloud.time, "sleep"), \
                mock.patch.object(cloud, "launch", side_effect=[error] * count + [started]) as launch:
            try:
                cloud.scale(self.pool, "r", None, log=lambda _m: None)
            except cloud.CloudError:
                pass
        return launch.call_count, problem.called

    def test_asks_again_while_the_last_runs_machines_count_against_the_quota(self) -> None:
        self.assertEqual((4, False), self.quota_errors(3))
        self.assertEqual((cloud.QUOTA_ATTEMPTS, True), self.quota_errors(50))
        self.assertEqual((1, False), self.quota_errors(3, live=False))

    def launches(self, available: dict[str, int], cores: int | None, quota: int = 256):
        """Scale up at an AWS that has only these machines; returns what started and the problem noted."""
        def launch(_pool, names, _run, lifetime=None):
            [size] = names
            if not available.get(size):
                raise cloud.CloudError("aws ec2 run-instances: An error occurred (InsufficientInstanceCapacity) when "
                                       "calling the RunInstances operation (reached max retries: 2): There is no Spot "
                                       "capacity available that matches your request.")
            available[size] -= 1
            return [self.instance("aaaa", size, "t")]

        with mock.patch.object(cloud, "list_instances", return_value=[]), \
                mock.patch.object(cloud, "free_vcpus", return_value=quota), \
                mock.patch.object(cloud, "launch", side_effect=launch), \
                mock.patch.object(cloud, "clear_problems"), \
                mock.patch.object(cloud, "set_problem") as problem:
            cloud.scale(self.pool, "r", cores, log=lambda _m: None)
        started = [call.args[1].type for call in self.mocks[5].call_args_list]
        return started, problem.call_args.args[2] if problem.called else None

    def test_smaller_machines_replace_a_size_aws_has_none_of(self) -> None:
        started, problem = self.launches({"c7a.16xlarge": 4}, None)
        self.assertEqual((["c7a.16xlarge"] * 4, None), (started, problem))

    def test_what_did_start_is_set_up_when_the_rest_is_not_to_be_had(self) -> None:
        started, problem = self.launches({"c7a.16xlarge": 1}, None)
        self.assertEqual(["c7a.16xlarge"], started)
        self.assertIn("got 64 of 256 cores", problem)

    def test_no_capacity_at_all_is_said_in_plain_words(self) -> None:
        with self.assertRaises(cloud.CloudError) as caught:
            self.launches({}, None)
        self.assertEqual("no spot machine free at AWS right now", cloud.short_problem(str(caught.exception)))

    def test_other_errors_lose_their_encoded_part(self) -> None:
        text = ("aws ec2 run-instances: aws: [ERROR]: An error occurred (UnauthorizedOperation) when calling the "
                "RunInstances operation: You are not authorized. Encoded authorization failure message: k1LELw8")
        self.assertEqual("UnauthorizedOperation: You are not authorized.", cloud.short_problem(text))

    def test_lifetime_removes_only_the_instances_it_started(self) -> None:
        mine = self.instance("aaaa", "c7a.16xlarge", "t1")
        other = self.instance("bbbb", "c7a.16xlarge", "t2")
        clock = [1000.0]
        with mock.patch.object(cloud, "list_instances", side_effect=[[], [mine, other]]), \
                mock.patch.object(cloud, "free_vcpus", return_value=64), \
                mock.patch.object(cloud, "launch", return_value=[mine]) as launch, \
                mock.patch.object(cloud.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(cloud.time, "sleep", side_effect=lambda s: clock.__setitem__(0, clock[0] + s)):
            self.assertEqual(cloud.scale(self.pool, "r", 64, log=lambda _m: None, lifetime=1200.0), 0)
        self.assertEqual(launch.call_args.kwargs["lifetime"], 1200.0)
        self.assertEqual(clock[0], 2200.0)
        self.terminate.assert_called_once_with(self.pool, [mine.id])
        self.drain.assert_called_once_with(mine, "r")

    def test_lifetime_also_ends_instances_already_running(self) -> None:
        running = self.instance("aaaa", "c7a.48xlarge", "t1")
        clock = [1000.0]
        with mock.patch.object(cloud, "list_instances", return_value=[running]), \
                mock.patch.object(cloud, "free_vcpus", return_value=0), \
                mock.patch.object(cloud, "launch") as launch, \
                mock.patch.object(cloud.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(cloud.time, "sleep", side_effect=lambda s: clock.__setitem__(0, clock[0] + s)):
            # aws:max --for 20m after aws:max: no quota left, nothing to start.
            self.assertEqual(cloud.scale(self.pool, "r", None, log=lambda _m: None, lifetime=1200.0), 0)
        launch.assert_not_called()
        self.assertEqual(clock[0], 2200.0)
        self.terminate.assert_called_once_with(self.pool, [running.id])

    def test_scales_down_newest_first_and_drains(self) -> None:
        current = [self.instance("aaaa", "c7a.16xlarge", "t1"), self.instance("bbbb", "c7a.4xlarge", "t2")]
        with mock.patch.object(cloud, "list_instances", return_value=current):
            self.assertEqual(cloud.scale(self.pool, "r", 64, log=lambda _m: None), 0)
        self.drain.assert_called_once_with(current[1], "r")
        self.terminate.assert_called_once_with(self.pool, ["i-0000bbbb"])

    def test_zero_removes_everything(self) -> None:
        current = [self.instance("aaaa", "c7a.16xlarge", "t1"), self.instance("bbbb", "c7a.4xlarge", "t2")]
        with mock.patch.object(cloud, "list_instances", return_value=current):
            cloud.scale(self.pool, "r", 0, log=lambda _m: None)
        self.terminate.assert_called_once_with(self.pool, ["i-0000bbbb", "i-0000aaaa"])

    def test_forget_hosts_drops_terminated_cloud_hosts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "r"
            run_dir.mkdir()
            path = run_dir / "workers.json"
            path.write_text(json.dumps({"schema": "forge.workers.v1", "workers": [
                {"host": "pwa-llm"}, {"host": "aws-0000aaaa", "profile": "linux"}, "aws-0000bbbb:4"]}))
            with mock.patch.object(cloud, "run_dir_for_name", return_value=run_dir):
                cloud.forget_hosts("r", {"aws-0000aaaa", "aws-0000bbbb"})
            self.assertEqual(json.loads(path.read_text())["workers"], [{"host": "pwa-llm"}])

    def test_symlinked_inputs_bring_their_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nets").mkdir()
            target = root / "nets" / "enyo-1.nn"
            target.write_text("net")
            (root / "nets" / "candidate.nn").symlink_to(target)
            (root / "book.epd").write_text("book")
            run_dir = root / "r"
            run_dir.mkdir()
            (run_dir / "manifest.json").write_text(json.dumps({"requirements": {"inputs": [
                {"name": "book", "path": str(root / "book.epd")},
                {"name": "candidate net", "path": str(root / "nets" / "candidate.nn")},
            ]}}))
            with mock.patch.object(cloud, "run_dir_for_name", return_value=run_dir):
                paths = cloud.symlinked_inputs("r")
            self.assertEqual(paths, [root / "nets" / "candidate.nn", target.resolve()])

    def test_run_engines_come_from_the_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / "enyo_fc5052b"
            candidate.write_text("bin")
            real_sf = root / "bin" / "stockfish"
            real_sf.parent.mkdir()
            real_sf.write_text("bin")
            (root / "stockfish").symlink_to(real_sf)
            run_dir = root / "r"
            run_dir.mkdir()
            (run_dir / "manifest.json").write_text(json.dumps({"requirements": {"commands": [
                {"name": "sprt", "path": str(root / "sprt")},
                {"name": "candidate", "path": str(candidate)},
                {"name": "reference", "path": str(root / "stockfish")},
                {"name": "reference", "path": str(root / "missing")},
            ]}}))
            with mock.patch.object(cloud, "run_dir_for_name", return_value=run_dir):
                self.assertEqual(cloud.run_engines("r"), [candidate, root / "stockfish", root / "missing"])

    def test_install_engine_copies_links_and_rebuilds_enyo(self) -> None:
        pool = cloud.Pool(name="aws")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enyo = root / "enyo_fc5052b"
            enyo.write_text("bin")
            real_sf = root / "bin" / "stockfish"
            real_sf.parent.mkdir()
            real_sf.write_text("bin")
            link = root / "stockfish"
            link.symlink_to(real_sf)
            with mock.patch.object(cloud, "rsync") as rsync, mock.patch.object(cloud, "ssh") as ssh, \
                    mock.patch.object(cloud, "build_engine") as build, \
                    mock.patch.object(cloud.Pool, "state_dir", new_callable=mock.PropertyMock, return_value=root / "state"):
                cloud.install_engine(pool, "aws-1", "c7a", enyo, log=lambda _m: None)
                build.assert_called_once()
                # A plain binary is not turned into a link to itself.
                self.assertFalse(any("ln -sfn" in call.args[1] for call in ssh.call_args_list))
                ssh.reset_mock()
                rsync.reset_mock()
                cloud.install_engine(pool, "aws-1", "c7a", link, log=lambda _m: None)
                self.assertEqual(rsync.call_args.args[0], [str(real_sf.resolve())])
                self.assertTrue(any(f"ln -sfn {real_sf.resolve()} {link}" in call.args[1] for call in ssh.call_args_list))

    @staticmethod
    def write_net(path: Path, arch: int) -> Path:
        path.write_bytes(b"ENYONNUE" + (1).to_bytes(4, "little") + arch.to_bytes(4, "little") + b"weights")
        return path

    def test_reads_enyo_net_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(cloud.enyo_net_arch(self.write_net(root / "a.nn", 28)), 28)
            (root / "sf.nnue").write_bytes(b"\x00" * 32)
            self.assertIsNone(cloud.enyo_net_arch(root / "sf.nnue"))
            self.assertIsNone(cloud.enyo_net_arch(root / "missing.nn"))
            # Format 3 (enyo-29): the architecture is read whatever the format.
            (root / "f3.nn").write_bytes(b"ENYONNUE" + (3).to_bytes(4, "little") + (29).to_bytes(4, "little"))
            self.assertEqual(cloud.enyo_net_arch(root / "f3.nn"), 29)

    def test_build_falls_back_to_a_net_the_commit_accepts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nets = Path(tmp)
            new = self.write_net(nets / "enyo-28.nn", 28)
            old = self.write_net(nets / "enyo-26.nn", 26)
            os.utime(old, (1, 1))
            (nets / "reference.nn").symlink_to(new)
            pool = cloud.Pool(name="aws", engine_net=str(nets / "reference.nn"))
            used: list[Path] = []

            def fake_build(_pool, _name, _family, _base, _cached, net, *, log):
                used.append(net)
                if enyo := cloud.enyo_net_arch(net):
                    if enyo != 26:
                        raise cloud.CloudError(f"x: {net} is not\n  format 1 / architecture 26 (bytes)")

            with mock.patch.object(cloud, "_build_engine", side_effect=fake_build):
                cloud.build_engine(pool, "aws-1", "c7a", "enyo_955c153", nets / "cache", log=lambda _m: None)
            self.assertEqual(used, [new.resolve(), old.resolve()])

    def test_build_prefers_the_runs_net_and_reraises_other_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nets = Path(tmp)
            run_net = self.write_net(nets / "enyo-28.1.3.nn", 28)
            pool = cloud.Pool(name="aws", engine_net=str(self.write_net(nets / "reference.nn", 27)))
            with mock.patch.object(cloud, "_build_engine", side_effect=cloud.CloudError("bench mismatch")) as build:
                with self.assertRaisesRegex(cloud.CloudError, "bench mismatch"):
                    cloud.build_engine(pool, "aws-1", "c7a", "enyo_x", nets / "cache", log=lambda _m: None,
                                       nets=[run_net])
            self.assertEqual(build.call_args.args[5], run_net.resolve())

    def test_run_nets_are_the_runs_enyo_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enyo = self.write_net(root / "enyo-28.1.3.nn", 28)
            (root / "sf.nnue").write_bytes(b"\x00" * 32)
            run_dir = root / "r"
            run_dir.mkdir()
            (run_dir / "manifest.json").write_text(json.dumps({"requirements": {"inputs": [
                {"path": str(root / "book.epd")}, {"path": str(enyo)}, {"path": str(root / "sf.nnue")}]}}))
            with mock.patch.object(cloud, "run_dir_for_name", return_value=run_dir):
                self.assertEqual(cloud.run_nets("r"), [enyo])

    def test_release_run_never_raises(self) -> None:
        with mock.patch.object(cloud, "cloud_pools", return_value=POOLS), \
                mock.patch.object(cloud, "list_instances", side_effect=cloud.CloudError("offline")):
            messages: list[str] = []
            with mock.patch.object(cloud.time, "sleep"):
                self.assertEqual(cloud.release_run("r", log=messages.append), 0)
        self.assertIn("offline", messages[0])

    def test_release_run_tries_again_when_aws_does_not_answer(self) -> None:
        instance = cloud.Instance(id="i-1", name="aws-1", type="c7a.large", state="running", run="r",
                                  lifecycle="spot", launched="t")
        with mock.patch.object(cloud, "cloud_pools", return_value=POOLS), \
                mock.patch.object(cloud, "list_instances", side_effect=[cloud.CloudError("offline"), [instance]]), \
                mock.patch.object(cloud, "terminate") as terminate, \
                mock.patch.object(cloud, "set_ssh_host"), mock.patch.object(cloud, "forget_hosts"), \
                mock.patch.object(cloud.time, "sleep"):
            self.assertEqual(1, cloud.release_run("r", log=lambda _m: None))
        terminate.assert_called_once_with(POOLS["aws"], ["i-1"])


class BringUpTests(unittest.TestCase):
    def test_bring_up_skips_the_pools_engine_links(self) -> None:
        instance = cloud.Instance(id="i-1", name="aws-1", type="c7a.large", state="running", run="r",
                                  lifecycle="on-demand", launched="t")
        with mock.patch.object(cloud, "wait_ready", return_value="100.1.1.1"), \
                mock.patch.object(cloud, "provision") as provision, \
                mock.patch.object(cloud, "run_is_live", return_value=True), \
                mock.patch.object(cloud, "join_run", return_value=True):
            self.assertTrue(cloud.bring_up(cloud.Pool(name="aws"), instance, "r", log=lambda _m: None))
        self.assertFalse(provision.call_args.kwargs["pool_engines"])


class EngineCheckTests(unittest.TestCase):
    def test_missing_enyo_needs_its_commit_and_others_need_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            git = ["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
            commit = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                    check=True).stdout.strip()
            pool = cloud.Pool(name="aws", engine_repo=tmp)
            for name, error in ((f"enyo_{commit}", None), ("enyo_0000000", "commit 0000000 not found"),
                                ("stockfish", "is not on this host")):
                with mock.patch.object(cloud, "run_engines", return_value=[root / name]), \
                        mock.patch.object(cloud, "cache_dir", return_value=root):
                    if error is None:
                        cloud.check_engines(pool, "r")
                    else:
                        with self.assertRaisesRegex(cloud.CloudError, error):
                            cloud.check_engines(pool, "r")

    def test_join_failure_names_the_failed_command(self) -> None:
        result = subprocess.CompletedProcess([], 1, stdout=(
            "deploy: run=r\n  FAILED aws-1/linux [192 slots]: setup rc=1\n         ok\n"
            "         candidate: command failed rc=127 (path=~/e): No such file or directory\n"),
            stderr="worker set: inspect with: forge status r --verbose\n")
        self.assertIn("candidate: command failed rc=127", cloud.failure_detail(result))


class HomeBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pool = cloud.Pool(name="aws", build_host="home")
        self.instance = cloud.Instance(id="i-1", name="aws-1", type="c7a.large", state="running", run="r",
                                       lifecycle="on-demand", launched="t")
        self.engines = [self.root / "enyo_aaa", self.root / "enyo_bbb"]
        self.log: list[str] = []
        for patch in (mock.patch.object(cloud, "cache_dir", return_value=self.root),
                      mock.patch.object(cloud, "run_dir_for_name", return_value=self.root),
                      mock.patch.object(cloud, "run_engines", return_value=self.engines),
                      mock.patch.object(cloud, "run_nets", return_value=[])):
            patch.start()
            self.addCleanup(patch.stop)

    def cache(self, base: str, *, home_built: bool) -> None:
        path = cloud.engine_cache(self.pool, base, home_built=home_built)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("bin")
        path.with_name(f"{base}.nodes").write_text("123")

    def test_script_is_valid_bash_and_retargets_only_native(self) -> None:
        script = cloud.home_build_script("enyo_aaa", "znver4", 21)
        result = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        wrapper = script[script.index("#!/bin/bash"):script.index("WRAPPER\n    chmod")]
        tool = self.root / "clang"
        tool.write_text(wrapper)
        tool.chmod(0o755)
        (self.root / "clang-21").write_text('#!/bin/bash\necho "$@"\n')
        (self.root / "clang-21").chmod(0o755)
        out = subprocess.run([str(tool), "-march=native", "-mtune=native", "-march=x86-64", "a b"], text=True,
                             capture_output=True, env={**os.environ, "PATH": f"{self.root}:{os.environ['PATH']}"})
        self.assertEqual(out.stdout.strip(), "-march=znver4 -mtune=znver4 -march=x86-64 a b", out.stderr)

    def test_a_run_never_mixes_the_two_kinds(self) -> None:
        self.cache("enyo_aaa", home_built=True)
        self.cache("enyo_bbb", home_built=False)
        self.assertFalse(cloud.uses_home_built(self.pool, "r"))
        self.assertTrue(cloud.wants_home_build(self.pool, "r"))
        self.cache("enyo_bbb", home_built=True)
        self.assertTrue(cloud.uses_home_built(self.pool, "r"))
        self.assertFalse(cloud.wants_home_build(self.pool, "r"))
        self.cache("enyo_aaa", home_built=False)  # both built on the cloud: use those
        self.assertFalse(cloud.uses_home_built(self.pool, "r"))

    def test_bad_bench_on_the_instance_builds_both_there(self) -> None:
        for base in ("enyo_aaa", "enyo_bbb"):
            self.cache(base, home_built=True)
        with mock.patch.object(cloud, "rsync"), mock.patch.object(cloud, "build_engine") as build, \
                mock.patch.object(cloud, "ssh", return_value=subprocess.CompletedProcess([], 0, "999\n", "")):
            cloud.install_run_engines(self.pool, self.instance, "r", log=self.log.append)
        self.assertEqual([call.args[3] for call in build.call_args_list], ["enyo_aaa", "enyo_bbb"])
        self.assertIn("bench nodes 999, expected 123", self.log[0])

    def test_paused_or_failing_build_host_is_left_to_the_instance(self) -> None:
        with mock.patch("forge_lib.holds.host_hold_limit", return_value="0%"), \
                mock.patch.object(cloud, "build_engine") as build:
            self.assertFalse(cloud.build_at_home(self.pool, ["enyo_aaa"], log=self.log.append))
        build.assert_not_called()
        with mock.patch("forge_lib.holds.host_hold_limit", return_value=None), \
                mock.patch.object(cloud, "build_engine", side_effect=cloud.CloudError("no route")):
            self.assertFalse(cloud.build_at_home(self.pool, ["enyo_aaa"], log=self.log.append))

    def test_a_request_to_stop_during_the_build_starts_nothing(self) -> None:
        def build(*_args: object, **_kwargs: object) -> bool:
            cloud.note_request("r", "aws")  # aws:0 meanwhile
            return True

        with mock.patch.object(cloud, "instance_types", return_value=C7A), \
                mock.patch.object(cloud, "check_tailnet"), mock.patch.object(cloud, "check_engines"), \
                mock.patch.object(cloud, "run_is_live", return_value=True), \
                mock.patch.object(cloud, "build_at_home", side_effect=build), \
                mock.patch.object(cloud, "launch") as launch:
            self.assertEqual(cloud.scale(self.pool, "r", 64, log=self.log.append), 0)
        launch.assert_not_called()


class TailnetTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "r"
        self.run_dir.mkdir()
        key = self.root / "tailscale.key"
        key.write_text("secret-key\n", encoding="utf-8")
        self.pool = cloud.Pool(name="aws", tailscale_key=str(key), boot_timeout_seconds=0)
        self.instance = cloud.Instance(id="i-1", name="aws-1", type="c7a.large", state="running", run="r",
                                       lifecycle="on-demand", launched="t")
        for patch in (mock.patch.object(cloud, "cache_dir", return_value=self.root),
                      mock.patch.object(cloud, "run_dir_for_name", return_value=self.run_dir),
                      mock.patch.object(cloud, "terminate"),
                      mock.patch.object(cloud, "set_ssh_host")):
            patch.start()
            self.addCleanup(patch.stop)

    def on_tailnet(self, name: str, state: str = "Running", stable_id: str | None = None):
        return mock.patch.object(cloud, "tailscale_status", return_value={
            "BackendState": state, "CurrentTailnet": {"MagicDNSSuffix": name, "StableID": stable_id or f"id-{name}"}})

    def test_a_renamed_tailnet_is_the_same_tailnet(self) -> None:
        with self.on_tailnet("old.ts.net", stable_id="T1"):
            cloud.remember_tailnet(self.pool)
        with self.on_tailnet("renamed.ts.net", stable_id="T1"):
            cloud.check_tailnet(self.pool)

    def test_missing_quota_is_reported(self) -> None:
        for cores in (None, 64):
            with mock.patch.object(cloud, "instance_types", return_value=C7A), \
                    mock.patch.object(cloud, "list_instances", return_value=[]), \
                    mock.patch.object(cloud, "free_vcpus", return_value=0), \
                    mock.patch.object(cloud, "launch") as launch:
                self.assertEqual(cloud.scale(self.pool, "r", cores, log=lambda _m: None), 1)
                launch.assert_not_called()
                self.assertIn("no free on-demand quota", cloud.problem_texts(self.run_dir)[0])
                self.assertEqual(cloud.scale(self.pool, "r", 0, log=lambda _m: None), 0)
            self.assertEqual(cloud.problem_texts(self.run_dir), [])

    def test_refuses_a_key_from_another_tailnet(self) -> None:
        with self.on_tailnet("old.ts.net"):
            cloud.check_tailnet(self.pool)  # unknown key: nothing to compare
            cloud.remember_tailnet(self.pool)
            cloud.check_tailnet(self.pool)
        self.assertNotIn("secret-key", (self.root / "cloud" / "tailnets.json").read_text(encoding="utf-8"))
        with self.on_tailnet("new.ts.net"):
            with self.assertRaisesRegex(cloud.CloudError, "new.ts.net.*belongs to old.ts.net"):
                cloud.check_tailnet(self.pool)
            Path(self.pool.tailscale_key).write_text("replaced", encoding="utf-8")
            cloud.check_tailnet(self.pool)

    def test_refuses_when_tailscale_is_not_connected(self) -> None:
        with self.on_tailnet("", "NeedsLogin"), self.assertRaisesRegex(cloud.CloudError, "NeedsLogin"):
            cloud.check_tailnet(self.pool)

    def test_mismatch_launches_nothing_and_is_reported(self) -> None:
        with self.on_tailnet("old.ts.net"):
            cloud.remember_tailnet(self.pool)
        with self.on_tailnet("new.ts.net"), \
                mock.patch.object(cloud, "instance_types", return_value=C7A), \
                mock.patch.object(cloud, "list_instances", return_value=[]), \
                mock.patch.object(cloud, "free_vcpus", return_value=192), \
                mock.patch.object(cloud, "launch") as launch:
            with self.assertRaises(cloud.CloudError):
                cloud.scale(self.pool, "r", None, log=lambda _m: None)
            launch.assert_not_called()
            summary = {"manifest": str(self.run_dir / "manifest.json")}
            with mock.patch("forge_lib.holds.active_holds", return_value={}):
                lines = status.run_limit_lines(summary)
            self.assertEqual(len(lines), 1)
            self.assertRegex(lines[0], r"^limited: aws \(cloud launch failed \d\d:\d\d: .*old\.ts\.net")
            cloud.scale(self.pool, "r", 0, log=lambda _m: None)
            self.assertEqual(cloud.problem_texts(self.run_dir), [])

    def test_unseen_instance_names_the_tailnet_and_another_joining_keeps_it(self) -> None:
        with self.on_tailnet("new.ts.net"):
            self.assertFalse(cloud.bring_up(self.pool, self.instance, "r", log=lambda _m: None))
        self.assertIn("never appeared on this host's tailnet (new.ts.net)", cloud.problem_texts(self.run_dir)[0])
        with mock.patch.object(cloud, "wait_ready", return_value="100.1.1.1"), \
                mock.patch.object(cloud, "provision"), \
                mock.patch.object(cloud, "run_is_live", return_value=True), \
                mock.patch.object(cloud, "join_run", return_value=True):
            other = cloud.Instance(id="i-2", name="aws-2", type="c7a.large", state="running", run="r",
                                   lifecycle="on-demand", launched="t")
            self.assertTrue(cloud.bring_up(self.pool, other, "r", log=lambda _m: None))
        self.assertEqual(len(cloud.problem_texts(self.run_dir)), 1)
        cloud.clear_problems("r", "aws-eu")
        self.assertEqual(len(cloud.problem_texts(self.run_dir)), 1)
        cloud.clear_problems("r", "aws")
        self.assertEqual(cloud.problem_texts(self.run_dir), [])




class SshCapacityTests(unittest.TestCase):
    def config(self, root: Path, main: str, extra: str | None = None) -> Path:
        path = root / "sshd_config"
        path.write_text(main.replace("@DIR@", str(root / "conf.d")), encoding="utf-8")
        (root / "conf.d").mkdir()
        if extra is not None:
            (root / "conf.d" / "forge.conf").write_text(extra, encoding="utf-8")
        return path

    def test_included_setting_comes_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self.config(Path(tmp), "Include @DIR@/*.conf\nMaxStartups 20\n", "MaxStartups 300:30:600\n")
            self.assertEqual(300, cloud.sshd_max_startups(path))
            cloud.check_ssh_capacity(192, path)

    def test_default_limit_refuses_a_large_launch_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self.config(Path(tmp), "Include @DIR@/*.conf\nPort 22\nMatch User x\n  MaxStartups 500\n")
            self.assertEqual(10, cloud.sshd_max_startups(path))
            cloud.check_ssh_capacity(16, path)
            with self.assertRaises(cloud.CloudError) as raised:
                cloud.check_ssh_capacity(96, path)
            self.assertIn("MaxStartups 300:30:600", str(raised.exception))

    def test_unreadable_config_does_not_block(self) -> None:
        cloud.check_ssh_capacity(192, Path("/nonexistent/sshd_config"))


class CloudRunChoiceTests(unittest.TestCase):
    """forge worker set aws:max without a run: a GPU training beside an SPRT is no choice."""

    def choose(self, resources: dict[str, dict]) -> list[str]:
        with (
            mock.patch.object(workers, "active_local_run_names", return_value=list(resources)),
            mock.patch.object(workers, "materialized_run_paths",
                              side_effect=lambda run_dir, label: (label, Path(label), Path(label))),
            mock.patch.object(workers, "run_dir_for_name", side_effect=lambda name: Path(name)),
            mock.patch.object(workers, "load_manifest", side_effect=lambda path: {"run": str(path)}),
            mock.patch.object(workers, "manifest_task_resources",
                              side_effect=lambda manifest: resources[manifest["run"]]),
        ):
            return [name for name, _m, _w in workers.cloud_run_paths(None, lease_seconds=600)]

    def test_the_sprt_is_chosen_beside_a_gpu_training(self) -> None:
        self.assertEqual(["sprt-a"], self.choose({"train-b": {"gpu": 1, "threads": 24}, "sprt-a": {"threads": 1}}))

    def test_two_cpu_runs_still_need_a_name(self) -> None:
        with self.assertRaisesRegex(SystemExit, "specify one: sprt-a, sprt-b"):
            self.choose({"sprt-a": {"threads": 1}, "sprt-b": {"threads": 1}, "train-c": {"gpu": 1}})

    def test_only_gpu_runs_is_said(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no active Forge run can use cloud workers"):
            self.choose({"train-c": {"gpu": 1}})

if __name__ == "__main__":
    unittest.main()
