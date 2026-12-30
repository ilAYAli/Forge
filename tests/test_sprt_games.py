from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from forge_lib import sprt_games, tasks

GAME = '[Event "x"]\n[Round "1"]\n[Termination "{}"]\n\n1. e4 {{+0.30/12 0.1s}} e5 *\n'
COMMAND = (
    "~/sprt --candidate-uci Hash=128 --candidate-uci nnue_file=~/nets/a.nn --reference-uci nnue_file=~/nets/b.nn "
    "--candidate ~/engines/{} --reference ~/engines/enyo_9261551 --book ~/b.epd --threads 1 --tc 10+0.1 "
    "--candidate-tc 30+0.3 --games 2"
)


def manifest(root: Path, engine: str = "enyo_d93e9ed") -> dict:
    return {
        "schema": "forge.task.v1", "name": "sprt-x", "kind": "sprt", "comment": "why",
        "state_dir": str(root / "state"), "log_dir": str(root / "logs"),
        "tasks": [{"id": "sprt_0000", "index": 0, "command": COMMAND.format(engine),
                   "outputs": [str(root / "outputs/sprt_0000/logs/sprt_0000.log")]}],
    }


class SyncTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.worker, self.run_dir = manifest(self.root / "w"), manifest(self.root / "c")
        task = self.worker["tasks"][0]
        self.pgn = Path(task["outputs"][0]).with_suffix(".pgn")
        for path, text in (
            (Path(task["outputs"][0]), "log"), (self.pgn, GAME.format("normal")),
            (tasks.task_log_path(self.worker, task), "ok"),
            (tasks.task_done_path(self.worker, task), json.dumps({"task": "sprt_0000", "rc": 0})),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def sync(self, coordinator: str = "") -> None:
        with mock.patch.object(tasks, "heartbeat_on_coordinator"):
            tasks.sync_task_result(
                coordinator=coordinator, coordinator_manifest=self.run_dir, local_manifest=self.worker,
                coordinator_task=self.run_dir["tasks"][0], local_task=self.worker["tasks"][0],
                worker="w", claim_id="c",
            )

    def test_games_arrive_with_the_result(self) -> None:
        self.sync()
        self.assertTrue((self.root / "c/outputs/sprt_0000/logs/sprt_0000.pgn").is_file())

    def test_remote_games_share_the_connection_and_the_marker_is_last(self) -> None:
        sent = []

        def cli(_coordinator, args, input_text=None):
            sent.append((args, json.loads(input_text)))
            return subprocess.CompletedProcess(args, 0, "", "")

        with mock.patch.object(tasks, "run_coordinator_cli", side_effect=cli):
            self.sync("host:/runs")
        self.assertEqual(1, len(sent))
        args, contents = sent[0]
        self.assertTrue(args[2].endswith("sprt_0000.pgn"))
        self.assertIn("done.json", args[-1])
        self.assertIn("Termination", base64.b64decode(contents[0]).decode())

    def test_games_that_cannot_be_copied_do_not_lose_the_result(self) -> None:
        real = tasks.sync_files_to_coordinator

        def failing(coordinator, transfers):
            if any(local.suffix == ".pgn" for local, _ in transfers):
                raise OSError("disk full")
            real(coordinator, transfers)

        with mock.patch.object(tasks, "sync_files_to_coordinator", side_effect=failing):
            self.sync()
        self.assertTrue(tasks.task_done_path(self.run_dir, self.run_dir["tasks"][0]).is_file())


class SaveTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        patch = mock.patch.dict(os.environ, {"FORGE_GAMES_DIR": str(self.root / "kept")})
        patch.start()
        self.addCleanup(patch.stop)
        space = mock.patch.object(sprt_games.shutil, "disk_usage", return_value=mock.Mock(free=10**12))
        self.space = space.start()
        self.addCleanup(space.stop)
        self.run_dir = self.root / "sprt-x"
        (self.run_dir / "state").mkdir(parents=True)
        for index, ending in enumerate(("normal", "time forfeit")):
            name = f"sprt_{index:04d}"
            logs = self.run_dir / "outputs" / name / "logs"
            logs.mkdir(parents=True)
            (logs / f"{name}.pgn").write_text(GAME.format(ending))
            (self.run_dir / "state" / f"{name}.done.json").write_text(json.dumps({"worker": {"name": "h1"}}))

    def test_packs_all_games_and_says_what_played(self) -> None:
        target = sprt_games.save_run_games(self.run_dir, manifest(self.run_dir), "run_done")
        text = subprocess.run(["zstd", "-dc", str(target)], capture_output=True, text=True, check=True).stdout
        self.assertEqual(2, text.count("[Event "))
        record = json.loads((target.parent / "run.json").read_text())
        self.assertEqual({"normal": 1, "time forfeit": 1}, record["terminations"])
        self.assertEqual({"h1": 2}, record["hosts"])
        self.assertEqual(("enyo_d93e9ed", "a.nn", "30+0.3"),
                         tuple(record["candidate"][key] for key in ("engine", "net", "tc")))
        self.assertEqual("10+0.1", record["reference"]["tc"])
        self.assertEqual([], list(self.run_dir.glob("outputs/*/logs/*.pgn")))

    def test_a_stopped_run_keeps_its_files_for_the_resume(self) -> None:
        self.assertIsNotNone(sprt_games.save_run_games(self.run_dir, manifest(self.run_dir), "run_stopped"))
        self.assertEqual(2, len(list(self.run_dir.glob("outputs/*/logs/*.pgn"))))

    def test_private_bots_and_a_full_disk_keep_nothing(self) -> None:
        self.assertIsNone(sprt_games.save_run_games(self.run_dir, manifest(self.run_dir, "purplehaze_1"), "run_done"))
        self.space.return_value = mock.Mock(free=1)
        self.assertIsNone(sprt_games.save_run_games(self.run_dir, manifest(self.run_dir), "run_done"))
        self.assertFalse((self.root / "kept/sprt-x").exists())


if __name__ == "__main__":
    unittest.main()
