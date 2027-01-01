"""The web page's sound when a run ends: run the page's own functions in node."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_lib import web  # noqa: E402


def between(start: str, end: str) -> str:
    begin = web._HTML.index(start)
    return web._HTML[begin:web._HTML.index(end, begin)]


def run(name: str, state: str) -> dict:
    return {"run": name, "state": state}


@unittest.skipUnless(shutil.which("node"), "needs node")
class FinishedRunSoundTests(unittest.TestCase):
    def sounds(self, *refreshes: dict, history: list[dict] | None = None) -> list[str]:
        script = "\n".join((
            "const played = []; const playDing = sound => played.push(sound);",
            f"const STATUS_TIMEOUT_MS = 15000; const fetch = async () => ({{json: async () => ({{runs: {json.dumps(history or [])}}})}});",
            between("    function runIsActive(", "    function ensureAudioContext("),
            between("    let watchedRuns = null;", "    // UI state persistence"),
            f"(async () => {{ for (const data of {json.dumps(refreshes)}) await notifyFinishedRuns(data);",
            "console.log(JSON.stringify(played)); })();",
        ))
        return json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)

    def test_a_run_that_ends_sounds_once(self) -> None:
        live = {"runs": [run("a", "current")]}
        for state, sound in (("done", "done"), ("stopped", "done"), ("failed", "failed")):
            with self.subTest(state=state):
                ended = {"runs": [run("a", state)]}
                self.assertEqual(self.sounds(live, live, ended, ended), [sound])

    def test_a_run_is_not_over_while_it_is_stopping(self) -> None:
        self.assertEqual(self.sounds({"runs": [run("a", "current")]}, {"runs": [run("a", "stopping")]}), [])

    def test_runs_that_had_ended_when_the_page_opened_are_silent(self) -> None:
        ended = {"runs": [run("a", "done")]}
        self.assertEqual(self.sounds(ended, ended), [])

    def test_a_run_that_moved_to_the_history_sounds(self) -> None:
        self.assertEqual(self.sounds({"runs": [run("a", "current")]}, {"runs": []}, {"runs": []},
                                     history=[run("a", "done")]), ["done"])

    def test_a_deleted_run_and_one_that_was_missing_for_a_moment_are_silent(self) -> None:
        live, none = {"runs": [run("a", "current")]}, {"runs": []}
        self.assertEqual(self.sounds(live, *[none] * 15), [])
        self.assertEqual(self.sounds(live, none, live), [])

    def test_speed_runs_sound_too(self) -> None:
        def speed(*states: str) -> dict:
            return {"speed_runs": [{"name": f"s{n}", "status": state} for n, state in enumerate(states)]}

        self.assertEqual(self.sounds(speed("running", "running"), speed("done", "running"), speed("done", "failed")),
                         ["done", "failed"])


if __name__ == "__main__":
    unittest.main()
