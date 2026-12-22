"""Stopped FMN students must remain inspectable without progress.json or a GPU."""

import contextlib
import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path

from toy_monitor.__main__ import handler, main, options
from toy_monitor.service import Source, feedback_at, view


def student(step, **fields):
    # 2acb1f2 writes cumulative steps and a nested student_only group. No
    # task, course, checkpoint or teacher-only metadata in this generation.
    row = dict(
        iteration=step, seed=31667, toys=4, teacher_probability=0., teacher_fraction=0.,
        student_only=dict(episodes=4, goals=2, gentle_goals=1, clean_goals=1, falls=0,
                          outside=0, timeouts=2, faults=0, goal_rate=.5,
                          gentle_goal_rate=.25, clean_goal_rate=.25,
                          events_per_episode=1.25, mean_peak_n=30),
        steps=step * 8192, steps_per_second=4096, sample_s=1.5, update_s=.5,
        physics_replays_this_iter=160, student_updates=8, loss=.08, joint_mae_rad=.0625,
    )
    return dict(row, **fields)


class LegacyStudentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args, _ = options(["--tail", "5"])
        self.src = Source(dict(name="4004", root=str(self.root), gpu=False), self.args)

    def write(self, name, *rows, age=0):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        path = folder / "metrics.jsonl"
        with path.open("a") as f:
            for row in rows:
                print(json.dumps(row), file=f)
        stamp = time.time() - age
        os.utime(path, (stamp, stamp))
        return folder

    def snapshot(self, metric="", scope="student"):
        return view([self.src], self.args, metric, scope=scope)

    def test_stopped_student_and_live_student_without_teacher_jobs(self):
        self.write("yesterday", student(15048), age=86400)
        self.write("earlier", student(14605), age=172800)
        self.write("teacher", dict(iteration=26700, reward=3.8, wm_loss=.43))
        self.write("live", student(1, teacher_fraction=1., student_only=dict(episodes=0)))
        self.src.poll()
        state = self.snapshot()
        self.assertEqual([r["name"] for r in state["runs"]], ["live", "yesterday", "earlier"])
        self.assertEqual(state["metric"], "rolling_goal_rate")
        self.assertNotIn("wm_loss", state["metrics"])
        live, stopped, _ = state["runs"]
        self.assertTrue(live["active"])
        self.assertIsNone(live["series"][0][1])
        self.assertEqual(stopped["state"], "stale")
        self.assertFalse(stopped["active"])
        self.assertIsNone(stopped["saved"])
        self.assertEqual(stopped["sps"], 4096)
        self.assertEqual(stopped["series"], [[15048, .5]])
        self.assertEqual(stopped["diagnosis"]["student"]["timeouts"], 2)
        self.assertIn("关节 MAE", stopped["feedback"])
        self.assertNotIn("WM损失", stopped["feedback"])
        for scope in ("", "active", "student", "history", "catalog"):
            state = self.snapshot(scope=scope)
            self.assertEqual((state["active_count"], state["history_count"], state["student_count"]), (2, 2, 3))
        all_cards = {r["name"]: r for r in self.snapshot(scope="")["runs"]}
        self.assertEqual(all_cards["yesterday"]["diagnosis"]["student"]["episodes"], 4)

    def test_student_view_http_and_cli_keep_history(self):
        self.write("archive", student(15048), age=86400)
        self.write("other", dict(iteration=54, reward=2.9))
        self.src.poll()
        with ThreadingHTTPServer(("127.0.0.1", 0), handler(self.snapshot)) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
            thread.start()
            try:
                conn = http.client.HTTPConnection(*server.server_address, timeout=5)
                self.addCleanup(conn.close)
                conn.request("GET", "/api/state?scope=student")
                state = json.loads(conn.getresponse().read())
                self.assertEqual(state["student_count"], 1)
                conn.request("GET", "/summary.txt?scope=student")
                summary = conn.getresponse().read().decode()
            finally:
                server.shutdown()
                thread.join()
        self.assertIn("archive", summary)
        self.assertIn("50.00%", summary)
        self.assertNotIn("other", summary)
        config = self.root / "sources.json"
        config.write_text(json.dumps(dict(sources=[self.src.spec])))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["--config", str(config), "--brief", "--student"])
        self.assertEqual(code, 0)
        self.assertIn("archive", output.getvalue())
        self.assertNotIn("other", output.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--config", str(config), "--once", "--student"]), 0)
        archived, = json.loads(output.getvalue())["runs"]
        self.assertEqual(archived["name"], "archive")
        self.assertEqual(archived["diagnosis"]["student"]["episodes"], 4)

    def test_new_seed_mode_and_teacher_curves(self):
        self.write("student", student(1, vision_seed_mode="legacy"),
                   student(2, vision_seed_mode="layout"))
        signals = dict(route_deadline_lag_m=.1, route_deadline_late_share=.2,
                       route_deadline_reward=-.1, imagined_deadline_reward=-.08,
                       hard_hit_rate=.02, predicted_hard_hit_rate=.04, hard_hit_cost=.01,
                       imagined_hard_hit_cost=.02)
        self.write("teacher", dict(iteration=12, reward=3.8, **signals))
        self.src.poll()
        student_card, = self.snapshot()["runs"]
        self.assertEqual(student_card["latest"]["vision_seed_mode"], "layout")
        self.assertEqual(student_card["latest"]["rolling_episodes"], 4)
        teacher = next(r for r in self.snapshot(scope="active")["runs"] if r["name"] == "teacher")
        for key, value in signals.items():
            self.assertEqual(teacher["curves"][key], [[12, value]])
            self.assertEqual(teacher["latest"][key], value)

    def test_resume_drops_obsolete_scores_and_course_decisions(self):
        # b79e027 and later append in the same directory after --resume.
        self.write("resume", student(9), student(10), student(11, course_decision="promote", next_toys=6))
        self.src.poll()
        self.write("resume", student(10, joint_mae_rad=.1, course_reference_applied=False,
                                     course_reference_rejected="zero_gentle_goals"))
        for new_process in (False, True):
            if new_process:
                self.src = Source(self.src.spec, self.args)
            self.src.poll()
            card, = self.snapshot()["runs"]
            self.assertEqual(card["curves"]["joint_mae_rad"], [[9, .0625], [10, .1]])
            self.assertEqual(card["latest"]["course_reference_rejected"], "zero_gentle_goals")
            self.assertNotIn("#11", card["feedback"])
            self.assertEqual(card["diagnosis"]["student"]["episodes"], 8)
            self.assertIsNone(feedback_at([self.src], card["id"], 11))

    @unittest.skipUnless(find_spec("tensorboard"), "optional TensorBoard dependency")
    def test_tensorboard_resume_and_placeholder_jsonl(self):
        from tensorboard.compat.proto.event_pb2 import Event, SessionLog
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        from toy_monitor.tb import read_events

        folder = self.write("archive")
        for restart, steps in ((False, [10, 11, 12, 13]), (True, [11, 12])):
            writer = EventFileWriter(str(folder))
            try:
                if restart:
                    writer.add_event(Event(step=11, session_log=SessionLog(status=SessionLog.START)))
                for i in steps:
                    fields = {"train/joint_mae_rad": .25 if restart else .125,
                              "train/teacher_fraction": 0., "student_only/episodes": 2,
                              "student_only/goals": 1, "ToyState/vision_seed_mode": 1}
                    for tag, value in fields.items():
                        summary = Summary(value=[Summary.Value(tag=tag, simple_value=value)])
                        writer.add_event(Event(step=i, summary=summary))
            finally:
                writer.close()
            self.src.poll()
        card, = self.snapshot()["runs"]
        self.assertEqual(card["input"], "TensorBoard")
        self.assertEqual(card["latest"]["vision_seed_mode"], "layout")
        self.assertEqual(read_events(folder, 1)[0]["iteration"], 12)
        self.assertEqual(card["curves"]["joint_mae_rad"], [[10, .125], [11, .25], [12, .25]])
        self.assertEqual(card["diagnosis"]["student"]["episodes"], 6)
        self.write("archive", student(123))
        self.src.poll()
        card, = self.snapshot()["runs"]
        self.assertEqual(card["input"], "Toy JSONL")
        self.assertEqual(card["curves"]["joint_mae_rad"], [[123, .0625]])
