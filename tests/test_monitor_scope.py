"""Web scopes are projections of one published snapshot, never new polls."""

import gzip
import http.client
import json
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from toy_monitor.__main__ import handler, options
from toy_monitor.service import Source, feedback_at, view


class ScopeTest(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.args, _ = options(["--stale", "180"])
        self.src = Source(dict(name="local", root="/runs", gpu_map={"old": 1}), self.args)

    def run_data(self, name, rows=None, age=2, gpu=None, status="running"):
        return dict(
            path="/runs/" + name,
            mtime=self.now - age,
            events=False,
            progress=dict(status=status),
            rows=rows if rows is not None else [dict(iteration=1, reward=2)],
            pids=[45] if gpu is not None else [],
            gpu_ids=[gpu] if gpu is not None else [],
        )

    def ingest(self, *runs):
        self.src.ingest(dict(time=self.now, runs=runs, gpus=[dict(id=i) for i in range(4)]))

    def snapshot(self, metric="", scope="", include=()):
        return view([self.src], self.args, metric, scope=scope, include=include)

    def test_feedback_at_matches_only_an_exact_cached_iteration(self):
        self.ingest(self.run_data("job", [dict(iteration=i, reward=i / 2) for i in (0, 2, 9)]))
        rid = self.snapshot()["runs"][0]["id"]
        for i in (0, 2, 9):
            result = feedback_at([self.src], rid, i)
            self.assertEqual(result["iteration"], i)
            self.assertEqual(result["latest"], {"iteration": i, "reward": i / 2})
        for step in (1, 7, 10, "2", False, -1, 2.0):
            self.assertIsNone(feedback_at([self.src], rid, step))
        self.assertIsNone(feedback_at([self.src], "absent", 0))
        self.ingest(self.run_data("other", []))
        self.assertIsNone(feedback_at([self.src], self.snapshot()["runs"][0]["id"], 0))

    def test_feedback_at_excludes_later_training_and_process_evidence(self):
        rows = [
            dict(iteration=4, reward=1, toys=8),
            dict(iteration=5, reward=2, toys=8, block_episodes=0, block_goal_rate=0, wm_loss=0.12),
        ]
        self.ingest(self.run_data("job", rows))
        rid = self.snapshot()["runs"][0]["id"]
        expected = feedback_at([self.src], rid, 5)
        self.assertIsNone(expected["latest"]["block_goal_rate"])
        self.assertEqual(expected["latest"]["wm_loss"], 0.12)
        result = expected["result_row"]
        self.assertEqual(result["日志轮次"], 5)
        self.assertEqual(result["末轮奖励"], 2)
        self.assertIsNone(result["到达率(%)"])
        self.assertIsNone(result["保存轮次"])
        self.assertFalse(result["实测 GPU"])
        later = self.run_data(
            "job",
            [dict(iteration=6, reward=91, toys=64, block_decision="promote", block_next_toys=96)],
            gpu=3,
            status="finished",
        )
        later["progress"]["through"] = 6
        self.ingest(later)
        self.assertEqual(expected, feedback_at([self.src], rid, 5))
        self.assertEqual(self.snapshot("block_goal_rate")["runs"][0]["series"][1], [5, 0])
        self.assertEqual(feedback_at([self.src], rid, 6)["latest"]["toys"], 64)

    def test_history_catalog_does_not_materialize_time_series_or_feedback(self):
        self.ingest(
            self.run_data("now"),
            self.run_data("before", status="finished"),
            self.run_data("old", age=999),
        )
        with (
            patch("toy_monitor.service._series", side_effect=AssertionError("catalog read series")),
            patch("toy_monitor.service.export_snapshot", side_effect=AssertionError("catalog made feedback")),
        ):
            catalog = self.snapshot(scope="catalog")
        self.assertEqual((catalog["active_count"], catalog["history_count"]), (1, 2))
        self.assertEqual(catalog["metrics"], [])
        self.assertIsNone(catalog["metric"])
        self.assertEqual([r["name"] for r in catalog["runs"]], ["before", "old"])
        self.assertEqual(catalog["hosts"], self.snapshot()["hosts"])
        for run in catalog["runs"]:
            self.assertFalse(run["active"])
            self.assertEqual(run["latest"]["iteration"], 1)
            self.assertTrue(run["id"])
            self.assertFalse({"series", "curves", "feedback", "result_row"}.intersection(run))

    def test_selected_history_appended_in_order_with_no_leaked_metrics(self):
        self.ingest(
            self.run_data("before", [dict(iteration=8, custom=12)], status="finished"),
            self.run_data("live", [dict(iteration=9, reward=3)]),
            self.run_data("unselected", [dict(iteration=3, hidden_metric=87)], age=999),
            self.run_data("old", [dict(iteration=4, wm_loss=2)], age=999),
        )
        ids = {r["name"]: r["id"] for r in self.snapshot()["runs"]}
        include = [ids["old"], ids["live"], "0" * 20, ids["before"], ids["old"]]
        result = self.snapshot("custom", "active", include)
        self.assertEqual((result["active_count"], result["history_count"]), (1, 3))
        self.assertEqual([r["name"] for r in result["runs"]], ["live", "old", "before"])
        self.assertEqual([r["active"] for r in result["runs"]], [True, False, False])
        self.assertEqual(result["metrics"], ["custom", "reward", "wm_loss"])
        self.assertEqual(result["runs"][-1]["series"], [[8, 12]])
        self.assertEqual(result["runs"][1]["curves"]["wm_loss"], [[4, 2]])
        for snapshot in (result, self.snapshot(scope="history")):
            for run in snapshot["runs"]:
                self.assertIsInstance(run["feedback"], str)
                self.assertTrue(run["feedback"].strip())
        self.assertEqual(len(self.snapshot(scope="active")["runs"]), 1)
        self.assertTrue(all("feedback" not in r for r in self.snapshot()["runs"]))
        with self.assertRaises(ValueError):
            self.snapshot(scope="history", include=include)

    def test_pinned_live_task_remains_visible_after_completion(self):
        self.ingest(self.run_data("run"))
        rid = self.snapshot(scope="active")["runs"][0]["id"]
        self.ingest(self.run_data("run", status="finished"))
        self.assertEqual(self.snapshot(scope="active")["runs"], [])
        archived = self.snapshot(scope="active", include=[rid])
        self.assertEqual((archived["active_count"], archived["history_count"]), (0, 1))
        self.assertEqual(archived["runs"][0]["id"], rid)
        self.assertFalse(archived["runs"][0]["active"])

    def test_active_and_history_partition_with_process_evidence(self):
        self.ingest(
            self.run_data("recent"),
            self.run_data("pending", rows=[], status="starting"),
            self.run_data("compiling", gpu=0, age=730),
            self.run_data("starting", gpu=2, age=730, rows=[]),
            self.run_data("old", age=730),
            self.run_data("past", age=730, rows=[]),
            self.run_data("done", gpu=1, status="finished"),
            self.run_data("failed", gpu=3, status="error"),
        )
        active = self.snapshot(scope="active")
        self.assertEqual(
            {r["name"]: r["state"] for r in active["runs"]},
            {"recent": "live", "pending": "waiting", "compiling": "stale", "starting": "stale"},
        )
        self.assertTrue(all(r["active"] for r in active["runs"]))
        self.assertTrue(active["hosts"][0]["checks"])
        history = self.snapshot(scope="history")
        self.assertEqual({r["name"] for r in history["runs"]}, {"old", "past", "done", "failed"})
        self.assertTrue(all(not r["active"] for r in history["runs"]))
        all_runs = self.snapshot()
        self.assertEqual(len(all_runs["runs"]), 8)
        self.assertTrue(all("curves" not in r for r in all_runs["runs"]))
        for state in (active, history, all_runs):
            self.assertEqual((state["active_count"], state["history_count"]), (4, 4))

    def test_age_offline_and_no_history_fallback(self):
        self.ingest(self.run_data("job", gpu=2), self.run_data("recent"))
        with patch("toy_monitor.service.time.time", return_value=self.now + 1000):
            self.assertEqual([r["name"] for r in self.snapshot(scope="active")["runs"]], ["job"])
        host, group = self.src.public
        self.src.public = (dict(host, online=False, warnings=["SSH error"]), group)
        active = self.snapshot(scope="active")
        self.assertEqual(active["runs"], [])
        self.assertEqual(active["metrics"], [])
        self.assertEqual(active["history_count"], 2)
        self.assertEqual(active["hosts"][0]["warnings"], ["SSH error"])
        for r in self.snapshot(scope="history")["runs"]:
            self.assertFalse(r["active"])
            self.assertEqual(r["allocation"]["observed"], [])
            self.assertEqual(r["state"], "offline")

    def test_empty_source_and_disjoint_metric_menus(self):
        self.assertEqual(self.snapshot(scope="active")["active_count"], 0)
        self.ingest(
            self.run_data("live", [dict(iteration=3, wm_loss=0.25)]),
            self.run_data("archive", [dict(iteration=7, reward=3, custom=2)], age=999),
        )
        active = self.snapshot("custom", "active")
        self.assertEqual(active["metric"], "wm_loss")
        self.assertEqual(active["metrics"], ["wm_loss"])
        self.assertEqual(active["runs"][0]["curves"], {"wm_loss": [[3, 0.25]]})
        history = self.snapshot("custom", "history")
        self.assertEqual(history["metric"], "custom")
        self.assertNotIn("wm_loss", history["metrics"])

    def test_multiple_curves_zero_denominators_and_gaps_are_preserved(self):
        self.ingest(
            self.run_data(
                "contact",
                [
                    dict(
                        iteration=1,
                        steps=80,
                        elapsed_s=2,
                        block_episodes=10,
                        block_goal_rate=0,
                        block_clean_goal_rate=0,
                        actor_ms=12,
                    ),
                    dict(iteration=2, block_episodes=2, block_goal_rate=0.5, block_clean_goal_rate=0),
                    dict(
                        iteration=4,
                        steps=120,
                        elapsed_s=3,
                        block_episodes=0,
                        block_goal_rate=0,
                        block_clean_goal_rate=0,
                        block_gentle_goal_rate=0,
                        actor_ms=9,
                        per_foot=[1, 5, 8, 4],
                        reward=float("nan"),
                    ),
                ],
            ),
            self.run_data(
                "strict",
                [
                    dict(iteration=4, strict_success_rate=0.1),
                    dict(iteration=5, strict_success_rate=0, strict_episodes=0),
                ],
            ),
        )
        state = self.snapshot("per_foot/RL", "active")
        json.dumps(state, allow_nan=False)
        contact, strict = state["runs"]
        curves = contact["curves"]
        self.assertEqual(curves["per_foot/RL"], [[1, None], [2, None], [4, 8]])
        self.assertEqual(curves["per_foot/RL"], contact["series"])
        self.assertEqual(curves["steps_per_s"], [[1, 40], [2, None], [4, 40]])
        self.assertEqual(curves["actor_ms"], [[1, 12], [2, None], [4, 9]])
        self.assertEqual(curves["block_goal_rate"], [[1, 0], [2, 0.5], [4, None]])
        self.assertEqual(curves["block_clean_goal_rate"][-1], [4, None])
        self.assertIsNone(contact["latest"]["block_gentle_goal_rate"])
        self.assertEqual(strict["curves"]["strict_success_rate"], [[4, 0.1], [5, None]])
        self.assertNotIn("block_goal_rate", strict["curves"])
        masked = self.snapshot("strict_success_rate", "active")["runs"][1]
        self.assertEqual(masked["series"][-1], [5, None])
        raw = self.snapshot("strict_success_rate")["runs"][1]
        self.assertEqual(raw["series"][-1], [5, 0])
        self.assertEqual(raw["latest"]["strict_success_rate"], 0)

    def test_scoped_http_state_and_summary_are_read_only(self):
        records = [dict(iteration=i, reward=i / 100, wm_loss=i % 3) for i in range(500)]
        self.ingest(self.run_data("current", records), self.run_data("archived", status="finished"))
        app = handler(self.snapshot, lambda rid, step: feedback_at([self.src], rid, step))
        with (
            patch.object(self.src, "poll") as poll,
            ThreadingHTTPServer(("127.0.0.1", 0), app) as web,
        ):
            threading.Thread(target=web.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection(*web.server_address, timeout=5)
            try:
                for path in ["/api/state?scope=other", "/api/state?scope=active&scope=history"]:
                    conn.request("GET", path)
                    response = conn.getresponse()
                    self.assertEqual(response.status, 400)
                    response.read()
                conn.request(
                    "GET", "/api/state?scope=active&metric=wm_loss", headers={"Accept-Encoding": "gzip"}
                )
                response = conn.getresponse()
                self.assertEqual(response.getheader("Content-Encoding"), "gzip")
                result = json.loads(gzip.decompress(response.read()))
                self.assertEqual(result["metric"], "wm_loss")
                self.assertEqual([r["name"] for r in result["runs"]], ["current"])
                active_id = result["runs"][0]["id"]
                for step, status in [("44", 200), ("500", 404), ("-1", 400), ("44&step=45", 400)]:
                    conn.request("GET", f"/api/feedback?id={active_id}&step={step}")
                    response = conn.getresponse()
                    self.assertEqual(response.status, status)
                    body = response.read()
                    if status == 200:
                        selected = json.loads(body)
                        self.assertEqual(selected["iteration"], 44)
                        self.assertEqual(selected["latest"], records[44])
                        self.assertTrue(selected["feedback"])
                conn.request("GET", "/api/state?scope=catalog")
                catalog = json.loads(conn.getresponse().read())
                self.assertEqual([r["name"] for r in catalog["runs"]], ["archived"])
                rid = catalog["runs"][0]["id"]
                conn.request("GET", f"/api/state?scope=active&include={rid}&include={'0' * 20}")
                compared = json.loads(conn.getresponse().read())
                self.assertEqual([r["name"] for r in compared["runs"]], ["current", "archived"])
                for query in (
                    f"scope=history&include={rid}",
                    "scope=active&include=bad",
                    "scope=active" + "".join(f"&include={i:020x}" for i in range(21)),
                ):
                    conn.request("GET", "/api/state?" + query)
                    response = conn.getresponse()
                    self.assertEqual(response.status, 400)
                    response.read()
                conn.request("GET", "/summary.txt?scope=history")
                report = conn.getresponse().read().decode()
                self.assertIn("archived", report)
                self.assertNotIn("current", report)
                poll.assert_not_called()
            finally:
                conn.close()
                web.shutdown()


if __name__ == "__main__":
    unittest.main()
