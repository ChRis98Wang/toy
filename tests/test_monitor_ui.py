"""Optional browser regression tests. Set TOY_TEST_CHROMIUM to a Chromium executable."""

import csv
import io
import os
import re
import threading
import unittest
from http.server import ThreadingHTTPServer

from toy_monitor.__main__ import handler, options
from toy_monitor.demo import examples
from toy_monitor.service import Source, export_all, feedback_at, view


@unittest.skipUnless(
    os.environ.get("TOY_TEST_CHROMIUM"), "optional Playwright browser test"
)
class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright

        args, _ = options(["--demo"])
        sources = examples(args)

        def snapshot(metric, scope="", include=()):
            return view(sources, args, metric, True, scope, include)

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            handler(snapshot, lambda rid, step: feedback_at(sources, rid, step),
                    get_export=lambda: export_all(sources, args)),
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        cls.url = "http://127.0.0.1:%s/" % server.server_port
        p = sync_playwright().start()
        cls.addClassCleanup(p.stop)
        cls.browser = p.chromium.launch(
            executable_path=os.environ["TOY_TEST_CHROMIUM"], args=["--disable-gpu"]
        )
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.errors = []
        p = self.page = self.browser.new_page(viewport=dict(width=1440, height=920))
        self.addCleanup(p.close)
        p.set_default_timeout(4500)
        p.on("pageerror", lambda e: self.errors.append(str(e)))
        p.goto(self.url)
        p.wait_for_selector("#charts .trace")

    def tearDown(self):
        self.assertFalse(self.errors)

    def test_pace_levels_and_export(self):
        p = self.page
        card = p.locator("#deck .job").filter(has_text="Waypoint Cat")
        card.locator(".only").click()
        self.assertIn("0.50 / 0.50", card.inner_text())
        self.assertIn("沿航向实速", p.inner_text("#spot .paceBox"))
        self.assertEqual(p.locator("#spot .paceLevels .now").count(), 1)
        for key in ("teacher_speed", "pace_mps", "route_along_mps"):
            self.assertTrue(p.locator(f'#charts [data-key="{key}"] .trace').count())
        p.locator('[data-trend="route_along_mps"]').click()
        card.locator(".oneReport").click()
        report = p.input_value("#feedbackText")
        self.assertIn("速度课程", report)
        self.assertIn("平均指令", report)

    def test_selection_scope_and_comparison(self):
        p = self.page
        self.assertEqual(p.locator("#deck .only").count(), 5)
        self.assertNotIn("早期基线", p.inner_text("body"))
        self.assertEqual(p.locator("#deck :checked").count(), 1)
        self.assertGreaterEqual(p.locator("#charts .chart").count(), 6)
        reward = p.locator('#charts [data-key="reward"]')
        self.assertEqual(reward.locator(".trace").count(), 1)
        p.locator("#deck input").nth(2).check()
        self.assertEqual(reward.locator(".plot").count(), 2)
        for key in ("strict_success_rate", "block_goal_rate", "block_clean_goal_rate"):
            self.assertEqual(p.locator(f'#charts [data-key="{key}"] .trace').count(), 1)
        p.locator('[data-layout="overlay"]').click()
        self.assertEqual(reward.locator(".plot").count(), 1)
        self.assertEqual(reward.locator(".trace").count(), 2)
        reward.locator("[data-zoom]").click()
        self.assertEqual(p.locator("#zoom .trace").count(), 2)
        p.keyboard.press("Escape")
        p.locator('[data-scope="history"]').click()
        p.wait_for_selector("#deck .only")
        self.assertEqual(p.locator("#deck .job").count(), 2)
        self.assertIn("早期基线", p.inner_text("#deck"))
        p.locator('[data-scope="active"]').click()
        p.wait_for_selector("#deck .only")
        self.assertEqual(p.locator("#deck :checked").count(), 2)
        p.reload()
        p.wait_for_selector("#charts .trace")
        self.assertEqual(p.locator("#deck :checked").count(), 2)
        p.locator("#deck .only").last.click()
        self.assertEqual(p.locator("#deck :checked").count(), 1)
        self.assertIn("Cat · Wheel WM", p.inner_text("#hero"))
        self.assertEqual(reward.locator(".trace").count(), 1)
        p.locator("#clear").click()
        self.assertEqual(p.locator("#charts .trace").count(), 0)
        p.locator("#compareAll").click()
        self.assertEqual(reward.locator(".trace").count(), 5)

    def test_layout_filter_and_metric(self):
        p = self.page
        p.locator("#filterBtn").click()
        p.select_option("#machine", "训练机 B")
        self.assertEqual(p.locator("#deck .job").count(), 1)
        self.assertIn("Trot · Strict", p.inner_text("#hero"))
        p.locator("#reset").click()
        p.select_option("#metric", "actor_ms")
        p.wait_for_selector('#charts [data-key="actor_ms"] .trace')
        self.assertEqual(
            p.locator("#charts .chart").first.get_attribute("data-key"), "actor_ms"
        )
        p.select_option("#range", "50")
        p.locator('[data-panel="verify"]').click()
        self.assertEqual(p.locator(".proof").count(), 5)
        p.locator("#dismiss").click()
        p.locator("#deck input").nth(1).check()
        for width in (1920, 1366, 1100, 900, 768, 650, 390, 320):
            p.set_viewport_size(dict(width=width, height=890))
            p.evaluate(
                "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
            )
            self.assertEqual(p.evaluate("document.documentElement.scrollWidth"), width)

    def _download_csv(self):
        with self.page.expect_download() as capture:
            self.page.click("#saveCsv")
        raw = capture.value.path().read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        self.assertTrue(raw.endswith(b"\r\n"))
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

    def test_all_export_ignores_filters_and_selection_and_keeps_the_view(self):
        from playwright.sync_api import expect

        p = self.page
        p.fill("#search", "none-visible")
        self.assertTrue(p.is_disabled("#exportBatch"))
        p.click("#exportAll")
        expect(p.locator("#scoreboard h3")).to_have_count(7)
        self.assertIn("在训 5 · 历史 2", p.inner_text("#exportNotice"))
        self.assertIn("Trot · 早期基线", p.input_value("#feedbackText"))
        rows = self._download_csv()
        self.assertEqual(len(rows), 7)
        self.assertEqual(len({row["任务"] for row in rows}), 7)
        self.assertTrue({"Waypoint Cat", "Trot · 早期基线"}.issubset({r["任务"] for r in rows}))
        p.keyboard.press("Escape")
        self.assertEqual(p.input_value("#search"), "none-visible")
        self.assertTrue(p.is_disabled("#exportBatch"))
        p.fill("#search", "Waypoint")
        p.click("#exportBatch")
        self.assertTrue(p.is_hidden("#exportNotice"))
        self.assertEqual(len(self._download_csv()), 2)

    def test_all_export_discloses_cache_and_recovers_from_error(self):
        from playwright.sync_api import expect

        p = self.page
        p.route("**/api/export-all", lambda route: route.fulfill(status=503))
        p.click("#exportAll")
        expect(p.locator("#exportNotice")).to_contain_text("HTTP 503")
        self.assertTrue(p.is_disabled("#saveCsv"))
        self.assertTrue(p.is_disabled("#saveReport"))
        p.keyboard.press("Escape")
        p.unroute("**/api/export-all")
        args, _ = options(["--demo"])
        state = export_all(examples(args), args)
        state["hosts"][0].update(online=False, warnings=["缓存不完整"])
        state["runs"].append(state["runs"][0])
        p.route("**/api/export-all", lambda route: route.fulfill(json=state))
        p.set_viewport_size(dict(width=390, height=844))
        p.click("#exportAll")
        expect(p.locator("#exportNotice")).to_contain_text("缓存不完整")
        self.assertIn("来源离线", p.input_value("#feedbackText"))
        rows = self._download_csv()
        self.assertEqual(len(rows), 7)
        self.assertIn("缓存不完整", rows[0]["采集提示"])
        self.assertTrue(p.evaluate("document.body.scrollWidth <= innerWidth"))

    def test_filtered_batch_and_csv_safety(self):
        p = self.page
        p.fill("#search", "Waypoint")
        p.click("#clear")
        self.assertTrue(p.is_disabled("#exportFeedback"))
        p.click("#exportBatch")
        self.assertEqual(p.locator("#scoreboard h3").count(), 2)
        self.assertNotIn("Trot · Risk", p.input_value("#feedbackText"))
        batch = self._download_csv()
        self.assertEqual({r["任务"] for r in batch}, {"Waypoint Trot", "Waypoint Cat"})
        self.assertTrue(all(r["数据来源"] == "模拟" for r in batch))
        self.assertEqual({r["日志轮次"] for r in batch}, {"2260", "2108"})
        p.keyboard.press("Escape")
        self.assertEqual(p.locator("#deck :checked").count(), 0)
        p.fill("#search", "nothing-matches-this")
        self.assertTrue(p.is_disabled("#exportBatch"))
        # Exercise CSV quoting and formula protection at the browser boundary.
        args, _ = options(["--demo"])
        state = view(examples(args), args, scope="active")
        state["runs"][0]["result_row"].update({"任务": ' =1+1,"test"', "末轮奖励": -.2})
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.reload()
        p.click("#exportBatch")
        rows = self._download_csv()
        self.assertEqual(rows[0]["任务"], "'" + ' =1+1,"test"')
        self.assertEqual(rows[0]["末轮奖励"], "-0.2")

    def test_active_history_and_selected_export(self):
        p = self.page
        p.locator("#addHistory").click()
        p.locator("#historyChoices label").filter(has_text="早期基线").locator(
            "input"
        ).check()
        p.locator("#applyHistory").click()
        p.wait_for_selector("#hero .pick")
        self.assertEqual(p.locator("#deck .job").count(), 6)
        self.assertEqual(p.inner_text("#activeCount"), "5")
        self.assertIn("历史 · Trot · 早期基线", p.inner_text("#hero"))
        reward = p.locator('#charts [data-key="reward"]')
        self.assertEqual(reward.locator(".trace").count(), 2)
        p.locator("#exportFeedback").click()
        text = p.input_value("#feedbackText")
        self.assertIn("模拟数据", text)
        self.assertIn("Trot · Risk", text)
        self.assertIn("Trot · 早期基线", text)
        self.assertNotIn("Waypoint Cat", text)
        self.assertEqual(p.locator("#scoreboard h3").count(), 2)
        self.assertEqual({r["任务"] for r in self._download_csv()}, {"Trot · Risk", "Trot · 早期基线"})
        with p.expect_download() as capture:
            p.locator("#saveReport").click()
        self.assertEqual(capture.value.path().read_text(encoding="utf-8-sig"), text)
        p.select_option("#reportRun", index=2)
        self.assertNotIn("Trot · Risk", p.input_value("#feedbackText"))
        p.keyboard.press("Escape")
        p.locator(".pick").last.locator("[data-drop]").click()
        self.assertNotIn("早期基线", p.inner_text("#deck"))
        self.assertEqual(reward.locator(".trace").count(), 1)

    def test_exact_iteration_view_export_and_validation(self):
        from playwright.sync_api import expect

        p = self.page
        p.locator("#deck .oneReport").nth(1).click()
        self.assertIn("Waypoint Trot", p.input_value("#feedbackText"))
        self.assertNotIn("Trot · Risk", p.input_value("#feedbackText"))
        p.keyboard.press("Escape")
        self.assertIn("Trot · Risk", p.inner_text("#hero"))
        p.locator('#charts [data-key="reward"] .plot').click()
        expect(p.locator("#feedbackText")).to_have_value(re.compile("选中曲线"))
        self.assertLess(int(p.input_value("#reportStep")), 2352)
        p.fill("#reportStep", "2300")
        expect(p.locator("#feedbackText")).to_have_value(re.compile("日志 #2300"))
        self.assertIn("3.8246", p.input_value("#feedbackText"))
        self.assertNotIn("2352", p.input_value("#feedbackText"))
        row, = self._download_csv()
        self.assertEqual(row["日志轮次"], "2300")
        self.assertFalse(row["保存轮次"] or row["实测 GPU"])
        p.click("#prevStep")
        expect(p.locator("#feedbackText")).to_have_value(re.compile("日志 #2299"))
        p.fill("#reportStep", "1")
        self.assertTrue(p.is_disabled("#saveReport"))
        self.assertTrue(p.is_disabled("#saveCsv"))
        self.assertTrue(p.is_disabled("#copyReport"))
        self.assertEqual(p.input_value("#feedbackText"), "")
        p.click("#lastStep")
        self.assertIn("日志 #2352", p.input_value("#feedbackText"))
        for width in (1366, 768, 390, 320):
            p.set_viewport_size(dict(width=width, height=720))
            self.assertTrue(
                p.evaluate(
                    "let d=document.getElementById('feedbackDialog');d.scrollWidth<=d.clientWidth && d.querySelector('.reportBody').scrollWidth<=d.querySelector('.reportBody').clientWidth"
                )
            )

    def test_overlay_last_alignment_uses_clicked_run_and_actual_step(self):
        p = self.page
        p.locator("#deck input").nth(1).check()
        p.locator('[data-layout="overlay"]').click()
        p.locator('#charts [data-zoom="reward"]').click()
        p.locator("#zoom .trace").last.locator("circle").last.click()
        self.assertEqual(p.input_value("#reportStep"), "2260")
        self.assertIn("Waypoint Trot", p.input_value("#feedbackText"))
        self.assertNotIn("Trot · Risk", p.input_value("#feedbackText"))
        p.keyboard.press("Escape")
        self.assertTrue(p.locator("#zoom").is_visible())

    def test_scratch_warmup_focus_and_csv(self):
        from playwright.sync_api import expect
        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="K", mixed_phase="warmup",
                   k_inputs="lead-space", k_scratch=True, learning_rate=.00003, student_phase="joint",
                   iteration=1, toys=48, teacher_fraction=.79, teacher_probability=.8,
                   mix_i_ppo_target=0., mix_i_greedy_target=.2, mix_i_ppo_fraction=0.,
                   mix_i_greedy_episodes=5, mix_i_greedy_goals=4)
        src.ingest(dict(time=100, gpus=[], runs=[dict(path="/runs/K", mtime=99, events=False, rows=[row])]))
        state = view([src], args, scope="active")
        p = self.page
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.reload()
        expect(p.locator("#studentFocus")).to_contain_text("Mix K-Lead-Space · 从零训练")
        self.assertIn("蒸馏预热", p.inner_text("#studentFocus"))
        self.assertIn("3.00e-5", p.inner_text("#studentFocus"))
        p.click("#exportBatch")
        record, = self._download_csv()
        self.assertEqual(record["训练阶段"], "蒸馏预热")
        self.assertEqual(record["K 初始化"], "从零训练")
        self.assertEqual(float(record["末轮实际学习率"]), .00003)

    def test_rl_review_window_from_batch_and_csv(self):
        from playwright.sync_api import expect
        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        row = dict(task="toys-distill", mixed_variant="K", k_inputs="concat", curriculum="mixed",
                   rl_finetune="student_ppo_v1", student_phase="ppo", motion_k="motion_v1",
                   ppo_reward=.01, ppo_samples=10, ppo_exact_kl_after=.008, critic="privileged-split",
                   action_risk="action_risk_v1", k_scratch=True,
                   mix_i_ppo_target=.6, toys=48, student_only=dict(episodes=10, goals=8, gentle_goals=1))
        rows = [dict(row, iteration=i) for i in range(1, 102)]
        rows[99].update(action_probe_steps=32, action_history_mae_rad=.001)
        src.ingest(dict(time=100, gpus=[], runs=[dict(path="/runs/K", mtime=99, events=False, rows=rows)]))
        state = view([src], args, scope="active")
        p = self.page
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.reload()
        expect(p.locator("#studentFocus")).to_contain_text("动作回放 #100")
        p.click("#exportBatch")
        full = p.input_value("#feedbackText")
        p.click("#windowReport")
        short = p.input_value("#feedbackText")
        for label in ("#2–101", "1000 局", "特权三头", "动作回放 #100", "每步净奖励"):
            self.assertIn(label, short)
        self.assertNotIn("学生蒸馏", short)
        self.assertNotEqual(full, short)
        p.click("#windowReport")
        self.assertEqual(full, p.input_value("#feedbackText"))
        record, = self._download_csv()
        self.assertEqual(int(record["动作回放轮次"]), 100)
        self.assertEqual(int(record["近100轮学生局"]), 1000)
        p.keyboard.press("Escape")
        p.fill("#search", "Action-Risk")
        p.click("#copyWindow")
        expect(p.locator("#windowReport")).to_have_attribute("aria-pressed", "true")
        self.assertIn("1000 局", p.input_value("#feedbackText"))
        expect(p.locator("#feedbackStatus")).to_have_text(re.compile("已复制|已选中"))

    def test_k_memory_lead_window_focus_and_export(self):
        from playwright.sync_api import expect
        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="K", k_inputs="memory",
                   student_phase="joint", lead80_threshold=.05, lead80_samples=100, lead80_positives=20,
                   lead80_tp=10, lead80_fp=2, lead80_bss=-.12, lead80_ap=.25,
                   lead80_rl_samples=25, lead80_rl_positives=8, lead80_rl_tp=6, lead80_rl_fp=1,
                   lead80_rr_samples=25, lead80_rr_positives=0, lead80_rr_tp=0, lead80_rr_fp=1,
                   warn80_120_onsets=10, warn80_120_detected=7)
        src.ingest(dict(time=100, gpus=[], runs=[dict(path="/runs/K", mtime=99, events=False,
                                                       rows=[dict(row, iteration=i) for i in (1, 2)])]))
        state = view([src], args, scope="active")
        p = self.page
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.reload()
        expect(p.locator("#studentFocus")).to_contain_text("Mix K-Memory")
        focus = p.inner_text("#studentFocus")
        for label in ("[80,120) ms 首次重碰 · 召回率", "分箱近似 AP", "50%", "2.5%", "+80 ms 单点", "70%"):
            self.assertIn(label, focus)
        self.assertTrue(p.is_visible('#charts [data-key="lead80_precision"]'))
        self.assertIn("RL · [80,120) ms 重碰召回率", p.inner_text("#measurements"))
        self.assertNotIn("RR · [80,120) ms 重碰召回率", p.inner_text("#measurements"))
        p.click("#exportBatch")
        record, = self._download_csv()
        self.assertEqual(float(record["末轮确定性[80,120)ms BSS"]), -.12)
        self.assertEqual(float(record["末轮确定性[80,120)ms精确率(%)"]), 83.333333)
        self.assertEqual(float(record["末轮确定性[80,120)msRL召回率(%)"]), 75)
        self.assertEqual(record["末轮确定性[80,120)msRR召回率(%)"], "")

    def test_adaptive_distill_focus_and_export(self):
        from playwright.sync_api import expect
        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="C", mixed_phase="middle",
                   adaptive_distill="adaptive_v1", student_phase="distill", iteration=1, toys=48,
                   teacher_fraction=.3, teacher_probability=.3, student_only=dict(episodes=6, goals=5),
                   mix_g_stage=2, mix_g_next_stage=2, mix_g_decision="hold", mix_g_streak=0,
                   mix_g_gentle_gap=.4, mix_g_student_episodes=300, mix_g_teacher_episodes=100,
                   fk_touchdown_count=10, fk_touchdown_xy_error_cm=2.3, future_contact_pred=.06)
        src.ingest(dict(time=100, gpus=[], runs=[dict(path="/runs/Adaptive", mtime=99, events=False,
                                                      rows=[row, dict(row, iteration=2)])]))
        state = view([src], args, scope="active")
        p = self.page
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.reload()
        expect(p.locator("#studentFocus")).to_contain_text("自适应混合 · Mix C")
        self.assertIn("阶段 2/4", p.inner_text("#studentFocus"))
        self.assertIn("40 个百分点", p.inner_text("#studentFocus"))
        self.assertIn("整窗未达标", p.inner_text("#spot"))
        self.assertTrue(p.is_visible('#charts [data-key="fk_touchdown_xy_error_cm"]'))
        p.locator("#deck .oneReport").click()
        report = p.input_value("#feedbackText")
        self.assertIn("自适应混合按配对布局表现调整接管", report)
        self.assertNotIn("混合难度按进度抽样", report)
        self.assertIn("触地 XY 误差 cm 2.3", report)

    def test_v2_distill_per_count_focus_and_export(self):
        from playwright.sync_api import expect
        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="D",
                   adaptive_distill="adaptive_v2", student_phase="distill", iteration=1, toys=48,
                   teacher_fraction=.1, teacher_probability=.1, student_only=dict(episodes=6, goals=5),
                   mix_g_stage=3, mix_g_next_stage=4, mix_g_decision="promote", mix_g_streak=0,
                   mix_v2_global_stage=2, mix_v2_stage_48=4, mix_v2_verified=1, mix_v2_graduated=4,
                   mix_v2_full_exam=True, mix_v2_dr_verified=True, mix_v2_ppo_ready=False,
                   mix_v2_landing_count=301, mix_v2_landing_error_cm=5.4, mix_v2_landing_pass=False,
                   candidate_count=50, candidate_top1_safe_rate=.76, foot_query_coverage=.875,
                   start_mode="standard", landing_observed_count=10, landing_observed_error_cm=1.5)
        src.ingest(dict(time=100, gpus=[], runs=[dict(path="/runs/Adaptive", mtime=99, events=False,
                                                      rows=[row, dict(row, iteration=2)])]))
        state = view([src], args, scope="active")
        p = self.page
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.reload()
        expect(p.locator("#studentFocus")).to_contain_text("分档自适应 V2")
        for label in ("本档阶段 3/4", "标准起步", "满 DR 考核", "九档最低阶段", "自主满 DR 复核通过档数",
                      "分足历史证据覆盖率", "87.5%", "自主承重触地对计划"):
            self.assertIn(label, p.inner_text("#studentFocus"))
        self.assertIn("同档连过两个布局", p.inner_text("#spot"))
        self.assertIn("本图累计自主承重触地次数", p.inner_text("#studentFocus"))
        self.assertNotIn("本图触地项通过", p.inner_text("#studentFocus"))
        self.assertTrue(p.is_visible('#charts [data-key="mix_v2_landing_error_cm"]'))
        self.assertTrue(p.is_visible('#charts [data-key="candidate_top1_safe_rate"]'))
        p.locator("#deck .oneReport").click()
        report = p.input_value("#feedbackText")
        self.assertIn("V2 按玩具档逐图考核", report)
        self.assertIn("首选候选安全率 76.00%", report)
        self.assertNotIn("通过一窗", report)

    def test_mixed_future_forecast_and_export(self):
        from playwright.sync_api import expect

        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        row = dict(task="toys-distill", curriculum="mixed", mixed_variant="F", mixed_phase="middle",
                   iteration=1, toys=64, teacher_fraction=0., student_only=dict(episodes=6, goals=5),
                   future_risk_samples=80, future_contact_rate=.035, future_contact_pred=.03,
                   future_hard_pred=.005, future_contact_pred_FL=.01, future_hard_rate_RR=0)
        src.ingest(dict(time=100, gpus=[], runs=[dict(path="/runs/Risk", mtime=99, events=False,
                                                       rows=[row, dict(row, iteration=2)])]))
        state = view([src], args, scope="active")
        p = self.page
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.reload()
        expect(p.locator("#studentFocus")).to_contain_text("Mix F")
        self.assertIn("120 ms 接触预测率", p.inner_text("#studentFocus"))
        self.assertIn("0.5%", p.inner_text("#studentFocus"))
        self.assertIn("FL · 120 ms 接触概率", p.inner_text("#measurements"))
        self.assertNotIn("FR · 120 ms 接触概率", p.inner_text("#measurements"))
        self.assertTrue(p.is_visible('#charts [data-key="future_contact_pred"]'))
        p.locator("#deck .oneReport").click()
        report = p.input_value("#feedbackText")
        self.assertIn("混合难度按进度抽样", report)
        self.assertIn("FL 预测 1.00%", report)
        self.assertNotIn("蒸馏升档", report)
        self.assertNotIn("--toys", report)

    def test_student_only_rates_and_mixed_export(self):
        from playwright.sync_api import expect

        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        course = {
            "toys": 4,
            "teacher_toys": 80,
            "course_max_toys": 80,
            "course_goal_min": 0.8,
            "course_gentle_min": 0.65,
            "course_decision": "collect",
            "course_window": 2048,
            "course_required_streak": 2,
            "course_streak": 0,
            "window_faults": 0,
            "joint_loss": 0.02,
            "student_updates": 1,
        }
        warm = dict(
            **course,
            iteration=1,
            teacher_fraction=1,
            teacher_probability=1,
            joint_mae_rad=0.16,
            window_episodes=0,
            window_goal_rate=None,
            window_gentle_rate=None,
            student_only={"episodes": 0, "goals": 0, "gentle_goals": 0},
        )
        learn = dict(
            **course,
            iteration=2,
            teacher_fraction=0.21,
            teacher_probability=0.2,
            dr_physics_full_share=0.75,
            dr_vision_ramp=0.6,
            joint_mae_rad=0.04,
            window_episodes=20,
            window_goal_rate=0.9,
            window_gentle_rate=0.6,
            student_only={
                "episodes": 20,
                "goals": 18,
                "gentle_goals": 12,
                "clean_goals": 8,
                "goal_rate": 0.9,
                "gentle_goal_rate": 0.6,
                "clean_goal_rate": 0.4,
                "falls": 0,
                "outside": 1,
                "faults": 0,
                "timeouts": 1,
            },
        )
        fixed = {
            "curriculum": "fixed",
            "iteration": 2,
            "toys": 4,
            "teacher_fraction": 0,
            "student_only": learn["student_only"],
            "joint_mae_rad": 0.052,
        }
        src.ingest(
            {
                "time": 100,
                "gpus": [],
                "runs": [
                    {
                        "path": "/runs/Student",
                        "mtime": 99,
                        "events": False,
                        "rows": [warm, learn],
                    },
                    {
                        "path": "/runs/Warm",
                        "mtime": 99,
                        "events": False,
                        "rows": [warm],
                    },
                    {
                        "path": "/runs/Fixed",
                        "mtime": 99,
                        "events": False,
                        "rows": [fixed],
                    },
                ],
            }
        )
        state = view([src, examples(args)[1]], args, scope="active")
        job = next(r for r in state["runs"] if r["name"] == "Student")
        previous = feedback_at([src], job["id"], 1)
        p = self.page
        p.route("**/api/state?*", lambda route: route.fulfill(json=state))
        p.route("**/api/feedback?*", lambda route: route.fulfill(json=previous))
        p.reload()
        card = p.locator(".job").filter(has_text="Student")
        expect(card).to_contain_text("90%")
        expect(card).to_contain_text("轻碰 60%")
        expect(
            p.locator(".job").filter(has_text="Warm").locator(".score b")
        ).to_have_text("—")
        card.locator(".only").click()
        expect(card).to_contain_text("4 个玩具")
        for label, count in (
            ("学生当前玩具数", "4"),
            ("教师存档玩具数", "80"),
            ("学生课程上限", "80"),
        ):
            expect(
                p.locator("#detail dl div").filter(has_text=label).locator("dd")
            ).to_have_text(count)
        self.assertIn("90% / 80%", p.inner_text("#spot"))
        self.assertIn("60% / 65%", p.inner_text("#spot"))
        self.assertIn("学生 4 / 80 玩具", p.inner_text("#studentFocus"))
        self.assertIn("教师存档 80 玩具", p.inner_text("#studentFocus"))
        self.assertIn("物理全强度 75%", p.inner_text("#studentFocus"))
        self.assertIn("教师实控占比", p.inner_text("#measurements"))
        p.locator("#detail summary").click()
        self.assertIn("物理全强度占比", p.inner_text("#detail"))
        self.assertIn("75%", p.inner_text("#detail"))
        self.assertIn("新重置回合视觉强度上限", p.inner_text("#detail"))
        self.assertNotIn("WM", p.inner_text("#detail"))
        self.assertNotIn("65%", p.inner_text("#trend"))
        self.assertFalse(p.is_visible('[data-trend="reward"]'))
        self.assertTrue(p.is_visible('#charts [data-key="joint_mae_rad"]'))
        p.click('[data-trend="block_gentle_goal_rate"]')
        p.locator("#trend .trace circle").last.click()
        self.assertIn(job["feedback"], p.input_value("#feedbackText"))
        self.assertNotIn("奖励", p.input_value("#feedbackText"))
        self.assertIn("学生本窗轻碰达标率", p.inner_text("#scoreboard"))
        p.click("#prevStep")
        expect(p.locator("#feedbackText")).to_have_value(
            re.compile(re.escape(previous["feedback"]))
        )
        self.assertNotIn("学生本窗到达率", p.inner_text("#scoreboard"))
        p.keyboard.press("Escape")
        p.locator(".job").filter(has_text="Strict").locator("input").check()
        p.click('[data-trend="reach_rate"]')
        self.assertEqual(p.locator("#trend .trace").count(), 2)
        p.click("#exportFeedback")
        self.assertIn("Strict", p.input_value("#feedbackText"))
        self.assertIn(job["feedback"], p.input_value("#feedbackText"))
        p.keyboard.press("Escape")
        p.locator(".job").filter(has_text="Fixed").locator(".only").click()
        self.assertIn("固定难度", p.inner_text("#spot"))
        self.assertIn("学生本轮到达率", p.inner_text("#deck"))
        self.assertTrue(p.is_visible('#charts [data-key="student_goal_rate"]'))
        self.assertFalse(p.is_visible('#charts [data-key="window_goal_rate"]'))
        p.locator(".job").filter(has_text="Warm").locator(".only").click()
        self.assertIn("暂未完成学生自主回合", p.inner_text("#studentFocus"))
        self.assertEqual(p.locator("#studentFocus dd").first.inner_text(), "—")
        p.locator(".job").filter(has_text="Strict").locator(".only").click()
        self.assertFalse(p.is_visible("#studentFocus"))

    def test_stopped_students_and_sparse_rollouts(self):
        from urllib.parse import parse_qs, urlsplit

        from playwright.sync_api import expect

        args, _ = options(["--demo"])
        src = Source({"name": "4004", "root": "/runs"}, args)
        fixed = dict(
            curriculum="fixed", teacher_toys=80, toys=4, teacher_fraction=0.2,
            joint_mae_rad=0.04, copy_mae_rad=0.05,
            teacher_only=dict(episodes=80, goals=80, gentle_goals=80),
        )
        rows = [
            dict(**fixed, iteration=15047, student_only=dict(
                episodes=20, goals=10, gentle_goals=8, clean_goals=3, timeouts=6,
            )),
            dict(**fixed, iteration=15048, student_only=dict(episodes=0)),
        ]
        src.ingest(dict(time=9000, gpus=[], runs=[
            dict(path="/runs/Stopped Student", mtime=10, events=False, rows=rows),
            dict(path="/runs/Old TGI", mtime=20, events=False,
                 rows=[dict(iteration=1000, reward=2.)]),
        ]))
        states = {
            key: view([src], args, scope=key)
            for key in ("active", "student")
        }

        def reply(route):
            key = parse_qs(urlsplit(route.request.url).query)["scope"][0]
            route.fulfill(json=states[key])

        p = self.page
        p.route("**/api/state?*", reply)
        p.reload()
        expect(p.locator("#studentCount")).to_have_text("1")
        self.assertEqual(p.locator(".job").count(), 0)
        p.click("#empty button")
        expect(p.locator("#deck .only")).to_have_count(1)
        self.assertNotIn("Old TGI", p.inner_text("#deck"))
        self.assertIn("学生同档到达率", p.inner_text("#deck"))
        self.assertIn("50%", p.inner_text("#deck"))
        self.assertIn("Stopped Student", p.inner_text("#notes"))
        panel = p.locator("#studentFocus")
        expect(panel).to_contain_text("20 个自主回合")
        self.assertEqual(
            [v.split()[0] for v in panel.locator("dd").all_inner_texts()],
            ["50%", "40%", "15%", "30%", "20%", "0.04", "0.05", "20%"],
        )
        self.assertIn("同档近 100 轮", p.inner_text("#trendNote"))
        self.assertEqual(p.get_attribute("#download", "href"), "/summary.txt?scope=student")
        p.click('[data-trend="rolling_timeout_rate"]')
        p.locator("#trend .trace circle").last.click()
        self.assertIn("学生同档滚动超时率", p.input_value("#feedbackText"))
        self.assertIn("30%", p.input_value("#feedbackText"))
        self.assertNotIn("Old TGI", p.input_value("#feedbackText"))
        p.keyboard.press("Escape")
        for width in (1366, 768, 390, 320):
            p.set_viewport_size(dict(width=width, height=890))
            p.evaluate(
                "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"
            )
            self.assertEqual(p.evaluate("document.documentElement.scrollWidth"), width)
        p.click('[data-scope="active"]')
        expect(panel).to_be_hidden()

    def test_overview_and_copy_visible_brief(self):
        p = self.page
        p.evaluate("""Object.defineProperty(navigator, 'clipboard', {
          value: {writeText: async t => window.copied = t}, configurable:true})""")
        self.assertEqual(p.locator("#trend .trace").count(), 5)
        self.assertIn("严格需", p.inner_text("#spot"))
        self.assertIn("0.048%", p.inner_text("#measurements"))
        p.click('[data-trend="block_gentle_goal_rate"]')
        self.assertEqual(p.locator("#trend .trace").count(), 2)
        p.locator("#deck .only").nth(2).click()
        self.assertEqual(p.locator("#trend .trace").count(), 1)
        self.assertIn("碰后到达", p.inner_text("#spot"))
        self.assertIn("轻碰距18%", p.inner_text("#spot"))
        p.locator("#trend .trace circle").last.click()
        self.assertIn("Waypoint Cat", p.input_value("#feedbackText"))
        p.keyboard.press("Escape")
        p.click('[data-view="list"]')
        self.assertTrue(p.is_visible("#runs"))
        p.click('[data-view="cards"]')
        self.assertTrue(p.is_visible("#deck"))
        p.fill("#search", "Waypoint Cat")
        p.click("#copyBrief")
        report = p.evaluate("window.copied")
        for item in (
            "Waypoint Cat",
            "最近结算",
            "仅次数超限",
            "FPM误差",
            "步态一致",
            "单步接触",
            "模拟数据",
        ):
            self.assertIn(item, report)
        self.assertNotIn("Trot", report)
        self.assertNotIn("/demo/", report)
