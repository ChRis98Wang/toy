"""Keep every experiment page paired with its actual six-card treatment."""
from pathlib import Path

from tools.fade_technical_report import EXPERIMENTS, page
from tools.map_six_design import ARMS, FADE_SLOTS


def test_fade_book_and_individual_pages_are_current():
    root = Path(__file__).resolve().parents[1]
    assert len(EXPERIMENTS) == len(FADE_SLOTS) == len({x.gpu for x in EXPERIMENTS})
    book = (root / "Toy_Fade_Technical_Report.html").read_text()
    assert book == page(EXPERIMENTS)
    for exp in EXPERIMENTS:
        family, arm = FADE_SLOTS[exp.gpu]
        assert exp.name == f"{family}-{arm}"
        assert exp.fade == ARMS[arm].fade_distill
        assert exp.single == ARMS[arm].single_lock
        assert exp.anchored == (ARMS[arm].map_mode == "anchored")
        path = root / "docs" / "fade" / f"{exp.name}.html"
        assert path.read_text() == page([exp])
        assert f'--continuous "$OLD" "$OUT" 6000 {exp.gpu}</pre>' in path.read_text()
        assert book.count(f'<article id="gpu{exp.gpu}">') == 1


def test_each_experiment_has_five_visible_self_contained_diagrams():
    import re
    from xml.etree import ElementTree

    ids = set()
    for exp in EXPERIMENTS:
        html = page([exp])
        diagrams = re.findall(r"<svg .*?</svg>", html, flags=re.DOTALL)
        assert len(diagrams) == 5
        assert html.index("</svg>", html.rindex("<svg ")) < html.index("<details>")
        for code, markup in zip(("actor", "memory", "risk", "teacher", "train"), diagrams):
            uid = f"g{exp.gpu}-{code}"
            assert f'href="#{uid}"' in html and f'id="{uid}"' in html
            svg = ElementTree.fromstring(markup)
            assert exp.name in svg.find("{*}title").text
            local = {el.get("id") for el in svg.iter() if el.get("id")}
            assert ids.isdisjoint(local)
            ids.update(local)
            assert set(re.findall(r"url\(#([^)]+)\)", markup)) <= local
        actor, memory, risk, teacher, train = diagrams
        assert ("记忆直连关闭" in actor) == exp.single
        assert ("时序风险修正 Δr" in actor) == (not exp.single)
        assert ("计划修正 Δp" in actor) == (exp.family == "E")
        assert "Memory Bank" in memory and "SyncReader" in memory
        assert ("锚定缓存" in risk) == exp.anchored
        assert "FPM" in teacher and "关节参考" in teacher
        assert ("落地对照 A − S" in train) == exp.fade
        assert "实控 0%" in train and "联合 PPO" in train
