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
        assert f'2400 {exp.gpu}</pre>' in path.read_text()
        assert book.count(f'<article id="gpu{exp.gpu}">') == 1
