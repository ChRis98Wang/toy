"""Bundle only source assets, documentation and a Python zipapp entry point."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(target: Path):
    package = Path(__file__).resolve().parent
    target.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
        z.writestr("__main__.py", "from toy_monitor.__main__ import main\nraise SystemExit(main())\n")
        for name in (
            "__init__.py",
            "__main__.py",
            "app.css",
            "app.js",
            "demo.py",
            "feedback.py",
            "pace.py",
            "distill.py",
            "risk_review.py",
            "risk_pair.py",
            "gates.py",
            "episode_stats.py",
            "signals.py",
            "index.html",
            "insights.py",
            "probe.py",
            "service.py",
            "tb.py",
            "worker.py",
            "pack.py",
        ):
            z.write(package / name, "toy_monitor/" + name)
        for name in ("MONITOR.md", "MONITOR_AGENT.md", "monitor.example.json"):
            z.write(package.parent / name, name)
        for file in sorted((package.parent / "tests").glob("test_monitor*.py")):
            z.write(file, "tests/" + file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    pack(parser.parse_args().target)
