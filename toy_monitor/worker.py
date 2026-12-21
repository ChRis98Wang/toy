"""Read-only worker for the machine with the logs."""

from pathlib import Path

if __package__:
    from .episode_stats import attach_episode_counts
    from .probe import collect
    from .tb import read_events


def sample(settings):
    packet = collect(settings)
    for run in packet["runs"]:
        if not run["events"]:
            attach_episode_counts(run)
            continue
        path = run["path"]
        old = settings.get("event_cursors", {}).get(path)
        try:
            files = {
                p.name: [p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns]
                for p in Path(path).glob("events.out.tfevents.*")
                if not p.is_symlink() and p.is_file()
            }
            if old and files == old["files"] and not run["reset"]:
                continue
            growing = (
                old
                and not run["reset"]
                and files.keys() == old["files"].keys()
                and all(
                    v == old["files"][k] or (v[0] == old["files"][k][0] and v[1] > old["files"][k][1])
                    for k, v in files.items()
                )
            )
            since = old["last"] if growing else None
            rows = read_events(path, settings["tail"], since=since)
            # Poll the boundary step again: an event writer can flush tags separately.
            run.update(
                rows=rows,
                reset=not growing,
                event_cursor={"files": files, "last": rows[-1]["iteration"] if rows else since},
            )
        except ImportError:
            run["warning"] = "读取原生事件需要在采集端的 Python 环境安装 tensorboard。"
        except Exception as exc:
            run["warning"] = "事件读取失败 · " + str(exc)[:160]
    return packet
