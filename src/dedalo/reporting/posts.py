"""Pacote de posts: comparação, fatos, configs, summaries e mídias."""

import shutil
from pathlib import Path

from dedalo.reporting.compare import (
    compare_payload,
    load_summaries,
    write_comparison,
)
from dedalo.reporting.facts import facts_markdown
from dedalo.reporting.summary import build_summary, write_summary

README = """Pacote para os posts

Envie ao Claude:
1. comparison.json
2. facts.md
3. summaries/*.json (summary_posts.json de cada run)
4. configs/*.yaml (config.yaml de cada run)

As mídias em media/ são opcionais para o texto, mas ajudam a conferir os
replays. Os números de facts.md citam os arquivos e chaves de origem.
"""


def posts_command(runs: list[str], out: str | None = None) -> int:
    root = Path.cwd() / "runs"
    summaries = load_summaries(runs, root)
    payload = compare_payload(summaries)
    out_dir = Path(out) if out else Path.cwd() / "posts" / "pacote"
    write_comparison(payload, out_dir, root)
    (out_dir / "facts.md").write_text(facts_markdown(payload, root),
                                      encoding="utf-8")
    configs_dir = out_dir / "configs"
    summaries_dir = out_dir / "summaries"
    media_dir = out_dir / "media"
    for directory in (configs_dir, summaries_dir, media_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for run in payload["runs"]:
        run_path = root / run["run_id"]
        config = run_path / "config.yaml"
        if config.is_file():
            shutil.copy2(config, configs_dir / f"{run['run_id']}.yaml")
        summary = run_path / "summary_posts.json"
        if not summary.is_file():
            write_summary(run_path, build_summary(run_path))
        if summary.is_file():
            shutil.copy2(summary, summaries_dir / f"{run['run_id']}.json")
        replays = run_path / "replays"
        if replays.is_dir():
            for media in replays.iterdir():
                if media.is_file():
                    shutil.copy2(media, media_dir / f"{run['run_id']}_{media.name}")
    side_by_side = out_dir / "side_by_side.gif"
    if side_by_side.is_file():
        shutil.copy2(side_by_side, media_dir / "side_by_side.gif")
    (out_dir / "README.txt").write_text(README, encoding="utf-8")
    print(f"Pacote gerado em {out_dir}")
    return 0
