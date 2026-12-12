"""runs/index.csv: uma linha por run, atualizada ao iniciar e ao terminar."""

import csv
from pathlib import Path

COLUMNS = ["run_id", "algo", "tag", "status", "started_at", "duration_s",
           "final_success", "n_params"]


def index_path(root: str | Path) -> Path:
    return Path(root) / "index.csv"


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def upsert_run(root: str | Path, row: dict) -> None:
    path = index_path(root)
    rows = _read_rows(path)
    filtered = [r for r in rows if r.get("run_id") != row.get("run_id")]
    filtered.append({col: row.get(col, "") for col in COLUMNS})
    filtered.sort(key=lambda r: str(r.get("run_id", "")))
    _write_rows(path, filtered)


def list_runs(root: str | Path | None = None) -> int:
    path = index_path(Path(root) if root is not None else Path.cwd() / "runs")
    rows = _read_rows(path)
    if not rows:
        print("Nenhuma run registrada em runs/index.csv.")
        return 0
    print(f"{'run_id':<28} {'status':<12} {'sucesso':>8} {'params':>9}")
    for row in rows:
        print(f"{row.get('run_id', ''):<28} {row.get('status', ''):<12} "
              f"{row.get('final_success', ''):>8} {row.get('n_params', ''):>9}")
    return 0
