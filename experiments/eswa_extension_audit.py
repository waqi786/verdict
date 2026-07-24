from pathlib import Path
import csv

def summary_path() -> Path:
    for base in Path(__file__).resolve().parents:
        candidate = base / "results" / "eswa_extension_summary.csv"
        if candidate.exists():
            return candidate
    raise FileNotFoundError("results/eswa_extension_summary.csv was not found")


def main() -> None:
    with summary_path().open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        print(f"{row['extension']}: {row['real_data_result']}")


if __name__ == "__main__":
    main()
