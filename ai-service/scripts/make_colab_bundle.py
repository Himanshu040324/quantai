
"""
Create a Colab bundle for LSTM and XGBoost training.

Run from ai-service/:
    python -m scripts.make_colab_bundle
"""
import zipfile
from pathlib import Path

OUT = Path("colab_bundle.zip")
DATA_FILES = ["dataset.csv", "scaler.json", "manifest.json"]
SCRIPT_FILES = [
    "scripts/train_lstm.py",
    "scripts/train_xgb.py",
]


def main() -> None:
    data_dir = Path("training_data")
    missing = [f for f in DATA_FILES if not (data_dir / f).exists()]
    missing += [f for f in SCRIPT_FILES if not Path(f).exists()]

    if missing:
        raise SystemExit(f"Missing required files: {missing}")

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("modules/__init__.py", "")
        zf.writestr("scripts/__init__.py", "")

        for script in SCRIPT_FILES:
            zf.write(script, script)

        for path in sorted(Path("modules/forecasting").rglob("*")):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix != ".pyc"
            ):
                zf.write(path, path.as_posix())

        for name in DATA_FILES:
            zf.write(data_dir / name, f"training_data/{name}")

    with zipfile.ZipFile(OUT) as zf:
        for name in zf.namelist():
            print(name)

    print(f"\nWrote {OUT.resolve()}")


if __name__ == "__main__":
    main()
