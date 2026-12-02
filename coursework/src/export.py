import json
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile

from .experiments import manifest
from .plots import figures


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def study_files(study):
    files = {f"{name}.csv": csv_bytes(frame) for name, frame in study.tables.items()}
    for name, figure in figures(study).items():
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=150)
        files[f"{name}.png"] = buffer.getvalue()
    return files


def manifest_bytes(config, sections):
    return (json.dumps(manifest(config, sections), ensure_ascii=False, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def save_files(output, files):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, contents in files.items():
        (output / name).write_bytes(contents)


def save_ui_study(output, study, files):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=f"{study.section}-", dir=root))
    save_files(run / study.section, files)
    save_files(run, {"experiment.json": manifest_bytes(study.config, [study.section])})
    return run


def zip_study(study, files):
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("experiment.json", manifest_bytes(study.config, [study.section]))
        for name, contents in files.items():
            archive.writestr(f"{study.section}/{name}", contents)
    return buffer.getvalue()
