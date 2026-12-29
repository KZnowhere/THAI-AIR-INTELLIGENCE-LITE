"""Build a self-contained Colab from this checkout. No notebook code is executed."""

import argparse
import ast
import base64
import json
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from training.environment import PYTHON, training_pins
from training.unified_config import DEFAULT_SETTINGS
from training.unified_source import FILES, ROOT, source_digest


def source_bundle():
    data = BytesIO()
    with ZipFile(data, "w") as out:
        for filename in (
            "api/__init__.py",
            "api/ml/__init__.py",
            "training/__init__.py",
            *FILES,
            # Presentation-only module is covered by bundle SHA, not training/release SHA.
            "training/academic_report_v4.py",
        ):
            payload = (
                b""
                if filename.endswith("__init__.py")
                else (ROOT / filename).read_bytes()
            )
            out.writestr(
                ZipInfo(filename), payload, compress_type=ZIP_DEFLATED, compresslevel=9
            )
    return data.getvalue()


def build(revision=None):
    if revision is not None and not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Supply the full source commit")
    source = source_digest()
    book = json.loads(
        (ROOT / "training/unified_colab.template.ipynb").read_text(encoding="utf-8")
    )
    if len(book["cells"]) != 24:
        raise ValueError("Unexpected notebook layout")
    payload = source_bundle()
    digest = sha256(payload).hexdigest()
    book["metadata"]["unified_training"] = dict(
        source_sha256=source, commit=revision, bundle_sha256=digest
    )
    abi = book["cells"][1]
    pins = training_pins()
    text = "".join(abi["source"]).replace("TRAINING_PYTHON_PLACEHOLDER", repr(PYTHON))
    abi["source"] = text.replace("TRAINING_PINS_PLACEHOLDER", repr(pins)).splitlines(True)
    book["metadata"]["unified_training"].update(python=".".join(map(str, PYTHON)), pins=pins)
    form = book["cells"][11]
    seen = set()
    for i, line in enumerate(form["source"]):
        if "#@param" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key in seen:
            raise ValueError("Duplicate form setting")
        seen.add(key)
        value = DEFAULT_SETTINGS[key]
        literal = json.dumps(value) if isinstance(value, str) else repr(value)
        form["source"][i] = f"{key} = {literal} #@param" + line.split("#@param", 1)[1]
    if seen != set(DEFAULT_SETTINGS):
        raise ValueError("Colab and CLI settings differ")
    cell = book["cells"][4]
    code = "".join(cell["source"])
    for name, value in [
        ("SOURCE_SHA", source),
        ("REVISION", revision or source),
        ("BUNDLE_SHA", digest),
        ("BASE64", base64.b64encode(payload).decode("ascii")),
    ]:
        code = code.replace(name + "_PLACEHOLDER", value)
    cell["source"] = code.splitlines(True)
    for c in book["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            if c.get("outputs") or c.get("execution_count") is not None:
                raise ValueError("Notebook template must not include execution state")
    return book


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    with args.destination.open("x", encoding="utf-8") as dst:
        json.dump(build(args.revision), dst, ensure_ascii=False, indent=1)

