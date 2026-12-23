"""Single training environment for Colab, CI and the monthly job."""
import json
import sys
from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement

HERE = Path(__file__).resolve().parent
PYTHON = tuple(map(int, (HERE / ".python-version").read_text().strip().split(".")))


def training_pins():
    pins = {}
    for line in (HERE / "requirements.txt").read_text().splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        requirement = Requirement(line)
        if requirement.marker and not requirement.marker.evaluate(
            {"python_version": ".".join(map(str, PYTHON))}
        ):
            continue
        name = requirement.name
        specs = list(requirement.specifier)
        if len(specs) != 1 or specs[0].operator != "==" or name in pins:
            raise ValueError(f"Expected one exact training pin per distribution: {name}")
        pins[name] = specs[0].version
    pins.pop("pytest", None)
    return pins


def verify():
    expected = training_pins()
    installed = {name: version(name) for name in expected}
    if sys.version_info[:2] != PYTHON or installed != expected:
        raise RuntimeError(f"Use Python {PYTHON} with training/requirements.txt")
    print(json.dumps({"python": sys.version.split()[0], "training": installed}, sort_keys=True))


if __name__ == "__main__":
    verify()
