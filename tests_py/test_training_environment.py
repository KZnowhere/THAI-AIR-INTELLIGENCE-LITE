import ast

from training.build_unified_notebook import build
from training.environment import HERE, PYTHON, training_pins


def test_colab_and_actions_share_training_lock():
    book = build()
    assert len(book["cells"]) == 24
    cell = ast.parse("".join(book["cells"][1]["source"]))
    assignments = {s.targets[0].id: ast.literal_eval(s.value)
                   for s in cell.body if isinstance(s, ast.Assign)
                   and isinstance(s.targets[0], ast.Name)
                   and s.targets[0].id in {"_training_python", "_abi_versions"}}
    assert assignments["_training_python"] == PYTHON == (3, 13)
    assert assignments["_abi_versions"] == training_pins()
    assert training_pins()["numpy"] == "2.2.6"
    jobs = HERE.parent / ".github" / "workflows"
    for name in ("pm25-monthly-auto-retrain.yml", "ci.yml"):
        workflow = (jobs / name).read_text()
        assert "python-version-file: training/.python-version" in workflow
        assert "python -m training.environment" in workflow
