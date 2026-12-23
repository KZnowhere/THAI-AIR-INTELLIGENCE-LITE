"""Deterministic source fingerprint, independent of checkout and installation path."""

from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("api/ml/portable_trees.py",) + tuple(
    "training/" + name + ".py"
    for name in """
balanced_activation_policy_v1 deployment_policy dual_model_config pm25_classes
train_dual_models train_pooled_models v5_7_5_activation_contract supabase_large_artifact_upload
unified_classification unified_config unified_data unified_evaluation unified_lightgbm
unified_regression unified_release unified_report unified_runtime unified_selection
unified_source unified_pipeline unified_promotion unified_verify
""".split()
)


def source_digest(root=ROOT):
    digest = sha256()
    for name in FILES:
        digest.update(
            name.encode() + b"\0" + sha256((root / name).read_bytes()).digest()
        )
    return digest.hexdigest()
