from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import settings
from ..core import _train_and_persist_model
from ..services.data import build_baselines, build_risk_tables, dump_json, load_transactions, stratified_time_split
from ..services.features import FeatureEngineer
from ..services.storage import FraudRepository
from ..services.feature_store import InMemoryFeatureStore
from ..services.model import LinearFraudModel, evaluate_model


def main() -> None:
    artifact_dir = settings.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_transactions(settings.dataset_path)
    train, val, test = stratified_time_split(dataset)
    risk_tables = build_risk_tables(train)
    baselines = build_baselines(train)
    dump_json(artifact_dir / "risk_tables.json", risk_tables)
    dump_json(artifact_dir / "baselines.json", baselines)
    feature_engineer = FeatureEngineer(risk_tables=risk_tables, baselines=baselines)
    model_path = artifact_dir / "fraud_model.pkl"
    metadata_path = artifact_dir / "fraud_metadata.json"
    model = _train_and_persist_model(train, val, test, feature_engineer, artifact_dir, model_path, metadata_path)
    print(json.dumps({"artifact_dir": str(artifact_dir), "threshold": model.threshold, "metadata": model.metadata}, indent=2))


if __name__ == "__main__":
    main()
