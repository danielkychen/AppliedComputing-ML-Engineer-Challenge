"""A model exported from one catalog arrives in a live Postgres catalog."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func
from sqlalchemy.exc import DBAPIError
from sqlmodel import Session, select, text

from models.db.repositories.models import get_model_by_id, get_model_by_name_alias
from models.db.repositories.training_runs import get_training_run
from models.db.session import create_db_engine
from models.db.settings import DatabaseSettings
from models.db.tables import Evaluation, ModelRecord, Prediction
from models.db.transfer import ModelTransfer, export_model, import_model
from tests.models.transfer_support import (
    MODEL_NAME,
    add_dataset,
    add_model,
    add_prediction,
    sqlite_catalog,
)


def test_new_version_joins_a_catalog_with_predictions(
    postgres_db: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows, ids, JSON and time zones survive; the alias moves; predictions stay."""
    monkeypatch.setenv("DATASETS_ALLOW_ANY_ROOT", "true")
    production = create_db_engine(DatabaseSettings(enabled=True, url=postgres_db))
    with (
        Session(sqlite_catalog(tmp_path / "source.db")) as source,
        Session(production) as target,
    ):
        old = add_model(source, tmp_path / "src")
        dataset_id = add_dataset(target, tmp_path / "dst" / "toys")
        import_model(target, export_model(source, old.model_id))
        prediction_id = add_prediction(target, old.model_id)
        new = add_model(source, tmp_path / "src", version="2", source_run_id=old.run_id)

        # A failure on the last table leaves production as it was.
        target.exec(
            text("ALTER TABLE evaluations ADD CONSTRAINT one CHECK (false) NOT VALID")
        )
        target.commit()
        document = export_model(source, new.model_id).model_dump_json()
        transfer = ModelTransfer.model_validate_json(document)
        with pytest.raises(DBAPIError):
            import_model(target, transfer)
        assert target.get(ModelRecord, new.model_id) is None
        winner = get_model_by_name_alias(target, MODEL_NAME, "production_ready")
        assert winner.id == old.model_id
        target.exec(text("ALTER TABLE evaluations DROP CONSTRAINT one"))
        target.commit()

        result = import_model(target, transfer)

        assert result.reused["training_runs"] == 1
        winner = get_model_by_name_alias(target, MODEL_NAME, "production_ready")
        assert winner.id == new.model_id
        assert get_model_by_id(target, old.model_id).alias is None
        run = get_training_run(target, new.run_id)
        assert (run.train_dataset_id, run.source_run_id) == (dataset_id, old.run_id)
        assert target.get(Evaluation, new.evaluation_id).metrics_json == {"top1": 0.75}
        assert target.get(Prediction, prediction_id).model_id == old.model_id

        assert not import_model(target, transfer).inserted
        assert target.exec(select(func.count()).select_from(Prediction)).one() == 1
    production.dispose()
