from maternoai.config import ARTIFACTS_DIR, DATA_DIR, FEATURE_COLUMNS, PROJECT_ROOT, RANDOM_SEED, TARGET_COLUMN


def test_paths_exist():
    assert PROJECT_ROOT.exists()
    assert DATA_DIR.exists()
    assert ARTIFACTS_DIR.exists()


def test_seed_is_valid():
    assert isinstance(RANDOM_SEED, int)
    assert RANDOM_SEED == 42


def test_features_non_empty():
    assert len(FEATURE_COLUMNS) >= 20
    assert "area_residencia_rural" in FEATURE_COLUMNS
    assert "anemia_gestacional" in FEATURE_COLUMNS
    assert TARGET_COLUMN == "riesgo_compuesto"
