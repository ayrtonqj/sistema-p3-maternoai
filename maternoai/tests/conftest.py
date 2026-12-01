"""
Test configuration and fixtures for MaternoAI test suite.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Asegurar que src está en el path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import FEATURE_COLUMNS, RANDOM_SEED


@pytest.fixture(scope="session")
def sample_features_df():
    np.random.seed(RANDOM_SEED)
    n = 100
    data = {col: np.random.uniform(0, 1, n) for col in FEATURE_COLUMNS}
    data["area_residencia_rural"] = np.random.choice([0, 1], n)
    data["quintil_riqueza"] = np.random.choice([1, 2, 3, 4, 5], n)
    data["anemia_gestacional"] = np.random.choice([0, 1, 2], n)
    data["numero_controles_total"] = np.random.randint(0, 15, n)
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def sample_target_series():
    np.random.seed(RANDOM_SEED)
    return pd.Series(np.random.choice([0, 1], 100, p=[0.75, 0.25]))
