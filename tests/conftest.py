from pathlib import Path

import pandas as pd
import pytest

from naive_bayes_diabetes.dados import carregar
from naive_bayes_diabetes.modelo import probabilidades_oof

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "raw" / "diabetes.csv"


@pytest.fixture(scope="session")
def base() -> pd.DataFrame:
    return carregar(CSV)


@pytest.fixture(scope="session")
def probabilidade(base) -> pd.Series:
    return pd.Series(probabilidades_oof(base, por_grupo=True), index=base.index)
