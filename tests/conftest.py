import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ai_data_analyst.agent import DataAnalystAgent  # noqa: E402
from ai_data_analyst.connectors import Catalog  # noqa: E402

EXAMPLES = Path(__file__).parent.parent / "examples"
SALES_CSV = EXAMPLES / "sales.csv"


@pytest.fixture()
def catalog() -> Catalog:
    cat = Catalog(max_rows=1000)
    cat.load_csv(SALES_CSV)
    yield cat
    cat.close()


@pytest.fixture()
def agent(catalog: Catalog, tmp_path: Path) -> DataAnalystAgent:
    return DataAnalystAgent(catalog, output_dir=tmp_path / "out")
