import json
import tempfile
from pathlib import Path
import pytest

@pytest.fixture
def sample_financial_reports():
    """Sample financial report data for testing"""
    return [
        {
            "reportId": "FR001",
            "title": "Q4 2023 Market Analysis",
            "author": "John Smith",
            "publication_date": "2023-12-31",
            "category": "Market Analysis",
            "summary": "Analysis of market trends in Q4 2023",
            "key_statistics": ["GDP growth: 2.3%", "Inflation: 3.1%"],
            "sentiment_score": 0.75
        },
        {
            "reportId": "FR002",
            "title": "Cryptocurrency Market Overview",
            "author": "Jane Doe",
            "publication_date": "2024-01-15",
            "category": "Cryptocurrency",
            "summary": "Overview of current cryptocurrency trends",
            "key_statistics": ["Bitcoin dominance: 45%", "Market cap: $2.1T"],
            "sentiment_score": 0.65
        }
    ]

@pytest.fixture
def reports_json_file(sample_financial_reports):
    """Create a temporary financial reports JSON file"""
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json") as f:
        json.dump(sample_financial_reports, f, indent=2)
        return f.name

@pytest.fixture
def test_environment(sample_financial_reports):
    """Create test environment with financial reports data"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        reports_file = tmp_path / "financial_reports.json"

        with open(reports_file, "w") as f:
            json.dump(sample_financial_reports, f, indent=2)

        yield {"tmp_dir": tmp_dir, "reports_file": str(reports_file)} 