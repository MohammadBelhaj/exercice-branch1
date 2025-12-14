import pytest
from langchain_core.documents import Document

from src.document_loader import FinancialDocumentLoader

class TestFinancialDocumentLoader:
    def test_load_reports(self, reports_json_file, sample_financial_reports):
        """Test loading financial reports from JSON file"""
        loader = FinancialDocumentLoader(reports_json_file)
        loaded_reports = loader.load_reports()

        assert loaded_reports == sample_financial_reports
        assert len(loaded_reports) == 2
        assert loaded_reports[0]["title"] == "Q4 2023 Market Analysis"
        assert loaded_reports[1]["title"] == "Cryptocurrency Market Overview"

    def test_create_documents(self, reports_json_file):
        """Test creating LangChain documents from financial reports"""
        loader = FinancialDocumentLoader(reports_json_file)
        documents = loader.create_documents()

        assert len(documents) == 2
        assert all(isinstance(doc, Document) for doc in documents)

        # Test Market Analysis document
        market_doc = documents[0]
        assert "Q4 2023 Market Analysis" in market_doc.page_content
        assert "Market Analysis" in market_doc.page_content
        assert "GDP growth" in market_doc.page_content
        assert market_doc.metadata["sentiment_score"] == 0.75
        assert "GDP growth: 2.3%" in market_doc.metadata["key_statistics"]

        # Test Cryptocurrency document
        crypto_doc = documents[1]
        assert "Cryptocurrency Market Overview" in crypto_doc.page_content
        assert "Cryptocurrency" in crypto_doc.page_content
        assert "Bitcoin dominance" in crypto_doc.page_content
        assert crypto_doc.metadata["sentiment_score"] == 0.65
        assert "Market cap: $2.1T" in crypto_doc.metadata["key_statistics"]

    def test_file_not_found(self):
        """Test handling of non-existent file"""
        loader = FinancialDocumentLoader("nonexistent.json")
        with pytest.raises(FileNotFoundError):
            loader.load_reports()

    def test_invalid_json(self, tmp_path):
        """Test handling of invalid JSON file"""
        invalid_file = tmp_path / "invalid.json"
        invalid_file.write_text("invalid json content")

        loader = FinancialDocumentLoader(str(invalid_file))
        with pytest.raises(ValueError):
            loader.load_reports() 