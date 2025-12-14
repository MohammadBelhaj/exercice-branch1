import pytest
from langchain_core.documents import Document
from src.vector_store import FinancialVectorStore
import time
import uuid

class TestFinancialVectorStore:
    @pytest.fixture
    def sample_documents(self):
        """Create sample documents for testing"""
        return [
            Document(
                page_content="Q4 2023 Market Analysis shows GDP growth of 2.3% and inflation at 3.1%",
                metadata={
                    "title": "Q4 2023 Market Analysis",
                    "category": "Market Analysis",
                    "key_statistics": ["GDP growth: 2.3%", "Inflation: 3.1%"]
                }
            ),
            Document(
                page_content="Cryptocurrency Market Overview reveals Bitcoin dominance at 45% with $2.1T market cap",
                metadata={
                    "title": "Cryptocurrency Market Overview",
                    "category": "Cryptocurrency",
                    "key_statistics": ["Bitcoin dominance: 45%", "Market cap: $2.1T"]
                }
            )
        ]

    time.sleep(2)
    def test_create_vector_store(self, sample_documents):
        """Test creating vector store from documents"""
        store = FinancialVectorStore()
        store.create_vector_store(sample_documents)
        
        # Verify vector store was created
        assert store.vector_store is not None

    time.sleep(2)
    def test_similarity_search(self, sample_documents):
        """Test similarity search functionality"""
        store = FinancialVectorStore()
        store.create_vector_store(sample_documents)

        # Test market analysis query
        results = store.similarity_search("GDP growth market analysis", k=1)
        assert len(results) == 1
        assert "GDP growth" in results[0].page_content
        assert results[0].metadata["category"] == "Market Analysis"

        # Test cryptocurrency query
        results = store.similarity_search("cryptocurrency bitcoin", k=1)
        assert len(results) == 1
        assert "Bitcoin" in results[0].page_content
        assert results[0].metadata["category"] == "Cryptocurrency"

    time.sleep(2)
    def test_similarity_search_without_initialization(self):
        """Test error handling when searching without initialization"""
        store = FinancialVectorStore()
        with pytest.raises(ValueError):
            store.similarity_search("test query")
            
    time.sleep(2)
    def test_save_and_load_local(self, sample_documents, tmp_path):
        """Test saving and loading vector store locally"""
        
        store = FinancialVectorStore()
        store.create_vector_store(sample_documents)
        save_path = str(tmp_path / "vector_store")
        store.save_local(save_path)

        # Load vector store and test
        loaded_store = FinancialVectorStore.load_local(save_path)

        assert loaded_store.vector_store is not None

        # Test search functionality after loading
        results = loaded_store.similarity_search("GDP market analysis", k=1)
        assert len(results) == 1
        assert "GDP" in results[0].page_content
        assert results[0].metadata["category"] == "Market Analysis"
    
    time.sleep(2)
    def test_empty_query(self, sample_documents):
        """Test handling of empty query"""
        store = FinancialVectorStore()
        store.create_vector_store(sample_documents)
        
        results = store.similarity_search("")
        assert isinstance(results, list)
        assert len(results) == 0