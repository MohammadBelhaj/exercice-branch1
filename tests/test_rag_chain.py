import asyncio
from unittest.mock import AsyncMock, Mock
import time
import pytest

from src.rag_chain import FinancialRAGChain


class TestFinancialRAGChain:
    @pytest.fixture
    def mock_vector_store(self):
        """Create mock vector store"""
        store = Mock()
        store.vector_store = Mock()
        store.vector_store.as_retriever.return_value = Mock()
        store.similarity_search.return_value = [
            Mock(
                page_content="Q4 2023 Market Analysis shows GDP growth of 2.3% and inflation at 3.1%.",
                metadata={
                    "reportId": "FR001",
                    "title": "Q4 2023 Market Analysis",
                    "category": "Market Analysis"
                },
            )
        ]
        return store

    @pytest.fixture
    def rag_chain(self, mock_vector_store):
        """Create RAG chain with mock vector store"""
        return FinancialRAGChain(mock_vector_store)
    
    time.sleep(2)
    @pytest.mark.asyncio
    async def test_concurrent_queries(self, rag_chain):
        """Test concurrent query processing"""
        rag_chain.chain = AsyncMock()
        rag_chain.chain.ainvoke.side_effect = [
            "Market Analysis: GDP growth 2.3%, inflation 3.1%",
            "Crypto: Bitcoin dominance 45%, market cap $2.1T",
        ]

        queries = ["Market trends Q4 2023", "Cryptocurrency overview"]
        tasks = [rag_chain.query(q) for q in queries]
        responses = await asyncio.gather(*tasks)

        assert len(responses) == 2
        assert "GDP" in responses[0]
        assert "Bitcoin" in responses[1] or "Crypto" in responses[1]

    time.sleep(2)
    def test_get_relevant_documents(self, rag_chain, mock_vector_store):
        """Test document retrieval functionality"""
        docs = rag_chain.get_relevant_documents("market trends")
        assert len(docs) > 0
        assert "content" in docs[0]
        assert "metadata" in docs[0]
        assert "reportId" in docs[0]["metadata"]
        mock_vector_store.similarity_search.assert_called_once_with("market trends", k=5)

    @pytest.mark.asyncio
    async def test_empty_query_validation(self, rag_chain):
        """Test empty query validation"""
        with pytest.raises(ValueError) as excinfo:
            await rag_chain.query("")
        assert "Query cannot be empty" in str(excinfo.value)

        with pytest.raises(ValueError) as excinfo:
            await rag_chain.query("   ")
        assert "Query cannot be empty" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_short_query_validation(self, rag_chain):
        """Test short query validation"""
        with pytest.raises(ValueError) as excinfo:
            await rag_chain.query("GDP?")
        assert "Query too short" in str(excinfo.value)

    time.sleep(2)
    def test_document_retrieval_validation(self, rag_chain):
        """Test validation in document retrieval"""
        with pytest.raises(ValueError) as excinfo:
            rag_chain.get_relevant_documents("")
        assert "Query cannot be empty" in str(excinfo.value)

        with pytest.raises(ValueError) as excinfo:
            rag_chain.get_relevant_documents("short")
        assert "Query too short" in str(excinfo.value)