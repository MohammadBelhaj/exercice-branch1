from pathlib import Path

import pytest

from src.document_loader import FinancialDocumentLoader
from src.rag_chain import FinancialRAGChain
from src.vector_store import FinancialVectorStore


class TestFinancialRAGIntegration:
    @pytest.mark.asyncio
    async def test_full_pipeline(self, test_environment):
        """Test complete RAG pipeline"""
        # Initialize components
        loader = FinancialDocumentLoader(test_environment["reports_file"])
        documents = loader.create_documents()

        vector_store = FinancialVectorStore()
        vector_store.create_vector_store(documents)

        rag_chain = FinancialRAGChain(vector_store)

        # Test document retrieval
        market_docs = rag_chain.get_relevant_documents("GDP growth market analysis")
        assert len(market_docs) > 0
        assert "Q4 2023" in market_docs[0]["metadata"]["title"]
        assert "GDP growth" in market_docs[0]["content"]

        crypto_docs = rag_chain.get_relevant_documents("cryptocurrency bitcoin trends")
        assert len(crypto_docs) > 0
        assert "Cryptocurrency" in crypto_docs[0]["metadata"]["title"]
        assert "Bitcoin" in crypto_docs[0]["content"]

        # Test specific queries
        market_response = await rag_chain.query(
            "What were the key economic indicators in Q4 2023?"
        )
        assert isinstance(market_response, str)
        assert len(market_response) > 0
        assert any(
            term in market_response.lower() for term in ["gdp", "growth", "inflation"]
        )

        crypto_response = await rag_chain.query("What is the current state of the crypto market?")
        assert isinstance(crypto_response, str)
        assert len(crypto_response) > 0
        assert any(
            term in crypto_response.lower() for term in ["bitcoin", "dominance", "market cap"]
        ) 