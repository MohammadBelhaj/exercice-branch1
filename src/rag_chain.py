from typing import Dict, List
from .vector_store import FinancialVectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

class FinancialRAGChain:
    """
    A RAG (Retrieval Augmented Generation) chain for financial analysis.
    
    Important Implementation Requirements:
    1. Query Validation:
       - Empty queries MUST be rejected with the error message: "Query cannot be empty" raising a ValueError
       - Queries shorter than 10 characters MUST be rejected with the error message: 
         "Query too short. Please provide more details." raising a ValueError
       
    2. The implementation should:
       - Validate queries before processing
       - Handle both empty strings and whitespace-only strings
       - Apply validation to both query() and get_relevant_documents() methods
    """

    def __init__(self, vector_store: FinancialVectorStore):
        """Initialize RAG chain with vector store.
        Call the _create_chain function to initialize the rag_chain
        """
        raise NotImplementedError

    def _create_chain(self):
        """Create the RAG chain for financial analysis.
        TODO: Implement this method
        """
        raise NotImplementedError("This function is not yet implemented.")

    async def query(self, question: str) -> str:
        """Query the RAG chain with a financial question.
        TODO: Implement this method
        """
        raise NotImplementedError("This function is not yet implemented.")

    def get_relevant_documents(self, query: str, k: int = 5) -> List[Dict]:
        """Get relevant financial documents with metadata.    
        TODO: Implement this method
        """
        raise NotImplementedError("This function is not yet implemented.")