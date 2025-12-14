import json
from typing import Dict, List
from langchain_core.documents import Document

class FinancialDocumentLoader:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.reports = []

    def load_reports(self) -> List[Dict]:
        """Load financial reports from data file.
        Raise FileNotFoundError if data_path does not exists.
        Raise ValueError if the file is not a valid JSON file.
        TODO: Implement this method
        """
        raise NotImplementedError

    def create_documents(self) -> List[Document]:
        """Convert financial reports to LangChain documents.
        Document content and metadata should contain:
        1. title
        2. publication_date 
        3. author
        4. category
        5. summary
        6. key_statistics
        7. sentiment_score
        TODO: Implement this method
        """
        raise NotImplementedError 