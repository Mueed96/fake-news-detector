"""
Text Preprocessing Module for Fake News Detection V2.0

This module provides the NewsPreprocessor class for loading, cleaning,
and preparing news article data for machine learning classification.

V2.0 Features:
- PDF text extraction (PyPDF2)
- DOCX text extraction (python-docx)
- URL article scraping (newspaper3k)

Classes:
    NewsPreprocessor: Handles data loading and text preprocessing pipeline.
"""

import os
import re
import string
from typing import Tuple, Optional, Union
from io import BytesIO

import pandas as pd
import nltk
from nltk.corpus import stopwords


class NewsPreprocessor:
    """
    A robust text preprocessor for news article classification.
    
    This class handles:
    - Loading and labeling datasets (Fake.csv -> 0, True.csv -> 1)
    - Validating file existence with clear error messages
    - Text cleaning pipeline (URLs, HTML, punctuation, lowercase, stopwords)
    - NLTK resource auto-download for fresh environments
    - V2.0: PDF/DOCX extraction and URL scraping
    
    Attributes:
        data_dir (str): Path to the directory containing CSV files.
        stop_words (set): Set of English stopwords for removal.
    
    Example:
        >>> preprocessor = NewsPreprocessor(data_dir='data')
        >>> X, y = preprocessor.load_and_preprocess()
        >>> print(f"Loaded {len(X)} samples")
    """
    
    def __init__(self, data_dir: str = 'data'):
        """
        Initialize the NewsPreprocessor.
        
        Args:
            data_dir: Path to directory containing Fake.csv and True.csv.
                      Defaults to 'data'.
        """
        self.data_dir = data_dir
        self._ensure_nltk_resources()
        self.stop_words = set(stopwords.words('english'))
    
    def _ensure_nltk_resources(self) -> None:
        """
        Programmatically check and download required NLTK resources if missing.
        
        This method prevents LookupError in fresh environments by automatically
        downloading 'stopwords' and 'punkt' tokenizer data when not found.
        
        Raises:
            RuntimeError: If NLTK resources cannot be downloaded after retries.
        """
        resources = [
            ('corpora', 'stopwords'),
            ('tokenizers', 'punkt'),
            ('tokenizers', 'punkt_tab'),
        ]
        
        for category, resource in resources:
            try:
                nltk.data.find(f'{category}/{resource}')
            except LookupError:
                try:
                    nltk.download(resource, quiet=True)
                except Exception as e:
                    # Retry with different approach
                    try:
                        nltk.download(resource)
                    except Exception:
                        raise RuntimeError(
                            f"Failed to download NLTK resource '{resource}'. "
                            f"Please run: python -c \"import nltk; nltk.download('{resource}')\""
                        ) from e
    
    # =========================================================================
    # V2.0 - DOCUMENT EXTRACTION METHODS
    # =========================================================================
    
    @staticmethod
    def extract_from_pdf(file_obj: Union[BytesIO, str]) -> Tuple[str, Optional[str]]:
        """
        Extract text content from a PDF file.
        
        Uses PyPDF2 to read and extract text from all pages of a PDF document.
        Handles encrypted files and other exceptions gracefully.
        
        Args:
            file_obj: Either a file-like object (BytesIO) from Streamlit upload
                     or a path string to a PDF file.
        
        Returns:
            Tuple of (extracted_text, error_message)
            - If successful: (text_content, None)
            - If failed: ("", error_description)
        
        Example:
            >>> text, error = NewsPreprocessor.extract_from_pdf(uploaded_file)
            >>> if error:
            ...     print(f"Error: {error}")
            >>> else:
            ...     print(f"Extracted {len(text)} characters")
        """
        try:
            from PyPDF2 import PdfReader
            
            # Handle both file paths and file objects
            if isinstance(file_obj, str):
                reader = PdfReader(file_obj)
            else:
                reader = PdfReader(file_obj)
            
            # Check if PDF is encrypted
            if reader.is_encrypted:
                try:
                    # Try empty password first (common for "protected" but readable PDFs)
                    reader.decrypt('')
                except Exception:
                    return "", "PDF is encrypted and password-protected. Please provide an unencrypted file."
            
            # Extract text from all pages
            text_parts = []
            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    # Continue with other pages if one fails
                    continue
            
            if not text_parts:
                return "", "Could not extract any text from the PDF. The file may be image-based or corrupted."
            
            full_text = "\n".join(text_parts)
            return full_text.strip(), None
            
        except ImportError:
            return "", "PyPDF2 is not installed. Run: pip install PyPDF2"
        except Exception as e:
            return "", f"Failed to read PDF: {str(e)}"
    
    @staticmethod
    def extract_from_docx(file_obj: Union[BytesIO, str]) -> Tuple[str, Optional[str]]:
        """
        Extract text content from a Word document (.docx).
        
        Uses python-docx to read and extract text from all paragraphs.
        
        Args:
            file_obj: Either a file-like object (BytesIO) from Streamlit upload
                     or a path string to a DOCX file.
        
        Returns:
            Tuple of (extracted_text, error_message)
            - If successful: (text_content, None)
            - If failed: ("", error_description)
        
        Example:
            >>> text, error = NewsPreprocessor.extract_from_docx(uploaded_file)
            >>> if error:
            ...     print(f"Error: {error}")
        """
        try:
            from docx import Document
            
            # Load the document
            doc = Document(file_obj)
            
            # Extract text from all paragraphs
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text.strip())
            
            # Also extract text from tables (common in news articles)
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            paragraphs.append(cell.text.strip())
            
            if not paragraphs:
                return "", "Could not extract any text from the document. The file may be empty."
            
            full_text = "\n".join(paragraphs)
            return full_text.strip(), None
            
        except ImportError:
            return "", "python-docx is not installed. Run: pip install python-docx"
        except Exception as e:
            return "", f"Failed to read Word document: {str(e)}"
    
    @staticmethod
    def extract_from_url(url: str) -> Tuple[str, str, Optional[str]]:
        """
        Scrape and extract article content from a news URL.
        
        Uses newspaper3k to download, parse, and extract the main article
        content from a given URL. Handles various error cases gracefully.
        
        Args:
            url: The URL of the news article to scrape.
        
        Returns:
            Tuple of (title, article_text, error_message)
            - If successful: (article_title, article_text, None)
            - If failed: ("", "", error_description)
        
        Example:
            >>> title, text, error = NewsPreprocessor.extract_from_url(
            ...     "https://example.com/news/article"
            ... )
            >>> if error:
            ...     print(f"Error: {error}")
            >>> else:
            ...     print(f"Title: {title}")
        """
        try:
            from newspaper import Article
            
            # Validate URL format
            if not url or not url.strip():
                return "", "", "Please enter a valid URL."
            
            url = url.strip()
            
            if not url.startswith(('http://', 'https://')):
                url = 'https://' + url
            
            # Create article object with timeout
            article = Article(url, language='en')
            
            # Download the article
            try:
                article.download()
            except Exception as e:
                error_msg = str(e).lower()
                if '404' in error_msg or 'not found' in error_msg:
                    return "", "", "Article not found (404 error). Please check the URL."
                elif 'connection' in error_msg or 'timeout' in error_msg:
                    return "", "", "Could not connect to the website. Please check your internet connection."
                elif 'ssl' in error_msg:
                    return "", "", "SSL certificate error. The website may have security issues."
                else:
                    return "", "", f"Failed to download article: {str(e)}"
            
            # Parse the article
            try:
                article.parse()
            except Exception as e:
                return "", "", f"Failed to parse article content: {str(e)}"
            
            # Get title and text
            title = article.title or "No title found"
            text = article.text
            
            if not text or len(text.strip()) < 50:
                return title, "", "Could not extract meaningful content from this URL. The page may be paywalled or use heavy JavaScript."
            
            return title, text.strip(), None
            
        except ImportError:
            return "", "", "newspaper3k is not installed. Run: pip install newspaper3k lxml_html_clean"
        except Exception as e:
            return "", "", f"Unexpected error: {str(e)}"
    
    # =========================================================================
    # ORIGINAL METHODS (V1.0)
    # =========================================================================
    
    def _validate_files(self) -> Tuple[str, str]:
        """
        Validate that required CSV files exist.
        
        Returns:
            Tuple of (fake_path, true_path) as absolute paths.
        
        Raises:
            FileNotFoundError: If either Fake.csv or True.csv is missing.
        """
        fake_path = os.path.join(self.data_dir, 'Fake.csv')
        true_path = os.path.join(self.data_dir, 'True.csv')
        
        missing_files = []
        
        if not os.path.exists(fake_path):
            missing_files.append(f"Fake.csv not found at: {os.path.abspath(fake_path)}")
        
        if not os.path.exists(true_path):
            missing_files.append(f"True.csv not found at: {os.path.abspath(true_path)}")
        
        if missing_files:
            raise FileNotFoundError(
                "Required data files are missing:\n" + 
                "\n".join(f"  - {msg}" for msg in missing_files) +
                "\n\nPlease ensure both Fake.csv and True.csv are in the data directory."
            )
        
        return fake_path, true_path
    
    def load_data(self) -> pd.DataFrame:
        """
        Load and concatenate Fake and True news datasets with labels.
        
        Fake.csv receives label 0 (FAKE)
        True.csv receives label 1 (REAL)
        
        Returns:
            DataFrame with 'text' and 'label' columns.
        
        Raises:
            FileNotFoundError: If data files are missing.
            pd.errors.EmptyDataError: If CSV files are empty.
        """
        fake_path, true_path = self._validate_files()
        
        # Load datasets
        print("Loading Fake.csv...")
        fake_df = pd.read_csv(fake_path)
        fake_df['label'] = 0
        print(f"  Loaded {len(fake_df)} fake news articles")
        
        print("Loading True.csv...")
        true_df = pd.read_csv(true_path)
        true_df['label'] = 1
        print(f"  Loaded {len(true_df)} real news articles")
        
        # Concatenate and shuffle
        combined_df = pd.concat([fake_df, true_df], ignore_index=True)
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"Total samples: {len(combined_df)}")
        
        return combined_df
    
    def clean_text(self, text: str) -> str:
        """
        Apply comprehensive text cleaning pipeline.
        
        Pipeline steps:
        1. Remove URLs (http, https, www patterns)
        2. Remove HTML tags
        3. Remove punctuation and special characters
        4. Convert to lowercase
        5. Remove stopwords
        
        Args:
            text: Raw text string to clean.
        
        Returns:
            Cleaned and normalized text string.
        """
        if not isinstance(text, str):
            return ""
        
        # Step 1: Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Step 2: Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Step 3: Remove punctuation and special characters
        text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
        text = re.sub(r'[^\w\s]', '', text)
        
        # Step 4: Convert to lowercase
        text = text.lower()
        
        # Step 5: Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Step 6: Remove stopwords
        words = text.split()
        words = [word for word in words if word not in self.stop_words]
        text = ' '.join(words)
        
        return text
    
    def load_and_preprocess(self, text_column: str = 'text') -> Tuple[pd.Series, pd.Series]:
        """
        Load data and apply preprocessing pipeline.
        
        This is the main entry point for preparing data for model training.
        Combines title and text columns, then applies text cleaning.
        
        Args:
            text_column: Name of the column containing article text.
                        Defaults to 'text'.
        
        Returns:
            Tuple of (X, y) where:
                X: Series of cleaned text strings
                y: Series of labels (0=FAKE, 1=REAL)
        
        Raises:
            FileNotFoundError: If data files are missing.
            KeyError: If specified text column doesn't exist.
        """
        # Load data
        df = self.load_data()
        
        # Combine title and text for richer features
        print("Combining title and text columns...")
        if 'title' in df.columns and text_column in df.columns:
            df['combined_text'] = df['title'].fillna('') + ' ' + df[text_column].fillna('')
        elif text_column in df.columns:
            df['combined_text'] = df[text_column].fillna('')
        else:
            raise KeyError(
                f"Column '{text_column}' not found in dataset. "
                f"Available columns: {list(df.columns)}"
            )
        
        # Apply text cleaning
        print("Applying text cleaning pipeline...")
        df['cleaned_text'] = df['combined_text'].apply(self.clean_text)
        
        # Remove empty texts after cleaning
        original_len = len(df)
        df = df[df['cleaned_text'].str.len() > 0]
        removed = original_len - len(df)
        if removed > 0:
            print(f"  Removed {removed} empty samples after cleaning")
        
        print(f"Preprocessing complete. Final dataset size: {len(df)}")
        
        return df['cleaned_text'], df['label']


def preprocess_single_text(text: str, preprocessor: Optional[NewsPreprocessor] = None) -> str:
    """
    Convenience function to preprocess a single text string.
    
    Args:
        text: Raw text to preprocess.
        preprocessor: Optional NewsPreprocessor instance. 
                     Creates new instance if not provided.
    
    Returns:
        Cleaned text string ready for prediction.
    """
    if preprocessor is None:
        preprocessor = NewsPreprocessor()
    
    return preprocessor.clean_text(text)


if __name__ == "__main__":
    # Demo usage
    print("=" * 60)
    print("NewsPreprocessor V2.0 Demo")
    print("=" * 60)
    
    preprocessor = NewsPreprocessor(data_dir='data')
    X, y = preprocessor.load_and_preprocess()
    
    print("\nSample cleaned texts:")
    for i in range(3):
        print(f"\n[Label: {'REAL' if y.iloc[i] == 1 else 'FAKE'}]")
        print(f"  {X.iloc[i][:200]}...")
    
    # Demo URL extraction
    print("\n" + "=" * 60)
    print("Testing URL Extraction")
    print("=" * 60)
    title, text, error = NewsPreprocessor.extract_from_url("https://example.com")
    if error:
        print(f"  Error (expected): {error}")
    else:
        print(f"  Title: {title}")
        print(f"  Text preview: {text[:200]}...")
