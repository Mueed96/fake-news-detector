# 🛡️ AI Fake News Detector

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-blueviolet.svg)](https://github.com/astral-sh/uv)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-3.0-purple.svg)]()

A production-ready **Fake News Detection System** powered by Machine Learning with a modern Streamlit interface and rich analytics dashboard.

![Demo Screenshot](https://img.shields.io/badge/Demo-Live-brightgreen)

---

## ✨ Features

### 🎯 Core Detection
- **Machine Learning Classification** - Trained on 44,000+ real and fake news articles
- **High Accuracy** - LogisticRegression with TF-IDF vectorization
- **Confidence Scores** - Probability-based predictions using `predict_proba()`

### 📥 Multiple Input Methods (V2.0+)
| Method | Description |
|--------|-------------|
| ✍️ **Paste Text** | Direct text input |
| 📂 **Upload PDF** | Extract text from PDF documents |
| 📄 **Upload DOCX** | Parse Word documents |
| 🔗 **URL Scraping** | Fetch articles from any news URL |

### 📊 Rich Analytics Dashboard (V3.0)
| Metric | Description |
|--------|-------------|
| 🎭 **Sentiment Analysis** | Polarity & subjectivity scores |
| 📚 **Lexical Diversity** | Vocabulary richness measurement |
| 🔑 **Keyword Extraction** | Top 10 most relevant terms |
| ⏱️ **Reading Time** | Estimated reading duration |
| 📈 **Visualizations** | Interactive charts and gauges |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip

### Installation with uv (Recommended)

[uv](https://github.com/astral-sh/uv) is an extremely fast Python package installer and resolver.

1. **Install uv** (if not already installed)
   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   
   # macOS/Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/FakeNews_Project.git
   cd FakeNews_Project
   ```

3. **Create virtual environment and install dependencies**
   ```bash
   uv venv
   uv sync
   ```

4. **Activate the virtual environment**
   ```bash
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   
   # Windows (CMD)
   .venv\Scripts\activate.bat
   
   # macOS/Linux
   source .venv/bin/activate
   ```

5. **Train the model** (first time only)
   ```bash
   uv run python -m src.model_pipeline
   ```

6. **Launch the app**
   ```bash
   uv run streamlit run app.py
   ```

7. **Open in browser**
   ```
   http://localhost:8501
   ```

### Alternative: Installation with pip

```bash
# Clone and navigate
git clone https://github.com/yourusername/FakeNews_Project.git
cd FakeNews_Project

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Train and run
python -m src.model_pipeline
streamlit run app.py
```

---

## � Why uv?

| Feature | pip | uv |
|---------|-----|-----|
| **Speed** | ~30s | ~2s |
| **Lock file** | ❌ | ✅ `uv.lock` |
| **Reproducibility** | ⚠️ | ✅ Exact versions |
| **Virtual env** | Manual | Built-in |
| **Cross-platform** | ⚠️ | ✅ Consistent |

---

## �📁 Project Structure

```
FakeNews_Project/
│
├── 📂 src/
│   ├── __init__.py              # Package exports
│   ├── preprocessing.py         # Text preprocessing & extraction
│   ├── model_pipeline.py        # ML training & prediction
│   └── 📂 models/
│       ├── model.pkl            # Trained classifier
│       └── vectorizer.pkl       # TF-IDF vectorizer
│
├── 📂 data/
│   ├── Fake.csv                 # ~23,500 fake news articles
│   └── True.csv                 # ~21,400 real news articles
│
├── app.py                       # Streamlit web application
├── pyproject.toml               # uv/pip project configuration
├── requirements.txt             # pip fallback dependencies
├── uv.lock                      # uv lockfile (auto-generated)
└── README.md                    # This file
```

---

## 🔧 Technical Details

### Model Architecture
| Component | Technology |
|-----------|------------|
| **Vectorizer** | TF-IDF (10,000 features, unigrams + bigrams) |
| **Classifier** | LogisticRegression (sklearn) |
| **Train/Test Split** | 80/20 with stratification |
| **Random State** | 42 (reproducible results) |

### Text Preprocessing Pipeline
1. URL removal (regex)
2. HTML tag stripping
3. Punctuation removal
4. Lowercase conversion
5. Stopword removal (NLTK)

### Dependencies
```toml
# From pyproject.toml
dependencies = [
    "pandas>=1.3.0",
    "numpy>=1.21.0",
    "scikit-learn>=1.0.0",
    "nltk>=3.6.0",
    "streamlit>=1.0.0",
    "PyPDF2>=3.0.0",
    "python-docx>=0.8.11",
    "newspaper3k>=0.2.8",
    "lxml-html-clean",
    "textblob>=0.17.1",
]
```

---

## 💻 Usage Examples

### Python API
```python
from src.model_pipeline import NewsClassifier

# Load trained model
classifier = NewsClassifier()
classifier.load_model()

# Make prediction
text = "Breaking news article text here..."
prediction, confidence = classifier.predict(text)

print(f"Result: {'REAL' if prediction == 1 else 'FAKE'}")
print(f"Confidence: {confidence:.2%}")
```

### Document Extraction
```python
from src.preprocessing import NewsPreprocessor

# Extract from PDF
text, error = NewsPreprocessor.extract_from_pdf("article.pdf")

# Extract from DOCX
text, error = NewsPreprocessor.extract_from_docx("article.docx")

# Scrape from URL
title, text, error = NewsPreprocessor.extract_from_url("https://example.com/news")
```

### uv Commands Reference
```bash
# Install dependencies
uv sync

# Add a new dependency
uv add package-name

# Run a command in the virtual environment
uv run python script.py
uv run streamlit run app.py

# Update all dependencies
uv lock --upgrade
uv sync
```

---

## 📊 Model Performance

The model was trained on the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset):

| Metric | Score |
|--------|-------|
| **Dataset Size** | ~44,900 articles |
| **Fake News** | ~23,500 samples |
| **Real News** | ~21,400 samples |

---

## 🛡️ Error Handling

The application handles errors gracefully:

| Scenario | Behavior |
|----------|----------|
| Encrypted PDF | Shows clear error message |
| Invalid URL | Connection error feedback |
| Empty input | Validation warning |
| Short text | Analytics fallback |
| Model not found | Training instructions |

---

## 🎨 UI Features

- **Modern Design** - Gradient styling with custom CSS
- **Responsive Layout** - Works on desktop and mobile
- **Tabbed Interface** - Clean input method selection
- **Color-coded Results** - Green (REAL) / Red (FAKE)
- **Interactive Charts** - Keyword frequency visualization
- **Expandable Sections** - Detailed analysis on demand

---

## 📝 Version History

| Version | Features |
|---------|----------|
| **V1.0** | Basic text classification with Streamlit UI |
| **V2.0** | PDF/DOCX upload + URL scraping |
| **V3.0** | Rich analytics dashboard with sentiment analysis |
| **V3.0.1** | Migrated to uv package manager |

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## ⚠️ Disclaimer

This tool provides an **AI-based assessment** and should not be the sole factor in determining news authenticity. Always verify important information from multiple trusted sources.

---

## 🙏 Acknowledgments

- [Kaggle Fake News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- [Streamlit](https://streamlit.io/) - Web framework
- [scikit-learn](https://scikit-learn.org/) - ML library
- [TextBlob](https://textblob.readthedocs.io/) - NLP library
- [newspaper3k](https://newspaper.readthedocs.io/) - Article scraping
- [uv](https://github.com/astral-sh/uv) - Fast Python package manager

---

<p align="center">
  Built with ❤️ using Python, Streamlit & scikit-learn<br>
  Powered by ⚡ uv for fast dependency management
</p>
