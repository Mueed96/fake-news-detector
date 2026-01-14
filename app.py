"""
🛡️ AI Fake News Detector V3.0 - Streamlit Frontend

A modern, production-ready web interface for classifying news articles
as REAL or FAKE using machine learning with rich analytics dashboard.

V3.0 Features:
- Rich Text Analytics Dashboard
- Sentiment Analysis (Polarity & Subjectivity)
- Lexical Diversity Metrics
- Top Keywords Visualization
- Reading Time Estimation

Run with: streamlit run app.py
"""

import os
import sys
from collections import Counter
import math

import streamlit as st
import pandas as pd

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import NewsPreprocessor
from src.model_pipeline import NewsClassifier


# =============================================================================
# TEXTBLOB SETUP WITH AUTO-DOWNLOAD
# =============================================================================

def ensure_textblob_corpora():
    """Ensure TextBlob corpora are downloaded."""
    try:
        from textblob import TextBlob
        # Test if corpora are available
        test = TextBlob("test")
        _ = test.sentiment
        return True
    except Exception:
        try:
            import nltk
            nltk.download('punkt', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
            nltk.download('brown', quiet=True)
            nltk.download('wordnet', quiet=True)
            return True
        except Exception:
            return False


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="AI Fake News Detector V3.0",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =============================================================================
# CUSTOM STYLING
# =============================================================================

st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding: 1rem 2rem;
    }
    
    /* Title styling */
    .title-container {
        text-align: center;
        padding: 1rem 0 1.5rem 0;
    }
    
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #6b7280;
        font-size: 1.1rem;
    }
    
    .version-badge {
        display: inline-block;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    
    /* Result boxes */
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        text-align: center;
    }
    
    .real-news {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border: 2px solid #28a745;
    }
    
    .fake-news {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border: 2px solid #dc3545;
    }
    
    .result-label {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .real-label {
        color: #155724;
    }
    
    .fake-label {
        color: #721c24;
    }
    
    .confidence-text {
        font-size: 1.2rem;
        color: #495057;
    }
    
    /* Analytics Dashboard */
    .dashboard-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #374151;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e5e7eb;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid #e2e8f0;
        text-align: center;
    }
    
    .metric-icon {
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1e293b;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    
    /* Info box */
    .info-box {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 2rem;
        border-left: 4px solid #667eea;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        border: none;
        font-size: 1.1rem;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Text area */
    .stTextArea textarea {
        border-radius: 8px;
        border: 2px solid #e2e8f0;
        font-size: 1rem;
    }
    
    .stTextArea textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 600;
    }
    
    /* Sentiment colors */
    .sentiment-positive { color: #059669; font-weight: 600; }
    .sentiment-negative { color: #dc2626; font-weight: 600; }
    .sentiment-neutral { color: #6b7280; font-weight: 600; }
    
    /* Chart container */
    .chart-container {
        background: #ffffff;
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# MODEL LOADING (CACHED)
# =============================================================================

@st.cache_resource
def load_classifier():
    """Load the trained classifier with caching for performance."""
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(script_dir, 'src', 'models')
        
        classifier = NewsClassifier()
        classifier.load_model(models_dir=models_dir)
        return classifier, None
    except FileNotFoundError as e:
        return None, str(e)
    except Exception as e:
        return None, f"Error loading model: {str(e)}"


# =============================================================================
# TEXT ANALYTICS FUNCTIONS
# =============================================================================

# English stopwords for keyword extraction
STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
    'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been', 'be', 'have',
    'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may',
    'might', 'must', 'shall', 'can', 'need', 'dare', 'ought', 'used', 'it', 'its',
    'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'we', 'they', 'me',
    'him', 'her', 'us', 'them', 'my', 'your', 'his', 'our', 'their', 'what', 'which',
    'who', 'whom', 'whose', 'where', 'when', 'why', 'how', 'all', 'each', 'every',
    'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also', 'now',
    'here', 'there', 'then', 'once', 'if', 'because', 'while', 'although', 'though',
    'after', 'before', 'until', 'unless', 'since', 'during', 'about', 'into', 'through',
    'between', 'under', 'over', 'above', 'below', 'up', 'down', 'out', 'off', 'again',
    'further', 'any', 'said', 'says', 'say', 'one', 'two', 'new', 'first', 'last',
    'get', 'got', 'go', 'going', 'make', 'made', 'like', 'still', 'even', 'back',
    'much', 'many', 'well', 'way', 'long', 'little', 'good', 'great', 'high', 'old',
    'big', 'small', 'another', 'come', 'came', 'take', 'took', 'see', 'seen', 'know',
    'think', 'want', 'look', 'use', 'find', 'give', 'tell', 'work', 'day', 'year',
    'people', 'time', 'part', 'place', 'case', 'point', 'thing', 'fact', 'world'
}


def analyze_text_metrics(text: str) -> dict:
    """
    Perform comprehensive text analytics.
    
    Returns dict with:
    - word_count, char_count, sentence_count
    - reading_time_mins
    - sentiment_polarity (-1 to 1)
    - sentiment_subjectivity (0 to 1)
    - lexical_diversity (0 to 1)
    - top_keywords (list of tuples)
    """
    if not text or len(text.strip()) < 10:
        return {
            'word_count': 0,
            'char_count': 0,
            'sentence_count': 0,
            'reading_time_mins': 0,
            'sentiment_polarity': 0,
            'sentiment_subjectivity': 0,
            'sentiment_label': 'Neutral',
            'subjectivity_label': 'N/A',
            'lexical_diversity': 0,
            'top_keywords': [],
            'error': 'Text too short for analysis'
        }
    
    # Basic counts
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    
    # Sentence count (rough estimation)
    sentence_count = max(1, text.count('.') + text.count('!') + text.count('?'))
    
    # Reading time (average 200 words per minute)
    reading_time_mins = max(1, round(word_count / 200))
    
    # Sentiment Analysis using TextBlob
    try:
        from textblob import TextBlob
        blob = TextBlob(text)
        sentiment_polarity = blob.sentiment.polarity  # -1 to 1
        sentiment_subjectivity = blob.sentiment.subjectivity  # 0 to 1
    except Exception:
        sentiment_polarity = 0
        sentiment_subjectivity = 0.5
    
    # Sentiment label
    if sentiment_polarity > 0.1:
        sentiment_label = 'Positive'
    elif sentiment_polarity < -0.1:
        sentiment_label = 'Negative'
    else:
        sentiment_label = 'Neutral'
    
    # Subjectivity label
    if sentiment_subjectivity < 0.4:
        subjectivity_label = 'Fact-based'
    elif sentiment_subjectivity > 0.6:
        subjectivity_label = 'Opinion-based'
    else:
        subjectivity_label = 'Balanced'
    
    # Lexical Diversity (Type-Token Ratio)
    words_lower = [w.lower() for w in words if w.isalpha()]
    if len(words_lower) > 0:
        unique_words = set(words_lower)
        lexical_diversity = len(unique_words) / len(words_lower)
    else:
        lexical_diversity = 0
    
    # Top Keywords (excluding stopwords)
    filtered_words = [w.lower() for w in words if w.lower() not in STOPWORDS 
                      and w.isalpha() and len(w) > 2]
    word_freq = Counter(filtered_words)
    top_keywords = word_freq.most_common(10)
    
    return {
        'word_count': word_count,
        'char_count': char_count,
        'sentence_count': sentence_count,
        'reading_time_mins': reading_time_mins,
        'sentiment_polarity': sentiment_polarity,
        'sentiment_subjectivity': sentiment_subjectivity,
        'sentiment_label': sentiment_label,
        'subjectivity_label': subjectivity_label,
        'lexical_diversity': lexical_diversity,
        'top_keywords': top_keywords,
        'error': None
    }


# =============================================================================
# DISPLAY FUNCTIONS
# =============================================================================

def display_prediction_result(prediction: int, confidence: float):
    """Display the main prediction result."""
    if prediction == 1:  # REAL
        st.markdown(f"""
        <div class="result-box real-news">
            <div class="result-label real-label">✅ REAL NEWS</div>
            <div class="confidence-text">Confidence: {confidence:.1%}</div>
        </div>
        """, unsafe_allow_html=True)
    else:  # FAKE
        st.markdown(f"""
        <div class="result-box fake-news">
            <div class="result-label fake-label">❌ FAKE NEWS</div>
            <div class="confidence-text">Confidence: {confidence:.1%}</div>
        </div>
        """, unsafe_allow_html=True)


def display_analytics_dashboard(metrics: dict, prediction: int, confidence: float):
    """Display the rich analytics dashboard."""
    
    st.markdown('<div class="dashboard-header">📊 Analysis Dashboard</div>', unsafe_allow_html=True)
    
    # Check for errors
    if metrics.get('error'):
        st.warning(f"⚠️ {metrics['error']}")
        return
    
    # =========================================================================
    # ROW 1: KEY METRICS
    # =========================================================================
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📝 Word Count",
            value=f"{metrics['word_count']:,}",
            delta=f"~{metrics['reading_time_mins']} min read"
        )
    
    with col2:
        sentiment_icon = "😊" if metrics['sentiment_label'] == 'Positive' else \
                        "😔" if metrics['sentiment_label'] == 'Negative' else "😐"
        st.metric(
            label="🎭 Sentiment",
            value=f"{sentiment_icon} {metrics['sentiment_label']}",
            delta=f"Polarity: {metrics['sentiment_polarity']:.2f}"
        )
    
    with col3:
        subj_icon = "📰" if metrics['subjectivity_label'] == 'Fact-based' else \
                   "💭" if metrics['subjectivity_label'] == 'Opinion-based' else "⚖️"
        st.metric(
            label="📢 Writing Style",
            value=f"{subj_icon} {metrics['subjectivity_label']}",
            delta=f"Score: {metrics['sentiment_subjectivity']:.2f}"
        )
    
    with col4:
        diversity_pct = metrics['lexical_diversity'] * 100
        diversity_label = "Rich" if diversity_pct > 50 else "Average" if diversity_pct > 30 else "Limited"
        st.metric(
            label="📚 Vocabulary",
            value=f"{diversity_pct:.1f}%",
            delta=diversity_label
        )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # =========================================================================
    # ROW 2: VISUALIZATIONS
    # =========================================================================
    
    viz_col1, viz_col2 = st.columns([1, 2])
    
    with viz_col1:
        st.markdown("##### 🎯 Confidence Meter")
        
        # Create a colored progress bar
        if prediction == 1:  # REAL
            st.success(f"Model Confidence: {confidence:.1%}")
        else:  # FAKE
            st.error(f"Model Confidence: {confidence:.1%}")
        
        st.progress(confidence)
        
        # Additional context
        if confidence > 0.9:
            st.caption("🔥 Very High Confidence")
        elif confidence > 0.7:
            st.caption("✓ High Confidence")
        elif confidence > 0.5:
            st.caption("⚠️ Moderate Confidence")
        else:
            st.caption("❓ Low Confidence - Verify manually")
    
    with viz_col2:
        st.markdown("##### 🔑 Top Keywords")
        
        if metrics['top_keywords']:
            # Create DataFrame for bar chart
            keywords_df = pd.DataFrame(
                metrics['top_keywords'],
                columns=['Keyword', 'Count']
            )
            
            # Display bar chart
            st.bar_chart(
                keywords_df.set_index('Keyword'),
                height=250
            )
        else:
            st.info("Not enough content for keyword extraction")
    
    # =========================================================================
    # ROW 3: TEXT QUALITY DETAILS
    # =========================================================================
    
    with st.expander("📋 Detailed Text Analysis", expanded=False):
        
        detail_col1, detail_col2, detail_col3 = st.columns(3)
        
        with detail_col1:
            st.markdown("**📊 Basic Statistics**")
            st.write(f"- **Characters:** {metrics['char_count']:,}")
            st.write(f"- **Words:** {metrics['word_count']:,}")
            st.write(f"- **Sentences:** {metrics['sentence_count']:,}")
            st.write(f"- **Avg Words/Sentence:** {metrics['word_count'] // max(1, metrics['sentence_count'])}")
        
        with detail_col2:
            st.markdown("**🎭 Sentiment Analysis**")
            
            # Polarity gauge
            polarity = metrics['sentiment_polarity']
            polarity_pct = (polarity + 1) / 2  # Convert -1,1 to 0,1
            
            st.write(f"- **Polarity:** {polarity:.3f}")
            st.progress(polarity_pct)
            st.caption("← Negative | Neutral | Positive →")
            
            st.write(f"- **Subjectivity:** {metrics['sentiment_subjectivity']:.3f}")
            st.progress(metrics['sentiment_subjectivity'])
            st.caption("← Objective | Subjective →")
        
        with detail_col3:
            st.markdown("**📚 Lexical Analysis**")
            st.write(f"- **Vocabulary Richness:** {metrics['lexical_diversity']:.2%}")
            
            if metrics['lexical_diversity'] > 0.6:
                st.success("Excellent vocabulary diversity")
            elif metrics['lexical_diversity'] > 0.4:
                st.info("Good vocabulary diversity")
            elif metrics['lexical_diversity'] > 0.2:
                st.warning("Average vocabulary diversity")
            else:
                st.error("Limited vocabulary diversity")
            
            st.markdown("---")
            st.caption(
                "**Lexical Diversity** measures the ratio of unique words to total words. "
                "Higher values indicate richer, more varied vocabulary."
            )


def analyze_and_display(classifier, text: str):
    """Main analysis function - predict and display dashboard."""
    if not text or not text.strip():
        st.warning("⚠️ Please enter some text to analyze.")
        return
    
    with st.spinner("🔍 Analyzing article..."):
        try:
            # Get prediction
            prediction, confidence = classifier.predict(text)
            
            # Get text analytics
            metrics = analyze_text_metrics(text)
            
            # Display results
            st.markdown("### 📊 Analysis Results")
            
            # Main prediction
            display_prediction_result(prediction, confidence)
            
            # Brief verdict
            if prediction == 1:
                st.success(
                    "This article appears to be **genuine news** based on our analysis. "
                    "However, always verify information from multiple trusted sources."
                )
            else:
                st.error(
                    "This article shows signs of being **potentially misleading or false**. "
                    "We recommend verifying this information with trusted news sources."
                )
            
            st.markdown("---")
            
            # Analytics Dashboard
            display_analytics_dashboard(metrics, prediction, confidence)
            
        except ValueError as e:
            st.error(f"⚠️ {str(e)}")
        except Exception as e:
            st.error(f"An unexpected error occurred: {str(e)}")


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application entry point."""
    
    # Ensure TextBlob corpora are available
    ensure_textblob_corpora()
    
    # Header
    st.markdown("""
    <div class="title-container">
        <h1 class="main-title">🛡️ AI Fake News Detector <span class="version-badge">V3.0</span></h1>
        <p class="subtitle">Powered by Machine Learning • Rich Analytics Dashboard</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    classifier, error = load_classifier()
    
    if error:
        st.error("⚠️ Model Not Found")
        st.warning(
            "The trained model files were not found. Please run the training script first:\n\n"
            "```bash\n"
            "python -m src.model_pipeline\n"
            "```"
        )
        st.stop()
    
    # Initialize session state
    if 'extracted_text' not in st.session_state:
        st.session_state.extracted_text = ""
    if 'extracted_title' not in st.session_state:
        st.session_state.extracted_title = ""
    
    # ==========================================================================
    # TABBED INPUT INTERFACE
    # ==========================================================================
    
    st.markdown("### 📰 Select Input Method")
    
    tab1, tab2, tab3 = st.tabs(["✍️ Paste Text", "📂 Upload File", "🔗 Paste URL"])
    
    final_text = ""
    
    # -------------------------------------------------------------------------
    # TAB 1: PASTE TEXT
    # -------------------------------------------------------------------------
    with tab1:
        st.markdown("Enter or paste the news article text below:")
        
        text_input = st.text_area(
            label="Article Text",
            height=200,
            placeholder="Paste the complete news article text here...",
            label_visibility="collapsed",
            key="text_input"
        )
        
        if text_input:
            final_text = text_input
            st.info(f"📝 Text length: {len(text_input):,} characters | ~{len(text_input.split()):,} words")
    
    # -------------------------------------------------------------------------
    # TAB 2: UPLOAD FILE
    # -------------------------------------------------------------------------
    with tab2:
        st.markdown("Upload a PDF or Word document containing the news article:")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['pdf', 'docx'],
            label_visibility="collapsed",
            key="file_uploader"
        )
        
        if uploaded_file is not None:
            file_type = uploaded_file.name.split('.')[-1].lower()
            
            with st.spinner(f"📄 Extracting text from {file_type.upper()} file..."):
                if file_type == 'pdf':
                    extracted, error_msg = NewsPreprocessor.extract_from_pdf(uploaded_file)
                elif file_type == 'docx':
                    extracted, error_msg = NewsPreprocessor.extract_from_docx(uploaded_file)
                else:
                    extracted, error_msg = "", "Unsupported file type."
            
            if error_msg:
                st.error(f"❌ {error_msg}")
            else:
                st.success(f"✅ Text extracted successfully! ({len(extracted):,} characters)")
                
                with st.expander("📖 View Extracted Text", expanded=True):
                    st.text_area(
                        "Extracted Content",
                        value=extracted[:5000] + ("..." if len(extracted) > 5000 else ""),
                        height=150,
                        disabled=True,
                        label_visibility="collapsed"
                    )
                
                final_text = extracted
    
    # -------------------------------------------------------------------------
    # TAB 3: PASTE URL
    # -------------------------------------------------------------------------
    with tab3:
        st.markdown("Enter a news article URL to scrape and analyze:")
        
        url_input = st.text_input(
            "Article URL",
            placeholder="https://example.com/news/article",
            label_visibility="collapsed",
            key="url_input"
        )
        
        col1, col2 = st.columns([1, 3])
        with col1:
            fetch_clicked = st.button("🌐 Fetch Article", type="secondary", key="fetch_btn")
        
        if fetch_clicked and url_input:
            with st.spinner("🔄 Fetching article from URL..."):
                title, article_text, error_msg = NewsPreprocessor.extract_from_url(url_input)
            
            if error_msg:
                st.error(f"❌ {error_msg}")
            else:
                st.success("✅ Article fetched successfully!")
                
                if title:
                    st.markdown(f"**📰 Title:** {title}")
                
                st.session_state.extracted_text = article_text
                st.session_state.extracted_title = title
        
        if st.session_state.extracted_text and url_input:
            st.markdown("---")
            st.markdown(f"**Scraped Content** ({len(st.session_state.extracted_text):,} characters):")
            
            with st.expander("📖 View Scraped Article", expanded=True):
                st.text_area(
                    "Scraped Content",
                    value=st.session_state.extracted_text[:5000] + 
                          ("..." if len(st.session_state.extracted_text) > 5000 else ""),
                    height=150,
                    disabled=True,
                    label_visibility="collapsed"
                )
            
            final_text = st.session_state.extracted_text
    
    # ==========================================================================
    # ANALYZE BUTTON
    # ==========================================================================
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_clicked = st.button(
            "🔍 Analyze Veracity",
            use_container_width=True,
            type="primary",
            key="analyze_btn"
        )
    
    if analyze_clicked:
        text_to_analyze = ""
        
        if st.session_state.extracted_text:
            text_to_analyze = st.session_state.extracted_text
        elif final_text:
            text_to_analyze = final_text
        
        if text_to_analyze:
            analyze_and_display(classifier, text_to_analyze)
        else:
            st.warning("⚠️ Please provide content to analyze using one of the input methods above.")
    
    # ==========================================================================
    # INFORMATION BOX
    # ==========================================================================
    
    st.markdown("""
    <div class="info-box">
        <strong>ℹ️ How it works:</strong><br>
        This AI model was trained on thousands of real and fake news articles using 
        Natural Language Processing (NLP) techniques. It analyzes text patterns, 
        writing style, and linguistic features to determine authenticity.
        <br><br>
        <strong>🆕 V3.0 Analytics Features:</strong>
        <ul style="margin-bottom: 0;">
            <li><strong>Sentiment Analysis:</strong> Measures emotional tone (positive/negative/neutral)</li>
            <li><strong>Subjectivity Score:</strong> Distinguishes fact-based vs opinion-based writing</li>
            <li><strong>Lexical Diversity:</strong> Measures vocabulary richness</li>
            <li><strong>Keyword Extraction:</strong> Top 10 most relevant terms</li>
        </ul>
        <br>
        <strong>⚠️ Disclaimer:</strong> This tool provides an AI-based assessment and 
        should not be the sole factor in determining news authenticity.
    </div>
    """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #9ca3af; font-size: 0.9rem;'>"
        "Built with ❤️ using Streamlit, scikit-learn & TextBlob • Version 3.0"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
