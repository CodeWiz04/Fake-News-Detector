import streamlit as st
import pandas as pd
import numpy as np
import nltk
import string
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ----------------- SETUP -----------------
nltk.download('stopwords', quiet=True)

class EnhancedFakeNewsDetector:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.ps = PorterStemmer()
        self.tfidf = None
        self.model = None
        self.feature_names = None
        
    def extract_features(self, text):
        """Extract additional features beyond just text"""
        features = {}
        
        # Text length features
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        
        # Punctuation features
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['caps_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        
        # Specific patterns that might indicate fake news
        fake_indicators = ['breaking', 'shocking', 'unbelievable', 'you won\'t believe', 
                          'must see', 'viral', 'exposed', 'secret', 'hidden truth']
        features['fake_indicator_count'] = sum(1 for indicator in fake_indicators 
                                             if indicator.lower() in text.lower())
        
        # Credibility indicators
        credible_sources = ['reuters', 'bbc', 'associated press', 'ministry', 'government',
                           'official', 'spokesperson', 'according to', 'confirmed']
        features['credible_indicator_count'] = sum(1 for indicator in credible_sources 
                                                 if indicator.lower() in text.lower())
        
        return features
    
    def preprocess_text(self, text):
        """Enhanced text preprocessing"""
        if pd.isna(text) or text == '':
            return ''
            
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = ' '.join([word for word in text.split() if word not in self.stop_words])
        text = ' '.join([self.ps.stem(word) for word in text.split()])
        
        return text.strip()
    
    def train(self, df):
        """Train the enhanced model"""
        # Handle missing values
        df = df.dropna(subset=['text'])
        
        # Preprocess text
        df['processed_text'] = df['text'].apply(self.preprocess_text)
        df = df[df['processed_text'].str.len() > 0]
        
        # Extract additional features
        feature_data = []
        for text in df['text']:
            feature_data.append(self.extract_features(text))
        
        feature_df = pd.DataFrame(feature_data)
        
        # Prepare data
        X_text = df['processed_text']
        X_features = feature_df
        y = df['label']
        
        # Split data
        X_text_train, X_text_test, X_features_train, X_features_test, y_train, y_test = train_test_split(
            X_text, X_features, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # TF-IDF with better parameters
        self.tfidf = TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        X_text_train_tfidf = self.tfidf.fit_transform(X_text_train)
        X_text_test_tfidf = self.tfidf.transform(X_text_test)
        
        # Combine text features with additional features
        X_train_combined = hstack([X_text_train_tfidf, X_features_train.values])
        X_test_combined = hstack([X_text_test_tfidf, X_features_test.values])
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train_combined, y_train)
        self.feature_names = X_features.columns.tolist()
        
        # Evaluate model
        y_pred = self.model.predict(X_test_combined)
        accuracy = accuracy_score(y_test, y_pred)
        
        return accuracy
    
    def predict(self, text):
        """Predict if news is real or fake with enhanced features"""
        if not self.model or not self.tfidf:
            raise ValueError("Model not trained yet!")
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        # Extract features
        features = self.extract_features(text)
        feature_array = np.array([features[col] for col in self.feature_names]).reshape(1, -1)
        
        # Vectorize text
        text_vector = self.tfidf.transform([processed_text])
        
        # Combine features
        combined_features = hstack([text_vector, feature_array])
        
        # Predict
        prediction = self.model.predict(combined_features)[0]
        probability = self.model.predict_proba(combined_features)[0]
        
        # Get explanation
        explanation = self.explain_prediction(text, features)
        
        if prediction == 1:
            result = "REAL"
            confidence = probability[1] * 100
        else:
            result = "FAKE"
            confidence = probability[0] * 100
        
        return result, confidence, explanation
    
    def explain_prediction(self, text, features):
        """Provide explanation for the prediction"""
        explanation = []
        
        if features['credible_indicator_count'] > 0:
            explanation.append(f"✅ Contains {features['credible_indicator_count']} credibility indicators")
        
        if features['fake_indicator_count'] > 0:
            explanation.append(f"⚠️ Contains {features['fake_indicator_count']} potential fake news indicators")
        
        if features['word_count'] < 50:
            explanation.append("⚠️ Very short text - might lack sufficient information")
        elif features['word_count'] > 1000:
            explanation.append("✅ Comprehensive length article")
        
        if features['caps_ratio'] > 0.1:
            explanation.append("⚠️ High ratio of capital letters")
        
        return explanation

# ----------------- STREAMLIT APP -----------------
@st.cache_data
def load_and_train_model():
    """Load data and train model"""
    try:
        true_df = pd.read_csv("True.csv")
        fake_df = pd.read_csv("Fake.csv")
        true_df["label"] = 1
        fake_df["label"] = 0
        df = pd.concat([true_df, fake_df], ignore_index=True)
        
        detector = EnhancedFakeNewsDetector()
        accuracy = detector.train(df)
        
        return detector, accuracy, len(true_df), len(fake_df)
    except FileNotFoundError:
        st.error("CSV files not found. Please ensure True.csv and Fake.csv are in the directory.")
        return None, None, None, None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None, None

# Load model
detector, accuracy, true_count, fake_count = load_and_train_model()
if detector is None:
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="expanded"
)

# CSS Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

body {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    background-attachment: fixed;
    font-family: 'Inter', sans-serif;
}

.stApp {
    padding-top: 0 !important;
}

.main-container {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(15px);
    border-radius: 20px;
    padding: 2rem;
    max-width: 1000px;
    margin: auto;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    border: 1px solid rgba(255,255,255,0.1);
}

.header {
    text-align: center;
    padding: 1.5rem 0;
    margin-bottom: 2rem;
}

.main-title {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ffffff, #f0f9ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
    text-shadow: 0 4px 8px rgba(0,0,0,0.3);
}

.sub-text {
    font-size: 1.2rem;
    color: rgba(255,255,255,0.9);
    margin-bottom: 1rem;
    font-weight: 300;
}

.feature-highlight {
    background: rgba(255,255,255,0.1);
    padding: 1rem;
    border-radius: 12px;
    margin: 1rem 0;
    border-left: 4px solid #60a5fa;
}

.stTextArea>div>div>textarea {
    border-radius: 15px;
    padding: 1rem;
    font-size: 1rem;
    background: rgba(15, 23, 42, 0.8);
    color: white;
    border: 2px solid rgba(255,255,255,0.1);
    min-height: 200px;
}

.stTextArea>div>div>textarea:focus {
    border-color: #60a5fa;
    box-shadow: 0 0 20px rgba(96, 165, 250, 0.3);
}

.stButton>button {
    background: linear-gradient(135deg, #3b82f6, #1d4ed8);
    color: white;
    border: none;
    border-radius: 15px;
    padding: 0.8rem 2rem;
    font-size: 1.1rem;
    font-weight: 600;
    width: 100%;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4);
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.6);
}

.result-card {
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin-top: 2rem;
    font-size: 1.1rem;
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.2);
}

.real-news {
    background: rgba(34, 197, 94, 0.2);
    border-left: 6px solid #22c55e;
    box-shadow: 0 8px 32px rgba(34, 197, 94, 0.3);
}

.fake-news {
    background: rgba(239, 68, 68, 0.2);
    border-left: 6px solid #ef4444;
    box-shadow: 0 8px 32px rgba(239, 68, 68, 0.3);
}

.confidence-meter {
    width: 100%;
    height: 25px;
    background: rgba(255,255,255,0.1);
    border-radius: 15px;
    overflow: hidden;
    margin: 1rem 0;
    position: relative;
}

.confidence-fill {
    height: 100%;
    border-radius: 15px;
    transition: width 1s ease-in-out;
    background: linear-gradient(90deg, #10b981, #059669);
}

.confidence-text {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    color: white;
    font-weight: 600;
    text-shadow: 0 2px 4px rgba(0,0,0,0.5);
}

.explanation-box {
    background: rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1rem;
    margin-top: 1rem;
    text-align: left;
}

.stat-card {
    background: rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    margin: 0.5rem 0;
}

.stat-number {
    font-size: 1.5rem;
    font-weight: 700;
    color: #60a5fa;
}

.footer {
    text-align: center;
    font-size: 0.9rem;
    padding-top: 2rem;
    color: rgba(255, 255, 255, 0.7);
    border-top: 1px solid rgba(255,255,255,0.1);
    margin-top: 2rem;
}

.pulse {
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0% { opacity: 1; }
    50% { opacity: 0.7; }
    100% { opacity: 1; }
}
</style>
""", unsafe_allow_html=True)

# Main container
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# Header
st.markdown("""
<div class="header">
    <h1 class="main-title">📰 Fake News Detective</h1>
    <p class="sub-text">Advanced AI-powered news authenticity analyzer</p>
    <div class="feature-highlight">
        🚀 Powered by Random Forest ML • 🔍 Multi-feature Analysis • ⚡ Real-time Detection
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar with model info
st.sidebar.markdown("### 📊 Model Statistics")
if accuracy:
    st.sidebar.metric("Model Accuracy", f"{accuracy:.2%}")
if true_count and fake_count:
    st.sidebar.metric("Training Articles", f"{true_count + fake_count:,}")
    st.sidebar.write(f"**Real News:** {true_count:,}")
    st.sidebar.write(f"**Fake News:** {fake_count:,}")

st.sidebar.markdown("### 🔍 Analysis Features")
st.sidebar.markdown("""
- **Text Analysis**: TF-IDF with n-grams
- **Length Metrics**: Character, word, sentence count
- **Credibility Indicators**: Source mentions
- **Fake News Patterns**: Sensational language
- **Writing Style**: Punctuation, capitalization
""")

# Main form
st.markdown("### 📝 Enter News Article for Analysis")

with st.form("news_analysis_form", clear_on_submit=False):
    col1, col2 = st.columns(2)
    with col1:
        news_title = st.text_input("🏷️ News Title", placeholder="Enter the headline...")
    with col2:
        news_source = st.text_input("📺 Source", placeholder="e.g., BBC, CNN, Unknown...")
    
    news_content = st.text_area(
        "📄 News Content", 
        placeholder="Paste the full news article content here...\n\nExample: Pakistan and China have signed a Memorandum of Understanding to enhance cooperation in agriculture. The agreement aims to improve crop yields and agricultural technologies under the China-Pakistan Economic Corridor (CPEC) initiative.",
        height=250
    )
    
    submitted = st.form_submit_button("🔍 Analyze News", use_container_width=True)

# Results section
if submitted:
    if not news_content.strip():
        st.error("⚠️ Please enter news content to analyze.")
    else:
        with st.spinner("🤖 AI is analyzing the news article..."):
            try:
                # Combine title and content for analysis
                full_text = f"{news_title} {news_content}" if news_title else news_content
                
                # Get prediction
                result, confidence, explanation = detector.predict(full_text)
                
                # Display results with animation
                if result == "REAL":
                    st.markdown(f"""
                        <div class="result-card real-news">
                            <h2>✅ REAL NEWS DETECTED</h2>
                            <p><strong>Article:</strong> {news_title if news_title else 'Untitled'}</p>
                            <p><strong>Source:</strong> {news_source if news_source else 'Not specified'}</p>
                            
                            
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                        <div class="result-card fake-news">
                            <h2>❌ FAKE NEWS DETECTED</h2>
                            <p><strong>Article:</strong> {news_title if news_title else 'Untitled'}</p>
                            <p><strong>Source:</strong> {news_source if news_source else 'Not specified'}</p>
                            
                           
                        </div>
                    """, unsafe_allow_html=True)
                
                # Show explanation
                if explanation:
                    st.markdown("""
                        <div class="explanation-box">
                            <h4>🔍 Analysis Explanation:</h4>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    for exp in explanation:
                        st.markdown(f"• {exp}")
                
                # Additional metrics
                features = detector.extract_features(full_text)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                        <div class="stat-card">
                            <div class="stat-number">{features['word_count']}</div>
                            <div>Words</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                        <div class="stat-card">
                            <div class="stat-number">{features['sentence_count']}</div>
                            <div>Sentences</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                        <div class="stat-card">
                            <div class="stat-number">{features['credible_indicator_count']}</div>
                            <div>Credible Indicators</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                        <div class="stat-card">
                            <div class="stat-number">{features['fake_indicator_count']}</div>
                            <div>Risk Indicators</div>
                        </div>
                    """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Analysis failed: {str(e)}")

# Footer
st.markdown("""
<div class="footer">
    <p>🛡️ Fake News Detective © 2025 | Protecting Information Integrity with AI</p>
    <p>⚠️ This tool provides predictions based on patterns in training data. Always verify important news from multiple reliable sources.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)