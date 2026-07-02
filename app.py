"""
Streamlit Web Interface for Text Emotion Recognition
Interactive demo for RoBERTa-based emotion classification with explainability
"""

import streamlit as st
import torch
import numpy as np
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from lime.lime_text import LimeTextExplainer
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from io import BytesIO
import base64
import os

# Page configuration
st.set_page_config(
    page_title="Emotion Recognition System",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)
emotion_labels = {
    0: "Positive", 1: "Negative", 2: "Fear/Surprise", 3: "Neutral"
}
# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .emotion-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        font-weight: bold;
        text-align: center;
    }
    .info-box {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        repo_id = "St0Lexy/Emotion_Recoginiton_System"

        tokenizer = tokenizer = AutoTokenizer.from_pretrained(repo_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            repo_id,
            output_attentions=True
        )
        model.to(device)
        model.eval()

        labels = model.config.id2label if hasattr(model.config, "id2label") else emotion_labels

        return model, tokenizer, device, labels

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None

def get_emotion_color(emotion):
    """Get color for each emotion"""
    colors = {
    "Positive":      "#2E8B57",   # sea green
    "Negative":      "#DC143C",   # crimson
    "Fear/Surprise": "#8B008B",   # dark magenta
    "Neutral":       "#A9A9A9"    # gray
    }
    return colors.get(emotion, '#CCCCCC')

emotion_labels = {
    0: "Positive", 1: "Negative", 2: "Fear/Surprise", 3: "Neutral"
}

def predict_emotion(text, model, tokenizer):
    """Make prediction on input text"""
    emotion_labels = {
        0: "Positive", 1: "Negative", 2: "Fear/Surprise", 3: "Neutral"
    }
    
    # Tokenize
    inputs = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=128,
        padding=True
    )
    
    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        attentions = outputs.attentions[-1]
    
    return {
        'emotion': emotion_labels[predicted_class],
        'confidence': float(confidence),
        'probabilities': {emotion_labels[i]: float(p) for i, p in enumerate(probabilities)},
        'attentions': attentions
    }

def visualize_attention(text, attentions, tokenizer):
    """Create attention visualization"""
    # Tokenize to get tokens
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    
    # Get attention scores
    attention_scores = attentions[0].mean(dim=0).mean(dim=0).cpu().numpy()
    
    # Remove padding
    non_pad_indices = (inputs['attention_mask'][0] == 1).cpu().numpy()
    tokens = [t for t, m in zip(tokens, non_pad_indices) if m]
    attention_scores = attention_scores[non_pad_indices]
    
    # Normalize
    attention_scores = (attention_scores - attention_scores.min()) / (
        attention_scores.max() - attention_scores.min() + 1e-10
    )
    
    # Create HTML visualization
    html = "<div style='line-height: 2.5;'>"
    cmap = plt.cm.Reds
    
    for token, score in zip(tokens, attention_scores):
        token_display = token.replace('Ġ', ' ').replace('Ċ', '')
        color = mcolors.rgb2hex(cmap(score))
        html += f"<span style='background-color: {color}; padding: 2px 4px; " \
                f"margin: 2px; border-radius: 3px; display: inline-block;'>{token_display}</span>"
    
    html += "</div>"
    return html

def get_lime_explanation(text, model, tokenizer):
    """Generate LIME explanation"""
    emotion_labels = {
        0: "Positive", 1: "Negative", 2: "Fear/Surprise", 3: "Neutral"
    }
    
    def predict_proba(texts):
        predictions = []
        for t in texts:
            inputs = tokenizer(t, return_tensors='pt', truncation=True, max_length=128)
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
                predictions.append(probs)
        return np.array(predictions)
    
    # Create explainer
    explainer = LimeTextExplainer(class_names=list(emotion_labels.values()))
    
    # Get prediction class
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        pred_class = torch.argmax(outputs.logits, dim=1).item()
    
    # Generate explanation
    explanation = explainer.explain_instance(
        text, predict_proba, num_features=10, num_samples=500, labels=[pred_class]
    )
    
    return explanation.as_list(label=pred_class)

def create_lime_html(text, lime_features):
    """Create HTML visualization for LIME"""
    word_importance = {word.lower(): weight for word, weight in lime_features}
    words = text.split()
    
    html = "<div style='line-height: 2.5;'>"
    max_importance = max(abs(w) for w in word_importance.values()) if word_importance else 1
    
    for word in words:
        word_lower = word.lower().strip('.,!?;:')
        importance = word_importance.get(word_lower, 0)
        
        # Normalize
        norm_importance = abs(importance) / (max_importance + 1e-10)
        
        # Choose color
        if importance > 0:
            cmap = plt.cm.Greens
            color = mcolors.rgb2hex(cmap(0.3 + norm_importance * 0.7))
        elif importance < 0:
            cmap = plt.cm.Reds
            color = mcolors.rgb2hex(cmap(0.3 + norm_importance * 0.7))
        else:
            color = '#f0f0f0'
        
        html += f"<span style='background-color: {color}; padding: 2px 4px; " \
                f"margin: 2px; border-radius: 3px; display: inline-block;'>{word}</span>"
    
    html += "</div>"
    return html

# Main App
def main():
    # Header
    st.markdown("<div class='main-header'>🎭 Text Emotion Recognition System</div>", 
                unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Powered by RoBERTa Transformer with Explainable AI</div>", 
                unsafe_allow_html=True)
    
    # Load model
    model, tokenizer, device, labels = load_model()
    
    if model is None or tokenizer is None:
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This system uses a fine-tuned RoBERTa transformer model to recognize emotions
        in text and provide explanations for its predictions. This version groups
        emotions into 4 broader categories for improved accuracy.
        """)

        st.header("🎯 Emotion Categories") 
        st.write("""  
        - 😊 Positive
        - 😢 Negative
        - 😨 Fear/Surprise
        - 😐 Neutral
        """)

        st.header("📊 Model Information")
        st.write("""
        - **Model**: RoBERTa-base
        - **Parameters**: 125M
        - **Emotions**: 4 classes
        - **Taxonomy**: Positive / Negative / Fear-Surprise / Neutral
        """)

        st.header("🔧 Features")
        st.write("""
        - Real-time emotion detection
        - Confidence scores
        - Attention visualization
        - LIME explanations
        """)
        
        st.header("📝 Example Texts")
        examples = {
            "Positive": "I'm so excited about this amazing opportunity! Life is wonderful!",
            "Negative": "This is absolutely terrible and makes me so angry and disappointed.",
            "Fear/Surprise": "I'm really worried and scared about what might happen.",
            "Neutral": "The meeting is scheduled for tomorrow at 3 PM in the conference room."
        }
        
        for emotion, example in examples.items():
            if st.button(f"{emotion} Example"):
                st.session_state['input_text'] = example
    
    # Main input
    st.header("💬 Enter Your Text")
    
    # Get text from session state or use default
    default_text = st.session_state.get('input_text', '')
    
    user_input = st.text_area(
        "Type or paste your text here:",
        value=default_text,
        height=100,
        placeholder="Enter any text to analyze its emotional content..."
    )
    
    # Analyze button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        analyze_button = st.button("🔍 Analyze Emotion", use_container_width=True)
    
    if analyze_button and user_input:
        with st.spinner("Analyzing emotion..."):
            # Get prediction
            result = predict_emotion(user_input, model, tokenizer)
            
            # Display prediction
            st.header("🎯 Prediction Results")
            
            # Main prediction box
            emotion_color = get_emotion_color(result['emotion'])
            st.markdown(
                f"<div class='emotion-box' style='background-color: {emotion_color};'>"
                f"<h2>Detected Emotion: {result['emotion']}</h2>"
                f"<h3>Confidence: {result['confidence']:.2%}</h3>"
                f"</div>",
                unsafe_allow_html=True
            )
            
            # Probability distribution
            st.subheader("📊 Probability Distribution")
            
            # Create bar chart
            emotions = list(result['probabilities'].keys())
            probs = list(result['probabilities'].values())
            
            fig, ax = plt.subplots(figsize=(10, 5))
            colors = [get_emotion_color(e) for e in emotions]
            bars = ax.barh(emotions, probs, color=colors, alpha=0.7, edgecolor='black')
            ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
            ax.set_xlim(0, 1)
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for bar, prob in zip(bars, probs):
                width = bar.get_width()
                ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                       f'{prob:.2%}', ha='left', va='center', fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Explanations
            st.header("🔍 Model Explanations")
            
            tab1, tab2 = st.tabs(["👁️ Attention Visualization", "🔬 LIME Explanation"])
            
            with tab1:
                st.markdown("""
                <div class='info-box'>
                <b>Attention Visualization</b> shows which words the model focused on 
                during processing. Darker colors indicate higher attention.
                </div>
                """, unsafe_allow_html=True)
                
                attention_html = visualize_attention(
                    user_input, result['attentions'], tokenizer
                )
                st.markdown(attention_html, unsafe_allow_html=True)
            
            with tab2:
                st.markdown("""
                <div class='info-box'>
                <b>LIME Explanation</b> identifies which words influenced the prediction.<br>
                🟢 Green = Supports the predicted emotion<br>
                🔴 Red = Contradicts the predicted emotion
                </div>
                """, unsafe_allow_html=True)
                
                with st.spinner("Generating LIME explanation..."):
                    lime_features = get_lime_explanation(user_input, model, tokenizer)
                    lime_html = create_lime_html(user_input, lime_features)
                    st.markdown(lime_html, unsafe_allow_html=True)
                    
                    # Feature importance chart
                    st.subheader("Feature Importance")
                    features = [f[0] for f in lime_features[:10]]
                    weights = [f[1] for f in lime_features[:10]]
                    colors_lime = ['green' if w > 0 else 'red' for w in weights]
                    
                    fig2, ax2 = plt.subplots(figsize=(10, 5))
                    ax2.barh(features, weights, color=colors_lime, alpha=0.7)
                    ax2.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
                    ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
                    ax2.grid(axis='x', alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig2)
    
    elif analyze_button:
        st.warning("⚠️ Please enter some text to analyze.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #888; padding: 1rem;'>
    <b>Text Emotion Recognition Using RoBERTa</b><br>
    Final Year Project - Computer Science Department<br>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
