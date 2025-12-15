"""
Gradio web interface for clickbait headline detection.
"""

import os
import sys
import gradio as gr
import pandas as pd
import numpy as np
import torch

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils import load_config, set_seed
from src.baseline_model import BaselineClickbaitDetector
from src.neural_model import NeuralClickbaitDetector
from src.feature_extraction import StylisticFeatureExtractor


class ClickbaitDetectorApp:
    """
    Gradio application for clickbait detection.
    """

    def __init__(self, config_path="config.yaml"):
        """
        Initialize the application.

        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = load_config(config_path)
        set_seed(self.config['random_seed'])

        # Initialize feature extractor
        self.feature_extractor = StylisticFeatureExtractor(self.config)

        # Load models
        self.baseline_model = None
        self.neural_model = None

        self._load_models()

    def _load_models(self):
        """Load trained models."""
        try:
            # Load baseline model
            baseline_path = os.path.join(self.config['paths']['models_dir'], 'baseline_lr.pkl')
            if os.path.exists(baseline_path):
                self.baseline_model = BaselineClickbaitDetector(self.config)
                self.baseline_model.load(baseline_path)
                print("✓ Baseline model loaded")
            else:
                print("✗ Baseline model not found. Train the model first.")

            # Load neural model
            neural_path = os.path.join(self.config['paths']['models_dir'], 'neural_model')
            if os.path.exists(neural_path):
                self.neural_model = NeuralClickbaitDetector(self.config)
                self.neural_model.load(neural_path)
                print("✓ Neural model loaded")
            else:
                print("✗ Neural model not found. Train the model first.")

        except Exception as e:
            print(f"Error loading models: {e}")

    def predict_single(self, headline: str, model_choice: str) -> tuple:
        """
        Predict clickbait for a single headline.

        Args:
            headline: Input headline text
            model_choice: Which model to use ("Baseline" or "Neural" or "Both")

        Returns:
            Tuple of (prediction_text, confidence_text, details_html)
        """
        if not headline or headline.strip() == "":
            return "Please enter a headline", "", ""

        headline = headline.strip()

        results = {}

        # Baseline prediction
        if model_choice in ["Baseline (Logistic Regression)", "Both"] and self.baseline_model is not None:
            features = self.feature_extractor.extract_features_batch([headline])
            pred = self.baseline_model.predict(features)[0]
            proba = self.baseline_model.predict_proba(features)[0]

            results['baseline'] = {
                'prediction': 'Clickbait' if pred == 1 else 'Legitimate',
                'confidence': float(proba[1]) if pred == 1 else float(proba[0]),
                'clickbait_prob': float(proba[1]),
                'legitimate_prob': float(proba[0])
            }

        # Neural prediction
        if model_choice in ["Neural (DistilBERT)", "Both"] and self.neural_model is not None:
            pred = self.neural_model.predict(np.array([headline]))[0]
            proba = self.neural_model.predict_proba(np.array([headline]))[0]

            results['neural'] = {
                'prediction': 'Clickbait' if pred == 1 else 'Legitimate',
                'confidence': float(proba[1]) if pred == 1 else float(proba[0]),
                'clickbait_prob': float(proba[1]),
                'legitimate_prob': float(proba[0])
            }

        # Format output
        if len(results) == 0:
            return "No models available", "", ""

        # Create prediction text
        prediction_lines = []
        for model_name, result in results.items():
            model_display = "Baseline" if model_name == "baseline" else "Neural"
            prediction_lines.append(
                f"**{model_display}**: {result['prediction']} "
                f"({result['confidence']*100:.1f}% confidence)"
            )

        prediction_text = "\n\n".join(prediction_lines)

        # Create confidence breakdown
        confidence_text = "### Probability Breakdown:\n\n"
        for model_name, result in results.items():
            model_display = "Baseline" if model_name == "baseline" else "Neural"
            confidence_text += f"**{model_display}**:\n"
            confidence_text += f"- Clickbait: {result['clickbait_prob']*100:.2f}%\n"
            confidence_text += f"- Legitimate: {result['legitimate_prob']*100:.2f}%\n\n"

        # Extract and display key features (for baseline)
        details_html = ""
        if 'baseline' in results:
            features = self.feature_extractor.extract_all_features(headline)

            details_html = "<div style='padding: 10px; background-color: #f5f5f5; border-radius: 5px;'>"
            details_html += "<h3>Stylistic Features Analysis:</h3>"
            details_html += "<ul>"

            # Highlight interesting features
            if features['exclamation_count'] > 0:
                details_html += f"<li>Contains {features['exclamation_count']} exclamation mark(s)</li>"

            if features['has_question_word']:
                details_html += f"<li>Contains question words</li>"

            if features['has_clickbait_keyword']:
                details_html += f"<li>Contains {features['clickbait_keyword_count']} clickbait keyword(s)</li>"

            if features['has_personal_pronoun']:
                details_html += f"<li>Contains personal pronouns (you, your, etc.)</li>"

            if features['leading_number'] > 0:
                details_html += f"<li>Starts with number: {features['leading_number']}</li>"

            if features['emotional_word_count'] > 0:
                details_html += f"<li>Contains {features['emotional_word_count']} emotional word(s)</li>"

            details_html += f"<li>Word count: {features['word_count']}</li>"
            details_html += f"<li>Character length: {features['char_length']}</li>"

            details_html += "</ul></div>"

        return prediction_text, confidence_text, details_html

    def predict_batch(self, file) -> pd.DataFrame:
        """
        Predict clickbait for a batch of headlines from CSV.

        Args:
            file: Uploaded CSV file with 'headline' column

        Returns:
            DataFrame with predictions
        """
        if file is None:
            return pd.DataFrame({"Error": ["Please upload a CSV file"]})

        try:
            df = pd.read_csv(file.name)

            if 'headline' not in df.columns:
                return pd.DataFrame({"Error": ["CSV must contain 'headline' column"]})

            headlines = df['headline'].values

            # Get predictions from both models if available
            if self.baseline_model is not None:
                features = self.feature_extractor.extract_features_batch(headlines)
                baseline_preds = self.baseline_model.predict(features)
                baseline_proba = self.baseline_model.predict_proba(features)[:, 1]
                df['baseline_prediction'] = ['Clickbait' if p == 1 else 'Legitimate' for p in baseline_preds]
                df['baseline_confidence'] = [f"{p*100:.1f}%" for p in baseline_proba]

            if self.neural_model is not None:
                neural_preds = self.neural_model.predict(headlines)
                neural_proba = self.neural_model.predict_proba(headlines)[:, 1]
                df['neural_prediction'] = ['Clickbait' if p == 1 else 'Legitimate' for p in neural_preds]
                df['neural_confidence'] = [f"{p*100:.1f}%" for p in neural_proba]

            return df

        except Exception as e:
            return pd.DataFrame({"Error": [str(e)]})


def create_interface(config_path="config.yaml"):
    """
    Create Gradio interface.

    Args:
        config_path: Path to configuration file

    Returns:
        Gradio Blocks interface
    """
    app = ClickbaitDetectorApp(config_path)

    # Custom CSS
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .output-text {
        font-size: 18px;
        font-weight: bold;
    }
    """

    with gr.Blocks(css=custom_css, title="Clickbait Headline Detector") as demo:
        gr.Markdown(
            """
            # 🎯 Clickbait Headline Detector

            An NLP system that classifies news headlines as **Clickbait** or **Legitimate** using machine learning.

            This tool uses two models:
            - **Baseline Model**: Logistic Regression with stylistic features (punctuation, capitalization, linguistic patterns)
            - **Neural Model**: DistilBERT transformer for semantic understanding
            """
        )

        with gr.Tabs():
            # Single prediction tab
            with gr.Tab("Single Headline"):
                with gr.Row():
                    with gr.Column(scale=2):
                        headline_input = gr.Textbox(
                            label="Enter a headline",
                            placeholder="Type or paste a headline here...",
                            lines=3
                        )

                        model_choice = gr.Radio(
                            choices=[
                                "Baseline (Logistic Regression)",
                                "Neural (DistilBERT)",
                                "Both"
                            ],
                            value="Both",
                            label="Select Model"
                        )

                        predict_button = gr.Button("Analyze Headline", variant="primary")

                    with gr.Column(scale=3):
                        prediction_output = gr.Markdown(label="Prediction")
                        confidence_output = gr.Markdown(label="Confidence")

                features_output = gr.HTML(label="Feature Analysis")

                predict_button.click(
                    fn=app.predict_single,
                    inputs=[headline_input, model_choice],
                    outputs=[prediction_output, confidence_output, features_output]
                )

                # Example headlines
                gr.Examples(
                    examples=[
                        ["You Won't Believe What This Celebrity Did Next!", "Both"],
                        ["Federal Reserve Announces Interest Rate Decision", "Both"],
                        ["10 Shocking Facts That Will Change Your Life Forever", "Both"],
                        ["New Study Reveals Link Between Diet and Heart Disease", "Both"],
                        ["This Simple Trick Will Save You Thousands", "Both"],
                        ["Congress Passes Infrastructure Bill", "Both"],
                    ],
                    inputs=[headline_input, model_choice]
                )

            # Batch prediction tab
            with gr.Tab("Batch Processing"):
                gr.Markdown(
                    """
                    Upload a CSV file with a column named 'headline' to analyze multiple headlines at once.

                    The tool will add prediction columns for each model.
                    """
                )

                file_input = gr.File(label="Upload CSV File")
                batch_button = gr.Button("Analyze Batch", variant="primary")
                batch_output = gr.Dataframe(label="Results")

                batch_button.click(
                    fn=app.predict_batch,
                    inputs=file_input,
                    outputs=batch_output
                )

            # About tab
            with gr.Tab("About"):
                gr.Markdown(
                    """
                    ## About This Project

                    This is a comprehensive NLP project for detecting clickbait headlines.

                    ### What is Clickbait?

                    Clickbait refers to sensationalized headlines designed to attract clicks through:
                    - Emotional manipulation
                    - Curiosity gaps ("You won't believe...")
                    - Misleading or exaggerated claims
                    - Listicles with shocking numbers

                    ### Models

                    **Baseline Model (Logistic Regression)**:
                    - Uses hand-crafted stylistic features
                    - Analyzes punctuation, capitalization, word patterns
                    - Fast and interpretable

                    **Neural Model (DistilBERT)**:
                    - Pre-trained transformer fine-tuned on clickbait data
                    - Understands semantic meaning and context
                    - Higher accuracy but more computationally intensive

                    ### Features Analyzed

                    The baseline model examines:
                    - **Punctuation**: Excessive exclamation marks, question marks
                    - **Capitalization**: ALL CAPS words, title case patterns
                    - **Lexical**: Word count, numbers, article structure
                    - **Linguistic**: Parts of speech, pronouns, superlatives
                    - **Patterns**: Known clickbait phrases and keywords

                    ### Academic Context

                    This project was developed for MSML641 - Natural Language Processing.
                    It demonstrates:
                    - Feature engineering for text classification
                    - Comparative evaluation of traditional ML vs. deep learning
                    - Error analysis and model interpretation
                    - Ethical considerations in content classification

                    ---

                    **Note**: This is an academic project. Results should be interpreted as demonstrations
                    of NLP techniques rather than production-ready classification.
                    """
                )

        gr.Markdown(
            """
            ---

            **MSML641 NLP Final Project** | Clickbait Headline Detector
            """
        )

    return demo


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Launch Gradio interface for clickbait detection")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--share", action="store_true", help="Create public link")
    parser.add_argument("--port", type=int, default=7860, help="Port to run on")

    args = parser.parse_args()

    # Create and launch interface
    demo = create_interface(args.config)
    demo.launch(share=args.share, server_port=args.port)
