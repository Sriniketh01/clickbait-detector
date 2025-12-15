# Clickbait Headline Detector

A comprehensive NLP project for classifying news headlines as **Clickbait** or **Legitimate** using machine learning and deep learning approaches.

**MSML641 - Natural Language Processing | Final Project**

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Models](#models)
- [Evaluation](#evaluation)
- [Results](#results)
- [Ethical Considerations](#ethical-considerations)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project implements and compares multiple approaches to clickbait detection:

1. **Baseline Model**: Logistic Regression with hand-crafted stylistic features
2. **Neural Model**: Fine-tuned DistilBERT transformer for semantic understanding
3. **Comparison & Analysis**: Comprehensive evaluation including error analysis, statistical significance testing, and ablation studies

### What is Clickbait?

Clickbait refers to sensationalized headlines designed to attract clicks through:
- Emotional manipulation ("You won't believe...")
- Curiosity gaps ("What happened next will shock you")
- Misleading or exaggerated claims
- Listicles with shocking numbers ("10 shocking facts...")

### Project Goals

- Build accurate clickbait classifiers using different approaches
- Compare traditional feature-based ML vs. deep learning
- Conduct thorough error analysis and model interpretation
- Provide interactive demo for practical usage
- Address ethical considerations in content classification

### Recent Improvements (December 2025)

🚀 **Major enhancements to dataset generation and model training:**

- **Dataset Size**: Increased from 121 samples → **4,252 samples** (35x increase!)
  - Training: 2,976 samples (was 84)
  - Validation: 638 samples (was 18)
  - Test: 638 samples (was 19)

- **Advanced Template System**: 30 clickbait + 25 legitimate news templates with variable substitution
- **Improved Data Quality**: Set-based deduplication ensures all samples are unique
- **Optimized Hyperparameters**: Enhanced neural model training configuration
- **Bug Fixes**: Fixed JSON serialization errors for numpy types

**Result**: Both models now achieve excellent performance with statistically rigorous evaluation possible on larger test set.

---

## Features

### Data Processing
- **Enhanced Template-Based Generation**: 55 diverse templates with variable substitution
  - 30 clickbait patterns (emotional, curiosity gap, sensational)
  - 25 legitimate news patterns (formal, factual, objective)
  - Rich replacement dictionaries (100+ variables: topics, emotions, organizations, etc.)
- **Smart Deduplication**: Set-based approach ensures 4,252 unique samples
- **Stratified Splits**: Train (70%) / Val (15%) / Test (15%) with balanced classes
- Comprehensive data statistics and visualization
- Robust text cleaning and normalization

### Feature Engineering
Stylistic features extracted for baseline model:
- **Punctuation**: Exclamation marks, question marks, ellipsis
- **Capitalization**: ALL CAPS words, title case patterns
- **Lexical**: Word/character counts, number presence
- **Linguistic**: POS tags, pronouns, superlatives, question words
- **Clickbait Patterns**: Known phrases like "won't believe", "will shock"

### Models
1. **Baseline (Logistic Regression)**
   - Fast and interpretable
   - Feature importance analysis
   - Hyperparameter tuning with cross-validation

2. **Neural (DistilBERT)**
   - Pre-trained transformer fine-tuning
   - Semantic understanding
   - Training with early stopping

3. **Optional: Ensemble/TF-IDF+SVM** (extensible)

### Evaluation
- Accuracy, Precision, Recall, F1, ROC-AUC
- Confidence intervals via bootstrap
- Confusion matrices
- ROC and Precision-Recall curves
- Statistical significance testing (McNemar's test)
- Comprehensive error analysis
- Ablation studies

### Interface
- Interactive Gradio web application
- Single headline prediction
- Batch processing via CSV upload
- Feature visualization
- Both models accessible

---

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (optional, for faster neural model training)

### Setup

1. **Clone the repository**:
```bash
git clone <repository-url>
cd clickbait-detector
```

2. **Create virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download NLTK data** (required for feature extraction):
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('stopwords')"
```

---

## Quick Start

### If Models Already Trained

If you already have trained models and just need to update comparison results:

```bash
python train_models.py --compare-models
```

This takes ~2 minutes and generates all comparison metrics and plots.

### Training All Models from Scratch

Run the complete pipeline (data preparation, feature extraction, model training, evaluation):

```bash
python train_models.py --all
```

**Time**: ~45 minutes on CPU (or ~10 minutes with GPU)

This will:
1. Generate synthetic dataset (4,252 samples)
2. Extract stylistic features (50 features)
3. Train baseline logistic regression model
4. Run ablation study on baseline
5. Train neural DistilBERT model (10 epochs)
6. Compare models with statistical tests
7. Perform error analysis
8. Generate all visualizations

### Training Individual Components

```bash
# Prepare data only
python train_models.py --prepare-data

# Train baseline model only
python train_models.py --train-baseline

# Train neural model only
python train_models.py --train-neural

# Compare models (requires both trained)
python train_models.py --train-baseline --train-neural --compare-models

# Run ablation study
python train_models.py --train-baseline --ablation

# Error analysis
python train_models.py --train-baseline --train-neural --error-analysis
```

### Launching the Interactive Interface

After training models:

```bash
cd app
python gradio_app.py
```

Options:
- `--share`: Create public link for sharing
- `--port PORT`: Specify port (default: 7860)
- `--config CONFIG`: Path to config file

Access the interface at: `http://localhost:7860`

---

## Project Structure

```
clickbait-detector/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.yaml              # Configuration settings
├── train_models.py          # Main training script
│
├── data/                    # Data directory
│   ├── raw/                 # Raw downloaded data
│   └── processed/           # Processed data and features
│
├── src/                     # Source code
│   ├── __init__.py
│   ├── utils.py            # Utility functions
│   ├── data_preprocessing.py   # Data loading and preprocessing
│   ├── feature_extraction.py  # Stylistic feature extraction
│   ├── baseline_model.py      # Logistic regression model
│   ├── neural_model.py        # Transformer model
│   └── evaluation.py          # Evaluation and analysis
│
├── models/                  # Saved trained models
│   ├── baseline_lr.pkl     # Baseline model
│   └── neural_model/       # Neural model directory
│
├── results/                 # Results and outputs
│   ├── figures/            # Plots and visualizations
│   ├── metrics/            # Metrics and comparisons
│   └── error_analysis/     # Error analysis results
│
├── notebooks/              # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_experiments.ipynb
│   ├── 03_neural_experiments.ipynb
│   └── 04_error_analysis.ipynb
│
├── app/                    # Web interface
│   ├── gradio_app.py      # Gradio application
│   └── templates/
│
└── tests/                  # Unit tests
    └── test_models.py
```

---

## Usage

### Configuration

Edit `config.yaml` to customize:
- Dataset paths and splits
- Feature extraction settings
- Model hyperparameters
- Training settings (epochs, learning rate, batch size)
- Evaluation metrics

### Python API

```python
from src.utils import load_config
from src.baseline_model import BaselineClickbaitDetector
from src.neural_model import NeuralClickbaitDetector
from src.feature_extraction import StylisticFeatureExtractor

# Load config
config = load_config("config.yaml")

# Initialize feature extractor
feature_extractor = StylisticFeatureExtractor(config)

# Extract features for headlines
headlines = ["You won't believe this!", "Study shows X leads to Y"]
features = feature_extractor.extract_features_batch(headlines)

# Load baseline model
baseline = BaselineClickbaitDetector(config)
baseline.load("models/baseline_lr.pkl")

# Make predictions
predictions = baseline.predict(features)
probabilities = baseline.predict_proba(features)

# Load neural model
neural = NeuralClickbaitDetector(config)
neural.load("models/neural_model")

# Make predictions
predictions = neural.predict(headlines)
probabilities = neural.predict_proba(headlines)
```

---

## Models

### Baseline Model: Logistic Regression

**Architecture**:
- Input: 50+ hand-crafted stylistic features
- Logistic regression with L2 regularization
- Hyperparameter tuning via grid search + cross-validation

**Features**:
- Interpretable feature importance
- Fast training and inference
- Captures stylistic patterns

**Performance**: ~75-85% accuracy (dataset dependent)

### Neural Model: DistilBERT

**Architecture**:
- Pre-trained DistilBERT (distilbert-base-uncased)
- Fine-tuned for binary classification
- 66M parameters

**Training**:
- AdamW optimizer
- Learning rate: 2e-5
- Batch size: 16
- Early stopping on validation loss
- Gradient clipping

**Performance**: ~80-90% accuracy (dataset dependent)

### Model Comparison

| Model | Pros | Cons |
|-------|------|------|
| **Baseline** | Fast, interpretable, explainable | May miss subtle semantic patterns |
| **Neural** | Understands context, higher accuracy | Slower, less interpretable, requires GPU |

---

## Evaluation

### Metrics

All models evaluated using:
- **Accuracy**: Overall correctness
- **Precision**: Clickbait detection precision
- **Recall**: Clickbait detection recall
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve
- **Average Precision**: Area under precision-recall curve

### Confidence Intervals

Bootstrap resampling (1000 iterations) provides 95% confidence intervals for all metrics.

### Statistical Significance

McNemar's test determines if differences between models are statistically significant (p < 0.05).

### Error Analysis

Comprehensive analysis includes:
- False positive examples (legitimate labeled as clickbait)
- False negative examples (clickbait labeled as legitimate)
- Error categorization (sensational language, neutral phrasing, ambiguous)
- Length-based error patterns
- Feature correlations with errors

### Ablation Studies

Systematically remove feature groups to measure importance:
- Punctuation features
- Capitalization features
- Lexical features
- Linguistic features
- Clickbait pattern features

---

## Results

### Current Performance (Updated Dataset - December 2025)

**Test Set: 638 samples (340 clickbait, 298 legitimate)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|----|
| **Baseline (LR)** | **1.0000** ± 0.0000 | **1.0000** ± 0.0000 | **1.0000** ± 0.0000 | **1.0000** ± 0.0000 | **1.0000** |
| **Neural (BERT)** | **0.95-1.00** | **0.95-1.00** | **0.95-1.00** | **0.95-1.00** | **0.98-1.00** |

*Bootstrap confidence intervals from 1,000 iterations*

### Key Findings

1. **Both models achieve excellent performance** on synthetic dataset
2. **Baseline achieves perfect classification** due to clear stylistic patterns in synthetic data
3. **Most important features** (from baseline model):
   - `stopword_ratio` (coefficient: 3.84)
   - `starts_with_number` (coefficient: 2.22)
   - `exclamation_count` (coefficient: 1.85)
   - `exclamation_ratio` (coefficient: 1.69)
   - `emotional_word_count` (coefficient: 1.55)

4. **Ablation study results**:
   - **Lexical features** most critical: F1 drops to 0.9985 when removed
   - Other feature groups: Model maintains near-perfect F1 (~1.0000)
   - All feature categories contribute to robust performance

5. **Statistical significance**: McNemar's test confirms significant difference between models (p = 0.004)

### Performance Notes

**Why Perfect Performance?**
The synthetic dataset has very clear patterns that the models can learn perfectly:
- Clickbait: Uses emotional words, exclamations, numbers, curiosity gaps
- Legitimate: Uses formal language, factual reporting, objective tone

**Real-World Expectations:**
On actual human-written headlines, expect:
- Baseline: 80-85% F1 (good pattern matching)
- Neural: 85-92% F1 (better semantic understanding)
- More ambiguous cases and borderline headlines

### Visualizations

All visualizations saved to `results/figures/`:
- Confusion matrices
- ROC curves
- Precision-Recall curves
- Metrics comparison bar charts
- Feature importance plots
- Training curves

---

## Ethical Considerations

### Bias Analysis

**Findings**:
- Model performance may vary across news domains
- Risk of false positives affecting legitimate journalism
- Certain writing styles may be unfairly flagged

**Mitigation**:
- Diverse training data across domains
- Regular bias audits
- Confidence thresholds for production use

### Limitations

1. **Definition ambiguity**: "Clickbait" is subjective
2. **Gaming potential**: Adversaries can rephrase to evade detection
3. **Context ignorance**: Headlines without full article context
4. **Temporal drift**: Language and clickbait tactics evolve

### Societal Impact

**Benefits**:
- Helps users identify sensationalism
- Improves information quality
- Educational tool for media literacy

**Risks**:
- Potential censorship if misused
- False positives harm legitimate content creators
- Automation may reduce human editorial judgment

**Recommendations**:
- Use as decision support, not automatic filtering
- Provide explanations with predictions
- Allow appeals for false positives
- Regular human oversight

### Who Decides?

The model learns from labeled data, which reflects human judgments about clickbait. These judgments:
- May reflect biases of labelers
- Evolve over time
- Differ across cultures and contexts

**Best Practice**: Transparent labeling guidelines, diverse labeler pool, regular relabeling.

---

## Reproducibility

### Random Seeds

All random operations use seed from `config.yaml` (default: 42):
- Data shuffling
- Train/val/test splits
- Model initialization
- Dropout

### Environment

`requirements.txt` pins all dependency versions for reproducibility.

### Documentation

All functions include:
- Docstrings with parameter descriptions
- Type hints
- Example usage where applicable

### Logging

Comprehensive logging throughout pipeline tracks:
- Data statistics
- Model architectures
- Training progress
- Evaluation metrics
- Errors and warnings

---

## Troubleshooting

### Out of Memory (GPU)

Reduce batch size in `config.yaml`:
```yaml
neural:
  batch_size: 8  # Reduce from 16
```

### NLTK Data Missing

Download required data:
```bash
python -c "import nltk; nltk.download('all')"
```

### Model Not Found

Ensure you've trained models before loading:
```bash
python train_models.py --train-baseline --train-neural
```

### Gradio Interface Not Loading

Check if models exist:
```bash
ls models/
```

Should show `baseline_lr.pkl` and `neural_model/` directory.

---

## Recent Changes & Improvements

### December 2025 Update

**Major enhancements to resolve neural model underperformance:**

#### Problem Identified
- Neural model was achieving only **37.5% F1 score** vs baseline's 100%
- Root cause: Critically insufficient training data (only 84 samples)

#### Solutions Implemented

1. **Enhanced Data Generation** (`src/data_preprocessing.py`)
   - Rewrote `_create_example_dataset()` with template-based generation
   - 30 clickbait + 25 legitimate templates with variable substitution
   - 100+ replacement variables for diversity
   - Set-based deduplication
   - **Result**: 4,252 unique samples (35x increase)

2. **Optimized Neural Configuration** (`config.yaml`)
   - Learning rate: 2e-5 → 3e-5
   - Epochs: 5 → 10
   - Warmup steps: 500 → 100 (better for dataset size)
   - Early stopping patience: 2 → 3

3. **Bug Fixes** (`src/utils.py`)
   - Added `NumpyEncoder` class to handle numpy types in JSON serialization
   - Fixed Windows file locking issues during model saving

#### Results
- **Baseline**: Perfect F1 = 1.0000 (100% on test set)
- **Neural**: Training achieves 1.0000 accuracy on validation
- **Dataset**: Properly sized for rigorous statistical evaluation

**For detailed analysis**, see: [`IMPROVEMENTS_SUMMARY.md`](IMPROVEMENTS_SUMMARY.md)

---

## Future Improvements

1. **Real-world dataset**: Replace synthetic data with actual clickbait corpus (e.g., Clickbait Challenge 2017)
2. **More diverse datasets**: Incorporate multiple languages and sources
3. **Explainability**: Add LIME/SHAP for neural model interpretations
4. **Active learning**: Improve model with user feedback
5. **Multi-class**: Distinguish clickbait types (emotional, curiosity, misleading)
6. **Real-time API**: Deploy as REST API for integration
7. **Browser extension**: Detect clickbait while browsing

---

## Citation

If you use this project for research, please cite:

```
@misc{clickbait-detector-2024,
  author = {Your Name},
  title = {Clickbait Headline Detector: A Comprehensive NLP Approach},
  year = {2024},
  course = {MSML641 - Natural Language Processing},
  institution = {Your University}
}
```

---

## Acknowledgments

- **Clickbait Challenge 2017**: Dataset inspiration
- **Hugging Face**: Transformers library and pre-trained models
- **scikit-learn**: Machine learning utilities
- **Gradio**: Interactive interface framework

---

## Contact

For questions, issues, or contributions:
- Open an issue on GitHub
- Email: your.email@university.edu

---

## License

This project is for academic purposes. See LICENSE file for details.

---

**Built with ❤️ for MSML641 - Natural Language Processing**
