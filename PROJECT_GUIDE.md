# Complete Project Guide

**Clickbait Headline Detector - MSML641 NLP Final Project**

This guide provides a complete walkthrough for understanding, using, and extending the project.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Installation Guide](#installation-guide)
3. [Understanding the Code](#understanding-the-code)
4. [Running Experiments](#running-experiments)
5. [Analyzing Results](#analyzing-results)
6. [Presentation Tips](#presentation-tips)
7. [Academic Requirements Checklist](#academic-requirements-checklist)
8. [Troubleshooting](#troubleshooting)

---

## Project Overview

### What This Project Does

This project implements a complete NLP pipeline for detecting clickbait headlines:
1. **Data Collection & Preprocessing**
2. **Feature Engineering** (stylistic features)
3. **Baseline Model** (Logistic Regression)
4. **Advanced Model** (Neural - DistilBERT)
5. **Comprehensive Evaluation** (metrics, significance tests, error analysis)
6. **Ethical Analysis**
7. **Interactive Demo**

### Why This Approach?

- **Comparative Study**: Shows understanding of both traditional ML and deep learning
- **Interpretability**: Baseline model provides explainable features
- **State-of-the-Art**: Neural model demonstrates modern NLP techniques
- **Rigor**: Statistical tests and error analysis show careful methodology
- **Ethics**: Addresses real-world deployment concerns

---

## Installation Guide

### Step 1: Prerequisites

- **Python 3.8+** (check: `python --version`)
- **Git** (optional, for version control)
- **4GB+ RAM** (8GB+ recommended for neural model)
- **GPU** (optional, speeds up neural model training)

### Step 2: Setup

#### Option A: Automated Setup (Recommended)

**Linux/Mac:**
```bash
chmod +x quick_start.sh
./quick_start.sh
```

**Windows:**
```cmd
quick_start.bat
```

#### Option B: Manual Setup

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate it
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('stopwords')"

# 5. Verify setup
python verify_setup.py
```

### Step 3: Verify Installation

```bash
python verify_setup.py
```

Should show all checks passing (✓).

---

## Understanding the Code

### Architecture Overview

```
Input Headline
    │
    ├─→ [Preprocessing] → Clean text
    │
    ├─→ [Feature Extraction] → 50+ stylistic features
    │       │
    │       └─→ [Baseline Model] → Logistic Regression → Prediction
    │
    └─→ [Tokenization] → BERT tokens
            │
            └─→ [Neural Model] → DistilBERT → Prediction
```

### Key Modules

#### 1. `src/utils.py`
**Purpose**: Shared utilities

**Key Functions**:
- `load_config()`: Load YAML configuration
- `set_seed()`: Set random seeds for reproducibility
- `get_device()`: Get PyTorch device (GPU/CPU)

**Usage**:
```python
from src.utils import load_config, set_seed

config = load_config("config.yaml")
set_seed(42)
```

#### 2. `src/data_preprocessing.py`
**Purpose**: Data loading and cleaning

**Key Class**: `DataPreprocessor`

**Methods**:
- `load_raw_data()`: Load dataset
- `clean_headline()`: Clean text
- `preprocess_data()`: Complete pipeline
- `get_data_statistics()`: Dataset stats

**Usage**:
```python
from src.data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor(config)
train_df, val_df, test_df = preprocessor.preprocess_data()
```

#### 3. `src/feature_extraction.py`
**Purpose**: Extract stylistic features

**Key Class**: `StylisticFeatureExtractor`

**Feature Groups**:
- Punctuation: exclamation marks, question marks
- Capitalization: uppercase ratios, ALL CAPS words
- Lexical: word counts, numbers
- Linguistic: POS tags, pronouns
- Patterns: clickbait keywords

**Usage**:
```python
from src.feature_extraction import StylisticFeatureExtractor

extractor = StylisticFeatureExtractor(config)
features = extractor.extract_features_batch(headlines)
```

#### 4. `src/baseline_model.py`
**Purpose**: Logistic Regression classifier

**Key Class**: `BaselineClickbaitDetector`

**Methods**:
- `train()`: Train with hyperparameter tuning
- `predict()`: Make predictions
- `evaluate()`: Calculate metrics
- `get_feature_importance()`: Analyze features

**Usage**:
```python
from src.baseline_model import BaselineClickbaitDetector

model = BaselineClickbaitDetector(config)
model.train(X_train, y_train, X_val, y_val)
predictions = model.predict(X_test)
```

#### 5. `src/neural_model.py`
**Purpose**: DistilBERT classifier

**Key Class**: `NeuralClickbaitDetector`

**Methods**:
- `train()`: Fine-tune transformer
- `predict()`: Make predictions
- `evaluate()`: Calculate metrics

**Usage**:
```python
from src.neural_model import NeuralClickbaitDetector

model = NeuralClickbaitDetector(config)
model.train(X_train, y_train, X_val, y_val)
predictions = model.predict(X_test)
```

#### 6. `src/evaluation.py`
**Purpose**: Comprehensive model evaluation

**Key Classes**:
- `ModelEvaluator`: Compare models, plot curves
- `ErrorAnalyzer`: Detailed error analysis

**Usage**:
```python
from src.evaluation import ModelEvaluator

evaluator = ModelEvaluator(config)
metrics = evaluator.evaluate_model(model, X_test, y_test, "Model Name")
evaluator.plot_confusion_matrix(y_true, y_pred, "Model Name")
```

---

## Running Experiments

### Quick Start

**Run Everything:**
```bash
python train_models.py --all
```

This runs:
1. Data preprocessing
2. Feature extraction
3. Baseline training
4. Neural training
5. Model comparison
6. Error analysis
7. Generates all plots

**Time Estimate**: 15-30 minutes (depends on hardware)

### Step-by-Step

#### 1. Data Preparation
```bash
python train_models.py --prepare-data
```

**What it does**:
- Downloads/creates dataset
- Cleans headlines
- Splits into train/val/test
- Saves to `data/processed/`

#### 2. Feature Extraction
```bash
python train_models.py --extract-features
```

**What it does**:
- Extracts 50+ stylistic features
- Saves to `data/processed/features_*.csv`

#### 3. Train Baseline
```bash
python train_models.py --train-baseline
```

**What it does**:
- Trains Logistic Regression
- Performs hyperparameter tuning
- Evaluates on test set
- Shows feature importance
- Saves to `models/baseline_lr.pkl`

#### 4. Train Neural Model
```bash
python train_models.py --train-neural
```

**What it does**:
- Fine-tunes DistilBERT
- Uses early stopping
- Evaluates on test set
- Saves to `models/neural_model/`

**Note**: This is slow on CPU. Use GPU if available.

#### 5. Compare Models
```bash
python train_models.py --train-baseline --train-neural --compare-models
```

**What it does**:
- Evaluates both models on test set
- Statistical significance test
- Generates comparison plots
- Saves to `results/`

#### 6. Error Analysis
```bash
python train_models.py --train-baseline --train-neural --error-analysis
```

**What it does**:
- Identifies misclassified examples
- Categorizes errors
- Analyzes patterns
- Saves to `results/error_analysis/`

#### 7. Ablation Study
```bash
python train_models.py --train-baseline --ablation
```

**What it does**:
- Removes feature groups systematically
- Measures impact on performance
- Identifies most important features

---

## Analyzing Results

### Where to Find Results

```
results/
├── figures/              # All plots
│   ├── confusion_matrix_baseline.png
│   ├── confusion_matrix_neural.png
│   ├── roc_curves.png
│   ├── precision_recall_curves.png
│   └── metrics_comparison.png
│
├── metrics/              # Numerical results
│   ├── model_comparison.csv
│   ├── significance_test.json
│   └── ablation_results.json
│
└── error_analysis/       # Error analysis
    ├── baseline_error_analysis.json
    └── neural_error_analysis.json
```

### Key Metrics to Report

1. **Accuracy**: Overall correctness
2. **Precision**: Of predicted clickbait, how many are actually clickbait?
3. **Recall**: Of actual clickbait, how many did we catch?
4. **F1 Score**: Harmonic mean (balances precision/recall)
5. **ROC-AUC**: Overall discriminative ability

### Understanding Plots

#### Confusion Matrix
- **True Positives (bottom-right)**: Correctly identified clickbait
- **True Negatives (top-left)**: Correctly identified legitimate
- **False Positives (top-right)**: Legitimate flagged as clickbait
- **False Negatives (bottom-left)**: Missed clickbait

#### ROC Curve
- **Higher = Better**: Curve closer to top-left corner
- **AUC = 0.5**: Random guessing
- **AUC = 1.0**: Perfect classifier

#### Precision-Recall Curve
- **Trade-off**: High precision vs. high recall
- **Average Precision**: Area under curve

---

## Presentation Tips

### For Academic Presentations

#### 1. Problem Definition (2-3 minutes)
- What is clickbait?
- Why is it important to detect?
- Real-world applications

**Slide Content**:
- Definition with examples
- Statistics on clickbait prevalence
- Motivation (user experience, information quality)

#### 2. Methodology (5-7 minutes)

**Dataset**:
- Size, source, class distribution
- Preprocessing steps
- Train/val/test splits

**Models**:
- **Baseline**: Why logistic regression? What features?
- **Neural**: Why BERT? Fine-tuning approach
- Comparison rationale

**Slide Content**:
- Data statistics table
- Feature examples with screenshots
- Model architecture diagrams

#### 3. Experimental Design (3-4 minutes)

**Evaluation Strategy**:
- Metrics chosen and why
- Cross-validation approach
- Statistical significance testing
- Error analysis methodology

**Slide Content**:
- Evaluation metrics table
- Experimental setup flowchart

#### 4. Results (5-7 minutes)

**Quantitative**:
- Performance comparison table
- Plots (confusion matrices, ROC curves)
- Statistical significance

**Qualitative**:
- Error analysis examples
- Feature importance
- Case studies (where each model succeeds/fails)

**Slide Content**:
- Results table with confidence intervals
- Visualizations from `results/figures/`
- Example predictions

#### 5. Analysis & Insights (3-5 minutes)

**Key Findings**:
- Which model performs better and why?
- What features matter most?
- Error patterns and implications

**Ablation Study**:
- Impact of feature groups
- Surprising findings

**Slide Content**:
- Feature importance plot
- Ablation study results
- Interesting error examples

#### 6. Ethical Considerations (2-3 minutes)

**Bias**:
- Domain bias
- Source bias
- Temporal bias

**Limitations**:
- Definition ambiguity
- Context ignorance
- Gaming potential

**Recommendations**:
- Appropriate uses
- Human oversight
- Transparency

**Slide Content**:
- Bias analysis table
- Ethical framework
- Recommendations

#### 7. Demo (3-5 minutes)

**Live Interface**:
- Show Gradio app
- Test example headlines
- Explain feature analysis

**Preparation**:
- Test demo beforehand
- Prepare interesting examples
- Have backup screenshots

#### 8. Conclusion (2 minutes)

**Summary**:
- Achieved goals
- Key contributions
- Lessons learned

**Future Work**:
- Multilingual support
- Real-time deployment
- Improved interpretability

---

## Academic Requirements Checklist

Use this to ensure your project meets all rubric requirements:

### Problem Definition & Motivation (10 points)
- [ ] Clear definition of clickbait
- [ ] Real-world examples
- [ ] Motivation for solving the problem
- [ ] Related work cited

### Methodology (25 points)
- [ ] Dataset description and statistics
- [ ] Data preprocessing explained
- [ ] Feature engineering documented
- [ ] Model architectures described
- [ ] Training procedures detailed
- [ ] Hyperparameter choices justified

### Experimental Design (15 points)
- [ ] Clear evaluation metrics
- [ ] Proper train/val/test splits
- [ ] Multiple models for comparison
- [ ] Baseline established
- [ ] Statistical rigor (confidence intervals, significance tests)

### Results & Analysis (25 points)
- [ ] Quantitative results (tables, plots)
- [ ] Statistical significance reported
- [ ] Error analysis conducted
- [ ] Qualitative analysis (case studies)
- [ ] Feature importance analyzed
- [ ] Ablation studies performed
- [ ] Comparison across models

### Reproducibility & Code Quality (10 points)
- [ ] Clear README with setup instructions
- [ ] Well-documented code
- [ ] Configuration file for parameters
- [ ] Requirements.txt provided
- [ ] Random seeds set
- [ ] Instructions for running experiments

### Presentation Quality (10 points)
- [ ] Clear and organized slides
- [ ] Appropriate visualizations
- [ ] Professional formatting
- [ ] Good oral presentation
- [ ] Timing appropriate
- [ ] Questions answered well

### Ethical Considerations (5 points)
- [ ] Bias analysis
- [ ] Limitations discussed
- [ ] Societal impact addressed
- [ ] Recommendations provided

### Bonus: Interactive Demo (+5%)
- [ ] Working web interface
- [ ] Real-time predictions
- [ ] Feature visualization
- [ ] User-friendly design

**Total: 100 points + 5 bonus**

---

## Troubleshooting

### Common Issues

#### Issue: "ModuleNotFoundError"
**Cause**: Missing dependencies
**Fix**:
```bash
pip install -r requirements.txt
```

#### Issue: "CUDA out of memory"
**Cause**: GPU memory insufficient for neural model
**Fix**: Reduce batch size in `config.yaml`:
```yaml
neural:
  batch_size: 8  # Reduce from 16
```

#### Issue: "NLTK data not found"
**Cause**: NLTK corpora not downloaded
**Fix**:
```bash
python -c "import nltk; nltk.download('all')"
```

#### Issue: "Poor model performance"
**Causes**:
- Small or imbalanced dataset
- Mislabeled examples
- Need more training epochs

**Fixes**:
- Increase dataset size
- Check data quality
- Increase epochs in `config.yaml`

#### Issue: "Training is very slow"
**Causes**:
- Running on CPU instead of GPU
- Large batch size
- Complex model

**Fixes**:
- Use GPU if available
- Reduce batch size
- Use DistilBERT instead of BERT

#### Issue: "Interface won't load"
**Cause**: Models not trained
**Fix**:
```bash
python train_models.py --train-baseline --train-neural
```

### Getting Help

1. **Check logs**: Look at console output for error messages
2. **Run verification**: `python verify_setup.py`
3. **Check documentation**: README.md, code docstrings
4. **Review examples**: Notebooks in `notebooks/`
5. **Test individual components**: Use test suite

---

## Advanced Topics

### Customizing the Project

#### Adding New Features

Edit `src/feature_extraction.py`:
```python
def extract_custom_features(self, headline: str) -> Dict[str, float]:
    features = {}
    # Add your features here
    features['my_feature'] = some_calculation(headline)
    return features
```

Then update `extract_all_features()` to include them.

#### Using Different Models

1. **TF-IDF + SVM**: Implement in new file `src/tfidf_model.py`
2. **Other transformers**: Change `model_name` in `config.yaml`
3. **Ensemble**: Combine predictions from multiple models

#### Different Datasets

Replace `data/raw/clickbait_data.csv` with your dataset.
Ensure format: `headline,label` where label is 0/1.

### Deployment

#### REST API
Convert Gradio app to Flask/FastAPI:
```python
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    headline = request.json['headline']
    prediction = model.predict([headline])[0]
    return jsonify({'prediction': int(prediction)})
```

#### Browser Extension
Use the REST API from a browser extension to check headlines in real-time.

---

## Final Checklist Before Submission

- [ ] All code runs without errors
- [ ] Results generated and saved
- [ ] README.md is complete
- [ ] Documentation is clear
- [ ] Code is commented
- [ ] Ethical considerations addressed
- [ ] Presentation slides prepared
- [ ] Demo tested and working
- [ ] All files committed (if using Git)
- [ ] Project compressed/zipped for submission

---

## Resources

### Papers
- Potthast et al. (2017): "Clickbait Detection"
- Chakraborty et al. (2016): "Stop Clickbait"

### Datasets
- Clickbait Challenge 2017: https://webis.de/data/clickbait-challenge-2017.html
- Kaggle datasets: Search "clickbait"

### Tools
- Hugging Face: https://huggingface.co/
- NLTK: https://www.nltk.org/
- Gradio: https://gradio.app/

---

**Good luck with your project!** 🎓

If you have questions, review the documentation or check the code comments.
