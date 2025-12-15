"""
Main script to train and evaluate clickbait detection models.
"""

import os
import sys
import argparse
import time
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils import (
    load_config, set_seed, setup_logging,
    save_json, format_time
)
from src.data_preprocessing import DataPreprocessor, prepare_data_for_modeling
from src.feature_extraction import StylisticFeatureExtractor, save_features, load_features
from src.baseline_model import BaselineClickbaitDetector, perform_ablation_study
from src.neural_model import NeuralClickbaitDetector
from src.evaluation import ModelEvaluator, ErrorAnalyzer

logger = setup_logging()


def main(args):
    """
    Main training pipeline.

    Args:
        args: Command line arguments
    """
    start_time = time.time()

    # Load configuration
    logger.info("Loading configuration...")
    config = load_config(args.config)
    set_seed(config['random_seed'])

    # ========== DATA PREPARATION ==========
    logger.info("\n" + "="*80)
    logger.info("STEP 1: DATA PREPARATION")
    logger.info("="*80)

    preprocessor = DataPreprocessor(config)

    if args.prepare_data:
        logger.info("Running data preprocessing...")
        train_df, val_df, test_df = preprocessor.preprocess_data()
    else:
        logger.info("Loading preprocessed data...")
        train_df, val_df, test_df = preprocessor.load_processed_data()

    # Get statistics
    logger.info("\nDataset Statistics:")
    for df, name in [(train_df, "Train"), (val_df, "Validation"), (test_df, "Test")]:
        stats = preprocessor.get_data_statistics(df)
        logger.info(f"\n{name} Set:")
        logger.info(f"  Total samples: {stats['total_samples']}")
        logger.info(f"  Class distribution: {stats['class_distribution']}")
        logger.info(f"  Avg word count: {stats['avg_word_count']:.2f}")

    # Prepare data arrays
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data_for_modeling(
        train_df, val_df, test_df
    )

    # ========== FEATURE EXTRACTION ==========
    logger.info("\n" + "="*80)
    logger.info("STEP 2: STYLISTIC FEATURE EXTRACTION")
    logger.info("="*80)

    feature_extractor = StylisticFeatureExtractor(config)

    # Check if features already extracted
    features_train_path = os.path.join(config['data']['processed_dir'], 'features_train.csv')
    features_val_path = os.path.join(config['data']['processed_dir'], 'features_val.csv')
    features_test_path = os.path.join(config['data']['processed_dir'], 'features_test.csv')

    if args.extract_features or not os.path.exists(features_train_path):
        logger.info("Extracting stylistic features...")
        X_train_features = feature_extractor.extract_features_batch(X_train)
        X_val_features = feature_extractor.extract_features_batch(X_val)
        X_test_features = feature_extractor.extract_features_batch(X_test)

        # Save features
        save_features(X_train_features, y_train, features_train_path)
        save_features(X_val_features, y_val, features_val_path)
        save_features(X_test_features, y_test, features_test_path)
    else:
        logger.info("Loading extracted features...")
        X_train_features, _ = load_features(features_train_path)
        X_val_features, _ = load_features(features_val_path)
        X_test_features, _ = load_features(features_test_path)

    logger.info(f"Feature shape: {X_train_features.shape}")

    # ========== BASELINE MODEL ==========
    if args.train_baseline:
        logger.info("\n" + "="*80)
        logger.info("STEP 3: BASELINE MODEL - LOGISTIC REGRESSION")
        logger.info("="*80)

        baseline_model = BaselineClickbaitDetector(config)
        baseline_model.train(X_train_features, y_train, X_val_features, y_val)

        # Feature importance
        feature_importance = baseline_model.get_feature_importance(top_n=20)

        # Save model
        baseline_path = os.path.join(config['paths']['models_dir'], 'baseline_lr.pkl')
        baseline_model.save(baseline_path)

        # Evaluate on test set
        logger.info("\nEvaluating on test set...")
        baseline_test_metrics = baseline_model.evaluate(X_test_features, y_test, set_name="Test")

        # Ablation study
        if args.ablation:
            logger.info("\nPerforming ablation study...")
            feature_groups = {
                'punctuation': ['exclamation', 'question', 'ellipsis', 'quotation', 'punct'],
                'capitalization': ['uppercase', 'caps', 'capital', 'title_case'],
                'lexical': ['char_length', 'word_count', 'avg_word', 'number'],
                'linguistic': ['noun_ratio', 'verb_ratio', 'adj_ratio', 'adv_ratio', 'pronoun', 'superlative', 'question_word'],
                'clickbait_patterns': ['clickbait', 'pattern_', 'emotional']
            }

            ablation_results = perform_ablation_study(
                X_train_features, y_train,
                X_val_features, y_val,
                config,
                feature_groups
            )

            # Save ablation results
            ablation_path = os.path.join(config['paths']['metrics_dir'], 'ablation_results.json')
            save_json(ablation_results, ablation_path)

    # ========== NEURAL MODEL ==========
    if args.train_neural:
        logger.info("\n" + "="*80)
        logger.info("STEP 4: NEURAL MODEL - TRANSFORMER")
        logger.info("="*80)

        neural_model = NeuralClickbaitDetector(config)
        training_history = neural_model.train(X_train, y_train, X_val, y_val)

        # Save model
        neural_path = os.path.join(config['paths']['models_dir'], 'neural_model')
        neural_model.save(neural_path)

        # Evaluate on test set
        logger.info("\nEvaluating on test set...")
        neural_test_metrics = neural_model.evaluate(X_test, y_test, set_name="Test")

    # ========== MODEL COMPARISON ==========
    if args.compare_models and args.train_baseline and args.train_neural:
        logger.info("\n" + "="*80)
        logger.info("STEP 5: MODEL COMPARISON")
        logger.info("="*80)

        evaluator = ModelEvaluator(config)

        # Load models if needed
        if not args.train_baseline:
            baseline_model = BaselineClickbaitDetector(config)
            baseline_path = os.path.join(config['paths']['models_dir'], 'baseline_lr.pkl')
            baseline_model.load(baseline_path)

        if not args.train_neural:
            neural_model = NeuralClickbaitDetector(config)
            neural_path = os.path.join(config['paths']['models_dir'], 'neural_model')
            neural_model.load(neural_path)

        # Evaluate both models
        baseline_results = evaluator.evaluate_model(
            baseline_model, X_test_features, y_test, "Baseline (Logistic Regression)", is_feature_based=True
        )
        neural_results = evaluator.evaluate_model(
            neural_model, X_test, y_test, "Neural (DistilBERT)", is_feature_based=False
        )

        # Compare models
        models_results = {
            'Baseline (Logistic Regression)': baseline_results,
            'Neural (DistilBERT)': neural_results
        }

        comparison_path = os.path.join(config['paths']['metrics_dir'], 'model_comparison.csv')
        comparison_df = evaluator.compare_models(models_results, save_path=comparison_path)

        # Statistical significance test
        baseline_pred = baseline_model.predict(X_test_features)
        neural_pred = neural_model.predict(X_test)

        sig_test = evaluator.statistical_significance_test(
            y_test, baseline_pred, neural_pred,
            "Baseline", "Neural"
        )

        # Save results
        sig_test_path = os.path.join(config['paths']['metrics_dir'], 'significance_test.json')
        save_json(sig_test, sig_test_path)

        # Generate plots
        logger.info("\nGenerating comparison plots...")

        # Confusion matrices
        evaluator.plot_confusion_matrix(
            y_test, baseline_pred, "Baseline",
            save_path=os.path.join(config['paths']['figures_dir'], 'confusion_matrix_baseline.png')
        )
        evaluator.plot_confusion_matrix(
            y_test, neural_pred, "Neural",
            save_path=os.path.join(config['paths']['figures_dir'], 'confusion_matrix_neural.png')
        )

        # Get probabilities
        baseline_proba = baseline_model.predict_proba(X_test_features)[:, 1]
        neural_proba = neural_model.predict_proba(X_test)[:, 1]

        models_data = {
            'Baseline': (y_test, baseline_proba, baseline_pred),
            'Neural': (y_test, neural_proba, neural_pred)
        }

        # ROC curves
        evaluator.plot_roc_curves(
            models_data,
            save_path=os.path.join(config['paths']['figures_dir'], 'roc_curves.png')
        )

        # Precision-Recall curves
        evaluator.plot_precision_recall_curves(
            models_data,
            save_path=os.path.join(config['paths']['figures_dir'], 'precision_recall_curves.png')
        )

        # Metrics comparison
        evaluator.plot_metrics_comparison(
            models_results,
            save_path=os.path.join(config['paths']['figures_dir'], 'metrics_comparison.png')
        )

    # ========== ERROR ANALYSIS ==========
    if args.error_analysis and args.train_baseline and args.train_neural:
        logger.info("\n" + "="*80)
        logger.info("STEP 6: ERROR ANALYSIS")
        logger.info("="*80)

        error_analyzer = ErrorAnalyzer(config)

        # Analyze baseline errors
        logger.info("\nAnalyzing baseline model errors...")
        baseline_error_results = error_analyzer.analyze_errors(
            X_test, y_test, baseline_pred, baseline_proba,
            "baseline", features_df=X_test_features
        )

        # Analyze neural errors
        logger.info("\nAnalyzing neural model errors...")
        neural_error_results = error_analyzer.analyze_errors(
            X_test, y_test, neural_pred, neural_proba,
            "neural"
        )

        # Print summary
        logger.info("\nError Analysis Summary:")
        logger.info(f"Baseline - Total Errors: {baseline_error_results['total_errors']} ({baseline_error_results['error_rate']:.2%})")
        logger.info(f"  False Positives: {baseline_error_results['false_positives']}")
        logger.info(f"  False Negatives: {baseline_error_results['false_negatives']}")

        logger.info(f"\nNeural - Total Errors: {neural_error_results['total_errors']} ({neural_error_results['error_rate']:.2%})")
        logger.info(f"  False Positives: {neural_error_results['false_positives']}")
        logger.info(f"  False Negatives: {neural_error_results['false_negatives']}")

    # ========== COMPLETE ==========
    end_time = time.time()
    total_time = end_time - start_time

    logger.info("\n" + "="*80)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("="*80)
    logger.info(f"Total time: {format_time(total_time)}")
    logger.info(f"Results saved to: {config['paths']['results_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train clickbait detection models")

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Re-run data preprocessing"
    )
    parser.add_argument(
        "--extract-features",
        action="store_true",
        help="Re-extract stylistic features"
    )
    parser.add_argument(
        "--train-baseline",
        action="store_true",
        help="Train baseline logistic regression model"
    )
    parser.add_argument(
        "--train-neural",
        action="store_true",
        help="Train neural transformer model"
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Perform ablation study on baseline model"
    )
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Compare all trained models"
    )
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        help="Perform detailed error analysis"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run complete pipeline (all steps)"
    )

    args = parser.parse_args()

    # If --all flag is set, enable all options
    if args.all:
        args.prepare_data = True
        args.extract_features = True
        args.train_baseline = True
        args.train_neural = True
        args.ablation = True
        args.compare_models = True
        args.error_analysis = True

    # Run main pipeline
    try:
        main(args)
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\nError during training: {e}", exc_info=True)
        sys.exit(1)
