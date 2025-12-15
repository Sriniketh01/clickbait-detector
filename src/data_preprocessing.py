"""
Data acquisition and preprocessing for clickbait detection.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from collections import Counter
import requests
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import re

from .utils import ensure_dir, save_json, load_json, setup_logging

logger = setup_logging()


class DataPreprocessor:
    """
    Handles data acquisition, cleaning, and preprocessing for clickbait detection.
    """

    def __init__(self, config: Dict):
        """
        Initialize the data preprocessor.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.raw_dir = config['data']['raw_dir']
        self.processed_dir = config['data']['processed_dir']
        self.min_length = config['data']['min_headline_length']
        self.max_length = config['data']['max_headline_length']
        self.seed = config['random_seed']

        ensure_dir(self.raw_dir)
        ensure_dir(self.processed_dir)

    def download_clickbait_dataset(self) -> None:
        """
        Download clickbait dataset from available sources.
        This function attempts to download from multiple sources.
        """
        logger.info("Attempting to download clickbait dataset...")

        # Option 1: Try to download from a known Kaggle-style dataset
        # For demonstration, we'll create a synthetic dataset
        # In practice, you would use datasets from:
        # - Clickbait Challenge 2017
        # - Kaggle datasets
        # - Or scrape from known sources

        logger.warning("Using synthetic/example dataset. Replace with actual dataset.")
        self._create_example_dataset()

    def _create_example_dataset(self) -> None:
        """
        Create an example dataset for demonstration.
        In production, replace this with actual data loading.
        """
        import random
        random.seed(self.seed)

        # Expanded clickbait templates with placeholders
        clickbait_templates = [
            "You Won't Believe What Happened {when}!",
            "{number} Shocking Facts That Will Change Your Life",
            "This Simple Trick Will Save You {amount}",
            "{profession}s Hate {pronoun}! See Why",
            "Number {num} Will Shock You",
            "What Happens Next Will Blow Your Mind",
            "The Answer Will {emotion} You",
            "This Is Why You Should Never {action}",
            "You Need To See This Before {time}",
            "Click Here To Find Out {what}",
            "The Truth About {topic} That Nobody Tells You",
            "{number} Secrets They Don't Want You To Know",
            "This Will Make You Rethink {concept}",
            "Wait Until You See What {who} Did",
            "The Reason Will Leave You {emotion}",
            "You'll Never Guess What Happened {when}",
            "This Changed Everything For {who}",
            "Find Out What Really Happened {when}",
            "The Results Are In And They're {emotion}",
            "You Won't Want To Miss This {event}",
            "{who} Did This One Thing And You Won't Believe What Happened",
            "Scientists Discover {discovery} - Number {num} Is Incredible",
            "{number} Ways To {action} That Will Blow Your Mind",
            "The {adjective} Truth About {topic}",
            "{emotion} Alert! See What {who} Just Revealed",
            "This {object} Will Change {concept} Forever",
            "What {who} Doesn't Want You To Know About {topic}",
            "{number} {adjective} Tricks For {action}",
            "You're Doing {action} Wrong - Here's Why",
            "The One {object} That Will {action}",
        ]

        # Legitimate news templates
        legitimate_templates = [
            "{organization} Announces {decision} on {topic}",
            "New Study Links {topic1} to {topic2}",
            "{government_body} Passes {legislation}",
            "Scientists Discover {discovery} in {location}",
            "{market} Closes at {status} {timeframe}",
            "{organization} Launches New {product}",
            "{court} Hears Arguments on {topic}",
            "{metric} Falls to {number} Percent",
            "Research Shows {finding} of {topic}",
            "{company} Reports {metric} Earnings",
            "{official} Announces {initiative}",
            "University Study Examines {topic}",
            "{organization} Maintains {policy}",
            "New {discovery_type} Discovery in {location}",
            "{agreement_type} Agreement Signed Between {parties}",
            "Medical Breakthrough in {topic} Treatment",
            "{report_type} Report Shows {finding}",
            "{election_type} Results Finalized in {location}",
            "{metric} Exceeds Expectations in {sector}",
            "International Summit Addresses {issue}",
            "{organization} Releases {report} on {topic}",
            "{location} Experiences {event}",
            "{official} Discusses {topic} at {venue}",
            "Analysis: {topic} Impact on {sector}",
            "{organization} Implements New {policy}",
        ]

        # Replacement options
        replacements = {
            'number': ['10', '7', '15', '5', '20', '12', '8', '25'],
            'num': ['1', '3', '5', '7', '10'],
            'when': ['Next', 'Today', 'Yesterday', 'Last Night', 'This Morning'],
            'amount': ['Thousands', 'Millions', 'A Fortune'],
            'profession': ['Doctor', 'Dentist', 'Teacher', 'Banker', 'Lawyer'],
            'pronoun': ['Him', 'Her', 'Them'],
            'emotion': ['Surprise', 'Shock', 'Amaze', 'Stun', 'Astound'],
            'action': ['Skip Breakfast', 'Exercise', 'Sleep', 'Work Late', 'Drive'],
            'time': ["It's Too Late", 'Tomorrow', 'The End', 'Midnight'],
            'what': ['More', 'The Truth', 'Why', 'How'],
            'topic': ['Climate Change', 'Technology', 'Health', 'Politics', 'Economy', 'Education'],
            'concept': ['Everything', 'Your Life', 'Success', 'Happiness'],
            'who': ['She', 'He', 'They', 'This Celebrity', 'Your Neighbor'],
            'event': ['Sale', 'Announcement', 'Reveal', 'Event'],
            'discovery': ['New Species', 'Ancient Artifact', 'Hidden Cave', 'Rare Mineral'],
            'adjective': ['Shocking', 'Amazing', 'Unbelievable', 'Hidden', 'Secret'],
            'object': ['Trick', 'Method', 'Hack', 'Secret', 'Tool'],
            'organization': ['Federal Reserve', 'NASA', 'World Bank', 'UN', 'WHO', 'FDA'],
            'decision': ['Policy Changes', 'New Guidelines', 'Rate Decision'],
            'topic1': ['Diet', 'Exercise', 'Sleep', 'Stress'],
            'topic2': ['Heart Disease', 'Longevity', 'Mental Health', 'Cancer Risk'],
            'government_body': ['Congress', 'Senate', 'Parliament', 'Legislature'],
            'legislation': ['Infrastructure Bill', 'Budget Plan', 'Healthcare Reform'],
            'location': ['Amazon', 'Antarctica', 'Pacific Ocean', 'Egypt', 'Mars'],
            'market': ['Stock Market', 'Bond Market', 'Cryptocurrency Market'],
            'status': ['Record High', 'Record Low', 'New Peak'],
            'timeframe': ['Today', 'This Quarter', 'This Year'],
            'product': ['Satellite', 'Spacecraft', 'Initiative', 'Program'],
            'court': ['Supreme Court', 'Appeals Court', 'District Court'],
            'metric': ['Unemployment Rate', 'Inflation', 'GDP Growth', 'Quarterly'],
            'finding': ['Benefits', 'Risks', 'Effects', 'Impact'],
            'company': ['Tech Giant', 'Bank', 'Corporation', 'Startup'],
            'official': ['Mayor', 'Governor', 'President', 'Minister'],
            'initiative': ['Public Transit Plan', 'Education Reform', 'Housing Program'],
            'policy': ['Current Policy', 'Interest Rates', 'Guidelines'],
            'discovery_type': ['Archaeological', 'Scientific', 'Medical'],
            'agreement_type': ['Trade', 'Peace', 'Climate'],
            'parties': ['Nations', 'Countries', 'Organizations'],
            'report_type': ['Environmental', 'Economic', 'Health'],
            'election_type': ['Primary', 'General', 'Special'],
            'sector': ['Tech Sector', 'Energy Sector', 'Healthcare'],
            'issue': ['Climate Issues', 'Trade Disputes', 'Security Concerns'],
            'report': ['Annual Report', 'Findings', 'Data'],
            'venue': ['Press Conference', 'Summit', 'Meeting'],
        }

        # Generate clickbait examples
        clickbait_variations = set()
        for template in clickbait_templates:
            for _ in range(100):  # Generate 100 variations per template
                headline = template
                for key, values in replacements.items():
                    if '{' + key + '}' in headline:
                        headline = headline.replace('{' + key + '}', random.choice(values))

                # Add case variations
                variations = [
                    headline,
                    headline.upper(),
                    headline.lower().capitalize(),
                ]

                # Add punctuation variations
                for var in variations[:]:
                    if '!' not in var:
                        variations.append(var + '!')
                    if '!' in var and '!!!' not in var:
                        variations.append(var.replace('!', '!!!'))

                clickbait_variations.update(variations)

        # Generate legitimate examples
        legitimate_variations = set()
        for template in legitimate_templates:
            for _ in range(100):  # Generate 100 variations per template
                headline = template
                for key, values in replacements.items():
                    if '{' + key + '}' in headline:
                        headline = headline.replace('{' + key + '}', random.choice(values))

                # Add variations
                variations = [
                    headline,
                    "Report: " + headline,
                    "Breaking: " + headline,
                    "Analysis: " + headline,
                ]

                legitimate_variations.update(variations)

        # Create DataFrame
        data = []
        for headline in clickbait_variations:
            data.append({"headline": headline, "label": 1})  # 1 = clickbait

        for headline in legitimate_variations:
            data.append({"headline": headline, "label": 0})  # 0 = legitimate

        df = pd.DataFrame(data)

        # Shuffle
        df = df.sample(frac=1, random_state=self.seed).reset_index(drop=True)

        # Save
        output_path = os.path.join(self.raw_dir, "clickbait_data.csv")
        df.to_csv(output_path, index=False)
        logger.info(f"Created example dataset with {len(df)} samples at {output_path}")

    def load_raw_data(self) -> pd.DataFrame:
        """
        Load raw data from file.

        Returns:
            DataFrame with raw data
        """
        data_path = os.path.join(self.raw_dir, "clickbait_data.csv")

        if not os.path.exists(data_path):
            logger.info("Raw data not found. Downloading...")
            self.download_clickbait_dataset()

        df = pd.read_csv(data_path)
        logger.info(f"Loaded {len(df)} samples from {data_path}")
        return df

    def clean_headline(self, headline: str) -> str:
        """
        Clean a headline by removing extra whitespace and normalizing.

        Args:
            headline: Raw headline text

        Returns:
            Cleaned headline
        """
        # Remove extra whitespace
        headline = re.sub(r'\s+', ' ', headline)
        headline = headline.strip()

        # Remove URLs
        headline = re.sub(r'http\S+|www\.\S+', '', headline)

        # Remove excessive punctuation (keep reasonable amounts)
        headline = re.sub(r'([!?.]){4,}', r'\1\1\1', headline)

        return headline

    def filter_headlines(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter headlines based on length and quality criteria.

        Args:
            df: DataFrame with headlines

        Returns:
            Filtered DataFrame
        """
        initial_count = len(df)

        # Remove empty or very short headlines
        df = df[df['headline'].str.len() > 10]

        # Remove duplicates
        df = df.drop_duplicates(subset=['headline'])

        # Filter by word count
        df['word_count'] = df['headline'].str.split().str.len()
        df = df[
            (df['word_count'] >= self.min_length) &
            (df['word_count'] <= self.max_length)
        ]
        df = df.drop('word_count', axis=1)

        logger.info(f"Filtered {initial_count - len(df)} samples. Remaining: {len(df)}")
        return df.reset_index(drop=True)

    def preprocess_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Complete preprocessing pipeline: load, clean, filter, and split data.

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Starting data preprocessing pipeline...")

        # Load raw data
        df = self.load_raw_data()

        # Clean headlines
        logger.info("Cleaning headlines...")
        df['headline'] = df['headline'].apply(self.clean_headline)

        # Filter
        df = self.filter_headlines(df)

        # Check class balance
        class_counts = df['label'].value_counts()
        logger.info(f"Class distribution:\n{class_counts}")

        # Split data with stratification
        train_df, temp_df = train_test_split(
            df,
            test_size=(1 - self.config['data']['train_split']),
            random_state=self.seed,
            stratify=df['label']
        )

        val_size = self.config['data']['val_split'] / (
            self.config['data']['val_split'] + self.config['data']['test_split']
        )

        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_size),
            random_state=self.seed,
            stratify=temp_df['label']
        )

        logger.info(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        # Save processed data
        train_path = os.path.join(self.processed_dir, "train.csv")
        val_path = os.path.join(self.processed_dir, "val.csv")
        test_path = os.path.join(self.processed_dir, "test.csv")

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)

        logger.info(f"Saved processed data to {self.processed_dir}")

        return train_df, val_df, test_df

    def load_processed_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load previously processed data.

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        train_path = os.path.join(self.processed_dir, "train.csv")
        val_path = os.path.join(self.processed_dir, "val.csv")
        test_path = os.path.join(self.processed_dir, "test.csv")

        if not all(os.path.exists(p) for p in [train_path, val_path, test_path]):
            logger.info("Processed data not found. Running preprocessing...")
            return self.preprocess_data()

        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)

        logger.info(f"Loaded processed data - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        return train_df, val_df, test_df

    def get_data_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Calculate statistics about the dataset.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary with statistics
        """
        stats = {}

        # Basic stats
        stats['total_samples'] = len(df)
        stats['class_distribution'] = df['label'].value_counts().to_dict()

        # Length statistics
        df['char_length'] = df['headline'].str.len()
        df['word_count'] = df['headline'].str.split().str.len()

        stats['avg_char_length'] = df['char_length'].mean()
        stats['avg_word_count'] = df['word_count'].mean()
        stats['min_char_length'] = df['char_length'].min()
        stats['max_char_length'] = df['char_length'].max()
        stats['min_word_count'] = df['word_count'].min()
        stats['max_word_count'] = df['word_count'].max()

        # Punctuation stats
        stats['headlines_with_exclamation'] = (df['headline'].str.contains('!', regex=False)).sum()
        stats['headlines_with_question'] = (df['headline'].str.contains('?', regex=False)).sum()

        # Vocabulary stats
        all_words = ' '.join(df['headline'].values).lower().split()
        word_freq = Counter(all_words)
        stats['vocabulary_size'] = len(word_freq)
        stats['most_common_words'] = dict(word_freq.most_common(20))

        return stats


def prepare_data_for_modeling(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare data arrays for modeling.

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame

    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    X_train = train_df['headline'].values
    y_train = train_df['label'].values

    X_val = val_df['headline'].values
    y_val = val_df['label'].values

    X_test = test_df['headline'].values
    y_test = test_df['label'].values

    return X_train, y_train, X_val, y_val, X_test, y_test
