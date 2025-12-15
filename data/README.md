# Data Directory

This directory contains all datasets used in the clickbait detection project.

## Directory Structure

```
data/
├── raw/                    # Raw, unprocessed data
│   └── clickbait_data.csv  # Original dataset
│
└── processed/              # Processed and split data
    ├── train.csv          # Training set (70%)
    ├── val.csv            # Validation set (15%)
    ├── test.csv           # Test set (15%)
    ├── features_train.csv # Extracted features for training
    ├── features_val.csv   # Extracted features for validation
    └── features_test.csv  # Extracted features for test
```

## Data Format

### Raw Data (`raw/clickbait_data.csv`)

Columns:
- `headline` (string): The news headline text
- `label` (int): Binary label (0 = Legitimate, 1 = Clickbait)

Example:
```csv
headline,label
"Federal Reserve Announces Interest Rate Decision",0
"You Won't Believe What This Celebrity Did Next!",1
```

### Processed Data (`processed/train.csv`, `val.csv`, `test.csv`)

Same format as raw data, but after:
- Text cleaning (whitespace normalization, URL removal)
- Duplicate removal
- Length filtering
- Stratified splitting

### Feature Data (`processed/features_*.csv`)

Contains extracted stylistic features plus the label column.

Feature categories:
1. **Punctuation**: exclamation_count, question_count, etc.
2. **Capitalization**: uppercase_ratio, all_caps_word_count, etc.
3. **Lexical**: char_length, word_count, contains_number, etc.
4. **Linguistic**: noun_ratio, verb_ratio, personal_pronoun_count, etc.
5. **Patterns**: clickbait_keyword_count, pattern_*, emotional_word_count, etc.

Total: 50+ features per headline

## Data Sources

### Current Dataset

**Note**: The current implementation uses a synthetic/example dataset for demonstration purposes.

**For Production Use**, replace with one of these real datasets:

### 1. Clickbait Challenge 2017
- **URL**: https://webis.de/data/clickbait-challenge-2017.html
- **Size**: ~38,000 tweets
- **Format**: JSON with social media posts
- **License**: Academic use

### 2. Kaggle Clickbait Dataset
- **URL**: https://www.kaggle.com/datasets/amananandrai/clickbait-dataset
- **Size**: Varies by dataset
- **Format**: CSV
- **License**: Check individual dataset

### 3. Custom Collection
You can create your own dataset by:
1. Scraping headlines from legitimate news sources (Reuters, AP, BBC)
2. Collecting clickbait from known clickbait websites
3. Manual labeling with clear guidelines
4. Using the data_preprocessing.py pipeline

## Using Your Own Data

To use a custom dataset:

1. **Prepare CSV file** with columns: `headline`, `label`

2. **Place in `data/raw/`** directory as `clickbait_data.csv`

3. **Run preprocessing**:
```bash
python train_models.py --prepare-data
```

This will:
- Clean the headlines
- Remove duplicates
- Filter by length
- Create train/val/test splits
- Save to `processed/` directory

## Data Statistics

After preprocessing, you should have:
- **Training set**: ~70% of data (stratified by label)
- **Validation set**: ~15% of data
- **Test set**: ~15% of data

Expected statistics (will vary by dataset):
```
Total samples: 2000
├── Train: 1400
├── Val: 300
└── Test: 300

Class distribution:
├── Legitimate: ~50%
└── Clickbait: ~50%

Average headline length: 8-12 words
Average character length: 50-80 characters
```

## Data Quality Checks

Before using data, verify:

1. **Balance**: Both classes should be reasonably balanced (40-60% range)
2. **Quality**: No obvious errors, duplicates, or mislabeled examples
3. **Coverage**: Diverse headlines across topics and styles
4. **Length**: Headlines should be natural length (not truncated or too short)

Run the exploration notebook to check:
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

## Privacy and Ethics

### Important Considerations

1. **Copyright**: Ensure you have rights to use headlines
   - News headlines may be copyrighted
   - Check terms of service for scraping
   - Academic fair use may apply

2. **Attribution**: Credit original sources
   - Include source information if available
   - Acknowledge dataset creators
   - Cite publications if using published datasets

3. **Bias**: Be aware of source bias
   - Diverse news sources recommended
   - Multiple perspectives on "clickbait"
   - Document labeling criteria

4. **Privacy**: Remove personal information
   - No private messages or emails
   - Public headlines only
   - No doxxing or harassment

## Updating the Dataset

To update or expand the dataset:

1. **Add new samples** to `raw/clickbait_data.csv`

2. **Re-run preprocessing**:
```bash
python train_models.py --prepare-data --extract-features
```

3. **Re-train models**:
```bash
python train_models.py --train-baseline --train-neural
```

4. **Verify performance** hasn't degraded

## Troubleshooting

### Issue: "File not found"
**Solution**: Ensure you're running scripts from the project root directory

### Issue: "Empty dataset after filtering"
**Solution**: Adjust min/max length parameters in `config.yaml`

### Issue: "Unbalanced classes"
**Solution**: Collect more samples of minority class or use class weighting

### Issue: "Poor model performance"
**Solution**:
- Check data quality (mislabeled examples?)
- Increase dataset size
- Ensure diverse examples

## Contributing Data

To contribute improved datasets:

1. Document collection methodology
2. Include labeling guidelines
3. Provide inter-annotator agreement scores
4. Share statistics and examples
5. Open an issue or pull request

## References

- Potthast, M., et al. (2017). "Clickbait Detection"
- Chakraborty, A., et al. (2016). "Stop Clickbait"

---

**Last Updated**: 2024
