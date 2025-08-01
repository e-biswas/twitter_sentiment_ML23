# Twitter Sentiment Analysis Project

## Overview
This project focuses on sentiment analysis of Twitter data using machine learning techniques. The goal is to predict sentiment scores (regression task) and sentiment types (classification task) from tweets. The project explores various models, including traditional machine learning algorithms, neural networks, and transformer-based approaches, to achieve the best performance on both tasks.

## Project Team
- Enam Biswas (7015620)
- Daniel Hof (2568535)
- Koushik Chowdhury (2572865)

## Dataset
The dataset consists of:
- **Training set**: 8,000 tweets with labeled sentiment scores (`score_compound`) and sentiment types (`positive`, `negative`, `neutral`).
- **Test sets**: Two test sets for evaluating model performance.

Class distribution in the training set:
- Positive: 27.85%
- Negative: 6.02%
- Neutral: 66.12%

## Preprocessing
The text preprocessing pipeline includes:
1. Converting text to lowercase.
2. Removing "RT", URLs, and mentions (e.g., @username).
3. Removing hyphens and non-alphabetic characters.
4. Tokenization, stopword removal, and lemmatization.
5. Filtering out tokens with length ≤ 1.

## Methodologies
### Transformer-based Pre-training
- **Model**: DistillBERT (a smaller, faster variant of BERT).
- **Pooling**: Attention-based pooling to generate sentence embeddings.
- **Training**: Separate models for regression (MSE loss) and classification (weighted cross-entropy + MSE loss).
- **Optimization**: AdamW optimizer with gradient clipping, dropout (40%), and learning rate warm-up + decay.

### Traditional Models
#### Regression:
- Linear Regression, Lasso, Ridge, KNN, Decision Tree, AdaBoost.
- Best model: Single dense layer on DistillBERT embeddings (RMSE: 0.1557 on validation).

#### Classification:
- Logistic Regression, SVC, Random Forest, KNN, XGBoost.
- Best model: LSTM + MLP (Average Macro F1: 0.87 on validation).

### Neural Networks
- **Regression**: MLP models with varying architectures.
- **Classification**: MLP, CNN + MLP, and LSTM + MLP.
  - Best model: LSTM (hidden size 128) + MLP (64 neurons), achieving balanced performance (F1: 0.87).

## Results
### Regression
| Model               | Validation RMSE | Train RMSE |
|---------------------|-----------------|------------|
| Single dense layer  | 0.1557          | 0.0330     |
| Linear Regression   | 0.1602          | 0.0187     |
| Ridge Regression    | 0.1602          | 0.0190     |

### Classification
| Model               | Validation AMF1 | Train AMF1 |
|---------------------|-----------------|------------|
| LSTM + MLP          | 0.87            | 0.88       |
| SVC                 | 0.82            | 0.98       |
| CNN + MLP           | 0.78            | 0.87       |

**Leaderboard Performance**:
- Regression: RMSE of 0.1781 (Top 2).
- Classification: Average Macro F1 of 0.8372 (Top 1).

## How to Use
1. **Install Dependencies**:
   ```bash
   pip install torch transformers scikit-learn xgboost
   ```
2. **Preprocess Data**:
   - Use the `PreprocessText` function (see Section 2.2 in the report).
3. **Train Models**:
   - For transformer-based models, fine-tune DistillBERT with the provided hyperparameters.
   - For traditional models, use the best parameters listed in Tables 1 and 2.
4. **Evaluate**:
   - Use RMSE for regression and Average Macro F1 for classification.

## Future Work
- Experiment with larger pre-trained models (e.g., `citizenlab`).
- Explore alternative word embeddings.
- Incorporate more data to improve generalization.

## References
See the full list in the project report (Section 7). Key references include:
- DistillBERT: Sanh et al. (2020).
- BERT: Devlin et al. (2019).
- Sentiment Analysis: Gautam et al. (2014), Liu et al. (2013).

## Appendix
- **Embedding Visualization**: 3D t-SNE plot (Appendix A.1).
- **Learning Curves**: LSTM + MLP (Appendix A.2).
- **Classification Report**: Detailed metrics per class (Appendix A.3).

For more details, refer to the full report.
