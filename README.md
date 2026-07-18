# Random_Forest_Model_Connect4

A Random Forest classifier that predicts the winner of a Connect 4 game
from completed board-state data, achieving up to **98.02% F1-score /
accuracy**. This improves on the baseline Random Forest model
(F1-score ≈ 0.9683) originally published alongside the dataset, through
hyperparameter tuning and randomisation of feature sampling.

## Overview
This project tackles a classification problem: given a completed Connect
4 board, predict the winner (Player 1, Player 2, or a draw). The goal
was to build on the baseline model provided with the dataset and see
whether a higher F1-score and accuracy could be achieved through model
tuning. It ties into topics of search and prediction in games and
machine intelligence, exploring how machine learning can forecast
outcomes in strategic games based on final board states.

## What You Will Need
- Python 3.11.9
- NumPy 2.1.3
- Scikit-learn 1.6.1
- pandas 2.2.3
- matplotlib 3.10.1

## Installation
Install the required packages from the command line:

```
# Install pandas
pip install pandas

# Install NumPy
pip install numpy

# Install Matplotlib
pip install matplotlib

# Install scikit-learn
pip install scikit-learn
```

Once these are installed, the program should be able to run.

## Dataset
- **File:** `c4_game_database.csv`
- **Size:** 376,641 completed Connect 4 games
- **Features:** 42 columns (`pos_01`–`pos_42`) representing the state of
  each position on the board
- **Target:** `winner` — `1` for Player 1, `-1` for Player 2, `0` for a
  draw
- **Source:** [Mohamed Zayton's Connect4 notebook on Kaggle](https://www.kaggle.com/code/mohamedzayton/connect4)

Rows with missing values were dropped to ensure clean, complete data for
training, without otherwise altering the natural structure of the
dataset. Data was split 80/20 into training and test sets using
`train_test_split` from scikit-learn, with a fixed `random_state=42` for
reproducibility and `shuffle=True` for randomness. As a tree-based
model, no feature normalisation was required.

## Methodology
A `RandomForestClassifier` from scikit-learn was used — an ensemble
method that builds many decision trees and takes the majority class
prediction across them. It was chosen for its ability to handle large
datasets and its resistance to overfitting.

Key hyperparameters:
- `n_estimators = 100` — builds 100 trees for stability and reduced
  variance
- `max_depth = None` — allows trees to fully explore the data
- `min_samples_split = 2` — minimum samples required to split a node
- `max_features = 0.5` — controls feature randomness per split (tuned;
  see results below)
- `random_state = 42` — ensures reproducible results

## Results

**Model comparison**

| Metric        | Baseline Random Forest (dataset) | New Random Forest Model |
|---------------|-----------------------------------|--------------------------|
| F1-Score      | 0.9683                            | 0.9802                   |
| Run Time      | 1m 14s                            | 1m 24s                   |

**`max_features` hyperparameter comparison**

| `max_features` | Accuracy | Time (s) |
|-----------------|----------|----------|
| 0.3              | 0.9797   | 84       |
| 0.5              | 0.9802   | 100      |
| 1.0              | 0.9736   | 179      |

The tuned model outperformed the baseline in F1-score and accuracy at
the cost of a slightly longer runtime. Macro-average F1-score (0.9739)
and weighted-average F1-score (0.9715) confirmed the model generalised
well across both frequent classes (Player 1/Player 2 wins) and the
minority class (draws). The confusion matrix showed strong diagonal
values, indicating consistently accurate predictions across all
outcomes, with particularly strong performance identifying draws.

## Conclusion
Hyperparameter tuning — particularly adjusting `n_estimators` and
`max_features` — led to a more accurate and computationally efficient
classifier than the original baseline model, while maintaining fairness
across an imbalanced dataset.
