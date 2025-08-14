import pandas as pd
from sklearn.preprocessing import StandardScaler

def prepare_for_aiml(df):
  """
  Prepares a dataset for AI/ML workflows.

  This function performs common data preparation steps:
  1. Separating features and target
  2. One-hot encoding categorical features
  3. Scaling numerical features
  4. Combining preprocessed features

  Args:
    df: A pandas DataFrame with raw data.

  Returns:
    A tuple containing the preprocessed features DataFrame and the target Series.
  """
  # Task 1: Separate features (X) and target (y)
  X = None
  y = None
  # Your code here

  # Task 2: One-hot encode the 'gender' column
  # Hint: Use pd.get_dummies()
  # Your code here

  # Task 3: Standardize numerical features
  # Hint: Use StandardScaler on 'age' and 'monthly_spend'
  # Your code here

  # Task 4: Combine preprocessed features
  # Hint: Use pd.concat() to combine the one-hot encoded and scaled columns
  X_preprocessed = None
  # Your code here

  return X_preprocessed, y
