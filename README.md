# Data Preparation for AI/ML Workflows Assignment

## Problem Description

In this assignment, you will prepare a dataset for an AI/ML workflow. This involves cleaning the data, encoding categorical features, and scaling numerical features. These are crucial steps to ensure that your data is in the right format and scale for machine learning algorithms.

## Learning Objectives

By completing this assignment, you will learn:
- How to handle categorical data using one-hot encoding
- How to scale numerical features using standardization (Z-score normalization)
- How to combine these preprocessing steps into a single pipeline
- The importance of data preparation for building effective machine learning models

## Setup Instructions

1.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Make sure you have the following packages installed:
    -   pandas (>=1.3.0)
    -   scikit-learn (>=1.0.0)

## Instructions

1.  Open the `assignment.py` file.
2.  You will find a function definition: `prepare_for_aiml(df)`.
3.  The function takes a pandas DataFrame as input.
4.  Your tasks are to:
    *   **Task 1**: Separate the features (X) and the target (y) from the input DataFrame. The target column is `churn`.
    *   **Task 2**: One-hot encode the categorical feature `gender`.
    *   **Task 3**: Standardize the numerical features `age` and `monthly_spend` using `StandardScaler` from scikit-learn.
    *   **Task 4**: Combine the preprocessed features back into a single DataFrame.
    *   **Task 5**: Return the preprocessed features DataFrame and the target Series.

## Hints

*   For Task 1, you can use `df.drop()` to create the features DataFrame `X` and select the `churn` column for the target Series `y`.
*   For Task 2, use `pd.get_dummies()` to one-hot encode the `gender` column.
*   For Task 3, create an instance of `StandardScaler` and use its `fit_transform` method on the numerical columns.
*   For Task 4, you will need to combine the one-hot encoded columns and the scaled numerical columns. You can use `pd.concat()` for this.

## Testing Your Solution

Run the test file to verify your implementation:

```bash
python test.py
```

The tests will check:

-   That the function returns a DataFrame and a Series
-   That the one-hot encoding is applied correctly
-   That the numerical features are scaled correctly (mean close to 0, standard deviation close to 1)
-   That the final feature DataFrame has the expected shape and columns

## Expected Output

The function should return a tuple containing two elements:
1.  A pandas DataFrame with the preprocessed features.
2.  A pandas Series with the target variable.

## Sample Data Format

The input DataFrame will have the following columns:

-   `age` (integer)
-   `gender` (string: 'Male' or 'Female')
-   `monthly_spend` (float)
-   `churn` (integer: 0 or 1)

## Troubleshooting

### Common Errors

-   `ValueError: Columns must be same length as key`: This can happen when trying to create a new DataFrame from arrays of different lengths. Make sure your scaled data and one-hot encoded data are handled correctly.
-   `KeyError`: Check that you are using the correct column names when selecting and dropping columns.

## Further Exploration (Optional)

*   Explore other scaling techniques, such as `MinMaxScaler`.
*   How would you handle ordinal categorical features (e.g., 'low', 'medium', 'high')?
*   Look into using scikit-learn's `ColumnTransformer` and `Pipeline` to create a more robust and reusable preprocessing workflow.

## Resources

-   [Preparing Data for Machine Learning](https://www.kdnuggets.com/2017/11/seven-steps-machine-learning-data-preparation.html)
-   [Feature Scaling with scikit-learn](https://scikit-learn.org/stable/modules/preprocessing.html#standardization-or-mean-removal-and-variance-scaling)
-   [Encoding Categorical Features](https://scikit-learn.org/stable/modules/preprocessing.html#encoding-categorical-features)
