import unittest
import pandas as pd
from assignment import prepare_for_aiml

class TestDataPrepForAIML(unittest.TestCase):
    def setUp(self):
        """Set up a sample DataFrame for testing"""
        data = {
            'age': [25, 35, 45, 55, 65],
            'gender': ['Male', 'Female', 'Male', 'Female', 'Male'],
            'monthly_spend': [50.0, 80.0, 120.0, 40.0, 200.0],
            'churn': [0, 1, 0, 0, 1]
        }
        self.df = pd.DataFrame(data)

    def test_prepare_for_aiml(self):
        """Test the entire data preparation process"""
        X_preprocessed, y = prepare_for_aiml(self.df.copy())

        # Test return types
        self.assertIsInstance(X_preprocessed, pd.DataFrame)
        self.assertIsInstance(y, pd.Series)

        # Test one-hot encoding
        self.assertIn('gender_Male', X_preprocessed.columns)
        self.assertNotIn('gender_Female', X_preprocessed.columns) # drop_first=True

        # Test feature scaling
        self.assertAlmostEqual(X_preprocessed['age'].mean(), 0, places=1)
        # Standard deviation should be approximately 1 (allowing for floating point precision)
        self.assertGreater(X_preprocessed['age'].std(), 0.9)
        self.assertLess(X_preprocessed['age'].std(), 1.2)
        self.assertGreater(X_preprocessed['monthly_spend'].std(), 0.9)
        self.assertLess(X_preprocessed['monthly_spend'].std(), 1.2)

        # Test final shape
        self.assertEqual(X_preprocessed.shape, (5, 3))
        self.assertEqual(y.shape, (5,))

if __name__ == '__main__':
    unittest.main()
