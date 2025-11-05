import pandas as pd
import os


def test_data_file_exists():
    """Check if data.csv file exists."""
    assert os.path.exists("data.csv"), "❌ data.csv file is missing!"

def test_data_columns():
    """Check if required columns exist."""
    data = pd.read_csv("data.csv")
    required_columns = {"age", "gender", "genre"}
    assert required_columns.issubset(data.columns), "❌ Columns missing in data.csv!"
    
#Run the test
#python -m pytest tests/