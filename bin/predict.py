import os
import sys
import argparse
import joblib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import tensorflow as tf
from dna_activity.prepare import prepare_dataset
from dna_activity.utils import get_custom_objects

def main():
    parser = argparse.ArgumentParser(description="DNA Activity Predictor")
    parser.add_argument("--input", required=True, help="Input CSV/Excel file")
    parser.add_argument("--model", required=True, help="Path to .keras, .h5, or .joblib model")
    parser.add_argument("--output", default="predictions.csv", help="Output file name")
    args = parser.parse_args()

    if args.input.endswith('.csv'):
        df = pd.read_csv(args.input)
    else:
        df = pd.read_excel(args.input)
    
    print(f"Processing {len(df)} sequences...")
    X, _ = prepare_dataset(df, is_training=False)

    print(f"Loading model from {args.model}...")
    if args.model.endswith('.joblib'):
        model = joblib.load(args.model)
        X_flat = X.reshape(X.shape[0], -1)
        raw_predictions = model.predict(X_flat).flatten()
    else:
        model = tf.keras.models.load_model(args.model, custom_objects=get_custom_objects())
        raw_predictions = model.predict(X).flatten()

    regression_shift = 4.0
    predictions = np.array([max(0.0, score + regression_shift) for score in raw_predictions])

    df['predicted_activity'] = predictions
    df['rank'] = df['predicted_activity'].rank(ascending=False, method='min').astype(int)

    df.to_csv(args.output, index=False)
    print(f"Results saved to {args.output} (Rows kept in original order)")

if __name__ == "__main__":
    main()