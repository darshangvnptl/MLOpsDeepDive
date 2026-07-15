import argparse
import numpy as np
import joblib
import json
from pathlib import Path



MODEL_PATH = Path('./artifacts/model.pkl')
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not foudn : {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def main():
    print("in main")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True,help="Feature list as JSON string. Example: \" [5.1,3.5,1.4,0.2] \" ")
    args = parser.parse_args()
    print(args)
    #Parse input
    try:
        features = json.loads(args.input)
    except json.JSONDecodeError:
        raise ValueError("Invalid input. Use JSON list, e.g. --input \" [5.1,3.5,1.4,0.2] \" ")
    
    X = np.array(features).reshape(1,-1)
    model = load_model()
    pred = model.predict(X)

    print (json.dumps({"prediction":pred.tolist()}))


if __name__ == "__main__":
    main()