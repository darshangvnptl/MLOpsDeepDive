from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

import joblib
import os
import json



def main():
    # Load the iris dataset
    iris_dataset = load_iris()
    X,y = iris_dataset.data , iris_dataset.target


    # Split the dataset into training and testing sets
    X_train, X_test , y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

    # Train the algorithm and get the model
    model = LogisticRegression(max_iter=200)
    mdoel = model.fit(X_train, y_train)

    # Save the model
    os.makedirs("artifacts", exist_ok=True)
    model_path = os.path.join("artifacts" , "model.pkl")
    joblib.dump(model, model_path)

    # Save metrics
    acc = mdoel.score(X_test, y_test)
    metrics = {"accuracy" : float(acc)}
    with open (os.path.join("artifacts", "metrics.json"),"w") as f:
        json.dump(metrics, f)
    
    print(f"Save model to {model_path}")
    print(f"Test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()