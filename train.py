import os
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

def train():
    print("모델 학습을 시작합니다.")

    data = load_iris()
    X, y = data.data, data.target

    model = LogisticRegression(max_iter=200)
    model.fit(X, y)

    model_dir = os.environ.get("AIP_MODEL_DIR", "./model_output")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "model.joblib"))

    print(f"학습 완료. 모델 저장 위치: {model_dir}")

if __name__ == "__main__":
    train()