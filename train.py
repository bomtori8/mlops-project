"""
손글씨 숫자 인식 모델 학습 코드

- scikit-learn의 load_digits() 데이터셋 사용
- RandomForestClassifier 학습
- model.joblib 생성
- Vertex AI에서 실행된 경우 Cloud Storage에 모델 업로드
"""

import os
from pathlib import Path

import joblib
from google.cloud import storage
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


MODEL_FILENAME = "model.joblib"


def upload_file_to_gcs(
    local_path: str,
    gcs_uri: str,
) -> None:
    """로컬 파일을 Cloud Storage에 업로드한다."""

    if not gcs_uri.startswith("gs://"):
        raise ValueError(
            f"올바르지 않은 Cloud Storage URI: {gcs_uri}"
        )

    path_without_scheme = gcs_uri[5:]
    bucket_name, blob_name = (
        path_without_scheme.split("/", 1)
    )

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(local_path)


def main() -> None:
    # ------------------------------------------
    # 1. 손글씨 숫자 데이터 준비
    # ------------------------------------------
    digits = load_digits()

    X = digits.data
    y = digits.target

    print("전체 데이터 수:", len(X))
    print("입력 데이터 크기:", X.shape)
    print("정답 데이터 크기:", y.shape)

    # ------------------------------------------
    # 2. 훈련 데이터와 테스트 데이터 분리
    # ------------------------------------------
    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
    )

    print("학습 데이터 수:", len(X_train))
    print("테스트 데이터 수:", len(X_test))

    # ------------------------------------------
    # 3. Random Forest 모델 생성
    # ------------------------------------------
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )

    # ------------------------------------------
    # 4. 모델 학습
    # ------------------------------------------
    print("모델 학습 시작")
    model.fit(X_train, y_train)
    print("모델 학습 완료")

    # ------------------------------------------
    # 5. 모델 평가
    # ------------------------------------------
    predictions = model.predict(X_test)
    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    print(f"테스트 정확도: {accuracy:.4f}")

    # ------------------------------------------
    # 6. 모델 파일 저장
    # ------------------------------------------
    artifact_path = Path(MODEL_FILENAME)

    joblib.dump(
        model,
        artifact_path,
    )

    print(
        "모델 파일 생성:",
        artifact_path.resolve(),
    )

    # ------------------------------------------
    # 7. Vertex AI 실행인 경우
    #    Cloud Storage 업로드
    # ------------------------------------------
    model_dir = os.environ.get(
        "AIP_MODEL_DIR"
    )

    if model_dir:
        model_uri = (
            f"{model_dir.rstrip('/')}/"
            f"{MODEL_FILENAME}"
        )

        upload_file_to_gcs(
            str(artifact_path),
            model_uri,
        )

        print(
            "Cloud Storage 모델 저장 위치:",
            model_uri,
        )
    else:
        print(
            "로컬 실행: "
            "model.joblib 파일을 "
            "현재 폴더에 저장함"
        )


if __name__ == "__main__":
    main()