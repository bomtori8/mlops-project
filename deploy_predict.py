from google.cloud import aiplatform

PROJECT_ID = "proj-andong04-108097537779"
LOCATION = "us-central1"
MODEL_RESOURCE_NAME = "projects/1059869862278/locations/us-central1/models/8108881212417769472"

aiplatform.init(project=PROJECT_ID, location=LOCATION)

# 1. 학습된 모델 가져오기
model = aiplatform.Model(MODEL_RESOURCE_NAME)

# 2. Endpoint 생성
endpoint = aiplatform.Endpoint.create(display_name="mlops-endpoint")
print(f"Endpoint 생성 완료: {endpoint.resource_name}")

# 3. 모델을 Endpoint에 배포 (몇 분 소요)
model.deploy(
    endpoint=endpoint,
    deployed_model_display_name="mlops-model-deployment",
    machine_type="n1-standard-4",
    min_replica_count=1,
    max_replica_count=1,
)
print("배포 완료")

# 4. 예측 요청 (iris 데이터 특징 4개: 꽃받침 길이, 꽃받침 너비, 꽃잎 길이, 꽃잎 너비)
prediction = endpoint.predict(instances=[[5.1, 3.5, 1.4, 0.2]])
print("예측 결과:", prediction.predictions)