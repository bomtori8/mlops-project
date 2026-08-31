from google.cloud import aiplatform

PROJECT_ID = "proj-andong04-108097537779"
LOCATION = "us-central1"
BUCKET_URI = "gs://bomtori8-mlops-bucket"

aiplatform.init(project=PROJECT_ID, location=LOCATION, staging_bucket=BUCKET_URI)

job = aiplatform.CustomContainerTrainingJob(
    display_name="produce-training-job",
    container_uri="us-central1-docker.pkg.dev/proj-andong04-108097537779/produce-classifier-repo/mlops-train:v1",
    model_serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-6:latest",
)

model = job.run(
    model_display_name="produce-trained-model",
    replica_count=1,
    machine_type="n1-standard-4",
)

print(f"학습 완료. 모델 리소스 이름: {model.resource_name}")