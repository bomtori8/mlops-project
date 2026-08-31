from google.cloud import aiplatform

PROJECT_ID = "proj-andong04-108097537779"
LOCATION = "us-central1"
ENDPOINT_RESOURCE_NAME = "projects/1059869862278/locations/us-central1/endpoints/4163881870469103616"

aiplatform.init(project=PROJECT_ID, location=LOCATION)

endpoint = aiplatform.Endpoint(ENDPOINT_RESOURCE_NAME)
endpoint.undeploy_all()
print("모델 배포 해제 완료")

endpoint.delete()
print("Endpoint 삭제 완료")