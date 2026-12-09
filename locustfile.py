
import os
import json
from locust import HttpUser, task, between

class CICDFailureUser(HttpUser):
    host = "https://com774-cicd-endpoint.uksouth.inference.ml.azure.com"
    wait_time = between(1, 3)

    def on_start(self):
        self.api_key = os.environ.get("AZUREML_ENDPOINT_KEY")

        if not self.api_key:
            raise RuntimeError("AZUREML_ENDPOINT_KEY environment variable is missing.")

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        self.payload = {
            "data": [
                {
                    "repo": "home-assistant/core",
                    "event": "push",
                    "head_branch": "dev",
                    "additions": 73,
                    "deletions": 14,
                    "code_churn": 87,
                    "files_modified": 9,
                    "msg_len": 37,
                    "num_parents": 1.0,
                    "is_merge": False,
                    "time_since_last_commit": 7880.0,
                    "run_number": 7006.0
                }
            ]
        }

    @task
    def predict_workflow_failure(self):
        with self.client.post(
            "/score",
            data=json.dumps(self.payload),
            headers=self.headers,
            catch_response=True,
            name="Workflow failure prediction"
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}: {response.text}"
                )
                return

            try:
                result = response.json()

                if "predictions" not in result:
                    response.failure("Prediction response missing.")
                else:
                    response.success()

            except ValueError:
                response.failure("Invalid JSON response.")
