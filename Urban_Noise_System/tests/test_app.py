import unittest

from backend.app import app


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def login(self, email="admin@noise.local", password="Admin@12345"):
        page = self.client.get("/login")
        with self.client.session_transaction() as session:
            token = session["csrf_token"]
        return self.client.post("/login", data={
            "email": email,
            "password": password,
            "csrf_token": token,
        })

    def test_health_is_public(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")

    def test_protected_route_requires_login(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)

    def test_csrf_rejects_json_mutation(self):
        response = self.client.post(
            "/api/measurements",
            json={"latitude": 22.5, "longitude": 88.3},
        )
        self.assertIn(response.status_code, (302, 403))

    def test_invalid_prediction_is_rejected(self):
        page = self.client.get("/login")
        self.assertEqual(page.status_code, 200)
        login = self.login()
        self.assertEqual(login.status_code, 302)
        with self.client.session_transaction() as session:
            token = session["csrf_token"]
        response = self.client.post(
            "/api/predict",
            json={"zone_type": "Invalid", "hour": 12, "mfcc": [1, 2, 3, 4, 5]},
            headers={"X-CSRF-Token": token},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
