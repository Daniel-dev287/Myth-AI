import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
API = ROOT / "apps" / "api"


class TestDeploymentConfig(unittest.TestCase):
    def test_tools_schema_strict_and_valid(self):
        data = json.loads((API / "tools_schema.json").read_text(encoding="utf-8"))
        self.assertIsInstance(data, list)
        for item in data:
            name = item["function"]["name"]
            params = item["function"]["parameters"]
            self.assertFalse(params.get("additionalProperties", True), name)
            for prop_name, prop in (params.get("properties") or {}).items():
                if "type" in prop:
                    self.assertIsInstance(
                        prop["type"], str,
                        f"{name}.{prop_name}.type harus string tunggal (kompatibel provider OpenAI-compatible)",
                    )

    def test_no_verify_false_in_web_tools(self):
        text = (API / "web_tools.py").read_text(encoding="utf-8")
        self.assertNotIn("verify=False", text)

    def test_docker_compose_no_hardcoded_db_password(self):
        text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertNotRegex(text, r"(?m)^\s*MYSQL_ROOT_PASSWORD:\s*(?!\$\{)\S")
        self.assertNotRegex(text, r"(?m)^\s*MYSQL_PASSWORD:\s*(?!\$\{)\S")
        self.assertIn("127.0.0.1:", text)

    def test_dockerfile_non_root_and_dockerignore(self):
        df = (API / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(df, r"(?m)^USER\s+\S+")
        self.assertTrue((API / ".dockerignore").exists())
        di = (API / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn(".env", di)

    def test_gitignore_ignores_env(self):
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertRegex(gi, r"(?m)^\.env$")
        self.assertTrue((ROOT / ".env.example").exists())

    def test_auth_env_documented_and_required_in_compose(self):
        example = (ROOT / ".env.example").read_text(encoding="utf-8")
        for key in ("APP_PASSWORD", "SESSION_SECRET", "INTERNAL_API_TOKEN", "SESSION_DAYS", "MAX_UPLOAD_MB", "RATE_LIMIT_GLOBAL_PER_MIN"):
            self.assertIn(key, example)
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("SESSION_SECRET: ${SESSION_SECRET:?", compose)
        self.assertIn("INTERNAL_API_TOKEN: ${INTERNAL_API_TOKEN:?", compose)
        self.assertIn("APP_PASSWORD: ${APP_PASSWORD:?", compose)

    def test_ollama_removed_from_stack_and_config(self):
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertNotIn("ollama/ollama", compose)
        self.assertNotIn("OLLAMA_HOST", compose)
        example = (ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("OLLAMA_HOST", example)
        self.assertNotIn("qwen3.5:4b", example)
        req = (API / "requirements.txt").read_text(encoding="utf-8")
        self.assertNotIn("ollama==", req)

    def test_requirements_has_xlrd_and_pinned(self):
        req = (API / "requirements.txt").read_text(encoding="utf-8").splitlines()
        names = [r.strip() for r in req if r.strip() and not r.startswith("#")]
        self.assertTrue(any(r.startswith("xlrd") for r in names))
        self.assertTrue(all("==" in r for r in names), "Semua dependency harus dipin dengan ==")


if __name__ == "__main__":
    unittest.main()