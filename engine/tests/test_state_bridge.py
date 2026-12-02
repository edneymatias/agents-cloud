import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine.state import (
    load_cloud_status,
    local_state_dir,
    save_cloud_status,
    write_opencode_overlay,
    write_pi_overlay,
)


class TestStateBridge(unittest.TestCase):
    def test_bridge_preserves_local_models_and_exposes_fantasi_flowtunes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "XDG_STATE_HOME": os.path.join(tmp, "state"),
                "XDG_CONFIG_HOME": os.path.join(tmp, "config"),
                "PI_CODING_AGENT_DIR": os.path.join(tmp, "pi-agent"),
            }
            Path(env["PI_CODING_AGENT_DIR"]).mkdir(parents=True, exist_ok=True)
            with mock.patch.dict(os.environ, env, clear=False):
                # Seed an existing local model in agent-local/status.json.
                ldir = local_state_dir()
                ldir.mkdir(parents=True, exist_ok=True)
                (ldir / "status.json").write_text(
                    json.dumps(
                        {
                            "models": {
                                "existing-local": {
                                    "recipe": "existing-local",
                                    "kind": "text",
                                    "unit": "active",
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )

                cloud_status = load_cloud_status()
                cloud_status["models"] = {
                    "glm-5.3-flash-colab-g4": {
                        "recipe": "glm-5.3-flash-colab-g4",
                        "name": "GLM-5.3 Flash",
                        "kind": "text",
                        "provider": "colab",
                        "gpu": "G4",
                        "port": 18100,
                        "endpoint": "http://127.0.0.1:18100/v1",
                        "unit": "active",
                        "ctx": 131072,
                    },
                    "flux2-klein-4b-colab": {
                        "recipe": "flux2-klein-4b-colab",
                        "name": "FLUX.2 Klein 4B",
                        "kind": "image",
                        "edit": True,
                        "provider": "colab",
                        "gpu": "G4",
                        "port": 1234,
                        "endpoint": "http://127.0.0.1:1234",
                        "unit": "active",
                    },
                    "ace-step-1.5-turbo-colab": {
                        "recipe": "ace-step-1.5-turbo-colab",
                        "name": "ACE-Step 1.5 Turbo",
                        "kind": "music",
                        "vocals": True,
                        "provider": "colab",
                        "gpu": "G4",
                        "port": 8085,
                        "endpoint": "http://127.0.0.1:8085",
                        "unit": "active",
                    },
                }
                save_cloud_status(cloud_status, sync_bridge=True)

                bridged = json.loads((ldir / "status.json").read_text(encoding="utf-8"))
                self.assertIn("existing-local", bridged["models"])
                self.assertIn("flux2-klein-4b-colab", bridged["models"])
                self.assertIn("ace-step-1.5-turbo-colab", bridged["models"])
                self.assertEqual(bridged["models"]["flux2-klein-4b-colab"]["port"], 1234)
                self.assertTrue(bridged["models"]["ace-step-1.5-turbo-colab"]["vocals"])

                pi_path, pi_prov, pi_model = write_pi_overlay("glm-5.3-flash-colab-g4", cloud_status)
                self.assertTrue(Path(pi_path).is_file())
                self.assertEqual(pi_prov, "omarchy-cloud-colab")
                self.assertEqual(pi_model, "glm-5.3-flash-colab-g4")

                oc_path, oc_prov, _ = write_opencode_overlay("glm-5.3-flash-colab-g4", cloud_status)
                self.assertTrue(Path(oc_path).is_file())
                self.assertEqual(oc_prov, "omarchy-cloud-colab")


if __name__ == "__main__":
    unittest.main()
