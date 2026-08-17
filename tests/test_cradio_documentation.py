import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ("", ".zh", ".ja", ".pt-BR", ".es", ".hi")
CRADIO_URI = "radio:c-radio_v4-h:adaptor=siglip2-g"


class CRadioDocumentationTests(unittest.TestCase):
    def test_image_repa_guides_cover_krea_cradio_operations_in_every_language(self):
        required = (
            CRADIO_URI,
            "nvidia/C-RADIOv4-H",
            "siglip2-g",
            "Krea 2",
            "Hugging Face",
            "512",
            "U-REPA",
            "config/examples/krea2/krea2-peft-cradio-sapiens-v1.json",
            "scripts/merge_krea_experimental_preset.py",
        )
        for suffix in LANGUAGES:
            path = REPOSITORY_ROOT / f"documentation/experimental/IMAGE_REPA{suffix}.md"
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                for phrase in required:
                    self.assertIn(phrase, text)
                self.assertRegex(text, r"(?i)(fatal|stop|fail|error|detiene|falla|erro|erreur|停止|错误|失敗|エラー)")
                self.assertRegex(text, r"(?i)(cache|caché|缓存|キャッシュ|कैश)")
                self.assertRegex(text, r"(?i)(VRAM|GPU memory|memoria GPU|メモリ|显存|वीआरएएम)")

    def test_options_guides_expose_provider_uri_and_legacy_alias_in_every_language(self):
        for suffix in LANGUAGES:
            path = REPOSITORY_ROOT / f"documentation/OPTIONS{suffix}.md"
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertIn(CRADIO_URI, text)
                self.assertIn("--crepa_encoder", text)
                self.assertIn("--crepa_model", text)
                self.assertIn("nvidia/C-RADIOv4-H", text)


if __name__ == "__main__":
    unittest.main()
