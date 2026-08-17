"""Regression tests for Selenium browser availability detection."""

import unittest
from unittest.mock import patch

from tests.selenium_support import _is_browser_available


class SeleniumSupportTests(unittest.TestCase):
    def test_google_chrome_is_a_valid_selenium_manager_browser(self):
        def which(name):
            return "/usr/bin/google-chrome" if name == "google-chrome" else None

        with patch("shutil.which", side_effect=which):
            self.assertTrue(_is_browser_available("chrome"))


if __name__ == "__main__":
    unittest.main()
