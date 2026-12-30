# Copyright (C) 2026 Lorenzo Boccaccia
# SPDX-License-Identifier: GPL-3.0-or-later

import unittest
from app import app

class TestCSP(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()

    def test_csp_header(self):
        response = self.app.get('/')
        self.assertIn('Content-Security-Policy', response.headers)
        csp = response.headers['Content-Security-Policy']
        self.assertIn("default-src 'self'", csp)
        self.assertIn("script-src 'self'", csp)
        self.assertIn("style-src 'self' 'unsafe-inline'", csp)
        self.assertIn("img-src 'self' data:", csp)
        self.assertIn("connect-src 'self'", csp)

    def test_no_inline_script(self):
        response = self.app.get('/')
        content = response.data.decode('utf-8')
        self.assertIn('src="/static/script.js"', content)
        self.assertNotIn('const form = document.getElementById("filter-form");', content)
        self.assertNotIn('function deleteBucket()', content)
        self.assertNotIn('onclick="deleteBucket()"', content)
        self.assertNotIn('onclick="adjustRaceLength(-1)"', content)

if __name__ == '__main__':
    unittest.main()
