import unittest
from unittest.mock import MagicMock, patch

import requests

from config import get_settings
from web_tools import _validate_url, web_fetch, web_search


class TestWebSecurity(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()

    def test_reject_private_localhost_metadata(self):
        bad_ips = [
            "127.0.0.1", "10.0.0.5", "172.16.0.1", "192.168.1.1",
            "169.254.169.254", "::1", "fe80::1",
        ]
        for ip in bad_ips:
            ok, err = _validate_url(f"http://{ip}/", self.settings)
            self.assertFalse(ok, f"harusnya ditolak: {ip}")

    def test_reject_non_http_scheme(self):
        ok, _ = _validate_url("file:///etc/passwd", self.settings)
        self.assertFalse(ok)
        ok, _ = _validate_url("ftp://example.com/file", self.settings)
        self.assertFalse(ok)

    def test_reject_dns_resolving_to_private(self):
        def fake_resolver(host, port, *args, **kwargs):
            return [(2, 1, 6, "", ("192.168.0.10", port))]

        ok, err = _validate_url("https://example.com/", self.settings, resolver=fake_resolver)
        self.assertFalse(ok)
        self.assertEqual(err.error_type, "ssrf_blocked")

    @patch("web_tools.socket.getaddrinfo")
    @patch("web_tools.requests.Session.get")
    def test_https_valid_succeeds_and_extracts(self, mock_get, mock_dns):
        mock_dns.return_value = [(2, 1, 6, "", ("93.184.216.34", 443))]
        resp = MagicMock()
        resp.status_code = 200
        resp.url = "https://example.com/artikel"
        resp.headers = {"Content-Type": "text/html", "Content-Length": "100"}
        resp.encoding = "utf-8"
        resp.iter_content.return_value = [b"<html><head><title>Judul</title></head><body><article><p>Halo dunia ini adalah artikel panjang sekali.</p></article></body></html>"]
        mock_get.return_value = resp

        res = web_fetch("https://example.com/artikel")
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.data["title"], "Judul")
        self.assertIn("Halo dunia", res.data["text"])

    @patch("web_tools.socket.getaddrinfo")
    @patch("web_tools.requests.Session.get")
    def test_invalid_tls_fails(self, mock_get, mock_dns):
        mock_dns.return_value = [(2, 1, 6, "", ("93.184.216.34", 443))]
        mock_get.side_effect = requests.exceptions.SSLError("cert failed")
        res = web_fetch("https://example.com/")
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "tls_error")

    @patch("web_tools.socket.getaddrinfo")
    @patch("web_tools.requests.Session.get")
    def test_redirect_to_blocked_rejected(self, mock_get, mock_dns):
        def resolver(host, port, *args, **kwargs):
            if host == "example.com":
                return [(2, 1, 6, "", ("93.184.216.34", 443))]
            return [(2, 1, 6, "", ("127.0.0.1", port))]

        with patch("web_tools._validate_url", side_effect=lambda url, s: _validate_url(url, s, resolver=resolver)):
            resp = MagicMock()
            resp.status_code = 302
            resp.headers = {"Location": "http://localhost/secret"}
            resp.close = MagicMock()
            mock_get.return_value = resp
            res = web_fetch("https://example.com/")
            self.assertFalse(res.ok)
            self.assertEqual(res.error_type, "ssrf_blocked")

    @patch("web_tools.socket.getaddrinfo")
    @patch("web_tools.requests.Session.get")
    def test_binary_content_rejected(self, mock_get, mock_dns):
        mock_dns.return_value = [(2, 1, 6, "", ("93.184.216.34", 443))]
        resp = MagicMock()
        resp.status_code = 200
        resp.url = "https://example.com/file.pdf"
        resp.headers = {"Content-Type": "application/pdf"}
        resp.close = MagicMock()
        mock_get.return_value = resp
        res = web_fetch("https://example.com/file.pdf")
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "unsupported_content")

    @patch("web_tools.socket.getaddrinfo")
    @patch("web_tools.requests.Session.get")
    def test_response_size_limit(self, mock_get, mock_dns):
        mock_dns.return_value = [(2, 1, 6, "", ("93.184.216.34", 443))]
        resp = MagicMock()
        resp.status_code = 200
        resp.url = "https://example.com/"
        resp.headers = {"Content-Type": "text/plain", "Content-Length": str(10**9)}
        resp.close = MagicMock()
        mock_get.return_value = resp
        res = web_fetch("https://example.com/")
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "too_large")

    @patch("ddgs.ddgs.DDGS.text", side_effect=RuntimeError("network down"))
    def test_search_typed_error(self, _):
        res = web_search("test")
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "network_error")
        self.assertTrue(res.retryable)


if __name__ == "__main__":
    unittest.main()