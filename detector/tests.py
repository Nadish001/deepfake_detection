from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

import numpy as np

from .views import _split_audio


class DetectorPageTests(TestCase):
    def setUp(self):
        from django.contrib.auth import get_user_model

        self.user = get_user_model().objects.create_user(
            username="detector-user",
            password="secure-test-password-123",
        )

    def test_homepage_links_to_both_detectors(self):
        response = self.client.get(reverse("home"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "/audio")
        self.assertContains(response, "/video")

    def test_login_page_loads(self):
        response = self.client.get(reverse("login"))

        self.assertEqual(response.status_code, 200)

    def test_audio_page_requires_sign_in(self):
        response = self.client.get(reverse("audio"))

        self.assertRedirects(
            response,
            f"{reverse('login')}?next={reverse('audio')}",
        )

    def test_video_page_requires_sign_in(self):
        response = self.client.get(reverse("video"))

        self.assertRedirects(
            response,
            f"{reverse('login')}?next={reverse('video')}",
        )

    def test_signed_in_detector_pages_load_without_ml_dependencies(self):
        self.client.force_login(self.user)

        audio_response = self.client.get(reverse("audio"))
        video_response = self.client.get(reverse("video"))

        self.assertEqual(audio_response.status_code, 200)
        self.assertEqual(video_response.status_code, 200)

    @patch("detector.views._analyze_audio", return_value=("REAL", 0.1))
    def test_audio_upload_is_deleted_after_analysis(self, analyze_audio):
        self.client.force_login(self.user)
        with TemporaryDirectory() as temp_dir:
            saved_path = Path(temp_dir) / "sample.wav"
            saved_path.write_bytes(b"temporary audio")
            with patch("detector.views._save_upload", return_value=saved_path):
                response = self.client.post(
                    reverse("audio"),
                    {"file": SimpleUploadedFile("sample.wav", b"audio")},
                )

            self.assertEqual(response.status_code, 200)
            self.assertContains(response, "REAL")
            self.assertFalse(saved_path.exists())
            analyze_audio.assert_called_once_with(saved_path)

    def test_audio_chunking_keeps_and_pads_the_final_partial_chunk(self):
        chunks = _split_audio(np.arange(5), 4)

        self.assertEqual(len(chunks), 2)
        np.testing.assert_array_equal(chunks[0], np.array([0, 1, 2, 3]))
        np.testing.assert_array_equal(chunks[1], np.array([4, 0, 0, 0]))

    def test_unsupported_audio_upload_is_rejected(self):
        self.client.force_login(self.user)
        response = self.client.post(
            reverse("audio"),
            {"file": SimpleUploadedFile("sample.txt", b"not audio")},
            follow=True,
        )

        self.assertContains(response, "Unsupported audio format.")

    def test_unsupported_video_upload_is_rejected(self):
        self.client.force_login(self.user)
        response = self.client.post(
            reverse("video"),
            {"file": SimpleUploadedFile("sample.txt", b"not video")},
            follow=True,
        )

        self.assertContains(response, "Unsupported video format.")

    @patch("detector.views.MAX_UPLOAD_BYTES", 1)
    def test_oversized_audio_upload_is_rejected(self):
        self.client.force_login(self.user)
        response = self.client.post(
            reverse("audio"),
            {"file": SimpleUploadedFile("sample.wav", b"too large")},
            follow=True,
        )

        self.assertContains(response, "Audio files must be 50 MB or smaller.")

    @patch("detector.views.MAX_UPLOAD_BYTES", 1)
    def test_oversized_video_upload_is_rejected(self):
        self.client.force_login(self.user)
        response = self.client.post(
            reverse("video"),
            {"file": SimpleUploadedFile("sample.mp4", b"too large")},
            follow=True,
        )

        self.assertContains(response, "Video files must be 50 MB or smaller.")
