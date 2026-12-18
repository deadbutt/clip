from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from moss_transcribe_diarize.app.ffmpeg import (
    FFmpegAvailability,
    burn_ass_subtitles,
    detect_ffmpeg,
    probe_video_size,
)


class FFmpegTest(unittest.TestCase):
    def _burn_command(self, streams):
        tools = FFmpegAvailability(ffmpeg="ffmpeg", ffprobe="ffprobe")
        with TemporaryDirectory() as tmp, patch(
            "moss_transcribe_diarize.app.ffmpeg.detect_ffmpeg", return_value=tools,
        ), patch(
            "moss_transcribe_diarize.app.ffmpeg.probe_media",
            return_value={"streams": streams, "format": {"duration": "12.5"}},
        ), patch("moss_transcribe_diarize.app.ffmpeg._run_ffmpeg_with_progress") as run:
            burn_ass_subtitles("input.mkv", "review.ass", Path(tmp) / "out.mp4")
        self.assertEqual(run.call_args.kwargs["duration"], 12.5)
        return run.call_args.args[0]

    def test_full_burn_caps_video_bitrate_and_preserves_aac_in_mixed_audio(self):
        command = self._burn_command([
            {"codec_type": "video", "bit_rate": "4000000"},
            {"codec_type": "audio", "codec_name": "opus"},
            {"codec_type": "audio", "codec_name": "aac"},
        ])
        self.assertEqual(command[command.index("-maxrate") + 1], "5400000")
        self.assertEqual(command[command.index("-bufsize") + 1], "10800000")
        self.assertEqual(command[command.index("-fps_mode:v") + 1], "passthrough")
        self.assertEqual(command[command.index("-c:a") + 1], "aac")
        self.assertEqual(command[command.index("-c:a:1") + 1], "copy")
        self.assertNotIn("-c:a:0", command)

    def test_full_burn_accepts_silent_video_without_a_reported_bitrate(self):
        command = self._burn_command([{"codec_type": "video", "bit_rate": "N/A"}])
        self.assertIn("0:a?", command)
        self.assertNotIn("-maxrate", command)
        self.assertNotIn("copy", command)

    def test_detect_ffmpeg_reports_missing_tools(self):
        with patch("shutil.which", return_value=None), patch(
            "moss_transcribe_diarize.app.ffmpeg._detect_portable_ffmpeg",
            return_value=FFmpegAvailability(ffmpeg=None, ffprobe=None),
        ):
            availability = detect_ffmpeg()

        self.assertFalse(availability.available)
        self.assertEqual(availability.to_dict()["available"], False)

    def test_detect_ffmpeg_prefers_portable_copy(self):
        portable = FFmpegAvailability(ffmpeg=r"X:\tools\ffmpeg.exe", ffprobe=r"X:\tools\ffprobe.exe")
        with patch("shutil.which", return_value=r"C:\bin\ffmpeg.exe"), patch(
            "moss_transcribe_diarize.app.ffmpeg._detect_portable_ffmpeg",
            return_value=portable,
        ):
            availability = detect_ffmpeg()

        self.assertEqual(availability, portable)

    def test_probe_video_size_returns_default_without_ffprobe(self):
        with patch("moss_transcribe_diarize.app.ffmpeg.detect_ffmpeg") as mocked:
            mocked.return_value.ffprobe = None
            self.assertEqual(probe_video_size("missing.mp4"), (1920, 1080))

    def _probe_with_media(self, media):
        with patch("moss_transcribe_diarize.app.ffmpeg.probe_media", return_value=media):
            return probe_video_size("clip.mp4")

    def test_probe_video_size_swaps_dimensions_for_displaymatrix_rotation(self):
        # 竖拍手机视频常见"横屏编码 + 旋转 90°"：ffmpeg 解码自动转正，
        # 探测出的显示尺寸必须对调，否则 PlayRes 与帧不符。
        media = {
            "streams": [{
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90.0}],
            }]
        }
        self.assertEqual(self._probe_with_media(media), (1080, 1920))

    def test_probe_video_size_swaps_dimensions_for_legacy_rotate_tag(self):
        media = {
            "streams": [{
                "codec_type": "video",
                "width": 1280,
                "height": 720,
                "tags": {"rotate": "270"},
            }]
        }
        self.assertEqual(self._probe_with_media(media), (720, 1280))

    def test_probe_video_size_ignores_180_rotation(self):
        media = {
            "streams": [{
                "codec_type": "video",
                "width": 1280,
                "height": 720,
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": 180.0}],
            }]
        }
        self.assertEqual(self._probe_with_media(media), (1280, 720))

    def test_probe_video_size_without_rotation_unchanged(self):
        media = {"streams": [{"codec_type": "video", "width": 480, "height": 854}]}
        self.assertEqual(self._probe_with_media(media), (480, 854))


if __name__ == "__main__":
    unittest.main()
