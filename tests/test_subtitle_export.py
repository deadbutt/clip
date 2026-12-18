from __future__ import annotations

import json
import unittest

from moss_transcribe_diarize.subtitle import (
    SubtitleSegment,
    SubtitleStyle,
    export_ass,
    export_json,
    export_srt,
)
from moss_transcribe_diarize.subtitle.export import (
    SPEAKER_COLORS,
    display_line_budget_weight,
    format_ass_time,
    format_srt_time,
)
from moss_transcribe_diarize.subtitle.postprocess import _text_weight


class SubtitleExportTest(unittest.TestCase):
    def test_time_formatters(self):
        self.assertEqual(format_srt_time(3661.234), "01:01:01,234")
        self.assertEqual(format_ass_time(3661.23), "1:01:01.23")

    def test_export_srt(self):
        text = export_srt([SubtitleSegment("seg_0001", 0.5, 2.0, "S01", "hello")])

        self.assertIn("00:00:00,500 --> 00:00:02,000", text)
        self.assertIn("S01: hello", text)

    def test_export_srt_with_speaker_names(self):
        text = export_srt(
            [SubtitleSegment("seg_0001", 0.5, 2.0, "S01", "hello")],
            speaker_names={"S01": "Alice"},
        )

        self.assertIn("Alice: hello", text)

    def test_export_ass_wraps_lines_to_portrait_budget(self):
        # WrapStyle 2 下渲染器不换行；竖屏窄画面导出时按宽度+字号预算重折，
        # 保证每行不超画面（480 宽 48 号字 ≈ 7.3 权重 ≈ 15 个 ASCII 字符）。
        text = export_ass(
            [SubtitleSegment("seg_0001", 0.5, 5.0, "S00", "I put Celestial Magpie Angel searching for all the lost hopes")],
            style=SubtitleStyle(font_size=48),
            video_width=480,
            video_height=854,
        )

        budget = display_line_budget_weight(480, 48)
        dialogue = next(line for line in text.splitlines() if line.startswith("Dialogue"))
        display = dialogue.split(",", 9)[-1]
        self.assertIn(r"\N", display)
        for part in display.split(r"\N"):
            self.assertLessEqual(_text_weight(part), budget)

    def test_export_ass_keeps_landscape_lines_unwrapped(self):
        # 横屏预算足够容纳后处理产出的常规行时，不额外折行（行为保持不变）。
        source = "short subtitle line that fits"
        text = export_ass(
            [SubtitleSegment("seg_0001", 0.5, 5.0, "S00", source)],
            style=SubtitleStyle(font_size=48),
            video_width=1920,
            video_height=1080,
        )

        dialogue = next(line for line in text.splitlines() if line.startswith("Dialogue"))
        self.assertEqual(dialogue.split(",", 9)[-1], source)

    def test_export_ass_defaults_to_single_style(self):
        text = export_ass(
            [SubtitleSegment("seg_0001", 0.5, 2.0, "S01", "hello")],
            style=SubtitleStyle(font_size=42),
            video_width=1280,
            video_height=720,
        )

        self.assertIn("PlayResX: 1280", text)
        self.assertNotIn("Speaker_S01", text)
        self.assertIn("Dialogue: 0,0:00:00.50,0:00:02.00,Default", text)
        self.assertIn("hello", text)

    def test_export_ass_with_speaker_colors(self):
        # 单说话人时按说话人配色没有意义,回落到 Default(统一颜色)。
        single = export_ass(
            [SubtitleSegment("seg_0001", 0.5, 2.0, "S01", "hello")],
            style=SubtitleStyle(font_size=42, show_speaker=False, speaker_colors=True),
            video_width=1280,
            video_height=720,
        )
        self.assertNotIn("Speaker_S01", single)
        self.assertIn("Dialogue: 0,0:00:00.50,0:00:02.00,Default", single)

        # 多说话人时生成 per-speaker 样式并按说话人引用。
        multi = export_ass(
            [
                SubtitleSegment("seg_0001", 0.5, 2.0, "S01", "hello"),
                SubtitleSegment("seg_0002", 2.0, 3.5, "S02", "world"),
            ],
            style=SubtitleStyle(font_size=42, show_speaker=False, speaker_colors=True),
            video_width=1280,
            video_height=720,
        )
        self.assertIn("Style: Speaker_S01,Noto Sans CJK SC,42", multi)
        self.assertIn("Style: Speaker_S02,Noto Sans CJK SC,42", multi)
        self.assertIn("Dialogue: 0,0:00:00.50,0:00:02.00,Speaker_S01", multi)
        self.assertIn("Dialogue: 0,0:00:02.00,0:00:03.50,Speaker_S02", multi)

    def test_export_ass_with_speaker_color_overrides(self):
        # 覆盖色优先于调色板默认色;未指定的说话人仍用默认色。
        multi = export_ass(
            [
                SubtitleSegment("seg_0001", 0.5, 2.0, "S01", "hello"),
                SubtitleSegment("seg_0002", 2.0, 3.5, "S02", "world"),
            ],
            style=SubtitleStyle(
                font_size=42,
                show_speaker=False,
                speaker_colors=True,
                speaker_color_overrides={"S01": "&H0000FFFF"},  # 纯红(ABGR)
            ),
            video_width=1280,
            video_height=720,
        )
        # S01 样式行使用覆盖色(ass style 颜色位于第 9 个字段)
        s01_line = next(line for line in multi.splitlines() if line.startswith("Style: Speaker_S01,"))
        self.assertIn("&H0000FFFF", s01_line)
        # S02 未覆盖,仍是调色板第 2 色
        s02_line = next(line for line in multi.splitlines() if line.startswith("Style: Speaker_S02,"))
        self.assertIn(SPEAKER_COLORS[1], s02_line)

        # from_dict 往返:非法颜色被过滤,合法颜色保留。
        style = SubtitleStyle.from_dict(
            {"speaker_color_overrides": {"S01": "&H0000FFFF", "S02": "red", "S03": "&H00FF0000"}}
        )
        self.assertEqual(style.speaker_color_overrides, {"S01": "&H0000FFFF", "S03": "&H00FF0000"})

    def test_export_ass_with_speaker_names(self):
        text = export_ass(
            [SubtitleSegment("seg_0001", 0.5, 2.0, "S01", "hello")],
            style=SubtitleStyle(font_size=42, show_speaker=True, speaker_names={"S01": "Alice"}),
            video_width=1280,
            video_height=720,
        )

        self.assertIn("Alice: hello", text)

    def test_export_ass_merges_overlapping_segments_into_multiline_events(self):
        text = export_ass(
            [
                SubtitleSegment("seg_0001", 1.0, 5.0, "S01", "first"),
                SubtitleSegment("seg_0002", 3.0, 4.0, "S02", "second"),
            ],
            style=SubtitleStyle(show_speaker=False, speaker_colors=False),
        )

        self.assertIn("Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,first", text)
        self.assertIn("Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,first\\Nsecond", text)
        self.assertIn("Dialogue: 0,0:00:04.00,0:00:05.00,Default,,0,0,0,,first", text)

    def test_export_json(self):
        data = json.loads(export_json([SubtitleSegment("seg_0001", 0, 1, "S01", "hello")]))

        self.assertEqual(data[0]["id"], "seg_0001")
        self.assertEqual(data[0]["text"], "hello")


if __name__ == "__main__":
    unittest.main()
