from __future__ import annotations

import unittest

from rt_agent.tts import TtsPlayer, _language_type, tts_endpoint


class EndpointTests(unittest.TestCase):
    def test_shared_endpoint(self) -> None:
        self.assertEqual(
            tts_endpoint("https://maas.qianwenaiapi.com/compatible-mode/v1"),
            "https://maas.qianwenaiapi.com/api/v1/services/aigc/multimodal-generation/generation",
        )

    def test_official_endpoint(self) -> None:
        self.assertEqual(
            tts_endpoint(
                "https://llm-abc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
            ),
            "https://llm-abc.cn-beijing.maas.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
        )

    def test_language_detection(self) -> None:
        self.assertEqual(_language_type("今天天气不错，适合出门。"), "Chinese")
        self.assertEqual(_language_type("The weather is nice today."), "English")


class PlayerTests(unittest.TestCase):
    def test_disabled_player_is_silent(self) -> None:
        player = TtsPlayer(base_url="", key="", engine="off", enabled=False)
        self.assertFalse(player.speak("你好"))
        self.assertFalse(player.speaking())
        player.close()

    def test_stop_without_playback_is_safe(self) -> None:
        player = TtsPlayer(base_url="", key="", engine="say")
        player.stop()
        self.assertFalse(player.speaking())
        player.close()


if __name__ == "__main__":
    unittest.main()
