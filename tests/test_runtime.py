import unittest
from unittest.mock import patch

from ada.runtime import AdaRuntime, generate


class RuntimeTests(unittest.TestCase):
    @patch("ada.runtime.generate", return_value="Hi! I'm Ada ✨")
    def test_chat_updates_history(self, mocked_generate):
        ada = AdaRuntime()
        result = ada.chat("Hello Ada")
        self.assertEqual(result, "Hi! I'm Ada ✨")
        self.assertEqual(ada.messages[-1]["role"], "assistant")
        mocked_generate.assert_called_once()

    def test_reset_keeps_system_prompt(self):
        ada = AdaRuntime()
        ada.messages.append({"role": "user", "content": "test"})
        ada.reset()
        self.assertEqual(len(ada.messages), 1)
        self.assertEqual(ada.messages[0]["role"], "system")


if __name__ == "__main__":
    unittest.main()
