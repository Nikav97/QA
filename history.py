import os
import json
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import messages_from_dict, messages_to_dict

HISTORY_DIR = "chat_history"
os.makedirs(HISTORY_DIR, exist_ok=True)


class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, session_id: str):
        self.file_path = os.path.join(HISTORY_DIR, f"{session_id}.json")
        self.messages = []
        self._load()

    def _load(self):
        if os.path.exists(self.file_path):
            with open(self.file_path, "r") as f:
                self.messages = messages_from_dict(json.load(f))

    def _save(self):
        with open(self.file_path, "w") as f:
            json.dump(messages_to_dict(self.messages), f, indent=2)

    def add_message(self, message):
        self.messages.append(message)
        self._save()

    def clear(self):
        self.messages = []
        self._save()