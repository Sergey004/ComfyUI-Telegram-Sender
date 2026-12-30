from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class PromptRun:
    prompt: dict
    extra_data: dict
    executor: object
    recorded_texts: dict = field(default_factory=dict)
    traces: dict = field(default_factory=dict)


current_run = ContextVar("telegram_prompt_run", default=None)


def find_save_node(prompt, node_id=None):
    """Resolve the output node whose ancestry should be captured.

    Accepts the currently executing node when it is one of the metadata
    output nodes, otherwise falls back to the first such node in the prompt.
    TelegramSender (the real save node) takes precedence over the legacy
    SaveImageWithMetaData shim.
    """
    if node_id is not None:
        key = node_id if node_id in prompt else str(node_id)
        if prompt.get(key, {}).get("class_type") in ("TelegramSender", "SaveImageWithMetaData"):
            return key
    for wanted in ("TelegramSender", "SaveImageWithMetaData"):
        for key, node in prompt.items():
            if node.get("class_type") == wanted:
                return key
    return None
