import asyncio
from types import SimpleNamespace
from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async
from vllm.parser.qwen4 import qwen4_config

cfg = SimpleNamespace(enable_prompt_embeds=False, hf_config=SimpleNamespace(), multimodal_config=None)
parts = [{"type": "text", "text": part} for part in ("left", "right")]
msgs = [{"role": "tool", "tool_call_id": "a", "content": parts}]
sync = parse_chat_messages(msgs, cfg, "openai", normalize_for_jinja=False)[0]
other = asyncio.run(parse_chat_messages_async(msgs, cfg, "openai", normalize_for_jinja=False))[0]
assert sync == other and sync[0]["content"] == parts, sync
assert isinstance(parse_chat_messages(msgs, cfg, "openai")[0][0]["content"], str)
assert qwen4_config(True).initial_state != qwen4_config(False).initial_state
print("Native tool parts, async, Jinja default and parser states OK")
