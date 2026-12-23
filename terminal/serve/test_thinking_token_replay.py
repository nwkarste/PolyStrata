"""A replayed thinking block is spliced back as the original token ids this server wrote it with (not
re-tokenized), so the KV prefix does not diverge at the block and later turns do not re-read it.

    python -m unittest serve.test_thinking_token_replay -v
"""
import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve.server import ByteTokenizer, IM_END, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
CHAT = [
    {"role": "user", "content": "Think of a number."},
    {"role": "assistant", "reasoning_content": "The number is 42.", "content": "42"},
    {"role": "user", "content": "Goodbye."},
]


class ThinkByteTokenizer(ByteTokenizer):
    """ByteTokenizer with the think markers as single special tokens (as the real Qwen4 tokenizer has them),
    so the thinking-token splice can be exercised.  Plain ByteTokenizer encodes them as bytes, where the splice
    is (correctly) a no-op."""
    SPECIALS = list(ByteTokenizer.SPECIALS) + [
        chr(60) + "think" + chr(62),        # 
        chr(60) + "/think" + chr(62),       # 
    ]


def thinking_block(svc, ids):
    """The ids between the first  and the  that follows it."""
    open_id, close_id = svc._think_marker_ids()
    o = ids.index(open_id)
    c = ids.index(close_id, o + 1)
    return ids[o + 1:c]


def answer_block(svc, ids):
    """The ids between the first  and the im_end sequence that ends the answer (a spliced full sequence)."""
    open_id = svc._think_marker_ids()[0]
    im_end_ids = svc.tok.encode(IM_END, parse_special=True)
    o = ids.index(open_id)
    e = svc._find_ids_seq(ids, im_end_ids, o + 1)
    assert e is not None
    return ids[o + 1:e]


def make_service():
    tok = ThinkByteTokenizer()
    svc = Service(MockEngine(tok, ""), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.preserve_thinking = True
    return svc, tok


class Splice(unittest.TestCase):
    def setUp(self):
        self.svc, self.tok = make_service()

    def encode(self, messages):
        m, tools, kwargs = openai_to_messages({"messages": messages})
        return self.svc.encode_prompt(m, tools, kwargs)

    def test_splice_uses_stored_tokens(self):
        stored = [10, 20, 30, 40]                       # deliberately not the byte encoding of the text
        self.svc.thinking_tokens_memory["The number is 42."] = stored
        self.assertEqual(thinking_block(self.svc, self.encode(CHAT)), stored)

    def test_no_stored_tokens_keeps_retokenized(self):
        # the template renders the block as \n + reasoning + \n
        ids = self.encode(CHAT)
        self.assertEqual(thinking_block(self.svc, ids), self.tok.encode("\nThe number is 42.\n"))

    def test_two_blocks_spliced_in_order(self):
        chat = [
            {"role": "user", "content": "First."},
            {"role": "assistant", "reasoning_content": "alpha", "content": "a"},
            {"role": "user", "content": "Second."},
            {"role": "assistant", "reasoning_content": "beta", "content": "b"},
            {"role": "user", "content": "Bye."},
        ]
        self.svc.thinking_tokens_memory["alpha"] = [1, 2]
        self.svc.thinking_tokens_memory["beta"] = [3, 4]
        ids = self.encode(chat)
        open_id, close_id = self.svc._think_marker_ids()
        o1 = ids.index(open_id)
        c1 = ids.index(close_id, o1 + 1)
        o2 = ids.index(open_id, c1 + 1)
        c2 = ids.index(close_id, o2 + 1)
        self.assertEqual(ids[o1 + 1:c1], [1, 2])
        self.assertEqual(ids[o2 + 1:c2], [3, 4])

    def test_unknown_thinking_is_left_alone(self):
        chat = [
            {"role": "user", "content": "First."},
            {"role": "assistant", "reasoning_content": "gamma", "content": "g"},
            {"role": "user", "content": "Bye."},
        ]
        self.svc.thinking_tokens_memory["alpha"] = [1, 2]      # a different text: no match
        ids = self.encode(chat)
        self.assertEqual(thinking_block(self.svc, ids), self.tok.encode("\ngamma\n"))

    def test_plain_byte_tokenizer_is_a_noop(self):
        # the real tokenizer's markers are single tokens; a tokenizer without them cannot be spliced exactly
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, ""), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.preserve_thinking = True
        svc.thinking_tokens_memory["The number is 42."] = [10, 20, 30, 40]
        self.assertIsNone(svc._think_marker_ids())
        m, tools, kwargs = openai_to_messages({"messages": CHAT})
        ids = svc.encode_prompt(m, tools, kwargs)
        self.assertEqual(ids, tok.encode(svc.render_prompt(m, tools, kwargs), parse_special=True))


class Capture(unittest.TestCase):
    """run() keeps a reply's original thinking tokens by its text (thinking_tokens_memory)."""

    def setUp(self):
        self.tok = ThinkByteTokenizer()
        close = chr(60) + "/think" + chr(62)
        # the reply thinks "\nThe number is 42.\n" (the template's newlines) then answers "42"
        self.svc = Service(MockEngine(self.tok, "\nThe number is 42.\n" + close + "\n\n42"), self.tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.preserve_thinking = True

    def answer(self, messages):
        ids, thinking, max_new = self.svc.prepare(messages, None, {}, 64)
        done = None
        for kind, payload in self.svc.run(ids, thinking, None, max_new, {}, threading.Event()):
            if kind == "done":
                done = payload
        return done

    def test_the_done_payload_carries_the_ids(self):
        # the ENTIRE generated sequence (thinking + close + answer): the final stop token (shown, never
        # parked) is dropped
        done = self.answer([CHAT[0]])
        reply = "\nThe number is 42.\n" + chr(60) + "/think" + chr(62) + "\n\n42"
        self.assertEqual(done["reasoning_token_ids"], self.tok.encode(reply, parse_special=True))

    def test_the_memory_is_populated(self):
        self.answer([CHAT[0]])
        # keyed by the joined reasoning text (the thinking, sans the template's newlines); the stored ids
        # are the reply's entire generated sequence, its final stop token dropped
        reply = "\nThe number is 42.\n" + chr(60) + "/think" + chr(62) + "\n\n42"
        self.assertEqual(self.svc.thinking_tokens_memory.get("The number is 42."),
                         self.tok.encode(reply, parse_special=True))

    def test_memory_is_bounded(self):
        for i in range(600):
            self.svc.remember_reasoning(f"answer {i}", f"thought {i}", [i])
        self.assertEqual(len(self.svc.thinking_tokens_memory), 512)
        self.assertNotIn("answer 0", self.svc.thinking_tokens_memory)


if __name__ == "__main__":
    unittest.main()


class AnthropicSignature(unittest.TestCase):
    """The Anthropic route: the reply's thinking block carries its original ids in its signature, and a
    replayed thinking block (thinking + signature) is spliced back as the original ids."""

    def setUp(self):
        self.tok = ThinkByteTokenizer()
        close = chr(60) + "/think" + chr(62)
        self.svc = Service(MockEngine(self.tok, "\nThe number is 42.\n" + close + "\n\n42"), self.tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.preserve_thinking = True
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())

    def ask(self):
        s, b = self.post("/v1/messages", {"model": "m", "max_tokens": 64,
                                         "thinking": {"type": "enabled", "budget_tokens": 32},
                                         "messages": [{"role": "user", "content": "Think of a number."}]})
        self.assertEqual(s, 200)
        return b

    def test_the_signature_carries_the_original_thinking_ids(self):
        b = self.ask()
        blocks = b["content"]
        think = next(bl for bl in blocks if bl["type"] == "thinking")
        self.assertTrue(think.get("signature"))
        ids = self.svc._decode_thinking_details(think["signature"])
        self.assertIsNotNone(ids)
        # the reply's original thinking tokens: up to the close marker (the answer is not in the blob)
        self.assertEqual(ids, self.tok.encode("\nThe number is 42.\n", parse_special=True))

    def test_a_replayed_signature_splices_the_original_ids(self):
        b = self.ask()
        blocks = b["content"]
        think = next(bl for bl in blocks if bl["type"] == "thinking")
        text = next(bl for bl in blocks if bl["type"] == "text")
        msgs = [
            {"role": "user", "content": "Think of a number."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": think["thinking"], "signature": think["signature"]},
                {"type": "text", "text": text["text"]},
            ]},
            {"role": "user", "content": "Goodbye."},
        ]
        m, tools, kwargs = anthropic_to_messages({"messages": msgs})
        ids = self.svc.encode_prompt(m, tools, kwargs, store=False)
        # the spliced thinking block is the ORIGINAL ids (a re-tokenization of the text would differ)
        open_id, close_id = self.svc._think_marker_ids()
        o, c = ids.index(open_id), ids.index(close_id, ids.index(open_id) + 1)
        self.assertEqual(ids[o + 1:c], self.tok.encode("\nThe number is 42.\n", parse_special=True))


class OpaqueDetails(unittest.TestCase):
    """The opaque replay: pi replays reasoning_details verbatim; the splice uses them."""

    def setUp(self):
        self.svc, self.tok = make_service()

    def test_encode_decode_roundtrip(self):
        ids = [248068, 248069, 1, 2, 3, 4, 5]
        blob = self.svc._encode_thinking_details(ids)
        self.assertTrue(blob)
        self.assertEqual(self.svc._decode_thinking_details(blob), ids)

    def test_decode_rejects_garbage(self):
        self.assertIsNone(self.svc._decode_thinking_details("not base64!!!"))
        self.assertIsNone(self.svc._decode_thinking_details(""))
        self.assertIsNone(self.svc._decode_thinking_details("aGk="))       # 2 wrong bytes, not a multiple of 4

    def test_splice_prefers_reasoning_details(self):
        """An assistant message carrying the opaque blob is spliced by it, not by the text-keyed memory."""
        ids = [10, 20, 30, 40]
        rd = [{"type": "reasoning.encrypted", "data": self.svc._encode_thinking_details(ids)}]
        chat = [
            {"role": "user", "content": "Think of a number."},
            {"role": "assistant", "reasoning_content": "The number is 42.", "content": "42",
             "reasoning_details": rd},
            {"role": "user", "content": "Goodbye."},
        ]
        # the text-keyed memory deliberately holds a DIFFERENT (stale) set: the blob must win.  The blob is
        # the ENTIRE generated sequence: it splices the whole answer (open to im_end), not just the thinking
        self.svc.thinking_tokens_memory["The number is 42."] = [1, 2, 3]
        m, tools, kwargs = openai_to_messages({"messages": chat})
        ids_out = self.svc.encode_prompt(m, tools, kwargs)
        self.assertEqual(answer_block(self.svc, ids_out), ids)

    def test_reasoning_details_with_missing_ids_falls_back_to_memory(self):
        """A reasoning_details entry that decodes to nothing falls back to the text-keyed memory."""
        chat = [
            {"role": "user", "content": "Think of a number."},
            {"role": "assistant", "reasoning_content": "The number is 42.", "content": "42",
             "reasoning_details": [{"type": "reasoning.encrypted", "data": ""}]},
            {"role": "user", "content": "Goodbye."},
        ]
        self.svc.thinking_tokens_memory["The number is 42."] = [7, 8, 9]
        m, tools, kwargs = openai_to_messages({"messages": chat})
        ids_out = self.svc.encode_prompt(m, tools, kwargs)
        self.assertEqual(thinking_block(self.svc, ids_out), [7, 8, 9])

    def test_reasoning_details_unreadable_falls_back_to_retokenize(self):
        """A reasoning_details entry with a bad blob falls back to re-tokenized ids."""
        chat = [
            {"role": "user", "content": "Think of a number."},
            {"role": "assistant", "reasoning_content": "The number is 42.", "content": "42",
             "reasoning_details": [{"type": "reasoning.encrypted", "data": "!!not-base64!!"}]},
            {"role": "user", "content": "Goodbye."},
        ]
        m, tools, kwargs = openai_to_messages({"messages": chat})
        ids_out = self.svc.encode_prompt(m, tools, kwargs)
        # no memory, no decodable blob: the template's re-tokenized interior is kept
        self.assertEqual(thinking_block(self.svc, ids_out), self.tok.encode("\nThe number is 42.\n"))

    def test_encode_decode_preserves_negative_and_zero(self):
        # ids are int32: negative ids (none expected) and zero are preserved
        ids = [0, 1, 2, -1]
        blob = self.svc._encode_thinking_details(ids)
        self.assertEqual(self.svc._decode_thinking_details(blob), ids)

    def test_decode_reasoning_details_renders_and_splices(self):
        """The live failure mode: a client replaying thinking as an opaque reasoning_details blob (pi) sends no
        reasoning_content; the server decodes the blob, renders the block and reinstalls the exact ids."""
        ids = [9, 18, 36, 72]                          # arbitrary non-special ids the blob carries
        rd = [{"type": "reasoning.encrypted", "data": self.svc._encode_thinking_details(ids)}]
        chat = [
            {"role": "user", "content": "Think of a number."},
            {"role": "assistant", "content": "42", "reasoning_details": rd},
            {"role": "user", "content": "Goodbye."},
        ]
        m, tools, kwargs = openai_to_messages({"messages": chat})
        ids_out = self.svc.encode_prompt(m, tools, kwargs)
        # the thinking block was rendered (not absent) and the whole answer re-spliced to the blob's exact ids
        self.assertEqual(answer_block(self.svc, ids_out), ids)

    def test_decode_reasoning_details_leaves_text_messages_untouched(self):
        """An assistant message that carries reasoning_content is not re-decoded or doubled."""
        chat = [
            {"role": "user", "content": "Think of a number."},
            {"role": "assistant", "reasoning_content": "The number is 42.", "content": "42"},
            {"role": "user", "content": "Goodbye."},
        ]
        m, tools, kwargs = openai_to_messages({"messages": chat})
        ids_out = self.svc.encode_prompt(m, tools, kwargs)
        self.assertEqual(thinking_block(self.svc, ids_out), self.tok.encode("\nThe number is 42.\n"))

    def test_decode_reasoning_details_does_not_mutate_input(self):
        rd = [{"type": "reasoning.encrypted", "data": self.svc._encode_thinking_details([1, 2, 3])}]
        m = {"role": "assistant", "content": "42", "reasoning_details": rd}
        out = self.svc._decode_reasoning_details_messages([m])
        self.assertIsNot(out[0], m)
        self.assertNotIn("reasoning_content", m)
