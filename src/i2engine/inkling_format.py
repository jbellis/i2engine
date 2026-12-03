"""Inkling prompt rendering and incremental response parsing."""
import codecs
import copy
import json
import uuid
from pathlib import Path

from jinja2 import Environment, nodes
from jinja2.ext import Extension
from tokenizers import Tokenizer

MODEL_DIR = Path('/home/jonathan/.cache/i2m-simple/models/Inkling-2-Mini')


class GenerationTagExtension(Extension):
    tags = {'generation'}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        return nodes.Scope(parser.parse_statements(['name:endgeneration'], drop_needle=True)).set_lineno(lineno)


def _raise(msg):
    raise ValueError(msg)


class InklingFormatter:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
        env = Environment(extensions=[GenerationTagExtension])
        env.globals['raise_exception'] = _raise
        env.filters['tojson'] = lambda value, sort_keys=False, separators=None: json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, separators=separators)
        self.template = env.from_string((model_dir / 'chat_template.jinja').read_text())

    def render_prompt(self, messages, tools=None, reasoning_effort=None):
        messages = copy.deepcopy(messages)
        for msg in messages:
            if msg.get('role') == 'developer':
                msg['role'] = 'system'
            msg.setdefault('content', None)
            if msg.get('role') == 'assistant':
                if msg.get('reasoning_content') is None and 'reasoning' in msg:
                    msg['reasoning_content'] = msg['reasoning']
                for call in msg.get('tool_calls') or []:
                    fn = call['function']
                    args = fn.get('arguments') or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError as exc:
                            raise ValueError('Invalid tool call arguments JSON') from exc
                    if not isinstance(args, dict):
                        raise ValueError('Tool call arguments must be an object')
                    fn['arguments'] = args
        return self.template.render(messages=messages, tools=tools, reasoning_effort=reasoning_effort)

    def encode_prompt(self, messages, tools=None, reasoning_effort=None):
        return self.tokenizer.encode(self.render_prompt(messages, tools, reasoning_effort), add_special_tokens=False).ids


def _byte_decoder():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = values[:]
    n = 0
    for b in range(256):
        if b not in values:
            values.append(b)
            chars.append(256 + n)
            n += 1
    return dict(zip(map(chr, chars), values))


class InklingStreamParser:
    def __init__(self, tokenizer, stop=None):
        self.tokenizer = tokenizer
        self.state = 'IDLE'
        self.eos = False
        self.has_tool_calls = False
        self.stopped = False
        self.reasoning_tokens = 0
        self.stops = [stop] if isinstance(stop, str) else (stop or [])
        self.stops = [s for s in self.stops if s]
        self.pending = ''
        self.tool_tokens = []
        self.index = 0
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')
        self.byte_map = _byte_decoder()
        self.ids = {tokenizer.token_to_id(name): state for name, state in [('<|message_model|>', 'HEADER'), ('<|content_thinking|>', 'REASONING'), ('<|content_text|>', 'CONTENT'), ('<|content_tool_error|>', 'CONTENT'), ('<|content_invoke_tool_text|>', 'CONTENT'), ('<|content_invoke_tool_json|>', 'TOOL_JSON')]}
        self.end = tokenizer.token_to_id('<|end_message|>')
        self.eos_id = tokenizer.token_to_id('<|content_model_end_sampling|>')
        self.special_ids = {tid for tid, tok in tokenizer.get_added_tokens_decoder().items() if getattr(tok, 'special', False)}

    def _content(self, value, final=False):
        self.pending += value
        found = [(self.pending.find(s), s) for s in self.stops if s in self.pending]
        if found:
            pos, _ = min(found)
            value, self.pending = self.pending[:pos], ''
            self.stopped = True
        else:
            keep = 0 if final else max((len(s) - 1 for s in self.stops), default=0)
            cut = max(0, len(self.pending) - keep)
            value, self.pending = self.pending[:cut], self.pending[cut:]
        return [{'content': value}] if value else []

    def _flush(self, length=False):
        events = []
        if self.state in ('CONTENT', 'REASONING'):
            text = self.decoder.decode(b'', final=True)
            if self.state == 'CONTENT':
                events += self._content(text, final=True)
            elif text:
                events.append({'reasoning_content': text})
            self.decoder = codecs.getincrementaldecoder('utf-8')('replace')
        elif self.state == 'TOOL_JSON':
            raw = self.tokenizer.decode(self.tool_tokens, skip_special_tokens=False)
            try:
                obj = json.loads(raw)
                if not isinstance(obj, dict) or not isinstance(obj.get('name'), str):
                    raise ValueError('invalid tool call')
                call = {'index': self.index, 'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': obj['name'], 'arguments': json.dumps(obj.get('args', {}), ensure_ascii=False, separators=(',', ':'))}}
                self.index += 1
                self.has_tool_calls = True
                events.append({'tool_calls': [call]})
            except (ValueError, TypeError):
                if not length:
                    events += self._content(raw, final=True)
            self.tool_tokens = []
        return events

    def feed(self, tokens):
        events = []
        for token in tokens:
            if self.stopped or self.eos:
                break
            if token == self.end or token == self.eos_id or token in self.ids:
                events += self._flush()
                if token == self.eos_id:
                    self.eos = True
                    self.state = 'IDLE'
                elif token == self.end:
                    self.state = 'IDLE'
                else:
                    self.state = self.ids[token]
                continue
            if self.state == 'TOOL_JSON':
                self.tool_tokens.append(token)
            elif self.state in ('CONTENT', 'REASONING'):
                if token in self.special_ids:
                    continue
                if self.state == 'REASONING':
                    self.reasoning_tokens += 1
                piece = self.tokenizer.id_to_token(token) or ''
                if all(c in self.byte_map for c in piece):
                    data = bytes(self.byte_map[c] for c in piece)
                else:
                    data = piece.encode('utf-8')
                value = self.decoder.decode(data)
                if self.state == 'CONTENT':
                    events += self._content(value)
                elif value:
                    events.append({'reasoning_content': value})
        return events

    def finish(self, finish_reason='stop'):
        events = self._flush(length=finish_reason == 'length')
        self.state = 'IDLE'
        return events

    def finish_reason(self, reason):
        return 'length' if reason == 'length' else ('tool_calls' if self.has_tool_calls else 'stop')
