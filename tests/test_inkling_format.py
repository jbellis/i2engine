import copy
import json
import pytest
from i2engine.inkling_format import InklingFormatter, InklingStreamParser

@pytest.fixture(scope='module')
def fmt():
    return InklingFormatter()

def test_render_and_tokens(fmt):
    messages = [{'role':'developer','content':'rules'}, {'role':'user','content':[{'type':'text','text':'hello'}]}, {'role':'assistant','reasoning':'think','content':None,'tool_calls':[{'id':'abc','function':{'name':'run','arguments':'{"x":1}'}}]}, {'role':'tool','tool_call_id':'abc','content':'ok'}]
    original = copy.deepcopy(messages)
    text = fmt.render_prompt(messages, [{'type':'function','function':{'name':'run','parameters':{}}}], 'high')
    assert messages == original
    assert '<|message_system|><|content_text|>rules' in text
    assert '<|content_thinking|>think' in text
    assert '{"name":"run","args":{"x":1}}' in text
    assert '<|message_tool|>run<|content_text|>ok' in text
    for token, token_id in [('<|message_system|>',200002),('<|content_text|>',200004),('<|content_thinking|>',200008),('<|end_message|>',200010),('<|content_invoke_tool_json|>',200049),('<|content_model_end_sampling|>',200006)]:
        assert fmt.tokenizer.encode(token, add_special_tokens=False).ids == [token_id]

@pytest.mark.parametrize('effort', ['none','minimal','low','medium','high','xhigh','max',0.5,None])
def test_effort(fmt, effort):
    assert 'Thinking effort level:' in fmt.render_prompt([{'role':'user','content':'hi'}], reasoning_effort=effort)

def test_parser(fmt):
    t = fmt.tokenizer
    parser = InklingStreamParser(t)
    ids = t.encode('<|message_model|><|content_thinking|>😀你好 ─<|end_message|><|message_model|><|content_text|> a b 😀<|end_message|><|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"x":1}}<|end_message|><|content_model_end_sampling|>', add_special_tokens=False).ids
    events = sum((parser.feed([i]) for i in ids), [])
    assert ''.join(e.get('reasoning_content','') for e in events) == '😀你好 ─'
    assert ''.join(e.get('content','') for e in events) == ' a b 😀'
    assert json.loads(next(e['tool_calls'][0]['function']['arguments'] for e in events if 'tool_calls' in e)) == {'x':1}
    assert parser.finish_reason('stop') == 'tool_calls'
    assert parser.finish_reason('length') == 'length'

def test_stop_and_truncated_tool(fmt):
    p = InklingStreamParser(fmt.tokenizer, stop='END')
    events = p.feed(fmt.tokenizer.encode('<|content_text|>helloENDrest', add_special_tokens=False).ids)
    assert ''.join(e.get('content','') for e in events) == 'hello'
    assert p.stopped
    p = InklingStreamParser(fmt.tokenizer)
    p.feed(fmt.tokenizer.encode('<|content_invoke_tool_json|>{', add_special_tokens=False).ids)
    assert p.finish('length') == []

def test_cached_multiturn_traces(fmt):
    from pathlib import Path
    directory = Path('/home/jonathan/.cache/i2m-simple/tb21/evals/all89_opd_high_s30/proxy')
    if not directory.exists():
        pytest.skip('cached traces unavailable')
    checked = 0
    for path in sorted(directory.glob('*.jsonl')):
        for line in path.open():
            record = json.loads(line)
            req = record.get('request') or {}
            messages = req.get('messages') or []
            if len(messages) < 4:
                continue
            prompt = fmt.render_prompt(messages, req.get('tools'))
            assert prompt
            assert fmt.tokenizer.encode(prompt, add_special_tokens=False).ids
            checked += 1
            break
        if checked == 3:
            break
    assert checked == 3
