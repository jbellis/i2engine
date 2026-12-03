import asyncio
import json
from aiohttp.test_utils import TestClient, TestServer
from i2engine.inkling_format import InklingFormatter
from i2engine.serve import create_app


def _collect_sse(raw: bytes) -> dict:
    """Minimal OpenAI SSE assembler for self-contained serving tests."""
    result: dict = {'choices': []}
    choices: dict[int, dict] = {}
    tools: dict[int, dict[int, dict]] = {}
    for block in raw.decode('utf-8').split('\n\n'):
        data_lines = [line[5:].lstrip(' ') for line in block.splitlines() if line.startswith('data:')]
        if not data_lines:
            continue
        payload = '\n'.join(data_lines)
        if payload == '[DONE]':
            continue
        event = json.loads(payload)
        for field in ('id', 'model', 'usage', 'created', 'object'):
            if event.get(field) is not None:
                result[field] = event[field]
        for item in event.get('choices') or []:
            idx = item.get('index', 0)
            choice = choices.setdefault(idx, {'index': idx, 'message': {}, 'finish_reason': None})
            msg = choice['message']
            for key, value in (item.get('delta') or {}).items():
                if key == 'tool_calls':
                    tmap = tools.setdefault(idx, {})
                    for part in value or []:
                        tidx = part.get('index', 0)
                        tool = tmap.setdefault(tidx, {'index': tidx})
                        for k, v in part.items():
                            if k == 'function':
                                fn = tool.setdefault('function', {})
                                for fk, fv in v.items():
                                    fn[fk] = (fn.get(fk, '') + fv) if isinstance(fv, str) else fv
                            elif k != 'index' and v is not None:
                                tool[k] = v
                    msg['tool_calls'] = [tmap[i] for i in sorted(tmap)]
                elif isinstance(value, str) and key in ('content', 'reasoning_content'):
                    msg[key] = msg.get(key, '') + value
                elif value is not None:
                    msg[key] = value
            if item.get('finish_reason') is not None:
                choice['finish_reason'] = item['finish_reason']
        result['choices'] = [choices[i] for i in sorted(choices)]
    return result


def test_http(tmp_path):
    async def run():
        fmt = InklingFormatter()
        async def engine(reader, writer):
            async def send(msg):
                writer.write((json.dumps(msg) + '\n').encode()); await writer.drain()
            await send({'type': 'ready', 'model': 'test', 'max_context': 4096, 'max_batch': 24})
            while line := await reader.readline():
                msg = json.loads(line)
                if msg['type'] == 'stats':
                    await send({'type': 'stats_resp', 'running': 0})
                if msg['type'] == 'submit':
                    ids = fmt.tokenizer.encode(
                        '<|content_thinking|>think<|end_message|>'
                        '<|content_text|>hello 😀<|end_message|>'
                        '<|content_invoke_tool_json|>{"name":"f","args":{}}<|end_message|>'
                        '<|content_model_end_sampling|>',
                        add_special_tokens=False,
                    ).ids
                    await send({'type': 'tokens', 'id': msg['id'], 'tokens': ids})
                    await send({'type': 'done', 'id': msg['id'], 'finish_reason': 'stop',
                                'prompt_tokens': len(msg['tokens']), 'cached_tokens': 7,
                                'completion_tokens': len(ids)})
            writer.close()
        path = str(tmp_path / 'engine.sock')
        server = await asyncio.start_unix_server(engine, path)
        app = create_app(engine_socket=path, formatter=fmt)
        async with TestClient(TestServer(app)) as client:
            assert (await client.get('/health')).status == 200
            assert len((await (await client.get('/v1/models')).json())['data']) >= 2
            assert (await (await client.get('/metrics')).json())['running'] == 0
            async def request(stream):
                resp = await client.post('/v1/chat/completions', json={
                    'model': 'test', 'messages': [{'role': 'user', 'content': 'hi'}],
                    'stream': stream, 'stream_options': {'include_usage': True},
                })
                assert resp.status == 200
                if stream:
                    return _collect_sse(await resp.read())
                return await resp.json()
            for result in await asyncio.gather(*(request(True) for _ in range(89)), request(False)):
                choice = result['choices'][0]
                assert choice['message']['content'] == 'hello 😀'
                assert choice['message']['reasoning_content'] == 'think'
                assert choice['message']['tool_calls'][0]['function']['name'] == 'f'
                assert choice['finish_reason'] == 'tool_calls'
                assert result['usage']['prompt_tokens_details']['cached_tokens'] == 7
                assert result['usage']['completion_tokens_details']['reasoning_tokens'] >= 1
            overflow = await client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hello ' * 10000}]})
            assert overflow.status == 400
        server.close(); await server.wait_closed()
    asyncio.run(run())


def test_disconnect_cancels(tmp_path):
    async def run():
        cancelled = asyncio.Event()
        async def engine(reader, writer):
            writer.write((json.dumps({'type': 'ready', 'model': 'test', 'max_context': 4096, 'max_batch': 24}) + '\n').encode())
            await writer.drain()
            while line := await reader.readline():
                msg = json.loads(line)
                if msg['type'] == 'cancel':
                    cancelled.set()
            writer.close()
        path = str(tmp_path / 'engine.sock')
        server = await asyncio.start_unix_server(engine, path)
        async with TestClient(TestServer(create_app(engine_socket=path))) as client:
            response = await client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hello'}], 'stream': True})
            await response.content.readline()
            response.close()
            await asyncio.wait_for(cancelled.wait(), 3)
        server.close()
        await server.wait_closed()
    asyncio.run(run())
