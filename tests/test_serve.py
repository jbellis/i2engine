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


def test_replica_routing():
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter, block_hashes

    class Client:
        connected = True
        def __init__(self, capacity):
            self.ready = {'max_context': 200000, 'gpu_kv_tokens': capacity}

    a, b = [ReplicaEndpoint(str(i), Client(1000000)) for i in range(2)]
    router = ReplicaRouter([a, b])
    system = list(range(1024))
    agent_a = system + [1000] * 64
    agent_b = system + [2000] * 64
    first, _ = router.select(agent_a, block_hashes(agent_a))
    second, _ = router.select(agent_b, block_hashes(agent_b))
    assert (first, second) == (a, b)
    assert router.select(agent_a + [3] * 32, block_hashes(agent_a + [3] * 32))[0] is a
    assert router.select(agent_b + [4] * 32, block_hashes(agent_b + [4] * 32))[0] is b
    small = ReplicaEndpoint('small', Client(115000))
    large = ReplicaEndpoint('large', Client(500000))
    router = ReplicaRouter([small, large])
    prompt = list(range(70000))
    assert router.select(prompt, block_hashes(prompt))[0] is large
    # Sticky Turn 2 that outgrows small replica's KV pool must spill to large replica.
    tiny = ReplicaEndpoint('tiny', Client(25000))
    big = ReplicaEndpoint('big', Client(500000))
    router2 = ReplicaRouter([tiny, big])
    turn1 = list(range(4000))
    assert router2.select(turn1, block_hashes(turn1))[0] is tiny
    turn2 = turn1 + list(range(4000, 24000))
    assert router2.select(turn2, block_hashes(turn2))[0] is big
    # Heterogeneous routing: large prompts always route to large-VRAM replicas,
    # while shorter prompts spread across all replicas once large replicas carry load.
    fast0 = ReplicaEndpoint('fast0', Client(500000), speed_weight=1.0, prefill_weight=1.0, decode_weight=1.0)
    fast1 = ReplicaEndpoint('fast1', Client(500000), speed_weight=1.0, prefill_weight=1.0, decode_weight=1.0)
    spec = ReplicaEndpoint('spec', Client(112000), speed_weight=0.42, prefill_weight=0.28, decode_weight=0.62, soft_prompt_cap=24000)
    hetero = ReplicaRouter([fast0, fast1, spec])
    long0 = [50000 + i for i in range(40000)]
    long1 = [90000 + i for i in range(40000)]
    assert hetero.select(long0, block_hashes(long0))[0] is fast0
    assert hetero.select(long1, block_hashes(long1))[0] is fast1
    short0 = [9000 + i for i in range(3000)]
    assert hetero.select(short0, block_hashes(short0))[0] is spec


def test_stream_parser_coalescing_and_immutability():
    from i2engine.inkling_format import InklingStreamParser

    fmt = InklingFormatter()
    orig = [
        {'role': 'developer', 'content': 'sys'},
        {'role': 'assistant', 'reasoning': 'r', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'f', 'arguments': '{"a": 1}'}}]},
        {'role': 'user', 'content': 'hi'},
    ]
    snapshot = json.dumps(orig, sort_keys=True)
    rendered = fmt.render_prompt(orig)
    assert json.dumps(orig, sort_keys=True) == snapshot
    assert '<|content_thinking|>r' in rendered
    parser = InklingStreamParser(fmt.tokenizer, stop='STOP')
    ids = fmt.tokenizer.encode(
        '<|content_thinking|>alpha beta gamma<|end_message|>'
        '<|content_text|>hello world STOP ignored<|end_message|>',
        add_special_tokens=False,
    ).ids
    events = parser.feed(ids)
    assert events == [{'reasoning_content': 'alpha beta gamma'}, {'content': 'hello world '}]
    assert parser.stopped is True


def test_replica_health_metrics(tmp_path):
    from i2engine.serve import EngineClient, ReplicaEndpoint, ReplicaRouter

    async def run():
        servers = []
        endpoints = []
        for i in range(2):
            async def engine(reader, writer, index=i):
                async def send(msg):
                    writer.write((json.dumps(msg) + '\n').encode())
                    await writer.drain()
                await send({'type': 'ready', 'model': 'test', 'max_context': 4096 + index, 'max_batch': 10 + index})
                while line := await reader.readline():
                    if json.loads(line)['type'] == 'stats':
                        await send({'type': 'stats_resp', 'running': index + 1, 'gen_tokens_total': 10 * (index + 1), 'mean_accept_len': index + 1})
                writer.close()
            path = str(tmp_path / f'{i}.sock')
            servers.append(await asyncio.start_unix_server(engine, path))
            endpoints.append(ReplicaEndpoint(str(i), EngineClient(path)))
        async with TestClient(TestServer(create_app(router=ReplicaRouter(endpoints)))) as client:
            health = await (await client.get('/health')).json()
            assert (health['replicas'], health['max_batch'], health['max_context']) == (2, 21, 4097)
            metrics = await (await client.get('/metrics')).json()
            assert metrics['running'] == 3
            assert metrics['gen_tokens_total'] == 30
            assert metrics['mean_accept_len'] == 5 / 3
            assert len(metrics['replicas']) == 2
        for server in servers:
            server.close()
            await server.wait_closed()
    asyncio.run(run())
