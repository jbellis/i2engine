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


def test_hardware_replica_plans():
    from i2engine.serve import GpuInfo, plan_replicas
    gpu = lambda i, gib, cc, clk=0.0: GpuInfo(i, int(gib * 1024), cc, clk)
    s5090 = plan_replicas([gpu(0, 32, 12, 14001)], 64)
    assert len(s5090) == 1 and s5090[0]['tp'] == 1 and s5090[0]['max_batch'] == 12
    assert plan_replicas([gpu(0, 24, 8.9)], 64) == []
    rig = [gpu(0, 20, 8.9, 9001), gpu(1, 47.79, 12, 14001), gpu(2, 15.99, 8.6, 7001), gpu(3, 47.79, 12, 14001)]
    specs = plan_replicas(rig, 100)
    assert [(s['devices'], s['tp'], s['max_batch'], s['prefill_chunk']) for s in specs] == [
        ('1', 1, 24, 4096), ('3', 1, 24, 4096), ('0,2', 2, 10, 2048),
    ]
    assert specs[0]['soft_prompt_cap'] is None and specs[2]['soft_prompt_cap'] == 23552
    assert 0.40 <= specs[2]['prefill_weight'] <= 0.50 and 0.75 <= specs[2]['decode_weight'] <= 0.90
    assert [(s['cpu_kv_gb'], s['cpu_tail_slots']) for s in specs] == [(12.0, 64), (12.0, 64), (8.0, 96)]
    h100 = plan_replicas([gpu(0, 80, 9), gpu(1, 24, 8.9, 10501), gpu(2, 24, 8.9, 10501)], 128)
    assert [(s['devices'], s['tp'], s['max_batch'], s['soft_prompt_cap']) for s in h100] == [
        ('0', 1, 32, None), ('1,2', 2, 24, None),
    ]
    h100_5090 = plan_replicas([gpu(0, 80, 9), gpu(1, 32, 12, 14001)], 128)
    assert h100_5090[0]['soft_prompt_cap'] is None and 24576 <= h100_5090[1]['soft_prompt_cap'] <= 32768
    assert [s['tp'] for s in plan_replicas([gpu(0, 32, 12), gpu(1, 24, 8.9)])] == [2]
    assert [s['devices'] for s in plan_replicas([gpu(0, 48, 12), gpu(1, 16, 8.6)])] == ['0']
    mixed4 = plan_replicas([gpu(0, 24, 8.6), gpu(1, 24, 8.9), gpu(2, 24, 8.6), gpu(3, 24, 8.9)])
    assert [s['devices'] for s in mixed4] == ['1,3', '0,2']
    explicit = plan_replicas(rig, 100, explicit_groups=[['1', '3'], ['0', '2']])
    assert [(s['devices'], s['tp'], s['max_batch']) for s in explicit] == [('1,3', 2, 24), ('0,2', 2, 10)]
    constrained = plan_replicas(rig, 24)
    assert all(a['cpu_kv_gb'] < b['cpu_kv_gb'] and a['cpu_tail_slots'] < b['cpu_tail_slots'] for a, b in zip(constrained, specs))
    assert sum(s['cpu_kv_gb'] + s['cpu_tail_slots'] * 0.185 for s in constrained) <= 18.5
    # Unsupported architectures (< sm_80) and tiny display cards (< 13.5 GiB) never drop eligible TP=1 cards.
    with_v100 = plan_replicas([gpu(0, 48, 8.9), gpu(1, 32, 7.0)], 64)
    assert [(s['devices'], s['tp']) for s in with_v100] == [('0', 1)]
    assert plan_replicas([gpu(0, 32, 7.0)], 64) == []
    with_display = plan_replicas([GpuInfo(0, 27000, 8.9), GpuInfo(1, 8192, 8.9)], 64)
    assert [(s['devices'], s['tp']) for s in with_display] == [('0', 1)]
    # Heterogeneous max_context and KV pool routing uses prompt + explicit max_tokens.
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter
    from types import SimpleNamespace
    c_small = SimpleNamespace(connected=True, ready={'max_context': 4096, 'gpu_kv_tokens': 100000})
    c_large = SimpleNamespace(connected=True, ready={'max_context': 16384, 'gpu_kv_tokens': 100000})
    ep_small = ReplicaEndpoint('small', c_small)
    ep_large = ReplicaEndpoint('large', c_large)
    r_ctx = ReplicaRouter([ep_small, ep_large])
    picked, _ = r_ctx.select([1] * 3900, [], max_tokens=1000, require_max_tokens=True)
    assert picked is ep_large
    c_kv_small = SimpleNamespace(connected=True, ready={'max_context': 131072, 'gpu_kv_tokens': 110000})
    c_kv_large = SimpleNamespace(connected=True, ready={'max_context': 131072, 'gpu_kv_tokens': 512000})
    ep_kv_s = ReplicaEndpoint('kvs', c_kv_small)
    ep_kv_l = ReplicaEndpoint('kvl', c_kv_large)
    r_kv = ReplicaRouter([ep_kv_s, ep_kv_l])
    r_kv._record_hash(12345, 0)
    picked_kv, _ = r_kv.select([1] * 80000, [12345], max_tokens=40000, require_max_tokens=True)
    assert picked_kv is ep_kv_l
    # CUDA_VISIBLE_DEVICES remaps physical indices/UUIDs to CUDA ordinals 0..k-1.
    from i2engine.serve import _map_visible_gpus
    tagged = [
        GpuInfo(0, 20 * 1024, 8.9, 9001, 'ada', 'GPU-aaaa'),
        GpuInfo(1, 48 * 1024, 12.0, 14001, 'b0', 'GPU-bbbb'),
        GpuInfo(2, 16 * 1024, 8.6, 7001, 'amp', 'GPU-cccc'),
        GpuInfo(3, 48 * 1024, 12.0, 14001, 'b1', 'GPU-dddd'),
    ]
    vis = _map_visible_gpus(tagged, '3,1')
    assert [(g.index, g.uuid) for g in vis] == [(0, 'GPU-dddd'), (1, 'GPU-bbbb')]
    assert [s['devices'] for s in plan_replicas(vis, 80)] == ['0', '1']
    assert [(g.index, g.uuid) for g in _map_visible_gpus(tagged, 'GPU-bbbb')] == [(0, 'GPU-bbbb')]
    assert _map_visible_gpus(tagged, '') == [] and _map_visible_gpus(tagged, 'none') == []
    assert len(_map_visible_gpus(tagged, 'all')) == 4
    # PCI bus ID sorting maps unordered NVML rows to CUDA_DEVICE_ORDER=PCI_BUS_ID ordinals.
    from i2engine.serve import _pci_bus_key
    assert sorted(['00000000:C1:00.0', '00000000:11:00.0', '00000000:F1:00.0', '00000000:21:00.0'], key=_pci_bus_key) == [
        '00000000:11:00.0', '00000000:21:00.0', '00000000:C1:00.0', '00000000:F1:00.0',
    ]
    # Busy GPUs with insufficient free VRAM are skipped in auto planning; tight RAM budget is never exceeded.
    busy_mix = [GpuInfo(0, 48 * 1024, 12.0, 14001, 'b0', 'GPU-0', free_mib=47 * 1024),
                GpuInfo(1, 48 * 1024, 12.0, 14001, 'b1', 'GPU-1', free_mib=2 * 1024)]
    assert [s['devices'] for s in plan_replicas(busy_mix, 64)] == ['0']
    tight = plan_replicas([gpu(i, 48, 12.0) for i in range(4)], 8.0)
    assert sum(s['cpu_kv_gb'] + s['cpu_tail_slots'] * 0.185 for s in tight) <= 6.1
    # Best-effort startup keeps healthy replicas serving when one auto-planned replica fails.
    from i2engine.serve import MultiReplicaManager
    class _StubMgr:
        def __init__(self, name, fail=False):
            self.name, self.fail, self.closed = name, fail, False
            self.speed_weight = self.prefill_weight = self.decode_weight = 1.0
            self.soft_prompt_cap = None
        async def start(self):
            if self.fail:
                raise RuntimeError('busy GPU')
            return SimpleNamespace(connected=True, ready={'max_context': 131072, 'max_batch': 24})
        async def close(self):
            self.closed = True
    async def check_best_effort():
        ok_m, bad_m = _StubMgr('gpu-0', False), _StubMgr('gpu-1', True)
        mgr = MultiReplicaManager([ok_m, bad_m], best_effort=True)
        router = await mgr.start()
        assert [r.name for r in router.endpoints] == ['gpu-0'] and bad_m.closed and not ok_m.closed
    asyncio.run(check_best_effort())


def test_adaptive_busy_time_weights(monkeypatch):
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter
    from types import SimpleNamespace
    import i2engine.serve as serve
    clock = [100.0]
    monkeypatch.setattr(serve.time, 'monotonic', lambda: clock[0])
    client = SimpleNamespace(connected=True, ready={'max_context': 100000, 'gpu_kv_tokens': 100000})
    a, b = ReplicaEndpoint('a', client), ReplicaEndpoint('b', client)
    router = ReplicaRouter([a, b])
    for _ in range(16):
        for r, duration in ((a, 1), (b, 2)):
            router.on_prefill_start(r)
            clock[0] += duration
            router.on_prefill_done(r, 1000, 1000)
            clock[0] += duration
            router.on_decode_done(r, 100)
    assert .5 < b.prefill_weight < .8 and .5 < b.decode_weight < .8
    assert a.prefill_weight == a.decode_weight == 1
    # Slower replicas becoming ready before a faster replica must not jump to weight 1.0.
    fast = ReplicaEndpoint('fast', client, prefill_weight=1.0, decode_weight=1.0)
    slow1 = ReplicaEndpoint('slow1', client, prefill_weight=0.45, decode_weight=0.45)
    slow2 = ReplicaEndpoint('slow2', client, prefill_weight=0.45, decode_weight=0.45)
    r3 = ReplicaRouter([fast, slow1, slow2])
    for _ in range(6):
        for r in (slow1, slow2):
            r3.on_prefill_start(r)
            clock[0] += 1.0
            r3.on_prefill_done(r, 500, 500)
            clock[0] += 1.0
            r3.on_decode_done(r, 50)
    assert slow1.prefill_weight <= 0.50 and slow2.prefill_weight <= 0.50 and fast.prefill_weight == 1.0
    # Engine-reported per-phase GPU rates override confounded wall-clock busy time.
    ep1, ep2 = ReplicaEndpoint('fast', client), ReplicaEndpoint('slow', client)
    rd = ReplicaRouter([ep1, ep2])
    for _ in range(16):
        rd.on_prefill_start(ep1); clock[0] += 10.0; rd.on_prefill_done(ep1, 1000, 1000, rate=18000.0); clock[0] += 10.0; rd.on_decode_done(ep1, 50, rate=80.0)
        rd.on_prefill_start(ep2); clock[0] += 1.0; rd.on_prefill_done(ep2, 1000, 1000, rate=6000.0); clock[0] += 1.0; rd.on_decode_done(ep2, 50, rate=48.0)
    assert ep1.prefill_weight == 1.0 and 0.45 <= ep2.prefill_weight <= 0.65
    assert ep1.decode_weight == 1.0 and 0.65 <= ep2.decode_weight <= 0.80
    choices = []
    for _ in range(30):
        endpoint, work = router.select([1] * 1000, [], 100)
        choices.append(endpoint.name)
        endpoint.in_flight_reqs -= 1
        endpoint.in_flight_tokens -= 1000
        endpoint.in_flight_prefill_tokens -= work
        endpoint.in_flight_prefill_reqs -= 1
    assert choices.count('a') > choices.count('b')


def test_disconnect_during_prompt_encode_returns_503():
    from aiohttp.test_utils import TestClient, TestServer
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter, create_app

    class _Client:
        def __init__(self):
            self.connected = True
            self.ready = {'model': 'test', 'max_context': 4096, 'max_batch': 8}

        async def close(self):
            pass

    class _Formatter:
        def __init__(self, client):
            self.client = client
            self.tokenizer = None

        def encode_prompt(self, messages, tools=None, effort=None):
            self.client.connected = False
            return [1, 2, 3, 4]

    async def run():
        client = _Client()
        router = ReplicaRouter([ReplicaEndpoint('r0', client)])
        app = create_app(formatter=_Formatter(client), router=router)
        async with TestClient(TestServer(app)) as http:
            resp = await http.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hi'}]})
            assert resp.status == 503

    asyncio.run(run())
