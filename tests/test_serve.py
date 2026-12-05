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
    # Heterogeneous routing: idle large-VRAM replicas attract large prompts,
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
                        await send({'type': 'stats_resp', 'running': index + 1, 'gen_tokens_total': 10 * (index + 1), 'mean_accept_len': index + 1, **{k: index + 1 for k in ('disk_blocks_cached', 'disk_blocks_max', 'disk_tails_cached', 'disk_tails_max', 'disk_block_restores', 'disk_tail_restores', 'disk_evictions')}})
                writer.close()
            path = str(tmp_path / f'{i}.sock')
            servers.append(await asyncio.start_unix_server(engine, path))
            endpoints.append(ReplicaEndpoint(str(i), EngineClient(path)))
        async with TestClient(TestServer(create_app(router=ReplicaRouter(endpoints)))) as client:
            health = await (await client.get('/health')).json()
            assert (health['replicas'], health['max_batch'], health['max_context']) == (2, 21, 4097)
            metrics = await (await client.get('/metrics')).json()
            for field in ('disk_blocks_cached', 'disk_blocks_max', 'disk_tails_cached', 'disk_tails_max', 'disk_block_restores', 'disk_tail_restores', 'disk_evictions'):
                assert metrics[field] == 3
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
    assert len(s5090) == 1 and s5090[0]['tp'] == 1 and s5090[0]['max_batch'] == 24
    assert plan_replicas([gpu(0, 24, 8.9)], 64) == []
    rig = [gpu(0, 20, 8.9, 9001), gpu(1, 47.79, 12, 14001), gpu(2, 15.99, 8.6, 7001), gpu(3, 47.79, 12, 14001)]
    specs = plan_replicas(rig, 100)
    assert [(s['devices'], s['tp'], s['max_batch'], s['prefill_chunk']) for s in specs] == [
        ('1', 1, 32, 4096), ('3', 1, 32, 4096), ('0,2', 2, 18, 2048),
    ]
    assert specs[0]['soft_prompt_cap'] is None and specs[2]['soft_prompt_cap'] == 32768
    assert 0.34 <= specs[2]['prefill_weight'] <= 0.42 and 0.60 <= specs[2]['decode_weight'] <= 0.72
    assert [(s['cpu_kv_gb'], s['cpu_tail_slots']) for s in specs] == [(12.0, 64), (12.0, 64), (8.0, 96)]
    h100 = plan_replicas([gpu(0, 80, 9), gpu(1, 24, 8.9, 10501), gpu(2, 24, 8.9, 10501)], 128)
    assert [(s['devices'], s['tp'], s['max_batch'], s['soft_prompt_cap']) for s in h100] == [
        ('0', 1, 32, None), ('1,2', 2, 24, None),
    ]
    h100_5090 = plan_replicas([gpu(0, 80, 9), gpu(1, 32, 12, 14001)], 128)
    assert h100_5090[0]['soft_prompt_cap'] is None and h100_5090[1]['soft_prompt_cap'] is None
    assert [s['tp'] for s in plan_replicas([gpu(0, 32, 12), gpu(1, 24, 8.9)])] == [2]
    assert [s['devices'] for s in plan_replicas([gpu(0, 48, 12), gpu(1, 16, 8.6)])] == ['0']
    mixed4 = plan_replicas([gpu(0, 24, 8.6), gpu(1, 24, 8.9), gpu(2, 24, 8.6), gpu(3, 24, 8.9)])
    assert [s['devices'] for s in mixed4] == ['1,3', '0,2']
    explicit = plan_replicas(rig, 100, explicit_groups=[['1', '3'], ['0', '2']])
    assert [(s['devices'], s['tp'], s['max_batch']) for s in explicit] == [('1,3', 2, 32), ('0,2', 2, 18)]
    constrained = plan_replicas(rig, 24)
    assert all(a['cpu_kv_gb'] < b['cpu_kv_gb'] and a['cpu_tail_slots'] < b['cpu_tail_slots'] for a, b in zip(constrained, specs))
    assert sum(s['cpu_kv_gb'] + s['cpu_tail_slots'] * 0.093 for s in constrained) <= 18.5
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
    assert sum(s['cpu_kv_gb'] + s['cpu_tail_slots'] * 0.093 for s in tight) <= 6.1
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


def test_explicit_host_budgets():
    from i2engine.serve import GpuInfo, plan_replicas
    gpus = [GpuInfo(i, 48 * 1024, 12) for i in range(2)]
    for budget in (0, 16, 128, 1000):
        specs = plan_replicas(gpus, 256, host_ram_gb=budget)
        used = sum(s['cpu_kv_gb'] + .093 * s['cpu_tail_slots'] for s in specs)
        assert used <= budget + 1e-9
        assert budget - used < .03
        assert all(s['cpu_tail_slots'] <= 512 for s in specs)


def test_unconditional_fp8_replica_cache_planning_and_engine_args():
    import i2engine.serve as serve

    gpus = [serve.GpuInfo(i, 48 * 1024, 12) for i in range(2)]
    specs = serve.plan_replicas(gpus, 256, host_ram_gb=32)
    assert [(spec['devices'], spec['max_batch']) for spec in specs] == [('0', 32), ('1', 32)]
    used = sum(spec['cpu_kv_gb'] + .093 * spec['cpu_tail_slots'] for spec in specs)
    assert used <= 32
    assert 32 - used < .03

    rig = [serve.GpuInfo(0, int(20 * 1024), 8.9),
           serve.GpuInfo(1, int(47.79 * 1024), 12),
           serve.GpuInfo(2, int(15.99 * 1024), 8.6),
           serve.GpuInfo(3, int(47.79 * 1024), 12)]
    planned = serve.plan_replicas(rig, 100)
    assert [(spec['devices'], spec['max_batch']) for spec in planned] == [('1', 32), ('3', 32), ('0,2', 18)]

    manager = serve.EngineSubprocessManager()
    assert '--kv-fp8' not in manager.args
    manager.tempdir.cleanup()


def test_fp8_host_tail_footprint():
    from i2engine.serve import _scale_host_cache, HOST_TAIL_GIB, DISK_TAIL_GIB
    spec = {'cpu_kv_gb': 1.0, 'cpu_tail_slots': 10}
    assert HOST_TAIL_GIB == .093
    assert DISK_TAIL_GIB == .094
    _scale_host_cache([spec], 1.0 + 10 * HOST_TAIL_GIB, explicit=True)
    assert spec['cpu_tail_slots'] == 10
    assert spec['cpu_kv_gb'] == 1.0


def test_nested_cgroups(monkeypatch):
    from pathlib import Path
    from i2engine.serve import _cgroup_available_ram_gib
    gib = 1024 ** 3
    files = {'/proc/self/cgroup': '0::/a/b\n5:cpu,memory:/x/y\n',
             '/sys/fs/cgroup/a/b/memory.max': str(10*gib),
             '/sys/fs/cgroup/a/b/memory.current': str(4*gib),
             '/sys/fs/cgroup/a/memory.max': str(8*gib),
             '/sys/fs/cgroup/a/memory.current': str(6*gib),
             '/sys/fs/cgroup/memory/x/y/memory.limit_in_bytes': str(20*gib),
             '/sys/fs/cgroup/memory/x/y/memory.usage_in_bytes': str(19*gib)}
    def read(path, *args, **kwargs):
        if str(path) not in files:
            raise FileNotFoundError(str(path))
        return files[str(path)]
    monkeypatch.setattr(Path, 'read_text', read)
    assert _cgroup_available_ram_gib() == 1
    files['/sys/fs/cgroup/memory/x/y/memory.limit_in_bytes'] = str(18*gib)
    assert _cgroup_available_ram_gib() == 0


def test_disk_planning_and_manager(tmp_path, capsys):
    from i2engine.serve import plan_disk_cache, EngineSubprocessManager, DISK_TAIL_GIB
    specs = [{'prefill_weight': 1, 'decode_weight': 1}, {'prefill_weight': 3, 'decode_weight': 3}]
    plan_disk_cache(specs, tmp_path, 100, free_disk_gib=40)
    assert 'capped' in capsys.readouterr().err
    used = [s['disk_kv_gb'] + s['disk_tail_slots'] * DISK_TAIL_GIB for s in specs]
    assert used[0] <= 7.5 and used[1] <= 22.5
    assert abs(used[1] / used[0] - 3) < .01
    plan_disk_cache(specs, tmp_path, 1, explicit_disk_tail_slots=100, free_disk_gib=100)
    assert sum(s['disk_kv_gb'] + s['disk_tail_slots'] * DISK_TAIL_GIB for s in specs) <= 1
    single = [{'prefill_weight': 1, 'decode_weight': 1}]
    plan_disk_cache(single, tmp_path, 8, explicit_disk_tail_slots=64, free_disk_gib=100)
    assert single[0]['disk_tail_slots'] == 64
    assert single[0]['disk_kv_gb'] + single[0]['disk_tail_slots'] * DISK_TAIL_GIB <= 8
    plan_disk_cache(specs, tmp_path, 0, explicit_disk_tail_slots=10, free_disk_gib=100)
    assert all(s['disk_kv_gb'] == s['disk_tail_slots'] == 0 for s in specs)
    for directory, kv, tails, enabled in [(None, 1, 1, False), (str(tmp_path), 0, 0, False), (str(tmp_path), 1, 0, True), (str(tmp_path), 0, 1, True)]:
        manager = EngineSubprocessManager(disk_kv_dir=directory, disk_kv_gb=kv, disk_tail_slots=tails)
        assert all((flag in manager.args) == enabled for flag in ('--disk-kv-dir', '--disk-kv-gb', '--disk-tail-slots'))
        manager.tempdir.cleanup()


def test_cli_manual_cache_and_validation(monkeypatch, tmp_path):
    import sys
    import pytest
    import i2engine.serve as serve
    captured = []
    monkeypatch.setattr(serve.web, 'run_app', lambda app, **kwargs: captured.append(app))
    monkeypatch.setattr(serve, 'create_app', lambda **kwargs: kwargs)
    monkeypatch.setattr(serve.shutil, 'disk_usage', lambda path: type('Usage', (), {'free': 100 * 1024**3})())
    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['serve', *args])
        serve.main()
    run('--tp', '2', '--host-ram-gb', '12', '--disk-kv-dir', str(tmp_path), '--disk-kv-gb', '8')
    args = captured[-1]['manager'].args
    def value(flag):
        return args[args.index(flag) + 1]
    assert float(value('--cpu-kv-gb')) + int(value('--cpu-tail-slots')) * serve.HOST_TAIL_GIB <= 12
    assert float(value('--disk-kv-gb')) + int(value('--disk-tail-slots')) * serve.DISK_TAIL_GIB <= 8
    run('--tp', '2', '--host-ram-gb', '0')
    args0 = captured[-1]['manager'].args
    assert float(args0[args0.index('--cpu-kv-gb') + 1]) == 0.0 and int(args0[args0.index('--cpu-tail-slots') + 1]) == 0
    for args in [('--tp', '2', '--host-ram-gb', '0', '--cpu-kv-gb', '5'), ('--tp', '2', '--host-ram-gb', '12', '--cpu-tail-slots', '16'), ('--host-ram-gb', 'nan'), ('--host-ram-gb', '-1'), ('--disk-kv-gb', '2'), ('--disk-tail-slots', '-1', '--disk-kv-dir', str(tmp_path)), ('--disk-kv-gb', 'inf', '--disk-kv-dir', str(tmp_path)), ('--disk-kv-dir', str(tmp_path / 'missing'))]:
        with pytest.raises(SystemExit):
            run(*args)


def test_speculative_flags_forwarded_to_every_replica(monkeypatch, tmp_path):
    import sys
    import pytest
    import i2engine.serve as serve
    captured = []
    monkeypatch.setattr(serve.web, 'run_app', lambda app, **kwargs: captured.append(app))
    monkeypatch.setattr(serve, 'create_app', lambda **kwargs: kwargs)
    monkeypatch.setattr(serve, 'auto_replica_specs', lambda *args: [])
    draft = tmp_path / 'draft'
    draft.mkdir()
    (draft / 'config.json').write_text('{}')
    (draft / 'model.safetensors').write_bytes(b'')
    monkeypatch.setenv('DFLY2_MODEL_DIR', str(draft))
    monkeypatch.setattr(sys, 'argv', ['serve', '--replicas', '0|1', '--speculative', 'dfly2',
                                      '--draft-model-dir', str(draft), '--gamma', '6'])
    serve.main()
    managers = captured[-1]['manager'].managers
    for manager in managers:
        args = manager.args
        assert args[args.index('--speculative') + 1] == 'dfly2'
        assert args[args.index('--draft-model-dir') + 1] == str(draft)
        assert args[args.index('--gamma') + 1] == '6'
        manager.tempdir.cleanup()
    for bad_gamma in ('0', '8'):
        monkeypatch.setattr(sys, 'argv', ['serve', '--tp', '1', '--speculative', 'dfly2',
                                          '--draft-model-dir', str(draft), '--gamma', bad_gamma])
        with pytest.raises(SystemExit):
            serve.main()
    monkeypatch.setattr(sys, 'argv', ['serve', '--tp', '1', '--speculative', 'none'])
    serve.main()
    manager = captured[-1]['manager']
    args = manager.args
    assert args[args.index('--speculative') + 1] == 'none'
    assert '--draft-model-dir' not in args
    manager.tempdir.cleanup()


def test_resolve_draft_model_dir_priority(monkeypatch, tmp_path):
    from i2engine.serve import resolve_draft_model_dir
    import shutil
    def model(path, complete=True):
        path.mkdir(parents=True)
        (path / 'config.json').write_text('{}')
        if complete:
            (path / 'model.safetensors').write_bytes(b'')
        return path
    explicit = model(tmp_path / 'explicit')
    env = model(tmp_path / 'env')
    local = model(tmp_path / 'target' / 'dfly2')
    hf = tmp_path / 'hf'
    root = hf / 'hub' / 'models--shisuiki--Inkling-2-Mini-DFly2' / 'snapshots'
    old, latest, incomplete = model(root / 'old'), model(root / 'latest'), model(root / 'incomplete', complete=False)
    import os
    os.utime(old, (10, 10))
    os.utime(latest, (20, 20))
    os.utime(incomplete, (30, 30))
    monkeypatch.setenv('HF_HOME', str(hf))
    monkeypatch.setenv('DFLY2_MODEL_DIR', str(env))
    assert resolve_draft_model_dir(str(explicit), tmp_path / 'target') == str(explicit)
    assert resolve_draft_model_dir(None, tmp_path / 'target') == str(env)
    monkeypatch.delenv('DFLY2_MODEL_DIR')
    assert resolve_draft_model_dir(None, tmp_path / 'target') == str(local)
    shutil.rmtree(local)
    assert resolve_draft_model_dir(None, tmp_path / 'target') == str(latest)
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'missing'))
    assert resolve_draft_model_dir(None, tmp_path / 'absent') is None


def test_speculative_cli_defaults_and_missing_draft(monkeypatch, tmp_path):
    import sys
    import pytest
    import i2engine.serve as serve
    captured = []
    monkeypatch.setattr(serve.web, 'run_app', lambda app, **kwargs: captured.append(app))
    monkeypatch.setattr(serve, 'create_app', lambda **kwargs: kwargs)
    monkeypatch.setattr(serve, 'auto_replica_specs', lambda *args: [])
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'missing'))
    monkeypatch.delenv('DFLY2_MODEL_DIR', raising=False)
    monkeypatch.setattr(sys, 'argv', ['serve', '--tp', '1'])
    with pytest.raises(SystemExit):
        serve.main()
    draft = tmp_path / 'draft'
    draft.mkdir()
    (draft / 'config.json').write_text('{}')
    (draft / 'model.safetensors').write_bytes(b'')
    monkeypatch.setenv('DFLY2_MODEL_DIR', str(draft))
    monkeypatch.setattr(sys, 'argv', ['serve', '--tp', '1'])
    serve.main()
    args = captured[-1]['manager'].args
    assert args[args.index('--speculative') + 1] == 'dfly2'
    assert args[args.index('--draft-model-dir') + 1] == str(draft)
    captured[-1]['manager'].tempdir.cleanup()


def test_soft_prompt_cap_spills_under_backlog():
    from types import SimpleNamespace
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter
    def client(capacity):
        return SimpleNamespace(connected=True, ready={'max_context': 200000, 'gpu_kv_tokens': capacity})
    fast = ReplicaEndpoint('fast', client(500000))
    small = ReplicaEndpoint('small', client(112000), prefill_weight=.45, decode_weight=.8, soft_prompt_cap=55296)
    router = ReplicaRouter([fast, small])
    prompt = [0] * 70000
    assert router.select(prompt, [])[0] is fast
    fast.in_flight_reqs = 20
    assert router.select(prompt, [])[0] is small
    assert router.select([0] * 100000, [])[0] is fast


def test_disk_tail_allocation_ratios():
    from i2engine.serve import plan_disk_cache, DISK_TAIL_GIB
    specs = [{'soft_prompt_cap': None}, {'soft_prompt_cap': 55000}]
    plan_disk_cache(specs, '/unused', 16, free_disk_gib=100)
    assert specs[0]['disk_tail_slots'] == int(8 * .40 / DISK_TAIL_GIB)
    assert specs[1]['disk_tail_slots'] == int(8 * .50 / DISK_TAIL_GIB)
    for spec in specs:
        assert spec['disk_kv_gb'] + spec['disk_tail_slots'] * DISK_TAIL_GIB <= 8
    for budget, expected in ((.4, 0), (1.0, 4)):
        spec = {'soft_prompt_cap': None}
        plan_disk_cache([spec], '/unused', budget, free_disk_gib=100)
        assert spec['disk_tail_slots'] == expected


def test_cold_continuous_vram_pressure():
    from types import SimpleNamespace
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter
    def choose(in_flight):
        small = ReplicaEndpoint('small', SimpleNamespace(connected=True, ready={'max_context': 200000, 'gpu_kv_tokens': 100000}), in_flight_tokens=in_flight)
        large = ReplicaEndpoint('large', SimpleNamespace(connected=True, ready={'max_context': 200000, 'gpu_kv_tokens': 200000}), prefill_weight=.8)
        return ReplicaRouter([small, large]).select([0] * 40000, [])[0].name
    assert choose(70000) == 'small'
    assert choose(130000) == 'large'


def test_warm_spillover_and_graduation():
    from types import SimpleNamespace
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter
    def client(cap, max_batch=24):
        return SimpleNamespace(connected=True, ready={'max_context': 300000, 'gpu_kv_tokens': cap, 'max_batch': max_batch})
    def warm_hashes(match_tokens, total_tokens):
        # Build synthetic block hashes with a warm match at block (match_tokens // 32 - 1).
        n_blocks = max(1, total_tokens // 32)
        match_block = max(1, min(n_blocks, match_tokens // 32))
        hashes = list(range(1, n_blocks + 1))
        return hashes, hashes[match_block - 1]
    def choose(best_cap=100000, alt_cap=200000, best_tokens=90000, alt_tokens=0,
               best_reqs=0, alt_reqs=0, best_prefill=0.0, best_soft=35000, alt_soft=None,
               length=40000, match_tokens=36000, best_batch=24, alt_batch=24):
        best = ReplicaEndpoint('best', client(best_cap, best_batch), soft_prompt_cap=best_soft,
                               in_flight_tokens=best_tokens, in_flight_reqs=best_reqs,
                               in_flight_prefill_tokens=best_prefill)
        alt = ReplicaEndpoint('alt', client(alt_cap, alt_batch), soft_prompt_cap=alt_soft,
                              in_flight_tokens=alt_tokens, in_flight_reqs=alt_reqs)
        router = ReplicaRouter([best, alt])
        hashes, mh = warm_hashes(match_tokens, length)
        router._record_hash(mh, 0)
        selected, work = router.select([0] * length, hashes)
        return selected.name, work, router, mh

    # Graduation off a small-KV replica works smoothly even when alt is non-idle.
    name, work, _, _ = choose(alt_reqs=1)
    assert name == 'alt' and work == 40000 * (1 + 40000 / 524288)
    # Long warm prompt stays sticky on a healthy home replica when reprefill outweighs contention.
    assert choose(best_cap=500000, alt_cap=500000, best_tokens=120000, best_reqs=4,
                  alt_reqs=0, best_soft=None, length=80000, match_tokens=76000)[0] == 'best'
    # Moderate contention well below max_batch spills medium warm prompts to a busier-than-0 peer (no idle-only cliff).
    assert choose(best_cap=500000, alt_cap=500000, best_tokens=60000, best_reqs=8,
                  alt_reqs=2, best_soft=None, length=10000, match_tokens=8000)[0] == 'alt'
    # Head-of-line prefill stall on home replica spills medium warm prompt to idle peer immediately.
    assert choose(best_cap=500000, alt_cap=500000, best_tokens=100000, best_reqs=1,
                  best_prefill=100000.0, alt_reqs=0, best_soft=None, length=16000, match_tokens=14000)[0] == 'alt'
    # Short warm prompt can spill from an overloaded large replica onto an idle smaller replica if within cap.
    assert choose(best_cap=500000, alt_cap=120000, best_tokens=200000, best_reqs=10,
                  alt_reqs=0, best_soft=None, alt_soft=32768, length=8000, match_tokens=6000)[0] == 'alt'
    # Spilling a longer prompt does NOT mark the intermediate matched prefix on the destination
    # (engine checkpoints only save prompt/completion endpoints, never intermediate prefixes).
    name, _, router, mh = choose(best_cap=500000, alt_cap=500000, best_tokens=40000, best_reqs=6,
                                 alt_reqs=0, best_soft=None, length=8000, match_tokens=4096)
    assert name == 'alt' and router.hash_to_replicas[mh] == {0}
    # KV admission wait: 100k warm prompt blocked behind an active 100k req on a 150k pool spills to idle peer.
    assert choose(best_cap=150000, alt_cap=150000, best_tokens=100000, best_reqs=1,
                  alt_tokens=0, alt_reqs=0, best_soft=None, alt_soft=None,
                  length=100000, match_tokens=100000)[0] == 'alt'
    # When the incoming warm prompt fits under the 92% KV admission watermark, it stays sticky.
    assert choose(best_cap=150000, alt_cap=150000, best_tokens=50000, best_reqs=1,
                  alt_tokens=0, alt_reqs=0, best_soft=None, alt_soft=None,
                  length=80000, match_tokens=80000)[0] == 'best'
    # When both replicas are equally KV-admission-blocked, stay sticky on the warm home replica.
    assert choose(best_cap=150000, alt_cap=150000, best_tokens=100000, best_reqs=1,
                  alt_tokens=100000, alt_reqs=1, best_soft=None, alt_soft=None,
                  length=100000, match_tokens=100000)[0] == 'best'
    # Batch-queue oversubscription spills to a less-loaded replica.
    ep_s = ReplicaEndpoint('small', client(110000, 10), soft_prompt_cap=36000, in_flight_reqs=11, in_flight_tokens=60000)
    ep_b = ReplicaEndpoint('big', client(512000, 24), in_flight_reqs=0, in_flight_tokens=0)
    r_batch = ReplicaRouter([ep_s, ep_b])
    hashes, mh = warm_hashes(8000, 10000)
    r_batch._record_hash(mh, 0)
    assert r_batch.select([0] * 10000, hashes)[0] is ep_b
    # Cold routing scales per-request decode pressure by 24 / max_batch.
    ep_s2 = ReplicaEndpoint('small', client(110000, 10), prefill_weight=1.0, decode_weight=1.0, in_flight_reqs=5)
    ep_b2 = ReplicaEndpoint('big', client(512000, 24), prefill_weight=1.0, decode_weight=1.0, in_flight_reqs=8)
    assert ReplicaRouter([ep_s2, ep_b2]).select([0] * 2000, [])[0] is ep_b2
    # Large disk budgets cap auto-allocated disk_tail_slots at max(48, max_batch * 3) to favor KV blocks.
    from i2engine.serve import plan_disk_cache
    large_specs = [{'max_batch': 24, 'soft_prompt_cap': None}, {'max_batch': 10, 'soft_prompt_cap': 36000}]
    plan_disk_cache(large_specs, '/unused', 200, free_disk_gib=400)
    assert large_specs[0]['disk_tail_slots'] == 72 and large_specs[1]['disk_tail_slots'] == 48
    assert large_specs[0]['disk_kv_gb'] > 85.0 and large_specs[1]['disk_kv_gb'] > 90.0


def test_unified_router_blends_obs_prefill_rate():
    from types import SimpleNamespace
    from i2engine.serve import ReplicaEndpoint, ReplicaRouter
    def client():
        return SimpleNamespace(connected=True, ready={'max_context': 300000, 'gpu_kv_tokens': 500000, 'max_batch': 24})
    def pick(obs_rate):
        a = ReplicaEndpoint('a', client(), in_flight_reqs=5, obs_prefill_rate=obs_rate, prefill_samples=16)
        b = ReplicaEndpoint('b', client(), in_flight_reqs=0, obs_prefill_rate=obs_rate, prefill_samples=16)
        router = ReplicaRouter([a, b])
        hashes = list(range(1, 30000 // 32 + 1))
        router._record_hash(hashes[-1], 0)
        return router.select([0] * 30000, hashes)[0].name
    # Slow prefill (3k tok/s) -> 30k reprefill costs ~7.5s, beats 5-req contention (~6s) -> stays sticky.
    assert pick(3000.0) == 'a'
    # Fast prefill (20k tok/s) -> 30k reprefill costs ~1.8s, far less than 5-req contention (~6s) -> spills to idle b.
    assert pick(20000.0) == 'b'
    # Unmeasured peer inherits cluster scale so fast obs_prefill_rate on replica 0 doesn't bias against cold peer 1.
    measured = ReplicaEndpoint('m', client(), obs_prefill_rate=20000.0, prefill_samples=16)
    unmeasured = ReplicaEndpoint('u', client())
    router = ReplicaRouter([measured, unmeasured])
    rates = router._prefill_rates([(0, measured), (1, unmeasured)])
    assert abs(rates[0] - rates[1]) / rates[0] < 0.25


def test_in_flight_tokens_tracks_generated_tokens(tmp_path):
    from i2engine.serve import EngineClient, ReplicaEndpoint, ReplicaRouter

    async def run():
        fmt = InklingFormatter()
        gen_ids = fmt.tokenizer.encode('<|content_text|>hello world from decode', add_special_tokens=False).ids
        end_ids = fmt.tokenizer.encode('<|end_message|><|content_model_end_sampling|>', add_special_tokens=False).ids
        prompt_len = []
        mid_decode = asyncio.Event()
        finish_req = asyncio.Event()
        fail_second = asyncio.Event()
        req_count = 0

        async def engine(reader, writer):
            nonlocal req_count
            async def send(msg):
                writer.write((json.dumps(msg) + '\n').encode())
                await writer.drain()
            await send({'type': 'ready', 'model': 'test', 'max_context': 4096, 'max_batch': 24, 'gpu_kv_tokens': 4096})
            while line := await reader.readline():
                msg = json.loads(line)
                if msg['type'] == 'submit':
                    req_count += 1
                    prompt_len.append(len(msg['tokens']))
                    await send({'type': 'prefill_done', 'id': msg['id'], 'prompt_tokens': len(msg['tokens']), 'cached_tokens': 0})
                    await send({'type': 'tokens', 'id': msg['id'], 'tokens': gen_ids})
                    if req_count == 1:
                        mid_decode.set()
                        await finish_req.wait()
                        await send({'type': 'tokens', 'id': msg['id'], 'tokens': end_ids})
                        await send({'type': 'done', 'id': msg['id'], 'finish_reason': 'stop',
                                    'prompt_tokens': len(msg['tokens']), 'cached_tokens': 0,
                                    'completion_tokens': len(gen_ids) + len(end_ids)})
                    else:
                        await fail_second.wait()
                        await send({'type': 'error', 'id': msg['id'], 'message': 'boom'})
            writer.close()

        path = str(tmp_path / 'gen.sock')
        server = await asyncio.start_unix_server(engine, path)
        ep = ReplicaEndpoint('r0', EngineClient(path))
        router = ReplicaRouter([ep])
        try:
            async with TestClient(TestServer(create_app(router=router, formatter=fmt))) as client:
                task = asyncio.create_task(client.post('/v1/chat/completions', json={
                    'model': 'test', 'messages': [{'role': 'user', 'content': 'hi'}], 'stream': False,
                }))
                await asyncio.wait_for(mid_decode.wait(), timeout=2)
                for _ in range(50):
                    if ep.in_flight_tokens == prompt_len[0] + len(gen_ids):
                        break
                    await asyncio.sleep(0.01)
                assert ep.in_flight_tokens == prompt_len[0] + len(gen_ids)
                finish_req.set()
                resp = await task
                assert resp.status == 200
                assert ep.in_flight_reqs == 0 and ep.in_flight_tokens == 0

                # Error mid-decode after streaming tokens must still restore in_flight_tokens to 0.
                fail_second.set()
                err_resp = await client.post('/v1/chat/completions', json={
                    'model': 'test', 'messages': [{'role': 'user', 'content': 'hi again'}], 'stream': False,
                })
                assert err_resp.status == 503
                assert ep.in_flight_reqs == 0 and ep.in_flight_tokens == 0
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run())


def test_engine_tree_size_forwarding():
    from i2engine.serve import EngineSubprocessManager

    for value in (None, 1, 6):
        manager = EngineSubprocessManager(tree_size=value)
        try:
            if value is None:
                assert '--tree-size' not in manager.args
            else:
                index = manager.args.index('--tree-size')
                assert manager.args[index + 1] == str(value)
        finally:
            manager.tempdir.cleanup()
