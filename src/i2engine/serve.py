"""Async OpenAI-compatible frontend for the Inkling engine."""
import argparse
import asyncio
import contextlib
from collections import OrderedDict
from dataclasses import dataclass
import subprocess
import sys
import itertools
import json
import math
import os
import secrets
import tempfile
import time
import uuid
from pathlib import Path

from aiohttp import web
from .inkling_format import InklingFormatter, InklingStreamParser, MODEL_DIR


class EngineClient:
    def __init__(self, socket):
        self.socket = str(socket)
        self.reader = self.writer = self.task = None
        self.ready = None
        self.queues = {}
        self.ids = itertools.count(1)
        self.stats_waiters = asyncio.Queue()
        self.lock = asyncio.Lock()

    @property
    def connected(self):
        return self.writer is not None and not self.writer.is_closing() and self.ready is not None

    async def connect(self):
        self.reader, self.writer = await asyncio.open_unix_connection(self.socket, limit=64 * 1024 * 1024)
        self.ready = json.loads(await self.reader.readline())
        if self.ready.get('type') != 'ready':
            raise ConnectionError('Engine did not send ready handshake')
        self.task = asyncio.create_task(self._read())
        return self.ready

    async def send(self, message):
        async with self.lock:
            if not self.connected:
                raise ConnectionError('Engine disconnected')
            self.writer.write((json.dumps(message, separators=(',', ':')) + '\n').encode())
            await self.writer.drain()

    async def _read(self):
        try:
            while line := await self.reader.readline():
                msg = json.loads(line)
                if msg.get('type') == 'stats_resp':
                    await self.stats_waiters.put(msg)
                elif msg.get('id') in self.queues:
                    await self.queues[msg['id']].put(msg)
        except (OSError, ValueError, asyncio.LimitOverrunError):
            pass
        finally:
            self.ready = None
            for queue in list(self.queues.values()):
                queue.put_nowait({'type': 'error', 'message': 'Engine disconnected'})
            self.stats_waiters.put_nowait({'type': 'error', 'message': 'Engine disconnected'})

    async def submit(self, **params):
        req_id = next(self.ids)
        queue = self.queues[req_id] = asyncio.Queue()
        try:
            await self.send({'type': 'submit', 'id': req_id, **params})
        except BaseException:
            self.queues.pop(req_id, None)
            raise
        return req_id, queue

    async def cancel(self, req_id):
        if self.connected:
            await self.send({'type': 'cancel', 'id': req_id})

    async def stats(self):
        async with self._stats_lock:
            await self.send({'type': 'stats'})
            result = await self.stats_waiters.get()
            if result.get('type') == 'error':
                raise ConnectionError(result['message'])
            return result

    async def close(self):
        if self.writer:
            self.writer.close()
            with contextlib.suppress(OSError):
                await self.writer.wait_closed()
        if self.task:
            await self.task

    _stats_lock = property(lambda self: self.__dict__.setdefault('_stats_lock_value', asyncio.Lock()))


DEFAULT_EXECUTABLE = Path(__file__).resolve().parents[2] / 'engine/build/i2m_engine'


class _AppState:
    def __init__(self, engine, formatter):
        self.engine = engine
        self.formatter = formatter
        self.active = 0


STATE_KEY = web.AppKey('state', _AppState)


class EngineSubprocessManager:
    def __init__(self, model_dir=MODEL_DIR, tp=2, devices='1,3', max_batch=24, max_context=131072, prefill_chunk=2048, gpu_mem_util=0.88, cpu_kv_gb=32, cpu_tail_slots=128, tree_size=5, executable=DEFAULT_EXECUTABLE, timeout=180, gpu_reserve_gb=None, name=None, speed_weight=1.0, prefill_weight=None, decode_weight=None, soft_prompt_cap=None):
        self.tempdir = tempfile.TemporaryDirectory(prefix='i2m-engine-')
        self.socket = str(Path(self.tempdir.name) / 'engine.sock')
        self.args = [str(executable), '--serve', '--socket', self.socket, '--model', str(model_dir), '--tp', str(tp), '--devices', str(devices), '--max-batch', str(max_batch), '--max-context', str(max_context), '--prefill-chunk', str(prefill_chunk), '--gpu-mem-util', str(gpu_mem_util), '--cpu-kv-gb', str(cpu_kv_gb), '--cpu-tail-slots', str(cpu_tail_slots), '--tree-size', str(tree_size)]
        if gpu_reserve_gb is not None:
            self.args += ['--gpu-reserve-gb', str(gpu_reserve_gb)]
        self.name = name
        self.speed_weight = speed_weight
        self.prefill_weight = speed_weight if prefill_weight is None else prefill_weight
        self.decode_weight = speed_weight if decode_weight is None else decode_weight
        self.soft_prompt_cap = soft_prompt_cap
        self.timeout = timeout
        self.process = None
        self.client = None

    async def start(self):
        # Inherit stderr so daemon diagnostics remain visible without pipe deadlocks.
        env = os.environ.copy()
        env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
        self.process = await asyncio.create_subprocess_exec(*self.args, env=env)
        deadline = asyncio.get_running_loop().time() + self.timeout
        while asyncio.get_running_loop().time() < deadline:
            if self.process.returncode is not None:
                raise RuntimeError(f'Engine exited during startup: {self.process.returncode}; see stderr')
            try:
                client = EngineClient(self.socket)
                await asyncio.wait_for(client.connect(), timeout=max(0.01, deadline - asyncio.get_running_loop().time()))
                self.client = client
                return client
            except (FileNotFoundError, ConnectionRefusedError):
                await asyncio.sleep(.05)
        raise TimeoutError('Engine startup timed out; see stderr')

    async def close(self):
        if self.client:
            with contextlib.suppress(ConnectionError, OSError):
                await self.client.send({'type': 'shutdown'})
            await self.client.close()
        if self.process and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
        self.tempdir.cleanup()



@dataclass
class ReplicaEndpoint:
    name: str
    client: EngineClient
    speed_weight: float = 1.0
    prefill_weight: float | None = None
    decode_weight: float | None = None
    soft_prompt_cap: int | None = None
    in_flight_reqs: int = 0
    in_flight_tokens: int = 0
    in_flight_prefill_tokens: float = 0.0
    sticky_work: float = 0.0
    sticky_ts: float = 0.0

    def __post_init__(self):
        if self.prefill_weight is None:
            self.prefill_weight = self.speed_weight
        if self.decode_weight is None:
            self.decode_weight = self.speed_weight


def block_hashes(tokens):
    result = []
    h = 0
    for i in range(0, len(tokens) - 31, 32):
        h = hash((h, tuple(tokens[i:i + 32])))
        result.append(h)
    return result


class ReplicaRouter:
    def __init__(self, endpoints, max_hashes=200000):
        self.endpoints = list(endpoints)
        if not self.endpoints or any(r.speed_weight <= 0 for r in self.endpoints):
            raise ValueError('Router needs replicas with positive weights')
        self.max_hashes = max_hashes
        self.hash_to_replicas = OrderedDict()

    @property
    def connected(self):
        return [r for r in self.endpoints if r.client.connected]

    def _record_hash(self, h, replica_idx):
        replicas = self.hash_to_replicas.setdefault(h, set())
        replicas.add(replica_idx)
        self.hash_to_replicas.move_to_end(h)
        if len(self.hash_to_replicas) > self.max_hashes:
            self.hash_to_replicas.popitem(last=False)

    def record_completion(self, endpoint, prompt_tokens, prompt_hashes, emitted_tokens):
        if not emitted_tokens:
            return
        try:
            idx = self.endpoints.index(endpoint)
        except ValueError:
            return
        h = prompt_hashes[-1] if prompt_hashes else 0
        tail = prompt_tokens[len(prompt_hashes) * 32:] + emitted_tokens
        last = None
        for i in range(0, len(tail) - 31, 32):
            h = hash((h, tuple(tail[i:i + 32])))
            last = h
        if last is not None:
            self._record_hash(last, idx)

    def select(self, tokens, hashes, max_tokens=512):
        connected = [(i, r) for i, r in enumerate(self.endpoints)
                     if r.client.connected and len(tokens) < r.client.ready['max_context']]
        if not connected:
            raise ValueError('Prompt exceeds model context length')
        need_kv = len(tokens) + min(max_tokens, 512) + 64
        fitting = [(i, r) for i, r in connected
                   if int((r.client.ready or {}).get('gpu_kv_tokens') or 1000000) * .88 >= need_kv]
        if fitting:
            connected = fitting
        else:
            # Fall back to the replica(s) with the largest GPU KV pool.
            max_kv = max(int((r.client.ready or {}).get('gpu_kv_tokens') or 0) for _, r in connected)
            connected = [(i, r) for i, r in connected
                         if int((r.client.ready or {}).get('gpu_kv_tokens') or 0) >= max_kv]
        matches = {i: 0 for i, _ in connected}
        remaining = set(matches)
        # Only prompt/completion endpoints are indexed, so shared system prefixes
        # never trigger false stickiness while true Turn 2+ continuations always match.
        for k in range(len(hashes) - 1, -1, -1):
            for i in self.hash_to_replicas.get(hashes[k], set()) & remaining:
                matches[i] = (k + 1) * 32
                remaining.remove(i)
            if not remaining:
                break
        ranked = sorted(connected, key=lambda item: (-matches[item[0]], item[1].in_flight_reqs, item[0]))
        best_i, best = ranked[0]
        now = time.monotonic()
        cold = matches[best_i] < 64
        if cold:
            def score(item):
                i, r = item
                length = len(tokens)
                uncached = max(32, length - matches[i])
                est_work = uncached * (1.0 + length / 524288.0)
                capacity = int((r.client.ready or {}).get('gpu_kv_tokens') or 1000000)
                decayed = r.sticky_work * math.exp(-max(0.0, now - r.sticky_ts) / 180.0) if r.sticky_ts > 0.0 else 0.0
                value = (
                    (r.in_flight_prefill_tokens + est_work) / (10000.0 * r.prefill_weight)
                    + (r.in_flight_reqs + 1) * 1.20 / r.decode_weight
                    + 0.50 * decayed
                )
                cap = r.soft_prompt_cap if r.soft_prompt_cap is not None else int(capacity * .55)
                if length > cap:
                    value += 1000.0 * length / max(1, cap)
                if r.in_flight_tokens + length > capacity * .85:
                    value += 10.0
                return value, r.in_flight_reqs, i
            best_i, best = min(connected, key=score)
        uncached = max(32, len(tokens) - matches[best_i])
        prefill_work = uncached * (1.0 + len(tokens) / 524288.0)
        if hashes:
            self._record_hash(hashes[-1], best_i)
        if best.sticky_ts > 0.0:
            best.sticky_work *= math.exp(-max(0.0, now - best.sticky_ts) / 180.0)
        best.sticky_ts = now
        best.sticky_work += prefill_work / (10000.0 * best.prefill_weight) + (1.20 / best.decode_weight if cold else 0.0)
        best.in_flight_reqs += 1
        best.in_flight_tokens += len(tokens)
        best.in_flight_prefill_tokens += prefill_work
        return best, prefill_work


class MultiReplicaManager:
    def __init__(self, managers):
        self.managers = list(managers)

    async def start(self):
        try:
            results = await asyncio.gather(*(m.start() for m in self.managers), return_exceptions=True)
        except BaseException:
            await self.close()
            raise
        error = next((r for r in results if isinstance(r, BaseException)), None)
        if error:
            await self.close()
            raise error
        return ReplicaRouter([ReplicaEndpoint(m.name or f'replica-{i}', client, m.speed_weight, m.prefill_weight, m.decode_weight, m.soft_prompt_cap)
                              for i, (m, client) in enumerate(zip(self.managers, results))])

    async def close(self):
        await asyncio.gather(*(m.close() for m in self.managers), return_exceptions=True)

def _error(message, status=400):
    return web.json_response({'error': {'message': message, 'type': 'invalid_request_error' if status == 400 else 'server_error', 'param': None, 'code': None}}, status=status)


def create_app(engine=None, formatter=None, *, engine_socket=None, model_dir=MODEL_DIR, served_model_name=None, api_key=None, manager=None, router=None):
    app = web.Application(client_max_size=64 * 1024 * 1024)
    state = _AppState(engine or (EngineClient(engine_socket) if engine_socket else None),
                      formatter or InklingFormatter(model_dir))
    state.router = router
    app[STATE_KEY] = state

    async def startup(app):
        if manager:
            started = await manager.start()
            if isinstance(started, ReplicaRouter):
                state.router = started
            else:
                state.engine = started
        elif state.router:
            await asyncio.gather(*(r.client.connect() for r in state.router.endpoints if not r.client.connected))
        elif state.engine and not state.engine.connected:
            await state.engine.connect()

    async def cleanup(app):
        if manager:
            await manager.close()
        elif state.router:
            await asyncio.gather(*(r.client.close() for r in state.router.endpoints))
        elif state.engine:
            await state.engine.close()

    async def health(request):
        if state.router:
            replicas = state.router.connected
            if not replicas:
                return web.json_response({'status': 'unavailable'}, status=503)
            return web.json_response({'status': 'ok', 'model': replicas[0].client.ready.get('model'),
                                      'max_context': max(r.client.ready['max_context'] for r in replicas),
                                      'max_batch': sum(r.client.ready['max_batch'] for r in replicas),
                                      'replicas': len(replicas)})
        client = state.engine
        if not client or not client.connected:
            return web.json_response({'status': 'unavailable'}, status=503)
        return web.json_response({'status': 'ok', **{k: client.ready.get(k) for k in ('model', 'max_context', 'max_batch')}})

    async def models(request):
        names = list(dict.fromkeys(['thinkingmachines/Inkling-2-Mini', 'i2m-tb21'] + ([served_model_name] if served_model_name else [])))
        return web.json_response({'object': 'list', 'data': [{'id': n, 'object': 'model', 'owned_by': 'local'} for n in names]})

    async def metrics(request):
        try:
            if state.router:
                replicas = state.router.connected
                if not replicas:
                    raise ConnectionError('Engine disconnected')
                results = await asyncio.gather(*(r.client.stats() for r in replicas), return_exceptions=True)
                pairs = [(r, v) for r, v in zip(replicas, results) if isinstance(v, dict)]
                if not pairs:
                    raise ConnectionError('Engine disconnected')
                fields = ('active_decode', 'active_prefill', 'waiting', 'gpu_blocks_active', 'gpu_blocks_cached', 'gpu_blocks_free', 'gpu_blocks_total', 'cpu_blocks_cached', 'cpu_blocks_max', 'cpu_tails_cached', 'cpu_tails_max', 'prefix_hits', 'prefix_misses', 'cpu_block_restores', 'cpu_tail_restores', 'cached_tokens_total', 'prompt_tokens_total', 'gen_tokens_total', 'running')
                stats = {k: sum(v.get(k, 0) for _, v in pairs) for k in fields if any(k in v for _, v in pairs)}
                total = sum(v.get('gen_tokens_total', 0) for _, v in pairs)
                stats['mean_accept_len'] = sum(v.get('mean_accept_len', 0) * v.get('gen_tokens_total', 0) for _, v in pairs) / total if total else 0
                stats['replicas'] = [{'name': r.name, 'weight': r.speed_weight, 'in_flight_reqs': r.in_flight_reqs, **v} for r, v in pairs]
            else:
                stats = await state.engine.stats()
            return web.json_response({**stats, 'active_requests': state.active})
        except (ConnectionError, OSError, AttributeError):
            return _error('Engine disconnected', 503)

    async def chat(request):
        if api_key is not None and request.headers.get('Authorization') != 'Bearer ' + api_key:
            return _error('Invalid API key', 401)
        client = state.engine
        if not (state.router.connected if state.router else client and client.connected):
            return _error('Engine disconnected', 503)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                return _error('Request body must be a JSON object')
            messages = body['messages']
            effort = body.get('reasoning_effort')
            if effort is None and isinstance(body.get('reasoning'), dict):
                effort = body['reasoning'].get('effort')
            def encode():
                tokens = state.formatter.encode_prompt(messages, body.get('tools'), effort)
                return tokens, block_hashes(tokens) if state.router else []
            prompt, hashes = await asyncio.to_thread(encode)
            max_context = max(r.client.ready['max_context'] for r in state.router.connected) if state.router else client.ready['max_context']
            if not prompt:
                return _error('Rendered prompt is empty')
            if len(prompt) >= max_context:
                return _error('Prompt exceeds model context length')
            raw_max = body.get('max_completion_tokens')
            if raw_max is None:
                raw_max = body.get('max_tokens')
            maximum = max_context if raw_max is None else raw_max
            if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1:
                return _error('max_tokens must be a positive integer')
            stop = body.get('stop')
            if stop is not None and not (isinstance(stop, str) or isinstance(stop, list) and all(isinstance(s, str) for s in stop)):
                return _error('stop must be a string or list of strings')
            temperature = 1.0 if body.get('temperature') is None else float(body['temperature'])
            top_p = 1.0 if body.get('top_p') is None else float(body['top_p'])
            if temperature < 0.0:
                return _error('temperature must be non-negative')
            if not (0.0 < top_p <= 1.0):
                return _error('top_p must be in (0, 1]')
            raw_seed = body.get('seed')
            seed = secrets.randbits(63) if raw_seed is None else int(raw_seed) & ((1 << 63) - 1)
            params = dict(tokens=prompt, max_tokens=min(maximum, max_context - len(prompt)), temperature=temperature, top_p=top_p, seed=seed, stop_token_ids=[200006])
        except (ValueError, TypeError, KeyError) as exc:
            return _error(str(exc))
        parser = InklingStreamParser(state.formatter.tokenizer, stop)
        response_id = 'chatcmpl-' + uuid.uuid4().hex
        created = int(time.time())
        model = body.get('model', served_model_name or 'thinkingmachines/Inkling-2-Mini')
        common = {'id': response_id, 'created': created, 'model': model}
        streaming = bool(body.get('stream', False))
        response = None
        req_id = None
        done = False
        endpoint = None
        prefill_pending = False
        state.active += 1
        try:
            if state.router:
                if not state.router.connected:
                    raise ConnectionError('Engine disconnected')
                endpoint, uncached = state.router.select(prompt, hashes, maximum)
                prefill_pending = True
                client = endpoint.client
                params['max_tokens'] = min(maximum, client.ready['max_context'] - len(prompt))
            req_id, queue = await client.submit(**params)
            if streaming:
                response = web.StreamResponse(headers={'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
                await response.prepare(request)
                async def send(delta, reason=None):
                    chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}]}
                    await response.write(('data: ' + json.dumps(chunk, ensure_ascii=False, separators=(',', ':')) + '\n\n').encode())
                await send({'role': 'assistant'})
            parts = {'content': '', 'reasoning_content': '', 'tool_calls': []}
            async def emit(events):
                for delta in events:
                    if streaming:
                        await send(delta)
                    else:
                        for key, value in delta.items():
                            if key == 'tool_calls':
                                parts[key].extend(value)
                            else:
                                parts[key] += value
            emitted_ids = []
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    if request.transport is None or request.transport.is_closing():
                        raise ConnectionResetError('Client disconnected')
                    continue
                if msg['type'] == 'tokens':
                    toks = msg['tokens']
                    if state.router and endpoint:
                        emitted_ids.extend(toks)
                    await emit(parser.feed(toks))
                    if parser.stopped:
                        await client.cancel(req_id)
                elif msg['type'] == 'prefill_done':
                    if prefill_pending:
                        endpoint.in_flight_prefill_tokens -= uncached
                        prefill_pending = False
                elif msg['type'] == 'error':
                    raise ConnectionError(msg.get('message', 'Engine error'))
                elif msg['type'] == 'done':
                    done = True
                    if state.router and endpoint and emitted_ids:
                        state.router.record_completion(endpoint, prompt, hashes, emitted_ids)
                    reason = 'stop' if parser.stopped else msg.get('finish_reason', 'stop')
                    await emit(parser.finish(reason))
                    reason = parser.finish_reason(reason)
                    usage = {
                        'prompt_tokens': msg.get('prompt_tokens', len(prompt)),
                        'completion_tokens': msg.get('completion_tokens', 0),
                        'prompt_tokens_details': {'cached_tokens': msg.get('cached_tokens', 0)},
                        'completion_tokens_details': {'reasoning_tokens': parser.reasoning_tokens},
                    }
                    usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
                    break
            if streaming:
                finish_chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': reason}]}
                tail_parts = ['data: ' + json.dumps(finish_chunk, ensure_ascii=False, separators=(',', ':')) + '\n\n']
                if (body.get('stream_options') or {}).get('include_usage'):
                    usage_chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage}
                    tail_parts.append('data: ' + json.dumps(usage_chunk, separators=(',', ':')) + '\n\n')
                tail_parts.append('data: [DONE]\n\n')
                await response.write(''.join(tail_parts).encode())
                await response.write_eof()
                return response
            message = {'role': 'assistant', 'content': parts['content'] or None}
            if parts['reasoning_content']:
                message['reasoning_content'] = parts['reasoning_content']
            if parts['tool_calls']:
                message['tool_calls'] = parts['tool_calls']
            return web.json_response({**common, 'object': 'chat.completion', 'choices': [{'index': 0, 'message': message, 'finish_reason': reason}], 'usage': usage})
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            raise
        except ValueError as exc:
            return _error(str(exc))
        except (ConnectionError, OSError) as exc:
            if response and response.prepared:
                return response
            return _error(str(exc), 503)
        finally:
            if req_id is not None:
                if not done:
                    with contextlib.suppress(ConnectionError, OSError):
                        await asyncio.shield(client.cancel(req_id))
                client.queues.pop(req_id, None)
            if endpoint:
                if prefill_pending:
                    endpoint.in_flight_prefill_tokens -= uncached
                endpoint.in_flight_reqs -= 1
                endpoint.in_flight_tokens -= len(prompt)
            state.active -= 1

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_get('/health', health)
    app.router.add_get('/v1/models', models)
    app.router.add_get('/metrics', metrics)
    app.router.add_post('/v1/chat/completions', chat)
    return app



def auto_replica_specs(a):
    try:
        env = {**os.environ, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
        output = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.total,compute_cap',
                                 '--format=csv,noheader,nounits'], capture_output=True,
                                text=True, check=True, timeout=5, env=env).stdout
        gpus = []
        for line in output.splitlines():
            index, memory, capability = (v.strip() for v in line.split(','))
            float(capability)
            gpus.append((int(index), int(memory)))
        if len(gpus) < 2 or len({idx for idx, _ in gpus}) != len(gpus):
            return []
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    large = [idx for idx, mem in gpus if mem >= 40000]
    smaller = sorted(((idx, mem) for idx, mem in gpus if 14000 <= mem < 40000),
                     key=lambda gpu: -gpu[1])
    specs = [dict(tp=1, devices=str(idx), max_batch=24, prefill_chunk=4096,
                  gpu_mem_util=.94, gpu_reserve_gb=.6, cpu_kv_gb=12.0,
                  cpu_tail_slots=72, speed_weight=1.0, prefill_weight=1.0, decode_weight=1.0) for idx in large]
    specs += [dict(tp=2, devices=f'{smaller[i][0]},{smaller[i+1][0]}', max_batch=10,
                   prefill_chunk=2048, gpu_mem_util=.95, gpu_reserve_gb=.35,
                   cpu_kv_gb=8.0, cpu_tail_slots=112, speed_weight=.46, prefill_weight=.45, decode_weight=.85,
                   soft_prompt_cap=24000)
              for i in range(0, len(smaller) - 1, 2)]
    return specs

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--engine-socket')
    p.add_argument('--replicas')
    p.add_argument('--gpu-reserve-gb', type=float)
    p.add_argument('--executable', default=str(DEFAULT_EXECUTABLE))
    p.add_argument('--model-dir', default=str(MODEL_DIR))
    p.add_argument('--served-model-name')
    p.add_argument('--api-key')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    for name, typ, default in [('tp', int, 2), ('devices', str, '1,3'), ('max-batch', int, 24), ('max-context', int, 131072), ('prefill-chunk', int, 2048), ('gpu-mem-util', float, .88), ('cpu-kv-gb', float, 32), ('cpu-tail-slots', int, 128), ('tree-size', int, 5)]:
        p.add_argument('--' + name, type=typ, default=default)
    a = p.parse_args()
    names = ('tp', 'devices', 'max-batch', 'max-context', 'prefill-chunk', 'gpu-mem-util', 'gpu-reserve-gb', 'cpu-kv-gb', 'cpu-tail-slots', 'tree-size')
    defaults = {n.replace('-', '_'): getattr(a, n.replace('-', '_')) for n in names}
    common = dict(model_dir=a.model_dir, executable=a.executable)
    explicit_single = any(arg == flag or arg.startswith(flag + '=') for arg in sys.argv[1:] for flag in ('--tp', '--devices', '--engine-socket'))
    replicas = a.replicas if a.replicas is not None else (None if explicit_single else 'auto')
    if a.engine_socket and replicas:
        p.error('--engine-socket cannot be combined with --replicas')
    specs = []
    if replicas == 'auto':
        specs = auto_replica_specs(a)
    elif replicas:
        used = set()
        for devices in replicas.split('|'):
            ids = devices.split(',')
            if len(ids) not in (1, 2) or any(not x.isdecimal() for x in ids) or len(set(ids)) != len(ids) or used.intersection(ids):
                p.error('invalid or repeated replica devices')
            used.update(ids)
            specs.append(dict(tp=len(ids), devices=devices))
    if a.engine_socket:
        manager = None
    elif specs:
        manager = MultiReplicaManager([EngineSubprocessManager(**common, **{**defaults, **spec, 'name': f"gpu-{spec['devices']}"}) for spec in specs])
    else:
        manager = EngineSubprocessManager(**common, **defaults)
    web.run_app(create_app(engine_socket=a.engine_socket, model_dir=a.model_dir, served_model_name=a.served_model_name, api_key=a.api_key, manager=manager), host=a.host, port=a.port, handler_cancellation=True)


if __name__ == '__main__':
    main()
