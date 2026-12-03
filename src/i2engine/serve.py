"""Async OpenAI-compatible frontend for the Inkling engine."""
import argparse
import asyncio
import contextlib
import itertools
import json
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
    def __init__(self, model_dir=MODEL_DIR, tp=2, devices='1,3', max_batch=24, max_context=131072, prefill_chunk=2048, gpu_mem_util=0.88, cpu_kv_gb=32, cpu_tail_slots=128, tree_size=5, executable=DEFAULT_EXECUTABLE, timeout=180):
        self.tempdir = tempfile.TemporaryDirectory(prefix='i2m-engine-')
        self.socket = str(Path(self.tempdir.name) / 'engine.sock')
        self.args = [str(executable), '--serve', '--socket', self.socket, '--model', str(model_dir), '--tp', str(tp), '--devices', str(devices), '--max-batch', str(max_batch), '--max-context', str(max_context), '--prefill-chunk', str(prefill_chunk), '--gpu-mem-util', str(gpu_mem_util), '--cpu-kv-gb', str(cpu_kv_gb), '--cpu-tail-slots', str(cpu_tail_slots), '--tree-size', str(tree_size)]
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


def _error(message, status=400):
    return web.json_response({'error': {'message': message, 'type': 'invalid_request_error' if status == 400 else 'server_error', 'param': None, 'code': None}}, status=status)


def create_app(engine=None, formatter=None, *, engine_socket=None, model_dir=MODEL_DIR, served_model_name=None, api_key=None, manager=None):
    app = web.Application(client_max_size=64 * 1024 * 1024)
    state = _AppState(engine or (EngineClient(engine_socket) if engine_socket else None),
                      formatter or InklingFormatter(model_dir))
    app[STATE_KEY] = state

    async def startup(app):
        if manager:
            state.engine = await manager.start()
        elif state.engine and not state.engine.connected:
            await state.engine.connect()

    async def cleanup(app):
        if manager:
            await manager.close()
        elif state.engine:
            await state.engine.close()

    async def health(request):
        client = state.engine
        if not client or not client.connected:
            return web.json_response({'status': 'unavailable'}, status=503)
        return web.json_response({'status': 'ok', **{k: client.ready.get(k) for k in ('model', 'max_context', 'max_batch')}})

    async def models(request):
        names = list(dict.fromkeys(['thinkingmachines/Inkling-2-Mini', 'i2m-tb21'] + ([served_model_name] if served_model_name else [])))
        return web.json_response({'object': 'list', 'data': [{'id': n, 'object': 'model', 'owned_by': 'local'} for n in names]})

    async def metrics(request):
        try:
            stats = await state.engine.stats()
            return web.json_response({**stats, 'active_requests': state.active})
        except (ConnectionError, OSError, AttributeError):
            return _error('Engine disconnected', 503)

    async def chat(request):
        if api_key is not None and request.headers.get('Authorization') != 'Bearer ' + api_key:
            return _error('Invalid API key', 401)
        client = state.engine
        if not client or not client.connected:
            return _error('Engine disconnected', 503)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                return _error('Request body must be a JSON object')
            messages = body['messages']
            effort = body.get('reasoning_effort')
            if effort is None and isinstance(body.get('reasoning'), dict):
                effort = body['reasoning'].get('effort')
            prompt = await asyncio.to_thread(state.formatter.encode_prompt, messages, body.get('tools'), effort)
            max_context = client.ready['max_context']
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
        state.active += 1
        try:
            req_id, queue = await client.submit(**params)
            if streaming:
                response = web.StreamResponse(headers={'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
                await response.prepare(request)
                async def send(delta, reason=None):
                    chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}]}
                    await response.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode())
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
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    if request.transport is None or request.transport.is_closing():
                        raise ConnectionResetError('Client disconnected')
                    continue
                if msg['type'] == 'tokens':
                    await emit(parser.feed(msg['tokens']))
                    if parser.stopped:
                        await client.cancel(req_id)
                elif msg['type'] == 'error':
                    raise ConnectionError(msg.get('message', 'Engine error'))
                elif msg['type'] == 'done':
                    done = True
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
                await send({}, reason)
                if (body.get('stream_options') or {}).get('include_usage'):
                    chunk = {**common, 'object': 'chat.completion.chunk', 'choices': [], 'usage': usage}
                    await response.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
                await response.write(b'data: [DONE]\n\n')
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
            state.active -= 1

    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_get('/health', health)
    app.router.add_get('/v1/models', models)
    app.router.add_get('/metrics', metrics)
    app.router.add_post('/v1/chat/completions', chat)
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--engine-socket')
    p.add_argument('--executable', default=str(DEFAULT_EXECUTABLE))
    p.add_argument('--model-dir', default=str(MODEL_DIR))
    p.add_argument('--served-model-name')
    p.add_argument('--api-key')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    for name, typ, default in [('tp', int, 2), ('devices', str, '1,3'), ('max-batch', int, 24), ('max-context', int, 131072), ('prefill-chunk', int, 2048), ('gpu-mem-util', float, .88), ('cpu-kv-gb', float, 32), ('cpu-tail-slots', int, 128), ('tree-size', int, 5)]:
        p.add_argument('--' + name, type=typ, default=default)
    a = p.parse_args()
    manager = None if a.engine_socket else EngineSubprocessManager(model_dir=a.model_dir, executable=a.executable, **{n.replace('-', '_'): getattr(a, n.replace('-', '_')) for n in ('tp', 'devices', 'max-batch', 'max-context', 'prefill-chunk', 'gpu-mem-util', 'cpu-kv-gb', 'cpu-tail-slots', 'tree-size')})
    web.run_app(create_app(engine_socket=a.engine_socket, model_dir=a.model_dir, served_model_name=a.served_model_name, api_key=a.api_key, manager=manager), host=a.host, port=a.port, handler_cancellation=True)


if __name__ == '__main__':
    main()
