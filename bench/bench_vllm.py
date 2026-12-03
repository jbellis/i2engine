#!/usr/bin/env python3
"""Run isolated direct-vLLM DP/TP trials; launch with the vLLM Python environment."""
import argparse, json, multiprocessing as mp, os, statistics, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = '/home/jonathan/.cache/i2m-simple/models/Inkling-2-Mini'
PROMPTS = json.loads((ROOT/'prompts_8.json').read_text())

def worker(conn, cfg, rank):
    try:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = ('1,3' if cfg['tp'] == 2 else str((1,3)[rank]))
        from vllm import LLM, SamplingParams
        kw = dict(model=MODEL, tensor_parallel_size=cfg['tp'], enable_prefix_caching=False,
                  max_model_len=5000, max_num_seqs=8 if cfg['tp']==2 else 4,
                  enable_expert_parallel=cfg.get('ep',False), disable_log_stats=False)
        if cfg.get('spec'):
            kw['speculative_config'] = dict(method='dspark', num_speculative_tokens=cfg['spec'], draft_sample_method=cfg['draft'])
        llm = LLM(**kw)
        conn.send(('ready', None))
        while True:
            msg = conn.recv()
            if msg is None: break
            prompts, max_tokens, temp, logprobs = msg
            inputs = [dict(prompt_token_ids=p['token_ids']) for p in prompts]
            sp = SamplingParams(temperature=temp, top_p=1.0, max_tokens=max_tokens, ignore_eos=True, logprobs=logprobs)
            def metrics():
                return {m.name:m.value for m in llm.get_metrics() if hasattr(m, 'value') and m.name in ('vllm:spec_decode_num_drafts', 'vllm:spec_decode_num_accepted_tokens')}
            before=metrics()
            result = llm.generate(inputs, sp, use_tqdm=False)
            after=metrics()
            delta={k:after[k]-before.get(k,0) for k in after}
            data=[]
            for req in result:
                out=req.outputs[0]
                lp = None if out.logprobs is None else [{str(k): {'logprob':v.logprob,'rank':v.rank,'decoded_token':v.decoded_token} for k,v in d.items()} for d in out.logprobs[:16]]
                data.append(dict(output_token_ids=list(out.token_ids), text_preview=out.text[:200], logprobs=lp))
            conn.send(('ok',(data,delta)))
        del llm
    except BaseException:
        try: conn.send(('error',traceback.format_exc()))
        except Exception: pass
    finally: conn.close()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--output',required=True); args=ap.parse_args()
    cfg=json.loads(args.config); n=1 if cfg['tp']==2 else 2
    ctx=mp.get_context('spawn'); workers=[]; pipes=[]
    result={'config':cfg,'runs':{}, 'status':'starting', 'mean_accept_len':None}
    def save(): Path(args.output).write_text(json.dumps(result,indent=2))
    def receive(p):
        kind, data=p.recv()
        if kind=='error': raise RuntimeError(data)
        return data
    try:
        for rank in range(n):
            p,c=ctx.Pipe(); proc=ctx.Process(target=worker,args=(c,cfg,rank)); proc.start(); c.close(); workers.append(proc); pipes.append(p)
        for p in pipes: receive(p)
        def run(prompts, count=512, temp=0.0, logprobs=None):
            chunks=[prompts] if n==1 else [prompts[:4],prompts[4:]]
            start=time.perf_counter()
            for p,chunk in zip(pipes,chunks): p.send((chunk,count,temp,logprobs))
            out=[]; deltas=[]
            for p in pipes:
                data,delta=receive(p); out.extend(data); deltas.append(delta)
            elapsed=time.perf_counter()-start
            drafts=sum(x.get('vllm:spec_decode_num_drafts',0) for x in deltas)
            accepted=sum(x.get('vllm:spec_decode_num_accepted_tokens',0) for x in deltas)
            result['last_mean_accept_len'] = 1 + accepted/drafts if drafts else None
            return elapsed,out
        short=PROMPTS['short_ctx']; long=PROMPTS['long_ctx']
        run(short)
        run(short)
        for context,prompts in [('short_ctx',short),('long_ctx',long)]:
            if context == 'long_ctx':
                run(prompts)
                run(prompts)
            run(prompts,1)
            ttft=statistics.median(run(prompts,1)[0] for _ in range(3))
            vals=[]
            for i in range(3):
                wall,outputs=run(prompts)
                assert all(len(x['output_token_ids'])==512 for x in outputs)
                vals.append(dict(wall_s=wall,e2e_agg_tok_s=4096/wall,e2e_per_stream_tok_s=512/wall,ttft_ms=ttft*1000,mean_accept_len=result['last_mean_accept_len'],decode_agg_tok_s=4088/(wall-ttft) if wall>ttft else None))
                if context=='short_ctx' and i==0: result['short_outputs']=outputs
                result['runs'][context]=vals; save()
        if cfg.get('spec'):
            _, result['spec_64'] = run(short,64)
            wall,outputs=run(short,512,1.0)
            result['sampling']={'wall_s':wall,'e2e_agg_tok_s':4096/wall,'mean_accept_len':result['last_mean_accept_len']}
        else:
            # Capture logprobs in an eight-prompt batch to preserve the batch context.
            _, reference = run(short,512,0.0,10)
            result['reference_batch'] = reference
            result['prompt0_logprobs'] = reference[0]
            pipes[0].send(([long[0]],64,0.0,None)); result['long_prompt0']=receive(pipes[0])[0][0]
        result['status']='complete'; save()
    except BaseException:
        result['status']='error'; result['error']=traceback.format_exc(); save(); raise
    finally:
        for p in pipes:
            try: p.send(None)
            except (BrokenPipeError,EOFError): pass
        for proc in workers:
            proc.join(timeout=60)
            if proc.is_alive(): proc.terminate(); proc.join()
if __name__=='__main__': main()
