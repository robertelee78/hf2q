#!/usr/bin/env python3
"""Standalone isolated proof runner. No build, imports from old drivers, or polling sleeps.
Receipt schema v1: case, arm, request IDs, comparison {kind,bytes,sha256,first_mismatch}.
One server loaded at a time; fresh servers compare cold reads in each GLP arm.
Oracle mode \"native\" disables injection and bypass;
the normal private-history/native-drafter path runs with capture still enabled.
Cancellation explicitly shuts down the transport, awaits scheduler settlement, then
compares the restored logical state with the cancelled turn's retained prompt anchor.
Raw scores: repeated LE u64 generated_position,u64 f32_count, then count raw LE f32.
Tokens: LE u32 sampled token per score row. State: LE u64 target_cursor,slot_count;
per slot LE u64 committed_cursor then six live planes (u64 count, raw LE u16).
Completed comparison files are deleted only after success; calibration/warmup files
are discarded immediately. Failed-case raw data and durable receipts remain.
"""
import argparse, concurrent.futures, contextlib, hashlib, http.client, json, os
from pathlib import Path
import socket, struct, subprocess, threading, time, urllib.request


def exact(a,b,kind):
    ha,hb=hashlib.sha256(),hashlib.sha256(); offset=0; first=None
    with open(a,'rb') as x,open(b,'rb') as y:
        while True:
            p,q=x.read(65536),y.read(65536)
            ha.update(p); hb.update(q)
            if p!=q and first is None:
                first=offset+next((i for i,(u,v) in enumerate(zip(p,q)) if u!=v),min(len(p),len(q)))
            offset+=len(p)
            if not p and not q: break
    return dict(kind=kind,bytes=offset,sha256=[ha.hexdigest(),hb.hexdigest()],first_mismatch=first)

def exact_prefix(control,partial,kind):
    ha,hb=hashlib.sha256(),hashlib.sha256(); offset=0; first=None
    with open(control,'rb') as x,open(partial,'rb') as y:
        while q:=y.read(65536):
            p=x.read(len(q)); ha.update(p); hb.update(q)
            if p!=q and first is None:
                first=offset+next((i for i,(u,v) in enumerate(zip(p,q)) if u!=v),min(len(p),len(q)))
            offset+=len(q)
    return dict(kind=kind,bytes=offset,sha256=[ha.hexdigest(),hb.hexdigest()],first_mismatch=first)
class Server:
    def __init__(self,args,root,glp):
        self.root=root; root.mkdir(); self.raw=root/'raw'; self.raw.mkdir()
        self.mode=root/'mode'; self.mode.write_text(getattr(args,'proof_mode','0')); self.ready=threading.Event()
        env=dict(os.environ,INK_PROOF_CAPTURE=str(self.raw),HF2Q_UNSAFE_EXPERIMENTS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        env.pop('INK_PROOF_ORACLE',None)
        env['INK_PROOF_ORACLE']=str(self.mode)
        cmd=[args.binary,'serve','--state-root',str(root/'state'),'--model',args.model,'--ctx','65536','--max-slots','4','--host','127.0.0.1','--port',str(args.port),'--log-level','info']
        if glp: cmd+=['--glp'] if glp is True else ['--glp',glp]
        self.command=cmd
        self.p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,text=True,bufsize=1)
        self.lines=[]; self.events=[]; self.condition=threading.Condition()
        def drain():
            with open(root/'server.log','w') as log:
                for line in self.p.stdout:
                    log.write(line); log.flush()
                    with self.condition:
                        if line.startswith('PROOF_WINDOW '): self.lines.append(tuple(map(int,line.split()[1:])))
                        if line.startswith('PROOF_'): self.events.append(line.strip().split())
                        self.condition.notify_all()
                    if 'listening on http://' in line or 'HTTP server listening' in line: self.ready.set()
            self.ready.set()
        self.thread=threading.Thread(target=drain); self.thread.start()
        try:
            assert self.ready.wait(args.timeout),'server readiness timeout'
            assert self.p.poll() is None,'server exited before ready'
            assert (root/'server.log').read_text().find('Inkling drafter:')>=0,'optional drafter was not admitted'
            self.port=args.port
            with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/v1/models',timeout=args.timeout) as response:
                self.model=json.load(response)['data'][0]['id']
        except BaseException:
            self.stop(); raise
    def await_event(self,name,request=None):
        with self.condition:
            assert self.condition.wait_for(lambda:any(e[0]==name and (request is None or e[1]==request) for e in self.events),timeout=120), f'missing lifecycle event {name} {request}'
    def discard(self,result):
        for suffix in ('scores','tokens','state','anchor'):
            (self.raw/f'{result["id"]}.{suffix}').unlink(missing_ok=True)
    def stop(self):
        if self.p.poll() is None: self.p.terminate()
        try: self.p.wait(120)
        except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.thread.join()
    def ask(self,text,maximum,started=None,cut=False):
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=900)
        body=dict(model=self.model,messages=[dict(role='user',content=text)],temperature=0,reasoning_effort='none',max_tokens=maximum,stream=True,stream_options=dict(include_usage=True))
        result=dict(id=None,text='',usage=None,finish=None,timing=None,first_semantic_ms=None)
        began=time.perf_counter_ns()
        response=None
        try:
            conn.request('POST','/v1/chat/completions',json.dumps(body),{'Content-Type':'application/json'})
            response=conn.getresponse(); assert response.status==200,(response.status,response.read()[:500])
            pieces=0
            for line in response:
                if not line.startswith(b'data:'): continue
                value=line[5:].lstrip()
                if value.strip()==b'[DONE]': continue
                obj=json.loads(value); assert not obj.get('error'),obj
                result['id']=obj.get('id') or result['id']
                if obj.get('usage'): result['usage']=obj['usage']
                if obj.get('x_hf2q_timing'): result['timing']=obj['x_hf2q_timing']
                for choice in obj.get('choices',[]):
                    delta=choice.get('delta',{})
                    text=delta.get('content') or ''
                    if text or delta.get('reasoning_content') or delta.get('tool_calls'):
                        if result['first_semantic_ms'] is None:
                            result['first_semantic_ms']=(time.perf_counter_ns()-began)/1e6
                        if started: started.set()
                    result['text']+=text
                    result['finish']=choice.get('finish_reason') or result['finish']
                    if text:
                        pieces+=1
                        if cut and pieces==3:
                            # HTTPResponse owns the socket after getresponse(); shut down the transport explicitly.
                            transport=conn.sock
                            if transport is None: transport=response.fp.raw._sock
                            transport.shutdown(socket.SHUT_RDWR)
                            response.close()
                            conn.close()
                            self.await_event('PROOF_CANCEL_SETTLED',result['id'])
                            return result
            assert result['id'] and result['finish'] and result['usage'],result
            return result
        finally:
            if response is not None: response.close()
            conn.close()
            if started: started.set()


def compare(root,control,trial,a,b,label,receipts):
    rows=[]
    for kind in ('scores','tokens','state'):
        x=control.raw/f'{a["id"]}.{kind}'; y=trial.raw/f'{b["id"]}.{kind}'
        assert x.exists() and y.exists(),f'missing completed capture {x} {y}'
        row=exact(x,y,kind); rows.append(row)
        if row['first_mismatch'] is not None:
            at=row['first_mismatch']
            for path,tag in ((x,'control'),(y,'trial')):
                with open(path,'rb') as f:
                    f.seek(max(0,at-64)); (root/f'mismatch-{tag}-{kind}.bin').write_bytes(f.read(256))
    receipt=dict(schema=1,case=label,requests=[a,b],sampled_counts=[(control.raw/f'{a["id"]}.tokens').stat().st_size//4,(trial.raw/f'{b["id"]}.tokens').stat().st_size//4],comparisons=rows)
    receipts.write(json.dumps(receipt)+'\n'); receipts.flush(); os.fsync(receipts.fileno())
    assert all(r['first_mismatch'] is None for r in rows),f'exact mismatch: {label}'
    assert a['text']==b['text'] and a['finish']==b['finish'],label
    size=(control.raw/f'{a["id"]}.tokens').stat().st_size
    assert size>0 and size%4==0
    with open(control.raw/f'{a["id"]}.scores','rb') as f:
        records=0
        while header:=f.read(16):
            assert len(header)==16
            position,count=struct.unpack('<QQ',header); assert position==records and count>0
            f.seek(count*4,1); assert f.tell()<=os.fstat(f.fileno()).st_size
            records+=1
    assert records==size//4
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',required=True); p.add_argument('--model',required=True)
    p.add_argument('--glp',required=True,help='runs every case both without and with this GLP')
    p.add_argument('--out',required=True); p.add_argument('--port',type=int,default=8099)
    p.add_argument('--timeout',type=int,default=600)
    p.add_argument('--start-at',help='run only the suffix beginning at plain/CASE or glp/CASE; prior proof stays separate')
    args=p.parse_args(); args.binary=str(Path(args.binary).resolve())
    out=Path(args.out).resolve(); out.mkdir(exist_ok=False)
    source=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parent),'rev-parse','HEAD'],text=True).strip()
    binary_hash=hashlib.sha256()
    with open(args.binary,'rb') as binary:
        while chunk:=binary.read(1024*1024): binary_hash.update(chunk)
    (out/'manifest.json').write_text(json.dumps(dict(schema=3,source=source,base='326801156ed795da328dda7672494376a422b987',binary_sha256=binary_hash.hexdigest(),arguments=vars(args),raw_bound='4096 score rows/request; at most 4 control and 4 trial completed requests; calibration and warmup immediately discarded',limitations=['HTTP events assert observed writer cardinalities, not an instruction-level arrival barrier.','Oracle direct-target proposals are mechanical verification, not native drafter policy.','Cold GLP request proves correctness and reports timing; it is not a paired cold-prefill performance gate.']))+'\n')
    skipping=args.start_at is not None
    with open(out/'receipts.jsonl','w') as receipts:
        for glp in (None,args.glp):
            prefix='glp' if glp else 'plain'
            with contextlib.ExitStack() as stack:
                # Fresh servers match cold reads; later mode changes match cached
                # reads. Capture stays independently enabled in every arm.
                if args.start_at==prefix+'/cold-read': skipping=False
                if not skipping:
                    cold_server=Server(args,out/(prefix+'-cold-native'),glp)
                    stack.callback(cold_server.stop)
                    cold_server.mode.write_text('native')
                    cold_prompt='Cold drafting check. '+('Explain committed scheduler history and cancellation rollback. '*120)
                    cold=cold_server.ask(cold_prompt,128)
                    assert cold['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)==0,'native first read was not cold'
                    cold_server.stop()
                    server=Server(args,out/prefix,glp); stack.callback(server.stop)
                    control=server.ask(cold_prompt,128)
                    assert control['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)==0,'ordinary first read was not cold'
                    compare(out,server,cold_server,control,cold,prefix+'/cold-read',receipts)
                    server.discard(control); cold_server.discard(cold)
                    server.stop()
                cases=[('ordinary-'+str(n)+'-'+order,n,order,'native') for n in range(1,5) for order in (('forward',) if n==1 else ('forward','reverse'))]
                cases += [('oracle-'+mode.replace(' ','-'),1,'forward',mode) for mode in ('1 none','1 refuse','2 none','2 half','2 refuse')]
                cases += [('ring-wrap',1,'forward','native'),('cached-suffix',1,'forward','native'),('cancel-retry',1,'forward','native')]
                for name,n,order,arm in cases:
                    if args.start_at==prefix+'/'+name: skipping=False
                    if skipping: continue
                    root=out/(prefix+'-'+name); root.mkdir()
                    # No old case may evict this case's one-to-four prompt anchors.
                    server=Server(args,root/'runtime',glp); stack.callback(server.stop)
                    server.mode.write_text('0')
                    # Unique case prefixes prevent oracle coverage from being inferred from another case.
                    prompts=[f'{name}, conversation {i}. '+('The scheduler commits one row and retains its history. '*(12+17*i))+'Explain the scheduler in great detail, with numbered examples.' for i in range(n)]
                    limits=[320-61*i for i in range(n)]
                    if name=='ring-wrap':
                        def ring_text(k):
                            return 'Explain this scheduler in detail with numbered examples. Notes:'+(' x'*k)+'\nContinue with a long detailed explanation.'
                        lo,hi=0,1500; chosen=None
                        while lo<=hi:
                            mid=(lo+hi)//2
                            result=server.ask(ring_text(mid),1)
                            count=result['usage']['prompt_tokens']
                            server.discard(result)
                            if count<=1020:
                                chosen=(ring_text(mid),count); lo=mid+1
                            else: hi=mid-1
                        assert chosen and 1008<=chosen[1]<=1020,chosen
                        prompts[0]=chosen[0]
                        receipts.write(json.dumps(dict(schema=2,case=prefix+'/ring-calibration',prompt_tokens=chosen[1]))+'\n'); receipts.flush()
                    if name=='cached-suffix':
                        warm=server.ask(prompts[0],limits[0]); server.discard(warm)
                        prompts[0]+='\nThen explain cancellation.'
                    # Match the cached prompt route in both decode arms. Cold/cached
                    # equality is an independently exposed defect, not a drafting claim.
                    baseline=[]
                    for text,maximum in zip(prompts,limits):
                        warm=server.ask(text,1); server.discard(warm)
                        baseline.append(server.ask(text,maximum))
                    assert all(r['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)>0 for r in baseline),'ordinary control lost its prepared prefix'
                    if name=='cached-suffix':
                        assert baseline[0]['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)>0
                    with server.condition:
                        server.lines.clear(); server.events.clear()
                    server.mode.write_text(arm)
                    cancelled=None
                    if name=='cancel-retry':
                        (server.raw/'restored.state').unlink(missing_ok=True)
                        cancelled=server.ask(prompts[0],limits[0],cut=True)
                        assert cancelled['finish'] is None,'cancellation did not interrupt generation'
                        # Ignore the restore used to start the cancelled request. Require a new restore for retry.
                        (server.raw/'restored.state').unlink(missing_ok=True)
                        with server.condition:
                            server.events.clear()
                    indices=list(range(n)); indices=indices if order=='forward' else indices[::-1]
                    actual=[None]*n
                    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                        futures=[]
                        for i in indices:
                            event=threading.Event()
                            futures.append((i,pool.submit(server.ask,prompts[i],limits[i],event)))
                            assert event.wait(args.timeout),'request arrival timeout'
                        for i,future in futures: actual[i]=future.result()
                    assert all(a['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)==b['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0) for a,b in zip(baseline,actual)),'control and trial used different cached prompt routes'
                    if cancelled:
                        for kind in ('scores','tokens'):
                            row=exact_prefix(server.raw/f'{baseline[0]["id"]}.{kind}',server.raw/f'{cancelled["id"]}.{kind}','cancel-prefix-'+kind)
                            receipts.write(json.dumps(dict(schema=2,case=prefix+'/cancel-prefix',comparison=row))+'\n'); receipts.flush(); os.fsync(receipts.fileno())
                            assert row['bytes']>0 and row['first_mismatch'] is None,'cancelled output differs from ordinary prefix'
                        assert baseline[0]['text'].startswith(cancelled['text']),'cancelled text differs from ordinary prefix'
                        server.await_event('PROOF_RESTORED')
                        row=exact(server.raw/f'{cancelled["id"]}.anchor',server.raw/'restored.state','cancel-retained-anchor-vs-restored-state')
                        receipts.write(json.dumps(dict(schema=2,case=prefix+'/cancel-restore',cancelled_id=cancelled['id'],comparison=row))+'\n'); receipts.flush(); os.fsync(receipts.fileno())
                        assert row['first_mismatch'] is None,'cancellation restore differs from retained prompt anchor'
                    if n>1:
                        observed={w for w,_,_,_ in server.lines}
                        assert n in observed and 1 in observed,f'join/leave not reached: {observed}'
                        cardinalities=[w for w,_,_,_ in server.lines]
                        joined=cardinalities.index(n)
                        assert 1 in cardinalities[:joined] and 1 in cardinalities[joined+1:],f'native solo/join/leave sequence not reached: {cardinalities}'
                        assert all(width==0 for w,_,width,_ in server.lines if w>=2)
                    if arm!='native':
                        ids={r['id'] for r in actual}
                        with server.condition:
                            # Every accepted row is logged before its terminal HTTP event.
                            accepted=[e for e in server.events if e[0]=='PROOF_ACCEPT' and e[1] in ids]
                            proposed=[e for e in server.events if e[0]=='PROOF_ORACLE' and e[1] in ids]
                        assert proposed and any(int(e[3])==int(arm[0]) for e in proposed),'requested oracle width never reached'
                        by_window={}
                        for e in accepted: by_window[e[3]]=by_window.get(e[3],0)+1
                        if arm.endswith('refuse'): assert not accepted,'refused guess unexpectedly accepted'
                        elif arm=='2 none': assert 2 in by_window.values(),'two guesses never accepted in the same window'
                        elif arm=='2 half': assert by_window and set(by_window.values())=={1},'half acceptance was not exactly one guess/window'
                        else: assert by_window and set(by_window.values())=={1},'single guess acceptance not reached'
                    for i,(a,b) in enumerate(zip(baseline,actual)):
                        compare(root,server,server,a,b,f'{prefix}/{name}/{i}',receipts)
                        if name=='ring-wrap':
                            with open(server.raw/f'{b["id"]}.anchor','rb') as f: start,slots=struct.unpack('<QQ',f.read(16))
                            with open(server.raw/f'{b["id"]}.state','rb') as f: end,end_slots=struct.unpack('<QQ',f.read(16))
                            assert 1008<=start<1024<end and slots==end_slots==48,(start,end,slots,end_slots)
                        server.discard(a); server.discard(b)
                    if cancelled: server.discard(cancelled)
                    (server.raw/'restored.state').unlink(missing_ok=True)
                    server.stop()
    assert not skipping,'start-at did not name a matrix case'
    (out/'complete.json').write_text(json.dumps(dict(schema=3,status='PASS-reachable-matrix-suffix' if args.start_at else 'PASS-reachable-matrix',start_at=args.start_at,boundary='Observed HTTP writer arrivals, exact decode crossing of 1024, cancellation settlement plus retained-anchor restore and retry; oracle evidence remains mechanical. Prior cases are not rerun or implied by a suffix receipt.'))+'\n')

if __name__=='__main__': main()
