"""Independent raw GGUF check for the 1214 C7b collection. Run from the source tree."""
from pathlib import Path
import argparse, json, sys
import numpy as np
sys.path.insert(0, str(Path.cwd()/'scripts'))
from verify_adr066_lossless import Files, Header, gguf, digest, require


def audit_layer(load, layer, rows, experts, hidden, inter, k):
    ref_counts = ref_sums = None
    totals = {}
    for opname,width in [('gate',hidden),('up',hidden),('down',inter)]:
        base = f'blk.{layer}.ffn_{opname}_exps.weight'
        counts = load(base+'.counts',(experts,1)).reshape(-1)
        require(np.isfinite(counts).all() and ((counts>=0)&(counts<=rows)).all() and
                np.equal(counts,np.floor(counts)).all(),base+': count range or precision')
        require(counts.sum(dtype=np.float64)==rows*k,base+': assignment count')
        sums = load(base+'.in_sum2',(experts,width))
        require(np.isfinite(sums).all() and (sums>=0).all(),base+': sum range')
        require(not np.any(sums[counts==0]),base+': charge to unobserved expert')
        if opname=='gate':
            ref_counts,ref_sums=counts,sums
        else:
            require(np.array_equal(counts,ref_counts),base+': expert counts differ')
            if opname=='up':require(np.array_equal(sums,ref_sums),base+': input sums differ')
        totals[opname] = float(sums.sum(dtype=np.float64))
        require(totals[opname]>0,base+': no activations')
    return dict(layer=layer,min=int(ref_counts.min()),max=int(ref_counts.max()),
                zero=np.flatnonzero(ref_counts==0).tolist(),sum2=totals)


def audit(path,rows,chunks,width):
    require(0<rows<2**24 and chunks>0 and width>0,'invalid campaign')
    with Files() as files:
        f=files.member(path.parent,path.name)
        header=Header(f)
        require(header.take(8)==b'GGUF\x03\0\0\0' and header.number()==240 and header.number()==4,'inventory')
        require(header.string()=='general.type' and header.value()=='imatrix','type')
        require(header.string()=='imatrix.datasets' and header.number('I')==9 and header.number('I')==8
                and header.number()==1 and header.string()=='cdv3','dataset')
        f.seek(0);tensors={};meta=gguf(f,'imatrix',tensors)
        require(meta['imatrix.chunk_count']==chunks and meta['imatrix.chunk_size']==width,'chunk header')
        def load(name,shape):
            t=tensors.pop(('imatrix',name))
            require(t.dtype=='F32' and t.shape==shape,name+': shape/dtype')
            return np.frombuffer(t.read(0,t.nbytes),dtype='<f4').reshape(shape)
        layers=[audit_layer(load,i,rows,384,5120,2304,6) for i in range(40)]
        require(not tensors,'unclaimed tensors')
        result=dict(sha256=digest(f),rows=rows,meta=meta,assignments_per_bank=rows*6,layers=layers)
        files.unchanged();return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file',type=Path)
    for name in ['rows','chunks','width']:p.add_argument('--'+name,type=int,required=True)
    args=p.parse_args();print(json.dumps(audit(args.file,args.rows,args.chunks,args.width),indent=2,allow_nan=False))
