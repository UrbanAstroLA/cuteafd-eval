import json, struct, sys, numpy as np
snap = sys.argv[1]
def header(f):
    with open(f,'rb') as h:
        n = struct.unpack('<Q', h.read(8))[0]; return json.loads(h.read(n)), 8+n
def load(name):
    for f in ('hqa-attention-00001-of-00002.safetensors','hqa-attention-00002-of-00002.safetensors'):
        hd, off = header(snap+'/'+f)
        if name in hd:
            m = hd[name]; assert m['dtype'] == 'BF16'
            a, b = m['data_offsets']
            raw = np.memmap(snap+'/'+f, dtype=np.uint16, mode='r', offset=off+a, shape=((b-a)//2,))
            return (raw.astype(np.uint32) << 16).view(np.float32).reshape(m['shape'])
    raise KeyError(name)
def e4m3(y):
    ay = np.abs(y)
    e = np.floor(np.log2(np.where(ay > 0, ay, 1.0)))
    e = np.maximum(e, -6.0)
    step = np.exp2(e - 3)
    q = np.rint(y / step) * step
    return np.clip(q, -448, 448)
def check(name):
    w = load(name); n, k = w.shape
    b = w.reshape(n//128, 128, k//128, 128).transpose(0, 2, 1, 3).reshape(-1, 128*128)
    amax = np.abs(b).max(1, keepdims=True); amax[amax == 0] = 1
    out = {}
    for rule, s in (('amax', amax/448), ('pow2', np.exp2(np.ceil(np.log2(amax/448))))):
        r = e4m3(b/s)*s; err = r - b
        out[rule] = (float(np.sqrt((err**2).sum()/(b**2).sum())), float((err == 0).mean()))
    return out
names = [f'model.language_model.layers.{L}.self_attn.o_proj.weight' for L in map(int, sys.argv[2:])]
for nm in names:
    o = check(nm); print(nm.split('.')[3], {k: (round(v[0], 6), round(v[1], 4)) for k, v in o.items()}, flush=True)
