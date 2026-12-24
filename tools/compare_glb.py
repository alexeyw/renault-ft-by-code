"""What differs between two GLB files, chunk of data by chunk of data.
   python3 tools/compare_glb.py old.glb new.glb [--pixels]
Every buffer view is compared: mesh arrays, bone matrices, keyframe tracks, images; then the JSON that describes them.
--pixels also counts the changed pixels of each image and needs numpy and ffmpeg."""
import hashlib, json, struct, subprocess, sys

def read(path):
    data = open(path, 'rb').read(); n = struct.unpack('<I', data[12:16])[0]
    doc, body = json.loads(data[20:20 + n]), data[28 + n:]
    views = [body[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']] for v in doc['bufferViews']]
    return doc, views

def names(doc):
    acc = lambda i: doc['accessors'][i].get('bufferView'); out = {}
    def put(i, s):
        if i is not None: out.setdefault(i, s)
    for im in doc.get('images', []): put(im['bufferView'], 'image ' + im['name'])
    for m in doc['meshes']:
        for k, p in enumerate(m['primitives']):
            for a, i in list(p['attributes'].items()) + [('indices', p['indices'])]: put(acc(i), f"mesh {m['name']}[{k}] {a}")
    for s in doc.get('skins', []): put(acc(s['inverseBindMatrices']), 'bones ' + s.get('name', ''))
    for c in doc.get('animations', []):
        for h in c['channels']:
            s = c['samplers'][h['sampler']]; who = doc['nodes'][h['target']['node']]['name'] + ' ' + h['target']['path']
            put(acc(s['input']), f"clip {c['name']} times"); put(acc(s['output']), f"clip {c['name']} {who}")
    return out

def shape(doc):
    """The description without the byte positions, which move when an image gets longer."""
    d = json.loads(json.dumps(doc))
    for v in d['bufferViews']: v.pop('byteOffset', None); v.pop('byteLength', None)
    for b in d['buffers']: b.pop('byteLength', None)
    return d

def pixels(raw):
    import numpy as np
    w = int(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=width', '-of', 'csv=p=0', '-'], input=raw, capture_output=True).stdout.split()[0].strip(b','))
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', '-', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], input=raw, capture_output=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, w, 3)

if __name__ == '__main__':
    (da, va), (db, vb) = read(sys.argv[1]), read(sys.argv[2]); na = names(da)
    if len(va) != len(vb): sys.exit(f'different number of chunks: {len(va)} and {len(vb)}')
    diff = [i for i in range(len(va)) if hashlib.sha256(va[i]).digest() != hashlib.sha256(vb[i]).digest()]
    kinds = {}
    for i in range(len(va)): k = na.get(i, 'other').split()[0]; kinds[k] = kinds.get(k, 0) + 1
    print(len(va), 'chunks compared:', ', '.join(f'{v} {k}' for k, v in sorted(kinds.items()))); print('description:', 'the same' if shape(da) == shape(db) else 'DIFFERENT')
    print('changed:', 'nothing' if not diff else '')
    for i in diff:
        line = '  ' + na.get(i, f'chunk {i}')
        if '--pixels' in sys.argv and line.strip().startswith('image'):
            a, b = pixels(va[i]), pixels(vb[i]); n = int((a != b).any(2).sum()); line += f': {n:,} of {a.shape[0] * a.shape[1]:,} pixels ({100 * n / (a.shape[0] * a.shape[1]):.2f} %)'
        print(line)
