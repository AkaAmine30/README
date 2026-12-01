"""Download only the VSCO 2 Community Edition (CC0) instruments used by the score.

Run from inside the audio/ folder:  python fetch.py
Samples are saved to audio/samples/ (about 500 MB) and are not part of this repository.
"""
import concurrent.futures as cf
import fnmatch
import json
import os
import urllib.parse
import urllib.request

TREE = 'https://api.github.com/repos/sgossner/VSCO-2-CE/git/trees/master?recursive=1'
RAW = 'https://raw.githubusercontent.com/sgossner/VSCO-2-CE/master/'
WANT = ['Strings/Violin Section/susVib/*.wav', 'Strings/Violin Section/Trem/*_v1.wav', 'Strings/Viola Section/susvib/*.wav',
        'Strings/Cello Section/susvib/*.wav', 'Strings/Cello Section/trem/*_v1_1.wav', 'Strings/Solo Contrabass/SusVib/*_v1_rr1.wav',
        'Strings/Harp/*.wav', 'Woodwinds/Flute/susvib/*.wav', 'Woodwinds/Oboe/Vib/*_v1_Main.wav', 'Brass/F Horn/sus/*_v1_1.wav',
        'Brass/F Horn/sus/*_v2_1.wav', 'Percussion/Glock/*.wav', 'Percussion/Timpani/*_v1_rr1*.wav', 'Percussion/Timpani/*_v3_rr1*.wav',
        'Percussion/Timpani/Rolls/*.wav', 'Keys/Upright Piano/*dyn1*.wav', 'VSCO 1 Percussion/varMetal/Cymbals/susp/susp_hit_softmall*.wav',
        'README.md']


def tree_via_git():
    """Fallback when api.github.com is unreachable: list the repo with a blobless git clone."""
    import shutil, subprocess, tempfile
    d = tempfile.mkdtemp()
    subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', '--depth', '1',
                    'https://github.com/sgossner/VSCO-2-CE', d], check=True)
    # names only: '-l' (sizes) would make git download every blob of a blobless clone
    out = subprocess.run(['git', '-C', d, '-c', 'core.quotePath=false', 'ls-tree', '-r', 'HEAD'],
                         check=True, capture_output=True, text=True).stdout
    shutil.rmtree(d, ignore_errors=True)
    tree = []
    for line in out.splitlines():
        meta, path = line.split('\t', 1)
        tree.append({'type': meta.split()[1], 'path': path, 'size': None})
    return tree


def wanted():
    try:
        with urllib.request.urlopen(TREE, timeout=60) as r:
            tree = json.load(r)['tree']
    except Exception as e:
        print('GitHub API unavailable (%s), listing with git instead' % e)
        tree = tree_via_git()
    return [x for x in tree if x['type'] == 'blob' and any(fnmatch.fnmatch(x['path'], w) for w in WANT)]


def get(x):
    dst = os.path.join('samples', x['path'])
    if os.path.exists(dst) and (os.path.getsize(dst) == x['size'] if x['size'] else os.path.getsize(dst) > 0):
        return 0
    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    err = None
    for _ in range(4):
        try:
            data = urllib.request.urlopen(RAW + urllib.parse.quote(x['path']), timeout=120).read()
            if x['size'] is None or len(data) == x['size']:
                with open(dst, 'wb') as f:
                    f.write(data)
                return 1
            err = 'unexpected size'
        except Exception as e:
            err = e
    print('FAILED', x['path'], err)
    return -1


if __name__ == '__main__':
    files = wanted()
    print(len(files), 'files,', round(sum(x['size'] or 0 for x in files) / 1e6), 'MB (0 = unknown, listed via git)')
    with cf.ThreadPoolExecutor(8) as ex:
        r = list(ex.map(get, files))
    print('new:', r.count(1), ' already there:', r.count(0), ' failed:', r.count(-1))
