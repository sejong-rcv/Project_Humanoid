"""Download public, revision-pinned inputs for the UMI progress experiment."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = 'kimyg119/UMI_test_Cam_Only_v0_20260909_174042'
MODEL = 'tedywond/PROGRESSOR-pretrained-weight'

def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)

def download(job):
    url, path, expected = job
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response, path.open('wb') as f:
            while block := response.read(1024 * 1024):
                f.write(block)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and digest != expected:
        raise RuntimeError(f'Hash mismatch: {path}')
    print(f'{path.relative_to(ROOT)} {path.stat().st_size} bytes', flush=True)
    return {'path': str(path.relative_to(ROOT)), 'url': url, 'sha256': digest}

if __name__ == '__main__':
    ds = get_json(f'https://huggingface.co/api/datasets/{DATA}')
    model = get_json(f'https://huggingface.co/api/models/{MODEL}')
    commit = get_json('https://api.github.com/repos/ripl/progressor/commits/main')['sha']
    tree = get_json(f'https://huggingface.co/api/datasets/{DATA}/tree/{ds["sha"]}?recursive=true&limit=1000')
    jobs = [(f'https://huggingface.co/datasets/{DATA}/resolve/{ds["sha"]}/{r["path"]}', ROOT/'data'/r['path'], r.get('lfs', {}).get('oid')) for r in tree if r['type'] == 'file']
    filename = 'PROGRESSOR_EPIC_KITCHENS_pretrained_weight.pth'
    jobs.append((f'https://huggingface.co/{MODEL}/resolve/{model["sha"]}/{filename}', ROOT/'weights'/filename, 'a1664df23efc9aee8da7eb940a3904531cb08f40e58aed05e740993396b03832'))
    for file in ['reward_model.py', 'util/frame_triplet_loader.py', 'main.py', 'main_ours.py']:
        jobs.append((f'https://raw.githubusercontent.com/ripl/progressor/{commit}/Video2Reward/{file}', ROOT/'upstream'/file, None))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(download, jobs))
    (ROOT/'provenance.json').write_text(json.dumps({'dataset':DATA, 'dataset_revision':ds['sha'], 'model':MODEL, 'model_revision':model['sha'], 'code_revision':commit, 'files':files}, indent=2))
