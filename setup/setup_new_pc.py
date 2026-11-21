#!/usr/bin/env python3
"""Download the FYDP project and the Stage 2 model from Hugging Face, and merge the
Stage 2 LoRA adapter into Llama-3.1-8B so it can be converted for LM Studio.

Called by setup_new_pc.sh (which creates the Python environment first). It can also be
run alone:   python setup_new_pc.py --target ~/FYDP --work ~/fydp-tools/model

Needs a Hugging Face login (HF_TOKEN environment variable or `hf auth login`) for the
account that owns the private repos AND has access to meta-llama/Llama-3.1-8B.
No token is stored in this file.
"""
import argparse, json, os, shutil, sys

PROJECT_REPO = 'mahmud1419/fydp-project'          # private dataset repo: the whole project folder
ADAPTER_REPO = 'mahmud1419/fydp-stage2-ckpt'      # private model repo: Stage 2 LoRA adapter
ADAPTER_DIR = 'stage2_from_base_bn/final'   # the Bangla-only Stage 2 model (use stage2_from_base/final for the first one)
BASE_MODEL = 'meta-llama/Llama-3.1-8B'            # gated: the account must have been granted access

# The prompt format the model was trained with (notebooks 06l / 06k). LM Studio reads it from the GGUF.
CHAT_TEMPLATE = ("{{ bos_token }}{% for message in messages %}"
                 "{% if message['role'] == 'system' %}{{ message['content'] }}\n\n"
                 "{% elif message['role'] == 'user' %}### নির্দেশ:\n{{ message['content'] }}\n\n### উত্তর:\n"
                 "{% elif message['role'] == 'assistant' %}{{ message['content'] }}<|end_of_text|>\n\n{% endif %}{% endfor %}")


def check_access(api):
    """Fail early, with a clear message, if the login cannot read the repos."""
    from huggingface_hub import get_token
    if not get_token():
        sys.exit('Not logged in to Hugging Face. Run `hf auth login` or set HF_TOKEN, then run again.')
    print('logged in as:', api.whoami()['name'])
    for repo, kind in ((PROJECT_REPO, 'dataset'), (ADAPTER_REPO, 'model'), (BASE_MODEL, 'model')):
        try:
            api.list_repo_files(repo, repo_type=kind)
            print(f'  access OK: {repo}')
        except Exception as e:
            hint = (' Request access at https://huggingface.co/meta-llama/Llama-3.1-8B with this account.'
                    if repo == BASE_MODEL else ' Log in with the account that owns the repo (mahmud1419).')
            sys.exit(f'Cannot read {repo}: {type(e).__name__}.{hint}')


def download_project(target):
    from huggingface_hub import snapshot_download
    print(f'\ndownloading the project ({PROJECT_REPO}, about 8 GB) to {target} ...')
    snapshot_download(PROJECT_REPO, repo_type='dataset', local_dir=target)
    print('project downloaded')


def merge(work, adapter_dir=ADAPTER_DIR):
    """Merge the LoRA adapter into the base weights: W' = W + (alpha / r) * B @ A, tensor by tensor."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from huggingface_hub import snapshot_download
    print(f'\ndownloading {BASE_MODEL} (16 GB) ...')
    base = snapshot_download(BASE_MODEL, allow_patterns=['*.safetensors', '*.json'])
    print('downloading the Stage 2 adapter ...')
    print('adapter:', adapter_dir)
    ad_root = snapshot_download(ADAPTER_REPO, allow_patterns=[f'{adapter_dir}/*'], local_dir=os.path.join(work, 'adapter'))
    ad = os.path.join(ad_root, adapter_dir)
    out = os.path.join(work, 'merged'); os.makedirs(out, exist_ok=True)

    cfg = json.load(open(f'{ad}/adapter_config.json'))
    if cfg.get('use_dora') or cfg.get('use_rslora') or cfg.get('trainable_token_indices'):
        sys.exit('This adapter uses options the merge does not handle (DoRA / rsLoRA / trainable tokens).')
    scale = cfg['lora_alpha'] / cfg['r']
    lora = safe_open(f'{ad}/adapter_model.safetensors', 'pt'); lkeys = set(lora.keys())

    index = json.load(open(f'{base}/model.safetensors.index.json'))
    weight_map, used = {}, set()
    state = {'buf': {}, 'size': 0, 'n': 0}

    def flush():
        if not state['buf']: return
        state['n'] += 1; fn = f"merged-{state['n']:05d}.safetensors"
        save_file(state['buf'], f'{out}/{fn}', metadata={'format': 'pt'})
        for k in state['buf']: weight_map[k] = fn
        print(f"  wrote {fn} ({state['size'] / 1e9:.2f} GB)", flush=True)
        state['buf'], state['size'] = {}, 0

    print(f'merging {len(lkeys) // 2} LoRA modules (scale {scale}) into {out} ...')
    for shard in sorted(set(index['weight_map'].values())):
        f = safe_open(f'{base}/{shard}', 'pt')
        for k in f.keys():
            t = f.get_tensor(k)
            if k.endswith('.weight'):
                stem = 'base_model.model.' + k[:-len('.weight')]
                a, b = stem + '.lora_A.weight', stem + '.lora_B.weight'
                if a in lkeys and b in lkeys:
                    t = (t.float() + scale * (lora.get_tensor(b).float() @ lora.get_tensor(a).float())).to(t.dtype)
                    used.update((a, b))
            state['buf'][k] = t.contiguous(); state['size'] += t.numel() * t.element_size()
            if state['size'] > 2e9: flush()
        del f
    flush()
    if used != lkeys:
        sys.exit(f'{len(lkeys - used)} LoRA tensors were not applied: the adapter does not match the base model.')

    json.dump({'metadata': {'total_size': sum(os.path.getsize(f'{out}/{v}') for v in set(weight_map.values()))},
               'weight_map': weight_map}, open(f'{out}/model.safetensors.index.json', 'w'), indent=1)
    for fn in ('config.json', 'generation_config.json', 'tokenizer.json', 'special_tokens_map.json'):
        if os.path.exists(f'{base}/{fn}'): shutil.copy(f'{base}/{fn}', f'{out}/{fn}')
    tc = json.load(open(f'{base}/tokenizer_config.json')); tc['chat_template'] = CHAT_TEMPLATE
    json.dump(tc, open(f'{out}/tokenizer_config.json', 'w'), ensure_ascii=False, indent=1)

    # spot check: one merged weight must equal base + scale * B @ A
    k = 'model.layers.17.self_attn.v_proj.weight'
    w0 = safe_open(f"{base}/{index['weight_map'][k]}", 'pt').get_tensor(k).float()
    w1 = safe_open(f'{out}/{weight_map[k]}', 'pt').get_tensor(k).float()
    s = 'base_model.model.' + k[:-len('.weight')]
    d = scale * (lora.get_tensor(s + '.lora_B.weight').float() @ lora.get_tensor(s + '.lora_A.weight').float())
    ok = float(((w1 - w0) - d).abs().max()) < 1e-2
    print(f'check: merged weight = base + {scale} * B @ A -> {"OK" if ok else "FAILED"}')
    if not ok: sys.exit('merge check failed')
    print('merged model ready:', out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target', default=os.path.expanduser('~/FYDP'), help='where the project folder goes')
    p.add_argument('--work', default=os.path.expanduser('~/fydp-tools/model'), help='where the adapter and merged model go')
    p.add_argument('--skip-project', action='store_true', help='do not download the project folder')
    p.add_argument('--skip-merge', action='store_true', help='do not download Llama / merge the adapter')
    p.add_argument('--check-only', action='store_true', help='only check the login and repo access, download nothing')
    p.add_argument('--adapter-dir', default=ADAPTER_DIR, help=f'folder of the adapter inside {ADAPTER_REPO} (default: %(default)s)')
    a = p.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()
    check_access(api)
    if a.check_only: print('check only: nothing downloaded'); return
    if not a.skip_project: download_project(a.target)
    if not a.skip_merge: merge(a.work, a.adapter_dir)


if __name__ == '__main__':
    main()
