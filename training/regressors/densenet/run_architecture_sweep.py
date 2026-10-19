"""Frozen-source Phase 1 screening and validation-selected four-seed follow-up."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2) + '\n'); temp.replace(path)


def training_command(code, root, config, seed, epochs=80):
    return [sys.executable, '-u', str(code/'train_cnn.py'),
            '--architecture', config['architecture'], '--loss', 'gauss', '--n_params', '2',
            '--train_set', 'phase1', '--holdout_cosmo', '0', '--val_frac', '0.078125',
            '--seed', str(seed), '--epochs', str(epochs), '--batch_size', '64',
            '--lr', str(config['lr']), '--weight_decay', str(config['weight_decay']),
            '--ema', '0.998', '--warmup', '3', '--flip', '--precise_bn', '50',
            '--workers', '6', '--selection_metric', 'phase1_score', '--eval_fp32', '--pool_fp32',
            '--save_epoch_weights', '--resume', 'auto', '--out_dir', str(root)]


def complete(root, epochs):
    try:
        history = read_json(root/'history.json')
        return (len(history) == epochs and history[-1]['epoch'] == epochs-1
                and (root/'best_model.pt').is_file() and (root/'best_metrics.json').is_file()
                and all((root/'epoch_weights'/f'epoch_{i:03d}.pt').is_file() for i in range(epochs)))
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def choose_finalists(plan, root):
    """Require the complete screen and rank each backbone by validation alone."""
    by_architecture = {}
    for config in plan['screen']:
        directory = root/'screen'/config['id']
        if not complete(directory, plan['epochs']):
            raise ValueError(f'Incomplete screening run: {directory}')
        best = read_json(directory/'best_metrics.json')
        if best['selection_metric'] != 'phase1_score': raise ValueError('Wrong selection metric')
        record = dict(config, validation_score=best['val_p1score'], selected_epoch=best['epoch'],
                      seed0_directory=str(directory))
        previous = by_architecture.get(config['architecture'])
        if previous is None or record['validation_score'] > previous['validation_score']:
            by_architecture[config['architecture']] = record
    return sorted(by_architecture.values(), key=lambda r: (-r['validation_score'], r['id']))[:plan['finalists']]


def verify_source(code):
    for name, expected in read_json(code/'sha256.json').items():
        with (code/name).open('rb') as stream: actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected: raise ValueError(f'Frozen source changed: {name}')


def run_tasks(tasks, root, status_name):
    """Four isolated single-GPU children; stop without automatic resubmission."""
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3').split(',')
    if len(devices) != 4: raise ValueError(f'Expected four visible GPUs, got {devices}')
    root.mkdir(parents=True, exist_ok=True)
    active, done, failed = {}, [], []
    pending = list(tasks)
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        for item in active.values():
            if item['process'].poll() is None:
                os.killpg(item['process'].pid, signal.SIGTERM)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1): signal.signal(sig, stop)

    def status():
        write_json(root/f'{status_name}.json', dict(job_id=os.environ.get('SLURM_JOB_ID'),
                   updated_utc=datetime.now(timezone.utc).isoformat(), completed=done, failed=failed,
                   active=[x['name'] for x in active.values()], pending=[t[0] for t in pending],
                   interrupted=interrupted))

    while pending or active:
        if not interrupted:
            for device in devices:
                if device in active or not pending: continue
                name, command, logfile = pending.pop(0)
                logfile.parent.mkdir(parents=True, exist_ok=True)
                stream = logfile.open('a'); stream.write('\nCOMMAND '+json.dumps(command)+'\n'); stream.flush()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS='4',
                           MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
                process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                active[device] = dict(name=name, process=process, stream=stream)
                print(f'Started {name} on GPU {device}', flush=True)
        for device, item in list(active.items()):
            result = item['process'].poll()
            if result is None: continue
            item['stream'].close()
            (done if result == 0 else failed).append(item['name'])
            print(f'Finished {item["name"]}: exit {result}', flush=True)
            del active[device]
        status()
        if interrupted and not active: break
        time.sleep(2)
    if interrupted: raise SystemExit(75)
    if failed: raise RuntimeError(f'Failed runs: {failed}; see individual logs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--stage', choices=['screen', 'finalists'], required=True)
    parser.add_argument('--architecture')
    args = parser.parse_args()
    code = Path(__file__).resolve().parent
    verify_source(code)
    plan = read_json(args.plan)
    root = Path(plan['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'screen':
        configs = [c for c in plan['screen'] if args.architecture is None or c['architecture'] == args.architecture]
        if not configs: raise ValueError('Architecture missing from plan')
        tasks = []
        for config in configs:
            directory = root/'screen'/config['id']
            if not complete(directory, plan['epochs']):
                tasks.append((config['id'], training_command(code,directory,config,0,plan['epochs']),
                              root/'logs'/f'{config["id"]}.log'))
        run_tasks(tasks, root, f'status_{args.architecture or "screen"}')
        for config in configs:
            if not complete(root/'screen'/config['id'], plan['epochs']): raise ValueError('Missing archived weights')
        write_json(root/f'complete_{args.architecture or "screen"}.json', {'runs':[c['id'] for c in configs]})
    else:
        selected = choose_finalists(plan, root)
        selected_path = root/'selection.json'
        if selected_path.exists() and read_json(selected_path) != selected:
            raise ValueError('Finalist selection changed on resume')
        write_json(selected_path, selected)
        tasks = []
        for config in selected:
            for seed in range(1, 4):
                directory = root/'finalists'/config['architecture']/f'seed{seed}'
                if not complete(directory, plan['epochs']):
                    name = f'{config["architecture"]}_seed{seed}'
                    tasks.append((name,training_command(code,directory,config,seed,plan['epochs']),root/'logs'/f'{name}.log'))
        run_tasks(tasks, root, 'status_finalists')
        for config in selected:
            for seed in range(1,4):
                if not complete(root/'finalists'/config['architecture']/f'seed{seed}', plan['epochs']):
                    raise ValueError('Missing finalist weights')
        tasks = []
        for config in selected:
            for seed in range(4):
                directory = Path(config['seed0_directory']) if seed==0 else root/'finalists'/config['architecture']/f'seed{seed}'
                out = root/'evaluation'/config['architecture']/f'seed{seed}'
                name = f'evaluate_{config["architecture"]}_seed{seed}'
                tasks.append((name,[sys.executable,'-u',str(code/'evaluate_architectures.py'),
                                   '--member',str(directory),'--output',str(out)],root/'logs'/f'{name}.log'))
        run_tasks(tasks, root, 'status_evaluation')
        subprocess.run([sys.executable,str(code/'evaluate_architectures.py'),'--aggregate',str(args.plan)],check=True)
        (root/'COMPLETE').write_text(datetime.now(timezone.utc).isoformat()+'\n')


if __name__ == '__main__': main()
