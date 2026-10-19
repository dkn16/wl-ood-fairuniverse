"""Score saved CNN and optional pSMILE predictions with the Phase 1 scorer."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import shlex

import numpy as np

from phase1_scoring.official_score import Scoring


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent if ROOT.name == 'src' else ROOT
DATA = Path('/pscratch/sd/d/dkn16/fair_universe_wl')
KEYS = ('avg_score', 'MSE', 'R_squared', 'avg_coverage')


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluate(y, mu, sigma, training_labels):
    """Use official code, then cross-check all four outputs independently."""
    if y.shape != mu.shape or y.shape != sigma.shape or y.shape[1] != 2:
        raise ValueError('Expected matching (N, 2) truth, means, and sigmas')
    if not all(np.isfinite(a).all() for a in (y, mu, sigma, training_labels)):
        raise ValueError('Nonfinite labels or predictions')
    if np.any(sigma <= 0):
        raise ValueError('Uncertainties must be positive standard deviations')
    scorer = Scoring()
    scorer.training_labels = training_labels
    scorer.reference_data = y
    scorer.ingestion_result = {'means': mu.tolist(), 'errorbars': sigma.tolist()}
    scorer.check_result()
    with contextlib.redirect_stdout(io.StringIO()):
        scorer.compute_scores()
    result = {key: float(scorer.scores_dict[key]) for key in KEYS}
    residual2 = (y - mu) ** 2
    gaussian_term = -np.mean(np.sum(residual2 / sigma**2 + np.log(sigma**2), axis=1))
    mse_penalty = 1000 * residual2.sum(axis=1).mean()
    mse_by_param = residual2.mean(axis=0)
    standardized_mse = mse_by_param / training_labels.var(axis=0)
    r2 = 1 - mse_by_param / y.var(axis=0)
    coverage = ((y >= mu - sigma) & (y <= mu + sigma)).mean(axis=0)
    independent = [max(float(gaussian_term - mse_penalty), -1e6),
                   standardized_mse.mean(), r2.mean(), coverage.mean()]
    np.testing.assert_allclose([result[k] for k in KEYS], independent,
                               rtol=1e-12, atol=1e-12)
    result.update(n_maps=len(y), gaussian_term=float(gaussian_term),
                  mse_penalty=float(mse_penalty), rmse=np.sqrt(mse_by_param).tolist(),
                  standardized_mse_by_parameter=standardized_mse.tolist(),
                  r2_by_parameter=r2.tolist(), coverage_by_parameter=coverage.tolist(),
                  mean_sigma=sigma.mean(axis=0).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path,
                        default=DATA / 'bnn_runs/psmile_2p_eps2e-4/predictive.npz')
    parser.add_argument('--training-labels', type=Path,
                        default=DATA / 'public_data/label_newrealization.npy')
    parser.add_argument('--output', type=Path, default=WORKSPACE / 'phase1_scoring/results')
    parser.add_argument('--include-psmile', action='store_true',
                        help='Also score each chain and all pooled post-warmup predictions')
    args = parser.parse_args()
    source = json.loads((ROOT / 'phase1_scoring/source.json').read_text())
    if sha256(ROOT / 'phase1_scoring/official_score.py') != source['sha256']:
        raise ValueError('Historical official scorer differs from the pinned source')
    labels = np.load(args.training_labels, allow_pickle=False)
    if labels.shape != (101, 256, 5):
        raise ValueError('Expected public challenge labels with shape (101, 256, 5)')
    training_labels = labels.reshape(-1, 5)[:, :2].astype(np.float64)
    results = {}
    psmile_metadata = None
    with np.load(args.predictions, allow_pickle=False) as data:
        if data['steps'][0] != 0:
            raise ValueError('First prediction record must be the unsampled warm starts')
        if args.include_psmile:
            warmup = int(data['warmup_steps'])
            steps = data['steps']
            post = steps > warmup
            if not post.any() or np.any(np.diff(steps) <= 0):
                raise ValueError('Require ordered records and at least one post-warmup record')
            psmile_metadata = {'warmup_steps': warmup,
                               'selected_steps': steps[post].tolist(),
                               'retained_records_per_chain': int(post.sum()),
                               'selection': 'steps > warmup_steps; equal weight across retained records and chains'}
        for split, title in [('val', 'seen'), ('test', 'unseen')]:
            y = data[f'y_{split}'].astype(np.float64)
            mu = data[f'{split}_mu'][0].astype(np.float64)
            sigma = data[f'{split}_sig'][0].astype(np.float64)
            if mu.shape != sigma.shape or mu.shape[1:] != y.shape:
                raise ValueError('Expected warm-start predictions with shape (members, N, 2)')
            predictions = {f'single_{i}': (mu[i], sigma[i]) for i in range(len(mu))}
            predictions['deep_ensemble'] = (
                mu.mean(axis=0), np.sqrt((sigma**2).mean(axis=0) + mu.var(axis=0)))
            if args.include_psmile:
                pmu = data[f'{split}_mu'][post].astype(np.float64)
                psigma = data[f'{split}_sig'][post].astype(np.float64)
                if pmu.shape != psigma.shape or pmu.shape[1:] != mu.shape:
                    raise ValueError('Unexpected pSMILE prediction dimensions')
                if not np.isfinite(pmu).all() or not np.isfinite(psigma).all() or np.any(psigma <= 0):
                    raise ValueError('Invalid post-warmup predictions or uncertainties')
                psmile_metadata['chains'] = len(mu)
                psmile_metadata['pooled_predictive_components'] = int(post.sum()) * len(mu)
                for chain in range(len(mu)):
                    predictions[f'psmile_chain_{chain}'] = (
                        pmu[:, chain].mean(axis=0),
                        np.sqrt((psigma[:, chain]**2).mean(axis=0) + pmu[:, chain].var(axis=0)))
                pooled_mu = pmu.reshape(-1, *y.shape)
                pooled_sigma = psigma.reshape(-1, *y.shape)
                predictions['psmile_pooled'] = (
                    pooled_mu.mean(axis=0),
                    np.sqrt((pooled_sigma**2).mean(axis=0) + pooled_mu.var(axis=0)))
            results[title] = {name: evaluate(y, m, s, training_labels)
                              for name, (m, s) in predictions.items()}
            results[title]['single_average'] = {
                key: float(np.mean([results[title][f'single_{i}'][key]
                                    for i in range(len(mu))])) for key in KEYS}
        heldout_indices = data['test_cosmo_idx'].tolist()
    names = list(results['seen'])
    results['equal_split_average'] = {
        name: {key: (results['seen'][name][key] + results['unseen'][name][key]) / 2
               for key in KEYS} for name in names}
    gains = {}
    for split, rows in results.items():
        gains[split] = {
            'score_vs_average_single': rows['deep_ensemble']['avg_score'] - rows['single_average']['avg_score'],
            'score_vs_best_single': rows['deep_ensemble']['avg_score'] - max(
                rows[name]['avg_score'] for name in names if name.startswith('single_') and name != 'single_average'),
            'standardized_mse_reduction_percent': 100 * (1 - rows['deep_ensemble']['MSE'] / rows['single_average']['MSE'])}
        if args.include_psmile:
            gains[split]['psmile_score_vs_ensemble'] = rows['psmile_pooled']['avg_score'] - rows['deep_ensemble']['avg_score']
            gains[split]['psmile_mse_reduction_vs_ensemble_percent'] = 100 * (1 - rows['psmile_pooled']['MSE'] / rows['deep_ensemble']['MSE'])
    metadata = {
        'source': source, 'predictions': str(args.predictions.resolve()),
        'predictions_sha256': sha256(args.predictions),
        'training_labels': str(args.training_labels.resolve()),
        'training_labels_sha256': sha256(args.training_labels),
        'scoring_script_sha256': sha256(Path(__file__)),
        'record_step': 0, 'parameters': ['Omega_m', 'S8'],
        'mse_standardization_std': training_labels.std(axis=0).tolist(),
        'heldout_cosmology_indices': heldout_indices,
        'verification': 'All four official metrics match independent NumPy calculations at rtol=atol=1e-12.',
        'ensemble': 'Equal-weight mixture moments: mean(mu), variance=mean(sigma**2)+var(mu,ddof=0). No recalibration.',
        'scope': 'Local held-out realizations/cosmologies; not the organizers final holdout simulations. Seen split was used for model selection.',
        'aggregation': 'Equal weight for seen and unseen, irrespective of split size; single_average averages metrics, not predictions.'}
    if args.include_psmile:
        metadata['psmile'] = psmile_metadata
        if args.predictions.parent.name == 'psmile_2p_eps2e-4':
            psmile_metadata['run_limitation'] = (
                'Original 22,000-step run: step-size collapse and poor mixing are documented '
                'in the project README. These scores do not validate its posterior uncertainty estimates.')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'scores.json').write_text(json.dumps(
        {'metadata': metadata, 'results': results, 'ensemble_gains': gains}, indent=2) + '\n')
    with (args.output / 'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['split', 'model', *KEYS])
        writer.writeheader()
        for split, rows in results.items():
            for name, row in rows.items():
                writer.writerow({'split': split, 'model': name, **{k: row[k] for k in KEYS}})
    lines = [
        '# Phase 1 challenge scoring: individual CNNs, deep ensemble' + (' and pSMILE' if args.include_psmile else ''), '',
        'Four independently trained 80-epoch CNNs, evaluated from the saved step-0 predictions.',
        ('pSMILE predictions are also included after excluding all warmup records.' if args.include_psmile
         else 'No pSMILE samples enter these scores.') + ' No uncertainty calibration was fitted.', '',
        f'Uses the unmodified [organizers\' Phase 1 scorer]({source["source_url"]}).',
        'Higher score is better: `-mean(sum((y-mu)^2/sigma^2 + log(sigma^2) + 1000*(y-mu)^2))`.',
        'The score uses physical units. MSE is separately standardized by the full public',
        '101-cosmology label distribution; R² is computed within each evaluation split.',
        'Coverage is the mean fraction within mu ± sigma over both parameters (nominal 68.27%).', '',
        'Ensemble mean = mean(mu); ensemble variance = mean(sigma²) + var(mu).',
        'The single-average row averages the four individual metrics.', '',
        '| Model | Seen score | Unseen score | Equal-weight average |',
        '|---|---:|---:|---:|']
    for name in names:
        lines.append(f'| {name} | ' + ' | '.join(
            f'{results[split][name]["avg_score"]:.6f}' for split in results) + ' |')
    for split, rows in results.items():
        lines += ['', f'## {split}', '',
                  '| Model | Score ↑ | Standardized MSE ↓ | Mean R² ↑ | Mean coverage |',
                  '|---|---:|---:|---:|---:|']
        for name, row in rows.items():
            lines.append(f'| {name} | {row["avg_score"]:.6f} | {row["MSE"]:.6f} | '
                         f'{row["R_squared"]:.6f} | {row["avg_coverage"]:.6f} |')
        gain = gains[split]
        lines += ['', f'Ensemble score gain: {gain["score_vs_average_single"]:+.6f} vs average single; '
                  f'{gain["score_vs_best_single"]:+.6f} vs best single on this split.',
                  f'Standardized MSE reduction vs average single: {gain["standardized_mse_reduction_percent"]:.3f}%.']
        if args.include_psmile:
            lines += [f'pSMILE pooled score change vs deep ensemble: {gain["psmile_score_vs_ensemble"]:+.6f}.',
                      f'pSMILE standardized MSE reduction vs deep ensemble: {gain["psmile_mse_reduction_vs_ensemble_percent"]:.3f}% (negative means worse).']
    if args.include_psmile:
        lines += ['', '## pSMILE sample selection', '',
                  f'Warmup: {warmup} steps. Selected {int(post.sum())} records per chain, '
                  f'from step {int(steps[post][0])} through {int(steps[post][-1])}.',
                  f'Pooled {psmile_metadata["pooled_predictive_components"]} predictive components across '
                  f'{psmile_metadata["chains"]} chains. These retained samples are correlated.',
                  'Both ensemble and pSMILE use mean(mu) and variance mean(sigma²) + var(mu).',
                  'The pooled score is calculated from these predictive moments, not by averaging individual sample scores.']
        if 'run_limitation' in psmile_metadata:
            lines += ['', psmile_metadata['run_limitation']]
    lines += ['', '## Evaluation scope and verification', '',
              f'Seen: {results["seen"]["deep_ensemble"]["n_maps"]:,} held-out realizations. '
              f'Unseen: {results["unseen"]["deep_ensemble"]["n_maps"]:,} maps from cosmologies {heldout_indices}.',
              'The seen split was used for checkpoint selection. These splits are not the',
              'organizers’ final holdout, which used new simulations. These scores do not establish an official rank.',
              'Only five cosmologies are held out; the gains here are descriptive, not a significance claim.',
              'The [official final evaluation](https://fair-universe.lbl.gov/WeakLensing-Uncertainty-Challenge.html)',
              'reports seen, unseen, and an equal-weight average; we use the same aggregation.', '',
              metadata['verification'],
              'The full JSON includes input/source hashes, score components, and per-parameter diagnostics.', '',
              'Reproduce from the project directory:', '', '```bash',
              'module load conda && conda activate diffuser',
              'python ' + shlex.quote(str(Path(__file__).resolve())) + ' --predictions ' + shlex.quote(str(args.predictions))
              + (' --include-psmile' if args.include_psmile else '')
              + ' --output ' + shlex.quote(str(args.output)), '```', '']
    report = '\n'.join(lines)
    (args.output / 'report.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
