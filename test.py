#Load Standard Libraries
import argparse
import csv
import json
import os
from collections import defaultdict

import nibabel as nib
import numpy as np

#Load Torch Libraries
import torch

#Load Monai Packages
from monai.inferers import SlidingWindowInferer
from monai.metrics import SSIMMetric

#Load Custom
from utils import (create_test_dataloader, MultiModel, ECE_FUNCS, mscr_loss, parse_args_with_config, cohort,
                   error_diagnostics, MONTAGES)


def parse_montage_scale(spec):
    """'F3F4=0.97,C3Fp2=1.03' or a montage_scale.json (fit_montage_scale.py) -> {montage: scale}; None -> {}."""
    if not spec:
        return {}
    if spec.endswith('.json'):
        with open(spec) as f:
            return {m: float(v['scale']) for m, v in json.load(f)['montages'].items()}
    out = dict(kv.split('=') for kv in spec.split(','))
    if set(out) != set(MONTAGES):
        raise ValueError(f'-montage_scale needs exactly {MONTAGES}, got {sorted(out)}')
    return {m: float(v) for m, v in out.items()}


def center_crop(t, roi):
    sl = [slice(None), slice(None)]
    for dim, r in zip(t.shape[2:], roi):
        s = max(0, (dim - r) // 2)
        sl.append(slice(s, s + r))
    return t[tuple(sl)]


def main():
    parser = argparse.ArgumentParser()
    # Model/ROI settings default to the ones stored in <save_path stem>_last.pth (written by train.py);
    # explicit flags override them. Fallbacks (no checkpoint args) = the first 256^3 run.
    parser.add_argument('-x', type=int, default=None)
    parser.add_argument('-y', type=int, default=None)
    parser.add_argument('-z', type=int, default=None)
    parser.add_argument('-head', choices=['conv1', 'conv3relu', 'paper'], default=None)
    parser.add_argument('-montage_norm', choices=['batch', 'instance', 'group'], default=None)
    parser.add_argument('-root_dir', type=str, default='cache', help='cache directory written by preprocess.py')
    parser.add_argument('-in_channels_img', type=int, default=1)
    parser.add_argument('-in_channels_vector', type=int, default=2)
    parser.add_argument('-out_channels', type=int, default=1)
    parser.add_argument('-feature_size', type=int, default=None)
    parser.add_argument('-flash_attention', action='store_true')
    parser.add_argument('-montage_scale_param', choices=['none', 'exp'], default=None)
    parser.add_argument('-montage_cond', choices=['head', 'film'], default=None)
    parser.add_argument('-decoder', choices=['shared', 'per_montage'], default=None)
    parser.add_argument('-split', choices=['Test', 'Val'], default='Test',
                        help='Val: evaluate the validation split the same way (used to fit -montage_scale, exp 01)')
    parser.add_argument('-montage_scale', type=str, default=None,
                        help='post-hoc gain per montage applied to the prediction before metrics/saving (exp 01): '
                             '"F3F4=0.97,C3Fp2=1.03" or a montage_scale.json from fit_montage_scale.py')
    parser.add_argument('-save_path', type=str, default='Models/best_model.pth', help='trained model (state_dict)')
    parser.add_argument('-results_path', type=str, default='best_model', help='sub-folder of Results/')
    parser.add_argument('-sw_batch_size', type=int, default=4)
    parser.add_argument('-overlap', type=float, default=0.25)
    parser.add_argument('-label_clip', type=float, default=3.0, help='clip labels above this (as in original test)')
    parser.add_argument('-amp', choices=['bf16', 'fp16', 'none'], default='bf16')
    parser.add_argument('-no_save', action='store_true', help='do not write prediction NIfTIs')
    parser.add_argument('-limit', type=int, default=None, help='debug: evaluate only the first N test samples')
    parser.add_argument('-include_empty', action='store_true',
                        help='keep the all-zero test label 117166_C3Fp2 (n=88, as in NOTES 7b)')
    args = parse_args_with_config(parser)

    fallback = {'x': 256, 'y': 256, 'z': 256, 'head': 'conv1', 'montage_norm': 'batch', 'feature_size': 24,
                'montage_scale_param': 'none', 'montage_cond': 'head', 'decoder': 'shared'}
    last = os.path.splitext(args.save_path)[0] + '_last.pth'
    train_args = torch.load(last, map_location='cpu', weights_only=False).get('args', {}) if os.path.exists(last) else {}
    for k, v in fallback.items():
        if getattr(args, k) is None:
            setattr(args, k, train_args.get(k, v))
    print(f'Config: roi {args.x}x{args.y}x{args.z}, head {args.head}, montage_norm {args.montage_norm}, '
          f'feature_size {args.feature_size}, montage scale {args.montage_scale_param}, cond {args.montage_cond}, '
          f'decoder {args.decoder} (from {last if train_args else "defaults"}); '
          f'model forward in {args.amp}, metrics in fp32', flush=True)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'none': None}[args.amp]
    roi = (args.x, args.y, args.z)

    print('Loading Data...', flush=True)
    test_loader = create_test_dataloader(args.root_dir, label_clip=args.label_clip, exclude=not args.include_empty,
                                         split=args.split)
    scale = parse_montage_scale(args.montage_scale)
    if scale:
        print(f'Post-hoc montage scale: {scale}', flush=True)

    print('Define Model...', flush=True)
    model = MultiModel(args.in_channels_img, args.in_channels_vector, args.out_channels, *roi,
                       feature_size=args.feature_size, use_flash_attention=args.flash_attention,
                       head=args.head, montage_norm=args.montage_norm, montage_scale_param=args.montage_scale_param,
                       montage_cond=args.montage_cond, decoder=args.decoder).to(device)
    model.load_state_dict(torch.load(args.save_path, map_location=device))
    model.eval()

    inferer = SlidingWindowInferer(roi_size=roi, sw_batch_size=args.sw_batch_size, overlap=args.overlap,
                                   mode='gaussian')
    ssim = SSIMMetric(spatial_dims=3)
    results_dir = os.path.join('Results', args.results_path)
    os.makedirs(results_dir, exist_ok=True)

    # group 'old' = 256^3 in-house scans, 'young' = 260x311x260 HCP scans (same split as original script)
    autocast = lambda: torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)
    metrics = defaultdict(lambda: defaultdict(float))
    rows, bin_rows = [], []  # per-sample metrics + diagnostics, and per-sample error by true-|J| bin (CSV outputs)
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if args.limit is not None and i >= args.limit:
                break
            input_data = batch['input_data'].to(device).float()
            vector = batch['vector'].to(device)
            label = batch['label'].to(device).float()  # clipped at label_clip by the dataset
            vector_label = batch['montage'].to(device)
            name = batch['Name'][0]

            with autocast():  # network forward only; metrics below run in fp32 (SSIM's conv3d was bf16 before)
                output = inferer(inputs=input_data, network=lambda x: model.predict(x, vector))
                output_class = model(center_crop(input_data, roi), vector)[1].argmax(dim=1)
            output = output.float()
            if scale:
                output = output * scale[MONTAGES[int(batch['montage'][0])]]

            m = {
                'MAE': torch.abs(output - label).mean().item(),
                'MSE': ((output - label) ** 2).mean().item(),
                'SSIM': ssim(output, label).mean().item(),
                'ECE_eq2': ECE_FUNCS['eq2'](output, label).item(),
                'ECE_legacy': ECE_FUNCS['legacy'](output, label).item(),
                'ECE_unweighted': ECE_FUNCS['unweighted'](output, label).item(),
                'MSCR': mscr_loss(output, label).item(),
                'Accuracy': 100.0 * (output_class == vector_label).float().item(),
                'NegFrac': (output < 0).float().mean().item(),
            }
            group = cohort(batch['shape'][0])
            diag, bins = error_diagnostics(output, label)
            sid, montage = batch['subject'][0], name[len(batch['subject'][0]) + 1:]
            rows.append({'name': name, 'subject': sid, 'montage': montage, 'group': group, **m, **diag})
            bin_rows += [{'name': name, 'subject': sid, 'montage': montage, 'group': group, **b} for b in bins]
            for g in ('All', group):
                metrics[g]['n'] += 1
                for k, v in m.items():
                    metrics[g][k] += v

            if not args.no_save:
                affine = np.load(os.path.join(args.root_dir, args.split, f"{batch['subject'][0]}_affine.npy"))
                nib.save(nib.Nifti1Image(output.squeeze().cpu().numpy(), affine),
                         os.path.join(results_dir, f'{name}_output_J.nii.gz'))
            print(f'Finished Running: {name}, ' + ', '.join(f'{k}: {v:.5f}' for k, v in m.items()), flush=True)

    summary = {}
    for g, d in metrics.items():
        n = d.pop('n')
        summary[g] = {'n': int(n), **{k: v / n for k, v in d.items()}}
        print(f'{g} (n={int(n)}) - ' + ', '.join(f'{k}: {v / n:.5f}' for k, v in d.items()), flush=True)

    # Machine-readable outputs for experiments/scripts/tdcs_report.py (written even with -no_save).
    for fname, data in (('per_sample.csv', rows), ('binned.csv', bin_rows)):
        if data:
            with open(os.path.join(results_dir, fname), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    with open(os.path.join(results_dir, 'summary.json'), 'w') as f:
        json.dump({'model': args.save_path, 'split': args.split, 'montage_scale': scale, 'config': {k: v for k, v in vars(args).items()}, 'groups': summary}, f,
                  indent=1, default=str)
    print(f'Wrote per_sample.csv, binned.csv, summary.json to {results_dir}', flush=True)


if __name__ == '__main__':
    main()
