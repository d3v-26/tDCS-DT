#Load Standard Libraries
import copy
import inspect
import json
import os

import numpy as np

#Load Torch Libraries
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, DistributedSampler, Subset

#Load Monai Packages
from monai.networks.nets import SwinUNETR, EfficientNet

##########################################################################################################################

# Dataloading Tools
#
# Data comes from the .npy cache written by preprocess.py (T1 already scaled to [0, 1]).
# Each (subject, montage) pair is one sample, exactly like the original CustomDataset:
#   vector [[1],[0]] -> F3-F4,  vector [[0],[1]] -> C3-Fp2

MONTAGES = ('F3F4', 'C3Fp2')

# (subject, montage) pairs whose label is all zeros in the source data (failed ROAST runs; verified in the original
# NIfTIs and in the byte-identical /orange copy, NOTES 8d). They are dropped from every split.
EXCLUDE = {('101915', 'F3F4'), ('103111', 'C3Fp2'), ('117166', 'C3Fp2')}

# Paper (Sec. 2.2): "random data flips and intensity shifts both at a probability of 0.1".
AUG_PROB = 0.1
SHIFT_OFFSET = 0.1   # max |shift| of the [0, 1] T1 (MONAI RandShiftIntensity offsets, as in the SwinUNETR tutorials)
LR_AXIS = 0          # all cached volumes are LAS or RAS, so axis 0 is left/right


def load_ids(cache_dir, split):
    path = os.path.join(cache_dir, split, 'ids.npy')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found - run preprocess.py first')
    return [str(s) for s in np.load(path)]


class TDCSDataset(Dataset):
    def __init__(self, cache_dir, split, roi_size=None, train=False, spatial_aug=False, ids=None,
                 aug='none', label_clip=None, exclude=True):
        """aug: 'none' | 'paper' (training only). 'paper' = intensity shift p=0.1 on every sample, plus a left/right
        flip p=0.1 for F3-F4 only (an L/R flip turns C3-Fp2 into C4-Fp1, a montage not in the data).
        spatial_aug: the original pipeline's flips on all 3 axes + rot90 (mislabels data, kept only for reference).
        label_clip: clip labels at this value (None = no clipping)."""
        self.dir = os.path.join(cache_dir, split)
        self.ids = ids if ids is not None else load_ids(cache_dir, split)
        self.items = [(sid, m) for sid in self.ids for m in range(len(MONTAGES))
                      if not (exclude and (sid, MONTAGES[m]) in EXCLUDE)]
        self.roi_size = tuple(roi_size) if roi_size is not None else None
        self.train = train
        self.spatial_aug = spatial_aug
        self.aug = aug
        self.label_clip = label_clip

    def __len__(self):
        return len(self.items)

    def _crop_slices(self, shape):
        # Random crop for training, centre crop otherwise (original val/test used RandSpatialCropd,
        # which made the validation metric non-deterministic).
        sl = []
        for dim, roi in zip(shape, self.roi_size):
            if dim <= roi:
                sl.append(slice(0, dim))
                continue
            start = np.random.randint(0, dim - roi + 1) if self.train else (dim - roi) // 2
            sl.append(slice(start, start + roi))
        return tuple(sl)

    def _pad(self, arr):
        pad = [(0, max(0, r - s)) for s, r in zip(arr.shape, self.roi_size)]
        return np.pad(arr, pad) if any(p[1] for p in pad) else arr

    def __getitem__(self, index):
        sid, m = self.items[index]
        t1 = np.load(os.path.join(self.dir, f'{sid}_T1.npy'), mmap_mode='r')
        label = np.load(os.path.join(self.dir, f'{sid}_J_{MONTAGES[m]}.npy'), mmap_mode='r')
        shape = t1.shape

        if self.roi_size is not None:
            sl = self._crop_slices(shape)
            t1, label = self._pad(np.asarray(t1[sl])), self._pad(np.asarray(label[sl]))
        else:
            t1, label = np.asarray(t1), np.asarray(label)

        if self.train and self.spatial_aug:
            # Same augmentation as the original pipeline (RandFlipd x3 p=0.1, RandRotate90d p=0.1).
            # NOTE: an L/R flip turns C3-Fp2 into C4-Fp1, so this mislabels data; off by default.
            for axis in range(3):
                if np.random.rand() < 0.1:
                    t1, label = np.flip(t1, axis), np.flip(label, axis)
            if np.random.rand() < 0.1:
                k = np.random.randint(1, 4)
                t1, label = np.rot90(t1, k, axes=(0, 1)), np.rot90(label, k, axes=(0, 1))

        if self.train and self.aug == 'paper':
            # F3-F4 is mirror-symmetric: the mirrored head with F4-F3 has the same |J| as F3-F4 (polarity
            # reversal only flips the sign of J), so the flipped pair is a valid F3-F4 sample.
            if MONTAGES[m] == 'F3F4' and np.random.rand() < AUG_PROB:
                t1, label = np.flip(t1, LR_AXIS), np.flip(label, LR_AXIS)
            if np.random.rand() < AUG_PROB:
                # shift in float32, cast back so every sample in a batch has the same dtype (float16 cache)
                t1 = (t1.astype(np.float32) + np.random.uniform(-SHIFT_OFFSET, SHIFT_OFFSET)).astype(t1.dtype)

        if self.label_clip is not None:
            label = np.minimum(label, self.label_clip)

        vector = torch.zeros(len(MONTAGES), 1)
        vector[m, 0] = 1.0
        return {
            'input_data': torch.from_numpy(np.ascontiguousarray(t1)).unsqueeze(0),        # float16, [0,1] (+/- shift)
            'label': torch.from_numpy(np.ascontiguousarray(label)).float().unsqueeze(0),
            'vector': vector,
            'montage': m,
            'Name': f'{sid}_{MONTAGES[m]}',
            'subject': sid,
            'shape': torch.tensor(shape),
        }


def _loader(dataset, batch_size, shuffle, num_workers, drop_last=False, sampler=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None)


def create_dataloaders(batch_size, cache_dir, x, y, z, num_workers=8, spatial_aug=False, rank=0, world_size=1,
                       aug='none', label_clip=None):
    """batch_size is per GPU. With world_size > 1 the training set is sharded with a DistributedSampler and the
    validation set is split round-robin across ranks (each rank evaluates a disjoint subset)."""
    train_ds = TDCSDataset(cache_dir, 'Train', roi_size=(x, y, z), train=True, spatial_aug=spatial_aug, aug=aug,
                           label_clip=label_clip)
    # Validation runs on the full volume with a sliding window (shapes differ -> batch size 1).
    val_ds = TDCSDataset(cache_dir, 'Val', roi_size=None, train=False, label_clip=label_clip)
    if world_size > 1:
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        train_loader = _loader(train_ds, batch_size, False, num_workers, drop_last=True, sampler=sampler)
        val_ds = Subset(val_ds, list(range(rank, len(val_ds), world_size)))
    else:
        train_loader = _loader(train_ds, batch_size, True, num_workers, drop_last=True)
    val_loader = _loader(val_ds, 1, False, max(1, num_workers // 2))
    return train_loader, val_loader


def create_test_dataloader(cache_dir, num_workers=4, label_clip=3.0, exclude=True, split='Test'):
    return _loader(TDCSDataset(cache_dir, split, roi_size=None, train=False, label_clip=label_clip, exclude=exclude),
                   1, False, num_workers)

##########################################################################################################################

# Model


# SwinUNETR decoder blocks in forward order (MONAI 1.5/1.6 names). With feature size f they output 8f, 4f, 2f, f, f
# channels; `out` is the final 1x1x1 conv.
DECODER_BLOCKS = ('decoder5', 'decoder4', 'decoder3', 'decoder2', 'decoder1', 'out')


def swin_encode(sw, x):
    """Encoder half of MONAI SwinUNETR.forward (MONAI 1.5/1.6): returns the skip features for the decoder."""
    hidden = sw.swinViT(x, sw.normalize)
    return (sw.encoder1(x), sw.encoder2(hidden[0]), sw.encoder3(hidden[1]), sw.encoder4(hidden[2]),
            sw.encoder10(hidden[4]), hidden[3])


def swin_decode(dec, feats, film=None, v=None):
    """Decoder half of SwinUNETR.forward. `dec` maps DECODER_BLOCKS names to modules (a SwinUNETR or a ModuleDict).
    film: optional ModuleList of 5 Linear(n_montages -> 2C) layers applied after decoder5..decoder1 as
    h * (1 + gamma) + beta, with v the montage vector (B x n_montages)."""
    enc0, enc1, enc2, enc3, dec4, h3 = feats
    skips = (h3, enc3, enc2, enc1, enc0)
    h = dec4
    for i, (name, skip) in enumerate(zip(DECODER_BLOCKS[:5], skips)):
        h = getattr(dec, name)(h, skip) if not isinstance(dec, nn.ModuleDict) else dec[name](h, skip)
        if film is not None:
            gamma, beta = film[i](v).to(h.dtype).chunk(2, dim=1)
            h = h * (1 + gamma[..., None, None, None]) + beta[..., None, None, None]
    return (dec.out if not isinstance(dec, nn.ModuleDict) else dec['out'])(h)


class MultiModel(nn.Module):
    def __init__(self, in_channels_img, in_channels_vector, out_channels, x, y, z,
                 feature_size=24, use_checkpoint=False, use_flash_attention=False, head='conv1', montage_norm='batch',
                 montage_scale_param='none', montage_cond='head', decoder='shared'):
        """head: 'conv1'     1x1x1 conv, no activation (original code; outputs can be negative)
                 'conv3relu' 3x3x3 conv -> ReLU (paper Fig. 1 without the norm layer, see NOTES 10)
                 'paper'     3x3x3 conv -> BatchNorm -> ReLU (paper Fig. 1 exactly)
           montage_norm: 'batch' (MONAI default = original) | 'instance' | 'group' for the EfficientNet classifier.
           Montage-specific capacity (experiments 02-04; defaults = original model, identical parameters and keys):
           montage_scale_param: 'none' | 'exp'  learned per-montage gain exp(a_m) on the output (02)
           montage_cond:        'head' | 'film' montage one-hot only at the head, or also FiLM after every decoder
                                                block, zero-initialised (03)
           decoder:             'shared' | 'per_montage' one decoder (+ out conv and head) per montage on a shared
                                                encoder; montage 0 uses the backbone's own decoder (04)"""
        super(MultiModel, self).__init__()
        kw = dict(in_channels=in_channels_img, out_channels=out_channels, spatial_dims=3,
                  feature_size=feature_size, use_checkpoint=use_checkpoint)
        if 'img_size' in inspect.signature(SwinUNETR.__init__).parameters:  # removed in MONAI >= 1.5
            kw['img_size'] = (x, y, z)
        if use_flash_attention:  # MONAI >= 1.5: fused SDPA, avoids materialising the window-attention matrix
            if 'use_flash_attention' not in inspect.signature(SwinUNETR.__init__).parameters:
                raise ValueError('use_flash_attention needs MONAI >= 1.5')
            kw['use_flash_attention'] = True
        self.backbone = SwinUNETR(**kw)
        self.n_montages = in_channels_vector
        self.montage_scale_param, self.montage_cond, self.decoder = montage_scale_param, montage_cond, decoder
        if montage_scale_param not in ('none', 'exp') or montage_cond not in ('head', 'film') or \
                decoder not in ('shared', 'per_montage'):
            raise ValueError(f'bad montage options {montage_scale_param}, {montage_cond}, {decoder}')
        if montage_cond == 'film':
            chans = (8 * feature_size, 4 * feature_size, 2 * feature_size, feature_size, feature_size)
            self.film = nn.ModuleList(nn.Linear(in_channels_vector, 2 * c) for c in chans)
            for lin in self.film:  # identity at init: the model starts as the 'head' model
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        if decoder == 'per_montage':
            # independent random init per montage (a fresh SwinUNETR provides the decoder blocks)
            self.extra_decoders = nn.ModuleList(
                nn.ModuleDict({n: getattr(SwinUNETR(**kw), n) for n in DECODER_BLOCKS})
                for _ in range(in_channels_vector - 1))
        if montage_scale_param == 'exp':
            self.montage_log_scale = nn.Parameter(torch.zeros(in_channels_vector))

        c_in = out_channels + in_channels_vector
        if head == 'conv1':
            self.head = nn.Conv3d(c_in, 1, kernel_size=1)
        elif head == 'conv3relu':
            self.head = nn.Sequential(nn.Conv3d(c_in, 1, kernel_size=3, padding=1), nn.ReLU())
        elif head == 'paper':
            self.head = nn.Sequential(nn.Conv3d(c_in, 1, kernel_size=3, padding=1), nn.BatchNorm3d(1), nn.ReLU())
        else:
            raise ValueError(f'unknown head {head}')
        if decoder == 'per_montage':
            self.extra_heads = nn.ModuleList(copy.deepcopy(self.head) for _ in range(in_channels_vector - 1))
            for h in self.extra_heads:  # independent init, like the decoders
                for mod in h.modules():
                    if hasattr(mod, 'reset_parameters'):
                        mod.reset_parameters()

        blocks_args_str = [
            "r1_k3_s11_e1_i32_o16_se0.25",
            "r2_k3_s22_e6_i16_o24_se0.25",
            "r2_k5_s22_e6_i24_o40_se0.25",
            "r3_k3_s22_e6_i40_o80_se0.25",
            "r3_k5_s11_e6_i80_o112_se0.25",
            "r4_k5_s22_e6_i112_o192_se0.25",
            "r4_k5_s22_e6_i192_o320_se0.25",
        ]
        norm = {'batch': ('batch', {'eps': 1e-3, 'momentum': 0.01}),   # MONAI default (original)
                'instance': ('instance', {'affine': True}),
                'group': ('group', {'num_groups': 8})}[montage_norm]
        self.montage = EfficientNet(blocks_args_str, num_classes=2, image_size=x, spatial_dims=3, in_channels=1,
                                    norm=norm)

    def _head(self, head, backbone_output, x_vector):
        # x_vector: B x 2 x 1 -> B x 2 x 1 x 1 x 1, broadcast over space (expand: no memory copy).
        # A batch-1 vector is also broadcast over the batch (sliding-window inference with sw_batch_size > 1).
        b = backbone_output.shape[0]
        x_vector = x_vector.to(backbone_output.dtype)[..., None, None].expand(b, -1, *backbone_output.shape[2:])
        return head(torch.cat([backbone_output, x_vector], dim=1))

    def predict(self, x_img, x_vector):
        """E-field map only (no montage classifier) - used for sliding-window inference."""
        b = x_img.shape[0]
        if x_vector.shape[0] == 1 and b > 1:  # sliding window: one montage for all windows of a volume
            x_vector = x_vector.expand(b, -1, -1)
        m = x_vector[:, :, 0].argmax(dim=1)
        if self.montage_cond == 'head' and self.decoder == 'shared':
            out = self._head(self.head, self.backbone(x_img), x_vector)  # original path, unchanged
        else:
            feats = swin_encode(self.backbone, x_img)
            film = self.film if self.montage_cond == 'film' else None
            v = x_vector[:, :, 0]
            if self.decoder == 'shared':
                out = self._head(self.head, swin_decode(self.backbone, feats, film, v), x_vector)
            else:
                out = None
                for mi in m.unique().tolist():  # route each sample through its montage's decoder and head
                    idx = (m == mi).nonzero(as_tuple=True)[0]
                    dec = self.backbone if mi == 0 else self.extra_decoders[mi - 1]
                    head = self.head if mi == 0 else self.extra_heads[mi - 1]
                    sub = swin_decode(dec, tuple(f[idx] for f in feats), film, v[idx])
                    o = self._head(head, sub, x_vector[idx])
                    if out is None:
                        out = o.new_zeros((b, *o.shape[1:]))
                    out[idx] = o
        if self.montage_scale_param == 'exp':
            out = out * torch.exp(self.montage_log_scale).to(out.dtype)[m].view(-1, 1, 1, 1, 1)
        return out

    def forward(self, x_img, x_vector):
        output = self.predict(x_img, x_vector)
        output_class = self.montage(output)
        return output, output_class

##########################################################################################################################

# Other


def mscr_loss(output, label, device=None, eps=1e-6):
    """MSCR: masked MSE over voxels where the label carries current (label > eps).

    Same result as the version recovered from an earlier session ((output*mask - label*mask)^2 summed / mask count).
    Background voxels are ignored, so false positives outside the head are not penalised.
    Returns 0 if the mask is empty. `device` is kept for the original call signature.
    """
    mask = label > eps
    n = mask.sum()
    if n == 0:
        return torch.zeros((), device=output.device)
    return ((output - label)[mask] ** 2).sum() / n


def _bin_index(pred, num_bins):
    """Equal-width bins over [min, max] of the predictions; the max voxel goes in the top bin."""
    lo, hi = pred.min(), pred.max()
    edges = torch.linspace(0, 1, num_bins + 1, device=pred.device) * (hi - lo) + lo
    return torch.bucketize(pred, edges[1:-1], right=True)


def reg_ece_eq2(predictions, targets, num_bins=10):
    """Paper Eq. 2: sum_i |B_i|/N * |a_i - c_i|, with a_i - c_i = mean(pred) - mean(target) in bin i.

    Bins are equal-width over the predicted range of each volume (M=10). Count-weighted, so it is on the scale
    of MAE (<= MAE) and measures per-bin bias (calibration). Equivalent form: sum_i |sum_{v in B_i}(p - t)| / N.
    Differentiable (bin membership is treated as constant). Computed per volume and averaged over the batch.
    """
    out = []
    for p, t in zip(predictions.float(), targets.float()):
        p, t = p.flatten(), t.flatten()
        with torch.no_grad():
            idx = _bin_index(p, num_bins)
        resid = torch.zeros(num_bins, device=p.device, dtype=p.dtype).scatter_add(0, idx, p - t)
        out.append(resid.abs().sum() / p.numel())
    return torch.stack(out).mean()


@torch.no_grad()
def reg_ece_legacy(predictions, targets, num_bins=10, device=None):
    """Exact torch port of the ORIGINAL numpy reg_ece (commit b689107), per volume, averaged over the batch.

    Mean |pred - target| per equal-width prediction bin (bin i: edge_i <= p < edge_i+1, so the max voxel is in no
    bin); empty bins count as 0; np.average with equal bin-width weights over the first M-1 bins = plain mean of
    those 9 bins. No gradient (the original returned a numpy-derived constant), so as a loss term it only shifts the
    loss value and does not change training. `device` kept for the original signature.
    """
    out = []
    for p, t in zip(predictions.float(), targets.float()):
        p, t = p.flatten(), t.flatten()
        err = (p - t).abs()
        edges = torch.linspace(0, 1, num_bins + 1, device=p.device, dtype=torch.float64) * (p.max() - p.min()) + p.min()
        edges = edges.to(p.dtype)
        mean_err = torch.zeros(num_bins, device=p.device)
        for i in range(num_bins):
            sel = (p >= edges[i]) & (p < edges[i + 1])
            if sel.any():
                mean_err[i] = err[sel].mean()
        out.append(mean_err[:num_bins - 1].mean())
    return torch.stack(out).mean()


def reg_ece_unweighted(predictions, targets, num_bins=10, device=None):
    """The version used for the first 256^3 run (NOTES 7-9): mean |pred - target| per bin, unweighted mean over
    non-empty bins, top bin included, differentiable. Kept only as a reported metric for comparison with 7b."""
    pred = predictions.float().flatten()
    err = (pred - targets.float().flatten()).abs()
    with torch.no_grad():
        idx = _bin_index(pred, num_bins)
        counts = torch.bincount(idx, minlength=num_bins)
    sums = torch.zeros(num_bins, device=pred.device, dtype=err.dtype).scatter_add(0, idx, err)
    nonempty = counts > 0
    return (sums[nonempty] / counts[nonempty]).mean()


ECE_FUNCS = {'eq2': reg_ece_eq2, 'legacy': reg_ece_legacy, 'unweighted': reg_ece_unweighted}
reg_ece = reg_ece_unweighted  # backward-compatible name used by older scripts in logs/


def cohort(shape):
    """'Old' = 256^3 in-house scans, 'Young' = 260x311x260 HCP scans (identified by axis-1 size, as in test.py)."""
    return 'Old' if int(shape[1]) == 256 else 'Young'


# Bins of the true |J| (label) used for the error-by-magnitude diagnostics in test.py. Bin 0 = background.
LABEL_BIN_EDGES = (0.0, 1e-6, 0.05, 0.1, 0.2, 0.4, 0.8, 3.0)


@torch.no_grad()
def error_diagnostics(output, label, eps=1e-6):
    """Extra per-volume diagnostics written to the test CSVs (not part of the paper metrics).

    Returns (scalars, bins):
      scalars: brain-masked MAE (label > eps), p99 of label/prediction inside the mask and their relative error
               (robust peak |J|, the quantity tDCS dosing papers report), and the share of the total absolute error
               that sits in the top 1% of label voxels (hot spots), and scale_ratio = sum(pred)/sum(label) inside the
               mask (global amplitude: > 1 over-predicts; a per-montage difference = montage amplitude conflict).
      bins:    per true-|J| bin (LABEL_BIN_EDGES): voxel count, MAE and mean bias (pred - label).
    """
    p, t = output.float().flatten(), label.float().flatten()
    err = p - t
    mask = t > eps
    s = {'MAE_mask': float('nan'), 'p99_label': float('nan'), 'p99_pred': float('nan'),
         'p99_relerr': float('nan'), 'hotspot_err_share': float('nan'), 'scale_ratio': float('nan')}
    n = int(mask.sum())
    if n > 0:
        k = max(1, int(round(0.99 * n)))
        tm, pm = t[mask], p[mask]
        p99_t = tm.kthvalue(k).values.item()
        p99_p = pm.kthvalue(k).values.item()
        hot = mask & (t >= p99_t)
        s.update(MAE_mask=err[mask].abs().mean().item(), p99_label=p99_t, p99_pred=p99_p,
                 p99_relerr=(p99_p - p99_t) / p99_t if p99_t > 0 else float('nan'),
                 hotspot_err_share=(err[hot].abs().sum() / err.abs().sum().clamp(min=1e-12)).item(),
                 scale_ratio=(pm.sum() / tm.sum()).item())
    edges = torch.tensor(LABEL_BIN_EDGES, device=t.device)
    idx = torch.bucketize(t.clamp(max=LABEL_BIN_EDGES[-1]), edges[1:-1], right=True)
    nb = len(LABEL_BIN_EDGES) - 1
    cnt = torch.bincount(idx, minlength=nb).float()
    abs_sum = torch.zeros(nb, device=t.device).scatter_add(0, idx, err.abs())
    bias_sum = torch.zeros(nb, device=t.device).scatter_add(0, idx, err)
    bins = [{'bin': i, 'lo': LABEL_BIN_EDGES[i], 'hi': LABEL_BIN_EDGES[i + 1], 'count': int(cnt[i]),
             'MAE': (abs_sum[i] / cnt[i]).item() if cnt[i] > 0 else float('nan'),
             'bias': (bias_sum[i] / cnt[i]).item() if cnt[i] > 0 else float('nan')} for i in range(nb)]
    return s, bins


def load_config(path):
    """Flag defaults from a .yaml/.yml (needs pyyaml) or .json file: a flat mapping {flag_name: value}."""
    with open(path) as f:
        if path.endswith(('.yaml', '.yml')):
            import yaml  # optional dependency, only needed for YAML configs
            cfg = yaml.safe_load(f) or {}
        else:
            cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f'{path}: expected a mapping of flag names to values')
    return cfg


def parse_args_with_config(parser, argv=None):
    """Add -config to `parser`, use the file's values as defaults, and let explicit flags override them.

    Priority: command line > config file > argparse defaults. Unknown keys and invalid choices are errors."""
    parser.add_argument('-config', type=str, default=None,
                        help='YAML/JSON file of flag defaults (keys = flag names without "-"); explicit flags win')
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        cfg = load_config(pre.config)
        actions = {a.dest: a for a in parser._actions}
        unknown = sorted(set(cfg) - set(actions))
        if unknown:
            parser.error(f'{pre.config}: unknown keys {unknown}')
        for k, v in cfg.items():
            a = actions[k]
            if a.choices is not None and v not in a.choices:
                parser.error(f'{pre.config}: {k}={v!r} not in {list(a.choices)}')
            if a.type is not None and v is not None and not isinstance(v, bool):
                cfg[k] = a.type(v)
        parser.set_defaults(**cfg)
    return parser.parse_args(argv)


def vector_class(vector, device='cpu'):
    """[[1],[0]] -> 0 (F3F4), [[0],[1]] -> 1 (C3Fp2)."""
    return vector[:, :, 0].argmax(dim=1).to(device)
