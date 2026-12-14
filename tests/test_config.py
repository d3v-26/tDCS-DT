import json

import pytest

import train


def test_config_sets_defaults_cli_wins(tmp_path):
    cfg = tmp_path / 'c.json'
    cfg.write_text(json.dumps({'ece': 'eq2', 'lr': 3e-4, 'x': 96}))
    a = train.get_args(['-config', str(cfg)])
    assert (a.ece, a.lr, a.x) == ('eq2', 3e-4, 96)
    b = train.get_args(['-config', str(cfg), '-lr', '1e-5'])
    assert b.lr == 1e-5 and b.ece == 'eq2'


def test_yaml_baseline_config_matches_run_a():
    a = train.get_args(['-config', 'configs/p128_ece_legacy.yaml'])
    d = train.get_args(['-amp', 'none'])  # run A = defaults + -amp none (slurm/train128.sbatch)
    diff = {k for k in vars(a) if getattr(a, k) != getattr(d, k)} - {'config'}
    assert diff == set()


def test_config_rejects_unknown_and_bad_choice(tmp_path):
    for bad in ({'nope': 1}, {'ece': 'wrong'}):
        cfg = tmp_path / 'bad.json'
        cfg.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            train.get_args(['-config', str(cfg)])
