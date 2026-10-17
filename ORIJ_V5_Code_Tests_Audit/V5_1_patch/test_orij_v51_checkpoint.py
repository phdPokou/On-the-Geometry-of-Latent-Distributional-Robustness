"""Checkpoint transaction and migration tests, no simulations required."""
import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
import orij_section5_v5_auditable as v5


def test_atomic_write_retains_old_version_on_writer_error(tmp_path):
    target=tmp_path/'raw_radius_checkpoint.csv'
    target.write_text('VALID_OLD_CONTENT',encoding='utf8')
    def fails(fp):
        fp.write('not committed')
        raise RuntimeError('simulated interruption before replace')
    with pytest.raises(RuntimeError):
        v5._atomic_write(target,fails)
    assert target.read_text(encoding='utf8')=='VALID_OLD_CONTENT'


def test_atomic_completed_block_roundtrip(tmp_path):
    cfg={'version':v5.VERSION,'seed_count':1}
    args=SimpleNamespace(assets=2,M_grid=(8,16),seeds=1)
    eps=[0.,.1]
    block={k:[] for k in ('q1','saa','benchmarks','radius','allocations','ablation','certificates','calibration','benchmark_weights')}
    seed,dgp=101,'gaussian'
    for e in eps:
        block['radius'].append(dict(seed=seed,dgp=dgp,epsilon=e))
        block['certificates'].append(dict(seed=seed,dgp=dgp,epsilon=e))
        block['allocations'].extend(dict(seed=seed,dgp=dgp,epsilon=e,asset=a) for a in (0,1))
    for m in ('equal_weight','minimum_variance','empirical_cvar_lp','latent_kl_discrete'):
        block['benchmarks'].append(dict(seed=seed,dgp=dgp,method=m))
        block['benchmark_weights'].extend(dict(seed=seed,dgp=dgp,method=m,asset=a) for a in (0,1))
    block['calibration']=[dict(seed=seed,dgp=dgp,selected_epsilon=0.)]
    assert v5._block_complete(block,args,seed,dgp,eps)
    v5._save_block(tmp_path,seed,dgp,block,cfg)
    outcome,done=v5._load_blocks(tmp_path,cfg,args,[seed],[dgp],eps,list(block))
    assert done=={(seed,dgp)}
    assert len(outcome['radius'])==2
    assert len(outcome['benchmark_weights'])==8


def test_legacy_csv_salvage_drops_incomplete_block(tmp_path):
    cfg={'version':v5.VERSION,'seed_count':2}
    args=SimpleNamespace(assets=2,M_grid=(8,16),seeds=2)
    eps=[0.,.1]
    template={k:[] for k in ('q1','saa','benchmarks','radius','allocations','ablation','certificates','calibration','benchmark_weights')}
    # Complete first block, and partial benchmark entries for the second one.
    seed,dgp=101,'gaussian'
    for e in eps:
        template['radius'].append(dict(seed=seed,dgp=dgp,epsilon=e))
        template['certificates'].append(dict(seed=seed,dgp=dgp,epsilon=e))
        template['allocations'].extend(dict(seed=seed,dgp=dgp,epsilon=e,asset=a) for a in (0,1))
    for m in ('equal_weight','minimum_variance','empirical_cvar_lp','latent_kl_discrete'):
        template['benchmarks'].append(dict(seed=seed,dgp=dgp,method=m))
        template['benchmark_weights'].extend(dict(seed=seed,dgp=dgp,method=m,asset=a) for a in (0,1))
    template['calibration'].append(dict(seed=seed,dgp=dgp,selected_epsilon=0.))
    for m in ('equal_weight','minimum_variance','empirical_cvar_lp','latent_kl_discrete'):
        template['benchmarks'].append(dict(seed=202,dgp=dgp,method=m))
    (tmp_path/'csv').mkdir()
    for name,rows in template.items():
        if rows:pd.DataFrame(rows).to_csv(tmp_path/'csv'/f'raw_{name}_checkpoint.csv',index=False)
    restored,done=v5._load_blocks(tmp_path,cfg,args,[101,202],[dgp],eps,list(template))
    assert done=={(101,dgp)}
    assert len(restored['benchmarks'])==4  # prevents duplicates at rerun
    assert len(restored['radius'])==2
