"""Phase I solver settings."""
from unified_rule import setting


def _base_settings(method,gpu):
    return dict(setting(method,fix_v2=True,K_max=10),balance_every_evaluation=True,cpu_fast_root=not gpu)


def settings(method,gpu,level=5,m3_rule='gentle5'):
    cfg=dict(_base_settings(method,gpu),port_level=level,check_policy='port1',fused_kkt=True)
    if level>=6:
        if method=='M1':cfg.update(gamma=1.2,beta_min=.003,beta_max=.3,beta0=.1,relaxation=1.5,balance_period=5)
        elif method=='M3':
            assert m3_rule in ('gentle5','doubling1')
            cfg.update(gamma=1.2 if m3_rule=='gentle5' else 2.,balance_period=5 if m3_rule=='gentle5' else 1,
                       check_every=5 if m3_rule=='gentle5' else 1,m3_rule=m3_rule)

    return cfg
