"""Read-only timing hook for the C1 GPU phase split (2026-12-10).
engine_lcot2c accumulates stage times in one module-level dict TIMES over the coarse and the fine level, and
engine.run returns a snapshot dict(TIMES). This hook records that snapshot after every engine.run call, so the
fine-level times are final minus coarse. It changes no argument, result or control flow of the solver."""
import importlib, json, os
_OUT = os.environ.get('LCOT_PHASESPLIT')
if _OUT:
    _SNAP = []
    _im = importlib.import_module

    def _import_module(name, package=None):
        m = _im(name, package)
        if name == 'engine_lcot2c' and not getattr(m, '_phasesplit', False):
            _run = m.run

            def run(*a, **k):
                out = _run(*a, **k)
                try:
                    info = out[1]
                    _SNAP.append(dict(times=dict(info.get('times') or m.TIMES), steps=info.get('steps'), stop=info.get('stop')))
                    with open(_OUT, 'w') as f:
                        json.dump(_SNAP, f)
                except Exception:
                    pass
                return out
            m.run = run
            m._phasesplit = True
        return m
    importlib.import_module = _import_module
