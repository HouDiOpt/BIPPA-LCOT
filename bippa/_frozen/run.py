"""BPPA-BI, one entry point for all problem classes.

Usage: python run.py INPUT_DIR {cpu,gpu} OUT [--tol T] [--cap S] [--grid2d]
Product-capacity problems use run_cap.py. The unbounded grid route with Manhattan cost
and one scalar side row uses c2f.py. Other unbounded problems use lcot2d.py. The package directory is passed as
the Phase-I package of every driver. --grid2d (BIPPA-2D) uses the grid route of lcot2d.py for plain OT with the squared
Euclidean cost on two equal L x L grids; it is passed to lcot2d.py only."""
import json, runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
inp, dev, out = sys.argv[1:4]; rest = sys.argv[4:]
grid2d = '--grid2d' in rest; rest = [r for r in rest if r != '--grid2d']
sys.path.insert(0, str(HERE)); import bootstrap                   # package paths (as in the drivers)
pb = bootstrap.load(Path(inp)); bounded = bool(pb.cap_product)
grid = (not bounded and pb.cost.kind == 'l1' and len(pb.rows) == 1 and pb.rows[0].kind == 'cost'); del pb
drv = 'run_cap.py' if bounded else 'c2f.py' if grid else 'lcot2d.py'
sys.argv = [str(HERE / drv), str(HERE), inp, dev, out] + rest + (['--grid2d'] if grid2d and drv == 'lcot2d.py' else [])
runpy.run_path(str(HERE / drv), run_name='__main__')
