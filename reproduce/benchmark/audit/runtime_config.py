"""Runtime allocation; historical defaults retained unless explicitly configured."""
import os
THREADS=int(os.environ.get('LCOT_THREADS','3'))
MEMORY=int(os.environ.get('LCOT_MEMORY_BYTES','20000000000'))
SOFT_GB=float(os.environ.get('LCOT_SOFT_GB',str(MEMORY/1e9*.8)))
DOTMARK=os.environ.get('LCOT_DOTMARK','DOTmark')
