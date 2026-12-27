"""Input and output locations and run settings, all taken from environment variables.

DATA_DIR  folder with soil_data.csv, texture.csv, area.gpkg and soil_groups.gpkg (default: the synthetic example)
OUT_DIR   folder for all results (default: outputs)
ANAM_F    recovery factor f applied to the 1998 data before the anamorphosis (default: 1.0)
TAG       scenario label used in file names (default: f100)
NITER     number of MCMC iterations, of which the first BURN are discarded
NSIM      number of conditional realisations
INCLUDE_SUBSET=1  keep the 2017 samples flagged subset = 1, with their own level (sensitivity analysis)
DROP_LOW=1        drop samples with SOC <= 1 g/kg (sensitivity analysis)
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('DATA_DIR', os.path.join(ROOT, 'data', 'synthetic'))
OUT = os.environ.get('OUT_DIR', os.path.join(ROOT, 'outputs'))
os.makedirs(OUT, exist_ok=True)
F = float(os.environ.get('ANAM_F', '1.0'))
TAG = os.environ.get('TAG', 'f100')
NITER = int(os.environ.get('NITER', '260000'))
BURN = int(os.environ.get('BURN', '10000'))
NSIM = int(os.environ.get('NSIM', '1000'))
INCLUDE_SUBSET = os.environ.get('INCLUDE_SUBSET') == '1'
DROP_LOW = os.environ.get('DROP_LOW') == '1'


def data(name): return os.path.join(DATA, name)
def out(name): return os.path.join(OUT, name)
