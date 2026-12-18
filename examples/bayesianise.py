# -*- coding: utf-8 -*-

# =============================================================================
# File to crete a bayesianised nPDF set from a Hessian one
# Last modified: 18/12/2026
# =============================================================================

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'plots'))

import numpy as np
import lhapdf as lha
from src import reweighting as rw
lha_pdf_path = '/opt/homebrew/Cellar/lhapdf/6.5.4/share/LHAPDF' # maybe find an 'os-friendly' way here
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data'))

lha_new_pdf_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'myPDFs'))
lha.pathsAppend(lha_new_pdf_path)

fit_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'fit_dir'))
os.makedirs(fit_dir, exist_ok=True)

hessian_set = "nCTEQ15FullNuc_208_82" # nPDF set to use for the fit (Hessian or Monte Carlo)
Neig = 16 # number of eigenvectors of the original hessian set (nCTEQ15WZ)
n_nuc = 32 # number of nuclear (nCTEQ15WZ) error members: the members above are the CT14 ones
set_label = "nCTEQ15" # label for the bayesianised set (to be saved in fit_dir)
Nrep = 1000 # number of replicas for the bayesianised set
seed = 12345 # random seed for the bayesianisation
R_sigma = 1.0 # sigma for the R_ik file (if it exists)

# find the Rik file (if it exists)
R_file = os.path.join(fit_dir, f"R_ik_{set_label}_Neig{Neig}_Nrep{Nrep}_seed{seed}_sig{R_sigma}.npy")
if os.path.exists(R_file):
    R_ik = np.load(R_file)
    print("R_ik loaded from", os.path.basename(R_file))
else:
    R_ik = np.random.default_rng(seed).normal(0, R_sigma, size=(Neig, Nrep))
    np.save(R_file, R_ik)
    print("R_ik generated and saved in", os.path.basename(R_file))

# create the bayesianised set
rw.to_bayesianize(hessian_set, Neig, Nrep, R_ik,quiet=True)