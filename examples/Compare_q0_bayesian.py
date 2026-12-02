# -*- coding: utf-8 -*-

# =============================================================================
# Comparison of two ways of getting q0 for every member of a "bayesianised" hessian nPDF set
#   (1) q0_k       : direct fit of q0 on each replica k of the bayesianised set  ("true" vector, no assumption)
#   (2) q0_tilde_k : built like the bayesianised PDFs, from the fits on the 2*Neig eigen-directions of the
#                    ORIGINAL hessian set (same R_ik matrix):
#          linear : q0_tilde_k = q0_0 + sum_i R_ik (q0_{S_i^+} - q0_{S_i^-})/2
#          full   : same as to_bayesianize (d_k): + quadratic term (q0_{S+}+q0_{S-}-2 q0_0)/2 * R_ik^2,
#                   then recentred (the mean over replicas of the shift is subtracted)
# If q0_tilde_k vs q0_k is linear (slope 1, small scatter), one only needs 2*Neig+1 fits instead of Nrep+1.
# The same R_ik is used for W and Be, so that PDFs with the same index stay correlated.
# Based on Fit_q0_E866.py (same model/fit), reweighting.py (to_bayesianize).
# =============================================================================

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'plots'))

import matplotlib.pyplot as plt
import numpy as np
import lhapdf as lha
from scipy.optimize import minimize_scalar
from scipy.stats import linregress
from src import Jpsi as jpsi
from src import Collision, Var_choice
from src import reweighting as rw

### Kinematics: E866 / NuSea, 800 GeV proton beam ###
m_p = 0.938 # GeV
p_beam = 800 # GeV
s = 2*m_p*p_beam+2*m_p**2
rs = np.sqrt(s)
p_T = 1 # GeV

### PDF sets ###
proton_name = "CT14nlo"
nuclear_names = {'W': "EPPS16nlo_CT14nlo_W184", 'Be': "EPPS16nlo_CT14nlo_Be9"}
set_label = "EPPS16"
Neig = 20 # number of nuclear eigen-directions (members 1..2*Neig = S_1^+, S_1^-, S_2^+, ...)
Nrep = 100 # number of replicas of the bayesianised set
seed = 12345 # seed of R_ik (R_ik is saved, so that W, Be and later runs all share the same matrix)
R_sigma = 1. # R_ik ~ N(0, R_sigma^2); to_bayesianize default is 1
isospin = False # EPPS16 LHAPDF grids are ALREADY averaged per nucleon (checked: int u_V = 1.402, int d_V = 1.598 for W) -> keep False, True would double count
scale = 1. # the "1" hard-coded in d_k (replace by the same factor if you change it in reweighting.py)

atom_heavy, atom_light = 'W', 'Be'
Atom = jpsi.Atom
Z_h, A_h = Atom[atom_heavy]['Z'], Atom[atom_heavy]['A']
Z_l, A_l = Atom[atom_light]['Z'], Atom[atom_light]['A']

### Fit settings (same as Fit_q0_E866.py) ###
col_type = 'pA'
Obs = 'R' # or "alpha"
is_pp = Collision(col_type)
is_y = Var_choice('xF')
if is_y:
    print("Caution ! This script is for x_F, not y")
mu = 2
mu_f = mu
q0_scan = np.geomspace(0.01, 0.3, 10)
N_tab = 100
use_norm_in_chi2 = True
f_size = 15
a = 5
xF_fit_min, xF_fit_max = 0.2, 0.8

fit_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'fit_dir'))
os.makedirs(fit_dir, exist_ok=True)
data_file = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data', 'E866_Jpsi_alpha_xF.csv'))
data_R_file = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data', 'e866_pw_pbe.dat'))

### Data ###
if Obs == "alpha":
    def load_E866(path):
        if not os.path.exists(path):
            raise FileNotFoundError("Data file not found: "+path)
        d = np.loadtxt(path, comments='#', ndmin=2)
        err = np.sqrt(d[:, 2]**2 + (d[:, 3]**2 if d.shape[1] > 3 else 0.))
        return d[:, 0], d[:, 1], err
    xF_all, data_all, err_all = load_E866(data_file)
    mask = (xF_all >= xF_fit_min) & (xF_all <= xF_fit_max)
    xF_data, data, err_data = xF_all[mask], data_all[mask], err_all[mask]
elif Obs == "R":
    xF_all, data_all, err_all, norm_all = np.loadtxt(data_R_file, skiprows=1, unpack=True)
    mask = (xF_all >= xF_fit_min) & (xF_all <= xF_fit_max)
    xF_data, data, err_data, norm = xF_all[mask], data_all[mask], err_all[mask], norm_all[mask]
    if use_norm_in_chi2:
        err_data = np.hypot(err_data, norm*data)
else:
    raise ValueError("Obs has to be equal to 'alpha' or 'R'")
N_data = len(xF_data)
dof = N_data - 1
xF_tab_min = xF_data.min() - 0.03

### R_ik: one matrix, shared by W and Be, saved on disk ###
original = True # define the way of computing the d_k in to_bayesianize (True = linear, False = linear+quadratic)
stem = "EPPS16nlo_CT14nlo"
R_file = os.path.join(fit_dir, f"R_ik_{stem}_Neig{Neig}_Nrep{Nrep}_seed{seed}_sig{R_sigma}.npy")
if original:
    bay_names = {n: "original_bayesianised_"+nuclear_names[n]+'_'+str(Nrep) for n in nuclear_names}
else:
    bay_names = {n: "bayesianised_"+nuclear_names[n]+'_'+str(Nrep) for n in nuclear_names}
bay_exist = [os.path.exists(os.path.join(rw.lha_new_pdf_path, bay_names[n])) for n in nuclear_names]
if os.path.exists(R_file):
    R_ik = np.load(R_file)
    print("R_ik loaded from", os.path.basename(R_file))
elif any(bay_exist):
    # to_bayesianize reloads an existing set without knowing which R_ik built it -> would silently mismatch
    raise RuntimeError("A bayesianised set already exists but its R_ik file is missing ("+R_file+"). "
                       "Delete the set(s) in myPDFs or restore the R_ik file.")
else:
    R_ik = np.random.default_rng(seed).normal(0, R_sigma, size=(Neig, Nrep))
    np.save(R_file, R_ik)
    print("R_ik generated and saved in", os.path.basename(R_file))

### Sets: original hessian and bayesianised (W and Be) ###
p_set = lha.getPDFSet(proton_name); p_list = p_set.mkPDFs()

def load_orig(name):
    st = lha.getPDFSet(name)
    return st, st.mkPDFs()

h_set_o, h_list_o = load_orig(nuclear_names[atom_heavy])
l_set_o, l_list_o = load_orig(nuclear_names[atom_light])
h_set_b, h_list_b, _ = rw.to_bayesianize(nuclear_names[atom_heavy], Neig, Nrep, R_ik=R_ik,original=original)
l_set_b, l_list_b, _ = rw.to_bayesianize(nuclear_names[atom_light], Neig, Nrep, R_ik=R_ik,original=original)

Sigma = {
    'orig': (jpsi.SigmaJpsi(p_set, p_list, h_set_o, h_list_o, s, Z_h, A_h, isospin=isospin),
             jpsi.SigmaJpsi(p_set, p_list, l_set_o, l_list_o, s, Z_l, A_l, isospin=isospin)),
    'bay':  (jpsi.SigmaJpsi(p_set, p_list, h_set_b, h_list_b, s, Z_h, A_h, isospin=isospin),
             jpsi.SigmaJpsi(p_set, p_list, l_set_b, l_list_b, s, Z_l, A_l, isospin=isospin)),
}

### Model (same as Fit_q0_E866.py, but with the sigma objects as arguments) ###
def build_member(Sh, Sl, mem):
    kw = dict(mu_factor=mu, mu_f_factor=mu_f, is_pp=is_pp, xF_min=xF_tab_min, n_pts=N_tab)
    return [Sh.sigma_xF_interp(p_T, mem, **kw), Sl.sigma_xF_interp(p_T, mem, **kw)]

def theory(Sh, Sl, model, xF_list, q0):
    sig_h, sig_l = model
    out = []
    for x in xF_list:
        if Obs == 'alpha':
            if q0 > 0:
                sh = Sh.FCEL_integration_xF(x, p_T, sig_h, q0=q0)[0]
                sl = Sl.FCEL_integration_xF(x, p_T, sig_l, q0=q0)[0]
            else:
                sh, sl = sig_h(x), sig_l(x)
            out.append(jpsi.alpha_from_R(sh, sl, A_h, A_l) if (sh > 0 and sl > 0) else np.nan)
        else:
            if q0 > 0:
                sh = Sh.FCEL_integration_xF(x, p_T, sig_h, q0=q0, B=A_l)[0]
                sl = sig_l(x)
            else:
                sh, sl = sig_h(x), sig_l(x)
            out.append(sh/sl if (sh > 0 and sl > 0) else np.nan)
    return np.array(out)

def chi2(Sh, Sl, model, q0):
    th = theory(Sh, Sl, model, xF_data, q0)
    if not np.all(np.isfinite(th)):
        return 1e12
    return float(np.sum(((th-data)/err_data)**2))

def fit_q0(Sh, Sl, model):
    """returns q0, dq0 (parabolic, Delta chi2 = 1), chi2_min, ok (False if the minimum sits on the scan edge)"""
    c = np.array([chi2(Sh, Sl, model, q) for q in q0_scan])
    i = int(np.argmin(c))
    lo, hi = q0_scan[max(i-1, 0)], q0_scan[min(i+1, len(q0_scan)-1)]
    res = minimize_scalar(lambda q: chi2(Sh, Sl, model, q), bounds=(lo, hi), method='bounded', options={'xatol': 1e-4})
    q_best, c_best = (res.x, res.fun) if res.fun < c[i] else (q0_scan[i], c[i])
    ok = not (q_best <= q0_scan[0]*1.01 or q_best >= q0_scan[-1]*0.99)
    h = 0.05*q_best
    curv = (chi2(Sh, Sl, model, q_best+h)-2*c_best+chi2(Sh, Sl, model, q_best-h))/h**2
    dq = np.sqrt(2./curv) if curv > 0 else np.nan
    return q_best, dq, c_best, ok

def fit_set(key, mems):
    """fit q0 for each member of the set `key` ('orig' or 'bay'); cached on disk"""
    Sh, Sl = Sigma[key]
    set_type = ("lin_" if original else "linquad_") if key == 'bay' else ""
    tag = f"{set_label}_{Obs}_q0fit_{key}_" + set_type + ("iso_" if isospin else "") + (f"Neig{Neig}" if key == 'orig' else f"Nrep{Nrep}") \
        + f"_pT{p_T}_mu{mu}_xF{xF_fit_min}-{xF_fit_max}.txt"
    f = os.path.join(fit_dir, tag)
    if os.path.exists(f):
        print(f"'{tag}' already exists. It is loaded.")
        return np.loadtxt(f, ndmin=2)
    res = []
    for mem in mems:
        print(f"[{key}] member {mem}/{mems[-1]}")
        q0, dq0, c, ok = fit_q0(Sh, Sl, build_member(Sh, Sl, mem))
        if not ok:
            print("   WARNING: minimum at the edge of the scan range, enlarge q0_scan")
        print(f"   q0 = {q0:.4f} +/- {dq0:.4f} GeV^2/fm | chi2/dof = {c/dof:.3f}")
        res.append([mem, q0, dq0, c, c/dof, float(ok)])
    res = np.array(res)
    np.savetxt(f, res, header=" member q0[GeV2/fm] dq0 chi2 chi2_red ok (dof=%d)" % dof)
    return res

### Fits ###
res_o = fit_set('orig', list(range(0, 2*Neig+1)))   # central + S_i^+/S_i^- of the original hessian set
res_b = fit_set('bay', list(range(0, Nrep+1)))      # central + replicas of the bayesianised set
q_o = res_o[:, 1]
q_true = res_b[1:, 1] # replicas 1..Nrep
ok_b = res_b[1:, 5] > 0.5
print(f"\nCentral member: q0(original) = {q_o[0]:.4f} | q0(bayesianised member 0) = {res_b[0, 1]:.4f} (should be equal)")

### q0_tilde: same construction as d_k in reweighting.py ###
def q0_tilde(q_orig, R, mode='full'):
    q0 = q_orig[0]
    qp = q_orig[1:2*Neig+1:2]   # S_i^+ : members 1, 3, ..., 2*Neig-1
    qm = q_orig[2:2*Neig+1:2]   # S_i^- : members 2, 4, ..., 2*Neig
    d_lin = (scale*(qp-qm)/2) @ R                  # sum_i R_ik (q_{S+}-q_{S-})/2
    if mode == 'linear':
        return q0 + d_lin
    d_full = d_lin + (scale**2*(qp+qm-2*q0)/2) @ R**2
    return q0 + d_full - d_full.mean()             # Delta: recentring over the replicas, as in to_bayesianize

q_tilde = {m: q0_tilde(q_o, R_ik, m) for m in ('linear', 'full')}
if not np.all(res_o[:, 5] > 0.5):
    print("WARNING: some eigen-direction fits hit the scan edge (see the orig fit file): q0_tilde is unreliable")
print(f"{int((~ok_b).sum())} replica(s) excluded (direct fit at the scan edge)")

### Statistics ###
sig_hess = np.sqrt(np.sum(((q_o[1:2*Neig+1:2]-q_o[2:2*Neig+1:2])/2)**2)) # symmetric hessian error
print(f"\nsigma(q0) hessian (symmetric, eigen-directions) = {sig_hess:.4f}")
print(f"std of the direct replica fits                  = {q_true[ok_b].std():.4f}")
stats = {}
for m in ('linear', 'full'):
    x, y = q_true[ok_b], q_tilde[m][ok_b]
    lr = linregress(x, y)
    rms = np.sqrt(np.mean((y-x)**2))
    stats[m] = (lr.slope, lr.intercept, lr.rvalue, rms)
    print(f"[{m:6s}] slope = {lr.slope:.3f} | intercept = {lr.intercept:+.4f} | r = {lr.rvalue:.4f} | "
          f"rms(tilde-true) = {rms:.4f} = {rms/x.std():.1%} of std(q0) | std(tilde) = {y.std():.4f}")
if original:      
    np.savetxt(os.path.join(fit_dir, f"{set_label}_{Obs}_q0_linear_true_vs_tilde_{'iso_' if isospin else ''}Nrep{Nrep}_seed{seed}.txt"),
            np.column_stack([np.arange(1, Nrep+1), q_true, q_tilde['linear'], q_tilde['full'], ok_b]),
            header=" linear replica q0_true q0_tilde_linear q0_tilde_full ok")
else:
    np.savetxt(os.path.join(fit_dir, f"{set_label}_{Obs}_q0_linear_and_quadratic_true_vs_tilde_{'iso_' if isospin else ''}Nrep{Nrep}_seed{seed}.txt"),
            np.column_stack([np.arange(1, Nrep+1), q_true, q_tilde['linear'], q_tilde['full'], ok_b]),
            header=" linear+quadratic replica q0_true q0_tilde_linear q0_tilde_full ok")

### Plot: scatter q0_tilde vs q0 + residuals ###
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
fig, ax1 = plt.subplots(1,1,constrained_layout=True)
cols = {'linear': 'blue', 'full': 'red'}
labs = {'linear': ('linear (as in set)' if original else 'linear'), 'full': ('linear + quadractic' if original else 'linear + quadratic (as in set)')}
lim = [min(q_true[ok_b].min(), q_tilde['full'][ok_b].min(), q_tilde['linear'][ok_b].min()),
       max(q_true[ok_b].max(), q_tilde['full'][ok_b].max(), q_tilde['linear'][ok_b].max())]
pad = 0.05*(lim[1]-lim[0]); lim = [lim[0]-pad, lim[1]+pad]
ax1.plot(lim, lim, 'k--', lw=1, label=r'$\tilde q_0 = q_0$')
for m in ('linear', 'full'):
    ax1.plot(q_true[ok_b], q_tilde[m][ok_b], 'o', ms=4, alpha=0.6, color=cols[m],
             label=labs[m]+r' ($r$=%.3f, slope=%.2f)' % (stats[m][2], stats[m][0]))
ax1.set_xlim(lim); ax1.set_ylim(lim); ax1.set_aspect('equal')
ax1.set_xlabel(r'$q_0$ direct fit, bayesianised set [GeV$^2$/fm]', fontsize=f_size-a)
ax1.set_ylabel(r'$\tilde q_0$ from eigen-directions [GeV$^2$/fm]', fontsize=f_size-a)
ax1.legend(frameon=False, fontsize=f_size-a-2, loc='upper left')
ax1.set_title(set_label+r', $N_{\rm rep}$ = %d, $N_{\rm eig}$ = %d' % (Nrep, Neig), fontsize=f_size-a)
# res_n = {m: (q_tilde[m][ok_b]-q_true[ok_b])/q_true[ok_b].std() for m in ('linear', 'full')}
# rmax = max(np.abs(r).max() for r in res_n.values())
# bins = np.linspace(-rmax, rmax, 31)
# for m in ('linear', 'full'):
#     r = res_n[m]
#     ax2.hist(r, bins=bins, histtype='step', lw=1.8, color=cols[m], label=labs[m]+r' (rms = %.2f)' % np.sqrt(np.mean(r**2)))
# ax2.axvline(0, color='grey', alpha=0.4)
# ax2.set_xlabel(r'$(\tilde q_0 - q_0)/\sigma(q_0)$', fontsize=f_size-a)
# ax2.set_ylabel('replicas', fontsize=f_size-a)
# ax2.legend(frameon=False, fontsize=f_size-a-2,loc='upper left')
save_name = os.path.join(plots_dir, set_label+'_linear_q0_true_vs_tilde_'+Obs+'_Nrep'+str(Nrep)+'.pdf') if original else os.path.join(plots_dir, set_label+'_linear_and_quadratic_q0_true_vs_tilde_'+Obs+'_Nrep'+str(Nrep)+'_full.pdf')
plt.savefig(save_name, bbox_inches="tight")
plt.show()