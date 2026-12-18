# -*- coding: utf-8 -*-

# =============================================================================
# Fit of the transport coefficient q0 on the E866 J/psi data (alpha(x_F), p+W / p+Be at 800 GeV)
# For each member of a nPDF set (here EPPS16): best q0 and reduced chi2, and plot of all the fitted curves.
# FCEL at LO in x_F (see Jpsi.SigmaJpsi.FCEL_integration_xF)
# Cross-check: same fit with the Arleo-Peigne parametrization dsigma/dxF ~ (1-x')^n/x' (JHEP03(2013)122, Eq. 3.10), see use_param
# Last modified: 16/11/2026
# =============================================================================

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'plots'))

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import numpy as np
import lhapdf as lha
from scipy.optimize import minimize_scalar
from scipy.special import erfinv
from src import Jpsi as jpsi
from src import Collision, Var_choice, read_info_file
from src import reweighting as rw
lha_pdf_path = '/opt/homebrew/Cellar/lhapdf/6.5.4/share/LHAPDF' # maybe find an 'os-friendly' way here
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data'))

lha_new_pdf_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'myPDFs'))
lha.pathsAppend(lha_new_pdf_path)

fit_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'fit_dir'))
os.makedirs(fit_dir, exist_ok=True)
data_file = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data', 'E866_Jpsi_alpha_xF.csv'))
data_R_file = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data', 'e866_pw_pbe.dat'))

### Kinematics: E866 / NuSea, 800 GeV proton beam ###
m_p = 0.938 # GeV
p_beam= 800 # GeV
s = 2*m_p*p_beam+2*m_p**2
rs = np.sqrt(s) # = 38.8 GeV
p_T = 1 # GeV, mean p_T used for the pT-integrated data (to be adjusted)

### PDF sets ###
# proton_name = "CT14nlo"
# nuclear_names = {'W': "EPPS16nlo_CT14nlo_W184", 'Be': "EPPS16nlo_CT14nlo_Be9"} # heavy / light target (alpha = W/Be)
# Neig = 20 # number of eigenvectors of the original hessian set (EPPS16)
# n_nuc = 40 # number of nuclear (EPPS16) error members: the members above are the CT14 ones
# set_label = "EPPS16"
# bayesian = False # EPPS16 is hessian

# proton_name = "nCTEQ15WZ_1_1"
# nuclear_names = {'W': "nCTEQ15WZ_FullNuc_184_74", 'Be': "nCTEQ15WZ_FullNuc_9_4"} # heavy / light target (alpha = W/Be)
# Neig = 19 # number of eigenvectors of the original hessian set (nCTEQ15WZ)
# n_nuc = 38 # number of nuclear (nCTEQ15WZ) error members: the members above are the CT14 ones
# set_label = "nCTEQ15WZ"
# bayesian = False # nCTEQ15WZ is hessian

proton_name = "nCTEQ15FullNuc_1_1"
nuclear_names = {'W': "nCTEQ15FullNuc_184_74", 'Be': "nCTEQ15FullNuc_9_4"} # heavy / light target (alpha = W/Be)
Neig = 16 # number of eigenvectors of the original hessian set (nCTEQ15WZ)
n_nuc = 32 # number of nuclear (nCTEQ15WZ) error members: the members above are the CT14 ones
set_label = "nCTEQ15"
bayesian = False # nCTEQ15 is hessian

# proton_name = "nNNPDF30_nlo_as_0118_noLHCbD_1000_p"
# nuclear_names = {'W': "nNNPDF30_nlo_as_0118_noLHCbD_1000_A184_Z74", 'Be': "nNNPDF30_nlo_as_0118_noLHCbD_1000_A9_Z4"} # heavy / light target (alpha = W/Be)
# n_nuc = 1000 # number of nuclear (nCTEQ15WZ) error members: the members above are the CT14 ones
# set_label = "nNNPDF30_nlo_noLHCbD_1000"
# bayesian = True # nNNPDF30 is already bayesian, so no need to bayesianise it again

# bayesianised = False # if True, the nPDF sets are bayesianised (R_ik is generated and saved in fit_dir)
bayesianised = True # if True, the nPDF sets are bayesianised (R_ik is generated and saved in fit_dir)

chi_log = False
chi_lim = (0.5, 2.5) # limits for the chi2_red histogram (log scale if chi_log = True), can be None to use the min/max of the members

members = range(0, n_nuc+1)

atom_heavy, atom_light = 'W', 'Be'
Atom = jpsi.Atom
Z_h, A_h = Atom[atom_heavy]['Z'], Atom[atom_heavy]['A']
Z_l, A_l = Atom[atom_light]['Z'], Atom[atom_light]['A']

### R_ik: one matrix, shared by W and Be, saved on disk ###
if bayesianised:
	original = False # define the way of computing the d_k in to_bayesianize (True = linear, False = linear+quadratic)
	Nrep = 1000 # number of replicas to generate (for the bayesianised set)
	seed = 12345 # seed of R_ik (R_ik is saved, so that W, Be and later runs all share the same matrix)
	R_sigma = 1. # R_ik ~ N(0, R_sigma^2); to_bayesianize default is 1
	isospin = False # EPPS16 LHAPDF grids are ALREADY averaged per nucleon (checked: int u_V = 1.402, int d_V = 1.598 for W) -> keep False, True would double count
	scale = 1. # the "1" hard-coded in d_k (replace by the same factor if you change it in reweighting.py)

	stem = set_label 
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

	rw.to_bayesianize(nuclear_names[atom_heavy], Neig, Nrep, R_ik=R_ik,original=original,quiet=True) # quiet = True to avoid loading nPDF twice (so no return in the function)
	rw.to_bayesianize(nuclear_names[atom_light], Neig, Nrep, R_ik=R_ik,original=original,quiet=True)
	nuclear_names = {'W': bay_names[atom_heavy], 'Be': bay_names[atom_light]}
	members = range(0, Nrep)
	set_label = (f"original_bayesianised_{Nrep}_{stem}") if original else (f"bayesianised_{Nrep}_{stem}")

### Fit settings ###
# col_type = 'pp'
col_type = 'pA'
var_type = 'xF'
Obs = 'R' #or "alpha"
is_pp = Collision(col_type)
is_y = Var_choice(var_type)
if is_y:
	print("Caution ! This script is for x_F, not y")
if is_pp:
	print("pp mode: no nPDF effect, FCEL only (proton set "+proton_name+" for both targets)")
	members = [0] # in pp mode `mem` selects a CT14 member (pdf_p(num)), not an EPPS16 one: 1 fit is enough
	set_label = proton_name
mu = 2
mu_f = mu
q0_scan = np.geomspace(0.01, 0.3, 10) # coarse scan (GeV^2/fm), then bounded refinement around the minimum
N_tab = 100 # points of the x_F table of dsigma0/dxF (per member and nucleus)
cl = 68 # confidence level for the hessian uncertainty on q0
### Arleo-Peigne parametrization dsigma/dxF = N (1-x')^n/x' (the normalisation N cancels in R and alpha) ###
use_param = False
n_param = 4.5 # exponent n: default value of Jpsi.sigma_Jpsi, to be replaced by the value fitted on the pp data
use_norm_in_chi2 = True # add the 'norm' column (relative, 3%) in quadrature to the errors of the fit
f_size = 15
alph = 0.3
a = 4

### Data ###
# xF_fit_min, xF_fit_max = -0.2, 0.95
xF_fit_min, xF_fit_max = 0.2, 0.8
if Obs =="alpha":
# alpha version
	def load_E866(path):
		"""columns: x_F, alpha, d_alpha_stat [, d_alpha_syst]; stat and syst added in quadrature"""
		if not os.path.exists(path):
			raise FileNotFoundError("Data file not found: "+path)
		d = np.loadtxt(path, comments='#', ndmin=2)
		if d.size == 0:
			raise ValueError("The data file is empty: fill "+path+" with E866 alpha(x_F) (x_F, alpha, stat, [syst])")
		err = np.sqrt(d[:,2]**2 + (d[:,3]**2 if d.shape[1] > 3 else 0.))
		return d[:,0], d[:,1], err

	xF_all, data_all, err_all = load_E866(data_file)
	mask = (xF_all >= xF_fit_min) & (xF_all <= xF_fit_max)
	xF_data, data, err_data ,norm = xF_all[mask], data_all[mask], err_all[mask], np.zeros(shape=int(mask.sum()))

elif Obs =="R":
	# R = pW/pBe version
	xF_all, data_all, err_all, norm_all = np.loadtxt(data_R_file, skiprows=1, unpack=True)
	mask = (xF_all >= xF_fit_min) & (xF_all <= xF_fit_max)
	xF_data, data, err_data ,norm = xF_all[mask], data_all[mask], err_all[mask], norm_all[mask]
	if use_norm_in_chi2:
		err_data = np.hypot(err_data, norm*data)

N_data = len(xF_data)
dof = N_data - 1 # one free parameter: q0
xF_plot = np.linspace(-0.2, 0.95, 21)
xF_tab_min = min(xF_data.min(), xF_plot.min()) - 0.03

### Hessian tools (same as RpA_Jpsi.py) ###
def ConfLevel_to_sigma(b):
	"b en % (genre 90% => b = 90)"
	return erfinv(b/100.)*(2**0.5)

def hess_error(H, cl=90): # H matrice [x_id][mem], asymmetric, The confLevel is used to convert be at 90% for hessian sets (like EPPS16) 
	factor = ConfLevel_to_sigma(cl)/ConfLevel_to_sigma(90)
	Nx = len(H)
	Neig = (len(H[0])-1)//2
	cen = [H[i][0] for i in range(Nx)]
	Oplus = [[max(cen[i], H[i][2*k-1], H[i][2*k]) for i in range(Nx)] for k in range(1, Neig+1)]
	Ominus = [[min(cen[i], H[i][2*k-1], H[i][2*k]) for i in range(Nx)] for k in range(1, Neig+1)]
	delta_plus = [np.sqrt(sum([(cen[i]-Oplus[k][i])**2 for k in range(Neig)])) for i in range(Nx)]
	delta_minus = [np.sqrt(sum([(cen[i]-Ominus[k][i])**2 for k in range(Neig)])) for i in range(Nx)]
	return [np.array(cen), factor*np.array(delta_plus), factor*np.array(delta_minus)]

def bayesian_error(H, cl=68): # H matrice [x_id][mem], symmetric, The confLevel is used to convert be at 68% for bayesian sets, like thoses bayesianised from EPPS16 or nCTEQ15WZ
	factor = ConfLevel_to_sigma(cl)/ConfLevel_to_sigma(68)
	cen = [np.mean(H[i]) for i in range(len(H))]
	delta = [np.std(H[i], ddof=1) for i in range(len(H))]
	return [np.array(cen), factor*np.array(delta), factor*np.array(delta)]

### Initialisation of the sigma objects ###
for name in list(nuclear_names.values()):
	info = read_info_file(os.path.join(lha_new_pdf_path, name, name+'.info')) if bayesianised else read_info_file(os.path.join(lha_pdf_path, name, name+'.info'))
	print(name, '->', info["ErrorType"])
p_set = lha.getPDFSet(proton_name)
p_list = p_set.mkPDFs()
h_set = lha.getPDFSet(nuclear_names[atom_heavy]); h_list = h_set.mkPDFs()
l_set = lha.getPDFSet(nuclear_names[atom_light]); l_list = l_set.mkPDFs()
Sigma_h = jpsi.SigmaJpsi(p_set, p_list, h_set, h_list, s, Z_h, A_h)
Sigma_l = jpsi.SigmaJpsi(p_set, p_list, l_set, l_list, s, Z_l, A_l)

### Model for one member ###
def build_member(mem):
	"""tables of dsigma0/dxF (nPDF only, proton at its central member) for the heavy and light targets"""
	kw = dict(mu_factor=mu, mu_f_factor=mu_f, is_pp=is_pp, xF_min=xF_tab_min, n_pts=N_tab)
	return [Sigma_h.sigma_xF_interp(p_T, mem, **kw), Sigma_l.sigma_xF_interp(p_T, mem, **kw)]

def alpha_model(model, xF_list, q0):
	"""alpha(x_F) = 1 + ln(R_W/R_Be)/ln(A_W/A_Be); q0 = 0 gives the nPDF-only curve"""
	sig_h, sig_l = model
	out = []
	for x in xF_list:
		if q0 > 0:
			sh = Sigma_h.FCEL_integration_xF(x, p_T, sig_h, q0=q0)[0]
			sl = Sigma_l.FCEL_integration_xF(x, p_T, sig_l, q0=q0)[0]
		else:
			sh, sl = sig_h(x), sig_l(x)
		out.append(jpsi.alpha_from_R(sh, sl, A_h, A_l) if (sh > 0 and sl > 0) else np.nan)
	return np.array(out)

def R_model(model, xF_list, q0):
	"""R(x_F) = R_W/R_Be ; q0 = 0 gives the nPDF-only curve"""
	sig_h, sig_l = model
	out = []
	for x in xF_list:
		if q0 > 0:
			sh = Sigma_h.FCEL_integration_xF(x, p_T, sig_h, q0=q0, B=A_l)[0]
			sl = sig_l(x)
		else:
			sh, sl = sig_h(x), sig_l(x)
		out.append(sh/sl if (sh > 0 and sl > 0) else np.nan)
	return np.array(out)

def chi2(model, q0):
	if Obs == 'alpha':
		th = alpha_model(model, xF_data, q0)
	elif Obs == 'R':
		th = R_model(model,xF_data, q0)
	else:
		raise ValueError("Obs has to be equal to 'alpha' or 'R'")
	if not np.all(np.isfinite(th)):
		return 1e12
	return float(np.sum(((th-data)/err_data)**2))

def fit_q0(model):
	"""returns q0, dq0 (parabolic, Delta chi2 = 1), chi2_min"""
	c = np.array([chi2(model, q) for q in q0_scan])
	i = int(np.argmin(c))
	lo, hi = q0_scan[max(i-1, 0)], q0_scan[min(i+1, len(q0_scan)-1)]
	res = minimize_scalar(lambda q: chi2(model, q), bounds=(lo, hi), method='bounded', options={'xatol': 1e-4})
	q_best, c_best = (res.x, res.fun) if res.fun < c[i] else (q0_scan[i], c[i])
	if i in (0, len(q0_scan)-1):
		print("   WARNING: minimum at the edge of the scan range, enlarge q0_scan")
	h = 0.05*q_best
	curv = (chi2(model, q_best+h)-2*c_best+chi2(model, q_best-h))/h**2
	dq = np.sqrt(2./curv) if curv > 0 else np.nan
	return q_best, dq, c_best

### Loop on the members (results are cached like in RpA_Jpsi.py) ###
f_fit = os.path.join(fit_dir, set_label+'_'+col_type+'_'+Obs+'_q0fit_E866_Jpsi_'+str(rs)[:5]+'GeV_pT'+str(p_T)+'GeV_mu'+str(mu)+'_xF'+str(xF_fit_min)+'-'+str(xF_fit_max)+'.txt')
f_curves = f_fit.replace('_q0fit_', '_q0fit_curves_')
if os.path.exists(f_fit) and os.path.exists(f_curves):
	print(f"The file '{os.path.basename(f_fit)}' already exists. It is loaded.")
	res_fit = np.loadtxt(f_fit, ndmin=2)
	Curves = np.loadtxt(f_curves, ndmin=2)
	curves = Curves[:len(members)]
	noFCEL = Curves[len(members):]
else:
	res_fit, curves, noFCEL = [], [], []
	for mem in members:
		print(f"member {mem}/{members[-1]}")
		model = build_member(mem)
		q0, dq0, c = fit_q0(model)
		print(f"   q0 = {q0:.4f} +/- {dq0:.4f} GeV^2/fm | chi2/dof = {c:.2f}/{dof} = {c/dof:.3f}")
		res_fit.append([mem, q0, dq0, c, c/dof])
		if Obs=='alpha':
			curves.append(alpha_model(model, xF_plot, q0))
			noFCEL.append(alpha_model(model, xF_plot, 0.))
		elif Obs =='R':
			curves.append(R_model(model, xF_plot, q0))
			noFCEL.append(R_model(model, xF_plot, 0.))
			
			print(f"   nPDF only (q0=0): chi2/dof = {chi2(model, 0.)/dof:.3f}")
	res_fit, curves, noFCEL = np.array(res_fit), np.array(curves), np.array(noFCEL)
	np.savetxt(f_fit, res_fit, header=" member q0[GeV2/fm] dq0 chi2 chi2_red (dof=%d)" % dof)
	np.savetxt(f_curves, np.vstack([curves, noFCEL]))
	print(f" '{os.path.basename(f_fit)}' has been created")

### Parametrization (1-x')^n/x': same fit, no member dependence ###
if use_param:
	model_param = [Sigma_h.sigma_xF_param(p_T, n_param), Sigma_l.sigma_xF_param(p_T, n_param)]
	q0_par, dq0_par, c_par= fit_q0(model_param)
	print(f"\nParametrization (1-x')^n/x', n = {n_param}: q0 = {q0_par:.4f} +/- {dq0_par:.4f} GeV^2/fm | chi2/dof = {c_par:.2f}/{dof} = {c_par/dof:.3f}")
	if Obs == 'alpha':
		curve_param = alpha_model(model_param, xF_plot, q0_par)
	else:
		curve_param = R_model(model_param, xF_plot, q0_par)

q0_all = res_fit[:, 1]
print("\nmember  q0      chi2_red")
for r in res_fit:
	print(f"{int(r[0]):4d}  {r[1]:.4f}  {r[4]:.3f}")
if len(q0_all) > 2:
	q_c, q_p, q_m = bayesian_error([q0_all], cl=cl) if bayesianised else hess_error([q0_all], cl=cl)
	print(f"\nq0 (central, hessian {cl}% CL) = {q_c[0]:.4f} +{q_p[0]:.4f} -{q_m[0]:.4f} GeV^2/fm")

c1, c2 = 'lightcoral','firebrick'
c3, c4 = 'cornflowerblue','royalblue'

hessian = not bayesianised and not bayesian

lwidth = 1.5 if hessian else 0.3

### Plot 1: alpha(x_F), data and fitted curves ###
fig, ax = plt.subplots(constrained_layout=True)
ax.xaxis.set_minor_locator(MultipleLocator(0.1))
ax.xaxis.set_major_locator(MultipleLocator(0.2))
ax.yaxis.set_minor_locator(MultipleLocator(0.05))
ax.yaxis.set_major_locator(MultipleLocator(0.2))
for k in range(1, len(curves)):
	plt.plot(xF_plot, curves[k], color=c1, alpha=alph, lw=lwidth,zorder=1,rasterized=True, label=r'members (fit)' if k == 1 else None)
for k in range(1, len(noFCEL)):
	plt.plot(xF_plot, noFCEL[k], color=c3,alpha=alph, lw=lwidth,zorder=1,rasterized=True,label=r'members (no FCEL, $q_0=0$)' if k == 1 else None)
plt.plot(xF_plot, curves[0], color=c2, lw=2, zorder=10,  label=r'central (fit), $q_0$ = %.3f' % q0_all[0])
plt.plot(xF_plot, noFCEL[0], color=c4, lw=2, zorder=11,  label=r'central (no FCEL, $q_0=0$)')
if use_param:
	plt.plot(xF_plot, curve_param, color='forestgreen', lw=2, ls='-.', label=r"$(1-x')^n/x'$, $n$ = %.1f, $q_0$ = %.3f" % (n_param, q0_par))
ax.axhline(1, color='grey',zorder=2, alpha=alph)
plt.errorbar(xF_all[~mask], data_all[~mask], yerr=err_all[~mask],zorder=12, fmt='o', mfc='none', color='grey', ms=4, label='E866 (not fitted)')
plt.errorbar(xF_data, data, yerr=err_data,zorder=12, fmt='o', color='k', ms=4, label='E866 (fitted)')
if Obs == 'alpha':
	plt.ylabel(r'$\alpha_{J/\psi}(x_F)$', fontsize=f_size-a)
elif Obs == 'R':
	plt.ylabel(r'$R_\text{W/Be}^{J/\psi}(x_F)$', fontsize=f_size-a)
plt.xlabel(r'$x_F$', fontsize=f_size)
plt.xlim(-0.2, 1)
plt.ylim(0, 1.5)
handles = [
    Line2D([], [], color=c1, lw=2, alpha=alph,  label=r'members (fit)'),
    Line2D([], [], color=c2, lw=2, label=r'central (fit), $q_0$ = %.3f' % q0_all[0]),
    Line2D([], [], color=c3, lw=2, alpha=alph, label=r'members (no FCEL, $q_0=0$)'),
    Line2D([], [], color=c4, lw=2, label=r'central (no FCEL, $q_0=0$)'),
    Line2D([], [], color='grey', lw=0, marker='o', mfc='none', ms=4, label='E866 (not fitted)'),
    Line2D([], [], color='k', lw=0, marker='o', ms=4, label='E866 (fitted)')
]
ax.legend(handles=handles, frameon=False, fontsize=f_size-a-2, loc='lower left')
plt.tick_params(labelsize=f_size)
plt.text(0.5, 0.93, set_label+r', $\sqrt{s} =$'+'%.1f' % rs + ' GeV', horizontalalignment='center', verticalalignment='center', transform=ax.transAxes, fontsize=f_size-a)
plt.savefig(os.path.join(plots_dir, set_label+'_E866_Jpsi_'+Obs+'_xF_fit_q0'+'_xF'+str(xF_fit_min)+'-'+str(xF_fit_max)+'.png'), bbox_inches="tight", dpi=300)
plt.close(fig)

### Plot 2: q0 and chi2_red per member ###
fig2, (ax1, ax2) = plt.subplots(2, 1, sharex=True, constrained_layout=True, figsize=(6, 5))
plt.title(set_label, fontsize=f_size-a)
ax1.errorbar(res_fit[:, 0], res_fit[:, 1], yerr=res_fit[:, 2], fmt='o', ms=3,color=c3)
ax1.set_ylabel(r'$q_0$ [GeV$^2$/fm]', fontsize=f_size-a)
ax2.plot(res_fit[:, 0], res_fit[:, 4], 'o', ms=3,color=c3)
ax2.axhline(1, color='grey', alpha=alph)
ax2.set_ylabel(r'$\chi^2/{\rm dof}$', fontsize=f_size-a)
ax2.set_xlabel('member', fontsize=f_size)
ax2.set_yscale('log')
plt.savefig(os.path.join(plots_dir, set_label+'_E866_Jpsi_q0_chi2_members.png'), bbox_inches="tight", dpi=300)
plt.close(fig2)
# plt.show()

### Plot 3: q0 histogram ###
if len(q0_all) > 2:
	fig, ax = plt.subplots(constrained_layout=True)
	ax.xaxis.set_minor_locator(MultipleLocator(0.0125))
	ax.xaxis.set_major_locator(MultipleLocator(0.05))
	q_c, q_p, q_m = hess_error([q0_all], cl=cl) if (hessian) else bayesian_error([q0_all], cl=cl)
	plt.hist(q0_all, bins=20, color=c3, alpha=0.7, label=r'# members')
	plt.axvline(q_c[0], color=c2, lw=2, label=r'$<q_0> = %.2f$' % q_c[0])
	plt.axvline(q_c[0]+q_p[0], color=c2, ls='--', lw=2, label=r'$\pm$ %d%% CL' % cl)
	plt.axvline(q_c[0]-q_m[0], color=c2, ls='--', lw=2)
	plt.xlabel(r'$q_0$ [GeV$^2$/fm]', fontsize=f_size-a)
	plt.ylabel(r'# members', fontsize=f_size-a)
	plt.legend(frameon=False, fontsize=f_size-a-3)
	plt.xlim(0, 0.2)
	plt.title(set_label, fontsize=f_size-a)
	plt.tick_params(labelsize=f_size)
	plt.savefig(os.path.join(plots_dir, set_label+'_E866_Jpsi_q0_histogram.png'), bbox_inches="tight", dpi=300)
	plt.close()
	# plt.show()
	### Plot 4: chi2_red histogram ###
	fig, ax = plt.subplots(constrained_layout=True)
	if chi_lim is not None:
		length = chi_lim[1]-chi_lim[0]
		major = np.round(length/4, 1)
		minor = major/4
		ax.xaxis.set_major_locator(MultipleLocator(major))
		ax.xaxis.set_minor_locator(MultipleLocator(minor))
		plt.hist(res_fit[:, 4], bins=(np.geomspace(chi_lim[0], chi_lim[1], 20)) if chi_log else (np.linspace(chi_lim[0], chi_lim[1], 20)), color=c3, alpha=0.7, label=r'# members')
	else:
		plt.hist(res_fit[:, 4], bins=(np.geomspace(res_fit[:, 4].min(), res_fit[:, 4].max(), 20)) if chi_log else (np.linspace(res_fit[:, 4].min(), res_fit[:, 4].max(), 20)), color=c3, alpha=0.7, label=r'# members')
	plt.axvline(1, color=c2, lw=2, label=r'$\chi^2/{\rm dof} = 1$')
	plt.xlabel(r'$\chi^2/{\rm dof}$', fontsize=f_size-a)
	plt.ylabel(r'# members', fontsize=f_size-a)
	if chi_log:
		plt.xscale('log')
	plt.title(set_label, fontsize=f_size-a)
	plt.legend(frameon=False, fontsize=f_size-a-3)
	plt.tick_params(labelsize=f_size)
	plt.savefig(os.path.join(plots_dir, set_label+'_E866_Jpsi_chi2_histogram.png'), bbox_inches="tight", dpi=300)
	plt.close()
	# plt.show()
	### Plot 5: q0 vs chi2_red ###
	fig, ax = plt.subplots(constrained_layout=True)
	ax.xaxis.set_minor_locator(MultipleLocator(0.0125))
	ax.xaxis.set_major_locator(MultipleLocator(0.05))
	plt.plot(res_fit[:, 1], res_fit[:, 4], 'o', ms=2, color=c3)
	plt.axhline(1, color=c2)
	plt.axvline(q_c[0], color=c2, lw=2, label=r'$<q_0> = %.2f$' % q_c[0])
	plt.axvline(q_c[0]+q_p[0], color=c2, ls='--', lw=2)
	plt.axvline(q_c[0]-q_m[0], color=c2, ls='--', lw=2)
	plt.title(set_label, fontsize=f_size-a)
	plt.xlabel(r'$q_0$ [GeV$^2$/fm]', fontsize=f_size-a)
	plt.ylabel(r'$\chi^2/{\rm dof}$', fontsize=f_size-a)
	if chi_log:
		plt.yscale('log')
	plt.xlim(0,0.2)
	if chi_lim is not None:
		plt.ylim(chi_lim)
	plt.tick_params(labelsize=f_size)
	plt.savefig(os.path.join(plots_dir, set_label+'_E866_Jpsi_q0_chi2.png'), bbox_inches="tight", dpi=300)
	plt.close()
	# plt.show()