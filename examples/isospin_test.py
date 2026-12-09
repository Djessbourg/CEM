import lhapdf as lha, numpy as np
from scipy.integrate import quad
# W = lha.mkPDF("EPPS16nlo_CT14nlo_W184", 0)
# W = lha.mkPDF("nNNPDF30_nlo_as_0118_A184_Z74", 0)
W = lha.mkPDF("nCTEQ15_184_74", 0)
Q = 10.
uV = quad(lambda lx: W.xfxQ(2, np.exp(lx), Q) - W.xfxQ(-2, np.exp(lx), Q), np.log(1e-7), 0, limit=200)[0]
dV = quad(lambda lx: W.xfxQ(1, np.exp(lx), Q) - W.xfxQ(-1, np.exp(lx), Q), np.log(1e-7), 0, limit=200)[0]
print(uV, dV)   # proton lié : ≈ 2 et ≈ 1 ; déjà moyenné : ≈ 1.4 et ≈ 1.6 (Z/A=0.40)

###Résultats###
# EPPS16nlo_CT14nlo_W184 : déja moyenné (1.4 et 1.60)
# nNNPDF30_nlo_as_0118_A184_Z74 : deja moyenné (1.4 et 1.60)
# nCTEQ15_184_74 : proton lié (2.0 et 1.0), il faut prendre la version FullNuc

