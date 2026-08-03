import numpy as np
import matplotlib.pyplot as plt

# Load single-scattering albedo values and wavelengths
w_load = np.loadtxt('lunaranorthosite_combine_c1lr224_bir1lr224_w.txt')
w_wls = w_load[:,0]
w_ssa = w_load[:,1]

# Calculate hemispheric-hemispheric reflectance following Hapke 2012 eqn 11.19
gamma = np.sqrt(1-w_ssa)
r_0 = (1-gamma)/(1+gamma)
r_hh = r_0 * (1 - (1./3.) * (np.sqrt(1-w_ssa) / (1+np.sqrt(1-w_ssa))))

# Calcuate approximate geometric (physical) albedo, following Hapke 2012 eqn 11.33
# This ould be calculated more precisely by integrating bidirectional reflectance over sphere
A_geo = 0.49*r_0 + 0.196*(r_0**2)

# Plot outputs
plt.semilogx(w_wls,w_ssa,label='Single-Scattering Albedo')
plt.semilogx(w_wls,r_hh,label='Spherical Reflectance')
plt.semilogx(w_wls,A_geo,label='Geometric Albedo')
plt.legend()
plt.ylim(0,1)
plt.xlim(w_wls[0],w_wls[-1])
plt.xlabel('Wavelength (um)')
plt.show()