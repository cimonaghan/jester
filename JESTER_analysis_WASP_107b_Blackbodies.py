import pdb
import sys

import numpy as np
import matplotlib.pyplot as plt

from astropy.modeling.physical_models import BlackBody
from astropy import io as aio
import astropy.units as u
from copy import deepcopy
from scipy.optimize import curve_fit, minimize
import pandas as pd
from astropy.convolution import convolve, Box1DKernel,  Gaussian1DKernel, Trapezoid1DKernel

from astropy import table
from scipy.stats import chi2
import matplotlib as mpl
import scipy.stats

import calculate_spectra as calc
import constants as c
import auxillary as aux
import plottingTools as plot
import planet
import math

from auxbenneke import pyspectrum as pyspec

import matplotlib as mpl
mpl.rcParams['font.size'] = 12

def calcTBfromnormal(pla, wave_um, ecldepth, err, scaleEclPpm=1.00, filter='JWST_NIRSpec_G395M'):
    depths = np.random.normal(ecldepth, err, size=1000)
    Tb_list = []
    Fstar_lambda = pla.models[0]['Fstar_lambda'] * scaleEclPpm
    wave_um = pla.models[0]['wave_um']
    for num,d in enumerate(depths):
        Tb = calc.calcTbfromEclDepth(d, filter, wave_um,
                                Fstar_lambda, pla.params['RpRs'],
                                Td_guess = 600)[0]
        #print(Tb)
        if math.isnan(Tb) == False:
            Tb_list = np.append(Tb_list, Tb)
        if num % 10 == 0:
            print(num)

    Tb16 = np.quantile(Tb_list, 0.16)
    Tb50 = np.quantile(Tb_list, 0.50)
    Tb84 = np.quantile(Tb_list, 0.84)
    err_high = Tb84-Tb50
    err_low = Tb50-Tb16

    return Tb50, err_high, err_low

def calcAbfromTb(pla, Tb, Tb_err, f=1/4):
    Tbs = np.random.normal(Tb, Tb_err, size=1000)
    Ab_list = []
    for T in Tbs:
        Ab = 1 - (T / pla.params['Teffstar'] * np.sqrt(pla.params['ap']/pla.params['Rstar'])
                  * 1 / f**(1/4))**4
        Ab_list.append(Ab)
    Ab16 = np.quantile(Ab_list, 0.16)
    Ab50 = np.quantile(Ab_list, 0.50)
    Ab84 = np.quantile(Ab_list, 0.84)
    err_high = Ab84-Ab50
    err_low = Ab50-Ab16

    return Ab50, err_high, err_low



results_direc = '../JESTER_results/'

#initialize the planet's parameters
#Beard Parameters with Xue et al. RpRs
params = {'Name': 'WASP_107_b', #any name can be chosen
       'Rp': 10.55*c.Rearth, #m
       'ap': 0.055*c.au, #m
       'Rstar': 0.67*c.Rsun, #m
       'RpRs': 0.1446,
       'Teffstar': 4425, #K
       'logg': 4.633, #log10(cm/s2)
       'st_met': 0.02, #dex, optional - only used for SPHINX
       'CtoO': 0.7,
       'Lstar': 10**(-0.879)*c.Lsun
        }

#Kemmer Parameters
# params = {'Name': 'GJ_3929_b', #any name can be chosen
#        'Rp': 1.15*c.Rearth, #m
#        'ap': 0.02569*c.au, #m
#        'Rstar': 0.315*c.Rsun, #m
#        'RpRs': 0.03348,
#        'Teffstar': 3369, #K
#        'logg': 4.84, #log10(cm/s2)
#        'st_met': 0.0, #dex, optional - only used for SPHINX
#        'CtoO': 0.56,
#        'Lstar': 10**(-1.937)*c.Lsun
#         }



#initialize our planet object with the parameters
cool_planet = planet.planet(params, results_direc=results_direc)
#cool_planet.load(results_direc + 'GJ_3929_b/GJ_3929_b.pla')
#default number of sections is 20 - models beyond 20 sections are virtually identical
#our model gets less accurate for <20 sections, but runs a lot faster.

#generate a dark bare rock model (will use the ring integration method)

# cool_planet.runsurfaceModel(temp_model = 'gradient', surface_library='Hu',
#                             surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25,
#                             scaletoLstar=True)
#cool_planet.save()
# wave = cool_planet.models[0]['wave_um']
# stellar_flux = cool_planet.models[0]['Fstar_lambda']
#
# data = np.array([wave, stellar_flux])
#
# transposed_data = list(zip(*data))
# filename = './GJ3929_interpolatedsphinx.txt'
# with open(filename, 'w') as f:
#     for row in transposed_data:
#         f.write(' '.join(map(str, row)) + '\n')
#
# dist = 15.8095*c.parsec
#
# sphinxmodel = calc.calcStellarFlux('JWST_MIRI_F1500W', wave, stellar_flux, params['Rstar'], dist, lambda_c = 15)/2.92
# uniformflux = np.full_like(stellar_flux, 1241)
# uniformmodel = calc.calcStellarFlux('JWST_MIRI_F1500W', wave, uniformflux, params['Rstar'], dist, lambda_c = 15)/2.92
#
# print(sphinxmodel, uniformmodel)

#pdb.set_trace()

cmap = mpl.colormaps['Spectral']

#plt.style.use('dark_background')

# cool_planet.runsurfaceModel(surface_library='Paragas',temp_model='max',
#                             surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25, modelColor='k', scaletoLstar=True)
# print(cool_planet.models[-1]['G395M_depth'])
# pdb.set_trace()

cool_planet.runsurfaceModel(name = r'$T_{\mathrm{d}} = 745$K, $f = \frac{1}{4}, A_{\mathrm{B}} = 0$', surface_library='Paragas',temp_model=745,
                            surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25, modelColor=cmap(0.0), scaletoLstar=True, defaultwave_um=True)
print(cool_planet.models[-1]['G395M_depth'])

cool_planet.runsurfaceModel(name = r'$T_{\mathrm{d}} = 704$K, $f = \frac{1}{4}, A_{\mathrm{B}} = 0.2$', surface_library='Paragas',temp_model=704,
                            surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25, modelColor=cmap(0.2), scaletoLstar=True, defaultwave_um=True)
print(cool_planet.models[-1]['G395M_depth'])

cool_planet.runsurfaceModel(name = r'$T_{\mathrm{d}} = 656$K, $f = \frac{1}{4}, A_{\mathrm{B}} = 0.4$', surface_library='Paragas',temp_model=656,
                            surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25, modelColor=cmap(0.4), scaletoLstar=True, defaultwave_um=True)
print(cool_planet.models[-1]['G395M_depth'])

cool_planet.runsurfaceModel(name = r'$T_{\mathrm{d}} = 592$K, $f = \frac{1}{4}, A_{\mathrm{B}} = 0.6$', surface_library='Paragas',temp_model=592,
                            surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25, modelColor=cmap(0.6), scaletoLstar=True, defaultwave_um=True)
print(cool_planet.models[-1]['G395M_depth'])

cool_planet.runsurfaceModel(name = r'$T_{\mathrm{d}} = 498$K, $f = \frac{1}{4}, A_{\mathrm{B}} = 0.8$', surface_library='Paragas',temp_model=498,
                            surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25, modelColor=cmap(0.8), scaletoLstar=True, defaultwave_um=True)
print(cool_planet.models[-1]['G395M_depth'])
# cool_planet.runsurfaceModel(surface_library='Paragas',temp_model=520,
#                             surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25, modelColor=cmap(1.0), scaletoLstar=True, defaultwave_um=True)
# print(cool_planet.models[-1]['G395M_depth'])




# cool_planet.runsurfaceModel(surface_library='Paragas', temp_model='gradient',
#                             surface_model='Dark Bare-Rock', stellar_model='phoenix', tot_sec=25)

#run a model for each surface outlined above, each using the ring method
# for i in range(len(aux.paragas_models)):
#     try:
#         cool_planet.runsurfaceModel(surface_library='Paragas', surface_model=aux.paragas_models[i],temp_model='gradient',
#                                     stellar_model='phoenix', tot_sec=25, modelColor=aux.paragas_colours[i],
#                                     scaletoLstar=True, waveEnd=50)
#     except:
#         print('skipping model cause what the heck?')
#
# for i in range(len(aux.hu_models)):
#     try:
#         cool_planet.runsurfaceModel(surface_library='Hu', surface_model=aux.hu_models[i],
#                                     stellar_model='sphinx', tot_sec=25, modelColor=aux.hu_colours[i])
#     except:
#         print('skipping model cause what the heck?')
#
# for i in range(len(aux.hammond_models)):
#     try:
#         cool_planet.runsurfaceModel(surface_library='Hammond', surface_model=aux.hammond_models[i],
#                                     stellar_model='phoenix', tot_sec=25, modelColor=aux.hammond_colours[i],
#                                     waveEnd=50, scaletoLstar=True)
#     except:
#         print('skipping model cause what the heck?')
        
#save our planet object for future use.
cool_planet.save()
cool_planet.savecsv()
#sys.exit()
#plot out all the eclipse models
cool_planet.plotEclipseSpectra(ax=None, save=True, xlim=(2,6), ylim=(0,500))

#only plot specific library
cool_planet.plotEclipseSpectra(ax=None, save=True, xlim=(2,6), ylim=(0,500),
                               plotFrom='Surface_library', plotOnly='Paragas',
                               filename = 'Paragas_eclSpectra.png')

fig, ax = plt.subplots(figsize=(10,6))
ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
ax.set_ylabel(r'Eclipse Depth [ppm]')
cool_planet.plotEclipseSpectra(ax=ax, save=False, xlim=(2,6), ylim=(0,200),
                               plotFrom='Surface_library', plotOnly='Paragas', fontsize=12)
spec = pyspec.loadSpec('./observed_depths/WASP_107_b_NIRSPEC_G395M_NRS1_10_bin_exotedrf_yeeposterior_mod_FIXED.spec')
spec.plot(ax = ax)

ax.set_xlim((2,6))
ax.set_ylim((0,200))

fig.savefig(results_direc+'WASP_107_b/bbs.png')
fig.savefig(results_direc+'WASP_107_b/bbs.pdf')

#only plot non uniform temperature models ('gradient')
# cool_planet.plotSurfaceModels(ax=None, save=True, xlim=(5,18), plotFrom='Surface_library', plotOnly='Paragas',
#                               filename = 'Paragas_albedo.png')

cool_planet.plotTb(ax=None, save=True, xlim=(2,6), plotFrom='Surface_library', plotOnly='Paragas',
                              filename = 'Paragas_Tb.png')

ecldepth = 66.53
ecldepth_err = 6.56

Tb, Tberr_up, Tberr_low = calcTBfromnormal(cool_planet, cool_planet.models[0]['wave_um'], ecldepth, ecldepth_err)
print(Tb, Tberr_up, Tberr_low)
#
# #Tb, Tberr_up, Tberr_low = 592.9301953132112, 14.169677058636239, 13.779298050395596
# Ab, Aberr_up, Aberr_low = calcAbfromTb(cool_planet, Tb, np.max([Tberr_up, Tberr_low]))
# print(Ab, Aberr_up, Aberr_low)



# fig, ax = plt.subplots(1,1,figsize=(8,6))



#
#
# #only plot specific library
# cool_planet.plotEclipseSpectra(ax=None, save=True, xlim=(12,18),
#                                plotFrom='Surface_library', plotOnly='Hu',
#                                filename = 'Hu_eclSpectra.png')
#
# #only plot non uniform temperature models ('gradient')
# cool_planet.plotSurfaceModels(ax=None, save=True, xlim=(12,18), plotFrom='Surface_library', plotOnly='Hu',
#                               filename = 'Hu_albedo.png')
#
# cool_planet.plotTb(ax=None, save=True, xlim=(12,18), plotFrom='Surface_library', plotOnly='Hu',
#                               filename = 'Hu_Tb.png')
#
# #only plot specific library
# cool_planet.plotEclipseSpectra(ax=None, save=True, xlim=(5,12),
#                                plotFrom='Surface_library', plotOnly='Hammond',
#                                filename = 'Hammond_eclSpectra.png')
#
# #only plot non uniform temperature models ('gradient')
# cool_planet.plotSurfaceModels(ax=None, save=True, xlim=(5,12), plotFrom='Surface_library', plotOnly='Hammond',
#                               filename = 'Hammond_albedo.png')
#
# cool_planet.plotTb(ax=None, save=True, xlim=(5,12), plotFrom='Surface_library', plotOnly='Hammond',
#                               filename = 'Hammond_Tb.png')

# #plot emission models
# cool_planet.plotModelEmissivity(ax=None, save=True, xlim=(12,18), plotFrom='Temp_model', plotOnly='gradient')
#
# #plot out the brightness temperatures as a function of wavelength
# cool_planet.plotTb(ax=None, save=True, xlim=(12,18))
