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

results_direc = '../JESTER_results/'

#initialize the planet's parameters
#Beard Parameters with Xue et al. RpRs
params = {'Name': 'TOI_771_b', #any name can be chosen
       #'Rp': 1.09*c.Rearth, #m
       #'ap': 0.0252*c.au, #m
       'aRs': 18.9,
       #'Rstar': 0.32*c.Rsun, #m
       'RpRs': 0.05369,
       'Teffstar': 3370, #K
       'logg': 4.8, #log10(cm/s2)
       'st_met': -0.13, #dex, optional - only used for SPHINX
       'CtoO': 0.56,
       #'Lstar': 10**(-1.96)*c.Lsun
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
#                             surface_model='Dark Bare-Rock', stellar_model='sphinx_interpolated', tot_sec=25,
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

cool_planet.runsurfaceModel(surface_library='Paragas',temp_model='max',
                            surface_model='Dark Bare-Rock', stellar_model='sphinx_interpolated', tot_sec=25)

cool_planet.runsurfaceModel(surface_library='Paragas', temp_model='gradient',
                            surface_model='Dark Bare-Rock', stellar_model='sphinx_interpolated', tot_sec=25)

#run a model for each surface outlined above, each using the ring method

#pdb.set_trace()

for i in range(len(aux.paragas_models)):
    try:
        cool_planet.runsurfaceModel(surface_library='Paragas', surface_model=aux.paragas_models[i],temp_model='gradient',
                                    stellar_model='sphinx_interpolated', tot_sec=25, modelColor=aux.paragas_colours[i],
                                    scaletoLstar=False, waveEnd=50, defaultwave_um=True)
    except:
        print('skipping model cause what the heck?')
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
#                                     stellar_model='sphinx_interpolated', tot_sec=25, modelColor=aux.hammond_colours[i],
#                                     waveEnd=50, scaletoLstar=True)
#     except:
#         print('skipping model cause what the heck?')
        
#save our planet object for future use.
cool_planet.save()
# sys.exit()
#plot out all the eclipse models
cool_planet.plotEclipseSpectra(ax=None, save=True, xlim=(5,18))

#only plot specific library
cool_planet.plotEclipseSpectra(ax=None, save=True, xlim=(5,18),
                               plotFrom='Surface_library', plotOnly='Paragas',
                               filename = 'Paragas_eclSpectra.png')

#only plot non uniform temperature models ('gradient')
cool_planet.plotSurfaceModels(ax=None, save=True, xlim=(5,18), plotFrom='Surface_library', plotOnly='Paragas',
                              filename = 'Paragas_albedo.png')

cool_planet.plotTb(ax=None, save=True, xlim=(12,18), plotFrom='Surface_library', plotOnly='Paragas',
                              filename = 'Paragas_Tb.png')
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
