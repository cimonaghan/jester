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
params = {'Name': 'TOI_561_b', #any name can be chosen
       #'Rp': 1.09*c.Rearth, #m
       #'ap': 0.0252*c.au, #m
       'aRs': 2.683,
       #'Rstar': 0.32*c.Rsun, #m
       'RpRs': 0.01519,
       'Teffstar': 5342, #K
       'logg': 4.451, #log10(cm/s2)
       'st_met': -0.303, #dex, optional - only used for SPHINX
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
cool_planet_barerock = planet.planet(params, results_direc=results_direc)

# cool_planet_barerock.runsurfaceModel(surface_library='Paragas', temp_model='max',
#                                      surface_model='Dark Bare-Rock', stellar_model='sphinx_interpolated', tot_sec=25)

cool_planet_barerock.runsurfaceModel(surface_library='Paragas', temp_model='gradient',
                                     surface_model='Dark Bare-Rock', stellar_model='sphinx_interpolated', tot_sec=25)

cloud_types = ['MgSiO3', 'Mg2SiO4_crystalline', 'SiO', 'SiO2']
split_theta = np.array([15, 30, 45, 60, 75])*np.pi/180
cloud_size = '0.1'
names = ['zenith_15', 'zenith_30', 'zenith_45', 'zenith_60', 'zenith_75']
colours = ['C0', 'C1', 'C2', 'C3', 'C4']


for i in range(len(cloud_types)):
    cool_planet = planet.planet(params, results_direc=results_direc)
    for j in range(len(split_theta)):
        (cool_planet.runsurfaceModel(name = names[j], modelColor=colours[j],
                                     surface_library='Paragas', surface_model='Dark Bare-Rock',
                                     temp_model='gradient',
                                     stellar_model='sphinx_interpolated', tot_sec=25,
                                     waveEnd=50, defaultwave_um=True,
                                     outer_model = (cloud_types[i]+cloud_size),

                                     split_theta=split_theta[j]))

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    cool_planet_barerock.plotEclipseSpectra(ax=ax, save=False, xlim=(0.6,5.3))
    cool_planet.plotEclipseSpectra(ax=ax, save=False, xlim=(0.6, 5.3))
    ax.set_xlim(0.1,2.5)
    ax.set_ylim(0, 80)
    ax.set_xlabel(r'Wavelength [$\mu$m]')
    ax.set_ylabel(r'Eclipse Depth [ppm]')
    fig.savefig('../JESTER_results/Clouds_Test/TOI561_'+cloud_types[i]+'.png')
    print(cloud_types[i], 'complete!')

pdb.set_trace()

#save our planet object for future use.
#cool_planet.save()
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
