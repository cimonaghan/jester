import pdb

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
import planet

def plotEclipseSpectrum(wave_um, ecl_depth, label=None, ax=None, color='default',
                       xlim = (0,20), ylim=None, resPower = 50, figsize = (7,5), save=True, **kwargs):
    '''
    plot the eclipse spectra. x axis should be in microns, y axis in ppm
    '''

    if ax is None:
        fig,ax = plt.subplots(figsize=figsize)
        ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
        ax.set_ylabel(r'Eclipse Depth [ppm]')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    else:
        fig = None

    # if color=='default':
    #     #read in color from default table
    #     #TODO - add default table


    kernel = Gaussian1DKernel(resPower / 2.35)
    l = int(kernel.shape[0] / 2)
    x = wave_um[l:-l]
    y = convolve(ecl_depth, kernel)[l:-l]

    ax.plot(x,y, label=label)#, color=color)
    return ax

def quickPlot(ax, model, resPower):
    kernel = Gaussian1DKernel(resPower / 2.35)
    l = int(kernel.shape[0] / 2)
    x = model['wave_um'][l:-l]
    y = convolve(model['ecldepth_ppm'], kernel)[l:-l]

    ax.plot(x, y, label=model['Name'],
            color=aux.defaultColors(model['Surface_model'], model['color']),
            alpha=aux.defaultAlpha(model['Stellar_model']),
            linestyle=aux.defaultLineStyles(model['Temp_model']))

    return ax


def defaultColors(surface, color):
    colors={
            'Dark Bare-Rock': 'k',

            'Basaltic': '#d81d1a',	'Clay': '#094a91', 'Feldspathic': '#6aaed6',
            'Fe-Oxidized': '#fc6343', 'Granitoid':  '#2e7ebc', 'Ice-Rich': '#b7d4ea',
            'Metal-Rich': '#fcab8f','Ultramafic': '#990c13',

            'basaltglass': '#c77f3e', 'basalttuff': '#ff7f0e', 'trachybasalt': '#aa5100',
            'trachyte': '#3e6040', 'rhyolite': '#a25a5a', 'tephrite': '#9e1f1f',
            'gabbro': '#2e1f9e', 'marsbasalticshergottite': '#7d0002' , 'basaltsmall': '#9e7e03',
            'lherzolite': '#3553ce', 'granite': '#7a5547', 'phonolite': '#482d2d',
            'diorite': '#A8A8A8', 'marsbreccia': '#330808', 'andesite': '#393838',
            'harzburgite': '#606054', 'lunarmarebasalt': '#24272b', 'norite': '#106b37',
            'magnesiumsulphate': '#76efaa', 'albitedust': '#708e7c', 'basaltlarge': '#391d0e',
            'lunaranorthosite': '#92923b', 'hematite': '#4f3b92', 'pyrite': '#d2a504',
            'tholeiiticbasalt': '#774c77',

            'hematite-crushed': '#2596be', 'STM-101-andesite-crushed': 'C8',
            'basalt-w-olivine-phenocrysts-slab' : 'C7'
    }
    if color == None:
        return colors[surface]
    else:
        return color


def defaultAlpha(stellar_model):
    colors={
            'sphinx': 1,
            'phoenix': 1,
            'blackbody': 0.4
    }

    if stellar_model in colors:
        return colors[stellar_model]
    else:
        return 1

def defaultLineStyles(temp_model):
    if temp_model == 'gradient':
        return 'solid'
    else:
        return 'dashed'

def defaultCmap(arr, color_map = 'viridis'):
    cmap = plt.get_cmap(color_map)
    colors = cmap(np.linspace(0, 1, len(arr)))
    return colors

def plotAreaContributions(model, ax=None, resPower=1, xlim=None, ylim=None,
                          figsize=(10, 6), plot_tot = True, save=False, cmap='viridis'):
    '''
    plot the total radiance received from each section of the planet object
    instead of plotting all models together, plot them separately to avoid
    immense overcrowding

    recommended for <20 sections to avoid overplotting
    '''

    kernel = Gaussian1DKernel(resPower / 2.35)
    l = int(kernel.shape[0] / 2)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
        ax.set_ylabel(r'Total Flux [$\mathrm{W / m^{2}\mu m}$]')
        ax.set_xlim(xlim)
        # ax.set_ylim(ylim)
    else:
        fig = None

    x = model['wave_um'][l:-l]

    if model['Temp_model'] == 'gradient':

        cmap_colors = defaultCmap(model['theta'], cmap)

        for j, spec_tot_theta in enumerate(model['spec_tot_array']):
            y = convolve(spec_tot_theta, kernel)[l:-l]

            ax.plot(x, y, label=(str(round(model['theta'][j]/np.pi * 180, 3))),
                    color=cmap_colors[j])

        if plot_tot == True:
            y = convolve(model['spec_tot'], kernel)[l:-l]
            ax.plot(x, y, label=('Total Flux'),
                    color='C3')

    else:
        y = convolve(model['spec_tot'], kernel)[l:-l]
        ax.plot(x, y, label=(model['Name']),color='b')

    ax.legend(fontsize=10)
    fig.tight_layout()

    return fig,ax

def plotAreaContributions_em_ref(model, ax=None, thermal = True, reflected = True,
                                 resPower=1, xlim=None, ylim=None,
                                 figsize=(10, 6), plot_tot = True,save=False):
    '''
    plot the total radiance received from each section of the planet object
    instead of plotting all models together, plot them separately to avoid
    immense overcrowding

    recommended for <20 sections to avoid overplotting
    '''

    kernel = Gaussian1DKernel(resPower / 2.35)
    l = int(kernel.shape[0] / 2)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
        ax.set_ylabel(r'Total Flux [$\mathrm{W / m^{2}\mu m}$]')
        ax.set_xlim(xlim)
        # ax.set_ylim(ylim)
    else:
        fig = None

    x = model['wave_um'][l:-l]

    if model['Temp_model'] == 'gradient':

        cmap_colors = defaultCmap(model['theta'],color_map='plasma')
        cmap_colors2 = defaultCmap(model['theta'])

        for j, spec_tot_theta in enumerate(model['spec_tot_array']):

            if thermal:
                y1 = convolve(model['spec_thermal_array'][j], kernel)[l:-l]
                ax.plot(x, y1, label=(str(round(model['theta'][j]/np.pi * 180, 3))+'_thermal'),
                        color=cmap_colors[j])
            if reflected:
                y2 = convolve(model['spec_reflected_array'][j], kernel)[l:-l]
                ax.plot(x, y2, label=(str(round(model['theta'][j]/np.pi * 180, 3))+'_reflected'),
                        color=cmap_colors2[j])

        if plot_tot == True:
            if thermal:
                y1 = convolve(model['spec_thermal'], kernel)[l:-l]
                ax.plot(x, y1, label=('Total Thermal Flux'),
                        color='r')
            if reflected:
                y2 = convolve(model['spec_reflected'], kernel)[l:-l]
                ax.plot(x, y2, label=('Total Reflected Flux'),
                        color='b')

    else:
        if thermal:
            y1 = convolve(model['spec_thermal'], kernel)[l:-l]
            ax.plot(x, y1, label=(model['Name'] + '_thermal'), color='r')
        if reflected:
            y2 = convolve(model['spec_reflected'], kernel)[l:-l]
            ax.plot(x, y2, label=(model['Name'] + '_reflected'), color='b')

    ax.legend(fontsize=10)
    fig.tight_layout()

    return fig,ax


def plot_rdh(model, ax=None, thermal = True, reflected = True,
                                 resPower=1, xlim=None, ylim=None,
                                 figsize=(10, 6), plot_tot = True,save=False):
    '''
    plot the directional hemispherical reflectance for one model across all theta values to
    see the evoliution of rdh and thus reflectivity
    '''

    kernel = Gaussian1DKernel(resPower / 2.35)
    l = int(kernel.shape[0] / 2)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
        ax.set_ylabel(r'Directional Hemispherical Reflectance')
        ax.set_xlim(xlim)
        # ax.set_ylim(ylim)
    else:
        fig = None

    x = model['wave_um'][l:-l]

    cmap_colors = defaultCmap(model['theta'], color_map='plasma')
    cmap_colors2 = defaultCmap(model['theta'])

    if model['Temp_model'] == 'gradient':

        for j, theta in enumerate(model['theta']):
            y = convolve(calc.calc_rdh(model['a_lambda'], theta), kernel)[l:-l]
            ax.plot(x, y, label=(str(round(model['theta'][j] / np.pi * 180, 3))),
                    color=cmap_colors[j])

    else:
        y = convolve(calc.calc_rdh(model['a_lambda'], 0), kernel)[l:-l]
        ax.plot(x, y, label=(str(round(model['theta'][j] / np.pi * 180, 3))),
                color='r')

    ax.legend(fontsize=10)
    fig.tight_layout()

    return fig, ax



def compareModels(model1, model2, label, ax=None,
                  xlim=None, ylim=None,figsize=(10, 6), **kwargs):

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
        ax.set_ylabel(r'% Flux Difference')
        ax.set_xlim(xlim)
        # ax.set_ylim(ylim)
    else:
        fig = None

    diff = (model1['spec_tot'] - model2['spec_tot'])/model2['spec_tot'] * 100
    plt.plot(model1['wave_um'], diff, label=label, **kwargs)

    ax.legend(fontsize=10)
    fig.tight_layout()

    return fig,ax





