"""
Created on Tue Mar 11 2025

@author: chris_monaghan

JESTER - Jazzy Exoplanet Surface Tool for Emissions and Reflectivity
Better title WIP

"""
import pdb
# import modules
import numpy as np
import matplotlib.pyplot as plt

#from astropy.modeling.blackbody import blackbody_lambda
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
import os.path

import glob
import pickle

import pysynphot as S
from constants import Rsun, Msun, Rearth, Mearth, Rjup, Mjup, Rsat, Msat, Rnep, Mnep, Lsun, parsec, day, year, pi, G, kBoltz, uAtom, au, bjdKepler, hour, sigmaSB, mbar, bar, pi, c, h

SPHINX_dir = './stellar_models/NEWCORRECTED_CLOUDFREE/'
SPHINX2_dir = './stellar_models/SphinxII_mtl0.5_/'
Surface_dir = './surface_models/'

paragas_models = ['hematite-crushed', 'hematite-powder',  'dunite-xenolith-crushed',
                  'dunite-xenolith-powder', 'basalt-w-olivine-phenocrysts-slab', 'basalt-w-olivine-phenocrysts-crushed',
                  'basalt-w-olivine-phenocrysts-powder', 'EG-19-63-olivine-clinopyroxenite-slab', 'EG-19-63-olivine-clinopyroxenite-crushed',
                  'EG-19-63-olivine-clinopyroxenite-powder', 'EG-19-70-olivine-pyroxenite-slab', 'EG-19-70-olivine-pyroxenite-crushed',
                  'EG-19-70-olivine-pyroxenite-powder', 'basaltic-andesite-slab', 'basaltic-andesite-crushed',
                  'basaltic-andesite-powder', 'K1919-basalt-slab', 'K1919-basalt-crushed', 'K1919-basalt-powder',
                  'EG-19-68-olivine-gabbronorite-slab', 'EG-19-68-olivine-gabbronorite-crushed', 'EG-19-68-olivine-gabbronorite-powder',
                  'STM-101-andesite-slab', 'STM-101-andesite-crushed', 'STM-101-andesite-powder', 'dalmatian-granite-slab',
                  'dalmatian-granite-crushed', 'dalmatian-granite-powder', 'orlando-gold-granite-slab', 'orlando-gold-granite-crushed', 'orlando-gold-granite-powder']
paragas_colours = [
    '#f4a3b2', '#2e7d32', '#d9c218', '#8e44ad', '#1abc9c',
    '#f39c12', '#2c3e50', '#e74c3c', '#9b59b6', '#16a085',
    '#27ae60', '#2980b9', '#c0392b', '#7f8c8d', '#34495e',
    '#95a5a6', '#d35400', '#3498db', '#bdc3c7', '#e67e22',
    '#ff5733', '#33ff57', '#3357ff', '#ff33a1', '#a133ff',
    '#33fff9', '#f9ff33', '#ff3333', '#33ff88', '#3388ff',
    '#8833ff', '#ff3388', '#88ff33', '#338833', '#8333ff',
    '#ff8333', '#33ffcc', '#cc33ff', '#ffcc33', '#33ccff',
    '#ccff33', '#ff33cc', '#33ff99', '#9933ff', '#33ff44',
    '#4433ff', '#ff4433', '#33aaff', '#aa33ff', '#ffaa33'
]

hu_models = ['Basaltic', 'Clay', 'Feldspathic', 'Fe-Oxidized',
             'Granitoid', 'Ice-Rich', 'Metal-Rich', 'Ultramafic']

hu_colours = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7']

hammond_models = ['basaltglass', 'basalttuff', 'trachybasalt', 'trachyte', 'rhyolite',
                  'tephrite', 'gabbro', 'marsbasalticshergottite', 'basaltsmall', 'lherzolite',
                  'granite', 'phonolite', 'diorite', 'marsbreccia', 'andesite',
                  'harzburgite', 'lunarmarebasalt', 'norite', 'magnesiumsulphate',
                  'albitedust', 'basaltlarge', 'lunaranorthosite', 'hematite', 'pyrite',
                  'tholeiiticbasalt']

hammond_colours = [
    '#f4a3b2', '#2e7d32', '#d9c218', '#8e44ad', '#1abc9c',
    '#f39c12', '#2c3e50', '#e74c3c', '#9b59b6', '#16a085',
    '#27ae60', '#2980b9', '#c0392b', '#7f8c8d', '#34495e',
    '#95a5a6', '#d35400', '#3498db', '#bdc3c7', '#e67e22',
    '#ff5733', '#33ff57', '#3357ff', '#ff33a1', '#a133ff'
]




MIRI_F1000W = './instruments/JWST_MIRI.F1000W.dat'
MIRI_F1280W = './instruments/JWST_MIRI.F1280W.dat'
MIRI_F1500W = './instruments/JWST_MIRI.F1500W.dat'
MIRI_F1800W = './instruments/JWST_MIRI.F1800W.dat'
MIRI_F2100W = './instruments/JWST_MIRI.F2100W.dat'
MIRI_LRS = './instruments/JWST_MIRI_LRS_throughput.csv'

def convertWaveToSi(inp,unit1):
    # WavelengthUnit
    if unit1=='Hz':     #Frequency
        f=inp
        wave=c/f
        wavenumber=1/wave
    elif unit1=='m':    #Wavelength
        wave=inp
        f=c/wave
        wavenumber=1/wave
    elif unit1=='um':
        wave=inp*1e-6
        f=c/wave
        wavenumber=1/wave
    elif unit1=='nm':
        wave=inp*1e-9
        f=c/wave
        wavenumber=1/wave
    elif unit1=='A':
        wave=inp*1e-10
        f=c/wave
        wavenumber=1/wave
    elif unit1=='m**-1': #Wavenumber
        wavenumber=inp
        f=wavenumber*c
        wave=1/wavenumber
    elif unit1=='cm**-1':
        wavenumber=inp*1e2
        f=wavenumber*c
        wave=1/wavenumber
    else:
        print('Input Unit Error!!!')

    ##Now wave is in meters
    ##Now f is in 1/s
    ##Now wavenumber is in meters**-1

    return wave, f, wavenumber

def convertWave(inp,unit1,unit2):

    wave, f, wavenumber = convertWaveToSi(inp,unit1)

    ##Now wave is in meters
    ##Now f is in 1/s
    ##Now wavenumber is in meters**-1

    # WavelengthUnit
    if unit2=='Hz':     #Frequency
        output = f
    elif unit2=='m':    #Wavelength
        output = wave
    elif unit2=='um':
        output=wave*1e6
    elif unit2=='nm':
        output=wave*1e9
    elif unit2=='A':
        output=wave*1e10
    elif unit2=='m**-1': #Wavenumber
        output=wavenumber
    elif unit2=='cm**-1':
        output=wavenumber*1e-2
    else:
        print('Output Unit Error!!!')

    return output

def convertIntensity(Iin,LambdaInput,InputUnit='W/(m**2*Hz)',WavelengthUnit='um',OutputUnit='W/(m**2*um)'):
    ##Unit converter for flux and intensity
    ##Ex: Iout = ConvertIntensityUnits(Iin,'W/(m**2*Hz)','W/(m**2*um)',wave,'m'
    ##    plot(wave*1e6,ConvertIntensityUnits(IncidentFlux,'W/(m**2*Hz)','W/(m**2*um)',wave,'m'
    ##    trapz(wave*1e6,ConvertIntensityUnits(IncidentFlux,'W/(m**2*Hz)','W/(m**2*um)',wave,'m'


    wave, f, wavenumber = convertWaveToSi(LambdaInput,WavelengthUnit)
    ##Now wave is in meters
    ##Now f is in 1/s
    ##Now wavenumber is in meters**-1
    #Convert Iin into 'W/(m**2*Hz)'
    if InputUnit=='W/(m**2*Hz)':                                  #Frequency Bin
        I=Iin
    elif InputUnit=='Jy':                                  #Frequency Bin
        I=Iin  /  (1e26)
    elif InputUnit=='W/(m**2*m)':                               #Wavelength Bin
        I=Iin  /  (c/(wave**2))
    elif InputUnit=='W/(m**2*um)':
        I=Iin  /  (c/(wave**2)  *1e-6)    #checked!!!
    elif InputUnit=='W/(m**2*nm)':
        I=Iin  /  (c/(wave**2)  *1e-9)    #checked!!!
    elif InputUnit=='W/(m**2*A)':
        I=Iin  /  (c/(wave**2)  *1e-10)    #checked!!!

    elif InputUnit=='(ergs/s)/(m**2*A)':
        I=Iin  /  (c/(wave**2)  *1e-10  * 1e7)

    elif InputUnit=='(ergs/s)/(cm**2*A)':
        I=Iin  /  (c/(wave**2) *1e-10  * 1e7  *1e-4)

    elif InputUnit=='(ergs/s)/(cm**2*cm)':
        I=Iin  /  (c/(wave**2) *1e-10  * 1e7  *1e-4  *10*1e3*1e3*10  )

    elif InputUnit=='W/(m**2*m**-1)':   #= W*m**-1 = W/m          #Wavenumber Bin
        I=Iin  /  (c)
    elif InputUnit=='W/(cm**2*cm**-1)':   #= W*cm**-1 = W/cm
        I=Iin  /  (c  *  1e-2)   #checked
    elif InputUnit=='W/(m**2*cm**-1)':
        I=Iin  /  (c  *  1e-2  *  1e4)
    elif InputUnit=='(photons/s)/(m**2*Hz)':     #-----Photon count------
        I=Iin  /  (1/(h*f))
    elif InputUnit=='(photons/s)/(m**2*um)':     #-----Photon count------
        I=Iin  /  (c/(wave**2)  *1e-6  /(h*f))
    elif InputUnit=='(photons/s)/(m**2*cm**-1)':     #-----Photon count------
        I=Iin  /  (c  *  1e-2  *  1e4    /(h*f))
    elif InputUnit=='(photons/s)/(cm**2*A)':     #-----Photon count------  #checked
        I=Iin  /  ((c/(wave**2)  *1e-6  /(h*f)) *1e-4 *1e-4)
    elif InputUnit=='(photons/s)/(m**2*cm**-1)':     #-----Photon count------ #checked
        I=Iin  /  (c  *  1e-2  *  1e4    /(h*f))
    else:
        print('Input Unit Error!!!')
        # Convert I into selected Output Unit
    if OutputUnit == 'W/(m**2*Hz)':  # Frequency Bin
        Iout = I
    elif OutputUnit == 'Jy':  # Frequency Bin
        Iout = I * (1e26)
    elif OutputUnit == 'W/(m**2*m)':  # Wavelength Bin
        Iout = I * (c / (wave ** 2))
    elif OutputUnit == 'W/(m**2*um)':
        Iout = I * (c / (wave ** 2) * 1e-6)  # checked!!!
    elif OutputUnit == 'W/(m**2*nm)':
        Iout = I * (c / (wave ** 2) * 1e-9)  # checked!!!
    elif OutputUnit == 'W/(m**2*A)':
        Iout = I * (c / (wave ** 2) * 1e-10)  # checked!!!
        # elif OutputUnit=='W/(m**2*DeltaLogLambda800)'                               #Wavelength Bin
        #     R=800
        #     Iout=I  *  (c/(wave)/log(R+1))
    elif OutputUnit == '(ergs/s)/(m**2*A)':
        Iout = I * (c / (wave ** 2) * 1e-10 * 1e7)
    elif OutputUnit == '(ergs/s)/(cm**2*A)':  # checked!!!
        Iout = I * (c / (wave ** 2) * 1e-10 * 1e7 * 1e-4)

    elif OutputUnit == 'W/(m**2*m**-1)':  # = W*m**-1 = W/m          #Wavenumber Bin
        Iout = I * (c)
    elif OutputUnit == 'W/(cm**2*cm**-1)':  # = W*cm**-1 = W/cm
        Iout = I * (c * 1e-2)  # checked
    elif OutputUnit == 'W/(m**2*cm**-1)':
        Iout = I * (c * 1e-2 * 1e4)
    elif OutputUnit == '(photons/s)/(m**2*Hz)':  # -----Photon count------
        Iout = I * (1 / (h * f))
    elif OutputUnit == '(photons/s)/(m**2*um)':  # -----Photon count------  #checked
        Iout = I * (c / (wave ** 2) * 1e-6 / (h * f))
    elif OutputUnit == '(photons/s)/(m**2*A)':  # -----Photon count------  #checked
        Iout = I * (c / (wave ** 2) * 1e-6 / (h * f)) * 1e-4
    elif OutputUnit == '(photons/s)/(cm**2*A)':  # -----Photon count------  #checked
        Iout = I * (c / (wave ** 2) * 1e-6 / (h * f)) * 1e-4 * 1e-4
    elif OutputUnit == '(photons/s)/(m**2*cm**-1)':  # -----Photon count------ #checked
        Iout = I * (c * 1e-2 * 1e4 / (h * f))
    elif OutputUnit == '(photons/s)/(cm**2*cm**-1)':  # -----Photon count------ #checked
        Iout = I * (c * 1e-2 * 1e4 / (h * f)) * 1e-4
    else:
        print('Output Unit Error!!!')

    return Iout

def PlanckFct(T, Input, InputUnit='um', OutputUnit='W/(m**2*um)', RadianceOrFlux='flux'):
    '''
    %Black radiator
    %
    %PlanckFct(T,Input,InputUnit,OutputUnit,RadianceOrFlux)
    % e.g. Bsurf=PlanckFct(TSurf,nu,'cm^-1','W/(m^2*Hz)','rad');
    %
    %T=temperature in Kelvin
    %f=Frequency/Wavelength/Wavenumer
    %
    %Options for InputUnit:
    %frequency : 'Hz'
    %wavelength: 'm'    'um'     'nm'
    %wavenumber: 'm^-1' 'cm^-1'
    %
    %Options for OutputUnit:
    %frequency bin : 'W/(m^2*Hz)'
    %wavelength bin: 'W/(m^2*m)'       'W/(m^2*um)'
    %wavenumber bin: 'W/(m^2*m^-1)'    'W/(cm^2*cm^-1)'
    %
    %Options for RadianceOrFlux:
    %'rad' : The output is the surface radiance / surface intensity
    %'flux': The output is the surface flux
    '''

    h = 6.62606896e-34  # J*s
    c = 299792458  # in m/s
    k = 1.3806504e-23  # in J/K

    lam, f, wavenumber = convertWaveToSi(Input, InputUnit)

    Bf = (2 * h * f ** 3) / (c ** 2) * 1 / (np.exp((h * f) / (k * T)) - 1)

    # Adjust Output to selected Output Unit
    #    B=ConvertIntensityUnits(Bf,'W/(m^2*Hz)',OutputUnit,lam,'m');

    #    if OutputUnit=='W/(m**2*um)':
    #        B=Bf * (c/(lam**2) *1e-6)     #checked!!!

    # Adjust Output to Radiance or Flux
    if RadianceOrFlux == 'rad':
        Bf = Bf
    elif RadianceOrFlux == 'flux':
        Bf = np.pi * Bf
    else:
        print('Error in selecting between radiance and flux!!!')

    Bout = convertIntensity(Bf, f, InputUnit='W/(m**2*Hz)', WavelengthUnit='Hz', OutputUnit=OutputUnit)

    return Bout

    # Now:   I is in 'W/(m**2*Hz)'

def loadBlackBodyModel(wave, Teff):
    bb = BlackBody(temperature=Teff * u.K)
    Fstar_lambda = np.pi * bb(wave * u.um).value
    Fstar_lambda = np.pi * bb(wave * u.um).to("J/(um sr s m2)",
                                                 equivalencies=u.spectral_density(wave * u.um)).value
    return Fstar_lambda

def loadPhoenixModel(wave, Teff, logg, met=0):
    # load Phoenix model

    # print(logg, met)
    # Met_phoenix = find_nearest([-4.0,-3.0,-2.0,-1.5,-1.0,-0.5,0.0,0.3,0.5], met)
    # logg_phoenix = find_nearest(np.arange(0.0, 6.5, 0.5), logg)
    #
    # print(logg_phoenix, Met_phoenix)

    # if Met_phoenix >= 0:
    #     Met_phoenix = '+' + str(Met_phoenix)
    # elif Met_phoenix < 0:
    #     Met_phoenix = str(Met_phoenix)

    if logg > 4.5 and met > 0.3: #pysynphot phoenix models do not work for high logg and metallicity
        print('OUTSIDE OF PHOENIX GRID - TRYING met = 0.3')
        met = 0.29999 #allows for interpretation between 0.0 and 0.3, instead of 0.3 and 0.5, which won't work!
        logg = 4.44999 #allows for interpretation between 4.0 and 4.5

    sp = S.Icat('phoenix', Teff, met, logg)
    # get wave and flux in expected units
    wavePhoenix = convertWave(sp.wave, 'A', 'um')
    fStarSurfPhoenix = convertIntensity(sp.flux, wavePhoenix, InputUnit='(ergs/s)/(cm**2*A)', WavelengthUnit='um',
                                        OutputUnit='W/(m**2*um)')
    # interpolate on atm.wave
    # pdb.set_trace()
    Fstar_lambda = np.zeros_like(wave)
    Fstar_lambda = np.interp(wave, wavePhoenix, fStarSurfPhoenix)

    # return interpolated flux and fullRes data
    return Fstar_lambda #, wavePhoenix, fStarSurfPhoenix

def find_nearest(array, value, return_index=False):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    if return_index:
        return idx
    return array[idx]

def loadSPHINXModel(wave, Teff, logg, met=0.0, CtoO = 0.7, interpolate = False):

    if Teff > 4200:
        print('Teff too hot for SPHINX model! - Switching to PHOENIX')
        Fstar_lambda = loadPhoenixModel(wave, Teff, logg, met)
        return Fstar_lambda

    # Ts rounded to closest 100 (2000, 2100, ... 3900, 4000)
    # logg rounded to closest 0.25 (4.00, 4.25 ... 5.25, 5.5)
    # logz (met) rounded to closest 0.25 (-1, -0.75, ... 0.75, 1)
    # CtoO rounded to closest in range (0.3, 0.5, 0.7, 0.9)

    Ts_sphinx = find_nearest(np.arange(2000.0, 4100.0, 100.0), Teff)
    logg_sphinx = find_nearest(np.arange(4.00, 5.75, 0.25), logg)
    Met_sphinx = find_nearest(np.arange(-1.0, 1.25, 0.25), met)

    if Met_sphinx >= 0:
        Met_sphinx = '+' + str(Met_sphinx)
    elif Met_sphinx < 0:
        Met_sphinx = str(Met_sphinx)

    CtoO_sphinx = find_nearest([0.3, 0.5, 0.7, 0.9], CtoO)

    SPHINX_model_txt = (
            SPHINX_dir + 'Teff_' + str(Ts_sphinx) + '_logg_' + str(logg_sphinx) + '_logZ_' + str(
            Met_sphinx) + '_CtoO_' + str(CtoO_sphinx) + '.txt')

    if os.path.isfile(SPHINX_model_txt) == False: #if this is missing, try using a CtoO of 0.7
        print("MISSING SPHINX FILE - Trying CtoO=0.5")
        SPHINX_model_txt = (
                SPHINX_dir + 'Teff_' + str(Ts_sphinx) + '_logg_' + str(logg_sphinx) + '_logZ_' + str(
            Met_sphinx) + '_CtoO_0.5.txt')

    cols = ['Wavelength_um', 'Flux']

    SPHINX_model = aio.ascii.read(SPHINX_model_txt)

    for c_i, col in enumerate(SPHINX_model.colnames):
        SPHINX_model.rename_column(col, cols[c_i])

    #First row of sphinx model often has a spike for some reason - set it to the next value
    SPHINX_model['Flux'][0] = SPHINX_model['Flux'][1]

    Fstar_lambda = np.interp(wave, SPHINX_model['Wavelength_um'],
                             SPHINX_model['Flux'] / 1e6)  # W/m^3 -> W/m2um

    return Fstar_lambda

def loadSPHINXIIModel(wave, Teff, logg, met=0.0, CtoO = 0.7, interpolate = False):

    if Teff > 4200:
        print('Teff too hot for SPHINX model! - Switching to PHOENIX')
        Fstar_lambda = loadPhoenixModel(wave, Teff, logg, met)
        return Fstar_lambda

    # Ts rounded to closest 100 (2000, 2100, ... 3900, 4000)
    # logg rounded to closest 0.25 (4.00, 4.25 ... 5.25, 5.5)
    # logz (met) rounded to closest 0.25 (-1, -0.75, ... 0.75, 1)
    # CtoO rounded to closest in range (0.3, 0.5, 0.7, 0.9)

    Ts_sphinx = find_nearest(np.arange(2000.0, 4100.0, 100.0), Teff)
    logg_sphinx = find_nearest(np.arange(4.00, 5.75, 0.25), logg)
    Met_sphinx = find_nearest(np.arange(-1.0, 1.25, 0.25), met)

    if Met_sphinx >= 0:
        Met_sphinx = '+' + str(Met_sphinx)
    elif Met_sphinx < 0:
        Met_sphinx = str(Met_sphinx)

    CtoO_sphinx = find_nearest([0.3, 0.5, 0.7, 0.9], CtoO)

    SPHINX_model_txt = (
            SPHINX_dir + 'Teff_' + str(Ts_sphinx) + '_logg_' + str(logg_sphinx) + '_logZ_' + str(
            Met_sphinx) + '_CtoO_' + str(CtoO_sphinx) + '_spectra.txt')

    if os.path.isfile(SPHINX_model_txt) == False: #if this is missing, try using a CtoO of 0.7
        print("MISSING SPHINX FILE - Trying CtoO=0.5")
        SPHINX_model_txt = (
                SPHINX_dir + 'Teff_' + str(Ts_sphinx) + '_logg_' + str(logg_sphinx) + '_logZ_' + str(
            Met_sphinx) + '_CtoO_0.5.txt')

    cols = ['Wavelength_um', 'Flux']

    SPHINX_model = aio.ascii.read(SPHINX_model_txt)

    for c_i, col in enumerate(SPHINX_model.colnames):
        SPHINX_model.rename_column(col, cols[c_i])

    #First row of sphinx model often has a spike for some reason - set it to the next value
    SPHINX_model['Flux'][0] = SPHINX_model['Flux'][1]

    Fstar_lambda = np.interp(wave, SPHINX_model['Wavelength_um'],
                             SPHINX_model['Flux'] / 1e6)  # W/m^3 -> W/m2um

    return Fstar_lambda

def customSPHINXmodel(wave, Teff, logg, met=0.0, CtoO = 0.7, m = 1.0):
    '''
    Custom SPHINX model to modify MIR flux of the host star
    '''
    Fstar_lambda = loadSPHINXModel(wave, Teff, logg, met, CtoO)

    wave_start = 10 #start of reinterpolated regime
    wave_end = 12 #end

    for i in range(len(wave)):
        if wave[i] > wave_end:
            Fstar_lambda[i] = Fstar_lambda[i] * m
        elif wave[i] > wave_start and wave[i] < wave_end and m < 1:
            Fstar_lambda[i] = Fstar_lambda[i] * (m + (1-m) * (wave_end - wave[i])/(wave_end-wave_start))
        elif wave[i] > wave_start and wave[i] < wave_end and m > 1:
            Fstar_lambda[i] = Fstar_lambda[i] * (m + (1-m) * (wave_end - wave[i])/(wave_end-wave_start))

    return Fstar_lambda

def loadCustommodel(wave, filename):
    stellar_model = aio.ascii.read(filename)
    stellar_model['col1'] = stellar_model['col1'] * 0.0001
    stellar_model['col2'] = stellar_model['col2'] * 10

    Fstar_lambda = np.interp(wave, stellar_model['col1'], stellar_model['col2'])

    return Fstar_lambda


def interpolateSpectrum(spectrum1, spectrum2, par1, par2, par):

    if par1 == par2:
        sp = spectrum1
    else:
        a = (par1 - par) / (par1 - par2)
        b = 1.0 - a

        sp = a * spectrum2 + b * spectrum1
    # result = []
    # for member in spectrum1:
    #     result.append(member)
    # result.append(sp)

    return sp
#wave_um, Teff, logg, met, CtoO)
def loadSPHINXModel_interpolated(wave, Teff, logg, met=0.0, CtoO = 0.7):
    '''
    generate an interpreted SPHINX model using a similar method done in pysynphot for phoenix
    '''
    Teff1 = find_nearest(np.arange(2000.0, 4100.0, 100.0), Teff+50)
    Teff2 = find_nearest(np.arange(2000.0, 4100.0, 100.0), Teff - 50)
    logg1 = find_nearest(np.arange(4.00, 5.75, 0.25), logg+0.125)
    logg2 = find_nearest(np.arange(4.00, 5.75, 0.25), logg-0.125)
    met1 = find_nearest(np.arange(-1.0, 1.25, 0.25), met+0.125)
    met2 = find_nearest(np.arange(-1.0, 1.25, 0.25), met - 0.125)
    CtoO1 = find_nearest([0.3, 0.5, 0.7, 0.9], CtoO+0.1)
    CtoO2 = find_nearest([0.3, 0.5, 0.7, 0.9], CtoO - 0.1)

    sp1=loadSPHINXModel(wave, Teff1, logg1, met1, CtoO1)
    sp2=loadSPHINXModel(wave, Teff1, logg2, met1, CtoO1)
    sp3=loadSPHINXModel(wave, Teff1, logg1, met2, CtoO1)
    sp4=loadSPHINXModel(wave, Teff1, logg2, met2, CtoO1)
    sp5=loadSPHINXModel(wave, Teff2, logg1, met1, CtoO1)
    sp6=loadSPHINXModel(wave, Teff2, logg2, met1, CtoO1)
    sp7=loadSPHINXModel(wave, Teff2, logg1, met2, CtoO1)
    sp8=loadSPHINXModel(wave, Teff2, logg2, met2, CtoO1)

    spa1 = interpolateSpectrum(sp1, sp2, logg1, logg2, logg)
    spa2 = interpolateSpectrum(sp3, sp4, logg1, logg2, logg)
    spa3 = interpolateSpectrum(sp5, sp6, logg1, logg2, logg)
    spa4 = interpolateSpectrum(sp7, sp8, logg1, logg2, logg)
    spa5 = interpolateSpectrum(spa1, spa2, met1, met2, met)
    spa6 = interpolateSpectrum(spa3, spa4, met1, met2, met)
    spa7 = interpolateSpectrum(spa5, spa6, Teff1, Teff2, Teff)

    sp11=loadSPHINXModel(wave, Teff1, logg1, met1, CtoO2)
    sp21=loadSPHINXModel(wave, Teff1, logg2, met1, CtoO2)
    sp31=loadSPHINXModel(wave, Teff1, logg1, met2, CtoO2)
    sp41=loadSPHINXModel(wave, Teff1, logg2, met2, CtoO2)
    sp51=loadSPHINXModel(wave, Teff2, logg1, met1, CtoO2)
    sp61=loadSPHINXModel(wave, Teff2, logg2, met1, CtoO2)
    sp71=loadSPHINXModel(wave, Teff2, logg1, met2, CtoO2)
    sp81=loadSPHINXModel(wave, Teff2, logg2, met2, CtoO2)

    spa11 = interpolateSpectrum(sp11, sp21, logg1, logg2, logg)
    spa21 = interpolateSpectrum(sp31, sp41, logg1, logg2, logg)
    spa31 = interpolateSpectrum(sp51, sp61, logg1, logg2, logg)
    spa41 = interpolateSpectrum(sp71, sp81, logg1, logg2, logg)
    spa51 = interpolateSpectrum(spa11, spa21, met1, met2, met)
    spa61 = interpolateSpectrum(spa31, spa41, met1, met2, met)
    spa71 = interpolateSpectrum(spa51, spa61, Teff1, Teff2, Teff)

    s_final = interpolateSpectrum(spa7, spa71, CtoO1, CtoO2, CtoO)


    # sp1=loadSPHINXModel(wave, Teff1, logg1, met1, CtoO)
    # sp2=loadSPHINXModel(wave, Teff1, logg2, met1, CtoO)
    # sp3=loadSPHINXModel(wave, Teff1, logg1, met2, CtoO)
    # sp4=loadSPHINXModel(wave, Teff1, logg2, met2, CtoO)
    # sp5=loadSPHINXModel(wave, Teff2, logg1, met1, CtoO)
    # sp6=loadSPHINXModel(wave, Teff2, logg2, met1, CtoO)
    # sp7=loadSPHINXModel(wave, Teff2, logg1, met2, CtoO)
    # sp8=loadSPHINXModel(wave, Teff2, logg2, met2, CtoO)
    #
    # spa1 = interpolateSpectrum(sp1, sp2, logg1, logg2, logg)
    # spa2 = interpolateSpectrum(sp3, sp4, logg1, logg2, logg)
    # spa3 = interpolateSpectrum(sp5, sp6, logg1, logg2, logg)
    # spa4 = interpolateSpectrum(sp7, sp8, logg1, logg2, logg)
    # spa5 = interpolateSpectrum(spa1, spa2, met1, met2, met)
    # spa6 = interpolateSpectrum(spa3, spa4, met1, met2, met)
    # spa7 = interpolateSpectrum(spa5, spa6, Teff1, Teff2, Teff)

    # oldspa = loadSPHINXModel(wave, Teff, logg, met, CtoO)

    # print(Teff, logg, met, CtoO)

    # plt.close()
    # plt.plot(wave, sp1, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, sp2, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, sp3, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, sp4, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, sp5, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, sp6, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, sp7, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, sp8, linewidth=0.5, alpha=0.5)
    # plt.plot(wave, spa7, linewidth =1)
    # plt.plot(wave, oldspa, linewidth=1, linestyle='-')
    # plt.xlim(0,5)
    # plt.savefig('guhhhh.png')
    # plt.close()
    #
    # pdb.set_trace()

    return s_final

def loadSurfaceModels_Huetal2012():

    path_albedo_table = Surface_dir+'Huetal2012/surface_albedos.txt'

    cols = ['Wavelength_m', "Basaltic", "Clay", "Feldspathic", "Fe-Oxidized", "Granitoid", "Ice-Rich", "Metal-Rich", "Ultramafic"]
    t = aio.ascii.read(path_albedo_table)

    for i, col in enumerate(t.colnames):
        t.rename_column(col, cols[i])

    return t

def loadSurfaceModels_Hammondetal2024():

    #using the interpreted albedos table results in inaccuracies in the single-scattering albedos
    #at short wavelengths (<0.3 microns) and long wavelengths (>20 microns)
    #as the range of albedos tested for each surface varied

    #higher resolution of the resulting interpretated txt matches data within bounds, however
    #thus life is good :)

    path_albedo_table = Surface_dir +'Hammondetal2024/interpreted_albedos.txt'
    t = aio.ascii.read(path_albedo_table)

    return t

def loadSurfaceModels_Paragasetal2025():

    path_albedo_table = Surface_dir +'Paragasetal2025/singlescatteringalbedos.txt'
    t = aio.ascii.read(path_albedo_table)

    return t

def loadSurfaceModels_POSEIDONclouds(filename):

    path_albedo_table = Surface_dir +'poseidon_clouds/' + filename + '.txt'
    t = aio.ascii.read(path_albedo_table)

    return t

def loadrh_Paragasetal2025(surface_model, defaultwave_um):
    path_albedo_table = Surface_dir + 'Paragasetal2025/HemisphericalReflectance.txt'
    t = aio.ascii.read(path_albedo_table)

    wave_um = np.array(t["Wavelength_m"]) * 1e6
    if surface_model == 'Dark Bare-Rock' or surface_model == None:
        r_h = np.full_like(np.array(t['Wavelength_m']), 0)
    else:
        r_h = np.array(t[surface_model])

    if defaultwave_um:
        # Paragas models are way higher resolution for no reason
        # to avoid centuries of computation, make wavelength space much smaller
        wave_um_default = np.linspace(wave_um[0], wave_um[-1], 10000)
        r_h_int = np.interp(wave_um_default, wave_um, r_h)

        #wave_um = wave_um_default
        r_h = r_h_int

    return r_h

#TODO - Add filter transmission function

# def loadFilterTransission(instr, wave_um):
#
#     F1500W_wavelength, F1500W_transmission = np.loadtxt('./instruments/JWST_MIRI.F1500W.dat', unpack=True)
#     F1280W_wavelength, F1280W_transmission = np.loadtxt('./instruments/JWST_MIRI.F1280W.dat', unpack=True)
#
#     F1500W_wavelength = F1500W_wavelength / 10000
#     F1280W_wavelength = F1280W_wavelength / 10000
#
#     F1500W_transmission = F1500W_transmission / np.max(F1500W_transmission)
#     F1500W_transmission = np.interp(wave_um, F1500W_wavelength, F1500W_transmission)
#     for i in range(len(F1500W_transmission)):
#         if wave_um[i] < F1500W_wavelength[0] or wave_um[i] > F1500W_wavelength[-1]:
#             F1500W_transmission[i] = 0
#
#     F1280W_transmission = F1280W_transmission / np.max(F1280W_transmission)
#     F1280W_transmission = np.interp(wave_um, F1280W_wavelength, F1280W_transmission)
#     for i in range(len(F1280W_transmission)):
#         if wave_um[i] < F1280W_wavelength[0] or wave_um[i] > F1280W_wavelength[-1]:
#             F1280W_transmission[i] = 0

def loadFilterTranmission(filter):
    '''
    returns filter transmission as a function of wavelength.
    '''

    #Files exist either as a .dat or a .csv. Search for both :)

    try:
        filter_wave, filter_transmission = np.loadtxt('./instruments/'+filter+'.dat', unpack=True)
    except:
        filter_wave, filter_transmission = np.loadtxt('./instruments/'+filter+'_throughput.csv', unpack=True, delimiter=',')

    return filter_wave, filter_transmission

def savepickle(obj, filename):
    """Save a pickle to a given filename.  If it can't be saved by
    pickle, return -1 -- otherwise return the file object.

    To save multiple objects in one file, use (e.g.) a dict:

       tools.savepickle(dict(a=[1,2], b='eggs'), filename)
       """

    #good = True

    f = open(filename, 'wb')
    pickle.dump(obj, f)
    f.close()

    return f


def loadpickle(filename):
    # fin = open(filename, "r")
    fin = open(filename, "rb")
    # pkl = pickle.load(fin)

    pkl = pickle.load(fin, encoding="latin1")
    fin.close()
    return pkl

def savecsv(pla_file, filename):
    #converts planet file to a csv. Currently only saves the eclipse depths and wavelength
    dataframe = {
        'wave_um': pla_file.models[0]['wave_um']
    }
    for i in range(len(pla_file.models)):
        dataframe.update({pla_file.models[i]['Name']: pla_file.models[i]['ecldepth_ppm']})

    df = pd.DataFrame(dataframe)
    df.to_csv(filename, index=False)


if __name__ == "__main__":

    all_wavelengths  = np.array([])

    surface_files = glob.glob('./surface_models/Hammondetal2024/*.txt')
    #pdb.set_trace()
    for i,surface in enumerate(surface_files):
        if 'interpreted' in surface:
            continue
        data = pd.read_csv(surface, sep='\s+', names=['Wavelength (nm)', 'w'], header=None)
        wave = data['Wavelength (nm)']/1e9 #convert to meters
        w = data['w']

        if i != 0:
            all_wavelengths = np.append(all_wavelengths, np.array(wave))
        else:
            all_wavelengths = np.array(wave)

    all_wavelengths = np.sort(np.array(list(set(all_wavelengths))))

    data_dict = {'Wavelength [m]': all_wavelengths}

    for i,surface in enumerate(surface_files):
        if 'interpreted' in surface:
            continue
        data = pd.read_csv(surface, sep='\s+', names=['Wavelength (nm)', 'w'], header=None)
        wave = data['Wavelength (nm)']/1e9 #convert to meters
        w = data['w']

        w_interp = np.interp(all_wavelengths, wave, w)

        data_dict.update({str(surface.split('_')[1].split('/')[2]): w_interp})

    pdb.set_trace()

    df = pd.DataFrame(data_dict)
#     df.to_csv('./surface_models/Hammondetal2024/interpreted_albedos.txt', sep=' ', index=False)
#
#     path_albedo_table = Surface_dir +'Paragasetal2025/HemisphericalReflectance.txt'
#     t = aio.ascii.read(path_albedo_table)
#     wave_m = t['lambda']/1e6
#     i = 13 * np.pi/180
#     mu = np.cos(i)
#
#     data_dict = {'Wavelength_m': np.array(wave_m)}
#
#     for i, col in enumerate(t.keys()):
#         if i < 2:
#             continue
#
#         w = 1 - ((1 - t[col]) / (1 + 2 * mu * t[col]))**2
#         data_dict.update({col: np.array(w)})
#
#     pdb.set_trace()
#
#     return t

