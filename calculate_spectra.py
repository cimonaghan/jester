"""
Created on Tue Mar 11 2025

@author: chris_monaghan

JESTER - Jazzy Exoplanet Surface Tool for Emissions and Reflectivity
Better title WIP

functions used to calculate the model eclipse spectra

"""
import pdb
# import modules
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

import auxillary as aux
import constants as c

# from auxbenneke import pyplanet
# import auxbenneke.radutils as rad
# import scarlet


def calcSurfaceSections(tot_sec = 180):
    #Define arrays for the surface area of the planet and the projected area from the stellar flux
    tot_sec += 1 #One element is removed from each array, so add by 1 to ensure size is maintained
    theta_array = np.linspace(0, np.pi / 2, num=tot_sec, endpoint=True)[:-1]  # Integrate over rings from theta = 0 to theta = pi/2
    dtheta_array = np.linspace(0, np.pi / 2, num=tot_sec, endpoint=True)[1:]
    Area_proj = np.pi * (np.sin(dtheta_array) ** 2 - np.sin(theta_array) ** 2)
    Area = 2 * np.pi *  (np.cos(theta_array) - np.cos(dtheta_array))

    return theta_array, Area, Area_proj

def calc_ed(a_lambda, theta):
    y = np.sqrt(1-a_lambda)
    mu = np.cos(theta)
    e_d = y * (1+2*mu)/(1+2*y*mu)
    #print(theta,e_d)
    return e_d

def calc_eh(a_lambda):
    y = np.sqrt(1 - a_lambda)
    e_h = 2*y/(1+y) * (1+1/6*((1-y)/(1+y)))
    return e_h

# def calc_ed(r_h):
#     return 1-r_h

def calc_rdh(a_lambda, theta):
    '''
    calculate directional hemispherical reflectance
    from the single scattering albedo and zenith angle
    '''

    y = np.sqrt(1 - a_lambda)
    mu = np.cos(theta) #viewing angle?!?!?!?!?!?!?!?!?!?!!?!?

    r_dh = (1 - y) / (1 + 2 * y * mu)
    #print('r', theta, r_dh)

    return r_dh

# def calc_rhd(a_lambda, theta):
#     y = np.sqrt(1 - a_lambda)
#     mu = np.cos(theta)
#
#     r_hd =

def calc_rs(a_lambda):
    '''
    calculate spherical reflectance
    from the single scattering albedo
    '''

    y = np.sqrt(1 - a_lambda)
    r_s = (1 - y) / (1 + y) * (1 - 1 / 3 * y / (1 + y))

    return r_s

def calcAb(wave_um, Fstar_lambda, a_lambda):
    '''
    calculate the Bond albedo from a given stellar flux model and single scattering albedo.
    Assumes theta=0 (1D surface)
    '''
    #ref = Fstar_lambda * (calc_rdh(a_lambda, 0))
    ref = Fstar_lambda * calc_rs(a_lambda)
    flux_tot = np.trapz(Fstar_lambda, wave_um)
    ref_tot = np.trapz(ref, wave_um)
    return ref_tot/flux_tot



def F_abs_pla_ringint(Fstar_lambda, a_lambda, aRs, theta):
    """
    Wavelength-dependent flux absorbed by the planet given the albedo spectrum,
    the star spectrum, and system parameters in SI units
    """
    #return Fstar_lambda * (1-calc_rdh(a_lambda, theta)) * (1/aRs) ** 2.
    return Fstar_lambda * (1 - calc_rdh(a_lambda, theta)) * (1 / aRs) ** 2.



# function to calculate the emitted flux from the planet given albedo spectrum and dayside temperature
def F_em_pla_ringint(wave_um, a_lambda, T_day, theta):
    """
    Wavelength-dependent flux emitted by the planet given the albedo spectrum,
    and the planet's dayside T in K
    """

    bb = BlackBody(temperature=T_day * u.K)
    # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
    return bb(wave_um * u.um).to("J/(um sr s m2)", equivalencies=u.spectral_density(wave_um * u.um)).value * (
                calc_ed(a_lambda, theta))*np.pi

#test function to solve for Tday assuming the planet re-radiates as a blackbody at each section
def find_Tring_lum(Lstar, ap, Area, Area_proj):
    T_day = ( Lstar / (c.sigmaSB * 4 * np.pi * ap**2) * (Area_proj/Area) )**(1/4)
    return T_day

# function to solve for Tday
def find_Tring(wave_um, Fstar_lambda, a_lambda, aRs, Teffstar, Area, Area_proj, theta=0):
    """
    Solves for the dayside temperature that respects energy balance
    Fstar_lambda must be in the same units as F_em_pla
    """
    # flux_abs_by_pla = F_abs_pla_ringint(Fstar_lambda, a_lambda, aRs, theta) #/(np.pi*Rp**2)
    # flux_abs_int = np.trapz(flux_abs_by_pla, wave_um)*Area_proj#*np.cos(theta)

    flux_abs_by_pla = Fstar_lambda * (calc_ed(a_lambda, theta)) * (1 / aRs) ** 2.
    flux_abs_int = np.trapz(flux_abs_by_pla, wave_um)*Area_proj

    def match_flux_abs_ring(T_day, wave_um, a_lambda, flux_abs_int, theta):
        """
        Calculates the squared difference between the flux absorbed and
        emitted by the planet
        """
        # #flux_em_by_pla = F_em_pla_ringint(wave_um, a_lambda, T_day, theta) #/(np.pi*Rp**2)
        # bb = BlackBody(temperature=T_day * u.K)
        # # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
        # # flux_em_by_pla = bb(wave_um * u.um).to("J/(um sr s m2)", equivalencies=u.spectral_density(wave_um * u.um)).value * (
        # #     1-calc_rs(a_lambda)) * np.pi
        # flux_em_by_pla = bb(wave_um * u.um).to("J/(um sr s m2)",
        #                 equivalencies=u.spectral_density(wave_um * u.um)).value# * (1-calc_rs(a_lambda))

        flux_em_by_pla = aux.PlanckFct(T_day, wave_um, InputUnit='um', OutputUnit='W/(m**2*um)', RadianceOrFlux='flux')
        flux_em_int = np.trapz(flux_em_by_pla*calc_eh(a_lambda), wave_um)* Area
        return (flux_em_int - flux_abs_int) ** 2.

    Td_guess = Teffstar * np.sqrt(1/aRs)/(1 + theta/(np.pi))
    res = minimize(match_flux_abs_ring, Td_guess, args=(wave_um, a_lambda, flux_abs_int, theta))

    T_day = res.x
    flux_em_by_pla = aux.PlanckFct(T_day, wave_um, InputUnit='um', OutputUnit='W/(m**2*um)', RadianceOrFlux='flux')
    flux_em_int = np.trapz(flux_em_by_pla * calc_eh(a_lambda), wave_um) * Area
    # print(flux_abs_int, flux_em_int, T_day, wave_um[0], wave_um[-1])
    # print()
    #print(np.trapz(F_em_pla_ringint(wave_um, a_lambda, res.x) * Area,wave_um), flux_abs_int)
    #print(res.x, match_flux_abs_ring(res.x, wave_um, a_lambda, flux_abs_int))
    #print(res.x)
    return res.x


def get_Fstar_lambda(starspec, wave_um, Teff, logg, met=0, CtoO = 0.7, m=1.0):
    if starspec == 'blackbody':
        Fstar_lambda = aux.loadBlackBodyModel(wave_um, Teff) * m
    elif starspec == 'phoenix':
        Fstar_lambda = aux.loadPhoenixModel(wave_um, Teff, logg, met) * m
    elif starspec == 'sphinx':
        Fstar_lambda = aux.loadSPHINXModel(wave_um, Teff, logg, met, CtoO) * m
    elif starspec == 'sphinx_interpolated':
        Fstar_lambda = aux.loadSPHINXModel_interpolated(wave_um, Teff, logg, met, CtoO)
    elif starspec == 'sphinx_custom':
        Fstar_lambda = aux.customSPHINXmodel(wave_um, Teff, logg, met, CtoO, m)
    #TODO - add custom stellar spectrum!
    else:
        Fstar_lambda = aux.loadCustommodel(wave_um, starspec)
        # print('Unknown Stellar Spec type! Switching to blackbody')
        # Fstar_lambda = aux.loadBlackBodyModel(wave_um, Teff)
    return Fstar_lambda

def get_surface_model(surface_library, surface_model = 'Dark Bare-Rock', return_table = False,
                      defaultwave_um = False):
    #retrieve surface model from a library and return wave_um and single scattering albedo
    if surface_library == 'Clouds':
        t = aux.loadSurfaceModels_POSEIDONclouds(surface_model)
        wave_um = np.array(t["wave_um"])
        a_lambda = np.array(t['w'])
    else:
        if surface_library == 'Hu':
            t = aux.loadSurfaceModels_Huetal2012()
        elif surface_library == 'Hammond':
            t = aux.loadSurfaceModels_Hammondetal2024()
        elif surface_library == 'Paragas':
            t = aux.loadSurfaceModels_Paragasetal2025()
        else:
            raise ValueError("Unknown Surface Library!!!")

        #wave_m = np.array(t["Wavelength_m"])
        wave_um = np.array(t["Wavelength_m"]) * 1e6
        if surface_model == 'Dark Bare-Rock' or surface_model == None:
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0)
        elif surface_model == 'Uniform_0.1':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.1)
        elif surface_model == 'Uniform_0.2':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.2)
        elif surface_model == 'Uniform_0.3':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.3)
        elif surface_model == 'Uniform_0.4':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.4)
        elif surface_model == 'Uniform_0.5':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.5)
        elif surface_model == 'Uniform_0.6':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.6)
        elif surface_model == 'Uniform_0.7':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.7)
        elif surface_model == 'Uniform_0.8':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.8)
        elif surface_model == 'Uniform_0.9':
            a_lambda = np.full_like(np.array(t['Wavelength_m']), 0.9)
        else:
            a_lambda = np.array(t[surface_model])

    if defaultwave_um:
        #Paragas models are way higher resolution for no reason
        #to avoid centuries of computation, make wavelength space much smaller
        wave_um_default = np.linspace(wave_um[0], wave_um[-1], 10000)
        a_lambda_int = np.interp(wave_um_default, wave_um, a_lambda)

        wave_um = wave_um_default
        a_lambda = a_lambda_int

    if return_table == True:
        return t
    else:
        return wave_um, a_lambda


def calc_emission_ringint(params, wave_um, a_lambda, r_h, Fstar_lambda, tot_sec = 20, calc_method='Hammond', Lstar_mod = 0):
    """
    Compute the thermal emission or reflected light spectrum from a section on the planet.
    "Ring model" can be used to estimate the temperature gradient across the surface and sum over the
    individual emission/reflection from each section.

    Otherwise, for a basic model, a single value for the Area and Area_proj can be utilized instead

    a_lambda = single scattering albedo -> convert to r_dh and r_s for emissivity
    """

    #TODO - add models from Fortin et al. 2024. These are temperature dependent! Add capability for
    # nonuniform emissivity! One way to do this could be to turn 1D a_lambda into 2D and iterating
    # over a_lambda[i] instead of a_lambda

    theta, Area, Area_proj = calcSurfaceSections(tot_sec)
    #Area does not multiply by Rp**2, and is instead an angular area.

    T_day_array = np.zeros_like(theta)

    # flux_thermal = []
    # flux_reflected = []
    # flux_tot = []

    # if Lstar_mod != 0: #calculate comparison T_day using bolometric luminosity
    #
    #     #NOTE - ONLY WORKS FOR UNIFORM EMISSIVITY OF 1 AND NO REFLECTIVITY
    #     #Currently used to generate 55 Cnc e models with custom stellar flux
    #     T_day_lum_array = find_Tring_lum(Lstar_mod, params['ap'], Area, Area_proj)
    #
    #     #pdb.set_trace()
    #
    #     for i in range(len(Area)):
    #         bb = BlackBody(temperature=T_day_lum_array[i] * u.K)
    #         # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
    #         flux_em_thermal = np.pi * bb(wave_um * u.um).to("J/(um sr s m2)",
    #                                                         equivalencies=u.spectral_density(wave_um * u.um)).value
    #         flux_em_reflected = np.zeros_like(flux_em_thermal)
    #
    #         spec = flux_em_thermal + flux_em_reflected
    #
    #         T_day_array[i] = T_day_lum_array[i]
    #
    #         if i == 0:
    #             flux_em_thermal_array = flux_em_thermal * Area_proj[i] / (np.pi)
    #             flux_em_reflected_array = flux_em_reflected * Area_proj[i] / (np.pi)
    #             flux_em_tot_array = spec * Area_proj[i] / (np.pi)
    #         else:
    #             flux_em_thermal_array = np.vstack((flux_em_thermal_array,
    #                                                flux_em_thermal * Area_proj[i] / (np.pi)))
    #             flux_em_reflected_array = np.vstack((flux_em_reflected_array,
    #                                                  flux_em_reflected * Area_proj[i] / (np.pi)))
    #             flux_em_tot_array = np.vstack((flux_em_tot_array,
    #                                            spec * Area_proj[i] / (np.pi)))
    #     return flux_em_tot_array, flux_em_reflected_array, flux_em_thermal_array, T_day_array, theta



    for i in range(len(Area)):
        #pdb.set_trace()
        if calc_method == 'Paragas':
            T_day = find_Tring(wave_um, Fstar_lambda, a_lambda, params['aRs'], params['Teffstar'], Area[i], Area_proj[i], theta[i])
            #flux_em_thermal = F_em_pla_ringint(wave_um, a_lambda, T_day, theta[i]) #* Area / (np.pi * pla.Rp ** 2)
            bb = BlackBody(temperature=T_day * u.K)
            # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
            flux_em_thermal = np.pi * bb(wave_um * u.um).to("J/(um sr s m2)",
                            equivalencies=u.spectral_density(wave_um * u.um)).value * (
                            calc_ed(a_lambda, theta[i]))


            flux_em_reflected = Fstar_lambda * (calc_rdh(a_lambda, theta[i])) * (1/params['aRs']) ** 2. #* Area_proj / (np.pi * pla.Rp ** 2)
        else:
            T_day = find_Tring(wave_um, Fstar_lambda, a_lambda, params['aRs'], params['Teffstar'], Area[i],
                               Area_proj[i], theta[i])
            #flux_em_thermal = F_em_pla_ringint(wave_um, a_lambda, T_day, theta[i])  # * Area / (np.pi * pla.Rp ** 2)
            bb = BlackBody(temperature=T_day * u.K)
            # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
            flux_em_thermal = np.pi * bb(wave_um * u.um).to("J/(um sr s m2)",
                            equivalencies=u.spectral_density(wave_um * u.um)).value * (
                            calc_ed(a_lambda, theta[i]))
            flux_em_reflected = Fstar_lambda * (calc_rdh(a_lambda, theta[i])) * (
                        1 / params['aRs']) ** 2.  # * Area_proj / (np.pi * pla.Rp ** 2)

        spec = flux_em_thermal + flux_em_reflected

        T_day_array[i] = T_day

        if i == 0:
            flux_em_thermal_array = flux_em_thermal * Area_proj[i] / (np.pi)
            flux_em_reflected_array = flux_em_reflected * Area_proj[i] / (np.pi)
            flux_em_tot_array = spec * Area_proj[i] / (np.pi)
        else:
            flux_em_thermal_array = np.vstack( (flux_em_thermal_array,
                                               flux_em_thermal * Area_proj[i] / (np.pi)))
            flux_em_reflected_array = np.vstack((flux_em_reflected_array,
                flux_em_reflected * Area_proj[i] / (np.pi)))
            flux_em_tot_array = np.vstack((flux_em_tot_array,
                                          spec * Area_proj[i] / (np.pi)))

        # flux_thermal += flux_em_thermal
        # flux_reflected += flux_em_reflected
        # flux_tot += spec

    #sum over axis=0 to get the spectra over the entire space in W/um


    return flux_em_tot_array, flux_em_reflected_array, flux_em_thermal_array, T_day_array, theta



def calc_emission_ringint_split(params, wave_um, a_lambda_inner, a_lambda_outer, r_h, Fstar_lambda, tot_sec = 20, calc_method='Hammond', Lstar_mod = 0, split_theta=30*np.pi/180):
    """
        same as regular calculator, but assumes two separate surfaces or clouds

    """

    theta, Area, Area_proj = calcSurfaceSections(tot_sec)
    #Area does not multiply by Rp**2, and is instead an angular area.

    T_day_array = np.zeros_like(theta)
    #print(split_theta)

    for i in range(len(Area)):

        if theta[i] < split_theta:
            a_lambda = np.copy(a_lambda_inner)
        else:
            a_lambda = np.copy(a_lambda_outer)
        #pdb.set_trace()

        T_day = find_Tring(wave_um, Fstar_lambda, a_lambda, params['aRs'], params['Teffstar'], Area[i],
                           Area_proj[i], theta[i])
        #flux_em_thermal = F_em_pla_ringint(wave_um, a_lambda, T_day, theta[i])  # * Area / (np.pi * pla.Rp ** 2)
        bb = BlackBody(temperature=T_day * u.K)
        # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
        flux_em_thermal = np.pi * bb(wave_um * u.um).to("J/(um sr s m2)",
                        equivalencies=u.spectral_density(wave_um * u.um)).value * (
                        calc_ed(a_lambda, theta[i]))
        flux_em_reflected = Fstar_lambda * (calc_rdh(a_lambda, theta[i])) * (
                    1 / params['aRs']) ** 2.  # * Area_proj / (np.pi * pla.Rp ** 2)

        spec = flux_em_thermal + flux_em_reflected

        T_day_array[i] = T_day

        if i == 0:
            flux_em_thermal_array = flux_em_thermal * Area_proj[i] / (np.pi)
            flux_em_reflected_array = flux_em_reflected * Area_proj[i] / (np.pi)
            flux_em_tot_array = spec * Area_proj[i] / (np.pi)
        else:
            flux_em_thermal_array = np.vstack( (flux_em_thermal_array,
                                               flux_em_thermal * Area_proj[i] / (np.pi)))
            flux_em_reflected_array = np.vstack((flux_em_reflected_array,
                flux_em_reflected * Area_proj[i] / (np.pi)))
            flux_em_tot_array = np.vstack((flux_em_tot_array,
                                          spec * Area_proj[i] / (np.pi)))

        # flux_thermal += flux_em_thermal
        # flux_reflected += flux_em_reflected
        # flux_tot += spec

    #sum over axis=0 to get the spectra over the entire space in W/um


    return flux_em_tot_array, flux_em_reflected_array, flux_em_thermal_array, T_day_array, theta


def calc_emission_uniform_temp(params, wave_um, a_lambda, Fstar_lambda, T='energy_balance', Ab = 0):
    '''
    Calculate the emission spectra assuming a uniform dayside temperature.
    This doesn't separate the dayside into a number of rings
    And instead has modularity to temperature, a_lambda, and Ab
    '''

    #TODO - Add function to calculate Ab from a list of single scattering albedos and a stellar spectrum
    #Calculation from hemispherical reflectance can be found in hammond et al.
    #Conversion can be found in the data products

    if T == 'eq' or  T == 'equilibrium':
        T_day = params['Teffstar'] * np.sqrt(1/2) * np.sqrt(1/params['aRs']) * (1-Ab)**(1/4)
    elif T == 'max' or T == 'hansen': #use hansen calculation for 0 heat redistribution
        T_day = params['Teffstar'] * np.sqrt(1/params['aRs']) * (2/3)**(1/4) * (1-Ab)**(1/4)
    elif T == 'energy_balance':
        #solve for the energy balance as done before
        T_day = find_Tring(wave_um, Fstar_lambda, a_lambda, params['aRs'],
                       params['Teffstar'], 2 * np.pi, np.pi)

        # wave_um, Fstar_lambda, a_lambda, aRs, Teffstar, Area, Area_proj, theta
    else: #T is hopefully a number in this case
        T_day = T

    #flux_em_thermal = F_em_pla_ringint(wave_um, a_lambda, T_day, 0)  # * Area / (np.pi * pla.Rp ** 2)
    bb = BlackBody(temperature=T_day * u.K)
    # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
    flux_em_thermal = np.pi * bb(wave_um * u.um).to("J/(um sr s m2)",
                                                    equivalencies=u.spectral_density(wave_um * u.um)).value * (
                          calc_ed(a_lambda, 0))
    flux_em_reflected = Fstar_lambda * (calc_rdh(a_lambda, 0)) * (1/params['aRs']) ** 2.  # * Area_proj / (np.pi * pla.Rp ** 2)

    spec = flux_em_thermal + flux_em_reflected


    flux_em_thermal_array = flux_em_thermal
    flux_em_reflected_array = flux_em_reflected
    flux_em_tot_array = spec

    return flux_em_tot_array, flux_em_reflected_array, flux_em_thermal_array, T_day


def calcTb(wave_um, spec_tot):
    #calculate the brightness temperature as a function of wavelength
    #from the spec_tot of the planet
    wave_m = wave_um / 1e6
    Tb = c.h * c.c / (c.kBoltz * wave_m) * 1 / np.log(
        np.pi * 2 * c.h * c.c**2 / (wave_m ** 5 * spec_tot * 1e6) + 1
    )
    return Tb

def calcInstrDepth(filter, wave_um, spec_tot, Fstar_lambda, RpRs, return_ph_flux = False,
                   bin_range = None, return_eff = False):
    '''
    Calculate the WLC eclipse depth measured from a filter bandpass throughput
    Converts the planet and stellar flux into a photon flux before integrating over the bandpass.
    filter - name of filter to use
    wave_um - wavelength array in microns
    spec_tot - surface flux density of the planet's dayside
    Fstar_lambda - surface flux density of the star
    RpRs - Rp/Rs
    return_ph_flux - whether to return the planet/star photon flux in each bandpass
    bin_range - specify wavelengths to include. In the array form [min, max].
                the filter transmission will be modified such that anything below min or above max is ignored.

    '''


    filter_wave, filter_transmission = aux.loadFilterTranmission(filter)
    filter_wave = filter_wave/1e4 #convert from angstrom to micron

    #normalize the transmission
    filter_transmission = filter_transmission / np.max(filter_transmission)
    filter_transmission = np.interp(wave_um, filter_wave, filter_transmission)

    #bin_range specifies a specific region of the bandpass to analyze
    if bin_range != None:
        for i in range(len(filter_transmission)):
            if wave_um[i] < bin_range[0] or wave_um[i] > bin_range[1]:
                filter_transmission[i] = 0
    else:
        for i in range(len(filter_transmission)):
            if wave_um[i] < filter_wave[0] or wave_um[i] > filter_wave[-1]:
                filter_transmission[i] = 0

    st_photon_flux = np.trapz(Fstar_lambda * filter_transmission * wave_um / (c.h * c.c), wave_um)
    pl_photon_flux = np.trapz(spec_tot * filter_transmission * wave_um / (c.h * c.c), wave_um)
    #pl_photon_flux_per_micron = spec_tot * filter_transmission * wave_um / (c.h * c.c)
    instr_ecldepth = RpRs**2 * pl_photon_flux / st_photon_flux * 1e6 #ppm

    if return_ph_flux:
        return instr_ecldepth, pl_photon_flux, st_photon_flux #returns photon flux density per m^2
    return instr_ecldepth

def calcTbfromEclDepth(ecldepth, filter, wave_um, Fstar_lambda, RpRs, Td_guess = 1000, bin_range = None):
    '''
    Calculate the brightness temperature using the eclipse depth measured in a filter bandpass
    '''

    filter_wave, filter_transmission = aux.loadFilterTranmission(filter)
    filter_wave = filter_wave/1e4 #convert from angstrom to micron

    #pdb.set_trace()

    #normalize the transmission
    filter_transmission = filter_transmission / np.max(filter_transmission)
    filter_transmission = np.interp(wave_um, filter_wave, filter_transmission)

    #bin_range specifies a specific region of the bandpass to analyze
    if bin_range != None:
        for i in range(len(filter_transmission)):
            if wave_um[i] < bin_range[0] or wave_um[i] > bin_range[1]:
                filter_transmission[i] = 0
    else:
        for i in range(len(filter_transmission)):
            if wave_um[i] < filter_wave[0] or wave_um[i] > filter_wave[-1]:
                filter_transmission[i] = 0

    def find_Tb(T_day, ecldepth, wave_um, Fstar_lambda, RpRs, filter_transmission):
        """
        Calculates the squared difference between calculated eclipse depth and the measured eclipse depth
        """
        bb = BlackBody(temperature=T_day * u.K)
        # return np.pi * bb(wave_um * u.um).value * (1. - a_lambda)
        spec_tot = np.pi * bb(wave_um * u.um).to("J/(um sr s m2)", equivalencies=u.spectral_density(wave_um * u.um)).value

        st_photon_flux = np.trapz(Fstar_lambda * filter_transmission * wave_um / (c.h * c.c), wave_um)
        pl_photon_flux = np.trapz(spec_tot * filter_transmission * wave_um / (c.h * c.c), wave_um)
        instr_ecldepth = RpRs**2 * pl_photon_flux / st_photon_flux * 1e6

        return (instr_ecldepth - ecldepth) ** 2.

    res = minimize(find_Tb, Td_guess, args=(ecldepth, wave_um, Fstar_lambda, RpRs, filter_transmission))
    return res.x


def calcStellarFlux(filter, wave_um, Fstar_lambda, Rstar, dist, lambda_c = 15):
    '''

    Parameters
    ----------
    filter - Exact filter name saved in the filter directory
    wave_um - wavelength array [um]
    Fstar_lambda - array for the stellar flux density as a function of wavelength  [W/m2 um]
    Rstar - Stellar radius [m]
    dist - distance to the star [m]
    lambda_c - central (or effective?) wavelength of the bandpass in microns

    Returns
    -------
    Absolute calibrated flux of the host star multiplied by the bandpass width in mJy * um
    -> MUST DIVIDE BY THE FILTER BANDPASS WIDTH!
    Example: the width of the F1500W filter is 2.92 microns. Divide the returned value by 2.92
    to calculate the absolute calibrated flux.
    '''
    filter_wave, filter_transmission = aux.loadFilterTranmission(filter)
    filter_wave = filter_wave / 1e4  # convert from angstrom to micron

    # normalize the transmission
    filter_transmission = filter_transmission / np.max(filter_transmission)
    filter_transmission = np.interp(wave_um, filter_wave, filter_transmission)

    # bin_range specifies a specific region of the bandpass to analyze

    for i in range(len(filter_transmission)):
        if wave_um[i] < filter_wave[0] or wave_um[i] > filter_wave[-1]:
            filter_transmission[i] = 0

    st_flux = 4*np.pi*Rstar**2 * Fstar_lambda / (4 * np.pi * dist**2)
    st_flux = st_flux * lambda_c ** 2 / ( c.cLight * 10**6) * 1 / (10 ** (-29)) #now in mJy

    return np.trapz(st_flux*filter_transmission, wave_um)

    # st_flux = Rstar**2  * np.trapz(Fstar_lambda * filter_transmission) / (4 * dist**2)
    #
    # return st_flux

    #st_photon_flux = np.trapz(Fstar_lambda * filter_transmission * wave_um / (c.h * c.c), wave_um)

def calcStellarLuminosity(wave_um, Fstar_lambda, Rstar):
    Lstar = np.trapz(Fstar_lambda, wave_um) * 4 * np.pi * Rstar ** 2
    return Lstar

# def calcTbfromEclDepth(wave_um, ecldepth):
#     #calculate the brightness temperature as a function of wavelength
#     #from the spec_tot of the planet
#     wave_m = wave_um / 1e6
#     Tb = c.h * c.c / (c.kBoltz * wave_m) * 1 / np.log(
#         np.pi * 2 * c.h * c.c**2 / (wave_m ** 5 * spec_tot * 1e6) + 1
#     )
#     return Tb
