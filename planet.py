"""
Created on Tue Mar 11 2025

@author: chris_monaghan

JESTER - Jazzy Exoplanet Surface Tool for Emissions and Reflectivity
Better title WIP

creates a planet class used to store model spectra in a pickle file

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
import os

import auxillary as aux
import calculate_spectra as calc
import constants as c
import plottingTools as plot

class planet(object):

    def __init__(self, params=None, results_direc=None, plaNameInDirec = True):
        self.params = params
        '''
        Required Parameters: RpRs (Rp/Rstar), aRs (ap/Rs), Lstar
        Rs (Rstar, still investigating)
        and parameters for SED (Tstar, logg, metalicity, C/O)
        '''

        # if 'RpRs' not in params:
        #     params.update({
        #         'RpRs', params['Rp']/params['Rstar']
        #     })
        #
        #
        #
        # if 'aRs' not in params:
        #     params.update({
        #         'aRs', params['ap']/params['Rstar']
        #     })

        if 'aRs' not in params.keys():
            self.params['aRs'] = params['ap'] / self.params['Rstar']

        # pdb.set_trace()

        self.name = params['Name']

        self.models = np.array([]) #Keeps track of models

        if plaNameInDirec:
            self.results_directory = results_direc + self.name + '/'
        else:
            self.results_directory = results_direc

    # def __init__(self,params, name='',filename='',basedirec='../JESTER_results/'):
    #     self.params = params #stores the planet's parameters
    #     self.name = params['Name']
    #     self.filename = filename
    #     self.basedirec = basedirec

    def runsurfaceModel(self, name=None, temp_model = 'gradient', surface_library='Hu',
                        surface_model='Dark Bare-Rock', stellar_model='blackbody',
                        tot_sec = 20, overwrite_params=None, modelColor = None,
                        st_offset_multiplier = 1, waveStart = 0.1, waveEnd = 50, albedoInterpolate = 'Extend',
                        scaletoLstar = False, m = 1, defaultwave_um = False,
                        calc_method = 'Hammond', outer_library = 'Clouds', outer_model = None, split_theta = 30*np.pi/180):

        '''
        calc_method - defines which equations to use to calculate the energy balance
        'Hammond' converts a_lambda to spherical and directional hemispherical reflectance, and works for all models with a_lambda
        'Paragas' calculates the energy balance using directional and hemispherical emissivity. Only works for paragas models
        '''

        if name is None:
            if temp_model != 'gradient':
                model_name = surface_model + '_' + stellar_model + '_' + str(temp_model)
            elif stellar_model not in ['sphinx', 'phoenix', 'blackbody']:
                model_name = surface_model
            else:
                model_name = surface_model + '_' + stellar_model
        else:
            model_name = name
        model_params = self.params

        #print('Running surface model for ' + model_name)

        #overwrite_params can be used to use different parameters than initialized for the planet object
        #useful for testing different stellar CtoO, metallicity, etc.

        if overwrite_params != None:
            for key in overwrite_params.keys():
                model_params[key] = overwrite_params[key]

        surface_library = surface_library
        surface_model = surface_model
        stellar_model = stellar_model

        # Retrieve surface model:
        wave_um, a_lambda = calc.get_surface_model(surface_library, surface_model,
                                                   defaultwave_um=defaultwave_um)

        if outer_model != None:
            wave_um2, a_lambda2 = calc.get_surface_model(outer_library, outer_model,
                                                   defaultwave_um=defaultwave_um)
            a_lambda2 = np.interp(wave_um, wave_um2, a_lambda2)
        else:
            a_lambda2 = np.zeros_like(a_lambda)

        #pdb.set_trace()

        if calc_method == 'Paragas':
            r_h = aux.loadrh_Paragasetal2025(surface_model, defaultwave_um=defaultwave_um)
        else:
            r_h = np.zeros_like(a_lambda)

        #CHANGE WAVELENGTH AXIS AND INTERPOLATE MISSING REGIONS
        if waveStart < wave_um[0]:
            if waveStart < 1e-8:
                waveStart = 1e-8
            waveExtend = np.linspace(waveStart, wave_um[0], num = int(len(wave_um) * (
                    wave_um[0]-waveStart) / wave_um[-1]), endpoint=False)
            if albedoInterpolate == 'None' or albedoInterpolate == 0: #Assume 0 albedo in extended range
                aExtend = np.full_like(waveExtend, 0.0)
                aExtend2 = np.full_like(waveExtend, 0.0)
                r_hExtend = np.full_like(waveExtend, 0.0)
            elif albedoInterpolate == 1:
                aExtend = np.full_like(waveExtend, 1.0)
                aExtend2 = np.full_like(waveExtend, 1.0)
                r_hExtend = np.full_like(waveExtend, 1.0)
            elif albedoInterpolate == 'Mean':
                aExtend = np.full_like(waveExtend, np.mean(a_lambda))
                aExtend2 = np.full_like(waveExtend, np.mean(a_lambda2))
                r_hExtend = np.full_like(waveExtend, np.mean(r_h))
            else: #take last value a_lambda
                aExtend = np.full_like(waveExtend, a_lambda[0])
                aExtend2 = np.full_like(waveExtend, a_lambda2[0])
                r_hExtend = np.full_like(waveExtend, r_h[0])

            wave_um = np.concatenate((waveExtend, wave_um))
            a_lambda = np.concatenate((aExtend, a_lambda))
            a_lambda2 = np.concatenate((aExtend2, a_lambda2))
            r_h = np.concatenate((r_hExtend, r_h))

        if waveEnd > wave_um[-1]:
            waveExtend = np.linspace(wave_um[-1] + (wave_um[-1] - wave_um[-2]),
                                   waveEnd, num = int(len(wave_um) * waveEnd / wave_um[-1]))
            if albedoInterpolate == 'None' or albedoInterpolate == 0: #Assume 0 albedo in extended range
                aExtend = np.full_like(waveExtend, 0.0)
                aExtend2 = np.full_like(waveExtend, 0.0)
                r_hExtend = np.full_like(waveExtend, 0.0)
            elif albedoInterpolate == 1:
                aExtend = np.full_like(waveExtend, 1.0)
                aExtend2 = np.full_like(waveExtend, 1.0)
                r_hExtend = np.full_like(waveExtend, 1.0)
            elif albedoInterpolate == 'Mean':
                aExtend = np.full_like(waveExtend, np.mean(a_lambda))
                aExtend2 = np.full_like(waveExtend, np.mean(a_lambda2))
                r_hExtend = np.full_like(waveExtend, np.mean(r_h))
            else: #take last value a_lambda
                aExtend = np.full_like(waveExtend, a_lambda[-1])
                aExtend2 = np.full_like(waveExtend, a_lambda2[-1])
                r_hExtend = np.full_like(waveExtend, r_h[-1])

            wave_um = np.concatenate((wave_um, waveExtend))
            a_lambda = np.concatenate((a_lambda, aExtend))
            a_lambda2 = np.concatenate((a_lambda2, aExtend2))
            r_h = np.concatenate((r_h, r_hExtend))

        # Retrieve stellar spectrum #(starspec, wave_um, Teff, logg, met=0, CtoO = 0.5)



        Fstar_lambda = calc.get_Fstar_lambda(stellar_model, wave_um, model_params['Teffstar'],
                                                  model_params['logg'], model_params['st_met'], model_params['CtoO'], m)

        if scaletoLstar:
            #calculate the luminosity of the model from Fstar_lambda and compare to the luminosity in model_params
            Lmodel = calc.calcStellarLuminosity(wave_um, Fstar_lambda, model_params['Rstar'])
            Lscale = model_params['Lstar'] / Lmodel
            Fstar_lambda = Fstar_lambda * Lscale

        #st_offset_multiplier scales the model based on a predetermined constant
        Fstar_lambda_scaled = Fstar_lambda * st_offset_multiplier

        # Calculate surface model from ring integration

        if temp_model == 'gradient':

            # if model_params['Lstar']>0:
            #     spec_tot_array, spec_reflected_array, spec_thermal_array, T_array, theta = (
            #     calc.calc_emission_ringint(model_params, wave_um, a_lambda, r_h, Fstar_lambda, tot_sec, calc_method, model_params['Lstar']))

            #else:
            if outer_model != None:
                spec_tot_array, spec_reflected_array, spec_thermal_array, T_array, theta = (
                    calc.calc_emission_ringint_split(model_params, wave_um, a_lambda, a_lambda2, r_h, Fstar_lambda, tot_sec,
                                               calc_method, split_theta=split_theta))

            else:

                spec_tot_array, spec_reflected_array, spec_thermal_array, T_array, theta = (
                calc.calc_emission_ringint(model_params, wave_um, a_lambda, r_h, Fstar_lambda, tot_sec, calc_method))

            #the arrays returned are over the integrated rings - sum over axis 0 to get the
            #overall thermal and reflected spectra across the entire projected area

            if tot_sec == 1:
                spec_tot = np.copy(spec_tot_array)
                spec_reflected = np.copy(spec_reflected_array)
                spec_thermal = np.copy(spec_thermal_array)
            else:
                spec_tot = np.sum(spec_tot_array, axis=0)
                spec_reflected = np.sum(spec_reflected_array, axis=0)
                spec_thermal = np.sum(spec_thermal_array, axis=0)

            if st_offset_multiplier != 1:
                ecldepth_ppm = spec_tot / Fstar_lambda_scaled * model_params['RpRs']**2 * 1e6
            else:
                ecldepth_ppm = spec_tot / Fstar_lambda * model_params['RpRs']**2 * 1e6
            #ecldepth_ppm = spec_tot / Fstar_lambda /( np.pi * self.params['Rstar'] ** 2) * 1e6

            #save results to a dict file and then to the object file.

            #pdb.set_trace()

            model = {
                "Name": model_name, #name for your model
                'Model_params': model_params,
                'Temp_model': temp_model,
                'Surface_library': surface_library,
                'Surface_model': surface_model,
                'Stellar_model': stellar_model,
                'wave_um': wave_um,
                'a_lambda': a_lambda,
                'Fstar_lambda': Fstar_lambda,
                'ecldepth_ppm': ecldepth_ppm,
                'spec_tot': spec_tot,
                'spec_reflected': spec_reflected,
                'spec_thermal': spec_thermal,
                'T_array': T_array,
                'theta': theta,
                'spec_tot_array': spec_tot_array,
                'spec_reflected_array': spec_reflected_array,
                'spec_thermal_array': spec_thermal_array,
                'color': modelColor,
                'Fstar_lambda_scaled': Fstar_lambda_scaled,
            }
            #pdb.set_trace()

        else: #use uniform temperature model

            #temp_model can be a number for the dayside temperature or one of the following strings:
            #'eq' / 'equilibrium' calculates the equilibrium temperature of the planet using the provided parameters
            #'max' / 'hansen' calculates the maximum dayside of the planet using the provided Ab value assuming no heat redistribution
            #'energy' or anything else calculates the temperature of the planet from the energy budget equation using a_lambda

            Ab = calc.calcAb(wave_um, Fstar_lambda, a_lambda)

            spec_tot, spec_reflected, spec_thermal, T_day = (
                calc.calc_emission_uniform_temp(model_params, wave_um, a_lambda, Fstar_lambda,
                                                T=temp_model,Ab=Ab))

            ecldepth_ppm = spec_tot / Fstar_lambda * model_params['RpRs']**2 * 1e6

            # save results to a dict file and then to the object file.

            model = {
                "Name": model_name,  # name for your model
                'Model_params': model_params,
                'Temp_model': temp_model,
                'Surface_library': surface_library,
                'Surface_model': surface_model,
                'Stellar_model': stellar_model,
                'wave_um': wave_um,
                'a_lambda': a_lambda,
                'Fstar_lambda': Fstar_lambda,
                'ecldepth_ppm': ecldepth_ppm,
                'spec_tot': spec_tot,
                'spec_reflected': spec_reflected,
                'spec_thermal': spec_thermal,
                'T_day': T_day,
                'Ab': Ab,
                'color': modelColor
            }



        #thisdict.update({"color": "red"})

        Tb = calc.calcTb(wave_um, spec_tot)

        model.update({'Tb': Tb})

        F1500W_depth = calc.calcInstrDepth('JWST_MIRI_F1500W', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])

        F1280W_depth = calc.calcInstrDepth('JWST_MIRI_F1280W', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])

        LRS_depth = calc.calcInstrDepth('JWST_MIRI_LRS', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])

        G395H_NRS1_depth = calc.calcInstrDepth('JWST_NIRSpec_G395H_NRS1', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])
        G395H_NRS2_depth = calc.calcInstrDepth('JWST_NIRSpec_G395H_NRS2', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])

        G395M_depth = calc.calcInstrDepth('JWST_NIRSpec_G395M', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])#, bin_range=[3.1, 5.14])

        F444W_depth = calc.calcInstrDepth('JWST_NIRCam_F444W', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])
        F212N_depth = calc.calcInstrDepth('JWST_NIRCam_F212N', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])
        Spitzer_Ch1_depth = calc.calcInstrDepth('Spitzer_IRAC_Ch1', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])
        Spitzer_Ch2_depth = calc.calcInstrDepth('Spitzer_IRAC_Ch2', wave_um,
                                           spec_tot, Fstar_lambda, model_params['RpRs'])

        model.update({'F1500W_depth': F1500W_depth,
                      'F1280W_depth': F1280W_depth,
                      'LRS_depth': LRS_depth,
                      'G395H_NRS1_depth': G395H_NRS1_depth,
                      'G395H_NRS2_depth': G395H_NRS2_depth,
                      'G395M_depth': G395M_depth,
                      'F444W_depth': F444W_depth,
                      'F212N_depth': F212N_depth,
                      'Spitzer_Ch1_depth': Spitzer_Ch1_depth,
                      'Spitzer_Ch2_depth': Spitzer_Ch2_depth
                      })




        self.models = np.append(self.models, model)

        #print(model_name, 'complete!')

    def copyModel(self, model):
        self.models = np.append(self.models, model)


    def plotEclipseSpectra(self, ax=None, resPower=5, xlim=None, ylim=None,
                           figsize = (10,6), save=False, plotFrom=None, plotOnly=None,
                           filename = None, customplotOrder = False, fontsize=8):
        '''
        Plot eclipse spectra for all surface models saved in the planet object
        '''

        plotAllModels = True
        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
            ax.set_ylabel(r'Eclipse Depth [ppm]')
            ax.set_xlim(xlim)
            if ylim != None:
                ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False


        if customplotOrder == False:
            for i, model in enumerate(self.models):

                if plotAllModels == False:
                    if model[plotFrom] in plotOnly:
                        x = model['wave_um'][l:-l]
                        y = convolve(model['ecldepth_ppm'], kernel)[l:-l]

                        ax.plot(x, y, label=model['Name'],
                                color=plot.defaultColors(model['Surface_model'], model['color']),
                                alpha=plot.defaultAlpha(model['Stellar_model']),
                                linestyle=plot.defaultLineStyles(model['Temp_model']))


                else:

                    x = model['wave_um'][l:-l]
                    y = convolve(model['ecldepth_ppm'], kernel)[l:-l]

                    #pdb.set_trace()

                    ax.plot(x, y, label=model['Name'],
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            alpha=plot.defaultAlpha(model['Stellar_model']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            ax.legend(fontsize=fontsize)
        else:

            for i in customplotOrder:
                if i < 0:
                    continue
                model = self.models[i]

                if plotAllModels == False:
                    if model[plotFrom] in plotOnly:
                        x = model['wave_um'][l:-l]
                        y = convolve(model['ecldepth_ppm'], kernel)[l:-l]

                        ax.plot(x, y, label=model['Name'],
                                color=plot.defaultColors(model['Surface_model'], model['color']),
                                alpha=plot.defaultAlpha(model['Stellar_model']),
                                linestyle=plot.defaultLineStyles(model['Temp_model']))


                else:

                    x = model['wave_um'][l:-l]
                    y = convolve(model['ecldepth_ppm'], kernel)[l:-l]

                    # pdb.set_trace()

                    ax.plot(x, y, label=model['Name'],
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            alpha=plot.defaultAlpha(model['Stellar_model']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            ax.legend(fontsize=fontsize)


        if save and fig is not None:
            fig.tight_layout()
            if filename == None:
                fig.savefig(self.results_directory+self.name+'_eclSpectra.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig,ax
        else:
            return ax

            # plot.plotEclipseSpectrum(model['wave_um'], model['ecldepth_ppm'],
            #                          label = model['Name'], ax=ax)

    #TODO - fix the dang colours LOL - maybe use colourmaps to make sure they look different!

    #TODO - specify which models to plot (specific surfaces, libraries, etc.)

    #TODO - Lots of other plots:
    '''
    spectra contributions from area - Beta in plottingTools
    stellar models
    Temp maps (add 3d one??)
    
    Double check which ones bjorn would like for the paper :)
    
    '''

    def plotSurfaceModels(self, ax=None, resPower=20, xlim=None, ylim=None,
                           figsize = (10,6), save=False, plotFrom = None, plotOnly = None,
                          filename = None):
        '''
        plot the single scattering albedos of the surface models saved to the planet object
        '''
        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)
        plotAllModels = True

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
            ax.set_ylabel(r'Single Scattering Albedo')
            ax.set_xlim(xlim)
            # ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False

        for i, model in enumerate(self.models):

            if plotAllModels == False:
                if model[plotFrom] in plotOnly:
                    x = model['wave_um'][l:-l]
                    y = convolve(model['a_lambda'], kernel)[l:-l]

                    ax.plot(x, y, label=(model['Name']),
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            else:
                x = model['wave_um'][l:-l]
                y = convolve(model['a_lambda'], kernel)[l:-l]

                ax.plot(x, y, label=(model['Name']),
                        color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

        ax.legend(fontsize=8)


        if save:
            if filename == None:
                fig.savefig(self.results_directory + self.name + '_surfaceModels.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig, ax
        else:
            return ax

    def plotTb(self, ax=None, resPower=1, xlim=None, ylim=None,
                           figsize = (10,6), save=False, plotFrom = None, plotOnly = None,
                          filename = None):
        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)
        plotAllModels = True

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
            ax.set_ylabel(r'Brightness Temperature (K)')
            ax.set_xlim(xlim)
            # ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False

        for i, model in enumerate(self.models):

            if plotAllModels == False:
                if model[plotFrom] in plotOnly:
                    x = model['wave_um'][l:-l]
                    y = convolve(model['Tb'], kernel)[l:-l]

                    ax.plot(x, y, label=(model['Name']),
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            else:
                x = model['wave_um'][l:-l]
                y = convolve(model['Tb'], kernel)[l:-l]

                ax.plot(x, y, label=(model['Name']),
                        color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

        ax.legend(fontsize=8)


        if save:
            if filename == None:
                fig.savefig(self.results_directory + self.name + '_BrightnessTemperature.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig, ax
        else:
            return ax


    def plotSurfTemp(self, ax=None, resPower=1, xlim=(0,90), ylim=None,
                           figsize = (10,6), save=False, plotFrom = None, plotOnly = None,
                          filename = None):
        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)
        plotAllModels = True

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Zenith Angle [$\deg$]')
            ax.set_ylabel(r'Surface Temperature (K)')
            ax.set_xlim(xlim)
            # ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False

        for i, model in enumerate(self.models):

            if plotAllModels == False:
                if model[plotFrom] in plotOnly:
                    try:
                        x = model['theta']*180/np.pi
                        y = model['T_array']
                    except:  # uniform dayside temperature
                        x = np.linspace(0, 90, 180)
                        y = np.full_like(x, model['T_day'])

                    ax.plot(x, y, label=(model['Name']),
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            else:
                try:
                    x = model['theta']*180/np.pi
                    y = model['T_array']
                except:  # uniform dayside temperature
                    x = np.linspace(0, 90, 180)
                    y = np.full_like(x, model['T_day'])

                ax.plot(x, y, label=(model['Name']),
                        color=plot.defaultColors(model['Surface_model'], model['color']),
                        linestyle=plot.defaultLineStyles(model['Temp_model']))

        ax.legend(fontsize=8)

        if save:
            if filename == None:
                fig.savefig(self.results_directory + self.name + '_SurfaceTemperature.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig, ax
        else:
            return ax


    def plotModelEmissivity(self, ax=None, resPower=1, xlim=(0,20), ylim=None,
                           figsize = (10,6), save=False, plotFrom = None, plotOnly = None,
                          filename = None):

        '''
        plot the model's emissivity (1-spherical reflectance)
        '''
        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)
        plotAllModels = True

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
            ax.set_ylabel(r'Emissivity')
            ax.set_xlim(xlim)
            # ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False

        for i, model in enumerate(self.models):

            if plotAllModels == False:
                if model[plotFrom] in plotOnly:
                    x = model['wave_um'][l:-l]
                    y = 1 - convolve(calc.calc_rs(model['a_lambda']), kernel)[l:-l]

                    ax.plot(x, y, label=(model['Name']),
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            else:
                x = model['wave_um'][l:-l]
                y = 1 - convolve(calc.calc_rs(model['a_lambda']), kernel)[l:-l]

                ax.plot(x, y, label=(model['Name']),
                        color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

        ax.legend(fontsize=8)

        if save:
            if filename == None:
                fig.savefig(self.results_directory + self.name + '_SurfaceModelEmissivity.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig, ax
        else:
            return ax

    def plotFlux(self, ax=None, resPower=1, xlim=None, ylim=None,
                 figsize = (10,6), save=False, plotFrom = None, plotOnly = None,
                 filename = None):

        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)
        plotAllModels = True

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
            ax.set_ylabel(r'Total Flux Density [$\mathrm{W / m^{2}\mu m}$]')
            ax.set_xlim(xlim)
            if ylim != None:
                ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False

        for i, model in enumerate(self.models):

            if plotAllModels == False:
                if model[plotFrom] in plotOnly:
                    x = model['wave_um'][l:-l]
                    y = convolve(model['spec_tot'], kernel)[l:-l]

                    ax.plot(x, y, label=(model['Name']),
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            else:
                x = model['wave_um'][l:-l]
                y = convolve(model['spec_tot'], kernel)[l:-l]

                ax.plot(x, y, label=(model['Name']),
                        color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

        ax.legend(fontsize=8)

        if save:
            if filename == None:
                fig.savefig(self.results_directory + self.name + '_FluxDensity.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig, ax
        else:
            return ax

    def plotThermalFlux(self, ax=None, resPower=1, xlim=None, ylim=None,
                        figsize=(10, 6), save=False, plotFrom=None, plotOnly=None,
                        filename = None):

        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)
        plotAllModels = True

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
            ax.set_ylabel(r'Total ThermalFluxDensity [$\mathrm{W / m^{2}\mu m}$]')
            ax.set_xlim(xlim)
            # ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False

        for i, model in enumerate(self.models):

            if plotAllModels == False:
                if model[plotFrom] in plotOnly:
                    x = model['wave_um'][l:-l]
                    y = convolve(model['spec_thermal'], kernel)[l:-l]

                    ax.plot(x, y, label=(model['Name']),
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            else:
                x = model['wave_um'][l:-l]
                y = convolve(model['spec_thermal'], kernel)[l:-l]

                ax.plot(x, y, label=(model['Name']),
                        color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

        ax.legend(fontsize=8)

        if save:
            if filename == None:
                fig.savefig(self.results_directory + self.name + '_ThermalFluxDensity.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig, ax
        else:
            return ax

    def plotReflectedFlux(self, ax=None, resPower=1, xlim=None, ylim=None,
                          figsize=(10, 6), save=False, plotFrom=None, plotOnly=None,
                          filename=None):

        kernel = Gaussian1DKernel(resPower / 2.35)
        l = int(kernel.shape[0] / 2)
        plotAllModels = True

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            ax.set_xlabel(r'Wavelength [$\mathrm{\mu m}$]')
            ax.set_ylabel(r'Total Reflected Flux Density [$\mathrm{W / m^{2}\mu m}$]')
            ax.set_xlim(xlim)
            # ax.set_ylim(ylim)
        else:
            fig = None

        if plotFrom != None and plotOnly != None:
            print('Only plotting the following', plotFrom, ':', plotOnly)
            plotAllModels = False

        for i, model in enumerate(self.models):

            if plotAllModels == False:
                if model[plotFrom] in plotOnly:
                    x = model['wave_um'][l:-l]
                    y = convolve(model['spec_reflected'], kernel)[l:-l]

                    ax.plot(x, y, label=(model['Name']),
                            color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

            else:
                x = model['wave_um'][l:-l]
                y = convolve(model['spec_reflected'], kernel)[l:-l]

                ax.plot(x, y, label=(model['Name']),
                        color=plot.defaultColors(model['Surface_model'], model['color']),
                            linestyle=plot.defaultLineStyles(model['Temp_model']))

        ax.legend(fontsize=8)

        if save:
            if filename == None:
                fig.savefig(self.results_directory + self.name + '_ReflectedSpectraFluxDensity.png')
            else:
                fig.savefig(self.results_directory + self.name + filename)

        if fig is not None:
            fig.tight_layout()
            return fig, ax
        else:
            return ax

    def savecsv(self, filename=None):
        # Saves self to minimal csv
        if filename is None:
            filename = self.results_directory + self.name + '.csv'
        if not os.path.exists(self.results_directory):
            os.makedirs(self.results_directory)
        #print('Saving to', filename)
        aux.savecsv(self, filename)

    def save(self, filename=None):
        # Saves self to pickle
        if filename is None:
            filename = self.results_directory + self.name + '.pla'

        if not os.path.exists(self.results_directory):
            os.makedirs(self.results_directory)

        # doNotSaveKeys = np.array(
        #     ['mlab', 'thermalSecEclppm', 'albedoSecEclppm', 'secEclppm', 'extinctCoef', 'absorbCoef', 'scatCoef',
        #      'extinctCoefNoClouds', 'absorbCoefNoClouds', 'scatCoefNoClouds',
        #      'LookUpSigma', 'AbunLUT', 'ciaH2LUT', 'ciaHeLUT', 'sigmaAtm', 'mieLUT',
        #      'g1', 'g2', 'g3', 'g4', 'omega', 'lmbda', 'gamma', 'Fs', 'u0', 'solution', 'specs', 'taugrid',
        #      'origmol_lay'])  # multiScatToon variables

        # Copy all variables (except the ones not to save) in a dictionary called obj
        obj = dict()
        for key in self.__dict__.keys():
            try:
                obj[key] = self.__dict__[key]
                # if ut.get_size(self.__dict__[key]) > 10000:
                #     print(key, ut.get_size(self.__dict__[key]))
            except:
                print('Could not save: self.' + key + ' --> Skipping!')

        # Save the dictionary obj
        lastsave = aux.savepickle(obj, filename)

        return lastsave

    def load(self, filename):
        # Loads pickle data to self
        obj = aux.loadpickle(filename)

        for key in obj.keys():
            self.__dict__[key] = obj[key]