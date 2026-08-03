
#Useful constants for auxillary files calculations
"""
Created on Tue Mar 11 2025

@author: chris_monaghan

JESTER - Jazzy Exoplanet Surface Tool for Emissions and Reflectivity
Better title WIP

"""
from math import pi
import numpy as np

# Physical Constants
c   = 299792458  # speed of light, m/s
cLight = c

h = 6.626068e-34 # SI units: Planck's constant
            #k = 1.3806503e-23 # SI units: Boltzmann constant, J/K
hPlanck = h

kBoltz = 1.3806503e-23 # SI units: Boltzmann constant, J/K

G = 6.67430e-11 #6.67300e-11 # SI units: Gravitational constant
sigmaSB = 5.670373e-8 # SI units: Stefan-Boltzmann constant

Rconst=8.314459848 # gas constant J/(K*mol)
Rair=287.058 #J/(K*kg)

qe = 1.602176565e-19 # Electron charge, in Coulombs
me = 9.11e-31  # electron mass, in kg
ev = 1.602176565e-19 # electron Volt, in Joules

amu = 1.66053886e-27 # atomic mass unit, in kg
uAtom=amu

mh = 1.008 * amu # mass of hydrogen atom, in kg

# Units
AU  = 149597870691.0  # AU in meters
au=AU
pc = 3.08568025e16 # parsec in meters
parsec=3.08568025e16 # parsec in meters

#Time in seconds
minute = 60.0
hour = 3600.0
day = 86400.0
week = day * 7
month = day * 30
year = 365.25 * 24 * 60 * 60

dynes_cm2 = 0.1  #Pa
mbar = 100.0    #Pa
bar  = 1.0e5    #Pa

#Thermodynamics of gases
gamma_air = 1.4
gamma_H2 = 1.384
gamma_H2O = 1.331
gamma_CO2 = 1.294
gamma_N2 = 1.403
gamma_He = 1.664

## Sun
Rsun=1.392e9/2;   #m
Msun=1.9891e30;    #kg
Teff_sun=5778;     #K
Lsun=3.846e26   # W
rhosun = Msun / (4./3*pi*Rsun**3)  #kg/m^3

## Earth
Rearth=6371.0*1000;  #m
Mearth=5.972e24;    #kg
gearth=9.8066;         #m/s
rhoearth= Mearth / (4./3*pi*Rearth**3)  #kg/m^3
a_earth=1.496e11;  #m
Searth=1361 #W/m**2   #new absolute VIRGO scales https://www.sws.bom.gov.au/Educational/2/1/12
Teq_earth=255;    #K
MuAve_earth=28.7*amu;    #kg
Cp_air=1003.5;  #J/(kg*K)

## Solar System Planets
Rjup=69911.0*1000;   #m
Mjup=1.8986e27;    #kg
gjup=Mjup*G/(Rjup**2)  #m/s
rhojup= Mjup / (4./3*pi*Rjup**3)  #kg/m^3

Rsat=58232.0*1000;   #m
Msat=5.6846e26;    #kg
gsat=Msat*G/(Rsat**2);  #m/s;
rhosat= Msat / (4./3*pi*Rsat**3)  #kg/m^3

Rnep=24622.0*1000;   #m
Mnep=1.0243e26;    #kg
gnep=Mnep*G/(Rnep**2);  #m/s;
rhonep= Mnep / (4./3*pi*Rnep**3)  #kg/m^3

Rmars=3396.2*1000;   #m  #equator
Mmars=6.4185e23;    #kg
gmars=Mmars*G/(Rmars**2);  #m/s;
rhomars= Mmars / (4./3*pi*Rmars**3)  #kg/m^3

##------------------------------
bjdKepler = 2454833
bjd0kep=2454833
min2day=1.0/60/24
sec2day=1.0/60/60/24


