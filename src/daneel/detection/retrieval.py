# Imports and configuration
from pathlib import Path
import matplotlib.pyplot as plt

import taurex.log
taurex.log.disableLogging()

from taurex.cache import OpacityCache,CIACache
from taurex.data.spectrum.observed import ObservedSpectrum
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Isothermal
from taurex.pressure import SimplePressureProfile
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.optimizer.nestle import NestleOptimizer

# Set path to molecular cross-sections and collisional-induced absorption files
OpacityCache().clear_cache()
OpacityCache().set_opacity_path("/home/angyp/CompAstro_Project/Notebooks/atmosphere/xsecs")
CIACache().set_cia_path("/home/angyp/CompAstro_Project/Notebooks/atmosphere/cia/hitran")

# Definition of a class implementing atmospheric spectra retrieval
class spectra_retrieval:
    """..."""

    def __init__(self, config):
        """
        ...
        """
        
        self.config = config

        # Import spectrum_path from configuration file and define ad ObservedSpectrum object
        input_path = config.get("spectrum_path")
        spectrum_path = Path(input_path) if input_path is not None else None
        self.data = ObservedSpectrum(spectrum_path) if spectrum_path is not None else None

        if self.data is None:
            raise ValueError("The path of an input spectrum must be specified in the YAML configuration.")

        # Import parameters from the configuration file
        input_parameters = self.config.get("fitting_parameters") or {}

        self.parameters = {
            "planet_name" : input_parameters.get("planet_name", 'GJ 486 b'),
            "planet_radius" : input_parameters.get("planet_radius", 0.117),  # In Jupiter radii
            "planet_mass" : input_parameters.get("planet_mass", 0.0087),  # In Jupiter masses
            "planet_sma" : input_parameters.get("planet_sma", 0.01714),  # Planet semi major axis from parent star, in AU
            "star_temperature" : input_parameters.get("T_star", 3317.0),  # In Kelvin
            "star_radius" : input_parameters.get("star_radius", 0.328),  # In solar radii
            "T" : input_parameters.get("T_atm", 700.0),  # In Kelvin
            "HeH2_ratio": input_parameters.get("HeH2_ratio", 0.172),
            "H2O": float(input_parameters.get("H2O") or 1e-2),
            "CH4": float(input_parameters.get("CH4") or 1e-10),
            "CO2": float(input_parameters.get("CO2") or 1e-5),
            "CO": float(input_parameters.get("CO") or 1e-10),
            "atm_min_pressure": float(input_parameters.get("atm_min_pressure") or 1e-1),  # Minimum pressure of atmosphere (top layer), in Pascal
            "atm_max_pressure": float(input_parameters.get("atm_max_pressure") or 1e6),  # Maximum pressure of atmosphere (surface), in Pascal
            "n_layers" : input_parameters.get("n_layers", 50)
        }

        # Define a transmission model
        self.transmission_model = self.create_transmission_model()

        # Import output_path from the configuration file
        output_path = config.get("output_path")
        self.output = Path(output_path) if output_path is not None else None

    def create_transmission_model(self):
        """
        ...
        """

        print("MODEL DEFINITION")

        # Model planet and star
        planet = Planet(planet_radius=self.parameters["planet_radius"], planet_mass=self.parameters["planet_mass"])
        star = BlackbodyStar(temperature=self.parameters["star_temperature"], radius=self.parameters["star_radius"])

        # Define a temperature profile
        T_profile = Isothermal(T=self.parameters["T"])
        P_profile = SimplePressureProfile(
            nlayers=self.parameters["n_layers"],
            atm_min_pressure=self.parameters["atm_min_pressure"],
            atm_max_pressure=self.parameters["atm_max_pressure"],
        )
        T_profile.initialize_profile(nlayers=self.parameters["n_layers"])

        # Define chemistry with fill gasses (H2, He) and molecules (H2O, CH4, CO2, CO)
        chemistry = TaurexChemistry(fill_gases=['H2','He'], ratio=self.parameters["HeH2_ratio"])
        chemistry.addGas(ConstantGas('H2O', mix_ratio=self.parameters["H2O"]))
        chemistry.addGas(ConstantGas('CH4', mix_ratio=self.parameters["CH4"]))
        chemistry.addGas(ConstantGas('CO2', mix_ratio=self.parameters["CO2"]))
        chemistry.addGas(ConstantGas('CO', mix_ratio=self.parameters["CO"]))


        # Build the transmission model
        self.transmission_model = TransmissionModel(planet=planet, 
                                               temperature_profile=T_profile,
                                               pressure_profile=P_profile,
                                               chemistry=chemistry,
                                               star=star,
                                               atm_min_pressure=self.parameters["atm_min_pressure"],
                                               atm_max_pressure=self.parameters["atm_max_pressure"],
                                               nlayers=self.parameters["n_layers"]
                                               )

        # Add physical contributions to the transmission model
        self.transmission_model.add_contribution(AbsorptionContribution())
        self.transmission_model.add_contribution(CIAContribution(cia_pairs=['H2-H2','H2-He']))
        self.transmission_model.add_contribution(RayleighContribution())

        self.transmission_model.build()
        chemistry.initialize_chemistry(nlayers=self.parameters["n_layers"],
                                       temperature_profile=self.transmission_model.temperatureProfile,
                                       pressure_profile=self.transmission_model.pressureProfile
                                       )
        print("Available fitting parameters:", list(self.transmission_model.fittingParameters.keys()))

        return self.transmission_model

    def perform_retrieval(self, num_live_points=50, method='multi', tolerance=0.5):
        """
        ...
        """

        print("\nSPECTRUM RETRIEVAL")

        # Choose an optimizer and update it with forward model and observation
        self.opt = NestleOptimizer(num_live_points=num_live_points, method=method, tol=tolerance)
        self.opt.set_model(self.transmission_model)
        self.opt.set_observed(self.data)

        # Enable which parameters to fit and select hteir prior boundaries
        self.opt.enable_fit("planet_radius")
        self.opt.enable_fit("T")
        self.opt.enable_fit("H2O")
        self.opt.enable_fit("CO2")
        self.opt.set_boundary("planet_radius", [0.08,0.20])
        self.opt.set_boundary("T", [600.,800.])
        self.opt.set_boundary("H2O", [1e-8,1e-0])
        self.opt.set_boundary("CO2", [1e-10,1e-1])        

        print('Fitting parameters (before the retrieval):')
        for param in self.opt.fitting_parameters:
            print(f'{param.fit_name}: value = {param.value}, bounds = {param.boundaries}')

        # Perform the fit
        self.opt.fit()
        taurex.log.disableLogging()
        print('Retrieval complete.')

        # Print the retrieval results
        self.result = list(self.opt.get_solution())
        print("\nRETRIEVAL RESULTS")
        for _, _, _, values in self.result:
            fit_params = dict(values)["fit_params"]
            for name, info in fit_params.items():
                print(f"{name}: {info['value']:.4g} (+{info['sigma_p']:.4g} / -{info['sigma_m']:.4g})")

        return self.result

    def plot_posterior(self):
        """
        ...
        """

        self.results = self.perform_retrieval()

        # Define a binner for the spectrum
        binner = self.data.create_binner()

        for solution, optimized_map, optimized_value, values in self.result:
            self.opt.update_model(optimized_map)

            binned_wavenumber, binned_trdepth, bin_widths, binned_error = binner.bin_model(self.transmission_model.model(self.data.wavenumberGrid))
            binned_wavelenght = 10000 / binned_wavenumber[::-1]
            binned_trdepth = binned_trdepth[::-1]

            plt.figure(figsize=(7, 4))
            plt.errorbar(self.data.wavelengthGrid, self.data.spectrum, self.data.errorBar, fmt="o", markersize=2.5,
                elinewidth=1, capsize=2, color="royalblue", ecolor="gray")
            plt.plot(binned_wavelenght, binned_trdepth, color="darkorange", lw=2, label='Best fit model')
            plt.xscale('log')
            plt.xlabel("Wavelength ($\mu$m)")
            plt.ylabel('$(R_p/R_s)^2$')
            plt.title('Retrieval result')
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.4)

            if self.output is not None:
                plt.savefig(self.output, dpi=180, bbox_inches="tight")
                print(f"Transit plot saved to: {self.output}")
            else:
                print("The retrieved spectrum can not be saved because no output path and filename has been provided.")
            plt.show()
    

if __name__ == "__main__":

    # Import data and files of parameters
    path = Path(__file__).resolve().with_name("./GJ486b_spectrum_assignment3_taskB.dat")
    config = {"spectrum_path": path}
    
    # Initialize Spectra Retrieval and call this method
    retrieval = spectra_retrieval(config=config)
    results = retrieval.plot_posterior()