# Imports and configuration
from pathlib import Path
import matplotlib.pyplot as plt
import math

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
import numpy as np
import corner
from taurex.output import HDF5Output

# Definition of a class implementing atmospheric spectra retrieval
class spectra_retrieval:
    """
    Perform atmospheric retrieval of exoplanets using transmission
    spectroscopy and the TauREx radiative transfer framework.

    The class constructs an atmospheric transmission model, performs
    Bayesian parameter estimation through Nested Sampling, generates
    posterior distributions, and optionally saves retrieval results
    and diagnostic plots.
    """

    def __init__(self, config):
        """
        Initialize the atmospheric retrieval framework from a
        configuration dictionary, configure the molecular opacity
        databases, load the observed transmission spectrum, and
        construct the atmospheric forward model.

        Parameters
        ----------
        config : dict
            Configuration dictionary containing the observed spectrum
            path, planetary and stellar properties, atmospheric
            composition, fitting parameters, opacity and CIA database
            paths, retrieval settings, and optional output path.

            Default physical parameters corresponding to GJ 486 b
            are used when individual parameters are not specified.

        Raises
        ------
        FileNotFoundError
            If a required atmospheric database directory or input
            spectrum file cannot be found.
        ValueError
            If the input spectrum path is not specified or a required
            atmospheric database directory is empty.
        """
        
        self.config = config
        
        # Configure atmospheric databases
        self.configure_cache()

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
            "He_H2": input_parameters.get("He_H2", 0.172),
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

    def configure_cache(self):
        """
        Configure the TauREx caches for molecular absorption
        cross-sections and collision-induced absorption (CIA).

        Database directories are retrieved from the configuration
        dictionary. If no paths are provided, the current working
        directory is searched for 'xsecs/' and 'cia/hitran/'.

        Raises
        ------
        FileNotFoundError
            If either atmospheric database directory does not exist.
        ValueError
            If either atmospheric database directory is empty.

        Notes
        -----
        This method modifies the global TauREx opacity and CIA
        cache configuration.
        """

        # Retrieve atmospheric database paths from configuration
        opacity_path = self.config.get("opacity_path")
        cia_path = self.config.get("cia_path")

        # Use the current working directory as fallback
        if not opacity_path:
            opacity_path = Path.cwd() / "xsecs"

        if not cia_path:
            cia_path = Path.cwd() / "cia" / "hitran"

        # Resolve absolute paths
        self.opacity_path = Path(opacity_path).expanduser().resolve()
        self.cia_path = Path(cia_path).expanduser().resolve()

        # Check opacity directory
        if not self.opacity_path.is_dir():
            raise FileNotFoundError(
                f"Opacity directory not found: {self.opacity_path}\n"
                "Download molecular absorption cross-sections "
                "compatible with TauREx (e.g. ExoMol HDF5 files).\n"
                "Place them in './xsecs/' or specify 'opacity_path' "
                "in the YAML configuration."
            )

        # Check CIA directory
        if not self.cia_path.is_dir():
            raise FileNotFoundError(
                f"CIA directory not found: {self.cia_path}\n"
                "Download collision-induced absorption files "
                "compatible with TauREx (e.g. HITRAN CIA files).\n"
                "Place them in './cia/hitran/' or specify 'cia_path' "
                "in the YAML configuration."
            )

        # Check if directories are empty
        if not any(self.opacity_path.iterdir()):
            raise ValueError(
                f"Opacity directory is empty: {self.opacity_path}"
            )

        if not any(self.cia_path.iterdir()):
            raise ValueError(
                f"CIA directory is empty: {self.cia_path}"
            )

        # Configure TauREx caches
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(str(self.opacity_path))
        CIACache().set_cia_path(str(self.cia_path))

        print("\nATMOSPHERIC DATABASES")
        print(f"Opacity path: {self.opacity_path}")
        print(f"CIA path: {self.cia_path}")

    def create_transmission_model(self):
        """
        Construct an atmospheric transmission model using the
        configured planetary, stellar, and atmospheric parameters.

        The model assumes an isothermal atmosphere with a discretized
        pressure profile and vertically constant molecular mixing
        ratios. Molecular hydrogen and helium are used as fill gases,
        while H2O, CH4, CO2, and CO are included as additional species.

        Molecular absorption, collision-induced absorption, and
        Rayleigh scattering are included in the radiative transfer
        calculation.

        Returns
        -------
        transmission_model : taurex.model.TransmissionModel
            Initialized atmospheric transmission model used to
            calculate synthetic spectra and perform the retrieval.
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
        chemistry = TaurexChemistry(fill_gases=['H2','He'], ratio=self.parameters["He_H2"])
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
        Perform Bayesian atmospheric retrieval by fitting selected
        model parameters to the observed transmission spectrum using
        the Nestle Nested Sampling optimizer.

        The method configures the optimizer, validates the selected
        prior boundaries, records the initial parameter values,
        performs the retrieval, and stores the posterior results.
        Results are optionally saved in HDF5 and TXT formats.

        Parameters
        ----------
        num_live_points : int, optional
            Number of active points maintained by the Nested Sampling
            algorithm (default is 50). A non-null value specified in
            the configuration dictionary takes precedence.
        method : str, optional
            Sampling method passed to the Nestle optimizer
            (default is 'multi').
        tolerance : float, optional
            Convergence tolerance based on the estimated remaining
            contribution to the Bayesian evidence (default is 0.5).

        Returns
        -------
        result : list or None
            Retrieval solutions containing the solution indices,
            estimated MAP parameters, posterior median values,
            and additional retrieval statistics.

            Returns None if the user decides to cancel the retrieval
            after the physical consistency checks.

        Raises
        ------
        ValueError
            If the number of live points, fitting parameters, or
            prior boundaries are invalid.
        """

        print("\nSPECTRUM RETRIEVAL")

        # Retrieve number of live points from configuration
        configured_live_points = self.config.get("num_live_points")

        if configured_live_points is not None:
            num_live_points = configured_live_points

        # Validate number of live points
        if type(num_live_points) is not int or num_live_points < 2:
            raise ValueError(
                "'num_live_points' must be an integer greater than 1."
            )

        self.num_live_points = num_live_points

        print(f"Number of live points: {num_live_points}")

        # Choose an optimizer
        self.opt = NestleOptimizer(
            num_live_points=num_live_points,
            method=method,
            tol=tolerance
        )

        self.opt.set_model(self.transmission_model)
        self.opt.set_observed(self.data)

        # Default fitting parameters and prior boundaries
        default_fit_parameters = {
            "planet_radius": [0.08, 0.20],
            "T": [600.0, 800.0],
            "H2O": [1e-8, 1e-0],
            "CO2": [1e-10, 1e-1]
        }

        # Retrieve fitting parameters from configuration
        fit_parameters = self.config.get("fit_parameters")

        if fit_parameters is None:
            fit_parameters = default_fit_parameters

        if not isinstance(fit_parameters, dict) or not fit_parameters:
            raise ValueError(
                "'fit_parameters' must be a non-empty dictionary."
            )

        # Check physical consistency
        if not self.check_prior_bounds(fit_parameters):
            return None

        # Retrieve available fitting parameters from TauREx
        available_parameters = (
            self.transmission_model.fittingParameters
        )

        # Disable all fitting parameters
        for name in available_parameters:
            self.opt.disable_fit(name)

        # Enable selected fitting parameters
        for name, bounds in fit_parameters.items():

            lower, upper = map(float, bounds)

            self.opt.enable_fit(name)
            self.opt.set_boundary(name, [lower, upper])      

        print('Fitting parameters (before the retrieval):')
        for param in self.opt.fitting_parameters:
            print(f'{param.fit_name}: value = {param.value}, bounds = {param.boundaries}')

        # Store input parameter values before retrieval
        self.input_values = dict(zip(
            self.opt.fit_names,
            self.opt.fit_values
        ))

        # Perform the fit
        self.retrieval_output = self.opt.fit()
        taurex.log.disableLogging()
        print('Retrieval complete.')

        # Print the retrieval results
        self.result = list(self.opt.get_solution())
        print("\nRETRIEVAL RESULTS")
        for _, _, _, values in self.result:
            fit_params = dict(values)["fit_params"]
            for name, info in fit_params.items():
                print(f"{name}: {info['value']:.4g} (+{info['sigma_p']:.4g} / -{info['sigma_m']:.4g})")

        self.save_hdf5()
        self.save_parameter_comparison()


        return self.result

    def plot_posterior(self):
        """
        Perform the atmospheric retrieval and visualize the retrieved
        transmission spectrum together with the observed spectrum.

        For each retrieval solution, the atmospheric model is evaluated
        using the optimized parameter values and binned onto the
        observational wavelength grid. The corresponding posterior
        corner plot is also generated.

        If an output path is provided, both the retrieved spectrum
        and the corner plot are saved as image files.

        Returns
        -------
        None
        """

        self.results = self.perform_retrieval()

        if self.results is None:
            return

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
            plt.xlabel(r"Wavelength ($\mu$m)")
            plt.ylabel('$(R_p/R_s)^2$')
            plt.title(f"Atmospheric retrieval - {self.parameters['planet_name']}")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.4)

            if self.output is not None:
                plt.savefig(self.output, dpi=180, bbox_inches="tight")
                print(f"Transit plot saved to: {self.output}")
            else:
                print("The retrieved spectrum can not be saved because no output path and filename has been provided.")

            # Generate posterior distributions
            self.plot_corner(solution)

            plt.show()

    def plot_corner(self, solution=0):
        """
        Generate a corner plot representing the marginal and joint
        posterior distributions of the fitted atmospheric parameters.

        Posterior samples are weighted according to their Nested
        Sampling weights. The plot displays the 16th, 50th, and
        84th percentiles and uses an equal-tailed plotting range
        containing 99.9 percent of the marginal posterior probability
        for each parameter.

        Parameters
        ----------
        solution : int, optional
            Index of the retrieval solution from which posterior
            samples and weights are extracted (default is 0).

        Returns
        -------
        fig : matplotlib.figure.Figure or None
            Matplotlib figure containing the posterior distributions.

            Returns None if the posterior samples or statistical
            weights are invalid.

        Notes
        -----
        Only directly fitted parameters are included. Derived
        parameters, such as the mean molecular weight, are not
        displayed. The figure is optionally saved in PNG format.
        """

        print("\nCORNER PLOT")

        # Retrieve posterior samples and their weights
        samples = np.asarray(self.opt.get_samples(solution))
        weights = np.asarray(self.opt.get_weights(solution))

        # Retrieve the names of the fitted parameters
        labels = self.opt.fit_names

        # Check posterior validity
        if (
            not np.isfinite(samples).all()
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or weights.sum() <= 0
        ):
            print("WARNING: Invalid posterior samples or weights.")
            return

        # Generate the corner plot
        fig = corner.corner(
            samples,
            weights=weights,
            labels=labels,
            quantiles=[0.16, 0.50, 0.84],
            show_titles=True,
            title_fmt=".3f",
            color="royalblue",
            smooth=1.0,
            bins=50,
            title_kwargs={"fontsize": 12},
            range=[0.999] * samples.shape[1]
        )

        fig.subplots_adjust(top=0.88)
        fig.suptitle(
            f"Atmospheric retrieval - {self.parameters['planet_name']}",
            fontsize=18,
            y=0.97
        )

        # Save the corner plot
        if self.output is not None:

            corner_path = self.output.with_name(
                f"{self.output.stem}_corner.png"
            )

            fig.savefig(
                corner_path,
                dpi=180,
                bbox_inches="tight"
            )

            print(f"Corner plot saved to: {corner_path}")

        return fig

    def save_hdf5(self):
        """
        Save the atmospheric retrieval results in HDF5 format using
        the TauREx output framework.

        The output file contains the atmospheric model configuration,
        observed transmission spectrum, optimizer configuration, and
        retrieval solutions, including the available posterior
        samples, statistical weights, spectra, and derived quantities.

        The file is saved in the directory specified by the output
        path, using the suffix '_results.hdf5'.

        Returns
        -------
        None

        Notes
        -----
        The method is skipped if no output path is provided.
        Before saving, the model parameters are updated to the MAP
        values returned by the first retrieval solution.
        """

        if self.output is None:
            return

        # Define the HDF5 output path
        hdf5_path = self.output.with_name(
            f"{self.output.stem}_results.hdf5"
        )

        hdf5_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        print("\nSAVING RETRIEVAL RESULTS")

        # Set the model to the best-fit parameters
        self.opt.update_model(self.result[0][1])

        # Save the retrieval using TauREx's HDF5 writer
        with HDF5Output(str(hdf5_path)) as output:

            # Save the atmospheric model
            self.transmission_model.write(output)

            # Save the observed spectrum
            observed_group = output.create_group("Observed")
            self.data.write(observed_group)

            # Save optimizer configuration
            self.opt.write(output)

            # Create the output group
            output_group = output.create_group("Output")

            # Save the retrieval solutions
            output_group.store_dictionary(
                self.retrieval_output,
                group_name="Solutions"
            )

        print(f"HDF5 file saved to: {hdf5_path}")

    def check_prior_bounds(self, fit_parameters):
        """
        Validate the prior boundaries of the selected retrieval
        parameters and assess the physical consistency of the
        atmospheric configuration before performing Nested Sampling.

        The method checks parameter validity, molecular abundances,
        pressure boundaries, duplicated orbital parameters, and
        potential numerical instabilities associated with the
        hydrostatic atmospheric model.

        A conservative hydrostatic consistency estimate is calculated
        using extreme values of the prior boundaries. If potential
        physical or numerical problems are identified, the user is
        prompted to continue or cancel the retrieval.

        Parameters
        ----------
        fit_parameters : dict
            Dictionary mapping the names of the selected fitting
            parameters to their lower and upper prior boundaries,
            expressed in the corresponding physical units.

            Parameters that are not included in the dictionary are
            treated as fixed at their current model values.

        Returns
        -------
        bool
            True if the consistency checks pass or the user explicitly
            accepts the reported warnings. False if the user decides
            to cancel the retrieval.

        Raises
        ------
        ValueError
            If an unknown fitting parameter is specified, the prior
            boundaries are incorrectly defined, or non-finite
            parameter values are encountered.

        Notes
        -----
        Independent molecular abundance upper bounds are allowed to
        sum to more than unity. The hydrostatic consistency estimate
        is a conservative diagnostic and does not guarantee that all
        parameter combinations within the prior volume are physically
        valid or numerically stable.
        """


        # Physical constants in SI units
        G = 6.67430e-11
        k_B = 1.380649e-23
        m_u = 1.66053906660e-27
        M_J = 1.89813e27
        R_J = 7.1492e7

        safety_factor = 0.8

        # Molecular masses in atomic mass units
        molecular_masses = {
            "H2": 2.016,
            "He": 4.003,
            "H2O": 18.015,
            "CH4": 16.043,
            "CO2": 44.009,
            "CO": 28.010
        }

        molecules = ["H2O", "CH4", "CO2", "CO"]

        positive_parameters = [
            "planet_mass",
            "planet_radius",
            "planet_distance",
            "planet_sma",
            "distance",
            "atm_min_pressure",
            "atm_max_pressure",
            "T"
        ]

        available_parameters = (
            self.transmission_model.fittingParameters
        )

        bounds = {}
        problems = []

        # Ask the user whether to continue if problems are found
        def confirm_problems():
            """
            Display the physical consistency warnings collected
            during prior validation and request user confirmation
            before continuing with the retrieval.

            Returns
            -------
            bool
                True if no problems are detected or the user accepts
                the warnings. False if the user rejects the specified
                configuration or interrupts the confirmation prompt.
            """

            if not problems:
                print("All preflight physical consistency checks passed.")
                return True

            print("\nWARNING: Potentially invalid prior configuration.")

            for problem in problems:
                print(problem)

            while True:

                try:
                    answer = input(
                        "\nContinue with the retrieval anyway? [yes/no]: "
                    ).strip().lower()

                except (EOFError, KeyboardInterrupt):
                    print("\nRetrieval cancelled.")
                    return False

                if answer in ("yes", "y"):
                    print("Continuing with the specified priors.")
                    return True

                if answer in ("no", "n"):
                    print("Retrieval cancelled.")
                    return False

                print("Please enter yes or no.")

        # Retrieve bounds for free and fixed parameters
        for name in available_parameters:

            if name in fit_parameters:

                values = fit_parameters[name]

                if not isinstance(values, (list, tuple)) or len(values) != 2:
                    raise ValueError(
                        f"Parameter '{name}' requires two boundaries."
                    )

                lower, upper = map(float, values)

                if not lower < upper:
                    raise ValueError(
                        f"Invalid boundaries for '{name}': {values}"
                    )

            else:

                # Read the actual fixed value from the TauREx model
                value = float(self.transmission_model[name])
                lower, upper = value, value

            if not all(math.isfinite(x) for x in (lower, upper)):
                raise ValueError(
                    f"Non-finite boundaries for '{name}'."
                )

            bounds[name] = (lower, upper)

        # Check for unknown fitting parameters
        for name in fit_parameters:
            if name not in available_parameters:
                raise ValueError(
                    f"Unknown fitting parameter: '{name}'."
                )

        # Check duplicated orbital parameters
        if (
            "planet_distance" in fit_parameters
            and "planet_sma" in fit_parameters
        ):
            problems.append(
                "'planet_distance' and 'planet_sma' are aliases. "
                "Select only one of them."
            )

        # Check strictly positive physical parameters
        for name in positive_parameters:

            if bounds[name][0] <= 0:
                problems.append(
                    f"'{name}' must be strictly positive."
                )

        # Check molecular abundances
        for name in molecules:

            lower, upper = bounds[name]

            if lower < 0 or upper > 1:
                problems.append(
                    f"'{name}' must be between 0 and 1."
                )

            if name in fit_parameters and lower <= 0:
                problems.append(
                    f"'{name}' requires a strictly positive "
                    "lower bound for logarithmic fitting."
                )

        # Check helium-to-hydrogen ratio
        He_H2_min = bounds["He_H2"][0]

        if He_H2_min < 0:
            problems.append(
                "'He_H2' cannot be negative."
            )

        if "He_H2" in fit_parameters and He_H2_min <= 0:
            problems.append(
                "'He_H2' requires a strictly positive "
                "lower bound for logarithmic fitting."
            )

        # -----------------------------------------------
        # CHECK 1: Chemical composition
        # -----------------------------------------------

        # Check only the minimum total mixing ratio.
        # Upper bounds are independent and may sum to more than one.

        total_mix_min = sum(
            bounds[name][0] for name in molecules
        )

        if total_mix_min > 1.0:

            problems.append(
                "Invalid chemical composition: "
                f"minimum total molecular abundance = {total_mix_min:.6g}. "
                "No physically valid composition exists within these priors."
            )

        # -----------------------------------------------
        # CHECK 2: Atmospheric pressure profile
        # -----------------------------------------------

        P_top_min, P_top_max = bounds["atm_min_pressure"]
        P_bottom_min, P_bottom_max = bounds["atm_max_pressure"]

        if P_top_max >= P_bottom_min:

            problems.append(
                "Invalid atmospheric pressure boundaries.\n"
                "The top atmospheric pressure must always "
                "be lower than the bottom atmospheric pressure."
            )

            if "atm_min_pressure" in fit_parameters:
                problems.append(
                    "  Suggested atm_min_pressure upper bound: "
                    f"< {P_bottom_min:.6g} Pa"
                )

            if "atm_max_pressure" in fit_parameters:
                problems.append(
                    "  Suggested atm_max_pressure lower bound: "
                    f"> {P_top_max:.6g} Pa"
                )

        # Check whether hydrostatic calculations can be performed
        hydrostatic_inputs_valid = (

            all(bounds[name][0] > 0 for name in (
                "T",
                "planet_radius",
                "planet_mass",
                "atm_min_pressure",
                "atm_max_pressure"
            ))

            and P_bottom_max > P_top_min
            and He_H2_min >= 0
            and all(0 <= bounds[name][0] <= 1 for name in molecules)
            and total_mix_min <= 1.0
        )

        if not hydrostatic_inputs_valid:

            problems.append(
                "Hydrostatic consistency check skipped: invalid inputs."
            )

            return confirm_problems()

        # -----------------------------------------------
        # CHECK 3: Minimum mean molecular weight
        # -----------------------------------------------

        # Minimum abundance of heavy molecules
        minimum_abundances = {
            name: bounds[name][0]
            for name in molecules
        }

        # Remaining fraction occupied by hydrogen and helium
        fill_fraction = 1.0 - sum(
            minimum_abundances.values()
        )

        X_H2 = fill_fraction / (1.0 + He_H2_min)
        X_He = fill_fraction - X_H2

        # Minimum mean molecular weight in atomic mass units
        mu_min = (
            X_H2 * molecular_masses["H2"]
            + X_He * molecular_masses["He"]
            + sum(
                minimum_abundances[name] * molecular_masses[name]
                for name in molecules
            )
        )

        # -----------------------------------------------
        # CHECK 4: Hydrostatic equilibrium
        # -----------------------------------------------

        T_max = bounds["T"][1]
        radius_max = bounds["planet_radius"][1]
        mass_min = bounds["planet_mass"][0]

        log_pressure_ratio = (
            math.log(P_bottom_max) - math.log(P_top_min)
        )
        try:

            eta = (
                k_B * T_max * radius_max * R_J
                / (G * mass_min * M_J * mu_min * m_u)
                * log_pressure_ratio
            )

        except ArithmeticError:

            eta = float("nan")

        if not math.isfinite(eta):

            problems.append(
                "Non-finite hydrostatic consistency parameter."
            )

            return confirm_problems()

        if eta >= safety_factor:

            problems.append(
                "The selected parameters may produce "
                "numerically unstable atmospheric profiles.\n\n"
                f"Hydrostatic parameter: {eta:.4f}\n"
                f"Recommended limit: {safety_factor}\n"
                f"Minimum molecular weight: {mu_min:.4f} amu\n"
            )

            # Suggest temperature upper bound
            if "T" in fit_parameters:

                suggested_T = T_max * safety_factor / eta

                problems.append(
                    f"  Suggested T upper bound: "
                    f"< {suggested_T:.2f} K"
                )

            # Suggest radius upper bound
            if "planet_radius" in fit_parameters:

                suggested_radius = (
                    radius_max * safety_factor / eta
                )

                problems.append(
                    f"  Suggested planet_radius upper bound: "
                    f"< {suggested_radius:.5f} Jupiter radii"
                )

            # Suggest mass lower bound
            if "planet_mass" in fit_parameters:

                suggested_mass = (
                    mass_min * eta / safety_factor
                )

                problems.append(
                    f"  Suggested planet_mass lower bound: "
                    f"> {suggested_mass:.6g} Jupiter masses"
                )

            # Suggest minimum atmospheric pressure
            allowed_log_ratio = (
                log_pressure_ratio * safety_factor / eta
            )

            if "atm_min_pressure" in fit_parameters:

                suggested_P_min = math.exp(
                    math.log(P_bottom_max) - allowed_log_ratio
                )

                problems.append(
                    f"  Suggested atm_min_pressure lower bound: "
                    f"> {suggested_P_min:.6g} Pa"
                )

            # Suggest maximum atmospheric pressure
            if "atm_max_pressure" in fit_parameters:

                suggested_P_max = math.exp(
                    math.log(P_top_min) + allowed_log_ratio
                )

                problems.append(
                    f"  Suggested atm_max_pressure upper bound: "
                    f"< {suggested_P_max:.6g} Pa"
                )

            problems.append(
                "\nAdjust the prior boundaries or the fixed "
                "physical parameters in the YAML configuration."
            )

        # Check parameters that are unconstrained by this model
        for name in ["planet_distance", "planet_sma", "distance"]:

            if name in fit_parameters:

                print(
                    f"WARNING: '{name}' does not constrain the "
                    "transmission spectrum in the current model."
                )

        # Print summary
        print("\nPHYSICAL CONSISTENCY CHECK")
        print(f"Minimum total molecular abundance: {total_mix_min:.6g}")
        print(f"Minimum molecular weight: {mu_min:.4f} amu")
        print(f"Hydrostatic parameter: {eta:.4f}")

        return confirm_problems()
    
    def save_parameter_comparison(self):
        """
        Save the initial atmospheric model parameters and retrieved
        parameter estimates with their asymmetric posterior
        uncertainties in a human-readable TXT file.

        The first section contains all configured planetary, stellar,
        and atmospheric parameters, including those held fixed during
        the retrieval. The second section reports the initial values,
        posterior medians, and lower and upper uncertainties of the
        fitted parameters.

        Returns
        -------
        None

        Notes
        -----
        Retrieved parameters are reported in the same linear or
        logarithmic scale used by the optimizer. Initial values
        represent the model configuration before retrieval and
        are not necessarily the true physical parameter values.

        The method is skipped if no output path is provided.
        """

        if self.output is None:
            return

        txt_path = self.output.with_name(
            f"{self.output.stem}_parameters.txt"
        )

        txt_path.parent.mkdir(parents=True, exist_ok=True)

        solution = self.retrieval_output["solution0"]
        fit_params = solution["fit_params"]

        with open(txt_path, "w") as f:

            f.write(
                f"Atmospheric retrieval - "
                f"{self.parameters['planet_name']}\n\n"
            )

            # Save all input parameters
            f.write("INPUT PARAMETERS\n")
            f.write("-" * 50 + "\n")

            for name, value in self.parameters.items():
                f.write(f"{name:<25}: {value}\n")

            # Save retrieved parameters
            f.write("\n\nRETRIEVED PARAMETERS\n")

            f.write(
                f"{'Parameter':<20}"
                f"{'Input':>16}"
                f"{'Retrieved':>16}"
                f"{'Error (-)':>16}"
                f"{'Error (+)':>16}\n"
            )

            f.write("-" * 84 + "\n")

            for name in self.opt.fit_names:

                initial = self.input_values[name]
                retrieved = fit_params[name]["value"]

                err_minus = fit_params[name]["sigma_m"]
                err_plus = fit_params[name]["sigma_p"]

                f.write(
                    f"{name:<20}"
                    f"{initial:>16.8g}"
                    f"{retrieved:>16.8g}"
                    f"{err_minus:>16.8g}"
                    f"{err_plus:>16.8g}\n"
                )

        print(f"Parameter results saved to: {txt_path}")
if __name__ == "__main__":

    # Import data and files of parameters
    path = Path(__file__).resolve().with_name("GJ486b_spectrum_assignment3_taskB.dat")
    config = {"spectrum_path": path}
    
    # Initialize Spectra Retrieval and call this method
    retrieval = spectra_retrieval(config=config)
    results = retrieval.plot_posterior()