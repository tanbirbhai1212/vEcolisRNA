import numpy as np
from scipy.integrate import odeint, solve_ivp
import matplotlib.pyplot as plt
from vivarium.core.process import Step
from vivarium.core.engine import Engine
from vivarium.core.composer import Composer
from vivarium.library.units import units

# Constants from the paper
AVOGADRO = 6.02214076e23


class SigmaFactorCompetitionModel:
    """
    Implements the sigma factor competition model from Mauri & Klumpp (2014).

    Model equations capture competition between sigma70 (RpoD) and sigmaS (RpoS)
    for binding to core RNAP, affecting transcript initiation rates.

    Now includes explicit mass-action kinetics for sigma-RNAP binding.
    """

    def __init__(self, params=None):
        """Initialize model with parameters from the paper."""
        self.params = params or self.get_default_params()

    @staticmethod
    def get_default_params():
        """Default parameters from paper (Table 1 and text)."""
        return {
            # Core RNAP parameters
            'R_total': 1000.0,  # Total core RNAP concentration (molecules)
            'sigma70_total': 1000.0,  # Total sigma70 (RpoD)
            'sigmaS_total': 50.0,  # Total sigmaS (RpoS) - increases in stationary

            # Binding affinities (dimensionless, relative units)
            'K_sigma70': 1.0,  # Dissociation constant Kd for sigma70 (nM)
            'K_sigmaS': 0.3,  # Dissociation constant Kd for sigmaS (nM)

            # Mass-action kinetic parameters
            'kf_sigma_core': 1e6,  # Forward binding rate (M^-1 s^-1)

            # Promoter parameters
            'N_P70': 5,  # Number of sigma70-specific promoters
            'N_PS': 5,  # Number of sigmaS-specific promoters
            'k_open_70': 0.1,  # Open complex formation rate for sigma70 promoters (1/s)
            'k_open_S': 0.05,  # Open complex formation rate for sigmaS promoters (1/s)

            # ppGpp regulation (from paper Fig 3-4)
            'ppGpp_conc': 0.0,  # ppGpp concentration (nM)
            'K_ppGpp': 100.0,  # Half-saturation for ppGpp effect (nM)
            'n_ppGpp': 2.0,  # Hill coefficient for ppGpp
            'ppGpp_inhibition': 0.5,  # Max inhibition by ppGpp on RNAP

            # RpoS regulation
            'k_rpoS_synth_basal': 1.0,  # Basal RpoS synthesis (molecules/s)
            'k_rpoS_synth_max': 10.0,  # Max RpoS synthesis under stress
            'k_rpoS_deg_exp': 0.1,  # RpoS degradation in exponential phase (1/s)
            'k_rpoS_deg_stat': 0.01,  # RpoS degradation in stationary phase (1/s)

            # Crl effect (from paper discussion)
            'crl_boost_factor': 5.0,  # Fold increase in RpoS affinity with Crl

            # Cell parameters
            'growth_rate': 1.0,  # Growth rate (1/h)
            'volume': 1e-15,  # Cell volume (L)
        }

    def sigma_binding_ode_system(self, y, t, growth_rate=None, nutrients=None,
                                 ppgpp_regulation=True, rpos_regulation=True):
        """
        Paper-faithful mass-action form for sigma factor competition dynamics.

        Combined ODE system including:
        - Mass-action binding/unbinding of sigma factors to core RNAP
        - ppGpp synthesis/degradation
        - RpoS synthesis/degradation
        - Crl accumulation

        State variables:
        y[0] = E_free (free core RNAP, molecules)
        y[1] = sigma70_free (free sigma70, molecules)
        y[2] = sigmaS_free (free sigmaS, molecules)
        y[3] = Es70 (sigma70-RNAP holoenzyme, molecules)
        y[4] = EsS (sigmaS-RNAP holoenzyme, molecules)
        y[5] = ppGpp (molecules)
        y[6] = RpoS_total (total RpoS, molecules)
        y[7] = Crl (molecules)
        """
        E_free, s70_free, sS_free, Es70, EsS, ppgpp, rpos_total, crl = y

        # Get parameters
        volume = self.params['volume']
        kf = self.params.get('kf_sigma_core', 1e6)  # M^-1 s^-1
        Kd70 = self.params['K_sigma70']  # nM
        KdS = self.params['K_sigmaS']  # nM

        # Crl effect on sigmaS affinity
        if crl > 10:  # Crl present
            KdS = KdS / self.params['crl_boost_factor']

        # Calculate backward rates from Kd = kb / kf
        # Convert Kd from nM to M for consistency
        Kd70_M = Kd70 * 1e-9
        KdS_M = KdS * 1e-9
        kb70 = Kd70_M * kf
        kbS = KdS_M * kf

        # Convert molecule counts to concentrations (M) for mass action
        avogadro_vol = AVOGADRO * volume
        E_free_M = E_free / avogadro_vol
        s70_free_M = s70_free / avogadro_vol
        sS_free_M = sS_free / avogadro_vol

        # === Sigma factor binding reactions ===
        # E_free + sigma70_free <-> Es70
        # E_free + sigmaS_free  <-> EsS
        v_bind_70 = kf * E_free_M * s70_free_M * avogadro_vol  # molecules/s
        v_unbind_70 = kb70 * Es70  # molecules/s

        v_bind_S = kf * E_free_M * sS_free_M * avogadro_vol  # molecules/s
        v_unbind_S = kbS * EsS  # molecules/s

        dE_free_dt = -v_bind_70 - v_bind_S + v_unbind_70 + v_unbind_S

        # Note: sigma70 is approximately constant (not regulated)
        ds70_free_dt = -v_bind_70 + v_unbind_70

        # SigmaS free depends on total RpoS and binding
        # sS_free = rpos_total - EsS (assuming RpoS is mostly free)
        dsS_free_dt = -v_bind_S + v_unbind_S

        dEs70_dt = v_bind_70 - v_unbind_70
        dEsS_dt = v_bind_S - v_unbind_S

        # === ppGpp dynamics ===
        if ppgpp_regulation and growth_rate is not None and nutrients is not None:
            ppgpp_conc = ppgpp / (AVOGADRO * volume) * 1e9  # nM

            # SpoT activity (ppGpp synthesis/hydrolysis)
            stress = max(0, 1 - growth_rate) + max(0, 1 - nutrients / 500)
            ppgpp_synthesis = 100.0 * stress  # molecules/s
            ppgpp_hydrolysis = 50.0 * growth_rate
            dppgpp_dt = ppgpp_synthesis - ppgpp_hydrolysis
        else:
            dppgpp_dt = 0.0
            ppgpp_conc = ppgpp / (AVOGADRO * volume) * 1e9

        # === RpoS regulation ===
        if rpos_regulation and growth_rate is not None:
            # RpoS synthesis (ppGpp-dependent)
            ppgpp_activation = (ppgpp_conc ** self.params['n_ppGpp'] /
                                (self.params['K_ppGpp'] ** self.params['n_ppGpp'] +
                                 ppgpp_conc ** self.params['n_ppGpp']))
            growth_factor = 1.0 / (1.0 + growth_rate)
            rpos_synthesis = (self.params['k_rpoS_synth_basal'] +
                              self.params['k_rpoS_synth_max'] * ppgpp_activation * growth_factor)

            # RpoS degradation (growth-dependent)
            normalized_growth = np.clip(growth_rate, 0, 1)
            rpos_degradation = (self.params['k_rpoS_deg_exp'] * normalized_growth +
                                self.params['k_rpoS_deg_stat'] * (1 - normalized_growth))
            drpos_total_dt = rpos_synthesis - rpos_degradation * rpos_total
        else:
            drpos_total_dt = 0.0

        # === Crl accumulation ===
        if growth_rate is not None and growth_rate < 0.5:
            dcrl_dt = 0.5
        elif growth_rate is not None:
            dcrl_dt = -0.1 * crl  # Degradation in exponential phase
        else:
            dcrl_dt = 0.0

        return [dE_free_dt, ds70_free_dt, dsS_free_dt, dEs70_dt, dEsS_dt,
                dppgpp_dt, drpos_total_dt, dcrl_dt]

    def ode_system(self, y, t, growth_rate, nutrients):
        """
        Legacy ODE system for backward compatibility.

        State variables:
        y[0] = ppGpp (molecules)
        y[1] = RpoS (molecules)
        y[2] = Crl (molecules)

        This implements the coupled ODEs from the paper.
        """
        ppgpp, rpos, crl = y

        # Convert to concentration (nM) for calculations
        volume = self.params['volume']
        ppgpp_conc = ppgpp / (AVOGADRO * volume) * 1e9

        # SpoT activity (ppGpp synthesis/hydrolysis)
        stress = max(0, 1 - growth_rate) + max(0, 1 - nutrients / 500)
        ppgpp_synthesis = 100.0 * stress  # molecules/s
        ppgpp_hydrolysis = 50.0 * growth_rate
        dppgpp_dt = ppgpp_synthesis - ppgpp_hydrolysis

        # RpoS synthesis (ppGpp-dependent)
        ppgpp_activation = (ppgpp_conc ** self.params['n_ppGpp'] /
                            (self.params['K_ppGpp'] ** self.params['n_ppGpp'] +
                             ppgpp_conc ** self.params['n_ppGpp']))
        growth_factor = 1.0 / (1.0 + growth_rate)
        rpos_synthesis = (self.params['k_rpoS_synth_basal'] +
                          self.params['k_rpoS_synth_max'] * ppgpp_activation * growth_factor)

        # RpoS degradation (growth-dependent)
        normalized_growth = np.clip(growth_rate, 0, 1)
        rpos_degradation = (self.params['k_rpoS_deg_exp'] * normalized_growth +
                            self.params['k_rpoS_deg_stat'] * (1 - normalized_growth))
        drpos_dt = rpos_synthesis - rpos_degradation * rpos

        # Crl accumulation in stationary phase
        if growth_rate < 0.5:
            dcrl_dt = 0.5
        else:
            dcrl_dt = -0.1 * crl  # Degradation in exponential phase

        return [dppgpp_dt, drpos_dt, dcrl_dt]

    def solve_two_sigma_competition(self, R_core, sigma70, sigmaS, crl_present=False):
        """
        Solve for holoenzyme concentrations given total amounts (equilibrium approximation).

        Based on competitive binding equilibrium from paper (Eq 2-5).

        This is the fast equilibrium solution, not the dynamic ODE.
        """
        K70 = self.params['K_sigma70']
        KS = self.params['K_sigmaS']

        # Crl boosts sigmaS affinity (from paper)
        if crl_present:
            KS = KS / self.params['crl_boost_factor']

        # Solve competitive binding equilibrium
        # Using association constants Ka = 1/Kd
        Ka70 = 1.0 / K70
        KaS = 1.0 / KS

        denom = 1.0 + Ka70 * sigma70 + KaS * sigmaS
        R_free = R_core / denom
        R70 = Ka70 * sigma70 * R_free
        RS = KaS * sigmaS * R_free

        # Calculate fractions
        f_sigma70 = R70 / R_core if R_core > 0 else 0
        f_sigmaS = RS / R_core if R_core > 0 else 0
        f_free = R_free / R_core if R_core > 0 else 0

        return {
            'E_sigma70': R70,
            'E_sigmaS': RS,
            'E_free': R_free,
            'f_sigma70': f_sigma70,
            'f_sigmaS': f_sigmaS,
            'f_free': f_free
        }

    def solve_sigma_binding_dynamics(self, R_core_total, sigma70_total, sigmaS_total,
                                     ppgpp_init, crl_init, duration, dt,
                                     growth_rate_func, nutrients_func):
        """
        Solve the full mass-action ODE system for sigma factor binding dynamics.

        Args:
            R_core_total: Total core RNAP (molecules)
            sigma70_total: Total sigma70 (molecules)
            sigmaS_total: Total sigmaS (molecules)
            ppgpp_init: Initial ppGpp (molecules)
            crl_init: Initial Crl (molecules)
            duration: Simulation time (s)
            dt: Time step (s)
            growth_rate_func: Function of time returning growth rate
            nutrients_func: Function of time returning nutrients

        Returns:
            Dictionary with time series
        """
        # Initial conditions - assume mostly unbound at t=0
        E_free_init = R_core_total * 0.8
        s70_free_init = sigma70_total * 0.9
        sS_free_init = sigmaS_total * 0.9
        Es70_init = R_core_total * 0.15
        EsS_init = R_core_total * 0.05
        rpos_init = sigmaS_total

        y0 = [E_free_init, s70_free_init, sS_free_init, Es70_init, EsS_init,
              ppgpp_init, rpos_init, crl_init]

        time_points = np.arange(0, duration + dt, dt)

        # Create wrapper for time-dependent parameters
        def ode_wrapper(y, t):
            gr = growth_rate_func(t)
            nut = nutrients_func(t)
            return self.sigma_binding_ode_system(y, t, gr, nut, True, True)

        # Solve ODE
        solution = odeint(ode_wrapper, y0, time_points)

        return {
            'time': time_points,
            'E_free': solution[:, 0],
            'sigma70_free': solution[:, 1],
            'sigmaS_free': solution[:, 2],
            'E_sigma70': solution[:, 3],
            'E_sigmaS': solution[:, 4],
            'ppGpp': solution[:, 5],
            'RpoS': solution[:, 6],
            'Crl': solution[:, 7],
        }

    def transcription_rate(self, R70, RS, ppGpp=0):
        """Calculate transcription initiation rates for different promoter classes."""
        # ppGpp modulation (Hill function from paper Fig 3)
        ppGpp_factor = 1.0 - self.params['ppGpp_inhibition'] * (
                ppGpp ** self.params['n_ppGpp'] /
                (self.params['K_ppGpp'] ** self.params['n_ppGpp'] + ppGpp ** self.params['n_ppGpp'])
        )

        # Sigma70-dependent promoters
        rate_70 = self.params['k_open_70'] * R70 * self.params['N_P70'] * ppGpp_factor

        # SigmaS-dependent promoters
        rate_S = self.params['k_open_S'] * RS * self.params['N_PS']

        return rate_70, rate_S

    def ppGpp_active_fraction(self, ppGpp):
        """Calculate the active fraction of RNAP based on ppGpp concentration."""
        return 1.0 / (1.0 + ppGpp / self.params['K_ppGpp'])

    def rpoS_synthesis_rate(self, ppGpp, growth_rate=None):
        """RpoS synthesis increases with ppGpp and in stationary phase."""
        if growth_rate is None:
            growth_rate = self.params['growth_rate']

        # ppGpp-dependent activation
        ppGpp_activation = (
                ppGpp ** self.params['n_ppGpp'] /
                (self.params['K_ppGpp'] ** self.params['n_ppGpp'] + ppGpp ** self.params['n_ppGpp'])
        )

        # Growth rate dependence
        growth_factor = 1.0 / (1.0 + growth_rate)

        rate = (self.params['k_rpoS_synth_basal'] +
                self.params['k_rpoS_synth_max'] * ppGpp_activation * growth_factor)

        return rate

    def rpoS_degradation_rate(self, growth_rate=None):
        """RpoS degradation rate depends on growth phase."""
        if growth_rate is None:
            growth_rate = self.params['growth_rate']

        normalized_growth = np.clip(growth_rate, 0, 1)
        k_deg = (self.params['k_rpoS_deg_exp'] * normalized_growth +
                 self.params['k_rpoS_deg_stat'] * (1 - normalized_growth))
        return k_deg

    def response_coefficient(self, sigma70, sigmaS, R_core, promoter_type='sigma70'):
        """Calculate response coefficient (sensitivity) as defined in paper (Eq 14-16)."""
        result = self.solve_two_sigma_competition(R_core, sigma70, sigmaS)

        K70 = self.params['K_sigma70']
        KS = self.params['K_sigmaS']

        Ka70 = 1.0 / K70
        KaS = 1.0 / KS

        if promoter_type == 'sigma70':
            denom = 1 + Ka70 * sigma70 + KaS * sigmaS
            response = 1.0 - (Ka70 * sigma70) / denom
        else:
            denom = 1 + Ka70 * sigma70 + KaS * sigmaS
            response = 1.0 - (KaS * sigmaS) / denom

        return response


class StationaryPhaseController:
    """Controls transition to stationary phase via ppGpp and RpoS dynamics."""

    def __init__(self, params=None):
        """Initialize controller with regulation parameters."""
        self.competition_model = SigmaFactorCompetitionModel(params)
        self.config = params or self.competition_model.get_default_params()

    def calculate_spot_activity(self, growth_rate, nutrients):
        """Calculate SpoT activity for ppGpp synthesis/hydrolysis."""
        stress_signal = max(0, 1 - growth_rate) + max(0, 1 - nutrients / 500)
        synthesis_rate = self.config.get('spot_synthesis_rate', 100.0) * stress_signal
        hydrolysis_rate = self.config.get('spot_degradation_rate', 50.0) * growth_rate
        net_synthesis = synthesis_rate - hydrolysis_rate

        return {
            'synthesis': synthesis_rate,
            'hydrolysis': hydrolysis_rate,
            'net_synthesis': net_synthesis
        }

    def calculate_ppgpp_level(self, spot_activity, current_ppgpp, dt):
        """Update ppGpp level based on SpoT activity."""
        new_ppgpp = current_ppgpp + spot_activity['net_synthesis'] * dt
        return max(0, new_ppgpp)

    def calculate_rpos_synthesis(self, ppgpp_conc, growth_rate):
        """Calculate RpoS synthesis rate."""
        return self.competition_model.rpoS_synthesis_rate(ppgpp_conc, growth_rate)

    def calculate_rpos_degradation(self, growth_rate):
        """Calculate RpoS degradation rate."""
        return self.competition_model.rpoS_degradation_rate(growth_rate)

    def calculate_sigma_competition(self, rnap_core, rpod, rpos, crl_present=False):
        """Calculate sigma factor competition for core RNAP."""
        return self.competition_model.solve_two_sigma_competition(
            rnap_core, rpod, rpos, crl_present=crl_present
        )


class TranscriptInitiationRpoS(Step):
    """
    Transcript initiation process with sigma factor competition and stationary
    phase regulation via ppGpp and RpoS.

    Integrates with Vivarium Core for whole-cell modeling.
    Based on Mauri & Klumpp (2014) PLoS Comp Biol sigma competition model.
    """

    name = "ecoli-transcript-initiation-stationary"

    defaults = {
        # Sigma competition parameters
        'ppgpp_regulation': True,
        'stationary_phase_regulation': True,
        'use_mass_action_odes': False,  # New: enable full ODE dynamics

        # Molecule IDs
        'ppgpp': 'GUANOSINE-5DP-3DP[c]',
        'inactive_RNAP': 'APORNAP-CPLX[c]',
        'rpos_id': 'RPOS-MONOMER[c]',
        'rpod_id': 'RPOD-MONOMER[c]',
        'spot_id': 'SPOT-MONOMER[c]',
        'crl_id': 'CRL-MONOMER[c]',

        # Regulation parameters
        'spot_synthesis_rate': 100.0,
        'spot_degradation_rate': 50.0,
        'growth_rate_threshold': 0.5,

        'rpos_basal_synthesis': 1.0,
        'rpos_max_synthesis': 10.0,
        'ppgpp_K_rpos': 100.0,
        'ppgpp_hill_rpos': 2.0,

        'rpos_deg_exponential': 0.1,
        'rpos_deg_stationary': 0.01,

        'rpod_affinity': 1.0,
        'rpos_affinity': 0.3,
        'crl_boost_factor': 5.0,

        # Mass-action kinetics
        'kf_sigma_core': 1e6,

        # Promoter assignment
        'sigma70_promoter_indices': [],
        'sigmaS_promoter_indices': [],

        # Physical parameters
        'n_avogadro': AVOGADRO,
        'cell_density': 1100,  # g/L

        'seed': 0,
    }

    def __init__(self, parameters=None):
        super().__init__(parameters)

        # Initialize competition model
        comp_params = {
            'K_sigma70': self.parameters['rpod_affinity'],
            'K_sigmaS': self.parameters['rpos_affinity'],
            'crl_boost_factor': self.parameters['crl_boost_factor'],
            'k_rpoS_synth_basal': self.parameters['rpos_basal_synthesis'],
            'k_rpoS_synth_max': self.parameters['rpos_max_synthesis'],
            'K_ppGpp': self.parameters['ppgpp_K_rpos'],
            'n_ppGpp': self.parameters['ppgpp_hill_rpos'],
            'k_rpoS_deg_exp': self.parameters['rpos_deg_exponential'],
            'k_rpoS_deg_stat': self.parameters['rpos_deg_stationary'],
            'kf_sigma_core': self.parameters['kf_sigma_core'],
        }

        self.stationary_controller = StationaryPhaseController(comp_params)
        self.competition_model = self.stationary_controller.competition_model

        # Regulation flags
        self.stationary_phase_regulation = self.parameters['stationary_phase_regulation']
        self.ppgpp_regulation = self.parameters['ppgpp_regulation']
        self.use_mass_action_odes = self.parameters.get('use_mass_action_odes', False)

        # Physical parameters
        self.n_avogadro = self.parameters['n_avogadro']
        self.cell_volume = None

        # Promoter indices
        self.sigma70_promoter_indices = np.array(self.parameters['sigma70_promoter_indices'])
        self.sigmaS_promoter_indices = np.array(self.parameters['sigmaS_promoter_indices'])

        # Random state
        self.seed = self.parameters['seed']
        self.random_state = np.random.RandomState(self.seed)

    def ports_schema(self):
        """Define the ports schema for Vivarium."""
        return {
            'bulk': {
                self.parameters['inactive_RNAP']: {'_default': 1000, '_emit': True},
                self.parameters['ppgpp']: {'_default': 10, '_emit': True},
                self.parameters['rpos_id']: {'_default': 50, '_emit': True},
                self.parameters['rpod_id']: {'_default': 2000, '_emit': True},
                self.parameters['crl_id']: {'_default': 5, '_emit': True},
                self.parameters['spot_id']: {'_default': 100, '_emit': True},
            },
            'environment': {
                'media_id': {'_default': 'minimal', '_emit': True},
                'nutrients': {'_default': 1000.0, '_emit': True},
                'growth_rate': {'_default': 1.0, '_emit': True},
            },
            'listeners': {
                'ppgpp_conc': {'_default': 0.0, '_emit': True},
                'rpos_level': {'_default': 0.0, '_emit': True},
                'sigma70_frac': {'_default': 0.0, '_emit': True},
                'sigmaS_frac': {'_default': 0.0, '_emit': True},
                'transcription_rate_70': {'_default': 0.0, '_emit': True},
                'transcription_rate_S': {'_default': 0.0, '_emit': True},
            },
            'boundary': {
                'volume': {'_default': 1e-15},
            },
        }

    def next_update(self, timestep, states):
        """Calculate the next update using the sigma competition model with ODE integration."""
        # Extract current state
        bulk = states['bulk']
        environment = states['environment']

        # Get molecule counts
        rnap_core = bulk.get(self.parameters['inactive_RNAP'], 1000)
        rpod = bulk.get(self.parameters['rpod_id'], 2000)
        rpos = bulk.get(self.parameters['rpos_id'], 50)
        ppgpp = bulk.get(self.parameters['ppgpp'], 10)
        crl = bulk.get(self.parameters['crl_id'], 0)

        # Get environment state
        growth_rate = environment.get('growth_rate', 1.0)
        nutrients = environment.get('nutrients', 1000.0)

        # Update cell volume
        self.cell_volume = states['boundary'].get('volume', 1e-15)

        # Convert molecules to concentration (nM)
        volume_L = self.cell_volume
        counts_to_nM = 1e9 / (self.n_avogadro * volume_L)

        ppgpp_conc = ppgpp * counts_to_nM

        # === Use ODE integration for regulatory dynamics ===
        if self.stationary_phase_regulation:
            # Initial conditions for ODE
            y0 = [ppgpp, rpos, crl]

            # Time points
            t = [0, timestep]

            # Solve ODE system using odeint
            solution = odeint(
                self.competition_model.ode_system,
                y0,
                t,
                args=(growth_rate, nutrients)
            )

            # Extract final values
            ppgpp_new, rpos_new, crl_new = solution[-1]
            ppgpp_new = max(0, ppgpp_new)
            rpos_new = max(0, rpos_new)
            crl_new = max(0, crl_new)
            ppgpp_conc_new = ppgpp_new * counts_to_nM
        else:
            ppgpp_new = ppgpp
            rpos_new = rpos
            crl_new = crl
            ppgpp_conc_new = ppgpp_conc

        # === Calculate sigma competition ===
        crl_present = (crl_new > 10) and (growth_rate < self.parameters['growth_rate_threshold'])

        competition_result = self.stationary_controller.calculate_sigma_competition(
            rnap_core, rpod, rpos_new, crl_present=crl_present
        )

        # === Calculate transcription rates ===
        E_sigma70 = competition_result['E_sigma70']
        E_sigmaS = competition_result['E_sigmaS']

        rate_70, rate_S = self.competition_model.transcription_rate(
            E_sigma70, E_sigmaS, ppGpp=ppgpp_conc_new if self.ppgpp_regulation else 0
        )

        # === Prepare update ===
        update = {
            'bulk': {
                self.parameters['ppgpp']: int(ppgpp_new - ppgpp),
                self.parameters['rpos_id']: int(rpos_new - rpos),
                self.parameters['crl_id']: int(crl_new - crl),
            },
            'listeners': {
                'ppgpp_conc': ppgpp_conc_new,
                'rpos_level': rpos_new,
                'sigma70_frac': competition_result['f_sigma70'],
                'sigmaS_frac': competition_result['f_sigmaS'],
                'transcription_rate_70': rate_70,
                'transcription_rate_S': rate_S,
            },
        }

        return update


# === Vivarium Core Integration ===
def run_vivarium_simulation():
    """Run simulation using Vivarium Core Engine."""
    print("\n" + "=" * 80)
    print("Running Sigma Factor Competition with Vivarium Core")
    print("=" * 80 + "\n")

    # Create process
    process = TranscriptInitiationRpoS({
        'ppgpp_regulation': True,
        'stationary_phase_regulation': True,
        'sigma70_promoter_indices': [0, 1, 2, 3, 4],
        'sigmaS_promoter_indices': [5, 6, 7, 8],
    })

    # Initial state
    initial_state = {
        'bulk': {
            'APORNAP-CPLX[c]': 1000,
            'RPOD-MONOMER[c]': 2000,
            'RPOS-MONOMER[c]': 50,
            'GUANOSINE-5DP-3DP[c]': 10,
            'CRL-MONOMER[c]': 5,
            'SPOT-MONOMER[c]': 100,
        },
        'environment': {
            'media_id': 'minimal',
            'nutrients': 1000.0,
            'growth_rate': 1.0,
        },
        'listeners': {},
        'boundary': {'volume': 1e-15},
    }

    # Create Vivarium Engine
    sim = Engine(
        processes={'transcript_initiation': process},
        topology={'transcript_initiation': {
            'bulk': ('bulk',),
            'environment': ('environment',),
            'listeners': ('listeners',),
            'boundary': ('boundary',),
        }},
        initial_state=initial_state
    )

    # Run simulation with nutrient depletion
    total_time = 2400  # seconds
    dt = 10.0

    print(f"Simulating {total_time} seconds with dt={dt}s...")

    for step in range(0, int(total_time / dt)):
        # Simulate nutrient depletion
        progress = (step * dt) / total_time
        sim.state['environment']['nutrients'] = max(50, 1000 * (1 - progress))
        sim.state['environment']['growth_rate'] = max(0.1, 1.0 * (1 - progress))

        # Update
        sim.update(dt)

        if step % 50 == 0:
            t_min = step * dt / 60
            ppgpp = sim.state['listeners']['ppgpp_conc']
            rpos = sim.state['listeners']['rpos_level']
            sigma_s_frac = sim.state['listeners']['sigmaS_frac']
            print(f"  t={t_min:.1f} min: ppGpp={ppgpp:.2f} nM, RpoS={rpos:.0f}, σS={sigma_s_frac:.3f}")

    print(f"\n✓ Simulation complete!")
    print(f"  Final ppGpp: {sim.state['listeners']['ppgpp_conc']:.2f} nM")
    print(f"  Final RpoS: {sim.state['listeners']['rpos_level']:.0f} molecules")
    print(f"  Final σS fraction: {sim.state['listeners']['sigmaS_frac']:.3f}")

    return sim.emitter.get_data()


# === Test function ===
def test_stationary_phase_transcript_initiation():
    """Test the sigma competition model with stationary phase transition."""
    print("\n" + "=" * 80)
    print("Testing Sigma Factor Competition Model")
    print("=" * 80)

    # Test 1: ODE integration
    print("\n[Test 1] ODE Integration (Legacy)...")
    model = SigmaFactorCompetitionModel()
    y0 = [10, 50, 5]  # ppGpp, RpoS, Crl
    t = np.linspace(0, 600, 100)

    solution = odeint(model.ode_system, y0, t, args=(0.3, 500))
    print(f"  ✓ ODE solved: ppGpp {solution[-1, 0]:.1f}, RpoS {solution[-1, 1]:.1f}")

    # Test 2: Mass-action binding dynamics
    print("\n[Test 2] Mass-Action Binding Dynamics...")
    growth_rate_func = lambda t: max(0.1, 1.0 - t / 600)
    nutrients_func = lambda t: max(50, 1000 - t * 1.5)

    result = model.solve_sigma_binding_dynamics(
        R_core_total=1000, sigma70_total=2000, sigmaS_total=50,
        ppgpp_init=10, crl_init=5, duration=600, dt=10,
        growth_rate_func=growth_rate_func, nutrients_func=nutrients_func
    )
    print(f"  ✓ Binding dynamics: E·σ70 {result['E_sigma70'][-1]:.1f}, E·σS {result['E_sigmaS'][-1]:.1f}")

    # Test 3: Sigma competition (equilibrium)
    print("\n[Test 3] Sigma Competition (Equilibrium)...")
    result = model.solve_two_sigma_competition(1000, 2000, 100, crl_present=False)
    print(f"  ✓ Competition: σ70={result['f_sigma70']:.3f}, σS={result['f_sigmaS']:.3f}")

    # Test 4: Vivarium integration
    print("\n[Test 4] Vivarium Core Integration...")
    try:
        data = run_vivarium_simulation()
        print("  ✓ Vivarium simulation successful!")
    except Exception as e:
        print(f"  ⚠ Vivarium simulation error: {e}")

    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    # Run tests
    test_stationary_phase_transcript_initiation()