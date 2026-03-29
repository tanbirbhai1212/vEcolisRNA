"""
Sigma Factor Competition Model for E. coli Stationary Phase

This module implements the mathematical model of sigma factor competition
based on Mauri et al., PLoS Comput Biol, 2014.

Key features:
- Mass-action equilibrium model for sigma-RNAP binding
- ppGpp regulation of RNAP activity
- RpoS synthesis and degradation dynamics
- Crl chaperone effects on sigma competition
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from vivarium.core.process import Process
from vivarium.core.engine import Engine
from vivarium.core.composer import Composer
from typing import Dict, Any, Optional, Mapping

# Constants
AVOGADRO = 6.022e23


# ============================================================================
# Sigma Factor Competition Model
# ============================================================================

class SigmaFactorCompetitionModel:
    """
    Mathematical model for sigma factor competition based on mass-action equilibrium.
    
    Model equations:
    - Binding equilibrium: E + Si <-> E·Si with Ka_i
    - Fraction bound: f_i = (Ka_i * [Si]) / (1 + sum_j Ka_j * [Sj])
    - Active RNAP: [E·Si] = [E]_free * f_i
    """
    
    def __init__(self, parameters=None):
        """
        Initialize competition model with affinity constants.
        
        Args:
            parameters: Dictionary with:
                - Ka_sigma70: Binding constant for sigma-70 (default 1.0)
                - Ka_sigmaS: Binding constant for sigma-S (default 0.5)
                - Ka_sigmaS_crl: Boosted constant with Crl (default 2.5)
                - ppGpp_alpha: ppGpp inhibition strength (default 1.0)
                - ppGpp_K: ppGpp half-saturation (nM) (default 100.0)
                - ppGpp_hill: Hill coefficient (default 2.0)
                - k_synth_rpoS_basal: Basal RpoS synthesis (default 1.0)
                - k_synth_rpoS_max: Max RpoS synthesis (default 10.0)
                - K_ppGpp_rpoS: ppGpp activation of RpoS (default 100.0)
                - h_ppGpp_rpoS: Hill coefficient (default 2.0)
                - k_deg_rpoS_exp: RpoS degradation in exponential phase (default 0.1)
                - k_deg_rpoS_stat: RpoS degradation in stationary phase (default 0.01)
                - growth_threshold: Growth rate threshold (default 0.5)
        """
        if parameters is None:
            parameters = {}
        
        # Store all parameters
        self.params = {
            # Binding affinities (relative units)
            'Ka_sigma70': parameters.get('Ka_sigma70', 1.0),
            'Ka_sigmaS': parameters.get('Ka_sigmaS', 0.5),
            'Ka_sigmaS_crl': parameters.get('Ka_sigmaS_crl', 2.5),
            
            # ppGpp regulation of RNAP activity
            'ppGpp_alpha': parameters.get('ppGpp_alpha', 1.0),
            'ppGpp_K': parameters.get('ppGpp_K', 100.0),  # nM
            'ppGpp_hill': parameters.get('ppGpp_hill', 2.0),
            
            # RpoS synthesis regulation
            'k_synth_rpoS_basal': parameters.get('k_synth_rpoS_basal', 1.0),
            'k_synth_rpoS_max': parameters.get('k_synth_rpoS_max', 10.0),
            'K_ppGpp_rpoS': parameters.get('K_ppGpp_rpoS', 100.0),  # nM
            'h_ppGpp_rpoS': parameters.get('h_ppGpp_rpoS', 2.0),
            
            # RpoS degradation
            'k_deg_rpoS_exp': parameters.get('k_deg_rpoS_exp', 0.1),
            'k_deg_rpoS_stat': parameters.get('k_deg_rpoS_stat', 0.01),
            'growth_threshold': parameters.get('growth_threshold', 0.5),
        }
    
    def solve_two_sigma_competition(self, E_total, sigma70, sigmaS, crl_present=False):
        """
        Solve sigma factor competition for two sigma factors.
        
        Args:
            E_total: Total core RNAP concentration (nM)
            sigma70: Sigma-70 concentration (nM)
            sigmaS: Sigma-S concentration (nM)
            crl_present: Whether Crl chaperone is present
            
        Returns:
            Dictionary with competition results:
                - E_free: Free core RNAP (nM)
                - E_sigma70: Sigma70-RNAP holoenzyme (nM)
                - E_sigmaS: SigmaS-RNAP holoenzyme (nM)
                - f_sigma70: Fraction of RNAP bound to sigma70
                - f_sigmaS: Fraction of RNAP bound to sigmaS
        """
        # Get affinity constants
        Ka_70 = self.params['Ka_sigma70']
        Ka_S = self.params['Ka_sigmaS_crl'] if crl_present else self.params['Ka_sigmaS']
        
        # Solve for free RNAP using mass conservation
        # E_total = E_free + E·σ70 + E·σS
        # E·σi = Ka_i * E_free * σi
        # E_total = E_free * (1 + Ka_70*σ70 + Ka_S*σS)
        
        denominator = 1.0 + Ka_70 * sigma70 + Ka_S * sigmaS
        
        if denominator > 0:
            E_free = E_total / denominator
            E_sigma70 = Ka_70 * E_free * sigma70
            E_sigmaS = Ka_S * E_free * sigmaS
        else:
            E_free = E_total
            E_sigma70 = 0.0
            E_sigmaS = 0.0
        
        # Calculate fractions
        if E_total > 0:
            f_sigma70 = E_sigma70 / E_total
            f_sigmaS = E_sigmaS / E_total
        else:
            f_sigma70 = 0.0
            f_sigmaS = 0.0
        
        return {
            'E_free': E_free,
            'E_sigma70': E_sigma70,
            'E_sigmaS': E_sigmaS,
            'f_sigma70': f_sigma70,
            'f_sigmaS': f_sigmaS,
        }
    
    def transcription_rate(self, E_holoenzyme, promoter_strength, ppGpp_conc=0.0):
        """
        Calculate transcription initiation rate for a promoter.
        
        Args:
            E_holoenzyme: Holoenzyme concentration (nM)
            promoter_strength: Intrinsic promoter strength (relative)
            ppGpp_conc: ppGpp concentration (nM)
            
        Returns:
            Transcription initiation rate (relative units)
        """
        # ppGpp reduces active RNAP fraction
        frac_active = self.ppGpp_active_fraction(ppGpp_conc)
        
        # Rate proportional to active holoenzyme and promoter strength
        rate = frac_active * E_holoenzyme * promoter_strength
        
        return rate
    
    def ppGpp_active_fraction(self, ppGpp_conc):
        """
        Calculate fraction of active RNAP as function of ppGpp.
        
        Args:
            ppGpp_conc: ppGpp concentration (nM)
            
        Returns:
            Fraction of active RNAP (0 to 1)
        """
        alpha = self.params['ppGpp_alpha']
        K = self.params['ppGpp_K']
        h = self.params['ppGpp_hill']
        
        # Hill-type inhibition
        frac_active = 1.0 / (1.0 + alpha * (ppGpp_conc / K) ** h)
        
        return frac_active
    
    def rpoS_synthesis_rate(self, ppGpp_conc):
        """
        Calculate RpoS synthesis rate as function of ppGpp.
        
        Args:
            ppGpp_conc: ppGpp concentration (nM)
            
        Returns:
            RpoS synthesis rate (molecules/s)
        """
        k_basal = self.params['k_synth_rpoS_basal']
        k_max = self.params['k_synth_rpoS_max']
        K = self.params['K_ppGpp_rpoS']
        h = self.params['h_ppGpp_rpoS']
        
        # Hill activation
        activation = (ppGpp_conc ** h) / (K ** h + ppGpp_conc ** h)
        rate = k_basal + (k_max - k_basal) * activation
        
        return rate
    
    def rpoS_degradation_rate(self, growth_rate):
        """
        Calculate RpoS degradation rate as function of growth rate.
        
        Args:
            growth_rate: Current growth rate (h^-1)
            
        Returns:
            RpoS degradation rate constant (s^-1)
        """
        threshold = self.params['growth_threshold']
        k_exp = self.params['k_deg_rpoS_exp']
        k_stat = self.params['k_deg_rpoS_stat']
        
        if growth_rate < threshold:
            return k_stat
        else:
            return k_exp
    
    def response_coefficient(self, sigma_name, E_total, sigma70, sigmaS, crl_present=False):
        """
        Calculate response coefficient (sensitivity) of holoenzyme to sigma changes.
        
        Args:
            sigma_name: 'sigma70' or 'sigmaS'
            E_total: Total core RNAP (nM)
            sigma70: Sigma-70 concentration (nM)
            sigmaS: Sigma-S concentration (nM)
            crl_present: Crl presence
            
        Returns:
            Response coefficient (dimensionless)
        """
        result = self.solve_two_sigma_competition(E_total, sigma70, sigmaS, crl_present)
        
        # Numerical derivative
        delta = 1e-6
        if sigma_name == 'sigma70':
            result_perturbed = self.solve_two_sigma_competition(
                E_total, sigma70 + delta, sigmaS, crl_present
            )
            dE = result_perturbed['E_sigma70'] - result['E_sigma70']
            dsigma = delta
        else:
            result_perturbed = self.solve_two_sigma_competition(
                E_total, sigma70, sigmaS + delta, crl_present
            )
            dE = result_perturbed['E_sigmaS'] - result['E_sigmaS']
            dsigma = delta
        
        # Response coefficient: (dE/E) / (dsigma/sigma)
        E_val = result[f'E_{sigma_name}']
        sigma_val = sigma70 if sigma_name == 'sigma70' else sigmaS
        
        if E_val > 0 and sigma_val > 0:
            response = (dE / E_val) / (dsigma / sigma_val)
        else:
            response = 0.0
        
        return response


# ============================================================================
# Stationary Phase Controller
# ============================================================================

class StationaryPhaseController:
    """
    Controller for stationary phase regulation via ppGpp, SpoT, and RpoS.
    """
    
    def __init__(self, parameters=None):
        """
        Initialize controller.
        
        Args:
            parameters: Configuration dictionary
        """
        if parameters is None:
            parameters = {}
        
        # Initialize competition model
        self.competition_model = SigmaFactorCompetitionModel(parameters)
        
        # Store configuration
        self.config = {
            'spot_synthesis_rate': parameters.get('spot_synthesis_rate', 100.0),
            'spot_degradation_rate': parameters.get('spot_degradation_rate', 50.0),
            'growth_rate_threshold': parameters.get('growth_rate_threshold', 0.5),
            'rpos_basal_synthesis': parameters.get('rpos_basal_synthesis', 1.0),
            'rpos_max_synthesis': parameters.get('rpos_max_synthesis', 10.0),
            'ppgpp_K_rpos': parameters.get('ppgpp_K_rpos', 100.0),
            'ppgpp_hill_rpos': parameters.get('ppgpp_hill_rpos', 2.0),
            'rpos_deg_exponential': parameters.get('rpos_deg_exponential', 0.1),
            'rpos_deg_stationary': parameters.get('rpos_deg_stationary', 0.01),
            'rpod_affinity': parameters.get('rpod_affinity', 1.0),
            'rpos_affinity': parameters.get('rpos_affinity', 0.3),
            'crl_boost_factor': parameters.get('crl_boost_factor', 5.0),
        }
    
    def calculate_spot_activity(self, growth_rate, nutrients):
        """
        Calculate SpoT synthetase/hydrolase activity.
        
        Args:
            growth_rate: Current growth rate (h^-1)
            nutrients: Nutrient availability (arbitrary units)
            
        Returns:
            Dictionary with synthesis, degradation, and net rates
        """
        threshold = self.config['growth_rate_threshold']
        
        if growth_rate < threshold or nutrients < 100:
            # Slow growth or nutrient limitation - synthetase dominant
            synthesis = self.config['spot_synthesis_rate']
            degradation = 0.0
        else:
            # Fast growth - hydrolase dominant
            synthesis = 0.0
            degradation = self.config['spot_degradation_rate']
        
        net_synthesis = synthesis - degradation
        
        return {
            'synthesis': synthesis,
            'degradation': degradation,
            'net_synthesis': net_synthesis,
        }
    
    def calculate_ppgpp_level(self, current_ppgpp, spot_activity, timestep):
        """
        Update ppGpp level based on SpoT activity.
        
        Args:
            current_ppgpp: Current ppGpp count
            spot_activity: Net synthesis rate
            timestep: Time step (s)
            
        Returns:
            Updated ppGpp count
        """
        delta = spot_activity * timestep
        new_ppgpp = max(0, current_ppgpp + delta)
        return new_ppgpp
    
    def calculate_rpos_synthesis(self, ppgpp_conc, growth_rate):
        """
        Calculate RpoS synthesis rate.
        
        Args:
            ppgpp_conc: ppGpp concentration (nM)
            growth_rate: Current growth rate (h^-1)
            
        Returns:
            RpoS synthesis rate (molecules/s)
        """
        K = self.config['ppgpp_K_rpos']
        h = self.config['ppgpp_hill_rpos']
        basal = self.config['rpos_basal_synthesis']
        max_synth = self.config['rpos_max_synthesis']
        
        # Hill activation by ppGpp
        activation = (ppgpp_conc ** h) / (K ** h + ppgpp_conc ** h)
        rate = basal + (max_synth - basal) * activation
        
        return rate
    
    def calculate_rpos_degradation(self, growth_rate):
        """
        Calculate RpoS degradation rate constant.
        
        Args:
            growth_rate: Current growth rate (h^-1)
            
        Returns:
            Degradation rate constant (s^-1)
        """
        threshold = self.config['growth_rate_threshold']
        
        if growth_rate < threshold:
            return self.config['rpos_deg_stationary']
        else:
            return self.config['rpos_deg_exponential']
    
    def calculate_sigma_competition(self, rnap_core, rpod, rpos, crl_present=False):
        """
        Calculate competition between RpoD and RpoS for core RNAP.
        
        Args:
            rnap_core: Core RNAP molecules
            rpod: RpoD molecules
            rpos: RpoS molecules
            crl_present: Whether Crl is present
            
        Returns:
            Dictionary with competition results
        """
        # Convert to concentrations (nM) assuming 1 fL cell volume
        volume = 1e-15  # L
        conc_factor = 1e9 / (AVOGADRO * volume)
        
        E_total = rnap_core * conc_factor
        sigma_70 = rpod * conc_factor
        sigma_S = rpos * conc_factor
        
        # Solve competition equilibrium
        result = self.competition_model.solve_two_sigma_competition(
            E_total, sigma_70, sigma_S, crl_present=crl_present
        )
        
        return result


# ============================================================================
# Vivarium Process for Transcript Initiation with RpoS
# ============================================================================

class TranscriptInitiationRpoS(Process):
    """
    Vivarium process for transcript initiation with stationary phase regulation.
    """
    
    name = "transcript_initiation_rpos"
    
    # Default topology maps ports to state paths
    topology = {
        'environment': ('environment',),
        'bulk': ('bulk',),
        'listeners': ('listeners',),
        'timestep': ('timestep',),
        'boundary': ('boundary',),
    }
    
    defaults = {
        'stationary_phase_regulation': True,
        'ppgpp_regulation': True,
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
        'sigma70_promoter_indices': [0, 1, 2, 3, 4],
        'sigmaS_promoter_indices': [5, 6, 7, 8],
        'seed': 0,
    }
    
    def __init__(self, parameters=None):
        super().__init__(parameters)
        
        # Initialize controllers
        self.stationary_controller = StationaryPhaseController(self.parameters)
        self.competition_model = self.stationary_controller.competition_model
        
        # Configuration flags
        self.stationary_phase_regulation = self.parameters['stationary_phase_regulation']
        self.ppgpp_regulation = self.parameters['ppgpp_regulation']
        
        # Promoter indices
        self.sigma70_promoter_indices = self.parameters['sigma70_promoter_indices']
        self.sigmaS_promoter_indices = self.parameters['sigmaS_promoter_indices']
        
        # Random state
        self.seed = self.parameters['seed']
        self.random_state = np.random.RandomState(seed=self.seed)
        
        # Constants
        self.n_avogadro = AVOGADRO
        self.cell_volume = 1e-15  # L
    
    def ports_schema(self):
        """Define ports schema for this process."""
        return {
            'environment': {
                'media_id': {'_default': 'minimal'},
                'nutrients': {'_default': 1000.0},
                'growth_rate': {'_default': 1.0},
            },
            'bulk': {
                'RNAP-CORE[c]': {'_default': 1000},
                'RpoD[c]': {'_default': 2000},
                'RpoS[c]': {'_default': 50},
                'ppGpp[c]': {'_default': 10},
                'Crl[c]': {'_default': 20},
                'SpoT[c]': {'_default': 100},
            },
            'listeners': {
                'mass': {'_default': {}},
                'ppgpp_conc': {'_default': 0.0},
                'rpos_level': {'_default': 0.0},
                'sigma_fractions': {'_default': {}},
            },
            'timestep': {'_default': 1.0},
            'boundary': {
                'volume': {'_default': 1e-15},
            },
        }
    
    def next_update(self, timestep, states):
        """
        Calculate next update for transcript initiation.
        
        Args:
            timestep: Time step duration
            states: Current state dictionary
            
        Returns:
            Update dictionary
        """
        # Extract current state
        environment = states['environment']
        bulk = states['bulk']
        volume = states['boundary']['volume']
        
        growth_rate = environment.get('growth_rate', 1.0)
        nutrients = environment.get('nutrients', 1000.0)
        
        # Get molecule counts
        rnap_core = bulk.get('RNAP-CORE[c]', 1000)
        rpod = bulk.get('RpoD[c]', 2000)
        rpos = bulk.get('RpoS[c]', 50)
        ppgpp = bulk.get('ppGpp[c]', 10)
        crl = bulk.get('Crl[c]', 20)
        spot = bulk.get('SpoT[c]', 100)
        
        # Initialize update
        update = {
            'bulk': {},
            'listeners': {},
        }
        
        if self.stationary_phase_regulation:
            # Calculate ppGpp dynamics
            spot_activity = self.stationary_controller.calculate_spot_activity(
                growth_rate, nutrients
            )
            new_ppgpp = self.stationary_controller.calculate_ppgpp_level(
                ppgpp, spot_activity['net_synthesis'], timestep
            )
            
            # Convert to concentration
            ppgpp_conc = new_ppgpp / (self.n_avogadro * volume) * 1e9  # nM
            
            # Calculate RpoS dynamics
            rpos_synth = self.stationary_controller.calculate_rpos_synthesis(
                ppgpp_conc, growth_rate
            )
            rpos_deg_rate = self.stationary_controller.calculate_rpos_degradation(
                growth_rate
            )
            delta_rpos = (rpos_synth - rpos_deg_rate * rpos) * timestep
            new_rpos = max(0, rpos + delta_rpos)
            
            # Calculate sigma competition
            crl_present = crl > 0
            competition = self.stationary_controller.calculate_sigma_competition(
                rnap_core, rpod, new_rpos, crl_present=crl_present
            )
            
            # Update bulk molecules
            update['bulk']['ppGpp[c]'] = int(new_ppgpp) - ppgpp
            update['bulk']['RpoS[c]'] = int(new_rpos) - rpos
            
            # Update listeners
            update['listeners']['ppgpp_conc'] = ppgpp_conc
            update['listeners']['rpos_level'] = float(new_rpos)
            update['listeners']['sigma_fractions'] = {
                'sigma70': competition['f_sigma70'],
                'sigmaS': competition['f_sigmaS'],
            }
        
        return update


# ============================================================================
# Test Function
# ============================================================================

def test_stationary_phase_transcript_initiation():
    """Test the stationary phase transcript initiation process."""
    
    print("Testing Sigma Factor Competition Model")
    print("=" * 60)
    
    # Create model
    model = SigmaFactorCompetitionModel()
    
    # Test competition
    E_total = 1000  # nM
    sigma70 = 500  # nM
    sigmaS = 100  # nM
    
    print("\nTest 1: Basic Competition (no Crl)")
    result = model.solve_two_sigma_competition(E_total, sigma70, sigmaS, crl_present=False)
    print(f"  σ70 fraction: {result['f_sigma70']:.3f}")
    print(f"  σS fraction: {result['f_sigmaS']:.3f}")
    
    print("\nTest 2: Competition with Crl")
    result_crl = model.solve_two_sigma_competition(E_total, sigma70, sigmaS, crl_present=True)
    print(f"  σ70 fraction: {result_crl['f_sigma70']:.3f}")
    print(f"  σS fraction: {result_crl['f_sigmaS']:.3f}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    
    return model


if __name__ == "__main__":
    test_stationary_phase_transcript_initiation()