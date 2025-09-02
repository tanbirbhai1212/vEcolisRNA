import numpy as np
import matplotlib.pyplot as plt
from vivarium.core.engine import Engine
from vivarium.core.composition import Composer


from sRNA_regulation import SRNARegulation
from rpos_translation import RpoSTranslation
from utils import SignalGenerator, StressResponse

class RpoSSimulation(Composer):
    """
    Main simulation class for RpoS regulation by sRNAs.
    
    This class coordinates the different processes, sets up the simulation
    topology, and handles running the simulation.
    """
    
    def __init__(self, config=None):
        """Initialize the simulation with configuration."""
        self.config = config or {}
        self.simulation_time = self.config.get('simulation_time', 500)
        self.timestep = self.config.get('timestep', 1.0)
        self.processes = self._initialize_processes()
        self.topology = self._create_topology()
        super().__init__(self.config)
        self.experiment = None
        
    def _initialize_processes(self):
        """Initialize all processes needed for the simulation."""
        # Create the main processes
        srna_regulation = SRNARegulation(self.config.get('srna_regulation', {}))
        rpos_translation = RpoSTranslation(self.config.get('rpos_translation', {}))
        
        # Create supporting processes
        signal_generator = SignalGenerator(self.config.get('signal_generator', {}))
        stress_response = StressResponse(self.config.get('stress_response', {}))
        
        return {
            'srna_regulation': srna_regulation,
            'rpos_translation': rpos_translation,
            'signal_generator': signal_generator,
            'stress_response': stress_response
        }
    
    def _create_topology(self):
        """Create the topology that connects all processes."""
        return {
            'srna_regulation': {
                'srnas': ('cell', 'srnas'),
                'mrnas': ('cell', 'mrnas'),
                'proteins': ('cell', 'proteins'),
                'complexes': ('cell', 'complexes'),
                'environment': ('cell', 'environment'),
                'translation_rates': ('cell', 'translation_rates'),
                'decay_rates': ('cell', 'decay_rates')
            },
            'rpos_translation': {
                'signals': ('cell', 'signals'),
                'translation_rates': ('cell', 'translation_rates'),
                'decay_rates': ('cell', 'decay_rates'),
                'mrna': ('cell', 'mrnas'),
                'proteins': ('cell', 'proteins'),
                'environment': ('cell', 'environment')
            },
            'signal_generator': {
                'signals': ('cell', 'signals'),
                'environment': ('cell', 'environment')
            },
            'stress_response': {
                'proteins': ('cell', 'proteins'),
                'environment': ('cell', 'environment'),
                'response': ('cell', 'stress_response')
            }
        }
    
    # Implement the required abstract methods
    def generate_processes(self, config):
        """Required method from Composer that returns processes."""
        return self.processes
    
    def generate_topology(self, config):
        """Required method from Composer that returns topology."""
        return self.topology
    
    def _initial_state(self):
        """Define the initial state for the simulation."""
        return {
            'cell': {
                'signals': {
                    'CRP_cAMP': 0.0,
                    'ArcA~P': 0.0,
                    'MqsA': 0.0,
                    'Hfq': 1.0,
                    'ArcB/ArcA': 0.0,
                    'RcsB': 0.0,
                    'OxyR': 0.0,
                    'ppGpp': 0.0,
                    'Low_temperature': 0.0,
                    'PhoP': 0.0
                },
                'srnas': {srna: 0.0 for srna in self.processes['srna_regulation'].srnas},
                'mrnas': {'rpoS': 0.0},
                'proteins': {'RpoS': 0.0},
                'complexes': {},
                'environment': {
                    'Hfq': 1.0,
                    'RNaseE': 1.0,
                    'RNaseIII': 1.0,
                    'nutrient_level': 1.0,
                    'temperature': 37.0,
                    'osmotic_pressure': 0.0,
                    'oxidative_stress': 0.0
                },
                'translation_rates': {'rpoS': 0.0},
                'decay_rates': {'rpoS': 0.0},
                'stress_response': {}
            }
        }
    
    def run(self, scenario=None):
        """Run the simulation with an optional stress scenario."""
        # Apply scenario if provided
        if scenario:
            initial_state = self._initial_state()
            modified_state = self._apply_scenario(scenario, initial_state)
        else:
            modified_state = self._initial_state()
        
        # Create and run the experiment
        experiment = Engine(
            composite=self.generate(),
            initial_state=modified_state
        )
        
        self.experiment = experiment
        
        # Run the simulation - Fix: Pass only the simulation_time
        results = experiment.update(self.simulation_time)
        
        return results
    
    def _apply_scenario(self, scenario, initial_state):
        """Apply a stress scenario to the initial state."""
        state = initial_state.copy()
        
        if scenario == 'carbon_limitation':
            # Carbon limitation: decrease nutrient level, increase cAMP
            state['cell']['environment']['nutrient_level'] = 0.2
            state['cell']['signals']['CRP_cAMP'] = 1.0
            
        elif scenario == 'oxidative_stress':
            # Oxidative stress: increase OxyR and oxidative_stress
            state['cell']['environment']['oxidative_stress'] = 1.0
            state['cell']['signals']['OxyR'] = 1.0
            
        elif scenario == 'low_temperature':
            # Low temperature: decrease temperature
            state['cell']['environment']['temperature'] = 20.0
            state['cell']['signals']['Low_temperature'] = 1.0
            
        elif scenario == 'osmotic_stress':
            # Osmotic stress: increase osmotic pressure and RcsB
            state['cell']['environment']['osmotic_pressure'] = 1.0
            state['cell']['signals']['RcsB'] = 1.0
            
        return state