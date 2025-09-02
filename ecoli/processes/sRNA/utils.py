# utils.py
import numpy as np
from vivarium.core.process import Process

class SignalGenerator(Process):
    """
    Process for generating time-dependent signals.
    
    This process simulates external environmental signals or internal cellular signals
    that change over time, following predefined patterns.
    """
    name = 'signal_generator'
    
    defaults = {
        'signals': {
            # Signal_name: {time: start_time, value: peak_value, duration: duration}
            'CRP_cAMP': {'time': 100, 'value': 1.0, 'duration': 200},
            'ArcA~P': {'time': 0, 'value': 0.0, 'duration': 0},
            'MqsA': {'time': 0, 'value': 0.0, 'duration': 0},
            'Hfq': {'time': 0, 'value': 1.0, 'duration': 0},
            'ArcB/ArcA': {'time': 0, 'value': 0.0, 'duration': 0},
            'RcsB': {'time': 0, 'value': 0.0, 'duration': 0},
            'OxyR': {'time': 0, 'value': 0.0, 'duration': 0},
            'ppGpp': {'time': 0, 'value': 0.0, 'duration': 0},
            'Low_temperature': {'time': 0, 'value': 0.0, 'duration': 0},
            'PhoP': {'time': 0, 'value': 0.0, 'duration': 0}
        },
        'signal_shape': 'step',  # 'step', 'pulse', or 'sine'
        'current_time': 0
    }
    
    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.signals = self.parameters['signals']
        self.shape = self.parameters['signal_shape']
        self.current_time = self.parameters['current_time']
    
    def ports_schema(self):
        """Define the ports and their schemas."""
        signal_schema = {
            k: {'_default': 0.0, '_updater': 'set'} 
            for k in self.signals.keys()
        }
        
        env_schema = {
            'nutrient_level': {'_default': 1.0, '_updater': 'set'},
            'oxygen_level': {'_default': 1.0, '_updater': 'set'},
            'temperature': {'_default': 37.0, '_updater': 'set'},
            'pH': {'_default': 7.0, '_updater': 'set'},
        }
        
        return {
            'signals': signal_schema,
            'environment': env_schema
        }
    
    def next_update(self, timestep, states):
        """Generate signal values based on the current time and signal definitions."""
        # Update current time
        self.current_time += timestep
        
        # Calculate signal values
        signal_values = {}
        for signal_name, signal_def in self.signals.items():
            start_time = signal_def['time']
            peak_value = signal_def['value']
            duration = signal_def['duration']
            
            if self.shape == 'step':
                # Step function
                if self.current_time >= start_time and self.current_time < start_time + duration:
                    signal_values[signal_name] = peak_value
                else:
                    signal_values[signal_name] = 0.0
                    
            elif self.shape == 'pulse':
                # Pulse function with gradual rise and fall
                rise_time = min(duration * 0.2, 20)
                fall_time = min(duration * 0.2, 20)
                
                if self.current_time < start_time:
                    signal_values[signal_name] = 0.0
                elif self.current_time < start_time + rise_time:
                    # Rising phase
                    frac = (self.current_time - start_time) / rise_time
                    signal_values[signal_name] = peak_value * frac
                elif self.current_time < start_time + duration - fall_time:
                    # Plateau
                    signal_values[signal_name] = peak_value
                elif self.current_time < start_time + duration:
                    # Falling phase
                    frac = (start_time + duration - self.current_time) / fall_time
                    signal_values[signal_name] = peak_value * frac
                else:
                    signal_values[signal_name] = 0.0
                    
            elif self.shape == 'sine':
                # Sine wave
                if self.current_time >= start_time and self.current_time < start_time + duration:
                    phase = 2 * np.pi * (self.current_time - start_time) / duration
                    signal_values[signal_name] = peak_value * (np.sin(phase) + 1) / 2
                else:
                    signal_values[signal_name] = 0.0
        
        # Environmental conditions can also be time-dependent
        env_values = self._calculate_environment()
        
        return {
            'signals': signal_values,
            'environment': env_values
        }
    
    def _calculate_environment(self):
        """Calculate environmental conditions based on time or other factors."""
        # This is a placeholder for more complex environmental dynamics
        return {
            'nutrient_level': max(0.2, 1.0 - self.current_time / 1000),
            'oxygen_level': 1.0,
            'temperature': 37.0,
            'pH': 7.0
        }


class StressResponse(Process):
    """
    Process for modeling cellular stress responses regulated by RpoS.
    
    This process simulates how RpoS protein levels affect the cell's
    response to various stresses.
    """
    name = 'stress_response'
    
    defaults = {
        'rpos_threshold': 0.3,  # Threshold for RpoS activation
        'response_genes': ['katE', 'dps', 'osmY', 'proP'],  # Example RpoS-regulated genes
        'stress_types': ['oxidative', 'osmotic', 'acid', 'thermal', 'starvation']
    }
    
    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.threshold = self.parameters['rpos_threshold']
        self.genes = self.parameters['response_genes']
        self.stresses = self.parameters['stress_types']
    
    def ports_schema(self):
        """Define the ports and their schemas."""
        protein_schema = {
            'RpoS': {'_default': 0.0, '_updater': 'set'}
        }
        
        env_schema = {
            'nutrient_level': {'_default': 1.0, '_updater': 'set'},
            'oxygen_level': {'_default': 1.0, '_updater': 'set'},
            'temperature': {'_default': 37.0, '_updater': 'set'},
            'pH': {'_default': 7.0, '_updater': 'set'},
        }
        
        response_schema = {
            'sigma_s_activity': {'_default': 0.0, '_updater': 'set'},
            **{gene: {'_default': 0.0, '_updater': 'set'} for gene in self.genes},
            **{f"{stress}_resistance": {'_default': 0.0, '_updater': 'set'} for stress in self.stresses}
        }
        
        return {
            'proteins': protein_schema,
            'environment': env_schema,
            'response': response_schema
        }
    
    def next_update(self, timestep, states):
        """Process the state update for the next timestep."""
        # Extract the current state
        rpos_level = states['proteins']['RpoS']
        environment = states['environment']
        
        # Calculate sigma S activity based on RpoS level
        sigma_s_activity = self.hill_function(rpos_level, self.threshold, 2.0)
        
        # Calculate gene expression for RpoS-regulated genes
        gene_expression = {gene: sigma_s_activity * self.gene_specific_factor(gene, environment) 
                          for gene in self.genes}
        
        # Calculate stress resistance based on gene expression
        stress_resistance = self.calculate_stress_resistance(gene_expression, environment)
        
        # Combine all results
        response = {
            'sigma_s_activity': sigma_s_activity,
            **gene_expression,
            **stress_resistance
        }
        
        return {'response': response}
    
    @staticmethod
    def hill_function(x, k, n):
        """Hill function for modeling sigmoidal responses."""
        return x**n / (k**n + x**n)
    
    def gene_specific_factor(self, gene, environment):
        """Calculate gene-specific modulation factors based on environment."""
        # This is a placeholder for gene-specific regulation
        if gene == 'katE':  # Catalase gene - important for oxidative stress
            return 1.0 + max(0, 1.0 - environment['oxygen_level'])
        elif gene == 'dps':  # DNA protection during starvation
            return 1.0 + max(0, 1.0 - environment['nutrient_level'])
        elif gene == 'osmY':  # Osmotic stress response
            return 1.0  # Simplified
        elif gene == 'proP':  # Proline transporter - osmotic stress
            return 1.0  # Simplified
        return 1.0
    
    def calculate_stress_resistance(self, gene_expression, environment):
        """Calculate stress resistance based on gene expression."""
        # Simplified model of how gene expression contributes to stress resistance
        resistance = {}
        
        # Oxidative stress resistance
        resistance['oxidative_resistance'] = 0.5 * gene_expression['katE'] + 0.3 * gene_expression['dps']
        
        # Osmotic stress resistance
        resistance['osmotic_resistance'] = 0.6 * gene_expression['osmY'] + 0.4 * gene_expression['proP']
        
        # Acid stress resistance
        resistance['acid_resistance'] = 0.4 * gene_expression['dps']
        
        # Thermal stress resistance
        resistance['thermal_resistance'] = 0.3 * gene_expression['dps'] + 0.2 * gene_expression['osmY']
        
        # Starvation resistance
        resistance['starvation_resistance'] = 0.7 * gene_expression['dps']
        
        return resistance


class DataAnalyzer:
    """
    Utility class for analyzing simulation data.
    
    This class provides methods for analyzing and extracting insights
    from simulation results.
    """
    
    def __init__(self, data):
        """Initialize with simulation data."""
        self.data = data
    
    def get_timeseries(self, path):
        """Extract a specific timeseries from the data."""
        result = []
        times = []
        
        for timepoint, state in self.data.items():
            value = self._get_value_from_path(state, path)
            if value is not None:
                result.append(value)
                times.append(timepoint)
        
        return np.array(times), np.array(result)
    
    def _get_value_from_path(self, state, path):
        """Retrieve a value from a nested dictionary using a path."""
        current = state
        for key in path:
            if key in current:
                current = current[key]
            else:
                return None
        return current
    
    def calculate_correlation(self, path1, path2):
        """Calculate correlation between two timeseries."""
        _, series1 = self.get_timeseries(path1)
        _, series2 = self.get_timeseries(path2)
        
        # Ensure same length
        min_len = min(len(series1), len(series2))
        series1 = series1[:min_len]
        series2 = series2[:min_len]
        
        return np.corrcoef(series1, series2)[0, 1]
    
    def find_peak_time(self, path):
        """Find the time of the peak value for a timeseries."""
        times, values = self.get_timeseries(path)
        if len(values) == 0:
            return None
        peak_idx = np.argmax(values)
        return times[peak_idx]
    
    def calculate_response_time(self, stimulus_path, response_path, threshold=0.5):
        """Calculate response time between a stimulus and response."""
        stim_times, stim_values = self.get_timeseries(stimulus_path)
        resp_times, resp_values = self.get_timeseries(response_path)
        
        if len(stim_times) == 0 or len(resp_times) == 0:
            return None
            
        # Find when stimulus crosses threshold
        stim_idx = np.argmax(stim_values > threshold)
        if stim_idx == 0 and stim_values[0] <= threshold:
            return None  # Stimulus never crosses threshold
        stim_time = stim_times[stim_idx]
        
        # Find when response crosses threshold
        resp_idx = np.argmax(resp_values > threshold)
        if resp_idx == 0 and resp_values[0] <= threshold:
            return None  # Response never crosses threshold
        resp_time = resp_times[resp_idx]
        
        return resp_time - stim_time