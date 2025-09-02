# rpos_translation.py
import numpy as np
from vivarium.core.process import Process

class RpoSTranslation(Process):
    """
    Process for modeling RpoS translation regulation by sRNAs.
    
    This module focuses on the translation of RpoS mRNA to protein,
    considering the effects of sRNAs and environmental signals.
    """
    name = 'rpos_translation'
    
    defaults = {
        # Rate constants
        'transcription_rate': 0.1,        # Base transcription rate
        'translation_rate': 0.2,          # Base translation rate
        'mrna_decay_rate': 0.05,          # Base mRNA decay rate
        'protein_decay_rate': 0.01,       # Base protein decay rate
        
        # Signal thresholds for transcription factors
        'signal_thresholds': {
            'CRP_cAMP': 0.5,              # Carbon source regulation
            'ArcA~P': 0.5,                # Anaerobic respiration
            'MqsA': 0.5,                  # Quorum sensing/biofilm
        },
        
        # Hill coefficient for signal response
        'hill_coefficient': 2.0,
        
        # Enable/disable specific regulatory mechanisms
        'enable_transcriptional_control': True,
        'enable_translational_control': True,
        'enable_stability_control': True,
    }
    
    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.tx_rate = self.parameters['transcription_rate']
        self.tl_rate = self.parameters['translation_rate']
        self.mrna_decay = self.parameters['mrna_decay_rate']
        self.protein_decay = self.parameters['protein_decay_rate']
        self.thresholds = self.parameters['signal_thresholds']
        self.hill_n = self.parameters['hill_coefficient']
        
        # Flags for enabling/disabling mechanisms
        self.tx_control = self.parameters['enable_transcriptional_control']
        self.tl_control = self.parameters['enable_translational_control']
        self.stability_control = self.parameters['enable_stability_control']
    
    def ports_schema(self):
        """Define the ports and their schemas."""
        return {
            'signals': {
                'CRP_cAMP': {'_default': 0.0, '_updater': 'set'},
                'ArcA~P': {'_default': 0.0, '_updater': 'set'},
                'MqsA': {'_default': 0.0, '_updater': 'set'},
                'Hfq': {'_default': 1.0, '_updater': 'set'},
            },
            'translation_rates': {'_default': {'rpoS': 1.0}, '_updater': 'set'},
            'decay_rates': {'_default': {'rpoS': 1.0}, '_updater': 'set'},
            'mrna': {
                'rpoS': {'_default': 0.0, '_updater': 'accumulate'}
            },
            'proteins': {
                'RpoS': {'_default': 0.0, '_updater': 'accumulate'}
            },
            'environment': {
                'nutrient_level': {'_default': 1.0, '_updater': 'set'},
                'oxygen_level': {'_default': 1.0, '_updater': 'set'},
                'temperature': {'_default': 37.0, '_updater': 'set'},
                'pH': {'_default': 7.0, '_updater': 'set'},
            }
        }
    
    def hill_function(self, x, k, n, activate=True):
        """Hill function for modeling sigmoidal responses."""
        if activate:
            return x**n / (k**n + x**n)
        else:
            return k**n / (k**n + x**n)
    
    def calculate_transcription_rate(self, signals, environment):
        """Calculate RpoS transcription rate based on signals."""
        if not self.tx_control:
            return self.tx_rate
        
        # CRP-cAMP activates rpoS transcription
        crp_effect = self.hill_function(
            signals['CRP_cAMP'], 
            self.thresholds['CRP_cAMP'], 
            self.hill_n, 
            activate=True
        )
        
        # ArcA~P represses rpoS transcription
        arca_effect = self.hill_function(
            signals['ArcA~P'], 
            self.thresholds['ArcA~P'], 
            self.hill_n, 
            activate=False
        )
        
        # MqsA represses rpoS transcription
        mqsa_effect = self.hill_function(
            signals['MqsA'], 
            self.thresholds['MqsA'], 
            self.hill_n, 
            activate=False
        )
        
        # Environmental effects (simplified)
        nutrient_effect = 1.0 + (1.0 - environment['nutrient_level'])  # Stronger in low nutrients
        
        # Combine effects
        return self.tx_rate * crp_effect * arca_effect * mqsa_effect * nutrient_effect
    
    def next_update(self, timestep, states):
        """Process the state update for the next timestep."""
        # Extract the current state
        signals = states['signals']
        mrna = states['mrna']
        proteins = states['proteins']
        environment = states['environment']
        translation_factor = states['translation_rates']['rpoS'] if self.tl_control else 1.0
        decay_factor = states['decay_rates']['rpoS'] if self.stability_control else 1.0
        
        # Calculate transcription rate
        tx_rate = self.calculate_transcription_rate(signals, environment)
        
        # Calculate new mRNA (synthesis - degradation)
        new_mrna = tx_rate * timestep - (self.mrna_decay * decay_factor * mrna['rpoS'] * timestep)
        
        # Calculate new protein (translation - degradation)
        new_protein = (self.tl_rate * translation_factor * mrna['rpoS'] * timestep - 
                      (self.protein_decay * proteins['RpoS'] * timestep))
        
        return {
            'mrna': {'rpoS': new_mrna},
            'proteins': {'RpoS': new_protein}
        }