# sRNA_regulation.py
import numpy as np
from vivarium.core.process import Process

class SRNARegulation(Process):
    """
    Process for modeling sRNA regulation of gene expression.
    
    This module handles the core mechanisms of small RNAs (sRNAs) that 
    regulate translation by binding to mRNA, affecting their stability 
    and translation efficiency.
    """
    name = 'srna_regulation'
    
    defaults = {
        # sRNAs involved in RpoS regulation
        'srnas': ['ArcZ', 'DsrA', 'RprA', 'OxyS', 'CyaR'],
        
        # Binding rates between sRNAs and target mRNAs
        'binding_rates': {
            'ArcZ_rpoS': 0.5,
            'DsrA_rpoS': 0.6,
            'RprA_rpoS': 0.4,
            'OxyS_rpoS': 0.3,
            'CyaR_rpoS': 0.2,
        },
        
        # Effect on translation (activation or repression)
        'translation_effects': {
            'ArcZ': 1.0,  # activator
            'DsrA': 1.0,  # activator
            'RprA': 1.0,  # activator
            'OxyS': -1.0, # repressor
            'CyaR': -1.0, # repressor
        },
        
        # Effect on mRNA stability
        'stability_effects': {
            'ArcZ': 0.5,   # partial protection
            'DsrA': 0.3,   # partial protection
            'RprA': 0.4,   # partial protection
            'OxyS': 2.0,   # increases degradation
            'CyaR': 2.0,   # increases degradation
        },
        
        # Hfq dependence - coefficient for how much Hfq affects binding
        'hfq_dependence': {
            'ArcZ': 0.9,
            'DsrA': 0.8,
            'RprA': 0.9,
            'OxyS': 0.7,
            'CyaR': 0.8,
        }
    }
    
    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.srnas = self.parameters['srnas']
        self.binding_rates = self.parameters['binding_rates']
        self.translation_effects = self.parameters['translation_effects']
        self.stability_effects = self.parameters['stability_effects']
        self.hfq_dependence = self.parameters['hfq_dependence']
    
    def ports_schema(self):
        """Define the ports and their schemas."""
        # Schema for sRNA concentrations
        srna_schema = {srna: {'_default': 0.0, '_updater': 'set'} 
                      for srna in self.srnas}
        
        # Schema for mRNA targets
        mrna_schema = {
            'rpoS': {'_default': 0.0, '_updater': 'set'}
        }
        
        # Schema for protein targets
        protein_schema = {
            'RpoS': {'_default': 0.0, '_updater': 'set'}
        }
        
        # Schema for binding complexes
        complex_schema = {f"{srna}_rpoS": {'_default': 0.0, '_updater': 'set'}
                         for srna in self.srnas}
        
        # Schema for environment variables
        env_schema = {
            'Hfq': {'_default': 1.0, '_updater': 'set'},
            'RNaseE': {'_default': 1.0, '_updater': 'set'},
            'RNaseIII': {'_default': 1.0, '_updater': 'set'},
        }
        
        # Combined schema
        return {
            'srnas': srna_schema,
            'mrnas': mrna_schema,
            'proteins': protein_schema,
            'complexes': complex_schema,
            'environment': env_schema,
            'translation_rates': {'_default': {'rpoS': 0.0}, '_updater': 'set'},
            'decay_rates': {'_default': {'rpoS': 1.0}, '_updater': 'set'}
        }
    
    def calculate_binding(self, srna_levels, mrna_levels, hfq_level):
        """Calculate sRNA-mRNA binding based on concentrations and Hfq."""
        complexes = {}
        for srna in self.srnas:
            # Calculate effective binding rate considering Hfq effect
            effective_rate = (self.binding_rates.get(f"{srna}_rpoS", 0) * 
                             (1 + (hfq_level - 1) * self.hfq_dependence[srna]))
            
            # Calculate binding
            binding = effective_rate * srna_levels[srna] * mrna_levels['rpoS']
            complexes[f"{srna}_rpoS"] = binding
        
        return complexes
    
    def calculate_translation_effect(self, complexes):
        """Calculate the effect on translation rate based on sRNA-mRNA complexes."""
        # Base translation rate
        translation_rate = 1.0
        
        # Apply effects from each sRNA
        for srna in self.srnas:
            complex_conc = complexes[f"{srna}_rpoS"]
            effect = self.translation_effects[srna]
            
            if effect > 0:  # activator
                translation_rate += complex_conc * effect
            else:  # repressor
                translation_rate *= max(0, 1 + complex_conc * effect)
        
        return {'rpoS': translation_rate}
    
    def calculate_stability_effect(self, complexes, rnase_levels):
        """Calculate the effect on mRNA stability based on sRNA-mRNA complexes."""
        # Base decay rate
        decay_rate = 1.0
        
        # Apply effects from each sRNA and RNases
        for srna in self.srnas:
            complex_conc = complexes[f"{srna}_rpoS"]
            effect = self.stability_effects[srna]
            
            if effect < 1:  # protective
                decay_rate *= max(0.1, effect * complex_conc + (1 - complex_conc))
            else:  # destabilizing
                decay_rate *= (1 + (effect - 1) * complex_conc * rnase_levels['RNaseE'])
        
        return {'rpoS': decay_rate}
    
    def next_update(self, timestep, states):
        """Process the state update for the next timestep."""
        # Extract the current state
        srna_levels = states['srnas']
        mrna_levels = states['mrnas']
        environment = states['environment']
        
        # Calculate sRNA-mRNA binding
        complexes = self.calculate_binding(
            srna_levels, mrna_levels, environment['Hfq'])
        
        # Calculate effects on translation and stability
        translation_rates = self.calculate_translation_effect(complexes)
        decay_rates = self.calculate_stability_effect(
            complexes, {'RNaseE': environment['RNaseE'], 'RNaseIII': environment['RNaseIII']})
        
        return {
            'complexes': complexes,
            'translation_rates': translation_rates,
            'decay_rates': decay_rates
        }