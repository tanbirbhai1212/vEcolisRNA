from collections import namedtuple
from scipy import constants

from vivarium.library.topology import get_in, assoc_path
from vivarium.library.units import units


class Parameter:
    def __init__(self, value, source="", canonicalize=None, note="", latex_source=""):
        self.value = value
        self.source = source
        self.canonicalize = canonicalize or (lambda x: x)
        self.note = note
        self.latex_source = latex_source


class ParameterStore:
    def __init__(self, parameters, derivation_rules=None):
        self._parameters = parameters
        self.derive_parameters(derivation_rules or {})

    def get_parameter(self, path):
        param_obj = get_in(self._parameters, path)
        if not param_obj:
            raise RuntimeError(f"No parameter found at path {path}")
        return param_obj

    def get_value(self, path):
        param_obj = self.get_parameter(path)
        return param_obj.canonicalize(param_obj.value)

    def get(self, path):
        return self.get_value(path)

    def add(self, path, parameter):
        assert get_in(self._parameters, path) is None
        assoc_path(self._parameters, path, parameter)

    def derive_parameters(self, derivation_rules):
        for path, deriver in derivation_rules.items():
            new_param = deriver(self)
            self.add(path, new_param)


SRNA_PARAMETER_DICT = {
    "transcription": {
        "base_rate": Parameter(
            0.5 / units.sec,
            "Gottesman, S. Microbiol Mol Biol Rev. 2004;68(2):320-344",
            note="Base transcription rate for small regulatory RNAs",
            latex_source="gottesman_srna_2004",
        ),
        "rna_polymerase_affinity": Parameter(
            5e5 / units.M,
            "Borukhov, S. & Nudler, E. Curr Opin Microbiol. 2008;11(2):135-140",
            note="RNA polymerase binding affinity to sRNA promoters",
            latex_source="borukhov_rna_2008",
        ),
        "promoter_strength": {
            "weak": Parameter(
                0.01,
                "Storz, G. et al. Annu Rev Biochem. 2011;80:613-635",
                note="Relative promoter strength for weakly expressed sRNAs",
                latex_source="storz_regulation_2011",
            ),
            "strong": Parameter(
                1.0,
                "Holmqvist, E. & Wagner, E.G.H. Int J Mol Sci. 2017;18(12):2705",
                note="Relative promoter strength for strongly expressed sRNAs",
                latex_source="holmqvist_srna_2017",
            ),
        },
        "rho_termination_efficiency": Parameter(
            0.1,
            "Peters, J.M. et al. Cell. 2012;151(4):738-749",
            note="Rho-dependent termination efficiency for sRNA genes",
            latex_source="peters_rho_2012",
        ),
    },
    "degradation": {
        "base_rate": Parameter(
            0.02 / units.sec,
            "Massé, E. et al. Curr Opin Microbiol. 2003;6(2):120-124",
            note="Average degradation rate of sRNAs in E. coli",
            latex_source="masse_srna_2003",
        ),
        "stability_factor": Parameter(
            0.8,
            "Johansen, J. et al. RNA. 2006;12(9):1579-1581",
            note="Relative stability factor compared to mRNA",
            latex_source="johansen_srna_2006",
        ),
        "rnase_activity": {
            "rnase_e": Parameter(
                0.08 / units.sec,
                "Carpousis, A.J. Annu Rev Microbiol. 2007;61:71-87",
                note="RNase E cleavage rate for sRNA substrates",
                latex_source="carpousis_rnase_2007",
            ),
            "rnase_iii": Parameter(
                0.03 / units.sec,
                "Court, D.L. et al. Annu Rev Genet. 2013;47:405-431",
                note="RNase III cleavage rate for sRNA duplexes",
                latex_source="court_rnase_2013",
            ),
        },
        "processing_rate": Parameter(
            2.0 / units.sec,
            "Vogel, J. & Luisi, B.F. Nat Rev Microbiol. 2011;9(8):578-589",
            note="Rate of sRNA processing by RNases",
            latex_source="vogel_srna_2011",
        ),
    },
    "binding": {
        "ribosome_affinity": Parameter(
            1e6 / units.M,
            "Sharma, C.M. et al. Nature. 2010;464(7286):250-255",
            note="Binding affinity of sRNAs to ribosome binding sites",
            latex_source="sharma_srna_2010",
        ),
        "target_binding_rate": Parameter(
            1e5 / units.M / units.sec,
            "Papenfort, K. & Vogel, J. FEMS Microbiol Rev. 2010;34(3):133-148",
            note="Base pairing rate between sRNA and target mRNA",
            latex_source="papenfort_srna_2010",
        ),
        "target_dissociation_rate": Parameter(
            0.1 / units.sec,
            "Updegrove, T.B. et al. Annu Rev Microbiol. 2016;70:121-138",
            note="Dissociation rate of sRNA-mRNA complexes",
            latex_source="updegrove_srna_2016",
        ),
        "antisense": {
            "binding_strength": Parameter(
                1e8 / units.M,
                "Georg, J. & Hess, W.R. FEBS Lett. 2011;585(2):229-236",
                note="Binding strength of antisense sRNAs to targets",
                latex_source="georg_antisense_2011",
            ),
            "cis_efficiency": Parameter(
                0.95,
                "Thomason, M.K. & Storz, G. Annu Rev Microbiol. 2010;64:435-454",
                note="Efficiency of cis-encoded antisense regulation",
                latex_source="thomason_antisense_2010",
            ),
            "trans_efficiency": Parameter(
                0.7,
                "Wagner, E.G.H. & Romby, P. Adv Genet. 2015;90:133-208",
                note="Efficiency of trans-encoded antisense regulation",
                latex_source="wagner_antisense_2015",
            ),
        },
        "cooperative_binding_hill": Parameter(
            2.0,
            "Mehta, P. et al. J Mol Biol. 2008;382(5):1129-1138",
            note="Hill coefficient for cooperative sRNA binding",
            latex_source="mehta_cooperative_2008",
        ),
    },
    "hfq_interaction": {
        "concentration": Parameter(
            5000 * units.count,
            "Sauer, E. et al. Nucleic Acids Res. 2012;40(14):6665-6672",
            note="Average Hfq protein concentration per cell",
            latex_source="sauer_hfq_2012",
        ),
        "binding_constant": Parameter(
            1e7 / units.M,
            "Zhang, A. et al. Mol Cell. 2013;50(3):333-344",
            note="Binding constant for sRNA-Hfq interaction",
            latex_source="zhang_hfq_2013",
        ),
    },
    "copy_numbers": {
        "low_abundance": Parameter(
            10 * units.count,
            "Altuvia, S. et al. EMBO J. 1997;16(20):6240-6248",
            note="Low abundance sRNA copy number per cell",
            latex_source="altuvia_srna_1997",
        ),
        "medium_abundance": Parameter(
            50 * units.count,
            "Massé, E. & Gottesman, S. Proc Natl Acad Sci USA. 2002;99(7):4620-4625",
            note="Medium abundance sRNA copy number per cell",
            latex_source="masse_gottesman_2002",
        ),
        "high_abundance": Parameter(
            200 * units.count,
            "Argaman, L. et al. Curr Biol. 2001;11(12):941-950",
            note="High abundance sRNA copy number per cell",
            latex_source="argaman_srna_2001",
        ),
    },
    "structure": {
        "average_length": Parameter(
            100 * units.nucleotide,
            "Waters, L.S. & Storz, G. Cell. 2009;136(4):615-628",
            note="Average length of bacterial small RNAs",
            latex_source="waters_srna_2009",
        ),
        "gc_content": Parameter(
            0.52,
            "Peer, A. & Margalit, H. Nucleic Acids Res. 2011;39(5):1723-1734",
            note="Average GC content of bacterial sRNAs",
            latex_source="peer_gc_2011",
        ),
        "secondary_structure_stability": Parameter(
            -25.0 * units.kcal / units.mol,
            "Zuker, M. Nucleic Acids Res. 2003;31(13):3406-3415",
            note="Average free energy of sRNA secondary structures",
            latex_source="zuker_rna_2003",
        ),
    },
    "regulation": {
        "translation_inhibition_efficiency": Parameter(
            0.9,
            "Aiba, H. Curr Opin Microbiol. 2007;10(2):134-139",
            note="Efficiency of translation inhibition by trans-acting sRNAs",
            latex_source="aiba_srna_2007",
        ),
        "mrna_degradation_enhancement": Parameter(
            0.05 / units.sec,
            "Morita, T. et al. Mol Microbiol. 2006;61(4):1013-1026",
            note="Enhanced mRNA degradation rate when bound to sRNA",
            latex_source="morita_degradation_2006",
        ),
        "competition_factor": Parameter(
            0.6,
            "Levine, E. et al. PLoS Biol. 2007;5(9):e229",
            note="Competition factor between sRNAs for shared targets",
            latex_source="levine_competition_2007",
        ),
    },
    "stress_responses": {
        "iron_response": {
            "kd": Parameter(
                1e-6 * units.M,
                "Massé, E. & Arguin, M. Mol Microbiol. 2005;57(5):1199-1213",
                note="Dissociation constant for iron-responsive sRNA regulation",
                latex_source="masse_iron_2005",
            ),
            "fold_change": Parameter(
                4.0,
                "Massé, E. & Arguin, M. Mol Microbiol. 2005;57(5):1199-1213",
                note="Fold change in sRNA expression during iron stress",
                latex_source="masse_iron_2005",
            ),
        },
        "oxidative_stress": Parameter(
            4.0,
            "Altuvia, S. et al. Proc Natl Acad Sci USA. 1997;94(26):14613-14618",
            note="Fold change in sRNA expression during oxidative stress",
            latex_source="altuvia_oxidative_1997",
        ),
        "envelope_stress": Parameter(
            8.0,
            "Johansen, J. et al. Mol Microbiol. 2008;70(6):1487-1507",
            note="Fold change in sRNA expression during envelope stress",
            latex_source="johansen_envelope_2008",
        ),
        "temperature_response": Parameter(
            2.5,
            "Papenfort, K. et al. Mol Microbiol. 2006;62(6):1674-1688",
            note="Temperature-dependent fold change in sRNA expression",
            latex_source="papenfort_temperature_2006",
        ),
        "carbon_catabolite_response": Parameter(
            3.0,
            "Görke, B. & Stülke, J. Nat Rev Microbiol. 2008;6(8):613-624",
            note="Fold change in sRNA expression during carbon catabolite repression",
            latex_source="gorke_carbon_2008",
        ),
        "nutrient_limitation": Parameter(
            6.0,
            "Jishage, M. et al. J Bacteriol. 1996;178(10):2834-2839",
            note="Fold change in sRNA expression during nutrient limitation",
            latex_source="jishage_nutrient_1996",
        ),
        "thresholds": {
            "ph_response": Parameter(
                5.5,
                "Foster, J.W. Nat Rev Microbiol. 2004;2(11):898-907",
                note="pH threshold for acid shock sRNA response",
                latex_source="foster_ph_2004",
            ),
            "osmotic_stress": Parameter(
                0.5 * units.M,
                "Wood, J.M. Res Microbiol. 1999;150(9-10):611-616",
                note="NaCl concentration threshold for osmotic stress sRNA response",
                latex_source="wood_osmotic_1999",
            ),
            "quorum_sensing": Parameter(
                1e8 * units.count / units.mL,
                "Lenz, D.H. et al. Cell. 2004;118(1):69-82",
                note="Cell density threshold for sRNA-mediated quorum sensing",
                latex_source="lenz_quorum_2004",
            ),
        },
    },
    "advanced_mechanisms": {
        "riboswitch_binding": {
            "kd": Parameter(
                1e-8 * units.M,
                "Breaker, R.R. Cold Spring Harb Perspect Biol. 2012;4(2):a003566",
                note="Dissociation constant for riboswitch-ligand binding",
                latex_source="breaker_riboswitch_2012",
            ),
        },
        "crispr_efficiency": Parameter(
            0.85,
            "Brouns, S.J. et al. Science. 2008;321(5891):960-964",
            note="Efficiency of CRISPR-associated sRNA interference",
            latex_source="brouns_crispr_2008",
        ),
        "plasmid_copy_effect": Parameter(
            2.0,
            "Brantl, S. Curr Opin Microbiol. 2007;10(2):102-109",
            note="Copy number effect on plasmid-encoded sRNA expression",
            latex_source="brantl_plasmid_2007",
        ),
        "chromosomal_position_effect": Parameter(
            0.8,
            "Sobetzko, P. et al. PLoS Genet. 2012;8(12):e1003066",
            note="Position effect on chromosomally encoded sRNA expression",
            latex_source="sobetzko_position_2012",
        ),
    },
    "transport": {
        "nuclear_export_rate": Parameter(
            10.0 / units.sec,
            "Gottesman, S. & Storz, G. Annu Rev Microbiol. 2011;65:189-207",
            note="Rate of sRNA movement from nucleoid to cytoplasm",
            latex_source="gottesman_transport_2011",
        ),
    },
    # Physical constants
    "temperature": Parameter(
        298 * units.K,
        source="Standard laboratory temperature",
        note="Standard temperature for biochemical measurements",
    ),
    "gas_constant": Parameter(
        constants.R * units.J / units.mol / units.K,
        source="Physical constant",
        note="Universal gas constant",
    ),
    "avogadro": Parameter(
        constants.N_A / units.mol, source="Physical constant", note="Avogadro's number"
    ),
}

# Derivation rules for computed parameters
SRNA_DERIVATION_RULES = {
    # Effective transcription rate under stress conditions
    ("transcription", "iron_stress_rate"): lambda params: Parameter(
        (
            params.get(("transcription", "base_rate"))
            * params.get(("stress_responses", "iron_response", "fold_change"))
        ),
        note="Transcription rate during iron stress",
    ),
    ("transcription", "oxidative_stress_rate"): lambda params: Parameter(
        (
            params.get(("transcription", "base_rate"))
            * params.get(("stress_responses", "oxidative_stress"))
        ),
        note="Transcription rate during oxidative stress",
    ),
    ("transcription", "envelope_stress_rate"): lambda params: Parameter(
        (
            params.get(("transcription", "base_rate"))
            * params.get(("stress_responses", "envelope_stress"))
        ),
        note="Transcription rate during envelope stress",
    ),
    # Effective binding rates with Hfq
    ("binding", "hfq_enhanced_rate"): lambda params: Parameter(
        (
            params.get(("binding", "target_binding_rate"))
            * params.get(("hfq_interaction", "binding_constant"))
            / (params.get(("hfq_interaction", "binding_constant")) + 1e6 / units.M)
        ),
        note="sRNA-target binding rate enhanced by Hfq",
    ),
    # Effective degradation rates for bound complexes
    ("degradation", "complex_degradation_rate"): lambda params: Parameter(
        (
            params.get(("degradation", "base_rate"))
            + params.get(("regulation", "mrna_degradation_enhancement"))
        ),
        note="Enhanced degradation rate for sRNA-mRNA complexes",
    ),
    # Average copy number across conditions
    ("copy_numbers", "average"): lambda params: Parameter(
        (
            params.get(("copy_numbers", "low_abundance"))
            + params.get(("copy_numbers", "medium_abundance"))
            + params.get(("copy_numbers", "high_abundance"))
        )
        / 3,
        note="Average sRNA copy number across abundance levels",
    ),
}

# Create the parameter store
srna_param_store = ParameterStore(SRNA_PARAMETER_DICT, SRNA_DERIVATION_RULES)

# Define table structures for documentation/output
TableRow = namedtuple("TableRow", ["param_name", "param", "units", "description"])

SRNA_TABLES = {
    "sRNA Transcription Parameters": (
        TableRow(
            "k_{trans,base}",
            srna_param_store.get_parameter(("transcription", "base_rate")),
            "1/s",
            "Base transcription rate for sRNAs.",
        ),
        TableRow(
            "K_{RNAP}",
            srna_param_store.get_parameter(
                ("transcription", "rna_polymerase_affinity")
            ),
            "1/M",
            "RNA polymerase binding affinity to sRNA promoters.",
        ),
        TableRow(
            "P_{weak}",
            srna_param_store.get_parameter(
                ("transcription", "promoter_strength", "weak")
            ),
            "",
            "Relative strength of weak sRNA promoters.",
        ),
        TableRow(
            "P_{strong}",
            srna_param_store.get_parameter(
                ("transcription", "promoter_strength", "strong")
            ),
            "",
            "Relative strength of strong sRNA promoters.",
        ),
    ),
    "sRNA Binding and Regulation Parameters": (
        TableRow(
            "K_{rib}",
            srna_param_store.get_parameter(("binding", "ribosome_affinity")),
            "1/M",
            "sRNA binding affinity to ribosome binding sites.",
        ),
        TableRow(
            "k_{bind}",
            srna_param_store.get_parameter(("binding", "target_binding_rate")),
            "1/M/s",
            "sRNA-target mRNA base pairing rate.",
        ),
        TableRow(
            "k_{dissoc}",
            srna_param_store.get_parameter(("binding", "target_dissociation_rate")),
            "1/s",
            "sRNA-mRNA complex dissociation rate.",
        ),
        TableRow(
            "\\eta_{inhib}",
            srna_param_store.get_parameter(
                ("regulation", "translation_inhibition_efficiency")
            ),
            "",
            "Translation inhibition efficiency.",
        ),
    ),
    "sRNA Stress Response Parameters": (
        TableRow(
            "FC_{Fe}",
            srna_param_store.get_parameter(
                ("stress_responses", "iron_response", "fold_change")
            ),
            "",
            "Fold change during iron stress.",
        ),
        TableRow(
            "FC_{ox}",
            srna_param_store.get_parameter(("stress_responses", "oxidative_stress")),
            "",
            "Fold change during oxidative stress.",
        ),
        TableRow(
            "FC_{env}",
            srna_param_store.get_parameter(("stress_responses", "envelope_stress")),
            "",
            "Fold change during envelope stress.",
        ),
        TableRow(
            "T_{thresh}",
            srna_param_store.get_parameter(
                ("stress_responses", "temperature_response")
            ),
            "",
            "Temperature response factor.",
        ),
    ),
}


def test_srna_parameters():
    """Test basic functionality of sRNA parameter store"""
    # Test basic parameter access
    assert srna_param_store.get(("transcription", "base_rate")).magnitude == 0.5

    # Test derived parameter
    iron_stress_rate = srna_param_store.get(("transcription", "iron_stress_rate"))
    expected = 0.5 * 4.0  # base_rate * iron_response_fold_change
    assert iron_stress_rate.magnitude == expected

    # Test nested parameter access
    assert (
        srna_param_store.get(("stress_responses", "iron_response", "kd")).magnitude
        == 1e-6
    )


def print_srna_tables():
    """Print formatted tables for documentation"""
    for table_name, rows in SRNA_TABLES.items():
        print(f"\n=== {table_name} ===")
        print("Parameter | Value | Units | Description")
        print("---------|-------|-------|-------------")
        for row in rows:
            value = row.param.value
            if hasattr(value, "magnitude"):
                val_str = f"{value.magnitude:.2e}"
            else:
                val_str = str(value)
            print(f"{row.param_name} | {val_str} | {row.units} | {row.description}")


if __name__ == "__main__":
    test_srna_parameters()
    print("sRNA parameter tests passed!")
    print_srna_tables()
