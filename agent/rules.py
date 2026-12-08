"""Block 2 - domain rules. ML/DL evidence enters the KB as ML_Risk/DL_Risk facts plus Confident(x,Source)."""
from .logic import Rule

CONF_THRESHOLD = 0.70

RULES = [
    Rule("R1_chest_lowbp",   [("HasSymptom","?x","ChestPain"), ("LowBloodPressure","?x")], ("HighRisk","?x")),
    Rule("R2_hypoxia_sob",   [("HasSymptom","?x","ShortnessOfBreath"), ("LowOxygen","?x")], ("HighRisk","?x")),
    Rule("R3_ml_high",       [("ML_Risk","?x","High","?p"), ("Confident","?x","ML")], ("HighRisk","?x")),
    Rule("R4_ml_medium",     [("ML_Risk","?x","Medium","?p"), ("Confident","?x","ML")], ("MediumRisk","?x")),
    Rule("R5_high_urgent",   [("HighRisk","?x")], ("RequiresUrgentEvaluation","?x")),
    Rule("R6_dl_critical",   [("DL_Risk","?x","Critical","?p"), ("Confident","?x","DL")], ("CriticalRisk","?x")),
    Rule("R7_ml_critical",   [("ML_Risk","?x","Critical","?p"), ("Confident","?x","ML")], ("CriticalRisk","?x")),
    Rule("R8_dl_high",       [("DL_Risk","?x","High","?p"), ("Confident","?x","DL")], ("HighRisk","?x")),
    Rule("R9_dl_medium",     [("DL_Risk","?x","Medium","?p"), ("Confident","?x","DL")], ("MediumRisk","?x")),
    Rule("R10_critical_high",[("CriticalRisk","?x")], ("HighRisk","?x")),
    Rule("R11_critical_icu", [("CriticalRisk","?x")], ("RequiresICU","?x")),
    Rule("R12_icu_bed",      [("RequiresICU","?x")], ("RequiresBed","?x","ICU")),
    Rule("R13_high_bed",     [("HighRisk","?x")], ("RequiresBed","?x","ER")),
    Rule("R14_med_bed",      [("MediumRisk","?x")], ("RequiresBed","?x","ER")),
    Rule("R15_cardiac",      [("CriticalRisk","?x"), ("HasSymptom","?x","ChestPain")], ("RequiresSpecialist","?x","Cardiology")),
    Rule("R16_cardiac_high", [("HighRisk","?x"), ("HasSymptom","?x","ChestPain")], ("RequiresSpecialist","?x","Cardiology")),
    Rule("R17_general_fever",[("Fever","?x")], ("RequiresSpecialist","?x","General")),
    Rule("R18_general_abd",  [("HasSymptom","?x","AbdominalPain")], ("RequiresSpecialist","?x","General")),
    Rule("R19_oxygen",       [("LowOxygen","?x")], ("RequiresEquipment","?x","Oxygen")),
    Rule("R20_resp_specialist",[("CriticalRisk","?x"), ("HasSymptom","?x","ShortnessOfBreath")], ("RequiresSpecialist","?x","Cardiology")),
]

def make_kb():
    from .logic import KnowledgeBase
    return KnowledgeBase(RULES)

def ingest_evidence(kb, pid, source, level, prob):
    """source in {'ML','DL'}: insert <source>_Risk(pid,level,prob) and Confident(pid,source) if prob>=threshold."""
    kb.tell((f"{source}_Risk", pid, level, round(float(prob), 2)), origin=source)
    if prob >= CONF_THRESHOLD: kb.tell(("Confident", pid, source), origin=source)

LEVEL_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
