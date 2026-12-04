"""Structured, provenance-tracked clinical abbreviation dictionary for Baseline C."""

from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, Field


class AmbiguityStatus(str, Enum):
    """Ambiguity classification of a clinical abbreviation entry or sense."""

    UNAMBIGUOUS = "UNAMBIGUOUS"
    AMBIGUOUS = "AMBIGUOUS"
    HIGH_RISK_ISMP = "HIGH_RISK_ISMP"


class AbbreviationSense(BaseModel):
    """Single documented expansion and clinical context profile for an abbreviation."""

    expansion: str
    contextual_clues: List[str] = Field(default_factory=list)
    clinical_domain: str
    source_reference: str
    default_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    clinician_review_required: bool = False


class AbbreviationEntry(BaseModel):
    """Structured dictionary entry supporting multiple plausible meanings."""

    abbreviation: str
    canonical_key: str
    senses: List[AbbreviationSense] = Field(min_length=1)
    ambiguity_status: AmbiguityStatus
    clinician_review_required: bool = False
    case_sensitive: bool = False
    notes: str = ""


def normalize_abbreviation_key(token: str) -> str:
    """Normalize abbreviation token for dictionary lookup while preserving alphanumeric structure."""
    cleaned = token.strip().strip(",;:()[]{}\"'")
    # Strip trailing period for abbreviations like 'b.d.' or 'q.d.' -> 'bd' / 'qd'
    compact = cleaned.replace(".", "").upper()
    return compact


class AbbreviationDictionary:
    """In-memory structured clinical abbreviation knowledge base."""

    def __init__(self, entries: Optional[Sequence[AbbreviationEntry]] = None) -> None:
        self._entries: Dict[str, AbbreviationEntry] = {}
        for entry in (entries if entries is not None else build_documented_clinical_dictionary()):
            self.add_entry(entry)

    def add_entry(self, entry: AbbreviationEntry) -> None:
        key = normalize_abbreviation_key(entry.abbreviation)
        self._entries[key] = entry

    def lookup(self, token: str) -> Optional[AbbreviationEntry]:
        key = normalize_abbreviation_key(token)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.case_sensitive and token.strip(".,;:()[]{}\"'") != entry.abbreviation:
            return None
        return entry

    def all_entries(self) -> List[AbbreviationEntry]:
        return list(self._entries.values())

    def keys(self) -> List[str]:
        return sorted(self._entries.keys())

    def __len__(self) -> int:
        return len(self._entries)


def build_documented_clinical_dictionary() -> List[AbbreviationEntry]:
    """Return a curated set of documented clinical abbreviations with explicit provenance.

    Sources referenced:
    - ISMP List of Error-Prone Abbreviations, Symbols, and Dose Designations (ismp.org)
    - Standard Latin prescription terminology / Indian Pharmacopoeia prescription conventions
    - NLM / MedlinePlus / MeSH standard clinical terminology
    """
    return [
        AbbreviationEntry(
            abbreviation="OD",
            canonical_key="OD",
            ambiguity_status=AmbiguityStatus.HIGH_RISK_ISMP,
            clinician_review_required=True,
            notes="ISMP-flagged error-prone abbreviation: 'once daily' vs 'right eye' vs 'overdose'.",
            senses=[
                AbbreviationSense(
                    expansion="once daily (omne in die)",
                    contextual_clues=[
                        "tab", "tablet", "cap", "capsule", "mg", "mcg", "oral", "po",
                        "days", "daily", "breakfast", "rx", "dose", "metformin", "amlodipine",
                    ],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription convention / Indian clinical prescribing",
                    default_confidence=0.65,
                    clinician_review_required=False,
                ),
                AbbreviationSense(
                    expansion="right eye (oculus dexter)",
                    contextual_clues=[
                        "eye", "ophthalmic", "drops", "vision", "visual", "acuity",
                        "os", "ou", "conjunctiva", "cornea", "retina", "iop", "cataract",
                    ],
                    clinical_domain="ophthalmology",
                    source_reference="ISMP Error-Prone Abbreviations List (OD/OS/OU)",
                    default_confidence=0.65,
                    clinician_review_required=True,
                ),
                AbbreviationSense(
                    expansion="overdose",
                    contextual_clues=[
                        "toxicology", "toxicity", "poisoning", "ingestion", "naloxone",
                        "emergency", "suicidal", "accidental", "intoxication",
                    ],
                    clinical_domain="toxicology / emergency medicine",
                    source_reference="NLM / Standard emergency clinical terminology",
                    default_confidence=0.60,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="MS",
            canonical_key="MS",
            ambiguity_status=AmbiguityStatus.HIGH_RISK_ISMP,
            clinician_review_required=True,
            notes="ISMP-flagged Do-Not-Use style abbreviation: morphine sulfate vs magnesium sulfate vs multiple sclerosis vs mitral stenosis.",
            senses=[
                AbbreviationSense(
                    expansion="multiple sclerosis",
                    contextual_clues=[
                        "demyelinating", "relapsing", "remitting", "mri", "brain", "lesions",
                        "optic", "neuritis", "neurology", "oligoclonal", "ataxia",
                    ],
                    clinical_domain="neurology",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.60,
                    clinician_review_required=True,
                ),
                AbbreviationSense(
                    expansion="mitral stenosis",
                    contextual_clues=[
                        "valve", "valvular", "echocardiogram", "echo", "murmur", "rheumatic",
                        "diastolic", "cardiology", "atrial", "la",
                    ],
                    clinical_domain="cardiology",
                    source_reference="NLM / Cardiology clinical terminology",
                    default_confidence=0.60,
                    clinician_review_required=True,
                ),
                AbbreviationSense(
                    expansion="morphine sulfate",
                    contextual_clues=[
                        "pain", "analgesic", "opioid", "iv", "mg", "pca", "palliative", "analgesia",
                    ],
                    clinical_domain="pharmacology / pain management",
                    source_reference="ISMP List of Error-Prone Abbreviations (MS)",
                    default_confidence=0.55,
                    clinician_review_required=True,
                ),
                AbbreviationSense(
                    expansion="magnesium sulfate",
                    contextual_clues=[
                        "eclampsia", "preeclampsia", "seizure", "infusion", "obstetrics", "tocolytic", "hypomagnesemia",
                    ],
                    clinical_domain="obstetrics / critical care",
                    source_reference="ISMP List of Error-Prone Abbreviations (MS/MgSO4)",
                    default_confidence=0.55,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="CAD",
            canonical_key="CAD",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            clinician_review_required=False,
            senses=[
                AbbreviationSense(
                    expansion="coronary artery disease",
                    contextual_clues=[
                        "angina", "stent", "cabg", "angiogram", "ischemic", "chest", "cardiac",
                        "ecg", "troponin", "aspirin", "statin", "ef", "myocardial",
                    ],
                    clinical_domain="cardiology",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.75,
                ),
                AbbreviationSense(
                    expansion="computer-aided detection",
                    contextual_clues=[
                        "mammography", "radiology", "screening", "imaging", "software", "ct", "nodule",
                    ],
                    clinical_domain="radiology",
                    source_reference="NLM / Radiology imaging terminology",
                    default_confidence=0.65,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="PE",
            canonical_key="PE",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            clinician_review_required=True,
            senses=[
                AbbreviationSense(
                    expansion="pulmonary embolism",
                    contextual_clues=[
                        "dvt", "thrombus", "ctpa", "d-dimer", "sob", "dyspnea", "hypoxia",
                        "anticoagulation", "heparin", "wells",
                    ],
                    clinical_domain="pulmonology / emergency medicine",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.65,
                    clinician_review_required=True,
                ),
                AbbreviationSense(
                    expansion="physical examination",
                    contextual_clues=[
                        "vitals", "afebrile", "inspection", "palpation", "auscultation",
                        "percussion", "heent", "abdomen", "general",
                    ],
                    clinical_domain="general medicine",
                    source_reference="Standard clinical chart terminology",
                    default_confidence=0.65,
                ),
                AbbreviationSense(
                    expansion="preeclampsia",
                    contextual_clues=[
                        "pregnant", "pregnancy", "gestational", "proteinuria", "hypertension", "obstetrics",
                    ],
                    clinical_domain="obstetrics / gynecology",
                    source_reference="NLM / Obstetrics terminology",
                    default_confidence=0.60,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="MI",
            canonical_key="MI",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            clinician_review_required=False,
            senses=[
                AbbreviationSense(
                    expansion="myocardial infarction",
                    contextual_clues=[
                        "troponin", "stemi", "nstemi", "ecg", "chest", "angina",
                        "coronary", "aspirin", "cardiac", "ischemia",
                    ],
                    clinical_domain="cardiology",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.75,
                ),
                AbbreviationSense(
                    expansion="mitral insufficiency",
                    contextual_clues=[
                        "regurgitation", "valve", "murmur", "echocardiogram", "systolic",
                    ],
                    clinical_domain="cardiology",
                    source_reference="NLM / Cardiology clinical terminology",
                    default_confidence=0.60,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="PT",
            canonical_key="PT",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            clinician_review_required=False,
            senses=[
                AbbreviationSense(
                    expansion="prothrombin time",
                    contextual_clues=[
                        "inr", "aptt", "coagulation", "warfarin", "bleeding", "lab", "clotting", "seconds",
                    ],
                    clinical_domain="hematology / pathology",
                    source_reference="NLM / Clinical laboratory terminology",
                    default_confidence=0.70,
                ),
                AbbreviationSense(
                    expansion="physical therapy",
                    contextual_clues=[
                        "rehab", "rehabilitation", "mobility", "gait", "exercise", "rom", "ambulation", "orthopedic",
                    ],
                    clinical_domain="physical medicine - rehab",
                    source_reference="Standard clinical chart terminology",
                    default_confidence=0.70,
                ),
                AbbreviationSense(
                    expansion="patient",
                    contextual_clues=[
                        "c/o", "complains", "presented", "history", "discharged", "admitted", "age", "year-old",
                    ],
                    clinical_domain="general medicine",
                    source_reference="Standard clinical chart terminology",
                    default_confidence=0.70,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="U",
            canonical_key="U",
            ambiguity_status=AmbiguityStatus.HIGH_RISK_ISMP,
            clinician_review_required=True,
            case_sensitive=True,
            notes="ISMP Do-Not-Use abbreviation ('U' for units can be misread as 0, 4, or cc).",
            senses=[
                AbbreviationSense(
                    expansion="units",
                    contextual_clues=["insulin", "heparin", "erythropoietin", "subcutaneous", "sc", "iv"],
                    clinical_domain="pharmacology / endocrinology",
                    source_reference="ISMP Error-Prone Abbreviations List (U)",
                    default_confidence=0.60,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="QD",
            canonical_key="QD",
            ambiguity_status=AmbiguityStatus.HIGH_RISK_ISMP,
            clinician_review_required=True,
            notes="ISMP Do-Not-Use abbreviation (can be misread as QID or OD).",
            senses=[
                AbbreviationSense(
                    expansion="once daily (quaque die)",
                    contextual_clues=["tab", "mg", "po", "daily", "dose", "medication"],
                    clinical_domain="pharmacology / prescription",
                    source_reference="ISMP Error-Prone Abbreviations List (QD)",
                    default_confidence=0.70,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="BD",
            canonical_key="BD",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            clinician_review_required=False,
            senses=[
                AbbreviationSense(
                    expansion="twice daily (bis in die)",
                    contextual_clues=[
                        "tab", "tablet", "cap", "mg", "po", "days", "rx", "metformin",
                        "augmentin", "amoxicillin", "after", "food", "dose",
                    ],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription convention / Indian clinical prescribing",
                    default_confidence=0.80,
                ),
                AbbreviationSense(
                    expansion="bipolar disorder",
                    contextual_clues=[
                        "mania", "manic", "depressive", "lithium", "mood", "psychiatry", "valproate",
                    ],
                    clinical_domain="psychiatry / psychology",
                    source_reference="NLM / Psychiatry clinical terminology",
                    default_confidence=0.65,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="TDS",
            canonical_key="TDS",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="three times daily (ter die sumendum)",
                    contextual_clues=["tab", "cap", "mg", "syrup", "days", "po", "rx"],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription convention / Indian clinical prescribing",
                    default_confidence=0.90,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="TID",
            canonical_key="TID",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="three times daily (ter in die)",
                    contextual_clues=["tab", "cap", "mg", "po", "days", "rx"],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription terminology",
                    default_confidence=0.90,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="QID",
            canonical_key="QID",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="four times daily (quater in die)",
                    contextual_clues=["tab", "cap", "mg", "po", "days", "drops"],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription terminology",
                    default_confidence=0.90,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="HS",
            canonical_key="HS",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            clinician_review_required=False,
            senses=[
                AbbreviationSense(
                    expansion="at bedtime (hora somni)",
                    contextual_clues=["tab", "mg", "night", "sleep", "statin", "atorvastatin", "po"],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription convention / Indian clinical prescribing",
                    default_confidence=0.75,
                ),
                AbbreviationSense(
                    expansion="hidradenitis suppurativa",
                    contextual_clues=["dermatology", "axilla", "groin", "nodules", "abscess", "skin"],
                    clinical_domain="dermatology",
                    source_reference="NLM / Dermatology terminology",
                    default_confidence=0.65,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="SOS",
            canonical_key="SOS",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="if necessary / as needed (si opus sit)",
                    contextual_clues=["fever", "pain", "tab", "paracetamol", "prn", "mg"],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription convention / Indian clinical prescribing",
                    default_confidence=0.88,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="PRN",
            canonical_key="PRN",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="as needed (pro re nata)",
                    contextual_clues=["pain", "fever", "nausea", "tab", "mg", "dose"],
                    clinical_domain="pharmacology / prescription",
                    source_reference="Standard Latin prescription terminology",
                    default_confidence=0.90,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="STAT",
            canonical_key="STAT",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="immediately (statim)",
                    contextual_clues=["iv", "inj", "emergency", "ecg", "dose", "now"],
                    clinical_domain="emergency medicine / pharmacology",
                    source_reference="Standard clinical terminology",
                    default_confidence=0.90,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="PO",
            canonical_key="PO",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="by mouth / orally (per os)",
                    contextual_clues=["tab", "cap", "syrup", "mg", "od", "bd", "tid"],
                    clinical_domain="pharmacology / route",
                    source_reference="Standard Latin prescription terminology",
                    default_confidence=0.92,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="IV",
            canonical_key="IV",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            case_sensitive=True,
            senses=[
                AbbreviationSense(
                    expansion="intravenous",
                    contextual_clues=["inj", "infusion", "fluid", "ns", "rl", "line", "mg", "stat"],
                    clinical_domain="pharmacology / route",
                    source_reference="Standard clinical route terminology",
                    default_confidence=0.92,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="IM",
            canonical_key="IM",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            case_sensitive=True,
            senses=[
                AbbreviationSense(
                    expansion="intramuscular",
                    contextual_clues=["inj", "injection", "deltoid", "gluteal", "vaccine", "mg"],
                    clinical_domain="pharmacology / route",
                    source_reference="Standard clinical route terminology",
                    default_confidence=0.90,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="SC",
            canonical_key="SC",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            case_sensitive=True,
            senses=[
                AbbreviationSense(
                    expansion="subcutaneous",
                    contextual_clues=["insulin", "heparin", "enoxaparin", "inj", "abdomen", "iu"],
                    clinical_domain="pharmacology / route",
                    source_reference="Standard clinical route terminology",
                    default_confidence=0.80,
                ),
                AbbreviationSense(
                    expansion="sickle cell",
                    contextual_clues=["anemia", "crisis", "hemoglobin", "hematology"],
                    clinical_domain="hematology / oncology",
                    source_reference="NLM / Hematology terminology",
                    default_confidence=0.65,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="HTN",
            canonical_key="HTN",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="hypertension",
                    contextual_clues=["bp", "blood", "pressure", "amlodipine", "telmisartan", "mmhg", "k/c/o"],
                    clinical_domain="cardiology / general medicine",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.95,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="T2DM",
            canonical_key="T2DM",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="type 2 diabetes mellitus",
                    contextual_clues=["metformin", "hba1c", "glucose", "insulin", "fbs", "ppbs"],
                    clinical_domain="endocrinology / general medicine",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.95,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="DM",
            canonical_key="DM",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="diabetes mellitus",
                    contextual_clues=["glucose", "hba1c", "insulin", "metformin", "sugar", "htn", "fbs"],
                    clinical_domain="endocrinology / general medicine",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.85,
                ),
                AbbreviationSense(
                    expansion="dermatomyositis",
                    contextual_clues=["rash", "heliotrope", "proximal", "weakness", "ck", "rheumatology"],
                    clinical_domain="rheumatology / dermatology",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.65,
                    clinician_review_required=True,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="COPD",
            canonical_key="COPD",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="chronic obstructive pulmonary disease",
                    contextual_clues=["smoker", "inhaler", "tiotropium", "spirometry", "wheeze", "dyspnea"],
                    clinical_domain="pulmonology",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.95,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="SOB",
            canonical_key="SOB",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="shortness of breath",
                    contextual_clues=["c/o", "dyspnea", "spo2", "chest", "respiratory", "cough"],
                    clinical_domain="pulmonology / emergency medicine",
                    source_reference="Standard clinical chart terminology",
                    default_confidence=0.92,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="CP",
            canonical_key="CP",
            ambiguity_status=AmbiguityStatus.AMBIGUOUS,
            clinician_review_required=True,
            senses=[
                AbbreviationSense(
                    expansion="chest pain",
                    contextual_clues=["ecg", "troponin", "angina", "sob", "c/o", "radiating", "cardiac"],
                    clinical_domain="cardiology / emergency medicine",
                    source_reference="Standard clinical chart terminology",
                    default_confidence=0.70,
                ),
                AbbreviationSense(
                    expansion="cerebral palsy",
                    contextual_clues=["spastic", "pediatrics", "developmental", "delay", "motor", "neurology"],
                    clinical_domain="pediatrics / neurology",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.70,
                ),
                AbbreviationSense(
                    expansion="chronic pancreatitis",
                    contextual_clues=["amylase", "lipase", "epigastric", "steatorrhea", "pancreas", "gastroenterology"],
                    clinical_domain="gastroenterology",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.65,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="CXR",
            canonical_key="CXR",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="chest radiograph (chest x-ray)",
                    contextual_clues=["infiltrates", "effusion", "lung", "pa", "radiology", "pneumonia"],
                    clinical_domain="radiology / pulmonology",
                    source_reference="Standard clinical imaging terminology",
                    default_confidence=0.95,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="CABG",
            canonical_key="CABG",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="coronary artery bypass grafting",
                    contextual_clues=["s/p", "cardiac", "surgery", "sternotomy", "graft", "cad"],
                    clinical_domain="cardiology / surgery",
                    source_reference="NLM / MeSH clinical terminology",
                    default_confidence=0.95,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="CBC",
            canonical_key="CBC",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="complete blood count",
                    contextual_clues=["hb", "wbc", "platelets", "lab", "anemia"],
                    clinical_domain="hematology / pathology",
                    source_reference="NLM / Clinical laboratory terminology",
                    default_confidence=0.94,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="LFT",
            canonical_key="LFT",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="liver function test",
                    contextual_clues=["bilirubin", "ast", "alt", "sgot", "sgpt", "hepatic", "lab"],
                    clinical_domain="gastroenterology / pathology",
                    source_reference="NLM / Clinical laboratory terminology",
                    default_confidence=0.92,
                ),
            ],
        ),
        AbbreviationEntry(
            abbreviation="RFT",
            canonical_key="RFT",
            ambiguity_status=AmbiguityStatus.UNAMBIGUOUS,
            senses=[
                AbbreviationSense(
                    expansion="renal function test",
                    contextual_clues=["creatinine", "urea", "bun", "egfr", "kidney", "nephrology"],
                    clinical_domain="nephrology / pathology",
                    source_reference="Standard clinical laboratory terminology",
                    default_confidence=0.90,
                ),
            ],
        ),
    ]
