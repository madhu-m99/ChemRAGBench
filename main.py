"""
Usage
-----
python chemragbench_generator.py \
  --target 500 \
  --out_csv chemragbench_scaled.csv \
  --out_jsonl chemragbench_scaled.jsonl \
  --seed 42 \
  --min_per_seed 4 --max_per_seed 30

Tip: Start with 300–600 to inspect quality, then push to 1000.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

# -------------------------------
# 1) Seed Questions (50 total)
# -------------------------------
# Each seed carries primary domain, difficulty, and an initial scaling tag.
# You can edit/extend these seeds as needed; downstream generation adapts automatically.
SEEDS: List[Dict] = [
    # Easy (10)
    {"id": 1, "question": "What is the molecular formula of benzene?", "difficulty": "easy", "domains": ["organic"], "scaling": "factual"},
    {"id": 2, "question": "What is the oxidation state of iron in FeCl₃?", "difficulty": "easy", "domains": ["inorganic"], "scaling": "factual"},
    {"id": 3, "question": "Which functional group in aspirin makes it an ester?", "difficulty": "easy", "domains": ["medicinal"], "scaling": "factual"},
    {"id": 4, "question": "What does HOMO stand for in molecular orbital theory?", "difficulty": "easy", "domains": ["computational"], "scaling": "factual"},
    {"id": 5, "question": "What is the bond angle in methane?", "difficulty": "easy", "domains": ["physical"], "scaling": "factual"},
    {"id": 6, "question": "Name one greenhouse gas other than CO₂.", "difficulty": "easy", "domains": ["environmental"], "scaling": "factual"},
    {"id": 7, "question": "What is the IUPAC name of CH₃CH₂OH?", "difficulty": "easy", "domains": ["organic"], "scaling": "factual"},
    {"id": 8, "question": "Which block of the periodic table does copper belong to?", "difficulty": "easy", "domains": ["inorganic"], "scaling": "factual"},
    {"id": 9, "question": "At standard conditions, what is the density of water?", "difficulty": "easy", "domains": ["physical"], "scaling": "factual"},
    {"id": 10, "question": "Which neurotransmitter is synthesized from tyrosine?", "difficulty": "easy", "domains": ["medicinal"], "scaling": "factual"},

    # Medium (10)
    {"id": 11, "question": "Compare the acidity of phenol and ethanol.", "difficulty": "medium", "domains": ["organic"], "scaling": "comparative"},
    {"id": 12, "question": "Which has a higher melting point: NaCl or MgO? Explain.", "difficulty": "medium", "domains": ["inorganic"], "scaling": "comparative"},
    {"id": 13, "question": "Which has greater lipophilicity: caffeine or nicotine?", "difficulty": "medium", "domains": ["medicinal"], "scaling": "comparative"},
    {"id": 14, "question": "In CO, which is higher in energy: σ(2p) or π(2p)?", "difficulty": "medium", "domains": ["computational"], "scaling": "comparative"},
    {"id": 15, "question": "Why does NH₃ have a higher boiling point than PH₃?", "difficulty": "medium", "domains": ["physical"], "scaling": "explain"},
    {"id": 16, "question": "Which is more persistent in the atmosphere: CO₂ or CH₄?", "difficulty": "medium", "domains": ["environmental"], "scaling": "comparative"},
    {"id": 17, "question": "Which has stronger hydrogen bonding: HF or HCl?", "difficulty": "medium", "domains": ["organic"], "scaling": "comparative"},
    {"id": 18, "question": "Which complex is more stable: [Fe(CN)₆]³⁻ or [Fe(H₂O)₆]³⁺?", "difficulty": "medium", "domains": ["inorganic"], "scaling": "comparative"},
    {"id": 19, "question": "Compare the analgesic potency of ibuprofen and paracetamol.", "difficulty": "medium", "domains": ["medicinal"], "scaling": "comparative"},
    {"id": 20, "question": "Which has a higher enthalpy of vaporization: ethanol or benzene?", "difficulty": "medium", "domains": ["physical"], "scaling": "comparative"},

    # Hard (10)
    {"id": 21, "question": "Retrieve and compare the ¹H NMR chemical shifts of benzene and toluene.", "difficulty": "hard", "domains": ["organic"], "scaling": "retrieval"},
    {"id": 22, "question": "What is the standard reduction potential of the MnO₄⁻/Mn²⁺ couple?", "difficulty": "hard", "domains": ["inorganic"], "scaling": "retrieval"},
    {"id": 23, "question": "Retrieve the oral LD50 values (rat) of ethanol vs methanol.", "difficulty": "hard", "domains": ["medicinal"], "scaling": "retrieval"},
    {"id": 24, "question": "Using DFT references, what is the calculated HOMO–LUMO gap of ethylene?", "difficulty": "hard", "domains": ["computational"], "scaling": "retrieval"},
    {"id": 25, "question": "Retrieve the solubility of NaCl in water at 0 °C and 100 °C.", "difficulty": "hard", "domains": ["physical"], "scaling": "retrieval"},
    {"id": 26, "question": "What is the Henry’s law constant for CO₂ in water at 25 °C?", "difficulty": "hard", "domains": ["environmental"], "scaling": "retrieval"},
    {"id": 27, "question": "Retrieve the IR carbonyl stretching frequency of acetone.", "difficulty": "hard", "domains": ["organic"], "scaling": "retrieval"},
    {"id": 28, "question": "What is the crystal structure (space group) of NaCl?", "difficulty": "hard", "domains": ["inorganic"], "scaling": "retrieval"},
    {"id": 29, "question": "Compare the logP values of aspirin and ibuprofen.", "difficulty": "hard", "domains": ["medicinal"], "scaling": "retrieval"},
    {"id": 30, "question": "Retrieve and compare the enthalpies of combustion of methane and propane.", "difficulty": "hard", "domains": ["physical"], "scaling": "retrieval"},

    # Very Hard (10)
    {"id": 31, "question": "Compare the UV–Vis λmax values of benzene, naphthalene, and anthracene; explain the effect of conjugation.", "difficulty": "very_hard", "domains": ["organic"], "scaling": "synthesis"},
    {"id": 32, "question": "Retrieve ligand field stabilization energies for high-spin vs low-spin Fe(II) hexaaqua complexes.", "difficulty": "very_hard", "domains": ["inorganic"], "scaling": "synthesis"},
    {"id": 33, "question": "Retrieve the plasma half-life of warfarin and relate differences to CYP2C9 polymorphisms.", "difficulty": "very_hard", "domains": ["medicinal"], "scaling": "synthesis"},
    {"id": 34, "question": "Compare HF, B3LYP, and MP2 predictions of water’s dipole moment to experiment.", "difficulty": "very_hard", "domains": ["computational"], "scaling": "synthesis"},
    {"id": 35, "question": "Retrieve enthalpies of vaporization of water, ethanol, and methanol; explain hydrogen-bonding effects.", "difficulty": "very_hard", "domains": ["physical"], "scaling": "synthesis"},
    {"id": 36, "question": "Compare the aqueous solubility of benzene, toluene, and phenol at 25 °C.", "difficulty": "very_hard", "domains": ["environmental"], "scaling": "synthesis"},
    {"id": 37, "question": "Retrieve and interpret the ¹³C NMR of benzaldehyde (key peaks and assignments).", "difficulty": "very_hard", "domains": ["organic"], "scaling": "synthesis"},
    {"id": 38, "question": "Retrieve the band gaps of silicon and germanium; explain conductivity differences.", "difficulty": "very_hard", "domains": ["inorganic"], "scaling": "synthesis"},
    {"id": 39, "question": "Compare binding affinities of acetylcholine and nicotine for nicotinic receptors.", "difficulty": "very_hard", "domains": ["medicinal"], "scaling": "synthesis"},
    {"id": 40, "question": "Retrieve the activation energy for SN1 hydrolysis of tert‑butyl chloride.", "difficulty": "very_hard", "domains": ["physical"], "scaling": "synthesis"},

    # Extremely Difficult (10)
    {"id": 41, "question": "Retrieve C–H bond dissociation energies for methane, ethane, and benzene; explain hybridization effects.", "difficulty": "extremely_difficult", "domains": ["organic"], "scaling": "cross_domain"},
    {"id": 42, "question": "Compare crystal structures and lattice parameters of rutile vs anatase TiO₂; explain photocatalytic differences.", "difficulty": "extremely_difficult", "domains": ["inorganic"], "scaling": "cross_domain"},
    {"id": 43, "question": "Retrieve logP and oral bioavailability of paclitaxel; explain formulation challenges.", "difficulty": "extremely_difficult", "domains": ["medicinal"], "scaling": "cross_domain"},
    {"id": 44, "question": "Compare B3LYP vs PBE0 HOMO–LUMO gaps of C₆₀; relate to experimental UV–Vis.", "difficulty": "extremely_difficult", "domains": ["computational"], "scaling": "cross_domain"},
    {"id": 45, "question": "Retrieve ΔH and ΔS for dissolution of NaCl in water; explain spontaneity.", "difficulty": "extremely_difficult", "domains": ["physical"], "scaling": "cross_domain"},
    {"id": 46, "question": "Retrieve bioconcentration factor (BCF) of PCBs in fish; explain persistence and bioaccumulation.", "difficulty": "extremely_difficult", "domains": ["environmental"], "scaling": "cross_domain"},
    {"id": 47, "question": "Compare experimental vs computed Diels–Alder reaction barriers (methods & discrepancies).", "difficulty": "extremely_difficult", "domains": ["organic", "computational"], "scaling": "cross_domain"},
    {"id": 48, "question": "Retrieve the standard enthalpy of formation of [Cu(NH₃)₄]²⁺; explain the chelate effect.", "difficulty": "extremely_difficult", "domains": ["inorganic"], "scaling": "cross_domain"},
    {"id": 49, "question": "Compare CYP450 metabolic pathways of codeine vs morphine.", "difficulty": "extremely_difficult", "domains": ["medicinal"], "scaling": "cross_domain"},
    {"id": 50, "question": "Compare hydration free energies of Na⁺ vs K⁺ from simulation and experiment; relate to ion channel selectivity.", "difficulty": "extremely_difficult", "domains": ["computational", "environmental", "biochem"], "scaling": "cross_domain"},
]

# -------------------------------
# 2) Domain Pools & Vocab
# -------------------------------
POOLS = {
    "organic": {
        "molecules": [
            "benzene", "toluene", "phenol", "aniline", "naphthalene", "benzaldehyde",
            "acetone", "ethanol", "methanol", "acetic acid", "formic acid", "ethylamine",
            "propane", "butane", "cyclohexane", "styrene", "anisole", "pyridine"
        ],
        "properties": [
            "boiling point", "melting point", "density", "refractive index",
            "pKa", "¹H NMR chemical shifts", "¹³C NMR chemical shifts", "IR carbonyl stretch",
            "UV–Vis λmax"
        ],
        "spectral_regions": {
            "IR": ["~1700 cm⁻¹ (C=O)", "3200–3600 cm⁻¹ (O–H)", "2100–2260 cm⁻¹ (C≡N/C≡C)"],
            "NMR_H": ["6.5–8 ppm (aromatic H)", "0.9–1.5 ppm (alkyl H)", "2–3 ppm (allylic/benzylic H)"],
            "NMR_C": ["190–220 ppm (aldehyde C)", "125–150 ppm (aromatic C)", "10–60 ppm (aliphatic C)"]
        }
    },
    "inorganic": {
        "species": [
            "NaCl", "KCl", "MgO", "Si", "Ge", "TiO₂ (rutile)", "TiO₂ (anatase)",
            "[Fe(CN)₆]³⁻", "[Fe(H₂O)₆]²⁺", "[Cu(NH₃)₄]²⁺", "MnO₄⁻/Mn²⁺", "Fe²⁺/Fe",
            "Cu²⁺/Cu", "Na⁺", "K⁺"
        ],
        "properties": [
            "standard reduction potential", "crystal structure (space group)", "band gap",
            "lattice parameter", "coordination number", "ligand field stabilization energy"
        ]
    },
    "medicinal": {
        "drugs": [
            "aspirin", "ibuprofen", "paracetamol", "acetaminophen", "caffeine", "nicotine",
            "warfarin", "paclitaxel", "codeine", "morphine"
        ],
        "properties": [
            "logP", "oral LD50 (rat)", "oral bioavailability", "plasma half-life",
            "CYP450 metabolic pathway", "binding affinity (Ki/Kd)"
        ],
        "targets": ["nAChR", "COX-1", "COX-2", "CYP2C9", "CYP2D6", "μ-opioid receptor"]
    },
    "computational": {
        "methods": ["HF", "B3LYP", "PBE0", "ωB97X-D", "MP2", "CCSD(T)"],
        "basis_sets": ["6-31G*", "def2-SVP", "def2-TZVP", "cc-pVDZ", "cc-pVTZ"],
        "molecules": ["H₂O", "NH₃", "CH₄", "C₂H₄", "C₆₀", "CO", "CO₂", "Na⁺", "K⁺"],
        "properties": ["HOMO–LUMO gap", "dipole moment", "vibrational frequencies", "reaction barrier"]
    },
    "physical": {
        "properties": [
            "enthalpy of vaporization", "enthalpy of combustion", "heat capacity",
            "entropy of dissolution", "enthalpy of dissolution", "solubility", "density"
        ],
        "conditions": ["at 0 °C", "at 25 °C", "at 50 °C", "at 100 °C", "at 1 atm", "in water", "in ethanol"]
    },
    "environmental": {
        "species": ["CO₂", "CH₄", "O₂", "N₂", "benzene", "toluene", "phenol", "PCBs", "DDT"],
        "properties": ["Henry’s law constant", "aqueous solubility", "bioconcentration factor (BCF)", "persistence half-life"]
    }
}

# -------------------------------
# 3) Difficulty & Template System
# -------------------------------
# Templates are short text patterns that get populated with domain pools.
# Hard+ tiers emphasize retrieval and multi-source synthesis.

def _pick(seq: List[str]) -> str:
    return random.choice(seq)

TEMPLATES = {
    "easy": [
        "What is the {prop} of {ent} {cond}?",
        "State the {prop} for {ent} {cond}.",
        "Give the definition or typical value of {prop} for {ent} {cond}."
    ],
    "medium": [
        "Compare the {prop} of {ent1} and {ent2} {cond} and explain briefly.",
        "Which is larger: the {prop} of {ent1} or {ent2} {cond}? Justify.",
        "Order {ent1}, {ent2}, and {ent3} by {prop} {cond} and explain the trend."
    ],
    "hard": [
        "Retrieve the {prop} of {ent1} and {ent2} {cond} from reliable sources and explain the difference.",
        "Report numeric values for the {prop} of {ent1} {cond}; cite at least one data source.",
        "Find two sources for the {prop} of {ent1} {cond} and reconcile discrepancies."
    ],
    "very_hard": [
        "Retrieve and compare the {prop} of {ent1}, {ent2}, and {ent3} {cond}; explain the trend using underlying principles.",
        "Using multiple sources, synthesize values for the {prop} of {ent1}/{ent2} {cond} and provide a mechanistic rationale.",
        "Aggregate tabulated data for the {prop} across {ent1}, {ent2}, {ent3} {cond}; explain any outliers."
    ],
    "extremely_difficult": [
        "Retrieve the {prop} of {ent1}, {ent2}, and {ent3} under {condA} and {condB}; rationalize differences using thermodynamic or quantum arguments.",
        "From at least two databases, extract {prop} for {ent1} vs {ent2} {cond} and integrate with theoretical analysis.",
        "Cross-validate {prop} values for {ent1}/{ent2}/{ent3} under varying {cond} and reconcile conflicting reports with literature rationale."
    ]
}

# Map difficulty to a generic scaling label
SCALING_LABEL = {
    "easy": "factual",
    "medium": "comparative",
    "hard": "retrieval",
    "very_hard": "synthesis",
    "extremely_difficult": "cross_domain",
}

# -------------------------------
# 4) Utility: ID, normalization, sampling
# -------------------------------

def stable_id(text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return h


def normalize_q(text: str) -> str:
    # Strip repeated whitespace and lowercase for dedup
    t = re.sub(r"\s+", " ", text).strip().lower()
    return t


# -------------------------------
# 5) Question Factory
# -------------------------------
class QuestionFactory:
    def __init__(self, pools: Dict):
        self.pools = pools

    # Domain-aware entity/property pickers
    def pick_entities_props(self, domain: str, k_entities: int = 1) -> Tuple[List[str], str, str, str]:
        cond = None
        condA = None
        condB = None
        if domain == "organic":
            ents = random.sample(self.pools[domain]["molecules"], k_entities)
            prop = _pick(self.pools[domain]["properties"])
            cond = _pick(["at 25 °C", "at 1 atm", "in CDCl₃", "in water"])
        elif domain == "inorganic":
            ents = random.sample(self.pools[domain]["species"], k_entities)
            prop = _pick(self.pools[domain]["properties"])
            cond = _pick(["at 25 °C", "at 1 atm", "in solid state"])
        elif domain == "medicinal":
            ents = random.sample(self.pools[domain]["drugs"], k_entities)
            prop = _pick(self.pools[domain]["properties"])
            cond = _pick(["in humans", "oral route", "at pH 7.4", "in plasma"])
        elif domain == "computational":
            ents = random.sample(self.pools[domain]["molecules"], k_entities)
            method = _pick(self.pools[domain]["methods"])
            basis = _pick(self.pools[domain]["basis_sets"])
            prop = _pick(self.pools[domain]["properties"]) + f" (computed at {method}/{basis})"
            cond = _pick(["gas phase", "aqueous implicit solvent", "298 K"])
        elif domain == "physical":
            # Use generic substances from organic/inorganic pools to broaden physical props
            substance_pool = (
                self.pools["organic"]["molecules"][:8]
                + ["NaCl", "KCl", "H₂O", "CO₂", "CH₄", "methane", "propane"]
            )
            ents = random.sample(substance_pool, k_entities)
            prop = _pick(self.pools[domain]["properties"])
            cond = _pick(self.pools[domain]["conditions"])
        elif domain == "environmental":
            ents = random.sample(self.pools[domain]["species"], k_entities)
            prop = _pick(self.pools[domain]["properties"])
            cond = _pick(["at 25 °C", "freshwater", "seawater", "air–water system"])
        else:
            ents = ["benzene"]
            prop = "property"
            cond = "at 25 °C"

        # Optional second condition for extreme tier
        condA = cond
        condB = _pick([c for c in ["at 0 °C", "at 50 °C", "at 100 °C", "in ethanol", "in hexane"] if c != cond])
        return ents, prop, cond, condA, condB

    def instantiate_template(self, difficulty: str, domain: str) -> str:
        return _pick(TEMPLATES[difficulty])

    def generate_from_seed(self, seed: Dict, n_variants: int) -> List[Dict]:
        domain_primary = seed["domains"][0]
        out = []
        for _ in range(n_variants):
            # Number of entities needed depends on the template we pick
            template = self.instantiate_template(seed["difficulty"], domain_primary)
            # Count placeholders to pick entities
            n_ent = 1 + template.count("{ent2}") + template.count("{ent3}")
            ents, prop, cond, condA, condB = self.pick_entities_props(domain_primary, k_entities=n_ent)

            text = template
            # Fill placeholders
            rep = {
                "{prop}": prop,
                "{ent}": ents[0],
                "{ent1}": ents[0],
                "{ent2}": ents[1] if len(ents) > 1 else ents[0],
                "{ent3}": ents[2] if len(ents) > 2 else ents[0],
                "{cond}": cond,
                "{condA}": condA,
                "{condB}": condB,
            }
            for k, v in rep.items():
                text = text.replace(k, v)

            # Compose metadata
            qid = stable_id(text + "|" + ",".join(seed.get("domains", [])) + "|" + seed["difficulty"])
            record = {
                "id": qid,
                "question": text,
                "difficulty": seed["difficulty"],
                "domains": seed.get("domains", []),
                "scaling": SCALING_LABEL.get(seed["difficulty"], seed.get("scaling", "")),
                "base_seed_id": seed["id"],
                "base_seed_question": seed["question"],
                "template": template,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "perturbations": {
                    "entities": ents,
                    "property": prop,
                    "conditions": [cond],
                },
            }
            out.append(record)
        return out

# -------------------------------
# 6) Generation Orchestrator
# -------------------------------

def distribute_counts(total: int, n_items: int, min_per_item: int, max_per_item: int) -> List[int]:
    """Distribute `total` across `n_items` bounded by [min,max] as evenly as possible."""
    base = total // n_items
    rem = total % n_items
    base = max(min_per_item, min(base, max_per_item))
    counts = [base] * n_items
    i = 0
    # Add remainder while respecting max
    while sum(counts) < total:
        if counts[i] < max_per_item:
            counts[i] += 1
        i = (i + 1) % n_items
        # Safety valve
        if all(c >= max_per_item for c in counts):
            break
    return counts


def balance_by_difficulty(seeds: List[Dict], target: int, mix: Dict[str, float]) -> Dict[int, int]:
    """Return a mapping seed_id -> n_variants, respecting a difficulty mix.
    mix example: {"easy":0.2, "medium":0.2, "hard":0.25, "very_hard":0.2, "extremely_difficult":0.15}
    """
    seeds_by_diff: Dict[str, List[Dict]] = {}
    for s in seeds:
        seeds_by_diff.setdefault(s["difficulty"], []).append(s)

    per_seed_counts: Dict[int, int] = {}
    assigned_total = 0
    for diff, group in seeds_by_diff.items():
        group_target = int(round(target * mix.get(diff, 0)))
        counts = distribute_counts(group_target, len(group), min_per_item=2, max_per_item=40)
        for s, c in zip(group, counts):
            per_seed_counts[s["id"]] = c
        assigned_total += sum(counts)

    # If rounding left us short/over, adjust greedily
    all_ids = [s["id"] for s in seeds]
    idx = 0
    while assigned_total < target:
        sid = all_ids[idx % len(all_ids)]
        per_seed_counts[sid] = per_seed_counts.get(sid, 0) + 1
        assigned_total += 1
        idx += 1
    return per_seed_counts


# -------------------------------
# 7) Main generation function
# -------------------------------

def generate_dataset(
    target_size: int = 500,
    seeds: List[Dict] = SEEDS,
    pools: Dict = POOLS,
    difficulty_mix: Optional[Dict[str, float]] = None,
    min_per_seed: int = 2,
    max_per_seed: int = 40,
    rng_seed: Optional[int] = 42,
) -> List[Dict]:
    """Generate a scaled dataset from seeds with domain-aware templates."""
    if difficulty_mix is None:
        difficulty_mix = {
            "easy": 0.18,
            "medium": 0.20,
            "hard": 0.25,            # ensure robust RAG content
            "very_hard": 0.22,
            "extremely_difficult": 0.15,
        }
    # Normalize mix
    s = sum(difficulty_mix.values())
    difficulty_mix = {k: v / s for k, v in difficulty_mix.items()}

    if rng_seed is not None:
        random.seed(rng_seed)

    factory = QuestionFactory(pools)

    per_seed_counts = balance_by_difficulty(seeds, target_size, difficulty_mix)

    # Generate variants
    raw: List[Dict] = []
    for seed in seeds:
        n = per_seed_counts.get(seed["id"], 0)
        n = max(min_per_seed, min(n, max_per_seed))
        raw.extend(factory.generate_from_seed(seed, n))

    # Deduplicate on normalized question text
    seen = set()
    deduped = []
    for r in raw:
        key = normalize_q(r["question"]) + "|" + ",".join(r.get("domains", [])) + "|" + r["difficulty"]
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    # If we lost too many due to dupes, top up from random seeds
    while len(deduped) < target_size:
        seed = random.choice(seeds)
        new = factory.generate_from_seed(seed, 1)[0]
        key = normalize_q(new["question"]) + "|" + ",".join(new.get("domains", [])) + "|" + new["difficulty"]
        if key not in seen:
            seen.add(key)
            deduped.append(new)

    # Truncate to exact target size
    return deduped[:target_size]


# -------------------------------
# 8) Export helpers
# -------------------------------

def export_csv(rows: List[Dict], path: str) -> None:
    if not rows:
        return
    # Flatten perturbations (entities/property/conditions) for CSV readability
    flat_rows = []
    for r in rows:
        rr = r.copy()
        pert = rr.pop("perturbations", {})
        rr["entities"] = ", ".join(pert.get("entities", []))
        rr["property"] = pert.get("property", "")
        rr["conditions"] = ", ".join(pert.get("conditions", []))
        rr["domains"] = ",".join(rr.get("domains", []))
        flat_rows.append(rr)
    df = pd.DataFrame(flat_rows)
    df.to_csv(path, index=False)


def export_jsonl(rows: List[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# -------------------------------
# 9) CLI
# -------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ChemRAGBench scaled dataset generator")
    p.add_argument("--target", type=int, default=500, help="Total number of questions to generate")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--out_csv", type=str, default="chemragbench_scaled.csv", help="CSV output path")
    p.add_argument("--out_jsonl", type=str, default="chemragbench_scaled.jsonl", help="JSONL output path")
    p.add_argument("--min_per_seed", type=int, default=2, help="Minimum variants per seed")
    p.add_argument("--max_per_seed", type=int, default=40, help="Maximum variants per seed")
    p.add_argument("--mix", type=str, default="easy:0.18,medium:0.20,hard:0.25,very_hard:0.22,extremely_difficult:0.15",
                   help="Difficulty mix as comma-separated k:v pairs (sum will be normalized)")
    return p.parse_args(argv)


def parse_mix(mix_str: str) -> Dict[str, float]:
    mix: Dict[str, float] = {}
    for chunk in mix_str.split(","):
        if not chunk.strip():
            continue
        k, v = chunk.split(":")
        mix[k.strip()] = float(v)
    return mix


# -------------------------------
# 10) Entry point
# -------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    mix = parse_mix(args.mix)

    random.seed(args.seed)

    rows = generate_dataset(
        target_size=args.target,
        seeds=SEEDS,
        pools=POOLS,
        difficulty_mix=mix,
        min_per_seed=args.min_per_seed,
        max_per_seed=args.max_per_seed,
        rng_seed=args.seed,
    )

    export_csv(rows, args.out_csv)
    export_jsonl(rows, args.out_jsonl)

    # Quick report
    by_diff: Dict[str, int] = {}
    by_domain: Dict[str, int] = {}
    for r in rows:
        by_diff[r["difficulty"]] = by_diff.get(r["difficulty"], 0) + 1
        for d in r.get("domains", []):
            by_domain[d] = by_domain.get(d, 0) + 1

    print(f"Generated: {len(rows)} questions")
    print("By difficulty:")
    for k in sorted(by_diff.keys()):
        print(f"  {k:20s} {by_diff[k]}")
    print("By domain (multi-counted if multi-domain):")
    for k in sorted(by_domain.keys()):
        print(f"  {k:20s} {by_domain[k]}")

    print(f"\nWrote: {args.out_csv} and {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
