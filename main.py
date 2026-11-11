from __future__ import annotations

import math
import os
import threading
import unicodedata
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ortools.sat.python import cp_model
from pydantic import BaseModel, Field, model_validator

MODE_WEIGHTS: Dict[str, Dict[str, int]] = {
    "equilibre": {"equite": 34, "pref": 33, "prod": 33},
    "productif": {"equite": 10, "pref": 10, "prod": 80},
    "preferences": {"equite": 10, "pref": 80, "prod": 10},
    "equitable": {"equite": 80, "pref": 10, "prod": 10},
}
MODES = tuple(MODE_WEIGHTS)

MODE_ALIASES: Dict[str, str] = {
    "equilibre": "equilibre", "balance": "equilibre", "balanced": "equilibre",
    "preferences": "preferences", "preference": "preferences", "prefs": "preferences", "pref": "preferences",
    "productif": "productif", "productive": "productif", "productivite": "productif", "prod": "productif",
    "equitable": "equitable", "equite": "equitable", "fair": "equitable", "fairness": "equitable",
}

NOM_OUVERTURE = "ouverture"
NOM_FERMETURE = "fermeture"

SCALE = 10_000
PENALITE_MANQUE = 10_000_000

PART_BLOCS = 0.6
PART_CHANGEMENTS = 0.4

_SLOTS = threading.BoundedSemaphore(int(os.getenv("MAX_CONCURRENT_SOLVES", "2")))


def _strip(texte: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texte.strip().lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_mode(mode: Optional[str]) -> Tuple[str, bool]:
    if mode is None or not mode.strip():
        return "equilibre", True
    cle = MODE_ALIASES.get(_strip(mode))
    return (cle, True) if cle else ("equilibre", False)


def find_shift(shifts: List[str], name: str) -> Optional[int]:
    return next((i for i, s in enumerate(shifts) if s.casefold() == name), None)


class PlanningRequest(BaseModel):
    employes: List[str]
    jours: List[str]
    shifts: List[str]
    besoins: Dict[str, Dict[str, int]]
    preferences: Optional[Dict[str, Dict[str, str]]] = Field(default_factory=dict)
    indisponibilites: Optional[Dict[str, List[str]]] = Field(default_factory=dict)
    mode: Optional[str] = "equilibre"
    max_jours_consecutifs: Optional[int] = Field(default=None, ge=1)
    interdire_fermeture_puis_ouverture: bool = True
    temps_max_secondes: float = Field(default=10.0, gt=0, le=120)

    @model_validator(mode="after")
    def _validate(self) -> "PlanningRequest":
        for nom in ("employes", "jours", "shifts"):
            valeurs = getattr(self, nom)
            if len(set(valeurs)) != len(valeurs):
                raise ValueError(f"'{nom}' contient des doublons")
        for jour, par_shift in self.besoins.items():
            if jour not in self.jours:
                raise ValueError(f"besoins: jour inconnu '{jour}'")
            for shift, n in par_shift.items():
                if shift not in self.shifts:
                    raise ValueError(f"besoins: shift inconnu '{shift}'")
                if n < 0:
                    raise ValueError("besoins: valeur négative")
        return self


class Metriques(BaseModel):
    score_equite: int
    score_preferences: int
    score_productivite: int
    score_equilibre: int
    score_productif: int
    score_pref: int
    score_equitable: int
    confiance_modes: Dict[str, int]
    details_ecarts: str


class PlanningResponse(BaseModel):
    planning: Dict[str, Dict[str, List[str]]]
    metriques: Metriques
    mode_utilise: str = "equilibre"
    statut: str = "optimal"
    taux_couverture: float = 100.0
    temps_resolution_s: float = 0.0
    alertes: List[str] = Field(default_factory=list)
    avertissements: List[str] = Field(default_factory=list)


def prefs_valides(req: PlanningRequest) -> List[Tuple[str, str, str]]:
    indispo = req.indisponibilites or {}
    out = []
    for emp, par_jour in (req.preferences or {}).items():
        if emp not in req.employes:
            continue
        for jour, shift in par_jour.items():
            if jour in req.jours and shift in req.shifts and jour not in indispo.get(emp, []):
                out.append((emp, jour, shift))
    return out


def collecter_avertissements(req: PlanningRequest, mode_brut: Optional[str], mode_connu: bool) -> List[str]:
    av: List[str] = []
    if not mode_connu:
        av.append(f"Mode '{mode_brut}' inconnu : 'equilibre' utilisé. Modes valides : {', '.join(MODES)}.")
    indispo = req.indisponibilites or {}
    for emp, jours in indispo.items():
        if emp not in req.employes:
            av.append(f"Indisponibilité ignorée : employé inconnu '{emp}'.")
            continue
        for jour in jours:
            if jour not in req.jours:
                av.append(f"Indisponibilité ignorée : jour inconnu '{jour}' ({emp}).")
    for emp, par_jour in (req.preferences or {}).items():
        if emp not in req.employes:
            av.append(f"Préférence ignorée : employé inconnu '{emp}'.")
            continue
        for jour, shift in par_jour.items():
            if jour not in req.jours or shift not in req.shifts:
                av.append(f"Préférence ignorée : '{emp}' / '{jour}' / '{shift}' hors périmètre.")
            elif jour in indispo.get(emp, []):
                av.append(f"Préférence impossible : {emp} est indisponible le {jour}.")
    return av


def verifier_contraintes(req: PlanningRequest, planning: Dict[str, Dict[str, List[str]]]) -> List[str]:
    jours, shifts = req.jours, req.shifts
    indispo = req.indisponibilites or {}
    erreurs: List[str] = []
    vu: Dict[Tuple[str, str], str] = {}

    for jour in jours:
        for shift in shifts:
            equipe = planning.get(jour, {}).get(shift, [])
            besoin = req.besoins.get(jour, {}).get(shift, 0)
            if len(equipe) > besoin:
                erreurs.append(f"{jour}/{shift}: {len(equipe)} affectés pour un besoin de {besoin}")
            for emp in equipe:
                if emp not in req.employes:
                    erreurs.append(f"{jour}/{shift}: employé inconnu '{emp}'")
                if jour in indispo.get(emp, []):
                    erreurs.append(f"{emp} affecté le {jour} alors qu'il est indisponible")
                if (emp, jour) in vu:
                    erreurs.append(f"{emp} a deux shifts le {jour}")
                vu[(emp, jour)] = shift

    idx_f, idx_o = find_shift(shifts, NOM_FERMETURE), find_shift(shifts, NOM_OUVERTURE)
    if req.interdire_fermeture_puis_ouverture and idx_f is not None and idx_o is not None:
        for emp in req.employes:
            for j in range(len(jours) - 1):
                if vu.get((emp, jours[j])) == shifts[idx_f] and vu.get((emp, jours[j + 1])) == shifts[idx_o]:
                    erreurs.append(f"{emp}: fermeture le {jours[j]} puis ouverture le {jours[j + 1]}")

    k = req.max_jours_consecutifs
    if k is not None:
        for emp in req.employes:
            serie = 0
            for jour in jours:
                serie = serie + 1 if (emp, jour) in vu else 0
                if serie > k:
                    erreurs.append(f"{emp}: plus de {k} jours consécutifs (jusqu'au {jour})")
                    break
    return erreurs


def compute_scores(req: PlanningRequest, planning: Dict[str, Dict[str, List[str]]]) -> Tuple[Dict[str, int], str]:
    jours, shifts, employes = req.jours, req.shifts, req.employes
    nE, nJ = len(employes), len(jours)
    k = req.max_jours_consecutifs
    idx_ferm = find_shift(shifts, NOM_FERMETURE)

    aff: Dict[Tuple[str, str], str] = {}
    totaux = {e: 0 for e in employes}
    fermes = {e: 0 for e in employes}
    for jour in jours:
        for shift in shifts:
            for emp in planning.get(jour, {}).get(shift, []):
                aff[(emp, jour)] = shift
                totaux[emp] += 1
                if idx_ferm is not None and shift == shifts[idx_ferm]:
                    fermes[emp] += 1

    prefs = prefs_valides(req)
    respectees = sum(1 for emp, jour, shift in prefs if aff.get((emp, jour)) == shift)
    score_pref = 100 if not prefs else round(100 * respectees / len(prefs))

    def exces(valeurs: Dict[str, int]) -> Tuple[int, float]:
        if not valeurs or nE == 0:
            return 0, 0.0
        total = sum(valeurs.values())
        plancher = 0 if total % nE == 0 else 1
        return max(0, max(valeurs.values()) - min(valeurs.values()) - plancher), total / nE

    ex_t, moy_t = exces(totaux)
    ex_f, moy_f = exces(fermes)
    ecart_t = (max(totaux.values()) - min(totaux.values())) if totaux else 0
    ecart_f = (max(fermes.values()) - min(fermes.values())) if fermes else 0
    penalite = 0.7 * ex_t / max(1.0, moy_t) + 0.3 * ex_f / max(1.0, moy_f)
    score_equite = round(100 * (1 - min(1.0, penalite)))

    fragmentations: List[float] = []
    changements = paires = blocs_total = 0
    for emp in employes:
        t = totaux[emp]
        if t == 0:
            continue
        blocs, prec = 0, None
        for jour in jours:
            cur = aff.get((emp, jour))
            if cur and prec is None:
                blocs += 1
            if cur and prec is not None:
                paires += 1
                changements += cur != prec
            prec = cur
        blocs_total += blocs
        ideal = math.ceil(t / k) if k else 1
        pire = max(ideal, min(t, (nJ + 1) // 2))
        frag = 0.0 if pire <= ideal else min(1.0, max(0.0, (blocs - ideal) / (pire - ideal)))
        fragmentations.append(frag)
    frag_moy = sum(fragmentations) / len(fragmentations) if fragmentations else 0.0
    ratio_chg = changements / paires if paires else 0.0
    score_prod = round(100 * (1 - PART_BLOCS * frag_moy - PART_CHANGEMENTS * ratio_chg))

    details = (
        f"Écart total shifts: {ecart_t} | Écart fermetures: {ecart_f} | "
        f"Préférences: {respectees}/{len(prefs)} | Blocs de travail: {blocs_total} | "
        f"Changements de shift: {changements}/{paires}"
    )
    scores = {
        "score_equite": int(max(0, min(100, score_equite))),
        "score_preferences": int(score_pref),
        "score_productivite": int(max(0, min(100, score_prod))),
    }
    return scores, details


def mode_confidence(scores: Dict[str, int]) -> Dict[str, int]:
    out = {}
    for mode, w in MODE_WEIGHTS.items():
        total = (
            w["equite"] * scores["score_equite"]
            + w["pref"] * scores["score_preferences"]
            + w["prod"] * scores["score_productivite"]
        ) / 100
        out[mode] = int(round(min(100, max(0, total))))
    return out


def resolve_planning(req: PlanningRequest, mode: Optional[str] = None, temps_max: Optional[float] = None) -> PlanningResponse:
    mode_brut = req.mode if mode is None else mode
    mode_norm, mode_connu = normalize_mode(mode_brut)
    poids = MODE_WEIGHTS[mode_norm]
    temps = req.temps_max_secondes if temps_max is None else temps_max

    employes, jours, shifts = req.employes, req.jours, req.shifts
    nE, nJ, nS = len(employes), len(jours), len(shifts)
    emp_idx = {e: i for i, e in enumerate(employes)}
    jour_idx = {j: i for i, j in enumerate(jours)}
    idx_ferm = find_shift(shifts, NOM_FERMETURE)
    idx_ouv = find_shift(shifts, NOM_OUVERTURE)

    indispo: List[set] = [set() for _ in range(nE)]
    for emp, liste in (req.indisponibilites or {}).items():
        if emp in emp_idx:
            indispo[emp_idx[emp]].update(jour_idx[j] for j in liste if j in jour_idx)

    model = cp_model.CpModel()

    x: Dict[Tuple[int, int, int], cp_model.IntVar] = {}
    for e in range(nE):
        for j in range(nJ):
            if j in indispo[e]:
                continue
            for s in range(nS):
                x[e, j, s] = model.NewBoolVar(f"x_{e}_{j}_{s}")

    def vars_jour(e: int, j: int) -> List[cp_model.IntVar]:
        return [x[e, j, s] for s in range(nS) if (e, j, s) in x]

    for e in range(nE):
        for j in range(nJ):
            v = vars_jour(e, j)
            if len(v) > 1:
                model.AddAtMostOne(v)

    manques: Dict[Tuple[int, int], cp_model.IntVar] = {}
    total_besoin = 0
    for j, jour in enumerate(jours):
        for s, shift in enumerate(shifts):
            besoin = req.besoins.get(jour, {}).get(shift, 0)
            presents = [x[e, j, s] for e in range(nE) if (e, j, s) in x]
            if besoin == 0:
                if presents:
                    model.Add(sum(presents) == 0)
                continue
            total_besoin += besoin
            manque = model.NewIntVar(0, besoin, f"manque_{j}_{s}")
            model.Add(sum(presents) + manque == besoin)
            manques[j, s] = manque

    if req.interdire_fermeture_puis_ouverture and idx_ferm is not None and idx_ouv is not None:
        for e in range(nE):
            for j in range(nJ - 1):
                a, b = x.get((e, j, idx_ferm)), x.get((e, j + 1, idx_ouv))
                if a is not None and b is not None:
                    model.AddImplication(a, b.Not())

    k = req.max_jours_consecutifs
    if k is not None and nJ > k:
        for e in range(nE):
            for debut in range(nJ - k):
                fenetre = [v for j in range(debut, debut + k + 1) for v in vars_jour(e, j)]
                if len(fenetre) > k:
                    model.Add(sum(fenetre) <= k)

    ecart_expr = None
    if nE >= 2:
        totaux = []
        for e in range(nE):
            t = model.NewIntVar(0, nJ, f"tot_{e}")
            model.Add(t == sum(v for j in range(nJ) for v in vars_jour(e, j)))
            totaux.append(t)
        mx, mn = model.NewIntVar(0, nJ, "max_tot"), model.NewIntVar(0, nJ, "min_tot")
        model.AddMaxEquality(mx, totaux)
        model.AddMinEquality(mn, totaux)
        ecart_expr = mx - mn

        if idx_ferm is not None:
            fermes = []
            for e in range(nE):
                f = model.NewIntVar(0, nJ, f"ferm_{e}")
                model.Add(f == sum(x[e, j, idx_ferm] for j in range(nJ) if (e, j, idx_ferm) in x))
                fermes.append(f)
            fmx, fmn = model.NewIntVar(0, nJ, "max_ferm"), model.NewIntVar(0, nJ, "min_ferm")
            model.AddMaxEquality(fmx, fermes)
            model.AddMinEquality(fmn, fermes)
            ecart_expr = ecart_expr + (fmx - fmn)

    blocs: List[cp_model.IntVar] = []
    changements: List[cp_model.IntVar] = []
    for e in range(nE):
        for j in range(nJ):
            vj = vars_jour(e, j)
            if not vj:
                continue
            prec = vars_jour(e, j - 1) if j > 0 else []
            b = model.NewBoolVar(f"bloc_{e}_{j}")
            model.Add(b >= sum(vj) - sum(prec))
            blocs.append(b)
            if prec:
                c = model.NewBoolVar(f"chg_{e}_{j}")
                changements.append(c)
                for s in range(nS):
                    a = x.get((e, j - 1, s))
                    if a is not None:
                        model.Add(c >= a - x.get((e, j, s), 0) + sum(vj) - 1)

    bonus_pref = []
    for emp, jour, shift in prefs_valides(req):
        var = x.get((emp_idx[emp], jour_idx[jour], shifts.index(shift)))
        if var is not None:
            bonus_pref.append(var)
    nb_prefs = len(bonus_pref)

    charge_moy = max(1.0, total_besoin / max(1, nE))
    c_eq = max(1, round(poids["equite"] * SCALE / charge_moy))
    c_pref = max(1, round(poids["pref"] * SCALE / max(1, nb_prefs)))
    c_bloc = max(1, round(poids["prod"] * SCALE * PART_BLOCS / max(1, nE * ((nJ + 1) // 2))))
    c_chg = max(1, round(poids["prod"] * SCALE * PART_CHANGEMENTS / max(1, nE * (nJ - 1))))

    termes = []
    if manques:
        termes.append(PENALITE_MANQUE * sum(manques.values()))
    if ecart_expr is not None:
        termes.append(c_eq * ecart_expr)
    if nb_prefs:
        termes.append(c_pref * (nb_prefs - sum(bonus_pref)))
    if blocs:
        termes.append(c_bloc * sum(blocs))
    if changements:
        termes.append(c_chg * sum(changements))
    if termes:
        model.Minimize(sum(termes))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = temps
    solver.parameters.num_workers = int(os.getenv("SOLVER_WORKERS", min(8, os.cpu_count() or 1)))
    solver.parameters.random_seed = 42
    with _SLOTS:
        status = solver.Solve(model)

    if status == cp_model.INFEASIBLE:
        raise HTTPException(400, "Aucune solution : les contraintes sont incompatibles.")
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise HTTPException(504, "Aucune solution trouvée dans le temps imparti. Augmente 'temps_max_secondes'.")

    planning: Dict[str, Dict[str, List[str]]] = {j: {s: [] for s in shifts} for j in jours}
    for (e, j, s), var in x.items():
        if solver.BooleanValue(var):
            planning[jours[j]][shifts[s]].append(employes[e])

    alertes = []
    non_couverts = 0
    for (j, s), m in manques.items():
        n = solver.Value(m)
        if n > 0:
            non_couverts += n
            alertes.append(f"{jours[j]} / {shifts[s]} : {n} poste(s) non couvert(s)")

    scores, details = compute_scores(req, planning)
    conf = mode_confidence(scores)

    avertissements = collecter_avertissements(req, mode_brut, mode_connu)
    avertissements += [f"VIOLATION détectée : {err}" for err in verifier_contraintes(req, planning)]

    return PlanningResponse(
        planning=planning,
        mode_utilise=mode_norm,
        statut="optimal" if status == cp_model.OPTIMAL else "faisable",
        taux_couverture=100.0 if total_besoin == 0 else round(100 * (total_besoin - non_couverts) / total_besoin, 1),
        temps_resolution_s=round(solver.WallTime(), 3),
        alertes=alertes,
        avertissements=avertissements,
        metriques=Metriques(
            **scores,
            score_equilibre=conf["equilibre"],
            score_productif=conf["productif"],
            score_pref=conf["preferences"],
            score_equitable=conf["equitable"],
            confiance_modes=conf,
            details_ecarts=details,
        ),
    )


app = FastAPI()

_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/generate-planning", response_model=PlanningResponse)
def generate_planning(request: PlanningRequest) -> PlanningResponse:
    return resolve_planning(request)


@app.post("/generate-planning/compare", response_model=Dict[str, PlanningResponse])
def compare_modes(request: PlanningRequest) -> Dict[str, PlanningResponse]:
    budget = request.temps_max_secondes / len(MODES)
    return {m: resolve_planning(request, mode=m, temps_max=budget) for m in MODES}