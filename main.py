from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, RootModel
from ortools.sat.python import cp_model


class PlanningRequest(BaseModel):
    employes: List[str]
    jours: List[str]
    shifts: List[str]
    besoins: Dict[str, Dict[str, int]]


class PlanningResponse(RootModel[Dict[str, Dict[str, List[str]]]]):
    pass


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def resolve_planning(request: PlanningRequest) -> Dict[str, Dict[str, List[str]]]:
    employes = request.employes
    jours = request.jours
    shifts = request.shifts

    if not employes or not jours or not shifts:
        raise HTTPException(status_code=400, detail="employes, jours et shifts doivent contenir au moins une valeur.")

    if len(set(employes)) != len(employes):
        raise HTTPException(status_code=400, detail="La liste des employes contient des doublons.")

    model = cp_model.CpModel()
    planning = {}

    for e, employe in enumerate(employes):
        for j, jour in enumerate(jours):
            for s, shift in enumerate(shifts):
                planning[(e, j, s)] = model.NewBoolVar(f"shift_{employe}_{jour}_{shift}")

    for e in range(len(employes)):
        for j in range(len(jours)):
            model.AddAtMostOne(planning[(e, j, s)] for s in range(len(shifts)))

    for j in range(len(jours)):
        for s in range(len(shifts)):
            besoin = request.besoins.get(jours[j], {}).get(shifts[s], 0)
            model.Add(sum(planning[(e, j, s)] for e in range(len(employes))) == besoin)

    closure_name = next((shift for shift in shifts if shift.casefold() == "fermeture"), None)
    if closure_name is not None:
        index_fermeture = shifts.index(closure_name)
        max_fermetures = model.NewIntVar(0, len(jours), "max_fermetures")
        min_fermetures = model.NewIntVar(0, len(jours), "min_fermetures")

        for e in range(len(employes)):
            somme_fermetures = sum(planning[(e, j, index_fermeture)] for j in range(len(jours)))
            model.Add(max_fermetures >= somme_fermetures)
            model.Add(min_fermetures <= somme_fermetures)

        model.Minimize(max_fermetures - min_fermetures)

    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise HTTPException(status_code=400, detail="Aucune solution satisfaisante n'a été trouvée.")

    resultat: Dict[str, Dict[str, List[str]]] = {}
    for j, jour in enumerate(jours):
        resultat[jour] = {}
        for s, shift in enumerate(shifts):
            equipe = [
                employes[e]
                for e in range(len(employes))
                if solver.Value(planning[(e, j, s)]) == 1
            ]
            resultat[jour][shift] = equipe

    return resultat


@app.post("/generate-planning", response_model=PlanningResponse)
def generate_planning(request: PlanningRequest):
    return resolve_planning(request)