from ortools.sat.python import cp_model

def generer_planning_base():
    #inputs 
    employes = ['Alice', 'Bob', 'Charlie', 'David']
    jours = ['Lundi', 'Mardi', 'Mercredi']
    shifts = ['Ouverture', 'Fermeture']
    
    num_employes = len(employes)
    num_jours = len(jours)
    num_shifts = len(shifts)
    
    
    model = cp_model.CpModel()
    
    
    planning = {}
    for e in range(num_employes):
        for j in range(num_jours):
            for s in range(num_shifts):
                planning[(e, j, s)] = model.NewBoolVar(f'shift_{employes[e]}_{jours[j]}_{shifts[s]}')
                
    
    for e in range(num_employes):
        for j in range(num_jours):
            model.AddAtMostOne(planning[(e, j, s)] for s in range(num_shifts))
            
    personnes_requises = 2
    for j in range(num_jours):
        for s in range(num_shifts):
            model.Add(sum(planning[(e, j, s)] for e in range(num_employes)) == personnes_requises)
            
    
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print("✅ Planning généré avec succès !\n")
        for j in range(num_jours):
            print(f"--- {jours[j]} ---")
            for s in range(num_shifts):
                equipe = []
                for e in range(num_employes):
                    if solver.Value(planning[(e, j, s)]) == 1:
                        equipe.append(employes[e])
                print(f"  {shifts[s]:<10} : {', '.join(equipe)}")
    else:
        print("❌ Infeasible : Aucune solution mathématique ne respecte ces contraintes.")

if __name__ == '__main__':
    generer_planning_base()