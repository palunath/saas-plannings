from ortools.sat.python import cp_model

def generer_planning_base():
    # 1. Les Données (Inputs de ton futur SaaS)
    employes = ['Alice', 'Bob', 'Charlie', 'David']
    jours = ['Lundi', 'Mardi', 'Mercredi']
    shifts = ['Ouverture', 'Fermeture']
    
    num_employes = len(employes)
    num_jours = len(jours)
    num_shifts = len(shifts)
    
    # Initialisation du modèle CP-SAT
    model = cp_model.CpModel()
    
    # 2. Le cœur du moteur : Les Variables Booléennes
    # planning[(e, j, s)] vaut 1 si l'employé 'e' travaille le jour 'j' au shift 's', sinon 0.
    planning = {}
    for e in range(num_employes):
        for j in range(num_jours):
            for s in range(num_shifts):
                planning[(e, j, s)] = model.NewBoolVar(f'shift_{employes[e]}_{jours[j]}_{shifts[s]}')
                
    # 3. Les Contraintes Dures (Inviolables)
    
    # Contrainte A : Un employé fait au maximum 1 shift par jour (pas de double journée)
    for e in range(num_employes):
        for j in range(num_jours):
            model.AddAtMostOne(planning[(e, j, s)] for s in range(num_shifts))
            
    # Contrainte B : Couverture des besoins du resto
    # On impose exactement 2 personnes à l'ouverture, et 2 à la fermeture
    personnes_requises = 2
    for j in range(num_jours):
        for s in range(num_shifts):
            model.Add(sum(planning[(e, j, s)] for e in range(num_employes)) == personnes_requises)
            
    # 4. Exécution du solveur
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    
    # 5. Interprétation du résultat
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