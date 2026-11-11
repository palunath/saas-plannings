import requests
import random
import json

employes = ["Alice", "Bob", "Charlie", "David", "Emma", "Fabien"]
jours = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi"]
shifts = ["Ouverture", "Fermeture"]

# 1. SCÉNARIO FIXE POUR LA COMPARAISON
indisponibilites = {}
personnes_en_conge = random.sample(employes, 2)
for emp in personnes_en_conge:
    indisponibilites[emp] = [random.choice(jours)]

preferences = {}
for emp in employes:
    if random.random() > 0.4:
        preferences[emp] = {random.choice(jours): random.choice(shifts)}

print("--- 🎲 SCÉNARIO ALÉATOIRE GÉNÉRÉ ---")
print(json.dumps({"indisponibilites": indisponibilites, "preferences": preferences}, indent=2, ensure_ascii=False))
print("-" * 50)

# 2. TEST DES 4 MODES
modes_a_tester = ["equitable", "preferences", "productif", "equilibre"]

for mode in modes_a_tester:
    payload = {
        "employes": employes,
        "jours": jours,
        "shifts": shifts,
        "besoins": {j: {"Ouverture": 2, "Fermeture": 2} for j in jours},
        "preferences": preferences,
        "indisponibilites": indisponibilites,
        "mode": mode  # <-- C'EST ICI QU'ON CHANGE LE COMPORTEMENT DE L'IA
    }

    print(f"\n🚀 TEST DU MODE : {mode.upper()}...")
    try:
        reponse = requests.post("http://localhost:8000/generate-planning", json=payload)
        
        if reponse.status_code == 200:
            print(f"✅ Réussite pour le mode {mode}.")
            # On affiche le résultat pour comparer
            print(json.dumps(reponse.json(), indent=2, ensure_ascii=False))
        else:
            print(f"❌ ERREUR {reponse.status_code} : {reponse.text}")
    except requests.exceptions.ConnectionError:
        print("❌ L'API n'est pas allumée.")
        break
    print("=" * 50)