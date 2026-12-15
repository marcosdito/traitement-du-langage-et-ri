 # Auteur : El Ouahabi Meriame
# Choix technique : Python classique
# Objectif : Moteur de recherche vectoriel utilisant TF-IDF et la similarité cosinus.
#             Il retourne les K=5 documents les plus pertinents.
#             Option --eval : évaluation sur les requêtes CACM.
# Entrées : resultats/index_inverse.txt, Collection_Brute/ (titres),
#           data/common_words, data/query.text et data/qrels.text.
# Sorties : affichage des résultats de recherche et des mesures d'évaluation.
# Usage : python moteur_recherche.py "time sharing operating system"
#         python moteur_recherche.py
#         python moteur_recherche.py --eval


import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pretraitement import (
    BRUTE, DATA, RESULTATS, charger_mots_vides, lire_cacm,
    nom_fichier, pretraiter
)

K = 5


def charger_index(chemin=None):
    """Charge l'index inversé et calcule les normes des documents."""
    chemin = chemin or os.path.join(RESULTATS, "index_inverse.txt")
    index, carres = {}, defaultdict(float)

    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            terme, postings = ligne.rstrip("\n").split(" -> ")
            index[terme] = {}

            for p in postings.split():
                d, w = p.split(":")
                index[terme][int(d)] = float(w)
                carres[int(d)] += float(w) ** 2

    return index, {d: math.sqrt(c) for d, c in carres.items()}


def rechercher(requete, index, normes, mots_vides, k=K):
    """Recherche et classe les documents par similarité cosinus."""
    q = Counter(t for t in pretraiter(requete, mots_vides) if t in index)

    if not q:
        return []

    norme_q = math.sqrt(sum(w * w for w in q.values()))
    scores = defaultdict(float)

    for t, wq in q.items():
        for d, wd in index[t].items():
            scores[d] += wq * wd

    classes = [
        (d, s / (norme_q * normes[d]))
        for d, s in scores.items()
    ]

    classes.sort(key=lambda x: (-x[1], x[0]))

    return classes[:k]


def titre(doc_id):
    chemin = os.path.join(BRUTE, nom_fichier(doc_id))

    with open(chemin, encoding="utf-8") as f:
        return f.readline().strip()


def afficher(resultats):
    if not resultats:
        print("  (aucun document trouvé)")
        return

    for rang, (d, s) in enumerate(resultats, 1):
        print("  %d. [CACM-%04d] score=%.4f  %s"
              % (rang, d, s, titre(d)))


def evaluer(index, normes, mots_vides):
    requetes = lire_cacm(os.path.join(DATA, "query.text"))
    pertinents = defaultdict(set)

    with open(os.path.join(DATA, "qrels.text")) as f:
        for ligne in f:
            c = ligne.split()
            if len(c) >= 2:
                pertinents[int(c[0])].add(int(c[1]))

    p5, ap, n = 0.0, 0.0, 0

    for qid, champs in requetes.items():
        rel = pertinents.get(qid)

        if not rel:
            continue

        res = rechercher(
            champs["W"] or champs["T"],
            index, normes, mots_vides,
            k=len(normes)
        )

        p5 += sum(1 for d, _ in res[:5] if d in rel) / 5

        trouves, somme = 0, 0.0

        for rang, (d, _) in enumerate(res, 1):
            if d in rel:
                trouves += 1
                somme += trouves / rang

        ap += somme / len(rel)
        n += 1

    if n == 0:
        print("Aucune requête évaluable.")
        return

    print(
        "Requêtes évaluées : %d | Précision@5 moyenne = %.3f | MAP = %.3f"
        % (n, p5 / n, ap / n)
    )


def main():
    index, normes = charger_index()
    mots_vides = charger_mots_vides()
    args = sys.argv[1:]

    if args == ["--eval"]:
        evaluer(index, normes, mots_vides)

    elif args:
        afficher(rechercher(" ".join(args), index, normes, mots_vides))

    else:
        while True:
            try:
                q = input("Veuillez entrer votre requête  > ").strip()
            except EOFError:
                break

            if not q:
                break

            afficher(rechercher(q, index, normes, mots_vides))


if __name__ == "__main__":
    main()
