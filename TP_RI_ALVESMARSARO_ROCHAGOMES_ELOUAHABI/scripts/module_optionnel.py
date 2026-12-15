# Auteurs : Rocha Gomes Marcos
# Choix technique: NLTK
# Objectif : Module optionnel NLTK : extrait les bigrammes et trigrammes les plus fréquents de
#            la collection CACM avec nltk.collocations, les classe par Information Mutuelle (PMI),
#            puis s'en sert pour améliorer le moteur vectoriel : un document qui contient une
#            collocation de la requête (ex. "time sharing") reçoit un bonus pondéré par sa PMI.
# Entrées : Collection_Nettoyee/CACM-xxxx.txt, Collection_Brute/CACM-xxxx.txt (formes lisibles),
#           resultats/index_inverse.txt, data/query.text et data/qrels.text (option --eval)
# Sorties : resultats/collocations.txt, affichage des résultats et des mesures d'évaluation
# Usage : python module_optionnel.py                      -> extraction des collocations
#         python module_optionnel.py "time sharing system" -> recherche avec bonus collocations
#         python module_optionnel.py --eval                -> comparaison avec le moteur de base

import os
import sys
from collections import Counter, defaultdict

from nltk.collocations import (
    BigramAssocMeasures, BigramCollocationFinder,
    TrigramAssocMeasures, TrigramCollocationFinder,
)

from pretraitement import (
    BRUTE, DATA, RESULTATS, charger_mots_vides, lire_cacm, lire_collection_nettoyee,
    nom_fichier, pretraiter, racine, tokeniser,
)
from moteur_recherche import charger_index, rechercher

FREQ_MIN = 5     # une collocation doit apparaître au moins 5 fois dans la collection
TOP = 20         # nombre de collocations affichées / sauvegardées par liste
LAMBDA = 0.1     # poids du bonus collocations dans le score final
K = 5


# ---------------------------------------------------------------------------
# 1. Extraction des collocations (nltk.collocations)
# ---------------------------------------------------------------------------

def extraire_collocations(docs):
    """Bigrammes et trigrammes de la collection nettoyée, sans franchir les frontières
    de documents (from_documents), en ne gardant que ceux vus au moins FREQ_MIN fois."""
    bi = BigramCollocationFinder.from_documents(docs.values())
    tri = TrigramCollocationFinder.from_documents(docs.values())
    bi.apply_freq_filter(FREQ_MIN)
    tri.apply_freq_filter(FREQ_MIN)
    return bi, tri


def formes_lisibles(mots_vides):
    """Racine -> mot d'origine le plus fréquent (ex. 'oper' -> 'operating'), pour l'affichage."""
    compte = defaultdict(Counter)
    for nom in os.listdir(BRUTE):
        with open(os.path.join(BRUTE, nom), encoding="utf-8") as f:
            for mot in tokeniser(f.read()):
                if mot not in mots_vides and len(mot) > 1:
                    compte[racine(mot)][mot] += 1
    return {r: c.most_common(1)[0][0] for r, c in compte.items()}


def lisible(ngramme, formes):
    return " ".join(formes.get(t, t) for t in ngramme)


def sauvegarder(bi, tri, formes):
    sections = [
        ("Bigrammes les plus fréquents", bi.ngram_fd.most_common(TOP), "freq"),
        ("Bigrammes classés par Information Mutuelle (PMI)",
         bi.score_ngrams(BigramAssocMeasures.pmi)[:TOP], "pmi"),
        ("Trigrammes les plus fréquents", tri.ngram_fd.most_common(TOP), "freq"),
        ("Trigrammes classés par Information Mutuelle (PMI)",
         tri.score_ngrams(TrigramAssocMeasures.pmi)[:TOP], "pmi"),
    ]
    lignes = []
    for titre, liste, mesure in sections:
        lignes.append("# %s (fréquence >= %d)" % (titre, FREQ_MIN))
        for ngramme, valeur in liste:
            v = "%d" % valeur if mesure == "freq" else "%.3f" % valeur
            lignes.append("%-40s %-30s %s=%s" % (lisible(ngramme, formes), " ".join(ngramme), mesure, v))
        lignes.append("")

    chemin = os.path.join(RESULTATS, "collocations.txt")
    with open(chemin, "w", encoding="utf-8") as f:
        f.write("\n".join(lignes))
    return chemin, lignes


# ---------------------------------------------------------------------------
# 2. Exploitation : bonus de pertinence basé sur la PMI
# ---------------------------------------------------------------------------

class MoteurCollocations:
    def __init__(self):
        self.mots_vides = charger_mots_vides()
        self.index, self.normes = charger_index()
        docs = lire_collection_nettoyee()
        self.bi, self.tri = extraire_collocations(docs)

        # PMI de chaque bigramme retenu (on ne garde que les associations positives)
        self.pmi = {b: s for b, s in self.bi.score_ngrams(BigramAssocMeasures.pmi) if s > 0}
        # bigrammes réellement adjacents dans chaque document
        self.bigrammes_doc = {d: set(zip(t, t[1:])) for d, t in docs.items()}

    def collocations_requete(self, termes):
        return [b for b in zip(termes, termes[1:]) if b in self.pmi]

    def rechercher(self, requete, k=K, lam=LAMBDA):
        """score(d) = cos(q, d) + lam * bonus(d), avec
        bonus(d) = somme des PMI des collocations de la requête présentes dans d
                   / somme des PMI de toutes les collocations de la requête   (dans [0, 1])."""
        candidats = rechercher(requete, self.index, self.normes, self.mots_vides, k=len(self.normes))
        colls = self.collocations_requete(pretraiter(requete, self.mots_vides))
        total = sum(self.pmi[b] for b in colls)
        if not colls or lam == 0:
            return candidats[:k], colls

        resultats = []
        for d, cos in candidats:
            bonus = sum(self.pmi[b] for b in colls if b in self.bigrammes_doc.get(d, ())) / total
            resultats.append((d, cos + lam * bonus))
        resultats.sort(key=lambda x: (-x[1], x[0]))
        return resultats[:k], colls


# ---------------------------------------------------------------------------
# 3. Évaluation : moteur de base (lam = 0) contre moteur + collocations
# ---------------------------------------------------------------------------

def charger_qrels():
    pertinents = defaultdict(set)
    with open(os.path.join(DATA, "qrels.text")) as f:
        for ligne in f:
            c = ligne.split()
            if len(c) >= 2:
                pertinents[int(c[0])].add(int(c[1]))
    return pertinents


def mesurer(moteur, requetes, pertinents, lam):
    p5 = ap = 0.0
    n = 0
    for qid, champs in requetes.items():
        rel = pertinents.get(qid)
        if not rel:
            continue
        res, _ = moteur.rechercher(champs["W"] or champs["T"], k=len(moteur.normes), lam=lam)
        p5 += sum(1 for d, _ in res[:5] if d in rel) / 5
        trouves, somme = 0, 0.0
        for rang, (d, _) in enumerate(res, 1):
            if d in rel:
                trouves += 1
                somme += trouves / rang
        ap += somme / len(rel)
        n += 1
    return n, p5 / n, ap / n


def evaluer(moteur):
    requetes = lire_cacm(os.path.join(DATA, "query.text"))
    pertinents = charger_qrels()
    print("%-28s %8s %8s" % ("", "P@5", "MAP"))
    for lam in (0.0, 0.05, 0.1, 0.2, 0.3):
        n, p5, map_ = mesurer(moteur, requetes, pertinents, lam)
        nom = "base (cosinus seul)" if lam == 0 else "collocations lambda=%.2f" % lam
        print("%-28s %8.3f %8.3f" % (nom, p5, map_))
    print("(%d requêtes évaluées)" % n)


# ---------------------------------------------------------------------------

def titre(doc_id):
    with open(os.path.join(BRUTE, nom_fichier(doc_id)), encoding="utf-8") as f:
        return f.readline().strip()


def main():
    args = sys.argv[1:]

    if not args:
        docs = lire_collection_nettoyee()
        bi, tri = extraire_collocations(docs)
        formes = formes_lisibles(charger_mots_vides())
        chemin, lignes = sauvegarder(bi, tri, formes)
        print("\n".join(lignes))
        print("-> %s" % chemin)
        return

    moteur = MoteurCollocations()
    if args == ["--eval"]:
        evaluer(moteur)
        return

    resultats, colls = moteur.rechercher(" ".join(args))
    print("Collocations détectées dans la requête : %s"
          % (", ".join("%s %s (PMI=%.2f)" % (a, b, moteur.pmi[(a, b)]) for a, b in colls) or "aucune"))
    if not resultats:
        print("  (aucun document trouvé)")
    for rang, (d, s) in enumerate(resultats, 1):
        print("  %d. [CACM-%04d] score=%.4f  %s" % (rang, d, s, titre(d)))


if __name__ == "__main__":
    main()
