# Auteurs : Rocha Gomes Marcos
# Choix technique: Python Classique
# Objectif : Représentation vectorielle des documents pondérée TF-IDF :
#            poids(t, d) = TF(t, d) * (log(N / DF(t)) + 1).
# Entrées : Collection_Nettoyee/CACM-xxxx.txt (un terme racinisé par ligne)
# Sorties : resultats/vecteurs_tfidf.txt (format "doc -> id_terme:poids id_terme:poids ...")

import os

from pretraitement import RESULTATS, lire_collection_nettoyee
from indexation import calculer_tf, calculer_df, calculer_idf, ecrire_vecteurs


def main():
    os.makedirs(RESULTATS, exist_ok=True)
    tf = calculer_tf(lire_collection_nettoyee())
    df = calculer_df(tf)
    idf = calculer_idf(df, len(tf))
    ids_termes = {t: i for i, t in enumerate(sorted(df), start=1)}

    chemin = os.path.join(RESULTATS, "vecteurs_tfidf.txt")
    ecrire_vecteurs(chemin, tf, ids_termes, lambda t, nb: "%.4f" % (nb * idf[t]))
    print("%d vecteurs TF-IDF -> %s" % (len(tf), chemin))


if __name__ == "__main__":
    main()