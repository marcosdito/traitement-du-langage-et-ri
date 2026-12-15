# Auteurs : Rocha Gomes Marcos
# Choix technique: Python Classique
# Objectif : Construit les représentations vectorielles (binaire, TF, TF-IDF) des documents
#            nettoyés et l'index inversé pondéré TF-IDF avec l'algorithme en 3 étapes
#            (extraction des paires, tri, regroupement).
# Entrées : Collection_Nettoyee/CACM-xxxx.txt (un terme racinisé par ligne)
# Sorties : resultats/vecteurs_binaires.txt, resultats/vecteurs_tf.txt,
#           resultats/vecteurs_tfidf.txt (format "doc -> id_terme:valeur ...")
#           resultats/index_inverse.txt (format "terme -> doc:poids doc:poids ...")

import math
import os
from collections import Counter

from pretraitement import RESULTATS, lire_collection_nettoyee


# TF(t, d) : pour chaque document, nombre d'occurrences de chaque terme
def calculer_tf(docs):
    return {doc_id: Counter(termes) for doc_id, termes in docs.items()}


# DF(t) : nombre de documents distincts qui contiennent le terme
def calculer_df(tf):
    df = Counter()
    for compteur in tf.values():
        df.update(compteur.keys())
    return df


# IDF(t) = log(N / DF(t)) + 1.0
def calculer_idf(df, n):
    return {terme: math.log(n / d) + 1.0 for terme, d in df.items()}


# Écrit un fichier de vecteurs : une ligne par document "doc -> id_terme:valeur ..."
# valeur(terme, nb_occurrences) donne la valeur à écrire pour chaque terme du document
def ecrire_vecteurs(chemin, tf, ids_termes, valeur):
    with open(chemin, "w", encoding="utf-8") as f:
        for doc_id in sorted(tf):
            composantes = sorted((ids_termes[t], valeur(t, n)) for t, n in tf[doc_id].items())
            f.write("%d -> %s\n" % (doc_id, " ".join("%d:%s" % c for c in composantes)))


# Index inversé en 3 étapes
def construire_index(tf, idf):
    # extraction : toutes les paires (terme, document)
    paires = [(terme, doc_id) for doc_id, compteur in tf.items() for terme in compteur]

    # tri : par terme, puis par numéro de document
    paires.sort()

    # regroupement : terme -> liste de (document, poids TF*IDF)
    index = {}
    for terme, doc_id in paires:
        poids = tf[doc_id][terme] * idf[terme]
        index.setdefault(terme, []).append((doc_id, poids))
    return index


def ecrire_index(chemin, index):
    with open(chemin, "w", encoding="utf-8") as f:
        for terme in sorted(index):
            postings = " ".join("%d:%.4f" % (d, p) for d, p in index[terme])
            f.write("%s -> %s\n" % (terme, postings))


def main():
    os.makedirs(RESULTATS, exist_ok=True)

    docs = lire_collection_nettoyee()
    n = len(docs)

    tf = calculer_tf(docs)
    df = calculer_df(tf)
    idf = calculer_idf(df, n)

    # identifiant numérique de chaque terme = son rang dans le vocabulaire trié
    ids_termes = {t: i for i, t in enumerate(sorted(df), start=1)}

    ecrire_vecteurs(os.path.join(RESULTATS, "vecteurs_binaires.txt"), tf, ids_termes,
                    lambda t, nb: "1")
    ecrire_vecteurs(os.path.join(RESULTATS, "vecteurs_tf.txt"), tf, ids_termes,
                    lambda t, nb: "%d" % nb)
    ecrire_vecteurs(os.path.join(RESULTATS, "vecteurs_tfidf.txt"), tf, ids_termes,
                    lambda t, nb: "%.4f" % (nb * idf[t]))

    index = construire_index(tf, idf)
    ecrire_index(os.path.join(RESULTATS, "index_inverse.txt"), index)

    print("%d documents, %d termes -> %s" % (n, len(index), RESULTATS))


if __name__ == "__main__":
    main()