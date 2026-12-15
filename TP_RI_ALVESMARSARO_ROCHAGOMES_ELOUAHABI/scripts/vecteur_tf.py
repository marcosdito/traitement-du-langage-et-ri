# Auteurs : Rocha Gomes Marcos
# Choix technique: Python Classique
# Objectif : Représentation vectorielle des documents pondérée par la fréquence brute
#            du terme dans le document TF(t, d).
# Entrées : Collection_Nettoyee/CACM-xxxx.txt (un terme racinisé par ligne)
# Sorties : resultats/vecteurs_tf.txt (format "doc -> id_terme:tf id_terme:tf ...")

import os

from pretraitement import RESULTATS, lire_collection_nettoyee
from indexation import calculer_tf, calculer_df, ecrire_vecteurs


def main():
    os.makedirs(RESULTATS, exist_ok=True)
    tf = calculer_tf(lire_collection_nettoyee())
    ids_termes = {t: i for i, t in enumerate(sorted(calculer_df(tf)), start=1)}

    chemin = os.path.join(RESULTATS, "vecteurs_tf.txt")
    ecrire_vecteurs(chemin, tf, ids_termes, lambda t, nb: "%d" % nb)
    print("%d vecteurs TF -> %s" % (len(tf), chemin))


if __name__ == "__main__":
    main()