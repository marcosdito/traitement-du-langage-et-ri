# Auteurs : Rocha Gomes Marcos
# Choix technique: Python Classique
# Objectif : Représentation vectorielle binaire des documents nettoyés
#            (1 si le terme est présent dans le document, absent sinon).
# Entrées : Collection_Nettoyee/CACM-xxxx.txt (un terme racinisé par ligne)
# Sorties : resultats/vecteurs_binaires.txt (format "doc -> id_terme:1 id_terme:1 ...")

import os

from pretraitement import RESULTATS, lire_collection_nettoyee
from indexation import calculer_tf, calculer_df, ecrire_vecteurs


def main():
    os.makedirs(RESULTATS, exist_ok=True)
    tf = calculer_tf(lire_collection_nettoyee())
    ids_termes = {t: i for i, t in enumerate(sorted(calculer_df(tf)), start=1)}

    chemin = os.path.join(RESULTATS, "vecteurs_binaires.txt")
    ecrire_vecteurs(chemin, tf, ids_termes, lambda t, nb: "1")
    print("%d vecteurs binaires -> %s" % (len(tf), chemin))


if __name__ == "__main__":
    main()