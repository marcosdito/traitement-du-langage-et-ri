# Auteurs : El Ouahabi Meriame
# Choix technique: Python Classique
# Objectif : Extrait le titre (.T) et le résumé (.W) de chaque document de cacm.all dans
#            Collection_Brute/, puis nettoie (minuscules, ponctuation/chiffres, mots vides,
#            racinisation de Porter) vers Collection_Nettoyee/. Fournit aussi les fonctions
#            de prétraitement partagées par les autres scripts.
# Entrées : data/cacm.all (corpus balisé), data/common_words (mots vides, un par ligne)
# Sorties : Collection_Brute/CACM-xxxx.txt (texte brut), Collection_Nettoyee/CACM-xxxx.txt
#           (un terme racinisé par ligne)

import os
import re

# Voici les chemins des dossiers du projet
# RACINE = le dossier principal du projet celui qui contient "scripts" et "data"
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(RACINE, "data")                       # les fichiers de départ
BRUTE = os.path.join(RACINE, "Collection_Brute")          # les textes bruts (1 fichier par document)
NETTOYEE = os.path.join(RACINE, "Collection_Nettoyee")    # les textes nettoyés
RESULTATS = os.path.join(RACINE, "resultats")             # les fichiers de résultats

# Reconnaît une ligne qui est une balise du fichier CACM (.I, .T, .W, ...)
BALISE = re.compile(r"^\.([ITWABKNXCD])(?:\s+(\S+))?\s*$")


# Lit un fichier CACM et renvoie un dictionnaire : numéro du document -> titre et résumé
def lire_cacm(chemin):
    docs = {}
    courant = None   # numéro du document en cours de lecture
    balise = None    # dernière balise rencontrée
    with open(chemin, encoding="latin-1") as f:
        for ligne in f:
            m = BALISE.match(ligne)
            if m:
                if m.group(1) == "I":      # nouvelle balise .I : début d'un document
                    courant = int(m.group(2))
                    docs[courant] = {"T": "", "W": ""}
                    balise = None
                else:
                    balise = m.group(1)
                continue
            # on garde seulement le titre (T) et le résumé (W), le reste est ignoré
            if courant is not None and balise in ("T", "W"):
                docs[courant][balise] += ligne.strip() + " "
    return docs


# Nom du fichier d'un document à partir de son numéro
def nom_fichier(doc_id):
    return "CACM-%04d.txt" % doc_id


# Retrouve le numéro du document à partir du nom de son fichier
def id_depuis_nom(nom):
    return int(re.search(r"(\d+)", nom).group(1))


# Racinisation de Porter : on coupe la fin des mots pour ne garder que leur racine.
# Les petites fonctions suivantes servent d'outils à l'algorithme.
_VOY = "aeiou"


# Dit si la lettre numéro i est une consonne ("y" est une voyelle après une consonne)
def _cons(mot, i):
    c = mot[i]
    if c in _VOY:
        return False
    if c == "y":
        return i == 0 or not _cons(mot, i - 1)
    return True


# Compte les enchaînements voyelles puis consonnes, cela mesure la taille du radical
def _mesure(radical):
    forme = "".join("c" if _cons(radical, i) else "v" for i in range(len(radical)))
    return len(re.findall(r"v+c+", forme))


# Vrai si le mot contient au moins une voyelle
def _a_voyelle(radical):
    return any(not _cons(radical, i) for i in range(len(radical)))


# Vrai si le mot finit par deux fois la même consonne
def _double_cons(mot):
    return len(mot) >= 2 and mot[-1] == mot[-2] and _cons(mot, len(mot) - 1)


# Vrai si le mot finit par consonne + voyelle + consonne (la dernière n'étant ni w, x, y)
def _cvc(mot):
    return (len(mot) >= 3 and _cons(mot, len(mot) - 3) and not _cons(mot, len(mot) - 2)
            and _cons(mot, len(mot) - 1) and mot[-1] not in "wxy")


# Remplace la plus longue terminaison trouvée dans la liste, si le radical est assez long
def _regles(mot, regles, mmin):
    for suf, rempl in sorted(regles, key=lambda r: -len(r[0])):
        if mot.endswith(suf):
            radical = mot[: len(mot) - len(suf)]
            return radical + rempl if _mesure(radical) > mmin else mot
    return mot


# Listes des terminaisons à remplacer (fin du mot, remplacement)
_E2 = [("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
       ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"),
       ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"), ("ator", "ate"),
       ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
       ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble")]
_E3 = [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
       ("ful", ""), ("ness", "")]
# Terminaisons simplement supprimées à l'étape 4
_E4 = ["al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent",
       "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize"]


# Renvoie la racine d'un mot anglais avec l'algorithme de Porter
def racine(mot):
    if len(mot) <= 2:      # mot trop court : on ne change rien
        return mot

    # étape 1a : pluriels
    if mot.endswith("sses"):
        mot = mot[:-2]
    elif mot.endswith("ies"):
        mot = mot[:-2]
    elif mot.endswith("ss"):
        pass
    elif mot.endswith("s"):
        mot = mot[:-1]

    # étape 1b : terminaisons "ed" et "ing"
    suite = False
    if mot.endswith("eed"):
        if _mesure(mot[:-3]) > 0:
            mot = mot[:-1]
    elif mot.endswith("ed") and _a_voyelle(mot[:-2]):
        mot, suite = mot[:-2], True
    elif mot.endswith("ing") and _a_voyelle(mot[:-3]):
        mot, suite = mot[:-3], True
    if suite:              # ajustements après avoir coupé "ed" ou "ing"
        if mot.endswith(("at", "bl", "iz")):
            mot += "e"
        elif _double_cons(mot) and mot[-1] not in "lsz":
            mot = mot[:-1]
        elif _mesure(mot) == 1 and _cvc(mot):
            mot += "e"

    # étape 1c : le "y" final devient "i"
    if mot.endswith("y") and _a_voyelle(mot[:-1]):
        mot = mot[:-1] + "i"

    # étapes 2 et 3 : terminaisons longues remplacées par des plus courtes
    mot = _regles(mot, _E2, 0)
    mot = _regles(mot, _E3, 0)

    # étape 4 : suppression de certaines terminaisons si le mot reste assez long
    for suf in sorted(_E4, key=len, reverse=True):
        if mot.endswith(suf):
            radical = mot[: -len(suf)]
            if _mesure(radical) > 1 and (suf != "ion" or radical[-1:] in ("s", "t")):
                mot = radical
            break

    # étape 5 : on enlève un "e" final ou un "l" doublé si c'est utile
    if mot.endswith("e"):
        m = _mesure(mot[:-1])
        if m > 1 or (m == 1 and not _cvc(mot[:-1])):
            mot = mot[:-1]
    if _mesure(mot) > 1 and _double_cons(mot) and mot.endswith("l"):
        mot = mot[:-1]
    return mot


# Lit le fichier common_words et renvoie l'ensemble des mots vides
def charger_mots_vides(chemin=None):
    chemin = chemin or os.path.join(DATA, "common_words")
    with open(chemin, encoding="latin-1") as f:
        return {l.strip().lower() for l in f if l.strip()}


# Découpe le texte en mots : minuscules, lettres seulement (ni ponctuation ni chiffres)
def tokeniser(texte):
    return re.findall(r"[a-z]+", texte.lower())


# Nettoyage complet : découpage, mots vides, mots d'une lettre, puis racinisation
def pretraiter(texte, mots_vides):
    return [racine(t) for t in tokeniser(texte) if t not in mots_vides and len(t) > 1]


# Relit Collection_Nettoyee et renvoie : numéro du document -> liste de ses termes
def lire_collection_nettoyee():
    docs = {}
    for nom in sorted(os.listdir(NETTOYEE)):
        with open(os.path.join(NETTOYEE, nom), encoding="utf-8") as f:
            docs[id_depuis_nom(nom)] = f.read().split()
    return docs


def main():
    # création des dossiers de sortie s'ils n'existent pas
    os.makedirs(BRUTE, exist_ok=True)
    os.makedirs(NETTOYEE, exist_ok=True)

    mots_vides = charger_mots_vides()
    docs = lire_cacm(os.path.join(DATA, "cacm.all"))

    for doc_id, champs in docs.items():
        # texte brut = titre + résumé
        texte = (champs["T"] + "\n" + champs["W"]).strip() + "\n"
        with open(os.path.join(BRUTE, nom_fichier(doc_id)), "w", encoding="utf-8") as f:
            f.write(texte)
        # texte nettoyé : un terme par ligne
        termes = pretraiter(texte, mots_vides)
        with open(os.path.join(NETTOYEE, nom_fichier(doc_id)), "w", encoding="utf-8") as f:
            f.write("\n".join(termes) + ("\n" if termes else ""))

    print("%d documents -> %s et %s" % (len(docs), BRUTE, NETTOYEE))


# lance main() seulement si on exécute ce fichier directement
if __name__ == "__main__":
    main()