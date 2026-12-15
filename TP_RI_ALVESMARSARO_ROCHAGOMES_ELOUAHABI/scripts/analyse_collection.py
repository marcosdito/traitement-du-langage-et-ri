# Auteurs       : Arthur Alves Marsaro
# Choix technique: NLTK / Python
# Objectif      : Analyser statistiquement la collection nettoyée.
# Entrées       : Collection_Nettoyee/
# Sorties       : resultats/vocabulaire.txt, df.txt,
#                 tf_tot.txt, courbe_zipf.png

from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = ROOT / "Collection_Nettoyee"
RESULTS_DIR = ROOT / "resultats"


def analyse_collection():
    """Calcule le vocabulaire, le DF et le TF total."""

    df = Counter()
    tf_total = Counter()

    documents = list(CLEAN_DIR.glob("*.txt"))

    if not documents:
        raise FileNotFoundError(
            "Aucun document trouvé dans Collection_Nettoyee."
        )

    for document in documents:

        tokens = document.read_text(
            encoding="utf-8"
        ).split()

        # Fréquence totale des termes
        tf_total.update(tokens)

        # Fréquence documentaire
        df.update(set(tokens))

    vocabulaire = sorted(tf_total.keys())

    return vocabulaire, df, tf_total, len(documents)


def save_results(vocabulaire, df, tf_total):
    """Enregistre les résultats statistiques."""

    RESULTS_DIR.mkdir(exist_ok=True)

    # Vocabulaire
    with open(
        RESULTS_DIR / "vocabulaire.txt",
        "w", encoding="utf-8"
    ) as file:
        for term in vocabulaire:
            file.write(f"{term}\n")

    # DF
    with open(
        RESULTS_DIR / "df.txt",
        "w", encoding="utf-8"
    ) as file:
        for term in vocabulaire:
            file.write(f"{term} {df[term]}\n")

    # TF_total
    with open(
        RESULTS_DIR / "tf_tot.txt",
        "w", encoding="utf-8"
    ) as file:
        for term, freq in tf_total.most_common():
            file.write(f"{term} {freq}\n")


def plot_zipf(tf_total):
    """Trace la loi de Zipf en échelle logarithmique."""

    frequencies = sorted(
        tf_total.values(),
        reverse=True
    )

    ranks = range(1, len(frequencies) + 1)

    plt.figure(figsize=(10, 6))

    plt.loglog(
        ranks,
        frequencies,
        label="Collection CACM"
    )

    plt.xlabel("Rang du terme")
    plt.ylabel("Fréquence totale")
    plt.title("Loi de Zipf - Collection CACM")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "courbe_zipf.png",
        dpi=300
    )

    plt.close()


def main():

    vocabulaire, df, tf_total, n_docs = analyse_collection()

    save_results(vocabulaire, df, tf_total)

    plot_zipf(tf_total)

    print(f"Nombre de documents : {n_docs}")
    print(f"Taille du vocabulaire : {len(vocabulaire)}")
    print(f"Nombre total de termes : {sum(tf_total.values())}")

    print("\nLes 10 termes les plus fréquents :")

    for term, freq in tf_total.most_common(10):
        print(f"{term}: {freq}")

    print("\nAnalyse terminée avec succès.")


if __name__ == "__main__":
    main()