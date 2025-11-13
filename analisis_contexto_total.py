import pandas as pd
from scipy.stats import spearmanr, kruskal

def main():
    print("Cargando contexto.xlsx\n")
    df = pd.read_excel("contexto.xlsx")

    # Determinar columnas de P1 a P14
    preguntas = [c for c in df.columns if c.startswith("P")]
    print("Preguntas detectadas:", preguntas)

    # Puntuación total
    df["TOTAL"] = df[preguntas].sum(axis=1)

    # Variables de contexto
    contexto_cols = [
        c for c in df.columns
        if c not in preguntas and c != "TOTAL"
    ]
    print("\nVariables contexto:", contexto_cols, "\n")

    resultados = []

    for col in contexto_cols:
        print(f"Analizando variable contextual: {col}")

        # Numérica → correlación Spearman
        if pd.api.types.is_numeric_dtype(df[col]):
            coef, pval = spearmanr(df[col], df["TOTAL"], nan_policy="omit")
            resultados.append([col, "correlacion", coef, pval])

        # Categórica → Kruskal
        else:
            grupos = []
            for val in df[col].dropna().unique():
                grupo = df[df[col] == val]["TOTAL"]
                if grupo.nunique() > 0:
                    grupos.append(grupo)

            if len(grupos) > 1:
                H, pval = kruskal(*grupos)
                resultados.append([col, "kruskal", H, pval])
            else:
                resultados.append([col, "kruskal", "", ""])

    # Guardar CSV
    out = pd.DataFrame(resultados, columns=[
        "contexto", "tipo_test", "estadistico", "pvalor"
    ])
    out.to_csv("contexto_vs_total.csv", index=False)
    print("\n📄 Archivo generado: contexto_vs_total.csv")

if __name__ == "__main__":
    main()
