import os
import pandas as pd
import numpy as np
from scipy.stats import kruskal, pearsonr


def cargar_excel():
    archivo = "contexto.xlsx"
    if not os.path.exists(archivo):
        raise SystemExit("❌ No se encontró 'contexto.xlsx'.")
    return archivo


def limpiar_columna(col):
    """Convierte columna en números cuando es posible."""
    return (
        col.astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"": None})
        .apply(lambda x: pd.to_numeric(x, errors="coerce"))
    )


def analizar_mapping(df, preguntas, contexto_cols):
    resultados = []

    print("\n=== ANALIZANDO RELACIÓN DE CONTEXTO ↔ PREGUNTAS ===")

    for ctx in contexto_cols:
        print(f"\n### Variable de contexto: {ctx}")

        # Caso 1: variable numérica → correlación
        if df[ctx].dtype in ["float64", "int64"]:
            for p in preguntas:
                x = df[ctx]
                y = df[p]
                mask = ~x.isna() & ~y.isna()

                if mask.sum() > 2:
                    try:
                        corr, pval = pearsonr(x[mask], y[mask])
                    except Exception:
                        corr, pval = np.nan, np.nan
                else:
                    corr, pval = np.nan, np.nan

                resultados.append([ctx, p, "correlacion", corr, pval])

        # Caso 2: variable categórica → Kruskal-Wallis
        else:
            grupos = df[ctx].dropna().unique()

            for p in preguntas:
                listas = [
                    df[df[ctx] == g][p].dropna()
                    for g in grupos
                ]

                try:
                    if len(listas) > 1 and all(len(g) > 0 for g in listas):
                        H, pval = kruskal(*listas)
                    else:
                        H, pval = np.nan, np.nan
                except ValueError:
                    # ❗ Caso donde todos los valores son idénticos
                    H, pval = np.nan, np.nan

                resultados.append([ctx, p, "kruskal", H, pval])

    out = pd.DataFrame(resultados,
                       columns=["contexto", "pregunta", "tipo", "estadistico", "pvalor"])
    out.to_csv("contexto_vs_preguntas.csv", sep=";", index=False)

    print("\n📄 Archivo generado: contexto_vs_preguntas.csv")
    return out


def main():

    archivo = cargar_excel()
    print(f"Cargando: {archivo}")

    # ⭐ Cabeceras correctas en la primera fila
    df = pd.read_excel(archivo, header=0)

    # Quitar columnas realmente vacías
    df = df.dropna(axis=1, how="all")

    # Detectar preguntas: P1, P2, ..., P14
    preguntas = [c for c in df.columns if c.startswith("P")]
    print("\nPreguntas detectadas:", preguntas)

    # El resto son variables de contexto
    contexto_cols = [
        c for c in df.columns
        if c not in preguntas and "marca" not in c.lower()
    ]
    print("\nVariables de contexto detectadas:")
    print(contexto_cols)

    # Limpiar preguntas (0/1)
    for p in preguntas:
        df[p] = limpiar_columna(df[p])

    # Limpiar SPL si es numérico
    for c in contexto_cols:
        if "spl" in c.lower() or "nivel" in c.lower():
            df[c] = limpiar_columna(df[c])

    analizar_mapping(df, preguntas, contexto_cols)


if __name__ == "__main__":
    main()
