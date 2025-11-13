import os
import pandas as pd
import numpy as np


def encontrar_xlsx():
    """Busca el primer .xlsx en el directorio."""
    for f in os.listdir("."):
        if f.lower().endswith(".xlsx"):
            return f
    return None


def limpiar_columna(col):
    """Convierte columnas a 0/1, cualquier otra cosa -> NaN."""
    return (
        col.astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"": None})
        .apply(lambda x: pd.to_numeric(x, errors="coerce"))
    )


def calcular_kr20(df_items):
    """
    KR-20 para datos binarios (test de aciertos).
    KR20 = (k/(k-1)) * (1 - (suma(p*q)/var_total))
    """
    k = df_items.shape[1]  # número de preguntas
    p = df_items.mean()     # proporción de aciertos por ítem
    q = 1 - p
    var_total = df_items.sum(axis=1).var(ddof=1)

    if var_total == 0:
        return 0  # evita división por cero

    kr20 = (k / (k - 1)) * (1 - (np.sum(p * q) / var_total))
    return kr20


def analizar_tvt(path_excel):
    print(f"\nCargando archivo: {path_excel}")
    df = pd.read_excel(path_excel)

    # Identificar preguntas P1, P2...
    preguntas = [c for c in df.columns if c.upper().startswith("P")]
    if not preguntas:
        print("❌ No se encontraron columnas tipo P1, P2…")
        return

    print(f"\nPreguntas detectadas: {preguntas}")

    # Limpiar
    for p in preguntas:
        df[p] = limpiar_columna(df[p])

    df_items = df[preguntas]

    # ===== 1. Puntuación total por persona =====
    df["total"] = df_items.sum(axis=1)

    # ===== 2. Dificultad (media de aciertos) =====
    dificultad = df_items.mean().sort_values(ascending=False)

    # ===== 3. Discriminación (correlación ítem-total corregida) =====
    discriminacion = {}
    for p in preguntas:
        total_sin_item = df["total"] - df[p]
        discriminacion[p] = df[p].corr(total_sin_item)

    discriminacion = pd.Series(discriminacion).sort_values(ascending=False)

    # ===== 4. Correlación entre ítems =====
    correlacion_items = df_items.corr()

    # ===== 5. Fiabilidad KR-20 =====
    kr20 = calcular_kr20(df_items)

    # ===== EXPORTAR RESULTADOS =====
    dificultad.to_csv("tvt_dificultad.csv", sep=";")
    discriminacion.to_csv("tvt_discriminacion.csv", sep=";")
    correlacion_items.to_csv("tvt_correlaciones.csv", sep=";")
    df.to_csv("tvt_resultados_completos.csv", sep=";", index=False)

    # ===== RESUMEN =====
    print("\n=== RESULTADOS DEL TVT ===\n")

    print("---- DIFICULTAD (proporción de aciertos) ----")
    print(dificultad)

    print("\n---- DISCRIMINACIÓN (correlación ítem-total) ----")
    print(discriminacion)

    print("\n---- FIABILIDAD DEL TEST (KR-20) ----")
    print(f"KR-20 = {kr20:.4f}")

    print("\n---- PUNTUACIÓN TOTAL ----")
    print(df["total"].describe())

    print("\nArchivos generados:")
    print(" - tvt_dificultad.csv")
    print(" - tvt_discriminacion.csv")
    print(" - tvt_correlaciones.csv")
    print(" - tvt_resultados_completos.csv")
    print("\nAnálisis completado.")


if __name__ == "__main__":
    xlsx = encontrar_xlsx()
    if not xlsx:
        print("❌ No se encontró ningún archivo .xlsx en este directorio.")
    else:
        analizar_tvt(xlsx)
