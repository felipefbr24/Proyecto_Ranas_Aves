import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal


# =========================
# CONFIGURACIÓN
# =========================
RESULTADO_BIRDNET = r"C:\Users\felipe\Desktop\Proyecto_Ranas\Resultados\Boana_boans__IAvH-CSA-18225__2018-07-13__d4dc506687.BirdNET.selection.table.txt"
CARPETA_SALIDA = r"C:\Users\felipe\Desktop\Proyecto_Ranas\espectogramas"

# Ahora esta variable debe coincidir con la columna "Species Code"
# Ejemplos válidos según tu txt:
# "Boana_boans"
# "Boana_pugnax"
# "otros_ruidos"
# Si lo dejas vacío "", exporta todas las detecciones que superen la confianza mínima
CLASE_OBJETIVO = "Boana_boans"

MIN_CONFIDENCE = 0.50
GUARDAR_AUDIO_RECORTADO = True

# Si quieres quedarte solo con la predicción de mayor confianza por cada ventana de tiempo
SOLO_MEJOR_POR_SEGMENTO = True

# Parámetros del espectrograma
NFFT = 1024
NOVERLAP = 768
CMAP = "magma"


# =========================
# FUNCIONES AUXILIARES
# =========================
def limpiar_nombre(texto: str) -> str:
    texto = str(texto).strip()
    texto = re.sub(r"[^\w\-\.]+", "_", texto)
    return texto[:180]


def normalizar_codigo(texto: str) -> str:
    texto = str(texto).strip().lower()
    texto = re.sub(r"\s+", "", texto)
    return texto


def leer_tabla_birdnet(ruta_txt: str) -> pd.DataFrame:
    df = pd.read_csv(ruta_txt, sep="\t", engine="python")
    df.columns = [c.strip() for c in df.columns]
    return df


def validar_columnas(df: pd.DataFrame):
    requeridas = [
        "Begin Time (s)",
        "End Time (s)",
        "Common Name",
        "Species Code",
        "Confidence",
        "Begin Path",
    ]
    faltantes = [c for c in requeridas if c not in df.columns]
    if faltantes:
        raise ValueError(
            f"Faltan columnas requeridas: {faltantes}\n"
            f"Columnas encontradas: {list(df.columns)}"
        )


def cargar_audio_segmento(audio_path: str, t_ini: float, t_fin: float):
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"No existe el archivo de audio: {audio_path}")

    audio, sr = sf.read(audio_path)

    if getattr(audio, "ndim", 1) > 1:
        audio = np.mean(audio, axis=1)

    start_sample = max(0, int(t_ini * sr))
    end_sample = min(len(audio), int(t_fin * sr))

    if end_sample <= start_sample:
        raise ValueError(f"Segmento inválido: {t_ini} - {t_fin}")

    segmento = audio[start_sample:end_sample]
    return segmento, sr


def guardar_espectrograma(segmento: np.ndarray, sr: int, ruta_png: str, titulo: str):
    freqs, times, sxx = signal.spectrogram(
        segmento,
        fs=sr,
        window="hann",
        nperseg=NFFT,
        noverlap=NOVERLAP,
        scaling="density",
        mode="magnitude"
    )

    sxx_db = 10 * np.log10(sxx + 1e-12)

    plt.figure(figsize=(10, 4))
    plt.pcolormesh(times, freqs, sxx_db, shading="gouraud", cmap=CMAP)
    plt.ylabel("Frecuencia (Hz)")
    plt.xlabel("Tiempo (s)")
    plt.title(titulo)
    plt.colorbar(label="Intensidad (dB)")
    plt.tight_layout()
    plt.savefig(ruta_png, dpi=150)
    plt.close()


# =========================
# PROCESO PRINCIPAL
# =========================
def main():
    salida = Path(CARPETA_SALIDA)
    salida.mkdir(parents=True, exist_ok=True)

    carpeta_specs = salida / "espectrogramas"
    carpeta_specs.mkdir(exist_ok=True)

    carpeta_wavs = salida / "segmentos_audio"
    if GUARDAR_AUDIO_RECORTADO:
        carpeta_wavs.mkdir(exist_ok=True)

    df = leer_tabla_birdnet(RESULTADO_BIRDNET)
    validar_columnas(df)

    # Convertir columnas numéricas
    df["Confidence"] = pd.to_numeric(df["Confidence"], errors="coerce")
    df["Begin Time (s)"] = pd.to_numeric(df["Begin Time (s)"], errors="coerce")
    df["End Time (s)"] = pd.to_numeric(df["End Time (s)"], errors="coerce")

    df = df.dropna(
        subset=[
            "Begin Time (s)",
            "End Time (s)",
            "Common Name",
            "Species Code",
            "Confidence",
            "Begin Path",
        ]
    ).copy()

    # Mostrar etiquetas disponibles
    print("\nValores encontrados en 'Common Name':")
    print(df["Common Name"].value_counts(dropna=False))
    print("\nValores encontrados en 'Species Code':")
    print(df["Species Code"].value_counts(dropna=False))
    print()

    # Si quieres una sola predicción por ventana, conserva solo la de mayor confianza
    if SOLO_MEJOR_POR_SEGMENTO:
        df = (
            df.sort_values("Confidence", ascending=False)
              .drop_duplicates(subset=["Begin Path", "Begin Time (s)", "End Time (s)"], keep="first")
              .copy()
        )

    objetivo_norm = normalizar_codigo(CLASE_OBJETIVO)
    df["Species Code Normalizado"] = df["Species Code"].astype(str).apply(normalizar_codigo)

    # Filtrar por Species Code y confianza
    if objetivo_norm:
        df_filtrado = df[
            (df["Species Code Normalizado"] == objetivo_norm) &
            (df["Confidence"] >= MIN_CONFIDENCE)
        ].copy()
    else:
        df_filtrado = df[
            (df["Confidence"] >= MIN_CONFIDENCE)
        ].copy()

    if df_filtrado.empty:
        print("No se encontraron detecciones con esos filtros.")
        print(f"CLASE_OBJETIVO = {CLASE_OBJETIVO!r}")
        print(f"CLASE_OBJETIVO normalizado = {objetivo_norm!r}")
        print(f"MIN_CONFIDENCE = {MIN_CONFIDENCE}")
        return

    print(f"Detecciones seleccionadas: {len(df_filtrado)}")

    resumen = []

    for idx, row in df_filtrado.iterrows():
        try:
            t_ini = float(row["Begin Time (s)"])
            t_fin = float(row["End Time (s)"])
            common_name = str(row["Common Name"]).strip()
            species_code = str(row["Species Code"]).strip()
            conf = float(row["Confidence"])
            audio_path = str(row["Begin Path"]).strip()

            nombre_audio = limpiar_nombre(Path(audio_path).stem)
            nombre_especie = limpiar_nombre(species_code)

            nombre_base = (
                f"{nombre_audio}"
                f"__{nombre_especie}"
                f"__{t_ini:.2f}-{t_fin:.2f}s"
                f"__conf_{conf:.3f}"
            )
            nombre_base = limpiar_nombre(nombre_base)

            segmento, sr = cargar_audio_segmento(audio_path, t_ini, t_fin)

            ruta_png = carpeta_specs / f"{nombre_base}.png"
            titulo = (
                f"{species_code} ({common_name}) | "
                f"{Path(audio_path).name} | "
                f"{t_ini:.2f}-{t_fin:.2f}s | conf={conf:.3f}"
            )
            guardar_espectrograma(segmento, sr, str(ruta_png), titulo)

            ruta_wav = ""
            if GUARDAR_AUDIO_RECORTADO:
                ruta_wav = carpeta_wavs / f"{nombre_base}.wav"
                sf.write(str(ruta_wav), segmento, sr)

            resumen.append({
                "audio_original": audio_path,
                "common_name": common_name,
                "species_code": species_code,
                "confidence": conf,
                "inicio_s": t_ini,
                "fin_s": t_fin,
                "ruta_espectrograma": str(ruta_png),
                "ruta_segmento_audio": str(ruta_wav) if ruta_wav else ""
            })

            print(f"OK -> {ruta_png.name}")

        except Exception as e:
            print(f"ERROR en fila {idx}: {e}")

    if resumen:
        df_resumen = pd.DataFrame(resumen)
        ruta_csv = salida / "resumen_espectrogramas.csv"
        df_resumen.to_csv(ruta_csv, index=False, encoding="utf-8-sig")
        print(f"\nProceso terminado. Resumen guardado en:\n{ruta_csv}")
    else:
        print("No se generó ningún espectrograma.")


if __name__ == "__main__":
    main()