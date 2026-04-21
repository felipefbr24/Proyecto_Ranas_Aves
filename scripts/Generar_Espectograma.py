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
RESULTADO_BIRDNET = r"C:\Users\felipe\Desktop\resultado_birdnet.txt"
CARPETA_SALIDA = r"C:\Users\felipe\Desktop\salida_espectrogramas"

# Clase a exportar; por ejemplo: "rana", "otros_ruidos"
CLASE_OBJETIVO = "rana"

# Confianza mínima
MIN_CONFIDENCE = 0.50

# Guardar también el audio recortado del segmento
GUARDAR_AUDIO_RECORTADO = True

# Parámetros del espectrograma
NFFT = 1024
NOVERLAP = 768
CMAP = "magma"   # puedes cambiar a "viridis", "inferno", etc.


# =========================
# FUNCIONES AUXILIARES
# =========================
def limpiar_nombre(texto: str) -> str:
    """Limpia un texto para usarlo en nombres de archivo."""
    texto = str(texto).strip()
    texto = re.sub(r"[^\w\-\.]+", "_", texto)
    return texto[:150]


def leer_tabla_birdnet(ruta_txt: str) -> pd.DataFrame:
    """
    Lee el archivo plano/tabulado exportado por BirdNET.
    """
    df = pd.read_csv(ruta_txt, sep="\t", engine="python")
    df.columns = [c.strip() for c in df.columns]
    return df


def validar_columnas(df: pd.DataFrame):
    requeridas = ["Begin Time (s)", "End Time (s)", "Common Name", "Confidence", "Begin Path"]
    faltantes = [c for c in requeridas if c not in df.columns]
    if faltantes:
        raise ValueError(
            f"Faltan columnas requeridas en el archivo: {faltantes}\n"
            f"Columnas encontradas: {list(df.columns)}"
        )


def cargar_audio_segmento(audio_path: str, t_ini: float, t_fin: float):
    """
    Carga un segmento del audio entre t_ini y t_fin.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"No existe el archivo de audio: {audio_path}")

    audio, sr = sf.read(audio_path)

    # Si es estéreo o multicanal, convertir a mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    start_sample = max(0, int(t_ini * sr))
    end_sample = min(len(audio), int(t_fin * sr))

    if end_sample <= start_sample:
        raise ValueError(f"Segmento inválido: {t_ini} - {t_fin}")

    segmento = audio[start_sample:end_sample]
    return segmento, sr


def guardar_espectrograma(segmento: np.ndarray, sr: int, ruta_png: str, titulo: str):
    """
    Genera y guarda un espectrograma del segmento.
    """
    freqs, times, Sxx = signal.spectrogram(
        segmento,
        fs=sr,
        window="hann",
        nperseg=NFFT,
        noverlap=NOVERLAP,
        scaling="density",
        mode="magnitude"
    )

    # Evitar log(0)
    Sxx_db = 10 * np.log10(Sxx + 1e-12)

    plt.figure(figsize=(10, 4))
    plt.pcolormesh(times, freqs, Sxx_db, shading="gouraud", cmap=CMAP)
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

    # Filtrar clase y confianza
    df_filtrado = df[
        (df["Common Name"].astype(str).str.strip().str.lower() == CLASE_OBJETIVO.lower()) &
        (pd.to_numeric(df["Confidence"], errors="coerce") >= MIN_CONFIDENCE)
    ].copy()

    if df_filtrado.empty:
        print("No se encontraron detecciones con esos filtros.")
        return

    resumen = []

    for idx, row in df_filtrado.iterrows():
        try:
            t_ini = float(row["Begin Time (s)"])
            t_fin = float(row["End Time (s)"])
            clase = str(row["Common Name"]).strip()
            conf = float(row["Confidence"])
            audio_path = str(row["Begin Path"]).strip()

            nombre_audio = limpiar_nombre(Path(audio_path).stem)
            clase_segura = limpiar_nombre(clase)

            nombre_base = (
                f"{nombre_audio}"
                f"__{clase_segura}"
                f"__{t_ini:.2f}-{t_fin:.2f}s"
                f"__conf_{conf:.3f}"
            )
            nombre_base = limpiar_nombre(nombre_base)

            segmento, sr = cargar_audio_segmento(audio_path, t_ini, t_fin)

            ruta_png = carpeta_specs / f"{nombre_base}.png"
            titulo = f"{clase} | {Path(audio_path).name} | {t_ini:.2f}-{t_fin:.2f}s | conf={conf:.3f}"
            guardar_espectrograma(segmento, sr, str(ruta_png), titulo)

            ruta_wav = ""
            if GUARDAR_AUDIO_RECORTADO:
                ruta_wav = carpeta_wavs / f"{nombre_base}.wav"
                sf.write(str(ruta_wav), segmento, sr)

            resumen.append({
                "audio_original": audio_path,
                "clase": clase,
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