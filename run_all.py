import shutil
import time
from pathlib import Path

from codes.frequency import rodar_analise_frequencia
from codes.geometry import rodar_analise_geometria
from codes.mix import rodar_analise_mista


def perguntar_refazer_imagens() -> bool:
    while True:
        resposta = input("Deseja refazer as imagens geradas? [s/N]: ").strip().casefold()
        if resposta in {"s", "sim"}:
            return True
        if resposta in {"", "n", "nao", "não"}:
            return False
        print("Resposta inválida. Digite 's' para sim ou 'n' para não.")


def main() -> None:
    refazer_imagens = perguntar_refazer_imagens()
    project_root = Path(__file__).resolve().parent
    analyses = [
        ("Frequência", rodar_analise_frequencia, "frequency"),
        ("Geometria", rodar_analise_geometria, "geometry"),
        ("Mista", rodar_analise_mista, "mixed"),
    ]
    output_dir = project_root / "analysis_results"
    maps_dir = output_dir / "maps"
    data_dir = project_root / "data" / "columbia"
    features_dir = output_dir / "features"

    if output_dir.is_symlink():
        raise RuntimeError(f"A pasta de resultados não pode ser um link simbólico: {output_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"O caminho dos resultados não é uma pasta: {output_dir}")
    if maps_dir.is_symlink():
        raise RuntimeError(f"A pasta de mapas não pode ser um link simbólico: {maps_dir}")
    if maps_dir.exists() and not maps_dir.is_dir():
        raise NotADirectoryError(f"O caminho dos mapas não é uma pasta: {maps_dir}")

    if refazer_imagens and maps_dir.exists():
        print(f"Removendo mapas anteriores: {maps_dir}", flush=True)
        shutil.rmtree(maps_dir)
    elif not refazer_imagens:
        print("Mapas existentes serão preservados; a geração de mapas será desativada.")

    tempo_inicio_processamento = time.perf_counter()
    for title, analyze, maps_subdir in analyses:
        print(f"\n[{title}] Iniciando análise.", flush=True)
        analyze(
            data_dir=data_dir,
            maps_dir=maps_dir / maps_subdir,
            features_dir=features_dir,
            salvar_mapas=refazer_imagens,
        )

    print(f"\nResultados salvos em: {output_dir}")
    tempo_total = time.perf_counter() - tempo_inicio_processamento
    horas, resto = divmod(tempo_total, 3600)
    minutos, segundos = divmod(resto, 60)
    print(
        f"Tempo total de processamento: "
        f"{int(horas):02d}:{int(minutos):02d}:{segundos:05.2f} (hh:mm:ss)"
    )


if __name__ == "__main__":
    main()
