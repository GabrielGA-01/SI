import argparse
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import pandas as pd


ARQUIVOS_ANALISES = (
    "ruido_haar_hh.csv",
    "reamostragem_fft.csv",
    "bordas_halo.csv",
    "ruido_prnu.csv",
    "pontos_fuga.csv",
    "segmentos_linhas.csv",
)


def _sanitizar_numericos(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Converte valores infinitos em NaN nas colunas numéricas indicadas."""
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out

def _desvio_angular_180(angulos_graus: pd.Series) -> float:
    """Calcula dispersão angular em graus para orientação axial (período de 180°)."""
    limpo = pd.to_numeric(angulos_graus, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(limpo) <= 1:
        return 0.0

    # Duplica o ângulo para tratar direção axial com simetria de 180°
    rad_2x = np.deg2rad(2.0 * limpo.to_numpy(dtype=float))
    c_barra = float(np.mean(np.cos(rad_2x)))
    s_barra = float(np.mean(np.sin(rad_2x)))
    r_axial = float(np.clip(np.hypot(c_barra, s_barra), 1e-12, 1.0))

    # Converte resultante circular em desvio angular (em graus) no espaço original
    desvio_2x_deg = np.rad2deg(np.sqrt(-2.0 * np.log(r_axial)))
    return float(0.5 * desvio_2x_deg)

def _agregar_metrica_janela(
    df: pd.DataFrame,
    col_valor: str,
    prefixo: str,
    limiar_alto: float = 2.5,
) -> pd.DataFrame:
    """Agrega uma métrica de janela por imagem priorizando percentis altos e anomalias."""
    chaves = ["image_id", "label"]
    cols_metricas = [
        f"{prefixo}_mediana",
        f"{prefixo}_p90",
        f"{prefixo}_p95",
        f"{prefixo}_max",
        f"{prefixo}_std",
        f"{prefixo}_frac_alto",
    ]
    if df.empty or col_valor not in df.columns:
        return pd.DataFrame(columns=chaves + cols_metricas)

    base = df.copy()
    base[col_valor] = pd.to_numeric(base[col_valor], errors="coerce").replace([np.inf, -np.inf], np.nan)

    if "bloco_valido" in base.columns:
        validos = base[base["bloco_valido"] == True]  # noqa: E712
        filtrada = validos.copy() if not validos.empty else base.copy()
    else:
        filtrada = base.copy()

    def _stats(serie: pd.Series) -> pd.Series:
        limpo = serie.dropna()
        if limpo.empty:
            return pd.Series(
                [np.nan] * len(cols_metricas),
                index=cols_metricas,
                dtype="float64",
            )
        return pd.Series(
            [
                float(np.median(limpo)),
                float(np.percentile(limpo, 90)),
                float(np.percentile(limpo, 95)),
                float(np.max(limpo)),
                float(np.std(limpo, ddof=0)),
                float(np.mean(limpo > limiar_alto)),
            ],
            index=cols_metricas,
            dtype="float64",
        )

    agregado = filtrada.groupby(chaves)[col_valor].apply(_stats).unstack().reset_index()
    return agregado

def _agregar_contexto_janelas(df_ref: pd.DataFrame) -> pd.DataFrame:
    """Extrai proporção de blocos válidos e estatísticas de textura por imagem."""
    chaves = ["image_id", "label"]
    if df_ref.empty:
        return pd.DataFrame(columns=chaves + ["n_janelas", "frac_bloco_valido", "textura_var_mediana"])

    base = df_ref.copy()
    base["textura_var"] = pd.to_numeric(base.get("textura_var"), errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "bloco_valido" in base.columns:
        base["bloco_valido_num"] = base["bloco_valido"].astype(float)
    else:
        base["bloco_valido_num"] = 1.0

    agregado = base.groupby(chaves, as_index=False).agg(
        n_janelas=("win_r", "count") if "win_r" in base.columns else ("textura_var", "size"),
        frac_bloco_valido=("bloco_valido_num", "mean"),
        textura_var_mediana=("textura_var", "median"),
    )
    return agregado


def _agregar_segmentos(df_segs: pd.DataFrame) -> pd.DataFrame:
    """Agrega segmentos de reta por imagem."""
    chaves = ["image_id", "label"]
    cols_saida = chaves + [
        "n_segmentos",
        "comp_soma",
        "comp_media",
        "comp_p90",
        "ang_std",
    ]
    if df_segs.empty:
        return pd.DataFrame(columns=cols_saida)

    base = _sanitizar_numericos(df_segs, ["comprimento", "angulo_graus"])

    def _agg_img(grupo: pd.DataFrame) -> pd.Series:
        comps = grupo["comprimento"].dropna()
        angs = grupo["angulo_graus"].dropna()
        return pd.Series({
            "n_segmentos": int(len(grupo)),
            "comp_soma": float(comps.sum()) if not comps.empty else 0.0,
            "comp_media": float(comps.mean()) if not comps.empty else 0.0,
            "comp_p90": float(np.percentile(comps, 90)) if not comps.empty else 0.0,
            "ang_std": _desvio_angular_180(grupo["angulo_graus"]),
        })

    return base.groupby(chaves, as_index=False).apply(_agg_img).reset_index(drop=True)


def _preparar_pontos_fuga(df_vp: pd.DataFrame) -> pd.DataFrame:
    """Prepara features da tabela de pontos de fuga no nível de imagem."""
    chaves = ["image_id", "label"]
    cols_saida = chaves + [
        "n_linhas",
        "vp1_presente",
        "vp1_votos_comp",
        "vp2_presente",
        "vp2_votos_comp",
        "razao_votos_vp2_vp1",
        "razao_votos_vp1_linhas",
    ]
    if df_vp.empty:
        return pd.DataFrame(columns=cols_saida)

    out = _sanitizar_numericos(
        df_vp,
        ["n_linhas", "vp1_x", "vp1_y", "vp1_votos_comp", "vp2_x", "vp2_y", "vp2_votos_comp"],
    )
    out["vp1_presente"] = (out["vp1_x"].notna() & out["vp1_y"].notna()).astype(int)
    out["vp2_presente"] = (out["vp2_x"].notna() & out["vp2_y"].notna()).astype(int)
    out["vp1_votos_comp"] = out["vp1_votos_comp"].fillna(0.0)
    out["vp2_votos_comp"] = out["vp2_votos_comp"].fillna(0.0)
    out["n_linhas"] = out["n_linhas"].fillna(0.0)

    out["razao_votos_vp2_vp1"] = out["vp2_votos_comp"] / (out["vp1_votos_comp"] + 1e-6)
    out["razao_votos_vp1_linhas"] = out["vp1_votos_comp"] / (out["n_linhas"] + 1.0)

    return out[cols_saida].drop_duplicates(subset=chaves)


def rodar_pre_processamento(
    features_dir: Path | None = None,
    data_dir: Path | None = None,  # Mantido para compatibilidade de assinatura com run_all.py
    salvar_dataset: bool = True,
    exibir_linhas: int = 5,
    output_csv: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Agrega as análises do Columbia e salva-as junto ao dataset consolidado."""
    _ = data_dir
    inicio = time.perf_counter()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    feat_path = Path(features_dir) if features_dir is not None else project_root / "analysis_results" / "features"
    feat_path.mkdir(parents=True, exist_ok=True)
    if output_csv is not None:
        diretorio_saida = Path(output_csv).parent
    elif feat_path.name.casefold() == "columbia":
        diretorio_saida = feat_path
    else:
        diretorio_saida = feat_path / "columbia"
    diretorio_saida.mkdir(parents=True, exist_ok=True)

    diretorio_analises = feat_path

    def _ler_csv(nome: str) -> pd.DataFrame:
        caminho = diretorio_analises / nome
        if not caminho.is_file():
            print(f"[Pré-processamento] Aviso: arquivo não encontrado -> {caminho}", flush=True)
            return pd.DataFrame()
        df = pd.read_csv(caminho)
        for col in ("image_id", "label"):
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()
        return df

    df_ruido = _ler_csv("ruido_haar_hh.csv")
    df_ream = _ler_csv("reamostragem_fft.csv")
    df_bordas = _ler_csv("bordas_halo.csv")
    df_prnu = _ler_csv("ruido_prnu.csv")
    df_vp = _ler_csv("pontos_fuga.csv")
    df_segs = _ler_csv("segmentos_linhas.csv")

    blocos_agregados = [
        _agregar_contexto_janelas(df_ruido),
        _agregar_metrica_janela(df_ruido, "ruido_mad", "ruido_mad"),
        _agregar_metrica_janela(df_ruido, "z_ruido", "z_ruido"),
        _agregar_metrica_janela(df_ream, "pico_reamostragem", "pico_ream"),
        _agregar_metrica_janela(df_ream, "z_reamostragem", "z_ream"),
        _agregar_metrica_janela(df_bordas, "borda_halo", "borda_halo"),
        _agregar_metrica_janela(df_bordas, "z_borda", "z_borda"),
        _agregar_metrica_janela(df_prnu, "prnu_rms", "prnu_rms"),
        _agregar_metrica_janela(df_prnu, "z_prnu_rms", "z_prnu_rms"),
        _agregar_metrica_janela(df_prnu, "z_prnu_corr_anomalia", "z_prnu_corr_anom"),
    ]

    # Disponibilidade de referência PRNU por imagem
    if not df_prnu.empty and "prnu_corr" in df_prnu.columns:
        prnu_tmp = df_prnu.copy()
        prnu_tmp["prnu_corr_num"] = pd.to_numeric(prnu_tmp["prnu_corr"], errors="coerce")
        prnu_tmp["tem_ref_prnu"] = prnu_tmp["prnu_corr_num"].notna().astype(float)
        blocos_agregados.append(
            prnu_tmp.groupby(["image_id", "label"], as_index=False)["tem_ref_prnu"].mean()
        )

    dataset = None
    for parte in blocos_agregados:
        if parte.empty or not {"image_id", "label"}.issubset(parte.columns):
            continue
        dataset = parte if dataset is None else pd.merge(dataset, parte, on=["image_id", "label"], how="outer")

    segs_agg = _agregar_segmentos(df_segs)
    dataset = segs_agg if dataset is None else pd.merge(
        dataset, segs_agg, on=["image_id", "label"], how="outer"
    )

    vp_prep = _preparar_pontos_fuga(df_vp)
    dataset = vp_prep if dataset is None else pd.merge(
        dataset, vp_prep, on=["image_id", "label"], how="outer"
    )
    if dataset is None:
        dataset = pd.DataFrame(columns=["image_id", "label", "alvo_splicing"])
    else:
        dataset = dataset.drop_duplicates(subset=["image_id", "label"]).reset_index(drop=True)
        # Preenche contagens geométricas ausentes para imagens sem retas/VP
        for col_zero in [
            "n_segmentos",
            "comp_soma",
            "comp_media",
            "comp_p90",
            "ang_std",
            "n_linhas",
            "vp1_presente",
            "vp1_votos_comp",
            "vp2_presente",
            "vp2_votos_comp",
            "razao_votos_vp2_vp1",
            "razao_votos_vp1_linhas",
        ]:
            if col_zero in dataset.columns:
                dataset[col_zero] = dataset[col_zero].fillna(0.0)

        # Mapeia rótulo binário padrão do dataset Columbia (4cam_splc -> 1, 4cam_auth -> 0)
        mapa_alvo = {"4cam_splc": 1, "4cam_auth": 0}
        dataset["alvo_splicing"] = dataset["label"].map(mapa_alvo)
        dataset = dataset.sort_values(["label", "image_id"]).reset_index(drop=True)

    for nome in ARQUIVOS_ANALISES:
        origem = diretorio_analises / nome
        destino = diretorio_saida / nome
        if origem.is_file() and origem.resolve() != destino.resolve():
            shutil.copy2(origem, destino)

    saida_csv = Path(output_csv) if output_csv is not None else diretorio_saida / "dataset_features.csv"
    if salvar_dataset:
        saida_csv.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(saida_csv, index=False)

    duracao = time.perf_counter() - inicio
    print(
        f"\n[Pré-processamento] Concluído em {duracao:.2f}s | "
        f"Imagens: {len(dataset)} | Colunas: {len(dataset.columns)}"
    )

    print(f"\n--- Primeiras {exibir_linhas} linhas do dataset ---")
    print(dataset.head(exibir_linhas).to_string(index=False))

    if salvar_dataset:
        print(f"[Pré-processamento] Dataset salvo em: {saida_csv}")
    return dataset, saida_csv


def rodar_pre_processamento_casia(
    df_imagens: pd.DataFrame,
    features_dir: Path | None = None,
) -> pd.DataFrame:
    """Extrai as análises CASIA e salva os seis CSVs e o dataset na pasta do CASIA."""
    colunas_obrigatorias = {"image_id", "caminho_imagem", "label", "alvo_splicing"}
    ausentes = sorted(colunas_obrigatorias - set(df_imagens.columns))
    if ausentes:
        raise ValueError(f"Manifesto CASIA sem colunas obrigatórias: {', '.join(ausentes)}")
    if df_imagens.empty:
        raise ValueError("O manifesto CASIA não contém imagens.")
    if df_imagens.duplicated(subset=["image_id", "label"]).any():
        raise ValueError("O manifesto CASIA contém image_id duplicado dentro de um rótulo.")

    labels_para_fontes = {"Au": "4cam_auth", "Sp": "4cam_splc"}
    if not set(df_imagens["label"]).issubset(labels_para_fontes):
        raise ValueError("Os rótulos do manifesto CASIA devem ser 'Au' ou 'Sp'.")

    project_root = Path(__file__).resolve().parent.parent
    features_path = (
        Path(features_dir)
        if features_dir is not None
        else project_root / "analysis_results" / "features" / "casia_v1"
    )
    features_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="casia_v1_processing_") as tmp:
        temp_root = Path(tmp)
        data_path = temp_root / "data"
        maps_path = temp_root / "maps"

        for label_casia, label_analise in labels_para_fontes.items():
            pasta_destino = data_path / label_analise
            pasta_destino.mkdir(parents=True, exist_ok=True)
            linhas = df_imagens[df_imagens["label"] == label_casia]
            for caminho in linhas["caminho_imagem"]:
                origem = Path(caminho)
                if not origem.is_file():
                    raise FileNotFoundError(f"Imagem CASIA não encontrada: {origem}")
                destino = pasta_destino / origem.name
                if destino.exists() or destino.is_symlink():
                    raise ValueError(
                        f"Há nomes de arquivo CASIA duplicados no rótulo {label_casia}: {origem.name}"
                    )
                destino.symlink_to(origem.resolve())

        if __package__:
            from .frequency import rodar_analise_frequencia
            from .geometry import rodar_analise_geometria
            from .mix import rodar_analise_mista
        else:
            from frequency import rodar_analise_frequencia
            from geometry import rodar_analise_geometria
            from mix import rodar_analise_mista

        rodar_analise_frequencia(
            data_dir=data_path,
            maps_dir=maps_path / "frequency",
            features_dir=features_path,
            salvar_mapas=False,
        )
        rodar_analise_geometria(
            data_dir=data_path,
            maps_dir=maps_path / "geometry",
            features_dir=features_path,
            salvar_mapas=False,
        )
        rodar_analise_mista(
            data_dir=data_path,
            maps_dir=maps_path / "mixed",
            features_dir=features_path,
            salvar_mapas=False,
        )

        dataset, _ = rodar_pre_processamento(
            features_dir=features_path,
            output_csv=features_path / "dataset_features.csv",
            salvar_dataset=False,
            exibir_linhas=0,
        )

        fontes_para_labels = {fonte: label for label, fonte in labels_para_fontes.items()}
        esperados = set(zip(
            df_imagens["image_id"].astype(str),
            df_imagens["label"].map(labels_para_fontes),
        ))
        encontrados = set(zip(
            dataset["image_id"].astype(str),
            dataset["label"].astype(str),
        ))
        faltantes = esperados - encontrados
        extras = encontrados - esperados
        if faltantes or extras:
            raise ValueError(
                "A extração CASIA não cobriu exatamente o manifesto: "
                f"{len(faltantes)} imagens ausentes, {len(extras)} imagens inesperadas."
            )

        dataset["label"] = dataset["label"].map(fontes_para_labels)
        dataset["alvo_splicing"] = dataset["label"].map({"Au": 0, "Sp": 1})
        if dataset["alvo_splicing"].isna().any():
            raise ValueError("A extração CASIA produziu rótulos sem classe binária.")

        caminho_dataset = features_path / "dataset_features.csv"
        dataset.to_csv(caminho_dataset, index=False)
        print(f"[Pré-processamento | CASIA V1] Dataset salvo em: {caminho_dataset}")

        return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pré-processa CSVs forenses e gera dataset por imagem.")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=None,
        help="Diretório de origem dos CSVs; a saída Columbia fica em features/columbia.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Diretório base do dataset (opcional).")
    parser.add_argument("--linhas", type=int, default=10, help="Quantidade de linhas a exibir no final.")
    parser.add_argument("--no-save", action="store_true", help="Não salva o CSV consolidado.")
    args = parser.parse_args()

    rodar_pre_processamento(
        features_dir=args.features_dir,
        data_dir=args.data_dir,
        salvar_dataset=not args.no_save,
        exibir_linhas=args.linhas,
    )