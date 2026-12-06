"""Pré-processamento: agrega as análises forenses por janela em features por imagem."""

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

CHAVES = ["image_id", "label"]

# Limiar absoluto da fração "alta" para métricas já padronizadas (z-scores).
LIMIAR_ALTO_Z = 2.5
# Limiar relativo (por imagem): mediana + K * 1.4826 * MAD. Independe da escala da métrica.
K_MAD_RELATIVO = 2.5
MAD_PARA_SIGMA = 1.4826

COLUNAS_GEOMETRICAS = [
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
]

MAPA_ALVO_COLUMBIA = {"4cam_splc": 1, "4cam_auth": 0}


def _sanitizar_numericos(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Converte valores infinitos em NaN nas colunas numéricas indicadas."""
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out


def _como_bool(serie: pd.Series) -> pd.Series:
    """Converte uma coluna (bool, 0/1 ou texto True/False) em booleano; vazio/desconhecido vira False."""
    if serie.dtype == bool:
        return serie
    mapa = {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False}
    return serie.astype(str).str.strip().str.lower().map(mapa).fillna(False).astype(bool)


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
    limiar_alto: float = LIMIAR_ALTO_Z,
    relativo: bool = False,
) -> pd.DataFrame:
    """Agrega uma métrica de janela por imagem priorizando percentis altos e anomalias.

    `frac_alto` é a fração de janelas acima de `limiar_alto` (absoluto). Com `relativo=True`,
    o limiar passa a ser, para cada imagem, mediana + K*1.4826*MAD das próprias janelas, o que
    remove a dependência da escala da métrica (útil para métricas brutas entre datasets).
    """
    cols_metricas = [
        f"{prefixo}_mediana",
        f"{prefixo}_p90",
        f"{prefixo}_p95",
        f"{prefixo}_max",
        f"{prefixo}_std",
        f"{prefixo}_frac_alto",
    ]
    if df.empty or col_valor not in df.columns or not set(CHAVES).issubset(df.columns):
        return pd.DataFrame(columns=CHAVES + cols_metricas)

    base = df.reset_index(drop=True).copy()
    base[col_valor] = pd.to_numeric(base[col_valor], errors="coerce").replace([np.inf, -np.inf], np.nan)

    if "bloco_valido" in base.columns:
        validos = base[_como_bool(base["bloco_valido"])]
        filtrada = validos if not validos.empty else base
    else:
        filtrada = base

    serie = filtrada[col_valor]
    chaves_s = [filtrada[c] for c in CHAVES]
    g = serie.groupby(chaves_s)

    out = pd.DataFrame({
        cols_metricas[0]: g.median(),
        cols_metricas[1]: g.quantile(0.90),
        cols_metricas[2]: g.quantile(0.95),
        cols_metricas[3]: g.max(),
        cols_metricas[4]: g.std(ddof=0),
    })

    if relativo:
        mediana = g.transform("median")
        mad = (serie - mediana).abs().groupby(chaves_s).transform("median")
        limiar = mediana + K_MAD_RELATIVO * MAD_PARA_SIGMA * mad
    else:
        limiar = limiar_alto
    alto = (serie > limiar).astype(float).where(serie.notna())
    out[cols_metricas[5]] = alto.groupby(chaves_s).mean()

    return out.reset_index()[CHAVES + cols_metricas]


def _agregar_contexto_janelas(df_ref: pd.DataFrame) -> pd.DataFrame:
    """Extrai proporção de blocos válidos e estatísticas de textura por imagem."""
    cols_saida = CHAVES + ["n_janelas", "frac_bloco_valido", "textura_var_mediana"]
    if df_ref.empty or not set(CHAVES).issubset(df_ref.columns):
        return pd.DataFrame(columns=cols_saida)

    base = df_ref.reset_index(drop=True).copy()
    if "textura_var" in base.columns:
        base["textura_var"] = pd.to_numeric(base["textura_var"], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    else:
        base["textura_var"] = np.nan
    if "bloco_valido" in base.columns:
        base["bloco_valido_num"] = _como_bool(base["bloco_valido"]).astype(float)
    else:
        base["bloco_valido_num"] = 1.0

    agregado = base.groupby(CHAVES).agg(
        n_janelas=("bloco_valido_num", "size"),
        frac_bloco_valido=("bloco_valido_num", "mean"),
        textura_var_mediana=("textura_var", "median"),
    )
    return agregado.reset_index()[cols_saida]


def _agregar_segmentos(df_segs: pd.DataFrame) -> pd.DataFrame:
    """Agrega segmentos de reta por imagem (vetorizado)."""
    cols_saida = CHAVES + ["n_segmentos", "comp_soma", "comp_media", "comp_p90", "ang_std"]
    if df_segs.empty or not set(CHAVES).issubset(df_segs.columns):
        return pd.DataFrame(columns=cols_saida)

    base = df_segs.reset_index(drop=True).copy()
    for col in ("comprimento", "angulo_graus"):
        if col not in base.columns:
            base[col] = np.nan
    base = _sanitizar_numericos(base, ["comprimento", "angulo_graus"])

    g = base.groupby(CHAVES)
    out = pd.DataFrame({
        "n_segmentos": g.size(),
        "comp_soma": g["comprimento"].sum(),
        "comp_media": g["comprimento"].mean(),
        "comp_p90": g["comprimento"].quantile(0.90),
        "ang_std": g["angulo_graus"].apply(_desvio_angular_180),
    })
    out[["comp_media", "comp_p90"]] = out[["comp_media", "comp_p90"]].fillna(0.0)
    out["n_segmentos"] = out["n_segmentos"].astype(int)
    return out.reset_index()[cols_saida]


def _preparar_pontos_fuga(df_vp: pd.DataFrame) -> pd.DataFrame:
    """Prepara features da tabela de pontos de fuga no nível de imagem."""
    cols_saida = CHAVES + [
        "n_linhas",
        "vp1_presente",
        "vp1_votos_comp",
        "vp2_presente",
        "vp2_votos_comp",
        "razao_votos_vp2_vp1",
        "razao_votos_vp1_linhas",
    ]
    if df_vp.empty or not set(CHAVES).issubset(df_vp.columns):
        return pd.DataFrame(columns=cols_saida)

    colunas_num = ["n_linhas", "vp1_x", "vp1_y", "vp1_votos_comp", "vp2_x", "vp2_y", "vp2_votos_comp"]
    out = df_vp.reset_index(drop=True).copy()
    for col in colunas_num:
        if col not in out.columns:
            out[col] = np.nan
    out = _sanitizar_numericos(out, colunas_num)

    if out.duplicated(subset=CHAVES).any():
        n_dup = int(out.duplicated(subset=CHAVES).sum())
        print(f"[Pré-processamento] Aviso: {n_dup} linhas duplicadas em pontos_fuga.csv; mantida a primeira.")
        out = out.drop_duplicates(subset=CHAVES)

    out["vp1_presente"] = (out["vp1_x"].notna() & out["vp1_y"].notna()).astype(int)
    out["vp2_presente"] = (out["vp2_x"].notna() & out["vp2_y"].notna()).astype(int)
    out["vp1_votos_comp"] = out["vp1_votos_comp"].fillna(0.0)
    out["vp2_votos_comp"] = out["vp2_votos_comp"].fillna(0.0)
    out["n_linhas"] = out["n_linhas"].fillna(0.0)

    # Razão definida só quando há votos no VP1; caso contrário 0 (evita divisão por ~0 explodindo a razão).
    vp1_valido = out["vp1_votos_comp"].where(out["vp1_votos_comp"] > 0)
    out["razao_votos_vp2_vp1"] = (out["vp2_votos_comp"] / vp1_valido).fillna(0.0)
    out["razao_votos_vp1_linhas"] = out["vp1_votos_comp"] / (out["n_linhas"] + 1.0)

    return out[cols_saida]


def _mesclar(esquerda: pd.DataFrame, direita: pd.DataFrame) -> pd.DataFrame:
    """Merge externo 1:1 por imagem; falha em vez de duplicar linhas silenciosamente."""
    return pd.merge(esquerda, direita, on=CHAVES, how="outer", validate="one_to_one")


def _relatorio_qualidade(dataset: pd.DataFrame, chaves_blocos: dict[str, set]) -> None:
    """Imprime apenas problemas: cobertura por fonte, colunas quase vazias e colunas constantes."""
    total = len(dataset)
    contagem = dataset["label"].value_counts().to_dict()
    print(f"[Pré-processamento] Imagens por rótulo: {contagem}")

    todos = set(zip(dataset["image_id"], dataset["label"]))
    for nome, chaves in chaves_blocos.items():
        faltam = len(todos - chaves)
        if faltam:
            print(f"[Pré-processamento] Aviso: {faltam}/{total} imagens sem dados em '{nome}' (ficam NaN/0).")

    num = dataset.drop(columns=CHAVES + ["alvo_splicing"], errors="ignore").select_dtypes("number")
    muito_nan = [c for c in num.columns if num[c].isna().mean() > 0.5]
    constantes = [c for c in num.columns if num[c].nunique(dropna=True) <= 1]
    if muito_nan:
        print(f"[Pré-processamento] Aviso: colunas com >50% de NaN: {muito_nan}")
    if constantes:
        print(f"[Pré-processamento] Aviso: colunas constantes (sem informação): {constantes}")


def rodar_pre_processamento(
    features_dir: Path | None = None,
    data_dir: Path | None = None,  # Mantido para compatibilidade de assinatura com run_all.py
    salvar_dataset: bool = True,
    exibir_linhas: int = 5,
    output_csv: Path | None = None,
    estrito: bool = False,
    frac_alto_relativo_bruto: bool = False,
) -> tuple[pd.DataFrame, Path]:
    """Agrega as análises do Columbia e salva-as junto ao dataset consolidado.

    estrito: falha se algum dos CSVs de análise estiver ausente (em vez de apenas avisar).
    frac_alto_relativo_bruto: usa limiar relativo por imagem em `frac_alto` das métricas brutas
        (ruído MAD, pico de reamostragem, halo de borda, PRNU RMS), que hoje usam o limiar fixo 2.5
        pensado para z-scores.
    """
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
    ausentes: list[str] = []

    def _ler_csv(nome: str) -> pd.DataFrame:
        caminho = diretorio_analises / nome
        if not caminho.is_file():
            ausentes.append(nome)
            print(f"[Pré-processamento] Aviso: arquivo não encontrado -> {caminho}", flush=True)
            return pd.DataFrame()
        df = pd.read_csv(caminho)
        faltando = [c for c in CHAVES if c not in df.columns]
        if faltando:
            print(f"[Pré-processamento] Aviso: {nome} sem colunas {faltando}; arquivo ignorado.", flush=True)
            return pd.DataFrame()
        for col in CHAVES:
            df[col] = df[col].astype(str).str.strip()
        return df

    df_ruido = _ler_csv("ruido_haar_hh.csv")
    df_ream = _ler_csv("reamostragem_fft.csv")
    df_bordas = _ler_csv("bordas_halo.csv")
    df_prnu = _ler_csv("ruido_prnu.csv")
    df_vp = _ler_csv("pontos_fuga.csv")
    df_segs = _ler_csv("segmentos_linhas.csv")

    if estrito and ausentes:
        raise FileNotFoundError(f"Arquivos de análise ausentes em {diretorio_analises}: {ausentes}")

    rel = frac_alto_relativo_bruto
    blocos_agregados: list[tuple[str, pd.DataFrame]] = [
        ("ruido_haar_hh (contexto)", _agregar_contexto_janelas(df_ruido)),
        ("ruido_haar_hh (ruido_mad)", _agregar_metrica_janela(df_ruido, "ruido_mad", "ruido_mad", relativo=rel)),
        ("ruido_haar_hh (z_ruido)", _agregar_metrica_janela(df_ruido, "z_ruido", "z_ruido")),
        ("reamostragem_fft (pico)", _agregar_metrica_janela(df_ream, "pico_reamostragem", "pico_ream", relativo=rel)),
        ("reamostragem_fft (z)", _agregar_metrica_janela(df_ream, "z_reamostragem", "z_ream")),
        ("bordas_halo (halo)", _agregar_metrica_janela(df_bordas, "borda_halo", "borda_halo", relativo=rel)),
        ("bordas_halo (z)", _agregar_metrica_janela(df_bordas, "z_borda", "z_borda")),
        ("ruido_prnu (rms)", _agregar_metrica_janela(df_prnu, "prnu_rms", "prnu_rms", relativo=rel)),
        ("ruido_prnu (z_rms)", _agregar_metrica_janela(df_prnu, "z_prnu_rms", "z_prnu_rms")),
        ("ruido_prnu (z_corr)", _agregar_metrica_janela(df_prnu, "z_prnu_corr_anomalia", "z_prnu_corr_anom")),
    ]

    # Disponibilidade de referência PRNU por imagem
    if not df_prnu.empty and "prnu_corr" in df_prnu.columns:
        prnu_tmp = df_prnu.copy()
        prnu_tmp["prnu_corr_num"] = pd.to_numeric(prnu_tmp["prnu_corr"], errors="coerce")
        prnu_tmp["tem_ref_prnu"] = prnu_tmp["prnu_corr_num"].notna().astype(float)
        blocos_agregados.append((
            "ruido_prnu (tem_ref)",
            prnu_tmp.groupby(CHAVES, as_index=False)["tem_ref_prnu"].mean(),
        ))

    segs_agg = _agregar_segmentos(df_segs)
    vp_prep = _preparar_pontos_fuga(df_vp)

    chaves_blocos: dict[str, set] = {}
    dataset: pd.DataFrame | None = None
    for nome, parte in blocos_agregados:
        if parte.empty or not set(CHAVES).issubset(parte.columns):
            continue
        chaves_blocos[nome] = set(zip(parte["image_id"], parte["label"]))
        dataset = parte if dataset is None else _mesclar(dataset, parte)

    # Blocos geométricos entram sempre (mesmo vazios) para garantir as colunas esperadas.
    for nome, parte in (("segmentos_linhas", segs_agg), ("pontos_fuga", vp_prep)):
        chaves_blocos[nome] = set(zip(parte["image_id"], parte["label"]))
        dataset = parte if dataset is None else _mesclar(dataset, parte)

    if dataset is None or dataset.empty:
        raise ValueError(f"Nenhuma imagem encontrada nos CSVs de análise em {diretorio_analises}.")

    dataset = dataset.reset_index(drop=True)
    # Imagens sem retas/VP: contagens geométricas ausentes viram 0
    for col_zero in COLUNAS_GEOMETRICAS:
        if col_zero in dataset.columns:
            dataset[col_zero] = dataset[col_zero].fillna(0.0)

    # Mapeia rótulo binário padrão do dataset Columbia (4cam_splc -> 1, 4cam_auth -> 0)
    dataset["alvo_splicing"] = dataset["label"].map(MAPA_ALVO_COLUMBIA)
    if dataset["alvo_splicing"].isna().any():
        desconhecidos = sorted(dataset.loc[dataset["alvo_splicing"].isna(), "label"].unique())
        raise ValueError(f"Rótulos desconhecidos no pré-processamento: {desconhecidos}")
    dataset["alvo_splicing"] = dataset["alvo_splicing"].astype(int)
    dataset = dataset.sort_values(["label", "image_id"]).reset_index(drop=True)

    _relatorio_qualidade(dataset, chaves_blocos)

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

    if exibir_linhas > 0:
        print(f"\n--- Primeiras {exibir_linhas} linhas do dataset ---")
        print(dataset.head(exibir_linhas).to_string(index=False))

    if salvar_dataset:
        print(f"[Pré-processamento] Dataset salvo em: {saida_csv}")
    return dataset, saida_csv


def rodar_pre_processamento_columbia(
    data_dir: Path,
    features_dir: Path,
) -> pd.DataFrame:
    """Gera as três análises Columbia e agrega os CSVs em features por imagem."""
    data_path = Path(data_dir)
    features_path = Path(features_dir)
    features_path.mkdir(parents=True, exist_ok=True)

    if __package__:
        from .frequency import rodar_analise_frequencia
        from .geometry import rodar_analise_geometria
        from .mix import rodar_analise_mista
    else:
        from frequency import rodar_analise_frequencia
        from geometry import rodar_analise_geometria
        from mix import rodar_analise_mista

    with tempfile.TemporaryDirectory(prefix="columbia_processing_") as tmp:
        maps_path = Path(tmp)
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
        salvar_dataset=True,
        exibir_linhas=0,
    )
    return dataset


def _vincular_ou_copiar(origem: Path, destino: Path) -> None:
    """Cria link simbólico; onde não for permitido (ex.: Windows sem privilégio), copia o arquivo."""
    try:
        destino.symlink_to(origem.resolve())
    except (OSError, NotImplementedError):
        shutil.copy2(origem, destino)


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
                _vincular_ou_copiar(origem, destino)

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
                f"{len(faltantes)} imagens ausentes (ex.: {sorted(faltantes)[:5]}), "
                f"{len(extras)} imagens inesperadas (ex.: {sorted(extras)[:5]})."
            )

        dataset["label"] = dataset["label"].map(fontes_para_labels)
        dataset["alvo_splicing"] = dataset["label"].map({"Au": 0, "Sp": 1})
        if dataset["alvo_splicing"].isna().any():
            raise ValueError("A extração CASIA produziu rótulos sem classe binária.")
        dataset["alvo_splicing"] = dataset["alvo_splicing"].astype(int)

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
    parser.add_argument("--estrito", action="store_true", help="Falha se algum CSV de análise estiver ausente.")
    parser.add_argument(
        "--frac-alto-relativo",
        action="store_true",
        help="Usa limiar relativo por imagem no frac_alto das métricas brutas (independe da escala).",
    )
    args = parser.parse_args()

    rodar_pre_processamento(
        features_dir=args.features_dir,
        data_dir=args.data_dir,
        salvar_dataset=not args.no_save,
        exibir_linhas=args.linhas,
        estrito=args.estrito,
        frac_alto_relativo_bruto=args.frac_alto_relativo,
    )