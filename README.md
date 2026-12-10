# SI — Detecção de *splicing* em imagens

Projeto final da disciplina de Segurança da Informação. O projeto extrai
características forenses de imagens e compara modelos `Random Forest` para
detectar *splicing* nos conjuntos Columbia e CASIA V1.

Repositório: [github.com/GabrielGA-01/SI](https://github.com/GabrielGA-01/SI).

As características são organizadas em três análises:

- **Frequência:** ruído local e periodicidade de reamostragem.
- **Geométrica:** segmentos de reta e pontos de fuga.
- **Bordas e sensores (`misto` no código):** halo nas bordas e consistência do
  padrão de ruído do sensor (PRNU).

O nome `misto` é usado no código e em alguns arquivos gerados. “Bordas e
sensores” foi adotado posteriormente como nome descritivo no artigo; é a mesma
análise, não uma alteração do método.

## Conjuntos de dados

Os dados não são distribuídos pelo repositório. Baixe-os das fontes e extraia
os arquivos mantendo os nomes e a estrutura abaixo:

| Conjunto | Fonte | Conteúdo esperado |
|---|---|---|
| Columbia | [Columbia Image Splicing Detection Evaluation Dataset](https://www.ee.columbia.edu/ln/dvmm/downloads/AuthSplicedDataSet/AuthSplicedDataSet.htm) | 183 imagens autênticas e 180 com *splicing*, em TIFF |
| CASIA V1 | [CASIA Image Tampering Detection Dataset](https://www.kaggle.com/datasets/sophatvathana/casia-dataset) | Pastas `Au/` e `Sp/`, com imagens JPEG |

Estrutura esperada dentro de `data/` (data fica na raiz do repositório):

```text
data/
├── columbia/
│   ├── 4cam_auth/
│   │   ├── *.tif
│   │   └── edgemask/
│   ├── 4cam_splc/
│   │   ├── *.tif
│   │   └── edgemask/
│   └── README.txt
└── Casia_V1/
    ├── Au/
    │   └── Au_{categoria}_{número}.jpg
    └── Sp/
        └── Sp_*.jpg
```

No CASIA, os nomes autênticos usam categorias como `ani`, `arc`, `art`, `cha`,
`nat`, `pla`, `sec` e `txt`; os nomes adulterados podem conter identificadores
das imagens de origem. Mantenha os nomes originais: eles são usados para
organizar as imagens por fonte. As imagens são JPEG; algumas extensões aparecem
como `.JPG` em maiúsculas. O código espera os nomes de diretório exatamente como
mostrados, inclusive maiúsculas e minúsculas. A pasta `data/` é ignorada pelo
Git; os conjuntos precisam ser obtidos separadamente.

## Estrutura do projeto

```text
SI/
├── codes/
│   ├── frequency.py              # análise de frequência
│   ├── geometry.py               # análise geométrica
│   ├── mix.py                    # análise "misto" (bordas e sensores no artigo)
│   ├── pre_processing.py         # consolidação das características
│   ├── experimento_cruzado.py    # treinamento e avaliação
│   ├── analisar_cenarios.py      # comparação estatística e figuras
│   ├── hyperparams/              # hiperparâmetros reutilizáveis
│   └── test_*.py                 # testes automatizados
├── data/                         # conjuntos locais, não versionados
├── analysis_results/
│   ├── features/                 # CSVs de características
│   └── cross_dataset/            # modelos, predições e resultados
├── article/
│   ├── default/                  # artigo
├── requirements.txt
└── latex-requirements.txt
```

## Instalação

Execute os comandos a partir da raiz do repositório. Recomenda-se Python 3.10
ou superior.

```bash
python3 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Executar as análises e os experimentos

Com os dois conjuntos na estrutura acima, execute:

```bash
python codes/experimento_cruzado.py
```

Por padrão, o script roda os protocolos `cruzado`, `holdout` 70/30 e `conjunto`,
avaliando os sete cenários de combinação das análises. A primeira execução pode
demorar, pois envolve extração de características e busca de hiperparâmetros.
Os hiperparâmetros encontrados são salvos em `codes/hyperparams/` e podem ser
reutilizados nas próximas execuções.

O experimento reutiliza `dataset_features.csv` quando ele já existe. Se o CSV de
um conjunto estiver ausente, o script executa as três análises e consolida as
características automaticamente.

### Comparar os cenários

Depois do experimento, gere as comparações estatísticas, gráficos e arquivos
auxiliares para o artigo:

```bash
python codes/analisar_cenarios.py
```

O analisador usa as predições do experimento para comparar os cenários sobre as
mesmas imagens. O gráfico e os relatórios são salvos em
`analysis_results/cross_dataset/comparacao_cenarios/`; os mapas de exemplo ficam
em `analysis_results/cross_dataset/imagens/`. A execução também atualiza
`article/default/top_5_features_por_modelo.tex`, importado automaticamente pelo
artigo — não edite esse arquivo gerado manualmente.

## Resultados gerados

- `analysis_results/features/{columbia,casia_v1}/`: CSVs de cada análise e
  `dataset_features.csv`, consolidado por imagem.
- `analysis_results/cross_dataset/resumo_*.csv`: métricas dos protocolos.
- `analysis_results/cross_dataset/predicoes/`: predições por imagem de teste.
- `analysis_results/cross_dataset/modelos/`: modelos treinados em `.joblib`.
- `analysis_results/cross_dataset/comparacao_cenarios/`: tabelas, gráficos e
  relatórios comparativos.
- `analysis_results/cross_dataset/imagens/`: mapas das imagens de exemplo.

## Compilar o artigo

No Ubuntu, instale `latexmk`, `apt-file` e os pacotes TeX Live correspondentes
às dependências listadas em `latex-requirements.txt`:

```bash
sudo apt update
sudo apt install -y latexmk apt-file
sudo apt-file update

grep -oE '[[:alnum:]_.-]+\.(sty|cls)' latex-requirements.txt \
  | sort -u \
  | while IFS= read -r f; do
      apt-file search --package-only "/$f"
    done \
  | grep '^texlive-' \
  | sort -u \
  | xargs -r sudo apt install -y
```

Compile o artigo principal:

```bash
cd article/default
latexmk -pdf -interaction=nonstopmode -outdir=build article.tex
```

O PDF é gerado em `article/default/build/article.pdf`. Execute
`python codes/analisar_cenarios.py` antes da compilação para atualizar a tabela
de importâncias incluída no artigo.

## Testes

Com as dependências instaladas, execute os testes a partir da raiz:

```bash
python -m pytest codes/test_*.py codes/teste_*.py
```
