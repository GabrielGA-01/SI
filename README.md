# SI
Projeto final da disciplina de segurança da informação

# Adicionar citação
@inproceedings{hsu06crfcheck,
    author = {Y.-F. Hsu and S.-F. Chang},
    title = {Detecting Image Splicing Using Geometry Invariants and Camera Characteristics Consistency},
    booktitle = {International Conference on Multimedia and Expo},
    year = {2006},
    location = {Toronto, Canada}
}

@inproceedings{Dong2013,
    doi = {10.1109/chinasip.2013.6625374},
    url = {https://doi.org/10.1109/chinasip.2013.6625374},
    year = {2013},
    month = jul,
    publisher = {{IEEE}},
    author = {Jing Dong and Wei Wang and Tieniu Tan},
    title = {{CASIA} Image Tampering Detection Evaluation Database},
    booktitle = {2013 {IEEE} China Summit and International Conference on Signal and Information Processing}
}

## Executar as três análises

Na raiz do projeto, execute:

```bash
python run_all.py
```

O comando executa as análises de frequência, geometria e mista sequencialmente,
no mesmo terminal. Cada análise informa o progresso a cada 50 imagens, com o
tempo total do lote e a média por imagem. No início, pergunta se os mapas devem
ser refeitos. Se a resposta for sim, remove apenas `analysis_results/maps/` e
gera os mapas novamente; se for não, preserva os mapas existentes e não os
sobrescreve. Os CSVs são atualizados em ambos os casos. Os mapas são separados em
`analysis_results/maps/frequency/`,
`geometry/` e `mixed/`; todos os CSVs ficam em `analysis_results/features/`, com
as features separadas nos arquivos
`ruido_haar_hh.csv`, `reamostragem_fft.csv`, `segmentos_linhas.csv`,
`pontos_fuga.csv`, `bordas_halo.csv` e `ruido_prnu.csv`.

Executar qualquer script em `codes/` individualmente também salva seus mapas na
subpasta da abordagem e seus CSVs em `analysis_results/features/`.

## Estrutura dos dados

As análises esperam o dataset extraído nesta estrutura:

```text
data/
└── columbia/
    ├── 4cam_auth/
    │   ├── *.tif
    │   └── edgemask/
    ├── 4cam_splc/
    │   ├── *.tif
    │   └── edgemask/
    ├── Columbia Uncompressed Image Splicing Detection.zip
    └── README.txt
```

`4cam_auth/` contém as 183 imagens autênticas e `4cam_splc/` as 180 imagens
spliced. Os scripts leem os arquivos TIFF diretamente dessas duas pastas; os
arquivos compactados     são apenas cópias do dataset e não são lidos pelas análises.

CASIA dataset:
Au_{ani, arc, art, cha, nat, pla, sec, txt}_{numero 4 digitos}.jpg

Sp tem alguns códigos, porém entre o quarto "_" e o quinto há uma das imagens usadas com o padrão {ani, arc, art, cha, nat, pla, sec, txt}{numero 4 digitos} (sem _ entre eles) e entre o quinto "_" e o sexto há uma segunda imagem com o mesmo padrão {ani, arc, art, cha, nat, pla, sec, txt}{numero 4 digitos} (sem _ entre eles)