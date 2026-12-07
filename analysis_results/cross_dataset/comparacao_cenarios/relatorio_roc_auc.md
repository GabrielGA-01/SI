# Comparação dos 7 cenários — ROC-AUC

Bootstrap pareado por grupo de origem, 2000 réplicas, IC95% percentil, Holm nas comparações.

## 1. Desempenho por combinação (treino → teste)

| exp            | treino                      | teste    |   frequencia |   frequencia+geometrica |   frequencia+geometrica+misto |   frequencia+misto |   geometrica |   geometrica+misto |   misto |
|:---------------|:----------------------------|:---------|-------------:|------------------------:|------------------------------:|-------------------:|-------------:|-------------------:|--------:|
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1 |        0.613 |                   0.608 |                         0.711 |              0.718 |        0.519 |              0.704 |   0.715 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia |        0.748 |                   0.754 |                         0.942 |              0.945 |        0.581 |              0.947 |   0.950 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto |        0.673 |                   0.674 |                         0.819 |              0.825 |        0.547 |              0.819 |   0.827 |
| cruzado        | casia_v1                    | columbia |        0.406 |                   0.370 |                         0.304 |              0.292 |        0.444 |              0.480 |   0.486 |
| cruzado        | columbia                    | casia_v1 |        0.424 |                   0.432 |                         0.430 |              0.411 |        0.491 |              0.420 |   0.417 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1 |        0.609 |                   0.596 |                         0.724 |              0.731 |        0.522 |              0.720 |   0.723 |
| holdout_70_30  | columbia (70%)              | columbia |        0.771 |                   0.756 |                         0.943 |              0.944 |        0.612 |              0.943 |   0.952 |

### Intervalos de confiança (95%)

| experimento    | dataset_treino              | dataset_teste   | frequencia           | frequencia+geometrica   | frequencia+geometrica+misto   | frequencia+misto     | geometrica           | geometrica+misto     | misto                |
|:---------------|:----------------------------|:----------------|:---------------------|:------------------------|:------------------------------|:---------------------|:---------------------|:---------------------|:---------------------|
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | 0.613 [0.563; 0.670] | 0.608 [0.561; 0.668]    | 0.711 [0.674; 0.755]          | 0.718 [0.682; 0.761] | 0.519 [0.480; 0.561] | 0.704 [0.669; 0.747] | 0.715 [0.680; 0.757] |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | 0.748 [0.665; 0.822] | 0.754 [0.655; 0.834]    | 0.942 [0.882; 0.974]          | 0.945 [0.885; 0.977] | 0.581 [0.481; 0.658] | 0.947 [0.885; 0.978] | 0.950 [0.891; 0.980] |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | 0.673 [0.600; 0.727] | 0.674 [0.607; 0.729]    | 0.819 [0.737; 0.881]          | 0.825 [0.745; 0.885] | 0.547 [0.501; 0.588] | 0.819 [0.738; 0.880] | 0.827 [0.748; 0.885] |
| cruzado        | casia_v1                    | columbia        | 0.406 [0.362; 0.456] | 0.370 [0.336; 0.405]    | 0.304 [0.277; 0.330]          | 0.292 [0.256; 0.328] | 0.444 [0.403; 0.486] | 0.480 [0.453; 0.505] | 0.486 [0.459; 0.511] |
| cruzado        | columbia                    | casia_v1        | 0.424 [0.399; 0.446] | 0.432 [0.408; 0.455]    | 0.430 [0.408; 0.451]          | 0.411 [0.388; 0.432] | 0.491 [0.469; 0.513] | 0.420 [0.396; 0.442] | 0.417 [0.394; 0.439] |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | 0.609 [0.560; 0.670] | 0.596 [0.541; 0.656]    | 0.724 [0.687; 0.765]          | 0.731 [0.695; 0.772] | 0.522 [0.481; 0.572] | 0.720 [0.684; 0.765] | 0.723 [0.684; 0.773] |
| holdout_70_30  | columbia (70%)              | columbia        | 0.771 [0.684; 0.841] | 0.756 [0.657; 0.831]    | 0.943 [0.873; 0.981]          | 0.944 [0.877; 0.981] | 0.612 [0.526; 0.670] | 0.943 [0.878; 0.980] | 0.952 [0.888; 0.985] |

## 2. Diferença significativa entre cenários dentro de cada combinação

Pares com p ajustado (Holm) < 0,05:

| experimento    | dataset_treino              | dataset_teste   | cenario_a                   | cenario_b             |   delta |   delta_ic_inf |   delta_ic_sup |   p_holm |
|:---------------|:----------------------------|:----------------|:----------------------------|:----------------------|--------:|---------------:|---------------:|---------:|
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | frequencia+geometrica |   0.103 |          0.067 |          0.135 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | frequencia            |   0.098 |          0.061 |          0.132 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | geometrica            |   0.191 |          0.147 |          0.245 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica       | frequencia+misto      |  -0.110 |         -0.144 |         -0.071 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica       | geometrica+misto      |  -0.096 |         -0.134 |         -0.051 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica       | geometrica            |   0.089 |          0.042 |          0.145 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica       | misto                 |  -0.107 |         -0.146 |         -0.059 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+misto            | frequencia            |   0.105 |          0.065 |          0.141 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+misto            | geometrica            |   0.199 |          0.153 |          0.251 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia                  | geometrica+misto      |  -0.092 |         -0.131 |         -0.047 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia                  | geometrica            |   0.093 |          0.040 |          0.154 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia                  | misto                 |  -0.103 |         -0.143 |         -0.055 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | geometrica+misto            | geometrica            |   0.185 |          0.144 |          0.236 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | geometrica                  | misto                 |  -0.196 |         -0.249 |         -0.152 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | frequencia+geometrica |   0.188 |          0.123 |          0.267 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | frequencia            |   0.193 |          0.140 |          0.249 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | geometrica            |   0.360 |          0.282 |          0.462 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica       | frequencia+misto      |  -0.192 |         -0.272 |         -0.125 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica       | geometrica+misto      |  -0.193 |         -0.275 |         -0.119 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica       | geometrica            |   0.172 |          0.107 |          0.237 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica       | misto                 |  -0.196 |         -0.279 |         -0.119 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+misto            | frequencia            |   0.197 |          0.140 |          0.254 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+misto            | geometrica            |   0.364 |          0.284 |          0.466 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia                  | geometrica+misto      |  -0.198 |         -0.256 |         -0.136 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia                  | geometrica            |   0.167 |          0.089 |          0.239 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia                  | misto                 |  -0.202 |         -0.263 |         -0.136 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | geometrica+misto            | geometrica            |   0.365 |          0.292 |          0.463 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | geometrica                  | misto                 |  -0.368 |         -0.468 |         -0.294 |    0.024 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | frequencia+geometrica |   0.145 |          0.106 |          0.179 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | frequencia            |   0.147 |          0.109 |          0.180 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | geometrica            |   0.272 |          0.204 |          0.330 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica       | frequencia+misto      |  -0.151 |         -0.186 |         -0.111 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica       | geometrica+misto      |  -0.145 |         -0.183 |         -0.100 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica       | geometrica            |   0.127 |          0.079 |          0.168 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica       | misto                 |  -0.153 |         -0.192 |         -0.106 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+misto            | frequencia            |   0.152 |          0.112 |          0.189 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+misto            | geometrica            |   0.278 |          0.211 |          0.336 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia                  | geometrica+misto      |  -0.147 |         -0.184 |         -0.100 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia                  | geometrica            |   0.125 |          0.067 |          0.170 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia                  | misto                 |  -0.154 |         -0.193 |         -0.108 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | geometrica+misto            | geometrica            |   0.272 |          0.206 |          0.329 |    0.021 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | geometrica                  | misto                 |  -0.280 |         -0.337 |         -0.212 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | frequencia+geometrica |  -0.065 |         -0.105 |         -0.027 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | frequencia            |  -0.101 |         -0.145 |         -0.058 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | geometrica+misto      |  -0.176 |         -0.201 |         -0.148 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | geometrica            |  -0.139 |         -0.184 |         -0.097 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | misto                 |  -0.182 |         -0.207 |         -0.159 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica       | frequencia+misto      |   0.078 |          0.047 |          0.112 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica       | frequencia            |  -0.036 |         -0.061 |         -0.012 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica       | geometrica+misto      |  -0.110 |         -0.157 |         -0.055 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica       | misto                 |  -0.116 |         -0.161 |         -0.067 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+misto            | frequencia            |  -0.114 |         -0.145 |         -0.084 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+misto            | geometrica+misto      |  -0.188 |         -0.227 |         -0.146 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+misto            | geometrica            |  -0.152 |         -0.210 |         -0.093 |    0.021 |
| cruzado        | casia_v1                    | columbia        | frequencia+misto            | misto                 |  -0.194 |         -0.227 |         -0.159 |    0.021 |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | frequencia+misto      |   0.019 |          0.013 |          0.026 |    0.021 |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | geometrica            |  -0.060 |         -0.094 |         -0.030 |    0.021 |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica       | frequencia+misto      |   0.021 |          0.007 |          0.035 |    0.042 |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica       | geometrica            |  -0.059 |         -0.094 |         -0.028 |    0.032 |
| cruzado        | columbia                    | casia_v1        | frequencia+misto            | geometrica            |  -0.080 |         -0.113 |         -0.049 |    0.021 |
| cruzado        | columbia                    | casia_v1        | frequencia                  | geometrica            |  -0.067 |         -0.103 |         -0.035 |    0.032 |
| cruzado        | columbia                    | casia_v1        | geometrica+misto            | geometrica            |  -0.071 |         -0.104 |         -0.041 |    0.021 |
| cruzado        | columbia                    | casia_v1        | geometrica                  | misto                 |   0.074 |          0.044 |          0.106 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | frequencia+geometrica |   0.128 |          0.086 |          0.160 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | frequencia            |   0.115 |          0.074 |          0.150 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | geometrica            |   0.202 |          0.153 |          0.253 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica       | frequencia+misto      |  -0.134 |         -0.169 |         -0.090 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica       | geometrica+misto      |  -0.124 |         -0.167 |         -0.070 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica       | geometrica            |   0.075 |          0.024 |          0.133 |    0.048 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica       | misto                 |  -0.127 |         -0.169 |         -0.075 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+misto            | frequencia            |   0.122 |          0.081 |          0.156 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+misto            | geometrica            |   0.209 |          0.156 |          0.258 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia                  | geometrica+misto      |  -0.111 |         -0.160 |         -0.056 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia                  | geometrica            |   0.087 |          0.031 |          0.147 |    0.036 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia                  | misto                 |  -0.114 |         -0.159 |         -0.063 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | geometrica+misto            | geometrica            |   0.198 |          0.150 |          0.246 |    0.021 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | geometrica                  | misto                 |  -0.201 |         -0.251 |         -0.151 |    0.021 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | frequencia+geometrica |   0.187 |          0.128 |          0.259 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | frequencia            |   0.171 |          0.127 |          0.223 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | geometrica            |   0.331 |          0.247 |          0.421 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica       | frequencia+misto      |  -0.189 |         -0.265 |         -0.126 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica       | geometrica+misto      |  -0.187 |         -0.263 |         -0.124 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica       | geometrica            |   0.144 |          0.069 |          0.210 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica       | misto                 |  -0.196 |         -0.274 |         -0.131 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+misto            | frequencia            |   0.173 |          0.126 |          0.227 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+misto            | geometrica            |   0.333 |          0.249 |          0.422 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia                  | geometrica+misto      |  -0.172 |         -0.227 |         -0.122 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia                  | geometrica            |   0.160 |          0.074 |          0.233 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia                  | misto                 |  -0.181 |         -0.237 |         -0.129 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | geometrica+misto            | geometrica            |   0.331 |          0.250 |          0.421 |    0.024 |
| holdout_70_30  | columbia (70%)              | columbia        | geometrica                  | misto                 |  -0.340 |         -0.430 |         -0.259 |    0.024 |

Resumo (pares significativos por combinação):

| experimento    | dataset_treino              | dataset_teste   |   pares_significativos |   de |
|:---------------|:----------------------------|:----------------|-----------------------:|-----:|
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        |                     14 |   21 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        |                     14 |   21 |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        |                     14 |   21 |
| cruzado        | casia_v1                    | columbia        |                     13 |   21 |
| cruzado        | columbia                    | casia_v1        |                      8 |   21 |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        |                     14 |   21 |
| holdout_70_30  | columbia (70%)              | columbia        |                     14 |   21 |

## 3. Combinar tipos de análise melhora? (composto vs componentes)

Δ = desempenho do composto − desempenho do componente. Positivo = combinar ajudou.

| experimento    | dataset_treino              | dataset_teste   | composto                    | componente            |   delta |   delta_ic_inf |   delta_ic_sup |   p_holm | ajuda?         |
|:---------------|:----------------------------|:----------------|:----------------------------|:----------------------|--------:|---------------:|---------------:|---------:|:---------------|
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | frequencia            |   0.098 |          0.061 |          0.132 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | geometrica            |   0.191 |          0.147 |          0.245 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | misto                 |  -0.005 |         -0.020 |          0.015 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | frequencia+geometrica |   0.103 |          0.067 |          0.135 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | frequencia+misto      |  -0.007 |         -0.015 |          0.005 |    0.950 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica+misto | geometrica+misto      |   0.006 |         -0.005 |          0.022 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica       | frequencia            |  -0.005 |         -0.022 |          0.014 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+geometrica       | geometrica            |   0.089 |          0.042 |          0.145 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+misto            | frequencia            |   0.105 |          0.065 |          0.141 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | frequencia+misto            | misto                 |   0.002 |         -0.014 |          0.020 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | geometrica+misto            | geometrica            |   0.185 |          0.144 |          0.236 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | casia_v1        | geometrica+misto            | misto                 |  -0.011 |         -0.020 |         -0.001 |    0.216 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | frequencia            |   0.193 |          0.140 |          0.249 |    0.013 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | geometrica            |   0.360 |          0.282 |          0.462 |    0.013 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | misto                 |  -0.008 |         -0.020 |          0.009 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | frequencia+geometrica |   0.188 |          0.123 |          0.267 |    0.013 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | frequencia+misto      |  -0.004 |         -0.007 |         -0.000 |    0.310 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica+misto | geometrica+misto      |  -0.005 |         -0.016 |          0.011 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica       | frequencia            |   0.005 |         -0.031 |          0.041 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+geometrica       | geometrica            |   0.172 |          0.107 |          0.237 |    0.013 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+misto            | frequencia            |   0.197 |          0.140 |          0.254 |    0.013 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | frequencia+misto            | misto                 |  -0.005 |         -0.015 |          0.009 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | geometrica+misto            | geometrica            |   0.365 |          0.292 |          0.463 |    0.013 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | columbia        | geometrica+misto            | misto                 |  -0.003 |         -0.009 |          0.002 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | frequencia            |   0.147 |          0.109 |          0.180 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | geometrica            |   0.272 |          0.204 |          0.330 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | misto                 |  -0.008 |         -0.019 |          0.007 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | frequencia+geometrica |   0.145 |          0.106 |          0.179 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | frequencia+misto      |  -0.005 |         -0.013 |          0.001 |    0.510 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica+misto | geometrica+misto      |   0.000 |         -0.010 |          0.013 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica       | frequencia            |   0.001 |         -0.017 |          0.023 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+geometrica       | geometrica            |   0.127 |          0.079 |          0.168 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+misto            | frequencia            |   0.152 |          0.112 |          0.189 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | frequencia+misto            | misto                 |  -0.002 |         -0.012 |          0.011 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | geometrica+misto            | geometrica            |   0.272 |          0.206 |          0.329 |    0.012 | melhora        |
| conjunto_70_30 | conjunto(columbia+casia_v1) | conjunto        | geometrica+misto            | misto                 |  -0.008 |         -0.014 |         -0.002 |    0.078 | indistinguível |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | frequencia            |  -0.101 |         -0.145 |         -0.058 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | geometrica            |  -0.139 |         -0.184 |         -0.097 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | misto                 |  -0.182 |         -0.207 |         -0.159 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | frequencia+geometrica |  -0.065 |         -0.105 |         -0.027 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | frequencia+misto      |   0.013 |         -0.012 |          0.037 |    0.604 | indistinguível |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica+misto | geometrica+misto      |  -0.176 |         -0.201 |         -0.148 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica       | frequencia            |  -0.036 |         -0.061 |         -0.012 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+geometrica       | geometrica            |  -0.074 |         -0.122 |         -0.023 |    0.028 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+misto            | frequencia            |  -0.114 |         -0.145 |         -0.084 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | frequencia+misto            | misto                 |  -0.194 |         -0.227 |         -0.159 |    0.012 | piora          |
| cruzado        | casia_v1                    | columbia        | geometrica+misto            | geometrica            |   0.036 |         -0.010 |          0.085 |    0.447 | indistinguível |
| cruzado        | casia_v1                    | columbia        | geometrica+misto            | misto                 |  -0.006 |         -0.023 |          0.010 |    0.604 | indistinguível |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | frequencia            |   0.007 |         -0.007 |          0.020 |    0.903 | indistinguível |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | geometrica            |  -0.060 |         -0.094 |         -0.030 |    0.012 | piora          |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | misto                 |   0.013 |          0.004 |          0.023 |    0.048 | melhora        |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | frequencia+geometrica |  -0.001 |         -0.016 |          0.013 |    0.903 | indistinguível |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | frequencia+misto      |   0.019 |          0.013 |          0.026 |    0.012 | melhora        |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica+misto | geometrica+misto      |   0.010 |          0.001 |          0.021 |    0.217 | indistinguível |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica       | frequencia            |   0.008 |         -0.002 |          0.018 |    0.515 | indistinguível |
| cruzado        | columbia                    | casia_v1        | frequencia+geometrica       | geometrica            |  -0.059 |         -0.094 |         -0.028 |    0.018 | piora          |
| cruzado        | columbia                    | casia_v1        | frequencia+misto            | frequencia            |  -0.013 |         -0.026 |         -0.000 |    0.282 | indistinguível |
| cruzado        | columbia                    | casia_v1        | frequencia+misto            | misto                 |  -0.006 |         -0.015 |          0.001 |    0.515 | indistinguível |
| cruzado        | columbia                    | casia_v1        | geometrica+misto            | geometrica            |  -0.071 |         -0.104 |         -0.041 |    0.012 | piora          |
| cruzado        | columbia                    | casia_v1        | geometrica+misto            | misto                 |   0.003 |         -0.004 |          0.009 |    0.903 | indistinguível |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | frequencia            |   0.115 |          0.074 |          0.150 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | geometrica            |   0.202 |          0.153 |          0.253 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | misto                 |   0.001 |         -0.023 |          0.027 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | frequencia+geometrica |   0.128 |          0.086 |          0.160 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | frequencia+misto      |  -0.007 |         -0.018 |          0.007 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica+misto | geometrica+misto      |   0.004 |         -0.017 |          0.028 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica       | frequencia            |  -0.013 |         -0.028 |          0.009 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+geometrica       | geometrica            |   0.075 |          0.024 |          0.133 |    0.042 | melhora        |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+misto            | frequencia            |   0.122 |          0.081 |          0.156 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | frequencia+misto            | misto                 |   0.008 |         -0.015 |          0.030 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | geometrica+misto            | geometrica            |   0.198 |          0.150 |          0.246 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)              | casia_v1        | geometrica+misto            | misto                 |  -0.003 |         -0.016 |          0.009 |    1.000 | indistinguível |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | frequencia            |   0.171 |          0.127 |          0.223 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | geometrica            |   0.331 |          0.247 |          0.421 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | misto                 |  -0.009 |         -0.020 |          0.000 |    0.269 | indistinguível |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | frequencia+geometrica |   0.187 |          0.128 |          0.259 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | frequencia+misto      |  -0.002 |         -0.008 |          0.005 |    1.000 | indistinguível |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica+misto | geometrica+misto      |  -0.000 |         -0.007 |          0.009 |    1.000 | indistinguível |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica       | frequencia            |  -0.016 |         -0.047 |          0.016 |    0.855 | indistinguível |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+geometrica       | geometrica            |   0.144 |          0.069 |          0.210 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+misto            | frequencia            |   0.173 |          0.126 |          0.227 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)              | columbia        | frequencia+misto            | misto                 |  -0.008 |         -0.014 |          0.000 |    0.269 | indistinguível |
| holdout_70_30  | columbia (70%)              | columbia        | geometrica+misto            | geometrica            |   0.331 |          0.250 |          0.421 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)              | columbia        | geometrica+misto            | misto                 |  -0.009 |         -0.014 |         -0.003 |    0.081 | indistinguível |

Contagem:

| ajuda?         |   n |
|:---------------|----:|
| indistinguível |  40 |
| melhora        |  32 |
| piora          |  12 |

## 4. Entre combinações (visão global)

- Friedman: χ² = 13.408, p = 0.0370 (sim a 5%), blocos = 7, W de Kendall = 0.319.

Postos médios (1 = melhor) e média da métrica:

| cenario                     |   posto_medio |   media |
|:----------------------------|--------------:|--------:|
| misto                       |         2.143 |   0.724 |
| frequencia+misto            |         3.286 |   0.695 |
| geometrica+misto            |         3.429 |   0.719 |
| frequencia+geometrica+misto |         3.571 |   0.696 |
| frequencia                  |         5.000 |   0.606 |
| frequencia+geometrica       |         5.000 |   0.598 |
| geometrica                  |         5.571 |   0.531 |

Com 7 combinações o menor p possível do Wilcoxon exato é 0.0156; após Holm (21 pares) é muito difícil rejeitar. Use a contagem de vitórias como evidência de consistência.

Composto vs componentes agregando combinações:

| composto                    | componente            |   n_combinacoes |   delta_medio |   vitorias_composto |   derrotas_composto |     p |   p_holm |
|:----------------------------|:----------------------|----------------:|--------------:|--------------------:|--------------------:|------:|---------:|
| frequencia+geometrica       | frequencia            |               7 |        -0.008 |                   3 |                   4 | 0.375 |    1.000 |
| frequencia+geometrica       | geometrica            |               7 |         0.068 |                   5 |                   2 | 0.078 |    0.781 |
| frequencia+geometrica+misto | frequencia            |               7 |         0.090 |                   6 |                   1 | 0.078 |    0.781 |
| frequencia+geometrica+misto | geometrica            |               7 |         0.165 |                   5 |                   2 | 0.078 |    0.781 |
| frequencia+geometrica+misto | misto                 |               7 |        -0.028 |                   2 |                   5 | 0.297 |    1.000 |
| frequencia+geometrica+misto | frequencia+geometrica |               7 |         0.098 |                   5 |                   2 | 0.078 |    0.781 |
| frequencia+geometrica+misto | frequencia+misto      |               7 |         0.001 |                   2 |                   5 | 0.938 |    1.000 |
| frequencia+geometrica+misto | geometrica+misto      |               7 |        -0.023 |                   4 |                   3 | 0.938 |    1.000 |
| frequencia+misto            | frequencia            |               7 |         0.089 |                   5 |                   2 | 0.109 |    0.781 |
| frequencia+misto            | misto                 |               7 |        -0.029 |                   2 |                   5 | 0.375 |    1.000 |
| geometrica+misto            | geometrica            |               7 |         0.188 |                   6 |                   1 | 0.047 |    0.562 |
| geometrica+misto            | misto                 |               7 |        -0.005 |                   1 |                   6 | 0.047 |    0.562 |

## Limites

- Combinações que reutilizam as mesmas imagens (holdout e as linhas `columbia`/`casia_v1` do conjunto) não são independentes; trate os p entre combinações como indicativos.
- Cenários com mais features têm mais graus de liberdade; ganho de composto pode refletir isso.
- A seleção de hiperparâmetros é feita por cenário no treino, não no teste; diferenças pequenas dentro do ruído da busca não são evidência de superioridade.
- Significância estatística não implica relevância prática; olhe Δ e o IC, não só p.