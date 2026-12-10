# Comparação dos 7 cenários — ROC-AUC

Bootstrap pareado por grupo de origem, 2000 réplicas, IC95% percentil, Holm nas comparações.

## 1. Desempenho por combinação (treino → teste)

| exp            | treino         | teste    |   frequencia |   frequencia+geometrica |   frequencia+geometrica+bordas e sensores |   frequencia+bordas e sensores |   geometrica |   geometrica+bordas e sensores |   bordas e sensores |
|:---------------|:---------------|:---------|-------------:|------------------------:|------------------------------------------:|-------------------------------:|-------------:|-------------------------------:|--------------------:|
| conjunto_70_30 | conjunto       | casia_v1 |        0.613 |                   0.608 |                                     0.711 |                          0.718 |        0.519 |                          0.704 |               0.715 |
| conjunto_70_30 | conjunto       | columbia |        0.748 |                   0.754 |                                     0.942 |                          0.945 |        0.581 |                          0.947 |               0.950 |
| conjunto_70_30 | conjunto       | conjunto |        0.673 |                   0.674 |                                     0.819 |                          0.825 |        0.547 |                          0.819 |               0.827 |
| cruzado        | casia_v1       | columbia |        0.406 |                   0.370 |                                     0.304 |                          0.292 |        0.444 |                          0.480 |               0.486 |
| cruzado        | columbia       | casia_v1 |        0.424 |                   0.432 |                                     0.430 |                          0.425 |        0.491 |                          0.420 |               0.428 |
| holdout_70_30  | casia_v1 (70%) | casia_v1 |        0.609 |                   0.596 |                                     0.724 |                          0.731 |        0.522 |                          0.720 |               0.723 |
| holdout_70_30  | columbia (70%) | columbia |        0.771 |                   0.756 |                                     0.943 |                          0.944 |        0.612 |                          0.943 |               0.952 |

### Intervalos de confiança (95%)

| experimento    | dataset_treino   | dataset_teste   | bordas e sensores    | frequencia           | frequencia+bordas e sensores   | frequencia+geometrica   | frequencia+geometrica+bordas e sensores   | geometrica           | geometrica+bordas e sensores   |
|:---------------|:-----------------|:----------------|:---------------------|:---------------------|:-------------------------------|:------------------------|:------------------------------------------|:---------------------|:-------------------------------|
| conjunto_70_30 | conjunto         | casia_v1        | 0.715 [0.680; 0.757] | 0.613 [0.563; 0.670] | 0.718 [0.682; 0.761]           | 0.608 [0.561; 0.668]    | 0.711 [0.674; 0.755]                      | 0.519 [0.480; 0.561] | 0.704 [0.669; 0.747]           |
| conjunto_70_30 | conjunto         | columbia        | 0.950 [0.891; 0.980] | 0.748 [0.665; 0.822] | 0.945 [0.885; 0.977]           | 0.754 [0.655; 0.834]    | 0.942 [0.882; 0.974]                      | 0.581 [0.481; 0.658] | 0.947 [0.885; 0.978]           |
| conjunto_70_30 | conjunto         | conjunto        | 0.827 [0.748; 0.885] | 0.673 [0.600; 0.727] | 0.825 [0.745; 0.885]           | 0.674 [0.607; 0.729]    | 0.819 [0.737; 0.881]                      | 0.547 [0.501; 0.588] | 0.819 [0.738; 0.880]           |
| cruzado        | casia_v1         | columbia        | 0.486 [0.459; 0.511] | 0.406 [0.362; 0.456] | 0.292 [0.256; 0.328]           | 0.370 [0.336; 0.405]    | 0.304 [0.277; 0.330]                      | 0.444 [0.403; 0.486] | 0.480 [0.453; 0.505]           |
| cruzado        | columbia         | casia_v1        | 0.428 [0.406; 0.448] | 0.424 [0.399; 0.446] | 0.425 [0.403; 0.445]           | 0.432 [0.408; 0.455]    | 0.430 [0.408; 0.451]                      | 0.491 [0.469; 0.513] | 0.420 [0.396; 0.442]           |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | 0.723 [0.684; 0.773] | 0.609 [0.560; 0.670] | 0.731 [0.695; 0.772]           | 0.596 [0.541; 0.656]    | 0.724 [0.687; 0.765]                      | 0.522 [0.481; 0.572] | 0.720 [0.684; 0.765]           |
| holdout_70_30  | columbia (70%)   | columbia        | 0.952 [0.888; 0.985] | 0.771 [0.684; 0.841] | 0.944 [0.877; 0.981]           | 0.756 [0.657; 0.831]    | 0.943 [0.873; 0.981]                      | 0.612 [0.526; 0.670] | 0.943 [0.878; 0.980]           |

## 2. Diferença significativa entre cenários dentro de cada combinação

Pares com p ajustado (Holm) < 0,05:

| experimento    | dataset_treino   | dataset_teste   | cenario_a                               | cenario_b                    |   delta |   delta_ic_inf |   delta_ic_sup |   p_holm |
|:---------------|:-----------------|:----------------|:----------------------------------------|:-----------------------------|--------:|---------------:|---------------:|---------:|
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.103 |          0.067 |          0.135 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.098 |          0.061 |          0.132 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.191 |          0.147 |          0.245 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica                   | frequencia+bordas e sensores |  -0.110 |         -0.144 |         -0.071 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica                   | geometrica+bordas e sensores |  -0.096 |         -0.134 |         -0.051 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica                   | geometrica                   |   0.089 |          0.042 |          0.145 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica                   | bordas e sensores            |  -0.107 |         -0.146 |         -0.059 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+bordas e sensores            | frequencia                   |   0.105 |          0.065 |          0.141 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+bordas e sensores            | geometrica                   |   0.199 |          0.153 |          0.251 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia                              | geometrica+bordas e sensores |  -0.092 |         -0.131 |         -0.047 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia                              | geometrica                   |   0.093 |          0.040 |          0.154 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia                              | bordas e sensores            |  -0.103 |         -0.143 |         -0.055 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | geometrica+bordas e sensores            | geometrica                   |   0.185 |          0.144 |          0.236 |    0.021 |
| conjunto_70_30 | conjunto         | casia_v1        | geometrica                              | bordas e sensores            |  -0.196 |         -0.249 |         -0.152 |    0.021 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.188 |          0.123 |          0.267 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.193 |          0.140 |          0.249 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.360 |          0.282 |          0.462 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica                   | frequencia+bordas e sensores |  -0.192 |         -0.272 |         -0.125 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica                   | geometrica+bordas e sensores |  -0.193 |         -0.275 |         -0.119 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica                   | geometrica                   |   0.172 |          0.107 |          0.237 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica                   | bordas e sensores            |  -0.196 |         -0.279 |         -0.119 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+bordas e sensores            | frequencia                   |   0.197 |          0.140 |          0.254 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia+bordas e sensores            | geometrica                   |   0.364 |          0.284 |          0.466 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia                              | geometrica+bordas e sensores |  -0.198 |         -0.256 |         -0.136 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia                              | geometrica                   |   0.167 |          0.089 |          0.239 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | frequencia                              | bordas e sensores            |  -0.202 |         -0.263 |         -0.136 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | geometrica+bordas e sensores            | geometrica                   |   0.365 |          0.292 |          0.463 |    0.024 |
| conjunto_70_30 | conjunto         | columbia        | geometrica                              | bordas e sensores            |  -0.368 |         -0.468 |         -0.294 |    0.024 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.145 |          0.106 |          0.179 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.147 |          0.109 |          0.180 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.272 |          0.204 |          0.330 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica                   | frequencia+bordas e sensores |  -0.151 |         -0.186 |         -0.111 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica                   | geometrica+bordas e sensores |  -0.145 |         -0.183 |         -0.100 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica                   | geometrica                   |   0.127 |          0.079 |          0.168 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica                   | bordas e sensores            |  -0.153 |         -0.192 |         -0.106 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+bordas e sensores            | frequencia                   |   0.152 |          0.112 |          0.189 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+bordas e sensores            | geometrica                   |   0.278 |          0.211 |          0.336 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia                              | geometrica+bordas e sensores |  -0.147 |         -0.184 |         -0.100 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia                              | geometrica                   |   0.125 |          0.067 |          0.170 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | frequencia                              | bordas e sensores            |  -0.154 |         -0.193 |         -0.108 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | geometrica+bordas e sensores            | geometrica                   |   0.272 |          0.206 |          0.329 |    0.021 |
| conjunto_70_30 | conjunto         | conjunto        | geometrica                              | bordas e sensores            |  -0.280 |         -0.337 |         -0.212 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |  -0.065 |         -0.105 |         -0.027 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | frequencia                   |  -0.101 |         -0.145 |         -0.058 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |  -0.176 |         -0.201 |         -0.148 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | geometrica                   |  -0.139 |         -0.184 |         -0.097 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | bordas e sensores            |  -0.182 |         -0.207 |         -0.159 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica                   | frequencia+bordas e sensores |   0.078 |          0.047 |          0.112 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica                   | frequencia                   |  -0.036 |         -0.061 |         -0.012 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica                   | geometrica+bordas e sensores |  -0.110 |         -0.157 |         -0.055 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica                   | bordas e sensores            |  -0.116 |         -0.161 |         -0.067 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+bordas e sensores            | frequencia                   |  -0.114 |         -0.145 |         -0.084 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+bordas e sensores            | geometrica+bordas e sensores |  -0.188 |         -0.227 |         -0.146 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+bordas e sensores            | geometrica                   |  -0.152 |         -0.210 |         -0.093 |    0.021 |
| cruzado        | casia_v1         | columbia        | frequencia+bordas e sensores            | bordas e sensores            |  -0.194 |         -0.227 |         -0.159 |    0.021 |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica                   |  -0.060 |         -0.094 |         -0.030 |    0.021 |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica                   | geometrica                   |  -0.059 |         -0.094 |         -0.028 |    0.034 |
| cruzado        | columbia         | casia_v1        | frequencia+bordas e sensores            | geometrica                   |  -0.065 |         -0.099 |         -0.035 |    0.021 |
| cruzado        | columbia         | casia_v1        | frequencia                              | geometrica                   |  -0.067 |         -0.103 |         -0.035 |    0.034 |
| cruzado        | columbia         | casia_v1        | geometrica+bordas e sensores            | geometrica                   |  -0.071 |         -0.104 |         -0.041 |    0.021 |
| cruzado        | columbia         | casia_v1        | geometrica                              | bordas e sensores            |   0.063 |          0.033 |          0.095 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.128 |          0.086 |          0.160 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.115 |          0.074 |          0.150 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.202 |          0.153 |          0.253 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica                   | frequencia+bordas e sensores |  -0.134 |         -0.169 |         -0.090 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica                   | geometrica+bordas e sensores |  -0.124 |         -0.167 |         -0.070 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica                   | geometrica                   |   0.075 |          0.024 |          0.133 |    0.048 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica                   | bordas e sensores            |  -0.127 |         -0.169 |         -0.075 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+bordas e sensores            | frequencia                   |   0.122 |          0.081 |          0.156 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+bordas e sensores            | geometrica                   |   0.209 |          0.156 |          0.258 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia                              | geometrica+bordas e sensores |  -0.111 |         -0.160 |         -0.056 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia                              | geometrica                   |   0.087 |          0.031 |          0.147 |    0.036 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia                              | bordas e sensores            |  -0.114 |         -0.159 |         -0.063 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | geometrica+bordas e sensores            | geometrica                   |   0.198 |          0.150 |          0.246 |    0.021 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | geometrica                              | bordas e sensores            |  -0.201 |         -0.251 |         -0.151 |    0.021 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.187 |          0.128 |          0.259 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.171 |          0.127 |          0.223 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.331 |          0.247 |          0.421 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica                   | frequencia+bordas e sensores |  -0.189 |         -0.265 |         -0.126 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica                   | geometrica+bordas e sensores |  -0.187 |         -0.263 |         -0.124 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica                   | geometrica                   |   0.144 |          0.069 |          0.210 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica                   | bordas e sensores            |  -0.196 |         -0.274 |         -0.131 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+bordas e sensores            | frequencia                   |   0.173 |          0.126 |          0.227 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+bordas e sensores            | geometrica                   |   0.333 |          0.249 |          0.422 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia                              | geometrica+bordas e sensores |  -0.172 |         -0.227 |         -0.122 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia                              | geometrica                   |   0.160 |          0.074 |          0.233 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia                              | bordas e sensores            |  -0.181 |         -0.237 |         -0.129 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | geometrica+bordas e sensores            | geometrica                   |   0.331 |          0.250 |          0.421 |    0.024 |
| holdout_70_30  | columbia (70%)   | columbia        | geometrica                              | bordas e sensores            |  -0.340 |         -0.430 |         -0.259 |    0.024 |

Resumo (pares significativos por combinação):

| experimento    | dataset_treino   | dataset_teste   |   pares_significativos |   de |
|:---------------|:-----------------|:----------------|-----------------------:|-----:|
| conjunto_70_30 | conjunto         | casia_v1        |                     14 |   21 |
| conjunto_70_30 | conjunto         | columbia        |                     14 |   21 |
| conjunto_70_30 | conjunto         | conjunto        |                     14 |   21 |
| cruzado        | casia_v1         | columbia        |                     13 |   21 |
| cruzado        | columbia         | casia_v1        |                      6 |   21 |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        |                     14 |   21 |
| holdout_70_30  | columbia (70%)   | columbia        |                     14 |   21 |

## 3. Combinar tipos de análise melhora? (composto vs componentes)

Δ = desempenho do composto − desempenho do componente. Positivo = combinar ajudou.

| experimento    | dataset_treino   | dataset_teste   | composto                                | componente                   |   delta |   delta_ic_inf |   delta_ic_sup |   p_holm | ajuda?         |
|:---------------|:-----------------|:----------------|:----------------------------------------|:-----------------------------|--------:|---------------:|---------------:|---------:|:---------------|
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.098 |          0.061 |          0.132 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.191 |          0.147 |          0.245 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | bordas e sensores            |  -0.005 |         -0.020 |          0.015 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.103 |          0.067 |          0.135 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |  -0.007 |         -0.015 |          0.005 |    0.950 | indistinguível |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |   0.006 |         -0.005 |          0.022 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica                   | frequencia                   |  -0.005 |         -0.022 |          0.014 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+geometrica                   | geometrica                   |   0.089 |          0.042 |          0.145 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+bordas e sensores            | frequencia                   |   0.105 |          0.065 |          0.141 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | casia_v1        | frequencia+bordas e sensores            | bordas e sensores            |   0.002 |         -0.014 |          0.020 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | casia_v1        | geometrica+bordas e sensores            | geometrica                   |   0.185 |          0.144 |          0.236 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | casia_v1        | geometrica+bordas e sensores            | bordas e sensores            |  -0.011 |         -0.020 |         -0.001 |    0.216 | indistinguível |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.193 |          0.140 |          0.249 |    0.013 | melhora        |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.360 |          0.282 |          0.462 |    0.013 | melhora        |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | bordas e sensores            |  -0.008 |         -0.020 |          0.009 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.188 |          0.123 |          0.267 |    0.013 | melhora        |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |  -0.004 |         -0.007 |         -0.000 |    0.310 | indistinguível |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |  -0.005 |         -0.016 |          0.011 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica                   | frequencia                   |   0.005 |         -0.031 |          0.041 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | columbia        | frequencia+geometrica                   | geometrica                   |   0.172 |          0.107 |          0.237 |    0.013 | melhora        |
| conjunto_70_30 | conjunto         | columbia        | frequencia+bordas e sensores            | frequencia                   |   0.197 |          0.140 |          0.254 |    0.013 | melhora        |
| conjunto_70_30 | conjunto         | columbia        | frequencia+bordas e sensores            | bordas e sensores            |  -0.005 |         -0.015 |          0.009 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | columbia        | geometrica+bordas e sensores            | geometrica                   |   0.365 |          0.292 |          0.463 |    0.013 | melhora        |
| conjunto_70_30 | conjunto         | columbia        | geometrica+bordas e sensores            | bordas e sensores            |  -0.003 |         -0.009 |          0.002 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.147 |          0.109 |          0.180 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.272 |          0.204 |          0.330 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | bordas e sensores            |  -0.008 |         -0.019 |          0.007 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.145 |          0.106 |          0.179 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |  -0.005 |         -0.013 |          0.001 |    0.510 | indistinguível |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |   0.000 |         -0.010 |          0.013 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica                   | frequencia                   |   0.001 |         -0.017 |          0.023 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+geometrica                   | geometrica                   |   0.127 |          0.079 |          0.168 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+bordas e sensores            | frequencia                   |   0.152 |          0.112 |          0.189 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | conjunto        | frequencia+bordas e sensores            | bordas e sensores            |  -0.002 |         -0.012 |          0.011 |    1.000 | indistinguível |
| conjunto_70_30 | conjunto         | conjunto        | geometrica+bordas e sensores            | geometrica                   |   0.272 |          0.206 |          0.329 |    0.012 | melhora        |
| conjunto_70_30 | conjunto         | conjunto        | geometrica+bordas e sensores            | bordas e sensores            |  -0.008 |         -0.014 |         -0.002 |    0.078 | indistinguível |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | frequencia                   |  -0.101 |         -0.145 |         -0.058 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | geometrica                   |  -0.139 |         -0.184 |         -0.097 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | bordas e sensores            |  -0.182 |         -0.207 |         -0.159 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |  -0.065 |         -0.105 |         -0.027 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |   0.013 |         -0.012 |          0.037 |    0.604 | indistinguível |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |  -0.176 |         -0.201 |         -0.148 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica                   | frequencia                   |  -0.036 |         -0.061 |         -0.012 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+geometrica                   | geometrica                   |  -0.074 |         -0.122 |         -0.023 |    0.028 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+bordas e sensores            | frequencia                   |  -0.114 |         -0.145 |         -0.084 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | frequencia+bordas e sensores            | bordas e sensores            |  -0.194 |         -0.227 |         -0.159 |    0.012 | piora          |
| cruzado        | casia_v1         | columbia        | geometrica+bordas e sensores            | geometrica                   |   0.036 |         -0.010 |          0.085 |    0.447 | indistinguível |
| cruzado        | casia_v1         | columbia        | geometrica+bordas e sensores            | bordas e sensores            |  -0.006 |         -0.023 |          0.010 |    0.604 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.007 |         -0.007 |          0.020 |    1.000 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica                   |  -0.060 |         -0.094 |         -0.030 |    0.012 | piora          |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica+bordas e sensores | bordas e sensores            |   0.003 |         -0.007 |          0.013 |    1.000 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |  -0.001 |         -0.016 |          0.013 |    1.000 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |   0.005 |         -0.001 |          0.012 |    0.756 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |   0.010 |          0.001 |          0.021 |    0.279 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica                   | frequencia                   |   0.008 |         -0.002 |          0.018 |    0.721 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+geometrica                   | geometrica                   |  -0.059 |         -0.094 |         -0.028 |    0.020 | piora          |
| cruzado        | columbia         | casia_v1        | frequencia+bordas e sensores            | frequencia                   |   0.001 |         -0.013 |          0.015 |    1.000 | indistinguível |
| cruzado        | columbia         | casia_v1        | frequencia+bordas e sensores            | bordas e sensores            |  -0.002 |         -0.012 |          0.007 |    1.000 | indistinguível |
| cruzado        | columbia         | casia_v1        | geometrica+bordas e sensores            | geometrica                   |  -0.071 |         -0.104 |         -0.041 |    0.012 | piora          |
| cruzado        | columbia         | casia_v1        | geometrica+bordas e sensores            | bordas e sensores            |  -0.008 |         -0.016 |         -0.000 |    0.384 | indistinguível |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.115 |          0.074 |          0.150 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.202 |          0.153 |          0.253 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | bordas e sensores            |   0.001 |         -0.023 |          0.027 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.128 |          0.086 |          0.160 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |  -0.007 |         -0.018 |          0.007 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |   0.004 |         -0.017 |          0.028 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica                   | frequencia                   |  -0.013 |         -0.028 |          0.009 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+geometrica                   | geometrica                   |   0.075 |          0.024 |          0.133 |    0.042 | melhora        |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+bordas e sensores            | frequencia                   |   0.122 |          0.081 |          0.156 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | frequencia+bordas e sensores            | bordas e sensores            |   0.008 |         -0.015 |          0.030 |    1.000 | indistinguível |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | geometrica+bordas e sensores            | geometrica                   |   0.198 |          0.150 |          0.246 |    0.012 | melhora        |
| holdout_70_30  | casia_v1 (70%)   | casia_v1        | geometrica+bordas e sensores            | bordas e sensores            |  -0.003 |         -0.016 |          0.009 |    1.000 | indistinguível |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | frequencia                   |   0.171 |          0.127 |          0.223 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | geometrica                   |   0.331 |          0.247 |          0.421 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | bordas e sensores            |  -0.009 |         -0.020 |          0.000 |    0.269 | indistinguível |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | frequencia+geometrica        |   0.187 |          0.128 |          0.259 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |  -0.002 |         -0.008 |          0.005 |    1.000 | indistinguível |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |  -0.000 |         -0.007 |          0.009 |    1.000 | indistinguível |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica                   | frequencia                   |  -0.016 |         -0.047 |          0.016 |    0.855 | indistinguível |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+geometrica                   | geometrica                   |   0.144 |          0.069 |          0.210 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+bordas e sensores            | frequencia                   |   0.173 |          0.126 |          0.227 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)   | columbia        | frequencia+bordas e sensores            | bordas e sensores            |  -0.008 |         -0.014 |          0.000 |    0.269 | indistinguível |
| holdout_70_30  | columbia (70%)   | columbia        | geometrica+bordas e sensores            | geometrica                   |   0.331 |          0.250 |          0.421 |    0.013 | melhora        |
| holdout_70_30  | columbia (70%)   | columbia        | geometrica+bordas e sensores            | bordas e sensores            |  -0.009 |         -0.014 |         -0.003 |    0.081 | indistinguível |

Contagem:

| ajuda?         |   n |
|:---------------|----:|
| indistinguível |  42 |
| melhora        |  30 |
| piora          |  12 |

## 4. Entre combinações (visão global)

- Friedman: χ² = 16.469, p = 0.0114 (sim a 5%), blocos = 7, W de Kendall = 0.392.

Postos médios (1 = melhor) e média da métrica:

| cenario                                 |   posto_medio |   media |
|:----------------------------------------|--------------:|--------:|
| bordas e sensores                       |         1.857 |   0.726 |
| frequencia+bordas e sensores            |         3.000 |   0.697 |
| frequencia+geometrica+bordas e sensores |         3.571 |   0.696 |
| geometrica+bordas e sensores            |         3.714 |   0.719 |
| frequencia+geometrica                   |         5.000 |   0.598 |
| frequencia                              |         5.286 |   0.606 |
| geometrica                              |         5.571 |   0.531 |

Com 7 combinações o menor p possível do Wilcoxon exato é 0.0156; após Holm (21 pares) é muito difícil rejeitar. Use a contagem de vitórias como evidência de consistência.

Composto vs componentes agregando combinações:

| composto                                | componente                   |   n_combinacoes |   delta_medio |   vitorias_composto |   derrotas_composto |     p |   p_holm |
|:----------------------------------------|:-----------------------------|----------------:|--------------:|--------------------:|--------------------:|------:|---------:|
| frequencia+geometrica                   | frequencia                   |               7 |        -0.008 |                   3 |                   4 | 0.375 |    1.000 |
| frequencia+geometrica                   | geometrica                   |               7 |         0.068 |                   5 |                   2 | 0.078 |    0.781 |
| frequencia+geometrica+bordas e sensores | frequencia                   |               7 |         0.090 |                   6 |                   1 | 0.078 |    0.781 |
| frequencia+geometrica+bordas e sensores | geometrica                   |               7 |         0.165 |                   5 |                   2 | 0.078 |    0.781 |
| frequencia+geometrica+bordas e sensores | bordas e sensores            |               7 |        -0.030 |                   2 |                   5 | 0.078 |    0.781 |
| frequencia+geometrica+bordas e sensores | frequencia+geometrica        |               7 |         0.098 |                   5 |                   2 | 0.078 |    0.781 |
| frequencia+geometrica+bordas e sensores | frequencia+bordas e sensores |               7 |        -0.001 |                   2 |                   5 | 0.578 |    1.000 |
| frequencia+geometrica+bordas e sensores | geometrica+bordas e sensores |               7 |        -0.023 |                   4 |                   3 | 0.938 |    1.000 |
| frequencia+bordas e sensores            | frequencia                   |               7 |         0.091 |                   6 |                   1 | 0.078 |    0.781 |
| frequencia+bordas e sensores            | bordas e sensores            |               7 |        -0.029 |                   2 |                   5 | 0.469 |    1.000 |
| geometrica+bordas e sensores            | geometrica                   |               7 |         0.188 |                   6 |                   1 | 0.047 |    0.516 |
| geometrica+bordas e sensores            | bordas e sensores            |               7 |        -0.007 |                   0 |                   7 | 0.016 |    0.188 |

## 5. Cinco features mais importantes por modelo

Importância por redução média de impureza do Random Forest.

| modelo                                               | cenario                                 |   posicao | feature                  |   importancia |
|:-----------------------------------------------------|:----------------------------------------|----------:|:-------------------------|--------------:|
| casia_v1__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         1 | z_prnu_corr_anom_mediana |         0.115 |
| casia_v1__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         2 | z_prnu_corr_anom_max     |         0.025 |
| casia_v1__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         3 | prnu_rms_max             |         0.023 |
| casia_v1__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         4 | prnu_rms_std             |         0.023 |
| casia_v1__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         5 | prnu_rms_p95             |         0.022 |
| casia_v1__frequencia+geometrica                      | frequencia+geometrica                   |         1 | pico_ream_std            |         0.051 |
| casia_v1__frequencia+geometrica                      | frequencia+geometrica                   |         2 | pico_ream_max            |         0.043 |
| casia_v1__frequencia+geometrica                      | frequencia+geometrica                   |         3 | pico_ream_p90            |         0.042 |
| casia_v1__frequencia+geometrica                      | frequencia+geometrica                   |         4 | pico_ream_p95            |         0.041 |
| casia_v1__frequencia+geometrica                      | frequencia+geometrica                   |         5 | z_ream_p90               |         0.039 |
| casia_v1__frequencia+misto                           | frequencia+bordas e sensores            |         1 | z_prnu_corr_anom_mediana |         0.116 |
| casia_v1__frequencia+misto                           | frequencia+bordas e sensores            |         2 | prnu_rms_std             |         0.026 |
| casia_v1__frequencia+misto                           | frequencia+bordas e sensores            |         3 | z_prnu_corr_anom_max     |         0.025 |
| casia_v1__frequencia+misto                           | frequencia+bordas e sensores            |         4 | prnu_rms_p95             |         0.025 |
| casia_v1__frequencia+misto                           | frequencia+bordas e sensores            |         5 | z_prnu_corr_anom_p90     |         0.025 |
| casia_v1__frequencia                                 | frequencia                              |         1 | pico_ream_std            |         0.063 |
| casia_v1__frequencia                                 | frequencia                              |         2 | pico_ream_max            |         0.060 |
| casia_v1__frequencia                                 | frequencia                              |         3 | pico_ream_p90            |         0.056 |
| casia_v1__frequencia                                 | frequencia                              |         4 | pico_ream_mediana        |         0.055 |
| casia_v1__frequencia                                 | frequencia                              |         5 | z_ream_p90               |         0.054 |
| casia_v1__geometrica+misto                           | geometrica+bordas e sensores            |         1 | z_prnu_corr_anom_mediana |         0.119 |
| casia_v1__geometrica+misto                           | geometrica+bordas e sensores            |         2 | prnu_rms_p95             |         0.035 |
| casia_v1__geometrica+misto                           | geometrica+bordas e sensores            |         3 | z_prnu_corr_anom_max     |         0.035 |
| casia_v1__geometrica+misto                           | geometrica+bordas e sensores            |         4 | prnu_rms_max             |         0.034 |
| casia_v1__geometrica+misto                           | geometrica+bordas e sensores            |         5 | prnu_rms_mediana         |         0.034 |
| casia_v1__geometrica                                 | geometrica                              |         1 | ang_std                  |         0.123 |
| casia_v1__geometrica                                 | geometrica                              |         2 | comp_p90                 |         0.121 |
| casia_v1__geometrica                                 | geometrica                              |         3 | comp_media               |         0.112 |
| casia_v1__geometrica                                 | geometrica                              |         4 | comp_soma                |         0.106 |
| casia_v1__geometrica                                 | geometrica                              |         5 | razao_votos_vp1_linhas   |         0.097 |
| casia_v1__misto                                      | bordas e sensores                       |         1 | z_prnu_corr_anom_mediana |         0.153 |
| casia_v1__misto                                      | bordas e sensores                       |         2 | prnu_rms_std             |         0.043 |
| casia_v1__misto                                      | bordas e sensores                       |         3 | prnu_rms_p95             |         0.042 |
| casia_v1__misto                                      | bordas e sensores                       |         4 | prnu_rms_max             |         0.042 |
| casia_v1__misto                                      | bordas e sensores                       |         5 | prnu_rms_p90             |         0.040 |
| columbia__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         1 | n_janelas                |         0.055 |
| columbia__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         2 | pico_ream_max            |         0.046 |
| columbia__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         3 | borda_halo_max           |         0.045 |
| columbia__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         4 | borda_halo_mediana       |         0.040 |
| columbia__frequencia+geometrica+misto                | frequencia+geometrica+bordas e sensores |         5 | pico_ream_std            |         0.037 |
| columbia__frequencia+geometrica                      | frequencia+geometrica                   |         1 | pico_ream_max            |         0.132 |
| columbia__frequencia+geometrica                      | frequencia+geometrica                   |         2 | pico_ream_std            |         0.108 |
| columbia__frequencia+geometrica                      | frequencia+geometrica                   |         3 | z_ream_max               |         0.069 |
| columbia__frequencia+geometrica                      | frequencia+geometrica                   |         4 | pico_ream_p95            |         0.055 |
| columbia__frequencia+geometrica                      | frequencia+geometrica                   |         5 | z_ream_std               |         0.054 |
| columbia__frequencia+misto                           | frequencia+bordas e sensores            |         1 | pico_ream_max            |         0.056 |
| columbia__frequencia+misto                           | frequencia+bordas e sensores            |         2 | borda_halo_max           |         0.054 |
| columbia__frequencia+misto                           | frequencia+bordas e sensores            |         3 | borda_halo_mediana       |         0.048 |
| columbia__frequencia+misto                           | frequencia+bordas e sensores            |         4 | borda_halo_std           |         0.046 |
| columbia__frequencia+misto                           | frequencia+bordas e sensores            |         5 | pico_ream_std            |         0.044 |
| columbia__frequencia                                 | frequencia                              |         1 | pico_ream_max            |         0.166 |
| columbia__frequencia                                 | frequencia                              |         2 | pico_ream_std            |         0.123 |
| columbia__frequencia                                 | frequencia                              |         3 | z_ream_max               |         0.093 |
| columbia__frequencia                                 | frequencia                              |         4 | z_ream_std               |         0.077 |
| columbia__frequencia                                 | frequencia                              |         5 | pico_ream_p95            |         0.070 |
| columbia__geometrica+misto                           | geometrica+bordas e sensores            |         1 | n_janelas                |         0.082 |
| columbia__geometrica+misto                           | geometrica+bordas e sensores            |         2 | borda_halo_max           |         0.056 |
| columbia__geometrica+misto                           | geometrica+bordas e sensores            |         3 | borda_halo_mediana       |         0.054 |
| columbia__geometrica+misto                           | geometrica+bordas e sensores            |         4 | borda_halo_std           |         0.045 |
| columbia__geometrica+misto                           | geometrica+bordas e sensores            |         5 | z_borda_p95              |         0.040 |
| columbia__geometrica                                 | geometrica                              |         1 | comp_soma                |         0.203 |
| columbia__geometrica                                 | geometrica                              |         2 | comp_media               |         0.123 |
| columbia__geometrica                                 | geometrica                              |         3 | comp_p90                 |         0.119 |
| columbia__geometrica                                 | geometrica                              |         4 | n_linhas                 |         0.110 |
| columbia__geometrica                                 | geometrica                              |         5 | n_segmentos              |         0.110 |
| columbia__misto                                      | bordas e sensores                       |         1 | borda_halo_max           |         0.069 |
| columbia__misto                                      | bordas e sensores                       |         2 | borda_halo_mediana       |         0.065 |
| columbia__misto                                      | bordas e sensores                       |         3 | borda_halo_std           |         0.061 |
| columbia__misto                                      | bordas e sensores                       |         4 | prnu_rms_max             |         0.057 |
| columbia__misto                                      | bordas e sensores                       |         5 | prnu_rms_std             |         0.054 |
| conjunto_70_30__frequencia+geometrica+misto          | frequencia+geometrica+bordas e sensores |         1 | z_prnu_corr_anom_mediana |         0.049 |
| conjunto_70_30__frequencia+geometrica+misto          | frequencia+geometrica+bordas e sensores |         2 | pico_ream_max            |         0.047 |
| conjunto_70_30__frequencia+geometrica+misto          | frequencia+geometrica+bordas e sensores |         3 | z_borda_p95              |         0.037 |
| conjunto_70_30__frequencia+geometrica+misto          | frequencia+geometrica+bordas e sensores |         4 | borda_halo_mediana       |         0.036 |
| conjunto_70_30__frequencia+geometrica+misto          | frequencia+geometrica+bordas e sensores |         5 | z_borda_frac_alto        |         0.034 |
| conjunto_70_30__frequencia+geometrica                | frequencia+geometrica                   |         1 | pico_ream_max            |         0.093 |
| conjunto_70_30__frequencia+geometrica                | frequencia+geometrica                   |         2 | pico_ream_std            |         0.078 |
| conjunto_70_30__frequencia+geometrica                | frequencia+geometrica                   |         3 | z_ream_max               |         0.055 |
| conjunto_70_30__frequencia+geometrica                | frequencia+geometrica                   |         4 | pico_ream_p95            |         0.053 |
| conjunto_70_30__frequencia+geometrica                | frequencia+geometrica                   |         5 | z_ream_std               |         0.048 |
| conjunto_70_30__frequencia+misto                     | frequencia+bordas e sensores            |         1 | z_prnu_corr_anom_mediana |         0.054 |
| conjunto_70_30__frequencia+misto                     | frequencia+bordas e sensores            |         2 | pico_ream_max            |         0.048 |
| conjunto_70_30__frequencia+misto                     | frequencia+bordas e sensores            |         3 | pico_ream_std            |         0.041 |
| conjunto_70_30__frequencia+misto                     | frequencia+bordas e sensores            |         4 | z_borda_p95              |         0.040 |
| conjunto_70_30__frequencia+misto                     | frequencia+bordas e sensores            |         5 | borda_halo_mediana       |         0.036 |
| conjunto_70_30__frequencia                           | frequencia                              |         1 | pico_ream_max            |         0.126 |
| conjunto_70_30__frequencia                           | frequencia                              |         2 | pico_ream_std            |         0.087 |
| conjunto_70_30__frequencia                           | frequencia                              |         3 | z_ream_max               |         0.074 |
| conjunto_70_30__frequencia                           | frequencia                              |         4 | pico_ream_mediana        |         0.065 |
| conjunto_70_30__frequencia                           | frequencia                              |         5 | z_ream_std               |         0.063 |
| conjunto_70_30__geometrica+misto                     | geometrica+bordas e sensores            |         1 | z_prnu_corr_anom_mediana |         0.060 |
| conjunto_70_30__geometrica+misto                     | geometrica+bordas e sensores            |         2 | prnu_rms_mediana         |         0.047 |
| conjunto_70_30__geometrica+misto                     | geometrica+bordas e sensores            |         3 | z_borda_p95              |         0.045 |
| conjunto_70_30__geometrica+misto                     | geometrica+bordas e sensores            |         4 | prnu_rms_max             |         0.041 |
| conjunto_70_30__geometrica+misto                     | geometrica+bordas e sensores            |         5 | z_borda_frac_alto        |         0.039 |
| conjunto_70_30__geometrica                           | geometrica                              |         1 | comp_soma                |         0.146 |
| conjunto_70_30__geometrica                           | geometrica                              |         2 | comp_media               |         0.130 |
| conjunto_70_30__geometrica                           | geometrica                              |         3 | comp_p90                 |         0.124 |
| conjunto_70_30__geometrica                           | geometrica                              |         4 | ang_std                  |         0.116 |
| conjunto_70_30__geometrica                           | geometrica                              |         5 | n_linhas                 |         0.094 |
| conjunto_70_30__misto                                | bordas e sensores                       |         1 | z_prnu_corr_anom_mediana |         0.069 |
| conjunto_70_30__misto                                | bordas e sensores                       |         2 | prnu_rms_mediana         |         0.053 |
| conjunto_70_30__misto                                | bordas e sensores                       |         3 | z_borda_p95              |         0.049 |
| conjunto_70_30__misto                                | bordas e sensores                       |         4 | prnu_rms_std             |         0.046 |
| conjunto_70_30__misto                                | bordas e sensores                       |         5 | borda_halo_mediana       |         0.046 |
| holdout_70_30__casia_v1__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         1 | z_prnu_corr_anom_mediana |         0.093 |
| holdout_70_30__casia_v1__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         2 | z_prnu_corr_anom_max     |         0.022 |
| holdout_70_30__casia_v1__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         3 | prnu_rms_p95             |         0.021 |
| holdout_70_30__casia_v1__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         4 | prnu_rms_std             |         0.021 |
| holdout_70_30__casia_v1__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         5 | prnu_rms_mediana         |         0.021 |
| holdout_70_30__casia_v1__frequencia+geometrica       | frequencia+geometrica                   |         1 | pico_ream_max            |         0.044 |
| holdout_70_30__casia_v1__frequencia+geometrica       | frequencia+geometrica                   |         2 | pico_ream_std            |         0.043 |
| holdout_70_30__casia_v1__frequencia+geometrica       | frequencia+geometrica                   |         3 | pico_ream_p90            |         0.041 |
| holdout_70_30__casia_v1__frequencia+geometrica       | frequencia+geometrica                   |         4 | z_ream_p90               |         0.041 |
| holdout_70_30__casia_v1__frequencia+geometrica       | frequencia+geometrica                   |         5 | pico_ream_p95            |         0.039 |
| holdout_70_30__casia_v1__frequencia+misto            | frequencia+bordas e sensores            |         1 | z_prnu_corr_anom_mediana |         0.114 |
| holdout_70_30__casia_v1__frequencia+misto            | frequencia+bordas e sensores            |         2 | z_prnu_corr_anom_max     |         0.027 |
| holdout_70_30__casia_v1__frequencia+misto            | frequencia+bordas e sensores            |         3 | z_prnu_corr_anom_p90     |         0.026 |
| holdout_70_30__casia_v1__frequencia+misto            | frequencia+bordas e sensores            |         4 | prnu_rms_mediana         |         0.026 |
| holdout_70_30__casia_v1__frequencia+misto            | frequencia+bordas e sensores            |         5 | textura_var_mediana      |         0.025 |
| holdout_70_30__casia_v1__frequencia                  | frequencia                              |         1 | pico_ream_max            |         0.063 |
| holdout_70_30__casia_v1__frequencia                  | frequencia                              |         2 | z_ream_p90               |         0.057 |
| holdout_70_30__casia_v1__frequencia                  | frequencia                              |         3 | pico_ream_std            |         0.056 |
| holdout_70_30__casia_v1__frequencia                  | frequencia                              |         4 | z_ruido_std              |         0.054 |
| holdout_70_30__casia_v1__frequencia                  | frequencia                              |         5 | z_ream_std               |         0.054 |
| holdout_70_30__casia_v1__geometrica+misto            | geometrica+bordas e sensores            |         1 | z_prnu_corr_anom_mediana |         0.118 |
| holdout_70_30__casia_v1__geometrica+misto            | geometrica+bordas e sensores            |         2 | prnu_rms_mediana         |         0.033 |
| holdout_70_30__casia_v1__geometrica+misto            | geometrica+bordas e sensores            |         3 | prnu_rms_std             |         0.033 |
| holdout_70_30__casia_v1__geometrica+misto            | geometrica+bordas e sensores            |         4 | z_prnu_corr_anom_max     |         0.032 |
| holdout_70_30__casia_v1__geometrica+misto            | geometrica+bordas e sensores            |         5 | textura_var_mediana      |         0.032 |
| holdout_70_30__casia_v1__geometrica                  | geometrica                              |         1 | comp_p90                 |         0.123 |
| holdout_70_30__casia_v1__geometrica                  | geometrica                              |         2 | ang_std                  |         0.121 |
| holdout_70_30__casia_v1__geometrica                  | geometrica                              |         3 | comp_media               |         0.120 |
| holdout_70_30__casia_v1__geometrica                  | geometrica                              |         4 | comp_soma                |         0.108 |
| holdout_70_30__casia_v1__geometrica                  | geometrica                              |         5 | razao_votos_vp1_linhas   |         0.101 |
| holdout_70_30__casia_v1__misto                       | bordas e sensores                       |         1 | z_prnu_corr_anom_mediana |         0.147 |
| holdout_70_30__casia_v1__misto                       | bordas e sensores                       |         2 | prnu_rms_std             |         0.041 |
| holdout_70_30__casia_v1__misto                       | bordas e sensores                       |         3 | prnu_rms_max             |         0.041 |
| holdout_70_30__casia_v1__misto                       | bordas e sensores                       |         4 | z_prnu_corr_anom_p90     |         0.040 |
| holdout_70_30__casia_v1__misto                       | bordas e sensores                       |         5 | prnu_rms_p95             |         0.040 |
| holdout_70_30__columbia__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         1 | z_borda_p95              |         0.049 |
| holdout_70_30__columbia__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         2 | pico_ream_max            |         0.048 |
| holdout_70_30__columbia__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         3 | z_borda_std              |         0.044 |
| holdout_70_30__columbia__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         4 | pico_ream_std            |         0.041 |
| holdout_70_30__columbia__frequencia+geometrica+misto | frequencia+geometrica+bordas e sensores |         5 | borda_halo_mediana       |         0.040 |
| holdout_70_30__columbia__frequencia+geometrica       | frequencia+geometrica                   |         1 | pico_ream_max            |         0.114 |
| holdout_70_30__columbia__frequencia+geometrica       | frequencia+geometrica                   |         2 | pico_ream_std            |         0.091 |
| holdout_70_30__columbia__frequencia+geometrica       | frequencia+geometrica                   |         3 | z_ream_max               |         0.062 |
| holdout_70_30__columbia__frequencia+geometrica       | frequencia+geometrica                   |         4 | pico_ream_p95            |         0.056 |
| holdout_70_30__columbia__frequencia+geometrica       | frequencia+geometrica                   |         5 | comp_soma                |         0.054 |
| holdout_70_30__columbia__frequencia+misto            | frequencia+bordas e sensores            |         1 | pico_ream_max            |         0.062 |
| holdout_70_30__columbia__frequencia+misto            | frequencia+bordas e sensores            |         2 | z_borda_p95              |         0.054 |
| holdout_70_30__columbia__frequencia+misto            | frequencia+bordas e sensores            |         3 | pico_ream_std            |         0.049 |
| holdout_70_30__columbia__frequencia+misto            | frequencia+bordas e sensores            |         4 | z_borda_frac_alto        |         0.043 |
| holdout_70_30__columbia__frequencia+misto            | frequencia+bordas e sensores            |         5 | borda_halo_mediana       |         0.042 |
| holdout_70_30__columbia__frequencia                  | frequencia                              |         1 | pico_ream_max            |         0.157 |
| holdout_70_30__columbia__frequencia                  | frequencia                              |         2 | pico_ream_std            |         0.118 |
| holdout_70_30__columbia__frequencia                  | frequencia                              |         3 | z_ream_max               |         0.090 |
| holdout_70_30__columbia__frequencia                  | frequencia                              |         4 | pico_ream_p90            |         0.074 |
| holdout_70_30__columbia__frequencia                  | frequencia                              |         5 | pico_ream_mediana        |         0.071 |
| holdout_70_30__columbia__geometrica+misto            | geometrica+bordas e sensores            |         1 | z_borda_p95              |         0.061 |
| holdout_70_30__columbia__geometrica+misto            | geometrica+bordas e sensores            |         2 | z_borda_frac_alto        |         0.056 |
| holdout_70_30__columbia__geometrica+misto            | geometrica+bordas e sensores            |         3 | borda_halo_mediana       |         0.049 |
| holdout_70_30__columbia__geometrica+misto            | geometrica+bordas e sensores            |         4 | z_borda_std              |         0.048 |
| holdout_70_30__columbia__geometrica+misto            | geometrica+bordas e sensores            |         5 | n_janelas                |         0.047 |
| holdout_70_30__columbia__geometrica                  | geometrica                              |         1 | comp_soma                |         0.189 |
| holdout_70_30__columbia__geometrica                  | geometrica                              |         2 | comp_media               |         0.131 |
| holdout_70_30__columbia__geometrica                  | geometrica                              |         3 | n_linhas                 |         0.127 |
| holdout_70_30__columbia__geometrica                  | geometrica                              |         4 | comp_p90                 |         0.123 |
| holdout_70_30__columbia__geometrica                  | geometrica                              |         5 | n_segmentos              |         0.116 |
| holdout_70_30__columbia__misto                       | bordas e sensores                       |         1 | z_borda_frac_alto        |         0.059 |
| holdout_70_30__columbia__misto                       | bordas e sensores                       |         2 | z_borda_p95              |         0.057 |
| holdout_70_30__columbia__misto                       | bordas e sensores                       |         3 | borda_halo_mediana       |         0.056 |
| holdout_70_30__columbia__misto                       | bordas e sensores                       |         4 | borda_halo_max           |         0.054 |
| holdout_70_30__columbia__misto                       | bordas e sensores                       |         5 | n_janelas                |         0.052 |

## Limites

- Combinações que reutilizam as mesmas imagens (holdout e as linhas `columbia`/`casia_v1` do conjunto) não são independentes; trate os p entre combinações como indicativos.
- Cenários com mais features têm mais graus de liberdade; ganho de composto pode refletir isso.
- A seleção de hiperparâmetros é feita por cenário no treino, não no teste; diferenças pequenas dentro do ruído da busca não são evidência de superioridade.
- Significância estatística não implica relevância prática; olhe Δ e o IC, não só p.