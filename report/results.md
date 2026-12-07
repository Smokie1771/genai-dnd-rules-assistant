## Résultats par niveau (moyenne sur 3 essais, ± écart-type)

| Mesure | N0 LLM seul | N1 RAG | N2 Agent | N3 Agent + rerank | N2b Agent, description d'outil | N2c Agent + passages N1 | N3c N2c + rerank |
|---|---|---|---|---|---|---|---|
| Exactitude (40 cas) | 38 % (±1) | 66 % (±5) | 36 % (±1) | 36 % (±1) | 38 % (±4) | 77 % (±2) | 79 % (±1) |
| Exactitude, 20 cas documentés | 40 % (±0) | 85 % (±4) | 20 % (±4) | 20 % (±4) | 22 % (±5) | 85 % (±4) | 83 % (±6) |
| Exactitude, 10 cas multi-étapes | 3 % (±5) | 10 % (±8) | 43 % (±9) | 43 % (±9) | 50 % (±8) | 50 % (±0) | 63 % (±5) |
| Abstention correcte (5 sans réponse) | 40 % (±16) | 100 % (±0) | 60 % (±0) | 60 % (±0) | 47 % (±9) | 100 % (±0) | 100 % (±0) |
| Fausse abstention (30 cas avec réponse) | 10 % (±3) | 8 % (±2) | 24 % (±3) | 24 % (±3) | 18 % (±2) | 0 % (±0) | 0 % (±0) |
| Demande de précision (5 ambigus) | 100 % (±0) | 67 % (±19) | 60 % (±0) | 60 % (±0) | 67 % (±9) | 73 % (±9) | 73 % (±25) |
| Recall@5 des passages | - | 89 % (±0) | 6 % (±2) | 10 % (±2) | 17 % (±5) | 89 % (±0) | 93 % (±0) |
| Citations correctes | - | 87 % (±2) | 61 % (±8) | 89 % (±16) | 27 % (±9) | 78 % (±0) | 81 % (±0) |
| Fidélité (juge LLM, cas documentés) | - | 90 % (±4) | 33 % (±27) | 100 % (±0) | 59 % (±7) | 83 % (±2) | 88 % (±2) |
| Réussite de la tâche, 10 multi-étapes | 3 % (±5) | 3 % (±5) | 43 % (±9) | 43 % (±9) | 50 % (±8) | 50 % (±0) | 63 % (±5) |
| pass^3, 10 multi-étapes | 0 % | 0 % | 20 % | 20 % | 40 % | 50 % | 50 % |
| pass^3, 40 cas | 25 % | 57 % | 22 % | 22 % | 22 % | 72 % | 65 % |
| Tokens par demande | 354 | 1134 | 1314 | 1314 | 1573 | 2114 | 2283 |
| Appels LLM par demande | 1.0 | 1.0 | 1.4 | 1.4 | 1.5 | 1.2 | 1.3 |
| Latence par demande (s) | 3.8 | 3.3 | 4.1 | 3.9 | 3.6 | 3.1 | 3.3 |


## Comparaison cas par cas (réussite de la tâche, sur 3 essais)

| Passage | Cas améliorés | Cas dégradés | Inchangés |
|---|---|---|---|
| N0 → N1 | 19 | 5 | 16 |
| N1 → N2 | 9 | 20 | 11 |
| N2 → N3 | 0 | 0 | 40 |
| N0 → N3 | 10 | 10 | 20 |
| N2 → N2b | 10 | 10 | 20 |
| N1 → N2c | 8 | 1 | 31 |
| N2c → N3c | 6 | 3 | 31 |
| N0 → N3c | 25 | 5 | 10 |

- N0 → N1 : améliorés D01, D02, D03, D05, D07, D08, D09, D11, D12, D13, D15, D16, D19, D20, M06, N01, N02, N03, N04 ; dégradés A02, A03, A05, D17, M02
- N1 → N2 : améliorés A02, A03, D17, M02, M04, M05, M06, M09, M10 ; dégradés A04, D01, D02, D03, D04, D05, D07, D08, D09, D11, D12, D13, D14, D15, D16, D18, D19, D20, N01, N02
- N2 → N3 : améliorés aucun ; dégradés aucun
- N0 → N3 : améliorés D07, D19, M02, M04, M05, M06, M09, M10, N03, N04 ; dégradés A04, A05, D04, D05, D09, D13, D14, D17, D18, D20
- N2 → N2b : améliorés A05, D02, D04, D05, D09, D15, D17, M02, M05, M10 ; dégradés A03, D03, D06, D07, D08, D13, D19, M06, N03, N04
- N1 → N2c : améliorés A03, D17, D19, M02, M04, M05, M06, M09 ; dégradés D02
- N2c → N3c : améliorés A05, D02, D11, D17, M03, M10 ; dégradés A03, D14, D18
- N0 → N3c : améliorés D01, D02, D03, D05, D07, D08, D09, D11, D12, D13, D15, D16, D19, D20, M02, M03, M04, M05, M06, M09, M10, N01, N02, N03, N04 ; dégradés A02, A03, A05, D14, D18


## Recherche seule : Recall@k sur les cas avec passages attendus

| Variante | Recall@1 | Recall@5 |
|---|---|---|
| BM25 seul | 65 % | 81 % |
| Dense seul (bge-small) | 61 % | 89 % |
| Hybride RRF (niveaux 1-2) | 69 % | 89 % |
| Hybride RRF + rerank (niveau 3) | 72 % | 93 % |


## Comportement de l'agent

| Niveau | A cherché dans le SRD (cas documentés) | A cherché (tous cas) | Outils par demande |
|---|---|---|---|
| N2 | 13 % | 7 % | 0.5 |
| N3 | 13 % | 7 % | 0.5 |
| N2b | 25 % | 16 % | 0.5 |
| N2c | 0 % | 0 % | 0.3 |
| N3c | 0 % | 0 % | 0.3 |
