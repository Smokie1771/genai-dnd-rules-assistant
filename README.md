# Assistant de maître du jeu D&D 5e — un système génératif qui se mesure

Projet d'IA générative (parcours Texte), Alexander Reshotkin, ING5 Data & IA.

Un assistant de règles pour Donjons et Dragons 5e, construit en quatre niveaux et
mesuré avec le même protocole à chaque niveau :

| Niveau         | Ce qui change par rapport au précédent                                                                                                                |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0 · LLM seul  | Qwen2.5-7B-Instruct (local, Ollama), prompt système commun, ni documents ni outils                                                                     |
| 1 · RAG       | + recherche hybride BM25 + embeddings, fusion RRF, passages numérotés et cités                                                                       |
| 2 · Agent     | + boucle d'agent avec 6 outils (recherche du niveau 1, dés, fiches, attaque, PV, emplacements de sorts), confirmation avant toute action irréversible |
| 3 · Extension | + reranking des 20 candidats par un cross-encoder dans l'outil de recherche                                                                             |

Écrits sans framework : BM25 ([src/bm25.py](src/bm25.py)), fusion RRF
([src/retrieval.py](src/retrieval.py)), boucle d'agent ([src/levels.py](src/levels.py)).

Après lecture des erreurs de N2 (l'agent n'appelle presque jamais la recherche), deux
variantes du niveau 2 ont été ajoutées, chacune avec un seul changement :

| Variante  | Changement                                                                                              | Option                |
| --------- | ------------------------------------------------------------------------------------------------------- | --------------------- |
| N2b       | description de l'outil de recherche plus directive                                                      | `--tag searchfirst` |
| N2c / N3c | l'agent reçoit d'entrée les 5 passages du niveau 1, puis peut utiliser les outils (N2c = N1 + outils) | `--tag context`     |

## Résultats (3 essais, détail dans [report/results.md](report/results.md))

|                                          | N0   | N1              | N2   | N3   | N2c             | N3c             |
| ---------------------------------------- | ---- | --------------- | ---- | ---- | --------------- | --------------- |
| Exactitude, 40 cas                       | 38 % | 66 %            | 36 % | 36 % | 77 %            | **79 %**  |
| Exactitude, 20 cas documentés           | 40 % | **85 %**  | 20 % | 20 % | **85 %**  | 83 %            |
| Réussite de la tâche, 10 multi-étapes | 3 %  | 3 %             | 43 % | 43 % | 50 %            | **63 %**  |
| Abstention correcte, 5 sans réponse     | 40 % | **100 %** | 60 % | 60 % | **100 %** | **100 %** |
| Recall@5                                 | -    | 89 %            | 6 %  | 10 % | 89 %            | **93 %**  |
| pass^3, 40 cas                           | 25 % | 57 %            | 22 % | 22 % | **72 %**  | 65 %            |

Rapport : [report/Reshotkin_GenAI_Rapport.pdf](report/Reshotkin_GenAI_Rapport.pdf).

## Tout relancer

Prérequis : Python 3.12, [Ollama](https://ollama.com) (Windows, macOS ou Linux).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # sans GPU : pip install torch
pip install sentence-transformers pymupdf pandas requests matplotlib

ollama pull qwen2.5:7b              # 4,7 Go, licence Apache 2.0

python -m src.ingest                # PDF du SRD -> data/chunks.jsonl (2 106 passages)
python -m src.check_testset         # vérifie le jeu de test (preuves présentes dans le corpus)
python run.py --all                 # 4 niveaux x 40 cas x 3 graines -> runs/*.jsonl  (~35 min sur RTX 5090)
python run.py --level 2 --tag searchfirst                  # variante N2b
python run.py --level 2 --tag context                      # variante N2c
python run.py --level 3 --tag context                      # variante N3c (système final)
python eval.py                      # recalcule chaque chiffre du rapport (results.csv, report/)
python demo.py "What does the grappled condition do?"   # même question aux 4 niveaux (N2c/N3c par défaut)
```

`run.py` reprend là où il s'est arrêté (les cas déjà présents dans `runs/` sont sautés).
Sans GPU, tout fonctionne aussi : Ollama et les modèles d'embedding tournent sur CPU,
seulement plus lentement (compter plusieurs heures pour `run.py --all`).

## Organisation

```
data/raw/SRD_CC_v5.1.pdf   corpus (Wizards of the Coast, CC BY 4.0)
data/chunks.jsonl          passages extraits (section, page, texte)
data/characters.json       4 fiches de personnages fictifs (écrites pour le projet)
data/testset.jsonl         40 cas, figés avant le niveau 1 (commit 6c6917e)
src/                       ingestion, BM25, recherche, outils, niveaux, notation
run.py                     exécute un niveau sur le jeu de test, une fois par graine
eval.py                    note toutes les réponses et produit results.csv et report/
results.csv                une ligne par essai (niveau x graine), toutes les métriques
runs/                      réponses brutes (une ligne par cas et par essai), avec date et graine
report/                    tableaux, figure et rapport
```

## Protocole

- **Jeu de test** : 40 cas (20 réponses dans le SRD, 10 multi-étapes, 5 sans réponse,
  5 ambigus), chacun avec la demande, la réponse attendue, les faits à retrouver
  (expressions régulières) et les extraits du SRD qui contiennent la réponse.
  Écrit et commité avant toute exécution du niveau 1.
- **Graines** : 11, 22 et 33, fixées dans [src/config.py](src/config.py) avant tout essai.
  Température 0,7 à tous les niveaux, pour que pass^3 ait un sens.
- **Notation automatique** ([src/grading.py](src/grading.py)) : exactitude par faits attendus,
  abstention (« I don't know ») sur les cas sans réponse, demande de précision sur les cas ambigus,
  Recall@5 par présence des extraits attendus dans les passages, citations correctes,
  réussite de la tâche (réponse juste et modifications de fiche attendues, ni plus ni moins).
  La fidélité est jugée par le même LLM à température 0 (résultats mis en cache dans `runs/judge_cache.json`).
- **Fidélité** : `eval.py` réutilise les jugements en cache ; supprimer `runs/judge_cache.json` pour les refaire.
- **Utilisateur simulé** : quand l'agent demande une confirmation, la réponse est celle du cas
  (`"confirm"`, oui par défaut ; le cas M10 refuse).

## Licences et attribution

This work includes material taken from the System Reference Document 5.1 ("SRD 5.1") by
Wizards of the Coast LLC and available at https://dnd.wizards.com/resources/systems-reference-document.
The SRD 5.1 is licensed under the Creative Commons Attribution 4.0 International License
available at https://creativecommons.org/licenses/by/4.0/legalcode.

Modèles : Qwen2.5-7B-Instruct (Apache 2.0), BAAI/bge-small-en-v1.5 (MIT),
cross-encoder/ms-marco-MiniLM-L-6-v2 (Apache 2.0). Aucune donnée personnelle ;
aucune API payante (coût : 0 €).
