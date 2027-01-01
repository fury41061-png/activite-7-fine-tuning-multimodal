# Activité Pratique N°7 — Fine Tuning Multimodal des LLMs (Factures → JSON)

## Objectif
Fine-tuner un modèle **vision-langage** (`Qwen/Qwen2.5-VL-3B-Instruct`) pour extraire automatiquement les informations d’une facture (image) vers un **JSON structuré**, avec SFT + LoRA.

## Résultats obtenus (30 factures de test, Colab T4)

| Métrique | Avant | Après LoRA | Gain |
|---|---:|---:|---:|
| Conformité JSON | 100,00 % | 100,00 % | 0,00 |
| Champs exacts | 98,47 % | 99,75 % | +1,29 |
| Factures entièrement correctes | 63,33 % | **93,33 %** | **+30,00** |
| Lignes d’articles exactes | 73,33 % | 93,33 % | +20,00 |
| Numéro / Total TTC | 100 % | 100 % | 0 |

Entraînement : 2 époques, 122 steps, 37 min 27 s sur T4 — validation loss `0,004536 → 0,002377` (meilleur checkpoint : 122).

➡️ Voir le **[compte rendu complet](compte_rendu.md)** (analyses, courbes, exemples, erreurs, améliorations).

## Contenu du dépôt
- `factures_fine_tuning_multimodal_explications.ipynb` — version pédagogique commentée (à exécuter).
- `factures_fine_tuning_multimodal.ipynb` — version épurée (code seul).
- `factures_fine_tuning_multimodal_explications_execute.ipynb` — **notebook exécuté avec tous les résultats et graphiques**.
- `factures/` — dataset (images + `train.jsonl`, `validation.jsonl`, `test.jsonl`) : 242 / 30 / 30.
- `figures/` — graphiques et captures (courbes d’apprentissage, comparaison, exemples).
- `resultats/` — CSV des scores et de l’historique.
- `compte_rendu.md` — compte rendu synthétique.

## Exécution (Google Colab recommandé)
1. Ouvrir dans Colab :
   **https://colab.research.google.com/github/fury41061-png/activite-7-fine-tuning-multimodal/blob/master/factures_fine_tuning_multimodal_explications.ipynb**
2. **Runtime → Change runtime type → T4 GPU → Save**.
3. **Runtime → Run all** : la première cellule installe les dépendances, la deuxième télécharge automatiquement le dataset `factures/` depuis ce dépôt (aucun upload manuel).

> Le notebook détecte aussi un éventuel `factures.zip` uploadé dans `/content` et le dézippe automatiquement.
> Sur T4, le modèle tourne en fp16 avec batch 1 + accumulation 4 + gradient checkpointing.

## Technologies
Python · PyTorch · Transformers · PEFT · TRL (`SFTTrainer`/`SFTConfig`) · Datasets · Pillow · Pandas · Matplotlib · bitsandbytes.
