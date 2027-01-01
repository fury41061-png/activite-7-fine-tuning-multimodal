# Activité Pratique N°7 — Fine Tuning Multimodal des LLMs (Factures → JSON)

## Objectif
Fine-tuner un modèle **vision-langage** (`Qwen/Qwen2.5-VL-3B-Instruct`) pour extraire automatiquement les informations d'une facture (image) vers un **JSON structuré**.

## Contenu
- `factures_fine_tuning_multimodal.ipynb` — notebook principal (code)
- `factures_fine_tuning_multimodal_explications.ipynb` — version pédagogique commentée
- `factures/` — dataset (images + `train.jsonl`, `validation.jsonl`, `test.jsonl`)
- `compte_rendu.md` — compte rendu synthétique (résultats, interprétation, difficultés, améliorations)

## Dataset
- Train : 242 factures
- Validation : 30 factures
- Test : 30 factures
- Format : `{"image": "images/facture_xxxxx.jpg", "label": { ...champs facture... }}`

## Exécution (Google Colab recommandé)
1. Ouvrir le notebook dans Colab :
   - https://colab.research.google.com → **File → Open notebook → GitHub** → coller
     `https://github.com/fury41061-png/activite-7-fine-tuning-multimodal` → choisir
     `factures_fine_tuning_multimodal_explications.ipynb` ;
   - ou **File → Upload notebook** depuis le fichier local.
2. `Runtime` → `Change runtime type` → **T4 GPU** → Save.
3. `Runtime` → **Run all** : le notebook installe les dépendances et télécharge
   automatiquement le dataset `factures/` depuis ce dépôt (aucun upload manuel).

> Remarque : Qwen2.5-VL-3B est un modèle multimodal lourd. Sur T4, l'entraînement
> utilise LoRA (fp16) avec batch 1 + accumulation de gradient 4 et gradient checkpointing.
