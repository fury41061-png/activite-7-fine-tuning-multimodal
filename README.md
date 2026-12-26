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
1. Ouvrir le notebook dans Colab.
2. `Runtime` → `Change runtime type` → **GPU** (T4/L4/A100 selon dispo).
3. Uploader le dossier `factures/` (ou le zip) dans l'espace de travail.
4. Exécuter les cellules dans l'ordre.

> Remarque : Qwen2.5-VL-3B est un modèle multimodal lourd. Sur T4, préférer QLoRA/4-bit et un batch réduit.
