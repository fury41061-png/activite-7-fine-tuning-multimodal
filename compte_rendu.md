# Compte rendu — Activité Pratique N°7
## Fine-tuning multimodal des LLMs : extraction de factures vers JSON

**Modèle :** `Qwen/Qwen2.5-VL-3B-Instruct` (Vision-Language)
**Tâche :** extraire les champs d’une facture (image) vers un JSON structuré.
**Technique :** SFT + LoRA (PEFT) sur les modules d’attention `q_proj` / `v_proj`.
**Dataset :** `factures/` — 242 train / 30 validation / 30 test (300 images).
**Exécution :** Google Colab, GPU **Tesla T4 (16 Go)**, runtime Python 3.13, modèle chargé en `float16`, attention `eager`, gradient checkpointing.
**Notebook exécuté :** [`factures_fine_tuning_multimodal_explications_execute.ipynb`](factures_fine_tuning_multimodal_explications_execute.ipynb) (47 cellules de code, **0 erreur**, toutes les sorties et graphiques inclus).

---

## 1. Rappel des concepts (Partie 1)

- **Pré-entraînement continu** : poursuivre le pré-entraînement (ou le post-entraînement) sur des données d’un domaine pour adapter les connaissances du modèle.
- **SFT (Supervised Fine-Tuning)** : apprentissage supervisé sur des paires (entrée, sortie attendue). Ici : (image de facture + prompt, JSON cible).
- **RLHF / DPO / PPO** : alignement sur les préférences humaines. PPO utilise un modèle de récompense et un critique ; DPO optimise directement des paires (réponse préférée / rejetée) sans modèle de récompense explicite.
- **Full Fine-Tuning** : mise à jour de **tous** les poids — très coûteux en VRAM et en stockage (une copie complète du modèle par spécialisation).
- **PEFT / LoRA** : le modèle de base est **gelé** ; on injecte dans certaines couches des matrices d’adaptation de faible rang **A** et **B** (`W' = W + α/r · B·A`). Seules A et B sont entraînées, ce qui réduit fortement le nombre de paramètres et la mémoire.
- **QLoRA** : LoRA + modèle de base **quantifié en 4 bits NF4** (double quantification + pagination mémoire) : la base occupe ~4× moins de VRAM, les adaptateurs restent en haute précision.
- **Quantification** : représenter les poids en 4/8 bits (NF4, INT8…) pour réduire mémoire et coût d’inférence, avec une légère perte de précision.
- **Distillation de connaissances** : transférer le comportement d’un grand modèle **professeur** (ex. 72B) vers un modèle **élève** compact (ex. 3B) via :
  1. les **réponses** générées par le professeur (distillation de données / SFT sur ses sorties) ;
  2. les **distributions de probabilités** (soft labels, température sur les logits) ;
  3. les **représentations intermédiaires** (états cachés / cartes d’attention).

### Différences entre les techniques (tableau comparatif)

| Technique | Poids entraînés | Mémoire VRAM | Coût | Usage |
|---|---|---|---|---|
| Full fine-tuning | 100 % des poids | Très élevée | Très élevé | Domaine profond, gros moyens |
| LoRA | ~0,1–1 % (matrices A/B) | Modérée | Faible | Adaptation de tâche/domaine sur GPU moyen |
| QLoRA | LoRA + base gelée en 4 bits | **Très faible** | Faible | Fine-tuning sur T4 / GPU grand public |
| Quantification | Aucun entraînement (ou QAT) | Faible à l’inférence | Très faible | Déploiement / inférence |
| Distillation | Le modèle élève est entraîné | Dépend de l’élève | Moyen (génération professeur) | Compresser les capacités d’un grand modèle |

---

## 2. Mise en œuvre (Partie 2)

Le notebook pédagogique suit les 20 sections du TP : installation, chargement du dataset, choix du périphérique, construction des prompts multimodaux (image + texte + completion JSON), chargement de `Qwen2_5_VLForConditionalGeneration` + `AutoProcessor`, évaluation de base, métriques, configuration LoRA/SFT, entraînement, courbes, meilleur checkpoint, réévaluation, comparaison, sauvegarde/rechargement de l’adaptateur et test sur une nouvelle facture.

### 2.1 Données

- 242 / 30 / 30 factures (train / validation / test), images JPG 1200×1697.
- Chaque ligne JSONL : `{"image": "images/facture_xxxxx.jpg", "label": {…}}` avec les clés `numero, date, date_echeance, mode_paiement, devise, fournisseur{nom,adresse,ville}, client{…}, lignes[{designation,quantite,prix_unitaire_ht,montant_ht}], total_ht, taux_tva, montant_tva, total_ttc`.
- Les exemples sont transformés au format chat Qwen-VL : contenu `image` + `text` pour l’utilisateur, réponse assistant = JSON compact (`ensure_ascii=False`).

![Exemple de facture du dataset](figures/exemple_facture_dataset.png)

### 2.2 Hyperparamètres utilisés (valeurs réelles du notebook)

| Hyperparamètre | Valeur | Rôle |
|---|---|---|
| `r` (rang LoRA) | 8 | Capacité des adaptateurs (compromis expressivité / params). |
| `lora_alpha` | 16 | Échelle de la mise à jour LoRA (souvent `2 × r`). |
| `lora_dropout` | 0.05 | Régularisation des adaptateurs. |
| `target_modules` | `q_proj`, `v_proj` | Couches d’attention où LoRA est injecté. |
| `learning_rate` | `1e-4` | Taux d’apprentissage des adaptateurs. |
| Scheduler | cosinus avec `warmup_steps=0.05` | Montée progressive puis décroissance du LR. |
| `num_train_epochs` | 2 | Nombre de passages sur les 242 exemples. |
| `per_device_train_batch_size` | 1 | Une image par micro-batch (mémoire). |
| `gradient_accumulation_steps` | 4 | Batch effectif = 4. |
| `gradient_checkpointing` | activé (`use_reentrant=False`) | Recalcule les activations pour économiser la VRAM. |
| `optim` | `adamw_torch` | Optimiseur AdamW. |
| Précision | `float16` (T4, CC 7.5) | Le `bf16` n’est pas matériellement efficace sur T4. |
| `max_new_tokens` | 2024 | Longueur max du JSON généré. |
| Taille image | `longest_edge = 768 × 28 × 28` | Contrôle le nombre de tokens visuels. |
| Évaluation / sauvegarde | par époque (`epoch`) | 2 évaluations + 2 checkpoints, `save_total_limit=1`. |
| Sélection meilleur modèle | `eval_loss` minimal | `load_best_model_at_end=True`. |

**Durées observées sur T4 :** entraînement **37 min 27 s** (122 steps, ~0,05 it/s) ; inférence des 30 factures de test : **13 min 33 s** avant FT, **13 min 10 s** après FT (~24–28 s/facture, JSON long).

---

## 3. Résultats

### 3.1 Tableau comparatif avant / après (30 factures de test)

| Métrique | Avant (base + prompt) | Après (LoRA) | Gain (points) |
|---|---:|---:|---:|
| Conformité JSON (`JSON strict`) | **100,00 %** | **100,00 %** | 0,00 |
| % champs exacts (`Champs exacts`) | **98,47 %** | **99,75 %** | **+1,29** |
| % factures entièrement correctes (`Facture exacte`) | **63,33 %** (19/30) | **93,33 %** (28/30) | **+30,00** |
| Numéro exact | 100,00 % | 100,00 % | 0,00 |
| Total TTC exact | 100,00 % | 100,00 % | 0,00 |
| Lignes d’articles exactes | 73,33 % (22/30) | **93,33 %** (28/30) | **+20,00** |

![Comparaison avant/après](figures/comparaison_avant_apres.png)

![Scores avant fine-tuning](figures/scores_avant.png)

![Scores après fine-tuning](figures/scores_apres.png)

Lecture : le modèle de base est déjà très performant sur des factures synthétiques propres (JSON toujours parsable, numéros et TTC toujours justes). La marge de progression porte surtout sur la **correspondance exacte de l’ensemble des champs** (une seule coquille rend la facture « fausse ») et sur les **lignes d’articles** (désignations). Le LoRA fait passer les factures parfaites de 19/30 à 28/30.

### 3.2 Courbes d’apprentissage

![Tableau de bord : loss, validation loss, LR, gradient norm](figures/courbes_dashboard.png)

![Training / validation loss](figures/courbes_loss.png)

**Valeurs clés de l’historique** (CSV complet : [`resultats/historique_resume.csv`](resultats/historique_resume.csv), comparaison : [`resultats/comparaison.csv`](resultats/comparaison.csv)) :

| Époque | Training loss (fin d’époque) | Validation loss |
|---|---:|---:|
| 1 (step 60 / eval step 61) | 0,004169 | **0,004536** |
| 2 (step 120 / eval step 122) | 0,001608 | **0,002377** |

- **Training loss** : chute rapide de 0,0574 (step 5) à ~0,004 en fin d’époque 1, puis ~0,0016 en époque 2. Le modèle apprend très vite le schéma JSON (tâche facile pour un VLM récent sur données synthétiques).
- **Validation loss** : 0,004536 → 0,002377, elle **continue de baisser** à l’époque 2 : pas de surapprentissage visible sur 2 époques. Le meilleur checkpoint est donc **`checkpoint-122` (époque 2, eval_loss = 0,002377)**.
- **Learning rate** : warmup jusqu’à ~9,8e-5 puis décroissance cosinus jusqu’à ~3e-6 : comportement attendu, pas de pic d’instabilité.
- **Gradient norm** : ~0,093 au départ, puis décroissance vers 0,01–0,04 avec une petite bosse à l’époque 1 (~0,046 au step 60) : gradients sains, sans explosion (la valeur `1,37e16` visible dans l’historique complet correspond au compteur `total_flos`, pas à un gradient).

**Risque de surapprentissage** : l’écart train/val reste faible et la val loss descend encore. Avec plus d’époques, il faudrait surveiller une remontée de `eval_loss` et appliquer early stopping / augmenter le dropout.

---

## 4. Exemples de prédictions et erreurs identifiées

### 4.1 Exemple suivi : facture `FAC-2025-00093` (test[0])

**Avant fine-tuning** — contenu métier quasi parfait, mais **dates au format `JJ/MM/AAAA`** au lieu du format `AAAA-MM-JJ` imposé par le prompt :

```json
{
  "numero": "FAC-2025-00093",
  "date": "06/08/2025",
  "date_echeance": "05/10/2025",
  "mode_paiement": "Espèces",
  "fournisseur": {"nom": "Tazira Distribution SARL", "ville": "Marrakech"},
  "client": {"nom": "Kenzia Digital SARL", "ville": "Oujda"},
  "total_ht": 18781.45, "taux_tva": 20,
  "montant_tva": 3756.29, "total_ttc": 22537.74
}
```

**Après fine-tuning (adaptateur rechargé depuis `resultats/adaptateur`)** — dates normalisées ISO et JSON complet conforme :

```json
{
  "numero": "FAC-2025-00093",
  "date": "2025-08-06",
  "date_echeance": "2025-10-05",
  "mode_paiement": "Espèces",
  "devise": "MAD",
  "fournisseur": {"nom": "Tazira Distribution SARL",
    "adresse": "206, avenue des Cèdres", "ville": "Marrakech"},
  "client": {"nom": "Kenzia Digital SARL",
    "adresse": "127, rue des Jardins", "ville": "Oujda"},
  "lignes": [
    {"designation": "Souris optique", "quantite": 1, "prix_unitaire_ht": 93.1, "montant_ht": 93.1},
    {"designation": "Disque SSD 1 To", "quantite": 6, "prix_unitaire_ht": 739.2, "montant_ht": 4435.2},
    {"designation": "Adaptateur USB-C", "quantite": 8, "prix_unitaire_ht": 186.45, "montant_ht": 1491.6},
    {"designation": "Écran 24 pouces", "quantite": 8, "prix_unitaire_ht": 1407.6, "montant_ht": 11260.8},
    {"designation": "Cartouche de toner", "quantite": 3, "prix_unitaire_ht": 500.25, "montant_ht": 1500.75}
  ],
  "total_ht": 18781.45, "taux_tva": 20,
  "montant_tva": 3756.29, "total_ttc": 22537.74
}
```

![Facture de test FAC-2025-00093](figures/facture_test_00093.png)

### 4.2 Typologie des erreurs du modèle de base (analyse des 30 prédictions)

Sur les 11 factures non parfaites avant entraînement (comparaison champ-par-champ après normalisation) :

1. **Apostrophe typographique** : `Station d’accueil` (apostrophe courbe `’`) prédit `Station d'accueil` (apostrophe droite `'`) — plusieurs factures.
2. **Erreur d’accent** : `avenue des Cèdres` prédit `avenue des Cédres`.
3. **Casse** : noms en MAJUSCULES (`ZELVIA DISTRIBUTION SARL`) au lieu de la casse exacte.
4. **Format des dates** : **58 occurrences** de dates `JJ/MM/AAAA` (le modèle ignore la consigne `AAAA-MM-JJ`) — ces dates sont récupérées par le normaliseur d’évaluation, mais le JSON produit n’est pas strictement conforme au schéma demandé.
5. **Lignes d’articles** : quelques désignations/montants de lignes erronés (cause principale de l’écart `Lignes exactes` 73,33 % → 93,33 %).

Après LoRA, il ne reste que **2 factures non parfaites** (≈ 3 champs en écart sur l’ensemble du jeu de test, d’où 99,75 % de champs exacts).

---

## 5. Sauvegarde, rechargement et réutilisation

- Adaptateur sauvegardé : `resultats/adaptateur/` (`trainer.save_model`) + préprocesseur (`processor.save_pretrained`).
- Meilleur checkpoint : `resultats/checkpoints/checkpoint-122/`.
- Rechargement validé dans la dernière section du notebook : base `Qwen2.5-VL-3B-Instruct` rechargée, `PeftModel.from_pretrained(model, "resultats/adaptateur")`, puis prédiction sur une facture du jeu de test via la fonction `predire()`.
- Les graphiques sont sauvegardés : `resultats/historique.png`, `resultats/comparaison.png` (et les CSV `historique.csv`, `comparaison.csv` dans le runtime Colab).

---

## 6. Difficultés rencontrées

1. **Mémoire GPU** : un VLM 3B + images + longues séquences JSON tient juste en 16 Go ; choix du batch 1, accumulation 4, gradient checkpointing, fp16 et attention eager.
2. **Durée d’inférence** : la génération de JSON longs (~1,5–2 k tokens) sur 30 images prend ~13 min par passage ; l’évaluation avant/après est donc aussi longue que l’entraînement (~37 min).
3. **Environnement Colab** : il faut installer les dépendances et récupérer le dataset ; le notebook version dépôt télécharge automatiquement `factures/` depuis GitHub (ou dézippe `factures.zip`).
4. **Dernier exemple du notebook d’origine** : `facture_example.jpg` était absent ; la cellule de démonstration a été corrigée pour utiliser une facture réelle du jeu de test, avec libération préalable de la mémoire GPU avant le rechargement du modèle.
5. **Évaluation stricte** : une simple différence d’apostrophe ou de casse fait passer une facture de « correcte » à « incorrecte » ; la normalisation (dates, nombres, séparateurs de milliers) absorbe les différences de format mais pas les différences textuelles.

---

## 7. Pistes d’amélioration

- **Données** : augmenter le dataset (plus de fournisseurs, de formats, de bruits OCR, de photos réelles) ; ajouter des factures multi-pages et des devises variées.
- **Schéma** : imposer une sortie JSON via **contraintes de décodage** (JSON schema / outlines) ou un validateur + boucle de réparation, pour garantir 100 % de conformité des clés et des formats de dates.
- **Modélisation LoRA** : augmenter `r` (16–32), cibler aussi `k_proj`, `o_proj` et les projections MLP si sous-apprentissage ; tester QLoRA 4 bits pour réduire encore la VRAM.
- **Entraînement** : early stopping sur `eval_loss`, 3–4 époques max, recherche de LR, et évaluation sur un jeu de test plus grand (les pas de 3,33 % par facture rendent les écarts bruyants).
- **Métriques** : ajouter une similarité textuelle (Levenshtein / Fuzzy) pour les désignations et une évaluation des montants avec tolérance.
- **Distillation** : générer des JSON avec un modèle professeur (72B) sur de nouvelles factures non annotées, puis entraîner l’élève 3B sur ces sorties (distillation de réponses) pour améliorer la généralisation.
- **Déploiement** : fusionner l’adaptateur (`merge_and_unload`) pour l’inférence, quantifier le modèle fusionné (AWQ/GPTQ 4 bits), et servir via vLLM/TGI.

---

## 8. Perspective : architecture d’IA agentique (Partie 4)

Le modèle fine-tuné peut devenir un **outil d’extraction** dans un agent :

1. l’agent reçoit un document (facture, bon de livraison, capture d’écran d’équipement en panne) ;
2. un routeur choisit l’outil VLM fine-tuné pour structurer le document en JSON ;
3. le JSON est validé (schéma, contrôles de cohérence totaux/TVA) ;
4. un système **RAG multimodal** retrouve les fournisseurs, commandes ou historiques clients ;
5. l’agent déclenche les actions métier (création de facture, rapprochement bancaire, ticket de maintenance) et garde une trace auditable.

Le même patron s’applique à la maintenance : photo d’un équipement en panne → extraction des références et des symptômes → RAG sur les manuels → diagnostic assisté et création d’intervention.

---

## 9. Conclusion

Le fine-tuning **LoRA de Qwen2.5-VL-3B-Instruct** sur 242 factures synthétiques spécialise efficacement le modèle vers la sortie JSON imposée. Sur 30 factures de test, la conformité JSON reste de 100 %, les champs exacts passent de 98,47 % à 99,75 %, les lignes d’articles de 73,33 % à 93,33 % et surtout les **factures entièrement correctes de 63,33 % à 93,33 % (+30 points)**. Les courbes montrent une convergence rapide et saine (val loss 0,00454 → 0,00238, meilleur checkpoint 122, pas de surapprentissage sur 2 époques). Le modèle de base étant déjà très bon, l’apport du fine-tuning se mesure sur la rigueur du schéma (dates ISO, casse, apostrophes) et la fiabilité des lignes d’articles.
