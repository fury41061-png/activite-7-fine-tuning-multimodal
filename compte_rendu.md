# Compte rendu — Activité Pratique N°7
## Fine-tuning multimodal des LLMs (extraction de factures en JSON)

**Modèle :** `Qwen/Qwen2.5-VL-3B-Instruct` (Vision-Language)  
**Tâche :** extraire les champs d'une facture (image) vers un JSON structuré.  
**Technique :** SFT + LoRA (PEFT), ciblage des modules d'attention `q_proj` / `v_proj` (et selon config : modules vision/MLP).  
**Dataset :** `factures/` — 242 train / 30 validation / 30 test.

---

## 1. Rappel des concepts (synthèse)

- **Pré-entraînement continu** : poursuivre le pré-entraînement sur des données de domaine pour adapter les connaissances du modèle.
- **SFT (Supervised Fine-Tuning)** : apprentissage supervisé sur des paires (entrée, sortie attendue) — ici (image de facture + prompt, JSON).
- **Préférences / RL (RLHF, DPO, PPO)** : aligner le modèle sur des préférences humaines ; DPO optimise directement sur des paires préféré/rejeté, PPO via une récompense.
- **Full Fine-Tuning** : mise à jour de tous les poids (coûteux en VRAM/stockage).
- **PEFT / LoRA** : on gèle le modèle de base et on entraîne de petites matrices d’adaptation **A** et **B** (rang faible) injectées dans certaines couches (ex. `q_proj`, `v_proj`). Nombre de paramètres entraînables très réduit.
- **QLoRA** : LoRA + base quantifiée en **4 bits (NF4)** + double quantification, ce qui réduit fortement la VRAM.
- **Quantification** : représenter les poids en précision réduite (4/8 bits) pour diminuer mémoire et coût d’inférence.
- **Distillation** : un grand modèle *professeur* (ex. 72B) transfère ses capacités à un modèle *élève* compact (ex. 3B) via ses réponses, ses distributions de probas (soft targets) ou ses représentations intermédiaires.

---

## 2. Mise en œuvre (notebook)

Étapes réalisées dans le notebook :
1. Préparation de l’environnement (Transformers, PEFT, TRL, Datasets, Pillow, bitsandbytes).
2. Chargement/exploration du dataset (242/30/30, champs JSON facture).
3. Sélection du périphérique (CUDA/MPS/CPU) et de la précision (`bf16`/`fp16`).
4. Construction des splits train/validation/test et des prompts multimodaux (image + instruction + JSON attendu).
5. Chargement du modèle et du processeur multimodal (`AutoProcessor`, `Qwen2.5-VL-3B-Instruct`).
6. **Évaluation du modèle de base** (prompt engineering seul) — référence.
7. Définition des métriques : % champs correctement extraits, % factures entièrement correctes, conformité JSON.
8. Configuration LoRA (ciblage `q_proj`, `v_proj`) + hyperparamètres (`SFTConfig`).
9. Entraînement avec `SFTTrainer`, suivi des courbes (loss train/val, learning rate, gradient norm).
10. Sélection du meilleur checkpoint / détection du surapprentissage.
11. **Évaluation après fine-tuning** et comparaison avant/après.
12. Sauvegarde/rechargement des adaptateurs LoRA, test sur nouvelles factures.

---

## 3. Hyperparamètres (rôle)

| Hyperparamètre | Rôle |
|---|---|
| `r` (rang LoRA) | Capacité des adaptateurs (plus grand = plus expressif, plus de params). |
| `lora_alpha` | Échelle de la mise à jour LoRA (souvent proportionnel à `r`). |
| `lora_dropout` | Régularisation des adaptateurs. |
| `target_modules` (`q_proj`,`v_proj`) | Couches où injecter LoRA (contrôle coût/capacité). |
| `learning_rate` | Vitesse d’apprentissage ; trop haut = instable, trop bas = lent. |
| `num_train_epochs` / `max_steps` | Durée d’entraînement ; à équilibrer avec le surapprentissage. |
| `per_device_train_batch_size` + `gradient_accumulation_steps` | Batch effectif (mémoire vs stabilité du gradient). |
| `max_length` | Longueur max séquence (image+prompt+réponse) ; impact VRAM. |
| `bf16`/`fp16` | Précision d’entraînement (vitesse/mémoire). |
| `optim` (`paged_adamw_8bit` en QLoRA) | Optimiseur économe en mémoire. |
| `gradient_checkpointing` | Échange calcul contre mémoire. |

---

## 4. Résultats (à compléter après exécution)

### 4.1 Avant / Après fine-tuning

| Métrique | Avant (base) | Après (fine-tuné) | Gain |
|---|---:|---:|---:|
| % champs correctement extraits | _à remplir_ | _à remplir_ | _à remplir_ |
| % factures entièrement correctes | _à remplir_ | _à remplir_ | _à remplir_ |
| % sorties JSON conformes | _à remplir_ | _à remplir_ | _à remplir_ |

> Remplir avec les valeurs affichées par les cellules d’évaluation du notebook (baseline puis modèle adapté).

### 4.2 Courbes d’apprentissage
À inclure (captures du notebook) :
- **Training loss / Validation loss** : baisse attendue ; écart train-val croissant = surapprentissage.
- **Learning rate** : confirme le scheduler.
- **Gradient norm** : stabilité de l’optimisation (pics = instabilité).

**Interprétation (guide) :** si la validation loss remonte alors que la train loss descend, réduire epochs / augmenter dropout / ajouter données. Le meilleur checkpoint est celui qui minimise la validation loss (ou maximise la métrique métier).

---

## 5. Exemples de prédictions (nouvelles factures)
À compléter avec 2–3 exemples du jeu de test (image + JSON prédit + JSON attendu + champs erronés).

| Facture | Champs corrects | Erreurs observées |
|---|---|---|
| facture_xxxxx.jpg | _…_ | _…_ |
| facture_xxxxx.jpg | _…_ | _…_ |

---

## 6. Erreurs observées & pistes d’amélioration

Erreurs typiques à vérifier :
- champs numériques/dates mal formatés (`date`, montants, TVA) ;
- confusion fournisseur/client ou inversion d’adresses ;
- JSON invalide (virgule manquante, clé oubliée) ;
- OCR difficile sur images bruitées.

Pistes d’amélioration :
- augmenter la taille/variété du dataset (plus de fournisseurs, formats, bruit) ;
- normaliser strictement le schéma JSON dans le prompt + post-validation JSON ;
- augmenter `r`/cibler plus de modules (attention + MLP) si sous-apprentissage ;
- ajuster `lr`, epochs, early stopping sur validation loss ;
- QLoRA 4-bit pour tenir en VRAM, puis merge pour l’inférence ;
- distillation d’un modèle plus grand vers 3B pour gagner en qualité/coût.

---

## 7. Difficultés rencontrées
- Contraintes VRAM pour un VLM 3B (nécessite GPU ; QLoRA/batch réduit).
- Alignement image-texte et longueur de séquence (images + JSON).
- Évaluation champ-par-champ (normalisation des formats).

## 8. Conclusion
Le pipeline de fine-tuning multimodal (SFT + LoRA sur Qwen2.5-VL-3B-Instruct) permet de spécialiser un VLM générique à l’extraction structurée de factures. La comparaison avant/après (à compléter avec vos mesures) quantifie le gain apporté par l’adaptation, tandis que LoRA/QLoRA rendent l’entraînement faisable sur GPU grand public.
