"""Update Phase 1 cells (§1.1–§1.4) in the notebook with new BOs/DSOs content."""
import json

with open('notebooks/00_complete_pipeline_XAI.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

# Mapping: cell id → new markdown content
updates = {}

# ── §1.1 Contexte du Projet ──────────────────────────────────────────────────
updates['s11-context'] = """\
## Section 1.1 \u2014 Contexte du Projet

Ce projet s\u2019inscrit dans le cadre d\u2019une **extension critique** de l\u2019article de \
Mahajan et\u00a0al.\u00a0(2024) \u2014 *\u201cA comparative evaluation of machine learning ensemble \
approaches for disease prediction\u201d* \u2014 publi\u00e9 dans *Health\u00a0& Technology*.\
\nL\u2019article original benchmarke des mod\u00e8les ensemble sur **5\u00a0datasets** avec \
l\u2019**accuracy comme seule m\u00e9trique**.\
\nNous \u00e9tendons ce travail \u00e0 **16\u00a0datasets** couvrant **5\u00a0cat\u00e9gories \
de maladies** pour r\u00e9pondre \u00e0 des besoins cliniques concrets.\
"""

# ── §1.2 BOs & DSOs ──────────────────────────────────────────────────────────
updates['s12-kpis'] = """\
## Section 1.2 \u2014 Business Objectives (BOs) & Data Science Objectives (DSOs)

---

### BO1 \u2014 Am\u00e9liorer le Diagnostic Pr\u00e9coce des Maladies

**Probl\u00e8me** : Les maladies chroniques (cardiaques, diab\u00e8te, r\u00e9nales, h\u00e9patiques, \
cutan\u00e9es) sont souvent diagnostiqu\u00e9es tardivement, augmentant la mortalit\u00e9 et les \
co\u00fbts de traitement.

**Objectif** : Identifier le mod\u00e8le de pr\u00e9diction le plus performant pour chaque \
cat\u00e9gorie de maladie afin d\u2019assister les cliniciens dans le diagnostic pr\u00e9coce.

**DSO1** : Entra\u00eener et comparer 15 variantes de mod\u00e8les ensemble sur 16 datasets \
de maladies en optimisant le F1-score (\u2265\u00a00.80) et l\u2019AUC-ROC (\u2265\u00a00.85) \
comme m\u00e9triques cliniquement pertinentes.

| KPI | Seuil cible | Justification clinique |
|---|---|---|
| F1-score | \u2265 0.80 | \u00c9quilibre entre faux positifs (surtraitement) et faux n\u00e9gatifs (maladie manqu\u00e9e) |
| AUC-ROC | \u2265 0.85 | Pouvoir discriminant \u00e0 tous les seuils de d\u00e9cision clinique |
| Recall (Sensibilit\u00e9) | \u2265 0.80 | Priorit\u00e9\u00a0: ne pas manquer un patient malade (faux n\u00e9gatif\u00a0= risque vital) |

---

### BO2 \u2014 Fournir des Pr\u00e9dictions Fiables et Interpr\u00e9tables aux Cliniciens

**Probl\u00e8me** : Un mod\u00e8le \u00ab\u00a0bo\u00eete noire\u00a0\u00bb avec 90\u00a0% d\u2019accuracy est inutilisable en \
clinique \u2014 un m\u00e9decin ne peut pas justifier une d\u00e9cision m\u00e9dicale sans comprendre \
pourquoi le mod\u00e8le l\u2019a prise.

**Objectif** : Produire des pr\u00e9dictions accompagn\u00e9es d\u2019explications claires (quelles \
variables biologiques ont le plus contribu\u00e9) pour que le clinicien puisse valider, \
corriger ou rejeter la recommandation du mod\u00e8le.

**DSO2** : Appliquer SHAP et la Permutation Importance sur le meilleur mod\u00e8le par \
dataset pour produire un ranking de features explicatif coh\u00e9rent avec la connaissance \
m\u00e9dicale \u00e9tablie.

| KPI | Seuil cible | Justification clinique |
|---|---|---|
| Top-3 features explicatives identifi\u00e9es | Pour chaque pr\u00e9diction | Clinicien doit comprendre le \u00ab\u00a0pourquoi\u00a0\u00bb |
| Coh\u00e9rence explication globale\u00a0/ locale | \u2265 80\u00a0% accord | Une explication contradictoire d\u00e9truit la confiance |
| Alignement avec connaissance m\u00e9dicale | Features cliniquement valid\u00e9es en t\u00eate | Ex\u00a0: Glucose\u00a0#1 pour diab\u00e8te (crit\u00e8re ADA) |

---

### BO3 \u2014 Garantir l\u2019\u00c9quit\u00e9 du Diagnostic Ind\u00e9pendamment du Profil Patient

**Probl\u00e8me** : Un mod\u00e8le entra\u00een\u00e9 sur des donn\u00e9es historiquement biais\u00e9es peut \
sous-diagnostiquer certains groupes (femmes, personnes \u00e2g\u00e9es, minorit\u00e9s) \u2014 avec \
des cons\u00e9quences potentiellement mortelles.

**Objectif** : V\u00e9rifier que les mod\u00e8les pr\u00e9disent avec la m\u00eame fiabilit\u00e9 pour tous \
les sous-groupes d\u00e9mographiques, et d\u00e9tecter tout biais syst\u00e9matique avant tout \
d\u00e9ploiement clinique.

**DSO3** : Calculer le Disparate Impact et l\u2019\u00e9cart de Recall entre sous-groupes \
d\u00e9mographiques (genre, \u00e2ge) pour chaque dataset, et g\u00e9n\u00e9rer une alerte automatique \
si le seuil l\u00e9gal (4/5\u00a0rule) est viol\u00e9.

| KPI | Seuil cible | Justification clinique |
|---|---|---|
| Disparate Impact (groupe d\u00e9favoris\u00e9\u00a0/ favoris\u00e9) | \u2265 0.80 | Seuil l\u00e9gal \u2014 r\u00e8gle des 4/5 (RGPD\u00a0/ AI\u00a0Act) |
| \u00c9cart de Recall entre sous-groupes | < 5\u00a0% | Un \u00e9cart plus grand\u00a0= patients \u00e0 risque non d\u00e9tect\u00e9s |
| Alerte automatique si biais d\u00e9tect\u00e9 | Syst\u00e9matique | Obligation d\u2019audit avant d\u00e9ploiement |

---

### BO4 \u2014 Permettre au Patient de Comprendre et d\u2019Agir sur sa Pr\u00e9diction

**Probl\u00e8me** : Dire \u00e0 un patient \u00ab\u00a0vous avez 78\u00a0% de risque de diab\u00e8te\u00a0\u00bb sans \
explication ni recommandation ne g\u00e9n\u00e8re ni engagement ni changement de comportement.

**Objectif** : Identifier les facteurs de risque modifiables propres \u00e0 chaque patient \
et proposer des recommandations concr\u00e8tes (recours actionnable)\u00a0: quelles valeurs \
biologiques am\u00e9liorer et de combien pour r\u00e9duire le risque.

**DSO4** : G\u00e9n\u00e9rer pour chaque patient class\u00e9 \u00e0 haut risque un contrefactuel minimal \
(via analyse SHAP locale et LIME) indiquant la plus petite modification de variables \
biologiques actionnables suffisante \u00e0 inverser la pr\u00e9diction.

| KPI | Seuil cible | Justification clinique |
|---|---|---|
| Facteurs modifiables identifi\u00e9s par patient | \u2265 1 variable actionnable | Ex\u00a0: r\u00e9duire Glucose de 180 \u2192 125\u00a0mg/dL |
| Recours g\u00e9n\u00e9r\u00e9 pour patients \u00e0 haut risque | \u2265 90\u00a0% des cas | Droit \u00e0 l\u2019explication (AI\u00a0Act Art.\u00a013) |
| Stabilit\u00e9 de la recommandation | Flip rate < 10\u00a0% sous bruit \u03c3=5\u00a0% | Recommandation robuste aux erreurs de mesure |

---

### BO5 \u2014 Identifier la Meilleure Strat\u00e9gie de Mod\u00e9lisation par Type de Maladie

**Probl\u00e8me** : L\u2019article de Mahajan et\u00a0al.\u00a0(2024) conclut sur 5\u00a0datasets avec \
l\u2019accuracy seule \u2014 r\u00e9sultats insuffisants pour guider le choix d\u2019un mod\u00e8le en \
production sur 16\u00a0datasets h\u00e9t\u00e9rog\u00e8nes (tailles, d\u00e9s\u00e9quilibres, types de features \
tr\u00e8s vari\u00e9s).

**Objectif** : Produire un tableau de recommandations cliniques\u00a0: pour chaque \
cat\u00e9gorie de maladie, quel mod\u00e8le ensemble d\u00e9ployer, avec quelle m\u00e9trique de \
d\u00e9cision, et \u00e0 quel seuil de d\u00e9cision.

**DSO5** : Conduire des tests de Friedman et des t-tests pair\u00e9s sur les r\u00e9sultats \
de cross-validation \u00e0 5\u00a0folds pour identifier statistiquement (p\u00a0<\u00a00.05) le mod\u00e8le \
optimal par cat\u00e9gorie de maladie et produire un guide de recommandation de \
d\u00e9ploiement.

| KPI | Seuil cible | Justification |
|---|---|---|
| Meilleur mod\u00e8le identifi\u00e9 par dataset | Avec validation statistique (p\u00a0<\u00a00.05) | Diff\u00e9rences dues au signal, pas au hasard |
| Comparaison vs r\u00e9sultats article | Am\u00e9lioration document\u00e9e sur \u2265 10/16 datasets | Valeur ajout\u00e9e prouv\u00e9e par rapport \u00e0 Mahajan et\u00a0al. |
| Recommandation de d\u00e9ploiement produite | Pour chaque cat\u00e9gorie de maladie | Guide d\u00e9cisionnel pour les h\u00f4pitaux |\
"""

# ── §1.3 Parties Prenantes ───────────────────────────────────────────────────
updates['s13-stakeholders'] = """\
## Section 1.3 \u2014 Parties Prenantes (Stakeholders)

| Partie Prenante | Besoin |
|---|---|
| **Cliniciens\u00a0/ M\u00e9decins** | Pr\u00e9dictions interpr\u00e9tables pour assister le diagnostic |
| **Patients** | Comprendre leur risque et recevoir des recommandations actionnables |
| **H\u00f4pitaux\u00a0/ DSI** | Choisir le bon mod\u00e8le \u00e0 d\u00e9ployer par type de maladie |
| **R\u00e9gulateurs (RGPD\u00a0/ AI\u00a0Act)** | Auditabilit\u00e9, \u00e9quit\u00e9, droit \u00e0 l\u2019explication |
| **Chercheurs** | Comparaison rigoureuse vs Mahajan et\u00a0al.\u00a0(2024) |\
"""

# ── §1.4 Risques Identifiés ──────────────────────────────────────────────────
updates['s14-ethics'] = """\
## Section 1.4 \u2014 Risques Identifi\u00e9s

| Risque | Impact | Mitigation |
|---|---|---|
| Mod\u00e8le performant mais biais\u00e9 d\u00e9mographiquement | Critique \u2014 patients sous-diagnostiqu\u00e9s | Audit d\u2019\u00e9quit\u00e9 syst\u00e9matique (BO3) |
| Faux n\u00e9gatifs sur maladies graves | Vital \u2014 patient renvoy\u00e9 sans traitement | Optimisation du Recall en priorit\u00e9 sur Precision |
| Explication non coh\u00e9rente avec clinique | Perte de confiance m\u00e9decin | Validation SHAP vs connaissance m\u00e9dicale (BO2) |
| Overfitting sur petits datasets (D14\u00a0: n=90) | R\u00e9sultats non g\u00e9n\u00e9ralisables | 5-fold CV\u00a0+ test set strictement isol\u00e9 |\
"""

# ── Apply updates ─────────────────────────────────────────────────────────────
updated = 0
for cell in cells:
    cid = cell.get('id', '')
    if cid in updates:
        cell['source'] = updates[cid]
        print(f'  Updated cell id={cid}')
        updated += 1

print(f'\nTotal cells updated: {updated} / {len(updates)} expected')

with open('notebooks/00_complete_pipeline_XAI.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('Saved OK.')
