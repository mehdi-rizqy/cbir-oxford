# -*- coding: utf-8 -*-
"""Mini-projet CBIR (Oxford5k) : SIFT + FLANN + RANSAC.
Étapes : 1 données | 2 index SIFT compact | 3 chargement + FLANN | 4 mAP | 5 robustesse | 6 figures.
Réglage mémoire principal : MAX_KP dans cbir_core.py."""
import os
import pickle
import tarfile
import time
import urllib.request

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

import cbir_core as core

N_QUERIES = 70          # requêtes évaluées (70 = toutes celles de roxford5k ; 20 donne un chiffre bruité)
AFFICHER_FIGURES = False   # True : ouvre chaque graphique dans une fenêtre (le script attend sa fermeture)
N_IMAGES_MAX = None     # None = toute la base (5063 images). Ex. 500 = test rapide VALIDE (requêtes + positifs + distracteurs)
REUTILISER_ANCIEN_PKL = True   # True : convertit oxford_sift_features.pkl ; False : refait SIFT (points les plus forts)

# ==============================================================================
# ÉTAPE 1 : TÉLÉCHARGEMENT ET PRÉPARATION
# ==============================================================================
print("\n--- ÉTAPE 1 : Préparation des données ---")
dossier_images = core.DOSSIER_IMAGES
fichier_groundtruth = core.FICHIER_GT

if not os.path.exists(dossier_images) or len(os.listdir(dossier_images)) == 0:
    print("Téléchargement des images d'Oxford (environ 1.6 Go)...")
    os.makedirs(dossier_images, exist_ok=True)
    url_images = "http://www.robots.ox.ac.uk/~vgg/data/oxbuildings/oxbuild_images.tgz"
    url_archive = "oxbuild_images.tgz"
    urllib.request.urlretrieve(url_images, url_archive)
    print("Extraction en cours...")
    with tarfile.open(url_archive, "r:gz") as tar:
        tar.extractall(path=dossier_images)
    print("Images extraites avec succès !")

if not os.path.exists(fichier_groundtruth):
    print("Téléchargement du ground truth...")
    url_gt = "http://cmp.felk.cvut.cz/revisitop/data/datasets/roxford5k/gnd_roxford5k.pkl"
    urllib.request.urlretrieve(url_gt, fichier_groundtruth)
    print("Ground truth téléchargé !")

with open(fichier_groundtruth, "rb") as f:
    gnd = pickle.load(f)
N_QUERIES = min(N_QUERIES, len(gnd["qimlist"]))


def terminer_figure():
    """Les figures sont toujours enregistrées ; elles ne s'affichent que si AFFICHER_FIGURES = True."""
    plt.show() if AFFICHER_FIGURES else plt.close()

# ==============================================================================
# ÉTAPE 2 : INDEX SIFT COMPACT (une seule fois)
# ==============================================================================
print("\n--- ÉTAPE 2 : Index SIFT compact ---")
tous = core.lister_images()
noms = core.selectionner_images(tous, gnd, N_QUERIES, N_IMAGES_MAX) if N_IMAGES_MAX else tous
print(f"Images dans la base : {len(noms)} sur {len(tous)} | MAX_KP = {core.MAX_KP} descripteurs par image")
dossier = core.dossier_index(core.MAX_KP, len(noms))
if core.index_existe(dossier):
    print(f"Index déjà présent ({dossier}/) : réutilisé.")
else:
    core.construire_index(noms, reutiliser_pkl=REUTILISER_ANCIEN_PKL)

# ==============================================================================
# ÉTAPE 3 : CHARGEMENT ET INDEX FLANN
# ==============================================================================
print("\n--- ÉTAPE 3 : Chargement en RAM et index FLANN ---")
t0 = time.time()
index = core.charger_index(len(noms))
print(f"Index prêt : {len(index.noms)} images, {len(index.des):,} descripteurs (~{len(index.des) / len(index.noms):.0f} par image), {time.time() - t0:.1f} s "
      f"(distances FLANN {'au carré, corrigées' if index.au_carre else 'euclidiennes'})")
if core.ram_disponible_go() is not None:
    print(f"RAM disponible après chargement : {core.ram_disponible_go():.1f} Go")

# ==============================================================================
# ÉTAPE 4 : ÉVALUATION mAP
# ==============================================================================
print(f"\n--- ÉTAPE 4 : Évaluation mAP (sur {N_QUERIES} requêtes) ---")
aps, temps = core.evaluer_map(index, gnd, N_QUERIES)
map_res = {p: float(np.nanmean(v)) for p, v in aps.items()}
print(f"\n=== RÉSULTATS SIFT + FLANN ({N_QUERIES} requêtes, {len(index.noms)} images) ===")
for p, v in map_res.items():
    print(f"mAP {p:<6s} = {v:.4f}")
print(f"Temps total = {sum(temps):.1f}s | Temps/requête = {np.mean(temps):.2f}s")
print("(Protocoles Revisited Oxford : Easy = faciles seuls ; Medium = faciles + difficiles ; Hard = difficiles seuls.)")

# ==============================================================================
# ÉTAPE 5 : ROBUSTESSE AUX TRANSFORMATIONS
# ==============================================================================
print("\n--- ÉTAPE 5 : Tests de robustesse ---")
sift = cv2.SIFT_create()


def transformer(img, type_t, param):
    h, w = img.shape
    if type_t == "rotation":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), param, 1.0)
        return cv2.warpAffine(img, M, (w, h))
    if type_t == "echelle":
        return cv2.resize(img, None, fx=param, fy=param)
    if type_t == "illumination":
        return np.clip(255 * (img / 255.0) ** param, 0, 255).astype(np.uint8)
    if type_t == "occultation":
        out = img.copy()
        c = int(w * param)
        out[h // 4:h // 4 + c, w // 4:w // 4 + c] = 0
        return out
    return img


def evaluer_robustesse(chemin_q, chemin_T, type_t, param):
    img_q_t = transformer(cv2.imread(chemin_q, cv2.IMREAD_GRAYSCALE), type_t, param)
    img_T = cv2.imread(chemin_T, cv2.IMREAD_GRAYSCALE)
    kp1, des1 = sift.detectAndCompute(img_q_t, None)
    kp2, des2 = sift.detectAndCompute(img_T, None)
    if des1 is None or des2 is None or len(des2) < 2:
        return 0, 0
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(np.float32(des1), np.float32(des2), k=2)
    good = [mn[0] for mn in matches if len(mn) == 2 and mn[0].distance < 0.75 * mn[1].distance]
    if len(good) < 4:
        return len(good), 0
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return len(good), (int(mask.sum()) if mask is not None else 0)


experiences = [
    ("Aucune", None, None),
    ("Rotation 45°", "rotation", 45),
    ("Rotation 90°", "rotation", 90),
    ("Échelle 0.5x", "echelle", 0.5),
    ("Échelle 2x", "echelle", 2.0),
    ("Illumination γ=0.5", "illumination", 0.5),
    ("Occultation 40%", "occultation", 0.4),
]
resultats_robustesse = {e[0]: {"matches": [], "inliers": []} for e in experiences}

for q_name in tqdm(gnd["qimlist"][:10], desc="Robustesse"):
    path_q = os.path.join(dossier_images, q_name + ".jpg")
    top1_name = index.classer(path_q)[0][0]          # image de référence = meilleur résultat de la base
    path_T = os.path.join(dossier_images, top1_name)
    for label, t_type, param in experiences:
        m, inl = evaluer_robustesse(path_q, path_T, t_type, param)
        resultats_robustesse[label]["matches"].append(m)
        resultats_robustesse[label]["inliers"].append(inl)

print("\nRésultats Robustesse (moyenne sur 10 images) :")
for label, d in resultats_robustesse.items():
    print(f"{label:<20s} | Matchs: {np.mean(d['matches']):>5.1f} | Inliers: {np.mean(d['inliers']):>5.1f}")

# ==============================================================================
# ÉTAPE 6 : GRAPHIQUES POUR LE RAPPORT
# ==============================================================================
print("\n--- ÉTAPE 6 : Génération des images pour le rapport ---")
chemin_requete = os.path.join(dossier_images, gnd["qimlist"][0] + ".jpg")
# le meilleur résultat est la requête elle-même (elle fait partie de la base) : on l'écarte de l'affichage
resultats = [n for n in index.classer(chemin_requete)[0] if n != gnd["qimlist"][0] + ".jpg"][:5]

fig, axes = plt.subplots(1, 6, figsize=(20, 4))
axes[0].imshow(cv2.cvtColor(cv2.imread(chemin_requete), cv2.COLOR_BGR2RGB))
axes[0].set_title("Requête")
axes[0].axis("off")
for i, img_name in enumerate(resultats):
    img_res = cv2.imread(os.path.join(dossier_images, img_name))
    if img_res is not None:
        axes[i + 1].imshow(cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB))
        axes[i + 1].set_title(f"Match {i + 1}")
    axes[i + 1].axis("off")
plt.tight_layout()
plt.savefig("top5_resultats.png", dpi=150, bbox_inches="tight")
terminer_figure()

labels = list(resultats_robustesse.keys())
fig, ax = plt.subplots(figsize=(10, 4.5))
x, w = np.arange(len(labels)), 0.38
ax.bar(x - w / 2, [np.mean(v["matches"]) for v in resultats_robustesse.values()], w, label="Bons matchs", color="#3a86ff")
ax.bar(x + w / 2, [np.mean(v["inliers"]) for v in resultats_robustesse.values()], w, label="Inliers RANSAC", color="#ff006e")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("Nombre (moyenne sur 10 requêtes)")
ax.set_title("Robustesse du pipeline SIFT+FLANN+RANSAC")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("robustesse.png", dpi=150, bbox_inches="tight")
terminer_figure()

fig, ax = plt.subplots(figsize=(6, 4))
couleurs = ["#06d6a0", "#ffd166", "#ef476f"]
barres = ax.bar(list(map_res.keys()), list(map_res.values()), color=couleurs)
for b, v in zip(barres, map_res.values()):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
ax.set_ylabel("mAP")
ax.set_title(f"SIFT + FLANN : {N_QUERIES} requêtes, {len(index.noms)} images")
plt.tight_layout()
plt.savefig("comparaison_map.png", dpi=150, bbox_inches="tight")
terminer_figure()

print("\n✅ TOUT EST TERMINÉ ! Les images ont été sauvegardées dans votre dossier.")