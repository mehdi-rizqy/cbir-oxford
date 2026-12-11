# -*- coding: utf-8 -*-
"""Noyau commun du mini-projet CBIR (Oxford5k) : extraction SIFT, index compact, recherche FLANN, évaluation mAP.

Pourquoi ce fichier : main.py et gui_app.py chargeaient tous deux la base avec liste + np.vstack + astype
(3 copies de la matrice) puis FlannBasedMatcher (1 copie de plus) : plus de 12 Go avec 1500 descripteurs par
image. Ici : un seul tableau float32 préalloué, aucun doublon, index FLANN direct, et un garde-fou RAM.
Réglage principal : MAX_KP (nombre de descripteurs SIFT gardés par image de la base)."""
import json
import os
import pickle

import cv2
import numpy as np
from tqdm import tqdm

DOSSIER_IMAGES = "oxford5k_images"
FICHIER_GT = "gnd_roxford5k.pkl"
ANCIEN_PKL = "oxford_sift_features.pkl"    # ancien format : relu image par image s'il existe (évite de refaire SIFT)

MAX_KP = 300            # descripteurs gardés par image de la base : 300 -> ~2,0 Go ; 500 -> ~3,3 Go (pic)
QUERY_KP = 2000         # descripteurs SIFT (les plus forts) utilisés pour une image requête
RATIO = 0.75            # test du rapport de Lowe
TREES, CHECKS = 4, 50   # paramètres FLANN (kd-tree)
GRAINE = 42
OCTETS_PAR_DESCRIPTEUR = 800    # mémoire réelle de l'index FLANN (mesuré ~760 o ; les descripteurs sont lus depuis le disque)
FRACTION_MIN = 0.15             # en dessous de 15 % des descripteurs, on refuse de continuer


# ------------------------------------------------------------------ mémoire
def ram_disponible_go():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return None


def preparer_descripteurs(dossier, n_desc):
    """Renvoie (descripteurs lus depuis le disque, index d'image) en s'adaptant à la RAM disponible.
    Si la RAM ne suffit pas pour tous les descripteurs, un sous-échantillon aléatoire est utilisé
    (écrit sur disque, sans jamais être chargé en entier) : la recherche reste possible, avec un mAP un peu plus bas."""
    chemin_des = os.path.join(dossier, "descripteurs.npy")
    img = np.load(os.path.join(dossier, "images.npy"))
    besoin = n_desc * OCTETS_PAR_DESCRIPTEUR / 1e9
    dispo = ram_disponible_go()
    if dispo is None:
        print(f"RAM estimée pour l'index : {besoin:.1f} Go  (pip install psutil permet d'adapter l'index à la RAM disponible)")
        return np.load(chemin_des, mmap_mode="r"), img
    print(f"RAM estimée pour l'index : {besoin:.1f} Go  |  RAM disponible : {dispo:.1f} Go")
    if besoin <= 0.8 * dispo:
        return np.load(chemin_des, mmap_mode="r"), img
    f = 0.8 * dispo / besoin
    if f < FRACTION_MIN:
        raise MemoryError(f"RAM disponible trop faible ({dispo:.1f} Go). Fermez des applications (navigateur, Ollama...) puis relancez.")
    m = int(n_desc * f)
    print(f"[!] RAM insuffisante pour tous les descripteurs : l'index est réduit à {f:.0%} "
          f"(~{m / len(set(img.tolist())) :.0f} descripteurs par image). Fermez des applications pour de meilleurs résultats.")
    chemin_sub = os.path.join(dossier, f"sous_ech_{m}.npy")
    chemin_sub_img = os.path.join(dossier, f"sous_ech_{m}_images.npy")
    if not (os.path.exists(chemin_sub) and os.path.exists(chemin_sub_img)):
        for ancien in os.listdir(dossier):
            if ancien.startswith("sous_ech_"):
                os.remove(os.path.join(dossier, ancien))
        lignes = np.sort(np.random.default_rng(GRAINE).choice(n_desc, m, replace=False))
        source = np.load(chemin_des, mmap_mode="r")
        sortie = np.lib.format.open_memmap(chemin_sub, mode="w+", dtype=np.float32, shape=(m, 128))
        for a in range(0, m, 100_000):                       # copie par blocs : peu de RAM
            sortie[a:a + 100_000] = source[lignes[a:a + 100_000]]
        sortie.flush()
        del sortie, source
        np.save(chemin_sub_img, img[lignes])
    return np.load(chemin_sub, mmap_mode="r"), np.load(chemin_sub_img)


# ------------------------------------------------------------------ images et sous-ensembles
def lister_images():
    return sorted(f for f in os.listdir(DOSSIER_IMAGES) if f.lower().endswith(".jpg"))


def selectionner_images(noms, gnd, n_queries, n_total, graine=GRAINE):
    """Sous-ensemble valable pour tests rapides : contient les requêtes évaluées ET tous leurs positifs/junk,
    complété par des images aléatoires jusqu'à n_total. (Garder 500 images au hasard rendrait le mAP faux.)"""
    garder = set()
    for i in range(n_queries):
        garder.add(gnd["qimlist"][i] + ".jpg")
        for cle in ("easy", "hard", "junk"):
            garder.update(gnd["imlist"][j] + ".jpg" for j in gnd["gnd"][i][cle])
    garder &= set(noms)
    reste = [n for n in noms if n not in garder]
    np.random.default_rng(graine).shuffle(reste)
    return sorted(list(garder) + reste[:max(0, n_total - len(garder))])


def dossier_index(max_kp, n_images):
    return f"index_sift_kp{max_kp}_n{n_images}"


def index_existe(dossier):
    return all(os.path.exists(os.path.join(dossier, f)) for f in ("descripteurs.npy", "images.npy", "noms.json", "meta.json"))


# ------------------------------------------------------------------ construction de l'index compact
def construire_index(noms, max_kp=MAX_KP, reutiliser_pkl=True):
    dossier = dossier_index(max_kp, len(noms))
    os.makedirs(dossier, exist_ok=True)
    cap = len(noms) * max_kp
    des_all = np.empty((cap, 128), np.float32)     # un seul tableau préalloué : pas de liste, pas de vstack
    img_all = np.empty(cap, np.int32)
    gardes, pos, noms_set = [], 0, set(noms)

    def ajouter(nom, des):
        nonlocal pos
        n = len(des)
        des_all[pos:pos + n] = des
        img_all[pos:pos + n] = len(gardes)
        gardes.append(nom)
        pos += n

    if reutiliser_pkl and os.path.exists(ANCIEN_PKL):
        print(f"Conversion de {ANCIEN_PKL} (lecture image par image, sous-échantillon aléatoire de {max_kp} points par image)...")
        rng, vus = np.random.default_rng(GRAINE), set()
        with open(ANCIEN_PKL, "rb") as f, tqdm(total=len(noms), desc="Conversion") as bar:
            while True:
                try:
                    nom, des = pickle.load(f)
                except EOFError:
                    break
                if nom not in noms_set or nom in vus or des is None or len(des) == 0:
                    continue
                vus.add(nom)
                if len(des) > max_kp:
                    des = des[np.sort(rng.choice(len(des), max_kp, replace=False))]
                ajouter(nom, des)
                bar.update(1)
    else:
        print(f"Extraction SIFT ({max_kp} points les plus forts par image)...")
        sift = cv2.SIFT_create(nfeatures=max_kp)
        for nom in tqdm(noms, desc="Extraction SIFT"):
            img = cv2.imread(os.path.join(DOSSIER_IMAGES, nom), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            kp, des = sift.detectAndCompute(img, None)
            if des is None or len(des) == 0:
                continue
            if len(des) > max_kp:
                des = des[np.sort(np.argsort([-k.response for k in kp])[:max_kp])]
            ajouter(nom, des)

    if len(gardes) < len(noms):
        print(f"[!] {len(noms) - len(gardes)} image(s) sans descripteurs : absentes de l'index.")
    np.save(os.path.join(dossier, "descripteurs.npy"), des_all[:pos])
    np.save(os.path.join(dossier, "images.npy"), img_all[:pos])
    with open(os.path.join(dossier, "noms.json"), "w", encoding="utf-8") as f:
        json.dump(gardes, f)
    with open(os.path.join(dossier, "meta.json"), "w") as f:
        json.dump({"max_kp": max_kp, "n_images": len(gardes), "n_desc": int(pos)}, f)
    print(f"Index écrit dans {dossier}/ : {len(gardes)} images, {pos:,} descripteurs.")
    del des_all, img_all
    return dossier


# ------------------------------------------------------------------ index de recherche
class IndexSIFT:
    def __init__(self, des, img_idx, noms):
        self.des = np.ascontiguousarray(des, dtype=np.float32)   # tableau lu depuis le disque ; référence conservée par prudence
        self.img_idx = img_idx
        self.noms = noms
        self.sift = cv2.SIFT_create(nfeatures=QUERY_KP)
        self.flann = cv2.flann_Index(self.des, dict(algorithm=1, trees=TREES))
        # FLANN peut renvoyer des distances au carré selon la version : on le détecte et on corrige
        q = self.des[:1] + 0.5
        ii, dd = self.flann.knnSearch(q, 1, params=dict(checks=CHECKS))
        vrai = float(np.linalg.norm(self.des[int(ii[0, 0])] - q[0]))
        self.au_carre = abs(float(dd[0, 0]) - vrai ** 2) < abs(float(dd[0, 0]) - vrai)

    def classer_descripteurs(self, des_req):
        """Classement de TOUTES les images de la base (score = somme de 1/distance des bons appariements)."""
        scores = np.zeros(len(self.noms))
        if des_req is not None and len(des_req) >= 2:
            ii, dd = self.flann.knnSearch(np.float32(des_req), 2, params=dict(checks=CHECKS))
            if self.au_carre:
                dd = np.sqrt(dd)
            ok = dd[:, 0] < RATIO * dd[:, 1]
            scores = np.bincount(self.img_idx[ii[ok, 0]], weights=1.0 / (dd[ok, 0] + 1e-5), minlength=len(self.noms))
        ordre = np.argsort(-scores, kind="stable")
        return [self.noms[i] for i in ordre], scores[ordre]

    def classer(self, chemin_requete):
        img = cv2.imread(chemin_requete, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [], np.array([])
        _, des = self.sift.detectAndCompute(img, None)
        return self.classer_descripteurs(des)


def charger_index(n_images, max_kp=MAX_KP):
    dossier = dossier_index(max_kp, n_images)
    with open(os.path.join(dossier, "meta.json")) as f:
        meta = json.load(f)
    des, img = preparer_descripteurs(dossier, meta["n_desc"])
    with open(os.path.join(dossier, "noms.json"), encoding="utf-8") as f:
        noms = json.load(f)
    return IndexSIFT(des, img, noms)


# ------------------------------------------------------------------ évaluation mAP (protocoles Revisited Oxford)
def calculer_ap(ranking_idx, positifs, junk):
    if len(positifs) == 0:
        return np.nan
    hits, k, ap = 0, 0, 0.0
    for i in ranking_idx:
        if i in junk:
            continue
        k += 1
        if i in positifs:
            hits += 1
            ap += hits / k
    return ap / len(positifs)


PROTOCOLES = {   # (positifs, junk) selon revisitop : Easy / Medium / Hard
    "Easy": lambda e, h, j: (e, h | j),
    "Medium": lambda e, h, j: (e | h, j),
    "Hard": lambda e, h, j: (h, e | j),
}


def evaluer_map(index, gnd, n_queries):
    name_to_idx = {n + ".jpg": i for i, n in enumerate(gnd["imlist"])}
    aps = {p: [] for p in PROTOCOLES}
    temps = []
    import time
    for i in tqdm(range(n_queries), desc="Calcul mAP"):
        t0 = time.time()
        noms, _ = index.classer(os.path.join(DOSSIER_IMAGES, gnd["qimlist"][i] + ".jpg"))
        temps.append(time.time() - t0)
        ranking_idx = [name_to_idx[n] for n in noms if n in name_to_idx]
        e, h, j = (set(map(int, gnd["gnd"][i][c])) for c in ("easy", "hard", "junk"))
        for p, f in PROTOCOLES.items():
            pos, junk = f(e, h, j)
            aps[p].append(calculer_ap(ranking_idx, pos, junk))
    return aps, temps