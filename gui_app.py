# -*- coding: utf-8 -*-
"""Interface CBIR Oxford5k — version 2.

Design « pierre et encre » : bleu Oxford, pierre claire, filet doré.
Garder ce fichier sous le nom gui_app.py dans le dossier du projet
(à côté de main.py et cbir_core.py), puis lancer : python gui_app.py
"""
import os
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageOps, ImageTk

import cbir_core as core

# ---- palette ---------------------------------------------------------------
FOND = "#EDE9E1"      # poussière de pierre
PAPIER = "#FFFFFF"
ENCRE = "#1B2A33"
DOUX = "#61717A"
BLEU = "#16324F"      # bleu Oxford
OR = "#C39B4A"        # doré de la pierre
BORD = "#D8D2C6"

RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
IMG_W, IMG_H = 300, 205


class CBIRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Système de recherche d'images — Oxford5k")
        self.root.geometry("1500x920")
        self.root.minsize(1150, 760)
        self.root.configure(bg=FOND)

        self.chemin_requete = None
        self.index = None
        self.ok = True
        self.dernier_noms = []
        self.dernier_scores = []
        self._photos = []

        self._construire_interface()
        self.root.after(120, self.charger_base)

    # ------------------------------------------------------------------ interface
    def _construire_interface(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", font=("Segoe UI", 10), fieldbackground=PAPIER, background=FOND)

        # bandeau
        haut = tk.Frame(self.root, bg=BLEU, height=88)
        haut.pack(fill="x")
        haut.pack_propagate(False)
        tk.Label(haut, text="CBIR · Oxford5k", font=("Georgia", 22, "bold"),
                 fg=PAPIER, bg=BLEU).pack(side="left", padx=(28, 16), pady=18)
        tk.Label(haut, text="Recherche d’images par similarité  ·  SIFT + FLANN",
                 font=("Segoe UI", 11), fg="#C8D6E5", bg=BLEU).pack(side="left", pady=20)
        self.lbl_base = tk.Label(haut, text="Chargement de l’index…",
                                 font=("Segoe UI", 10), fg="#E8D9B5", bg=BLEU)
        self.lbl_base.pack(side="right", padx=28)
        tk.Frame(self.root, bg=OR, height=3).pack(fill="x")

        corps = tk.Frame(self.root, bg=FOND)
        corps.pack(fill="both", expand=True)

        # ---------------- colonne gauche ----------------
        gauche = tk.Frame(corps, bg=FOND, width=386)
        gauche.pack(side="left", fill="y", padx=(26, 14), pady=24)
        gauche.pack_propagate(False)

        tk.Label(gauche, text="Image requête", font=("Georgia", 16, "bold"),
                 fg=ENCRE, bg=FOND).pack(anchor="w")

        mat = tk.Frame(gauche, bg=PAPIER, highlightthickness=2,
                       highlightbackground=OR, height=330)
        mat.pack(fill="x", pady=(12, 18))
        mat.pack_propagate(False)
        self.lbl_requete = tk.Label(mat, text="Aucune image sélectionnée",
                                    font=("Segoe UI", 11), fg=DOUX, bg=PAPIER)
        self.lbl_requete.pack(expand=True)

        self._bouton(gauche, "Choisir une image…", self.charger_image, principal=False)
        self.btn_rechercher = self._bouton(gauche, "Lancer la recherche",
                                           self.lancer_recherche, principal=True)
        self.btn_rechercher.config(state=tk.DISABLED)

        mesures = tk.LabelFrame(gauche, text="Mesures", bg=PAPIER, fg=ENCRE,
                                font=("Georgia", 13, "bold"), padx=14, pady=12,
                                highlightthickness=1, highlightbackground=BORD)
        mesures.pack(fill="x", pady=(24, 0))

        self.lbl_temps = self._ligne_mesure(mesures, 0, "Temps de recherche")
        self.lbl_meilleur = self._ligne_mesure(mesures, 1, "Meilleur score")
        self.lbl_images = self._ligne_mesure(mesures, 2, "Images indexées")

        tk.Label(mesures,
                 text="Le score additionne l’inverse de la distance des correspondances validées par FLANN.",
                 font=("Segoe UI", 9), fg=DOUX, bg=PAPIER, wraplength=320,
                 justify="left").grid(row=3, column=0, columnspan=2, sticky="w", pady=(12, 2))

        tk.Label(gauche, text="Cliquez sur une image résultat pour l’agrandir.",
                 font=("Segoe UI", 9), fg=DOUX, bg=FOND).pack(anchor="w", pady=(18, 0))

        # ---------------- colonne droite ----------------
        droite = tk.Frame(corps, bg=FOND)
        droite.pack(side="right", fill="both", expand=True, padx=(14, 26), pady=24)

        entete = tk.Frame(droite, bg=FOND)
        entete.pack(fill="x")
        tk.Label(entete, text="Résultats", font=("Georgia", 16, "bold"),
                 fg=ENCRE, bg=FOND).pack(side="left")
        tk.Label(entete, text="Afficher", font=("Segoe UI", 10),
                 fg=DOUX, bg=FOND).pack(side="right", padx=(0, 8))
        self.combo_topk = ttk.Combobox(entete, values=("5", "10", "15"),
                                       state="readonly", width=4)
        self.combo_topk.set("5")
        self.combo_topk.pack(side="right")
        self.combo_topk.bind("<<ComboboxSelected>>", lambda e: self.afficher_resultats())

        tk.Frame(droite, bg=BORD, height=1).pack(fill="x", pady=(10, 12))

        self.canvas = tk.Canvas(droite, bg=FOND, highlightthickness=0)
        barre = ttk.Scrollbar(droite, orient="vertical", command=self.canvas.yview)
        self.grille = tk.Frame(self.canvas, bg=FOND)
        self.grille.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.grille, anchor="nw")
        self.canvas.configure(yscrollcommand=barre.set)
        barre.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.grille.columnconfigure(0, weight=1)
        self.grille.columnconfigure(1, weight=1)

        self.lbl_vide = tk.Label(self.grille,
                                 text="Choisissez une image, puis lancez la recherche.",
                                 font=("Georgia", 14, "italic"), fg=DOUX, bg=FOND)
        self.lbl_vide.grid(row=0, column=0, columnspan=2, pady=120)

    def _bouton(self, parent, texte, commande, principal):
        bouton = tk.Button(parent, text=texte, command=commande,
                           font=("Segoe UI", 11, "bold"),
                           bg=BLEU if principal else PAPIER,
                           fg=PAPIER if principal else ENCRE,
                           activebackground="#244A6E" if principal else "#F5F1E8",
                           activeforeground=PAPIER if principal else ENCRE,
                           relief="flat", cursor="hand2", bd=0,
                           highlightthickness=1,
                           highlightbackground=BLEU if principal else BORD,
                           pady=10)
        bouton.pack(fill="x", pady=6)
        return bouton

    def _ligne_mesure(self, parent, ligne, titre):
        tk.Label(parent, text=titre, font=("Segoe UI", 10), fg=DOUX,
                 bg=PAPIER).grid(row=ligne, column=0, sticky="w", pady=3)
        valeur = tk.Label(parent, text="—", font=("Segoe UI", 11, "bold"),
                          fg=ENCRE, bg=PAPIER)
        valeur.grid(row=ligne, column=1, sticky="e", pady=3)
        parent.columnconfigure(1, weight=1)
        return valeur

    # ------------------------------------------------------------------ chargement
    def charger_base(self):
        try:
            n = len(core.lister_images())
            if not core.index_existe(core.dossier_index(core.MAX_KP, n)):
                messagebox.showerror("Index introuvable",
                                     "Lancez d’abord main.py pour construire l’index.")
                self.ok = False
                self.root.destroy()
                return
            t0 = time.time()
            self.index = core.charger_index(n)
            self.lbl_base.config(text=f"{len(self.index.noms):,} images · "
                                      f"{len(self.index.des):,} descripteurs")
            self.lbl_images.config(text=f"{len(self.index.noms):,} / {n:,}")
            self.btn_rechercher.config(state=tk.NORMAL)
            print(f"Interface prête en {time.time() - t0:.1f} s")
        except MemoryError as e:
            messagebox.showerror("Mémoire insuffisante", str(e))
            self.ok = False
            self.root.destroy()

    # ------------------------------------------------------------------ actions
    def charger_image(self):
        fichier = filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if not fichier:
            return
        self.chemin_requete = fichier
        img = Image.open(fichier).convert("RGB")
        img = ImageOps.contain(img, (350, 310), method=RESAMPLE)
        self.photo_requete = ImageTk.PhotoImage(img)
        self.lbl_requete.config(image=self.photo_requete, text="")
        self.reinitialiser_resultats()

    def reinitialiser_resultats(self):
        self.dernier_noms, self.dernier_scores = [], []
        for w in self.grille.winfo_children():
            w.destroy()
        self.lbl_vide = tk.Label(self.grille,
                                 text="Choisissez une image, puis lancez la recherche.",
                                 font=("Georgia", 14, "italic"), fg=DOUX, bg=FOND)
        self.lbl_vide.grid(row=0, column=0, columnspan=2, pady=120)
        self.lbl_temps.config(text="—")
        self.lbl_meilleur.config(text="—")
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def lancer_recherche(self):
        if not self.chemin_requete or self.index is None:
            return
        self.btn_rechercher.config(text="Recherche en cours…", state=tk.DISABLED)
        self.root.update_idletasks()
        t0 = time.time()
        noms, scores = self.index.classer(self.chemin_requete)
        temps = time.time() - t0
        self.btn_rechercher.config(text="Lancer la recherche", state=tk.NORMAL)
        self.dernier_noms, self.dernier_scores = noms, scores
        self.lbl_temps.config(text=f"{temps:.3f} s")
        self.lbl_meilleur.config(text=f"{float(scores[0]):.1f}" if len(scores) else "—")
        self.afficher_resultats()

    def afficher_resultats(self):
        if not self.dernier_noms:
            return
        for w in self.grille.winfo_children():
            w.destroy()
        self._photos.clear()
        self.canvas.yview_moveto(0)

        k = int(self.combo_topk.get())
        noms = self.dernier_noms[:k]
        scores = [float(s) for s in self.dernier_scores[:k]]
        maximum = max(scores) if scores and max(scores) > 0 else 1.0

        for i, (nom, score) in enumerate(zip(noms, scores)):
            self._creer_carte(self.grille, i // 2, i % 2, i + 1, nom, score, maximum)

        self.grille.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self._lier_molette(self.grille)

    def _creer_carte(self, parent, ligne, colonne, rang, nom, score, maximum):
        carte = tk.Frame(parent, bg=PAPIER, highlightthickness=1,
                         highlightbackground=OR if rang == 1 else BORD)
        carte.grid(row=ligne, column=colonne, padx=12, pady=12, sticky="n")

        if rang == 1:
            tk.Frame(carte, bg=OR, height=4).pack(fill="x")

        conteneur = tk.Frame(carte, bg=PAPIER)
        conteneur.pack(padx=14, pady=(12, 6))
        chemin = os.path.join(core.DOSSIER_IMAGES, nom)
        if os.path.exists(chemin):
            photo = self._photo(chemin, (IMG_W, IMG_H))
            lbl = tk.Label(conteneur, image=photo, bg=PAPIER, cursor="hand2")
            lbl.pack()
            lbl.bind("<Button-1>", lambda e, n=nom: self.afficher_grand(n))
            tk.Label(conteneur, text=str(rang), bg=BLEU if rang != 1 else OR,
                     fg=PAPIER, font=("Georgia", 12, "bold"), width=3).place(x=6, y=6)

        ligne_score = tk.Frame(carte, bg=PAPIER)
        ligne_score.pack(fill="x", padx=14, pady=(2, 4))
        tk.Label(ligne_score, text=f"Score {score:.1f}", font=("Segoe UI", 11, "bold"),
                 fg=ENCRE, bg=PAPIER).pack(side="left")
        if rang == 1:
            tk.Label(ligne_score, text="meilleur résultat", font=("Segoe UI", 9),
                     fg="#8A6A1F", bg=PAPIER).pack(side="left", padx=8)

        barre = tk.Canvas(carte, width=272, height=6, bg="#E7E2D8", highlightthickness=0)
        barre.pack(padx=14, pady=(0, 6))
        largeur = int(272 * min(score / maximum, 1.0))
        barre.create_rectangle(0, 0, largeur, 6, fill=OR if rang == 1 else BLEU, outline="")

        court = nom if len(nom) <= 36 else "…" + nom[-35:]
        tk.Label(carte, text=court, font=("Segoe UI", 9), fg=DOUX, bg=PAPIER).pack(
            anchor="w", padx=14, pady=(0, 12))

    def _photo(self, chemin, taille):
        img = Image.open(chemin).convert("RGB")
        img = ImageOps.contain(img, taille, method=RESAMPLE)
        photo = ImageTk.PhotoImage(img)
        self._photos.append(photo)   # indispensable : Tkinter ne garde pas de référence
        return photo

    def _lier_molette(self, widget):
        widget.bind("<MouseWheel>", self._molette)
        for enfant in widget.winfo_children():
            self._lier_molette(enfant)

    def _molette(self, event):
        self.canvas.yview_scroll(-1 * (event.delta // 120), "units")

    def afficher_grand(self, nom):
        chemin = os.path.join(core.DOSSIER_IMAGES, nom)
        if not os.path.exists(chemin):
            return
        fenetre = tk.Toplevel(self.root)
        fenetre.title(nom)
        fenetre.geometry("940x720")
        fenetre.configure(bg=FOND)
        img = Image.open(chemin).convert("RGB")
        img = ImageOps.contain(img, (880, 610), method=RESAMPLE)
        photo = ImageTk.PhotoImage(img)
        lbl = tk.Label(fenetre, image=photo, bg=FOND)
        lbl.image = photo
        lbl.pack(expand=True, pady=(14, 6))
        tk.Button(fenetre, text="Fermer", command=fenetre.destroy,
                  font=("Segoe UI", 10, "bold"), bg=BLEU, fg=PAPIER,
                  relief="flat", cursor="hand2", pady=6, padx=18).pack(pady=(0, 14))
        fenetre.bind("<Escape>", lambda e: fenetre.destroy())


if __name__ == "__main__":
    racine = tk.Tk()
    app = CBIRApp(racine)
    if app.ok:
        racine.mainloop()