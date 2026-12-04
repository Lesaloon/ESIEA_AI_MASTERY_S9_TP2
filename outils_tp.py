"""Outils fournis pour le TP A2 (données, affichage, juge, exemple jouet). Vous n'avez pas à modifier ce fichier."""
import gzip, urllib.request
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

ICI = Path(__file__).resolve().parent
NOMS = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau", "Sandale", "Chemise", "Basket", "Sac", "Bottine"]
URL_FM = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def appareil():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fashion_mnist():
    d = ICI / "data" / "fashion_mnist"; d.mkdir(parents=True, exist_ok=True)
    f = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]
    for x in f:
        if not (d / f"{x}.gz").exists():
            urllib.request.urlretrieve(URL_FM + x + ".gz", d / f"{x}.gz")
    lire = lambda x, o: np.frombuffer(gzip.open(d / f"{x}.gz").read(), np.uint8, offset=o)
    return (lire(f[0], 16).reshape(-1, 28, 28), lire(f[1], 8), lire(f[2], 16).reshape(-1, 28, 28), lire(f[3], 8))


def vers_tenseur(X):
    """uint8 (n, 28, 28) -> float32 (n, 1, 28, 28) dans [0, 1]"""
    return torch.tensor(np.array(X) / 255.0, dtype=torch.float32).unsqueeze(1)


def mosaique(ims, lignes=None, titre=None, colonnes=None, taille=0.55):
    """ims : tableau (L, C, 28, 28) de valeurs dans [0, 1]."""
    ims = np.asarray(ims); L, C = ims.shape[:2]
    M = np.ones((L * 29, C * 29))
    for i in range(L):
        for j in range(C):
            M[i * 29:i * 29 + 28, j * 29:j * 29 + 28] = 1 - ims[i, j]
    fig, ax = plt.subplots(figsize=(C * taille + 1.2, L * taille + 0.6))
    ax.imshow(M, cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    if lignes is not None:
        ax.set_yticks([i * 29 + 14 for i in range(L)]); ax.set_yticklabels(lignes, fontsize=8); ax.tick_params(length=0)
    if colonnes is not None:
        ax.set_xticks([j * 29 + 14 for j in range(C)]); ax.set_xticklabels(colonnes, fontsize=7, rotation=30)
    if titre:
        ax.set_title(titre, fontsize=10)
    plt.show()


# ---------------------------------------------------------------- le juge
class _Juge(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                               nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU())
        self.tete = nn.Linear(128, 10)

    def forward(self, x):
        return self.tete(self.f(x))


def juge():
    """Classifieur entraîné sur les vraies images de Fashion-MNIST (88 % sur le test)."""
    m = _Juge(); m.load_state_dict(torch.load(ICI / "data" / "juge_fm.pt")); return m.eval()


@torch.no_grad()
def evaluer_generation(images_par_classe, j):
    """images_par_classe : (10, n, 28, 28) dans [0, 1], la ligne k contenant des images DEMANDÉES de la classe k.
    Renvoie la classe reconnue (%) et la diversité (distance moyenne entre images d'une même classe, espace du juge)."""
    acc, div = [], []
    for k, ims in enumerate(images_par_classe):
        x = torch.tensor(np.asarray(ims), dtype=torch.float32).unsqueeze(1)
        acc.append((j(x).argmax(1) == k).float().mean().item())
        f = F.normalize(j.f(x), dim=1)
        div.append((1 - f @ f.T).sum().item() / (len(x) * (len(x) - 1)))
    return {"classe reconnue (%)": round(100 * float(np.mean(acc)), 1), "diversité": round(float(np.mean(div)), 3)}


# ---------------------------------------------------------------- exemple jouet : 8 gaussiennes en anneau
CENTRES = torch.tensor([[2 * np.cos(i * np.pi / 4), 2 * np.sin(i * np.pi / 4)] for i in range(8)], dtype=torch.float32)


def anneau(n):
    """n points tirés autour des 8 centres."""
    return CENTRES[torch.randint(0, 8, (n,))] + 0.05 * torch.randn(n, 2)


def modes_couverts(x):
    """(nombre de modes recevant au moins 2 % des points, % des points à moins de 0,25 d'un mode)."""
    d = torch.cdist(torch.as_tensor(x, dtype=torch.float32), CENTRES); m = d.min(1); ok = m.values < 0.25
    cnt = torch.bincount(m.indices[ok], minlength=8)
    return int((cnt > 0.02 * len(x)).sum()), round(100 * ok.float().mean().item(), 1)
