# Uso: python3 mejorar_foto.py foto-grupal-original.jpg foto-grupal-mejorada.jpg clarity=0.24 shadows=0.34 vignette=0.07 skinsoft=0.45
"""Retoque fotografico profesional (no generativo) de la foto grupal.

Pasos: reduccion de ruido de color -> sombras/luces locales -> claridad
(contraste local) -> curva tonal en S -> balance de blancos calido suave ->
vibrance con proteccion de piel -> enfoque fino de luminancia -> vineta suave.
"""
import sys
import cv2
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
P = dict(
    shadows=0.30,     # levantar sombras
    highlights=0.22,  # recuperar luces
    clarity=0.28,     # contraste local de medio radio
    contrast=0.16,    # fuerza de la curva S
    black=1.2,        # punto negro (L*)
    white=99.2,       # punto blanco (L*)
    warmth=1.6,       # desplazamiento b* (calidez)
    tint=0.3,         # desplazamiento a*
    vibrance=0.32,
    saturation=0.04,
    sharpen=0.85,
    vignette=0.10,
)
for kv in sys.argv[3:]:
    k, v = kv.split("=")
    P[k] = float(v)


def box(x, r):
    return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided(I, p, r, eps):
    """Filtro guiado (He et al.) en escala de grises: suaviza sin halos."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def smooth(x0, x1, x):
    t = np.clip((x - x0) / (x1 - x0), 0, 1)
    return t * t * (3 - 2 * t)


pil = Image.open(src)
exif = pil.info.get("exif")
icc = pil.info.get("icc_profile")
bgr = cv2.imread(src, cv2.IMREAD_COLOR)
h, w = bgr.shape[:2]
scale = max(h, w) / 5184.0

# 1) Reduccion de ruido: suave en luminancia, mas fuerte en color.
bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h=2, hColor=5,
                                      templateWindowSize=7, searchWindowSize=21)

lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
L, A, B = cv2.split(lab)  # L 0..100, A/B ~ -128..127
Ln = L / 100.0

# Mascara de piel (para proteger rostros de claridad/saturacion excesivas).
ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
Cr, Cb = ycc[..., 1], ycc[..., 2]
skin = ((Cr > 135) & (Cr < 175) & (Cb > 85) & (Cb < 130)).astype(np.float32)
skin = cv2.GaussianBlur(skin, (0, 0), 6 * scale)

# 2) Sombras / luces locales sobre una base suavizada con filtro guiado.
r_base = int(60 * scale)
base = guided(Ln, Ln, r_base, 0.01)
sh_w = 1 - smooth(0.05, 0.55, base)
hi_w = smooth(0.60, 0.98, base)
Ln = Ln + P["shadows"] * 0.22 * sh_w * (1 - Ln) ** 1.5 \
        - P["highlights"] * 0.20 * hi_w * Ln ** 1.5

# 3) Claridad: realza contraste de medio radio, menos en piel y extremos.
r_cl = int(28 * scale)
base_cl = guided(Ln, Ln, r_cl, 0.004)
detail = Ln - base_cl
# umbral suave: no amplificar manchas de baja amplitud (ruido/compresion)
cl_thr = 0.010
detail = np.sign(detail) * np.maximum(np.abs(detail) - cl_thr, 0)
mid = 1 - np.abs(2 * base_cl - 1) ** 2
cl_amt = P["clarity"] * mid * (1 - 0.85 * skin)
Ln = Ln + cl_amt * detail * 2.2

# 4) Puntos negro/blanco y curva S suave (contraste global).
Ln = (Ln - P["black"] / 100) / ((P["white"] - P["black"]) / 100)
Ln = np.clip(Ln, 0, 1)
k = P["contrast"]
s = Ln + k * np.sin(2 * np.pi * Ln) * (-1 / (2 * np.pi)) * 2.0  # S centrada en 0.5
Ln = np.clip(Ln + (s - Ln) * (1 - 0.5 * skin), 0, 1)  # curva mas suave en piel

# 5) Balance de blancos: neutralizar dominante leve y calentar un poco.
A = A + P["tint"]
B = B + P["warmth"] * (0.5 + 0.5 * Ln)

# 6) Vibrance (mas en colores apagados, menos en piel) + saturacion global.
C = np.sqrt(A * A + B * B)
vib = 1 + P["vibrance"] * (1 - np.clip(C / 60.0, 0, 1)) * (1 - 0.65 * skin)
sat = (1 + P["saturation"]) * vib
# evitar teñir negros y blancos profundos
sat = 1 + (sat - 1) * smooth(0.02, 0.12, Ln) * (1 - smooth(0.92, 1.0, Ln))
A, B = A * sat, B * sat

# 6b) Suavizado de piel ligero y natural (preserva bordes: ojos, cejas, dientes).
r_sk = max(2, int(7 * scale))
sk = guided(Ln.astype(np.float32), Ln.astype(np.float32), r_sk, 0.0006)
Ln = Ln + (sk - Ln) * P.get("skinsoft", 0.4) * skin

# 7) Enfoque fino (unsharp mask de luminancia con umbral anti-ruido).
blur = cv2.GaussianBlur(Ln, (0, 0), 1.1 * scale)
d = Ln - blur
thr = 0.007
d = np.sign(d) * np.maximum(np.abs(d) - thr, 0)
edge = cv2.GaussianBlur(np.abs(Ln - cv2.GaussianBlur(Ln, (0, 0), 2.5 * scale)), (0, 0), 2)
edge = smooth(0.006, 0.035, edge)
Ln = Ln + P["sharpen"] * d * (0.25 + 0.75 * edge) * (1 - 0.65 * skin) * 1.6

# 8) Vineta suave para centrar la mirada en el grupo.
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
rr = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h * 0.52) / (h / 2)) ** 2) / np.sqrt(2)
vig = 1 - P["vignette"] * smooth(0.45, 1.05, rr) * (1 - 0.8 * skin)
Ln = Ln * vig

L = np.clip(Ln, 0, 1) * 100
out = cv2.cvtColor(cv2.merge([x.astype(np.float32) for x in (L, A, B)]), cv2.COLOR_LAB2BGR)
out = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)

res = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
kw = dict(quality=95, subsampling=0, optimize=True)
if exif:
    kw["exif"] = exif
if icc:
    kw["icc_profile"] = icc
res.save(dst, "JPEG", **kw)
print("ok", dst, P)
