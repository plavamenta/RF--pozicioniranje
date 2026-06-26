import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree
import warnings
warnings.filterwarnings('ignore')

# RANDOM FOREST ZA RSSI POZICIONIRANJE
# na osnovu RSSI vrednosti AP1-AP8 proceniti koordinate (X,Y)

# konstante

RANDOM_SEED  = 22
PIXEL        = 0.1      # 1 piksel = 0.1 m
X_MAX        = 150
Y_MAX        = 70
TEST_SIZE    = 0.2      # 80/20 podela
AP_COLS      = [f'AP{i}' for i in range(1, 9)]
FILL_VAL     = -120  # zamena za nedostajuce RSSI (*)
N_TREES      = 100     # broj stabala u ansamblu
N_SHOW       = 3    # koliko stabala prikazujemo, 3 radi preglednosti

# bela tema sa roze akcentima
PINK        = '#e32d91'
DARK_PINK   = '#b91f72'
LIGHT_PINK  = '#f7cfe4'
VERY_LIGHT  = '#fff4fa'
DARK_TEXT   = '#222222'
MID_TEXT    = '#555555'
GRID_COLOR  = '#dddddd'

np.random.seed(RANDOM_SEED)

# pomocne funkcije

def style_ax(ax):
    ax.set_facecolor('white')
    ax.tick_params(colors=DARK_TEXT)
    ax.grid(True, linestyle='--', alpha=0.35, color=GRID_COLOR)
    for spine in ax.spines.values():
        spine.set_color('#cccccc')
    ax.title.set_color(DARK_TEXT)
    ax.xaxis.label.set_color(DARK_TEXT)
    ax.yaxis.label.set_color(DARK_TEXT)

# euklidska greska po tacki u metrima
def euclidean_errors(y_true, y_pred):
    return np.sqrt(np.sum((np.array(y_true) - np.array(y_pred)) ** 2, axis=1))


# stats stampa
def print_stats(label, errors):
    print(f"\n{'-'*50}")
    print(f"  {label}")
    print(f"{'-'*50}")
    print(f"  RMSE   : {np.sqrt(np.mean(errors**2)):.3f} m")
    print(f"  MEAN   : {np.mean(errors):.3f} m")
    print(f"  STD    : {np.std(errors):.3f} m")
    print(f"  MAX    : {np.max(errors):.3f} m")
    print(f"  P(<3m) : {np.mean(errors < 3)*100:.1f}%")
    print(f"  P(<5m) : {np.mean(errors < 5)*100:.1f}%")
    print(f"  P(<10m): {np.mean(errors < 10)*100:.1f}%")

# ucitavanje i priprema podataka

df = pd.read_excel(r'C:\Users\anaka\OneDrive\Radna površina\stidiranje vol8\spt\projekat\RSSI Database (2).xls', header=None).iloc[1:].reset_index(drop=True)
df.columns = AP_COLS + ['X', 'Y']

# pretvaramo tekstualne podatke iz eksel tabele u numericke, u slucaju da program naidje na * pretvorice je u NaN
for col in AP_COLS + ['X', 'Y']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df[AP_COLS] = df[AP_COLS].fillna(FILL_VAL)
# konverzija koordinata u metre
df['X_m'] = df['X'] * PIXEL
df['Y_m'] = df['Y'] * PIXEL

print(f"Ukupan broj uzoraka : {len(df)}")
print(f"Fill vrednost       : {FILL_VAL} dBm")

# feature engineering, ulaz modela 8 rssi vrednosti + 3 izvedena atributa
def make_features(data):
    rssi         = data[AP_COLS].values.astype(float)
    n_visible    = (rssi > FILL_VAL).sum(axis=1, keepdims=True).astype(float)
    rssi_max     = rssi.max(axis=1, keepdims=True)
    rssi_row_std = np.std(rssi, axis=1, keepdims=True)
    
    return np.hstack([rssi, n_visible, rssi_max, rssi_row_std])

X_all = make_features(df)
y_all = df[['X_m', 'Y_m']].values.astype(float)

FEATURE_NAMES = AP_COLS + ['n_vidljivih', 'rssi_max', 'rssi_std']
print(f"Broj features       : {X_all.shape[1]}")

# podela 80/20, trening/test
X_tr, X_te, y_tr, y_te = train_test_split(
    X_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED
)
print(f"Trening / Test      : {len(X_tr)} / {len(X_te)}")

# prikaz lokacije trening/test podataka
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('white')
style_ax(ax1); style_ax(ax2)

ax1.scatter(y_tr[:, 0], y_tr[:, 1], c=PINK, s=18, alpha=0.75, edgecolors='none')
ax1.set_title(f'Trening skup (80%) | n = {len(X_tr)}', color=PINK, fontsize=14, fontweight='bold', pad=10)
ax1.set_xlabel('X [m]', color=DARK_TEXT); ax1.set_ylabel('Y [m]', color=DARK_TEXT)
ax1.invert_yaxis(); ax1.set_xlim(0, X_MAX); ax1.set_ylim(Y_MAX, 0)

ax2.scatter(y_te[:, 0], y_te[:, 1], c=LIGHT_PINK, s=18, alpha=0.9, edgecolors=PINK, linewidths=0.25)
ax2.set_title(f'Test skup (20%) | n = {len(X_te)}', color=PINK, fontsize=14, fontweight='bold', pad=10)
ax2.set_xlabel('X [m]', color=DARK_TEXT); ax2.set_ylabel('Y [m]', color=DARK_TEXT)
ax2.invert_yaxis(); ax2.set_xlim(0, X_MAX); ax2.set_ylim(Y_MAX, 0)

plt.suptitle('Prikaz lokacija merenja', color=PINK, fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('rf_fig1_lokacije.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Sacuvano: rf_fig1_lokacije.png")

# treniranje random forest modela

print(f"\nTreniranje Random Forest (n_estimators={N_TREES})...")

rf = RandomForestRegressor(
    n_estimators=N_TREES,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',  # kljucni rf parametar -> sqrt(p) feature-a po splitu
    bootstrap=True,           # bootstraping je ukljucen
    random_state=RANDOM_SEED,
    n_jobs=-1
)

# randomForestRegressor direktno podrzava vise izlaza
# pa isti model istovremeno predvidja X i Y koordinatu
rf.fit(X_tr, y_tr)
y_pred = rf.predict(X_te)
errors = euclidean_errors(y_te, y_pred)

print_stats(f"Random Forest (n={N_TREES} stabala)", errors)

# prikaz individualnih stabala
print(f"\nCrtanje prvih {N_SHOW} stabala (max_depth=3 za preglednost)...")

# svako stablo je obuceno na bootstrap uzorku i predvidja X koordinatu
# za pregledan prikaz stabala trenira se manji rf model samo za x koordinatu -> lakzi vizualni prikaz
# glavni rf model trenira za obe koordinate

# ovo sluzi samo da nacrtam 3 mala, pregledna stabla, ne koristi se za finalni model
rf_show = RandomForestRegressor(
    n_estimators=N_SHOW,
    max_depth=3,
    max_features='sqrt',
    bootstrap=True,
    random_state=RANDOM_SEED,
    n_jobs=1
)

# treniramo samo za X koordinatu radi vizualizacije jednog izlaza
rf_show.fit(X_tr, y_tr[:, 0])

fig, axes = plt.subplots(1, N_SHOW, figsize=(N_SHOW * 6, 6))
fig.patch.set_facecolor('white')

for i, (ax, tree) in enumerate(zip(axes, rf_show.estimators_)):
    plot_tree(
        tree,
        feature_names=FEATURE_NAMES,
        filled=True,
        rounded=True,
        fontsize=5,
        ax=ax,
        impurity=False,
        precision=1
    )
    ax.set_title(f'Stablo #{i+1}', color=PINK, fontsize=10, fontweight='bold', pad=8)
    ax.set_facecolor('white')

plt.suptitle(
    f'Prvih {N_SHOW} stabala Random Foresta (max_depth=3, predvidja X koordinatu)',
    color=PINK, fontsize=13, fontweight='bold', y=1.01
)
plt.tight_layout()
plt.savefig('rf_fig2_stabla.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Sacuvano: rf_fig2_stabla.png")

# ilustracija bootstaping-a

print("Crtanje bootstrap ilustracije...")

np.random.seed(RANDOM_SEED)
n_orig   = 12   # originalan skup uzoraka
n_trees_bs = 5  # broj stabala za ilustraciju

fig, axes = plt.subplots(1, n_trees_bs + 1, figsize=(17, 4.5))
fig.patch.set_facecolor('white')

# originalan skup
ax0 = axes[0]
ax0.set_facecolor('#17191d')
ax0.set_xlim(0, 1); ax0.set_ylim(-0.5, n_orig - 0.5)
ax0.set_title('Originalan\nskup (n=12)', color=PINK, fontsize=10, fontweight='bold')
ax0.axis('off')
for j in range(n_orig):
    ax0.text(0.5, j, f'  Uzorak {j+1}', color=PINK, fontsize=9,
             va='center', ha='center',
             bbox=dict(facecolor=VERY_LIGHT, edgecolor=PINK, boxstyle='round,pad=0.3'))

# bootstrap uzorci
colors_bs = [PINK, DARK_PINK, '#c85fa0', '#f06bad', '#9b1b61']
for t in range(n_trees_bs):
    ax = axes[t + 1]
    ax.set_facecolor('#17191d')
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, n_orig - 0.5)
    ax.set_title(f'Bootstrap #{t+1}\n(n=12, sa ponavljanjem)', color=PINK, fontsize=10, fontweight='bold')
    ax.axis('off')
    bs_idx = np.random.choice(n_orig, size=n_orig, replace=True)
    unique_cnt = len(set(bs_idx))
    for j, idx in enumerate(bs_idx):
        ax.text(0.5, j, f'  Uzorak {idx+1}', color=colors_bs[t], fontsize=9,
                va='center', ha='center',
                bbox=dict(facecolor='white', edgecolor=colors_bs[t], boxstyle='round,pad=0.3'))
   

plt.suptitle('Bootstrap uzorkovanje: svako stablo uči na drugačijem uzorku',
             color=PINK, fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('rf_fig3_bootstrap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Sacuvano: rf_fig3_bootstrap.png")

# histogram greske

rmse_val  = np.sqrt(np.mean(errors**2))
mean_val  = np.mean(errors)
std_val   = np.std(errors)

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('white')
style_ax(ax)

ax.hist(errors, bins=30, color=LIGHT_PINK, edgecolor=PINK, alpha=0.9)
ax.axvline(mean_val, color=PINK, linestyle='--', linewidth=2.5,
           label=f'Mean = {mean_val:.2f} m')
ax.axvline(mean_val + std_val, color=DARK_TEXT, linestyle=':', linewidth=1.8,
           label=f'±1σ = {std_val:.2f} m')
ax.axvline(max(0, mean_val - std_val), color=DARK_TEXT, linestyle=':', linewidth=1.8)

info = (f'=== STATISTIKA ===\n'
        f'RMSE  : {rmse_val:.2f} m\n'
        f'MEAN  : {mean_val:.2f} m\n'
        f'STD   : {std_val:.2f} m\n'
        f'MAX   : {np.max(errors):.2f} m\n'
        f'P(<3m): {np.mean(errors < 3)*100:.1f}%\n'
        f'P(<5m): {np.mean(errors < 5)*100:.1f}%\n'
        f'P(<10m): {np.mean(errors < 10)*100:.1f}%')
ax.text(0.97, 0.97, info, transform=ax.transAxes, color=PINK, fontsize=10,
        va='top', ha='right', fontfamily='monospace',
        bbox=dict(facecolor='white', alpha=0.9, edgecolor=PINK, boxstyle='round,pad=0.8'))

ax.set_xlabel('Greska pozicioniranja [m]', color=DARK_TEXT, fontsize=12)
ax.set_ylabel('Broj uzoraka', color=DARK_TEXT, fontsize=12)
ax.set_title(f'Random Forest - raspodela greške pozicioniranja (n={N_TREES} stabala)',
             color=PINK, fontsize=13, fontweight='bold', pad=12)
ax.legend(facecolor='white', labelcolor=DARK_TEXT, fontsize=10)

plt.tight_layout()
plt.savefig('rf_fig4_histogram.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Sacuvano: rf_fig4_histogram.png")


# prostorna mapa greske

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('white')
style_ax(ax)

sc = ax.scatter(y_te[:, 0], y_te[:, 1], c=errors, cmap='RdPu', s=45,
                edgecolors=PINK, linewidths=0.2)
cb = plt.colorbar(sc, ax=ax)
cb.set_label('Greska [m]', color=PINK, fontsize=11)
cb.ax.yaxis.set_tick_params(color=PINK, labelcolor=DARK_TEXT)

ax.set_title('Random Forest - prostorni raspored greške pozicioniranja',
             color=PINK, fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('X [m]', color=DARK_TEXT, fontsize=11)
ax.set_ylabel('Y [m]', color=DARK_TEXT, fontsize=11)
ax.invert_yaxis(); ax.set_xlim(0, X_MAX); ax.set_ylim(Y_MAX, 0)

plt.tight_layout()
plt.savefig('rf_fig5_mapa_greske.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Sacuvano: rf_fig5_mapa_greske.png")

# prikaz vaznosti osobina

importances = rf.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor('white')
style_ax(ax)

bars = ax.bar(
    range(len(importances)),
    importances[sorted_idx],
    color=PINK, edgecolor=DARK_PINK, alpha=0.9
)
ax.set_xticks(range(len(importances)))
ax.set_xticklabels([FEATURE_NAMES[i] for i in sorted_idx],
                   rotation=30, ha='right', color=DARK_TEXT, fontsize=10)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{bar.get_height():.3f}', ha='center', va='bottom',
            color=DARK_TEXT, fontsize=8)
ax.set_ylabel('Relativna važnost osobine', color=DARK_TEXT, fontsize=11)
ax.set_title('Važnost osobina - Random Forest',
             color=PINK, fontsize=13, fontweight='bold', pad=12)

plt.tight_layout()
plt.savefig('rf_fig6_feature_importance.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Sacuvano: rf_fig6_feature_importance.png")

# konvergencija rmse sa brojem stabala

print("\nAnaliza konvergencije RMSE sa brojem stabala...")
tree_counts = list(range(1, N_TREES + 1))
rmse_curve  = []

for n in tree_counts:
    rf_tmp = RandomForestRegressor(
        n_estimators=n, max_depth=12, min_samples_split=4,
        min_samples_leaf=2, max_features='sqrt',
        bootstrap=True, random_state=RANDOM_SEED, n_jobs=-1
    )
    rf_tmp.fit(X_tr, y_tr)
    pred_tmp = rf_tmp.predict(X_te)
    rmse_curve.append(np.sqrt(np.mean(euclidean_errors(y_te, pred_tmp)**2)))

fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor('white')
style_ax(ax)

ax.plot(tree_counts, rmse_curve, color=PINK, linewidth=2.2)
ax.axhline(rmse_curve[-1], color=DARK_TEXT, linestyle='--', linewidth=1.5,
           label=f'Konačni RMSE = {rmse_curve[-1]:.2f} m')
ax.set_xlabel('Broj stabala', color=DARK_TEXT, fontsize=11)
ax.set_ylabel('RMSE [m]', color=DARK_TEXT, fontsize=11)
ax.set_title('Konvergencija RMSE sa porastom broja stabala',
             color=PINK, fontsize=13, fontweight='bold', pad=12)
ax.legend(facecolor='white', labelcolor=DARK_TEXT, fontsize=10)

plt.tight_layout()
plt.savefig('rf_fig7_konvergencija.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("Sacuvano: rf_fig7_konvergencija.png")

# konacni rezime

print(f"""
{'!'*60}
  Finalni rezime - Random Forest
{'!'*60}

  Model             : RandomForestRegressor
  Broj stabala      : {N_TREES}
  Max dubina        : 12
  Max features/split: sqrt (= sqrt(11) ≈ 3)
  Bootstrap         : DA
  Features          : {X_all.shape[1]} (RSSI x8 + n_visible + rssi_max + rssi_std)
  Fill vrednost (*)  : {FILL_VAL} dBm

  Rezultati na test skupu:
    RMSE  = {rmse_val:.3f} m
    MEAN  = {mean_val:.3f} m
    STD   = {std_val:.3f} m
    MAX   = {np.max(errors):.3f} m
    P(<3m): {np.mean(errors < 3)*100:.1f}%
    P(<5m): {np.mean(errors < 5)*100:.1f}%

  Najvaznija osobina: {FEATURE_NAMES[np.argmax(importances)]}
{'!'*60}
""")