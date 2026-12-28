"""Fig. 1: processing pipeline of the four feature sets"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family'] = 'Times New Roman'
fig, ax = plt.subplots(figsize=(7.16, 3.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis('off')
G, O, B, N, R = '#EDEDED', '#FBE9D8', '#DCE7F5', '#E8EDF7', '#E2F0DF'
def box(x, y, w, h, t, c, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.9', fc=c, ec='#444444', lw=1)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, linespacing=1.15)
def arr(*p):
    for a, b in zip(p[:-2], p[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], color='#444444', lw=1.1, solid_capstyle='round')
    ax.annotate('', p[-1], p[-2], arrowprops=dict(arrowstyle='->', color='#444444', lw=1.1, shrinkA=0, shrinkB=1))
box(0, 28, 13, 11, 'Published data\n21,952 images', N); box(0, 11, 13, 12, 'Remove 1,090\nimages with\nconflicting\nlabels', N, 7.5)
arr((6.5, 28), (6.5, 23))
box(17.5, 11, 12, 12, 'Cleaned data\n20,862 RGB\nimages', N); arr((13, 17), (17.5, 17))
box(35, 43, 19, 8.5, 'Whole image', G); box(35, 28, 19, 10, 'Greyscale Otsu\nregion C', B); box(35, 9, 19, 12, 'Relative depth map\n(Depth Anything V2),\nOtsu near region D', O)
for y in (47, 33, 17):
    arr((29.5, 17), (32.2, 17), (32.2, y), (35, y)) if y != 17 else arr((29.5, 17), (35, 17))
box(59, 28, 13, 10, 'Greyscale\nmask*', B); box(59, 9, 13, 12, 'Depth mask*:\nD ∩ C if they\noverlap, else D', O); arr((54, 33), (59, 33)); arr((54, 15), (59, 15))
arr((56.5, 33), (56.5, 19), (59, 19)); ax.plot(56.5, 33, 'o', color='#444444', ms=2.5)
F = [(43, 8.5, '1) Baseline: 29 features\n(shape from Otsu contour)', G, '#555555'), (28.5, 9, '2) Greyscale mask:\n29 features', B, 0), (14.5, 9, '3) Depth mask:\n29 features', O, 0), (0.5, 9, '4) Depth mask + 3D:\n29 + 13 = 42 features', O, 0)]
for y, h, t, c, _ in F: box(77, y, 22.5, h, t, c)
arr((54, 47.25), (77, 47.25)); arr((72, 33), (77, 33)); arr((72, 17.5), (77, 17.5)); arr((74.5, 17.5), (74.5, 5), (77, 5)); ax.plot(74.5, 17.5, 'o', color='#444444', ms=2.5)
box(17.5, 0, 54.5, 5.2, 'All feature sets: same grouped folds → standardise → classifier', R)
ax.text(74.8, 40.4, '*or the whole image if the mask is unreliable (Section III-D)', ha='right', va='center', fontsize=6.6, style='italic')
fig.savefig('outputs/revision2/figures/fig1_pipeline.png', dpi=450, bbox_inches='tight', pad_inches=0.03); fig.savefig('outputs/revision2/figures/fig1_pipeline.pdf', bbox_inches='tight', pad_inches=0.03)
