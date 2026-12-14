"""MA 253: wireframe transformations and orthographic projection.
Method adapted from Anton & Rorres, Section 10.9, pp. 595–600;
plane projection background: Bretscher, Section 2.2, p. 65.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Columns are vertices V1 through V8.
P = np.array([[0, 1, 1, 0, 0, 1, 1, 0],
              [0, 0, 1, 1, 0, 0, 1, 1],
              [0, 0, 0, 0, 1, 1, 1, 1]], dtype=float)
edges = [(0,1),(1,2),(2,3),(3,0),
         (4,5),(5,6),(6,7),(7,4),
         (0,4),(1,5),(2,6),(3,7)]

S = np.diag([2, 1, 1.5])
theta, phi = np.deg2rad([30, 45])
Rx = np.array([[1,0,0], [0,np.cos(theta),-np.sin(theta)],
               [0,np.sin(theta),np.cos(theta)]])
Ry = np.array([[np.cos(phi),0,np.sin(phi)], [0,1,0],
               [-np.sin(phi),0,np.cos(phi)]])
D = np.array([[1,0,0],[0,1,0]])

Ps = S @ P
Px = Rx @ Ps
Py = Ry @ Px
screen = D @ Py
M = D @ Ry @ Rx @ S
reverse = D @ Rx @ Ry @ S @ P

# Verify the hand-derived results using unrounded values.
k = np.array([-np.sqrt(3), np.sqrt(3), 2])
expected_M = np.array([[np.sqrt(2),np.sqrt(2)/4,3*np.sqrt(6)/8],
                       [0,np.sqrt(3)/2,-3/4]])
assert np.allclose(M, expected_M)
assert np.allclose(screen, M @ P)
assert np.allclose(M @ k, 0)
assert np.allclose(Rx.T @ Rx, np.eye(3))
assert np.allclose(Ry.T @ Ry, np.eye(3))
assert np.linalg.matrix_rank(M) == 2
np.set_printoptions(precision=6, suppress=True)
print('Combined matrix M:\n', M)
print('Screen coordinate matrix:\n', screen)
print('V7 screen coordinates:', screen[:,6])
print('M @ kernel vector:', M @ k)
print('Rank:', np.linalg.matrix_rank(M))
print('Nullity:', M.shape[1] - np.linalg.matrix_rank(M))
print('V7 with reversed rotation order:', reverse[:,6])

# Draw the same edge connectivity after each transformation.
def draw_screen(ax, points, title):
    for i,j in edges:
        ax.plot(points[0,[i,j]], points[1,[i,j]], linewidth=1.5)
    ax.scatter(*points, s=14, zorder=3)
    ax.scatter(*points[:,6], s=38, marker='o', facecolors='none',
               edgecolors='black', zorder=4)
    ax.annotate('V7', points[:,6], xytext=(5,5), textcoords='offset points')
    ax.set(title=title, xlabel='Screen x', ylabel='Screen y',
           xlim=(-0.3,3.1), ylim=(-1.05,1.35))
    ax.set_aspect('equal')
    ax.grid(alpha=0.2)

out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)
fig, axes = plt.subplots(2,2, figsize=(9,6.5), layout='constrained')
for ax, points, title in zip(axes.flat, [D@P,D@Ps,D@Px,screen],
                             ['(a) Original cube','(b) After scaling',
                              '(c) After x rotation','(d) After y rotation']):
    draw_screen(ax, points, title)
fig.savefig(out/'transformation_stages.png', dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1,2, figsize=(9,3.5), layout='constrained')
draw_screen(axes[0], screen, 'x rotation, then y rotation')
draw_screen(axes[1], reverse, 'y rotation, then x rotation')
fig.savefig(out/'rotation_order.png', dpi=300)
plt.close(fig)
print('Saved figures in', out)
