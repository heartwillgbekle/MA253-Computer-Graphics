from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
out=Path(__file__).resolve().parent
P=np.array([[0,1,1,0,0,1,1,0],[0,0,1,1,0,0,1,1],[0,0,0,0,1,1,1,1]],float)
edges=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
a,b=np.deg2rad([30,45]); S=np.diag([2,1,1.5]); Rx=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]]); Ry=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]]); D=np.eye(3)[:2]; A=Ry@Rx@S; M=D@A
k=np.array([-np.sqrt(3),np.sqrt(3),2]); assert np.allclose(M@k,0)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','font.family':'DejaVu Sans'})
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.15)
    fig.savefig(out/(name+'.svg'),bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
def screen(ax,p,title):
    for i,j in edges: ax.plot(*p[:,[i,j]],color='#264e73',lw=1.6)
    ax.scatter(*p,s=16,color='#264e73',zorder=3)
    ax.scatter(*p[:,6],s=48,color='#b35c18',zorder=4)
    ax.annotate('$V_7$',p[:,6],xytext=(6,6),textcoords='offset points',color='#91440f')
    ax.set(title=title,xlabel='Screen x',ylabel='Screen y',xlim=(-.3,3.15),ylim=(-1.05,1.5),aspect='equal'); ax.xaxis.set_major_locator(MultipleLocator(.5)); ax.yaxis.set_major_locator(MultipleLocator(.5)); ax.grid(alpha=.18); ax.axhline(0,color='.65',lw=.7);ax.axvline(0,color='.65',lw=.7)
fig=plt.figure(figsize=(6,4.6),layout='constrained'); ax=fig.add_subplot(projection='3d')
for i,j in edges: ax.plot(*P[:,[i,j]],color='#264e73',lw=1.8)
ax.scatter(*P,color='#264e73',s=18,depthshade=False);ax.scatter(*P[:,6],color='#b35c18',s=45,depthshade=False)
for i,v in enumerate(P.T): ax.text(*(v+np.array([.035,.035,.035])),f'$V_{i+1}$',fontsize=11)
ax.set(xlabel='x',ylabel='y',zlabel='z',xticks=[0,1],yticks=[0,1],zticks=[0,1],xlim=(-.12,1.18),ylim=(-.12,1.18),zlim=(-.12,1.18)); ax.set_box_aspect([1,1,1]); ax.view_init(elev=23,azim=-55);save(fig,'01_cube_model')
fig,axs=plt.subplots(2,2,figsize=(9,6.6),layout='constrained')
for ax,p,t in zip(axs.flat,[D@P,D@S@P,D@Rx@S@P,M@P],['(a) Original: $DP$','(b) Scaled: $DSP$','(c) First rotation: $DR_xSP$','(d) Final: $DR_yR_xSP$']):screen(ax,p,t)
save(fig,'02_transformation_stages')
fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained');screen(axs[0],M@P,'(a) x then y: $DR_yR_xSP$');screen(axs[1],D@Rx@Ry@S@P,'(b) y then x: $DR_xR_ySP$');save(fig,'03_rotation_order')
# Use transformed coordinates, where the kernel direction becomes parallel to z.
u=np.ones(3); w=u+k; au=A@u; aw=A@w; q=D@au; assert np.allclose(D@aw,q)
fig=plt.figure(figsize=(9,4.1),layout='constrained');ax=fig.add_subplot(121,projection='3d');xx,yy=np.meshgrid(np.linspace(0,3.5,2),np.linspace(-1,1.1,2));ax.plot_surface(xx,yy,np.zeros_like(xx),alpha=.15,color='#264e73');ax.plot([q[0],q[0]],[q[1],q[1]],[au[2],aw[2]],ls='--',color='#b35c18',lw=2);ax.scatter(*au,color='#264e73',s=35);ax.scatter(*aw,color='#b35c18',s=35);ax.scatter(q[0],q[1],0,marker='x',color='black',s=50);ax.text(*(au+np.array([.08,.05,-.22])),'$Au$');ax.text(*(aw+np.array([.08,.05,.1])),'$Aw$');ax.set(xlabel='x',ylabel='y',zlabel='z',title='(a) After scaling and rotation',xlim=(0,3.6),ylim=(-1,1.1),zlim=(-.6,5.6));ax.set_box_aspect([3.6,2.1,6.2]);ax.view_init(18,-62)
ax=fig.add_subplot(122);ax.scatter(*q,s=130,facecolors='none',edgecolors='#b35c18',lw=2);ax.scatter(*q,s=32,color='#264e73');ax.annotate('$Mu=Mw$\n$(2.686,\ 0.116)$',q,xytext=(-12,22),textcoords='offset points',ha='right');ax.set(title='(b) Identical screen position',xlabel='Screen x',ylabel='Screen y',xlim=(0,3.5),ylim=(-1,1.1),aspect='equal');ax.grid(alpha=.2);save(fig,'04_kernel_information_loss')
