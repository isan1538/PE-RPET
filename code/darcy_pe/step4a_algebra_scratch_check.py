import numpy as np
g1=(1-1/np.sqrt(3))/2; g2=(1+1/np.sqrt(3))/2
def H(a,b): return 2*a*b/(a+b)
def LhFV(u,a,h):
    ac=a[1:-1,1:-1]; f=lambda an: H(ac,an)
    axp,axm,ayp,aym=f(a[2:,1:-1]),f(a[:-2,1:-1]),f(a[1:-1,2:]),f(a[1:-1,:-2]); uc=u[1:-1,1:-1]
    d=(axp*(u[2:,1:-1]-uc)-axm*(uc-u[:-2,1:-1])+ayp*(u[1:-1,2:]-uc)-aym*(uc-u[1:-1,:-2]))/h**2
    return -d
def Q1(u,v,a,h,mode="harm"):
    u00,u10,u01,u11=u[:-1,:-1],u[1:,:-1],u[:-1,1:],u[1:,1:]
    v00,v10,v01,v11=v[:-1,:-1],v[1:,:-1],v[:-1,1:],v[1:,1:]
    a00,a10,a01,a11=a[:-1,:-1],a[1:,:-1],a[:-1,1:],a[1:,1:]
    if mode=="harm":
        ax=.5*(H(a00,a10)+H(a01,a11)); ay=.5*(H(a00,a01)+H(a10,a11))
    else:
        ax=ay=(a00+a10+a01+a11)/4
    tot=0
    for e in (g1,g2):
        ux=((1-e)*(u10-u00)+e*(u11-u01))/h; vx=((1-e)*(v10-v00)+e*(v11-v01))/h
        uy=((1-e)*(u01-u00)+e*(u11-u10))/h; vy=((1-e)*(v01-v00)+e*(v11-v10))/h
        tot=tot+0.5*(ax*ux*vx+ay*uy*vy)
    A=(tot*h*h).sum(); B=h*h*((v00+v10+v01+v11)/4).sum()
    return A,B
def FVw(u,v,a,h):
    A=(h*h*v[1:-1,1:-1]*LhFV(u,a,h)).sum(); B=h*h*v[1:-1,1:-1].sum(); return A,B
rng=np.random.default_rng(0)
# 1. exact identity FV-lumped weak == v-weighted strong (random fields)
n=141;h=1/140
u=rng.normal(size=(n,n));a=rng.choice([3.,12.],size=(n,n));v=rng.random((n,n));v[0]=v[-1]=0;v[:,0]=v[:,-1]=0
# face-sum form
def facesum(u,v,a,h):
    s=0
    ax=H(a[1:,:],a[:-1,:]);s+=(ax*(u[1:,:]-u[:-1,:])*(v[1:,:]-v[:-1,:])).sum()
    ay=H(a[:,1:],a[:,:-1]);s+=(ay*(u[:,1:]-u[:,:-1])*(v[:,1:]-v[:,:-1])).sum()
    return s
print("identity: facesum - h^2 sum v Lh u =",facesum(u,v,a,h)-(h*h*v[1:-1,1:-1]*LhFV(u,a,h)).sum()," scale",abs(facesum(u,v,a,h)))
# 2. layered manufactured, interface at dual-cell edge 70.5h (nodes<=70 -> 3, >=71 -> 12), f=1
def layered(n):
    h=1/(n-1); x=np.arange(n)*h; k=(n-1)//2; x0=(k+.5)*h
    al=lambda s: np.where(s<x0,3.,12.)
    s=np.linspace(0,1,2000001); am=al(s); c=np.trapz(s/am,s)/np.trapz(1/am,s)
    # u(x)=int_0^x (c-s)/a ds closed form
    def U(xv):
        xv=np.asarray(xv,float); out=np.zeros_like(xv)
        for i,xx in enumerate(xv):
            m=min(xx,x0); val=(c*m-m*m/2)/3
            if xx>x0: val+=(c*(xx-x0)-(xx*xx-x0*x0)/2)/12
            out[i]=val
        return out
    ux=U(x); a1=np.where(x<x0,3.,12.)
    u=np.repeat(ux[:,None],n,1); a=np.repeat(a1[:,None],n,1)
    return u,a,h,x
for N in (71,141,281):
    u,a,h,x=layered(N); X,Y=np.meshgrid(x,x,indexing="ij"); v=np.sin(np.pi*X)*np.sin(np.pi*Y)
    A,B=Q1(u,v,a,h,"harm"); A2,B2=Q1(u,v,a,h,"arith"); A3,B3=FVw(u,v,a,h)
    print(f"layered N={N}: Q1-harm f={A/B:.6f}  Q1-arith f={A2/B2:.6f}  FVweighted f={A3/B3:.6f}  (exact 1)  B={B:.6f} analytic {4/np.pi**2:.6f}")
# 3. smooth manufactured, a=2+xy
def smooth(n):
    h=1/(n-1); x=np.arange(n)*h; X,Y=np.meshgrid(x,x,indexing="ij"); pi=np.pi
    u=np.sin(pi*X)*np.sin(pi*Y); a=2+X*Y
    f=a*2*pi**2*u-(Y*pi*np.cos(pi*X)*np.sin(pi*Y)+X*pi*np.sin(pi*X)*np.cos(pi*Y))
    v=np.sin(pi*X)*np.sin(pi*Y)
    return u,a,f,v,h,X,Y
prev=None
for N in (71,141,281):
    u,a,f,v,h,X,Y=smooth(N); A,B=Q1(u,v,a,h,"harm"); A3,B3=FVw(u,v,a,h)
    # reference f_v = int f v / int v by fine trapezoid on same nodes (smooth, boundary v=0)
    ref=(f*v).sum()/v.sum()
    print(f"smooth N={N}: Q1 {A/B:.7f} FVw {A3/B3:.7f} ref(trap) {ref:.7f}  errQ1 {abs(A/B-ref):.2e} errFV {abs(A3/B3-ref):.2e}")
