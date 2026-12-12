from base import *
# t impact, x,y, radius, color arrangement, air time
shells=[(149.06,267,158,122,0,3.38),(152.48,421,163,86,2,2.93),(153.25,170,135,83,1,3.2),(155.5,305,166,101,0,3.3),(158.04,220,135,132,4,3.4),(159.59,427,187,89,2,2.6),(162.56,188,157,102,1,3.25),(163.92,408,145,118,3,3.34),(166.81,316,152,124,2,3.8),(168.27,100,196,60,0,2.71),(168.62,519,113,69,0,2.8),(169.78,224,130,93,4,3.33),(170.25,406,178,87,1,3.04),(172.98,301,161,146,5,4.85)]
def face(T):
 return .025+sum((.82*gauss((T-t-.12)/.28)+.46*gauss((T-t-.68)/.72)) for t,*_ in shells)
# blue, green, red
gold=[.18,.63,1];red=[.11,.11,1];mint=[.86,1,.18];blue=[1,.57,.24];rose=[.5,.11,1];sil=[1,.95,.79];pink=[.74,.53,1];orange=[.10,.39,1]
colors=[(gold,red),(blue,gold),(rose,mint),(mint,orange),(red,sil),(gold,gold)]
@functools.lru_cache(maxsize=24)
def particles(index):
 t,X,Y,R,kind,lifetime=shells[index]
 n=round(R*(2.29 if kind==5 else 1.7))
 rng=np.random.default_rng(index*9823+271)
 n2=round(n*.37);size=n+n2
 def sphere(n):
  z=np.linspace(-1,1,n)
  ph=np.arange(n)*pi*(3-sqrt(5))+rng.uniform(0,2*pi)+rng.normal(size=n)*.021
  return np.stack((np.sqrt(1-z*z)*np.cos(ph),np.sqrt(1-z*z)*np.sin(ph),z),axis=-1)
 v=np.concatenate([sphere(n),sphere(n2)*.54])
 v*=rng.uniform(.92,1.065,(size,1))
 b,o=colors[kind];c=np.array([b]*n+[o]*n2)
 e=np.array(([sil if kind!=5 else [0.34,0.77,1]]*n+[gold]*n2) if kind in [0,1,5] else ([pink]*n+[sil]*n2))
 return v,c,e,rng.uniform(.66,1.09,size)*lifetime,rng.uniform(.65,1.46,size),rng.uniform(0,2*pi,size)
def pos(v,a,x,y,R,kind):
 f=(1.14 if kind==5 else 1.096)*(1-np.exp(-a*(1.23 if kind==5 else 1.68)))
 d=1/(1-.115*v[...,2]*f)
 px=x+(R*v[...,0]*f+2.46*a*a)*d
 py=y+(R*v[...,1]*f+(.088 if kind==5 else .077)*R*a*a-8.8*a)*d
 return px,py
def draw(im,S,T):
 h,w=im.shape[:2]
 fg=np.zeros(im.shape,'f');rng=np.random.default_rng(round(T*24))
 for idx,(t,x,y,R,kind,life) in enumerate(shells):
  a=T-t
  if a<-1.62 or a>life*1.1:continue
  if a<0:
   u=np.linspace(0,.365,56);v=1+(a-u)/1.62
   X=x+15*np.sin(v*3.13)+rng.normal(size=len(u))*u*5
   Y=321-(321-y)*(1.67*v-.67*v*v)
   k=(Y<319)*np.exp(-u*9)*rng.uniform(.55,1.23,len(u))
   dots(fg,np.column_stack((X*S,Y*S,S*(1.66-1.2*u),122*k,258*k,360*k)))
   dots(fg,[[X[0]*S,Y[0]*S,5*S,67,140,215]])
   continue
  v,c,e,L,p,ph=particles(idx)
  if a<.5:
   f=exp(-9*a)
   dots(fg,[[x*S,y*S,S*(24+54*a),530*f,1164*f,1948*f],[x*S,y*S,S*R*1.12,56*f,99*f,158*f]])
  n=len(L)
  # drag, incandescence, fading tips, gravity and parallax
  trail=.43 if kind!=5 else .88
  count=round(21+33*exp(-a*3)+(19 if kind==5 else 0))
  j=np.arange(count)[:,None]/count
  elapsed=a-j*min(a,trail*(1+.39*a))
  tw=.39+.61*np.sin(17*a+ph*41)**2
  tail=(np.minimum(1,np.maximum(0,(L-elapsed)*1.85))**1.3)
  f=tail*p*tw
  weight=(np.exp(-j*3.62)*(.21+.96*exp(-a*1.36)))*(1+(.57 if kind==5 else 0))
  flick=rng.uniform(.33,1.32,(count,n))
  heat=np.maximum(0,1-elapsed/.57)
  col=c+(1-c)*heat[...,None]*.48
  q=np.clip(3.5*(elapsed/L-.37),0,1)[...,None]
  col=col*(1-q)+e*q
  val=f*weight*flick
  val[0,:]=f[0,:]*1.37;val[1,:]+=.53*f[1,:]
  # gold falling embers
  px,py=pos(v,elapsed,x,y,R,kind)
  if kind==5:
   px+=j*rng.normal(size=px.shape)*2
   py+=j*rng.normal(size=py.shape)*2
   val*=np.where(flick>.88,1.9,.4)
  val*=np.clip((319-py)/21,0,1)
  rad=S*(.91+.63*weight+.23*flick)
  rad[0]=S*(1.75+.45*p)
  dots(fg,np.concatenate([np.stack((S*px,S*py,rad),axis=2),col*(val*338)[...,None]],axis=-1).reshape(-1,6))
  stars0=(np.sin(34.9*a+ph*32)>.91)*tail[0,:]*np.clip((313-py[0])/12,0,1)
  dots(fg,np.column_stack([px[0]*S,py[0]*S,S*(2.8+1.9*p),stars0*122,stars0*177,stars0*210]))
  if a>.39:
   # tiny crackling fragments
   k=rng.uniform(0,.9,(7,n));aa=np.maximum(.01,a-k)
   X,Y=pos(v,aa,x,y,R,kind)
   X+=rng.normal(size=k.shape)*k*3;Y+=12*k*k
   B=np.clip((L-a)*1.48,0,1)*rng.uniform(.1,1.35,k.shape)*np.exp(-k*1.65)*(Y<312)
   dots(fg,np.stack([X*S,Y*S,np.full_like(k,S*.96),B*93,B*185,B*240],axis=-1).reshape(-1,6))
 # lens diffusion, glow over the sky and rooftop silhouettes
 fg=cv.GaussianBlur(fg,(3,3),.57)
 a=cv.resize(fg,(w//4,h//4),interpolation=cv.INTER_AREA)
 b=cv.resize(a,(w//16,h//16),interpolation=cv.INTER_AREA)
 g=cv.GaussianBlur(a,(0,0),1.69)*1.37
 g+=cv.resize(blur(b,2.49)*.98+blur(b,6.7)*.53,(w//4,h//4))
 fg+=cv.resize(g,(w,h))
 addGlow(im,fg)
