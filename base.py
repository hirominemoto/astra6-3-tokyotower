import cv2 as cv, numpy as np, math, os, sys, random,ctypes as ct, functools
from math import pi,tau,sin,cos,sqrt,exp,floor
cv.setNumThreads(1)
fx=ct.CDLL('./fx.so')
cf=ct.c_float
def ptr(x):
 assert x.flags['C_CONTIGUOUS']
 return ct.c_void_p(x.ctypes.data)
def over(a,b,m):
 fx.over(ptr(a),ptr(b),ptr(m),m.size)
def ease(x):
 x=min(max(x,0),1)
 return x*x*(3-2*x)
def gauss(x):return exp(-x*x)
def lerp(a,b,x):return a+(b-a)*x
def fade(t,a,b):return ease((t-a)/(b-a))
def xy(x,y):return (round(x),round(y))
def blur(a,s):return cv.GaussianBlur(a,(0,0),s)
def pts(p):return np.int32(np.rint(p))
def line(im,p,q,c,w=1):cv.line(im,xy(*p),xy(*q),c,max(1,round(w)),cv.LINE_AA)
def poly(im,points,c):cv.fillPoly(im,[pts(points)],c,cv.LINE_AA)
def stroke(im,points,c,w=1):cv.polylines(im,[pts(points)],False,c,max(1,round(w)),cv.LINE_AA)
def ell(im,p,ab,c,t=-1,a=0):cv.ellipse(im,xy(*p),xy(*ab),a,0,360,c,t,cv.LINE_AA)
def dots(im,data):
 if len(data)==0:return
 q=np.ascontiguousarray(data,dtype='float32')
 fx.splash(ptr(im),im.shape[1],im.shape[0],ptr(q),len(data))
def addGlow(bg,g):
 fx.glow(ptr(bg),ptr(g),bg.size)
def soft(im,x,y,w,h,amp,color=(.47,.76,1)):
 x=round(x);y=round(y);w=round(w);h=round(h)
 x0=max(0,x-w);y0=max(0,y-h);x1=min(im.shape[1],x+w+1);y1=min(im.shape[0],y+h+1)
 if x1<=x0 or y1<=y0:return
 a=cv.getGaussianKernel(2*w+1,w*.38,cv.CV_32F);b=cv.getGaussianKernel(2*h+1,h*.38,cv.CV_32F)
 z=b[y0-y+h:y1-y+h]@a[x0-x+w:x1-x+w].T
 z*=amp/(a[w,0]*b[h,0])
 sub=im[y0:y1,x0:x1]
 cv.add(sub,cv.merge([z*c for c in color]),dst=sub,dtype=cv.CV_8U)
def flock(im,S,t,x,y,v,size,n=6,seed=4):
 rnd=random.Random(seed);col=(86,72,59)
 for j in range(n):
  # projected banking swifts, primary and secondary wing segments
  depth=rnd.uniform(.6,1.35);f=rnd.uniform(2.7,4);ph=rnd.random()*tau
  x0=(x+t*v*depth+rnd.uniform(-95,70))*S
  y0=(y-depth*2.3*t+rnd.uniform(-21,21)+sin(t*1.5+ph)*6)*S
  k=size*S*depth*(.86+sin(t*.58+ph)*.29)
  if x0<-k*2 or x0>im.shape[1]+k*2:continue
  a=.31+sin(t*tau*f+ph)*(.53+.43*cos(t*2.8+ph));roll=sin(t*2+ph)*.35
  d=1 if v>0 else -1
  def P(u,l,h):return (x0+k*(d*u-.48*l),y0+k*(-h-.15*u+.26*l))
  poly(im,[P(.57,0,0),P(-.62,.09,.02),P(-.41,0,-.08),P(-.65,-.12,-.14),P(.27,0,-.12)],col)
  for s in [1,-1]:
   a0=a+s*roll;h=.56*sin(a0);l=.56*cos(a0)*s;h2=h+.63*sin(a0-.43);l2=l+.63*cos(a0-.43)*s
   poly(im,[P(.18,0,.04),P(.18,l,h),P(-.16,l2,h2),P(-.1,l,h-.12),P(-.19,0,-.09)],col)
def leaves(im,S,t,seed,num=9,bright=False):
 rnd=random.Random(seed)
 for j in range(num):
  z=rnd.uniform(.34,1.15);p=rnd.random()*6
  x=rnd.uniform(-170,700)+t*(42*z)+20*sin(t*2.3+p);y=(rnd.uniform(0,590)+t*z*54+sin(t*2+p)*12)%590-85
  if y>440:continue
  a=t*3.7+p;b=cos(t*4.8+p);sz=z*S*8
  def P(u,v):return (x*S+sz*(u*cos(a)-v*b*sin(a)),y*S+sz*(u*sin(a)+v*b*cos(a)))
  c=(68,161,196) if bright else (66,144,129)
  poly(im,[P(-1,0),P(-.25,.29),P(.24,.32),P(1,.02),P(0,-.33)],c)
  poly(im,[P(-1,0),P(1,.02),P(.15,-.31),P(-.33,-.23)],(60,105,84))
def dust(im,S,t,count,seed):
 rnd=random.Random(seed)
 for n in range(count):
  z=rnd.uniform(.22,1)
  x=(rnd.uniform(0,900)+t*(8+7*z)+sin(1.3*t+n)*4)%900-70
  y=(rnd.uniform(0,515)-t*(7+7*z)+3*cos(1.57*t+1.1*n))%515-43
  a=(sin(t*2.9+n*3.7)+1.08)*33
  if a>12:soft(im,x*S,y*S,max(2,z*3.5*S),max(2,z*3.5*S),a,(.72,.9,1))
def steam(im,S,t,x,y,size,seed,opacity):
 rng=random.Random(seed);g=np.zeros((214,380),np.float32)
 for i in range(110):
  a=(t*rng.uniform(.21,.4)+rng.random())%1;ph=rng.uniform(0,6.28)
  X=(x+size*(rng.gauss(0,.1)+a*.13*sin(a*9+ph*.62)+a*.12*cos(a*11+t)+.16*a))*.5
  Y=(y-size*a)*.5
  r=(.02+.065*a)*size
  if 0<X<380 and 0<Y<214:cv.circle(g,xy(X,Y),round(r),float(opacity*(1-a)*(.52+rng.random())),-1)
 g=blur(g,4);g+=.46*blur(g,8)
 g=cv.convertScaleAbs(g)
 cv.add(im,cv.resize(cv.merge([g,g,g]),(im.shape[1],im.shape[0])),dst=im)
def furin(im,S,t):
 # spherical glass bell, oscillating clapper + twisting paper strip
 th=.16*sin(3.7*t)*(.73+.27*cos(2.2*t))+.08*sin(1.6*t)
 X=441-74*sin(th);Y=113-74*(1-cos(th))
 def P(u,v):return ((X+u*cos(th)-v*sin(th))*S,(Y+v*cos(th)+u*sin(th))*S)
 edge=(164,147,106);hi=(252,255,254)
 line(im,(445*S,0),P(0,-37),edge,1.3*S)
 line(im,(446*S,0),P(1,-37),hi,.5*S)
 ell(im,P(0,-36),(3*S,5*S),edge,round(1.4*S))
 a=im.copy()
 ell(a,P(0,0),(36*S,35*S),(201,202,158))
 cv.addWeighted(a,.15,im,.85,0,im)
 ell(im,P(0,0),(36*S,35*S),edge,round(S*.62))
 cv.ellipse(im,xy(*P(0,0)),xy(34.5*S,34*S),0,161,276,hi,round(1.4*S),cv.LINE_AA)
 ell(im,P(0,30),(18*S,3.8*S),edge,round(S*1.12),math.degrees(th))
 ell(im,P(0,30),(17*S,3*S),hi,round(.5*S),math.degrees(th))
 # handpainted goldfish
 for x,y,k in [(-9,-6,1),(16,11,-.69)]:
  def f(u,v):return P(x+k*u,y+abs(k)*v)
  red=(37,73,220)
  poly(im,[f(-6,0),f(-19,-9),f(-16,-2),f(-17,4),f(-20,7)],red)
  poly(im,[f(-3,0),f(0,-9),f(6,0),f(4,8)],red)
  ell(im,f(0,0),(8*S*abs(k),5.5*S*abs(k)),red)
  ell(im,f(4,-1),(S,S),(39,48,88))
 for u,v,r in [(5,-13,2),(6,-20,1),(20,-11,3),(-20,11,2.6),(-12,15,1.6)]:
  ell(im,P(u,v),(S*r,S*r),hi,1)
 ell(im,P(-21,-19),(6*S,3*S),hi,-1,-47)
 ell(im,P(-27,-11),(1.6*S,2*S),hi)
 cv.ellipse(im,xy(*P(0,0)),xy(33*S,33*S),0,5,45,hi,round(S*2),cv.LINE_AA)
 a=.27*sin(t*5.4+.8)+.06*cos(t*2)
 line(im,P(0,-33),P(-24*a,25),edge,S*.54);ell(im,P(-24*a,25),(3*S,6*S),(97,96,79))
 line(im,P(-24*a,25),P(-55*a,56),edge,S*.71)
 def paper(u,s):
  w=11*cos(1.5*sin(t*3-s*1.45)+s*.6)
  return P(-55*a+u*w+29*s*sin(3.18*t-2.1*s)+5*s,56+89*s-6*s*s*sin(2*t)**2+u*2*sin(t*3.1))
 for j in range(18):
  u=j/18;v=(j+1)/18
  col=(228,231,212) if j<15 else (159,117,72)
  poly(im,[paper(-1,u),paper(1,u),paper(1,v+.005),paper(-1,v+.005)],col)
 for m in range(3):
  stroke(im,[paper(.64*sin(s*16+m),s) for s in np.linspace(.22+m*.12,.55+m*.12,24)],(169,134,85),S*.71)
def cycle(im,S,t):
 # Project an articulated cyclist, solving each knee from its rotating pedal.
 x=-180+326*(t-1.24);y=411
 if x< -170 or x>921:return
 k=.94;K=S*k
 X=round(x*S);Y=round(y*S)
 d=round(167*K);h=round(350*K)
 a=np.zeros((h+round(14*K),2*d,4),np.uint8)
 def P(p):return (d+p[0]*K,h+p[1]*K)
 def L(p,q,c,w=1):line(a,P(p),P(q),c+(255,),w*K)
 def B(ps,c):poly(a,[P(p)for p in ps],c+(255,))
 def E(p,w,b,c,z=-1,u=0):ell(a,P(p),(w*K,b*K),c+(255,),round(K*z) if z>0 else -1,u)
 def chain(ps,c,w):
  for p,q in zip(ps,ps[1:]):L(p,q,c,w)
 ink=(60,48,39);rim=(177,166,139);metal=(202,199,178);green=(108,111,47);tire=(61,51,46)
 ivory=(197,229,246);lite=(217,243,254);shadow=(146,163,168);trous=(83,71,54);dark=(61,50,42);skin=(122,169,209);light=(163,202,242)
 crank=x*k/73; bob=1.4*cos(crank*2)
 for b in [-83,83]:
  for j in range(16):
   p=(b+50*cos(j*pi/8+x/51),-53+50*sin(j*pi/8+x/51))
   L((b,-53),p,(155,147,133),.52)
  E((b,-53),51,51,tire,5.3);E((b,-53),47,47,metal,1.4)
  E((b,-53),4,4,ink)
  chain([(b+57*cos(u),-53+57*sin(u))for u in np.linspace(-3.05,-.49,18)],rim,3)
 def leg(s,c,far):
  p=(-5+25*cos(c),-57+25*sin(c));foot=(p[0]-7,p[1]-9)
  hip=(-32,-162+bob)
  dx,dy=foot[0]-hip[0],foot[1]-hip[1];D=math.hypot(dx,dy);l=sqrt(max(0,55.5**2-D*D/4))
  knee=(hip[0]+dx*.5+dy*l/D,hip[1]+dy*.5-dx*l/D)
  for u,v,r,q in [(hip,knee,17,11),(knee,foot,10,7)]:
   ang=math.atan2(v[1]-u[1],v[0]-u[0])
   def off(p,d):return(p[0]+sin(ang)*d,p[1]-cos(ang)*d)
   B([off(u,-r),off(u,r),off(v,q),off(v,-q)],s);E(u,r,r,s)
   L(off(u,r*.77),off(v,q*.84),(94,83,67) if not far else trous,2)
   L(off(u,-r*.7),off(v,-q*.81),dark,3)
  E(knee,11,11,s);L((knee[0]-9,knee[1]+3),(knee[0]+5,knee[1]+6),dark,2)
  L((p[0]-8,p[1]+2),(p[0]+8,p[1]+2),ink,3)
  u,v=foot;B([(u-8,v-1),(u+6,v-2),(u+19,v+5),(u+19,v+9),(u-10,v+8)],ink)
  L((u-10,v+7),(u+18,v+8),rim,2)
  L((-5,-57),p,rim,3)
 leg(dark,crank+pi,True)
 for ps in [[(-83,-53),(-30,-153),(-5,-57),(-83,-53)],[(-27,-124),(59,-129),(83,-53)], [(-5,-57),(61,-115)]]:
  chain(ps,ink,5);chain(ps,green,3.7);chain([(u,v-1.8)for u,v in ps],metal,.79)
 E((-5,-57),17,17,ink,2)
 chain([(-83,-57),(-7,-72),(5,-68),(10,-55),(-83,-50)],(107,117,125),4)
 chain([(-114,-113),(-51,-113),(-83,-53),(-104,-113)],rim,2)
 L((-114,-114),(-54,-114),ink,3)
 L((-113,-112),(-115,-104),(34,51,196),5)
 E((-31,-154),22,5,ink)
 chain([(57,-132),(51,-170),(63,-181),(48,-182)],rim,4)
 L((43,-182),(58,-182),ink,5)
 # front basket
 B([(72,-129),(66,-166),(125,-166),(115,-130)],(125,129,116))
 for i in range(9):L((68+7*i,-165),(73+5*i,-130),rim,1)
 for i in range(6):L((70,-161+6*i),(119,-161+6*i),rim,.9)
 chain([(72,-129),(66,-166),(125,-166),(115,-130),(72,-129)],ink,2)
 leg(trous,crank,False)
 def M(u,v):return (u+sin(.5*crank)*.6,v+bob)
 def shirt(ps,c):B([M(*p)for p in ps],c)
 # commuter with white short-sleeved shirt
 shirt([(-50,-159),(-52,-179),(-48,-207),(-36,-236),(-24,-243),(-5,-242),(9,-226),(4,-197),(-13,-169),(-11,-155)],ivory)
 shirt([(-50,-159),(-52,-179),(-38,-228),(-34,-180),(-28,-171),(-10,-163),(-11,-155)],shadow)
 for p,q in [((-48,-179),(-28,-172)),((-34,-199),(-7,-183)),((-48,-189),(-34,-186)),((-25,-167),(-12,-163))]:L(M(*p),M(*q),shadow,1.25)
 shirt([(-43,-227),(-37,-238),(-25,-243),(-5,-242),(5,-233),(-19,-232)],lite)
 shirt([(-26,-245),(-21,-268),(1,-266),(-3,-238)],skin)
 E(M(-6,-266),18,22,light,-1,-9)
 shirt([(6,-276),(11,-271),(15,-263),(11,-262),(10,-251),(5,-245),(-7,-250),(-14,-269)],light)
 shirt([(-24,-252),(-29,-266),(-26,-282),(-15,-290),(1,-291),(14,-285),(18,-278),(4,-278),(-3,-267),(-13,-259),(-15,-249)],dark)
 L(M(-25,-277),M(-15,-286),(92,91,83),2);L(M(-11,-287),M(4,-287),(96,104,111),1.7)
 E(M(-9,-263),4,6,skin);L(M(-7,-267),M(11,-267),ink,1.3)
 E(M(8,-264),4,4,ink,1.2);L(M(10,-256),M(5,-255),ink,.78)
 shirt([(-22,-250),(-2,-240),(-4,-230),(-30,-242)],lite)
 # shoulder bag
 L(M(-11,-237),M(-49,-185),dark,5);E(M(-51,-190),16,24,trous,-1,12)
 shirt([(-64,-209),(-35,-204),(-40,-171),(-70,-178)],dark)
 L(M(-64,-199),M(-40,-195),trous,3)
 L(M(-2,-213),M(10,-191),skin,15)
 L(M(10,-191),(48,-182),skin,12)
 L(M(10,-195),(47,-184),light,6);E((50,-182),8,6,skin)
 shirt([(-29,-218),(-24,-233),(-13,-237),(-4,-234),(10,-210),(-14,-199)],ivory)
 shirt([(-29,-218),(-16,-211),(8,-214),(11,-209),(-14,-198)],shadow)
 L(M(-13,-201),M(9,-211),lite,2)
 x0=max(0,X-d);x1=min(im.shape[1],X+d);y0=Y-h;y1=min(im.shape[0],y0+len(a))
 if x1<=x0:return
 # contact shadows and shutter
 mask=np.zeros(im.shape[:2],np.uint8)
 ell(mask,(X,Y),(140*K,5*K),105)
 over(im,np.zeros_like(im),mask)
 a=cv.blur(a,(max(1,round(K*3.7)),1))
 q=a[:y1-y0,x0-X+d:x1-X+d]
 roi=im[y0:y1,x0:x1]
 cv.add(cv.multiply(roi,cv.merge([255-q[:,:,3]]*3),scale=1/255),np.ascontiguousarray(q[:,:,:3]),dst=roi)
def bubbles(im,S,t):
 glow=np.zeros(im.shape,'f')
 rng=random.Random(32)
 for j,dt in enumerate([.28,.57,.78,1.08,1.36,1.86,2.14,2.45,2.91,3.6,3.99,4.38,4.68,4.94,5.12,5.63]):
  a=t-dt
  r=rng.uniform(5,27);z=rng.uniform(-.12,.12);life=rng.uniform(2.7,5.2)
  if a<0 or a>life+.18:continue
  x=375+(119*a-9*a*a+10*sin(a*4))*1/(1+a*z*.63)
  y=175-(6+r)*a+sin(3*a+j)*min(a*20,8)+a*(11*sin(j*23))
  d=r*min(1,.16+a*3.7)/(1+a*z*.63)
  if a>life:
   t0=(a-life)/.18
   dots(glow,[[S*(x+(1+t0)*d*cos(u)),S*(y+(1+t0)*d*sin(u)),S*1.2,*([130-129*t0]*3)]for u in np.arange(0,6.28,.4)])
   continue
  X,Y=xy(S*x,S*y);D=round(d*S)
  if X-D-2>=im.shape[1] or Y+D<0:continue
  for l in range(8):
   c=[84+65*cos(u+l*.88+.5*sin(a*5)) for u in (0.,2.,4.)]
   cv.ellipse(glow,(X,Y),(D,D),0,l*45,(l+1)*45,c,max(1,round(S*.92)))
  cv.ellipse(glow,(X,Y),xy(.88*D,.88*D),0,203,244,(355,354,269),round(S*1.52))
  cv.ellipse(glow,(X,Y),xy(.88*D,.88*D),0,28,74,(69,64,135),round(S*1.17))
  dots(glow,[[X-D*.48,Y-D*.65,max(2,D*.16),520,520,488],[X+D*.6,Y+D*.61,max(2,D*.16),225,144,174],[X,Y+D*.3,D*.99,13,2,9],[X,Y-D*.36,D*.75,12,8,1]])
 addGlow(im,blur(glow,.5))
def ripples(im,S,t,kind):
 if kind==9:
  points=[(285,314,.23,k*.56)for k in range(-3,13)]
  yy=255
 else:
  points=[(367,182,.54,.52),(479,252,.56,1.29),(235,156,.48,2.12),(457,182,.56,3.31),(357,121,.42,3.62)]
  yy=0
 h,w=im.shape[:2];Y=round(yy*S)
 y,x=np.mgrid[Y:h,0:w].astype('f')/S
 u=x.copy();v=y.copy();lut=np.zeros_like(u)
 for X,Y0,m,T in points:
  a=t-T
  if a<0 or a>=2:continue
  rmax=a*(140 if kind==9 else 113)
  if kind==9:rmax*=1.32
  u0=max(0,int(S*(X-rmax-29)));u1=min(w,int(S*(X+rmax+29)))
  yy0=max(0,int(S*(Y0-m*(rmax+25)))-Y);yy1=min(h-Y,int(S*(Y0+m*(rmax+25)))-Y)
  q=np.s_[yy0:yy1,u0:u1]
  xx=x[q]-X;yy=(y[q]-Y0)/m;radius=cv.magnitude(xx,yy)+.01
  # dispersive wave packet, first crest and decaying wakes
  phase=radius-rmax
  env=np.exp(-((phase+12)/(13+16*a))**2)*fade(a,2,.49)
  wave=np.sin(phase*(.37-.0027*phase))*env
  v[q]+=wave*(2 if kind==9 else 4.3)*yy/radius;u[q]+=wave*xx/radius*2.8
  lut[q]+=wave*25
 a=cv.remap(im,u*S,v*S,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
 cv.add(a,cv.merge((lut*.85,lut,lut)),dst=a,dtype=cv.CV_8U)
 im[Y:]=a
def water(im,S,t,i):
 rng=random.Random(22);data=[]
 for j in range(220):
  ph=rng.uniform(0,1)
  if i==9:
   f=(t*1.77+ph)%1
   x=282+f*5+rng.gauss(0,1.1);y=137+175*f*(.6+.4*f)
   if j>87:x=285+rng.gauss(0,64);y=316+rng.gauss(0,11)
  elif i==10:
   f=(t*2+ph)%1
   x=525+rng.gauss(0,6)-27*f;y=90+135*f
   if j>=90:
    p=rng.uniform(-.87,.92)
    x=366+242*p;y=236+121*sqrt(1-p*p)+f*f*165
   if j>=182:
    x=481+rng.gauss(0,33);y=226+rng.gauss(0,9)
  else:
   f=(t*1.45+ph)%1
   x=399-f*rng.uniform(38,161);y=298-17*f+142*f*f+rng.uniform(-8,8)
  k=210*max(0,sin(15*t+2*j))**2
  if k>6:data.append([x*S,y*S,S*(2 if j%8 else 3.6),.81*k,.95*k,k])
 g=np.zeros(im.shape,'f');dots(g,data);addGlow(im,g)
def stars(im,S,t,n,lo,seed=953):
 rng=random.Random(seed)
 g=np.zeros_like(im,dtype='f')
 src=[]
 for j in range(n):
  x=rng.random()*759;y=lo+rng.random()*(427-lo)
  u,v=xy(x*S,y*S)
  if im[v,u,2]<143:continue
  f=max(0,sin(t*rng.uniform(.72,2.75)+j*.12))**4
  if f<.06:continue
  k=rng.uniform(29,152)*f
  src.append([u,v,S*rng.uniform(1,3),k*.78,k*.94,k])
  if j%3==1:src.append([u,v,S*6,k*.10,k*.18,k*.3])
 dots(g,src);addGlow(im,g)
def nightbirds(im,S,t):
 g=np.zeros(im.shape,'f')
 r=random.Random(823)
 dots(g,[[r.uniform(0,759)*S,r.uniform(0,267)*S,r.uniform(.3,1.02)*S,*([r.uniform(28,110)*(.72+.28*sin(t*2.9+j))]*3)] for j in range(89)])
 addGlow(im,g)
def train(im,S,t):
 # window mask with three speeds of scenery and trackside poles
 h,w=im.shape[:2]
 a=im.copy();m=np.zeros((h,w),np.uint8)
 poly(m,np.array([(302,68),(317,56),(456,0),(764,-2),(764,348),(756,368),(744,377),(313,308),(304,297),(300,273)])*S,255)
 # moving barrier, through camera space
 for i in range(4):
  y=247+i*17
  line(a,(299*S,y*S),(767*S,(y+17+6*i)*S),(157-i*7,148-i*7,131-i*5),2*S)
 for x in np.arange(244-(t*433)%76,845,76):
  y=243+(x-295)*.046
  line(a,(x*S,y*S),((x-2)*S,(y+60)*S),(97,91,76),4*S)
  line(a,((x-1)*S,y*S),((x-3)*S,(y+58)*S),(191,188,164),1.4*S)
 for l in range(2):
  z=(t+.92+1.62*l)%3.25
  x=804-z*587
  if x<229:continue
  for b,col in [(-4,(96,83,72)),(0,(134,122,107)),(6,(164,162,142))]:
   line(a,((x+b)*S,0),((x+21+b)*S,410*S),col,S*7.8)
  line(a,(x*S,88*S),((x-110)*S,0),(99,100,90),3*S)
  line(a,(x*S,200*S),((x+77)*S,270*S),(121,125,121),4*S)
  p=max(0,round((x-125)*S));q=min(w,round((x+105)*S));a[:,p:q]=cv.blur(a[:,p:q],(round(S*5),1))
 cv.addWeighted(im,.215,a,.785,0,a)
 over(im,a,blur(m,S))
def traffic(im,S,t):
 path=np.array([[637,212],[632,226],[645,234],[685,245],[719,253],[740,269],[741,279],[728,290],[690,304],[626,321],[572,342],[550,359],[557,388],[616,428]],np.float32)
 # smooth arc-length path
 from scipy.interpolate import CubicSpline
 length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=-1))]
 curve=CubicSpline(length,path)
 d=np.arange(0,length[-1],.5);p=curve(d)
 for y,col,sign in [(1.85,(216,248,255),1),(-2.5,(28,60,255),-1)]:
  for m in range(29):
   a=(m*17.74+2.6*sin(m*1.5)+sign*t*22)%length[-1]
   u=p[max(0,int(a*2)-7):int(a*2)+1]
   if len(u)>1:
    x1,y1=u[-1]-u[0];mag=(x1*x1+y1*y1)**.5+.001
    u=u+np.array([-y1*y/mag,x1*y/mag])
    stroke(im,u*S,col,1.6 if a>250 else 1)
