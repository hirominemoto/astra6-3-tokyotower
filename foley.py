import numpy as np, math, soundfile as sf,random
from scipy.signal import butter,sosfilt,oaconvolve
from scipy.ndimage import maximum_filter1d,uniform_filter1d
from finale import shells
rng=np.random.default_rng(2367);rr=random.Random(33);q=rr.uniform
R=48000;N=R*180;pi=np.pi;P=2*pi
bus=np.zeros((N,2),'f')
def axis(n):return np.arange(0,round(n*R),dtype='f')/R
def filt(x,f,mode='lowpass',order=2):return sosfilt(butter(order,f,btype=mode,fs=R,output='sos'),x,axis=0).astype('f')
def noise(t,l,h):
 a=filt(rng.standard_normal(len(t),dtype='f'),[l,h],'bandpass',3)
 return a/np.sqrt(np.mean(a*a)+1e-13)
def osc(f,t):return np.sin(t*(P*f))
def sw(t,att,rel):return np.minimum(1,np.minimum(t/att,(t[-1]-t)/rel)).clip(0)**1.5
def add(y,start,v,pan=0,echo=0):
 for j,lag in enumerate([0,.077,.169,.25] if echo else [0]):
  pos=round((start+lag)*R)
  if pos>=N:break
  n=min(N-pos,len(y))
  g=v*(1 if j==0 else echo/(j+.5))
  p=pan*(-1)**j
  bus[pos:pos+n,0]+=y[:n]*(g*math.sqrt(1-p))
  bus[pos:pos+n,1]+=y[:n]*(g*math.sqrt(1+p))
# Wide exterior air and the quiet city below
for l,h,v in [(76,273,.0026),(240,620,.0019),(520,1870,.0012),(1860,6020,.00045)]:
 for ch in [-1,1]:
  for b in range(0,180,20):
   t=axis(21); L=sw(t,1,1)
   env=np.interp(t+float(b),[0,12,17,24,31,49,53,62,72,80,103,120,131,143,154,180],[.95,1.3,1.13,2.21,1.26,1.11,.71,.86,.7,.89,1.2,1,1.45,1.1,.8,.66])
   add(noise(t,l,h)*L*env*(.93+.21*osc(q(.08,.23),t)),b,v*.74,ch*.87)
def ring(start,f,vol,pan,partials):
 t=axis(3.5)
 z=sum(m*np.exp(-t/d)*osc(f*r,t) for r,m,d in partials)
 add(z*sw(t,.001,.17),start,vol,pan,.28)
glass=[(1,.85,.84),(1.0031,.4,.54),(1.656,.29,.46),(2.80,.105,.15),(3.13,.126,.11)]
for a,v in [(9.59,.014),(10.08,.005),(12.67,.010),(13.2,.008),(14.92,.008)]:
 ring(a,q(2149,2158),v,.23,glass)
def bird(start,f,pan,v):
 for x,a,b,d,m in [(0,.9,1.35,.128,1),(.178,1.27,.76,.091,.83),(.39,.92,1.04,.205,.87),(.655,1.17,.98,.06,.43)]:
  t=axis(d);hz=f*(a+t/d*(b-a)+.09*np.sin(t*39))
  z=np.cumsum(hz)*(P/R)
  add((np.sin(z)+.17*np.sin(2*z))*np.sin(np.pi*t/d)**1.35,start+x,v*m,pan,.36)
for t,f,p,v in [(.65,2630,-.6,.009),(2.75,3110,.5,.005),(6.7,2860,-.51,.004),(10.66,2610,-.26,.004),(14.16,3080,.7,.003),(30.04,2610,.42,.006),(50.68,2200,-.5,.007),(54.26,2700,.3,.006),(56,2540,-.5,.004),(74,2370,.61,.0065),(76.4,2990,-.6,.004),(88.2,2250,.27,.004),(98.8,2210,-.27,.006),(120,2810,.5,.004)]:bird(t,f,p,v)
# Commuter train. Rolling low frequencies and doubled track joints.
t=axis(8.4);env=sw(t,.91,.87)
add((noise(t,85,235)+noise(t,370,870)*.47+noise(t,1110,4610)*.17+osc(82,t)*.37+np.sin(P*(329*t-1.3*t*t))*.14)*env,15.49,.010,.22)
for a in np.arange(16,22.85,1.12):
 for dt in [0,.24]:
  t=axis(.34)
  add((noise(t,62,218)+.48*noise(t,750,1690))*np.exp(-t*19)*sw(t,.006,.05),a+dt,.028,.18,.26)
for a in [16.5,18.03,19.72,21.38,22.87,26.14,31.66]:
 t=axis(1.74); env=np.exp(-((t-.83)/.49)**2)
 add(noise(t,130,1341)*env,a-.46,.009,.29)
# Bicycle bell travels past, with faint ticks of freewheel
for a in [32.05,32.247]:
 ring(a,1562,.019,-.36,[(1,1,.47),(1.009,.39,.67),(2.97,.39,.31),(4.72,.18,.22)])
for k in range(77):
 t=axis(.022);a=k/23
 add(noise(t,2446,7330)*np.exp(-t*250),31.26+a,.009*math.sin(pi*a/3.39),a/2-.82)
# shallow temple bell
ring(50.19,128,.021,.32,[(1,1,1.43),(1.013,.53,2.09),(2.194,.45,1.94),(2.93,.66,1.19),(4.11,.2,.44),(5.84,.14,.22)])
# rough sounds of the crate, bag, shoes and the shogi piece
def click(a,f,amp,p):
 t=axis(.19);y=np.exp(-t*53)*(osc(f,t)+osc(2.72*f,t)*.62+noise(t,470,5100)*.84)
 add(y*sw(t,.001,.03),a,amp,p,.22)
for a in [23.48,24.02,24.56,25.1,25.62,26.15,26.66,110.42,110.97,111.51,112.05,112.6,113.15,113.65,114.21,114.79,115.31,115.91,116.48]:
 click(a,128,.009,-.32)
for a,v in [(39.9,.027),(40.06,.018),(63.47,.016),(67.92,.014)]:click(a,235,v,.08)
click(93.25,872,.053,.02);click(93.283,575,.019,-.08)
for a in [42.91,43.22,43.44,43.69,43.91,44.24,44.61]:
 t=axis(q(.18,.41));add(noise(t,1230,6420)*sw(t,.041,.12)*(.5+.45*osc(q(27,70),t)),a,.009,.19)
# Water. Irregular resonant air bubbles over separate stream beds
for a,d,v,pan in [(57.15,5.79,.011,-.25),(62.5,5.04,.014,.23),(95.74,3.92,.011,-.13)]:
 t=axis(d)
 add((noise(t,1590,7650)*.55+noise(t,620,2810)*.43)*sw(t,.61,.57)*(.94+.18*osc(1.7,t)),a,v,pan)
 for j in range(round(186*d)):
  f=q(790,5100);t=axis(q(.012,.081));b=q(0,d)
  z=np.sin(P*(t+q(1,4)*t*t)*f)*np.exp(-t*q(50,230))*sw(t,.001,.008)
  add(z,a+b,v*q(.13,.98)*min(1,b*2,(d-b)*2),pan+q(-.22,.22))
for a in [100.52,101.29,102.12,103.31,103.62]:
 t=axis(.14)
 add(np.sin(P*(t*690+t*t*5320))*np.exp(-t*42)*sw(t,.002,.03),a,.018,.05)
# Summer insects, charcoal grill and distant evening breeze
for a,d,v in [(52.1,5.5,.0013),(73,21.2,.0017),(95,6,.0012),(119,9,.0013),(144,35,.0011)]:
 t=axis(d)
 for ch in [-1,1]:
  y=noise(t,4130+ch*250,5240)*sw(t,1.45,1.64)*(.68+.27*osc(q(.67,1.48),t))*(.61+.32*osc(q(54,80),t))
  add(y,a,v,ch*.8)
t=axis(5.4);add(noise(t,1500,8535)*sw(t,.65,.63),104.8,.005,-.53)
for k in range(88):
 t=axis(.051);add(noise(t,1710,7812)*np.exp(-t*q(105,260)),q(105.1,109.95),q(.003,.014),-.5)
# Fireworks seen across the neighborhood. Delayed reports, scattered after-crackle and urban reflections.
for i,(a,x,y,rad,c,d) in enumerate(shells):
 pan=(x-351)/571
 t=axis(1.42)
 z=(np.sin(P*(t*455+t*t*176))*.27+noise(t,1022,2416)*.53)*sw(t,.3,.33)
 add(z,a-1.23,.006,pan)
 strength=.65+.51*rad/150
 t=axis(3.9)
 y=noise(t,36,91)*.89+noise(t,88,213)*.44+noise(t,200,780)*.18
 rumble=y*np.exp(-t*2.46)*sw(t,.031,.33)
 body=noise(t,52,151)*np.exp(-t*8.35)*sw(t,.005,.2)
 transient=(.45*noise(t,260,1850)+noise(t,100,410))*np.exp(-t*29)*sw(t,.002,.13)
 z=.038*rumble+.051*body+.046*transient+.033*np.sin(P*(52*t+1.7*(1-np.exp(-t*39))))*np.exp(-6*t)*sw(t,.003,.2)
 delay=q(.31,.5)
 add(z,a+delay,strength,pan,.34)
 add(filt(z,295),a+delay+.213,strength*.32,-pan+.12)
 for j in range(round(1.8*rad)):
  b=q(.11,min(d,2.23))
  t=axis(.062)
  add(noise(t,700,6051)*np.exp(-t*q(64,221))*sw(t,.0008,.01),a+b+delay,q(.002,.014)*(1-b/d)**.5,pan+q(-.28,.28))
bus=filt(bus,31,'highpass')
ir=axis(2.42)
for ch in range(2):
 h=noise(ir,200,6500)*np.exp(-ir*3)*sw(ir,.065,.13)
 h=h/np.linalg.norm(h)
 bus[:,ch]+=oaconvolve(bus[:,ch],h)[:N]*.28
bus[:R]*=np.linspace(0,1,R)[:,None];bus[-2*R:]*=np.linspace(1,0,2*R)[:,None]
sf.write('fx.wav',bus,R,subtype='FLOAT')
m,_=sf.read('music.wav',dtype='float32')
def master(x,fname):
 a=np.max(abs(x),axis=1)
 env=maximum_filter1d(a,size=3101)
 g=uniform_filter1d(np.minimum(1,.825/np.maximum(env,.001)),size=1247)
 x=x*g[:,None]
 print(fname,'peak',abs(x).max(),'rms5',[round(float(np.mean(z*z)**.5),4)for z in np.array_split(x,36)],flush=True)
 sf.write(fname,x,R,subtype='PCM_24')
master(m*.923,'theme.wav')
master(m*.89+bus,'sound.wav')
