# 塔のある町    original score
import numpy as np, soundfile as sf, re,glob,os,random,math,functools
from scipy.signal import butter,sosfilt,oaconvolve
R=48000
N=180*R
rng=np.random.default_rng(6192); rand=random.Random(942)
def filt(x,f,mode='lowpass',order=2): return sosfilt(butter(order,f,btype=mode,fs=R,output='sos'),x,axis=0).astype('f')
def mid(note):
 if isinstance(note,(int,float)):return note
 return (int(note[-1])+1)*12+'C D EF G A B'.index(note[0])+note.count('#')-note.count('b')
ins={'p':'UR1_*pp','P':'UR1_*mf','b':'BKCtbss','a':'ViolaEns_sus','s':'VlnEns','c':'susvib','f':'LDFlute','w':'DCClar','z':'pizzT','v':'Vibes_soft','h':'KSHarp','g':'glock_soft','j':'ViolaEns_pizz'}
files={}
for i,p in ins.items():
 d={}
 for n in sorted(glob.glob('samples/'+p+'*.flac')):
  found=re.search(r'_([A-G]#?\d)_',n)
  if not found:continue
  k=mid(found[1])+(0 if i in 'Pph' else 12)
  if i=='b' and k in (40,31,28):continue
  if i=='h' and not n.endswith('_mf.flac'):continue
  if i in 'pP' and k>94:continue
  d[k]=n
 files[i]=d
gain=dict(p=1,P=1.02,b=1.12,c=.85,a=.73,s=.70,f=.88,w=.91,h=.84,v=.8,g=.42,j=.84,z=.88)
pan=dict(p=-.06,P=-.06,b=.03,c=.25,a=-.14,s=-.36,f=-.11,w=.17,h=.43,v=.27,g=-.28,j=-.34,z=.23)
@functools.lru_cache(maxsize=125)
def sample(i,k):
 dk=files[i]
 root=min(dk,key=lambda x:abs(x-k))
 x,sr=sf.read(dk[root],always_2d=True,dtype='float32',frames=48000*7)
 x=filt(x,33 if k<50 else 58,'highpass')
 x=x.mean(axis=1)
 # Preserve transients and the bowing lead-in.
 st=np.argmax(abs(x[:sr])>np.max(abs(x[:sr]))*.035)
 x=x[max(0,st-int(.009*sr)):]
 q=sr/R*2**((k-root+(.045 if i in 'pPh' else -.10 if i=='g' else 0))/12)
 x=np.interp(np.arange(0,len(x)-1,q),np.arange(len(x)),x).astype('f')
 if i in 'pP':x=filt(x,4200 if i=='P' else 3200)
 if i=='b': x=filt(x,1600)
 if i in 'cas':x=filt(x,5500)
 v=(np.convolve(x[:R*2:24]**2,np.ones(350)/350,mode='valid').max()**.5)
 x/=max(v,.0001)
 return x
m=np.zeros((N,2),np.float32)
events=[]
def put(x,t,amp,pan=0,y=m):
 st=int(t*R)
 if st<0:x=x[-st:];st=0
 if st>=N:return
 n=min(len(x),N-st)
 y[st:st+n,0]+=x[:n]*(amp*math.sqrt(1-pan));y[st:st+n,1]+=x[:n]*(amp*math.sqrt(1+pan))
def play(i,k,t,hold,v=1,offset=0):
 k=mid(k)
 x=sample(i,k)
 lead=0; rel=.22
 if i in 'cas':lead=.125;rel=.32
 if i in 'fw':lead=.046;rel=.16
 if i in 'pPhvg':rel=.56 if k>53 else .36
 if i in 'bjz':rel=.135
 n=min(len(x),round((hold+rel+lead)*R));x=x[:n].copy()
 tt=np.arange(n,dtype='f')/R
 if i in 'casfw':
  a=(.31 if i in 'cas' else .055)
  x*=np.minimum(1,tt/a)**1.28*(.85+.14*np.sin(5*tt/max(hold,.15)-1))
 else:x[:65]*=np.linspace(0,1,65)
 r=min(n,int(rel*R));x[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2
 pp=pan[i]+offset+((k-60)*.009 if i in 'pP' else 0)
 put(x,t+rand.gauss(0,.011)-lead,v*gain[i]*rand.uniform(.94,1.04),pp)
# Hand-voiced harmony: root, upper four or five notes
ch={
'F':  [41,53,57,60,64,67], 'Fa':[45,53,57,60,65,67],
'Ce': [40,52,55,60,62,67], 'D':[38,53,57,60,64,69],
'A':[45,52,55,60,64,67], 'A7':[45,52,55,61,64,69],
'Ac':[37,52,55,61,64,69],'B':[34,53,57,60,62,65],
'G':[43,53,57,58,62,65],'C':[36,52,58,62,67,72],
'Cs':[36,53,58,62,67,72],'E':[39,55,58,62,65,67],
'G7':[43,53,59,62,64,67],'Bm':[34,53,56,60,61,65],
'Fm':[41,53,57,60,62,67],'Dd':[38,54,57,60,64,66],
'Gm':[46,53,55,58,62,65],'FF':[41,53,57,60,65,69],
'Bb':[46,53,57,60,62,65],'Eb':[39,51,55,58,62,65],
'Cd':[48,52,55,60,64,67],'Db':[37,53,56,60,63,68],
'F7':[41,51,57,60,63,67],'Ab':[44,51,55,60,63,67],
}
changes=('F Ce D A B Fa G Cs ' # 2
'F Ce D A B A G C ' # 30
'Bb A D Cs B Bm Fa C ' # 50
'F A7 D F7 B Fa G C ' # 70
'D A B F E Bb Cs C ' # 90
'Bb Cd A D G Ce F F7 ' # 110
'B C A D G Fa B Cs ' # 134
'F Ce D A Bm Fm').split()
bar=[2.]
for d in ([3.7,3.4,3.4,3.5,3.6,3.3,3.4,3.7]+[2.5]*32+[3.05,2.95,2.92,3.08,3,2.9,3.,3.1]*2+[2.94,2.94,2.94,2.98,3.2,4.8]):bar.append(bar[-1]+d)
def at(m,b=0):
 return bar[m]+(bar[m+1]-bar[m])*.25*b
def note(i,k,m,b,d,v,delay=0,offset=0):
 events.append([i,mid(k),at(m,b)+delay,at(m,d)-bar[m],v])
 play(i,k,at(m,b)+delay,at(m,d)-bar[m],v,offset)
def part(i,m,lines,vol=1,oct=0):
 # Compact written vocal lines: onset-pitch-length[-expression].
 for u,l in enumerate(lines.split('|')):
  for pair in l.split():
   a,k,d,*vv=pair.split(':')
   note(i,mid(k)+oct,m+u,float(a),float(d),vol*(float(vv[0]) if vv else 1))
def roll(i,n,ks,b,d,v,spread=.021):
 for j,k in enumerate(ks):note(i,k,n,b,d,v*(.83+.17*(j==len(ks)-1)),spread*j)
def harmonic(n,vol=1):
 r,*chd=ch[changes[n]];a,b,c,d,e=chd
 note('p',r,n,0,3.35,.35*vol)
 note('p',a,n,.53,2.65,.24*vol)
 if n%2==0:
  roll('p',n,[b,d],1,2.37,.33*vol)
  note('p',c,n,2.47,1.37,.24*vol)
  note('h',e,n,3.,1.45,.19*vol)
 else:
  note('p',c,n,1.,2.39,.28*vol)
  roll('p',n,[b,d],1.54,2,.26*vol)
  if n not in [7,15,23,39,55]:note('p',a,n,3,1,.18*vol)
for n in range(8):harmonic(n,.78 if n<4 else 1)
part('p',0,'0:A4:1.3 1.5:C5:.74:.77 2:G5:2.3:1.04|.54:E5:1.15:.78 2:D5:.86:.67 3:C5:1.25:.69|.5:A4:1 1.5:C5:1 2.5:E5:1.35:.94|0:G4:1.2:.72 1.5:A4:2:.65|0:F4:1.35:.91 1.46:A4:.58 2:D5:1.38 3.47:F5:.48:.74|0:E5:1.3 1.5:C5:.8:.81 2.5:A4:1.5:.78|0:Bb4:.93 1:A4:.6:.74 2:G4:1.57:.84|0:F4:1.4:.7 2:E4:1.7:.68',.71)
part('v',0,'2:G5:2.1|.55:E5:1.8||2.5:E4:1.3 3.5:G4:1||1.5:C5:2.1||3:G4:1.2',.17)
part('c',2,'0:D3:4|0:E3:2.4 2.5:C3:1.5|0:Bb2:4|0:C3:3.9|0:D3:2.5 2.5:F3:1.45|0:G3:2 2:E3:1.4',.29)
part('a',4,'0:F4:4.4|.5:E4:1.9 2.5:F4:1.6|0:D4:3.8|0:Bb3:2.7',.22)
# Walking pace. Dry pizzicato, quiet brushed kit, contrapuntal winds.
def brush(n,b,v):
 events.append(["kit",42,at(n,b),.06,.42*v])
 t=np.arange(round(.23*R),dtype='f')/R
 z=filt(rng.normal(0,1,len(t)),[3900,11200],'band')
 put(z*np.minimum(t/.004,1)*np.exp(-22*t),at(n,b)+rand.gauss(.007,.009),.117*v,-.24)
def rim(n,b,v):
 events.append(["kit",37,at(n,b),.07,.55*v])
 t=np.arange(round(.12*R),dtype='f')/R
 z=sum(np.sin(t*math.tau*f)*np.exp(-t*q) for f,q in [(463,68),(1212,100),(1842,138)])
 put(z+filt(rng.normal(size=len(t)),[1100,6600],'band')*np.exp(-50*t),at(n,b)+.012,.09*v,.27)
for n in range(8,40):
 l=n%8;r,a,b,c,d,e=ch[changes[n]]
 if 16<=n<20:
  harmonic(n,.73);continue
 strength=1.08 if n in range(24,32) else .91 if n<36 else .76
 note('b',r,n,0,1.5,.51*strength)
 if l!=7:
  k=r+7 if r<=40 else r-5
  if changes[n] in ['Fa','Ce','Gm']:k=c-24
  note('b',k,n,2.03,1.07,.37*strength)
  if l in [1,3,5]:
   nr=ch[changes[n+1]][0]
   note('b',nr+(1 if nr<r else -1),n,3.51,.36,.27*strength)
 else:note('b',r+12,n,2.,.62,.26)
 if n<16 or n>=22:
  for j,v in enumerate([.4,.27,.84,.38,.37,.25,1,.36]):
   if l!=7 or j<=4:brush(n,j*.5+.045*(j%2),v*strength)
  if l!=7:
   rim(n,1.02,strength*.83);rim(n,3.025,strength)
   if n%4==2:rim(n,3.62,.45)
 note('p',r+12,n,0,1.46,.27)
 for b0,ks,dur,v in [(.0,[b,d],1.2,.29),(1.54,[a,c,e],.49,.27),(2.55,[b,d],.92,.23)] if l%2==0 else [(.54,[a,c,d],.8,.27),(2.,[b,d],1.18,.28),(3.58,[c,e],.34,.21)]:
  if l!=7 or b0<2.5:roll('p',n,ks,b0,dur,v*strength,.011)
 if l in (1,3,4,6) and n<36:
  note('j',d,n,1.04,.46,.19)
  note('z',a,n,3.05,.39,.22)
 if 24<=n<32:note('h',e+12,n,3.53,.8,.14)
main='0:A4:.94 1:C5:.43:.73 1.55:G5:1.21:1.03 3:E5:.49:.84 3.55:D5:.4:.76|0:C5:1.53:.86 2.55:G4:.44:.8 3:E4:.42:.72 3.55:G4:.4:.74|0:A4:1.39 1.57:C5:.44:.68 2:D5:.92 3.1:E5:.62:.8|0:C5:2.38:.87 3:A4:.44:.64 3.56:G4:.41:.7|0:F4:1.38 1.55:A4:.87 2.54:D5:.85 3.56:F5:.48:.81|0:E5:1.5 1.57:C5:.89:.91 2.55:G4:.86:.87|0:D5:.9 1:C5:.43:.8 1.55:Bb4:.82:.89 2.57:A4:.42:.74 3:G4:.93:.78|0:E4:1.7:.77'
part('w',8,main,.59)
part('P',8,main,.25)
part('v',9,'1.54:E5:.83 2:G5:.76||2.55:E5:.89 3:G5:1.34||3:E5:.73 3.56:C5:.75||2:G4:.71 2.55:Bb4:.72 3:E5:1',.26)
part('f',16,'0:F5:1.91 2.55:D5:.92:.82|0:E5:1.4 1.55:C5:1.4:.89 3:G4:.75:.7|0:A4:2.25 2.55:C5:.74:.85|0:G4:2.89:.81',.45)
part('v',16,'0:D5:2|1:E5:2|0:F5:1.5 2:E5:1.6|2:G5:1.59 3:C6:1.4',.21)
part('P',20,'0:D5:1.44 1.58:F5:.71 2.5:A5:1.2 |0:Ab5:1.41 1.59:F5:.68 2.5:Db5:.82 3.5:C5:.61|.54:A4:.9 1.5:C5:.97 2.5:A4:.49 3:G4:.92|0:E4:1.5 2:G4:.88 3:C5:.86',.59)
part('w',20,'0:Bb3:1.49 1.55:D4:2.28|0:Db4:1.5 1.58:F4:1.96 |0:E4:1.45 1.55:F4:.66 2.54:C4:1.04|0:Bb3:1.3 2:C4:.78 3:E4:.73',.39)
second='0:A4:.91 1:C5:.45 1.56:G5:1.37 3:F5:.51 3.56:E5:.43|0:C#5:1.45 1.56:A4:.71 2.57:E5:.47 3:G5:.8|0:F5:1.39 1.56:E5:.45 2:D5:1.44 3.55:A4:.45|0:C5:1.36 1.54:Eb5:.92 2.55:F5:.92|0:D5:.93 1:C5:.49 1.55:Bb4:1.41 3:A4:.8|0:G4:.85 1:A4:.79 2:C5:1.13 3.53:E5:.4|0:D5:1.29 1.54:Bb4:.94 2.55:A4:.85|0:G4:1.38 1.54:E4:.53 2:G4:1.14'
part('f',24,second,.51)
part('p',24,second,.42)
part('w',24,'0:C4:1.41 1.55:E4:1 2.55:C4:1|0:E4:1.4 1.55:C#4:1.34 3:A3:.85|0:D4:1.91 2:F4:1.38|0:A4:1.43 1.55:C5:1.92|0:Bb4:1.47 1.55:F4:1.35 3:D4:.88|0:C4:1.43 1.56:E4:1.91|0:F4:1.42 1.57:D4:1.05 3:C4:.52|0:Bb3:1.35 2:C4:.94',.28)
part('v',32,'0:F4:.71 1:A4:.48 1.55:E5:1.1 3:D5:.6|0:C5:1.67 2.55:E4:.71 3:G4:.59|0:A4:.89 1:Bb4:.56 1.54:D5:1.37 3.53:F5:.56|0:C5:1.86 2:A4:.81 3:G4:.65',.52)
part('p',32,'1.5:A4:1.35 3:F4:.61|0:E4:1.93 3:C5:.69|0:D5:1.52 2:F5:1.25|0:E5:2.52 3:A4:.51 3.55:C5:.46|0:G5:1.42 1.55:F5:.56 2:Eb5:.96 3:D5:.8|0:C5:1.4 1.52:D5:.87 2.53:A4:1.27|0:G4:1.42 1.51:Bb4:.95 2.51:D5:1.39|0:E5:2.4',.59)
part('c',36,'0:Eb3:2.27 2.54:G3:1.4|0:F3:1.9 2:D3:1.93|0:C3:1.88 2:G3:1.19 3:Bb3:.86|0:C4:2.35',.34)
# Strings enter as the point of view rises. Each line moves independently.
for n in range(40,61):
 r,a,b,c,d,e=ch[changes[n]]
 harmonic(n,1.24 if n>=48 else .94)
 if n not in [45,47,55,59]:
  for j,k in enumerate(([a,c,d,e,c,b] if n%2 else [a,b,c,e,d,c])):
   note('h',k,n,.55+j*.5,1.09,.149+.025*(j%3)+.04*(n>=48))
 if 48<=n<=59:
  note('b',r,n,0,2.2,.35)
  note('b',r+12,n,2.52,1.15,.2)
part('p',40,'0:A4:1.39 1.5:C5:.65 2:F5:1.5|0:G5:1.63 2:E5:.94 3:D5:.82|0:C5:1.95 2.5:G4:.49 3:A4:.72|0:F4:1.72 2.5:A4:.49 3:C5:.71|0:D5:1.52 1.5:G5:.6 2.5:F5:1.28|0:E5:1.26 1.5:C5:1.5 3:G4:.87|0:A4:2.2 2.5:C5:1.29|0:Eb5:2.37 3:C5:.93',.69)
part('c',40,'0:Bb2:3.75|0:C3:2.4 2.5:D3:1.47|0:E3:2.5 2.5:C3:1.46|0:D3:2 2:F3:1.87|0:G3:2.48 2.5:F3:1.49|0:E3:3.8|0:F3:2.36 2.5:A3:1.38|0:C4:1.95 2:Eb4:1.96',.36)
part('a',40,'0:D4:3.85|0:E4:3.8|0:C4:3.88|0:A3:3.92|0:Bb3:3.89|0:C4:3.85|0:F4:3.9|0:A4:3.95',.24)
part('s',42,'0:E4:4|0:F4:2.37 2.5:A4:1.47|0:D5:3.88|0:C5:3.28|0:A4:3.94|0:C5:3.86',.26)
swell='0:A4:1.39 1.5:C5:.66 2:F5:1.92|0:G5:2.27 2.5:E5:.78 3.5:D5:.49|0:C5:2.38 2.5:E5:.75 3.5:G5:.48|0:A5:2.41 2.5:G5:.58 3:F5:.93|0:D5:1.45 1.5:F5:1.51 3:A5:.89|0:G5:1.41 1.5:E5:.64 2.5:C5:1.3|0:D5:1.34 1.5:C5:.57 2:Bb4:1 3:A4:.9|0:G4:2.33'
part('s',48,swell,.68)
part('P',48,swell,.53)
part('f',48,'2:F5:1.7|0:G5:2.28 2.5:E5:.8|0:C5:2.12 2.5:E5:.66|0:A5:2.39 2.5:G5:.48 3:F5:.82|0:D5:1.45 1.5:F5:1.43 3:A5:.96|0:G5:1.41 1.5:E5:.82 2.5:C5:1.25|0:D5:1.45 1.5:C5:.45 2:Bb4:.93 3:A4:.82|0:G4:2.36',.29)
part('a',48,'0:F4:3.9|0:G4:1.96 2:Bb4:1.95|0:A4:2 2:G4:1.9|0:F4:2.2 2.5:A4:1.46|0:Bb4:3.8|0:A4:1.45 1.5:G4:1 2.5:E4:1.38|0:F4:3.95|0:E4:2.35',.33)
part('c',48,'0:D3:1.92 2:F3:1.92|0:E3:1.91 2:G3:1.96|0:A3:2.33 2.5:E3:1.35|0:D3:2.38 2.5:F3:1.28|0:G3:3.95|0:C3:2.37 2.5:E3:1.4|0:D3:3.97|0:C3:2.41',.48)
# Final lights. Return of the original phrase in the high register.
part('p',55,'2.72:C5:.49 3.21:D5:.56 3.65:E5:.49',.52)
for j,k in enumerate([48,53,58,62,67,70,74,79]):note('h',k,55,2.57+j*.17,1.04,.18+.024*j)
last='0:A4:1.39 1.5:C5:.73 2:G5:2.17|.54:E5:1.46 2:D5:.88 3:C5:1|0:A4:1.37 1.5:C5:.54 2:F5:1.93|0:E5:1.92 2:G5:1.6|0:Ab5:1.9 2:F5:1.21 3:Db5:.93|0:C5:3.22'
part('P',56,last,.73)
part('s',56,last,.53)
part('v',56,'0:A4:1 1.5:C5:.8 2:G5:2.1|.54:E5:1.8||2:G5:1.34|0:Ab5:1.86 2:F5:1.33|0:C5:3',.24)
part('a',56,'0:F4:3.93|0:G4:3.97|0:A4:3.94|0:C5:3.96|0:Db5:1.95 2:Ab4:1.99|0:A4:2.91',.32)
part('c',56,'0:F3:2 2:A3:1.94|0:G3:3.86|0:F3:1.95 2:D3:1.94|0:E3:1.95 2:C3:1.9|0:Db3:1.87 2:Bb2:1.9|0:F2:3.5',.45)
for j,k in enumerate([41,48,53,57,62,67,72]):note('p',k,61,0,3.79,.42,j*.038)
for j,k in enumerate([57,60,67,72,77]):note('h',k,61,.2+j*.42,2.3,.29-j*.019)
print(bar,flush=True)
# Stereo room, first reflections and a diffuse frequency-dependent tail
def room(x):
 n=round(R*2.9); t=np.arange(n)/R
 y=x.copy()
 for i in range(2):
  ir=rng.normal(size=n)*np.exp(-t*3.2)*np.minimum(1,np.maximum(0,t-.019)/.043)
  ir=filt(ir,4800)
  ir*=.31/np.sqrt(np.sum(ir*ir))
  for time in [.021,.039,.064,.097]:
   ir[round((time+rand.random()*.007)*R)]+=.084
  y[:,i]+=oaconvolve((x[:,i]*.77+x[:,1-i]*.23),ir,mode='full')[:len(x)]
 return y
m=room(filt(m,35,'highpass'))
m*=.12/(np.mean(m**2)**.5)
m[-3*R:]*=np.cos(np.linspace(0,math.pi/2,R*3))[:,None]**2
print('Peak',abs(m).max(), 'rms', [round(float((np.mean(x**2)**.5)),3)for x in np.array_split(m,36)])
sf.write('music.wav',m,R,subtype='FLOAT')

from midi import write
write(events,bar)
