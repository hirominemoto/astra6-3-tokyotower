# MIDI export for changing the tune or harmony in a sequencer.
import numpy as np,struct
def var(n):
 b=[int(n)&127];n=int(n)>>7
 while n:
  b.insert(0,128+(n&127));n>>=7
 return bytes(b)
def track(items):
 stream=bytearray();last=0
 for tick,code in sorted(items):
  stream+=var(tick-last)+code;last=tick
 stream+=b'\x00\xff\x2f\x00'
 return b'MTrk'+struct.pack('>I',len(stream))+stream
def label(s):return b'\xff\x03'+var(len(s))+s.encode('ascii')
def write(events,bar):
 groups={'p':(0,0,'Soft piano'),'P':(1,0,'Piano cantabile'),'b':(2,32,'Acoustic bass'),'a':(3,41,'Violas'),'s':(4,48,'Violins'),'c':(5,42,'Cellos'),'f':(6,73,'Flute'),'w':(7,71,'Clarinet'),'z':(8,45,'Cello pizzicato'),'kit':(9,0,'Percussion guide'),'v':(10,11,'Vibraphone'),'h':(11,46,'Harp'),'j':(12,45,'Viola pizzicato')}
 times=[0]+bar+[180.]
 ticks=np.arange(len(times))*1920
 def to_ticks(t):return round(float(np.interp(t,times,ticks)))
 changes=[(0,label('Astra6.3 - Tokyo Tower')),(0,b'\xff\x58\x04\x04\x02\x18\x08'),(0,b'\xff\x59\x02\xff\x00')]
 for k,d in enumerate(np.diff(times)):
  changes.append((int(ticks[k]),b'\xff\x51\x03'+int(round(d*250000)).to_bytes(3,'big')))
 changes.append((int(ticks[-1]),b'\xff\x06\x03End'))
 tracks=[track(changes)]
 for g,(channel,bank,name) in groups.items():
  notes=[(0,label(name)),(0,bytes([192+channel,bank]))]
  last={}
  for i,key,a,d,v in sorted(events,key=lambda z:z[2],reverse=True):
   if i!=g:continue
   b=to_ticks(a);e=min(to_ticks(a+d),last.get(key,999999)-1);last[key]=b
   notes+=[(b,bytes([144+channel,int(key),min(115,round(15+v*94))])),(max(b+1,e),bytes([128+channel,int(key),0]))]
  tracks.append(track(notes))
 open('Astra6.3_Theme.mid','wb').write(b'MThd'+struct.pack('>IHHH',6,1,len(tracks),480)+b''.join(tracks))
